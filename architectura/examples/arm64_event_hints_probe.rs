//! Verify the reference PE's event latch and resolved wait path.

use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Mutex,
};

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    guest::{Bindings, ChkfeatState},
    regmap::gpr,
    unprivileged::ExceptionLevel::{El0, El1, El2, El3},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::State,
    aarch64_hints::{
        traps::{
            DelayResolution, DelayedTrapRequest, Hypervisor, Monitor, SecureDebug, TrapControls,
            TrapEnables, TrapPolicy, TrapSettings, TwedDelay,
        },
        EventOnResume, HintNotification, HintState, TimedWait, TimedWaitRequest, VirtualCounter,
        WaitKind, WaitPolicy, WaitResolution, WaitTrapTarget,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution, ReferenceTraceEvent, StateDelta,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FaultClass, LiftCtx,
    NoDecodeState, NoState, OpaqueMemoryBehavior, ResourceLimits,
};

const WFE: u32 = 0xd503_205f;
const WFI: u32 = 0xd503_207f;
const SEV: u32 = 0xd503_209f;
const SEVL: u32 = 0xd503_20bf;
const YIELD: u32 = 0xd503_203f;
const CHKFEAT: u32 = 0xd503_251f;
const WFET: u32 = 0xd503_1000;
const WFIT: u32 = 0xd503_1020;
const WFE_TRAP: u64 = 0x07e0_0001;
const WFI_TRAP: u64 = 0x07e0_0000;

static WAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
static BROADCASTS: AtomicUsize = AtomicUsize::new(0);
static YIELDS: AtomicUsize = AtomicUsize::new(0);
static COUNTER: AtomicU64 = AtomicU64::new(128);
static SAMPLES: AtomicUsize = AtomicUsize::new(0);
static TIMED_REQUESTS: Mutex<Vec<TimedWaitRequest>> = Mutex::new(Vec::new());
static DELAY_REQUESTS: Mutex<Vec<DelayedTrapRequest>> = Mutex::new(Vec::new());
static DELAY_OUTCOME: AtomicUsize = AtomicUsize::new(0);

fn notify(notification: HintNotification) {
    let count = match notification {
        HintNotification::BroadcastEvent => &BROADCASTS,
        HintNotification::Yield => &YIELDS,
    };
    count.fetch_add(1, Ordering::Relaxed);
}

fn trap(_kind: WaitKind) -> Result<WaitResolution, EnvironmentError> {
    WAIT_CALLS.fetch_add(1, Ordering::Relaxed);
    Ok(WaitResolution::Trap(WaitTrapTarget::El3))
}

fn wake(_kind: WaitKind) -> Result<WaitResolution, EnvironmentError> {
    WAIT_CALLS.fetch_add(1, Ordering::Relaxed);
    Ok(WaitResolution::EventWakeup)
}

fn sample_counter() -> u64 {
    SAMPLES.fetch_add(1, Ordering::Relaxed);
    COUNTER.load(Ordering::Relaxed)
}

fn timed_trap(request: TimedWaitRequest) -> Result<WaitResolution, EnvironmentError> {
    TIMED_REQUESTS.lock().unwrap().push(request);
    if request.kind == WaitKind::Event && request.interrupt_pending {
        return Ok(WaitResolution::Complete);
    }
    Ok(WaitResolution::Trap(WaitTrapTarget::El3))
}

fn timed_wake(_request: TimedWaitRequest) -> Result<WaitResolution, EnvironmentError> {
    Ok(WaitResolution::EventWakeup)
}

fn resolve_delay(request: DelayedTrapRequest) -> Result<DelayResolution, EnvironmentError> {
    DELAY_REQUESTS.lock().unwrap().push(request);
    Ok(match DELAY_OUTCOME.load(Ordering::Relaxed) {
        0 => DelayResolution::Expired,
        1 => DelayResolution::Resumed,
        2 => DelayResolution::EventWakeup,
        _ => unreachable!(),
    })
}

fn execute(
    decode: &DecodeContext<NoDecodeState>,
    environment: &mut ConcreteEnvironment,
    word: u32,
) -> ReferenceExecution {
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(environment, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: 0,
            next_va: 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    emitter.finish_vm(lifted)
}

fn observe(decode: &DecodeContext<NoDecodeState>, env: &mut ConcreteEnvironment, word: u32) -> u64 {
    let execution = execute(decode, env, word);
    assert_eq!(execution.outcome.state_delta, StateDelta::default());
    let events = execution.outcome.events.as_slice();
    let descriptor = match events {
        [ExecutionEvent::Opaque { descriptor, .. }] => descriptor,
        [ExecutionEvent::RegisterRead { register, .. }, ExecutionEvent::Opaque { descriptor, .. }]
            if matches!(word & !31, WFET | WFIT) && *register == gpr(word & 31, 64) =>
        {
            descriptor
        }
        _ => panic!("{word:08x}: {:?}, {events:?}", execution.completion),
    };
    assert_eq!(descriptor.memory, OpaqueMemoryBehavior::None);
    assert!(descriptor.registers.is_empty());
    match execution.completion {
        Ok(ReferenceCompletion::Control(_)) => 0,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
            assert_eq!(exit.kind.name, "aarch64.hint.wfx.el3");
            assert_eq!(exit.kind.class, FaultClass::Fault);
            execution
                .trace
                .iter()
                .find_map(|event| match event {
                    ReferenceTraceEvent::FaultWithValue { kind, value } if *kind == exit.kind => {
                        Some(value.low_u64())
                    }
                    _ => None,
                })
                .unwrap()
        }
        other => panic!("{word:08x}: {other:?}"),
    }
}

fn timed_waits(decode: &DecodeContext<NoDecodeState>, env: &mut ConcreteEnvironment) {
    let high = 1 << 63;
    for (register, value) in [
        (7, u64::MAX),
        (8, high),
        (9, high),
        (10, u64::MAX),
        (31, u64::MAX),
    ] {
        env.set_register(gpr(register, 64), BitVector::from_u64(value, 64).unwrap())
            .unwrap();
    }
    // The feature-specific service is opt-in. The existing external binding
    // remains available when the embedding has no virtual counter policy.
    assert!(execute(decode, env, WFET | 7).completion.is_err());
    env.arm64_hint_state_mut().unwrap().timed_wait = Some(TimedWait {
        counter: VirtualCounter::Sample(sample_counter),
        resolve: Some(timed_trap),
        halted_as_nop: false,
    });

    for (word, counter, pending, esr, event, samples) in [
        (SEVL, 128, false, 0, true, 0),
        (WFET | 7, 128, false, 0, false, 0),
        (WFET | 7, 128, false, 0x07e0_00e7, false, 1),
        (WFET | 31, 128, false, 0, false, 2),
        (SEVL, 128, false, 0, true, 2),
        (WFIT | 10, 128, false, 0x07e0_0146, true, 3),
        (WFET | 7, 128, false, 0, false, 3),
        (WFIT | 10, 128, true, 0, false, 3),
        (WFET | 7, 128, true, 0, false, 4),
        (WFIT | 10, 128, false, 0x07e0_0146, false, 5),
        (WFIT | 31, 128, false, 0, false, 6),
        (WFET | 8, 128, false, 0x07e0_0107, false, 7),
        (WFIT | 9, 128, false, 0x07e0_0126, false, 8),
        (WFET | 8, high + 128, false, 0, false, 9),
        (WFIT | 9, high + 128, false, 0, false, 10),
    ] {
        COUNTER.store(counter, Ordering::Relaxed);
        env.arm64_hint_state_mut()
            .unwrap()
            .set_interrupt_pending(pending);
        let observed = observe(decode, env, word);
        assert_eq!(observed, esr, "{word:08x}");
        assert_eq!(env.arm64_hint_state_mut().unwrap().event_register(), event);
        assert_eq!(SAMPLES.load(Ordering::Relaxed), samples);
        if word != SEVL {
            println!("{observed:016x}");
        }
    }

    let requests = TIMED_REQUESTS.lock().unwrap();
    let actual: Vec<_> = requests
        .iter()
        .map(|r| {
            (
                r.kind,
                r.counter,
                r.deadline,
                r.register,
                r.interrupt_pending,
            )
        })
        .collect();
    assert_eq!(
        actual,
        [
            (WaitKind::Event, 128, u64::MAX, 7, false),
            (WaitKind::Interrupt, 128, u64::MAX, 10, false),
            (WaitKind::Event, 128, u64::MAX, 7, true),
            (WaitKind::Interrupt, 128, u64::MAX, 10, false),
            (WaitKind::Event, 128, high, 8, false),
            (WaitKind::Interrupt, 128, high, 9, false),
        ],
    );
    drop(requests);

    let hints = env.arm64_hint_state_mut().unwrap();
    hints.timed_wait.as_mut().unwrap().counter = VirtualCounter::Snapshot(high);
    assert_eq!(observe(decode, env, WFET | 8), 0);
    assert_eq!(observe(decode, env, WFIT | 9), 0);
    assert_eq!(TIMED_REQUESTS.lock().unwrap().len(), 6);

    for retention in [EventOnResume::Clear, EventOnResume::Retain] {
        let hints = env.arm64_hint_state_mut().unwrap();
        hints.event_on_resume = retention;
        hints.timed_wait.as_mut().unwrap().resolve = Some(timed_wake);
        assert_eq!(observe(decode, env, WFET | 7), 0);
        assert_eq!(
            env.arm64_hint_state_mut().unwrap().event_register(),
            retention == EventOnResume::Retain,
        );
    }
    assert!(execute(decode, env, WFIT | 10).completion.is_err());
    assert!(env.arm64_hint_state_mut().unwrap().event_register());

    let timed = env
        .arm64_hint_state_mut()
        .unwrap()
        .timed_wait
        .as_mut()
        .unwrap();
    timed.counter = VirtualCounter::Sample(sample_counter);
    timed.resolve = Some(timed_trap);
    timed.halted_as_nop = true;
    assert_eq!(observe(decode, env, WFET | 7), 0);
    assert_eq!(observe(decode, env, WFIT | 10), 0);
    assert!(env.arm64_hint_state_mut().unwrap().event_register());
    assert_eq!(SAMPLES.load(Ordering::Relaxed), 10);
    assert_eq!(TIMED_REQUESTS.lock().unwrap().len(), 6);
}

fn chkfeat(decode: &DecodeContext<NoDecodeState>) {
    let selector = gpr(16, 64);
    for (implemented, gcs_enabled) in [(false, false), (false, true), (true, false), (true, true)] {
        let bindings = Bindings::configured(128, 128, 0, 0, None)
            .unwrap()
            .with_chkfeat(ChkfeatState {
                implemented,
                gcs_enabled,
            });
        let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
        for value in [0, 1, 0x8000_0000_0000_0003, u64::MAX] {
            env.set_register(selector, BitVector::from_u64(value, 64).unwrap())
                .unwrap();
            let execution = execute(decode, &mut env, CHKFEAT);
            assert!(matches!(
                execution.completion,
                Ok(ReferenceCompletion::Control(_))
            ));
            assert!(execution.outcome.state_delta.memory.is_empty());
            let clear = implemented && gcs_enabled;
            if !clear {
                assert!(execution.outcome.state_delta.registers.is_empty());
            }
            let observed = env.register(selector).unwrap().low_u64();
            assert_eq!(observed, value & !u64::from(clear));
            println!("{observed:016x}");
        }
    }
}

fn expect_route(
    decode: &DecodeContext<NoDecodeState>,
    env: &mut ConcreteEnvironment,
    word: u32,
    expected: Option<(&str, Option<u64>)>,
) {
    let execution = execute(decode, env, word);
    assert_eq!(execution.outcome.state_delta, StateDelta::default());
    match (expected, execution.completion) {
        (None, Ok(ReferenceCompletion::Control(_))) => {}
        (Some((name, syndrome)), Ok(ReferenceCompletion::ArchitecturalExit(exit))) => {
            assert_eq!(exit.kind.name, name, "{word:08x}");
            assert_eq!(exit.kind.class, FaultClass::Fault);
            let actual = execution.trace.iter().find_map(|event| match event {
                ReferenceTraceEvent::FaultWithValue { kind, value } if *kind == exit.kind => {
                    Some(value.low_u64())
                }
                _ => None,
            });
            assert_eq!(actual, syndrome, "{word:08x}");
        }
        (expected, completion) => panic!("{word:08x}: {expected:?}, {completion:?}"),
    }
}

fn routing(decode: &DecodeContext<NoDecodeState>, env: &mut ConcreteEnvironment) {
    const EL1: &str = "aarch64.hint.wfx.el1";
    const EL2: &str = "aarch64.hint.wfx.el2";
    const EL3: &str = "aarch64.hint.wfx.el3";
    const UNDEFINED: &str = "aarch64.hint.wfx.undefined";
    let both = TrapSettings {
        enables: TrapEnables {
            event: true,
            interrupt: true,
        },
        event_delay: None,
    };
    let el2 = Hypervisor {
        settings: both,
        tge: false,
    };
    let el3 = Monitor {
        settings: both,
        debug: SecureDebug::Trap,
    };
    let controls = TrapControls {
        current_el: El0,
        os: both,
        el2: Some(el2),
        el3: Some(el3),
        ..TrapControls::default()
    };
    env.arm64_hint_state_mut().unwrap().wait = WaitPolicy::Complete;
    for (controls, result) in [
        (controls, Some((EL1, Some(WFI_TRAP)))),
        (
            TrapControls {
                el2: Some(Hypervisor { tge: true, ..el2 }),
                ..controls
            },
            Some((EL2, Some(WFI_TRAP))),
        ),
        (
            TrapControls {
                el3: Some(Monitor {
                    debug: SecureDebug::PriorityUndefined,
                    ..el3
                }),
                ..controls
            },
            Some((UNDEFINED, None)),
        ),
        (
            TrapControls {
                el3: Some(Monitor {
                    debug: SecureDebug::Undefined,
                    ..el3
                }),
                ..controls
            },
            Some((EL1, Some(WFI_TRAP))),
        ),
        (
            TrapControls {
                current_el: El1,
                ..controls
            },
            Some((EL2, Some(WFI_TRAP))),
        ),
        (
            TrapControls {
                in_host: true,
                os: TrapSettings::default(),
                el2: Some(Hypervisor { tge: true, ..el2 }),
                ..controls
            },
            Some((EL3, Some(WFI_TRAP))),
        ),
        (
            TrapControls {
                current_el: El2,
                ..controls
            },
            Some((EL3, Some(WFI_TRAP))),
        ),
        (
            TrapControls {
                current_el: El1,
                el2: None,
                el3: Some(Monitor {
                    debug: SecureDebug::Undefined,
                    ..el3
                }),
                ..controls
            },
            Some((UNDEFINED, None)),
        ),
        (
            TrapControls {
                current_el: El3,
                ..controls
            },
            None,
        ),
        (
            TrapControls {
                os: TrapSettings::default(),
                el2: None,
                el3: None,
                ..controls
            },
            None,
        ),
    ] {
        env.arm64_hint_state_mut().unwrap().wait_traps = Some(TrapPolicy {
            controls,
            resolve_delay: None,
        });
        expect_route(decode, env, WFI, result);
        expect_route(
            decode,
            env,
            WFE,
            result.map(|(name, syndrome)| (name, syndrome.map(|s| s | 1))),
        );
    }

    let enables = TrapEnables {
        event: true,
        interrupt: false,
    };
    env.arm64_hint_state_mut().unwrap().wait_traps = Some(TrapPolicy {
        controls: TrapControls {
            os: TrapSettings {
                enables,
                event_delay: None,
            },
            el2: None,
            el3: None,
            ..controls
        },
        resolve_delay: None,
    });
    expect_route(decode, env, WFI, None);
    expect_route(decode, env, WFE, Some((EL1, Some(WFE_TRAP))));
    env.arm64_hint_state_mut().unwrap().wait = WaitPolicy::Resolve(trap);
    assert!(execute(decode, env, WFI).completion.is_err());
    env.arm64_hint_state_mut().unwrap().wait = WaitPolicy::Complete;

    let os_delay = TwedDelay::from_field(1).unwrap();
    assert_eq!(TwedDelay::from_field(15).unwrap().minimum_cycles(), 1 << 23);
    assert!(TwedDelay::from_field(16).is_none());
    let delayed = TrapControls {
        os: TrapSettings {
            event_delay: Some(os_delay),
            ..both
        },
        el2: Some(Hypervisor {
            settings: TrapSettings {
                event_delay: TwedDelay::from_field(3),
                ..both
            },
            tge: true,
        }),
        ..controls
    };
    env.arm64_hint_state_mut().unwrap().wait_traps = Some(TrapPolicy {
        controls: delayed,
        resolve_delay: None,
    });
    assert!(
        execute(decode, env, WFE).completion.is_err(),
        "enabled delay needs an owner"
    );
    let hints = env.arm64_hint_state_mut().unwrap();
    hints.wait_traps.as_mut().unwrap().resolve_delay = Some(resolve_delay);
    hints.timed_wait = Some(TimedWait {
        counter: VirtualCounter::Snapshot(128),
        resolve: None,
        halted_as_nop: false,
    });
    hints.signal_event();
    hints.set_interrupt_pending(true);
    env.set_register(gpr(7, 64), BitVector::from_u64(u64::MAX, 64).unwrap())
        .unwrap();

    expect_route(decode, env, WFET | 7, None);
    expect_route(decode, env, WFIT | 7, None);
    env.arm64_hint_state_mut()
        .unwrap()
        .set_interrupt_pending(false);
    expect_route(decode, env, WFET | 31, None);
    expect_route(decode, env, WFIT | 7, Some((EL2, Some(0x07e0_00e6))));
    assert!(DELAY_REQUESTS.lock().unwrap().is_empty());
    expect_route(decode, env, WFE, Some((EL2, Some(WFE_TRAP))));
    expect_route(decode, env, WFET | 7, Some((EL2, Some(0x07e0_00e7))));
    {
        let requests = DELAY_REQUESTS.lock().unwrap();
        assert_eq!(
            requests.as_slice(),
            &[
                DelayedTrapRequest {
                    selected: WaitTrapTarget::El1,
                    minimum_cycles: 512,
                    timed: None
                },
                DelayedTrapRequest {
                    selected: WaitTrapTarget::El1,
                    minimum_cycles: 512,
                    timed: Some(TimedWaitRequest {
                        kind: WaitKind::Event,
                        deadline: u64::MAX,
                        counter: 128,
                        register: 7,
                        interrupt_pending: false,
                    })
                },
            ]
        );
    }
    DELAY_OUTCOME.store(1, Ordering::Relaxed);
    expect_route(decode, env, WFE, None);
    assert!(!env.arm64_hint_state_mut().unwrap().event_register());
    DELAY_OUTCOME.store(2, Ordering::Relaxed);
    env.arm64_hint_state_mut().unwrap().event_on_resume = EventOnResume::Retain;
    expect_route(decode, env, WFE, None);
    assert!(env.arm64_hint_state_mut().unwrap().event_register());
    expect_route(decode, env, WFE, None);
    assert!(!env.arm64_hint_state_mut().unwrap().event_register());
    assert_eq!(DELAY_REQUESTS.lock().unwrap().len(), 4);

    DELAY_OUTCOME.store(0, Ordering::Relaxed);
    env.arm64_hint_state_mut()
        .unwrap()
        .wait_traps
        .as_mut()
        .unwrap()
        .controls = TrapControls {
        el3: Some(Monitor {
            settings: TrapSettings {
                event_delay: TwedDelay::from_field(2),
                ..both
            },
            debug: SecureDebug::PriorityUndefined,
        }),
        ..delayed
    };
    expect_route(decode, env, WFE, Some((UNDEFINED, None)));
    assert_eq!(
        DELAY_REQUESTS.lock().unwrap().last().unwrap().selected,
        WaitTrapTarget::El3
    );
    assert_eq!(
        DELAY_REQUESTS
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .minimum_cycles,
        1024
    );
    println!(
        "WFx native: trap priority, direct and redirected syndromes, delay and fast paths passed"
    );
}

fn main() {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &limits,
    )
    .unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let mode = std::env::args().nth(1);
    if mode.as_deref() == Some("--chkfeat") {
        chkfeat(&decode);
        return;
    }
    let mut guest = State::default();
    let mut hints = HintState::default();
    hints.wait = WaitPolicy::Resolve(trap);
    hints.notify = Some(notify);
    guest.hints = Some(hints);
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(guest);

    if mode.as_deref() == Some("--timed") {
        timed_waits(&decode, &mut env);
        return;
    }
    if mode.as_deref() == Some("--routing") {
        routing(&decode, &mut env);
        return;
    }

    for (word, esr, event, report) in [
        (SEVL, 0, true, false),
        (WFE, 0, false, true),
        (WFE, WFE_TRAP, false, true),
        (SEV, 0, true, false),
        (WFE, 0, false, true),
        (WFE, WFE_TRAP, false, true),
        (YIELD, 0, false, true),
        (WFE, WFE_TRAP, false, true),
        (SEVL, 0, true, false),
        (WFI, WFI_TRAP, true, true),
        (WFE, 0, false, true),
        (WFE, WFE_TRAP, false, true),
    ] {
        let observed = observe(&decode, &mut env, word);
        assert_eq!(observed, esr, "{word:08x}");
        assert_eq!(env.arm64_hint_state_mut().unwrap().event_register(), event);
        if report {
            println!("{observed:016x}");
        }
    }
    for (pending, expected) in [(true, 0), (false, WFI_TRAP)] {
        env.arm64_hint_state_mut()
            .unwrap()
            .set_interrupt_pending(pending);
        let observed = observe(&decode, &mut env, WFI);
        assert_eq!(observed, expected);
        println!("{observed:016x}");
    }
    assert_eq!(WAIT_CALLS.load(Ordering::Relaxed), 6);
    assert_eq!(BROADCASTS.load(Ordering::Relaxed), 1);
    assert_eq!(YIELDS.load(Ordering::Relaxed), 1);

    for retention in [EventOnResume::Clear, EventOnResume::Retain] {
        let hints = env.arm64_hint_state_mut().unwrap();
        hints.wait = WaitPolicy::Resolve(wake);
        hints.event_on_resume = retention;
        assert_eq!(observe(&decode, &mut env, WFE), 0);
        assert_eq!(
            env.arm64_hint_state_mut().unwrap().event_register(),
            retention == EventOnResume::Retain,
        );
    }
    assert_eq!(observe(&decode, &mut env, WFE), 0);
    assert_eq!(WAIT_CALLS.load(Ordering::Relaxed), 8);
    assert!(execute(&decode, &mut env, WFI).completion.is_err());
    assert!(!env.arm64_hint_state_mut().unwrap().event_register());

    let mut peer = env.clone();
    assert_eq!(observe(&decode, &mut env, SEVL), 0);
    assert!(!peer.arm64_hint_state_mut().unwrap().event_register());
    assert_eq!(BROADCASTS.load(Ordering::Relaxed), 1);
    assert_eq!(observe(&decode, &mut env, SEV), 0);
    assert_eq!(BROADCASTS.load(Ordering::Relaxed), 2);
    peer.arm64_hint_state_mut().unwrap().signal_event();
    assert_eq!(observe(&decode, &mut peer, WFE), 0);
    assert!(env.arm64_hint_state_mut().unwrap().event_register());
    assert!(!peer.arm64_hint_state_mut().unwrap().event_register());
}
