//! Verify the reference PE's event latch and resolved wait path.

use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Mutex,
};

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    guest::Bindings,
    regmap::gpr,
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::State,
    aarch64_hints::{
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
    let mut guest = State::default();
    let mut hints = HintState::default();
    hints.wait = WaitPolicy::Resolve(trap);
    hints.notify = Some(notify);
    guest.hints = Some(hints);
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(guest);

    if std::env::args().nth(1).as_deref() == Some("--timed") {
        timed_waits(&decode, &mut env);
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
