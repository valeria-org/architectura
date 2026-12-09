//! Directed execution, trap routing and effect admission for LS64.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    guest::{Bindings, FEATURE_NAMES},
    regmap,
    unprivileged::ExceptionLevel::{El0, El1, El2, El3},
    A64, ARM64_FEATURE_LSC64B, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        ExtensionBinding, GuestEnvironment, Ls64AccessControls, Ls64El2Controls, Ls64El3Controls,
        Ls64El3Debug, Ls64Enables, Ls64Policy, MemoryPolicy, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, ExecutionLimit,
    OpaqueInvocation, OpaqueResult, ReferenceCompletion, ReferenceCompletionError,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceEmitterError, ReferenceError,
    ReferenceExecution, StateDelta,
};
use architectura_core::{
    AddrSpace, AtomicAccess, AtomicDomain, AtomicScope, AtomicUnit, Atomicity, BinaryMode,
    DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, MemoryEndian, MemoryEventKind,
    MemoryOrdering, NoDecodeState, NoState, OpaqueBitWidth, OpaqueMemoryBehavior, ResourceLimits,
};

const BASE: u64 = 0x4000;
const LOAD: u32 = 0xf8bf_d000 | (10 << 5);
const STORE: u32 = 0xf87f_9000 | (10 << 5);
const STORE_STATUS: u32 = 0xf860_b000 | (9 << 16) | (10 << 5);
const STORE_ACCDATA: u32 = 0xf860_a000 | (9 << 16) | (10 << 5);
const LOAD_BASE: u32 = 0xf83f_d000 | (10 << 5);
const STORE_BASE: u32 = 0xf83f_9000 | (10 << 5);
const STORE_STATUS_BASE: u32 = 0xf820_b000 | (9 << 16) | (10 << 5);
const STORE_ACCDATA_BASE: u32 = 0xf820_a000 | (9 << 16) | (10 << 5);
const ACCDATA: u64 = 0xf0f1_f2f3;
const SOURCE: u64 = 0x1234_5678_a0a1_a2a3;
const ATOMIC: Atomicity = Atomicity::Atomic(AtomicAccess::single(
    AtomicUnit::Access,
    AtomicScope::System,
    AtomicDomain::FullSystem,
));

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn respond(word: u32, address: u64) -> Result<(bool, u64), EnvironmentError> {
    assert!(matches!(
        word,
        STORE_STATUS | STORE_ACCDATA | STORE_STATUS_BASE | STORE_ACCDATA_BASE
    ));
    assert_eq!(address, BASE);
    Ok((true, 0))
}

fn environment(endian: MemoryEndian, enabled: bool) -> ConcreteEnvironment {
    environment_with(endian, enabled, |_| {})
}

fn environment_with(
    endian: MemoryEndian,
    enabled: bool,
    configure: impl FnOnce(&mut State),
) -> ConcreteEnvironment {
    let feature = FEATURE_NAMES
        .iter()
        .position(|name| *name == "LSC64B")
        .unwrap();
    let bindings = Bindings::configured(128, 128, u64::from(enabled) << feature, 0, None).unwrap();
    let mut services = State::default();
    services.memory = Some(MemoryPolicy {
        endian,
        enforce_sp_alignment: true,
        enforce_zt_alignment: false,
        address_mask: u64::MAX,
        mops: None,
    });
    services.ls64 = Some(Ls64Policy {
        implemented: true,
        status_implemented: true,
        accdata_implemented: true,
        accdata: ACCDATA,
        response: Some(respond),
    });
    configure(&mut services);
    let mut env = ConcreteEnvironment::new()
        .with_sequential_atomic_accesses()
        .with_arm64_bindings(bindings)
        .with_arm64_services(services);
    env.set_register(regmap::gpr(10, 64), bits(BASE)).unwrap();
    env.set_register(regmap::gpr(9, 64), bits(0xbeef)).unwrap();
    for lane in 0..8u32 {
        env.set_register(regmap::gpr(lane, 64), bits(SOURCE + u64::from(lane)))
            .unwrap();
    }
    env.initialize_memory_bytes(AddrSpace::Data, &bits(BASE), &[0x55; 64])
        .unwrap();
    env
}

fn run(env: &mut ConcreteEnvironment, word: u32, allowance: usize) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([ARM64_FEATURE_LSC64B], &limits).unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut config = ReferenceEmitterConfig::default();
    config.execution.max_state_deltas = allowance;
    let mut emitter = ReferenceEmitter::new(env, config);
    let result = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    emitter.finish_vm(result)
}

fn assert_access(execution: &ReferenceExecution, kind: MemoryEventKind, order: MemoryOrdering) {
    assert!(
        matches!(&execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
    let access = execution
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                descriptor,
                effects: Some(_),
                ..
            } if descriptor.identity.name.starts_with("aarch64.ls64.") => {
                match &descriptor.memory {
                    OpaqueMemoryBehavior::Events(events) => {
                        assert_eq!(events.len(), 1);
                        events.first()
                    }
                    _ => None,
                }
            }
            _ => None,
        })
        .unwrap();
    assert_eq!(access.kind, kind);
    assert_eq!(access.ordering, order);
    assert_eq!(access.atomicity, ATOMIC);
    assert_eq!(access.data_width, OpaqueBitWidth::Exact(512));
}

fn ordered_cases() {
    for endian in [MemoryEndian::Little, MemoryEndian::Big] {
        for word in [STORE, STORE_STATUS, STORE_ACCDATA] {
            let mut env = environment(endian, true);
            let status = word != STORE;
            let execution = run(&mut env, word, if status { 2 } else { 1 });
            assert_access(&execution, MemoryEventKind::Write, MemoryOrdering::Release);
            let [write] = execution.outcome.state_delta.memory.as_slice() else {
                panic!("expected one 64-byte data mutation");
            };
            assert_eq!(write.address, bits(BASE));
            assert_eq!(write.request.data_width_bits, 512);
            assert_eq!(write.request.ordering, MemoryOrdering::Release);
            assert_eq!(write.request.atomicity, ATOMIC);
            let expected_status = if status { 0 } else { 0xbeef };
            assert_eq!(
                env.register(regmap::gpr(9, 64)).unwrap().low_u64(),
                expected_status
            );

            let load = run(&mut env, LOAD, 8);
            assert_access(&load, MemoryEventKind::Read, MemoryOrdering::Acquire);
            assert!(load.outcome.state_delta.memory.is_empty());
            assert_eq!(load.outcome.state_delta.registers.len(), 8);
            for lane in 0..8u32 {
                let expected = if word == STORE_ACCDATA && lane == 0 {
                    (SOURCE & !0xffff_ffff) | ACCDATA
                } else {
                    SOURCE + u64::from(lane)
                };
                let bytes = if endian == MemoryEndian::Big {
                    expected.to_be_bytes()
                } else {
                    expected.to_le_bytes()
                };
                for (offset, byte) in bytes.into_iter().enumerate() {
                    let address = BASE + u64::from(lane) * 8 + offset as u64;
                    assert_eq!(env.memory_byte(AddrSpace::Data, &bits(address)), Some(byte));
                }
                assert_eq!(
                    env.register(regmap::gpr(lane, 64)).unwrap().low_u64(),
                    expected
                );
            }

            let mut denied = environment(endian, true);
            let denied_result = run(&mut denied, word, 0);
            assert!(matches!(
                denied_result.completion,
                Err(ReferenceCompletionError::Emitter(
                    ReferenceEmitterError::Execution(ReferenceError::LimitExceeded {
                        resource: ExecutionLimit::StateDeltas,
                        limit: 0
                    })
                ))
            ));
            assert!(denied_result.outcome.state_delta.memory.is_empty());
            for offset in 0..64 {
                assert_eq!(
                    denied.memory_byte(AddrSpace::Data, &bits(BASE + offset)),
                    Some(0x55)
                );
            }
            assert_eq!(
                denied.register(regmap::gpr(9, 64)).unwrap().low_u64(),
                0xbeef
            );
        }
    }
    for word in [LOAD, STORE, STORE_STATUS, STORE_ACCDATA] {
        let mut disabled = environment(MemoryEndian::Little, false);
        let rejected = run(&mut disabled, word, 8);
        assert!(matches!(
            rejected.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(_))
        ));
        assert!(rejected.outcome.state_delta.memory.is_empty());
        assert!(rejected.outcome.state_delta.registers.is_empty());
    }
    println!("LSC64B verified 22 directed decoded cases");
}

const TRAP_EL1: &str = "aarch64.ls64.trap_el1";
const TRAP_EL2: &str = "aarch64.ls64.trap_el2";
const TRAP_EL3: &str = "aarch64.ls64.trap_el3";
const UNDEFINED: &str = "aarch64.undefined_instruction";

fn assert_fault(execution: &ReferenceExecution, name: &str, esr: Option<u64>) {
    assert!(
        matches!(&execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == name),
        "expected {name}, got {:?}",
        execution.completion
    );
    let syndrome = execution
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                fault: Some(EnvironmentError::ArchitecturalValueFault { value, .. }),
                ..
            } => Some(value.low_u64()),
            _ => None,
        });
    assert_eq!(syndrome, esr);
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert!(execution.outcome.state_delta.memory.is_empty());
}

fn access_cases() {
    let mut cases = 0;
    for (word, iss, sctlr_bit, hcrx_bit) in [
        (LOAD_BASE, 2, 56, 1),
        (STORE_BASE, 2, 56, 1),
        (STORE_STATUS_BASE, 0, 54, 2),
        (STORE_ACCDATA_BASE, 1, 55, 0),
        (LOAD, 8, 56, 1),
        (STORE, 8, 56, 1),
        (STORE_STATUS, 6, 54, 2),
        (STORE_ACCDATA, 7, 55, 0),
    ] {
        let accdata = matches!(word, STORE_ACCDATA | STORE_ACCDATA_BASE);
        let trap = |target| (target, Some(0x2a00_0000 | iss));
        let el1 = Ls64Enables::from_sctlr(1 << sctlr_bit);
        let el2 = Ls64El2Controls {
            tge: false,
            host_enabled: false,
            sctlr: el1,
            hcrx: Some(Ls64Enables::from_hcrx(1 << hcrx_bit)),
        };
        let guest = Ls64AccessControls {
            current_el: El0,
            sctlr_el1: el1,
            el2: Some(el2),
            el3: None,
        };
        let host = Ls64El2Controls {
            tge: true,
            host_enabled: true,
            hcrx: None,
            ..el2
        };
        let with_el3 = |debug| {
            Some(Ls64El3Controls {
                en_as0: false,
                debug,
            })
        };
        for (access, expected) in [
            (guest, None),
            (Ls64AccessControls::default(), Some(trap(TRAP_EL1))),
            (
                Ls64AccessControls {
                    sctlr_el1: Ls64Enables::default(),
                    ..guest
                },
                Some(trap(TRAP_EL1)),
            ),
            (
                Ls64AccessControls {
                    el2: Some(Ls64El2Controls { tge: true, ..el2 }),
                    ..Default::default()
                },
                Some(trap(TRAP_EL2)),
            ),
            (
                Ls64AccessControls {
                    el2: Some(Ls64El2Controls { hcrx: None, ..el2 }),
                    ..guest
                },
                Some(trap(TRAP_EL2)),
            ),
            (
                Ls64AccessControls {
                    el2: Some(host),
                    ..Default::default()
                },
                None,
            ),
            (
                Ls64AccessControls {
                    el2: Some(Ls64El2Controls {
                        sctlr: Ls64Enables::default(),
                        ..host
                    }),
                    ..guest
                },
                Some(trap(TRAP_EL2)),
            ),
            (
                Ls64AccessControls {
                    current_el: El1,
                    el2: Some(el2),
                    ..Default::default()
                },
                None,
            ),
            (
                Ls64AccessControls {
                    current_el: El1,
                    el2: Some(Ls64El2Controls {
                        hcrx: Some(Ls64Enables::default()),
                        ..el2
                    }),
                    ..guest
                },
                Some(trap(TRAP_EL2)),
            ),
            (
                Ls64AccessControls {
                    current_el: El2,
                    el2: Some(host),
                    ..Default::default()
                },
                None,
            ),
            (
                Ls64AccessControls {
                    current_el: El3,
                    el3: with_el3(Ls64El3Debug::UndefinedBeforeLowerTraps),
                    ..Default::default()
                },
                None,
            ),
            (
                Ls64AccessControls {
                    current_el: El2,
                    el3: with_el3(Ls64El3Debug::Inactive),
                    ..guest
                },
                accdata.then(|| trap(TRAP_EL3)),
            ),
            (
                Ls64AccessControls {
                    current_el: El2,
                    el3: with_el3(Ls64El3Debug::UndefinedAtEl3Trap),
                    ..guest
                },
                accdata.then_some((UNDEFINED, None)),
            ),
            (
                Ls64AccessControls {
                    el3: with_el3(Ls64El3Debug::UndefinedAtEl3Trap),
                    ..Default::default()
                },
                Some(trap(TRAP_EL1)),
            ),
            (
                Ls64AccessControls {
                    el3: with_el3(Ls64El3Debug::UndefinedBeforeLowerTraps),
                    ..Default::default()
                },
                Some(if accdata {
                    (UNDEFINED, None)
                } else {
                    trap(TRAP_EL1)
                }),
            ),
        ] {
            let mut env = environment_with(MemoryEndian::Little, true, |state| {
                state.ls64_access = Some(access);
            });
            let execution = run(&mut env, word, 8);
            if let Some((name, esr)) = expected {
                assert_fault(&execution, name, esr);
                assert_eq!(execution.outcome.stats.register_reads, 0);
                assert_eq!(execution.outcome.stats.opaque_invocations, 1);
            } else {
                let kind = if matches!(word, LOAD | LOAD_BASE) {
                    MemoryEventKind::Read
                } else {
                    MemoryEventKind::Write
                };
                let ordering = match (iss >= 6, kind) {
                    (true, MemoryEventKind::Read) => MemoryOrdering::Acquire,
                    (true, _) => MemoryOrdering::Release,
                    (false, _) => MemoryOrdering::Relaxed,
                };
                assert_access(&execution, kind, ordering);
            }
            cases += 1;
        }

        for (access, address, enforce_sp_alignment, name, esr) in [
            (
                guest,
                BASE + 1,
                true,
                "aarch64.sp.alignment",
                Some(0x9a00_0000),
            ),
            (guest, BASE + 1, false, "aarch64.ls64.alignment", None),
            (guest, BASE + 16, true, "aarch64.ls64.alignment", None),
            (
                Ls64AccessControls::default(),
                BASE + 1,
                true,
                TRAP_EL1,
                Some(0x2a00_0000 | iss),
            ),
        ] {
            let mut env = environment_with(MemoryEndian::Little, true, |state| {
                state.ls64_access = Some(access);
                state.memory.as_mut().unwrap().enforce_sp_alignment = enforce_sp_alignment;
            });
            env.set_register(regmap::REG_SP, bits(address)).unwrap();
            let word_with_sp = (word & !(31 << 5)) | (31 << 5);
            assert_fault(&run(&mut env, word_with_sp, 8), name, esr);
            cases += 1;
        }
    }

    let mut disabled = environment_with(MemoryEndian::Little, false, |state| {
        state.ls64_access = Some(Ls64AccessControls::default());
    });
    assert_fault(&run(&mut disabled, LOAD, 8), UNDEFINED, None);

    let mut overridden = environment_with(MemoryEndian::Little, true, |state| {
        state.ls64_access = Some(Ls64AccessControls::default());
        state.extensions.insert(
            ("aarch64.ls64.controls".into(), 0),
            ExtensionBinding {
                inputs: vec![32],
                outputs: vec![64; 3],
                max_mutations: 0,
                state: Vec::new(),
                execute: allow_controls,
            },
        );
    });
    assert_access(
        &run(&mut overridden, LOAD, 8),
        MemoryEventKind::Read,
        MemoryOrdering::Acquire,
    );
    println!("LS64 verified {} directed decoded access cases", cases + 2);
}

fn allow_controls(
    _: &mut Vec<u8>,
    _: &mut dyn GuestEnvironment,
    invocation: OpaqueInvocation<'_>,
) -> Result<OpaqueResult, EnvironmentError> {
    assert_eq!(invocation.arguments[0].low_u64(), u64::from(LOAD));
    Ok(OpaqueResult {
        outputs: vec![bits(0); 3],
        effects: Some(StateDelta::default()),
        fault: None,
    })
}

fn main() {
    ordered_cases();
    access_cases();
}
