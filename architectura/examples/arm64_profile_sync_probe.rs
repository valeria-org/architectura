//! Check decoded PSB and TSB feature admission and fine-grained trap syndromes.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    unprivileged::ExceptionLevel,
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        profile_sync::{El3Controls, Policy, ProfilingControls, TraceControls},
        ExtensionBinding, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, OpaqueResult, ReferenceCompletion,
    ReferenceCompletionError, ReferenceEmitter, ReferenceEmitterConfig, ReferenceEmitterError,
    ReferenceError, ReferenceExecution, ReferenceTraceEvent, StateDelta,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, FaultClass, FaultTrigger, LiftCtx,
    NoDecodeState, NoState, ResourceLimits,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const PSB: u32 = 0xd503_223f;
const TSB: u32 = 0xd503_225f;
const PC: u64 = 0x1000;
const PSB_BINDING: &str = "aarch64.hint.psb";
const TSB_BINDING: &str = "aarch64.system.tsb.binding";
static CALLBACKS: AtomicUsize = AtomicUsize::new(0);

fn run(services: State, word: u32) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([], &limits).unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services);
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: PC,
            next_va: PC + 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    emitter.finish_vm(result)
}

#[derive(Clone, Copy)]
enum Outcome {
    Nop,
    Trap,
    Guest,
}

fn assert_admission(label: &str, policy: Policy, word: u32, outcome: Outcome) {
    let mut services = State::default();
    services.profile_sync = policy;
    let run = run(services, word);
    assert_eq!(run.outcome.state_delta, StateDelta::default(), "{label}");
    match (outcome, &run.completion) {
        (Outcome::Nop, Ok(ReferenceCompletion::Control(_))) => {}
        (Outcome::Trap, Ok(ReferenceCompletion::ArchitecturalExit(exit))) => {
            let (name, esr) = match word {
                PSB => ("aarch64.hint.psb.trap.el2", 0x2a00_0003),
                TSB => ("aarch64.hint.tsb.trap.el2", 0x2a00_0004),
                _ => unreachable!(),
            };
            assert_eq!(exit.kind.name, name, "{label}");
            assert_eq!(exit.kind.class, FaultClass::Fault, "{label}");
            assert_eq!(exit.kind.trigger, FaultTrigger::Privileged, "{label}");
            assert!(
                run.trace.iter().any(|event| matches!(
                    event,
                    ReferenceTraceEvent::FaultWithValue { kind, value }
                        if *kind == exit.kind && value.bits() == 32 && value.low_u64() == esr
                )),
                "{label}"
            );
        }
        (
            Outcome::Guest,
            Err(ReferenceCompletionError::Emitter(ReferenceEmitterError::Execution(
                ReferenceError::Environment(EnvironmentError::Unsupported { .. }),
            ))),
        ) => {}
        _ => panic!("{label}, {word:08x}: {run:?}"),
    }
}

fn main() {
    use ExceptionLevel::{El0, El1, El2, El3};
    use Outcome::{Guest, Nop, Trap};
    let psb = ProfilingControls {
        implemented: true,
        fgt: true,
        spe_v1p5: true,
        trap_instruction: true,
    };
    let tsb = TraceControls {
        implemented: true,
        fgt2: true,
        trbe_v1p1: true,
        trap_instruction: true,
    };
    let base = Policy {
        current_el: El1,
        el2_enabled: true,
        profiling: Some(psb),
        trace: Some(tsb),
        ..Policy::default()
    };
    let cases = [
        ("EL1", base, Trap, Trap),
        (
            "EL0",
            Policy {
                current_el: El0,
                ..base
            },
            Trap,
            Trap,
        ),
        (
            "EL2",
            Policy {
                current_el: El2,
                ..base
            },
            Guest,
            Guest,
        ),
        (
            "EL3",
            Policy {
                current_el: El3,
                ..base
            },
            Guest,
            Guest,
        ),
        (
            "EL2 disabled",
            Policy {
                el2_enabled: false,
                ..base
            },
            Guest,
            Guest,
        ),
        (
            "host",
            Policy {
                in_host: true,
                ..base
            },
            Guest,
            Guest,
        ),
        (
            "both EL3 enables clear",
            Policy {
                el3: Some(El3Controls::default()),
                ..base
            },
            Guest,
            Guest,
        ),
        (
            "FGTEn only",
            Policy {
                el3: Some(El3Controls {
                    fgt_en: true,
                    fgt_en2: false,
                }),
                ..base
            },
            Trap,
            Guest,
        ),
        (
            "FGTEn2 only",
            Policy {
                el3: Some(El3Controls {
                    fgt_en: false,
                    fgt_en2: true,
                }),
                ..base
            },
            Guest,
            Trap,
        ),
        (
            "no SPE",
            Policy {
                profiling: Some(ProfilingControls {
                    implemented: false,
                    ..psb
                }),
                ..base
            },
            Nop,
            Trap,
        ),
        (
            "no TRF",
            Policy {
                trace: Some(TraceControls {
                    implemented: false,
                    ..tsb
                }),
                ..base
            },
            Trap,
            Nop,
        ),
        (
            "no SPEv1p5",
            Policy {
                profiling: Some(ProfilingControls {
                    spe_v1p5: false,
                    ..psb
                }),
                ..base
            },
            Guest,
            Trap,
        ),
        (
            "no TRBEv1p1",
            Policy {
                trace: Some(TraceControls {
                    trbe_v1p1: false,
                    ..tsb
                }),
                ..base
            },
            Trap,
            Guest,
        ),
        (
            "no FGT",
            Policy {
                profiling: Some(ProfilingControls { fgt: false, ..psb }),
                ..base
            },
            Guest,
            Trap,
        ),
        (
            "no FGT2",
            Policy {
                trace: Some(TraceControls { fgt2: false, ..tsb }),
                ..base
            },
            Trap,
            Guest,
        ),
        (
            "PSBCSYNC clear",
            Policy {
                profiling: Some(ProfilingControls {
                    trap_instruction: false,
                    ..psb
                }),
                ..base
            },
            Guest,
            Trap,
        ),
        (
            "TSBCSYNC clear",
            Policy {
                trace: Some(TraceControls {
                    trap_instruction: false,
                    ..tsb
                }),
                ..base
            },
            Trap,
            Guest,
        ),
        ("unconfigured", Policy::default(), Guest, Guest),
    ];
    for (label, policy, psb, tsb) in cases {
        assert_admission(label, policy, PSB, psb);
        assert_admission(label, policy, TSB, tsb);
    }

    let mut services = State::default();
    services.profile_sync = base;
    for (name, inputs) in [
        (PSB_BINDING, vec![]),
        (TSB_BINDING, vec![32, 64, 64, 64, 64]),
    ] {
        services.extensions.insert(
            (name.to_owned(), 0),
            ExtensionBinding {
                inputs,
                outputs: Vec::new(),
                max_mutations: 0,
                state: Vec::new(),
                execute: |_, _, i| {
                    assert_eq!(i.descriptor.identity.revision, 0);
                    let values = i
                        .arguments
                        .iter()
                        .map(BitVector::low_u64)
                        .collect::<Vec<_>>();
                    match i.descriptor.identity.name.as_str() {
                        PSB_BINDING => assert!(values.is_empty()),
                        TSB_BINDING => assert_eq!(values, [u64::from(TSB), 0, 0, PC, PC + 4]),
                        _ => unreachable!(),
                    }
                    CALLBACKS.fetch_add(1, Ordering::Relaxed);
                    Ok(OpaqueResult {
                        outputs: Vec::new(),
                        effects: Some(StateDelta::default()),
                        fault: None,
                    })
                },
            },
        );
    }
    for word in [PSB, TSB] {
        let run = run(services.clone(), word);
        assert!(
            matches!(run.completion, Ok(ReferenceCompletion::Control(_))),
            "{run:?}"
        );
    }
    assert_eq!(CALLBACKS.load(Ordering::Relaxed), 2);
    println!(
        "profiling and trace synchronization: 36 admission cases and two revision-0 callbacks passed"
    );
}
