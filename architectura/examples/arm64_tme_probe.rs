//! Check decoded A64 TME effects and the finite checkpoint metadata.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    regmap::gpr,
    tme::{
        Access, AccessControls, Continuation, El2Controls, Instruction, Operation, StartControl,
        TransactionState,
    },
    unprivileged::ExceptionLevel,
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest, BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution, ReferenceTraceEvent,
};
use architectura_core::{
    BinaryMode, ControlDestination, ControlGuard, ControlSuccessorRole, ControlTarget,
    DecodeContext, Decoder, EnabledFeatures, LiftCtx, NoDecodeState, NoState, ReservationId,
    ResourceLimits,
};

const START: u32 = 0xd523_3060;
const CANCEL: u32 = 0xd460_0000;
const COMMIT: u32 = 0xd503_307f;
const TEST: u32 = 0xd523_3160;
const PC: u64 = 0x1000;

fn execute(word: u32, access: AccessControls) -> (ConcreteEnvironment, ReferenceExecution) {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([], &limits).unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, &decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut guest = aarch64_guest::State::default();
    guest.tme = Some(aarch64_guest::tme::Policy {
        access,
        branch_recording_allowed: false,
    });
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(guest);
    env.set_register(gpr(7, 64), BitVector::from_u64(0x55, 64).unwrap())
        .unwrap();
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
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
    let execution = emitter.finish_vm(lifted);
    (env, execution)
}

fn no_mutations(execution: &ReferenceExecution) {
    assert_eq!(execution.outcome.state_delta, Default::default());
}

fn assert_undefined(execution: &ReferenceExecution) {
    let Ok(ReferenceCompletion::ArchitecturalExit(exit)) = execution.completion else {
        panic!("expected undefined, found {:?}", execution.completion);
    };
    assert_eq!(exit.kind, arm64::programs::AARCH64_UNDEFINED_INSTRUCTION);
    no_mutations(execution);
}

fn check_reference() {
    let trivial = AccessControls {
        implemented: true,
        current_el: ExceptionLevel::El3,
        start: StartControl::ForceTrivial,
        ..AccessControls::default()
    };
    let (env, observation) = execute(START | 7, trivial);
    assert!(
        matches!(observation.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        observation.completion
    );
    assert_eq!(env.register(gpr(7, 64)).unwrap().low_u64(), 1 << 24);
    assert_eq!(
        observation.outcome.state_delta.reservation_clears,
        [ReservationId(0)]
    );
    assert_eq!(observation.outcome.state_delta.registers.len(), 1);
    assert!(observation.outcome.state_delta.memory.is_empty());
    assert!(matches!(
        observation.outcome.events.as_slice(),
        [
            ExecutionEvent::Opaque { effects: Some(effects), .. },
            ExecutionEvent::RegisterWrite(_)
        ] if effects.reservation_clears == [ReservationId(0)]
    ));

    let (env, observation) = execute(START | 31, trivial);
    assert!(matches!(
        observation.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(env.register(gpr(7, 64)).unwrap().low_u64(), 0x55);
    assert!(observation.outcome.state_delta.registers.is_empty());
    assert_eq!(
        observation.outcome.state_delta.reservation_clears,
        [ReservationId(0)]
    );

    let (env, observation) = execute(TEST | 7, trivial);
    assert!(matches!(
        observation.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(env.register(gpr(7, 64)).unwrap().low_u64(), 0);
    assert!(observation
        .outcome
        .state_delta
        .reservation_clears
        .is_empty());

    let (_, observation) = execute(CANCEL | 0xabcd << 5, trivial);
    let Ok(ReferenceCompletion::Control(control)) = &observation.completion else {
        panic!(
            "expected TCANCEL fallthrough, found {:?}",
            observation.completion
        );
    };
    assert!(control.edges().unwrap().successors().iter().any(|edge| {
        edge.role() == ControlSuccessorRole::NotTaken
            && matches!(edge.guard(), ControlGuard::Unless(value) if value.low_u64() == 0)
            && matches!(
                edge.destination(),
                ControlDestination::Target(ControlTarget::Direct(target)) if *target == PC + 4
            )
    }));
    no_mutations(&observation);
    assert_undefined(&execute(COMMIT, trivial).1);

    let trap = AccessControls {
        start: StartControl::Trap,
        current_el: ExceptionLevel::El0,
        el2: Some(El2Controls {
            tme: true,
            tge: true,
        }),
        ..trivial
    };
    let (_, observation) = execute(START | 7, trap);
    let Ok(ReferenceCompletion::ArchitecturalExit(exit)) = observation.completion else {
        panic!("expected TSTART trap, found {:?}", observation.completion);
    };
    assert_eq!(exit.kind.name, "aarch64.tstart.trap_el2");
    assert!(observation.trace.iter().any(|event| matches!(
        event,
        ReferenceTraceEvent::FaultWithValue { value, .. }
            if value.bits() == 32 && value.low_u64() == (0x6e00_0000 | 7 << 5)
    )));
    no_mutations(&observation);

    for word in [START | 7, TEST | 7, CANCEL, COMMIT] {
        assert_undefined(&execute(word, AccessControls::default()).1);
        assert_undefined(
            &execute(
                word,
                AccessControls {
                    scr_el3_tme: Some(false),
                    ..trap
                },
            )
            .1,
        );
        assert_undefined(
            &execute(
                word,
                AccessControls {
                    el2: Some(El2Controls {
                        tme: false,
                        tge: true,
                    }),
                    ..trap
                },
            )
            .1,
        );
    }
}

fn check_admission() {
    use ExceptionLevel::{El0, El1, El2, El3};
    use StartControl::{ForceTrivial, TrackTransaction, Trap};

    // Enumerate the effective input domain over the rules in DDI0617 B3.1.
    for implemented in [false, true] {
        for (number, current_el) in [El0, El1, El2, El3].into_iter().enumerate() {
            for scr_el3_tme in [None, Some(false), Some(true)] {
                for el2 in [
                    None,
                    Some(El2Controls {
                        tme: false,
                        tge: false,
                    }),
                    Some(El2Controls {
                        tme: false,
                        tge: true,
                    }),
                    Some(El2Controls {
                        tme: true,
                        tge: false,
                    }),
                    Some(El2Controls {
                        tme: true,
                        tge: true,
                    }),
                ] {
                    let mut enabled = [implemented; 4];
                    if scr_el3_tme == Some(false) {
                        enabled[..3].fill(false);
                    }
                    if el2.is_some_and(|controls| !controls.tme) {
                        enabled[..2].fill(false);
                    }
                    let lower_trap = if el2.is_some_and(|controls| controls.tge) {
                        El2
                    } else {
                        El1
                    };
                    let target = [lower_trap, lower_trap, El2, El3][number];
                    for start in [Trap, ForceTrivial, TrackTransaction] {
                        let controls = AccessControls {
                            implemented,
                            current_el,
                            scr_el3_tme,
                            el2,
                            start,
                        };
                        for instruction in [
                            Instruction::Test { destination: 3 },
                            Instruction::Cancel { immediate: 0 },
                            Instruction::Commit,
                        ] {
                            let expected = if enabled[number] {
                                Access::Execute
                            } else {
                                Access::Undefined
                            };
                            assert_eq!(controls.resolve(instruction), expected);
                        }
                        for destination in 0..32 {
                            let expected = match (enabled[number], start) {
                                (false, _) => Access::Undefined,
                                (true, Trap) => Access::Trap {
                                    target,
                                    esr: 0x6e00_0000 + (u32::from(destination) << 5),
                                },
                                (true, ForceTrivial) => Access::ForceTrivial,
                                (true, TrackTransaction) => Access::Execute,
                            };
                            assert_eq!(
                                controls.resolve(Instruction::Start { destination }),
                                expected
                            );
                        }
                    }
                }
            }
        }
    }
}

fn check_checkpoint_metadata() {
    let start = Instruction::Start { destination: 7 };
    let test = Instruction::Test { destination: 9 };
    let Operation::StartOuter { outer, next } =
        TransactionState::default().operation(start, PC + 4)
    else {
        panic!("expected an outer checkpoint");
    };
    assert_eq!(
        outer,
        Continuation {
            pc: PC + 4,
            destination: 7
        }
    );

    let mut state = next;
    for depth in 1..=u8::MAX {
        assert_eq!(
            state.operation(test, PC),
            Operation::ReadDepth {
                destination: 9,
                depth
            }
        );
        assert_eq!(
            state.operation(Instruction::Cancel { immediate: 0x8002 }, PC),
            Operation::Abort {
                outer,
                status: 0x1_8002
            }
        );
        let nested = state.operation(Instruction::Start { destination: 11 }, PC);
        if depth == u8::MAX {
            assert_eq!(
                nested,
                Operation::Abort {
                    outer,
                    status: 1 << 21
                }
            );
        } else {
            let Operation::StartNested {
                destination: 11,
                next,
            } = nested
            else {
                panic!("expected a nested start at depth {depth}");
            };
            assert_eq!(
                next.operation(Instruction::Commit, PC),
                Operation::CommitNested { next: state }
            );
            state = next;
        }
    }
    assert_eq!(
        next.operation(Instruction::Commit, PC),
        Operation::CommitOuter
    );

    for immediate in 0..=u16::MAX {
        assert_eq!(
            Instruction::from_word(CANCEL | (u32::from(immediate) << 5)),
            Some(Instruction::Cancel { immediate })
        );
        let status = Instruction::cancellation_status(immediate);
        assert_eq!(status >> 16, 1);
        assert_eq!(status & 0x7fff, u64::from(immediate & 0x7fff));
        assert_eq!(status & 0x8000, u64::from(immediate & 0x8000));
    }
}

fn main() {
    check_reference();
    check_admission();
    check_checkpoint_metadata();
    println!("Verified decoded TME faults, monitor effects, access controls, all depths and all cancel operands");
}
