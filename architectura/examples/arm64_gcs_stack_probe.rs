//! Decoded concrete GCS push/pop validation and architectural fault prefixes.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    gcs::{
        exception_link_register, saved_program_status, stack_pointer, AtomicStackLocation,
        ExceptionControls, StackControls, StackMemoryType, EXLOCK, MEMORY_CLASS,
        STACK_SWITCH_MEMORY_CLASS,
    },
    ordering::gcs::Barrier as GcsBarrier,
    regmap,
    release_scope::ProgramPoint,
    unprivileged::ExceptionLevel::{El0, El1, El2, El3},
    A64, ARM64_FEATURE_GCS, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        gcs::{
            StackAccess, StackCompareExchangeAccess, StackCompareExchangeCompletion,
            StackCompareExchangeOutcome, StackCompareExchangePolicy, StackMapping, StackPolicy,
        },
        ExtensionBinding, GuestEnvironment, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, MemoryAccessKind,
    MemoryDelta, OpaqueGcsCompareExchange, OpaqueMemoryOrder, OpaqueResult, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution, RegisterEnvironment, StateDelta,
};
use architectura_core::{
    AddrSpace, AtomicDomain, AtomicScope, BinaryMode, ControlDestination, ControlTarget,
    DecodeContext, Decoder, EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView,
    LiftCtx, MemoryAccessClass, MemoryAccessRequest, MemoryEndian, MemoryEventKind, NoDecodeState,
    NoState, ReservationId, ResourceLimits,
};
use std::sync::atomic::{AtomicU64, Ordering};

const PUSH_M: u32 = 0xd50b_7700;
const POP_M: u32 = 0xd52b_7720;
const POP_X: u32 = 0xd508_77df;
const PUSH_X: u32 = 0xd508_779f;
const POP_CX: u32 = 0xd508_77bf;
const SWITCH_1: u32 = 0xd50b_7740;
const SWITCH_2: u32 = 0xd52b_7760;
const EXCEPTION_RECORD: [u64; 4] = [9, 0x4455, 0x6677, 0x8899];
const EXCEPTION_CONTROLS: ExceptionControls = ExceptionControls {
    exlock_enabled: true,
    el1_fgt_traps_to_el2: false,
};
const VA: u64 = 0x100000;
const TAGGED_VA: u64 = 0x0100_0000_0010_0000;
const PA: u64 = 0x40a0_0000;
const PAYLOAD: u64 = 0x0102_0304_0506_0708;
const CONTROLS: StackControls = StackControls {
    implemented: true,
    current_el: El1,
    enabled: true,
    pushm_enabled: true,
    el0_traps_to_el2: false,
    el1_pushm_fgt_traps_to_el2: false,
};
static DENIED_ADDRESS: AtomicU64 = AtomicU64::new(u64::MAX);

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn resolve(access: StackAccess) -> Result<StackMapping, EnvironmentError> {
    let virtual_address = access.logical_address & 0x00ff_ffff_ffff_ffff;
    assert!((VA..VA + 32).contains(&virtual_address));
    Ok(StackMapping {
        virtual_address,
        backing_address: PA + virtual_address - VA,
        permitted: virtual_address != DENIED_ADDRESS.load(Ordering::Relaxed),
    })
}

fn environment() -> ConcreteEnvironment {
    ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
}

fn run(env: &mut ConcreteEnvironment, word: u32) -> ReferenceExecution {
    run_with_gcs(env, word, false)
}

fn run_with_gcs(env: &mut ConcreteEnvironment, word: u32, implemented: bool) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features =
        EnabledFeatures::try_from_iter(implemented.then_some(ARM64_FEATURE_GCS), &limits).unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    emitter.finish_vm(result)
}

fn setup(
    controls: StackControls,
    pointer: u64,
    record: u64,
    endian: MemoryEndian,
) -> ConcreteEnvironment {
    let mut env = environment().with_arm64_gcs_stack(StackPolicy {
        controls,
        endian,
        translate: resolve,
    });
    for level in [El0, El1, El2, El3] {
        env.set_register(stack_pointer(level), bits(0x5678))
            .unwrap();
    }
    env.set_register(stack_pointer(controls.current_el), bits(pointer))
        .unwrap();
    env.set_register(regmap::gpr(2, 64), bits(PAYLOAD)).unwrap();
    let record = if endian == MemoryEndian::Big {
        record.to_be_bytes()
    } else {
        record.to_le_bytes()
    };
    env.initialize_memory_bytes(AddrSpace::Data, &bits(PA), &record)
        .unwrap();
    env.initialize_memory_bytes(AddrSpace::Data, &bits(PA + 8), &[0xc7; 24])
        .unwrap();
    env
}

fn assert_exit(execution: &ReferenceExecution, name: &str, esr: Option<u64>) {
    assert!(
        matches!(&execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == name),
        "expected {name}, got {:?}",
        execution.completion
    );
    let actual_esr = execution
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
    assert_eq!(actual_esr, esr);
}

fn assert_fault(execution: &ReferenceExecution, name: &str, esr: Option<u64>) {
    assert_exit(execution, name, esr);
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert!(execution.outcome.state_delta.memory.is_empty());
}

fn assert_reads(execution: &ReferenceExecution, successes: usize, faulted: bool, address: u64) {
    let trace = execution
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                memory_trace: Some(trace),
                ..
            } => Some(trace),
            _ => None,
        })
        .unwrap();
    assert_eq!(trace.accesses.len(), successes + usize::from(faulted));
    for (index, access) in trace.accesses.iter().enumerate() {
        let offset = index as u64 * 8;
        assert_eq!(access.kind, MemoryAccessKind::Load);
        assert_eq!(access.logical_address.low_u64(), address + offset);
        assert_eq!(access.virtual_address.low_u64(), VA + offset);
        assert_eq!(access.transfer_offset, offset);
        assert_eq!(access.request.class, MEMORY_CLASS);
        assert_eq!(access.outcome.is_ok(), index < successes);
    }
}

fn push_records() {
    for (word, endian, expected) in [
        (PUSH_M | 2, MemoryEndian::Little, PAYLOAD),
        (PUSH_M | 31, MemoryEndian::Big, 0),
    ] {
        let mut env = setup(CONTROLS, TAGGED_VA + 8, 0x1234, endian);
        let execution = run(&mut env, word);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            execution.completion
        );
        assert_eq!(execution.outcome.state_delta.memory.len(), 1);
        let write = &execution.outcome.state_delta.memory[0];
        assert_eq!(write.address.low_u64(), PA);
        assert_eq!(write.request.class, MEMORY_CLASS);
        assert_eq!(write.value.low_u64(), expected);
        assert_eq!(execution.outcome.state_delta.registers.len(), 1);
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            TAGGED_VA
        );
        assert_eq!(
            env.read_register(stack_pointer(El2)).unwrap().low_u64(),
            0x5678
        );
    }
    let disabled = StackControls {
        enabled: false,
        ..CONTROLS
    };
    let mut env = setup(disabled, VA + 8, 0, MemoryEndian::Little);
    let execution = run(&mut env, PUSH_M | 2);
    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert!(execution.outcome.state_delta.memory.is_empty());

    let fgt = StackControls {
        el1_pushm_fgt_traps_to_el2: true,
        ..CONTROLS
    };
    for (controls, name) in [
        (
            StackControls {
                pushm_enabled: false,
                ..fgt
            },
            "aarch64.gcs.pushm.trap_el1",
        ),
        (fgt, "aarch64.gcs.pushm.trap_el2"),
        (
            StackControls {
                current_el: El0,
                pushm_enabled: false,
                el0_traps_to_el2: true,
                ..CONTROLS
            },
            "aarch64.gcs.pushm.trap_el2",
        ),
    ] {
        let mut env = setup(controls, VA + 8, 0, MemoryEndian::Little);
        let execution = run(&mut env, PUSH_M | 2);
        assert_fault(&execution, name, Some(0x6210_dc4e));
    }

    DENIED_ADDRESS.store(VA, Ordering::Relaxed);
    let mut env = setup(CONTROLS, VA + 8, 0, MemoryEndian::Little);
    assert_fault(&run(&mut env, PUSH_M | 2), "aarch64.gcs.permission", None);
    assert_eq!(
        env.read_register(stack_pointer(El1)).unwrap().low_u64(),
        VA + 8
    );
    DENIED_ADDRESS.store(u64::MAX, Ordering::Relaxed);
}

fn pop_procedure_records() {
    // Neither Xt nor GCSPR need a backing register when GCS is disabled.
    let mut env = environment().with_arm64_gcs_stack(StackPolicy {
        controls: StackControls {
            enabled: false,
            ..CONTROLS
        },
        endian: MemoryEndian::Little,
        translate: resolve,
    });
    let execution = run(&mut env, POP_M | 2);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
    assert!(env.read_register(regmap::gpr(2, 64)).is_err());
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert_reads(&execution, 0, false, VA);

    for (rt, expected_writes) in [(2, 2), (31, 1)] {
        let mut env = setup(CONTROLS, TAGGED_VA, 0x8764, MemoryEndian::Big);
        let execution = run(&mut env, POP_M | rt);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            execution.completion
        );
        assert_eq!(
            execution.outcome.state_delta.registers.len(),
            expected_writes
        );
        assert_reads(&execution, 1, false, TAGGED_VA);
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            TAGGED_VA + 8
        );
        assert_eq!(
            env.read_register(regmap::gpr(2, 64)).unwrap().low_u64(),
            if rt == 2 { 0x8764 } else { PAYLOAD }
        );
    }

    for (controls, name) in [
        (CONTROLS, "aarch64.gcs.data_check_el1"),
        (
            StackControls {
                current_el: El0,
                el0_traps_to_el2: true,
                ..CONTROLS
            },
            "aarch64.gcs.data_check_el2",
        ),
    ] {
        let mut env = setup(controls, VA, 0x8765, MemoryEndian::Little);
        let execution = run(&mut env, POP_M | 2);
        assert_fault(&execution, name, Some(0xb600_0041));
        assert_reads(&execution, 1, false, VA);
        assert_eq!(
            env.read_register(regmap::gpr(2, 64)).unwrap().low_u64(),
            PAYLOAD
        );
    }
}

fn pop_exception_records() {
    let mut env = setup(CONTROLS, VA, 9, MemoryEndian::Little);
    let execution = run(&mut env, POP_X);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
    assert_reads(&execution, 4, false, VA);
    assert_eq!(
        env.read_register(stack_pointer(El1)).unwrap().low_u64(),
        VA + 32
    );
    for prefix in 0..4 {
        DENIED_ADDRESS.store(VA + prefix as u64 * 8, Ordering::Relaxed);
        let mut env = setup(CONTROLS, TAGGED_VA, 9, MemoryEndian::Little);
        let execution = run(&mut env, POP_X);
        assert_fault(&execution, "aarch64.gcs.permission", None);
        assert_reads(&execution, prefix, true, TAGGED_VA);
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            TAGGED_VA
        );
    }
    // Invalid marker wins over a later denied read.
    let mut env = setup(CONTROLS, VA, 0x19, MemoryEndian::Little);
    let execution = run(&mut env, POP_X);
    assert_fault(&execution, "aarch64.gcs.data_check_el1", Some(0xb600_03e9));
    assert_reads(&execution, 1, false, VA);
    DENIED_ADDRESS.store(u64::MAX, Ordering::Relaxed);

    for (word, controls) in [
        (
            POP_X,
            StackControls {
                current_el: El0,
                ..CONTROLS
            },
        ),
        (
            POP_X,
            StackControls {
                implemented: false,
                ..CONTROLS
            },
        ),
        ((POP_X & !31) | 9, CONTROLS),
    ] {
        let mut env = setup(controls, VA, 9, MemoryEndian::Little);
        let execution = run(&mut env, word);
        assert_fault(&execution, "aarch64.undefined_instruction", None);
        assert_reads(&execution, 0, false, VA);
    }
}

fn preserve_revision_zero() {
    let mut services = State::default();
    services.extensions.insert(
        ("aarch64.system.gcspopm.binding".to_owned(), 0),
        ExtensionBinding {
            inputs: vec![32, 64, 64, 64, 64],
            outputs: vec![64],
            max_mutations: 0,
            state: Vec::new(),
            execute: |_, _, i| {
                assert_eq!(i.descriptor.identity.revision, 0);
                assert_eq!(i.descriptor.outputs.len(), 1);
                Ok(OpaqueResult {
                    outputs: vec![bits(PAYLOAD)],
                    effects: Some(StateDelta::default()),
                    fault: None,
                })
            },
        },
    );
    let mut env = environment().with_arm64_services(services);
    let execution = run(&mut env, POP_M | 2);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
    assert_eq!(
        env.read_register(regmap::gpr(2, 64)).unwrap().low_u64(),
        PAYLOAD
    );
}

fn setup_exception(
    controls: StackControls,
    exception: ExceptionControls,
    pointer: u64,
    locked: bool,
) -> ConcreteEnvironment {
    let mut env = setup(controls, pointer, 0, MemoryEndian::Little)
        .with_arm64_gcs_exception_controls(exception);
    env.set_register(EXLOCK, BitVector::from_u64(u64::from(locked), 1).unwrap())
        .unwrap();
    if let Some(register) = exception_link_register(controls.current_el) {
        env.set_register(register, bits(EXCEPTION_RECORD[1]))
            .unwrap();
    }
    if let Some(register) = saved_program_status(controls.current_el) {
        env.set_register(register, bits(EXCEPTION_RECORD[2]))
            .unwrap();
    }
    env.set_register(regmap::REG_LR, bits(EXCEPTION_RECORD[3]))
        .unwrap();
    env
}

fn assert_pointer_and_exlock(env: &mut ConcreteEnvironment, pointer: u64, locked: bool) {
    assert_eq!(
        env.read_register(stack_pointer(El1)).unwrap().low_u64(),
        pointer
    );
    assert_eq!(
        env.read_register(EXLOCK).unwrap().low_u64(),
        u64::from(locked)
    );
}

fn assert_exception_writeback(execution: &ReferenceExecution) {
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
    let registers = &execution.outcome.state_delta.registers;
    assert_eq!(registers.len(), 2);
    assert_eq!(registers[0].register, stack_pointer(El1));
    assert_eq!(registers[1].register, EXLOCK);
}

fn assert_exception_stores(execution: &ReferenceExecution, count: usize) {
    let memory = &execution.outcome.state_delta.memory;
    assert_eq!(memory.len(), count);
    for (index, store) in memory.iter().enumerate() {
        let word = 3 - index;
        assert_eq!(store.address.low_u64(), PA + word as u64 * 8);
        assert_eq!(store.value.low_u64(), EXCEPTION_RECORD[word]);
        assert_eq!(store.request.class, MEMORY_CLASS);
    }
}

fn seed_exception_record(env: &mut ConcreteEnvironment, bad_word: Option<usize>) {
    for (index, word) in EXCEPTION_RECORD.into_iter().enumerate() {
        let value = if Some(index) == bad_word {
            word ^ 1
        } else {
            word
        };
        env.initialize_memory_bytes(
            AddrSpace::Data,
            &bits(PA + index as u64 * 8),
            &value.to_le_bytes(),
        )
        .unwrap();
    }
}

fn exception_record_round_trip() {
    let mut env = setup_exception(CONTROLS, EXCEPTION_CONTROLS, TAGGED_VA + 32, true);
    let pushed = run(&mut env, PUSH_X);
    assert_exception_writeback(&pushed);
    assert_exception_stores(&pushed, 4);
    assert_pointer_and_exlock(&mut env, TAGGED_VA, false);
    let popped = run(&mut env, POP_CX);
    assert_exception_writeback(&popped);
    assert_reads(&popped, 4, false, TAGGED_VA);
    assert_pointer_and_exlock(&mut env, TAGGED_VA + 32, true);

    // GetCurrentEXLOCKEN can be false, including while halted or restarting.
    let mut env = setup_exception(CONTROLS, ExceptionControls::default(), VA, true);
    seed_exception_record(&mut env, None);
    let popped = run(&mut env, POP_CX);
    assert_exception_writeback(&popped);
    assert_pointer_and_exlock(&mut env, VA + 32, false);
}

fn exception_record_fault_prefixes() {
    for completed in 0..4 {
        let denied = VA + (3 - completed) as u64 * 8;
        DENIED_ADDRESS.store(denied, Ordering::Relaxed);
        let mut env = setup_exception(CONTROLS, EXCEPTION_CONTROLS, TAGGED_VA + 32, true);
        let execution = run(&mut env, PUSH_X);
        assert_exit(&execution, "aarch64.gcs.permission", None);
        assert_exception_stores(&execution, completed);
        assert!(execution.outcome.state_delta.registers.is_empty());
        assert_pointer_and_exlock(&mut env, TAGGED_VA + 32, true);
    }
    for failed in 0..4 {
        for permission in [true, false] {
            DENIED_ADDRESS.store(
                if permission {
                    VA + failed as u64 * 8
                } else {
                    u64::MAX
                },
                Ordering::Relaxed,
            );
            let mut env = setup_exception(CONTROLS, EXCEPTION_CONTROLS, TAGGED_VA, false);
            seed_exception_record(&mut env, (!permission).then_some(failed));
            let execution = run(&mut env, POP_CX);
            if permission {
                assert_fault(&execution, "aarch64.gcs.permission", None);
                assert_reads(&execution, failed, true, TAGGED_VA);
            } else {
                assert_fault(&execution, "aarch64.gcs.data_check_el1", Some(0xb600_03e8));
                assert_reads(&execution, failed + 1, false, TAGGED_VA);
            }
            assert_pointer_and_exlock(&mut env, TAGGED_VA, false);
        }
    }
    DENIED_ADDRESS.store(u64::MAX, Ordering::Relaxed);
}

fn exception_access_priority() {
    let disabled = StackControls {
        enabled: false,
        ..CONTROLS
    };
    let fgt = ExceptionControls {
        el1_fgt_traps_to_el2: true,
        ..EXCEPTION_CONTROLS
    };
    for (word, valid_lock, trap_esr) in [(PUSH_X, true, 0x6218_1fee), (POP_CX, false, 0x621a_1fee)]
    {
        let mut env = setup_exception(disabled, fgt, VA, !valid_lock);
        let execution = run(&mut env, word);
        assert_fault(&execution, "aarch64.gcs.exlock_el1", Some(0xb610_0000));

        let mut env = setup_exception(disabled, fgt, VA, valid_lock);
        let execution = run(&mut env, word);
        assert_fault(&execution, "aarch64.gcs.exception.trap_el2", Some(trap_esr));

        let mut env = setup_exception(disabled, EXCEPTION_CONTROLS, VA, valid_lock);
        let execution = run(&mut env, word);
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert!(execution.outcome.state_delta.registers.is_empty());
        assert!(execution.outcome.state_delta.memory.is_empty());
        assert_pointer_and_exlock(&mut env, VA, valid_lock);

        for (invalid, controls) in [
            ((word & !31) | 2, CONTROLS),
            (
                word,
                StackControls {
                    current_el: El0,
                    ..CONTROLS
                },
            ),
            (
                word,
                StackControls {
                    implemented: false,
                    ..CONTROLS
                },
            ),
        ] {
            let mut env = environment()
                .with_arm64_gcs_stack(StackPolicy {
                    controls,
                    endian: MemoryEndian::Little,
                    translate: resolve,
                })
                .with_arm64_gcs_exception_controls(fgt);
            let execution = run(&mut env, invalid);
            assert_fault(&execution, "aarch64.undefined_instruction", None);
        }
    }
}

fn preserve_exception_revision_zero() {
    for (word, name) in [
        (PUSH_X, "aarch64.system.gcspushx.binding"),
        (POP_CX, "aarch64.system.gcspopcx.binding"),
    ] {
        let mut services = State::default();
        services.extensions.insert(
            (name.to_owned(), 0),
            ExtensionBinding {
                inputs: vec![32, 64, 64, 64, 64],
                outputs: Vec::new(),
                max_mutations: 0,
                state: Vec::new(),
                execute: |_, _, i| {
                    assert_eq!(i.descriptor.identity.revision, 0);
                    assert!(i.descriptor.outputs.is_empty());
                    Ok(OpaqueResult {
                        outputs: Vec::new(),
                        effects: Some(StateDelta::default()),
                        fault: None,
                    })
                },
            },
        );
        let mut env = environment()
            .with_arm64_services(services)
            .with_arm64_gcs_stack(StackPolicy {
                controls: CONTROLS,
                endian: MemoryEndian::Little,
                translate: resolve,
            })
            .with_arm64_gcs_exception_controls(EXCEPTION_CONTROLS);
        let execution = run(&mut env, word);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            execution.completion
        );
    }
}

fn switched_barrier(execution: &ReferenceExecution) -> Option<(usize, GcsBarrier)> {
    let point = ProgramPoint {
        pe: 0,
        instruction: 7,
    };
    execution
        .outcome
        .events
        .iter()
        .enumerate()
        .find_map(|(index, event)| {
            GcsBarrier::from_event(point, event).map(|barrier| (index, barrier))
        })
}

fn switch_stack_success() {
    for (rt, offset) in [(2, 16), (31, 16), (2, 0)] {
        let outgoing = TAGGED_VA + offset;
        let incoming_capability = (outgoing + 8) | 5;
        let available_capability = (outgoing & !0xfff) | 1;
        let mut env = setup(CONTROLS, TAGGED_VA, incoming_capability, MemoryEndian::Big);
        let execution = run(&mut env, SWITCH_2 | rt);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            execution.completion
        );
        let (barrier_index, barrier) = switched_barrier(&execution).expect("fused GCSB");
        assert_eq!(barrier.access_position(), 2);
        let ExecutionEvent::Opaque {
            memory_trace: Some(trace),
            effects: Some(effects),
            ..
        } = &execution.outcome.events[barrier_index]
        else {
            panic!("missing GCSSS2 effects")
        };
        let [read, write] = trace.accesses.as_slice() else {
            panic!("missing GCSSS2 accesses")
        };
        assert_eq!(read.kind, MemoryAccessKind::Load);
        assert_eq!(write.kind, MemoryAccessKind::Store);
        assert_eq!(read.logical_address.low_u64(), TAGGED_VA);
        assert_eq!(write.logical_address.low_u64(), outgoing);
        assert_eq!(write.virtual_address.low_u64(), VA + offset);
        assert_eq!(
            read.outcome.as_ref().unwrap().low_u64(),
            incoming_capability
        );
        assert_eq!(
            write.outcome.as_ref().unwrap().low_u64(),
            available_capability
        );
        assert_eq!(effects.memory[0].address.low_u64(), PA + offset);
        assert_eq!(effects.memory[0].request.class, MEMORY_CLASS);
        assert_eq!(effects.registers[0].register, stack_pointer(El1));
        assert_eq!(effects.registers[0].value.low_u64(), TAGGED_VA + 8);
        let xt_write = execution.outcome.events.iter().position(|event| {
            matches!(event,
            ExecutionEvent::RegisterWrite(write) if write.register == regmap::gpr(2, 64))
        });
        if rt == 31 {
            assert!(xt_write.is_none());
            assert_eq!(
                env.read_register(regmap::gpr(2, 64)).unwrap().low_u64(),
                PAYLOAD
            );
        } else {
            assert!(xt_write.unwrap() > barrier_index);
            assert_eq!(
                env.read_register(regmap::gpr(2, 64)).unwrap().low_u64(),
                outgoing
            );
        }
    }
}

fn switch_stack_faults() {
    for (controls, name, esr) in [
        (CONTROLS, "aarch64.gcs.data_check_el1", Some(0xb600_0045)),
        (
            StackControls {
                current_el: El0,
                el0_traps_to_el2: true,
                ..CONTROLS
            },
            "aarch64.gcs.data_check_el2",
            Some(0xb600_0045),
        ),
        (
            StackControls {
                implemented: false,
                ..CONTROLS
            },
            "aarch64.undefined_instruction",
            None,
        ),
    ] {
        let mut env = setup(controls, VA, 4, MemoryEndian::Little);
        let execution = run(&mut env, SWITCH_2 | 2);
        assert_fault(&execution, name, esr);
        assert!(switched_barrier(&execution).is_none());
        assert_reads(&execution, usize::from(controls.implemented), false, VA);
        assert_eq!(
            env.read_register(stack_pointer(controls.current_el))
                .unwrap()
                .low_u64(),
            VA
        );
        assert_eq!(
            env.read_register(regmap::gpr(2, 64)).unwrap().low_u64(),
            PAYLOAD
        );
    }
    for (index, address) in [(0, VA), (1, VA + 16)] {
        DENIED_ADDRESS.store(address, Ordering::Relaxed);
        let mut env = setup(
            CONTROLS,
            TAGGED_VA,
            (TAGGED_VA + 24) | 5,
            MemoryEndian::Little,
        );
        let execution = run(&mut env, SWITCH_2 | 2);
        assert_fault(&execution, "aarch64.gcs.permission", None);
        assert!(switched_barrier(&execution).is_none());
        let trace = execution
            .outcome
            .events
            .iter()
            .find_map(|event| match event {
                ExecutionEvent::Opaque {
                    memory_trace: Some(trace),
                    ..
                } => Some(trace),
                _ => None,
            })
            .unwrap();
        assert_eq!(trace.accesses.len(), index + 1);
        assert!(trace.accesses[index].outcome.is_err());
        assert_eq!(trace.accesses[index].virtual_address.low_u64(), address);
        assert_eq!(
            trace.accesses[index].kind,
            if index == 0 {
                MemoryAccessKind::Load
            } else {
                MemoryAccessKind::Store
            }
        );
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            TAGGED_VA
        );
        assert_eq!(
            env.read_register(regmap::gpr(2, 64)).unwrap().low_u64(),
            PAYLOAD
        );
    }
    DENIED_ADDRESS.store(u64::MAX, Ordering::Relaxed);
}

fn switch_stack_disabled_and_legacy() {
    let mut env = environment().with_arm64_gcs_stack(StackPolicy {
        controls: StackControls {
            enabled: false,
            ..CONTROLS
        },
        endian: MemoryEndian::Little,
        translate: resolve,
    });
    let execution = run(&mut env, SWITCH_2 | 2);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert!(switched_barrier(&execution).is_none());
    assert!(env.read_register(regmap::gpr(2, 64)).is_err());

    for (rt, prior_value) in [(2, PAYLOAD), (31, 0)] {
        let mut services = State::default();
        services.extensions.insert(
            ("aarch64.system.gcsss2.binding".to_owned(), 0),
            ExtensionBinding {
                inputs: vec![32, 64, 64, 64, 64],
                outputs: vec![64],
                max_mutations: 0,
                state: prior_value.to_le_bytes().to_vec(),
                execute: |state, _, invocation| {
                    assert_eq!(invocation.descriptor.identity.revision, 0);
                    assert_eq!(invocation.descriptor.outputs.len(), 1);
                    assert_eq!(
                        invocation.arguments[1].low_u64(),
                        u64::from_le_bytes(state.as_slice().try_into().unwrap())
                    );
                    Ok(OpaqueResult {
                        outputs: vec![bits(VA)],
                        effects: Some(StateDelta::default()),
                        fault: None,
                    })
                },
            },
        );
        let mut env = environment().with_arm64_services(services);
        env.set_register(regmap::gpr(2, 64), bits(PAYLOAD)).unwrap();
        let execution = run(&mut env, SWITCH_2 | rt);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            execution.completion
        );
        assert!(switched_barrier(&execution).is_none());
        assert_eq!(
            env.read_register(regmap::gpr(2, 64)).unwrap().low_u64(),
            if rt == 31 { PAYLOAD } else { VA }
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SwitchProbe {
    Ordinary,
    SameValueWrite,
    DenyWrite,
    WatchpointAfterTranslation,
    ReadAbortAfterClear,
    WriteAbort,
    Suppressed,
}

static SWITCH_MODE: AtomicU64 = AtomicU64::new(SwitchProbe::Ordinary as u64);
static SWITCH_CALLS: AtomicU64 = AtomicU64::new(0);

/// This probe owns its flat byte environment. No other observer can run
/// during the synchronous read, compare and optional write.
fn compare_exchange_probe(
    env: &mut dyn GuestEnvironment,
    access: StackCompareExchangeAccess,
) -> Result<StackCompareExchangeOutcome, EnvironmentError> {
    use StackCompareExchangeCompletion::{Fault, Suppressed, Transaction};
    SWITCH_CALLS.fetch_add(1, Ordering::Relaxed);
    let mode = SWITCH_MODE.load(Ordering::Relaxed);
    let is = |choice| mode == choice as u64;
    let virtual_address = access.logical_address & 0x00ff_ffff_ffff_ffff;
    assert!(matches!(virtual_address, VA | 0));
    let mut location = AtomicStackLocation {
        virtual_address,
        backing_address: PA,
        memory_type: StackMemoryType::Normal {
            inner_write_back: true,
            outer_write_back: true,
        },
        scope: AtomicScope::System,
        shareability: AtomicDomain::InnerShareable,
    };
    let mut translation_writes = Vec::new();
    let mut reservation_clears = Vec::new();
    let completion = if is(SwitchProbe::DenyWrite) {
        Fault(EnvironmentError::architectural_memory_fault(
            FaultKind::new(
                "aarch64.gcs.permission",
                FaultTrigger::Page,
                FaultClass::Fault,
            ),
            MemoryAccessKind::Store,
            1,
        ))
    } else if is(SwitchProbe::WatchpointAfterTranslation) {
        let address = bits(PA + 0x1000);
        let value = bits(1 << 10);
        let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, 64, 8, access.endian);
        request.class = MemoryAccessClass::PageTable;
        let previous = env.store_memory(&address, &value, &request)?;
        translation_writes.push(MemoryDelta {
            address,
            request,
            previous,
            value,
            aarch64_asimd_access: None,
        });
        Fault(EnvironmentError::architectural_fault(FaultKind::new(
            "aarch64.gcs.watchpoint",
            FaultTrigger::Breakpoint,
            FaultClass::Fault,
        )))
    } else if is(SwitchProbe::ReadAbortAfterClear) {
        env.clear_reservation(ReservationId(0))?;
        reservation_clears.push(ReservationId(0));
        Transaction {
            location,
            observed: None,
            written: None,
            fault: Some(EnvironmentError::architectural_memory_fault(
                FaultKind::new(
                    "aarch64.gcs.external_abort",
                    FaultTrigger::Page,
                    FaultClass::Fault,
                ),
                MemoryAccessKind::Load,
                1,
            )),
        }
    } else if is(SwitchProbe::Suppressed) {
        location.memory_type = StackMemoryType::Device;
        location.shareability = AtomicDomain::NonShareable;
        Suppressed {
            location,
            returned: access.expected,
        }
    } else {
        let backing = bits(location.backing_address);
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 64, 8, access.endian);
        let observed = env.load_memory(&backing, &request)?.low_u64();
        if is(SwitchProbe::WriteAbort) {
            assert_eq!(observed, access.expected);
            Transaction {
                location,
                observed: Some(observed),
                written: None,
                fault: Some(EnvironmentError::architectural_memory_fault(
                    FaultKind::new(
                        "aarch64.gcs.external_abort",
                        FaultTrigger::Page,
                        FaultClass::Fault,
                    ),
                    MemoryAccessKind::Store,
                    1,
                )),
            }
        } else {
            let written = if observed == access.expected {
                Some(access.desired)
            } else {
                is(SwitchProbe::SameValueWrite).then_some(observed)
            };
            if let Some(value) = written {
                env.store_memory(&backing, &bits(value), &request)?;
            }
            Transaction {
                location,
                observed: Some(observed),
                written,
                fault: None,
            }
        }
    };
    Ok(StackCompareExchangeOutcome {
        completion,
        translation_writes,
        reservation_clears,
    })
}

fn atomic_switch_policy() -> StackCompareExchangePolicy {
    StackCompareExchangePolicy {
        max_reservation_clears: 1,
        max_translation_writes: 1,
        compare_exchange: compare_exchange_probe,
    }
}

fn atomic_switch_event(execution: &ReferenceExecution) -> Option<OpaqueGcsCompareExchange> {
    execution
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                memory_trace: Some(trace),
                ..
            } => {
                if let OpaqueMemoryOrder::Aarch64GcsCompareExchange(Some(atomic)) = trace.order {
                    assert!(trace.accesses.is_empty());
                    Some(atomic)
                } else {
                    None
                }
            }
            _ => None,
        })
}

fn atomic_switch_records() {
    for (rt, incoming, token) in [(2, TAGGED_VA, TAGGED_VA | 1), (31, 0, 1)] {
        let previous = TAGGED_VA + 24;
        let mut env = setup(CONTROLS, previous, token, MemoryEndian::Little)
            .with_arm64_gcs_atomic_switch(atomic_switch_policy());
        env.set_register(regmap::gpr(2, 64), bits(incoming))
            .unwrap();
        let execution = run(&mut env, SWITCH_1 | rt);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            execution.completion
        );
        let atomic = atomic_switch_event(&execution).expect("one typed guarded CAS");
        assert_eq!(atomic.logical_address, incoming);
        assert_eq!(
            atomic.location.virtual_address,
            incoming & 0x00ff_ffff_ffff_ffff
        );
        assert_eq!(atomic.location.backing_address, PA);
        assert_eq!(atomic.expected, token);
        assert_eq!(atomic.desired, previous | 5);
        assert_eq!(atomic.observed, Some(token));
        assert_eq!(atomic.written, Some(previous | 5));
        assert_eq!(atomic.request().class, STACK_SWITCH_MEMORY_CLASS);
        assert_eq!(atomic.descriptor().kind, MemoryEventKind::CompareExchange);
        assert_eq!(execution.outcome.stats.opaque_memory_accesses, 1);
        assert_eq!(
            execution.outcome.state_delta.memory[0].address.low_u64(),
            PA
        );
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            incoming
        );
        assert!(switched_barrier(&execution).is_none());
    }
    for (mode, writes) in [(SwitchProbe::Ordinary, 0), (SwitchProbe::SameValueWrite, 1)] {
        SWITCH_MODE.store(mode as u64, Ordering::Relaxed);
        let mut env = setup(CONTROLS, VA + 24, VA | 1, MemoryEndian::Little)
            .with_arm64_gcs_atomic_switch(atomic_switch_policy());
        env.set_register(regmap::gpr(2, 64), bits(TAGGED_VA))
            .unwrap();
        let execution = run(&mut env, SWITCH_1 | 2);
        assert_exit(&execution, "aarch64.gcs.data_check_el1", Some(0xb600_0044));
        assert!(execution.outcome.state_delta.registers.is_empty());
        assert_eq!(execution.outcome.state_delta.memory.len(), writes);
        let atomic = atomic_switch_event(&execution).unwrap();
        assert_eq!(atomic.observed, Some(VA | 1));
        assert_eq!(atomic.written, (writes == 1).then_some(VA | 1));
        assert_eq!(execution.outcome.stats.opaque_memory_accesses, 1);
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            VA + 24
        );
    }
    SWITCH_MODE.store(SwitchProbe::Ordinary as u64, Ordering::Relaxed);
}

fn atomic_switch_faults() {
    for (mode, token, fault, access_observed) in [
        (SwitchProbe::DenyWrite, 0, "aarch64.gcs.permission", false),
        (
            SwitchProbe::WatchpointAfterTranslation,
            0,
            "aarch64.gcs.watchpoint",
            false,
        ),
        (
            SwitchProbe::ReadAbortAfterClear,
            0,
            "aarch64.gcs.external_abort",
            true,
        ),
        (
            SwitchProbe::WriteAbort,
            TAGGED_VA | 1,
            "aarch64.gcs.external_abort",
            true,
        ),
    ] {
        SWITCH_MODE.store(mode as u64, Ordering::Relaxed);
        let mut env = setup(CONTROLS, VA + 24, token, MemoryEndian::Little)
            .with_arm64_gcs_atomic_switch(atomic_switch_policy());
        env.set_register(regmap::gpr(2, 64), bits(TAGGED_VA))
            .unwrap();
        let execution = run(&mut env, SWITCH_1 | 2);
        assert_exit(&execution, fault, None);
        let atomic = atomic_switch_event(&execution);
        assert_eq!(atomic.is_some(), access_observed);
        if let Some(atomic) = atomic {
            assert_eq!(
                atomic.observed,
                (mode == SwitchProbe::WriteAbort).then_some(token)
            );
            assert_eq!(atomic.written, None);
        }
        let effects = &execution.outcome.state_delta;
        assert!(effects.registers.is_empty());
        assert_eq!(
            effects.memory.len(),
            usize::from(mode == SwitchProbe::WatchpointAfterTranslation)
        );
        if let [write] = effects.memory.as_slice() {
            assert_eq!(write.request.class, MemoryAccessClass::PageTable);
        }
        assert_eq!(
            effects.reservation_clears.len(),
            usize::from(mode == SwitchProbe::ReadAbortAfterClear)
        );
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            VA + 24
        );
    }
    SWITCH_MODE.store(SwitchProbe::Ordinary as u64, Ordering::Relaxed);
}

fn atomic_switch_controls() {
    let calls = SWITCH_CALLS.load(Ordering::Relaxed);
    for (controls, incoming, fault) in [
        (
            StackControls {
                enabled: false,
                ..CONTROLS
            },
            VA,
            None,
        ),
        (
            StackControls {
                implemented: false,
                ..CONTROLS
            },
            VA,
            Some("aarch64.undefined_instruction"),
        ),
        (CONTROLS, VA + 1, Some("aarch64.gcs.alignment")),
    ] {
        let mut env = setup(controls, VA + 24, 0, MemoryEndian::Little)
            .with_arm64_gcs_atomic_switch(atomic_switch_policy());
        env.set_register(regmap::gpr(2, 64), bits(incoming))
            .unwrap();
        let execution = run(&mut env, SWITCH_1 | 2);
        if let Some(fault) = fault {
            assert_fault(&execution, fault, None);
        } else {
            assert!(matches!(
                execution.completion,
                Ok(ReferenceCompletion::Control(_))
            ));
        }
        assert!(atomic_switch_event(&execution).is_none());
        assert_eq!(SWITCH_CALLS.load(Ordering::Relaxed), calls);
    }

    SWITCH_MODE.store(SwitchProbe::Suppressed as u64, Ordering::Relaxed);
    let mut env = setup(CONTROLS, VA + 24, 0, MemoryEndian::Little)
        .with_arm64_gcs_atomic_switch(atomic_switch_policy());
    env.set_register(regmap::gpr(2, 64), bits(VA)).unwrap();
    let execution = run(&mut env, SWITCH_1 | 2);
    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert!(atomic_switch_event(&execution).is_none());
    assert!(execution.outcome.state_delta.memory.is_empty());
    assert_eq!(env.read_register(stack_pointer(El1)).unwrap().low_u64(), VA);
    SWITCH_MODE.store(SwitchProbe::Ordinary as u64, Ordering::Relaxed);
}

fn atomic_switch_legacy() {
    let mut services = State::default();
    services.extensions.insert(
        ("aarch64.system.gcsss1.binding".to_owned(), 0),
        ExtensionBinding {
            inputs: vec![32, 64, 64, 64, 64],
            outputs: Vec::new(),
            max_mutations: 0,
            state: Vec::new(),
            execute: |_, _, i| {
                assert_eq!(i.descriptor.identity.revision, 0);
                assert_eq!(i.arguments[1].low_u64(), TAGGED_VA);
                Ok(OpaqueResult {
                    outputs: Vec::new(),
                    effects: Some(StateDelta::default()),
                    fault: None,
                })
            },
        },
    );
    let mut env = setup(CONTROLS, VA + 24, 0, MemoryEndian::Little)
        .with_arm64_services(services)
        .with_arm64_gcs_stack(StackPolicy {
            controls: CONTROLS,
            endian: MemoryEndian::Little,
            translate: resolve,
        })
        .with_arm64_gcs_atomic_switch(atomic_switch_policy());
    env.set_register(regmap::gpr(2, 64), bits(TAGGED_VA))
        .unwrap();
    let calls = SWITCH_CALLS.load(Ordering::Relaxed);
    let execution = run(&mut env, SWITCH_1 | 2);
    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert!(atomic_switch_event(&execution).is_none());
    assert_eq!(SWITCH_CALLS.load(Ordering::Relaxed), calls);
}

const BL: u32 = 0x9400_0002;
const BLR_X30: u32 = 0xd63f_03c0;
const RET_X30: u32 = 0xd65f_03c0;
const RET_X2: u32 = 0xd65f_0040;
const BRANCH_TARGET: u64 = 0x8764;

fn branch_target(execution: &ReferenceExecution) -> u64 {
    let Ok(ReferenceCompletion::Control(control)) = &execution.completion else {
        panic!("expected branch control, got {:?}", execution.completion);
    };
    let destination = if let Some(call) = control.call() {
        call.target().destination()
    } else {
        control.edges().unwrap().successors()[0].destination()
    };
    match destination {
        ControlDestination::Target(ControlTarget::Direct(target)) => *target,
        ControlDestination::Target(ControlTarget::Indirect(target)) => target.low_u64(),
        other => panic!("unexpected branch destination: {other:?}"),
    }
}

fn guarded_calls() {
    for (word, expected_target) in [(BL, 0x1008), (BLR_X30, BRANCH_TARGET)] {
        let mut env = setup(CONTROLS, TAGGED_VA + 8, 0, MemoryEndian::Big);
        env.set_register(regmap::REG_LR, bits(BRANCH_TARGET))
            .unwrap();
        let execution = run_with_gcs(&mut env, word, true);
        assert_eq!(branch_target(&execution), expected_target);
        assert_eq!(env.read_register(regmap::REG_LR).unwrap().low_u64(), 0x1004);
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            TAGGED_VA
        );
        let events = &execution.outcome.events;
        let pushed = events.iter().position(|event| matches!(event,
            ExecutionEvent::Opaque { effects: Some(effects), .. }
                if effects.memory.len() == 1 && effects.registers[0].register == stack_pointer(El1)
        )).unwrap();
        let link_written = events
            .iter()
            .position(|event| {
                matches!(event,
                    ExecutionEvent::RegisterWrite(write) if write.register == regmap::REG_LR
                )
            })
            .unwrap();
        assert!(pushed < link_written);
        let memory = &execution.outcome.state_delta.memory[0];
        assert_eq!(memory.address.low_u64(), PA);
        assert_eq!(memory.value.low_u64(), 0x1004);
        assert_eq!(memory.request.class, MEMORY_CLASS);
    }

    DENIED_ADDRESS.store(VA, Ordering::Relaxed);
    for word in [BL, BLR_X30] {
        let mut env = setup(CONTROLS, VA + 8, 0, MemoryEndian::Little);
        env.set_register(regmap::REG_LR, bits(BRANCH_TARGET))
            .unwrap();
        let execution = run_with_gcs(&mut env, word, true);
        assert_fault(&execution, "aarch64.gcs.permission", None);
        assert_eq!(
            env.read_register(regmap::REG_LR).unwrap().low_u64(),
            BRANCH_TARGET
        );
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            VA + 8
        );
    }
    DENIED_ADDRESS.store(u64::MAX, Ordering::Relaxed);

    for (implemented, controls) in [
        (false, CONTROLS),
        (
            true,
            StackControls {
                enabled: false,
                ..CONTROLS
            },
        ),
    ] {
        let mut env = setup(controls, VA + 8, 0, MemoryEndian::Little);
        let execution = run_with_gcs(&mut env, BL, implemented);
        assert_eq!(branch_target(&execution), 0x1008);
        assert_eq!(env.read_register(regmap::REG_LR).unwrap().low_u64(), 0x1004);
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            VA + 8
        );
        assert!(execution.outcome.state_delta.memory.is_empty());
    }
}

fn guarded_returns() {
    for (word, reg) in [(RET_X30, regmap::REG_LR), (RET_X2, regmap::gpr(2, 64))] {
        let mut env = setup(CONTROLS, TAGGED_VA, BRANCH_TARGET, MemoryEndian::Little)
            .with_arm64_gcs_return_value_check(true);
        env.set_register(reg, bits(BRANCH_TARGET)).unwrap();
        let execution = run_with_gcs(&mut env, word, true);
        assert_eq!(branch_target(&execution), BRANCH_TARGET);
        assert_reads(&execution, 1, false, TAGGED_VA);
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            TAGGED_VA + 8
        );
        assert_eq!(env.read_register(reg).unwrap().low_u64(), BRANCH_TARGET);
    }

    // The branch target can be misaligned. The later fetch boundary owns
    // PCAlignment, after the pointer has already advanced.
    let mut env = setup(CONTROLS, VA, BRANCH_TARGET | 1, MemoryEndian::Little)
        .with_arm64_gcs_return_value_check(false);
    let execution = run_with_gcs(&mut env, RET_X2, true);
    assert_eq!(branch_target(&execution), BRANCH_TARGET | 1);
    assert_reads(&execution, 1, false, VA);
    assert_eq!(
        env.read_register(stack_pointer(El1)).unwrap().low_u64(),
        VA + 8
    );

    for (controls, name) in [
        (CONTROLS, "aarch64.gcs.data_check_el1"),
        (
            StackControls {
                current_el: El0,
                el0_traps_to_el2: true,
                ..CONTROLS
            },
            "aarch64.gcs.data_check_el2",
        ),
    ] {
        let mut env = setup(controls, VA, BRANCH_TARGET, MemoryEndian::Little)
            .with_arm64_gcs_return_value_check(true);
        let execution = run_with_gcs(&mut env, RET_X2, true);
        assert_fault(&execution, name, Some(0xb600_0040));
        assert_reads(&execution, 1, false, VA);
        assert_eq!(
            env.read_register(stack_pointer(controls.current_el))
                .unwrap()
                .low_u64(),
            VA
        );
    }

    DENIED_ADDRESS.store(VA, Ordering::Relaxed);
    let mut env = setup(CONTROLS, VA, BRANCH_TARGET, MemoryEndian::Little)
        .with_arm64_gcs_return_value_check(true);
    let execution = run_with_gcs(&mut env, RET_X2, true);
    assert_fault(&execution, "aarch64.gcs.permission", None);
    assert_reads(&execution, 0, true, VA);
    DENIED_ADDRESS.store(u64::MAX, Ordering::Relaxed);

    let mut env = setup(CONTROLS, VA, BRANCH_TARGET, MemoryEndian::Little);
    let execution = run_with_gcs(&mut env, RET_X2, true);
    assert!(execution.completion.is_err(), "missing effective RVCHKEN");
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert_eq!(env.read_register(stack_pointer(El1)).unwrap().low_u64(), VA);
}

fn main() {
    push_records();
    pop_procedure_records();
    pop_exception_records();
    preserve_revision_zero();
    exception_record_round_trip();
    exception_record_fault_prefixes();
    exception_access_priority();
    preserve_exception_revision_zero();
    switch_stack_success();
    switch_stack_faults();
    switch_stack_disabled_and_legacy();
    atomic_switch_records();
    atomic_switch_faults();
    atomic_switch_controls();
    atomic_switch_legacy();
    guarded_calls();
    guarded_returns();
    println!("88 decoded concrete guarded stack cases");
}
