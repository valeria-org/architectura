//! Decoded GCSPR bank, alias, priority and legacy callback checks.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    gcs::{
        exception_registers::{EffectiveNv, WriteControls},
        pointer_registers::{Access, AccessControls, Destination, El3Permission, FineGrainedTraps},
        saved_program_status, stack_pointer,
    },
    regmap,
    unprivileged::ExceptionLevel::{self, El0, El1, El2, El3},
    A64, ARM64_FEATURE_GCS, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{ExtensionBinding, State},
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment, StateDelta,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState,
    OpaqueFaultBehavior, OpaqueMemoryBehavior, ResourceLimits,
};

const MSR: [u32; 5] = [0xd51b2520, 0xd5182520, 0xd51c2520, 0xd51e2520, 0xd51d2520];
const ISS_PREFIX: [u32; 5] = [0x6232c80a, 0x6232080a, 0x6233080a, 0x6233880a, 0x6233480a];
const READ: u32 = 1 << 21;
const RT: u32 = 9;
const VALUE: u64 = 0xab00_0000_0012_3407;
const INITIAL: u64 = 0x432000;

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn controls(current_el: ExceptionLevel) -> AccessControls {
    AccessControls {
        implemented: true,
        current_el,
        vhe_implemented: true,
        el2_enabled: true,
        el0_read_allowed: true,
        ..AccessControls::default()
    }
}

fn environment(policy: AccessControls, legacy: bool) -> ConcreteEnvironment {
    let mut services = State::default();
    if legacy {
        services.extensions.insert(
            ("arm.mrs".into(), 0),
            ExtensionBinding {
                inputs: vec![16],
                outputs: vec![64],
                max_mutations: 0,
                state: Vec::new(),
                execute: |_, _, i| {
                    assert_eq!(i.arguments[0].low_u64(), 0xc129);
                    assert_eq!(i.arguments.len(), 1);
                    assert!(i.descriptor.registers.is_empty());
                    assert_eq!(i.descriptor.faults, OpaqueFaultBehavior::None);
                    assert_eq!(i.descriptor.memory, OpaqueMemoryBehavior::None);
                    Ok(OpaqueResult {
                        outputs: vec![bits(0x456)],
                        effects: Some(StateDelta::default()),
                        fault: None,
                    })
                },
            },
        );
        services.extensions.insert(
            ("arm.msr".into(), 0),
            ExtensionBinding {
                inputs: vec![16, 64],
                outputs: Vec::new(),
                max_mutations: 0,
                state: Vec::new(),
                execute: |_, _, i| {
                    assert_eq!(i.arguments[0].low_u64(), 0xc129);
                    assert_eq!(i.arguments.len(), 2);
                    assert_eq!(i.arguments[1].low_u64(), VALUE);
                    assert!(i.descriptor.registers.is_empty());
                    assert_eq!(i.descriptor.faults, OpaqueFaultBehavior::None);
                    Ok(OpaqueResult {
                        outputs: Vec::new(),
                        effects: Some(StateDelta::default()),
                        fault: None,
                    })
                },
            },
        );
    }
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services)
        .with_arm64_gcs_pointer_registers(policy)
        .with_arm64_gcs_exception_register_writes(WriteControls {
            aa64_implemented: true,
            gcs_implemented: true,
            current_el: policy.current_el,
            ..WriteControls::default()
        });
    for level in [El0, El1, El2, El3] {
        env.set_register(
            stack_pointer(level),
            bits(INITIAL + (level as u64) * 16 + 7),
        )
        .unwrap();
    }
    env.set_register(regmap::gpr(RT, 64), bits(VALUE)).unwrap();
    env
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

fn complete(execution: &ReferenceExecution) {
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
}

fn check_fault(
    policy: AccessControls,
    index: usize,
    rt: u32,
    read: bool,
    target: Option<ExceptionLevel>,
) {
    let mut env = environment(policy, false);
    let word = MSR[index] | rt | if read { READ } else { 0 };
    let execution = run_with_gcs(&mut env, word, true);
    let expected = match target {
        Some(El1) => "aarch64.system_access.trap_el1",
        Some(El2) => "aarch64.system_access.trap_el2",
        Some(El3) => "aarch64.system_access.trap_el3",
        Some(El0) => unreachable!(),
        None => "aarch64.undefined_instruction",
    };
    assert!(
        matches!(&execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == expected),
        "{word:#x}: {:?}",
        execution.completion
    );
    let actual = execution
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                fault: Some(EnvironmentError::ArchitecturalValueFault { value, .. }),
                ..
            } => Some(value.low_u64() as u32),
            _ => None,
        });
    assert_eq!(
        actual,
        target.map(|_| ISS_PREFIX[index] | (rt << 5) | u32::from(read))
    );
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert!(execution.outcome.state_delta.memory.is_empty());
}

fn check_bank(policy: AccessControls, index: usize, level: ExceptionLevel) {
    let mut env = environment(policy, false);
    let mrs = run_with_gcs(&mut env, MSR[index] | READ | RT, true);
    complete(&mrs);
    assert_eq!(
        env.read_register(regmap::gpr(RT, 64)).unwrap().low_u64(),
        INITIAL + (level as u64) * 16
    );
    env.set_register(regmap::gpr(RT, 64), bits(VALUE)).unwrap();
    let msr = run_with_gcs(&mut env, MSR[index] | RT, true);
    complete(&msr);
    let writes = &msr.outcome.state_delta.registers;
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].register, stack_pointer(level));
    assert_eq!(
        env.read_register(stack_pointer(level)).unwrap().low_u64(),
        VALUE & !7
    );
    let zero = run_with_gcs(&mut env, MSR[index] | 31, true);
    complete(&zero);
    assert_eq!(
        env.read_register(stack_pointer(level)).unwrap().low_u64(),
        0
    );
}

fn main() {
    for (policy, index, level) in [
        (controls(El1), 0, El0),
        (controls(El1), 1, El1),
        (controls(El2), 2, El2),
        (
            AccessControls {
                el3: Some(El3Permission::Trap),
                ..controls(El3)
            },
            3,
            El3,
        ),
        (
            AccessControls {
                el2_in_host: true,
                ..controls(El2)
            },
            1,
            El2,
        ),
        (
            AccessControls {
                el2_in_host: true,
                ..controls(El2)
            },
            4,
            El1,
        ),
        (
            AccessControls {
                el2_in_host: true,
                ..controls(El3)
            },
            4,
            El1,
        ),
    ] {
        check_bank(policy, index, level);
    }
    let mut lower = environment(controls(El0), false);
    complete(&run_with_gcs(&mut lower, MSR[0] | READ | RT, true));
    assert_eq!(
        lower.read_register(regmap::gpr(RT, 64)).unwrap().low_u64(),
        INITIAL
    );
    check_fault(controls(El0), 0, RT, false, None);
    check_fault(controls(El0), 1, RT, true, None);
    check_fault(
        AccessControls {
            el0_read_allowed: false,
            ..controls(El0)
        },
        0,
        31,
        true,
        Some(El1),
    );
    check_fault(
        AccessControls {
            el0_read_allowed: false,
            el0_tge_traps_to_el2: true,
            ..controls(El0)
        },
        0,
        RT,
        true,
        Some(El2),
    );
    check_fault(
        AccessControls {
            el0_read_allowed: false,
            el3: Some(El3Permission::PriorityUndefined),
            ..controls(El0)
        },
        0,
        31,
        true,
        None,
    );

    let fgt = FineGrainedTraps {
        read_el0: true,
        write_el1: true,
        ..FineGrainedTraps::default()
    };
    let el1 = AccessControls {
        fine_grained: fgt,
        el3: Some(El3Permission::Trap),
        ..controls(El1)
    };
    check_fault(el1, 0, RT, true, Some(El2));
    check_fault(el1, 0, RT, false, Some(El3));
    check_fault(el1, 1, 31, false, Some(El2));
    check_fault(el1, 1, RT, true, Some(El3));
    check_fault(
        AccessControls {
            el3: Some(El3Permission::PriorityUndefined),
            ..el1
        },
        1,
        31,
        false,
        None,
    );
    check_fault(
        AccessControls {
            trap_el3_write: true,
            el3: Some(El3Permission::Enabled),
            ..controls(El3)
        },
        3,
        RT,
        false,
        Some(El3),
    );
    check_fault(controls(El2), 4, RT, true, None);
    for (index, nv) in [(1, 7), (4, 5)] {
        let policy = AccessControls {
            effective_nv: EffectiveNv::from_bits(nv).unwrap(),
            ..controls(El1)
        };
        for read in [false, true] {
            let word = MSR[index] | RT | if read { READ } else { 0 };
            assert_eq!(
                Access::from_word(word).unwrap().resolve(policy),
                Ok(Destination::NestedMemory { offset: 0x8c0 })
            );
            let mut env = environment(policy, false);
            let execution = run_with_gcs(&mut env, word, true);
            assert!(!matches!(
                execution.completion,
                Ok(ReferenceCompletion::Control(_))
            ));
            assert!(execution.outcome.state_delta.registers.is_empty());
            assert!(execution.outcome.state_delta.memory.is_empty());
        }
    }
    let nv = AccessControls {
        effective_nv: EffectiveNv::from_bits(7).unwrap(),
        ..controls(El1)
    };
    check_fault(nv, 2, 31, true, Some(El2));
    check_fault(nv, 4, RT, false, Some(El2));

    for gcs in [false, true] {
        let mut env = environment(controls(El1), true);
        complete(&run_with_gcs(&mut env, MSR[1] | RT, gcs));
        assert_eq!(
            env.read_register(stack_pointer(El1)).unwrap().low_u64(),
            INITIAL + 16 + 7
        );
        complete(&run_with_gcs(&mut env, MSR[1] | READ | RT, gcs));
        assert_eq!(
            env.read_register(regmap::gpr(RT, 64)).unwrap().low_u64(),
            0x456
        );
    }
    // The GCSPR and ELR/SPSR owners coexist without intercepting each other's MSR.
    let mut env = environment(controls(El1), false);
    complete(&run_with_gcs(&mut env, 0xd5184000 | RT, true));
    assert_eq!(
        env.read_register(saved_program_status(El1).unwrap())
            .unwrap()
            .low_u64(),
        VALUE
    );
    println!("GCSPR banks, EL12, trap priorities and revision-0 callbacks passed");
}
