//! Decoded GCSCR/GCSCRE0 access, callbacks and physical bank effects.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    gcs::{
        control_register,
        control_registers::{Access, AccessControls, ControlFields, Destination},
        exception_link_register,
        exception_registers::{EffectiveNv, WriteControls},
        exception_transition::{self as arch, EntryRequest, StatusPolicy, Vector},
        pointer_registers::{El3Permission, FineGrainedTraps},
        saved_program_status, stack_pointer, EXLOCK,
    },
    ordering::fetch::ContextSynchronization,
    regmap,
    unprivileged::ExceptionLevel::{self, El0, El1, El2, El3},
    A64, ARM64_FEATURE_GCS, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{exception_transition, gcs, gcs_live, ExtensionBinding, State},
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment, StateDelta,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx,
    MemoryEndian, NoDecodeState, NoState, OpaqueFaultBehavior, OpaqueMemoryBehavior, RegisterDesc,
    ResourceLimits,
};

const MSR: [u32; 5] = [0xd5182540, 0xd5182500, 0xd51c2500, 0xd51e2500, 0xd51d2500];
const TRAP_PREFIX: [u32; 5] = [0x6234080a, 0x6230080a, 0x6231080a, 0x6231880a, 0x6231480a];
const READ: u32 = 1 << 21;
const RT: u32 = 9;
const POINTER_MSR_EL3: u32 = 0xd51e2520;
const GCSCRE0_MASK: u64 = 0x721;
const GCSCR_MASK: u64 = 0x361;
const OLD: u64 = 0x20;
const POINTER: u64 = 0x1234;

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn controls(current_el: ExceptionLevel) -> AccessControls {
    AccessControls {
        implemented: true,
        current_el,
        vhe_implemented: true,
        el2_enabled: true,
        ..AccessControls::default()
    }
}

fn environment(policy: AccessControls, ctrl_fgwte: bool, legacy: bool) -> ConcreteEnvironment {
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
                    assert_eq!(i.arguments[0].low_u64(), 0xc128);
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
                    assert_eq!(i.arguments[0].low_u64(), 0xc128);
                    assert_eq!(i.arguments.len(), 2);
                    assert_eq!(i.arguments[1].low_u64(), u64::MAX);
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
        .with_arm64_gcs_control_registers(ctrl_fgwte);
    for level in [El0, El1, El2, El3] {
        env.set_register(control_register(level), bits(OLD))
            .unwrap();
        env.set_register(stack_pointer(level), bits(POINTER))
            .unwrap();
    }
    env.set_register(EXLOCK, BitVector::from_u64(1, 1).unwrap())
        .unwrap();
    env.set_register(regmap::gpr(RT, 64), bits(u64::MAX))
        .unwrap();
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

fn verify_fault(execution: &ReferenceExecution, target: Option<ExceptionLevel>, esr: u32) {
    let expected = match target {
        Some(El1) => "aarch64.system_access.trap_el1",
        Some(El2) => "aarch64.system_access.trap_el2",
        Some(El3) => "aarch64.system_access.trap_el3",
        Some(El0) => unreachable!(),
        None => "aarch64.undefined_instruction",
    };
    verify_fault_name(execution, expected, target.map(|_| esr));
}

fn verify_fault_name(execution: &ReferenceExecution, expected: &str, esr: Option<u32>) {
    assert!(
        matches!(&execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == expected),
        "expected {expected}, got {:?}",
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
    assert_eq!(actual, esr);
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert!(execution.outcome.state_delta.memory.is_empty());
}

fn check_fault(
    policy: AccessControls,
    ctrl_fgwte: bool,
    index: usize,
    rt: u32,
    read: bool,
    target: Option<ExceptionLevel>,
) {
    let mut env = environment(policy, ctrl_fgwte, false);
    let word = MSR[index] | rt | if read { READ } else { 0 };
    let execution = run_with_gcs(&mut env, word, true);
    verify_fault(
        &execution,
        target,
        TRAP_PREFIX[index] | (rt << 5) | u32::from(read),
    );
}

fn check_bank(policy: AccessControls, index: usize, level: ExceptionLevel) {
    let mut env = environment(policy, false, false);
    let expected = if level == El0 {
        GCSCRE0_MASK
    } else {
        GCSCR_MASK
    };
    let msr = run_with_gcs(&mut env, MSR[index] | RT, true);
    complete(&msr);
    assert_eq!(msr.outcome.state_delta.registers.len(), 1);
    assert_eq!(
        msr.outcome.state_delta.registers[0].register,
        control_register(level)
    );
    for bank in [El0, El1, El2, El3] {
        assert_eq!(
            env.arm64_gcs_control_fields(bank).unwrap().bits(),
            if bank == level { expected } else { OLD }
        );
        assert_eq!(
            env.read_register(stack_pointer(bank)).unwrap().low_u64(),
            POINTER
        );
    }
    assert_eq!(env.read_register(EXLOCK).unwrap().low_u64(), 1);
    let fields = env.arm64_gcs_control_fields(level).unwrap();
    assert!(fields.pcrsel() && fields.rvchken() && fields.pushmen() && fields.stren());
    assert_eq!(fields.ntr(), level == El0);
    assert_eq!(fields.exlocken(), level != El0);
    env.set_register(control_register(level), bits(u64::MAX))
        .unwrap();
    let mrs = run_with_gcs(&mut env, MSR[index] | READ | RT, true);
    complete(&mrs);
    assert_eq!(
        env.read_register(regmap::gpr(RT, 64)).unwrap().low_u64(),
        expected
    );
    complete(&run_with_gcs(&mut env, MSR[index] | 31, true));
    assert_eq!(env.arm64_gcs_control_fields(level).unwrap().bits(), 0);
}

fn set(env: &mut ConcreteEnvironment, register: RegisterDesc, value: u64) {
    env.set_register(register, BitVector::from_u64(value, register.bits).unwrap())
        .unwrap();
}

fn value(env: &ConcreteEnvironment, register: RegisterDesc) -> u64 {
    env.register(register).unwrap().low_u64()
}

fn write_control(env: &mut ConcreteEnvironment, bank: usize, bits: u64) {
    set(env, regmap::gpr(RT, 64), bits);
    complete(&run_with_gcs(env, MSR[bank] | RT, true));
}

fn chkfeat(env: &mut ConcreteEnvironment, enabled: bool) {
    let selector = regmap::gpr(16, 64);
    set(env, selector, 0x101);
    complete(&run_with_gcs(env, 0xd503_251f, true));
    assert_eq!(value(env, selector), 0x101 - u64::from(enabled));
}

fn probe_live_controls() {
    const ISB: u32 = 0xd503_3fdf;
    const BL: u32 = 0x9400_0002;
    const RET_X0: u32 = 0xd65f_0000;
    const GCSSTR_X0_X1: u32 = 0xd91f_0c20;
    const GCSPUSHM_X0: u32 = 0xd50b_7700;

    let mut env = environment(controls(El1), false, false)
        .with_arm64_gcs_live_controls(
            gcs_live::Policy::new(El1).with_context_synchronized_controls([OLD; 4]),
        )
        .with_arm64_gcs_stack(gcs::StackPolicy {
            controls: Default::default(),
            endian: MemoryEndian::Little,
            translate: |access| {
                Ok(gcs::StackMapping {
                    virtual_address: access.logical_address,
                    backing_address: access.logical_address,
                    permitted: true,
                })
            },
        })
        .with_arm64_gcs_store(gcs::StorePolicy {
            controls: Default::default(),
            endian: MemoryEndian::Little,
            translate: |access| {
                Ok(gcs::StoreMapping {
                    backing_address: access.logical_address,
                    guarded_store_permitted: true,
                })
            },
        });
    let stack = stack_pointer(El1);
    env.initialize_memory_bytes(AddrSpace::Data, &bits(0x1228), &[0; 24])
        .unwrap();
    set(&mut env, regmap::gpr(1, 64), 0x1238);
    set(&mut env, regmap::gpr(0, 64), 0xabcc);
    chkfeat(&mut env, false);

    // Direct reads select the latest written value. An ISB admits the last
    // pending value to indirect reads and retains its instruction-only trace.
    write_control(&mut env, 1, 0);
    write_control(&mut env, 1, 1);
    complete(&run_with_gcs(&mut env, MSR[1] | READ | RT, true));
    assert_eq!(value(&env, regmap::gpr(RT, 64)), 1);
    chkfeat(&mut env, false);
    let dmb = run_with_gcs(&mut env, 0xd503_3fbf, true);
    assert!(matches!(
        dmb.completion,
        Err(architectura::reference::ReferenceCompletionError::Lift(_))
    ));
    chkfeat(&mut env, false);
    complete(&run_with_gcs(&mut env, BL, true));
    assert_eq!(value(&env, stack), POINTER);
    let isb = run_with_gcs(&mut env, ISB, true);
    complete(&isb);
    assert!(matches!(
        isb.outcome.events.as_slice(),
        [ExecutionEvent::InstructionFence(_)]
    ));
    chkfeat(&mut env, true);
    let call = run_with_gcs(&mut env, BL, true);
    complete(&call);
    assert_eq!(call.outcome.state_delta.memory[0].value.low_u64(), 0x1004);
    assert_eq!(value(&env, stack), 0x1228);
    complete(&run_with_gcs(&mut env, RET_X0, true));
    assert_eq!(value(&env, stack), 0x1230);

    // STREn and PUSHMEn can independently permit access with PCRSEL clear.
    write_control(&mut env, 1, 0x300);
    complete(&run_with_gcs(&mut env, ISB, true));
    chkfeat(&mut env, false);
    let store = run_with_gcs(&mut env, GCSSTR_X0_X1, true);
    complete(&store);
    assert_eq!(store.outcome.state_delta.memory[0].value.low_u64(), 0xabcc);
    let push = run_with_gcs(&mut env, GCSPUSHM_X0, true);
    complete(&push);
    assert!(push.outcome.state_delta.memory.is_empty());

    // PCRSEL also depends on the resolved HCRX gate outside the host regime.
    write_control(&mut env, 1, 1);
    complete(&run_with_gcs(&mut env, ISB, true));
    env.arm64_gcs_live_controls_mut().unwrap().el2_enabled = true;
    chkfeat(&mut env, false);
    env.arm64_gcs_live_controls_mut().unwrap().hcrx_gcs_enabled = true;
    chkfeat(&mut env, true);

    // The EL0 indirect nTR read sees the same synchronized bank.
    write_control(&mut env, 0, 0x400);
    env.arm64_gcs_live_controls_mut().unwrap().current_el = El0;
    let el0_pointer_read = 0xd53b_2520 | RT;
    verify_fault(
        &run_with_gcs(&mut env, el0_pointer_read, true),
        Some(El1),
        0x6232_c92b,
    );
    complete(&run_with_gcs(&mut env, ISB, true));
    complete(&run_with_gcs(&mut env, el0_pointer_read, true));
    assert_eq!(value(&env, regmap::gpr(RT, 64)), POINTER & !7);

    let mut eager = environment(controls(El1), false, false)
        .with_arm64_gcs_live_controls(gcs_live::Policy::new(El1));
    chkfeat(&mut eager, false);
    write_control(&mut eager, 1, 1);
    chkfeat(&mut eager, true);
}

fn probe_live_exception_controls() {
    for (boundary, mask) in [("entry", 1 << 22), ("return", 1 << 11)] {
        let mut env = environment(controls(El1), false, false)
            .with_arm64_gcs_live_controls(
                gcs_live::Policy::new(El0).with_context_synchronized_controls([OLD; 4]),
            )
            .with_arm64_exception_pe(exception_transition::Policy {
                status: StatusPolicy::default(),
                synchronization: ContextSynchronization::from_registers(1 << 44, mask).unwrap(),
            })
            .with_arm64_gcs_exception_register_writes(WriteControls {
                aa64_implemented: true,
                ..Default::default()
            });
        for (reg, bits) in [
            (arch::PSTATE, 5),
            (arch::VBAR_EL1, 0x4000),
            (EXLOCK, 0),
            (saved_program_status(El1).unwrap(), 5),
            (exception_link_register(El1).unwrap(), 0x2000),
            (regmap::flag(regmap::N), 0),
            (regmap::flag(regmap::Z), 0),
            (regmap::flag(regmap::C), 0),
            (regmap::flag(regmap::V), 0),
        ] {
            set(&mut env, reg, bits);
        }
        write_control(&mut env, 1, 0x40);
        assert_eq!(value(&env, EXLOCK), 0);
        if boundary == "entry" {
            env.enter_arm64_exception(EntryRequest {
                vector: Vector::Synchronous,
                preferred_return: 0x2000,
                esr: None,
                far: None,
                zero_saved_btype: false,
            })
            .unwrap();
            assert_eq!(value(&env, EXLOCK), 1);
            let blocked = run_with_gcs(&mut env, 0xd518_4020 | RT, true);
            verify_fault_name(&blocked, "aarch64.gcs.exlock_el1", Some(0xb610_0000));
        } else {
            complete(&run_with_gcs(&mut env, 0xd69f_03e0, true));
            assert_ne!(value(&env, arch::PSTATE) & arch::IL, 0);
            assert_eq!(value(&env, EXLOCK), 0);
        }
    }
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
        (
            AccessControls {
                effective_nv: EffectiveNv::from_bits(7).unwrap(),
                ..controls(El1)
            },
            0,
            El0,
        ),
    ] {
        check_bank(policy, index, level);
    }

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
    check_fault(controls(El0), false, 0, 31, true, None);
    check_fault(controls(El0), false, 0, RT, false, None);
    check_fault(el1, false, 0, 31, true, Some(El2));
    check_fault(el1, false, 0, 31, false, Some(El3));
    check_fault(el1, false, 1, RT, false, Some(El2));
    check_fault(el1, false, 1, RT, true, Some(El3));
    check_fault(
        AccessControls {
            el3: Some(El3Permission::PriorityUndefined),
            ..el1
        },
        false,
        1,
        RT,
        false,
        None,
    );
    check_fault(controls(El2), false, 4, RT, true, None);
    check_fault(
        AccessControls {
            vhe_implemented: false,
            el2_in_host: true,
            ..controls(El2)
        },
        false,
        4,
        RT,
        false,
        None,
    );
    check_fault(controls(El3), false, 3, RT, true, None);

    let el3 = AccessControls {
        el3: Some(El3Permission::Enabled),
        ..controls(El3)
    };
    check_fault(el3, true, 3, 31, false, Some(El3));
    let mut env = environment(el3, true, false);
    complete(&run_with_gcs(&mut env, MSR[3] | READ | RT, true));
    complete(&run_with_gcs(&mut env, POINTER_MSR_EL3 | RT, true));
    let mut env = environment(
        AccessControls {
            trap_el3_write: true,
            ..el3
        },
        false,
        false,
    );
    complete(&run_with_gcs(&mut env, MSR[3] | RT, true));
    verify_fault(
        &run_with_gcs(&mut env, POINTER_MSR_EL3 | RT, true),
        Some(El3),
        0x6233892a,
    );

    for (index, nv) in [(1, 7), (4, 5)] {
        let policy = AccessControls {
            effective_nv: EffectiveNv::from_bits(nv).unwrap(),
            ..controls(El1)
        };
        for read in [false, true] {
            let word = MSR[index] | RT | if read { READ } else { 0 };
            assert_eq!(
                Access::from_word(word).unwrap().resolve(policy),
                Ok(Destination::NestedMemory { offset: 0x8d0 })
            );
            let mut env = environment(policy, false, false);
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
    check_fault(nv, false, 2, 31, true, Some(El2));
    check_fault(nv, false, 4, RT, false, Some(El2));

    for gcs in [false, true] {
        let mut env = environment(controls(El1), false, true);
        complete(&run_with_gcs(&mut env, MSR[1] | RT, gcs));
        assert_eq!(
            env.arm64_gcs_control_fields(El1),
            Some(ControlFields::from_raw(El1, OLD))
        );
        complete(&run_with_gcs(&mut env, MSR[1] | READ | RT, gcs));
        assert_eq!(
            env.read_register(regmap::gpr(RT, 64)).unwrap().low_u64(),
            0x456
        );
    }
    println!(
        "GCSCR/GCSCRE0 banks, field masks, aliases, trap priorities and legacy routing passed"
    );
    probe_live_controls();
    probe_live_exception_controls();
    println!("GCS field consumers and ISB, exception-entry and return visibility passed");
}
