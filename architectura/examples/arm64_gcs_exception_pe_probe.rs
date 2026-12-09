//! Owned AArch64 PE entry, ERET and ERETAA/B transition checks.
use architectura::arm64::{
    self,
    apple::apflg::{REG_ASPSR_EL1, REG_ASPSR_EL2},
    decode::{sem_index, Farm64Decoder},
    gcs::{
        exception_link_register,
        exception_registers::EffectiveNv,
        exception_transition::{
            self as arch,
            controls::{ExecutionState, LowerSecurity, Regime},
            EntryRequest, Mode, StatusPolicy, Vector,
        },
        saved_program_status, EXLOCK,
    },
    manifest::ARM64_FEATURE_APPLE_APFLG,
    ordering::fetch::ContextSynchronization,
    regmap,
    unprivileged::ExceptionLevel::{El1, El2, El3},
    A64, ARM64_FEATURE_GCS, ARM64_FEATURE_PAUTH_LR, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        exception_transition::{AppleApflg, LevelPolicy, Policy, Profile},
        ExtensionBinding, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    ReferenceTraceEvent, RegisterEnvironment, StateDelta,
};
use architectura_core::{
    BinaryMode, ControlDestination, ControlTarget, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView, LiftCtx, NoDecodeState,
    NoState, RegisterDesc, ReservationId, ResourceLimits,
};

const ERET: u32 = 0xd69f03e0;
const ERETA: [u32; 2] = [0xd69f0bff, 0xd69f0fff];
const CODE: u64 = 0x4404;
const TAGGED: u64 = CODE | (0xab << 56);
const PAC: u64 = 1 << 48;
const VBAR: u64 = 0x8000;
const USER_SP: u64 = 0xa000;
const KERNEL_SP: u64 = 0xb000;

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn set(env: &mut ConcreteEnvironment, register: RegisterDesc, value: u64) {
    env.set_register(register, BitVector::from_u64(value, register.bits).unwrap())
        .unwrap();
}

fn read(env: &mut ConcreteEnvironment, register: RegisterDesc) -> u64 {
    env.read_register(register).unwrap().low_u64()
}

fn no_effects(outputs: Vec<BitVector>) -> OpaqueResult {
    OpaqueResult {
        outputs,
        effects: Some(StateDelta::default()),
        fault: None,
    }
}

fn environment(
    mode: u64,
    locked: bool,
    exlock_enabled: bool,
    auth_failure: bool,
) -> ConcreteEnvironment {
    let mut services = State::default();
    services.extensions.insert(
        ("aarch64.pauth.context".into(), 0),
        ExtensionBinding {
            inputs: vec![32, 64, 64, 64, 64, 3],
            outputs: vec![64; 13],
            max_mutations: 0,
            state: Vec::new(),
            execute: |_, _, i| {
                assert_eq!(i.arguments[1].low_u64(), TAGGED | PAC);
                let flags = 0b1011 | (1 << 6);
                Ok(no_effects(
                    [0, 0, PAC, 0, PAC, flags, PAC, 0, 0, 0, 0, 0, 0]
                        .into_iter()
                        .map(bits)
                        .collect(),
                ))
            },
        },
    );
    services.extensions.insert(
        ("aarch64.pauth.compute.impdef".into(), 0),
        ExtensionBinding {
            inputs: vec![1, 64, 64, 64, 64, 64, 1],
            outputs: vec![64],
            max_mutations: 0,
            state: vec![u8::from(auth_failure)],
            execute: |state, _, _| Ok(no_effects(vec![bits(if state[0] == 0 { PAC } else { 0 })])),
        },
    );
    services.extensions.insert(
        ("aarch64.pauth.failure".into(), 0),
        ExtensionBinding {
            inputs: vec![1, 32, 64],
            outputs: Vec::new(),
            max_mutations: 0,
            state: Vec::new(),
            execute: |_, _, i| {
                let mut effect = no_effects(Vec::new());
                if i.arguments[0].low_u64() != 0 {
                    effect.fault = Some(EnvironmentError::architectural_fault(FaultKind::new(
                        "aarch64.pauth.failure",
                        FaultTrigger::Privileged,
                        FaultClass::Fault,
                    )));
                }
                Ok(effect)
            },
        },
    );
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services)
        .with_arm64_exception_pe(Policy {
            synchronization: ContextSynchronization::from_registers(1 << 44, 0).unwrap(),
            status: StatusPolicy {
                exlock_enabled,
                instruction_address: arch::InstructionAddress {
                    tbi0: true,
                    tbi1: true,
                },
                ..StatusPolicy::default()
            },
        });
    for (register, value) in [
        (arch::PSTATE, mode),
        (EXLOCK, u64::from(locked)),
        (arch::SP_EL0, USER_SP),
        (arch::SP_EL1, KERNEL_SP),
        (
            regmap::REG_SP,
            if mode == 5 {
                KERNEL_SP + 8
            } else {
                USER_SP + 8
            },
        ),
        (arch::VBAR_EL1, VBAR),
        (saved_program_status(El1).unwrap(), 5),
        (exception_link_register(El1).unwrap(), TAGGED),
        (regmap::flag(regmap::N), 1),
        (regmap::flag(regmap::Z), 0),
        (regmap::flag(regmap::C), 1),
        (regmap::flag(regmap::V), 0),
    ] {
        set(&mut env, register, value);
    }
    env
}

fn run_with_gcs(env: &mut ConcreteEnvironment, word: u32, implemented: bool) -> ReferenceExecution {
    run_with_features(
        env,
        word,
        [ARM64_FEATURE_PAUTH_LR]
            .into_iter()
            .chain(implemented.then_some(ARM64_FEATURE_GCS)),
    )
}

fn run_with_features(
    env: &mut ConcreteEnvironment,
    word: u32,
    features: impl IntoIterator<Item = DecodeFeature>,
) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(features, &limits).unwrap();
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

fn entry(env: &mut ConcreteEnvironment) -> u64 {
    let entry = env
        .enter_arm64_exception(EntryRequest {
            vector: Vector::Synchronous,
            preferred_return: CODE,
            esr: Some(0x56000000),
            far: None,
            zero_saved_btype: false,
        })
        .unwrap();
    assert_eq!(entry.mode, Mode::El1h);
    assert_eq!(entry.effects.registers[0].register, arch::ESR_EL1);
    assert!(entry.effects.reservation_clears.is_empty());
    entry.target
}

fn check_completed_return(
    env: &mut ConcreteEnvironment,
    execution: &ReferenceExecution,
    target: u64,
) {
    assert_eq!(branch_target(execution), target);
    assert_eq!(
        execution.outcome.state_delta.reservation_clears,
        vec![ReservationId(0)]
    );
    assert!(env.arm64_hint_state_mut().unwrap().event_register());
}

fn check_higher_levels() {
    let regime = Regime {
        execution: [Some(ExecutionState::Aarch64); 4],
        el2_enabled: true,
        ..Regime::default()
    };
    let mut levels = [LevelPolicy::default(); 4];
    levels[El2 as usize] = LevelPolicy {
        instruction_address: arch::InstructionAddress {
            tbi0: true,
            tbi1: false,
        },
        single_address_range: true,
        exlock_enabled: true,
        ..LevelPolicy::default()
    };
    let request = EntryRequest {
        vector: Vector::Synchronous,
        preferred_return: CODE,
        esr: Some(0x96000004),
        far: Some(0x1234),
        zero_saved_btype: false,
    };
    let bank2 = arch::exception_registers(El2).unwrap();
    let bank3 = arch::exception_registers(El3).unwrap();
    let elr2 = exception_link_register(El2).unwrap();
    let elr3 = exception_link_register(El3).unwrap();
    let spsr1 = saved_program_status(El1).unwrap();
    let spsr2 = saved_program_status(El2).unwrap();
    let spsr3 = saved_program_status(El3).unwrap();
    let setup = |mode: Mode, regime: Regime| {
        let mut env = environment(mode as u64, false, false, false).with_arm64_exception_profile(
            Profile::new(arch::StatusFeatures::default(), regime, levels),
        );
        for (reg, value) in [
            (bank2.vbar, VBAR | (0xab << 56)),
            (bank3.vbar, 0x9000),
            (arch::SP_EL2, 0xc000),
            (arch::SP_EL3, 0xd000),
            (regmap::REG_SP, mode.stack_bank().id.cid as u64 + 0x10000),
        ] {
            set(&mut env, reg, value);
        }
        env
    };
    for (from, vector_offset, lock) in [
        (Mode::El1h, 0x400, 0),
        (Mode::El2t, 0, 1),
        (Mode::El2h, 0x200, 1),
    ] {
        let mut env = setup(from, regime);
        let active = read(&mut env, regmap::REG_SP);
        let entered = env.enter_arm64_exception_at(El2, request).unwrap();
        assert_eq!(
            (entered.target, entered.mode),
            (VBAR + vector_offset, Mode::El2h)
        );
        assert_eq!(read(&mut env, bank2.esr), 0x96000004);
        assert_eq!(read(&mut env, bank2.far), 0x1234);
        assert_eq!(read(&mut env, elr2), CODE);
        assert_eq!(read(&mut env, spsr2), 0xa000_0000 | from as u64);
        assert_eq!(read(&mut env, EXLOCK), lock);
        if from != Mode::El2h {
            assert_eq!(read(&mut env, regmap::REG_SP), 0xc000);
            assert_eq!(read(&mut env, from.stack_bank()), active);
        }
        let eret = run_with_gcs(&mut env, ERET, true);
        check_completed_return(&mut env, &eret, CODE);
        assert_eq!(env.arm64_exception_pe_state(), Some((from, false)));
        assert_eq!(read(&mut env, regmap::REG_SP), active);
    }

    let mut mixed = regime;
    mixed.execution[El1 as usize] = Some(ExecutionState::Aarch32);
    let mut env = setup(Mode::El0t, mixed);
    assert_eq!(
        env.enter_arm64_exception_at(El2, request).unwrap().target,
        VBAR + 0x600
    );
    mixed.el0_in_host = true;
    let mut env = setup(Mode::El0t, mixed);
    assert_eq!(
        env.enter_arm64_exception_at(El2, request).unwrap().target,
        VBAR + 0x400
    );

    let mut env = setup(Mode::El2t, regime);
    let entered = env.enter_arm64_exception_at(El3, request).unwrap();
    assert_eq!((entered.target, entered.mode), (0x9400, Mode::El3h));
    assert_eq!(read(&mut env, bank3.esr), 0x96000004);
    assert_eq!(read(&mut env, spsr3), 0xa000_0000 | Mode::El2t as u64);
    assert_eq!(read(&mut env, elr3), CODE);
    set(&mut env, elr3, (0xcd << 56) | (1 << 55) | CODE);
    let eret = run_with_gcs(&mut env, ERET, true);
    check_completed_return(&mut env, &eret, (1 << 55) | CODE);
    assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El2t, false)));

    for security in [LowerSecurity::Secure, LowerSecurity::RootOnly] {
        let mut env = setup(
            Mode::El3h,
            Regime {
                security_below_el3: security,
                ..regime
            },
        );
        set(&mut env, elr3, CODE);
        set(&mut env, spsr3, Mode::El2h as u64);
        let eret = run_with_gcs(&mut env, ERET, true);
        check_completed_return(&mut env, &eret, CODE);
        assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El3h, true)));
    }

    let check_trap = |env: &mut ConcreteEnvironment, word, esr| {
        let trapped = run_with_gcs(env, word, true);
        assert!(
            matches!(trapped.completion, Ok(ReferenceCompletion::ArchitecturalExit(ref exit))
            if exit.kind.name == "aarch64.eret.trap_el2")
        );
        assert!(trapped.trace.iter().any(|event| matches!(event,
            ReferenceTraceEvent::FaultWithValue { value, .. } if value.low_u64() == esr)));
        assert!(trapped.outcome.state_delta.registers.is_empty());
        assert!(trapped.outcome.state_delta.reservation_clears.is_empty());
        assert!(env.arm64_hint_state_mut().is_none());
    };
    for (word, esr) in [
        (ERET, 0x6a00_0000),
        (ERETA[0], 0x6a00_0002),
        (ERETA[1], 0x6a00_0003),
    ] {
        let mut env = setup(
            Mode::El1h,
            Regime {
                eret_fgt: true,
                ..regime
            },
        );
        check_trap(&mut env, word, esr);
    }
    let virtual_el2 = Regime {
        effective_nv: EffectiveNv::from_bits(5).unwrap(),
        effective_nvtge: true,
        ..regime
    };
    let mut env = setup(Mode::El1h, virtual_el2);
    check_trap(&mut env, ERET, 0x6a00_0000);
    assert_eq!(
        env.enter_arm64_exception_at(El1, request).unwrap().target,
        VBAR + 0x200
    );
    assert_eq!(read(&mut env, spsr1) & 0x1f, Mode::El2h as u64);
    let eret = run_with_gcs(&mut env, ERET, true);
    check_completed_return(&mut env, &eret, CODE);
    assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El1h, false)));

    let mut env = setup(
        Mode::El1h,
        Regime {
            nvhcr_tge: true,
            ..virtual_el2
        },
    );
    let eret = run_with_gcs(&mut env, ERET, true);
    check_completed_return(&mut env, &eret, TAGGED);
    assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El1h, true)));
}

fn check_apple_apflg() {
    const NON_AP: u64 = 1 << 20;
    const READ_EL1: u32 = 0xd53e_f860;
    const WRITE_EL1: u32 = 0xd51e_f860;
    const READ_EL2: u32 = 0xd53e_f8c0;
    const WRITE_EL2: u32 = 0xd51e_f8c0;
    const READ_EL12: u32 = 0xd53e_fce0;
    const POWER_ON_AP: u64 = 3;
    let profile = |apple| {
        Profile::new(
            arch::StatusFeatures::default(),
            Regime {
                execution: [
                    Some(ExecutionState::Aarch64),
                    Some(ExecutionState::Aarch64),
                    Some(ExecutionState::Aarch64),
                    None,
                ],
                el2_enabled: true,
                ..Regime::default()
            },
            [LevelPolicy::default(); 4],
        )
        .with_apple_apflg(apple)
    };
    let bindings = || arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap();
    let run = |env: &mut ConcreteEnvironment, word| {
        run_with_features(env, word, [ARM64_FEATURE_APPLE_APFLG])
    };
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings())
        .with_arm64_exception_profile(profile(AppleApflg {
            el2_host: true,
            guest_eret_restores: Some(true),
            ..AppleApflg::default()
        }));
    for (reg, value) in [
        (arch::PSTATE, Mode::El0t as u64),
        (arch::SP_EL1, KERNEL_SP),
        (arch::SP_EL2, KERNEL_SP + 0x1000),
        (regmap::REG_SP, USER_SP),
        (arch::VBAR_EL1, VBAR),
        (arch::exception_registers(El2).unwrap().vbar, 0x9000),
        (regmap::REG_APPLE_APFLG_ENABLED, 1),
        (regmap::REG_APPLE_APFLG_FLAGS, POWER_ON_AP),
        (regmap::flag(regmap::N), 1),
        (regmap::flag(regmap::Z), 0),
        (regmap::flag(regmap::C), 1),
        (regmap::flag(regmap::V), 0),
        (REG_ASPSR_EL1, NON_AP),
        (REG_ASPSR_EL2, 0),
    ] {
        set(&mut env, reg, value);
    }
    let request = EntryRequest {
        vector: Vector::Synchronous,
        preferred_return: CODE,
        esr: None,
        far: None,
        zero_saved_btype: false,
    };
    assert_eq!(
        env.enter_arm64_exception(request).unwrap().target,
        VBAR + 0x400
    );
    assert_eq!(
        read(&mut env, saved_program_status(El1).unwrap()),
        0xa000_0000
    );
    assert_eq!(read(&mut env, REG_ASPSR_EL1), NON_AP | 6);
    assert_eq!(read(&mut env, REG_ASPSR_EL2), 0);
    assert!(matches!(
        run(&mut env, READ_EL1).completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(read(&mut env, regmap::gpr(0, 64)), NON_AP | 6);

    // The EL2 return consumes EL2's own bank, while VHE EL12 sees the EL1 bank.
    set(&mut env, regmap::REG_APPLE_APFLG_FLAGS, 2);
    assert_eq!(
        env.enter_arm64_exception_at(El2, request).unwrap().target,
        0x9400
    );
    assert_eq!(read(&mut env, REG_ASPSR_EL2), 4);
    for (word, expected) in [(READ_EL12, NON_AP | 6), (READ_EL2, 4)] {
        assert!(matches!(
            run(&mut env, word).completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert_eq!(read(&mut env, regmap::gpr(0, 64)), expected);
    }
    assert!(matches!(
        run(&mut env, WRITE_EL2 | 31).completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(read(&mut env, REG_ASPSR_EL2), 0);
    // The host can run with EnAPFLG clear and restore an enabled guest.
    set(&mut env, regmap::REG_APPLE_APFLG_ENABLED, 0);
    let eret = run(&mut env, ERET);
    check_completed_return(&mut env, &eret, CODE);
    assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El1h, false)));
    assert_eq!(read(&mut env, regmap::REG_APPLE_APFLG_FLAGS), 0);

    set(&mut env, regmap::REG_APPLE_APFLG_ENABLED, 1);
    set(&mut env, regmap::gpr(3, 64), NON_AP | 2);
    assert!(matches!(
        run(&mut env, WRITE_EL1 | 3).completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    let eret = run(&mut env, ERET);
    check_completed_return(&mut env, &eret, CODE);
    assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El0t, false)));
    assert_eq!(read(&mut env, regmap::REG_APPLE_APFLG_FLAGS), 1);
    assert!(env.register(EXLOCK).is_none());

    // The trap needs neither saved flags nor a destination GPR.
    let mut trap = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings())
        .with_arm64_exception_profile(profile(AppleApflg {
            el1_aspsr_traps_to_el2: true,
            ..AppleApflg::default()
        }));
    set(&mut trap, arch::PSTATE, Mode::El1h as u64);
    let trapped = run(&mut trap, READ_EL1 | 5);
    assert!(
        matches!(trapped.completion, Ok(ReferenceCompletion::ArchitecturalExit(ref exit))
        if exit.kind.name == "aarch64.system_access.trap_el2")
    );
    assert!(trapped.trace.iter().any(|event| matches!(event,
        ReferenceTraceEvent::FaultWithValue { value, .. } if value.low_u64() == 0x6237_bcb1)));
    assert!(trapped.outcome.state_delta.registers.is_empty());

    let mut services = State::default();
    services.extensions.insert(
        ("arm.mrs".into(), 0),
        ExtensionBinding {
            inputs: vec![16],
            outputs: vec![64],
            max_mutations: 0,
            state: Vec::new(),
            execute: |_, _, i| {
                assert_eq!(i.descriptor.identity.revision, 0);
                assert_eq!(i.arguments[0].low_u64(), 0xf7c3);
                Ok(no_effects(vec![bits(6)]))
            },
        },
    );
    let mut legacy = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings())
        .with_arm64_services(services);
    assert!(matches!(
        run(&mut legacy, READ_EL1).completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(read(&mut legacy, regmap::gpr(0, 64)), 6);
}

fn main() {
    let mut env = environment(0, true, true, false);
    let eret = run_with_gcs(&mut env, ERET, true);
    assert!(
        matches!(eret.completion, Ok(ReferenceCompletion::ArchitecturalExit(ref exit))
        if exit.kind.name == "aarch64.undefined_instruction")
    );
    assert!(eret.outcome.state_delta.registers.is_empty());
    assert!(eret.outcome.state_delta.reservation_clears.is_empty());
    assert_eq!(entry(&mut env), VBAR + 0x400);
    assert_eq!(read(&mut env, EXLOCK), 0);
    assert_eq!(
        read(&mut env, saved_program_status(El1).unwrap()),
        arch::EXLOCK_MASK | 0xa000_0000
    );
    assert_eq!(read(&mut env, arch::SP_EL0), USER_SP + 8);
    assert_eq!(read(&mut env, regmap::REG_SP), KERNEL_SP);
    let eret = run_with_gcs(&mut env, ERET, true);
    check_completed_return(&mut env, &eret, CODE);
    assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El0t, false)));
    assert_eq!(read(&mut env, EXLOCK), 1);
    assert_eq!(read(&mut env, regmap::REG_SP), USER_SP + 8);

    let mut env = environment(4, false, true, false);
    assert_eq!(entry(&mut env), VBAR);
    assert_eq!(read(&mut env, EXLOCK), 1);
    assert_eq!(
        read(&mut env, saved_program_status(El1).unwrap()) & arch::EXLOCK_MASK,
        0
    );
    let eret = run_with_gcs(&mut env, ERET, true);
    check_completed_return(&mut env, &eret, CODE);
    assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El1t, false)));
    assert_eq!(read(&mut env, EXLOCK), 0);

    let mut env = environment(5, false, true, false);
    set(
        &mut env,
        saved_program_status(El1).unwrap(),
        4 | arch::EXLOCK_MASK | (1 << 30),
    );
    let eret = run_with_gcs(&mut env, ERET, true);
    check_completed_return(&mut env, &eret, CODE);
    assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El1h, true)));
    assert_eq!(read(&mut env, regmap::flag(regmap::Z)), 1);
    assert_eq!(read(&mut env, EXLOCK), 0);
    assert_eq!(read(&mut env, regmap::REG_SP), KERNEL_SP + 8);

    let mut env = environment(5, true, false, false);
    set(&mut env, saved_program_status(El1).unwrap(), 0x10);
    set(
        &mut env,
        exception_link_register(El1).unwrap(),
        0x1234_5678_fedc_ba9b,
    );
    let eret = run_with_gcs(&mut env, ERET, true);
    check_completed_return(&mut env, &eret, 0xfedc_ba98);
    assert_eq!(env.arm64_exception_pe_state(), Some((Mode::El1h, true)));
    assert_eq!(read(&mut env, EXLOCK), 1);

    for word in ERETA {
        let mut env = environment(5, false, false, false);
        set(
            &mut env,
            saved_program_status(El1).unwrap(),
            5 | arch::EXLOCK_MASK,
        );
        set(
            &mut env,
            exception_link_register(El1).unwrap(),
            TAGGED | PAC,
        );
        let eret = run_with_gcs(&mut env, word, true);
        check_completed_return(&mut env, &eret, CODE);
        assert_eq!(read(&mut env, EXLOCK), 1);
        assert!(eret.outcome.events.iter().any(|event| matches!(event,
            ExecutionEvent::Opaque { descriptor, .. } if descriptor.identity.revision == 1
                && descriptor.identity.name == "aarch64.pauth.exception_return.state")));

        let mut env = environment(5, false, false, true);
        set(
            &mut env,
            exception_link_register(El1).unwrap(),
            TAGGED | PAC,
        );
        let failed = run_with_gcs(&mut env, word, true);
        assert!(
            matches!(failed.completion, Ok(ReferenceCompletion::ArchitecturalExit(ref exit))
            if exit.kind.name == "aarch64.pauth.failure")
        );
        assert!(failed.outcome.state_delta.registers.is_empty());
        assert!(failed.outcome.state_delta.reservation_clears.is_empty());
        assert!(env.arm64_hint_state_mut().is_none());
    }
    check_higher_levels();
    check_apple_apflg();
    println!(
        "EL0/EL1 exception entry, banked SP, EXLOCK, ordinary and authenticated return passed"
    );
    println!("EL2/EL3 exception banks, vector groups, security constraints, FGT and NV3 passed");
    println!("Apple APFLG EL1/EL2 save and restore, ASPSR access, alias and TIDCP passed");
}
