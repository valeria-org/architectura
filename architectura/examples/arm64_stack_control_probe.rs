//! Execute A64 CurrentEL, SPSel and SP_ELx through the live exception profile.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    gcs::{
        exception_registers::EffectiveNv,
        exception_transition::{
            controls::{ExecutionState, Regime},
            Mode, StatusFeatures, SP_EL0, SP_EL1, SP_EL2, SP_EL3,
        },
    },
    guest::Bindings,
    regmap::{self, REG_PSTATE, REG_SP},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::exception_transition::{LevelPolicy, Profile},
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, LiftCtx, NoDecodeState,
    NoState, RegisterDesc, ResourceLimits,
};

const PC: u64 = 0x1000;
const X0: RegisterDesc = regmap::gpr(0, 64);
const X1: RegisterDesc = regmap::gpr(1, 64);
const PSTATE_OTHER: u64 = 0x0040_02c0;
const MRS_CURRENT_EL: u32 = 0xd538_4240;
const MRS_SPSEL: u32 = 0xd538_4200;
const MSR_SPSEL: u32 = 0xd518_4200;
const SPSEL_IMMEDIATE: u32 = 0xd500_40bf;
const MRS_SP_EL0: u32 = 0xd538_4100;
const MSR_SP_EL0: u32 = 0xd518_4100;
const MRS_SP_EL1: u32 = 0xd53c_4100;
const MSR_SP_EL1: u32 = 0xd51c_4100;
const MRS_SP_EL2: u32 = 0xd53e_4100;
const MSR_SP_EL2: u32 = 0xd51e_4100;

fn set(env: &mut ConcreteEnvironment, register: RegisterDesc, value: u64) {
    env.set_register(register, BitVector::from_u64(value, register.bits).unwrap())
        .unwrap();
}

fn read(env: &ConcreteEnvironment, register: RegisterDesc) -> u64 {
    env.register(register).unwrap().low_u64()
}

fn setup(mode: Mode, nv: u8, el2_enabled: bool) -> ConcreteEnvironment {
    let profile = Profile::new(
        StatusFeatures::default(),
        Regime {
            execution: [Some(ExecutionState::Aarch64); 4],
            el2_enabled,
            effective_nv: EffectiveNv::from_bits(nv).unwrap(),
            ..Regime::default()
        },
        [LevelPolicy::default(); 4],
    );
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, 1 << 2, None).unwrap())
        .with_arm64_exception_profile(profile);
    for (register, value) in [
        (REG_PSTATE, PSTATE_OTHER | mode as u64),
        (REG_SP, 0x4000),
        (SP_EL0, 0x1000),
        (SP_EL1, 0x2000),
        (SP_EL2, 0x3000),
        (SP_EL3, 0x5000),
        (X0, 0xdead),
        (X1, 0x9001),
        (regmap::gpr(17, 64), 0x7777),
    ] {
        set(&mut env, register, value);
    }
    env
}

fn execute(env: &mut ConcreteEnvironment, word: u32) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|index| DecodeFeature(index as u16)),
        &limits,
    )
    .unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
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
        &insn,
        entry,
    );
    emitter.finish_vm(lifted)
}

fn retire(env: &mut ConcreteEnvironment, word: u32) {
    let execution = execute(env, word);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:#010x}: {:?}",
        execution.completion
    );
}

fn check_read(env: &mut ConcreteEnvironment, word: u32, expected: u64) {
    retire(env, word);
    assert_eq!(read(env, X0), expected, "{word:#010x}");
}

fn check_fault(env: &mut ConcreteEnvironment, word: u32, name: &str, esr: Option<u32>) {
    let old_dest = read(env, X0);
    let result = execute(env, word);
    assert!(
        matches!(&result.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == name),
        "{word:#010x}: {:?}",
        result.completion
    );
    let syndrome = result.outcome.events.iter().find_map(|event| match event {
        ExecutionEvent::Opaque {
            fault: Some(EnvironmentError::ArchitecturalValueFault { value, .. }),
            ..
        } => Some(value.low_u64() as u32),
        _ => None,
    });
    assert_eq!(syndrome, esr, "{word:#010x}");
    assert_eq!(read(env, X0), old_dest);
    assert!(result.outcome.state_delta.registers.is_empty());
}

fn main() {
    let undef = "aarch64.undefined_instruction";
    let trap = "aarch64.system_access.trap_el2";
    let mut lower = setup(Mode::El0t, 7, true);
    for word in [
        MRS_CURRENT_EL,
        MRS_SPSEL,
        MSR_SPSEL | 1,
        SPSEL_IMMEDIATE | 0x100,
        MRS_SP_EL0,
        MSR_SP_EL0 | 1,
        MRS_SP_EL1,
        MSR_SP_EL1 | 1,
        MRS_SP_EL2,
        MSR_SP_EL2 | 1,
    ] {
        check_fault(&mut lower, word, undef, None);
    }

    for (thread, handler, bank, initial) in [
        (Mode::El1t, Mode::El1h, SP_EL1, 0x2000),
        (Mode::El2t, Mode::El2h, SP_EL2, 0x3000),
        (Mode::El3t, Mode::El3h, SP_EL3, 0x5000),
    ] {
        let mut env = setup(thread, 0, true);
        check_read(&mut env, MRS_CURRENT_EL, u64::from(thread as u8));
        check_read(&mut env, MRS_SPSEL, 0);
        check_fault(&mut env, MRS_SP_EL0, undef, None);
        check_fault(&mut env, MSR_SP_EL0 | 1, undef, None);
        retire(&mut env, SPSEL_IMMEDIATE | 0xf00);
        assert_eq!(read(&env, REG_PSTATE), PSTATE_OTHER | handler as u64);
        assert_eq!(read(&env, REG_SP), initial);
        check_read(&mut env, MRS_SPSEL, 1);
        check_read(&mut env, MRS_SP_EL0, 0x4000);
        retire(&mut env, MSR_SP_EL0 | 1);
        assert_eq!(read(&env, REG_SP), initial);
        set(&mut env, REG_SP, 0x33330000);
        retire(&mut env, MSR_SPSEL | 31);
        assert_eq!(read(&env, REG_SP), 0x9001);
        assert_eq!(read(&env, bank), 0x33330000);
        assert_eq!(read(&env, REG_PSTATE), PSTATE_OTHER | thread as u64);
        retire(&mut env, MSR_SPSEL | 1);
        assert_eq!(read(&env, REG_SP), 0x33330000);
        retire(&mut env, SPSEL_IMMEDIATE | 0xe00);
        assert_eq!(read(&env, REG_SP), 0x9001);
    }

    for nv in [0, 1, 2, 3, 5, 7] {
        let mut env = setup(Mode::El1h, nv, true);
        check_read(&mut env, MRS_CURRENT_EL, if nv & 1 == 0 { 4 } else { 8 });
        check_fault(&mut env, MRS_SP_EL2, undef, None);
        match nv {
            0 | 2 => check_fault(&mut env, MRS_SP_EL1 | 17, undef, None),
            1 | 3 => {
                check_fault(&mut env, MRS_SP_EL1 | 17, trap, Some(0x6231_1223));
                check_fault(&mut env, MSR_SP_EL1 | 31, trap, Some(0x6231_13e2));
            }
            _ => {
                let result = execute(&mut env, MRS_SP_EL1 | 17);
                assert!(format!("{:?}", result.completion).contains("NVMem(0x240)"));
                assert!(result.outcome.state_delta.registers.is_empty());
            }
        }
        assert_eq!(read(&env, SP_EL1), 0x2000);
    }
    let mut disabled = setup(Mode::El1h, 7, false);
    check_read(&mut disabled, MRS_CURRENT_EL, 4);
    check_fault(&mut disabled, MRS_SP_EL1, undef, None);

    let mut el2 = setup(Mode::El2h, 0, true);
    check_read(&mut el2, MRS_SP_EL1, 0x2000);
    retire(&mut el2, MSR_SP_EL1 | 31);
    check_read(&mut el2, MRS_SP_EL1, 0);
    check_fault(&mut el2, MRS_SP_EL2, undef, None);
    let mut el3 = setup(Mode::El3h, 0, true);
    check_read(&mut el3, MRS_SP_EL2, 0x3000);
    retire(&mut el3, MSR_SP_EL2 | 1);
    check_read(&mut el3, MRS_SP_EL2, 0x9001);
    println!("A64 stack control matched live SP banks, CurrentEL and nested access routing");
}
