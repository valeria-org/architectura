//! Execute scalar FP with live PSTATE.SM and trap enables in guest FPCR.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    fp_exception::{SyndromeFlags, TrapEntry, TRAP_ENABLE_MASK},
    gcs::{exception_link_register, exception_transition as status, saved_program_status, EXLOCK},
    guest::Bindings,
    regmap,
    unprivileged::ExceptionLevel::{El0, El1, El2},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64::trapped_fp_exceptions,
    aarch64_guest::exception_transition::{LevelPolicy, Profile},
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceExecution,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, LiftCtx, NoDecodeState,
    NoState, RegisterDesc, ResourceLimits,
};

const PC: u64 = 0x1000;
const FDIV: u32 = 0x1e22_1820;
const FMUL: u32 = 0x1e22_0820;
const UCVTF_H_FIXED: u32 = 0x1ec3_a020;
const OLD_DEST: u128 = 0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa;
const QC: u64 = 1 << 27;
const FZ: u32 = 1 << 24;

struct Case {
    word: u32,
    operands: [u32; 2],
    fpcr: u32,
    result: u32,
    status: u64,
}

fn set(env: &mut ConcreteEnvironment, register: RegisterDesc, value: u128) {
    env.set_register(
        register,
        BitVector::from_u128(value, register.bits).unwrap(),
    )
    .unwrap();
}

fn vector(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn check_trap_entry(
    env: ConcreteEnvironment,
    execution: &ReferenceExecution,
    causes: u8,
    tge: bool,
) {
    use status::controls::{ExecutionState, Regime};

    let trapped = trapped_fp_exceptions(execution).unwrap();
    assert_eq!(trapped.bits(), causes);
    let regime = Regime {
        execution: [Some(ExecutionState::Aarch64); 4],
        el2_enabled: true,
        hcr_tge: tge,
        ..Regime::default()
    };
    let mut env = env.with_arm64_exception_profile(Profile::new(
        status::StatusFeatures {
            pauth_lr: true,
            ..Default::default()
        },
        regime,
        [LevelPolicy::default(); 4],
    ));
    for register in [
        status::SP_EL0,
        status::SP_EL1,
        status::SP_EL2,
        regmap::REG_SP,
    ] {
        set(&mut env, register, 0x8000);
    }
    set(&mut env, status::PSTATE, 0);
    set(&mut env, EXLOCK, 0);
    set(&mut env, regmap::REG_PACM, 1);
    for flag in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        set(&mut env, regmap::flag(flag), 0);
    }

    let target = if tge { El2 } else { El1 };
    let bank = status::exception_registers(target).unwrap();
    let elr = exception_link_register(target).unwrap();
    let spsr = saved_program_status(target).unwrap();
    for reg in [bank.esr, elr, spsr] {
        set(&mut env, reg, 0);
    }
    set(&mut env, bank.vbar, 0x4000);
    set(&mut env, bank.far, 0xabcd);
    let fields = TrapEntry {
        vecitr: 5,
        ..Default::default()
    };
    let entry = env
        .dispatch_arm64_fp_exception(PC, execution, fields)
        .unwrap()
        .unwrap();
    let get = |reg| env.register(reg).unwrap().low_u64();
    assert_eq!(entry.target, 0x4400);
    assert_eq!(entry.mode.exception_level(), target);
    assert_eq!(get(bank.esr), 0xb280_0500 | u64::from(causes));
    assert_eq!(get(bank.far), 0xabcd);
    assert_eq!(get(elr), PC);
    assert_ne!(get(spsr) & status::PACM, 0);
    assert_eq!(get(regmap::REG_PACM), 0);
    assert_eq!(get(regmap::REG_FPSR), QC);

    let vector = TrapEntry {
        flags: SyndromeFlags::VectorUnknown(0x81),
        ..fields
    };
    let (_, request) = vector.resolve(regime, El0, PC, trapped).unwrap();
    assert_eq!(request.esr, Some(0xb200_0581));
}

fn run(case: &Case, saved_sm: bool, live_sm: bool, fa64: bool, trap: bool) {
    let features = (1 << 0) | (1 << 1) | (1 << 26); // SVE, SME, FP16.
    let permissions = (1 << 2) | (u8::from(fa64) << 3);
    let mut bindings = Bindings::configured(128, 128, features, permissions, None).unwrap();
    bindings.scalable.streaming = saved_sm;
    let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    set(&mut env, regmap::REG_STREAMING, u128::from(live_sm));
    set(&mut env, regmap::REG_FPCR, u128::from(case.fpcr));
    set(&mut env, regmap::REG_FPSR, u128::from(QC));
    set(&mut env, regmap::gpr(1, 32), 1);
    set(&mut env, regmap::gpr(1, 64), 1);
    for (index, value) in [
        (0, OLD_DEST),
        (1, case.operands[0].into()),
        (2, case.operands[1].into()),
    ] {
        // The reference executor stores each architectural view explicitly.
        for bits in [16, 32, 64, 128] {
            set(
                &mut env,
                vector(index, bits),
                value & (u128::MAX >> (128 - bits)),
            );
        }
        let mut scalable = [0; 32];
        scalable[..2].copy_from_slice(&[value as u64, (value >> 64) as u64]);
        env.set_register(
            regmap::scalable_vector(index),
            BitVector::from_limbs(2048, &scalable).unwrap(),
        )
        .unwrap();
    }

    let limits = ResourceLimits::STANDARD;
    let fp = ARM64_MANIFEST
        .extensions
        .iter()
        .position(|ext| ext.name == "fp")
        .unwrap();
    let enabled = EnabledFeatures::try_from_iter([DecodeFeature(fp as u16)], &limits).unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, enabled, NoDecodeState, &limits).unwrap();
    let insn = Farm64Decoder
        .decode(&case.word.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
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
        &insn,
        entry,
    );
    let result = emitter.finish_vm(lifted);
    let dest = env.register(vector(0, 128)).unwrap();
    let fpsr = env.register(regmap::REG_FPSR).unwrap().low_u64();
    assert_eq!(
        env.register(regmap::REG_FPCR).unwrap().low_u64(),
        u64::from(case.fpcr)
    );
    if trap {
        assert!(
            matches!(&result.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == "aarch64.floating_point"),
            "{:#010x}, FPCR={:#010x}, saved SM={saved_sm}, live SM={live_sm}, FA64={fa64}: {:?}; effects: {:?}",
            case.word,
            case.fpcr,
            result.completion,
            result.outcome.events,
        );
        assert_eq!(dest.limbs(), &[OLD_DEST as u64, (OLD_DEST >> 64) as u64]);
        assert_eq!(fpsr, QC);
        let causes = ((case.fpcr & TRAP_ENABLE_MASK) >> 8) as u8;
        check_trap_entry(env, &result, causes, fa64);
    } else {
        assert!(
            matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
            "{:#010x}, FPCR={:#010x}, saved SM={saved_sm}, live SM={live_sm}, FA64={fa64}: {:?}; effects: {:?}",
            case.word,
            case.fpcr,
            result.completion,
            result.outcome.events,
        );
        assert_eq!(dest.limbs(), &[u64::from(case.result), 0]);
        assert_eq!(fpsr, QC | case.status, "{:#x}", case.word);
        assert!(trapped_fp_exceptions(&result).is_none());
    }
}

fn main() {
    const ONE: u32 = 0x3f80_0000;
    let cases = [
        Case {
            word: FDIV,
            operands: [0, 0],
            fpcr: 1 << 8,
            result: 0x7fc0_0000,
            status: 1,
        },
        Case {
            word: FDIV,
            operands: [ONE, 0],
            fpcr: 1 << 9,
            result: 0x7f80_0000,
            status: 2,
        },
        Case {
            word: FMUL,
            operands: [0x7f7f_ffff, 0x4000_0000],
            fpcr: 1 << 10,
            result: 0x7f80_0000,
            status: 20,
        },
        Case {
            word: FMUL,
            operands: [0x0080_0000, 0x3eaa_aaab],
            fpcr: 1 << 11,
            result: 0x002a_aaab,
            status: 24,
        },
        Case {
            word: FDIV,
            operands: [ONE, 0x4040_0000],
            fpcr: 1 << 12,
            result: 0x3eaa_aaab,
            status: 16,
        },
        Case {
            word: FMUL,
            operands: [1, ONE],
            fpcr: FZ | 1 << 15,
            result: 0,
            status: 128,
        },
        Case {
            word: FMUL,
            operands: [0x0080_0000, 0x3f00_0000],
            fpcr: 1 << 11,
            result: 0x0040_0000,
            status: 0,
        },
        Case {
            word: UCVTF_H_FIXED,
            operands: [0, 0],
            fpcr: 1 << 11,
            result: 1,
            status: 0,
        },
    ];
    assert_eq!(
        cases.iter().fold(0, |mask, case| mask | case.fpcr) & TRAP_ENABLE_MASK,
        TRAP_ENABLE_MASK
    );
    for case in &cases {
        run(case, false, true, false, false);
        run(case, true, false, false, true);
        run(case, false, true, true, true);
    }
    println!("Streaming FP matched all six trap gates and both exact-underflow paths");
    println!("FP trap cause and EL1/EL2 entry matched 16 decoded cases");
}
