//! Check decoded scalar FPCR.NEP merges, including source versus destination parents.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceExecution,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

const PC: u64 = 0x1000;
const DESTINATION: u128 = 0x0123_4567_89ab_cdef_1122_3344_3f80_0000;
const SOURCE: u128 = 0xfedc_ba98_7654_3210_5566_7788_3f80_0000;

struct Case {
    word: u32,
    bits: u16,
    source_low: u64,
    result: Option<u64>,
    parent: u128,
}

fn vector(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn set(env: &mut ConcreteEnvironment, register: RegisterDesc, value: u128) {
    env.set_register(
        register,
        BitVector::from_u128(value, register.bits).unwrap(),
    )
    .unwrap();
}

fn execute(case: &Case, afp: bool, nep: bool, streaming: bool, fa64: bool) -> ReferenceExecution {
    let features = (1 << 16) | (1 << 26) | (u64::from(afp) << 22) | (u64::from(streaming) << 1);
    let permissions = (1 << 2) | (u8::from(fa64) << 3);
    let bindings =
        arm64::guest::Bindings::configured(128, 128, features, permissions, None).unwrap();
    let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    let source = (SOURCE & !u128::from(u64::MAX)) | u128::from(case.source_low);
    for (index, value) in [(0, DESTINATION), (1, source), (2, 0x3f80_0000)] {
        set(&mut env, vector(index, 128), value);
        let mut scalable = [0; 32];
        scalable[0] = value as u64;
        scalable[1] = (value >> 64) as u64;
        env.set_register(
            regmap::scalable_vector(index),
            BitVector::from_limbs(2048, &scalable).unwrap(),
        )
        .unwrap();
        for bits in [16, 32, 64] {
            set(
                &mut env,
                vector(index, bits),
                value & ((1_u128 << bits) - 1),
            );
        }
    }
    set(&mut env, regmap::gpr(1, 32), 2);
    set(&mut env, regmap::gpr(0, 64), u128::from(u64::MAX));
    set(&mut env, regmap::REG_FPCR, u128::from(nep) << 2);
    set(&mut env, regmap::REG_FPSR, 0);
    set(&mut env, regmap::REG_STREAMING, u128::from(streaming));

    let limits = ResourceLimits::STANDARD;
    // Keep Apple PRSV out of this standard Arm profile.
    let enabled = EnabledFeatures::try_from_iter(
        ARM64_MANIFEST
            .extensions
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                DecodeFeature(*index as u16) != arm64::manifest::ARM64_FEATURE_APPLE_PRSV
            })
            .map(|(index, _)| DecodeFeature(index as u16)),
        &limits,
    )
    .unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, enabled, NoDecodeState, &limits).unwrap();
    let insn = Farm64Decoder
        .decode(&case.word.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    assert!(!insn.aarch64_apple_prsv_implemented());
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
    let execution = emitter.finish_vm(lifted);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:#010x}: {:?}",
        case.word,
        execution.completion,
    );
    execution
}

fn destination(execution: &ReferenceExecution, register: RegisterDesc) -> u128 {
    let write = execution
        .outcome
        .state_delta
        .registers
        .iter()
        .find(|update| update.register == register)
        .expect("destination write");
    u128::from(write.value.low_u64())
        | (u128::from(write.value.limbs().get(1).copied().unwrap_or(0)) << 64)
}

fn main() {
    let cases = [
        Case {
            word: 0x1e62_4020,
            bits: 32,
            source_low: 0x3ff0_0000_0000_0000,
            result: Some(0x3f80_0000),
            parent: DESTINATION,
        }, // FCVT S0, D1
        Case {
            word: 0x1e23_c020,
            bits: 16,
            source_low: 0x3f80_0000,
            result: Some(0x3c00),
            parent: DESTINATION,
        }, // FCVT H0, S1
        Case {
            word: 0x1e22_0020,
            bits: 32,
            source_low: 0,
            result: Some(0x4000_0000),
            parent: DESTINATION,
        }, // SCVTF S0, W1
        Case {
            word: 0x1e03_fc20,
            bits: 32,
            source_low: 0,
            result: Some(0x3f80_0000),
            parent: DESTINATION,
        }, // UCVTF S0, W1, #1
        Case {
            word: 0x5e21_d820,
            bits: 32,
            source_low: 2,
            result: Some(0x4000_0000),
            parent: DESTINATION,
        }, // SCVTF S0, S1
        Case {
            word: 0x7f3f_e420,
            bits: 32,
            source_low: 2,
            result: Some(0x3f80_0000),
            parent: DESTINATION,
        }, // UCVTF S0, S1, #1
        Case {
            word: 0x5e21_c820,
            bits: 32,
            source_low: 0x3fc0_0000,
            result: Some(2),
            parent: DESTINATION,
        }, // FCVTAS S0, S1
        Case {
            word: 0x5ea1_b820,
            bits: 32,
            source_low: 0x3fc0_0000,
            result: Some(1),
            parent: DESTINATION,
        }, // FCVTZS S0, S1
        Case {
            word: 0x7f3f_fc20,
            bits: 32,
            source_low: 0x3fc0_0000,
            result: Some(3),
            parent: DESTINATION,
        }, // FCVTZU S0, S1, #1
        Case {
            word: 0x7e61_6820,
            bits: 32,
            source_low: 0x3ff0_0000_0000_0000,
            result: Some(0x3f80_0000),
            parent: DESTINATION,
        }, // FCVTXN S0, D1
        Case {
            word: 0x1e22_8820,
            bits: 32,
            source_low: SOURCE as u64,
            result: Some(0xbf80_0000),
            parent: SOURCE,
        }, // FNMUL S0, S1, S2
        Case {
            word: 0x5ea1_f820,
            bits: 32,
            source_low: 0x3f80_0000,
            result: None,
            parent: DESTINATION,
        }, // FRECPX S0, S1
        Case {
            word: 0x5ea1_d820,
            bits: 32,
            source_low: 0x3f80_0000,
            result: None,
            parent: DESTINATION,
        }, // FRECPE S0, S1
        Case {
            word: 0x7ea1_d820,
            bits: 32,
            source_low: 0x3f80_0000,
            result: None,
            parent: DESTINATION,
        }, // FRSQRTE S0, S1
        Case {
            word: 0x5e22_fc20,
            bits: 32,
            source_low: SOURCE as u64,
            result: Some(0x3f80_0000),
            parent: SOURCE,
        }, // FRECPS S0, S1, S2
        Case {
            word: 0x5ea2_fc20,
            bits: 32,
            source_low: SOURCE as u64,
            result: Some(0x3f80_0000),
            parent: SOURCE,
        }, // FRSQRTS S0, S1, S2
        Case {
            word: 0x1e63_4020,
            bits: 16,
            source_low: 0x3f80_0000,
            result: Some(0x3f80),
            parent: DESTINATION,
        }, // BFCVT H0, S1
        Case {
            word: 0x5f82_1020,
            bits: 32,
            source_low: 0x3f80_0000,
            result: Some(0x4000_0000),
            parent: DESTINATION,
        }, // FMLA S0, S1, V2.S[0]
        Case {
            word: 0x5f82_5020,
            bits: 32,
            source_low: 0x3f80_0000,
            result: Some(0),
            parent: DESTINATION,
        }, // FMLS S0, S1, V2.S[0]
    ];
    for (index, case) in cases.iter().enumerate() {
        let mask = (1_u128 << case.bits) - 1;
        let baseline = destination(&execute(case, true, false, false, false), vector(0, 128));
        assert_eq!(baseline & !mask, 0, "{:#010x}", case.word);
        if let Some(result) = case.result {
            assert_eq!(baseline, u128::from(result), "{:#010x}", case.word);
        }
        for (afp, nep, streaming, fa64, expected_merge) in [
            (true, true, false, false, true),
            (false, true, false, false, false),
            (true, true, true, true, true),
        ] {
            let actual = destination(&execute(case, afp, nep, streaming, fa64), vector(0, 128));
            let upper = if expected_merge {
                case.parent & !mask
            } else {
                0
            };
            assert_eq!(actual, upper | baseline, "{:#010x}", case.word);
        }
        if index < 2 {
            // Scalar FCVT is admitted in streaming mode without FA64.
            let actual = destination(&execute(case, true, true, true, false), vector(0, 128));
            assert_eq!(actual, baseline, "{:#010x}", case.word);
        }
    }

    let gpr = Case {
        word: 0x1e38_0020,
        bits: 32,
        source_low: 0x3fc0_0000,
        result: Some(1),
        parent: 0,
    };
    let execution = execute(&gpr, true, true, false, false);
    assert_eq!(destination(&execution, regmap::gpr(0, 64)), 1);
    assert!(execution
        .outcome
        .state_delta
        .registers
        .iter()
        .all(|update| update.register.id != vector(0, 128).id));
    println!("Standard scalar NEP matched 19 decoded forms and the GPR boundary");
}
