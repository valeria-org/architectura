//! Check decoded Apple PRSV parent selection against distinct input lanes.
use architectura::arm64::{
    self,
    apple::prsv::REG_APPLE_PRSV_ENABLED,
    decode::{sem_index, Farm64Decoder},
    manifest::ARM64_FEATURE_APPLE_PRSV,
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceExecution,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

const PC: u64 = 0x1000;
const FMAX: u32 = 0x1e22_4820;
const FCSEL: u32 = 0x1e22_0c20;
const FCMEQ: u32 = 0x5e22_e420;
const MEASURED: [(u32, u32, u16); 8] = [
    (0x1e22_2820, 1, 32), // FADD S
    (0x1e62_2820, 1, 64), // FADD D
    (0x1e22_0820, 1, 32), // FMUL S
    (0x1e22_1820, 1, 32), // FDIV S
    (FMAX, 1, 32),
    (FCSEL, 1, 32),
    (0x1f02_0c20, 3, 32), // FMADD S
    (FCMEQ, 2, 32),
];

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

fn source(index: u32, bits: u16) -> u128 {
    let fill = u128::MAX / 15 * u128::from(index + 1);
    let low = match bits {
        16 => [0x3c00, 0x4000, 0x4200, 0x4400][index as usize],
        32 => u128::from(((index + 1) as f32).to_bits()),
        64 => u128::from(f64::from(index + 1).to_bits()),
        _ => unreachable!(),
    };
    (fill & !((1_u128 << bits) - 1)) | low
}

fn environment(bits: u16, nepmode: bool, mode: Option<bool>, zero: bool) -> ConcreteEnvironment {
    configured_environment(bits, nepmode, nepmode, false, mode, zero)
}

fn configured_environment(
    bits: u16,
    afp: bool,
    nep: bool,
    streaming: bool,
    mode: Option<bool>,
    zero: bool,
) -> ConcreteEnvironment {
    let features = arm64::guest::FEATURE_NAMES
        .iter()
        .enumerate()
        .filter(|(_, name)| {
            matches!(**name, "FP16" | "AdvSIMD")
                || afp && **name == "AFP"
                || streaming && **name == "SME"
        })
        .fold(0, |features, (index, _)| features | 1 << index);
    let permissions = (1 << 2) | (u8::from(streaming) << 1);
    let mut bindings =
        arm64::guest::Bindings::configured(128, 128, features, permissions, None).unwrap();
    bindings.scalable.streaming = streaming;
    let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    for index in 0..4 {
        let value = source(index, bits);
        set(&mut env, vector(index, 128), value);
        let mut scalable = [u64::MAX; 32];
        scalable[0] = value as u64;
        scalable[1] = (value >> 64) as u64;
        env.set_register(
            regmap::scalable_vector(index),
            BitVector::from_limbs(2048, &scalable).unwrap(),
        )
        .unwrap();
        set(
            &mut env,
            vector(index, bits),
            value & ((1_u128 << bits) - 1),
        );
    }
    set(&mut env, regmap::REG_FPCR, u128::from(nep) << 2);
    set(&mut env, regmap::REG_FPSR, 0);
    set(&mut env, regmap::REG_STREAMING, u128::from(streaming));
    set(&mut env, regmap::flag(regmap::Z), u128::from(zero));
    if let Some(enabled) = mode {
        set(&mut env, REG_APPLE_PRSV_ENABLED, u128::from(enabled));
    }
    env
}

fn run(env: &mut ConcreteEnvironment, word: u32, capable: bool) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let standard_fp =
        ARM64_MANIFEST
            .extensions
            .iter()
            .enumerate()
            .filter_map(|(index, extension)| {
                matches!(extension.name, "fp" | "neon").then_some(DecodeFeature(index as u16))
            });
    let enabled = EnabledFeatures::try_from_iter(
        standard_fp.chain(capable.then_some(ARM64_FEATURE_APPLE_PRSV)),
        &limits,
    )
    .unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, enabled, NoDecodeState, &limits).unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    assert_eq!(insn.aarch64_apple_prsv_implemented(), capable);
    if [FMAX, FCMEQ].contains(&word) {
        assert_eq!(arm64::native_fp::for_instruction(&insn).is_some(), !capable);
    }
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
    let execution = emitter.finish_vm(lifted);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:#010x}: {:?}",
        execution.completion
    );
    execution
}

fn destination(execution: &ReferenceExecution) -> (u16, u128) {
    let mut writes = execution
        .outcome
        .state_delta
        .registers
        .iter()
        .filter(|write| write.register.id == vector(0, 128).id && write.register.bits <= 128);
    let write = writes.next().expect("destination update");
    assert!(writes.next().is_none());
    let low = u128::from(write.value.low_u64());
    let high = u128::from(write.value.limbs().get(1).copied().unwrap_or(0)) << 64;
    (write.register.bits, low | high)
}

fn reads_prsv(execution: &ReferenceExecution) -> bool {
    execution.outcome.events.iter().any(|event| {
        matches!(event,
        ExecutionEvent::RegisterRead { register, .. } if *register == REG_APPLE_PRSV_ENABLED)
    })
}

// First, second and third encodings use S, D and H input operands.
const STANDARD: [(&str, [u32; 3], u32); 13] = [
    ("fadd_float", [0x1e22_2820, 0x1e62_2820, 0x1ee2_2820], 1),
    ("fsub_float", [0x1e22_3820, 0x1e62_3820, 0x1ee2_3820], 1),
    ("fmul_float", [0x1e22_0820, 0x1e62_0820, 0x1ee2_0820], 1),
    ("fdiv_float", [0x1e22_1820, 0x1e62_1820, 0x1ee2_1820], 1),
    ("fmadd_float", [0x1f02_0c20, 0x1f42_0c20, 0x1fc2_0c20], 3),
    ("fmsub_float", [0x1f02_8c20, 0x1f42_8c20, 0x1fc2_8c20], 3),
    ("fnmadd_float", [0x1f22_0c20, 0x1f62_0c20, 0x1fe2_0c20], 3),
    ("fnmsub_float", [0x1f22_8c20, 0x1f62_8c20, 0x1fe2_8c20], 3),
    ("fsqrt_float", [0x1e21_c020, 0x1e61_c020, 0x1ee1_c020], 0),
    ("fabd_advsimd", [0x7ea2_d420, 0x7ee2_d420, 0x7ec2_1420], 1),
    (
        "fmulx_advsimd_vec",
        [0x5e22_dc20, 0x5e62_dc20, 0x5e42_1c20],
        1,
    ),
    (
        "fmul_advsimd_elt",
        [0x5f82_9020, 0x5fc2_9020, 0x5f02_9020],
        1,
    ),
    (
        "fmulx_advsimd_elt",
        [0x7f82_9020, 0x7fc2_9020, 0x7f02_9020],
        1,
    ),
];

fn standard_nep() {
    let mut cases = 0;
    for (form, words, parent) in STANDARD {
        for (word, bits) in words.into_iter().zip([32, 64, 16]) {
            let mask = (1_u128 << bits) - 1;
            let base = run(&mut environment(bits, false, None, false), word, false);
            let low = destination(&base).1 & mask;
            for (afp, nep) in [(false, true), (true, false), (true, true)] {
                let mut env = configured_environment(bits, afp, nep, false, None, false);
                let execution = run(&mut env, word, false);
                let full = if afp && nep {
                    source(parent, bits) & !mask | low
                } else {
                    low
                };
                assert_eq!(
                    destination(&execution),
                    (128, full),
                    "{form} {bits} {afp} {nep}"
                );
                cases += 1;
            }
        }
    }
    let word = STANDARD[0].1[0];
    let base = run(&mut environment(32, false, None, false), word, false);
    let mut streaming = configured_environment(32, true, true, true, None, false);
    assert_eq!(
        destination(&run(&mut streaming, word, false)),
        destination(&base)
    );
    println!("Standard scalar NEP passed {} decoded cases", cases + 1);
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--standard-nep") {
        standard_nep();
        return;
    }
    for (word, parent, bits) in MEASURED {
        for zero in [false, true] {
            let mask = (1_u128 << bits) - 1;
            let base = run(&mut environment(bits, false, None, zero), word, false);
            assert!(!reads_prsv(&base));
            let baseline = destination(&base).1 & mask;
            for enabled in [false, true] {
                let result = run(
                    &mut environment(bits, false, Some(enabled), zero),
                    word,
                    true,
                );
                assert!(reads_prsv(&result));
                let upper = if enabled {
                    source(parent, bits) & !mask
                } else {
                    0
                };
                assert_eq!(
                    destination(&result),
                    (128, upper | baseline),
                    "{word:#010x}"
                );
                let scalable = result
                    .outcome
                    .state_delta
                    .registers
                    .iter()
                    .find(|write| write.register == regmap::scalable_vector(0))
                    .expect("overlapping Z destination update");
                let expected = upper | baseline;
                assert_eq!(
                    &scalable.value.limbs()[..2],
                    &[expected as u64, (expected >> 64) as u64]
                );
                assert!(scalable.value.limbs()[2..]
                    .iter()
                    .all(|limb| *limb == u64::MAX));
            }
        }
    }

    // Architectural NEP remains active on these existing merge paths while
    // Apple PRSV is disabled. Neither route writes the control cells.
    for (word, parent) in [(FMAX, 1), (FCMEQ, 2)] {
        let ordinary = run(&mut environment(32, true, None, false), word, false);
        let apple_off = run(&mut environment(32, true, Some(false), false), word, true);
        let apple_on = run(&mut environment(32, true, Some(true), false), word, true);
        for result in [&ordinary, &apple_off, &apple_on] {
            assert_eq!(destination(result).1 >> 32, source(parent, 32) >> 32);
            assert_eq!(result.outcome.state_delta, ordinary.outcome.state_delta);
        }
    }

    for (word, bits) in [(0x1e62_0820, 64), (0x5ea0_d820, 32), (0x4e22_d420, 32)] {
        // FMUL D, FCMEQ S against zero, and FADD V.4S are outside the measured set.
        let base = run(&mut environment(bits, false, None, false), word, false);
        let apple = run(&mut environment(bits, false, Some(true), false), word, true);
        assert!(!reads_prsv(&apple), "{word:#010x}");
        assert_eq!(apple.outcome.state_delta, base.outcome.state_delta);
    }
    println!("Verified decoded PRSV parent selection, capability isolation, and standard NEP");
}
