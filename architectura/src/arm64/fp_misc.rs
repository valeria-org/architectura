//! Fixed-width FP extension form selection.

/// FEAT_FPRCVT uses V registers on both sides of the conversion.
#[cfg(feature = "arm64")]
pub fn register_conversion_program(
    insn: &farm64::Instruction,
    vector_overlap: bool,
) -> Option<&'static architectura_core::SemProgram> {
    use crate::arm64::programs::{fp_convert, neon_vector_state};
    use farm64::Code;

    let program = match insn.code() {
        Code::FcvtasFprcvt => &fp_convert::FCVTAS_FPRCVT,
        Code::FcvtauFprcvt => &fp_convert::FCVTAU_FPRCVT,
        Code::FcvtnsFprcvt => &fp_convert::FCVTNS_FPRCVT,
        Code::FcvtnuFprcvt => &fp_convert::FCVTNU_FPRCVT,
        Code::FcvtmsFprcvt => &fp_convert::FCVTMS_FPRCVT,
        Code::FcvtmuFprcvt => &fp_convert::FCVTMU_FPRCVT,
        Code::FcvtpsFprcvt => &fp_convert::FCVTPS_FPRCVT,
        Code::FcvtpuFprcvt => &fp_convert::FCVTPU_FPRCVT,
        Code::FcvtzsFprcvt => &fp_convert::FCVTZS_FPRCVT,
        Code::FcvtzuFprcvt => &fp_convert::FCVTZU_FPRCVT,
        Code::ScvtfFprcvt => &fp_convert::SCVTF_FPRCVT,
        Code::UcvtfFprcvt => &fp_convert::UCVTF_FPRCVT,
        _ => return None,
    };
    if !vector_overlap {
        return Some(program);
    }
    let view = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
    Some(
        neon_vector_state::vector_overlap(program, &view, insn.mnemonic().name())
            .unwrap_or(program),
    )
}

/// FAMAX/FAMIN select the generated `semantics/arm64/fp_absolute_minmax.asem`
/// route for the destination arrangement.
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static architectura_core::SemProgram> {
    let farm64::Operand::Reg { arr: Some(arr), .. } = insn.op(0) else {
        return None;
    };
    let route = match (insn.code(), arr.element_bits(), arr.element_count()) {
        (farm64::Code::FamaxVec, 16, 4) => "FAMAX.4h",
        (farm64::Code::FamaxVec, 16, 8) => "FAMAX.8h",
        (farm64::Code::FamaxVec, 32, 2) => "FAMAX.2s",
        (farm64::Code::FamaxVec, 32, 4) => "FAMAX.4s",
        (farm64::Code::FamaxVec, 64, 2) => "FAMAX.2d",
        (farm64::Code::FaminVec, 16, 4) => "FAMIN.4h",
        (farm64::Code::FaminVec, 16, 8) => "FAMIN.8h",
        (farm64::Code::FaminVec, 32, 2) => "FAMIN.2s",
        (farm64::Code::FaminVec, 32, 4) => "FAMIN.4s",
        (farm64::Code::FaminVec, 64, 2) => "FAMIN.2d",
        _ => return None,
    };
    let p = crate::arm64::programs::fp_absolute_minmax::program_for(route)?;
    let v = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
    Some(
        crate::arm64::programs::neon_vector_state::vector_overlap(p, &v, insn.mnemonic().name())
            .unwrap_or(p),
    )
}

#[cfg(all(test, feature = "arm64-guest"))]
mod tests {
    use super::*;
    use crate::arm64::{
        decode, guest::Bindings, profile_of, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
    };
    use crate::reference::{
        execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
        ReferenceEmitterConfig, ReferenceProgramInput,
    };
    use architectura_core::{BinaryMode, InsnView, NoState, OperandView, RegisterDesc};

    #[test]
    fn fprcvt_scalar_forms_obey_the_effective_merging_policy() {
        let destination = RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128);
        let old_destination = 0xace0_1357_2468_bdf9_9876_5432_10ff_eedd;
        // FP -> integer uses 2.5 to distinguish ties-even, ties-away and
        // directed rounding; integer -> FP converts 3 exactly.
        for (opcode, toward_integer, expected_integer) in [
            (0x0a, true, 2),  // FCVTNS
            (0x0b, true, 2),  // FCVTNU
            (0x12, true, 3),  // FCVTPS
            (0x13, true, 3),  // FCVTPU
            (0x14, true, 2),  // FCVTMS
            (0x15, true, 2),  // FCVTMU
            (0x16, true, 2),  // FCVTZS
            (0x17, true, 2),  // FCVTZU
            (0x1a, true, 3),  // FCVTAS
            (0x1b, true, 3),  // FCVTAU
            (0x1c, false, 0), // SCVTF
            (0x1d, false, 0), // UCVTF
        ] {
            for (integer_bits, float_bits, ftype, fractional, exact) in [
                (32, 16, 3, 0x4100u64, 0x4200u64),
                (32, 64, 1, 0x4004_0000_0000_0000, 0x4008_0000_0000_0000),
                (64, 16, 3, 0x4100, 0x4200),
                (64, 32, 0, 0x4020_0000, 0x4040_0000),
            ] {
                let sf = u32::from(integer_bits == 64);
                let word = (sf << 31) | 0x1e20_0020 | (ftype << 22) | (opcode << 16);
                let bytes = word.to_le_bytes();
                let native =
                    farm64::Decoder::new(&bytes, 0x1000, farm64::DecoderOptions::NONE).decode();
                let insn = decode::FarmInsn::try_from(native).unwrap();
                let entry =
                    &ARM64_SEMANTICS[usize::from(decode::sem_index(&native).unwrap().get())];
                let (dst_bits, src_bits, input, output) = if toward_integer {
                    (integer_bits, float_bits, fractional, expected_integer)
                } else {
                    (float_bits, integer_bits, 3, exact)
                };
                assert!(matches!(insn.operand(0), OperandView::Register(r) if r.bits == dst_bits));
                assert!(matches!(insn.operand(1), OperandView::Register(r) if r.bits == src_bits));
                let source = RegisterDesc::physical(regmap::VEC_BASE + 1, regmap::ARCH, src_bits);
                for vector_overlap in [false, true] {
                    let program = if vector_overlap {
                        crate::arm64::scalable::program_for(&native).unwrap()
                    } else {
                        register_conversion_program(&native, false).unwrap()
                    };
                    for (nep, afp, streaming, fa64, merge) in [
                        (false, true, false, false, false),
                        (true, false, false, false, false),
                        (true, true, false, false, true),
                        (true, true, true, false, false),
                        (true, true, true, true, true),
                    ] {
                        let features = (1 << 0) | (1 << 1) | (1 << 26) | (u64::from(afp) << 22);
                        let permissions = (1 << 1) | (1 << 2) | (1 << 6) | (u8::from(fa64) << 3);
                        let bindings =
                            Bindings::configured(256, 256, features, permissions, None).unwrap();
                        let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
                        for (register, value) in [
                            (regmap::REG_FPCR, u128::from(nep) << 2),
                            (regmap::REG_FPSR, 1 << 27),
                            (regmap::REG_STREAMING, u128::from(streaming)),
                            (destination, old_destination),
                            (source, input.into()),
                        ] {
                            env.set_register(
                                register,
                                BitVector::from_u128(value, register.bits).unwrap(),
                            )
                            .unwrap();
                        }
                        let mut wide = [u64::MAX; 32];
                        wide[0] = old_destination as u64;
                        wide[1] = (old_destination >> 64) as u64;
                        let scalable = regmap::scalable_vector(0);
                        if vector_overlap {
                            env.set_register(scalable, BitVector::from_limbs(2048, &wide).unwrap())
                                .unwrap();
                        }
                        let execution = execute_sem_program(
                            &mut env,
                            ReferenceEmitterConfig::default(),
                            ReferenceProgramInput {
                                program,
                                arch: &ARM64_MANIFEST,
                                mode: A64,
                                profile: profile_of(A64).unwrap(),
                                insn_va: 0x1000,
                                next_va: 0x1004,
                                image: None,
                                binary_mode: BinaryMode::Image,
                                arch_state: &mut NoState,
                                insn: &insn,
                                entry,
                            },
                        );
                        assert!(
                            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                            "word {word:#010x}: {:?}",
                            execution.completion
                        );
                        let mask = !((1u128 << dst_bits) - 1);
                        let expected =
                            u128::from(output) | if merge { old_destination & mask } else { 0 };
                        assert_eq!(
                        env.register(destination),
                        Some(&BitVector::from_u128(expected, 128).unwrap()),
                        "word {word:#010x}, AFP {afp}, NEP {nep}, streaming {streaming}, FA64 {fa64}"
                    );
                        if vector_overlap {
                            wide[0] = expected as u64;
                            wide[1] = (expected >> 64) as u64;
                            // The active bits above V are clear. The concrete
                            // environment selects the keep-outside-extent choice.
                            wide[2..4].fill(0);
                            assert_eq!(env.register(scalable).unwrap().limbs(), &wide);
                        }
                        let fpsr = (1 << 27) | (u64::from(toward_integer) << 4);
                        assert_eq!(
                            env.register(regmap::REG_FPSR).unwrap().low_u64(),
                            fpsr,
                            "word {word:#010x}"
                        );
                    }
                }
            }
        }
    }
}
