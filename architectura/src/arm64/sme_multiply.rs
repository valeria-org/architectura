//! SME2 multi-vector multiply-add/subtract into ZA array vectors. The
//! semantics are authored in `semantics/arm64/sme_multiply.asem`; this module
//! only selects the generated route for a decoded instruction.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::{Code, Operand, SliceIndicator};
    let route = match insn.code() {
        Code::SmeBfmlaHHOV2Gg => "BFMLA.hh.vg2.multi",
        Code::SmeBfmlaHHOV2Gi => "BFMLA.hh.vg2.index",
        Code::SmeBfmlaHHOV2Gs => "BFMLA.hh.vg2.single",
        Code::SmeBfmlaHHOV4Gg => "BFMLA.hh.vg4.multi",
        Code::SmeBfmlaHHOV4Gi => "BFMLA.hh.vg4.index",
        Code::SmeBfmlaHHOV4Gs => "BFMLA.hh.vg4.single",
        Code::SmeBfmlalSHTSi => "BFMLAL.sh.vg1.index",
        Code::SmeBfmlalSHTSs => "BFMLAL.sh.vg1.single",
        Code::SmeBfmlalSHTV2Gg => "BFMLAL.sh.vg2.multi",
        Code::SmeBfmlalSHTV2Gi => "BFMLAL.sh.vg2.index",
        Code::SmeBfmlalSHTV2Gs => "BFMLAL.sh.vg2.single",
        Code::SmeBfmlalSHTV4Gg => "BFMLAL.sh.vg4.multi",
        Code::SmeBfmlalSHTV4Gi => "BFMLAL.sh.vg4.index",
        Code::SmeBfmlalSHTV4Gs => "BFMLAL.sh.vg4.single",
        Code::SmeBfmlsHHOV2Gg => "BFMLS.hh.vg2.multi",
        Code::SmeBfmlsHHOV2Gi => "BFMLS.hh.vg2.index",
        Code::SmeBfmlsHHOV2Gs => "BFMLS.hh.vg2.single",
        Code::SmeBfmlsHHOV4Gg => "BFMLS.hh.vg4.multi",
        Code::SmeBfmlsHHOV4Gi => "BFMLS.hh.vg4.index",
        Code::SmeBfmlsHHOV4Gs => "BFMLS.hh.vg4.single",
        Code::SmeBfmlslSHTSi => "BFMLSL.sh.vg1.index",
        Code::SmeBfmlslSHTSs => "BFMLSL.sh.vg1.single",
        Code::SmeBfmlslSHTV2Gg => "BFMLSL.sh.vg2.multi",
        Code::SmeBfmlslSHTV2Gi => "BFMLSL.sh.vg2.index",
        Code::SmeBfmlslSHTV2Gs => "BFMLSL.sh.vg2.single",
        Code::SmeBfmlslSHTV4Gg => "BFMLSL.sh.vg4.multi",
        Code::SmeBfmlslSHTV4Gi => "BFMLSL.sh.vg4.index",
        Code::SmeBfmlslSHTV4Gs => "BFMLSL.sh.vg4.single",
        Code::SmeFmlaDDOV2Gg => "FMLA.dd.vg2.multi",
        Code::SmeFmlaDDOV2Gi => "FMLA.dd.vg2.index",
        Code::SmeFmlaDDOV2Gs => "FMLA.dd.vg2.single",
        Code::SmeFmlaDDOV4Gg => "FMLA.dd.vg4.multi",
        Code::SmeFmlaDDOV4Gi => "FMLA.dd.vg4.index",
        Code::SmeFmlaDDOV4Gs => "FMLA.dd.vg4.single",
        Code::SmeFmlaHHOV2Gg => "FMLA.hh.vg2.multi",
        Code::SmeFmlaHHOV2Gi => "FMLA.hh.vg2.index",
        Code::SmeFmlaHHOV2Gs => "FMLA.hh.vg2.single",
        Code::SmeFmlaHHOV4Gg => "FMLA.hh.vg4.multi",
        Code::SmeFmlaHHOV4Gi => "FMLA.hh.vg4.index",
        Code::SmeFmlaHHOV4Gs => "FMLA.hh.vg4.single",
        Code::SmeFmlaSSOV2Gg => "FMLA.ss.vg2.multi",
        Code::SmeFmlaSSOV2Gi => "FMLA.ss.vg2.index",
        Code::SmeFmlaSSOV2Gs => "FMLA.ss.vg2.single",
        Code::SmeFmlaSSOV4Gg => "FMLA.ss.vg4.multi",
        Code::SmeFmlaSSOV4Gi => "FMLA.ss.vg4.index",
        Code::SmeFmlaSSOV4Gs => "FMLA.ss.vg4.single",
        Code::SmeFmlalHBTSi => "FMLAL.hb.vg1.index",
        Code::SmeFmlalHBTSs => "FMLAL.hb.vg1.single",
        Code::SmeFmlalHBTV2Gg => "FMLAL.hb.vg2.multi",
        Code::SmeFmlalHBTV2Gi => "FMLAL.hb.vg2.index",
        Code::SmeFmlalHBTV2Gs => "FMLAL.hb.vg2.single",
        Code::SmeFmlalHBTV4Gg => "FMLAL.hb.vg4.multi",
        Code::SmeFmlalHBTV4Gi => "FMLAL.hb.vg4.index",
        Code::SmeFmlalHBTV4Gs => "FMLAL.hb.vg4.single",
        Code::SmeFmlalSHTSi => "FMLAL.sh.vg1.index",
        Code::SmeFmlalSHTSs => "FMLAL.sh.vg1.single",
        Code::SmeFmlalSHTV2Gg => "FMLAL.sh.vg2.multi",
        Code::SmeFmlalSHTV2Gi => "FMLAL.sh.vg2.index",
        Code::SmeFmlalSHTV2Gs => "FMLAL.sh.vg2.single",
        Code::SmeFmlalSHTV4Gg => "FMLAL.sh.vg4.multi",
        Code::SmeFmlalSHTV4Gi => "FMLAL.sh.vg4.index",
        Code::SmeFmlalSHTV4Gs => "FMLAL.sh.vg4.single",
        Code::SmeFmlallSBQSi => "FMLALL.sb.vg1.index",
        Code::SmeFmlallSBQSs => "FMLALL.sb.vg1.single",
        Code::SmeFmlallSBQV2Gg => "FMLALL.sb.vg2.multi",
        Code::SmeFmlallSBQV2Gi => "FMLALL.sb.vg2.index",
        Code::SmeFmlallSBQV2Gs => "FMLALL.sb.vg2.single",
        Code::SmeFmlallSBQV4Gg => "FMLALL.sb.vg4.multi",
        Code::SmeFmlallSBQV4Gi => "FMLALL.sb.vg4.index",
        Code::SmeFmlallSBQV4Gs => "FMLALL.sb.vg4.single",
        Code::SmeFmlsDDOV2Gg => "FMLS.dd.vg2.multi",
        Code::SmeFmlsDDOV2Gi => "FMLS.dd.vg2.index",
        Code::SmeFmlsDDOV2Gs => "FMLS.dd.vg2.single",
        Code::SmeFmlsDDOV4Gg => "FMLS.dd.vg4.multi",
        Code::SmeFmlsDDOV4Gi => "FMLS.dd.vg4.index",
        Code::SmeFmlsDDOV4Gs => "FMLS.dd.vg4.single",
        Code::SmeFmlsHHOV2Gg => "FMLS.hh.vg2.multi",
        Code::SmeFmlsHHOV2Gi => "FMLS.hh.vg2.index",
        Code::SmeFmlsHHOV2Gs => "FMLS.hh.vg2.single",
        Code::SmeFmlsHHOV4Gg => "FMLS.hh.vg4.multi",
        Code::SmeFmlsHHOV4Gi => "FMLS.hh.vg4.index",
        Code::SmeFmlsHHOV4Gs => "FMLS.hh.vg4.single",
        Code::SmeFmlsSSOV2Gg => "FMLS.ss.vg2.multi",
        Code::SmeFmlsSSOV2Gi => "FMLS.ss.vg2.index",
        Code::SmeFmlsSSOV2Gs => "FMLS.ss.vg2.single",
        Code::SmeFmlsSSOV4Gg => "FMLS.ss.vg4.multi",
        Code::SmeFmlsSSOV4Gi => "FMLS.ss.vg4.index",
        Code::SmeFmlsSSOV4Gs => "FMLS.ss.vg4.single",
        Code::SmeFmlslSHTSi => "FMLSL.sh.vg1.index",
        Code::SmeFmlslSHTSs => "FMLSL.sh.vg1.single",
        Code::SmeFmlslSHTV2Gg => "FMLSL.sh.vg2.multi",
        Code::SmeFmlslSHTV2Gi => "FMLSL.sh.vg2.index",
        Code::SmeFmlslSHTV2Gs => "FMLSL.sh.vg2.single",
        Code::SmeFmlslSHTV4Gg => "FMLSL.sh.vg4.multi",
        Code::SmeFmlslSHTV4Gi => "FMLSL.sh.vg4.index",
        Code::SmeFmlslSHTV4Gs => "FMLSL.sh.vg4.single",
        Code::SmeSmlalSHTSi => "SMLAL.sh.vg1.index",
        Code::SmeSmlalSHTSs => "SMLAL.sh.vg1.single",
        Code::SmeSmlalSHTV2Gg => "SMLAL.sh.vg2.multi",
        Code::SmeSmlalSHTV2Gi => "SMLAL.sh.vg2.index",
        Code::SmeSmlalSHTV2Gs => "SMLAL.sh.vg2.single",
        Code::SmeSmlalSHTV4Gg => "SMLAL.sh.vg4.multi",
        Code::SmeSmlalSHTV4Gi => "SMLAL.sh.vg4.index",
        Code::SmeSmlalSHTV4Gs => "SMLAL.sh.vg4.single",
        Code::SmeSmlallDHQSi => "SMLALL.dh.vg1.index",
        Code::SmeSmlallDHQSs => "SMLALL.dh.vg1.single",
        Code::SmeSmlallDHQV2Gg => "SMLALL.dh.vg2.multi",
        Code::SmeSmlallDHQV2Gi => "SMLALL.dh.vg2.index",
        Code::SmeSmlallDHQV2Gs => "SMLALL.dh.vg2.single",
        Code::SmeSmlallDHQV4Gg => "SMLALL.dh.vg4.multi",
        Code::SmeSmlallDHQV4Gi => "SMLALL.dh.vg4.index",
        Code::SmeSmlallDHQV4Gs => "SMLALL.dh.vg4.single",
        Code::SmeSmlallSBQSi => "SMLALL.sb.vg1.index",
        Code::SmeSmlallSBQSs => "SMLALL.sb.vg1.single",
        Code::SmeSmlallSBQV2Gg => "SMLALL.sb.vg2.multi",
        Code::SmeSmlallSBQV2Gi => "SMLALL.sb.vg2.index",
        Code::SmeSmlallSBQV2Gs => "SMLALL.sb.vg2.single",
        Code::SmeSmlallSBQV4Gg => "SMLALL.sb.vg4.multi",
        Code::SmeSmlallSBQV4Gi => "SMLALL.sb.vg4.index",
        Code::SmeSmlallSBQV4Gs => "SMLALL.sb.vg4.single",
        Code::SmeSmlslSHTSi => "SMLSL.sh.vg1.index",
        Code::SmeSmlslSHTSs => "SMLSL.sh.vg1.single",
        Code::SmeSmlslSHTV2Gg => "SMLSL.sh.vg2.multi",
        Code::SmeSmlslSHTV2Gi => "SMLSL.sh.vg2.index",
        Code::SmeSmlslSHTV2Gs => "SMLSL.sh.vg2.single",
        Code::SmeSmlslSHTV4Gg => "SMLSL.sh.vg4.multi",
        Code::SmeSmlslSHTV4Gi => "SMLSL.sh.vg4.index",
        Code::SmeSmlslSHTV4Gs => "SMLSL.sh.vg4.single",
        Code::SmeSmlsllDHQSi => "SMLSLL.dh.vg1.index",
        Code::SmeSmlsllDHQSs => "SMLSLL.dh.vg1.single",
        Code::SmeSmlsllDHQV2Gg => "SMLSLL.dh.vg2.multi",
        Code::SmeSmlsllDHQV2Gi => "SMLSLL.dh.vg2.index",
        Code::SmeSmlsllDHQV2Gs => "SMLSLL.dh.vg2.single",
        Code::SmeSmlsllDHQV4Gg => "SMLSLL.dh.vg4.multi",
        Code::SmeSmlsllDHQV4Gi => "SMLSLL.dh.vg4.index",
        Code::SmeSmlsllDHQV4Gs => "SMLSLL.dh.vg4.single",
        Code::SmeSmlsllSBQSi => "SMLSLL.sb.vg1.index",
        Code::SmeSmlsllSBQSs => "SMLSLL.sb.vg1.single",
        Code::SmeSmlsllSBQV2Gg => "SMLSLL.sb.vg2.multi",
        Code::SmeSmlsllSBQV2Gi => "SMLSLL.sb.vg2.index",
        Code::SmeSmlsllSBQV2Gs => "SMLSLL.sb.vg2.single",
        Code::SmeSmlsllSBQV4Gg => "SMLSLL.sb.vg4.multi",
        Code::SmeSmlsllSBQV4Gi => "SMLSLL.sb.vg4.index",
        Code::SmeSmlsllSBQV4Gs => "SMLSLL.sb.vg4.single",
        Code::SmeSumlallSBQSi => "SUMLALL.sb.vg1.index",
        Code::SmeSumlallSBQV2Gi => "SUMLALL.sb.vg2.index",
        Code::SmeSumlallSBQV2Gs => "SUMLALL.sb.vg2.single",
        Code::SmeSumlallSBQV4Gi => "SUMLALL.sb.vg4.index",
        Code::SmeSumlallSBQV4Gs => "SUMLALL.sb.vg4.single",
        Code::SmeUmlalSHTSi => "UMLAL.sh.vg1.index",
        Code::SmeUmlalSHTSs => "UMLAL.sh.vg1.single",
        Code::SmeUmlalSHTV2Gg => "UMLAL.sh.vg2.multi",
        Code::SmeUmlalSHTV2Gi => "UMLAL.sh.vg2.index",
        Code::SmeUmlalSHTV2Gs => "UMLAL.sh.vg2.single",
        Code::SmeUmlalSHTV4Gg => "UMLAL.sh.vg4.multi",
        Code::SmeUmlalSHTV4Gi => "UMLAL.sh.vg4.index",
        Code::SmeUmlalSHTV4Gs => "UMLAL.sh.vg4.single",
        Code::SmeUmlallDHQSi => "UMLALL.dh.vg1.index",
        Code::SmeUmlallDHQSs => "UMLALL.dh.vg1.single",
        Code::SmeUmlallDHQV2Gg => "UMLALL.dh.vg2.multi",
        Code::SmeUmlallDHQV2Gi => "UMLALL.dh.vg2.index",
        Code::SmeUmlallDHQV2Gs => "UMLALL.dh.vg2.single",
        Code::SmeUmlallDHQV4Gg => "UMLALL.dh.vg4.multi",
        Code::SmeUmlallDHQV4Gi => "UMLALL.dh.vg4.index",
        Code::SmeUmlallDHQV4Gs => "UMLALL.dh.vg4.single",
        Code::SmeUmlallSBQSi => "UMLALL.sb.vg1.index",
        Code::SmeUmlallSBQSs => "UMLALL.sb.vg1.single",
        Code::SmeUmlallSBQV2Gg => "UMLALL.sb.vg2.multi",
        Code::SmeUmlallSBQV2Gi => "UMLALL.sb.vg2.index",
        Code::SmeUmlallSBQV2Gs => "UMLALL.sb.vg2.single",
        Code::SmeUmlallSBQV4Gg => "UMLALL.sb.vg4.multi",
        Code::SmeUmlallSBQV4Gi => "UMLALL.sb.vg4.index",
        Code::SmeUmlallSBQV4Gs => "UMLALL.sb.vg4.single",
        Code::SmeUmlslSHTSi => "UMLSL.sh.vg1.index",
        Code::SmeUmlslSHTSs => "UMLSL.sh.vg1.single",
        Code::SmeUmlslSHTV2Gg => "UMLSL.sh.vg2.multi",
        Code::SmeUmlslSHTV2Gi => "UMLSL.sh.vg2.index",
        Code::SmeUmlslSHTV2Gs => "UMLSL.sh.vg2.single",
        Code::SmeUmlslSHTV4Gg => "UMLSL.sh.vg4.multi",
        Code::SmeUmlslSHTV4Gi => "UMLSL.sh.vg4.index",
        Code::SmeUmlslSHTV4Gs => "UMLSL.sh.vg4.single",
        Code::SmeUmlsllDHQSi => "UMLSLL.dh.vg1.index",
        Code::SmeUmlsllDHQSs => "UMLSLL.dh.vg1.single",
        Code::SmeUmlsllDHQV2Gg => "UMLSLL.dh.vg2.multi",
        Code::SmeUmlsllDHQV2Gi => "UMLSLL.dh.vg2.index",
        Code::SmeUmlsllDHQV2Gs => "UMLSLL.dh.vg2.single",
        Code::SmeUmlsllDHQV4Gg => "UMLSLL.dh.vg4.multi",
        Code::SmeUmlsllDHQV4Gi => "UMLSLL.dh.vg4.index",
        Code::SmeUmlsllDHQV4Gs => "UMLSLL.dh.vg4.single",
        Code::SmeUmlsllSBQSi => "UMLSLL.sb.vg1.index",
        Code::SmeUmlsllSBQSs => "UMLSLL.sb.vg1.single",
        Code::SmeUmlsllSBQV2Gg => "UMLSLL.sb.vg2.multi",
        Code::SmeUmlsllSBQV2Gi => "UMLSLL.sb.vg2.index",
        Code::SmeUmlsllSBQV2Gs => "UMLSLL.sb.vg2.single",
        Code::SmeUmlsllSBQV4Gg => "UMLSLL.sb.vg4.multi",
        Code::SmeUmlsllSBQV4Gi => "UMLSLL.sb.vg4.index",
        Code::SmeUmlsllSBQV4Gs => "UMLSLL.sb.vg4.single",
        Code::SmeUsmlallSBQSi => "USMLALL.sb.vg1.index",
        Code::SmeUsmlallSBQSs => "USMLALL.sb.vg1.single",
        Code::SmeUsmlallSBQV2Gg => "USMLALL.sb.vg2.multi",
        Code::SmeUsmlallSBQV2Gi => "USMLALL.sb.vg2.index",
        Code::SmeUsmlallSBQV2Gs => "USMLALL.sb.vg2.single",
        Code::SmeUsmlallSBQV4Gg => "USMLALL.sb.vg4.multi",
        Code::SmeUsmlallSBQV4Gi => "USMLALL.sb.vg4.index",
        Code::SmeUsmlallSBQV4Gs => "USMLALL.sb.vg4.single",
        _ => return None,
    };
    matches!(
        insn.op(0),
        Operand::SmeZaSlice {
            arr: Some(_),
            slice: SliceIndicator::None,
            ..
        }
    )
    .then_some(route)
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    route(insn)?;
    match insn.op(0) {
        farm64::Operand::SmeZaSlice { arr: Some(arr), .. } => Some(arr.element_bits()),
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_multiply::program_for(route(insn)?)
}
/// Mnemonic-level prototypes: the single-vector, single-source form.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_multiply::program_for(match name {
        "FMLAL" => "FMLAL.sh.vg1.single",
        "FMLSL" => "FMLSL.sh.vg1.single",
        "FMLALL" => "FMLALL.sb.vg1.single",
        "BFMLAL" => "BFMLAL.sh.vg1.single",
        "BFMLSL" => "BFMLSL.sh.vg1.single",
        "SMLALL" => "SMLALL.sb.vg1.single",
        "SMLSLL" => "SMLSLL.sb.vg1.single",
        "UMLALL" => "UMLALL.sb.vg1.single",
        "UMLSLL" => "UMLSLL.sb.vg1.single",
        "SUMLALL" => "SUMLALL.sb.vg1.single",
        "USMLALL" => "USMLALL.sb.vg1.single",
        _ => return None,
    })
}

#[cfg(all(test, feature = "arm64-guest"))]
#[test]
fn smlall_broadcasts_one_indexed_byte_per_128_bit_segment() {
    use crate::arm64::{
        self, decode, guest::Bindings, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
    };
    use crate::reference::{
        BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter,
        ReferenceEmitterConfig,
    };
    use architectura_core::{BinaryMode, ControlTransferKind, LiftCtx, NoState};

    // SMLALL ZA.S[W8,12:15], Z2.B, Z3.B[15], with two active 128-bit segments.
    let bytes = 0xc103_9c43_u32.to_le_bytes();
    let raw = farm64::Decoder::new(&bytes, 0x1000, farm64::DecoderOptions::NONE).decode();
    let insn = decode::FarmInsn::try_from(raw).unwrap();
    let entry = &ARM64_SEMANTICS[usize::from(decode::sem_index(&raw).unwrap().get())];
    let features = (1 << 1) | (1 << 4); // SME and SME2.
    let bindings = Bindings::configured(128, 256, features, 1 << 1, None).unwrap();
    let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    for (reg, value) in [
        (regmap::REG_STREAMING, 1),
        (regmap::REG_ZA_ENABLED, 1),
        (regmap::gpr(8, 32), 61),
    ] {
        env.set_register(reg, BitVector::from_u64(value, reg.bits).unwrap())
            .unwrap();
    }

    // Every Z2 byte is -1. Only byte 15 in each segment of Z3 is nonzero.
    let src = regmap::scalable_vector(2);
    env.set_register(src, BitVector::ones(src.bits).unwrap())
        .unwrap();
    let indexed = regmap::scalable_vector(3);
    let lanes = [0, 0xff00_0000_0000_0000, 0, 0x8000_0000_0000_0000];
    env.set_register(
        indexed,
        BitVector::from_limbs(indexed.bits, &lanes).unwrap(),
    )
    .unwrap();
    let initial = BitVector::from_limbs(2048, &[u64::MAX; 4]).unwrap();
    // The reference emitter's indexed register access reads the entire ZA bank.
    for row in 0..256 {
        env.set_register(regmap::za_row(row), initial.clone())
            .unwrap();
    }

    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let run = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    let completion = emitter.finish_vm(run).completion.unwrap();
    assert!(
        matches!(completion, ReferenceCompletion::Control(flow) if flow.kind() == ControlTransferKind::Fallthrough)
    );

    // Rows 8..12 accumulate -1 + (-1)*(-1) or -1 + (-1)*(-128) in every S lane.
    let pair = (127_u64 << 32) | 127;
    let updated = BitVector::from_limbs(2048, &[0, 0, pair, pair]).unwrap();
    for row in 0..32 {
        let expected = if (8..12).contains(&row) {
            &updated
        } else {
            &initial
        };
        assert_eq!(
            env.register(regmap::za_row(row)),
            Some(expected),
            "ZA row {row}"
        );
    }
}
