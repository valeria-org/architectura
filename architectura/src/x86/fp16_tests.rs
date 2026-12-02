//! AVX512-FP16 (binary16) lift routes: every decoder encoding resolves to a
//! program, real encodings lift in 64- and 32-bit mode, and the lifted action
//! streams have the consumer-visible shape the SDM pseudocode requires (lane
//! counts, broadcast loads, vector-length routing, rounding sources, MXCSR
//! status folding, the complex-multiply `#UD`, opaque numeric boundaries).

use crate::record::{ActionRecorder, SemanticAction};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState,
    NoState, ResourceLimits,
};
use iced_x86::{Code, CpuidFeature};

use crate::x86::decode::{
    sem_index, sem_index_for_code, unmodelled_encoding_reason, IcedX86Decoder,
};
use crate::x86::{profile_of, programs, regmap, LONG64, PROT32, X86_MANIFEST, X86_SEMANTICS};

fn decode_context(cpu_mode: architectura_core::CpuMode) -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        cpu_mode,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                architectura_core::DecodeFeature(u16::try_from(id).expect("test manifest is small"))
            }),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn lift(bytes: &[u8], cpu_mode: architectura_core::CpuMode) -> (String, ActionRecorder) {
    let insn = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context(cpu_mode))
        .unwrap_or_else(|error| panic!("{bytes:02x?} decodes: {error:?}"))
        .instruction;
    let index = sem_index(insn.instruction()).unwrap_or_else(|| panic!("{bytes:02x?} has a row"));
    let entry = lookup(X86_SEMANTICS, index).expect("valid index");
    let mut recorder = ActionRecorder::new();
    let mut state = NoState;
    {
        let mut ctx = LiftCtx {
            emitter: &mut recorder,
            arch: &X86_MANIFEST,
            mode: cpu_mode,
            profile: profile_of(cpu_mode).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        crate::x86::lift(&mut ctx, &insn, entry)
            .unwrap_or_else(|error| panic!("{bytes:02x?} ({}) lifts: {error:?}", entry.mnemonic));
    }
    (entry.mnemonic.to_string(), recorder)
}

fn named(recorder: &ActionRecorder, name: &str) -> usize {
    recorder
        .actions
        .iter()
        .filter(|action| action.intrinsic_name() == Some(name))
        .count()
}

fn writes_mxcsr(recorder: &ActionRecorder) -> bool {
    recorder.actions.iter().any(|action| {
        matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::MXCSR)
    })
}

fn load_widths(recorder: &ActionRecorder) -> Vec<u16> {
    recorder
        .actions
        .iter()
        .filter_map(|action| match action {
            SemanticAction::Load { request, .. } | SemanticAction::LoadCond { request, .. } => {
                Some(request.data_width_bits)
            }
            _ => None,
        })
        .collect()
}

fn ud_traps(recorder: &ActionRecorder) -> usize {
    recorder
        .actions
        .iter()
        .filter(|action| match action {
            SemanticAction::TrapIf { kind, .. } | SemanticAction::Fault { kind } => {
                kind.name == "#UD"
            }
            _ => false,
        })
        .count()
}

/// Real encodings (GNU as 2.46), valid in both 64- and 32-bit mode, and the row
/// each one must resolve to.
const CORPUS: &[(&[u8], &str)] = &[
    (&[0x62, 0xf5, 0x6c, 0xc9, 0x58, 0xcb], "VADDPH"),
    (&[0x62, 0xf5, 0x6c, 0x18, 0x58, 0xcb], "VADDPH"),
    (&[0x62, 0xf5, 0x6c, 0x38, 0x58, 0x08], "VADDPH"),
    (&[0x62, 0xf5, 0x6e, 0x09, 0x58, 0x08], "VADDSH"),
    (&[0x62, 0xf5, 0x6c, 0x18, 0x5d, 0xcb], "VMINPH"),
    (&[0x62, 0xf5, 0x6c, 0x48, 0x5d, 0xcb], "VMINPH"),
    (&[0x62, 0xf6, 0x6d, 0x59, 0xb8, 0x08], "VFMADD231PH"),
    (&[0x62, 0xf6, 0x6d, 0x08, 0x9b, 0xcb], "VFMSUB132SH"),
    (&[0x62, 0xf6, 0x6d, 0x08, 0xac, 0xcb], "VFNMADD213PH"),
    (&[0x62, 0xf6, 0x6d, 0x28, 0xb6, 0xcb], "VFMADDSUB231PH"),
    (&[0x62, 0xf6, 0x6e, 0x48, 0xd6, 0xcb], "VFMULCPH"),
    (&[0x62, 0xf6, 0x6f, 0x89, 0x57, 0x08], "VFCMADDCSH"),
    (&[0x62, 0xf5, 0xfd, 0x58, 0x5a, 0x08], "VCVTPD2PH_512"),
    (&[0x62, 0xf5, 0xfd, 0x18, 0x5a, 0x08], "VCVTPD2PH_128"),
    (&[0x62, 0xf5, 0x7d, 0x49, 0x1d, 0xca], "VCVTPS2PHX_512"),
    (
        &[0x62, 0xf3, 0x7c, 0x58, 0x66, 0x08, 0x22],
        "VFPCLASSPH_512",
    ),
    (
        &[0x62, 0xf3, 0x7c, 0x08, 0x66, 0xca, 0x22],
        "VFPCLASSPH_128",
    ),
    (&[0x62, 0xf5, 0x7d, 0x48, 0x7b, 0xca], "VCVTPH2QQ"),
    (&[0x62, 0xf5, 0x7c, 0x48, 0x7c, 0xca], "VCVTTPH2UW"),
    (&[0x62, 0xf5, 0x7e, 0x48, 0x7d, 0xca], "VCVTW2PH"),
    (&[0x62, 0xf5, 0xee, 0x08, 0x2a, 0xc8], "VCVTSI2SH"),
    (&[0x62, 0xf5, 0x7e, 0x08, 0x2d, 0xc2], "VCVTSH2SI"),
    (&[0x62, 0xf6, 0x6c, 0x08, 0x13, 0xcb], "VCVTSH2SS"),
    (&[0x62, 0xf5, 0x7d, 0x08, 0x6e, 0xc8], "VMOVW"),
    (&[0x62, 0xf5, 0x7d, 0x08, 0x7e, 0xc8], "VMOVW"),
    (&[0x62, 0xf5, 0x7e, 0x89, 0x10, 0x08], "VMOVSH"),
    (&[0x62, 0xf6, 0x7d, 0x48, 0x4c, 0xca], "VRCPPH"),
    (&[0x62, 0xf6, 0x6d, 0x08, 0x43, 0xcb], "VGETEXPSH"),
    (&[0x62, 0xf3, 0x6c, 0x48, 0xc2, 0xcb, 0x01], "VCMPPH"),
    (&[0x62, 0xf5, 0x7c, 0x08, 0x2f, 0xca], "VCOMISH"),
    (&[0x62, 0xf5, 0x7f, 0x18, 0x7a, 0x08], "VCVTUDQ2PH_128"),
];

#[test]
fn every_fp16_encoding_resolves_to_a_program() {
    let mut checked = 0;
    for code in Code::values() {
        if !code.cpuid_features().contains(&CpuidFeature::AVX512_FP16) {
            continue;
        }
        assert_eq!(
            unmodelled_encoding_reason(code),
            None,
            "{code:?} is refused"
        );
        let index = sem_index_for_code(code).unwrap_or_else(|| panic!("{code:?} has no row"));
        let entry = lookup(X86_SEMANTICS, index).expect("valid index");
        assert!(
            programs::program_for(entry.mnemonic).is_some(),
            "{code:?} -> {} has no program",
            entry.mnemonic
        );
        // The numeric specials keep the same opaque boundary as their PS/PD
        // forms; everything else is exact.
        let opaque = [
            "VGETEXP",
            "VGETMANT",
            "VREDUCE",
            "VRNDSCALE",
            "VSCALEF",
            "VFPCLASS",
            "VRCP",
            "VRSQRT",
        ]
        .iter()
        .any(|prefix| entry.mnemonic.starts_with(prefix));
        let expected = if opaque {
            architectura_core::SemanticCoverage::OpaqueDataflow
        } else {
            architectura_core::SemanticCoverage::Exact
        };
        assert_eq!(
            crate::x86::coverage::audited_fidelity(entry).coverage,
            expected,
            "{code:?} -> {}",
            entry.mnemonic
        );
        checked += 1;
    }
    assert!(
        checked >= 238,
        "only {checked} AVX512-FP16 encodings in the catalog"
    );
}

#[test]
fn fp16_corpus_lifts_in_long_and_protected_mode() {
    for mode in [LONG64, PROT32] {
        for &(bytes, row) in CORPUS {
            let (name, _) = lift(bytes, mode);
            assert_eq!(name, row, "{bytes:02x?}");
        }
    }
}

#[test]
fn fp16_packed_arithmetic_has_one_op_per_half_lane() {
    // vaddph zmm1{k1}{z}, zmm2, zmm3: 32 binary16 lanes, MXCSR.RC, status folded.
    let (_, rec) = lift(CORPUS[0].0, LONG64);
    assert_eq!(named(&rec, "fp.add"), 32);
    assert!(writes_mxcsr(&rec));
    // {rn-sae}: per-lane static nearest-even, no exception, no MXCSR write.
    let (_, rec) = lift(CORPUS[1].0, LONG64);
    assert_eq!(named(&rec, "fp.add"), 0);
    assert_eq!(named(&rec, "fp.add.rne"), 32);
    assert!(!writes_mxcsr(&rec));
    // vaddph ymm1, ymm2, m16bcst: one 16-bit element load, 16 lanes.
    let (_, rec) = lift(CORPUS[2].0, LONG64);
    assert_eq!(load_widths(&rec), vec![16]);
    assert_eq!(named(&rec, "fp.add"), 16);
    // vaddsh xmm1{k1}, xmm2, m16: one guarded 16-bit load, one op.
    let (_, rec) = lift(CORPUS[3].0, LONG64);
    assert_eq!(load_widths(&rec), vec![16]);
    assert_eq!(named(&rec, "fp.add"), 1);
}

#[test]
fn fp16_min_max_honours_sae() {
    let (_, sae) = lift(CORPUS[4].0, LONG64);
    assert!(!writes_mxcsr(&sae), "{{sae}} leaves the sticky flags alone");
    let (_, plain) = lift(CORPUS[5].0, LONG64);
    assert!(writes_mxcsr(&plain));
}

#[test]
fn fp16_fma_fuses_every_lane_and_broadcasts_one_half() {
    let (_, rec) = lift(CORPUS[6].0, LONG64);
    assert_eq!(named(&rec, "fp.fma"), 32);
    assert_eq!(load_widths(&rec), vec![16]);
    let (_, rec) = lift(CORPUS[7].0, LONG64);
    assert_eq!(named(&rec, "fp.fma"), 1);
    let (_, rec) = lift(CORPUS[9].0, LONG64);
    assert_eq!(named(&rec, "fp.fma"), 16);
}

#[test]
fn fp16_complex_multiply_rounds_at_every_fma_boundary() {
    // 16 complex pairs: a rounded product per half, then one FMA per half.
    let (_, rec) = lift(CORPUS[10].0, LONG64);
    assert_eq!(named(&rec, "fp.mul"), 32);
    assert_eq!(named(&rec, "fp.fma"), 32);
    assert_eq!(ud_traps(&rec), 1, "the dest/src overlap #UD is guarded");
    // iced already refuses `dest == src1` / `dest == src2` as invalid encodings,
    // so the decoder gives the #UD instruction; the program keeps the guard
    // for decoders that admit them.
    for overlapping in [
        &[0x62, 0xf6, 0x76, 0x48, 0xd6, 0xcb][..],
        &[0x62, 0xf6, 0x6e, 0x48, 0xd6, 0xc9][..],
    ] {
        assert!(IcedX86Decoder
            .decode(overlapping, 0x1000, &decode_context(LONG64))
            .expect("a complete invalid encoding decodes to #UD")
            .instruction
            .is_undefined_opcode());
    }
    // Scalar complex FMA from m32: one guarded 32-bit pair load, four FMAs.
    let (_, rec) = lift(CORPUS[11].0, LONG64);
    assert_eq!(load_widths(&rec), vec![32]);
    assert_eq!(named(&rec, "fp.fma"), 4);
    assert_eq!(named(&rec, "fp.mul"), 0);
}

#[test]
fn fp16_narrowing_routes_by_vector_length() {
    let (_, vl512) = lift(CORPUS[12].0, LONG64);
    assert_eq!(named(&vl512, "fp.convert"), 8);
    assert_eq!(load_widths(&vl512), vec![64]);
    let (_, vl128) = lift(CORPUS[13].0, LONG64);
    assert_eq!(named(&vl128, "fp.convert"), 2);
    let (_, unsigned) = lift(CORPUS[30].0, LONG64);
    assert_eq!(load_widths(&unsigned), vec![32]);
}

#[test]
fn fp16_special_operations_keep_their_opaque_boundaries() {
    let (_, rec) = lift(CORPUS[15].0, LONG64);
    assert!(rec
        .actions
        .iter()
        .any(|action| action.intrinsic_name() == Some("x86.vfpclassph")));
    let (_, rec) = lift(CORPUS[26].0, LONG64);
    assert_eq!(named(&rec, "x86.vrcpph"), 1);
    assert!(!rec.actions.iter().any(|action| matches!(
        action,
        SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::MXCSR
    )));
}

#[test]
fn vmovw_zero_extends_into_the_destination() {
    let (_, to_xmm) = lift(CORPUS[23].0, LONG64);
    assert!(to_xmm.actions.iter().any(|action| matches!(
        action,
        SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::VEC_BASE + 1
    )));
    let (_, to_gpr) = lift(CORPUS[24].0, LONG64);
    assert!(to_gpr.actions.iter().any(|action| matches!(
        action,
        SemanticAction::WriteReg { reg, .. } if reg.id.cid == regmap::RAX && reg.bits >= 32
    )));
}

#[test]
fn fp16_corpus_operand_width_is_the_destination() {
    // Sanity: the narrowing route writes a 128-bit destination for VL512 PD.
    let insn = IcedX86Decoder
        .decode(CORPUS[12].0, 0x1000, &decode_context(LONG64))
        .unwrap()
        .instruction;
    assert_eq!(insn.operand_width(), 128);
}
