//! Lifting tests for the VIA PadLock / Zhaoxin GMI, Cyrix / Geode / MediaGX,
//! Centaur, and obsolete 80286/80386 encodings, and for the iced pseudo-codes
//! that are not instructions.

use super::*;
use crate::record::{ActionRecorder, SemanticAction};
use crate::x86::decode::{
    sem_index, sem_index_for_code, unmodelled_encoding_reason, IcedX86DecoderWithOptions,
};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState,
    NoState, OpaqueExpansion, ResourceLimits, SemProgram,
};
use iced_x86::{Code, DecoderOptions};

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

/// Decode under an iced personality, resolve, and lift under `expansion`.
fn lift_vendor(
    options: u32,
    bytes: &[u8],
    cpu_mode: architectura_core::CpuMode,
    expansion: OpaqueExpansion,
) -> (String, ActionRecorder) {
    let (name, recorder, _) = lift_vendor_with_repeat(options, bytes, cpu_mode, expansion);
    (name, recorder)
}

fn lift_vendor_with_repeat(
    options: u32,
    bytes: &[u8],
    cpu_mode: architectura_core::CpuMode,
    expansion: OpaqueExpansion,
) -> (String, ActionRecorder, Option<&'static SemProgram>) {
    let insn = IcedX86DecoderWithOptions(options)
        .decode(bytes, 0x1000, &decode_context(cpu_mode))
        .unwrap_or_else(|error| panic!("{bytes:02x?} decodes: {error:?}"))
        .instruction;
    assert_eq!(
        insn.instruction().len(),
        bytes.len(),
        "{bytes:02x?} decodes whole"
    );
    let index = sem_index(insn.instruction())
        .unwrap_or_else(|| panic!("{:?} resolves", insn.instruction().code()));
    let entry = lookup(X86_SEMANTICS, index).expect("row");
    let mut rec = ActionRecorder::new();
    rec.set_opaque_expansion(expansion);
    let mut state = NoState;
    let repeat_body = {
        let mut ctx = LiftCtx {
            emitter: &mut rec,
            arch: &X86_MANIFEST,
            mode: cpu_mode,
            profile: profile_of(cpu_mode).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        let control = crate::x86::lift(&mut ctx, &insn, entry).unwrap_or_else(|error| {
            panic!(
                "{} ({bytes:02x?}) lifts under {expansion:?}: {error}",
                entry.mnemonic
            )
        });
        control.repeat().map(|repeat| repeat.body().body)
    };
    (entry.mnemonic.to_string(), rec, repeat_body)
}

fn writes_cid(rec: &ActionRecorder, cid: u32) -> bool {
    rec.actions
        .iter()
        .any(|action| matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid))
}

fn intrinsic_named(rec: &ActionRecorder, needle: &str) -> bool {
    rec.actions.iter().any(|action| match action {
        SemanticAction::Intrinsic { descriptor, .. } => descriptor.identity.name.contains(needle),
        SemanticAction::IntrinsicMulti { descriptor, .. } => {
            descriptor.identity.name.contains(needle)
        }
        _ => false,
    })
}

fn store_bits(rec: &ActionRecorder) -> Vec<u16> {
    rec.actions
        .iter()
        .filter_map(|action| match action {
            SemanticAction::Store { request, .. } | SemanticAction::StoreCond { request, .. } => {
                Some(request.data_width_bits)
            }
            _ => None,
        })
        .collect()
}

const VENDOR_CODES: &[Code] = &[
    Code::Xstore_16,
    Code::Xstore_32,
    Code::Xstore_64,
    Code::Xstore_alt_16,
    Code::Xstore_alt_32,
    Code::Xstore_alt_64,
    Code::Xcryptecb_16,
    Code::Xcryptecb_32,
    Code::Xcryptecb_64,
    Code::Xcryptcbc_16,
    Code::Xcryptcbc_32,
    Code::Xcryptcbc_64,
    Code::Xcryptctr_16,
    Code::Xcryptctr_32,
    Code::Xcryptctr_64,
    Code::Xcryptcfb_16,
    Code::Xcryptcfb_32,
    Code::Xcryptcfb_64,
    Code::Xcryptofb_16,
    Code::Xcryptofb_32,
    Code::Xcryptofb_64,
    Code::Xsha1_16,
    Code::Xsha1_32,
    Code::Xsha1_64,
    Code::Xsha256_16,
    Code::Xsha256_32,
    Code::Xsha256_64,
    Code::Xsha512_16,
    Code::Xsha512_32,
    Code::Xsha512_64,
    Code::Xsha512_alt_16,
    Code::Xsha512_alt_32,
    Code::Xsha512_alt_64,
    Code::Montmul_16,
    Code::Montmul_32,
    Code::Montmul_64,
    Code::Via_undoc_F30FA6F0_16,
    Code::Via_undoc_F30FA6F0_32,
    Code::Via_undoc_F30FA6F0_64,
    Code::Via_undoc_F30FA6F8_16,
    Code::Via_undoc_F30FA6F8_32,
    Code::Via_undoc_F30FA6F8_64,
    Code::Ccs_hash_16,
    Code::Ccs_hash_32,
    Code::Ccs_hash_64,
    Code::Ccs_encrypt_16,
    Code::Ccs_encrypt_32,
    Code::Ccs_encrypt_64,
    Code::Rdshr_rm32,
    Code::Wrshr_rm32,
    Code::Smint,
    Code::Smint_0F7E,
    Code::Dmint,
    Code::Rdm,
    Code::Svdc_m80_Sreg,
    Code::Rsdc_Sreg_m80,
    Code::Svldt_m80,
    Code::Rsldt_m80,
    Code::Svts_m80,
    Code::Rsts_m80,
    Code::Bb0_reset,
    Code::Bb1_reset,
    Code::Cpu_read,
    Code::Cpu_write,
    Code::Cyrix_D9D7,
    Code::Cyrix_D9E2,
    Code::Cyrix_D9E7,
    Code::Cyrix_DED8,
    Code::Cyrix_DEDA,
    Code::Cyrix_DEDC,
    Code::Cyrix_DEDD,
    Code::Cyrix_DEDE,
    Code::Altinst,
    Code::Loadall286,
    Code::Loadall386,
    Code::Storeall,
    Code::Umov_rm8_r8,
    Code::Umov_rm16_r16,
    Code::Umov_rm32_r32,
    Code::Umov_r8_rm8,
    Code::Umov_r16_rm16,
    Code::Umov_r32_rm32,
    Code::Ibts_rm16_r16,
    Code::Ibts_rm32_r32,
    Code::Xbts_r16_rm16,
    Code::Xbts_r32_rm32,
];

#[test]
fn every_vendor_encoding_has_an_admitted_program_in_both_crypto_arrangements() {
    for &code in VENDOR_CODES {
        assert_eq!(
            unmodelled_encoding_reason(code),
            None,
            "{code:?} is not refused"
        );
        let index = sem_index_for_code(code).unwrap_or_else(|| panic!("{code:?} has a row"));
        let entry = lookup(X86_SEMANTICS, index).expect("row");
        for expansion in [OpaqueExpansion::NONE, OpaqueExpansion::CRYPTO] {
            assert!(
                programs::program_for_with_expansion(entry.mnemonic, expansion).is_some(),
                "{code:?} -> {} has a program under {expansion:?}",
                entry.mnemonic
            );
        }
        let fidelity = coverage::audited_fidelity(entry);
        assert!(
            coverage::admitted_for_lift(fidelity),
            "{code:?} -> {} is admitted for lift, got {fidelity:?}",
            entry.mnemonic
        );
    }
}

#[test]
fn iced_pseudo_codes_are_not_instructions() {
    for code in [
        Code::INVALID,
        Code::DeclareByte,
        Code::DeclareWord,
        Code::DeclareDword,
        Code::DeclareQword,
        Code::Zero_bytes,
    ] {
        assert_eq!(
            unmodelled_encoding_reason(code),
            Some("not_an_instruction"),
            "{code:?}"
        );
    }
}

#[test]
fn umov_is_the_mov_row() {
    for code in [
        Code::Umov_rm8_r8,
        Code::Umov_rm16_r16,
        Code::Umov_rm32_r32,
        Code::Umov_r8_rm8,
        Code::Umov_r16_rm16,
        Code::Umov_r32_rm32,
    ] {
        let entry = lookup(X86_SEMANTICS, sem_index_for_code(code).unwrap()).unwrap();
        assert_eq!(entry.mnemonic, "MOV", "{code:?}");
    }
    // UMOV [eax], ecx: one 32-bit store of ECX, exactly as MOV.
    let (name, rec) = lift_vendor(
        DecoderOptions::UMOV,
        &[0x0f, 0x11, 0x08],
        PROT32,
        OpaqueExpansion::NONE,
    );
    assert_eq!(name, "MOV");
    assert_eq!(store_bits(&rec), vec![32]);
}

#[test]
fn xstore_stores_rng_bytes_and_advances_edi() {
    // XSTORE (0F A7 C0) in 32-bit protected mode.
    let (name, rec) = lift_vendor(
        DecoderOptions::NONE,
        &[0x0f, 0xa7, 0xc0],
        PROT32,
        OpaqueExpansion::NONE,
    );
    assert_eq!(name, "XSTORE");
    // VIA: a 4-byte store at EDI and a second at EDI+4 for the 8-byte rate;
    // Zhaoxin: up to 16 single-byte stores. All predicated.
    let stores = store_bits(&rec);
    assert_eq!(
        stores.iter().filter(|&&bits| bits == 32).count(),
        2,
        "{stores:?}"
    );
    assert_eq!(
        stores.iter().filter(|&&bits| bits == 8).count(),
        16,
        "{stores:?}"
    );
    assert!(rec
        .actions
        .iter()
        .all(|action| !matches!(action, SemanticAction::Store { .. })));
    assert!(writes_cid(&rec, regmap::RDI));
    assert!(writes_cid(&rec, regmap::RAX));
    assert!(writes_cid(&rec, regmap::RDX));
    assert!(rec
        .actions
        .iter()
        .any(|action| matches!(action, SemanticAction::Choice { .. })));

    // REP XSTORE and REP XRNG2 lift as REP loops in every mode.
    for mode in [REAL16, PROT32, LONG64] {
        let (name, _) = lift_vendor(
            DecoderOptions::NONE,
            &[0xf3, 0x0f, 0xa7, 0xc0],
            mode,
            OpaqueExpansion::NONE,
        );
        assert_eq!(name, "XSTORE");
        let (name, rec) = lift_vendor(
            DecoderOptions::NONE,
            &[0xf3, 0x0f, 0xa7, 0xf8],
            mode,
            OpaqueExpansion::NONE,
        );
        assert_eq!(name, "XSTORE_ALT");
        assert!(writes_cid(&rec, regmap::RDX), "REP XRNG2 clears EDX[31:2]");
    }
}

#[test]
fn padlock_and_gmi_crypto_are_opaque_by_default_and_expand_under_crypto() {
    let cases: &[(&[u8], &str, &str)] = &[
        (&[0xf3, 0x0f, 0xa7, 0xc8], "XCRYPTECB", "x86.padlock"),
        (&[0xf3, 0x0f, 0xa7, 0xd0], "XCRYPTCBC", "x86.padlock"),
        (&[0xf3, 0x0f, 0xa7, 0xd8], "XCRYPTCTR", "x86.padlock"),
        (&[0xf3, 0x0f, 0xa7, 0xe0], "XCRYPTCFB", "x86.padlock"),
        (&[0xf3, 0x0f, 0xa7, 0xe8], "XCRYPTOFB", "x86.padlock"),
        (&[0xf3, 0x0f, 0xa6, 0xc8], "XSHA1", "x86.padlock"),
        (&[0xf3, 0x0f, 0xa6, 0xd0], "XSHA256", "x86.padlock"),
        (&[0xf3, 0x0f, 0xa6, 0xe0], "XSHA512", "x86.padlock"),
        (&[0xf3, 0x0f, 0xa6, 0xd8], "XSHA512_ALT", "x86.padlock"),
        (&[0xf3, 0x0f, 0xa6, 0xe8], "CCS_HASH", "x86.zhaoxin"),
        (&[0xf3, 0x0f, 0xa7, 0xf0], "CCS_ENCRYPT", "x86.zhaoxin"),
    ];
    for mode in [REAL16, PROT32, LONG64] {
        for &(bytes, mnemonic, namespace) in cases {
            let (name, compact, compact_body) =
                lift_vendor_with_repeat(DecoderOptions::NONE, bytes, mode, OpaqueExpansion::NONE);
            assert_eq!(name, mnemonic);
            let (name, expanded, expanded_body) =
                lift_vendor_with_repeat(DecoderOptions::NONE, bytes, mode, OpaqueExpansion::CRYPTO);
            assert_eq!(name, mnemonic);
            if matches!(mnemonic, "CCS_HASH" | "CCS_ENCRYPT") {
                // The guarded compact body is emitted only when the root invokes it.
                use architectura_core::{MicroOpRef, OpaqueIntrinsicTemplateRef};
                let expected = if mnemonic == "CCS_HASH" {
                    "x86.zhaoxin.ccs_hash.sm3"
                } else {
                    "x86.zhaoxin.ccs_encrypt.sm4"
                };
                let compact_body = compact_body.expect("compact CCS retains a repeat body");
                assert!(compact_body.ops.iter().any(|op| matches!(
                    op,
                    MicroOpRef::OpaqueIntrinsic {
                        descriptor: OpaqueIntrinsicTemplateRef::Borrowed(spec), ..
                    } if spec.identity.name == expected
                )));
                let expanded_body = expanded_body.expect("expanded CCS retains a repeat body");
                assert!(
                    !architectura_core::program_coverage_features(expanded_body).opaque_boundary
                );
            } else {
                assert!(
                    intrinsic_named(&compact, namespace),
                    "{mnemonic} default route is a structured opaque boundary"
                );
            }
            assert_ne!(
                format!("{:?}", compact.actions),
                format!("{:?}", expanded.actions),
                "{mnemonic} expands under OpaqueExpansion::crypto"
            );
        }
    }
    // MONTMUL and the Zhaoxin MONTMUL2/XMODEXP (iced `UNDOC`).
    for (bytes, mnemonic) in [
        (&[0xf3, 0x0f, 0xa6, 0xc0][..], "MONTMUL"),
        (&[0xf3, 0x0f, 0xa6, 0xf0][..], "MONTMUL2"),
        (&[0xf3, 0x0f, 0xa6, 0xf8][..], "XMODEXP"),
    ] {
        for expansion in [OpaqueExpansion::NONE, OpaqueExpansion::CRYPTO] {
            let (name, rec) = lift_vendor(DecoderOptions::NONE, bytes, PROT32, expansion);
            assert_eq!(name, mnemonic);
            assert!(intrinsic_named(&rec, "x86."), "{mnemonic}");
        }
    }
}

#[test]
fn cyrix_smm_header_pointer_moves_exactly() {
    // RDSHR eax / WRSHR eax.
    let (name, rec) = lift_vendor(
        DecoderOptions::CYRIX,
        &[0x0f, 0x36, 0xc0],
        PROT32,
        OpaqueExpansion::NONE,
    );
    assert_eq!(name, "RDSHR");
    assert!(writes_cid(&rec, regmap::RAX));
    let (name, rec) = lift_vendor(
        DecoderOptions::CYRIX,
        &[0x0f, 0x37, 0xc0],
        PROT32,
        OpaqueExpansion::NONE,
    );
    assert_eq!(name, "WRSHR");
    assert!(writes_cid(&rec, regmap::CYRIX_SMHR));
    assert!(!intrinsic_named(&rec, "x86."), "WRSHR is exact");
}

#[test]
fn cyrix_descriptor_cache_save_restore_is_exact() {
    // SVDC [eax], ds: one 80-bit store of descriptor image + selector.
    let (name, rec) = lift_vendor(
        DecoderOptions::CYRIX,
        &[0x0f, 0x78, 0x18],
        PROT32,
        OpaqueExpansion::NONE,
    );
    assert_eq!(name, "SVDC");
    assert_eq!(store_bits(&rec), vec![80]);
    assert!(!intrinsic_named(&rec, "x86."));
    // RSDC ds, [eax]: restores DS and the hidden DS cache.
    let (name, rec) = lift_vendor(
        DecoderOptions::CYRIX,
        &[0x0f, 0x79, 0x18],
        PROT32,
        OpaqueExpansion::NONE,
    );
    assert_eq!(name, "RSDC");
    // The program selects the restored cache by the decoded segment register,
    // so each cache write is a guarded `WriteRegCond` (the DS guard is the one
    // that holds); the destination selector is written unconditionally.
    let writes_guarded = |cid: u32| {
        rec.actions.iter().any(|action| {
            matches!(action, SemanticAction::WriteRegCond { reg, .. } if reg.id.cid == cid)
        })
    };
    assert!(writes_guarded(regmap::SEG_CACHE_BASE + 3));
    assert!(writes_guarded(regmap::SEG_LIMIT_BASE + 3));
    assert!(writes_guarded(regmap::SEG_ATTR_BASE + 3));
    // SVLDT/RSLDT, SVTS/RSTS.
    for (bytes, mnemonic, written) in [
        (&[0x0f, 0x7b, 0x00][..], "RSLDT", regmap::LDTR_BASE),
        (&[0x0f, 0x7d, 0x00][..], "RSTS", regmap::TR_BASE),
    ] {
        let (name, rec) = lift_vendor(DecoderOptions::CYRIX, bytes, PROT32, OpaqueExpansion::NONE);
        assert_eq!(name, mnemonic);
        assert!(writes_cid(&rec, written), "{mnemonic}");
    }
    for (bytes, mnemonic) in [
        (&[0x0f, 0x7a, 0x00][..], "SVLDT"),
        (&[0x0f, 0x7c, 0x00][..], "SVTS"),
    ] {
        let (name, rec) = lift_vendor(DecoderOptions::CYRIX, bytes, PROT32, OpaqueExpansion::NONE);
        assert_eq!(name, mnemonic);
        assert_eq!(store_bits(&rec), vec![80], "{mnemonic}");
    }
}

#[test]
fn smm_dmm_and_altinst_are_mode_dynamic_boundaries() {
    for (options, bytes, mnemonic) in [
        (DecoderOptions::CYRIX, &[0x0f, 0x38][..], "SMINT"),
        (DecoderOptions::CYRIX_SMINT_0F7E, &[0x0f, 0x7e][..], "SMINT"),
        (DecoderOptions::CYRIX_DMI, &[0x0f, 0x39][..], "DMINT"),
        (DecoderOptions::CYRIX_DMI, &[0x0f, 0x3a][..], "RDM"),
        (DecoderOptions::ALTINST, &[0x0f, 0x3f][..], "ALTINST"),
    ] {
        let (name, rec) = lift_vendor(options, bytes, PROT32, OpaqueExpansion::NONE);
        assert_eq!(name, mnemonic);
        assert!(intrinsic_named(&rec, "x86."), "{mnemonic}");
    }
}

#[test]
fn mediagx_and_reserved_fpu_opcodes_lift_as_declared_boundaries() {
    for (bytes, mnemonic) in [
        (&[0x0f, 0x3a][..], "BB0_RESET"),
        (&[0x0f, 0x3b][..], "BB1_RESET"),
        (&[0x0f, 0x3c][..], "CPU_WRITE"),
        (&[0x0f, 0x3d][..], "CPU_READ"),
        (&[0xd9, 0xd7][..], "CYRIX_UNDOC_FPU"),
        (&[0xde, 0xdd][..], "CYRIX_UNDOC_FPU"),
    ] {
        let (name, rec) = lift_vendor(DecoderOptions::CYRIX, bytes, PROT32, OpaqueExpansion::NONE);
        assert_eq!(name, mnemonic);
        assert!(intrinsic_named(&rec, "x86.cyrix"), "{mnemonic}");
    }
    let (_, rec) = lift_vendor(
        DecoderOptions::CYRIX,
        &[0x0f, 0x3d],
        PROT32,
        OpaqueExpansion::NONE,
    );
    assert!(writes_cid(&rec, regmap::RAX), "CPU_READ writes EAX");
}

#[test]
fn loadall_loads_the_whole_modelled_state() {
    // 80386 LOADALL from ES:EDI.
    let (name, rec) = lift_vendor(
        DecoderOptions::LOADALL386,
        &[0x0f, 0x07],
        PROT32,
        OpaqueExpansion::NONE,
    );
    assert_eq!(name, "LOADALL386");
    for cid in [
        regmap::RAX,
        regmap::RSP,
        regmap::RDI,
        regmap::CR_BASE,
        regmap::DR_BASE + 7,
        regmap::SEG_BASE + 1,
        regmap::SEG_CACHE_BASE + 1,
        regmap::GDTR_BASE,
        regmap::IDTR_LIMIT,
        regmap::LDTR_ATTR,
        regmap::TR_LIMIT,
        regmap::RFLAGS_CONTROL,
    ] {
        assert!(writes_cid(&rec, cid), "LOADALL386 writes cid {cid:#x}");
    }
    assert!(!intrinsic_named(&rec, "x86."), "LOADALL386 is exact");
    // 80286 LOADALL from physical 800h, in real mode.
    let (name, rec) = lift_vendor(
        DecoderOptions::LOADALL286,
        &[0x0f, 0x05],
        REAL16,
        OpaqueExpansion::NONE,
    );
    assert_eq!(name, "LOADALL286");
    assert!(writes_cid(&rec, regmap::SEG_ATTR_BASE));
    assert!(writes_cid(&rec, regmap::CR_BASE));
    // 80286 STOREALL (ICE).
    let (name, rec) = lift_vendor(
        DecoderOptions::LOADALL286,
        &[0x0f, 0x04],
        REAL16,
        OpaqueExpansion::NONE,
    );
    assert_eq!(name, "STOREALL");
    assert!(intrinsic_named(&rec, "storeall"));
}

#[test]
fn ibts_xbts_preserve_flags_and_declare_every_input() {
    for (bytes, mnemonic) in [
        (&[0x0f, 0xa6, 0xc8][..], "XBTS"),
        (&[0x0f, 0xa6, 0x08][..], "XBTS"),
        (&[0x0f, 0xa7, 0xc8][..], "IBTS"),
        (&[0x0f, 0xa7, 0x08][..], "IBTS"),
    ] {
        let (name, rec) = lift_vendor(DecoderOptions::XBTS, bytes, PROT32, OpaqueExpansion::NONE);
        assert_eq!(name, mnemonic);
        assert!(intrinsic_named(&rec, "x86.i386a"), "{mnemonic}");
        for flag in [regmap::CF, regmap::ZF, regmap::OF, regmap::SF] {
            assert!(
                !rec.actions.iter().any(|action| matches!(
                    action,
                    SemanticAction::WriteReg { reg, .. }
                        if reg.id.role == architectura_core::RegisterRole::Flag && reg.id.cid == flag
                )),
                "{mnemonic} leaves flags unchanged"
            );
        }
    }
}
