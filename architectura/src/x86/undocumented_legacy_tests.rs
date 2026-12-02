//! Lifting tests for the opt-in decoder personalities of
//! `semantics/x86/undocumented_legacy.asem`: Intel SCC `CL1INVMB`, the
//! undocumented Intel `RDUDBG`/`WRUDBG`, and 8086 `POP CS`.

use crate::record::{ActionRecorder, SemanticAction};
use crate::x86::decode::{
    sem_index, unmodelled_encoding_reason, IcedX86Decoder, IcedX86DecoderWithOptions,
};
use crate::x86::segmentation_tests::{final_value, loads, real, target};
use crate::x86::test_probe::{Probe, V};
use crate::x86::{profile_of, regmap, LONG64, PROT32, REAL16, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, CpuMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx,
    LiftError, NoDecodeState, NoState, ResourceLimits, SemanticControl,
};
use iced_x86::Code;

fn decode_context(cpu_mode: CpuMode) -> DecodeContext<NoDecodeState> {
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

fn decode(
    decoder: IcedX86DecoderWithOptions,
    bytes: &[u8],
    cpu_mode: CpuMode,
) -> crate::x86::decode::IcedInsn {
    decoder
        .decode(bytes, 0x1000, &decode_context(cpu_mode))
        .unwrap_or_else(|error| panic!("{bytes:02x?} decodes: {error:?}"))
        .instruction
}

/// Decode under `decoder`, resolve, and lift into an [`ActionRecorder`].
fn record(
    decoder: IcedX86DecoderWithOptions,
    bytes: &[u8],
    cpu_mode: CpuMode,
) -> (String, ActionRecorder) {
    let insn = decode(decoder, bytes, cpu_mode);
    assert_eq!(
        insn.instruction().len(),
        bytes.len(),
        "{bytes:02x?} decodes whole"
    );
    let index = sem_index(insn.instruction())
        .unwrap_or_else(|| panic!("{:?} resolves", insn.instruction().code()));
    let entry = lookup(X86_SEMANTICS, index).expect("row");
    let mut rec = ActionRecorder::new();
    let mut state = NoState;
    {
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
        crate::x86::lift(&mut ctx, &insn, entry)
            .unwrap_or_else(|error| panic!("{} ({bytes:02x?}) lifts: {error}", entry.mnemonic));
    }
    (entry.mnemonic.to_string(), rec)
}

/// Decode under `decoder` and lift into a folding [`Probe`].
fn probe_lift(
    probe: &mut Probe,
    decoder: IcedX86DecoderWithOptions,
    bytes: &[u8],
    cpu_mode: CpuMode,
) -> Result<SemanticControl<V>, LiftError> {
    let insn = decode(decoder, bytes, cpu_mode);
    let index = sem_index(insn.instruction()).expect("table row");
    let entry = lookup(X86_SEMANTICS, index).unwrap();
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: probe,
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
}

fn intrinsic_named(rec: &ActionRecorder, needle: &str) -> bool {
    rec.actions.iter().any(|action| match action {
        SemanticAction::Intrinsic { descriptor, .. } => descriptor.identity.name == needle,
        SemanticAction::IntrinsicMulti { descriptor, .. } => descriptor.identity.name == needle,
        _ => false,
    })
}

/// `(cid, bits)` of every register write, in order.
fn register_writes(rec: &ActionRecorder) -> Vec<(u32, u16)> {
    rec.actions
        .iter()
        .filter_map(|action| match action {
            SemanticAction::WriteReg { reg, .. } => Some((reg.id.cid, reg.bits)),
            _ => None,
        })
        .collect()
}

#[test]
fn cl1invmb_is_the_scc_l1_invalidation_boundary_without_register_edges() {
    // The default map has no 0F 0A instruction: it is #UD.
    assert!(IcedX86Decoder
        .decode(&[0x0f, 0x0a], 0x1000, &decode_context(PROT32))
        .expect("an undefined opcode decodes to #UD")
        .instruction
        .is_undefined_opcode());
    for mode in [REAL16, PROT32] {
        let (name, rec) = record(IcedX86DecoderWithOptions::CL1INVMB, &[0x0f, 0x0a], mode);
        assert_eq!(name, "CL1INVMB");
        assert!(intrinsic_named(&rec, "x86.scc.cl1invmb"));
        assert!(register_writes(&rec).is_empty(), "{:?}", rec.actions);
    }
}

#[test]
fn rdudbg_reads_rcx_rax_and_writes_rdx_rbx_at_mode_width() {
    for (mode, bits) in [(LONG64, 64), (PROT32, 32), (REAL16, 32)] {
        let (name, rec) = record(IcedX86DecoderWithOptions::UDBG, &[0x0f, 0x0e], mode);
        assert_eq!(name, "RDUDBG");
        assert!(intrinsic_named(&rec, "x86.intel.udbgrd"));
        assert_eq!(
            register_writes(&rec),
            vec![(regmap::RDX, bits), (regmap::RBX, bits)],
            "{mode:?}"
        );
        // The boundary's inputs are the command (RCX) then the address (RAX).
        let args: Vec<(u32, u16)> = rec
            .actions
            .iter()
            .find_map(|action| match action {
                SemanticAction::IntrinsicMulti { args, .. } => Some(
                    args.iter()
                        .filter_map(|arg| match arg {
                            crate::record::ValueRef::Reg(reg) => Some((reg.id.cid, reg.bits)),
                            _ => None,
                        })
                        .collect(),
                ),
                _ => None,
            })
            .expect("RDUDBG has a two-output boundary");
        assert_eq!(
            args,
            vec![(regmap::RCX, bits), (regmap::RAX, bits)],
            "{mode:?}"
        );
    }
}

#[test]
fn wrudbg_writes_back_rdx_rbx_through_its_boundary() {
    for (mode, bits) in [(LONG64, 64), (PROT32, 32)] {
        let (name, rec) = record(IcedX86DecoderWithOptions::UDBG, &[0x0f, 0x0f], mode);
        assert_eq!(name, "WRUDBG");
        assert!(intrinsic_named(&rec, "x86.intel.udbgwr"));
        assert_eq!(
            register_writes(&rec),
            vec![(regmap::RDX, bits), (regmap::RBX, bits)],
            "{mode:?}"
        );
    }
    // Without the personality 0F 0F is the 3DNow! escape.
    let insn = decode(
        IcedX86DecoderWithOptions(0),
        &[0x0f, 0x0f, 0xc1, 0x9e],
        PROT32,
    );
    assert_ne!(insn.instruction().code(), Code::Wrudbg);
}

#[test]
fn pop_cs_decodes_only_under_the_8086_personality_in_16_bit_mode() {
    assert_eq!(unmodelled_encoding_reason(Code::Popw_CS), None);
    let insn = decode(IcedX86DecoderWithOptions::POP_CS, &[0x0f, 0x90], REAL16);
    assert_eq!(insn.instruction().code(), Code::Popw_CS);
    assert_eq!(insn.instruction().len(), 1);
    assert_eq!(insn.next_address(), 0x1001);
    // 8086 prefixes count toward the length.
    let insn = decode(
        IcedX86DecoderWithOptions::POP_CS,
        &[0x2e, 0xf0, 0x0f],
        REAL16,
    );
    assert_eq!(insn.instruction().code(), Code::Popw_CS);
    assert_eq!(insn.instruction().len(), 3);
    // Anything else decodes as usual under the personality.
    let insn = decode(IcedX86DecoderWithOptions::POP_CS, &[0x1f], REAL16);
    assert_eq!(insn.instruction().code(), Code::Popw_DS);
    // The default decoder and 32-bit mode keep 0F as the two-byte escape.
    let insn = decode(IcedX86DecoderWithOptions(0), &[0x0f, 0x0b], REAL16);
    assert_eq!(insn.instruction().code(), Code::Ud2);
    let insn = decode(IcedX86DecoderWithOptions::POP_CS, &[0x0f, 0x0b], PROT32);
    assert_eq!(insn.instruction().code(), Code::Ud2);
}

#[test]
fn pop_cs_pops_the_selector_and_continues_at_the_next_ip_in_the_new_segment() {
    // Flat default model: CS <- [SS:SP], SP += 2, dynamic transfer to IP+1.
    let mut flat = Probe::default();
    flat.registers.insert(regmap::RSP, 0x0100);
    flat.write_memory(0x0100, 0x1234, 2);
    let control = probe_lift(
        &mut flat,
        IcedX86DecoderWithOptions::POP_CS,
        &[0x0f],
        REAL16,
    )
    .expect("POP CS lifts");
    assert_eq!(final_value(&flat, regmap::SEG_BASE + 1), Some(0x1234));
    assert_eq!(final_value(&flat, regmap::RSP), Some(0x0102));
    assert_eq!(target(&control), Some(0x1001));
    assert_eq!(flat.written(regmap::SEG_CACHE_BASE + 1), None);

    // Architectural model: the real-address-mode CS load, base = sel << 4.
    let mut arch = real();
    arch.registers.insert(regmap::RSP, 0x0100);
    arch.write_memory(0x0100, 0x1234, 2);
    let control = probe_lift(
        &mut arch,
        IcedX86DecoderWithOptions::POP_CS,
        &[0x0f],
        REAL16,
    )
    .expect("POP CS lifts under the architectural model");
    assert_eq!(
        loads(&arch).last().map(|&(addr, _, bits)| (addr, bits)),
        Some((0x0100, 16))
    );
    assert_eq!(final_value(&arch, regmap::SEG_BASE + 1), Some(0x1234));
    assert_eq!(
        final_value(&arch, regmap::SEG_CACHE_BASE + 1),
        Some(0x12340)
    );
    assert_eq!(final_value(&arch, regmap::RSP), Some(0x0102));
    assert_eq!(target(&control), Some(0x1001));
}
