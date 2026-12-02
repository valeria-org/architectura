//! A successful checked lift must produce valid RTL.
//!
//! `architectura::x86::lift` is the checked path: it validates the instruction, the
//! program's preconditions, and the resource budget before emitting. A caller
//! that gets `Ok` is entitled to treat the fragment as well-formed, and most do
//! — `Fragment::validate` is a debugging aid, not something every consumer runs.
//!
//! This started as a ratchet over a known-bad set. It is now an invariant: the
//! sweep covers the one-byte and three escape opcode maps, all three CPU modes,
//! and the operand- and address-size overrides, and nothing in it is allowed to
//! lift to invalid RTL. Every defect it closed was found by
//! `cargo fuzz run x86_decode_lift` first and sized here afterwards:
//!
//! * 74 where an MMX encoding reached the XMM program of the same mnemonic —
//!   `sem_index` refuses the unmodelled legacy-MMX profile now;
//! * 12 where an extension's target width equalled its source, which is the
//!   identity — `RtlEmitter::convert` folds those;
//! * ~317 per mode where an address-size override made the base register wider
//!   or narrower than the mode's address width — the base was the one term
//!   `materialize_decoded_memory_address` never fitted;
//! * `LEA`, `PUSH`/`POP` and `BT`/`BTC`/`BTR`/`BTS`, where a width that varies
//!   independently of the one it is cast to was cast in a fixed direction. Each
//!   is now a `vec_resize`, which takes its direction from the widths.
//!
//! The last class is worth stating on its own, because three unrelated programs
//! had it: whenever two widths are selected by *different* prefixes, no fixed
//! `zext`/`sext`/`trunc` is correct, because every pairing of the two occurs
//! somewhere in the encoding space.

use std::collections::BTreeSet;

use architectura::ir::{Node, RtlEmitter};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState,
    ResourceLimits, SegmentationModel,
};

thread_local! {
    static MODE: std::cell::RefCell<architectura_core::CpuMode> =
        const { std::cell::RefCell::new(architectura::x86::LONG64) };
}

/// Every legacy encoding: both prefix groups, the one-byte map and the three
/// escape maps, one register-register and one memory ModRM, with and without an
/// immediate.
///
/// Enumerating opcodes rather than naming instructions means a newly added
/// family is swept without anyone remembering to list it.
fn legacy_encodings(out: &mut Vec<Vec<u8>>) {
    for prefix in [
        &[][..],
        &[0x66u8][..],
        &[0xF3][..],
        &[0xF2][..],
        &[0x67][..],
        &[0x67, 0x66][..],
        &[0x67, 0xF3][..],
    ] {
        // The one-byte map as well as the escapes: `POP DS` is opcode `1F`, and
        // a sweep that starts at `0F` never sees it.
        // `REX.W` is a width selector like the others, and it is the only way
        // to reach the 64-bit destination forms — `EXTRACTPS r64/m32` is
        // invisible without it. Ignored outside long mode, which is harmless.
        for rex in [None, Some(0x48u8)] {
            for escape in [&[][..], &[0x0Fu8][..], &[0x0F, 0x38][..], &[0x0F, 0x3A][..]] {
                for opcode in 0u16..=0xFF {
                    // A fixed ModRM plus an optional immediate byte only ever
                    // builds instructions of two or three bytes, which silently
                    // skips everything longer: `ENTER imm16, imm8` is four, and
                    // no shorter prefix of it decodes, so it was never swept.
                    // Enumerating trailing lengths instead reaches each of them,
                    // and the exact-consumer check below discards the rest.
                    // The ModRM values are the distinct *address shapes*, not
                    // an arbitrary pair: register-register, a bare base, a SIB
                    // base+index, `disp32`/RIP-relative, and the two displaced
                    // forms. The address-width defects all lived in how those
                    // terms are combined, so sweeping only `[reg]` would have
                    // left most of the combining unsweept. Trailing bytes
                    // supply the SIB and displacement each one needs.
                    for filler in [
                        None,
                        Some(0xC1u8), // mod 11 — register/register
                        Some(0x08),   // mod 00, rm 000 — [base]
                        Some(0x04),   // mod 00, rm 100 — SIB
                        Some(0x05),   // mod 00, rm 101 — disp32 / RIP-relative
                        Some(0x48),   // mod 01, rm 000 — [base + disp8]
                        Some(0x88),   // mod 10, rm 000 — [base + disp32]
                    ] {
                        for trailing in 0usize..=5 {
                            let mut bytes = Vec::new();
                            bytes.extend_from_slice(prefix);
                            bytes.extend(rex);
                            bytes.extend_from_slice(escape);
                            bytes.push(opcode as u8);
                            // `None` is the bare opcode: `LEAVE` is `C9` and
                            // nothing follows it, so a sweep that always
                            // appends a ModRM byte never produces it either.
                            bytes.extend(filler);
                            bytes.resize(bytes.len() + trailing, 0x01);
                            out.push(bytes);
                        }
                    }
                }
            }
        }
    }
}

/// The system-instruction groups `0F 00` and `0F 01` with every ModRM `reg`
/// value. [`legacy_encodings`]' fixed ModRM bytes only reach `/0` and `/1`,
/// which leaves `LLDT`/`LTR`/`VERR`/`VERW` (`0F 00 /2../5`) and
/// `LGDT`/`LIDT`/`LMSW`/`INVLPG` (`0F 01 /2../7`) unswept.
fn system_group_encodings(out: &mut Vec<Vec<u8>>) {
    for prefix in [&[][..], &[0x66u8][..], &[0x67][..]] {
        for group in [0x00u8, 0x01] {
            for reg in 0u8..8 {
                // Register form, [base], SIB, disp32, [base+disp8], [base+disp32].
                for (modrm, tail) in [
                    (0xC1, 0usize),
                    (0x00, 0),
                    (0x04, 1),
                    (0x05, 4),
                    (0x40, 1),
                    (0x80, 4),
                ] {
                    let mut bytes = prefix.to_vec();
                    bytes.extend([0x0F, group, modrm | (reg << 3)]);
                    bytes.resize(bytes.len() + tail, 0x01);
                    out.push(bytes);
                }
            }
        }
    }
}

/// Every VEX encoding, three-byte form.
///
/// The three-byte form covers what the two-byte form does and more, so it alone
/// reaches the whole space. `L` and `W` and the implied prefix are what select
/// the operand and element widths, and the VSIB ModRM is what reaches the
/// gather and scatter families — where the index element width and the address
/// width are chosen independently, exactly the pairing that broke `LEA` and
/// `BT`.
fn vex_encodings(out: &mut Vec<Vec<u8>>) {
    for map in [0x01u8, 0x02, 0x03] {
        for w in [0x00u8, 0x80] {
            for l in [0x00u8, 0x04] {
                for pp in 0x00u8..=0x03 {
                    for opcode in 0u16..=0xFF {
                        // `C1` is register-register; `0C`+SIB is the memory and
                        // VSIB form, which is the one gather and scatter need.
                        for modrm in [(0xC1u8, None), (0x0C, Some(0x13u8))] {
                            for imm in [None, Some(0x00u8)] {
                                let mut bytes = vec![
                                    0xC4,
                                    0b1110_0000 | map,
                                    w | 0b0111_1000 | l | pp,
                                    opcode as u8,
                                    modrm.0,
                                ];
                                bytes.extend(modrm.1);
                                bytes.extend(imm);
                                out.push(bytes);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Every EVEX encoding, over the fields that select widths.
///
/// `L'L` and `W` and the implied prefix choose the vector and element widths,
/// and `b` is the broadcast/rounding bit. The mask register is left at zero and
/// at one so both the unmasked and masked shapes are reached.
fn evex_encodings(out: &mut Vec<Vec<u8>>) {
    for map in [0x01u8, 0x02, 0x03] {
        for w in [0x00u8, 0x80] {
            for ll in [0x00u8, 0x20, 0x40] {
                for pp in 0x00u8..=0x03 {
                    for b in [0x00u8, 0x10] {
                        for aaa in [0x00u8, 0x01] {
                            for opcode in 0u16..=0xFF {
                                for modrm in [(0xC1u8, None), (0x0C, Some(0x13u8))] {
                                    let mut bytes = vec![
                                        0x62,
                                        0b1111_0000 | map,
                                        w | 0b0111_1000 | pp,
                                        b | ll | aaa,
                                        opcode as u8,
                                        modrm.0,
                                    ];
                                    bytes.extend(modrm.1);
                                    out.push(bytes);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Every MVEX (Knights Corner) encoding shape, plus the KNC VEX map through
/// [`vex_encodings`]. MVEX is `62 P0 P1 P2` with `P1` bit 2 clear (EVEX sets
/// it); `P2` is `EH SSS V' aaa`, where `EH`/`SSS` select swizzles,
/// conversions, broadcasts, eviction hints and static rounding.
fn mvex_encodings(out: &mut Vec<Vec<u8>>) {
    for map in [0x01u8, 0x02, 0x03] {
        for w in [0x00u8, 0x80] {
            for pp in 0x00u8..=0x03 {
                for eh in [0x00u8, 0x80] {
                    for sss in [0x00u8, 0x10, 0x20, 0x30, 0x40, 0x70] {
                        for aaa in [0x00u8, 0x01] {
                            for opcode in 0u16..=0xFF {
                                for modrm in [(0xC1u8, None), (0x0C, Some(0x13u8))] {
                                    for imm in [None, Some(0x00u8)] {
                                        let mut bytes = vec![
                                            0x62,
                                            0b1111_0000 | map,
                                            w | 0b0111_1000 | pp,
                                            eh | sss | 0x08 | aaa,
                                            opcode as u8,
                                            modrm.0,
                                        ];
                                        bytes.extend(modrm.1);
                                        bytes.extend(imm);
                                        out.push(bytes);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Decode each candidate, lift it through the checked path under
/// `segmentation`, and validate. `lifted` collects the iced code of every
/// encoding that lifted and was validated, so a pass can show it actually
/// reached its family; `counts` tallies the fragments with a `TrapIf` that
/// carries an error code and those with a `Require`; `refused` collects every
/// backend-capability refusal, which `RtlEmitter` (preserving guarded faults,
/// error codes, and requirements) must never produce.
fn sweep(
    encodings: fn(&mut Vec<Vec<u8>>),
    knc: bool,
    segmentation: SegmentationModel,
    lifted: &mut BTreeSet<String>,
    counts: &mut Counts,
    refused: &mut BTreeSet<String>,
) -> BTreeSet<String> {
    let context = DecodeContext::for_manifest(
        &architectura::x86::X86_MANIFEST,
        MODE.with(|m| *m.borrow()),
        EnabledFeatures::try_from_iter(
            (0..architectura::x86::X86_MANIFEST.extensions.len()).map(|id| {
                architectura_core::DecodeFeature(u16::try_from(id).expect("small manifest"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("every manifest extension is a valid feature"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("long mode is a valid decode context");

    let mut candidates = Vec::new();
    encodings(&mut candidates);

    let mut invalid = BTreeSet::new();
    for bytes in candidates {
        let decoded = if knc {
            architectura::x86::decode::IcedX86DecoderWithOptions::KNC
                .decode(&bytes, 0x1000, &context)
        } else {
            architectura::x86::decode::IcedX86Decoder.decode(&bytes, 0x1000, &context)
        };
        let Ok(outcome) = decoded else {
            continue;
        };
        let insn = outcome.instruction;
        // A shorter decode plus trailing noise is a different instruction; only
        // exact consumers are this sweep's.
        if insn.next_address() - insn.address() != bytes.len() as u64 {
            continue;
        }
        let Some(index) = architectura::x86::decode::sem_index(insn.instruction()) else {
            continue;
        };
        let Some(entry) = architectura::x86::X86_SEMANTICS.get(usize::from(index.get())) else {
            continue;
        };

        let mut emitter = RtlEmitter::new().with_segmentation_model(segmentation);
        let mut state = NoState;
        let mut lift = LiftCtx {
            emitter: &mut emitter,
            arch: &architectura::x86::X86_MANIFEST,
            mode: MODE.with(|m| *m.borrow()),
            profile: architectura::x86::profile_of(MODE.with(|m| *m.borrow()))
                .expect("every swept mode has a profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        let control = match architectura::x86::lift_with_limits(
            &mut lift,
            &insn,
            entry,
            &ResourceLimits::STANDARD,
        ) {
            Ok(control) => control,
            Err(architectura_core::LiftError::BackendCapability(error)) => {
                refused.insert(format!("{:?}: {error}", insn.instruction().code()));
                continue;
            }
            Err(_) => continue,
        };
        lifted.insert(format!("{:?}", insn.instruction().code()));
        let fragment = emitter.finish(control);
        if fragment.nodes.iter().any(|node| {
            matches!(
                node,
                Node::TrapIf {
                    error_code: Some(_),
                    ..
                }
            )
        }) {
            counts.coded += 1;
        }
        if fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Require { .. }))
        {
            counts.required += 1;
        }
        if let Err(error) = fragment.validate() {
            invalid.insert(format!("{:?}: {error:?}", insn.instruction().code()));
        }
    }
    invalid
}

#[derive(Default)]
struct Counts {
    /// Fragments with an error-coded `TrapIf`.
    coded: usize,
    /// Fragments with at least one `Require`.
    required: usize,
}

struct SweepReport {
    invalid: BTreeSet<String>,
    knc_lifted: usize,
    counts: Counts,
    refused: BTreeSet<String>,
    /// Iced codes that lifted under 32-bit protected mode.
    prot32_lifted: BTreeSet<String>,
}

/// Sweep every mode, then the Knights Corner personality, under
/// `segmentation`.
fn sweep_all(segmentation: SegmentationModel) -> SweepReport {
    let mut invalid = BTreeSet::new();
    let mut counts = Counts::default();
    let mut refused = BTreeSet::new();
    let mut prot32_lifted = BTreeSet::new();
    for mode in [
        architectura::x86::LONG64,
        architectura::x86::PROT32,
        architectura::x86::REAL16,
    ] {
        MODE.with(|m| *m.borrow_mut() = mode);
        let mut lifted = BTreeSet::new();
        for encodings in [
            legacy_encodings,
            system_group_encodings,
            vex_encodings,
            evex_encodings,
        ] {
            invalid.extend(sweep(
                encodings,
                false,
                segmentation,
                &mut lifted,
                &mut counts,
                &mut refused,
            ));
        }
        if mode == architectura::x86::PROT32 {
            prot32_lifted = lifted;
        }
    }
    // Knights Corner decodes only in 64-bit mode, and only under its own
    // decoder personality (MVEX and the KNC VEX map).
    MODE.with(|m| *m.borrow_mut() = architectura::x86::LONG64);
    let mut knc_lifted = BTreeSet::new();
    for encodings in [mvex_encodings, vex_encodings] {
        invalid.extend(sweep(
            encodings,
            true,
            segmentation,
            &mut knc_lifted,
            &mut counts,
            &mut refused,
        ));
    }
    let knc_lifted = knc_lifted
        .iter()
        .filter(|code| code.starts_with("MVEX_") || code.starts_with("VEX_KNC_"))
        .count();
    SweepReport {
        invalid,
        knc_lifted,
        counts,
        refused,
        prot32_lifted,
    }
}

fn assert_valid(invalid: &BTreeSet<String>, knc_lifted: usize) {
    assert!(
        invalid.is_empty(),
        "a successful checked lift produced invalid RTL:\n  {}",
        invalid
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n  ")
    );
    // 217 documented KNC codes; the byte sweep reaches 181 of them (the
    // JKZD/JKNZD relative branches and the forms whose valid encodings need a
    // non-zero SSS outside the swept set are not produced). The floor keeps
    // the KNC pass from silently decoding nothing.
    assert!(
        knc_lifted >= 181,
        "only {knc_lifted} KNC encodings reached RTL validation"
    );
}

fn assert_never_refused(refused: &BTreeSet<String>) {
    assert!(
        refused.is_empty(),
        "RtlEmitter was refused for a backend capability:\n  {}",
        refused
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n  ")
    );
}

#[test]
fn every_swept_encoding_lifts_to_valid_rtl() {
    let report = sweep_all(SegmentationModel::Flat);
    assert_valid(&report.invalid, report.knc_lifted);
    assert_never_refused(&report.refused);
}

/// Descriptor-loading routes of the architectural segmentation model, as iced
/// codes reachable by the 32-bit protected-mode byte sweep. Each depends on
/// explicit modeled-domain requirements (`CR4.CET = CR4.FRED = 0` on far
/// transfers and event delivery, ...), which `RtlEmitter` retains as
/// `Node::Require`.
const DESCRIPTOR_ROUTES: &[&str] = &[
    "Mov_Sreg_r32m16",
    "Popd_DS",
    "Lds_r32_m1632",
    "Lar_r32_r32m16",
    "Lsl_r32_r32m16",
    "Verr_r32m16",
    "Verw_r32m16",
    "Call_ptr1632",
    "Jmp_ptr1632",
    "Retfd",
    "Iretd",
    "Int_imm8",
    "Sysenter",
    "Lgdt_m1632",
    "Lldt_r32m16",
    "Ltr_r32m16",
];

/// The same sweep with the consumer selecting the architectural segmentation
/// model: segmented-mode address formation emits guarded limit/attribute
/// faults with error codes, descriptor routes retain their requirements, and
/// every route that lifts must still be valid RTL. No route may be refused
/// for a backend capability, and every descriptor route must lift.
#[test]
fn every_swept_encoding_lifts_to_valid_rtl_under_architectural_segmentation() {
    let report = sweep_all(SegmentationModel::Architectural);
    assert_valid(&report.invalid, report.knc_lifted);
    assert_never_refused(&report.refused);
    // The architectural checks were reached, not refused: segmented-mode
    // accesses carry error-coded guarded faults.
    assert!(
        report.counts.coded > 0,
        "no lift carried an error-coded fault"
    );
    assert!(report.counts.required > 0, "no lift carried a requirement");
    let missing: Vec<_> = DESCRIPTOR_ROUTES
        .iter()
        .filter(|code| !report.prot32_lifted.contains(**code))
        .collect();
    assert!(
        missing.is_empty(),
        "descriptor routes did not lift under the architectural model: {missing:?}"
    );
}
