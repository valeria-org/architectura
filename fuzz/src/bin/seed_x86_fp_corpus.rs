//! Seed `fuzz/corpus/x86_decode_lift/` with encodings of the floating-point
//! families.
//!
//! `x86_decode_lift` takes a mode selector byte followed by instruction bytes,
//! and a mutation-only fuzzer essentially never reaches a four-byte EVEX prefix
//! carrying `{er}` by chance: the FP semantics are the part of the tree with the
//! most architectural conditioning — rounding sources, `{sae}`, per-lane status
//! folds — and the part a byte fuzzer is least likely to find on its own. This
//! sweeps a structured encoding space, decodes each candidate, and keeps the
//! first few that reach each `(mnemonic, encoding)` pair.
//!
//! Run from the repository root:
//!
//! ```text
//! cargo run --manifest-path fuzz/Cargo.toml --bin seed_x86_fp_corpus
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;

use architectura_core::{
    DecodeContext, Decoder, EnabledFeatures, InsnView, NoDecodeState, ResourceLimits,
};

/// The families this session's semantics work touched, plus their neighbours in
/// the same decode groups, so a mutation that flips an opcode bit lands on
/// something else interesting rather than on garbage.
fn is_interesting(mnemonic: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "CVT", "VCVT", // every conversion family
        "CMP", "VCMP", "COMIS", "UCOMIS", "VCOMIS", "VUCOMIS", // the compares
        "ROUND", "VROUND", // the imm8 rounding forms
        "DPP", "VDPP", // the dot products
        "HADD", "HSUB", "VHADD", "VHSUB", "ADDSUB", "VADDSUB", // lane-special
        "ADDP", "SUBP", "MULP", "DIVP", "ADDS", "SUBS", "MULS", "DIVS", // arithmetic
        "MINP", "MAXP", "MINS", "MAXS",
    ];
    PREFIXES.iter().any(|p| mnemonic.starts_with(p))
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("corpus").join("x86_decode_lift");
    std::fs::create_dir_all(&out).expect("corpus directory");

    // Long mode with every extension enabled: the decoder rejects an
    // instruction whose CPUID features are not enabled, so a narrower set would
    // silently drop SSE2 and everything above it — which is most of what this
    // generator exists to reach. The harness's mode and feature bytes are each
    // one mutation away from a narrower choice.
    let context = DecodeContext::for_manifest(
        &architectura::x86::X86_MANIFEST,
        architectura::x86::LONG64,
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

    // At most this many samples per distinct (mnemonic, encoding), so one
    // prolific form cannot crowd out the rest.
    const PER_FORM: usize = 2;
    let mut kept: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut written = 0usize;
    // Why candidates are dropped, so a family that never shows up can be told
    // from one the sweep never generated.
    let (mut undecodable, mut partial, mut unmapped, mut uninteresting, mut capped) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut seen_mnemonics: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

    for candidate in candidates() {
        let Ok(outcome) =
            architectura::x86::decode::IcedX86Decoder.decode(&candidate, 0x1000, &context)
        else {
            undecodable += 1;
            continue;
        };
        let instruction = outcome.instruction;
        // A candidate whose decode consumed fewer bytes than we supplied is a
        // different, shorter instruction plus trailing noise; keep only exact
        // consumers so the corpus entries mean what their mnemonic says.
        if instruction.next_address() - instruction.address() != candidate.len() as u64 {
            partial += 1;
            continue;
        }
        let Some(index) = architectura::x86::decode::sem_index(instruction.instruction()) else {
            unmapped += 1;
            continue;
        };
        let Some(entry) = architectura::x86::X86_SEMANTICS.get(usize::from(index.get())) else {
            unmapped += 1;
            continue;
        };
        seen_mnemonics.insert(entry.mnemonic.to_string());
        if !is_interesting(entry.mnemonic) {
            uninteresting += 1;
            continue;
        }
        let encoding = format!("{:?}", instruction.instruction().code());
        let slot = kept
            .entry((entry.mnemonic.to_string(), encoding.clone()))
            .or_default();
        if *slot >= PER_FORM {
            capped += 1;
            continue;
        }
        *slot += 1;

        // The harness reads a mode selector, then a feature mask, then bytes.
        let mut file = Vec::with_capacity(candidate.len() + 2);
        file.push(2u8); // `% 3 == 2` selects LONG64
        file.push(0xFF); // every gated feature enabled
        file.extend_from_slice(&candidate);
        let name = format!("{}_{encoding}_{}", entry.mnemonic, *slot);
        std::fs::write(out.join(name), &file).expect("write corpus entry");
        written += 1;
    }

    let forms = kept.len();
    let mnemonics = kept
        .keys()
        .map(|(mnemonic, _)| mnemonic.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    println!("wrote {written} entries covering {forms} encodings across {mnemonics} mnemonics");
    println!(
        "dropped: undecodable={undecodable} partial={partial} unmapped={unmapped} \
         uninteresting={uninteresting} capped={capped}"
    );
    for probe in [
        "ADDPD", "CMPPD", "COMISD", "CVTPS2PD", "CVTDQ2PS", "CVTPD2PS", "MINPD",
    ] {
        if !seen_mnemonics.contains(probe) {
            println!("  never decoded: {probe}");
        }
    }
}

/// A structured sweep of the encoding space the FP families live in.
///
/// Legacy/VEX/EVEX prefixes cross the two- and three-byte escapes, every opcode
/// byte, one register-register and one memory ModRM, and an immediate where the
/// escape takes one. Enumerating opcodes rather than naming them means a family
/// nobody listed still turns up if it is in one of these maps.
fn candidates() -> impl Iterator<Item = Vec<u8>> {
    const SIMD_PREFIX: [&[u8]; 4] = [&[], &[0x66], &[0xF3], &[0xF2]];
    // ModRM: reg-reg (xmm1, xmm2) and a [rax] memory form.
    const MODRM: [&[u8]; 2] = [&[0xC1], &[0x08]];
    // imm8 values that select distinct predicates and rounding modes.
    const IMM: [u8; 6] = [0x00, 0x01, 0x03, 0x05, 0x0B, 0x1F];

    let mut out = Vec::new();
    for prefix in SIMD_PREFIX {
        for &escape in &[&[0x0Fu8][..], &[0x0F, 0x38][..], &[0x0F, 0x3A][..]] {
            for opcode in 0u16..=0xFF {
                for modrm in MODRM {
                    let mut base = Vec::new();
                    base.extend_from_slice(prefix);
                    base.extend_from_slice(escape);
                    base.push(opcode as u8);
                    base.extend_from_slice(modrm);
                    // 0F3A always takes an immediate; the others may.
                    if escape.len() == 2 && escape[1] == 0x3A {
                        for imm in IMM {
                            let mut with_imm = base.clone();
                            with_imm.push(imm);
                            out.push(with_imm);
                        }
                    } else {
                        out.push(base.clone());
                        for imm in IMM {
                            let mut with_imm = base.clone();
                            with_imm.push(imm);
                            out.push(with_imm);
                        }
                    }
                }
            }
        }
    }
    out.extend(vex_candidates());
    out.extend(evex_candidates());
    out.into_iter()
}

/// Three-byte VEX. `mmmmm` picks the escape, `pp` the SIMD prefix, `L` the
/// width.
fn vex_candidates() -> Vec<Vec<u8>> {
    const MODRM: [u8; 2] = [0xC1, 0x08];
    const IMM: [u8; 4] = [0x00, 0x01, 0x0B, 0x1F];
    let mut out = Vec::new();
    for mmmmm in [0x01u8, 0x02, 0x03] {
        for pp in 0u8..4 {
            for l in [0u8, 1] {
                for opcode in 0u16..=0xFF {
                    for modrm in MODRM {
                        // C4 RXB.mmmmm W.vvvv.L.pp opcode modrm
                        let byte1 = 0xE0 | mmmmm;
                        let byte2 = 0x78 | (l << 2) | pp;
                        let mut base = vec![0xC4, byte1, byte2, opcode as u8, modrm];
                        if mmmmm == 0x03 {
                            for imm in IMM {
                                let mut with_imm = base.clone();
                                with_imm.push(imm);
                                out.push(with_imm);
                            }
                        } else {
                            out.push(base.clone());
                            for imm in IMM {
                                base.push(imm);
                                out.push(base.clone());
                                base.pop();
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// EVEX, including `b = 1` on a register form — which is `{er}`/`{sae}`, the
/// exception-suppressing encodings this session's fold guards branch on and the
/// ones a byte fuzzer will never reach by chance.
fn evex_candidates() -> Vec<Vec<u8>> {
    const IMM: [u8; 4] = [0x00, 0x01, 0x0B, 0x1F];
    let mut out = Vec::new();
    for mm in [0x01u8, 0x02, 0x03] {
        for pp in 0u8..4 {
            for (b, ll) in [(0u8, 0u8), (0, 1), (0, 2), (1, 0), (1, 2)] {
                for aaa in [0u8, 1] {
                    for opcode in 0u16..=0xFF {
                        // 62 P0 P1 P2 opcode modrm
                        let p0 = 0x70 | mm; // RXB R' 0 0 mm
                        let p1 = 0x7C | pp; // W vvvv 1 pp
                        let p2 = (b << 4) | (ll << 5) | aaa; // z = 0
                        let mut base = vec![0x62, p0, p1, p2, opcode as u8, 0xC1];
                        if mm == 0x03 {
                            for imm in IMM {
                                let mut with_imm = base.clone();
                                with_imm.push(imm);
                                out.push(with_imm);
                            }
                        } else {
                            out.push(base.clone());
                            for imm in IMM {
                                base.push(imm);
                                out.push(base.clone());
                                base.pop();
                            }
                        }
                    }
                }
            }
        }
    }
    out
}
