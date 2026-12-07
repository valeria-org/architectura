use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;

use architectura_core::{InsnView, OperandView};
use farm64::{Decoder, DecoderOptions};

const CHECKED_IN_SOURCE: &str = include_str!("../src/arm64/decoder_contract_words.rs");

// Stable machine baseline over every (Code, alias-resolved Mnemonic) identity
// observed by the sampled sweep below, including identities which have no
// semantic row or whose operands cannot be represented by FarmInsn. This is a
// dependency-update tripwire, not a claim that the sampled sweep reaches every
// encoding or operand form. The complete public Code catalog is checked
// independently below.
// Five added selector identities: AXFLAG, XAFLAG, SETF8, SETF16 and CLREX.
// Removing CLREX reconstructs 3,082 / 3cd2daa870aecefc; removing the other
// four as well reconstructs the prior 3,078-entry fingerprint
// 51dd50508f9a74d0; the decoder version and previous sampled set are unchanged.
const OBSERVED_IDENTITY_COUNT: usize = 3_083;
const OBSERVED_IDENTITY_FINGERPRINT: u64 = 0x75a0_1d5e_7ccb_4687;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

const LOW_REGISTER_PATTERNS: [u32; 4] = [0, 0x1f, 0x3e0, 0x3ff];

// Selector encodings whose low ten bits are not covered by the representative
// register patterns. These pin exception immediates, every named HINT-space
// operation, barriers, and FCMPE's register/zero scalar forms.
const FIXED_SELECTORS: &[u32] = &[
    0xd400_0001, // SVC #0
    0xd400_0002, // HVC #0
    0xd400_0003, // SMC #0
    0xd503_203f, // YIELD
    0xd503_205f, // WFE
    0xd503_207f, // WFI
    0xd503_209f, // SEV
    0xd503_20bf, // SEVL
    0xd503_213f, // PACIA1716
    0xd503_221f, // ESB
    0xd503_223f, // PSB CSYNC
    0xd503_229f, // CSDB
    0xd503_3bbf, // DMB
    0xd503_3f9f, // DSB
    0xd503_3fdf, // ISB
    0xd503_305f, // CLREX #0
    0xd503_3f5f, // CLREX (default #15, no decoded operand)
    0xd500_405f, // AXFLAG
    0xd500_403f, // XAFLAG
    0x3a00_080d, // SETF8 W0
    0x3a00_480d, // SETF16 W0
    0x1e20_2010, // FCMPE S0, S0
    0x1e20_2018, // FCMPE S0, #0.0
    0x1e60_2010, // FCMPE D0, D0
    0x1e60_2018, // FCMPE D0, #0.0
    0x1ee0_2010, // FCMPE H0, H0
    0x1ee0_2018, // FCMPE H0, #0.0
];

// Additional words authored from Arm encoding fields, rather than sampled
// from decoder output. Keep their independent field provenance visible.
const AUTHORED_EXTENSION_WORDS: &[u32] = &[
    0x04227823, 0x04627823, 0x04a27823, 0x04e27823, 0x04227c23, 0x04627c23, 0x04a27c23, 0x04e27c23,
    0x64e2e023, 0x4522ac23, 0x4562ac23, 0x45e2ac23, 0x654d3083, 0x658d3083, 0x65cd3083, 0x654d3483,
    0x658d3483, 0x65cd3483, 0x19010440, 0x19011440, 0x19012440, 0x19013440, 0x19014440, 0x19015440,
    0x19016440, 0x19017440, 0x19018440, 0x19019440, 0x1901a440, 0x1901b440, 0x1901c440, 0x1901d440,
    0x1901e440, 0x1901f440, 0x19410440, 0x19411440, 0x19412440, 0x19413440, 0x19414440, 0x19415440,
    0x19416440, 0x19417440, 0x19418440, 0x19419440, 0x1941a440, 0x1941b440, 0x1941c440, 0x1941d440,
    0x1941e440, 0x1941f440, 0x19810440, 0x19811440, 0x19812440, 0x19813440, 0x19814440, 0x19815440,
    0x19816440, 0x19817440, 0x19818440, 0x19819440, 0x1981a440, 0x1981b440, 0x1981c440, 0x1981d440,
    0x1981e440, 0x1981f440, 0x19c10440, 0x19c11440, 0x19c12440, 0x19c13440, 0x19c14440, 0x19c15440,
    0x19c16440, 0x19c17440, 0x19c18440, 0x19c19440, 0x19c1a440, 0x19c1b440, 0x1d010440, 0x1d011440,
    0x1d012440, 0x1d013440, 0x1d014440, 0x1d015440, 0x1d016440, 0x1d017440, 0x1d018440, 0x1d019440,
    0x1d01a440, 0x1d01b440, 0x1d01c440, 0x1d01d440, 0x1d01e440, 0x1d01f440, 0x1d410440, 0x1d411440,
    0x1d412440, 0x1d413440, 0x1d414440, 0x1d415440, 0x1d416440, 0x1d417440, 0x1d418440, 0x1d419440,
    0x1d41a440, 0x1d41b440, 0x1d41c440, 0x1d41d440, 0x1d41e440, 0x1d41f440, 0x1d810440, 0x1d811440,
    0x1d812440, 0x1d813440, 0x1d814440, 0x1d815440, 0x1d816440, 0x1d817440, 0x1d818440, 0x1d819440,
    0x1d81a440, 0x1d81b440, 0x1d81c440, 0x1d81d440, 0x1d81e440, 0x1d81f440, 0x1dc10440, 0x1dc11440,
    0x1dc12440, 0x1dc13440, 0x1dc14440, 0x1dc15440, 0x1dc16440, 0x1dc17440, 0x1dc18440, 0x1dc19440,
    0x1dc1a440, 0x1dc1b440, 0x6b0103e0, 0xeb0103e0, 0x6b010fe0, 0xeb410fe0, 0x6b810fe0, 0x5a811020,
    0xda811020, 0x331d13e0, 0xb37d13e0, 0xd503309f, 0xd503349f,
    // Arm 2026-09 published index witnesses for the checked encoding audit.
    0x80600008, 0x81400008, 0x81600008, 0xc120a100, 0xc120a101, 0xc120a120, 0xc120a121, 0xc120a900,
    0xc120a901, 0xc120a920, 0xc120a921, 0xc120b100, 0xc120b101, 0xc120b120, 0xc120b121, 0xc120b900,
    0xc120b901, 0xc120b920, 0xc120b921, 0xd503205f, 0xd503207f, 0xd503209f, 0xd50320bf, 0xd503221f,
    0xd503223f, 0xd503229f, 0xd50324ff, 0xd50b7420, 0xd50b743f, // DC ZVA, X0 / XZR
];

// Previously sampled words whose form keys changed as admission was completed.
// Retain their regression evidence even when another word represents the key.
const RETAINED_REGRESSION_WORDS: &[u32] =
    &[0x4e80fc00, 0x4f409000, 0xd800001f, 0xf880001f, 0xf980001f];

fn modeled(mnemonic: &str, entry: &architectura_core::SemEntry) -> bool {
    architectura::arm64::programs::program_for(mnemonic).is_some() || entry.program.is_some()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ObservedIdentity {
    encoding: String,
    mnemonic_identity: String,
    mnemonic: String,
}

#[derive(Default)]
struct Sweep {
    forms: BTreeMap<(String, String, String), u32>,
    // Numeric discriminants are used only as allocation-free keys for values
    // actually returned by farm64. They are never converted back into enums.
    observed: HashMap<(u16, u16), ObservedIdentity>,
}

struct Generated {
    words: Vec<u32>,
    observed: Vec<ObservedIdentity>,
}

fn profile(insn: &architectura::arm64::decode::FarmInsn) -> String {
    let mut profile = format!(
        "w{}-p{}-v{:?}",
        insn.operand_width(),
        insn.predicate().is_some(),
        insn.vector_shape()
    );
    for index in 0..insn.operand_count() {
        let operand = insn.operand(index);
        let shape = match &operand {
            OperandView::Register(register) => format!("r{}", register.bits),
            OperandView::Immediate(immediate) => format!("i{}", immediate.bits()),
            OperandView::SystemRegister(selector) => {
                format!("s{}", selector.encoding_bits())
            }
            OperandView::Memory(memory) => format!(
                "m{}-i{:?}-wb{:?}",
                memory.size_bits,
                memory.index.map(|(register, _)| register.bits),
                match memory.writeback {
                    architectura_core::Writeback::None => "none",
                    architectura_core::Writeback::Pre => "pre",
                    architectura_core::Writeback::Post => "post",
                    architectura_core::Writeback::PostRegister(_) => "post_register",
                }
            ),
            OperandView::Condition(_) => "c1".to_string(),
            OperandView::MultiReg(registers) => format!(
                "l{}x{}",
                registers.len(),
                registers.first().map_or(0, |register| register.bits)
            ),
        };
        profile.push_str(&format!(
            "-{shape}-l{:?}-s{}",
            insn.operand_lane(index).map(|(bits, _)| bits),
            insn.operand_shift(index).is_some()
        ));
    }
    profile
}

fn retain(word: u32, sweep: &mut Sweep) {
    let bytes = word.to_le_bytes();
    let mut decoder = Decoder::new(&bytes, 0x1000, DecoderOptions::NONE);
    let instruction = decoder.decode();
    if instruction.is_invalid() {
        if let Some(form) = architectura::arm64::decoder_extensions::Form::decode(word) {
            let Some(index) = architectura::arm64::decode::sem_index(&instruction) else {
                return;
            };
            let entry = &architectura::arm64::ARM64_SEMANTICS[usize::from(index.get())];
            if !modeled(entry.mnemonic, entry) {
                return;
            }
            let Ok(insn) = architectura::arm64::decode::FarmInsn::try_from(instruction) else {
                return;
            };
            // Adapter-owned identities are independent of the native decoder
            // identity tripwire. They still participate in concrete evidence.
            sweep
                .forms
                .entry((
                    form.identity().into(),
                    form.mnemonic().into(),
                    profile(&insn),
                ))
                .or_insert(word);
        }
        return;
    }

    // Observe the raw decoder identity before semantic lookup, modeled-row
    // filtering, or operand conversion. A newly decoded identity must therefore
    // change the reviewed baseline even when archsem cannot lift it yet.
    let code = instruction.code();
    let decoded_mnemonic = instruction.mnemonic();
    sweep
        .observed
        .entry((code as u16, decoded_mnemonic as u16))
        .or_insert_with(|| ObservedIdentity {
            encoding: format!("{code:?}"),
            mnemonic_identity: format!("{decoded_mnemonic:?}"),
            mnemonic: decoded_mnemonic.name().to_uppercase(),
        });

    let mnemonic = decoded_mnemonic.name().to_uppercase();
    let Some(index) = architectura::arm64::decode::sem_index_for_mnemonic(decoded_mnemonic) else {
        return;
    };
    let entry = &architectura::arm64::ARM64_SEMANTICS[usize::from(index.get())];
    if !modeled(entry.mnemonic, entry) {
        return;
    }
    let encoding = format!("{:?}", instruction.code());
    let Ok(insn) = architectura::arm64::decode::FarmInsn::try_from(instruction) else {
        return;
    };
    sweep
        .forms
        .entry((encoding, mnemonic, profile(&insn)))
        .or_insert(word);
}

fn generate() -> Generated {
    let mut sweep = Sweep::default();
    for low in LOW_REGISTER_PATTERNS {
        for upper in 0..(1_u32 << 22) {
            retain((upper << 10) | low, &mut sweep);
        }
    }
    for &word in FIXED_SELECTORS {
        retain(word, &mut sweep);
    }

    let mut observed = sweep.observed.into_values().collect::<Vec<_>>();
    observed.sort_by(|left, right| {
        (&left.encoding, &left.mnemonic_identity, &left.mnemonic).cmp(&(
            &right.encoding,
            &right.mnemonic_identity,
            &right.mnemonic,
        ))
    });
    let mut words = sweep.forms.into_values().collect::<Vec<_>>();
    let mut seen = words.iter().copied().collect::<BTreeSet<_>>();
    words.extend(
        AUTHORED_EXTENSION_WORDS
            .iter()
            .chain(RETAINED_REGRESSION_WORDS)
            .chain(architectura::arm64::decoder_extensions::REPRESENTATIVES)
            .copied()
            .filter(|word| seen.insert(*word)),
    );
    Generated { words, observed }
}

fn fnv_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn fnv_field(mut hash: u64, field: &str) -> u64 {
    hash = fnv_bytes(hash, &(field.len() as u64).to_le_bytes());
    fnv_bytes(hash, field.as_bytes())
}

fn observed_identity_fingerprint(observed: &[ObservedIdentity]) -> u64 {
    let mut hash = fnv_bytes(FNV_OFFSET_BASIS, b"farm64-observed-identities-v2");
    for identity in observed {
        hash = fnv_field(hash, &identity.encoding);
        hash = fnv_field(hash, &identity.mnemonic_identity);
        hash = fnv_field(hash, &identity.mnemonic);
    }
    hash
}

fn check_observed_identities(observed: &[ObservedIdentity]) {
    let mnemonic_catalog = architectura::arm64::decode::decoder_mnemonic_catalog()
        .into_iter()
        .map(|entry| entry.mnemonic)
        .collect::<BTreeSet<_>>();
    let dispositionless = observed
        .iter()
        .filter(|identity| !mnemonic_catalog.contains(&identity.mnemonic))
        .take(32)
        .map(|identity| {
            format!(
                "{}:{}({})",
                identity.encoding, identity.mnemonic_identity, identity.mnemonic
            )
        })
        .collect::<Vec<_>>();
    assert!(
        dispositionless.is_empty(),
        "sampled farm64 identities have no mnemonic-catalog disposition: {dispositionless:?}"
    );

    let code_catalog = architectura::arm64::decode::decoder_code_catalog()
        .into_iter()
        .map(|entry| entry.encoding)
        .collect::<BTreeSet<_>>();
    let unknown_encodings = observed
        .iter()
        .filter(|identity| !code_catalog.contains(&identity.encoding))
        .take(32)
        .map(|identity| identity.encoding.clone())
        .collect::<Vec<_>>();
    assert!(
        unknown_encodings.is_empty(),
        "sampled farm64 identities have no code-catalog identity: {unknown_encodings:?}"
    );

    let fingerprint = observed_identity_fingerprint(observed);
    assert!(
        observed.len() == OBSERVED_IDENTITY_COUNT
            && fingerprint == OBSERVED_IDENTITY_FINGERPRINT,
        "sampled farm64 identity baseline is stale: observed={} expected={} fingerprint={fingerprint:016x} expected_fingerprint={OBSERVED_IDENTITY_FINGERPRINT:016x}; inspect `--print-observed` and review every identity change before updating the baseline",
        observed.len(),
        OBSERVED_IDENTITY_COUNT,
    );
}

fn checked_in_words() -> Vec<u32> {
    CHECKED_IN_SOURCE
        .match_indices("0x")
        .map(|(offset, _)| {
            u32::from_str_radix(&CHECKED_IN_SOURCE[offset + 2..offset + 10], 16)
                .expect("checked-in representative uses eight hexadecimal digits")
        })
        .collect()
}

fn print_source(words: &[u32]) {
    println!("//! Generated farm64 decoder-form representatives.");
    println!("//! Regenerate with `cargo run -p architectura --features arm64,ir,record --example arm64_code_sweep > architectura/src/arm64/decoder_contract_words.rs`.\n");
    println!("// {} real farm64 representatives.", words.len());
    println!("pub(crate) const DECODER_CONTRACT_WORDS: &[u32] = &[");
    for chunk in words.chunks(8) {
        let line: Vec<String> = chunk.iter().map(|word| format!("0x{word:08x}")).collect();
        println!("    {},", line.join(", "));
    }
    println!("];");
}

fn print_observed(observed: &[ObservedIdentity]) {
    println!(
        "# {} sampled raw farm64 Code/Mnemonic identities",
        observed.len()
    );
    println!(
        "# fingerprint {:016x}",
        observed_identity_fingerprint(observed)
    );
    for identity in observed {
        println!(
            "{}\t{}\t{}",
            identity.encoding, identity.mnemonic_identity, identity.mnemonic
        );
    }
}

enum Mode {
    PrintSource,
    Check,
    PrintObserved,
}

fn main() {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let mode = match arguments.as_slice() {
        [] => Mode::PrintSource,
        [argument] if argument == "--check" => Mode::Check,
        [argument] if argument == "--print-observed" => Mode::PrintObserved,
        _ => panic!("supported arguments are --check and --print-observed"),
    };
    let generated = generate();
    match mode {
        Mode::Check => {
            check_observed_identities(&generated.observed);
            let checked_in = checked_in_words();
            if generated.words != checked_in {
                let generated_set = generated.words.iter().copied().collect::<BTreeSet<_>>();
                let checked_set = checked_in.iter().copied().collect::<BTreeSet<_>>();
                let missing = checked_set
                    .difference(&generated_set)
                    .take(32)
                    .map(|word| format!("{word:08x}"))
                    .collect::<Vec<_>>();
                let extra = generated_set
                    .difference(&checked_set)
                    .take(32)
                    .map(|word| format!("{word:08x}"))
                    .collect::<Vec<_>>();
                let first = generated
                    .words
                    .iter()
                    .zip(&checked_in)
                    .position(|(generated, checked_in)| generated != checked_in);
                panic!(
                    "decoder representative corpus is stale: generated={} checked_in={} first_mismatch={first:?} generated_word={:?} checked_word={:?} missing={missing:?} extra={extra:?}",
                    generated.words.len(),
                    checked_in.len(),
                    first.and_then(|index| generated.words.get(index)).map(|word| format!("{word:08x}")),
                    first.and_then(|index| checked_in.get(index)).map(|word| format!("{word:08x}")),
                );
            }
        }
        Mode::PrintSource => print_source(&generated.words),
        Mode::PrintObserved => print_observed(&generated.observed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_fingerprint_frames_fields() {
        let left = [ObservedIdentity {
            encoding: "AB".to_string(),
            mnemonic_identity: "M".to_string(),
            mnemonic: "C".to_string(),
        }];
        let right = [ObservedIdentity {
            encoding: "A".to_string(),
            mnemonic_identity: "M".to_string(),
            mnemonic: "BC".to_string(),
        }];
        assert_ne!(
            observed_identity_fingerprint(&left),
            observed_identity_fingerprint(&right)
        );
    }

    #[test]
    fn raw_identity_precedes_semantic_filtering() {
        let mut sweep = Sweep::default();
        retain(0x0020_1400, &mut sweep); // Exact Apple GEXIT vendor boundary.
        assert_eq!(sweep.observed.len(), 1);
        assert_eq!(sweep.forms.len(), 1);
    }

    #[test]
    #[should_panic(expected = "no mnemonic-catalog disposition")]
    fn observed_identity_requires_a_catalog_disposition() {
        check_observed_identities(&[ObservedIdentity {
            encoding: "FutureCode".to_string(),
            mnemonic_identity: "FutureMnemonic".to_string(),
            mnemonic: "FUTUREMNEMONIC".to_string(),
        }]);
    }

    #[test]
    #[should_panic(expected = "no code-catalog identity")]
    fn observed_encoding_requires_a_code_catalog_identity() {
        check_observed_identities(&[ObservedIdentity {
            encoding: "FutureCode".to_string(),
            mnemonic_identity: "Invalid".to_string(),
            mnemonic: String::new(),
        }]);
    }
}
