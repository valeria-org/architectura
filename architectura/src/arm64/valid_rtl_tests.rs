//! A successful checked lift must produce valid RTL.
//!
//! The AArch64 counterpart of `archsem-ir/tests/lift_produces_valid_rtl.rs`.
//! It sweeps every checked-in decoder-form representative and, because one
//! representative per form hides the variants that select widths, also each
//! one with the Q bit (30) and the two size bits (22, 23) flipped. farm64
//! names the 128-bit physical `V` register even for a 64-bit (Q=0)
//! arrangement, so a program that computes at the active width and writes the
//! physical destination without the architected upper-half clearing produces a
//! width-mismatched write, which is exactly what `Fragment::validate` rejects.

use std::collections::BTreeMap;

use crate::ir::RtlEmitter;
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, ResourceLimits,
};

use crate::arm64::decode::{sem_index, Farm64Decoder};
use crate::arm64::decoder_contract_words::DECODER_CONTRACT_WORDS;
use crate::arm64::{A64, ARM64_MANIFEST, ARM64_SEMANTICS};

fn context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len())
                .map(|id| DecodeFeature(u16::try_from(id).expect("small manifest"))),
            &ResourceLimits::STANDARD,
        )
        .expect("every manifest extension is a valid feature"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("A64 is a valid decode context")
}

fn variants(word: u32) -> impl Iterator<Item = u32> {
    (0..8u32).map(move |bits| {
        let mut variant = word;
        if bits & 1 != 0 {
            variant ^= 1 << 30;
        }
        if bits & 2 != 0 {
            variant ^= 1 << 22;
        }
        if bits & 4 != 0 {
            variant ^= 1 << 23;
        }
        variant
    })
}

/// Semantic row -> (count, one example) of every lift that produced invalid
/// RTL.
fn invalid_lifts(fixed_v_only: bool) -> BTreeMap<String, (usize, String)> {
    let context = context();
    let mut invalid = BTreeMap::<String, (usize, String)>::new();
    let mut seen = std::collections::BTreeSet::new();
    for &word in DECODER_CONTRACT_WORDS {
        for word in variants(word) {
            if !seen.insert(word) {
                continue;
            }
            let Ok(outcome) = Farm64Decoder.decode(&word.to_le_bytes(), 0x1000, &context) else {
                continue;
            };
            let insn = outcome.instruction;
            if fixed_v_only {
                let operands = (0..insn.operand_count())
                    .map(|i| insn.operand(i))
                    .collect::<Vec<_>>();
                let registers = operands
                    .iter()
                    .flat_map(|op| match op {
                        architectura_core::OperandView::Register(r) => std::slice::from_ref(r),
                        architectura_core::OperandView::MultiReg(rs) => rs.as_slice(),
                        _ => &[],
                    })
                    .collect::<Vec<_>>();
                if !registers.iter().any(|r| {
                    r.id.cid >= crate::arm64::regmap::VEC_BASE
                        && r.id.cid < crate::arm64::regmap::VEC_BASE + 32
                        && r.bits <= 128
                }) || registers.iter().any(|r| r.bits > 128)
                {
                    continue;
                }
            }
            let Some(index) = sem_index(insn.instruction()) else {
                continue;
            };
            let Some(entry) = ARM64_SEMANTICS.get(usize::from(index.get())) else {
                continue;
            };
            let mut emitter = RtlEmitter::new();
            let mut state = NoState;
            let mut lift = LiftCtx {
                emitter: &mut emitter,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile: crate::arm64::profile_of(A64).expect("A64 has a profile"),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            let Ok(control) =
                crate::arm64::lift_with_limits(&mut lift, &insn, entry, &ResourceLimits::STANDARD)
            else {
                continue;
            };
            if let Err(error) = emitter.finish(control).validate() {
                let slot = invalid
                    .entry(entry.mnemonic.to_string())
                    .or_insert_with(|| {
                        (
                            0,
                            format!(
                                "{word:#010x} [{:?} program={} entry_program={}]: {error:?}",
                                entry.pattern,
                                crate::arm64::programs::program_for(entry.mnemonic).is_some(),
                                entry.program.is_some()
                            ),
                        )
                    });
                slot.0 += 1;
            }
        }
    }
    invalid
}

#[test]
fn every_swept_encoding_lifts_to_valid_rtl() {
    let invalid = invalid_lifts(false);
    assert!(
        invalid.is_empty(),
        "{} semantic rows lifted to invalid RTL:\n  {}",
        invalid.len(),
        invalid
            .iter()
            .map(|(row, (count, example))| format!("{row} ({count}x) e.g. {example}"))
            .collect::<Vec<_>>()
            .join("\n  ")
    );
}

#[test]
fn fixed_v_forms_lift_after_shared_storage_parent_update() {
    let invalid = invalid_lifts(true);
    assert!(invalid.is_empty(), "fixed V view regressions: {invalid:#?}");
}

#[test]
fn sme_luti6_table_and_vector_forms_lift_with_captured_group_views() {
    let context = context();
    for word in [
        0xc120fc00u32,
        0xc160fc00,
        0xc13ffff3,
        0xc120f400,
        0xc17ff7fc,
        0xc0c84000,
        0xc0c843ff,
        0xc08a0000,
        0xc09a0393,
    ] {
        let insn = Farm64Decoder
            .decode(&word.to_le_bytes(), 0x1000, &context)
            .unwrap()
            .instruction;
        let index = sem_index(insn.instruction()).unwrap();
        let entry = &ARM64_SEMANTICS[usize::from(index.get())];
        let mut emitter = RtlEmitter::new();
        let mut state = NoState;
        let mut lift = LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: crate::arm64::profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        let control =
            crate::arm64::lift_with_limits(&mut lift, &insn, entry, &ResourceLimits::STANDARD)
                .unwrap_or_else(|error| panic!("{word:08x}: {error}"));
        emitter
            .finish(control)
            .validate()
            .unwrap_or_else(|error| panic!("{word:08x}: {error:?}"));
    }
}
