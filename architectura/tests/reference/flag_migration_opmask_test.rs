//! Differential flag semantics for AVX-512 `KORTEST` / `KTEST`.
//!
//! See `support/flag_differential.rs` for what is checked and why.
//! `opmask_test_baseline` is the generated module as it stood before the flag
//! tails became `flags` blocks.
//!
//! These take **opmask** operands, which live in a separate register bank from
//! the vector file (`regmap::K_BASE` vs `regmap::VEC_BASE`). Driving them with
//! `VectorShape` would address XMM cells while the program read K registers, so
//! both programs would do nothing and compare equal. `OpmaskShape` exists for
//! exactly that reason.
//!
//! # This family is not an equivalence, by design
//!
//! Every other family here asserts that current == baseline. This one asserts a
//! *specific, intended difference*, because the semantics were corrected: the SDM
//! says of both instructions that "the OF, SF, AF, and PF flags are set to 0", and
//! neither the hand-written stream nor its first `flags` migration wrote those
//! four at all. The migration used `rest <- preserve` precisely to reproduce the
//! old stream — faithfully reproducing a bug, since a preserved flag keeps a stale
//! value where the architecture zeroes it. `PTEST` in `ptest.asem` has always
//! cleared them, which is what made the inconsistency visible.
//!
//! The baseline is deliberately **not** advanced to absorb the fix. A pre-rewrite
//! snapshot can only be frozen once, and overwriting it here would silently
//! discard the proof that the `flags`-block migration preserved the flags the
//! correction does not touch. So the assertions below keep that proof and state
//! each difference explicitly instead.
//!
//! # A second, separate correction: KTEST's CF
//!
//! `KTEST` additionally had its CF source operands reversed. The SDM computes
//! `TEMP := SRC2 AND NOT SRC1; CF := (TEMP == 0)`, but the program spelled it
//! `andnot(src1, src2)`, i.e. `SRC1 AND NOT SRC2` — the complement of the
//! intended set. So for `KTEST` CF is *also* deliberately different from the
//! baseline, and is checked against the SDM formula directly rather than against
//! the frozen snapshot. `KORTEST` derives CF from `SRC1 OR SRC2`, which is
//! symmetric, so its CF is unaffected and still checked for equivalence.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/opmask_test_baseline.rs"]
mod opmask_test_baseline;

use architectura_core::{Flag, SemProgram};
use harness::{current, execute_opmask, flag_effects, input_vectors, OpmaskShape, Shape};

/// The four flags this family now clears and previously left untouched.
const NEWLY_CLEARED: [(&str, Flag); 4] = [
    ("overflow", Flag::Overflow),
    ("sign", Flag::Sign),
    ("aux_carry", Flag::AuxCarry),
    ("parity", Flag::Parity),
];

/// How CF is checked for a given instruction.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CarryCheck {
    /// KORTEST: CF is symmetric in its operands and was not corrected, so it must
    /// still match the frozen pre-rewrite snapshot exactly.
    MatchesBaseline,
    /// KTEST: CF was corrected from `SRC1 AND NOT SRC2` to the SDM's
    /// `SRC2 AND NOT SRC1`, so it is checked against the architecture instead.
    SdmKtest,
}

/// ZF must be bit-identical to the pre-rewrite program, CF per `carry`, and the
/// other four must be written as zero on every input.
fn assert_results_preserved_and_the_rest_cleared(
    name: &'static str,
    baseline: &'static SemProgram,
    current_program: &'static SemProgram,
    shape: OpmaskShape,
    carry: CarryCheck,
) {
    // The declared effects *must* differ, and only in the expected direction: four
    // flags gaining an effect the baseline did not have. If they agree, the
    // correction did not land.
    let before = flag_effects(name, baseline);
    let after = flag_effects(name, current_program);
    assert_ne!(
        before, after,
        "{name}: the corrected program must declare different flag effects — if it          does not, OF/SF/AF/PF are still not being written"
    );
    for (label, _) in NEWLY_CLEARED {
        assert!(
            after.contains_key(label),
            "{name}: {label} must now have a declared effect"
        );
    }
    assert_eq!(
        before.get("zero"),
        after.get("zero"),
        "{name}: ZF's declared effect must not have changed"
    );
    if carry == CarryCheck::MatchesBaseline {
        assert_eq!(
            before.get("carry"),
            after.get("carry"),
            "{name}: CF's declared effect must not have changed"
        );
    }

    let results = [Flag::Zero, Flag::Carry];
    let all: Vec<Flag> = results
        .iter()
        .copied()
        .chain(NEWLY_CLEARED.iter().map(|(_, flag)| *flag))
        .collect();
    let register_shape = Shape {
        operands: shape.operands,
        width: 64,
        destination: 0,
    };
    for vector in input_vectors(register_shape, 64) {
        for flags_in in [0u64, 0b11_1111, 0b01_0101] {
            let old = execute_opmask(name, baseline, shape, &vector, flags_in, &results);
            let new = execute_opmask(name, current_program, shape, &vector, flags_in, &all);

            // ZF is the equivalence half: unchanged by either correction.
            assert_eq!(
                old.flags.get("zero"),
                new.flags.get("zero"),
                "{name}: zero changed on operands {vector:x?} with incoming                      flags {flags_in:#08b} — the correction must not touch it"
            );
            match carry {
                CarryCheck::MatchesBaseline => assert_eq!(
                    old.flags.get("carry"),
                    new.flags.get("carry"),
                    "{name}: carry changed on operands {vector:x?} with incoming                      flags {flags_in:#08b} — the correction must not touch it"
                ),
                CarryCheck::SdmKtest => {
                    // SDM: TEMP := SRC2 AND NOT SRC1; CF := (TEMP == 0).
                    let bits = shape.width;
                    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                    let src1 = vector[0] & mask;
                    let src2 = vector[1] & mask;
                    let expected = u64::from((src2 & !src1) & mask == 0);
                    assert_eq!(
                        new.flags.get("carry"),
                        Some(&Some(expected)),
                        "{name}: CF must be ((NOT SRC1) AND SRC2) == 0 on operands                          {vector:x?}"
                    );
                }
            }
            // And the correction half: cleared, and actually written, whatever they
            // held on entry. `flags_in` includes cases where all six start set, so
            // a `preserve` would show up here as a 1.
            for (label, _) in NEWLY_CLEARED {
                assert_eq!(
                    new.flags.get(label),
                    Some(&Some(0)),
                    "{name}: {label} must be cleared on operands {vector:x?} with                      incoming flags {flags_in:#08b}"
                );
                assert!(
                    new.written.contains(label),
                    "{name}: {label} must be *written*, not merely observed as zero                      — a preserved flag that happened to be clear is the bug this                      correction fixes"
                );
                assert!(
                    !old.written.contains(label),
                    "{name}: the baseline was supposed to leave {label} unwritten;                      if it wrote it, this whole file's premise is wrong"
                );
            }
        }
    }
}

#[test]
fn kortestb_results_are_preserved_and_the_rest_cleared() {
    assert_results_preserved_and_the_rest_cleared(
        "KORTESTB",
        &opmask_test_baseline::KORTESTB,
        current("KORTESTB"),
        OpmaskShape {
            operands: 2,
            width: 8,
        },
        CarryCheck::MatchesBaseline,
    );
}

#[test]
fn kortestw_results_are_preserved_and_the_rest_cleared() {
    assert_results_preserved_and_the_rest_cleared(
        "KORTESTW",
        &opmask_test_baseline::KORTESTW,
        current("KORTESTW"),
        OpmaskShape {
            operands: 2,
            width: 16,
        },
        CarryCheck::MatchesBaseline,
    );
}

#[test]
fn kortestd_results_are_preserved_and_the_rest_cleared() {
    assert_results_preserved_and_the_rest_cleared(
        "KORTESTD",
        &opmask_test_baseline::KORTESTD,
        current("KORTESTD"),
        OpmaskShape {
            operands: 2,
            width: 32,
        },
        CarryCheck::MatchesBaseline,
    );
}

#[test]
fn kortestq_results_are_preserved_and_the_rest_cleared() {
    assert_results_preserved_and_the_rest_cleared(
        "KORTESTQ",
        &opmask_test_baseline::KORTESTQ,
        current("KORTESTQ"),
        OpmaskShape {
            operands: 2,
            width: 64,
        },
        CarryCheck::MatchesBaseline,
    );
}

#[test]
fn ktestb_results_are_preserved_and_the_rest_cleared() {
    assert_results_preserved_and_the_rest_cleared(
        "KTESTB",
        &opmask_test_baseline::KTESTB,
        current("KTESTB"),
        OpmaskShape {
            operands: 2,
            width: 8,
        },
        CarryCheck::SdmKtest,
    );
}

#[test]
fn ktestw_results_are_preserved_and_the_rest_cleared() {
    assert_results_preserved_and_the_rest_cleared(
        "KTESTW",
        &opmask_test_baseline::KTESTW,
        current("KTESTW"),
        OpmaskShape {
            operands: 2,
            width: 16,
        },
        CarryCheck::SdmKtest,
    );
}

#[test]
fn ktestd_results_are_preserved_and_the_rest_cleared() {
    assert_results_preserved_and_the_rest_cleared(
        "KTESTD",
        &opmask_test_baseline::KTESTD,
        current("KTESTD"),
        OpmaskShape {
            operands: 2,
            width: 32,
        },
        CarryCheck::SdmKtest,
    );
}

#[test]
fn ktestq_results_are_preserved_and_the_rest_cleared() {
    assert_results_preserved_and_the_rest_cleared(
        "KTESTQ",
        &opmask_test_baseline::KTESTQ,
        current("KTESTQ"),
        OpmaskShape {
            operands: 2,
            width: 64,
        },
        CarryCheck::SdmKtest,
    );
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&opmask_test_baseline::KORTESTW);
    let current = std::ptr::from_ref(current("KORTESTW"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the opmask sweep is discriminating: `KORTESTW`'s ZF is
/// "the OR of both masks is zero" and CF is "it is all-ones", so those two cases
/// must produce different flags. If they did not, the shape would be addressing
/// the wrong register bank and every test above would be vacuous.
#[test]
fn the_opmask_sweep_distinguishes_kortest_inputs() {
    use architectura_core::Flag;
    use harness::execute_opmask;

    const SHAPE: OpmaskShape = OpmaskShape {
        operands: 2,
        width: 16,
    };
    let observed = [Flag::Zero, Flag::Carry];
    let empty = execute_opmask(
        "KORTESTW",
        &opmask_test_baseline::KORTESTW,
        SHAPE,
        &[0, 0],
        0,
        &observed,
    );
    let full = execute_opmask(
        "KORTESTW",
        &opmask_test_baseline::KORTESTW,
        SHAPE,
        &[0xffff, 0xffff],
        0,
        &observed,
    );
    assert_ne!(
        empty.flags, full.flags,
        "KORTESTW's ZF/CF must differ between all-zero and all-ones masks, or the          opmask shape is not reaching the K register bank"
    );
}
