//! Differential flag-semantics equivalence for the x86 BMI1 bit-extraction
//! family (BEXTR, BZHI).
//!
//! See `support/flag_differential.rs` for what is checked and why.
//! `baseline` is the generated module as it stood before the flag tails
//! became `flags` blocks.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/bit_extract_baseline.rs"]
mod baseline;

use architectura_core::Flag;
use harness::{assert_semantics_preserved, assert_semantics_preserved_over, current, Shape};

const SHAPE: Shape = Shape {
    operands: 3,
    width: 64,
    destination: 0,
};

#[test]
fn bextr_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("BEXTR", &baseline::BEXTR, current("BEXTR"), SHAPE);
}

/// The flags BZHI architecturally defines: ZF, CF, SF are set from the result
/// and OF is cleared. AF *and PF* are undefined (SDM Vol. 2A, BZHI).
///
/// The pre-rewrite baseline used the `logic` flag recipe, which pins PF to the
/// result's parity. That was a modelling bug; the current source writes PF a
/// fresh `unspecified` choice, so PF is excluded from the comparison here.
const BZHI_DEFINED_FLAGS: [Flag; 4] = [Flag::Carry, Flag::Zero, Flag::Sign, Flag::Overflow];

#[test]
fn bzhi_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "BZHI",
        &baseline::BZHI,
        current("BZHI"),
        SHAPE,
        &BZHI_DEFINED_FLAGS,
    );
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&baseline::BEXTR);
    let current = std::ptr::from_ref(current("BEXTR"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}
