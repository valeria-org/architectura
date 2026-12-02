//! Differential flag-semantics equivalence for the scalar x86 bit-count family.
//!
//! See `support/flag_differential.rs` for what is checked and why.
//! `bit_count_baseline` is the generated module as it stood before the flag
//! tails became `flags` blocks.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/bit_count_baseline.rs"]
mod bit_count_baseline;

use architectura_core::Flag;
use harness::{assert_semantics_preserved, current, determinate_flags, execute, Shape};

const BIT_COUNT_SHAPE: Shape = Shape {
    operands: 2,
    width: 64,
    destination: 0,
};

#[test]
fn tzcnt_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved(
        "TZCNT",
        &bit_count_baseline::TZCNT,
        current("TZCNT"),
        BIT_COUNT_SHAPE,
    );
}

#[test]
fn lzcnt_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved(
        "LZCNT",
        &bit_count_baseline::LZCNT,
        current("LZCNT"),
        BIT_COUNT_SHAPE,
    );
}

#[test]
fn popcnt_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved(
        "POPCNT",
        &bit_count_baseline::POPCNT,
        current("POPCNT"),
        BIT_COUNT_SHAPE,
    );
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&bit_count_baseline::TZCNT);
    let current = std::ptr::from_ref(current("TZCNT"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the harness can actually see a flag difference: perturbing
/// one program's flag set must fail the comparison.
#[test]
fn the_harness_detects_a_changed_flag_set() {
    let full = determinate_flags("TZCNT", &bit_count_baseline::TZCNT);
    let dropped: Vec<Flag> = full.iter().copied().skip(1).collect();
    assert_ne!(
        full, dropped,
        "the determinate-flag comparison must be sensitive to a dropped flag"
    );

    let vector = vec![0x1234_5678_9abc_def0, 0];
    let all = execute(
        "TZCNT",
        &bit_count_baseline::TZCNT,
        BIT_COUNT_SHAPE,
        &vector,
        0,
        &full,
    );
    let fewer = execute(
        "TZCNT",
        &bit_count_baseline::TZCNT,
        BIT_COUNT_SHAPE,
        &vector,
        0,
        &dropped,
    );
    assert_ne!(
        all, fewer,
        "the value comparison must be sensitive to which flags it observes"
    );
}
