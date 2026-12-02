//! Differential flag-semantics equivalence for the x86 RDRAND/RDSEED family.
//!
//! See `support/flag_differential.rs` for what is checked and why.
//! `hardware_rng_baseline` is the generated module as it stood before the flag
//! tail became a `flags` block.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/hardware_rng_baseline.rs"]
mod hardware_rng_baseline;

use architectura_core::Flag;
use harness::{assert_semantics_preserved, current, determinate_flags, execute, Shape};

// RDRAND/RDSEED take no source operands: the destination is the only decoded
// operand, and the produced value is an entropy choice rather than something
// read from another operand.
const HARDWARE_RNG_SHAPE: Shape = Shape {
    operands: 1,
    width: 64,
    destination: 0,
};

#[test]
fn rdrand_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved(
        "RDRAND",
        &hardware_rng_baseline::RDRAND,
        current("RDRAND"),
        HARDWARE_RNG_SHAPE,
    );
}

#[test]
fn rdseed_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved(
        "RDSEED",
        &hardware_rng_baseline::RDSEED,
        current("RDSEED"),
        HARDWARE_RNG_SHAPE,
    );
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&hardware_rng_baseline::RDRAND);
    let current = std::ptr::from_ref(current("RDRAND"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the harness can actually see a flag difference: perturbing
/// one program's flag set must fail the comparison.
#[test]
fn the_harness_detects_a_changed_flag_set() {
    let full = determinate_flags("RDRAND", &hardware_rng_baseline::RDRAND);
    let dropped: Vec<Flag> = full.iter().copied().skip(1).collect();
    assert_ne!(
        full, dropped,
        "the determinate-flag comparison must be sensitive to a dropped flag"
    );

    let vector = vec![0x1234_5678_9abc_def0];
    let all = execute(
        "RDRAND",
        &hardware_rng_baseline::RDRAND,
        HARDWARE_RNG_SHAPE,
        &vector,
        0,
        &full,
    );
    let fewer = execute(
        "RDRAND",
        &hardware_rng_baseline::RDRAND,
        HARDWARE_RNG_SHAPE,
        &vector,
        0,
        &dropped,
    );
    assert_ne!(
        all, fewer,
        "the value comparison must be sensitive to which flags it observes"
    );
}
