//! Differential flag-semantics equivalence for the x86 BMI1 ANDN instruction.
//!
//! See `support/flag_differential.rs` for what is checked and why. `baseline`
//! is the generated module as it stood before the flag tail became a `flags`
//! block.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/andn_baseline.rs"]
mod baseline;

use architectura_core::Flag;
use harness::{assert_semantics_preserved, current, determinate_flags, execute, Shape};

const SHAPE: Shape = Shape {
    operands: 3,
    width: 64,
    destination: 0,
};

#[test]
fn andn_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("ANDN", &baseline::ANDN, current("ANDN"), SHAPE);
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, the equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&baseline::ANDN);
    let current = std::ptr::from_ref(current("ANDN"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the harness can actually see a flag difference: perturbing
/// one program's flag set must fail the comparison.
#[test]
fn the_harness_detects_a_changed_flag_set() {
    let full = determinate_flags("ANDN", &baseline::ANDN);
    let dropped: Vec<Flag> = full.iter().copied().skip(1).collect();
    assert_ne!(
        full, dropped,
        "the determinate-flag comparison must be sensitive to a dropped flag"
    );

    let vector = vec![0, 0x1234_5678_9abc_def0, 0];
    let all = execute("ANDN", &baseline::ANDN, SHAPE, &vector, 0, &full);
    let fewer = execute("ANDN", &baseline::ANDN, SHAPE, &vector, 0, &dropped);
    assert_ne!(
        all, fewer,
        "the value comparison must be sensitive to which flags it observes"
    );
}
