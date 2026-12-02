//! Differential flag-semantics equivalence for the x86 AMD TBM family.
//!
//! See `support/flag_differential.rs` for what is checked and why. `tbm_baseline`
//! is the generated module as it stood before the flag tails became `flags`
//! blocks.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/tbm_baseline.rs"]
mod tbm_baseline;

use architectura_core::Flag;
use harness::{assert_semantics_preserved_over, current, determinate_flags, execute, Shape};

const TBM_SHAPE: Shape = Shape {
    operands: 2,
    width: 64,
    destination: 0,
};

/// The flags the TBM family architecturally defines: CF, ZF, SF from the
/// operation and OF cleared. AF *and PF* are undefined (AMD APM Vol. 3).
///
/// The pre-rewrite baseline used the `logic` flag recipe, which pins PF to the
/// result's parity. That was a modelling bug; every program in this file now
/// writes PF a fresh `unspecified` choice, so PF is excluded from the value
/// comparison while the written-flag set is still compared in full.
const TBM_DEFINED_FLAGS: [Flag; 4] = [Flag::Carry, Flag::Zero, Flag::Sign, Flag::Overflow];

#[test]
fn blcfill_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "BLCFILL",
        &tbm_baseline::BLCFILL,
        current("BLCFILL"),
        TBM_SHAPE,
        &TBM_DEFINED_FLAGS,
    );
}

#[test]
fn blci_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "BLCI",
        &tbm_baseline::BLCI,
        current("BLCI"),
        TBM_SHAPE,
        &TBM_DEFINED_FLAGS,
    );
}

#[test]
fn blcic_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "BLCIC",
        &tbm_baseline::BLCIC,
        current("BLCIC"),
        TBM_SHAPE,
        &TBM_DEFINED_FLAGS,
    );
}

#[test]
fn blcmsk_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "BLCMSK",
        &tbm_baseline::BLCMSK,
        current("BLCMSK"),
        TBM_SHAPE,
        &TBM_DEFINED_FLAGS,
    );
}

#[test]
fn blcs_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "BLCS",
        &tbm_baseline::BLCS,
        current("BLCS"),
        TBM_SHAPE,
        &TBM_DEFINED_FLAGS,
    );
}

#[test]
fn blsfill_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "BLSFILL",
        &tbm_baseline::BLSFILL,
        current("BLSFILL"),
        TBM_SHAPE,
        &TBM_DEFINED_FLAGS,
    );
}

#[test]
fn blsic_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "BLSIC",
        &tbm_baseline::BLSIC,
        current("BLSIC"),
        TBM_SHAPE,
        &TBM_DEFINED_FLAGS,
    );
}

#[test]
fn t1mskc_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "T1MSKC",
        &tbm_baseline::T1MSKC,
        current("T1MSKC"),
        TBM_SHAPE,
        &TBM_DEFINED_FLAGS,
    );
}

#[test]
fn tzmsk_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "TZMSK",
        &tbm_baseline::TZMSK,
        current("TZMSK"),
        TBM_SHAPE,
        &TBM_DEFINED_FLAGS,
    );
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&tbm_baseline::BLCFILL);
    let current = std::ptr::from_ref(current("BLCFILL"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the harness can actually see a flag difference: perturbing
/// one program's flag set must fail the comparison.
#[test]
fn the_harness_detects_a_changed_flag_set() {
    let full = determinate_flags("BLCFILL", &tbm_baseline::BLCFILL);
    let dropped: Vec<Flag> = full.iter().copied().skip(1).collect();
    assert_ne!(
        full, dropped,
        "the determinate-flag comparison must be sensitive to a dropped flag"
    );

    let vector = vec![0x1234_5678_9abc_def0, 0];
    let all = execute(
        "BLCFILL",
        &tbm_baseline::BLCFILL,
        TBM_SHAPE,
        &vector,
        0,
        &full,
    );
    let fewer = execute(
        "BLCFILL",
        &tbm_baseline::BLCFILL,
        TBM_SHAPE,
        &vector,
        0,
        &dropped,
    );
    assert_ne!(
        all, fewer,
        "the value comparison must be sensitive to which flags it observes"
    );
}
