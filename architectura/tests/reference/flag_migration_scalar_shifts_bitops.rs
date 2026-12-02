//! Differential flag-semantics equivalence for the x86 scalar shift, rotate,
//! double-shift, and bit-test family.
//!
//! See `support/flag_differential.rs` for what is checked and why. `baseline`
//! is the generated module as it stood before the flag tails became `flags`
//! blocks.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/scalar_shifts_bitops_baseline.rs"]
mod baseline;

use architectura_core::Flag;
use harness::{assert_semantics_preserved, current, determinate_flags, execute, Shape};

const SHIFT_SHAPE: Shape = Shape {
    operands: 2,
    width: 64,
    destination: 0,
};

const DOUBLE_SHIFT_SHAPE: Shape = Shape {
    operands: 3,
    width: 64,
    destination: 0,
};

const BT_SHAPE: Shape = Shape {
    operands: 2,
    width: 64,
    destination: 0,
};

#[test]
fn shl_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("SHL", &baseline::SHL, current("SHL"), SHIFT_SHAPE);
}

#[test]
fn sal_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("SAL", &baseline::SAL, current("SAL"), SHIFT_SHAPE);
}

#[test]
fn shr_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("SHR", &baseline::SHR, current("SHR"), SHIFT_SHAPE);
}

#[test]
fn sar_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("SAR", &baseline::SAR, current("SAR"), SHIFT_SHAPE);
}

#[test]
fn narrow_logical_shift_carry_uses_the_choice_at_the_masked_width() {
    // The reference environment chooses zero for an unrestricted bit. Set
    // both endpoint bits so the final shifted-out bit would instead be one.
    for width in [8u16, 16] {
        let shape = Shape {
            operands: 2,
            width,
            destination: 0,
        };
        let source = (1u64 << (width - 1)) | 1;
        for count in [u64::from(width), u64::from(width) + 32] {
            for mnemonic in ["SHL", "SAL", "SHR"] {
                let outcome = execute(
                    mnemonic,
                    current(mnemonic),
                    shape,
                    &[source, count],
                    0,
                    &[Flag::Carry],
                );
                assert_eq!(outcome.destination, Some(0), "{mnemonic}/{width}/{count}");
                assert_eq!(
                    outcome.flags["carry"],
                    Some(0),
                    "{mnemonic}/{width}/{count}"
                );
            }
        }
    }
}

#[test]
fn shld_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("SHLD", &baseline::SHLD, current("SHLD"), DOUBLE_SHIFT_SHAPE);
}

#[test]
fn shrd_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("SHRD", &baseline::SHRD, current("SHRD"), DOUBLE_SHIFT_SHAPE);
}

#[test]
fn rol_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("ROL", &baseline::ROL, current("ROL"), SHIFT_SHAPE);
}

#[test]
fn ror_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("ROR", &baseline::ROR, current("ROR"), SHIFT_SHAPE);
}

#[test]
fn rcl_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("RCL", &baseline::RCL, current("RCL"), SHIFT_SHAPE);
}

#[test]
fn rcr_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("RCR", &baseline::RCR, current("RCR"), SHIFT_SHAPE);
}

#[test]
fn bt_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved("BT", &baseline::BT, current("BT"), BT_SHAPE);
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&baseline::SHL);
    let current = std::ptr::from_ref(current("SHL"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the harness can actually see a flag difference: perturbing
/// one program's flag set must fail the comparison.
#[test]
fn the_harness_detects_a_changed_flag_set() {
    let full = determinate_flags("SHL", &baseline::SHL);
    let dropped: Vec<Flag> = full.iter().copied().skip(1).collect();
    assert_ne!(
        full, dropped,
        "the determinate-flag comparison must be sensitive to a dropped flag"
    );

    let vector = vec![0x1234_5678_9abc_def0, 3];
    let all = execute("SHL", &baseline::SHL, SHIFT_SHAPE, &vector, 0, &full);
    let fewer = execute("SHL", &baseline::SHL, SHIFT_SHAPE, &vector, 0, &dropped);
    assert_ne!(
        all, fewer,
        "the value comparison must be sensitive to which flags it observes"
    );
}
