//! Differential flag-semantics equivalence for the x86 scalar MUL/IMUL/DIV/IDIV
//! family.
//!
//! See `support/flag_differential.rs` for what is checked and why.
//! `integer_arithmetic_baseline` is the generated module as it stood before
//! the flag tails became `flags` blocks.
//!
//! MUL, DIV, and IDIV write the architectural accumulator pair (RAX/RDX)
//! rather than a decoded operand, so `Outcome::destination` is `None` for
//! both baseline and current on those programs; the flag comparison still
//! carries the equivalence proof. The two-operand `IMUL` form does write a
//! decoded operand, so its shape reports a real destination.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/integer_arithmetic_baseline.rs"]
mod integer_arithmetic_baseline;

use architectura_core::Flag;
use harness::{
    assert_semantics_preserved, assert_semantics_preserved_over, current, determinate_flags,
    execute, Shape,
};

/// The flags MUL/IMUL architecturally *define*: CF and OF.
///
/// SF, ZF, AF, and PF are undefined after both instructions (SDM Vol. 2A,
/// MUL/IMUL). The pre-rewrite baseline pinned them to result-derived values and
/// AF to zero, which the Asem source reproduced; that was a modelling bug and
/// the current source writes a fresh `unspecified` choice per flag instead, so
/// the equivalence check is narrowed to the two defined flags.
const MUL_DEFINED_FLAGS: [Flag; 2] = [Flag::Carry, Flag::Overflow];

const IMPLICIT_SHAPE: Shape = Shape {
    operands: 1,
    width: 64,
    destination: 0,
};

const IMUL_TWO_OPERAND_SHAPE: Shape = Shape {
    operands: 2,
    width: 64,
    destination: 0,
};

#[test]
fn mul_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved_over(
        "MUL",
        &integer_arithmetic_baseline::MUL,
        current("MUL"),
        IMPLICIT_SHAPE,
        &MUL_DEFINED_FLAGS,
    );
}

#[test]
fn imul_flag_semantics_survive_the_rewrite() {
    // `imul()`'s `static if operand_count >= 2` branch is a runtime check on
    // the decoded instruction (`BuildPred::OperandCountGe`), so a two-operand
    // shape drives the explicit-operand form; MUL/DIV/IDIV only ever decode
    // the implicit single operand and are covered by `IMPLICIT_SHAPE` above.
    assert_semantics_preserved_over(
        "IMUL",
        &integer_arithmetic_baseline::IMUL,
        current("IMUL"),
        IMUL_TWO_OPERAND_SHAPE,
        &MUL_DEFINED_FLAGS,
    );
}

// DIV/IDIV read the dividend from the implicit accumulator pair (`RAX`, plus
// `RDX` at 64-bit width) rather than from a decoded operand, and raise #DE on a
// zero divisor. Both used to make them unrunnable here: decoded operands were
// allocated from `gpr(0, _)`, which is `RAX` itself, and only operand registers
// were initialized. The harness now allocates operands from `R8` upward, seeds
// the whole GPR file at every scalar width, and treats a fault as part of the
// compared outcome rather than a harness failure — so these get the same full
// concrete check as everything else, zero divisors included.
const DIVIDE_SHAPE: Shape = Shape {
    operands: 1,
    width: 64,
    destination: 0,
};

#[test]
fn div_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved(
        "DIV",
        &integer_arithmetic_baseline::DIV,
        current("DIV"),
        DIVIDE_SHAPE,
    );
}

#[test]
fn idiv_flag_semantics_survive_the_rewrite() {
    assert_semantics_preserved(
        "IDIV",
        &integer_arithmetic_baseline::IDIV,
        current("IDIV"),
        DIVIDE_SHAPE,
    );
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&integer_arithmetic_baseline::MUL);
    let current = std::ptr::from_ref(current("MUL"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the harness can actually see a flag difference: perturbing
/// one program's flag set must fail the comparison.
#[test]
fn the_harness_detects_a_changed_flag_set() {
    let full = determinate_flags("MUL", &integer_arithmetic_baseline::MUL);
    let dropped: Vec<Flag> = full.iter().copied().skip(1).collect();
    assert_ne!(
        full, dropped,
        "the determinate-flag comparison must be sensitive to a dropped flag"
    );

    let vector = vec![0x1234_5678_9abc_def0];
    let all = execute(
        "MUL",
        &integer_arithmetic_baseline::MUL,
        IMPLICIT_SHAPE,
        &vector,
        0,
        &full,
    );
    let fewer = execute(
        "MUL",
        &integer_arithmetic_baseline::MUL,
        IMPLICIT_SHAPE,
        &vector,
        0,
        &dropped,
    );
    assert_ne!(
        all, fewer,
        "the value comparison must be sensitive to which flags it observes"
    );
}
