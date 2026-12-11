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

use architectura::x86::regmap;
use architectura_core::{Flag, SemProgram};
use harness::{
    assert_semantics_preserved_over, current, determinate_flags, execute, execute_with_registers,
    flag_effects, input_vectors, Shape,
};

/// The flags MUL/IMUL architecturally *define*: CF and OF.
///
/// SF, ZF, AF, and PF are undefined after both instructions (SDM Vol. 2A,
/// MUL/IMUL). The pre-rewrite baseline pinned them to result-derived values and
/// AF to zero, which the Asem source reproduced; that was a modelling bug. The
/// current source makes them a machine-profile choice (`MUL_IMUL_STATUS_FLAGS`)
/// whose generic profile writes a fresh `unspecified` choice per flag, so the
/// equivalence check is narrowed to the two defined flags.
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

/// Every status flag, as `flag_effects` labels them.
const ALL_STATUS_FLAGS: [&str; 6] = ["aux_carry", "carry", "overflow", "parity", "sign", "zero"];

/// DIV/IDIV define none of the six status flags: "The CF, OF, SF, ZF, AF, and
/// PF flags are undefined" (SDM Vol. 2A, DIV/IDIV). The baseline wrote a fresh
/// `unspecified` choice to each of them in every form. The audited source keeps
/// that as the generic machine profile and adds two measured ones —
/// `DIV_PRESERVES_STATUS` leaves all six alone, `DIV_ZEN_STATUS` writes the
/// Zen pattern — so the six writes are now guarded by the profile choice. That
/// is a deliberate change of certainty, from form-dependent to conditional, and
/// is asserted as one; nothing else about the clobber may change.
///
/// No flag value is compared: none is defined. What is compared on every input
/// is whether it faults (#DE) and, under the generic profile the reference
/// oracle selects, that all six flags are still written.
fn assert_divide_flags_stay_undefined(
    name: &'static str,
    baseline: &'static SemProgram,
    current: &'static SemProgram,
) {
    let before = flag_effects(name, baseline);
    let after = flag_effects(name, current);
    for (side, effects, certainty) in [
        ("baseline", &before, "Write/FormDependent"),
        ("current", &after, "Write/Conditional"),
    ] {
        assert_eq!(
            effects.keys().copied().collect::<Vec<_>>(),
            ALL_STATUS_FLAGS,
            "{name}: the {side} program must clobber exactly the six status flags"
        );
        for label in ALL_STATUS_FLAGS {
            assert_eq!(
                effects[label],
                [certainty],
                "{name}: {side} declared effect on {label}"
            );
        }
    }
    assert_eq!(
        determinate_flags(name, baseline),
        determinate_flags(name, current),
        "{name}: the profile choice must not change which flags are written"
    );

    // The harness hashes `RDX:RAX` from the divisor, which makes nearly every
    // signed quotient overflow; the dividend is therefore also swept over
    // explicit `(RDX, RAX)` pairs around both signs and the overflow boundary.
    let accumulator = [regmap::gpr(regmap::RDX, 64), regmap::gpr(regmap::RAX, 64)];
    let dividends: [Option<(u64, u64)>; 7] = [
        None,
        Some((0, 0)),
        Some((0, 1)),
        Some((0, i64::MAX as u64)),
        Some((u64::MAX, u64::MAX)),
        Some((u64::MAX, 1 << 63)),
        Some((1, 0)),
    ];
    let (mut faulted, mut completed) = (0, 0);
    for vector in input_vectors(DIVIDE_SHAPE, 96) {
        for dividend in dividends {
            let registers: Vec<_> = dividend
                .map(|(high, low)| vec![(accumulator[0], high), (accumulator[1], low)])
                .unwrap_or_default();
            for flags_in in [0u64, 0b11_1111, 0b01_0101] {
                let run = |program| {
                    execute_with_registers(
                        name,
                        program,
                        DIVIDE_SHAPE,
                        &vector,
                        &registers,
                        flags_in,
                        &[],
                    )
                };
                let (before, after) = (run(baseline), run(current));
                assert_eq!(
                    before, after,
                    "{name}: divisor {vector:x?}, dividend {dividend:x?}, incoming flags \
                     {flags_in:#08b} fault or clobber flags differently after the rewrite"
                );
                // #DE leaves through an architectural exit; a completed division
                // falls through.
                if after.completion.starts_with("ArchitecturalExit") {
                    faulted += 1;
                } else {
                    assert_eq!(
                        after.written.iter().copied().collect::<Vec<_>>(),
                        ALL_STATUS_FLAGS,
                        "{name}: the generic profile must clobber all six flags on \
                         divisor {vector:x?}, dividend {dividend:x?}"
                    );
                    completed += 1;
                }
            }
        }
    }
    // Both halves must be exercised, or the comparison above is vacuous.
    assert!(faulted > 0, "{name}: no input raised #DE");
    assert!(completed > 0, "{name}: no input completed the division");
}

#[test]
fn div_flag_semantics_survive_the_rewrite() {
    assert_divide_flags_stay_undefined("DIV", &integer_arithmetic_baseline::DIV, current("DIV"));
}

#[test]
fn idiv_flag_semantics_survive_the_rewrite() {
    assert_divide_flags_stay_undefined("IDIV", &integer_arithmetic_baseline::IDIV, current("IDIV"));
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
