//! Differential flag-semantics equivalence for the x86 packed string compares
//! (`PCMPESTRI`/`PCMPESTRM`/`PCMPISTRI`/`PCMPISTRM`).
//!
//! See `support/flag_differential.rs` for what is checked and why.
//! `pcmpstr_baseline` is the generated module as it stood before the flag tails
//! became `flags` blocks, with one later semantic correction applied to both
//! sides: the Equal Ordered aggregation counts needle positions past the end of
//! the haystack register as matches (SDM `for i = 0 to UpperBound - j`), so the
//! baseline's per-element invalid-haystack constant (slot 31) is the same
//! `k >= UpperBound + 1` bit the current source computes. Without it the two
//! programs differ in aggregation, not in their flag tails, and this suite would
//! be measuring the wrong thing.
//!
//! This family is the reason `VectorShape` grew an immediate operand. Every
//! program reads `imm_of_operand(2)` — the control byte selecting the source data
//! format, the aggregation operation, the polarity, and the index/mask output
//! direction — 34 times each. With no immediate supplied, every
//! `operand_imm_bit` test resolved the same way, all four programs walked one
//! degenerate path, and the flags came out constant across the whole sweep: a
//! full set of passing equivalence tests proving nothing. The control byte is
//! therefore swept like a register operand, and
//! `the_immediate_sweep_reaches_the_control_byte` below fails if it ever stops
//! being.
//!
//! The explicit-length forms additionally read their two string lengths from
//! `EAX`/`EDX`. Those two registers are *not* seeded from the vector hash like
//! the rest of the file: `PCMPESTRx` defines ZF as `|EDX| < 16 (8)` and SF as
//! the same test on EAX, and a hash lands in that window essentially never —
//! measured at zero of 96 sweep vectors, which made ZF constant-0 on both sides
//! of every differential comparison. `execute_vector` draws them from an
//! explicit table of lengths around the 16/8 saturation boundary instead, and
//! `the_length_sweep_reaches_both_zero_flag_states` below fails if that ever
//! stops covering both outcomes.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/pcmpstr_baseline.rs"]
mod pcmpstr_baseline;

use harness::{assert_vector_semantics_preserved, current, VectorShape};

/// Two XMM operands plus the `imm8` control byte.
const STRING_SHAPE: VectorShape = VectorShape {
    operands: 2,
    immediates: 1,
    width: 128,
};

macro_rules! pcmpstr_case {
    ($test:ident, $name:literal, $program:ident) => {
        #[test]
        fn $test() {
            assert_vector_semantics_preserved(
                $name,
                &pcmpstr_baseline::$program,
                current($name),
                STRING_SHAPE,
            );
        }
    };
}
pcmpstr_case!(
    pcmpestri_flag_semantics_survive_the_rewrite,
    "PCMPESTRI",
    PCMPESTRI
);
pcmpstr_case!(
    pcmpestrm_flag_semantics_survive_the_rewrite,
    "PCMPESTRM",
    PCMPESTRM
);
pcmpstr_case!(
    pcmpistri_flag_semantics_survive_the_rewrite,
    "PCMPISTRI",
    PCMPISTRI
);
pcmpstr_case!(
    pcmpistrm_flag_semantics_survive_the_rewrite,
    "PCMPISTRM",
    PCMPISTRM
);

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&pcmpstr_baseline::PCMPISTRI);
    let current = std::ptr::from_ref(current("PCMPISTRI"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// The immediate really reaches `imm_of_operand(2)`.
///
/// Bit 0 of the control byte selects 8-bit versus 16-bit elements, which changes
/// the width of the comparison grid and so the aggregated result: two control
/// bytes differing only in that bit must not produce the same flags over the same
/// operands. If this fails, the immediate operand is not being decoded and the
/// equivalence tests above are comparing two walks of the same dead branch.
#[test]
fn the_immediate_sweep_reaches_the_control_byte() {
    use architectura_core::Flag;
    use harness::execute_vector;

    let observed = [
        Flag::Carry,
        Flag::Zero,
        Flag::Sign,
        Flag::Overflow,
        Flag::AuxCarry,
        Flag::Parity,
    ];
    let operands = 0x0f0f_0f0f_00ff_00ffu64;
    let bytes = execute_vector(
        "PCMPISTRI",
        &pcmpstr_baseline::PCMPISTRI,
        STRING_SHAPE,
        &[operands, !operands, 0x00],
        0,
        &observed,
    );
    let words = execute_vector(
        "PCMPISTRI",
        &pcmpstr_baseline::PCMPISTRI,
        STRING_SHAPE,
        &[operands, !operands, 0x01],
        0,
        &observed,
    );
    assert_ne!(
        bytes.flags, words.flags,
        "control bytes 0x00 and 0x01 select different element widths, so their \
         flags must differ — the imm8 operand is not reaching the program"
    );
}

/// The explicit-length guard, and the reason the GPR seeding is a table rather
/// than a hash.
///
/// `pcmpestri.pdf`: "ZFlag — Set if absolute-value of EDX is < 16 (8), reset
/// otherwise." ZF for these two mnemonics is a function of the length register
/// alone, so if the sweep never puts `|EDX|` below the saturation boundary the
/// flag is constant across every vector and the equivalence assertions above
/// compare a zero against a zero. That was the state of this file: zero of 96
/// vectors reached the region, and hard-wiring ZF to 0 in the current program
/// left the whole suite green.
#[test]
fn the_length_sweep_reaches_both_zero_flag_states() {
    use architectura_core::Flag;
    use harness::execute_vector;

    let observed = [Flag::Zero, Flag::Sign];
    // imm8 = 0x01 selects word elements, so the saturation boundary is 8.
    let mut seen = std::collections::BTreeSet::new();
    for vector in harness::input_vectors(
        harness::Shape {
            operands: 3,
            width: 64,
            destination: 0,
        },
        96,
    ) {
        let outcome = execute_vector(
            "PCMPESTRI",
            &pcmpstr_baseline::PCMPESTRI,
            STRING_SHAPE,
            &[vector[0], vector[1], vector[2] & 0xff],
            0,
            &observed,
        );
        if let Some(Some(zf)) = outcome.flags.get("zero").copied() {
            seen.insert(zf);
        }
    }
    assert_eq!(
        seen.len(),
        2,
        "the length sweep must produce both ZF=0 and ZF=1; it reached only {seen:?}, \
         so ZF is being compared against itself"
    );
}

/// And a guard that the operand sweep discriminates, independently of the
/// immediate: ZF is "the second string contains a null element", so equal control
/// bytes over an all-zero versus an all-ones operand pair must disagree.
#[test]
fn the_vector_sweep_distinguishes_string_operands() {
    use architectura_core::Flag;
    use harness::execute_vector;

    let observed = [Flag::Carry, Flag::Zero, Flag::Sign];
    let empty = execute_vector(
        "PCMPISTRI",
        &pcmpstr_baseline::PCMPISTRI,
        STRING_SHAPE,
        &[0, 0, 0x0c],
        0,
        &observed,
    );
    let full = execute_vector(
        "PCMPISTRI",
        &pcmpstr_baseline::PCMPISTRI,
        STRING_SHAPE,
        &[u64::MAX, u64::MAX, 0x0c],
        0,
        &observed,
    );
    assert_ne!(
        empty.flags, full.flags,
        "PCMPISTRI's ZF/SF report null elements in each string, so all-zero and \
         all-ones operands must differ, or the vector shape is not delivering \
         distinct operand data"
    );
}
