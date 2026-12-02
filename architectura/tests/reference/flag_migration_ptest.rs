//! Differential flag-semantics equivalence for x86 `PTEST` / `VPTEST`.
//!
//! See `support/flag_differential.rs` for what is checked and why.
//! `ptest_baseline` is the generated module as it stood before the flag tails
//! became `flags` blocks.
//!
//! Both operands are vector registers, so `VectorShape` drives these rather than
//! the GPR `Shape`. Operands are filled across their full width, which matters
//! here: `PTEST` derives ZF and CF from a 128-bit AND and AND-NOT, so a rewrite
//! that accidentally read only the low limb would otherwise look equivalent.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/ptest_baseline.rs"]
mod ptest_baseline;

use harness::{assert_vector_semantics_preserved, current, VectorShape};

const XMM_SHAPE: VectorShape = VectorShape {
    operands: 2,
    immediates: 0,
    width: 128,
};

#[test]
fn ptest_flag_semantics_survive_the_rewrite() {
    assert_vector_semantics_preserved("PTEST", &ptest_baseline::PTEST, current("PTEST"), XMM_SHAPE);
}

#[test]
fn vptest_flag_semantics_survive_the_rewrite() {
    assert_vector_semantics_preserved(
        "VPTEST",
        &ptest_baseline::VPTEST,
        current("VPTEST"),
        XMM_SHAPE,
    );
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&ptest_baseline::PTEST);
    let current = std::ptr::from_ref(current("PTEST"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the vector sweep is actually discriminating: `PTEST`'s ZF is
/// `(a & b) == 0`, so it must differ between disjoint and overlapping operands.
/// Without this, a shape that silently fed identical or zero operands on every
/// iteration would make the equivalence tests above pass while proving nothing.
#[test]
fn the_vector_sweep_distinguishes_ptest_inputs() {
    use architectura_core::Flag;
    use harness::execute_vector;

    let observed = [Flag::Zero, Flag::Carry];
    let zero_and = execute_vector(
        "PTEST",
        &ptest_baseline::PTEST,
        XMM_SHAPE,
        &[0, 0],
        0,
        &observed,
    );
    let overlapping = execute_vector(
        "PTEST",
        &ptest_baseline::PTEST,
        XMM_SHAPE,
        &[u64::MAX, u64::MAX],
        0,
        &observed,
    );
    assert_ne!(
        zero_and.flags, overlapping.flags,
        "PTEST's ZF/CF must differ between all-zero and all-ones operands, or the \
         vector shape is not delivering distinct operand data"
    );
}

/// An independent architectural oracle, not a parity assertion.
///
/// Everything above compares the current program against a frozen snapshot. That
/// cannot see an error present *identically* in both — inherited, or introduced
/// before the snapshot was taken — which is exactly the failure mode that hit
/// `KTEST`, whose CF source operands were reversed in the baseline too. These
/// cases assert the SDM formulas directly.
///
/// `ptest.pdf`, Operation:
///   IF (SRC[127:0] BITWISE AND DEST[127:0] = 0) THEN ZF := 1; ELSE ZF := 0;
///   IF (SRC[127:0] BITWISE AND NOT DEST[127:0] = 0) THEN CF := 1; ELSE CF := 0;
///   AF := OF := PF := SF := 0;
/// Operand 0 is `DEST` (ModRM:reg) and operand 1 is `SRC` (ModRM:r/m).
#[test]
fn ptest_matches_the_documented_flag_formulas() {
    use architectura_core::Flag;
    use harness::execute_vector;

    let observed = [
        Flag::Zero,
        Flag::Carry,
        Flag::Sign,
        Flag::Overflow,
        Flag::AuxCarry,
        Flag::Parity,
    ];

    // (dest, src, expected ZF, expected CF, what it pins)
    let cases: &[(u64, u64, u64, u64, &str)] = &[
        (
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            1,
            1,
            "both zero",
        ),
        (
            0xffff_ffff_ffff_ffff,
            0x0000_0000_0000_0000,
            1,
            1,
            "src zero",
        ),
        (
            0x0000_0000_0000_0000,
            0xffff_ffff_ffff_ffff,
            1,
            0,
            "dest zero, src set",
        ),
        (
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0,
            1,
            "identical, all ones",
        ),
        (
            0x0f0f_0f0f_0f0f_0f0f,
            0xf0f0_f0f0_f0f0_f0f0,
            1,
            0,
            "disjoint",
        ),
        (
            0xffff_ffff_ffff_ffff,
            0x0f0f_0f0f_0f0f_0f0f,
            0,
            1,
            "src a subset of dest",
        ),
        (
            0x0f0f_0f0f_0f0f_0f0f,
            0xffff_ffff_ffff_ffff,
            0,
            0,
            "dest a subset of src",
        ),
        (
            0x00ff_00ff_00ff_00ff,
            0x0f0f_0f0f_0f0f_0f0f,
            0,
            0,
            "partial overlap",
        ),
    ];

    for &(dest, src, zf, cf, what) in cases {
        for (name, program) in [("PTEST", current("PTEST")), ("VPTEST", current("VPTEST"))] {
            let outcome = execute_vector(name, program, XMM_SHAPE, &[dest, src], 0, &observed);
            let flag = |n: &str| outcome.flags.get(n).copied().flatten();
            assert_eq!(
                flag("zero"),
                Some(zf),
                "{name} ZF for {what} (dest={dest:#018x} src={src:#018x}): \
                 ZF is (SRC AND DEST) == 0"
            );
            assert_eq!(
                flag("carry"),
                Some(cf),
                "{name} CF for {what} (dest={dest:#018x} src={src:#018x}): \
                 CF is (SRC AND NOT DEST) == 0"
            );
            for cleared in ["sign", "overflow", "aux_carry", "parity"] {
                assert_eq!(
                    flag(cleared),
                    Some(0),
                    "{name} {cleared} must be 0 for {what} — \"AF := OF := PF := SF := 0\""
                );
                assert!(
                    outcome.written.contains(cleared),
                    "{name} must *write* {cleared}, not leave it observably clear"
                );
            }
        }
    }
}
