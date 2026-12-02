//! Differential flag-semantics equivalence for x86 `POPF` / `POPFD` / `POPFQ`.
//!
//! See `support/flag_differential.rs` for what is checked and why.
//! `flags_stack_baseline` is the generated module as it stood before the flag
//! tails became `flags` blocks.
//!
//! These have no decoded operands: they read `RegRef::StackPointer` and load the
//! flag image through it, so `StackShape` drives them rather than `MemoryShape`
//! (which supplies a decoded `[R15]` operand). The stacked value is what becomes
//! the flags, so it is swept like an operand.
//!
//! `PUSHF`/`PUSHFD`/`PUSHFQ` are absent deliberately: they read the flags and
//! store them, writing none, so they have no flag tail to migrate and nothing
//! for a flag comparison to prove.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/flags_stack_baseline.rs"]
mod flags_stack_baseline;

use harness::{assert_stack_semantics_preserved, current, StackShape};

#[test]
fn popf_flag_semantics_survive_the_rewrite() {
    assert_stack_semantics_preserved(
        "POPF",
        &flags_stack_baseline::POPF,
        current("POPF"),
        StackShape { width: 16 },
    );
}

#[test]
fn popfd_flag_semantics_survive_the_rewrite() {
    assert_stack_semantics_preserved(
        "POPFD",
        &flags_stack_baseline::POPFD,
        current("POPFD"),
        StackShape { width: 32 },
    );
}

#[test]
fn popfq_flag_semantics_survive_the_rewrite() {
    assert_stack_semantics_preserved(
        "POPFQ",
        &flags_stack_baseline::POPFQ,
        current("POPFQ"),
        StackShape { width: 64 },
    );
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&flags_stack_baseline::POPFQ);
    let current = std::ptr::from_ref(current("POPFQ"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the stack sweep is discriminating: `POPFQ` takes every flag
/// from the stacked image, so an all-zero image and an all-ones image must
/// differ. If the stack were not being read, both would come back identical and
/// the tests above would prove nothing.
#[test]
fn the_stack_sweep_distinguishes_popfq_images() {
    use architectura_core::Flag;
    use harness::execute_stack;

    const SHAPE: StackShape = StackShape { width: 64 };
    let observed = [Flag::Zero, Flag::Carry, Flag::Sign, Flag::Parity];
    let cleared = execute_stack(
        "POPFQ",
        &flags_stack_baseline::POPFQ,
        SHAPE,
        0,
        0,
        &observed,
    );
    let set = execute_stack(
        "POPFQ",
        &flags_stack_baseline::POPFQ,
        SHAPE,
        u64::MAX,
        0,
        &observed,
    );
    assert_ne!(
        cleared.flags, set.flags,
        "POPFQ must take its flags from the stacked image; identical results mean \
         the stack is not being read and every test here is vacuous"
    );
}
