//! Differential flag-semantics equivalence for the x86 LOCK BTS/BTR/BTC family.
//!
//! See `support/flag_differential.rs` for what is checked and why.
//! `atomic_bitops_baseline` is the generated module as it stood before the flag
//! tails became `flags` blocks.
//!
//! These are the `LOCK`-sensitive forms, resolved through the x86 package's
//! separate atomic dispatcher (`current_atomic`) — the ordinary `current` would
//! return the non-atomic BTS/BTR/BTC from `scalar_shifts_bitops`. Their programs
//! verify that operand 0 is a memory operand, so only `MemoryShape` drives them.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/atomic_bitops_baseline.rs"]
mod atomic_bitops_baseline;

use architectura_core::Flag;
use harness::{
    assert_flag_writes_preserved, assert_memory_semantics_preserved, current_atomic,
    execute_memory, MemoryShape,
};

const MEMORY_SHAPE: MemoryShape = MemoryShape {
    operands: 2,
    width: 64,
    // The bit index. `BT* [mem], reg` does not truncate it, so an unmasked 64-bit
    // sweep addresses memory far outside the mapped window; 6 bits covers every
    // bit position in the 64-bit operand, which is CF's whole domain.
    index_mask_bits: Some(6),
};

// These are `LOCK`-prefixed, so their flag tails sit downstream of an `AtomicRmw`
// op. The reference emitter refuses that by default — "atomic interleaving
// requires an explicit memory-model adapter" — and for four commits this file
// carried three green tests that compared baseline's failure to run against
// current's failure to run, having examined no flags at all.
//
// `ReferenceEmitterConfig::sequential_atomics` now lets the oracle execute an
// atomic read-modify-write as load, apply, store, returning the pre-operation
// value that CF is derived from. That is exact here and only here: this suite runs
// one instruction against a private environment, so nothing else can observe
// memory, and an indivisible RMW and a sequential one reach the same state. It
// models nothing about ordering, and `fence` remains a boundary.

#[test]
fn atomic_bts_memory_form_flag_semantics_survive_the_rewrite() {
    assert_memory_semantics_preserved(
        "BTS",
        &atomic_bitops_baseline::ATOMIC_BTS,
        current_atomic("BTS"),
        MEMORY_SHAPE,
    );
}

#[test]
fn atomic_btr_memory_form_flag_semantics_survive_the_rewrite() {
    assert_memory_semantics_preserved(
        "BTR",
        &atomic_bitops_baseline::ATOMIC_BTR,
        current_atomic("BTR"),
        MEMORY_SHAPE,
    );
}

#[test]
fn atomic_btc_memory_form_flag_semantics_survive_the_rewrite() {
    assert_memory_semantics_preserved(
        "BTC",
        &atomic_bitops_baseline::ATOMIC_BTC,
        current_atomic("BTC"),
        MEMORY_SHAPE,
    );
}

/// The atomic path must actually run, and must be discriminating.
///
/// `LOCK BTS`'s CF is the tested bit of the *pre-operation* memory value, so a
/// memory image whose target bit is set must disagree with one where it is clear.
/// If the sequential adapter ever regressed to returning the post-operation value
/// — BTS always sets the bit, so CF would come back constant — this fails.
#[test]
fn the_atomic_path_reads_the_pre_operation_value() {
    let observed = [Flag::Carry];
    let bit_index = 3u64;
    let clear = execute_memory(
        "BTS",
        current_atomic("BTS"),
        MEMORY_SHAPE,
        &[0, bit_index],
        0,
        0,
        &observed,
    );
    let set = execute_memory(
        "BTS",
        current_atomic("BTS"),
        MEMORY_SHAPE,
        &[0, bit_index],
        1 << bit_index,
        0,
        &observed,
    );
    assert_eq!(
        clear.flags.get("carry"),
        Some(&Some(0)),
        "CF must be 0 when the target bit was clear before the operation"
    );
    assert_eq!(
        set.flags.get("carry"),
        Some(&Some(1)),
        "CF must be 1 when the target bit was already set — reading it after the \n         set would make CF constant"
    );
}

/// And the store half happened: `BTS` must leave the bit set in memory.
#[test]
fn the_atomic_path_commits_its_store() {
    let observed = [Flag::Carry];
    let bit_index = 5u64;
    let outcome = execute_memory(
        "BTS",
        current_atomic("BTS"),
        MEMORY_SHAPE,
        &[0, bit_index],
        0,
        0,
        &observed,
    );
    let destination = outcome
        .destination
        .expect("the memory cell is this shape's destination");
    assert_eq!(
        destination & (1 << bit_index),
        1 << bit_index,
        "BTS must have written the bit back — a load-modify-store that skipped          the store would still produce the right CF and be wrong"
    );
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, every equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&atomic_bitops_baseline::ATOMIC_BTS);
    let current = std::ptr::from_ref(current_atomic("BTS"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

// The memory shape reaches only the memory-operand branch of each program's
// top-level `static if`; every program here has four branches (register index at
// 16/32/64 bits, plus the immediate-index form). Concrete execution therefore
// covers a quarter of what was rewritten. `assert_flag_writes_preserved` walks
// *into* `StaticIf` bodies, so it pins the flag-write multiset and choice count
// across all branches at once — which is what catches the one failure mode that
// neither values nor declared effects can see: a flag that quietly stops being
// written and so just keeps its prior value.
#[test]
fn atomic_bts_writes_the_same_flags_in_every_branch() {
    assert_flag_writes_preserved(
        "BTS",
        &atomic_bitops_baseline::ATOMIC_BTS,
        current_atomic("BTS"),
    );
}

#[test]
fn atomic_btr_writes_the_same_flags_in_every_branch() {
    assert_flag_writes_preserved(
        "BTR",
        &atomic_bitops_baseline::ATOMIC_BTR,
        current_atomic("BTR"),
    );
}

#[test]
fn atomic_btc_writes_the_same_flags_in_every_branch() {
    assert_flag_writes_preserved(
        "BTC",
        &atomic_bitops_baseline::ATOMIC_BTC,
        current_atomic("BTC"),
    );
}
