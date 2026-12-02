//! Differential flag semantics for the x86 `crypto` family.
//!
//! See `support/flag_differential.rs` for what is checked and why. `crypto_baseline`
//! is the generated module as it stood before CRC32's flag tail became a `flags`
//! block. CRC32 was the only program in this family that wrote flags — every
//! other template (SHA1/SHA256 message schedule and round steps, the AES-NI
//! round/key-assist wrappers) is flag-free and was left untouched.
//!
//! # This is an intended difference, not an equivalence
//!
//! CRC32 does not write flags at all. The SDM's "Flags Affected" section for
//! CRC32 reads "None", but both the hand-written stream and its `flags`-block
//! migration cleared all six status flags — so a program that must preserve
//! CF/OF/SF/ZF/AF/PF was zeroing them. The flag tail has been removed.
//!
//! As in `flag_migration_opmask_test.rs`, the baseline is deliberately **not**
//! advanced to absorb the fix: a pre-rewrite snapshot can only be frozen once,
//! and overwriting it would discard the proof that the checksum result itself is
//! unchanged. So this file asserts the *value* equivalence against the frozen
//! baseline and the flag difference explicitly.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/crypto_baseline.rs"]
mod baseline;

use architectura_core::Flag;
use harness::{current, determinate_flags, execute, flag_effects, input_vectors, Shape};

const CRC32_SHAPE: Shape = Shape {
    operands: 2,
    width: 64,
    destination: 0,
};

/// The checksum and the architectural completion are unchanged by the flag fix.
#[test]
fn crc32_value_semantics_survive_the_rewrite() {
    let observed = determinate_flags("CRC32", &baseline::CRC32);
    for vector in input_vectors(CRC32_SHAPE, 64) {
        for flags_in in [0u64, 0b11_1111, 0b01_0101] {
            let old = execute(
                "CRC32",
                &baseline::CRC32,
                CRC32_SHAPE,
                &vector,
                flags_in,
                &observed,
            );
            let new = execute(
                "CRC32",
                current("CRC32"),
                CRC32_SHAPE,
                &vector,
                flags_in,
                &observed,
            );
            assert_eq!(
                old.destination, new.destination,
                "CRC32: checksum changed on operands {vector:x?}"
            );
            assert_eq!(
                old.completion, new.completion,
                "CRC32: completion changed on operands {vector:x?}"
            );
        }
    }
}

/// And the correction itself: no status flag is written any more, whatever the
/// incoming flag state. `flags_in` includes the all-set case, so a stray write
/// of zero would show up here as a missing 1.
#[test]
fn crc32_writes_no_flags() {
    let all = [
        Flag::Carry,
        Flag::Overflow,
        Flag::Sign,
        Flag::Zero,
        Flag::AuxCarry,
        Flag::Parity,
    ];
    let before = flag_effects("CRC32", &baseline::CRC32);
    let after = flag_effects("CRC32", current("CRC32"));
    assert_ne!(
        before, after,
        "the corrected program must declare different flag effects — if it does          not, CRC32 is still clearing flags the SDM preserves"
    );
    assert!(
        after.is_empty(),
        "CRC32 must declare no flag effects at all, found {after:?}"
    );

    for vector in input_vectors(CRC32_SHAPE, 64) {
        for flags_in in [0u64, 0b11_1111, 0b01_0101] {
            let new = execute(
                "CRC32",
                current("CRC32"),
                CRC32_SHAPE,
                &vector,
                flags_in,
                &all,
            );
            assert!(
                new.written.is_empty(),
                "CRC32 affects no flags, but wrote {:?} on operands {vector:x?}",
                new.written
            );
        }
    }
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, the equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&baseline::CRC32);
    let current = std::ptr::from_ref(current("CRC32"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the harness can actually see a flag difference: perturbing
/// one program's flag set must fail the comparison.
#[test]
fn the_harness_detects_a_changed_flag_set() {
    let full = determinate_flags("CRC32", &baseline::CRC32);
    let dropped: Vec<Flag> = full.iter().copied().skip(1).collect();
    assert_ne!(
        full, dropped,
        "the determinate-flag comparison must be sensitive to a dropped flag"
    );

    let vector = vec![0x1234_5678_9abc_def0, 0];
    let all = execute("CRC32", &baseline::CRC32, CRC32_SHAPE, &vector, 0, &full);
    let fewer = execute("CRC32", &baseline::CRC32, CRC32_SHAPE, &vector, 0, &dropped);
    assert_ne!(
        all, fewer,
        "the value comparison must be sensitive to which flags it observes"
    );
}
