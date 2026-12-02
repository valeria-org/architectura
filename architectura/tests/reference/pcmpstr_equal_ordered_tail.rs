//! Concrete-value regression for the Equal Ordered aggregation (`imm8[3:2] = 3`)
//! of the implicit-length SSE4.2 string compares.
//!
//! The SDM's IntRes1 loop is
//!
//! ```text
//! for j = 0 to UpperBound
//!     k = j
//!     for i = 0 to UpperBound - j
//!         IntRes1[j] = IntRes1[j] AND overrideIfDataInvalid(BoolRes[k][i])
//!         k++
//! ```
//!
//! so a needle element that would fall past the end of the haystack register is
//! never ANDed in: it counts as a match, and a haystack whose tail is a prefix of
//! the needle reports a partial match there. glibc's SSE4.2 `strstr` depends on
//! it. The generated programs used to treat those positions as an invalid
//! haystack element (a mismatch), which is only right *inside* the register.
//!
//! The flag harness seeds each XMM operand by rotating one 64-bit value, so the
//! inputs here are the all-ones strings: sixteen `0xFF` bytes (eight `0xFFFF`
//! words) with no null, i.e. a full needle against a full, identical haystack.
//! The SDM gives IntRes1 = all ones (every start position matches its in-range
//! prefix); the old rule matched only at position 0. With masked-negative
//! polarity (`imm8[5:4] = 3`, every haystack element valid) IntRes2 is the
//! complement, so CF is 0 under the SDM and 1 under the old rule. Only the
//! implicit-length forms are exercised: the harness draws `EAX`/`EDX` for the
//! explicit forms from a table rather than taking them as inputs.

#[path = "support/flag_differential.rs"]
mod harness;

use architectura_core::Flag;
use harness::{current, execute_vector, VectorShape};

/// Two XMM operands plus the `imm8` control byte.
const STRING_SHAPE: VectorShape = VectorShape {
    operands: 2,
    immediates: 1,
    width: 128,
};

fn flags(mnemonic: &'static str, imm8: u64) -> (Option<u64>, Option<u64>) {
    let outcome = execute_vector(
        mnemonic,
        current(mnemonic),
        STRING_SHAPE,
        &[u64::MAX, u64::MAX, imm8],
        0,
        &[Flag::Carry, Flag::Overflow],
    );
    (
        outcome.flags.get("carry").copied().flatten(),
        outcome.flags.get("overflow").copied().flatten(),
    )
}

#[test]
fn a_needle_running_past_a_full_haystack_matches_at_every_start() {
    for mnemonic in ["PCMPISTRI", "PCMPISTRM"] {
        // Bytes then words: equal ordered, masked negative.
        for imm8 in [0x3c, 0x3d] {
            assert_eq!(
                flags(mnemonic, imm8),
                (Some(0), Some(0)),
                "{mnemonic} imm8={imm8:#04x}: IntRes1 must be all ones, so the masked \
                 negation leaves IntRes2 = 0 (CF = 0, OF = 0)"
            );
        }
        // Positive polarity over the same inputs: IntRes2 = IntRes1, all ones.
        for imm8 in [0x0c, 0x0d] {
            assert_eq!(
                flags(mnemonic, imm8),
                (Some(1), Some(1)),
                "{mnemonic} imm8={imm8:#04x}: every start position matches"
            );
        }
    }
}
