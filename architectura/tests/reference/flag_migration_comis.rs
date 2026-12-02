//! Hardware-truth flag semantics for the x86 scalar FP compares.
//!
//! See `support/flag_differential.rs` for the execution harness.
//!
//! This file used to be a *migration* guard: it pinned the current program to a
//! frozen pre-rewrite snapshot (`baselines/comis_baseline.rs`) to prove the
//! `flags`-block rewrite changed nothing. That guard did its job — the port was
//! faithful — but the snapshot it compared against carried a real bug: for the
//! unordered (NaN) case both the handwritten baseline and the early `.asem`
//! set ZF=CF=0, where Intel requires ZF=CF=PF=1 (confirmed against hardware).
//! A before/after equivalence test can only ever assert bug-for-bug parity, so
//! it would have forced the bug to stay. It is replaced here by an oracle that
//! pins the *current* program directly to Intel's documented EFLAGS results.
//!
//! These read 128-bit XMM operands and compare the scalar element, so
//! `VectorShape` drives them. They also need `HostFpEnvironment` (supplied by
//! `execute_vector`): `archsem-ref` deliberately refuses to evaluate FP, and
//! without a host hook every input produced the same non-result — an earlier
//! attempt had eight green tests that proved nothing, caught only by the
//! sensitivity guard at the bottom of this file. Keep that guard.

#[path = "support/flag_differential.rs"]
mod harness;

use architectura_core::Flag;
use harness::{current, execute_vector, Outcome, VectorShape};

const XMM_SHAPE: VectorShape = VectorShape {
    operands: 2,
    immediates: 0,
    width: 128,
};

const OBSERVED: [Flag; 3] = [Flag::Zero, Flag::Carry, Flag::Parity];

/// The element bit patterns a case sweeps: two ordered values and a NaN. `wide`
/// vs `narrow` selects the f64 vs f32 encodings so one table drives both sizes.
struct Patterns {
    one: u64,
    two: u64,
    nan: u64,
}

const F32: Patterns = Patterns {
    one: 0x3f80_0000, // 1.0f32
    two: 0x4000_0000, // 2.0f32
    nan: 0x7fc0_0000, // quiet NaN, f32
};

const F64: Patterns = Patterns {
    one: 0x3ff0_0000_0000_0000, // 1.0f64
    two: 0x4000_0000_0000_0000, // 2.0f64
    nan: 0x7ff8_0000_0000_0000, // quiet NaN, f64
};

/// COMIS/UCOMIS compare `op0` (DEST) against `op1` (SRC). Intel's EFLAGS table:
///   greater  : ZF PF CF = 0 0 0
///   less     : ZF PF CF = 0 0 1
///   equal    : ZF PF CF = 1 0 0
///   unordered: ZF PF CF = 1 1 1
fn flag(outcome: &Outcome, label: &str) -> Option<u64> {
    *outcome
        .flags
        .get(label)
        .unwrap_or_else(|| panic!("{label} was not observed"))
}

fn assert_case(name: &'static str, op0: u64, op1: u64, zf: u64, cf: u64, pf: u64, note: &str) {
    let outcome = execute_vector(name, current(name), XMM_SHAPE, &[op0, op1], 0, &OBSERVED);
    assert_eq!(
        (
            flag(&outcome, "zero"),
            flag(&outcome, "carry"),
            flag(&outcome, "parity")
        ),
        (Some(zf), Some(cf), Some(pf)),
        "{name} {note}: (ZF, CF, PF) must match Intel's ordered-compare table"
    );
}

fn assert_intel_flags(name: &'static str, p: &Patterns) {
    assert_case(name, p.two, p.one, 0, 0, 0, "greater");
    assert_case(name, p.one, p.two, 0, 1, 0, "less");
    assert_case(name, p.one, p.one, 1, 0, 0, "equal");
    // The regression this file exists for: a NaN operand is unordered, and Intel
    // sets all three of ZF, CF, PF. The ordered predicates oeq/olt return false
    // on NaN, so a naive port leaves ZF=CF=0 here.
    assert_case(name, p.nan, p.one, 1, 1, 1, "unordered (NaN dest)");
    assert_case(name, p.one, p.nan, 1, 1, 1, "unordered (NaN src)");
}

macro_rules! comis_case {
    ($test:ident, $name:literal, $patterns:expr) => {
        #[test]
        fn $test() {
            assert_intel_flags($name, &$patterns);
        }
    };
}

comis_case!(comiss_flags_match_intel, "COMISS", F32);
comis_case!(ucomiss_flags_match_intel, "UCOMISS", F32);
comis_case!(comisd_flags_match_intel, "COMISD", F64);
comis_case!(ucomisd_flags_match_intel, "UCOMISD", F64);
comis_case!(vcomiss_flags_match_intel, "VCOMISS", F32);
comis_case!(vucomiss_flags_match_intel, "VUCOMISS", F32);
comis_case!(vcomisd_flags_match_intel, "VCOMISD", F64);
comis_case!(vucomisd_flags_match_intel, "VUCOMISD", F64);

/// The guard that caught the vacuous run: comparing a value against itself must
/// produce different flags from comparing it against a larger value. If FP
/// evaluation is unavailable, both come back as the same non-result and this
/// fires — which is the only reason the earlier attempt was not shipped green.
#[test]
fn the_fp_sweep_distinguishes_comiss_inputs() {
    let one = f32::to_bits(1.0) as u64;
    let two = f32::to_bits(2.0) as u64;

    let equal = execute_vector(
        "COMISS",
        current("COMISS"),
        XMM_SHAPE,
        &[one, one],
        0,
        &OBSERVED,
    );
    let less = execute_vector(
        "COMISS",
        current("COMISS"),
        XMM_SHAPE,
        &[one, two],
        0,
        &OBSERVED,
    );
    assert_ne!(
        equal.flags, less.flags,
        "COMISS 1.0-vs-1.0 and 1.0-vs-2.0 must differ; identical flags mean FP \
         evaluation is unavailable and every case here is vacuous"
    );
}
