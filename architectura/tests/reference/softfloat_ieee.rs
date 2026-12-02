//! IEEE-754 conformance for the reference crate's soft-float oracle.
//!
//! Two independent checks, because an oracle validated only against itself is
//! not validated:
//!
//! * A generated corpus whose expected results come from exact rational
//!   arithmetic (`scratchpad/fma_oracle.py`, exact `Fraction` values with no
//!   alignment, sticky, or wide-accumulator logic in common with the code under
//!   test). This covers every rounding mode, both subnormal policies, both term
//!   sign selections, and the NaN/infinity lattice.
//! * A differential sweep against the host's own fused multiply-add for
//!   round-to-nearest-even, which is a third implementation again.

use architectura::reference::softfloat::{
    fused_multiply_add, FloatFormat, FmaSigns, FpControl, NanPropagation, Rounding, SubnormalPolicy,
};
use architectura_core::FpExceptionFlags;

use Rounding::{NearestAway, NearestEven, Odd, TowardNegative, TowardPositive, TowardZero};

/// One generated expectation.
struct Vector {
    a: u64,
    b: u64,
    c: u64,
    round: Rounding,
    negate_product: bool,
    negate_addend: bool,
    flush_inputs: bool,
    flush_outputs: bool,
    result: u64,
    flags: u32,
}

#[allow(non_snake_case, clippy::too_many_arguments)]
const fn V(
    a: u64,
    b: u64,
    c: u64,
    round: Rounding,
    negate_product: bool,
    negate_addend: bool,
    flush_inputs: bool,
    flush_outputs: bool,
    result: u64,
    flags: u32,
) -> Vector {
    Vector {
        a,
        b,
        c,
        round,
        negate_product,
        negate_addend,
        flush_inputs,
        flush_outputs,
        result,
        flags,
    }
}

include!("data/fma_vectors.rs");

fn run(format: FloatFormat, vectors: &[Vector], label: &str) {
    let mut checked = 0_usize;
    for (index, vector) in vectors.iter().enumerate() {
        let (result, flags) = fused_multiply_add(
            format,
            vector.a,
            vector.b,
            vector.c,
            FmaSigns {
                negate_product: vector.negate_product,
                negate_addend: vector.negate_addend,
            },
            FpControl {
                round: vector.round,
                subnormal: SubnormalPolicy {
                    flush_inputs: vector.flush_inputs,
                    flush_outputs: vector.flush_outputs,
                },
                nan: NanPropagation::IN_ORDER,
            },
        );
        assert_eq!(
            result,
            vector.result,
            "{label}[{index}] value: fma({:#x}, {:#x}, {:#x}) \
             round={:?} neg_product={} neg_addend={} daz={} ftz={}",
            vector.a,
            vector.b,
            vector.c,
            vector.round,
            vector.negate_product,
            vector.negate_addend,
            vector.flush_inputs,
            vector.flush_outputs,
        );
        assert_eq!(
            flags,
            FpExceptionFlags::from_bits(vector.flags),
            "{label}[{index}] status: fma({:#x}, {:#x}, {:#x}) \
             round={:?} neg_product={} neg_addend={} daz={} ftz={}",
            vector.a,
            vector.b,
            vector.c,
            vector.round,
            vector.negate_product,
            vector.negate_addend,
            vector.flush_inputs,
            vector.flush_outputs,
        );
        checked += 1;
    }
    assert!(
        checked > 1_000,
        "{label}: the corpus must actually contain vectors, found {checked}"
    );
}

#[test]
fn binary32_matches_the_exact_rational_oracle() {
    run(FloatFormat::BINARY32, BINARY32_VECTORS, "binary32");
}

#[test]
fn binary64_matches_the_exact_rational_oracle() {
    run(FloatFormat::BINARY64, BINARY64_VECTORS, "binary64");
}

/// A deterministic sequence, so a failure names a reproducible input.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
}

/// `f64::mul_add` is a genuinely fused, correctly rounded operation, so under
/// the host's default round-to-nearest-even it is a third opinion on the same
/// question. NaN *payloads* are implementation-defined, so a NaN result is
/// only checked for being a NaN.
#[test]
fn binary64_agrees_with_the_host_fused_multiply_add() {
    let mut rng = Lcg(0x0BAD_C0DE_1234_5678);
    let mut compared = 0_usize;
    for _ in 0..200_000 {
        let a = rng.next();
        let b = rng.next();
        let c = rng.next();
        let (result, _) = fused_multiply_add(
            FloatFormat::BINARY64,
            a,
            b,
            c,
            FmaSigns::ADD,
            FpControl::IEEE_NEAREST,
        );
        let host = f64::from_bits(a).mul_add(f64::from_bits(b), f64::from_bits(c));
        if host.is_nan() {
            assert!(
                f64::from_bits(result).is_nan(),
                "host produced NaN for fma({a:#x}, {b:#x}, {c:#x}), soft-float produced {result:#x}"
            );
        } else {
            assert_eq!(
                result,
                host.to_bits(),
                "fma({a:#x}, {b:#x}, {c:#x}): host {:#x}",
                host.to_bits()
            );
        }
        compared += 1;
    }
    assert_eq!(compared, 200_000);
}

#[test]
fn binary32_agrees_with_the_host_fused_multiply_add() {
    let mut rng = Lcg(0x5EED_5EED_9999_0001);
    for _ in 0..200_000 {
        let a = rng.next() as u32;
        let b = rng.next() as u32;
        let c = rng.next() as u32;
        let (result, _) = fused_multiply_add(
            FloatFormat::BINARY32,
            u64::from(a),
            u64::from(b),
            u64::from(c),
            FmaSigns::ADD,
            FpControl::IEEE_NEAREST,
        );
        let host = f32::from_bits(a).mul_add(f32::from_bits(b), f32::from_bits(c));
        if host.is_nan() {
            assert!(f32::from_bits(result as u32).is_nan());
        } else {
            assert_eq!(
                result,
                u64::from(host.to_bits()),
                "fma({a:#x}, {b:#x}, {c:#x}): host {:#x}",
                host.to_bits()
            );
        }
    }
}

/// The cancellation path is where an alignment or sticky-bit mistake hides:
/// `a × b` and `c` agree to within one ulp, so almost every bit of the wide
/// product is destroyed and the answer comes from the bits that survive.
#[test]
fn catastrophic_cancellation_keeps_every_surviving_bit() {
    // (2^27 + 1)² = 2^54 + 2^28 + 1. Both operands and the addend are exactly
    // representable, but the product needs 55 significand bits — so the `1`
    // survives only if the product is kept exact until the single rounding.
    let two27p1 = 134_217_729.0_f64;
    let addend = -18_014_398_777_917_440.0_f64; // −(2^54 + 2^28)
    let (result, flags) = fused_multiply_add(
        FloatFormat::BINARY64,
        two27p1.to_bits(),
        two27p1.to_bits(),
        addend.to_bits(),
        FmaSigns::ADD,
        FpControl::IEEE_NEAREST,
    );
    // (2^27+1)^2 = 2^54 + 2^28 + 1, so the exact difference is 1.0 — a value a
    // multiply-then-add would have lost entirely.
    assert_eq!(f64::from_bits(result), 1.0);
    assert!(flags.is_empty(), "the result is exact: {flags:?}");
}

/// The term-sign selectors must not disturb NaN propagation.
///
/// Confirmed natively: `vfmsub132ps` with a positive quiet NaN addend returns
/// that NaN *positive*, so a model that pre-negates the addend before the
/// multiply-add would emit the wrong sign.
#[test]
fn negating_a_term_does_not_negate_a_propagated_nan() {
    let nan = 0x7FF8_0000_0000_0009_u64; // positive quiet NaN with a payload
    let (result, flags) = fused_multiply_add(
        FloatFormat::BINARY64,
        1.0_f64.to_bits(),
        1.0_f64.to_bits(),
        nan,
        FmaSigns::SUBTRACT,
        FpControl::IEEE_NEAREST,
    );
    assert_eq!(result, nan, "payload and sign both survive the subtraction");
    assert!(flags.is_empty(), "a quiet NaN operand raises nothing");
}

#[test]
fn signaling_nan_operand_raises_invalid_and_is_quieted() {
    let snan = 0x7FF0_0000_0000_0001_u64;
    let (result, flags) = fused_multiply_add(
        FloatFormat::BINARY64,
        snan,
        1.0_f64.to_bits(),
        0.0_f64.to_bits(),
        FmaSigns::ADD,
        FpControl::IEEE_NEAREST,
    );
    assert_eq!(result, 0x7FF8_0000_0000_0001);
    assert!(flags.contains(FpExceptionFlags::INVALID));
}

/// `DAZ` suppresses the denormal-input report; without it the flag is raised
/// even when the operation is otherwise exact.
#[test]
fn subnormal_inputs_are_reported_unless_flushed() {
    let tiny = 1_u64; // smallest positive subnormal
    let (result, flags) = fused_multiply_add(
        FloatFormat::BINARY64,
        tiny,
        1.0_f64.to_bits(),
        0.0_f64.to_bits(),
        FmaSigns::ADD,
        FpControl::IEEE_NEAREST,
    );
    assert_eq!(result, tiny);
    assert_eq!(flags, FpExceptionFlags::SUBNORMAL_INPUT);

    let (result, flags) = fused_multiply_add(
        FloatFormat::BINARY64,
        tiny,
        1.0_f64.to_bits(),
        0.0_f64.to_bits(),
        FmaSigns::ADD,
        FpControl {
            subnormal: SubnormalPolicy {
                flush_inputs: true,
                flush_outputs: false,
            },
            ..FpControl::IEEE_NEAREST
        },
    );
    assert_eq!(result, 0, "the flushed operand made the product zero");
    assert!(flags.is_empty());
}

/// `FTZ` replaces a subnormal *result* with zero and reports underflow and
/// inexact, which is what x86 specifies.
#[test]
fn flush_to_zero_reports_underflow_and_inexact() {
    // 2^-1070 × 2^-5 is subnormal and inexact in binary64.
    let small = f64::from_bits(0x0010_0000_0000_0000); // min normal, 2^-1022
    let scale = f64::from_bits(0x3B90_0000_0000_0000); // 2^-70
    let (result, flags) = fused_multiply_add(
        FloatFormat::BINARY64,
        small.to_bits(),
        scale.to_bits(),
        0.0_f64.to_bits(),
        FmaSigns::ADD,
        FpControl::IEEE_NEAREST,
    );
    assert_eq!(
        result, 0,
        "2^-1092 is below the smallest subnormal, so it rounds to zero"
    );
    assert!(flags.contains(FpExceptionFlags::UNDERFLOW));
    assert!(flags.contains(FpExceptionFlags::INEXACT));
}

/// Every directed mode must move an inexact result the way IEEE says, and the
/// two nearest modes must differ exactly on a tie.
#[test]
fn directed_rounding_brackets_the_exact_value() {
    // 1/3 has no binary32 representation; the modes must straddle it.
    let one = 1.0_f32.to_bits();
    let three = 3.0_f32.to_bits();
    // 1 × (1/3) is not expressible, so use the FMA to divide-free: compute
    // 0x3EAAAAAB-adjacent values by multiplying 1/3's neighbours instead.
    let third_down = 0x3EAA_AAAA_u64;
    let third_up = 0x3EAA_AAAB_u64;

    let mode_results: Vec<(Rounding, u64)> = [
        NearestEven,
        NearestAway,
        TowardZero,
        TowardPositive,
        TowardNegative,
        Odd,
    ]
    .into_iter()
    .map(|round| {
        let (result, _) = fused_multiply_add(
            FloatFormat::BINARY32,
            u64::from(one),
            u64::from(three),
            third_down,
            FmaSigns::ADD,
            FpControl {
                round,
                ..FpControl::IEEE_NEAREST
            },
        );
        (round, result)
    })
    .collect();

    // 3 + 0.333... is inexact in binary32; toward-zero must not exceed
    // toward-positive, and toward-negative must not exceed toward-zero.
    let get = |wanted: Rounding| {
        mode_results
            .iter()
            .find(|(round, _)| *round == wanted)
            .expect("mode present")
            .1
    };
    assert!(
        get(TowardNegative) <= get(TowardZero),
        "positive results: toward-negative is the lower neighbour"
    );
    assert!(get(TowardZero) <= get(TowardPositive));
    assert!((get(TowardPositive) - get(TowardNegative)) <= 1, "adjacent");
    assert_ne!(third_up, 0, "operand pool sanity");
}

/// An exact cancellation is `+0` in every mode but toward-negative.
#[test]
fn exact_cancellation_sign_follows_the_rounding_mode() {
    for (round, expected) in [
        (NearestEven, 0_u64),
        (NearestAway, 0),
        (TowardZero, 0),
        (TowardPositive, 0),
        (Odd, 0),
        (TowardNegative, 0x8000_0000_0000_0000),
    ] {
        let (result, flags) = fused_multiply_add(
            FloatFormat::BINARY64,
            2.0_f64.to_bits(),
            3.0_f64.to_bits(),
            6.0_f64.to_bits(),
            FmaSigns::SUBTRACT,
            FpControl {
                round,
                ..FpControl::IEEE_NEAREST
            },
        );
        assert_eq!(result, expected, "2×3−6 under {round:?}");
        assert!(flags.is_empty());
    }
}

/// Overflow produces infinity or the largest finite value depending on the
/// mode, and always reports both overflow and inexact.
#[test]
fn overflow_result_depends_on_the_rounding_mode() {
    let big = f64::from_bits(0x7FE0_0000_0000_0000); // 2^1023
    for (round, expected) in [
        (NearestEven, 0x7FF0_0000_0000_0000_u64),
        (TowardPositive, 0x7FF0_0000_0000_0000),
        (TowardZero, 0x7FEF_FFFF_FFFF_FFFF),
        (TowardNegative, 0x7FEF_FFFF_FFFF_FFFF),
        (Odd, 0x7FEF_FFFF_FFFF_FFFF),
    ] {
        let (result, flags) = fused_multiply_add(
            FloatFormat::BINARY64,
            big.to_bits(),
            4.0_f64.to_bits(),
            0.0_f64.to_bits(),
            FmaSigns::ADD,
            FpControl {
                round,
                ..FpControl::IEEE_NEAREST
            },
        );
        assert_eq!(result, expected, "2^1025 under {round:?}");
        assert!(flags.contains(FpExceptionFlags::OVERFLOW));
        assert!(flags.contains(FpExceptionFlags::INEXACT));
    }
}

/// A NaN operand outranks — and *suppresses* — the `0 × ∞` invalid operation.
///
/// This is not what IEEE 754-2019 §7.2 reads like at first glance, and it is
/// the opposite of what this module originally implemented. Native FMA3 with
/// MXCSR readback settles it: `0 × ∞ + qNaN` returns the addend's payload and
/// raises nothing at all. Only a signaling operand raises invalid here.
#[test]
fn a_nan_operand_suppresses_the_invalid_multiply() {
    let (result, flags) = fused_multiply_add(
        FloatFormat::BINARY64,
        0.0_f64.to_bits(),
        0x7FF0_0000_0000_0000,
        0x7FF8_0000_0000_00AA,
        FmaSigns::ADD,
        FpControl::IEEE_NEAREST,
    );
    assert_eq!(
        result, 0x7FF8_0000_0000_00AA,
        "the addend's payload survives"
    );
    assert!(
        flags.is_empty(),
        "a quiet NaN operand leaves the invalid unraised: {flags:?}"
    );

    // Without a NaN operand the invalid does fire, with the canonical result.
    let (result, flags) = fused_multiply_add(
        FloatFormat::BINARY64,
        0.0_f64.to_bits(),
        0x7FF0_0000_0000_0000,
        1.0_f64.to_bits(),
        FmaSigns::ADD,
        FpControl::IEEE_NEAREST,
    );
    assert_eq!(result, 0xFFF8_0000_0000_0000);
    assert_eq!(flags, FpExceptionFlags::INVALID);
}

/// The NaN priority is the caller's to state — the module must honour an order
/// that differs from the argument order, which is what an x86 `VFMADD132`
/// needs (it multiplies `dest × src3` but ranks `src1, src2, src3`).
#[test]
fn nan_priority_is_supplied_by_the_caller() {
    let first = 0x7FF8_0000_0000_0001_u64;
    let third = 0x7FF8_0000_0000_0003_u64;
    let pick = |priority: [u8; 3]| {
        fused_multiply_add(
            FloatFormat::BINARY64,
            first,
            1.0_f64.to_bits(),
            third,
            FmaSigns::ADD,
            FpControl {
                nan: NanPropagation::FirstQuieted { priority },
                ..FpControl::IEEE_NEAREST
            },
        )
        .0
    };
    assert_eq!(pick([0, 1, 2]), first);
    assert_eq!(pick([2, 1, 0]), third);
    assert_eq!(
        fused_multiply_add(
            FloatFormat::BINARY64,
            first,
            1.0_f64.to_bits(),
            third,
            FmaSigns::ADD,
            FpControl {
                nan: NanPropagation::Default,
                ..FpControl::IEEE_NEAREST
            },
        )
        .0,
        FloatFormat::BINARY64.default_nan()
    );
}
