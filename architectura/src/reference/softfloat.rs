//! Deterministic IEEE-754 binary arithmetic over bit patterns.
//!
//! This is the reference crate's *oracle* for floating point. It computes on
//! integers only — no host `f32`/`f64` operation appears anywhere in this
//! module — so a result never depends on the host's rounding mode, its FMA
//! contraction choices, or its treatment of subnormals. That independence is
//! the whole point: a reference execution that borrowed the host's FPU could
//! not witness a disagreement caused by the host's own FPU.
//!
//! Every operation returns the rounded result *and* the [`FpExceptionFlags`] it
//! raised, because a status output that is dropped is indistinguishable from a
//! status output that is always empty.
//!
//! # Scope
//!
//! [`fused_multiply_add`] is implemented exactly: the infinitely precise
//! `±(a × b) ± c` is formed first and rounded exactly once. The remaining
//! binary operations, division, and square root are deliberately **absent**
//! rather than approximated — an operation this module refuses stays an
//! explicit environment boundary, where a nearly-correct one would silently
//! become the thing every differential test is compared against.
//!
//! The addend and product negations are *parameters* rather than something the
//! caller pre-applies with a sign flip, because negating a NaN operand before
//! the operation would propagate a NaN whose sign the architecture never
//! produced: x86 `VFMSUB132PS` computes `dest × src3 − src2` but still returns
//! the quieted `src2` payload *unmodified* when `src2` is a NaN.
//!
//! # What this module does not decide
//!
//! Two behaviors are architectural, not IEEE, and are therefore parameters
//! rather than built-in policy:
//!
//! * **Subnormal flushing** ([`SubnormalPolicy`]) — x86 `MXCSR.DAZ`/`FTZ`,
//!   AArch64 `FPCR.FZ`.
//! * **Which NaN propagates** ([`NanPropagation`]) — IEEE 754-2019 §6.2.3
//!   explicitly leaves the payload of a propagated NaN to the implementation,
//!   and the operand *priority* differs between architectures and even between
//!   forms of one instruction (an x86 `VFMADD132PS` multiplies `dest × src3`
//!   but ranks NaN operands `src1, src2, src3`). The caller supplies the
//!   priority; this module never invents one.
//!
//! Exception *masking* and trapping are likewise not modeled here. This module
//! reports which exceptions the operation raised; whether a raised exception
//! becomes a sticky status bit or a fault is the architecture layer's decision.

use architectura_core::{FpExceptionFlags, RoundMode};

// ───────────────────────────── formats ─────────────────────────────

/// One IEEE-754 binary interchange format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FloatFormat {
    /// Total width of the encoding.
    pub bits: u16,
    /// Width of the biased exponent field.
    pub exponent_bits: u16,
    /// Significand precision *including* the implicit leading bit (IEEE `p`).
    pub precision: u16,
}

impl FloatFormat {
    /// IEEE-754 `binary16`.
    pub const BINARY16: Self = Self {
        bits: 16,
        exponent_bits: 5,
        precision: 11,
    };
    /// IEEE-754 `binary32`.
    pub const BINARY32: Self = Self {
        bits: 32,
        exponent_bits: 8,
        precision: 24,
    };
    /// IEEE-754 `binary64`.
    pub const BINARY64: Self = Self {
        bits: 64,
        exponent_bits: 11,
        precision: 53,
    };

    /// The interchange format of the given width, if this module defines one.
    #[must_use]
    pub const fn for_width(bits: u16) -> Option<Self> {
        match bits {
            16 => Some(Self::BINARY16),
            32 => Some(Self::BINARY32),
            64 => Some(Self::BINARY64),
            _ => None,
        }
    }

    /// Number of explicitly stored significand bits (`p - 1`).
    const fn trailing_bits(self) -> u16 {
        self.precision - 1
    }

    /// IEEE exponent bias.
    const fn bias(self) -> i32 {
        (1_i32 << (self.exponent_bits - 1)) - 1
    }

    /// Largest biased exponent field value (the infinity/NaN encoding).
    const fn max_biased(self) -> u32 {
        (1_u32 << self.exponent_bits) - 1
    }

    /// Unbiased exponent of the largest finite value.
    const fn max_exponent(self) -> i32 {
        self.bias()
    }

    /// Exponent of the least-significant significand bit for subnormals — that
    /// is, the exponent of the smallest positive value in the format.
    const fn min_quantum(self) -> i32 {
        1 - self.bias() - (self.precision as i32 - 1)
    }

    const fn sign_mask(self) -> u64 {
        1_u64 << (self.bits - 1)
    }

    const fn trailing_mask(self) -> u64 {
        (1_u64 << self.trailing_bits()) - 1
    }

    /// The canonical quiet NaN this module produces for a freshly raised
    /// invalid operation (`0 × ∞`, `∞ − ∞`).
    #[must_use]
    pub const fn default_nan(self) -> u64 {
        // Negative quiet NaN with an all-zero payload below the quiet bit is
        // what both x86 (`QNaN indefinite`) and AArch64 (`FPCR.DN`) produce.
        self.sign_mask() | ((self.max_biased() as u64) << self.trailing_bits()) | self.quiet_bit()
    }

    const fn quiet_bit(self) -> u64 {
        1_u64 << (self.trailing_bits() - 1)
    }

    const fn infinity(self, sign: bool) -> u64 {
        let magnitude = (self.max_biased() as u64) << self.trailing_bits();
        if sign {
            magnitude | self.sign_mask()
        } else {
            magnitude
        }
    }

    const fn zero(self, sign: bool) -> u64 {
        if sign {
            self.sign_mask()
        } else {
            0
        }
    }

    const fn largest_finite(self, sign: bool) -> u64 {
        let magnitude =
            (((self.max_biased() - 1) as u64) << self.trailing_bits()) | self.trailing_mask();
        if sign {
            magnitude | self.sign_mask()
        } else {
            magnitude
        }
    }
}

// ───────────────────────────── rounding ─────────────────────────────

/// A *resolved* IEEE rounding mode.
///
/// [`RoundMode`] is `#[non_exhaustive]` and includes `Dynamic`, which names a
/// control register this module cannot read. Requiring a closed type here
/// means an unresolved or newly added mode is a conversion failure at the
/// boundary rather than a wildcard arm that quietly rounds to nearest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rounding {
    /// To nearest, ties to even.
    NearestEven,
    /// To nearest, ties away from zero.
    NearestAway,
    /// Toward zero.
    TowardZero,
    /// Toward +∞.
    TowardPositive,
    /// Toward −∞.
    TowardNegative,
    /// Round to odd (AArch64 `FCVTXN` narrowing).
    Odd,
}

/// A [`RoundMode`] this module cannot act on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UnresolvedRounding(pub RoundMode);

impl core::fmt::Display for UnresolvedRounding {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.0 {
            RoundMode::Dynamic => formatter.write_str(
                "rounding mode is dynamic: the control register the program named must be                  resolved before evaluation",
            ),
            other => write!(formatter, "unsupported rounding mode {other:?}"),
        }
    }
}

impl TryFrom<RoundMode> for Rounding {
    type Error = UnresolvedRounding;

    fn try_from(mode: RoundMode) -> Result<Self, Self::Error> {
        match mode {
            RoundMode::Nearest => Ok(Self::NearestEven),
            RoundMode::NearestAway => Ok(Self::NearestAway),
            RoundMode::Zero => Ok(Self::TowardZero),
            RoundMode::Up => Ok(Self::TowardPositive),
            RoundMode::Down => Ok(Self::TowardNegative),
            RoundMode::Odd => Ok(Self::Odd),
            other => Err(UnresolvedRounding(other)),
        }
    }
}

// ───────────────────────── architectural policy ─────────────────────────

/// Whether subnormal inputs and outputs are flushed to zero.
///
/// x86 spells these `MXCSR.DAZ` and `MXCSR.FTZ`; AArch64 spells both
/// `FPCR.FZ`. Neither is IEEE behavior.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SubnormalPolicy {
    /// Replace a subnormal *input* with a zero of the same sign before the
    /// operation, and do not raise [`FpExceptionFlags::SUBNORMAL_INPUT`]
    /// (x86 `DAZ`).
    pub flush_inputs: bool,
    /// Replace a subnormal *result* with a zero of the same sign, raising
    /// underflow and inexact (x86 `FTZ`).
    pub flush_outputs: bool,
}

impl SubnormalPolicy {
    /// Full IEEE gradual underflow — nothing is flushed.
    pub const IEEE: Self = Self {
        flush_inputs: false,
        flush_outputs: false,
    };
}

/// The sign applied to each term of a fused multiply-add.
///
/// These select between the `VFMADD` / `VFMSUB` / `VFNMADD` / `VFNMSUB`
/// families. They negate the *arithmetic* terms only; NaN propagation still
/// sees the operands exactly as the caller passed them.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct FmaSigns {
    /// Negate `a × b` before the addition.
    pub negate_product: bool,
    /// Negate `c` before the addition.
    pub negate_addend: bool,
}

impl FmaSigns {
    /// `a × b + c`.
    pub const ADD: Self = Self {
        negate_product: false,
        negate_addend: false,
    };
    /// `a × b − c`.
    pub const SUBTRACT: Self = Self {
        negate_product: false,
        negate_addend: true,
    };
}

/// Everything outside the operands that decides the result: the resolved
/// rounding mode plus the two architectural policies IEEE leaves open.
///
/// Bundling them keeps every call site stating all three, so a caller cannot
/// quietly inherit a default subnormal or NaN policy it never considered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FpControl {
    /// The resolved rounding mode.
    pub round: Rounding,
    /// Subnormal input/output flushing (x86 `DAZ`/`FTZ`).
    pub subnormal: SubnormalPolicy,
    /// Which NaN operand's payload a result carries.
    pub nan: NanPropagation,
}

impl FpControl {
    /// Plain IEEE: round to nearest-even, gradual underflow, first NaN wins.
    pub const IEEE_NEAREST: Self = Self {
        round: Rounding::NearestEven,
        subnormal: SubnormalPolicy::IEEE,
        nan: NanPropagation::IN_ORDER,
    };
}

/// Which operand's NaN payload a result propagates.
///
/// IEEE 754-2019 §6.2.3 leaves this to the implementation, so the caller must
/// state it. `priority` lists operand indices — `0` is the first operand passed
/// to the operation, `1` the second, `2` the third — in the order the
/// architecture ranks them. The first entry that names a NaN operand wins.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NanPropagation {
    /// Return the first NaN in `priority` order, made quiet, payload retained.
    FirstQuieted { priority: [u8; 3] },
    /// Always return the format's canonical quiet NaN (AArch64 `FPCR.DN`).
    Default,
}

impl NanPropagation {
    /// Rank operands in the order they were passed to the operation.
    pub const IN_ORDER: Self = Self::FirstQuieted {
        priority: [0, 1, 2],
    };
}

// ───────────────────────── decoded operands ─────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Zero,
    Finite,
    Infinite,
    Nan,
}

/// A decoded operand. For `Finite`, the value is `(-1)^sign × sig × 2^exp`
/// with `sig` an integer — subnormals are already normalized into this form,
/// so nothing downstream needs a subnormal special case.
#[derive(Clone, Copy, Debug)]
struct Unpacked {
    sign: bool,
    class: Class,
    sig: u64,
    exp: i32,
    /// Raw encoding, retained so a propagated NaN keeps its payload.
    raw: u64,
    /// The operand was a subnormal in the source encoding.
    was_subnormal: bool,
    /// The operand was a signaling NaN.
    signaling: bool,
}

fn unpack(format: FloatFormat, bits: u64) -> Unpacked {
    let sign = bits & format.sign_mask() != 0;
    let biased = ((bits >> format.trailing_bits()) as u32) & format.max_biased();
    let trailing = bits & format.trailing_mask();

    if biased == format.max_biased() {
        return if trailing == 0 {
            Unpacked {
                sign,
                class: Class::Infinite,
                sig: 0,
                exp: 0,
                raw: bits,
                was_subnormal: false,
                signaling: false,
            }
        } else {
            Unpacked {
                sign,
                class: Class::Nan,
                sig: 0,
                exp: 0,
                raw: bits,
                was_subnormal: false,
                signaling: trailing & format.quiet_bit() == 0,
            }
        };
    }

    if biased == 0 {
        return if trailing == 0 {
            Unpacked {
                sign,
                class: Class::Zero,
                sig: 0,
                exp: 0,
                raw: bits,
                was_subnormal: false,
                signaling: false,
            }
        } else {
            Unpacked {
                sign,
                class: Class::Finite,
                sig: trailing,
                exp: format.min_quantum(),
                raw: bits,
                was_subnormal: true,
                signaling: false,
            }
        };
    }

    Unpacked {
        sign,
        class: Class::Finite,
        sig: (1_u64 << format.trailing_bits()) | trailing,
        exp: biased as i32 - format.bias() - i32::from(format.trailing_bits()),
        raw: bits,
        was_subnormal: false,
        signaling: false,
    }
}

/// Apply `DAZ`: a subnormal input becomes a zero of the same sign.
fn flush_input(format: FloatFormat, value: Unpacked) -> Unpacked {
    if !value.was_subnormal {
        return value;
    }
    Unpacked {
        sign: value.sign,
        class: Class::Zero,
        sig: 0,
        exp: 0,
        raw: format.zero(value.sign),
        was_subnormal: false,
        signaling: false,
    }
}

fn quiet(format: FloatFormat, value: Unpacked) -> u64 {
    value.raw | format.quiet_bit()
}

fn is_nan_encoding(format: FloatFormat, bits: u64) -> bool {
    let biased = ((bits >> format.trailing_bits()) as u32) & format.max_biased();
    biased == format.max_biased() && bits & format.trailing_mask() != 0
}

// ─────────────────────────── wide accumulator ───────────────────────────

/// A 256-bit unsigned integer, little-endian limbs.
///
/// Wide enough that forming the exact `a × b + c` of any `binary64` triple
/// never loses a bit that could affect the rounded result: the product is at
/// most 106 significant bits, and an addend more than `2p + 4` binary places
/// away can only contribute a sticky bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct U256([u64; 4]);

impl U256 {
    const ZERO: Self = Self([0; 4]);

    const fn from_u128(value: u128) -> Self {
        Self([value as u64, (value >> 64) as u64, 0, 0])
    }

    const fn from_u64(value: u64) -> Self {
        Self([value, 0, 0, 0])
    }

    fn is_zero(self) -> bool {
        self.0 == [0; 4]
    }

    /// Position one past the most significant set bit (0 for zero).
    fn bit_length(self) -> u32 {
        for index in (0..4).rev() {
            if self.0[index] != 0 {
                return (index as u32 + 1) * 64 - self.0[index].leading_zeros();
            }
        }
        0
    }

    fn bit(self, index: u32) -> bool {
        if index >= 256 {
            return false;
        }
        (self.0[(index / 64) as usize] >> (index % 64)) & 1 == 1
    }

    /// True when any bit strictly below `index` is set.
    fn any_below(self, index: u32) -> bool {
        if index == 0 {
            return false;
        }
        if index >= 256 {
            return !self.is_zero();
        }
        let limb = (index / 64) as usize;
        let offset = index % 64;
        if offset != 0 && self.0[limb] & ((1_u64 << offset) - 1) != 0 {
            return true;
        }
        self.0[..limb].iter().any(|word| *word != 0)
    }

    /// Shift left, saturating to zero on a shift that would discard every bit.
    fn shl(self, amount: u32) -> Self {
        if amount >= 256 {
            return Self::ZERO;
        }
        let limbs = (amount / 64) as usize;
        let offset = amount % 64;
        let mut out = [0_u64; 4];
        for index in (0..4).rev() {
            if index < limbs {
                continue;
            }
            let source = index - limbs;
            let mut word = self.0[source] << offset;
            if offset != 0 && source > 0 {
                word |= self.0[source - 1] >> (64 - offset);
            }
            out[index] = word;
        }
        Self(out)
    }

    /// Shift right, reporting whether any set bit was discarded.
    fn shr_sticky(self, amount: u32) -> (Self, bool) {
        if amount == 0 {
            return (self, false);
        }
        let lost = self.any_below(amount.min(256));
        if amount >= 256 {
            return (Self::ZERO, lost);
        }
        let limbs = (amount / 64) as usize;
        let offset = amount % 64;
        let mut out = [0_u64; 4];
        for (index, slot) in out.iter_mut().enumerate() {
            let source = index + limbs;
            if source >= 4 {
                break;
            }
            let mut word = self.0[source] >> offset;
            if offset != 0 && source + 1 < 4 {
                word |= self.0[source + 1] << (64 - offset);
            }
            *slot = word;
        }
        (Self(out), lost)
    }

    fn add(self, other: Self) -> Self {
        let mut out = [0_u64; 4];
        let mut carry = 0_u64;
        for (slot, (left, right)) in out.iter_mut().zip(self.0.iter().zip(other.0.iter())) {
            let (sum, first) = left.overflowing_add(*right);
            let (sum, second) = sum.overflowing_add(carry);
            *slot = sum;
            carry = u64::from(first) | u64::from(second);
        }
        Self(out)
    }

    /// `self - other`, which callers only invoke when `self >= other`.
    fn sub(self, other: Self) -> Self {
        let mut out = [0_u64; 4];
        let mut borrow = 0_u64;
        for (slot, (left, right)) in out.iter_mut().zip(self.0.iter().zip(other.0.iter())) {
            let (difference, first) = left.overflowing_sub(*right);
            let (difference, second) = difference.overflowing_sub(borrow);
            *slot = difference;
            borrow = u64::from(first) | u64::from(second);
        }
        Self(out)
    }

    fn sub_one(self) -> Self {
        self.sub(Self::from_u64(1))
    }

    fn cmp(self, other: Self) -> core::cmp::Ordering {
        for index in (0..4).rev() {
            match self.0[index].cmp(&other.0[index]) {
                core::cmp::Ordering::Equal => {}
                ordering => return ordering,
            }
        }
        core::cmp::Ordering::Equal
    }

    /// The low 64 bits, which is the whole value once it has been rounded down
    /// to a significand.
    const fn low_u64(self) -> u64 {
        self.0[0]
    }
}

// ─────────────────────────── rounding ───────────────────────────

/// One rounding of a magnitude to a chosen least-significant-bit exponent.
struct Rounded {
    significand: U256,
    quantum: i32,
    inexact: bool,
}

impl Rounded {
    /// Exponent of the leading set bit, or `quantum` for a zero significand.
    fn leading_exponent(&self) -> i32 {
        if self.significand.is_zero() {
            self.quantum
        } else {
            self.quantum + self.significand.bit_length() as i32 - 1
        }
    }
}

/// Round `magnitude * 2^quantum` (plus a nonzero fraction when `sticky_in`) so
/// that its least significant bit lands at `target_quantum`.
fn round_significand(
    format: FloatFormat,
    sign: bool,
    magnitude: U256,
    quantum: i32,
    target_quantum: i32,
    sticky_in: bool,
    round: Rounding,
) -> Rounded {
    let shift = target_quantum - quantum;
    let (mut significand, guard, sticky) = if shift > 0 {
        let shift = shift as u32;
        let guard = magnitude.bit(shift - 1);
        let lost = magnitude.any_below(shift - 1);
        let (shifted, _) = magnitude.shr_sticky(shift);
        (shifted, guard, lost || sticky_in)
    } else {
        (magnitude.shl((-shift) as u32), false, sticky_in)
    };

    let inexact = guard || sticky;
    let round_up = match round {
        Rounding::TowardZero => false,
        Rounding::TowardPositive => inexact && !sign,
        Rounding::TowardNegative => inexact && sign,
        Rounding::NearestEven => guard && (sticky || significand.bit(0)),
        Rounding::NearestAway => guard,
        // Round-to-odd never increments; it forces the retained low bit
        // instead, which is applied after this decision.
        Rounding::Odd => false,
    };

    let mut quantum = target_quantum;
    if round_up {
        significand = significand.add(U256::from_u64(1));
        if significand.bit_length() > u32::from(format.precision) {
            // The carry can only happen out of an all-ones significand, so the
            // value is exactly 2^p and the discarded bit is zero.
            let (shifted, lost) = significand.shr_sticky(1);
            debug_assert!(!lost, "renormalizing a carry cannot discard a set bit");
            significand = shifted;
            quantum += 1;
        }
    } else if matches!(round, Rounding::Odd) && inexact {
        significand = U256::from_u64(significand.low_u64() | 1);
    }

    Rounded {
        significand,
        quantum,
        inexact,
    }
}

/// Round the exact value `(-1)^sign * (magnitude + fraction) * 2^quantum` into
/// `format`, where `sticky_in` says the discarded `fraction` is nonzero.
fn round_and_pack(
    format: FloatFormat,
    sign: bool,
    magnitude: U256,
    quantum: i32,
    sticky_in: bool,
    round: Rounding,
    subnormal: SubnormalPolicy,
) -> (u64, FpExceptionFlags) {
    let mut flags = FpExceptionFlags::NONE;

    if magnitude.is_zero() && !sticky_in {
        return (format.zero(sign), flags);
    }

    let length = magnitude.bit_length();
    let msb_exponent = if length == 0 {
        quantum - 1
    } else {
        quantum + length as i32 - 1
    };

    // Tininess is decided on the value rounded as if the exponent range were
    // unbounded (IEEE 754-2019 section 7.5), which is *not* the same question
    // as "is the delivered result subnormal". Under a directed rounding mode a
    // tiny value can round up to exactly the smallest normal: the delivered
    // result is then normal, but the operation still underflowed and native
    // hardware reports UE. Clamping to the subnormal range first and asking
    // afterwards misses exactly that case.
    let unbounded_quantum = msb_exponent - (format.precision as i32 - 1);
    let unbounded = round_significand(
        format,
        sign,
        magnitude,
        quantum,
        unbounded_quantum,
        sticky_in,
        round,
    );
    let tiny = unbounded.leading_exponent() < 1 - format.bias();

    let target_quantum = core::cmp::max(unbounded_quantum, format.min_quantum());
    let delivered = if target_quantum == unbounded_quantum {
        unbounded
    } else {
        round_significand(
            format,
            sign,
            magnitude,
            quantum,
            target_quantum,
            sticky_in,
            round,
        )
    };

    if !delivered.significand.is_zero() && delivered.leading_exponent() > format.max_exponent() {
        flags = flags
            .union(FpExceptionFlags::OVERFLOW)
            .union(FpExceptionFlags::INEXACT);
        let to_infinity = match round {
            Rounding::NearestEven | Rounding::NearestAway => true,
            Rounding::TowardPositive => !sign,
            Rounding::TowardNegative => sign,
            Rounding::TowardZero | Rounding::Odd => false,
        };
        return (
            if to_infinity {
                format.infinity(sign)
            } else {
                format.largest_finite(sign)
            },
            flags,
        );
    }

    if delivered.inexact {
        flags = flags.union(FpExceptionFlags::INEXACT);
    }
    if tiny && delivered.inexact {
        flags = flags.union(FpExceptionFlags::UNDERFLOW);
    }

    let value = delivered.significand.low_u64();
    if value == 0 {
        return (format.zero(sign), flags);
    }

    let is_subnormal =
        delivered.quantum == format.min_quantum() && value < (1_u64 << format.trailing_bits());

    // FTZ replaces a tiny result with a zero of the same sign, and it keys on
    // *tininess* rather than on the delivered encoding. Two cases separate the
    // two rules, and native hardware flushes both: an exact subnormal (tiny,
    // but not inexact, so not an underflow) and a value that rounds up to
    // exactly the smallest normal (tiny, but the delivered encoding is
    // normal). Testing `is_subnormal` here would keep the second one.
    if tiny && subnormal.flush_outputs {
        return (
            format.zero(sign),
            flags
                .union(FpExceptionFlags::UNDERFLOW)
                .union(FpExceptionFlags::INEXACT),
        );
    }

    let encoded = if is_subnormal {
        // Subnormal: the biased exponent field is zero and the significand is
        // the trailing field verbatim.
        value
    } else {
        let unbiased = delivered.quantum + i32::from(format.trailing_bits());
        let biased = (unbiased + format.bias()) as u64;
        (biased << format.trailing_bits()) | (value & format.trailing_mask())
    };

    (
        if sign {
            encoded | format.sign_mask()
        } else {
            encoded
        },
        flags,
    )
}

/// The sign an exact zero result carries. IEEE 754-2019 §6.3: the sum of two
/// operands that cancel is `+0` in every rounding mode except
/// roundTowardNegative, which yields `-0`.
const fn exact_zero_sign(round: Rounding) -> bool {
    matches!(round, Rounding::TowardNegative)
}

// ─────────────────────────── operations ───────────────────────────

/// Outcome of resolving the NaN and infinity cases shared by every operation.
enum Special {
    /// A result was determined without arithmetic.
    Done(u64, FpExceptionFlags),
    /// A zero factor makes the product an exact zero, so the result is the
    /// (possibly negated) addend -- still subject to the output policy.
    ZeroProduct,
    /// Continue with the finite path.
    Continue,
}

fn propagate_nan(
    format: FloatFormat,
    operands: &[Unpacked],
    policy: NanPropagation,
) -> Option<(u64, FpExceptionFlags)> {
    if !operands.iter().any(|value| value.class == Class::Nan) {
        return None;
    }
    let mut flags = FpExceptionFlags::NONE;
    if operands.iter().any(|value| value.signaling) {
        flags = flags.union(FpExceptionFlags::INVALID);
    }
    let result = match policy {
        NanPropagation::Default => format.default_nan(),
        NanPropagation::FirstQuieted { priority } => priority
            .iter()
            .filter_map(|index| operands.get(usize::from(*index)))
            .find(|value| value.class == Class::Nan)
            .map_or_else(|| format.default_nan(), |value| quiet(format, *value)),
    };
    Some((result, flags))
}

/// Compute `±(a × b) ± c` with a single rounding — the IEEE 754-2019
/// `fusedMultiplyAdd`, with the term signs the `VFMADD`/`VFMSUB`/`VFNMADD`/
/// `VFNMSUB` families select.
///
/// The rounding mode is a [`Rounding`], so the caller has already resolved any
/// control register the architecture named — this module cannot read one.
#[must_use]
pub fn fused_multiply_add(
    format: FloatFormat,
    a: u64,
    b: u64,
    c: u64,
    signs: FmaSigns,
    control: FpControl,
) -> (u64, FpExceptionFlags) {
    let FpControl {
        round,
        subnormal,
        nan,
    } = control;
    let mut flags = FpExceptionFlags::NONE;
    let mut a = unpack(format, a);
    let mut b = unpack(format, b);
    let mut c = unpack(format, c);

    let subnormal_input = if subnormal.flush_inputs {
        a = flush_input(format, a);
        b = flush_input(format, b);
        c = flush_input(format, c);
        false
    } else {
        a.was_subnormal || b.was_subnormal || c.was_subnormal
    };

    // A subnormal *input* is reported unless the operation produced a NaN.
    // Both NaN outcomes suppress it — a propagated operand NaN and the
    // canonical NaN from an invalid `0 × ∞` — while `0 × subnormal`, which
    // also skips the arithmetic, still reports it. Measured against native
    // FMA3 with MXCSR readback; see `tests/softfloat_native.rs`.
    if let Some((bits, extra)) = propagate_nan(format, &[a, b, c], nan) {
        return (bits, extra);
    }

    let report_subnormal = |bits: u64, extra: FpExceptionFlags| {
        if subnormal_input && !is_nan_encoding(format, bits) {
            extra.union(FpExceptionFlags::SUBNORMAL_INPUT)
        } else {
            extra
        }
    };

    match fma_special(format, a, b, c, signs, round) {
        Special::Done(bits, extra) => return (bits, report_subnormal(bits, extra)),
        Special::ZeroProduct => {
            let (bits, extra) = round_and_pack(
                format,
                c.sign ^ signs.negate_addend,
                U256::from_u64(c.sig),
                c.exp,
                false,
                round,
                subnormal,
            );
            return (bits, report_subnormal(bits, flags.union(extra)));
        }
        Special::Continue => {}
    }

    // Past the special cases every operand is finite and nonzero, so the
    // result can never be a NaN and the report always applies.
    if subnormal_input {
        flags = flags.union(FpExceptionFlags::SUBNORMAL_INPUT);
    }

    let product_sign = a.sign ^ b.sign ^ signs.negate_product;
    let addend_sign = c.sign ^ signs.negate_addend;

    // `a × b` is exact in this representation: the significands are integers,
    // so their product is too.
    let product = U256::from_u128(u128::from(a.sig) * u128::from(b.sig));
    let product_quantum = a.exp + b.exp;

    if c.class == Class::Zero {
        let (bits, extra) = round_and_pack(
            format,
            product_sign,
            product,
            product_quantum,
            false,
            round,
            subnormal,
        );
        return (bits, flags.union(extra));
    }

    let addend = U256::from_u64(c.sig);
    let addend_quantum = c.exp;

    // Align both to a common quantum. Anything more than `2p + 4` binary
    // places below the leading bit of the larger term can only ever be a
    // sticky bit, so clamping the alignment there keeps the accumulator inside
    // 256 bits without losing a bit that could change the rounded result.
    let leading = core::cmp::max(
        product_quantum + product.bit_length() as i32,
        addend_quantum + addend.bit_length() as i32,
    );
    let floor = leading - (3 * format.precision as i32 + 8);
    let base = core::cmp::max(core::cmp::min(product_quantum, addend_quantum), floor);

    let (product, product_sticky) = align(product, product_quantum - base);
    let (addend, addend_sticky) = align(addend, addend_quantum - base);

    let (sign, magnitude, sticky) = if product_sign == addend_sign {
        (
            product_sign,
            product.add(addend),
            product_sticky || addend_sticky,
        )
    } else {
        combine_opposite(
            product,
            product_sign,
            product_sticky,
            addend,
            addend_sign,
            addend_sticky,
        )
    };

    if magnitude.is_zero() && !sticky {
        return (format.zero(exact_zero_sign(round)), flags);
    }

    let (bits, extra) = round_and_pack(format, sign, magnitude, base, sticky, round, subnormal);
    (bits, flags.union(extra))
}

/// Shift `value` by `amount` binary places, reporting a discarded set bit.
fn align(value: U256, amount: i32) -> (U256, bool) {
    if amount >= 0 {
        (value.shl(amount as u32), false)
    } else {
        value.shr_sticky((-amount) as u32)
    }
}

/// Subtract two aligned magnitudes whose signs differ, accounting for bits that
/// alignment discarded from either side.
///
/// When the smaller term lost bits, its true magnitude is `truncated + f` with
/// `0 < f < 1`, so `big - (truncated + f) = (big - truncated - 1) + (1 - f)`:
/// the integer part drops by one and the remainder is nonzero. Dropping the
/// discarded bits instead would round a result that is exactly representable
/// away from the true one.
fn combine_opposite(
    left: U256,
    left_sign: bool,
    left_sticky: bool,
    right: U256,
    right_sign: bool,
    right_sticky: bool,
) -> (bool, U256, bool) {
    match left.cmp(right) {
        core::cmp::Ordering::Greater => {
            if right_sticky {
                (left_sign, left.sub(right).sub_one(), true)
            } else {
                (left_sign, left.sub(right), left_sticky)
            }
        }
        core::cmp::Ordering::Less => {
            if left_sticky {
                (right_sign, right.sub(left).sub_one(), true)
            } else {
                (right_sign, right.sub(left), right_sticky)
            }
        }
        core::cmp::Ordering::Equal => match (left_sticky, right_sticky) {
            (false, false) => (left_sign, U256::ZERO, false),
            // Equal integer parts, but one side carries an extra fraction.
            (true, false) => (left_sign, U256::ZERO, true),
            (false, true) => (right_sign, U256::ZERO, true),
            (true, true) => (left_sign, U256::ZERO, true),
        },
    }
}

fn fma_special(
    format: FloatFormat,
    a: Unpacked,
    b: Unpacked,
    c: Unpacked,
    signs: FmaSigns,
    round: Rounding,
) -> Special {
    // The caller has already resolved NaN propagation, which outranks the
    // invalid multiply and suppresses it: on hardware, `0 × ∞ + qNaN` returns
    // the addend's payload and raises nothing at all.
    let invalid_product = (a.class == Class::Zero && b.class == Class::Infinite)
        || (a.class == Class::Infinite && b.class == Class::Zero);
    if invalid_product {
        return Special::Done(format.default_nan(), FpExceptionFlags::INVALID);
    }

    let product_sign = a.sign ^ b.sign ^ signs.negate_product;
    let addend_sign = c.sign ^ signs.negate_addend;
    if a.class == Class::Infinite || b.class == Class::Infinite {
        if c.class == Class::Infinite && addend_sign != product_sign {
            return Special::Done(format.default_nan(), FpExceptionFlags::INVALID);
        }
        return Special::Done(format.infinity(product_sign), FpExceptionFlags::NONE);
    }
    if c.class == Class::Infinite {
        return Special::Done(format.infinity(addend_sign), FpExceptionFlags::NONE);
    }

    // A zero factor makes the product an exact zero, so the result is the
    // addend — except when the addend is zero too and the signs disagree.
    if a.class == Class::Zero || b.class == Class::Zero {
        if c.class == Class::Zero {
            let sign = if product_sign == addend_sign {
                product_sign
            } else {
                exact_zero_sign(round)
            };
            return Special::Done(format.zero(sign), FpExceptionFlags::NONE);
        }
        // The addend is the result. It is already representable, so rounding is
        // a no-op -- but it still has to go through the rounding path, which is
        // where FTZ flushes a subnormal addend to zero. Returning the raw
        // encoding here would let a subnormal survive a flush the hardware
        // actually performs.
        return Special::ZeroProduct;
    }

    Special::Continue
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_shifts_track_discarded_bits() {
        let value = U256::from_u64(0b1011);
        assert_eq!(value.bit_length(), 4);
        assert!(value.bit(0) && value.bit(1) && !value.bit(2) && value.bit(3));

        let (shifted, lost) = value.shr_sticky(2);
        assert_eq!(shifted.low_u64(), 0b10);
        assert!(lost, "the low `11` was discarded");

        let (shifted, lost) = value.shr_sticky(0);
        assert_eq!(shifted, value);
        assert!(!lost);

        // A shift wider than the accumulator empties it but still reports the
        // discarded bits, which is what keeps a far-away addend a sticky bit
        // rather than silently nothing.
        let (shifted, lost) = value.shr_sticky(400);
        assert!(shifted.is_zero() && lost);
    }

    #[test]
    fn shifting_left_across_limb_boundaries_is_exact() {
        let value = U256::from_u64(1);
        for amount in [1_u32, 63, 64, 65, 127, 128, 191, 255] {
            let shifted = value.shl(amount);
            assert_eq!(shifted.bit_length(), amount + 1, "shl({amount})");
            assert!(shifted.bit(amount));
        }
        assert!(value.shl(256).is_zero());
    }

    #[test]
    fn any_below_sees_every_limb() {
        let value = U256::from_u64(1).shl(130);
        assert!(!value.any_below(130));
        assert!(value.any_below(131));
        assert!(value.add(U256::from_u64(1)).any_below(131));
    }

    #[test]
    fn format_constants_match_ieee() {
        assert_eq!(FloatFormat::BINARY32.bias(), 127);
        assert_eq!(FloatFormat::BINARY64.bias(), 1023);
        // The smallest positive value of each format.
        assert_eq!(FloatFormat::BINARY32.min_quantum(), -149);
        assert_eq!(FloatFormat::BINARY64.min_quantum(), -1074);
        assert_eq!(FloatFormat::BINARY32.default_nan(), 0xFFC0_0000);
        assert_eq!(FloatFormat::BINARY64.default_nan(), 0xFFF8_0000_0000_0000);
        assert_eq!(FloatFormat::BINARY32.largest_finite(false), 0x7F7F_FFFF);
    }

    #[test]
    fn dynamic_rounding_is_refused_rather_than_guessed() {
        assert!(Rounding::try_from(RoundMode::Dynamic).is_err());
        assert_eq!(
            Rounding::try_from(RoundMode::Nearest),
            Ok(Rounding::NearestEven)
        );
    }
}
