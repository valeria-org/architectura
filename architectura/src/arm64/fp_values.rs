//! Bounded, integer-only numerical helpers for architecture-owned primitives.
//! Exact sums use a fixed 5120-bit magnitude at quantum2^-2200. FP8 products,
//! their LSCALE range and binary16/32 addends fit this representation exactly.
use core::cmp::Ordering;
const QUANTUM: i32 = -2200;
#[derive(Clone, Copy)]
struct Magnitude([u64; 80]);
impl Default for Magnitude {
    fn default() -> Self {
        Self([0; 80])
    }
}
impl Magnitude {
    fn scaled(m: u128, quantum: i32) -> Self {
        let shift = usize::try_from(quantum - QUANTUM).expect("bounded numerical quantum");
        assert!(shift + 128 <= 5120);
        let mut r = Self::default();
        for i in 0..128 {
            if m >> i & 1 != 0 {
                r.0[(shift + i) / 64] |= 1 << ((shift + i) % 64);
            }
        }
        r
    }
    fn compare(&self, other: &Self) -> Ordering {
        for i in (0..80).rev() {
            let c = self.0[i].cmp(&other.0[i]);
            if c != Ordering::Equal {
                return c;
            }
        }
        Ordering::Equal
    }
    fn add(self, other: Self) -> Self {
        let mut r = Self::default();
        let mut carry = false;
        for i in 0..80 {
            let (a, c1) = self.0[i].overflowing_add(other.0[i]);
            let (b, c2) = a.overflowing_add(u64::from(carry));
            r.0[i] = b;
            carry = c1 || c2;
        }
        assert!(!carry);
        r
    }
    fn sub(self, other: Self) -> Self {
        let mut r = Self::default();
        let mut borrow = false;
        for i in 0..80 {
            let (a, b1) = self.0[i].overflowing_sub(other.0[i]);
            let (b, b2) = a.overflowing_sub(u64::from(borrow));
            r.0[i] = b;
            borrow = b1 || b2;
        }
        assert!(!borrow);
        r
    }
    fn is_zero(&self) -> bool {
        self.0.iter().all(|&x| x == 0)
    }
    fn high_bit(&self) -> i32 {
        for i in (0..80).rev() {
            if self.0[i] != 0 {
                return (i * 64 + 63 - self.0[i].leading_zeros() as usize) as i32;
            }
        }
        -1
    }
    fn bit(&self, n: usize) -> bool {
        n < 5120 && self.0[n / 64] >> (n % 64) & 1 != 0
    }
    fn any_below(&self, n: usize) -> bool {
        let n = n.min(5120);
        let full = n / 64;
        if self.0[..full].iter().any(|&x| x != 0) {
            return true;
        }
        !n.is_multiple_of(64) && self.0[full] & ((1u64 << (n % 64)) - 1) != 0
    }
    fn shifted_low(&self, n: usize) -> u64 {
        if n >= 5120 {
            return 0;
        }
        let mut r = self.0[n / 64] >> (n % 64);
        if !n.is_multiple_of(64) && n / 64 + 1 < 80 {
            r |= self.0[n / 64 + 1] << (64 - n % 64);
        }
        r
    }
}
#[derive(Clone, Copy, Default)]
struct Sum {
    negative: bool,
    magnitude: Magnitude,
}
impl Sum {
    fn add(&mut self, negative: bool, magnitude: Magnitude) {
        if self.negative == negative {
            self.magnitude = self.magnitude.add(magnitude);
        } else {
            match self.magnitude.compare(&magnitude) {
                Ordering::Greater => self.magnitude = self.magnitude.sub(magnitude),
                Ordering::Less => {
                    self.magnitude = magnitude.sub(self.magnitude);
                    self.negative = negative;
                }
                Ordering::Equal => {
                    self.magnitude = Magnitude::default();
                    self.negative = false;
                }
            }
        }
    }
}
#[derive(Clone, Copy)]
struct Format {
    bits: u8,
    exponent: u8,
    fraction: u8,
}
impl Format {
    fn bias(self) -> i32 {
        (1 << (self.exponent - 1)) - 1
    }
    fn sign(self) -> u64 {
        1 << (self.bits - 1)
    }
    fn exp_mask(self) -> u64 {
        ((1 << self.exponent) - 1) << self.fraction
    }
    fn infinity(self, negative: bool) -> u64 {
        self.exp_mask() | if negative { self.sign() } else { 0 }
    }
    fn nan(self, negative: bool) -> u64 {
        self.infinity(negative) | (1 << (self.fraction - 1))
    }
    fn max_finite(self, negative: bool) -> u64 {
        (self.exp_mask() - 1) | if negative { self.sign() } else { 0 }
    }
}
#[derive(Clone, Copy)]
struct Number {
    negative: bool,
    mantissa: u64,
    quantum: i32,
    infinity: bool,
    nan: bool,
}
impl Number {
    fn zero(self) -> bool {
        self.mantissa == 0 && !self.infinity && !self.nan
    }
}
fn decode(raw: u64, f: Format) -> Number {
    let negative = raw & f.sign() != 0;
    let exp = (raw & f.exp_mask()) >> f.fraction;
    let frac = raw & ((1 << f.fraction) - 1);
    let special = exp == ((1 << f.exponent) - 1);
    Number {
        negative,
        mantissa: if exp == 0 {
            frac
        } else {
            frac | (1 << f.fraction)
        },
        quantum: if exp == 0 {
            1 - f.bias() - i32::from(f.fraction)
        } else {
            exp as i32 - f.bias() - i32::from(f.fraction)
        },
        infinity: special && frac == 0,
        nan: special && frac != 0,
    }
}
fn fp8(raw: u8, format: u8) -> Number {
    if format == 0 {
        return decode(
            raw.into(),
            Format {
                bits: 8,
                exponent: 5,
                fraction: 2,
            },
        );
    }
    if format == 1 {
        let f = Format {
            bits: 8,
            exponent: 4,
            fraction: 3,
        };
        let mut n = decode(raw.into(), f);
        n.nan = raw & 0x7f == 0x7f;
        n.infinity = false;
        return n;
    }
    Number {
        negative: raw & 0x80 != 0,
        mantissa: 0,
        quantum: 0,
        infinity: false,
        nan: true,
    }
}
fn rounded_rne(sum: Sum, f: Format, saturate: bool) -> u64 {
    if sum.magnitude.is_zero() {
        return 0;
    }
    let exponent = sum.magnitude.high_bit() + QUANTUM;
    let min_exp = 1 - f.bias();
    let effective_exp = exponent.max(min_exp);
    let quantum = effective_exp - i32::from(f.fraction);
    let discard = usize::try_from(quantum - QUANTUM).expect("nonnegative rounding quantum");
    let mut mantissa = sum.magnitude.shifted_low(discard);
    if discard != 0
        && sum.magnitude.bit(discard - 1)
        && (sum.magnitude.any_below(discard - 1) || mantissa & 1 != 0)
    {
        mantissa += 1;
    }
    let sign = if sum.negative { f.sign() } else { 0 };
    let biased = effective_exp + f.bias();
    let raw = mantissa + ((biased as u64 - 1) << f.fraction);
    if exponent > f.bias() || raw >= f.exp_mask() {
        if saturate {
            f.max_finite(sum.negative)
        } else {
            f.infinity(sum.negative)
        }
    } else {
        sign | raw
    }
}
/// Invalid width or element count for FP8DotAddFP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidFp8DotShape;
impl core::fmt::Display for InvalidFp8DotShape {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("FP8 dot shape must be M16/E1,2,4 or M32/E1,2,4,8")
    }
}
impl core::error::Error for InvalidFp8DotShape {}
/// Integer-only FP8DotAddFP value implementation. Inputs retain packed little
/// element order, already-effective FPCR and FPMR. No host FPU, FPSR or traps.
/// This is the value helper for `aarch64.fp8.dot_add`; FPCR.AH controls only the
/// architectural default-NaN sign. FIZ/FZ/FZ16 and AHP are ignored as specified.
/// FPMR.OSM saturates finite overflow; input infinities remain infinities.
pub fn fp8_dot_add(
    bits: u16,
    elements: u8,
    fpcr: u32,
    fpmr: u64,
    addend: u32,
    a: u64,
    b: u64,
) -> Result<u32, InvalidFp8DotShape> {
    if !matches!(bits, 16 | 32) || !matches!(elements, 1 | 2 | 4 | 8) || bits == 16 && elements == 8
    {
        return Err(InvalidFp8DotShape);
    }
    let f = if bits == 16 {
        Format {
            bits: 16,
            exponent: 5,
            fraction: 10,
        }
    } else {
        Format {
            bits: 32,
            exponent: 8,
            fraction: 23,
        }
    };
    let acc = decode(addend.into(), f);
    let mut any_nan = acc.nan;
    let mut positive_inf = acc.infinity && !acc.negative;
    let mut negative_inf = acc.infinity && acc.negative;
    let mut invalid = false;
    let mut same_zero = acc.zero();
    let mut sum = Sum::default();
    if !acc.nan && !acc.infinity {
        sum.add(
            acc.negative,
            Magnitude::scaled(acc.mantissa.into(), acc.quantum),
        );
    }
    let scale = ((fpmr >> 16) & if bits == 16 { 15 } else { 127 }) as i32;
    for i in 0..elements {
        let x = fp8((a >> (8 * i)) as u8, (fpmr & 7) as u8);
        let y = fp8((b >> (8 * i)) as u8, ((fpmr >> 3) & 7) as u8);
        let negative = x.negative ^ y.negative;
        let infinite = x.infinity || y.infinity;
        let zero = x.zero() || y.zero();
        any_nan |= x.nan || y.nan;
        invalid |= x.infinity && y.zero() || x.zero() && y.infinity;
        positive_inf |= infinite && !negative;
        negative_inf |= infinite && negative;
        same_zero &= zero && acc.negative == negative;
        if !x.nan && !y.nan && !infinite {
            sum.add(
                negative,
                Magnitude::scaled(
                    u128::from(x.mantissa) * u128::from(y.mantissa),
                    x.quantum + y.quantum - scale,
                ),
            );
        }
    }
    let result = if any_nan || invalid || positive_inf && negative_inf {
        f.nan(fpcr & 2 != 0)
    } else if positive_inf {
        f.infinity(false)
    } else if negative_inf {
        f.infinity(true)
    } else if same_zero {
        if acc.negative {
            f.sign()
        } else {
            0
        }
    } else {
        rounded_rne(sum, f, fpmr & (1 << 14) != 0)
    };
    Ok(result as u32)
}

const SINGLE: Format = Format {
    bits: 32,
    exponent: 8,
    fraction: 23,
};
const BFLOAT: Format = Format {
    bits: 16,
    exponent: 8,
    fraction: 7,
};
const HALF: Format = Format {
    bits: 16,
    exponent: 5,
    fraction: 10,
};
fn subnormal(raw: u64, f: Format) -> bool {
    raw & f.exp_mask() == 0 && raw & (f.sign() - 1) != 0
}
fn signaling(raw: u64, f: Format) -> bool {
    let n = decode(raw, f);
    n.nan && raw & (1 << (f.fraction - 1)) == 0
}
fn unpack(raw: u64, f: Format, fpcr: u32, bf: bool, status: &mut u32) -> Number {
    let mut n = decode(raw, f);
    if f.bits == 16 && !bf && fpcr & (1 << 26) != 0 {
        n.infinity = false;
        n.nan = false;
    }
    if subnormal(raw, f) {
        let flush = if f.bits == 16 && !bf {
            fpcr & (1 << 19) != 0
        } else {
            fpcr & 1 != 0 || fpcr & (1 << 24) != 0 && fpcr & 2 == 0
        };
        if flush {
            n.mantissa = 0;
            if (f.bits != 16 || bf) && fpcr & (1 << 24) != 0 && fpcr & 2 == 0 {
                *status |= 128;
            }
        }
    }
    n
}
fn magnitude(n: Number) -> Magnitude {
    Magnitude::scaled(n.mantissa.into(), n.quantum)
}
fn rounded(sum: Sum, f: Format, fpcr: u32, flush: bool, odd: bool) -> (u64, u32) {
    rounded_with(sum, f, fpcr, flush, odd, false)
}
fn rounded_with(sum: Sum, f: Format, fpcr: u32, flush: bool, odd: bool, away: bool) -> (u64, u32) {
    let sign = if sum.negative { f.sign() } else { 0 };
    if sum.magnitude.is_zero() {
        return (sign, 0);
    }
    let exponent = sum.magnitude.high_bit() + QUANTUM;
    let minimum = 1 - f.bias();
    let alt = fpcr & 2 != 0;
    if exponent < minimum && flush && !alt {
        return (sign, 8);
    }
    let effective = exponent.max(minimum);
    let discard = (effective - i32::from(f.fraction) - QUANTUM) as usize;
    let mut mantissa = sum.magnitude.shifted_low(discard);
    let inexact = sum.magnitude.any_below(discard);
    let mode = (fpcr >> 22) & 3;
    let up = !odd
        && match mode {
            0 => {
                discard != 0
                    && sum.magnitude.bit(discard - 1)
                    && (sum.magnitude.any_below(discard - 1) || mantissa & 1 != 0 || away)
            }
            1 => inexact && !sum.negative,
            2 => inexact && sum.negative,
            _ => false,
        };
    if up {
        mantissa += 1;
    }
    if odd && inexact {
        mantissa |= 1;
    }
    let biased = effective + f.bias();
    let raw = mantissa + ((biased as u64 - 1) << f.fraction);
    let tiny_after = raw < 1 << f.fraction;
    // AFP detects tininess after unconstrained rounding, whose exponent is
    // allowed below the format minimum. Rounding a subnormal to MinNorm does
    // not by itself clear that test (the constrained precision differs).
    let tiny_alternative = if alt && exponent < minimum {
        let free_discard = (exponent - i32::from(f.fraction) - QUANTUM) as usize;
        let mut free = sum.magnitude.shifted_low(free_discard);
        let free_inexact = sum.magnitude.any_below(free_discard);
        let free_up = !odd
            && match mode {
                0 => {
                    free_discard != 0
                        && sum.magnitude.bit(free_discard - 1)
                        && (sum.magnitude.any_below(free_discard - 1) || free & 1 != 0 || away)
                }
                1 => free_inexact && !sum.negative,
                2 => free_inexact && sum.negative,
                _ => false,
            };
        if free_up {
            free += 1;
        }
        exponent + i32::from(free >= 1u64 << (f.fraction + 1)) < minimum
    } else {
        tiny_after
    };
    if exponent < minimum && flush && alt && tiny_alternative {
        return (sign, 8 | 16);
    }
    let mut flags = if inexact { 16 } else { 0 };
    if (if alt {
        tiny_alternative
    } else {
        exponent < minimum
    }) && (inexact || fpcr & (1 << 11) != 0)
    {
        flags |= 8;
    }
    let alternative_half = f.exponent == 5 && f.bits == 16 && fpcr & (1 << 26) != 0;
    if alternative_half && (exponent > f.bias() + 1 || raw >= f.sign()) {
        return (sign | (f.sign() - 1), flags & !16 | 1);
    }
    if !alternative_half && (exponent > f.bias() || raw >= f.exp_mask()) {
        let inf = !odd && (mode == 0 || mode == 1 && !sum.negative || mode == 2 && sum.negative);
        return (
            if inf {
                f.infinity(sum.negative)
            } else {
                f.max_finite(sum.negative)
            },
            flags | 4 | 16,
        );
    }
    (sign | raw, flags)
}
fn compare_numbers(a: Number, b: Number) -> Ordering {
    if a.zero() && b.zero() {
        return Ordering::Equal;
    }
    if a.negative != b.negative {
        return if a.negative {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    let order = match (a.infinity, b.infinity) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => magnitude(a).compare(&magnitude(b)),
    };
    if a.negative {
        order.reverse()
    } else {
        order
    }
}
/// Exact ADD/SUB/MUL/FMA/MAX/MIN/MAXNUM/MINNUM over the declared format.
/// ARM status bits are returned separately; this function cannot trap.
#[allow(clippy::too_many_arguments)] // Explicit datatype, control and operand inputs.
fn operation(
    selector: u8,
    f: Format,
    bf: bool,
    fpcr: u32,
    acc: u64,
    a: u64,
    b: u64,
    alternate_minmax: bool,
) -> (u64, u32) {
    operation_with(
        selector,
        f,
        bf,
        fpcr,
        acc,
        a,
        b,
        alternate_minmax,
        false,
        false,
    )
}
#[allow(clippy::too_many_arguments)] // Explicit datatype, control and rounding inputs.
fn operation_with(
    selector: u8,
    f: Format,
    bf: bool,
    fpcr: u32,
    acc: u64,
    a: u64,
    b: u64,
    alternate_minmax: bool,
    odd: bool,
    away: bool,
) -> (u64, u32) {
    // FPUnpack/FPRound used by data processing ignore AHP. Only the
    // separate FP-to-FP conversion path observes alternative half precision.
    let fpcr = fpcr & !(1 << 26);
    let mut status = 0;
    let x = unpack(a, f, fpcr, bf, &mut status);
    let mut y = unpack(b, f, fpcr, bf, &mut status);
    let z = if selector == 3 {
        unpack(acc, f, fpcr, bf, &mut status)
    } else {
        decode(0, f)
    };
    let raw = if selector == 3 {
        vec![acc, a, b]
    } else {
        vec![a, b]
    };
    let alternative_half = f.exponent == 5 && f.bits == 16 && fpcr & (1 << 26) != 0;
    let mut nan = if alternative_half {
        None
    } else {
        raw.iter()
            .copied()
            .find(|&r| signaling(r, f))
            .or_else(|| raw.iter().copied().find(|&r| decode(r, f).nan))
    };
    if fpcr & 2 != 0 {
        if selector == 3 {
            if x.nan && (z.nan || y.nan) {
                nan = Some(a);
            } else if y.nan && z.nan {
                nan = Some(b);
            }
        } else if x.nan && y.nan {
            nan = Some(a);
        }
    }
    if matches!(selector, 6 | 7) && !signaling(a, f) && !signaling(b, f) && x.nan != y.nan {
        nan = None;
    }
    if matches!(selector, 4 | 5) && alternate_minmax && fpcr & 2 != 0 {
        if x.zero() && y.zero() {
            return (if y.negative { f.sign() } else { 0 }, status);
        }
        if x.nan || y.nan {
            return (
                if y.zero() {
                    if y.negative {
                        f.sign()
                    } else {
                        0
                    }
                } else {
                    b
                },
                status | 1,
            );
        }
    }
    let invalid_product =
        matches!(selector, 2 | 3) && (x.infinity && y.zero() || x.zero() && y.infinity);
    if let Some(n) = nan {
        // FPMulAdd: FPProcessNaNs3 handles signaling NaNs first (addend, op1,
        // op2); only a QUIET NaN addend with an inf*0 product then yields the
        // default NaN (and IOC). A signaling addend returns its quieted payload.
        let quiet_addend_invalid_product =
            selector == 3 && z.nan && !signaling(acc, f) && invalid_product && fpcr & 2 == 0;
        let invalid = raw.iter().any(|&r| signaling(r, f)) || quiet_addend_invalid_product;
        let result = if fpcr & (1 << 25) != 0 || quiet_addend_invalid_product {
            f.nan(fpcr & 2 != 0)
        } else {
            n | 1 << (f.fraction - 1)
        };
        return (result, status | u32::from(invalid));
    }
    let denormal_input =
        fpcr & 3 == 2 && (f.bits != 16 || bf) && raw.iter().any(|&r| subnormal(r, f));
    if matches!(selector, 4..=7) {
        if denormal_input {
            status |= 128;
        }
        let maximum = selector == 4 || selector == 6;
        let selected = if x.nan {
            y
        } else if y.nan || (compare_numbers(x, y) == Ordering::Greater) == maximum {
            x
        } else {
            y
        };
        if selected.infinity {
            return (f.infinity(selected.negative), status);
        }
        if selected.zero() {
            let negative = if x.zero() && y.zero() {
                if maximum {
                    x.negative && y.negative
                } else {
                    x.negative || y.negative
                }
            } else {
                selected.negative
            };
            return (if negative { f.sign() } else { 0 }, status);
        }
        let sum = Sum {
            negative: selected.negative,
            magnitude: magnitude(selected),
        };
        let flush = (if f.bits == 16 && !bf {
            fpcr & (1 << 19) != 0
        } else {
            fpcr & (1 << 24) != 0
        }) && !(alternate_minmax && fpcr & 2 != 0);
        let (value, flags) = rounded(sum, f, fpcr, flush, false);
        return (value, status | flags);
    }
    if selector == 1 {
        y.negative = !y.negative;
    }
    let product = selector == 2 || selector == 3;
    let p_negative = x.negative ^ y.negative;
    let invalid = invalid_product
        || if product {
            selector == 3 && z.infinity && (x.infinity || y.infinity) && z.negative != p_negative
        } else {
            x.infinity && y.infinity && x.negative != y.negative
        };
    if invalid {
        return (f.nan(fpcr & 2 != 0), status | 1);
    }
    // FPProcessDenorms also runs for valid operations that return infinity.
    if denormal_input {
        status |= 128;
    }
    let (mut sum, same_zero, sign_zero) = if product {
        if x.infinity || y.infinity {
            return (f.infinity(p_negative), status);
        }
        if z.infinity {
            return (f.infinity(z.negative), status);
        }
        let mut sum = Sum::default();
        sum.add(
            p_negative,
            Magnitude::scaled(
                u128::from(x.mantissa) * u128::from(y.mantissa),
                x.quantum + y.quantum,
            ),
        );
        if selector == 3 {
            sum.add(z.negative, magnitude(z));
        }
        (
            sum,
            (x.zero() || y.zero()) && (selector == 2 || z.zero() && z.negative == p_negative),
            p_negative,
        )
    } else {
        if x.infinity {
            return (f.infinity(x.negative), status);
        }
        if y.infinity {
            return (f.infinity(y.negative), status);
        }
        let mut sum = Sum::default();
        sum.add(x.negative, magnitude(x));
        sum.add(y.negative, magnitude(y));
        (
            sum,
            x.zero() && y.zero() && x.negative == y.negative,
            x.negative,
        )
    };
    if sum.magnitude.is_zero() {
        sum.negative = if same_zero {
            sign_zero
        } else {
            fpcr >> 22 & 3 == 2
        };
    }
    let flush = if f.bits == 16 && !bf {
        fpcr & (1 << 19) != 0
    } else {
        fpcr & (1 << 24) != 0
    };
    let (value, flags) = rounded_with(sum, f, fpcr, flush, odd, away);
    (value, status | flags)
}
/// `aarch64.fp.half.dot`: fused two-way FP16 products, rounded to FP32 once.
pub fn half_dot(fpcr: u32, a: u32, b: u32) -> u64 {
    let fpcr = fpcr & !(1 << 26);
    dot(fpcr & !(1 << 26), HALF, false, a, b)
}
/// Exact half-to-single widening FMA, including FZ16 and alternative half.
pub fn half_multiply_add(flags: u16, fpcr: u32, acc: u32, mut a: u16, b: u16) -> Option<u64> {
    let fpcr = fpcr & !(1 << 26);
    if flags & !2 != 0 {
        return None;
    }
    if flags & 2 != 0 && !(fpcr & 2 != 0 && fpcr & (1 << 26) == 0 && decode(a.into(), HALF).nan) {
        a ^= 0x8000;
    }
    let convert = |raw: u16| {
        let mut ignored = 0;
        let n = unpack(raw.into(), HALF, fpcr, false, &mut ignored);
        if n.nan {
            SINGLE.infinity(n.negative) | (u64::from(raw & 1023) << 13)
        } else if n.infinity {
            SINGLE.infinity(n.negative)
        } else if n.zero() {
            if n.negative {
                SINGLE.sign()
            } else {
                0
            }
        } else {
            rounded(
                Sum {
                    negative: n.negative,
                    magnitude: magnitude(n),
                },
                SINGLE,
                0,
                false,
                false,
            )
            .0
        }
    };
    let (value, status) = operation(
        3,
        SINGLE,
        false,
        fpcr,
        acc.into(),
        convert(a),
        convert(b),
        false,
    );
    Some(value | u64::from(status) << 32)
}
fn dot(fpcr: u32, f: Format, bf: bool, a: u32, b: u32) -> u64 {
    let raw = [
        a as u16 as u64,
        (a >> 16) as u64,
        b as u16 as u64,
        (b >> 16) as u64,
    ];
    let mut status = 0;
    let n = raw.map(|r| unpack(r, f, fpcr, bf, &mut status));
    if let Some(r) = raw
        .iter()
        .copied()
        .find(|&r| signaling(r, f))
        .or_else(|| raw.iter().copied().find(|&r| decode(r, f).nan))
    {
        status |= u32::from(raw.iter().any(|&r| signaling(r, f)));
        let value = if fpcr & (1 << 25) != 0 {
            SINGLE.nan(fpcr & 2 != 0)
        } else {
            let sign = if r & f.sign() != 0 { SINGLE.sign() } else { 0 };
            sign | SINGLE.exp_mask()
                | ((r & ((1 << f.fraction) - 1)) << (23 - f.fraction))
                | (1 << 22)
        };
        return value | u64::from(status) << 32;
    }
    let mut sum = Sum::default();
    let mut inf: Option<bool> = None;
    let mut zero_sign: Option<bool> = None;
    let mut same_zeros = true;
    for i in 0..2 {
        let x = n[i];
        let y = n[i + 2];
        let negative = x.negative ^ y.negative;
        if x.infinity && y.zero()
            || y.infinity && x.zero()
            || (x.infinity || y.infinity) && inf.is_some_and(|s| s != negative)
        {
            return SINGLE.nan(fpcr & 2 != 0) | u64::from(status | 1) << 32;
        }
        if x.infinity || y.infinity {
            inf = Some(negative);
        }
        same_zeros &= (x.zero() || y.zero()) && zero_sign.is_none_or(|s| s == negative);
        zero_sign = Some(negative);
        if !x.infinity && !y.infinity {
            sum.add(
                negative,
                Magnitude::scaled(
                    u128::from(x.mantissa) * u128::from(y.mantissa),
                    x.quantum + y.quantum,
                ),
            );
        }
    }
    if let Some(sign) = inf {
        return SINGLE.infinity(sign) | u64::from(status) << 32;
    }
    if sum.magnitude.is_zero() {
        sum.negative = if same_zeros {
            zero_sign.unwrap_or(false)
        } else {
            fpcr >> 22 & 3 == 2
        };
    }
    let (value, flags) = rounded(sum, SINGLE, fpcr, fpcr & (1 << 24) != 0, false);
    value | u64::from(status | flags) << 32
}
fn standard_bfloat(selector: u8, a: u32, b: u32, fpcr: u32) -> u32 {
    let mut x = decode(a.into(), SINGLE);
    let mut y = decode(b.into(), SINGLE);
    if subnormal(a.into(), SINGLE) {
        x.mantissa = 0;
    }
    if subnormal(b.into(), SINGLE) {
        y.mantissa = 0;
    }
    if x.nan || y.nan {
        return SINGLE.nan(fpcr & 2 != 0) as u32;
    }
    let product = selector == 2;
    let sign = x.negative ^ y.negative;
    if product && (x.infinity && y.zero() || y.infinity && x.zero())
        || !product && x.infinity && y.infinity && x.negative != y.negative
    {
        return SINGLE.nan(fpcr & 2 != 0) as u32;
    }
    if x.infinity || y.infinity {
        return SINGLE.infinity(if product {
            sign
        } else if x.infinity {
            x.negative
        } else {
            y.negative
        }) as u32;
    }
    let mut sum = Sum::default();
    if product {
        sum.add(
            sign,
            Magnitude::scaled(
                u128::from(x.mantissa) * u128::from(y.mantissa),
                x.quantum + y.quantum,
            ),
        );
    } else {
        sum.add(x.negative, magnitude(x));
        sum.add(y.negative, magnitude(y));
    }
    if sum.magnitude.is_zero() {
        return if (product && sign)
            || (!product && x.zero() && y.zero() && x.negative && y.negative)
        {
            1 << 31
        } else {
            0
        };
    }
    if sum.magnitude.high_bit() + QUANTUM < -126 {
        return if sum.negative { 1 << 31 } else { 0 };
    }
    // BFRound uses round-to-odd and fixed infinity overflow.
    let (value, flags) = rounded(sum, SINGLE, 0, false, true);
    if flags & 4 != 0 {
        SINGLE.infinity(sum.negative) as u32
    } else {
        value as u32
    }
}
/// Integer-only implementation of the complete BF16 selector contract.
/// The caller supplies effective AFP/EBF controls. Flags bit0 selects ZA;
/// bit1 negates the product. Low32=result, high32=ARM cumulative status.
pub fn bfloat_operation(
    selector: u8,
    flags: u16,
    mut fpcr: u32,
    acc: u32,
    a: u32,
    b: u32,
) -> Option<u64> {
    if selector > 11 || flags & !3 != 0 {
        return None;
    }
    let za = flags & 1 != 0;
    let a = if flags & 2 != 0
        && !(fpcr & 2 != 0 && selector != 8 && decode(a as u16 as u64, BFLOAT).nan)
    {
        a ^ if selector == 8 { 0x80008000 } else { 0x8000 }
    } else {
        a
    };
    if selector == 8 {
        let product = if fpcr & (1 << 13) == 0 {
            let p = standard_bfloat(2, (a as u16 as u32) << 16, (b as u16 as u32) << 16, fpcr);
            let q = standard_bfloat(2, a & 0xffff0000, b & 0xffff0000, fpcr);
            standard_bfloat(0, p, q, fpcr)
        } else {
            dot(fpcr | (1 << 25), BFLOAT, true, a, b) as u32
        };
        return Some(if fpcr & (1 << 13) == 0 {
            standard_bfloat(0, acc, product, fpcr) as u64
        } else {
            operation(
                0,
                SINGLE,
                false,
                fpcr | (1 << 25),
                0,
                acc.into(),
                product.into(),
                false,
            )
            .0
        });
    }
    if selector == 9 {
        if za {
            fpcr |= 1 << 25;
        }
        let alt = fpcr & 2 != 0;
        if alt && !za {
            fpcr = (fpcr & !(3 << 22)) | (1 << 24) | 1;
        }
        let (value, status) = operation(
            3,
            SINGLE,
            false,
            fpcr,
            acc.into(),
            (a as u16 as u64) << 16,
            (b as u16 as u64) << 16,
            false,
        );
        return Some(value | u64::from(if za || alt { 0 } else { status }) << 32);
    }
    if za && selector == 3 {
        fpcr |= 1 << 25;
    }
    let op = match selector {
        10 => 6,
        11 => 7,
        _ => selector,
    };
    let (value, status) = operation(
        op,
        BFLOAT,
        true,
        fpcr,
        acc as u16 as u64,
        a as u16 as u64,
        b as u16 as u64,
        matches!(selector, 4 | 5),
    );
    Some(value | u64::from(if za && selector == 3 { 0 } else { status }) << 32)
}
/// Pure MemAtomicFP datatype arithmetic; no FPSR or trap effects.
pub fn atomic_operation(
    selector: u8,
    bfloat: bool,
    bits: u16,
    fpcr: u32,
    old: u64,
    source: u64,
) -> Option<u64> {
    if selector > 4 {
        return None;
    }
    let f = match (bits, bfloat) {
        (16, true) => BFLOAT,
        (16, false) => HALF,
        (32, false) => SINGLE,
        (64, false) => Format {
            bits: 64,
            exponent: 11,
            fraction: 52,
        },
        _ => return None,
    };
    let op = [0, 4, 5, 6, 7][selector as usize];
    Some(operation(op, f, bfloat, fpcr, 0, old, source, false).0)
}
fn vendor_format(bits: u16, bf: bool) -> Format {
    match (bits, bf) {
        (16, true) => BFLOAT,
        (16, false) => HALF,
        (32, false) => SINGLE,
        (64, false) => Format {
            bits: 64,
            exponent: 11,
            fraction: 52,
        },
        _ => unreachable!("validated vendor datatype"),
    }
}
fn ieee_format(bits: u16) -> Option<Format> {
    Some(match bits {
        16 => HALF,
        32 => SINGLE,
        64 => Format {
            bits: 64,
            exponent: 11,
            fraction: 52,
        },
        _ => return None,
    })
}
fn rounding_control(mut fpcr: u32, round: architectura_core::RoundMode) -> (u32, bool, bool) {
    use architectura_core::RoundMode as R;
    let mode = match round {
        R::Dynamic => return (fpcr, false, false),
        R::Up => 1,
        R::Down => 2,
        R::Zero | R::Odd => 3,
        _ => 0,
    };
    fpcr = (fpcr & !(3 << 22)) | (mode << 22);
    (fpcr, round == R::Odd, round == R::NearestAway)
}
fn flush_output(f: Format, fpcr: u32) -> bool {
    fpcr & (1 << if f.bits == 16 { 19 } else { 24 }) != 0
}
fn nan_value(raw: u64, f: Format, fpcr: u32) -> u64 {
    if fpcr & (1 << 25) != 0 {
        f.nan(fpcr & 2 != 0)
    } else {
        raw | 1 << (f.fraction - 1)
    }
}
/// Guest IEEE arithmetic returns ARM status without mutating FPSR or trapping.
pub fn ieee_binary(
    op: architectura_core::FpOp,
    bits: u16,
    fpcr: u32,
    round: architectura_core::RoundMode,
    a: u64,
    b: u64,
) -> Option<(u64, u32)> {
    let fpcr = fpcr & !(1 << 26);
    use architectura_core::FpOp as O;
    let f = ieee_format(bits)?;
    let (fpcr, odd, away) = rounding_control(fpcr, round);
    let selector = match op {
        O::Add => Some(0),
        O::Sub => Some(1),
        O::Mul => Some(2),
        O::Min => Some(5),
        O::Max => Some(4),
        O::MinNm => Some(7),
        O::MaxNm => Some(6),
        _ => None,
    };
    if let Some(selector) = selector {
        return Some(operation_with(
            selector, f, false, fpcr, 0, a, b, true, odd, away,
        ));
    }
    let mut status = 0;
    let x = unpack(a, f, fpcr, false, &mut status);
    let y = unpack(b, f, fpcr, false, &mut status);
    let nan = if fpcr & 2 != 0 && x.nan && y.nan {
        Some(a)
    } else {
        [a, b]
            .into_iter()
            .find(|&r| signaling(r, f))
            .or_else(|| [a, b].into_iter().find(|&r| decode(r, f).nan))
    };
    if let Some(nan) = nan.filter(|_| x.nan || y.nan) {
        return Some((
            nan_value(nan, f, fpcr),
            status | u32::from(signaling(a, f) || signaling(b, f)),
        ));
    }
    let sign = x.negative ^ y.negative;
    if op == O::MulX {
        if x.infinity && y.zero() || y.infinity && x.zero() {
            return Some((
                ((f.bias() + 1) as u64) << f.fraction | if sign { f.sign() } else { 0 },
                status,
            ));
        }
        return Some(operation(2, f, false, fpcr, 0, a, b, false));
    }
    if op == O::Div {
        // FPDiv skips FPProcessDenorms when the divisor is zero.
        if !y.zero() && bits != 16 && fpcr & 3 == 2 && (subnormal(a, f) || subnormal(b, f)) {
            status |= 128;
        }
        if x.infinity && y.infinity || x.zero() && y.zero() {
            return Some((f.nan(fpcr & 2 != 0), status | 1));
        }
        if x.infinity || y.zero() {
            return Some((f.infinity(sign), status | if x.infinity { 0 } else { 2 }));
        }
        if x.zero() || y.infinity {
            return Some((if sign { f.sign() } else { 0 }, status));
        }
        let scale =
            i32::from(f.fraction) + 4 + y.mantissa.ilog2() as i32 - x.mantissa.ilog2() as i32;
        let numerator = u128::from(x.mantissa) << scale;
        let denominator = u128::from(y.mantissa);
        let mut mantissa = numerator / denominator;
        if !numerator.is_multiple_of(denominator) {
            mantissa |= 1;
        }
        let sum = Sum {
            negative: sign,
            magnitude: Magnitude::scaled(mantissa, x.quantum - y.quantum - scale),
        };
        let (value, flags) = rounded_with(sum, f, fpcr, flush_output(f, fpcr), odd, away);
        return Some((value, status | flags));
    }
    if op == O::Rem {
        if x.infinity || y.zero() {
            return Some((f.nan(fpcr & 2 != 0), status | 1));
        }
        if x.zero() || y.infinity {
            return Some((a, status));
        }
        let (mantissa, quantum) = if x.quantum >= y.quantum {
            let mut remainder = u128::from(x.mantissa) % u128::from(y.mantissa);
            for _ in 0..x.quantum - y.quantum {
                remainder = (remainder * 2) % u128::from(y.mantissa);
            }
            (remainder, y.quantum)
        } else {
            let shift = y.quantum - x.quantum;
            if shift >= 64 {
                return Some((a, status));
            }
            (
                u128::from(x.mantissa) % (u128::from(y.mantissa) << shift),
                x.quantum,
            )
        };
        let (value, flags) = rounded(
            Sum {
                negative: x.negative,
                magnitude: Magnitude::scaled(mantissa, quantum),
            },
            f,
            fpcr,
            flush_output(f, fpcr),
            false,
        );
        return Some((value, status | flags));
    }
    None
}
pub fn ieee_fma(
    bits: u16,
    fpcr: u32,
    round: architectura_core::RoundMode,
    a: u64,
    b: u64,
    acc: u64,
) -> Option<(u64, u32)> {
    let f = ieee_format(bits)?;
    let (fpcr, odd, away) = rounding_control(fpcr, round);
    Some(operation_with(
        3, f, false, fpcr, acc, a, b, false, odd, away,
    ))
}
/// Exact square root with three-plus guard bits and a sticky remainder.
pub fn ieee_sqrt(
    bits: u16,
    fpcr: u32,
    round: architectura_core::RoundMode,
    raw: u64,
) -> Option<(u64, u32)> {
    let fpcr = fpcr & !(1 << 26);
    let f = ieee_format(bits)?;
    let (fpcr, odd, away) = rounding_control(fpcr, round);
    let mut status = 0;
    let n = unpack(raw, f, fpcr, false, &mut status);
    if n.nan {
        return Some((
            nan_value(raw, f, fpcr),
            status | u32::from(signaling(raw, f)),
        ));
    }
    if n.zero() {
        return Some((if n.negative { f.sign() } else { 0 }, status));
    }
    if n.negative {
        return Some((f.nan(fpcr & 2 != 0), status | 1));
    }
    if n.infinity {
        return Some((f.infinity(false), status));
    }
    let mut shift = 2 * (i32::from(f.fraction) + 4) - n.mantissa.ilog2() as i32;
    if (n.quantum - shift) & 1 != 0 {
        shift += 1;
    }
    let radicand = u128::from(n.mantissa) << shift;
    let mut root = 1u128 << (128 - radicand.leading_zeros()).div_ceil(2);
    loop {
        let next = (root + radicand / root) / 2;
        if next >= root {
            break;
        }
        root = next;
    }
    if root * root != radicand {
        root |= 1;
    }
    let (value, flags) = rounded_with(
        Sum {
            negative: false,
            magnitude: Magnitude::scaled(root, (n.quantum - shift) / 2),
        },
        f,
        fpcr,
        flush_output(f, fpcr),
        odd,
        away,
    );
    if bits != 16 && fpcr & 3 == 2 && subnormal(raw, f) {
        status |= 128;
    }
    Some((value, status | flags))
}
pub fn ieee_convert(
    from: u16,
    to: u16,
    fpcr: u32,
    round: architectura_core::RoundMode,
    raw: u64,
) -> Option<(u64, u32)> {
    let fpcr = fpcr & !(1 << 19);
    let input = ieee_format(from)?;
    let output = ieee_format(to)?;
    let (fpcr, odd, away) = rounding_control(fpcr, round);
    let mut status = 0;
    let n = unpack(raw, input, fpcr, false, &mut status);
    let ahp = to == 16 && fpcr & (1 << 26) != 0;
    if n.nan {
        if ahp {
            return Some((if n.negative { output.sign() } else { 0 }, status | 1));
        }
        let payload = raw & ((1 << input.fraction) - 1);
        let payload = if output.fraction >= input.fraction {
            payload << (output.fraction - input.fraction)
        } else {
            payload >> (input.fraction - output.fraction)
        };
        return Some((
            if fpcr & (1 << 25) != 0 {
                output.nan(fpcr & 2 != 0)
            } else {
                output.infinity(n.negative) | payload | 1 << (output.fraction - 1)
            },
            status | u32::from(signaling(raw, input)),
        ));
    }
    if n.infinity {
        return Some((
            if ahp {
                (if n.negative { output.sign() } else { 0 }) | (output.sign() - 1)
            } else {
                output.infinity(n.negative)
            },
            status | u32::from(ahp),
        ));
    }
    let (value, flags) = rounded_with(
        Sum {
            negative: n.negative,
            magnitude: magnitude(n),
        },
        output,
        fpcr,
        flush_output(output, fpcr),
        odd,
        away,
    );
    if from != 16 && fpcr & 3 == 2 && subnormal(raw, input) {
        status |= 128;
    }
    Some((value, status | flags))
}
fn integer_round(n: Number, round: architectura_core::RoundMode) -> (u128, bool) {
    use architectura_core::RoundMode as R;
    if n.mantissa == 0 {
        return (0, false);
    }
    if n.quantum >= 0 {
        return (
            if n.quantum + n.mantissa.ilog2() as i32 >= 128 {
                u128::MAX
            } else {
                u128::from(n.mantissa) << n.quantum
            },
            false,
        );
    }
    let shift = (-n.quantum) as u32;
    let mut value = if shift >= 64 { 0 } else { n.mantissa >> shift } as u128;
    let remainder = if shift >= 64 {
        n.mantissa
    } else {
        n.mantissa & ((1 << shift) - 1)
    };
    let half = shift <= 64 && remainder & (1u64 << (shift - 1)) != 0;
    let below = if shift > 64 {
        remainder != 0
    } else {
        remainder & ((1u64 << (shift - 1)) - 1) != 0
    };
    let up = match round {
        R::Nearest => half && (below || value & 1 != 0),
        R::NearestAway => half,
        R::Up => remainder != 0 && !n.negative,
        R::Down => remainder != 0 && n.negative,
        _ => false,
    };
    if up {
        value += 1;
    }
    if round == R::Odd && remainder != 0 {
        value |= 1;
    }
    (value, remainder != 0)
}
fn effective_round(round: architectura_core::RoundMode, fpcr: u32) -> architectura_core::RoundMode {
    use architectura_core::RoundMode as R;
    if round != R::Dynamic {
        return round;
    }
    match fpcr >> 22 & 3 {
        0 => R::Nearest,
        1 => R::Up,
        2 => R::Down,
        _ => R::Zero,
    }
}
pub fn ieee_to_integer(
    from: u16,
    to: u16,
    signed: bool,
    fpcr: u32,
    round: architectura_core::RoundMode,
    raw: u64,
) -> Option<(u64, u32)> {
    ieee_to_fixed(from, to, 0, signed, fpcr, round, raw)
}
pub fn ieee_to_fixed(
    from: u16,
    to: u16,
    fbits: u16,
    signed: bool,
    fpcr: u32,
    round: architectura_core::RoundMode,
    raw: u64,
) -> Option<(u64, u32)> {
    let fpcr = fpcr & !(1 << 26);
    if to == 0 || to > 64 || fbits > 64 {
        return None;
    }
    let f = ieee_format(from)?;
    let mut status = 0;
    let mut n = unpack(raw, f, fpcr, false, &mut status);
    let high = 1u128 << (to - u16::from(signed));
    let low = if signed { high } else { 0 };
    if n.nan {
        return Some((0, status | 1));
    }
    n.quantum += i32::from(fbits);
    let (value, inexact) = integer_round(n, effective_round(round, fpcr));
    let invalid = n.infinity
        || if n.negative {
            value > low
        } else {
            value >= high
        };
    if invalid {
        return Some((
            if n.negative {
                if signed {
                    high as u64
                } else {
                    0
                }
            } else {
                (high - 1) as u64
            },
            status | 1,
        ));
    }
    let mask = if to == 64 { u64::MAX } else { (1 << to) - 1 };
    let result = if n.negative {
        0u64.wrapping_sub(value as u64)
    } else {
        value as u64
    } & mask;
    // FPToFixed suppresses input-denormal exceptions in alternative FP mode.
    Some((result, status | if inexact { 16 } else { 0 }))
}
pub fn ieee_from_integer(
    from: u16,
    to: u16,
    signed: bool,
    fpcr: u32,
    round: architectura_core::RoundMode,
    raw: u64,
) -> Option<(u64, u32)> {
    ieee_from_fixed(from, to, 0, signed, fpcr, round, raw)
}
pub fn ieee_from_fixed(
    from: u16,
    to: u16,
    fbits: u16,
    signed: bool,
    fpcr: u32,
    round: architectura_core::RoundMode,
    raw: u64,
) -> Option<(u64, u32)> {
    let fpcr = fpcr & !(1 << 26);
    if from == 0 || from > 64 || fbits > 64 {
        return None;
    }
    let f = ieee_format(to)?;
    let mask = if from == 64 {
        u64::MAX
    } else {
        (1 << from) - 1
    };
    let raw = raw & mask;
    let negative = signed && raw >> (from - 1) != 0;
    let magnitude = if negative {
        0u64.wrapping_sub(raw) & mask
    } else {
        raw
    };
    let (fpcr, odd, away) = rounding_control(fpcr, round);
    Some(rounded_with(
        Sum {
            negative,
            magnitude: Magnitude::scaled(magnitude.into(), -i32::from(fbits)),
        },
        f,
        fpcr,
        flush_output(f, fpcr),
        odd,
        away,
    ))
}
pub fn ieee_integral(
    bits: u16,
    fpcr: u32,
    round: architectura_core::RoundMode,
    raw: u64,
) -> Option<(u64, u32)> {
    let fpcr = fpcr & !(1 << 26);
    let f = ieee_format(bits)?;
    let mut status = 0;
    let n = unpack(raw, f, fpcr, false, &mut status);
    if n.nan {
        return Some((
            nan_value(raw, f, fpcr),
            status | u32::from(signaling(raw, f)),
        ));
    }
    if n.infinity || n.quantum >= 0 {
        return Some((raw, status));
    }
    let (value, inexact) = integer_round(n, effective_round(round, fpcr));
    let (value, _) = rounded(
        Sum {
            negative: n.negative,
            magnitude: Magnitude::scaled(value, 0),
        },
        f,
        fpcr,
        false,
        false,
    );
    Some((value, status | if inexact { 16 } else { 0 }))
}
pub fn ieee_compare(
    predicate: architectura_core::FpCmp,
    bits: u16,
    fpcr: u32,
    a: u64,
    b: u64,
) -> Option<(u64, u32)> {
    let fpcr = fpcr & !(1 << 26);
    use architectura_core::FpCmp as C;
    let f = ieee_format(bits)?;
    let mut status = 0;
    let x = unpack(a, f, fpcr, false, &mut status);
    let y = unpack(b, f, fpcr, false, &mut status);
    let nan = x.nan || y.nan;
    let order = if nan {
        None
    } else {
        Some(compare_numbers(x, y))
    };
    let value = match predicate {
        C::Oeq => order == Some(Ordering::Equal),
        C::One => !nan && order != Some(Ordering::Equal),
        C::Olt => order == Some(Ordering::Less),
        C::Ole => !nan && order != Some(Ordering::Greater),
        C::Ogt => order == Some(Ordering::Greater),
        C::Oge => !nan && order != Some(Ordering::Less),
        C::Ord => !nan,
        C::Uno => nan,
        C::Ueq => nan || order == Some(Ordering::Equal),
        C::Une => nan || order != Some(Ordering::Equal),
        _ => return None,
    };
    if nan && (signaling(a, f) || signaling(b, f)) {
        status |= 1;
    }
    Some((u64::from(value), status))
}
pub fn ieee_sign(bits: u16, fpcr: u32, negate: bool, raw: u64) -> Option<(u64, u32)> {
    let f = ieee_format(bits)?;
    // FPAbs and FPNeg inspect the classification only to preserve a NaN in
    // AH mode. Even a subnormal classified as zero under FIZ keeps its bits.
    if fpcr & 2 != 0 && decode(raw, f).nan {
        return Some((raw, 0));
    }
    Some((
        if negate {
            raw ^ f.sign()
        } else {
            raw & !f.sign()
        },
        0,
    ))
}
pub(crate) fn vendor_alu(mode: u8, bits: u16, bf: bool, mut x: u64, y: u64, z: u64) -> u64 {
    let f = vendor_format(bits, bf);
    let fpcr = if bf { 1 << 25 } else { 0 };
    match mode {
        0 | 1 => {
            if mode == 1 {
                x ^= f.sign();
            }
            operation(3, f, bf, fpcr, z, x, y, false).0
        }
        4 => {
            let zero = if bf {
                x == 0 || (x as u16 as i16) <= -128
            } else {
                !decode(x, f).nan
                    && compare_numbers(decode(x, f), decode(0, f)) != Ordering::Greater
            };
            if zero {
                0
            } else {
                y
            }
        }
        5 => operation(5, f, bf, fpcr, 0, x, z, false).0,
        7 => operation(4, f, bf, fpcr, 0, x, z, false).0,
        10 => operation(2, f, bf, fpcr, 0, x, y, false).0,
        11 => operation(0, f, bf, fpcr, 0, z, x, false).0,
        12 => operation(0, f, bf, fpcr, 0, z, y, false).0,
        _ => z,
    }
}
pub(crate) fn vendor_convert(raw: u64, from: u16, to: u16, from_bf: bool, to_bf: bool) -> u64 {
    let input = vendor_format(from, from_bf);
    let output = vendor_format(to, to_bf);
    let n = decode(raw, input);
    if n.nan {
        if from_bf || to_bf {
            return output.nan(false);
        }
        let payload = raw & ((1 << input.fraction) - 1);
        let payload = if output.fraction > input.fraction {
            payload << (output.fraction - input.fraction)
        } else {
            payload >> (input.fraction - output.fraction)
        };
        return output.infinity(n.negative) | payload | 1 << (output.fraction - 1);
    }
    if n.infinity {
        return output.infinity(n.negative);
    }
    if n.zero() {
        return if n.negative { output.sign() } else { 0 };
    }
    rounded(
        Sum {
            negative: n.negative,
            magnitude: magnitude(n),
        },
        output,
        0,
        false,
        false,
    )
    .0
}
pub(crate) fn vendor_compare(a: u64, b: u64, bits: u16, bf: bool) -> Option<Ordering> {
    let f = vendor_format(bits, bf);
    let x = decode(a, f);
    let y = decode(b, f);
    if x.nan || y.nan {
        None
    } else {
        Some(compare_numbers(x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ieee_values_match_independent_fraction_fixtures() {
        use architectura_core::{FpOp, RoundMode};
        let mut count = 0;
        for row in include_str!("../../tests/arm64/fixtures/ieee_values.csv")
            .lines()
            .filter(|r| !r.starts_with('#'))
        {
            let columns = row.split(',').collect::<Vec<_>>();
            let hex = |n| u64::from_str_radix(columns[n], 16).unwrap();
            let bits = columns[0].parse().unwrap();
            let round = match columns[2] {
                "0" => RoundMode::Nearest,
                "1" => RoundMode::Up,
                "2" => RoundMode::Down,
                "3" => RoundMode::Zero,
                _ => unreachable!(),
            };
            let actual = if columns[1] == "fma" {
                ieee_fma(bits, 0, round, hex(3), hex(4), hex(5))
            } else {
                ieee_binary(
                    match columns[1] {
                        "add" => FpOp::Add,
                        "sub" => FpOp::Sub,
                        "mul" => FpOp::Mul,
                        "div" => FpOp::Div,
                        _ => unreachable!(),
                    },
                    bits,
                    0,
                    round,
                    hex(3),
                    hex(4),
                )
            }
            .unwrap();
            assert_eq!(actual, (hex(6), hex(7) as u32), "{row}");
            count += 1;
        }
        assert_eq!(count, 1440);
    }
    #[test]
    fn alternative_fp_sign_operations_keep_subnormal_payloads() {
        for (bits, sign, qnan) in [
            (16, 0x8000, 0xfe01),
            (32, 0x8000_0000, 0xffc0_0001),
            (64, 1 << 63, 0xfff8_0000_0000_0001),
        ] {
            let fpcr = 3 | (1 << 19); // AH, FIZ and FZ16.
            assert_eq!(ieee_sign(bits, fpcr, true, 1), Some((sign | 1, 0)));
            assert_eq!(ieee_sign(bits, fpcr, false, sign | 1), Some((1, 0)));
            assert_eq!(ieee_sign(bits, fpcr, false, qnan), Some((qnan, 0)));
        }
    }

    #[test]
    fn alternative_fp_denormal_status_for_integer_conversion_and_infinity() {
        use architectura_core::{FpOp, RoundMode as R};
        let infinity = f64::INFINITY.to_bits();
        let ah = 2;
        // A nonzero subnormal rounds up to 1 with IXC; FPToFixed skips IDC.
        assert_eq!(ieee_to_integer(64, 32, false, ah, R::Up, 1), Some((1, 16)));
        assert_eq!(
            ieee_to_fixed(32, 64, 7, true, ah, R::Zero, 1),
            Some((0, 16))
        );
        assert_eq!(
            ieee_to_integer(32, 32, true, 1 << 24, R::Zero, 1),
            Some((0, 128))
        );
        // Infinity results still process the denormal input in AH mode.
        for op in [FpOp::Add, FpOp::Mul, FpOp::MulX, FpOp::Div] {
            assert_eq!(
                ieee_binary(op, 64, ah, R::Nearest, infinity, 1),
                Some((infinity, 128))
            );
        }
        assert_eq!(
            ieee_binary(FpOp::Div, 64, ah, R::Nearest, 1, 0),
            Some((infinity, 2))
        );
        assert_eq!(
            ieee_fma(64, ah, R::Nearest, infinity, 1, 0),
            Some((infinity, 128))
        );
    }

    #[test]
    fn ieee_half_controls_fusion_and_special_values() {
        use architectura_core::{FpOp, RoundMode as R};
        assert_eq!(
            ieee_binary(FpOp::Add, 16, 1 << 26, R::Nearest, 0x7c00, 0x3c00),
            Some((0x7c00, 0))
        );
        assert_eq!(
            ieee_convert(16, 32, 1 << 26, R::Nearest, 0x7c00),
            Some((0x47800000, 0))
        );
        assert_eq!(
            ieee_convert(16, 32, 1 << 19, R::Nearest, 1),
            Some((0x33800000, 0))
        );
        assert_eq!(
            ieee_binary(FpOp::Add, 16, 1 << 19, R::Nearest, 1, 0),
            Some((0, 0))
        );
        assert_eq!(
            ieee_fma(32, 0, R::Nearest, 0x3f800001, 0x3f7ffffe, 0xbf800000),
            Some((0xa8800000, 0))
        );
        assert_eq!(
            ieee_fma(
                64,
                0,
                R::Nearest,
                0x3ff0000000000001,
                0x3feffffffffffffe,
                0xbff0000000000000
            ),
            Some((0xb970000000000000, 0))
        );
        assert_eq!(
            ieee_sqrt(32, 0, R::Nearest, 0x40000000),
            Some((0x3fb504f3, 16))
        );
        assert_eq!(
            ieee_binary(
                FpOp::Div,
                64,
                0,
                R::Nearest,
                0x3ff0000000000000,
                0x4008000000000000
            ),
            Some((0x3fd5555555555555, 16))
        );
        assert_eq!(
            ieee_to_integer(32, 32, true, 0, R::Nearest, 0x3fc00000),
            Some((2, 16))
        );
        assert_eq!(
            ieee_binary(FpOp::Mul, 32, 0, R::Nearest, 0x7f800000, 0),
            Some((0x7fc00000, 1))
        );
        assert_eq!(
            ieee_binary(FpOp::Mul, 32, 2, R::Nearest, 0x00800000, 0x3f7fffff),
            Some((0x00800000, 24))
        );
        assert_eq!(
            ieee_binary(
                FpOp::Mul,
                32,
                2 | (1 << 24),
                R::Nearest,
                0x00800000,
                0x3f7fffff
            ),
            Some((0, 24))
        );
    }
    #[test]
    fn fp8_dot_matches_independent_exact_rational_fixtures() {
        let mut checked = 0;
        for line in include_str!("../../tests/arm64/fixtures/fp8_dot.csv")
            .lines()
            .filter(|s| !s.starts_with('#'))
        {
            let f = line.split(',').collect::<Vec<_>>();
            let hex = |n: usize| u64::from_str_radix(f[n], 16).unwrap();
            let actual = fp8_dot_add(
                f[0].parse().unwrap(),
                f[1].parse().unwrap(),
                hex(2) as u32,
                hex(3),
                hex(4) as u32,
                hex(5),
                hex(6),
            )
            .unwrap();
            assert_eq!(actual, hex(7) as u32, "{line}");
            checked += 1;
        }
        assert_eq!(checked, 896);
    }
    #[test]
    fn fp8_dot_special_values_controls_and_shapes() {
        // E5M2 infinity times zero is invalid; AH sets the default NaN sign.
        assert_eq!(fp8_dot_add(32, 1, 0, 0, 0, 0x7c, 0).unwrap(), 0x7fc00000);
        assert_eq!(fp8_dot_add(32, 1, 2, 0, 0, 0x7c, 0).unwrap(), 0xffc00000);
        // OSM clamps finite overflow, but cannot clamp an input infinity.
        assert_eq!(
            fp8_dot_add(16, 1, 0, 1 << 14, 0, 0x7c, 0x3c).unwrap(),
            0x7c00
        );
        assert_eq!(
            fp8_dot_add(16, 1, 0, 1 << 14, 0, 0x7b, 0x7b).unwrap(),
            0x7bff
        );
        // Same-sign zero is retained; exact cancellation is positive zero.
        assert_eq!(
            fp8_dot_add(32, 1, 0, 0, 0x80000000, 0x80, 0).unwrap(),
            0x80000000
        );
        assert_eq!(fp8_dot_add(32, 1, 0, 0, 0xbf800000, 0x3c, 0x3c).unwrap(), 0);
        assert_eq!(fp8_dot_add(32, 1, 0, 2, 0, 0, 0).unwrap(), 0x7fc00000);
        for (bits, e) in [(8, 1), (16, 8), (32, 3), (64, 2)] {
            assert!(fp8_dot_add(bits, e, 0, 0, 0, 0, 0).is_err());
        }
    }
    #[test]
    fn signaling_addend_beats_the_inf_times_zero_default_nan() {
        use architectura_core::RoundMode;
        // FPProcessNaNs3 quiets a signaling addend before the QNaN-addend
        // inf*0 rule; both raise IOC. DN=0, FZ=1 as in the Unicorn repro.
        let fpcr = 1 << 24;
        assert_eq!(
            ieee_fma(32, fpcr, RoundMode::Nearest, 0, 0x7f80_0000, 0x7fa0_0000),
            Some((0x7fe0_0000, 1))
        );
        assert_eq!(
            ieee_fma(32, fpcr, RoundMode::Nearest, 0, 0x7f80_0000, 0x7fc0_0001),
            Some((0x7fc0_0000, 1))
        );
        // FMLAL/FMLSL (FEAT_FHM): FP16 0 * inf into a signaling FP32 lane.
        for flags in [0, 2] {
            assert_eq!(
                half_multiply_add(flags, fpcr, 0x7fa0_0000, 0, 0x7c00),
                Some(0x7fe0_0000 | 1 << 32)
            );
        }
        assert_eq!(
            half_multiply_add(0, fpcr, 0x7fc0_0001, 0x7c00, 0),
            Some(0x7fc0_0000 | 1 << 32)
        );
    }
}
