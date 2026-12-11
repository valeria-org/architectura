//! Fixed-width known-bit and unsigned-range facts for Architectura integer
//! values.
//!
//! These lattices are shared by every analysis that reasons about bits of a
//! value: the neutral-IR simplifier (`archsem-simplify`), the symbolic
//! executor, and per-form analyses over semantic programs in this crate.
//! `archsem-simplify` re-exports them under their original paths.
//!
//! The masks cover full AArch64 Z registers. Fixed storage keeps individual
//! transfer functions allocation-free.

use std::cmp::Ordering;

/// Largest integer width these lattices represent.
pub const MAX_BITS: u16 = 2048;

const LIMB_BITS: usize = u64::BITS as usize;
const LIMBS: usize = MAX_BITS as usize / LIMB_BITS;

/// Bits known to be zero or one in a fixed-width integer value.
///
/// Limbs are little-endian.  The masks are always disjoint, and padding above
/// `width` is always clear.  A bit clear in both masks is unknown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnownBits {
    width: u16,
    zero: [u64; LIMBS],
    one: [u64; LIMBS],
}

/// An inclusive unsigned interval over the complete known-bit analysis domain.
///
/// Unlike [`KnownBits`], this retains non-power-of-two relations between bits,
/// such as `popcnt(x@512) * 2^200 <= 512 * 2^200`. Endpoints use the same fixed
/// little-endian limb representation as known bits, keeping the domain
/// allocation-free and deterministic at every supported width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsignedRange {
    width: u16,
    minimum: [u64; LIMBS],
    maximum: [u64; LIMBS],
}

/// Compatibility name retained for downstream users of the first range API.
pub type SmallUnsignedRange = UnsignedRange;

impl UnsignedRange {
    /// Construct a range from `u16` endpoints (the original API surface).
    pub fn new(width: u16, minimum: u16, maximum: u16) -> Option<Self> {
        Self::from_limbs(width, &[u64::from(minimum)], &[u64::from(maximum)])
    }

    /// Construct a range from arbitrary-width little-endian endpoints.
    pub fn from_limbs(width: u16, minimum: &[u64], maximum: &[u64]) -> Option<Self> {
        let minimum = checked_range_limbs(width, minimum)?;
        let maximum = checked_range_limbs(width, maximum)?;
        Self::from_bounds(width, minimum, maximum)
    }

    /// Construct a range from endpoints through 128 bits.
    pub fn from_u128(width: u16, minimum: u128, maximum: u128) -> Option<Self> {
        Self::from_limbs(
            width,
            &[minimum as u64, (minimum >> 64) as u64],
            &[maximum as u64, (maximum >> 64) as u64],
        )
    }

    fn from_bounds(
        width: u16,
        mut minimum: [u64; LIMBS],
        mut maximum: [u64; LIMBS],
    ) -> Option<Self> {
        limb_count_checked(width)?;
        normalize(&mut minimum, width);
        normalize(&mut maximum, width);
        (compare_limbs(&minimum, &maximum) != Ordering::Greater).then_some(Self {
            width,
            minimum,
            maximum,
        })
    }

    /// Construct a singleton range.
    pub fn singleton(width: u16, value: u16) -> Option<Self> {
        Self::new(width, value, value)
    }

    /// Construct an arbitrary-width singleton.
    pub fn singleton_limbs(width: u16, value: &[u64]) -> Option<Self> {
        Self::from_limbs(width, value, value)
    }

    /// Derive the unsigned extrema implied by known bits without narrowing.
    pub fn from_known_bits(known: KnownBits) -> Option<Self> {
        if known.is_fully_unknown() {
            return None;
        }
        Self::from_bounds(
            known.width(),
            known.unsigned_min_full_limbs(),
            known.unsigned_max_full_limbs(),
        )
    }

    pub const fn width(self) -> u16 {
        self.width
    }

    pub fn minimum_limbs(&self) -> &[u64] {
        &self.minimum[..limb_count(self.width)]
    }

    pub fn maximum_limbs(&self) -> &[u64] {
        &self.maximum[..limb_count(self.width)]
    }

    pub fn minimum_u16(self) -> Option<u16> {
        limbs_to_u16(&self.minimum)
    }

    pub fn maximum_u16(self) -> Option<u16> {
        limbs_to_u16(&self.maximum)
    }

    pub fn minimum_is_zero(self) -> bool {
        limbs_are_zero(&self.minimum)
    }

    pub fn minimum_is_nonzero(self) -> bool {
        !self.minimum_is_zero()
    }

    pub fn maximum_less_than_u16(self, limit: u16) -> bool {
        let mut scalar = [0; LIMBS];
        scalar[0] = u64::from(limit);
        compare_limbs(&self.maximum, &scalar) == Ordering::Less
    }

    pub fn is_singleton(self) -> bool {
        self.minimum == self.maximum
    }

    pub fn contains(self, value: u16) -> bool {
        let mut scalar = [0; LIMBS];
        scalar[0] = u64::from(value);
        compare_limbs(&self.minimum, &scalar) != Ordering::Greater
            && compare_limbs(&scalar, &self.maximum) != Ordering::Greater
    }

    pub fn contains_limbs(self, value: &[u64]) -> bool {
        checked_range_limbs(self.width, value).is_some_and(|value| {
            compare_limbs(&self.minimum, &value) != Ordering::Greater
                && compare_limbs(&value, &self.maximum) != Ordering::Greater
        })
    }

    pub fn maximum_cmp_minimum(self, other: Self) -> Option<Ordering> {
        (self.width == other.width).then(|| compare_limbs(&self.maximum, &other.minimum))
    }

    pub fn minimum_cmp_maximum(self, other: Self) -> Option<Ordering> {
        (self.width == other.width).then(|| compare_limbs(&self.minimum, &other.maximum))
    }

    pub fn singleton_values_equal(self, other: Self) -> Option<bool> {
        (self.width == other.width && self.is_singleton() && other.is_singleton())
            .then_some(self.minimum == other.minimum)
    }

    pub fn intersect(self, other: Self) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        Self::from_bounds(
            self.width,
            limbs_max(self.minimum, other.minimum),
            limbs_min(self.maximum, other.maximum),
        )
    }

    pub fn hull(self, other: Self) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        Self::from_bounds(
            self.width,
            limbs_min(self.minimum, other.minimum),
            limbs_max(self.maximum, other.maximum),
        )
    }

    /// Conservative interval for a bitwise AND involving this operand.
    pub fn bitand_upper_bound(self, other: Self) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        Self::from_bounds(
            self.width,
            [0; LIMBS],
            limbs_min(self.maximum, other.maximum),
        )
    }

    /// Conservative interval for a bitwise AND when only one operand is bounded.
    pub fn with_zero_minimum(self) -> Self {
        Self {
            width: self.width,
            minimum: [0; LIMBS],
            maximum: self.maximum,
        }
    }

    pub fn zext(self, to_width: u16) -> Option<Self> {
        (to_width >= self.width)
            .then(|| Self::from_bounds(to_width, self.minimum, self.maximum))
            .flatten()
    }

    pub fn sext(self, to_width: u16) -> Option<Self> {
        if to_width < self.width || bit_is_set(&self.maximum, usize::from(self.width - 1)) {
            return None;
        }
        Self::from_bounds(to_width, self.minimum, self.maximum)
    }

    pub fn trunc(self, to_width: u16) -> Option<Self> {
        if !valid_width(to_width)
            || to_width > self.width
            || !limbs_fit_width(&self.maximum, to_width)
        {
            return None;
        }
        Self::from_bounds(to_width, self.minimum, self.maximum)
    }

    // Fallible, so it cannot be the `std::ops` trait of the same name.
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Self) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        Self::from_bounds(
            self.width,
            add_range_limbs_checked(&self.minimum, &other.minimum, self.width)?,
            add_range_limbs_checked(&self.maximum, &other.maximum, self.width)?,
        )
    }

    // Fallible, so it cannot be the `std::ops` trait of the same name.
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, other: Self) -> Option<Self> {
        if self.width != other.width
            || compare_limbs(&self.minimum, &other.maximum) == Ordering::Less
        {
            return None;
        }
        Self::from_bounds(
            self.width,
            sub_range_limbs(&self.minimum, &other.maximum),
            sub_range_limbs(&self.maximum, &other.minimum),
        )
    }

    pub fn multiply_to(self, other: Self, result_width: u16) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        Self::from_bounds(
            result_width,
            multiply_range_limbs_checked(&self.minimum, &other.minimum, result_width)?,
            multiply_range_limbs_checked(&self.maximum, &other.maximum, result_width)?,
        )
    }

    // Fallible, so it cannot be the `std::ops` trait of the same name.
    #[allow(clippy::should_implement_trait)]
    pub fn shl(self, count: u16) -> Option<Self> {
        (count < self.width).then_some(())?;
        if !limbs_fit_width(&self.maximum, self.width - count) {
            return None;
        }
        Self::from_bounds(
            self.width,
            shift_left(self.minimum, count, self.width),
            shift_left(self.maximum, count, self.width),
        )
    }

    pub fn lshr(self, count: u16) -> Option<Self> {
        if count >= self.width {
            return None;
        }
        Self::from_bounds(
            self.width,
            shift_right(self.minimum, count, self.width),
            shift_right(self.maximum, count, self.width),
        )
    }

    pub fn ashr(self, count: u16) -> Option<Self> {
        (!bit_is_set(&self.maximum, usize::from(self.width - 1)))
            .then(|| self.lshr(count))
            .flatten()
    }

    pub fn udiv(self, divisor: Self) -> Option<Self> {
        if self.width != divisor.width || divisor.minimum_is_zero() {
            return None;
        }
        Self::from_bounds(
            self.width,
            divide_range_limbs(&self.minimum, &divisor.maximum, self.width)?,
            divide_range_limbs(&self.maximum, &divisor.minimum, self.width)?,
        )
    }

    pub fn urem(self, divisor: Self) -> Option<Self> {
        if self.width != divisor.width || divisor.minimum_is_zero() {
            return None;
        }
        let one = {
            let mut one = [0; LIMBS];
            one[0] = 1;
            one
        };
        Self::from_bounds(
            self.width,
            [0; LIMBS],
            limbs_min(self.maximum, sub_range_limbs(&divisor.maximum, &one)),
        )
    }

    pub fn unsigned_min(self, other: Self) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        Self::from_bounds(
            self.width,
            limbs_min(self.minimum, other.minimum),
            limbs_min(self.maximum, other.maximum),
        )
    }

    pub fn unsigned_max(self, other: Self) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        Self::from_bounds(
            self.width,
            limbs_max(self.minimum, other.minimum),
            limbs_max(self.maximum, other.maximum),
        )
    }
}

// These are fallible abstract-domain transfer functions, not concrete value
// operators, so the standard operator traits would misstate their contract.
#[allow(clippy::should_implement_trait)]
impl KnownBits {
    /// Width of the represented integer.
    pub const fn width(&self) -> u16 {
        self.width
    }

    /// Whether every in-width bit has a known value.
    pub fn is_constant(&self) -> bool {
        let count = limb_count(self.width);
        (0..count).all(|index| (self.zero[index] | self.one[index]) == limb_mask(self.width, index))
    }

    /// Whether the facts describe exactly the all-zero value.
    pub fn is_zero(&self) -> bool {
        self.is_constant()
            && self.one[..limb_count(self.width)]
                .iter()
                .all(|limb| *limb == 0)
    }

    /// Whether the facts describe exactly the in-width all-ones value.
    pub fn is_all_ones(&self) -> bool {
        self.is_constant()
            && (0..limb_count(self.width))
                .all(|index| self.one[index] == limb_mask(self.width, index))
    }

    /// Known-zero mask for an active little-endian limb.
    pub fn known_zero_limb(&self, index: usize) -> Option<u64> {
        self.zero
            .get(index)
            .copied()
            .filter(|_| index < limb_count(self.width))
    }

    /// Known-one mask for an active little-endian limb.
    pub fn known_one_limb(&self, index: usize) -> Option<u64> {
        self.one
            .get(index)
            .copied()
            .filter(|_| index < limb_count(self.width))
    }

    /// Exact little-endian limbs, when all bits are known.
    ///
    /// Only active limbs are returned; the final limb is already width-masked.
    pub fn constant_limbs(&self) -> Option<&[u64]> {
        self.is_constant()
            .then(|| &self.one[..limb_count(self.width)])
    }

    /// Whether these same-width facts require opposite values for any bit.
    ///
    /// Different widths are considered conflicting because they do not inhabit
    /// the same bit-vector domain.
    pub fn conflicts(&self, other: &Self) -> bool {
        if self.width != other.width {
            return true;
        }
        (0..limb_count(self.width)).any(|index| {
            (self.one[index] & other.zero[index]) != 0 || (self.zero[index] & other.one[index]) != 0
        })
    }

    pub fn unknown(width: u16) -> Option<Self> {
        valid_width(width).then_some(Self {
            width,
            zero: [0; LIMBS],
            one: [0; LIMBS],
        })
    }

    pub fn from_limb_slices(width: u16, zero: &[u64], one: &[u64]) -> Option<Self> {
        let count = limb_count_checked(width)?;
        if zero.iter().skip(count).any(|&limb| limb != 0)
            || one.iter().skip(count).any(|&limb| limb != 0)
        {
            return None;
        }
        let mut known = Self::unknown(width)?;
        for index in 0..count {
            let mask = limb_mask(width, index);
            known.zero[index] = zero.get(index).copied().unwrap_or(0) & mask;
            known.one[index] = one.get(index).copied().unwrap_or(0) & mask;
            if known.zero[index] & known.one[index] != 0 {
                return None;
            }
        }
        Some(known)
    }

    pub fn constant(width: u16, limbs: &[u64]) -> Option<Self> {
        let mut value = [0; LIMBS];
        let count = limb_count_checked(width)?;
        let copy = count.min(limbs.len());
        value[..copy].copy_from_slice(&limbs[..copy]);
        normalize(&mut value, width);

        let mut zero = [0; LIMBS];
        for index in 0..count {
            zero[index] = !value[index] & limb_mask(width, index);
        }
        Some(Self {
            width,
            zero,
            one: value,
        })
    }

    /// Construct known bits for a width in `1..=512` from little-endian masks.
    /// Bits above `width` are ignored. Use [`Self::from_full_masks`] for wider values.
    pub fn from_masks(width: u16, zero: [u64; 8], one: [u64; 8]) -> Option<Self> {
        let count = limb_count_checked(width)?;
        if count > zero.len() {
            return None;
        }
        Self::from_limb_slices(width, &zero[..count], &one[..count])
    }

    /// Construct known bits through [`MAX_BITS`], ignoring mask bits above `width`.
    pub fn from_full_masks(
        width: u16,
        mut zero: [u64; LIMBS],
        mut one: [u64; LIMBS],
    ) -> Option<Self> {
        let count = limb_count_checked(width)?;
        normalize(&mut zero, width);
        normalize(&mut one, width);
        if zero[..count]
            .iter()
            .zip(&one[..count])
            .any(|(z, o)| z & o != 0)
        {
            return None;
        }
        Some(Self { width, zero, one })
    }

    /// Join facts from alternative executions, retaining facts common to both.
    pub fn join(self, other: Self) -> Option<Self> {
        self.zip_masks(other, |a, b| a & b, |a, b| a & b)
    }

    pub fn not(self) -> Self {
        Self {
            width: self.width,
            zero: self.one,
            one: self.zero,
        }
    }

    pub fn and(self, other: Self) -> Option<Self> {
        self.zip_masks(other, |a, b| a | b, |a, b| a & b)
    }

    pub fn or(self, other: Self) -> Option<Self> {
        self.zip_masks(other, |a, b| a & b, |a, b| a | b)
    }

    pub fn xor(self, other: Self) -> Option<Self> {
        self.combine_xor(other, false)
    }

    pub fn and_not(self, other: Self) -> Option<Self> {
        self.and(other.not())
    }

    pub fn or_not(self, other: Self) -> Option<Self> {
        self.or(other.not())
    }

    pub fn xnor(self, other: Self) -> Option<Self> {
        self.combine_xor(other, true)
    }

    /// Add modulo the common width using a limb-parallel carry transfer.
    pub fn add(self, other: Self) -> Option<Self> {
        self.add_with_carry(other, false)
    }

    /// Subtract modulo the common width as `self + !other + 1`.
    pub fn sub(self, other: Self) -> Option<Self> {
        self.add_with_carry(other.not(), true)
    }

    pub fn neg(self) -> Self {
        let zero = Self::constant(self.width, &[]).expect("KnownBits has a valid width");
        zero.sub(self).expect("negation preserves width")
    }

    /// Known bits of a product taken modulo the common width.
    ///
    /// Trailing zeros add. A value whose low `a` bits are known zero is a
    /// multiple of `2^a` whatever its unknown bits hold, so a product of two
    /// such values is a multiple of `2^(a+b)` -- and reducing modulo the width
    /// cannot disturb bits below the width. That is the whole fact: the higher
    /// bits of a product depend on every bit of both operands, so one unknown
    /// bit anywhere leaves them unknown.
    ///
    /// Two constants multiply exactly when the product fits; an overflowing
    /// product falls back to the alignment, which the wrapped value still has.
    pub fn multiply(self, other: Self) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        if let (Some(left), Some(right)) = (self.constant_limbs(), other.constant_limbs()) {
            let (mut a, mut b) = ([0_u64; LIMBS], [0_u64; LIMBS]);
            a[..left.len()].copy_from_slice(left);
            b[..right.len()].copy_from_slice(right);
            if let Some(product) = multiply_range_limbs_checked(&a, &b, self.width) {
                return Self::constant(self.width, &product);
            }
        }
        let alignment = self
            .low_bit_alignment()
            .saturating_add(other.low_bit_alignment());
        if alignment >= self.width {
            return Self::constant(self.width, &[]);
        }
        let mut zero = [0_u64; LIMBS];
        set_range(&mut zero, 0, alignment, self.width);
        Self::from_full_masks(self.width, zero, [0_u64; LIMBS])
    }

    pub fn shl(self, count: u16) -> Option<Self> {
        if count >= self.width {
            return None;
        }
        let mut zero = shift_left(self.zero, count, self.width);
        let one = shift_left(self.one, count, self.width);
        set_range(&mut zero, 0, count, self.width);
        Self::from_full_masks(self.width, zero, one)
    }

    pub fn lshr(self, count: u16) -> Option<Self> {
        if count >= self.width {
            return None;
        }
        let mut zero = shift_right(self.zero, count, self.width);
        let one = shift_right(self.one, count, self.width);
        set_range(&mut zero, self.width - count, self.width, self.width);
        Self::from_full_masks(self.width, zero, one)
    }

    pub fn ashr(self, count: u16) -> Option<Self> {
        if count >= self.width {
            return None;
        }
        let sign = usize::from(self.width - 1);
        let sign_zero = bit_is_set(&self.zero, sign);
        let sign_one = bit_is_set(&self.one, sign);
        let mut zero = shift_right(self.zero, count, self.width);
        let mut one = shift_right(self.one, count, self.width);
        if sign_zero {
            set_range(&mut zero, self.width - count, self.width, self.width);
        } else if sign_one {
            set_range(&mut one, self.width - count, self.width, self.width);
        }
        Self::from_full_masks(self.width, zero, one)
    }

    pub fn rol(self, count: u16) -> Option<Self> {
        (count < self.width).then(|| self.rotate(count, true))
    }

    pub fn ror(self, count: u16) -> Option<Self> {
        (count < self.width).then(|| self.rotate(count, false))
    }

    pub fn trunc(self, to_width: u16) -> Option<Self> {
        if !valid_width(to_width) || to_width > self.width {
            return None;
        }
        Self::from_full_masks(to_width, self.zero, self.one)
    }

    pub fn zext(self, to_width: u16) -> Option<Self> {
        if !valid_width(to_width) || to_width < self.width {
            return None;
        }
        let mut zero = self.zero;
        set_range(&mut zero, self.width, to_width, to_width);
        Self::from_full_masks(to_width, zero, self.one)
    }

    pub fn sext(self, to_width: u16) -> Option<Self> {
        if !valid_width(to_width) || to_width < self.width {
            return None;
        }
        let sign = usize::from(self.width - 1);
        let mut zero = self.zero;
        let mut one = self.one;
        if bit_is_set(&self.zero, sign) {
            set_range(&mut zero, self.width, to_width, to_width);
        } else if bit_is_set(&self.one, sign) {
            set_range(&mut one, self.width, to_width, to_width);
        }
        Self::from_full_masks(to_width, zero, one)
    }

    pub fn extract_lane(self, lane: u32, element_bits: u16) -> Option<Self> {
        let offset = lane.checked_mul(u32::from(element_bits))?;
        let end = offset.checked_add(u32::from(element_bits))?;
        if element_bits == 0 || end > u32::from(self.width) {
            return None;
        }
        let offset = usize::try_from(offset).ok()?;
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for target in 0..usize::from(element_bits) {
            copy_known_bit(
                &self.zero,
                &self.one,
                offset + target,
                &mut zero,
                &mut one,
                target,
            );
        }
        Self::from_full_masks(element_bits, zero, one)
    }

    pub fn insert_lane(self, lane: u32, element: Self) -> Option<Self> {
        let offset = lane.checked_mul(u32::from(element.width))?;
        let end = offset.checked_add(u32::from(element.width))?;
        if end > u32::from(self.width) {
            return None;
        }
        let offset = u16::try_from(offset).ok()?;
        let end = u16::try_from(end).ok()?;

        // Only the limbs the lane straddles change, so mask the element into
        // place and keep the surrounding limbs verbatim.
        let mut lane_mask = [0; LIMBS];
        set_range(&mut lane_mask, offset, end, self.width);
        let element_zero = shift_left(element.zero, offset, self.width);
        let element_one = shift_left(element.one, offset, self.width);
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for index in 0..limb_count(self.width) {
            zero[index] =
                (self.zero[index] & !lane_mask[index]) | (element_zero[index] & lane_mask[index]);
            one[index] =
                (self.one[index] & !lane_mask[index]) | (element_one[index] & lane_mask[index]);
        }
        Self::from_full_masks(self.width, zero, one)
    }

    pub fn bit_reverse(self) -> Self {
        let zero = reverse_limbs(self.zero, self.width, u64::reverse_bits);
        let one = reverse_limbs(self.one, self.width, u64::reverse_bits);
        Self::from_full_masks(self.width, zero, one).expect("permutation preserves valid masks")
    }

    pub fn byte_swap(self) -> Option<Self> {
        if !self.width.is_multiple_of(8) {
            return None;
        }
        let zero = reverse_limbs(self.zero, self.width, u64::swap_bytes);
        let one = reverse_limbs(self.one, self.width, u64::swap_bytes);
        Self::from_full_masks(self.width, zero, one)
    }

    /// Deposit low source bits into positions selected by `mask`.
    ///
    /// Unknown mask bits make the source rank an interval rather than forcing
    /// the remainder of the result to unknown.  A selected destination bit is
    /// retained when every source rank it can consume has the same known
    /// value; a destination whose mask bit may be clear can only remain known
    /// zero.
    pub fn pdep(self, mask: Self) -> Option<Self> {
        if self.width != mask.width {
            return None;
        }
        let width = usize::from(self.width);
        let mut not_zero = [0_u16; MAX_BITS as usize + 1];
        let mut not_one = [0_u16; MAX_BITS as usize + 1];
        for bit in 0..width {
            not_zero[bit + 1] = not_zero[bit] + u16::from(!bit_is_set(&self.zero, bit));
            not_one[bit + 1] = not_one[bit] + u16::from(!bit_is_set(&self.one, bit));
        }

        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        let mut minimum_rank = 0_usize;
        let mut maximum_rank = 0_usize;
        for target in 0..width {
            let mask_zero = bit_is_set(&mask.zero, target);
            let mask_one = bit_is_set(&mask.one, target);
            if mask_zero {
                set_bit(&mut zero, target);
            } else {
                let all_sources_zero = not_zero[maximum_rank + 1] == not_zero[minimum_rank];
                let all_sources_one = not_one[maximum_rank + 1] == not_one[minimum_rank];
                if all_sources_zero {
                    // This also covers an unknown mask bit: either the bit is
                    // unselected (zero) or it consumes a source bit proved zero.
                    set_bit(&mut zero, target);
                } else if mask_one && all_sources_one {
                    set_bit(&mut one, target);
                }
            }

            if mask_one {
                minimum_rank += 1;
                maximum_rank += 1;
            } else if !mask_zero {
                maximum_rank += 1;
            }
        }
        Self::from_full_masks(self.width, zero, one)
    }

    /// Extract source bits selected by `mask` into consecutive low bits.
    ///
    /// For a partially-known mask, each selectable source position contributes
    /// to an interval of possible output ranks.  Facts common to every possible
    /// contributor survive.  Bits above the maximum possible population are
    /// zero; a known-one result additionally requires the output rank to exist
    /// under the minimum possible population.
    pub fn pext(self, mask: Self) -> Option<Self> {
        if self.width != mask.width {
            return None;
        }
        let width = usize::from(self.width);
        let mut candidates = [0_i16; MAX_BITS as usize + 1];
        let mut zero_violations = [0_i16; MAX_BITS as usize + 1];
        let mut one_violations = [0_i16; MAX_BITS as usize + 1];
        let mut minimum_rank = 0_usize;
        let mut maximum_rank = 0_usize;

        for source in 0..width {
            let mask_zero = bit_is_set(&mask.zero, source);
            let mask_one = bit_is_set(&mask.one, source);
            if !mask_zero {
                add_interval(&mut candidates, minimum_rank, maximum_rank);
                if !bit_is_set(&self.zero, source) {
                    add_interval(&mut zero_violations, minimum_rank, maximum_rank);
                }
                if !bit_is_set(&self.one, source) {
                    add_interval(&mut one_violations, minimum_rank, maximum_rank);
                }
            }
            if mask_one {
                minimum_rank += 1;
                maximum_rank += 1;
            } else if !mask_zero {
                maximum_rank += 1;
            }
        }

        let minimum_population = minimum_rank;
        let maximum_population = maximum_rank;
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        let mut candidate_count = 0_i16;
        let mut zero_violation_count = 0_i16;
        let mut one_violation_count = 0_i16;
        for target in 0..width {
            candidate_count += candidates[target];
            zero_violation_count += zero_violations[target];
            one_violation_count += one_violations[target];
            if target >= maximum_population || zero_violation_count == 0 {
                set_bit(&mut zero, target);
            } else if target < minimum_population
                && candidate_count != 0
                && one_violation_count == 0
            {
                set_bit(&mut one, target);
            }
        }
        Self::from_full_masks(self.width, zero, one)
    }

    pub fn is_known_nonzero(&self) -> bool {
        self.one[..limb_count(self.width)]
            .iter()
            .any(|limb| *limb != 0)
    }

    /// Return the only set-bit index when the value is proved to be a
    /// power-of-two constant.
    pub fn known_single_bit(&self) -> Option<u16> {
        let limbs = self.constant_limbs()?;
        if limbs.iter().map(|limb| limb.count_ones()).sum::<u32>() != 1 {
            return None;
        }
        limbs
            .iter()
            .enumerate()
            .find(|(_, limb)| **limb != 0)
            .map(|(index, limb)| index as u16 * 64 + limb.trailing_zeros() as u16)
    }

    /// Prove that the unsigned value fits in `bits` bits.
    pub fn fits_unsigned_width(&self, bits: u16) -> bool {
        if bits == 0 {
            return false;
        }
        if bits >= self.width {
            return true;
        }
        (bits..self.width).all(|bit| bit_is_set(&self.zero, usize::from(bit)))
    }

    /// Number of low bits proved zero.
    pub fn low_bit_alignment(&self) -> u16 {
        (0..self.width)
            .take_while(|bit| bit_is_set(&self.zero, usize::from(*bit)))
            .count() as u16
    }

    pub fn constant_u16(&self) -> Option<u16> {
        let limbs = self.constant_limbs()?;
        if limbs.iter().skip(1).any(|limb| *limb != 0) || limbs[0] > u16::MAX as u64 {
            return None;
        }
        Some(limbs[0] as u16)
    }

    pub fn unsigned_max_less_than(&self, limit: u16) -> bool {
        let count = limb_count(self.width);
        if (1..count).any(|index| (!self.zero[index] & limb_mask(self.width, index)) != 0) {
            return false;
        }
        (!self.zero[0] & limb_mask(self.width, 0)) < u64::from(limit)
    }

    pub fn known_one_count(&self) -> u16 {
        self.one[..limb_count(self.width)]
            .iter()
            .map(|limb| limb.count_ones() as u16)
            .sum()
    }

    pub fn known_zero_count(&self) -> u16 {
        self.zero[..limb_count(self.width)]
            .iter()
            .map(|limb| limb.count_ones() as u16)
            .sum()
    }

    /// Inclusive semantic bounds for a width-sized population count.
    pub fn population_count_bounds(&self) -> (u16, u16) {
        (self.known_one_count(), self.width - self.known_zero_count())
    }

    /// Inclusive semantic bounds for a width-sized count of trailing zeros.
    /// Zero has a count of `width`, matching Architectura's concrete operator.
    pub fn count_trailing_zeros_bounds(&self) -> (u16, u16) {
        let minimum = self.low_bit_alignment();
        let maximum = (0..self.width)
            .find(|bit| bit_is_set(&self.one, usize::from(*bit)))
            .unwrap_or(self.width);
        (minimum, maximum)
    }

    /// Inclusive semantic bounds for a width-sized count of leading zeros.
    /// Zero has a count of `width`, matching Architectura's concrete operator.
    pub fn count_leading_zeros_bounds(&self) -> (u16, u16) {
        let minimum = (0..self.width)
            .rev()
            .take_while(|bit| bit_is_set(&self.zero, usize::from(*bit)))
            .count() as u16;
        let maximum = (0..self.width)
            .rev()
            .find(|bit| bit_is_set(&self.one, usize::from(*bit)))
            .map_or(self.width, |bit| self.width - 1 - bit);
        (minimum, maximum)
    }

    /// Known bits of the width-sized population-count result.
    pub fn population_count(self) -> Self {
        let (minimum, maximum) = self.population_count_bounds();
        Self::from_unsigned_interval(self.width, minimum, maximum)
            .expect("population count bounds fit the source width")
    }

    /// Known bits of the width-sized count-trailing-zeros result.
    /// Zero has a count of `width`, matching Architectura's concrete operator.
    pub fn count_trailing_zeros(self) -> Self {
        let (minimum, maximum) = self.count_trailing_zeros_bounds();
        Self::from_unsigned_interval(self.width, minimum, maximum)
            .expect("trailing-zero count bounds fit the source width")
    }

    /// Known bits of the width-sized count-leading-zeros result.
    /// Zero has a count of `width`, matching Architectura's concrete operator.
    pub fn count_leading_zeros(self) -> Self {
        let (minimum, maximum) = self.count_leading_zeros_bounds();
        Self::from_unsigned_interval(self.width, minimum, maximum)
            .expect("leading-zero count bounds fit the source width")
    }

    /// Facts common to every integer in one inclusive unsigned interval.
    /// Values below the highest bit on which the endpoints differ are allowed
    /// to vary; the common high prefix is exact for a contiguous interval.
    fn from_unsigned_interval(width: u16, minimum: u16, maximum: u16) -> Option<Self> {
        if minimum > maximum {
            return None;
        }
        if width < u16::BITS as u16 && maximum >= (1_u16 << width) {
            return None;
        }
        if minimum == maximum {
            return Self::constant(width, &[u64::from(minimum)]);
        }
        let variable_low_bits = (u16::BITS - (minimum ^ maximum).leading_zeros()) as u16;
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for bit in variable_low_bits..width {
            if bit < u16::BITS as u16 && minimum & (1_u16 << bit) != 0 {
                set_bit(&mut one, usize::from(bit));
            } else {
                set_bit(&mut zero, usize::from(bit));
            }
        }
        Self::from_full_masks(width, zero, one)
    }

    /// The low eight little-endian limbs of the smallest possible unsigned value.
    /// These contain the complete, zero-padded bound for widths through 512 bits.
    pub fn unsigned_min_limbs(&self) -> [u64; 8] {
        std::array::from_fn(|i| self.one[i])
    }

    /// The low eight little-endian limbs of the largest possible unsigned value.
    /// These contain the complete, zero-padded bound for widths through 512 bits.
    pub fn unsigned_max_limbs(&self) -> [u64; 8] {
        std::array::from_fn(|i| !self.zero[i] & limb_mask(self.width, i))
    }

    /// The smallest possible unsigned value, as little-endian limbs padded to [`MAX_BITS`].
    pub fn unsigned_min_full_limbs(&self) -> [u64; LIMBS] {
        self.one
    }

    /// The largest possible unsigned value, as little-endian limbs padded to [`MAX_BITS`].
    pub fn unsigned_max_full_limbs(&self) -> [u64; LIMBS] {
        let mut maximum = [0; LIMBS];
        for (index, limb) in maximum.iter_mut().enumerate().take(limb_count(self.width)) {
            *limb = !self.zero[index] & limb_mask(self.width, index);
        }
        maximum
    }

    fn compare_unsigned_limbs(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> Ordering {
        for index in (0..LIMBS).rev() {
            match a[index].cmp(&b[index]) {
                Ordering::Equal => {}
                ordering => return ordering,
            }
        }
        Ordering::Equal
    }

    fn zip_masks(
        self,
        other: Self,
        zero_op: impl Fn(u64, u64) -> u64,
        one_op: impl Fn(u64, u64) -> u64,
    ) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for index in 0..limb_count(self.width) {
            zero[index] = zero_op(self.zero[index], other.zero[index]);
            one[index] = one_op(self.one[index], other.one[index]);
        }
        Self::from_full_masks(self.width, zero, one)
    }

    fn combine_xor(self, other: Self, inverted: bool) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        let mut xor_zero = [0; LIMBS];
        let mut xor_one = [0; LIMBS];
        for index in 0..limb_count(self.width) {
            xor_zero[index] =
                (self.one[index] & other.one[index]) | (self.zero[index] & other.zero[index]);
            xor_one[index] =
                (self.one[index] & other.zero[index]) | (self.zero[index] & other.one[index]);
        }
        let (zero, one) = if inverted {
            (xor_one, xor_zero)
        } else {
            (xor_zero, xor_one)
        };
        Self::from_full_masks(self.width, zero, one)
    }

    /// Whether no in-width bit is known.
    fn is_fully_unknown(&self) -> bool {
        (0..limb_count(self.width)).all(|index| (self.zero[index] | self.one[index]) == 0)
    }

    /// Limb-parallel known-bits addition.
    ///
    /// The carry into a bit is monotone in both operands, so it is known
    /// exactly when the minimal and maximal carries agree.  Adding the operand
    /// minima and maxima therefore bounds every carry in two limb walks, and a
    /// sum bit is known exactly when both input bits and the carry are.
    fn add_with_carry(self, other: Self, carry_in: bool) -> Option<Self> {
        if self.width != other.width {
            return None;
        }
        let count = limb_count(self.width);

        // A fully unknown operand leaves every sum bit unknown; freshly lifted
        // register operands take this shape, so skip the transfer outright.
        if self.is_fully_unknown() || other.is_fully_unknown() {
            return Self::unknown(self.width);
        }

        let minimum = add_limbs(&self.one, &other.one, carry_in, count);
        let maximum = add_limbs(
            &self.unsigned_max_full_limbs(),
            &other.unsigned_max_full_limbs(),
            carry_in,
            count,
        );

        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for index in 0..count {
            // `sum = self ^ other ^ carry`, so each bound recovers its carry by
            // xor; the carry is known wherever the maximal one is zero or the
            // minimal one is one.
            let carry_maximum = maximum[index] ^ self.zero[index] ^ other.zero[index];
            let carry_minimum = minimum[index] ^ self.one[index] ^ other.one[index];
            let known = (self.zero[index] | self.one[index])
                & (other.zero[index] | other.one[index])
                & (!carry_maximum | carry_minimum);
            zero[index] = !maximum[index] & known;
            one[index] = minimum[index] & known;
        }

        Self::from_full_masks(self.width, zero, one)
    }

    fn rotate(self, count: u16, left: bool) -> Self {
        let count = if left {
            count
        } else {
            (self.width - count) % self.width
        };
        if count == 0 {
            return self;
        }
        let zero = rotate_left_limbs(self.zero, count, self.width);
        let one = rotate_left_limbs(self.one, count, self.width);
        Self::from_full_masks(self.width, zero, one).expect("rotation preserves valid masks")
    }
}

fn valid_width(width: u16) -> bool {
    (1..=MAX_BITS).contains(&width)
}

fn limb_count_checked(width: u16) -> Option<usize> {
    valid_width(width).then(|| limb_count(width))
}

fn limb_count(width: u16) -> usize {
    usize::from(width).div_ceil(LIMB_BITS)
}

fn limb_mask(width: u16, index: usize) -> u64 {
    let count = limb_count(width);
    if index >= count {
        return 0;
    }
    let remainder = usize::from(width) % LIMB_BITS;
    if index + 1 == count && remainder != 0 {
        (1_u64 << remainder) - 1
    } else {
        u64::MAX
    }
}

fn normalize(limbs: &mut [u64; LIMBS], width: u16) {
    let count = limb_count(width);
    limbs[count - 1] &= limb_mask(width, count - 1);
    limbs[count..].fill(0);
}

fn checked_range_limbs(width: u16, source: &[u64]) -> Option<[u64; LIMBS]> {
    limb_count_checked(width)?;
    if source.iter().skip(LIMBS).any(|limb| *limb != 0) {
        return None;
    }
    let mut limbs = [0; LIMBS];
    let copied = source.len().min(LIMBS);
    limbs[..copied].copy_from_slice(&source[..copied]);
    limbs_fit_width(&limbs, width).then_some(limbs)
}

fn limbs_fit_width(limbs: &[u64; LIMBS], width: u16) -> bool {
    if !valid_width(width) {
        return false;
    }
    let count = limb_count(width);
    limbs[count..].iter().all(|limb| *limb == 0)
        && limbs[count - 1] & !limb_mask(width, count - 1) == 0
}

fn limbs_are_zero(limbs: &[u64; LIMBS]) -> bool {
    limbs.iter().all(|limb| *limb == 0)
}

fn limbs_to_u16(limbs: &[u64; LIMBS]) -> Option<u16> {
    (limbs[0] <= u16::MAX as u64 && limbs[1..].iter().all(|limb| *limb == 0))
        .then_some(limbs[0] as u16)
}

fn compare_limbs(left: &[u64; LIMBS], right: &[u64; LIMBS]) -> Ordering {
    for index in (0..LIMBS).rev() {
        match left[index].cmp(&right[index]) {
            Ordering::Equal => {}
            ordering => return ordering,
        }
    }
    Ordering::Equal
}

fn limbs_min(left: [u64; LIMBS], right: [u64; LIMBS]) -> [u64; LIMBS] {
    if compare_limbs(&left, &right) == Ordering::Greater {
        right
    } else {
        left
    }
}

fn limbs_max(left: [u64; LIMBS], right: [u64; LIMBS]) -> [u64; LIMBS] {
    if compare_limbs(&left, &right) == Ordering::Less {
        right
    } else {
        left
    }
}

fn add_range_limbs_checked(
    left: &[u64; LIMBS],
    right: &[u64; LIMBS],
    width: u16,
) -> Option<[u64; LIMBS]> {
    let count = limb_count_checked(width)?;
    let mut sum = [0; LIMBS];
    let mut carry = false;
    for index in 0..count {
        let (partial, first_carry) = left[index].overflowing_add(right[index]);
        let (total, second_carry) = partial.overflowing_add(u64::from(carry));
        sum[index] = total;
        carry = first_carry || second_carry;
    }
    if carry || !limbs_fit_width(&sum, width) {
        return None;
    }
    Some(sum)
}

fn sub_range_limbs(left: &[u64; LIMBS], right: &[u64; LIMBS]) -> [u64; LIMBS] {
    debug_assert!(compare_limbs(left, right) != Ordering::Less);
    let mut difference = [0; LIMBS];
    let mut borrow = false;
    for index in 0..LIMBS {
        let (partial, first_borrow) = left[index].overflowing_sub(right[index]);
        let (total, second_borrow) = partial.overflowing_sub(u64::from(borrow));
        difference[index] = total;
        borrow = first_borrow || second_borrow;
    }
    debug_assert!(!borrow);
    difference
}

fn multiply_range_limbs_checked(
    left: &[u64; LIMBS],
    right: &[u64; LIMBS],
    width: u16,
) -> Option<[u64; LIMBS]> {
    let count = limb_count_checked(width)?;
    let mut product = [0_u64; LIMBS * 2];
    for (left_index, &left_limb) in left.iter().enumerate() {
        let mut carry = 0_u128;
        for (right_index, &right_limb) in right.iter().enumerate() {
            let target = left_index + right_index;
            let total = u128::from(left_limb) * u128::from(right_limb)
                + u128::from(product[target])
                + carry;
            product[target] = total as u64;
            carry = total >> 64;
        }
        product[left_index + LIMBS] = carry as u64;
    }
    if product[count..].iter().any(|limb| *limb != 0)
        || product[count - 1] & !limb_mask(width, count - 1) != 0
    {
        return None;
    }
    let mut result = [0; LIMBS];
    result[..count].copy_from_slice(&product[..count]);
    Some(result)
}

fn divide_range_limbs(
    numerator: &[u64; LIMBS],
    denominator: &[u64; LIMBS],
    width: u16,
) -> Option<[u64; LIMBS]> {
    limb_count_checked(width)?;
    if limbs_are_zero(denominator) {
        return None;
    }
    const DIVISION_LIMBS: usize = LIMBS + 1;
    let mut extended_denominator = [0_u64; DIVISION_LIMBS];
    extended_denominator[..LIMBS].copy_from_slice(denominator);
    let mut remainder = [0_u64; DIVISION_LIMBS];
    let mut quotient = [0_u64; LIMBS];

    for source_bit in (0..usize::from(width)).rev() {
        let mut carry = 0_u64;
        for limb in &mut remainder {
            let next_carry = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next_carry;
        }
        if bit_is_set(numerator, source_bit) {
            remainder[0] |= 1;
        }

        let ordering = remainder
            .iter()
            .zip(extended_denominator.iter())
            .rev()
            .find_map(|(left, right)| (left != right).then(|| left.cmp(right)))
            .unwrap_or(Ordering::Equal);
        if ordering != Ordering::Less {
            let mut borrow = false;
            for index in 0..DIVISION_LIMBS {
                let (partial, first_borrow) =
                    remainder[index].overflowing_sub(extended_denominator[index]);
                let (total, second_borrow) = partial.overflowing_sub(u64::from(borrow));
                remainder[index] = total;
                borrow = first_borrow || second_borrow;
            }
            debug_assert!(!borrow);
            set_bit(&mut quotient, source_bit);
        }
    }
    Some(quotient)
}

fn bit_is_set(limbs: &[u64; LIMBS], bit: usize) -> bool {
    limbs[bit / LIMB_BITS] & (1_u64 << (bit % LIMB_BITS)) != 0
}

fn set_bit(limbs: &mut [u64; LIMBS], bit: usize) {
    limbs[bit / LIMB_BITS] |= 1_u64 << (bit % LIMB_BITS);
}

/// Add one to every entry in the inclusive interval without walking it.
fn add_interval(counts: &mut [i16; MAX_BITS as usize + 1], start: usize, end: usize) {
    debug_assert!(start <= end);
    debug_assert!(end < MAX_BITS as usize);
    counts[start] += 1;
    counts[end + 1] -= 1;
}

/// Set `start..end` clamped to `width`, one limb mask at a time.
fn set_range(limbs: &mut [u64; LIMBS], start: u16, end: u16, width: u16) {
    let end = usize::from(end.min(width));
    let start = usize::from(start).min(end);
    if start == end {
        return;
    }
    let first = start / LIMB_BITS;
    let last = (end - 1) / LIMB_BITS;
    let head = u64::MAX << (start % LIMB_BITS);
    let tail_bits = end - last * LIMB_BITS;
    let tail = if tail_bits == LIMB_BITS {
        u64::MAX
    } else {
        (1_u64 << tail_bits) - 1
    };
    if first == last {
        limbs[first] |= head & tail;
        return;
    }
    limbs[first] |= head;
    limbs[first + 1..last].fill(u64::MAX);
    limbs[last] |= tail;
}

/// Wrapping sum of two width-masked limb arrays plus a carry-in.
fn add_limbs(a: &[u64; LIMBS], b: &[u64; LIMBS], carry_in: bool, count: usize) -> [u64; LIMBS] {
    let mut sum = [0; LIMBS];
    let mut carry = u64::from(carry_in);
    for index in 0..count {
        let (partial, wrapped) = a[index].overflowing_add(b[index]);
        let (total, wrapped_carry) = partial.overflowing_add(carry);
        sum[index] = total;
        carry = u64::from(wrapped || wrapped_carry);
    }
    sum
}

/// Rotate left by `1..width` bits over the limb-parallel shift helpers.
fn rotate_left_limbs(limbs: [u64; LIMBS], count: u16, width: u16) -> [u64; LIMBS] {
    let mut rotated = shift_left(limbs, count, width);
    let wrapped = shift_right(limbs, width - count, width);
    for index in 0..limb_count(width) {
        rotated[index] |= wrapped[index];
    }
    rotated
}

/// Reverse the limb order after reversing each limb, then drop the padding.
///
/// Reversing the `limb_count(width) * 64`-bit container places the result
/// `padding` bits too high, so one right shift restores the width alignment.
fn reverse_limbs(limbs: [u64; LIMBS], width: u16, reverse_limb: fn(u64) -> u64) -> [u64; LIMBS] {
    let count = limb_count(width);
    let mut reversed = [0; LIMBS];
    for index in 0..count {
        reversed[count - 1 - index] = reverse_limb(limbs[index]);
    }
    let padding = count * LIMB_BITS - usize::from(width);
    if padding == 0 {
        return reversed;
    }
    shift_right(reversed, padding as u16, width)
}

fn shift_left(limbs: [u64; LIMBS], count: u16, width: u16) -> [u64; LIMBS] {
    let mut shifted = [0; LIMBS];
    let limb_shift = usize::from(count) / LIMB_BITS;
    let bit_shift = usize::from(count) % LIMB_BITS;
    let count = limb_count(width);
    for (source, &limb) in limbs.iter().enumerate().take(count) {
        let target = source + limb_shift;
        if target >= count {
            break;
        }
        shifted[target] |= limb << bit_shift;
        if bit_shift != 0 && target + 1 < count {
            shifted[target + 1] |= limb >> (LIMB_BITS - bit_shift);
        }
    }
    normalize(&mut shifted, width);
    shifted
}

fn shift_right(limbs: [u64; LIMBS], count: u16, width: u16) -> [u64; LIMBS] {
    let mut shifted = [0; LIMBS];
    let limb_shift = usize::from(count) / LIMB_BITS;
    let bit_shift = usize::from(count) % LIMB_BITS;
    let count = limb_count(width);
    for source in limb_shift..count {
        let target = source - limb_shift;
        shifted[target] |= limbs[source] >> bit_shift;
        if bit_shift != 0 && source + 1 < count {
            shifted[target] |= limbs[source + 1] << (LIMB_BITS - bit_shift);
        }
    }
    normalize(&mut shifted, width);
    shifted
}

fn copy_known_bit(
    source_zero: &[u64; LIMBS],
    source_one: &[u64; LIMBS],
    source: usize,
    target_zero: &mut [u64; LIMBS],
    target_one: &mut [u64; LIMBS],
    target: usize,
) {
    if bit_is_set(source_zero, source) {
        set_bit(target_zero, target);
    } else if bit_is_set(source_one, source) {
        set_bit(target_one, target);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_limb_api_and_full_width_bounds() {
        let empty = KnownBits::from_masks(12, Default::default(), Default::default()).unwrap();
        let minimum: [u64; 8] = empty.unsigned_min_limbs();
        let maximum: [u64; 8] = empty.unsigned_max_limbs();
        assert_eq!(minimum, [0; 8]);
        assert_eq!(maximum, [0xfff, 0, 0, 0, 0, 0, 0, 0]);

        let mut one = [0; 8];
        one[7] = 1 << 63;
        assert_eq!(
            KnownBits::from_masks(512, [0; 8], one)
                .unwrap()
                .unsigned_min_limbs(),
            one
        );
        assert!(KnownBits::from_masks(513, [0; 8], one).is_none());
        assert_eq!(KnownBits::from_masks(12, one, one), Some(empty));

        let mut wide_zero = [0; LIMBS];
        let mut wide_one = [0; LIMBS];
        wide_zero[0] = 2;
        wide_one[0] = 1;
        wide_one[16] = 1;
        let wide = KnownBits::from_full_masks(1025, wide_zero, wide_one).unwrap();
        let min = wide.unsigned_min_full_limbs();
        let max = wide.unsigned_max_full_limbs();
        assert_eq!(min, wide_one);
        assert_eq!(max[0], !2_u64);
        assert_eq!(max[16], 1);
        assert!(max[17..].iter().all(|&limb| limb == 0));
        assert_eq!(wide.unsigned_min_limbs(), min[..8]);
        assert_eq!(wide.unsigned_max_limbs(), max[..8]);
        let range = UnsignedRange::from_known_bits(wide).unwrap();
        assert_eq!(range.minimum_limbs(), &min[..17]);
        assert_eq!(range.maximum_limbs(), &max[..17]);
    }

    fn exact(width: u16, value: u64) -> KnownBits {
        KnownBits::constant(width, &[value]).unwrap()
    }

    fn value(bits: KnownBits) -> u64 {
        bits.constant_limbs().unwrap()[0]
    }

    fn mask(width: u16) -> u64 {
        if width == 64 {
            u64::MAX
        } else {
            (1_u64 << width) - 1
        }
    }

    fn signed(value: u64, width: u16) -> i64 {
        ((value << (64 - width)) as i64) >> (64 - width)
    }

    fn concrete_pdep(source: u64, selector: u64, width: u16) -> u64 {
        let mut result = 0_u64;
        let mut source_bit = 0_u16;
        for target in 0..width {
            if selector & (1_u64 << target) == 0 {
                continue;
            }
            if source & (1_u64 << source_bit) != 0 {
                result |= 1_u64 << target;
            }
            source_bit += 1;
        }
        result
    }

    fn concrete_pext(source: u64, selector: u64, width: u16) -> u64 {
        let mut result = 0_u64;
        let mut target = 0_u16;
        for source_bit in 0..width {
            if selector & (1_u64 << source_bit) == 0 {
                continue;
            }
            if source & (1_u64 << source_bit) != 0 {
                result |= 1_u64 << target;
            }
            target += 1;
        }
        result
    }

    fn ternary_facts(width: u16, mut state: u64) -> KnownBits {
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for bit in 0..usize::from(width) {
            match state % 3 {
                0 => {}
                1 => set_bit(&mut zero, bit),
                2 => set_bit(&mut one, bit),
                _ => unreachable!(),
            }
            state /= 3;
        }
        KnownBits::from_full_masks(width, zero, one).unwrap()
    }

    #[test]
    fn rejects_invalid_widths_and_conflicting_masks() {
        assert!(KnownBits::unknown(0).is_none());
        assert!(KnownBits::unknown(MAX_BITS + 1).is_none());

        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        zero[0] = 1;
        one[0] = 1;
        assert!(KnownBits::from_full_masks(8, zero, one).is_none());
    }

    #[test]
    fn accessors_and_join_obey_the_lattice() {
        let zero = exact(65, 0);
        assert_eq!(zero.width(), 65);
        assert!(zero.is_zero());
        assert!(!zero.is_all_ones());
        assert_eq!(zero.constant_limbs(), Some(&[0, 0][..]));
        assert_eq!(zero.known_zero_limb(1), Some(1));
        assert_eq!(zero.known_zero_limb(2), None);

        let all = KnownBits::constant(65, &[u64::MAX, u64::MAX]).unwrap();
        assert!(all.is_all_ones());
        assert_eq!(all.constant_limbs(), Some(&[u64::MAX, 1][..]));
        assert!(zero.conflicts(&all));
        assert!(zero.conflicts(&exact(64, 0)));

        let joined = zero.join(all).unwrap();
        assert_eq!(joined, KnownBits::unknown(65).unwrap());
    }

    #[test]
    fn public_proofs_cover_single_bits_width_fit_and_alignment() {
        let bit = KnownBits::constant(512, &[0, 0, 1 << 7]).unwrap();
        assert_eq!(bit.known_single_bit(), Some(135));
        assert!(bit.fits_unsigned_width(136));
        assert!(!bit.fits_unsigned_width(135));
        assert_eq!(bit.low_bit_alignment(), 135);

        let unknown = KnownBits::unknown(512).unwrap();
        assert_eq!(unknown.known_single_bit(), None);
        assert!(!unknown.fits_unsigned_width(511));
        assert_eq!(unknown.low_bit_alignment(), 0);
    }

    #[test]
    fn exhaustive_exact_arithmetic_and_bitwise_widths_one_through_eight() {
        for width in 1..=8 {
            let mask = mask(width);
            for a in 0..=mask {
                let ka = exact(width, a);
                assert_eq!(value(ka.not()), !a & mask);
                assert_eq!(value(ka.neg()), a.wrapping_neg() & mask);

                for b in 0..=mask {
                    let kb = exact(width, b);
                    assert_eq!(value(ka.and(kb).unwrap()), a & b);
                    assert_eq!(value(ka.or(kb).unwrap()), a | b);
                    assert_eq!(value(ka.xor(kb).unwrap()), a ^ b);
                    assert_eq!(value(ka.and_not(kb).unwrap()), a & !b & mask);
                    assert_eq!(value(ka.or_not(kb).unwrap()), (a | !b) & mask);
                    assert_eq!(value(ka.xnor(kb).unwrap()), !(a ^ b) & mask);
                    assert_eq!(value(ka.add(kb).unwrap()), a.wrapping_add(b) & mask);
                    assert_eq!(value(ka.sub(kb).unwrap()), a.wrapping_sub(b) & mask);
                }
            }
        }
    }

    #[test]
    fn exhaustive_exact_shifts_and_rotates_widths_one_through_eight() {
        for width in 1..=8 {
            let mask = mask(width);
            for a in 0..=mask {
                let facts = exact(width, a);
                for count in 0..width {
                    let left = a.wrapping_shl(u32::from(count)) & mask;
                    let logical_right = a >> count;
                    let arithmetic_right = (signed(a, width) >> count) as u64 & mask;
                    let rotate_left = if count == 0 {
                        a
                    } else {
                        ((a << count) | (a >> (width - count))) & mask
                    };
                    let rotate_right = if count == 0 {
                        a
                    } else {
                        ((a >> count) | (a << (width - count))) & mask
                    };

                    assert_eq!(value(facts.shl(count).unwrap()), left);
                    assert_eq!(value(facts.lshr(count).unwrap()), logical_right);
                    assert_eq!(value(facts.ashr(count).unwrap()), arithmetic_right);
                    assert_eq!(value(facts.rol(count).unwrap()), rotate_left);
                    assert_eq!(value(facts.ror(count).unwrap()), rotate_right);
                }
                assert!(facts.shl(width).is_none());
                assert!(facts.lshr(width).is_none());
                assert!(facts.ashr(width).is_none());
                assert!(facts.rol(width).is_none());
                assert!(facts.ror(width).is_none());
            }
        }
    }

    #[test]
    fn exhaustive_exact_parallel_deposit_and_extract_widths_one_through_eight() {
        for width in 1..=8 {
            let value_mask = mask(width);
            for source in 0..=value_mask {
                for selector in 0..=value_mask {
                    let source_facts = exact(width, source);
                    let selector_facts = exact(width, selector);
                    assert_eq!(
                        value(source_facts.pdep(selector_facts).unwrap()),
                        concrete_pdep(source, selector, width)
                    );
                    assert_eq!(
                        value(source_facts.pext(selector_facts).unwrap()),
                        concrete_pext(source, selector, width)
                    );
                }
            }
        }
    }

    #[test]
    fn exhaustive_bmi2_permutation_algebra_widths_one_through_six() {
        for width in 1..=6 {
            let value_mask = mask(width);
            for selector in 0..=value_mask {
                let complement = !selector & value_mask;
                assert_eq!(
                    concrete_pdep(value_mask, selector, width),
                    selector,
                    "pdep(-1, m) at width={width} m={selector:#x}"
                );
                assert_eq!(
                    concrete_pext(complement, selector, width),
                    0,
                    "pext(~m, m) at width={width} m={selector:#x}"
                );

                for a in 0..=value_mask {
                    let deposited = concrete_pdep(a, selector, width);
                    assert_eq!(deposited & complement, 0);
                    assert_eq!(deposited & selector, deposited);
                    assert_eq!(
                        concrete_pdep(concrete_pext(a, selector, width), selector, width),
                        a & selector
                    );

                    for b in 0..=value_mask {
                        let extracted_a = concrete_pext(a, selector, width);
                        let extracted_b = concrete_pext(b, selector, width);
                        let extracted_a_complement = concrete_pext(a, complement, width);
                        let extracted_b_complement = concrete_pext(b, complement, width);
                        for operation in 0..3 {
                            let apply = |left, right| match operation {
                                0 => left & right,
                                1 => left | right,
                                2 => left ^ right,
                                _ => unreachable!(),
                            };
                            let whole = apply(a, b) & value_mask;
                            let selected =
                                concrete_pdep(apply(extracted_a, extracted_b), selector, width);
                            assert_eq!(selected, whole & selector);
                            let unselected = concrete_pdep(
                                apply(extracted_a_complement, extracted_b_complement),
                                complement,
                                width,
                            );
                            assert_eq!(selected | unselected, whole);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn exhaustive_partial_parallel_deposit_and_extract_are_sound() {
        for width in 1..=4 {
            let states = 3_u64.pow(u32::from(width));
            let value_mask = mask(width);
            for source_state in 0..states {
                let source_facts = ternary_facts(width, source_state);
                for selector_state in 0..states {
                    let selector_facts = ternary_facts(width, selector_state);
                    let deposited = source_facts.pdep(selector_facts).unwrap();
                    let extracted = source_facts.pext(selector_facts).unwrap();
                    for source in 0..=value_mask {
                        if source_facts.conflicts(&exact(width, source)) {
                            continue;
                        }
                        for selector in 0..=value_mask {
                            if selector_facts.conflicts(&exact(width, selector)) {
                                continue;
                            }
                            assert!(
                                !deposited.conflicts(&exact(
                                    width,
                                    concrete_pdep(source, selector, width)
                                )),
                                "unsound pdep facts at width={width} source_state={source_state} selector_state={selector_state} source={source:#x} selector={selector:#x}: {deposited:?}"
                            );
                            assert!(
                                !extracted.conflicts(&exact(
                                    width,
                                    concrete_pext(source, selector, width)
                                )),
                                "unsound pext facts at width={width} source_state={source_state} selector_state={selector_state} source={source:#x} selector={selector:#x}: {extracted:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn exhaustive_partial_count_transfers_are_sound() {
        for width in 1..=6 {
            let states = 3_u64.pow(u32::from(width));
            let value_mask = mask(width);
            for state in 0..states {
                let input = ternary_facts(width, state);
                let popcnt = input.population_count();
                let leading = input.count_leading_zeros();
                let trailing = input.count_trailing_zeros();
                let popcnt_bounds = input.population_count_bounds();
                let leading_bounds = input.count_leading_zeros_bounds();
                let trailing_bounds = input.count_trailing_zeros_bounds();
                for concrete in 0..=value_mask {
                    if input.conflicts(&exact(width, concrete)) {
                        continue;
                    }
                    let exact_popcnt = exact(width, u64::from(concrete.count_ones()));
                    let exact_leading = exact(
                        width,
                        if concrete == 0 {
                            u64::from(width)
                        } else {
                            u64::from(concrete.leading_zeros() - (u64::BITS - u32::from(width)))
                        },
                    );
                    let exact_trailing = exact(
                        width,
                        if concrete == 0 {
                            u64::from(width)
                        } else {
                            u64::from(concrete.trailing_zeros())
                        },
                    );
                    assert!(!popcnt.conflicts(&exact_popcnt));
                    assert!(!leading.conflicts(&exact_leading));
                    assert!(!trailing.conflicts(&exact_trailing));
                    let exact_popcnt = concrete.count_ones() as u16;
                    let exact_leading = if concrete == 0 {
                        width
                    } else {
                        (concrete.leading_zeros() - (u64::BITS - u32::from(width))) as u16
                    };
                    let exact_trailing = if concrete == 0 {
                        width
                    } else {
                        concrete.trailing_zeros() as u16
                    };
                    assert!((popcnt_bounds.0..=popcnt_bounds.1).contains(&exact_popcnt));
                    assert!((leading_bounds.0..=leading_bounds.1).contains(&exact_leading));
                    assert!((trailing_bounds.0..=trailing_bounds.1).contains(&exact_trailing));
                }
            }
        }
    }

    #[test]
    fn partial_facts_propagate_without_inventing_bits() {
        // a0=1 and b0=1 makes sum bit 0 zero, but unknown higher inputs keep
        // the remaining result bits unknown.
        let mut a_one = [0; LIMBS];
        let mut a_zero = [0; LIMBS];
        a_one[0] = 1;
        a_zero[0] = 0;
        let a = KnownBits::from_full_masks(8, a_zero, a_one).unwrap();
        let sum = a.add(a).unwrap();
        assert_eq!(sum.known_zero_limb(0).unwrap() & 1, 1);
        assert_eq!(sum.known_one_limb(0).unwrap(), 0);

        let shifted = a.shl(3).unwrap();
        assert_eq!(shifted.known_zero_limb(0).unwrap() & 0b111, 0b111);
        assert_eq!(shifted.known_one_limb(0).unwrap(), 0b1000);

        let joined = exact(8, 0b1010_0000).join(exact(8, 0b1010_1111)).unwrap();
        assert_eq!(joined.known_one_limb(0), Some(0b1010_0000));
        assert_eq!(joined.known_zero_limb(0), Some(0b0101_0000));
    }

    #[test]
    fn boundary_widths_mask_padding_and_round_trip_constants() {
        for width in [1, 7, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512] {
            let input = [
                0x0123_4567_89ab_cdef,
                0xfedc_ba98_7654_3210,
                0xaaaa_5555_ffff_0000,
                0x1357_9bdf_2468_ace0,
                u64::MAX,
                1,
                0x8000_0000_0000_0001,
                u64::MAX,
            ];
            let facts = KnownBits::constant(width, &input).unwrap();
            assert!(facts.is_constant());
            assert_eq!(facts.not().not(), facts);
            assert_eq!(facts.constant_limbs().unwrap().len(), limb_count(width));
            let last = facts.constant_limbs().unwrap()[limb_count(width) - 1];
            assert_eq!(last & !limb_mask(width, limb_count(width) - 1), 0);
        }
    }

    #[test]
    fn arithmetic_and_shifts_cross_all_eight_limbs() {
        let all = KnownBits::constant(512, &[u64::MAX; LIMBS]).unwrap();
        let one = KnownBits::constant(512, &[1]).unwrap();
        let zero = KnownBits::constant(512, &[]).unwrap();
        assert!(all.add(one).unwrap().is_zero());
        assert!(zero.sub(one).unwrap().is_all_ones());

        let high = one.shl(511).unwrap();
        assert_eq!(high.constant_limbs().unwrap()[7], 1_u64 << 63);
        assert_eq!(high.lshr(511).unwrap(), one);
        assert_eq!(all.ashr(511).unwrap(), all);

        let bit_64 = KnownBits::constant(65, &[1]).unwrap().rol(64).unwrap();
        assert_eq!(bit_64.constant_limbs(), Some(&[0, 1][..]));
        assert_eq!(
            bit_64.ror(64).unwrap(),
            KnownBits::constant(65, &[1]).unwrap()
        );
    }

    #[test]
    fn conversions_and_permutations_cover_wide_boundaries() {
        let positive = KnownBits::constant(255, &[1]).unwrap();
        assert!(positive.zext(512).unwrap().known_zero_limb(7).unwrap() == u64::MAX);
        assert!(positive.sext(512).unwrap().known_zero_limb(7).unwrap() == u64::MAX);

        let mut negative_limbs = [0; LIMBS];
        negative_limbs[3] = 1_u64 << 62; // bit 254, the 255-bit sign bit
        let negative = KnownBits::constant(255, &negative_limbs).unwrap();
        let extended = negative.sext(512).unwrap();
        assert_eq!(extended.known_one_limb(7), Some(u64::MAX));
        assert_eq!(extended.trunc(255).unwrap(), negative);

        let low_bit = KnownBits::constant(512, &[1]).unwrap();
        assert_eq!(
            low_bit.bit_reverse().constant_limbs().unwrap()[7],
            1_u64 << 63
        );
        assert_eq!(
            low_bit.byte_swap().unwrap().constant_limbs().unwrap()[7],
            1_u64 << 56
        );
        assert!(KnownBits::constant(511, &[1])
            .unwrap()
            .byte_swap()
            .is_none());
    }

    #[test]
    fn count_and_bound_helpers_cover_high_limbs() {
        let facts = KnownBits::constant(512, &[7]).unwrap();
        assert_eq!(facts.constant_u16(), Some(7));
        assert!(facts.is_known_nonzero());
        assert!(facts.unsigned_max_less_than(8));
        assert!(!facts.unsigned_max_less_than(7));
        assert_eq!(facts.known_one_count(), 3);
        assert_eq!(facts.known_zero_count(), 509);

        let high = KnownBits::constant(512, &[0, 1]).unwrap();
        assert_eq!(high.constant_u16(), None);
        assert!(!high.unsigned_max_less_than(MAX_BITS));
        assert_eq!(
            KnownBits::compare_unsigned_limbs(
                &facts.unsigned_min_full_limbs(),
                &high.unsigned_max_full_limbs()
            ),
            Ordering::Less
        );
    }

    fn wide_value(bits: &[usize]) -> [u64; 8] {
        let mut value = [0; 8];
        for &bit in bits {
            value[bit / 64] |= 1_u64 << (bit % 64);
        }
        value
    }

    #[test]
    fn unsigned_ranges_cross_limbs_without_narrowing_or_wrap() {
        let bit_100 = wide_value(&[100]);
        let bit_200 = wide_value(&[200]);
        let bit_201 = wide_value(&[201]);
        let bit_300 = wide_value(&[300]);

        let one_at_100 = UnsignedRange::singleton_limbs(512, &bit_100).unwrap();
        let one_at_200 = UnsignedRange::singleton_limbs(512, &bit_200).unwrap();
        assert_eq!(
            one_at_200.add(one_at_200).unwrap().minimum_limbs(),
            &bit_201
        );
        assert_eq!(
            UnsignedRange::singleton_limbs(512, &bit_201)
                .unwrap()
                .sub(one_at_200)
                .unwrap()
                .minimum_limbs(),
            &bit_200
        );
        assert_eq!(
            one_at_100
                .multiply_to(one_at_200, 512)
                .unwrap()
                .minimum_limbs(),
            &bit_300
        );
        assert_eq!(one_at_200.shl(100).unwrap().minimum_limbs(), &bit_300);
        assert_eq!(
            UnsignedRange::singleton_limbs(512, &bit_300)
                .unwrap()
                .lshr(100)
                .unwrap()
                .minimum_limbs(),
            &bit_200
        );
        assert_eq!(
            UnsignedRange::singleton_limbs(512, &bit_300)
                .unwrap()
                .udiv(one_at_100)
                .unwrap()
                .minimum_limbs(),
            &bit_200
        );
        assert_eq!(
            UnsignedRange::singleton_limbs(512, &wide_value(&[1, 300, 301]))
                .unwrap()
                .udiv(UnsignedRange::singleton(512, 3).unwrap())
                .unwrap()
                .minimum_limbs(),
            &bit_300,
            "(3 * 2^300 + 2) / 3 = 2^300"
        );
        assert_eq!(
            UnsignedRange::singleton_limbs(512, &wide_value(&[200, 300]))
                .unwrap()
                .udiv(UnsignedRange::singleton_limbs(512, &wide_value(&[0, 100])).unwrap(),)
                .unwrap()
                .minimum_limbs(),
            &bit_200,
            "((2^100 + 1) * 2^200) / (2^100 + 1) = 2^200"
        );

        let numerator = UnsignedRange::singleton_limbs(512, &wide_value(&[0, 1, 2, 300])).unwrap();
        let remainder = numerator.urem(one_at_100).unwrap();
        assert!(remainder.contains_limbs(&[7]));
        assert_eq!(remainder.minimum_limbs(), &[0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            remainder.maximum_limbs(),
            &[u64::MAX, (1_u64 << 36) - 1, 0, 0, 0, 0, 0, 0]
        );

        let maximum_65 = UnsignedRange::singleton_limbs(65, &[u64::MAX, 1]).unwrap();
        let one_65 = UnsignedRange::singleton(65, 1).unwrap();
        assert!(maximum_65.add(one_65).is_none());
        assert!(UnsignedRange::from_limbs(65, &[0, 2], &[0, 2]).is_none());
        assert!(UnsignedRange::singleton_limbs(257, &bit_200)
            .unwrap()
            .multiply_to(UnsignedRange::singleton_limbs(257, &bit_100).unwrap(), 257,)
            .is_none());
    }

    #[test]
    fn unsigned_ranges_preserve_wide_known_bit_extrema_and_casts() {
        let mut zero = [0; LIMBS];
        zero[..5].fill(u64::MAX);
        zero[0] &= !(1 << 5);
        zero[3] &= !(1 << 8); // bit 200 is known one, not known zero.
        let one = wide_value(&[200]);
        let known = KnownBits::from_limb_slices(257, &zero, &one).unwrap();
        let range = UnsignedRange::from_known_bits(known).unwrap();
        assert_eq!(range.minimum_limbs(), &wide_value(&[200])[..5]);
        assert_eq!(range.maximum_limbs(), &wide_value(&[5, 200])[..5]);
        assert!(range.contains_limbs(&wide_value(&[5, 200])));
        assert!(!range.contains_limbs(&wide_value(&[6, 200])));

        let extended = range.zext(512).unwrap();
        assert_eq!(extended.minimum_limbs(), &wide_value(&[200]));
        assert_eq!(extended.maximum_limbs(), &wide_value(&[5, 200]));
        assert_eq!(extended.trunc(256).unwrap(), range.trunc(256).unwrap());
        assert!(range.sext(512).is_some());

        let signed = UnsignedRange::singleton_limbs(257, &wide_value(&[256])).unwrap();
        assert!(signed.sext(512).is_none());
        assert!(signed.trunc(256).is_none());
    }

    #[test]
    fn unsigned_range_exact_transfers_match_u128_across_limb_boundaries() {
        let mut rng = Rng::new(0x7261_6e67_652d_7769);
        for width in [65_u16, 100, 127, 128] {
            let mask = if width == 128 {
                u128::MAX
            } else {
                (1_u128 << width) - 1
            };
            let limbs = |value: u128| [value as u64, (value >> 64) as u64];
            let exact_value = |range: UnsignedRange| {
                assert!(range.is_singleton());
                let limbs = range.minimum_limbs();
                u128::from(limbs[0]) | (u128::from(limbs.get(1).copied().unwrap_or(0)) << 64)
            };

            for _ in 0..512 {
                let left_value = (u128::from(rng.next()) | (u128::from(rng.next()) << 64)) & mask;
                let right_value = (u128::from(rng.next()) | (u128::from(rng.next()) << 64)) & mask;
                let left = UnsignedRange::singleton_limbs(width, &limbs(left_value)).unwrap();
                let right = UnsignedRange::singleton_limbs(width, &limbs(right_value)).unwrap();

                let expected_add = left_value
                    .checked_add(right_value)
                    .filter(|value| *value <= mask);
                assert_eq!(left.add(right).map(exact_value), expected_add);
                let expected_sub = left_value.checked_sub(right_value);
                assert_eq!(left.sub(right).map(exact_value), expected_sub);
                let expected_mul = left_value
                    .checked_mul(right_value)
                    .filter(|value| *value <= mask);
                assert_eq!(
                    left.multiply_to(right, width).map(exact_value),
                    expected_mul
                );

                if let (Some(expected_div), Some(expected_rem)) = (
                    left_value.checked_div(right_value),
                    left_value.checked_rem(right_value),
                ) {
                    assert_eq!(exact_value(left.udiv(right).unwrap()), expected_div);
                    assert!(left
                        .urem(right)
                        .unwrap()
                        .contains_limbs(&limbs(expected_rem)));
                }

                let count = (rng.next() % u64::from(width)) as u16;
                let expected_shl =
                    (count == 0 || left_value <= (mask >> count)).then(|| left_value << count);
                assert_eq!(left.shl(count).map(exact_value), expected_shl);
                assert_eq!(exact_value(left.lshr(count).unwrap()), left_value >> count);
            }
        }
    }

    /// The only bit fact a product carries is its alignment, so that is what
    /// the soundness check exercises: two operands known only to be multiples
    /// of a power of two, against every concrete pair they admit.
    #[test]
    fn a_product_keeps_the_trailing_zeros_of_both_operands() {
        let multiple_of = |shift: u16| {
            let low = if shift == 0 {
                0
            } else {
                u64::MAX >> (64 - shift)
            };
            KnownBits::from_limb_slices(64, &[low], &[]).unwrap()
        };
        let mut rng = Rng::new(0x5eed_0f0f);
        for left_shift in 0..12_u16 {
            for right_shift in 0..12_u16 {
                let product = multiple_of(left_shift)
                    .multiply(multiple_of(right_shift))
                    .unwrap();
                assert_eq!(product.low_bit_alignment(), left_shift + right_shift);
                for _ in 0..64 {
                    let left = rng.next() << left_shift;
                    let right = rng.next() << right_shift;
                    assert!(
                        !product.conflicts(&exact(64, left.wrapping_mul(right))),
                        "{left:#x} * {right:#x} is outside the product facts"
                    );
                }
            }
        }
        // Alignment at or above the width leaves nothing but zero.
        assert!(multiple_of(32).multiply(multiple_of(32)).unwrap().is_zero());
        // Two constants multiply exactly.
        assert_eq!(value(exact(64, 3).multiply(exact(64, 5)).unwrap()), 15);
        // An overflowing constant product still reports its alignment.
        let big = exact(64, 1 << 40);
        assert_eq!(big.multiply(big).unwrap().low_bit_alignment(), 64);
    }

    // The bit-serial transfers the limb-parallel ones replaced.  They are kept
    // here verbatim so every rewrite can be differentially checked against the
    // implementation it supersedes.

    fn possible_values(zero: &[u64; LIMBS], one: &[u64; LIMBS], bit: usize) -> [u8; 2] {
        if bit_is_set(zero, bit) {
            [0, 0]
        } else if bit_is_set(one, bit) {
            [1, 1]
        } else {
            [0, 1]
        }
    }

    fn values_in_set(set: u8) -> impl Iterator<Item = u8> {
        (0..=1).filter(move |value| set & (1 << value) != 0)
    }

    fn record_known_output(
        zero: &mut [u64; LIMBS],
        one: &mut [u64; LIMBS],
        bit: usize,
        outputs: u8,
    ) {
        match outputs {
            0b01 => set_bit(zero, bit),
            0b10 => set_bit(one, bit),
            0b11 => {}
            _ => unreachable!("an output bit must have at least one value"),
        }
    }

    fn reference_add(a: KnownBits, b: KnownBits, carry_in: bool) -> Option<KnownBits> {
        if a.width != b.width {
            return None;
        }
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        let mut carries = 1_u8 << u8::from(carry_in);
        for bit in 0..usize::from(a.width) {
            let mut outputs = 0_u8;
            let mut next_carries = 0_u8;
            for x in possible_values(&a.zero, &a.one, bit) {
                for y in possible_values(&b.zero, &b.one, bit) {
                    for carry in values_in_set(carries) {
                        let sum = x + y + carry;
                        outputs |= 1 << (sum & 1);
                        next_carries |= 1 << (sum >> 1);
                    }
                }
            }
            record_known_output(&mut zero, &mut one, bit, outputs);
            carries = next_carries;
        }
        KnownBits::from_full_masks(a.width, zero, one)
    }

    fn reference_sub(a: KnownBits, b: KnownBits) -> Option<KnownBits> {
        if a.width != b.width {
            return None;
        }
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        let mut borrows = 0b01_u8;
        for bit in 0..usize::from(a.width) {
            let mut outputs = 0_u8;
            let mut next_borrows = 0_u8;
            for x in possible_values(&a.zero, &a.one, bit) {
                for y in possible_values(&b.zero, &b.one, bit) {
                    for borrow in values_in_set(borrows) {
                        let difference = x as i8 - y as i8 - borrow as i8;
                        outputs |= 1 << (difference & 1) as u8;
                        next_borrows |= 1 << u8::from(difference < 0);
                    }
                }
            }
            record_known_output(&mut zero, &mut one, bit, outputs);
            borrows = next_borrows;
        }
        KnownBits::from_full_masks(a.width, zero, one)
    }

    fn reference_set_range(limbs: &mut [u64; LIMBS], start: u16, end: u16, width: u16) {
        let end = end.min(width);
        for bit in start.min(end)..end {
            set_bit(limbs, usize::from(bit));
        }
    }

    fn reference_rotate(bits: KnownBits, count: u16, left: bool) -> KnownBits {
        let width = usize::from(bits.width);
        let count = usize::from(count);
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for source in 0..width {
            let target = if left {
                (source + count) % width
            } else {
                (source + width - count) % width
            };
            copy_known_bit(&bits.zero, &bits.one, source, &mut zero, &mut one, target);
        }
        KnownBits::from_full_masks(bits.width, zero, one).expect("rotation preserves valid masks")
    }

    fn reference_insert_lane(bits: KnownBits, lane: u32, element: KnownBits) -> Option<KnownBits> {
        let offset = lane.checked_mul(u32::from(element.width))?;
        let end = offset.checked_add(u32::from(element.width))?;
        if end > u32::from(bits.width) {
            return None;
        }
        let offset = usize::try_from(offset).ok()?;
        let end = usize::try_from(end).ok()?;
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for target in 0..usize::from(bits.width) {
            if (offset..end).contains(&target) {
                copy_known_bit(
                    &element.zero,
                    &element.one,
                    target - offset,
                    &mut zero,
                    &mut one,
                    target,
                );
            } else {
                copy_known_bit(&bits.zero, &bits.one, target, &mut zero, &mut one, target);
            }
        }
        KnownBits::from_full_masks(bits.width, zero, one)
    }

    fn reference_bit_reverse(bits: KnownBits) -> KnownBits {
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for source in 0..usize::from(bits.width) {
            let target = usize::from(bits.width) - 1 - source;
            copy_known_bit(&bits.zero, &bits.one, source, &mut zero, &mut one, target);
        }
        KnownBits::from_full_masks(bits.width, zero, one)
            .expect("permutation preserves valid masks")
    }

    fn reference_byte_swap(bits: KnownBits) -> Option<KnownBits> {
        if !bits.width.is_multiple_of(8) {
            return None;
        }
        let bytes = usize::from(bits.width / 8);
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for source in 0..usize::from(bits.width) {
            let source_byte = source / 8;
            let target = (bytes - 1 - source_byte) * 8 + source % 8;
            copy_known_bit(&bits.zero, &bits.one, source, &mut zero, &mut one, target);
        }
        KnownBits::from_full_masks(bits.width, zero, one)
    }

    /// Widths spanning limb boundaries, partial top limbs, and both extremes.
    const BOUNDARY_WIDTHS: [u16; 15] = [
        1, 6, 7, 8, 63, 64, 65, 100, 127, 128, 129, 255, 256, 511, 512,
    ];

    /// Deterministic mixer so the randomized differentials are reproducible.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let mut mixed = self.0;
            mixed ^= mixed >> 33;
            mixed = mixed.wrapping_mul(0xff51_afd7_ed55_8ccd);
            mixed ^= mixed >> 33;
            mixed
        }
    }

    /// Lattice point whose known density is selected by `shape`.
    fn random_lattice(rng: &mut Rng, width: u16, shape: u64) -> KnownBits {
        let mut zero = [0; LIMBS];
        let mut one = [0; LIMBS];
        for index in 0..limb_count(width) {
            let value = rng.next();
            let known = match shape % 4 {
                0 => 0,
                1 => u64::MAX,
                2 => rng.next(),
                _ => rng.next() | rng.next(),
            };
            zero[index] = !value & known;
            one[index] = value & known;
        }
        KnownBits::from_full_masks(width, zero, one).expect("disjoint masks stay valid")
    }

    /// Every known/unknown assignment of a narrow width.
    fn lattice_states(width: u16) -> Vec<KnownBits> {
        let mut states = vec![KnownBits::unknown(width).unwrap()];
        for bit in 0..usize::from(width) {
            let mut next = Vec::with_capacity(states.len() * 3);
            for state in &states {
                let mut known_zero = *state;
                set_bit(&mut known_zero.zero, bit);
                let mut known_one = *state;
                set_bit(&mut known_one.one, bit);
                next.push(*state);
                next.push(known_zero);
                next.push(known_one);
            }
            states = next;
        }
        states
    }

    /// Concrete values a narrow lattice point admits.
    fn concrete_values(bits: KnownBits) -> Vec<u64> {
        let mask = mask(bits.width);
        (0..=mask)
            .filter(|value| (value & bits.zero[0]) == 0 && (!value & bits.one[0] & mask) == 0)
            .collect()
    }

    fn assert_padding_is_clear(bits: &KnownBits) {
        let count = limb_count(bits.width);
        let last = limb_mask(bits.width, count - 1);
        assert_eq!(
            bits.zero[count - 1] & !last,
            0,
            "zero padding {}",
            bits.width
        );
        assert_eq!(bits.one[count - 1] & !last, 0, "one padding {}", bits.width);
        assert!(bits.zero[count..].iter().all(|limb| *limb == 0));
        assert!(bits.one[count..].iter().all(|limb| *limb == 0));
        assert!((0..count).all(|index| bits.zero[index] & bits.one[index] == 0));
    }

    #[test]
    fn limb_parallel_add_and_sub_match_the_bit_serial_transfer_exhaustively() {
        for width in 1..=5_u16 {
            let states = lattice_states(width);
            for &a in &states {
                for &b in &states {
                    for carry_in in [false, true] {
                        let actual = a.add_with_carry(b, carry_in).unwrap();
                        let expected = reference_add(a, b, carry_in).unwrap();
                        assert_eq!(actual, expected, "add width {width} carry {carry_in}");
                        assert_padding_is_clear(&actual);
                    }
                    let actual = a.sub(b).unwrap();
                    let expected = reference_sub(a, b).unwrap();
                    assert_eq!(actual, expected, "sub width {width}");
                    assert_padding_is_clear(&actual);
                }
            }
        }
    }

    #[test]
    fn add_and_sub_transfers_stay_sound_and_maximally_precise() {
        // Concretize both lattice points and compare the transfer against the
        // exact set of reachable results: no invented bit, and no lost bit.
        for width in 1..=4_u16 {
            let mask = mask(width);
            let states = lattice_states(width);
            for &a in &states {
                let left = concrete_values(a);
                for &b in &states {
                    let right = concrete_values(b);
                    for carry_in in [false, true] {
                        let mut union_zero = 0_u64;
                        let mut union_one = 0_u64;
                        let mut difference_zero = 0_u64;
                        let mut difference_one = 0_u64;
                        for &x in &left {
                            for &y in &right {
                                let sum =
                                    x.wrapping_add(y).wrapping_add(u64::from(carry_in)) & mask;
                                union_one |= sum;
                                union_zero |= !sum & mask;
                                let difference = x.wrapping_sub(y) & mask;
                                difference_one |= difference;
                                difference_zero |= !difference & mask;
                            }
                        }

                        let sum = a.add_with_carry(b, carry_in).unwrap();
                        assert_eq!(sum.one[0], !union_zero & mask, "sum ones width {width}");
                        assert_eq!(sum.zero[0], !union_one & mask, "sum zeros width {width}");

                        if carry_in {
                            let difference = a.sub(b).unwrap();
                            assert_eq!(
                                difference.one[0],
                                !difference_zero & mask,
                                "difference ones width {width}"
                            );
                            assert_eq!(
                                difference.zero[0],
                                !difference_one & mask,
                                "difference zeros width {width}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn limb_parallel_add_and_sub_match_the_bit_serial_transfer_at_boundary_widths() {
        let mut rng = Rng::new(0x5eed_0007_add5_ab00);
        for width in BOUNDARY_WIDTHS {
            for round in 0..64_u64 {
                let a = random_lattice(&mut rng, width, round);
                let b = random_lattice(&mut rng, width, round / 4);
                for carry_in in [false, true] {
                    let actual = a.add_with_carry(b, carry_in).unwrap();
                    let expected = reference_add(a, b, carry_in).unwrap();
                    assert_eq!(actual, expected, "add width {width} round {round}");
                    assert_padding_is_clear(&actual);
                }
                let actual = a.sub(b).unwrap();
                let expected = reference_sub(a, b).unwrap();
                assert_eq!(actual, expected, "sub width {width} round {round}");
                assert_padding_is_clear(&actual);
                assert_eq!(a.neg(), reference_sub(exact_zero(width), a).unwrap());
            }
            // Mismatched widths stay rejected, and width zero is unconstructible.
            assert!(KnownBits::unknown(0).is_none());
            if width != 512 {
                let wider = KnownBits::unknown(width + 1).unwrap();
                assert!(KnownBits::unknown(width).unwrap().add(wider).is_none());
                assert!(KnownBits::unknown(width).unwrap().sub(wider).is_none());
            }
        }
    }

    fn exact_zero(width: u16) -> KnownBits {
        KnownBits::constant(width, &[]).unwrap()
    }

    #[test]
    fn fully_unknown_operands_short_circuit_without_losing_facts() {
        for width in BOUNDARY_WIDTHS {
            let unknown = KnownBits::unknown(width).unwrap();
            let known = KnownBits::constant(width, &[0x1234_5678_9abc_def0; LIMBS]).unwrap();
            for carry_in in [false, true] {
                assert_eq!(unknown.add_with_carry(known, carry_in).unwrap(), unknown);
                assert_eq!(known.add_with_carry(unknown, carry_in).unwrap(), unknown);
                assert_eq!(
                    unknown.add_with_carry(unknown, carry_in).unwrap(),
                    reference_add(unknown, unknown, carry_in).unwrap()
                );
            }
            assert_eq!(known.sub(unknown).unwrap(), unknown);
        }
    }

    #[test]
    fn limb_masked_set_range_matches_the_bit_serial_fill() {
        let bounds = [
            0_u16, 1, 7, 8, 31, 32, 63, 64, 65, 100, 127, 128, 255, 256, 383, 384, 511, 512,
        ];
        for width in BOUNDARY_WIDTHS {
            for start in bounds {
                for end in bounds {
                    let mut actual = [0; LIMBS];
                    let mut expected = [0; LIMBS];
                    set_range(&mut actual, start, end, width);
                    reference_set_range(&mut expected, start, end, width);
                    assert_eq!(actual, expected, "width {width} range {start}..{end}");
                }
                // The fill must also preserve bits already present.
                let mut actual = [u64::MAX; LIMBS];
                let mut expected = [u64::MAX; LIMBS];
                set_range(&mut actual, start, width, width);
                reference_set_range(&mut expected, start, width, width);
                assert_eq!(actual, expected, "width {width} tail from {start}");
            }
        }
    }

    #[test]
    fn limb_parallel_rotate_matches_the_bit_serial_permutation() {
        let mut rng = Rng::new(0x5eed_0008_0102_0304);
        for width in BOUNDARY_WIDTHS {
            let mut counts: Vec<u16> = (0..width.min(9)).collect();
            counts.extend([
                width - 1,
                width / 2,
                (width.saturating_sub(65)).max(1) % width,
                (width - 1) % 64,
            ]);
            for count in counts {
                for round in 0..6_u64 {
                    let facts = random_lattice(&mut rng, width, round);
                    let left = facts.rol(count).unwrap();
                    assert_eq!(
                        left,
                        reference_rotate(facts, count, true),
                        "rol {width}/{count}"
                    );
                    assert_padding_is_clear(&left);
                    let right = facts.ror(count).unwrap();
                    assert_eq!(
                        right,
                        reference_rotate(facts, count, false),
                        "ror {width}/{count}"
                    );
                    assert_padding_is_clear(&right);
                    assert_eq!(left.ror(count).unwrap(), facts, "rotate round trip");
                }
            }
            assert!(KnownBits::unknown(width).unwrap().rol(width).is_none());
            assert!(KnownBits::unknown(width).unwrap().ror(width).is_none());
        }
    }

    #[test]
    fn rotating_by_zero_is_the_identity() {
        // `rol`/`ror` only reject `count >= width`, so a zero count is legal and
        // must not route through a degenerate full-width shift.
        let mut rng = Rng::new(0x5eed_0009_0000_0000);
        for width in BOUNDARY_WIDTHS {
            for round in 0..4_u64 {
                let facts = random_lattice(&mut rng, width, round);
                assert_eq!(facts.rol(0).unwrap(), facts, "rol(0) at {width}");
                assert_eq!(facts.ror(0).unwrap(), facts, "ror(0) at {width}");
                assert_eq!(facts.rol(0).unwrap(), reference_rotate(facts, 0, true));
                assert_eq!(facts.ror(0).unwrap(), reference_rotate(facts, 0, false));
            }
        }
    }

    #[test]
    fn limb_masked_insert_lane_matches_the_bit_serial_copy() {
        let mut rng = Rng::new(0x5eed_000a_1111_2222);
        for width in BOUNDARY_WIDTHS {
            for element_bits in [1_u16, 3, 8, 16, 32, 64, 65, 128] {
                for lane in 0..6_u32 {
                    for round in 0..3_u64 {
                        let facts = random_lattice(&mut rng, width, round);
                        let element = random_lattice(&mut rng, element_bits, round + 1);
                        let actual = facts.insert_lane(lane, element);
                        let expected = reference_insert_lane(facts, lane, element);
                        assert_eq!(
                            actual, expected,
                            "insert {width}/{element_bits} lane {lane}"
                        );
                        if let Some(actual) = actual {
                            assert_padding_is_clear(&actual);
                            assert_eq!(
                                actual.extract_lane(lane, element_bits).unwrap(),
                                element,
                                "inserted lane reads back"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn limb_parallel_bit_reverse_and_byte_swap_match_the_bit_serial_permutation() {
        let mut rng = Rng::new(0x5eed_000b_3333_4444);
        for width in BOUNDARY_WIDTHS {
            for round in 0..12_u64 {
                let facts = random_lattice(&mut rng, width, round);
                let reversed = facts.bit_reverse();
                assert_eq!(reversed, reference_bit_reverse(facts), "bitrev {width}");
                assert_padding_is_clear(&reversed);
                assert_eq!(reversed.bit_reverse(), facts, "bitrev round trip");

                let swapped = facts.byte_swap();
                assert_eq!(swapped, reference_byte_swap(facts), "bswap {width}");
                assert_eq!(swapped.is_some(), width % 8 == 0);
                if let Some(swapped) = swapped {
                    assert_padding_is_clear(&swapped);
                    assert_eq!(swapped.byte_swap().unwrap(), facts, "bswap round trip");
                }
            }
        }
    }

    #[test]
    fn set_range_consumers_match_the_bit_serial_fill() {
        let mut rng = Rng::new(0x5eed_000c_5555_6666);
        for width in BOUNDARY_WIDTHS {
            for count in [0_u16, 1, 7, 63, 64, 65, width - 1, width / 2] {
                if count >= width {
                    continue;
                }
                for round in 0..4_u64 {
                    let facts = random_lattice(&mut rng, width, round);

                    let mut zero = shift_left(facts.zero, count, width);
                    reference_set_range(&mut zero, 0, count, width);
                    let one = shift_left(facts.one, count, width);
                    assert_eq!(
                        facts.shl(count).unwrap(),
                        KnownBits::from_full_masks(width, zero, one).unwrap(),
                        "shl {width}/{count}"
                    );

                    let mut zero = shift_right(facts.zero, count, width);
                    reference_set_range(&mut zero, width - count, width, width);
                    let one = shift_right(facts.one, count, width);
                    assert_eq!(
                        facts.lshr(count).unwrap(),
                        KnownBits::from_full_masks(width, zero, one).unwrap(),
                        "lshr {width}/{count}"
                    );

                    let sign = usize::from(width - 1);
                    let mut zero = shift_right(facts.zero, count, width);
                    let mut one = shift_right(facts.one, count, width);
                    if bit_is_set(&facts.zero, sign) {
                        reference_set_range(&mut zero, width - count, width, width);
                    } else if bit_is_set(&facts.one, sign) {
                        reference_set_range(&mut one, width - count, width, width);
                    }
                    assert_eq!(
                        facts.ashr(count).unwrap(),
                        KnownBits::from_full_masks(width, zero, one).unwrap(),
                        "ashr {width}/{count}"
                    );
                }
            }

            for to_width in [width, width + 1, 511, 512] {
                if to_width < width || !valid_width(to_width) {
                    continue;
                }
                for round in 0..4_u64 {
                    let facts = random_lattice(&mut rng, width, round);

                    let mut zero = facts.zero;
                    reference_set_range(&mut zero, width, to_width, to_width);
                    assert_eq!(
                        facts.zext(to_width).unwrap(),
                        KnownBits::from_full_masks(to_width, zero, facts.one).unwrap(),
                        "zext {width}->{to_width}"
                    );

                    let sign = usize::from(width - 1);
                    let mut zero = facts.zero;
                    let mut one = facts.one;
                    if bit_is_set(&facts.zero, sign) {
                        reference_set_range(&mut zero, width, to_width, to_width);
                    } else if bit_is_set(&facts.one, sign) {
                        reference_set_range(&mut one, width, to_width, to_width);
                    }
                    assert_eq!(
                        facts.sext(to_width).unwrap(),
                        KnownBits::from_full_masks(to_width, zero, one).unwrap(),
                        "sext {width}->{to_width}"
                    );
                }
            }
        }
    }
}
