//! Shared exact integer evaluation for production consumers.
//!
//! This module owns no IR identities, symbolic arena, or solver policy.  It is
//! the common width/operation truth used by neutral-IR folding, known-bits exact
//! transfer, and symbolic constant folding.  Invalid partial operations are
//! data, not an invented constant and not an implicit host-language panic.

use std::cmp::Ordering;
use std::fmt;

use crate::{BinOp, CmpOp, UnOp};

pub const MAX_EXACT_BITS: u16 = 512;
const LIMBS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ExactBitVec {
    bits: u16,
    limbs: [u64; LIMBS],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BitVecConversion {
    ZeroExtend,
    SignExtend,
    Truncate,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum InvalidBitVecOperation {
    DivideByZero,
    SignedDivisionOverflow,
    ShiftCountOutOfRange {
        width: u16,
        count: Option<u16>,
    },
    NonByteWidth {
        width: u16,
    },
    ExtractOutOfRange {
        offset: u16,
        bits: u16,
        value_bits: u16,
    },
    LaneOutOfRange {
        lane: u32,
        element_bits: u16,
        value_bits: u16,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum ExactEval {
    Value(ExactBitVec),
    Invalid(InvalidBitVecOperation),
}

impl ExactEval {
    pub const fn value(self) -> Option<ExactBitVec> {
        match self {
            Self::Value(value) => Some(value),
            Self::Invalid(_) => None,
        }
    }

    pub const fn invalid(self) -> Option<InvalidBitVecOperation> {
        match self {
            Self::Invalid(invalid) => Some(invalid),
            Self::Value(_) => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum BitVecError {
    InvalidWidth {
        bits: u16,
    },
    WidthMismatch {
        left: u16,
        right: u16,
    },
    ResultTooWide {
        bits: u32,
    },
    InvalidConversion {
        kind: BitVecConversion,
        from_bits: u16,
        to_bits: u16,
    },
}

impl fmt::Display for BitVecError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for BitVecError {}

impl ExactBitVec {
    pub fn new(bits: u16, limbs: &[u64]) -> Result<Self, BitVecError> {
        validate_width(bits)?;
        let mut value = [0; LIMBS];
        let count = limb_count(bits);
        let copied = count.min(limbs.len());
        value[..copied].copy_from_slice(&limbs[..copied]);
        normalize(&mut value, bits);
        Ok(Self { bits, limbs: value })
    }

    pub fn from_u64(bits: u16, value: u64) -> Result<Self, BitVecError> {
        Self::new(bits, &[value])
    }

    pub fn zero(bits: u16) -> Result<Self, BitVecError> {
        Self::new(bits, &[])
    }

    pub fn all_ones(bits: u16) -> Result<Self, BitVecError> {
        Self::new(bits, &[u64::MAX; LIMBS])
    }

    pub const fn bits(self) -> u16 {
        self.bits
    }

    pub fn limbs(&self) -> &[u64] {
        &self.limbs[..limb_count(self.bits)]
    }

    pub fn into_limbs(self) -> Vec<u64> {
        self.limbs().to_vec()
    }

    pub fn as_u64(self) -> Option<u64> {
        (self.bits <= 64).then_some(self.limbs[0])
    }

    pub fn as_u16(self) -> Option<u16> {
        let value = self.as_small_u64()?;
        u16::try_from(value).ok()
    }

    pub fn is_zero(self) -> bool {
        self.limbs().iter().all(|limb| *limb == 0)
    }

    pub fn is_one(self) -> bool {
        self.limbs[0] == 1 && self.limbs()[1..].iter().all(|limb| *limb == 0)
    }

    pub fn is_all_ones(self) -> bool {
        self == Self::all_ones(self.bits).expect("an existing value has a valid width")
    }

    pub fn bit(self, bit: u16) -> Option<bool> {
        (bit < self.bits).then(|| self.bit_unchecked(bit))
    }

    pub fn cmp_unsigned(self, other: Self) -> Result<Ordering, BitVecError> {
        ensure_same_width(self, other)?;
        Ok(self.cmp_unsigned_unchecked(other))
    }

    pub fn cmp_signed(self, other: Self) -> Result<Ordering, BitVecError> {
        ensure_same_width(self, other)?;
        Ok(self.cmp_signed_unchecked(other))
    }

    pub fn convert(self, kind: BitVecConversion, to_bits: u16) -> Result<Self, BitVecError> {
        validate_width(to_bits)?;
        let valid = match kind {
            BitVecConversion::ZeroExtend | BitVecConversion::SignExtend => to_bits > self.bits,
            BitVecConversion::Truncate => to_bits < self.bits,
        };
        if !valid {
            return Err(BitVecError::InvalidConversion {
                kind,
                from_bits: self.bits,
                to_bits,
            });
        }
        Ok(self.resize(to_bits, matches!(kind, BitVecConversion::SignExtend)))
    }

    pub fn extract(self, offset: u16, bits: u16) -> Result<ExactEval, BitVecError> {
        validate_width(bits)?;
        let Some(end) = offset.checked_add(bits) else {
            return Ok(ExactEval::Invalid(
                InvalidBitVecOperation::ExtractOutOfRange {
                    offset,
                    bits,
                    value_bits: self.bits,
                },
            ));
        };
        if end > self.bits {
            return Ok(ExactEval::Invalid(
                InvalidBitVecOperation::ExtractOutOfRange {
                    offset,
                    bits,
                    value_bits: self.bits,
                },
            ));
        }
        let mut output = Self::zero(bits)?;
        for target in 0..bits {
            if self.bit_unchecked(offset + target) {
                output.set_bit(target);
            }
        }
        Ok(ExactEval::Value(output))
    }

    pub fn extract_lane(self, lane: u32, element_bits: u16) -> Result<ExactEval, BitVecError> {
        validate_width(element_bits)?;
        let offset = lane.checked_mul(u32::from(element_bits));
        let valid = offset
            .and_then(|offset| offset.checked_add(u32::from(element_bits)))
            .is_some_and(|end| end <= u32::from(self.bits));
        if !valid {
            return Ok(ExactEval::Invalid(InvalidBitVecOperation::LaneOutOfRange {
                lane,
                element_bits,
                value_bits: self.bits,
            }));
        }
        self.extract(offset.unwrap() as u16, element_bits)
    }

    pub fn insert(self, offset: u16, value: Self) -> Result<ExactEval, BitVecError> {
        let Some(end) = offset.checked_add(value.bits) else {
            return Ok(ExactEval::Invalid(
                InvalidBitVecOperation::ExtractOutOfRange {
                    offset,
                    bits: value.bits,
                    value_bits: self.bits,
                },
            ));
        };
        if end > self.bits {
            return Ok(ExactEval::Invalid(
                InvalidBitVecOperation::ExtractOutOfRange {
                    offset,
                    bits: value.bits,
                    value_bits: self.bits,
                },
            ));
        }
        let mut output = self;
        for source in 0..value.bits {
            output.assign_bit(offset + source, value.bit_unchecked(source));
        }
        Ok(ExactEval::Value(output))
    }

    fn sign(self) -> bool {
        self.bit_unchecked(self.bits - 1)
    }

    fn bit_unchecked(self, bit: u16) -> bool {
        self.limbs[usize::from(bit / 64)] & (1_u64 << (bit % 64)) != 0
    }

    fn set_bit(&mut self, bit: u16) {
        self.limbs[usize::from(bit / 64)] |= 1_u64 << (bit % 64);
    }

    fn assign_bit(&mut self, bit: u16, value: bool) {
        let mask = 1_u64 << (bit % 64);
        let limb = &mut self.limbs[usize::from(bit / 64)];
        if value {
            *limb |= mask;
        } else {
            *limb &= !mask;
        }
    }

    fn as_small_u64(self) -> Option<u64> {
        self.limbs()[1..]
            .iter()
            .all(|limb| *limb == 0)
            .then_some(self.limbs[0])
    }

    fn cmp_unsigned_unchecked(self, other: Self) -> Ordering {
        for index in (0..limb_count(self.bits)).rev() {
            match self.limbs[index].cmp(&other.limbs[index]) {
                Ordering::Equal => {}
                ordering => return ordering,
            }
        }
        Ordering::Equal
    }

    fn cmp_signed_unchecked(self, other: Self) -> Ordering {
        match (self.sign(), other.sign()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => self.cmp_unsigned_unchecked(other),
        }
    }

    fn wrapping_add(self, other: Self) -> Self {
        let mut output = [0; LIMBS];
        let mut carry = 0_u128;
        for (index, limb) in output.iter_mut().enumerate().take(limb_count(self.bits)) {
            let sum = self.limbs[index] as u128 + other.limbs[index] as u128 + carry;
            *limb = sum as u64;
            carry = sum >> 64;
        }
        Self::new(self.bits, &output).expect("operation preserves a valid width")
    }

    fn wrapping_sub(self, other: Self) -> Self {
        let mut output = [0; LIMBS];
        let mut borrow = false;
        for (index, limb) in output.iter_mut().enumerate().take(limb_count(self.bits)) {
            let (first, first_borrow) = self.limbs[index].overflowing_sub(other.limbs[index]);
            let (second, second_borrow) = first.overflowing_sub(u64::from(borrow));
            *limb = second;
            borrow = first_borrow || second_borrow;
        }
        Self::new(self.bits, &output).expect("operation preserves a valid width")
    }

    fn wrapping_neg(self) -> Self {
        Self::zero(self.bits)
            .expect("operation preserves a valid width")
            .wrapping_sub(self)
    }

    fn resize(self, bits: u16, signed: bool) -> Self {
        let mut output = self.limbs;
        if signed && bits > self.bits && self.sign() {
            for bit in self.bits..bits {
                output[usize::from(bit / 64)] |= 1_u64 << (bit % 64);
            }
        }
        Self::new(bits, &output).expect("caller validated destination width")
    }

    fn multiply(self, other: Self, bits: u16, signed: bool) -> Self {
        let left = self.resize(bits, signed);
        let right = other.resize(bits, signed);
        let count = limb_count(bits);
        let mut output = [0; LIMBS];
        for (i, &left_limb) in left.limbs[..count].iter().enumerate() {
            let mut carry = 0_u64;
            for (j, &right_limb) in right.limbs[..count - i].iter().enumerate() {
                let slot = i + j;
                let product = left_limb as u128 * right_limb as u128;
                let product_low = product as u64;
                let product_high = (product >> 64) as u64;
                let (with_output, output_carry) = product_low.overflowing_add(output[slot]);
                let (with_carry, carry_carry) = with_output.overflowing_add(carry);
                output[slot] = with_carry;
                carry = (u128::from(product_high)
                    + u128::from(output_carry)
                    + u128::from(carry_carry)) as u64;
            }
        }
        Self::new(bits, &output).expect("operation preserves a valid width")
    }

    fn unsigned_div_rem(self, divisor: Self) -> (Self, Self) {
        let mut quotient = Self::zero(self.bits).expect("existing width is valid");
        let mut remainder = quotient;
        for bit in (0..self.bits).rev() {
            remainder = remainder.shift_left_one();
            if self.bit_unchecked(bit) {
                remainder.set_bit(0);
            }
            if remainder.cmp_unsigned_unchecked(divisor) != Ordering::Less {
                remainder = remainder.wrapping_sub(divisor);
                quotient.set_bit(bit);
            }
        }
        (quotient, remainder)
    }

    fn signed_div_rem(self, divisor: Self) -> (Self, Self) {
        let dividend_negative = self.sign();
        let divisor_negative = divisor.sign();
        let dividend = if dividend_negative {
            self.wrapping_neg()
        } else {
            self
        };
        let divisor = if divisor_negative {
            divisor.wrapping_neg()
        } else {
            divisor
        };
        let (mut quotient, mut remainder) = dividend.unsigned_div_rem(divisor);
        if dividend_negative != divisor_negative {
            quotient = quotient.wrapping_neg();
        }
        if dividend_negative {
            remainder = remainder.wrapping_neg();
        }
        (quotient, remainder)
    }

    fn shift_left_one(self) -> Self {
        let mut output = [0; LIMBS];
        let mut carry = 0;
        for (index, limb) in output.iter_mut().enumerate().take(limb_count(self.bits)) {
            let next = self.limbs[index] >> 63;
            *limb = (self.limbs[index] << 1) | carry;
            carry = next;
        }
        Self::new(self.bits, &output).expect("operation preserves a valid width")
    }

    fn shift(self, count: u16, left: bool, arithmetic: bool) -> Self {
        let mut output = Self::zero(self.bits).expect("existing width is valid");
        for target in 0..self.bits {
            let source = if left {
                target.checked_sub(count)
            } else {
                target
                    .checked_add(count)
                    .filter(|source| *source < self.bits)
            };
            let value = source.map_or(arithmetic && self.sign(), |source| {
                self.bit_unchecked(source)
            });
            if value {
                output.set_bit(target);
            }
        }
        output
    }

    fn rotate(self, count: u16, left: bool) -> Self {
        let mut output = Self::zero(self.bits).expect("existing width is valid");
        for source in 0..self.bits {
            let target = if left {
                (source + count) % self.bits
            } else {
                (source + self.bits - count) % self.bits
            };
            if self.bit_unchecked(source) {
                output.set_bit(target);
            }
        }
        output
    }

    fn bit_reverse(self) -> Self {
        let mut output = Self::zero(self.bits).expect("existing width is valid");
        for source in 0..self.bits {
            if self.bit_unchecked(source) {
                output.set_bit(self.bits - 1 - source);
            }
        }
        output
    }

    fn byte_swap(self) -> Self {
        let mut output = Self::zero(self.bits).expect("existing width is valid");
        let bytes = self.bits / 8;
        for source in 0..self.bits {
            let byte = source / 8;
            let target = (bytes - 1 - byte) * 8 + source % 8;
            if self.bit_unchecked(source) {
                output.set_bit(target);
            }
        }
        output
    }

    fn population_count(self) -> u16 {
        self.limbs()
            .iter()
            .map(|limb| limb.count_ones() as u16)
            .sum()
    }

    fn leading_zeros(self) -> u16 {
        (0..self.bits)
            .rev()
            .take_while(|bit| !self.bit_unchecked(*bit))
            .count() as u16
    }

    fn trailing_zeros(self) -> u16 {
        (0..self.bits)
            .take_while(|bit| !self.bit_unchecked(*bit))
            .count() as u16
    }

    fn signed_min(bits: u16) -> Self {
        let mut value = Self::zero(bits).expect("caller supplied a valid width");
        value.set_bit(bits - 1);
        value
    }

    fn signed_max(bits: u16) -> Self {
        let mut value = Self::all_ones(bits).expect("caller supplied a valid width");
        value.assign_bit(bits - 1, false);
        value
    }
}

pub fn evaluate_binop(
    op: BinOp,
    left: ExactBitVec,
    right: ExactBitVec,
) -> Result<ExactEval, BitVecError> {
    ensure_same_width(left, right)?;
    let operand_bits = left.bits;
    let result_bits = if matches!(op, BinOp::MulWideU | BinOp::MulWideS) {
        let bits = u32::from(operand_bits) * 2;
        if bits > u32::from(MAX_EXACT_BITS) {
            return Err(BitVecError::ResultTooWide { bits });
        }
        bits as u16
    } else {
        operand_bits
    };

    let value = match op {
        BinOp::Add => left.wrapping_add(right),
        BinOp::Sub => left.wrapping_sub(right),
        BinOp::Mul => left.multiply(right, result_bits, false),
        BinOp::MulWideU => left.multiply(right, result_bits, false),
        BinOp::MulWideS => left.multiply(right, result_bits, true),
        BinOp::UDiv | BinOp::URem | BinOp::SDiv | BinOp::SRem => {
            if right.is_zero() {
                return Ok(ExactEval::Invalid(InvalidBitVecOperation::DivideByZero));
            }
            if matches!(op, BinOp::SDiv | BinOp::SRem)
                && left == ExactBitVec::signed_min(operand_bits)
                && right.is_all_ones()
            {
                return Ok(ExactEval::Invalid(
                    InvalidBitVecOperation::SignedDivisionOverflow,
                ));
            }
            let (quotient, remainder) = if matches!(op, BinOp::UDiv | BinOp::URem) {
                left.unsigned_div_rem(right)
            } else {
                left.signed_div_rem(right)
            };
            if matches!(op, BinOp::UDiv | BinOp::SDiv) {
                quotient
            } else {
                remainder
            }
        }
        BinOp::And => bitwise(left, right, |a, b| a & b),
        BinOp::Or => bitwise(left, right, |a, b| a | b),
        BinOp::Xor => bitwise(left, right, |a, b| a ^ b),
        BinOp::AndNot => bitwise(left, right, |a, b| a & !b),
        BinOp::OrNot => bitwise(left, right, |a, b| a | !b),
        BinOp::Xnor => bitwise(left, right, |a, b| !(a ^ b)),
        BinOp::SMin | BinOp::SMax | BinOp::UMin | BinOp::UMax => {
            let ordering = if matches!(op, BinOp::SMin | BinOp::SMax) {
                left.cmp_signed_unchecked(right)
            } else {
                left.cmp_unsigned_unchecked(right)
            };
            let take_left = match op {
                BinOp::SMin | BinOp::UMin => ordering != Ordering::Greater,
                _ => ordering != Ordering::Less,
            };
            if take_left {
                left
            } else {
                right
            }
        }
        BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror => {
            let count = right.as_u16();
            let Some(count) = count.filter(|count| *count < operand_bits) else {
                return Ok(ExactEval::Invalid(
                    InvalidBitVecOperation::ShiftCountOutOfRange {
                        width: operand_bits,
                        count,
                    },
                ));
            };
            match op {
                BinOp::Shl => left.shift(count, true, false),
                BinOp::LShr => left.shift(count, false, false),
                BinOp::AShr => left.shift(count, false, true),
                BinOp::Rol => left.rotate(count, true),
                BinOp::Ror => left.rotate(count, false),
                _ => unreachable!(),
            }
        }
        BinOp::AddSatU => {
            let sum = left.wrapping_add(right);
            if sum.cmp_unsigned_unchecked(left) == Ordering::Less {
                ExactBitVec::all_ones(operand_bits)?
            } else {
                sum
            }
        }
        BinOp::SubSatU => {
            if left.cmp_unsigned_unchecked(right) == Ordering::Less {
                ExactBitVec::zero(operand_bits)?
            } else {
                left.wrapping_sub(right)
            }
        }
        BinOp::AddSatS => {
            let sum = left.wrapping_add(right);
            if left.sign() == right.sign() && sum.sign() != left.sign() {
                if left.sign() {
                    ExactBitVec::signed_min(operand_bits)
                } else {
                    ExactBitVec::signed_max(operand_bits)
                }
            } else {
                sum
            }
        }
        BinOp::SubSatS => {
            let difference = left.wrapping_sub(right);
            if left.sign() != right.sign() && difference.sign() != left.sign() {
                if left.sign() {
                    ExactBitVec::signed_min(operand_bits)
                } else {
                    ExactBitVec::signed_max(operand_bits)
                }
            } else {
                difference
            }
        }
    };
    Ok(ExactEval::Value(value))
}

pub fn evaluate_unop(op: UnOp, input: ExactBitVec) -> Result<ExactEval, BitVecError> {
    let value = match op {
        UnOp::Not => bitwise(input, ExactBitVec::zero(input.bits)?, |value, _| !value),
        UnOp::Neg => input.wrapping_neg(),
        UnOp::Popcnt => ExactBitVec::from_u64(input.bits, u64::from(input.population_count()))?,
        UnOp::Clz => ExactBitVec::from_u64(input.bits, u64::from(input.leading_zeros()))?,
        UnOp::Ctz => ExactBitVec::from_u64(input.bits, u64::from(input.trailing_zeros()))?,
        UnOp::Bswap => {
            if !input.bits.is_multiple_of(8) {
                return Ok(ExactEval::Invalid(InvalidBitVecOperation::NonByteWidth {
                    width: input.bits,
                }));
            }
            input.byte_swap()
        }
        UnOp::BitReverse => input.bit_reverse(),
    };
    Ok(ExactEval::Value(value))
}

pub fn evaluate_compare(
    op: CmpOp,
    left: ExactBitVec,
    right: ExactBitVec,
) -> Result<ExactEval, BitVecError> {
    ensure_same_width(left, right)?;
    let unsigned = left.cmp_unsigned_unchecked(right);
    let signed = left.cmp_signed_unchecked(right);
    let result = match op {
        CmpOp::Eq => unsigned == Ordering::Equal,
        CmpOp::Ne => unsigned != Ordering::Equal,
        CmpOp::ULt => unsigned == Ordering::Less,
        CmpOp::ULe => unsigned != Ordering::Greater,
        CmpOp::UGt => unsigned == Ordering::Greater,
        CmpOp::UGe => unsigned != Ordering::Less,
        CmpOp::SLt => signed == Ordering::Less,
        CmpOp::SLe => signed != Ordering::Greater,
        CmpOp::SGt => signed == Ordering::Greater,
        CmpOp::SGe => signed != Ordering::Less,
    };
    Ok(ExactEval::Value(ExactBitVec::from_u64(
        1,
        u64::from(result),
    )?))
}

pub const fn binop_is_partial(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::UDiv
            | BinOp::SDiv
            | BinOp::URem
            | BinOp::SRem
            | BinOp::Shl
            | BinOp::LShr
            | BinOp::AShr
            | BinOp::Rol
            | BinOp::Ror
    )
}

/// Conservatively decide whether a binary operation can be invalid.
///
/// `left` and `right` are optional exact operand facts. Passing `None` means
/// that operand is not known exactly, rather than that it is absent. This is
/// the shared definedness policy used by abstract and symbolic consumers; an
/// exact evaluator result remains the authoritative answer when both operands
/// are known.
pub fn binop_may_be_invalid(
    op: BinOp,
    left: Option<ExactBitVec>,
    right: Option<ExactBitVec>,
    operand_bits: u16,
) -> Result<bool, BitVecError> {
    // Unknown operands carry only a width. This query needs no exact-value
    // storage, even when the fragment is wider than ExactBitVec.
    if operand_bits == 0 {
        return Err(BitVecError::InvalidWidth { bits: 0 });
    }
    for value in [left, right].into_iter().flatten() {
        if value.bits != operand_bits {
            return Err(BitVecError::WidthMismatch {
                left: operand_bits,
                right: value.bits,
            });
        }
    }

    Ok(match op {
        BinOp::UDiv | BinOp::URem => right.is_none_or(ExactBitVec::is_zero),
        BinOp::SDiv | BinOp::SRem => match right {
            None => true,
            Some(divisor) if divisor.is_zero() => true,
            Some(divisor) if divisor.is_all_ones() => {
                left.is_none_or(|dividend| dividend == ExactBitVec::signed_min(operand_bits))
            }
            Some(_) => false,
        },
        BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror => right
            .and_then(ExactBitVec::as_u16)
            .is_none_or(|count| count >= operand_bits),
        _ => false,
    })
}

/// Conservatively decide whether a unary operation can be invalid at `bits`.
pub fn unop_may_be_invalid(op: UnOp, bits: u16) -> Result<bool, BitVecError> {
    if bits == 0 {
        return Err(BitVecError::InvalidWidth { bits });
    }
    Ok(matches!(op, UnOp::Bswap) && !bits.is_multiple_of(8))
}

pub const fn binop_is_commutative(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Add
            | BinOp::Mul
            | BinOp::And
            | BinOp::Or
            | BinOp::Xor
            | BinOp::Xnor
            | BinOp::AddSatS
            | BinOp::AddSatU
            | BinOp::MulWideU
            | BinOp::MulWideS
            | BinOp::SMin
            | BinOp::SMax
            | BinOp::UMin
            | BinOp::UMax
    )
}

pub const fn reflexive_compare(op: CmpOp, operand_defined: bool) -> Option<bool> {
    if !operand_defined {
        return None;
    }
    match op {
        CmpOp::Eq | CmpOp::ULe | CmpOp::UGe | CmpOp::SLe | CmpOp::SGe => Some(true),
        CmpOp::Ne | CmpOp::ULt | CmpOp::UGt | CmpOp::SLt | CmpOp::SGt => Some(false),
    }
}

/// Equivalent comparison after swapping the operands.
pub const fn swapped_compare(op: CmpOp) -> Option<CmpOp> {
    Some(match op {
        CmpOp::Eq => CmpOp::Eq,
        CmpOp::Ne => CmpOp::Ne,
        CmpOp::ULt => CmpOp::UGt,
        CmpOp::ULe => CmpOp::UGe,
        CmpOp::UGt => CmpOp::ULt,
        CmpOp::UGe => CmpOp::ULe,
        CmpOp::SLt => CmpOp::SGt,
        CmpOp::SLe => CmpOp::SGe,
        CmpOp::SGt => CmpOp::SLt,
        CmpOp::SGe => CmpOp::SLe,
    })
}

fn bitwise(
    left: ExactBitVec,
    right: ExactBitVec,
    operation: impl Fn(u64, u64) -> u64,
) -> ExactBitVec {
    let mut output = [0; LIMBS];
    for (index, limb) in output.iter_mut().enumerate().take(limb_count(left.bits)) {
        *limb = operation(left.limbs[index], right.limbs[index]);
    }
    ExactBitVec::new(left.bits, &output).expect("operation preserves a valid width")
}

fn validate_width(bits: u16) -> Result<(), BitVecError> {
    if (1..=MAX_EXACT_BITS).contains(&bits) {
        Ok(())
    } else {
        Err(BitVecError::InvalidWidth { bits })
    }
}

fn ensure_same_width(left: ExactBitVec, right: ExactBitVec) -> Result<(), BitVecError> {
    if left.bits == right.bits {
        Ok(())
    } else {
        Err(BitVecError::WidthMismatch {
            left: left.bits,
            right: right.bits,
        })
    }
}

fn limb_count(bits: u16) -> usize {
    usize::from(bits).div_ceil(64)
}

fn normalize(limbs: &mut [u64; LIMBS], bits: u16) {
    let count = limb_count(bits);
    if !bits.is_multiple_of(64) {
        limbs[count - 1] &= (1_u64 << (bits % 64)) - 1;
    }
    limbs[count..].fill(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_signed(value: u64, bits: u16) -> i16 {
        ((value << (64 - bits)) as i64 >> (64 - bits)) as i16
    }

    #[test]
    fn exhaustive_small_width_arithmetic_comparison_and_invalidity() {
        for bits in 1..=8_u16 {
            let mask = (1_u64 << bits) - 1;
            for left in 0..=mask {
                let a = ExactBitVec::from_u64(bits, left).unwrap();
                for right in 0..=mask {
                    let b = ExactBitVec::from_u64(bits, right).unwrap();
                    for (op, expected) in [
                        (BinOp::Add, Some(left.wrapping_add(right) & mask)),
                        (BinOp::Sub, Some(left.wrapping_sub(right) & mask)),
                        (BinOp::Mul, Some(left.wrapping_mul(right) & mask)),
                        (BinOp::And, Some(left & right)),
                        (BinOp::Or, Some(left | right)),
                        (BinOp::Xor, Some(left ^ right)),
                    ] {
                        assert_eq!(
                            evaluate_binop(op, a, b).unwrap().value().unwrap().as_u64(),
                            expected
                        );
                    }
                    let wide_mask = (1_u64 << (bits * 2)) - 1;
                    assert_eq!(
                        evaluate_binop(BinOp::MulWideU, a, b)
                            .unwrap()
                            .value()
                            .unwrap()
                            .as_u64(),
                        Some(left * right)
                    );
                    assert_eq!(
                        evaluate_binop(BinOp::MulWideS, a, b)
                            .unwrap()
                            .value()
                            .unwrap()
                            .as_u64(),
                        Some(
                            (scalar_signed(left, bits) * scalar_signed(right, bits)) as u64
                                & wide_mask
                        )
                    );
                    for op in [BinOp::UDiv, BinOp::URem] {
                        let unsigned = evaluate_binop(op, a, b).unwrap();
                        let expected = if matches!(op, BinOp::UDiv) {
                            left.checked_div(right)
                        } else {
                            left.checked_rem(right)
                        };
                        match expected {
                            Some(expected) => {
                                assert_eq!(unsigned.value().unwrap().as_u64(), Some(expected));
                            }
                            None => assert_eq!(
                                unsigned.invalid(),
                                Some(InvalidBitVecOperation::DivideByZero)
                            ),
                        }
                    }
                    for op in [BinOp::SDiv, BinOp::SRem] {
                        let signed = evaluate_binop(op, a, b).unwrap();
                        let left_signed = scalar_signed(left, bits);
                        let right_signed = scalar_signed(right, bits);
                        let narrow_overflow =
                            left_signed == -(1_i16 << (bits - 1)) && right_signed == -1;
                        let expected = if narrow_overflow {
                            None
                        } else if matches!(op, BinOp::SDiv) {
                            left_signed.checked_div(right_signed)
                        } else {
                            left_signed.checked_rem(right_signed)
                        };
                        match expected {
                            Some(expected) => assert_eq!(
                                signed.value().unwrap().as_u64(),
                                Some(expected as u64 & mask)
                            ),
                            None => assert!(signed.invalid().is_some()),
                        }
                    }
                    for op in [BinOp::Shl, BinOp::LShr, BinOp::AShr, BinOp::Rol, BinOp::Ror] {
                        let shifted = evaluate_binop(op, a, b).unwrap();
                        if right >= u64::from(bits) {
                            assert!(matches!(
                                shifted,
                                ExactEval::Invalid(
                                    InvalidBitVecOperation::ShiftCountOutOfRange { .. }
                                )
                            ));
                        } else {
                            let count = right as u32;
                            let expected = match op {
                                BinOp::Shl => (left << count) & mask,
                                BinOp::LShr => left >> count,
                                BinOp::AShr => (scalar_signed(left, bits) >> count) as u64 & mask,
                                BinOp::Rol if count == 0 => left,
                                BinOp::Rol => {
                                    ((left << count) | (left >> (u32::from(bits) - count))) & mask
                                }
                                BinOp::Ror if count == 0 => left,
                                BinOp::Ror => {
                                    ((left >> count) | (left << (u32::from(bits) - count))) & mask
                                }
                                _ => unreachable!(),
                            };
                            assert_eq!(shifted.value().unwrap().as_u64(), Some(expected));
                        }
                    }
                    for (op, expected) in [
                        (BinOp::AddSatU, left.saturating_add(right).min(mask)),
                        (BinOp::SubSatU, left.saturating_sub(right)),
                        (BinOp::AddSatS, signed_saturating(left, right, bits, false)),
                        (BinOp::SubSatS, signed_saturating(left, right, bits, true)),
                    ] {
                        assert_eq!(
                            evaluate_binop(op, a, b).unwrap().value().unwrap().as_u64(),
                            Some(expected)
                        );
                    }
                    for op in [
                        CmpOp::Eq,
                        CmpOp::Ne,
                        CmpOp::ULt,
                        CmpOp::ULe,
                        CmpOp::UGt,
                        CmpOp::UGe,
                        CmpOp::SLt,
                        CmpOp::SLe,
                        CmpOp::SGt,
                        CmpOp::SGe,
                    ] {
                        let expected = match op {
                            CmpOp::Eq => left == right,
                            CmpOp::Ne => left != right,
                            CmpOp::ULt => left < right,
                            CmpOp::ULe => left <= right,
                            CmpOp::UGt => left > right,
                            CmpOp::UGe => left >= right,
                            CmpOp::SLt => scalar_signed(left, bits) < scalar_signed(right, bits),
                            CmpOp::SLe => scalar_signed(left, bits) <= scalar_signed(right, bits),
                            CmpOp::SGt => scalar_signed(left, bits) > scalar_signed(right, bits),
                            CmpOp::SGe => scalar_signed(left, bits) >= scalar_signed(right, bits),
                        };
                        assert_eq!(
                            evaluate_compare(op, a, b)
                                .unwrap()
                                .value()
                                .unwrap()
                                .as_u64(),
                            Some(u64::from(expected))
                        );
                    }
                }

                for op in [
                    UnOp::Not,
                    UnOp::Neg,
                    UnOp::Popcnt,
                    UnOp::Clz,
                    UnOp::Ctz,
                    UnOp::Bswap,
                    UnOp::BitReverse,
                ] {
                    let unary = evaluate_unop(op, a).unwrap();
                    if matches!(op, UnOp::Bswap) && bits % 8 != 0 {
                        assert!(matches!(
                            unary,
                            ExactEval::Invalid(InvalidBitVecOperation::NonByteWidth { .. })
                        ));
                        continue;
                    }
                    let expected = match op {
                        UnOp::Not => !left & mask,
                        UnOp::Neg => 0_u64.wrapping_sub(left) & mask,
                        UnOp::Popcnt => u64::from(left.count_ones()),
                        UnOp::Clz => {
                            u64::from((left << (64 - bits)).leading_zeros().min(u32::from(bits)))
                        }
                        UnOp::Ctz => u64::from(left.trailing_zeros().min(u32::from(bits))),
                        UnOp::Bswap => left,
                        UnOp::BitReverse => left.reverse_bits() >> (64 - bits),
                    };
                    assert_eq!(unary.value().unwrap().as_u64(), Some(expected));
                }
            }
        }
    }

    fn signed_saturating(left: u64, right: u64, bits: u16, subtract: bool) -> u64 {
        let minimum = -(1_i16 << (bits - 1));
        let maximum = (1_i16 << (bits - 1)) - 1;
        let value = if subtract {
            scalar_signed(left, bits) - scalar_signed(right, bits)
        } else {
            scalar_signed(left, bits) + scalar_signed(right, bits)
        }
        .clamp(minimum, maximum);
        value as u64 & ((1_u64 << bits) - 1)
    }

    #[test]
    fn randomized_wide_identities_and_permutations_are_exact() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for bits in [65_u16, 127, 128, 255, 256, 511, 512] {
            for _ in 0..128 {
                let mut limbs = [0_u64; LIMBS];
                for limb in &mut limbs {
                    seed ^= seed << 7;
                    seed ^= seed >> 9;
                    seed ^= seed << 8;
                    *limb = seed;
                }
                let value = ExactBitVec::new(bits, &limbs).unwrap();
                let zero = ExactBitVec::zero(bits).unwrap();
                let one = ExactBitVec::from_u64(bits, 1).unwrap();
                assert_eq!(
                    evaluate_binop(BinOp::Add, value, zero).unwrap().value(),
                    Some(value)
                );
                let incremented = evaluate_binop(BinOp::Add, value, one)
                    .unwrap()
                    .value()
                    .unwrap();
                assert_eq!(
                    evaluate_binop(BinOp::Sub, incremented, one)
                        .unwrap()
                        .value(),
                    Some(value)
                );
                assert_eq!(
                    evaluate_binop(BinOp::Mul, value, value).unwrap().value(),
                    Some(reference_product(value, value, bits, false))
                );
                if bits <= MAX_EXACT_BITS / 2 {
                    assert_eq!(
                        evaluate_binop(BinOp::MulWideU, value, value)
                            .unwrap()
                            .value(),
                        Some(reference_product(value, value, bits * 2, false))
                    );
                    assert_eq!(
                        evaluate_binop(BinOp::MulWideS, value, value)
                            .unwrap()
                            .value(),
                        Some(reference_product(value, value, bits * 2, true))
                    );
                }
                let reversed = evaluate_unop(UnOp::BitReverse, value)
                    .unwrap()
                    .value()
                    .unwrap();
                assert_eq!(
                    evaluate_unop(UnOp::BitReverse, reversed).unwrap().value(),
                    Some(value)
                );
                if bits % 8 == 0 {
                    let swapped = evaluate_unop(UnOp::Bswap, value).unwrap().value().unwrap();
                    assert_eq!(
                        evaluate_unop(UnOp::Bswap, swapped).unwrap().value(),
                        Some(value)
                    );
                }
            }
        }
    }

    fn reference_product(
        left: ExactBitVec,
        right: ExactBitVec,
        result_bits: u16,
        signed: bool,
    ) -> ExactBitVec {
        let mut addend = left.resize(result_bits, signed);
        let multiplier = right.resize(result_bits, signed);
        let mut product = ExactBitVec::zero(result_bits).unwrap();
        for bit in 0..result_bits {
            if multiplier.bit_unchecked(bit) {
                product = product.wrapping_add(addend);
            }
            addend = addend.shift_left_one();
        }
        product
    }

    #[test]
    fn shifts_extracts_and_lanes_report_invalidity_without_panicking() {
        let value = ExactBitVec::new(128, &[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210]).unwrap();
        let count = ExactBitVec::from_u64(128, 128).unwrap();
        assert!(matches!(
            evaluate_binop(BinOp::Shl, value, count).unwrap(),
            ExactEval::Invalid(InvalidBitVecOperation::ShiftCountOutOfRange { .. })
        ));
        assert!(matches!(
            value.extract(120, 16).unwrap(),
            ExactEval::Invalid(InvalidBitVecOperation::ExtractOutOfRange { .. })
        ));
        assert!(matches!(
            value.extract_lane(4, 32).unwrap(),
            ExactEval::Invalid(InvalidBitVecOperation::LaneOutOfRange { .. })
        ));
        assert_eq!(
            value.extract_lane(3, 32).unwrap().value().unwrap().as_u64(),
            Some(0xfedc_ba98)
        );
    }

    #[test]
    fn conservative_definedness_uses_available_exact_operands() {
        let zero = ExactBitVec::zero(8).unwrap();
        let one = ExactBitVec::from_u64(8, 1).unwrap();
        let minus_one = ExactBitVec::all_ones(8).unwrap();
        let signed_min = ExactBitVec::from_u64(8, 0x80).unwrap();
        let safe_shift = ExactBitVec::from_u64(8, 7).unwrap();
        let overshift = ExactBitVec::from_u64(8, 8).unwrap();

        assert!(binop_may_be_invalid(BinOp::UDiv, None, None, 8).unwrap());
        assert!(binop_may_be_invalid(BinOp::UDiv, None, Some(zero), 8).unwrap());
        assert!(!binop_may_be_invalid(BinOp::UDiv, None, Some(one), 8).unwrap());
        assert!(binop_may_be_invalid(BinOp::SDiv, Some(signed_min), Some(minus_one), 8).unwrap());
        assert!(!binop_may_be_invalid(BinOp::SDiv, Some(one), Some(minus_one), 8).unwrap());
        assert!(!binop_may_be_invalid(BinOp::Shl, None, Some(safe_shift), 8).unwrap());
        assert!(binop_may_be_invalid(BinOp::Shl, None, Some(overshift), 8).unwrap());
        assert!(unop_may_be_invalid(UnOp::Bswap, 7).unwrap());
        assert!(!unop_may_be_invalid(UnOp::Bswap, 8).unwrap());
        assert!(!unop_may_be_invalid(UnOp::BitReverse, 7).unwrap());
    }
}
