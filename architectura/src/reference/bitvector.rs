use core::cmp::Ordering;
use core::fmt;

use architectura_core::{BinOp, CmpOp, UnOp};

/// Maximum architectural storage width. Scalable vectors use 2048-bit storage;
/// their arithmetic is composed from bounded scalar lanes in the semantic VM.
pub const MAX_VALUE_BITS: u16 = 8192;

/// A canonical unsigned bit pattern. Limbs are little-endian and the final
/// limb never contains bits outside `bits`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BitVector {
    bits: u16,
    limbs: Box<[u64]>,
}

impl fmt::Debug for BitVector {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}'h", self.bits)?;
        for limb in self.limbs.iter().rev() {
            write!(formatter, "{limb:016x}")?;
        }
        Ok(())
    }
}

/// A neutral operation whose mathematical result is not defined for these
/// operands. Callers must totalize it or model the architectural fault.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PartialOperation {
    ShiftCountOutOfRange {
        width: u16,
        count: BitVector,
    },
    DivisionByZero {
        width: u16,
        signed: bool,
        remainder: bool,
    },
    SignedDivisionOverflow {
        width: u16,
        remainder: bool,
    },
    LaneOutOfBounds {
        index: u32,
        lanes: u16,
    },
    ShuffleSelectorOutOfBounds {
        position: usize,
        selector: u8,
        inputs: usize,
    },
}

/// A deliberately unsupported extension of the bounded reference domain.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnsupportedOperation {
    IntegerBinary,
    IntegerUnary,
    IntegerComparison,
    ResultWiderThanDomain { bits: u32 },
    NonByteAlignedByteSwap { bits: u16 },
    FloatingPoint,
    Opaque,
    Memory,
    Control,
}

/// Typed failure from pure concrete evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvaluationError {
    InvalidWidth {
        bits: u32,
    },
    NonCanonicalLimbs {
        bits: u16,
    },
    WidthMismatch {
        left: u16,
        right: u16,
    },
    InvalidConversion {
        from: u16,
        to: u16,
        kind: &'static str,
    },
    InvalidPredicateWidth {
        bits: u16,
    },
    InvalidVectorShape {
        total_bits: u16,
        elem_bits: u16,
        lanes: u16,
    },
    InvalidShuffleWidth {
        value_bits: u16,
        mask_len: usize,
    },
    InvalidLookupTableLength {
        len: usize,
    },
    EmptyVectorReduction,
    Partial(PartialOperation),
    Unsupported(UnsupportedOperation),
}

impl fmt::Display for EvaluationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWidth { bits } => write!(
                formatter,
                "bit-vector width {bits} is outside 1..={MAX_VALUE_BITS}"
            ),
            Self::NonCanonicalLimbs { bits } => {
                write!(formatter, "limbs contain data outside {bits} bits")
            }
            Self::WidthMismatch { left, right } => {
                write!(
                    formatter,
                    "bit-vector width mismatch: {left} versus {right}"
                )
            }
            Self::InvalidConversion { from, to, kind } => {
                write!(
                    formatter,
                    "invalid {kind} conversion from {from} to {to} bits"
                )
            }
            Self::InvalidPredicateWidth { bits } => {
                write!(formatter, "predicate must be one bit, not {bits}")
            }
            Self::InvalidVectorShape {
                total_bits,
                elem_bits,
                lanes,
            } => write!(
                formatter,
                "{total_bits}-bit value is not a vector of {lanes} x {elem_bits}-bit lanes"
            ),
            Self::InvalidShuffleWidth {
                value_bits,
                mask_len,
            } => write!(
                formatter,
                "{value_bits}-bit byte shuffle cannot use a {mask_len}-entry mask"
            ),
            Self::InvalidLookupTableLength { len } => {
                write!(
                    formatter,
                    "lookup table length {len} is not a non-zero power of two"
                )
            }
            Self::EmptyVectorReduction => formatter.write_str("cannot reduce an empty vector"),
            Self::Partial(operation) => write!(formatter, "partial operation: {operation:?}"),
            Self::Unsupported(operation) => {
                write!(formatter, "unsupported reference operation: {operation:?}")
            }
        }
    }
}

impl std::error::Error for EvaluationError {}

impl BitVector {
    /// Construct a canonical value. Omitted high limbs are zero; any supplied
    /// non-zero bit outside the width is rejected rather than silently lost.
    pub fn from_limbs(bits: u16, limbs: &[u64]) -> Result<Self, EvaluationError> {
        validate_width(bits)?;
        let count = limb_count(bits);
        if limbs
            .get(count..)
            .is_some_and(|extra| extra.iter().any(|&limb| limb != 0))
        {
            return Err(EvaluationError::NonCanonicalLimbs { bits });
        }
        if !bits.is_multiple_of(64)
            && limbs.get(count - 1).copied().unwrap_or(0) & !low_mask(bits % 64) != 0
        {
            return Err(EvaluationError::NonCanonicalLimbs { bits });
        }
        let mut canonical = vec![0; count];
        let copied = count.min(limbs.len());
        canonical[..copied].copy_from_slice(&limbs[..copied]);
        Ok(Self {
            bits,
            limbs: canonical.into_boxed_slice(),
        })
    }

    /// Construct an immediate with target-width truncation.
    pub fn from_u64(value: u64, bits: u16) -> Result<Self, EvaluationError> {
        let mut result = Self::zero(bits)?;
        result.limbs[0] = value;
        result.mask_high();
        Ok(result)
    }

    /// Construct an immediate with target-width truncation.
    pub fn from_u128(value: u128, bits: u16) -> Result<Self, EvaluationError> {
        let mut result = Self::zero(bits)?;
        result.limbs[0] = value as u64;
        if result.limbs.len() > 1 {
            result.limbs[1] = (value >> 64) as u64;
        }
        result.mask_high();
        Ok(result)
    }

    /// Construct a signed host immediate, sign-extended to the target width.
    pub fn from_i64(value: i64, bits: u16) -> Result<Self, EvaluationError> {
        let fill = if value < 0 { u64::MAX } else { 0 };
        let mut result = Self::filled(bits, fill)?;
        result.limbs[0] = value as u64;
        result.mask_high();
        Ok(result)
    }

    pub fn zero(bits: u16) -> Result<Self, EvaluationError> {
        Self::filled(bits, 0)
    }

    pub fn ones(bits: u16) -> Result<Self, EvaluationError> {
        Self::filled(bits, u64::MAX)
    }

    fn filled(bits: u16, fill: u64) -> Result<Self, EvaluationError> {
        validate_width(bits)?;
        let mut result = Self {
            bits,
            limbs: vec![fill; limb_count(bits)].into_boxed_slice(),
        };
        result.mask_high();
        Ok(result)
    }

    fn from_truncated_limbs(bits: u16, mut limbs: Vec<u64>) -> Self {
        debug_assert!((1..=MAX_VALUE_BITS).contains(&bits));
        limbs.resize(limb_count(bits), 0);
        limbs.truncate(limb_count(bits));
        let mut result = Self {
            bits,
            limbs: limbs.into_boxed_slice(),
        };
        result.mask_high();
        result
    }

    pub const fn bits(&self) -> u16 {
        self.bits
    }

    pub fn limbs(&self) -> &[u64] {
        &self.limbs
    }

    pub fn low_u64(&self) -> u64 {
        self.limbs[0]
    }

    pub fn is_zero(&self) -> bool {
        self.limbs.iter().all(|&limb| limb == 0)
    }

    pub fn is_negative(&self) -> bool {
        self.bit(u32::from(self.bits - 1))
    }

    pub fn bit(&self, index: u32) -> bool {
        if index >= u32::from(self.bits) {
            return false;
        }
        let limb = index as usize / 64;
        let offset = index % 64;
        self.limbs[limb] & (1u64 << offset) != 0
    }

    pub fn zero_extend(&self, to_bits: u16) -> Result<Self, EvaluationError> {
        validate_width(to_bits)?;
        if to_bits < self.bits {
            return Err(EvaluationError::InvalidConversion {
                from: self.bits,
                to: to_bits,
                kind: "zero-extension",
            });
        }
        let mut limbs = self.limbs.to_vec();
        limbs.resize(limb_count(to_bits), 0);
        Ok(Self::from_truncated_limbs(to_bits, limbs))
    }

    pub fn sign_extend(&self, to_bits: u16) -> Result<Self, EvaluationError> {
        validate_width(to_bits)?;
        if to_bits < self.bits {
            return Err(EvaluationError::InvalidConversion {
                from: self.bits,
                to: to_bits,
                kind: "sign-extension",
            });
        }
        if to_bits == self.bits {
            return Ok(self.clone());
        }
        let negative = self.is_negative();
        let mut result = if negative {
            Self::ones(to_bits)?
        } else {
            Self::zero(to_bits)?
        };
        for index in 0..u32::from(self.bits) {
            result.set_bit(index, self.bit(index));
        }
        Ok(result)
    }

    pub fn truncate(&self, to_bits: u16) -> Result<Self, EvaluationError> {
        validate_width(to_bits)?;
        if to_bits > self.bits {
            return Err(EvaluationError::InvalidConversion {
                from: self.bits,
                to: to_bits,
                kind: "truncation",
            });
        }
        Ok(Self::from_truncated_limbs(to_bits, self.limbs.to_vec()))
    }

    pub(crate) fn extract_range(&self, offset: u32, bits: u16) -> Result<Self, EvaluationError> {
        validate_width(bits)?;
        if offset.saturating_add(u32::from(bits)) > u32::from(self.bits) {
            return Err(EvaluationError::InvalidVectorShape {
                total_bits: self.bits,
                elem_bits: bits,
                lanes: self.bits / bits,
            });
        }
        let mut result = Self::zero(bits)?;
        for index in 0..u32::from(bits) {
            result.set_bit(index, self.bit(offset + index));
        }
        Ok(result)
    }

    pub(crate) fn insert_range(&self, offset: u32, value: &Self) -> Result<Self, EvaluationError> {
        if offset.saturating_add(u32::from(value.bits)) > u32::from(self.bits) {
            return Err(EvaluationError::InvalidVectorShape {
                total_bits: self.bits,
                elem_bits: value.bits,
                lanes: self.bits / value.bits,
            });
        }
        let mut result = self.clone();
        for index in 0..u32::from(value.bits) {
            result.set_bit(offset + index, value.bit(index));
        }
        Ok(result)
    }

    pub(crate) fn unsigned_cmp(&self, other: &Self) -> Result<Ordering, EvaluationError> {
        expect_same_width(self, other)?;
        for (left, right) in self.limbs.iter().zip(other.limbs.iter()).rev() {
            match left.cmp(right) {
                Ordering::Equal => {}
                ordering => return Ok(ordering),
            }
        }
        Ok(Ordering::Equal)
    }

    fn signed_cmp(&self, other: &Self) -> Result<Ordering, EvaluationError> {
        expect_same_width(self, other)?;
        match (self.is_negative(), other.is_negative()) {
            (true, false) => Ok(Ordering::Less),
            (false, true) => Ok(Ordering::Greater),
            _ => self.unsigned_cmp(other),
        }
    }

    fn set_bit(&mut self, index: u32, set: bool) {
        debug_assert!(index < u32::from(self.bits));
        let limb = index as usize / 64;
        let mask = 1u64 << (index % 64);
        if set {
            self.limbs[limb] |= mask;
        } else {
            self.limbs[limb] &= !mask;
        }
    }

    fn mask_high(&mut self) {
        if !self.bits.is_multiple_of(64) {
            let last = self.limbs.len() - 1;
            self.limbs[last] &= low_mask(self.bits % 64);
        }
    }

    fn wrapping_add(&self, other: &Self) -> Result<Self, EvaluationError> {
        expect_same_width(self, other)?;
        let mut result = vec![0; self.limbs.len()];
        let mut carry = 0u128;
        for (index, (&left, &right)) in self.limbs.iter().zip(other.limbs.iter()).enumerate() {
            let sum = u128::from(left) + u128::from(right) + carry;
            result[index] = sum as u64;
            carry = sum >> 64;
        }
        Ok(Self::from_truncated_limbs(self.bits, result))
    }

    fn wrapping_sub(&self, other: &Self) -> Result<Self, EvaluationError> {
        expect_same_width(self, other)?;
        let mut result = vec![0; self.limbs.len()];
        let mut borrow = false;
        for (index, (&left, &right)) in self.limbs.iter().zip(other.limbs.iter()).enumerate() {
            let (with_right, first) = left.overflowing_sub(right);
            let (value, second) = with_right.overflowing_sub(u64::from(borrow));
            result[index] = value;
            borrow = first || second;
        }
        Ok(Self::from_truncated_limbs(self.bits, result))
    }

    fn wrapping_neg(&self) -> Result<Self, EvaluationError> {
        let inverted =
            Self::from_truncated_limbs(self.bits, self.limbs.iter().map(|limb| !limb).collect());
        inverted.wrapping_add(&Self::from_u64(1, self.bits)?)
    }

    fn wrapping_mul(&self, other: &Self) -> Result<Self, EvaluationError> {
        expect_same_width(self, other)?;
        let count = self.limbs.len();
        let mut result = vec![0u64; count];
        for left_index in 0..count {
            let mut carry = 0u128;
            for right_index in 0..(count - left_index) {
                let output = left_index + right_index;
                let product = u128::from(self.limbs[left_index])
                    * u128::from(other.limbs[right_index])
                    + u128::from(result[output])
                    + carry;
                result[output] = product as u64;
                carry = product >> 64;
            }
        }
        Ok(Self::from_truncated_limbs(self.bits, result))
    }

    fn logical_shift_left(&self, count: u16) -> Self {
        let mut result = Self::from_truncated_limbs(self.bits, vec![0; self.limbs.len()]);
        for destination in u32::from(count)..u32::from(self.bits) {
            result.set_bit(destination, self.bit(destination - u32::from(count)));
        }
        result
    }

    fn logical_shift_right(&self, count: u16) -> Self {
        let mut result = Self::from_truncated_limbs(self.bits, vec![0; self.limbs.len()]);
        let kept = u32::from(self.bits - count);
        for destination in 0..kept {
            result.set_bit(destination, self.bit(destination + u32::from(count)));
        }
        result
    }

    fn arithmetic_shift_right(&self, count: u16) -> Self {
        let negative = self.is_negative();
        let mut result = self.logical_shift_right(count);
        if negative {
            for index in u32::from(self.bits - count)..u32::from(self.bits) {
                result.set_bit(index, true);
            }
        }
        result
    }

    fn rotate_left(&self, count: u16) -> Self {
        if count == 0 {
            return self.clone();
        }
        let mut result = Self::from_truncated_limbs(self.bits, vec![0; self.limbs.len()]);
        let width = u32::from(self.bits);
        for source in 0..width {
            result.set_bit((source + u32::from(count)) % width, self.bit(source));
        }
        result
    }

    fn rotate_right(&self, count: u16) -> Self {
        if count == 0 {
            return self.clone();
        }
        self.rotate_left(self.bits - count)
    }

    fn unsigned_div_rem(&self, divisor: &Self) -> Result<(Self, Self), EvaluationError> {
        expect_same_width(self, divisor)?;
        debug_assert!(!divisor.is_zero());
        let mut quotient = Self::zero(self.bits)?;
        let mut remainder = Self::zero(self.bits)?;
        for source_bit in (0..u32::from(self.bits)).rev() {
            let carried_out = remainder.bit(u32::from(self.bits - 1));
            remainder = remainder.logical_shift_left(1);
            remainder.set_bit(0, self.bit(source_bit));
            if carried_out || remainder.unsigned_cmp(divisor)?.is_ge() {
                remainder = remainder.wrapping_sub(divisor)?;
                quotient.set_bit(source_bit, true);
            }
        }
        Ok((quotient, remainder))
    }

    fn unsigned_abs(&self) -> Result<Self, EvaluationError> {
        if self.is_negative() {
            self.wrapping_neg()
        } else {
            Ok(self.clone())
        }
    }

    fn is_signed_minimum(&self) -> bool {
        self.is_negative() && (0..u32::from(self.bits - 1)).all(|index| !self.bit(index))
    }

    fn is_all_ones(&self) -> bool {
        self == &Self::ones(self.bits).expect("existing width is valid")
    }
}

/// Evaluate one neutral integer binary operation independently of every target
/// IR and of the optimizer/symbolic folders.
pub fn evaluate_binop(
    op: BinOp,
    left: &BitVector,
    right: &BitVector,
) -> Result<BitVector, EvaluationError> {
    expect_same_width(left, right)?;
    match op {
        BinOp::Add => left.wrapping_add(right),
        BinOp::Sub => left.wrapping_sub(right),
        BinOp::Mul => left.wrapping_mul(right),
        BinOp::UDiv | BinOp::URem => {
            let remainder = matches!(op, BinOp::URem);
            if right.is_zero() {
                return Err(EvaluationError::Partial(PartialOperation::DivisionByZero {
                    width: left.bits,
                    signed: false,
                    remainder,
                }));
            }
            let (quotient, rem) = left.unsigned_div_rem(right)?;
            Ok(if remainder { rem } else { quotient })
        }
        BinOp::SDiv | BinOp::SRem => {
            let remainder = matches!(op, BinOp::SRem);
            if right.is_zero() {
                return Err(EvaluationError::Partial(PartialOperation::DivisionByZero {
                    width: left.bits,
                    signed: true,
                    remainder,
                }));
            }
            if left.is_signed_minimum() && right.is_all_ones() {
                return Err(EvaluationError::Partial(
                    PartialOperation::SignedDivisionOverflow {
                        width: left.bits,
                        remainder,
                    },
                ));
            }
            let quotient_negative = left.is_negative() != right.is_negative();
            let remainder_negative = left.is_negative();
            let (mut quotient, mut rem) = left
                .unsigned_abs()?
                .unsigned_div_rem(&right.unsigned_abs()?)?;
            if quotient_negative {
                quotient = quotient.wrapping_neg()?;
            }
            if remainder_negative && !rem.is_zero() {
                rem = rem.wrapping_neg()?;
            }
            Ok(if remainder { rem } else { quotient })
        }
        BinOp::And => bitwise(left, right, |a, b| a & b),
        BinOp::Or => bitwise(left, right, |a, b| a | b),
        BinOp::Xor => bitwise(left, right, |a, b| a ^ b),
        BinOp::AndNot => bitwise(left, right, |a, b| a & !b),
        BinOp::OrNot => bitwise(left, right, |a, b| a | !b),
        BinOp::Xnor => bitwise(left, right, |a, b| !(a ^ b)),
        BinOp::SMin | BinOp::SMax | BinOp::UMin | BinOp::UMax => {
            let ordering = if matches!(op, BinOp::SMin | BinOp::SMax) {
                left.signed_cmp(right)?
            } else {
                left.unsigned_cmp(right)?
            };
            let take_left = match op {
                BinOp::SMin | BinOp::UMin => ordering.is_le(),
                _ => ordering.is_ge(),
            };
            Ok(if take_left {
                left.clone()
            } else {
                right.clone()
            })
        }
        BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror => {
            let count = checked_shift_count(right, left.bits)?;
            Ok(match op {
                BinOp::Shl => left.logical_shift_left(count),
                BinOp::LShr => left.logical_shift_right(count),
                BinOp::AShr => left.arithmetic_shift_right(count),
                BinOp::Rol => left.rotate_left(count),
                BinOp::Ror => left.rotate_right(count),
                _ => unreachable!(),
            })
        }
        BinOp::AddSatU => {
            let maximum = BitVector::ones(left.bits)?;
            let room = maximum.wrapping_sub(left)?;
            if right.unsigned_cmp(&room)?.is_gt() {
                Ok(maximum)
            } else {
                left.wrapping_add(right)
            }
        }
        BinOp::SubSatU => {
            if left.unsigned_cmp(right)?.is_lt() {
                BitVector::zero(left.bits)
            } else {
                left.wrapping_sub(right)
            }
        }
        BinOp::AddSatS => signed_saturating_add(left, right),
        BinOp::SubSatS => signed_saturating_sub(left, right),
        BinOp::MulWideU | BinOp::MulWideS => {
            let result_bits = u32::from(left.bits) * 2;
            // Wider architectural storage does not widen the neutral integer
            // arithmetic domain. Products still obey the VM's scalar bound.
            if result_bits > architectura_core::vm_verify::MAX_VALUE_BITS as u32 {
                return Err(EvaluationError::Unsupported(
                    UnsupportedOperation::ResultWiderThanDomain { bits: result_bits },
                ));
            }
            let result_bits = result_bits as u16;
            let (wide_left, wide_right) = if matches!(op, BinOp::MulWideS) {
                (
                    left.sign_extend(result_bits)?,
                    right.sign_extend(result_bits)?,
                )
            } else {
                (
                    left.zero_extend(result_bits)?,
                    right.zero_extend(result_bits)?,
                )
            };
            wide_left.wrapping_mul(&wide_right)
        }
        _ => Err(EvaluationError::Unsupported(
            UnsupportedOperation::IntegerBinary,
        )),
    }
}

pub fn evaluate_unop(op: UnOp, value: &BitVector) -> Result<BitVector, EvaluationError> {
    match op {
        UnOp::Not => Ok(BitVector::from_truncated_limbs(
            value.bits,
            value.limbs.iter().map(|limb| !limb).collect(),
        )),
        UnOp::Neg => value.wrapping_neg(),
        UnOp::Popcnt => BitVector::from_u64(
            value
                .limbs
                .iter()
                .map(|limb| u64::from(limb.count_ones()))
                .sum(),
            value.bits,
        ),
        UnOp::Clz => {
            let count = (0..u32::from(value.bits))
                .rev()
                .take_while(|&index| !value.bit(index))
                .count() as u64;
            BitVector::from_u64(count, value.bits)
        }
        UnOp::Ctz => {
            let count = (0..u32::from(value.bits))
                .take_while(|&index| !value.bit(index))
                .count() as u64;
            BitVector::from_u64(count, value.bits)
        }
        UnOp::Bswap => {
            if !value.bits.is_multiple_of(8) {
                return Err(EvaluationError::Unsupported(
                    UnsupportedOperation::NonByteAlignedByteSwap { bits: value.bits },
                ));
            }
            let bytes = value.bits / 8;
            let mut result = BitVector::zero(value.bits)?;
            for source_byte in 0..u32::from(bytes) {
                for bit in 0..8u32 {
                    result.set_bit(
                        (u32::from(bytes) - 1 - source_byte) * 8 + bit,
                        value.bit(source_byte * 8 + bit),
                    );
                }
            }
            Ok(result)
        }
        UnOp::BitReverse => {
            let mut result = BitVector::zero(value.bits)?;
            for source in 0..u32::from(value.bits) {
                result.set_bit(u32::from(value.bits) - 1 - source, value.bit(source));
            }
            Ok(result)
        }
        _ => Err(EvaluationError::Unsupported(
            UnsupportedOperation::IntegerUnary,
        )),
    }
}

pub fn evaluate_compare(
    op: CmpOp,
    left: &BitVector,
    right: &BitVector,
) -> Result<BitVector, EvaluationError> {
    expect_same_width(left, right)?;
    let result = match op {
        CmpOp::Eq => left == right,
        CmpOp::Ne => left != right,
        CmpOp::ULt => left.unsigned_cmp(right)?.is_lt(),
        CmpOp::ULe => left.unsigned_cmp(right)?.is_le(),
        CmpOp::UGt => left.unsigned_cmp(right)?.is_gt(),
        CmpOp::UGe => left.unsigned_cmp(right)?.is_ge(),
        CmpOp::SLt => left.signed_cmp(right)?.is_lt(),
        CmpOp::SLe => left.signed_cmp(right)?.is_le(),
        CmpOp::SGt => left.signed_cmp(right)?.is_gt(),
        CmpOp::SGe => left.signed_cmp(right)?.is_ge(),
        _ => {
            return Err(EvaluationError::Unsupported(
                UnsupportedOperation::IntegerComparison,
            ))
        }
    };
    BitVector::from_u64(u64::from(result), 1)
}

pub fn evaluate_select(
    condition: &BitVector,
    if_true: &BitVector,
    if_false: &BitVector,
) -> Result<BitVector, EvaluationError> {
    if condition.bits != 1 {
        return Err(EvaluationError::InvalidPredicateWidth {
            bits: condition.bits,
        });
    }
    expect_same_width(if_true, if_false)?;
    Ok(if condition.bit(0) {
        if_true.clone()
    } else {
        if_false.clone()
    })
}

fn signed_saturating_add(
    left: &BitVector,
    right: &BitVector,
) -> Result<BitVector, EvaluationError> {
    let result = left.wrapping_add(right)?;
    if left.is_negative() == right.is_negative() && result.is_negative() != left.is_negative() {
        if left.is_negative() {
            signed_minimum(left.bits)
        } else {
            signed_maximum(left.bits)
        }
    } else {
        Ok(result)
    }
}

fn signed_saturating_sub(
    left: &BitVector,
    right: &BitVector,
) -> Result<BitVector, EvaluationError> {
    let result = left.wrapping_sub(right)?;
    if left.is_negative() != right.is_negative() && result.is_negative() != left.is_negative() {
        if left.is_negative() {
            signed_minimum(left.bits)
        } else {
            signed_maximum(left.bits)
        }
    } else {
        Ok(result)
    }
}

fn signed_minimum(bits: u16) -> Result<BitVector, EvaluationError> {
    let mut value = BitVector::zero(bits)?;
    value.set_bit(u32::from(bits - 1), true);
    Ok(value)
}

fn signed_maximum(bits: u16) -> Result<BitVector, EvaluationError> {
    let mut value = BitVector::ones(bits)?;
    value.set_bit(u32::from(bits - 1), false);
    Ok(value)
}

fn checked_shift_count(count: &BitVector, width: u16) -> Result<u16, EvaluationError> {
    let in_range =
        count.limbs.iter().skip(1).all(|&limb| limb == 0) && count.low_u64() < u64::from(width);
    if in_range {
        Ok(count.low_u64() as u16)
    } else {
        Err(EvaluationError::Partial(
            PartialOperation::ShiftCountOutOfRange {
                width,
                count: count.clone(),
            },
        ))
    }
}

fn bitwise(
    left: &BitVector,
    right: &BitVector,
    operation: impl Fn(u64, u64) -> u64,
) -> Result<BitVector, EvaluationError> {
    expect_same_width(left, right)?;
    Ok(BitVector::from_truncated_limbs(
        left.bits,
        left.limbs
            .iter()
            .zip(right.limbs.iter())
            .map(|(&a, &b)| operation(a, b))
            .collect(),
    ))
}

fn expect_same_width(left: &BitVector, right: &BitVector) -> Result<(), EvaluationError> {
    if left.bits == right.bits {
        Ok(())
    } else {
        Err(EvaluationError::WidthMismatch {
            left: left.bits,
            right: right.bits,
        })
    }
}

fn validate_width(bits: u16) -> Result<(), EvaluationError> {
    if (1..=MAX_VALUE_BITS).contains(&bits) {
        Ok(())
    } else {
        Err(EvaluationError::InvalidWidth {
            bits: u32::from(bits),
        })
    }
}

const fn limb_count(bits: u16) -> usize {
    bits.div_ceil(64) as usize
}

const fn low_mask(bits: u16) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(value: u64, bits: u16) -> BitVector {
        BitVector::from_u64(value, bits).unwrap()
    }

    fn signed(value: i64, bits: u16) -> BitVector {
        BitVector::from_i64(value, bits).unwrap()
    }

    #[test]
    fn canonical_boundaries_include_eighty_one_twenty_eight_and_five_twelve() {
        for bits in [1, 63, 64, 65, 80, 128, 255, 256, 511, 512] {
            let ones = BitVector::ones(bits).unwrap();
            assert_eq!(ones.bits(), bits);
            assert_eq!(ones.limbs().len(), usize::from(bits).div_ceil(64));
            if bits % 64 != 0 {
                assert_eq!(ones.limbs().last().copied().unwrap(), low_mask(bits % 64));
            }
        }
        assert!(matches!(
            BitVector::zero(0),
            Err(EvaluationError::InvalidWidth { bits: 0 })
        ));
        assert!(matches!(
            BitVector::from_limbs(80, &[0, 1 << 16]),
            Err(EvaluationError::NonCanonicalLimbs { bits: 80 })
        ));
    }

    #[test]
    fn signed_immediates_really_sign_extend_above_sixty_four_bits() {
        assert_eq!(
            BitVector::from_i64(-1, 128).unwrap().limbs(),
            &[u64::MAX, u64::MAX]
        );
        assert_eq!(
            BitVector::from_i64(-2, 80).unwrap().limbs(),
            &[u64::MAX - 1, 0xffff]
        );
    }

    #[test]
    fn exhaustive_small_width_arithmetic_matches_host_masking() {
        for bits in 1..=8u16 {
            let mask = (1u16 << bits) - 1;
            for left in 0..=mask {
                for right in 0..=mask {
                    let a = value(u64::from(left), bits);
                    let b = value(u64::from(right), bits);
                    assert_eq!(
                        evaluate_binop(BinOp::Add, &a, &b).unwrap().low_u64(),
                        u64::from(left.wrapping_add(right) & mask)
                    );
                    assert_eq!(
                        evaluate_binop(BinOp::Sub, &a, &b).unwrap().low_u64(),
                        u64::from(left.wrapping_sub(right) & mask)
                    );
                    assert_eq!(
                        evaluate_binop(BinOp::Mul, &a, &b).unwrap().low_u64(),
                        u64::from(left.wrapping_mul(right) & mask)
                    );
                    if let Some(quotient) = left.checked_div(right) {
                        assert_eq!(
                            evaluate_binop(BinOp::UDiv, &a, &b).unwrap().low_u64(),
                            u64::from(quotient)
                        );
                        assert_eq!(
                            evaluate_binop(BinOp::URem, &a, &b).unwrap().low_u64(),
                            u64::from(left.checked_rem(right).unwrap())
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exhaustive_small_width_bitwise_shift_rotate_and_widening_ops_match_host_bits() {
        for bits in 1..=8u16 {
            let modulus = 1u16 << bits;
            let mask = modulus - 1;
            let wide_mask = (1u32 << (bits * 2)) - 1;
            for left in 0..modulus {
                let a = value(u64::from(left), bits);
                for right in 0..modulus {
                    let b = value(u64::from(right), bits);
                    for (operation, expected) in [
                        (BinOp::And, left & right),
                        (BinOp::Or, left | right),
                        (BinOp::Xor, left ^ right),
                        (BinOp::AndNot, left & !right & mask),
                        (BinOp::OrNot, (left | !right) & mask),
                        (BinOp::Xnor, !(left ^ right) & mask),
                    ] {
                        assert_eq!(
                            evaluate_binop(operation, &a, &b).unwrap().low_u64(),
                            u64::from(expected)
                        );
                    }

                    assert_eq!(
                        evaluate_binop(BinOp::MulWideU, &a, &b).unwrap().low_u64(),
                        u64::from(left) * u64::from(right)
                    );
                    let signed_product =
                        host_signed(i32::from(left), bits) * host_signed(i32::from(right), bits);
                    assert_eq!(
                        evaluate_binop(BinOp::MulWideS, &a, &b).unwrap().low_u64(),
                        (signed_product as u32 & wide_mask) as u64
                    );
                }

                for count in 0..bits {
                    let count_value = value(u64::from(count), bits);
                    assert_eq!(
                        evaluate_binop(BinOp::Shl, &a, &count_value)
                            .unwrap()
                            .low_u64(),
                        u64::from((left << count) & mask)
                    );
                    assert_eq!(
                        evaluate_binop(BinOp::LShr, &a, &count_value)
                            .unwrap()
                            .low_u64(),
                        u64::from(left >> count)
                    );
                    assert_eq!(
                        evaluate_binop(BinOp::AShr, &a, &count_value)
                            .unwrap()
                            .low_u64(),
                        ((host_signed(i32::from(left), bits) >> count) as u32 & u32::from(mask))
                            as u64
                    );
                    let rotated_left = if count == 0 {
                        left
                    } else {
                        ((left << count) | (left >> (bits - count))) & mask
                    };
                    let rotated_right = if count == 0 {
                        left
                    } else {
                        ((left >> count) | (left << (bits - count))) & mask
                    };
                    assert_eq!(
                        evaluate_binop(BinOp::Rol, &a, &count_value)
                            .unwrap()
                            .low_u64(),
                        u64::from(rotated_left)
                    );
                    assert_eq!(
                        evaluate_binop(BinOp::Ror, &a, &count_value)
                            .unwrap()
                            .low_u64(),
                        u64::from(rotated_right)
                    );
                }
            }
        }
    }

    #[test]
    fn exhaustive_small_width_signed_and_saturating_arithmetic_matches_integers() {
        for bits in 1..=8u16 {
            let modulus = 1i32 << bits;
            let mask = modulus - 1;
            let signed_min = -(1i32 << (bits - 1));
            let signed_max = (1i32 << (bits - 1)) - 1;
            for left in 0..modulus {
                for right in 0..modulus {
                    let a = value(left as u64, bits);
                    let b = value(right as u64, bits);
                    let signed_left = host_signed(left, bits);
                    let signed_right = host_signed(right, bits);

                    assert_eq!(
                        evaluate_binop(BinOp::AddSatU, &a, &b).unwrap().low_u64(),
                        (left + right).min(mask) as u64
                    );
                    assert_eq!(
                        evaluate_binop(BinOp::SubSatU, &a, &b).unwrap().low_u64(),
                        (left - right).max(0) as u64
                    );

                    let add_s = (signed_left + signed_right).clamp(signed_min, signed_max);
                    let sub_s = (signed_left - signed_right).clamp(signed_min, signed_max);
                    assert_eq!(
                        evaluate_binop(BinOp::AddSatS, &a, &b).unwrap().low_u64(),
                        (add_s & mask) as u64
                    );
                    assert_eq!(
                        evaluate_binop(BinOp::SubSatS, &a, &b).unwrap().low_u64(),
                        (sub_s & mask) as u64
                    );

                    if signed_right != 0 && !(signed_left == signed_min && signed_right == -1) {
                        assert_eq!(
                            evaluate_binop(BinOp::SDiv, &a, &b).unwrap().low_u64(),
                            ((signed_left / signed_right) & mask) as u64
                        );
                        assert_eq!(
                            evaluate_binop(BinOp::SRem, &a, &b).unwrap().low_u64(),
                            ((signed_left % signed_right) & mask) as u64
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exhaustive_small_width_unary_and_comparison_operations_match_host_bits() {
        for bits in 1..=8u16 {
            let modulus = 1u16 << bits;
            let mask = modulus - 1;
            for raw in 0..modulus {
                let input = value(u64::from(raw), bits);
                assert_eq!(
                    evaluate_unop(UnOp::Not, &input).unwrap().low_u64(),
                    u64::from(!raw & mask)
                );
                assert_eq!(
                    evaluate_unop(UnOp::Neg, &input).unwrap().low_u64(),
                    u64::from(raw.wrapping_neg() & mask)
                );
                assert_eq!(
                    evaluate_unop(UnOp::Popcnt, &input).unwrap().low_u64(),
                    u64::from(raw.count_ones())
                );
                let leading = (0..bits)
                    .rev()
                    .take_while(|&index| raw & (1 << index) == 0)
                    .count() as u64;
                let trailing = (0..bits)
                    .take_while(|&index| raw & (1 << index) == 0)
                    .count() as u64;
                assert_eq!(evaluate_unop(UnOp::Clz, &input).unwrap().low_u64(), leading);
                assert_eq!(
                    evaluate_unop(UnOp::Ctz, &input).unwrap().low_u64(),
                    trailing
                );

                let mut reversed = 0u16;
                for source in 0..bits {
                    if raw & (1 << source) != 0 {
                        reversed |= 1 << (bits - 1 - source);
                    }
                }
                assert_eq!(
                    evaluate_unop(UnOp::BitReverse, &input).unwrap().low_u64(),
                    u64::from(reversed)
                );

                for other in 0..modulus {
                    let right = value(u64::from(other), bits);
                    let signed_raw = host_signed(i32::from(raw), bits);
                    let signed_other = host_signed(i32::from(other), bits);
                    for (predicate, expected) in [
                        (CmpOp::Eq, raw == other),
                        (CmpOp::Ne, raw != other),
                        (CmpOp::ULt, raw < other),
                        (CmpOp::ULe, raw <= other),
                        (CmpOp::UGt, raw > other),
                        (CmpOp::UGe, raw >= other),
                        (CmpOp::SLt, signed_raw < signed_other),
                        (CmpOp::SLe, signed_raw <= signed_other),
                        (CmpOp::SGt, signed_raw > signed_other),
                        (CmpOp::SGe, signed_raw >= signed_other),
                    ] {
                        assert_eq!(
                            evaluate_compare(predicate, &input, &right)
                                .unwrap()
                                .low_u64(),
                            u64::from(expected)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn conversions_preserve_exact_low_bits_and_signed_high_bits() {
        for bits in 1..=64u16 {
            let value = BitVector::from_u64(0xd6a5_5aa5_f00d_beef, bits).unwrap();
            let widened = value.zero_extend(128).unwrap();
            assert_eq!(widened.truncate(bits).unwrap(), value);
            assert!(widened.limbs().iter().skip(1).all(|&limb| limb == 0));

            let signed = value.sign_extend(128).unwrap();
            assert_eq!(signed.truncate(bits).unwrap(), value);
            let expected_high = if value.is_negative() { u64::MAX } else { 0 };
            assert_eq!(signed.limbs()[1], expected_high);
        }

        let eighty = BitVector::from_limbs(80, &[0, 0x8000]).unwrap();
        let extended = eighty.sign_extend(512).unwrap();
        assert!(extended.is_negative());
        assert_eq!(extended.truncate(80).unwrap(), eighty);
        assert!(extended
            .limbs()
            .iter()
            .skip(2)
            .all(|&limb| limb == u64::MAX));
        assert!(matches!(
            eighty.zero_extend(64),
            Err(EvaluationError::InvalidConversion { .. })
        ));
    }

    #[test]
    fn wide_byte_swap_and_bit_reverse_cross_limb_boundaries() {
        let eighty = BitVector::from_limbs(80, &[0x7766_5544_3322_1100, 0x9988]).unwrap();
        let swapped = evaluate_unop(UnOp::Bswap, &eighty).unwrap();
        assert_eq!(swapped.limbs(), &[0x2233_4455_6677_8899, 0x0011]);
        assert_eq!(
            evaluate_unop(
                UnOp::BitReverse,
                &evaluate_unop(UnOp::BitReverse, &eighty).unwrap()
            )
            .unwrap(),
            eighty
        );
        assert!(matches!(
            evaluate_unop(UnOp::Bswap, &BitVector::zero(65).unwrap()),
            Err(EvaluationError::Unsupported(
                UnsupportedOperation::NonByteAlignedByteSwap { bits: 65 }
            ))
        ));
    }

    #[test]
    fn partial_shift_division_and_signed_overflow_are_never_host_ub() {
        for bits in [1, 8, 64, 80, 128, 512] {
            let one = value(1, bits);
            let width = value(u64::from(bits), bits);
            let zero = value(0, bits);
            assert!(matches!(
                evaluate_binop(BinOp::Shl, &one, &width),
                Err(EvaluationError::Partial(
                    PartialOperation::ShiftCountOutOfRange { .. }
                ))
            ));
            assert!(matches!(
                evaluate_binop(BinOp::UDiv, &one, &zero),
                Err(EvaluationError::Partial(
                    PartialOperation::DivisionByZero { .. }
                ))
            ));
            let minimum = signed_minimum(bits).unwrap();
            let minus_one = BitVector::ones(bits).unwrap();
            assert!(matches!(
                evaluate_binop(BinOp::SDiv, &minimum, &minus_one),
                Err(EvaluationError::Partial(
                    PartialOperation::SignedDivisionOverflow {
                        remainder: false,
                        ..
                    }
                ))
            ));
            assert!(matches!(
                evaluate_binop(BinOp::SRem, &minimum, &minus_one),
                Err(EvaluationError::Partial(
                    PartialOperation::SignedDivisionOverflow {
                        remainder: true,
                        ..
                    }
                ))
            ));
        }
    }

    #[test]
    fn signed_division_truncates_toward_zero_and_remainder_follows_dividend() {
        let minus_seven = signed(-7, 8);
        let three = signed(3, 8);
        assert_eq!(
            evaluate_binop(BinOp::SDiv, &minus_seven, &three)
                .unwrap()
                .low_u64(),
            0xfe
        );
        assert_eq!(
            evaluate_binop(BinOp::SRem, &minus_seven, &three)
                .unwrap()
                .low_u64(),
            0xff
        );
    }

    #[test]
    fn randomized_wide_identities_cover_limb_carries_and_rotates() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for bits in [65, 80, 127, 128, 255, 256, 511, 512] {
            for _ in 0..64 {
                let mut limbs = vec![0; usize::from(bits).div_ceil(64)];
                for limb in &mut limbs {
                    seed ^= seed << 7;
                    seed ^= seed >> 9;
                    seed ^= seed << 8;
                    *limb = seed;
                }
                if bits % 64 != 0 {
                    *limbs.last_mut().unwrap() &= low_mask(bits % 64);
                }
                let a = BitVector::from_limbs(bits, &limbs).unwrap();
                let neg = evaluate_unop(UnOp::Neg, &a).unwrap();
                assert!(evaluate_binop(BinOp::Add, &a, &neg).unwrap().is_zero());
                let count = value(u64::from(bits - 1), bits);
                let rotated = evaluate_binop(BinOp::Rol, &a, &count).unwrap();
                assert_eq!(evaluate_binop(BinOp::Ror, &rotated, &count).unwrap(), a);

                let mut divisor_limbs: Vec<u64> = limbs
                    .iter()
                    .map(|limb| limb.rotate_left(17) ^ 0xa5a5_5a5a_d3c3_b4b4)
                    .collect();
                divisor_limbs[0] |= 1;
                if bits % 64 != 0 {
                    *divisor_limbs.last_mut().unwrap() &= low_mask(bits % 64);
                }
                let divisor = BitVector::from_limbs(bits, &divisor_limbs).unwrap();
                let quotient = evaluate_binop(BinOp::UDiv, &a, &divisor).unwrap();
                let remainder = evaluate_binop(BinOp::URem, &a, &divisor).unwrap();
                assert!(remainder.unsigned_cmp(&divisor).unwrap().is_lt());
                let rebuilt = evaluate_binop(
                    BinOp::Add,
                    &evaluate_binop(BinOp::Mul, &quotient, &divisor).unwrap(),
                    &remainder,
                )
                .unwrap();
                assert_eq!(rebuilt, a);
            }
        }
    }

    #[test]
    fn widening_multiply_is_exact_and_bounded() {
        let a = BitVector::from_u128(u128::MAX, 128).unwrap();
        let product = evaluate_binop(BinOp::MulWideU, &a, &a).unwrap();
        assert_eq!(product.bits(), 256);
        assert_eq!(product.limbs(), &[1, 0, u64::MAX - 1, u64::MAX]);
        let minus_two = BitVector::from_i64(-2, 80).unwrap();
        let three = BitVector::from_u64(3, 80).unwrap();
        assert_eq!(
            evaluate_binop(BinOp::MulWideS, &minus_two, &three).unwrap(),
            BitVector::from_i64(-6, 160).unwrap()
        );
        let too_wide = BitVector::ones(512).unwrap();
        assert!(matches!(
            evaluate_binop(BinOp::MulWideU, &too_wide, &too_wide),
            Err(EvaluationError::Unsupported(
                UnsupportedOperation::ResultWiderThanDomain { bits: 1024 }
            ))
        ));
    }

    fn host_signed(raw: i32, bits: u16) -> i32 {
        let sign = 1i32 << (bits - 1);
        if raw & sign == 0 {
            raw
        } else {
            raw - (1i32 << bits)
        }
    }
}
