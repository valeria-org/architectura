use architectura_core::{BinOp, CmpOp, ReduceKind, UnOp};

use crate::reference::{
    evaluate_binop, evaluate_compare, evaluate_select, evaluate_unop, BitVector, EvaluationError,
    PartialOperation, UnsupportedOperation, MAX_VALUE_BITS,
};

/// Validated packed-vector layout for a flattened concrete bitvector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VectorShape {
    pub elem_bits: u16,
    pub lanes: u16,
}

impl VectorShape {
    pub fn new(elem_bits: u16, lanes: u16) -> Result<Self, EvaluationError> {
        let total = u32::from(elem_bits) * u32::from(lanes);
        if elem_bits == 0 || lanes == 0 || total > u32::from(MAX_VALUE_BITS) {
            return Err(EvaluationError::InvalidVectorShape {
                total_bits: total.min(u32::from(u16::MAX)) as u16,
                elem_bits,
                lanes,
            });
        }
        Ok(Self { elem_bits, lanes })
    }

    pub fn for_value(value: &BitVector, elem_bits: u16) -> Result<Self, EvaluationError> {
        if elem_bits == 0 || !value.bits().is_multiple_of(elem_bits) {
            return Err(EvaluationError::InvalidVectorShape {
                total_bits: value.bits(),
                elem_bits,
                lanes: 0,
            });
        }
        let shape = Self::new(elem_bits, value.bits() / elem_bits)?;
        shape.validate_value(value)?;
        Ok(shape)
    }

    pub const fn total_bits(self) -> u16 {
        self.elem_bits * self.lanes
    }

    pub fn validate_value(self, value: &BitVector) -> Result<(), EvaluationError> {
        if value.bits() == self.total_bits() {
            Ok(())
        } else {
            Err(EvaluationError::InvalidVectorShape {
                total_bits: value.bits(),
                elem_bits: self.elem_bits,
                lanes: self.lanes,
            })
        }
    }
}

pub fn extract_element(
    vector: &BitVector,
    index: u32,
    elem_bits: u16,
) -> Result<BitVector, EvaluationError> {
    let shape = VectorShape::for_value(vector, elem_bits)?;
    if index >= u32::from(shape.lanes) {
        return Err(EvaluationError::Partial(
            PartialOperation::LaneOutOfBounds {
                index,
                lanes: shape.lanes,
            },
        ));
    }
    vector.extract_range(index * u32::from(elem_bits), elem_bits)
}

pub fn insert_element(
    vector: &BitVector,
    element: &BitVector,
    index: u32,
) -> Result<BitVector, EvaluationError> {
    let shape = VectorShape::for_value(vector, element.bits())?;
    if index >= u32::from(shape.lanes) {
        return Err(EvaluationError::Partial(
            PartialOperation::LaneOutOfBounds {
                index,
                lanes: shape.lanes,
            },
        ));
    }
    vector.insert_range(index * u32::from(element.bits()), element)
}

pub fn broadcast(element: &BitVector, lanes: u16) -> Result<BitVector, EvaluationError> {
    let shape = VectorShape::new(element.bits(), lanes)?;
    let mut result = BitVector::zero(shape.total_bits())?;
    for lane in 0..u32::from(lanes) {
        result = insert_element(&result, element, lane)?;
    }
    Ok(result)
}

pub fn vector_binop(
    op: BinOp,
    left: &BitVector,
    right: &BitVector,
    shape: VectorShape,
) -> Result<BitVector, EvaluationError> {
    shape.validate_value(left)?;
    shape.validate_value(right)?;

    let first = evaluate_binop(
        op,
        &extract_element(left, 0, shape.elem_bits)?,
        &extract_element(right, 0, shape.elem_bits)?,
    )?;
    let result_shape = VectorShape::new(first.bits(), shape.lanes).map_err(|error| {
        if matches!(error, EvaluationError::InvalidVectorShape { .. }) {
            EvaluationError::Unsupported(UnsupportedOperation::ResultWiderThanDomain {
                bits: u32::from(first.bits()) * u32::from(shape.lanes),
            })
        } else {
            error
        }
    })?;
    let mut result = BitVector::zero(result_shape.total_bits())?;
    result = insert_element(&result, &first, 0)?;
    for lane in 1..u32::from(shape.lanes) {
        let lane_result = evaluate_binop(
            op,
            &extract_element(left, lane, shape.elem_bits)?,
            &extract_element(right, lane, shape.elem_bits)?,
        )?;
        result = insert_element(&result, &lane_result, lane)?;
    }
    Ok(result)
}

pub fn vector_unop(
    op: UnOp,
    value: &BitVector,
    shape: VectorShape,
) -> Result<BitVector, EvaluationError> {
    shape.validate_value(value)?;
    let mut result = BitVector::zero(shape.total_bits())?;
    for lane in 0..u32::from(shape.lanes) {
        let lane_result = evaluate_unop(op, &extract_element(value, lane, shape.elem_bits)?)?;
        result = insert_element(&result, &lane_result, lane)?;
    }
    Ok(result)
}

pub fn vector_compare(
    predicate: CmpOp,
    left: &BitVector,
    right: &BitVector,
    shape: VectorShape,
) -> Result<BitVector, EvaluationError> {
    shape.validate_value(left)?;
    shape.validate_value(right)?;
    let mut result = BitVector::zero(shape.total_bits())?;
    let ones = BitVector::ones(shape.elem_bits)?;
    let zero = BitVector::zero(shape.elem_bits)?;
    for lane in 0..u32::from(shape.lanes) {
        let condition = evaluate_compare(
            predicate,
            &extract_element(left, lane, shape.elem_bits)?,
            &extract_element(right, lane, shape.elem_bits)?,
        )?;
        let lane_result = evaluate_select(&condition, &ones, &zero)?;
        result = insert_element(&result, &lane_result, lane)?;
    }
    Ok(result)
}

pub fn vector_reduce(
    kind: ReduceKind,
    value: &BitVector,
    shape: VectorShape,
) -> Result<BitVector, EvaluationError> {
    shape.validate_value(value)?;
    if shape.lanes == 0 {
        return Err(EvaluationError::EmptyVectorReduction);
    }
    let mut accumulator = extract_element(value, 0, shape.elem_bits)?;
    for lane in 1..u32::from(shape.lanes) {
        let next = extract_element(value, lane, shape.elem_bits)?;
        accumulator = match kind {
            ReduceKind::Add => evaluate_binop(BinOp::Add, &accumulator, &next)?,
            ReduceKind::SMax => select_by(CmpOp::SGt, &accumulator, &next)?,
            ReduceKind::UMax => select_by(CmpOp::UGt, &accumulator, &next)?,
            ReduceKind::SMin => select_by(CmpOp::SLt, &accumulator, &next)?,
            ReduceKind::UMin => select_by(CmpOp::ULt, &accumulator, &next)?,
            _ => {
                return Err(EvaluationError::Unsupported(
                    UnsupportedOperation::IntegerBinary,
                ))
            }
        };
    }
    Ok(accumulator)
}

/// Evaluate NEON-style per-lane signed-count shifts. Unlike raw neutral shifts,
/// this operation is architecturally total: out-of-range lanes select zero or
/// the signed right-shift fill value.
pub fn vector_shift_var(
    value: &BitVector,
    counts: &BitVector,
    signed: bool,
    shape: VectorShape,
) -> Result<BitVector, EvaluationError> {
    shape.validate_value(value)?;
    shape.validate_value(counts)?;
    let mut result = BitVector::zero(shape.total_bits())?;
    for lane in 0..u32::from(shape.lanes) {
        let input = extract_element(value, lane, shape.elem_bits)?;
        let count_lane = extract_element(counts, lane, shape.elem_bits)?;
        let signed_count = count_lane.low_u64() as u8 as i8;
        let negative = signed_count < 0;
        let magnitude = signed_count.unsigned_abs() as u16;
        let lane_result = if magnitude < shape.elem_bits {
            let count = BitVector::from_u64(u64::from(magnitude), shape.elem_bits)?;
            let op = if negative {
                if signed {
                    BinOp::AShr
                } else {
                    BinOp::LShr
                }
            } else {
                BinOp::Shl
            };
            evaluate_binop(op, &input, &count)?
        } else if negative && signed && input.is_negative() {
            BitVector::ones(shape.elem_bits)?
        } else {
            BitVector::zero(shape.elem_bits)?
        };
        result = insert_element(&result, &lane_result, lane)?;
    }
    Ok(result)
}

pub fn mask_blend(
    computed: &BitVector,
    old: &BitVector,
    mask: &BitVector,
    shape: VectorShape,
    zeroing: bool,
) -> Result<BitVector, EvaluationError> {
    shape.validate_value(computed)?;
    shape.validate_value(old)?;
    if mask.bits() < shape.lanes {
        return Err(EvaluationError::InvalidVectorShape {
            total_bits: mask.bits(),
            elem_bits: 1,
            lanes: shape.lanes,
        });
    }
    let mut result = BitVector::zero(shape.total_bits())?;
    for lane in 0..u32::from(shape.lanes) {
        let lane_value = if mask.bit(lane) {
            extract_element(computed, lane, shape.elem_bits)?
        } else if zeroing {
            BitVector::zero(shape.elem_bits)?
        } else {
            extract_element(old, lane, shape.elem_bits)?
        };
        result = insert_element(&result, &lane_value, lane)?;
    }
    Ok(result)
}

/// Byte-granular two-input shuffle used by the semantic VM. Selector zero names
/// the low byte of `left`; selectors continue through `right`.
pub fn shuffle_bytes(
    left: &BitVector,
    right: &BitVector,
    mask: &[u8],
) -> Result<BitVector, EvaluationError> {
    if left.bits() != right.bits() {
        return Err(EvaluationError::WidthMismatch {
            left: left.bits(),
            right: right.bits(),
        });
    }
    if !left.bits().is_multiple_of(8) || mask.len() != usize::from(left.bits() / 8) {
        return Err(EvaluationError::InvalidShuffleWidth {
            value_bits: left.bits(),
            mask_len: mask.len(),
        });
    }
    let input_bytes = mask.len() * 2;
    let mut result = BitVector::zero(left.bits())?;
    for (position, &selector) in mask.iter().enumerate() {
        if usize::from(selector) >= input_bytes {
            return Err(EvaluationError::Partial(
                PartialOperation::ShuffleSelectorOutOfBounds {
                    position,
                    selector,
                    inputs: input_bytes,
                },
            ));
        }
        let selector = usize::from(selector);
        let (source, byte) = if selector < mask.len() {
            (left, selector)
        } else {
            (right, selector - mask.len())
        };
        let element = source.extract_range((byte * 8) as u32, 8)?;
        result = result.insert_range((position * 8) as u32, &element)?;
    }
    Ok(result)
}

pub fn lut(
    index: &BitVector,
    table: &[u8],
    result_bits: u16,
) -> Result<BitVector, EvaluationError> {
    if table.is_empty() || !table.len().is_power_of_two() {
        return Err(EvaluationError::InvalidLookupTableLength { len: table.len() });
    }
    let selected = index.low_u64() as usize & (table.len() - 1);
    BitVector::from_u64(u64::from(table[selected]), result_bits)
}

fn select_by(
    predicate: CmpOp,
    left: &BitVector,
    right: &BitVector,
) -> Result<BitVector, EvaluationError> {
    let condition = evaluate_compare(predicate, left, right)?;
    evaluate_select(&condition, left, right)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(value: u64, bits: u16) -> BitVector {
        BitVector::from_u64(value, bits).unwrap()
    }

    #[test]
    fn extract_insert_and_broadcast_preserve_lane_order() {
        let vector = value(0x4433_2211, 32);
        assert_eq!(extract_element(&vector, 0, 8).unwrap().low_u64(), 0x11);
        assert_eq!(extract_element(&vector, 3, 8).unwrap().low_u64(), 0x44);
        let replaced = insert_element(&vector, &value(0xaa, 8), 2).unwrap();
        assert_eq!(replaced.low_u64(), 0x44aa_2211);
        assert_eq!(
            broadcast(&value(0x5a, 8), 4).unwrap().low_u64(),
            0x5a5a_5a5a
        );
    }

    #[test]
    fn elementwise_integer_operations_never_carry_across_lanes() {
        let shape = VectorShape::new(8, 2).unwrap();
        let left = value(0xff01, 16);
        let right = value(0x0101, 16);
        assert_eq!(
            vector_binop(BinOp::Add, &left, &right, shape)
                .unwrap()
                .low_u64(),
            0x0002
        );
        assert_eq!(
            vector_unop(UnOp::Neg, &left, shape).unwrap().low_u64(),
            0x01ff
        );
    }

    #[test]
    fn lane_and_shuffle_bounds_are_typed_partial_operations() {
        let vector = value(0x2211, 16);
        assert!(matches!(
            extract_element(&vector, 2, 8),
            Err(EvaluationError::Partial(
                PartialOperation::LaneOutOfBounds { index: 2, lanes: 2 }
            ))
        ));
        assert!(matches!(
            shuffle_bytes(&vector, &vector, &[0, 4]),
            Err(EvaluationError::Partial(
                PartialOperation::ShuffleSelectorOutOfBounds {
                    position: 1,
                    selector: 4,
                    inputs: 4
                }
            ))
        ));
    }

    #[test]
    fn byte_shuffle_selects_both_inputs_without_aliasing() {
        let left = value(0x4433_2211, 32);
        let right = value(0x8877_6655, 32);
        assert_eq!(
            shuffle_bytes(&left, &right, &[7, 0, 5, 2])
                .unwrap()
                .low_u64(),
            0x3366_1188
        );
    }

    #[test]
    fn raw_vector_shift_is_partial_but_neon_signed_count_shift_is_total() {
        let shape = VectorShape::new(8, 2).unwrap();
        let values = value(0x0180, 16);
        let raw_counts = value(0x0808, 16);
        assert!(matches!(
            vector_binop(BinOp::Shl, &values, &raw_counts, shape),
            Err(EvaluationError::Partial(
                PartialOperation::ShiftCountOutOfRange { width: 8, .. }
            ))
        ));
        let signed_counts = value(0x08f8, 16); // lane0=-8, lane1=+8
        assert_eq!(
            vector_shift_var(&values, &signed_counts, true, shape)
                .unwrap()
                .low_u64(),
            0x00ff
        );
    }

    #[test]
    fn comparisons_make_full_lane_masks_and_reductions_use_signedness() {
        let shape = VectorShape::new(8, 2).unwrap();
        let left = value(0xff02, 16);
        let right = value(0x0101, 16);
        assert_eq!(
            vector_compare(CmpOp::SGt, &left, &right, shape)
                .unwrap()
                .low_u64(),
            0x00ff
        );
        assert_eq!(
            vector_reduce(ReduceKind::SMin, &left, shape)
                .unwrap()
                .low_u64(),
            0xff
        );
        assert_eq!(
            vector_reduce(ReduceKind::UMin, &left, shape)
                .unwrap()
                .low_u64(),
            0x02
        );
    }

    #[test]
    fn vector_masks_choose_merge_or_zero_per_lane() {
        let shape = VectorShape::new(8, 4).unwrap();
        let computed = value(0x4433_2211, 32);
        let old = value(0xddcc_bbaa, 32);
        let mask = value(0b0101, 4);
        assert_eq!(
            mask_blend(&computed, &old, &mask, shape, false)
                .unwrap()
                .low_u64(),
            0xdd33_bb11
        );
        assert_eq!(
            mask_blend(&computed, &old, &mask, shape, true)
                .unwrap()
                .low_u64(),
            0x0033_0011
        );
        assert!(matches!(
            mask_blend(&computed, &old, &value(1, 1), shape, false),
            Err(EvaluationError::InvalidVectorShape { .. })
        ));
    }

    #[test]
    fn lookup_table_masks_index_and_rejects_ambiguous_shapes() {
        let table = [0x10, 0x20, 0x30, 0x40];
        assert_eq!(lut(&value(6, 80), &table, 128).unwrap().low_u64(), 0x30);
        assert!(matches!(
            lut(&value(0, 8), &[1, 2, 3], 8),
            Err(EvaluationError::InvalidLookupTableLength { len: 3 })
        ));
    }

    #[test]
    fn wide_lane_round_trip_covers_eighty_and_five_twelve_bits() {
        let lane = BitVector::from_limbs(80, &[0x0123_4567_89ab_cdef, 0xbeef]).unwrap();
        let packed = broadcast(&lane, 2).unwrap();
        assert_eq!(packed.bits(), 160);
        assert_eq!(extract_element(&packed, 1, 80).unwrap(), lane);

        let whole = BitVector::ones(512).unwrap();
        let lane7 = extract_element(&whole, 7, 64).unwrap();
        assert_eq!(lane7, BitVector::ones(64).unwrap());
    }
}
