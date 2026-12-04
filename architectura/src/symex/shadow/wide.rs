//! Lower architectural register widths into native bitwright limbs.
//!
//! The arena DAG and its proof terms retain the original width. Limbs are
//! local to the shadow, and partial operations return one guard for the
//! entire value.

use architectura_core::{BinOp, CmpOp, UnOp};
use bitwright::{BitVec, CmpOpExt, Context, Expr, SymbolKey, Width};

use super::{lift, width, ShadowValue};
use crate::symex::ExprError;

const LIMB_BITS: u16 = Width::MAX_BITS;
const LIMB_KEY_TAG: u64 = 1 << 61;

fn build(
    bits: u16,
    mut limb: impl FnMut(usize, u16, u16) -> Result<Expr, ExprError>,
) -> Result<ShadowValue, ExprError> {
    if bits <= LIMB_BITS {
        return Ok(ShadowValue::Scalar(limb(0, 0, bits)?));
    }
    let values = (0..bits)
        .step_by(usize::from(LIMB_BITS))
        .enumerate()
        .map(|(index, offset)| limb(index, offset, (bits - offset).min(LIMB_BITS)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ShadowValue::Wide(values.into()))
}

pub(super) fn constant(
    cx: &mut Context,
    words: &[u64],
    bits: u16,
) -> Result<ShadowValue, ExprError> {
    build(bits, |_, offset, count| {
        let start = usize::from(offset) / 64;
        let end = usize::from(offset + count).div_ceil(64);
        let value = BitVec::from_limbs(width(count)?, &words[start..end])
            .map_err(|error| lift(error.into()))?;
        cx.constant(&value).map_err(lift)
    })
}

pub(super) fn symbol(cx: &mut Context, key: u64, bits: u16) -> Result<ShadowValue, ExprError> {
    build(bits, |index, _, count| {
        // The scalar namespaces use the top two bits and a 32-bit arena ID.
        // Reserve bit 61 and bits 32 onward for split symbol identities.
        let key = if bits <= LIMB_BITS {
            key
        } else {
            key | LIMB_KEY_TAG | ((index as u64) << 32)
        };
        cx.symbol(SymbolKey::U64(key), width(count)?).map_err(lift)
    })
}

fn bits(cx: &Context, value: &ShadowValue) -> Result<u16, ExprError> {
    let limbs = value.limbs();
    let full_limbs = (limbs.len() as u16 - 1) * LIMB_BITS;
    Ok(full_limbs + cx.width(limbs[limbs.len() - 1]).map_err(lift)?.bits())
}

/// One native-width interval, potentially straddling a limb boundary.
fn part(cx: &mut Context, value: &ShadowValue, offset: u16, count: u16) -> Result<Expr, ExprError> {
    let limbs = value.limbs();
    let index = usize::from(offset / LIMB_BITS);
    let start = offset % LIMB_BITS;
    let low_count = count.min(LIMB_BITS - start);
    let low = cx
        .extract(limbs[index], start, width(low_count)?)
        .map_err(lift)?;
    if count == low_count {
        return Ok(low);
    }
    let high = cx
        .extract(limbs[index + 1], 0, width(count - low_count)?)
        .map_err(lift)?;
    cx.concat(high, low).map_err(lift)
}

fn extend(cx: &mut Context, value: Expr, bits: u16, signed: bool) -> Result<Expr, ExprError> {
    let to = width(bits)?;
    if cx.width(value).map_err(lift)? == to {
        return Ok(value);
    }
    if signed {
        cx.sext(value, to)
    } else {
        cx.zext(value, to)
    }
    .map_err(lift)
}

fn filled(cx: &mut Context, bits: u16, sign: Option<Expr>) -> Result<Expr, ExprError> {
    match sign {
        Some(sign) => extend(cx, sign, bits, true),
        None => cx.zero(width(bits)?).map_err(lift),
    }
}

pub(super) fn convert(
    cx: &mut Context,
    value: &ShadowValue,
    to: u16,
    signed: bool,
) -> Result<ShadowValue, ExprError> {
    let from = bits(cx, value)?;
    let sign = (signed && to > from)
        .then(|| part(cx, value, from - 1, 1))
        .transpose()?;
    build(to, |_, offset, count| {
        let available = from.saturating_sub(offset).min(count);
        if available == 0 {
            return filled(cx, count, sign);
        }
        let chunk = part(cx, value, offset, available)?;
        extend(cx, chunk, count, signed)
    })
}

pub(super) fn select(
    cx: &mut Context,
    cond: Expr,
    if_true: &ShadowValue,
    if_false: &ShadowValue,
    bits: u16,
) -> Result<ShadowValue, ExprError> {
    build(bits, |index, _, _| {
        cx.select(cond, if_true.limbs()[index], if_false.limbs()[index])
            .map_err(lift)
    })
}

fn unsupported(operation: impl std::fmt::Debug, bits: u16) -> ExprError {
    ExprError::UnsupportedWideOperation {
        operation: format!("{operation:?}"),
        bits,
    }
}

pub(super) fn compare(
    cx: &mut Context,
    op: CmpOp,
    lhs: &ShadowValue,
    rhs: &ShadowValue,
) -> Result<Expr, ExprError> {
    if matches!(op, CmpOp::Eq | CmpOp::Ne) {
        let mut result = cx.constant(&BitVec::one(Width::W1)).map_err(lift)?;
        for (&a, &b) in lhs.limbs().iter().zip(rhs.limbs()) {
            let equal = cx.eq(a, b).map_err(lift)?;
            result = cx.and(result, equal).map_err(lift)?;
        }
        return if op == CmpOp::Eq {
            Ok(result)
        } else {
            cx.not(result).map_err(lift)
        };
    }
    let (signed, inclusive, reversed) = match op {
        CmpOp::ULt => (false, false, false),
        CmpOp::ULe => (false, true, false),
        CmpOp::UGt => (false, false, true),
        CmpOp::UGe => (false, true, true),
        CmpOp::SLt => (true, false, false),
        CmpOp::SLe => (true, true, false),
        CmpOp::SGt => (true, false, true),
        CmpOp::SGe => (true, true, true),
        _ => return Err(unsupported(op, bits(cx, lhs)?)),
    };
    let (lhs, rhs) = if reversed { (rhs, lhs) } else { (lhs, rhs) };
    let top = lhs.limbs().len() - 1;
    let initial = if inclusive {
        BitVec::one(Width::W1)
    } else {
        BitVec::zero(Width::W1)
    };
    let mut result = cx.constant(&initial).map_err(lift)?;
    for (index, (&a, &b)) in lhs.limbs().iter().zip(rhs.limbs()).enumerate() {
        let ordering = if signed && index == top {
            CmpOpExt::Slt
        } else {
            CmpOpExt::Ult
        };
        let less = cx.cmp(ordering, a, b).map_err(lift)?;
        let equal = cx.eq(a, b).map_err(lift)?;
        result = cx.select(equal, result, less).map_err(lift)?;
    }
    Ok(result)
}

fn add_sub(
    cx: &mut Context,
    lhs: &ShadowValue,
    rhs: &ShadowValue,
    bits: u16,
    subtract: bool,
) -> Result<ShadowValue, ExprError> {
    let mut carry = None;
    build(bits, |index, _, count| {
        let (a, b) = (lhs.limbs()[index], rhs.limbs()[index]);
        let apply = |cx: &mut Context, x, y| {
            if subtract { cx.sub(x, y) } else { cx.add(x, y) }.map_err(lift)
        };
        let part = apply(cx, a, b)?;
        let (left, right) = if subtract { (a, b) } else { (part, a) };
        let mut next = cx.cmp(CmpOpExt::Ult, left, right).map_err(lift)?;
        let result = if let Some(carry) = carry {
            let extended = extend(cx, carry, count, false)?;
            let result = apply(cx, part, extended)?;
            let (left, right) = if subtract {
                (part, extended)
            } else {
                (result, part)
            };
            let crossed = cx.cmp(CmpOpExt::Ult, left, right).map_err(lift)?;
            next = cx.or(next, crossed).map_err(lift)?;
            result
        } else {
            part
        };
        carry = Some(next);
        Ok(result)
    })
}

fn shifted(
    cx: &mut Context,
    op: BinOp,
    value: &ShadowValue,
    bits: u16,
    amount: u16,
) -> Result<ShadowValue, ExprError> {
    let sign = (op == BinOp::AShr)
        .then(|| part(cx, value, bits - 1, 1))
        .transpose()?;
    build(bits, |_, offset, count| {
        if op == BinOp::Shl {
            let zeros = amount.saturating_sub(offset).min(count);
            if zeros == count {
                return filled(cx, count, None);
            }
            let source = offset.saturating_sub(amount);
            let high = part(cx, value, source, count - zeros)?;
            if zeros == 0 {
                return Ok(high);
            }
            let low = filled(cx, zeros, None)?;
            return cx.concat(high, low).map_err(lift);
        }
        let source = offset.saturating_add(amount);
        let available = bits.saturating_sub(source).min(count);
        if available == 0 {
            return filled(cx, count, sign);
        }
        let low = part(cx, value, source, available)?;
        extend(cx, low, count, sign.is_some())
    })
}

fn shift(
    cx: &mut Context,
    op: BinOp,
    value: &ShadowValue,
    count: &ShadowValue,
    bits: u16,
) -> Result<(ShadowValue, Option<Expr>), ExprError> {
    if let Some(words) = count.constant_limbs(cx)? {
        let amount = u16::try_from(words[0])
            .ok()
            .filter(|n| *n < bits && words[1..].iter().all(|word| *word == 0));
        if let Some(amount) = amount {
            return Ok((shifted(cx, op, value, bits, amount)?, None));
        }
        let invalid = cx.constant(&BitVec::one(Width::W1)).map_err(lift)?;
        return Ok((shifted(cx, op, value, bits, bits)?, Some(invalid)));
    }

    // On the defined domain, a barrel shifter needs only the powers of two
    // below the logical width. The guard checks the entire shift count.
    let mut result = value.clone();
    let mut step = 1;
    let mut bit = 0;
    while step < bits {
        let selected = part(cx, count, bit, 1)?;
        let moved = shifted(cx, op, &result, bits, step)?;
        result = select(cx, selected, &moved, &result, bits)?;
        step *= 2;
        bit += 1;
    }
    let mut words = vec![0; usize::from(bits).div_ceil(64)];
    words[0] = u64::from(bits);
    let bound = constant(cx, &words, bits)?;
    let guard = compare(cx, CmpOp::UGe, count, &bound)?;
    Ok((result, Some(guard)))
}

pub(super) fn binary(
    cx: &mut Context,
    op: BinOp,
    lhs: &ShadowValue,
    rhs: &ShadowValue,
    bits: u16,
) -> Result<(ShadowValue, Option<Expr>), ExprError> {
    let value = match op {
        BinOp::Shl | BinOp::LShr | BinOp::AShr => return shift(cx, op, lhs, rhs, bits),
        BinOp::Add | BinOp::Sub => add_sub(cx, lhs, rhs, bits, op == BinOp::Sub)?,
        BinOp::And | BinOp::Or | BinOp::Xor | BinOp::AndNot | BinOp::OrNot | BinOp::Xnor => {
            build(bits, |index, _, _| {
                let part = super::binary(cx, op, lhs.limbs()[index], rhs.limbs()[index])?;
                let (value, None) = part.expect("known total limb operation") else {
                    unreachable!("bitwise operations are total")
                };
                Ok(value)
            })?
        }
        _ => return Err(unsupported(op, bits)),
    };
    Ok((value, None))
}

pub(super) fn unary(
    cx: &mut Context,
    op: UnOp,
    input: &ShadowValue,
    bits: u16,
) -> Result<(ShadowValue, Option<Expr>), ExprError> {
    let value = match op {
        UnOp::Not => build(bits, |index, _, _| {
            cx.not(input.limbs()[index]).map_err(lift)
        })?,
        UnOp::Neg => {
            let zero = build(bits, |_, _, count| cx.zero(width(count)?).map_err(lift))?;
            add_sub(cx, &zero, input, bits, true)?
        }
        _ => return Err(unsupported(op, bits)),
    };
    Ok((value, None))
}
