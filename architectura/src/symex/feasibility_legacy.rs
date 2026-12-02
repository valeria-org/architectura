//! The previous feasibility domain, kept only as a test oracle: the bitwright-backed domain in
//! `feasibility.rs` must prune every path this one pruned (`feasibility::tests`).
//!
//! Lightweight, solver-neutral path-feasibility propagation.
//!
//! This is deliberately an over-approximating abstract domain, not an SMT
//! solver. It remembers equalities, disequalities, known bits, and independent
//! signed/unsigned intervals for immutable symbolic expressions. A reported
//! contradiction is therefore proof that a path is infeasible; lack of a proof
//! keeps the path.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use architectura_core::{swapped_compare, BinOp, ChoiceDomainRef, CmpOp, ExactBitVec, UnOp};

use crate::symex::expr::ExprKind;
use crate::symex::{ExprArena, ExprError, ExprId};

const LIMBS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KnownBits {
    zero: [u64; LIMBS],
    one: [u64; LIMBS],
}

impl KnownBits {
    const fn unknown() -> Self {
        Self {
            zero: [0; LIMBS],
            one: [0; LIMBS],
        }
    }

    fn exact(bits: u16, value: ExactBitVec) -> Self {
        let one = limbs_array(value.limbs(), bits);
        let mut zero = [0; LIMBS];
        for (index, limb) in zero.iter_mut().enumerate().take(limb_count(bits)) {
            *limb = !one[index] & limb_mask(bits, index);
        }
        Self { zero, one }
    }

    fn merge(&mut self, other: Self, bits: u16) -> bool {
        for index in 0..limb_count(bits) {
            if self.one[index] & other.zero[index] != 0 || self.zero[index] & other.one[index] != 0
            {
                return false;
            }
            self.zero[index] |= other.zero[index];
            self.one[index] |= other.one[index];
        }
        normalize(&mut self.zero, bits);
        normalize(&mut self.one, bits);
        true
    }

    fn exact_value(self, bits: u16) -> Option<ExactBitVec> {
        (0..limb_count(bits))
            .all(|index| (self.zero[index] | self.one[index]) == limb_mask(bits, index))
            .then(|| exact(bits, &self.one))
    }

    fn unsigned_bounds(self, bits: u16) -> (ExactBitVec, ExactBitVec) {
        let lower = exact(bits, &self.one);
        let mut upper = [0; LIMBS];
        for (index, limb) in upper.iter_mut().enumerate().take(limb_count(bits)) {
            *limb = !self.zero[index] & limb_mask(bits, index);
        }
        (lower, exact(bits, &upper))
    }

    fn signed_bounds(self, bits: u16) -> (ExactBitVec, ExactBitVec) {
        let sign_index = usize::from((bits - 1) / 64);
        let sign_mask = 1_u64 << ((bits - 1) % 64);
        let sign_zero = self.zero[sign_index] & sign_mask != 0;
        let sign_one = self.one[sign_index] & sign_mask != 0;
        let mut lower = self.one;
        let mut upper = [0; LIMBS];
        for (index, limb) in upper.iter_mut().enumerate().take(limb_count(bits)) {
            *limb = !self.zero[index] & limb_mask(bits, index);
        }
        if !sign_zero && !sign_one {
            lower[sign_index] |= sign_mask;
            upper[sign_index] &= !sign_mask;
        }
        (exact(bits, &lower), exact(bits, &upper))
    }
}

#[derive(Clone, Debug)]
struct ClassFacts {
    bits: u16,
    known: KnownBits,
    unsigned_min: ExactBitVec,
    unsigned_max: ExactBitVec,
    signed_min: ExactBitVec,
    signed_max: ExactBitVec,
    not_equal: Vec<ExactBitVec>,
}

impl ClassFacts {
    fn unknown(bits: u16) -> Self {
        Self {
            bits,
            known: KnownBits::unknown(),
            unsigned_min: exact(bits, &[]),
            unsigned_max: all_ones(bits),
            signed_min: signed_min(bits),
            signed_max: signed_max(bits),
            not_equal: Vec::new(),
        }
    }

    fn merge(&mut self, other: Self) -> bool {
        if self.bits != other.bits || !self.known.merge(other.known, self.bits) {
            return false;
        }
        self.unsigned_min = unsigned_max(self.unsigned_min, other.unsigned_min);
        self.unsigned_max = unsigned_min(self.unsigned_max, other.unsigned_max);
        self.signed_min = signed_maximum(self.signed_min, other.signed_min);
        self.signed_max = signed_minimum(self.signed_max, other.signed_max);
        for excluded in other.not_equal {
            if !self.not_equal.contains(&excluded) {
                self.not_equal.push(excluded);
            }
        }
        self.close()
    }

    fn constrain_known(&mut self, known: KnownBits) -> bool {
        self.known.merge(known, self.bits) && self.close()
    }

    fn constrain_exact(&mut self, value: ExactBitVec) -> bool {
        self.known
            .merge(KnownBits::exact(self.bits, value), self.bits)
            && self.constrain_unsigned(Some(value), Some(value))
            && self.constrain_signed(Some(value), Some(value))
            && !self.not_equal.contains(&value)
    }

    fn constrain_unsigned(
        &mut self,
        lower: Option<ExactBitVec>,
        upper: Option<ExactBitVec>,
    ) -> bool {
        if let Some(lower) = lower {
            self.unsigned_min = unsigned_max(self.unsigned_min, lower);
        }
        if let Some(upper) = upper {
            self.unsigned_max = unsigned_min(self.unsigned_max, upper);
        }
        self.close()
    }

    fn constrain_signed(&mut self, lower: Option<ExactBitVec>, upper: Option<ExactBitVec>) -> bool {
        if let Some(lower) = lower {
            self.signed_min = signed_maximum(self.signed_min, lower);
        }
        if let Some(upper) = upper {
            self.signed_max = signed_minimum(self.signed_max, upper);
        }
        self.close()
    }

    fn exclude(&mut self, value: ExactBitVec) -> bool {
        if self.exact_value() == Some(value) {
            return false;
        }
        if !self.not_equal.contains(&value) {
            self.not_equal.push(value);
        }
        self.close()
    }

    fn exact_value(&self) -> Option<ExactBitVec> {
        self.known
            .exact_value(self.bits)
            .or_else(|| (self.unsigned_min == self.unsigned_max).then_some(self.unsigned_min))
            .or_else(|| (self.signed_min == self.signed_max).then_some(self.signed_min))
    }

    fn close(&mut self) -> bool {
        // A handful of iterations is enough: ranges can determine the sign bit,
        // and the sign bit can tighten both kinds of interval once more.
        for _ in 0..3 {
            let (known_unsigned_min, known_unsigned_max) = self.known.unsigned_bounds(self.bits);
            self.unsigned_min = unsigned_max(self.unsigned_min, known_unsigned_min);
            self.unsigned_max = unsigned_min(self.unsigned_max, known_unsigned_max);
            if cmp_unsigned(self.unsigned_min, self.unsigned_max).is_gt() {
                return false;
            }

            let (known_signed_min, known_signed_max) = self.known.signed_bounds(self.bits);
            self.signed_min = signed_maximum(self.signed_min, known_signed_min);
            self.signed_max = signed_minimum(self.signed_max, known_signed_max);
            if cmp_signed(self.signed_min, self.signed_max).is_gt() {
                return false;
            }

            let sign = sign_bit(self.bits);
            let threshold = sign_threshold(self.bits);
            let zero = exact(self.bits, &[]);
            let mut derived = KnownBits::unknown();
            if cmp_unsigned(self.unsigned_max, threshold).is_lt()
                || cmp_signed(self.signed_min, zero).is_ge()
            {
                derived.zero[sign.0] |= sign.1;
            }
            if cmp_unsigned(self.unsigned_min, threshold).is_ge()
                || cmp_signed(self.signed_max, zero).is_lt()
            {
                derived.one[sign.0] |= sign.1;
            }
            if !self.known.merge(derived, self.bits) {
                return false;
            }
        }

        if let Some(value) = self.exact_value() {
            if self.not_equal.contains(&value)
                || cmp_unsigned(value, self.unsigned_min).is_lt()
                || cmp_unsigned(value, self.unsigned_max).is_gt()
                || cmp_signed(value, self.signed_min).is_lt()
                || cmp_signed(value, self.signed_max).is_gt()
            {
                return false;
            }
            self.known = KnownBits::exact(self.bits, value);
        }
        true
    }
}

/// Facts cloned with each path. The maps are intentionally path-local and have
/// no process-global interning or solver state.
#[derive(Clone, Debug, Default)]
pub(crate) struct LegacyFeasibility {
    parent: HashMap<ExprId, ExprId>,
    classes: HashMap<ExprId, ClassFacts>,
    disequal_pairs: HashSet<(ExprId, ExprId)>,
}

impl LegacyFeasibility {
    /// Refine the state with a one-bit condition. `false` is returned only for a
    /// proved contradiction; unsupported expression shapes remain feasible.
    pub(crate) fn assume(
        &mut self,
        arena: &ExprArena,
        condition: ExprId,
    ) -> Result<bool, ExprError> {
        self.assume_with_depth_limit(arena, condition, 64)
    }

    pub(crate) fn assume_with_depth_limit(
        &mut self,
        arena: &ExprArena,
        condition: ExprId,
        max_depth: usize,
    ) -> Result<bool, ExprError> {
        if arena.bits(condition)? != 1 {
            return Err(ExprError::WidthMismatch {
                context: "path condition",
                expected: 1,
                actual: arena.bits(condition)?,
            });
        }
        if arena.may_be_invalid(condition)? {
            // Do not use a possibly-invalid producer as proof about its inputs.
            return Ok(true);
        }
        let (base, truth) = boolean_literal(arena, condition)?;
        if !self.bind_constant(arena, base, exact(1, &[u64::from(truth)]), max_depth)? {
            return Ok(false);
        }
        let ExprKind::Compare { op, a, b } = arena.kind(base)? else {
            return Ok(true);
        };
        let (op, a, b) = (*op, *a, *b);
        let Some(op) = (if truth { Some(op) } else { invert_compare(op) }) else {
            return Ok(true);
        };
        self.assume_compare(arena, op, a, b, max_depth)
    }

    fn assume_compare(
        &mut self,
        arena: &ExprArena,
        op: CmpOp,
        left: ExprId,
        right: ExprId,
        max_depth: usize,
    ) -> Result<bool, ExprError> {
        if left == right || self.same_class(left, right) {
            return Ok(reflexive_truth(op));
        }

        match op {
            CmpOp::Eq => self.assume_equal(arena, left, right, max_depth),
            CmpOp::Ne => self.assume_not_equal(arena, left, right, max_depth),
            CmpOp::ULt | CmpOp::ULe | CmpOp::UGt | CmpOp::UGe => {
                self.assume_ordered(arena, op, left, right, false, max_depth)
            }
            CmpOp::SLt | CmpOp::SLe | CmpOp::SGt | CmpOp::SGe => {
                self.assume_ordered(arena, op, left, right, true, max_depth)
            }
            _ => Ok(true),
        }
    }

    fn assume_equal(
        &mut self,
        arena: &ExprArena,
        left: ExprId,
        right: ExprId,
        max_depth: usize,
    ) -> Result<bool, ExprError> {
        if let Some(result) = self.constrain_masked_equality(arena, left, right, true, max_depth)?
            && !result
        {
            return Ok(false);
        }
        if let Some(result) = self.constrain_masked_equality(arena, right, left, true, max_depth)?
            && !result
        {
            return Ok(false);
        }
        match (constant(arena, left)?, constant(arena, right)?) {
            (Some(left), Some(right)) => Ok(left == right),
            (Some(value), None) => self.bind_constant(arena, right, value, max_depth),
            (None, Some(value)) => self.bind_constant(arena, left, value, max_depth),
            (None, None) => self.union(arena, left, right, max_depth),
        }
    }

    fn assume_not_equal(
        &mut self,
        arena: &ExprArena,
        left: ExprId,
        right: ExprId,
        max_depth: usize,
    ) -> Result<bool, ExprError> {
        if let Some(result) =
            self.constrain_masked_equality(arena, left, right, false, max_depth)?
            && !result
        {
            return Ok(false);
        }
        if let Some(result) =
            self.constrain_masked_equality(arena, right, left, false, max_depth)?
            && !result
        {
            return Ok(false);
        }
        match (constant(arena, left)?, constant(arena, right)?) {
            (Some(left), Some(right)) => Ok(left != right),
            (Some(value), None) => self.exclude_constant(arena, right, value, max_depth),
            (None, Some(value)) => self.exclude_constant(arena, left, value, max_depth),
            (None, None) => self.exclude_pair(arena, left, right, max_depth),
        }
    }

    fn assume_ordered(
        &mut self,
        arena: &ExprArena,
        mut op: CmpOp,
        mut left: ExprId,
        mut right: ExprId,
        signed: bool,
        max_depth: usize,
    ) -> Result<bool, ExprError> {
        let mut left_constant = constant(arena, left)?;
        let mut right_constant = constant(arena, right)?;
        if left_constant.is_some() && right_constant.is_none() {
            let Some(swapped) = swapped_compare(op) else {
                return Ok(true);
            };
            op = swapped;
            std::mem::swap(&mut left, &mut right);
            std::mem::swap(&mut left_constant, &mut right_constant);
        }
        if let (Some(left), Some(right)) = (left_constant, right_constant) {
            return Ok(compare_truth(op, left, right));
        }
        if let Some(bound) = right_constant {
            self.ensure(arena, left, max_depth)?;
            let root = self.root(left);
            let facts = self.classes.get_mut(&root).expect("ensured class");
            return Ok(if signed {
                constrain_signed_compare(facts, op, bound)
            } else {
                constrain_unsigned_compare(facts, op, bound)
            });
        }

        // Relational propagation remains deliberately lightweight, but existing
        // interval endpoints can still prove a relation or its negation.
        self.ensure(arena, left, max_depth)?;
        self.ensure(arena, right, max_depth)?;
        let left = self.classes.get(&self.root(left)).expect("ensured class");
        let right = self.classes.get(&self.root(right)).expect("ensured class");
        Ok(if signed {
            interval_relation_signed(op, left, right).unwrap_or(true)
        } else {
            interval_relation_unsigned(op, left, right).unwrap_or(true)
        })
    }

    /// Recognize `(value & mask) == expected` (or `!=`) and transfer the mask
    /// bits to the underlying value. `None` means this is not that shape.
    fn constrain_masked_equality(
        &mut self,
        arena: &ExprArena,
        expression: ExprId,
        expected: ExprId,
        equal: bool,
        max_depth: usize,
    ) -> Result<Option<bool>, ExprError> {
        let Some(expected) = constant(arena, expected)? else {
            return Ok(None);
        };
        let ExprKind::Binary {
            op: BinOp::And,
            a,
            b,
        } = arena.kind(expression)?
        else {
            return Ok(None);
        };
        let (a, b) = (*a, *b);
        let (value, mask) = match (constant(arena, a)?, constant(arena, b)?) {
            (Some(mask), None) => (b, mask),
            (None, Some(mask)) => (a, mask),
            _ => return Ok(None),
        };
        let bits = arena.bits(value)?;
        let mask_limbs = limbs_array(mask.limbs(), bits);
        let expected_limbs = limbs_array(expected.limbs(), bits);
        if (0..limb_count(bits)).any(|index| expected_limbs[index] & !mask_limbs[index] != 0) {
            return Ok(Some(!equal));
        }

        self.ensure(arena, value, max_depth)?;
        let root = self.root(value);
        let facts = self.classes.get_mut(&root).expect("ensured class");
        if equal {
            let mut known = KnownBits::unknown();
            for index in 0..limb_count(bits) {
                known.one[index] = mask_limbs[index] & expected_limbs[index];
                known.zero[index] = mask_limbs[index] & !expected_limbs[index];
            }
            return Ok(Some(facts.constrain_known(known)));
        }

        let determined_equal = (0..limb_count(bits)).all(|index| {
            let selected = mask_limbs[index];
            let known = facts.known.zero[index] | facts.known.one[index];
            selected & !known == 0
                && facts.known.one[index] & selected == expected_limbs[index] & selected
        });
        Ok(determined_equal.then_some(false))
    }

    fn ensure(&mut self, arena: &ExprArena, id: ExprId, max_depth: usize) -> Result<(), ExprError> {
        if self.parent.contains_key(&id) {
            return Ok(());
        }
        let bits = arena.bits(id)?;
        let mut facts = ClassFacts::unknown(bits);
        apply_static_facts(arena, id, &mut facts, 0, max_depth)?;
        self.parent.insert(id, id);
        self.classes.insert(id, facts);
        Ok(())
    }

    fn root(&self, mut id: ExprId) -> ExprId {
        while let Some(parent) = self.parent.get(&id).copied() {
            if parent == id {
                break;
            }
            id = parent;
        }
        id
    }

    fn same_class(&self, left: ExprId, right: ExprId) -> bool {
        self.parent.contains_key(&left)
            && self.parent.contains_key(&right)
            && self.root(left) == self.root(right)
    }

    fn bind_constant(
        &mut self,
        arena: &ExprArena,
        id: ExprId,
        value: ExactBitVec,
        max_depth: usize,
    ) -> Result<bool, ExprError> {
        self.ensure(arena, id, max_depth)?;
        let root = self.root(id);
        Ok(self
            .classes
            .get_mut(&root)
            .expect("ensured class")
            .constrain_exact(value))
    }

    fn exclude_constant(
        &mut self,
        arena: &ExprArena,
        id: ExprId,
        value: ExactBitVec,
        max_depth: usize,
    ) -> Result<bool, ExprError> {
        self.ensure(arena, id, max_depth)?;
        let root = self.root(id);
        Ok(self
            .classes
            .get_mut(&root)
            .expect("ensured class")
            .exclude(value))
    }

    fn union(
        &mut self,
        arena: &ExprArena,
        left: ExprId,
        right: ExprId,
        max_depth: usize,
    ) -> Result<bool, ExprError> {
        self.ensure(arena, left, max_depth)?;
        self.ensure(arena, right, max_depth)?;
        let left_root = self.root(left);
        let right_root = self.root(right);
        if left_root == right_root {
            return Ok(true);
        }
        if self
            .disequal_pairs
            .contains(&ordered_pair(left_root, right_root))
        {
            return Ok(false);
        }
        let (keep, merge) = if left_root <= right_root {
            (left_root, right_root)
        } else {
            (right_root, left_root)
        };
        let other = self.classes.remove(&merge).expect("root owns facts");
        if !self
            .classes
            .get_mut(&keep)
            .expect("root owns facts")
            .merge(other)
        {
            return Ok(false);
        }
        self.parent.insert(merge, keep);

        let old_pairs = std::mem::take(&mut self.disequal_pairs);
        for (a, b) in old_pairs {
            let a = self.root(a);
            let b = self.root(b);
            if a == b {
                return Ok(false);
            }
            self.disequal_pairs.insert(ordered_pair(a, b));
        }
        Ok(true)
    }

    fn exclude_pair(
        &mut self,
        arena: &ExprArena,
        left: ExprId,
        right: ExprId,
        max_depth: usize,
    ) -> Result<bool, ExprError> {
        self.ensure(arena, left, max_depth)?;
        self.ensure(arena, right, max_depth)?;
        let left = self.root(left);
        let right = self.root(right);
        if left == right {
            return Ok(false);
        }
        self.disequal_pairs.insert(ordered_pair(left, right));
        Ok(true)
    }
}

fn apply_static_facts(
    arena: &ExprArena,
    id: ExprId,
    facts: &mut ClassFacts,
    depth: usize,
    max_depth: usize,
) -> Result<(), ExprError> {
    if depth > max_depth {
        return Err(ExprError::FeasibilityRecursionBudgetExceeded { limit: max_depth });
    }
    let bits = arena.bits(id)?;
    match arena.kind(id)? {
        ExprKind::Constant(limbs) => {
            let _ = facts.constrain_exact(exact(bits, limbs));
        }
        ExprKind::Choice(spec) => match spec.request.domain {
            ChoiceDomainRef::Any => {}
            ChoiceDomainRef::Masked {
                known_zero,
                known_one,
            } => {
                let known = KnownBits {
                    zero: limbs_array(known_zero, bits),
                    one: limbs_array(known_one, bits),
                };
                let _ = facts.constrain_known(known);
            }
            ChoiceDomainRef::UnsignedRange { min, max } => {
                let _ = facts.constrain_unsigned(Some(exact(bits, min)), Some(exact(bits, max)));
            }
            ChoiceDomainRef::Finite(values) => {
                let mut common_one = [u64::MAX; LIMBS];
                let mut common_zero = [u64::MAX; LIMBS];
                let mut minimum = all_ones(bits);
                let mut maximum = exact(bits, &[]);
                for alternative in values {
                    let value = exact(bits, alternative.limbs);
                    let limbs = limbs_array(value.limbs(), bits);
                    for index in 0..limb_count(bits) {
                        common_one[index] &= limbs[index];
                        common_zero[index] &= !limbs[index] & limb_mask(bits, index);
                    }
                    minimum = unsigned_min(minimum, value);
                    maximum = unsigned_max(maximum, value);
                }
                let _ = facts.constrain_known(KnownBits {
                    zero: common_zero,
                    one: common_one,
                });
                let _ = facts.constrain_unsigned(Some(minimum), Some(maximum));
            }
            _ => {}
        },
        _ => {
            if let Some(known) = static_known_bits(arena, id, depth + 1, max_depth)? {
                let _ = facts.constrain_known(known);
            }
        }
    }
    Ok(())
}

fn static_known_bits(
    arena: &ExprArena,
    id: ExprId,
    depth: usize,
    max_depth: usize,
) -> Result<Option<KnownBits>, ExprError> {
    if depth > max_depth {
        return Err(ExprError::FeasibilityRecursionBudgetExceeded { limit: max_depth });
    }
    if arena.may_be_invalid(id)? {
        return Ok(None);
    }
    let bits = arena.bits(id)?;
    Ok(match arena.kind(id)? {
        ExprKind::Constant(limbs) => Some(KnownBits::exact(bits, exact(bits, limbs))),
        ExprKind::Choice(spec) => match spec.request.domain {
            ChoiceDomainRef::Masked {
                known_zero,
                known_one,
            } => Some(KnownBits {
                zero: limbs_array(known_zero, bits),
                one: limbs_array(known_one, bits),
            }),
            ChoiceDomainRef::Finite(values) => {
                let mut one = [u64::MAX; LIMBS];
                let mut zero = [u64::MAX; LIMBS];
                for alternative in values {
                    let value = limbs_array(alternative.limbs, bits);
                    for index in 0..limb_count(bits) {
                        one[index] &= value[index];
                        zero[index] &= !value[index] & limb_mask(bits, index);
                    }
                }
                Some(KnownBits { zero, one })
            }
            _ => None,
        },
        ExprKind::Unary {
            op: UnOp::Not,
            value,
        } => static_known_bits(arena, *value, depth + 1, max_depth)?.map(|known| KnownBits {
            zero: known.one,
            one: known.zero,
        }),
        ExprKind::Binary { op, a, b } if matches!(op, BinOp::And | BinOp::Or | BinOp::Xor) => {
            let left = static_known_bits(arena, *a, depth + 1, max_depth)?;
            let right = static_known_bits(arena, *b, depth + 1, max_depth)?;
            match (left, right) {
                (Some(left), Some(right)) => {
                    let mut result = KnownBits::unknown();
                    for index in 0..limb_count(bits) {
                        match op {
                            BinOp::And => {
                                result.zero[index] = left.zero[index] | right.zero[index];
                                result.one[index] = left.one[index] & right.one[index];
                            }
                            BinOp::Or => {
                                result.zero[index] = left.zero[index] & right.zero[index];
                                result.one[index] = left.one[index] | right.one[index];
                            }
                            BinOp::Xor => {
                                result.zero[index] = (left.zero[index] & right.zero[index])
                                    | (left.one[index] & right.one[index]);
                                result.one[index] = (left.zero[index] & right.one[index])
                                    | (left.one[index] & right.zero[index]);
                            }
                            _ => unreachable!(),
                        }
                    }
                    Some(result)
                }
                _ => None,
            }
        }
        ExprKind::Zext { value } => {
            let source_bits = arena.bits(*value)?;
            static_known_bits(arena, *value, depth + 1, max_depth)?.map(|mut known| {
                set_known_zero_range(&mut known, source_bits, bits);
                known
            })
        }
        ExprKind::Trunc { value } => {
            static_known_bits(arena, *value, depth + 1, max_depth)?.map(|mut known| {
                normalize(&mut known.zero, bits);
                normalize(&mut known.one, bits);
                known
            })
        }
        ExprKind::Sext { value } => {
            let source_bits = arena.bits(*value)?;
            static_known_bits(arena, *value, depth + 1, max_depth)?.map(|mut known| {
                let (index, mask) = sign_bit(source_bits);
                if known.zero[index] & mask != 0 {
                    set_known_zero_range(&mut known, source_bits, bits);
                } else if known.one[index] & mask != 0 {
                    set_known_one_range(&mut known, source_bits, bits);
                }
                known
            })
        }
        _ => None,
    })
}

fn boolean_literal(arena: &ExprArena, mut condition: ExprId) -> Result<(ExprId, bool), ExprError> {
    let mut truth = true;
    while let ExprKind::Unary {
        op: UnOp::Not,
        value,
    } = arena.kind(condition)?
    {
        condition = *value;
        truth = !truth;
    }
    Ok((condition, truth))
}

fn constant(arena: &ExprArena, id: ExprId) -> Result<Option<ExactBitVec>, ExprError> {
    Ok(arena
        .constant_limbs(id)?
        .map(|limbs| exact(arena.bits(id).expect("validated ID"), limbs)))
}

fn invert_compare(op: CmpOp) -> Option<CmpOp> {
    Some(match op {
        CmpOp::Eq => CmpOp::Ne,
        CmpOp::Ne => CmpOp::Eq,
        CmpOp::ULt => CmpOp::UGe,
        CmpOp::ULe => CmpOp::UGt,
        CmpOp::UGt => CmpOp::ULe,
        CmpOp::UGe => CmpOp::ULt,
        CmpOp::SLt => CmpOp::SGe,
        CmpOp::SLe => CmpOp::SGt,
        CmpOp::SGt => CmpOp::SLe,
        CmpOp::SGe => CmpOp::SLt,
        _ => return None,
    })
}

fn reflexive_truth(op: CmpOp) -> bool {
    matches!(
        op,
        CmpOp::Eq | CmpOp::ULe | CmpOp::UGe | CmpOp::SLe | CmpOp::SGe
    )
}

fn compare_truth(op: CmpOp, left: ExactBitVec, right: ExactBitVec) -> bool {
    match op {
        CmpOp::Eq => left == right,
        CmpOp::Ne => left != right,
        CmpOp::ULt => cmp_unsigned(left, right).is_lt(),
        CmpOp::ULe => cmp_unsigned(left, right).is_le(),
        CmpOp::UGt => cmp_unsigned(left, right).is_gt(),
        CmpOp::UGe => cmp_unsigned(left, right).is_ge(),
        CmpOp::SLt => cmp_signed(left, right).is_lt(),
        CmpOp::SLe => cmp_signed(left, right).is_le(),
        CmpOp::SGt => cmp_signed(left, right).is_gt(),
        CmpOp::SGe => cmp_signed(left, right).is_ge(),
        _ => true,
    }
}

fn constrain_unsigned_compare(facts: &mut ClassFacts, op: CmpOp, bound: ExactBitVec) -> bool {
    match op {
        CmpOp::ULt => {
            decrement(bound).is_some_and(|upper| facts.constrain_unsigned(None, Some(upper)))
        }
        CmpOp::ULe => facts.constrain_unsigned(None, Some(bound)),
        CmpOp::UGt => {
            increment(bound).is_some_and(|lower| facts.constrain_unsigned(Some(lower), None))
        }
        CmpOp::UGe => facts.constrain_unsigned(Some(bound), None),
        _ => true,
    }
}

fn constrain_signed_compare(facts: &mut ClassFacts, op: CmpOp, bound: ExactBitVec) -> bool {
    match op {
        CmpOp::SLt => {
            signed_decrement(bound).is_some_and(|upper| facts.constrain_signed(None, Some(upper)))
        }
        CmpOp::SLe => facts.constrain_signed(None, Some(bound)),
        CmpOp::SGt => {
            signed_increment(bound).is_some_and(|lower| facts.constrain_signed(Some(lower), None))
        }
        CmpOp::SGe => facts.constrain_signed(Some(bound), None),
        _ => true,
    }
}

fn interval_relation_unsigned(op: CmpOp, left: &ClassFacts, right: &ClassFacts) -> Option<bool> {
    match op {
        CmpOp::ULt if cmp_unsigned(left.unsigned_max, right.unsigned_min).is_lt() => Some(true),
        CmpOp::ULt if cmp_unsigned(left.unsigned_min, right.unsigned_max).is_ge() => Some(false),
        CmpOp::ULe if cmp_unsigned(left.unsigned_max, right.unsigned_min).is_le() => Some(true),
        CmpOp::ULe if cmp_unsigned(left.unsigned_min, right.unsigned_max).is_gt() => Some(false),
        CmpOp::UGt if cmp_unsigned(left.unsigned_min, right.unsigned_max).is_gt() => Some(true),
        CmpOp::UGt if cmp_unsigned(left.unsigned_max, right.unsigned_min).is_le() => Some(false),
        CmpOp::UGe if cmp_unsigned(left.unsigned_min, right.unsigned_max).is_ge() => Some(true),
        CmpOp::UGe if cmp_unsigned(left.unsigned_max, right.unsigned_min).is_lt() => Some(false),
        _ => None,
    }
}

fn interval_relation_signed(op: CmpOp, left: &ClassFacts, right: &ClassFacts) -> Option<bool> {
    match op {
        CmpOp::SLt if cmp_signed(left.signed_max, right.signed_min).is_lt() => Some(true),
        CmpOp::SLt if cmp_signed(left.signed_min, right.signed_max).is_ge() => Some(false),
        CmpOp::SLe if cmp_signed(left.signed_max, right.signed_min).is_le() => Some(true),
        CmpOp::SLe if cmp_signed(left.signed_min, right.signed_max).is_gt() => Some(false),
        CmpOp::SGt if cmp_signed(left.signed_min, right.signed_max).is_gt() => Some(true),
        CmpOp::SGt if cmp_signed(left.signed_max, right.signed_min).is_le() => Some(false),
        CmpOp::SGe if cmp_signed(left.signed_min, right.signed_max).is_ge() => Some(true),
        CmpOp::SGe if cmp_signed(left.signed_max, right.signed_min).is_lt() => Some(false),
        _ => None,
    }
}

fn ordered_pair(left: ExprId, right: ExprId) -> (ExprId, ExprId) {
    if left <= right {
        (left, right)
    } else {
        (right, left)
    }
}

fn cmp_unsigned(left: ExactBitVec, right: ExactBitVec) -> Ordering {
    left.cmp_unsigned(right)
        .expect("feasibility compares same-width values")
}

fn cmp_signed(left: ExactBitVec, right: ExactBitVec) -> Ordering {
    left.cmp_signed(right)
        .expect("feasibility compares same-width values")
}

fn unsigned_min(left: ExactBitVec, right: ExactBitVec) -> ExactBitVec {
    if cmp_unsigned(left, right).is_le() {
        left
    } else {
        right
    }
}

fn unsigned_max(left: ExactBitVec, right: ExactBitVec) -> ExactBitVec {
    if cmp_unsigned(left, right).is_ge() {
        left
    } else {
        right
    }
}

fn signed_minimum(left: ExactBitVec, right: ExactBitVec) -> ExactBitVec {
    if cmp_signed(left, right).is_le() {
        left
    } else {
        right
    }
}

fn signed_maximum(left: ExactBitVec, right: ExactBitVec) -> ExactBitVec {
    if cmp_signed(left, right).is_ge() {
        left
    } else {
        right
    }
}

fn increment(value: ExactBitVec) -> Option<ExactBitVec> {
    if value == all_ones(value.bits()) {
        return None;
    }
    let mut limbs = limbs_array(value.limbs(), value.bits());
    for limb in &mut limbs[..limb_count(value.bits())] {
        let (next, carry) = limb.overflowing_add(1);
        *limb = next;
        if !carry {
            break;
        }
    }
    Some(exact(value.bits(), &limbs))
}

fn decrement(value: ExactBitVec) -> Option<ExactBitVec> {
    if value.is_zero() {
        return None;
    }
    let mut limbs = limbs_array(value.limbs(), value.bits());
    for limb in &mut limbs[..limb_count(value.bits())] {
        let (next, borrow) = limb.overflowing_sub(1);
        *limb = next;
        if !borrow {
            break;
        }
    }
    Some(exact(value.bits(), &limbs))
}

fn signed_increment(value: ExactBitVec) -> Option<ExactBitVec> {
    if value == signed_max(value.bits()) {
        None
    } else if value == all_ones(value.bits()) {
        Some(exact(value.bits(), &[]))
    } else {
        increment(value)
    }
}

fn signed_decrement(value: ExactBitVec) -> Option<ExactBitVec> {
    (value != signed_min(value.bits()))
        .then(|| decrement(value).unwrap_or_else(|| all_ones(value.bits())))
}

fn signed_min(bits: u16) -> ExactBitVec {
    let mut limbs = [0; LIMBS];
    let (index, mask) = sign_bit(bits);
    limbs[index] = mask;
    exact(bits, &limbs)
}

fn signed_max(bits: u16) -> ExactBitVec {
    let mut limbs = [u64::MAX; LIMBS];
    let (index, mask) = sign_bit(bits);
    limbs[index] &= !mask;
    exact(bits, &limbs)
}

fn sign_threshold(bits: u16) -> ExactBitVec {
    signed_min(bits)
}

fn sign_bit(bits: u16) -> (usize, u64) {
    (usize::from((bits - 1) / 64), 1_u64 << ((bits - 1) % 64))
}

fn all_ones(bits: u16) -> ExactBitVec {
    ExactBitVec::all_ones(bits).expect("expression widths are verified")
}

fn exact(bits: u16, limbs: &[u64]) -> ExactBitVec {
    ExactBitVec::new(bits, limbs).expect("expression widths are verified")
}

fn limb_count(bits: u16) -> usize {
    usize::from(bits).div_ceil(64)
}

fn limb_mask(bits: u16, index: usize) -> u64 {
    if index + 1 == limb_count(bits) && !bits.is_multiple_of(64) {
        (1_u64 << (bits % 64)) - 1
    } else {
        u64::MAX
    }
}

fn limbs_array(limbs: &[u64], bits: u16) -> [u64; LIMBS] {
    let mut result = [0; LIMBS];
    let copied = limbs.len().min(limb_count(bits));
    result[..copied].copy_from_slice(&limbs[..copied]);
    normalize(&mut result, bits);
    result
}

fn normalize(limbs: &mut [u64; LIMBS], bits: u16) {
    let count = limb_count(bits);
    limbs[count - 1] &= limb_mask(bits, count - 1);
    limbs[count..].fill(0);
}

fn set_known_zero_range(known: &mut KnownBits, start: u16, end: u16) {
    for bit in start..end {
        known.zero[usize::from(bit / 64)] |= 1_u64 << (bit % 64);
    }
}

fn set_known_one_range(known: &mut KnownBits, start: u16, end: u16) {
    for bit in start..end {
        known.one[usize::from(bit / 64)] |= 1_u64 << (bit % 64);
    }
}
