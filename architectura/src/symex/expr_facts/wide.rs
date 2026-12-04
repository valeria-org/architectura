use std::collections::HashSet;

use bitwright::{Assumptions, Query, Truth};
use smallvec::SmallVec;

use super::{children, ExprFactDb, ExprFactError, ExprFactResource};
use crate::symex::shadow::lift;
use crate::symex::{ExprArena, ExprError, ExprId};

/// What the fact analysis establishes about evaluation in the query domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExprValueDefinedness {
    AlwaysDefined,
    MayBeInvalid,
    NeverDefined,
}

/// Full-width bit masks and definedness for a symbolic value.
///
/// Every set bit is known to have the indicated value wherever the expression
/// is defined. The little-endian masks cover the entire logical width, with
/// padding bits always clear. A bit clear in both masks is unknown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExprKnownBits {
    width: u16,
    zero: Box<[u64]>,
    one: Box<[u64]>,
    /// Validity before restricting the masks to defined evaluations.
    pub definedness: ExprValueDefinedness,
    /// Whether the value expression depends on a materialized choice.
    pub contains_choice: bool,
}

impl ExprKnownBits {
    pub const fn width(&self) -> u16 {
        self.width
    }

    pub fn known_zero_limbs(&self) -> &[u64] {
        &self.zero
    }

    pub fn known_one_limbs(&self) -> &[u64] {
        &self.one
    }

    /// Exact little-endian value when every in-width bit is known.
    pub fn constant_limbs(&self) -> Option<&[u64]> {
        let known_bits: u32 = self
            .zero
            .iter()
            .zip(&self.one)
            .map(|(zero, one)| (zero | one).count_ones())
            .sum();
        (known_bits == u32::from(self.width)).then_some(&self.one)
    }

    fn unknown(width: u16, definedness: ExprValueDefinedness, contains_choice: bool) -> Self {
        let limbs = usize::from(width).div_ceil(64);
        Self {
            width,
            zero: vec![0; limbs].into_boxed_slice(),
            one: vec![0; limbs].into_boxed_slice(),
            definedness,
            contains_choice,
        }
    }
}

impl ExprFactDb {
    /// Derive known bits through the full symbolic expression width.
    ///
    /// Partial expressions are analyzed on their defined inputs. Query
    /// limits bound logical DAG admission and the shadow bounds each limb's
    /// inference. Some mathematically fixed bits may remain unknown.
    pub fn known_bits(
        &self,
        arena: &ExprArena,
        root: ExprId,
    ) -> Result<ExprKnownBits, ExprFactError> {
        Ok(self
            .query_known_bits(arena, root, None)?
            .expect("unguarded query"))
    }

    /// Derive known bits while a one-bit condition is defined and equals `taken`.
    ///
    /// Returns `None` if the condition is proved infeasible. A never-defined
    /// root has empty masks. Guarded facts are scoped to this query.
    pub fn known_bits_under(
        &self,
        arena: &ExprArena,
        root: ExprId,
        condition: ExprId,
        taken: bool,
    ) -> Result<Option<ExprKnownBits>, ExprFactError> {
        let bits = arena.bits(condition)?;
        if bits != 1 {
            return Err(ExprError::WidthMismatch {
                context: "known-bit query condition",
                expected: 1,
                actual: bits,
            }
            .into());
        }
        self.query_known_bits(arena, root, Some((condition, taken)))
    }

    fn query_known_bits(
        &self,
        arena: &ExprArena,
        root: ExprId,
        guard: Option<(ExprId, bool)>,
    ) -> Result<Option<ExprKnownBits>, ExprFactError> {
        self.admit_known_bit_query(arena, root, guard.map(|(condition, _)| condition))?;
        let guard = guard
            .map(|(id, taken)| Ok::<_, ExprError>((arena.meaning(id)?, taken)))
            .transpose()?;
        let meaning = arena.meaning(root)?;
        let bits = arena.bits(root)?;
        let contains_choice = arena.contains_choice(root)?;
        let mut shadow = arena.shadow.borrow_mut();
        let cx = &mut shadow.cx;

        let mut assumptions = Assumptions::default();
        let mut contextual = guard.is_some();
        if let Some((condition, taken)) = guard {
            if let Some(invalid) = condition.invalid {
                assumptions.assume_false(cx, invalid).map_err(lift)?;
            }
            let value = condition
                .value
                .scalar()
                .expect("query condition is one bit");
            if taken {
                assumptions.assume_true(cx, value).map_err(lift)?;
            } else {
                assumptions.assume_false(cx, value).map_err(lift)?;
            }
            if assumptions.is_infeasible() {
                return Ok(None);
            }
        }

        use ExprValueDefinedness::{AlwaysDefined, MayBeInvalid, NeverDefined};
        let no_value = || Some(ExprKnownBits::unknown(bits, NeverDefined, contains_choice));
        let mut definedness = AlwaysDefined;
        if let Some(invalid) = meaning.invalid {
            if cx
                .prove_with(Query::IsNonZero(invalid), &assumptions)
                .map_err(lift)?
                == Truth::True
            {
                return Ok(no_value());
            }
            if cx
                .prove_with(Query::IsZero(invalid), &assumptions)
                .map_err(lift)?
                != Truth::True
            {
                definedness = MayBeInvalid;
                contextual = true;
                assumptions.assume_false(cx, invalid).map_err(lift)?;
                if assumptions.is_infeasible() {
                    return Ok(no_value());
                }
            }
        }

        let mut result = ExprKnownBits::unknown(bits, definedness, contains_choice);
        let mut offset = 0;
        for &limb in meaning.value.limbs() {
            let facts = if contextual {
                let Some(facts) = cx.facts_with(limb, &assumptions).map_err(lift)? else {
                    return Ok(no_value());
                };
                facts
            } else {
                cx.facts(limb).map_err(lift)?
            };
            let known = facts.known();
            let zero = known.known_zero();
            let one = known.known_one();
            let end = offset + zero.limbs().len();
            result.zero[offset..end].copy_from_slice(zero.limbs());
            result.one[offset..end].copy_from_slice(one.limbs());
            offset = end;
        }
        debug_assert_eq!(offset, result.zero.len());
        Ok(Some(result))
    }

    fn admit_known_bit_query(
        &self,
        arena: &ExprArena,
        root: ExprId,
        guard: Option<ExprId>,
    ) -> Result<(), ExprFactError> {
        let mut pending = SmallVec::<[ExprId; 8]>::from_iter(std::iter::once(root).chain(guard));
        let mut seen = HashSet::new();
        let mut work = 0usize;
        while let Some(expression) = pending.pop() {
            work = work.saturating_add(1);
            check_limit(work, self.work_budget, ExprFactResource::Work)?;
            if seen.insert(expression) {
                check_limit(seen.len(), self.node_budget, ExprFactResource::Nodes)?;
                pending.extend(children(arena.view(expression)?));
            }
        }
        Ok(())
    }
}

fn check_limit(
    attempted: usize,
    limit: usize,
    resource: ExprFactResource,
) -> Result<(), ExprFactError> {
    if attempted > limit {
        return Err(ExprFactError::LimitExceeded {
            resource,
            attempted,
            limit,
        });
    }
    Ok(())
}
