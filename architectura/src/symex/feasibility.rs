//! Path feasibility: the conditions a path has assumed, as bitwright constraints.
//!
//! Each condition is translated into its bitwright meaning (see `shadow.rs`) and assumed true
//! in the path's constraint set, which propagates it (backwards to operands, between comparisons
//! of the same expressions, through equality classes) and reports a contradiction. A reported
//! contradiction is a proof that the path is infeasible; lack of one keeps the path. The domains
//! of materialized architectural choices are assumed as invariants.
//!
//! The set is shared between forks until one of them adds a condition, so cloning a path's state
//! is cheap.

use architectura_core::{BinOp, ChoiceDomainRef, CmpOp};
use bitwright::{Assumptions, BitVec, Facts, KnownBits, Query, SRange, Truth, URange, Width};

use crate::symex::{ExprArena, ExprError, ExprId};

/// The constraints of one path, cloned with it.
#[derive(Clone, Debug, Default)]
pub(crate) struct FeasibilityState {
    constraints: Assumptions,
    /// How many of the arena's choices (in materialization order) have their domains assumed.
    domains: usize,
}

fn lift(e: bitwright::Error) -> ExprError {
    ExprError::Semantics {
        message: e.to_string(),
    }
}

impl FeasibilityState {
    /// Refine the state with a one-bit condition. `false` is returned only for a
    /// proved contradiction; unsupported expression shapes remain feasible.
    pub(crate) fn assume(
        &mut self,
        arena: &mut ExprArena,
        condition: ExprId,
    ) -> Result<bool, ExprError> {
        if arena.bits(condition)? != 1 {
            return Err(ExprError::WidthMismatch {
                context: "path condition",
                expected: 1,
                actual: arena.bits(condition)?,
            });
        }
        if self.constraints.is_infeasible() {
            return Ok(false);
        }
        if arena.may_be_invalid(condition)? {
            // Do not use a possibly-invalid producer as proof about its inputs.
            return Ok(true);
        }
        self.assume_domains(arena)?;
        let value = arena
            .meaning(condition)?
            .value
            .scalar()
            .expect("a path condition is one bit");
        self.constraints
            .assume_true(&mut arena.shadow.borrow_mut().cx, value)
            .map_err(lift)?;
        Ok(!self.constraints.is_infeasible())
    }

    /// Whether the constraints decide `condition`: `Some(true)` when they imply it,
    /// `Some(false)` when they imply its negation, `None` when they do neither, for a condition
    /// that may be invalid, and on a path already proved infeasible (whose constraints imply
    /// anything).
    pub(crate) fn truth(
        &mut self,
        arena: &mut ExprArena,
        condition: ExprId,
    ) -> Result<Option<bool>, ExprError> {
        if arena.bits(condition)? != 1 {
            return Err(ExprError::WidthMismatch {
                context: "path condition",
                expected: 1,
                actual: arena.bits(condition)?,
            });
        }
        // Even a literal must not decide a branch on a contradictory path.
        if self.constraints.is_infeasible() {
            return Ok(None);
        }
        if let Some(value) = arena.constant_u64(condition)? {
            return Ok(Some(value != 0));
        }
        if arena.may_be_invalid(condition)? {
            return Ok(None);
        }
        self.assume_domains(arena)?;
        if self.constraints.is_infeasible() {
            return Ok(None);
        }
        let value = arena
            .meaning(condition)?
            .value
            .scalar()
            .expect("a path condition is one bit");
        let mut sh = arena.shadow.borrow_mut();
        for (query, answer) in [
            (Query::IsNonZero(value), true),
            (Query::IsZero(value), false),
        ] {
            if sh.cx.prove_with(query, &self.constraints).map_err(lift)? == Truth::True {
                return Ok(Some(answer));
            }
        }
        Ok(None)
    }

    /// Assumes the domains of the choices materialized since the last call.
    fn assume_domains(&mut self, arena: &mut ExprArena) -> Result<(), ExprError> {
        while self.domains < arena.choice_count() {
            let id = arena
                .choice_expr(architectura_core::ChoiceId(self.domains as u32))
                .ok_or(ExprError::IdSpaceExhausted)?;
            self.domains += 1;
            let Some(spec) = arena.choice_spec(id)? else {
                continue;
            };
            let bits = arena.bits(id)?;
            if bits > Width::MAX_BITS {
                if let Some(condition) = wide_domain(arena, id, bits, spec.request.domain)? {
                    let value = arena
                        .meaning(condition)?
                        .value
                        .scalar()
                        .expect("a choice condition is one bit");
                    self.constraints
                        .assume_true(&mut arena.shadow.borrow_mut().cx, value)
                        .map_err(lift)?;
                }
                continue;
            }
            let w = Width::new(bits).map_err(|_| ExprError::InvalidWidth { bits })?;
            let v = |limbs: &[u64]| BitVec::wrapping_from_limbs(w, limbs);
            let facts = match spec.request.domain {
                ChoiceDomainRef::Masked {
                    known_zero,
                    known_one,
                } => KnownBits::new(v(known_zero), v(known_one)).map(Facts::from_known),
                ChoiceDomainRef::UnsignedRange { min, max } => URange::new(v(min), v(max))
                    .and_then(|u| Facts::new(KnownBits::unknown(w), u, SRange::full(w))),
                ChoiceDomainRef::Finite(values) => values
                    .iter()
                    .map(|a| Facts::constant(&v(a.limbs)))
                    .reduce(|a, b| a.join(&b).unwrap_or(Facts::top(w))),
                _ => continue,
            };
            let value = arena
                .meaning(id)?
                .value
                .scalar()
                .expect("the choice fits in one limb");
            let mut sh = arena.shadow.borrow_mut();
            let cx = &mut sh.cx;
            match facts {
                Some(f) => {
                    self.constraints.assume(cx, value, f).map_err(lift)?;
                }
                // An empty domain: no value can be produced.
                None => {
                    let never = cx.constant(&BitVec::zero(Width::W1)).map_err(lift)?;
                    self.constraints.assume_true(cx, never).map_err(lift)?;
                }
            }
            if let ChoiceDomainRef::Finite(values) = spec.request.domain
                && values.len() > 1
            {
                // Exactly one of the values.
                let mut any = cx.constant(&BitVec::zero(Width::W1)).map_err(lift)?;
                for a in values {
                    let c = cx.constant(&v(a.limbs)).map_err(lift)?;
                    let eq = cx.eq(value, c).map_err(lift)?;
                    any = cx.or(any, eq).map_err(lift)?;
                }
                self.constraints.assume_true(cx, any).map_err(lift)?;
            }
        }
        Ok(())
    }
}

fn wide_domain(
    arena: &mut ExprArena,
    choice: ExprId,
    bits: u16,
    domain: ChoiceDomainRef<'_>,
) -> Result<Option<ExprId>, ExprError> {
    let condition = match domain {
        ChoiceDomainRef::Any => return Ok(None),
        ChoiceDomainRef::Masked {
            known_zero,
            known_one,
        } => {
            let zero = arena.constant(known_zero, bits)?;
            let one = arena.constant(known_one, bits)?;
            let mask = arena.binary(BinOp::Or, zero, one)?;
            let selected = arena.binary(BinOp::And, choice, mask)?;
            arena.compare(CmpOp::Eq, selected, one)?
        }
        ChoiceDomainRef::UnsignedRange { min, max } => {
            let min = arena.constant(min, bits)?;
            let max = arena.constant(max, bits)?;
            let above = arena.compare(CmpOp::UGe, choice, min)?;
            let below = arena.compare(CmpOp::ULe, choice, max)?;
            arena.binary(BinOp::And, above, below)?
        }
        ChoiceDomainRef::Finite(values) => {
            let mut any = arena.zero(1)?;
            for value in values {
                let expected = arena.constant(value.limbs, bits)?;
                let equal = arena.compare(CmpOp::Eq, choice, expected)?;
                any = arena.binary(BinOp::Or, any, equal)?;
            }
            any
        }
        _ => return Ok(None),
    };
    Ok(Some(condition))
}

#[cfg(test)]
mod tests {
    use architectura_core::{
        BinOp, ChoiceDomain, ChoiceKind, ChoiceScope, ChoiceTemplate, CmpOp, UnOp,
    };

    use super::*;
    use std::collections::HashMap;

    fn assume(state: &mut FeasibilityState, arena: &mut ExprArena, condition: ExprId) -> bool {
        state.assume(arena, condition).unwrap()
    }

    #[test]
    fn equality_and_disequality_classes_prove_contradictions() {
        let mut arena = ExprArena::default();
        let x = arena.fresh_symbol(8).unwrap();
        let y = arena.fresh_symbol(8).unwrap();
        let equal = arena.compare(CmpOp::Eq, x, y).unwrap();
        let different = arena.compare(CmpOp::Ne, x, y).unwrap();
        let mut state = FeasibilityState::default();
        assert!(assume(&mut state, &mut arena, equal));
        assert!(!assume(&mut state, &mut arena, different));
    }

    #[test]
    fn contradictory_fork_cannot_decide_a_literal_or_revive_on_a_partial_guard() {
        let mut arena = ExprArena::default();
        let x = arena.fresh_symbol(1).unwrap();
        let opposite = arena.unary(UnOp::Not, x).unwrap();
        let one = arena.imm(1, 1).unwrap();
        let partial = arena.binary(BinOp::UDiv, one, x).unwrap();
        let mut parent = FeasibilityState::default();
        let mut child = parent.clone();
        assert!(assume(&mut child, &mut arena, x));
        assert!(!assume(&mut child, &mut arena, opposite));
        assert_eq!(child.truth(&mut arena, one).unwrap(), None);
        assert!(!assume(&mut child, &mut arena, partial));
        assert_eq!(parent.truth(&mut arena, x).unwrap(), None);
        assert_eq!(parent.truth(&mut arena, one).unwrap(), Some(true));
        assert!(assume(&mut parent, &mut arena, opposite));
        assert_eq!(parent.truth(&mut arena, x).unwrap(), Some(false));
    }

    #[test]
    fn masked_known_bits_prune_a_conflicting_mutation_guard() {
        let mut arena = ExprArena::default();
        let x = arena.fresh_symbol(32).unwrap();
        let mask = arena.constant(&[0xff], 32).unwrap();
        let low = arena.binop(BinOp::And, x, mask, 32).unwrap();
        let a5 = arena.constant(&[0xa5], 32).unwrap();
        let first = arena.compare(CmpOp::Eq, low, a5).unwrap();
        let bit = arena.constant(&[1], 32).unwrap();
        let lsb = arena.binop(BinOp::And, x, bit, 32).unwrap();
        let zero = arena.constant(&[], 32).unwrap();
        let conflicting = arena.compare(CmpOp::Eq, lsb, zero).unwrap();

        let mut state = FeasibilityState::default();
        assert!(assume(&mut state, &mut arena, first));
        assert!(!assume(&mut state, &mut arena, conflicting));
    }

    #[test]
    fn unsigned_and_signed_intervals_prune_disjoint_guards() {
        let mut arena = ExprArena::default();
        let x = arena.fresh_symbol(8).unwrap();
        let ten = arena.constant(&[10], 8).unwrap();
        let twenty = arena.constant(&[20], 8).unwrap();
        let below_ten = arena.compare(CmpOp::ULt, x, ten).unwrap();
        let above_twenty = arena.compare(CmpOp::UGt, x, twenty).unwrap();
        let mut unsigned = FeasibilityState::default();
        assert!(assume(&mut unsigned, &mut arena, below_ten));
        assert!(!assume(&mut unsigned, &mut arena, above_twenty));

        let minus_ten = arena.constant(&[0xf6], 8).unwrap();
        let plus_ten = arena.constant(&[10], 8).unwrap();
        let negative = arena.compare(CmpOp::SLe, x, minus_ten).unwrap();
        let positive = arena.compare(CmpOp::SGe, x, plus_ten).unwrap();
        let mut signed = FeasibilityState::default();
        assert!(assume(&mut signed, &mut arena, negative));
        assert!(!assume(&mut signed, &mut arena, positive));
    }

    /// The constraints decide a condition they imply either way, and nothing else.
    #[test]
    fn implied_conditions_are_decided() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 32).unwrap();
        let bound = |arena: &mut ExprArena, v| arena.imm(v, 32).unwrap();
        let (sixteen, eight, thirty_two) = (
            bound(&mut arena, 16),
            bound(&mut arena, 8),
            bound(&mut arena, 32),
        );
        let below = arena.compare(CmpOp::ULt, x, sixteen).unwrap();
        let mut state = FeasibilityState::default();
        assert_eq!(state.truth(&mut arena, below).unwrap(), None);
        assert!(assume(&mut state, &mut arena, below));
        assert_eq!(state.truth(&mut arena, below).unwrap(), Some(true));
        let far = arena.compare(CmpOp::UGe, x, thirty_two).unwrap();
        assert_eq!(state.truth(&mut arena, far).unwrap(), Some(false));
        let under_eight = arena.compare(CmpOp::ULt, x, eight).unwrap();
        assert_eq!(state.truth(&mut arena, under_eight).unwrap(), None);
        // A condition that may be invalid is never decided.
        let quotient = arena.binary(BinOp::UDiv, x, eight).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let partial = arena.binary(BinOp::UDiv, x, y).unwrap();
        let small = arena.compare(CmpOp::ULt, quotient, sixteen).unwrap();
        assert_eq!(state.truth(&mut arena, small).unwrap(), Some(true));
        let risky = arena.compare(CmpOp::ULe, partial, x).unwrap();
        assert!(arena.may_be_invalid(risky).unwrap());
        assert_eq!(state.truth(&mut arena, risky).unwrap(), None);
    }

    #[test]
    fn choice_domains_seed_known_bits_and_ranges() {
        static ZERO: [u64; 1] = [0xf0];
        static ONE: [u64; 1] = [0x05];
        let mut arena = ExprArena::default();
        let choice = arena
            .choice(
                ChoiceTemplate::new(
                    ChoiceKind::Unspecified,
                    ChoiceScope::ProducedValue,
                    None,
                    ChoiceDomain::Masked {
                        known_zero: &ZERO,
                        known_one: &ONE,
                    },
                )
                .resolve(8),
            )
            .unwrap();
        let mask = arena.constant(&[0x0f], 8).unwrap();
        let low = arena.binop(BinOp::And, choice, mask, 8).unwrap();
        let four = arena.constant(&[4], 8).unwrap();
        let impossible = arena.compare(CmpOp::Eq, low, four).unwrap();
        assert!(!assume(
            &mut FeasibilityState::default(),
            &mut arena,
            impossible
        ));
    }

    #[test]
    fn wide_intervals_do_not_truncate_to_host_integers() {
        let mut arena = ExprArena::default();
        let x = arena.fresh_symbol(256).unwrap();
        let lower = arena.constant(&[0, 0, 1, 0], 256).unwrap();
        let upper = arena.constant(&[u64::MAX, u64::MAX, 0, 0], 256).unwrap();
        let at_least = arena.compare(CmpOp::UGe, x, lower).unwrap();
        let at_most = arena.compare(CmpOp::ULe, x, upper).unwrap();
        let mut state = FeasibilityState::default();
        assert!(assume(&mut state, &mut arena, at_least));
        assert!(!assume(&mut state, &mut arena, at_most));
    }

    #[test]
    fn every_small_constant_comparison_accepts_exactly_its_concrete_values() {
        let operations = [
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
        ];
        for bits in 1..=8 {
            let limit = 1_u16 << bits;
            let mut arena = ExprArena::default();
            let value = arena.fresh_symbol(bits).unwrap();
            for op in operations {
                for bound in 0..limit {
                    let bound_expr = arena.constant(&[u64::from(bound)], bits).unwrap();
                    let condition = arena.compare(op, value, bound_expr).unwrap();
                    let mut constrained = FeasibilityState::default();
                    let condition_feasible = assume(&mut constrained, &mut arena, condition);
                    let mut any_concrete = false;
                    for concrete in 0..limit {
                        let concrete_expr = arena.constant(&[u64::from(concrete)], bits).unwrap();
                        let equal = arena.compare(CmpOp::Eq, value, concrete_expr).unwrap();
                        let expected = concrete_comparison(op, concrete, bound, bits);
                        any_concrete |= expected;
                        let feasible = condition_feasible
                            && assume(&mut constrained.clone(), &mut arena, equal);
                        assert_eq!(
                            feasible, expected,
                            "{op:?} mismatch at width {bits}: value={concrete:#x}, bound={bound:#x}"
                        );
                    }
                    assert_eq!(condition_feasible, any_concrete);
                }
            }
        }
    }

    fn concrete_comparison(op: CmpOp, left: u16, right: u16, bits: u16) -> bool {
        let signed = |value: u16| {
            let sign = 1_u16 << (bits - 1);
            if value & sign == 0 {
                i32::from(value)
            } else {
                i32::from(value) - (1_i32 << bits)
            }
        };
        match op {
            CmpOp::Eq => left == right,
            CmpOp::Ne => left != right,
            CmpOp::ULt => left < right,
            CmpOp::ULe => left <= right,
            CmpOp::UGt => left > right,
            CmpOp::UGe => left >= right,
            CmpOp::SLt => signed(left) < signed(right),
            CmpOp::SLe => signed(left) <= signed(right),
            CmpOp::SGt => signed(left) > signed(right),
            CmpOp::SGe => signed(left) >= signed(right),
            _ => true,
        }
    }

    /// A random 1-bit condition over `syms`: a comparison of random expressions (or of a masked
    /// expression against a constant), possibly negated.
    fn condition(
        arena: &mut ExprArena,
        rng: &mut crate::symex::shadow::tests::Rng,
        syms: &[ExprId],
        bits: u16,
    ) -> ExprId {
        use crate::symex::shadow::tests::build;
        const OPS: [CmpOp; 10] = [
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
        ];
        let op = OPS[rng.below(10) as usize];
        let mask = (1u64 << bits) - 1;
        let c = match rng.below(4) {
            0 => {
                let x = build(arena, rng, syms, bits, 1);
                let m = arena.constant(&[rng.next() & mask], bits).unwrap();
                let k = arena.constant(&[rng.next() & mask], bits).unwrap();
                let xm = arena.binop(BinOp::And, x, m, bits).unwrap();
                arena
                    .compare(
                        if rng.below(2) == 0 {
                            CmpOp::Eq
                        } else {
                            CmpOp::Ne
                        },
                        xm,
                        k,
                    )
                    .unwrap()
            }
            1 => {
                let x = build(arena, rng, syms, bits, 2);
                let k = arena.constant(&[rng.next() & mask], bits).unwrap();
                arena.compare(op, x, k).unwrap()
            }
            _ => {
                let x = build(arena, rng, syms, bits, 1);
                let y = build(arena, rng, syms, bits, 1);
                arena.compare(op, x, y).unwrap()
            }
        };
        if arena.bits(c).unwrap() == 1 && rng.below(3) == 0 {
            arena.unop(UnOp::Not, c, 1).unwrap()
        } else {
            c
        }
    }

    /// Random condition sequences over three symbols of up to 3 bits: the bitwright domain
    /// prunes every path the previous domain pruned, no later, and every path it prunes has no
    /// satisfying assignment.
    #[test]
    fn prunes_everything_the_previous_domain_pruned_and_nothing_feasible() {
        use crate::symex::feasibility_legacy::LegacyFeasibility;
        use crate::symex::shadow::tests::{reference, Rng};
        use architectura_core::ExactBitVec;
        let (mut both, mut only_new, mut sequences) = (0, 0, 0);
        for seed in 0..3000u64 {
            let mut rng = Rng(0xfea5_0000 + seed);
            let bits = if seed % 2 == 1 {
                3 + (seed % 3) as u16
            } else {
                1 + (seed % 3) as u16
            };
            let mut arena = ExprArena::default();
            let syms: Vec<ExprId> = (0..3)
                .map(|k| arena.named_symbol(format!("s{k}"), bits).unwrap())
                .collect();
            // Half the sequences compare symbols directly (equality chains, orderings), the
            // shapes equality classes and assumed orderings are for; they are wider, so facts
            // alone rarely pin the values.
            let direct = seed % 2 == 1;
            let conds: Vec<ExprId> = (0..1 + rng.below(if direct { 6 } else { 5 }))
                .map(|_| {
                    if direct {
                        const OPS: [CmpOp; 6] = [
                            CmpOp::Eq,
                            CmpOp::Ne,
                            CmpOp::ULt,
                            CmpOp::ULe,
                            CmpOp::SLt,
                            CmpOp::SGe,
                        ];
                        let (i, j) = (rng.below(3) as usize, rng.below(3) as usize);
                        let n = if rng.below(2) == 0 { 2 } else { 6 };
                        let op = OPS[rng.below(n) as usize];
                        arena.compare(op, syms[i], syms[j]).unwrap()
                    } else {
                        condition(&mut arena, &mut rng, &syms, bits)
                    }
                })
                .collect();
            sequences += 1;
            let (mut old, mut new) = (LegacyFeasibility::default(), FeasibilityState::default());
            let (mut old_at, mut new_at) = (None, None);
            for (i, &c) in conds.iter().enumerate() {
                if old_at.is_none() && !old.assume(&arena, c).unwrap() {
                    old_at = Some(i);
                }
                if new_at.is_none() && !new.assume(&mut arena, c).unwrap() {
                    new_at = Some(i);
                }
            }
            if let Some(o) = old_at {
                let n =
                    new_at.unwrap_or_else(|| panic!("seed {seed}: pruned at {o} before, kept now"));
                assert!(n <= o, "seed {seed}: pruned at {o} before, at {n} now");
            }
            let Some(n) = new_at else {
                continue;
            };
            if old_at.is_some() {
                both += 1;
            } else {
                only_new += 1;
            }
            // No assignment satisfies the first n + 1 conditions (strictly: an invalid condition
            // is not assumed, so it does not constrain).
            let ids: Vec<crate::symex::SymbolId> = syms
                .iter()
                .map(|&s| arena.symbol_id(s).unwrap().unwrap())
                .collect();
            let n_vals = 1u64 << bits;
            for code in 0..n_vals.pow(3) {
                let env: HashMap<crate::symex::SymbolId, ExactBitVec> = ids
                    .iter()
                    .enumerate()
                    .map(|(k, &id)| {
                        let v = (code / n_vals.pow(k as u32)) % n_vals;
                        (id, ExactBitVec::new(bits, &[v]).unwrap())
                    })
                    .collect();
                let mut memo = HashMap::new();
                let all = conds[..=n].iter().all(|&c| {
                    arena.may_be_invalid(c).unwrap()
                        || reference(&arena, &env, c, &mut memo).is_some_and(|v| !v.is_zero())
                });
                assert!(
                    !all,
                    "seed {seed}: pruned at {n}, but {env:?} satisfies every condition"
                );
            }
        }
        assert!(
            both > 200 && only_new > 50,
            "{sequences} sequences: both {both}, only new {only_new}"
        );
    }
}
