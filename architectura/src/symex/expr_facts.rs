//! Lazy, bounded facts for context-owned symbolic expressions.
//!
//! Facts are cached beside the query context rather than embedded in every
//! expression node. This keeps the hot arena compact while preserving exact
//! known-bit masks through the 512-bit fact representation. The full-width
//! query assembles known-bit masks directly from the logical shadow's limbs.
//!
//! The facts are bitwright's, over each expression's bitwright meaning (see `shadow.rs`):
//! known bits and an unsigned range, from transfer functions for every operator. Definedness
//! is refined too: an expression that may be invalid by construction is reported valid when
//! bitwright proves its invalidity guard false (a divisor known nonzero, a shift count known
//! in range). Budgets bound the traversal as before.

use std::fmt;
use std::sync::Arc;

use crate::simplify::{KnownBits, UnsignedRange};
use smallvec::SmallVec;

use crate::symex::{ExprArena, ExprError, ExprId, ExprView, SemanticOpId};

mod wide;
pub use wide::{ExprKnownBits, ExprValueDefinedness};

/// Facts derived for one immutable expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExprFacts {
    /// Bits proved zero or one.
    pub known: KnownBits,
    /// A full-width unsigned interval retaining cross-bit numeric bounds.
    pub unsigned_range: Option<UnsignedRange>,
    /// Whether the expression depends on a materialized architectural choice.
    pub contains_choice: bool,
    /// Whether some input can violate a partial-operation precondition.
    pub may_be_invalid: bool,
}

impl ExprFacts {
    /// Exact little-endian limbs on defined inputs when every bit is known.
    /// A constant value does not discharge `may_be_invalid`.
    pub fn constant_limbs(&self) -> Option<&[u64]> {
        self.known.constant_limbs()
    }

    /// Whether at least one bit is proved one.
    pub fn is_known_nonzero(&self) -> bool {
        self.known.is_known_nonzero()
    }
}

// This query covers bitwright's scalar widths. Retain its native facts per
// arena slot and materialize the wider public representation at API boundaries.
#[derive(Clone, Copy, Debug)]
struct CachedFacts {
    known: bitwright::KnownBits,
    unsigned_range: Option<bitwright::URange>,
    contains_choice: bool,
    may_be_invalid: bool,
}

impl CachedFacts {
    fn public_known(&self) -> KnownBits {
        crate::symex::semantic_ext::to_arch_known(&self.known).unwrap_or_else(|| {
            KnownBits::unknown(self.known.width().bits()).expect("expression widths are validated")
        })
    }

    fn public(&self) -> ExprFacts {
        ExprFacts {
            known: self.public_known(),
            unsigned_range: self.unsigned_range.as_ref().and_then(|u| {
                UnsignedRange::from_limbs(self.known.width().bits(), u.lo().limbs(), u.hi().limbs())
            }),
            contains_choice: self.contains_choice,
            may_be_invalid: self.may_be_invalid,
        }
    }
}

/// Resource rejected by a bounded expression-fact query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExprFactResource {
    Nodes,
    Work,
}

/// Failure to inspect or analyze an expression.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExprFactError {
    Expression(ExprError),
    LimitExceeded {
        resource: ExprFactResource,
        attempted: usize,
        limit: usize,
    },
}

impl fmt::Display for ExprFactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Expression(error) => error.fmt(formatter),
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "expression fact {resource:?} usage {attempted} exceeds limit {limit}"
            ),
        }
    }
}

impl std::error::Error for ExprFactError {}

impl From<ExprError> for ExprFactError {
    fn from(error: ExprError) -> Self {
        Self::Expression(error)
    }
}

/// Query-local fact cache for an append-only [`ExprArena`].
/// Switching arenas discards the previous arena's cached facts.
#[derive(Clone, Debug)]
pub struct ExprFactDb {
    owner: Option<Arc<()>>,
    cache: Vec<Option<CachedFacts>>,
    node_budget: usize,
    work_budget: usize,
    semantic_generation: Option<u64>,
    /// Per-query "scheduled" marks, kept across queries and stamped instead of cleared, so an
    /// incremental query does not allocate and zero one mark per arena node.
    scheduled: Vec<u32>,
    scheduled_stamp: u32,
}

impl Default for ExprFactDb {
    fn default() -> Self {
        Self::new(100_000)
    }
}

impl ExprFactDb {
    /// Create a cache with a hard traversal limit for one uncached query.
    pub fn new(max_nodes_per_query: usize) -> Self {
        Self::with_budgets(max_nodes_per_query, max_nodes_per_query.saturating_mul(2))
    }

    /// Create a cache with independent node-admission and traversal-work
    /// budgets for one uncached query.
    pub fn with_budgets(node_budget: usize, work_budget: usize) -> Self {
        Self {
            owner: None,
            cache: Vec::new(),
            node_budget,
            work_budget,
            semantic_generation: None,
            scheduled: Vec::new(),
            scheduled_stamp: 0,
        }
    }

    /// Number of cached expression records.
    pub fn len(&self) -> usize {
        self.cache.iter().filter(|entry| entry.is_some()).count()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.cache.iter().all(Option::is_none)
    }

    /// Drop all derived facts while leaving the owning expression arena intact.
    pub fn clear(&mut self) {
        self.cache.fill(None);
    }

    /// Derive fixed-width facts for `root` using an iterative post-order traversal.
    /// Use [`Self::known_bits`] for masks wider than 512 bits.
    pub fn facts(&mut self, arena: &ExprArena, root: ExprId) -> Result<ExprFacts, ExprFactError> {
        self.facts_with_semantics(arena, root, 0, |_, _, _, _| None)
    }

    /// Derive facts with a registry-supplied semantic projection transfer.
    pub fn facts_with_semantics<F>(
        &mut self,
        arena: &ExprArena,
        root: ExprId,
        semantic_generation: u64,
        mut semantic_transfer: F,
    ) -> Result<ExprFacts, ExprFactError>
    where
        F: FnMut(SemanticOpId, u16, u16, &[KnownBits]) -> Option<KnownBits>,
    {
        // ExprIds are local indices. Check ownership before even the first
        // cache hit, including when both registries use the same generation.
        let owner = arena.shadow.fact_owner();
        if self.semantic_generation != Some(semantic_generation)
            || self
                .owner
                .as_ref()
                .is_none_or(|old| !Arc::ptr_eq(old, owner))
        {
            self.clear();
            self.owner = Some(Arc::clone(owner));
            self.semantic_generation = Some(semantic_generation);
        }
        if let Some(facts) = cached(&self.cache, root) {
            return Ok(facts.public());
        }
        let bits = arena.bits(root)?;
        if bits > bitwright::Width::MAX_BITS {
            return Err(ExprError::UnsupportedWideOperation {
                operation: "known-bit query".into(),
                bits,
            }
            .into());
        }
        self.cache.resize(arena.len(), None);

        #[derive(Clone, Copy)]
        enum Frame {
            Enter(ExprId),
            Exit(ExprId),
        }

        let mut stack = vec![Frame::Enter(root)];
        let mut admitted = 0usize;
        let mut work = 0usize;
        self.scheduled.resize(arena.len(), 0);
        self.scheduled_stamp = self.scheduled_stamp.wrapping_add(1);
        if self.scheduled_stamp == 0 {
            self.scheduled.fill(0);
            self.scheduled_stamp = 1;
        }
        let stamp = self.scheduled_stamp;
        while let Some(frame) = stack.pop() {
            work = work.saturating_add(1);
            if work > self.work_budget {
                return Err(ExprFactError::LimitExceeded {
                    resource: ExprFactResource::Work,
                    attempted: work,
                    limit: self.work_budget,
                });
            }
            match frame {
                Frame::Enter(id) => {
                    if cached(&self.cache, id).is_some() {
                        continue;
                    }
                    if arena.bits(id)? > bitwright::Width::MAX_BITS {
                        continue;
                    }
                    let scheduled_entry = self
                        .scheduled
                        .get_mut(id.index())
                        .ok_or(ExprError::InvalidExpr { id })?;
                    if *scheduled_entry == stamp {
                        continue;
                    }
                    *scheduled_entry = stamp;
                    admitted = admitted.saturating_add(1);
                    if admitted > self.node_budget {
                        return Err(ExprFactError::LimitExceeded {
                            resource: ExprFactResource::Nodes,
                            attempted: admitted,
                            limit: self.node_budget,
                        });
                    }
                    let view = arena.view(id)?;
                    let children = children(view);
                    if children.is_empty() {
                        let facts = transfer(arena, id, view, &self.cache, &mut semantic_transfer)?;
                        self.cache[id.index()] = Some(facts);
                        continue;
                    }
                    stack.push(Frame::Exit(id));
                    for child in children.into_iter().rev() {
                        if cached(&self.cache, child).is_none() {
                            stack.push(Frame::Enter(child));
                        }
                    }
                }
                Frame::Exit(id) => {
                    let view = arena.view(id)?;
                    let facts = transfer(arena, id, view, &self.cache, &mut semantic_transfer)?;
                    self.cache[id.index()] = Some(facts);
                }
            }
        }

        cached(&self.cache, root)
            .map(CachedFacts::public)
            .ok_or(ExprFactError::Expression(ExprError::InvalidExpr {
                id: root,
            }))
    }
}

fn children(view: ExprView<'_>) -> SmallVec<[ExprId; 3]> {
    match view {
        ExprView::Constant(_) | ExprView::Symbol(_) | ExprView::Choice(_) => SmallVec::new(),
        ExprView::Unary { value, .. }
        | ExprView::Zext { value }
        | ExprView::Sext { value }
        | ExprView::Trunc { value } => SmallVec::from_slice(&[value]),
        ExprView::Binary { a, b, .. } | ExprView::Compare { a, b, .. } => {
            SmallVec::from_slice(&[a, b])
        }
        ExprView::Select {
            cond,
            if_true,
            if_false,
        } => SmallVec::from_slice(&[cond, if_true, if_false]),
        ExprView::SemanticProjection { args, .. } => SmallVec::from_slice(args),
    }
}

fn transfer<F>(
    arena: &ExprArena,
    id: ExprId,
    view: ExprView<'_>,
    cache: &[Option<CachedFacts>],
    semantic_transfer: &mut F,
) -> Result<CachedFacts, ExprFactError>
where
    F: FnMut(SemanticOpId, u16, u16, &[KnownBits]) -> Option<KnownBits>,
{
    let bits = arena.bits(id)?;
    let meaning = arena.meaning(id)?;
    let mut sh = arena.shadow.borrow_mut();
    let lift = |e: bitwright::Error| {
        ExprFactError::Expression(ExprError::Semantics {
            message: e.to_string(),
        })
    };
    // Definedness: the construction-time flag, unless bitwright proves the guard false.
    let (valid, never) = match meaning.invalid {
        None => (true, false),
        Some(g) => (
            sh.cx.prove(bitwright::Query::IsZero(g)).map_err(lift)? == bitwright::Truth::True,
            sh.cx.prove(bitwright::Query::IsNonZero(g)).map_err(lift)? == bitwright::Truth::True,
        ),
    };
    let may_be_invalid = arena.may_be_invalid(id)? && !valid;
    // The value's facts hold wherever it is defined; a node never defined has no value to
    // describe.
    let (known, unsigned_range) = if never {
        let width = bitwright::Width::new(bits).expect("facts were requested at a scalar width");
        (bitwright::KnownBits::unknown(width), None)
    } else {
        let value = meaning
            .value
            .scalar()
            .expect("facts were requested at a scalar width");
        let mut f = sh.cx.facts(value).map_err(lift)?;
        // An unmappable operation can still supply a known-bits transfer.
        // Never reuse one whose extension contract failed validation.
        if let ExprView::SemanticProjection {
            op, output, args, ..
        } = view
            && !sh.semantics.contains_key(&op)
            && !sh.rejected.contains(&op)
            && let Some(known_args) = args
                .iter()
                .map(|&a| cached(cache, a).map(CachedFacts::public_known))
                .collect::<Option<SmallVec<[KnownBits; 4]>>>()
            && let Some(kb) = semantic_transfer(op, bits, output, &known_args)
            && kb.width() == bits
            && let Some(kb) = crate::symex::semantic_ext::from_arch_known(&kb)
            && let Some(met) = f.meet(&bitwright::Facts::from_known(kb))
        {
            f = met;
        }
        (f.known(), Some(f.urange()))
    };
    Ok(CachedFacts {
        known,
        unsigned_range,
        contains_choice: arena.contains_choice(id)?,
        may_be_invalid,
    })
}

fn cached(cache: &[Option<CachedFacts>], id: ExprId) -> Option<&CachedFacts> {
    cache.get(id.index())?.as_ref()
}

#[cfg(test)]
mod tests {
    use architectura_core::{BinOp, CmpOp};

    use super::{ExprFactDb, ExprFactError, ExprFactResource, ExprValueDefinedness};
    use crate::symex::ExprArena;

    #[test]
    fn scalar_cache_slots_fit_four_512_bit_masks_and_metadata() {
        assert!(size_of::<Option<super::CachedFacts>>() <= 4 * (512 / 8) + 64);
    }

    #[test]
    fn switching_arenas_cannot_reuse_a_local_id_or_its_guard() {
        let mut a = ExprArena::default();
        let x = a.fresh_symbol(65).unwrap();
        let y = a.fresh_symbol(65).unwrap();
        let quotient = a.binary(BinOp::UDiv, x, y).unwrap();
        let mut b = ExprArena::default();
        let mut db = ExprFactDb::default();
        let first = db.facts(&a, quotient).unwrap();
        assert!(first.may_be_invalid);
        assert_eq!(first.known.width(), 65);
        assert!(db.clone().facts(&b, quotient).is_err());

        for value in 0..2 {
            b.imm(value, 13).unwrap();
        }
        let constant = b.imm(2, 13).unwrap();
        assert_eq!(constant, quotient);
        let second = db.facts(&b, constant).unwrap();
        assert!(!second.may_be_invalid);
        assert_eq!(second.known.width(), 13);
        assert_eq!(second.constant_limbs(), Some(&[2][..]));
        assert_eq!(db.facts(&a, quotient).unwrap(), first);
    }

    #[test]
    fn constant_on_defined_inputs_keeps_its_guard_across_queries() {
        use ExprValueDefinedness::{AlwaysDefined, MayBeInvalid, NeverDefined};
        let mut arena = ExprArena::default();
        let x = arena.fresh_symbol(13).unwrap();
        let y = arena.fresh_symbol(13).unwrap();
        let zero = arena.imm(0, 13).unwrap();
        let quotient = arena.binary(BinOp::UDiv, x, y).unwrap();
        let masked = arena.binary(BinOp::And, quotient, zero).unwrap();
        let invalid = arena.compare(CmpOp::Eq, y, zero).unwrap();
        let is_zero = arena.compare(CmpOp::Eq, masked, zero).unwrap();
        let db = ExprFactDb::default();
        for taken in [true, false, true] {
            let facts = db
                .known_bits_under(&arena, masked, invalid, taken)
                .unwrap()
                .unwrap();
            if taken {
                assert_eq!(facts.definedness, NeverDefined);
                assert_eq!(facts.constant_limbs(), None);
            } else {
                assert_eq!(facts.definedness, AlwaysDefined);
                assert_eq!(facts.constant_limbs(), Some(&[0][..]));
            }
            let base = db.known_bits(&arena, masked).unwrap();
            assert_eq!(base.definedness, MayBeInvalid);
            assert_eq!(base.constant_limbs(), Some(&[0][..]));
        }
        // A branch must be both defined and taken. Invalid inputs cannot
        // witness a counterexample to masked == 0.
        assert_eq!(
            db.known_bits_under(&arena, y, is_zero, false).unwrap(),
            None
        );
    }

    #[test]
    fn one_bit_sign_extension_under_alternating_guards_spans_native_limbs() {
        let mut arena = ExprArena::default();
        let sign = arena.fresh_symbol(1).unwrap();
        let signed = arena.sext(sign, 513).unwrap();
        let unsigned = arena.zext(sign, 513).unwrap();
        let db = ExprFactDb::default();
        for taken in [true, false, true] {
            let query = |root| {
                db.known_bits_under(&arena, root, sign, taken)
                    .unwrap()
                    .unwrap()
            };
            let mut expected = [if taken { u64::MAX } else { 0 }; 9];
            expected[8] &= 1;
            assert_eq!(query(signed).constant_limbs(), Some(&expected[..]));
            let mut expected = [0; 9];
            expected[0] = u64::from(taken);
            assert_eq!(query(unsigned).constant_limbs(), Some(&expected[..]));
        }
        assert_eq!(
            db.known_bits(&arena, signed).unwrap().constant_limbs(),
            None
        );
    }

    #[test]
    fn derives_wide_bitwise_facts_without_allocating_per_bit() {
        let mut arena = ExprArena::default();
        let value = arena.named_symbol("wide", 512).unwrap();
        let mut mask = [0u64; 8];
        mask[0] = 0xff;
        mask[7] = 1u64 << 63;
        let mask = arena.constant(&mask, 512).unwrap();
        let masked = arena.binary(BinOp::And, value, mask).unwrap();

        let facts = ExprFactDb::default().facts(&arena, masked).unwrap();
        assert_eq!(facts.known.width(), 512);
        assert_eq!(facts.known.known_zero_limb(0).unwrap() & !0xff, !0xff);
        assert_eq!(facts.known.known_zero_limb(7).unwrap(), !(1u64 << 63));
    }

    #[test]
    fn conflicting_known_bits_disprove_equality() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 64).unwrap();
        let one = arena.imm(1, 64).unwrap();
        let two = arena.imm(2, 64).unwrap();
        let a = arena.binary(BinOp::Or, x, one).unwrap();
        let b = arena.binary(BinOp::And, x, two).unwrap();
        let equal = arena.compare(CmpOp::Eq, a, b).unwrap();

        let facts = ExprFactDb::default().facts(&arena, equal).unwrap();
        assert_eq!(facts.constant_limbs(), Some(&[0][..]));
    }

    #[test]
    fn preserves_partial_operation_metadata() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let division = arena.binary(BinOp::UDiv, x, y).unwrap();
        let mut db = ExprFactDb::default();
        let facts = db.facts(&arena, division).unwrap();
        assert!(facts.may_be_invalid);

        let zero = arena.imm(0, 32).unwrap();
        let never = arena.binary(BinOp::UDiv, x, zero).unwrap();
        let facts = db.facts(&arena, never).unwrap();
        assert!(facts.may_be_invalid);
        assert_eq!(facts.known, super::KnownBits::unknown(32).unwrap());
        assert_eq!(facts.unsigned_range, None);
        assert_eq!(db.facts(&arena, never).unwrap(), facts);
    }

    #[test]
    fn independent_node_and_work_budgets_fail_closed() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 64).unwrap();
        let one = arena.imm(1, 64).unwrap();
        let sum = arena.binary(BinOp::Add, x, one).unwrap();

        let node_error = ExprFactDb::with_budgets(2, 100)
            .facts(&arena, sum)
            .unwrap_err();
        assert!(matches!(
            node_error,
            ExprFactError::LimitExceeded {
                resource: ExprFactResource::Nodes,
                ..
            }
        ));

        let work_error = ExprFactDb::with_budgets(100, 2)
            .facts(&arena, sum)
            .unwrap_err();
        assert!(matches!(
            work_error,
            ExprFactError::LimitExceeded {
                resource: ExprFactResource::Work,
                ..
            }
        ));
    }

    /// Random DAGs over every operator, at every assignment of two symbols of widths 1 to 4:
    /// the facts contain every defined value, know every bit the previous analysis knew, and an
    /// expression reported valid is valid at every assignment.
    #[test]
    fn facts_are_sound_and_at_least_as_precise_as_before() {
        use crate::symex::expr_facts_legacy::LegacyFactDb;
        use crate::symex::shadow::tests::{build, reference, Rng};
        use crate::symex::ExprId;
        use architectura_core::ExactBitVec;
        use std::collections::HashMap;
        let (mut sharper, mut refined) = (0u64, 0u64);
        for seed in 0..800u64 {
            let mut rng = Rng(0xfac7_5000 + seed);
            let bits = 1 + (seed % 4) as u16;
            let mut arena = ExprArena::default();
            let x = arena.named_symbol("x", bits).unwrap();
            let y = arena.named_symbol("y", bits).unwrap();
            build(&mut arena, &mut rng, &[x, y], bits, 4);
            let nodes: Vec<ExprId> = (0..arena.len() as u32).map(ExprId).collect();
            let mut db = ExprFactDb::default();
            let mut old = LegacyFactDb::default();
            let facts: Vec<_> = nodes
                .iter()
                .map(|&n| db.facts(&arena, n).unwrap())
                .collect();
            let before: Vec<_> = nodes
                .iter()
                .map(|&n| old.facts(&arena, n).unwrap())
                .collect();
            let (sx, sy) = (
                arena.symbol_id(x).unwrap().unwrap(),
                arena.symbol_id(y).unwrap().unwrap(),
            );
            let n = 1u64 << bits;
            let mut defined_everywhere = vec![true; nodes.len()];
            let mut defined_somewhere = vec![false; nodes.len()];
            for code in 0..n * n {
                let env: HashMap<crate::symex::SymbolId, ExactBitVec> = [
                    (sx, ExactBitVec::new(bits, &[code % n]).unwrap()),
                    (sy, ExactBitVec::new(bits, &[code / n]).unwrap()),
                ]
                .into_iter()
                .collect();
                let mut memo = HashMap::new();
                for (k, &node) in nodes.iter().enumerate() {
                    match reference(&arena, &env, node, &mut memo) {
                        Some(v) => {
                            defined_somewhere[k] = true;
                            let f = &facts[k];
                            let b = arena.bits(node).unwrap();
                            let l = v.limbs();
                            for (i, &limb) in l.iter().enumerate() {
                                let z = f.known.known_zero_limb(i).unwrap_or(0);
                                let o = f.known.known_one_limb(i).unwrap_or(0);
                                assert_eq!(limb & z, 0, "seed {seed}: {node:?} = {v:?}");
                                assert_eq!(!limb & o & mask(b, i), 0, "seed {seed}: {node:?}");
                            }
                            if let Some(r) = f.unsigned_range {
                                assert!(r.contains_limbs(l), "seed {seed}: {node:?} = {v:?}");
                            }
                        }
                        None => defined_everywhere[k] = false,
                    }
                }
            }
            for (k, &node) in nodes.iter().enumerate() {
                let (new, old) = (&facts[k], &before[k]);
                // Valid reported only where it is valid everywhere.
                if !new.may_be_invalid {
                    assert!(
                        defined_everywhere[k],
                        "seed {seed}: {node:?} reported valid"
                    );
                }
                assert!(
                    !new.may_be_invalid || old.may_be_invalid,
                    "seed {seed}: {node:?}"
                );
                refined += u64::from(old.may_be_invalid && !new.may_be_invalid);
                // Every bit known before is known now (with the same value), for expressions
                // that have a value somewhere (of one that never does, nothing is known).
                if !defined_somewhere[k] {
                    continue;
                }
                let b = arena.bits(node).unwrap();
                for i in 0..usize::from(b).div_ceil(64) {
                    let (oz, oo) = (
                        old.known.known_zero_limb(i).unwrap_or(0),
                        old.known.known_one_limb(i).unwrap_or(0),
                    );
                    let (nz, no) = (
                        new.known.known_zero_limb(i).unwrap_or(0),
                        new.known.known_one_limb(i).unwrap_or(0),
                    );
                    assert_eq!(oz & !nz, 0, "seed {seed}: {node:?} lost known zeros");
                    assert_eq!(oo & !no, 0, "seed {seed}: {node:?} lost known ones");
                    sharper += u64::from((nz | no) & !(oz | oo) != 0);
                }
            }
        }
        assert!(
            sharper > 500 && refined > 10,
            "sharper {sharper}, refined {refined}"
        );
    }

    fn mask(bits: u16, limb: usize) -> u64 {
        let rest = usize::from(bits).saturating_sub(limb * 64);
        if rest >= 64 {
            u64::MAX
        } else {
            (1u64 << rest) - 1
        }
    }
}
