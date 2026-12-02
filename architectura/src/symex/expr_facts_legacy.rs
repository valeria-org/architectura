//! The previous expression-fact analysis, kept only as a test oracle: the bitwright-backed
//! facts in `expr_facts.rs` must know every bit this one knew (`expr_facts::tests`).
//!
//! Lazy, bounded facts for context-owned symbolic expressions.
//!
//! Facts are cached beside the query context rather than embedded in every
//! expression node. This keeps the hot arena compact while preserving exact
//! known-bit masks through Architectura's full 512-bit value domain.

use crate::simplify::KnownBits;
use architectura_core::{BinOp, CmpOp, UnOp};
use smallvec::SmallVec;

use crate::symex::expr_facts::{ExprFactError, ExprFactResource};
use crate::symex::{ExprArena, ExprError, ExprId, ExprView, SemanticOpId};

/// What the previous analysis knew about one expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExprFacts {
    pub(crate) known: KnownBits,
    pub(crate) contains_choice: bool,
    pub(crate) may_be_invalid: bool,
}

/// Query-local fact cache for an append-only [`ExprArena`].
#[derive(Clone, Debug)]
pub(crate) struct LegacyFactDb {
    cache: Vec<Option<ExprFacts>>,
    node_budget: usize,
    work_budget: usize,
    semantic_generation: Option<u64>,
}

impl Default for LegacyFactDb {
    fn default() -> Self {
        Self::new(100_000)
    }
}

#[allow(dead_code)]
impl LegacyFactDb {
    /// Create a cache with a hard traversal limit for one uncached query.
    pub fn new(max_nodes_per_query: usize) -> Self {
        Self::with_budgets(max_nodes_per_query, max_nodes_per_query.saturating_mul(2))
    }

    /// Create a cache with independent node-admission and traversal-work
    /// budgets for one uncached query.
    pub fn with_budgets(node_budget: usize, work_budget: usize) -> Self {
        Self {
            cache: Vec::new(),
            node_budget,
            work_budget,
            semantic_generation: None,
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

    /// Derive facts for `root` using an iterative post-order traversal.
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
        if self.semantic_generation != Some(semantic_generation) {
            self.clear();
            self.semantic_generation = Some(semantic_generation);
        }
        if let Some(facts) = cached(&self.cache, root) {
            return Ok(facts);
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
        let mut scheduled = vec![false; arena.len()];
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
                    let scheduled_entry = scheduled
                        .get_mut(id.index())
                        .ok_or(ExprError::InvalidExpr { id })?;
                    if *scheduled_entry {
                        continue;
                    }
                    *scheduled_entry = true;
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

        cached(&self.cache, root).ok_or(ExprFactError::Expression(ExprError::InvalidExpr {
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
    cache: &[Option<ExprFacts>],
    semantic_transfer: &mut F,
) -> Result<ExprFacts, ExprFactError>
where
    F: FnMut(SemanticOpId, u16, u16, &[KnownBits]) -> Option<KnownBits>,
{
    let bits = arena.bits(id)?;
    let unknown = || KnownBits::unknown(bits).expect("expression widths are validated");
    let known = match view {
        ExprView::Constant(limbs) => {
            KnownBits::constant(bits, limbs).expect("expression constants are canonical")
        }
        ExprView::Symbol(_) | ExprView::Choice(_) => unknown(),
        ExprView::Unary { op, value } => {
            let value = cached_required(cache, value)?.known;
            match op {
                UnOp::Not => value.not(),
                UnOp::Neg => value.neg(),
                UnOp::Bswap => value.byte_swap().unwrap_or_else(unknown),
                UnOp::BitReverse => value.bit_reverse(),
                UnOp::Popcnt | UnOp::Clz | UnOp::Ctz => unknown(),
                _ => unknown(),
            }
        }
        ExprView::Binary { op, a, b } => {
            let a_known = cached_required(cache, a)?.known;
            let b_known = cached_required(cache, b)?.known;
            match op {
                BinOp::And => a_known.and(b_known).unwrap_or_else(unknown),
                BinOp::Or => a_known.or(b_known).unwrap_or_else(unknown),
                BinOp::Xor => a_known.xor(b_known).unwrap_or_else(unknown),
                BinOp::AndNot => a_known.and_not(b_known).unwrap_or_else(unknown),
                BinOp::OrNot => a_known.or_not(b_known).unwrap_or_else(unknown),
                BinOp::Xnor => a_known.xnor(b_known).unwrap_or_else(unknown),
                BinOp::Add => a_known.add(b_known).unwrap_or_else(unknown),
                BinOp::Sub => a_known.sub(b_known).unwrap_or_else(unknown),
                BinOp::Shl => constant_count(arena, b)
                    .and_then(|count| a_known.shl(count))
                    .unwrap_or_else(unknown),
                BinOp::LShr => constant_count(arena, b)
                    .and_then(|count| a_known.lshr(count))
                    .unwrap_or_else(unknown),
                BinOp::AShr => constant_count(arena, b)
                    .and_then(|count| a_known.ashr(count))
                    .unwrap_or_else(unknown),
                BinOp::Rol => constant_count(arena, b)
                    .and_then(|count| a_known.rol(count))
                    .unwrap_or_else(unknown),
                BinOp::Ror => constant_count(arena, b)
                    .and_then(|count| a_known.ror(count))
                    .unwrap_or_else(unknown),
                BinOp::Mul
                | BinOp::MulWideU
                | BinOp::MulWideS
                | BinOp::UDiv
                | BinOp::SDiv
                | BinOp::URem
                | BinOp::SRem
                | BinOp::AddSatS
                | BinOp::AddSatU
                | BinOp::SubSatS
                | BinOp::SubSatU => unknown(),
                _ => unknown(),
            }
        }
        ExprView::Compare { op, a, b } => {
            let left = cached_required(cache, a)?.known;
            let right = cached_required(cache, b)?.known;
            let value = match op {
                CmpOp::Eq if left.conflicts(&right) => Some(false),
                CmpOp::Ne if left.conflicts(&right) => Some(true),
                _ => None,
            };
            match value {
                Some(value) => KnownBits::constant(1, &[u64::from(value)])
                    .expect("one-bit constants are valid"),
                None => unknown(),
            }
        }
        ExprView::Zext { value } => cached_required(cache, value)?
            .known
            .zext(bits)
            .unwrap_or_else(unknown),
        ExprView::Sext { value } => cached_required(cache, value)?
            .known
            .sext(bits)
            .unwrap_or_else(unknown),
        ExprView::Trunc { value } => cached_required(cache, value)?
            .known
            .trunc(bits)
            .unwrap_or_else(unknown),
        ExprView::Select {
            cond: _,
            if_true,
            if_false,
        } => cached_required(cache, if_true)?
            .known
            .join(cached_required(cache, if_false)?.known)
            .unwrap_or_else(unknown),
        ExprView::SemanticProjection {
            op, output, args, ..
        } => {
            let mut known_args = SmallVec::<[KnownBits; 4]>::new();
            for &argument in args {
                known_args.push(cached_required(cache, argument)?.known);
            }
            semantic_transfer(op, bits, output, &known_args).unwrap_or_else(unknown)
        }
    };

    Ok(ExprFacts {
        known,
        contains_choice: arena.contains_choice(id)?,
        may_be_invalid: arena.may_be_invalid(id)?,
    })
}

fn cached(cache: &[Option<ExprFacts>], id: ExprId) -> Option<ExprFacts> {
    cache.get(id.index()).copied().flatten()
}

fn cached_required(cache: &[Option<ExprFacts>], id: ExprId) -> Result<ExprFacts, ExprFactError> {
    cached(cache, id).ok_or_else(|| ExprError::InvalidExpr { id }.into())
}

fn constant_count(arena: &ExprArena, id: ExprId) -> Option<u16> {
    let limbs = arena.as_constant(id)?;
    if limbs.iter().skip(1).any(|&limb| limb != 0) {
        return None;
    }
    u16::try_from(limbs.first().copied().unwrap_or(0)).ok()
}
