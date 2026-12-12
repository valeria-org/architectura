//! Simplification of arena expressions by bitwright.
//!
//! An expression's base meaning (see `shadow.rs`) is simplified by bitwright's engine under its
//! standard strategy, and the simplified value is lifted back into arena nodes. The lifted
//! expression replaces the original only when its invalidity guard simplifies to the same
//! bitwright expression as the original's (or neither has one): the two are then the same
//! partial function. Otherwise (the value dropped the only use of a partial operation, the
//! engine introduced an operation whose Architectura counterpart is partial where bitwright's
//! is total, or it produced one with no counterpart at all) the node is kept and its inputs are
//! simplified instead.
//!
//! Every call shares one work allowance; once it is spent, what remains is returned as it is.
//! Only completed results are remembered by the arena. A larger allowance can retry
//! any work that an earlier call left unfinished.

use std::collections::HashMap;

use architectura_core::{BinOp, CmpOp, UnOp};
use bitwright::engine::{Allowance, Budget, End, Engine, Run, Scratch};
use bitwright::{Expr, View};

use crate::symex::expr::ExprKind;
use crate::symex::shadow::lift;
use crate::symex::{ExprArena, ExprError, ExprId};

/// The default work allowance of one simplification call, in bitwright's budget units.
pub const DEFAULT_SIMPLIFY_WORK: u64 = 200_000;

/// Use the same deterministic work units for expression rewrites and both native
/// checkers. Additional passes (including MBA) require their own explicit policy.
pub(super) fn rewrite_budget(work: u64) -> Budget {
    let mut budget = Budget::ZERO;
    budget.node_visits = work;
    budget.candidates = work;
    budget.match_steps = work;
    budget.rewrites = work;
    budget.new_nodes = work;
    budget.fact_work = work;
    budget.pass_work = work;
    budget
}

impl ExprArena {
    /// `id` simplified, when that needs no engine: a leaf is as simple as it gets, and an
    /// expression simplified before is remembered.
    pub(crate) fn settled(&self, id: ExprId) -> Result<Option<ExprId>, ExprError> {
        Ok(match self.kind(id)? {
            ExprKind::Constant(_) | ExprKind::Symbol(_) | ExprKind::Choice(_) => Some(id),
            _ => self.simplified.get(&id).copied(),
        })
    }

    /// `root` simplified by bitwright, within [`DEFAULT_SIMPLIFY_WORK`] (see
    /// [`Self::simplify_many`]).
    pub fn simplify(&mut self, root: ExprId) -> Result<ExprId, ExprError> {
        Ok(self.simplify_many(&[root], DEFAULT_SIMPLIFY_WORK)?[0])
    }

    /// Each root simplified by bitwright: an expression with the same meaning (the same value
    /// wherever the root is defined, and invalid exactly where it is), usually smaller. The
    /// roots share one allowance of `max_work` units of each kind of bitwright's engine work;
    /// what the allowance does not reach is returned unchanged.
    pub fn simplify_many(
        &mut self,
        roots: &[ExprId],
        max_work: u64,
    ) -> Result<Vec<ExprId>, ExprError> {
        let done = roots
            .iter()
            .map(|&root| self.settled(root))
            .collect::<Result<Vec<_>, _>>()?;
        if done.iter().all(Option::is_some) {
            return Ok(done.into_iter().flatten().collect());
        }
        let mut s = Simplifier::new(max_work, 0);
        roots
            .iter()
            .zip(done)
            .map(|(&root, done)| match done {
                Some(done) => Ok(done),
                None => s.simplify(self, root),
            })
            .collect()
    }
}

pub(crate) struct Simplifier {
    engine: Engine,
    scratch: Scratch,
    pub(crate) allowance: Allowance,
    // A cut short child or guard check also prevents settling its ancestors.
    interrupted: bool,
}

impl Simplifier {
    /// An engine with `max_work` units of each kind of rewrite-engine work, and `max_search`
    /// e-nodes and units of work for equality-saturation searches (see `saturate.rs`).
    pub(crate) fn new(max_work: u64, max_search: u64) -> Simplifier {
        let mut budget = rewrite_budget(max_work);
        budget.eqsat_nodes = max_search;
        budget.eqsat_work = max_search;
        Simplifier {
            engine: Engine::standard(),
            scratch: Scratch::new(),
            allowance: Allowance::new(budget),
            interrupted: false,
        }
    }

    fn spent(&self) -> bool {
        let r = self.allowance.remaining();
        [
            r.node_visits,
            r.candidates,
            r.match_steps,
            r.rewrites,
            r.new_nodes,
            r.fact_work,
            r.pass_work,
        ]
        .contains(&0)
    }

    /// Top-down: each node whole if it can be, else its inputs.
    fn simplify(&mut self, arena: &mut ExprArena, root: ExprId) -> Result<ExprId, ExprError> {
        enum Frame {
            Enter(ExprId),
            Exit(ExprId),
        }
        self.interrupted = false;
        let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
        let mut stack = vec![Frame::Enter(root)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(id) => {
                    if memo.contains_key(&id) {
                        continue;
                    }
                    if let Some(&done) = arena.simplified.get(&id) {
                        memo.insert(id, done);
                        continue;
                    }
                    let inputs = arena.node(id)?.inputs();
                    if inputs.is_empty() || self.spent() {
                        self.interrupted |= !inputs.is_empty();
                        memo.insert(id, id);
                        continue;
                    }
                    if let Some(whole) = self.whole(arena, id)? {
                        if !self.interrupted {
                            arena.simplified.insert(id, whole);
                        }
                        memo.insert(id, whole);
                        continue;
                    }
                    stack.push(Frame::Exit(id));
                    stack.extend(
                        inputs
                            .into_iter()
                            .rev()
                            .filter(|input| !memo.contains_key(input))
                            .map(Frame::Enter),
                    );
                }
                Frame::Exit(id) => {
                    let inputs: Vec<ExprId> =
                        arena.node(id)?.inputs().iter().map(|i| memo[i]).collect();
                    let rebuilt = match arena.rebuild(id, &inputs) {
                        Ok(rebuilt) => rebuilt,
                        Err(ExprError::NodeBudgetExceeded { .. }) => {
                            self.interrupted = true;
                            id
                        }
                        Err(e) => return Err(e),
                    };
                    if !self.interrupted {
                        arena.simplified.insert(id, rebuilt);
                    }
                    memo.insert(id, rebuilt);
                }
            }
        }
        Ok(memo[&root])
    }

    /// Runs the engine on `roots` (`None` when it fails: the caller keeps what it had).
    fn run(&mut self, arena: &ExprArena, roots: &[Expr]) -> Option<Vec<Expr>> {
        let result = self.run_ended(arena, roots);
        self.interrupted |= !matches!(result, Some((_, true)));
        result.map(|(out, _)| out)
    }

    /// Runs the engine on `roots`, and says whether every root ran to its end: one the
    /// allowance stopped is as valid, but not final (`None` when the engine fails).
    pub(crate) fn run_ended(
        &mut self,
        arena: &ExprArena,
        roots: &[Expr],
    ) -> Option<(Vec<Expr>, bool)> {
        let mut sh = arena.shadow.borrow_mut();
        let outcome = self
            .engine
            .run_with_scratch(
                &mut sh.cx,
                roots,
                Run::default().with_allowance(&mut self.allowance),
                &mut self.scratch,
            )
            .ok()?;
        let ended = outcome
            .roots
            .iter()
            .all(|r| matches!(r.end, End::Completed));
        Some((outcome.roots.iter().map(|r| r.expr).collect(), ended))
    }

    /// `id` simplified as a whole, if that keeps its meaning; `None` when its inputs should be
    /// simplified instead.
    fn whole(&mut self, arena: &mut ExprArena, id: ExprId) -> Result<Option<ExprId>, ExprError> {
        let m = arena.base_meaning(id)?;
        let Some(original) = m.value.scalar() else {
            return Ok(None);
        };
        // A guard is an obligation on a replacement, never an assumption on the
        // value. Defer its rewrite until we actually have a candidate to check.
        // Bitwright can already have folded the payload (e.g. q - q) to a
        // literal. The partial operation is still required, so visit its inputs.
        if m.invalid.is_some()
            && arena
                .shadow
                .borrow_mut()
                .cx
                .as_const(original)
                .map_err(lift)?
                .is_some()
        {
            return Ok(None);
        }
        let Some(out) = self.run(arena, &[original]) else {
            return Ok(None);
        };
        let value = out[0];
        if value == original {
            // The engine found nothing at the root; a node below may still be improved when
            // the root may be invalid (the value above it was only kept for its guard).
            return Ok(m.invalid.is_none().then_some(id));
        }
        let lifted = match Lifter::new().lift(arena, value) {
            Ok(Some(lifted)) => lifted,
            Ok(None) => return Ok(None),
            Err(ExprError::NodeBudgetExceeded { .. }) => {
                self.interrupted = true;
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        let lifted_guard = arena.base_meaning(lifted)?.invalid;
        let same = match (m.invalid, lifted_guard) {
            (g, l) if g == l => true,
            (None, _) => false,
            (Some(g), None) => match self.run(arena, &[g]) {
                Some(out) => is_zero(arena, out[0])?,
                None => false,
            },
            (Some(g), Some(l)) => self.run(arena, &[g, l]).is_some_and(|out| out[0] == out[1]),
        };
        Ok(same.then_some(lifted))
    }
}

pub(crate) fn is_zero(arena: &ExprArena, e: Expr) -> Result<bool, ExprError> {
    Ok(arena
        .shadow
        .borrow_mut()
        .cx
        .as_const(e)
        .map_err(lift)?
        .is_some_and(|v| v.is_zero()))
}

/// Builds arena nodes for a bitwright expression.
pub(crate) struct Lifter {
    memo: HashMap<Expr, ExprId>,
}

impl Lifter {
    pub(crate) fn new() -> Lifter {
        Lifter {
            memo: HashMap::new(),
        }
    }

    /// The arena node for `root`, or `None` when some node of it has no Architectura
    /// counterpart.
    pub(crate) fn lift(
        &mut self,
        arena: &mut ExprArena,
        root: Expr,
    ) -> Result<Option<ExprId>, ExprError> {
        // Every node under `root`, children first, with its view and width.
        let nodes: Vec<(Expr, View, u16)> = {
            let mut sh = arena.shadow.borrow_mut();
            let cx = &mut sh.cx;
            cx.post_order(&[root])
                .map_err(lift)?
                .into_iter()
                .map(|e| Ok((e, cx.view(e)?, cx.width(e)?.bits())))
                .collect::<Result<_, bitwright::Error>>()
                .map_err(lift)?
        };
        for (e, view, bits) in nodes {
            // A node an arena node already means (without a guard) is that node, and so is the
            // symbol that is a node's own value.
            if let Some(existing) = arena
                .valid_node_of(e)
                .or_else(|| arena.named.get(&e).copied())
            {
                self.memo.insert(e, existing);
                continue;
            }
            let Some(id) = self.node(arena, view, bits)? else {
                return Ok(None);
            };
            self.memo.insert(e, id);
        }
        Ok(self.memo.get(&root).copied())
    }

    fn node(
        &mut self,
        arena: &mut ExprArena,
        view: View,
        bits: u16,
    ) -> Result<Option<ExprId>, ExprError> {
        let at = |e: Expr| self.memo[&e];
        Ok(Some(match view {
            View::Const(v) => arena.constant(v.limbs(), bits)?,
            View::Sym(_) => return Ok(None),
            View::Un(op, a) => {
                let op = match op {
                    bitwright::UnOp::Not => UnOp::Not,
                    bitwright::UnOp::Neg => UnOp::Neg,
                    bitwright::UnOp::Popcnt => UnOp::Popcnt,
                    bitwright::UnOp::Clz => UnOp::Clz,
                    bitwright::UnOp::Ctz => UnOp::Ctz,
                    bitwright::UnOp::Bswap => UnOp::Bswap,
                    bitwright::UnOp::BitRev => UnOp::BitReverse,
                    _ => return Ok(None),
                };
                arena.unary(op, at(a))?
            }
            View::Bin(op, a, b) => {
                let (a, b) = (at(a), at(b));
                let op = match op {
                    bitwright::BinOp::Add => BinOp::Add,
                    bitwright::BinOp::Sub => BinOp::Sub,
                    bitwright::BinOp::Mul => BinOp::Mul,
                    bitwright::BinOp::UDiv => BinOp::UDiv,
                    bitwright::BinOp::URem => BinOp::URem,
                    bitwright::BinOp::SDiv => BinOp::SDiv,
                    bitwright::BinOp::SRem => BinOp::SRem,
                    bitwright::BinOp::And => BinOp::And,
                    bitwright::BinOp::Or => BinOp::Or,
                    bitwright::BinOp::Xor => BinOp::Xor,
                    bitwright::BinOp::Shl => BinOp::Shl,
                    bitwright::BinOp::LShr => BinOp::LShr,
                    bitwright::BinOp::AShr => BinOp::AShr,
                    bitwright::BinOp::RotL => BinOp::Rol,
                    bitwright::BinOp::RotR => BinOp::Ror,
                    // The high half of the double-width product.
                    op @ (bitwright::BinOp::UMulHi | bitwright::BinOp::SMulHi) => {
                        if bits > bitwright::Width::MAX_BITS / 2 {
                            return Ok(None);
                        }
                        let wide = if op == bitwright::BinOp::UMulHi {
                            BinOp::MulWideU
                        } else {
                            BinOp::MulWideS
                        };
                        let product = arena.binary(wide, a, b)?;
                        return Ok(Some(high_part(arena, product, bits, bits)?));
                    }
                    _ => return Ok(None),
                };
                arena.binary(op, a, b)?
            }
            View::Cmp(op, a, b) => {
                let op = match op {
                    bitwright::CmpOp::Eq => CmpOp::Eq,
                    bitwright::CmpOp::Ne => CmpOp::Ne,
                    bitwright::CmpOp::Ult => CmpOp::ULt,
                    bitwright::CmpOp::Ule => CmpOp::ULe,
                    bitwright::CmpOp::Slt => CmpOp::SLt,
                    bitwright::CmpOp::Sle => CmpOp::SLe,
                    _ => return Ok(None),
                };
                arena.compare(op, at(a), at(b))?
            }
            View::Zext(a) => arena.zext(at(a), bits)?,
            View::Sext(a) => arena.sext(at(a), bits)?,
            View::Extract { lo, src } => high_part(arena, at(src), lo, bits)?,
            View::Concat { hi, lo } => {
                let (hi, lo) = (at(hi), at(lo));
                let lo_bits = arena.bits(lo)?;
                let hi = arena.zext(hi, bits)?;
                let lo = arena.zext(lo, bits)?;
                let count = arena.imm(u64::from(lo_bits), bits)?;
                let hi = arena.binary(BinOp::Shl, hi, count)?;
                arena.binary(BinOp::Or, hi, lo)?
            }
            View::Select { cond, then, els } => arena.select(at(cond), at(then), at(els))?,
            _ => return Ok(None),
        }))
    }
}

/// Bits `[lo, lo + bits)` of `src`.
fn high_part(arena: &mut ExprArena, src: ExprId, lo: u16, bits: u16) -> Result<ExprId, ExprError> {
    let src_bits = arena.bits(src)?;
    let shifted = if lo == 0 {
        src
    } else {
        let count = arena.imm(u64::from(lo), src_bits)?;
        arena.binary(BinOp::LShr, src, count)?
    };
    arena.trunc(shifted, bits)
}

#[cfg(test)]
mod guard_tests;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use architectura_core::ExactBitVec;

    use super::*;
    use crate::symex::shadow::tests::{build, reference, Rng};
    use crate::symex::{ExprView, SymbolId};

    #[test]
    fn simplification_finds_what_construction_does_not() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let and = arena.binary(BinOp::And, x, y).unwrap();
        let or = arena.binary(BinOp::Or, x, y).unwrap();
        let sum = arena.binary(BinOp::Add, and, or).unwrap();
        let plain = arena.binary(BinOp::Add, x, y).unwrap();
        assert_ne!(sum, plain);
        assert_eq!(arena.simplify(sum).unwrap(), plain);
        // Remembered.
        assert_eq!(arena.simplified.get(&sum), Some(&plain));
    }

    #[test]
    fn sparse_demand_keeps_sign_extension_carry_and_invalid_counts() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 4).unwrap();
        let y = arena.named_symbol("y", 4).unwrap();
        let sx = arena.sext(x, 8).unwrap();
        let uy = arena.zext(y, 8).unwrap();
        let and = arena.binary(BinOp::And, sx, uy).unwrap();
        let or = arena.binary(BinOp::Or, sx, uy).unwrap();
        let sum = arena.binary(BinOp::Add, and, or).unwrap();
        let product = arena.binary(BinOp::Mul, sum, uy).unwrap();
        let mask = arena.imm(0x85, 8).unwrap();
        let masked = arena.binary(BinOp::And, product, mask).unwrap();
        let shifted = arena.binary(BinOp::AShr, masked, uy).unwrap();
        let out = arena
            .simplify_many(&[masked, shifted], DEFAULT_SIMPLIFY_WORK)
            .unwrap();
        let id = |v| arena.symbol_id(v).unwrap().unwrap();
        for a in 0..16_u64 {
            for b in 0..16_u64 {
                let env = HashMap::from([
                    (id(x), ExactBitVec::new(4, &[a]).unwrap()),
                    (id(y), ExactBitVec::new(4, &[b]).unwrap()),
                ]);
                let mut memo = HashMap::new();
                let mut eval = |root| {
                    reference(&arena, &env, root, &mut memo).map(|v| {
                        assert_eq!(v.bits(), 8);
                        v.as_u64().unwrap()
                    })
                };
                let signed = ((a << 4) as i8) >> 4;
                let want = signed.wrapping_add(b as i8).wrapping_mul(b as i8) as u8 & 0x85;
                assert_eq!(eval(out[0]), Some(u64::from(want)));
                assert_eq!(
                    eval(out[1]),
                    (b < 8).then(|| ((want as i8 >> b) as u8).into())
                );
            }
        }
    }

    #[test]
    fn interrupted_simplification_can_be_retried() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 13).unwrap();
        let y = arena.named_symbol("y", 13).unwrap();
        let and = arena.binary(BinOp::And, x, y).unwrap();
        let or = arena.binary(BinOp::Or, x, y).unwrap();
        let sum = arena.binary(BinOp::Add, and, or).unwrap();
        let div = arena.binary(BinOp::UDiv, x, y).unwrap();
        let guarded = arena.binary(BinOp::Add, sum, div).unwrap();
        for root in [guarded, sum] {
            arena.simplify_many(&[root], 1).unwrap();
            assert_eq!(arena.settled(root).unwrap(), None);
        }
        let plain = arena.binary(BinOp::Add, x, y).unwrap();
        assert_eq!(arena.simplify(sum).unwrap(), plain);
        let retried = arena.simplify(guarded).unwrap();
        assert!(arena.may_be_invalid(retried).unwrap());
        assert_eq!(arena.settled(guarded).unwrap(), Some(retried));
    }

    /// A value that no longer needs a partial operation keeps its definedness: the partial
    /// operation stays, and what can be simplified around it is.
    #[test]
    fn simplification_keeps_what_may_be_invalid() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 16).unwrap();
        let y = arena.named_symbol("y", 16).unwrap();
        let quotient = arena.binary(BinOp::UDiv, x, y).unwrap();
        let masked = arena.binary(BinOp::And, quotient, x).unwrap();
        let cancelled = arena.binary(BinOp::Sub, masked, masked).unwrap();
        let and = arena.binary(BinOp::And, x, y).unwrap();
        let or = arena.binary(BinOp::Or, x, y).unwrap();
        let sum = arena.binary(BinOp::Add, and, or).unwrap();
        let root = arena.binary(BinOp::Add, cancelled, sum).unwrap();
        let simplified = arena.simplify(root).unwrap();
        assert!(arena.may_be_invalid(simplified).unwrap());
        let plain = arena.binary(BinOp::Add, x, y).unwrap();
        let ExprView::Binary { a, b, .. } = arena.view(simplified).unwrap() else {
            panic!("{:?}", arena.view(simplified));
        };
        assert!(a == plain || b == plain, "{:?}", arena.view(simplified));
    }

    /// Random Architectura DAGs, simplified: at every assignment of two symbols of widths 1 to
    /// 4 and at sampled wide ones, the simplified root is defined exactly where the original is,
    /// with the same value.
    #[test]
    fn simplification_keeps_the_meaning() {
        let mut changed = 0u32;
        for seed in 0..400u64 {
            let mut rng = Rng(0x51a9_0000 + seed);
            let bits = [1u16, 2, 3, 4, 8, 13, 64, 100][(seed % 8) as usize];
            let mut arena = ExprArena::default();
            let x = arena.named_symbol("x", bits).unwrap();
            let y = arena.named_symbol("y", bits).unwrap();
            let root = build(&mut arena, &mut rng, &[x, y], bits, 5);
            let simplified = arena.simplify(root).unwrap();
            if simplified == root {
                continue;
            }
            changed += 1;
            let (sx, sy) = (
                arena.symbol_id(x).unwrap().unwrap(),
                arena.symbol_id(y).unwrap().unwrap(),
            );
            let assignments: Vec<(u64, u64)> = if bits <= 4 {
                let n = 1u64 << bits;
                (0..n * n).map(|k| (k % n, k / n)).collect()
            } else {
                (0..64).map(|_| (rng.next(), rng.next())).collect()
            };
            for (vx, vy) in assignments {
                let exact = |v: u64| {
                    let limbs = [v, v.rotate_left(13)];
                    let n = usize::from(bits).div_ceil(64);
                    let mut l = limbs[..n].to_vec();
                    if !bits.is_multiple_of(64) {
                        l[n - 1] &= (1u64 << (bits % 64)) - 1;
                    }
                    ExactBitVec::new(bits, &l).unwrap()
                };
                let env: HashMap<SymbolId, ExactBitVec> =
                    [(sx, exact(vx)), (sy, exact(vy))].into_iter().collect();
                let mut memo = HashMap::new();
                let want = reference(&arena, &env, root, &mut memo);
                let got = reference(&arena, &env, simplified, &mut memo);
                assert_eq!(
                    got.map(|v| v.limbs().to_vec()),
                    want.map(|v| v.limbs().to_vec()),
                    "seed {seed} at x={vx:#x} y={vy:#x}: {:?} became {:?}",
                    arena.view(root),
                    arena.view(simplified)
                );
            }
        }
        assert!(changed > 100, "only {changed} roots simplified");
    }
}
