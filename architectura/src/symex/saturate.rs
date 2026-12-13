//! Equality saturation of arena expressions by bitwright.
//!
//! bitwright's rewrite engine (see `simplify.rs`) only takes steps that make an expression
//! smaller, so it never factors (`x * y + x * z`) or expands to cancel (`x * (y + 1) - x * y`).
//! Its equality-saturation service does: it grows an e-graph of an expression under proven
//! identities (associativity, distributivity, De Morgan and negation, cancellation), uses them
//! in both directions, and extracts a strictly cheaper equivalent when the search saturates.
//! bitwright meant the search for output boundaries, never routine maintenance: execution runs
//! it only on what a finished path reports, and only when its configuration gives the search an
//! allowance (`SimplificationBudgets::max_saturation_work_per_expression`, off as standard).
//!
//! The search covers bitwright's conservative fragment: `+ - * & | ^`, negation and complement,
//! at one width of at most 128 bits. Every maximal island of such operations in an expression's
//! base meaning is searched, with the subterms outside it as atoms. The candidate is lifted back
//! into arena nodes and replaces the island only when its invalidity guard is the same as the
//! island's (or neither has one), as in `simplify.rs`: a candidate that drops the only use of a
//! partial operation is refused, and the islands inside the refused one are searched instead.
//! No answer has more distinct nodes than its root (see `Searcher::saturate`).
//!
//! Every call shares one allowance of search work; once it is spent, what remains is returned
//! as it is. Results are remembered by the arena, so searching an expression again is free (a
//! result the allowance cut short is reused only by a call with no more allowance).

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use bitwright::eqsat::{RootEnd, SaturateConfig, Saturator, SearchRun, UnsupportedPolicy};
use bitwright::{BinOp, Expr, UnOp, View};

use crate::symex::expr::ExprKind;
use crate::symex::shadow::lift;
use crate::symex::simplify::{is_zero, Lifter, Simplifier};
use crate::symex::{ExprArena, ExprError, ExprId};

/// The default search allowance of one saturation call, in bitwright e-nodes and in units of
/// search work (each search is also capped at bitwright's own default).
pub const DEFAULT_SATURATION_WORK: u64 = 100_000;

/// The identity groups searched: every built-in group but `|` over `&`, which with `&` over `|`
/// rewrites each other's results without end, so the search would never saturate.
const GROUPS: &[&str] = &[
    "eqsat.assoc",
    "eqsat.distrib",
    "eqsat.distrib_and",
    "eqsat.negation",
    "eqsat.cancel",
];

/// bitwright's larger configuration: its default takes 16 matches per identity and iteration,
/// so an island of a few dozen nodes reaches the iteration cap with matches left and nothing is
/// published. On random islands this finds 40% more candidates for 20% more work. Subterms
/// outside the fragment are atoms.
fn config() -> SaturateConfig {
    SaturateConfig::exploratory().with_unsupported(UnsupportedPolicy::Atomize)
}

fn saturator() -> &'static Saturator {
    static SATURATOR: OnceLock<Saturator> = OnceLock::new();
    SATURATOR.get_or_init(|| Saturator::builtin_groups(GROUPS, config()).0)
}

/// A remembered search result.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Saturated {
    pub(crate) expr: ExprId,
    /// The allowance of the call that found it, when some search of that call was cut short:
    /// it answers only calls with no more allowance. `None` when nothing was cut.
    cut_at: Option<u64>,
    /// Whether it was a call's answer, which is checked to be no larger than its root. A
    /// result for a node inside a root is reused by later searches, but answers a call only
    /// once a call has checked it.
    checked: bool,
}

impl Saturated {
    fn answers(self, max_work: u64) -> Option<ExprId> {
        self.cut_at
            .is_none_or(|cut_at| max_work <= cut_at)
            .then_some(self.expr)
    }
}

impl ExprArena {
    /// `id` searched within `max_work`, when that needs no search: a leaf is as small as it
    /// gets, and an expression searched before is remembered.
    pub(crate) fn saturation_settled(
        &self,
        id: ExprId,
        max_work: u64,
    ) -> Result<Option<ExprId>, ExprError> {
        Ok(match self.kind(id)? {
            ExprKind::Constant(_) | ExprKind::Symbol(_) | ExprKind::Choice(_) => Some(id),
            _ => self
                .saturated
                .get(&id)
                .filter(|done| done.checked)
                .and_then(|done| done.answers(max_work)),
        })
    }

    /// `root` searched by bitwright's equality saturation, within [`DEFAULT_SATURATION_WORK`]
    /// (see [`Self::saturate_many`]).
    pub fn saturate(&mut self, root: ExprId) -> Result<ExprId, ExprError> {
        Ok(self.saturate_many(&[root], DEFAULT_SATURATION_WORK)?[0])
    }

    /// Each root with every island of `+ - * & | ^`, negation and complement replaced by a
    /// strictly cheaper equivalent that bitwright's equality saturation finds, when it keeps
    /// the island's meaning: the same value wherever the root is defined, and invalid exactly
    /// where it is. It finds what [`Self::simplify`] does not (factoring, expanding to cancel),
    /// and is best run on a simplified expression. No root comes back with more distinct nodes
    /// than it has. The roots share one allowance of `max_work` e-nodes and units of search
    /// work, and of each kind of rewrite-engine work for comparing invalidity guards; what the
    /// allowance does not reach is returned unchanged.
    pub fn saturate_many(
        &mut self,
        roots: &[ExprId],
        max_work: u64,
    ) -> Result<Vec<ExprId>, ExprError> {
        let done = roots
            .iter()
            .map(|&root| self.saturation_settled(root, max_work))
            .collect::<Result<Vec<_>, _>>()?;
        if done.iter().all(Option::is_some) {
            return Ok(done.into_iter().flatten().collect());
        }
        let mut s = Searcher {
            inner: Simplifier::new(max_work, max_work),
            max_work,
            cut: false,
            node_limit: false,
        };
        roots
            .iter()
            .zip(done)
            .map(|(&root, done)| match done {
                Some(done) => Ok(done),
                None => s.saturate(self, root),
            })
            .collect()
    }
}

/// How the search of one island ended.
enum Search {
    /// A cheaper equivalent, as an arena node.
    Found(ExprId),
    /// The search saturated without a candidate: no cheaper tree (or only one that would make
    /// the island's DAG larger), so its inner islands are not searched on their own.
    Complete,
    /// No usable candidate from an incomplete search, or a refused one: the islands inside it
    /// may still be.
    Incomplete,
}

struct Searcher {
    inner: Simplifier,
    max_work: u64,
    /// Whether the allowance cut something short: a search, a guard comparison, or a result
    /// reused from a call that was itself cut short. From then on what is found depends on the
    /// allowance, and is remembered as such: it must not answer a call that has more.
    cut: bool,
    // A caller can raise the arena limit independently of the search allowance.
    node_limit: bool,
}

impl Searcher {
    fn spent(&self) -> bool {
        let r = self.inner.allowance.remaining();
        r.eqsat_nodes == 0 || r.eqsat_work == 0
    }

    /// Top-down: each island whole, and inside it only when its search could not tell. Then
    /// the whole is checked: each candidate is cheaper than its island, but islands searched
    /// apart can rewrite a subterm they share differently (or one of them not at all), leaving
    /// both forms in the expression. A result with more distinct nodes than the root is
    /// refused, and so is everything found on the way to it.
    fn saturate(&mut self, arena: &mut ExprArena, root: ExprId) -> Result<ExprId, ExprError> {
        enum Frame {
            /// A node, and whether an enclosing island's complete search covers it.
            Enter(ExprId, bool),
            Exit(ExprId),
            /// A node whose island was replaced by a candidate, searched below its atoms.
            Replaced(ExprId, ExprId),
        }
        self.node_limit = false;
        let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
        // What to remember once the root is checked, with whether a cut preceded it.
        let mut found: Vec<(ExprId, ExprId, bool)> = Vec::new();
        // Nodes entered and not yet done. A candidate's atoms are arena nodes found by meaning,
        // whose inputs need not be the atoms' subterms, so entering a candidate could in
        // principle lead back to a node in progress: it is left as it is, and every node is
        // entered once.
        let mut open: HashSet<ExprId> = HashSet::new();
        let mut stack = vec![Frame::Enter(root, false)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(id, covered) => {
                    if memo.contains_key(&id) || open.contains(&id) {
                        continue;
                    }
                    if let Some(done) = arena
                        .saturated
                        .get(&id)
                        .filter(|done| done.answers(self.max_work).is_some())
                    {
                        self.cut |= done.cut_at.is_some();
                        memo.insert(id, done.expr);
                        continue;
                    }
                    let inputs = arena.node(id)?.inputs();
                    if inputs.is_empty() {
                        memo.insert(id, id);
                        continue;
                    }
                    let island = searchable(arena, id)?;
                    let mut covered = covered && island.is_some();
                    if island.is_some() && !covered && self.spent() {
                        self.cut = true;
                    } else if island.is_some() && !covered {
                        match self.whole(arena, id)? {
                            Search::Found(candidate) => {
                                // The candidate is as cheap as its island gets; its atoms are
                                // searched on.
                                open.insert(id);
                                stack.push(Frame::Replaced(id, candidate));
                                stack.push(Frame::Enter(candidate, true));
                                continue;
                            }
                            Search::Complete => covered = true,
                            Search::Incomplete => {}
                        }
                    }
                    open.insert(id);
                    stack.push(Frame::Exit(id));
                    for input in inputs.into_iter().rev() {
                        if memo.contains_key(&input) {
                            continue;
                        }
                        // A covered island's inputs at its width are covered too.
                        let inside = covered && searchable(arena, input)? == island;
                        stack.push(Frame::Enter(input, inside));
                    }
                }
                Frame::Exit(id) => {
                    open.remove(&id);
                    let inputs: Vec<ExprId> = arena
                        .node(id)?
                        .inputs()
                        .iter()
                        .map(|&i| memo.get(&i).copied().unwrap_or(i))
                        .collect();
                    let rebuilt = match arena.rebuild(id, &inputs) {
                        Ok(rebuilt) => rebuilt,
                        Err(ExprError::NodeBudgetExceeded { .. }) => {
                            self.node_limit = true;
                            id
                        }
                        Err(e) => return Err(e),
                    };
                    found.push((id, rebuilt, self.cut));
                    memo.insert(id, rebuilt);
                }
                Frame::Replaced(id, candidate) => {
                    open.remove(&id);
                    let done = memo.get(&candidate).copied().unwrap_or(candidate);
                    found.push((id, done, self.cut));
                    memo.insert(id, done);
                }
            }
        }
        let searched = memo.get(&root).copied().unwrap_or(root);
        let answer = if no_larger(arena, searched, root)? {
            for (id, done, cut) in found {
                self.remember(arena, id, done, cut, false);
            }
            searched
        } else {
            root
        };
        self.remember(arena, root, answer, self.cut, true);
        Ok(answer)
    }

    fn remember(&self, arena: &mut ExprArena, id: ExprId, done: ExprId, cut: bool, checked: bool) {
        // A final, checked answer is as good as any: keep it.
        if !self.node_limit
            && !arena
                .saturated
                .get(&id)
                .is_some_and(|old| old.checked && old.cut_at.is_none())
        {
            let cut_at = cut.then_some(self.max_work);
            arena.saturated.insert(
                id,
                Saturated {
                    expr: done,
                    cut_at,
                    checked,
                },
            );
        }
    }

    /// Searches the island `id`'s value is the root of.
    fn whole(&mut self, arena: &mut ExprArena, id: ExprId) -> Result<Search, ExprError> {
        let m = arena.base_meaning(id)?;
        let Some(value) = m.value.scalar() else {
            return Ok(Search::Incomplete);
        };
        let report = {
            let mut sh = arena.shadow.borrow_mut();
            saturator().search(
                &mut sh.cx,
                &[value],
                SearchRun::default().with_allowance(&mut self.inner.allowance),
            )
        };
        // A failed search changes nothing: the island is kept as it is.
        let Ok(report) = report else {
            return Ok(Search::Incomplete);
        };
        let root = report.roots[0];
        if matches!(root.end, RootEnd::Stopped(_)) {
            self.cut = true;
        }
        let Some(candidate) = root.candidate else {
            // A memo answer may be a declined root, whose inner islands are worth a search.
            return Ok(if root.end == RootEnd::Saturated {
                Search::Complete
            } else {
                Search::Incomplete
            });
        };
        let lifted = match Lifter::new().lift(arena, candidate) {
            Ok(Some(lifted)) => lifted,
            Ok(None) => return Ok(Search::Incomplete),
            Err(ExprError::NodeBudgetExceeded { .. }) => {
                self.node_limit = true;
                return Ok(Search::Incomplete);
            }
            Err(e) => return Err(e),
        };
        if lifted == id {
            // The arena builds the candidate back into the island itself.
            return Ok(Search::Complete);
        }
        let lifted_guard = arena.base_meaning(lifted)?.invalid;
        Ok(if self.same_guard(arena, m.invalid, lifted_guard)? {
            Search::Found(lifted)
        } else {
            Search::Incomplete
        })
    }

    /// Whether an expression guarded by `lifted` is invalid exactly where one guarded by
    /// `original` is: the same guard, or the same once the rewrite engine simplified both. An
    /// engine the allowance stopped before it could tell counts as a cut; one that failed (its
    /// context is full) refuses the candidate.
    fn same_guard(
        &mut self,
        arena: &ExprArena,
        original: Option<Expr>,
        lifted: Option<Expr>,
    ) -> Result<bool, ExprError> {
        Ok(match (original, lifted) {
            (None, None) => true,
            (Some(g), None) => is_zero(arena, g)?,
            (None, Some(_)) => false,
            (Some(g), Some(l)) if g == l => true,
            (Some(g), Some(l)) => match self.inner.run_ended(arena, &[g, l]) {
                Some((out, _)) if out[0] == out[1] => true,
                Some((_, ended)) => {
                    self.cut |= !ended;
                    false
                }
                None => false,
            },
        })
    }
}

/// Whether `new` has no more distinct nodes than `old`.
fn no_larger(arena: &ExprArena, new: ExprId, old: ExprId) -> Result<bool, ExprError> {
    if new == old {
        return Ok(true);
    }
    let old = dag_size(arena, old, usize::MAX)?.unwrap_or(usize::MAX);
    Ok(dag_size(arena, new, old)?.is_some())
}

/// The distinct nodes under `root`, or `None` when there are more than `limit`.
fn dag_size(arena: &ExprArena, root: ExprId, limit: usize) -> Result<Option<usize>, ExprError> {
    let mut seen = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if seen.insert(id) {
            if seen.len() > limit {
                return Ok(None);
            }
            stack.extend(arena.node(id)?.inputs());
        }
    }
    Ok(Some(seen.len()))
}

/// The width of `id`'s value when that is the root of an island worth a search (`None`
/// otherwise): an operation the search covers, over at least one more at its width. One
/// operation over atoms is as small as it gets: every identity that matches it alone (`x * 1`,
/// `x + 0`, `x * 0`) is already applied when the node is built, and every other one needs two
/// operations to match. On lifted library code, seven searches in ten were of such islands, and
/// none found anything.
fn searchable(arena: &ExprArena, id: ExprId) -> Result<Option<u16>, ExprError> {
    let Some(value) = arena.base_meaning(id)?.value.scalar() else {
        return Ok(None);
    };
    let sh = arena.shadow.borrow_mut();
    let cx = &sh.cx;
    let bits = cx.width(value).map_err(lift)?.bits();
    if bits > config().fragment.max_width || !covered(cx.view(value).map_err(lift)?) {
        return Ok(None);
    }
    for operand in cx.children(value).map_err(lift)? {
        if cx.width(operand).map_err(lift)?.bits() == bits
            && covered(cx.view(operand).map_err(lift)?)
        {
            return Ok(Some(bits));
        }
    }
    Ok(None)
}

/// Whether the search covers `view`'s operation.
fn covered(view: View) -> bool {
    match view {
        View::Bin(op, ..) => matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor
        ),
        View::Un(op, _) => matches!(op, UnOp::Neg | UnOp::Not),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use architectura_core::{BinOp, ExactBitVec, UnOp};

    use super::*;
    use crate::symex::shadow::tests::{build, reference, Rng};
    use crate::symex::{ExprView, SymbolId};

    #[test]
    fn raising_the_node_limit_allows_a_retry() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let z = arena.named_symbol("z", 32).unwrap();
        let xy = arena.binary(BinOp::Mul, x, y).unwrap();
        let xz = arena.binary(BinOp::Mul, x, z).unwrap();
        let spread = arena.binary(BinOp::Add, xy, xz).unwrap();
        arena.set_node_budget(arena.len()).unwrap();
        assert_eq!(arena.saturate(spread).unwrap(), spread);
        assert!(!arena.saturated.contains_key(&spread));
        arena.set_node_budget(arena.len() + 8).unwrap();
        assert_ne!(arena.saturate(spread).unwrap(), spread);
    }

    #[test]
    fn saturation_finds_what_simplification_does_not() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let z = arena.named_symbol("z", 32).unwrap();
        // Expanding to cancel: x * (y + 1) - x * y is x.
        let one = arena.imm(1, 32).unwrap();
        let y1 = arena.binary(BinOp::Add, y, one).unwrap();
        let xy1 = arena.binary(BinOp::Mul, x, y1).unwrap();
        let xy = arena.binary(BinOp::Mul, x, y).unwrap();
        let cancel = arena.binary(BinOp::Sub, xy1, xy).unwrap();
        assert_ne!(cancel, x);
        assert_eq!(arena.saturate(cancel).unwrap(), x);
        // Non-adjacent bitwise factoring across associativity:
        // ((x & y) | z) | (x & w) -> (x & (y | w)) | z (4 ops -> 3 ops).
        let w_sym = arena.named_symbol("w", 32).unwrap();
        let xy_and = arena.binary(BinOp::And, x, y).unwrap();
        let xw_and = arena.binary(BinOp::And, x, w_sym).unwrap();
        let left_or = arena.binary(BinOp::Or, xy_and, z).unwrap();
        let non_adj = arena.binary(BinOp::Or, left_or, xw_and).unwrap();
        let simp_non_adj = arena.simplify(non_adj).unwrap();
        let yw_or = arena.binary(BinOp::Or, y, w_sym).unwrap();
        let x_yw = arena.binary(BinOp::And, x, yw_or).unwrap();
        let expected_or = arena.binary(BinOp::Or, x_yw, z).unwrap();
        let sat_non_adj = arena.saturate(simp_non_adj).unwrap();
        assert!(
            sat_non_adj == expected_or || sat_non_adj == arena.binary(BinOp::Or, z, x_yw).unwrap(),
            "saturation factors non-adjacent bitwise terms"
        );
        // Factoring: x * y + x * z is x * (y + z).
        let xz = arena.binary(BinOp::Mul, x, z).unwrap();
        let spread = arena.binary(BinOp::Add, xy, xz).unwrap();
        let factored = arena.saturate(spread).unwrap();
        let yz = arena.binary(BinOp::Add, y, z).unwrap();
        assert_eq!(factored, arena.binary(BinOp::Mul, x, yz).unwrap());
        // Remembered.
        assert_eq!(
            arena
                .saturation_settled(spread, DEFAULT_SATURATION_WORK)
                .unwrap(),
            Some(factored)
        );
        // An island below an operation the search does not cover is searched too.
        let wide = arena.zext(spread, 64).unwrap();
        assert_eq!(
            arena.saturate(wide).unwrap(),
            arena.zext(factored, 64).unwrap()
        );
    }

    /// A candidate that drops the only use of a partial operation is refused, and the islands
    /// inside it are searched instead.
    #[test]
    fn saturation_keeps_what_may_be_invalid() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 16).unwrap();
        let y = arena.named_symbol("y", 16).unwrap();
        let z = arena.named_symbol("z", 16).unwrap();
        let w = arena.named_symbol("w", 16).unwrap();
        // x * (q + 1) - x * q is x wherever it is defined, but it is invalid where q is.
        let q = arena.binary(BinOp::UDiv, y, z).unwrap();
        let one = arena.imm(1, 16).unwrap();
        let q1 = arena.binary(BinOp::Add, q, one).unwrap();
        let xq1 = arena.binary(BinOp::Mul, x, q1).unwrap();
        let xq = arena.binary(BinOp::Mul, x, q).unwrap();
        let cancel = arena.binary(BinOp::Sub, xq1, xq).unwrap();
        assert_eq!(arena.saturate(cancel).unwrap(), cancel);
        // Beside it, an island without a partial operation.
        let xy = arena.binary(BinOp::Mul, x, y).unwrap();
        let xw = arena.binary(BinOp::Mul, x, w).unwrap();
        let spread = arena.binary(BinOp::Add, xy, xw).unwrap();
        let root = arena.binary(BinOp::Add, cancel, spread).unwrap();
        let searched = arena.saturate(root).unwrap();
        assert!(arena.may_be_invalid(searched).unwrap());
        let yw = arena.binary(BinOp::Add, y, w).unwrap();
        let factored = arena.binary(BinOp::Mul, x, yw).unwrap();
        let ExprView::Binary {
            op: BinOp::Add,
            a,
            b,
        } = arena.view(searched).unwrap()
        else {
            panic!("{:?}", arena.view(searched));
        };
        assert!(
            (a, b) == (cancel, factored) || (a, b) == (factored, cancel),
            "{:?}",
            arena.view(searched)
        );
    }

    /// No allowance, no search; and what a call cut short remembers does not answer a later
    /// call with more allowance.
    #[test]
    fn saturation_without_allowance_changes_nothing_for_later() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 8).unwrap();
        let y = arena.named_symbol("y", 8).unwrap();
        let z = arena.named_symbol("z", 8).unwrap();
        let xy = arena.binary(BinOp::Mul, x, y).unwrap();
        let xz = arena.binary(BinOp::Mul, x, z).unwrap();
        let spread = arena.binary(BinOp::Add, xy, xz).unwrap();
        assert_eq!(arena.saturate_many(&[spread], 0).unwrap(), [spread]);
        assert_eq!(arena.saturation_settled(spread, 0).unwrap(), Some(spread));
        assert_eq!(arena.saturation_settled(spread, 1).unwrap(), None);
        assert_ne!(arena.saturate(spread).unwrap(), spread);
    }

    /// A result cut short answers no call with more allowance, not even through a parent
    /// built on it by a call that was not cut itself.
    #[test]
    fn a_result_cut_short_does_not_answer_through_a_parent() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let z = arena.named_symbol("z", 32).unwrap();
        let xy = arena.binary(BinOp::Mul, x, y).unwrap();
        let xz = arena.binary(BinOp::Mul, x, z).unwrap();
        let spread = arena.binary(BinOp::Add, xy, xz).unwrap();
        let wide = arena.zext(spread, 64).unwrap();
        assert_eq!(arena.saturate_many(&[spread], 0).unwrap(), [spread]);
        assert_eq!(arena.saturate_many(&[wide], 0).unwrap(), [wide]);
        let yz = arena.binary(BinOp::Add, y, z).unwrap();
        let factored = arena.binary(BinOp::Mul, x, yz).unwrap();
        assert_eq!(
            arena.saturate(wide).unwrap(),
            arena.zext(factored, 64).unwrap()
        );
    }

    /// A guard comparison the allowance stops before it can tell is a cut, not a verdict.
    #[test]
    fn a_guard_comparison_the_allowance_stops_is_a_cut() {
        let arena = ExprArena::default();
        // `x + y == 0` and `(x & y) + (x | y) == 0`: equal, but only the rewrite engine says so.
        let (g, l) = {
            let mut sh = arena.shadow.borrow_mut();
            let cx = &mut sh.cx;
            let w = bitwright::Width::W32;
            let x = cx.symbol("gx", w).unwrap();
            let y = cx.symbol("gy", w).unwrap();
            let zero = cx.zero(w).unwrap();
            let sum = cx.add(x, y).unwrap();
            let and = cx.and(x, y).unwrap();
            let or = cx.or(x, y).unwrap();
            let masked = cx.add(and, or).unwrap();
            (
                cx.cmp(bitwright::CmpOp::Eq, sum, zero).unwrap(),
                cx.cmp(bitwright::CmpOp::Eq, masked, zero).unwrap(),
            )
        };
        assert_ne!(g, l);
        let searcher = |work| Searcher {
            inner: Simplifier::new(work, 0),
            max_work: 0,
            cut: false,
            node_limit: false,
        };
        let mut starved = searcher(0);
        assert!(!starved.same_guard(&arena, Some(g), Some(l)).unwrap());
        assert!(starved.cut);
        let mut fed = searcher(crate::symex::DEFAULT_SIMPLIFY_WORK);
        assert!(fed.same_guard(&arena, Some(g), Some(l)).unwrap());
        assert!(!fed.cut);
    }

    /// An island under a long chain of other operations is searched, and the chain rebuilt
    /// over its candidate (checking the size once, not at every level).
    #[test]
    fn an_island_under_a_long_chain_is_searched() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let z = arena.named_symbol("z", 32).unwrap();
        let xy = arena.binary(BinOp::Mul, x, y).unwrap();
        let xz = arena.binary(BinOp::Mul, x, z).unwrap();
        let mut chain = arena.binary(BinOp::Add, xy, xz).unwrap();
        const DEPTH: u64 = 2_000;
        for level in 0..DEPTH {
            let cond = arena.named_symbol(format!("c{level}"), 1).unwrap();
            let other = arena.imm(level, 32).unwrap();
            chain = arena.select(cond, chain, other).unwrap();
        }
        let mut searched = arena.saturate(chain).unwrap();
        for _ in 0..DEPTH {
            let ExprView::Select { if_true, .. } = arena.view(searched).unwrap() else {
                panic!("{:?}", arena.view(searched));
            };
            searched = if_true;
        }
        let yz = arena.binary(BinOp::Add, y, z).unwrap();
        assert_eq!(searched, arena.binary(BinOp::Mul, x, yz).unwrap());
    }

    /// A random expression of width `bits`, mostly of the operations the search covers and of
    /// shapes it improves, over `syms`; its atoms may be anything, partial operations included.
    fn island(
        arena: &mut ExprArena,
        rng: &mut Rng,
        syms: &[ExprId],
        bits: u16,
        depth: u32,
    ) -> ExprId {
        if depth == 0 || rng.below(6) == 0 {
            return match rng.below(6) {
                0 => {
                    let v = [1, 2, 3, u64::MAX, rng.next()][rng.below(5) as usize];
                    let v = if bits >= 64 { v } else { v & ((1 << bits) - 1) };
                    arena.imm(v, bits).unwrap()
                }
                1 => build(arena, rng, syms, bits, 2),
                _ => syms[rng.below(syms.len() as u64) as usize],
            };
        }
        let d = depth - 1;
        const OPS: [BinOp; 6] = [
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::And,
            BinOp::Or,
            BinOp::Xor,
        ];
        match rng.below(8) {
            0 => {
                let v = island(arena, rng, syms, bits, d);
                let op = [UnOp::Neg, UnOp::Not][rng.below(2) as usize];
                arena.unop(op, v, bits).unwrap()
            }
            1 | 2 => {
                let a = island(arena, rng, syms, bits, d);
                let b = island(arena, rng, syms, bits, d);
                let c = island(arena, rng, syms, bits, d);
                let (outer, inner) = [
                    (BinOp::Add, BinOp::Mul),
                    (BinOp::Sub, BinOp::Mul),
                    (BinOp::Or, BinOp::And),
                    (BinOp::Xor, BinOp::And),
                ][rng.below(4) as usize];
                let ab = arena.binary(inner, a, b).unwrap();
                if rng.below(2) == 0 {
                    // Factoring: a * b + a * c.
                    let ac = arena.binary(inner, a, c).unwrap();
                    arena.binary(outer, ab, ac).unwrap()
                } else {
                    // Expanding to cancel: a * (b + c) - a * b.
                    let bc = arena.binary(BinOp::Add, b, c).unwrap();
                    let abc = arena.binary(BinOp::Mul, a, bc).unwrap();
                    arena.binary(BinOp::Sub, abc, ab).unwrap()
                }
            }
            _ => {
                let a = island(arena, rng, syms, bits, d);
                let b = island(arena, rng, syms, bits, d);
                arena.binary(OPS[rng.below(6) as usize], a, b).unwrap()
            }
        }
    }

    /// Random expressions, simplified and then searched: at every assignment of three symbols
    /// of widths 1 to 3 and at sampled wide ones, the searched root is defined exactly where
    /// the original is, with the same value, and it is never larger.
    #[test]
    fn saturation_keeps_the_meaning() {
        let mut changed = 0u32;
        for seed in 0..600u64 {
            let mut rng = Rng(0x5a70_0000 + seed);
            let bits = [1u16, 2, 3, 8, 13, 64, 100][(seed % 7) as usize];
            let mut arena = ExprArena::default();
            let syms: Vec<ExprId> = ["x", "y", "z"]
                .iter()
                .map(|&name| arena.named_symbol(name, bits).unwrap())
                .collect();
            let root = island(&mut arena, &mut rng, &syms, bits, 4);
            let simplified = arena.simplify(root).unwrap();
            let searched = arena.saturate(simplified).unwrap();
            if searched == simplified {
                continue;
            }
            changed += 1;
            assert!(
                no_larger(&arena, searched, simplified).unwrap(),
                "seed {seed}: {:?} grew into {:?}",
                arena.view(simplified),
                arena.view(searched)
            );
            let ids: Vec<SymbolId> = syms
                .iter()
                .map(|&s| arena.symbol_id(s).unwrap().unwrap())
                .collect();
            let exact = |v: u64| {
                let limbs = [v, v.rotate_left(13)];
                let n = usize::from(bits).div_ceil(64);
                let mut l = limbs[..n].to_vec();
                if !bits.is_multiple_of(64) {
                    l[n - 1] &= (1u64 << (bits % 64)) - 1;
                }
                ExactBitVec::new(bits, &l).unwrap()
            };
            let assignments: Vec<[u64; 3]> = if bits <= 3 {
                let n = 1u64 << bits;
                (0..n * n * n)
                    .map(|k| [k % n, (k / n) % n, k / (n * n)])
                    .collect()
            } else {
                (0..64)
                    .map(|_| [rng.next(), rng.next(), rng.next()])
                    .collect()
            };
            for values in assignments {
                let env: HashMap<SymbolId, ExactBitVec> = ids
                    .iter()
                    .zip(values)
                    .map(|(&id, v)| (id, exact(v)))
                    .collect();
                let mut memo = HashMap::new();
                let want = reference(&arena, &env, root, &mut memo);
                let got = reference(&arena, &env, searched, &mut memo);
                assert_eq!(
                    got.map(|v| v.limbs().to_vec()),
                    want.map(|v| v.limbs().to_vec()),
                    "seed {seed} at {values:x?}: {:?} became {:?}",
                    arena.view(root),
                    arena.view(searched)
                );
            }
        }
        assert!(
            changed > 90,
            "only {changed} roots searched to something cheaper"
        );
    }
}
