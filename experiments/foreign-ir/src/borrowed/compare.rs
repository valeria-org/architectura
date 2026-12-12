use super::{
    execute::{Exit, Visitor},
    *,
};
use crate::{solve, Budget, Stop, Value, Work};
use bitwright::{
    memory::{Endian, Memory},
    SymbolKey,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Equal,
    Different(Input),
    /// A replayed observation differs, but at least one search is open.
    /// This is evidence for discovery, never a whole-program verdict.
    InconclusiveWithOpenEdge(Input),
    Unknown(Stop),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub decision: Decision,
    pub work: Work,
}

fn difference(
    cx: &mut Context,
    a: &Observation<Expr, Value>,
    b: &Observation<Expr, Value>,
    budget: &mut Budget<'_>,
) -> Result<Expr, Stop> {
    let mut diff = cx.bool(false)?;
    if a.destination != b.destination
        || a.open_choices != b.open_choices
        || a.accesses.len() != b.accesses.len()
    {
        return Ok(cx.bool(true)?);
    }
    match (a.live, b.live) {
        (Some(l), Some(r)) => {
            let reached = cx.bool(true)?;
            for (x, y) in l.into_iter().zip(r) {
                let changed = x.differs(cx, reached, y, reached)?;
                diff = cx.or(diff, changed)?;
            }
        }
        (None, None) => {}
        _ => return Ok(cx.bool(true)?),
    }
    for (x, y) in a.cells.into_iter().zip(b.cells) {
        let changed = cx.ne(x, y)?;
        diff = cx.or(diff, changed)?;
    }
    for (l, r) in a.accesses.iter().zip(&b.accesses) {
        budget.step(cx)?;
        let (p, x, q, y) = match (l, r) {
            (Access::Read(p, x), Access::Read(q, y))
            | (Access::Write(p, x), Access::Write(q, y)) => (*p, *x, *q, *y),
            _ => return Ok(cx.bool(true)?),
        };
        let addr = cx.ne(p, q)?;
        let data = cx.ne(x, y)?;
        let changed = cx.or(addr, data)?;
        diff = cx.or(diff, changed)?;
    }
    Ok(diff)
}

pub(super) fn mismatch(
    cx: &mut Context,
    left: &[Exit],
    right: &[Exit],
    b: &mut Budget<'_>,
    times: &mut Timings,
) -> Result<Expr, Stop> {
    // Paths within each run partition the declared input domain, including
    // faults. Check coverage independently of equality on the intersections.
    let mut diff = cx.bool(false)?;
    for paths in [left, right] {
        let mut covered = cx.bool(false)?;
        for e in paths {
            b.step(cx)?;
            covered = cx.or(covered, e.guard)?;
        }
        let missing = cx.not(covered)?;
        diff = cx.or(diff, missing)?;
    }
    if !cx.as_const(diff)?.is_some_and(|v| v.is_zero()) {
        let start = times.start();
        let coverage = solve(cx, diff, b);
        times.proof += Timings::elapsed(start);
        if coverage?.is_some() {
            return Err(Stop::MissingCoverage);
        }
    }
    diff = cx.bool(false)?;
    for l in left {
        for r in right {
            b.step(cx)?;
            let both = cx.and(l.guard, r.guard)?;
            if cx.as_const(both)?.is_some_and(|v| v.is_zero()) {
                continue;
            }
            let delta = difference(cx, &l.observation, &r.observation, b)?;
            let delta = cx.and(both, delta)?;
            diff = cx.or(diff, delta)?;
        }
    }
    Ok(diff)
}

fn run(
    cx: &mut Context,
    l: Graph<'_>,
    r: Graph<'_>,
    strategy: Strategy,
    b: &mut Budget<'_>,
    times: &mut Timings,
) -> Result<Decision, Stop> {
    b.step(cx)?;
    let mut memory = Memory::new("bytes", Width::W8, Width::W8, Endian::Little).zeroed();
    let x = cx.symbol(SymbolKey::U64(0), Width::W8)?;
    let y = cx.symbol(SymbolKey::U64(1), Width::W8)?;
    let count = cx.symbol(SymbolKey::U64(2), Width::W16)?;
    let zero = cx.zero(Width::W8)?;
    let one = cx.one(Width::W8)?;
    b.memory(cx)?;
    let first = memory.store(cx, memory.initial(), zero, x)?;
    b.memory(cx)?;
    let initial = memory.store(cx, first, one, y)?;
    let start = times.start();
    let mut execute = |graph: Graph<'_>, discover: bool| -> Result<_, Stop> {
        let mut visitor = Visitor {
            graph: if discover {
                Graph {
                    prefix: graph.prefix,
                    discovered: None,
                }
            } else {
                graph
            },
            mode: strategy.mode,
            memory: &mut memory,
            count,
            times,
        };
        let mut paths = visitor.start([x, y, zero], initial, cx, b)?;
        visitor.cuts(&mut paths, cx, b)?;
        if discover {
            visitor.discover(&mut paths, graph, cx, b)?;
            visitor.cuts(&mut paths, cx, b)?;
        }
        Ok(paths)
    };
    let paths = execute(l, strategy.discover_left)
        .and_then(|left| execute(r, false).map(|right| (left, right)));
    times.execution += Timings::elapsed(start);
    let (left, right) = paths?;
    let start = times.start();
    let prior = times.proof;
    let diff = mismatch(cx, &left.exits, &right.exits, b, times)?;
    times.observations += Timings::elapsed(start).saturating_sub(times.proof - prior);
    let start = times.start();
    let answer = solve(cx, diff, b);
    times.proof += Timings::elapsed(start);
    let incomplete = !left.open.is_empty() || !right.open.is_empty();
    if let Some(model) = answer? {
        let start = times.start();
        let i = Input::try_from(model)?;
        let visits = b.limits.visits;
        let mut replay = |graph| {
            concrete::replay(graph, &i, visits, |charge| match charge {
                concrete::Charge::Visit => b.visit(cx),
                concrete::Charge::Step => b.step(cx),
                concrete::Charge::Memory => b.memory(cx),
            })
        };
        if replay(l)? == replay(r)? {
            return Err(Stop::BadWitness);
        }
        times.replay += Timings::elapsed(start);
        return Ok(if incomplete {
            Decision::InconclusiveWithOpenEdge(i)
        } else {
            Decision::Different(i)
        });
    }
    if incomplete {
        return Err(Stop::Unresolved);
    }
    Ok(Decision::Equal)
}

/// Compare a resumed left run against a fresh right run when requested.
#[derive(Clone, Copy)]
pub struct Strategy {
    pub mode: Mode,
    pub discover_left: bool,
}

impl From<Mode> for Strategy {
    fn from(mode: Mode) -> Self {
        Self {
            mode,
            discover_left: false,
        }
    }
}

/// One job and one caller-owned context for both sides. Site numbers in
/// these synthetic graphs explicitly declare corresponding choice streams.
pub fn compare(
    l: Graph<'_>,
    r: Graph<'_>,
    strategy: impl Into<Strategy>,
    limits: Limits,
    mut cancel: impl FnMut(&Work) -> bool,
    times: &mut Timings,
) -> Report {
    let mut cx = Context::new();
    cx.set_max_nodes(limits.expressions);
    let mut b = Budget {
        limits,
        work: Work::default(),
        cancelled: &mut cancel,
    };
    let answer = run(&mut cx, l, r, strategy.into(), &mut b, times);
    let decision = b.poll(&cx).and(answer).unwrap_or_else(Decision::Unknown);
    Report {
        decision,
        work: b.work,
    }
}
