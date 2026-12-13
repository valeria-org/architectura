//! Independent symbolic execution experiments. The host owns operations,
//! edges and validation. The original diamond below remains the control
//! for scalar interop. See [borrowed] for the traversal comparison.

pub mod borrowed;
pub mod driver;
#[cfg(feature = "emitter")]
pub mod emitter;
#[cfg(feature = "live-llvm")]
pub mod live_llvm;
#[cfg(feature = "typed-pcode")]
pub mod typed_pcode;

use bitwright::memory::{Endian, Memory, Version};
use bitwright::prove::{Config, Limits as Search, Outcome, Question, Unknown};
use bitwright::{Context, Expr, SymbolKey, Width};

// With interop enabled the actual Architectura validator and this consumer
// use the same scalar operations, in the caller's single Bitwright context.
#[cfg(feature = "interop")]
use architectura::symex::guarded::Value;
#[cfg(not(feature = "interop"))]
mod direct;
#[cfg(not(feature = "interop"))]
use direct::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    SubNeg,
    BitSum,
    Div,
    PartialDiv,
    ZeroOnZero,
    Shift,
    TruncatedShift,
    UnsupportedCall,
}

/// Branch on the sign bit of x. Each arm computes an edge argument. The
/// positive arm also performs two stores. Both arms join before a second
/// conditional exit. An undiscovered successor carries the joined value.
#[derive(Clone, Copy, Debug)]
pub struct Diamond {
    pub yes: Op,
    pub no: Op,
    pub swap_stores: bool,
    pub successor: Option<u8>,
}

pub const BASE: Diamond = Diamond {
    yes: Op::Div,
    no: Op::Shift,
    swap_stores: false,
    successor: Some(1),
};

/// Shared deterministic job limits. The host also sets the expression
/// context cap and enforces a separate memory ceiling.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub steps: u32,
    pub visits: u32,
    pub memory_ops: u32,
    pub expressions: u32,
    pub circuit_nodes: usize,
    pub solver_slices: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            steps: 64,
            visits: 256,
            memory_ops: 512,
            expressions: 1024,
            circuit_nodes: 8192,
            solver_slices: 64,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub steps: u32,
    pub visits: u32,
    pub memory_ops: u32,
    pub forks: u32,
    pub expressions: usize,
    pub questions: u32,
    pub slices: u32,
    pub circuit_nodes: usize,
    pub conflicts: u64,
    pub propagations: u64,
    pub decisions: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Cancelled,
    Steps,
    Visits,
    Memory,
    #[cfg(feature = "emitter")]
    LiftLimit(architectura::core::LimitExceeded),
    MissingCoverage,
    MissingDefinition,
    StaleFrontier,
    Expressions,
    Circuit,
    Search,
    Unsupported,
    Unresolved,
    Backend,
    BadWitness,
}

impl From<bitwright::Error> for Stop {
    fn from(error: bitwright::Error) -> Self {
        match error {
            bitwright::Error::ArenaFull { .. } => Self::Expressions,
            _ => Self::Backend,
        }
    }
}

#[cfg(feature = "interop")]
impl From<architectura::symex::ExprError> for Stop {
    fn from(error: architectura::symex::ExprError) -> Self {
        match error {
            architectura::symex::ExprError::NodeBudgetExceeded { .. } => Self::Expressions,
            _ => Self::Backend,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Input {
    pub x: u8,
    pub d: u8,
    pub count: u16,
}

impl Input {
    // Eliminated symbols can be completed with zero because the interpreter
    // checks the completed input. Never narrow a malformed assignment.
    fn from_model(model: Vec<(SymbolKey, bitwright::BitVec)>) -> Result<Self, Stop> {
        let mut input = Self::default();
        for (key, value) in model {
            let n = value.to_u64().ok_or(Stop::BadWitness)?;
            match (key, value.width()) {
                (SymbolKey::U64(0), Width::W8) => input.x = n as u8,
                (SymbolKey::U64(1), Width::W8) => input.d = n as u8,
                (SymbolKey::U64(2), Width::W16) => input.count = n as u16,
                _ => return Err(Stop::BadWitness),
            }
        }
        Ok(input)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Equal,
    Different(Input),
    /// The replay differs at a partial observation. Discovery can change it.
    InconclusiveWithOpenEdge(Input),
    Unknown(Stop),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    pub verdict: Verdict,
    pub work: Work,
}

/// A concrete interpreter independent of the expression and proof engines.
/// None for the value denotes invalid execution. The cut is a separate
/// observable, even when both branches produce identical bits.
#[derive(Debug, PartialEq, Eq)]
pub struct Observation {
    pub at_cut: bool,
    pub payload: Option<u8>,
    pub cells: [u8; 2],
}

pub fn interpret(ir: Diamond, input: Input) -> Result<Observation, Stop> {
    let Input { x, d, count } = input;
    let mut cells = [x, d];
    let yes = x < 128;
    if yes {
        let p = usize::from(x & 1);
        if ir.swap_stores {
            cells[0] = 90;
            cells[p] = 165;
        } else {
            cells[p] = 165;
            cells[0] = 90;
        }
    }
    let payload = match if yes { ir.yes } else { ir.no } {
        Op::Add | Op::SubNeg | Op::BitSum => Some(x.wrapping_add(d)),
        Op::Div => Some(x.checked_div(d).unwrap_or(u8::MAX)),
        Op::PartialDiv => x.checked_div(d),
        Op::ZeroOnZero => Some(x.checked_div(d).unwrap_or(0)),
        Op::Shift => Some(x.checked_shl(u32::from(count)).unwrap_or(0)),
        Op::TruncatedShift => Some(x.checked_shl(u32::from(count as u8)).unwrap_or(0)),
        Op::UnsupportedCall => return Err(Stop::Unsupported),
    };
    let at_cut = d == 1 && ir.successor.is_none();
    let extra = if d == 1 { ir.successor.unwrap_or(0) } else { 0 };
    Ok(Observation {
        at_cut,
        payload: payload.map(|y| y.wrapping_add(extra)),
        cells,
    })
}

pub struct Budget<'a> {
    pub limits: Limits,
    pub work: Work,
    pub cancelled: &'a mut dyn FnMut(&Work) -> bool,
}

impl Budget<'_> {
    fn undecided(
        &mut self,
        cx: &Context,
        reason: &Unknown,
        prior_nodes: usize,
        observe: &mut dyn FnMut(&Context, &Unknown),
    ) -> Stop {
        observe(cx, reason);
        match reason.reason() {
            Unknown::Budget { .. } => Stop::Search,
            Unknown::TooLarge { nodes } => {
                self.work.circuit_nodes = self
                    .work
                    .circuit_nodes
                    .max(prior_nodes.saturating_add(*nodes));
                Stop::Circuit
            }
            _ => Stop::Unsupported,
        }
    }

    pub fn poll(&mut self, cx: &Context) -> Result<(), Stop> {
        self.work.expressions = cx.len();
        if self.work.expressions > self.limits.expressions as usize {
            return Err(Stop::Expressions);
        }
        if (self.cancelled)(&self.work) {
            return Err(Stop::Cancelled);
        }
        Ok(())
    }

    pub fn visit(&mut self, cx: &Context) -> Result<(), Stop> {
        self.poll(cx)?;
        if self.work.visits >= self.limits.visits {
            return Err(Stop::Visits);
        }
        self.work.visits += 1;
        Ok(())
    }

    pub fn memory(&mut self, cx: &Context) -> Result<(), Stop> {
        self.poll(cx)?;
        if self.work.memory_ops >= self.limits.memory_ops {
            return Err(Stop::Memory);
        }
        self.work.memory_ops += 1;
        Ok(())
    }

    pub fn step(&mut self, cx: &Context) -> Result<(), Stop> {
        self.poll(cx)?;
        if self.work.steps >= self.limits.steps {
            return Err(Stop::Steps);
        }
        self.work.steps += 1;
        Ok(())
    }
}

struct Inputs {
    x: Expr,
    d: Expr,
    count: Expr,
    zero: Expr,
    one: Expr,
    yes: Expr,
    taken: Expr,
    other: Expr,
    initial: Version,
}

impl Inputs {
    fn new(cx: &mut Context, memory: &mut Memory, b: &mut Budget<'_>) -> Result<Self, Stop> {
        let x = cx.symbol(SymbolKey::U64(0), Width::W8)?;
        let d = cx.symbol(SymbolKey::U64(1), Width::W8)?;
        let count = cx.symbol(SymbolKey::U64(2), Width::W16)?;
        let zero = cx.zero(Width::W8)?;
        let one = cx.one(Width::W8)?;
        let high = cx.constant_u64(Width::W8, 128)?;
        let yes = cx.ult(x, high)?;
        let taken = cx.eq(d, one)?;
        let other = cx.not(taken)?;
        b.memory(cx)?;
        let initial = memory.store(cx, memory.initial(), zero, x)?;
        b.memory(cx)?;
        let initial = memory.store(cx, initial, one, d)?;
        Ok(Self {
            x,
            d,
            count,
            zero,
            one,
            yes,
            taken,
            other,
            initial,
        })
    }

    fn lower(&self, cx: &mut Context, op: Op) -> Result<Value, Stop> {
        Ok(Value::total(match op {
            Op::Add => cx.add(self.x, self.d)?,
            Op::BitSum => {
                let different = cx.xor(self.x, self.d)?;
                let common = cx.and(self.x, self.d)?;
                let carry = cx.shl(common, self.one)?;
                cx.add(different, carry)?
            }
            Op::SubNeg => {
                let neg = cx.neg(self.d)?;
                cx.sub(self.x, neg)?
            }
            // Host integer division by zero returns all ones.
            Op::Div => cx.udiv(self.x, self.d)?,
            Op::PartialDiv => return partial_div(cx, self.x, self.d),
            Op::ZeroOnZero => {
                let bad = cx.eq(self.d, self.zero)?;
                let q = cx.udiv(self.x, self.d)?;
                cx.select(bad, self.zero, q)?
            }
            Op::Shift => total_shl(cx, self.x, self.count)?,
            Op::TruncatedShift => {
                let n = cx.trunc(self.count, Width::W8)?;
                cx.shl(self.x, n)?
            }
            Op::UnsupportedCall => return Err(Stop::Unsupported),
        }))
    }
}

/// Check the original count before narrowing. A narrower count is unsigned.
pub fn total_shl(cx: &mut Context, x: Expr, n: Expr) -> Result<Expr, Stop> {
    let (w, c) = (cx.width(x)?, cx.width(n)?);
    Ok(match c.bits().cmp(&w.bits()) {
        std::cmp::Ordering::Less => {
            let count = cx.zext(n, w)?;
            cx.shl(x, count)?
        }
        std::cmp::Ordering::Equal => cx.shl(x, n)?,
        std::cmp::Ordering::Greater => {
            let limit = cx.constant_u64(c, u64::from(w.bits()))?;
            let in_range = cx.ult(n, limit)?;
            let count = cx.trunc(n, w)?;
            let shifted = cx.shl(x, count)?;
            let zero = cx.zero(w)?;
            cx.select(in_range, shifted, zero)?
        }
    })
}

#[cfg(feature = "interop")]
fn partial_div(cx: &mut Context, x: Expr, d: Expr) -> Result<Value, Stop> {
    use architectura::core::BinOp;
    Value::architectural_binary(cx, BinOp::UDiv, Value::total(x), Value::total(d))?
        .ok_or(Stop::Unsupported)
}

#[cfg(not(feature = "interop"))]
use direct::partial_div;

/// The join survives discovery of a successor. Only the newly discovered
/// block needs lowering. The original memory versions belong to the host.
#[derive(Clone, Copy)]
struct Frontier {
    value: Value,
    cells: [Expr; 2],
    successor: Option<Value>,
}

impl Frontier {
    fn lower(
        cx: &mut Context,
        memory: &mut Memory,
        i: &Inputs,
        ir: Diamond,
        b: &mut Budget<'_>,
    ) -> Result<Self, Stop> {
        b.visit(cx)?;
        b.step(cx)?;
        let yes = i.lower(cx, ir.yes)?;
        b.step(cx)?;
        let p = cx.and(i.x, i.one)?;
        let first = (p, cx.constant_u64(Width::W8, 165)?);
        let last = (i.zero, cx.constant_u64(Width::W8, 90)?);
        let writes = if ir.swap_stores {
            [last, first]
        } else {
            [first, last]
        };
        let mut written = i.initial;
        for (addr, value) in writes {
            b.step(cx)?;
            b.memory(cx)?;
            written = memory.store(cx, written, addr, value)?;
        }
        b.step(cx)?;
        let no = i.lower(cx, ir.no)?;
        b.step(cx)?;
        let value = Value::merge(cx, Value::total(i.yes), yes, no)?;
        b.step(cx)?;
        b.memory(cx)?;
        let joined = memory.merge(cx, i.yes, written, i.initial)?;
        b.step(cx)?;
        b.memory(cx)?;
        let first = memory.load(cx, joined, i.zero, 1)?;
        b.memory(cx)?;
        let cells = [first, memory.load(cx, joined, i.one, 1)?];
        let mut state = Self {
            value,
            cells,
            successor: None,
        };
        if let Some(add) = ir.successor {
            state.extend(cx, add, b)?;
        }
        Ok(state)
    }

    fn extend(&mut self, cx: &mut Context, add: u8, b: &mut Budget<'_>) -> Result<(), Stop> {
        b.visit(cx)?;
        b.step(cx)?;
        let k = cx.constant_u64(Width::W8, u64::from(add))?;
        let bits = cx.add(self.value.bits(), k)?;
        self.successor = Some(match self.value.invalid() {
            Some(g) => Value::partial(cx, bits, g)?,
            None => Value::total(bits),
        });
        Ok(())
    }

    fn mismatch(
        self,
        cx: &mut Context,
        i: &Inputs,
        rhs: Self,
        b: &mut Budget<'_>,
    ) -> Result<Expr, Stop> {
        b.step(cx)?;
        let mut diff = self.value.differs(cx, i.other, rhs.value, i.other)?;
        b.step(cx)?;
        // A missing edge is an observable cut. Compare the argument at that
        // cut, even though its continuation is unknown.
        let edge = match (self.successor, rhs.successor) {
            (Some(l), Some(r)) => l.differs(cx, i.taken, r, i.taken)?,
            (None, None) => self.value.differs(cx, i.taken, rhs.value, i.taken)?,
            _ => i.taken,
        };
        diff = cx.or(diff, edge)?;
        for (l, r) in self.cells.into_iter().zip(rhs.cells) {
            b.step(cx)?;
            let changed = cx.ne(l, r)?;
            diff = cx.or(diff, changed)?;
        }
        Ok(diff)
    }
}

pub type Model = Vec<(SymbolKey, bitwright::BitVec)>;

/// Return a counterexample to agreement, or None after a completed proof.
/// The host must replay the model against its own concrete semantics.
/// The scalar result cannot carry an array assignment, so a refutation
/// requiring one is inconclusive.
pub fn solve(cx: &mut Context, mismatch: Expr, b: &mut Budget<'_>) -> Result<Option<Model>, Stop> {
    solve_observing(cx, mismatch, b, &mut |_, _| {})
}

/// As in [solve], with access to each undecided slice and its live guard.
pub fn solve_observing(
    cx: &mut Context,
    mismatch: Expr,
    b: &mut Budget<'_>,
    observe: &mut dyn FnMut(&Context, &Unknown),
) -> Result<Option<Model>, Stop> {
    b.step(cx)?;
    if b.work.circuit_nodes >= b.limits.circuit_nodes {
        return Err(Stop::Circuit);
    }
    if b.work.slices >= b.limits.solver_slices {
        return Err(Stop::Search);
    }
    // Construction is one non-preemptible unit. Disable speculative pre-solving.
    let mut cfg = Config::default();
    cfg.max_nodes = b.limits.circuit_nodes - b.work.circuit_nodes;
    cfg.simplify = false;
    cfg.samples = 0;
    cfg.early_enumeration_bits = 0;
    cfg.case_splits = 0;
    cfg.sweeping = false;
    cfg.escalation = false;
    cfg.algebra_work = 0;
    cfg.opaque_checks = false;
    cfg.respell = false;
    cfg.affine_bits_max_bits = 0;
    let property = cx.not(mismatch)?;
    b.work.questions += 1;
    let mut question = Question::valid(cx, property, &cfg)?;
    let previous = b.work;
    b.work.circuit_nodes += question.stats().nodes;
    while b.work.slices < b.limits.solver_slices {
        b.poll(cx)?;
        b.work.slices += 1;
        let answer = question.solve(
            cx,
            Search {
                conflicts: 128,
                propagations: 2048,
            },
        )?;
        let stats = question.stats();
        b.work.circuit_nodes = previous.circuit_nodes + stats.nodes;
        b.work.propagations = previous.propagations + stats.propagations;
        b.work.conflicts = previous.conflicts + stats.conflicts;
        b.work.decisions = previous.decisions + stats.decisions;
        if let Outcome::Unknown(reason) = answer {
            let stop = b.undecided(cx, &reason, previous.circuit_nodes, observe);
            b.poll(cx)?;
            if stop == Stop::Search {
                continue;
            }
            return Err(stop);
        }
        b.poll(cx)?;
        match answer {
            Outcome::Proved(_) => return Ok(None),
            Outcome::Refuted(_) if question.array_model().is_some() => {
                return Err(Stop::Unsupported)
            }
            Outcome::Refuted(model) => return Ok(Some(model)),
            _ => return Err(Stop::Unsupported),
        }
    }
    Err(Stop::Search)
}

fn run(
    cx: &mut Context,
    l: Diamond,
    r: Diamond,
    b: &mut Budget<'_>,
    observe: &mut dyn FnMut(&Context, &Unknown),
) -> Result<Verdict, Stop> {
    b.step(cx)?;
    // Cells 0 and 1 are seeded from x and d. Every address is 0, 1 or x&1.
    // State outside this two-cell fixture is explicitly zero so a symbolic
    // read-through during a merge cannot invent additional model inputs.
    let mut memory = Memory::new("bytes", Width::W8, Width::W8, Endian::Little).zeroed();
    let inputs = Inputs::new(cx, &mut memory, b)?;
    let left = Frontier::lower(cx, &mut memory, &inputs, l, b)?;
    let right = Frontier::lower(cx, &mut memory, &inputs, r, b)?;
    let mismatch = left.mismatch(cx, &inputs, right, b)?;
    let verdict = match solve_observing(cx, mismatch, b, observe)? {
        None => Verdict::Equal,
        Some(model) => Verdict::Different(Input::from_model(model)?),
    };
    let incomplete = l.successor.is_none() || r.successor.is_none();
    match verdict {
        Verdict::Different(w) => {
            let mut replay = |graph: Diamond| {
                b.visit(cx)?;
                b.step(cx)?;
                if w.x < 128 {
                    b.memory(cx)?;
                    b.memory(cx)?;
                }
                if w.d == 1 && graph.successor.is_some() {
                    b.visit(cx)?;
                }
                interpret(graph, w)
            };
            if replay(l)? == replay(r)? {
                return Err(Stop::BadWitness);
            }
            Ok(if incomplete {
                Verdict::InconclusiveWithOpenEdge(w)
            } else {
                verdict
            })
        }
        Verdict::Equal if incomplete => Err(Stop::Unresolved),
        _ => Ok(verdict),
    }
}

/// Each request uses a fresh host context. The same context and initial memory
/// serve both sides, the guarded operations and the solver. No internal workers.
pub fn compare(
    l: Diamond,
    r: Diamond,
    limits: Limits,
    cancel: impl FnMut(&Work) -> bool,
) -> Report {
    compare_observing(l, r, limits, cancel, |_, _| {})
}

/// Inspect each undecided slice, including any guard and its exactness, in
/// the original context before cancellation, resumption or teardown.
pub fn compare_observing(
    l: Diamond,
    r: Diamond,
    limits: Limits,
    mut cancel: impl FnMut(&Work) -> bool,
    mut observe_unknown: impl FnMut(&Context, &Unknown),
) -> Report {
    let mut b = Budget {
        limits,
        work: Work::default(),
        cancelled: &mut cancel,
    };
    let mut cx = Context::new();
    cx.set_max_nodes(limits.expressions);
    let answer = run(&mut cx, l, r, &mut b, &mut observe_unknown);
    let verdict = b.poll(&cx).and(answer).unwrap_or_else(Verdict::Unknown);
    Report {
        verdict,
        work: b.work,
    }
}

#[cfg(test)]
mod tests;
