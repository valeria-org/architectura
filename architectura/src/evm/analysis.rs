//! Jump-target resolution: a sound value-set analysis of the operand stack.
//!
//! An EVM `JUMP` takes its destination from the stack, and a destination that
//! is not a `JUMPDEST` halts. The lifted semantics make that exact: a jump
//! dispatches over a target set and sends every other value to `BAD_JUMP`
//! (see `route.rs`). This pass supplies the target set, and it must never
//! miss a destination execution can reach, or the lift would send a valid
//! jump to `BAD_JUMP`.
//!
//! The analysis is an abstract interpretation from offset 0 whose values are
//! either a finite set of constants below `2^64` or `Top` (any value).
//! Constants come from `PUSHn`, `PC`, and `CODESIZE`, move through `DUPn`,
//! `SWAPn`, and `POP`, and combine through `AND`, `OR`, `ADD`, and `SUB`;
//! every other result, and anything loaded from memory or storage, is
//! `Top`. A `Top` destination may be any `JUMPDEST`. Solidity and Vyper
//! push internal return addresses and function entries as constants, so
//! almost every jump resolves to the few destinations it really has.
//!
//! States are kept at basic-block entries, per stack height and per
//! *return-address signature*: the positions that hold exactly one
//! `JUMPDEST` constant, which in compiled code are the return addresses of
//! the internal calls in progress. States that agree on the signature are
//! joined pointwise (they differ only in data); states that disagree belong
//! to different callers and stay apart, so the return of an internal
//! function called from many sites resolves each caller's continuation to
//! that caller alone. Past [`AnalysisLimits::contexts`] signatures at one
//! (block, height), every state there is joined. When the whole run exceeds
//! its work budget the analysis restarts in a coarse mode that joins every
//! stack reaching a block, aligned at the top, which is cheap and still
//! sound.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::rc::Rc;

use architectura_core::OperandStackEffect;
use evm_disassembler::Opcode;

use crate::evm::code::{EvmCode, RawOp};
use crate::evm::normalize::route_of;
use crate::evm::route::{Op, Route};
use crate::evm::STACK_LIMIT;

/// Bounds on the jump-target analysis. Every setting trades precision or
/// time; none affects soundness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnalysisLimits {
    /// How many of the innermost return addresses on the stack distinguish
    /// one calling context from another (the `k` of a k-limited call-string
    /// analysis). Deeper return addresses are joined like data.
    pub call_depth: usize,
    /// Calling contexts kept apart at one (block, stack height) before the
    /// outermost return address of each is dropped, one at a time.
    pub contexts: usize,
    /// The largest set of `JUMPDEST` constants one stack value holds before
    /// it becomes `Top`.
    pub max_values: usize,
    /// The largest constant set one stack value holds before it becomes
    /// `Top` when any constant in it is not a `JUMPDEST`. Such values only
    /// matter to jumps through arithmetic on them, and a small bound keeps
    /// a loop counter from climbing one constant per iteration.
    pub max_data_values: usize,
    /// Stack words the precise mode may process in total before it gives up
    /// and the coarse mode runs instead.
    pub work_budget: usize,
}

impl Default for AnalysisLimits {
    fn default() -> Self {
        Self {
            call_depth: 16,
            contexts: 64,
            max_values: 1024,
            max_data_values: 8,
            work_budget: 64 << 20,
        }
    }
}

/// What the analysis found at one `JUMP` or `JUMPI`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JumpTargets {
    /// Every `JUMPDEST` the destination may be. Empty when every possible
    /// destination is invalid.
    pub targets: BTreeSet<u32>,
    /// False when the destination could be any value, so `targets` is every
    /// `JUMPDEST` in the code.
    pub resolved: bool,
}

/// Reachable real block leaders, by byte offset. Each list is ordered by
/// entry height, then by signature. These are abstract contexts, not calls.
pub type BlockContexts = BTreeMap<u32, Vec<BlockContext>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockContext {
    /// Exact number of words on entry to the block, not at the jump.
    pub entry_height: u16,
    /// Known `(zero_based_slot_from_bottom, JUMPDEST_offset)` pairs, nearest
    /// the top first. Other slots are unconstrained by this signature.
    pub jumpdest_slots: Vec<(u16, u32)>,
    /// Target operand just before an executable terminal JUMP/JUMPI. None
    /// for fallthrough, halt, or a path stopped by a definite stack fault.
    pub jump: Option<ContextJump>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextJump {
    pub offset: u32,
    /// Applies only to the taken edge of JUMPI. No condition or gas
    /// feasibility is claimed.
    pub destination: ContextDestination,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextDestination {
    /// Every JUMPDEST and BAD_JUMP must be considered.
    Unknown,
    /// Overapproximation, not a promise that any one edge can execute.
    Finite {
        /// Sorted, distinct valid byte offsets.
        targets: Vec<u32>,
        /// At least one abstract operand is not a JUMPDEST.
        may_be_invalid: bool,
    },
}

/// The result of the analysis.
#[derive(Clone, Debug)]
pub(crate) struct Analysis {
    /// Indices into [`EvmCode::ops`] that some execution reaches.
    pub reachable: Vec<bool>,
    /// The targets of each reachable `JUMP`/`JUMPI`, by op index.
    pub jumps: HashMap<usize, JumpTargets>,
    /// Whether the precise mode finished within its budget.
    pub precise: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Val {
    Top,
    Const(u64),
    /// Sorted, deduplicated, at least two elements.
    Set(Rc<[u64]>),
}

impl Val {
    fn values(&self) -> Option<&[u64]> {
        match self {
            Val::Top => None,
            Val::Const(value) => Some(std::slice::from_ref(value)),
            Val::Set(values) => Some(values),
        }
    }

    fn from_set(mut values: Vec<u64>, bounds: &Bounds<'_>) -> Val {
        values.sort_unstable();
        values.dedup();
        match values.len() {
            0 => Val::Top,
            1 => Val::Const(values[0]),
            n if n > bounds.max_values => Val::Top,
            n if n > bounds.max_data_values
                && values.iter().any(|&value| !bounds.is_jumpdest(value)) =>
            {
                Val::Top
            }
            _ => Val::Set(values.into()),
        }
    }

    fn join(&self, other: &Val, bounds: &Bounds<'_>) -> Val {
        if self == other {
            return self.clone();
        }
        match (self.values(), other.values()) {
            (Some(a), Some(b)) => Val::from_set(a.iter().chain(b).copied().collect(), bounds),
            _ => Val::Top,
        }
    }

    fn combine(
        &self,
        other: &Val,
        bounds: &Bounds<'_>,
        f: impl Fn(u64, u64) -> Option<u64>,
    ) -> Val {
        let (Some(a), Some(b)) = (self.values(), other.values()) else {
            return Val::Top;
        };
        if a.len().saturating_mul(b.len()) > bounds.max_values {
            return Val::Top;
        }
        let mut out = Vec::with_capacity(a.len() * b.len());
        for &x in a {
            for &y in b {
                match f(x, y) {
                    Some(value) => out.push(value),
                    None => return Val::Top,
                }
            }
        }
        Val::from_set(out, bounds)
    }
}

/// The lattice's bounds: how large a constant set may grow.
struct Bounds<'a> {
    max_values: usize,
    max_data_values: usize,
    /// `JUMPDEST` membership by offset.
    jumpdest: &'a [bool],
}

impl Bounds<'_> {
    fn is_jumpdest(&self, value: u64) -> bool {
        usize::try_from(value)
            .ok()
            .and_then(|value| self.jumpdest.get(value))
            .copied()
            .unwrap_or(false)
    }
}

/// An abstract stack, bottom first. In the precise mode it is the whole
/// stack; in the coarse mode it is the known top of it, and `complete`
/// says whether anything lies below.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Stack {
    vals: Vec<Val>,
    complete: bool,
}

impl Stack {
    fn peek(&self, depth: usize) -> Val {
        self.vals
            .len()
            .checked_sub(depth + 1)
            .map_or(Val::Top, |index| self.vals[index].clone())
    }

    fn push(&mut self, value: Val) {
        self.vals.push(value);
    }
}

/// The states kept at one (block, height): one joined state per
/// return-address signature, where a signature keeps the `depth` innermost
/// return addresses.
struct Classes {
    depth: usize,
    states: HashMap<Signature, Rc<Stack>>,
}

/// The stack positions that hold exactly one `JUMPDEST` constant, and that
/// constant: in compiled code, the return addresses of the internal calls
/// in progress, innermost (nearest the top) first. States with different
/// signatures belong to different callers and are never joined, so a
/// return jumps back only to where its own caller's state says.
type Signature = Vec<(u16, u32)>;

fn signature(stack: &Stack, jumpdest: &[bool], depth: usize) -> Signature {
    stack
        .vals
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(position, value)| match value {
            Val::Const(value) => usize::try_from(*value)
                .ok()
                .filter(|&value| jumpdest.get(value).copied().unwrap_or(false))
                .map(|value| (position as u16, value as u32)),
            _ => None,
        })
        .take(depth)
        .collect()
}

struct Budget {
    remaining: usize,
}

impl Budget {
    fn spend(&mut self, words: usize) -> bool {
        match self.remaining.checked_sub(words + 1) {
            Some(rest) => {
                self.remaining = rest;
                true
            }
            None => false,
        }
    }
}

/// Runs the analysis over `code`.
pub(crate) fn analyze(
    code: &EvmCode,
    limits: &AnalysisLimits,
    contexts: Option<&mut BlockContexts>,
) -> Analysis {
    let mut budget = Budget {
        remaining: limits.work_budget,
    };
    if let Some(analysis) = run(code, limits, Mode::Precise, &mut budget, contexts) {
        return analysis;
    }
    let mut unlimited = Budget {
        remaining: usize::MAX,
    };
    run(code, limits, Mode::Coarse, &mut unlimited, None).expect("the coarse mode has no budget")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Precise,
    Coarse,
}

/// Whether execution never continues to the next instruction.
pub(crate) fn ends_flow(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::STOP
            | Opcode::RETURN
            | Opcode::REVERT
            | Opcode::INVALID
            | Opcode::SELFDESTRUCT
            | Opcode::JUMP
    )
}

/// Exactly the offsets at which the analysis accepts incoming stacks.
pub(crate) fn is_block_leader(ops: &[RawOp], index: usize) -> bool {
    index == 0 || ops[index].opcode == Opcode::JUMPDEST || ops[index - 1].opcode == Opcode::JUMPI
}

struct Run<'c> {
    bounds: &'c Bounds<'c>,
    limits: &'c AnalysisLimits,
    mode: Mode,
    classes: HashMap<(usize, usize), Classes>,
    work: VecDeque<(usize, Rc<Stack>)>,
}

fn run(
    code: &EvmCode,
    limits: &AnalysisLimits,
    mode: Mode,
    budget: &mut Budget,
    contexts: Option<&mut BlockContexts>,
) -> Option<Analysis> {
    let ops = code.ops();
    let leader: Vec<_> = (0..ops.len()).map(|i| is_block_leader(ops, i)).collect();
    let mut reachable = vec![false; ops.len()];
    let mut jumps: HashMap<usize, JumpTargets> = HashMap::new();
    let mut jumpdest = vec![false; code.len()];
    for &offset in code.jumpdests() {
        jumpdest[offset as usize] = true;
    }
    let bounds = Bounds {
        max_values: limits.max_values,
        max_data_values: limits.max_data_values,
        jumpdest: &jumpdest,
    };
    let mut state = Run {
        bounds: &bounds,
        limits,
        mode,
        classes: HashMap::new(),
        work: VecDeque::new(),
    };
    state.admit(
        0,
        Rc::new(Stack {
            vals: Vec::new(),
            complete: true,
        }),
    );

    while let Some((start, entry)) = state.work.pop_front() {
        let mut stack = (*entry).clone();
        let exit = walk_block(
            code,
            &bounds,
            &leader,
            mode,
            start,
            &mut stack,
            |index, height| {
                reachable[index] = true;
                budget.spend(height)
            },
        )?;
        match exit {
            BlockExit::Next(index) => state.admit(index, Rc::new(stack)),
            BlockExit::Halt(index) => {
                if matches!(ops[index].opcode, Opcode::JUMP | Opcode::JUMPI) {
                    // All inputs seen so far may have underflowed here.
                    jumps.entry(index).or_insert_with(empty_targets);
                }
            }
            BlockExit::Jump(index, destination) => {
                let record = jumps.entry(index).or_insert_with(empty_targets);
                let next = Rc::new(stack);
                let mut admit_target = |offset| {
                    record.targets.insert(offset);
                    let target = code.op_index_at(offset).expect("JUMPDEST instruction");
                    state.admit(target, next.clone());
                };
                match destination.values() {
                    Some(values) => {
                        for offset in valid_offsets(values, &bounds) {
                            admit_target(offset);
                        }
                    }
                    None => {
                        for &offset in code.jumpdests() {
                            admit_target(offset);
                        }
                        record.resolved = false;
                    }
                }
                if ops[index].opcode == Opcode::JUMPI && index + 1 < ops.len() {
                    state.admit(index + 1, next);
                }
            }
        }
    }
    if let Some(contexts) = contexts {
        // Project only converged classes. Worklist entries can outlive their
        // signature when the context limit forces a join. Each surviving
        // state has already traversed this block within the precise budget.
        for ((start, height), classes) in state.classes {
            let entries = contexts.entry(ops[start].offset).or_default();
            for (jumpdest_slots, entry) in classes.states {
                let mut stack = Rc::unwrap_or_clone(entry);
                let exit = walk_block(code, &bounds, &leader, mode, start, &mut stack, |_, _| true)
                    .expect("projection never cancels a block walk");
                let jump = match exit {
                    BlockExit::Jump(index, destination) => Some(ContextJump {
                        offset: ops[index].offset,
                        destination: match destination.values() {
                            None => ContextDestination::Unknown,
                            Some(values) => {
                                let targets: Vec<_> = valid_offsets(values, &bounds).collect();
                                ContextDestination::Finite {
                                    may_be_invalid: targets.len() != values.len(),
                                    targets,
                                }
                            }
                        },
                    }),
                    _ => None,
                };
                entries.push(BlockContext {
                    entry_height: height as u16,
                    jumpdest_slots,
                    jump,
                });
            }
        }
        for entries in contexts.values_mut() {
            entries.sort_unstable_by(|a, b| {
                (a.entry_height, &a.jumpdest_slots).cmp(&(b.entry_height, &b.jumpdest_slots))
            });
        }
    }
    Some(Analysis {
        reachable,
        jumps,
        precise: mode == Mode::Precise,
    })
}

fn empty_targets() -> JumpTargets {
    JumpTargets {
        targets: BTreeSet::new(),
        resolved: true,
    }
}

fn valid_offsets<'a>(values: &'a [u64], bounds: &'a Bounds<'_>) -> impl Iterator<Item = u32> + 'a {
    values
        .iter()
        .copied()
        .filter(|&v| bounds.is_jumpdest(v))
        .map(|v| v as u32)
}

enum BlockExit {
    Next(usize),
    Halt(usize),
    Jump(usize, Val),
}

/// Interpret one straight-line block. Both discovery and fact projection
/// must agree on where a stack fault ends it and when a jump reads its input.
fn walk_block(
    code: &EvmCode,
    bounds: &Bounds<'_>,
    leader: &[bool],
    mode: Mode,
    mut index: usize,
    stack: &mut Stack,
    mut visit: impl FnMut(usize, usize) -> bool,
) -> Option<BlockExit> {
    loop {
        if !visit(index, stack.vals.len()) {
            return None;
        }
        let op = &code.ops()[index];
        let destination = matches!(op.opcode, Opcode::JUMP | Opcode::JUMPI).then(|| stack.peek(0));
        if !transfer(op, route_of(op), code, stack, bounds) {
            return Some(BlockExit::Halt(index));
        }
        if stack.vals.len() as u64 > STACK_LIMIT {
            if mode == Mode::Precise {
                return Some(BlockExit::Halt(index));
            }
            let excess = stack.vals.len() - STACK_LIMIT as usize;
            stack.vals.drain(..excess);
            stack.complete = false;
        }
        if let Some(destination) = destination {
            return Some(BlockExit::Jump(index, destination));
        }
        if ends_flow(op.opcode) || index + 1 == leader.len() {
            return Some(BlockExit::Halt(index));
        }
        index += 1;
        if leader[index] {
            return Some(BlockExit::Next(index));
        }
    }
}

impl Run<'_> {
    /// Records that `stack` reaches the block at `index`, queueing the block
    /// when that is new information.
    ///
    /// Past [`AnalysisLimits::contexts`] signatures at one (block, height),
    /// the signatures there are shortened to fewer innermost return
    /// addresses, one at a time, and the states re-joined under them: a
    /// helper called from many sites keeps its callers apart as long as
    /// possible, and loses the outermost context first. At depth zero every
    /// state there is one.
    fn admit(&mut self, index: usize, stack: Rc<Stack>) {
        let max = self.bounds;
        let key = match self.mode {
            Mode::Precise => (index, stack.vals.len()),
            Mode::Coarse => (index, 0),
        };
        let initial_depth = match self.mode {
            Mode::Precise => self.limits.call_depth,
            Mode::Coarse => 0,
        };
        let jumpdest = self.bounds.jumpdest;
        let classes = self.classes.entry(key).or_insert_with(|| Classes {
            depth: initial_depth,
            states: HashMap::new(),
        });
        let key_of = |stack: &Stack, depth| signature(stack, jumpdest, depth);
        let signature = key_of(&stack, classes.depth);
        if let Some(current) = classes.states.get_mut(&signature) {
            let joined = join(current, &stack, max);
            if joined != **current {
                let joined = Rc::new(joined);
                *current = joined.clone();
                self.work.push_back((index, joined));
            }
            return;
        }
        if classes.states.len() < self.limits.contexts.max(1) {
            classes.states.insert(signature, stack.clone());
            self.work.push_back((index, stack));
            return;
        }
        // Too many callers apart: drop the outermost return address from
        // every signature until they fit, re-joining the states.
        let mut all: Vec<Rc<Stack>> = classes.states.drain().map(|(_, state)| state).collect();
        all.push(stack);
        let longest = all
            .iter()
            .map(|state| key_of(state, classes.depth).len())
            .max()
            .unwrap_or(0);
        let mut depth = classes.depth.min(longest);
        let regrouped = loop {
            depth = depth.saturating_sub(1);
            let mut groups: HashMap<Signature, Stack> = HashMap::new();
            for state in &all {
                let signature = key_of(state, depth);
                match groups.get_mut(&signature) {
                    Some(joined) => *joined = join(joined, state, max),
                    None => {
                        groups.insert(signature, (**state).clone());
                    }
                }
            }
            if groups.len() <= self.limits.contexts.max(1) || depth == 0 {
                break groups;
            }
        };
        classes.depth = depth;
        for (signature, state) in regrouped {
            let state = Rc::new(state);
            classes.states.insert(signature, state.clone());
            self.work.push_back((index, state));
        }
    }
}

/// Pointwise join aligned at the top of the stack.
fn join(a: &Stack, b: &Stack, max: &Bounds<'_>) -> Stack {
    let len = a.vals.len().min(b.vals.len());
    let a_base = a.vals.len() - len;
    let b_base = b.vals.len() - len;
    Stack {
        vals: (0..len)
            .map(|i| a.vals[a_base + i].join(&b.vals[b_base + i], max))
            .collect(),
        complete: a.complete && b.complete && a.vals.len() == b.vals.len(),
    }
}

/// Applies one instruction to the abstract stack. Returns false when the
/// instruction certainly faults on its stack bounds (only decidable on a
/// complete stack).
fn transfer(op: &RawOp, route: Route, code: &EvmCode, stack: &mut Stack, max: &Bounds<'_>) -> bool {
    let height = stack.vals.len();
    let depth = usize::from(route.required_depth(op.byte));
    if stack.complete && height < depth {
        return false;
    }
    match route.stack_effect() {
        OperandStackEffect::Apply { .. } if route == Route::Push => {
            let value = push_value(op, code);
            stack.push(value);
        }
        OperandStackEffect::Peek => {
            let value = stack.peek(depth - 1);
            stack.push(value);
        }
        OperandStackEffect::Swap => {
            if height < depth {
                // The deeper word is outside the known window: the top
                // becomes unknown, and the old top leaves the window.
                if let Some(top) = stack.vals.last_mut() {
                    *top = Val::Top;
                }
                return true;
            }
            let top = height - 1;
            stack.vals.swap(top, height - depth);
        }
        OperandStackEffect::Apply { pops, pushes } => {
            // On a partial coarse stack, missing operands are unknown. Only
            // the four understood binary operations need to inspect values.
            let result = match (pops, pushes, stack.vals.as_slice()) {
                (2, 1, [.., b, a]) => match route {
                    Route::Op(Op::AND) => a.combine(b, max, |a, b| Some(a & b)),
                    Route::Op(Op::OR) => a.combine(b, max, |a, b| Some(a | b)),
                    Route::Op(Op::ADD) => a.combine(b, max, u64::checked_add),
                    Route::Op(Op::SUB) => a.combine(b, max, u64::checked_sub),
                    _ => Val::Top,
                },
                _ => Val::Top,
            };
            stack
                .vals
                .truncate(height.saturating_sub(usize::from(pops)));
            if pushes == 1 {
                stack.push(result);
            }
        }
    }
    true
}

/// The constant a `Push`-route instruction pushes, when it is below 2^64.
fn push_value(op: &RawOp, code: &EvmCode) -> Val {
    match op.opcode {
        Opcode::PC => Val::Const(u64::from(op.offset)),
        Opcode::CODESIZE => Val::Const(code.len() as u64),
        _ => {
            let significant = op.immediate.iter().skip_while(|&&byte| byte == 0);
            let mut value = 0_u64;
            for (count, &byte) in significant.enumerate() {
                if count >= 8 {
                    return Val::Top;
                }
                value = (value << 8) | u64::from(byte);
            }
            Val::Const(value)
        }
    }
}
