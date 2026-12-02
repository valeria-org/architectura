use evm_disassembler::Opcode;

use super::{EvmStackSsa, StackBlockExit, StackValue};
use crate::evm::analysis::ends_flow;
use crate::evm::{AnalysisLimits, ContextDestination, EvmCode, EvmFunction};

/// One reachable real leader at one exact incoming stack height.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct StackBlockId {
    pub leader: u32,
    pub entry_height: u16,
}

/// A static definition, not a dynamic value: a loop can execute it repeatedly.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum FunctionStackValue {
    /// A word produced by this instruction on normal completion.
    Result { block: StackBlockId, offset: u32 },
    /// The bottom-indexed entry slot merges distinct incoming definitions.
    Phi { block: StackBlockId, slot: u16 },
}

/// Stack operands of a real instruction. Inputs are top first; DUP's result
/// is the original definition, not a fresh value. SWAP has no result.
#[derive(Clone, Copy, Debug)]
pub struct StackInstruction<'a> {
    pub offset: u32,
    pub inputs: &'a [FunctionStackValue],
    pub result: Option<FunctionStackValue>,
}

#[derive(Debug)]
struct Instruction {
    offset: u32,
    inputs_end: usize,
    result: Option<FunctionStackValue>,
}

/// A projected block. Definite stack faults end the instruction list before
/// the faulting instruction's reads; [`Self::exit`] identifies the fault.
#[derive(Debug)]
pub struct StackGraphBlock {
    id: StackBlockId,
    entry: Vec<FunctionStackValue>,
    exit: StackBlockExit<FunctionStackValue>,
    instructions: Vec<Instruction>,
    inputs: Vec<FunctionStackValue>,
    successors: Vec<StackBlockId>,
    predecessors: Vec<usize>,
}

impl StackGraphBlock {
    pub fn id(&self) -> StackBlockId {
        self.id
    }

    /// Incoming definitions, bottom first, with aliases already resolved.
    pub fn entry(&self) -> &[FunctionStackValue] {
        &self.entry
    }

    pub fn exit(&self) -> &StackBlockExit<FunctionStackValue> {
        &self.exit
    }

    /// Distinct normal successors (no synthetic STOP, BAD_JUMP or fault).
    pub fn successors(&self) -> &[StackBlockId] {
        &self.successors
    }

    /// Instructions in execution order, borrowing their canonical operands.
    pub fn instructions(&self) -> impl ExactSizeIterator<Item = StackInstruction<'_>> {
        self.instructions.iter().enumerate().map(move |(i, insn)| {
            let start = if i == 0 {
                0
            } else {
                self.instructions[i - 1].inputs_end
            };
            let inputs = &self.inputs[start..insn.inputs_end];
            StackInstruction {
                offset: insn.offset,
                inputs,
                result: insn.result,
            }
        })
    }
}

/// Whole-function stack transport, **not** a replacement for the raw CFG or
/// its fault/effect semantics. Caller signatures at the same `(leader,
/// height)` share one block and the union of their normal successors. Thus a
/// path through several blocks may combine edges from incompatible callers.
/// Different heights never share a block or instruction result.
#[derive(Debug)]
pub struct FunctionStackGraph {
    blocks: Vec<StackGraphBlock>,
}

impl FunctionStackGraph {
    /// Reachable blocks ordered by leader, then entry height.
    pub fn blocks(&self) -> &[StackGraphBlock] {
        &self.blocks
    }

    pub fn block(&self, id: StackBlockId) -> Option<&StackGraphBlock> {
        let i = self.blocks.binary_search_by_key(&id, |b| b.id).ok()?;
        Some(&self.blocks[i])
    }

    /// One `(predecessor, definition)` per normal incoming edge to this phi.
    /// Edges with identical endpoints are one edge: both carry the same exit
    /// stack. Reads the shared predecessor stacks without copying operands.
    /// Returns `None` for a result or a slot that does not define this phi.
    pub fn phi_inputs(
        &self,
        value: FunctionStackValue,
    ) -> Option<impl ExactSizeIterator<Item = (StackBlockId, FunctionStackValue)> + '_> {
        let FunctionStackValue::Phi { block, slot } = value else {
            return None;
        };
        let b = self.block(block)?;
        let index = usize::from(slot);
        if b.entry.get(index) != Some(&value) {
            return None;
        }
        Some(b.predecessors.iter().map(move |&pred| {
            let pred = &self.blocks[pred];
            (pred.id, exit_word(pred, index))
        }))
    }
}

fn exit_word(block: &StackGraphBlock, slot: usize) -> FunctionStackValue {
    match &block.exit {
        StackBlockExit::End(exit) => exit[slot],
        _ => unreachable!("a stack fault has no normal successors"),
    }
}

impl EvmFunction {
    /// Normalize once and optionally project whole-function stack def-use.
    /// The raw normalized function is always available: coarse analysis or
    /// an exhausted projection budget yields `None`, never a partial graph.
    pub fn normalize_with_stack_graph(
        code: &EvmCode,
        limits: &AnalysisLimits,
        work_budget: usize,
    ) -> (Self, Option<FunctionStackGraph>) {
        let (function, ssa) = Self::normalize_with_stack_ssa(code, limits);
        (
            function,
            ssa.and_then(|ssa| ssa.function_graph(work_budget)),
        )
    }
}

struct Budget(usize);

impl Budget {
    fn spend(&mut self, n: usize) -> Option<()> {
        self.0 = self.0.checked_sub(n)?;
        Some(())
    }
}

impl EvmStackSsa<'_> {
    /// Project the converged contexts, using [`Self::visit_block`] as the
    /// only stack interpreter. Budget units cover decoded ops, contexts,
    /// projected instructions/operands/slots, candidate edges and phi solver
    /// work (including repeated dependency visits). Exceeding the budget
    /// discards the entire projection. No per-edge stack copies are made.
    pub fn function_graph(&self, work_budget: usize) -> Option<FunctionStackGraph> {
        let mut budget = Budget(work_budget);
        // Also bounds the tail of the last local walk: visit_block may finish
        // that block after its callback stops recording for lack of budget.
        budget.spend(self.code.ops().len())?;
        let mut blocks = Vec::new();
        for (&leader, contexts) in &self.contexts {
            budget.spend(contexts.len())?;
            for group in contexts.chunk_by(|a, b| a.entry_height == b.entry_height) {
                let entry_height = group[0].entry_height;
                let id = StackBlockId {
                    leader,
                    entry_height,
                };
                budget.spend(usize::from(entry_height) + 1)?;
                let qualify = |value| match value {
                    StackValue::Entry(slot) => FunctionStackValue::Phi { block: id, slot },
                    StackValue::Result(offset) => FunctionStackValue::Result { block: id, offset },
                };
                let mut inputs = Vec::new();
                let mut instructions = Vec::new();
                let mut exhausted = false;
                let exit = self.visit_block(leader, entry_height, |op, args, result| {
                    if exhausted || budget.spend(1 + args.len()).is_none() {
                        exhausted = true;
                        return;
                    }
                    inputs.extend(args.iter().copied().map(qualify));
                    instructions.push(Instruction {
                        offset: op.offset,
                        inputs_end: inputs.len(),
                        result: result.map(qualify),
                    });
                })?;
                if exhausted {
                    return None;
                }
                let exit = match exit {
                    StackBlockExit::End(stack) => {
                        budget.spend(stack.len())?;
                        StackBlockExit::End(stack.into_iter().map(qualify).collect())
                    }
                    StackBlockExit::Underflow(pc) => StackBlockExit::Underflow(pc),
                    StackBlockExit::Overflow(pc) => StackBlockExit::Overflow(pc),
                };
                blocks.push(StackGraphBlock {
                    id,
                    entry: Vec::new(),
                    exit,
                    instructions,
                    inputs,
                    successors: Vec::new(),
                    predecessors: Vec::new(),
                });
            }
        }

        // The same ordered groups as above, now with all possible successor
        // identities interned. Deduplicate signature and JUMPI edges directly.
        let groups = self
            .contexts
            .values()
            .flat_map(|contexts| contexts.chunk_by(|a, b| a.entry_height == b.entry_height));
        let mut seen_from = vec![usize::MAX; blocks.len()];
        for (source, group) in groups.enumerate() {
            let StackBlockExit::End(exit) = &blocks[source].exit else {
                continue;
            };
            let height = exit.len() as u16;
            let last = self
                .code
                .op_at(blocks[source].instructions.last()?.offset)?;
            let mut edge = |leader| {
                budget.spend(1)?;
                let id = StackBlockId {
                    leader,
                    entry_height: height,
                };
                let target = blocks.binary_search_by_key(&id, |b| b.id).ok()?;
                if seen_from[target] != source {
                    seen_from[target] = source;
                    blocks[source].successors.push(id);
                    blocks[target].predecessors.push(source);
                }
                Some(())
            };
            if !ends_flow(last.opcode) && (last.end() as usize) < self.code.len() {
                edge(last.end())?;
            }
            if matches!(last.opcode, Opcode::JUMP | Opcode::JUMPI) {
                let destinations = group
                    .iter()
                    .map(|ctx| &ctx.jump.as_ref().expect("executable jump").destination);
                if destinations
                    .clone()
                    .any(|d| *d == ContextDestination::Unknown)
                {
                    for &target in self.code.jumpdests() {
                        edge(target)?;
                    }
                } else {
                    for d in destinations {
                        if let ContextDestination::Finite { targets, .. } = d {
                            for &target in targets {
                                edge(target)?;
                            }
                        }
                    }
                }
            }
        }
        resolve(&mut blocks, &mut budget)?;
        Some(FunctionStackGraph { blocks })
    }
}

// Equations: each block-entry slot equals the merge of that slot in its
// predecessor exits. Exits still contain local placeholders here. Following
// one operand takes O(1) and does not materialize an edge × height matrix.
struct Slot {
    block: usize,
    slot: u16,
    value: Option<FunctionStackValue>,
    index: usize,
    low: usize,
    has_external: bool,
}

#[derive(Clone, Copy)]
enum Operand {
    Def(FunctionStackValue),
    Slot(usize),
}

fn operand(
    slots: &[Slot],
    bases: &[usize],
    blocks: &[StackGraphBlock],
    node: usize,
    pred: usize,
) -> Operand {
    match exit_word(&blocks[pred], usize::from(slots[node].slot)) {
        def @ FunctionStackValue::Result { .. } => Operand::Def(def),
        FunctionStackValue::Phi { slot, .. } => {
            let n = bases[pred] + usize::from(slot);
            slots[n].value.map_or(Operand::Slot(n), Operand::Def)
        }
    }
}

// Nonrecursive Tarjan walk in dependency order. Collapse an SCC with a
// single external definition as one alias (including loop pass-through).
// With distinct external definitions, its nodes with an external operand
// really merge: each also sees an internal path, or is a singleton merging
// the externals directly. Pin those phis, then solve the internal nodes
// before returning to dependent components. Each refinement pins >=1 slot.
enum Task {
    Root(usize),
    Visit {
        node: usize,
        next: usize,
        parent: Option<usize>,
    },
}

fn resolve(blocks: &mut [StackGraphBlock], budget: &mut Budget) -> Option<()> {
    let mut slots = Vec::new();
    let mut bases = Vec::with_capacity(blocks.len());
    for (block, b) in blocks.iter().enumerate() {
        bases.push(slots.len());
        slots.extend((0..b.id.entry_height).map(|slot| Slot {
            block,
            slot,
            value: None,
            index: 0,
            low: 0,
            has_external: false,
        }));
    }
    let mut active = Vec::new();
    let mut tasks = Vec::new();
    let mut serial = 0usize;
    for root in 0..slots.len() {
        if slots[root].value.is_some() {
            continue;
        }
        tasks.push(Task::Root(root));
        while let Some(task) = tasks.pop() {
            budget.spend(1)?;
            let (node, next, parent) = match task {
                Task::Root(node) => {
                    if slots[node].value.is_some() || slots[node].index != 0 {
                        continue;
                    }
                    (node, 0, None)
                }
                Task::Visit { node, next, parent } => (node, next, parent),
            };
            if next == 0 {
                serial += 1;
                slots[node].index = serial;
                slots[node].low = serial;
                active.push(node);
            }
            let preds = &blocks[slots[node].block].predecessors;
            if let Some(&pred) = preds.get(next) {
                tasks.push(Task::Visit {
                    node,
                    next: next + 1,
                    parent,
                });
                if let Operand::Slot(child) = operand(&slots, &bases, blocks, node, pred) {
                    if slots[child].index == 0 {
                        tasks.push(Task::Visit {
                            node: child,
                            next: 0,
                            parent: Some(node),
                        });
                    } else {
                        slots[node].low = slots[node].low.min(slots[child].index);
                    }
                }
                continue;
            }
            if let Some(parent) = parent {
                slots[parent].low = slots[parent].low.min(slots[node].low);
            }
            if slots[node].index != slots[node].low {
                continue;
            }
            let start = active
                .iter()
                .rposition(|&n| n == node)
                .expect("active SCC root");
            let mut first = None;
            let mut distinct = false;
            for &n in &active[start..] {
                let preds = &blocks[slots[n].block].predecessors;
                budget.spend(preds.len())?;
                slots[n].has_external = false;
                for &pred in preds {
                    if let Operand::Def(def) = operand(&slots, &bases, blocks, n, pred) {
                        slots[n].has_external = true;
                        distinct |= *first.get_or_insert(def) != def;
                    }
                }
            }
            // Execution starts with an empty stack. A reachable nonempty
            // component must ultimately have at least one incoming definition.
            let first = first?;
            for n in active.drain(start..) {
                let s = &mut slots[n];
                if !distinct {
                    s.value = Some(first);
                } else if s.has_external {
                    s.value = Some(FunctionStackValue::Phi {
                        block: blocks[s.block].id,
                        slot: s.slot,
                    });
                } else {
                    s.index = 0;
                    tasks.push(Task::Root(n));
                }
            }
        }
    }
    for (b, base) in blocks.iter_mut().zip(bases) {
        let def = |slot| {
            slots[base + usize::from(slot)]
                .value
                .expect("resolved slot")
        };
        b.entry.extend((0..b.id.entry_height).map(def));
        let fix = |value: &mut FunctionStackValue| {
            if let FunctionStackValue::Phi { slot, .. } = *value {
                *value = def(slot);
            }
        };
        b.inputs.iter_mut().for_each(fix);
        b.instructions
            .iter_mut()
            .filter_map(|i| i.result.as_mut())
            .for_each(fix);
        if let StackBlockExit::End(exit) = &mut b.exit {
            exit.iter_mut().for_each(fix);
        }
    }
    Some(())
}
