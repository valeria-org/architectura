//! Def-use chains for the EVM operand stack. This view describes value
//! transport, not an alternative implementation of instruction semantics.

use architectura_core::OperandStackEffect;

use crate::evm::analysis::{ends_flow, is_block_leader};
use crate::evm::normalize::route_of;
use crate::evm::{AnalysisLimits, BlockContexts, EvmCode, EvmFunction, RawOp, STACK_LIMIT};

mod graph;
pub use graph::{
    FunctionStackGraph, FunctionStackValue, StackBlockId, StackGraphBlock, StackInstruction,
};

/// A 256-bit value in one invocation of a block. Neither variant names a
/// global value: a loop can execute the same defining instruction repeatedly.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum StackValue {
    /// Block argument, indexed from the bottom of the incoming stack.
    Entry(u16),
    /// Result of the instruction at this byte offset, on normal completion.
    Result(u32),
}

/// Outcome of following just the stack effects in a block.
#[derive(Debug, Eq, PartialEq)]
pub enum StackBlockExit<V = StackValue> {
    /// Bottom-first arguments for a normal successor, *if one exists*. A
    /// halt, revert or other non-stack exception does not acquire an edge.
    End(Vec<V>),
    /// The instruction at this offset has too few operands. No result or
    /// successor arguments were produced for it.
    Underflow(u32),
    /// The instruction at this offset would push beyond the stack limit.
    Overflow(u32),
}

/// On-demand stack SSA for precisely analyzed block-entry heights. Contexts
/// with equal heights share the same def-use chains, not necessarily targets.
pub struct EvmStackSsa<'a> {
    code: &'a EvmCode,
    contexts: BlockContexts,
}

impl EvmFunction {
    /// Normalize once and enable block-local stack SSA. On analysis-budget
    /// exhaustion return the conservative function and no SSA view.
    pub fn normalize_with_stack_ssa<'a>(
        code: &'a EvmCode,
        limits: &AnalysisLimits,
    ) -> (Self, Option<EvmStackSsa<'a>>) {
        let (function, contexts) = Self::normalize_with_contexts(code, limits);
        (
            function,
            contexts.map(|contexts| EvmStackSsa { code, contexts }),
        )
    }
}

impl EvmStackSsa<'_> {
    /// Entry heights and caller-specific jump facts for this exact code object.
    pub fn contexts(&self) -> &BlockContexts {
        &self.contexts
    }

    /// Visit real instructions in execution order with their top-first stack
    /// inputs and optional pushed value. DUP reuses an existing definition;
    /// SWAP reports the two exchanged values (top first) and defines none.
    /// Other results, including loads and calls, stay attached to their
    /// defining instruction: a value dependency alone never permits moving it.
    ///
    /// Returns `None` without visiting anything for an unproven leader/height.
    /// A definite stack fault ends the walk *before* its instruction's reads;
    /// the exit identifies that instruction. Non-stack faults, effects and
    /// control flow remain those of the normalized instructions.
    pub fn visit_block(
        &self,
        leader: u32,
        entry_height: u16,
        mut visit: impl FnMut(&RawOp, &[StackValue], Option<StackValue>),
    ) -> Option<StackBlockExit> {
        self.contexts
            .get(&leader)?
            .binary_search_by_key(&entry_height, |c| c.entry_height)
            .ok()?;
        let start = self.code.op_index_at(leader)?;
        let ops = self.code.ops();
        let mut stack: Vec<_> = (0..entry_height).map(StackValue::Entry).collect();
        for (index, op) in ops.iter().enumerate().skip(start) {
            if index != start && is_block_leader(ops, index) {
                break;
            }
            let route = route_of(op);
            let effect = route.stack_effect();
            let height = stack.len();
            let depth = usize::from(route.required_depth(op.byte));
            if height < depth {
                return Some(StackBlockExit::Underflow(op.offset));
            }
            let keep = height - usize::from(effect.pops());
            if keep + usize::from(effect.pushes()) > STACK_LIMIT as usize {
                return Some(StackBlockExit::Overflow(op.offset));
            }
            match effect {
                OperandStackEffect::Peek => {
                    let value = stack[height - depth];
                    visit(op, std::slice::from_ref(&value), Some(value));
                    stack.push(value);
                }
                OperandStackEffect::Swap => {
                    visit(op, &[stack[height - 1], stack[height - depth]], None);
                    stack.swap(height - 1, height - depth);
                }
                OperandStackEffect::Apply { pushes, .. } => {
                    // This suffix is about to be popped. Reuse it for the
                    // top-first operand list rather than allocating at each op.
                    stack[keep..].reverse();
                    let result = (pushes == 1).then_some(StackValue::Result(op.offset));
                    visit(op, &stack[keep..], result);
                    stack.truncate(keep);
                    stack.extend(result);
                }
            }
            if ends_flow(op.opcode) {
                break;
            }
        }
        Some(StackBlockExit::End(stack))
    }
}
