//! Register-SSA replay: lowering a whole guest function through
//! [`RegisterSsaReplaySink`].
//!
//! Discovered blocks become LLVM blocks and live-in registers become PHIs
//! (`edges`). Control that leaves the function uses the external state-handoff
//! ABI documented at the crate root (`abi`).

mod abi;
mod edges;

use std::ffi::CString;

use crate::ir::{
    BlockId, CfgTarget, DynamicFpBinOpRequest, DynamicFpFmaRequest, DynamicFpOptionalStatus,
    DynamicFpUnaryRequest, EdgeArguments, Function, ParentReg, RegisterSsaReplaySink,
    SsaTerminator, Terminator as IrTerminator, UnknownReason,
};
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use crate::llvm::{LlvmEmitter, LlvmSsaError};

#[allow(clippy::not_unsafe_ptr_arg_deref)]
impl RegisterSsaReplaySink for LlvmEmitter {
    type Block = LLVMBasicBlockRef;
    type Error = LlvmSsaError;

    fn replay_capabilities(&self) -> crate::ir::ReplayCapabilities {
        crate::ir::ReplayCapabilities {
            context_cloned_blocks: true,
            instruction_execution_choice_groups: true,
            ..crate::ir::ReplayCapabilities::none()
        }
    }

    fn single_edge_state_inheritance(&self) -> bool {
        true
    }

    fn supports_dynamic_fp_control(&self) -> bool {
        self.dynamic_fp_control
    }

    fn emit_dynamic_fp_binop_status(
        &mut self,
        request: DynamicFpBinOpRequest<Self::Value>,
    ) -> Result<(Self::Value, Self::Value), Self::Error> {
        unsafe { self.lower_dynamic_fp_binop_status(request) }
    }

    fn emit_dynamic_fp_unary(
        &mut self,
        request: DynamicFpUnaryRequest<Self::Value>,
    ) -> Result<DynamicFpOptionalStatus<Self::Value>, Self::Error> {
        unsafe { self.lower_dynamic_fp_unary(request) }
    }

    fn emit_dynamic_fp_fma(
        &mut self,
        request: DynamicFpFmaRequest<Self::Value>,
    ) -> Result<DynamicFpOptionalStatus<Self::Value>, Self::Error> {
        unsafe { self.lower_dynamic_fp_fma(request) }
    }

    fn preflight(
        &mut self,
        function: &Function,
        _registers: &[ParentReg],
    ) -> Result<(), Self::Error> {
        check_lowerable_control(function)
    }

    fn create_prologue(
        &mut self,
        _entry: BlockId,
        _entry_address: u64,
    ) -> Result<Self::Block, Self::Error> {
        if self.prologue_claimed {
            return Err(LlvmSsaError::PrologueAlreadyClaimed);
        }
        self.prologue_claimed = true;
        Ok(self.prologue)
    }

    fn create_block(
        &mut self,
        id: BlockId,
        start_address: u64,
    ) -> Result<Self::Block, Self::Error> {
        unsafe {
            let name = CString::new(format!("bb{}_0x{start_address:x}", id.0)).unwrap();
            Ok(self.append_block(&name))
        }
    }

    fn declare_block_parameters(
        &mut self,
        block: &Self::Block,
        registers: &[ParentReg],
    ) -> Result<Vec<Self::Value>, Self::Error> {
        unsafe {
            LLVMPositionBuilderAtEnd(self.builder, *block);
            Ok(registers
                .iter()
                .map(|reg| {
                    let name =
                        CString::new(format!("r{}_{}_{}", reg.id.cid, reg.id.offset, reg.bits))
                            .unwrap();
                    LLVMBuildPhi(self.builder, self.int_type(reg.bits), name.as_ptr())
                })
                .collect())
        }
    }

    fn set_entry(&mut self, prologue: &Self::Block) -> Result<(), Self::Error> {
        if *prologue != self.prologue {
            return Err(LlvmSsaError::InvalidPrologue);
        }
        Ok(())
    }

    fn position_at_block(&mut self, block: &Self::Block) -> Result<(), Self::Error> {
        unsafe {
            LLVMPositionBuilderAtEnd(self.builder, *block);
        }
        Ok(())
    }

    fn fresh_unknown(
        &mut self,
        reason: UnknownReason,
        reg: ParentReg,
    ) -> Result<Self::Value, Self::Error> {
        unsafe {
            let call_output = matches!(reason, UnknownReason::CallReturn { .. });
            let name = if call_output {
                c"call.result"
            } else {
                c"unknown"
            };
            let value = self.frozen_unknown(self.builder, reg.bits, name);
            // A call output is a placeholder until the block's `Call`
            // terminator rebinds it to the callee's result.
            if call_output && !LLVMIsAInstruction(value).is_null() {
                self.pending_call_outputs.push((reg, value));
            }
            Ok(value)
        }
    }

    fn emit_unwind_edge(
        &mut self,
        _from: &Self::Block,
        _to: &Self::Block,
        _edge: crate::ir::ExceptionalEdge,
        _memory: &crate::ir::ExceptionalMemoryState,
        _arguments: EdgeArguments<Self::Value>,
    ) -> Result<(), Self::Error> {
        Err(LlvmSsaError::UnsupportedUnwind)
    }

    fn emit_ssa_terminator(
        &mut self,
        terminator: SsaTerminator<Self::Block, Self::Value>,
    ) -> Result<(), Self::Error> {
        unsafe {
            match terminator {
                SsaTerminator::Jump(target) => self.terminate_with(target, "jump")?,
                SsaTerminator::Branch {
                    condition,
                    taken,
                    fallthrough,
                } => self.lower_branch(condition, taken, fallthrough)?,
                SsaTerminator::Switch {
                    selector,
                    cases,
                    default,
                } => self.lower_switch(selector, cases, default)?,
                SsaTerminator::Call {
                    target,
                    continuation,
                    summary,
                } => self.lower_call(target, continuation, summary)?,
                SsaTerminator::Return { target, state } => self.lower_return(target, state)?,
                SsaTerminator::Trap { trap, state } => self.lower_trap(trap, state)?,
                SsaTerminator::ConditionalTrap {
                    condition,
                    trap,
                    fallthrough,
                    trap_state,
                } => self.lower_conditional_trap(condition, trap, fallthrough, trap_state)?,
                SsaTerminator::Stop { reason, state } => self.lower_stop(reason, state)?,
                SsaTerminator::Unreachable => {
                    LLVMBuildUnreachable(self.builder);
                }
            }
        }
        // Call-output placeholders bind only to their own block's call.
        self.pending_call_outputs.clear();
        Ok(())
    }

    fn finish_function(&mut self) -> Result<(), Self::Error> {
        unsafe { self.verify_module() }
    }
}

/// Reject, before any IR is built, control this adapter never fabricates
/// behaviour for: unwind edges, unexpanded repeats, calls into internal blocks,
/// and branch, switch, jump, conditional-trap, or call targets that are still
/// unresolved.
fn check_lowerable_control(function: &Function) -> Result<(), LlvmSsaError> {
    let unresolved = |target: &CfgTarget| matches!(target, CfgTarget::Indirect { value: None, .. });
    for block in function.blocks().values() {
        if !block.exceptional_edges.is_empty() {
            return Err(LlvmSsaError::UnsupportedUnwind);
        }
        match &block.terminator {
            IrTerminator::Jump(target) if unresolved(target) => {
                return Err(LlvmSsaError::UnsupportedUnresolvedControl);
            }
            IrTerminator::Branch {
                condition,
                taken,
                fallthrough,
            } => {
                if condition.is_none() || unresolved(taken) || unresolved(fallthrough) {
                    return Err(LlvmSsaError::UnsupportedUnresolvedControl);
                }
            }
            IrTerminator::Switch {
                selector,
                cases,
                default,
            } => {
                if selector.is_none()
                    || unresolved(default)
                    || cases.iter().any(|(_, target)| unresolved(target))
                {
                    return Err(LlvmSsaError::UnsupportedUnresolvedControl);
                }
            }
            IrTerminator::Call {
                target,
                continuation,
            } => {
                if matches!(target, CfgTarget::Block { .. }) {
                    return Err(LlvmSsaError::UnsupportedCall);
                }
                if unresolved(target) || continuation.as_ref().is_some_and(unresolved) {
                    return Err(LlvmSsaError::UnsupportedUnresolvedControl);
                }
            }
            IrTerminator::Return { .. } | IrTerminator::Trap { .. } | IrTerminator::Stop { .. } => {
            }
            IrTerminator::ConditionalTrap { fallthrough, .. } => {
                if unresolved(fallthrough) {
                    return Err(LlvmSsaError::UnsupportedUnresolvedControl);
                }
            }
            IrTerminator::Repeat { .. } => return Err(LlvmSsaError::UnsupportedRepeat),
            _ => {}
        }
    }
    Ok(())
}
