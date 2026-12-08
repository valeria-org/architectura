//! Lowering successor edges: PHI assignment, bridge blocks for edges that
//! share a target, and exit blocks for targets outside the function.

use std::collections::HashMap;
use std::ffi::CString;

use crate::ir::{EdgeArguments, RegisterState, SsaTarget};
use architectura_core::ControlCaseConstant;
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use crate::llvm::{LlvmEmitter, LlvmSsaError};

/// A successor as replay hands it to the sink.
pub(crate) type Target = SsaTarget<LLVMBasicBlockRef, LLVMValueRef>;

/// One successor split for lowering: an internal block with its parameter
/// assignments, or an external ABI symbol with its arguments (a computed
/// target first, then the handed-off register state).
pub(crate) enum Successor {
    Internal {
        block: LLVMBasicBlockRef,
        arguments: EdgeArguments<LLVMValueRef>,
    },
    External {
        symbol: String,
        args: Vec<LLVMValueRef>,
    },
}

/// Split `target`, naming an external target `archsem.<service>.0x<va>` or
/// `archsem.<service>.indirect`.
pub(crate) fn successor(target: Target, service: &str) -> Successor {
    let state = |state: RegisterState<LLVMValueRef>| {
        state.values.into_iter().map(|register| register.value)
    };
    match target {
        SsaTarget::Block {
            block, arguments, ..
        } => Successor::Internal { block, arguments },
        SsaTarget::Direct { va, state: s, .. } => Successor::External {
            symbol: format!("archsem.{service}.0x{va:x}"),
            args: state(s).collect(),
        },
        SsaTarget::Indirect {
            value, state: s, ..
        } => Successor::External {
            symbol: format!("archsem.{service}.indirect"),
            args: std::iter::once(value).chain(state(s)).collect(),
        },
    }
}

/// The internal block `target` reaches, if any.
fn internal_block<V>(target: &SsaTarget<LLVMBasicBlockRef, V>) -> Option<LLVMBasicBlockRef> {
    match target {
        SsaTarget::Block { block, .. } => Some(*block),
        SsaTarget::Direct { .. } | SsaTarget::Indirect { .. } => None,
    }
}

impl LlvmEmitter {
    // ── terminators ──

    /// Terminate the current block with its only successor edge.
    pub(crate) unsafe fn terminate_with(
        &mut self,
        target: Target,
        service: &str,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            match successor(target, service) {
                Successor::Internal { block, arguments } => {
                    let target = self.lower_internal_edge(block, arguments, true)?;
                    LLVMBuildBr(self.builder, target);
                    Ok(())
                }
                Successor::External { symbol, args } => self.hand_off(&symbol, args),
            }
        }
    }

    /// A two-way branch on a 1-bit `condition`.
    pub(crate) unsafe fn lower_branch(
        &mut self,
        condition: LLVMValueRef,
        taken: Target,
        fallthrough: Target,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            if self.width(condition) != 1 {
                return Err(LlvmSsaError::EdgeTypeMismatch);
            }
            let distinct = internal_block(&taken) != internal_block(&fallthrough);
            let taken = self.lower_edge(taken, distinct)?;
            let fallthrough = self.lower_edge(fallthrough, distinct)?;
            LLVMBuildCondBr(self.builder, condition, taken, fallthrough);
            Ok(())
        }
    }

    /// A multi-way switch on `selector`. Case values may be wider than 64
    /// bits.
    pub(crate) unsafe fn lower_switch(
        &mut self,
        selector: LLVMValueRef,
        cases: Vec<(ControlCaseConstant, Target)>,
        default: Target,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            let mut edges_into: HashMap<_, usize> = HashMap::new();
            for target in std::iter::once(&default).chain(cases.iter().map(|(_, t)| t)) {
                *edges_into.entry(internal_block(target)).or_default() += 1;
            }
            let sole = |target: &Target| edges_into[&internal_block(target)] == 1;
            let default_sole = sole(&default);
            let default = self.lower_edge(default, default_sole)?;
            let mut lowered_cases = Vec::with_capacity(cases.len());
            for (value, target) in cases {
                let target_sole = sole(&target);
                lowered_cases.push((value, self.lower_edge(target, target_sole)?));
            }
            let switch =
                LLVMBuildSwitch(self.builder, selector, default, lowered_cases.len() as u32);
            let bits = self.width(selector);
            for (value, target) in lowered_cases {
                debug_assert_eq!(value.bits(), bits);
                let on_value = self.int_const_limbs(bits, value.limbs());
                LLVMAddCase(switch, on_value, target);
            }
            Ok(())
        }
    }

    // ── edges ──

    /// Lower one successor edge of a branch or switch and return the LLVM
    /// block to branch to. `sole_edge` states that no other edge of the
    /// current terminator reaches the same internal block. An external target
    /// gets its own exit block that hands the state off.
    pub(crate) unsafe fn lower_edge(
        &mut self,
        target: Target,
        sole_edge: bool,
    ) -> Result<LLVMBasicBlockRef, LlvmSsaError> {
        unsafe {
            match successor(target, "jump") {
                Successor::Internal { block, arguments } => {
                    self.lower_internal_edge(block, arguments, sole_edge)
                }
                Successor::External { symbol, args } => {
                    let source = LLVMGetInsertBlock(self.builder);
                    if source.is_null() {
                        return Err(LlvmSsaError::MissingCurrentBlock);
                    }
                    let exit = self.append_numbered_block("ssa.exit");
                    LLVMPositionBuilderAtEnd(self.builder, exit);
                    let handed_off = self.hand_off(&symbol, args);
                    LLVMPositionBuilderAtEnd(self.builder, source);
                    handed_off.map(|()| exit)
                }
            }
        }
    }

    /// Lower one internal edge and return the LLVM block to branch to.
    unsafe fn lower_internal_edge(
        &mut self,
        block: LLVMBasicBlockRef,
        arguments: EdgeArguments<LLVMValueRef>,
        sole_edge: bool,
    ) -> Result<LLVMBasicBlockRef, LlvmSsaError> {
        unsafe {
            self.validate_edge_parameters(block, &arguments)?;

            let source = LLVMGetInsertBlock(self.builder);
            if source.is_null() {
                return Err(LlvmSsaError::MissingCurrentBlock);
            }

            // An edge without assignments has no PHI to feed: branch directly.
            // Replay assigns every parameter of the target on every edge, so a
            // target with parameters never reaches this with an empty batch.
            if arguments.assignments.is_empty() {
                let first = LLVMGetFirstInstruction(block);
                if !first.is_null() && !LLVMIsAPHINode(first).is_null() {
                    return Err(LlvmSsaError::InvalidEdgeParameter);
                }
                return Ok(block);
            }

            // The current block's only edge into this target feeds its PHIs
            // directly: LLVM PHIs read their incoming values as one parallel copy,
            // so this is also exact for a self-loop.
            if sole_edge {
                for assignment in arguments.assignments {
                    let mut value = assignment.argument;
                    let mut predecessor = source;
                    LLVMAddIncoming(assignment.parameter, &mut value, &mut predecessor, 1);
                }
                return Ok(block);
            }

            // Otherwise a bridge gives every assigning edge its own LLVM
            // predecessor, because two branch/switch arms may target the same
            // block with different argument batches.
            let edge = self.append_numbered_block("ssa.edge");
            LLVMPositionBuilderAtEnd(self.builder, edge);
            LLVMBuildBr(self.builder, block);

            for assignment in arguments.assignments {
                let mut value = assignment.argument;
                let mut predecessor = edge;
                LLVMAddIncoming(assignment.parameter, &mut value, &mut predecessor, 1);
            }

            LLVMPositionBuilderAtEnd(self.builder, source);
            Ok(edge)
        }
    }

    /// Every assigned parameter must be a PHI of `target` with the argument's
    /// type.
    unsafe fn validate_edge_parameters(
        &self,
        target: LLVMBasicBlockRef,
        arguments: &EdgeArguments<LLVMValueRef>,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            for assignment in &arguments.assignments {
                if LLVMIsAPHINode(assignment.parameter).is_null()
                    || LLVMGetInstructionParent(assignment.parameter) != target
                {
                    return Err(LlvmSsaError::InvalidEdgeParameter);
                }
                if LLVMTypeOf(assignment.parameter) != LLVMTypeOf(assignment.argument) {
                    return Err(LlvmSsaError::EdgeTypeMismatch);
                }
            }
            Ok(())
        }
    }

    /// Append `<prefix><n>`, numbering the bridge and exit blocks of the
    /// function in creation order.
    pub(crate) unsafe fn append_numbered_block(&mut self, prefix: &str) -> LLVMBasicBlockRef {
        unsafe {
            let name = CString::new(format!("{prefix}{}", self.next_edge)).unwrap();
            self.next_edge += 1;
            self.append_block(&name)
        }
    }
}
