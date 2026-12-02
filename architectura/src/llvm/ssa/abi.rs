//! The external control ABI: returns, calls, and jumps that hand the
//! architectural state to `archsem.return*`, `archsem.call.*` and
//! `archsem.jump.*` symbols.

use std::ffi::CString;

use crate::ir::{CallSummary, ParentReg, RegisterState};
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use super::edges::{successor, Successor, Target};
use crate::llvm::{LlvmEmitter, LlvmSsaError};

impl LlvmEmitter {
    /// Declare or reuse one external ABI symbol. A second signature under the
    /// same symbol is rejected before any call is emitted.
    unsafe fn abi_function(
        &mut self,
        symbol: &str,
        result: LLVMTypeRef,
        args: &[LLVMValueRef],
    ) -> Result<(LLVMValueRef, LLVMTypeRef), LlvmSsaError> {
        unsafe {
            let mut parameters: Vec<_> = args.iter().map(|&arg| LLVMTypeOf(arg)).collect();
            let function_type =
                LLVMFunctionType(result, parameters.as_mut_ptr(), parameters.len() as u32, 0);
            let name = CString::new(symbol).unwrap();
            let mut function = LLVMGetNamedFunction(self.module, name.as_ptr());
            if function.is_null() {
                function = LLVMAddFunction(self.module, name.as_ptr(), function_type);
            } else if LLVMGlobalGetValueType(function) != function_type {
                return Err(LlvmSsaError::ConflictingAbiSignature(symbol.to_owned()));
            }
            Ok((function, function_type))
        }
    }

    /// Pass `args` to the external continuation `symbol`, then leave the LLVM
    /// function.
    pub(crate) unsafe fn hand_off(
        &mut self,
        symbol: &str,
        args: Vec<LLVMValueRef>,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            let (function, function_type) =
                self.abi_function(symbol, LLVMVoidTypeInContext(self.ctx), &args)?;
            self.build_call(function_type, function, &args, c"");
            LLVMBuildRetVoid(self.builder);
            Ok(())
        }
    }

    /// Hand the return target and final architectural state to the external
    /// return service.
    pub(crate) unsafe fn lower_return(
        &mut self,
        target: Option<LLVMValueRef>,
        state: RegisterState<LLVMValueRef>,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            let symbol = if target.is_some() {
                "archsem.return"
            } else {
                "archsem.return.implicit"
            };
            let args = target
                .into_iter()
                .chain(state.values.into_iter().map(|register| register.value))
                .collect();
            self.hand_off(symbol, args)
        }
    }

    /// Call the external callee with the summary's input registers and bind
    /// the summary's output registers to its returned aggregate.
    pub(crate) unsafe fn lower_call(
        &mut self,
        target: Target,
        continuation: Option<Target>,
        summary: CallSummary,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            let source = LLVMGetInsertBlock(self.builder);
            if source.is_null() {
                return Err(LlvmSsaError::MissingCurrentBlock);
            }
            let Successor::External { symbol, args } = successor(target, "call") else {
                return Err(LlvmSsaError::UnsupportedCall);
            };
            let outputs: Vec<ParentReg> = summary.outputs.iter().copied().collect();
            let result = if outputs.is_empty() {
                LLVMVoidTypeInContext(self.ctx)
            } else {
                let mut fields: Vec<_> = outputs
                    .iter()
                    .map(|register| self.int_type(register.bits))
                    .collect();
                LLVMStructTypeInContext(self.ctx, fields.as_mut_ptr(), fields.len() as u32, 0)
            };
            let (function, function_type) = self.abi_function(&symbol, result, &args)?;

            // Replay requested one stable placeholder per returned output before
            // this terminator, after every call operand was defined. Emit the call
            // ahead of the first placeholder and rebind each placeholder to its
            // result field, so every existing and later use (including direct uses
            // from an inheriting continuation) observes the callee's value.
            let pending = std::mem::take(&mut self.pending_call_outputs);
            if let Some(&(_, first)) = pending
                .iter()
                .find(|(_, placeholder)| LLVMGetInstructionParent(*placeholder) == source)
            {
                LLVMPositionBuilderBefore(self.builder, first);
            }
            let name = if outputs.is_empty() { c"" } else { c"call" };
            let call = self.build_call(function_type, function, &args, name);
            for (register, placeholder) in pending {
                if LLVMGetInstructionParent(placeholder) != source {
                    continue;
                }
                let Some(index) = outputs.iter().position(|output| *output == register) else {
                    continue;
                };
                let output =
                    LLVMBuildExtractValue(self.builder, call, index as u32, c"call.out".as_ptr());
                LLVMSetOperand(placeholder, 0, output);
            }
            LLVMPositionBuilderAtEnd(self.builder, source);

            match continuation {
                Some(continuation) if summary.returns => {
                    self.terminate_with(continuation, "jump")?;
                }
                _ => {
                    LLVMBuildUnreachable(self.builder);
                }
            }
            Ok(())
        }
    }
}
