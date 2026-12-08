//! The external control ABI: returns, calls, and jumps that hand the
//! architectural state to `archsem.return*`, `archsem.call.*` and
//! `archsem.jump.*` symbols.

use std::ffi::CString;

use crate::ir::{
    CallSummary, DynamicFpBinOpRequest, DynamicFpFmaRequest, DynamicFpOptionalStatus,
    DynamicFpUnaryRequest, FpUnaryKind, ParentReg, RegisterState,
};
use architectura_core::{ControlStopReason, ControlTrap, TrapPayload};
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

    /// Hand an unconditional architectural trap and its pre-trap register
    /// state to `archsem.trap.<kind>[.imm<bits>]`, then emit `unreachable`.
    pub(crate) unsafe fn lower_trap(
        &mut self,
        trap: ControlTrap,
        state: RegisterState<LLVMValueRef>,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            let kind = sanitize_abi_token(trap.kind().name);
            let mut args = Vec::with_capacity(state.values.len() + 1);
            let symbol = match trap.payload() {
                TrapPayload::None => format!("archsem.trap.{kind}"),
                TrapPayload::Immediate(imm) => {
                    args.push(LLVMConstInt(self.int_type(imm.bits()), imm.value(), 0));
                    format!("archsem.trap.{kind}.imm{}", imm.bits())
                }
            };
            args.extend(state.values.into_iter().map(|register| register.value));
            let (function, function_type) =
                self.abi_function(&symbol, LLVMVoidTypeInContext(self.ctx), &args)?;
            self.build_call(function_type, function, &args, c"");
            LLVMBuildUnreachable(self.builder);
            Ok(())
        }
    }

    /// Branch on `condition`: true transfers to a dedicated trap block invoking
    /// `lower_trap`, false transfers to `fallthrough`.
    pub(crate) unsafe fn lower_conditional_trap(
        &mut self,
        condition: LLVMValueRef,
        trap: ControlTrap,
        fallthrough: Target,
        trap_state: RegisterState<LLVMValueRef>,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            if self.width(condition) != 1 {
                return Err(LlvmSsaError::EdgeTypeMismatch);
            }
            let source = LLVMGetInsertBlock(self.builder);
            if source.is_null() {
                return Err(LlvmSsaError::MissingCurrentBlock);
            }
            let trap_block = self.append_numbered_block("ssa.trap");
            LLVMPositionBuilderAtEnd(self.builder, trap_block);
            self.lower_trap(trap, trap_state)?;
            LLVMPositionBuilderAtEnd(self.builder, source);
            let fallthrough_block = self.lower_edge(fallthrough, true)?;
            LLVMBuildCondBr(self.builder, condition, trap_block, fallthrough_block);
            Ok(())
        }
    }

    /// Lower an architectural stop (`Halt`, `Wait`, or
    /// `ArchitecturallyUnreachable`).
    pub(crate) unsafe fn lower_stop(
        &mut self,
        reason: ControlStopReason,
        state: RegisterState<LLVMValueRef>,
    ) -> Result<(), LlvmSsaError> {
        unsafe {
            match reason {
                ControlStopReason::ArchitecturallyUnreachable => {
                    LLVMBuildUnreachable(self.builder);
                    Ok(())
                }
                ControlStopReason::Halt => {
                    let args = state.values.into_iter().map(|r| r.value).collect();
                    self.hand_off("archsem.stop.halt", args)
                }
                ControlStopReason::Wait => {
                    let args = state.values.into_iter().map(|r| r.value).collect();
                    self.hand_off("archsem.stop.wait", args)
                }
            }
        }
    }

    /// Lower a dynamically-rounded binary FP operation with status through an
    /// explicit external symbol carrying the live SSA FP control register.
    pub(crate) unsafe fn lower_dynamic_fp_binop_status(
        &mut self,
        request: DynamicFpBinOpRequest<LLVMValueRef>,
    ) -> Result<(LLVMValueRef, LLVMValueRef), LlvmSsaError> {
        unsafe {
            let op = sanitize_abi_token(&format!("{:?}", request.op));
            let (symbol, args) = match request.control {
                Some((ctrl, ctrl_bits)) => (
                    format!("archsem.fp.binop.{op}.i{}.c{ctrl_bits}", request.bits),
                    vec![request.a, request.b, ctrl],
                ),
                None => (
                    format!("archsem.fp.binop.{op}.i{}", request.bits),
                    vec![request.a, request.b],
                ),
            };
            self.call_fp_with_status(&symbol, request.bits, &args)
        }
    }

    /// Lower a dynamically-rounded unary/conversion FP operation through an
    /// explicit external symbol carrying the live SSA FP control register.
    pub(crate) unsafe fn lower_dynamic_fp_unary(
        &mut self,
        request: DynamicFpUnaryRequest<LLVMValueRef>,
    ) -> Result<DynamicFpOptionalStatus<LLVMValueRef>, LlvmSsaError> {
        unsafe {
            let kind = match request.kind {
                FpUnaryKind::Unary(op) => sanitize_abi_token(&format!("{op:?}")),
                FpUnaryKind::Convert => "convert".to_owned(),
                FpUnaryKind::ToInteger { signed: true } => "to_sint".to_owned(),
                FpUnaryKind::ToInteger { signed: false } => "to_uint".to_owned(),
                FpUnaryKind::FromInteger { signed: true } => "from_sint".to_owned(),
                FpUnaryKind::FromInteger { signed: false } => "from_uint".to_owned(),
            };
            let suffix = if request.with_status { ".status" } else { "" };
            let (symbol, args) = match request.control {
                Some((ctrl, ctrl_bits)) => (
                    format!(
                        "archsem.fp.unary.{kind}.i{}.to_i{}.c{ctrl_bits}{suffix}",
                        request.from_bits, request.to_bits
                    ),
                    vec![request.value, ctrl],
                ),
                None => (
                    format!(
                        "archsem.fp.unary.{kind}.i{}.to_i{}{suffix}",
                        request.from_bits, request.to_bits
                    ),
                    vec![request.value],
                ),
            };
            if request.with_status {
                let (val, status) = self.call_fp_with_status(&symbol, request.to_bits, &args)?;
                Ok((val, Some(status)))
            } else {
                let res_ty = self.int_type(request.to_bits);
                let (function, function_type) = self.abi_function(&symbol, res_ty, &args)?;
                let val = self.build_call(function_type, function, &args, c"fp.val");
                Ok((val, None))
            }
        }
    }

    /// Lower a dynamically-rounded fused multiply-add through an explicit
    /// external symbol carrying the live SSA FP control register.
    pub(crate) unsafe fn lower_dynamic_fp_fma(
        &mut self,
        request: DynamicFpFmaRequest<LLVMValueRef>,
    ) -> Result<DynamicFpOptionalStatus<LLVMValueRef>, LlvmSsaError> {
        unsafe {
            let suffix = if request.with_status { ".status" } else { "" };
            let (symbol, args) = match request.control {
                Some((ctrl, ctrl_bits)) => (
                    format!("archsem.fp.fma.i{}.c{ctrl_bits}{suffix}", request.bits),
                    vec![request.a, request.b, request.c, ctrl],
                ),
                None => (
                    format!("archsem.fp.fma.i{}{suffix}", request.bits),
                    vec![request.a, request.b, request.c],
                ),
            };
            if request.with_status {
                let (val, status) = self.call_fp_with_status(&symbol, request.bits, &args)?;
                Ok((val, Some(status)))
            } else {
                let res_ty = self.int_type(request.bits);
                let (function, function_type) = self.abi_function(&symbol, res_ty, &args)?;
                let val = self.build_call(function_type, function, &args, c"fp.fma");
                Ok((val, None))
            }
        }
    }

    unsafe fn call_fp_with_status(
        &mut self,
        symbol: &str,
        result_bits: u16,
        args: &[LLVMValueRef],
    ) -> Result<(LLVMValueRef, LLVMValueRef), LlvmSsaError> {
        unsafe {
            let mut fields = [self.int_type(result_bits), self.int_type(32)];
            let struct_ty = LLVMStructTypeInContext(self.ctx, fields.as_mut_ptr(), 2, 0);
            let (function, function_type) = self.abi_function(symbol, struct_ty, args)?;
            let call = self.build_call(function_type, function, args, c"fp.res");
            let value = LLVMBuildExtractValue(self.builder, call, 0, c"fp.val".as_ptr());
            let status = LLVMBuildExtractValue(self.builder, call, 1, c"fp.status".as_ptr());
            Ok((value, status))
        }
    }
}

fn sanitize_abi_token(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    let trimmed = out.trim_end_matches('_');
    if trimmed.is_empty() {
        "unknown".to_owned()
    } else {
        trimmed.to_owned()
    }
}
