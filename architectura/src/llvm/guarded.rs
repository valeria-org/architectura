//! Faults and guarded effects.
//!
//! A guarded fault, register commit or conditional memory access gets its own
//! block on the true edge, so nothing it does is observable when the guard is
//! false.

use std::ffi::CStr;

use architectura_core::{IrEmitter, RegisterDesc};
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use crate::llvm::LlvmEmitter;

impl LlvmEmitter {
    /// Branch on `cond` to a new `taken` block, run `body` there, then fall
    /// into a new `join` block where the builder is left. The false edge goes
    /// straight to `join`.
    pub(crate) unsafe fn on_true_edge<R>(
        &mut self,
        cond: LLVMValueRef,
        taken: &CStr,
        join: &CStr,
        body: impl FnOnce(&mut Self) -> R,
    ) -> R {
        unsafe {
            let taken = self.append_block(taken);
            let join = self.append_block(join);
            LLVMBuildCondBr(self.builder, cond, taken, join);
            LLVMPositionBuilderAtEnd(self.builder, taken);
            let result = body(self);
            LLVMBuildBr(self.builder, join);
            LLVMPositionBuilderAtEnd(self.builder, join);
            result
        }
    }

    /// `IrEmitter::write_reg_cond_with_policy`: commit the write only on the
    /// true edge.
    pub(crate) fn lower_guarded_register_write(
        &mut self,
        reg: RegisterDesc,
        value: LLVMValueRef,
        cond: LLVMValueRef,
        policy: architectura_core::RegisterWritePolicy,
    ) {
        unsafe {
            assert_eq!(
                self.width(cond),
                1,
                "conditional register predicate must be one bit"
            );
            assert_eq!(
                self.width(value),
                reg.bits,
                "conditional register value width"
            );
            self.on_true_edge(
                cond,
                c"reg.write.cond.commit",
                c"reg.write.cond.cont",
                |this| this.write_reg_with_policy(reg, value, policy),
            );
        }
    }

    /// Raise a fault: a call to `llvm.trap`. Precise guest exception delivery
    /// needs an adapter, so the fault kind is not encoded.
    pub(crate) fn emit_trap(&mut self) {
        unsafe {
            let function_type =
                LLVMFunctionType(LLVMVoidTypeInContext(self.ctx), std::ptr::null_mut(), 0, 0);
            let function = self.declare_function(c"llvm.trap", function_type);
            self.build_call(function_type, function, &[], c"");
        }
    }

    /// `IrEmitter::trap_if`: trap and end control on the true edge only.
    pub(crate) fn lower_trap_if(&mut self, cond: LLVMValueRef) {
        unsafe {
            assert_eq!(
                self.width(cond),
                1,
                "guarded fault predicate must be one bit"
            );
            let fault = self.append_block(c"fault.cond.raise");
            let continuation = self.append_block(c"fault.cond.cont");
            LLVMBuildCondBr(self.builder, cond, fault, continuation);
            LLVMPositionBuilderAtEnd(self.builder, fault);
            self.emit_trap();
            LLVMBuildUnreachable(self.builder);
            LLVMPositionBuilderAtEnd(self.builder, continuation);
        }
    }
}
