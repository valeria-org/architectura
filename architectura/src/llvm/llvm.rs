//! Low-level helpers over the LLVM C API: integer/FP types, wide constants,
//! frozen unknowns, block and function declarations, calls, and module
//! verification.
//!
//! Every value this backend produces is an integer of some width (see the
//! crate docs), so most helpers here take or return bit widths.

use std::ffi::{CStr, CString};

use llvm_sys::analysis::{LLVMVerifierFailureAction, LLVMVerifyModule};
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use crate::llvm::{LlvmEmitter, LlvmSsaError};

/// The empty value name: LLVM numbers the value instead.
pub(crate) const NONAME: *const std::os::raw::c_char = c"".as_ptr();

impl LlvmEmitter {
    // ── types ──

    pub(crate) unsafe fn int_type(&self, bits: u16) -> LLVMTypeRef {
        unsafe { LLVMIntTypeInContext(self.ctx, bits as u32) }
    }

    pub(crate) unsafe fn ptr_type(&self) -> LLVMTypeRef {
        unsafe { LLVMPointerTypeInContext(self.ctx, 0) }
    }

    /// The IEEE type a `bits`-wide integer is bitcast to for FP arithmetic.
    pub(crate) unsafe fn fp_type(&self, bits: u16) -> Option<LLVMTypeRef> {
        unsafe {
            match bits {
                32 => Some(LLVMFloatTypeInContext(self.ctx)),
                64 => Some(LLVMDoubleTypeInContext(self.ctx)),
                _ => None,
            }
        }
    }

    /// The bit width of an integer value.
    pub(crate) unsafe fn width(&self, v: LLVMValueRef) -> u16 {
        unsafe { LLVMGetIntTypeWidth(LLVMTypeOf(v)) as u16 }
    }

    // ── values ──

    /// A `bits`-wide constant from little-endian limbs. Missing high limbs are
    /// zero and surplus limbs are ignored.
    pub(crate) unsafe fn int_const_limbs(&self, bits: u16, limbs: &[u64]) -> LLVMValueRef {
        unsafe {
            let count = usize::from(bits).div_ceil(64);
            let mut canonical = vec![0; count];
            let copied = count.min(limbs.len());
            canonical[..copied].copy_from_slice(&limbs[..copied]);
            LLVMConstIntOfArbitraryPrecision(
                self.int_type(bits),
                canonical.len() as u32,
                canonical.as_ptr(),
            )
        }
    }

    /// Zero-extend / truncate an integer value to `to` bits (identity if equal).
    pub(crate) unsafe fn zext_to(&self, v: LLVMValueRef, to: u16) -> LLVMValueRef {
        unsafe {
            let from = self.width(v);
            match from.cmp(&to) {
                core::cmp::Ordering::Equal => v,
                core::cmp::Ordering::Less => {
                    LLVMBuildZExt(self.builder, v, self.int_type(to), NONAME)
                }
                core::cmp::Ordering::Greater => {
                    LLVMBuildTrunc(self.builder, v, self.int_type(to), NONAME)
                }
            }
        }
    }

    /// `freeze undef`: one stable but unknown value. Unlike a bare `undef` it
    /// cannot differ between uses, and it is never poison.
    pub(crate) unsafe fn frozen_unknown(
        &self,
        builder: LLVMBuilderRef,
        bits: u16,
        name: &CStr,
    ) -> LLVMValueRef {
        unsafe { LLVMBuildFreeze(builder, LLVMGetUndef(self.int_type(bits)), name.as_ptr()) }
    }

    /// The result of an operation this backend cannot lower exactly.
    pub(crate) unsafe fn opaque_value(&mut self, bits: u16) -> LLVMValueRef {
        unsafe { self.frozen_unknown(self.builder, bits.max(1), c"opaque.value") }
    }

    // ── blocks ──

    /// Append a new block to the function being built.
    pub(crate) unsafe fn append_block(&self, name: &CStr) -> LLVMBasicBlockRef {
        unsafe { LLVMAppendBasicBlockInContext(self.ctx, self.func, name.as_ptr()) }
    }

    /// Position `builder` before the first instruction of the prologue, so
    /// what it builds dominates every body block.
    pub(crate) unsafe fn position_at_prologue_start(&self, builder: LLVMBuilderRef) {
        unsafe {
            let first = LLVMGetFirstInstruction(self.prologue);
            if first.is_null() {
                LLVMPositionBuilderAtEnd(builder, self.prologue);
            } else {
                LLVMPositionBuilderBefore(builder, first);
            }
        }
    }

    // ── functions and calls ──

    /// The module's function `name`, declared with `function_type` on first
    /// use. Callers that must reject a signature mismatch check it themselves.
    pub(crate) unsafe fn declare_function(
        &self,
        name: &CStr,
        function_type: LLVMTypeRef,
    ) -> LLVMValueRef {
        unsafe {
            let function = LLVMGetNamedFunction(self.module, name.as_ptr());
            if function.is_null() {
                LLVMAddFunction(self.module, name.as_ptr(), function_type)
            } else {
                function
            }
        }
    }

    /// Call `function` at the body cursor.
    pub(crate) unsafe fn build_call(
        &self,
        function_type: LLVMTypeRef,
        function: LLVMValueRef,
        args: &[LLVMValueRef],
        name: &CStr,
    ) -> LLVMValueRef {
        unsafe {
            let mut args = args.to_vec();
            LLVMBuildCall2(
                self.builder,
                function_type,
                function,
                args.as_mut_ptr(),
                args.len() as u32,
                name.as_ptr(),
            )
        }
    }

    /// Call the overloaded integer intrinsic `llvm.<stem>.i<bits>`.
    pub(crate) unsafe fn integer_intrinsic(
        &mut self,
        stem: &str,
        bits: u16,
        args: &[LLVMValueRef],
    ) -> LLVMValueRef {
        unsafe {
            let name = CString::new(format!("llvm.{stem}.i{bits}")).unwrap();
            let mut types = args.iter().map(|&v| LLVMTypeOf(v)).collect::<Vec<_>>();
            let ty = LLVMFunctionType(
                self.int_type(bits),
                types.as_mut_ptr(),
                types.len() as u32,
                0,
            );
            let f = self.declare_function(&name, ty);
            self.build_call(ty, f, args, c"")
        }
    }

    // ── verification ──

    pub(crate) unsafe fn verify_module(&self) -> Result<(), LlvmSsaError> {
        unsafe {
            let mut message = std::ptr::null_mut();
            let failed = LLVMVerifyModule(
                self.module,
                LLVMVerifierFailureAction::LLVMReturnStatusAction,
                &mut message,
            );
            if failed == 0 {
                if !message.is_null() {
                    LLVMDisposeMessage(message);
                }
                return Ok(());
            }
            let text = if message.is_null() {
                "LLVM module verification failed without a diagnostic".to_owned()
            } else {
                let text = CStr::from_ptr(message).to_string_lossy().into_owned();
                LLVMDisposeMessage(message);
                text
            };
            Err(LlvmSsaError::Verification(text))
        }
    }
}
