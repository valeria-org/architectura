//! Observable external calls for guest-memory contracts that LLVM cannot
//! represent natively.
//!
//! Each fallback records a [`MemoryLoweringDiagnostic`] and calls
//! `archsem.memory.unsupported.<stem>.<signature>`, an ordinary external
//! function whose default LLVM effects keep the access observable.

use std::ffi::CString;

use architectura_core::MemoryAccessRequest;
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use crate::llvm::llvm::NONAME;
use crate::llvm::{LlvmEmitter, MemoryLoweringDiagnostic, MemoryLoweringError, MemoryOperation};

impl LlvmEmitter {
    /// Call the guest runtime service
    /// `archsem.memory.unsupported.<stem>.<i<arg bits>...>.<r<result bits>>`.
    /// The signature suffix keeps differently typed uses of one stem apart.
    /// Returns the call; with no `result_bits` it is a `void` call.
    pub(crate) unsafe fn guest_service_call(
        &mut self,
        stem: &str,
        args: &[LLVMValueRef],
        result_bits: Option<u16>,
    ) -> LLVMValueRef {
        unsafe {
            let mut parameter_types: Vec<_> = args.iter().map(|&arg| LLVMTypeOf(arg)).collect();
            let result_type = result_bits
                .map(|bits| self.int_type(bits.max(1)))
                .unwrap_or_else(|| LLVMVoidTypeInContext(self.ctx));
            let function_type = LLVMFunctionType(
                result_type,
                parameter_types.as_mut_ptr(),
                parameter_types.len() as u32,
                0,
            );
            let signature = parameter_types
                .iter()
                .map(|&ty| format!("i{}", LLVMGetIntTypeWidth(ty)))
                .chain(result_bits.map(|bits| format!("r{}", bits.max(1))))
                .collect::<Vec<_>>()
                .join(".");
            let symbol = if signature.is_empty() {
                format!("archsem.memory.unsupported.{stem}")
            } else {
                format!("archsem.memory.unsupported.{stem}.{signature}")
            };
            let name = CString::new(symbol).expect("generated LLVM symbol has no NUL byte");
            let function = self.declare_function(&name, function_type);
            self.build_call(function_type, function, args, c"")
        }
    }

    /// Split a packed `i(bits+1)` service result into its low `bits` of data
    /// and its high status bit. Packing keeps a fallback to one observable
    /// call that returns two results.
    pub(crate) unsafe fn split_status_bit(
        &self,
        packed: LLVMValueRef,
        bits: u16,
    ) -> (LLVMValueRef, LLVMValueRef) {
        unsafe {
            let data = LLVMBuildTrunc(self.builder, packed, self.int_type(bits), NONAME);
            let shift = LLVMConstInt(LLVMTypeOf(packed), u64::from(bits), 0);
            let high = LLVMBuildLShr(self.builder, packed, shift, NONAME);
            let status = LLVMBuildTrunc(self.builder, high, self.int_type(1), NONAME);
            (data, status)
        }
    }

    /// Record a diagnostic for an unsupported memory event and return the tag
    /// that names its fallback symbol.
    pub(crate) fn diagnose_memory(
        &mut self,
        operation: MemoryOperation,
        request: &MemoryAccessRequest,
        error: MemoryLoweringError,
    ) -> &'static str {
        let tag = error.tag();
        self.memory_diagnostics.push(MemoryLoweringDiagnostic {
            operation,
            request: request.clone(),
            error,
        });
        tag
    }

    /// Fallback for a value-producing access (loads, RMW, load-exclusive).
    pub(crate) unsafe fn opaque_memory_value(
        &mut self,
        operation: MemoryOperation,
        request: &MemoryAccessRequest,
        error: MemoryLoweringError,
        args: &[LLVMValueRef],
    ) -> LLVMValueRef {
        unsafe {
            let tag = self.diagnose_memory(operation, request, error);
            let stem = match operation {
                MemoryOperation::Load => format!("load.{tag}"),
                MemoryOperation::ConditionalLoad => format!("load.cond.{tag}"),
                MemoryOperation::AtomicRmw => format!("atomic.rmw.{tag}"),
                MemoryOperation::LoadExclusive => format!("atomic.load_exclusive.{tag}"),
                MemoryOperation::Store
                | MemoryOperation::ConditionalStore
                | MemoryOperation::AtomicCompareExchange
                | MemoryOperation::StoreExclusive => {
                    unreachable!("{operation:?} has its own fallback shape")
                }
            };
            self.guest_service_call(&stem, args, Some(request.data_width_bits))
        }
    }

    /// Fallback for a store with no result.
    pub(crate) unsafe fn opaque_memory_effect(
        &mut self,
        operation: MemoryOperation,
        request: &MemoryAccessRequest,
        error: MemoryLoweringError,
        args: &[LLVMValueRef],
    ) {
        unsafe {
            let tag = self.diagnose_memory(operation, request, error);
            let stem = match operation {
                MemoryOperation::Store => format!("store.{tag}"),
                MemoryOperation::ConditionalStore => format!("store.cond.{tag}"),
                MemoryOperation::Load
                | MemoryOperation::ConditionalLoad
                | MemoryOperation::AtomicRmw
                | MemoryOperation::AtomicCompareExchange
                | MemoryOperation::LoadExclusive
                | MemoryOperation::StoreExclusive => {
                    unreachable!("{operation:?} has its own fallback shape")
                }
            };
            self.guest_service_call(&stem, args, None);
        }
    }

    /// Fallback for compare-exchange: returns `(old value, success)`.
    pub(crate) unsafe fn opaque_compare_exchange(
        &mut self,
        request: &MemoryAccessRequest,
        error: MemoryLoweringError,
        args: &[LLVMValueRef],
        writeback_on_failure: bool,
    ) -> (LLVMValueRef, LLVMValueRef) {
        unsafe {
            let tag = self.diagnose_memory(MemoryOperation::AtomicCompareExchange, request, error);
            let operation = if writeback_on_failure {
                "atomic.cmpxchg.writeback"
            } else {
                "atomic.cmpxchg"
            };
            // Low `data_width_bits` are the old value and the high bit is success.
            let bits = request.data_width_bits;
            let packed = self.guest_service_call(
                &format!("{operation}.{tag}"),
                args,
                Some(bits.saturating_add(1)),
            );
            self.split_status_bit(packed, bits)
        }
    }

    /// Fallback for store-exclusive: returns the 1-bit status, not the
    /// transferred width.
    pub(crate) unsafe fn opaque_store_exclusive(
        &mut self,
        request: &MemoryAccessRequest,
        error: MemoryLoweringError,
        args: &[LLVMValueRef],
    ) -> LLVMValueRef {
        unsafe {
            let tag = self.diagnose_memory(MemoryOperation::StoreExclusive, request, error);
            self.guest_service_call(&format!("atomic.store_exclusive.{tag}"), args, Some(1))
        }
    }
}
