//! Plain, conditional and fault-reporting guest loads and stores.

use architectura_core::{CanonicalEncode, MemoryAccessRequest};
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use super::classify::{
    classify_conditional_request, classify_memory_request, ConditionalAccess, ExpectedGuard,
    NativeMemoryAccess,
};
use crate::llvm::llvm::NONAME;
use crate::llvm::{FaultReportingLoadDiagnostic, LlvmEmitter, MemoryOperation};

impl LlvmEmitter {
    // ── native accesses ──

    unsafe fn native_load(
        &mut self,
        addr: LLVMValueRef,
        request: &MemoryAccessRequest,
        access: NativeMemoryAccess,
    ) -> LLVMValueRef {
        unsafe {
            let ptr = LLVMBuildIntToPtr(self.builder, addr, self.ptr_type(), NONAME);
            let load = LLVMBuildLoad2(
                self.builder,
                self.int_type(request.data_width_bits),
                ptr,
                NONAME,
            );
            LLVMSetVolatile(load, i32::from(access.volatile));
            if let Some(alignment) = access.alignment_bytes {
                LLVMSetAlignment(load, alignment);
            }
            load
        }
    }

    unsafe fn native_store(
        &mut self,
        addr: LLVMValueRef,
        value: LLVMValueRef,
        access: NativeMemoryAccess,
    ) {
        unsafe {
            let ptr = LLVMBuildIntToPtr(self.builder, addr, self.ptr_type(), NONAME);
            let store = LLVMBuildStore(self.builder, value, ptr);
            LLVMSetVolatile(store, i32::from(access.volatile));
            if let Some(alignment) = access.alignment_bytes {
                LLVMSetAlignment(store, alignment);
            }
        }
    }

    // ── unconditional ──

    pub(crate) fn lower_load(
        &mut self,
        addr: LLVMValueRef,
        request: MemoryAccessRequest,
    ) -> LLVMValueRef {
        unsafe {
            match classify_memory_request(
                &request,
                ExpectedGuard::Unconditional,
                self.width(addr),
                None,
            ) {
                Ok(access) => self.native_load(addr, &request, access),
                Err(error) => {
                    self.opaque_memory_value(MemoryOperation::Load, &request, error, &[addr])
                }
            }
        }
    }

    pub(crate) fn lower_store(
        &mut self,
        addr: LLVMValueRef,
        value: LLVMValueRef,
        request: MemoryAccessRequest,
    ) {
        unsafe {
            match classify_memory_request(
                &request,
                ExpectedGuard::Unconditional,
                self.width(addr),
                Some(self.width(value)),
            ) {
                Ok(access) => self.native_store(addr, value, access),
                Err(error) => self.opaque_memory_effect(
                    MemoryOperation::Store,
                    &request,
                    error,
                    &[addr, value],
                ),
            }
        }
    }

    // ── conditional ──

    /// A conditional load: on the true edge, the access (native, or a guest
    /// call); on the false edge, zero, merged through a PHI.
    pub(crate) fn lower_load_cond(
        &mut self,
        addr: LLVMValueRef,
        cond: LLVMValueRef,
        request: MemoryAccessRequest,
    ) -> LLVMValueRef {
        unsafe {
            let access = match classify_conditional_request(
                &request,
                ExpectedGuard::ConditionalLoad,
                self.width(addr),
                None,
                self.width(cond),
            ) {
                ConditionalAccess::Guarded(access) => access,
                ConditionalAccess::Unguarded(error) => {
                    return self.opaque_memory_value(
                        MemoryOperation::ConditionalLoad,
                        &request,
                        error,
                        &[addr, cond],
                    );
                }
            };

            let false_block = LLVMGetInsertBlock(self.builder);
            let (loaded, access_block) = self.on_true_edge(
                cond,
                c"mem.load.cond.access",
                c"mem.load.cond.cont",
                |this| {
                    let access_block = LLVMGetInsertBlock(this.builder);
                    let loaded = match access {
                        Ok(access) => this.native_load(addr, &request, access),
                        Err(error) => this.opaque_memory_value(
                            MemoryOperation::ConditionalLoad,
                            &request,
                            error,
                            &[addr, cond],
                        ),
                    };
                    (loaded, access_block)
                },
            );

            let phi = LLVMBuildPhi(
                self.builder,
                self.int_type(request.data_width_bits),
                c"mem.load.cond".as_ptr(),
            );
            let mut values = [
                loaded,
                LLVMConstNull(self.int_type(request.data_width_bits)),
            ];
            let mut blocks = [access_block, false_block];
            LLVMAddIncoming(phi, values.as_mut_ptr(), blocks.as_mut_ptr(), 2);
            phi
        }
    }

    /// A conditional store: the access (native, or a guest call) happens only
    /// on the true edge.
    pub(crate) fn lower_store_cond(
        &mut self,
        addr: LLVMValueRef,
        value: LLVMValueRef,
        cond: LLVMValueRef,
        request: MemoryAccessRequest,
    ) {
        unsafe {
            let access = match classify_conditional_request(
                &request,
                ExpectedGuard::ConditionalStore,
                self.width(addr),
                Some(self.width(value)),
                self.width(cond),
            ) {
                ConditionalAccess::Guarded(access) => access,
                ConditionalAccess::Unguarded(error) => {
                    return self.opaque_memory_effect(
                        MemoryOperation::ConditionalStore,
                        &request,
                        error,
                        &[addr, value, cond],
                    );
                }
            };

            self.on_true_edge(
                cond,
                c"mem.store.cond.access",
                c"mem.store.cond.cont",
                |this| match access {
                    Ok(access) => this.native_store(addr, value, access),
                    Err(error) => this.opaque_memory_effect(
                        MemoryOperation::ConditionalStore,
                        &request,
                        error,
                        &[addr, value, cond],
                    ),
                },
            );
        }
    }

    // ── fault-reporting (LoadTry) ──

    pub(crate) fn check_fault_reporting_loads(
        &self,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        if self.fault_reporting_loads_enabled {
            Ok(())
        } else {
            Err(
                architectura_core::BackendCapabilityError::new("fault-reporting load")
                    .with_detail("enable and bind the guest LoadTry service before lifting"),
            )
        }
    }

    /// A guarded load that reports architectural faults instead of raising
    /// them. On the true edge one guest helper returns the data and the fault
    /// bit; the data reads as zero when it faulted. The false edge yields
    /// `(0, no fault)` without calling the helper.
    pub(crate) fn lower_load_try(
        &mut self,
        addr: LLVMValueRef,
        cond: LLVMValueRef,
        request: MemoryAccessRequest,
    ) -> (LLVMValueRef, LLVMValueRef) {
        assert!(self.fault_reporting_loads_enabled);
        request.validate().expect("validated LoadTry request");
        let stem = fault_reporting_load_stem(&request);
        self.fault_reporting_loads
            .push(FaultReportingLoadDiagnostic {
                request: request.clone(),
                helper_stem: stem.clone(),
            });
        unsafe {
            assert_eq!(self.width(cond), 1);
            assert_eq!(self.width(addr), request.address_width_bits);
            let bits = request.data_width_bits;
            let before = LLVMGetInsertBlock(self.builder);
            let (data, fault, access) =
                self.on_true_edge(cond, c"mem.load.try.access", c"mem.load.try.cont", |this| {
                    let access = LLVMGetInsertBlock(this.builder);
                    let packed_bits = bits.checked_add(1).expect("bounded LoadTry result");
                    let packed = this.guest_service_call(&stem, &[addr], Some(packed_bits));
                    let (data, fault) = this.split_status_bit(packed, bits);
                    let data = LLVMBuildSelect(
                        this.builder,
                        fault,
                        LLVMConstNull(this.int_type(bits)),
                        data,
                        NONAME,
                    );
                    (data, fault, access)
                });
            let data_phi = LLVMBuildPhi(
                self.builder,
                self.int_type(bits),
                c"mem.load.try.data".as_ptr(),
            );
            let fault_phi = LLVMBuildPhi(
                self.builder,
                self.int_type(1),
                c"mem.load.try.fault".as_ptr(),
            );
            let mut blocks = [access, before];
            let mut data_values = [data, LLVMConstNull(self.int_type(bits))];
            let mut fault_values = [fault, LLVMConstNull(self.int_type(1))];
            LLVMAddIncoming(data_phi, data_values.as_mut_ptr(), blocks.as_mut_ptr(), 2);
            LLVMAddIncoming(fault_phi, fault_values.as_mut_ptr(), blocks.as_mut_ptr(), 2);
            (data_phi, fault_phi)
        }
    }
}

/// The helper stem for one LoadTry contract: a 64-bit FNV-1a hash of the
/// request's canonical encoding, so each distinct contract gets its own
/// helper symbol.
fn fault_reporting_load_stem(request: &MemoryAccessRequest) -> String {
    let mut encoder =
        architectura_core::CanonicalEncoder::new(1 << 20).expect("bounded memory descriptor");
    request
        .encode_canonical(&mut encoder)
        .expect("canonical memory descriptor");
    let hash = encoder
        .as_bytes()
        .iter()
        .fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
        });
    format!("load.try.guest.{hash:016x}")
}
