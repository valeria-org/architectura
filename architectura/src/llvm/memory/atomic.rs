//! Atomic read-modify-write, compare-exchange, exclusive accesses and
//! reservation clears.
//!
//! Exclusive (load-linked / store-conditional) accesses always use guest calls:
//! LLVM has no reservation monitor to lower them onto.

use architectura_core::{AtomicOp, IrEmitter, MemoryEventContract, MemoryEventKind};
use llvm_sys::core::*;
use llvm_sys::prelude::*;
use llvm_sys::LLVMAtomicRMWBinOp;

use super::classify::{classify_atomic_event, llvm_failure_ordering};
use crate::llvm::llvm::NONAME;
use crate::llvm::{LlvmEmitter, MemoryLoweringError, MemoryOperation};

impl LlvmEmitter {
    /// A native `atomicrmw`, or a guest call when the event or operation is
    /// not representable. `Clr` (clear bits) is `and` with the complement.
    pub(crate) fn lower_atomic_rmw(
        &mut self,
        op: AtomicOp,
        addr: LLVMValueRef,
        value: LLVMValueRef,
        event: MemoryEventContract<LLVMValueRef>,
    ) -> LLVMValueRef {
        unsafe {
            let request = event.request().clone();
            let lowered = classify_atomic_event(
                &event,
                MemoryEventKind::ReadModifyWrite,
                self.width(addr),
                self.width(value),
            )
            .and_then(|access| {
                llvm_rmw_op(op)
                    .map(|rmw| (access, rmw))
                    .ok_or(MemoryLoweringError::UnsupportedAtomicOperation(op))
            });
            let (access, rmw) = match lowered {
                Ok(lowered) => lowered,
                Err(error) => {
                    let args = event_args(&[addr, value], &event);
                    return self.opaque_memory_value(
                        MemoryOperation::AtomicRmw,
                        &request,
                        error,
                        &args,
                    );
                }
            };
            let value = if matches!(op, AtomicOp::Clr) {
                LLVMBuildNot(self.builder, value, NONAME)
            } else {
                value
            };
            let ptr = LLVMBuildIntToPtr(self.builder, addr, self.ptr_type(), NONAME);
            let result = LLVMBuildAtomicRMW(self.builder, rmw, ptr, value, access.ordering, 0);
            LLVMSetVolatile(result, i32::from(access.volatile));
            result
        }
    }

    /// A strong native `cmpxchg` returning `(old value, success)`, or a guest
    /// call when the event, operand widths or failure ordering are not
    /// representable.
    pub(crate) fn lower_atomic_cmpxchg(
        &mut self,
        addr: LLVMValueRef,
        expected: LLVMValueRef,
        desired: LLVMValueRef,
        event: MemoryEventContract<LLVMValueRef>,
    ) -> (LLVMValueRef, LLVMValueRef) {
        unsafe {
            let request = event.request().clone();
            let desired_bits = self.width(desired);
            let lowered = classify_atomic_event(
                &event,
                MemoryEventKind::CompareExchange,
                self.width(addr),
                self.width(expected),
            )
            .and_then(|access| {
                if desired_bits == request.data_width_bits {
                    Ok(access)
                } else {
                    Err(MemoryLoweringError::DataWidthMismatch {
                        expected: request.data_width_bits,
                        actual: desired_bits,
                    })
                }
            })
            .and_then(|access| {
                llvm_failure_ordering(
                    event.descriptor().compare_exchange_failure_ordering,
                    access.ordering,
                )
                .map(|failure| (access, failure))
                .ok_or(MemoryLoweringError::UnsupportedEventDescriptor(
                    event.descriptor(),
                ))
            });
            let (access, failure) = match lowered {
                Ok(lowered) => lowered,
                Err(error) => {
                    let args = event_args(&[addr, expected, desired], &event);
                    return self.opaque_compare_exchange(
                        &request,
                        error,
                        &args,
                        event.descriptor().writeback_on_failure,
                    );
                }
            };
            let ptr = LLVMBuildIntToPtr(self.builder, addr, self.ptr_type(), NONAME);
            let result = LLVMBuildAtomicCmpXchg(
                self.builder,
                ptr,
                expected,
                desired,
                access.ordering,
                failure,
                0,
            );
            LLVMSetWeak(result, 0);
            LLVMSetVolatile(result, i32::from(access.volatile));
            let old = LLVMBuildExtractValue(self.builder, result, 0, NONAME);
            let ok = LLVMBuildExtractValue(self.builder, result, 1, NONAME);
            (old, ok)
        }
    }

    /// Always a guest call. The diagnostic names the first unsupported field,
    /// or the reservation itself when everything else is representable.
    pub(crate) fn lower_load_exclusive(
        &mut self,
        addr: LLVMValueRef,
        event: MemoryEventContract<LLVMValueRef>,
    ) -> LLVMValueRef {
        unsafe {
            let request = event.request().clone();
            let error = classify_atomic_event(
                &event,
                MemoryEventKind::LoadExclusive,
                self.width(addr),
                request.data_width_bits,
            )
            .err()
            .unwrap_or(MemoryLoweringError::UnsupportedReservation(
                request.reservation,
            ));
            let args = event_args(&[addr], &event);
            self.opaque_memory_value(MemoryOperation::LoadExclusive, &request, error, &args)
        }
    }

    /// Always a guest call returning the 1-bit store status. Diagnosed like
    /// [`Self::lower_load_exclusive`].
    pub(crate) fn lower_store_exclusive(
        &mut self,
        addr: LLVMValueRef,
        value: LLVMValueRef,
        event: MemoryEventContract<LLVMValueRef>,
    ) -> LLVMValueRef {
        unsafe {
            let request = event.request().clone();
            let error = classify_atomic_event(
                &event,
                MemoryEventKind::StoreExclusive,
                self.width(addr),
                self.width(value),
            )
            .err()
            .unwrap_or(MemoryLoweringError::UnsupportedReservation(
                request.reservation,
            ));
            let args = event_args(&[addr, value], &event);
            self.opaque_store_exclusive(&request, error, &args)
        }
    }

    /// A guest call that clears reservation monitor `reservation`.
    pub(crate) fn lower_clear_reservation(
        &mut self,
        reservation: architectura_core::ReservationId,
    ) {
        let monitor = self.imm(u64::from(reservation.0), 32);
        unsafe {
            self.guest_service_call("reservation.clear", &[monitor], None);
        }
    }
}

/// The native `atomicrmw` operation for `op`, if LLVM has one.
fn llvm_rmw_op(op: AtomicOp) -> Option<LLVMAtomicRMWBinOp> {
    use LLVMAtomicRMWBinOp::*;
    Some(match op {
        AtomicOp::Add => LLVMAtomicRMWBinOpAdd,
        AtomicOp::Sub => LLVMAtomicRMWBinOpSub,
        AtomicOp::And => LLVMAtomicRMWBinOpAnd,
        AtomicOp::Or => LLVMAtomicRMWBinOpOr,
        AtomicOp::Xor => LLVMAtomicRMWBinOpXor,
        AtomicOp::Xchg => LLVMAtomicRMWBinOpXchg,
        AtomicOp::Min | AtomicOp::SMin => LLVMAtomicRMWBinOpMin,
        AtomicOp::Max | AtomicOp::SMax => LLVMAtomicRMWBinOpMax,
        AtomicOp::UMin => LLVMAtomicRMWBinOpUMin,
        AtomicOp::UMax => LLVMAtomicRMWBinOpUMax,
        AtomicOp::Clr => LLVMAtomicRMWBinOpAnd,
        _ => return None,
    })
}

/// Fallback call arguments: the operands, then every dynamic event input the
/// contract carries, so the guest call sees the complete event.
fn event_args(
    operands: &[LLVMValueRef],
    event: &MemoryEventContract<LLVMValueRef>,
) -> Vec<LLVMValueRef> {
    let inputs = event.inputs();
    let mut args = operands.to_vec();
    args.extend(inputs.predicate);
    args.extend(inputs.dynamic_transfer_mask);
    args.extend(inputs.false_data_passthrough);
    args.extend(inputs.false_status_passthrough);
    args
}
