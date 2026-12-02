//! The [`IrEmitter`] implementation.
//!
//! This is deliberately a thin dispatch table: each operation either lowers to
//! one or two LLVM builder calls inline, or delegates to the module that owns
//! that part of the semantics (`arith`, `choice`, `guarded`, `memory`,
//! `opaque`). Read this file to find where an operation is lowered.

use architectura_core::{
    AtomicOp, BinOp, ChoiceBindingError, ChoiceRequest, CmpOp, FaultKind, FenceRequest, FpOp,
    InstructionExecutionGroup, IrEmitter, MemoryAccessRequest, MemoryEventContract,
    OpaqueIntrinsic, RegisterDesc, SemanticSiteRef, UnOp,
};
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use crate::llvm::arith::int_pred;
use crate::llvm::llvm::NONAME;
use crate::llvm::LlvmEmitter;

// `IrEmitter::Value` is LLVM's opaque raw handle. The trait's methods cannot be
// marked unsafe, while every implementation immediately passes those handles
// back to the LLVM C API. Handles produced by a different context remain a
// caller contract violation of this thin reference adapter.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
impl IrEmitter for LlvmEmitter {
    type Value = LLVMValueRef;

    // ── instruction lifecycle and architectural choices (`choice`) ──

    fn supports_instruction_execution_choice_groups(&self) -> bool {
        true
    }

    fn enter_instruction_execution(&mut self, group: InstructionExecutionGroup) {
        self.enter_choice_group(group);
    }

    fn predeclare_instruction_execution_choices(&mut self, requests: &[ChoiceRequest]) {
        for request in requests {
            let _ = self.choice(*request);
        }
    }

    fn predeclare_persistent_choices(
        &mut self,
        requests: &[ChoiceRequest],
    ) -> Result<(), ChoiceBindingError> {
        self.bind_persistent_choices(requests)
    }

    fn arm_repeat_instruction_execution(&mut self, parent: SemanticSiteRef<'_>) {
        self.arm_repeat_choice_group(parent);
    }

    fn can_continue_repeat_instruction_execution(&self, parent: SemanticSiteRef<'_>) -> bool {
        self.can_continue_repeat_choice_group(parent)
    }

    fn begin_instruction(&mut self) {
        self.reset_instruction_choices();
    }

    fn set_mnemonic(&mut self, _name: &str) {}

    fn temp(&mut self, bits: u16) -> LLVMValueRef {
        // Conservative/opaque SSA values are stable definitions, not LLVM's
        // per-use `undef` semantics and never poison.
        unsafe { self.frozen_unknown(self.builder, bits, c"opaque.value") }
    }

    fn choice(&mut self, request: ChoiceRequest) -> LLVMValueRef {
        self.correlated_choice(request)
    }

    // ── constants and registers ──

    fn imm(&mut self, value: u64, bits: u16) -> LLVMValueRef {
        unsafe { LLVMConstInt(self.int_type(bits), value, 0) }
    }

    fn imm_wide(&mut self, limbs: &[u64], bits: u16) -> LLVMValueRef {
        unsafe {
            LLVMConstIntOfArbitraryPrecision(
                self.int_type(bits),
                limbs.len() as u32,
                limbs.as_ptr(),
            )
        }
    }

    fn imm_signed(&mut self, value: i64, bits: u16) -> LLVMValueRef {
        unsafe { LLVMConstInt(self.int_type(bits), value as u64, 1) }
    }

    fn reg(&mut self, reg: RegisterDesc) -> LLVMValueRef {
        unsafe {
            let slot = self.reg_slot(reg.id, reg.bits);
            LLVMBuildLoad2(self.builder, self.int_type(reg.bits), slot, NONAME)
        }
    }

    fn write_reg(&mut self, reg: RegisterDesc, value: LLVMValueRef) {
        unsafe {
            let slot = self.reg_slot(reg.id, reg.bits);
            let value = self.zext_to(value, reg.bits);
            LLVMBuildStore(self.builder, value, slot);
        }
    }

    // ── integer, lane and floating-point operations (`arith`) ──

    fn binop(&mut self, op: BinOp, a: LLVMValueRef, b: LLVMValueRef, bits: u16) -> LLVMValueRef {
        self.lower_binop(op, a, b, bits)
    }

    fn unop(&mut self, op: UnOp, a: LLVMValueRef, bits: u16) -> LLVMValueRef {
        self.lower_unop(op, a, bits)
    }

    fn compare(&mut self, op: CmpOp, a: LLVMValueRef, b: LLVMValueRef) -> LLVMValueRef {
        unsafe { LLVMBuildICmp(self.builder, int_pred(op), a, b, NONAME) }
    }

    fn zext(&mut self, value: LLVMValueRef, to_bits: u16) -> LLVMValueRef {
        unsafe {
            if self.width(value) == to_bits {
                value
            } else {
                LLVMBuildZExt(self.builder, value, self.int_type(to_bits), NONAME)
            }
        }
    }

    fn sext(&mut self, value: LLVMValueRef, to_bits: u16) -> LLVMValueRef {
        unsafe {
            if self.width(value) == to_bits {
                value
            } else {
                LLVMBuildSExt(self.builder, value, self.int_type(to_bits), NONAME)
            }
        }
    }

    fn trunc(&mut self, value: LLVMValueRef, to_bits: u16) -> LLVMValueRef {
        unsafe {
            if self.width(value) == to_bits {
                value
            } else {
                LLVMBuildTrunc(self.builder, value, self.int_type(to_bits), NONAME)
            }
        }
    }

    fn extract_element(
        &mut self,
        vector: LLVMValueRef,
        lane: u32,
        element_bits: u16,
    ) -> LLVMValueRef {
        self.lower_extract_element(vector, lane, element_bits)
    }

    fn insert_element(
        &mut self,
        vector: LLVMValueRef,
        element: LLVMValueRef,
        lane: u32,
        total_bits: u16,
    ) -> LLVMValueRef {
        self.lower_insert_element(vector, element, lane, total_bits)
    }

    fn select(
        &mut self,
        cond: LLVMValueRef,
        if_true: LLVMValueRef,
        if_false: LLVMValueRef,
    ) -> LLVMValueRef {
        unsafe { LLVMBuildSelect(self.builder, cond, if_true, if_false, NONAME) }
    }

    fn fp_binop(&mut self, op: FpOp, a: LLVMValueRef, b: LLVMValueRef, bits: u16) -> LLVMValueRef {
        self.lower_fp_binop(op, a, b, bits)
    }

    // ── guest memory (`memory::access`) ──

    fn load(&mut self, addr: LLVMValueRef, request: MemoryAccessRequest) -> LLVMValueRef {
        self.lower_load(addr, request)
    }

    fn preflight_fault_reporting_load(
        &self,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        self.check_fault_reporting_loads()
    }

    fn load_try(
        &mut self,
        addr: LLVMValueRef,
        cond: LLVMValueRef,
        request: MemoryAccessRequest,
    ) -> (LLVMValueRef, LLVMValueRef) {
        self.lower_load_try(addr, cond, request)
    }

    fn store(&mut self, addr: LLVMValueRef, value: LLVMValueRef, request: MemoryAccessRequest) {
        self.lower_store(addr, value, request);
    }

    fn load_cond(
        &mut self,
        addr: LLVMValueRef,
        cond: LLVMValueRef,
        request: MemoryAccessRequest,
    ) -> LLVMValueRef {
        self.lower_load_cond(addr, cond, request)
    }

    fn store_cond(
        &mut self,
        addr: LLVMValueRef,
        value: LLVMValueRef,
        cond: LLVMValueRef,
        request: MemoryAccessRequest,
    ) {
        self.lower_store_cond(addr, value, cond, request);
    }

    // ── atomics, reservations and fences (`memory::atomic`, `memory::fence`) ──

    fn preflight_atomic_contract(&self) -> Result<(), architectura_core::BackendCapabilityError> {
        // Representable events use LLVM atomics. Other events, including
        // reservations, retain their complete request and event inputs in
        // observable guest calls with lowering diagnostics.
        Ok(())
    }

    fn preflight_guest_atomicity(
        &self,
        _policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        // Compound events stay guest calls with complete request diagnostics,
        // including the policy and group/member identities.
        Ok(())
    }

    fn atomic_rmw(
        &mut self,
        op: AtomicOp,
        addr: LLVMValueRef,
        value: LLVMValueRef,
        event: MemoryEventContract<LLVMValueRef>,
    ) -> LLVMValueRef {
        self.lower_atomic_rmw(op, addr, value, event)
    }

    fn atomic_cmpxchg(
        &mut self,
        addr: LLVMValueRef,
        expected: LLVMValueRef,
        desired: LLVMValueRef,
        event: MemoryEventContract<LLVMValueRef>,
    ) -> (LLVMValueRef, LLVMValueRef) {
        self.lower_atomic_cmpxchg(addr, expected, desired, event)
    }

    fn load_exclusive(
        &mut self,
        addr: LLVMValueRef,
        event: MemoryEventContract<LLVMValueRef>,
    ) -> LLVMValueRef {
        self.lower_load_exclusive(addr, event)
    }

    fn store_exclusive(
        &mut self,
        addr: LLVMValueRef,
        value: LLVMValueRef,
        event: MemoryEventContract<LLVMValueRef>,
    ) -> LLVMValueRef {
        self.lower_store_exclusive(addr, value, event)
    }

    fn preflight_reservation_clear(
        &self,
        _reservation: architectura_core::ReservationId,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn clear_reservation(&mut self, reservation: architectura_core::ReservationId) {
        self.lower_clear_reservation(reservation);
    }

    fn preflight_fence_contract(&self) -> Result<(), architectura_core::BackendCapabilityError> {
        // Native LLVM fences or observable guest calls retain the complete
        // typed scope, domain, access and completion request.
        Ok(())
    }

    fn fence(&mut self, request: FenceRequest) {
        self.lower_fence(request);
    }

    // ── guarded effects and faults (`guarded`) ──

    fn preserves_guarded_register_writes(&self) -> bool {
        true
    }

    fn write_reg_cond_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: LLVMValueRef,
        cond: LLVMValueRef,
        policy: architectura_core::RegisterWritePolicy,
    ) {
        self.lower_guarded_register_write(reg, value, cond, policy);
    }

    fn fault(&mut self, _kind: FaultKind) {
        self.emit_trap();
    }

    fn preserves_guarded_faults(&self) -> bool {
        true
    }

    fn trap_if(&mut self, cond: LLVMValueRef, _kind: FaultKind) {
        self.lower_trap_if(cond);
    }

    // ── structured opaque intrinsics (`opaque`) ──

    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[LLVMValueRef],
    ) -> smallvec::SmallVec<[LLVMValueRef; 4]> {
        self.try_opaque_intrinsic(descriptor, args)
            .expect("opaque descriptor must pass LLVM preflight before mutation")
    }

    fn preflight_opaque_contract(
        &self,
        descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        self.preflight_opaque_descriptor(descriptor)
            .map(|_| ())
            .map_err(|error| {
                architectura_core::BackendCapabilityError::new("structured opaque contract")
                    .with_detail(error.to_string())
            })
    }
}
