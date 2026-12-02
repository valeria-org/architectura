//! Architectural register storage: one width-typed `alloca` per register view,
//! defined in the prologue so it dominates every body block.

use architectura_core::RegisterId;
use llvm_sys::core::*;
use llvm_sys::prelude::*;

use crate::llvm::LlvmEmitter;

impl LlvmEmitter {
    /// The storage slot of register view `(id, bits)`, created on first use.
    pub(crate) unsafe fn reg_slot(&mut self, id: RegisterId, bits: u16) -> LLVMValueRef {
        unsafe {
            let key = (id, bits);
            if let Some(&slot) = self.regs.get(&key) {
                return slot;
            }

            // Register slots must dominate every body block. Temporarily insert at
            // the start of the retained prologue, then restore the body cursor. The
            // frozen initializer makes an imported but unwritten architectural
            // register one stable, non-poison unknown rather than an uninitialized
            // load whose value may vary between uses.
            let current = LLVMGetInsertBlock(self.builder);
            self.position_at_prologue_start(self.builder);
            let slot = LLVMBuildAlloca(self.builder, self.int_type(bits), c"reg".as_ptr());
            let unknown = self.frozen_unknown(self.builder, bits, c"reg.init");
            LLVMBuildStore(self.builder, unknown, slot);
            if !current.is_null() {
                LLVMPositionBuilderAtEnd(self.builder, current);
            }
            self.regs.insert(key, slot);
            slot
        }
    }
}
