use super::{bytes, constant, ExportError, Opcode, PcodeEmitter, Space, Value, Varnode};
use crate::core::{
    BackendCapabilityError, BinOp, ChoiceRequest, CmpOp, FaultKind, IndexedRegisterBank, IrEmitter,
    MemoryAccessRequest, OpaqueIntrinsic, ProgressModel, RegisterDesc, RegisterId,
    RegisterWritePolicy, TransactionModel, UnOp,
};
use smallvec::SmallVec;

impl PcodeEmitter {
    fn normalize(&mut self, node: Varnode, bits: u16) -> Value {
        let node = if bits.is_multiple_of(8) {
            node
        } else {
            self.op(Opcode::IntAnd, bits, &[node, constant(u64::MAX, bits)])
        };
        Value { node, bits }
    }

    /// Replicate a logical sign bit through the unused part of its last byte
    /// before a signed comparison, extension, or arithmetic right shift.
    fn signed(&mut self, value: Value) -> Varnode {
        let padding = u16::from(value.node.size_bytes) * 8 - value.bits;
        if padding == 0 {
            return value.node;
        }
        let count = constant(u64::from(padding), 8);
        let shifted = self.op(Opcode::IntLeft, value.bits, &[value.node, count]);
        self.op(Opcode::IntSright, value.bits, &[shifted, count])
    }

    fn extend(&mut self, value: Value, bits: u16, signed: bool) -> Value {
        if bits < value.bits || bits > 64 {
            return self.fail(ExportError::Width);
        }
        if bits == value.bits {
            return value;
        }
        let mut node = if signed {
            self.signed(value)
        } else {
            value.node
        };
        if bytes(bits) > node.size_bytes {
            let opcode = if signed {
                Opcode::IntSext
            } else {
                Opcode::IntZext
            };
            node = self.op(opcode, bits, &[node]);
        }
        self.normalize(node, bits)
    }
}

impl IrEmitter for PcodeEmitter {
    type Value = Value;

    fn flag_demand(&self) -> crate::core::FlagDemand {
        use crate::core::{Flag, FlagDemand};
        // Every AArch64 status flag. Parity and auxiliary carry are absent.
        FlagDemand::only(Flag::Zero)
            .with(Flag::Sign)
            .with(Flag::Carry)
            .with(Flag::Overflow)
    }

    fn begin_instruction(&mut self) {
        if self.began || !self.ops.is_empty() {
            self.fail(ExportError::InstructionBoundary);
        }
        self.began = true;
    }

    fn set_source_address(&mut self, va: u64) {
        if self.source.replace(va).is_some_and(|prior| prior != va) {
            self.fail(ExportError::InstructionBoundary);
        }
    }

    fn set_compound_instruction(
        &mut self,
        spec: Option<crate::core::CompoundInstructionSpecRef<'_>>,
    ) {
        if spec.is_some() {
            self.fail(ExportError::Unsupported("compound instruction"));
        }
    }

    fn temp(&mut self, _: u16) -> Value {
        self.fail(ExportError::Unsupported("unconstrained temporary"))
    }

    fn choice(&mut self, _: ChoiceRequest) -> Value {
        self.fail(ExportError::Unsupported("choice"))
    }

    fn imm(&mut self, value: u64, bits: u16) -> Value {
        if !(1..=64).contains(&bits) {
            return self.fail(ExportError::Width);
        }
        Value {
            node: constant(value, bits),
            bits,
        }
    }

    fn snapshot(&mut self, value: Value, bits: u16) -> Value {
        if bits != value.bits {
            return self.fail(ExportError::Width);
        }
        Value {
            node: self.op(Opcode::Copy, bits, &[value.node]),
            bits,
        }
    }

    fn reg(&mut self, reg: RegisterDesc) -> Value {
        if reg.id == RegisterId::physical(32, 1) && matches!(reg.bits, 8 | 16 | 32 | 64) {
            return self.imm(0, reg.bits);
        }
        let Some(input) = self.language.register(reg) else {
            return self.fail(ExportError::Register(reg));
        };
        let node = self.op(Opcode::Copy, reg.bits, &[input]);
        self.normalize(node, reg.bits)
    }

    fn binop(&mut self, op: BinOp, a: Value, b: Value, bits: u16) -> Value {
        let shift = matches!(op, BinOp::Shl | BinOp::LShr | BinOp::AShr);
        if a.bits != bits || (!shift && b.bits != bits) {
            return self.fail(ExportError::Width);
        }
        // Architectura shifts are partial, whereas raw P-Code shifts are
        // total. Never accept a count that could be outside the domain.
        if shift && !(b.node.space == Space::Const && b.node.offset < u64::from(bits)) {
            return self.fail(ExportError::Unsupported("unproven shift count"));
        }
        let opcode = match op {
            BinOp::Add => Opcode::IntAdd,
            BinOp::Sub => Opcode::IntSub,
            BinOp::Mul => Opcode::IntMult,
            BinOp::And | BinOp::AndNot => Opcode::IntAnd,
            BinOp::Or | BinOp::OrNot => Opcode::IntOr,
            BinOp::Xor | BinOp::Xnor => Opcode::IntXor,
            BinOp::Shl => Opcode::IntLeft,
            BinOp::LShr => Opcode::IntRight,
            BinOp::AShr => Opcode::IntSright,
            _ => return self.fail(ExportError::Unsupported("integer binary operation")),
        };
        let left = if op == BinOp::AShr {
            self.signed(a)
        } else {
            a.node
        };
        let right = if matches!(op, BinOp::AndNot | BinOp::OrNot | BinOp::Xnor) {
            self.op(Opcode::IntNegate, bits, &[b.node])
        } else {
            b.node
        };
        let result = self.op(opcode, bits, &[left, right]);
        self.normalize(result, bits)
    }

    fn unop(&mut self, op: UnOp, a: Value, bits: u16) -> Value {
        if a.bits != bits {
            return self.fail(ExportError::Width);
        }
        let opcode = match op {
            UnOp::Not => Opcode::IntNegate,
            UnOp::Neg => Opcode::Int2comp,
            _ => return self.fail(ExportError::Unsupported("integer unary operation")),
        };
        let result = self.op(opcode, bits, &[a.node]);
        self.normalize(result, bits)
    }

    fn compare(&mut self, op: CmpOp, a: Value, b: Value) -> Value {
        if a.bits != b.bits {
            return self.fail(ExportError::Width);
        }
        let opcode = match op {
            CmpOp::Eq => Opcode::IntEqual,
            CmpOp::Ne => Opcode::IntNotequal,
            CmpOp::ULt | CmpOp::UGt => Opcode::IntLess,
            CmpOp::ULe | CmpOp::UGe => Opcode::IntLessequal,
            CmpOp::SLt | CmpOp::SGt => Opcode::IntSless,
            CmpOp::SLe | CmpOp::SGe => Opcode::IntSlessequal,
            _ => return self.fail(ExportError::Unsupported("comparison")),
        };
        let mut args = if matches!(opcode, Opcode::IntSless | Opcode::IntSlessequal) {
            [self.signed(a), self.signed(b)]
        } else {
            [a.node, b.node]
        };
        if matches!(op, CmpOp::UGt | CmpOp::UGe | CmpOp::SGt | CmpOp::SGe) {
            args.reverse();
        }
        Value {
            node: self.op(opcode, 1, &args),
            bits: 1,
        }
    }

    fn zext(&mut self, value: Value, bits: u16) -> Value {
        self.extend(value, bits, false)
    }

    fn sext(&mut self, value: Value, bits: u16) -> Value {
        self.extend(value, bits, true)
    }

    fn trunc(&mut self, value: Value, bits: u16) -> Value {
        if bits == 0 || bits > value.bits {
            return self.fail(ExportError::Width);
        }
        let node = if bytes(bits) < value.node.size_bytes {
            self.op(Opcode::Subpiece, bits, &[value.node, constant(0, 32)])
        } else {
            value.node
        };
        self.normalize(node, bits)
    }

    fn select(&mut self, cond: Value, yes: Value, no: Value) -> Value {
        if yes.bits != no.bits {
            return self.fail(ExportError::Width);
        }
        let node = self.op(Opcode::Copy, no.bits, &[no.node]);
        self.guarded(cond, |e| e.push(Opcode::Copy, Some(node), &[yes.node]));
        Value {
            node,
            bits: no.bits,
        }
    }

    fn write_reg(&mut self, reg: RegisterDesc, value: Value) {
        self.write_reg_with_policy(reg, value, RegisterWritePolicy::Default);
    }

    fn write_reg_with_policy(
        &mut self,
        mut reg: RegisterDesc,
        mut value: Value,
        policy: RegisterWritePolicy,
    ) {
        if reg.bits != value.bits {
            self.fail(ExportError::Width);
            return;
        }
        if reg.id == RegisterId::physical(32, 1) && matches!(reg.bits, 32 | 64) {
            return;
        }
        if reg.bits == 32 && policy != RegisterWritePolicy::Merge {
            value = self.zext(value, 64);
            reg.bits = 64;
        } else if reg.bits < 32 && (reg.bits != 1 || policy == RegisterWritePolicy::ZeroUpper) {
            self.fail(ExportError::Register(reg));
            return;
        }
        let Some(out) = self.language.register(reg) else {
            self.fail(ExportError::Register(reg));
            return;
        };
        self.push(Opcode::Copy, Some(out), &[value.node]);
        self.mutated = true;
    }

    fn preserves_guarded_register_writes(&self) -> bool {
        true
    }

    fn write_reg_cond_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: Value,
        cond: Value,
        policy: RegisterWritePolicy,
    ) {
        self.guarded(cond, |e| e.write_reg_with_policy(reg, value, policy));
    }

    fn write_indexed_register(&mut self, bank: IndexedRegisterBank, index: Value, value: Value) {
        if bank.validate().is_err() {
            self.fail(ExportError::Unsupported("invalid indexed register bank"));
            return;
        }
        if index.bits != bank.index_bits() || value.bits != bank.element_bits() {
            self.fail(ExportError::Width);
            return;
        }
        // Checked programs prove the index is in range. Guard each complete
        // write, since even rewriting an unchanged W would clear X[63:32].
        for slot in 0..bank.count() {
            if self.error.is_some() {
                return;
            }
            let reg = bank.register(slot).expect("validated bank member");
            let id = self.imm(u64::from(slot), index.bits);
            let selected = self.compare(CmpOp::Eq, index, id);
            self.write_reg_cond_with_policy(reg, value, selected, RegisterWritePolicy::Default);
        }
    }

    fn load(&mut self, addr: Value, request: MemoryAccessRequest) -> Value {
        self.read_memory(addr, None, request)
    }

    fn load_cond(&mut self, addr: Value, cond: Value, request: MemoryAccessRequest) -> Value {
        self.read_memory(addr, Some(cond), request)
    }

    fn store(&mut self, addr: Value, value: Value, request: MemoryAccessRequest) {
        self.write_memory(addr, value, None, request);
    }

    fn store_cond(&mut self, addr: Value, value: Value, cond: Value, request: MemoryAccessRequest) {
        self.write_memory(addr, value, Some(cond), request);
    }

    fn preflight_opaque_contract(
        &self,
        descriptor: &OpaqueIntrinsic,
    ) -> Result<(), BackendCapabilityError> {
        if super::memory::address_contract(descriptor) {
            Ok(())
        } else {
            Err(BackendCapabilityError::new(
                "unsupported raw P-Code user operation",
            ))
        }
    }

    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[Value],
    ) -> SmallVec<[Value; 4]> {
        if let Some(pair) = super::memory::flat_address(&descriptor, args) {
            return SmallVec::from_slice(&pair);
        }
        let placeholder = self.fail(ExportError::Unsupported("opaque operation"));
        smallvec::smallvec![placeholder; descriptor.outputs.len()]
    }

    fn fault(&mut self, _: FaultKind) {
        self.fail(ExportError::Unsupported("architectural fault"));
    }

    fn set_progress_model(&mut self, model: ProgressModel) {
        if model != ProgressModel::Exact {
            self.fail(ExportError::Unsupported("progress model"));
        }
    }

    fn set_transaction_model(&mut self, model: TransactionModel) {
        if model != TransactionModel::Restartable {
            self.fail(ExportError::Unsupported("transaction model"));
        }
    }
}
