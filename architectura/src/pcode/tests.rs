use super::*;
use crate::core::{
    AddrSpace, AnnulRule, BinOp, CmpOp, IndexedRegisterBank, IrEmitter, MemoryAccessRequest,
    MemoryEndian, MemoryOrdering, RegisterWritePolicy, Target, TransactionModel,
};

fn emitter() -> PcodeEmitter {
    PcodeEmitter::new(Language::AARCH64_LE)
}

fn finish(e: PcodeEmitter) -> Result<InstructionBatch, ExportError> {
    e.finish_effect(0x1000, 4, ControlEffect::FallThrough)
}

fn gpr(n: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(n, 1, bits)
}

fn access() -> MemoryAccessRequest {
    MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little)
}

#[test]
fn alias_reads_survive_a_parent_write() {
    let mut e = emitter();
    let x = e.reg(gpr(0, 64));
    let a = e.reg(gpr(1, 32));
    let b = e.reg(gpr(2, 32));
    let sum = e.binop(BinOp::Add, a, b, 32);
    e.write_reg(gpr(0, 32), sum);
    e.write_reg(gpr(1, 64), x);
    let ops = finish(e).unwrap().ops;
    assert_eq!(ops[0].inputs[0], Varnode::new(Space::Register, 0x4000, 8));
    assert_eq!(ops[0].output.unwrap().space, Space::Unique);
    assert_eq!(ops[3].opcode, Opcode::IntAdd);
    assert_eq!(ops[3].output.unwrap().size_bytes, 4);
    assert_eq!(ops[4].opcode, Opcode::IntZext);
    assert_eq!(ops[5].output, Some(ops[0].inputs[0]));
    assert_eq!(ops[6].inputs[0], ops[0].output.unwrap());
}

#[test]
fn indexed_w_write_skips_the_unselected_parent_update() {
    let bank = IndexedRegisterBank::new(gpr(0, 32).id, 2, 1, 32).unwrap();
    let mut e = emitter();
    let index = e.imm(1, 1);
    let value = e.imm(0x8765_4321, 32);
    e.write_indexed_register(bank, index, value);
    let ops = finish(e).unwrap().ops;
    assert_eq!(ops.len(), 10);
    let (writes, _) = ops.as_chunks::<5>();
    for (slot, [eq, negate, skip, extend, copy]) in writes.iter().enumerate() {
        assert_eq!(eq.opcode, Opcode::IntEqual);
        assert_eq!(
            eq.inputs.as_slice(),
            &[index.node, constant(slot as u64, 1)]
        );
        assert_eq!(negate.opcode, Opcode::BoolNegate);
        assert_eq!(negate.inputs[0], eq.output.unwrap());
        assert_eq!(skip.opcode, Opcode::Cbranch);
        assert_eq!(
            skip.inputs.as_slice(),
            &[constant(3, 32), negate.output.unwrap()]
        );
        assert_eq!(extend.opcode, Opcode::IntZext);
        assert_eq!(extend.inputs[0], value.node);
        assert_eq!(copy.opcode, Opcode::Copy);
        assert_eq!(copy.inputs[0], extend.output.unwrap());
        assert_eq!(
            copy.output,
            Language::AARCH64_LE.register(gpr(slot as u32, 64))
        );
    }

    let mut e = emitter();
    let wide_index = e.imm(1, 8);
    let value = e.imm(0, 32);
    e.write_indexed_register(bank, wide_index, value);
    assert_eq!(finish(e), Err(ExportError::Width));
}

#[test]
fn local_guards_and_guest_destinations_use_distinct_spaces() {
    let mut e = emitter();
    let addr = e.reg(gpr(1, 64));
    let zero = e.imm(0, 64);
    let pred = e.compare(CmpOp::Ne, addr, zero);
    let data = e.load_cond(addr, pred, access().conventional_guarded_load());
    e.write_reg_cond_with_policy(gpr(2, 32), data, pred, RegisterWritePolicy::Default);
    let out = e
        .finish_effect(
            0x1000,
            4,
            ControlEffect::Branch {
                cond: pred,
                taken: Target::direct(0x2000),
                fallthrough: 0x1004,
                delay_slots: 0,
                annul: AnnulRule::None,
            },
        )
        .unwrap();
    let mut branches = out
        .ops
        .iter()
        .enumerate()
        .filter(|(_, op)| op.opcode == Opcode::Cbranch);
    let (skip, first) = branches.next().unwrap();
    assert_eq!(first.inputs[0], constant(2, 32));
    assert_eq!(first.inputs[1].size_bytes, 1);
    let load = &out.ops[skip + 1];
    assert_eq!(load.opcode, Opcode::Load);
    assert_eq!(load.inputs[0], constant(433, 32));
    assert_eq!(out.ops[skip - 2].inputs[0], constant(0, 32));
    assert_eq!(branches.next().unwrap().1.inputs[0], constant(3, 32));
    assert_eq!(
        branches.next().unwrap().1.inputs[0],
        Varnode::new(Space::Ram, 0x2000, 8)
    );
}

#[test]
fn stores_are_skipped_entirely_and_cannot_precede_a_fault() {
    let mut e = emitter();
    let addr = e.imm(0x2000, 64);
    let data = e.imm(7, 32);
    let cond = e.imm(0, 1);
    e.store_cond(addr, data, cond, access().conventional_guarded_store());
    let ops = finish(e).unwrap().ops;
    assert_eq!(ops[1].inputs[0], constant(2, 32));
    assert_eq!(ops[2].opcode, Opcode::Store);
    let mut e = emitter();
    let addr = e.imm(0x2000, 64);
    let data = e.imm(7, 32);
    e.store(addr, data, access());
    e.load(addr, access());
    assert!(matches!(finish(e), Err(ExportError::Unsupported(_))));
}

#[test]
fn signed_non_byte_widths_and_predicates_are_normalized() {
    let mut e = emitter();
    let small = e.imm(0xff, 5);
    assert_eq!(small.node.offset, 31);
    let wide = e.sext(small, 9);
    assert_eq!(wide.node.size_bytes, 2);
    let bit = e.trunc(wide, 1);
    assert_eq!(bit.node.size_bytes, 1);
    let ops = finish(e).unwrap().ops;
    assert_eq!(ops[0].inputs[1], constant(3, 8));
    assert_eq!(ops[1].opcode, Opcode::IntSright);
    assert_eq!(ops[2].opcode, Opcode::IntSext);
    assert_eq!(ops[3].inputs[1], constant(0x1ff, 16));
    assert_eq!(ops[4].opcode, Opcode::Subpiece);
    assert_eq!(ops[5].inputs[1], constant(1, 8));
}

#[test]
fn errors_discard_the_batch_and_preserve_the_first_failure() {
    let mut e = emitter();
    let v = e.reg(gpr(0, 64));
    let count = e.imm(256, 64);
    e.binop(BinOp::LShr, v, count, 64);
    e.temp(128);
    assert_eq!(
        finish(e),
        Err(ExportError::Unsupported("unproven shift count"))
    );

    let mut e = emitter().with_op_limit(1);
    let pred = e.imm(1, 1);
    e.select(pred, pred, pred);
    assert_eq!(finish(e), Err(ExportError::OperationLimit));

    let mut e = emitter();
    e.begin_instruction();
    e.begin_instruction();
    assert_eq!(finish(e), Err(ExportError::InstructionBoundary));

    let mut e = emitter();
    e.set_transaction_model(TransactionModel::Progressive);
    assert!(finish(e).is_err());
    let mut e = emitter();
    let addr = e.imm(0, 64);
    let mut order = access();
    order.ordering = MemoryOrdering::Acquire;
    e.load(addr, order);
    assert!(finish(e).is_err());
    let mut other = Language::AARCH64_LE;
    other.endian = Endian::Big;
    assert!(finish(PcodeEmitter::new(other)).is_err());
    assert!(emitter()
        .finish_effect(0x1000, 4, ControlEffect::Return { target: None })
        .is_err());
}

#[test]
fn rejects_mismatched_metadata_and_unmodeled_effects() {
    let mut e = emitter();
    e.set_source_address(0x1004);
    assert_eq!(finish(e), Err(ExportError::InstructionBoundary));

    let mut e = emitter();
    e.reg(gpr(0, 64));
    assert_eq!(finish(e.with_op_limit(0)), Err(ExportError::OperationLimit));

    let mut e = emitter();
    e.intrinsic_value("unknown", &[], 32);
    assert!(matches!(finish(e), Err(ExportError::Unsupported(_))));

    let mut e = emitter();
    let pred = e.imm(1, 1);
    let branch = ControlEffect::Branch {
        cond: pred,
        taken: Target::direct(0x1234),
        fallthrough: 0x1008,
        delay_slots: 1,
        annul: AnnulRule::None,
    };
    assert!(e.finish_effect(0x1000, 4, branch).is_err());
}
