#![cfg(feature = "typed-pcode")]

use architectura::{arm64::regmap, core::*, pcode::*};
use bitwright::{
    memory::{Endian as Order, Memory},
    Context, Expr, SymbolKey, Width,
};
use foreign_ir::{
    borrowed::limits,
    solve,
    typed_pcode::{self, Access, Bytes, Transfer},
    Budget, Stop, Work,
};

fn ram() -> Memory {
    Memory::new("bytes", Width::W64, Width::W8, Order::Little).zeroed()
}
fn budget(cancelled: &mut dyn FnMut(&Work) -> bool) -> Budget<'_> {
    Budget {
        limits: limits(),
        work: Work::default(),
        cancelled,
    }
}
fn op(opcode: Opcode, output: Option<Varnode>, inputs: &[Varnode]) -> PcodeOp {
    PcodeOp {
        opcode,
        output,
        inputs: inputs.iter().copied().collect(),
    }
}
fn batch(ops: Vec<PcodeOp>) -> InstructionBatch {
    InstructionBatch {
        address: 0x1000,
        length: 4,
        ops,
    }
}
fn constant(n: u64, size: u8) -> Varnode {
    Varnode::new(Space::Const, n, size)
}
fn reg(n: u64, size: u8) -> Varnode {
    Varnode::new(Space::Register, n, size)
}
fn value(cx: &Context, e: Expr) -> u64 {
    cx.as_const(e).unwrap().unwrap().to_u64().unwrap()
}

#[test]
fn guarded_export_splits_and_preserves_a_real_memory_version() {
    let mut emitter = PcodeEmitter::new(Language::AARCH64_LE);
    emitter.begin_instruction();
    let pred = emitter.reg(regmap::flag(regmap::Z));
    let addr = emitter.reg(regmap::gpr(1, 64));
    let byte = emitter.imm(99, 8);
    let req = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
    emitter.store_cond(addr, byte, pred, req.conventional_guarded_store());
    let control =
        SemanticControl::fallthrough(DecodeTransitionIntent::Preserve, SemanticFidelity::UNKNOWN)
            .unwrap();
    let insn = emitter.finish(0x1000, 4, control).unwrap();
    let mut cx = Context::new();
    let z = cx.symbol(SymbolKey::U64(0), Width::W1).unwrap();
    let flag = cx.zext(z, Width::W8).unwrap();
    let p = cx.symbol(SymbolKey::U64(1), Width::W64).unwrap();
    let mut regs = Bytes::default();
    regs.write(&mut cx, 0x101, flag).unwrap();
    regs.write(&mut cx, 0x4008, p).unwrap();
    let mut m = ram();
    let initial = m.initial();
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let paths = typed_pcode::execute(&insn, regs, &mut m, initial, &mut cx, &mut b).unwrap();
    assert_eq!(paths.len(), 2);
    assert_eq!(b.work.memory_ops, 1);
    for exit in paths {
        let v = m.load(&mut cx, exit.memory, p, 1).unwrap();
        let actual = value(&cx, v);
        let expected = match exit.accesses.as_slice() {
            [] => {
                assert_eq!(initial, exit.memory);
                assert_eq!(actual, 0);
                cx.not(z).unwrap()
            }
            [Access::Store(_, x)] => {
                assert_eq!(value(&cx, *x), 99);
                assert_eq!(actual, 99);
                z
            }
            _ => panic!(),
        };
        let mismatch = cx.ne(expected, exit.guard).unwrap();
        assert!(solve(&mut cx, mismatch, &mut b).unwrap().is_none());
        assert_eq!(exit.transfer, Transfer::Fallthrough);
        assert_eq!(value(&cx, exit.next), 0x1004);
    }
}

#[test]
fn numeric_register_aliases_and_text_subset_agree_for_symbolic_inputs() {
    let mut cx = Context::new();
    let text = bitwright::lift::pcode(
        &mut cx,
        "(unique, 0x10, 4) = INT_ADD (register, 0x8, 4), (register, 0xc, 4)
         (register, 0x4000, 8) = INT_ZEXT (unique, 0x10, 4)",
    )
    .unwrap();
    let tmp = Varnode::new(Space::Unique, 16, 4);
    let insn = batch(vec![
        op(Opcode::IntAdd, Some(tmp), &[reg(8, 4), reg(12, 4)]),
        op(Opcode::IntZext, Some(reg(0x4000, 8)), &[tmp]),
    ]);
    let mut regs = Bytes::default();
    for offset in [8, 12] {
        regs.write(
            &mut cx,
            offset,
            text.register(&format!("reg_{offset:#x}")).unwrap(),
        )
        .unwrap();
    }
    let mut m = ram();
    let initial = m.initial();
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let exit = typed_pcode::execute(&insn, regs, &mut m, initial, &mut cx, &mut b)
        .unwrap()
        .pop()
        .unwrap();
    let result = exit.registers.read(&mut cx, 0x4000, 8).unwrap();
    let delta = cx.ne(result, text.register("reg_0x4000").unwrap()).unwrap();
    assert!(solve(&mut cx, delta, &mut b).unwrap().is_none());
    let mut regs = exit.registers;
    let byte = cx.constant_u64(Width::W8, 0x4a).unwrap();
    regs.write(&mut cx, 0x4001, byte).unwrap();
    let slice = regs.read(&mut cx, 0x4001, 1).unwrap();
    assert_eq!(value(&cx, slice), 0x4a);
    let high = regs.read(&mut cx, 0x4004, 4).unwrap();
    assert_eq!(value(&cx, high), 0);
}

#[test]
fn backward_internal_branch_fresh_unique_storage_and_transfer_kinds() {
    let mut m = ram();
    let mut cx = Context::new();
    let n = Varnode::new(Space::Unique, 0, 1);
    let init = m.initial();
    let ops = vec![
        op(Opcode::Copy, Some(n), &[constant(3, 1)]),
        op(Opcode::IntSub, Some(n), &[n, constant(1, 1)]),
        op(Opcode::Cbranch, None, &[constant(u32::MAX.into(), 4), n]),
        op(
            Opcode::IntLeft,
            Some(reg(0x4002, 1)),
            &[constant(1, 1), constant(256, 2)],
        ),
        op(Opcode::Call, None, &[Varnode::new(Space::Ram, 0xdead, 8)]),
    ];
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut paths =
        typed_pcode::execute(&batch(ops), Bytes::default(), &mut m, init, &mut cx, &mut b).unwrap();
    assert_eq!(paths.len(), 1);
    let exit = paths.pop().unwrap();
    assert_eq!(exit.transfer, Transfer::Call);
    assert_eq!(value(&cx, exit.next), 0xdead);
    let shifted = exit.registers.read(&mut cx, 0x4002, 1).unwrap();
    assert_eq!(value(&cx, shifted), 0);
    for (op, stop) in [
        (
            op(Opcode::Copy, Some(reg(0x4002, 1)), &[n]),
            Stop::MissingDefinition,
        ),
        (
            op(Opcode::Load, Some(n), &[constant(1, 4), constant(0, 8)]),
            Stop::Unsupported,
        ),
        (
            op(Opcode::Branch, None, &[constant(4, 4)]),
            Stop::Unsupported,
        ),
        (op(Opcode::Branch, None, &[constant(0, 4)]), Stop::Visits),
    ] {
        let r = typed_pcode::execute(
            &batch(vec![op]),
            exit.registers.clone(),
            &mut m,
            exit.memory,
            &mut cx,
            &mut budget(&mut |_| false),
        );
        assert_eq!(r.err(), Some(stop));
    }
}

#[test]
fn boolean_negate_matches_the_pinned_executor_for_all_byte_values() {
    for n in 0..=255 {
        let mut cx = Context::new();
        let mut m = ram();
        let initial = m.initial();
        let instruction = batch(vec![op(
            Opcode::BoolNegate,
            Some(reg(0x4000, 1)),
            &[constant(n, 1)],
        )]);
        let exit = typed_pcode::execute(
            &instruction,
            Bytes::default(),
            &mut m,
            initial,
            &mut cx,
            &mut budget(&mut |_| false),
        )
        .unwrap()
        .pop()
        .unwrap();
        let v = exit.registers.read(&mut cx, 0x4000, 1).unwrap();
        assert_eq!(value(&cx, v), n ^ 1);
    }
}

#[test]
fn overlapping_little_endian_accesses_feed_a_return() {
    let mut m = ram();
    let mut cx = Context::new();
    let initial = m.initial();
    let id = constant(Language::AARCH64_LE.ram_space_id.into(), 4);
    let code = batch(vec![
        op(
            Opcode::Store,
            None,
            &[id, constant(8, 8), constant(0x04030201, 4)],
        ),
        op(
            Opcode::Store,
            None,
            &[id, constant(10, 8), constant(0x1234, 2)],
        ),
        op(Opcode::Load, Some(reg(0x4000, 2)), &[id, constant(9, 8)]),
        op(Opcode::IntZext, Some(reg(0x4000, 8)), &[reg(0x4000, 2)]),
        op(Opcode::Return, None, &[reg(0x4000, 8)]),
    ]);
    let mut poll = |_: &Work| false;
    let mut b = budget(&mut poll);
    let exit = typed_pcode::execute(&code, Bytes::default(), &mut m, initial, &mut cx, &mut b)
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(b.work.memory_ops, 3);
    assert!(matches!(
        exit.accesses[..],
        [Access::Store(..), Access::Store(..), Access::Load(..)]
    ));
    assert_eq!(exit.transfer, Transfer::Return);
    assert_eq!(value(&cx, exit.next), 0x3402);
}

#[test]
fn the_pc_tracks_transfers_and_fallthrough_between_batches() {
    let mut m = ram();
    let mut cx = Context::new();
    let mut poll = |_: &Work| false;
    let mut b = budget(&mut poll);
    let pc = reg(0, 8);
    let dst = reg(0x4000, 8);
    let mut regs = Bytes::default();
    let stale = cx.zero(Width::W64).unwrap();
    regs.write(&mut cx, 0, stale).unwrap();
    let mut version = m.initial();
    for (address, next) in [(0x1000, 0x2000), (0x2000, 0x2004)] {
        let mut insn = batch(vec![op(Opcode::Copy, Some(dst), &[pc])]);
        insn.address = address;
        if address == 0x1000 {
            insn.ops.push(op(
                Opcode::Branch,
                None,
                &[Varnode::new(Space::Ram, next, 8)],
            ));
        }
        let exit = typed_pcode::execute(&insn, regs, &mut m, version, &mut cx, &mut b)
            .unwrap()
            .pop()
            .unwrap();
        regs = exit.registers;
        version = exit.memory;
        let observed = regs.read(&mut cx, dst.offset, 8).unwrap();
        assert_eq!(value(&cx, observed), address);
        let saved_pc = regs.read(&mut cx, 0, 8).unwrap();
        assert_eq!(value(&cx, saved_pc), next);
        assert_eq!(value(&cx, exit.next), next);
    }
    let partial = batch(vec![op(Opcode::Copy, Some(reg(7, 1)), &[constant(0, 1)])]);
    assert_eq!(
        typed_pcode::execute(&partial, regs, &mut m, version, &mut cx, &mut b).err(),
        Some(Stop::Unsupported)
    );
}

#[test]
fn failed_operations_still_charge_the_arena() {
    let mut m = ram();
    let mut cx = Context::new();
    let mut poll = |_: &Work| false;
    let mut b = budget(&mut poll);
    let initial = m.initial();
    let malformed = batch(vec![op(
        Opcode::Copy,
        Some(reg(0x4000, 2)),
        &[constant(123, 1)],
    )]);
    assert_eq!(
        typed_pcode::execute(
            &malformed,
            Bytes::default(),
            &mut m,
            initial,
            &mut cx,
            &mut b
        )
        .err(),
        Some(Stop::Unsupported)
    );
    assert_eq!(b.work.expressions, cx.len());
}
