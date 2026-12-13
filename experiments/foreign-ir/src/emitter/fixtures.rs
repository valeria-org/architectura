//! Inputs and checked lift shared by conformance tests and the release benchmark.
//! All words use X0 as destination, X1 and X2 as inputs.
use std::collections::BTreeMap;

use architectura::arm64::{self, decode, regmap::gpr, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::core::*;
use architectura::ir::{
    register_view, BasicBlock, BlockId, Function, ParentReg, RtlEmitter, Terminator,
};
use architectura::symex;
use bitwright::memory::{Endian as Order, Memory};
use bitwright::{Context, Expr, SymbolKey, Width};
use foreign_ir::emitter::{AccessFault, Effect, Emitter, State};
use foreign_ir::{Budget, Limits, Stop, Work};

pub const ARITHMETIC: [(&str, u32); 4] = [
    ("add", 0x8b02_0020),
    ("sub", 0xcb02_0020),
    ("eor", 0xca02_0020),
    ("adds", 0xab02_0020),
];

pub fn memory() -> Memory {
    Memory::new("bytes", Width::W64, Width::W8, Order::Little).zeroed()
}

pub fn allow(
    _: &mut Context,
    _: MemoryEventKind,
    _: Expr,
    _: &MemoryAccessRequest,
) -> Result<Option<AccessFault>, Stop> {
    Ok(None)
}

pub fn budget(cancelled: &mut dyn FnMut(&Work) -> bool) -> Budget<'_> {
    Budget {
        limits: Limits {
            steps: 1024,
            ..Limits::default()
        },
        work: Work::default(),
        cancelled,
    }
}

pub fn parent(reg: RegisterDesc) -> ParentReg {
    register_view(reg, &ARM64_MANIFEST.register_file).parent
}

pub fn lift<E: IrEmitter>(
    word: u32,
    emitter: &mut E,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let limits = ResourceLimits::STANDARD;
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::empty(),
        NoDecodeState,
        &limits,
    )
    .unwrap();
    let insn = decode::Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = lookup(
        ARM64_SEMANTICS,
        decode::sem_index(insn.instruction()).unwrap(),
    )
    .unwrap();
    let mut ctx = LiftCtx {
        emitter,
        arch: &ARM64_MANIFEST,
        mode: A64,
        profile: arm64::profile_of(A64).unwrap(),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut NoState,
    };
    arm64::lift(&mut ctx, &insn, entry)
}

// Only the native control uses the Fragment/Function route.
pub fn native_program(word: u32) -> symex::SymbolicProgram {
    let mut rtl = RtlEmitter::new();
    let control = lift(word, &mut rtl).unwrap();
    assert_eq!(control.kind(), ControlTransferKind::Fallthrough);
    let mut block = BasicBlock::new(BlockId(0), 0x1000);
    block.fragments.push(rtl.finish(control));
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    function.insert_block(block);
    function.mark_complete().unwrap();
    symex::build_symbolic_program_with_budget(&function, &ARM64_MANIFEST, 4096).unwrap()
}

pub fn direct(word: u32, cx: &mut Context) -> BTreeMap<ParentReg, Expr> {
    let mut mem = memory();
    let mut state = State::new(mem.initial());
    for i in [1, 2] {
        state.registers.insert(
            parent(gpr(i, 64)),
            cx.symbol(SymbolKey::U64(i.into()), Width::W64).unwrap(),
        );
    }
    let mut keep_going = |_: &Work| false;
    let mut b = budget(&mut keep_going);
    let mut emitter = Emitter::new(
        cx,
        &mut b,
        &ARM64_MANIFEST.register_file,
        &mut mem,
        &allow,
        &state,
    )
    .unwrap();
    let control = lift(word, &mut emitter);
    let out = emitter.finish(control).unwrap();
    assert_eq!(out.control.kind(), ControlTransferKind::Fallthrough);
    assert!(out.failures.is_empty());
    assert_eq!(out.normal, cx.one(Width::W1).unwrap());
    assert!(out
        .events
        .iter()
        .all(|e| matches!(e.effect, Effect::Write { .. })));
    out.normal_state().registers
}
