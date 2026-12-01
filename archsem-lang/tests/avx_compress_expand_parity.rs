//! Exact parity for the runtime-mask VPCOMPRESS*/VPEXPAND* family.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, CmpOp, UnOp};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn leak(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn lit(value: i64) -> ImmExprRef<'static> {
    ImmExprRef::Lit(value)
}

fn operand_width(op: u8) -> ImmExprRef<'static> {
    ImmExprRef::OperandWidth(op)
}

fn lanes(op: u8, log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(leak(operand_width(op)), leak(lit(log2_lanes)))
}

fn ops<const N: usize>(value: [MicroOpRef<'static>; N]) -> &'static [MicroOpRef<'static>] {
    Box::leak(Box::new(value))
}

fn expected_compress(elem_bits: i64, log2_lanes: i64, element_bytes: i64) -> String {
    let memory_body = ops([
        MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::LShr,
            a: 2,
            b: 5,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::And,
            a: 6,
            b: 7,
            w: lit(64),
        },
        MicroOpRef::Cmp {
            dst: 10,
            op: CmpOp::Ne,
            a: 8,
            b: 9,
        },
        MicroOpRef::VExtract {
            dst: 11,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::Mul,
            a: 3,
            b: 4,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 13,
            op: BinOp::Add,
            a: 0,
            b: 12,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::StoreCond {
            addr: 13,
            src: 11,
            cond: 10,
        },
        MicroOpRef::Zext {
            dst: 15,
            a: 8,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 3,
            b: 15,
            w: ImmExprRef::AddrWidth,
        },
    ]);
    let merge_body = ops([
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::LShr,
            a: 1,
            b: 4,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::And,
            a: 5,
            b: 6,
            w: lit(64),
        },
        MicroOpRef::VExtract {
            dst: 8,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::Zext {
            dst: 9,
            a: 8,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::Mul,
            a: 3,
            b: 10,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::Shl,
            a: 9,
            b: 11,
            w: operand_width(1),
        },
        MicroOpRef::Zext {
            dst: 13,
            a: 7,
            w: operand_width(1),
        },
        // `0 - below_boundary`, previously a subtraction from the zero in slot 14.
        MicroOpRef::UnOp {
            dst: 15,
            op: UnOp::Neg,
            a: 13,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 16,
            op: BinOp::And,
            a: 12,
            b: 15,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::Or,
            a: 2,
            b: 16,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 3,
            b: 13,
            w: operand_width(1),
        },
    ]);
    let zeroing = [MicroOpRef::BinOp {
        dst: 29,
        op: BinOp::Or,
        a: 2,
        b: 2,
        w: operand_width(1),
    }];
    let merge = [
        MicroOpRef::Const {
            dst: 19,
            val: lit(elem_bits),
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 20,
            op: BinOp::Mul,
            a: 3,
            b: 19,
            w: operand_width(1),
        },
        MicroOpRef::Const {
            dst: 30,
            val: operand_width(1),
            w: operand_width(1),
        },
        MicroOpRef::Cmp {
            dst: 31,
            op: CmpOp::ULt,
            a: 20,
            b: 30,
        },
        MicroOpRef::Const {
            dst: 32,
            val: lit(0),
            w: operand_width(1),
        },
        MicroOpRef::Select {
            dst: 20,
            cond: 31,
            a: 20,
            b: 32,
        },
        MicroOpRef::Const {
            dst: 21,
            val: lit(1),
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 22,
            op: BinOp::Shl,
            a: 21,
            b: 20,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 23,
            op: BinOp::Sub,
            a: 22,
            b: 21,
            w: operand_width(1),
        },
        MicroOpRef::UnOp {
            dst: 24,
            op: archsem_core::UnOp::Not,
            a: 23,
            w: operand_width(1),
        },
        MicroOpRef::Select {
            dst: 24,
            cond: 31,
            a: 24,
            b: 32,
        },
        MicroOpRef::ReadOp {
            dst: 25,
            op: 0,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 26,
            op: BinOp::And,
            a: 25,
            b: 24,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 29,
            op: BinOp::Or,
            a: 2,
            b: 26,
            w: operand_width(1),
        },
    ];
    let then = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: operand_width(1),
        },
        MicroOpRef::ReadWriteMask { dst: 2, w: lit(64) },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::Const {
            dst: 4,
            val: lit(element_bytes),
            w: ImmExprRef::AddrWidth,
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 7,
            val: lit(1),
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 9,
            val: lit(0),
            w: lit(64),
        },
        MicroOpRef::Unroll {
            count: lanes(1, log2_lanes),
            body: memory_body,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let els = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: operand_width(1),
        },
        MicroOpRef::ReadWriteMask { dst: 1, w: lit(64) },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: operand_width(1),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: operand_width(1),
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 6,
            val: lit(1),
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 10,
            val: lit(elem_bits),
            w: operand_width(1),
        },
        MicroOpRef::Const {
            dst: 14,
            val: lit(0),
            w: operand_width(1),
        },
        MicroOpRef::Unroll {
            count: lanes(1, log2_lanes),
            body: merge_body,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: &zeroing,
            els: &merge,
        },
        MicroOpRef::WriteOp { op: 0, src: 29 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let outer = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(0),
        then: &then,
        els: &els,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(33, &outer)))
}

fn expected_expand(elem_bits: i64, log2_lanes: i64, element_bytes: i64) -> String {
    let memory_body = ops([
        MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::LShr,
            a: 1,
            b: 5,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::And,
            a: 6,
            b: 7,
            w: lit(64),
        },
        MicroOpRef::Cmp {
            dst: 10,
            op: CmpOp::Ne,
            a: 8,
            b: 9,
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::Mul,
            a: 3,
            b: 4,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::Add,
            a: 0,
            b: 11,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::LoadCond {
            dst: 13,
            addr: 12,
            cond: 10,
            w: lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 13,
            lane: ImmExprRef::Lane,
        },
        MicroOpRef::Zext {
            dst: 15,
            a: 8,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 3,
            b: 15,
            w: ImmExprRef::AddrWidth,
        },
    ]);
    let register_body = ops([
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::LShr,
            a: 1,
            b: 4,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::And,
            a: 5,
            b: 6,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Mul,
            a: 3,
            b: 8,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::LShr,
            a: 0,
            b: 9,
            w: operand_width(1),
        },
        MicroOpRef::Trunc {
            dst: 11,
            a: 10,
            w: lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 11,
            lane: ImmExprRef::Lane,
        },
        MicroOpRef::Zext {
            dst: 13,
            a: 7,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 3,
            b: 13,
            w: operand_width(1),
        },
    ]);
    let memory = [
        MicroOpRef::EffAddr { dst: 0, op: 1 },
        MicroOpRef::ReadWriteMask { dst: 1, w: lit(64) },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: operand_width(0),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::Const {
            dst: 4,
            val: lit(element_bytes),
            w: ImmExprRef::AddrWidth,
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 7,
            val: lit(1),
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 9,
            val: lit(0),
            w: lit(64),
        },
        MicroOpRef::Unroll {
            count: lanes(0, log2_lanes),
            body: memory_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(elem_bits),
            lanes: lanes(0, log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let register = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: operand_width(1),
        },
        MicroOpRef::ReadWriteMask { dst: 1, w: lit(64) },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: operand_width(0),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: operand_width(1),
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 6,
            val: lit(1),
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 8,
            val: lit(elem_bits),
            w: operand_width(1),
        },
        MicroOpRef::Unroll {
            count: lanes(0, log2_lanes),
            body: register_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(elem_bits),
            lanes: lanes(0, log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let outer = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(1),
        then: &memory,
        els: &register,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(16, &outer)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_compress_expand.asem"))
        .expect("read avx_compress_expand.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx_compress_expand_programs.rs"),
    )
    .expect("read avx_compress_expand_programs.rs");
    let generated = archsem_lang::compile_to_rust("avx_compress_expand.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn every_route_matches_the_exact_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_compress_expand.asem"))
        .expect("read avx_compress_expand.asem");
    let unit = archsem_lang::compile("avx_compress_expand.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    for (route, expected) in [
        ("VPCOMPRESSB", expected_compress(8, 3, 1)),
        ("VPCOMPRESSW", expected_compress(16, 4, 2)),
        ("VPCOMPRESSD", expected_compress(32, 5, 4)),
        ("VPCOMPRESSQ", expected_compress(64, 6, 8)),
        ("VPEXPANDB", expected_expand(8, 3, 1)),
        ("VPEXPANDW", expected_expand(16, 4, 2)),
        ("VPEXPANDD", expected_expand(32, 5, 4)),
        ("VPEXPANDQ", expected_expand(64, 6, 8)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} diverges"
        );
    }
    assert_eq!(unit.programs.len(), 8);
}
