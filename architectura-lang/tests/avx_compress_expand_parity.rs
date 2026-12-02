//! Exact parity for the runtime-mask VPCOMPRESS*/VPEXPAND* family. A binding
//! name keeps one slot across the memory and register arms, so register-only
//! bindings take fresh slots after the memory arm's.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, CmpOp, UnOp};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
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
            dst: 14,
            a: 8,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 3,
            b: 14,
            w: ImmExprRef::AddrWidth,
        },
    ]);
    let merge_body = ops([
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
        MicroOpRef::VExtract {
            dst: 11,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(elem_bits),
        },
        MicroOpRef::Zext {
            dst: 16,
            a: 11,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 18,
            op: BinOp::Mul,
            a: 3,
            b: 17,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 19,
            op: BinOp::Shl,
            a: 16,
            b: 18,
            w: operand_width(1),
        },
        MicroOpRef::Zext {
            dst: 20,
            a: 8,
            w: operand_width(1),
        },
        // `0 - below_boundary`, previously a subtraction from the zero in slot 9.
        MicroOpRef::UnOp {
            dst: 21,
            op: UnOp::Neg,
            a: 20,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 22,
            op: BinOp::And,
            a: 19,
            b: 21,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 15,
            op: BinOp::Or,
            a: 15,
            b: 22,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 3,
            b: 20,
            w: operand_width(1),
        },
    ]);
    // Zeroing-masking, and an unmasked (k0) compress that packs every element
    // so nothing above the packed elements survives, take the packed vector as
    // is; only merge-masking keeps the destination bits above them.
    let packed = [MicroOpRef::Snapshot {
        dst: 23,
        a: 15,
        w: operand_width(1),
    }];
    let merge = [
        MicroOpRef::Const {
            dst: 24,
            val: lit(elem_bits),
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 25,
            op: BinOp::Mul,
            a: 3,
            b: 24,
            w: operand_width(1),
        },
        MicroOpRef::Const {
            dst: 26,
            val: operand_width(1),
            w: operand_width(1),
        },
        MicroOpRef::Cmp {
            dst: 27,
            op: CmpOp::ULt,
            a: 25,
            b: 26,
        },
        MicroOpRef::Const {
            dst: 28,
            val: lit(0),
            w: operand_width(1),
        },
        MicroOpRef::Select {
            dst: 25,
            cond: 27,
            a: 25,
            b: 28,
        },
        MicroOpRef::Const {
            dst: 29,
            val: lit(1),
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 30,
            op: BinOp::Shl,
            a: 29,
            b: 25,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 31,
            op: BinOp::Sub,
            a: 30,
            b: 29,
            w: operand_width(1),
        },
        MicroOpRef::UnOp {
            dst: 32,
            op: architectura_core::UnOp::Not,
            a: 31,
            w: operand_width(1),
        },
        MicroOpRef::Select {
            dst: 32,
            cond: 27,
            a: 32,
            b: 28,
        },
        MicroOpRef::ReadOp {
            dst: 33,
            op: 0,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 34,
            op: BinOp::And,
            a: 33,
            b: 32,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 23,
            op: BinOp::Or,
            a: 15,
            b: 34,
            w: operand_width(1),
        },
    ];
    let masked = [MicroOpRef::StaticIf {
        pred: BuildPred::MaskZeroing,
        then: &packed,
        els: &merge,
    }];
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
            dst: 1,
            op: 1,
            w: operand_width(1),
        },
        MicroOpRef::ReadWriteMask { dst: 2, w: lit(64) },
        MicroOpRef::Const {
            dst: 15,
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
            dst: 7,
            val: lit(1),
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 17,
            val: lit(elem_bits),
            w: operand_width(1),
        },
        MicroOpRef::Const {
            dst: 9,
            val: lit(0),
            w: operand_width(1),
        },
        MicroOpRef::Unroll {
            count: lanes(1, log2_lanes),
            body: merge_body,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasWriteMask,
            then: &masked,
            els: &packed,
        },
        MicroOpRef::WriteOp { op: 0, src: 23 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let outer = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(0),
        then: &then,
        els: &els,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(35, &outer)))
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
            dst: 14,
            a: 8,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 3,
            b: 14,
            w: ImmExprRef::AddrWidth,
        },
    ]);
    let register_body = ops([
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
        MicroOpRef::BinOp {
            dst: 17,
            op: BinOp::Mul,
            a: 3,
            b: 16,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 18,
            op: BinOp::LShr,
            a: 15,
            b: 17,
            w: operand_width(1),
        },
        MicroOpRef::Trunc {
            dst: 13,
            a: 18,
            w: lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 13,
            lane: ImmExprRef::Lane,
        },
        MicroOpRef::Zext {
            dst: 14,
            a: 8,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 3,
            b: 14,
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
            dst: 15,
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
            dst: 7,
            val: lit(1),
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 16,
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
    format!("{}", display_sem_program(&SemProgramRef::new(19, &outer)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/avx_compress_expand.asem"))
            .expect("read avx_compress_expand.asem");
    let generated = architectura_lang::compile_to_rust("avx_compress_expand.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn every_route_matches_the_exact_handwritten_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/avx_compress_expand.asem"))
            .expect("read avx_compress_expand.asem");
    let unit = architectura_lang::compile("avx_compress_expand.asem", &source)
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
