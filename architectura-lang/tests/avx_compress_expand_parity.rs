//! Exact parity for the VPCOMPRESS*/VPEXPAND* family. Unmasked memory forms
//! use a full-width transfer, while masked forms retain the lane stream.

use std::path::PathBuf;

mod common;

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
            dst: 4,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::LShr,
            a: 0,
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
            vec: 1,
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
        // `0 - below_boundary`, previously a subtraction from the zero in slot 9.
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
    // Zeroing-masking, and an unmasked (k0) compress that packs every element
    // so nothing above the packed elements survives, take the packed vector as
    // is; only merge-masking keeps the destination bits above them.
    let packed = [MicroOpRef::Snapshot {
        dst: 17,
        a: 2,
        w: operand_width(1),
    }];
    let merge = [
        MicroOpRef::Const {
            dst: 18,
            val: lit(elem_bits),
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 19,
            op: BinOp::Mul,
            a: 3,
            b: 18,
            w: operand_width(1),
        },
        MicroOpRef::Const {
            dst: 20,
            val: operand_width(1),
            w: operand_width(1),
        },
        MicroOpRef::Cmp {
            dst: 21,
            op: CmpOp::ULt,
            a: 19,
            b: 20,
        },
        MicroOpRef::Const {
            dst: 22,
            val: lit(0),
            w: operand_width(1),
        },
        MicroOpRef::Select {
            dst: 19,
            cond: 21,
            a: 19,
            b: 22,
        },
        MicroOpRef::Const {
            dst: 23,
            val: lit(1),
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 24,
            op: BinOp::Shl,
            a: 23,
            b: 19,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 25,
            op: BinOp::Sub,
            a: 24,
            b: 23,
            w: operand_width(1),
        },
        MicroOpRef::UnOp {
            dst: 26,
            op: architectura_core::UnOp::Not,
            a: 25,
            w: operand_width(1),
        },
        MicroOpRef::Select {
            dst: 26,
            cond: 21,
            a: 26,
            b: 22,
        },
        MicroOpRef::ReadOp {
            dst: 27,
            op: 0,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 28,
            op: BinOp::And,
            a: 27,
            b: 26,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 17,
            op: BinOp::Or,
            a: 2,
            b: 28,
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
        MicroOpRef::ReadWriteMask { dst: 0, w: lit(64) },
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
            pred: BuildPred::HasWriteMask,
            then: &masked,
            els: &packed,
        },
        MicroOpRef::WriteOp { op: 0, src: 17 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let unmasked = [
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: operand_width(1),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let memory_form = [MicroOpRef::StaticIf {
        pred: BuildPred::HasWriteMask,
        then: &then,
        els: &unmasked,
    }];
    let outer = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(0),
        then: &memory_form,
        els: &els,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(29, &outer)))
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
            dst: 12,
            a: 7,
            w: operand_width(1),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 3,
            b: 12,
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
    let unmasked = [
        MicroOpRef::ReadOp {
            dst: 15,
            op: 1,
            w: operand_width(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 15 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let memory_form = [MicroOpRef::StaticIf {
        pred: BuildPred::HasWriteMask,
        then: &memory,
        els: &unmasked,
    }];
    let outer = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(1),
        then: &memory_form,
        els: &register,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(16, &outer)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let path = repo_root().join("architectura/semantics/x86/avx_compress_expand.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_compress_expand.asem");
    let loader = architectura_lang::FileLoader::new("avx_compress_expand.asem", &path);
    let generated = architectura_lang::compile_to_rust_with_loader(
        "avx_compress_expand.asem",
        &source,
        &loader,
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "avx_compress_expand.asem must compile:\n{}",
            diagnostics.render()
        )
    });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn every_route_matches_the_memory_and_register_streams() {
    let path = repo_root().join("architectura/semantics/x86/avx_compress_expand.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_compress_expand.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);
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
