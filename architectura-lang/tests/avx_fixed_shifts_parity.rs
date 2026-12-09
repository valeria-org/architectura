//! Exact structural parity for the AVX fixed packed shift streams, with slots
//! numbered in definition order (the compiler's lowest-free-slot allocation).

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, CmpOp};

mod common;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn lanes(log2: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let shift = Box::leak(Box::new(ImmExprRef::Lit(log2)));
    ImmExprRef::Shr(width, shift)
}

fn fixed_expected(op: BinOp, elem_bits: i64, log2_lanes: i64, fallback: u16) -> String {
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 0,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 1,
        op: 1,
        w: ImmExprRef::OperandWidth(0),
    }];
    let count_then = [
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::ImmOfOperand(2),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::ImmOfOperand(2),
            w: ImmExprRef::Lit(64),
        },
    ];
    let count_else = [
        MicroOpRef::VExtract {
            dst: 4,
            vec: 2,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 2,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(64),
        },
    ];
    let body = [
        MicroOpRef::VExtract {
            dst: 13,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 14,
            op,
            a: 13,
            b: 11,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 15,
            op: BinOp::AShr,
            a: 13,
            b: 12,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 16,
            cond: 7,
            a: 14,
            b: fallback,
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 16,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: Box::leak(then_body.to_vec().into_boxed_slice()),
            els: Box::leak(else_body.to_vec().into_boxed_slice()),
        },
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsImmediate(2),
            then: Box::leak(count_then.to_vec().into_boxed_slice()),
            els: Box::leak(count_else.to_vec().into_boxed_slice()),
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Cmp {
            dst: 7,
            op: CmpOp::ULt,
            a: 5,
            b: 6,
        },
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 9,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 10,
            op: CmpOp::ULt,
            a: 4,
            b: 9,
        },
        MicroOpRef::Select {
            dst: 11,
            cond: 10,
            a: 4,
            b: 8,
        },
        MicroOpRef::Const {
            dst: 12,
            val: ImmExprRef::Lit(elem_bits - 1),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body: Box::leak(body.to_vec().into_boxed_slice()),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(17, &ops)))
}

fn byte_expected(op: BinOp) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 7,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(128),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op,
            a: 7,
            b: 5,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Select {
            dst: 9,
            cond: 3,
            a: 8,
            b: 4,
        },
        MicroOpRef::VInsert {
            dst: 6,
            vec: 6,
            elem: 9,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Mul(
                Box::leak(Box::new(ImmExprRef::ImmOfOperand(2))),
                Box::leak(Box::new(ImmExprRef::Lit(8))),
            ),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(128),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Cmp {
            dst: 3,
            op: CmpOp::ULt,
            a: 1,
            b: 2,
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Select {
            dst: 5,
            cond: 3,
            a: 1,
            b: 4,
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes(7),
            body: Box::leak(body.to_vec().into_boxed_slice()),
        },
        MicroOpRef::WriteOp { op: 0, src: 6 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(10, &ops)))
}

#[test]
fn generated_module_is_reproducible() {
    let path = repo_root().join("architectura/semantics/x86/avx_fixed_shifts.asem");
    let source = std::fs::read_to_string(&path).unwrap();
    let name = "avx_fixed_shifts.asem";
    let loader = architectura_lang::FileLoader::new(name, &path);
    let generated = architectura_lang::compile_to_rust_with_loader(name, &source, &loader).unwrap();
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn all_routes_preserve_the_handwritten_streams() {
    let path = repo_root().join("architectura/semantics/x86/avx_fixed_shifts.asem");
    let source = std::fs::read_to_string(&path).unwrap();
    let unit = common::compile_with_avx_enabled(&path, &source);
    for (route, expected) in [
        ("VPSLLW", fixed_expected(BinOp::Shl, 16, 4, 8)),
        ("VPSLLD", fixed_expected(BinOp::Shl, 32, 5, 8)),
        ("VPSLLQ", fixed_expected(BinOp::Shl, 64, 6, 8)),
        ("VPSRLW", fixed_expected(BinOp::LShr, 16, 4, 8)),
        ("VPSRLD", fixed_expected(BinOp::LShr, 32, 5, 8)),
        ("VPSRLQ", fixed_expected(BinOp::LShr, 64, 6, 8)),
        ("VPSRAW", fixed_expected(BinOp::AShr, 16, 4, 15)),
        ("VPSRAD", fixed_expected(BinOp::AShr, 32, 5, 15)),
        ("VPSRAQ", fixed_expected(BinOp::AShr, 64, 6, 15)),
        ("VPSLLDQ", byte_expected(BinOp::Shl)),
        ("VPSRLDQ", byte_expected(BinOp::LShr)),
        ("VPSLLW.evex", fixed_expected(BinOp::Shl, 16, 4, 8)),
        ("VPSLLD.evex", fixed_expected(BinOp::Shl, 32, 5, 8)),
        ("VPSLLQ.evex", fixed_expected(BinOp::Shl, 64, 6, 8)),
        ("VPSRLW.evex", fixed_expected(BinOp::LShr, 16, 4, 8)),
        ("VPSRLD.evex", fixed_expected(BinOp::LShr, 32, 5, 8)),
        ("VPSRLQ.evex", fixed_expected(BinOp::LShr, 64, 6, 8)),
        ("VPSRAW.evex", fixed_expected(BinOp::AShr, 16, 4, 15)),
        ("VPSRAD.evex", fixed_expected(BinOp::AShr, 32, 5, 15)),
        ("VPSLLDQ.evex", byte_expected(BinOp::Shl)),
        ("VPSRLDQ.evex", byte_expected(BinOp::LShr)),
    ] {
        let program = unit.programs.iter().find(|p| p.route == route).unwrap();
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route}"
        );
    }
    assert_eq!(unit.programs.len(), 21);
}
