//! Exact structural parity for the AVX fixed packed shift streams.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, CmpOp};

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

fn lanes(log2: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let shift = Box::leak(Box::new(ImmExprRef::Lit(log2)));
    ImmExprRef::Shr(width, shift)
}

fn fixed_expected(op: BinOp, elem_bits: i64, log2_lanes: i64, fallback: u16) -> String {
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 10,
            op: 1,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 0,
            scalar: 10,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 0,
        op: 1,
        w: ImmExprRef::OperandWidth(0),
    }];
    let count_then = [
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::ImmOfOperand(2),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 14,
            val: ImmExprRef::ImmOfOperand(2),
            w: ImmExprRef::Lit(64),
        },
    ];
    let count_else = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 14,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(64),
        },
    ];
    let body = [
        MicroOpRef::VExtract {
            dst: 7,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op,
            a: 7,
            b: 11,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 13,
            op: BinOp::AShr,
            a: 7,
            b: 12,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 9,
            cond: 5,
            a: 8,
            b: fallback,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 9,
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
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsImmediate(2),
            then: Box::leak(count_then.to_vec().into_boxed_slice()),
            els: Box::leak(count_else.to_vec().into_boxed_slice()),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Cmp {
            dst: 5,
            op: CmpOp::ULt,
            a: 14,
            b: 4,
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 15,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 16,
            op: CmpOp::ULt,
            a: 3,
            b: 15,
        },
        MicroOpRef::Select {
            dst: 11,
            cond: 16,
            a: 3,
            b: 6,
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
            src: 2,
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
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(128),
        },
        MicroOpRef::BinOp {
            dst: 4,
            op,
            a: 3,
            b: 8,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Select {
            dst: 9,
            cond: 6,
            a: 4,
            b: 7,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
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
            dst: 5,
            val: ImmExprRef::Lit(128),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Cmp {
            dst: 6,
            op: CmpOp::ULt,
            a: 1,
            b: 5,
        },
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Select {
            dst: 8,
            cond: 6,
            a: 1,
            b: 7,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes(7),
            body: Box::leak(body.to_vec().into_boxed_slice()),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(10, &ops)))
}

#[test]
fn generated_module_is_reproducible() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_fixed_shifts.asem")).unwrap();
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx_fixed_shifts_programs.rs"),
    )
    .unwrap();
    let generated = archsem_lang::compile_to_rust("avx_fixed_shifts.asem", &source).unwrap();
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn all_routes_preserve_the_handwritten_streams() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_fixed_shifts.asem")).unwrap();
    let unit = archsem_lang::compile("avx_fixed_shifts.asem", &source).unwrap();
    for (route, expected) in [
        ("VPSLLW", fixed_expected(BinOp::Shl, 16, 4, 6)),
        ("VPSLLD", fixed_expected(BinOp::Shl, 32, 5, 6)),
        ("VPSLLQ", fixed_expected(BinOp::Shl, 64, 6, 6)),
        ("VPSRLW", fixed_expected(BinOp::LShr, 16, 4, 6)),
        ("VPSRLD", fixed_expected(BinOp::LShr, 32, 5, 6)),
        ("VPSRLQ", fixed_expected(BinOp::LShr, 64, 6, 6)),
        ("VPSRAW", fixed_expected(BinOp::AShr, 16, 4, 13)),
        ("VPSRAD", fixed_expected(BinOp::AShr, 32, 5, 13)),
        ("VPSRAQ", fixed_expected(BinOp::AShr, 64, 6, 13)),
        ("VPSLLDQ", byte_expected(BinOp::Shl)),
        ("VPSRLDQ", byte_expected(BinOp::LShr)),
    ] {
        let program = unit.programs.iter().find(|p| p.route == route).unwrap();
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route}"
        );
    }
    assert_eq!(unit.programs.len(), 11);
}
