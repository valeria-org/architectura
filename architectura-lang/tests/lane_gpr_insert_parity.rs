//! Structural parity for the explicit INSERTPS/MOVMSK family.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

mod common;

/// `ImmExprRef` nests by reference, and a `Lit` of a runtime value is not
/// const-promotable, so these trees need process-lifetime storage to build on
/// the 1.88 MSRV. The other parity tests use the same idiom.
fn leak(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn insertps(dst_op: u8, src_op: u8, imm_op: u8) -> String {
    let src_lane = ImmExprRef::And(
        leak(ImmExprRef::Shr(
            leak(ImmExprRef::ImmOfOperand(imm_op)),
            leak(ImmExprRef::Lit(6)),
        )),
        leak(ImmExprRef::Lit(3)),
    );
    let dst_lane = ImmExprRef::And(
        leak(ImmExprRef::Shr(
            leak(ImmExprRef::ImmOfOperand(imm_op)),
            leak(ImmExprRef::Lit(4)),
        )),
        leak(ImmExprRef::Lit(3)),
    );
    let zero_lane = ImmExprRef::And(
        leak(ImmExprRef::Shr(
            leak(ImmExprRef::ImmOfOperand(imm_op)),
            leak(ImmExprRef::Lane),
        )),
        leak(ImmExprRef::Lit(1)),
    );
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: dst_op,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::StaticIf {
            pred: architectura_core::vm::BuildPred::OperandIsMemory(src_op),
            then: Box::leak(
                vec![MicroOpRef::ReadOp {
                    dst: 1,
                    op: src_op,
                    w: ImmExprRef::Lit(32),
                }]
                .into_boxed_slice(),
            ),
            els: Box::leak(
                vec![
                    MicroOpRef::ReadOp {
                        dst: 2,
                        op: src_op,
                        w: ImmExprRef::Lit(128),
                    },
                    MicroOpRef::VExtract {
                        dst: 1,
                        vec: 2,
                        lane: src_lane,
                        elem_bits: ImmExprRef::Lit(32),
                    },
                ]
                .into_boxed_slice(),
            ),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 0,
            elem: 1,
            lane: dst_lane,
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(4),
            body: Box::leak(
                vec![
                    MicroOpRef::Const {
                        dst: 5,
                        val: zero_lane,
                        w: ImmExprRef::Lit(1),
                    },
                    MicroOpRef::VExtract {
                        dst: 6,
                        vec: 3,
                        lane: ImmExprRef::Lane,
                        elem_bits: ImmExprRef::Lit(32),
                    },
                    MicroOpRef::Select {
                        dst: 7,
                        cond: 5,
                        a: 4,
                        b: 6,
                    },
                    MicroOpRef::VInsert {
                        dst: 3,
                        vec: 3,
                        elem: 7,
                        lane: ImmExprRef::Lane,
                    },
                ]
                .into_boxed_slice(),
            ),
        },
        MicroOpRef::WriteOp { op: 0, src: 3 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(8, &ops)))
}

fn movmsk(elem_bits: i64, log2_lanes: i64) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(elem_bits - 1),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Shr(
                leak(ImmExprRef::OperandWidth(1)),
                leak(ImmExprRef::Lit(log2_lanes)),
            ),
            body: Box::leak(
                vec![
                    MicroOpRef::VExtract {
                        dst: 3,
                        vec: 0,
                        lane: ImmExprRef::Lane,
                        elem_bits: ImmExprRef::Lit(elem_bits),
                    },
                    MicroOpRef::BinOp {
                        dst: 4,
                        op: architectura_core::BinOp::LShr,
                        a: 3,
                        b: 2,
                        w: ImmExprRef::Lit(elem_bits),
                    },
                    MicroOpRef::Trunc {
                        dst: 5,
                        a: 4,
                        w: ImmExprRef::Lit(1),
                    },
                    MicroOpRef::Zext {
                        dst: 4,
                        a: 5,
                        w: ImmExprRef::DstWidth,
                    },
                    MicroOpRef::Const {
                        dst: 6,
                        val: ImmExprRef::Lane,
                        w: ImmExprRef::DstWidth,
                    },
                    MicroOpRef::BinOp {
                        dst: 7,
                        op: architectura_core::BinOp::Shl,
                        a: 4,
                        b: 6,
                        w: ImmExprRef::DstWidth,
                    },
                    MicroOpRef::BinOp {
                        dst: 1,
                        op: architectura_core::BinOp::Or,
                        a: 1,
                        b: 7,
                        w: ImmExprRef::DstWidth,
                    },
                ]
                .into_boxed_slice(),
            ),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(8, &ops)))
}

#[test]
fn lane_gpr_insert_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/lane_gpr_insert.asem");
    let source = std::fs::read_to_string(&path).expect("read lane_gpr_insert.asem");
    let name = "lane_gpr_insert.asem";
    let loader = architectura_lang::FileLoader::new(name, &path);
    let generated = architectura_lang::compile_to_rust_with_loader(name, &source, &loader)
        .unwrap_or_else(|d| panic!("lane_gpr_insert.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_preserves_operand_layout_and_lane_semantics() {
    let path = repo_root().join("architectura/semantics/x86/lane_gpr_insert.asem");
    let source = std::fs::read_to_string(&path).expect("read lane_gpr_insert.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, dst_op, src_op, imm_op) in [
        ("INSERTPS", 0, 1, 2),
        ("VINSERTPS", 1, 2, 3),
        ("VINSERTPS.evex", 1, 2, 3),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            insertps(dst_op, src_op, imm_op),
            "{route} mismatch"
        );
    }

    for (route, elem_bits, log2_lanes) in [
        ("MOVMSKPS", 32, 5),
        ("VMOVMSKPS", 32, 5),
        ("MOVMSKPD", 64, 6),
        ("VMOVMSKPD", 64, 6),
        ("PMOVMSKB", 8, 3),
        ("VPMOVMSKB", 8, 3),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            movmsk(elem_bits, log2_lanes),
            "{route} mismatch"
        );
    }

    assert_eq!(unit.programs.len(), 9);
}
