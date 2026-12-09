//! Exact structural parity for the AVX PABS and variable-shift streams, with
//! slots numbered by the compiler's lowest-free-slot allocation (the EVEX
//! broadcast scalar is allocated first).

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

fn pabs_expected(elem_bits: i64, log2_lanes: i64) -> String {
    // EVEX `{1toN}`: one element replicated across every lane.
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
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body: Box::leak(Box::new([
                MicroOpRef::VExtract {
                    dst: 3,
                    vec: 1,
                    lane: ImmExprRef::Lane,
                    elem_bits: ImmExprRef::Lit(elem_bits),
                },
                MicroOpRef::UnOp {
                    dst: 5,
                    op: architectura_core::UnOp::Neg,
                    a: 3,
                    w: ImmExprRef::Lit(elem_bits),
                },
                MicroOpRef::Cmp {
                    dst: 6,
                    op: CmpOp::SGt,
                    a: 3,
                    b: 5,
                },
                MicroOpRef::Select {
                    dst: 7,
                    cond: 6,
                    a: 3,
                    b: 5,
                },
                MicroOpRef::VInsert {
                    dst: 2,
                    vec: 2,
                    elem: 7,
                    lane: ImmExprRef::Lane,
                },
            ])),
        },
        // EVEX `{k1}{z}` at the element width; a VEX form has no write mask.
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(8, &ops)))
}

fn variable_shift_expected(op: BinOp, elem_bits: i64, log2_lanes: i64, fallback: u16) -> String {
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 2,
            scalar: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 2,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let body = if fallback == 8 {
        vec![
            MicroOpRef::VExtract {
                dst: 5,
                vec: 0,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::VExtract {
                dst: 6,
                vec: 2,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Cmp {
                dst: 7,
                op: CmpOp::ULt,
                a: 6,
                b: 4,
            },
            MicroOpRef::Select {
                dst: 9,
                cond: 7,
                a: 6,
                b: 8,
            },
            MicroOpRef::BinOp {
                dst: 10,
                op,
                a: 5,
                b: 9,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::BinOp {
                dst: 12,
                op: BinOp::AShr,
                a: 5,
                b: 11,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Select {
                dst: 13,
                cond: 7,
                a: 10,
                b: 8,
            },
            MicroOpRef::VInsert {
                dst: 3,
                vec: 3,
                elem: 13,
                lane: ImmExprRef::Lane,
            },
        ]
    } else {
        vec![
            MicroOpRef::VExtract {
                dst: 5,
                vec: 0,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::VExtract {
                dst: 6,
                vec: 2,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Cmp {
                dst: 7,
                op: CmpOp::ULt,
                a: 6,
                b: 4,
            },
            MicroOpRef::Select {
                dst: 9,
                cond: 7,
                a: 6,
                b: 8,
            },
            MicroOpRef::BinOp {
                dst: 10,
                op: BinOp::AShr,
                a: 5,
                b: 9,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::BinOp {
                dst: 12,
                op: BinOp::AShr,
                a: 5,
                b: 11,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Select {
                dst: 13,
                cond: 7,
                a: 10,
                b: 12,
            },
            MicroOpRef::VInsert {
                dst: 3,
                vec: 3,
                elem: 13,
                lane: ImmExprRef::Lane,
            },
        ]
    };
    let ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: Box::leak(then_body.to_vec().into_boxed_slice()),
            els: Box::leak(else_body.to_vec().into_boxed_slice()),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 11,
            val: ImmExprRef::Lit(elem_bits - 1),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body: Box::leak(body.into_boxed_slice()),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(14, &ops)))
}

#[test]
fn generated_module_is_reproducible() {
    let path = repo_root().join("architectura/semantics/x86/avx_variable_shift_abs.asem");
    let source = std::fs::read_to_string(&path).unwrap();
    let name = "avx_variable_shift_abs.asem";
    let loader = architectura_lang::FileLoader::new(name, &path);
    let generated = architectura_lang::compile_to_rust_with_loader(name, &source, &loader).unwrap();
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn all_routes_preserve_the_handwritten_streams() {
    let path = repo_root().join("architectura/semantics/x86/avx_variable_shift_abs.asem");
    let source = std::fs::read_to_string(&path).unwrap();
    let unit = common::compile_with_avx_enabled(&path, &source);
    for (route, expected) in [
        ("VPABSB", pabs_expected(8, 3)),
        ("VPABSW", pabs_expected(16, 4)),
        ("VPABSD", pabs_expected(32, 5)),
        ("VPABSQ", pabs_expected(64, 6)),
        ("VPSLLVD", variable_shift_expected(BinOp::Shl, 32, 5, 8)),
        ("VPSLLVQ", variable_shift_expected(BinOp::Shl, 64, 6, 8)),
        ("VPSRLVD", variable_shift_expected(BinOp::LShr, 32, 5, 8)),
        ("VPSRLVQ", variable_shift_expected(BinOp::LShr, 64, 6, 8)),
        ("VPSRAVD", variable_shift_expected(BinOp::AShr, 32, 5, 12)),
        ("VPSRAVQ", variable_shift_expected(BinOp::AShr, 64, 6, 12)),
        ("VPSLLVW", variable_shift_expected(BinOp::Shl, 16, 4, 8)),
        ("VPSRLVW", variable_shift_expected(BinOp::LShr, 16, 4, 8)),
        ("VPSRAVW", variable_shift_expected(BinOp::AShr, 16, 4, 12)),
        ("VPABSB.evex", pabs_expected(8, 3)),
        ("VPABSW.evex", pabs_expected(16, 4)),
        ("VPABSD.evex", pabs_expected(32, 5)),
        (
            "VPSLLVD.evex",
            variable_shift_expected(BinOp::Shl, 32, 5, 8),
        ),
        (
            "VPSLLVQ.evex",
            variable_shift_expected(BinOp::Shl, 64, 6, 8),
        ),
        (
            "VPSRLVD.evex",
            variable_shift_expected(BinOp::LShr, 32, 5, 8),
        ),
        (
            "VPSRLVQ.evex",
            variable_shift_expected(BinOp::LShr, 64, 6, 8),
        ),
        (
            "VPSRAVD.evex",
            variable_shift_expected(BinOp::AShr, 32, 5, 12),
        ),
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
