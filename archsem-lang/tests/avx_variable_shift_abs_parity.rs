//! Exact structural parity for the AVX PABS and variable-shift streams.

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

fn pabs_expected(elem_bits: i64, log2_lanes: i64) -> String {
    // EVEX `{1toN}`: one element replicated across every lane.
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 7,
            op: 1,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 0,
            scalar: 7,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 0,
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
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body: Box::leak(Box::new([
                MicroOpRef::VExtract {
                    dst: 2,
                    vec: 0,
                    lane: ImmExprRef::Lane,
                    elem_bits: ImmExprRef::Lit(elem_bits),
                },
                MicroOpRef::UnOp {
                    dst: 4,
                    op: archsem_core::UnOp::Neg,
                    a: 2,
                    w: ImmExprRef::Lit(elem_bits),
                },
                MicroOpRef::Cmp {
                    dst: 5,
                    op: CmpOp::SGt,
                    a: 2,
                    b: 4,
                },
                MicroOpRef::Select {
                    dst: 6,
                    cond: 5,
                    a: 2,
                    b: 4,
                },
                MicroOpRef::VInsert {
                    dst: 1,
                    vec: 1,
                    elem: 6,
                    lane: ImmExprRef::Lane,
                },
            ])),
        },
        // EVEX `{k1}{z}` at the element width; a VEX form has no write mask.
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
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
            dst: 13,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 13,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let body = if fallback == 7 {
        vec![
            MicroOpRef::VExtract {
                dst: 4,
                vec: 0,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::VExtract {
                dst: 5,
                vec: 1,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Cmp {
                dst: 6,
                op: CmpOp::ULt,
                a: 5,
                b: 3,
            },
            MicroOpRef::Select {
                dst: 8,
                cond: 6,
                a: 5,
                b: 7,
            },
            MicroOpRef::BinOp {
                dst: 9,
                op,
                a: 4,
                b: 8,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::BinOp {
                dst: 11,
                op: BinOp::AShr,
                a: 4,
                b: 10,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Select {
                dst: 12,
                cond: 6,
                a: 9,
                b: 7,
            },
            MicroOpRef::VInsert {
                dst: 2,
                vec: 2,
                elem: 12,
                lane: ImmExprRef::Lane,
            },
        ]
    } else {
        vec![
            MicroOpRef::VExtract {
                dst: 4,
                vec: 0,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::VExtract {
                dst: 5,
                vec: 1,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Cmp {
                dst: 6,
                op: CmpOp::ULt,
                a: 5,
                b: 3,
            },
            MicroOpRef::Select {
                dst: 8,
                cond: 6,
                a: 5,
                b: 7,
            },
            MicroOpRef::BinOp {
                dst: 9,
                op: BinOp::AShr,
                a: 4,
                b: 8,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::BinOp {
                dst: 11,
                op: BinOp::AShr,
                a: 4,
                b: 10,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Select {
                dst: 12,
                cond: 6,
                a: 9,
                b: 11,
            },
            MicroOpRef::VInsert {
                dst: 2,
                vec: 2,
                elem: 12,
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
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(elem_bits),
            w: ImmExprRef::Lit(elem_bits),
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Lit(elem_bits - 1),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body: Box::leak(body.into_boxed_slice()),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(14, &ops)))
}

#[test]
fn generated_module_is_reproducible() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/avx_variable_shift_abs.asem")).unwrap();
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx_variable_shift_abs_programs.rs"),
    )
    .unwrap();
    let generated = archsem_lang::compile_to_rust("avx_variable_shift_abs.asem", &source).unwrap();
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn all_routes_preserve_the_handwritten_streams() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/avx_variable_shift_abs.asem")).unwrap();
    let unit = archsem_lang::compile("avx_variable_shift_abs.asem", &source).unwrap();
    for (route, expected) in [
        ("VPABSB", pabs_expected(8, 3)),
        ("VPABSW", pabs_expected(16, 4)),
        ("VPABSD", pabs_expected(32, 5)),
        ("VPABSQ", pabs_expected(64, 6)),
        ("VPSLLVD", variable_shift_expected(BinOp::Shl, 32, 5, 7)),
        ("VPSLLVQ", variable_shift_expected(BinOp::Shl, 64, 6, 7)),
        ("VPSRLVD", variable_shift_expected(BinOp::LShr, 32, 5, 7)),
        ("VPSRLVQ", variable_shift_expected(BinOp::LShr, 64, 6, 7)),
        ("VPSRAVD", variable_shift_expected(BinOp::AShr, 32, 5, 11)),
        ("VPSRAVQ", variable_shift_expected(BinOp::AShr, 64, 6, 11)),
        ("VPSLLVW", variable_shift_expected(BinOp::Shl, 16, 4, 7)),
        ("VPSRLVW", variable_shift_expected(BinOp::LShr, 16, 4, 7)),
        ("VPSRAVW", variable_shift_expected(BinOp::AShr, 16, 4, 11)),
    ] {
        let program = unit.programs.iter().find(|p| p.route == route).unwrap();
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route}"
        );
    }
    assert_eq!(unit.programs.len(), 13);
}
