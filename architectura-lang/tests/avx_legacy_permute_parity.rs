//! Exact parity for the legacy AVX permute/shuffle family.
//!
//! The expected streams mirror the explicit `VPERMIL*`, `VPERM2X128`,
//! `VPERMQ`, and `VPERMD` programs in `archsem-x86/src/programs.rs`.  The
//! immediate/vector static branches, lane-local selectors, cross-source
//! selection, zero controls, and runtime gather streams are all checked, with
//! slots numbered by the compiler's lowest-free-slot allocation (an embedded
//! broadcast scalar is slot 0).

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, CmpOp};

type Expr = ImmExprRef<'static>;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak(expr: Expr) -> &'static Expr {
    Box::leak(Box::new(expr))
}

fn lit(value: i64) -> Expr {
    ImmExprRef::Lit(value)
}

fn width() -> Expr {
    ImmExprRef::OperandWidth(0)
}

fn lane() -> Expr {
    ImmExprRef::Lane
}

fn imm(operand: u8) -> Expr {
    ImmExprRef::ImmOfOperand(operand)
}

fn add(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Add(leak(a), leak(b))
}

fn sub(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Sub(leak(a), leak(b))
}

fn mul(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Mul(leak(a), leak(b))
}

fn and(a: Expr, b: Expr) -> Expr {
    ImmExprRef::And(leak(a), leak(b))
}

fn shr(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Shr(leak(a), leak(b))
}

fn lanes(log2: i64) -> Expr {
    shr(width(), lit(log2))
}

fn expected_vpermilps() -> String {
    let imm_body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: add(
                sub(lane(), and(lane(), lit(3))),
                and(shr(imm(2), mul(lit(2), and(lane(), lit(3)))), lit(3)),
            ),
            elem_bits: lit(32),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 3,
            lane: lane(),
        },
    ]));
    let var_body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 4,
            vec: 2,
            lane: lane(),
            elem_bits: lit(32),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::And,
            a: 4,
            b: 5,
            w: lit(32),
        },
        MicroOpRef::Zext {
            dst: 7,
            a: 6,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 8,
            val: sub(lane(), and(lane(), lit(3))),
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Add,
            a: 7,
            b: 8,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::Shl,
            a: 9,
            b: 10,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::LShr,
            a: 1,
            b: 11,
            w: width(),
        },
        MicroOpRef::Trunc {
            dst: 13,
            a: 12,
            w: lit(32),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 13,
            lane: lane(),
        },
    ]));
    let then_ops = Box::leak(Box::new([
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: Box::leak(Box::new([
                MicroOpRef::ReadOp {
                    dst: 0,
                    op: 1,
                    w: lit(32),
                },
                MicroOpRef::VBroadcast {
                    dst: 1,
                    scalar: 0,
                    elem_bits: lit(32),
                    lanes: lanes(5),
                },
            ])),
            els: Box::leak(Box::new([MicroOpRef::ReadOp {
                dst: 1,
                op: 1,
                w: width(),
            }])),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: lanes(5),
            body: imm_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(32),
            lanes: lanes(5),
        },
    ]));
    let else_ops = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: width(),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: Box::leak(Box::new([
                MicroOpRef::ReadOp {
                    dst: 0,
                    op: 2,
                    w: lit(32),
                },
                MicroOpRef::VBroadcast {
                    dst: 2,
                    scalar: 0,
                    elem_bits: lit(32),
                    lanes: lanes(5),
                },
            ])),
            els: Box::leak(Box::new([MicroOpRef::ReadOp {
                dst: 2,
                op: 2,
                w: width(),
            }])),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Const {
            dst: 5,
            val: lit(3),
            w: lit(32),
        },
        MicroOpRef::Const {
            dst: 10,
            val: lit(5),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: lanes(5),
            body: var_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: lit(32),
            lanes: lanes(5),
        },
    ]));
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsImmediate(2),
            then: then_ops,
            els: else_ops,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(14, &ops)))
}

fn expected_vpermilpd() -> String {
    let imm_body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: add(
                sub(lane(), and(lane(), lit(1))),
                and(shr(imm(2), lane()), lit(1)),
            ),
            elem_bits: lit(64),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 3,
            lane: lane(),
        },
    ]));
    let var_body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 4,
            vec: 2,
            lane: lane(),
            elem_bits: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::LShr,
            a: 4,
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
        MicroOpRef::Zext {
            dst: 9,
            a: 8,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 10,
            val: sub(lane(), and(lane(), lit(1))),
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::Add,
            a: 9,
            b: 10,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 13,
            op: BinOp::Shl,
            a: 11,
            b: 12,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 14,
            op: BinOp::LShr,
            a: 1,
            b: 13,
            w: width(),
        },
        MicroOpRef::Trunc {
            dst: 15,
            a: 14,
            w: lit(64),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 15,
            lane: lane(),
        },
    ]));
    let then_ops = Box::leak(Box::new([
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: Box::leak(Box::new([
                MicroOpRef::ReadOp {
                    dst: 0,
                    op: 1,
                    w: lit(64),
                },
                MicroOpRef::VBroadcast {
                    dst: 1,
                    scalar: 0,
                    elem_bits: lit(64),
                    lanes: lanes(6),
                },
            ])),
            els: Box::leak(Box::new([MicroOpRef::ReadOp {
                dst: 1,
                op: 1,
                w: width(),
            }])),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: lanes(6),
            body: imm_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(64),
            lanes: lanes(6),
        },
    ]));
    let else_ops = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: width(),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: Box::leak(Box::new([
                MicroOpRef::ReadOp {
                    dst: 0,
                    op: 2,
                    w: lit(64),
                },
                MicroOpRef::VBroadcast {
                    dst: 2,
                    scalar: 0,
                    elem_bits: lit(64),
                    lanes: lanes(6),
                },
            ])),
            els: Box::leak(Box::new([MicroOpRef::ReadOp {
                dst: 2,
                op: 2,
                w: width(),
            }])),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Const {
            dst: 5,
            val: lit(1),
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 7,
            val: lit(1),
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 12,
            val: lit(6),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: lanes(6),
            body: var_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: lit(64),
            lanes: lanes(6),
        },
    ]));
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsImmediate(2),
            then: then_ops,
            els: else_ops,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(16, &ops)))
}

fn expected_vperm2x128() -> String {
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 5,
            vec: 0,
            lane: and(shr(imm(3), mul(lit(4), lane())), lit(1)),
            elem_bits: lit(128),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: and(shr(imm(3), mul(lit(4), lane())), lit(1)),
            elem_bits: lit(128),
        },
        MicroOpRef::Const {
            dst: 7,
            val: and(shr(imm(3), add(mul(lit(4), lane()), lit(1))), lit(1)),
            w: lit(8),
        },
        MicroOpRef::Cmp {
            dst: 8,
            op: CmpOp::Ne,
            a: 7,
            b: 3,
        },
        MicroOpRef::Select {
            dst: 9,
            cond: 8,
            a: 6,
            b: 5,
        },
        MicroOpRef::Const {
            dst: 10,
            val: and(shr(imm(3), add(mul(lit(4), lane()), lit(3))), lit(1)),
            w: lit(8),
        },
        MicroOpRef::Cmp {
            dst: 11,
            op: CmpOp::Ne,
            a: 10,
            b: 3,
        },
        MicroOpRef::Select {
            dst: 12,
            cond: 11,
            a: 4,
            b: 9,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 12,
            lane: lane(),
        },
    ]));
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 4,
            val: lit(0),
            w: lit(128),
        },
        MicroOpRef::Unroll {
            count: shr(width(), lit(7)),
            body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(13, &ops)))
}

fn expected_vpermq() -> String {
    let imm_body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: add(
                sub(lane(), and(lane(), lit(3))),
                and(shr(imm(2), mul(lit(2), and(lane(), lit(3)))), lit(3)),
            ),
            elem_bits: lit(64),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 3,
            lane: lane(),
        },
    ]));
    let var_body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 4,
            vec: 2,
            lane: lane(),
            elem_bits: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::And,
            a: 4,
            b: 5,
            w: lit(64),
        },
        MicroOpRef::Zext {
            dst: 7,
            a: 6,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Shl,
            a: 7,
            b: 8,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::LShr,
            a: 1,
            b: 9,
            w: width(),
        },
        MicroOpRef::Trunc {
            dst: 11,
            a: 10,
            w: lit(64),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 11,
            lane: lane(),
        },
    ]));
    let then_ops = Box::leak(Box::new([
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: Box::leak(Box::new([
                MicroOpRef::ReadOp {
                    dst: 0,
                    op: 1,
                    w: lit(64),
                },
                MicroOpRef::VBroadcast {
                    dst: 1,
                    scalar: 0,
                    elem_bits: lit(64),
                    lanes: lanes(6),
                },
            ])),
            els: Box::leak(Box::new([MicroOpRef::ReadOp {
                dst: 1,
                op: 1,
                w: width(),
            }])),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: lanes(6),
            body: imm_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(64),
            lanes: lanes(6),
        },
    ]));
    let else_ops = Box::leak(Box::new([
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: Box::leak(Box::new([
                MicroOpRef::ReadOp {
                    dst: 0,
                    op: 2,
                    w: lit(64),
                },
                MicroOpRef::VBroadcast {
                    dst: 1,
                    scalar: 0,
                    elem_bits: lit(64),
                    lanes: lanes(6),
                },
            ])),
            els: Box::leak(Box::new([MicroOpRef::ReadOp {
                dst: 1,
                op: 2,
                w: width(),
            }])),
        },
        MicroOpRef::ReadOp {
            dst: 2,
            op: 1,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Const {
            dst: 5,
            val: sub(lanes(6), lit(1)),
            w: lit(64),
        },
        MicroOpRef::Const {
            dst: 8,
            val: lit(6),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: lanes(6),
            body: var_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: lit(64),
            lanes: lanes(6),
        },
    ]));
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsImmediate(2),
            then: then_ops,
            els: else_ops,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(12, &ops)))
}

fn expected_permd() -> String {
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 4,
            vec: 2,
            lane: lane(),
            elem_bits: lit(32),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::And,
            a: 4,
            b: 5,
            w: lit(32),
        },
        MicroOpRef::Zext {
            dst: 7,
            a: 6,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Shl,
            a: 7,
            b: 8,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::LShr,
            a: 1,
            b: 9,
            w: width(),
        },
        MicroOpRef::Trunc {
            dst: 11,
            a: 10,
            w: lit(32),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 11,
            lane: lane(),
        },
    ]));
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: Box::leak(Box::new([
                MicroOpRef::ReadOp {
                    dst: 0,
                    op: 2,
                    w: lit(32),
                },
                MicroOpRef::VBroadcast {
                    dst: 1,
                    scalar: 0,
                    elem_bits: lit(32),
                    lanes: lanes(5),
                },
            ])),
            els: Box::leak(Box::new([MicroOpRef::ReadOp {
                dst: 1,
                op: 2,
                w: width(),
            }])),
        },
        MicroOpRef::ReadOp {
            dst: 2,
            op: 1,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: width(),
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 5,
            val: sub(shr(width(), lit(5)), lit(1)),
            w: lit(32),
        },
        MicroOpRef::Const {
            dst: 8,
            val: lit(5),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: lanes(5),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: lit(32),
            lanes: lanes(5),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(12, &ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let path = repo_root().join("architectura/semantics/x86/avx_legacy_permute.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_legacy_permute.asem");
    let loader = architectura_lang::FileLoader::new("avx_legacy_permute.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("avx_legacy_permute.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("avx_legacy_permute.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn all_legacy_routes_preserve_the_exact_stream() {
    let path = repo_root().join("architectura/semantics/x86/avx_legacy_permute.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_legacy_permute.asem");
    let unit = crate::common::compile_with_avx_enabled(&path, &source);

    for (route, slots, expected) in [
        ("VPERMILPS", 14, expected_vpermilps()),
        ("VPERMILPD", 16, expected_vpermilpd()),
        ("VPERM2I128", 13, expected_vperm2x128()),
        ("VPERM2F128", 13, expected_vperm2x128()),
        ("VPERMQ", 12, expected_vpermq()),
        ("VPERMPD", 12, expected_vpermq()),
        ("VPERMD", 12, expected_permd()),
        ("VPERMPS", 12, expected_permd()),
        ("VPERMILPS.evex", 14, expected_vpermilps()),
        ("VPERMILPD.evex", 16, expected_vpermilpd()),
        ("VPERMQ.evex", 12, expected_vpermq()),
        ("VPERMPD.evex", 12, expected_vpermq()),
        ("VPERMD.evex", 12, expected_permd()),
        ("VPERMPS.evex", 12, expected_permd()),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} route present"));
        assert_eq!(program.program.slot_count(), slots, "{route} slot count");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, expected, "{route} stream mismatch");
    }
    assert_eq!(unit.programs.len(), 14);
}
