//! Exact parity for the six handwritten GFNI SemPrograms.
//!
//! The expected streams mirror GF2P8MULB/VGF2P8MULB, GF2P8AFFINEQB/
//! VGF2P8AFFINEQB, and GF2P8AFFINEINVQB/VGF2P8AFFINEINVQB in
//! archsem-x86/src/programs.rs, including the nested GF multiplication loops,
//! affine immediate, broadcast branch, slots, widths, and route cardinality.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, UnOp};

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

fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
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

fn mul(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Mul(leak(a), leak(b))
}

fn shr(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Shr(leak(a), leak(b))
}

fn sub(a: Expr, b: Expr) -> Expr {
    ImmExprRef::Sub(leak(a), leak(b))
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn expected_mulb(lhs_op: u8, rhs_op: u8, vector_width: Expr, lane_count: Expr) -> String {
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 7,
            vec: 0,
            lane: lane(),
            elem_bits: lit(8),
        },
        MicroOpRef::VExtract {
            dst: 8,
            vec: 1,
            lane: lane(),
            elem_bits: lit(8),
        },
        MicroOpRef::Const {
            dst: 9,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Unroll {
            count: lit(8),
            body: leak_ops(vec![
                MicroOpRef::BinOp {
                    dst: 10,
                    op: BinOp::And,
                    a: 8,
                    b: 3,
                    w: lit(8),
                },
                // was a subtraction from a zero constant
                MicroOpRef::UnOp {
                    dst: 11,
                    op: UnOp::Neg,
                    a: 10,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 12,
                    op: BinOp::And,
                    a: 7,
                    b: 11,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 9,
                    op: BinOp::Xor,
                    a: 9,
                    b: 12,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 13,
                    op: BinOp::LShr,
                    a: 7,
                    b: 5,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 14,
                    op: BinOp::And,
                    a: 13,
                    b: 3,
                    w: lit(8),
                },
                // was a subtraction from a zero constant
                MicroOpRef::UnOp {
                    dst: 15,
                    op: UnOp::Neg,
                    a: 14,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 7,
                    op: BinOp::Shl,
                    a: 7,
                    b: 3,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 16,
                    op: BinOp::And,
                    a: 6,
                    b: 15,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 7,
                    op: BinOp::Xor,
                    a: 7,
                    b: 16,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 8,
                    op: BinOp::LShr,
                    a: 8,
                    b: 3,
                    w: lit(8),
                },
            ]),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 9,
            lane: lane(),
        },
    ]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: lhs_op,
            w: vector_width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: rhs_op,
            w: vector_width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: vector_width,
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(1),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 5,
            val: lit(7),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 6,
            val: lit(27),
            w: lit(8),
        },
        MicroOpRef::Unroll {
            count: lane_count,
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(8),
            lanes: lane_count,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(17, ops)))
}

fn expected_affine(
    source_op: u8,
    matrix_op: u8,
    immediate_op: u8,
    vector_width: Expr,
    byte_lanes: Expr,
    qword_lanes: Expr,
) -> String {
    let then_body = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 2,
            op: matrix_op,
            w: lit(64),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 2,
            elem_bits: lit(64),
            lanes: qword_lanes,
        },
    ]);
    let else_body = leak_ops(vec![MicroOpRef::ReadOp {
        dst: 1,
        op: matrix_op,
        w: vector_width,
    }]);
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 6,
            vec: 0,
            lane: lane(),
            elem_bits: lit(8),
        },
        MicroOpRef::VExtract {
            dst: 7,
            vec: 1,
            lane: shr(lane(), lit(3)),
            elem_bits: lit(64),
        },
        MicroOpRef::Const {
            dst: 8,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Unroll {
            count: lit(8),
            body: leak_ops(vec![
                MicroOpRef::Const {
                    dst: 9,
                    val: mul(sub(lit(7), lane()), lit(8)),
                    w: lit(64),
                },
                MicroOpRef::BinOp {
                    dst: 10,
                    op: BinOp::LShr,
                    a: 7,
                    b: 9,
                    w: lit(64),
                },
                MicroOpRef::Trunc {
                    dst: 11,
                    a: 10,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 12,
                    op: BinOp::And,
                    a: 11,
                    b: 6,
                    w: lit(8),
                },
                MicroOpRef::UnOp {
                    dst: 13,
                    op: archsem_core::UnOp::Popcnt,
                    a: 12,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 14,
                    op: BinOp::And,
                    a: 13,
                    b: 5,
                    w: lit(8),
                },
                MicroOpRef::Const {
                    dst: 15,
                    val: lane(),
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 16,
                    op: BinOp::LShr,
                    a: 4,
                    b: 15,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 17,
                    op: BinOp::And,
                    a: 16,
                    b: 5,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 18,
                    op: BinOp::Xor,
                    a: 14,
                    b: 17,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 19,
                    op: BinOp::Shl,
                    a: 18,
                    b: 15,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 8,
                    op: BinOp::Or,
                    a: 8,
                    b: 19,
                    w: lit(8),
                },
            ]),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 8,
            lane: lane(),
        },
    ]);
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: source_op,
            w: vector_width,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: then_body,
            els: else_body,
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: vector_width,
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::ImmOfOperand(immediate_op),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 5,
            val: lit(1),
            w: lit(8),
        },
        MicroOpRef::Unroll {
            count: byte_lanes,
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: lit(8),
            lanes: byte_lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(20, ops)))
}

fn expected_affineinv(
    source_op: u8,
    matrix_op: u8,
    immediate_op: u8,
    vector_width: Expr,
    byte_lanes: Expr,
    qword_lanes: Expr,
) -> String {
    let then_body = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 2,
            op: matrix_op,
            w: lit(64),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 2,
            elem_bits: lit(64),
            lanes: qword_lanes,
        },
    ]);
    let else_body = leak_ops(vec![MicroOpRef::ReadOp {
        dst: 1,
        op: matrix_op,
        w: vector_width,
    }]);
    let affine_body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 7,
            vec: 1,
            lane: shr(lane(), lit(3)),
            elem_bits: lit(64),
        },
        MicroOpRef::Const {
            dst: 8,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Unroll {
            count: lit(8),
            body: leak_ops(vec![
                MicroOpRef::Const {
                    dst: 9,
                    val: mul(sub(lit(7), lane()), lit(8)),
                    w: lit(64),
                },
                MicroOpRef::BinOp {
                    dst: 10,
                    op: BinOp::LShr,
                    a: 7,
                    b: 9,
                    w: lit(64),
                },
                MicroOpRef::Trunc {
                    dst: 11,
                    a: 10,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 12,
                    op: BinOp::And,
                    a: 11,
                    b: 6,
                    w: lit(8),
                },
                MicroOpRef::UnOp {
                    dst: 13,
                    op: archsem_core::UnOp::Popcnt,
                    a: 12,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 14,
                    op: BinOp::And,
                    a: 13,
                    b: 5,
                    w: lit(8),
                },
                MicroOpRef::Const {
                    dst: 15,
                    val: lane(),
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 16,
                    op: BinOp::LShr,
                    a: 4,
                    b: 15,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 17,
                    op: BinOp::And,
                    a: 16,
                    b: 5,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 18,
                    op: BinOp::Xor,
                    a: 14,
                    b: 17,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 19,
                    op: BinOp::Shl,
                    a: 18,
                    b: 15,
                    w: lit(8),
                },
                MicroOpRef::BinOp {
                    dst: 8,
                    op: BinOp::Or,
                    a: 8,
                    b: 19,
                    w: lit(8),
                },
            ]),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 8,
            lane: lane(),
        },
    ]);
    let body = leak_ops(vec![
        MicroOpRef::VExtract {
            dst: 6,
            vec: 0,
            lane: lane(),
            elem_bits: lit(8),
        },
        // The GF(2^8) inverse: one table lookup, where the semantics used to
        // recompute x^254 by square-and-multiply per byte lane.
        MicroOpRef::Lut {
            dst: 6,
            idx: 6,
            table: &archsem_core::GF256_INV,
            elem_bits: lit(8),
        },
    ]);
    let outer_body = leak_ops({
        let mut ops = body.to_vec();
        ops.extend_from_slice(affine_body);
        ops
    });
    let ops = leak_ops(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: source_op,
            w: vector_width,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: then_body,
            els: else_body,
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(0),
            w: vector_width,
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::ImmOfOperand(immediate_op),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 5,
            val: lit(1),
            w: lit(8),
        },
        MicroOpRef::Unroll {
            count: byte_lanes,
            body: outer_body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: lit(8),
            lanes: byte_lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(38, ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/gfni.asem")).expect("read gfni.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/gfni_programs.rs"))
            .expect("read gfni_programs.rs");
    let generated = archsem_lang::compile_to_rust("gfni.asem", &source)
        .unwrap_or_else(|d| panic!("gfni.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated GFNI module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_preserves_the_exact_handwritten_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/gfni.asem")).expect("read gfni.asem");
    let unit = archsem_lang::compile("gfni.asem", &source)
        .unwrap_or_else(|d| panic!("gfni.asem must compile and verify:\n{}", d.render()));

    let expected = [
        ("GF2P8MULB", expected_mulb(0, 1, lit(128), lit(16)), 17),
        (
            "VGF2P8MULB",
            expected_mulb(1, 2, width(), shr(width(), lit(3))),
            17,
        ),
        (
            "GF2P8AFFINEQB",
            expected_affine(0, 1, 2, lit(128), lit(16), lit(2)),
            20,
        ),
        (
            "VGF2P8AFFINEQB",
            expected_affine(1, 2, 3, width(), shr(width(), lit(3)), shr(width(), lit(6))),
            20,
        ),
        (
            "GF2P8AFFINEINVQB",
            expected_affineinv(0, 1, 2, lit(128), lit(16), lit(2)),
            38,
        ),
        (
            "VGF2P8AFFINEINVQB",
            expected_affineinv(1, 2, 3, width(), shr(width(), lit(3)), shr(width(), lit(6))),
            38,
        ),
    ];

    for (route, expected, slots) in expected {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), slots, "{route} n_slots");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} differs from the exact handwritten stream"
        );
    }
    assert_eq!(unit.programs.len(), 6);
}
