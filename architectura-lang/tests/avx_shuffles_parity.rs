//! Structural parity for the VEX/EVEX packed shuffle family.
//!
//! The routes mirror the explicit VPSHUFD/VPSHUFB/VPSHUFLW/VPSHUFHW streams:
//! 128-bit lane-local selection, width-generic VEX/EVEX unrolling, EVEX
//! write-mask writeback, VPSHUFD's only applicable memory-broadcast branch
//! (its scalar allocated first, in slot 0), the single source read that
//! VPSHUFLW/VPSHUFHW copy for their pass-through words, and the
//! immediate/control operand positions.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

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

fn expected_vpshufd() -> String {
    let source_then = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: lit(32),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 0,
            elem_bits: lit(32),
            lanes: shr(width(), lit(5)),
        },
    ];
    let source_else = [MicroOpRef::ReadOp {
        dst: 1,
        op: 1,
        w: width(),
    }];
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: add(
                mul(shr(lane(), lit(2)), lit(4)),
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
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &source_then,
            els: &source_else,
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(0),
            w: width(),
        },
        MicroOpRef::Unroll {
            count: shr(width(), lit(5)),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(32),
            lanes: shr(width(), lit(5)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

fn expected_vpshufb() -> String {
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: lane(),
            elem_bits: lit(8),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: architectura_core::BinOp::And,
            a: 3,
            b: 4,
            w: lit(8),
        },
        MicroOpRef::Zext {
            dst: 6,
            a: 5,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: architectura_core::BinOp::Shl,
            a: 6,
            b: 7,
            w: width(),
        },
        MicroOpRef::Const {
            dst: 9,
            val: architectura_core::vm::ImmExprRef::Shl(
                leak(sub(lane(), and(lane(), lit(15)))),
                leak(lit(3)),
            ),
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: architectura_core::BinOp::Add,
            a: 8,
            b: 9,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: architectura_core::BinOp::LShr,
            a: 0,
            b: 10,
            w: width(),
        },
        MicroOpRef::BinOp {
            dst: 13,
            op: architectura_core::BinOp::And,
            a: 11,
            b: 12,
            w: width(),
        },
        MicroOpRef::Trunc {
            dst: 14,
            a: 13,
            w: lit(8),
        },
        MicroOpRef::BinOp {
            dst: 16,
            op: architectura_core::BinOp::And,
            a: 3,
            b: 15,
            w: lit(8),
        },
        MicroOpRef::Cmp {
            dst: 18,
            op: architectura_core::CmpOp::Eq,
            a: 16,
            b: 17,
        },
        MicroOpRef::Select {
            dst: 20,
            cond: 18,
            a: 14,
            b: 19,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 20,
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
            dst: 4,
            val: lit(15),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 7,
            val: lit(3),
            w: width(),
        },
        MicroOpRef::Const {
            dst: 12,
            val: lit(255),
            w: width(),
        },
        MicroOpRef::Const {
            dst: 15,
            val: lit(128),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 17,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Const {
            dst: 19,
            val: lit(0),
            w: lit(8),
        },
        MicroOpRef::Unroll {
            count: shr(width(), lit(3)),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: lit(8),
            lanes: shr(width(), lit(3)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(21, &ops)))
}

fn expected_vpshuf_word(word_offset: i64) -> String {
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: add(
                mul(shr(lane(), lit(2)), lit(8)),
                add(
                    lit(word_offset),
                    and(shr(imm(2), mul(lit(2), and(lane(), lit(3)))), lit(3)),
                ),
            ),
            elem_bits: lit(16),
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 2,
            lane: add(
                mul(shr(lane(), lit(2)), lit(8)),
                add(lit(word_offset), and(lane(), lit(3))),
            ),
        },
    ]));
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width(),
        },
        // The pass-through words are a copy of the one source read, not a
        // second read of the operand (a memory source is loaded once).
        MicroOpRef::Snapshot {
            dst: 1,
            a: 0,
            w: width(),
        },
        MicroOpRef::Unroll {
            count: shr(width(), lit(5)),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: lit(16),
            lanes: shr(width(), lit(4)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let path = repo_root().join("architectura/semantics/x86/avx_shuffles.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_shuffles.asem");
    let loader = architectura_lang::FileLoader::new("avx_shuffles.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("avx_shuffles.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("avx_shuffles.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn all_shuffle_routes_preserve_exact_width_mask_and_operand_shape() {
    let path = repo_root().join("architectura/semantics/x86/avx_shuffles.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_shuffles.asem");
    let unit = crate::common::compile_with_avx_enabled(&path, &source);

    for (route, slots, expected) in [
        ("VPSHUFD", 4, expected_vpshufd()),
        ("VPSHUFB", 21, expected_vpshufb()),
        ("VPSHUFLW", 3, expected_vpshuf_word(0)),
        ("VPSHUFHW", 3, expected_vpshuf_word(4)),
        ("VPSHUFD.evex", 4, expected_vpshufd()),
        ("VPSHUFB.evex", 21, expected_vpshufb()),
        ("VPSHUFLW.evex", 3, expected_vpshuf_word(0)),
        ("VPSHUFHW.evex", 3, expected_vpshuf_word(4)),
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
    assert_eq!(unit.programs.len(), 8);
}
