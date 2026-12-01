//! Exact Asem parity for the AVX cross-lane permute family.
//!
//! The expected streams are transcribed from the handwritten vperm2src! and
//! vpermbw! macros in archsem-x86/src/programs.rs. This test intentionally
//! does not modify or depend on that dispatch table: it verifies the standalone
//! Asem source and its checked-in generated Rust module.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::BinOp;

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

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let log2 = Box::leak(Box::new(ImmExprRef::Lit(log2_lanes)));
    ImmExprRef::Shr(width, log2)
}

fn lane_mask(log2_lanes: i64) -> ImmExprRef<'static> {
    let count = Box::leak(Box::new(lanes(log2_lanes)));
    let one = Box::leak(Box::new(ImmExprRef::Lit(1)));
    ImmExprRef::Sub(count, one)
}

fn expected_two_source(table_a_op: u8, index_op: u8, elem_bits: i64, log2_lanes: i64) -> String {
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 4,
            vec: 2,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::And,
            a: 4,
            b: 5,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Zext {
            dst: 7,
            a: 6,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::Shl,
            a: 7,
            b: 8,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::LShr,
            a: 0,
            b: 9,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Trunc {
            dst: 11,
            a: 10,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::LShr,
            a: 1,
            b: 9,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Trunc {
            dst: 13,
            a: 12,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 15,
            op: BinOp::And,
            a: 4,
            b: 14,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 17,
            op: archsem_core::CmpOp::Eq,
            a: 15,
            b: 16,
        },
        MicroOpRef::Select {
            dst: 18,
            cond: 17,
            a: 11,
            b: 13,
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 18,
            lane: ImmExprRef::Lane,
        },
    ]));
    // The D/Q and PS/PD forms take an EVEX embedded broadcast on their r/m
    // table operand, so that read is a `static if has_broadcast` pair. The B/W
    // forms share the template and simply never see EVEX.b set.
    let broadcast_body = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 19,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 19,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ]));
    let plain_body = Box::leak(Box::new([MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }]));
    let ops = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 0,
            op: table_a_op,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: broadcast_body,
            els: plain_body,
        },
        MicroOpRef::ReadOp {
            dst: 2,
            op: index_op,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 5,
            val: lane_mask(log2_lanes),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lit(log2_lanes),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 14,
            val: lanes(log2_lanes),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 16,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]));
    format!("{}", display_sem_program(&SemProgramRef::new(20, ops)))
}

fn expected_single(elem_bits: i64, log2_lanes: i64) -> String {
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::And,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Zext {
            dst: 6,
            a: 5,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::Shl,
            a: 6,
            b: 7,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: BinOp::LShr,
            a: 0,
            b: 8,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Trunc {
            dst: 10,
            a: 9,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 10,
            lane: ImmExprRef::Lane,
        },
    ]));
    let ops = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 0,
            op: 2,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        // Lane-independent, so hoisted out of the loop.
        MicroOpRef::Const {
            dst: 4,
            val: lane_mask(log2_lanes),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lit(log2_lanes),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes(log2_lanes),
            body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]));
    format!("{}", display_sem_program(&SemProgramRef::new(11, ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_permute.asem"))
        .expect("read avx_permute.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_permute_programs.rs"))
            .expect("read avx_permute_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_permute.asem", &source)
        .unwrap_or_else(|d| panic!("avx_permute.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated AVX permute module diverges; regenerate with archsemc build --emit rust --out archsem-x86/src/generated/avx_permute_programs.rs --write semantics/x86/avx_permute.asem"
    );
}

#[test]
fn every_route_preserves_the_exact_cross_lane_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_permute.asem"))
        .expect("read avx_permute.asem");
    let unit = archsem_lang::compile("avx_permute.asem", &source)
        .unwrap_or_else(|d| panic!("avx_permute.asem must compile and verify:\n{}", d.render()));

    for (route, elem_bits, log2_lanes) in [
        ("VPERMT2B", 8, 3),
        ("VPERMT2W", 16, 4),
        ("VPERMT2D", 32, 5),
        ("VPERMT2Q", 64, 6),
        ("VPERMT2PS", 32, 5),
        ("VPERMT2PD", 64, 6),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 20, "{route} n_slots");
        // 11, up from 7: four lane-independent constants moved out of
        // the loop body into the top-level list.
        assert_eq!(program.program.ops().len(), 11, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_two_source(0, 1, elem_bits, log2_lanes),
            "{route} differs from the exact vperm2src! T2 stream"
        );
    }

    for (route, elem_bits, log2_lanes) in [
        ("VPERMI2B", 8, 3),
        ("VPERMI2W", 16, 4),
        ("VPERMI2D", 32, 5),
        ("VPERMI2Q", 64, 6),
        ("VPERMI2PS", 32, 5),
        ("VPERMI2PD", 64, 6),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 20, "{route} n_slots");
        // 11, up from 7: four lane-independent constants moved out of
        // the loop body into the top-level list.
        assert_eq!(program.program.ops().len(), 11, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_two_source(1, 0, elem_bits, log2_lanes),
            "{route} differs from the exact vperm2src! I2 stream"
        );
    }

    for (route, elem_bits, log2_lanes) in [("VPERMB", 8, 3), ("VPERMW", 16, 4)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 11, "{route} n_slots");
        // 8, up from 6: two lane-independent constants moved out of the loop.
        assert_eq!(program.program.ops().len(), 8, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_single(elem_bits, log2_lanes),
            "{route} differs from the exact vpermbw! stream"
        );
    }

    assert_eq!(unit.programs.len(), 14);
}
