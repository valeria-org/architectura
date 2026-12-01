//! Structural parity for SHUFPS/SHUFPD and their VEX/EVEX forms.
//!
//! The expected streams mirror `two_src_shuf!` from
//! `archsem-x86/src/programs.rs`: both source candidates are extracted, the
//! immediate-derived source selector is compared with zero, and the selected
//! value is inserted into a zero-initialized result. SSE writes replace the
//! destination while AVX writes are lane-masked.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::CmpOp;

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
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

fn leaked(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn lit(value: i64) -> &'static ImmExprRef<'static> {
    leaked(ImmExprRef::Lit(value))
}

fn shuffle_lane(imm_operand: u8, lane_mask: i64, elem_bits: i64) -> ImmExprRef<'static> {
    let lane = leaked(ImmExprRef::Lane);
    let masked_for_offset = leaked(ImmExprRef::And(lane, lit(lane_mask)));
    let offset = leaked(ImmExprRef::Sub(lane, masked_for_offset));
    let selector = if elem_bits == 32 {
        let lane_group = leaked(ImmExprRef::And(lane, lit(3)));
        let shift = leaked(ImmExprRef::Mul(lit(2), lane_group));
        let shifted = leaked(ImmExprRef::Shr(
            leaked(ImmExprRef::ImmOfOperand(imm_operand)),
            shift,
        ));
        leaked(ImmExprRef::And(shifted, lit(3)))
    } else {
        let shifted = leaked(ImmExprRef::Shr(
            leaked(ImmExprRef::ImmOfOperand(imm_operand)),
            lane,
        ));
        leaked(ImmExprRef::And(shifted, lit(1)))
    };
    ImmExprRef::Add(offset, selector)
}

fn source_two_selector(elem_bits: i64) -> ImmExprRef<'static> {
    let lane = leaked(ImmExprRef::Lane);
    if elem_bits == 32 {
        let shifted = leaked(ImmExprRef::Shr(lane, lit(1)));
        ImmExprRef::And(shifted, lit(1))
    } else {
        ImmExprRef::And(lane, lit(1))
    }
}

fn expected_sse(elem_bits: i64, log2_lanes: i64, imm_operand: u8) -> String {
    let lane1 = shuffle_lane(imm_operand, if elem_bits == 32 { 3 } else { 1 }, elem_bits);
    let lane2 = shuffle_lane(imm_operand, if elem_bits == 32 { 3 } else { 1 }, elem_bits);
    let selector = source_two_selector(elem_bits);
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: lane1,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: lane2,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 5,
            val: selector,
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::Cmp {
            dst: 7,
            op: CmpOp::Ne,
            a: 5,
            b: 6,
        },
        MicroOpRef::Select {
            dst: 8,
            cond: 7,
            a: 4,
            b: 3,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 8,
            lane: ImmExprRef::Lane,
        },
    ];
    let width = ImmExprRef::Lit(128);
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: width,
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Shr(lit(128), lit(log2_lanes)),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(9, &ops)))
}

fn expected_avx(elem_bits: i64, log2_lanes: i64, imm_operand: u8) -> String {
    let lane_mask = if elem_bits == 32 { 3 } else { 1 };
    let lane1 = shuffle_lane(imm_operand, lane_mask, elem_bits);
    let lane2 = shuffle_lane(imm_operand, lane_mask, elem_bits);
    let selector = source_two_selector(elem_bits);
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: lane1,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: lane2,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 5,
            val: selector,
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::Cmp {
            dst: 7,
            op: CmpOp::Ne,
            a: 5,
            b: 6,
        },
        MicroOpRef::Select {
            dst: 8,
            cond: 7,
            a: 4,
            b: 3,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 8,
            lane: ImmExprRef::Lane,
        },
    ];
    let width = ImmExprRef::OperandWidth(0);
    let lanes = ImmExprRef::Shr(leaked(width), lit(log2_lanes));
    // EVEX `{1toN}`: the rm source may be one element broadcast across the lanes.
    let broadcast = [
        MicroOpRef::ReadOp {
            dst: 9,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 9,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Shr(leaked(width), lit(log2_lanes)),
        },
    ];
    let plain = [MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: width,
    }];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &broadcast,
            els: &plain,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: width,
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(8),
        },
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Shr(leaked(width), lit(log2_lanes)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(10, &ops)))
}

#[test]
fn shuf_fp_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/shuf_fp.asem"))
        .expect("read shuf_fp.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/shuf_fp_programs.rs"))
            .expect("read shuf_fp_programs.rs");

    let generated = archsem_lang::compile_to_rust("shuf_fp.asem", &source)
        .unwrap_or_else(|d| panic!("shuf_fp.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated shuf_fp module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_two_source_shuffle_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/shuf_fp.asem"))
        .expect("read shuf_fp.asem");
    let unit = archsem_lang::compile("shuf_fp.asem", &source)
        .unwrap_or_else(|d| panic!("shuf_fp.asem must compile:\n{}", d.render()));

    for (route, elem_bits, log2_lanes, imm_operand, expected) in [
        ("SHUFPS", 32, 5, 2, expected_sse(32, 5, 2)),
        ("SHUFPD", 64, 6, 2, expected_sse(64, 6, 2)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 9, "{route} slot count");
        // 7, up from 6: a lane-independent constant moved out of the loop.
        assert_eq!(program.program.ops().len(), 7, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} stream mismatch"
        );
        let _ = (elem_bits, log2_lanes, imm_operand);
    }

    for (route, elem_bits, log2_lanes, imm_operand, expected) in [
        ("VSHUFPS", 32, 5, 3, expected_avx(32, 5, 3)),
        ("VSHUFPD", 64, 6, 3, expected_avx(64, 6, 3)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 10, "{route} slot count");
        // 7, up from 6: a lane-independent constant moved out of the loop.
        assert_eq!(program.program.ops().len(), 7, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} stream mismatch"
        );
        let _ = (elem_bits, log2_lanes, imm_operand);
    }

    assert_eq!(unit.programs.len(), 4);
}
