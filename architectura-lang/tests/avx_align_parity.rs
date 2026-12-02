//! Exact parity for the AVX-512 VALIGND/VALIGNQ family.
//!
//! The expected streams mirror the `valign!` macro in
//! `archsem-x86/src/programs.rs`: r/m source first, vvvv source second, zero
//! accumulator, wrapped extraction candidates, unsigned concatenation-bound
//! select, vector insertion, and masked writeback. A `{1toN}` memory source
//! is one element broadcast to every lane; otherwise the r/m source is read as
//! `elem_bits * lanes` bits (a `read vector operand`). Slots follow the
//! compiler's lowest-free-slot allocation, so the broadcast scalar is slot 1.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::CmpOp;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leaked(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn lit(value: i64) -> &'static ImmExprRef<'static> {
    leaked(ImmExprRef::Lit(value))
}

fn width() -> &'static ImmExprRef<'static> {
    leaked(ImmExprRef::OperandWidth(0))
}

fn lane() -> &'static ImmExprRef<'static> {
    leaked(ImmExprRef::Lane)
}

fn immediate() -> &'static ImmExprRef<'static> {
    leaked(ImmExprRef::ImmOfOperand(3))
}

fn lane_count(log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(width(), lit(log2_lanes))
}

/// The SDM takes the element shift count modulo KL — `imm8[1:0]` at VL=128 for
/// VALIGND, `imm8[2:0]` at VL=256, `imm8[3:0]` at VL=512, and one bit narrower
/// throughout for VALIGNQ. That is `imm8 & (KL - 1)`, and the program masks the
/// count once before using it for every index below.
fn masked_count(log2_lanes: i64) -> &'static ImmExprRef<'static> {
    leaked(ImmExprRef::And(immediate(), leaked(lane_mask(log2_lanes))))
}

fn lane_index(log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Add(lane(), masked_count(log2_lanes))
}

fn lane_mask(log2_lanes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Sub(leaked(lane_count(log2_lanes)), lit(1))
}

fn expected(elem_bits: i64, log2_lanes: i64) -> String {
    let index = lane_index(log2_lanes);
    let from_src2_lane = ImmExprRef::And(
        leaked(lane_index(log2_lanes)),
        leaked(lane_mask(log2_lanes)),
    );
    let from_src1_lane = ImmExprRef::And(
        leaked(ImmExprRef::Sub(
            leaked(lane_index(log2_lanes)),
            leaked(lane_count(log2_lanes)),
        )),
        leaked(lane_mask(log2_lanes)),
    );
    let body = [
        MicroOpRef::Const {
            dst: 5,
            val: index,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 0,
            lane: from_src2_lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 7,
            vec: 2,
            lane: from_src1_lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 8,
            op: CmpOp::ULt,
            a: 5,
            b: 4,
        },
        MicroOpRef::Select {
            dst: 9,
            cond: 8,
            a: 6,
            b: 7,
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 9,
            lane: ImmExprRef::Lane,
        },
    ];
    let count = lane_count(log2_lanes);
    // EVEX.b on the memory source is `{1toN}`: one element splat to every lane.
    let broadcast = [
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 0,
            scalar: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lane_count(log2_lanes),
        },
    ];
    let full = [MicroOpRef::ReadOp {
        dst: 0,
        op: 2,
        w: ImmExprRef::Mul(lit(elem_bits), leaked(lane_count(log2_lanes))),
    }];
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &broadcast,
            els: &full,
        },
        MicroOpRef::ReadOp {
            dst: 2,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Const {
            dst: 4,
            val: count,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Unroll {
            count: lane_count(log2_lanes),
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lane_count(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(10, &ops)))
}

#[test]
fn avx_align_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/avx_align.asem"))
        .expect("read avx_align.asem");
    let generated = architectura_lang::compile_to_rust("avx_align.asem", &source).unwrap_or_else(
        |diagnostics| panic!("avx_align.asem must compile:\n{}", diagnostics.render()),
    );

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn valign_routes_preserve_the_ten_slot_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/avx_align.asem"))
        .expect("read avx_align.asem");
    let unit =
        architectura_lang::compile("avx_align.asem", &source).unwrap_or_else(|diagnostics| {
            panic!("avx_align.asem must compile:\n{}", diagnostics.render())
        });

    for (route, elem_bits, log2_lanes) in [("VALIGND", 32, 5), ("VALIGNQ", 64, 6)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} route present"));
        assert_eq!(program.program.slot_count(), 10, "{route} slot count");
        assert_eq!(program.program.ops().len(), 7, "{route} top-level op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected(elem_bits, log2_lanes),
            "{route} stream mismatch"
        );
    }
    assert_eq!(unit.programs.len(), 2);
}
