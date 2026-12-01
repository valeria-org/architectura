//! Exact parity for the AVX-512 VALIGND/VALIGNQ family.
//!
//! The expected streams mirror the `valign!` macro in
//! `archsem-x86/src/programs.rs`: r/m source first, vvvv source second, zero
//! accumulator, wrapped extraction candidates, unsigned concatenation-bound
//! select, vector insertion, and masked writeback. A `{1toN}` memory source
//! is one element broadcast to every lane.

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
            dst: 4,
            val: index,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::VExtract {
            dst: 5,
            vec: 0,
            lane: from_src2_lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: from_src1_lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 7,
            op: CmpOp::ULt,
            a: 4,
            b: 3,
        },
        MicroOpRef::Select {
            dst: 8,
            cond: 7,
            a: 5,
            b: 6,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 8,
            lane: ImmExprRef::Lane,
        },
    ];
    let count = lane_count(log2_lanes);
    // EVEX.b on the memory source is `{1toN}`: one element splat to every lane.
    let broadcast = [
        MicroOpRef::ReadOp {
            dst: 9,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 0,
            scalar: 9,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lane_count(log2_lanes),
        },
    ];
    let full = [MicroOpRef::ReadOp {
        dst: 0,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &broadcast,
            els: &full,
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
        MicroOpRef::Const {
            dst: 3,
            val: count,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Unroll {
            count: lane_count(log2_lanes),
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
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
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_align.asem"))
        .expect("read avx_align.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_align_programs.rs"))
            .expect("read avx_align_programs.rs");

    let generated =
        archsem_lang::compile_to_rust("avx_align.asem", &source).unwrap_or_else(|diagnostics| {
            panic!("avx_align.asem must compile:\n{}", diagnostics.render())
        });

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated avx_align module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn valign_routes_preserve_the_ten_slot_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_align.asem"))
        .expect("read avx_align.asem");
    let unit = archsem_lang::compile("avx_align.asem", &source).unwrap_or_else(|diagnostics| {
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
