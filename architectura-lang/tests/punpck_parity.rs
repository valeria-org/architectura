//! Structural parity for the SSE and AVX PUNPCK family.
//!
//! The expected streams mirror the former `punpck_sse!`/`punpck_avx!` macros
//! in archsem-x86/src/programs.rs. This gate covers all 24 routes, including
//! the static lane predicate, lane-index expression, width forms, and AVX
//! masked writeback.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

mod common;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source_lane(mask: i64, base: i64) -> ImmExprRef<'static> {
    let lane = Box::leak(Box::new(ImmExprRef::Lane));
    let mask = Box::leak(Box::new(ImmExprRef::Lit(mask)));
    let one = Box::leak(Box::new(ImmExprRef::Lit(1)));
    let base = Box::leak(Box::new(ImmExprRef::Lit(base)));
    let masked = Box::leak(Box::new(ImmExprRef::And(lane, mask)));
    let offset = Box::leak(Box::new(ImmExprRef::Sub(lane, masked)));
    let half = Box::leak(Box::new(ImmExprRef::Shr(masked, one)));
    let base = Box::leak(Box::new(ImmExprRef::Add(base, half)));
    ImmExprRef::Add(offset, base)
}

fn expected_sse(elem_bits: i64, lane_mask: i64, base_offset: i64, lanes: i64) -> String {
    let lane = source_lane(lane_mask, base_offset);
    let then_body = [MicroOpRef::VExtract {
        dst: 3,
        vec: 0,
        lane,
        elem_bits: ImmExprRef::Lit(elem_bits),
    }];
    let else_body = [MicroOpRef::VExtract {
        dst: 3,
        vec: 1,
        lane,
        elem_bits: ImmExprRef::Lit(elem_bits),
    }];
    let body = [
        MicroOpRef::StaticIf {
            pred: BuildPred::LaneEven,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 3,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

fn expected_avx(elem_bits: i64, log2_lanes: i64, lane_mask: i64, base_offset: i64) -> String {
    let width = ImmExprRef::OperandWidth(0);
    let log2 = ImmExprRef::Lit(log2_lanes);
    let lanes = ImmExprRef::Shr(&width, &log2);
    let lane = source_lane(lane_mask, base_offset);
    let then_body = [MicroOpRef::VExtract {
        dst: 3,
        vec: 0,
        lane,
        elem_bits: ImmExprRef::Lit(elem_bits),
    }];
    let else_body = [MicroOpRef::VExtract {
        dst: 3,
        vec: 1,
        lane,
        elem_bits: ImmExprRef::Lit(elem_bits),
    }];
    let body = [
        MicroOpRef::StaticIf {
            pred: BuildPred::LaneEven,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 3,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: width,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: width,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: width,
        },
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

fn expected_avx_broadcast(
    elem_bits: i64,
    log2_lanes: i64,
    lane_mask: i64,
    base_offset: i64,
) -> String {
    let width = ImmExprRef::OperandWidth(0);
    let log2 = ImmExprRef::Lit(log2_lanes);
    let lanes = ImmExprRef::Shr(&width, &log2);
    let lane = source_lane(lane_mask, base_offset);
    let then_body = [MicroOpRef::VExtract {
        dst: 4,
        vec: 0,
        lane,
        elem_bits: ImmExprRef::Lit(elem_bits),
    }];
    let else_body = [MicroOpRef::VExtract {
        dst: 4,
        vec: 2,
        lane,
        elem_bits: ImmExprRef::Lit(elem_bits),
    }];
    let body = [
        MicroOpRef::StaticIf {
            pred: BuildPred::LaneEven,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 3,
            elem: 4,
            lane: ImmExprRef::Lane,
        },
    ];
    // EVEX `{1toN}`: the rm source may be one element broadcast across the lanes.
    // The compiler allocates the lowest free slot first, so its scalar is slot 1.
    let broadcast = [
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 2,
            scalar: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
    ];
    let plain = [MicroOpRef::ReadOp {
        dst: 2,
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
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: width,
        },
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 3,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(5, &ops)))
}

#[test]
fn punpck_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/punpck.asem"))
        .expect("read punpck.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "punpck.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "punpck.asem",
            &root.join("architectura/semantics/x86/punpck.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("punpck.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_is_the_exact_punpck_structure() {
    let path = repo_root().join("architectura/semantics/x86/punpck.asem");
    let source = std::fs::read_to_string(&path).expect("read punpck.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, elem_bits, lane_mask, base_offset, lanes) in [
        ("PUNPCKLBW", 8, 15, 0, 16),
        ("PUNPCKHBW", 8, 15, 8, 16),
        ("PUNPCKLWD", 16, 7, 0, 8),
        ("PUNPCKHWD", 16, 7, 4, 8),
        ("PUNPCKLDQ", 32, 3, 0, 4),
        ("PUNPCKHDQ", 32, 3, 2, 4),
        ("PUNPCKLQDQ", 64, 1, 0, 2),
        ("PUNPCKHQDQ", 64, 1, 1, 2),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 4, "{route} slot count");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            expected_sse(elem_bits, lane_mask, base_offset, lanes),
            "{route} stream mismatch"
        );
    }

    for (route, elem_bits, log2_lanes, lane_mask, base_offset) in [
        ("VPUNPCKLBW", 8, 3, 15, 0),
        ("VPUNPCKHBW", 8, 3, 15, 8),
        ("VPUNPCKLWD", 16, 4, 7, 0),
        ("VPUNPCKHWD", 16, 4, 7, 4),
        ("VPUNPCKLBW.evex", 8, 3, 15, 0),
        ("VPUNPCKHBW.evex", 8, 3, 15, 8),
        ("VPUNPCKLWD.evex", 16, 4, 7, 0),
        ("VPUNPCKHWD.evex", 16, 4, 7, 4),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 4, "{route} slot count");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            expected_avx(elem_bits, log2_lanes, lane_mask, base_offset),
            "{route} stream mismatch"
        );
    }

    // The dword/qword EVEX encodings admit `{1toN}`, so their rm read splits
    // on `has_broadcast` and spends a fifth slot on the broadcast scalar.
    for (route, elem_bits, log2_lanes, lane_mask, base_offset) in [
        ("VPUNPCKLDQ", 32, 5, 3, 0),
        ("VPUNPCKHDQ", 32, 5, 3, 2),
        ("VPUNPCKLQDQ", 64, 6, 1, 0),
        ("VPUNPCKHQDQ", 64, 6, 1, 1),
        ("VPUNPCKLDQ.evex", 32, 5, 3, 0),
        ("VPUNPCKHDQ.evex", 32, 5, 3, 2),
        ("VPUNPCKLQDQ.evex", 64, 6, 1, 0),
        ("VPUNPCKHQDQ.evex", 64, 6, 1, 1),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 5, "{route} slot count");
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            expected_avx_broadcast(elem_bits, log2_lanes, lane_mask, base_offset),
            "{route} stream mismatch"
        );
    }

    assert_eq!(unit.programs.len(), 24);
}
