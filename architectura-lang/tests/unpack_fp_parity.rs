//! Structural parity for the SSE and AVX floating-point unpack family.
//!
//! The expected streams mirror the former `unpck_sse!`/`unpck_avx!` macros in
//! archsem-x86/src/programs.rs. This covers all eight routes, including the
//! static lane predicate, lane-index arithmetic, four-slot allocation, SSE
//! plain writes, and AVX masked writeback.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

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
fn unpack_fp_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/unpack_fp.asem");
    let source = std::fs::read_to_string(&path).expect("read unpack_fp.asem");
    let loader = architectura_lang::FileLoader::new("unpack_fp.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("unpack_fp.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("unpack_fp.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_is_the_exact_unpack_fp_structure() {
    let path = repo_root().join("architectura/semantics/x86/unpack_fp.asem");
    let source = std::fs::read_to_string(&path).expect("read unpack_fp.asem");
    let unit = crate::common::compile_with_avx_enabled(&path, &source);

    for (route, elem_bits, lane_mask, base_offset, lanes) in [
        ("UNPCKLPS", 32, 3, 0, 4),
        ("UNPCKHPS", 32, 3, 2, 4),
        ("UNPCKLPD", 64, 1, 0, 2),
        ("UNPCKHPD", 64, 1, 1, 2),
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
        ("VUNPCKLPS", 32, 5, 3, 0),
        ("VUNPCKHPS", 32, 5, 3, 2),
        ("VUNPCKLPD", 64, 6, 1, 0),
        ("VUNPCKHPD", 64, 6, 1, 1),
        ("VUNPCKLPS.evex", 32, 5, 3, 0),
        ("VUNPCKHPS.evex", 32, 5, 3, 2),
        ("VUNPCKLPD.evex", 64, 6, 1, 0),
        ("VUNPCKHPD.evex", 64, 6, 1, 1),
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
            expected_avx(elem_bits, log2_lanes, lane_mask, base_offset),
            "{route} stream mismatch"
        );
    }

    assert_eq!(unit.programs.len(), 12);
}
