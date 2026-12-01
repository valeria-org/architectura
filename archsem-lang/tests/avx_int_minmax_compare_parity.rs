//! Exact parity for the AVX integer min/max and compare-mask family.
//!
//! These routes reproduce the `avx_minmax!` and `avx_cmp_mask!` streams from
//! `archsem-x86/src/programs.rs`: a full-width first-source read, the
//! broadcast-or-full second-source branch, a zeroed vector accumulator,
//! lane-by-lane extraction/compare/selection or compare/sign-extension, a
//! masked writeback, and fallthrough. The compare routes wrap that vector
//! stream in an `operand_width(0) >= 128` branch whose else arm is the EVEX
//! compare-into-mask (`k` destination) stream.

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
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let log2 = Box::leak(Box::new(ImmExprRef::Lit(log2_lanes)));
    ImmExprRef::Shr(width, log2)
}

fn source_select(elem_bits: i64, log2_lanes: i64) -> MicroOpRef<'static> {
    let then_body = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
    ]));
    let else_body = Box::leak(Box::new([MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }]));
    MicroOpRef::StaticIf {
        pred: BuildPred::HasBroadcast,
        then: then_body,
        els: else_body,
    }
}

fn expected_minmax(op: BinOp, elem_bits: i64, log2_lanes: i64) -> String {
    let source = source_select(elem_bits, log2_lanes);
    let ops = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        source,
        // One packed min/max, where this used to be a per-lane
        // extract/extract/cmp/select/insert unroll.
        MicroOpRef::VecBinOp {
            dst: 2,
            op,
            a: 0,
            b: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]));
    format!("{}", display_sem_program(&SemProgramRef::new(7, ops)))
}

fn expected_compare(cmp: CmpOp, elem_bits: i64, log2_lanes: i64) -> String {
    let source = source_select(elem_bits, log2_lanes);
    let body = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 5,
            op: cmp,
            a: 3,
            b: 4,
        },
        MicroOpRef::Sext {
            dst: 6,
            a: 5,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 6,
            lane: ImmExprRef::Lane,
        },
    ]));
    let vector_arm = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        source,
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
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
    ];

    // The EVEX compare-into-mask arm (`k` destination): lanes are sized by
    // the source vector, each lane's predicate becomes one bit of a 64-bit
    // accumulator, and the result is ANDed with the write mask before the
    // write.
    let source_width = ImmExprRef::OperandWidth(1);
    let log2 = ImmExprRef::Lit(log2_lanes);
    let source_lanes = || ImmExprRef::Shr(&source_width, &log2);
    let broadcast_arm = [
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: source_lanes(),
        },
    ];
    let full_arm = [MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(1),
    }];
    let mask_body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 7,
            op: cmp,
            a: 3,
            b: 4,
        },
        MicroOpRef::Zext {
            dst: 8,
            a: 7,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 9,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 10,
            op: BinOp::Shl,
            a: 8,
            b: 9,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::Or,
            a: 2,
            b: 10,
            w: ImmExprRef::Lit(64),
        },
    ];
    let mask_arm = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &broadcast_arm,
            els: &full_arm,
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Unroll {
            count: source_lanes(),
            body: &mask_body,
        },
        MicroOpRef::ReadWriteMask {
            dst: 11,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: BinOp::And,
            a: 2,
            b: 11,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
    ];
    let ops = [
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandWidthGe { op: 0, n: 128 },
            then: &vector_arm,
            els: &mask_arm,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(12, &ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_int_minmax_compare.asem"))
        .expect("read avx_int_minmax_compare.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx_int_minmax_compare_programs.rs"),
    )
    .expect("read avx_int_minmax_compare_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_int_minmax_compare.asem", &source)
        .unwrap_or_else(|d| panic!("avx_int_minmax_compare.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated AVX integer min/max/compare module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn every_route_preserves_its_exact_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_int_minmax_compare.asem"))
        .expect("read avx_int_minmax_compare.asem");
    let unit = archsem_lang::compile("avx_int_minmax_compare.asem", &source).unwrap_or_else(|d| {
        panic!(
            "avx_int_minmax_compare.asem must compile and verify:\n{}",
            d.render()
        )
    });

    for (route, cmp, elem_bits, log2_lanes) in [
        ("VPMAXSB", BinOp::SMax, 8, 3),
        ("VPMAXSW", BinOp::SMax, 16, 4),
        ("VPMAXSD", BinOp::SMax, 32, 5),
        ("VPMAXSQ", BinOp::SMax, 64, 6),
        ("VPMINSB", BinOp::SMin, 8, 3),
        ("VPMINSW", BinOp::SMin, 16, 4),
        ("VPMINSD", BinOp::SMin, 32, 5),
        ("VPMINSQ", BinOp::SMin, 64, 6),
        ("VPMAXUB", BinOp::UMax, 8, 3),
        ("VPMAXUW", BinOp::UMax, 16, 4),
        ("VPMAXUD", BinOp::UMax, 32, 5),
        ("VPMAXUQ", BinOp::UMax, 64, 6),
        ("VPMINUB", BinOp::UMin, 8, 3),
        ("VPMINUW", BinOp::UMin, 16, 4),
        ("VPMINUD", BinOp::UMin, 32, 5),
        ("VPMINUQ", BinOp::UMin, 64, 6),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 7, "{route} n_slots");
        // Five, down from six: the lane unroll is now a single packed op.
        assert_eq!(program.program.ops().len(), 5, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_minmax(cmp, elem_bits, log2_lanes),
            "{route} differs from the exact avx_minmax! stream"
        );
    }

    for (route, elem_bits, log2_lanes) in [
        ("VPCMPEQB", 8, 3),
        ("VPCMPEQW", 16, 4),
        ("VPCMPEQD", 32, 5),
        ("VPCMPEQQ", 64, 6),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 12, "{route} n_slots");
        assert_eq!(program.program.ops().len(), 2, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_compare(CmpOp::Eq, elem_bits, log2_lanes),
            "{route} differs from the exact avx_cmp_mask! stream"
        );
    }

    for (route, elem_bits, log2_lanes) in [
        ("VPCMPGTB", 8, 3),
        ("VPCMPGTW", 16, 4),
        ("VPCMPGTD", 32, 5),
        ("VPCMPGTQ", 64, 6),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 12, "{route} n_slots");
        assert_eq!(program.program.ops().len(), 2, "{route} op count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_compare(CmpOp::SGt, elem_bits, log2_lanes),
            "{route} differs from the exact avx_cmp_mask! stream"
        );
    }

    assert_eq!(unit.programs.len(), 24);
}
