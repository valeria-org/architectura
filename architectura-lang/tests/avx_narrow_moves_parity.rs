//! Exact parity for the explicit AVX-512 narrowing move families.
//!
//! The expected streams mirror `vpmov_narrow!` and `vpmov_narrow_sat!` in
//! `archsem-x86/src/programs.rs`, including the memory/register split,
//! mask-zeroing merge, per-lane truncation/clamping, and conditional stores.
//! A register destination only runs the per-lane mask merge when the encoding
//! carries a write mask; unmasked, every narrowed lane is taken as is.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, CmpOp};

mod common;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak(expr: ImmExprRef<'static>) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(expr))
}

fn lit(value: i64) -> ImmExprRef<'static> {
    ImmExprRef::Lit(value)
}

fn operand_width(op: u8) -> ImmExprRef<'static> {
    ImmExprRef::OperandWidth(op)
}

fn lane_count(log2_src: i64) -> ImmExprRef<'static> {
    ImmExprRef::Shr(leak(operand_width(1)), leak(lit(log2_src)))
}

fn lane_offset(bytes: i64) -> ImmExprRef<'static> {
    ImmExprRef::Mul(leak(ImmExprRef::Lane), leak(lit(bytes)))
}

fn expected_trunc(src_eb: i64, dst_eb: i64, log2_src: i64, dst_bytes: i64) -> String {
    let count = lane_count(log2_src);
    let memory_body = [
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 4,
            op: BinOp::LShr,
            a: 2,
            b: 3,
            w: lit(64),
        },
        MicroOpRef::Trunc {
            dst: 5,
            a: 4,
            w: lit(1),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::Const {
            dst: 7,
            val: lane_offset(dst_bytes),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::Add,
            a: 0,
            b: 7,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::StoreCond {
            addr: 8,
            src: 6,
            cond: 5,
        },
    ];
    let memory = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ReadWriteMask { dst: 2, w: lit(64) },
        MicroOpRef::Unroll {
            count,
            body: &memory_body,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    // The register destination is rebuilt in a zeroed full-width accumulator
    // (slot 9), so the bits above the narrowed lanes are cleared. Under a write
    // mask each lane selects the narrowed element or its `{z}`/merge fallback.
    let zeroing_body = [
        MicroOpRef::VExtract {
            dst: 2,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::LShr,
            a: 5,
            b: 6,
            w: lit(64),
        },
        MicroOpRef::Trunc {
            dst: 8,
            a: 7,
            w: lit(1),
        },
        MicroOpRef::Select {
            dst: 11,
            cond: 8,
            a: 2,
            b: 10,
        },
        MicroOpRef::VInsert {
            dst: 9,
            vec: 9,
            elem: 11,
            lane: ImmExprRef::Lane,
        },
    ];
    let merging_body = [
        MicroOpRef::VExtract {
            dst: 2,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 7,
            op: BinOp::LShr,
            a: 5,
            b: 6,
            w: lit(64),
        },
        MicroOpRef::Trunc {
            dst: 8,
            a: 7,
            w: lit(1),
        },
        MicroOpRef::VExtract {
            dst: 10,
            vec: 4,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::Select {
            dst: 11,
            cond: 8,
            a: 2,
            b: 10,
        },
        MicroOpRef::VInsert {
            dst: 9,
            vec: 9,
            elem: 11,
            lane: ImmExprRef::Lane,
        },
    ];
    let zeroing = [
        MicroOpRef::Const {
            dst: 10,
            val: lit(0),
            w: lit(dst_eb),
        },
        MicroOpRef::Unroll {
            count,
            body: &zeroing_body,
        },
    ];
    let merging = [
        MicroOpRef::ReadOp {
            dst: 4,
            op: 0,
            w: operand_width(0),
        },
        MicroOpRef::Unroll {
            count,
            body: &merging_body,
        },
    ];
    let masked = [
        MicroOpRef::ReadWriteMask { dst: 5, w: lit(64) },
        MicroOpRef::Const {
            dst: 9,
            val: lit(0),
            w: operand_width(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: &zeroing,
            els: &merging,
        },
        MicroOpRef::WriteOp { op: 0, src: 9 },
    ];
    let unmasked_body = [
        MicroOpRef::VExtract {
            dst: 12,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::VInsert {
            dst: 9,
            vec: 9,
            elem: 12,
            lane: ImmExprRef::Lane,
        },
    ];
    let unmasked = [
        MicroOpRef::Const {
            dst: 9,
            val: lit(0),
            w: operand_width(0),
        },
        MicroOpRef::Unroll {
            count,
            body: &unmasked_body,
        },
        MicroOpRef::WriteOp { op: 0, src: 9 },
    ];
    let register = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasWriteMask,
            then: &masked,
            els: &unmasked,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: operand_width(1),
        },
        // One packed `VecResize`, where this used to be a per-lane
        // extract/truncate/insert unroll.
        MicroOpRef::VecResize {
            dst: 1,
            a: 0,
            from: lit(src_eb),
            to: lit(dst_eb),
            lanes: count,
            signed: false,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(0),
            then: &memory,
            els: &register,
        },
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(13, &ops)))
}

fn expected_sat(
    src_eb: i64,
    dst_eb: i64,
    log2_src: i64,
    dst_bytes: i64,
    hi: i64,
    lo: i64,
    unsigned_src: bool,
) -> String {
    let (hi_cmp, lo_cmp) = if unsigned_src {
        (CmpOp::UGt, CmpOp::ULt)
    } else {
        (CmpOp::SGt, CmpOp::SLt)
    };
    let count = lane_count(log2_src);
    let body = [
        MicroOpRef::VExtract {
            dst: 4,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: lit(src_eb),
        },
        MicroOpRef::Cmp {
            dst: 5,
            op: hi_cmp,
            a: 4,
            b: 2,
        },
        MicroOpRef::Select {
            dst: 6,
            cond: 5,
            a: 2,
            b: 4,
        },
        MicroOpRef::Cmp {
            dst: 5,
            op: lo_cmp,
            a: 6,
            b: 3,
        },
        MicroOpRef::Select {
            dst: 7,
            cond: 5,
            a: 3,
            b: 6,
        },
        MicroOpRef::Trunc {
            dst: 8,
            a: 7,
            w: lit(dst_eb),
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 8,
            lane: ImmExprRef::Lane,
        },
    ];
    let memory_body = [
        MicroOpRef::Const {
            dst: 5,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 6,
            op: BinOp::LShr,
            a: 4,
            b: 5,
            w: lit(64),
        },
        MicroOpRef::Trunc {
            dst: 7,
            a: 6,
            w: lit(1),
        },
        MicroOpRef::VExtract {
            dst: 2,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lane_offset(dst_bytes),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: BinOp::Add,
            a: 0,
            b: 3,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::StoreCond {
            addr: 8,
            src: 2,
            cond: 7,
        },
    ];
    let memory = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ReadWriteMask { dst: 4, w: lit(64) },
        MicroOpRef::Unroll {
            count,
            body: &memory_body,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    // The saturated lanes already sit in a zeroed full-width result (slot 1).
    // Only a write-masked encoding rewrites each lane as the saturated element
    // or its `{z}`/merge fallback; unmasked, the result is written as is.
    let zeroing_body = [
        MicroOpRef::VExtract {
            dst: 8,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::LShr,
            a: 9,
            b: 10,
            w: lit(64),
        },
        MicroOpRef::Trunc {
            dst: 12,
            a: 11,
            w: lit(1),
        },
        MicroOpRef::Select {
            dst: 14,
            cond: 12,
            a: 8,
            b: 13,
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 14,
            lane: ImmExprRef::Lane,
        },
    ];
    let merging_body = [
        MicroOpRef::VExtract {
            dst: 8,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: BinOp::LShr,
            a: 9,
            b: 10,
            w: lit(64),
        },
        MicroOpRef::Trunc {
            dst: 12,
            a: 11,
            w: lit(1),
        },
        MicroOpRef::VExtract {
            dst: 13,
            vec: 15,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::Select {
            dst: 14,
            cond: 12,
            a: 8,
            b: 13,
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 14,
            lane: ImmExprRef::Lane,
        },
    ];
    let zeroing = [
        MicroOpRef::Const {
            dst: 13,
            val: lit(0),
            w: lit(dst_eb),
        },
        MicroOpRef::Unroll {
            count,
            body: &zeroing_body,
        },
    ];
    let merging = [
        MicroOpRef::ReadOp {
            dst: 15,
            op: 0,
            w: operand_width(0),
        },
        MicroOpRef::Unroll {
            count,
            body: &merging_body,
        },
    ];
    let masked = [
        MicroOpRef::ReadWriteMask { dst: 9, w: lit(64) },
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: &zeroing,
            els: &merging,
        },
    ];
    let register = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasWriteMask,
            then: &masked,
            els: &[],
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: operand_width(1),
        },
        MicroOpRef::Const {
            dst: 1,
            val: lit(0),
            w: operand_width(0),
        },
        MicroOpRef::Const {
            dst: 2,
            val: lit(hi),
            w: lit(src_eb),
        },
        MicroOpRef::Const {
            dst: 3,
            val: lit(lo),
            w: lit(src_eb),
        },
        MicroOpRef::Unroll { count, body: &body },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(0),
            then: &memory,
            els: &register,
        },
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(16, &ops)))
}

fn assert_route(
    unit: &architectura_lang::CompiledUnit,
    route: &str,
    slots: u16,
    op_count: usize,
    expected: String,
) {
    let program = unit
        .programs
        .iter()
        .find(|program| program.route == route)
        .unwrap_or_else(|| panic!("{route} present"));
    assert_eq!(program.program.slot_count(), slots, "{route} slot count");
    assert_eq!(
        program.program.ops().len(),
        op_count,
        "{route} top-level op count"
    );
    assert_eq!(
        format!("{}", display_sem_program(&program.program.as_program())),
        expected,
        "{route} stream mismatch"
    );
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let path = repo_root().join("architectura/semantics/x86/avx_narrow_moves.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_narrow_moves.asem");
    let loader = architectura_lang::FileLoader::new("avx_narrow_moves.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("avx_narrow_moves.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("avx_narrow_moves.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn every_route_matches_the_handwritten_narrowing_stream() {
    let path = repo_root().join("architectura/semantics/x86/avx_narrow_moves.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_narrow_moves.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, src_eb, dst_eb, log2_src, dst_bytes) in [
        ("VPMOVWB", 16, 8, 4, 1),
        ("VPMOVDW", 32, 16, 5, 2),
        ("VPMOVQD", 64, 32, 6, 4),
        ("VPMOVDB", 32, 8, 5, 1),
        ("VPMOVQW", 64, 16, 6, 2),
        ("VPMOVQB", 64, 8, 6, 1),
    ] {
        // Three ops, down from four: the lane unroll is one packed resize.
        assert_route(
            &unit,
            route,
            13,
            3,
            expected_trunc(src_eb, dst_eb, log2_src, dst_bytes),
        );
    }

    for (route, src_eb, dst_eb, log2_src, dst_bytes, hi, lo, unsigned_src) in [
        ("VPMOVSWB", 16, 8, 4, 1, 127, -128, false),
        ("VPMOVSDW", 32, 16, 5, 2, 32767, -32768, false),
        ("VPMOVSQD", 64, 32, 6, 4, 2147483647, -2147483648, false),
        ("VPMOVSDB", 32, 8, 5, 1, 127, -128, false),
        ("VPMOVSQW", 64, 16, 6, 2, 32767, -32768, false),
        ("VPMOVSQB", 64, 8, 6, 1, 127, -128, false),
        ("VPMOVUSWB", 16, 8, 4, 1, 255, 0, true),
        ("VPMOVUSDW", 32, 16, 5, 2, 65535, 0, true),
        ("VPMOVUSQD", 64, 32, 6, 4, 4294967295, 0, true),
        ("VPMOVUSDB", 32, 8, 5, 1, 255, 0, true),
        ("VPMOVUSQW", 64, 16, 6, 2, 65535, 0, true),
        ("VPMOVUSQB", 64, 8, 6, 1, 255, 0, true),
    ] {
        assert_route(
            &unit,
            route,
            16,
            6,
            expected_sat(src_eb, dst_eb, log2_src, dst_bytes, hi, lo, unsigned_src),
        );
    }

    assert_eq!(unit.programs.len(), 18);
}
