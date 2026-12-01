//! Exact parity for the explicit AVX-512 narrowing move families.
//!
//! The expected streams mirror `vpmov_narrow!` and `vpmov_narrow_sat!` in
//! `archsem-x86/src/programs.rs`, including the memory/register split,
//! mask-zeroing merge, per-lane truncation/clamping, and conditional stores.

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
    let mask_zero = [MicroOpRef::Const {
        dst: 9,
        val: lit(0),
        w: lit(dst_eb),
    }];
    let mask_merge = [MicroOpRef::VExtract {
        dst: 9,
        vec: 4,
        lane: ImmExprRef::Lane,
        elem_bits: lit(dst_eb),
    }];
    let register_body = [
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
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: &mask_zero,
            els: &mask_merge,
        },
        MicroOpRef::Select {
            dst: 10,
            cond: 8,
            a: 2,
            b: 9,
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 10,
            lane: ImmExprRef::Lane,
        },
    ];
    let register = [
        MicroOpRef::ReadOp {
            dst: 4,
            op: 0,
            w: operand_width(0),
        },
        MicroOpRef::ReadWriteMask { dst: 5, w: lit(64) },
        MicroOpRef::Unroll {
            count,
            body: &register_body,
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
    format!("{}", display_sem_program(&SemProgramRef::new(11, &ops)))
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
            dst: 2,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: lit(src_eb),
        },
        MicroOpRef::Cmp {
            dst: 3,
            op: hi_cmp,
            a: 2,
            b: 6,
        },
        MicroOpRef::Select {
            dst: 4,
            cond: 3,
            a: 6,
            b: 2,
        },
        MicroOpRef::Cmp {
            dst: 3,
            op: lo_cmp,
            a: 4,
            b: 7,
        },
        MicroOpRef::Select {
            dst: 5,
            cond: 3,
            a: 7,
            b: 4,
        },
        MicroOpRef::Trunc {
            dst: 8,
            a: 5,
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
    let mask_zero = [MicroOpRef::Const {
        dst: 14,
        val: lit(0),
        w: lit(dst_eb),
    }];
    let mask_merge = [MicroOpRef::VExtract {
        dst: 14,
        vec: 9,
        lane: ImmExprRef::Lane,
        elem_bits: lit(dst_eb),
    }];
    let register_body = [
        MicroOpRef::VExtract {
            dst: 8,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: lit(dst_eb),
        },
        MicroOpRef::Const {
            dst: 11,
            val: ImmExprRef::Lane,
            w: lit(64),
        },
        MicroOpRef::BinOp {
            dst: 12,
            op: BinOp::LShr,
            a: 10,
            b: 11,
            w: lit(64),
        },
        MicroOpRef::Trunc {
            dst: 13,
            a: 12,
            w: lit(1),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: &mask_zero,
            els: &mask_merge,
        },
        MicroOpRef::Select {
            dst: 15,
            cond: 13,
            a: 8,
            b: 14,
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 15,
            lane: ImmExprRef::Lane,
        },
    ];
    let register = [
        MicroOpRef::ReadOp {
            dst: 9,
            op: 0,
            w: operand_width(0),
        },
        MicroOpRef::ReadWriteMask {
            dst: 10,
            w: lit(64),
        },
        MicroOpRef::Unroll {
            count,
            body: &register_body,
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
            dst: 6,
            val: lit(hi),
            w: lit(src_eb),
        },
        MicroOpRef::Const {
            dst: 7,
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
    unit: &archsem_lang::CompiledUnit,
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
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_narrow_moves.asem"))
        .expect("read avx_narrow_moves.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/avx_narrow_moves_programs.rs"),
    )
    .expect("read avx_narrow_moves_programs.rs");
    let generated = archsem_lang::compile_to_rust("avx_narrow_moves.asem", &source)
        .unwrap_or_else(|d| panic!("avx_narrow_moves.asem must compile:\n{}", d.render()));
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn every_route_matches_the_handwritten_narrowing_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_narrow_moves.asem"))
        .expect("read avx_narrow_moves.asem");
    let unit = archsem_lang::compile("avx_narrow_moves.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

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
            11,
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
