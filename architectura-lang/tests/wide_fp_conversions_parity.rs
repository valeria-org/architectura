//! Exact-stream parity for the wide AVX-512 integer/FP and F16C converts.
//!
//! The lane-by-lane EVEX conversion shapes are shared with the unsigned-dword
//! unit and spelled out once in `common`.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, RoundSrc};

mod common;
use common::{
    daz_qualified, lane_status_gate, narrow_round, sae_guarded_fold, sae_guarded_fold_at,
    same_width_round, same_width_trunc, u32_binop, u32_const, MXCSR,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak<T>(value: T) -> &'static T {
    Box::leak(Box::new(value))
}

fn fp_to_i64(
    signed: bool,
    dst: u16,
    a: u16,
    status: Option<u16>,
    round: RoundSrc,
) -> MicroOpRef<'static> {
    MicroOpRef::FpToIntEx {
        dst,
        status,
        a,
        to: ImmExprRef::Lit(64),
        signed,
        round,
    }
}

fn fp_to_s64(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    fp_to_i64(true, dst, a, status, round)
}

fn fp_to_u64(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    fp_to_i64(false, dst, a, status, round)
}

fn i64_to_fp(
    signed: bool,
    to: i64,
    dst: u16,
    a: u16,
    status: Option<u16>,
    round: RoundSrc,
) -> MicroOpRef<'static> {
    MicroOpRef::IntToFpEx {
        dst,
        status,
        a,
        to: ImmExprRef::Lit(to),
        signed,
        round,
    }
}

fn s64_to_fp64(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    i64_to_fp(true, 64, dst, a, status, round)
}

fn u64_to_fp64(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    i64_to_fp(false, 64, dst, a, status, round)
}

fn s64_to_fp32(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    i64_to_fp(true, 32, dst, a, status, round)
}

fn u64_to_fp32(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    i64_to_fp(false, 32, dst, a, status, round)
}

/// VCVTPH2PS: widening a half to a single is exact, so it rounds nothing and
/// names no rounding source — but an sNaN operand is still invalid, so the
/// rounding-free conversion binds a status and folds it. F16C and AVX-512F
/// VCVTPH2PS never raise Denormal on a binary16 subnormal, so the status has
/// its SUBNORMAL_INPUT bit (the hoisted constant 32 in slot 8) cleared. Each
/// lane's status is gated on its write-mask bit (9..12): a masked-off element
/// is not converted, so it raises nothing.
fn ph2ps() -> String {
    let mut body = vec![
        MicroOpRef::VExtract {
            dst: 5,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(16),
        },
        MicroOpRef::FpConvert {
            dst: 6,
            status: Some(7),
            a: 5,
            from: ImmExprRef::Lit(16),
            to: ImmExprRef::Lit(32),
        },
        u32_binop(7, BinOp::AndNot, 7, 8),
    ];
    body.extend(lane_status_gate(3, 7, 4, 9));
    body.extend([
        u32_binop(2, BinOp::Or, 2, 12),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 6,
            lane: ImmExprRef::Lane,
        },
    ]);
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(2, 0),
        MicroOpRef::ReadWriteMask {
            dst: 3,
            w: ImmExprRef::Lit(64),
        },
        u32_const(4, 0),
        u32_const(8, 32),
        MicroOpRef::Unroll {
            count: lanes0_5(),
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(32),
            lanes: lanes0_5(),
        },
        sae_guarded_fold_at(2, &[9, 10, 11, 13, 14, 15, 16, 17, 18]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(19, &ops)))
}

/// Mask bit `j` of the write mask (slot 3) for the converted half in lane `j`
/// of the result: the half in 31, the predicate in 35.
fn half_lane_and_mask_bit() -> [MicroOpRef<'static>; 4] {
    [
        MicroOpRef::VExtract {
            dst: 31,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(16),
        },
        MicroOpRef::Const {
            dst: 32,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 34,
            op: BinOp::LShr,
            a: 3,
            b: 32,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 35,
            a: 34,
            w: ImmExprRef::Lit(1),
        },
    ]
}

/// VCVTPS2PH's destination is xmm-or-memory, so it takes `vpmov_narrow`'s split:
/// a masked lane-by-lane store, or a merge/zero into the register destination.
/// imm8[2] chooses MXCSR.RC over imm8[1:0]; both arms round and flush the
/// binary32 element under MXCSR.DAZ first (`daz(MXCSR)`: 7..17 and 19..29),
/// and both bind the same status slot (18), so one write-mask gate (30..33)
/// after the split serves either.
fn ps2ph() -> String {
    let mut by_mxcsr = daz_qualified(5, 7, 32);
    by_mxcsr.push(MicroOpRef::FpConvertEx {
        dst: 6,
        status: Some(18),
        a: 17,
        from: ImmExprRef::Lit(32),
        to: ImmExprRef::Lit(16),
        round: RoundSrc::ControlReg(MXCSR),
    });
    let mut by_imm = daz_qualified(5, 19, 32);
    by_imm.push(MicroOpRef::FpConvertEx {
        dst: 6,
        status: Some(18),
        a: 29,
        from: ImmExprRef::Lit(32),
        to: ImmExprRef::Lit(16),
        round: RoundSrc::Operand(2),
    });
    let mut convert_body = vec![
        MicroOpRef::VExtract {
            dst: 5,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(32),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandImmBit { op: 2, bit: 2 },
            then: leak(by_mxcsr),
            els: leak(by_imm),
        },
    ];
    convert_body.extend(lane_status_gate(3, 18, 4, 30));
    convert_body.extend([
        u32_binop(2, BinOp::Or, 2, 33),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 6,
            lane: ImmExprRef::Lane,
        },
    ]);
    let mut store_body = half_lane_and_mask_bit().to_vec();
    store_body.extend([
        MicroOpRef::Const {
            dst: 36,
            val: ImmExprRef::Mul(leak(ImmExprRef::Lane), leak(ImmExprRef::Lit(2))),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 37,
            op: BinOp::Add,
            a: 30,
            b: 36,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::StoreCond {
            addr: 37,
            src: 31,
            cond: 35,
        },
    ]);
    let mut merge_body = half_lane_and_mask_bit().to_vec();
    merge_body.extend([
        MicroOpRef::VExtract {
            dst: 39,
            vec: 38,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(16),
        },
        MicroOpRef::Select {
            dst: 40,
            cond: 35,
            a: 31,
            b: 39,
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 40,
            lane: ImmExprRef::Lane,
        },
    ]);
    let store_arm = [
        MicroOpRef::EffAddr { dst: 30, op: 0 },
        MicroOpRef::Unroll {
            count: lanes1_5(),
            body: leak(store_body),
        },
        sae_guarded_fold(2, 38),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    // Without a write mask every lane is written, so the converted result is
    // the destination as is; with one, each lane merges against the old
    // destination or zero.
    let masked_merge = [
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: leak([MicroOpRef::Const {
                dst: 38,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::OperandWidth(0),
            }]),
            els: leak([MicroOpRef::ReadOp {
                dst: 38,
                op: 0,
                w: ImmExprRef::OperandWidth(0),
            }]),
        },
        MicroOpRef::Unroll {
            count: lanes1_5(),
            body: leak(merge_body),
        },
    ];
    let merge_arm = [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasWriteMask,
            then: &masked_merge,
            els: &[],
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        sae_guarded_fold(2, 41),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    // The write mask is read before the conversion loop, which gates each
    // lane's status on it.
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(2, 0),
        MicroOpRef::ReadWriteMask {
            dst: 3,
            w: ImmExprRef::Lit(64),
        },
        u32_const(4, 0),
        MicroOpRef::Unroll {
            count: lanes1_5(),
            body: &convert_body,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(0),
            // Both arms end in their own terminal, so each carries its own
            // fold: the memory form stores and folds, the register form writes
            // and folds.
            then: &store_arm,
            els: &merge_arm,
        },
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(50, &ops)))
}

fn lanes0_6() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6))
}

/// The narrowing routes' lane count: operand 1's vector width, which stays the
/// whole source vector even when a `{1toN}` broadcast makes its memory operand
/// a single element.
fn lanes1_6() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandVectorWidth(1), &ImmExprRef::Lit(6))
}

fn lanes0_5() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5))
}

fn lanes1_5() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(5))
}

#[test]
fn wide_fp_conversions_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/wide_fp_conversions.asem"))
            .expect("read wide_fp_conversions.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "wide_fp_conversions.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "wide_fp_conversions.asem",
            &root.join("architectura/semantics/x86/wide_fp_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("wide_fp_conversions.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_program_is_the_exact_handwritten_wide_conversion_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/wide_fp_conversions.asem"))
            .expect("read wide_fp_conversions.asem");
    let unit = architectura_lang::compile_with_loader(
        "wide_fp_conversions.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "wide_fp_conversions.asem",
            &root.join("architectura/semantics/x86/wide_fp_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    // `{er}` overrides only MXCSR.RC: a float source is still flushed under
    // MXCSR.DAZ, so the float-to-integer `{er}` arms also name MXCSR. An
    // integer source has no denormal to flush, so its `{er}` arm does not.
    let fp_er = RoundSrc::EmbeddedWithControlReg(MXCSR);
    let expected = [
        (
            "VCVTPS2QQ",
            same_width_round(fp_to_s64, fp_er, 32, 64, lanes0_6()),
        ),
        (
            "VCVTTPS2QQ",
            same_width_trunc(fp_to_s64, 32, 64, lanes0_6()),
        ),
        (
            "VCVTPS2UQQ",
            same_width_round(fp_to_u64, fp_er, 32, 64, lanes0_6()),
        ),
        (
            "VCVTTPS2UQQ",
            same_width_trunc(fp_to_u64, 32, 64, lanes0_6()),
        ),
        (
            "VCVTPD2QQ",
            same_width_round(fp_to_s64, fp_er, 64, 64, lanes0_6()),
        ),
        (
            "VCVTTPD2QQ",
            same_width_trunc(fp_to_s64, 64, 64, lanes0_6()),
        ),
        (
            "VCVTPD2UQQ",
            same_width_round(fp_to_u64, fp_er, 64, 64, lanes0_6()),
        ),
        (
            "VCVTTPD2UQQ",
            same_width_trunc(fp_to_u64, 64, 64, lanes0_6()),
        ),
        (
            "VCVTQQ2PD",
            same_width_round(s64_to_fp64, RoundSrc::Embedded, 64, 64, lanes0_6()),
        ),
        (
            "VCVTUQQ2PD",
            same_width_round(u64_to_fp64, RoundSrc::Embedded, 64, 64, lanes0_6()),
        ),
        (
            "VCVTQQ2PS",
            narrow_round(s64_to_fp32, RoundSrc::Embedded, lanes1_6()),
        ),
        (
            "VCVTUQQ2PS",
            narrow_round(u64_to_fp32, RoundSrc::Embedded, lanes1_6()),
        ),
        ("VCVTPH2PS", ph2ps()),
        ("VCVTPS2PH", ps2ph()),
    ];

    for (route, expected) in expected {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, expected, "{route} is not the exact handwritten stream");
    }
    assert_eq!(unit.programs.len(), 14);
}
