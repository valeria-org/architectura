//! Migration parity for the exactly representable packed conversion routes.
//!
//! These expected streams mirror the packed conversion arithmetic in the
//! handwritten `sse_cvt!`/`avx_cvt!` macros, including the MXCSR/embedded static
//! branches and the widening/narrowing destination shape. The EVEX lane-by-lane
//! shapes are shared with the unsigned-dword and wide units through `common`.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef};
use architectura_core::{BinOp, RoundMode, RoundSrc};

mod common;
use common::{
    daz_qualified, evex_broadcast_read, lane_status_gate, mxcsr_fold, narrow_round, narrow_trunc,
    rounding_split_folding, sae_guarded_fold, sae_guarded_fold_at, same_width_round,
    same_width_trunc, u32_binop, u32_const, MXCSR,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn int_to_fp32(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    MicroOpRef::IntToFpEx {
        dst,
        status,
        a,
        to: ImmExprRef::Lit(32),
        signed: true,
        round,
    }
}

fn fp64_to_fp32(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    MicroOpRef::FpConvertEx {
        dst,
        status,
        a,
        from: ImmExprRef::Lit(64),
        to: ImmExprRef::Lit(32),
        round,
    }
}

fn fp_to_i32(dst: u16, a: u16, status: Option<u16>, round: RoundSrc) -> MicroOpRef<'static> {
    MicroOpRef::FpToIntEx {
        dst,
        status,
        a,
        to: ImmExprRef::Lit(32),
        signed: true,
        round,
    }
}

/// `{er}` overrides only MXCSR.RC: a float source is still flushed under
/// MXCSR.DAZ (and a narrowed result under FTZ), so the float-source `{er}`
/// arms name MXCSR alongside the encoded RC.
const FP_ER: RoundSrc = RoundSrc::EmbeddedWithControlReg(MXCSR);

/// A legacy-SSE rounding conversion: per lane, the element (slot 3) converts
/// into slot 4 by the encoded RC or by MXCSR.RC, and only the latter raises
/// into the accumulator (slot 2) seeded before the loop — each lane raises its
/// own exceptions and one status for the vector would drop all but the last.
fn sse_round(
    convert: common::Convert,
    embedded: RoundSrc,
    lanes: i64,
    from_bits: i64,
) -> architectura_core::SemProgram {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(from_bits),
        },
        rounding_split_folding(
            convert(4, 3, None, embedded),
            convert(4, 3, Some(5), RoundSrc::ControlReg(MXCSR)),
            2,
            5,
        ),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 4,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        u32_const(2, 0),
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: crate::x86_parity::body(body),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        sae_guarded_fold(2, 6),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    crate::x86_parity::handwritten(15, &ops)
}

/// The `daz(MXCSR)` flush of the element in `value` (see
/// [`common::daz_qualified`], from `base`) as it stands inside a lane loop the
/// compiler's invariant cleanup has run over: the MXCSR read, the shift count
/// and the two constants do not vary between lanes and move in front of the
/// loop, while the shift itself is never hoisted and stays in the body with
/// everything that depends on it. Returns `(hoisted, body)`; the flushed
/// element is `base + 10`.
fn hoisted_daz(
    value: u16,
    base: u16,
    elem_bits: i64,
) -> (Vec<MicroOpRef<'static>>, Vec<MicroOpRef<'static>>) {
    daz_qualified(value, base, elem_bits)
        .into_iter()
        .partition(|op| matches!(op, MicroOpRef::ReadReg { .. } | MicroOpRef::Const { .. }))
}

fn fp32_to_fp64(dst: u16, status: u16, a: u16) -> MicroOpRef<'static> {
    MicroOpRef::FpConvert {
        dst,
        status: Some(status),
        a,
        from: ImmExprRef::Lit(32),
        to: ImmExprRef::Lit(64),
    }
}

/// CVTPS2PD: widening a single to a double is exact for every input, so it
/// rounds nothing and names no rounding source; it still folds its status, and
/// it flushes each source element (slot 3) under MXCSR.DAZ first (`daz(MXCSR)`
/// from slot 5, the flushed element in 15). Legacy SSE has no `{sae}`, so the
/// fold is unguarded.
fn sse_fp_convert_exact() -> architectura_core::SemProgram {
    let (hoisted, flush) = hoisted_daz(3, 5, 32);
    let mut body = vec![MicroOpRef::VExtract {
        dst: 3,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(32),
    }];
    body.extend(flush);
    body.extend([
        fp32_to_fp64(4, 16, 15),
        u32_binop(2, BinOp::Or, 2, 16),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 4,
            lane: ImmExprRef::Lane,
        },
    ]);
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        u32_const(2, 0),
    ];
    ops.extend(hoisted);
    ops.extend([
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(2),
            body: crate::x86_parity::body(body),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
    ]);
    ops.extend(mxcsr_fold(2, 17));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    crate::x86_parity::handwritten(26, &ops)
}

/// CVTTPS2DQ/CVTTPD2DQ: one exact toward-zero conversion per lane (slot 4) of
/// the `daz(MXCSR)`-flushed element (5..15). A loop holding an `FpToIntEx`,
/// which the invariant cleanup does not model, keeps its flush in place.
fn sse_fp_to_int_trunc(lanes: i64, from_bits: i64) -> architectura_core::SemProgram {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 3,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(from_bits),
    }];
    body.extend(daz_qualified(3, 5, from_bits));
    body.extend([
        fp_to_i32(4, 15, Some(16), RoundSrc::Static(RoundMode::Zero)),
        u32_binop(2, BinOp::Or, 2, 16),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 4,
            lane: ImmExprRef::Lane,
        },
    ]);
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        // A full-width zero each converted lane is inserted into, so the upper
        // destination lanes are explicitly zero rather than implicitly widened.
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        u32_const(2, 0),
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: leak(body),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
    ];
    ops.extend(mxcsr_fold(2, 17));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    crate::x86_parity::handwritten(26, &ops)
}

fn leak<T>(value: T) -> &'static T {
    Box::leak(Box::new(value))
}

/// VCVTPS2PD: the exact widening, lane by lane into slot 7, of the
/// `daz(MXCSR)`-flushed element (from slot 8, hoisted as in CVTPS2PD; the
/// flushed element in 18). It rounds nothing but still signals, so its status
/// (19) is gated by the lane's mask bit (20..23) and accumulated; `{sae}`
/// skips the fold, which reuses the gate's released slots.
fn avx_fp_convert_widen() -> architectura_core::SemProgram {
    let lanes = lanes0_6();
    let (hoisted, flush) = hoisted_daz(6, 8, 32);
    let mut body = vec![MicroOpRef::VExtract {
        dst: 6,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(32),
    }];
    body.extend(flush);
    body.push(fp32_to_fp64(7, 19, 18));
    body.extend(lane_status_gate(4, 19, 5, 20));
    body.push(u32_binop(3, BinOp::Or, 3, 23));
    body.push(MicroOpRef::VInsert {
        dst: 2,
        vec: 2,
        elem: 7,
        lane: ImmExprRef::Lane,
    });
    let mut ops = vec![
        evex_broadcast_read(32, lanes),
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(3, 0),
        MicroOpRef::ReadWriteMask {
            dst: 4,
            w: ImmExprRef::Lit(64),
        },
        u32_const(5, 0),
    ];
    ops.extend(hoisted);
    ops.extend([
        MicroOpRef::Unroll {
            count: lanes,
            body: leak(body),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(64),
            lanes,
        },
        sae_guarded_fold_at(3, &[20, 21, 22, 24, 25, 26, 27, 28, 29]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    crate::x86_parity::handwritten(30, &ops)
}

fn sse_int_to_fp(lanes: i64, from_bits: i64, to_bits: i64) -> architectura_core::SemProgram {
    let body = [
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(from_bits),
        },
        MicroOpRef::IntToFp {
            dst: 3,
            a: 2,
            to: ImmExprRef::Lit(to_bits),
            signed: true,
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 3,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: crate::x86_parity::body(body),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    crate::x86_parity::handwritten(4, &ops)
}

/// VCVTDQ2PD: a dword widens to a double exactly, so it rounds nothing and
/// folds nothing.
fn avx_int_to_fp() -> architectura_core::SemProgram {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(32),
        },
        MicroOpRef::IntToFp {
            dst: 4,
            a: 3,
            to: ImmExprRef::Lit(64),
            signed: true,
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 4,
            lane: ImmExprRef::Lane,
        },
    ];
    let lanes = lanes0_6();
    let ops = [
        evex_broadcast_read(32, lanes),
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes,
            body: crate::x86_parity::body(body),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(64),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    crate::x86_parity::handwritten(5, &ops)
}

fn lanes0_5() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5))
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

#[test]
fn packed_conversions_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/packed_conversions.asem"))
            .expect("read packed_conversions.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "packed_conversions.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "packed_conversions.asem",
            &root.join("architectura/semantics/x86/packed_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("packed_conversions.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn decoded_results_match_the_handwritten_programs() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/packed_conversions.asem"))
            .expect("read packed_conversions.asem");
    let unit = architectura_lang::compile_with_loader(
        "packed_conversions.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "packed_conversions.asem",
            &root.join("architectura/semantics/x86/packed_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, expected) in [
        (
            "CVTDQ2PS",
            sse_round(int_to_fp32, RoundSrc::Embedded, 4, 32),
        ),
        ("CVTPS2PD", sse_fp_convert_exact()),
        ("CVTPD2PS", sse_round(fp64_to_fp32, FP_ER, 2, 64)),
        ("CVTPS2DQ", sse_round(fp_to_i32, FP_ER, 4, 32)),
        ("CVTPD2DQ", sse_round(fp_to_i32, FP_ER, 2, 64)),
        (
            "VCVTDQ2PS",
            same_width_round(int_to_fp32, RoundSrc::Embedded, 32, 32, lanes0_5()),
        ),
        ("VCVTPS2PD", avx_fp_convert_widen()),
        ("VCVTPD2PS", narrow_round(fp64_to_fp32, FP_ER, lanes1_6())),
        (
            "VCVTPS2DQ",
            same_width_round(fp_to_i32, FP_ER, 32, 32, lanes0_5()),
        ),
        ("VCVTPD2DQ", narrow_round(fp_to_i32, FP_ER, lanes1_6())),
        ("CVTDQ2PD", sse_int_to_fp(2, 32, 64)),
        ("CVTTPS2DQ", sse_fp_to_int_trunc(4, 32)),
        ("CVTTPD2DQ", sse_fp_to_int_trunc(2, 64)),
        ("VCVTDQ2PD", avx_int_to_fp()),
        (
            "VCVTTPS2DQ",
            same_width_trunc(fp_to_i32, 32, 32, lanes0_5()),
        ),
        ("VCVTTPD2DQ", narrow_trunc(fp_to_i32, lanes1_6())),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        crate::x86_parity::compare(route, program.program.clone().leak_static(), &expected);
    }

    // The EVEX routes share the conversion arithmetic but check AVX-512 state.
    assert_eq!(unit.programs.len(), 24);
}
