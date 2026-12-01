//! Migration parity for the exactly representable packed conversion routes.
//!
//! These expected streams mirror the sixteen packed conversion routes in the
//! handwritten `sse_cvt!`/`avx_cvt!` macros, including the MXCSR/embedded static
//! branches and the widening/narrowing destination shape.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, RegisterId, RoundMode, RoundSrc};

mod common;
use common::{
    daz_flush, daz_flush_at, daz_flush_packed, daz_prelude, daz_prelude_packed, lane_status_gate,
    mxcsr_fold, rounding_split_folding, rounding_split_gated, sae_guarded_fold,
    sae_guarded_fold_at, u32_binop, u32_const,
};

/// A same-width AVX route's fold slots: the lane gate pins 14..19, so the
/// fold's last two bindings continue past them.
const SAME_WIDTH_FOLD: [u16; 9] = [7, 8, 9, 10, 11, 12, 13, 20, 21];

/// The same for the exact widening and truncating AVX routes, whose MXCSR.DAZ
/// flush pins 20..=29 as well.
const DAZ_SAME_WIDTH_FOLD: [u16; 9] = [7, 8, 9, 10, 11, 12, 13, 30, 31];

/// A `rounding_split_folding` whose MXCSR.RC arm folds through `gate` instead:
/// an element the write mask disables is not converted, so it raises nothing.
fn gate_split(
    split: MicroOpRef<'static>,
    raised: u16,
    gate: Vec<MicroOpRef<'static>>,
    gated: u16,
) -> MicroOpRef<'static> {
    let MicroOpRef::StaticIf { then, els, .. } = split else {
        panic!("a rounding split is a static if");
    };
    rounding_split_gated(then[0], els[0], raised, gate, gated)
}

/// The write mask (slot 14) and the gate's quiet zero (slot 15) a same-width
/// AVX route reads before its lane loop.
fn mask_prelude() -> [MicroOpRef<'static>; 2] {
    [
        MicroOpRef::ReadWriteMask {
            dst: 14,
            w: ImmExprRef::Lit(64),
        },
        u32_const(15, 0),
    ]
}

/// A narrowing route's lane gate: the lane predicate is already in slot 9,
/// the quiet zero in 14; the gated status lands in 15.
fn narrow_gate(step: u16) -> Vec<MicroOpRef<'static>> {
    vec![MicroOpRef::Select {
        dst: 15,
        cond: 9,
        a: step,
        b: 14,
    }]
}

const MXCSR: RegisterId = RegisterId::system(512, 0);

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

fn int_to_fp_round(dst: u16, a: u16, to: i64, raised: u16, step: u16) -> MicroOpRef<'static> {
    rounding_split_folding(
        MicroOpRef::IntToFpEx {
            dst,
            status: None,
            a,
            to: ImmExprRef::Lit(to),
            signed: true,
            round: RoundSrc::Embedded,
        },
        MicroOpRef::IntToFpEx {
            dst,
            status: Some(step),
            a,
            to: ImmExprRef::Lit(to),
            signed: true,
            round: RoundSrc::ControlReg(MXCSR),
        },
        raised,
        step,
    )
}

fn fp_convert_round(
    dst: u16,
    a: u16,
    from: i64,
    to: i64,
    raised: u16,
    step: u16,
) -> MicroOpRef<'static> {
    rounding_split_folding(
        MicroOpRef::FpConvertEx {
            dst,
            status: None,
            a,
            from: ImmExprRef::Lit(from),
            to: ImmExprRef::Lit(to),
            round: RoundSrc::Embedded,
        },
        MicroOpRef::FpConvertEx {
            dst,
            status: Some(step),
            a,
            from: ImmExprRef::Lit(from),
            to: ImmExprRef::Lit(to),
            round: RoundSrc::ControlReg(MXCSR),
        },
        raised,
        step,
    )
}

fn fp_to_int_round(dst: u16, a: u16, to: i64, raised: u16, step: u16) -> MicroOpRef<'static> {
    rounding_split_folding(
        MicroOpRef::FpToIntEx {
            dst,
            status: None,
            a,
            to: ImmExprRef::Lit(to),
            signed: true,
            round: RoundSrc::Embedded,
        },
        MicroOpRef::FpToIntEx {
            dst,
            status: Some(step),
            a,
            to: ImmExprRef::Lit(to),
            signed: true,
            round: RoundSrc::ControlReg(MXCSR),
        },
        raised,
        step,
    )
}

fn sse_int_to_fp_round(lanes: i64, from_bits: i64, to_bits: i64) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(from_bits),
        },
        int_to_fp_round(4, 3, to_bits, 2, 5),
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
        // The accumulator is seeded before the loop: each lane raises its own
        // exceptions and one status for the vector would drop all but the last.
        u32_const(2, 0),
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        sae_guarded_fold(2, 6),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(15, &ops)))
}

/// CVTPS2PD: widening a single to a double is exact for every input, so it
/// rounds nothing and names no rounding source; it still folds its status, and
/// it flushes each source element under MXCSR.DAZ first (prelude in 3..=8, the
/// element in 9, flush scratch in 10..=13).
fn sse_fp_convert_exact(lanes: i64, from_bits: i64, to_bits: i64) -> String {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 9,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(from_bits),
    }];
    body.extend(daz_flush_at(9, 3, 10, from_bits));
    body.extend([
        MicroOpRef::FpConvert {
            dst: 14,
            status: Some(15),
            a: 9,
            from: ImmExprRef::Lit(from_bits),
            to: ImmExprRef::Lit(to_bits),
        },
        u32_binop(2, BinOp::Or, 2, 15),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 14,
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
    ops.extend(daz_prelude(3, from_bits));
    ops.extend([
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
    ]);
    ops.extend(mxcsr_fold(2, 16));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(25, &ops)))
}

/// CVTPD2PS: narrowing a double to a single rounds, so it names MXCSR.RC on the
/// dynamic path and folds that path's status.
fn sse_fp_convert_round(lanes: i64, from_bits: i64, to_bits: i64) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(from_bits),
        },
        fp_convert_round(4, 3, from_bits, to_bits, 2, 5),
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
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        sae_guarded_fold(2, 6),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(15, &ops)))
}

fn sse_fp_to_int_round(lanes: i64, from_bits: i64, to_bits: i64) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(from_bits),
        },
        fp_to_int_round(4, 3, to_bits, 2, 5),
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
        // The accumulator is seeded before the loop: each lane raises its own
        // exceptions and one status for the vector would drop all but the last.
        u32_const(2, 0),
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        sae_guarded_fold(2, 6),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(15, &ops)))
}

/// EVEX `{1toN}`: the memory source may be one element broadcast across the
/// lanes the conversion consumes. `scalar` is the slot the splat reads into.
fn broadcast_read(
    scalar: u16,
    elem_bits: i64,
    lanes: ImmExprRef<'static>,
    plain_width: ImmExprRef<'static>,
) -> MicroOpRef<'static> {
    MicroOpRef::StaticIf {
        pred: BuildPred::HasBroadcast,
        then: Box::leak(Box::new([
            MicroOpRef::ReadOp {
                dst: scalar,
                op: 1,
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::VBroadcast {
                dst: 0,
                scalar,
                elem_bits: ImmExprRef::Lit(elem_bits),
                lanes,
            },
        ])),
        els: Box::leak(Box::new([MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: plain_width,
        }])),
    }
}

/// Lane `j`'s write-mask bit as a one-bit predicate in slot 9, computed before
/// the conversion so the conversion's status can be gated by it.
fn lane_active(mask: u16) -> [MicroOpRef<'static>; 3] {
    [
        MicroOpRef::Const {
            dst: 7,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: archsem_core::BinOp::LShr,
            a: mask,
            b: 7,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 9,
            a: 8,
            w: ImmExprRef::Lit(1),
        },
    ]
}

/// The merge / zero fallbacks of [`masked_lane_merge`] (old destination in
/// slot 5 or 4, 32-bit result lanes).
static FALLBACK_OLD5: [MicroOpRef<'static>; 2] = fallbacks(5);
static FALLBACK_OLD4: [MicroOpRef<'static>; 2] = fallbacks(4);

const fn fallbacks(old_dest: u16) -> [MicroOpRef<'static>; 2] {
    [
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::VExtract {
            dst: 10,
            vec: old_dest,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(32),
        },
    ]
}

/// The hand-applied `{k}` tail of a narrowing conversion: select the converted
/// value against the merge source under the lane's bit (slot 9) and insert it
/// into the zero-seeded full-width result. Lanes at or above KL keep the seed's
/// zero (the required unconditional zeroing).
fn masked_lane_merge(
    value: u16,
    fallback: &'static [MicroOpRef<'static>; 2],
) -> [MicroOpRef<'static>; 3] {
    let [zero, merge] = fallback;
    [
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: std::slice::from_ref(zero),
            els: std::slice::from_ref(merge),
        },
        MicroOpRef::Select {
            dst: 11,
            cond: 9,
            a: value,
            b: 10,
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 11,
            lane: ImmExprRef::Lane,
        },
    ]
}

/// A narrowing conversion's prologue: zero seed, merge source, write mask.
fn masked_narrow_prologue(old_dest: u16, mask: u16) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadOp {
            dst: old_dest,
            op: 0,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadWriteMask {
            dst: mask,
            w: ImmExprRef::Lit(64),
        },
    ]
}

fn avx_int_to_fp_round() -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(32),
        },
        gate_split(
            int_to_fp_round(3, 2, 32, 5, 6),
            5,
            lane_status_gate(14, 6, 15),
            19,
        ),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 3,
            lane: ImmExprRef::Lane,
        },
    ];
    let lanes = ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5));
    let mut ops = vec![
        broadcast_read(
            4,
            32,
            ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5)),
            ImmExprRef::OperandWidth(0),
        ),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(5, 0),
    ];
    ops.extend(mask_prelude());
    ops.extend([
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(32),
            lanes,
        },
        sae_guarded_fold_at(5, &SAME_WIDTH_FOLD),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(22, &ops)))
}

fn avx_fp_convert_widen() -> String {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 2,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(32),
    }];
    // MXCSR.DAZ flush of the element (prelude pinned at 20..=25).
    body.extend(daz_flush(2, 20, 32));
    body.extend([MicroOpRef::FpConvert {
        dst: 3,
        status: Some(6),
        a: 2,
        from: ImmExprRef::Lit(32),
        to: ImmExprRef::Lit(64),
    }]);
    body.extend(lane_status_gate(14, 6, 15));
    body.push(u32_binop(5, BinOp::Or, 5, 19));
    body.push(MicroOpRef::VInsert {
        dst: 1,
        vec: 1,
        elem: 3,
        lane: ImmExprRef::Lane,
    });
    let lanes = ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6));
    let mut ops = vec![
        broadcast_read(
            4,
            32,
            ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6)),
            ImmExprRef::OperandWidth(1),
        ),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(5, 0),
    ];
    ops.extend(mask_prelude());
    ops.extend(daz_prelude(20, 32));
    ops.extend([
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(64),
            lanes,
        },
        sae_guarded_fold_at(5, &DAZ_SAME_WIDTH_FOLD),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(32, &ops)))
}

fn avx_fp_convert_narrow() -> String {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 2,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(64),
    }];
    body.extend(lane_active(6));
    body.push(gate_split(
        fp_convert_round(3, 2, 64, 32, 12, 13),
        12,
        narrow_gate(13),
        15,
    ));
    body.extend(masked_lane_merge(3, &FALLBACK_OLD5));
    let lanes = ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(6));
    let mut ops = vec![broadcast_read(
        4,
        64,
        ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(6)),
        ImmExprRef::OperandWidth(1),
    )];
    ops.extend(masked_narrow_prologue(5, 6));
    ops.push(u32_const(12, 0));
    ops.push(u32_const(14, 0));
    ops.push(MicroOpRef::Unroll {
        count: lanes,
        body: &body,
    });
    ops.push(MicroOpRef::WriteOp { op: 0, src: 1 });
    ops.push(sae_guarded_fold(12, 16));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(25, &ops)))
}

fn avx_fp_to_int_round_same() -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(32),
        },
        gate_split(
            fp_to_int_round(3, 2, 32, 5, 6),
            5,
            lane_status_gate(14, 6, 15),
            19,
        ),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 3,
            lane: ImmExprRef::Lane,
        },
    ];
    let lanes = ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5));
    let mut ops = vec![
        broadcast_read(
            4,
            32,
            ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5)),
            ImmExprRef::OperandWidth(0),
        ),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(5, 0),
    ];
    ops.extend(mask_prelude());
    ops.extend([
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(32),
            lanes,
        },
        sae_guarded_fold_at(5, &SAME_WIDTH_FOLD),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(22, &ops)))
}

fn avx_fp_to_int_round_narrow() -> String {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 2,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(64),
    }];
    body.extend(lane_active(6));
    body.push(gate_split(
        fp_to_int_round(3, 2, 32, 12, 13),
        12,
        narrow_gate(13),
        15,
    ));
    body.extend(masked_lane_merge(3, &FALLBACK_OLD5));
    let lanes = ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(6));
    let mut ops = vec![broadcast_read(
        4,
        64,
        ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(6)),
        ImmExprRef::OperandWidth(1),
    )];
    ops.extend(masked_narrow_prologue(5, 6));
    ops.push(u32_const(12, 0));
    ops.push(u32_const(14, 0));
    ops.push(MicroOpRef::Unroll {
        count: lanes,
        body: &body,
    });
    ops.push(MicroOpRef::WriteOp { op: 0, src: 1 });
    ops.push(sae_guarded_fold(12, 16));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(25, &ops)))
}

fn sse_int_to_fp(lanes: i64, from_bits: i64, to_bits: i64) -> String {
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
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

fn sse_fp_to_int_trunc(lanes: i64, from_bits: i64, to_bits: i64) -> String {
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        // A full-width zero the packed conversion is inserted into, so the upper
        // destination lanes are explicitly zero rather than implicitly widened.
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
    ];
    // MXCSR.DAZ: the whole source is flushed lane-wise (prelude 2..=10, the
    // flushed source in 15) before the conversion.
    let (n, w) = (ImmExprRef::Lit(lanes), ImmExprRef::Lit(128));
    ops.extend(daz_prelude_packed(2, from_bits, n, w));
    ops.extend(daz_flush_packed(0, 2, 11, from_bits, n, w));
    ops.extend([
        // One packed `VecFpToIntEx`, where this used to be a per-lane
        // extract/convert/insert unroll.
        MicroOpRef::VecFpToIntEx {
            dst: 16,
            status: Some(17),
            a: 15,
            from: ImmExprRef::Lit(from_bits),
            to: ImmExprRef::Lit(to_bits),
            lanes: ImmExprRef::Lit(lanes),
            signed: true,
            round: RoundSrc::Static(RoundMode::Zero),
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 16,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
    ]);
    ops.extend(mxcsr_fold(17, 18));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(27, &ops)))
}

fn avx_int_to_fp() -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(32),
        },
        MicroOpRef::IntToFp {
            dst: 3,
            a: 2,
            to: ImmExprRef::Lit(64),
            signed: true,
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 3,
            lane: ImmExprRef::Lane,
        },
    ];
    let lanes = ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6));
    let ops = [
        broadcast_read(
            4,
            32,
            ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6)),
            ImmExprRef::OperandWidth(1),
        ),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(64),
            lanes,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(5, &ops)))
}

/// Truncating: one exact toward-zero conversion per lane, each lane's status
/// gated by its write-mask bit.
fn avx_fp_to_int_same_width() -> String {
    let lanes = ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5));
    let mut body = vec![MicroOpRef::VExtract {
        dst: 4,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(32),
    }];
    // MXCSR.DAZ flush of the element (prelude pinned at 20..=25).
    body.extend(daz_flush(4, 20, 32));
    body.extend([MicroOpRef::FpToIntEx {
        dst: 5,
        status: Some(6),
        a: 4,
        to: ImmExprRef::Lit(32),
        signed: true,
        round: RoundSrc::Static(RoundMode::Zero),
    }]);
    body.extend(lane_status_gate(14, 6, 15));
    body.push(u32_binop(3, BinOp::Or, 3, 19));
    body.push(MicroOpRef::VInsert {
        dst: 1,
        vec: 1,
        elem: 5,
        lane: ImmExprRef::Lane,
    });
    let mut ops = vec![
        broadcast_read(
            2,
            32,
            ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5)),
            ImmExprRef::OperandWidth(0),
        ),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(3, 0),
    ];
    ops.extend(mask_prelude());
    ops.extend(daz_prelude(20, 32));
    ops.push(MicroOpRef::Unroll {
        count: lanes,
        body: &body,
    });
    ops.push(MicroOpRef::WriteMasked {
        op: 0,
        src: 1,
        elem_bits: ImmExprRef::Lit(32),
        lanes,
    });
    ops.push(sae_guarded_fold_at(3, &DAZ_SAME_WIDTH_FOLD));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(32, &ops)))
}

/// Narrowing truncation: one exact conversion per lane gated by the lane's
/// mask bit, then the hand-applied mask tail.
fn avx_fp_to_int_narrow() -> String {
    let lanes = ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(6));
    let mut body = vec![MicroOpRef::VExtract {
        dst: 13,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(64),
    }];
    // MXCSR.DAZ flush of the element (prelude pinned at 17..=22).
    body.extend(daz_flush(13, 17, 64));
    body.extend([MicroOpRef::FpToIntEx {
        dst: 6,
        status: Some(16),
        a: 13,
        to: ImmExprRef::Lit(32),
        signed: true,
        round: RoundSrc::Static(RoundMode::Zero),
    }]);
    body.extend(lane_active(5));
    body.extend(narrow_gate(16));
    body.push(u32_binop(12, BinOp::Or, 12, 15));
    body.extend(masked_lane_merge(6, &FALLBACK_OLD4));
    let mut ops = vec![
        broadcast_read(
            3,
            64,
            ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(6)),
            ImmExprRef::OperandWidth(1),
        ),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(12, 0),
        u32_const(14, 0),
        MicroOpRef::ReadOp {
            dst: 4,
            op: 0,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadWriteMask {
            dst: 5,
            w: ImmExprRef::Lit(64),
        },
    ];
    ops.extend(daz_prelude(17, 64));
    ops.extend([
        MicroOpRef::Unroll {
            count: lanes,
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        sae_guarded_fold_at(12, &[2, 27, 28, 29, 30, 31, 32, 33, 34]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(35, &ops)))
}

#[test]
fn packed_conversions_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_conversions.asem"))
        .expect("read packed_conversions.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/packed_conversions_programs.rs"),
    )
    .expect("read packed_conversions_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "packed_conversions.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "packed_conversions.asem",
            &root.join("semantics/x86/packed_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("packed_conversions.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "packed_conversions generated output is stale; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_program_is_the_exact_packed_conversion_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_conversions.asem"))
        .expect("read packed_conversions.asem");
    let unit = archsem_lang::compile_with_loader(
        "packed_conversions.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "packed_conversions.asem",
            &root.join("semantics/x86/packed_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, expected) in [
        ("CVTDQ2PS", sse_int_to_fp_round(4, 32, 32)),
        ("CVTPS2PD", sse_fp_convert_exact(2, 32, 64)),
        ("CVTPD2PS", sse_fp_convert_round(2, 64, 32)),
        ("CVTPS2DQ", sse_fp_to_int_round(4, 32, 32)),
        ("CVTPD2DQ", sse_fp_to_int_round(2, 64, 32)),
        ("VCVTDQ2PS", avx_int_to_fp_round()),
        ("VCVTPS2PD", avx_fp_convert_widen()),
        ("VCVTPD2PS", avx_fp_convert_narrow()),
        ("VCVTPS2DQ", avx_fp_to_int_round_same()),
        ("VCVTPD2DQ", avx_fp_to_int_round_narrow()),
        ("CVTDQ2PD", sse_int_to_fp(2, 32, 64)),
        ("CVTTPS2DQ", sse_fp_to_int_trunc(4, 32, 32)),
        ("CVTTPD2DQ", sse_fp_to_int_trunc(2, 64, 32)),
        ("VCVTDQ2PD", avx_int_to_fp()),
        ("VCVTTPS2DQ", avx_fp_to_int_same_width()),
        ("VCVTTPD2DQ", avx_fp_to_int_narrow()),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, expected, "{route} is not the exact handwritten stream");
    }

    assert_eq!(unit.programs.len(), 16);
}
