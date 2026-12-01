//! Exact-stream parity for the wide AVX-512 integer/FP and F16C converts.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{RegisterId, RoundMode, RoundSrc};

mod common;
use common::{
    daz_flush, daz_prelude, lane_status_gate, rounding_split_gated, sae_guarded_fold_at, u32_binop,
    u32_const,
};

const MXCSR: RegisterId = RegisterId::system(512, 0);

/// VCVTPH2PS: widening a half to a single is exact, so it rounds nothing and
/// names no rounding source — but an sNaN operand is still invalid and a
/// subnormal one still raises denormal, so the rounding-free conversion binds a
/// status and folds it. Each lane's status is gated on its write-mask bit: a
/// masked-off element is not converted, so it raises nothing.
fn ph2ps() -> String {
    let mut body = vec![
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(16),
        },
        MicroOpRef::FpConvert {
            dst: 4,
            status: Some(5),
            a: 3,
            from: ImmExprRef::Lit(16),
            to: ImmExprRef::Lit(32),
        },
    ];
    body.extend(lane_status_gate(14, 5, 15));
    body.extend([
        u32_binop(2, archsem_core::BinOp::Or, 2, 19),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 4,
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
            dst: 14,
            w: ImmExprRef::Lit(64),
        },
        u32_const(15, 0),
        MicroOpRef::Unroll {
            count: lanes0_5(),
            body: &body,
        },
        masked_fp32(lanes0_5()),
        sae_guarded_fold_at(2, &[6, 7, 8, 9, 10, 11, 12, 13, 20]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(21, &ops)))
}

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
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn one_op(op: MicroOpRef<'static>) -> &'static [MicroOpRef<'static>] {
    Box::leak(Box::new([op]))
}

/// The `{er}` / MXCSR.RC split whose MXCSR.RC arm gates its status through
/// `gate` (leaving it in `gated`) before folding it into `raised`.
fn rounded_fp_to_int(
    to: i64,
    signed: bool,
    raised: u16,
    step: u16,
    gate: Vec<MicroOpRef<'static>>,
    gated: u16,
) -> MicroOpRef<'static> {
    rounding_split_gated(
        MicroOpRef::FpToIntEx {
            dst: 3,
            status: None,
            a: 2,
            to: ImmExprRef::Lit(to),
            signed,
            round: RoundSrc::Embedded,
        },
        MicroOpRef::FpToIntEx {
            dst: 3,
            status: Some(step),
            a: 2,
            to: ImmExprRef::Lit(to),
            signed,
            round: RoundSrc::ControlReg(MXCSR),
        },
        raised,
        gate,
        gated,
    )
}

fn rounded_int_to_fp(
    to: i64,
    signed: bool,
    raised: u16,
    step: u16,
    gate: Vec<MicroOpRef<'static>>,
    gated: u16,
) -> MicroOpRef<'static> {
    rounding_split_gated(
        MicroOpRef::IntToFpEx {
            dst: 3,
            status: None,
            a: 2,
            to: ImmExprRef::Lit(to),
            signed,
            round: RoundSrc::Embedded,
        },
        MicroOpRef::IntToFpEx {
            dst: 3,
            status: Some(step),
            a: 2,
            to: ImmExprRef::Lit(to),
            signed,
            round: RoundSrc::ControlReg(MXCSR),
        },
        raised,
        gate,
        gated,
    )
}

/// EVEX `{1toN}`: the qword conversions all take a broadcast-capable memory
/// source, so their streams open with a splat branch instead of a plain read.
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

/// A truncating convert has no `{er}` arm, but its status is still gated per
/// lane on the write mask, so it converts lane by lane like the rounded forms.
#[allow(clippy::too_many_arguments)]
fn avx_truncating(
    read_width: ImmExprRef<'static>,
    count: ImmExprRef<'static>,
    from: i64,
    to: i64,
    signed: bool,
    write: MicroOpRef<'static>,
    broadcast_lanes: ImmExprRef<'static>,
) -> String {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 4,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(from),
    }];
    // The MXCSR.DAZ flush of the element (prelude pinned at 20..=25).
    body.extend(daz_flush(4, 20, from));
    body.push(MicroOpRef::FpToIntEx {
        dst: 5,
        status: Some(6),
        a: 4,
        to: ImmExprRef::Lit(to),
        signed,
        round: RoundSrc::Static(RoundMode::Zero),
    });
    body.extend(lane_status_gate(14, 6, 15));
    body.extend([
        u32_binop(3, archsem_core::BinOp::Or, 3, 19),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 5,
            lane: ImmExprRef::Lane,
        },
    ]);
    let mut ops = vec![
        broadcast_read(2, from, broadcast_lanes, read_width),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(3, 0),
        MicroOpRef::ReadWriteMask {
            dst: 14,
            w: ImmExprRef::Lit(64),
        },
        u32_const(15, 0),
    ];
    ops.extend(daz_prelude(20, from));
    ops.extend([MicroOpRef::Unroll { count, body: &body }, write]);
    // A truncating convert has no `{er}` encoding; `{sae}` still skips the fold.
    // The DAZ pins 20..=29 push the fold's last two bindings past them.
    ops.push(sae_guarded_fold_at(3, &[7, 8, 9, 10, 11, 12, 13, 30, 31]));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(32, &ops)))
}

/// Mask bit `j` of `mask`, left in slot 9.
fn lane_mask_bit(mask: u16) -> Vec<MicroOpRef<'static>> {
    vec![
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

/// The hand-applied `{k}` tail a narrowing conversion uses instead of
/// `WriteMasked`: per low-KL lane, select the converted value against the merge
/// source under mask bit `j` (slot 9), and insert into the zero-seeded
/// full-width result. Lanes at or above KL keep the seed's zero (the required
/// unconditional zeroing).
fn masked_lane_tail(value: u16, old_dest: u16, to_bits: i64) -> Vec<MicroOpRef<'static>> {
    vec![
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: Box::leak(Box::new([MicroOpRef::Const {
                dst: 10,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::Lit(to_bits),
            }])),
            els: Box::leak(Box::new([MicroOpRef::VExtract {
                dst: 10,
                vec: old_dest,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(to_bits),
            }])),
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

/// VCVT(U)QQ2PS: a narrowing qword -> single conversion with the hand-applied
/// mask. The mask bit is read before the conversion so the MXCSR.RC arm gates
/// its status on it: a masked-off lane raises nothing.
fn narrow_qq2ps(signed: bool) -> String {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 2,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(64),
    }];
    body.extend(lane_mask_bit(6));
    body.push(rounded_int_to_fp(
        32,
        signed,
        12,
        13,
        vec![MicroOpRef::Select {
            dst: 15,
            cond: 9,
            a: 13,
            b: 14,
        }],
        15,
    ));
    body.extend(masked_lane_tail(3, 5, 32));
    let ops = vec![
        broadcast_read(4, 64, lanes1_6(), ImmExprRef::OperandWidth(1)),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadOp {
            dst: 5,
            op: 0,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadWriteMask {
            dst: 6,
            w: ImmExprRef::Lit(64),
        },
        u32_const(12, 0),
        u32_const(14, 0),
        MicroOpRef::Unroll {
            count: lanes1_6(),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        sae_guarded_fold_at(12, &[16, 17, 18, 19, 20, 21, 22, 23, 24]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(25, &ops)))
}

/// VCVTPS2PH's destination is xmm-or-memory, so it takes `vpmov_narrow`'s split:
/// a masked lane-by-lane store, or a merge/zero into the register destination.
fn ps2ph() -> String {
    let mut convert_body = vec![MicroOpRef::VExtract {
        dst: 2,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(32),
    }];
    // MXCSR.DAZ flushes the binary32 element ahead of both rounding arms
    // (prelude pinned at 20..=25).
    convert_body.extend(daz_flush(2, 20, 32));
    convert_body.push(f16_round(12, 13));
    // Both arms of the immediate split round, so one write-mask gate and fold
    // after the chain serves either.
    convert_body.extend(lane_status_gate(4, 13, 15));
    convert_body.extend([
        u32_binop(12, archsem_core::BinOp::Or, 12, 19),
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 3,
            lane: ImmExprRef::Lane,
        },
    ]);
    let mask_bit = |source: u16| {
        vec![
            MicroOpRef::VExtract {
                dst: 6,
                vec: 1,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(16),
            },
            MicroOpRef::Const {
                dst: 7,
                val: ImmExprRef::Lane,
                w: ImmExprRef::Lit(64),
            },
            MicroOpRef::BinOp {
                dst: 8,
                op: archsem_core::BinOp::LShr,
                a: source,
                b: 7,
                w: ImmExprRef::Lit(64),
            },
            MicroOpRef::Trunc {
                dst: 9,
                a: 8,
                w: ImmExprRef::Lit(1),
            },
        ]
    };
    let mut store_body = mask_bit(4);
    store_body.extend([
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Mul(
                Box::leak(Box::new(ImmExprRef::Lane)),
                Box::leak(Box::new(ImmExprRef::Lit(2))),
            ),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: archsem_core::BinOp::Add,
            a: 5,
            b: 10,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::StoreCond {
            addr: 11,
            src: 6,
            cond: 9,
        },
    ]);
    let mut merge_body = mask_bit(4);
    merge_body.extend([
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: Box::leak(Box::new([MicroOpRef::Const {
                dst: 10,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::Lit(16),
            }])),
            els: Box::leak(Box::new([MicroOpRef::VExtract {
                dst: 10,
                vec: 5,
                lane: ImmExprRef::Lane,
                elem_bits: ImmExprRef::Lit(16),
            }])),
        },
        MicroOpRef::Select {
            dst: 11,
            cond: 9,
            a: 6,
            b: 10,
        },
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 11,
            lane: ImmExprRef::Lane,
        },
    ]);
    let fold = || sae_guarded_fold_at(12, &[14, 30, 31, 32, 33, 34, 35, 36, 37]);
    let store_arm = [
        MicroOpRef::EffAddr { dst: 5, op: 0 },
        MicroOpRef::Unroll {
            count: lanes1_5(),
            body: &store_body,
        },
        fold(),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    let merge_arm = [
        MicroOpRef::ReadOp {
            dst: 5,
            op: 0,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::Unroll {
            count: lanes1_5(),
            body: &merge_body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        fold(),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    // The write mask is read before the conversion loop, which gates each
    // lane's status on it.
    let mut ops = vec![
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
        u32_const(12, 0),
        MicroOpRef::ReadWriteMask {
            dst: 4,
            w: ImmExprRef::Lit(64),
        },
        u32_const(15, 0),
    ];
    ops.extend(daz_prelude(20, 32));
    ops.extend([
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
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(38, &ops)))
}

fn lanes0_6() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6))
}

fn lanes1_6() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(6))
}

fn lanes0_5() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5))
}

fn lanes1_5() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(5))
}

#[allow(clippy::too_many_arguments)]
fn avx(
    read_width: ImmExprRef<'static>,
    result_width: ImmExprRef<'static>,
    count: ImmExprRef<'static>,
    elem_bits: i64,
    conversion: MicroOpRef<'static>,
    write: MicroOpRef<'static>,
    broadcast: Option<(i64, ImmExprRef<'static>)>,
) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 2,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        conversion,
        MicroOpRef::VInsert {
            dst: 1,
            vec: 1,
            elem: 3,
            lane: ImmExprRef::Lane,
        },
    ];
    let read = match broadcast {
        Some((broadcast_elem, broadcast_lanes)) => {
            broadcast_read(4, broadcast_elem, broadcast_lanes, read_width)
        }
        None => MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: read_width,
        },
    };
    let ops = [
        read,
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: result_width,
        },
        u32_const(5, 0),
        MicroOpRef::ReadWriteMask {
            dst: 14,
            w: ImmExprRef::Lit(64),
        },
        u32_const(15, 0),
        MicroOpRef::Unroll { count, body: &body },
        write,
        sae_guarded_fold_at(5, &[7, 8, 9, 10, 11, 12, 13, 20, 21]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(22, &ops)))
}

fn masked(write_lanes: ImmExprRef<'static>) -> MicroOpRef<'static> {
    MicroOpRef::WriteMasked {
        op: 0,
        src: 1,
        elem_bits: ImmExprRef::Lit(64),
        lanes: write_lanes,
    }
}

fn masked_fp32(write_lanes: ImmExprRef<'static>) -> MicroOpRef<'static> {
    MicroOpRef::WriteMasked {
        op: 0,
        src: 1,
        elem_bits: ImmExprRef::Lit(32),
        lanes: write_lanes,
    }
}

/// VCVTPS2PH's imm8[2] chooses MXCSR.RC over imm8[1:0]; both arms round, so
/// both bind a status and one fold after the chain serves either.
fn f16_round(raised: u16, step: u16) -> MicroOpRef<'static> {
    let _ = raised;
    MicroOpRef::StaticIf {
        pred: BuildPred::OperandImmBit { op: 2, bit: 2 },
        then: one_op(MicroOpRef::FpConvertEx {
            dst: 3,
            status: Some(step),
            a: 2,
            from: ImmExprRef::Lit(32),
            to: ImmExprRef::Lit(16),
            round: RoundSrc::ControlReg(MXCSR),
        }),
        els: one_op(MicroOpRef::FpConvertEx {
            dst: 3,
            status: Some(step),
            a: 2,
            from: ImmExprRef::Lit(32),
            to: ImmExprRef::Lit(16),
            round: RoundSrc::Operand(2),
        }),
    }
}

#[test]
fn wide_fp_conversions_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/wide_fp_conversions.asem"))
        .expect("read wide_fp_conversions.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/wide_fp_conversions_programs.rs"),
    )
    .expect("read wide_fp_conversions_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "wide_fp_conversions.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "wide_fp_conversions.asem",
            &root.join("semantics/x86/wide_fp_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("wide_fp_conversions.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "wide_fp_conversions generated output is stale"
    );
}

#[test]
fn each_program_is_the_exact_handwritten_wide_conversion_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/wide_fp_conversions.asem"))
        .expect("read wide_fp_conversions.asem");
    let unit = archsem_lang::compile_with_loader(
        "wide_fp_conversions.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "wide_fp_conversions.asem",
            &root.join("semantics/x86/wide_fp_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    let expected = [
        (
            "VCVTPS2QQ",
            avx(
                ImmExprRef::OperandWidth(1),
                ImmExprRef::OperandWidth(0),
                lanes0_6(),
                32,
                rounded_fp_to_int(64, true, 5, 6, lane_status_gate(14, 6, 15), 19),
                masked(lanes0_6()),
                Some((32, lanes0_6())),
            ),
        ),
        (
            "VCVTTPS2QQ",
            avx_truncating(
                ImmExprRef::OperandWidth(1),
                lanes0_6(),
                32,
                64,
                true,
                masked(lanes0_6()),
                lanes0_6(),
            ),
        ),
        (
            "VCVTPS2UQQ",
            avx(
                ImmExprRef::OperandWidth(1),
                ImmExprRef::OperandWidth(0),
                lanes0_6(),
                32,
                rounded_fp_to_int(64, false, 5, 6, lane_status_gate(14, 6, 15), 19),
                masked(lanes0_6()),
                Some((32, lanes0_6())),
            ),
        ),
        (
            "VCVTTPS2UQQ",
            avx_truncating(
                ImmExprRef::OperandWidth(1),
                lanes0_6(),
                32,
                64,
                false,
                masked(lanes0_6()),
                lanes0_6(),
            ),
        ),
        (
            "VCVTPD2QQ",
            avx(
                ImmExprRef::OperandWidth(0),
                ImmExprRef::OperandWidth(0),
                lanes0_6(),
                64,
                rounded_fp_to_int(64, true, 5, 6, lane_status_gate(14, 6, 15), 19),
                masked(lanes0_6()),
                Some((64, lanes0_6())),
            ),
        ),
        (
            "VCVTTPD2QQ",
            avx_truncating(
                ImmExprRef::OperandWidth(0),
                lanes0_6(),
                64,
                64,
                true,
                masked(lanes0_6()),
                lanes0_6(),
            ),
        ),
        (
            "VCVTPD2UQQ",
            avx(
                ImmExprRef::OperandWidth(0),
                ImmExprRef::OperandWidth(0),
                lanes0_6(),
                64,
                rounded_fp_to_int(64, false, 5, 6, lane_status_gate(14, 6, 15), 19),
                masked(lanes0_6()),
                Some((64, lanes0_6())),
            ),
        ),
        (
            "VCVTTPD2UQQ",
            avx_truncating(
                ImmExprRef::OperandWidth(0),
                lanes0_6(),
                64,
                64,
                false,
                masked(lanes0_6()),
                lanes0_6(),
            ),
        ),
        (
            "VCVTQQ2PD",
            avx(
                ImmExprRef::OperandWidth(0),
                ImmExprRef::OperandWidth(0),
                lanes0_6(),
                64,
                rounded_int_to_fp(64, true, 5, 6, lane_status_gate(14, 6, 15), 19),
                masked(lanes0_6()),
                Some((64, lanes0_6())),
            ),
        ),
        (
            "VCVTUQQ2PD",
            avx(
                ImmExprRef::OperandWidth(0),
                ImmExprRef::OperandWidth(0),
                lanes0_6(),
                64,
                rounded_int_to_fp(64, false, 5, 6, lane_status_gate(14, 6, 15), 19),
                masked(lanes0_6()),
                Some((64, lanes0_6())),
            ),
        ),
        ("VCVTQQ2PS", narrow_qq2ps(true)),
        ("VCVTUQQ2PS", narrow_qq2ps(false)),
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
