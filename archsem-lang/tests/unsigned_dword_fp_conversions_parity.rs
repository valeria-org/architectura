//! Exact-stream parity for the six unsigned dword packed AVX conversions.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{RegisterId, RoundMode, RoundSrc};

mod common;
use common::{
    daz_flush, daz_prelude, lane_status_gate, rounding_split_gated, sae_guarded_fold,
    sae_guarded_fold_at, u32_const,
};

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
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

/// EVEX `{1toN}`: every form in this module has a broadcast-capable memory
/// source, so each stream opens with a splat branch instead of a plain read.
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

/// A same-width route's fold slots: the gate pins 14..19, so the fold's last
/// two bindings continue past them.
const SAME_WIDTH_FOLD: [u16; 9] = [7, 8, 9, 10, 11, 12, 13, 20, 21];

/// The per-lane write-mask gate of a same-width route (`lane_status_gate`:
/// mask in slot 14, quiet zero in 15, gated status in 19), or of a narrowing
/// route, whose lane predicate is already in slot 9 (quiet in 14, gated in 15).
fn gate(narrow: bool, step: u16) -> (Vec<MicroOpRef<'static>>, u16) {
    if narrow {
        (
            vec![MicroOpRef::Select {
                dst: 15,
                cond: 9,
                a: step,
                b: 14,
            }],
            15,
        )
    } else {
        (lane_status_gate(14, step, 15), 19)
    }
}

fn rounded_fp_to_int(raised: u16, step: u16, narrow: bool) -> MicroOpRef<'static> {
    let (gate, gated) = gate(narrow, step);
    rounding_split_gated(
        MicroOpRef::FpToIntEx {
            dst: 3,
            status: None,
            a: 2,
            to: ImmExprRef::Lit(32),
            signed: false,
            round: RoundSrc::Embedded,
        },
        MicroOpRef::FpToIntEx {
            dst: 3,
            status: Some(step),
            a: 2,
            to: ImmExprRef::Lit(32),
            signed: false,
            round: RoundSrc::ControlReg(MXCSR),
        },
        raised,
        gate,
        gated,
    )
}

/// The write mask (slot 14) and the gate's quiet zero (slot 15) a same-width
/// route reads before its lane loop.
fn mask_prelude() -> [MicroOpRef<'static>; 2] {
    [
        MicroOpRef::ReadWriteMask {
            dst: 14,
            w: ImmExprRef::Lit(64),
        },
        u32_const(15, 0),
    ]
}

/// A same-width truncating convert: one exact toward-zero conversion per lane,
/// so each lane's status is gated by its mask bit, and a `WriteMasked` whose
/// lane extent covers the whole result.
fn avx_truncating(
    read_width: ImmExprRef<'static>,
    count: ImmExprRef<'static>,
    from: i64,
    write: MicroOpRef<'static>,
    scalar: u16,
    slots: u16,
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
        to: ImmExprRef::Lit(32),
        signed: false,
        round: RoundSrc::Static(RoundMode::Zero),
    });
    body.extend(lane_status_gate(14, 6, 15));
    body.push(common::u32_binop(3, archsem_core::BinOp::Or, 3, 19));
    body.push(MicroOpRef::VInsert {
        dst: 1,
        vec: 1,
        elem: 5,
        lane: ImmExprRef::Lane,
    });
    let mut ops = vec![
        broadcast_read(scalar, from, count, read_width),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
        },
        u32_const(3, 0),
    ];
    ops.extend(mask_prelude());
    ops.extend(daz_prelude(20, from));
    ops.push(MicroOpRef::Unroll { count, body: &body });
    ops.push(write);
    // A truncating convert has no `{er}` encoding; `{sae}` still skips the fold.
    // The DAZ pins 20..=29 push the fold's last two bindings past them.
    ops.push(sae_guarded_fold_at(3, &[7, 8, 9, 10, 11, 12, 13, 30, 31]));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(slots, &ops)))
}

fn rounded_int_to_fp(raised: u16, step: u16) -> MicroOpRef<'static> {
    let (gate, gated) = gate(false, step);
    rounding_split_gated(
        MicroOpRef::IntToFpEx {
            dst: 3,
            status: None,
            a: 2,
            to: ImmExprRef::Lit(32),
            signed: false,
            round: RoundSrc::Embedded,
        },
        MicroOpRef::IntToFpEx {
            dst: 3,
            status: Some(step),
            a: 2,
            to: ImmExprRef::Lit(32),
            signed: false,
            round: RoundSrc::ControlReg(MXCSR),
        },
        raised,
        gate,
        gated,
    )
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

/// The hand-applied `{k}` tail a narrowing conversion uses instead of
/// `WriteMasked`: per low-KL lane, select the converted value against the merge
/// source under mask bit `j` (slot 9), and insert into the zero-seeded
/// full-width result. Lanes at or above KL keep the seed's zero (the required
/// unconditional zeroing).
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

/// The zero / merge fallbacks of [`masked_lane_merge`] for old destination
/// slot `old_dest`.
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

static FALLBACK_OLD5: [MicroOpRef<'static>; 2] = fallbacks(5);
static FALLBACK_OLD4: [MicroOpRef<'static>; 2] = fallbacks(4);

/// VCVTPD2UDQ: per-lane rounded conversion gated by the lane's mask bit, then
/// the hand-applied mask tail.
fn narrow_round() -> String {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 2,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(64),
    }];
    body.extend(lane_active(6));
    body.push(rounded_fp_to_int(12, 13, true));
    body.extend(masked_lane_merge(3, &FALLBACK_OLD5));
    let ops = [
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
        sae_guarded_fold(12, 16),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(25, &ops)))
}

/// VCVTTPD2UDQ: one exact conversion per lane gated by the lane's mask bit,
/// then the hand-applied mask tail.
fn narrow_trunc() -> String {
    let mut body = vec![MicroOpRef::VExtract {
        dst: 13,
        vec: 0,
        lane: ImmExprRef::Lane,
        elem_bits: ImmExprRef::Lit(64),
    }];
    // The MXCSR.DAZ flush of the element (prelude pinned at 17..=22).
    body.extend(daz_flush(13, 17, 64));
    body.push(MicroOpRef::FpToIntEx {
        dst: 6,
        status: Some(16),
        a: 13,
        to: ImmExprRef::Lit(32),
        signed: false,
        round: RoundSrc::Static(RoundMode::Zero),
    });
    body.extend(lane_active(5));
    body.push(MicroOpRef::Select {
        dst: 15,
        cond: 9,
        a: 16,
        b: 14,
    });
    body.push(common::u32_binop(12, archsem_core::BinOp::Or, 12, 15));
    body.extend(masked_lane_merge(6, &FALLBACK_OLD4));
    let mut ops = vec![
        broadcast_read(3, 64, lanes1_6(), ImmExprRef::OperandWidth(1)),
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
            count: lanes1_6(),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        sae_guarded_fold_at(12, &[2, 27, 28, 29, 30, 31, 32, 33, 34]),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(35, &ops)))
}

fn lanes0_5() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(5))
}

fn lanes0_6() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(0), &ImmExprRef::Lit(6))
}

fn lanes1_6() -> ImmExprRef<'static> {
    ImmExprRef::Shr(&ImmExprRef::OperandWidth(1), &ImmExprRef::Lit(6))
}

#[allow(clippy::too_many_arguments)]
fn avx(
    read_width: ImmExprRef<'static>,
    result_width: ImmExprRef<'static>,
    count: ImmExprRef<'static>,
    elem_bits: i64,
    conversion: MicroOpRef<'static>,
    write: MicroOpRef<'static>,
    broadcast_lanes: ImmExprRef<'static>,
    broadcast_elem: i64,
    folds: bool,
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
    let mut ops = vec![
        broadcast_read(4, broadcast_elem, broadcast_lanes, read_width),
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: result_width,
        },
    ];
    if folds {
        // Seeded before the loop: every active lane raises its own
        // exceptions, gated by its write-mask bit.
        ops.push(u32_const(5, 0));
        ops.extend(mask_prelude());
    }
    ops.push(MicroOpRef::Unroll { count, body: &body });
    ops.push(write);
    if folds {
        ops.push(sae_guarded_fold_at(5, &SAME_WIDTH_FOLD));
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(if folds { 22 } else { 5 }, &ops))
    )
}

fn masked(elem_bits: i64, lanes: ImmExprRef<'static>) -> MicroOpRef<'static> {
    MicroOpRef::WriteMasked {
        op: 0,
        src: 1,
        elem_bits: ImmExprRef::Lit(elem_bits),
        lanes,
    }
}

#[test]
fn unsigned_dword_fp_conversions_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/unsigned_dword_fp_conversions.asem"))
            .expect("read unsigned_dword_fp_conversions.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/unsigned_dword_fp_conversions_programs.rs"),
    )
    .expect("read unsigned_dword_fp_conversions_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "unsigned_dword_fp_conversions.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "unsigned_dword_fp_conversions.asem",
            &root.join("semantics/x86/unsigned_dword_fp_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| {
        panic!(
            "unsigned_dword_fp_conversions.asem must compile:\n{}",
            d.render()
        )
    });
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "unsigned_dword_fp_conversions generated output is stale"
    );
}

#[test]
fn each_program_is_the_exact_handwritten_unsigned_dword_conversion_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/unsigned_dword_fp_conversions.asem"))
            .expect("read unsigned_dword_fp_conversions.asem");
    let unit = archsem_lang::compile_with_loader(
        "unsigned_dword_fp_conversions.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "unsigned_dword_fp_conversions.asem",
            &root.join("semantics/x86/unsigned_dword_fp_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    let expected = [
        (
            "VCVTPS2UDQ",
            avx(
                ImmExprRef::OperandWidth(0),
                ImmExprRef::OperandWidth(0),
                lanes0_5(),
                32,
                rounded_fp_to_int(5, 6, false),
                masked(32, lanes0_5()),
                lanes0_5(),
                32,
                true,
            ),
        ),
        (
            "VCVTTPS2UDQ",
            avx_truncating(
                ImmExprRef::OperandWidth(0),
                lanes0_5(),
                32,
                masked(32, lanes0_5()),
                2,
                32,
            ),
        ),
        ("VCVTPD2UDQ", narrow_round()),
        ("VCVTTPD2UDQ", narrow_trunc()),
        (
            "VCVTUDQ2PS",
            avx(
                ImmExprRef::OperandWidth(0),
                ImmExprRef::OperandWidth(0),
                lanes0_5(),
                32,
                rounded_int_to_fp(5, 6),
                masked(32, lanes0_5()),
                lanes0_5(),
                32,
                true,
            ),
        ),
        (
            "VCVTUDQ2PD",
            avx(
                // The rm operand's register realization is the narrower xmm/ymm.
                ImmExprRef::OperandWidth(1),
                ImmExprRef::OperandWidth(0),
                lanes0_6(),
                32,
                MicroOpRef::IntToFp {
                    dst: 3,
                    a: 2,
                    to: ImmExprRef::Lit(64),
                    signed: false,
                },
                masked(64, lanes0_6()),
                lanes0_6(),
                32,
                // A dword widens to a double exactly, so this route rounds
                // nothing and folds nothing.
                false,
            ),
        ),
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
    assert_eq!(unit.programs.len(), 6);
}
