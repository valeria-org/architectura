//! Focused parity and coverage checks for the scalar conversion migration.
//!
//! The existing `scalar_conversions.rs` test covers the language's small
//! conversion surface.  This file is deliberately separate: it checks the
//! x86 source module, its checked-in generated Rust, route coverage, scalar
//! lane preservation, destination-width selection, and MXCSR-vs-CVTT rounding.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, CmpOp, RegisterId, RoundMode, RoundSrc};

mod common;
use common::{
    daz_flush, daz_prelude, mxcsr_fold, mxcsr_fold_at, rounding_split_folding, sae_guarded_fold,
    sae_guarded_fold_at, u32_const,
};

const MXCSR: RegisterId = RegisterId::system(512, 0);

fn one(op: MicroOpRef<'static>) -> &'static [MicroOpRef<'static>] {
    Box::leak(Box::new([op]))
}

fn int_to_fp_round(
    dst: u16,
    a: u16,
    to: i64,
    signed: bool,
    raised: u16,
    step: u16,
) -> MicroOpRef<'static> {
    rounding_split_folding(
        MicroOpRef::IntToFpEx {
            dst,
            status: None,
            a,
            to: ImmExprRef::Lit(to),
            signed,
            round: RoundSrc::Embedded,
        },
        MicroOpRef::IntToFpEx {
            dst,
            status: Some(step),
            a,
            to: ImmExprRef::Lit(to),
            signed,
            round: RoundSrc::ControlReg(MXCSR),
        },
        raised,
        step,
    )
}

fn scalar_int_to_fp(source_op: u8, to: i64, signed: bool) -> MicroOpRef<'static> {
    if to == 64 {
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandWidthGe {
                op: source_op,
                n: 64,
            },
            // A 32-bit source widens to a double exactly, so only this arm
            // rounds — and only this arm seeds an accumulator, binds a status,
            // and folds.
            then: Box::leak(Box::new([
                u32_const(5, 0),
                int_to_fp_round(3, 1, to, signed, 5, 6),
                // Slot 2 is free (no `@slot(2)` in this template), so the
                // fold's first binding fills that gap before continuing at 7.
                sae_guarded_fold_at(5, &[2, 7, 8, 9, 10, 11, 12, 13, 14]),
            ])),
            els: one(MicroOpRef::IntToFp {
                dst: 3,
                a: 1,
                to: ImmExprRef::Lit(to),
                signed,
            }),
        }
    } else {
        int_to_fp_round(3, 1, to, signed, 5, 6)
    }
}

fn expected_int_to_fp(route: &str) -> String {
    let is_vex = route.starts_with('V');
    let signed = !route.contains("USI2");
    let to = if route.ends_with("SS") { 32 } else { 64 };
    let ops = if is_vex {
        [
            MicroOpRef::ReadOp {
                dst: 0,
                op: 1,
                w: ImmExprRef::Lit(128),
            },
            MicroOpRef::ReadOp {
                dst: 1,
                op: 2,
                w: ImmExprRef::OperandWidth(2),
            },
            scalar_int_to_fp(2, to, signed),
            MicroOpRef::VInsert {
                dst: 4,
                vec: 0,
                elem: 3,
                lane: ImmExprRef::Lit(0),
            },
            MicroOpRef::WriteMasked {
                op: 0,
                src: 4,
                elem_bits: ImmExprRef::Lit(128),
                lanes: ImmExprRef::Lit(1),
            },
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ]
    } else {
        [
            MicroOpRef::ReadOp {
                dst: 0,
                op: 0,
                w: ImmExprRef::Lit(128),
            },
            MicroOpRef::ReadOp {
                dst: 1,
                op: 1,
                w: ImmExprRef::OperandWidth(1),
            },
            scalar_int_to_fp(1, to, signed),
            MicroOpRef::VInsert {
                dst: 4,
                vec: 0,
                elem: 3,
                lane: ImmExprRef::Lit(0),
            },
            MicroOpRef::WriteOp { op: 0, src: 4 },
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ]
    };
    // A single-precision destination always rounds, so it seeds an
    // accumulator before the split and folds after the write. The
    // double-precision one folds inside its own `>= 64` arm, where
    // `scalar_int_to_fp` already placed it.
    let mut ops = ops.to_vec();
    if to == 32 {
        ops.insert(2, u32_const(5, 0));
        ops.insert(
            ops.len() - 1,
            sae_guarded_fold_at(5, &[2, 7, 8, 9, 10, 11, 12, 13, 14]),
        );
    }
    format!(
        "{}",
        // Both destination widths land at the same count: the
        // single-precision route folds at the top level and the
        // double-precision one inside its `>= 64` arm.
        display_sem_program(&SemProgramRef::new(15, &ops))
    )
}

fn fp_to_int_round(signed: bool, truncating: bool, raised: u16, step: u16) -> MicroOpRef<'static> {
    let round = if truncating {
        RoundSrc::Static(RoundMode::Zero)
    } else {
        RoundSrc::ControlReg(MXCSR)
    };
    rounding_split_folding(
        MicroOpRef::FpToIntEx {
            dst: 2,
            status: None,
            a: 1,
            to: ImmExprRef::DstWidth,
            signed,
            round: RoundSrc::Embedded,
        },
        MicroOpRef::FpToIntEx {
            dst: 2,
            status: Some(step),
            a: 1,
            to: ImmExprRef::DstWidth,
            signed,
            round,
        },
        raised,
        step,
    )
}

fn expected_fp_to_int(route: &str) -> String {
    let from = if route.contains("SH") {
        16
    } else if route.contains("SS") {
        32
    } else {
        64
    };
    let signed = !route.contains("USI");
    let truncating = route.contains("TT");
    // The truncating forms name no rounding control, so their MXCSR.DAZ flush
    // is explicit (slots 5..14); binary16 ignores DAZ, and the MXCSR.RC forms
    // leave DAZ to the environment that resolves their dynamic rounding.
    let flushes = truncating && from != 16;
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 1,
            vec: 0,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(from),
        },
    ];
    if flushes {
        ops.extend(daz_prelude(5, from));
        ops.extend(daz_flush(1, 5, from));
    }
    let fold_base = if flushes { 15 } else { 5 };
    ops.extend([
        u32_const(3, 0),
        fp_to_int_round(signed, truncating, 3, 4),
        MicroOpRef::WriteOp { op: 0, src: 2 },
        sae_guarded_fold(3, fold_base),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    let slots = if flushes { 24 } else { 14 };
    format!("{}", display_sem_program(&SemProgramRef::new(slots, &ops)))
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

fn expected_sse_fp_to_fp(from: i64, to: i64, rounded_conversion: bool) -> String {
    let conversion = if rounded_conversion {
        fp_convert_round(3, 2, from, to, 5, 6)
    } else {
        MicroOpRef::FpConvert {
            dst: 3,
            status: Some(5),
            a: 2,
            from: ImmExprRef::Lit(from),
            to: ImmExprRef::Lit(to),
        }
    };
    let mut ops = vec![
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
        MicroOpRef::VExtract {
            dst: 2,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(from),
        },
        conversion,
        MicroOpRef::VInsert {
            dst: 4,
            vec: 0,
            elem: 3,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 4 },
    ];
    if rounded_conversion {
        ops.insert(3, u32_const(5, 0));
        ops.push(sae_guarded_fold(5, 7));
    } else {
        // The exact widening names no rounding control, so its MXCSR.DAZ flush
        // of the source (slots 6..15) is explicit and precedes the conversion.
        let mut daz = daz_prelude(6, from);
        daz.extend(daz_flush(2, 6, from));
        let conversion_and_tail = ops.split_off(3);
        ops.extend(daz);
        ops.extend(conversion_and_tail);
        // It rounds nothing but still signals, so it binds the status on the
        // conversion itself — no accumulator to seed, and no `{sae}` encoding
        // to guard against.
        ops.extend(mxcsr_fold(5, 16));
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(
            if rounded_conversion { 16 } else { 25 },
            &ops,
        ))
    )
}

fn guarded_scalar(from: i64) -> MicroOpRef<'static> {
    MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(2),
        then: Box::leak(Box::new([
            MicroOpRef::EffAddr { dst: 6, op: 2 },
            MicroOpRef::LoadCond {
                dst: 2,
                addr: 6,
                cond: 15,
                w: ImmExprRef::Lit(from),
            },
        ])),
        els: Box::leak(Box::new([
            MicroOpRef::ReadOp {
                dst: 1,
                op: 2,
                w: ImmExprRef::Lit(128),
            },
            MicroOpRef::VExtract {
                dst: 2,
                vec: 1,
                lane: ImmExprRef::Lit(0),
                elem_bits: ImmExprRef::Lit(from),
            },
        ])),
    }
}

fn expected_vex_fp_to_fp(from: i64, to: i64, rounded_conversion: bool) -> String {
    let conversion = if rounded_conversion {
        fp_convert_round(3, 2, from, to, 19, 20)
    } else {
        MicroOpRef::FpConvert {
            dst: 3,
            status: Some(19),
            a: 2,
            from: ImmExprRef::Lit(from),
            to: ImmExprRef::Lit(to),
        }
    };
    let fallback_zero = Box::leak(Box::new([
        MicroOpRef::Const {
            dst: 16,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(to),
        },
        MicroOpRef::Select {
            dst: 17,
            cond: 15,
            a: 3,
            b: 16,
        },
        MicroOpRef::VInsert {
            dst: 18,
            vec: 0,
            elem: 17,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 18 },
    ]));
    let fallback_merge = Box::leak(Box::new([
        MicroOpRef::VExtract {
            dst: 16,
            vec: 5,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(to),
        },
        MicroOpRef::Select {
            dst: 17,
            cond: 15,
            a: 3,
            b: 16,
        },
        MicroOpRef::VInsert {
            dst: 18,
            vec: 0,
            elem: 17,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 18 },
    ]));
    // The narrowing direction's gate and fold, bound before `ops` so the
    // guard can borrow it: `{sae}`/`{er}` skip it; otherwise the accumulated
    // status is gated by `active` (slot 15) — a masked-off lane 0 is not
    // converted, so it raises nothing — and folded.
    let mut rounded_fold = vec![
        u32_const(21, 0),
        MicroOpRef::Select {
            dst: 19,
            cond: 15,
            a: 19,
            b: 21,
        },
    ];
    rounded_fold.extend(mxcsr_fold_at(19, &[4, 7, 8, 9, 10, 22, 23, 24, 25]));
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 5,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadWriteMask {
            dst: 11,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 12,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 13,
            op: BinOp::And,
            a: 11,
            b: 12,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 14,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Cmp {
            dst: 15,
            op: CmpOp::Ne,
            a: 13,
            b: 14,
        },
        guarded_scalar(from),
        conversion,
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: fallback_zero,
            els: fallback_merge,
        },
    ];
    if rounded_conversion {
        // The fold's own bindings fill the gaps the pins left —
        // 4, 7..10 — before continuing past the accumulator.
        ops.insert(8, u32_const(19, 0));
        ops.push(MicroOpRef::StaticIf {
            pred: BuildPred::SuppressAllExceptions,
            then: &[],
            els: &rounded_fold,
        });
    } else {
        // The exact widening binds its status on the conversion itself, so it
        // needs no accumulator — it is gated and folded immediately after,
        // before the mask blend.
        ops.insert(9, u32_const(20, 0));
        ops.insert(
            10,
            MicroOpRef::Select {
                dst: 21,
                cond: 15,
                a: 19,
                b: 20,
            },
        );
        ops.insert(
            11,
            sae_guarded_fold_at(21, &[4, 7, 8, 9, 10, 32, 33, 34, 35]),
        );
        // The MXCSR.DAZ flush of the loaded source (pinned at 22..31) sits
        // between the source selection and the conversion.
        let mut daz = daz_prelude(22, from);
        daz.extend(daz_flush(2, 22, from));
        let conversion_and_tail = ops.split_off(8);
        ops.extend(daz);
        ops.extend(conversion_and_tail);
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    let slots = if rounded_conversion { 26 } else { 36 };
    format!("{}", display_sem_program(&SemProgramRef::new(slots, &ops)))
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

fn source_and_unit() -> (PathBuf, String, archsem_lang::CompiledUnit) {
    let root = repo_root();
    let path = root.join("semantics/x86/scalar_conversions.asem");
    let source = std::fs::read_to_string(&path).expect("read scalar_conversions.asem");
    let unit = archsem_lang::compile_with_loader(
        "scalar_conversions.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "scalar_conversions.asem",
            &root.join("semantics/x86/scalar_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("scalar_conversions.asem must compile:\n{}", d.render()));
    (path, source, unit)
}

#[test]
fn scalar_conversions_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source_path = root.join("semantics/x86/scalar_conversions.asem");
    let source = std::fs::read_to_string(&source_path).expect("read scalar_conversions.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/scalar_conversions_programs.rs"),
    )
    .expect("read scalar_conversions_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "scalar_conversions.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "scalar_conversions.asem",
            &root.join("semantics/x86/scalar_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("scalar_conversions.asem must emit:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated scalar conversion module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_matches_the_canonical_scalar_micro_op_stream() {
    let (_, _, unit) = source_and_unit();
    for program in &unit.programs {
        let expected = if program.route.ends_with("SS2SD") {
            if program.route.starts_with('V') {
                expected_vex_fp_to_fp(32, 64, false)
            } else {
                expected_sse_fp_to_fp(32, 64, false)
            }
        } else if program.route.ends_with("SD2SS") {
            if program.route.starts_with('V') {
                expected_vex_fp_to_fp(64, 32, true)
            } else {
                expected_sse_fp_to_fp(64, 32, true)
            }
        } else if program.route.contains("2SI") || program.route.contains("2USI") {
            expected_fp_to_int(&program.route)
        } else {
            expected_int_to_fp(&program.route)
        };
        assert_eq!(
            display_sem_program(&program.program.as_program()).to_string(),
            expected,
            "{} differs from its canonical scalar stream",
            program.route
        );
    }
}

#[test]
fn every_supported_scalar_route_has_the_expected_shape() {
    let (_, _, unit) = source_and_unit();
    let expected = [
        "CVTSS2SD",
        "CVTSD2SS",
        "VCVTSS2SD",
        "VCVTSD2SS",
        "CVTSI2SS",
        "CVTSI2SD",
        "VCVTSI2SS",
        "VCVTSI2SD",
        "VCVTUSI2SS",
        "VCVTUSI2SD",
        "CVTSS2SI",
        "CVTSD2SI",
        "CVTTSS2SI",
        "CVTTSD2SI",
        "VCVTSS2SI",
        "VCVTSD2SI",
        "VCVTTSS2SI",
        "VCVTTSD2SI",
        "VCVTSS2USI",
        "VCVTSD2USI",
        "VCVTTSS2USI",
        "VCVTTSD2USI",
        "VCVTSH2SI",
        "VCVTSH2USI",
        "VCVTTSH2SI",
        "VCVTTSH2USI",
    ];

    assert_eq!(unit.programs.len(), expected.len());
    for route in expected {
        assert!(
            unit.programs.iter().any(|program| program.route == route),
            "missing generated route {route}"
        );
    }

    for program in &unit.programs {
        let ops = program.program.ops();
        if matches!(program.route.as_str(), "CVTSS2SD" | "CVTSD2SS") {
            // Both fold now: CVTSD2SS narrows and rounds, CVTSS2SD widens
            // exactly and rounds nothing but still signals on an sNaN or
            // subnormal operand, and flushes its source under MXCSR.DAZ.
            let slots = if program.route == "CVTSD2SS" { 16 } else { 25 };
            assert_eq!(
                program.program.slot_count(),
                slots,
                "{} slots",
                program.route
            );
            assert!(matches!(ops[0], MicroOpRef::ReadOp { op: 0, .. }));
            assert!(matches!(ops[1], MicroOpRef::ReadOp { op: 1, .. }));
            assert!(matches!(
                ops[2],
                MicroOpRef::VExtract {
                    lane: ImmExprRef::Lit(0),
                    ..
                }
            ));
            // The accumulator seed sits between the extract and the split when
            // the route rounds, so the insert is found rather than indexed.
            assert!(
                ops.iter()
                    .any(|op| matches!(op, MicroOpRef::VInsert { .. })),
                "{} has no lane insert",
                program.route
            );
            assert!(
                ops.iter()
                    .any(|op| matches!(op, MicroOpRef::WriteOp { op: 0, .. })),
                "{} never writes its destination",
                program.route
            );
        } else if matches!(program.route.as_str(), "VCVTSS2SD" | "VCVTSD2SS") {
            // As above: both fold, only the narrowing direction rounds, and
            // only the widening one carries its own DAZ flush.
            let slots = if program.route == "VCVTSD2SS" { 26 } else { 36 };
            assert_eq!(
                program.program.slot_count(),
                slots,
                "{} slots",
                program.route
            );
            assert!(matches!(ops[0], MicroOpRef::ReadOp { op: 0, .. }));
            assert!(matches!(ops[1], MicroOpRef::ReadOp { op: 1, .. }));
            assert!(matches!(ops[2], MicroOpRef::ReadWriteMask { .. }));
            assert!(matches!(
                ops[7],
                MicroOpRef::StaticIf {
                    pred: BuildPred::OperandIsMemory(2),
                    ..
                }
            ));
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    MicroOpRef::FpConvert { .. }
                        | MicroOpRef::StaticIf {
                            pred: BuildPred::HasEmbeddedRounding,
                            ..
                        }
                )),
                "{} has no conversion",
                program.route
            );
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    MicroOpRef::StaticIf {
                        pred: BuildPred::MaskZeroing,
                        ..
                    }
                )),
                "{} has no zeroing-mask split",
                program.route
            );
        } else if program.route.contains("2SI") || program.route.contains("2USI") {
            // Every FP-to-integer route folds: the conversion raises Invalid
            // and Precision whichever rounding mode it uses. The truncating
            // binary32/64 routes add their explicit MXCSR.DAZ flush.
            let flushes = program.route.contains("TT") && !program.route.contains("SH");
            let slots = if flushes { 24 } else { 14 };
            assert_eq!(
                program.program.slot_count(),
                slots,
                "{} slots",
                program.route
            );
            assert!(matches!(ops[0], MicroOpRef::ReadOp { op: 1, .. }));
            assert!(matches!(
                ops[1],
                MicroOpRef::VExtract {
                    lane: ImmExprRef::Lit(0),
                    ..
                }
            ));
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    MicroOpRef::StaticIf {
                        pred: BuildPred::HasEmbeddedRounding,
                        ..
                    }
                )),
                "{} must retain the embedded-rounding decision",
                program.route
            );
            assert!(
                ops.iter()
                    .any(|op| matches!(op, MicroOpRef::WriteOp { op: 0, .. })),
                "{} never writes its destination",
                program.route
            );
        } else if program.route.contains("SI2") || program.route.contains("USI2") {
            // Every integer-to-FP route now carries the fold: the
            // single-precision ones always round, and the double-precision ones
            // round on their 64-bit-source arm.
            assert_eq!(program.program.slot_count(), 15, "{} slots", program.route);
            if program.route.starts_with('V') {
                assert!(matches!(ops[0], MicroOpRef::ReadOp { op: 1, .. }));
                assert!(matches!(ops[1], MicroOpRef::ReadOp { op: 2, .. }));
            } else {
                assert!(matches!(ops[0], MicroOpRef::ReadOp { op: 0, .. }));
                assert!(matches!(ops[1], MicroOpRef::ReadOp { op: 1, .. }));
            }
            assert!(
                ops.iter()
                    .any(|op| matches!(op, MicroOpRef::StaticIf { .. })),
                "{} must retain the MXCSR/embedded rounding decision",
                program.route
            );
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    MicroOpRef::VInsert {
                        lane: ImmExprRef::Lit(0),
                        ..
                    }
                )),
                "{} has no lane-zero insert",
                program.route
            );
            if program.route.starts_with('V') {
                assert!(
                    ops.iter().any(|op| matches!(
                        op,
                        MicroOpRef::WriteMasked {
                            op: 0,
                            elem_bits: ImmExprRef::Lit(128),
                            lanes: ImmExprRef::Lit(1),
                            ..
                        }
                    )),
                    "{} has no masked write",
                    program.route
                );
            } else {
                assert!(
                    ops.iter()
                        .any(|op| matches!(op, MicroOpRef::WriteOp { op: 0, .. })),
                    "{} never writes its destination",
                    program.route
                );
            }
        } else {
            assert_eq!(program.program.slot_count(), 19, "{} slots", program.route);
            assert!(matches!(ops[0], MicroOpRef::ReadOp { op: 0, .. }));
            assert!(matches!(ops[1], MicroOpRef::ReadOp { op: 1, .. }));
            assert!(matches!(ops[2], MicroOpRef::ReadWriteMask { .. }));
            assert!(matches!(
                ops[7],
                MicroOpRef::StaticIf {
                    pred: BuildPred::OperandIsMemory(2),
                    ..
                }
            ));
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    MicroOpRef::StaticIf {
                        pred: BuildPred::MaskZeroing,
                        ..
                    }
                )),
                "{} has no zeroing-mask split",
                program.route
            );
        }
    }
}

#[test]
fn scalar_integer_sources_preserve_exact_rounding_and_lane_form() {
    let (_, _, unit) = source_and_unit();

    // The handwritten macros attach MXCSR to the conversion itself, and that is
    // still how the *rounding* dependency is expressed: a separate `read reg`
    // for the rounding mode would change both the micro-op shape and the
    // inferred dependency. The one explicit read of the register is the sticky
    // exception fold's read-modify-write; an integer source has no denormal
    // for MXCSR.DAZ to flush, so no route below reads it for anything else.
    fn mxcsr_accesses(ops: &[MicroOpRef<'_>], mxcsr: RegisterId, counts: &mut (usize, usize)) {
        for op in ops {
            match op {
                MicroOpRef::ReadReg {
                    reg: archsem_core::vm::RegRef::Named(id),
                    ..
                } if *id == mxcsr => counts.0 += 1,
                MicroOpRef::WriteReg {
                    reg: archsem_core::vm::RegRef::Named(id),
                    ..
                } if *id == mxcsr => counts.1 += 1,
                MicroOpRef::StaticIf { then, els, .. } => {
                    mxcsr_accesses(then, mxcsr, counts);
                    mxcsr_accesses(els, mxcsr, counts);
                }
                MicroOpRef::Unroll { body, .. } => mxcsr_accesses(body, mxcsr, counts),
                _ => {}
            }
        }
    }
    fn rounding_register(ops: &[MicroOpRef<'_>]) -> Option<RegisterId> {
        ops.iter().find_map(|op| match op {
            MicroOpRef::IntToFpEx {
                round: RoundSrc::ControlReg(id),
                ..
            } => Some(*id),
            MicroOpRef::StaticIf { then, els, .. } => {
                rounding_register(then).or_else(|| rounding_register(els))
            }
            _ => None,
        })
    }

    for program in &unit.programs {
        if !(program.route.contains("SI2") || program.route.contains("USI2")) {
            continue;
        }
        let ops = program.program.ops();
        let mxcsr = rounding_register(ops)
            .unwrap_or_else(|| panic!("{} rounds under no control register", program.route));
        let mut counts = (0, 0);
        mxcsr_accesses(ops, mxcsr, &mut counts);
        assert_eq!(
            counts,
            (1, 1),
            "{}: MXCSR is read and written once, by the exception fold",
            program.route
        );
    }

    for program in &unit.programs {
        if !(program.route.contains("SI2") || program.route.contains("USI2")) {
            continue;
        }
        let ops = program.program.ops();
        let is_unsigned = program.route.contains("USI2");
        let expected_to = if program.route.ends_with("SS") {
            32
        } else {
            64
        };
        let expected_source_op = if program.route.starts_with('V') { 2 } else { 1 };

        assert!(matches!(
            ops[0],
            MicroOpRef::ReadOp {
                op,
                w: ImmExprRef::Lit(128),
                ..
            } if op == if program.route.starts_with('V') { 1 } else { 0 }
        ));
        assert!(matches!(ops[1], MicroOpRef::ReadOp { op, .. } if op == expected_source_op));

        // The accumulator seed may precede the split, so search for it.
        let Some(MicroOpRef::StaticIf { pred, then, els }) = ops
            .iter()
            .find(|op| matches!(op, MicroOpRef::StaticIf { .. }))
        else {
            panic!(
                "{} must retain an explicit integer-to-FP rounding split",
                program.route
            );
        };

        if expected_to == 32 {
            assert!(matches!(pred, BuildPred::HasEmbeddedRounding));
            assert!(matches!(
                then[0],
                MicroOpRef::IntToFpEx {
                    to: ImmExprRef::Lit(32),
                    signed,
                    round: RoundSrc::Embedded,
                    ..
                } if signed != is_unsigned
            ));
            assert!(matches!(
                els[0],
                MicroOpRef::IntToFpEx {
                    to: ImmExprRef::Lit(32),
                    signed,
                    round: RoundSrc::ControlReg(_),
                    ..
                } if signed != is_unsigned
            ));
        } else {
            assert!(matches!(
                pred,
                BuildPred::OperandWidthGe { op, n: 64 } if *op == expected_source_op
            ));
            let MicroOpRef::StaticIf {
                pred: nested_pred,
                then: nested_then,
                els: nested_els,
            } = then
                .iter()
                .find(|op| matches!(op, MicroOpRef::StaticIf { .. }))
                // The arm now opens with the accumulator seed, so the nested
                // rounding split is found rather than indexed.
                .unwrap_or_else(|| {
                    panic!(
                        "{} qword-to-double path must retain embedded rounding",
                        program.route
                    )
                })
            else {
                unreachable!()
            };
            assert!(matches!(nested_pred, BuildPred::HasEmbeddedRounding));
            assert!(matches!(
                nested_then[0],
                MicroOpRef::IntToFpEx {
                    to: ImmExprRef::Lit(64),
                    signed,
                    round: RoundSrc::Embedded,
                    ..
                } if signed != is_unsigned
            ));
            assert!(matches!(
                nested_els[0],
                MicroOpRef::IntToFpEx {
                    to: ImmExprRef::Lit(64),
                    signed,
                    round: RoundSrc::ControlReg(_),
                    ..
                } if signed != is_unsigned
            ));
            assert!(matches!(
                els[0],
                MicroOpRef::IntToFp {
                    to: ImmExprRef::Lit(64),
                    signed,
                    ..
                } if signed != is_unsigned
            ));
        }

        if program.route.starts_with('V') {
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    MicroOpRef::WriteMasked {
                        op: 0,
                        elem_bits: ImmExprRef::Lit(128),
                        lanes: ImmExprRef::Lit(1),
                        ..
                    }
                )),
                "{} has no masked write",
                program.route
            );
        } else {
            assert!(
                ops.iter()
                    .any(|op| matches!(op, MicroOpRef::WriteOp { op: 0, .. })),
                "{} never writes its destination",
                program.route
            );
        }
    }
}

#[test]
fn scalar_integer_destinations_preserve_source_width_and_rounding_kind() {
    let (_, _, unit) = source_and_unit();
    for program in &unit.programs {
        if !(program.route.contains("2SI") || program.route.contains("2USI")) {
            continue;
        }
        let ops = program.program.ops();
        let ImmExprRef::Lit(element_bits) = (match ops[1] {
            MicroOpRef::VExtract { elem_bits, .. } => elem_bits,
            other => panic!("{} has unexpected extract: {other:?}", program.route),
        }) else {
            panic!("{} has a nonliteral scalar width", program.route);
        };
        let expected_bits = if program.route.contains("SH") {
            16
        } else if program.route.contains("SS") {
            32
        } else {
            64
        };
        assert_eq!(
            element_bits, expected_bits,
            "{} source width",
            program.route
        );

        // The accumulator `Const` is seeded before the conversion, so the split
        // is no longer at a fixed index.
        let Some(MicroOpRef::StaticIf { then, els, .. }) = ops
            .iter()
            .find(|op| matches!(op, MicroOpRef::StaticIf { .. }))
        else {
            panic!("{} has no rounding split", program.route);
        };
        assert!(matches!(
            then[0],
            MicroOpRef::FpToIntEx {
                round: RoundSrc::Embedded,
                ..
            }
        ));
        if program.route.contains("TT") {
            assert!(matches!(
                els[0],
                MicroOpRef::FpToIntEx {
                    round: RoundSrc::Static(archsem_core::RoundMode::Zero),
                    ..
                }
            ));
        } else {
            assert!(matches!(
                els[0],
                MicroOpRef::FpToIntEx {
                    round: RoundSrc::ControlReg(_),
                    ..
                }
            ));
        }
    }
}

#[test]
fn fp_width_routes_are_explicit_and_f16c_stays_out() {
    let (_, source, unit) = source_and_unit();
    for route in ["CVTSS2SD", "CVTSD2SS", "VCVTSS2SD", "VCVTSD2SS"] {
        assert!(
            unit.programs.iter().any(|program| program.route == route),
            "missing generated FP-width route {route}"
        );
    }
    assert!(
        !source.contains("VCVTPH2PS"),
        "F16C must stay out of this family"
    );
}

#[test]
fn generated_display_contains_the_expected_conversion_micro_ops() {
    let (_, _, unit) = source_and_unit();
    for program in &unit.programs {
        let rendered = display_sem_program(&program.program.as_program()).to_string();
        if program.route.contains("2SI") || program.route.contains("2USI") {
            assert!(
                rendered.contains("VExtract"),
                "{} lacks scalar extraction",
                program.route
            );
            assert!(
                rendered.contains("FpToInt"),
                "{} lacks FP→integer conversion",
                program.route
            );
        } else if program.route.contains("SI2") || program.route.contains("USI2") {
            assert!(
                rendered.contains("IntToFp"),
                "{} lacks integer→FP conversion",
                program.route
            );
            assert!(
                rendered.contains("VInsert"),
                "{} lacks lane insertion",
                program.route
            );
        } else {
            assert!(
                rendered.contains("FpConvert"),
                "{} lacks FP-width conversion",
                program.route
            );
        }
    }
}
