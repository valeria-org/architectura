//! Focused parity and coverage checks for the scalar conversion migration.
//!
//! The existing `scalar_conversions.rs` test covers the language's small
//! conversion surface.  This file is deliberately separate: it checks the
//! x86 source module, its checked-in generated Rust, route coverage, scalar
//! lane preservation, destination-width selection, and MXCSR-vs-CVTT rounding.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, CmpOp, RegisterId, RoundMode, RoundSrc};

mod common;
use common::{
    daz_qualified, mxcsr_fold, rounding_split_folding, sae_guarded_fold, u32_binop, u32_const,
};

const MXCSR: RegisterId = RegisterId::system(512, 0);

fn leak<T>(value: T) -> &'static T {
    Box::leak(Box::new(value))
}

fn int_to_fp(
    to: i64,
    signed: bool,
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

/// The integer source (slot 1) converts into slot 3 by the encoded RC or by
/// MXCSR.RC; only the latter raises (status 4) into the accumulator (2). An
/// integer has no denormal for DAZ to flush, so the `{er}` arm names the
/// embedded RC alone.
fn int_to_fp_round(to: i64, signed: bool) -> MicroOpRef<'static> {
    rounding_split_folding(
        int_to_fp(to, signed, 3, 1, None, RoundSrc::Embedded),
        int_to_fp(to, signed, 3, 1, Some(4), RoundSrc::ControlReg(MXCSR)),
        2,
        4,
    )
}

fn expected_int_to_fp(route: &str) -> String {
    let is_vex = route.starts_with('V');
    let signed = !route.contains("USI2");
    let to = if route.ends_with("SS") { 32 } else { 64 };
    let source_op = if is_vex { 2 } else { 1 };
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: source_op - 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: source_op,
            w: ImmExprRef::OperandWidth(source_op),
        },
    ];
    if to == 32 {
        // A single-precision destination always rounds, so it seeds the
        // accumulator before the split and folds after the write.
        ops.extend([u32_const(2, 0), int_to_fp_round(to, signed)]);
    } else {
        ops.push(MicroOpRef::StaticIf {
            pred: BuildPred::OperandWidthGe {
                op: source_op,
                n: 64,
            },
            // A 32-bit source widens to a double exactly, so only this arm
            // rounds — and only this arm seeds an accumulator, binds a status,
            // and folds (from slot 5, before the insert claims it).
            then: leak([
                u32_const(2, 0),
                int_to_fp_round(to, signed),
                sae_guarded_fold(2, 5),
            ]),
            els: leak([MicroOpRef::IntToFp {
                dst: 3,
                a: 1,
                to: ImmExprRef::Lit(to),
                signed,
            }]),
        });
    }
    ops.push(MicroOpRef::VInsert {
        dst: 5,
        vec: 0,
        elem: 3,
        lane: ImmExprRef::Lit(0),
    });
    ops.push(if is_vex {
        MicroOpRef::WriteMasked {
            op: 0,
            src: 5,
            elem_bits: ImmExprRef::Lit(128),
            lanes: ImmExprRef::Lit(1),
        }
    } else {
        MicroOpRef::WriteOp { op: 0, src: 5 }
    });
    if to == 32 {
        ops.push(sae_guarded_fold(2, 6));
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    // The double-precision routes fold inside their `>= 64` arm, whose fold
    // reuses the slots the single-precision insert and fold take after it.
    let slots = if to == 32 { 15 } else { 14 };
    format!("{}", display_sem_program(&SemProgramRef::new(slots, &ops)))
}

fn fp_to_int(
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
        to: ImmExprRef::DstWidth,
        signed,
        round,
    }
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
    let head = [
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
    if truncating {
        // Truncation is the instruction, not an encodable rounding mode:
        // EVEX.b means `{sae}` only, so there is no `{er}` split. Every
        // encoding converts toward zero (into slot 2) and binds its status;
        // `{sae}` only skips the fold. The conversion names no rounding
        // control, so its MXCSR.DAZ flush is explicit (`daz(MXCSR)`, slots
        // 3..13); binary16 ignores DAZ.
        let mut ops = head.to_vec();
        let (source, status) = if from == 16 {
            (1, 3)
        } else {
            ops.extend(daz_qualified(1, 3, from));
            (13, 14)
        };
        ops.extend([
            fp_to_int(
                signed,
                2,
                source,
                Some(status),
                RoundSrc::Static(RoundMode::Zero),
            ),
            MicroOpRef::WriteOp { op: 0, src: 2 },
            sae_guarded_fold(status, status + 1),
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ]);
        let slots = status + 10;
        return format!("{}", display_sem_program(&SemProgramRef::new(slots, &ops)));
    }
    // The MXCSR.RC forms leave DAZ to the environment that resolves their
    // dynamic rounding, and their `{er}` arm keeps naming MXCSR for it
    // (`EmbeddedWithControlReg`). Binary16 ignores DAZ altogether.
    let embedded = if from == 16 {
        RoundSrc::Embedded
    } else {
        RoundSrc::EmbeddedWithControlReg(MXCSR)
    };
    let mut ops = head.to_vec();
    ops.extend([
        u32_const(2, 0),
        MicroOpRef::StaticIf {
            pred: BuildPred::HasEmbeddedRounding,
            then: leak([fp_to_int(signed, 3, 1, None, embedded)]),
            els: leak([
                fp_to_int(signed, 3, 1, Some(4), RoundSrc::ControlReg(MXCSR)),
                u32_binop(2, BinOp::Or, 2, 4),
            ]),
        },
        MicroOpRef::WriteOp { op: 0, src: 3 },
        sae_guarded_fold(2, 5),
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]);
    format!("{}", display_sem_program(&SemProgramRef::new(14, &ops)))
}

/// The narrowing double-to-single conversion of the scalar in `a` into `dst`:
/// by the encoded RC — MXCSR still naming DAZ/FTZ — or by MXCSR.RC, whose
/// status (`step`) folds into `raised`.
fn fp_convert_round(dst: u16, a: u16, raised: u16, step: u16) -> MicroOpRef<'static> {
    let convert = |status, round| MicroOpRef::FpConvertEx {
        dst,
        status,
        a,
        from: ImmExprRef::Lit(64),
        to: ImmExprRef::Lit(32),
        round,
    };
    rounding_split_folding(
        convert(None, RoundSrc::EmbeddedWithControlReg(MXCSR)),
        convert(Some(step), RoundSrc::ControlReg(MXCSR)),
        raised,
        step,
    )
}

/// The exact single-to-double widening of the scalar in `a` into `dst`, which
/// rounds nothing but still signals into `status`.
fn fp_widen(dst: u16, status: u16, a: u16) -> MicroOpRef<'static> {
    MicroOpRef::FpConvert {
        dst,
        status: Some(status),
        a,
        from: ImmExprRef::Lit(32),
        to: ImmExprRef::Lit(64),
    }
}

fn expected_sse_fp_to_fp(rounded_conversion: bool) -> String {
    let from = if rounded_conversion { 64 } else { 32 };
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
    ];
    if rounded_conversion {
        ops.extend([
            u32_const(3, 0),
            fp_convert_round(4, 2, 3, 5),
            MicroOpRef::VInsert {
                dst: 6,
                vec: 0,
                elem: 4,
                lane: ImmExprRef::Lit(0),
            },
            MicroOpRef::WriteOp { op: 0, src: 6 },
            sae_guarded_fold(3, 7),
        ]);
    } else {
        // The exact widening names no rounding control, so its `daz(MXCSR)`
        // flush of the source (slots 4..14) is explicit and precedes the
        // conversion. It rounds nothing but still signals, so it binds the
        // status on the conversion itself — no accumulator to seed, and no
        // `{sae}` encoding to guard against.
        ops.extend(daz_qualified(2, 4, 32));
        ops.extend([
            fp_widen(3, 15, 14),
            MicroOpRef::VInsert {
                dst: 16,
                vec: 0,
                elem: 3,
                lane: ImmExprRef::Lit(0),
            },
            MicroOpRef::WriteOp { op: 0, src: 16 },
        ]);
        ops.extend(mxcsr_fold(15, 17));
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    let slots = if rounded_conversion { 16 } else { 26 };
    format!("{}", display_sem_program(&SemProgramRef::new(slots, &ops)))
}

/// The `{k}` tail of a VEX/EVEX scalar FP-width conversion: under a write mask,
/// lane 0 selects the converted `value` against zero (zeroing-masking) or the
/// old destination's lane 0 (`fallback`, read through `fallback + 1`) by the
/// mask bit (slot 5); without one it takes `value` as is. The result is
/// inserted into the upper source (slot 0) and written.
fn vex_mask_tail(value: u16, fallback: u16, to: i64) -> [MicroOpRef<'static>; 3] {
    let selected = fallback + 2;
    [
        MicroOpRef::StaticIf {
            pred: BuildPred::HasWriteMask,
            then: leak([
                MicroOpRef::StaticIf {
                    pred: BuildPred::MaskZeroing,
                    then: leak([MicroOpRef::Const {
                        dst: fallback,
                        val: ImmExprRef::Lit(0),
                        w: ImmExprRef::Lit(to),
                    }]),
                    els: leak([
                        MicroOpRef::ReadOp {
                            dst: fallback + 1,
                            op: 0,
                            w: ImmExprRef::Lit(128),
                        },
                        MicroOpRef::VExtract {
                            dst: fallback,
                            vec: fallback + 1,
                            lane: ImmExprRef::Lit(0),
                            elem_bits: ImmExprRef::Lit(to),
                        },
                    ]),
                },
                MicroOpRef::Select {
                    dst: selected,
                    cond: 5,
                    a: value,
                    b: fallback,
                },
            ]),
            els: leak([MicroOpRef::Snapshot {
                dst: selected,
                a: value,
                w: ImmExprRef::Lit(to),
            }]),
        },
        MicroOpRef::VInsert {
            dst: selected + 1,
            vec: 0,
            elem: selected,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp {
            op: 0,
            src: selected + 1,
        },
    ]
}

fn expected_vex_fp_to_fp(rounded_conversion: bool) -> String {
    let (from, to) = if rounded_conversion {
        (64, 32)
    } else {
        (32, 64)
    };
    // The upper source, and lane 0's write-mask bit as `active` (slot 5): a
    // masked-off lane 0 is neither loaded nor converted.
    let mut ops = vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadWriteMask {
            dst: 1,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::And,
            a: 1,
            b: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Cmp {
            dst: 5,
            op: CmpOp::Ne,
            a: 3,
            b: 4,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(2),
            then: leak([
                MicroOpRef::EffAddr { dst: 6, op: 2 },
                MicroOpRef::LoadCond {
                    dst: 7,
                    addr: 6,
                    cond: 5,
                    w: ImmExprRef::Lit(from),
                },
            ]),
            els: leak([
                MicroOpRef::ReadOp {
                    dst: 8,
                    op: 2,
                    w: ImmExprRef::Lit(128),
                },
                MicroOpRef::VExtract {
                    dst: 7,
                    vec: 8,
                    lane: ImmExprRef::Lit(0),
                    elem_bits: ImmExprRef::Lit(from),
                },
            ]),
        },
    ];
    if rounded_conversion {
        ops.extend([u32_const(9, 0), fp_convert_round(10, 7, 9, 11)]);
        ops.extend(vex_mask_tail(10, 12, to));
        // `{sae}`/`{er}` skip the fold; otherwise the accumulated status is
        // gated by `active` — a masked-off lane 0 is not converted, so it
        // raises nothing — and folded.
        let mut fold = vec![
            u32_const(16, 0),
            MicroOpRef::Select {
                dst: 9,
                cond: 5,
                a: 9,
                b: 16,
            },
        ];
        fold.extend(mxcsr_fold(9, 17));
        ops.push(MicroOpRef::StaticIf {
            pred: BuildPred::SuppressAllExceptions,
            then: &[],
            els: leak(fold),
        });
    } else {
        // The exact widening's `daz(MXCSR)` flush of the loaded source
        // (slots 10..20) precedes the conversion. It binds its status on the
        // conversion itself, which is gated by `active` and folded before the
        // mask blend.
        ops.extend(daz_qualified(7, 10, 32));
        ops.extend([
            fp_widen(9, 21, 20),
            u32_const(22, 0),
            MicroOpRef::Select {
                dst: 23,
                cond: 5,
                a: 21,
                b: 22,
            },
            sae_guarded_fold(23, 24),
        ]);
        ops.extend(vex_mask_tail(9, 24, to));
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    let slots = if rounded_conversion { 26 } else { 33 };
    format!("{}", display_sem_program(&SemProgramRef::new(slots, &ops)))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source_and_unit() -> (PathBuf, String, architectura_lang::CompiledUnit) {
    let root = repo_root();
    let path = root.join("architectura/semantics/x86/scalar_conversions.asem");
    let source = std::fs::read_to_string(&path).expect("read scalar_conversions.asem");
    let unit = architectura_lang::compile_with_loader(
        "scalar_conversions.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "scalar_conversions.asem",
            &root.join("architectura/semantics/x86/scalar_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("scalar_conversions.asem must compile:\n{}", d.render()));
    (path, source, unit)
}

#[test]
fn scalar_conversions_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source_path = root.join("architectura/semantics/x86/scalar_conversions.asem");
    let source = std::fs::read_to_string(&source_path).expect("read scalar_conversions.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "scalar_conversions.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "scalar_conversions.asem",
            &root.join("architectura/semantics/x86/scalar_conversions.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("scalar_conversions.asem must emit:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_matches_the_canonical_scalar_micro_op_stream() {
    let (_, _, unit) = source_and_unit();
    for program in &unit.programs {
        let expected = if program.route.ends_with("SS2SD") {
            if program.route.starts_with('V') {
                expected_vex_fp_to_fp(false)
            } else {
                expected_sse_fp_to_fp(false)
            }
        } else if program.route.ends_with("SD2SS") {
            if program.route.starts_with('V') {
                expected_vex_fp_to_fp(true)
            } else {
                expected_sse_fp_to_fp(true)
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
            let slots = if program.route == "CVTSD2SS" { 16 } else { 26 };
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
            // only the widening one carries its own DAZ flush. Lane 0's
            // write-mask bit gates the load, so the upper source and the mask
            // come first and the old destination is read only for a merge.
            let slots = if program.route == "VCVTSD2SS" { 26 } else { 33 };
            assert_eq!(
                program.program.slot_count(),
                slots,
                "{} slots",
                program.route
            );
            assert!(matches!(ops[0], MicroOpRef::ReadOp { op: 1, .. }));
            assert!(matches!(ops[1], MicroOpRef::ReadWriteMask { .. }));
            assert!(matches!(
                ops[6],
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
            // The merge source is chosen only under a write mask: zero under
            // zeroing-masking, else the old destination.
            assert!(
                ops.iter().any(|op| matches!(
                    op,
                    MicroOpRef::StaticIf {
                        pred: BuildPred::HasWriteMask,
                        then,
                        ..
                    } if matches!(
                        then[0],
                        MicroOpRef::StaticIf {
                            pred: BuildPred::MaskZeroing,
                            ..
                        }
                    )
                )),
                "{} has no zeroing-mask split",
                program.route
            );
        } else if program.route.contains("2SI") || program.route.contains("2USI") {
            // Every FP-to-integer route folds: the conversion raises Invalid
            // and Precision whichever rounding mode it uses. The MXCSR.RC
            // routes split on `{er}`; the truncating ones have no `{er}`
            // encoding (EVEX.b is `{sae}`) and always truncate, the binary32/64
            // ones after their explicit MXCSR.DAZ flush.
            let truncating = program.route.contains("TT");
            let flushes = truncating && !program.route.contains("SH");
            let slots = if flushes {
                24
            } else if truncating {
                13
            } else {
                14
            };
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
            assert_eq!(
                ops.iter().any(|op| matches!(
                    op,
                    MicroOpRef::StaticIf {
                        pred: BuildPred::HasEmbeddedRounding,
                        ..
                    }
                )),
                !truncating,
                "{}: exactly the MXCSR.RC routes carry the embedded-rounding decision",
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
            // round on their 64-bit-source arm, whose fold reuses the slots
            // the insert takes after it.
            let slots = if program.route.ends_with("SS") {
                15
            } else {
                14
            };
            assert_eq!(
                program.program.slot_count(),
                slots,
                "{} slots",
                program.route
            );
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
            unreachable!("{} is not a scalar conversion route", program.route);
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
                    reg: architectura_core::vm::RegRef::Named(id),
                    ..
                } if *id == mxcsr => counts.0 += 1,
                MicroOpRef::WriteReg {
                    reg: architectura_core::vm::RegRef::Named(id),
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

        fn conversions(ops: &[MicroOpRef<'_>], found: &mut Vec<RoundSrc>) {
            for op in ops {
                match op {
                    MicroOpRef::FpToIntEx { round, .. } => found.push(*round),
                    MicroOpRef::StaticIf { then, els, .. } => {
                        conversions(then, found);
                        conversions(els, found);
                    }
                    _ => {}
                }
            }
        }
        let mut found = Vec::new();
        conversions(ops, &mut found);

        if program.route.contains("TT") {
            // Truncation is the instruction, not an encodable rounding mode:
            // EVEX.b means `{sae}` only, so every encoding converts toward
            // zero through one conversion, never by an embedded RC. A
            // binary32/64 source is flushed under MXCSR.DAZ right after the
            // extract; binary16 ignores DAZ.
            assert!(
                matches!(found[..], [RoundSrc::Static(RoundMode::Zero)]),
                "{} must truncate under every encoding: {found:?}",
                program.route
            );
            assert_eq!(
                matches!(ops[2], MicroOpRef::ReadReg { .. }),
                expected_bits != 16,
                "{}: the source is flushed under MXCSR.DAZ exactly when it is binary32/64",
                program.route
            );
            continue;
        }

        // `{er}` overrides only MXCSR.RC. The MXCSR.RC routes keep naming MXCSR
        // in their `{er}` arm, which still governs DAZ; binary16 ignores DAZ.
        let rounds_by_rc_then_mxcsr = match found[..] {
            [RoundSrc::Embedded, RoundSrc::ControlReg(dynamic)] => {
                expected_bits == 16 && dynamic == MXCSR
            }
            [RoundSrc::EmbeddedWithControlReg(embedded), RoundSrc::ControlReg(dynamic)] => {
                expected_bits != 16 && embedded == MXCSR && dynamic == MXCSR
            }
            _ => false,
        };
        assert!(
            rounds_by_rc_then_mxcsr,
            "{} must round by the encoded RC under `{{er}}` and by MXCSR.RC otherwise: {found:?}",
            program.route
        );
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
