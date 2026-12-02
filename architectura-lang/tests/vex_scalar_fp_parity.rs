//! Parity for VEX/EVEX scalar FP arithmetic and square-root routes.
//!
//! Every route gates lane 0 on its write-mask bit (`active`, slot 5): a
//! masked-off lane 0 is neither loaded nor computed into the destination, and
//! raises nothing. The old destination is read only when a write mask merges.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp, CmpOp, FpCmp, FpOp, FpUnOp, RoundSrc};

mod common;
use common::{daz_flush_at, daz_prelude, mxcsr_fold_at, u32_binop, u32_const, MXCSR};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

/// The upper source (slot 0), lane 0's write-mask bit as `active` (slot 5)
/// and the status accumulator (slot 6), then the second source's lane 0 —
/// loaded only when `active` — into `scalar`, through the address or vector
/// slot before it. A binary route first extracts the first source's lane 0
/// into slot 7.
fn head(elem_bits: i64, binary: bool) -> (Vec<MicroOpRef<'static>>, u16) {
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
        u32_const(6, 0),
    ];
    if binary {
        ops.push(MicroOpRef::VExtract {
            dst: 7,
            vec: 0,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        });
    }
    let address = if binary { 8 } else { 7 };
    let scalar = address + 1;
    ops.push(MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(2),
        then: leak_ops(vec![
            MicroOpRef::EffAddr {
                dst: address,
                op: 2,
            },
            MicroOpRef::LoadCond {
                dst: scalar,
                addr: address,
                cond: 5,
                w: ImmExprRef::Lit(elem_bits),
            },
        ]),
        els: leak_ops(vec![
            MicroOpRef::ReadOp {
                dst: scalar + 1,
                op: 2,
                w: ImmExprRef::Lit(128),
            },
            MicroOpRef::VExtract {
                dst: scalar,
                vec: scalar + 1,
                lane: ImmExprRef::Lit(0),
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
        ]),
    });
    (ops, scalar)
}

/// The `{k}` tail: under a write mask, lane 0 selects `value` against zero
/// (zeroing-masking) or the old destination's lane 0 (`fallback`, read through
/// `fallback + 1`) by `active`; without one it takes `value` as is. The lane
/// is inserted into the upper source and written. Then `fold_status_unless_sae`:
/// `{sae}` and `{er}` (which implies it) leave MXCSR's sticky flags alone;
/// otherwise the status (slot 6) is gated by `active` — a masked-off lane 0
/// raises nothing — and folded.
fn tail(value: u16, fallback: u16, elem_bits: i64) -> Vec<MicroOpRef<'static>> {
    let selected = fallback + 2;
    let inserted = selected + 1;
    let (quiet, gated) = (inserted + 1, inserted + 2);
    let mut fold = vec![
        u32_const(quiet, 0),
        MicroOpRef::Select {
            dst: gated,
            cond: 5,
            a: 6,
            b: quiet,
        },
    ];
    let f = gated + 1;
    fold.extend(mxcsr_fold_at(
        gated,
        &[f, f + 1, f + 2, f + 3, f + 4, f + 5, f + 6, f + 7, f + 8],
    ));
    vec![
        MicroOpRef::StaticIf {
            pred: BuildPred::HasWriteMask,
            then: leak_ops(vec![
                MicroOpRef::StaticIf {
                    pred: BuildPred::MaskZeroing,
                    then: leak_ops(vec![MicroOpRef::Const {
                        dst: fallback,
                        val: ImmExprRef::Lit(0),
                        w: ImmExprRef::Lit(elem_bits),
                    }]),
                    els: leak_ops(vec![
                        MicroOpRef::ReadOp {
                            dst: fallback + 1,
                            op: 0,
                            w: ImmExprRef::Lit(128),
                        },
                        MicroOpRef::VExtract {
                            dst: fallback,
                            vec: fallback + 1,
                            lane: ImmExprRef::Lit(0),
                            elem_bits: ImmExprRef::Lit(elem_bits),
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
            els: leak_ops(vec![MicroOpRef::Snapshot {
                dst: selected,
                a: value,
                w: ImmExprRef::Lit(elem_bits),
            }]),
        },
        MicroOpRef::VInsert {
            dst: inserted,
            vec: 0,
            elem: selected,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp {
            op: 0,
            src: inserted,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::SuppressAllExceptions,
            then: leak_ops(Vec::new()),
            els: leak_ops(fold),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]
}

/// The `{er}` / MXCSR.RC split of a rounding op: `{er}` overrides only
/// MXCSR.RC, so that arm still names MXCSR for DAZ/FTZ; only the MXCSR.RC arm
/// raises into the accumulator (slot 6).
fn rounding_split(
    op: impl Fn(Option<u16>, RoundSrc) -> MicroOpRef<'static>,
) -> MicroOpRef<'static> {
    MicroOpRef::StaticIf {
        pred: BuildPred::HasEmbeddedRounding,
        then: leak_ops(vec![op(None, RoundSrc::EmbeddedWithControlReg(MXCSR))]),
        els: leak_ops(vec![op(Some(6), RoundSrc::ControlReg(MXCSR))]),
    }
}

fn expected_binary(op: FpOp, elem_bits: i64) -> String {
    let (mut ops, scalar) = head(elem_bits, true);
    ops.push(rounding_split(|status, round| MicroOpRef::FpBinOpEx {
        dst: 11,
        status,
        op,
        a: 7,
        b: scalar,
        w: ImmExprRef::Lit(elem_bits),
        round,
    }));
    ops.extend(tail(11, 12, elem_bits));
    format!("{}", display_sem_program(&SemProgramRef::new(27, &ops)))
}

/// x86 MIN/MAX select an operand: the MXCSR.DAZ flush of both lanes (prelude
/// at 11..16, scratch 17..20, each lane flushed in place), the quiet compare,
/// the `uno` compare that supplies IE for a QNaN operand, and the select.
fn expected_minmax(pred: FpCmp, elem_bits: i64) -> String {
    let (mut ops, scalar) = head(elem_bits, true);
    ops.extend(daz_prelude(11, elem_bits));
    ops.extend(daz_flush_at(7, 11, 17, elem_bits));
    ops.extend(daz_flush_at(scalar, 11, 17, elem_bits));
    ops.extend([
        MicroOpRef::FpCompare {
            dst: 21,
            status: Some(6),
            pred,
            a: 7,
            b: scalar,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::FpCompare {
            dst: 22,
            status: Some(23),
            pred: FpCmp::Uno,
            a: 7,
            b: scalar,
            w: ImmExprRef::Lit(elem_bits),
        },
        u32_binop(6, BinOp::Or, 6, 23),
        MicroOpRef::Trunc {
            dst: 24,
            a: 22,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Zext {
            dst: 25,
            a: 24,
            w: ImmExprRef::Lit(32),
        },
        u32_binop(6, BinOp::Or, 6, 25),
        MicroOpRef::Select {
            dst: 26,
            cond: 21,
            a: 7,
            b: scalar,
        },
    ]);
    ops.extend(tail(26, 27, elem_bits));
    format!("{}", display_sem_program(&SemProgramRef::new(42, &ops)))
}

fn expected_sqrt(elem_bits: i64) -> String {
    let (mut ops, scalar) = head(elem_bits, false);
    ops.push(rounding_split(|status, round| MicroOpRef::FpUnaryEx {
        dst: 10,
        status,
        op: FpUnOp::Sqrt,
        a: scalar,
        w: ImmExprRef::Lit(elem_bits),
        round,
    }));
    ops.extend(tail(10, 11, elem_bits));
    format!("{}", display_sem_program(&SemProgramRef::new(26, &ops)))
}

#[test]
fn generated_module_is_reproducible() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/vex_scalar_fp.asem"))
            .expect("read vex_scalar_fp.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "vex_scalar_fp.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "vex_scalar_fp.asem",
            &root.join("architectura/semantics/x86/vex_scalar_fp.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("vex_scalar_fp.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn all_routes_match_the_handwritten_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/vex_scalar_fp.asem"))
            .expect("read vex_scalar_fp.asem");
    let unit = architectura_lang::compile_with_loader(
        "vex_scalar_fp.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "vex_scalar_fp.asem",
            &root.join("architectura/semantics/x86/vex_scalar_fp.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    for (route, expected) in [
        ("VADDSS", expected_binary(FpOp::Add, 32)),
        ("VADDSD", expected_binary(FpOp::Add, 64)),
        ("VSUBSS", expected_binary(FpOp::Sub, 32)),
        ("VSUBSD", expected_binary(FpOp::Sub, 64)),
        ("VMULSS", expected_binary(FpOp::Mul, 32)),
        ("VMULSD", expected_binary(FpOp::Mul, 64)),
        ("VDIVSS", expected_binary(FpOp::Div, 32)),
        ("VDIVSD", expected_binary(FpOp::Div, 64)),
        ("VMINSS", expected_minmax(FpCmp::Olt, 32)),
        ("VMINSD", expected_minmax(FpCmp::Olt, 64)),
        ("VMAXSS", expected_minmax(FpCmp::Ogt, 32)),
        ("VMAXSD", expected_minmax(FpCmp::Ogt, 64)),
        ("VSQRTSS", expected_sqrt(32)),
        ("VSQRTSD", expected_sqrt(64)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        // MIN/MAX add the MXCSR.DAZ flush of both sources; SQRT has no first
        // source lane to extract.
        let slots = if route.starts_with("VMIN") || route.starts_with("VMAX") {
            42
        } else if route.starts_with("VSQRT") {
            26
        } else {
            27
        };
        assert_eq!(program.program.slot_count(), slots, "{route} slot count");
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route}"
        );
    }
    assert_eq!(unit.programs.len(), 14);
}
