//! Parity for VEX/EVEX scalar FP arithmetic and square-root routes.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{FpCmp, FpOp, FpUnOp};

mod common;
use common::mxcsr_fold_at;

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

fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

fn mxcsr_round() -> archsem_core::RoundSrc {
    archsem_core::RoundSrc::ControlReg(archsem_core::RegisterId::system(512, 0))
}

fn mask_writeback(
    elem_bits: i64,
    fallback: u16,
    selected: u16,
    result: u16,
) -> MicroOpRef<'static> {
    MicroOpRef::StaticIf {
        pred: archsem_core::vm::BuildPred::MaskZeroing,
        then: leak_ops(vec![
            MicroOpRef::Const {
                dst: fallback,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Select {
                dst: selected,
                cond: 15,
                a: 5,
                b: fallback,
            },
            MicroOpRef::VInsert {
                dst: result,
                vec: 1,
                elem: selected,
                lane: ImmExprRef::Lit(0),
            },
            MicroOpRef::WriteOp { op: 0, src: result },
        ]),
        els: leak_ops(vec![
            MicroOpRef::VExtract {
                dst: fallback,
                vec: 0,
                lane: ImmExprRef::Lit(0),
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
            MicroOpRef::Select {
                dst: selected,
                cond: 15,
                a: 5,
                b: fallback,
            },
            MicroOpRef::VInsert {
                dst: result,
                vec: 1,
                elem: selected,
                lane: ImmExprRef::Lit(0),
            },
            MicroOpRef::WriteOp { op: 0, src: result },
        ]),
    }
}

fn head(elem_bits: i64, raised: u16) -> Vec<MicroOpRef<'static>> {
    vec![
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
            op: archsem_core::BinOp::And,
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
            op: archsem_core::CmpOp::Ne,
            a: 13,
            b: 14,
        },
        MicroOpRef::Const {
            dst: raised,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::VExtract {
            dst: 3,
            vec: 1,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::StaticIf {
            pred: archsem_core::vm::BuildPred::OperandIsMemory(2),
            then: leak_ops(vec![
                MicroOpRef::EffAddr { dst: 6, op: 2 },
                MicroOpRef::LoadCond {
                    dst: 4,
                    addr: 6,
                    cond: 15,
                    w: ImmExprRef::Lit(elem_bits),
                },
            ]),
            els: leak_ops(vec![
                MicroOpRef::ReadOp {
                    dst: 2,
                    op: 2,
                    w: ImmExprRef::Lit(128),
                },
                MicroOpRef::VExtract {
                    dst: 4,
                    vec: 2,
                    lane: ImmExprRef::Lit(0),
                    elem_bits: ImmExprRef::Lit(elem_bits),
                },
            ]),
        },
    ]
}

/// `fold_status_unless_sae`: `{sae}` and `{er}` (which implies it) leave
/// MXCSR's sticky flags alone; otherwise `raised` is gated by `active` (slot
/// 15, k1[0]) — a masked-off lane 0 raises nothing — and the gated status is
/// folded. `quiet` and `gated` are the gate's slots, `fold` the fold's nine.
fn unless_sae(raised: u16, quiet: u16, gated: u16, fold: &[u16; 9]) -> MicroOpRef<'static> {
    let mut ops = vec![
        MicroOpRef::Const {
            dst: quiet,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Select {
            dst: gated,
            cond: 15,
            a: raised,
            b: quiet,
        },
    ];
    ops.extend(mxcsr_fold_at(gated, fold));
    MicroOpRef::StaticIf {
        pred: archsem_core::vm::BuildPred::SuppressAllExceptions,
        then: leak_ops(Vec::new()),
        els: leak_ops(ops),
    }
}

fn expected_binary(op: FpOp, elem_bits: i64) -> String {
    let mut ops = head(elem_bits, 7);
    ops.push(MicroOpRef::StaticIf {
        pred: archsem_core::vm::BuildPred::HasEmbeddedRounding,
        then: leak_ops(vec![MicroOpRef::FpBinOpEx {
            dst: 5,
            status: None,
            op,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(elem_bits),
            round: archsem_core::RoundSrc::Embedded,
        }]),
        els: leak_ops(vec![MicroOpRef::FpBinOpEx {
            dst: 5,
            status: Some(7),
            op,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(elem_bits),
            round: mxcsr_round(),
        }]),
    });
    ops.push(mask_writeback(elem_bits, 8, 9, 10));
    ops.push(unless_sae(7, 16, 17, &[18, 19, 20, 21, 22, 23, 24, 25, 26]));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(32, &ops)))
}

/// The MXCSR.DAZ flush the MIN/MAX programs run on both sources before the
/// compare. The prelude's unpinned bindings take the free slots 9, 10, 16..19
/// (the write-mask pins hold 11..15); the per-operand scratch reuses 20..23.
fn daz_minmax(elem_bits: i64) -> Vec<MicroOpRef<'static>> {
    use archsem_core::BinOp;
    use ImmExprRef::{Lit, Mask, Shl, Sub};
    let (magnitude, min_normal) = match elem_bits {
        32 => (Mask(&Sub(&Lit(32), &Lit(1))), Shl(&Lit(1), &Lit(23))),
        64 => (Mask(&Sub(&Lit(64), &Lit(1))), Shl(&Lit(1), &Lit(52))),
        other => panic!("no {other}-bit MIN/MAX"),
    };
    let w = Lit(elem_bits);
    let mut ops = vec![
        MicroOpRef::ReadReg {
            dst: 9,
            reg: archsem_core::vm::RegRef::Named(archsem_core::RegisterId::system(512, 0)),
            w: Lit(32),
        },
        MicroOpRef::Const {
            dst: 10,
            val: Lit(6),
            w: Lit(32),
        },
        MicroOpRef::BinOp {
            dst: 16,
            op: BinOp::LShr,
            a: 9,
            b: 10,
            w: Lit(32),
        },
        MicroOpRef::Trunc {
            dst: 17,
            a: 16,
            w: Lit(1),
        },
        MicroOpRef::Const {
            dst: 18,
            val: magnitude,
            w,
        },
        MicroOpRef::Const {
            dst: 19,
            val: min_normal,
            w,
        },
    ];
    for value in [3, 4] {
        ops.extend([
            MicroOpRef::BinOp {
                dst: 20,
                op: BinOp::And,
                a: value,
                b: 18,
                w,
            },
            MicroOpRef::Cmp {
                dst: 21,
                op: archsem_core::CmpOp::ULt,
                a: 20,
                b: 19,
            },
            MicroOpRef::BinOp {
                dst: 22,
                op: BinOp::And,
                a: 21,
                b: 17,
                w: Lit(1),
            },
            MicroOpRef::BinOp {
                dst: 23,
                op: BinOp::Xor,
                a: value,
                b: 20,
                w,
            },
            MicroOpRef::Select {
                dst: value,
                cond: 22,
                a: 23,
                b: value,
            },
        ]);
    }
    ops
}

fn expected_minmax(pred: FpCmp, elem_bits: i64) -> String {
    let mut ops = head(elem_bits, 8);
    ops.extend(daz_minmax(elem_bits));
    ops.extend([
        MicroOpRef::FpCompare {
            dst: 7,
            status: Some(8),
            pred,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::FpCompare {
            dst: 24,
            status: Some(25),
            pred: FpCmp::Uno,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: archsem_core::BinOp::Or,
            a: 8,
            b: 25,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Trunc {
            dst: 26,
            a: 24,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::Zext {
            dst: 27,
            a: 26,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::BinOp {
            dst: 8,
            op: archsem_core::BinOp::Or,
            a: 8,
            b: 27,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Select {
            dst: 5,
            cond: 7,
            a: 3,
            b: 4,
        },
    ]);
    ops.push(mask_writeback(elem_bits, 28, 29, 30));
    ops.push(unless_sae(8, 31, 32, &[33, 34, 35, 36, 37, 38, 39, 40, 41]));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(42, &ops)))
}

fn expected_sqrt(elem_bits: i64) -> String {
    let ops = vec![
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
            op: archsem_core::BinOp::And,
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
            op: archsem_core::CmpOp::Ne,
            a: 13,
            b: 14,
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::StaticIf {
            pred: archsem_core::vm::BuildPred::OperandIsMemory(2),
            then: leak_ops(vec![
                MicroOpRef::EffAddr { dst: 6, op: 2 },
                MicroOpRef::LoadCond {
                    dst: 4,
                    addr: 6,
                    cond: 15,
                    w: ImmExprRef::Lit(elem_bits),
                },
            ]),
            els: leak_ops(vec![
                MicroOpRef::ReadOp {
                    dst: 2,
                    op: 2,
                    w: ImmExprRef::Lit(128),
                },
                MicroOpRef::VExtract {
                    dst: 4,
                    vec: 2,
                    lane: ImmExprRef::Lit(0),
                    elem_bits: ImmExprRef::Lit(elem_bits),
                },
            ]),
        },
        MicroOpRef::StaticIf {
            pred: archsem_core::vm::BuildPred::HasEmbeddedRounding,
            then: leak_ops(vec![MicroOpRef::FpUnaryEx {
                dst: 5,
                status: None,
                op: FpUnOp::Sqrt,
                a: 4,
                w: ImmExprRef::Lit(elem_bits),
                round: archsem_core::RoundSrc::Embedded,
            }]),
            els: leak_ops(vec![MicroOpRef::FpUnaryEx {
                dst: 5,
                status: Some(3),
                op: FpUnOp::Sqrt,
                a: 4,
                w: ImmExprRef::Lit(elem_bits),
                round: mxcsr_round(),
            }]),
        },
        mask_writeback(elem_bits, 7, 8, 9),
    ];
    let mut ops = ops;
    ops.push(unless_sae(3, 10, 16, &[17, 18, 19, 20, 21, 22, 23, 24, 25]));
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(32, &ops)))
}

#[test]
fn generated_module_is_reproducible() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/vex_scalar_fp.asem"))
        .expect("read vex_scalar_fp.asem");
    let checked =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/vex_scalar_fp_programs.rs"))
            .expect("read vex_scalar_fp_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "vex_scalar_fp.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "vex_scalar_fp.asem",
            &root.join("semantics/x86/vex_scalar_fp.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("vex_scalar_fp.asem must compile:\n{}", d.render()));
    assert_eq!(module_body(&generated), module_body(&checked));
}

#[test]
fn all_routes_match_the_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/vex_scalar_fp.asem"))
        .expect("read vex_scalar_fp.asem");
    let unit = archsem_lang::compile_with_loader(
        "vex_scalar_fp.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "vex_scalar_fp.asem",
            &root.join("semantics/x86/vex_scalar_fp.asem"),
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
        // MIN/MAX add the MXCSR.DAZ flush of both sources.
        let slots = if route.starts_with("VMIN") || route.starts_with("VMAX") {
            42
        } else {
            32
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
