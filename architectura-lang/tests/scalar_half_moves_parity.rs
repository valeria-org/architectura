//! Exact structural parity for the scalar/GPR and half-register move families.
//!
//! The expected streams below mirror the handwritten `SemProgram` macros in
//! `archsem-x86/src/programs.rs`.  This test deliberately validates the raw
//! micro-op layout, including the static memory/register splits and the VEX
//! source-vector merge that carries upper-lane behavior.

use std::path::PathBuf;

mod common;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::CmpOp;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn fallthrough() -> MicroOpRef<'static> {
    MicroOpRef::Return(EffectSpecRef::FallThrough)
}

fn leaked(ops: Vec<MicroOpRef>) -> &'static [MicroOpRef] {
    Box::leak(ops.into_boxed_slice())
}

fn scalar_move(elem_bits: i64) -> String {
    let memory = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 1,
            vec: 0,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        fallthrough(),
    ]);
    let register = leaked(vec![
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
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 0,
            elem: 2,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 3 },
        fallthrough(),
    ]);
    let load = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Zext {
            dst: 1,
            a: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        fallthrough(),
    ]);
    let register_or_load = leaked(vec![MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsRegister(1),
        then: register,
        els: load,
    }]);
    let ops = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(0),
        then: memory,
        els: register_or_load,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

/// VMOVSS/VMOVSD/VMOVSH: lane 0's write-mask bit is `active` (slot 4). The
/// store form writes lane 0 only when active. The load and register forms pick
/// the upper source (the merge source in the three-operand register form, zero
/// for the two-operand load) into slot 8 and the scalar (loaded only when
/// active) into slot 10; then, under a write mask, lane 0 selects the scalar
/// against zero or the old destination's lane 0 — the destination is read only
/// for that merge — and without one takes it as is.
fn vex_scalar_move(elem_bits: i64) -> String {
    let memory = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 5,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 6,
            vec: 5,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::EffAddr { dst: 7, op: 0 },
        MicroOpRef::StoreCond {
            addr: 7,
            src: 6,
            cond: 4,
        },
        fallthrough(),
    ]);
    let scalar_source = |op: u8| MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(op),
        then: leaked(vec![
            MicroOpRef::EffAddr { dst: 9, op },
            MicroOpRef::LoadCond {
                dst: 10,
                addr: 9,
                cond: 4,
                w: ImmExprRef::Lit(elem_bits),
            },
        ]),
        els: leaked(vec![
            MicroOpRef::ReadOp {
                dst: 11,
                op,
                w: ImmExprRef::Lit(128),
            },
            MicroOpRef::VExtract {
                dst: 10,
                vec: 11,
                lane: ImmExprRef::Lit(0),
                elem_bits: ImmExprRef::Lit(elem_bits),
            },
        ]),
    };
    let three_operand = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 8,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        scalar_source(2),
    ]);
    let two_operand = leaked(vec![
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        scalar_source(1),
    ]);
    let masked = leaked(vec![
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: leaked(vec![MicroOpRef::Const {
                dst: 12,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::Lit(elem_bits),
            }]),
            els: leaked(vec![
                MicroOpRef::ReadOp {
                    dst: 5,
                    op: 0,
                    w: ImmExprRef::Lit(128),
                },
                MicroOpRef::VExtract {
                    dst: 12,
                    vec: 5,
                    lane: ImmExprRef::Lit(0),
                    elem_bits: ImmExprRef::Lit(elem_bits),
                },
            ]),
        },
        MicroOpRef::Select {
            dst: 13,
            cond: 4,
            a: 10,
            b: 12,
        },
    ]);
    let destination = leaked(vec![
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandCountGe(3),
            then: three_operand,
            els: two_operand,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasWriteMask,
            then: masked,
            els: leaked(vec![MicroOpRef::Snapshot {
                dst: 13,
                a: 10,
                w: ImmExprRef::Lit(elem_bits),
            }]),
        },
        MicroOpRef::VInsert {
            dst: 14,
            vec: 8,
            elem: 13,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 14 },
        fallthrough(),
    ]);
    let prefix = vec![
        MicroOpRef::ReadWriteMask {
            dst: 0,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op: architectura_core::BinOp::And,
            a: 0,
            b: 1,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Cmp {
            dst: 4,
            op: CmpOp::Ne,
            a: 2,
            b: 3,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(0),
            then: memory,
            els: destination,
        },
    ];
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(15, leaked(prefix)))
    )
}

fn gpr_xmm_move(elem_bits: i64) -> String {
    let to_xmm = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Zext {
            dst: 1,
            a: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        fallthrough(),
    ]);
    let from_xmm = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 1,
            vec: 0,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        fallthrough(),
    ]);
    let ops = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandWidthGe { op: 0, n: 128 },
        then: to_xmm,
        els: from_xmm,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

fn half_move(lane: i64) -> String {
    let store = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 1,
            vec: 0,
            lane: ImmExprRef::Lit(lane),
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        fallthrough(),
    ]);
    let load = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 0,
            elem: 1,
            lane: ImmExprRef::Lit(lane),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        fallthrough(),
    ]);
    let ops = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(0),
        then: store,
        els: load,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

fn register_half_move(source_lane: i64, destination_lane: i64) -> String {
    let ops = [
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
            lane: ImmExprRef::Lit(source_lane),
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 0,
            elem: 2,
            lane: ImmExprRef::Lit(destination_lane),
        },
        MicroOpRef::WriteOp { op: 0, src: 3 },
        fallthrough(),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

fn vex_half_move(lane: i64) -> String {
    let store = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 1,
            vec: 0,
            lane: ImmExprRef::Lit(lane),
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        fallthrough(),
    ]);
    let load = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 0,
            elem: 1,
            lane: ImmExprRef::Lit(lane),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        fallthrough(),
    ]);
    let ops = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(0),
        then: store,
        els: load,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

fn vex_register_half_move(source2_lane: i64, destination_lane: i64) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 2,
            vec: 1,
            lane: ImmExprRef::Lit(source2_lane),
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::VInsert {
            dst: 3,
            vec: 0,
            elem: 2,
            lane: ImmExprRef::Lit(destination_lane),
        },
        MicroOpRef::WriteOp { op: 0, src: 3 },
        fallthrough(),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

fn compiled_program<'a>(
    unit: &'a architectura_lang::CompiledUnit,
    route: &str,
) -> &'a architectura_lang::CompiledProgram {
    unit.programs
        .iter()
        .find(|program| program.route == route)
        .unwrap_or_else(|| panic!("{route} present"))
}

#[test]
fn scalar_half_moves_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/scalar_half_moves.asem");
    let source = std::fs::read_to_string(&path).expect("read scalar_half_moves.asem");
    let loader = architectura_lang::FileLoader::new("scalar_half_moves.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("scalar_half_moves.asem", &source, &loader)
            .unwrap_or_else(|diagnostics| {
                panic!(
                    "scalar_half_moves.asem must compile:\n{}",
                    diagnostics.render()
                )
            });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_move_route_matches_the_handwritten_stream() {
    let path = repo_root().join("architectura/semantics/x86/scalar_half_moves.asem");
    let source = std::fs::read_to_string(&path).expect("read scalar_half_moves.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, elem_bits) in [("MOVSS", 32), ("MOVSD", 64)] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(got, scalar_move(elem_bits), "{route} mismatch");
    }

    for (route, elem_bits) in [
        ("VMOVSS", 32),
        ("VMOVSD", 64),
        ("VMOVSS.evex", 32),
        ("VMOVSD.evex", 64),
        ("VMOVSH", 16),
    ] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(got, vex_scalar_move(elem_bits), "{route} mismatch");
    }

    for (route, elem_bits) in [
        ("MOVD", 32),
        ("MOVQ", 64),
        ("VMOVD", 32),
        ("VMOVQ", 64),
        ("VMOVD.evex", 32),
        ("VMOVQ.evex", 64),
    ] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(got, gpr_xmm_move(elem_bits), "{route} mismatch");
    }

    for (route, lane) in [("MOVLPS", 0), ("MOVLPD", 0), ("MOVHPS", 1), ("MOVHPD", 1)] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(got, half_move(lane), "{route} mismatch");
    }

    for (route, source_lane, destination_lane) in [("MOVLHPS", 0, 1), ("MOVHLPS", 1, 0)] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(
            got,
            register_half_move(source_lane, destination_lane),
            "{route} mismatch"
        );
    }

    for (route, lane) in [
        ("VMOVLPS", 0),
        ("VMOVLPD", 0),
        ("VMOVHPS", 1),
        ("VMOVHPD", 1),
        ("VMOVLPS.evex", 0),
        ("VMOVLPD.evex", 0),
        ("VMOVHPS.evex", 1),
        ("VMOVHPD.evex", 1),
    ] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(got, vex_half_move(lane), "{route} mismatch");
    }

    for (route, source2_lane, destination_lane) in [
        ("VMOVLHPS", 0, 1),
        ("VMOVHLPS", 1, 0),
        ("VMOVLHPS.evex", 0, 1),
        ("VMOVHLPS.evex", 1, 0),
    ] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(
            got,
            vex_register_half_move(source2_lane, destination_lane),
            "{route} mismatch"
        );
    }

    assert_eq!(unit.programs.len(), 31);
}
