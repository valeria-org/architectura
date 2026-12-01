//! Exact structural parity for the scalar/GPR and half-register move families.
//!
//! The expected streams below mirror the handwritten `SemProgram` macros in
//! `archsem-x86/src/programs.rs`.  This test deliberately validates the raw
//! micro-op layout, including the static memory/register splits and the VEX
//! source-vector merge that carries upper-lane behavior.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::CmpOp;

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

fn vex_scalar_move(elem_bits: i64) -> String {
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
        MicroOpRef::EffAddr { dst: 2, op: 0 },
        MicroOpRef::StoreCond {
            addr: 2,
            src: 1,
            cond: 15,
        },
        fallthrough(),
    ]);
    let source_three_memory = leaked(vec![
        MicroOpRef::EffAddr { dst: 4, op: 2 },
        MicroOpRef::LoadCond {
            dst: 2,
            addr: 4,
            cond: 15,
            w: ImmExprRef::Lit(elem_bits),
        },
    ]);
    let source_three_register = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 3,
            op: 2,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 2,
            vec: 3,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
    ]);
    let source_two_memory = leaked(vec![
        MicroOpRef::EffAddr { dst: 4, op: 1 },
        MicroOpRef::LoadCond {
            dst: 2,
            addr: 4,
            cond: 15,
            w: ImmExprRef::Lit(elem_bits),
        },
    ]);
    let source_two_register = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 3,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VExtract {
            dst: 2,
            vec: 3,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
    ]);
    let merge_zero = leaked(vec![
        MicroOpRef::Const {
            dst: 16,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 17,
            cond: 15,
            a: 2,
            b: 16,
        },
        MicroOpRef::VInsert {
            dst: 18,
            vec: 1,
            elem: 17,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 18 },
    ]);
    let merge_old = leaked(vec![
        MicroOpRef::VExtract {
            dst: 16,
            vec: 0,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Select {
            dst: 17,
            cond: 15,
            a: 2,
            b: 16,
        },
        MicroOpRef::VInsert {
            dst: 18,
            vec: 1,
            elem: 17,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 18 },
    ]);
    let three_operand = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(2),
            then: source_three_memory,
            els: source_three_register,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: merge_zero,
            els: merge_old,
        },
        fallthrough(),
    ]);
    let two_operand = leaked(vec![
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(1),
            then: source_two_memory,
            els: source_two_register,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::MaskZeroing,
            then: merge_zero,
            els: merge_old,
        },
        fallthrough(),
    ]);
    let destination = leaked(vec![
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandCountGe(3),
            then: three_operand,
            els: two_operand,
        },
    ]);
    let prefix = vec![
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
            op: CmpOp::Ne,
            a: 13,
            b: 14,
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandIsMemory(0),
            then: memory,
            els: destination,
        },
    ];
    format!(
        "{}",
        display_sem_program(&SemProgramRef::new(19, leaked(prefix)))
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
    unit: &'a archsem_lang::CompiledUnit,
    route: &str,
) -> &'a archsem_lang::CompiledProgram {
    unit.programs
        .iter()
        .find(|program| program.route == route)
        .unwrap_or_else(|| panic!("{route} present"))
}

#[test]
fn scalar_half_moves_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/scalar_half_moves.asem"))
        .expect("read scalar_half_moves.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/scalar_half_moves_programs.rs"),
    )
    .expect("read scalar_half_moves_programs.rs");

    let generated = archsem_lang::compile_to_rust("scalar_half_moves.asem", &source)
        .unwrap_or_else(|d| panic!("scalar_half_moves.asem must compile:\n{}", d.render()));
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn each_move_route_matches_the_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/scalar_half_moves.asem"))
        .expect("read scalar_half_moves.asem");
    let unit = archsem_lang::compile("scalar_half_moves.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, elem_bits) in [("MOVSS", 32), ("MOVSD", 64)] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(got, scalar_move(elem_bits), "{route} mismatch");
    }

    for (route, elem_bits) in [("VMOVSS", 32), ("VMOVSD", 64), ("VMOVSH", 16)] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(got, vex_scalar_move(elem_bits), "{route} mismatch");
    }

    for (route, elem_bits) in [("MOVD", 32), ("MOVQ", 64), ("VMOVD", 32), ("VMOVQ", 64)] {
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
    ] {
        let got = format!(
            "{}",
            display_sem_program(&compiled_program(&unit, route).program.as_program())
        );
        assert_eq!(got, vex_half_move(lane), "{route} mismatch");
    }

    for (route, source2_lane, destination_lane) in [("VMOVLHPS", 0, 1), ("VMOVHLPS", 1, 0)] {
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

    assert_eq!(unit.programs.len(), 21);
}
