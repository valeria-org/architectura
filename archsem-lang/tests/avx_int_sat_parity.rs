//! Exact parity for the EVEX packed saturating integer family.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::BinOp;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    normalized[normalized.find("//!").unwrap()..].to_string()
}

fn lanes(log2: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let shift = Box::leak(Box::new(ImmExprRef::Lit(log2)));
    ImmExprRef::Shr(width, shift)
}

fn expected(op: BinOp, elem_bits: i64, log2: i64) -> String {
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2),
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &then_body,
            els: &else_body,
        },
        MicroOpRef::VecBinOp {
            dst: 2,
            op,
            a: 0,
            b: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn checked_in_module_is_reproducible() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_int_sat.asem")).unwrap();
    let checked =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_int_sat_programs.rs"))
            .unwrap();
    let generated = archsem_lang::compile_to_rust("avx_int_sat.asem", &source).unwrap();
    assert_eq!(module_body(&generated), module_body(&checked));
}

#[test]
fn every_route_matches_the_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_int_sat.asem")).unwrap();
    let unit = archsem_lang::compile("avx_int_sat.asem", &source).unwrap();
    for (route, op, eb, log2) in [
        ("VPADDSB", BinOp::AddSatS, 8, 3),
        ("VPADDSW", BinOp::AddSatS, 16, 4),
        ("VPADDUSB", BinOp::AddSatU, 8, 3),
        ("VPADDUSW", BinOp::AddSatU, 16, 4),
        ("VPSUBSB", BinOp::SubSatS, 8, 3),
        ("VPSUBSW", BinOp::SubSatS, 16, 4),
        ("VPSUBUSB", BinOp::SubSatU, 8, 3),
        ("VPSUBUSW", BinOp::SubSatU, 16, 4),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected(op, eb, log2),
            "{route}"
        );
    }
    assert_eq!(unit.programs.len(), 8);
}
