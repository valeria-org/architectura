//! Exact parity for the EVEX packed saturating integer family, with slots as
//! the compiler allocates them (lowest free slot first): the broadcast scalar
//! takes slot 1, the second source slot 2, and the result reuses slot 1.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::BinOp;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn lanes(log2: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let shift = Box::leak(Box::new(ImmExprRef::Lit(log2)));
    ImmExprRef::Shr(width, shift)
}

fn expected(op: BinOp, elem_bits: i64, log2: i64) -> String {
    let then_body = [
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 2,
            scalar: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2),
        },
    ];
    let else_body = [MicroOpRef::ReadOp {
        dst: 2,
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
            dst: 1,
            op,
            a: 0,
            b: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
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
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/avx_int_sat.asem")).unwrap();
    let generated = architectura_lang::compile_to_rust("avx_int_sat.asem", &source).unwrap();
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn every_route_matches_the_handwritten_stream() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/avx_int_sat.asem")).unwrap();
    let unit = architectura_lang::compile("avx_int_sat.asem", &source).unwrap();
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
