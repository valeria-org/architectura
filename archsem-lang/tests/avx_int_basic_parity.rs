//! Structural parity for the AVX packed integer arithmetic/logic family.
//!
//! These routes reproduce the exact three-slot `avx_vecbinop!` streams from
//! `archsem-x86/src/programs.rs`: a full-width first-source read, a
//! `HasBroadcast` branch that reads the second source into scratch slot 2 and
//! splats it into slot 1 (or reads the full vector into slot 1), one per-lane
//! operation, masked writeback, and fallthrough.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::BinOp;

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

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let log2 = Box::leak(Box::new(ImmExprRef::Lit(log2_lanes)));
    ImmExprRef::Shr(width, log2)
}

fn expected_avx_vecbinop(op: BinOp, elem_bits: i64, log2_lanes: i64, a: u16, b: u16) -> String {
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
            lanes: lanes(log2_lanes),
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
            a,
            b,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn avx_int_basic_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_int_basic.asem"))
        .expect("read avx_int_basic.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_int_basic_programs.rs"))
            .expect("read avx_int_basic_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_int_basic.asem", &source)
        .unwrap_or_else(|d| panic!("avx_int_basic.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated avx_int_basic module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_three_slot_avx_vecbinop_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_int_basic.asem"))
        .expect("read avx_int_basic.asem");
    let unit = archsem_lang::compile("avx_int_basic.asem", &source).unwrap_or_else(|d| {
        panic!(
            "avx_int_basic.asem must compile and verify:\n{}",
            d.render()
        )
    });

    for (route, op, elem_bits, log2_lanes, a, b) in [
        ("VPADDB", BinOp::Add, 8, 3, 0, 1),
        ("VPADDW", BinOp::Add, 16, 4, 0, 1),
        ("VPADDD", BinOp::Add, 32, 5, 0, 1),
        ("VPADDQ", BinOp::Add, 64, 6, 0, 1),
        ("VPSUBB", BinOp::Sub, 8, 3, 0, 1),
        ("VPSUBW", BinOp::Sub, 16, 4, 0, 1),
        ("VPSUBD", BinOp::Sub, 32, 5, 0, 1),
        ("VPSUBQ", BinOp::Sub, 64, 6, 0, 1),
        ("VPXORD", BinOp::Xor, 32, 5, 0, 1),
        ("VPXORQ", BinOp::Xor, 64, 6, 0, 1),
        ("VPORD", BinOp::Or, 32, 5, 0, 1),
        ("VPORQ", BinOp::Or, 64, 6, 0, 1),
        ("VPANDD", BinOp::And, 32, 5, 0, 1),
        ("VPANDQ", BinOp::And, 64, 6, 0, 1),
        ("VPANDND", BinOp::AndNot, 32, 5, 1, 0),
        ("VPANDNQ", BinOp::AndNot, 64, 6, 1, 0),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_avx_vecbinop(op, elem_bits, log2_lanes, a, b),
            "{route} is not the expected AVX integer vector stream"
        );
    }
    assert_eq!(unit.programs.len(), 16);
}
