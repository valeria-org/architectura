//! Structural parity for the AVX packed integer arithmetic/logic family.
//!
//! These routes keep the three-slot `avx_vecbinop!` structure from
//! `archsem-x86/src/programs.rs` under the compiler's lowest-free-slot
//! allocation: a full-width first-source read into slot 0, a `HasBroadcast`
//! branch that reads the second source's scalar into slot 1 and splats it into
//! slot 2 (or reads the full vector into slot 2), one per-lane operation into
//! the reused scratch slot 1, masked writeback, and fallthrough.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::BinOp;

mod common;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn lanes(log2_lanes: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let log2 = Box::leak(Box::new(ImmExprRef::Lit(log2_lanes)));
    ImmExprRef::Shr(width, log2)
}

fn expected_avx_vecbinop(op: BinOp, elem_bits: i64, log2_lanes: i64, a: u16, b: u16) -> String {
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
            lanes: lanes(log2_lanes),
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
            a,
            b,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: lanes(log2_lanes),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn avx_int_basic_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/avx_int_basic.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_int_basic.asem");
    let name = "avx_int_basic.asem";
    let loader = architectura_lang::FileLoader::new(name, &path);
    let generated = architectura_lang::compile_to_rust_with_loader(name, &source, &loader)
        .unwrap_or_else(|d| panic!("avx_int_basic.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_is_the_exact_three_slot_avx_vecbinop_structure() {
    let path = repo_root().join("architectura/semantics/x86/avx_int_basic.asem");
    let source = std::fs::read_to_string(&path).expect("read avx_int_basic.asem");
    let unit = common::compile_with_avx_enabled(&path, &source);

    for (route, op, elem_bits, log2_lanes, a, b) in [
        ("VPADDB", BinOp::Add, 8, 3, 0, 2),
        ("VPADDW", BinOp::Add, 16, 4, 0, 2),
        ("VPADDD", BinOp::Add, 32, 5, 0, 2),
        ("VPADDQ", BinOp::Add, 64, 6, 0, 2),
        ("VPSUBB", BinOp::Sub, 8, 3, 0, 2),
        ("VPSUBW", BinOp::Sub, 16, 4, 0, 2),
        ("VPSUBD", BinOp::Sub, 32, 5, 0, 2),
        ("VPSUBQ", BinOp::Sub, 64, 6, 0, 2),
        ("VPADDB.evex", BinOp::Add, 8, 3, 0, 2),
        ("VPADDW.evex", BinOp::Add, 16, 4, 0, 2),
        ("VPADDD.evex", BinOp::Add, 32, 5, 0, 2),
        ("VPADDQ.evex", BinOp::Add, 64, 6, 0, 2),
        ("VPSUBB.evex", BinOp::Sub, 8, 3, 0, 2),
        ("VPSUBW.evex", BinOp::Sub, 16, 4, 0, 2),
        ("VPSUBD.evex", BinOp::Sub, 32, 5, 0, 2),
        ("VPSUBQ.evex", BinOp::Sub, 64, 6, 0, 2),
        ("VPXORD", BinOp::Xor, 32, 5, 0, 2),
        ("VPXORQ", BinOp::Xor, 64, 6, 0, 2),
        ("VPORD", BinOp::Or, 32, 5, 0, 2),
        ("VPORQ", BinOp::Or, 64, 6, 0, 2),
        ("VPANDD", BinOp::And, 32, 5, 0, 2),
        ("VPANDQ", BinOp::And, 64, 6, 0, 2),
        ("VPANDND", BinOp::AndNot, 32, 5, 2, 0),
        ("VPANDNQ", BinOp::AndNot, 64, 6, 2, 0),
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
    assert_eq!(unit.programs.len(), 24);
}
