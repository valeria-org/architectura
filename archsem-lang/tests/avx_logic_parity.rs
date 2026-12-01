//! Migration parity for the plain AVX 3-operand whole-register logic family.
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` using
//! `avx_wholereg!`. They are now generated from
//! `semantics/x86/avx_logic.asem`. The VPAND/VPOR/VPXOR/VPANDN routes keep the
//! exact three-slot, five-micro-op stream, including the reversed `AndNot`
//! operands for VPANDN. The FP-logic routes (VANDPS … VANDNPD) also serve the
//! EVEX AVX512DQ encodings, so their second-source read and destination write
//! sit behind `HasBroadcast`/`HasWriteMask`; with neither (every VEX encoding)
//! they resolve to that same `avx_wholereg!` stream.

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

/// The exact `avx_wholereg!` stream: two operand-width reads, one explicit
/// whole-register binary operation, a destination write, and fallthrough.
fn avx_whole_register_logic(op: BinOp, a: u16, b: u16) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::BinOp {
            dst: 2,
            op,
            a,
            b,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

/// The FP-logic stream: the `avx_wholereg!` slots and operation, with the
/// EVEX element broadcast of the second source (as `avx_vecbinop!`) and the
/// EVEX element write mask selected statically.
fn avx_fp_logic(op: BinOp, elem_bits: i64, log2_lanes: i64, a: u16, b: u16) -> String {
    let width = ImmExprRef::OperandWidth(0);
    let log2 = ImmExprRef::Lit(log2_lanes);
    let broadcast = [
        MicroOpRef::ReadOp {
            dst: 2,
            op: 2,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VBroadcast {
            dst: 1,
            scalar: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Shr(&width, &log2),
        },
    ];
    let full = [MicroOpRef::ReadOp {
        dst: 1,
        op: 2,
        w: ImmExprRef::OperandWidth(0),
    }];
    let masked = [MicroOpRef::WriteMasked {
        op: 0,
        src: 2,
        elem_bits: ImmExprRef::Lit(elem_bits),
        lanes: ImmExprRef::Shr(&width, &log2),
    }];
    let plain = [MicroOpRef::WriteOp { op: 0, src: 2 }];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then: &broadcast,
            els: &full,
        },
        MicroOpRef::BinOp {
            dst: 2,
            op,
            a,
            b,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::StaticIf {
            pred: BuildPred::HasWriteMask,
            then: &masked,
            els: &plain,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_logic.asem"))
        .expect("read avx_logic.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/avx_logic_programs.rs"))
            .expect("read avx_logic_programs.rs");

    let generated = archsem_lang::compile_to_rust("avx_logic.asem", &source)
        .unwrap_or_else(|d| panic!("avx_logic.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "avx_logic generated module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_program_is_the_exact_avx_whole_register_logic_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/avx_logic.asem"))
        .expect("read avx_logic.asem");
    let unit = archsem_lang::compile("avx_logic.asem", &source)
        .unwrap_or_else(|d| panic!("avx_logic.asem must compile:\n{}", d.render()));

    for (route, op, a, b) in [
        ("VPAND", BinOp::And, 0, 1),
        ("VPOR", BinOp::Or, 0, 1),
        ("VPXOR", BinOp::Xor, 0, 1),
        ("VPANDN", BinOp::AndNot, 1, 0),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            avx_whole_register_logic(op, a, b),
            "{route} is not the expected AVX whole-register logic structure"
        );
    }
    for (route, op, elem_bits, log2_lanes, a, b) in [
        ("VANDPS", BinOp::And, 32, 5, 0, 1),
        ("VANDPD", BinOp::And, 64, 6, 0, 1),
        ("VORPS", BinOp::Or, 32, 5, 0, 1),
        ("VORPD", BinOp::Or, 64, 6, 0, 1),
        ("VXORPS", BinOp::Xor, 32, 5, 0, 1),
        ("VXORPD", BinOp::Xor, 64, 6, 0, 1),
        ("VANDNPS", BinOp::AndNot, 32, 5, 1, 0),
        ("VANDNPD", BinOp::AndNot, 64, 6, 1, 0),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            avx_fp_logic(op, elem_bits, log2_lanes, a, b),
            "{route} is not the expected masked/broadcast FP logic structure"
        );
    }
    assert_eq!(unit.programs.len(), 12);
}
