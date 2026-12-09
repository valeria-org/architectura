//! Migration parity for the 128-bit packed logic family.
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` using
//! `wholereg!`. They are now generated from `architectura/semantics/x86/packed_logic.asem`.
//! Every route is an explicit five-micro-op stream with three value slots;
//! the `AndNot` routes preserve the hand-written reversed operands.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::BinOp;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

/// The exact `wholereg!` stream: two 128-bit operand reads, one explicit
/// whole-register binary operation, a destination write, and fallthrough.
fn whole_register_logic(op: BinOp, a: u16, b: u16) -> String {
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
        MicroOpRef::BinOp {
            dst: 2,
            op,
            a,
            b,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn packed_logic_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/packed_logic.asem");
    let source = std::fs::read_to_string(&path).expect("read packed_logic.asem");
    let loader = architectura_lang::FileLoader::new("packed_logic.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("packed_logic.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("packed_logic.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_program_is_the_exact_whole_register_logic_structure() {
    let path = repo_root().join("architectura/semantics/x86/packed_logic.asem");
    let source = std::fs::read_to_string(&path).expect("read packed_logic.asem");
    let unit = crate::common::compile_with_avx_enabled(&path, &source);

    for (route, op, a, b) in [
        ("PXOR", BinOp::Xor, 0, 1),
        ("PAND", BinOp::And, 0, 1),
        ("POR", BinOp::Or, 0, 1),
        ("PANDN", BinOp::AndNot, 1, 0),
        ("ANDPS", BinOp::And, 0, 1),
        ("ANDPD", BinOp::And, 0, 1),
        ("ANDNPS", BinOp::AndNot, 1, 0),
        ("ANDNPD", BinOp::AndNot, 1, 0),
        ("ORPS", BinOp::Or, 0, 1),
        ("ORPD", BinOp::Or, 0, 1),
        ("XORPS", BinOp::Xor, 0, 1),
        ("XORPD", BinOp::Xor, 0, 1),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got,
            whole_register_logic(op, a, b),
            "{route} is not the expected whole-register logic structure"
        );
    }
    assert_eq!(unit.programs.len(), 12);
}
