//! Migration parity for the 128-bit packed logic family.
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` using
//! `wholereg!`. They are now generated from `semantics/x86/packed_logic.asem`.
//! Every route is an explicit five-micro-op stream with three value slots;
//! the `AndNot` routes preserve the hand-written reversed operands.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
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
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_logic.asem"))
        .expect("read packed_logic.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/packed_logic_programs.rs"))
            .expect("read packed_logic_programs.rs");

    let generated = archsem_lang::compile_to_rust("packed_logic.asem", &source)
        .unwrap_or_else(|d| panic!("packed_logic.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "packed_logic module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!("packed_logic module length differs; regenerate with archsemc build --emit rust --write");
    }
}

#[test]
fn each_program_is_the_exact_whole_register_logic_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_logic.asem"))
        .expect("read packed_logic.asem");
    let unit = archsem_lang::compile("packed_logic.asem", &source)
        .unwrap_or_else(|d| panic!("packed_logic.asem must compile:\n{}", d.render()));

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
