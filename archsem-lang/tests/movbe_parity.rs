//! Structural parity for the explicit MOVBE family.
//!
//! The source reproduces the two-slot hand-written MOVBE stream from
//! `archsem-x86/src/programs.rs`: read, concrete byte-swap, write, fallthrough.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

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

fn movbe() -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::UnOp {
            dst: 1,
            op: archsem_core::UnOp::Bswap,
            a: 0,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::WriteOp { op: 0, src: 1 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

#[test]
fn movbe_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/movbe.asem")).expect("read movbe.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/movbe_programs.rs"))
            .expect("read movbe_programs.rs");

    let generated = archsem_lang::compile_to_rust("movbe.asem", &source)
        .unwrap_or_else(|d| panic!("movbe.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in MOVBE module differs from the Asem compiler output"
    );
}

#[test]
fn movbe_is_the_exact_two_slot_structure() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/movbe.asem")).expect("read movbe.asem");
    let unit = archsem_lang::compile("movbe.asem", &source)
        .unwrap_or_else(|d| panic!("movbe.asem must compile:\n{}", d.render()));
    let program = unit
        .programs
        .iter()
        .find(|program| program.route == "MOVBE")
        .expect("MOVBE route is present");

    assert_eq!(program.program.slot_count(), 2, "MOVBE slot count");
    assert_eq!(
        format!("{}", display_sem_program(&program.program.as_program())),
        movbe(),
        "MOVBE is not the exact hand-written structure"
    );
    assert_eq!(unit.programs.len(), 1);
}
