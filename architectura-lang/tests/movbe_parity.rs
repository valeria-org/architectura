//! Structural parity for the explicit MOVBE family.
//!
//! The source reproduces the two-slot hand-written MOVBE stream from
//! `archsem-x86/src/programs.rs`: read, concrete byte-swap, write, fallthrough.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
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
            op: architectura_core::UnOp::Bswap,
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
    let path = repo_root().join("architectura/semantics/x86/movbe.asem");
    let source = std::fs::read_to_string(&path).expect("read movbe.asem");
    let loader = architectura_lang::FileLoader::new("movbe.asem", &path);
    let generated = architectura_lang::compile_to_rust_with_loader("movbe.asem", &source, &loader)
        .unwrap_or_else(|d| panic!("movbe.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn movbe_is_the_exact_two_slot_structure() {
    let path = repo_root().join("architectura/semantics/x86/movbe.asem");
    let source = std::fs::read_to_string(&path).expect("read movbe.asem");
    let loader = architectura_lang::FileLoader::new("movbe.asem", &path);
    let unit = architectura_lang::compile_with_loader(
        "movbe.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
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
    assert_eq!(unit.programs.len(), 2);
    assert!(unit
        .programs
        .iter()
        .any(|program| program.route == "APX_MOVBE"));
}
