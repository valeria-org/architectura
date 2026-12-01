//! Structural parity for the integer `CMOVcc` family.
//!
//! `conditional_move.asem` gives x86 `CMOVcc` one program for all sixteen
//! conditions: evaluate the instruction's predicate, read the source and the
//! prior destination, select, write back. `CMOVcc` is always two operands, so
//! the body reads its own destination as the false value.
//!
//! The behavioural counterpart lives in
//! `archsem-ref/tests/x86_conditional_move.rs`, which runs every encodable
//! `CMOVcc` and compares the emitted actions.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{CondSrc, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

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

fn source() -> String {
    std::fs::read_to_string(repo_root().join("semantics/x86/conditional_move.asem"))
        .expect("read conditional_move.asem")
}

/// Evaluate the instruction's own predicate, read the source and the prior
/// destination at the destination width, select between them, write back.
fn cmovcc() -> String {
    let ops = [
        MicroOpRef::EvalCond {
            dst: 0,
            cond: CondSrc::InsnPredicate,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::ReadOp {
            dst: 2,
            op: 0,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::Select {
            dst: 3,
            cond: 0,
            a: 1,
            b: 2,
        },
        MicroOpRef::WriteOp { op: 0, src: 3 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

#[test]
fn conditional_move_asem_reproduces_checked_in_module() {
    let checked_in = std::fs::read_to_string(
        repo_root().join("archsem-x86/src/generated/conditional_move_programs.rs"),
    )
    .expect("read conditional_move_programs.rs");

    let generated = archsem_lang::compile_to_rust("conditional_move.asem", &source())
        .unwrap_or_else(|d| panic!("conditional_move.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in CMOVcc module differs from the Asem compiler output"
    );
}

#[test]
fn cmovcc_is_the_exact_four_slot_structure() {
    let unit = archsem_lang::compile("conditional_move.asem", &source())
        .unwrap_or_else(|d| panic!("conditional_move.asem must compile:\n{}", d.render()));
    let program = unit
        .programs
        .iter()
        .find(|program| program.route == "CMOVcc")
        .expect("CMOVcc route is present");

    assert_eq!(program.program.slot_count(), 4, "CMOVcc slot count");
    assert_eq!(
        format!("{}", display_sem_program(&program.program.as_program())),
        cmovcc(),
        "CMOVcc is not the exact hand-written structure"
    );
    assert_eq!(
        unit.programs.len(),
        1,
        "one program serves all sixteen conditions"
    );
}
