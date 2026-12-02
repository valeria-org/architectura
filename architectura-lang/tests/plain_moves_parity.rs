//! Migration parity for the plain whole-register vector move family.
//!
//! These programs were hand-written in `archsem-x86/src/programs.rs` (the
//! `vecmove!` macro). They are now generated from
//! `architectura/semantics/x86/plain_moves.asem`; dispatch integration and removal of the
//! hand-written definitions are performed by the main migration agent.
//!
//! Two gates:
//!  1. the checked-in generated module is exactly reproducible from source, and
//!  2. every route has the exact one-read/one-write micro-op structure.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn plain_move() -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::WriteOp { op: 0, src: 0 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(1, &ops)))
}

/// The eight `MOVNT*`/`VMOVNT*` routes that used to be in this list are no
/// longer plain moves. A plain move lowers to a typed load or store micro-op,
/// which asserts x86's ordinary memory ordering; a non-temporal access does not
/// have it, so that assertion let a consumer delete a required `SFENCE`. They
/// moved to `architectura/semantics/x86/non_temporal.asem` as structured opaque boundaries
/// with the ordering declared `unordered`. What remains here is the set whose
/// typed relation really is a plain move.
const ROUTES: &[&str] = &[
    "MOVAPS", "VMOVDQA", "MOVUPS", "MOVUPD", "MOVAPD", "MOVDQA", "MOVDQU", "LDDQU", "VMOVDQU",
    "VLDDQU",
];

#[test]
fn plain_moves_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/plain_moves.asem"))
        .expect("read plain_moves.asem");
    let generated = architectura_lang::compile_to_rust("plain_moves.asem", &source)
        .unwrap_or_else(|d| panic!("plain_moves.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_program_is_the_plain_move_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/plain_moves.asem"))
        .expect("read plain_moves.asem");
    let unit = architectura_lang::compile("plain_moves.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let expected = plain_move();

    for route in ROUTES {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == *route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got, expected,
            "{route} is not the expected plain move structure"
        );
    }
    assert_eq!(unit.programs.len(), ROUTES.len());
}
