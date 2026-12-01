//! Migration parity for the x86 flag-transfer family (SAHF/LAHF).
//!
//! The programs were hand-written in `archsem-x86/src/programs.rs` and are now
//! generated from `semantics/x86/flag_transfer.asem`.
//!
//! This file used to also pin SAHF's exact micro-op stream against the
//! handwritten `SemProgram` it was ported from. That check retired when SAHF's
//! flag tail was rewritten as a `flags` block: a block deliberately normalizes
//! flag commit order and shares constants and derived bits across arms, so the
//! slot-exact stream cannot be reproduced, and comparing it would only assert
//! that the rewrite had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_flag_transfer.rs`, which executes the
//! pre-rewrite program and the current one side by side over concrete AH byte
//! values and requires identical flag-register and declared flag-effect
//! outcomes.

use std::path::PathBuf;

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

#[test]
fn flag_transfer_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/flag_transfer.asem"))
        .expect("read flag_transfer.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/flag_transfer_programs.rs"))
            .expect("read flag_transfer_programs.rs");

    let generated = archsem_lang::compile_to_rust("flag_transfer.asem", &source).unwrap_or_else(
        |diagnostics| panic!("flag_transfer.asem must compile:\n{}", diagnostics.render()),
    );

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in flag_transfer module differs from the Asem compiler output"
    );
}

#[test]
fn flag_transfer_still_defines_exactly_two_programs() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/flag_transfer.asem"))
        .expect("read flag_transfer.asem");
    let unit = archsem_lang::compile("flag_transfer.asem", &source).unwrap_or_else(|diagnostics| {
        panic!("flag_transfer.asem must compile:\n{}", diagnostics.render())
    });

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(routes, ["LAHF", "SAHF"]);
}
