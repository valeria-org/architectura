//! Generated-module sync for the x86 BMI1 ANDN instruction.
//!
//! This file used to also pin the program's exact micro-op stream against the
//! handwritten `SemProgram` it was ported from. That check retired when the
//! flag tail was rewritten as a `flags` block: a block deliberately normalizes
//! flag commit order and shares constants and derived bits across arms, so the
//! slot-exact stream cannot be reproduced, and comparing it would only assert
//! that the rewrite had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_andn.rs`, which executes the
//! pre-rewrite program and the current one side by side over concrete inputs
//! and requires identical destination and determinate-flag values, plus an
//! identical declared flag-effect set.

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
fn andn_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/andn.asem")).expect("read andn.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/andn_programs.rs"))
            .expect("read andn_programs.rs");

    let generated = archsem_lang::compile_to_rust("andn.asem", &source)
        .unwrap_or_else(|diagnostics| panic!("andn.asem must compile:\n{}", diagnostics.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in andn module differs from the Asem compiler output"
    );
}

#[test]
fn andn_still_defines_exactly_one_program() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/andn.asem")).expect("read andn.asem");
    let unit = archsem_lang::compile("andn.asem", &source)
        .unwrap_or_else(|diagnostics| panic!("andn.asem must compile:\n{}", diagnostics.render()));

    let routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    assert_eq!(routes, ["ANDN"]);
}
