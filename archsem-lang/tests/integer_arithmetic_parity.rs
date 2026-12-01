//! Generated-module sync for the scalar x86 MUL/IMUL/DIV/IDIV family.
//!
//! This file used to also pin each program's exact micro-op stream against the
//! handwritten `SemProgram` it was ported from. That check retired when the flag
//! tails were rewritten as `flags` blocks: a block deliberately normalizes flag
//! commit order and shares constants and derived bits across arms, so the
//! slot-exact stream cannot be reproduced, and comparing it would only assert
//! that the rewrite had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_integer_arithmetic.rs`, which executes the
//! pre-rewrite program and the current one side by side over concrete inputs and
//! requires identical destination and determinate-flag values, plus an identical
//! declared flag-effect set.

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
fn integer_arithmetic_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/integer_arithmetic.asem"))
        .expect("read integer_arithmetic.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/integer_arithmetic_programs.rs"),
    )
    .expect("read integer_arithmetic_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "integer_arithmetic.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "integer_arithmetic.asem",
            &root.join("semantics/x86/integer_arithmetic.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "integer_arithmetic.asem must compile:\n{}",
            diagnostics.render()
        )
    });
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in integer arithmetic module differs from Asem compiler output"
    );
}

#[test]
fn integer_arithmetic_still_defines_exactly_four_programs() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/integer_arithmetic.asem"))
        .expect("read integer_arithmetic.asem");
    let unit = archsem_lang::compile_with_loader(
        "integer_arithmetic.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "integer_arithmetic.asem",
            &root.join("semantics/x86/integer_arithmetic.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("integer_arithmetic.asem must compile:\n{}", d.render()));

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(routes, ["DIV", "IDIV", "IMUL", "MUL"]);
}
