//! Generated-module sync for the x86 PUSHF/POPF family.
//!
//! This file used to also pin each program's exact micro-op stream against the
//! handwritten `SemProgram` it was ported from. That check retired when the
//! POPF/POPFD/POPFQ flag tails were rewritten as `flags` blocks: a block
//! deliberately normalizes flag commit order and shares constants and derived
//! bits across arms, so the slot-exact stream cannot be reproduced, and
//! comparing it would only assert that the rewrite had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_flags_stack.rs`, which executes the
//! pre-rewrite program and the current one side by side over concrete inputs
//! and requires identical destination and determinate-flag values, plus an
//! identical declared flag-effect set. PUSHF/PUSHFD/PUSHFQ write no flags, so
//! they have no flag tail and are unaffected by the rewrite.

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

const EXPECTED_ROUTES: [&str; 6] = ["PUSHF", "PUSHFD", "PUSHFQ", "POPF", "POPFD", "POPFQ"];

#[test]
fn flags_stack_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/flags_stack.asem"))
        .expect("read flags_stack.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/flags_stack_programs.rs"))
            .expect("read flags_stack_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "flags_stack.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "flags_stack.asem",
            &root.join("semantics/x86/flags_stack.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("flags_stack.asem must compile:\n{}", diagnostics.render())
    });

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in flags_stack module differs from the Asem compiler output"
    );
}

#[test]
fn flags_stack_still_defines_exactly_the_six_expected_routes() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/flags_stack.asem"))
        .expect("read flags_stack.asem");
    let unit = archsem_lang::compile_with_loader(
        "flags_stack.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "flags_stack.asem",
            &root.join("semantics/x86/flags_stack.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("flags_stack.asem must compile:\n{}", diagnostics.render())
    });

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();

    let mut expected = EXPECTED_ROUTES;
    expected.sort_unstable();
    assert_eq!(routes, expected);
}
