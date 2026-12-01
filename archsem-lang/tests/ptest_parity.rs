//! Generated-module sync for the whole-register PTEST/VPTEST family.
//!
//! This file used to also pin each program's exact micro-op stream against the
//! handwritten `ptest!` stream in `archsem-x86/src/programs.rs`. That check
//! retired when the flag tails were rewritten as `flags` blocks: a block
//! deliberately normalizes flag commit order and shares constants and derived
//! bits across arms, so the slot-exact stream cannot be reproduced, and
//! comparing it would only assert that the rewrite had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_ptest.rs`, which executes the
//! pre-rewrite program and the current one side by side over concrete 128-bit
//! inputs and requires identical destination and determinate-flag values, plus
//! an identical declared flag-effect set.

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
fn ptest_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/ptest.asem")).expect("read ptest.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/ptest_programs.rs"))
            .expect("read ptest_programs.rs");

    let generated = archsem_lang::compile_to_rust("ptest.asem", &source)
        .unwrap_or_else(|d| panic!("ptest.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in ptest module differs from the Asem compiler output"
    );
}

#[test]
fn ptest_still_defines_exactly_two_programs() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/ptest.asem")).expect("read ptest.asem");
    let unit = archsem_lang::compile("ptest.asem", &source)
        .unwrap_or_else(|d| panic!("ptest.asem must compile:\n{}", d.render()));

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(routes, ["PTEST", "VPTEST"]);
}
