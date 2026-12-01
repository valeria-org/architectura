//! Generated-module sync for the AVX-512 KORTEST/KTEST opmask-test family.
//!
//! This file used to also pin each program's exact micro-op stream against the
//! handwritten `kortest!`/`ktest!` streams it was ported from. That check
//! retired when the flag tails were rewritten as `flags` blocks: a block
//! deliberately normalizes flag commit order and shares constants and derived
//! bits across arms, so the slot-exact stream cannot be reproduced, and
//! comparing it would only assert that the rewrite had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_opmask_test.rs`, which executes the
//! pre-rewrite program and the current one side by side over concrete opmask
//! inputs and requires identical determinate-flag values, plus an identical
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
fn opmask_test_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/opmask_test.asem"))
        .expect("read opmask_test.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/opmask_test_programs.rs"))
            .expect("read opmask_test_programs.rs");

    let generated =
        archsem_lang::compile_to_rust("opmask_test.asem", &source).unwrap_or_else(|diagnostics| {
            panic!("opmask_test.asem must compile:\n{}", diagnostics.render())
        });

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in opmask-test module differs from the Asem compiler output"
    );
}

#[test]
fn opmask_test_still_defines_exactly_eight_programs() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/opmask_test.asem"))
        .expect("read opmask_test.asem");
    let unit = archsem_lang::compile("opmask_test.asem", &source).unwrap_or_else(|diagnostics| {
        panic!("opmask_test.asem must compile:\n{}", diagnostics.render())
    });

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(
        routes,
        ["KORTESTB", "KORTESTD", "KORTESTQ", "KORTESTW", "KTESTB", "KTESTD", "KTESTQ", "KTESTW",]
    );
}
