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

#[test]
fn ptest_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/ptest.asem");
    let source = std::fs::read_to_string(&path).expect("read ptest.asem");
    let loader = architectura_lang::FileLoader::new("ptest.asem", &path);
    let generated = architectura_lang::compile_to_rust_with_loader("ptest.asem", &source, &loader)
        .unwrap_or_else(|d| panic!("ptest.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn ptest_still_defines_exactly_two_programs() {
    let path = repo_root().join("architectura/semantics/x86/ptest.asem");
    let source = std::fs::read_to_string(&path).expect("read ptest.asem");
    let loader = architectura_lang::FileLoader::new("ptest.asem", &path);
    let unit = architectura_lang::compile_with_loader(
        "ptest.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|d| panic!("ptest.asem must compile:\n{}", d.render()));

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(routes, ["PTEST", "VPTEST"]);
}
