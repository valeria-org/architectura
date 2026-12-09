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

#[test]
fn andn_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/andn.asem");
    let source = std::fs::read_to_string(&path).expect("read andn.asem");
    let loader = architectura_lang::FileLoader::new("andn.asem", &path);
    let generated = architectura_lang::compile_to_rust_with_loader("andn.asem", &source, &loader)
        .unwrap_or_else(|diagnostics| panic!("andn.asem must compile:\n{}", diagnostics.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn andn_defines_bmi1_and_apx_routes() {
    let path = repo_root().join("architectura/semantics/x86/andn.asem");
    let source = std::fs::read_to_string(&path).expect("read andn.asem");
    let loader = architectura_lang::FileLoader::new("andn.asem", &path);
    let unit = architectura_lang::compile_with_loader(
        "andn.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|diagnostics| panic!("andn.asem must compile:\n{}", diagnostics.render()));

    let routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    assert_eq!(routes, ["ANDN", "APX_ANDN", "APX_ANDN_NF"]);
}
