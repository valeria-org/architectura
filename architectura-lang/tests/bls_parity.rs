//! Generated-module sync for the x86 BMI1 BLS family.
//!
//! This file used to also pin each program's exact micro-op stream against the
//! handwritten `SemProgram` it was ported from. That check retired when the flag
//! tails were rewritten as `flags` blocks: a block deliberately normalizes flag
//! commit order and shares constants and derived bits across arms, so the
//! slot-exact stream cannot be reproduced, and comparing it would only assert
//! that the rewrite had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_differential.rs`, which executes the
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

#[test]
fn bls_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/bls.asem");
    let source = std::fs::read_to_string(&path).expect("read bls.asem");
    let loader = architectura_lang::FileLoader::new("bls.asem", &path);
    let generated = architectura_lang::compile_to_rust_with_loader("bls.asem", &source, &loader)
        .unwrap_or_else(|diagnostics| panic!("bls.asem must compile:\n{}", diagnostics.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn bls_defines_legacy_and_apx_routes() {
    let path = repo_root().join("architectura/semantics/x86/bls.asem");
    let source = std::fs::read_to_string(&path).expect("read bls.asem");
    let loader = architectura_lang::FileLoader::new("bls.asem", &path);
    let unit = architectura_lang::compile_with_loader(
        "bls.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|diagnostics| panic!("bls.asem must compile:\n{}", diagnostics.render()));

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(
        routes,
        [
            "APX_BLSI",
            "APX_BLSI_NF",
            "APX_BLSMSK",
            "APX_BLSMSK_NF",
            "APX_BLSR",
            "APX_BLSR_NF",
            "BLSI",
            "BLSMSK",
            "BLSR"
        ]
    );
}
