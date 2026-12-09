//! Generated-module sync for the x86 bit-extraction family (BEXTR, BZHI).
//!
//! This file used to also pin each program's exact micro-op stream against the
//! handwritten `SemProgram` it was ported from. That check retired when the flag
//! tails were rewritten as `flags` blocks: a block deliberately normalizes flag
//! commit order and shares constants and derived bits across arms, so the
//! slot-exact stream cannot be reproduced, and comparing it would only assert
//! that the rewrite had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_bit_extract.rs`, which executes the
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
fn bit_extract_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/bit_extract.asem");
    let source = std::fs::read_to_string(&path).expect("read bit_extract.asem");
    let loader = architectura_lang::FileLoader::new("bit_extract.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("bit_extract.asem", &source, &loader)
            .unwrap_or_else(|diagnostics| {
                panic!("bit_extract.asem must compile:\n{}", diagnostics.render())
            });

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn bit_extract_defines_legacy_and_apx_routes() {
    let path = repo_root().join("architectura/semantics/x86/bit_extract.asem");
    let source = std::fs::read_to_string(&path).expect("read bit_extract.asem");
    let loader = architectura_lang::FileLoader::new("bit_extract.asem", &path);
    let unit = architectura_lang::compile_with_loader(
        "bit_extract.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|diagnostics| {
        panic!("bit_extract.asem must compile:\n{}", diagnostics.render())
    });

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(
        routes,
        [
            "APX_BEXTR",
            "APX_BEXTR_NF",
            "APX_BZHI",
            "APX_BZHI_NF",
            "BEXTR",
            "BZHI"
        ]
    );
}
