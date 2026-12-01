//! Generated-module sync for the x86 scalar SSE/AVX COMIS/UCOMIS compares.
//!
//! This file used to also pin each program's exact micro-op stream against the
//! handwritten `SemProgram` it was ported from. That check retired when the flag
//! tails were rewritten as `flags` blocks: a block deliberately normalizes flag
//! commit order and shares constants and derived bits across arms, so the
//! slot-exact stream cannot be reproduced, and comparing it would only assert
//! that the rewrite had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_comis.rs`, which executes the pre-rewrite
//! program and the current one side by side over concrete inputs (via a host FP
//! hook, since `archsem-ref` otherwise refuses to evaluate floating point) and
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
fn comis_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/comis.asem")).expect("read comis.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/comis_programs.rs"))
            .expect("read comis_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "comis.asem",
        &source,
        &archsem_lang::FileLoader::new("comis.asem", &root.join("semantics/x86/comis.asem")),
    )
    .unwrap_or_else(|diagnostics| panic!("comis.asem must compile:\n{}", diagnostics.render()));
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn comis_still_defines_exactly_ten_programs() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/comis.asem")).expect("read comis.asem");
    let unit = archsem_lang::compile_with_loader(
        "comis.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new("comis.asem", &root.join("semantics/x86/comis.asem")),
    )
    .unwrap_or_else(|diagnostics| panic!("comis.asem must compile:\n{}", diagnostics.render()));

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(
        routes,
        [
            "COMISD", "COMISS", "UCOMISD", "UCOMISS", "VCOMISD", "VCOMISH", "VCOMISS", "VUCOMISD",
            "VUCOMISH", "VUCOMISS",
        ]
    );
}
