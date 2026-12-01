//! Generated-module sync for the x86 RDRAND/RDSEED family.
//!
//! This file used to also pin the exact micro-op stream mirroring the former
//! `hardware_rng!` macro in `archsem-x86/src/programs.rs` against the
//! generated module. That check retired when the flag tail was rewritten as a
//! `flags` block: a block deliberately normalizes flag commit order and
//! shares constants across arms, so the slot-exact stream cannot be
//! reproduced, and comparing it would only assert that the rewrite had not
//! happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_hardware_rng.rs`, which executes the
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
fn hardware_rng_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/hardware_rng.asem"))
        .expect("read hardware_rng.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/hardware_rng_programs.rs"))
            .expect("read hardware_rng_programs.rs");

    let generated = archsem_lang::compile_to_rust("hardware_rng.asem", &source)
        .unwrap_or_else(|d| panic!("hardware_rng.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in hardware RNG module differs from the Asem compiler output"
    );
}

#[test]
fn hardware_rng_still_defines_exactly_two_programs() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/hardware_rng.asem"))
        .expect("read hardware_rng.asem");
    let unit = archsem_lang::compile("hardware_rng.asem", &source)
        .unwrap_or_else(|d| panic!("hardware_rng.asem must compile:\n{}", d.render()));

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(routes, ["RDRAND", "RDSEED"]);
}
