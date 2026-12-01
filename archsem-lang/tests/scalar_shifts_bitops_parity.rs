//! Generated-module sync for the x86 scalar shift/rotate/double-shift/BT family.
//!
//! This file used to also pin each program's exact micro-op stream — masked and
//! effective counts, count-zero flag preservation, undefined-value choices, and
//! the BT memory/register static-form dispatch — against the handwritten
//! `SemProgram` it was ported from. That check retired when the flag tails
//! became `flags` blocks: a block deliberately normalizes flag commit order and
//! shares constants and derived bits across arms, so the slot-exact stream
//! cannot be reproduced, and comparing it would only assert that the rewrite
//! had not happened.
//!
//! The semantics are covered instead — and more strongly — by
//! `archsem-ref/tests/flag_migration_scalar_shifts_bitops.rs`, which executes
//! the pre-rewrite program and the current one side by side over concrete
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
fn scalar_shifts_bitops_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/scalar_shifts_bitops.asem"))
        .expect("read scalar_shifts_bitops.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/scalar_shifts_bitops_programs.rs"),
    )
    .expect("read scalar_shifts_bitops_programs.rs");

    let generated = archsem_lang::compile_to_rust("scalar_shifts_bitops.asem", &source)
        .unwrap_or_else(|diagnostics| {
            panic!(
                "scalar_shifts_bitops.asem must compile:\n{}",
                diagnostics.render()
            )
        });

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in scalar_shifts_bitops module differs from the Asem compiler output"
    );
}

#[test]
fn scalar_shifts_bitops_still_defines_the_expected_routes() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/scalar_shifts_bitops.asem"))
        .expect("read scalar_shifts_bitops.asem");
    let unit = archsem_lang::compile("scalar_shifts_bitops.asem", &source)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));

    let mut routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(
        routes,
        [
            "BT", "BTC", "BTR", "BTS", "RCL", "RCR", "ROL", "ROR", "SAL", "SAR", "SHL", "SHLD",
            "SHR", "SHRD",
        ]
    );
}
