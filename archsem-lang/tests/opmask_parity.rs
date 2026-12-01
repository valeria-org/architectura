//! Phase-1 acceptance test: the checked-in x86 opmask module must be exactly
//! reproducible from `semantics/x86/opmask.asem`.
//!
//! This is the first-slice contract from the plan: compile one `.asem` file into
//! the current checked-in opmask Rust programs and route matcher. We compare the
//! generated module body — from the `//!` module doc onward — byte-for-byte
//! against `archsem-x86/src/generated/opmask_programs.rs`. Only the top
//! provenance banner (which now names the `.asem` source) is allowed to differ.

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is `.../archsem-lang`; its parent is the workspace root.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

/// The module body from the first `//!` line onward, with CRLF normalized to LF.
fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

#[test]
fn opmask_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source_path = root.join("semantics/x86/opmask.asem");
    let target_path = root.join("archsem-x86/src/generated/opmask_programs.rs");

    let source = std::fs::read_to_string(&source_path)
        .unwrap_or_else(|error| panic!("read {}: {error}", source_path.display()));
    let checked_in = std::fs::read_to_string(&target_path)
        .unwrap_or_else(|error| panic!("read {}: {error}", target_path.display()));

    let generated =
        archsem_lang::compile_to_rust("opmask.asem", &source).unwrap_or_else(|diagnostics| {
            panic!("opmask.asem must compile:\n{}", diagnostics.render())
        });

    let generated_body = module_body(&generated);
    let checked_body = module_body(&checked_in);

    if generated_body != checked_body {
        // Surface the first divergence to make failures actionable.
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "opmask module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!(
            "opmask module length differs: generated {} bytes, checked-in {} bytes",
            generated_body.len(),
            checked_body.len()
        );
    }
}

#[test]
fn every_checked_in_route_is_present_in_source() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/opmask.asem")).unwrap();
    let unit = archsem_lang::compile("opmask.asem", &source).expect("compiles");
    let routes: Vec<&str> = unit.programs.iter().map(|p| p.route.as_str()).collect();
    for expected in [
        "KANDB", "KANDW", "KANDD", "KANDNB", "KANDNW", "KANDND", "KORB", "KORW", "KORD", "KXORB",
        "KXORW", "KXORD", "KNOTB", "KNOTW", "KNOTD", "KXNORB", "KXNORW", "KXNORD", "KADDB",
        "KADDW", "KADDD",
    ] {
        assert!(routes.contains(&expected), "missing route {expected}");
    }
    assert_eq!(routes.len(), 21);
}
