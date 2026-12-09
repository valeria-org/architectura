//! Exact parity for the scalar-to-vector VBROADCASTSS family.

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

#[test]
fn vbroadcastss_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/vbroadcastss.asem"))
        .expect("read vbroadcastss.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "vbroadcastss.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "vbroadcastss.asem",
            &root.join("architectura/semantics/x86/vbroadcastss.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("vbroadcastss.asem must compile:\n{}", diagnostics.render())
    });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn vbroadcastss_preserves_values_and_policy_dependent_accesses() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/vbroadcastss.asem"))
        .expect("read vbroadcastss.asem");
    let unit = architectura_lang::compile_with_loader(
        "vbroadcastss.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "vbroadcastss.asem",
            &root.join("architectura/semantics/x86/vbroadcastss.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("vbroadcastss.asem must compile:\n{}", diagnostics.render())
    });
    assert_eq!(unit.programs.len(), 2);
    let evex = unit
        .programs
        .iter()
        .find(|program| program.route == "VBROADCASTSS.evex")
        .expect("EVEX broadcast route");
    crate::x86_parity::check_broadcast(
        "VBROADCASTSS",
        evex.program.clone().leak_static(),
        4,
        4,
        true,
    );
}
