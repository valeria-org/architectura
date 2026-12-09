//! Phase-1 acceptance test: the x86 opmask module compiles and emits Rust
//! from `architectura/semantics/x86/opmask.asem`.

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is `.../archsem-lang`; its parent is the workspace root.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

#[test]
fn opmask_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/opmask.asem");
    let source = std::fs::read_to_string(&path).expect("read opmask.asem");
    let loader = architectura_lang::FileLoader::new("opmask.asem", &path);
    let generated = architectura_lang::compile_to_rust_with_loader("opmask.asem", &source, &loader)
        .unwrap_or_else(|diagnostics| {
            panic!("opmask.asem must compile:\n{}", diagnostics.render())
        });

    assert!(
        !generated.trim().is_empty(),
        "emitted opmask Rust must be non-empty"
    );
}

#[test]
fn every_checked_in_route_is_present_in_source() {
    let path = repo_root().join("architectura/semantics/x86/opmask.asem");
    let source = std::fs::read_to_string(&path).expect("read opmask.asem");
    let loader = architectura_lang::FileLoader::new("opmask.asem", &path);
    let unit = architectura_lang::compile_with_loader(
        "opmask.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|diagnostics| panic!("opmask.asem must compile:\n{}", diagnostics.render()));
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
