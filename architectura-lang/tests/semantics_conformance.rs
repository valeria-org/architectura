//! Conformance gate for every crate-local `<crate>/semantics/*.asem`:
//! each file must parse, type-check, canonically verify, AND render to Rust
//! without an emitter error. (The generated Rust is compiled into `OUT_DIR` by
//! each crate's `build.rs`.) This is the test CI runs in place of an
//! `archsemc check` sweep.

use std::path::{Path, PathBuf};

const SEMANTICS_CRATES: &[&str] = &[
    "architectura/semantics/x86",
    "architectura/semantics/arm64",
    "architectura/semantics/wasm",
    "architectura/semantics/evm",
    "architectura/semantics/cil",
    "architectura/semantics/lua",
    "architectura/semantics/python",
];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn collect_asem(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries =
        std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_asem(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("asem") {
            out.push(path);
        }
    }
}

#[test]
fn every_semantics_file_compiles_verifies_and_renders() {
    let root = repo_root();
    let mut files = Vec::new();
    for krate in SEMANTICS_CRATES {
        collect_asem(&root.join(krate), &mut files);
    }
    files.sort();
    assert!(
        !files.is_empty(),
        "no .asem files found under crate semantics/ directories"
    );

    // A unit that defines no programs is either a declaration library
    // (registers, shared fragments and bindings), which some other unit must
    // import, or a write-hook unit (`neon_vector_state.asem`), whose generated
    // `write_hook` is applied by the architecture's dispatch rather than
    // imported.
    let mut imported = std::collections::BTreeSet::new();
    for path in &files {
        let source = std::fs::read_to_string(path).unwrap();
        for line in source.lines() {
            if let Some(import) = line
                .trim()
                .strip_prefix("import \"")
                .and_then(|rest| rest.strip_suffix("\";"))
            {
                let target = path.parent().unwrap().join(import);
                imported.insert(std::fs::canonicalize(&target).unwrap_or(target));
            }
        }
    }

    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let source = std::fs::read_to_string(path).unwrap();

        // Parse + type-check + instantiate + canonically verify (finish()).
        let loader = architectura_lang::FileLoader::new(&name, path);
        let unit = architectura_lang::compile_with_loader(
            &name,
            &source,
            &architectura_lang::RegisterEnv::new(),
            &loader,
        )
        .unwrap_or_else(|d| panic!("{name} must compile:\n{}", d.render()));
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        assert!(
            !unit.programs.is_empty()
                || !unit.write_hooks.is_empty()
                || imported.contains(&canonical),
            "{name} produced no programs or write hooks and no unit imports it"
        );

        // Full-vocabulary Rust emission must not error.
        architectura_lang::emit::render_module(&name, &unit)
            .unwrap_or_else(|e| panic!("{name} must render to Rust: {e}"));
    }

    eprintln!(
        "conformance: {} semantics files verified + rendered",
        files.len()
    );
}
