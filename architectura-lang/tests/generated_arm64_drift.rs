//! Build-time Rust emission check for every ARM64 `.asem` source.
//!
//! `archsem-arm64/build.rs` compiles every `.asem` file under
//! `architectura/semantics/arm64/` into `OUT_DIR` via `SemanticsBuild`
//! (`compile_with_loader` + `emit::render_body`). This test sweeps the entire
//! `architectura/semantics/arm64/` directory to ensure every unit compiles, passes
//! canonical verification, and emits non-empty Rust bodies (skipping
//! declaration-only helper units).
//!
//! All failures are collected and reported together rather than stopping at the first.

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn is_empty_helper_unit(unit: &architectura_lang::CompiledUnit) -> bool {
    unit.programs.is_empty()
        && unit.forms.is_empty()
        && unit.write_hooks.is_empty()
        && unit.choice_keys.is_empty()
}

#[test]
fn every_arm64_asem_compiles_verifies_and_emits_rust_body() {
    let root = repo_root();
    let sources = root.join("architectura/semantics/arm64");

    let mut stems: Vec<String> = std::fs::read_dir(&sources)
        .expect("read architectura/semantics/arm64")
        .map(|entry| {
            entry
                .expect("read architectura/semantics/arm64 entry")
                .path()
        })
        .filter(|path| path.extension().is_some_and(|ext| ext == "asem"))
        .map(|path| {
            path.file_stem()
                .expect("asem file has a stem")
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    stems.sort();

    let mut emitted = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for stem in &stems {
        let file_name = format!("{stem}.asem");
        let path = sources.join(&file_name);
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {file_name}: {error}"));

        let loader = architectura_lang::FileLoader::new(&file_name, &path);
        match architectura_lang::compile_with_loader(
            &file_name,
            &source,
            &architectura_lang::RegisterEnv::new(),
            &loader,
        ) {
            Ok(unit) => {
                if is_empty_helper_unit(&unit) {
                    continue;
                }
                match architectura_lang::emit::render_body(&unit) {
                    Ok(rendered) => {
                        if rendered.trim().is_empty() {
                            failures.push(format!("{stem}: rendered Rust body is empty"));
                        } else {
                            emitted += 1;
                        }
                    }
                    Err(error) => {
                        failures.push(format!("{stem}: failed to render Rust body: {error}"));
                    }
                }
            }
            Err(diagnostics) => failures.push(format!(
                "{stem}: {file_name} does not compile:\n{}",
                diagnostics.render()
            )),
        }
    }

    assert!(
        emitted >= 1,
        "no non-empty arm64 modules were emitted; is architectura/semantics/arm64/ intact?"
    );
    assert!(
        failures.is_empty(),
        "{} arm64 modules failed to compile or emit Rust:\n\n{}",
        failures.len(),
        failures.join("\n")
    );
}
