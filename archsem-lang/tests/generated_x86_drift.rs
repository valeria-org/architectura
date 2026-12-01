//! Generated-module drift check for every x86 `.asem` source.
//!
//! `semantics/x86/<stem>.asem` is the source; `archsem-x86/src/generated/<stem>_programs.rs`
//! is checked-in output of `archsemc build --emit rust --out <that file> --write <stem>.asem`. Most
//! modules also have a dedicated `<stem>_parity.rs` test; this one sweeps all of them
//! so a module without its own test cannot drift unnoticed. Sources with no generated
//! counterpart (they are not emitted to Rust) are skipped.
//!
//! All mismatches are collected and reported together rather than stopping at the first.

use std::path::PathBuf;

/// Stems whose checked-in module is known to differ from the compiler output.
///
/// Empty means no known drift. Adding a stem here silences it, so each entry needs a
/// comment saying why it is tolerated; an entry that stops drifting fails the test so
/// the allowlist cannot go stale.
const KNOWN_DRIFT: &[&str] = &[];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

/// Everything from the first `//!` line on: skips the provenance banner, exactly as
/// the per-module parity tests do.
fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

#[test]
fn every_x86_asem_reproduces_its_checked_in_module() {
    let root = repo_root();
    let sources = root.join("semantics/x86");
    let generated = root.join("archsem-x86/src/generated");

    let mut stems: Vec<String> = std::fs::read_dir(&sources)
        .expect("read semantics/x86")
        .map(|entry| entry.expect("read semantics/x86 entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "asem"))
        .map(|path| {
            path.file_stem()
                .expect("asem file has a stem")
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    stems.sort();

    let mut checked = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for stem in &stems {
        let checked_in_path = generated.join(format!("{stem}_programs.rs"));
        if !checked_in_path.exists() {
            continue;
        }
        checked += 1;

        let file_name = format!("{stem}.asem");
        let source = std::fs::read_to_string(sources.join(&file_name))
            .unwrap_or_else(|error| panic!("read {file_name}: {error}"));
        let checked_in = std::fs::read_to_string(&checked_in_path)
            .unwrap_or_else(|error| panic!("read {stem}_programs.rs: {error}"));

        let loader = archsem_lang::FileLoader::new(&file_name, &sources.join(&file_name));
        let drift = match archsem_lang::compile_to_rust_with_loader(&file_name, &source, &loader) {
            Ok(rendered) => {
                if module_body(&rendered) == module_body(&checked_in) {
                    None
                } else {
                    Some(format!(
                        "{stem}: checked-in module differs from compiler output"
                    ))
                }
            }
            Err(diagnostics) => Some(format!(
                "{stem}: {file_name} does not compile:\n{}",
                diagnostics.render()
            )),
        };

        match (drift, KNOWN_DRIFT.contains(&stem.as_str())) {
            (Some(message), false) => failures.push(message),
            (Some(_), true) => {}
            (None, true) => failures.push(format!(
                "{stem}: listed in KNOWN_DRIFT but no longer drifts; remove it from the allowlist"
            )),
            (None, false) => {}
        }
    }

    let stale: Vec<&&str> = KNOWN_DRIFT
        .iter()
        .filter(|entry| !stems.iter().any(|stem| stem == **entry))
        .collect();
    if !stale.is_empty() {
        failures.push(format!("KNOWN_DRIFT names unknown modules: {stale:?}"));
    }

    assert!(
        checked >= 100,
        "only {checked} x86 modules were matched to generated output; is the layout still \
         semantics/x86/<stem>.asem -> archsem-x86/src/generated/<stem>_programs.rs?"
    );
    assert!(
        failures.is_empty(),
        "{} of {checked} x86 modules drifted from their .asem source \
         (regenerate with `archsemc build --emit rust --write <file>.asem`):\n\n{}",
        failures.len(),
        failures.join("\n")
    );
}
