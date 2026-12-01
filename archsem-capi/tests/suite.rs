//! Every integration test of `archsem-capi`, built as one test binary.
//!
//! By default Cargo builds each `tests/*.rs` file as its own executable, links
//! the crate and all of its dependencies (the generated instruction tables
//! included) into every one, and runs the executables one after another.
//! `Cargo.toml` turns `autotests` off and builds this file instead. Each test
//! file is a module of it, so the crate's tests link once and run in parallel
//! with each other.
//!
//! When you add a file under `tests/`, add a `#[path]` module for it below (or,
//! if it must run in its own process, a `[[test]]` target in `Cargo.toml`).
//! `every_test_file_is_built` fails when a file is in neither place.
//!
//! To run the tests of one file: `cargo test -p archsem-capi --test suite -- <file>::`.

#[path = "analysis.rs"]
mod analysis;
#[path = "c_api.rs"]
mod c_api;
#[path = "cfg.rs"]
mod cfg;
#[path = "fp.rs"]
mod fp;
#[path = "frontends.rs"]
mod frontends;
#[path = "function_machine.rs"]
mod function_machine;
#[path = "guest_values.rs"]
mod guest_values;
#[path = "header.rs"]
mod header;
#[path = "machine.rs"]
mod machine;
#[path = "memory_privilege.rs"]
mod memory_privilege;
#[path = "optimize.rs"]
mod optimize;
#[path = "records.rs"]
mod records;
#[path = "registers.rs"]
mod registers;
#[path = "symex.rs"]
mod symex;
#[path = "x86_32_functions.rs"]
mod x86_32_functions;

/// Fails when a `tests/*.rs` file is neither a module of this suite nor its own
/// `[[test]]` target, since `autotests = false` would silently skip it.
#[test]
fn every_test_file_is_built() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let suite = include_str!("suite.rs");
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let mut missing = Vec::new();
    for entry in std::fs::read_dir(root.join("tests")).expect("list tests/") {
        let file = entry.expect("read tests/ entry").file_name();
        let file = file.to_string_lossy();
        if !file.ends_with(".rs") || file == "suite.rs" {
            continue;
        }
        let module = format!("#[path = \"{file}\"]");
        let target = format!("path = \"tests/{file}\"");
        if !suite.contains(&module) && !manifest.contains(&target) {
            missing.push(file.into_owned());
        }
    }
    missing.sort();
    assert!(
        missing.is_empty(),
        "add a `#[path]` module to tests/suite.rs (or a `[[test]]` target to Cargo.toml) for: {missing:?}"
    );
}
