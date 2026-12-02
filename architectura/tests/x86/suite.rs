//! Every integration test of `archsem-x86`, built as one test binary.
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
//! To run the tests of one file: `cargo test -p archsem-x86 --test suite -- <file>::`.

// Several test files load the same helper file (for example a shared
// fixture or harness) as their own private module, as they did when each file
// was a separate crate.
#![allow(clippy::duplicate_mod)]

#[path = "avx_complete.rs"]
mod avx_complete;
#[path = "cet_shadow_stack_parity.rs"]
mod cet_shadow_stack_parity;
#[path = "conditional_move_form_catalog.rs"]
mod conditional_move_form_catalog;
#[path = "crypto_generated_parity.rs"]
mod crypto_generated_parity;
#[path = "fixed_immediate_one_audit.rs"]
mod fixed_immediate_one_audit;
#[path = "fp_exception_status.rs"]
mod fp_exception_status;
#[path = "fp_mask_status_audit.rs"]
mod fp_mask_status_audit;
#[path = "fp_rounding_source_audit.rs"]
mod fp_rounding_source_audit;
#[path = "memory_fault_suppression_audit.rs"]
mod memory_fault_suppression_audit;
#[path = "move_mask_form_catalog.rs"]
mod move_mask_form_catalog;
#[path = "mvex_form_catalog_audit.rs"]
mod mvex_form_catalog_audit;
#[path = "opaque_expansion.rs"]
mod opaque_expansion;
#[path = "pcmpstr_exact_parity.rs"]
mod pcmpstr_exact_parity;
#[path = "scalar_gpr_core_parity.rs"]
mod scalar_gpr_core_parity;
#[path = "shift_bit_exact_parity.rs"]
mod shift_bit_exact_parity;
#[path = "string_ops_exact_parity.rs"]
mod string_ops_exact_parity;
#[path = "system_boundary_contracts.rs"]
mod system_boundary_contracts;
#[path = "system_state_opaque_parity.rs"]
mod system_state_opaque_parity;
#[path = "write_probe_audit.rs"]
mod write_probe_audit;

/// Fails when a `tests/*.rs` file is neither a module of this suite nor its own
/// `[[test]]` target, since `autotests = false` would silently skip it.
#[test]
fn every_test_file_is_built() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let suite = include_str!("suite.rs");
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let mut missing = Vec::new();
    for entry in std::fs::read_dir(root.join("tests/x86")).expect("list tests/") {
        let file = entry.expect("read tests/ entry").file_name();
        let file = file.to_string_lossy();
        if !file.ends_with(".rs") || file == "suite.rs" {
            continue;
        }
        let module = format!("#[path = \"{file}\"]");
        let target = format!("path = \"tests/x86/{file}\"");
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
