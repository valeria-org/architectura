//! The checked-in generated programs must be exactly what `archsemc` emits
//! from `semantics/cil/*.asem`. This is the freshness gate the workspace's
//! all-features CI job runs; the same comparison is
//! `archsemc build --emit rust --out <generated> --check <source>`.

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    // Skip the provenance header: it names the source file, and this test
    // compiles from an in-memory string.
    match normalized.find("//!") {
        Some(start) => normalized[start..].to_owned(),
        None => normalized,
    }
}

fn parity(source_name: &str, generated_name: &str) {
    let root = env!("CARGO_MANIFEST_DIR");
    let source = std::fs::read_to_string(format!("{root}/../semantics/cil/{source_name}"))
        .expect("semantics/cil source is present");
    let checked_in = std::fs::read_to_string(format!("{root}/src/generated/{generated_name}"))
        .expect("generated module is present");
    let generated = archsem_lang::compile_to_rust(source_name, &source)
        .unwrap_or_else(|d| panic!("{source_name} must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated CIL programs diverge from {source_name}; regenerate with \
         archsemc build --emit rust --out archsem-cil/src/generated/{generated_name} \
         --write semantics/cil/{source_name}"
    );
}

#[test]
fn checked_in_core_programs_are_reproducible_from_asem() {
    parity("core.asem", "core_programs.rs");
}

#[test]
fn checked_in_scalar_programs_are_reproducible_from_asem() {
    parity("scalar.asem", "scalar_programs.rs");
}

#[test]
fn checked_in_object_programs_are_reproducible_from_asem() {
    parity("object.asem", "object_programs.rs");
}
