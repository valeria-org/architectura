//! The checked-in generated programs must be exactly what `archsemc` emits
//! from `semantics/evm/*.asem`. This is the freshness gate the workspace's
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
    let source = std::fs::read_to_string(format!("{root}/../semantics/evm/{source_name}"))
        .expect("semantics/evm source is present");
    let checked_in = std::fs::read_to_string(format!("{root}/src/generated/{generated_name}"))
        .expect("generated module is present");
    let unit = archsem_lang::compile(source_name, &source)
        .unwrap_or_else(|d| panic!("{source_name} must compile:\n{}", d.render()));
    // The target table changes with a jump's case count, but never its
    // stack effect. Check *every* instantiation against the consumer API.
    let routes: std::collections::BTreeMap<_, _> = archsem_evm::route::all_routes()
        .into_iter()
        .map(|r| (r.to_string(), r.stack_effect()))
        .collect();
    for p in &unit.programs {
        assert_eq!(p.stack_effect, Some(routes[&p.route]), "{}", p.route);
    }
    let generated = archsem_lang::emit::render_module(source_name, &unit).unwrap();
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated EVM programs diverge from {source_name}; regenerate with \
         archsemc build --emit rust --out archsem-evm/src/generated/{generated_name} \
         --write semantics/evm/{source_name}"
    );
}

#[test]
fn checked_in_scalar_programs_are_reproducible_from_asem() {
    parity("scalar.asem", "scalar_programs.rs");
}

#[test]
fn checked_in_core_programs_are_reproducible_from_asem() {
    parity("core.asem", "core_programs.rs");
}

#[test]
fn checked_in_external_programs_are_reproducible_from_asem() {
    parity("external.asem", "external_programs.rs");
}
