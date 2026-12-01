//! What "the checked-in module is up to date" has to mean.
//!
//! A `features()`/`modes()`-only form edit changes no micro-op, so every
//! program, route, and test in the emitted module is byte-identical and only
//! the form catalog moves. A freshness check that compares the module body
//! therefore accepts the stale catalog — the exact hole these tests pin shut,
//! by requiring the comparison to name the catalog as out of date.

use archsem_lang::emit::{module_differences, ModuleSection};

const SOURCE: &str = r#"
language asem 1.0;
module x86.freshness;

pattern move_gpr {
    let value = read operand 1 : bits<64>;
    write operand 0 <- value;
    finish fallthrough;
}

form MOV_R64_RM64 for move_gpr {
    decoder "Mov_r64_rm64";
    family legacy;
    modes(64);
    features(avx);
    lowering copy;
    operand 0 write reg gpr : bits<64>;
    operand 1 read rm gpr : bits<64>;
}
"#;

fn render(name: &str, source: &str) -> String {
    archsem_lang::compile_to_rust(name, source)
        .unwrap_or_else(|diagnostics| panic!("source must compile:\n{}", diagnostics.render()))
}

#[test]
fn an_unedited_source_matches_its_module_in_every_section() {
    let first = render("freshness.asem", SOURCE);
    let second = render("freshness.asem", SOURCE);
    assert!(
        module_differences(&second, &first).is_empty(),
        "rendering is a byte-stable function of the source"
    );
}

#[test]
fn a_features_only_form_edit_is_reported_as_a_stale_catalog() {
    let checked_in = render("freshness.asem", SOURCE);
    let edited = render(
        "freshness.asem",
        &SOURCE.replace("features(avx);", "features(avx2);"),
    );

    assert_eq!(
        module_differences(&edited, &checked_in),
        vec![ModuleSection::FormCatalog],
        "a features-only edit moves the catalog and nothing else"
    );
    assert!(
        checked_in.contains("\"avx\", "),
        "the checked-in catalog must carry the pre-edit feature: {checked_in}"
    );
}

#[test]
fn a_modes_only_form_edit_is_reported_as_a_stale_catalog() {
    let checked_in = render("freshness.asem", SOURCE);
    let edited = render(
        "freshness.asem",
        &SOURCE.replace("modes(64);", "modes(32, 64);"),
    );

    assert_eq!(
        module_differences(&edited, &checked_in),
        vec![ModuleSection::FormCatalog]
    );
}

#[test]
fn a_program_edit_is_reported_as_a_stale_body() {
    let checked_in = render("freshness.asem", SOURCE);
    let edited = render(
        "freshness.asem",
        &SOURCE.replace(
            "bits<64>;\n    write operand",
            "bits<32>;\n    write operand",
        ),
    );

    assert_eq!(
        module_differences(&edited, &checked_in),
        vec![ModuleSection::Body],
        "an operand-width edit moves the programs, not the catalog"
    );
}

/// `archsem-gen` and `archsemc` render the same opmask module, and named the
/// source differently until they were unified. Only the banner carries the
/// name, so the divergence is invisible to a body comparison and is precisely
/// what let two tools disagree about one checked-in file.
#[test]
fn a_differently_named_source_is_reported_as_a_stale_header() {
    let by_path = render("semantics/x86/freshness.asem", SOURCE);
    let by_name = render("freshness.asem", SOURCE);

    assert_eq!(
        module_differences(&by_name, &by_path),
        vec![ModuleSection::ProvenanceHeader]
    );
}
