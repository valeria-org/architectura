//! Route-kind grammar and compiler behavior.
//!
//! Existing `route "MNEMONIC"` declarations remain ordinary. The explicit
//! `atomic route "MNEMONIC"` spelling selects a separate dispatch namespace,
//! so both declarations may intentionally share one mnemonic.

use architectura_lang::ast::{Item, RouteKind};

const SOURCE: &str = r#"
language asem 1.0;
module x86.route_kinds;

template finish_only() {
    finish fallthrough;
}

program ORDINARY route "SAME" = finish_only();
program ATOMIC @slots(1) atomic route "SAME" = finish_only();
"#;

#[test]
fn parser_defaults_legacy_routes_and_accepts_atomic_route_spelling() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("lexes");
    let file = architectura_lang::parser::parse(&tokens).expect("parses");
    let programs: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Program(program) => Some(program),
            _ => None,
        })
        .collect();

    assert_eq!(programs.len(), 2);
    assert_eq!(programs[0].route.node, "SAME");
    assert_eq!(programs[0].route_kind, RouteKind::Ordinary);
    assert_eq!(programs[1].route.node, "SAME");
    assert_eq!(programs[1].route_kind, RouteKind::Atomic);
}

#[test]
fn compiler_and_emitter_keep_same_mnemonic_routes_separate() {
    let unit = architectura_lang::compile("route_kinds.asem", SOURCE).expect("compiles");
    assert_eq!(unit.programs[0].route_kind, RouteKind::Ordinary);
    assert_eq!(unit.programs[1].route_kind, RouteKind::Atomic);

    let rust = architectura_lang::compile_to_rust("route_kinds.asem", SOURCE).expect("emits");
    assert!(rust.contains("pub fn program_for(mnemonic: &str)"));
    assert!(rust.contains("pub fn atomic_program_for(mnemonic: &str)"));
    assert!(rust.contains("\"SAME\" => Some(&ORDINARY)"));
    assert!(rust.contains("\"SAME\" => Some(&ATOMIC)"));
}

#[test]
fn package_round_trip_carries_route_kind() {
    let unit = architectura_lang::compile("route_kinds.asem", SOURCE).expect("compiles");
    let package = architectura_lang::package::build_package(&unit);
    assert_eq!(package.programs[0].route_kind, RouteKind::Ordinary);
    assert_eq!(package.programs[1].route_kind, RouteKind::Atomic);

    let text = architectura_lang::package::encode(&package);
    let decoded = architectura_lang::package::decode(&text).expect("decodes");
    assert_eq!(decoded.programs[0].route_kind, RouteKind::Ordinary);
    assert_eq!(decoded.programs[1].route_kind, RouteKind::Atomic);
}

#[test]
fn package_without_route_kind_remains_an_ordinary_route() {
    let unit = architectura_lang::compile("route_kinds.asem", SOURCE).expect("compiles");
    let mut value = serde_json::to_value(architectura_lang::package::build_package(&unit))
        .expect("package serializes");
    value["programs"][0]
        .as_object_mut()
        .expect("program object")
        .remove("route_kind");

    let decoded = architectura_lang::package::decode(&value.to_string()).expect("legacy package");
    assert_eq!(decoded.programs[0].route_kind, RouteKind::Ordinary);
}
