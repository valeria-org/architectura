//! Explicit value-slot capacity declarations preserve intentionally unused slots.

const SOURCE: &str = r#"
language asem 1.0;
module test.slot_capacity;

template invert(w: width) {
    let src = read operand 0 : bits<w>;
    let result = unop not(src) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

program WIDE @slots(7) route "WIDE" = invert(64);
program INFERRED route "INFERRED" = invert(64);

pattern WIDE_PATTERN @slots(7) {
    let src = read operand 0 : bits<64>;
    let result = unop not(src) : bits<64>;
    write operand 0 <- result;
    finish fallthrough;
}
"#;

#[test]
fn declared_capacity_preserves_unused_slots_without_dummy_ops() {
    let unit = architectura_lang::compile("slots.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let wide = unit
        .programs
        .iter()
        .find(|program| program.route == "WIDE")
        .expect("wide template route");
    let inferred = unit
        .programs
        .iter()
        .find(|program| program.route == "INFERRED")
        .expect("inferred template route");
    let pattern = unit
        .programs
        .iter()
        .find(|program| program.route == "WIDE_PATTERN")
        .expect("wide pattern");

    assert_eq!(wide.program.slot_count(), 7);
    assert_eq!(pattern.program.slot_count(), 7);
    assert_eq!(inferred.program.slot_count(), 2);
    assert_eq!(wide.program.ops().len(), inferred.program.ops().len());
    assert_eq!(
        format!("{:?}", wide.program.ops()),
        format!("{:?}", inferred.program.ops()),
        "capacity must not add or alter micro-ops"
    );
}

#[test]
fn zero_and_too_small_capacities_are_diagnosed_at_the_declaration() {
    let zero = SOURCE.replace("@slots(7) route \"WIDE\"", "@slots(0) route \"WIDE\"");
    let error = architectura_lang::compile("zero.asem", &zero).expect_err("zero must fail");
    let rendered = error.render();
    assert!(
        rendered.contains("slot capacity must be a positive integer"),
        "{rendered}"
    );
    assert!(rendered.contains("program WIDE @slots(0)"), "{rendered}");

    let too_small = SOURCE.replace("@slots(7) route \"WIDE\"", "@slots(1) route \"WIDE\"");
    let error =
        architectura_lang::compile("small.asem", &too_small).expect_err("small capacity must fail");
    let rendered = error.render();
    assert!(
        rendered.contains("declared slot capacity 1 is smaller than the 2 slot(s) referenced"),
        "{rendered}"
    );
    assert!(rendered.contains("program WIDE @slots(1)"), "{rendered}");
}

#[test]
fn malformed_slot_capacity_has_a_parser_diagnostic() {
    let malformed = SOURCE.replace("@slots(7) route \"WIDE\"", "@slots(seven) route \"WIDE\"");
    let error =
        architectura_lang::compile("malformed.asem", &malformed).expect_err("syntax must fail");
    let rendered = error.render();
    assert!(rendered.contains("malformed.asem:"), "{rendered}");
    assert!(rendered.contains("expected slot capacity"), "{rendered}");
    assert!(rendered.contains("@slots(seven)"), "{rendered}");
    assert!(rendered.contains('^'), "{rendered}");
}

#[test]
fn rust_emission_uses_the_declared_capacity() {
    let rust = architectura_lang::compile_to_rust("slots.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must emit:\n{}", diagnostics.render()));
    let wide = rust
        .split("pub static WIDE: SemProgram")
        .nth(1)
        .expect("wide Rust static")
        .split("pub static INFERRED: SemProgram")
        .next()
        .expect("wide Rust body");
    assert!(wide.contains("SemProgram::new(\n    7,\n    &["), "{wide}");
    assert_eq!(wide.matches("ReadOp {").count(), 1, "{wide}");
    assert_eq!(wide.matches("UnOp {").count(), 1, "{wide}");
    assert_eq!(wide.matches("WriteOp {").count(), 1, "{wide}");
    assert_eq!(wide.matches("Return(").count(), 1, "{wide}");
}
