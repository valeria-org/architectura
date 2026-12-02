//! Concrete integer unary operations required by x86 Asem programs.

use architectura_core::vm::MicroOpRef;
use architectura_core::UnOp;

const SOURCE: &str = r#"
language asem 1.0;
module test.integer_unary_ops;

pattern integer_unary_ops {
    let src = read operand 0 : bits<32>;
    let negated = unop neg(src) : bits<32>;
    let swapped = unop bswap(src) : bits<32>;
    let leading = unop clz(src) : bits<32>;
    let trailing = unop ctz(src) : bits<32>;
    let population = unop popcnt(src) : bits<32>;
    finish fallthrough;
}
"#;

#[test]
fn concrete_integer_unary_ops_lower_and_verify() {
    let unit = architectura_lang::compile("integer-unary-ops.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let program = unit.programs[0].program.as_program();

    let expected = [UnOp::Neg, UnOp::Bswap, UnOp::Clz, UnOp::Ctz, UnOp::Popcnt];
    for (operation, expected) in program.ops[1..=5].iter().zip(expected) {
        assert!(
            matches!(operation, MicroOpRef::UnOp { op, .. } if *op == expected),
            "expected {expected:?}, got {operation:?}"
        );
    }
}

#[test]
fn integer_unary_ops_emit_exact_core_variant_names() {
    let rust = architectura_lang::compile_to_rust("integer-unary-ops.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    for variant in ["Neg", "Bswap", "Clz", "Ctz", "Popcnt"] {
        let expected = format!("architectura_core::UnOp::{variant}");
        assert!(rust.contains(&expected), "missing `{expected}` in:\n{rust}");
    }
}

#[test]
fn unary_template_arguments_accept_the_new_operations() {
    let source = r#"
language asem 1.0;
module test.integer_unary_template;

template apply<Op: unop>() {
    let src = read operand 0 : bits<32>;
    let result = unop Op(src) : bits<32>;
    write operand 0 <- result;
    finish fallthrough;
}

program NEG route "NEG" = apply<neg>();
program BSWAP route "BSWAP" = apply<bswap>();
program CLZ route "CLZ" = apply<clz>();
program CTZ route "CTZ" = apply<ctz>();
program POPCNT route "POPCNT" = apply<popcnt>();
"#;
    let unit = architectura_lang::compile("integer-unary-template.asem", source)
        .unwrap_or_else(|d| panic!("all unary template arguments must compile:\n{}", d.render()));
    assert_eq!(unit.programs.len(), 5);
}
