//! Exact Asem spellings for signed and unsigned saturating integer binops.

use architectura_core::{BinOp, MicroOp};
use architectura_lang::ast::{Item, Rvalue, Stmt};

const SOURCE: &str = r#"
language asem 1.0;
module test.saturating_binops;

pattern saturating_binops {
    let a = read operand 0 : bits<8>;
    let b = read operand 1 : bits<8>;
    let add_s = binop add_sat_s(a, b) : bits<8>;
    let add_u = binop add_sat_u(a, b) : bits<8>;
    let sub_s = binop sub_sat_s(a, b) : bits<8>;
    let sub_u = binop sub_sat_u(a, b) : bits<8>;
    finish fallthrough;
}
"#;

const EXPECTED_NAMES: [&str; 4] = ["add_sat_s", "add_sat_u", "sub_sat_s", "sub_sat_u"];
const EXPECTED_OPS: [BinOp; 4] = [
    BinOp::AddSatS,
    BinOp::AddSatU,
    BinOp::SubSatS,
    BinOp::SubSatU,
];

#[test]
fn parser_preserves_saturating_operator_names() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern")
    };

    let actual: Vec<&str> = pattern.body[2..6]
        .iter()
        .map(|statement| {
            let Stmt::Let(binding) = statement else {
                panic!("expected a let binding")
            };
            let Rvalue::BinOp { op, .. } = &binding.value else {
                panic!("expected a binop")
            };
            op.node.as_str()
        })
        .collect();

    assert_eq!(actual, EXPECTED_NAMES);
}

#[test]
fn lowering_preserves_exact_core_binop_identity() {
    let unit = architectura_lang::compile("saturating-binops.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let ops = unit.programs[0].program.ops();

    for (operation, expected) in ops[2..6].iter().zip(EXPECTED_OPS) {
        assert!(
            matches!(operation, MicroOp::BinOp { op, .. } if *op == expected),
            "expected {expected:?}, got {operation:?}"
        );
    }
}

#[test]
fn rust_emission_names_exact_saturating_variants() {
    let rust = architectura_lang::compile_to_rust("saturating-binops.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must emit Rust:\n{}", diagnostics.render()));

    for operation in ["AddSatS", "AddSatU", "SubSatS", "SubSatU"] {
        let expected = format!("op: architectura_core::BinOp::{operation}");
        assert!(rust.contains(&expected), "missing `{expected}` in:\n{rust}");
    }
}

#[test]
fn vector_binops_accept_the_same_saturating_names() {
    for (name, expected) in EXPECTED_NAMES.into_iter().zip(EXPECTED_OPS) {
        let source = format!(
            r#"language asem 1.0;
module test.saturating_vector;
pattern packed {{
    let a = read operand 0 : bits<128>;
    let b = read operand 1 : bits<128>;
    let result = vec_binop {name}(a, b) lanes(8, 16);
    finish fallthrough;
}}
"#
        );
        let unit = architectura_lang::compile("saturating-vector.asem", &source)
            .unwrap_or_else(|diagnostics| panic!("{name} must compile:\n{}", diagnostics.render()));
        assert!(
            matches!(unit.programs[0].program.ops()[2], MicroOp::VecBinOp { op, .. } if op == expected),
            "{name} did not lower to {expected:?}"
        );
    }
}
