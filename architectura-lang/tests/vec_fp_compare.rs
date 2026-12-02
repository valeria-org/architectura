//! Exact typed Asem surface for the core `VecFpCompare` micro-op.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, FpCmp, SemProgram};
use architectura_lang::ast::{Item, Rvalue, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.vec_fp_compare;

pattern packed_eq {
    let lhs = read operand 0 : bits<64>;
    let rhs = read operand 1 : bits<64>;
    let result = vec_fp_compare eq(lhs, rhs) lanes(32, 2);
    write operand 0 <- result;
    finish fallthrough;
}
"#;

static EXPECTED: SemProgram = SemProgram::new(
    3,
    &[
        ReadOp {
            dst: 0,
            op: 0,
            w: Lit(64),
        },
        ReadOp {
            dst: 1,
            op: 1,
            w: Lit(64),
        },
        VecFpCompare {
            dst: 2,
            status: None,
            pred: FpCmp::Oeq,
            a: 0,
            b: 1,
            elem_bits: Lit(32),
            lanes: Lit(2),
        },
        WriteOp { op: 0, src: 2 },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn parser_builds_typed_vec_fp_compare_rvalue() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };

    assert!(matches!(
        &pattern.body[2],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::VecFpCompare { pred, lhs, rhs, .. }
                if pred.node == "eq" && lhs.node == "lhs" && rhs.node == "rhs")
    ));
}

#[test]
fn lowering_and_canonical_display_are_exact() {
    let unit = architectura_lang::compile("vec-fp-compare.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let got = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    let expected = format!("{}", display_sem_program(&EXPECTED));
    assert_eq!(got, expected);
}

#[test]
fn rust_emission_names_the_exact_core_micro_op() {
    let rust = architectura_lang::compile_to_rust("vec-fp-compare.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    assert!(
        emitted::contains(&rust, "VecFpCompare { dst: 2, status: None, pred: architectura_core::FpCmp::Oeq, a: 0, b: 1, elem_bits: Lit(32), lanes: Lit(2) }"),
        "{rust}"
    );
}

#[test]
fn verifier_accepts_matching_vector_shape() {
    architectura_lang::compile("valid-shape.asem", SOURCE)
        .unwrap_or_else(|d| panic!("matching vector shape must verify:\n{}", d.render()));
}

#[test]
fn every_current_fp_comparison_predicate_is_supported() {
    for pred in [
        "eq", "ne", "lt", "le", "gt", "ge", "ord", "uno", "ueq", "une",
    ] {
        let source = SOURCE.replace("vec_fp_compare eq", &format!("vec_fp_compare {pred}"));
        architectura_lang::compile("fp-predicate.asem", &source)
            .unwrap_or_else(|d| panic!("{pred} must compile and verify:\n{}", d.render()));
    }
}

#[test]
fn invalid_predicate_is_rejected() {
    let bad = SOURCE.replace("vec_fp_compare eq", "vec_fp_compare xor");
    let error = architectura_lang::compile("bad-predicate.asem", &bad)
        .expect_err("integer comparison must not resolve as FpCmp");
    assert!(
        error
            .render()
            .contains("unknown floating-point comparison predicate `xor`"),
        "{}",
        error.render()
    );
}

#[test]
fn verifier_rejects_mismatched_vector_shape() {
    let bad = SOURCE.replace("lanes(32, 2)", "lanes(64, 2)");
    let error = architectura_lang::compile("bad-shape.asem", &bad)
        .expect_err("128-bit shape must not accept 64-bit sources");
    assert!(error.render().contains("vector lhs"), "{}", error.render());
}
