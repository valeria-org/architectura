//! Exact typed Asem surface for the core scalar `FpCompare` micro-op.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, FpCmp, SemProgram};
use architectura_lang::ast::{Item, Rvalue, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.fp_compare;

pattern scalar_oeq {
    let lhs = read operand 0 : bits<32>;
    let rhs = read operand 1 : bits<32>;
    let result = fp_compare oeq(lhs, rhs) : bits<32>;
    finish fallthrough;
}
"#;

static EXPECTED: SemProgram = SemProgram::new(
    3,
    &[
        ReadOp {
            dst: 0,
            op: 0,
            w: Lit(32),
        },
        ReadOp {
            dst: 1,
            op: 1,
            w: Lit(32),
        },
        FpCompare {
            dst: 2,
            status: None,
            pred: FpCmp::Oeq,
            a: 0,
            b: 1,
            w: Lit(32),
        },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn parser_builds_typed_scalar_fp_compare_rvalue() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };

    assert!(matches!(
        &pattern.body[2],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::FpCompare { pred, lhs, rhs, .. }
                if pred.node == "oeq" && lhs.node == "lhs" && rhs.node == "rhs")
    ));
}

#[test]
fn lowering_is_byte_faithful_to_the_handwritten_micro_op() {
    let unit = architectura_lang::compile("fp-compare.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let got = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    let expected = format!("{}", display_sem_program(&EXPECTED));
    assert_eq!(got, expected);
}

#[test]
fn rust_emission_names_the_exact_core_micro_op_and_width() {
    let rust = architectura_lang::compile_to_rust("fp-compare.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    assert!(
        emitted::contains(&rust,
            "FpCompare { dst: 2, status: None, pred: architectura_core::FpCmp::Oeq, a: 0, b: 1, w: Lit(32) }"
        ),
        "{rust}"
    );
}

#[test]
fn every_core_fp_comparison_predicate_is_supported() {
    for pred in [
        "oeq", "one", "olt", "ole", "ogt", "oge", "ord", "uno", "ueq", "une",
    ] {
        let source = SOURCE.replace("fp_compare oeq", &format!("fp_compare {pred}"));
        architectura_lang::compile("fp-predicate.asem", &source)
            .unwrap_or_else(|d| panic!("{pred} must compile and verify:\n{}", d.render()));
    }
}

#[test]
fn invalid_predicate_and_mismatched_width_keep_source_diagnostics() {
    let bad_predicate = SOURCE.replace("fp_compare oeq", "fp_compare xor");
    let error = architectura_lang::compile("bad-predicate.asem", &bad_predicate)
        .expect_err("unknown FpCmp predicate must fail");
    assert!(
        error
            .render()
            .contains("unknown floating-point comparison predicate `xor`"),
        "{}",
        error.render()
    );

    let bad_width = SOURCE.replace(
        "fp_compare oeq(lhs, rhs) : bits<32>",
        "fp_compare oeq(lhs, rhs) : bits<64>",
    );
    let error = architectura_lang::compile("bad-width.asem", &bad_width)
        .expect_err("operand width mismatch must fail verification");
    assert!(
        error.render().contains("FpCompare lhs"),
        "{}",
        error.render()
    );
}
