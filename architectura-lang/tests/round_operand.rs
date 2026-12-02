//! Exact Asem surface for immediate-controlled round-to-integral operations.

use architectura_core::vm::MicroOpRef::*;
use architectura_core::{FpUnOp, RoundMode, RoundSrc};
use architectura_lang::ast::{Item, RoundSource, Rvalue, Stmt};

const SOURCE: &str = r#"
language asem 1.0;
module test.round_operand;

pattern immediate_round {
    let source = read operand 0 : bits<32>;
    let result = fp_unop_ex round(source) : bits<32> round(operand 1);
    write operand 0 <- result;
    finish fallthrough;
}
"#;

#[test]
fn parser_preserves_rounding_operand_index() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };
    assert!(matches!(
        &pattern.body[1],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::FpUnOpEx {
                op,
                round: RoundSource::Operand { operand, .. },
                ..
            } if op.node == "round" && operand.node == 1)
    ));
}

#[test]
fn lowering_preserves_immediate_control_without_approximation() {
    let unit = architectura_lang::compile("round-operand.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    assert!(matches!(
        unit.programs[0].program.ops()[1],
        FpUnaryEx {
            op: FpUnOp::Round(RoundMode::Dynamic),
            round: RoundSrc::Operand(1),
            ..
        }
    ));
}

#[test]
fn rust_emission_names_the_exact_operand_rounding_source() {
    let rust = architectura_lang::compile_to_rust("round-operand.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    for expected in [
        "op: architectura_core::FpUnOp::Round(architectura_core::RoundMode::Dynamic)",
        "round: architectura_core::RoundSrc::Operand(1)",
    ] {
        assert!(rust.contains(expected), "missing `{expected}` in:\n{rust}");
    }
}

#[test]
fn invalid_rounding_operand_syntax_and_range_are_diagnosed() {
    let missing = SOURCE.replace("round(operand 1)", "round(operand)");
    let tokens = architectura_lang::lexer::lex(&missing).expect("source must lex");
    let error = architectura_lang::parser::parse(&tokens).expect_err("missing index must fail");
    assert!(
        error
            .message
            .contains("an instruction operand index after `operand`"),
        "{}",
        error.message
    );

    let out_of_range = SOURCE.replace("round(operand 1)", "round(operand 256)");
    let error = architectura_lang::compile("round-operand-range.asem", &out_of_range)
        .expect_err("out-of-range index must fail during lowering");
    assert!(
        error
            .render()
            .contains("operand index 256 is out of range (expected 0..=255)"),
        "{}",
        error.render()
    );
}

#[test]
fn existing_rounding_sources_remain_accepted() {
    for source in [
        SOURCE.replace("round(operand 1)", "round(static nearest)"),
        SOURCE.replace("round(operand 1)", "round(embedded)"),
    ] {
        architectura_lang::compile("existing-round-source.asem", &source)
            .unwrap_or_else(|d| panic!("existing source must remain valid:\n{}", d.render()));
    }
}
