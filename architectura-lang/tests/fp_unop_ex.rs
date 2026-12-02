//! Exact Asem surface for `FpUnaryEx` with an explicit rounding source.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, FpUnOp, RoundMode, RoundSrc, SemProgram};
use architectura_lang::ast::{Item, RoundMode as AstRoundMode, RoundSource, Rvalue, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = include_str!("fixtures/fp_unop_ex_embedded.asem");

static EXPECTED: SemProgram = SemProgram::new(
    2,
    &[
        ReadOp {
            dst: 0,
            op: 0,
            w: Lit(64),
        },
        FpUnaryEx {
            dst: 1,
            status: None,
            op: FpUnOp::Sqrt,
            a: 0,
            w: Lit(64),
            round: RoundSrc::Embedded,
        },
        WriteOp { op: 0, src: 1 },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn parser_preserves_unary_operator_and_round_source() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };
    assert!(matches!(
        &pattern.body[1],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::FpUnOpEx {
                op, arg, round: RoundSource::Embedded { .. }, ..
            } if op.node == "sqrt" && arg.node == "source")
    ));

    let static_source = SOURCE.replace("round(embedded)", "round(static down)");
    let tokens = architectura_lang::lexer::lex(&static_source).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };
    assert!(matches!(
        &pattern.body[1],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::FpUnOpEx {
                round: RoundSource::Static { mode, .. }, ..
            } if mode.node == AstRoundMode::Down)
    ));
}

#[test]
fn lowering_preserves_fp_unary_ex_and_embedded_rounding() {
    let unit = architectura_lang::compile("fp-unop-ex.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    assert_eq!(
        display_sem_program(&unit.programs[0].program.as_program()).to_string(),
        display_sem_program(&EXPECTED).to_string()
    );

    let static_source = SOURCE.replace("round(embedded)", "round(static down)");
    let unit = architectura_lang::compile("fp-unop-ex-static.asem", &static_source)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    assert!(matches!(
        unit.programs[0].program.ops()[1],
        FpUnaryEx {
            round: RoundSrc::Static(RoundMode::Down),
            ..
        }
    ));
}

#[test]
fn rust_emission_names_the_exact_core_micro_op() {
    let rust = architectura_lang::compile_to_rust("fp-unop-ex.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    assert!(emitted::contains(&rust,
        "FpUnaryEx { dst: 1, status: None, op: architectura_core::FpUnOp::Sqrt, a: 0, w: Lit(64), round: architectura_core::RoundSrc::Embedded }"
    ), "unexpected Rust emission:\n{rust}");
}

#[test]
fn explicit_fp_unary_requires_a_valid_round_source() {
    for bad in [
        SOURCE.replace(" round(embedded)", ""),
        SOURCE.replace("round(embedded)", "round(control_reg)"),
    ] {
        let tokens = architectura_lang::lexer::lex(&bad).expect("source must lex");
        architectura_lang::parser::parse(&tokens)
            .expect_err("missing or unsupported round source must fail");
    }
}

#[test]
fn verifier_rejects_fp_unary_ex_width_mismatch() {
    let bad = SOURCE.replace(
        "fp_unop_ex sqrt(source) : bits<64>",
        "fp_unop_ex sqrt(source) : bits<32>",
    );
    let error = architectura_lang::compile("bad-fp-unop-ex.asem", &bad)
        .expect_err("FpUnaryEx must preserve its source width");
    assert!(error.render().contains("FpUnaryEx"), "{}", error.render());
}
