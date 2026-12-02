//! Exact Asem surface for `FpBinOpEx` with an explicit rounding source.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, FpOp, RoundSrc, SemProgram};
use architectura_lang::ast::{Item, RoundSource, Rvalue, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.fp_binop_ex;

pattern embedded_add {
    let lhs = read operand 0 : bits<32>;
    let rhs = read operand 1 : bits<32>;
    let result = fp_binop_ex add(lhs, rhs) : bits<32> round(embedded);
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
            w: Lit(32),
        },
        ReadOp {
            dst: 1,
            op: 1,
            w: Lit(32),
        },
        FpBinOpEx {
            dst: 2,
            status: None,
            op: FpOp::Add,
            a: 0,
            b: 1,
            w: Lit(32),
            round: RoundSrc::Embedded,
        },
        WriteOp { op: 0, src: 2 },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn parser_builds_typed_explicit_fp_binop() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };
    assert!(matches!(
        &pattern.body[2],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::FpBinOpEx {
                op, lhs, rhs, round: RoundSource::Embedded { .. }, ..
            } if op.node == "add" && lhs.node == "lhs" && rhs.node == "rhs")
    ));
}

#[test]
fn lowering_discards_status_and_preserves_embedded_rounding() {
    let unit = architectura_lang::compile("fp-binop-ex.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let got = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    assert_eq!(got, format!("{}", display_sem_program(&EXPECTED)));
}

#[test]
fn rust_emission_names_the_exact_core_micro_op() {
    let rust = architectura_lang::compile_to_rust("fp-binop-ex.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    assert!(emitted::contains(&rust,
        "FpBinOpEx { dst: 2, status: None, op: architectura_core::FpOp::Add, a: 0, b: 1, w: Lit(32), round: architectura_core::RoundSrc::Embedded }"
    ), "unexpected Rust emission:\n{rust}");
}

#[test]
fn explicit_fp_binop_requires_a_valid_round_source() {
    for bad in [
        SOURCE.replace(" round(embedded)", ""),
        SOURCE.replace("round(embedded)", "round(control_reg)"),
    ] {
        let tokens = architectura_lang::lexer::lex(&bad).expect("source must lex");
        architectura_lang::parser::parse(&tokens)
            .expect_err("missing or unsupported round source must fail");
    }
}
