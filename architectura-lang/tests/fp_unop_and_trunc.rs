//! Typed Asem spellings for the core `FpUnary` and `Trunc` micro-ops.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, FpUnOp, SemProgram};
use architectura_lang::ast::{Item, Rvalue, Stmt};

const SOURCE: &str = r#"
language asem 1.0;
module test.fp_unop_and_trunc;

pattern sqrt_mask {
    let source = read operand 0 : bits<64>;
    let root = fp_unop sqrt(source) : bits<64>;
    let mask = trunc(root) : bits<16>;
    write operand 1 <- mask;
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
        FpUnary {
            dst: 1,
            op: FpUnOp::Sqrt,
            a: 0,
            w: Lit(64),
        },
        Trunc {
            dst: 2,
            a: 1,
            w: Lit(16),
        },
        WriteOp { op: 1, src: 2 },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn parser_builds_typed_fp_unop_and_trunc_rvalues() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };

    assert!(matches!(
        &pattern.body[1],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::FpUnOp { op, arg, .. }
                if op.node == "sqrt" && arg.node == "source")
    ));
    assert!(matches!(
        &pattern.body[2],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::Trunc { arg, .. }
                if arg.node == "root")
    ));
}

#[test]
fn lowering_is_byte_faithful_to_fp_unary_and_trunc() {
    let unit = architectura_lang::compile("ops.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let got = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    let expected = format!("{}", display_sem_program(&EXPECTED));
    assert_eq!(got, expected);
}

#[test]
fn rust_emission_names_the_exact_core_micro_ops() {
    let rust = architectura_lang::compile_to_rust("ops.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    assert!(rust.contains("FpUnary {"), "{rust}");
    assert!(rust.contains("architectura_core::FpUnOp::Sqrt"), "{rust}");
    assert!(
        rust.contains("Trunc { dst: 2, a: 1, w: Lit(16) }"),
        "{rust}"
    );
}

#[test]
fn verifier_rejects_fp_unop_width_mismatch() {
    let bad = SOURCE.replace(
        "fp_unop sqrt(source) : bits<64>",
        "fp_unop sqrt(source) : bits<32>",
    );
    let error = architectura_lang::compile("bad-fp.asem", &bad)
        .expect_err("FpUnary must preserve its source width");
    assert!(error.render().contains("FpUnary"), "{}", error.render());
}

#[test]
fn verifier_rejects_widening_truncation() {
    let bad = SOURCE.replace("trunc(root) : bits<16>", "trunc(root) : bits<128>");
    let error = architectura_lang::compile("bad-trunc.asem", &bad)
        .expect_err("Trunc must not widen its source");
    assert!(error.render().contains("Trunc"), "{}", error.render());
}

#[test]
fn unknown_fp_unary_operator_is_rejected() {
    let bad = SOURCE.replace("fp_unop sqrt(source)", "fp_unop add(source)");
    let error = architectura_lang::compile("bad-op.asem", &bad)
        .expect_err("binary FP operator must not type-check as unary");
    assert!(
        error
            .render()
            .contains("unknown floating-point unary operator `add`"),
        "{}",
        error.render()
    );
}
