//! Exact typed Asem surface for the core `VecFpBinOp` micro-op.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, FpOp, SemProgram};
use architectura_lang::ast::{Item, Rvalue, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.vec_fp_binop;

pattern packed_add {
    let lhs = read operand 0 : bits<128>;
    let rhs = read operand 1 : bits<128>;
    let result = vec_fp_binop add(lhs, rhs) lanes(32, 4);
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
            w: Lit(128),
        },
        ReadOp {
            dst: 1,
            op: 1,
            w: Lit(128),
        },
        VecFpBinOp {
            dst: 2,
            op: FpOp::Add,
            a: 0,
            b: 1,
            elem_bits: Lit(32),
            lanes: Lit(4),
        },
        WriteOp { op: 0, src: 2 },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn parser_builds_typed_vec_fp_binop_rvalue() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };

    assert!(matches!(
        &pattern.body[2],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::VecFpBinOp { op, lhs, rhs, .. }
                if op.node == "add" && lhs.node == "lhs" && rhs.node == "rhs")
    ));
}

#[test]
fn lowering_is_exactly_one_vec_fp_binop() {
    let unit = architectura_lang::compile("vec-fp.asem", SOURCE)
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
    let rust = architectura_lang::compile_to_rust("vec-fp.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    assert!(
        emitted::contains(&rust, "VecFpBinOp { dst: 2, op: architectura_core::FpOp::Add, a: 0, b: 1, elem_bits: Lit(32), lanes: Lit(4) }"),
        "{rust}"
    );
}

#[test]
fn verifier_accepts_matching_vector_shape() {
    architectura_lang::compile("valid-shape.asem", SOURCE)
        .unwrap_or_else(|d| panic!("matching vector shape must verify:\n{}", d.render()));
}

#[test]
fn all_existing_fp_binop_mnemonics_are_supported() {
    for op in ["add", "sub", "mul", "div", "min", "max"] {
        let source = SOURCE.replace("vec_fp_binop add", &format!("vec_fp_binop {op}"));
        architectura_lang::compile("fp-op.asem", &source)
            .unwrap_or_else(|d| panic!("{op} must compile and verify:\n{}", d.render()));
    }
}

#[test]
fn verifier_rejects_mismatched_vector_shape() {
    let bad = SOURCE.replace("lanes(32, 4)", "lanes(64, 4)");
    let error = architectura_lang::compile("bad-shape.asem", &bad)
        .expect_err("256-bit shape must not accept 128-bit sources");
    assert!(error.render().contains("vector lhs"), "{}", error.render());
}

#[test]
fn invalid_operator_and_lane_count_are_rejected() {
    let bad_op = SOURCE.replace("vec_fp_binop add", "vec_fp_binop xor");
    let error = architectura_lang::compile("bad-op.asem", &bad_op)
        .expect_err("integer operator must not resolve as FpOp");
    assert!(
        error
            .render()
            .contains("unknown floating-point operator `xor`"),
        "{}",
        error.render()
    );

    let bad_lanes = SOURCE.replace("lanes(32, 4)", "lanes(32, 0)");
    let error = architectura_lang::compile("bad-lanes.asem", &bad_lanes)
        .expect_err("zero lanes must not verify");
    assert!(
        error.render().contains("InvalidCount"),
        "{}",
        error.render()
    );
}
