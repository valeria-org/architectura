//! Signed Asem integer literals remain literal through lexing, lowering, and emission.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, SemProgram};
use architectura_lang::lexer::{lex, TokenKind};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = include_str!("fixtures/signed_literals.asem");

static EXPECTED: SemProgram = SemProgram::new(
    4,
    &[
        Const {
            dst: 0,
            val: Lit(-128),
            w: Lit(32),
        },
        Const {
            dst: 1,
            val: Lit(127),
            w: Lit(32),
        },
        Const {
            dst: 2,
            val: Lit(-32768),
            w: Lit(32),
        },
        Const {
            dst: 3,
            val: Lit(32767),
            w: Lit(32),
        },
        WriteOp { op: 0, src: 2 },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn lexer_produces_signed_integer_tokens_with_full_spans() {
    let tokens = lex("-128 -32768 127").expect("signed literals lex");
    assert_eq!(tokens[0].kind, TokenKind::Int(-128));
    assert_eq!(tokens[0].span.start, 0);
    assert_eq!(tokens[0].span.end, 4);
    assert_eq!(tokens[1].kind, TokenKind::Int(-32768));
    assert_eq!(tokens[1].span.start, 5);
    assert_eq!(tokens[1].span.end, 11);
    assert_eq!(tokens[2].kind, TokenKind::Int(127));
}

#[test]
fn negative_constants_lower_to_exact_literal_micro_ops() {
    let unit = architectura_lang::compile("signed_literals.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let got = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    let want = format!("{}", display_sem_program(&EXPECTED));
    assert_eq!(got, want, "signed literal structure diverges");
}

#[test]
fn rust_emission_preserves_negative_lit_syntax() {
    let rust = architectura_lang::compile_to_rust("signed_literals.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must emit:\n{}", diagnostics.render()));
    assert!(
        emitted::contains(&rust, "val: Lit(-128), w: Lit(32)"),
        "{rust}"
    );
    assert!(
        emitted::contains(&rust, "val: Lit(-32768), w: Lit(32)"),
        "{rust}"
    );
    assert!(!emitted::contains(&rust, "Sub(&Lit(0)"), "{rust}");
}

#[test]
fn negative_literal_overflow_has_the_existing_integer_diagnostic() {
    let error = lex("-9223372036854775809").expect_err("value is below i64::MIN");
    assert!(
        error.message.contains("does not fit in i64"),
        "{}",
        error.message
    );
}
