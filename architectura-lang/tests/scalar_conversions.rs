//! Exact typed Asem surfaces for scalar FP/integer conversion micro-ops.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, RoundMode, RoundSrc, SemProgram};
use architectura_lang::ast::{
    Item, RoundMode as AstRoundMode, RoundSource, Rvalue, Signedness, Stmt,
};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.scalar_conversions;

pattern fp_to_signed {
    let a = read operand 1 : bits<32>;
    let result = fp_to_int signed(a) : bits<32>;
    write operand 0 <- result;
    finish fallthrough;
}

pattern fp_to_unsigned {
    let a = read operand 1 : bits<64>;
    let result = fp_to_int unsigned(a) : bits<64>;
    write operand 0 <- result;
    finish fallthrough;
}

pattern fp_to_signed_zero {
    let a = read operand 1 : bits<32>;
    let result = fp_to_int_ex signed(a) : bits<16> round(static zero);
    write operand 0 <- result;
    finish fallthrough;
}

pattern signed_to_fp {
    let a = read operand 1 : bits<32>;
    let result = int_to_fp signed(a) : bits<64>;
    write operand 0 <- result;
    finish fallthrough;
}

pattern unsigned_to_fp {
    let a = read operand 1 : bits<64>;
    let result = int_to_fp unsigned(a) : bits<32>;
    write operand 0 <- result;
    finish fallthrough;
}
"#;

static EXPECTED: &[SemProgram] = &[
    SemProgram::new(
        2,
        &[
            ReadOp {
                dst: 0,
                op: 1,
                w: Lit(32),
            },
            FpToInt {
                dst: 1,
                a: 0,
                to: Lit(32),
                signed: true,
            },
            WriteOp { op: 0, src: 1 },
            Return(EffectSpec::FallThrough),
        ],
    ),
    SemProgram::new(
        2,
        &[
            ReadOp {
                dst: 0,
                op: 1,
                w: Lit(64),
            },
            FpToInt {
                dst: 1,
                a: 0,
                to: Lit(64),
                signed: false,
            },
            WriteOp { op: 0, src: 1 },
            Return(EffectSpec::FallThrough),
        ],
    ),
    SemProgram::new(
        2,
        &[
            ReadOp {
                dst: 0,
                op: 1,
                w: Lit(32),
            },
            FpToIntEx {
                dst: 1,
                status: None,
                a: 0,
                to: Lit(16),
                signed: true,
                round: RoundSrc::Static(RoundMode::Zero),
            },
            WriteOp { op: 0, src: 1 },
            Return(EffectSpec::FallThrough),
        ],
    ),
    SemProgram::new(
        2,
        &[
            ReadOp {
                dst: 0,
                op: 1,
                w: Lit(32),
            },
            IntToFp {
                dst: 1,
                a: 0,
                to: Lit(64),
                signed: true,
            },
            WriteOp { op: 0, src: 1 },
            Return(EffectSpec::FallThrough),
        ],
    ),
    SemProgram::new(
        2,
        &[
            ReadOp {
                dst: 0,
                op: 1,
                w: Lit(64),
            },
            IntToFp {
                dst: 1,
                a: 0,
                to: Lit(32),
                signed: false,
            },
            WriteOp { op: 0, src: 1 },
            Return(EffectSpec::FallThrough),
        ],
    ),
];

#[test]
fn parser_retains_signedness_width_and_static_zero_rounding() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[2] else {
        panic!("expected pattern")
    };
    let Stmt::Let(binding) = &pattern.body[1] else {
        panic!("expected conversion")
    };
    let Rvalue::FpToIntEx { signed, round, .. } = &binding.value else {
        panic!("expected fp_to_int_ex, got {:?}", binding.value)
    };
    assert!(matches!(signed, Signedness::Signed));
    assert!(matches!(
        round,
        RoundSource::Static { mode, .. } if mode.node == AstRoundMode::Zero
    ));
}

#[test]
fn lowering_and_canonical_display_are_exact() {
    let unit = architectura_lang::compile("scalar-conversions.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    assert_eq!(unit.programs.len(), EXPECTED.len());
    for (actual, expected) in unit.programs.iter().zip(EXPECTED) {
        assert_eq!(
            display_sem_program(&actual.program.as_program()).to_string(),
            display_sem_program(expected).to_string(),
            "{}",
            actual.symbol
        );
    }
}

#[test]
fn rust_emission_uses_exact_variants_and_round_source() {
    let rust = architectura_lang::compile_to_rust("scalar-conversions.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    for expected in [
        "FpToInt { dst: 1, a: 0, to: Lit(32), signed: true }",
        "FpToInt { dst: 1, a: 0, to: Lit(64), signed: false }",
        "FpToIntEx { dst: 1, status: None, a: 0, to: Lit(16), signed: true, round: architectura_core::RoundSrc::Static(architectura_core::RoundMode::Zero) }",
        "IntToFp { dst: 1, a: 0, to: Lit(64), signed: true }",
        "IntToFp { dst: 1, a: 0, to: Lit(32), signed: false }",
    ] {
        assert!(emitted::contains(&rust, expected), "missing `{expected}` in:\n{rust}");
    }
}

#[test]
fn core_verifier_rejects_invalid_conversion_width() {
    let invalid = SOURCE.replace(
        "fp_to_int signed(a) : bits<32>",
        "fp_to_int signed(a) : bits<0>",
    );
    let error = architectura_lang::compile("bad-width.asem", &invalid)
        .expect_err("zero conversion width must fail canonical verification");
    assert!(
        error.render().contains("failed canonical verification"),
        "{}",
        error.render()
    );
}

#[test]
fn invalid_rounding_syntax_is_rejected() {
    // The parser accepts any name (it may be a `round` parameter); lowering
    // rejects one that names neither a rounding source/mode nor a parameter.
    for (invalid, message, token) in [
        (
            SOURCE.replace("round(static zero)", "round(zero)"),
            "unknown rounding source `zero`",
            "round(zero)",
        ),
        (
            SOURCE.replace("round(static zero)", "round(static sideways)"),
            "unknown static rounding mode `sideways`",
            "sideways",
        ),
    ] {
        let error = architectura_lang::compile("bad-rounding.asem", &invalid)
            .expect_err("invalid rounding must fail");
        let rendered = error.render();
        assert!(rendered.contains(message), "{rendered}");
        assert!(
            rendered.contains(token),
            "the diagnostic points at the source: {rendered}"
        );
    }
}
