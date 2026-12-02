//! Exact typed Asem surfaces for scalar and packed fused multiply-add micro-ops.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, RoundMode, RoundSrc, SemProgram};
use architectura_lang::ast::{Item, RoundMode as AstRoundMode, RoundSource, Rvalue, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.fp_fma;

pattern scalar {
    let a = read operand 0 : bits<32>;
    let b = read operand 1 : bits<32>;
    let c = read operand 2 : bits<32>;
    let result = fp_fma(a, b, c) : bits<32>;
    write operand 0 <- result;
    finish fallthrough;
}

pattern scalar_static {
    let a = read operand 0 : bits<64>;
    let b = read operand 1 : bits<64>;
    let c = read operand 2 : bits<64>;
    let result = fp_fma_ex(a, b, c) : bits<64> round(static zero);
    write operand 0 <- result;
    finish fallthrough;
}

pattern scalar_embedded {
    let a = read operand 0 : bits<32>;
    let b = read operand 1 : bits<32>;
    let c = read operand 2 : bits<32>;
    let result = fp_fma_ex(a, b, c) : bits<32> round(embedded);
    write operand 0 <- result;
    finish fallthrough;
}

pattern packed {
    let a = read operand 0 : bits<128>;
    let b = read operand 1 : bits<128>;
    let c = read operand 2 : bits<128>;
    let result = vec_fp_fma(a, b, c) lanes(32, 4);
    write operand 0 <- result;
    finish fallthrough;
}
"#;

const fn reads(width: i64) -> [architectura_core::MicroOp; 3] {
    [
        ReadOp {
            dst: 0,
            op: 0,
            w: Lit(width),
        },
        ReadOp {
            dst: 1,
            op: 1,
            w: Lit(width),
        },
        ReadOp {
            dst: 2,
            op: 2,
            w: Lit(width),
        },
    ]
}

static READS_32: [architectura_core::MicroOp; 3] = reads(32);
static READS_64: [architectura_core::MicroOp; 3] = reads(64);
static READS_128: [architectura_core::MicroOp; 3] = reads(128);

static SCALAR_OPS: &[architectura_core::MicroOp] = &[
    READS_32[0],
    READS_32[1],
    READS_32[2],
    FpFma {
        dst: 3,
        a: 0,
        b: 1,
        c: 2,
        w: Lit(32),
    },
    WriteOp { op: 0, src: 3 },
    Return(EffectSpec::FallThrough),
];

static STATIC_OPS: &[architectura_core::MicroOp] = &[
    READS_64[0],
    READS_64[1],
    READS_64[2],
    FpFmaEx {
        dst: 3,
        status: None,
        a: 0,
        b: 1,
        c: 2,
        w: Lit(64),
        round: RoundSrc::Static(RoundMode::Zero),
    },
    WriteOp { op: 0, src: 3 },
    Return(EffectSpec::FallThrough),
];

static EMBEDDED_OPS: &[architectura_core::MicroOp] = &[
    READS_32[0],
    READS_32[1],
    READS_32[2],
    FpFmaEx {
        dst: 3,
        status: None,
        a: 0,
        b: 1,
        c: 2,
        w: Lit(32),
        round: RoundSrc::Embedded,
    },
    WriteOp { op: 0, src: 3 },
    Return(EffectSpec::FallThrough),
];

static PACKED_OPS: &[architectura_core::MicroOp] = &[
    READS_128[0],
    READS_128[1],
    READS_128[2],
    VecFpFma {
        dst: 3,
        a: 0,
        b: 1,
        c: 2,
        elem_bits: Lit(32),
        lanes: Lit(4),
    },
    WriteOp { op: 0, src: 3 },
    Return(EffectSpec::FallThrough),
];

static EXPECTED: &[SemProgram] = &[
    SemProgram::new(4, SCALAR_OPS),
    SemProgram::new(4, STATIC_OPS),
    SemProgram::new(4, EMBEDDED_OPS),
    SemProgram::new(4, PACKED_OPS),
];

#[test]
fn parser_preserves_typed_fma_and_round_sources() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");

    let values: Vec<&Rvalue> = file
        .items
        .iter()
        .map(|item| {
            let Item::Pattern(pattern) = item else {
                panic!("expected only patterns")
            };
            let Stmt::Let(binding) = &pattern.body[3] else {
                panic!("expected FMA binding")
            };
            &binding.value
        })
        .collect();

    assert!(matches!(values[0], Rvalue::FpFma { a, b, c, .. }
        if a.node == "a" && b.node == "b" && c.node == "c"));
    assert!(matches!(values[1], Rvalue::FpFmaEx {
        round: RoundSource::Static { mode, .. }, ..
    } if mode.node == AstRoundMode::Zero));
    assert!(matches!(
        values[2],
        Rvalue::FpFmaEx {
            round: RoundSource::Embedded { .. },
            ..
        }
    ));
    assert!(matches!(values[3], Rvalue::VecFpFma { a, b, c, .. }
        if a.node == "a" && b.node == "b" && c.node == "c"));
}

#[test]
fn lowering_and_canonical_display_use_exact_fma_variants() {
    let unit = architectura_lang::compile("fp-fma.asem", SOURCE)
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
fn rust_emission_uses_exact_fma_and_round_variants() {
    let rust = architectura_lang::compile_to_rust("fp-fma.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    for expected in [
        "FpFma { dst: 3, a: 0, b: 1, c: 2, w: Lit(32) }",
        "FpFmaEx { dst: 3, status: None, a: 0, b: 1, c: 2, w: Lit(64), round: architectura_core::RoundSrc::Static(architectura_core::RoundMode::Zero) }",
        "FpFmaEx { dst: 3, status: None, a: 0, b: 1, c: 2, w: Lit(32), round: architectura_core::RoundSrc::Embedded }",
        "VecFpFma { dst: 3, a: 0, b: 1, c: 2, elem_bits: Lit(32), lanes: Lit(4) }",
    ] {
        assert!(emitted::contains(&rust, expected), "missing `{expected}` in:\n{rust}");
    }
}

#[test]
fn verifier_checks_scalar_widths_and_packed_shapes() {
    let scalar_bad = SOURCE.replacen(
        "let c = read operand 2 : bits<32>;",
        "let c = read operand 2 : bits<64>;",
        1,
    );
    let error = architectura_lang::compile("bad-fma-width.asem", &scalar_bad)
        .expect_err("scalar operand width mismatch must fail");
    assert!(
        error.render().contains("FpFma operand"),
        "{}",
        error.render()
    );

    let packed_bad = SOURCE.replace(
        "vec_fp_fma(a, b, c) lanes(32, 4)",
        "vec_fp_fma(a, b, c) lanes(64, 4)",
    );
    let error = architectura_lang::compile("bad-fma-shape.asem", &packed_bad)
        .expect_err("packed operand shape mismatch must fail");
    assert!(
        error.render().contains("VecFpFma operand"),
        "{}",
        error.render()
    );
}

#[test]
fn invalid_fma_and_rounding_syntax_is_rejected() {
    for invalid in [
        SOURCE.replace("fp_fma(a, b, c)", "fp_fma(a, b)"),
        SOURCE.replace("round(static zero)", "round(static)"),
        SOURCE.replace("round(static zero)", "round(control_reg)"),
        SOURCE.replace("round(embedded)", "round(embedded zero)"),
    ] {
        let tokens = architectura_lang::lexer::lex(&invalid).expect("source must lex");
        architectura_lang::parser::parse(&tokens).expect_err("invalid FMA syntax must fail");
    }
}
