//! Exact Asem surfaces for explicit-round integer/FP and FP-width conversions.

use architectura_core::vm::{EffectSpec, ImmExprRef::Lit, MicroOpRef::*};
use architectura_core::{display_sem_program, RegisterId, RoundSrc, SemProgram};
use architectura_lang::ast::{Item, RoundSource, Rvalue, Signedness, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const MXCSR: RegisterId = RegisterId::system(512, 0);

const SOURCE: &str = r#"
language asem 1.0;
module test.explicit_fp_conversions;

register MXCSR = system 512;

pattern signed_int_to_double_mxcsr {
    let a = read operand 1 : bits<32>;
    let result = int_to_fp_ex signed(a) : bits<64> round(control_reg MXCSR);
    write operand 0 <- result;
    finish fallthrough;
}

pattern single_to_double {
    let a = read operand 1 : bits<32>;
    let result = fp_convert(a) from bits<32> to bits<64>;
    write operand 0 <- result;
    finish fallthrough;
}

pattern double_to_single_mxcsr {
    let a = read operand 1 : bits<64>;
    let result = fp_convert_ex(a) from bits<64> to bits<32> round(control_reg MXCSR);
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
            IntToFpEx {
                dst: 1,
                status: None,
                a: 0,
                to: Lit(64),
                signed: true,
                round: RoundSrc::ControlReg(MXCSR),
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
            FpConvert {
                status: None,
                dst: 1,
                a: 0,
                from: Lit(32),
                to: Lit(64),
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
            FpConvertEx {
                dst: 1,
                status: None,
                a: 0,
                from: Lit(64),
                to: Lit(32),
                round: RoundSrc::ControlReg(MXCSR),
            },
            WriteOp { op: 0, src: 1 },
            Return(EffectSpec::FallThrough),
        ],
    ),
];

#[test]
fn parser_preserves_conversion_shapes_and_control_registers() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");

    let Item::Pattern(int_to_fp) = &file.items[1] else {
        panic!("expected int-to-fp pattern")
    };
    assert!(matches!(
        &int_to_fp.body[1],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::IntToFpEx {
                signed: Signedness::Signed,
                round: RoundSource::ControlReg { register, .. },
                ..
            } if register.node == "MXCSR")
    ));

    let Item::Pattern(fp_convert) = &file.items[2] else {
        panic!("expected fp-convert pattern")
    };
    assert!(matches!(
        &fp_convert.body[1],
        Stmt::Let(binding) if matches!(&binding.value, Rvalue::FpConvert { .. })
    ));

    let Item::Pattern(fp_convert_ex) = &file.items[3] else {
        panic!("expected explicit fp-convert pattern")
    };
    assert!(matches!(
        &fp_convert_ex.body[1],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::FpConvertEx {
                round: RoundSource::ControlReg { register, .. },
                ..
            } if register.node == "MXCSR")
    ));
}

#[test]
fn lowering_preserves_exact_core_variants_and_round_sources() {
    let unit = architectura_lang::compile("explicit-fp-conversions.asem", SOURCE)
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
fn rust_emission_names_exact_variants_widths_and_control_register() {
    let rust = architectura_lang::compile_to_rust("explicit-fp-conversions.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    for expected in [
        "IntToFpEx { dst: 1, status: None, a: 0, to: Lit(64), signed: true, round: architectura_core::RoundSrc::ControlReg(architectura_core::RegisterId { cid: 512, arch: 0, offset: 0, role: architectura_core::RegisterRole::System }) }",
        "FpConvert { dst: 1, status: None, a: 0, from: Lit(32), to: Lit(64) }",
        "FpConvertEx { dst: 1, status: None, a: 0, from: Lit(64), to: Lit(32), round: architectura_core::RoundSrc::ControlReg(architectura_core::RegisterId { cid: 512, arch: 0, offset: 0, role: architectura_core::RegisterRole::System }) }",
    ] {
        assert!(emitted::contains(&rust, expected), "missing `{expected}` in:\n{rust}");
    }
}

#[test]
fn control_rounding_is_never_accepted_without_a_real_register() {
    let undeclared = SOURCE.replace("round(control_reg MXCSR)", "round(control_reg MISSING)");
    let error = architectura_lang::compile("missing-control-register.asem", &undeclared)
        .expect_err("an unresolved control register must fail lowering");
    assert!(error.render().contains("unknown register `MISSING`"));

    let tokens = architectura_lang::lexer::lex(
        &SOURCE.replace("round(control_reg MXCSR)", "round(control_reg)"),
    )
    .expect("source must lex");
    architectura_lang::parser::parse(&tokens)
        .expect_err("control_reg without a named register must fail parsing");
}
