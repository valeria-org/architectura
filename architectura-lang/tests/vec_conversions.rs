//! Exact typed Asem surfaces for the core packed conversion micro-ops.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, SemProgram};
use architectura_lang::ast::{Item, MetaExpr, Rvalue, Signedness, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.vec_conversions;

pattern int_to_fp_signed {
    let a = read operand 1 : bits<128>;
    let result = vec_int_to_fp signed(a) lanes(32, 4);
    write operand 0 <- result;
    finish fallthrough;
}

pattern int_to_fp_unsigned {
    let a = read operand 1 : bits<128>;
    let result = vec_int_to_fp unsigned(a) lanes(32, 4);
    write operand 0 <- result;
    finish fallthrough;
}

pattern fp_to_int_signed {
    let a = read operand 1 : bits<128>;
    let result = vec_fp_to_int signed(a) lanes(32, 4);
    write operand 0 <- result;
    finish fallthrough;
}

pattern fp_to_int_unsigned {
    let a = read operand 1 : bits<128>;
    let result = vec_fp_to_int unsigned(a) lanes(32, 4);
    write operand 0 <- result;
    finish fallthrough;
}
"#;

static INT_TO_FP_SIGNED: SemProgram = SemProgram::new(
    2,
    &[
        ReadOp {
            dst: 0,
            op: 1,
            w: Lit(128),
        },
        VecIntToFp {
            dst: 1,
            a: 0,
            elem_bits: Lit(32),
            lanes: Lit(4),
            signed: true,
        },
        WriteOp { op: 0, src: 1 },
        Return(EffectSpec::FallThrough),
    ],
);

static INT_TO_FP_UNSIGNED: SemProgram = SemProgram::new(
    2,
    &[
        ReadOp {
            dst: 0,
            op: 1,
            w: Lit(128),
        },
        VecIntToFp {
            dst: 1,
            a: 0,
            elem_bits: Lit(32),
            lanes: Lit(4),
            signed: false,
        },
        WriteOp { op: 0, src: 1 },
        Return(EffectSpec::FallThrough),
    ],
);

static FP_TO_INT_SIGNED: SemProgram = SemProgram::new(
    2,
    &[
        ReadOp {
            dst: 0,
            op: 1,
            w: Lit(128),
        },
        VecFpToInt {
            dst: 1,
            a: 0,
            elem_bits: Lit(32),
            lanes: Lit(4),
            signed: true,
        },
        WriteOp { op: 0, src: 1 },
        Return(EffectSpec::FallThrough),
    ],
);

static FP_TO_INT_UNSIGNED: SemProgram = SemProgram::new(
    2,
    &[
        ReadOp {
            dst: 0,
            op: 1,
            w: Lit(128),
        },
        VecFpToInt {
            dst: 1,
            a: 0,
            elem_bits: Lit(32),
            lanes: Lit(4),
            signed: false,
        },
        WriteOp { op: 0, src: 1 },
        Return(EffectSpec::FallThrough),
    ],
);

fn literal(expr: &MetaExpr) -> i64 {
    let MetaExpr::Lit(value) = expr else {
        panic!("expected literal meta-expression, found {expr:?}");
    };
    value.node
}

#[test]
fn parser_builds_both_typed_conversion_rvalues_and_signednesses() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");

    let expected = [
        ("int_to_fp", true),
        ("int_to_fp", false),
        ("fp_to_int", true),
        ("fp_to_int", false),
    ];
    for (item, (kind, expected_signed)) in file.items.iter().zip(expected) {
        let Item::Pattern(pattern) = item else {
            panic!("expected a pattern");
        };
        let Stmt::Let(binding) = &pattern.body[1] else {
            panic!("expected conversion binding");
        };
        let (arg, elem_bits, lanes, signed) = match &binding.value {
            Rvalue::VecIntToFp {
                arg,
                elem_bits,
                lanes,
                signed,
                ..
            } if kind == "int_to_fp" => (arg, elem_bits, lanes, signed),
            Rvalue::VecFpToInt {
                arg,
                elem_bits,
                lanes,
                signed,
                ..
            } if kind == "fp_to_int" => (arg, elem_bits, lanes, signed),
            value => panic!("unexpected conversion rvalue: {value:?}"),
        };
        assert_eq!(arg.node, "a");
        assert_eq!(literal(elem_bits), 32);
        assert_eq!(literal(lanes), 4);
        let actual = match signed {
            Signedness::Signed => true,
            Signedness::Unsigned => false,
            Signedness::Param(name) => panic!("unexpected signedness parameter {name:?}"),
        };
        assert_eq!(actual, expected_signed);
    }
}

#[test]
fn lowering_and_canonical_display_are_exact_for_all_forms() {
    let unit = architectura_lang::compile("vec-conversions.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let expected = [
        &INT_TO_FP_SIGNED,
        &INT_TO_FP_UNSIGNED,
        &FP_TO_INT_SIGNED,
        &FP_TO_INT_UNSIGNED,
    ];
    assert_eq!(unit.programs.len(), expected.len());
    for (program, expected) in unit.programs.iter().zip(expected) {
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            format!("{}", display_sem_program(expected)),
            "{}",
            program.symbol
        );
    }
}

#[test]
fn rust_emission_names_the_exact_core_micro_ops_and_signedness() {
    let rust = architectura_lang::compile_to_rust("vec-conversions.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    for expected in [
        "VecIntToFp { dst: 1, a: 0, elem_bits: Lit(32), lanes: Lit(4), signed: true }",
        "VecIntToFp { dst: 1, a: 0, elem_bits: Lit(32), lanes: Lit(4), signed: false }",
        "VecFpToInt { dst: 1, a: 0, elem_bits: Lit(32), lanes: Lit(4), signed: true }",
        "VecFpToInt { dst: 1, a: 0, elem_bits: Lit(32), lanes: Lit(4), signed: false }",
    ] {
        assert!(
            emitted::contains(&rust, expected),
            "missing `{expected}` in:\n{rust}"
        );
    }
}

#[test]
fn matching_vector_shapes_are_valid() {
    architectura_lang::compile("valid-shapes.asem", SOURCE)
        .unwrap_or_else(|d| panic!("matching vector shapes must verify:\n{}", d.render()));
}

#[test]
fn invalid_and_mismatched_vector_shapes_are_rejected() {
    let mismatched = SOURCE.replace(
        "vec_int_to_fp signed(a) lanes(32, 4)",
        "vec_int_to_fp signed(a) lanes(64, 4)",
    );
    let error = architectura_lang::compile("mismatched-shape.asem", &mismatched)
        .expect_err("256-bit shape must not accept a 128-bit source");
    assert!(
        error.render().contains("vector source"),
        "{}",
        error.render()
    );

    let invalid = SOURCE.replace(
        "vec_fp_to_int unsigned(a) lanes(32, 4)",
        "vec_fp_to_int unsigned(a) lanes(32, 0)",
    );
    let error = architectura_lang::compile("invalid-shape.asem", &invalid)
        .expect_err("zero lanes must not verify");
    assert!(
        error.render().contains("InvalidCount"),
        "{}",
        error.render()
    );
}

#[test]
fn conversion_signedness_must_be_explicit() {
    // The parser accepts any name (it may be a `signedness` parameter);
    // lowering rejects one that is neither `signed`/`unsigned` nor a parameter.
    let invalid = SOURCE.replace("vec_int_to_fp signed(a)", "vec_int_to_fp nearest(a)");
    let error = architectura_lang::compile("bad-signedness.asem", &invalid)
        .expect_err("unknown signedness must fail");
    let rendered = error.render();
    assert!(
        rendered.contains("unknown signedness `nearest`; expected `signed`, `unsigned`"),
        "{rendered}"
    );
    assert!(rendered.contains("vec_int_to_fp nearest(a)"), "{rendered}");
}
