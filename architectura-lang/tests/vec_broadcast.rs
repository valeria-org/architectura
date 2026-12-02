//! Exact typed Asem surface for the core `VBroadcast` micro-op.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, SemProgram};
use architectura_lang::ast::{Item, Rvalue, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.vec_broadcast;

template splat(elem_bits: width, lane_count: width) {
    let scalar = read operand 1 : bits<elem_bits>;
    let vector = vec_broadcast(scalar) lanes(elem_bits, lane_count);
    write operand 0 <- vector;
    finish fallthrough;
}

program VBROADCAST_TEST route "VBROADCAST_TEST" = splat(32, 4);
"#;

static EXPECTED: SemProgram = SemProgram::new(
    2,
    &[
        ReadOp {
            dst: 0,
            op: 1,
            w: Lit(32),
        },
        VBroadcast {
            dst: 1,
            scalar: 0,
            elem_bits: Lit(32),
            lanes: Lit(4),
        },
        WriteOp { op: 0, src: 1 },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn parser_builds_typed_vec_broadcast_rvalue_in_a_template() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Template(template) = &file.items[0] else {
        panic!("expected a template");
    };

    assert!(matches!(
        &template.body[1],
        Stmt::Let(binding)
            if matches!(&binding.value, Rvalue::VecBroadcast { scalar, .. }
                if scalar.node == "scalar")
    ));
}

#[test]
fn template_lowering_preserves_exact_slots_and_fields() {
    let unit = architectura_lang::compile("vec-broadcast.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile and verify:\n{}", d.render()));
    let got = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    let expected = format!("{}", display_sem_program(&EXPECTED));
    assert_eq!(got, expected);
}

#[test]
fn rust_emission_names_exact_vbroadcast_fields() {
    let rust = architectura_lang::compile_to_rust("vec-broadcast.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must emit Rust:\n{}", d.render()));
    assert!(
        emitted::contains(
            &rust,
            "VBroadcast { dst: 1, scalar: 0, elem_bits: Lit(32), lanes: Lit(4) }"
        ),
        "{rust}"
    );
}

#[test]
fn verifier_rejects_a_scalar_with_the_wrong_element_width() {
    let bad = SOURCE.replace(
        "read operand 1 : bits<elem_bits>",
        "read operand 1 : bits<64>",
    );
    let error = architectura_lang::compile("bad-vec-broadcast.asem", &bad)
        .expect_err("scalar width must match broadcast element width");
    assert!(
        error.render().contains("VBroadcast scalar"),
        "{}",
        error.render()
    );
}
