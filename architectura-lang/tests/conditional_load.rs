//! Bounded Asem coverage for the core predicated-load micro-op.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, SemProgram};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.conditional_load;

pattern conditional_load {
    let address = effective_address operand 1;
    let enabled = const 1 : bits<1>;
    let value = load_cond(address, enabled) : bits<128>;
    write operand 0 <- value;
    finish fallthrough;
}
"#;

static EXPECTED: SemProgram = SemProgram::new(
    3,
    &[
        EffAddr { dst: 0, op: 1 },
        Const {
            dst: 1,
            val: Lit(1),
            w: Lit(1),
        },
        LoadCond {
            dst: 2,
            addr: 0,
            cond: 1,
            w: Lit(128),
        },
        WriteOp { op: 0, src: 2 },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn lowers_to_load_cond_with_exact_slots_and_width() {
    let unit = architectura_lang::compile("conditional_load.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let program = &unit.programs[0].program;

    let got = format!("{}", display_sem_program(&program.as_program()));
    let want = format!("{}", display_sem_program(&EXPECTED));
    assert_eq!(got, want);
    EXPECTED
        .verify()
        .expect("expected conditional load must verify canonically");
}

#[test]
fn rust_emitter_renders_load_cond() {
    let rust = architectura_lang::compile_to_rust("conditional_load.asem", SOURCE)
        .expect("conditional load must compile and emit");
    assert!(emitted::contains(
        &rust,
        "LoadCond { dst: 2, addr: 0, cond: 1, w: Lit(128) },"
    ));
}

#[test]
fn verifier_rejects_a_non_boolean_condition() {
    let source = SOURCE.replace("const 1 : bits<1>", "const 1 : bits<8>");
    let error = architectura_lang::compile("bad_conditional_load.asem", &source)
        .expect_err("LoadCond requires a one-bit condition");
    let rendered = error.render();
    assert!(
        rendered.contains("LoadCond") && rendered.contains("ExpectedOneBit"),
        "expected verifier-backed LoadCond diagnostic, got: {rendered}"
    );
}
