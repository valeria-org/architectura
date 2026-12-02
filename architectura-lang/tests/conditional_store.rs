//! Bounded Asem coverage for the core predicated-store micro-op.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, SemProgram};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.conditional_store;

pattern conditional_store {
    let address = effective_address operand 0;
    let value = read operand 1 : bits<128>;
    let enabled = const 1 : bits<1>;
    store_cond(address, value, enabled);
    finish fallthrough;
}
"#;

static EXPECTED: SemProgram = SemProgram::new(
    3,
    &[
        EffAddr { dst: 0, op: 0 },
        ReadOp {
            dst: 1,
            op: 1,
            w: Lit(128),
        },
        Const {
            dst: 2,
            val: Lit(1),
            w: Lit(1),
        },
        StoreCond {
            addr: 0,
            src: 1,
            cond: 2,
        },
        Return(EffectSpec::FallThrough),
    ],
);

#[test]
fn lowers_directly_to_store_cond_with_exact_slots() {
    let unit = architectura_lang::compile("conditional_store.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let program = &unit.programs[0].program;

    let got = format!("{}", display_sem_program(&program.as_program()));
    let want = format!("{}", display_sem_program(&EXPECTED));
    assert_eq!(got, want);
    EXPECTED
        .verify()
        .expect("expected conditional store must verify canonically");
}

#[test]
fn rust_emitter_renders_store_cond() {
    let rust = architectura_lang::compile_to_rust("conditional_store.asem", SOURCE)
        .expect("conditional store must compile and emit");
    assert!(emitted::contains(
        &rust,
        "StoreCond { addr: 0, src: 1, cond: 2 },"
    ));
}

#[test]
fn verifier_rejects_a_non_boolean_condition() {
    let source = SOURCE.replace("const 1 : bits<1>", "const 1 : bits<8>");
    let error = architectura_lang::compile("bad_conditional_store.asem", &source)
        .expect_err("StoreCond requires a one-bit condition");
    let rendered = error.render();
    assert!(
        rendered.contains("StoreCond") && rendered.contains("ExpectedOneBit"),
        "expected verifier-backed StoreCond diagnostic, got: {rendered}"
    );
}
