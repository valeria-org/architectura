//! `static for x in { A, B, C }` — compile-time expansion over a literal set.
//!
//! Unlike the numeric-range form (which lowers to a runtime `Unroll`), a set is
//! expanded at compile time: the body is emitted once per member with the loop
//! variable bound to that member's constant value. This must be byte-identical
//! to writing the iterations out by hand.

use architectura_core::{display_sem_program, RegisterId};
use architectura_lang::RegisterEnv;

const RAX: RegisterId = RegisterId::physical(0, 0);

fn register_env() -> RegisterEnv {
    let mut env = RegisterEnv::new();
    env.insert("RAX", RAX);
    env
}

const WITH_SET: &str = r##"
language asem 1.0;
module x86.fold;

pattern fold {
    let acc = const 0 : bits<64>;
    static for k in { 1, 2, 4 } {
        let addend = const k : bits<64>;
        let acc = binop add(acc, addend) : bits<64>;
    }
    write reg RAX <- acc : bits<64>;
    finish fallthrough;
}
"##;

const MANUAL: &str = r##"
language asem 1.0;
module x86.fold;

pattern fold {
    let acc = const 0 : bits<64>;
    let addend = const 1 : bits<64>;
    let acc = binop add(acc, addend) : bits<64>;
    let addend = const 2 : bits<64>;
    let acc = binop add(acc, addend) : bits<64>;
    let addend = const 4 : bits<64>;
    let acc = binop add(acc, addend) : bits<64>;
    write reg RAX <- acc : bits<64>;
    finish fallthrough;
}
"##;

#[test]
fn set_iteration_equals_manual_unrolling() {
    let from_set = architectura_lang::compile_with("fold.asem", WITH_SET, &register_env())
        .unwrap_or_else(|d| panic!("set form must compile:\n{}", d.render()));
    let manual = architectura_lang::compile_with("manual.asem", MANUAL, &register_env())
        .unwrap_or_else(|d| panic!("manual form must compile:\n{}", d.render()));

    let set_text = format!(
        "{}",
        display_sem_program(&from_set.programs[0].program.as_program())
    );
    let manual_text = format!(
        "{}",
        display_sem_program(&manual.programs[0].program.as_program())
    );
    assert_eq!(
        set_text, manual_text,
        "set-iteration must expand to the manual unrolling:\n--- set ---\n{set_text}\n--- manual ---\n{manual_text}"
    );
}

#[test]
fn non_constant_set_member_is_rejected() {
    // `dst_width` is a symbolic, decoder-derived width, not a constant, so it
    // cannot bind a compile-time set variable.
    let source = WITH_SET.replace("{ 1, 2, 4 }", "{ 1, dst_width }");
    let error = architectura_lang::compile_with("bad.asem", &source, &register_env())
        .expect_err("non-constant set member must fail");
    assert!(
        error.render().contains("set members must be constant"),
        "{}",
        error.render()
    );
}

#[test]
fn empty_set_is_rejected() {
    let source = WITH_SET.replace("{ 1, 2, 4 }", "{ }");
    let error = architectura_lang::compile_with("bad.asem", &source, &register_env())
        .expect_err("empty set must fail");
    assert!(
        error.render().contains("at least one member"),
        "{}",
        error.render()
    );
}
