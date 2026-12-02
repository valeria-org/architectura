//! `when <cond> { ... }` — predicated register/flag writeback.
//!
//! Guarded register writes lower to an explicit conditional commit; false
//! predicates cannot clear a narrow destination's parent or report a mutation.
//! Flag guards retain their existing select expansion. Generic operand writes
//! remain rejected because they can select memory destinations.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::vm::RegRef::Named;
use architectura_core::{display_sem_program, CmpOp, RegisterId, SemProgram};
use architectura_lang::RegisterEnv;

const RCX: RegisterId = RegisterId::physical(2, 0);
const RAX: RegisterId = RegisterId::physical(0, 0);

// A CMOVZ-shaped pattern: RAX <- RCX only when RCX == 0.
const SOURCE: &str = r##"
language asem 1.0;
module x86.cmov;

pattern cmovz {
    let src  = read reg RCX : bits<64>;
    let zero = const 0 : bits<64>;
    let take = cmp eq(src, zero);
    when take {
        write reg RAX <- src : bits<64>;
    }
    finish fallthrough;
}
"##;

// The guard predicates the complete write without reading the old destination.
static CMOVZ_EXPECTED: SemProgram = SemProgram::new(
    3,
    &[
        ReadReg {
            dst: 0,
            reg: Named(RCX),
            w: Lit(64),
        },
        Const {
            dst: 1,
            val: Lit(0),
            w: Lit(64),
        },
        Cmp {
            dst: 2,
            op: CmpOp::Eq,
            a: 0,
            b: 1,
        },
        WriteRegCond {
            reg: Named(RAX),
            src: 0,
            cond: 2,
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

fn register_env() -> RegisterEnv {
    let mut env = RegisterEnv::new();
    env.insert("RCX", RCX);
    env.insert("RAX", RAX);
    env
}

#[test]
fn guarded_register_write_lowers_to_a_conditional_commit() {
    let unit = architectura_lang::compile_with("cmov.asem", SOURCE, &register_env())
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let program = &unit.programs[0];

    let got = format!("{}", display_sem_program(&program.program.as_program()));
    let want = format!("{}", display_sem_program(&CMOVZ_EXPECTED));
    assert_eq!(
        got, want,
        "structure diverges:\n--- asem ---\n{got}\n--- expected ---\n{want}"
    );
}

#[test]
fn write_operand_under_guard_is_rejected() {
    let source = r##"
language asem 1.0;
module x86.cmov;

pattern bad {
    let v    = read operand 1 : bits<64>;
    let zero = const 0 : bits<64>;
    let take = cmp eq(v, zero);
    when take {
        write operand 0 <- v;
    }
    finish fallthrough;
}
"##;
    let error = architectura_lang::compile_with("bad.asem", source, &register_env())
        .expect_err("write operand under when must fail");
    assert!(
        error
            .render()
            .contains("cannot appear inside a `when` guard"),
        "{}",
        error.render()
    );
}

#[test]
fn nested_when_is_rejected() {
    let source = r##"
language asem 1.0;
module x86.cmov;

pattern bad {
    let src  = read reg RCX : bits<64>;
    let zero = const 0 : bits<64>;
    let take = cmp eq(src, zero);
    when take {
        when take {
            write reg RAX <- src : bits<64>;
        }
    }
    finish fallthrough;
}
"##;
    let error = architectura_lang::compile_with("bad.asem", source, &register_env())
        .expect_err("nested when must fail");
    assert!(
        error.render().contains("nested `when`"),
        "{}",
        error.render()
    );
}

fn guarded_example(fragment: &str, body: &str) -> String {
    format!(
        r#"language asem 1.0;
module x86.guards;
{fragment}
pattern TEST {{
    let addr = read reg RCX : bits<64>;
    let active = const 0 : bits<1>;
    let old = const 42 : bits<32>;
    {body}
    finish fallthrough;
}}"#
    )
}

#[test]
fn hidden_loads_are_rejected_in_eager_positions() {
    for body in [
        "let x = select(active, (load(addr) : bits<32>), old);",
        "when active { let x = load(addr) : bits<32>; }",
        "let x = select(active, fetch(addr), old);",
    ] {
        let source = guarded_example(
            "fragment fetch(a: value) -> (out) { let out = load(a) : bits<32>; }",
            body,
        );
        let error = architectura_lang::compile_with("guards.asem", &source, &register_env())
            .expect_err("a load must not look predicated if it actually runs eagerly")
            .render();
        assert!(error.contains("load_cond"), "{error}");
    }
}

#[test]
fn a_guard_cannot_be_rebound_through_a_fragment() {
    let source = guarded_example(
        "fragment flip(g: value) { let g = const 1 : bits<1>; }",
        "when active { expand flip(active); write reg RAX <- addr : bits<64>; }",
    );
    let error = architectura_lang::compile_with("guards.asem", &source, &register_env())
        .expect_err("the active guard must stay stable")
        .render();
    assert!(
        error.contains("cannot rebind the active `when` predicate"),
        "{error}"
    );
}

#[test]
fn an_explicitly_masked_load_keeps_its_predicate() {
    let source = guarded_example(
        "",
        "let loaded = load_cond(addr, active) : bits<32>;
         let result = select(active, loaded, (binop or(old, old) : bits<32>));
         write operand 0 <- result;",
    );
    let unit = architectura_lang::compile_with("guards.asem", &source, &register_env())
        .expect("explicit memory guards and inline pure arms are both valid");
    assert!(matches!(
        unit.programs[0].program.ops(),
        [ReadReg { .. }, Const { dst: active, .. }, Const { .. },
         LoadCond { dst: loaded, cond, .. }, BinOp { .. },
         Select { cond: selected, a, .. }, WriteOp { .. }, Return(_)]
         if active == cond && cond == selected && loaded == a
    ));
}

#[test]
fn a_bit_slice_can_supply_a_one_bit_guard() {
    let source = guarded_example(
        "",
        "let enabled = addr[6:6];
         when enabled { write reg RAX <- addr : bits<64>; }",
    );
    let unit = architectura_lang::compile_with("guards.asem", &source, &register_env())
        .expect("single-bit slice must be legal as a one-bit guard");
    assert!(matches!(
        unit.programs[0].program.ops(),
        [.., Const { val: Lit(6), .. }, BinOp { .. }, Trunc { dst, w: Lit(1), .. },
         WriteRegCond { cond, .. }, Return(_)] if dst == cond
    ));
}
