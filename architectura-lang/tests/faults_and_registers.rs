//! Named architectural registers + guarded faults — the surface the x86 native
//! handlers (DIV #DE, etc.) need.
//!
//! Compiles a divide-guard-shaped pattern (read a named register, compare to
//! zero, raise a declared fault when the guard holds, then write a named
//! register) and checks it lowers — and canonically verifies — to exactly the
//! `ReadReg(Named) / Const / Cmp / TrapIf / WriteReg(Named)` structure the
//! hand-written x86 programs use. The expected program is built here from raw
//! micro-ops with the same register ids and fault kind, so the test is
//! self-contained yet real-world-shaped.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::vm::RegRef::Named;
use architectura_core::{
    display_sem_program, CmpOp, FaultClass, FaultKind, FaultTrigger, RegisterId, SemProgram,
};
use architectura_lang::RegisterEnv;

const RCX: RegisterId = RegisterId::physical(2, 0);
const RAX: RegisterId = RegisterId::physical(0, 0);
const DE: FaultKind = FaultKind::new("#DE", FaultTrigger::DivByZero, FaultClass::Fault);

static GUARDED_MOVE_EXPECTED: SemProgram = SemProgram::new(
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
        TrapIf { cond: 2, kind: DE },
        WriteReg {
            reg: Named(RAX),
            src: 0,
            w: Lit(64),
        },
        Return(EffectSpec::FallThrough),
    ],
);

const SOURCE: &str = r##"
language asem 1.0;
module x86.divguard;

fault div_error = "#DE" trigger div_by_zero class fault;

pattern guarded_move {
    let divisor = read reg RCX : bits<64>;
    let zero    = const 0 : bits<64>;
    let is_zero = cmp eq(divisor, zero);
    fault div_error when is_zero;
    write reg RAX <- divisor : bits<64>;
    finish fallthrough;
}
"##;

fn register_env() -> RegisterEnv {
    let mut env = RegisterEnv::new();
    env.insert("RCX", RCX);
    env.insert("RAX", RAX);
    env
}

#[test]
fn guarded_fault_and_named_registers_lower_as_expected() {
    let unit = architectura_lang::compile_with("divguard.asem", SOURCE, &register_env())
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let program = unit
        .programs
        .iter()
        .find(|p| p.symbol == "guarded_move")
        .expect("guarded_move present");

    assert_eq!(program.program.slot_count(), 3);
    let got = format!("{}", display_sem_program(&program.program.as_program()));
    let want = format!("{}", display_sem_program(&GUARDED_MOVE_EXPECTED));
    assert_eq!(
        got, want,
        "structure diverges:\n--- asem ---\n{got}\n--- expected ---\n{want}"
    );
}

#[test]
fn unknown_register_is_rejected() {
    let error = architectura_lang::compile_with("bad.asem", SOURCE, &RegisterEnv::new())
        .expect_err("no registers bound, so RCX is unknown");
    assert!(
        error.render().contains("unknown register `RCX`"),
        "{}",
        error.render()
    );
}

#[test]
fn undeclared_fault_is_rejected() {
    let source = SOURCE.replace(
        "fault div_error when is_zero;",
        "fault missing_fault when is_zero;",
    );
    let error = architectura_lang::compile_with("bad.asem", &source, &register_env())
        .expect_err("missing_fault is undeclared");
    assert!(
        error.render().contains("unknown fault `missing_fault`"),
        "{}",
        error.render()
    );
}
