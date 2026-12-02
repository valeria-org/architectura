//! First-class Asem coverage for atomic, progress, and control architecture effects.

use architectura_core::vm::{
    CompareExchangeFailureOrderingSource, EffectSpecRef, MemoryOrderingSource, MicroOpRef,
    TargetSpecRef,
};
use architectura_core::{
    AtomicInterleaving, AtomicOp, AtomicUnit, CompareExchangeFailureOrdering, MemoryOrdering,
    ProgressModel, ReservationAction, TransactionModel,
};
use architectura_lang::ast::{Item, Rvalue, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const ATOMICS: &str = r#"
language asem 1.0;
module test.atomics;

atomic event explicit_event {
    memory_operand: 0;
    ordering: acquire_release;
    unit: bits(64);
    scope: system;
    domain: full_system;
    interleaving: event_indivisible;
    reservation: none;
}

atomic event instruction_event {
    memory_operand: 1;
    ordering: instruction;
    unit: access;
    scope: system;
    domain: address_space;
    interleaving: members_may_interleave;
    reservation: test_and_clear(17);
}

pattern RMW {
    transaction progressive;
    progress exact;
    let addr = const 4096 : bits<64>;
    let value = const 1 : bits<64>;
    let old = atomic_rmw umax(addr, value) using explicit_event : bits<64>;
    commit;
    finish fallthrough;
}

pattern CAS {
    let addr = const 4096 : bits<64>;
    let expected = const 1 : bits<64>;
    let desired = const 2 : bits<64>;
    atomic_cmpxchg (old, success) = (addr, expected, desired) using instruction_event failure_ordering instruction : bits<64>;
    finish fallthrough;
}
"#;

#[test]
fn parser_retains_typed_atomic_declarations_and_operations() {
    let tokens = architectura_lang::lexer::lex(ATOMICS).unwrap();
    let file = architectura_lang::parser::parse(&tokens).unwrap();
    let Item::AtomicEvent(event) = &file.items[0] else {
        panic!("atomic event")
    };
    assert!(matches!(
        event.ordering.node,
        MemoryOrderingSource::Explicit(MemoryOrdering::AcquireRelease)
    ));
    assert_eq!(event.unit.node, AtomicUnit::Bits(64));
    assert_eq!(
        event.interleaving.node,
        AtomicInterleaving::EventIndivisible
    );
    assert_eq!(event.reservation.node, ReservationAction::None);

    let Item::Pattern(rmw) = &file.items[2] else {
        panic!("RMW pattern")
    };
    let Stmt::Let(binding) = &rmw.body[4] else {
        panic!("atomic RMW binding")
    };
    assert!(matches!(&binding.value, Rvalue::AtomicRmw { op, .. } if op.node == AtomicOp::UMax));
    let Item::Pattern(cas) = &file.items[3] else {
        panic!("CAS pattern")
    };
    let Stmt::AtomicCmpxchg(cas) = &cas.body[3] else {
        panic!("compare exchange")
    };
    assert!(matches!(
        cas.failure_ordering.node,
        CompareExchangeFailureOrderingSource::Instruction
    ));
}

#[test]
fn every_current_atomic_op_spelling_is_accepted() {
    let spellings = [
        ("add", AtomicOp::Add),
        ("sub", AtomicOp::Sub),
        ("and", AtomicOp::And),
        ("or", AtomicOp::Or),
        ("xor", AtomicOp::Xor),
        ("xchg", AtomicOp::Xchg),
        ("neg", AtomicOp::Neg),
        ("not", AtomicOp::Not),
        ("min", AtomicOp::Min),
        ("max", AtomicOp::Max),
        ("clr", AtomicOp::Clr),
        ("smax", AtomicOp::SMax),
        ("smin", AtomicOp::SMin),
        ("umax", AtomicOp::UMax),
        ("umin", AtomicOp::UMin),
    ];
    for (spelling, expected) in spellings {
        let source = ATOMICS.replace("atomic_rmw umax", &format!("atomic_rmw {spelling}"));
        let tokens = architectura_lang::lexer::lex(&source).unwrap();
        let file = architectura_lang::parser::parse(&tokens).unwrap();
        let Item::Pattern(rmw) = &file.items[2] else {
            panic!("RMW pattern")
        };
        let Stmt::Let(binding) = &rmw.body[4] else {
            panic!("atomic RMW binding")
        };
        assert!(matches!(&binding.value, Rvalue::AtomicRmw { op, .. } if op.node == expected));
    }
}

#[test]
fn lowering_preserves_atomic_and_progress_sources_in_authored_order() {
    let unit = architectura_lang::compile("atomics.asem", ATOMICS)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let rmw = &unit.programs[0].program;
    assert!(matches!(
        rmw.ops()[0],
        MicroOpRef::Transaction {
            model: TransactionModel::Progressive
        }
    ));
    assert!(matches!(
        rmw.ops()[1],
        MicroOpRef::Progress {
            model: ProgressModel::Exact
        }
    ));
    assert!(matches!(
        rmw.ops()[4],
        MicroOpRef::AtomicRmw {
            op: AtomicOp::UMax,
            event: architectura_core::vm::AtomicEventSpec {
                memory_operand: 0,
                ordering: MemoryOrderingSource::Explicit(MemoryOrdering::AcquireRelease),
                reservation: ReservationAction::None,
                ..
            },
            ..
        }
    ));
    assert!(matches!(rmw.ops()[5], MicroOpRef::Commit));

    let cas = &unit.programs[1].program;
    assert!(matches!(
        cas.ops()[3],
        MicroOpRef::AtomicCmpxchg {
            failure_ordering: CompareExchangeFailureOrderingSource::Instruction,
            event: architectura_core::vm::AtomicEventSpec {
                ordering: MemoryOrderingSource::Instruction,
                reservation: ReservationAction::TestAndClear(architectura_core::ReservationId(17)),
                ..
            },
            ..
        }
    ));
}

#[test]
fn rust_emission_includes_atomic_and_progress_metadata() {
    let rust = architectura_lang::compile_to_rust("atomics.asem", ATOMICS)
        .unwrap_or_else(|d| panic!("must emit:\n{}", d.render()));
    assert!(
        emitted::contains(
            &rust,
            "AtomicRmw { dst: 2, op: architectura_core::AtomicOp::UMax"
        ),
        "{rust}"
    );
    assert!(
        emitted::contains(
            &rust,
            "MemoryOrderingSource::Explicit(architectura_core::MemoryOrdering::AcquireRelease)"
        ),
        "{rust}"
    );
    assert!(
        emitted::contains(&rust, "CompareExchangeFailureOrderingSource::Instruction"),
        "{rust}"
    );
    assert!(
        emitted::contains(
            &rust,
            "ReservationAction::TestAndClear(architectura_core::ReservationId(17))"
        ),
        "{rust}"
    );
    assert!(
        emitted::contains(
            &rust,
            "Transaction { model: architectura_core::TransactionModel::Progressive }"
        ),
        "{rust}"
    );
    assert!(
        emitted::contains(
            &rust,
            "Progress { model: architectura_core::ProgressModel::Exact }"
        ),
        "{rust}"
    );
    assert!(emitted::contains(&rust, "Commit,"), "{rust}");
}

const CONTROL: &str = r##"
language asem 1.0;
module test.control;
register LR = physical 30;
fault breakpoint = "#BP" trigger breakpoint class trap;

pattern JUMP_DIRECT { jump direct(next_addr); }
pattern JUMP_INDIRECT { let target = const 4096 : bits<64>; jump indirect(target); }
pattern BRANCH { let cond = const 1 : bits<1>; branch cond to direct(next_addr); }
pattern CALL {
    let link = const 4096 : bits<64>;
    write reg LR <- link : bits<64>;
    call direct(next_addr) link link timing before_transfer;
}
pattern RETURN_DIRECT { let target = const 4096 : bits<64>; return target; }
pattern RETURN_STACK { return; }
pattern TRAP { trap breakpoint; }
pattern CONDITIONAL_TRAP { let cond = const 1 : bits<1>; trap breakpoint when cond; }
"##;

#[test]
fn practical_control_terminals_lower_and_emit() {
    let unit = architectura_lang::compile("control.asem", CONTROL)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    assert!(matches!(
        unit.programs[0].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Jump(
            TargetSpecRef::Direct(_)
        )))
    ));
    assert!(matches!(
        unit.programs[1].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Jump(
            TargetSpecRef::Indirect(0)
        )))
    ));
    assert!(matches!(
        unit.programs[2].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Branch {
            cond: 0,
            delay_slots: 0,
            ..
        }))
    ));
    assert!(matches!(
        unit.programs[3].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Call { link: 0, .. }))
    ));
    assert!(matches!(
        unit.programs[4].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Ret(Some(0))))
    ));
    assert!(matches!(
        unit.programs[5].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Ret(None)))
    ));
    assert!(matches!(
        unit.programs[6].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::Trap { .. }))
    ));
    assert!(matches!(
        unit.programs[7].program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::ConditionalTrap {
            cond: 0,
            ..
        }))
    ));

    let rust = architectura_lang::compile_to_rust("control.asem", CONTROL).unwrap();
    for spelling in [
        "EffectSpec::Jump",
        "EffectSpec::Branch",
        "EffectSpec::Call",
        "EffectSpec::Ret",
        "EffectSpec::Trap",
        "EffectSpec::ConditionalTrap",
    ] {
        assert!(
            emitted::contains(&rust, spelling),
            "missing {spelling}:\n{rust}"
        );
    }
}

#[test]
fn guarded_architectural_effects_have_precise_diagnostics() {
    for (statement, expected) in [
        (
            "transaction restartable;",
            "`transaction` cannot appear inside a `when` guard",
        ),
        (
            "progress exact;",
            "`progress` cannot appear inside a `when` guard",
        ),
        ("commit;", "`commit` cannot appear inside a `when` guard"),
        (
            "jump direct(next_addr);",
            "control terminal cannot appear inside a `when` guard",
        ),
    ] {
        let source = format!(
            "language asem 1.0; module bad; pattern BAD {{ let cond = const 1 : bits<1>; when cond {{ {statement} }} finish fallthrough; }}"
        );
        let error =
            architectura_lang::compile("bad.asem", &source).expect_err("guarded effect must fail");
        assert!(error.render().contains(expected), "{}", error.render());
    }
}

#[test]
fn invalid_atomic_names_and_orderings_are_rejected() {
    let unknown_event = ATOMICS.replace("using explicit_event", "using missing_event");
    let error = architectura_lang::compile("bad.asem", &unknown_event).expect_err("unknown event");
    assert!(
        error
            .render()
            .contains("unknown atomic event `missing_event`"),
        "{}",
        error.render()
    );

    let bad_ordering = ATOMICS.replace("ordering: acquire_release", "ordering: consume");
    let tokens = architectura_lang::lexer::lex(&bad_ordering).unwrap();
    let error = architectura_lang::parser::parse(&tokens).expect_err("bad ordering");
    assert!(
        error.message.contains("unknown memory ordering `consume`"),
        "{}",
        error.message
    );
}

#[test]
fn explicit_compare_exchange_failure_ordering_is_preserved() {
    let source = ATOMICS.replace("failure_ordering instruction", "failure_ordering acquire");
    let unit = architectura_lang::compile("cas-explicit.asem", &source).unwrap();
    assert!(matches!(
        unit.programs[1].program.ops()[3],
        MicroOpRef::AtomicCmpxchg {
            failure_ordering: CompareExchangeFailureOrderingSource::Explicit(
                CompareExchangeFailureOrdering::Explicit(MemoryOrdering::Acquire)
            ),
            ..
        }
    ));
}
