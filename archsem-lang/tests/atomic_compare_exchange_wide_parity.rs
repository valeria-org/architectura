//! Exact parity for x86 CMPXCHG8B and CMPXCHG16B.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{
    AtomicEventSpec, CompareExchangeFailureOrderingSource, EffectSpecRef, ImmExprRef, MicroOpRef,
    RegRef, SemProgramRef,
};
use archsem_core::{
    AtomicAccess, AtomicDomain, AtomicInterleaving, AtomicScope, AtomicUnit,
    CompareExchangeFailureOrdering, Flag, MemoryOrdering, MemoryOrderingSource, RegisterId,
    ReservationAction,
};
use archsem_lang::RouteKind;

const X86_ATOMIC_EVENT: AtomicEventSpec = AtomicEventSpec::new(
    0,
    MemoryOrderingSource::Explicit(MemoryOrdering::SequentiallyConsistent),
    AtomicAccess {
        unit: AtomicUnit::Access,
        scope: AtomicScope::System,
        domain: AtomicDomain::FullSystem,
        group: None,
        interleaving: AtomicInterleaving::EventIndivisible,
    },
    ReservationAction::None,
);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

fn reg(cid: u32) -> RegRef {
    RegRef::Named(RegisterId::physical(cid, 0))
}

fn rax() -> RegRef {
    reg(0)
}

fn rcx() -> RegRef {
    reg(1)
}

fn rdx() -> RegRef {
    reg(2)
}

fn rbx() -> RegRef {
    reg(3)
}

fn assert_event(event: &AtomicEventSpec) {
    assert_eq!(event.memory_operand, X86_ATOMIC_EVENT.memory_operand);
    assert!(matches!(
        event.ordering,
        MemoryOrderingSource::Explicit(MemoryOrdering::SequentiallyConsistent)
    ));
    assert_eq!(event.access.unit, AtomicUnit::Access);
    assert_eq!(event.access.scope, AtomicScope::System);
    assert_eq!(event.access.domain, AtomicDomain::FullSystem);
    assert_eq!(event.access.group, None);
    assert_eq!(
        event.access.interleaving,
        AtomicInterleaving::EventIndivisible
    );
    assert_eq!(event.reservation, ReservationAction::None);
}

fn expected_cmpxchg8b() -> String {
    let ops = [
        MicroOpRef::ReadReg {
            dst: 0,
            reg: rax(),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::ReadReg {
            dst: 1,
            reg: rdx(),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::ReadReg {
            dst: 2,
            reg: rbx(),
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::ReadReg {
            dst: 3,
            reg: rcx(),
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Trunc {
            dst: 4,
            a: 0,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Trunc {
            dst: 5,
            a: 1,
            w: ImmExprRef::Lit(32),
        },
        MicroOpRef::Const {
            dst: 6,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::VInsert {
            dst: 7,
            vec: 6,
            elem: 4,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::VInsert {
            dst: 8,
            vec: 7,
            elem: 5,
            lane: ImmExprRef::Lit(1),
        },
        MicroOpRef::VInsert {
            dst: 9,
            vec: 6,
            elem: 2,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::VInsert {
            dst: 10,
            vec: 9,
            elem: 3,
            lane: ImmExprRef::Lit(1),
        },
        MicroOpRef::EffAddr { dst: 11, op: 0 },
        MicroOpRef::AtomicCmpxchg {
            old: 12,
            ok: 13,
            addr: 11,
            expected: 8,
            desired: 10,
            w: ImmExprRef::Lit(64),
            event: X86_ATOMIC_EVENT,
            failure_ordering: CompareExchangeFailureOrderingSource::Explicit(
                CompareExchangeFailureOrdering::SameAsEvent,
            ),
        },
        MicroOpRef::VExtract {
            dst: 14,
            vec: 12,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(32),
        },
        MicroOpRef::VExtract {
            dst: 15,
            vec: 12,
            lane: ImmExprRef::Lit(1),
            elem_bits: ImmExprRef::Lit(32),
        },
        MicroOpRef::Zext {
            dst: 16,
            a: 14,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Zext {
            dst: 17,
            a: 15,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Select {
            dst: 18,
            cond: 13,
            a: 0,
            b: 16,
        },
        MicroOpRef::Select {
            dst: 19,
            cond: 13,
            a: 1,
            b: 17,
        },
        MicroOpRef::WriteReg {
            reg: rax(),
            src: 18,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteReg {
            reg: rdx(),
            src: 19,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteFlag {
            flag: Flag::Zero,
            src: 13,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(20, &ops)))
}

fn expected_cmpxchg16b() -> String {
    let ops = [
        MicroOpRef::ReadReg {
            dst: 0,
            reg: rax(),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::ReadReg {
            dst: 1,
            reg: rdx(),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::ReadReg {
            dst: 2,
            reg: rbx(),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::ReadReg {
            dst: 3,
            reg: rcx(),
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VInsert {
            dst: 5,
            vec: 4,
            elem: 0,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::VInsert {
            dst: 6,
            vec: 5,
            elem: 1,
            lane: ImmExprRef::Lit(1),
        },
        MicroOpRef::VInsert {
            dst: 7,
            vec: 4,
            elem: 2,
            lane: ImmExprRef::Lit(0),
        },
        MicroOpRef::VInsert {
            dst: 8,
            vec: 7,
            elem: 3,
            lane: ImmExprRef::Lit(1),
        },
        MicroOpRef::EffAddr { dst: 9, op: 0 },
        // CMPXCHG16B's memory operand must be 16-byte aligned; a misaligned one
        // raises #GP(0) before the exchange, independently of AC/paging.
        MicroOpRef::Const {
            dst: 10,
            val: ImmExprRef::Lit(15),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 11,
            op: archsem_core::BinOp::And,
            a: 9,
            b: 10,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::Const {
            dst: 12,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::Cmp {
            dst: 13,
            op: archsem_core::CmpOp::Ne,
            a: 11,
            b: 12,
        },
        MicroOpRef::TrapIf {
            cond: 13,
            kind: archsem_core::FaultKind {
                name: "#GP",
                trigger: archsem_core::FaultTrigger::Alignment,
                class: archsem_core::FaultClass::Fault,
            },
        },
        MicroOpRef::AtomicCmpxchg {
            old: 14,
            ok: 15,
            addr: 9,
            expected: 6,
            desired: 8,
            w: ImmExprRef::Lit(128),
            event: X86_ATOMIC_EVENT,
            failure_ordering: CompareExchangeFailureOrderingSource::Explicit(
                CompareExchangeFailureOrdering::SameAsEvent,
            ),
        },
        MicroOpRef::VExtract {
            dst: 16,
            vec: 14,
            lane: ImmExprRef::Lit(0),
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::VExtract {
            dst: 17,
            vec: 14,
            lane: ImmExprRef::Lit(1),
            elem_bits: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteReg {
            reg: rax(),
            src: 16,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteReg {
            reg: rdx(),
            src: 17,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::WriteFlag {
            flag: Flag::Zero,
            src: 15,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(18, &ops)))
}

fn assert_no_ordinary_memory_approximation(ops: &[MicroOpRef<'static>]) {
    for op in ops {
        assert!(
            !matches!(
                op,
                MicroOpRef::Load { .. }
                    | MicroOpRef::Store { .. }
                    | MicroOpRef::LoadCond { .. }
                    | MicroOpRef::StoreCond { .. }
            ),
            "wide compare-exchange contains an ordinary memory approximation: {op:?}"
        );
    }
}

#[test]
fn atomic_compare_exchange_wide_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/atomic_compare_exchange_wide.asem"))
            .expect("read atomic_compare_exchange_wide.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/atomic_compare_exchange_wide_programs.rs"),
    )
    .expect("read atomic_compare_exchange_wide_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "atomic_compare_exchange_wide.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "atomic_compare_exchange_wide.asem",
            &root.join("semantics/x86/atomic_compare_exchange_wide.asem"),
        ),
    )
    .unwrap_or_else(|d| {
        panic!(
            "atomic_compare_exchange_wide.asem must compile:\n{}",
            d.render()
        )
    });

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in wide atomic compare-exchange module differs from Asem output"
    );
}

#[test]
fn cmpxchg8b_and_cmpxchg16b_preserve_exact_atomic_streams() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/atomic_compare_exchange_wide.asem"))
            .expect("read atomic_compare_exchange_wide.asem");
    let unit = archsem_lang::compile_with_loader(
        "atomic_compare_exchange_wide.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "atomic_compare_exchange_wide.asem",
            &root.join("semantics/x86/atomic_compare_exchange_wide.asem"),
        ),
    )
    .unwrap_or_else(|d| {
        panic!(
            "atomic_compare_exchange_wide.asem must compile:\n{}",
            d.render()
        )
    });

    let cmpxchg8b = unit
        .programs
        .iter()
        .find(|program| program.route == "CMPXCHG8B")
        .expect("CMPXCHG8B route is present");
    assert_eq!(cmpxchg8b.route_kind, RouteKind::Atomic);
    assert_eq!(cmpxchg8b.program.slot_count(), 20);
    assert_eq!(
        format!("{}", display_sem_program(&cmpxchg8b.program.as_program())),
        expected_cmpxchg8b()
    );
    assert_no_ordinary_memory_approximation(cmpxchg8b.program.ops());
    match cmpxchg8b.program.ops()[12] {
        MicroOpRef::AtomicCmpxchg {
            old: 12,
            ok: 13,
            addr: 11,
            expected: 8,
            desired: 10,
            w: ImmExprRef::Lit(64),
            event,
            failure_ordering:
                CompareExchangeFailureOrderingSource::Explicit(
                    CompareExchangeFailureOrdering::SameAsEvent,
                ),
        } => assert_event(&event),
        other => panic!("unexpected CMPXCHG8B atomic op: {other:?}"),
    }

    let cmpxchg16b = unit
        .programs
        .iter()
        .find(|program| program.route == "CMPXCHG16B")
        .expect("CMPXCHG16B route is present");
    assert_eq!(cmpxchg16b.route_kind, RouteKind::Atomic);
    assert_eq!(cmpxchg16b.program.slot_count(), 18);
    assert_eq!(
        format!("{}", display_sem_program(&cmpxchg16b.program.as_program())),
        expected_cmpxchg16b()
    );
    assert_no_ordinary_memory_approximation(cmpxchg16b.program.ops());
    match cmpxchg16b.program.ops()[15] {
        MicroOpRef::AtomicCmpxchg {
            old: 14,
            ok: 15,
            addr: 9,
            expected: 6,
            desired: 8,
            w: ImmExprRef::Lit(128),
            event,
            failure_ordering:
                CompareExchangeFailureOrderingSource::Explicit(
                    CompareExchangeFailureOrdering::SameAsEvent,
                ),
        } => assert_event(&event),
        other => panic!("unexpected CMPXCHG16B atomic op: {other:?}"),
    }

    assert_eq!(unit.programs.len(), 2);
}
