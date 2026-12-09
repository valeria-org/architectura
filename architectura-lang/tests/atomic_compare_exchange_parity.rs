//! Exact parity for x86 atomic CMPXCHG and XADD.
//!
//! CMPXCHG8B/CMPXCHG16B remain intentionally outside this Asem module: their
//! checked-in streams require exact vector packing/extraction and paired
//! RAX/RDX writeback, so this migration does not approximate them.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{
    AtomicEventSpec, CompareExchangeFailureOrderingSource, EffectSpecRef, ImmExprRef,
    MemoryOrderingSource, MicroOpRef, RegRef, SemProgramRef,
};
use architectura_core::{
    ArithKind, AtomicAccess, AtomicDomain, AtomicInterleaving, AtomicOp, AtomicScope, AtomicUnit,
    BinOp, CompareExchangeFailureOrdering, MemoryOrdering, RegisterId, ReservationAction, UnOp,
};
use architectura_lang::RouteKind;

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

fn rax() -> RegRef {
    RegRef::Named(RegisterId::physical(0, 0))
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

fn expected_cmpxchg() -> String {
    let ops = [
        MicroOpRef::ReadReg {
            dst: 0,
            reg: rax(),
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::EffAddr { dst: 2, op: 0 },
        MicroOpRef::AtomicCmpxchg {
            old: 3,
            ok: 4,
            addr: 2,
            expected: 0,
            desired: 1,
            w: ImmExprRef::DstWidth,
            event: X86_ATOMIC_EVENT,
            writeback_on_failure: true,
            failure_ordering: CompareExchangeFailureOrderingSource::Explicit(
                CompareExchangeFailureOrdering::SameAsEvent,
            ),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: BinOp::Sub,
            a: 0,
            b: 3,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::EmitFlags {
            kind: ArithKind::Sub,
            result: 5,
            a: 0,
            b: 3,
            w: ImmExprRef::DstWidth,
        },
        // The accumulator is written only on failure: a 32-bit write
        // zero-extends, so an unconditional one cleared RAX[63:32].
        MicroOpRef::UnOp {
            dst: 6,
            op: UnOp::Not,
            a: 4,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::WriteRegCond {
            reg: rax(),
            src: 3,
            cond: 6,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(7, &ops)))
}

fn expected_xadd() -> String {
    let ops = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::AtomicRmw {
            dst: 2,
            op: AtomicOp::Add,
            addr: 0,
            val: 1,
            w: ImmExprRef::DstWidth,
            event: X86_ATOMIC_EVENT,
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 2,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::EmitFlags {
            kind: ArithKind::Add,
            result: 3,
            a: 2,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::WriteOp { op: 1, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

#[test]
fn atomic_compare_exchange_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/atomic_compare_exchange.asem"),
    )
    .expect("read atomic_compare_exchange.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "atomic_compare_exchange.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "atomic_compare_exchange.asem",
            &root.join("architectura/semantics/x86/atomic_compare_exchange.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("atomic_compare_exchange.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn cmpxchg_and_xadd_preserve_exact_atomic_streams() {
    let root = repo_root();
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/atomic_compare_exchange.asem"),
    )
    .expect("read atomic_compare_exchange.asem");
    let unit = architectura_lang::compile_with_loader(
        "atomic_compare_exchange.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "atomic_compare_exchange.asem",
            &root.join("architectura/semantics/x86/atomic_compare_exchange.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("atomic_compare_exchange.asem must compile:\n{}", d.render()));

    let cmpxchg = unit
        .programs
        .iter()
        .find(|program| program.route == "CMPXCHG")
        .expect("CMPXCHG route is present");
    assert_eq!(cmpxchg.route_kind, RouteKind::Atomic);
    assert_eq!(cmpxchg.program.slot_count(), 7);
    assert_eq!(
        format!("{}", display_sem_program(&cmpxchg.program.as_program())),
        expected_cmpxchg()
    );
    match cmpxchg.program.ops()[3] {
        MicroOpRef::AtomicCmpxchg {
            expected: 0,
            desired: 1,
            addr: 2,
            old: 3,
            ok: 4,
            w: ImmExprRef::DstWidth,
            event,
            writeback_on_failure: true,
            failure_ordering:
                CompareExchangeFailureOrderingSource::Explicit(
                    CompareExchangeFailureOrdering::SameAsEvent,
                ),
        } => assert_event(&event),
        other => panic!("unexpected CMPXCHG atomic op: {other:?}"),
    }

    let xadd = unit
        .programs
        .iter()
        .find(|program| program.route == "XADD")
        .expect("XADD route is present");
    assert_eq!(xadd.route_kind, RouteKind::Atomic);
    assert_eq!(xadd.program.slot_count(), 4);
    assert_eq!(
        format!("{}", display_sem_program(&xadd.program.as_program())),
        expected_xadd()
    );
    match xadd.program.ops()[2] {
        MicroOpRef::AtomicRmw {
            dst: 2,
            op: AtomicOp::Add,
            addr: 0,
            val: 1,
            w: ImmExprRef::DstWidth,
            event,
        } => assert_event(&event),
        other => panic!("unexpected XADD atomic op: {other:?}"),
    }

    assert_eq!(unit.programs.len(), 2);
}
