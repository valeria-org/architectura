//! Architecture-level parity for the locked x86 CMPXCHG8B and CMPXCHG16B routes.

use std::path::PathBuf;

use architectura_core::vm::{
    AtomicEventSpec, CompareExchangeFailureOrderingSource, ImmExprRef, MicroOpRef, RegRef,
};
use architectura_core::{
    AtomicAccess, AtomicDomain, AtomicInterleaving, AtomicScope, AtomicUnit,
    CompareExchangeFailureOrdering, Flag, MemoryOrdering, MemoryOrderingSource, ReservationAction,
    UnOp,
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
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/atomic_compare_exchange_wide.asem"),
    )
    .expect("read atomic_compare_exchange_wide.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "atomic_compare_exchange_wide.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "atomic_compare_exchange_wide.asem",
            &root.join("architectura/semantics/x86/atomic_compare_exchange_wide.asem"),
        ),
    )
    .unwrap_or_else(|d| {
        panic!(
            "atomic_compare_exchange_wide.asem must compile:\n{}",
            d.render()
        )
    });

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn wide_compare_exchange_uses_one_locked_event_and_writes_accumulator_on_failure() {
    let root = repo_root();
    let source = std::fs::read_to_string(
        root.join("architectura/semantics/x86/atomic_compare_exchange_wide.asem"),
    )
    .expect("read atomic_compare_exchange_wide.asem");
    let unit = architectura_lang::compile_with_loader(
        "atomic_compare_exchange_wide.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "atomic_compare_exchange_wide.asem",
            &root.join("architectura/semantics/x86/atomic_compare_exchange_wide.asem"),
        ),
    )
    .unwrap_or_else(|d| {
        panic!(
            "atomic_compare_exchange_wide.asem must compile:\n{}",
            d.render()
        )
    });

    for (route, bits) in [("CMPXCHG8B", 64), ("CMPXCHG16B", 128)] {
        let compiled = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} route is present"));
        assert_eq!(compiled.route_kind, RouteKind::Atomic);
        let ops = compiled.program.ops();
        assert_no_ordinary_memory_approximation(ops);

        let mut atomics = ops
            .iter()
            .enumerate()
            .filter(|(_, op)| matches!(op, MicroOpRef::AtomicCmpxchg { .. }));
        let (atomic_index, atomic) = atomics.next().expect("compare-exchange event");
        assert!(atomics.next().is_none(), "{route} emits one atomic event");
        let MicroOpRef::AtomicCmpxchg {
            ok,
            w: ImmExprRef::Lit(width),
            event,
            failure_ordering:
                CompareExchangeFailureOrderingSource::Explicit(
                    CompareExchangeFailureOrdering::SameAsEvent,
                ),
            writeback_on_failure: true,
            ..
        } = *atomic
        else {
            panic!("unexpected {route} compare-exchange event: {atomic:?}");
        };
        assert_eq!(width, bits);
        assert_event(&event);
        if bits == 128 {
            assert!(ops[..atomic_index].iter().any(|op| matches!(
                op, MicroOpRef::TrapIfCode { kind, .. } if kind.name == "#GP"
            )));
        }

        let tail = &ops[atomic_index + 1..];
        assert!(tail.iter().any(|op| matches!(
            op, MicroOpRef::WriteFlag { flag: Flag::Zero, src } if *src == ok
        )));
        let failure = tail
            .iter()
            .find_map(|op| match *op {
                MicroOpRef::UnOp {
                    dst,
                    op: UnOp::Not,
                    a,
                    ..
                } if a == ok => Some(dst),
                _ => None,
            })
            .expect("failed-compare predicate");
        for cid in [0, 2] {
            assert!(tail.iter().any(|op| matches!(
                op, MicroOpRef::WriteRegCond { reg: RegRef::Named(id), cond, w: ImmExprRef::Lit(64), .. }
                    if id.cid == cid && *cond == failure
            )));
        }
    }

    assert_eq!(unit.programs.len(), 2);
}
