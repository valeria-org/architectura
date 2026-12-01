//! Migration parity for the x86 atomic RMW memory family.
//!
//! The checked-in generated programs preserve the former four-route streams:
//! effective address, register read, typed atomic RMW, and fallthrough.
//!
//! The routes are deliberately `Ordinary` rather than `Atomic`: see the route
//! kind assertion for why that is what makes RAO-INT reachable at all.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{
    AtomicEventSpec, EffectSpecRef, ImmExprRef, MemoryOrderingSource, MicroOpRef, SemProgramRef,
};
use archsem_core::{
    AtomicAccess, AtomicDomain, AtomicInterleaving, AtomicOp, AtomicScope, AtomicUnit,
    MemoryOrdering, ReservationAction,
};
use archsem_lang::RouteKind;

// RAO-INT's event is weakly ordered — see the ordering assertion below.
const X86_ATOMIC_EVENT: AtomicEventSpec = AtomicEventSpec::new(
    0,
    MemoryOrderingSource::Explicit(MemoryOrdering::Relaxed),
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

fn expected_stream(op: AtomicOp) -> String {
    let ops = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::AtomicRmw {
            dst: 2,
            op,
            addr: 0,
            val: 1,
            w: ImmExprRef::DstWidth,
            event: X86_ATOMIC_EVENT,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn atomic_rmw_mem_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/atomic_rmw_mem.asem"))
        .expect("read atomic_rmw_mem.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/atomic_rmw_mem_programs.rs"))
            .expect("read atomic_rmw_mem_programs.rs");

    let generated = archsem_lang::compile_to_rust("atomic_rmw_mem.asem", &source)
        .unwrap_or_else(|d| panic!("atomic_rmw_mem.asem must compile:\n{}", d.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in atomic_rmw_mem module differs from the Asem compiler output"
    );
}

#[test]
fn each_route_is_the_exact_typed_atomic_rmw_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/atomic_rmw_mem.asem"))
        .expect("read atomic_rmw_mem.asem");
    let unit = archsem_lang::compile("atomic_rmw_mem.asem", &source).unwrap_or_else(|d| {
        panic!(
            "atomic_rmw_mem.asem must compile and verify:\n{}",
            d.render()
        )
    });

    for (route, op) in [
        ("AADD", AtomicOp::Add),
        ("AAND", AtomicOp::And),
        ("AOR", AtomicOp::Or),
        ("AXOR", AtomicOp::Xor),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        // Ordinary, *not* atomic. `RouteKind::Atomic` registers a program behind
        // `atomic_program_for`, which x86 lifting consults only for an explicit
        // LOCK prefix (or memory XCHG). RAO-INT carries no LOCK prefix — it is
        // unconditionally atomic — so an atomic route put these four programs
        // where lift would never look and the rows audited as unreachable
        // natives. The indivisibility is carried by the `AtomicRmw` op asserted
        // below, which is the right place for it; the route kind only selects a
        // dispatcher.
        assert_eq!(
            program.route_kind,
            RouteKind::Ordinary,
            "{route} route kind"
        );
        assert_eq!(program.program.slot_count(), 3, "{route} n_slots");
        assert_eq!(program.program.ops().len(), 4, "{route} op count");
        assert!(matches!(
            program.program.ops()[0],
            MicroOpRef::EffAddr { dst: 0, op: 0 }
        ));
        assert!(matches!(
            program.program.ops()[1],
            MicroOpRef::ReadOp {
                dst: 1,
                op: 1,
                w: ImmExprRef::DstWidth
            }
        ));
        match program.program.ops()[2] {
            MicroOpRef::AtomicRmw {
                dst: 2,
                op: actual_op,
                addr: 0,
                val: 1,
                w: ImmExprRef::DstWidth,
                event,
            } => {
                assert_eq!(actual_op, op, "{route} atomic operator");
                assert_eq!(event.memory_operand, 0, "{route} event memory operand");
                // RAO-INT is weakly ordered: AADD/AAND/AOR/AXOR are not ordered
                // against older or younger loads and stores, so the event is
                // `relaxed`, not sequentially consistent.
                assert!(
                    matches!(
                        event.ordering,
                        MemoryOrderingSource::Explicit(MemoryOrdering::Relaxed)
                    ),
                    "{route} must be weakly ordered"
                );
                assert_eq!(event.access.unit, AtomicUnit::Access, "{route} event unit");
                assert_eq!(
                    event.access.scope,
                    AtomicScope::System,
                    "{route} event scope"
                );
                assert_eq!(
                    event.access.domain,
                    AtomicDomain::FullSystem,
                    "{route} event domain"
                );
                assert_eq!(
                    event.access.interleaving,
                    AtomicInterleaving::EventIndivisible,
                    "{route} event interleaving"
                );
                assert_eq!(event.access.group, None, "{route} event group");
                assert_eq!(
                    event.reservation,
                    ReservationAction::None,
                    "{route} reservation"
                );
            }
            other => panic!("{route} has unexpected atomic slot: {other:?}"),
        }
        assert!(matches!(
            program.program.ops()[3],
            MicroOpRef::Return(EffectSpecRef::FallThrough)
        ));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_stream(op),
            "{route} is not the exact atomic RMW stream"
        );
    }

    assert_eq!(unit.programs.len(), 4);
}
