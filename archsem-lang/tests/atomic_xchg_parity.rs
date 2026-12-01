//! Exact parity for the x86 implicitly-atomic memory XCHG route.
//!
//! The expected stream below is the former handwritten `ATOMIC_XCHG`
//! ground truth. The Asem source must preserve its slots, event contract, and
//! atomic route namespace exactly.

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

fn handwritten_xchg() -> [MicroOpRef<'static>; 5] {
    [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::AtomicRmw {
            dst: 2,
            op: AtomicOp::Xchg,
            addr: 0,
            val: 1,
            w: ImmExprRef::DstWidth,
            event: X86_ATOMIC_EVENT,
        },
        MicroOpRef::WriteOp { op: 1, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]
}

#[test]
fn atomic_xchg_asem_reproduces_checked_in_module_byte_for_byte() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/atomic_xchg.asem"))
        .expect("read atomic_xchg.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/atomic_xchg_programs.rs"))
            .expect("read atomic_xchg_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "atomic_xchg.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "atomic_xchg.asem",
            &root.join("semantics/x86/atomic_xchg.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("atomic_xchg.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated).as_bytes(),
        module_body(&checked_in).as_bytes(),
        "checked-in atomic_xchg module differs from the Asem compiler output"
    );
}

#[test]
fn xchg_atomic_route_matches_the_handwritten_micro_op_ground_truth() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/atomic_xchg.asem"))
        .expect("read atomic_xchg.asem");
    let unit = archsem_lang::compile_with_loader(
        "atomic_xchg.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "atomic_xchg.asem",
            &root.join("semantics/x86/atomic_xchg.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("atomic_xchg.asem must compile and verify:\n{}", d.render()));
    assert_eq!(unit.programs.len(), 1);

    let program = unit
        .programs
        .iter()
        .find(|program| program.route == "XCHG")
        .expect("XCHG route is present");
    assert_eq!(program.route_kind, RouteKind::Atomic);
    assert_eq!(program.program.slot_count(), 3);
    assert_eq!(program.program.ops().len(), 5);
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
            op,
            addr: 0,
            val: 1,
            w: ImmExprRef::DstWidth,
            event,
        } => {
            assert_eq!(op, AtomicOp::Xchg);
            assert_eq!(event.memory_operand, 0);
            assert!(matches!(
                event.ordering,
                MemoryOrderingSource::Explicit(MemoryOrdering::SequentiallyConsistent)
            ));
            assert_eq!(event.access.unit, AtomicUnit::Access);
            assert_eq!(event.access.scope, AtomicScope::System);
            assert_eq!(event.access.domain, AtomicDomain::FullSystem);
            assert_eq!(
                event.access.interleaving,
                AtomicInterleaving::EventIndivisible
            );
            assert_eq!(event.access.group, None);
            assert_eq!(event.reservation, ReservationAction::None);
        }
        other => panic!("unexpected XCHG atomic slot: {other:?}"),
    }
    assert!(matches!(
        program.program.ops()[3],
        MicroOpRef::WriteOp { op: 1, src: 2 }
    ));
    assert!(matches!(
        program.program.ops()[4],
        MicroOpRef::Return(EffectSpecRef::FallThrough)
    ));
    let expected = handwritten_xchg();
    assert_eq!(
        format!("{}", display_sem_program(&program.program.as_program())),
        format!("{}", display_sem_program(&SemProgramRef::new(3, &expected)))
    );
}
