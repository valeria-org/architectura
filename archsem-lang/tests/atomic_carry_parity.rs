//! Exact parity for the x86 locked ADC/SBB memory forms.
//!
//! The expected streams below are the checked-in handwritten `ATOMIC_ADC` and
//! `ATOMIC_SBB` programs in `archsem-x86/src/programs.rs`.  These tests pin the
//! carry-inclusive atomic value, returned-old-value reconstruction, operand
//! slots, route kind, and x86 atomic event contract.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{AtomicEventSpec, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{
    AtomicAccess, AtomicDomain, AtomicInterleaving, AtomicOp, AtomicScope, AtomicUnit, BinOp, Flag,
    MemoryOrdering, MemoryOrderingSource, ReservationAction,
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

fn expected_carry(op: AtomicOp) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::ReadFlag {
            dst: 1,
            flag: Flag::Carry,
        },
        MicroOpRef::Zext {
            dst: 2,
            a: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::Add,
            a: 0,
            b: 2,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::EffAddr { dst: 4, op: 0 },
        MicroOpRef::AtomicRmw {
            dst: 5,
            op,
            addr: 4,
            val: 3,
            w: ImmExprRef::DstWidth,
            event: X86_ATOMIC_EVENT,
        },
        MicroOpRef::BinOpEntry {
            dst: 6,
            a: 5,
            b: 0,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::BinOpEntry {
            dst: 6,
            a: 6,
            b: 2,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::EmitFlagsEntry {
            result: 6,
            a: 5,
            b: 0,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(7, &ops)))
}

fn assert_event(event: &AtomicEventSpec, route: &str) {
    assert_eq!(event.memory_operand, 0, "{route} event memory operand");
    assert!(matches!(
        event.ordering,
        MemoryOrderingSource::Explicit(MemoryOrdering::SequentiallyConsistent)
    ));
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

#[test]
fn atomic_carry_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/atomic_carry.asem"))
        .expect("read atomic_carry.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/atomic_carry_programs.rs"))
            .expect("read atomic_carry_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "atomic_carry.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "atomic_carry.asem",
            &root.join("semantics/x86/atomic_carry.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("atomic_carry.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated).as_bytes(),
        module_body(&checked_in).as_bytes(),
        "checked-in atomic_carry module differs from the Asem compiler output"
    );
}

#[test]
fn atomic_carry_routes_match_handwritten_streams_and_event_contract() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/atomic_carry.asem"))
        .expect("read atomic_carry.asem");
    let unit = archsem_lang::compile_with_loader(
        "atomic_carry.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "atomic_carry.asem",
            &root.join("semantics/x86/atomic_carry.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("atomic_carry.asem must compile and verify:\n{}", d.render()));

    let expected = [("ADC", AtomicOp::Add), ("SBB", AtomicOp::Sub)];
    assert_eq!(unit.programs.len(), expected.len());

    for (route, op) in expected {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} atomic route is present"));
        assert_eq!(program.route_kind, RouteKind::Atomic, "{route} route kind");
        assert_eq!(program.program.slot_count(), 7, "{route} slot count");
        match program.program.ops()[5] {
            MicroOpRef::AtomicRmw {
                dst,
                op: actual_op,
                addr,
                val,
                w: ImmExprRef::DstWidth,
                event,
            } => {
                assert_eq!(dst, 5, "{route} atomic destination slot");
                assert_eq!(actual_op, op, "{route} atomic operator");
                assert_eq!(addr, 4, "{route} atomic address slot");
                assert_eq!(val, 3, "{route} atomic value slot");
                assert_event(&event, route);
            }
            other => panic!("{route} has unexpected atomic slot: {other:?}"),
        }
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_carry(op),
            "{route} is not the exact handwritten ADC/SBB stream"
        );
    }
}
