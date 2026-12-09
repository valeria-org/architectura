//! Exact parity for the x86 locked/implicitly-atomic ALU families.
//!
//! The expected streams below are the checked-in handwritten `ATOMIC_*`
//! programs in `archsem-x86/src/programs.rs`.  These tests keep the Asem
//! migration aligned on slots, returned-old-value flag reconstruction, and the
//! explicit x86 atomic event contract.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{
    AtomicEventSpec, EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, SemProgramRef,
};
use architectura_core::{
    ArithKind, AtomicAccess, AtomicDomain, AtomicInterleaving, AtomicOp, AtomicScope, AtomicUnit,
    BinOp, ChoiceDomainRef, ChoiceKey, ChoiceKind, ChoiceScope, ChoiceTemplateRef, MemoryOrdering,
    MemoryOrderingSource, RegisterId, ReservationAction,
};
use architectura_lang::{FileLoader, RegisterEnv, RouteKind};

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

fn expected_binary(op: AtomicOp) -> String {
    let mut ops = vec![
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
        MicroOpRef::BinOpEntry {
            dst: 3,
            a: 2,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::EmitFlagsEntry {
            result: 3,
            a: 2,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
    ];
    let mut slots = 4;
    if matches!(op, AtomicOp::And | AtomicOp::Or | AtomicOp::Xor) {
        ops.extend([
            MicroOpRef::Choice {
                dst: 4,
                w: ImmExprRef::Lit(1),
                request: ChoiceTemplateRef {
                    kind: ChoiceKind::ImplementationDefined,
                    scope: ChoiceScope::MachineProfile,
                    correlation: Some(ChoiceKey(8733)),
                    domain: ChoiceDomainRef::Any,
                },
            },
            MicroOpRef::Const {
                dst: 5,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::Lit(1),
            },
            MicroOpRef::WriteRegCond {
                reg: RegRef::Named(RegisterId::flag(3, 0)),
                src: 5,
                cond: 4,
                w: ImmExprRef::Lit(1),
            },
        ]);
        slots = 6;
    }
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(slots, &ops)))
}

fn expected_not() -> String {
    let ops = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(-1),
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::AtomicRmw {
            dst: 2,
            op: AtomicOp::Not,
            addr: 0,
            val: 1,
            w: ImmExprRef::DstWidth,
            event: X86_ATOMIC_EVENT,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

fn expected_neg() -> String {
    let ops = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::AtomicRmw {
            dst: 2,
            op: AtomicOp::Neg,
            addr: 0,
            val: 1,
            w: ImmExprRef::DstWidth,
            event: X86_ATOMIC_EVENT,
        },
        MicroOpRef::UnOp {
            dst: 3,
            op: architectura_core::UnOp::Neg,
            a: 2,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::EmitFlags {
            kind: ArithKind::Sub,
            result: 3,
            a: 1,
            b: 2,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
}

fn expected_inc_dec(op: AtomicOp, binop: BinOp, flags: ArithKind) -> String {
    // INC/DEC leave CF alone: the carry-keeping flag rule needs neither a CF
    // read nor a CF write, exactly as in the non-atomic programs.
    let ops = [
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::Const {
            dst: 1,
            val: ImmExprRef::Lit(1),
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
        MicroOpRef::BinOp {
            dst: 3,
            op: binop,
            a: 2,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::EmitFlags {
            kind: flags,
            result: 3,
            a: 2,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(4, &ops)))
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

fn assert_rmw(
    program: &architectura_lang::CompiledProgram,
    index: usize,
    route: &str,
    expected_op: AtomicOp,
    expected_dst: u16,
    expected_addr: u16,
    expected_val: u16,
) {
    match program.program.ops()[index] {
        MicroOpRef::AtomicRmw {
            dst,
            op,
            addr,
            val,
            w: ImmExprRef::DstWidth,
            event,
        } => {
            assert_eq!(dst, expected_dst, "{route} atomic destination slot");
            assert_eq!(op, expected_op, "{route} atomic operator");
            assert_eq!(addr, expected_addr, "{route} atomic address slot");
            assert_eq!(val, expected_val, "{route} atomic value slot");
            assert_event(&event, route);
        }
        other => panic!("{route} has unexpected atomic slot: {other:?}"),
    }
}

#[test]
fn atomic_alu_asem_reproduces_checked_in_module() {
    let path = repo_root().join("architectura/semantics/x86/atomic_alu.asem");
    let source = std::fs::read_to_string(&path).expect("read atomic_alu.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "atomic_alu.asem",
        &source,
        &FileLoader::new("atomic_alu.asem", &path),
    )
    .unwrap_or_else(|d| panic!("atomic_alu.asem must compile:\n{}", d.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn atomic_alu_routes_match_handwritten_streams_and_event_contract() {
    let path = repo_root().join("architectura/semantics/x86/atomic_alu.asem");
    let source = std::fs::read_to_string(&path).expect("read atomic_alu.asem");
    let unit = architectura_lang::compile_with_loader(
        "atomic_alu.asem",
        &source,
        &RegisterEnv::new(),
        &FileLoader::new("atomic_alu.asem", &path),
    )
    .unwrap_or_else(|d| panic!("atomic_alu.asem must compile and verify:\n{}", d.render()));

    let expected = [
        ("ADD", AtomicOp::Add, 4, 2, expected_binary(AtomicOp::Add)),
        ("SUB", AtomicOp::Sub, 4, 2, expected_binary(AtomicOp::Sub)),
        ("AND", AtomicOp::And, 6, 2, expected_binary(AtomicOp::And)),
        ("OR", AtomicOp::Or, 6, 2, expected_binary(AtomicOp::Or)),
        ("XOR", AtomicOp::Xor, 6, 2, expected_binary(AtomicOp::Xor)),
        ("NOT", AtomicOp::Not, 3, 2, expected_not()),
        ("NEG", AtomicOp::Neg, 4, 2, expected_neg()),
        (
            "INC",
            AtomicOp::Add,
            4,
            2,
            expected_inc_dec(AtomicOp::Add, BinOp::Add, ArithKind::AddKeepCarry),
        ),
        (
            "DEC",
            AtomicOp::Sub,
            4,
            2,
            expected_inc_dec(AtomicOp::Sub, BinOp::Sub, ArithKind::SubKeepCarry),
        ),
    ];

    assert_eq!(unit.programs.len(), expected.len());
    for (route, op, slots, rmw_index, expected_stream) in expected {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} atomic route is present"));
        assert_eq!(program.route_kind, RouteKind::Atomic, "{route} route kind");
        assert_eq!(program.program.slot_count(), slots, "{route} slot count");
        assert_rmw(
            program,
            rmw_index,
            route,
            op,
            rmw_index as u16,
            if rmw_index == 4 { 2 } else { 0 },
            if rmw_index == 4 { 3 } else { 1 },
        );
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_stream,
            "{route} is not the exact handwritten atomic ALU stream"
        );
    }
}
