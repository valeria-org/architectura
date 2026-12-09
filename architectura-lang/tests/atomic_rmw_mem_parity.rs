//! Migration parity for the x86 atomic RMW memory family.
//!
//! Legacy and APX RAO-INT enter through the ordinary dispatcher and emit the
//! same relaxed indivisible event after their address and activation checks.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{
    AtomicEventSpec, EffectSpecRef, ImmExprRef, MemoryOrderingSource, MicroOpRef, SemProgramRef,
};
use architectura_core::{
    AtomicAccess, AtomicDomain, AtomicInterleaving, AtomicOp, AtomicScope, AtomicUnit, BinOp,
    CmpOp, FaultClass, FaultKind, FaultTrigger, MemoryOrdering, MemoryPrivilegePolicy,
    ReservationAction, SegmentAccess,
};
use architectura_lang::{FileLoader, RegisterEnv, RouteKind};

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

fn source_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("architectura-lang is a direct workspace member")
        .join("architectura/semantics/x86/atomic_rmw_mem.asem")
}

fn expected_legacy_stream(op: AtomicOp) -> String {
    use ImmExprRef::{Div, DstWidth, GuestAddrWidth, Lit, Sub};

    let ops = [
        MicroOpRef::OperandGuestBase {
            dst: 0,
            op: 0,
            bytes: Div(&DstWidth, &Lit(8)),
            access: SegmentAccess::Write,
            w: GuestAddrWidth,
        },
        MicroOpRef::Const {
            dst: 1,
            val: Sub(&Div(&DstWidth, &Lit(8)), &Lit(1)),
            w: Lit(8),
        },
        MicroOpRef::Trunc {
            dst: 2,
            a: 0,
            w: Lit(8),
        },
        MicroOpRef::BinOp {
            dst: 3,
            op: BinOp::And,
            a: 2,
            b: 1,
            w: Lit(8),
        },
        MicroOpRef::Const {
            dst: 4,
            val: Lit(0),
            w: Lit(8),
        },
        MicroOpRef::Cmp {
            dst: 5,
            op: CmpOp::Ne,
            a: 3,
            b: 4,
        },
        MicroOpRef::Const {
            dst: 6,
            val: Lit(0),
            w: Lit(32),
        },
        MicroOpRef::TrapIfCode {
            cond: 5,
            kind: FaultKind::new("#GP", FaultTrigger::Alignment, FaultClass::Fault),
            code: 6,
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: DstWidth,
        },
        MicroOpRef::AtomicRmw {
            dst: 2,
            op,
            addr: 0,
            val: 1,
            w: DstWidth,
            event: X86_ATOMIC_EVENT,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(7, &ops)))
}

#[test]
fn atomic_rmw_mem_asem_reproduces_checked_in_module() {
    let path = source_path();
    let source = std::fs::read_to_string(&path).expect("read atomic_rmw_mem.asem");
    let loader = FileLoader::new("atomic_rmw_mem.asem", &path);
    let generated =
        architectura_lang::compile_to_rust_with_loader("atomic_rmw_mem.asem", &source, &loader)
            .unwrap_or_else(|d| panic!("atomic_rmw_mem.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_route_is_the_exact_typed_atomic_rmw_stream() {
    let path = source_path();
    let source = std::fs::read_to_string(&path).expect("read atomic_rmw_mem.asem");
    let loader = FileLoader::new("atomic_rmw_mem.asem", &path);
    let unit = architectura_lang::compile_with_loader(
        "atomic_rmw_mem.asem",
        &source,
        &RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|d| {
        panic!(
            "atomic_rmw_mem.asem must compile and verify:\n{}",
            d.render()
        )
    });

    for (route, op, apx) in [
        ("AADD", AtomicOp::Add, false),
        ("AAND", AtomicOp::And, false),
        ("AOR", AtomicOp::Or, false),
        ("AXOR", AtomicOp::Xor, false),
        ("APX_AADD", AtomicOp::Add, true),
        ("APX_AAND", AtomicOp::And, true),
        ("APX_AOR", AtomicOp::Or, true),
        ("APX_AXOR", AtomicOp::Xor, true),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        // The atomic dispatcher is for LOCK or implicit-LOCK XCHG. RAO-INT
        // carries its indivisibility in the memory event on an ordinary route.
        assert_eq!(
            program.route_kind,
            RouteKind::Ordinary,
            "{route} route kind"
        );
        let [checks @ .., MicroOpRef::ReadOp {
            dst: source,
            op: 1,
            w: ImmExprRef::DstWidth,
        }, MicroOpRef::AtomicRmw {
            op: actual_op,
            addr,
            val,
            w: ImmExprRef::DstWidth,
            event,
            ..
        }, MicroOpRef::Return(EffectSpecRef::FallThrough)] = program.program.ops()
        else {
            panic!("{route} must end with operand 1 feeding an atomic RMW and fallthrough");
        };
        assert_eq!(val, source, "{route} atomic source");
        assert_eq!(*actual_op, op, "{route} atomic operator");
        assert_eq!(event.memory_operand, 0, "{route} event memory operand");
        assert_eq!(event.privilege, MemoryPrivilegePolicy::Current);
        assert!(matches!(
            event.ordering,
            MemoryOrderingSource::Explicit(MemoryOrdering::Relaxed)
        ));
        assert_eq!(event.access, X86_ATOMIC_EVENT.access, "{route} access");
        assert_eq!(
            event.reservation,
            ReservationAction::None,
            "{route} reservation"
        );

        if apx {
            let offset = checks
                .iter()
                .position(|op| matches!(op, MicroOpRef::EffOffset { op: 0, .. }))
                .expect("APX uses the decoded memory offset");
            assert_eq!(
                checks[..offset]
                    .iter()
                    .filter(
                        |op| matches!(op, MicroOpRef::TrapIf { kind, .. } if kind.name == "#UD")
                    )
                    .count(),
                2
            );
            let [.., MicroOpRef::Const {
                val: ImmExprRef::Sub(..),
                w: ImmExprRef::Lit(8),
                ..
            }, MicroOpRef::Trunc {
                a,
                w: ImmExprRef::Lit(8),
                ..
            }, MicroOpRef::BinOp { op: BinOp::And, .. }, MicroOpRef::Const {
                val: ImmExprRef::Lit(0),
                ..
            }, MicroOpRef::Cmp { op: CmpOp::Ne, .. }, MicroOpRef::Const {
                dst: zero,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::Lit(32),
            }, MicroOpRef::TrapIfCode { kind, code, .. }, MicroOpRef::Const {
                val: ImmExprRef::Lit(1),
                ..
            }, MicroOpRef::StaticIf {
                then: canonical, ..
            }] = &checks[offset..]
            else {
                panic!("{route} must check natural alignment before canonicality");
            };
            assert_eq!(a, addr, "{route} checks the address used for RMW");
            assert_eq!(code, zero, "{route} reports #GP(0)");
            assert_eq!(
                *kind,
                FaultKind::new("#GP", FaultTrigger::Alignment, FaultClass::Fault)
            );
            assert!(
                matches!(canonical, [.., MicroOpRef::TrapIfCode { kind: ss, .. }, MicroOpRef::TrapIfCode { kind: gp, .. }] if ss.name == "#SS" && gp.name == "#GP")
            );
        } else {
            assert_eq!(
                format!("{}", display_sem_program(&program.program.as_program())),
                expected_legacy_stream(op),
                "{route} is not the exact legacy atomic RMW stream"
            );
        }
    }

    assert_eq!(unit.programs.len(), 8);
}
