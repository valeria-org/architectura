//! Asem parity for the x86 cache-maintenance and extended-state family.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{
    AddrSpace, ApproximationDirection, Atomicity, ChoiceKinds, DeterminismClass, FidelityReasons,
    MayFaultPolicy, MemoryAccessClass, MemoryEndian, MemoryEventKind, MemoryOrdering,
    MemoryVolatility, ObservableFacets, OpaqueAddressSpace, OpaqueBitWidth, OpaqueControlBehavior,
    OpaqueFaultBehavior, OpaqueIntrinsic, OpaqueMemoryBehavior, OpaqueReasonCode, OpaqueValueRef,
    RegisterDesc, RegisterId, ResourceLimits, SemanticCoverage, ValidationEvidence,
};

const CANONICAL_ROUTES: &[&str] = &[
    "CLFLUSH",
    "CLFLUSHOPT",
    "CLWB",
    "XSAVE",
    "XSAVEC",
    "XSAVEOPT",
    "XSAVES",
    "XRSTOR",
    "XRSTORS",
];

// These are resolver aliases, not Asem routes. The x86 resolver maps each
// spelling to the canonical program named here and therefore preserves the
// canonical opaque identities x86.xsave, x86.xrstor, and so on.
const RESOLVER_ALIASES: &[(&str, &str)] = &[
    ("XSAVE64", "XSAVE"),
    ("XSAVEC64", "XSAVEC"),
    ("XSAVEOPT64", "XSAVEOPT"),
    ("XSAVES64", "XSAVES"),
    ("XRSTOR64", "XRSTOR"),
    ("XRSTORS64", "XRSTORS"),
];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/system_memory.asem"))
        .expect("read system_memory.asem")
}

fn compiled() -> architectura_lang::CompiledUnit {
    let source = source();
    architectura_lang::compile_with_loader(
        "system_memory.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "system_memory.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/x86/system_memory.asem"
            )),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("system_memory.asem must compile:\n{}", diagnostics.render())
    })
}

fn route<'a>(
    unit: &'a architectura_lang::CompiledUnit,
    name: &str,
) -> &'a architectura_lang::CompiledProgram {
    unit.programs
        .iter()
        .find(|program| program.route == name)
        .unwrap_or_else(|| panic!("{name} route is present"))
}

fn assert_width(width: &ImmExprRef<'_>, expected: ImmExprRef<'_>) {
    assert_eq!(format!("{width:?}"), format!("{expected:?}"));
}

fn assert_read_reg(op: &MicroOpRef<'_>, dst: u16, cid: u32) {
    let MicroOpRef::ReadReg {
        dst: actual_dst,
        reg,
        w,
    } = op
    else {
        panic!("expected a register read, got {op:?}");
    };
    let RegRef::Named(register) = reg else {
        panic!("expected a named physical register, got {reg:?}");
    };
    assert_eq!(*actual_dst, dst);
    assert_eq!(register.cid, cid);
    assert_width(w, ImmExprRef::Lit(32));
}

fn assert_fallthrough(op: &MicroOpRef<'_>) {
    assert!(matches!(op, MicroOpRef::Return(EffectSpecRef::FallThrough)));
}

fn opaque<'a>(
    op: &'a MicroOpRef<'a>,
    dsts: &[u16],
    args: &[u16],
    width: ImmExprRef<'a>,
    input_bits: &[u16],
) -> OpaqueIntrinsic {
    let MicroOpRef::OpaqueIntrinsic {
        dsts: actual_dsts,
        args: actual_args,
        w,
        descriptor,
    } = op
    else {
        panic!("expected an opaque intrinsic, got {op:?}");
    };
    assert_eq!(*actual_dsts, dsts);
    assert_eq!(*actual_args, args);
    assert_width(w, width);
    descriptor
        .materialize_with_limits(input_bits, &[], &ResourceLimits::STANDARD)
        .expect("opaque descriptor must validate")
}

/// The register contract, split by what the instruction actually touches.
///
/// An empty `registers` list means *absent*, not unknown: the aggregate targets
/// `all_registers` / `all_architectural_state` are the only way to say "this
/// touches registers I am not enumerating". So the state-save family cannot use
/// an empty list — `xrstor.pdf` restores "the state components ... (x87 FPU,
/// MMX, XMM, MXCSR, ...)" from memory.
/// With no effect declared, `derive_preserved` reports MXCSR and XMM0-15
/// preserved *across a restore*, and nothing reads MXCSR across a save, so a
/// liveness pass may delete an LDMXCSR that determines bytes 24-27 of the image.
/// That is strictly weaker than the `Pattern::Opaque` fallback these programs
/// superseded, which pushes AllArchitecturalState/ConservativeClobber.
///
/// The cache-maintenance ops genuinely touch no register, so they keep the empty
/// list.
///
/// XRSTOR (revision 1) enumerates instead: every cell of the legacy-mode
/// xstate components this register model represents (x87, MXCSR, VEC0-7, the
/// opmasks, CET) is a conservative clobber, so a restore no longer claims GPRs,
/// segment state, control registers or flags. The VEC8-31 and AMX tile cells
/// that only exist in 64-bit mode are `x86.xrstor.long_state`'s.
fn assert_registers(descriptor: &OpaqueIntrinsic, identity: &str) {
    use architectura_core::{OpaqueRegisterEffectKind, OpaqueRegisterTarget};

    if identity == "x86.xrstor" {
        let targets = clobbered_targets(descriptor);
        let expected = std::iter::once(system_slice(512, 32))
            .chain((256..264).map(|vec| physical_slice(vec, 512)));
        for target in expected {
            assert!(
                targets.contains(&target),
                "{identity} must clobber {target:?}"
            );
        }
        assert!(
            targets.iter().all(|target| {
                matches!(target, OpaqueRegisterTarget::Slice(desc)
                    if !(0..16).any(|gpr| desc.id == RegisterId::physical(gpr, 0)))
            }),
            "{identity} names its xstate cells, never an aggregate or a GPR: {targets:?}"
        );
        return;
    }
    let restores = identity == "x86.xrstors";
    let saves = matches!(
        identity,
        "x86.xsave" | "x86.xsavec" | "x86.xsaveopt" | "x86.xsaves"
    );
    if !restores && !saves {
        assert!(
            descriptor.registers.is_empty(),
            "{identity} touches no register state"
        );
        return;
    }
    let expected = if restores {
        OpaqueRegisterEffectKind::ConservativeClobber
    } else {
        OpaqueRegisterEffectKind::Read
    };
    assert!(
        descriptor.registers.iter().any(|effect| {
            matches!(effect.target, OpaqueRegisterTarget::AllRegisters)
                && effect.effect == expected
        }),
        "{identity} moves the x87/MMX/XMM banks and MXCSR, so it must declare an          aggregate {expected:?} rather than an empty (== absent) register list"
    );
}

fn physical_slice(cid: u32, bits: u16) -> architectura_core::OpaqueRegisterTarget {
    architectura_core::OpaqueRegisterTarget::Slice(RegisterDesc {
        id: RegisterId::physical(cid, 0),
        bits,
    })
}

fn system_slice(cid: u32, bits: u16) -> architectura_core::OpaqueRegisterTarget {
    architectura_core::OpaqueRegisterTarget::Slice(RegisterDesc {
        id: RegisterId::system(cid, 0),
        bits,
    })
}

/// The targets of `descriptor`'s register effects, each a conservative clobber.
fn clobbered_targets(descriptor: &OpaqueIntrinsic) -> Vec<architectura_core::OpaqueRegisterTarget> {
    descriptor
        .registers
        .iter()
        .inspect(|effect| {
            assert_eq!(
                effect.effect,
                architectura_core::OpaqueRegisterEffectKind::ConservativeClobber
            );
        })
        .map(|effect| effect.target)
        .collect()
}

/// XRSTOR's contract changed after release (revision 1): besides enumerating
/// its register cells it names the SDM's XRSTOR exceptions instead of
/// `faults: unknown`.
const XRSTOR_FAULTS: &[&str] = &["#GP", "#PF", "#SS", "#NM", "#UD"];

fn assert_common_descriptor(
    descriptor: &OpaqueIntrinsic,
    identity: &str,
    input_roles: &[architectura_core::OpaqueInputRole],
    facets: ObservableFacets,
) {
    let xrstor = identity == "x86.xrstor";
    assert_eq!(descriptor.identity.name, identity);
    assert_eq!(descriptor.identity.revision, u32::from(xrstor));
    assert_eq!(descriptor.reason, OpaqueReasonCode::ExternalEnvironment);
    assert_eq!(
        descriptor
            .inputs
            .iter()
            .map(|input| input.role)
            .collect::<Vec<_>>(),
        input_roles
    );
    assert!(descriptor.outputs.is_empty());
    assert_registers(descriptor, identity);
    assert!(descriptor.volatile);
    match &descriptor.faults {
        OpaqueFaultBehavior::May(faults) if xrstor => {
            let names: Vec<&str> = faults
                .iter()
                .map(|fault| fault.kind.name.as_str())
                .collect();
            assert_eq!(names, XRSTOR_FAULTS, "{identity} faults");
            assert!(faults.iter().all(|fault| fault.condition.is_none()));
        }
        OpaqueFaultBehavior::Unknown if !xrstor => {}
        other => panic!("{identity} has unexpected fault behavior {other:?}"),
    }
    assert_eq!(descriptor.control, OpaqueControlBehavior::FallThrough);
    assert_eq!(
        descriptor.fidelity.coverage,
        SemanticCoverage::OpaqueDataflow
    );
    assert_eq!(descriptor.fidelity.determinism, DeterminismClass::Unknown);
    assert_eq!(descriptor.fidelity.choice_kinds, ChoiceKinds::NONE);
    assert_eq!(descriptor.fidelity.facets, facets);
    assert_eq!(
        descriptor.fidelity.approximation,
        ApproximationDirection::Unknown
    );
    assert_eq!(descriptor.fidelity.evidence, ValidationEvidence::NONE);
    assert_eq!(
        descriptor.fidelity.reasons,
        FidelityReasons::OPAQUE_PRIMITIVE
            .union(FidelityReasons::MISSING_ARCHITECTURAL_STATE)
            .union(FidelityReasons::MISSING_FAULT_DETAIL)
    );
}

fn assert_event(
    descriptor: &OpaqueIntrinsic,
    kind: MemoryEventKind,
    data_width: OpaqueBitWidth,
    endian: MemoryEndian,
    class: MemoryAccessClass,
    volatility: MemoryVolatility,
    ordering: MemoryOrdering,
) {
    let OpaqueMemoryBehavior::Events(events) = &descriptor.memory else {
        panic!("expected one explicit opaque memory event");
    };
    assert_eq!(events.len(), 1);
    let event = &events[0];
    assert_eq!(event.kind, kind);
    assert_eq!(event.address, Some(OpaqueValueRef::Input(0)));
    assert!(event.data.is_empty());
    assert_eq!(event.result, None);
    assert_eq!(
        event.address_space,
        OpaqueAddressSpace::Exact(AddrSpace::Data)
    );
    assert_eq!(event.address_width, OpaqueBitWidth::Unknown);
    assert_eq!(event.data_width, data_width);
    assert_eq!(event.endian, endian);
    assert_eq!(event.class, class);
    assert_eq!(event.volatility, volatility);
    assert_eq!(event.ordering, ordering);
    assert_eq!(event.atomicity, Atomicity::NonAtomic);
    assert_eq!(event.may_fault, MayFaultPolicy::MayFault);
}

#[test]
fn system_memory_asem_reproduces_checked_in_generated_module() {
    let source = source();
    let generated = architectura_lang::compile_to_rust_with_loader(
        "system_memory.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "system_memory.asem",
            &repo_root().join("architectura/semantics/x86/system_memory.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("system_memory.asem must emit:\n{}", diagnostics.render())
    });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn resolver_aliases_share_only_their_documented_canonical_programs() {
    let unit = compiled();
    assert_eq!(unit.programs.len(), CANONICAL_ROUTES.len());
    for &name in CANONICAL_ROUTES {
        assert_eq!(route(&unit, name).symbol, name);
    }
    for &(alias, canonical) in RESOLVER_ALIASES {
        assert!(
            unit.programs
                .iter()
                .any(|program| program.route == canonical),
            "{alias} must resolve to canonical route {canonical}"
        );
        assert!(
            unit.programs.iter().all(|program| program.route != alias),
            "{alias} must not become a second Asem route"
        );
    }
}

#[test]
fn cache_maintenance_streams_preserve_structured_memory_events() {
    let unit = compiled();
    let facets = ObservableFacets::EXTERNAL
        .union(ObservableFacets::ORDERING)
        .union(ObservableFacets::MEMORY)
        .union(ObservableFacets::FAULTS);

    for &(route_name, identity) in &[
        ("CLFLUSH", "x86.clflush"),
        ("CLFLUSHOPT", "x86.clflushopt"),
        ("CLWB", "x86.clwb"),
    ] {
        let program = route(&unit, route_name);
        assert_eq!(program.program.slot_count(), 1);
        let ops = program.program.ops();
        assert!(matches!(ops[0], MicroOpRef::EffAddr { dst: 0, op: 0 }));
        let descriptor = opaque(&ops[1], &[], &[0], ImmExprRef::Lit(1), &[64]);
        assert_common_descriptor(
            &descriptor,
            identity,
            &[architectura_core::OpaqueInputRole::Address],
            facets,
        );
        assert_event(
            &descriptor,
            MemoryEventKind::CacheOrPrefetchVisible,
            OpaqueBitWidth::Unknown,
            MemoryEndian::Unknown,
            MemoryAccessClass::CacheMaintenance,
            MemoryVolatility::Volatile,
            MemoryOrdering::NotApplicable,
        );
        assert_fallthrough(&ops[2]);
    }
}

#[test]
fn extended_state_streams_preserve_mask_slots_and_event_shapes() {
    let unit = compiled();
    let facets = ObservableFacets::EXTERNAL
        .union(ObservableFacets::ORDERING)
        .union(ObservableFacets::MEMORY)
        .union(ObservableFacets::FAULTS)
        .union(ObservableFacets::REGISTERS);

    for &(route_name, identity, kind) in &[
        ("XSAVE", "x86.xsave", MemoryEventKind::Write),
        ("XSAVEC", "x86.xsavec", MemoryEventKind::Write),
        ("XSAVEOPT", "x86.xsaveopt", MemoryEventKind::Write),
        ("XSAVES", "x86.xsaves", MemoryEventKind::Write),
        ("XRSTOR", "x86.xrstor", MemoryEventKind::Read),
        ("XRSTORS", "x86.xrstors", MemoryEventKind::Read),
    ] {
        let program = route(&unit, route_name);
        assert_eq!(program.program.slot_count(), 3);
        let ops = program.program.ops();
        assert!(matches!(ops[0], MicroOpRef::EffAddr { dst: 0, op: 0 }));
        assert_read_reg(&ops[1], 1, 0);
        assert_read_reg(&ops[2], 2, 2);
        let descriptor = opaque(&ops[3], &[], &[0, 1, 2], ImmExprRef::Lit(1), &[64, 32, 32]);
        assert_common_descriptor(
            &descriptor,
            identity,
            &[
                architectura_core::OpaqueInputRole::Address,
                architectura_core::OpaqueInputRole::StateSelector,
                architectura_core::OpaqueInputRole::StateSelector,
            ],
            facets,
        );
        assert_event(
            &descriptor,
            kind,
            OpaqueBitWidth::Unknown,
            MemoryEndian::Little,
            MemoryAccessClass::NormalData,
            MemoryVolatility::AddressDependent,
            MemoryOrdering::Unordered,
        );
        let tail = if route_name == "XRSTOR" {
            assert_xrstor_long_state(&ops[4]);
            5
        } else {
            4
        };
        assert_fallthrough(&ops[tail]);
        assert_eq!(ops.len(), tail + 1, "{route_name} stream length");
    }
}

/// XRSTOR's 64-bit-only state (VEC8-31 and the AMX tiles) is a second boundary
/// behind a `long_mode` split, so legacy-mode XRSTOR does not claim registers
/// it cannot address. It takes the two state-selector halves and touches no
/// memory: the image read is `x86.xrstor`'s event.
fn assert_xrstor_long_state(op: &MicroOpRef<'_>) {
    let MicroOpRef::StaticIf {
        pred: architectura_core::vm::BuildPred::LongMode,
        then: [state],
        els: [],
    } = op
    else {
        panic!("expected XRSTOR's long_mode state boundary, got {op:?}");
    };
    let descriptor = opaque(state, &[], &[1, 2], ImmExprRef::Lit(1), &[32, 32]);
    assert_eq!(descriptor.identity.name, "x86.xrstor.long_state");
    assert_eq!(descriptor.identity.revision, 0);
    assert_eq!(
        descriptor
            .inputs
            .iter()
            .map(|input| input.role)
            .collect::<Vec<_>>(),
        [architectura_core::OpaqueInputRole::StateSelector; 2]
    );
    assert!(descriptor.outputs.is_empty());
    assert!(matches!(descriptor.memory, OpaqueMemoryBehavior::None));
    assert!(matches!(descriptor.faults, OpaqueFaultBehavior::None));
    assert_eq!(descriptor.control, OpaqueControlBehavior::FallThrough);
    assert!(descriptor.volatile);
    let expected: Vec<_> = (264..288)
        .map(|vec| physical_slice(vec, 512))
        .chain((152..160).map(|tile| physical_slice(tile, 8192)))
        .collect();
    assert_eq!(clobbered_targets(&descriptor), expected);
}
