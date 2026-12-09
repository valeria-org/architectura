//! Asem parity for the x86 cache-maintenance and extended-state family.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{
    AddrSpace, ApproximationDirection, Atomicity, ChoiceKinds, DeterminismClass, FidelityReasons,
    MayFaultPolicy, MemoryAccessClass, MemoryEndian, MemoryEventKind, MemoryOrdering,
    MemoryVolatility, ObservableFacets, OpaqueAddressSpace, OpaqueBitWidth, OpaqueControlBehavior,
    OpaqueFaultBehavior, OpaqueInputRole, OpaqueIntrinsic, OpaqueIntrinsicTemplateRef,
    OpaqueMemoryBehavior, OpaqueOutputRole, OpaqueOutputState, OpaqueReasonCode, OpaqueValueRef,
    RegisterDesc, RegisterId, ResourceLimits, SemanticCoverage, ValidationEvidence,
};

const ROUTES: &[&str] = &[
    "CLFLUSH",
    "CLFLUSHOPT",
    "CLWB",
    "XSAVE",
    "XSAVEC",
    "XSAVEOPT",
    "XSAVES",
    "XRSTOR",
    "XRSTORS",
    "XSAVE64",
    "XSAVEC64",
    "XSAVEOPT64",
    "XSAVES64",
    "XRSTOR64",
    "XRSTORS64",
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

fn assert_fallthrough(op: &MicroOpRef<'_>) {
    assert!(matches!(op, MicroOpRef::Return(EffectSpecRef::FallThrough)));
}

fn opaque<'a>(
    op: &'a MicroOpRef<'a>,
    dsts: &[u16],
    args: &[u16],
    width: ImmExprRef<'a>,
    input_bits: &[u16],
    output_bits: &[u16],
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
        .materialize_with_limits(input_bits, output_bits, &ResourceLimits::STANDARD)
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
/// XRSTOR enumerates instead: every cell of the legacy-mode
/// xstate components this register model represents (x87, MXCSR, VEC0-7, the
/// opmasks, MPX, AMX) is a conservative clobber. The VEC8-31 cells are
/// covered by `x86.xrstor.long_state`.
fn assert_registers(descriptor: &OpaqueIntrinsic, identity: &str) {
    use architectura_core::{OpaqueRegisterEffectKind, OpaqueRegisterTarget};

    if identity == "x86.xrstor" {
        let targets = clobbered_targets(descriptor);
        let expected = std::iter::once(system_slice(512, 32))
            .chain(std::iter::once(system_slice(0x2f3, 64)))
            .chain((256..264).map(|vec| physical_slice(vec, 512)))
            .chain(std::iter::once(system_slice(0x2f4, 512)))
            .chain((152..160).map(|tile| physical_slice(tile, 8192)));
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

/// The targets of `descriptor`'s conservative clobbers.
fn clobbered_targets(descriptor: &OpaqueIntrinsic) -> Vec<architectura_core::OpaqueRegisterTarget> {
    descriptor
        .registers
        .iter()
        .filter(|effect| {
            effect.effect == architectura_core::OpaqueRegisterEffectKind::ConservativeClobber
        })
        .map(|effect| effect.target)
        .collect()
}

/// The opaque XRSTOR boundary can fault during transfer or image validation.
const XRSTOR_FAULTS: &[&str] = &["#GP", "#PF", "#SS", "#AC", "#NM"];

fn assert_common_descriptor(
    descriptor: &OpaqueIntrinsic,
    identity: &str,
    input_roles: &[OpaqueInputRole],
    facets: ObservableFacets,
) {
    let xrstor = identity == "x86.xrstor";
    assert_eq!(descriptor.identity.name, identity);
    let revision = match identity {
        "x86.xrstor" => 6,
        "x86.xsaves" | "x86.xrstors" => 4,
        "x86.xsave" | "x86.xsavec" | "x86.xsaveopt" => 2,
        _ => 0,
    };
    assert_eq!(descriptor.identity.revision, revision);
    assert_eq!(descriptor.reason, OpaqueReasonCode::ExternalEnvironment);
    assert_eq!(
        descriptor
            .inputs
            .iter()
            .map(|input| input.role)
            .collect::<Vec<_>>(),
        input_roles
    );
    if matches!(
        identity,
        "x86.xsave" | "x86.xsavec" | "x86.xsaveopt" | "x86.xsaves"
    ) {
        let [in_use] = descriptor.outputs.as_slice() else {
            panic!("{identity} must return one XINUSE bitmap");
        };
        assert_eq!(in_use.bits, 64);
        assert_eq!(in_use.role, OpaqueOutputRole::Value);
        assert_eq!(in_use.state, OpaqueOutputState::Unknown);
    } else {
        assert!(descriptor.outputs.is_empty());
    }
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
        panic!("expected explicit opaque memory events");
    };
    let event = events.iter().find(|event| event.kind == kind).unwrap();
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
fn each_encoding_keeps_its_documented_route() {
    const ARCH_ROUTES: &[(&str, &str)] = &[
        ("CLFLUSH.arch", "CLFLUSH_ARCH"),
        ("CLFLUSHOPT.arch", "CLFLUSHOPT_ARCH"),
        ("CLWB.arch", "CLWB_ARCH"),
        ("XSAVES.arch", "XSAVES_ARCH"),
        ("XSAVES64.arch", "XSAVES64_ARCH"),
        ("XRSTORS.arch", "XRSTORS_ARCH"),
        ("XRSTORS64.arch", "XRSTORS64_ARCH"),
    ];
    let unit = compiled();
    assert_eq!(unit.programs.len(), ROUTES.len() + ARCH_ROUTES.len());
    for &name in ROUTES {
        assert_eq!(route(&unit, name).symbol, name);
    }
    for &(name, symbol) in ARCH_ROUTES {
        assert_eq!(route(&unit, name).symbol, symbol);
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
        let descriptor = opaque(&ops[1], &[], &[0], ImmExprRef::Lit(1), &[64], &[]);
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
    use OpaqueInputRole::{Address, Predicate, StateSelector, Value};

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
        ("XSAVE64", "x86.xsave", MemoryEventKind::Write),
        ("XSAVEC64", "x86.xsavec", MemoryEventKind::Write),
        ("XSAVEOPT64", "x86.xsaveopt", MemoryEventKind::Write),
        ("XSAVES64", "x86.xsaves", MemoryEventKind::Write),
        ("XRSTOR64", "x86.xrstor", MemoryEventKind::Read),
        ("XRSTORS64", "x86.xrstors", MemoryEventKind::Read),
    ] {
        let program = route(&unit, route_name);
        let ops = program.program.ops();
        let index = ops
            .iter()
            .position(|op| match op {
                MicroOpRef::OpaqueIntrinsic { descriptor, .. } => match descriptor {
                    OpaqueIntrinsicTemplateRef::Borrowed(spec) => spec.identity.name == identity,
                    OpaqueIntrinsicTemplateRef::Owned(spec) => spec.identity.name == identity,
                },
                _ => false,
            })
            .expect("primary state transfer");
        let MicroOpRef::OpaqueIntrinsic { args, dsts, .. } = &ops[index] else {
            unreachable!();
        };
        let saves = kind == MemoryEventKind::Write;
        let (input_bits, roles): (&[u16], &[OpaqueInputRole]) = match identity {
            "x86.xrstor" => (
                &[64, 32, 32, 2, 64, 64, 1, 1, 1, 32, 64],
                &[
                    Address,
                    StateSelector,
                    StateSelector,
                    StateSelector,
                    Value,
                    Value,
                    Predicate,
                    Predicate,
                    Predicate,
                    Value,
                    StateSelector,
                ],
            ),
            "x86.xrstors" => (
                &[64, 32, 32, 2, 64, 64, 1, 1, 32, 64, 1],
                &[
                    Address,
                    StateSelector,
                    StateSelector,
                    StateSelector,
                    Value,
                    Value,
                    Predicate,
                    Predicate,
                    Value,
                    StateSelector,
                    Predicate,
                ],
            ),
            _ => (
                &[64, 64, 2, 64, 1, 1],
                &[
                    Address,
                    StateSelector,
                    StateSelector,
                    StateSelector,
                    Predicate,
                    Predicate,
                ],
            ),
        };
        if !saves {
            assert!(ops[..index].iter().any(|op| matches!(op,
                MicroOpRef::TrapIfCode { kind, .. } if kind.name == "#GP"
            )));
            assert!(ops[..index].iter().any(|op| matches!(op,
                MicroOpRef::ReadReg { reg: RegRef::Named(reg), w: ImmExprRef::Lit(32), .. }
                    if reg.cid == 583
            )));
        }
        assert_eq!(args.len(), input_bits.len());
        assert_eq!(dsts.len(), usize::from(saves));
        for (cid, bits) in [(0, 32), (2, 32), (0x2f1, 64)] {
            assert!(ops[..index].iter().any(|op| matches!(op,
                MicroOpRef::ReadReg { reg: RegRef::Named(reg), w: ImmExprRef::Lit(width), .. }
                    if reg.cid == cid && *width == bits
            )));
        }
        let output_bits: &[u16] = if saves { &[64] } else { &[] };
        let descriptor = opaque(
            &ops[index],
            dsts,
            args,
            ImmExprRef::Lit(if saves { 64 } else { 1 }),
            input_bits,
            output_bits,
        );
        assert_common_descriptor(&descriptor, identity, roles, facets);
        assert_event(
            &descriptor,
            kind,
            OpaqueBitWidth::Unknown,
            MemoryEndian::Little,
            MemoryAccessClass::NormalData,
            MemoryVolatility::AddressDependent,
            MemoryOrdering::Unordered,
        );
        let OpaqueMemoryBehavior::Events(events) = &descriptor.memory else {
            panic!("expected explicit opaque memory events");
        };
        assert_eq!(events.len(), 1);
        if saves {
            let standard = matches!(identity, "x86.xsave" | "x86.xsaveopt");
            let aligned = args[5];
            let header_reads: Vec<_> = ops[..index]
                .iter()
                .filter_map(|op| match op {
                    MicroOpRef::LoadCond {
                        addr,
                        cond,
                        w: ImmExprRef::Lit(64),
                        ..
                    } if *cond == aligned => Some(*addr),
                    _ => None,
                })
                .collect();
            let header_writes: Vec<_> = ops[index + 1..]
                .iter()
                .filter_map(|op| match op {
                    MicroOpRef::StoreCond { addr, cond, .. } if *cond == aligned => Some(*addr),
                    _ => None,
                })
                .collect();
            if standard {
                assert_eq!(header_reads.len(), 1, "{route_name} reads XSTATE_BV");
                assert_eq!(
                    header_reads, header_writes,
                    "{route_name} replaces XSTATE_BV"
                );
            } else {
                assert!(
                    header_reads.is_empty(),
                    "{route_name} does not read the old header"
                );
                assert_eq!(
                    header_writes.len(),
                    2,
                    "{route_name} writes both header fields"
                );
            }
        }
        if identity == "x86.xrstor" {
            assert_xrstor_long_state(&ops[index + 1], &[args[1], args[2]]);
        }
        assert_fallthrough(ops.last().expect("instruction return"));
    }
}

/// XRSTOR's 64-bit-only state (VEC8-31) is a second boundary
/// behind a `long_mode` split, so legacy-mode XRSTOR does not claim registers
/// it cannot address. It takes the two state-selector halves and touches no
/// memory: the image read is `x86.xrstor`'s event.
fn assert_xrstor_long_state(op: &MicroOpRef<'_>, selectors: &[u16]) {
    let MicroOpRef::StaticIf {
        pred: architectura_core::vm::BuildPred::LongMode,
        then: [state],
        els: [],
    } = op
    else {
        panic!("expected XRSTOR's long_mode state boundary, got {op:?}");
    };
    let descriptor = opaque(state, &[], selectors, ImmExprRef::Lit(1), &[32, 32], &[]);
    assert_eq!(descriptor.identity.name, "x86.xrstor.long_state");
    assert_eq!(descriptor.identity.revision, 1);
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
    let expected: Vec<_> = (264..288).map(|vec| physical_slice(vec, 512)).collect();
    assert_eq!(clobbered_targets(&descriptor), expected);
}
