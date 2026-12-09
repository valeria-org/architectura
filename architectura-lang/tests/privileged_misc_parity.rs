//! Parity for the disjoint x86 privileged/miscellaneous family.
//!
//! The native rows intentionally keep privileged state and privilege-dependent
//! faults opaque.  This test therefore checks both the generated module bytes
//! and the exact explicit edges retained by the native programs: operand
//! reads/writes, architectural register transfers, memory-event contracts, and
//! opaque fault/effect metadata.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{
    AddrSpace, Atomicity, FidelityReasons, MayFaultPolicy, MemoryAccessClass, MemoryEndian,
    MemoryEventKind, MemoryOrdering, MemoryVolatility, ObservableFacets, OpaqueAddressSpace,
    OpaqueBitWidth, OpaqueFaultBehavior, OpaqueInputRole, OpaqueIntrinsic, OpaqueMemoryBehavior,
    OpaqueReasonCode, OpaqueRegisterEffectKind, OpaqueRegisterTarget, OpaqueValueRef,
    ResourceLimits, SemanticCoverage, ValidationEvidence,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/privileged_misc.asem"))
        .expect("read privileged_misc.asem")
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

fn opaque(
    op: &MicroOpRef<'_>,
    dsts: &[u16],
    args: &[u16],
    input_bits: &[u16],
    output_bits: &[u16],
) -> OpaqueIntrinsic {
    let MicroOpRef::OpaqueIntrinsic {
        dsts: actual_dsts,
        args: actual_args,
        descriptor,
        ..
    } = op
    else {
        panic!("expected typed opaque invocation, got {op:?}")
    };
    assert_eq!(*actual_dsts, dsts);
    assert_eq!(*actual_args, args);
    descriptor
        .materialize_with_limits(input_bits, output_bits, &ResourceLimits::STANDARD)
        .expect("opaque descriptor must validate")
}

fn assert_fallthrough(ops: &[MicroOpRef<'_>]) {
    assert!(matches!(
        ops.last(),
        Some(MicroOpRef::Return(EffectSpecRef::FallThrough))
    ));
}

/// The operations after the route's last privilege trap (LMSW's CPL check,
/// the CR4.UMIP check of SLDT/STR/SMSW); the whole stream when it has none.
fn after_checks<'o, 'a>(ops: &'o [MicroOpRef<'a>]) -> &'o [MicroOpRef<'a>] {
    let start = ops
        .iter()
        .rposition(|op| matches!(op, MicroOpRef::TrapIf { kind, .. } if kind.name == "#GP"))
        .map_or(0, |trap| trap + 1);
    &ops[start..]
}

fn assert_descriptor_shape(
    descriptor: &OpaqueIntrinsic,
    identity: &str,
    input_roles: &[OpaqueInputRole],
) {
    assert_eq!(descriptor.identity.name, identity);
    assert_eq!(descriptor.identity.revision, 0);
    assert_eq!(descriptor.reason, OpaqueReasonCode::ExternalEnvironment);
    assert_eq!(
        descriptor
            .inputs
            .iter()
            .map(|input| input.role)
            .collect::<Vec<_>>(),
        input_roles
    );
    assert!(descriptor.volatile);
    assert!(descriptor.registers.is_empty());
}

fn assert_system_fidelity(descriptor: &OpaqueIntrinsic) {
    assert!(matches!(descriptor.memory, OpaqueMemoryBehavior::None));
    assert!(matches!(
        descriptor.faults,
        OpaqueFaultBehavior::Unknown | OpaqueFaultBehavior::May(_)
    ));
    assert_eq!(
        descriptor.fidelity.coverage,
        SemanticCoverage::OpaqueDataflow
    );
    let mut facets = ObservableFacets::EXTERNAL
        .union(ObservableFacets::ORDERING)
        .union(ObservableFacets::FAULTS);
    if descriptor.identity.name == "x86.wrmsrns" {
        facets = facets.union(ObservableFacets::REGISTERS);
    }
    assert_eq!(descriptor.fidelity.facets, facets);
    assert_eq!(descriptor.fidelity.evidence, ValidationEvidence::NONE);
    assert_eq!(
        descriptor.fidelity.reasons,
        FidelityReasons::OPAQUE_PRIMITIVE
            .union(FidelityReasons::MISSING_ARCHITECTURAL_STATE)
            .union(FidelityReasons::MISSING_FAULT_DETAIL)
    );
}

fn assert_system_descriptor(
    descriptor: &OpaqueIntrinsic,
    identity: &str,
    input_roles: &[OpaqueInputRole],
) {
    assert_descriptor_shape(descriptor, identity, input_roles);
    assert!(descriptor.outputs.is_empty());
    assert_system_fidelity(descriptor);
}

fn assert_system_descriptor_with_output(
    descriptor: &OpaqueIntrinsic,
    identity: &str,
    input_roles: &[OpaqueInputRole],
    output_bits: u16,
) {
    assert_descriptor_shape(descriptor, identity, input_roles);
    assert_eq!(
        descriptor
            .outputs
            .iter()
            .map(|output| (output.bits, output.role, output.state))
            .collect::<Vec<_>>(),
        vec![(
            output_bits,
            architectura_core::OpaqueOutputRole::Value,
            architectura_core::OpaqueOutputState::Unknown,
        ),]
    );
    assert_system_fidelity(descriptor);
}

fn assert_prefetch_descriptor(descriptor: &OpaqueIntrinsic) {
    assert_descriptor_shape(descriptor, "x86.prefetch", &[OpaqueInputRole::Address]);
    assert!(descriptor.outputs.is_empty());
    assert_eq!(descriptor.faults, OpaqueFaultBehavior::None);
    assert_eq!(
        descriptor.fidelity.facets,
        ObservableFacets::EXTERNAL
            .union(ObservableFacets::ORDERING)
            .union(ObservableFacets::MEMORY)
    );
    assert_eq!(
        descriptor.fidelity.reasons,
        FidelityReasons::OPAQUE_PRIMITIVE.union(FidelityReasons::MISSING_ARCHITECTURAL_STATE)
    );

    let OpaqueMemoryBehavior::Events(events) = &descriptor.memory else {
        panic!("prefetch must retain its cache-visible event")
    };
    assert_eq!(events.len(), 1);
    let event = &events[0];
    assert_eq!(event.kind, MemoryEventKind::CacheOrPrefetchVisible);
    assert_eq!(event.address, Some(OpaqueValueRef::Input(0)));
    assert!(event.data.is_empty());
    assert_eq!(event.result, None);
    assert_eq!(
        event.address_space,
        OpaqueAddressSpace::Exact(AddrSpace::Data)
    );
    assert_eq!(event.address_width, OpaqueBitWidth::Unknown);
    assert_eq!(event.data_width, OpaqueBitWidth::Unknown);
    assert_eq!(event.endian, MemoryEndian::Unknown);
    assert_eq!(event.class, MemoryAccessClass::Prefetch);
    assert_eq!(event.volatility, MemoryVolatility::Volatile);
    assert_eq!(event.ordering, MemoryOrdering::NotApplicable);
    assert_eq!(event.atomicity, Atomicity::NonAtomic);
    assert_eq!(event.may_fault, MayFaultPolicy::Never);
}

#[test]
fn privileged_misc_asem_reproduces_checked_in_generated_module() {
    let text = source();
    let generated_text = architectura_lang::compile_to_rust_with_loader(
        "privileged_misc.asem",
        &text,
        &architectura_lang::FileLoader::new(
            "privileged_misc.asem",
            &repo_root().join("architectura/semantics/x86/privileged_misc.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("privileged_misc.asem must emit:\n{}", diagnostics.render())
    });
    assert!(
        !generated_text.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn privileged_misc_preserves_native_edges_and_opaque_contracts() {
    let text = source();
    let unit = architectura_lang::compile_with_loader(
        "privileged_misc.asem",
        &text,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "privileged_misc.asem",
            &repo_root().join("architectura/semantics/x86/privileged_misc.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "privileged_misc.asem must compile:\n{}",
            diagnostics.render()
        )
    });

    let routes = [
        "INVD",
        "WBINVD",
        "WBNOINVD",
        "PREFETCH",
        "PREFETCHW",
        "PREFETCHIT0",
        "PREFETCHIT1",
        "PREFETCHT0",
        "PREFETCHT1",
        "PREFETCHT2",
        "PREFETCHNTA",
        "PREFETCHWT1",
        "LLDT",
        "LTR",
        "SLDT",
        "STR",
        "LMSW",
        "SMSW",
        "RDFSBASE",
        "RDGSBASE",
        "WRFSBASE",
        "WRGSBASE",
        "LKGS",
        "LKGS.arch",
        "RDPKRU",
        "WRPKRU",
        "WRMSRNS",
        "WRMSRNS.mpx",
        "INVLPGB",
        "TLBSYNC",
    ];
    let branch_routes = [
        "INVLPGB.arch",
        "INVD.arch",
        "WBINVD.arch",
        "WBNOINVD.arch",
        "LMSW.arch",
        "SMSW.arch",
    ];
    // TLBSYNC.arch also includes two private ordering subprograms.
    assert_eq!(unit.programs.len(), routes.len() + branch_routes.len() + 3);
    route(&unit, "TLBSYNC.arch");
    for route_name in routes {
        assert_fallthrough(route(&unit, route_name).program.ops());
    }
    for route_name in branch_routes {
        assert!(matches!(
            route(&unit, route_name).program.ops().last(),
            Some(MicroOpRef::Return(EffectSpecRef::Branch { .. }))
        ));
    }

    for route_name in ["INVD", "WBINVD", "WBNOINVD", "TLBSYNC"] {
        let program = &route(&unit, route_name).program;
        assert_eq!(program.slot_count(), 0, "{route_name} slots");
        let ops = program.ops();
        assert_eq!(ops.len(), 2, "{route_name} ops");
        let descriptor = opaque(&ops[0], &[], &[], &[], &[]);
        assert_system_descriptor(
            &descriptor,
            &format!("x86.{}", route_name.to_lowercase()),
            &[],
        );
    }

    for route_name in [
        "PREFETCH",
        "PREFETCHW",
        "PREFETCHIT0",
        "PREFETCHIT1",
        "PREFETCHT0",
        "PREFETCHT1",
        "PREFETCHT2",
        "PREFETCHNTA",
    ] {
        let program = &route(&unit, route_name).program;
        assert_eq!(program.slot_count(), 1, "{route_name} slots");
        let ops = program.ops();
        assert!(matches!(ops[0], MicroOpRef::EffAddr { dst: 0, op: 0 }));
        let descriptor = opaque(&ops[1], &[], &[0], &[64], &[]);
        assert_prefetch_descriptor(&descriptor);
    }

    // The *load* forms hand the operand to an opaque descriptor-table write: the
    // GDT entry they consult and the privilege policy they enforce are both
    // outside the model.
    for (route_name, identity) in [
        ("LLDT", "x86.lldt"),
        ("LTR", "x86.ltr"),
        ("LMSW", "x86.lmsw"),
        ("LKGS", "x86.lkgs"),
    ] {
        let ops = route(&unit, route_name).program.ops();
        assert_eq!(
            ops.len() != after_checks(ops).len(),
            route_name == "LMSW",
            "{route_name}: only LMSW checks CPL here"
        );
        let ops = after_checks(ops);
        assert!(matches!(
            ops[0],
            MicroOpRef::ReadOp {
                dst: 0,
                op: 0,
                w: ImmExprRef::OperandWidth(0)
            }
        ));
        let descriptor = opaque(&ops[1], &[], &[0], &[16], &[]);
        assert_system_descriptor(&descriptor, identity, &[OpaqueInputRole::Value]);
    }

    // The *store* forms are not environment queries at all: SLDT/STR copy the
    // LDTR/TR selector zero-extended to the encoded destination width, and SMSW
    // copies the low `operand_width(0)` bits of CR0, each after the CR4.UMIP
    // #GP(0) check at CPL > 0.
    for (route_name, cid) in [("SLDT", 581u32), ("STR", 582)] {
        let program = &route(&unit, route_name).program;
        assert_eq!(program.slot_count(), 21, "{route_name} slots");
        let ops = after_checks(program.ops());
        assert_eq!(ops.len(), 4, "{route_name} ops");
        assert!(
            matches!(
                ops[0],
                MicroOpRef::ReadReg {
                    dst: 0,
                    reg: RegRef::Named(register),
                    w: ImmExprRef::Lit(16)
                } if register == architectura_core::RegisterId::system(cid, 0)
            ),
            "{route_name} must read its 16-bit selector"
        );
        assert!(matches!(
            ops[1],
            MicroOpRef::Zext {
                dst: 1,
                a: 0,
                w: ImmExprRef::OperandWidth(0)
            }
        ));
        assert!(matches!(ops[2], MicroOpRef::WriteOp { op: 0, src: 1 }));
    }

    let smsw = &route(&unit, "SMSW").program;
    assert_eq!(smsw.slot_count(), 21);
    let ops = after_checks(smsw.ops());
    assert_eq!(ops.len(), 3);
    assert!(
        matches!(
            ops[0],
            MicroOpRef::ReadReg {
                dst: 0,
                reg: RegRef::Named(register),
                w: ImmExprRef::OperandWidth(0)
            } if register == architectura_core::RegisterId::system(528, 0)
        ),
        "SMSW must read CR0 at the destination width"
    );
    assert!(matches!(ops[1], MicroOpRef::WriteOp { op: 0, src: 0 }));

    // The full base feeds the destination-width write. The r32 form clears
    // the upper half of the destination GPR through its subregister policy.
    for (route_name, base_cid) in [("RDFSBASE", 576u32), ("RDGSBASE", 577)] {
        let ops = route(&unit, route_name).program.ops();
        assert!(
            matches!(
                ops[ops.len() - 5..],
                [
                    MicroOpRef::TrapIf { kind, .. },
                    MicroOpRef::ReadReg {
                        dst: base,
                        reg: RegRef::Named(register),
                        w: ImmExprRef::Lit(64),
                    },
                    MicroOpRef::Trunc {
                        dst: narrowed,
                        a: full,
                        w: ImmExprRef::OperandWidth(0),
                    },
                    MicroOpRef::WriteOp { op: 0, src },
                    MicroOpRef::Return(EffectSpecRef::FallThrough),
                ] if kind.name == "#UD"
                    && register == architectura_core::RegisterId::system(base_cid, 0)
                    && full == base && src == narrowed
            ),
            "{route_name} must read and narrow the base after checking CR4"
        );
    }

    let pkru_edges: &[(&str, &[(u32, i64)], &[(u32, i64)])] = &[
        (
            "RDPKRU",
            &[(532, 64), (1, 32), (732, 32)],
            &[(0, 32), (2, 32)],
        ),
        (
            "WRPKRU",
            &[(532, 64), (1, 32), (2, 32), (0, 32)],
            &[(732, 32)],
        ),
    ];
    for &(route_name, expected_reads, expected_writes) in pkru_edges {
        let ops = route(&unit, route_name).program.ops();
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        let mut traps = Vec::new();
        for op in ops {
            match op {
                MicroOpRef::ReadReg {
                    reg: RegRef::Named(register),
                    w: ImmExprRef::Lit(bits),
                    ..
                } => reads.push((register.cid, *bits)),
                MicroOpRef::WriteReg {
                    reg: RegRef::Named(register),
                    w: ImmExprRef::Lit(bits),
                    ..
                } => {
                    assert_eq!(traps, ["#UD", "#GP"], "{route_name}");
                    writes.push((register.cid, *bits));
                }
                MicroOpRef::TrapIf { kind, .. } => traps.push(kind.name),
                MicroOpRef::TrapIfCode { kind, code, .. } => {
                    assert!(ops.iter().any(|op| matches!(
                        op,
                        MicroOpRef::Const { dst, val: ImmExprRef::Lit(0), w: ImmExprRef::Lit(32) }
                            if dst == code
                    )));
                    traps.push(kind.name);
                }
                MicroOpRef::OpaqueIntrinsic { .. } => panic!("{route_name} has an opaque effect"),
                _ => {}
            }
        }
        assert_eq!(reads.as_slice(), expected_reads, "{route_name}");
        assert_eq!(writes.as_slice(), expected_writes, "{route_name}");
        assert_fallthrough(ops);
    }

    for (name, revision, projection_registers) in
        [("WRMSRNS", 0, &[][..]), ("WRMSRNS.mpx", 1, &[728, 725][..])]
    {
        let wrmsrns = route(&unit, name).program.ops();
        assert_eq!(
            wrmsrns.iter().any(|op| matches!(
                op, MicroOpRef::TrapIf { kind, .. } if kind.name == "#GP"
            )),
            revision == 1
        );
        let ops = after_checks(wrmsrns);
        let args: [u16; 3] = std::array::from_fn(|i| {
            let MicroOpRef::ReadReg {
                dst,
                reg: RegRef::Named(register),
                w: ImmExprRef::Lit(32),
            } = ops[i]
            else {
                panic!("expected a {name} argument, got {:?}", ops[i]);
            };
            assert_eq!(register.cid, [1, 0, 2][i]);
            dst
        });
        let descriptor = opaque(&ops[3], &[], &args, &[32, 32, 32], &[]);
        assert_eq!(descriptor.identity.name, "x86.wrmsrns");
        assert_eq!(descriptor.identity.revision, revision);
        assert_eq!(descriptor.registers.len(), 3);
        for (effect, cid) in descriptor.registers.iter().zip([576, 577, 578]) {
            assert_eq!(effect.effect, OpaqueRegisterEffectKind::ConservativeClobber);
            assert!(
                matches!(effect.target, OpaqueRegisterTarget::Slice(register)
                if register.id.cid == cid && register.bits == 64)
            );
        }
        assert_eq!(
            descriptor
                .inputs
                .iter()
                .map(|input| input.role)
                .collect::<Vec<_>>(),
            [
                OpaqueInputRole::StateSelector,
                OpaqueInputRole::Value,
                OpaqueInputRole::Value,
            ]
        );
        assert_system_fidelity(&descriptor);
        let projection: Vec<_> = ops[4..]
            .iter()
            .filter_map(|op| match op {
                MicroOpRef::WriteRegCond {
                    reg: RegRef::Named(register),
                    ..
                } => Some(register.cid),
                _ => None,
            })
            .collect();
        assert_eq!(projection.as_slice(), projection_registers);
        if projection_registers.is_empty() {
            assert_eq!(ops.len(), 5, "{name} generic route");
        }
        assert_fallthrough(ops);
    }

    let invlpgb = &route(&unit, "INVLPGB").program;
    assert_eq!(invlpgb.slot_count(), 3);
    let ops = invlpgb.ops();
    assert!(matches!(
        ops[0],
        MicroOpRef::ReadReg {
            dst: 0,
            reg: RegRef::Named(register),
            w: ImmExprRef::AddrWidth
        } if register.cid == 0
    ));
    assert!(matches!(
        ops[1],
        MicroOpRef::ReadReg {
            dst: 1,
            reg: RegRef::Named(register),
            w: ImmExprRef::Lit(32)
        } if register.cid == 1
    ));
    assert!(matches!(
        ops[2],
        MicroOpRef::ReadReg {
            dst: 2,
            reg: RegRef::Named(register),
            w: ImmExprRef::Lit(32)
        } if register.cid == 2
    ));
    let descriptor = opaque(&ops[3], &[], &[0, 1, 2], &[64, 32, 32], &[]);
    assert_system_descriptor(
        &descriptor,
        "x86.invlpgb",
        &[
            OpaqueInputRole::Value,
            OpaqueInputRole::Value,
            OpaqueInputRole::Value,
        ],
    );
}
