//! Parity for the disjoint x86 privileged/miscellaneous family.
//!
//! The native rows intentionally keep privileged state and privilege-dependent
//! faults opaque.  This test therefore checks both the generated module bytes
//! and the exact explicit edges retained by the native programs: operand
//! reads/writes, architectural register transfers, memory-event contracts, and
//! opaque fault/effect metadata.

use std::path::PathBuf;

use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use archsem_core::{
    AddrSpace, Atomicity, FidelityReasons, MayFaultPolicy, MemoryAccessClass, MemoryEndian,
    MemoryEventKind, MemoryOrdering, MemoryVolatility, ObservableFacets, OpaqueAddressSpace,
    OpaqueBitWidth, OpaqueFaultBehavior, OpaqueInputRole, OpaqueIntrinsic, OpaqueMemoryBehavior,
    OpaqueReasonCode, OpaqueValueRef, ResourceLimits, SemanticCoverage, ValidationEvidence,
};

#[rustfmt::skip]
#[path = "../../archsem-x86/src/generated/privileged_misc_programs.rs"]
mod generated;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("semantics/x86/privileged_misc.asem"))
        .expect("read privileged_misc.asem")
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

fn route<'a>(
    unit: &'a archsem_lang::CompiledUnit,
    name: &str,
) -> &'a archsem_lang::CompiledProgram {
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

/// The shape checks that hold for every system opaque here, minus the register
/// effects — RDFSBASE/RDGSBASE declare one, everything else declares none.
fn assert_descriptor_shape_ignoring_registers(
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
}

fn assert_descriptor_shape(
    descriptor: &OpaqueIntrinsic,
    identity: &str,
    input_roles: &[OpaqueInputRole],
) {
    assert_descriptor_shape_ignoring_registers(descriptor, identity, input_roles);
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
    assert_eq!(
        descriptor.fidelity.facets,
        ObservableFacets::EXTERNAL
            .union(ObservableFacets::ORDERING)
            .union(ObservableFacets::FAULTS)
    );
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
            archsem_core::OpaqueOutputRole::Value,
            archsem_core::OpaqueOutputState::Unknown,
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
    let root = repo_root();
    let text = source();
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/privileged_misc_programs.rs"))
            .expect("read privileged_misc_programs.rs");
    let generated_text = archsem_lang::compile_to_rust_with_loader(
        "privileged_misc.asem",
        &text,
        &archsem_lang::FileLoader::new(
            "privileged_misc.asem",
            &repo_root().join("semantics/x86/privileged_misc.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("privileged_misc.asem must emit:\n{}", diagnostics.render())
    });
    assert_eq!(
        module_body(&generated_text),
        module_body(&checked_in),
        "checked-in privileged-misc module diverges from Asem output"
    );
}

#[test]
fn privileged_misc_preserves_native_edges_and_opaque_contracts() {
    let text = source();
    let unit = archsem_lang::compile_with_loader(
        "privileged_misc.asem",
        &text,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "privileged_misc.asem",
            &repo_root().join("semantics/x86/privileged_misc.asem"),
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
        "RDPKRU",
        "WRPKRU",
        "WRMSRNS",
        "INVLPGB",
        "TLBSYNC",
    ];
    assert_eq!(unit.programs.len(), routes.len());
    for route_name in routes {
        assert!(
            generated::program_for(route_name).is_some(),
            "generated route {route_name}"
        );
        assert_fallthrough(route(&unit, route_name).program.ops());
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
    // copies the low `operand_width(0)` bits of CR0. Only the CR4.UMIP / real-mode
    // privilege policy stays unmodeled, and that is a fidelity claim on the route
    // rather than an opaque value.
    for (route_name, cid) in [("SLDT", 581u32), ("STR", 582)] {
        let program = &route(&unit, route_name).program;
        assert_eq!(program.slot_count(), 2, "{route_name} slots");
        let ops = program.ops();
        assert_eq!(ops.len(), 4, "{route_name} ops");
        assert!(
            matches!(
                ops[0],
                MicroOpRef::ReadReg {
                    dst: 0,
                    reg: RegRef::Named(register),
                    w: ImmExprRef::Lit(16)
                } if register == archsem_core::RegisterId::system(cid, 0)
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
    assert_eq!(smsw.slot_count(), 1);
    let ops = smsw.ops();
    assert_eq!(ops.len(), 3);
    assert!(
        matches!(
            ops[0],
            MicroOpRef::ReadReg {
                dst: 0,
                reg: RegRef::Named(register),
                w: ImmExprRef::OperandWidth(0)
            } if register == archsem_core::RegisterId::system(528, 0)
        ),
        "SMSW must read CR0 at the destination width"
    );
    assert!(matches!(ops[1], MicroOpRef::WriteOp { op: 0, src: 0 }));

    // RDFSBASE/RDGSBASE differ from the rest of the family in one respect: the
    // value they produce *is* FS.base/GS.base, which this module models as a
    // concrete system register that WRFSBASE/WRGSBASE write. The intrinsic
    // therefore declares that register read, so a write and a later read of the
    // same cell are connected rather than passing through an opaque with no
    // declared register dependency at all.
    for (route_name, base_cid) in [("RDFSBASE", 576u32), ("RDGSBASE", 577)] {
        let ops = route(&unit, route_name).program.ops();
        // The intrinsic, a narrowing to the operand's own width, the write, and
        // the terminal. `RDFSBASE r32` writes the low 32 bits of the 64-bit base
        // and the form zero-extends into the parent; without the narrowing the
        // program wrote all 64 bits at a 32-bit destination. The `r64` form's
        // narrowing is the identity and the RTL emitter folds it away.
        assert_eq!(ops.len(), 4, "{route_name} ops");
        assert!(
            matches!(
                ops[1],
                archsem_core::vm::MicroOpRef::Trunc {
                    w: archsem_core::vm::ImmExprRef::OperandWidth(0),
                    ..
                }
            ),
            "{route_name} must narrow to its operand, not write 64 bits blindly"
        );
        let descriptor = opaque(&ops[0], &[0], &[], &[], &[64]);
        assert_descriptor_shape_ignoring_registers(
            &descriptor,
            &format!("x86.{}", route_name.to_lowercase()),
            &[],
        );
        assert_eq!(
            descriptor
                .registers
                .iter()
                .map(|effect| (effect.target, effect.effect))
                .collect::<Vec<_>>(),
            vec![(
                archsem_core::OpaqueRegisterTarget::Slice(archsem_core::RegisterDesc {
                    id: archsem_core::RegisterId::system(base_cid, 0),
                    bits: 64,
                }),
                archsem_core::OpaqueRegisterEffectKind::Read,
            )],
            "{route_name} must declare the segment-base read"
        );
        assert!(descriptor
            .fidelity
            .facets
            .contains(ObservableFacets::REGISTERS));
        assert!(matches!(ops[2], MicroOpRef::WriteOp { op: 0, src: 1 }));
    }

    let rdpkru = &route(&unit, "RDPKRU").program;
    assert_eq!(rdpkru.slot_count(), 3);
    let ops = rdpkru.ops();
    assert!(matches!(
        ops[0],
        MicroOpRef::ReadReg {
            dst: 0,
            reg: RegRef::Named(register),
            w: ImmExprRef::Lit(32)
        } if register.cid == 1
    ));
    let descriptor = opaque(&ops[1], &[1], &[0], &[32], &[32]);
    assert_system_descriptor_with_output(
        &descriptor,
        "x86.rdpkru",
        &[OpaqueInputRole::StateSelector],
        32,
    );
    assert!(matches!(
        ops[2],
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(32)
        }
    ));
    assert!(matches!(
        ops[3],
        MicroOpRef::WriteReg {
            reg: RegRef::Named(register),
            src: 1,
            w: ImmExprRef::Lit(32)
        } if register.cid == 0
    ));
    assert!(matches!(
        ops[4],
        MicroOpRef::WriteReg {
            reg: RegRef::Named(register),
            src: 2,
            w: ImmExprRef::Lit(32)
        } if register.cid == 2
    ));

    for (route_name, identity) in [("WRPKRU", "x86.wrpkru"), ("WRMSRNS", "x86.wrmsrns")] {
        let program = &route(&unit, route_name).program;
        assert_eq!(program.slot_count(), 3, "{route_name} slots");
        let ops = program.ops();
        for (index, cid) in [(0, 1), (1, 0), (2, 2)] {
            assert!(matches!(
                ops[index],
                MicroOpRef::ReadReg {
                    dst,
                    reg: RegRef::Named(register),
                    w: ImmExprRef::Lit(32)
                } if dst == index as u16 && register.cid == cid
            ));
        }
        let descriptor = opaque(&ops[3], &[], &[0, 1, 2], &[32, 32, 32], &[]);
        assert_system_descriptor(
            &descriptor,
            identity,
            &[
                OpaqueInputRole::StateSelector,
                OpaqueInputRole::Value,
                OpaqueInputRole::Value,
            ],
        );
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
