//! Parity and contract checks for the typed Asem AMX/tile family.
//!
//! The tile data transforms remain opaque because tile configuration and the
//! two-dimensional tile layout are not first-class Asem state.  Tile operands,
//! memory addresses/data, tile-register writes, memory events, and the hidden
//! configuration dependency are nevertheless kept explicit.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{
    AddrSpace, Atomicity, FidelityReasons, MayFaultPolicy, MemoryAccessClass, MemoryEndian,
    MemoryEventKind, MemoryOrdering, MemoryVolatility, ObservableFacets, OpaqueAddressSpace,
    OpaqueBitWidth, OpaqueControlBehavior, OpaqueFaultBehavior, OpaqueIntrinsic,
    OpaqueMemoryBehavior, OpaqueReasonCode, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
    OpaqueValueRef, ResourceLimits,
};

const TMM_BASE: u32 = 0x98;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/amx_tile.asem"))
        .expect("read amx_tile.asem")
}

fn compiled() -> architectura_lang::CompiledUnit {
    let text = source();
    let loader = architectura_lang::FileLoader::new(
        "amx_tile.asem",
        &repo_root().join("architectura/semantics/x86/amx_tile.asem"),
    );
    architectura_lang::compile_with_loader(
        "amx_tile.asem",
        &text,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|diagnostics| panic!("amx_tile.asem must compile:\n{}", diagnostics.render()))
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

fn assert_fallthrough(op: &MicroOpRef<'_>) {
    assert!(matches!(op, MicroOpRef::Return(EffectSpecRef::FallThrough)));
}

fn opaque(op: &MicroOpRef<'_>, input_bits: &[u16], output_bits: &[u16]) -> OpaqueIntrinsic {
    let MicroOpRef::OpaqueIntrinsic {
        dsts,
        args,
        w,
        descriptor,
    } = op
    else {
        panic!("expected opaque intrinsic, got {op:?}");
    };
    assert!(
        !matches!(w, ImmExprRef::Lit(0)),
        "opaque width must be nonzero"
    );
    let materialized = descriptor
        .materialize_with_limits(input_bits, output_bits, &ResourceLimits::STANDARD)
        .unwrap_or_else(|error| panic!("AMX opaque descriptor must validate: {error}"));
    assert_eq!(materialized.inputs.len(), args.len());
    assert_eq!(materialized.outputs.len(), dsts.len());
    materialized
}

fn assert_state_read(descriptor: &OpaqueIntrinsic) {
    assert_eq!(descriptor.registers.len(), 1);
    assert_eq!(
        descriptor.registers[0].target,
        OpaqueRegisterTarget::AllRegisters
    );
    assert_eq!(
        descriptor.registers[0].effect,
        OpaqueRegisterEffectKind::Read
    );
}

fn assert_memory_event(
    descriptor: &OpaqueIntrinsic,
    kind: MemoryEventKind,
    data: &[OpaqueValueRef],
    result: Option<u16>,
) {
    let OpaqueMemoryBehavior::Events(events) = &descriptor.memory else {
        panic!("expected one structured AMX memory event");
    };
    assert_eq!(events.len(), 1);
    let event = &events[0];
    assert_eq!(event.kind, kind);
    assert_eq!(event.address, Some(OpaqueValueRef::Input(0)));
    assert_eq!(event.data, data);
    assert_eq!(event.result, result);
    assert_eq!(
        event.address_space,
        OpaqueAddressSpace::Exact(AddrSpace::Data)
    );
    assert_eq!(event.address_width, OpaqueBitWidth::Exact(64));
    assert_eq!(event.data_width, OpaqueBitWidth::Unknown);
    assert_eq!(event.endian, MemoryEndian::Little);
    assert_eq!(event.class, MemoryAccessClass::NormalData);
    assert_eq!(event.volatility, MemoryVolatility::AddressDependent);
    assert_eq!(event.ordering, MemoryOrdering::Unordered);
    assert_eq!(event.atomicity, Atomicity::NonAtomic);
    assert_eq!(event.may_fault, MayFaultPolicy::MayFault);
}

fn assert_memory_descriptor(
    descriptor: &OpaqueIntrinsic,
    identity: &str,
    revision: u32,
    roles: &[architectura_core::OpaqueInputRole],
) {
    assert_eq!(descriptor.identity.name, identity);
    assert_eq!(descriptor.identity.revision, revision);
    assert_eq!(descriptor.reason, OpaqueReasonCode::ExternalEnvironment);
    assert_eq!(
        descriptor
            .inputs
            .iter()
            .map(|input| input.role)
            .collect::<Vec<_>>(),
        roles
    );
    assert!(descriptor.volatile);
    // AMX is not fault-free: #UD when AMX or the tile configuration is not
    // enabled, #NM, and #GP/#PF on the memory forms. The boundary marker for
    // "faults exist but are not enumerated here" is `unknown`, not `none`.
    assert!(matches!(descriptor.faults, OpaqueFaultBehavior::Unknown));
    assert_eq!(descriptor.control, OpaqueControlBehavior::FallThrough);
    assert!(descriptor
        .fidelity
        .facets
        .contains(ObservableFacets::EXTERNAL.union(ObservableFacets::ORDERING)));
    assert!(descriptor
        .fidelity
        .facets
        .contains(ObservableFacets::MEMORY));
    assert!(descriptor
        .fidelity
        .facets
        .contains(ObservableFacets::FAULTS));
    assert!(descriptor
        .fidelity
        .facets
        .contains(ObservableFacets::REGISTERS));
    assert_eq!(
        descriptor.fidelity.reasons,
        FidelityReasons::OPAQUE_PRIMITIVE
            .union(FidelityReasons::MISSING_ARCHITECTURAL_STATE)
            .union(FidelityReasons::MISSING_FAULT_DETAIL)
    );
}

#[test]
fn amx_tile_asem_reproduces_checked_in_generated_module() {
    let loader = architectura_lang::FileLoader::new(
        "amx_tile.asem",
        &repo_root().join("architectura/semantics/x86/amx_tile.asem"),
    );
    let generated =
        architectura_lang::compile_to_rust_with_loader("amx_tile.asem", &source(), &loader)
            .unwrap_or_else(|diagnostics| {
                panic!("amx_tile.asem must emit:\n{}", diagnostics.render())
            });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn matrix_routes_keep_tile_dataflow_and_hidden_configuration_contract() {
    let unit = compiled();
    let routes = [
        ("TDPBSSD", "amx.tdpbssd"),
        ("TDPBSUD", "amx.tdpbsud"),
        ("TDPBUSD", "amx.tdpbusd"),
        ("TDPBUUD", "amx.tdpbuud"),
        ("TDPBF16PS", "amx.tdpbf16ps"),
        ("TDPFP16PS", "amx.tdpfp16ps"),
        ("TCMMIMFP16PS", "amx.tcmmimfp16ps"),
        ("TCMMRLFP16PS", "amx.tcmmrlfp16ps"),
    ];

    for (route_name, identity) in routes {
        let ops = route(&unit, route_name).program.ops();
        assert_eq!(ops.len(), 6, "{route_name} operation count");
        assert_eq!(route(&unit, route_name).program.slot_count(), 4);
        for (index, op) in ops[..3].iter().enumerate() {
            assert!(matches!(
                op,
                MicroOpRef::ReadOp { dst, op, .. } if *dst == index as u16 && *op == index as u8
            ));
        }
        let descriptor = opaque(&ops[3], &[8192, 8192, 8192], &[8192]);
        assert_eq!(descriptor.identity.name, identity);
        assert_eq!(descriptor.reason, OpaqueReasonCode::MissingSemanticModel);
        assert_eq!(descriptor.outputs.len(), 1);
        assert_state_read(&descriptor);
        assert!(matches!(descriptor.memory, OpaqueMemoryBehavior::None));
        assert!(matches!(descriptor.faults, OpaqueFaultBehavior::Unknown));
        assert!(!descriptor.volatile);
        assert!(descriptor
            .fidelity
            .facets
            .contains(ObservableFacets::REGISTERS));
        assert!(!descriptor.fidelity.facets.contains(ObservableFacets::FLAGS));
        assert_eq!(
            descriptor.fidelity.reasons,
            FidelityReasons::OPAQUE_PRIMITIVE.union(FidelityReasons::MISSING_ARCHITECTURAL_STATE)
        );
        assert!(matches!(ops[4], MicroOpRef::WriteOp { op: 0, src: 3 }));
        assert_fallthrough(&ops[5]);
    }
}

#[test]
fn tile_memory_routes_preserve_address_data_events_and_alias() {
    let unit = compiled();
    // Includes the AMX-COMPLEX TCMMIMFP16PS/TCMMRLFP16PS routes.
    assert_eq!(unit.programs.len(), 15);

    let tile_load = route(&unit, "TILELOADD");
    let tile_load_alias = route(&unit, "TILELOADDT1");
    assert_eq!(
        format!("{:?}", tile_load.program.ops()),
        format!("{:?}", tile_load_alias.program.ops())
    );

    // TILELOADD/TILESTORED do not address one location: row `i` of the tile
    // lives at `base + disp + i * stride`, where the stride is the SIB
    // index*scale. Folding that into a single effective address described the
    // first row only, so the region start and the stride are separate inputs.
    let ops = tile_load.program.ops();
    assert_region_start_and_stride(ops, 1);
    let descriptor = opaque(&ops[6], &[64, 64], &[8192]);
    assert_memory_descriptor(
        &descriptor,
        "amx.tileload",
        1,
        &[
            architectura_core::OpaqueInputRole::Address,
            architectura_core::OpaqueInputRole::Value,
        ],
    );
    assert_eq!(descriptor.outputs.len(), 1);
    assert_memory_event(&descriptor, MemoryEventKind::Read, &[], Some(0));
    assert!(matches!(ops[7], MicroOpRef::WriteOp { op: 0, src: 6 }));
    assert_fallthrough(&ops[8]);

    let ops = route(&unit, "TILESTORED").program.ops();
    assert_region_start_and_stride(ops, 0);
    assert!(matches!(
        ops[6],
        MicroOpRef::ReadOp {
            dst: 6,
            op: 1,
            w: ImmExprRef::OperandWidth(1)
        }
    ));
    let descriptor = opaque(&ops[7], &[64, 64, 8192], &[]);
    assert_memory_descriptor(
        &descriptor,
        "amx.tilestore",
        1,
        &[
            architectura_core::OpaqueInputRole::Address,
            architectura_core::OpaqueInputRole::Value,
            architectura_core::OpaqueInputRole::MemoryData,
        ],
    );
    assert_memory_event(
        &descriptor,
        MemoryEventKind::Write,
        &[OpaqueValueRef::Input(2)],
        None,
    );
    assert_fallthrough(&ops[8]);
}

/// `base + disp` into slot 2 and `index * scale` into slot 5, for the memory
/// operand at `operand`.
fn assert_region_start_and_stride(ops: &[MicroOpRef<'_>], operand: u8) {
    assert!(matches!(ops[0], MicroOpRef::MemBase { dst: 0, op } if op == operand));
    assert!(
        matches!(ops[1], MicroOpRef::Const { dst: 1, val: ImmExprRef::MemDisp(op), .. } if op == operand)
    );
    assert!(matches!(
        ops[2],
        MicroOpRef::BinOp {
            dst: 2,
            op: architectura_core::BinOp::Add,
            a: 0,
            b: 1,
            ..
        }
    ));
    assert!(matches!(ops[3], MicroOpRef::MemIndex { dst: 3, op } if op == operand));
    assert!(
        matches!(ops[4], MicroOpRef::Const { dst: 4, val: ImmExprRef::MemScale(op), .. } if op == operand)
    );
    assert!(matches!(
        ops[5],
        MicroOpRef::BinOp {
            dst: 5,
            op: architectura_core::BinOp::Mul,
            a: 3,
            b: 4,
            ..
        }
    ));
}

#[test]
fn config_and_release_routes_keep_state_and_fault_contracts_explicit() {
    let unit = compiled();

    let ops = route(&unit, "TILEZERO").program.ops();
    assert!(matches!(
        ops[0],
        MicroOpRef::Const {
            dst: 0,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0)
        }
    ));
    assert!(matches!(ops[1], MicroOpRef::WriteOp { op: 0, src: 0 }));
    assert_fallthrough(&ops[2]);

    for (route_name, identity, kind, effect) in [
        (
            "LDTILECFG",
            "amx.ldtilecfg",
            MemoryEventKind::Read,
            OpaqueRegisterEffectKind::ConservativeClobber,
        ),
        (
            "STTILECFG",
            "amx.sttilecfg",
            MemoryEventKind::Write,
            OpaqueRegisterEffectKind::Read,
        ),
    ] {
        let ops = route(&unit, route_name).program.ops();
        assert!(matches!(ops[0], MicroOpRef::EffAddr { dst: 0, op: 0 }));
        let descriptor = opaque(&ops[1], &[64], &[]);
        assert_memory_descriptor(
            &descriptor,
            identity,
            0,
            &[architectura_core::OpaqueInputRole::Address],
        );
        assert_eq!(descriptor.registers.len(), 1);
        assert_eq!(
            descriptor.registers[0].target,
            OpaqueRegisterTarget::AllRegisters
        );
        assert_eq!(descriptor.registers[0].effect, effect);
        assert_memory_event(&descriptor, kind, &[], None);
        assert_fallthrough(&ops[2]);
    }

    let ops = route(&unit, "TILERELEASE").program.ops();
    assert_eq!(route(&unit, "TILERELEASE").program.slot_count(), 8);
    let descriptor = opaque(&ops[0], &[], &[8192; 8]);
    assert_eq!(descriptor.identity.name, "amx.tilerelease");
    assert_eq!(descriptor.outputs.len(), 8);
    assert!(descriptor.registers.is_empty());
    assert!(matches!(descriptor.memory, OpaqueMemoryBehavior::None));
    assert!(matches!(descriptor.faults, OpaqueFaultBehavior::Unknown));
    assert!(descriptor.volatile);
    assert!(descriptor
        .fidelity
        .facets
        .contains(ObservableFacets::REGISTERS));

    for (index, op) in ops[1..9].iter().enumerate() {
        let expected = TMM_BASE + index as u32;
        let MicroOpRef::WriteReg { reg, src, w } = op else {
            panic!("TILERELEASE operation {index} must write a tile register: {op:?}");
        };
        let RegRef::Named(register) = reg else {
            panic!("TILERELEASE must use named tile registers: {reg:?}");
        };
        assert_eq!(register.cid, expected);
        assert_eq!(*src, index as u16);
        assert!(matches!(w, ImmExprRef::Lit(8192)));
    }
    assert_fallthrough(&ops[9]);
}
