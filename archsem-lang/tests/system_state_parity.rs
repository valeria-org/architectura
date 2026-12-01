//! Asem parity for the bounded x86 privileged/system-state family.

use std::path::PathBuf;

use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use archsem_core::{
    ApproximationDirection, ChoiceKinds, DeterminismClass, FidelityReasons, ObservableFacets,
    OpaqueControlBehavior, OpaqueFaultBehavior, OpaqueInputRole, OpaqueMemoryBehavior,
    OpaqueOutputRole, OpaqueOutputState, OpaqueReasonCode, ResourceLimits, SemanticCoverage,
    ValidationEvidence,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("semantics/x86/system_state.asem"))
        .expect("read system_state.asem")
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

fn assert_width(actual: &ImmExprRef<'_>, expected: ImmExprRef<'_>) {
    assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
}

fn assert_read_op(op: &MicroOpRef<'_>, dst: u16, operand: u8) {
    let MicroOpRef::ReadOp {
        dst: actual_dst,
        op: actual_operand,
        w,
    } = op
    else {
        panic!("expected an operand read, got {op:?}")
    };
    assert_eq!(*actual_dst, dst);
    assert_eq!(*actual_operand, operand);
    assert_width(w, ImmExprRef::OperandWidth(operand));
}

fn assert_eff_addr(op: &MicroOpRef<'_>, dst: u16, operand: u8) {
    assert!(matches!(
        op,
        MicroOpRef::EffAddr {
            dst: actual_dst,
            op: actual_operand,
        } if *actual_dst == dst && *actual_operand == operand
    ));
}

fn assert_reg_read(op: &MicroOpRef<'_>, dst: u16, cid: u32) {
    let MicroOpRef::ReadReg {
        dst: actual_dst,
        reg,
        w,
    } = op
    else {
        panic!("expected a register read, got {op:?}")
    };
    let RegRef::Named(register) = reg else {
        panic!("expected a named physical register, got {reg:?}")
    };
    assert_eq!(*actual_dst, dst);
    assert_eq!(register.cid, cid);
    assert_width(w, ImmExprRef::Lit(32));
}

fn assert_reg_write(op: &MicroOpRef<'_>, cid: u32, src: u16) {
    let MicroOpRef::WriteReg {
        reg,
        src: actual_src,
        w,
    } = op
    else {
        panic!("expected a register write, got {op:?}")
    };
    let RegRef::Named(register) = reg else {
        panic!("expected a named physical register, got {reg:?}")
    };
    assert_eq!(register.cid, cid);
    assert_eq!(*actual_src, src);
    assert_width(w, ImmExprRef::Lit(32));
}

fn assert_fallthrough(op: &MicroOpRef<'_>) {
    assert!(matches!(op, MicroOpRef::Return(EffectSpecRef::FallThrough)));
}

/// The expected shape of one opaque-intrinsic descriptor. Named fields
/// because `dsts`, `args`, `input_bits` and `output_bits` are all `&[u16]`.
struct DescriptorShape<'a> {
    dsts: &'a [u16],
    args: &'a [u16],
    width: ImmExprRef<'a>,
    input_bits: &'a [u16],
    output_bits: &'a [u16],
    identity: &'a str,
    input_roles: &'a [OpaqueInputRole],
}

fn assert_descriptor(
    op: &MicroOpRef<'_>,
    request: DescriptorShape<'_>,
) -> archsem_core::OpaqueIntrinsic {
    let DescriptorShape {
        dsts,
        args,
        width,
        input_bits,
        output_bits,
        identity,
        input_roles,
    } = request;

    let MicroOpRef::OpaqueIntrinsic {
        dsts: actual_dsts,
        args: actual_args,
        w,
        descriptor,
    } = op
    else {
        panic!("expected a typed opaque invocation, got {op:?}")
    };
    assert_eq!(*actual_dsts, dsts);
    assert_eq!(*actual_args, args);
    assert_width(w, width);

    let materialized = descriptor
        .materialize_with_limits(input_bits, output_bits, &ResourceLimits::STANDARD)
        .expect("system-state opaque descriptor must validate");
    assert_eq!(materialized.identity.name, identity);
    assert_eq!(materialized.identity.revision, 0);
    assert_eq!(materialized.reason, OpaqueReasonCode::ExternalEnvironment);
    assert_eq!(
        materialized
            .inputs
            .iter()
            .map(|input| input.role)
            .collect::<Vec<_>>(),
        input_roles
    );
    assert_eq!(
        materialized
            .outputs
            .iter()
            .map(|output| (output.bits, output.role, output.state))
            .collect::<Vec<_>>(),
        output_bits
            .iter()
            .copied()
            .map(|bits| (bits, OpaqueOutputRole::Value, OpaqueOutputState::Unknown))
            .collect::<Vec<_>>()
    );
    assert!(materialized.registers.is_empty());
    assert!(matches!(materialized.memory, OpaqueMemoryBehavior::None));
    assert!(matches!(materialized.faults, OpaqueFaultBehavior::Unknown));
    assert_eq!(materialized.control, OpaqueControlBehavior::FallThrough);
    assert!(materialized.choices.is_empty());
    assert!(materialized.volatile);
    assert_eq!(
        materialized.fidelity.coverage,
        SemanticCoverage::OpaqueDataflow
    );
    assert_eq!(materialized.fidelity.determinism, DeterminismClass::Unknown);
    assert_eq!(materialized.fidelity.choice_kinds, ChoiceKinds::NONE);
    assert_eq!(
        materialized.fidelity.facets,
        ObservableFacets::EXTERNAL
            .union(ObservableFacets::ORDERING)
            .union(ObservableFacets::FAULTS)
    );
    assert_eq!(
        materialized.fidelity.approximation,
        ApproximationDirection::Unknown
    );
    assert_eq!(materialized.fidelity.evidence, ValidationEvidence::NONE);
    assert_eq!(
        materialized.fidelity.reasons,
        FidelityReasons::OPAQUE_PRIMITIVE
            .union(FidelityReasons::MISSING_ARCHITECTURAL_STATE)
            .union(FidelityReasons::MISSING_FAULT_DETAIL)
    );
    materialized
}

#[test]
fn system_state_asem_reproduces_checked_in_module_and_exact_shapes() {
    let root = repo_root();
    let text = source();
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/system_state_programs.rs"))
            .expect("read system_state_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "system_state.asem",
        &text,
        &archsem_lang::FileLoader::new(
            "system_state.asem",
            &repo_root().join("semantics/x86/system_state.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| panic!("system_state.asem must emit:\n{}", diagnostics.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in system-state module diverges from Asem output"
    );

    let unit = archsem_lang::compile_with_loader(
        "system_state.asem",
        &text,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "system_state.asem",
            &repo_root().join("semantics/x86/system_state.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("system_state.asem must compile:\n{}", diagnostics.render())
    });
    assert_eq!(unit.programs.len(), 16);

    for (name, identity, input_roles) in [
        ("INVLPG", "x86.invlpg", vec![OpaqueInputRole::Address]),
        (
            "INVPCID",
            "x86.invpcid",
            vec![OpaqueInputRole::Value, OpaqueInputRole::Value],
        ),
        ("LGDT", "x86.lgdt", vec![OpaqueInputRole::Value]),
        ("LIDT", "x86.lidt", vec![OpaqueInputRole::Value]),
        ("SGDT", "x86.sgdt", vec![]),
        ("SIDT", "x86.sidt", vec![]),
    ] {
        let program = route(&unit, name);
        assert_eq!(
            program.program.slot_count(),
            if name == "INVPCID" { 2 } else { 1 },
            "{name} slots"
        );
        let ops = program.program.ops();
        match name {
            "INVLPG" => {
                assert_eff_addr(&ops[0], 0, 0);
                assert_descriptor(
                    &ops[1],
                    DescriptorShape {
                        dsts: &[],
                        args: &[0],
                        width: ImmExprRef::Lit(1),
                        input_bits: &[64],
                        output_bits: &[],
                        identity,
                        input_roles: &input_roles,
                    },
                );
            }
            "INVPCID" => {
                assert_read_op(&ops[0], 0, 0);
                assert_read_op(&ops[1], 1, 1);
                assert_descriptor(
                    &ops[2],
                    DescriptorShape {
                        dsts: &[],
                        args: &[0, 1],
                        width: ImmExprRef::Lit(1),
                        input_bits: &[64, 64],
                        output_bits: &[],
                        identity,
                        input_roles: &input_roles,
                    },
                );
            }
            "LGDT" | "LIDT" => {
                assert_read_op(&ops[0], 0, 0);
                assert_descriptor(
                    &ops[1],
                    DescriptorShape {
                        dsts: &[],
                        args: &[0],
                        width: ImmExprRef::Lit(1),
                        input_bits: &[64],
                        output_bits: &[],
                        identity,
                        input_roles: &input_roles,
                    },
                );
            }
            "SGDT" | "SIDT" => {
                assert_descriptor(
                    &ops[0],
                    DescriptorShape {
                        dsts: &[0],
                        args: &[],
                        width: ImmExprRef::OperandWidth(0),
                        input_bits: &[],
                        output_bits: &[64],
                        identity,
                        input_roles: &input_roles,
                    },
                );
                assert!(matches!(ops[1], MicroOpRef::WriteOp { op: 0, src: 0 }));
            }
            _ => unreachable!(),
        }
        assert_fallthrough(ops.last().expect("terminal operation"));
    }

    for (name, identity) in [("RDMSR", "x86.rdmsr"), ("XGETBV", "x86.xgetbv")] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 6, "{name} slots");
        let ops = program.program.ops();
        assert_reg_read(&ops[0], 0, 1);
        assert_descriptor(
            &ops[1],
            DescriptorShape {
                dsts: &[1],
                args: &[0],
                width: ImmExprRef::Lit(64),
                input_bits: &[32],
                output_bits: &[64],
                identity,
                input_roles: &[OpaqueInputRole::StateSelector],
            },
        );
        assert!(matches!(
            ops[2],
            MicroOpRef::Trunc {
                dst: 2,
                a: 1,
                w: ImmExprRef::Lit(32),
            }
        ));
        assert!(matches!(
            ops[3],
            MicroOpRef::Const {
                dst: 3,
                val: ImmExprRef::Lit(32),
                w: ImmExprRef::Lit(64),
            }
        ));
        assert!(matches!(
            ops[4],
            MicroOpRef::BinOp {
                dst: 4,
                op: archsem_core::BinOp::LShr,
                a: 1,
                b: 3,
                w: ImmExprRef::Lit(64),
            }
        ));
        assert!(matches!(
            ops[5],
            MicroOpRef::Trunc {
                dst: 5,
                a: 4,
                w: ImmExprRef::Lit(32),
            }
        ));
        assert_reg_write(&ops[6], 0, 2);
        assert_reg_write(&ops[7], 2, 5);
        assert_fallthrough(&ops[8]);
    }

    for (name, identity) in [("WRMSR", "x86.wrmsr"), ("XSETBV", "x86.xsetbv")] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 3, "{name} slots");
        let ops = program.program.ops();
        assert_reg_read(&ops[0], 0, 1);
        assert_reg_read(&ops[1], 1, 0);
        assert_reg_read(&ops[2], 2, 2);
        assert_descriptor(
            &ops[3],
            DescriptorShape {
                dsts: &[],
                args: &[0, 1, 2],
                width: ImmExprRef::Lit(1),
                input_bits: &[32, 32, 32],
                output_bits: &[],
                identity,
                input_roles: &[
                    OpaqueInputRole::StateSelector,
                    OpaqueInputRole::Value,
                    OpaqueInputRole::Value,
                ],
            },
        );
        assert_fallthrough(&ops[4]);
    }
}
