//! Asem parity for the bounded x86 privileged/system-state family.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{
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
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/system_state.asem"))
        .expect("read system_state.asem")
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

/// A 32-bit read of the named physical register; returns its slot.
fn reg_read(op: &MicroOpRef<'_>, cid: u32) -> u16 {
    let MicroOpRef::ReadReg { dst, reg, w } = op else {
        panic!("expected a register read, got {op:?}")
    };
    let RegRef::Named(register) = reg else {
        panic!("expected a named physical register, got {reg:?}")
    };
    assert_eq!(register.cid, cid);
    assert_width(w, ImmExprRef::Lit(32));
    *dst
}

/// The operations after a route's checks, which must be exactly `faults`
/// (by name, in order) and precede every effect.
fn after_checks<'o, 'a>(
    ops: &'o [MicroOpRef<'a>],
    name: &str,
    faults: &[&str],
) -> &'o [MicroOpRef<'a>] {
    let traps: Vec<&str> = ops
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::TrapIf { kind, .. } => Some(kind.name),
            _ => None,
        })
        .collect();
    assert_eq!(traps, faults, "{name} checks");
    let start = ops
        .iter()
        .rposition(|op| matches!(op, MicroOpRef::TrapIf { .. }))
        .map_or(0, |last| last + 1);
    assert!(
        !ops[..start].iter().any(|op| matches!(
            op,
            MicroOpRef::WriteReg { .. }
                | MicroOpRef::WriteOp { .. }
                | MicroOpRef::OpaqueIntrinsic { .. }
        )),
        "{name} has an effect ahead of its checks"
    );
    &ops[start..]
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
) -> architectura_core::OpaqueIntrinsic {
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
    let text = source();
    let generated = architectura_lang::compile_to_rust_with_loader(
        "system_state.asem",
        &text,
        &architectura_lang::FileLoader::new(
            "system_state.asem",
            &repo_root().join("architectura/semantics/x86/system_state.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| panic!("system_state.asem must emit:\n{}", diagnostics.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );

    let unit = architectura_lang::compile_with_loader(
        "system_state.asem",
        &text,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "system_state.asem",
            &repo_root().join("architectura/semantics/x86/system_state.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("system_state.asem must compile:\n{}", diagnostics.render())
    });
    assert_eq!(unit.programs.len(), 20);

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
            match name {
                "INVPCID" => 2,
                "SGDT" | "SIDT" => 21,
                _ => 1,
            },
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
                // CR4.UMIP makes the store #GP(0) at CPL > 0.
                let tail = after_checks(ops, name, &["#GP"]);
                let MicroOpRef::OpaqueIntrinsic { dsts, .. } = &tail[0] else {
                    panic!(
                        "{name}: expected the descriptor boundary, got {:?}",
                        tail[0]
                    )
                };
                let descriptor = dsts[0];
                assert_descriptor(
                    &tail[0],
                    DescriptorShape {
                        dsts: &[descriptor],
                        args: &[],
                        width: ImmExprRef::OperandWidth(0),
                        input_bits: &[],
                        output_bits: &[64],
                        identity,
                        input_roles: &input_roles,
                    },
                );
                assert!(matches!(tail[1], MicroOpRef::WriteOp { op: 0, src } if src == descriptor));
            }
            _ => unreachable!(),
        }
        assert_fallthrough(ops.last().expect("terminal operation"));
    }

    // RDMSR is #GP(0) unless CPL = 0; XGETBV is #UD without CR4.OSXSAVE.
    for (name, identity, slots, faults) in [
        ("RDMSR", "x86.rdmsr", 20, &["#GP"][..]),
        ("XGETBV", "x86.xgetbv", 6, &["#UD"][..]),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), slots, "{name} slots");
        let ops = after_checks(program.program.ops(), name, faults);
        let index = reg_read(&ops[0], 1);
        let MicroOpRef::OpaqueIntrinsic { dsts, .. } = &ops[1] else {
            panic!("{name}: expected the state boundary, got {:?}", ops[1])
        };
        let value = dsts[0];
        assert_descriptor(
            &ops[1],
            DescriptorShape {
                dsts: &[value],
                args: &[index],
                width: ImmExprRef::Lit(64),
                input_bits: &[32],
                output_bits: &[64],
                identity,
                input_roles: &[OpaqueInputRole::StateSelector],
            },
        );
        let MicroOpRef::Trunc {
            dst: low,
            a,
            w: ImmExprRef::Lit(32),
        } = ops[2]
        else {
            panic!("{name}: expected the low truncation, got {:?}", ops[2])
        };
        assert_eq!(a, value);
        let MicroOpRef::Const {
            dst: shift,
            val: ImmExprRef::Lit(32),
            w: ImmExprRef::Lit(64),
        } = ops[3]
        else {
            panic!("{name}: expected the shift amount, got {:?}", ops[3])
        };
        let MicroOpRef::BinOp {
            dst: shifted,
            op: architectura_core::BinOp::LShr,
            a,
            b,
            w: ImmExprRef::Lit(64),
        } = ops[4]
        else {
            panic!("{name}: expected the high shift, got {:?}", ops[4])
        };
        assert_eq!((a, b), (value, shift));
        let MicroOpRef::Trunc {
            dst: high,
            a,
            w: ImmExprRef::Lit(32),
        } = ops[5]
        else {
            panic!("{name}: expected the high truncation, got {:?}", ops[5])
        };
        assert_eq!(a, shifted);
        assert_reg_write(&ops[6], 0, low);
        assert_reg_write(&ops[7], 2, high);
        assert_fallthrough(&ops[8]);
    }

    // WRMSR is #GP(0) unless CPL = 0; XSETBV is #UD without CR4.OSXSAVE,
    // then #GP(0) unless CPL = 0.
    for (name, identity, faults) in [
        ("WRMSR", "x86.wrmsr", &["#GP"][..]),
        ("XSETBV", "x86.xsetbv", &["#UD", "#GP"][..]),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 17, "{name} slots");
        let ops = after_checks(program.program.ops(), name, faults);
        let index = reg_read(&ops[0], 1);
        let low = reg_read(&ops[1], 0);
        let high = reg_read(&ops[2], 2);
        assert_descriptor(
            &ops[3],
            DescriptorShape {
                dsts: &[],
                args: &[index, low, high],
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

    // MOV to/from CR and DR: #GP(0) unless CPL = 0, and for DR then #DB under
    // DR7.GD; a load crosses its opaque boundary before the register write.
    for (name, faults, boundary) in [
        ("MOV_FROM_CR", &["#GP"][..], None),
        ("MOV_TO_CR", &["#GP"][..], Some("x86.mov_to_cr")),
        ("MOV_FROM_DR", &["#GP", "#DB"][..], None),
        ("MOV_TO_DR", &["#GP", "#DB"][..], Some("x86.mov_to_dr")),
    ] {
        let ops = after_checks(route(&unit, name).program.ops(), name, faults);
        let MicroOpRef::ReadOp {
            dst: value,
            op: 1,
            w,
        } = &ops[0]
        else {
            panic!("{name}: expected the source read, got {:?}", ops[0])
        };
        assert_width(w, ImmExprRef::OperandWidth(0));
        let write = if let Some(identity) = boundary {
            let MicroOpRef::OpaqueIntrinsic {
                descriptor, args, ..
            } = &ops[1]
            else {
                panic!("{name}: expected the load boundary, got {:?}", ops[1])
            };
            assert_eq!(*args, &[*value]);
            let materialized = descriptor
                .materialize_with_limits(&[64], &[], &ResourceLimits::STANDARD)
                .expect("load boundary validates");
            assert_eq!(materialized.identity.name, identity);
            assert!(matches!(materialized.faults, OpaqueFaultBehavior::Unknown));
            assert!(materialized.volatile);
            &ops[2]
        } else {
            &ops[1]
        };
        assert!(
            matches!(write, MicroOpRef::WriteOp { op: 0, src } if src == value),
            "{name}: {write:?}"
        );
        assert_fallthrough(ops.last().expect("terminal operation"));
    }
}
