//! Asem parity for the bounded x86 privileged/system-state family.

use std::path::PathBuf;

use architectura_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{
    ApproximationDirection, ChoiceKinds, DeterminismClass, FidelityReasons, ObservableFacets,
    OpaqueControlBehavior, OpaqueFaultBehavior, OpaqueInputRole, OpaqueMemoryBehavior,
    OpaqueOutputRole, OpaqueOutputState, OpaqueReasonCode, OpaqueRegisterEffectKind,
    OpaqueRegisterTarget, RegisterId, ResourceLimits, SemanticCoverage, ValidationEvidence,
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
            MicroOpRef::TrapIf { kind, .. } | MicroOpRef::TrapIfCode { kind, .. } => {
                Some(kind.name)
            }
            _ => None,
        })
        .collect();
    assert_eq!(traps, faults, "{name} checks");
    let start = ops
        .iter()
        .rposition(|op| {
            matches!(
                op,
                MicroOpRef::TrapIf { .. } | MicroOpRef::TrapIfCode { .. }
            )
        })
        .map_or(0, |last| last + 1);
    assert!(
        !ops[..start].iter().any(|op| matches!(
            op,
            MicroOpRef::WriteReg { .. }
                | MicroOpRef::WriteRegCond { .. }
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
    identity: (&'a str, u32),
    input_roles: &'a [OpaqueInputRole],
}

pub(super) fn assert_msr_registers(descriptor: &architectura_core::OpaqueIntrinsic, writes: bool) {
    use OpaqueRegisterEffectKind::{ConservativeClobber, Read};

    let access = if writes { ConservativeClobber } else { Read };
    let mut expected: Vec<_> = [
        576, 577, 578, // FS, GS, and kernel GS bases
        733, 734, 735, 736, 737, 738, // CET controls and saved shadow-stack pointers
        742, 754, 755, 743, 744, 745, 746, 747, 748, 749, 750, // FRED and XFD state
        740, // interrupt shadow-stack table
    ]
    .into_iter()
    .map(|cid| (cid, 64, access))
    .collect();
    if writes {
        expected.extend([(739, 8, Read), (580, 1, ConservativeClobber)]);
    }
    assert_eq!(descriptor.registers.len(), expected.len());
    for (effect, (cid, bits, access)) in descriptor.registers.iter().zip(expected) {
        assert_eq!(effect.effect, access);
        assert!(
            matches!(effect.target, OpaqueRegisterTarget::Slice(register)
            if register.id == RegisterId::system(cid, 0) && register.bits == bits)
        );
    }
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
    assert_eq!(materialized.identity.name, identity.0);
    assert_eq!(materialized.identity.revision, identity.1);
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
    let mut facets = ObservableFacets::EXTERNAL
        .union(ObservableFacets::ORDERING)
        .union(ObservableFacets::FAULTS);
    if matches!(identity.0, "x86.rdmsr" | "x86.wrmsr") {
        assert_msr_registers(&materialized, identity.0 == "x86.wrmsr");
        facets = facets.union(ObservableFacets::REGISTERS);
    } else {
        assert!(materialized.registers.is_empty());
    }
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
    assert_eq!(materialized.fidelity.facets, facets);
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
    assert_eq!(unit.programs.len(), 37);
    for (name, symbol) in [
        ("XSETBV.arch", "XSETBV_ARCH"),
        ("XSETBV.arch.mpx", "XSETBV_ARCH_MPX"),
    ] {
        assert_eq!(route(&unit, name).symbol, symbol);
    }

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
                        identity: (identity, 0),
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
                        identity: (identity, 0),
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
                        identity: (identity, 0),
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
                        identity: (identity, 0),
                        input_roles: &input_roles,
                    },
                );
                assert!(matches!(tail[1], MicroOpRef::WriteOp { op: 0, src } if src == descriptor));
            }
            _ => unreachable!(),
        }
        assert_fallthrough(ops.last().expect("terminal operation"));
    }

    // RDMSR is #GP(0) unless CPL = 0.
    for (name, identity) in [("RDMSR", "x86.rdmsr"), ("RDMSR.mpx", "x86.rdmsr")] {
        let program = route(&unit, name);
        if name == "RDMSR" {
            assert_eq!(program.program.slot_count(), 20);
        }
        let ops = after_checks(program.program.ops(), name, &["#GP"]);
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
                identity: (identity, 0),
                input_roles: &[OpaqueInputRole::StateSelector],
            },
        );
        let (value, ops) = if name == "RDMSR.mpx" {
            let (select_index, selected_value, config) = ops[2..]
                .iter()
                .enumerate()
                .find_map(|(i, op)| match op {
                    MicroOpRef::Select { dst, a, b, .. } if *b == value => Some((i + 2, *dst, *a)),
                    _ => None,
                })
                .expect("RDMSR selects BNDCFGS or the opaque result");
            assert!(ops[2..select_index].iter().any(|op| matches!(
                op,
                MicroOpRef::ReadReg { dst, reg: RegRef::Named(register), w: ImmExprRef::Lit(64) }
                    if *dst == config && register.cid == 728
            )));
            (selected_value, &ops[select_index + 1..])
        } else {
            (value, &ops[2..])
        };
        let MicroOpRef::Trunc {
            dst: low,
            a,
            w: ImmExprRef::Lit(32),
        } = ops[0]
        else {
            panic!("{name}: expected the low truncation, got {:?}", ops[0])
        };
        assert_eq!(a, value);
        let MicroOpRef::Const {
            dst: shift,
            val: ImmExprRef::Lit(32),
            w: ImmExprRef::Lit(64),
        } = ops[1]
        else {
            panic!("{name}: expected the shift amount, got {:?}", ops[1])
        };
        let MicroOpRef::BinOp {
            dst: shifted,
            op: architectura_core::BinOp::LShr,
            a,
            b,
            w: ImmExprRef::Lit(64),
        } = ops[2]
        else {
            panic!("{name}: expected the high shift, got {:?}", ops[2])
        };
        assert_eq!((a, b), (value, shift));
        let MicroOpRef::Trunc {
            dst: high,
            a,
            w: ImmExprRef::Lit(32),
        } = ops[3]
        else {
            panic!("{name}: expected the high truncation, got {:?}", ops[3])
        };
        assert_eq!(a, shifted);
        assert_reg_write(&ops[4], 0, low);
        assert_reg_write(&ops[5], 2, high);
        assert_fallthrough(&ops[6]);
    }

    // WRMSR is #GP(0) unless CPL = 0.
    for (name, identity, projection_registers) in [
        ("WRMSR", ("x86.wrmsr", 0), &[][..]),
        ("WRMSR.mpx", ("x86.wrmsr", 1), &[728, 725][..]),
    ] {
        let program = route(&unit, name);
        let ops = after_checks(program.program.ops(), name, &["#GP"]);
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
        assert_fallthrough(ops.last().expect("terminal operation"));
    }

    let program = route(&unit, "XGETBV");
    let ops = program.program.ops();
    let tail = after_checks(ops, "XGETBV", &["#UD", "#GP"]);
    let index = ops
        .iter()
        .find_map(|op| match op {
            MicroOpRef::ReadReg {
                dst,
                reg: RegRef::Named(reg),
                w: ImmExprRef::Lit(32),
            } if reg.cid == 1 => Some(*dst),
            _ => None,
        })
        .expect("XGETBV reads ECX");
    let MicroOpRef::OpaqueIntrinsic { dsts, .. } = &tail[0] else {
        panic!("XGETBV must obtain machine-dependent XINUSE");
    };
    let in_use = dsts[0];
    assert_descriptor(
        &tail[0],
        DescriptorShape {
            dsts: &[in_use],
            args: &[index],
            width: ImmExprRef::Lit(64),
            input_bits: &[32],
            output_bits: &[64],
            identity: ("x86.xgetbv", 0),
            input_roles: &[OpaqueInputRole::StateSelector],
        },
    );
    let xcr0 = tail
        .iter()
        .find_map(|op| match op {
            MicroOpRef::ReadReg {
                dst,
                reg: RegRef::Named(reg),
                w: ImmExprRef::Lit(64),
            } if reg.cid == 753 => Some(*dst),
            _ => None,
        })
        .expect("XGETBV reads XCR0");
    assert!(tail.iter().any(|op| matches!(
        op,
        MicroOpRef::BinOp { op: architectura_core::BinOp::And, a, b, w: ImmExprRef::Lit(64), .. }
            if (*a, *b) == (xcr0, in_use)
    )));
    assert_fallthrough(tail.last().expect("terminal operation"));

    for (name, destinations) in [("XSETBV", &[753][..]), ("XSETBV.mpx", &[753, 730, 725][..])] {
        let program = route(&unit, name);
        let ops = program.program.ops();
        let boundary = ops
            .iter()
            .position(|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. }))
            .expect("XSETBV crosses a machine boundary");
        let inputs = after_checks(&ops[..boundary], name, &["#UD", "#GP"]);
        let args = [
            reg_read(&inputs[0], 1),
            reg_read(&inputs[1], 0),
            reg_read(&inputs[2], 2),
        ];
        assert_descriptor(
            &ops[boundary],
            DescriptorShape {
                dsts: &[],
                args: &args,
                width: ImmExprRef::Lit(1),
                input_bits: &[32, 32, 32],
                output_bits: &[],
                identity: ("x86.xsetbv", 0),
                input_roles: &[
                    OpaqueInputRole::StateSelector,
                    OpaqueInputRole::Value,
                    OpaqueInputRole::Value,
                ],
            },
        );
        let tail = after_checks(&ops[boundary + 1..], name, &["#GP"]);
        let writes: Vec<_> = tail
            .iter()
            .filter_map(|op| match op {
                MicroOpRef::WriteReg {
                    reg: RegRef::Named(reg),
                    ..
                } => Some(reg.cid),
                _ => None,
            })
            .collect();
        assert_eq!(writes.as_slice(), destinations);
        assert_fallthrough(tail.last().expect("terminal operation"));
    }

    // Both control-register transfers check CPL. The write crosses the
    // control-register boundary before committing the operand value.
    for (name, to_control) in [("MOV_FROM_CR", false), ("MOV_TO_CR", true)] {
        let ops = after_checks(route(&unit, name).program.ops(), name, &["#GP"]);
        let MicroOpRef::ReadOp {
            dst: value,
            op: 1,
            w,
        } = &ops[0]
        else {
            panic!("{name}: expected the source read, got {:?}", ops[0])
        };
        assert_width(w, ImmExprRef::OperandWidth(0));
        let write = if to_control {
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
            assert_eq!(materialized.identity.name, "x86.mov_to_cr");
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

    let ops = after_checks(
        route(&unit, "MOV_FROM_DR").program.ops(),
        "MOV_FROM_DR",
        &["#GP"],
    );
    let [MicroOpRef::StaticIf {
        pred:
            BuildPred::OperandRegisterInRange {
                op: 1,
                first,
                count: 2,
            },
        then: alias,
        els: direct,
    }, MicroOpRef::WriteOp { op: 0, src }, finish] = ops
    else {
        panic!("expected MOV_FROM_DR to select a debug register before the write: {ops:?}");
    };
    assert_eq!(*first, RegisterId::system(548, 0));
    let alias = after_checks(alias, "MOV_FROM_DR alias", &["#UD", "#DB"]);
    let direct = after_checks(direct, "MOV_FROM_DR direct", &["#DB"]);
    assert!(matches!(alias, [MicroOpRef::ReadReg {
        dst, reg: RegRef::RebasedOperand { operand: 1, base, from_cid: 548, count: 2, xor: 0 },
        w: ImmExprRef::OperandWidth(0),
    }] if dst == src && *base == RegisterId::system(550, 0)));
    assert!(matches!(direct, [MicroOpRef::ReadOp {
        dst, op: 1, w: ImmExprRef::OperandWidth(0),
    }] if dst == src));
    assert_fallthrough(finish);

    let ops = after_checks(
        route(&unit, "MOV_TO_DR").program.ops(),
        "MOV_TO_DR",
        &["#GP", "#DB"],
    );
    let [MicroOpRef::ReadOp {
        dst: value,
        op: 1,
        w: ImmExprRef::OperandWidth(0),
    }, MicroOpRef::StaticIf {
        pred:
            BuildPred::OperandRegisterInRange {
                op: 0,
                first,
                count: 2,
            },
        then: alias,
        els: direct,
    }, finish] = ops
    else {
        panic!("expected MOV_TO_DR to select an alias or direct write: {ops:?}");
    };
    assert_eq!(*first, RegisterId::system(548, 0));
    for path in [alias, direct] {
        let [.., boundary, _] = *path else {
            panic!("expected MOV_TO_DR boundary before the write: {path:?}");
        };
        assert_descriptor(
            boundary,
            DescriptorShape {
                dsts: &[],
                args: &[*value],
                width: ImmExprRef::Lit(1),
                input_bits: &[64],
                output_bits: &[],
                identity: ("x86.mov_to_dr", 0),
                input_roles: &[OpaqueInputRole::Value],
            },
        );
    }
    assert!(matches!(alias.last(), Some(MicroOpRef::WriteReg {
        reg: RegRef::RebasedOperand { operand: 0, base, from_cid: 548, count: 2, xor: 0 }, src,
        w: ImmExprRef::OperandWidth(0),
    }) if src == value && *base == RegisterId::system(550, 0)));
    assert!(matches!(direct.last(), Some(MicroOpRef::WriteOp { op: 0, src }) if src == value));
    assert_fallthrough(finish);
}
