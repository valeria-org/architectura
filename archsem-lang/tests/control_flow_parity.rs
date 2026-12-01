//! Exact stream checks for the x86 near control-flow family.
//!
//! CALL/RET/LOOP preserve the handwritten slot and action ordering.  The
//! handwritten LOOPcc programs use `EvalCond(Cond::Eq/Ne)`; Asem currently has
//! no literal condition-source expression, so LOOPE/LOOPNE read the typed ZF
//! flag directly (and invert it for LOOPNE).  That is architecturally exact,
//! but intentionally exposes the small extra value stream in those two routes.
//! CALL additionally preserves the compound operation/memory/completion partition.

use std::path::PathBuf;

use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, TargetSpecRef};
use archsem_core::{BinOp, CmpOp, CompoundMemberRole, CompoundMemberSpec, RegisterId};
use archsem_lang::RouteKind;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn compiled() -> archsem_lang::CompiledUnit {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/control_flow.asem"))
        .expect("read control_flow.asem");
    archsem_lang::compile_with_loader(
        "control_flow.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "control_flow.asem",
            &root.join("semantics/x86/control_flow.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "control_flow.asem must compile and verify:\n{}",
            diagnostics.render()
        )
    })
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

fn assert_rcx_read(op: &MicroOpRef<'_>, dst: u16) {
    assert!(matches!(
        op,
        MicroOpRef::ReadReg {
            dst: actual,
            reg: RegRef::Named(register),
            w: ImmExprRef::AddrWidth,
        } if *actual == dst && *register == RegisterId::physical(1, 0)
    ));
}

fn assert_rcx_write(op: &MicroOpRef<'_>, src: u16) {
    assert!(matches!(
        op,
        MicroOpRef::WriteReg {
            reg: RegRef::Named(register),
            src: actual,
            w: ImmExprRef::AddrWidth,
        } if *actual == src && *register == RegisterId::physical(1, 0)
    ));
}

fn assert_direct_loop_branch(op: &MicroOpRef<'_>, cond: u16) {
    assert!(matches!(
        op,
        MicroOpRef::Return(EffectSpecRef::Branch {
            cond: actual,
            taken: TargetSpecRef::Direct(ImmExprRef::ImmOfOperand(0)),
            delay_slots: 0,
            annul: archsem_core::AnnulRule::None,
        }) if *actual == cond
    ));
}

#[test]
fn control_flow_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/control_flow.asem"))
        .expect("read control_flow.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/control_flow_programs.rs"))
            .expect("read control_flow_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "control_flow.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "control_flow.asem",
            &root.join("semantics/x86/control_flow.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| panic!("control_flow.asem must emit:\n{}", diagnostics.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in control_flow module differs from the Asem compiler output"
    );
}

#[test]
fn call_preserves_target_read_push_and_call_order() {
    let unit = compiled();
    let program = route(&unit, "CALL");
    assert_eq!(program.route_kind, RouteKind::Ordinary);

    // Assert ordering and shared values rather than the allocator's choice of slots.
    let [MicroOpRef::Const {
        dst: link,
        val: ImmExprRef::NextAddr,
        w: ImmExprRef::DstWidth,
    }, MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsImmediate(0),
        then: immediate,
        els: indirect,
    }, MicroOpRef::ReadReg {
        dst: sp,
        reg: RegRef::StackPointer,
        w: ImmExprRef::AddrWidth,
    }, MicroOpRef::Const {
        dst: bytes,
        val: ImmExprRef::Shr(ImmExprRef::DstWidth, ImmExprRef::Lit(3)),
        w: ImmExprRef::AddrWidth,
    }, MicroOpRef::BinOp {
        dst: new_sp,
        op: BinOp::Sub,
        a,
        b,
        w: ImmExprRef::AddrWidth,
    }, MicroOpRef::Store {
        addr,
        src: stored_link,
    }, MicroOpRef::WriteReg {
        reg: RegRef::StackPointer,
        src: committed_sp,
        w: ImmExprRef::AddrWidth,
    }, MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsImmediate(0),
        then: call_direct,
        els: call_indirect,
    }] = program.program.ops()
    else {
        panic!("CALL must resolve the target, push the return address, then transfer");
    };
    assert_eq!((a, b), (sp, bytes));
    assert_eq!((addr, committed_sp, stored_link), (new_sp, new_sp, link));
    let [MicroOpRef::Const {
        dst: target,
        val: ImmExprRef::ImmOfOperand(0),
        w: ImmExprRef::AddrWidth,
    }] = immediate
    else {
        panic!("missing direct target");
    };
    let [MicroOpRef::StaticIf {
        pred: BuildPred::OperandWidthGe { op: 0, n: 32 },
        then: wide,
        els: narrow,
    }] = indirect
    else {
        panic!("CALL must size the indirect target by its operand width");
    };
    assert!(matches!(
        wide, [MicroOpRef::ReadOp { dst, op: 0, w: ImmExprRef::OperandWidth(0) }] if dst == target
    ));
    assert!(matches!(
        narrow, [MicroOpRef::ReadOp { dst, op: 0, w: ImmExprRef::AddrWidth }] if dst == target
    ));
    assert!(matches!(
        call_direct,
        [MicroOpRef::Return(EffectSpecRef::Call {
            target: TargetSpecRef::Direct(ImmExprRef::ImmOfOperand(0)),
            link: saved,
            timing: archsem_core::LinkTiming::BeforeTransfer,
        })] if saved == link
    ));
    assert!(matches!(
        call_indirect,
        [MicroOpRef::Return(EffectSpecRef::Call {
            target: TargetSpecRef::Indirect(dst),
            link: saved,
            timing: archsem_core::LinkTiming::BeforeTransfer,
        })] if dst == target && saved == link
    ));
}

/// CALL's compound phases must reach the generated program.
///
/// A CALL without this partition lifts without its ordered bundle even when
/// the operations themselves remain in the right order.
#[test]
fn call_declares_its_compound_phases() {
    let unit = compiled();
    let program = route(&unit, "CALL");
    let compound = program.program.as_program().compound_instruction().unwrap();
    assert_eq!(
        compound.members,
        &[
            CompoundMemberSpec::new(CompoundMemberRole::Operation { index: 0 }, 0, 4),
            CompoundMemberSpec::new(CompoundMemberRole::MemoryAccess { index: 0 }, 5, 5),
            CompoundMemberSpec::new(CompoundMemberRole::Completion, 6, 7),
        ],
        "CALL must declare operation/memory/completion phases covering all 8 ops"
    );
}

#[test]
fn ret_preserves_load_then_stack_release_order_and_width() {
    let unit = compiled();
    let program = route(&unit, "RET");
    assert_eq!(program.route_kind, RouteKind::Ordinary);
    assert_eq!(program.program.slot_count(), 5);

    // The popped slot is the operand size; the stack arithmetic stays at the
    // stack width. A 16-bit slot is zero-extended to the PC width; a wider slot
    // is the full new instruction pointer (`66 C3` in 16-bit code loads EIP).
    let ops = program.program.ops();
    let MicroOpRef::StaticIf { pred, then, els } = &ops[4] else {
        panic!("RET must keep the optional immediate release in a static branch")
    };
    assert!(matches!(pred, BuildPred::OperandCountGe(1)));
    assert!(els.is_empty());
    let MicroOpRef::StaticIf {
        pred: resize_pred,
        then: resize,
        els: keep,
    } = &ops[6]
    else {
        panic!("RET must resize only a 16-bit return slot")
    };
    assert!(matches!(resize_pred, BuildPred::DstWidthEq(16)));
    assert!(keep.is_empty());
    assert!(matches!(
        resize,
        [MicroOpRef::VecResize {
            dst: 1,
            a: 1,
            from: ImmExprRef::DstWidth,
            to: ImmExprRef::AddrWidth,
            lanes: ImmExprRef::Lit(1),
            signed: false,
        }]
    ));
    assert!(matches!(
        ops,
        [
            MicroOpRef::ReadReg {
                dst: 0,
                reg: RegRef::StackPointer,
                w: ImmExprRef::AddrWidth,
            },
            MicroOpRef::Load {
                dst: 1,
                addr: 0,
                w: ImmExprRef::DstWidth,
            },
            MicroOpRef::Const {
                dst: 2,
                val: ImmExprRef::Shr(ImmExprRef::DstWidth, ImmExprRef::Lit(3)),
                w: ImmExprRef::AddrWidth,
            },
            MicroOpRef::BinOp {
                dst: 3,
                op: BinOp::Add,
                a: 0,
                b: 2,
                w: ImmExprRef::AddrWidth,
            },
            MicroOpRef::StaticIf { .. },
            MicroOpRef::WriteReg {
                reg: RegRef::StackPointer,
                src: 3,
                w: ImmExprRef::AddrWidth,
            },
            MicroOpRef::StaticIf { .. },
            MicroOpRef::Return(EffectSpecRef::Ret(Some(1))),
        ]
    ));
    assert!(matches!(
        then,
        [
            MicroOpRef::ReadOp {
                dst: 4,
                op: 0,
                w: ImmExprRef::AddrWidth,
            },
            MicroOpRef::BinOp {
                dst: 3,
                op: BinOp::Add,
                a: 3,
                b: 4,
                w: ImmExprRef::AddrWidth,
            },
        ]
    ));
}

#[test]
fn loop_variants_decrement_rcx_before_the_terminal_branch() {
    let unit = compiled();
    for (name, expected_slots, expected_condition) in
        [("LOOP", 5, 4), ("LOOPE", 7, 6), ("LOOPNE", 9, 8)]
    {
        let program = route(&unit, name);
        assert_eq!(program.route_kind, RouteKind::Ordinary, "{name} route kind");
        assert_eq!(program.program.slot_count(), expected_slots, "{name} slots");
        let ops = program.program.ops();
        assert_rcx_read(&ops[0], 0);
        assert!(matches!(
            ops[1],
            MicroOpRef::Const {
                dst: 1,
                val: ImmExprRef::Lit(1),
                w: ImmExprRef::AddrWidth,
            }
        ));
        assert!(matches!(
            ops[2],
            MicroOpRef::BinOp {
                dst: 2,
                op: BinOp::Sub,
                a: 0,
                b: 1,
                w: ImmExprRef::AddrWidth,
            }
        ));
        assert_rcx_write(&ops[3], 2);
        assert!(matches!(
            ops[4],
            MicroOpRef::Const {
                dst: 3,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::AddrWidth,
            }
        ));
        assert!(matches!(
            ops[5],
            MicroOpRef::Cmp {
                dst: 4,
                op: CmpOp::Ne,
                a: 2,
                b: 3,
            }
        ));

        match name {
            "LOOP" => assert_direct_loop_branch(&ops[6], expected_condition),
            "LOOPE" => {
                assert!(matches!(
                    ops[6],
                    MicroOpRef::ReadReg {
                        dst: 5,
                        reg: RegRef::Named(register),
                        w: ImmExprRef::Lit(1),
                    } if register == RegisterId::flag(4, 0)
                ));
                assert!(matches!(
                    ops[7],
                    MicroOpRef::BinOp {
                        dst: 6,
                        op: BinOp::And,
                        a: 4,
                        b: 5,
                        w: ImmExprRef::Lit(1),
                    }
                ));
                assert_direct_loop_branch(&ops[8], expected_condition);
            }
            "LOOPNE" => {
                assert!(matches!(
                    ops[6],
                    MicroOpRef::ReadReg {
                        dst: 5,
                        reg: RegRef::Named(register),
                        w: ImmExprRef::Lit(1),
                    } if register == RegisterId::flag(4, 0)
                ));
                assert!(matches!(
                    ops[7],
                    MicroOpRef::Const {
                        dst: 6,
                        val: ImmExprRef::Lit(1),
                        w: ImmExprRef::Lit(1),
                    }
                ));
                assert!(matches!(
                    ops[8],
                    MicroOpRef::BinOp {
                        dst: 7,
                        op: BinOp::Xor,
                        a: 5,
                        b: 6,
                        w: ImmExprRef::Lit(1),
                    }
                ));
                assert!(matches!(
                    ops[9],
                    MicroOpRef::BinOp {
                        dst: 8,
                        op: BinOp::And,
                        a: 4,
                        b: 7,
                        w: ImmExprRef::Lit(1),
                    }
                ));
                assert_direct_loop_branch(&ops[10], expected_condition);
            }
            _ => unreachable!(),
        }
    }
}
