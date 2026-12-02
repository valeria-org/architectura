//! What the authored semantics say, checked through the action recorder.
//!
//! Each test assembles a tiny body against a real method's context (the
//! fixture's `IndirectAdd`, two `int32` arguments returning `int32`),
//! normalizes it, lifts one instruction, and inspects the recorded actions
//! and the returned control transfer.

use architectura::cil::{lift, CilFunction, CilModule, Route, CIL32, CIL64, CIL_MANIFEST};
use architectura::record::{ActionRecorder, SemanticAction};
use architectura_core::mode::{CpuMode, ModeProfile};
use architectura_core::{
    BinaryMode, ControlTransferKind, InsnView, LiftCtx, NoState, SemanticControl,
};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/cil/fixtures/{name}.dll",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// A tiny-header body around `code`, borrowed from `IndirectAdd`'s context.
fn assemble(module: &CilModule<'_>, code: &'static [u8], mode: CpuMode) -> CilFunction {
    let rid = module.methods_named("IndirectAdd")[0];
    let mut body = module.method_body(rid, mode).expect("admitted");
    let mut bytes = vec![((code.len() as u8) << 2) | 0x2];
    bytes.extend_from_slice(code);
    let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    body.body = architectura::cil::cildec::MethodBody::parse(leaked, body.body.code_rva).unwrap();
    CilFunction::normalize(module, &body).unwrap_or_else(|e| panic!("{e}"))
}

struct Lifted {
    actions: Vec<SemanticAction>,
    control: SemanticControl<architectura::record::ValueRef>,
}

fn lift_at(function: &CilFunction, index: usize, mode: CpuMode) -> Lifted {
    let insn = &function.instructions()[index];
    let mut recorder = ActionRecorder::new();
    let mut state = NoState;
    let mut context = LiftCtx {
        emitter: &mut recorder,
        arch: &CIL_MANIFEST,
        mode,
        profile: ModeProfile::flat(architectura::cil::pointer_bits(mode).unwrap()),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control =
        lift(&mut context, insn).unwrap_or_else(|e| panic!("{} lifts: {e}", insn.route()));
    Lifted {
        actions: recorder.actions().to_vec(),
        control,
    }
}

fn traps(actions: &[SemanticAction]) -> Vec<String> {
    actions
        .iter()
        .filter_map(|action| match action {
            SemanticAction::TrapIf { kind, .. } => Some(kind.name.to_string()),
            _ => None,
        })
        .collect()
}

// ldc.i4.7; ldc.i4.3; <op>; ret  (the method returns int32)
fn binary(op: u8) -> &'static [u8] {
    Box::leak(vec![0x1d, 0x19, op, 0x2a].into_boxed_slice())
}

#[test]
fn division_raises_both_partial_faults_and_still_falls_through() {
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    let cases: [(u8, Route, &[&str]); 4] = [
        (
            0x5b,
            Route::Binary(
                architectura::cil::route::BinOp::Div,
                architectura::cil::route::W::W32,
                architectura::cil::route::Ext::None,
            ),
            &["System.DivideByZeroException", "System.ArithmeticException"],
        ),
        (
            0x5c,
            Route::Binary(
                architectura::cil::route::BinOp::DivUn,
                architectura::cil::route::W::W32,
                architectura::cil::route::Ext::None,
            ),
            &["System.DivideByZeroException"],
        ),
        (
            0x5d,
            Route::Binary(
                architectura::cil::route::BinOp::Rem,
                architectura::cil::route::W::W32,
                architectura::cil::route::Ext::None,
            ),
            &["System.DivideByZeroException", "System.ArithmeticException"],
        ),
        (
            0x58,
            Route::Binary(
                architectura::cil::route::BinOp::Add,
                architectura::cil::route::W::W32,
                architectura::cil::route::Ext::None,
            ),
            &[],
        ),
    ];
    for (opcode, route, expected) in cases {
        let function = assemble(&module, binary(opcode), CIL64);
        assert_eq!(function.instructions()[2].route(), route);
        let lifted = lift_at(&function, 2, CIL64);
        assert_eq!(traps(&lifted.actions), expected, "{route}");
        assert_eq!(lifted.control.kind(), ControlTransferKind::Fallthrough);
    }
}

#[test]
fn overflow_checked_arithmetic_raises_overflow_exception() {
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    for (opcode, name) in [
        (0xd6, "add.ovf"),
        (0xd7, "add.ovf.un"),
        (0xd8, "mul.ovf"),
        (0xd9, "mul.ovf.un"),
        (0xda, "sub.ovf"),
        (0xdb, "sub.ovf.un"),
    ] {
        let function = assemble(&module, binary(opcode), CIL32);
        let lifted = lift_at(&function, 2, CIL32);
        assert_eq!(
            traps(&lifted.actions),
            ["System.OverflowException"],
            "{name}"
        );
    }
}

#[test]
fn shifts_by_a_count_at_or_above_the_width_are_unspecified_not_masked() {
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    let function = assemble(&module, binary(0x62), CIL32); // shl
    let lifted = lift_at(&function, 2, CIL32);
    assert!(traps(&lifted.actions).is_empty());
    assert!(
        lifted
            .actions
            .iter()
            .any(|a| matches!(a, SemanticAction::Choice { .. })),
        "an out-of-range count selects an unspecified value: {:?}",
        lifted.actions
    );
    assert!(lifted
        .actions
        .iter()
        .any(|a| matches!(a, SemanticAction::Select { .. })));
}

#[test]
fn checked_narrowing_conversions_test_the_target_range() {
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    // ldc.i4.7; conv.ovf.u1; ret
    let function = assemble(&module, &[0x1d, 0xb4, 0x2a], CIL64);
    assert_eq!(
        function.instructions()[1].route().to_string(),
        "CONV_OVF_32_U1"
    );
    let lifted = lift_at(&function, 1, CIL64);
    assert_eq!(
        traps(&lifted.actions),
        ["System.OverflowException", "System.OverflowException"]
    );

    // conv.ovf.i8 from an int32 cannot overflow: no trap at all.
    let function = assemble(&module, &[0x1d, 0xb9, 0x69, 0x2a], CIL64); // conv.ovf.i8; conv.i4
    let lifted = lift_at(&function, 1, CIL64);
    assert!(traps(&lifted.actions).is_empty());

    // conv.ovf.u1.un treats the source as unsigned: only the upper bound.
    let function = assemble(&module, &[0x1d, 0x86, 0x2a], CIL64);
    assert_eq!(
        function.instructions()[1].route().to_string(),
        "CONV_OVF_32_U1_UN"
    );
    let lifted = lift_at(&function, 1, CIL64);
    assert_eq!(traps(&lifted.actions), ["System.OverflowException"]);
}

#[test]
fn control_instructions_return_their_transfer_kind() {
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");

    // ldc.i4.1; brtrue.s L; ldc.i4.0; ret; L: ldc.i4.1; ret
    let function = assemble(&module, &[0x17, 0x2d, 0x02, 0x16, 0x2a, 0x17, 0x2a], CIL64);
    assert_eq!(function.instructions()[1].route().to_string(), "BRTRUE_32");
    let lifted = lift_at(&function, 1, CIL64);
    assert_eq!(lifted.control.kind(), ControlTransferKind::Branch);

    // ldc.i4.1; ret  -> the return value is exposed in CIL_RET.
    let function = assemble(&module, &[0x17, 0x2a], CIL64);
    let lifted = lift_at(&function, 1, CIL64);
    assert_eq!(lifted.control.kind(), ControlTransferKind::Return);
    assert!(lifted.actions.iter().any(|a| matches!(
        a,
        SemanticAction::WriteReg { reg, .. } if reg.id.cid == architectura::cil::CIL_RET.id.cid
    )));

    // ldnull; throw  -> a terminal trap carrying the object in CIL_EXC.
    let function = assemble(&module, &[0x14, 0x7a], CIL64);
    let lifted = lift_at(&function, 1, CIL64);
    assert_eq!(lifted.control.kind(), ControlTransferKind::Trap);
    assert!(lifted.actions.iter().any(|a| matches!(
        a,
        SemanticAction::WriteReg { reg, .. } if reg.id.cid == architectura::cil::CIL_EXCEPTION.id.cid
    )));

    // ldc.i4.1; br.s +0; ret -> a direct jump.
    let function = assemble(&module, &[0x17, 0x2b, 0x00, 0x2a], CIL64);
    let lifted = lift_at(&function, 1, CIL64);
    assert_eq!(lifted.control.kind(), ControlTransferKind::Jump);
}

#[test]
fn calls_link_the_return_address_and_transfer() {
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    // The fixture's IndirectAdd body itself: ldarg.0; ldarg.1; ldftn; calli; ret.
    let rid = module.methods_named("IndirectAdd")[0];
    let body = module.method_body(rid, CIL64).expect("admitted");
    let function = CilFunction::normalize(&module, &body).expect("normalizes");
    let (index, insn) = function
        .instructions()
        .iter()
        .enumerate()
        .find(|(_, i)| matches!(i.route(), Route::Call { .. }))
        .expect("has a call");
    assert!(insn.route().to_string().starts_with("CALLI_I3_O1"));
    let lifted = lift_at(&function, index, CIL64);
    assert_eq!(lifted.control.kind(), ControlTransferKind::Call);
    assert!(lifted.actions.iter().any(|a| matches!(
        a,
        SemanticAction::WriteReg { reg, .. } if reg.id.cid == architectura::cil::CIL_STACK_POINTER.id.cid
    )));

    // A direct call to an in-module method carries its code address and is
    // a direct transfer.
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let rid = module.methods_named("Sum")[0];
    let body = module.method_body(rid, CIL32).expect("admitted");
    let function = CilFunction::normalize(&module, &body).expect("normalizes");
    let mut saw_external = false;
    for (index, insn) in function.instructions().iter().enumerate() {
        if let Route::Call { direct, .. } = insn.route() {
            let lifted = lift_at(&function, index, CIL32);
            assert_eq!(lifted.control.kind(), ControlTransferKind::Call);
            if !direct {
                saw_external = true;
            }
        }
    }
    assert!(saw_external, "Sum calls Array.GetLength, which is external");
}

#[test]
fn constants_and_slot_loads_emit_their_writes() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let rid = module.methods_named("Wide")[0];
    let body = module.method_body(rid, CIL64).expect("admitted");
    let function = CilFunction::normalize(&module, &body).expect("normalizes");
    for (index, insn) in function.instructions().iter().enumerate() {
        if matches!(insn.route(), Route::LdcI64 | Route::LdcR4 | Route::LdcR8) {
            let lifted = lift_at(&function, index, CIL64);
            assert!(
                lifted
                    .actions
                    .iter()
                    .any(|a| matches!(a, SemanticAction::WriteReg { .. })),
                "{}: {:?}",
                insn.route(),
                lifted.actions
            );
            assert_eq!(lifted.control.kind(), ControlTransferKind::Fallthrough);
        }
    }
}
