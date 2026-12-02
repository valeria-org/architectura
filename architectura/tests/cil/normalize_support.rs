//! Evaluation-stack normalization over the two committed fixtures.
//!
//! The sweep is the important test: every admitted body in both images must
//! normalize, which means every reachable instruction has a consistent stack
//! shape and a route. The targeted tests then pin the routes and operand
//! shapes the ASEM programs will be authored against.

use architectura::cil::route::{BinOp, CallKind, CmpOp, ConvTarget, Ext, MemKind, SlotLoad, W};
use architectura::cil::{
    lift, CilDecodeError, CilDecoder, CilFunction, CilModule, CilModuleError, FrameSlot, Route,
    CIL32, CIL64, CIL_MANIFEST, STACK_REGISTER_BASE,
};
use architectura::record::ActionRecorder;
use architectura_core::decoder::Decoder;
use architectura_core::mode::{CpuMode, ModeProfile};
use architectura_core::operand::OperandView;
use architectura_core::{BinaryMode, InsnView, LiftCtx, NoState, ResourceLimits};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!(
        "{}/tests/cil/fixtures/{name}.dll",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn normalize(module: &CilModule<'_>, name: &str, mode: CpuMode) -> CilFunction {
    let rids = module.methods_named(name);
    assert_eq!(rids.len(), 1, "expected exactly one method named {name}");
    let body = module.method_body(rids[0], mode).expect("admitted");
    CilFunction::normalize(module, &body).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn routes(function: &CilFunction) -> Vec<Route> {
    function.instructions().iter().map(|i| i.route()).collect()
}

fn register_cids(insn: &architectura::cil::CilInsn) -> Vec<(u32, u16)> {
    insn.operands()
        .iter()
        .filter_map(|o| match o {
            OperandView::Register(r) => Some((r.id.cid, r.bits)),
            _ => None,
        })
        .collect()
}

#[test]
fn every_admitted_body_in_both_fixtures_normalizes_in_both_modes() {
    let mut normalized = 0;
    for name in ["Features", "IlFeatures"] {
        let bytes = fixture(name);
        let module = CilModule::parse(&bytes).expect("parse");
        for rid in module.methods() {
            for mode in [CIL32, CIL64] {
                let body = match module.method_body(rid, mode) {
                    Ok(body) => body,
                    Err(CilModuleError::UnsupportedBody { .. }) => continue,
                    Err(other) => panic!("{name} method {}: {other}", rid.get()),
                };
                let function = CilFunction::normalize(&module, &body)
                    .unwrap_or_else(|e| panic!("{name}::{}: {e}", body.method.name));
                // Instruction bytes tile the body: every reachable instruction
                // has an address, and nothing unreachable overlaps one.
                for insn in function.instructions() {
                    assert!(insn.byte_len() > 0);
                    assert!(insn.operand_width() > 0);
                    assert_eq!(
                        function.instruction_at(insn.address()).map(|i| i.offset()),
                        Some(insn.offset())
                    );
                }
                assert!(
                    function.unreachable_offsets().is_empty(),
                    "{name}::{}: compiler output has no dead code, found {:?}",
                    body.method.name,
                    function.unreachable_offsets()
                );
                assert!(usize::from(function.max_depth()) <= usize::from(body.body.max_stack));
                normalized += 1;
            }
        }
    }
    assert!(normalized > 60, "normalized {normalized} bodies");
}

#[test]
fn constants_and_arithmetic_pick_concrete_widths() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");

    // `Wide()` returns (long, float, double).
    let function = normalize(&module, "Wide", CIL64);
    let r = routes(&function);
    assert!(r.contains(&Route::LdcI64));
    assert!(r.contains(&Route::LdcR4));
    assert!(r.contains(&Route::LdcR8));
    // The tuple is a value type constructed by newobj on a TypeSpec.
    assert!(r.iter().any(|route| matches!(
        route,
        Route::Call {
            kind: CallKind::Newobj,
            args: 3,
            ret: true,
            ..
        }
    )));

    // `Sum(int[,] grid)` adds int32s and compares them.
    let function = normalize(&module, "Sum", CIL32);
    let r = routes(&function);
    assert!(r.contains(&Route::Binary(BinOp::Add, W::W32, Ext::None)));
    assert!(r
        .iter()
        .any(|route| matches!(route, Route::BrCmp(_, W::W32, Ext::None))));
    // The multi-dimensional element read is a call to the array's own Get.
    assert!(r.iter().any(|route| matches!(
        route,
        Route::Call {
            kind: CallKind::Call,
            args: 3,
            ret: true,
            ..
        }
    )));
}

#[test]
fn stack_slots_are_depth_indexed_registers() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    // `Ladder` starts with `ldarg.0; switch`. Loading arg 0 writes depth 0.
    let function = normalize(&module, "Ladder", CIL32);
    let first = &function.instructions()[0];
    assert_eq!(first.route(), Route::LdSlot(SlotLoad::Same(W::W32)));
    assert_eq!(first.depth_in(), 0);
    let regs = register_cids(first);
    assert_eq!(regs[0], (STACK_REGISTER_BASE, 32), "result is stack slot 0");
    assert_eq!(
        regs[1],
        (architectura::cil::ARG_REGISTER_BASE, 32),
        "source is arg 0"
    );

    let switch = &function.instructions()[1];
    assert_eq!(switch.route(), Route::Switch { cases: 13 });
    assert_eq!(switch.depth_in(), 1);
    let targets = switch
        .operands()
        .iter()
        .filter(|o| matches!(o, OperandView::Immediate(_)))
        .count();
    assert!(
        targets >= 13,
        "the ladder has at least 13 cases, got {targets}"
    );
    // Every case then loads a constant and returns it.
    assert!(routes(&function).contains(&Route::LdcI32));
    assert!(routes(&function).contains(&Route::Ret(true)));
}

#[test]
fn conversions_and_indirect_stores_through_byref_arguments() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    // `Conversions(double value, out long, out uint, out float)`
    let function = normalize(&module, "Conversions", CIL64);
    let r = routes(&function);
    assert!(r.contains(&Route::Conv {
        from: W::F,
        to: ConvTarget::I8,
        ovf: false,
        un: false
    }));
    assert!(r.contains(&Route::Conv {
        from: W::F,
        to: ConvTarget::U4,
        ovf: false,
        un: false
    }));
    assert!(r.contains(&Route::Conv {
        from: W::F,
        to: ConvTarget::R4,
        ovf: false,
        un: false
    }));
    assert!(r.contains(&Route::Stind(MemKind::I64, false)));
    assert!(r.contains(&Route::Stind(MemKind::I32, false)));
    assert!(r.contains(&Route::Stind(MemKind::R4, false)));
    // A store through a byref carries a memory operand based on the pointer slot.
    let store = function
        .instructions()
        .iter()
        .find(|i| i.route() == Route::Stind(MemKind::I64, false))
        .unwrap();
    assert!(matches!(
        store.operands()[0],
        OperandView::Memory(ref m) if m.size_bits == 64 && m.base.is_some()
    ));

    // Checked narrowing.
    let function = normalize(&module, "CheckedNarrow", CIL32);
    assert!(routes(&function).contains(&Route::Conv {
        from: W::W32,
        to: ConvTarget::U1,
        ovf: true,
        un: false
    }));
    let function = normalize(&module, "CheckedNarrowUnsigned", CIL32);
    assert!(routes(&function).contains(&Route::Conv {
        from: W::W32,
        to: ConvTarget::I2,
        ovf: true,
        un: true
    }));
}

#[test]
fn pointers_pinned_locals_and_ldind() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    // `FirstByte`: pin the array, load a byte through the pointer, compare to null.
    let function = normalize(&module, "FirstByte", CIL64);
    let r = routes(&function);
    assert!(r.contains(&Route::Ldind(MemKind::U1, false)));
    assert!(r.iter().any(
        |route| matches!(route, Route::Compare(CmpOp::Ceq, W::W64, _))
            || matches!(route, Route::BrCond { w: W::W64, .. })
            || matches!(route, Route::BrCmp(_, W::W64, _))
    ));

    // `Swap(int* left, ref int right)`: loads and stores through both.
    let function = normalize(&module, "Swap", CIL32);
    let r = routes(&function);
    assert!(r.contains(&Route::Ldind(MemKind::I32, false)));
    assert!(r.contains(&Route::Stind(MemKind::I32, false)));
}

#[test]
fn address_taken_arguments_are_spilled_to_the_frame() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    // `Describe<T>(T value)` calls `value.ToString()` through `ldarga` +
    // `constrained. callvirt`.
    let function = normalize(&module, "Describe", CIL64);
    assert_eq!(function.frame().len(), 1);
    assert_eq!(function.frame()[0].slot, FrameSlot::Arg(0));
    assert_eq!(function.frame()[0].offset, 0);
    let r = routes(&function);
    assert!(r.contains(&Route::FrameAddr));
    assert!(r.iter().any(|route| matches!(
        route,
        Route::Call {
            kind: CallKind::Callvirt,
            constrained: true,
            args: 1,
            ret: true,
            ..
        }
    )));
    // The constrained call carries both the method and the type token.
    let call = function
        .instructions()
        .iter()
        .find(|i| {
            matches!(
                i.route(),
                Route::Call {
                    constrained: true,
                    ..
                }
            )
        })
        .unwrap();
    let immediates = call
        .operands()
        .iter()
        .filter(|o| matches!(o, OperandView::Immediate(_)))
        .count();
    assert_eq!(immediates, 2);

    // A method that never takes an address has an empty frame.
    let function = normalize(&module, "Ladder", CIL64);
    assert!(function.frame().is_empty());
}

#[test]
fn exception_regions_seed_handlers_and_leave_clears_the_stack() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let function = normalize(&module, "NestedFinally", CIL64);
    let r = routes(&function);
    assert!(r.contains(&Route::Leave));
    assert!(r.contains(&Route::Endfinally));

    let function = normalize(&module, "Filtered", CIL64);
    let r = routes(&function);
    assert!(r.contains(&Route::Endfilter));
    assert!(r.contains(&Route::Throw));
    assert!(r.contains(&Route::Endfinally));
    assert!(r.contains(&Route::Isinst));
    // A catch handler starts with the exception object at depth 0; the C#
    // filter first tests it with isinst, whose input is slot 0.
    let isinst = function
        .instructions()
        .iter()
        .find(|i| i.route() == Route::Isinst)
        .unwrap();
    assert_eq!(isinst.depth_in(), 1);
    assert_eq!(register_cids(isinst)[1].0, STACK_REGISTER_BASE);

    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    for name in ["WithFault", "NestedRegions"] {
        let function = normalize(&module, name, CIL64);
        assert!(routes(&function).contains(&Route::Endfinally), "{name}");
    }
}

#[test]
fn calli_and_vararg_calls_count_every_stack_input() {
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    let function = normalize(&module, "IndirectAdd", CIL64);
    assert!(routes(&function).iter().any(|route| matches!(
        route,
        Route::Call {
            kind: CallKind::Calli,
            args: 3,
            ret: true,
            ..
        }
    )));
    // `CallVararg` passes fixed and vararg parameters; both count.
    let function = normalize(&module, "CallVararg", CIL64);
    let call = routes(&function)
        .into_iter()
        .find(|route| {
            matches!(
                route,
                Route::Call {
                    kind: CallKind::Call,
                    ..
                }
            )
        })
        .unwrap();
    let Route::Call { args, .. } = call else {
        unreachable!()
    };
    assert!(
        args >= 2,
        "vararg call consumes fixed and extra arguments, got {args}"
    );
    // `VarargSum` reads them back through `arglist`.
    let function = normalize(&module, "VarargSum", CIL64);
    assert!(routes(&function).contains(&Route::Arglist));
}

#[test]
fn the_decoder_adapter_serves_reachable_instructions_only() {
    let bytes = fixture("Features");
    let module = CilModule::parse(&bytes).expect("parse");
    let function = normalize(&module, "Ladder", CIL64);
    let base = function.code_base();
    let last = function.instructions().last().unwrap().next_address();
    let decoder = CilDecoder::new(function);
    let context = architectura_core::DecodeContext::for_manifest(
        &CIL_MANIFEST,
        CIL64,
        architectura_core::EnabledFeatures::empty(),
        architectura_core::decoder::NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let outcome = decoder.decode(&[0], base, &context).unwrap();
    assert_eq!(
        outcome.instruction.route(),
        Route::LdSlot(SlotLoad::Same(W::W32))
    );
    assert_eq!(outcome.instruction.address(), base);
    // One past the end is not an instruction.
    let failure = decoder.decode(&[0], last, &context).unwrap_err();
    assert_eq!(
        failure.kind,
        architectura_core::DecoderFailureKind::NoInstruction
    );
}

#[test]
fn every_instruction_in_both_fixtures_lifts() {
    let mut lifted = std::collections::BTreeSet::new();
    for name in ["Features", "IlFeatures"] {
        let bytes = fixture(name);
        let module = CilModule::parse(&bytes).expect("parse");
        for rid in module.methods() {
            for mode in [CIL32, CIL64] {
                let Ok(body) = module.method_body(rid, mode) else {
                    continue;
                };
                let function = CilFunction::normalize(&module, &body).expect("normalizes");
                for insn in function.instructions() {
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
                    let route = insn.route().to_string();
                    lift(&mut context, insn)
                        .unwrap_or_else(|e| panic!("{name}::{}: {route}: {e}", body.method.name));
                    lifted.insert(route);
                }
            }
        }
    }
    assert!(lifted.len() > 80, "lifted {} distinct routes", lifted.len());
    for expected in [
        "LDSLOT_32",
        "LDC_I32",
        "ADD_32",
        "RET_V",
        "BR",
        "SWITCH_13",
        "LEAVE",
        "ENDFINALLY",
        "LDSTR",
        "LDFLD_REF64",
        "STFLD_I32",
        "LDELEM_I32",
        "LDLEN",
        "FRAME_ADDR",
    ] {
        assert!(
            lifted.contains(expected),
            "{expected} lifted; got {lifted:?}"
        );
    }
}

#[test]
fn malformed_stacks_are_rejected_with_the_offset() {
    // A hand-assembled body: `ldc.i4.1; ret` in a void method leaves a value
    // on the stack, and `ldarg.0` in a static method with no arguments is out
    // of range. Both go through cildec's body parser on a tiny header.
    let bytes = fixture("IlFeatures");
    let module = CilModule::parse(&bytes).expect("parse");
    // Borrow a real method for its context, then substitute code.
    let rid = module.methods_named("IndirectAdd")[0];
    let mut body = module.method_body(rid, CIL64).expect("admitted");
    let opcode = body.body.code.first().copied();
    assert!(opcode.is_some());

    let tiny = |code: &[u8]| {
        let mut bytes = vec![((code.len() as u8) << 2) | 0x2];
        bytes.extend_from_slice(code);
        bytes
    };
    // IndirectAdd returns an int32, so `ldc.i4.1; ret` is well-formed and
    // two pushes before the `ret` is the malformed case.
    let leaked: &'static [u8] = Box::leak(tiny(&[0x17, 0x2a]).into_boxed_slice());
    body.body = architectura::cil::cildec::MethodBody::parse(leaked, body.body.code_rva).unwrap();
    assert!(CilFunction::normalize(&module, &body).is_ok());

    let leaked: &'static [u8] = Box::leak(tiny(&[0x17, 0x17, 0x2a]).into_boxed_slice());
    body.body = architectura::cil::cildec::MethodBody::parse(leaked, body.body.code_rva).unwrap();
    let error = CilFunction::normalize(&module, &body).unwrap_err();
    assert!(
        matches!(error, CilDecodeError::StackMismatch { offset: 2, .. }),
        "{error}"
    );

    let leaked: &'static [u8] = Box::leak(tiny(&[0x2a]).into_boxed_slice()); // bare ret with a value expected
    body.body = architectura::cil::cildec::MethodBody::parse(leaked, body.body.code_rva).unwrap();
    let error = CilFunction::normalize(&module, &body).unwrap_err();
    assert!(
        matches!(error, CilDecodeError::StackUnderflow { offset: 0 }),
        "{error}"
    );

    let leaked: &'static [u8] = Box::leak(tiny(&[0x0e, 0x09, 0x2a]).into_boxed_slice()); // ldarg.s 9; ret
    body.body = architectura::cil::cildec::MethodBody::parse(leaked, body.body.code_rva).unwrap();
    let error = CilFunction::normalize(&module, &body).unwrap_err();
    assert!(
        matches!(error, CilDecodeError::SlotIndex { index: 9, .. }),
        "{error}"
    );

    let leaked: &'static [u8] = Box::leak(tiny(&[0x2b, 0x05, 0x2a]).into_boxed_slice()); // br +5; ret
    body.body = architectura::cil::cildec::MethodBody::parse(leaked, body.body.code_rva).unwrap();
    let error = CilFunction::normalize(&module, &body).unwrap_err();
    assert!(
        matches!(
            error,
            CilDecodeError::BranchTarget {
                offset: 0,
                target: 7
            }
        ),
        "{error}"
    );
}
