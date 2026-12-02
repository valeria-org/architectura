//! Instruction continuations must preserve effects and micro-op provenance.
use super::*;
use architectura::reference::*;
use architectura_core::{vm::*, *};

#[derive(Default)]
struct Host {
    state: ConcreteEnvironment,
    calls: usize,
    loads: usize,
    fp_begins: usize,
}
impl RegisterEnvironment for Host {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.state.read_register(r)
    }
    fn write_register(
        &mut self,
        r: RegisterDesc,
        v: &BitVector,
        p: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.write_register(r, v, p)
    }
}
impl MemoryEnvironment for Host {
    fn load_memory(
        &mut self,
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.loads += 1;
        self.state.load_memory(a, r)
    }
    fn store_memory(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.store_memory(a, v, r)
    }
}
impl ChoiceEnvironment for Host {
    fn choose(&mut self, s: ChoiceSpec, c: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        self.state.choose(s, c)
    }
}
impl OpaqueEnvironment for Host {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.calls += 1;
        Ok(invocation
            .descriptor
            .outputs
            .iter()
            .enumerate()
            .map(|(index, o)| {
                BitVector::from_u64(
                    if index == 0 {
                        invocation.arguments[0].low_u64() + self.calls as u64
                    } else {
                        self.calls as u64
                    },
                    o.bits,
                )
                .unwrap()
            })
            .collect())
    }
}
impl FloatingPointEnvironment for Host {
    fn begin_fp_instruction(&mut self) {
        self.fp_begins += 1;
    }
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.state.evaluate_fp(r)
    }
}
const SERVICE: OpaqueIntrinsicTemplateRef<'static> = OpaqueIntrinsicTemplateRef::Borrowed(
    OpaqueIntrinsicSpecRef::environment("lua.cursor.test", true),
);
static BODY: &[MicroOp] = &[
    MicroOp::OpaqueIntrinsic {
        dsts: &[2, 3],
        args: &[2],
        w: ImmExpr::Lit(64),
        descriptor: SERVICE,
    },
    MicroOp::Store { addr: 0, src: 2 },
];
static PROGRAM: SemProgram = SemProgram::new(
    6,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0x2000),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(5),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Store { addr: 0, src: 1 },
        MicroOp::Load {
            dst: 2,
            addr: 0,
            w: ImmExpr::Lit(64),
        },
        MicroOp::OpaqueIntrinsic {
            dsts: &[2, 3],
            args: &[2],
            w: ImmExpr::Lit(64),
            descriptor: SERVICE,
        },
        MicroOp::StaticIf {
            pred: BuildPred::OperandCountGe(1),
            then: &[MicroOp::Unroll {
                count: ImmExpr::Lit(3),
                body: BODY,
            }],
            els: &[],
        },
        MicroOp::Const {
            dst: 4,
            val: ImmExpr::Lit(2),
            w: ImmExpr::Lit(64),
        },
        MicroOp::VLoop {
            count: 4,
            count_bits: 64,
            max: ImmExpr::Lit(3),
            active: 5,
            body: BODY,
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);
fn context<'a, E: IrEmitter>(
    emitter: &'a mut E,
    insn: &LuaInsn,
    state: &'a mut NoState,
) -> LiftCtx<'a, E> {
    LiftCtx {
        emitter,
        arch: &LUA_MANIFEST,
        mode: mode_for_version(insn.instruction().version()),
        profile: ModeProfile::flat(64),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: state,
    }
}
fn instruction() -> LuaInsn {
    let module = LuaModule::parse(include_bytes!("../fixtures/common54.luac")).unwrap();
    module
        .decode_function(module.root_index())
        .unwrap()
        .instructions()[0]
        .clone()
}

#[test]
fn cursor_effects_loop_positions_and_sites_match_uninterrupted_asem() {
    let insn = instruction();
    let entry = SemEntry::nop("cursor").program(&PROGRAM);
    let mut expected = Host::default();
    let mut emitter = ReferenceEmitter::new(&mut expected, ReferenceEmitterConfig::default());
    let result = architectura_core::run_program_with_limits(
        &PROGRAM,
        &mut context(&mut emitter, &insn, &mut NoState),
        &insn,
        &entry,
        &ResourceLimits::STANDARD,
    );
    let expected_execution = emitter.finish_vm(result);
    assert!(
        expected_execution.completion.is_ok(),
        "{:?}",
        expected_execution.completion
    );
    let mut actual = Host::default();
    let mut emitter = ReferenceEmitter::new(&mut actual, ReferenceEmitterConfig::default());
    let mut cursor = ProgramCursor::new(
        &PROGRAM,
        &mut context(&mut emitter, &insn, &mut NoState),
        &insn,
        &entry,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let mut requests = 0;
    let control = loop {
        match cursor.advance(&mut emitter, None, &mut NoState).unwrap() {
            CursorStep::Opaque(request) => {
                requests += 1;
                assert_eq!(
                    request.arguments[0].as_bitvector().unwrap().low_u64(),
                    5 + (requests - 1) * requests / 2
                );
                assert!(cursor.advance(&mut emitter, None, &mut NoState).is_err());
                assert!(cursor.supply_opaque(vec![]).is_err());
                let live: Vec<_> = cursor
                    .live_values()
                    .map(|v| v.as_bitvector().unwrap().low_u64())
                    .collect();
                assert_eq!(
                    live,
                    if (5..7).contains(&requests) {
                        vec![0x2000, 2]
                    } else {
                        vec![0x2000]
                    }
                );
                assert!(emitter.prepare_opaque(&request.descriptor, &request.arguments));
                let state = emitter.suspend();
                assert_eq!(actual.calls, (requests - 1) as usize);
                let invocation = state.pending_opaque().unwrap();
                let execution = invocation.execution;
                let report = actual.invoke_opaque_with_effects(invocation);
                assert_eq!(actual.calls, requests as usize);
                emitter = state.resume(&mut actual);
                let outputs = emitter.complete_opaque(execution, report);
                cursor.supply_opaque(outputs.into_vec()).unwrap();
                assert!(cursor.supply_opaque(vec![]).is_err());
            }
            CursorStep::Complete(control) => break control,
        }
    };
    assert_eq!(requests, 7);
    assert!(cursor.advance(&mut emitter, None, &mut NoState).is_err());
    let actual_execution = emitter.finish_vm(Ok(control));
    assert_eq!(actual_execution.trace, expected_execution.trace);
    assert_eq!(actual_execution.outcome, expected_execution.outcome);
    assert_eq!(actual.loads, 1);
    assert_eq!(actual.calls, 7);
    assert_eq!(actual.fp_begins, 1);
    assert!(cursor.live_values().next().is_none());
}

#[test]
fn live_cursor_values_exclude_replaced_outputs_overwrites_and_unselected_branches() {
    static LIVE: SemProgram = SemProgram::new(
        3,
        &[
            MicroOp::Const {
                dst: 0,
                val: ImmExpr::Lit(11),
                w: ImmExpr::Lit(64),
            },
            MicroOp::Const {
                dst: 1,
                val: ImmExpr::Lit(22),
                w: ImmExpr::Lit(64),
            },
            MicroOp::Const {
                dst: 2,
                val: ImmExpr::Lit(33),
                w: ImmExpr::Lit(64),
            },
            MicroOp::OpaqueIntrinsic {
                dsts: &[0],
                args: &[0],
                w: ImmExpr::Lit(64),
                descriptor: SERVICE,
            },
            MicroOp::StaticIf {
                pred: BuildPred::OperandCountGe(255),
                then: &[MicroOp::WriteReg {
                    reg: RegRef::Named(LUA_FRAME.id),
                    src: 1,
                    w: ImmExpr::Lit(64),
                }],
                els: &[
                    MicroOp::Const {
                        dst: 1,
                        val: ImmExpr::Lit(44),
                        w: ImmExpr::Lit(64),
                    },
                    MicroOp::WriteReg {
                        reg: RegRef::Named(LUA_FRAME.id),
                        src: 1,
                        w: ImmExpr::Lit(64),
                    },
                ],
            },
            MicroOp::WriteReg {
                reg: RegRef::Named(LUA_LINK.id),
                src: 2,
                w: ImmExpr::Lit(64),
            },
            MicroOp::Return(EffectSpec::FallThrough),
        ],
    );
    let mut host = Host::default();
    let mut emitter = ReferenceEmitter::new(&mut host, ReferenceEmitterConfig::default());
    let insn = instruction();
    let entry = SemEntry::nop("cursor.live").program(&LIVE);
    let mut cursor = ProgramCursor::new(
        &LIVE,
        &mut context(&mut emitter, &insn, &mut NoState),
        &insn,
        &entry,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    assert!(matches!(
        cursor.advance(&mut emitter, None, &mut NoState).unwrap(),
        CursorStep::Opaque(_)
    ));
    assert_eq!(cursor.values().count(), 3);
    assert_eq!(
        cursor
            .live_values()
            .map(|v| v.as_bitvector().unwrap().low_u64())
            .collect::<Vec<_>>(),
        [33]
    );
    let output = emitter.imm(99, 64);
    cursor.supply_opaque(vec![output]).unwrap();
    assert_eq!(
        cursor
            .live_values()
            .map(|v| v.as_bitvector().unwrap().low_u64())
            .collect::<Vec<_>>(),
        [33]
    );
    assert!(matches!(
        cursor.advance(&mut emitter, None, &mut NoState).unwrap(),
        CursorStep::Complete(_)
    ));
    assert!(cursor.live_values().next().is_none());
    drop(emitter);
    assert_eq!(host.calls, 0);
}

#[test]
fn cursor_owns_instruction_values_and_does_not_borrow_an_emitter() {
    let mut host = Host::default();
    let (mut cursor, request, state) = {
        let insn = instruction();
        let entry = SemEntry::nop("cursor").program(&PROGRAM);
        let mut emitter = ReferenceEmitter::new(&mut host, ReferenceEmitterConfig::default());
        let mut cursor = ProgramCursor::new(
            &PROGRAM,
            &mut context(&mut emitter, &insn, &mut NoState),
            &insn,
            &entry,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let CursorStep::Opaque(request) = cursor.advance(&mut emitter, None, &mut NoState).unwrap()
        else {
            panic!("expected a pending service")
        };
        (cursor, request, emitter.suspend())
    };
    assert_eq!(host.loads, 1);
    assert_eq!(host.calls, 0);
    host.state
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(0x2000, 64).unwrap(),
            &99u64.to_le_bytes(),
        )
        .unwrap();
    assert_eq!(request.arguments[0].as_bitvector().unwrap().low_u64(), 5);
    assert!(cursor
        .values()
        .any(|v| v.as_bitvector() == Some(&BitVector::from_u64(5, 64).unwrap())));
    let mut emitter = state.resume(&mut host);
    let outputs = emitter.opaque_intrinsic(request.descriptor, &request.arguments);
    cursor.supply_opaque(outputs.into_vec()).unwrap();
    while let CursorStep::Opaque(request) =
        cursor.advance(&mut emitter, None, &mut NoState).unwrap()
    {
        let outputs = emitter.opaque_intrinsic(request.descriptor, &request.arguments);
        cursor.supply_opaque(outputs.into_vec()).unwrap();
    }
    drop(emitter);
    assert_eq!(host.loads, 1);
    assert_eq!(host.calls, 7);
    assert_eq!(host.fp_begins, 1);
    assert_eq!(
        host.state
            .load_memory(
                &BitVector::from_u64(0x2000, 64).unwrap(),
                &MemoryAccessRequest::new(LUA_STATE_SPACE, 64, 64, 8, MemoryEndian::Little)
            )
            .unwrap()
            .low_u64(),
        33
    );
}

#[test]
fn cursor_admission_rejects_malformed_programs_before_any_effects() {
    static BAD: SemProgram = SemProgram::new(1, &[MicroOp::Store { addr: 0, src: 0 }]);
    let insn = instruction();
    let mut host = Host::default();
    let mut emitter = ReferenceEmitter::new(&mut host, ReferenceEmitterConfig::default());
    assert!(ProgramCursor::new(
        &BAD,
        &mut context(&mut emitter, &insn, &mut NoState),
        &insn,
        &SemEntry::nop("bad"),
        &ResourceLimits::STANDARD
    )
    .is_err());
    let execution = emitter.finish_vm(Err(LiftError::BackendCapability(
        BackendCapabilityError::new("test"),
    )));
    assert!(execution.outcome.events.is_empty());
    let mut emitter = ReferenceEmitter::new(&mut host, ReferenceEmitterConfig::default());
    let limits = ResourceLimits {
        expansion_ops: 1,
        ..ResourceLimits::STANDARD
    };
    assert!(ProgramCursor::new(
        &PROGRAM,
        &mut context(&mut emitter, &insn, &mut NoState),
        &insn,
        &SemEntry::nop("limited"),
        &limits
    )
    .is_err());
    let execution = emitter.finish_vm(Err(LiftError::BackendCapability(
        BackendCapabilityError::new("test"),
    )));
    assert!(execution.outcome.events.is_empty());
}

#[test]
fn actual_lua_call_cursors_keep_the_existing_service_shapes_and_effect_order() {
    for bytes in [
        include_bytes!("../fixtures/common51.luac").as_slice(),
        include_bytes!("../fixtures/common52.luac"),
        include_bytes!("../fixtures/common53.luac"),
        include_bytes!("../fixtures/common54.luac"),
        include_bytes!("../fixtures/common-luajit.luac"),
        include_bytes!("../fixtures/vm-errors-jit-bit.luac"),
    ] {
        let module = LuaModule::parse(bytes).unwrap();
        let function = (0..module.prototypes().len())
            .find_map(|index| {
                let f = module.decode_function(index).unwrap();
                f.instructions()
                    .iter()
                    .any(|i| i.route().as_str() == "FRAME_CALL")
                    .then_some(f)
            })
            .unwrap();
        let insn = function
            .instructions()
            .iter()
            .find(|i| i.route().as_str() == "FRAME_CALL")
            .unwrap();
        let host = || {
            let mut host = Host::default();
            host.state
                .set_register(LUA_FRAME, BitVector::from_u64(0x3000, 64).unwrap())
                .unwrap();
            host.state
                .set_register(LUA_LINK, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            host.state
                .initialize_memory_bytes(
                    LUA_STATE_SPACE,
                    &BitVector::from_u64(0x3000, 64).unwrap(),
                    &vec![0; 4096],
                )
                .unwrap();
            host
        };
        let mut baseline = host();
        let mut emitter = ReferenceEmitter::new(&mut baseline, ReferenceEmitterConfig::default());
        let result = architectura::lua::lift(&mut context(&mut emitter, insn, &mut NoState), insn);
        let expected = emitter.finish_vm(result);
        assert!(expected.completion.is_ok(), "{:?}", expected.completion);
        let mut actual = host();
        let mut emitter = ReferenceEmitter::new(&mut actual, ReferenceEmitterConfig::default());
        let mut cursor = architectura::lua::lift_cursor(
            &mut context(&mut emitter, insn, &mut NoState),
            insn,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let CursorStep::Opaque(request) = cursor.advance(&mut emitter, None, &mut NoState).unwrap()
        else {
            panic!("call service missing")
        };
        assert_eq!(request.descriptor.identity.name, "lua.runtime.call");
        assert_eq!(request.arguments.len(), 9);
        assert!(request.descriptor.outputs.is_empty());
        // Check the external ABI against bytecode fields, not against the
        // generated operand vector. Open top and LuaJIT MULTRES are distinct.
        let raw = insn.instruction();
        let jit = raw.version().is_luajit();
        let multiple = raw.code() == Code::LjCallm;
        let count = |encoded: u32| encoded.checked_sub(1).map_or(u64::MAX, u64::from);
        let base = 0x3000 + u64::from(raw.a().unwrap()) * 16;
        let offset = if jit && module.header().flags & 8 != 0 {
            32
        } else {
            16
        };
        let (nargs, wanted) = if jit {
            let n = raw.c().unwrap();
            (
                if multiple { u64::from(n) } else { count(n) },
                count(raw.b().unwrap()),
            )
        } else {
            (count(raw.b().unwrap()), count(raw.c().unwrap()))
        };
        let word = |n: usize| request.arguments[n].as_bitvector().unwrap().low_u64();
        assert_eq!(word(0), 0x3000);
        assert_eq!((word(3), word(4)), (base + offset, nargs));
        assert_eq!((word(5), word(6)), (base, wanted));
        assert_eq!(
            (word(7), word(8)),
            (u64::from(multiple), insn.next_address())
        );
        let outputs = emitter.opaque_intrinsic(request.descriptor, &request.arguments);
        cursor.supply_opaque(outputs.into_vec()).unwrap();
        let CursorStep::Complete(control) =
            cursor.advance(&mut emitter, None, &mut NoState).unwrap()
        else {
            panic!("call did not finish")
        };
        let result = emitter.finish_vm(Ok(control));
        assert_eq!(result.trace, expected.trace);
        assert_eq!(result.outcome, expected.outcome);
        assert_eq!(actual.calls, 1);
        let effects: Vec<_> = result
            .outcome
            .events
            .iter()
            .filter_map(|e| match e {
                ExecutionEvent::MemoryLoad { address, .. } => Some(("load", address.low_u64())),
                ExecutionEvent::Opaque { descriptor, .. } => {
                    Some((descriptor.identity.name.as_str(), 0))
                }
                _ => None,
            })
            .collect();
        assert_eq!(effects, [("load", base), ("lua.runtime.call", 0)]);
    }
}

#[test]
fn cursor_preserves_fault_suppression_and_zero_iteration_loops() {
    for taken in [false, true] {
        let ops: &'static [MicroOp] = Box::leak(
            vec![
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(0x2000),
                    w: ImmExpr::Lit(64),
                },
                MicroOp::Const {
                    dst: 1,
                    val: ImmExpr::Lit(i64::from(taken)),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::Const {
                    dst: 2,
                    val: ImmExpr::Lit(5),
                    w: ImmExpr::Lit(64),
                },
                MicroOp::TrapIf {
                    cond: 1,
                    kind: FaultKind::software("lua.cursor.guard"),
                },
                MicroOp::Unroll {
                    count: ImmExpr::Lit(0),
                    body: BODY,
                },
                MicroOp::VLoop {
                    count: 2,
                    count_bits: 64,
                    max: ImmExpr::Lit(0),
                    active: 5,
                    body: BODY,
                },
                MicroOp::OpaqueIntrinsic {
                    dsts: &[2, 3],
                    args: &[2],
                    w: ImmExpr::Lit(64),
                    descriptor: SERVICE,
                },
                MicroOp::Store { addr: 0, src: 2 },
            ]
            .into_boxed_slice(),
        );
        let program = SemProgram::new(6, ops);
        let entry = SemEntry::nop("cursor-guard");
        let insn = instruction();
        let mut baseline = Host::default();
        let mut emitter = ReferenceEmitter::new(&mut baseline, ReferenceEmitterConfig::default());
        let result = architectura_core::run_program_with_limits(
            &program,
            &mut context(&mut emitter, &insn, &mut NoState),
            &insn,
            &entry,
            &ResourceLimits::STANDARD,
        );
        let expected = emitter.finish_vm(result);
        let mut actual = Host::default();
        let mut emitter = ReferenceEmitter::new(&mut actual, ReferenceEmitterConfig::default());
        let mut cursor = ProgramCursor::new(
            &program,
            &mut context(&mut emitter, &insn, &mut NoState),
            &insn,
            &entry,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let result = loop {
            match cursor.advance(&mut emitter, None, &mut NoState).unwrap() {
                CursorStep::Opaque(request) => {
                    let values = emitter.opaque_intrinsic(request.descriptor, &request.arguments);
                    cursor.supply_opaque(values.into_vec()).unwrap();
                }
                CursorStep::Complete(control) => break emitter.finish_vm(Ok(control)),
            }
        };
        assert_eq!(result.trace, expected.trace);
        assert_eq!(result.outcome, expected.outcome);
        assert_eq!(actual.calls, usize::from(!taken));
    }
}
