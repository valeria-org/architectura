//! The ignored CRm field clears only the current PE's local monitor.
use architectura::arm64::{
    decode::{Farm64Decoder, FarmInsn},
    profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::ir::{
    DependencyKind, EffectBoundaryKind, EffectSummaryConfig, Node, OptimizeConfig, RtlEmitter,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, ExecutionConfig,
    ExecutionEvent, ExecutionSession, FloatingPointEnvironment, FloatingPointRequest,
    MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::{
    vm::{self, SemProgram},
    vm_owned::OwnedMicroOp,
    AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, ControlTransferKind, DecodeContext, Decoder,
    EnabledFeatures, InsnView, IrEmitter, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState,
    OperandView, RegisterDesc, RegisterWritePolicy, ReservationId, ResourceLimits, SemanticControl,
};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = include_str!("../../architectura/semantics/arm64/system_barriers.asem");
const MONITOR: ReservationId = ReservationId(0);

fn decoded(crm: u32) -> FarmInsn {
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::default(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    Farm64Decoder
        .decode(&(0xd503_305f | crm << 8).to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction
}

fn context<'a, E: IrEmitter>(emitter: &'a mut E, state: &'a mut NoState) -> LiftCtx<'a, E> {
    LiftCtx {
        emitter,
        arch: &ARM64_MANIFEST,
        mode: A64,
        profile: profile_of(A64).unwrap(),
        insn_va: 0x1000,
        next_va: 0x1004,
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: state,
    }
}

fn run<E: IrEmitter>(
    emitter: &mut E,
    insn: &FarmInsn,
    program: &SemProgram,
) -> SemanticControl<E::Value> {
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|e| e.mnemonic == "CLREX")
        .unwrap();
    vm::run(program, &mut context(emitter, &mut NoState), insn, entry).unwrap()
}

/// Independent monitor oracle: addresses stand for active reservations, None
/// stands for Open. A second monitor and a separate PE remain untouched.
struct MonitorEnvironment {
    data: ConcreteEnvironment,
    local: Option<u64>,
    other: Option<u64>,
    calls: usize,
    fail: bool,
}

impl MonitorEnvironment {
    fn new(active: bool) -> Self {
        let mut data = ConcreteEnvironment::new();
        data.set_register(regmap::gpr(0, 64), BitVector::from_u64(0x1234, 64).unwrap())
            .unwrap();
        data.initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(0x4000, 64).unwrap(),
            &[0xa5; 8],
        )
        .unwrap();
        Self {
            data,
            local: active.then_some(0x4000),
            other: Some(0x8000),
            calls: 0,
            fail: false,
        }
    }
}

impl RegisterEnvironment for MonitorEnvironment {
    fn read_register(&mut self, reg: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.data.read_register(reg)
    }
    fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.data.write_register(reg, value, policy)
    }
}
impl MemoryEnvironment for MonitorEnvironment {
    fn preflight_reservation_clear(&self, id: ReservationId) -> Result<(), EnvironmentError> {
        if id == MONITOR {
            Ok(())
        } else {
            Err(EnvironmentError::unsupported(
                "reservation clear",
                "unknown local monitor",
            ))
        }
    }
    fn clear_reservation(&mut self, id: ReservationId) -> Result<(), EnvironmentError> {
        self.preflight_reservation_clear(id)?;
        if self.fail {
            return Err(EnvironmentError::unsupported(
                "reservation clear",
                "injected adapter failure",
            ));
        }
        self.local = None;
        self.calls += 1;
        Ok(())
    }
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.data.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.data.store_memory(address, value, request)
    }
}
impl ChoiceEnvironment for MonitorEnvironment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.data.choose(spec, context)
    }
}
impl OpaqueEnvironment for MonitorEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.data.invoke_opaque(invocation)
    }
}
impl FloatingPointEnvironment for MonitorEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.data.evaluate_fp(request)
    }
}

#[test]
fn every_crm_clears_only_the_local_monitor_in_native_authored_and_optimized_rtl() {
    let unit = Box::leak(Box::new(
        architectura_lang::compile("system_barriers.asem", SOURCE)
            .unwrap_or_else(|d| panic!("{}", d.render())),
    ));
    let authored = unit
        .programs
        .iter()
        .find(|p| p.route == "CLREX")
        .unwrap()
        .program
        .as_program();
    assert_eq!(
        serde_json::to_value(authored.ops).unwrap(),
        serde_json::to_value(programs::CLREX.ops).unwrap()
    );
    for crm in 0..16 {
        let insn = decoded(crm);
        assert_eq!(
            architectura::arm64::decode::sem_index(insn.instruction())
                .unwrap()
                .get(),
            499
        );
        // fARM elides the default #15 and retains every non-default CRm.
        if crm == 15 {
            assert_eq!(insn.operand_count(), 0);
        } else {
            assert_eq!(insn.operand_count(), 1);
            let OperandView::Immediate(immediate) = insn.operand(0) else {
                panic!("CRm immediate")
            };
            assert_eq!(immediate.try_u64(), Ok(u64::from(crm)));
        }
        for program in [&programs::CLREX, &authored] {
            for replay in [false, true] {
                for active in [false, true] {
                    let mut env = MonitorEnvironment::new(active);
                    let remote_pe = MonitorEnvironment::new(true);
                    let mut emitter =
                        ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
                    let control = if replay {
                        let mut rtl = RtlEmitter::new();
                        let control = run(&mut rtl, &insn, program);
                        let mut fragment = rtl.finish(control);
                        fragment.optimize(OptimizeConfig::default()).unwrap();
                        assert!(matches!(
                            fragment.nodes.as_slice(),
                            [Node::ClearReservation {
                                reservation: MONITOR
                            }]
                        ));
                        let graph = fragment.event_graph().unwrap();
                        assert!(graph
                            .dependencies()
                            .iter()
                            .any(|e| e.kind == DependencyKind::ReservationState(MONITOR)));
                        assert!(!graph
                            .dependencies()
                            .iter()
                            .any(|e| e.kind == DependencyKind::MemoryVersion));
                        let summary = fragment
                            .effect_summary(EffectSummaryConfig::raw(&[]))
                            .unwrap();
                        assert!(summary.boundaries().iter().any(|b| matches!(
                            b.kind,
                            EffectBoundaryKind::ReservationClear(MONITOR)
                        )));
                        fragment
                            .replay_with_values(&mut emitter)
                            .unwrap()
                            .into_control()
                    } else {
                        run(&mut emitter, &insn, program)
                    };
                    assert_eq!(control.kind(), ControlTransferKind::Fallthrough);
                    let result = emitter.finish_vm(Ok(control));
                    assert!(result.completion.is_ok());
                    assert!(matches!(
                        result.outcome.events.as_slice(),
                        [ExecutionEvent::ReservationClear {
                            reservation: MONITOR
                        }]
                    ));
                    assert_eq!(result.outcome.state_delta.reservation_clears, [MONITOR]);
                    assert!(result.outcome.state_delta.registers.is_empty());
                    assert!(result.outcome.state_delta.memory.is_empty());
                    assert_eq!(result.outcome.stats.reservation_clears, 1);
                    assert_eq!(env.local, None);
                    assert_eq!(env.other, Some(0x8000));
                    assert_eq!(env.calls, 1);
                    assert_eq!(remote_pe.local, Some(0x4000));
                    assert_eq!(
                        env.data.register(regmap::gpr(0, 64)).unwrap().low_u64(),
                        0x1234
                    );
                    for offset in 0..8 {
                        assert_eq!(
                            env.data.memory_byte(
                                AddrSpace::Data,
                                &BitVector::from_u64(0x4000 + offset, 64).unwrap()
                            ),
                            Some(0xa5)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn portable_program_preserves_typed_monitor_and_verifier_preflight_requirement() {
    let unit = architectura_lang::compile("system_barriers.asem", SOURCE).unwrap();
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    let program = &loaded.iter().find(|p| p.route == "CLREX").unwrap().program;
    assert!(matches!(
        program.owned().ops.as_slice(),
        [
            OwnedMicroOp::ClearReservation {
                reservation: MONITOR
            },
            OwnedMicroOp::Return(_)
        ]
    ));
    let insn = decoded(15);
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|e| e.mnemonic == "CLREX")
        .unwrap();
    assert_eq!(
        program
            .verify_for_insn(&insn, entry)
            .unwrap()
            .reservation_clears,
        [MONITOR]
    );
    let rust = architectura_lang::compile_to_rust("system_barriers.asem", SOURCE).unwrap();
    assert!(emitted::contains(
        &rust,
        "ClearReservation { reservation: architectura_core::ReservationId(0) }"
    ));
}

#[test]
fn monitor_ids_are_bounded_and_runtime_guarded_clears_require_a_distinct_contract() {
    for body in [
        "clear_reservation(-1);",
        "clear_reservation(4294967296);",
        "let take = const 1 : bits<1>; when take { clear_reservation(0); }",
    ] {
        let source =
            format!("language asem 1.0; module test; pattern P {{ {body} finish fallthrough; }}");
        assert!(
            architectura_lang::compile("invalid.asem", &source).is_err(),
            "{source}"
        );
    }
    let source = "language asem 1.0; module test; pattern P { clear_reservation(4294967295); finish fallthrough; }";
    assert!(architectura_lang::compile("monitor.asem", source).is_ok());
}

#[test]
fn unavailable_monitor_rejects_before_earlier_register_write_in_vm_and_rtl() {
    use architectura_core::vm::{EffectSpec, ImmExprRef::Lit, MicroOpRef::*, RegRef::Named};
    static PROGRAM: SemProgram = SemProgram::new(
        1,
        &[
            Const {
                dst: 0,
                val: Lit(7),
                w: Lit(64),
            },
            WriteReg {
                reg: Named(regmap::gpr(0, 64).id),
                src: 0,
                w: Lit(64),
            },
            ClearReservation {
                reservation: MONITOR,
            },
            Return(EffectSpec::FallThrough),
        ],
    );
    let insn = decoded(15);
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|e| e.mnemonic == "CLREX")
        .unwrap();
    for replay in [false, true] {
        let mut env = ConcreteEnvironment::new();
        env.set_register(regmap::gpr(0, 64), BitVector::from_u64(0x1234, 64).unwrap())
            .unwrap();
        let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
        if replay {
            let mut rtl = RtlEmitter::new();
            let control = run(&mut rtl, &insn, &PROGRAM);
            let fragment = rtl.finish(control);
            assert!(fragment.replay_with_values(&mut emitter).is_err());
            let control = run(
                &mut emitter,
                &insn,
                &SemProgram::new(1, &[Return(EffectSpec::FallThrough)]),
            );
            let result = emitter.finish_vm(Ok(control));
            assert!(result.outcome.events.is_empty());
        } else {
            let error = vm::run(
                &PROGRAM,
                &mut context(&mut emitter, &mut NoState),
                &insn,
                entry,
            )
            .unwrap_err();
            assert!(error.to_string().contains("reservation clear"));
            let result = emitter.finish_vm(Err(error));
            assert!(result.outcome.events.is_empty());
        }
        assert_eq!(env.register(regmap::gpr(0, 64)).unwrap().low_u64(), 0x1234);
    }
}

#[test]
fn monitor_callback_obeys_budgets_failure_and_idempotence() {
    for config in [
        ExecutionConfig {
            max_steps: 0,
            ..ExecutionConfig::STANDARD
        },
        ExecutionConfig {
            max_events: 0,
            ..ExecutionConfig::STANDARD
        },
        ExecutionConfig {
            max_state_deltas: 0,
            ..ExecutionConfig::STANDARD
        },
    ] {
        let mut env = MonitorEnvironment::new(true);
        let mut session = ExecutionSession::new(&mut env, config);
        assert!(session.clear_reservation(MONITOR).is_err());
        assert!(session.finish().events.is_empty());
        assert_eq!(env.local, Some(0x4000));
        assert_eq!(env.calls, 0);
    }
    let mut env = MonitorEnvironment::new(true);
    env.fail = true;
    let mut session = ExecutionSession::new(&mut env, ExecutionConfig::STANDARD);
    assert!(session.clear_reservation(MONITOR).is_err());
    assert!(session.clear_reservation(ReservationId(99)).is_err());
    assert!(session.finish().events.is_empty());
    assert_eq!(env.local, Some(0x4000));
    env.fail = false;
    let mut session = ExecutionSession::new(&mut env, ExecutionConfig::STANDARD);
    session.clear_reservation(MONITOR).unwrap();
    session.clear_reservation(MONITOR).unwrap();
    let result = session.finish();
    assert_eq!(result.state_delta.reservation_clears, [MONITOR, MONITOR]);
    assert_eq!(env.local, None);
    assert_eq!(env.calls, 2);

    let mut env = MonitorEnvironment::new(true);
    let mut session = ExecutionSession::new(
        &mut env,
        ExecutionConfig {
            max_state_deltas: 1,
            ..ExecutionConfig::STANDARD
        },
    );
    session.clear_reservation(MONITOR).unwrap();
    assert!(session.clear_reservation(MONITOR).is_err());
    assert!(session
        .write_register(
            regmap::gpr(0, 64),
            &BitVector::from_u64(7, 64).unwrap(),
            RegisterWritePolicy::Default
        )
        .is_err());
    let result = session.finish();
    assert_eq!(result.state_delta.reservation_clears, [MONITOR]);
    assert!(result.state_delta.registers.is_empty());
    assert_eq!(env.calls, 1);
    assert_eq!(
        env.data.register(regmap::gpr(0, 64)).unwrap().low_u64(),
        0x1234
    );
}

#[test]
fn fault_injector_forwards_monitor_clears_without_consuming_a_memory_ordinal() {
    use architectura::reference::{FaultInjectingEnvironment, NthMemoryFault};
    use architectura_core::{FaultClass, FaultKind, FaultTrigger, MemoryEndian};
    let page = FaultKind::new("test.monitor.page", FaultTrigger::Page, FaultClass::Fault);
    let mut env = FaultInjectingEnvironment::new(
        MonitorEnvironment::new(true),
        NthMemoryFault::any(std::num::NonZeroUsize::new(1).unwrap(), page),
    );
    env.preflight_reservation_clear(MONITOR).unwrap();
    env.clear_reservation(MONITOR).unwrap();
    let error = env
        .load_memory(
            &BitVector::from_u64(0x4000, 64).unwrap(),
            &MemoryAccessRequest::new(AddrSpace::Data, 64, 64, 8, MemoryEndian::Little),
        )
        .unwrap_err();
    assert!(
        matches!(error, EnvironmentError::ArchitecturalMemoryFault { kind, .. } if kind == page)
    );
    assert_eq!(env.inner().local, None);
    assert_eq!(env.inner().calls, 1);
}

#[test]
fn completed_monitor_changes_are_reported_at_faults_without_claiming_rollback() {
    use architectura::reference::{ArchitecturallyVisibleState, ReferenceVisibilityBoundary};
    use architectura_core::{FaultClass, FaultKind, FaultTrigger, TransactionModel};
    static NOP: SemProgram = SemProgram::new(
        1,
        &[architectura_core::vm::MicroOpRef::Return(
            architectura_core::vm::EffectSpec::FallThrough,
        )],
    );
    for model in [
        TransactionModel::Restartable,
        TransactionModel::PermittedMemorySubset,
        TransactionModel::Progressive,
    ] {
        for commit in [false, true] {
            let mut env = MonitorEnvironment::new(true);
            let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
            let control = run(&mut emitter, &decoded(15), &NOP);
            emitter.set_transaction_model(model);
            emitter.preflight_reservation_clear(MONITOR).unwrap();
            emitter.clear_reservation(MONITOR);
            if commit {
                emitter.commit_effects();
            }
            emitter.fault(FaultKind::new(
                "test.monitor.fault",
                FaultTrigger::Page,
                FaultClass::Fault,
            ));
            let result = emitter.finish_vm(Ok(control));
            assert_eq!(result.outcome.state_delta.reservation_clears, [MONITOR]);
            if !commit && model != TransactionModel::Progressive {
                assert!(
                    matches!(result.visible_state, ArchitecturallyVisibleState::Unsupported {
                    boundary: ReferenceVisibilityBoundary::RestartableRollbackRequired,
                    ref known_visible_prefix,
                } if known_visible_prefix.reservation_clears.is_empty())
                );
            } else {
                match result.visible_state {
                    ArchitecturallyVisibleState::Exact(state) => {
                        assert_eq!(state.reservation_clears, [MONITOR])
                    }
                    ArchitecturallyVisibleState::PermittedMemorySubset {
                        known_visible, ..
                    } => assert_eq!(known_visible.reservation_clears, [MONITOR]),
                    other => panic!("unexpected visibility {other:?}"),
                }
            }
            assert_eq!(env.local, None);
        }
    }
}
