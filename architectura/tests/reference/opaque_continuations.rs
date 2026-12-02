use architectura::reference::*;
use architectura_core::*;

const MUTATED: RegisterDesc = RegisterDesc::physical(0, 0, 64);
const FAULT: FaultKind = FaultKind::software("continuation.test");

#[derive(Default)]
struct Host {
    state: ConcreteEnvironment,
    calls: usize,
    begins: usize,
    fault: bool,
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
impl FloatingPointEnvironment for Host {
    fn begin_fp_instruction(&mut self) {
        self.begins += 1;
    }
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.state.evaluate_fp(r)
    }
}
impl OpaqueEnvironment for Host {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.invoke_opaque_with_effects(i).map(|r| r.outputs)
    }
    fn opaque_effect_bound(
        &self,
        _: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        Ok(Some(1))
    }
    fn invoke_opaque_with_effects(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.calls += 1;
        let value = i.arguments[0].clone();
        let previous = self
            .state
            .write_register(MUTATED, &value, RegisterWritePolicy::Default)?;
        Ok(OpaqueResult {
            outputs: if self.fault {
                vec![]
            } else {
                vec![value.clone(), bits(u128::MAX, 128)]
            },
            effects: Some(StateDelta {
                registers: vec![RegisterDelta {
                    register: MUTATED,
                    previous,
                    value,
                    policy: RegisterWritePolicy::Default,
                }],
                ..StateDelta::default()
            }),
            fault: self.fault.then(|| {
                EnvironmentError::architectural_fault_with_value(FAULT, bits(u128::MAX, 128))
            }),
        })
    }
}
fn bits(value: u128, width: u16) -> BitVector {
    BitVector::from_u128(value, width).unwrap()
}
fn descriptor() -> OpaqueIntrinsic {
    let mut d =
        OpaqueIntrinsic::legacy_multi("continuation.test", 1, &[64, 128], &[MUTATED.id], true);
    d.inputs = vec![OpaqueInput::value(64)];
    d.memory = OpaqueMemoryBehavior::None;
    d
}
fn control() -> SemanticControl<ReferenceValue> {
    SemanticControl::fallthrough(DecodeTransitionIntent::Preserve, SemanticFidelity::UNKNOWN)
        .unwrap()
}

#[test]
fn suspended_completion_matches_synchronous_outputs_mutations_and_value_faults() {
    for fault in [false, true] {
        let run = |suspend| {
            let mut host = Host {
                fault,
                ..Host::default()
            };
            let mut e = ReferenceEmitter::new(&mut host, ReferenceEmitterConfig::default());
            let argument = e.imm(27, 64);
            let outputs = if suspend {
                assert!(e.prepare_opaque(&descriptor(), &[argument]));
                let state = e.suspend();
                assert_eq!(host.calls, 0);
                let i = state.pending_opaque().unwrap();
                assert_eq!(i.execution, OpaqueExecutionId(0));
                assert_eq!(i.arguments, [bits(27, 64)]);
                let report = host.invoke_opaque_with_effects(i);
                // A service can retain its report while the emitter remains suspended.
                let mut e = state.resume(&mut host);
                assert!(e.pending_opaque().is_some());
                let outputs = e.complete_opaque(OpaqueExecutionId(0), report);
                assert!(e.pending_opaque().is_none());
                // Also suspend after completion; the request must stay consumed.
                e = e.suspend().resume(&mut host);
                (e, outputs)
            } else {
                let outputs = e.opaque_intrinsic(descriptor(), &[argument]);
                (e, outputs)
            };
            let (mut e, outputs) = outputs;
            let after = e.imm(99, 64);
            e.write_reg(MUTATED, after);
            let execution = e.finish_vm(Ok(control()));
            assert_eq!(host.calls, 1);
            assert_eq!(host.begins, 1);
            assert_eq!(
                host.state.register(MUTATED).unwrap().low_u64(),
                if fault { 27 } else { 99 }
            );
            if !fault {
                assert_eq!(outputs[0].as_bitvector(), Some(&bits(27, 64)));
                assert_eq!(outputs[1].as_bitvector(), Some(&bits(u128::MAX, 128)));
            } else {
                assert!(outputs.iter().all(|v| v.as_bitvector().is_none()));
                assert!(
                    matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == FAULT)
                );
            }
            execution
        };
        let direct = run(false);
        let suspended = run(true);
        assert_eq!(direct.trace, suspended.trace);
        assert_eq!(direct.outcome, suspended.outcome);
        assert_eq!(direct.metadata, suspended.metadata);
        assert_eq!(direct.visible_state, suspended.visible_state);
    }
}

#[test]
fn admission_rejects_exhausted_budgets_before_any_host_effect() {
    let cases = [
        (
            ExecutionConfig {
                max_steps: 0,
                ..ExecutionConfig::default()
            },
            ExecutionLimit::Steps,
        ),
        (
            ExecutionConfig {
                max_events: 0,
                ..ExecutionConfig::default()
            },
            ExecutionLimit::Events,
        ),
        (
            ExecutionConfig {
                max_state_deltas: 0,
                ..ExecutionConfig::default()
            },
            ExecutionLimit::StateDeltas,
        ),
        (
            ExecutionConfig {
                max_opaque_invocations: 0,
                ..ExecutionConfig::default()
            },
            ExecutionLimit::OpaqueInvocations,
        ),
        (
            ExecutionConfig {
                max_opaque_outputs: 1,
                ..ExecutionConfig::default()
            },
            ExecutionLimit::OpaqueOutputs,
        ),
    ];
    for (config, resource) in cases {
        let mut host = Host::default();
        let mut session = ExecutionSession::new(&mut host, config);
        assert!(
            matches!(session.prepare_opaque(OpaqueExecutionId(0), &descriptor(), &[bits(27,64)]), Err(ReferenceError::LimitExceeded { resource: actual, .. }) if actual == resource)
        );
        assert!(session.pending_opaque().is_none());
        assert!(session.finish().events.is_empty());
        assert_eq!(host.calls, 0);
        assert!(host.state.register(MUTATED).is_none());
    }
}

#[test]
fn a_pending_service_excludes_other_actions_and_completes_once() {
    let mut host = Host::default();
    let mut s = ExecutionSession::new(&mut host, ExecutionConfig::default());
    let d = descriptor();
    s.prepare_opaque(OpaqueExecutionId(0), &d, &[bits(27, 64)])
        .unwrap();
    assert!(matches!(
        s.charge_pure_step(),
        Err(ReferenceError::OpaqueAlreadyPending)
    ));
    assert!(matches!(
        s.write_register(MUTATED, &bits(99, 64), RegisterWritePolicy::Default),
        Err(ReferenceError::OpaqueAlreadyPending)
    ));
    assert!(matches!(
        s.prepare_opaque(OpaqueExecutionId(1), &d, &[bits(29, 64)]),
        Err(ReferenceError::OpaqueAlreadyPending)
    ));
    let state = s.suspend();
    assert_eq!(host.calls, 0);
    let report = host.invoke_opaque_with_effects(state.pending_opaque().unwrap());
    let mut s = state.resume(&mut host);
    assert!(matches!(
        s.complete_opaque(OpaqueExecutionId(42), report.clone()),
        Err(ReferenceError::OpaqueCompletionMismatch {
            expected: OpaqueExecutionId(0),
            actual: OpaqueExecutionId(42)
        })
    ));
    assert_eq!(s.pending_opaque().unwrap().execution, OpaqueExecutionId(0));
    s.complete_opaque(OpaqueExecutionId(0), report).unwrap();
    assert!(matches!(
        s.complete_opaque(
            OpaqueExecutionId(0),
            Ok(OpaqueResult {
                outputs: vec![],
                effects: None,
                fault: None
            })
        ),
        Err(ReferenceError::NoPendingOpaque)
    ));
    assert!(matches!(
        s.prepare_opaque(OpaqueExecutionId(0), &d, &[bits(29, 64)]),
        Err(ReferenceError::DuplicateOpaqueExecution { .. })
    ));
    let outcome = s.finish();
    assert_eq!(outcome.events.len(), 1);
    assert_eq!(outcome.stats.steps, 1);
    assert_eq!(outcome.stats.opaque_invocations, 1);
    assert_eq!(outcome.state_delta.registers.len(), 1);
    assert_eq!(host.calls, 1);
}

#[test]
fn host_failures_and_invalid_reports_consume_the_admission() {
    let invalid = [
        Err(EnvironmentError::failure("service", "failed")),
        Ok(OpaqueResult {
            outputs: vec![],
            effects: Some(StateDelta::default()),
            fault: None,
        }),
        Ok(OpaqueResult {
            outputs: vec![bits(27, 32), bits(0, 128)],
            effects: Some(StateDelta::default()),
            fault: None,
        }),
        Ok(OpaqueResult {
            outputs: vec![bits(27, 64), bits(0, 128)],
            effects: None,
            fault: None,
        }),
        Ok(OpaqueResult {
            outputs: vec![bits(27, 64), bits(0, 128)],
            effects: Some(StateDelta {
                registers: vec![
                    RegisterDelta {
                        register: MUTATED,
                        value: bits(27, 64),
                        previous: None,
                        policy: RegisterWritePolicy::Default
                    };
                    2
                ],
                ..StateDelta::default()
            }),
            fault: None,
        }),
        Ok(OpaqueResult {
            outputs: vec![],
            effects: Some(StateDelta::default()),
            fault: Some(EnvironmentError::failure(
                "service",
                "not an architectural fault",
            )),
        }),
    ];
    for report in invalid {
        let mut host = Host::default();
        let mut s = ExecutionSession::new(&mut host, ExecutionConfig::default());
        s.prepare_opaque(OpaqueExecutionId(0), &descriptor(), &[bits(27, 64)])
            .unwrap();
        let mut s = s.suspend().resume(&mut host);
        assert!(s.complete_opaque(OpaqueExecutionId(0), report).is_err());
        assert!(s.pending_opaque().is_none());
        assert!(matches!(
            s.prepare_opaque(OpaqueExecutionId(0), &descriptor(), &[bits(27, 64)]),
            Err(ReferenceError::DuplicateOpaqueExecution { .. })
        ));
        assert!(s.finish().events.is_empty());
        assert_eq!(host.calls, 0);
    }
}

#[test]
fn emitter_finish_refuses_an_uncompleted_service() {
    let mut host = Host::default();
    let mut e = ReferenceEmitter::new(&mut host, ReferenceEmitterConfig::default());
    let arg = e.imm(27, 64);
    assert!(e.prepare_opaque(&descriptor(), &[arg]));
    let execution = e.suspend().resume(&mut host).finish_vm(Ok(control()));
    assert!(matches!(
        execution.completion,
        Err(ReferenceCompletionError::Emitter(
            ReferenceEmitterError::Execution(ReferenceError::OpaqueAlreadyPending)
        ))
    ));
    assert_eq!(host.calls, 0);
    assert!(matches!(
        execution.visible_state,
        ArchitecturallyVisibleState::Unsupported {
            boundary: ReferenceVisibilityBoundary::PendingOpaqueService,
            ..
        }
    ));
}

#[test]
fn completion_uses_reserved_capacity_without_a_second_charge() {
    let mut host = Host::default();
    let config = ExecutionConfig {
        max_steps: 1,
        max_events: 1,
        max_state_deltas: 1,
        max_opaque_invocations: 1,
        max_opaque_outputs: 2,
        ..ExecutionConfig::default()
    };
    let mut s = ExecutionSession::new(&mut host, config);
    s.prepare_opaque(OpaqueExecutionId(0), &descriptor(), &[bits(27, 64)])
        .unwrap();
    let state = s.suspend();
    let report = host.invoke_opaque_with_effects(state.pending_opaque().unwrap());
    let mut s = state.resume(&mut host);
    assert_eq!(
        s.complete_opaque(OpaqueExecutionId(0), report)
            .unwrap()
            .len(),
        2
    );
    assert!(matches!(
        s.charge_pure_step(),
        Err(ReferenceError::LimitExceeded {
            resource: ExecutionLimit::Steps,
            ..
        })
    ));
    let outcome = s.finish();
    assert_eq!(outcome.stats.steps, 1);
    assert_eq!(outcome.stats.events, 1);
    assert_eq!(outcome.stats.register_writes, 1);
    assert_eq!(outcome.stats.opaque_invocations, 1);
    assert_eq!(host.calls, 1);
}

#[test]
fn fault_trace_capacity_is_admitted_before_the_service_runs() {
    let mut host = Host {
        fault: true,
        ..Host::default()
    };
    let config = ReferenceEmitterConfig {
        execution: ExecutionConfig {
            max_events: 1,
            ..ExecutionConfig::default()
        },
        ..ReferenceEmitterConfig::default()
    };
    let mut e = ReferenceEmitter::new(&mut host, config);
    let arg = e.imm(27, 64);
    assert!(!e.prepare_opaque(&descriptor(), &[arg]));
    assert!(matches!(
        e.first_error(),
        Some(ReferenceEmitterError::Execution(
            ReferenceError::LimitExceeded {
                resource: ExecutionLimit::Events,
                limit: 1
            }
        ))
    ));
    drop(e);
    assert_eq!(host.calls, 0);
}
