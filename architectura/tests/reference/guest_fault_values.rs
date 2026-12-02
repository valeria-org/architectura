use architectura::reference::*;
use architectura_core::*;

const FAULT: FaultKind = FaultKind::software("test.language.error");
const BEFORE: RegisterDesc = RegisterDesc::physical(0, 255, 64);
const AFTER: RegisterDesc = RegisterDesc::physical(1, 255, 64);
struct Environment {
    state: ConcreteEnvironment,
    value: BitVector,
    reported: bool,
    calls: usize,
}
impl RegisterEnvironment for Environment {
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
impl MemoryEnvironment for Environment {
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
impl ChoiceEnvironment for Environment {
    fn choose(&mut self, s: ChoiceSpec, c: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        self.state.choose(s, c)
    }
}
impl FloatingPointEnvironment for Environment {
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.state.evaluate_fp(r)
    }
}
impl OpaqueEnvironment for Environment {
    fn opaque_effect_bound(
        &self,
        _: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        Ok(self.reported.then_some(0))
    }
    fn invoke_opaque(
        &mut self,
        _: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.calls += 1;
        Err(EnvironmentError::architectural_fault_with_value(
            FAULT,
            self.value.clone(),
        ))
    }
    fn invoke_opaque_with_effects(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let fault = self.invoke_opaque(i).unwrap_err();
        Ok(OpaqueResult {
            outputs: vec![],
            effects: self.reported.then(StateDelta::default),
            fault: Some(fault),
        })
    }
}
fn descriptor(faulting: bool) -> OpaqueIntrinsic {
    let mut d = OpaqueIntrinsic::legacy_effect("test.language.raise", 0, &[], true);
    d.memory = OpaqueMemoryBehavior::None;
    if !faulting {
        d.faults = OpaqueFaultBehavior::None;
    }
    d
}
fn program<E: IrEmitter>(e: &mut E, d: OpaqueIntrinsic) {
    let before = e.imm(11, 64);
    e.write_reg(BEFORE, before);
    e.opaque_intrinsic(d, &[]);
    let after = e.imm(22, 64);
    e.write_reg(AFTER, after);
}
fn run(value: u128, reported: bool, rtl: Option<bool>, faulting: bool) -> ReferenceExecution {
    let mut env = Environment {
        state: ConcreteEnvironment::new(),
        value: BitVector::from_u128(value, 128).unwrap(),
        reported,
        calls: 0,
    };
    let mut reference = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let control = if let Some(optimize) = rtl {
        let mut capture = architectura::ir::RtlEmitter::new();
        program(&mut capture, descriptor(faulting));
        let mut fragment = capture.finish_legacy(ControlEffect::FallThrough);
        if optimize {
            fragment
                .optimize(architectura::ir::OptimizeConfig::default())
                .unwrap();
        }
        let mut record = architectura::record::ActionRecorder::new();
        let c = fragment.replay(&mut record).unwrap();
        let record = record.finish(c).unwrap();
        let wire = serde_json::to_vec(&record).unwrap();
        assert_eq!(
            record,
            architectura::record::RecordedInstruction::from_json_slice(&wire).unwrap()
        );
        fragment.replay(&mut reference).unwrap()
    } else {
        program(&mut reference, descriptor(faulting));
        SemanticControl::fallthrough(DecodeTransitionIntent::default(), SemanticFidelity::UNKNOWN)
            .unwrap()
    };
    let execution = reference.finish_vm(Ok(control));
    assert_eq!(env.calls, 1);
    assert_eq!(env.state.register(BEFORE).unwrap().low_u64(), 11);
    assert!(env.state.register(AFTER).is_none());
    execution
}
#[test]
fn guest_values_survive_direct_and_optimized_rtl_with_recording_round_trips() {
    for value in [
        0,
        1u128 << 64,
        (3u128 << 64) | 0x8000000000000000,
        (3u128 << 64) | 0x7ff0000000000001,
        (5u128 << 64) | 0xabcdef0123456789,
        u128::MAX,
    ] {
        for reported in [false, true] {
            let direct = run(value, reported, None, true);
            assert!(
                matches!(direct.completion,Ok(ReferenceCompletion::ArchitecturalExit(e)) if e.kind==FAULT && e.source==ReferenceExitSource::GuestServiceFault && e.error_code.is_none())
            );
            let expected = BitVector::from_u128(value, 128).unwrap();
            assert!(direct.trace.iter().any(|e|matches!(e,ReferenceTraceEvent::FaultWithValue{kind,value} if *kind==FAULT && *value==expected)));
            assert!(direct.outcome.events.iter().any(|e|matches!(e,ExecutionEvent::Opaque{fault:Some(EnvironmentError::ArchitecturalValueFault{kind,value}),..} if *kind==FAULT && **value==expected)));
            for path in [Some(false), Some(true)] {
                let replay = run(value, reported, path, true);
                assert_eq!(direct.outcome, replay.outcome);
                assert_eq!(direct.trace, replay.trace);
                assert_eq!(
                    format!("{:?}", direct.completion),
                    format!("{:?}", replay.completion)
                );
            }
        }
    }
}
#[test]
fn value_faults_cannot_escape_a_nonfaulting_service_contract() {
    for path in [None, Some(false), Some(true)] {
        assert!(run(0, true, path, false).completion.is_err());
    }
}
#[test]
fn exact_behavior_comparison_keeps_exception_values_distinct_and_bounded() {
    let first = run(1, true, None, true);
    let second = run(2, true, None, true);
    let a = InstructionBehavior::from_execution(&first, &BehaviorSetLimits::STANDARD).unwrap();
    let b = InstructionBehavior::from_execution(&second, &BehaviorSetLimits::STANDARD).unwrap();
    assert_ne!(a, b);
    let limits = BehaviorSetLimits {
        max_event_values_per_behavior: 0,
        ..BehaviorSetLimits::STANDARD
    };
    assert!(matches!(
        InstructionBehavior::from_execution(&first, &limits),
        Err(BehaviorExtractionError::LimitExceeded {
            resource: BehaviorSetResource::EventValues,
            ..
        })
    ));
}

#[test]
fn the_legacy_opaque_adapter_retains_a_value_fault_as_a_reported_exit() {
    struct Legacy(BitVector);
    impl OpaqueEnvironment for Legacy {
        fn invoke_opaque(
            &mut self,
            _: OpaqueInvocation<'_>,
        ) -> Result<Vec<BitVector>, EnvironmentError> {
            Err(EnvironmentError::architectural_fault_with_value(
                FAULT,
                self.0.clone(),
            ))
        }
    }
    let value = BitVector::from_u128(u128::MAX, 128).unwrap();
    let mut env = Legacy(value.clone());
    let d = descriptor(true);
    let result = env
        .invoke_opaque_with_effects(OpaqueInvocation {
            execution: OpaqueExecutionId(0),
            descriptor: &d,
            arguments: &[],
        })
        .unwrap();
    assert!(result.outputs.is_empty());
    assert!(result.effects.is_none());
    assert_eq!(
        result.fault,
        Some(EnvironmentError::architectural_fault_with_value(
            FAULT, value
        ))
    );
}
