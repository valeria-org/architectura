use std::num::NonZeroUsize;

use architectura::reference::{
    ArchitecturallyVisibleState, BitVector, ChoiceEnvironment, ConcreteEnvironment,
    EnvironmentError, ExecutionConfig, ExecutionEvent, ExecutionLimit, ExecutionSession,
    FaultInjectingEnvironment, FloatingPointEnvironment, FloatingPointRequest, MemoryAccessKind,
    MemoryEnvironment, MemoryStoreProgress, MemoryWriteFragment, NthMemoryFault, OpaqueEnvironment,
    OpaqueInvocation, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceError, ReferenceMemoryMutation, ReferenceTraceEvent, ReferenceVisibilityBoundary,
    RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, Atomicity, ChoiceContext, ChoiceSpec, FaultClass, FaultKind, FaultTrigger,
    GuestAtomicityPolicy, IrEmitter, MemoryAccessRequest, MemoryEndian, RegisterDesc,
    RegisterWritePolicy, SemanticControl, TransactionModel,
};

const POLICY: GuestAtomicityPolicy =
    GuestAtomicityPolicy::new(architectura_core::Architecture(1), 900);
const FAULT: FaultKind =
    FaultKind::new("test.store_progress", FaultTrigger::Page, FaultClass::Fault);

struct Environment {
    registers: ConcreteEnvironment,
    policy: GuestAtomicityPolicy,
    report: MemoryStoreProgress,
    bound: u16,
    calls: usize,
    legacy_calls: usize,
    legacy: bool,
    memory: [u8; 256],
    write_order: Vec<u8>,
}

impl Environment {
    fn new(writes: &[(u16, u16)], fault: bool) -> Self {
        Self {
            registers: ConcreteEnvironment::default(),
            policy: POLICY,
            report: MemoryStoreProgress {
                writes: writes
                    .iter()
                    .map(|&(offset_bytes, width_bits)| MemoryWriteFragment {
                        offset_bytes,
                        width_bits,
                        previous: None,
                        aarch64_asimd_access: None,
                    })
                    .collect(),
                fault: fault.then(|| {
                    EnvironmentError::architectural_memory_fault(FAULT, MemoryAccessKind::Store, 2)
                }),
            },
            bound: 2,
            calls: 0,
            legacy_calls: 0,
            legacy: false,
            memory: [0x5a; 256],
            write_order: Vec::new(),
        }
    }
}

impl RegisterEnvironment for Environment {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.registers.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.registers.write_register(register, value, policy)
    }
}
impl MemoryEnvironment for Environment {
    fn preflight_guest_atomicity(
        &self,
        policy: GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        if policy == self.policy {
            Ok(())
        } else {
            Err(EnvironmentError::unsupported("policy", "unknown"))
        }
    }
    fn memory_store_progress_bound(
        &self,
        _: &BitVector,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        Ok((!self.legacy).then_some(self.bound))
    }
    fn store_memory_progress(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<MemoryStoreProgress, EnvironmentError> {
        self.calls += 1;
        let mut bytes: Vec<u8> = value
            .limbs()
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        bytes.truncate(usize::from(request.data_width_bits / 8));
        if request.endian == MemoryEndian::Big {
            bytes.reverse();
        }
        for fragment in &self.report.writes {
            let start = usize::from(fragment.offset_bytes);
            let end = start + usize::from(fragment.width_bits / 8);
            if let Some(span) = bytes.get(start..end) {
                for (offset, byte) in span.iter().enumerate() {
                    let cell = (address.low_u64() as u8).wrapping_add((start + offset) as u8);
                    self.memory[usize::from(cell)] = *byte;
                    self.write_order.push(cell);
                }
            }
        }
        Ok(self.report.clone())
    }
    fn load_memory(
        &mut self,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        if self.policy == architectura::arm64::pair_memory::SIMD_ORDERED {
            self.calls += 1;
            return Err(self.report.fault.clone().expect("scripted load fault"));
        }
        Err(EnvironmentError::unsupported("load", "unused"))
    }
    fn store_memory(
        &mut self,
        _: &BitVector,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.legacy_calls += 1;
        Ok(None)
    }
}
impl ChoiceEnvironment for Environment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.registers.choose(spec, context)
    }
}
impl OpaqueEnvironment for Environment {
    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        if let Some(bound) = architectura::reference::aarch64_ordered_simd::effect_bound(invocation)
        {
            return Ok(Some(bound));
        }
        self.registers.opaque_effect_bound(invocation)
    }

    fn invoke_opaque_with_effects(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<architectura::reference::OpaqueResult, EnvironmentError> {
        match invocation.descriptor.identity.name.as_str() {
            "aarch64.rcpc.simd.load" | "aarch64.rcpc.simd.store" => {
                architectura::reference::aarch64_ordered_simd::invoke(
                    self,
                    invocation,
                    Default::default(),
                    None,
                )?
                .ok_or_else(|| {
                    EnvironmentError::failure("ordered SIMD", "missing transfer service")
                })
            }
            _ => self.registers.invoke_opaque_with_effects(invocation),
        }
    }

    fn invoke_opaque(
        &mut self,
        _: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        Err(EnvironmentError::unsupported("opaque", "unused"))
    }
}
impl FloatingPointEnvironment for Environment {
    fn evaluate_fp(&mut self, _: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported("fp", "unused"))
    }
}

fn request(endian: MemoryEndian) -> MemoryAccessRequest {
    let mut request = MemoryAccessRequest::new(AddrSpace::Data, 8, 128, 8, endian);
    request.atomicity = Atomicity::GuestDefined {
        policy: POLICY,
        group: None,
    };
    request
}
fn value() -> BitVector {
    BitVector::from_u128(0x8877665544332211_ffeeddccbbaa0099, 128).unwrap()
}
fn address() -> BitVector {
    BitVector::from_u64(252, 8).unwrap()
}

#[test]
fn store_progress_preserves_order_endian_wrap_and_complete_root() {
    for endian in [MemoryEndian::Little, MemoryEndian::Big] {
        let mut environment = Environment::new(&[(8, 64), (0, 64)], false);
        environment.report.writes[0].previous = Some(BitVector::from_u64(7, 64).unwrap());
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::STANDARD);
        let request = request(endian);
        session
            .store_memory(&address(), &value(), &request)
            .unwrap();
        let outcome = session.finish();
        assert_eq!(environment.calls, 1);
        assert_eq!(environment.legacy_calls, 0);
        let little = [
            0x99, 0x00, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
            0x77, 0x88,
        ];
        for offset in 0..16 {
            let expected_byte = little[if endian == MemoryEndian::Little {
                offset
            } else {
                15 - offset
            }];
            assert_eq!(
                environment.memory[usize::from(252u8.wrapping_add(offset as u8))],
                expected_byte
            );
        }
        assert_eq!(
            environment.write_order,
            (4u8..12)
                .chain(252u8..=255)
                .chain(0u8..4)
                .collect::<Vec<_>>()
        );
        assert_eq!(outcome.stats.memory_writes, 2);
        assert_eq!(outcome.stats.events, 1);
        let ExecutionEvent::MemoryStoreProgress {
            address: root,
            request: contract,
            value: payload,
            writes,
            completed,
        } = &outcome.events[0]
        else {
            panic!()
        };
        assert_eq!(root, &address());
        assert_eq!(contract, &request);
        assert_eq!(payload, &value());
        assert!(*completed);
        assert_eq!(writes, &outcome.state_delta.memory);
        assert_eq!(writes[0].address.low_u64(), 4);
        assert_eq!(writes[1].address.low_u64(), 252);
        let expected = if endian == MemoryEndian::Little {
            [0x8877665544332211, 0xffeeddccbbaa0099]
        } else {
            [0xffeeddccbbaa0099, 0x8877665544332211]
        };
        for (write, expected) in writes.iter().zip(expected) {
            assert_eq!(write.value.low_u64(), expected);
            assert_eq!(write.request.data_width_bits, 64);
            assert_eq!(write.request.atomicity, request.atomicity);
        }
        assert_eq!(writes[0].previous.as_ref().unwrap().low_u64(), 7);
    }
}

#[test]
fn store_progress_fault_records_only_completed_bytes() {
    for spans in [vec![], vec![(8, 64)], vec![(9, 8), (8, 8)]] {
        let mut environment = Environment::new(&spans, true);
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::STANDARD);
        assert!(matches!(
            session.store_memory(&address(), &value(), &request(MemoryEndian::Little)),
            Err(ReferenceError::Environment(
                EnvironmentError::ArchitecturalMemoryFault { .. }
            ))
        ));
        let outcome = session.finish();
        assert_eq!(outcome.state_delta.memory.len(), spans.len());
        assert_eq!(outcome.events.len(), usize::from(!spans.is_empty()));
        let little = [
            0x99, 0x00, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
            0x77, 0x88,
        ];
        let mut expected = [0x5a; 256];
        for &(offset, width) in &spans {
            for byte in offset..offset + width / 8 {
                expected[usize::from(252u8.wrapping_add(byte as u8))] = little[usize::from(byte)];
            }
        }
        assert_eq!(environment.memory, expected);
        if let Some(ExecutionEvent::MemoryStoreProgress { completed, .. }) = outcome.events.first()
        {
            assert!(!completed);
        }
    }
}

#[test]
fn store_progress_reserves_limits_before_callback() {
    for (config, resource) in [
        (
            ExecutionConfig {
                max_state_deltas: 1,
                ..ExecutionConfig::STANDARD
            },
            ExecutionLimit::StateDeltas,
        ),
        (
            ExecutionConfig {
                max_steps: 1,
                ..ExecutionConfig::STANDARD
            },
            ExecutionLimit::Steps,
        ),
        (
            ExecutionConfig {
                max_events: 0,
                ..ExecutionConfig::STANDARD
            },
            ExecutionLimit::Events,
        ),
    ] {
        let mut environment = Environment::new(&[(8, 64)], true);
        let mut session = ExecutionSession::new(&mut environment, config);
        assert!(
            matches!(session.store_memory(&address(), &value(), &request(MemoryEndian::Little)),
            Err(ReferenceError::LimitExceeded { resource: actual, .. }) if actual == resource)
        );
        assert!(session.finish().state_delta.memory.is_empty());
        assert_eq!(environment.calls, 0);
    }
}

#[test]
fn invalid_store_progress_is_an_explicit_unknown_effect_boundary() {
    for spans in [
        vec![],
        vec![(0, 64), (0, 64)],
        vec![(0, 8), (1, 8), (2, 8)],
        vec![(12, 64)],
        vec![(0, 0)],
        vec![(0, 1)],
        vec![(0, 64)],
    ] {
        let mut environment = Environment::new(&spans, false);
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let address = emitter.imm(0, 8);
        let data = emitter.imm_u128(1, 128);
        emitter.store(address, data, request(MemoryEndian::Little));
        let execution = emitter.finish_vm(Ok(SemanticControl::fallthrough(
            architectura_core::DecodeTransitionIntent::Preserve,
            architectura_core::SemanticFidelity::exact(
                architectura_core::ObservableFacets::MEMORY,
                architectura_core::DeterminismClass::Deterministic,
            ),
        )
        .unwrap()));
        assert!(execution.completion.is_err());
        assert!(execution.outcome.unreported_memory_effects);
        assert!(matches!(
            execution.visible_state,
            ArchitecturallyVisibleState::Unsupported {
                boundary: ReferenceVisibilityBoundary::InvalidMemoryStoreProgress,
                ..
            }
        ));
    }
}

#[test]
fn store_progress_rejects_invalid_previous_values_and_non_store_faults() {
    for invalid_previous in [false, true] {
        let mut environment = Environment::new(&[(8, 64)], true);
        if invalid_previous {
            environment.report.writes[0].previous = Some(BitVector::from_u64(1, 32).unwrap());
        } else {
            environment.report.fault = Some(EnvironmentError::architectural_memory_fault(
                FAULT,
                MemoryAccessKind::Load,
                1,
            ));
        }
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::STANDARD);
        assert!(session
            .store_memory(&address(), &value(), &request(MemoryEndian::Little))
            .is_err());
        assert!(session.finish().unreported_memory_effects);
        assert_eq!(environment.calls, 1);
    }
}

#[test]
fn store_progress_rejects_unsupported_shapes_before_callback() {
    use architectura_core::{
        AddressableUnitWidth, AtomicGroupId, AtomicGroupMembership, TransferMask, TransferMaskUnit,
    };
    let mut requests = vec![request(MemoryEndian::Little); 5];
    requests[0].atomicity = Atomicity::NonAtomic;
    requests[1].endian = MemoryEndian::Unknown;
    requests[2].addressable_unit = AddressableUnitWidth::Bits(16);
    requests[3].transfer_mask = TransferMask::Dynamic {
        unit: TransferMaskUnit::Byte,
    };
    requests[4].atomicity = Atomicity::GuestDefined {
        policy: POLICY,
        group: Some(AtomicGroupMembership {
            group: AtomicGroupId(1),
            member_index: 0,
            member_count: 2,
        }),
    };
    for request in requests {
        let mut environment = Environment::new(&[(0, 128)], false);
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::STANDARD);
        assert!(session
            .store_memory(&address(), &value(), &request)
            .is_err());
        assert!(!session.finish().unreported_memory_effects);
        assert_eq!(environment.calls, 0);
    }
}

#[test]
fn invalid_store_progress_plans_reject_before_callback() {
    for bound in [0, 17] {
        let mut environment = Environment::new(&[(0, 128)], false);
        environment.bound = bound;
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::STANDARD);
        assert!(matches!(
            session.store_memory(&address(), &value(), &request(MemoryEndian::Little)),
            Err(ReferenceError::InvalidMemoryStoreProgress(_))
        ));
        assert!(!session.finish().unreported_memory_effects);
        assert_eq!(environment.calls, 0);
    }
}

#[test]
fn store_progress_fault_trace_precedes_exit_and_suppresses_later_write() {
    let register = RegisterDesc::physical(0, 0, 64);
    for transaction in [
        TransactionModel::Progressive,
        TransactionModel::Restartable,
        TransactionModel::PermittedMemorySubset,
    ] {
        let mut environment = Environment::new(&[(8, 64)], true);
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        emitter.set_transaction_model(transaction);
        let address = emitter.imm(0, 8);
        let data = emitter.imm_u128(1, 128);
        emitter.store(address, data, request(MemoryEndian::Little));
        let after = emitter.imm(9, 64);
        emitter.write_reg(register, after);
        let execution = emitter.finish_vm(Ok(SemanticControl::fallthrough(
            architectura_core::DecodeTransitionIntent::Preserve,
            architectura_core::SemanticFidelity::exact(
                architectura_core::ObservableFacets::MEMORY,
                architectura_core::DeterminismClass::Deterministic,
            ),
        )
        .unwrap()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(_))
        ));
        assert_eq!(execution.outcome.state_delta.memory.len(), 1);
        assert!(execution.outcome.state_delta.registers.is_empty());
        assert!(matches!(
            execution.trace[1],
            ReferenceTraceEvent::External { event_index: 0 }
        ));
        assert!(matches!(
            execution.trace[2],
            ReferenceTraceEvent::MemoryFault { .. }
        ));
        match transaction {
            TransactionModel::Progressive => assert!(matches!(
                execution.visible_state,
                ArchitecturallyVisibleState::Exact(_)
            )),
            TransactionModel::Restartable => assert!(matches!(
                execution.visible_state,
                ArchitecturallyVisibleState::Unsupported {
                    boundary: ReferenceVisibilityBoundary::RestartableRollbackRequired,
                    ..
                }
            )),
            TransactionModel::PermittedMemorySubset => {
                let ArchitecturallyVisibleState::PermittedMemorySubset {
                    optionally_visible, ..
                } = execution.visible_state
                else {
                    panic!()
                };
                assert!(
                    matches!(&optionally_visible[0], ReferenceMemoryMutation::StoreFragment {
                    fragment_index: 0, request: root, delta, ..
                } if root.data_width_bits == 128 && delta.request.data_width_bits == 64)
                );
            }
            TransactionModel::Aarch64StructuredStore => {
                unreachable!("the loop iterates the three generic models only")
            }
        }
    }
}

#[test]
fn legacy_store_budget_and_event_are_unchanged() {
    let mut environment = Environment::new(&[], false);
    environment.legacy = true;
    let mut session = ExecutionSession::new(
        &mut environment,
        ExecutionConfig {
            max_steps: 1,
            max_events: 1,
            max_state_deltas: 1,
            ..ExecutionConfig::STANDARD
        },
    );
    session
        .store_memory(&address(), &value(), &request(MemoryEndian::Little))
        .unwrap();
    assert!(matches!(
        session.finish().events[0],
        ExecutionEvent::MemoryStore(_)
    ));
    assert_eq!(environment.calls, 0);
    assert_eq!(environment.legacy_calls, 1);
}

#[test]
fn fault_injector_counts_logical_access_once_and_planning_never() {
    let inner = Environment::new(&[(8, 64), (0, 64)], false);
    let mut environment = FaultInjectingEnvironment::new(
        inner,
        NthMemoryFault::any(NonZeroUsize::new(2).unwrap(), FAULT),
    );
    let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::STANDARD);
    session
        .store_memory(&address(), &value(), &request(MemoryEndian::Little))
        .unwrap();
    assert!(matches!(
        session.store_memory(&address(), &value(), &request(MemoryEndian::Little)),
        Err(ReferenceError::Environment(
            EnvironmentError::ArchitecturalMemoryFault { ordinal: 2, .. }
        ))
    ));
    assert_eq!(session.finish().state_delta.memory.len(), 2);
    assert_eq!(environment.selected_accesses(), 2);
    assert_eq!(environment.inner().calls, 1);
}

#[test]
fn conditional_store_progress_skips_false_and_retains_true_fault_trace() {
    use architectura_core::{FalseGuardEffect, FalseLoadValue, GuardEvaluation, GuardPolicy};
    for taken in [false, true] {
        let mut environment = Environment::new(&[(8, 64)], true);
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        emitter.set_transaction_model(TransactionModel::Progressive);
        let address = emitter.imm(0, 8);
        let data = emitter.imm_u128(1, 128);
        let condition = emitter.imm(u64::from(taken), 1);
        let mut request = request(MemoryEndian::Little);
        request.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::LAZY,
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            false_load: FalseLoadValue::NotApplicable,
        };
        emitter.store_cond(address, data, condition, request);
        let execution = emitter.finish_vm(Ok(SemanticControl::fallthrough(
            architectura_core::DecodeTransitionIntent::Preserve,
            architectura_core::SemanticFidelity::exact(
                architectura_core::ObservableFacets::MEMORY,
                architectura_core::DeterminismClass::Deterministic,
            ),
        )
        .unwrap()));
        assert_eq!(environment.calls, usize::from(taken));
        assert_eq!(
            execution.outcome.state_delta.memory.len(),
            usize::from(taken)
        );
        assert!(
            matches!(&execution.trace[1], ReferenceTraceEvent::GuardedMemory {
            taken: actual, .. } if *actual == taken)
        );
        if taken {
            assert!(matches!(
                execution.trace[2],
                ReferenceTraceEvent::External { event_index: 0 }
            ));
            assert!(matches!(
                execution.trace[3],
                ReferenceTraceEvent::MemoryFault { .. }
            ));
            assert!(matches!(
                execution.completion,
                Ok(ReferenceCompletion::ArchitecturalExit(_))
            ));
        } else {
            assert!(execution.outcome.events.is_empty());
            assert!(matches!(
                execution.completion,
                Ok(ReferenceCompletion::Control(_))
            ));
            assert_eq!(environment.memory, [0x5a; 256]);
        }
    }
}

#[test]
fn store_progress_trace_and_fault_steps_are_reserved_before_any_bytes_change() {
    for (conditional, events, steps) in [(false, 1, 10), (true, 2, 10), (false, 10, 3)] {
        let mut environment = Environment::new(&[(8, 64)], true);
        let mut emitter = ReferenceEmitter::new(
            &mut environment,
            ReferenceEmitterConfig {
                execution: ExecutionConfig {
                    max_events: events,
                    max_steps: steps,
                    ..ExecutionConfig::STANDARD
                },
                ..ReferenceEmitterConfig::default()
            },
        );
        let address = emitter.imm(0, 8);
        let data = emitter.imm_u128(1, 128);
        let request = request(MemoryEndian::Little);
        if conditional {
            use architectura_core::{
                FalseGuardEffect, FalseLoadValue, GuardEvaluation, GuardPolicy,
            };
            let condition = emitter.imm(1, 1);
            let mut request = request;
            request.guard = GuardPolicy::Conditional {
                evaluation: GuardEvaluation::LAZY,
                false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                false_load: FalseLoadValue::NotApplicable,
            };
            emitter.store_cond(address, data, condition, request);
        } else {
            emitter.store(address, data, request);
        }
        assert!(emitter.first_error().is_some());
        drop(emitter);
        assert_eq!(environment.calls, 0);
        assert_eq!(environment.memory, [0x5a; 256]);
    }
}

#[test]
fn completed_store_progress_checkpoint_survives_later_fault() {
    let environment = Environment::new(&[(8, 64), (0, 64)], false);
    let mut environment = FaultInjectingEnvironment::new(
        environment,
        NthMemoryFault::any(NonZeroUsize::new(2).unwrap(), FAULT),
    );
    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    emitter.set_transaction_model(TransactionModel::Restartable);
    let address = emitter.imm(0, 8);
    let data = emitter.imm_u128(1, 128);
    emitter.store(address.clone(), data.clone(), request(MemoryEndian::Little));
    emitter.commit_effects();
    emitter.store(address, data, request(MemoryEndian::Little));
    let execution = emitter.finish_vm(Ok(SemanticControl::fallthrough(
        architectura_core::DecodeTransitionIntent::Preserve,
        architectura_core::SemanticFidelity::exact(
            architectura_core::ObservableFacets::MEMORY,
            architectura_core::DeterminismClass::Deterministic,
        ),
    )
    .unwrap()));
    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(_))
    ));
    let ArchitecturallyVisibleState::Exact(visible) = execution.visible_state else {
        panic!()
    };
    assert_eq!(visible.memory.len(), 2);
    assert_eq!(visible, execution.outcome.state_delta);
    assert_eq!(environment.inner().calls, 1);
}

#[test]
fn indivisible_span_remains_one_optional_visibility_unit() {
    let mut environment = Environment::new(&[(0, 128)], false);
    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    emitter.set_transaction_model(TransactionModel::PermittedMemorySubset);
    let address = emitter.imm(0, 8);
    let data = emitter.imm_u128(1, 128);
    emitter.store(address, data, request(MemoryEndian::Little));
    emitter.fault(FAULT);
    let execution = emitter.finish_vm(Ok(SemanticControl::fallthrough(
        architectura_core::DecodeTransitionIntent::Preserve,
        architectura_core::SemanticFidelity::exact(
            architectura_core::ObservableFacets::MEMORY,
            architectura_core::DeterminismClass::Deterministic,
        ),
    )
    .unwrap()));
    let ArchitecturallyVisibleState::PermittedMemorySubset {
        optionally_visible, ..
    } = execution.visible_state
    else {
        panic!()
    };
    assert_eq!(optionally_visible.len(), 1);
    assert!(
        matches!(&optionally_visible[0], ReferenceMemoryMutation::StoreFragment { delta, .. }
        if delta.value.bits() == 128 && delta.request.data_width_bits == 128)
    );
}

#[test]
fn ordered_simd_q_fault_keeps_the_reported_store_units_and_no_load_result() {
    use architectura::arm64::regmap;
    for load in [false, true] {
        for completed in 0..=1 {
            let writes = if !load && completed == 1 {
                &[(0, 64)][..]
            } else {
                &[]
            };
            let mut env = Environment::new(writes, true);
            env.policy = architectura::arm64::pair_memory::SIMD_ORDERED;
            env.registers = super::arm64_unscaled_memory::simd_environment();
            env.report.fault = Some(EnvironmentError::architectural_memory_fault(
                FAULT,
                if load {
                    MemoryAccessKind::Load
                } else {
                    MemoryAccessKind::Store
                },
                completed + 1,
            ));
            let base = regmap::gpr(1, 64);
            let dst = RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128);
            let old = BitVector::from_u128(u128::MAX, 128).unwrap();
            env.registers
                .set_register(base, BitVector::from_u64(0x4000, 64).unwrap())
                .unwrap();
            env.registers.set_register(dst, old.clone()).unwrap();
            env.registers
                .set_register(regmap::scalable_vector(0), BitVector::zero(2048).unwrap())
                .unwrap();
            let result = super::arm64_unscaled_memory::run_ordered_simd(&mut env, 128, 0, 0, load);
            assert!(
                matches!(result.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == FAULT),
                "{:?}",
                result.completion
            );
            assert_eq!(env.calls, 1);
            assert!(result.outcome.state_delta.registers.is_empty());
            assert_eq!(env.registers.register(dst), Some(&old));
            assert_eq!(env.registers.register(base).unwrap().low_u64(), 0x4000);
            assert_eq!(result.outcome.state_delta.memory.len(), writes.len());
            if !writes.is_empty() {
                let delta = &result.outcome.state_delta.memory[0];
                assert_eq!(
                    (delta.address.low_u64(), delta.request.data_width_bits),
                    (0x4000, 64)
                );
                assert!(matches!(
                    result.visible_state,
                    ArchitecturallyVisibleState::PermittedMemorySubset { .. }
                ));
                assert_eq!(env.memory[..8], [0xff; 8]);
            }
            assert_eq!(&env.memory[8..16], &[0x5a; 8]);
        }
    }
}
