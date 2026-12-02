//! Executable conformance corpus shared by the semantic VM and neutral stages.
//!
//! Comparisons deliberately discard emitter-local SSA/choice identifiers.  The
//! oracle surface is architectural state, ordered external events, terminal
//! control/faults, choice requests/correlation, and transaction visibility.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use architectura::ir::{
    register_view, BasicBlock, BlockId, Fragment, Function, Node, ParentReg, RtlEmitter, Terminator,
};
use architectura::record::{
    ActionRecorder, RecordedChoiceDomain, RecordedInstruction, SemanticAction,
};
use architectura::reference::{
    ArchitecturallyVisibleState, BitVector, ConcreteEnvironment, ExecutionConfig, ExecutionEvent,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
};
use architectura::simplify::{SimplifyConfig, SimplifyContext, SimplifyOutcome};
use architectura::symex::{
    build_symbolic_program_with_budget, execute as execute_symbolically, execute_with_context,
    EffectDecision, EffectPolicy, ExactByteMemory, ExactByteMemoryState,
    ExecutionContext as SymexExecutionContext, ExprArena, FaultEffect, MemoryLoad,
    MemoryLoadDecision, MemoryPolicy, MemoryStore, MemoryStoreDecision, PathExit, PolicyError,
    TransactionEffect, UnsupportedCallPolicy, UnsupportedIntrinsicPolicy, UnsupportedMemoryPolicy,
};
use architectura::x86::X86_MANIFEST;
use architectura_core::{
    load_program_json, load_program_ron, AddrSpace, ArtifactEnvelope, ChoiceDomain, ChoiceKey,
    ChoiceKind, ChoiceScope, FaultClass, FaultTrigger, IrEmitter, MemoryAccessRequest,
    OwnedProgram, ProgressModel, RegisterDesc, RegisterWritePolicy, SemanticControl,
    TransactionModel,
};
use archsem_conformance::{
    fixtures, run_fixture, Fixture, SymexExpectation, CORE_LIMITS, TEST_FAULT,
};

const REFERENCE_LIMITS: ExecutionConfig = ExecutionConfig {
    max_steps: 1_024,
    max_events: 256,
    max_state_deltas: 128,
    max_choice_cache_entries: 32,
    max_opaque_invocations: 16,
    max_opaque_outputs: 16,
};

const SYMEX_LIMITS: architectura::symex::ExecutionConfig = architectura::symex::ExecutionConfig {
    paths: architectura::symex::PathBudgets {
        max_steps_per_path: 1_024,
        max_paths: 16,
        max_block_visits_per_path: 4,
    },
    ..architectura::symex::ExecutionConfig::STANDARD
};

const SYMBOLIC_NODE_BUDGET: usize = 4_096;

#[derive(Clone, Copy)]
struct ConformanceEffects;

impl<M: MemoryPolicy> EffectPolicy<M> for ConformanceEffects {
    type State = ();

    fn initial_state(&self) -> Self::State {}

    fn begin_transaction(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _effect: TransactionEffect,
    ) -> Result<EffectDecision, PolicyError> {
        Ok(EffectDecision::Applied)
    }

    fn checkpoint(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
    ) -> Result<EffectDecision, PolicyError> {
        Ok(EffectDecision::Applied)
    }

    fn fault(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _effect: FaultEffect,
    ) -> Result<EffectDecision, PolicyError> {
        Ok(EffectDecision::Applied)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ConcreteMemoryEvent {
    Load {
        address: u64,
        request: MemoryAccessRequest,
        value_bits: u16,
        value: Vec<u64>,
    },
    Store {
        address: u64,
        request: MemoryAccessRequest,
        value_bits: u16,
        value: Vec<u64>,
    },
}

#[derive(Clone)]
struct TracingExactMemory {
    inner: ExactByteMemory,
    trace: Arc<Mutex<Vec<ConcreteMemoryEvent>>>,
}

impl TracingExactMemory {
    fn new() -> (Self, Arc<Mutex<Vec<ConcreteMemoryEvent>>>) {
        let trace = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                inner: ExactByteMemory::new(),
                trace: Arc::clone(&trace),
            },
            trace,
        )
    }

    fn push(&self, event: ConcreteMemoryEvent) {
        self.trace
            .lock()
            .expect("conformance memory trace lock is not poisoned")
            .push(event);
    }
}

impl MemoryPolicy for TracingExactMemory {
    type State = ExactByteMemoryState;

    fn initial_state(&self) -> Self::State {
        self.inner.initial_state()
    }

    fn load(
        &self,
        arena: &mut ExprArena,
        state: &mut Self::State,
        access: MemoryLoad<'_>,
    ) -> Result<MemoryLoadDecision, PolicyError> {
        let active = match access.condition {
            Some(condition) => arena
                .constant_u64(condition)?
                .is_some_and(|value| value & 1 != 0),
            None => true,
        };
        let address = match access.address {
            Some(address) => arena.constant_u64(address)?,
            None => None,
        };
        let request = access.request.clone();
        let mut resolved_request = request.clone();
        resolved_request.volatility = architectura_core::MemoryVolatility::NonVolatile;
        resolved_request.may_fault = architectura_core::MayFaultPolicy::Never;
        let decision = self.inner.load(
            arena,
            state,
            MemoryLoad {
                address: access.address,
                condition: access.condition,
                request: &resolved_request,
            },
        )?;
        if active
            && let MemoryLoadDecision::Value(value) = decision
            && let (Some(address), Some(limbs)) = (address, arena.constant_limbs(value)?)
        {
            self.push(ConcreteMemoryEvent::Load {
                address,
                request,
                value_bits: arena.bits(value)?,
                value: limbs.to_vec(),
            });
        }
        Ok(decision)
    }

    fn store(
        &self,
        arena: &mut ExprArena,
        state: &mut Self::State,
        access: MemoryStore<'_>,
    ) -> Result<MemoryStoreDecision, PolicyError> {
        let active = match access.condition {
            Some(condition) => arena
                .constant_u64(condition)?
                .is_some_and(|value| value & 1 != 0),
            None => true,
        };
        let address = match access.address {
            Some(address) => arena.constant_u64(address)?,
            None => None,
        };
        let value = match access.value {
            Some(value) => {
                let bits = arena.bits(value)?;
                arena
                    .constant_limbs(value)?
                    .map(|limbs| (bits, limbs.to_vec()))
            }
            None => None,
        };
        let request = access.request.clone();
        let mut resolved_request = request.clone();
        resolved_request.volatility = architectura_core::MemoryVolatility::NonVolatile;
        resolved_request.may_fault = architectura_core::MayFaultPolicy::Never;
        let decision = self.inner.store(
            arena,
            state,
            MemoryStore {
                address: access.address,
                value: access.value,
                condition: access.condition,
                request: &resolved_request,
            },
        )?;
        if active
            && let (MemoryStoreDecision::Applied, Some(address), Some((value_bits, value))) =
                (decision, address, value)
        {
            self.push(ConcreteMemoryEvent::Store {
                address,
                request,
                value_bits,
                value,
            });
        }
        Ok(decision)
    }
}

fn execute_effectful(
    program: &mut architectura::symex::SymbolicProgram,
) -> architectura::symex::ExecutionReport {
    let context = SymexExecutionContext::new(
        SYMEX_LIMITS,
        UnsupportedMemoryPolicy,
        UnsupportedIntrinsicPolicy,
        UnsupportedCallPolicy,
        ConformanceEffects,
    );
    execute_with_context(program, &context, &HashMap::new())
}

fn execute_with_exact_memory(
    program: &mut architectura::symex::SymbolicProgram,
) -> (
    architectura::symex::ExecutionReport,
    Vec<ConcreteMemoryEvent>,
) {
    let (memory, trace) = TracingExactMemory::new();
    let context = SymexExecutionContext::new(
        SYMEX_LIMITS,
        memory,
        UnsupportedIntrinsicPolicy,
        UnsupportedCallPolicy,
        ConformanceEffects,
    );
    let report = execute_with_context(program, &context, &HashMap::new());
    let trace = trace
        .lock()
        .expect("conformance memory trace lock is not poisoned")
        .clone();
    (report, trace)
}

fn run_vm<E: IrEmitter>(fixture: Fixture, emitter: &mut E) -> SemanticControl<E::Value> {
    run_fixture(fixture, emitter).unwrap_or_else(|error| {
        panic!("{} failed VM verification/execution: {error}", fixture.name)
    })
}

fn assert_checked_program_serializers(fixture: Fixture) {
    let borrowed_json = serde_json::to_string(fixture.program).unwrap_or_else(|error| {
        panic!("{} failed borrowed-program encoding: {error}", fixture.name)
    });
    let owned: OwnedProgram = serde_json::from_str(&borrowed_json).unwrap_or_else(|error| {
        panic!("{} failed owned-program projection: {error}", fixture.name)
    });
    let envelope = ArtifactEnvelope::semantic_program(owned);

    let json = serde_json::to_string(&envelope)
        .unwrap_or_else(|error| panic!("{} failed checked JSON encoding: {error}", fixture.name));
    load_program_json(&json, &CORE_LIMITS)
        .unwrap_or_else(|error| panic!("{} failed checked JSON reload: {error}", fixture.name));

    let ron = ron::to_string(&envelope)
        .unwrap_or_else(|error| panic!("{} failed checked RON encoding: {error}", fixture.name));
    load_program_ron(&ron, &CORE_LIMITS)
        .unwrap_or_else(|error| panic!("{} failed checked RON reload: {error}", fixture.name));
}

fn reference_config() -> ReferenceEmitterConfig {
    ReferenceEmitterConfig {
        execution: REFERENCE_LIMITS,
        control_limits: CORE_LIMITS,
        choice_context: architectura_core::ChoiceContext {
            instruction_execution: 0x1000,
            session: 7,
            machine_profile: 11,
            observation: 0,
        },
        sequential_atomics: false,
        opaque_expansion: architectura_core::OpaqueExpansion::NONE,
    }
}

fn execute_vm_reference(fixture: Fixture) -> ReferenceExecution {
    let mut environment = ConcreteEnvironment::new();
    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let control = run_vm(fixture, &mut emitter);
    emitter.finish_vm(Ok(control))
}

fn record_vm(fixture: Fixture) -> RecordedInstruction {
    let mut recorder = ActionRecorder::new();
    let control = run_vm(fixture, &mut recorder);
    recorder
        .finish(control)
        .unwrap_or_else(|error| panic!("{} record finalization failed: {error}", fixture.name))
}

fn lift_rtl(fixture: Fixture) -> Fragment {
    let mut emitter = RtlEmitter::new();
    let control = run_vm(fixture, &mut emitter);
    let fragment = emitter.finish(control);
    fragment
        .validate()
        .unwrap_or_else(|error| panic!("{} produced invalid RTL: {error}", fixture.name));
    fragment
}

fn replay_reference(fixture: Fixture, fragment: &Fragment) -> ReferenceExecution {
    let mut environment = ConcreteEnvironment::new();
    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let replay = fragment
        .replay_with_values(&mut emitter)
        .unwrap_or_else(|error| panic!("{} reference replay failed: {error}", fixture.name));
    emitter.finish_vm(Ok(replay.into_control()))
}

fn replay_record(fixture: Fixture, fragment: &Fragment) -> RecordedInstruction {
    let mut recorder = ActionRecorder::new();
    let replay = fragment
        .replay_with_values(&mut recorder)
        .unwrap_or_else(|error| panic!("{} recorder replay failed: {error}", fixture.name));
    recorder
        .finish(replay.into_control())
        .unwrap_or_else(|error| {
            panic!(
                "{} replay record finalization failed: {error}",
                fixture.name
            )
        })
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ChoiceDomainShape {
    Any,
    Masked {
        known_zero: Vec<u64>,
        known_one: Vec<u64>,
    },
    UnsignedRange {
        min: Vec<u64>,
        max: Vec<u64>,
    },
    Finite(Vec<Vec<u64>>),
    Unknown,
}

fn core_choice_domain(domain: ChoiceDomain) -> ChoiceDomainShape {
    match domain {
        ChoiceDomain::Any => ChoiceDomainShape::Any,
        ChoiceDomain::Masked {
            known_zero,
            known_one,
        } => ChoiceDomainShape::Masked {
            known_zero: known_zero.to_vec(),
            known_one: known_one.to_vec(),
        },
        ChoiceDomain::UnsignedRange { min, max } => ChoiceDomainShape::UnsignedRange {
            min: min.to_vec(),
            max: max.to_vec(),
        },
        ChoiceDomain::Finite(values) => ChoiceDomainShape::Finite(
            values
                .iter()
                .map(|alternative| alternative.limbs.to_vec())
                .collect(),
        ),
        _ => ChoiceDomainShape::Unknown,
    }
}

fn recorded_choice_domain(domain: &RecordedChoiceDomain) -> ChoiceDomainShape {
    match domain {
        RecordedChoiceDomain::Any => ChoiceDomainShape::Any,
        RecordedChoiceDomain::Masked {
            known_zero,
            known_one,
        } => ChoiceDomainShape::Masked {
            known_zero: known_zero.clone(),
            known_one: known_one.clone(),
        },
        RecordedChoiceDomain::UnsignedRange { min, max } => ChoiceDomainShape::UnsignedRange {
            min: min.clone(),
            max: max.clone(),
        },
        RecordedChoiceDomain::Finite(values) => ChoiceDomainShape::Finite(
            values
                .iter()
                .map(|alternative| alternative.limbs.clone())
                .collect(),
        ),
        _ => ChoiceDomainShape::Unknown,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum EffectShape {
    Choice {
        bits: u16,
        kind: ChoiceKind,
        scope: ChoiceScope,
        correlation: Option<ChoiceKey>,
        domain: ChoiceDomainShape,
    },
    Load(MemoryAccessRequest),
    LoadCond(MemoryAccessRequest),
    Store(MemoryAccessRequest),
    StoreCond(MemoryAccessRequest),
    WriteReg(RegisterDesc, RegisterWritePolicy),
    Commit,
    Fault(String, FaultTrigger, FaultClass),
    TrapIf(String, FaultTrigger, FaultClass),
}

fn recorded_effects(record: &RecordedInstruction) -> Vec<EffectShape> {
    record
        .semantic_actions()
        .filter_map(|action| match action {
            SemanticAction::Choice { spec } => Some(EffectShape::Choice {
                bits: spec.request.bits,
                kind: spec.request.kind,
                scope: spec.request.scope,
                correlation: spec.request.correlation,
                domain: recorded_choice_domain(&spec.request.domain),
            }),
            SemanticAction::Load { request, .. } => Some(EffectShape::Load(request.clone())),
            SemanticAction::LoadCond { request, .. } => {
                Some(EffectShape::LoadCond(request.clone()))
            }
            SemanticAction::Store { request, .. } => Some(EffectShape::Store(request.clone())),
            SemanticAction::StoreCond { request, .. } => {
                Some(EffectShape::StoreCond(request.clone()))
            }
            SemanticAction::WriteReg { reg, policy, .. } => {
                Some(EffectShape::WriteReg(*reg, *policy))
            }
            SemanticAction::Commit => Some(EffectShape::Commit),
            SemanticAction::Fault { kind } => Some(EffectShape::Fault(
                kind.name.to_string(),
                kind.trigger,
                kind.class,
            )),
            SemanticAction::TrapIf { kind, .. } => Some(EffectShape::TrapIf(
                kind.name.to_string(),
                kind.trigger,
                kind.class,
            )),
            _ => None,
        })
        .collect()
}

fn rtl_effects(fragment: &Fragment) -> Vec<EffectShape> {
    fragment
        .nodes_with_ids()
        .filter_map(|(_, node)| match node {
            Node::Choice { spec, .. } => Some(EffectShape::Choice {
                bits: spec.request.bits,
                kind: spec.request.kind,
                scope: spec.request.scope,
                correlation: spec.request.correlation,
                domain: core_choice_domain(spec.request.domain),
            }),
            Node::Load { request, .. } => Some(EffectShape::Load(request.as_ref().clone())),
            Node::LoadCond { request, .. } => Some(EffectShape::LoadCond(request.as_ref().clone())),
            Node::Store { request, .. } => Some(EffectShape::Store(request.as_ref().clone())),
            Node::StoreCond { request, .. } => {
                Some(EffectShape::StoreCond(request.as_ref().clone()))
            }
            Node::WriteReg { reg, policy, .. } => Some(EffectShape::WriteReg(*reg, *policy)),
            Node::Commit => Some(EffectShape::Commit),
            Node::Fault { kind } => Some(EffectShape::Fault(
                kind.name.to_owned(),
                kind.trigger,
                kind.class,
            )),
            Node::TrapIf { kind, .. } => Some(EffectShape::TrapIf(
                kind.name.to_owned(),
                kind.trigger,
                kind.class,
            )),
            _ => None,
        })
        .collect()
}

fn recorded_metadata(record: &RecordedInstruction) -> (TransactionModel, ProgressModel) {
    let mut transaction = TransactionModel::Restartable;
    let mut progress = ProgressModel::Exact;
    for action in record.semantic_actions() {
        match action {
            SemanticAction::Transaction { model } => transaction = *model,
            SemanticAction::Progress { model } => progress = *model,
            _ => {}
        }
    }
    (transaction, progress)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ArchitecturalEvent {
    RegisterRead(RegisterDesc, BitVector),
    RegisterWrite(RegisterDesc, BitVector, RegisterWritePolicy),
    MemoryLoad(BitVector, MemoryAccessRequest, BitVector),
    MemoryStore(BitVector, MemoryAccessRequest, BitVector),
    Choice {
        bits: u16,
        kind: ChoiceKind,
        scope: ChoiceScope,
        correlation: Option<ChoiceKey>,
        domain: ChoiceDomainShape,
        context: architectura_core::ChoiceContext,
        value: BitVector,
        cached: bool,
    },
    Other(String),
}

fn architectural_events(execution: &ReferenceExecution) -> Vec<ArchitecturalEvent> {
    execution
        .outcome
        .events
        .iter()
        .map(|event| match event {
            ExecutionEvent::RegisterRead { register, value } => {
                ArchitecturalEvent::RegisterRead(*register, value.clone())
            }
            ExecutionEvent::RegisterWrite(delta) => {
                ArchitecturalEvent::RegisterWrite(delta.register, delta.value.clone(), delta.policy)
            }
            ExecutionEvent::MemoryLoad {
                address,
                request,
                value,
            } => ArchitecturalEvent::MemoryLoad(address.clone(), request.clone(), value.clone()),
            ExecutionEvent::MemoryStore(delta) => ArchitecturalEvent::MemoryStore(
                delta.address.clone(),
                delta.request.clone(),
                delta.value.clone(),
            ),
            ExecutionEvent::Choice {
                spec,
                context,
                value,
                cached,
            } => ArchitecturalEvent::Choice {
                bits: spec.request.bits,
                kind: spec.request.kind,
                scope: spec.request.scope,
                correlation: spec.request.correlation,
                domain: core_choice_domain(spec.request.domain),
                context: *context,
                value: value.clone(),
                cached: *cached,
            },
            other => ArchitecturalEvent::Other(format!("{other:?}")),
        })
        .collect()
}

fn concrete_memory_events(execution: &ReferenceExecution) -> Vec<ConcreteMemoryEvent> {
    execution
        .outcome
        .events
        .iter()
        .filter_map(|event| match event {
            ExecutionEvent::MemoryLoad {
                address,
                request,
                value,
            } => Some(ConcreteMemoryEvent::Load {
                address: address.low_u64(),
                request: request.clone(),
                value_bits: value.bits(),
                value: value.limbs().to_vec(),
            }),
            ExecutionEvent::MemoryStore(delta) => Some(ConcreteMemoryEvent::Store {
                address: delta.address.low_u64(),
                request: delta.request.clone(),
                value_bits: delta.value.bits(),
                value: delta.value.limbs().to_vec(),
            }),
            _ => None,
        })
        .collect()
}

fn assert_same_completion(name: &str, left: &ReferenceExecution, right: &ReferenceExecution) {
    match (&left.completion, &right.completion) {
        (Ok(ReferenceCompletion::Control(left)), Ok(ReferenceCompletion::Control(right))) => {
            assert_eq!(left.kind(), right.kind(), "{name}: control kind differs");
            assert_eq!(
                format!("{left:?}"),
                format!("{right:?}"),
                "{name}: terminal control differs"
            );
        }
        (
            Ok(ReferenceCompletion::ArchitecturalExit(left)),
            Ok(ReferenceCompletion::ArchitecturalExit(right)),
        ) => assert_eq!(left, right, "{name}: architectural fault differs"),
        (left, right) => panic!("{name}: completion mismatch: {left:?} versus {right:?}"),
    }
}

fn assert_same_architecture(
    fixture: Fixture,
    oracle: &ReferenceExecution,
    candidate: &ReferenceExecution,
) {
    assert_eq!(
        architectural_events(oracle),
        architectural_events(candidate),
        "{}: ordered architectural events differ",
        fixture.name
    );
    assert_eq!(
        oracle.outcome.state_delta, candidate.outcome.state_delta,
        "{}: state delta differs",
        fixture.name
    );
    assert_eq!(
        oracle.visible_state, candidate.visible_state,
        "{}: exceptional visibility differs",
        fixture.name
    );
    assert_same_completion(fixture.name, oracle, candidate);
}

fn complete_single_block(fragment: Fragment) -> Function {
    let mut block = BasicBlock::new(BlockId(0), 0x1000);
    block.fragments.push(fragment);
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    assert!(function.insert_block(block).is_none());
    function
        .mark_complete()
        .expect("the one-block conformance function is valid");
    function
}

fn assert_symex_boundary_or_value(
    fixture: Fixture,
    fragment: Fragment,
    oracle: &ReferenceExecution,
) {
    let function = complete_single_block(fragment);
    let build = build_symbolic_program_with_budget(&function, &X86_MANIFEST, SYMBOLIC_NODE_BUDGET);

    match fixture.symex {
        SymexExpectation::ConcreteStackPointer(expected) => {
            let mut program = build.unwrap_or_else(|error| {
                panic!(
                    "{} unexpectedly crossed a symex boundary: {error}",
                    fixture.name
                )
            });
            let report = execute_symbolically(&mut program, &SYMEX_LIMITS, &HashMap::new());
            assert_eq!(report.paths.len(), 1, "{}: expected one path", fixture.name);
            let path = &report.paths[0];
            assert!(
                matches!(path.exit, PathExit::Return { target: None }),
                "{}: unexpected symbolic exit {:?}",
                fixture.name,
                path.exit
            );
            let stack_pointer = X86_MANIFEST.register_file.stack_pointer;
            let parent = register_view(stack_pointer, &X86_MANIFEST.register_file).parent;
            let expression = path.registers.get(&parent).unwrap_or_else(|| {
                panic!("{} did not expose the stack-pointer delta", fixture.name)
            });
            assert_eq!(
                program.arena().constant_u64(*expression).unwrap(),
                Some(expected),
                "{}: symbolic stack-pointer value differs",
                fixture.name
            );
            assert_eq!(
                final_register_value(oracle, parent),
                Some(expected),
                "{}: reference stack-pointer value differs",
                fixture.name
            );
        }
        SymexExpectation::ConcreteMemory {
            stack_pointer: expected,
            external_events,
        } => {
            let mut program = build.unwrap_or_else(|error| {
                panic!(
                    "{} unexpectedly failed symbolic construction: {error}",
                    fixture.name
                )
            });
            let (report, memory_events) = execute_with_exact_memory(&mut program);
            assert_eq!(report.paths.len(), 1, "{}: expected one path", fixture.name);
            let path = &report.paths[0];
            assert_eq!(
                path.exit,
                PathExit::Return { target: None },
                "{}: unexpected symbolic exit",
                fixture.name
            );
            let stack_pointer = X86_MANIFEST.register_file.stack_pointer;
            let parent = register_view(stack_pointer, &X86_MANIFEST.register_file).parent;
            let expression = path.registers.get(&parent).unwrap_or_else(|| {
                panic!("{} did not expose the stack-pointer delta", fixture.name)
            });
            assert_eq!(
                program.arena().constant_u64(*expression).unwrap(),
                Some(expected),
                "{}: symbolic stack-pointer value differs",
                fixture.name
            );
            assert_eq!(
                final_register_value(oracle, parent),
                Some(expected),
                "{}: reference stack-pointer value differs",
                fixture.name
            );
            assert_eq!(
                memory_events.len(),
                external_events,
                "{}: symbolic external-memory event count differs",
                fixture.name
            );
            assert_eq!(
                memory_events,
                concrete_memory_events(oracle),
                "{}: symbolic and reference memory traces differ",
                fixture.name
            );
        }
        SymexExpectation::RuntimeFault(expected) => {
            let mut program = build.unwrap_or_else(|error| {
                panic!("{} should build before its fault: {error}", fixture.name)
            });
            let report = execute_effectful(&mut program);
            assert!(matches!(
                report.paths.as_slice(),
                [path]
                    if path.exit == (PathExit::Fault {
                        kind: Some(expected),
                    })
            ));
        }
    }
}

fn final_register_value(execution: &ReferenceExecution, parent: ParentReg) -> Option<u64> {
    execution
        .outcome
        .state_delta
        .registers
        .iter()
        .rev()
        .find(|delta| delta.register.id == parent.id && delta.register.bits == parent.bits)
        .map(|delta| delta.value.low_u64())
}

#[test]
fn shared_corpus_agrees_across_vm_record_rtl_simplify_replay_and_supported_symex() {
    for fixture in fixtures() {
        fixture
            .program
            .verify_with_limits(&CORE_LIMITS)
            .unwrap_or_else(|error| panic!("{} failed static verification: {error}", fixture.name));
        assert_checked_program_serializers(fixture);

        let oracle = execute_vm_reference(fixture);
        let recorded = record_vm(fixture);
        let json = serde_json::to_vec(&recorded).unwrap_or_else(|error| {
            panic!("{} failed record serialization: {error}", fixture.name)
        });
        let round_trip = RecordedInstruction::from_json_slice_with_limits(&json, &CORE_LIMITS)
            .unwrap_or_else(|error| {
                panic!("{} failed checked record reload: {error}", fixture.name)
            });
        assert_eq!(
            recorded, round_trip,
            "{}: record round trip differs",
            fixture.name
        );

        let rtl = lift_rtl(fixture);
        assert_eq!(
            recorded_effects(&recorded),
            rtl_effects(&rtl),
            "{}: recorder and RTL effect order differ",
            fixture.name
        );
        assert_eq!(
            recorded_metadata(&recorded),
            (rtl.transaction, rtl.progress),
            "{}: transaction/progress metadata differs",
            fixture.name
        );
        assert_eq!(
            recorded.semantic_fidelity(),
            rtl.semantic_fidelity,
            "{}: fidelity differs",
            fixture.name
        );

        let replayed_record = replay_record(fixture, &rtl);
        assert_eq!(
            recorded_effects(&recorded),
            recorded_effects(&replayed_record),
            "{}: recorder replay effect order differs",
            fixture.name
        );
        let raw_replay = replay_reference(fixture, &rtl);
        assert_same_architecture(fixture, &oracle, &raw_replay);

        let mut simplified = rtl.clone();
        let mut simplifier = SimplifyContext::new(SimplifyConfig {
            max_iterations: 8,
            max_node_visits: 8_192,
            ..SimplifyConfig::default()
        });
        let report = simplifier
            .simplify_fragment(&mut simplified)
            .unwrap_or_else(|error| panic!("{} simplification failed: {error}", fixture.name));
        assert_eq!(
            report.outcome,
            SimplifyOutcome::Complete,
            "{} exhausted the simplifier budget",
            fixture.name
        );
        simplified
            .validate()
            .unwrap_or_else(|error| panic!("{} simplified to invalid RTL: {error}", fixture.name));
        let simplified_replay = replay_reference(fixture, &simplified);
        assert_same_architecture(fixture, &oracle, &simplified_replay);
        assert_symex_boundary_or_value(fixture, simplified, &oracle);
    }
}

#[test]
fn adversarial_outcomes_retain_choice_fault_guard_and_checkpoint_contracts() {
    let choice = execute_vm_reference(fixtures()[1]);
    assert!(matches!(
        choice.outcome.events.as_slice(),
        [
            ExecutionEvent::Choice { cached: false, .. },
            ExecutionEvent::Choice { cached: true, .. },
            ExecutionEvent::RegisterWrite(_),
        ]
    ));

    let true_trap = execute_vm_reference(fixtures()[3]);
    assert!(true_trap.outcome.state_delta.registers.is_empty());
    assert!(matches!(
        true_trap.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == TEST_FAULT
    ));

    let false_trap = execute_vm_reference(fixtures()[4]);
    assert!(matches!(
        false_trap.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(false_trap.outcome.state_delta.registers.len(), 1);

    let unconditional = execute_vm_reference(fixtures()[5]);
    assert!(matches!(
        unconditional.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == TEST_FAULT
    ));

    let checkpoint = execute_vm_reference(fixtures()[6]);
    let ArchitecturallyVisibleState::Unsupported {
        known_visible_prefix,
        ..
    } = checkpoint.visible_state
    else {
        panic!("restartable post-checkpoint mutation must expose a rollback boundary")
    };
    assert_eq!(checkpoint.outcome.state_delta.registers.len(), 2);
    assert_eq!(known_visible_prefix.registers.len(), 1);
    assert_eq!(known_visible_prefix.registers[0].value.low_u64(), 0x11);

    let progressive = execute_vm_reference(fixtures()[8]);
    assert!(matches!(
        progressive.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == TEST_FAULT
    ));
    assert_eq!(
        progressive.metadata.transaction_model,
        TransactionModel::Progressive
    );
    assert_eq!(
        progressive.metadata.progress_model,
        ProgressModel::CanonicalPrefix
    );
    let ArchitecturallyVisibleState::CanonicalPrefix(visible_prefix) = progressive.visible_state
    else {
        panic!("progressive canonical fault must retain its guaranteed visible prefix")
    };
    assert_eq!(visible_prefix.registers.len(), 2);
    assert_eq!(visible_prefix.registers[0].value.low_u64(), 0x31);
    assert_eq!(visible_prefix.registers[1].value.low_u64(), 0x32);
}

#[test]
fn budgets_are_explicit_and_reject_an_undersized_corpus_policy() {
    let fixture = fixtures()[0];
    let mut limits = CORE_LIMITS;
    limits.program_ops = 1;
    assert!(fixture.program.verify_with_limits(&limits).is_err());

    let mut environment = ConcreteEnvironment::new();
    let mut emitter = ReferenceEmitter::new(
        &mut environment,
        ReferenceEmitterConfig {
            execution: ExecutionConfig {
                max_steps: 1,
                ..REFERENCE_LIMITS
            },
            ..reference_config()
        },
    );
    let control = run_vm(fixture, &mut emitter);
    let execution = emitter.finish_vm(Ok(control));
    assert!(execution.completion.is_err());
}

#[test]
fn symbolic_concrete_results_are_literals_not_expression_identity_checks() {
    let fixture = fixtures()[0];
    let mut rtl = lift_rtl(fixture);
    let mut simplifier = SimplifyContext::new(SimplifyConfig {
        max_iterations: 8,
        max_node_visits: 8_192,
        ..SimplifyConfig::default()
    });
    assert_eq!(
        simplifier.simplify_fragment(&mut rtl).unwrap().outcome,
        SimplifyOutcome::Complete
    );
    let function = complete_single_block(rtl);
    let mut program =
        build_symbolic_program_with_budget(&function, &X86_MANIFEST, SYMBOLIC_NODE_BUDGET).unwrap();
    let report = execute_symbolically(&mut program, &SYMEX_LIMITS, &HashMap::new());
    let stack_pointer = X86_MANIFEST.register_file.stack_pointer;
    let parent = register_view(stack_pointer, &X86_MANIFEST.register_file).parent;
    let value = report.paths[0].registers[&parent];
    assert!(program.arena().constant_limbs(value).unwrap().is_some());
}

#[test]
fn false_guarded_memory_has_no_concrete_memory_event() {
    let execution = execute_vm_reference(fixtures()[2]);
    assert!(execution.outcome.state_delta.memory.is_empty());
    assert!(execution.outcome.events.iter().all(|event| !matches!(
        event,
        ExecutionEvent::MemoryLoad { .. } | ExecutionEvent::MemoryStore(_)
    )));
    let address = BitVector::from_u64(0x2000, 64).unwrap();
    let environment = ConcreteEnvironment::new();
    assert_eq!(environment.memory_byte(AddrSpace::Data, &address), None);
}

#[test]
fn concrete_register_and_memory_events_retain_program_order() {
    let wide = execute_vm_reference(fixtures()[0]);
    assert!(matches!(
        wide.outcome.events.as_slice(),
        [
            ExecutionEvent::RegisterWrite(_),
            ExecutionEvent::RegisterRead { .. },
            ExecutionEvent::RegisterWrite(_),
        ]
    ));

    let memory = execute_vm_reference(fixtures()[7]);
    assert!(matches!(
        memory.outcome.events.as_slice(),
        [
            ExecutionEvent::MemoryStore(_),
            ExecutionEvent::MemoryLoad { .. },
            ExecutionEvent::RegisterWrite(_),
        ]
    ));
    assert_eq!(memory.outcome.state_delta.memory.len(), 1);
    assert_eq!(memory.outcome.state_delta.memory[0].value.low_u64(), 0xcafe);
    assert_eq!(
        memory.outcome.state_delta.registers[0].value.low_u64(),
        0xcafe
    );
}
