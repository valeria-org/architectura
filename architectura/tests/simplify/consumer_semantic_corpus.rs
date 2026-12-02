//! Consumer-shaped preservation gates for neutral semantics.
//!
//! The fixture names are evidence labels only.  This suite never infers a
//! dispatcher, virtual ISA, stack convention, code phase, or alias relation.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use architectura::ir::{
    register_view, BasicBlock, BlockId, DependencyKind, DependencySource, EventId,
    ExecutionObservation, ExternalOriginIdentity, Fragment, Function, FunctionOptimizeConfig,
    InstructionOrigin, MemoryObservation, MemoryObservationId, MemoryObservationKind, Node,
    ObservationCompleteness, ObservationId, ObservedBitVector, ObservedFetchVisibility,
    OriginNodeKind, OriginOptional, ParentReg, RtlEmitter, Terminator, TransactionRegionId,
    WriteKind,
};
use architectura::reference::{
    ArchitecturallyVisibleState, BitVector, ChoiceEnvironment, ConcreteEnvironment,
    EnvironmentError, ExecutionEvent, FloatingPointEnvironment, FloatingPointRequest,
    MemoryAccessKind, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution, RegisterEnvironment,
};
use architectura::simplify::{SimplifyConfig, SimplifyContext, SimplifyOutcome};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST};
use architectura_core::{
    AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, FlowClass, InsnView, LiftCtx,
    MemoryAccessRequest, NoState, OperandView, RegisterDesc, RegisterWritePolicy, SemEntry,
};
use archsem_conformance::{
    consumer::{
        exact_fidelity, fixtures, opaque_barrier_fidelity, ConsumerFixture, ConsumerShape,
        MemorySeed, OccurrenceFixture, SourceIdentity, CONSUMER_PAGE_FAULT,
        FAULTING_DELAY_SLOT_SEQUENCE, OVERLAPPING_X86_OCCURRENCES, SAME_PC_CODE_EPOCHS,
    },
    CORE_LIMITS,
};

#[derive(Clone, Copy)]
struct CorpusInsn {
    source: SourceIdentity,
}

impl InsnView for CorpusInsn {
    fn operand_count(&self) -> usize {
        0
    }

    fn operand(&self, _index: usize) -> OperandView {
        unreachable!("consumer programs have no decoded operands")
    }

    fn operand_width(&self) -> u16 {
        64
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        self.source.exact_bytes.len()
    }

    fn address(&self) -> u64 {
        self.source.address
    }

    fn next_address(&self) -> u64 {
        self.source
            .address
            .wrapping_add(self.source.exact_bytes.len() as u64)
    }
}

fn external_identity(kind: &str, value: u64) -> ExternalOriginIdentity {
    ExternalOriginIdentity::Typed {
        kind: kind.to_owned(),
        value: value.to_le_bytes().to_vec(),
    }
}

fn fixture_fidelity(fixture: ConsumerFixture) -> architectura_core::SemanticFidelity {
    if fixture.shape == ConsumerShape::OpaqueBarrier {
        opaque_barrier_fidelity()
    } else {
        exact_fidelity()
    }
}

fn lift_fixture(fixture: ConsumerFixture, occurrence: u64) -> Fragment {
    let source = fixture.source;
    let mut emitter = RtlEmitter::new();
    emitter.set_instruction_origin(InstructionOrigin {
        address: OriginOptional::Known(source.address),
        exact_bytes: OriginOptional::Known(source.exact_bytes.to_vec()),
        observed_bytes: OriginOptional::Known(source.exact_bytes.to_vec()),
        mnemonic: OriginOptional::Known(fixture.name.to_owned()),
        occurrence: OriginOptional::Known(external_identity("occurrence", occurrence)),
        code_epoch: OriginOptional::Known(external_identity("code-epoch", source.code_epoch)),
        observation_completeness: ObservationCompleteness::Complete,
        ..InstructionOrigin::default()
    });
    let entry = SemEntry::nop(fixture.name)
        .fidelity(fixture_fidelity(fixture))
        .program(fixture.program);
    let insn = CorpusInsn { source };
    let mut state = NoState;
    let mut context = LiftCtx {
        emitter: &mut emitter,
        arch: &X86_MANIFEST,
        mode: LONG64,
        profile: profile_of(LONG64).expect("x86 long mode profile"),
        insn_va: source.address,
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control = architectura_core::run_program_with_limits(
        fixture.program,
        &mut context,
        &insn,
        &entry,
        &CORE_LIMITS,
    )
    .unwrap_or_else(|error| panic!("{} failed checked lifting: {error}", fixture.name));
    let mut fragment = emitter.finish(control);
    attach_observation(&mut fragment, fixture, occurrence);
    if let Some(root) = fragment
        .nodes
        .iter()
        .rev()
        .find_map(|node| node.outputs().into_iter().next())
    {
        fragment.external_roots.push(root);
    }
    fragment
        .validate()
        .unwrap_or_else(|error| panic!("{} produced invalid RTL: {error}", fixture.name));
    fragment
}

fn attach_observation(fragment: &mut Fragment, fixture: ConsumerFixture, occurrence: u64) {
    let source = fixture.source;
    let observation_id = ObservationId(0);
    let mut observation = ExecutionObservation::default();
    observation.pc = OriginOptional::Known(source.address);
    observation.exact_bytes = OriginOptional::Known(source.exact_bytes.to_vec());
    observation.observed_bytes = OriginOptional::Known(source.exact_bytes.to_vec());
    observation.code_identity =
        OriginOptional::Known(external_identity("code-image", source.code_epoch));
    observation.code_epoch =
        OriginOptional::Known(external_identity("code-epoch", source.code_epoch));
    observation.execution = OriginOptional::Known(external_identity("execution", 1));
    observation.occurrence = OriginOptional::Known(external_identity("occurrence", occurrence));
    observation.capture_completeness = ObservationCompleteness::Complete;

    let executable_store = fixture.executable_write.then(|| {
        fragment
            .nodes_with_ids()
            .find_map(|(event, node)| match node {
                Node::Store { addr, value, .. } => Some((event, *addr, *value)),
                _ => None,
            })
            .expect("executable-write fixture has a store")
    });
    if let Some((_event, _addr, _value)) = executable_store {
        observation
            .insert_memory_access(
                MemoryObservation {
                    id: MemoryObservationId(0),
                    kind: MemoryObservationKind::Write,
                    space: OriginOptional::Known(AddrSpace::Data),
                    address: OriginOptional::Known(
                        ObservedBitVector::fully_known(64, vec![0x8000]).unwrap(),
                    ),
                    size_bytes: OriginOptional::Known(8),
                    value: OriginOptional::Known(
                        ObservedBitVector::fully_known(64, vec![0x9090_9090_9090_90c3]).unwrap(),
                    ),
                    potentially_executable: OriginOptional::Known(true),
                    fetch_visibility: OriginOptional::Known(ObservedFetchVisibility::Visible),
                    code_epoch: OriginOptional::Known(external_identity(
                        "code-epoch",
                        source.code_epoch + 1,
                    )),
                    timestamp: OriginOptional::Unknown,
                },
                architectura::ir::ObservationLimits::STANDARD,
            )
            .unwrap();
    }
    fragment
        .insert_observation(observation_id, observation)
        .unwrap();
}

#[derive(Clone)]
struct CorpusEnvironment {
    inner: ConcreteEnvironment,
    fault_access: Option<usize>,
    accesses: usize,
}

impl CorpusEnvironment {
    fn for_fixture(fixture: ConsumerFixture) -> Self {
        let mut environment = Self {
            inner: ConcreteEnvironment::new(),
            fault_access: fixture.fault_access,
            accesses: 0,
        };
        for seed in fixture.register_seeds {
            environment
                .inner
                .set_register(
                    seed.register,
                    BitVector::from_u64(seed.value, seed.register.bits).unwrap(),
                )
                .unwrap();
        }
        for seed in fixture.memory_seeds {
            initialize_memory(&mut environment.inner, *seed);
        }
        environment
    }

    fn pre_access(&mut self, kind: MemoryAccessKind) -> Result<(), EnvironmentError> {
        self.accesses += 1;
        if self.fault_access == Some(self.accesses) {
            return Err(EnvironmentError::architectural_memory_fault(
                CONSUMER_PAGE_FAULT,
                kind,
                self.accesses,
            ));
        }
        Ok(())
    }
}

fn initialize_memory(environment: &mut ConcreteEnvironment, seed: MemorySeed) {
    let bytes = seed.value.to_le_bytes();
    environment
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(seed.address, 64).unwrap(),
            &bytes[..usize::from(seed.bits / 8)],
        )
        .unwrap();
}

impl RegisterEnvironment for CorpusEnvironment {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.inner.read_register(register)
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.inner.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for CorpusEnvironment {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.pre_access(MemoryAccessKind::Load)?;
        self.inner.load_memory(address, request)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.pre_access(MemoryAccessKind::Store)?;
        self.inner.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for CorpusEnvironment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.choose(spec, context)
    }
}

impl OpaqueEnvironment for CorpusEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        assert!(
            invocation.descriptor.outputs.is_empty(),
            "the consumer corpus only supplies an effect-only opaque hook"
        );
        Ok(Vec::new())
    }
}

impl FloatingPointEnvironment for CorpusEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.evaluate_fp(request)
    }
}

fn reference_config() -> ReferenceEmitterConfig {
    ReferenceEmitterConfig {
        execution: architectura::reference::ExecutionConfig {
            max_steps: 8_192,
            max_events: 1_024,
            max_state_deltas: 1_024,
            max_choice_cache_entries: 64,
            max_opaque_invocations: 64,
            max_opaque_outputs: 64,
        },
        control_limits: CORE_LIMITS,
        choice_context: ChoiceContext {
            instruction_execution: 1,
            session: 1,
            machine_profile: 1,
            observation: 1,
        },
        sequential_atomics: false,
        opaque_expansion: architectura_core::OpaqueExpansion::NONE,
    }
}

fn execute_fragment(fixture: ConsumerFixture, fragment: &Fragment) -> ReferenceExecution {
    let mut environment = CorpusEnvironment::for_fixture(fixture);
    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let replay = fragment
        .replay_with_values(&mut emitter)
        .unwrap_or_else(|error| panic!("{} reference replay failed: {error}", fixture.name));
    emitter.finish_vm(Ok(replay.into_control()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ArchitecturalSnapshot {
    registers: BTreeMap<ParentReg, u64>,
    memory: BTreeMap<u64, u8>,
}

fn architectural_snapshot(
    fixture: ConsumerFixture,
    execution: &ReferenceExecution,
) -> ArchitecturalSnapshot {
    let mut registers = BTreeMap::new();
    for seed in fixture.register_seeds {
        apply_register_value(
            &mut registers,
            seed.register,
            RegisterWritePolicy::Default,
            seed.value,
        );
    }
    for delta in &execution.outcome.state_delta.registers {
        apply_register_value(
            &mut registers,
            delta.register,
            delta.policy,
            delta.value.low_u64(),
        );
    }

    let mut memory = BTreeMap::new();
    for seed in fixture.memory_seeds {
        for (offset, byte) in seed.value.to_le_bytes()[..usize::from(seed.bits / 8)]
            .iter()
            .copied()
            .enumerate()
        {
            memory.insert(seed.address + offset as u64, byte);
        }
    }
    for delta in &execution.outcome.state_delta.memory {
        let bytes = usize::from(delta.request.data_width_bits / 8);
        let value = delta.value.low_u64().to_le_bytes();
        for (offset, byte) in value[..bytes].iter().copied().enumerate() {
            memory.insert(delta.address.low_u64() + offset as u64, byte);
        }
    }
    ArchitecturalSnapshot { registers, memory }
}

fn apply_register_value(
    state: &mut BTreeMap<ParentReg, u64>,
    register: RegisterDesc,
    policy: RegisterWritePolicy,
    value: u64,
) {
    let mut view = register_view(register, &X86_MANIFEST.register_file);
    match policy {
        RegisterWritePolicy::Default => {}
        RegisterWritePolicy::Merge if view.bits < view.parent.bits => view.write = WriteKind::Merge,
        RegisterWritePolicy::ZeroUpper if view.bits < view.parent.bits => {
            view.write = WriteKind::ZeroExtend;
        }
        RegisterWritePolicy::Merge | RegisterWritePolicy::ZeroUpper => {}
    }
    let mask = low_mask(view.bits);
    let result = match view.write {
        WriteKind::Replace | WriteKind::ZeroExtend | WriteKind::Exact => value & mask,
        WriteKind::Merge => {
            let old = state.get(&view.parent).copied().unwrap_or(0);
            let shifted = mask.checked_shl(u32::from(view.offset)).unwrap_or(0);
            (old & !shifted) | ((value & mask) << view.offset)
        }
    };
    state.insert(view.parent, result & low_mask(view.parent.bits));
}

const fn low_mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

fn externally_ordered_trace(execution: &ReferenceExecution) -> Vec<String> {
    execution
        .outcome
        .events
        .iter()
        .filter(|event| {
            matches!(
                event,
                ExecutionEvent::MemoryLoad { .. }
                    | ExecutionEvent::MemoryStore(_)
                    | ExecutionEvent::Opaque { .. }
            )
        })
        .map(|event| format!("{event:?}"))
        .collect()
}

fn protected_events(fragment: &Fragment) -> BTreeSet<EventId> {
    fragment
        .events()
        .filter_map(|event| match event.operation {
            architectura::ir::EventOperation::Terminal(_) => Some(event.identity.id),
            architectura::ir::EventOperation::Node(
                Node::Load { .. }
                | Node::LoadCond { .. }
                | Node::Store { .. }
                | Node::StoreCond { .. }
                | Node::Intrinsic { .. }
                | Node::IntrinsicMulti { .. }
                | Node::AtomicRmw { .. }
                | Node::AtomicCmpxchg { .. }
                | Node::LoadExcl { .. }
                | Node::StoreExcl { .. }
                | Node::Fence { .. }
                | Node::ClearReservation { .. }
                | Node::Commit
                | Node::Fault { .. }
                | Node::TrapIf { .. },
            ) => Some(event.identity.id),
            architectura::ir::EventOperation::Node(_) => None,
        })
        .collect()
}

fn ordered_dependency_identities(fragment: &Fragment) -> HashSet<(DependencySource, EventId, u8)> {
    let protected = protected_events(fragment);
    fragment
        .dependency_edges()
        .unwrap()
        .into_iter()
        .filter_map(|edge| {
            if !protected.contains(&edge.target)
                || matches!(edge.source, DependencySource::Event(source) if !protected.contains(&source))
            {
                return None;
            }
            let tag = match edge.kind {
                DependencyKind::MemoryVersion => 0,
                DependencyKind::EffectOrder => 1,
                DependencyKind::FaultOrder => 2,
                _ => return None,
            };
            Some((edge.source, edge.target, tag))
        })
        .collect()
}

fn assert_origins_exact(fragment: &Fragment, name: &str) {
    fragment
        .origin_graph()
        .validate()
        .unwrap_or_else(|error| panic!("{name}: invalid origin graph: {error}"));
    for event in fragment.events() {
        assert!(
            fragment.origin_graph().node(event.origin).is_some(),
            "{name}: event {:?} lost its origin",
            event.identity.id
        );
    }
}

fn complete_one_block(fragment: Fragment) -> Function {
    let mut block = BasicBlock::new(BlockId(0), fragment.source_address.unwrap_or(0));
    block.fragments.push(fragment);
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    assert!(function.insert_block(block).is_none());
    function.mark_complete().unwrap();
    function
}

#[test]
fn consumer_corpus_preserves_architecture_provenance_fidelity_and_dependencies() {
    let observable_registers = [
        regmap::gpr(regmap::RAX, 64),
        regmap::gpr(regmap::RCX, 64),
        regmap::gpr(regmap::RDX, 64),
        regmap::gpr(regmap::RSI, 64),
        regmap::REG_SP,
        regmap::flag(regmap::ZF),
    ];

    for (index, fixture) in fixtures().into_iter().enumerate() {
        let mut original = lift_fixture(fixture, index as u64 + 1);
        let original_observations = original.observation_set().clone();
        let original_protected = protected_events(&original);
        let original_dependencies = ordered_dependency_identities(&original);
        let original_fidelity = original.analyze_fidelity().unwrap();
        let original_transaction = original.transaction;
        let original_progress = original.progress;
        let root = original.external_roots[0];
        let original_execution = execute_fragment(fixture, &original);
        assert!(
            original_execution.completion.is_ok(),
            "{} crossed an unexpected reference boundary: {:?}",
            fixture.name,
            original_execution.completion
        );

        let mut simplifier = SimplifyContext::new(SimplifyConfig {
            max_iterations: 8,
            max_node_visits: 65_536,
            ..SimplifyConfig::default()
        });
        let report = simplifier
            .simplify_fragment_with_summary(
                &mut original,
                architectura::ir::EffectSummaryConfig::with_manifest(
                    &X86_MANIFEST,
                    &observable_registers,
                ),
            )
            .unwrap_or_else(|error| panic!("{} simplify failed: {error}", fixture.name));
        assert_eq!(
            report.outcome,
            SimplifyOutcome::Complete,
            "{}",
            fixture.name
        );
        assert_eq!(
            report.effects.before.effective_fidelity(),
            report.effects.after.effective_fidelity(),
            "{} changed effective fidelity",
            fixture.name
        );
        assert_eq!(
            report.effects.before.preserved_registers(),
            report.effects.after.preserved_registers(),
            "{} changed caller-visible preserved slices",
            fixture.name
        );
        assert_eq!(
            original.transaction, original_transaction,
            "{} changed transaction model",
            fixture.name
        );
        assert_eq!(
            original.progress, original_progress,
            "{} changed progress model",
            fixture.name
        );
        assert_eq!(
            report.mappings.events.len(),
            report.mappings.origins.len(),
            "{} emitted incomplete event/origin mappings",
            fixture.name
        );
        for event in &original_protected {
            assert!(
                report
                    .mappings
                    .events
                    .iter()
                    .any(|mapping| mapping.old == *event && mapping.new == Some(*event)),
                "{} retired protected event {event:?}",
                fixture.name
            );
            assert!(
                report.mappings.origins.iter().any(|mapping| {
                    mapping.old_event == *event
                        && mapping.new_event == Some(*event)
                        && mapping.new_origin.is_some()
                }),
                "{} lost provenance mapping for {event:?}",
                fixture.name
            );
        }
        let mapped_root = report.aliases.resolve(root);
        assert!(
            original.external_roots.contains(&mapped_root),
            "{} lost external root",
            fixture.name
        );
        assert_eq!(
            original
                .observation_set()
                .observations()
                .collect::<Vec<_>>(),
            original_observations.observations().collect::<Vec<_>>(),
            "{} changed observation facts",
            fixture.name
        );
        assert!(!original.observation_set().has_bindings());
        assert!(
            original_dependencies.is_subset(&ordered_dependency_identities(&original)),
            "{} lost ordered dependency identity",
            fixture.name
        );
        assert_origins_exact(&original, fixture.name);

        let simplified_fidelity = original.analyze_fidelity().unwrap();
        for event in &original_protected {
            assert_eq!(
                original_fidelity.event(*event),
                simplified_fidelity.event(*event),
                "{} changed fidelity taint at {event:?}",
                fixture.name
            );
        }

        let mut function = complete_one_block(original);
        let optimize = function
            .optimize_function(&X86_MANIFEST, &FunctionOptimizeConfig::strict())
            .unwrap_or_else(|error| {
                panic!("{} function optimization failed: {error}", fixture.name)
            });
        assert!(!optimize.mappings.stages.is_empty());
        for stage in &optimize.mappings.stages {
            assert_eq!(stage.events.len(), stage.origins.len());
            assert!(stage
                .origins
                .iter()
                .all(|mapping| { mapping.new_event.is_some() == mapping.new_origin.is_some() }));
            for event in &original_protected {
                let site = architectura::ir::EventSite {
                    block: BlockId(0),
                    fragment: 0,
                    event: *event,
                };
                if let Some(mapping) = stage.events.iter().find(|mapping| mapping.old == site) {
                    assert!(
                        mapping.new.is_some(),
                        "{} retired protected event {event:?} during {:?}",
                        fixture.name,
                        stage.pass
                    );
                }
            }
        }
        let optimized = function.block(BlockId(0)).unwrap().fragments[0].clone();
        optimized.validate().unwrap();
        assert!(
            !optimized.external_roots.is_empty(),
            "{} lost externally visible roots",
            fixture.name
        );
        assert_eq!(
            optimized.transaction, original_transaction,
            "{} changed transaction model in the full pipeline",
            fixture.name
        );
        assert_eq!(
            optimized.progress, original_progress,
            "{} changed progress model in the full pipeline",
            fixture.name
        );
        assert!(
            original_protected.is_subset(&protected_events(&optimized)),
            "{} lost an external/order/fault event identity",
            fixture.name
        );
        assert!(
            original_dependencies.is_subset(&ordered_dependency_identities(&optimized)),
            "{} lost an ordered dependency through the full pipeline",
            fixture.name
        );
        assert_origins_exact(&optimized, fixture.name);
        let optimized_fidelity = optimized.analyze_fidelity().unwrap();
        for event in &original_protected {
            assert_eq!(
                original_fidelity.event(*event),
                optimized_fidelity.event(*event),
                "{} changed full-pipeline fidelity taint at {event:?}",
                fixture.name
            );
        }
        assert_eq!(
            optimized
                .observation_set()
                .observations()
                .collect::<Vec<_>>(),
            original_observations.observations().collect::<Vec<_>>(),
            "{} changed observations in the function pipeline",
            fixture.name
        );

        let optimized_execution = execute_fragment(fixture, &optimized);
        assert_eq!(
            format!("{:?}", original_execution.completion),
            format!("{:?}", optimized_execution.completion),
            "{} changed terminal/fault completion",
            fixture.name
        );
        assert_eq!(
            architectural_snapshot(fixture, &original_execution),
            architectural_snapshot(fixture, &optimized_execution),
            "{} changed final architectural state",
            fixture.name
        );
        assert_eq!(
            externally_ordered_trace(&original_execution),
            externally_ordered_trace(&optimized_execution),
            "{} changed ordered memory/opaque behavior",
            fixture.name
        );
        if fixture.fault_access.is_some() {
            assert_eq!(
                original_execution.visible_state, optimized_execution.visible_state,
                "{} changed exceptional visibility/rollback",
                fixture.name
            );
            assert!(matches!(
                original_execution.completion,
                Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == CONSUMER_PAGE_FAULT
            ));
        }
    }
}

fn lift_occurrence(occurrence: OccurrenceFixture) -> Fragment {
    let mut fixture = fixtures()
        .into_iter()
        .find(|fixture| fixture.shape == ConsumerShape::DirectThreadedDispatch)
        .unwrap();
    fixture.name = occurrence.name;
    fixture.source = SourceIdentity {
        address: occurrence.address,
        exact_bytes: occurrence.exact_bytes,
        code_epoch: occurrence.code_epoch,
    };
    let mut fragment = lift_fixture(fixture, occurrence.occurrence);
    let mut observation = fragment
        .observation_set()
        .observation(ObservationId(0))
        .unwrap()
        .clone();
    observation.observed_bytes = OriginOptional::Known(occurrence.observed_bytes.to_vec());
    let mut set = architectura::ir::ObservationSet::default();
    set.insert_observation(ObservationId(0), observation)
        .unwrap();
    fragment.replace_observation_set(set).unwrap();
    fragment
}

fn instruction_origins(fragment: &Fragment) -> Vec<&InstructionOrigin> {
    fragment
        .origin_graph()
        .nodes()
        .filter_map(|(_, node)| match &node.kind {
            OriginNodeKind::Instruction(origin) => Some(origin.as_ref()),
            _ => None,
        })
        .collect()
}

#[test]
fn overlapping_offsets_and_same_pc_code_epochs_remain_distinct_occurrences() {
    let overlapping = OVERLAPPING_X86_OCCURRENCES.map(lift_occurrence);
    assert_eq!(overlapping[0].source_address, Some(0x5000));
    assert_eq!(overlapping[1].source_address, Some(0x5001));
    assert_ne!(
        instruction_origins(&overlapping[0]),
        instruction_origins(&overlapping[1])
    );
    assert_eq!(
        OVERLAPPING_X86_OCCURRENCES[0].observed_bytes,
        OVERLAPPING_X86_OCCURRENCES[1].observed_bytes
    );

    let epochs = SAME_PC_CODE_EPOCHS.map(lift_occurrence);
    assert_eq!(epochs[0].source_address, epochs[1].source_address);
    let before = instruction_origins(&epochs[0]);
    let after = instruction_origins(&epochs[1]);
    assert_ne!(
        before, after,
        "epoch and byte identity must not collapse at one PC"
    );
    assert!(matches!(before[0].code_epoch, OriginOptional::Known(_)));
    assert!(matches!(after[0].code_epoch, OriginOptional::Known(_)));
    assert_ne!(before[0].code_epoch, after[0].code_epoch);
    assert_ne!(before[0].exact_bytes, after[0].exact_bytes);

    for (index, mut fragment) in overlapping.into_iter().chain(epochs).enumerate() {
        let facts = fragment.observation_set().clone();
        SimplifyContext::default()
            .simplify_fragment(&mut fragment)
            .unwrap();
        assert_eq!(
            fragment
                .observation_set()
                .observations()
                .collect::<Vec<_>>(),
            facts.observations().collect::<Vec<_>>(),
            "occurrence {index} lost source evidence"
        );
        assert_origins_exact(&fragment, "occurrence fixture");
    }
}

#[test]
fn faulting_delay_slot_members_keep_one_restart_region_and_delay_schedule() {
    let corpus = fixtures();
    let branch = corpus
        .iter()
        .copied()
        .find(|fixture| fixture.name == FAULTING_DELAY_SLOT_SEQUENCE.members[0])
        .unwrap();
    let slot = corpus
        .iter()
        .copied()
        .find(|fixture| fixture.name == FAULTING_DELAY_SLOT_SEQUENCE.members[1])
        .unwrap();
    let region = TransactionRegionId(0x44);
    let mut branch_fragment = lift_fixture(branch, 100);
    let mut slot_fragment = lift_fixture(slot, 101);
    branch_fragment.transaction_region = Some(region);
    slot_fragment.transaction_region = Some(region);

    let delay_counts = || {
        branch_fragment
            .control
            .edges()
            .unwrap()
            .successors()
            .iter()
            .map(|successor| successor.schedule().delay_slots())
            .collect::<Vec<_>>()
    };
    assert_eq!(delay_counts(), vec![1, 1]);

    let mut block = BasicBlock::new(BlockId(0), branch.source.address);
    block.fragments = vec![branch_fragment, slot_fragment];
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    function.insert_block(block);
    function.mark_complete().unwrap();
    function
        .optimize_function(&X86_MANIFEST, &FunctionOptimizeConfig::strict())
        .unwrap();
    let fragments = &function.block(BlockId(0)).unwrap().fragments;
    assert_eq!(fragments.len(), 2);
    assert!(fragments
        .iter()
        .all(|fragment| fragment.transaction_region == Some(region)));
    assert_eq!(
        fragments[0]
            .control
            .edges()
            .unwrap()
            .successors()
            .iter()
            .map(|successor| successor.schedule().delay_slots())
            .collect::<Vec<_>>(),
        vec![1, 1]
    );
    let faulted = execute_fragment(slot, &fragments[1]);
    assert!(matches!(
        faulted.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == CONSUMER_PAGE_FAULT
    ));
    assert!(matches!(
        faulted.visible_state,
        ArchitecturallyVisibleState::Exact(_) | ArchitecturallyVisibleState::CanonicalPrefix(_)
    ));
}
