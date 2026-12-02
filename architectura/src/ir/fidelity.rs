//! Conservative semantic-fidelity propagation over typed RTL dependencies.
//!
//! The source declaration attached to a [`Fragment`](crate::ir::Fragment) describes
//! the admitted instruction semantics.  This module combines that declaration
//! with the fragment's actual value graph.  Architectural choices and opaque
//! values therefore taint only their dependants, while a facet-qualified source
//! declaration is applied at the observable event that affects that facet.

use std::collections::BTreeMap;
use std::fmt;

use architectura_core::{
    ChoiceKind, ChoiceKinds, ControlDestination, ControlGuard, ControlLinkValue, ControlTarget,
    ControlTransferInner, ControlTransferKind, DeterminismClass, FidelityReasons, MayFaultPolicy,
    MemoryAccessClass, MemoryAccessRequest, MemoryVolatility, ObservableFacets, RegisterRole,
    SemanticControl, SemanticCoverage, SemanticFidelity, ValidationEvidence,
};

use crate::ir::{EventId, Fragment, Node, ValueId};

/// A freshly derived fidelity view of one fragment.
///
/// This is deliberately a derived snapshot rather than mutable metadata stored
/// beside nodes.  Re-deriving after a rewrite makes stale fidelity impossible;
/// consumers that perform several queries can retain this value.
#[derive(Clone, Debug)]
pub struct FidelityAnalysis {
    declaration: SemanticFidelity,
    values: Vec<Option<SemanticFidelity>>,
    events: BTreeMap<EventId, SemanticFidelity>,
}

impl Fragment {
    /// Derive a conservative fidelity snapshot for all current values and
    /// events. Call this again after a rewrite; no stale side table is retained.
    pub fn analyze_fidelity(&self) -> Result<FidelityAnalysis, FidelityAnalysisError> {
        FidelityAnalysis::derive(self)
    }
}

impl FidelityAnalysis {
    /// Derive value and event fidelity in instruction order.
    pub fn derive(fragment: &Fragment) -> Result<Self, FidelityAnalysisError> {
        fragment
            .semantic_fidelity
            .validate()
            .map_err(FidelityAnalysisError::InvalidDeclaration)?;

        let mut values = vec![None; fragment.value_bits.len()];
        let mut events = BTreeMap::new();

        for (index, node) in fragment.nodes.iter().enumerate() {
            let event = fragment
                .node_id(index)
                .ok_or(FidelityAnalysisError::MissingEventIdentity { index })?;
            let dependency = join_inputs(node.inputs(), &values, event)?;
            let local = local_node_fidelity(node);
            let value_fidelity =
                dependency.map_or(local, |dependency| local.dependency_join(dependency));
            let facets = node_facets(node);
            let event_fidelity = apply_declaration(
                with_facets(value_fidelity, facets),
                fragment.semantic_fidelity,
                facets,
            );

            for output in node.outputs() {
                let slot = values
                    .get_mut(output.0 as usize)
                    .ok_or(FidelityAnalysisError::InvalidValue(output))?;
                if slot.is_some() {
                    return Err(FidelityAnalysisError::DuplicateDefinition(output));
                }
                *slot = Some(value_fidelity);
            }
            events.insert(event, event_fidelity);
        }

        let terminal_inputs = control_inputs(&fragment.control)?;
        let dependency = join_inputs(terminal_inputs, &values, EventId::TERMINAL)?;
        let terminal_facets = control_facets(&fragment.control);
        let local = control_fidelity(&fragment.control, terminal_facets);
        let terminal = dependency.map_or(local, |value| local.dependency_join(value));
        events.insert(
            EventId::TERMINAL,
            apply_declaration(terminal, fragment.semantic_fidelity, terminal_facets),
        );

        Ok(Self {
            declaration: fragment.semantic_fidelity,
            values,
            events,
        })
    }

    pub const fn declaration(&self) -> SemanticFidelity {
        self.declaration
    }

    /// Fidelity carried by one typed SSA value before it reaches an observable
    /// sink.  In particular, this preserves choice and opaque dependencies.
    pub fn value(&self, value: ValueId) -> Option<SemanticFidelity> {
        self.values.get(value.0 as usize).copied().flatten()
    }

    /// Effective fidelity of an ordered node or the terminal-control event.
    pub fn event(&self, event: EventId) -> Option<SemanticFidelity> {
        self.events.get(&event).copied()
    }

    pub fn terminal(&self) -> SemanticFidelity {
        self.events[&EventId::TERMINAL]
    }

    pub fn values(&self) -> &[Option<SemanticFidelity>] {
        &self.values
    }

    pub fn events(&self) -> &BTreeMap<EventId, SemanticFidelity> {
        &self.events
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FidelityAnalysisError {
    InvalidDeclaration(architectura_core::FidelityValidationError),
    MissingEventIdentity { index: usize },
    InvalidValue(ValueId),
    UseBeforeDefinition { event: EventId, value: ValueId },
    DuplicateDefinition(ValueId),
    UnsupportedControlEffect,
    UnsupportedTarget,
}

impl fmt::Display for FidelityAnalysisError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDeclaration(error) => {
                write!(formatter, "invalid semantic-fidelity declaration: {error}")
            }
            Self::MissingEventIdentity { index } => {
                write!(formatter, "RTL node {index} has no stable event identity")
            }
            Self::InvalidValue(value) => write!(formatter, "invalid RTL value {value:?}"),
            Self::UseBeforeDefinition { event, value } => {
                write!(
                    formatter,
                    "event {event:?} uses undefined RTL value {value:?}"
                )
            }
            Self::DuplicateDefinition(value) => {
                write!(formatter, "RTL value {value:?} is defined more than once")
            }
            Self::UnsupportedControlEffect => {
                formatter.write_str("unsupported future terminal-control variant")
            }
            Self::UnsupportedTarget => {
                formatter.write_str("unsupported future control-target variant")
            }
        }
    }
}

impl std::error::Error for FidelityAnalysisError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidDeclaration(error) => Some(error),
            _ => None,
        }
    }
}

fn join_inputs(
    inputs: impl IntoIterator<Item = ValueId>,
    values: &[Option<SemanticFidelity>],
    event: EventId,
) -> Result<Option<SemanticFidelity>, FidelityAnalysisError> {
    let mut result = None;
    for value in inputs {
        let fidelity = values
            .get(value.0 as usize)
            .copied()
            .flatten()
            .ok_or(FidelityAnalysisError::UseBeforeDefinition { event, value })?;
        result = Some(result.map_or(fidelity, |current: SemanticFidelity| {
            current.dependency_join(fidelity)
        }));
    }
    Ok(result)
}

fn neutral_exact(facets: ObservableFacets) -> SemanticFidelity {
    SemanticFidelity::exact(facets, DeterminismClass::Deterministic)
        // Internal exact operations are neutral with respect to evidence.  The
        // externally claimed evidence comes from the source declaration.
        .with_evidence(ValidationEvidence::ALL)
}

fn opaque(facets: ObservableFacets) -> SemanticFidelity {
    SemanticFidelity {
        coverage: SemanticCoverage::OpaqueDataflow,
        determinism: DeterminismClass::Unknown,
        choice_kinds: ChoiceKinds::NONE,
        facets,
        approximation: architectura_core::ApproximationDirection::Unknown,
        evidence: ValidationEvidence::ALL,
        reasons: FidelityReasons::OPAQUE_PRIMITIVE,
    }
}

fn local_node_fidelity(node: &Node) -> SemanticFidelity {
    match node {
        Node::OpaqueValue { .. } => opaque(node_facets(node)),
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            descriptor.fidelity
        }
        Node::Choice { spec, .. } => {
            let determinism = match spec.request.kind {
                ChoiceKind::ImplementationDefined => DeterminismClass::ImplementationDefined,
                ChoiceKind::Environment | ChoiceKind::Entropy => DeterminismClass::EnvironmentInput,
                ChoiceKind::Unspecified
                | ChoiceKind::ConstrainedUnpredictable
                | ChoiceKind::Uninitialized => DeterminismClass::ArchitecturalChoice,
                _ => DeterminismClass::Unknown,
            };
            SemanticFidelity::exact(ObservableFacets::NONE, determinism)
                .with_choice_kinds(ChoiceKinds::from_kind(spec.request.kind))
                .with_evidence(ValidationEvidence::ALL)
        }
        _ => neutral_exact(node_facets(node)),
    }
}

fn node_facets(node: &Node) -> ObservableFacets {
    match node {
        Node::ReadReg { reg, .. } | Node::WriteReg { reg, .. } | Node::WriteRegCond { reg, .. } => {
            register_facets(reg.id.role)
        }
        Node::Load { request, .. }
        | Node::LoadTry { request, .. }
        | Node::LoadCond { request, .. }
        | Node::Store { request, .. }
        | Node::StoreCond { request, .. }
        | Node::ProbeWrite { request, .. } => memory_facets(request),
        Node::AtomicRmw { event, .. }
        | Node::AtomicCmpxchg { event, .. }
        | Node::LoadExcl { event, .. }
        | Node::StoreExcl { event, .. } => {
            memory_facets(event.request()).union(ObservableFacets::ORDERING)
        }
        Node::Fence { .. } => ObservableFacets::ORDERING,
        Node::ClearReservation { .. } => ObservableFacets::MEMORY.union(ObservableFacets::ORDERING),
        Node::Commit => ObservableFacets::PROGRESS.union(ObservableFacets::FAULTS),
        Node::Fault { .. } => ObservableFacets::FAULTS.union(ObservableFacets::CONTROL),
        Node::TrapIf { .. } | Node::Require { .. } => {
            ObservableFacets::FAULTS.union(ObservableFacets::CONTROL)
        }
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            descriptor.fidelity.facets
        }
        Node::Const { .. }
        | Node::WideConst { .. }
        | Node::OpaqueValue { .. }
        | Node::Choice { .. }
        | Node::IndexedRegisterRead { .. }
        | Node::IndexedRegisterWrite { .. }
        | Node::BinOp { .. }
        | Node::UnOp { .. }
        | Node::Compare { .. }
        | Node::Convert { .. }
        | Node::Select { .. }
        | Node::ExtractElement { .. }
        | Node::InsertElement { .. }
        | Node::FpUnary { .. }
        | Node::FpCompare { .. }
        | Node::FpBinOpStatus { .. }
        | Node::FpBinOp { .. }
        | Node::FpFma { .. }
        | Node::FpFmaStatus { .. } => ObservableFacets::NONE,
    }
}

fn register_facets(role: RegisterRole) -> ObservableFacets {
    match role {
        RegisterRole::Flag => ObservableFacets::FLAGS,
        _ => ObservableFacets::REGISTERS,
    }
}

fn memory_facets(request: &MemoryAccessRequest) -> ObservableFacets {
    let mut facets = ObservableFacets::MEMORY;
    if !matches!(request.may_fault, MayFaultPolicy::Never) {
        facets = facets.union(ObservableFacets::FAULTS);
    }
    if !matches!(request.volatility, MemoryVolatility::NonVolatile)
        || matches!(
            request.class,
            MemoryAccessClass::Device | MemoryAccessClass::PortIo | MemoryAccessClass::Opaque
        )
    {
        facets = facets.union(ObservableFacets::EXTERNAL);
    }
    facets
}

fn control_facets(control: &SemanticControl<ValueId>) -> ObservableFacets {
    let mut facets = ObservableFacets::CONTROL;
    if matches!(
        control.kind(),
        ControlTransferKind::Repeat | ControlTransferKind::LoopLatch
    ) {
        facets = facets.union(ObservableFacets::PROGRESS);
    }
    let has_trap = control.edges().is_some_and(|edges| {
        edges
            .successors()
            .iter()
            .any(|successor| matches!(successor.destination(), ControlDestination::Trap(_)))
    });
    if has_trap {
        facets = facets.union(ObservableFacets::FAULTS);
    }
    facets
}

fn control_fidelity(
    control: &SemanticControl<ValueId>,
    facets: ObservableFacets,
) -> SemanticFidelity {
    let mut result = neutral_exact(facets);
    let mut include = |fidelity| {
        result = apply_declaration(result, fidelity, facets);
    };
    match control.inner() {
        ControlTransferInner::Edges(edges) => {
            for successor in edges.successors() {
                include(successor.fidelity());
            }
        }
        ControlTransferInner::Call(call) => {
            include(call.target().fidelity());
            if let Some(continuation) = call.continuation() {
                include(continuation.fidelity());
            }
        }
        ControlTransferInner::Repeat(repeat) => {
            include(repeat.fidelity());
            include(repeat.exit().fidelity());
        }
        ControlTransferInner::LoopLatch(_) => {}
    }
    result
}

fn control_inputs(
    control: &SemanticControl<ValueId>,
) -> Result<Vec<ValueId>, FidelityAnalysisError> {
    fn push_target(
        inputs: &mut Vec<ValueId>,
        target: &ControlTarget<ValueId>,
    ) -> Result<(), FidelityAnalysisError> {
        match target {
            ControlTarget::NextInstruction | ControlTarget::Direct(_) => {}
            ControlTarget::Indirect(value) => inputs.push(*value),
            _ => return Err(FidelityAnalysisError::UnsupportedTarget),
        }
        Ok(())
    }

    fn push_successor(
        inputs: &mut Vec<ValueId>,
        successor: &architectura_core::ControlSuccessor<
            ValueId,
            ControlTarget<ValueId>,
            architectura_core::DecodeTransitionIntent,
        >,
    ) -> Result<(), FidelityAnalysisError> {
        match successor.guard() {
            ControlGuard::Always => {}
            ControlGuard::When(value)
            | ControlGuard::Unless(value)
            | ControlGuard::SelectorEquals {
                selector: value, ..
            }
            | ControlGuard::SelectorDefault { selector: value } => inputs.push(*value),
            _ => return Err(FidelityAnalysisError::UnsupportedControlEffect),
        }
        #[allow(unreachable_patterns)]
        match successor.destination() {
            ControlDestination::Target(target) => push_target(inputs, target)?,
            ControlDestination::Trap(_)
            | ControlDestination::Stop(_)
            | ControlDestination::Incomplete(_) => {}
            _ => return Err(FidelityAnalysisError::UnsupportedControlEffect),
        }
        Ok(())
    }

    let mut inputs = Vec::new();
    match control.inner() {
        ControlTransferInner::Edges(edges) => {
            for successor in edges.successors() {
                push_successor(&mut inputs, successor)?;
            }
        }
        ControlTransferInner::Call(call) => {
            push_successor(&mut inputs, call.target())?;
            if let Some(continuation) = call.continuation() {
                push_target(&mut inputs, continuation.target())?;
            }
            if let ControlLinkValue::Computed(value) = call.link().return_address() {
                inputs.push(*value);
            }
        }
        ControlTransferInner::Repeat(repeat) => {
            inputs.push(*repeat.condition());
            push_successor(&mut inputs, repeat.exit())?;
        }
        ControlTransferInner::LoopLatch(latch) => inputs.push(*latch.condition()),
    }
    Ok(inputs)
}

fn apply_declaration(
    computed: SemanticFidelity,
    declaration: SemanticFidelity,
    facets: ObservableFacets,
) -> SemanticFidelity {
    if facets.is_empty() {
        return computed;
    }

    let affected = if declaration.facets.is_empty() {
        // An empty facet set means the declaration did not establish where its
        // uncertainty stops, so conservatively apply it to every observable sink.
        facets
    } else {
        declaration.facets.intersection(facets)
    };
    if affected.is_empty() {
        computed
    } else {
        computed.dependency_join(with_facets(declaration, affected))
    }
}

fn with_facets(mut fidelity: SemanticFidelity, facets: ObservableFacets) -> SemanticFidelity {
    fidelity.facets = fidelity.facets.union(facets);
    fidelity
}

#[cfg(all(test, feature = "record"))]
mod tests {
    use architectura_core::{
        BinOp, ChoiceDomain, ChoiceRequest, ChoiceScope, ChoiceTemplate, ControlEffect,
        ControlLink, ControlLinkValue, ControlTarget, ControlTransfer, DecodeTransitionIntent,
        FaultKind, FlagBehavior, IrEmitter, LinkTiming, OpKind, Pattern, RegisterDesc, RegisterId,
        SemEntry, SemProgram, StaticRepeat, Target, TrapPayload,
    };

    use crate::ir::RtlEmitter;

    use super::*;

    #[test]
    fn choice_taints_only_its_typed_dependants() {
        let mut emitter = RtlEmitter::new();
        let ordinary = emitter.imm(7, 64);
        let choice = emitter.choice(ChoiceRequest {
            bits: 64,
            kind: ChoiceKind::Environment,
            scope: ChoiceScope::ExternallySupplied,
            correlation: Some(architectura_core::ChoiceKey::new(1)),
            domain: ChoiceDomain::Any,
        });
        let sum = emitter.binop(BinOp::Add, ordinary, choice, 64);
        let fragment = emitter.finish_legacy(ControlEffect::Jump {
            target: Target::indirect(sum),
        });

        let analysis = FidelityAnalysis::derive(&fragment).unwrap();
        assert_eq!(
            analysis.value(ordinary).unwrap().determinism,
            DeterminismClass::Deterministic
        );
        assert_eq!(
            analysis.value(sum).unwrap().determinism,
            DeterminismClass::EnvironmentInput
        );
        assert!(analysis
            .terminal()
            .choice_kinds
            .contains_kind(ChoiceKind::Environment));
    }

    #[test]
    fn opaque_value_reaches_indirect_target_with_a_reason_code() {
        let mut emitter = RtlEmitter::new();
        let target = emitter.temp(64);
        let fragment = emitter.finish_legacy(ControlEffect::Jump {
            target: Target::indirect(target),
        });
        let analysis = FidelityAnalysis::derive(&fragment).unwrap();
        assert!(analysis
            .terminal()
            .reasons
            .contains(FidelityReasons::OPAQUE_PRIMITIVE));
    }

    #[test]
    fn call_continuation_and_computed_link_both_reach_terminal_fidelity() {
        let mut emitter = RtlEmitter::new();
        let continuation = emitter.choice(ChoiceRequest {
            bits: 64,
            kind: ChoiceKind::Environment,
            scope: ChoiceScope::ExternallySupplied,
            correlation: Some(architectura_core::ChoiceKey::new(9)),
            domain: ChoiceDomain::Any,
        });
        let link = emitter.choice(ChoiceTemplate::unspecified().resolve(64));
        let control = ControlTransfer::call_target(
            ControlTarget::Direct(0x2000),
            DecodeTransitionIntent::Preserve,
            Some((
                ControlTarget::Indirect(continuation),
                DecodeTransitionIntent::Preserve,
                SemanticFidelity::UNKNOWN,
            )),
            ControlLink::new(ControlLinkValue::Computed(link), LinkTiming::BeforeTransfer),
            architectura_core::ControlSchedule::InstructionBoundary,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let fragment = emitter.finish(control);

        let terminal = FidelityAnalysis::derive(&fragment).unwrap().terminal();
        assert!(terminal.choice_kinds.contains_kind(ChoiceKind::Environment));
        assert!(terminal.choice_kinds.contains_kind(ChoiceKind::Unspecified));
    }

    #[test]
    fn conditional_trap_and_repeat_expose_fault_and_progress_facets() {
        let mut trap_emitter = RtlEmitter::new();
        let condition = trap_emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        let control = ControlTransfer::conditional_trap(
            condition,
            architectura_core::ControlTrap::new(
                FaultKind::software("conditional"),
                TrapPayload::None,
            ),
            ControlTarget::NextInstruction,
            DecodeTransitionIntent::Preserve,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let trap_fragment = trap_emitter.finish(control);
        let trap = FidelityAnalysis::derive(&trap_fragment).unwrap().terminal();
        assert!(trap.facets.contains(ObservableFacets::CONTROL));
        assert!(trap.facets.contains(ObservableFacets::FAULTS));
        assert!(trap.choice_kinds.contains_kind(ChoiceKind::Unspecified));

        static EMPTY_OPS: [architectura_core::MicroOp; 0] = [];
        static EMPTY_PROGRAM: SemProgram = SemProgram::new(0, &EMPTY_OPS);
        static REPEAT_ENTRY: SemEntry = SemEntry::sem(
            "FIDELITY_REPEAT",
            Pattern::Nop,
            OpKind::None,
            FlagBehavior::None,
        );
        let mut repeat_emitter = RtlEmitter::new();
        let condition = repeat_emitter.imm(1, 1);
        let control = ControlTransfer::repeat_loop(
            condition,
            StaticRepeat {
                body: &EMPTY_PROGRAM,
                latch: &EMPTY_PROGRAM,
                entry: REPEAT_ENTRY,
                parent_site: None,
            },
            ControlTarget::NextInstruction,
            DecodeTransitionIntent::Preserve,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let repeat_fragment = repeat_emitter.finish(control);
        let repeat = FidelityAnalysis::derive(&repeat_fragment)
            .unwrap()
            .terminal();
        assert!(repeat.facets.contains(ObservableFacets::CONTROL));
        assert!(repeat.facets.contains(ObservableFacets::PROGRESS));
    }

    #[test]
    fn facet_qualified_partial_declaration_does_not_taint_control() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(1, 64);
        emitter.write_reg(RegisterDesc::new(RegisterId::physical(0, 1), 64), value);
        let control = ControlTransfer::fallthrough(
            DecodeTransitionIntent::Preserve,
            SemanticFidelity::exact(ObservableFacets::CONTROL, DeterminismClass::Deterministic),
        )
        .unwrap();
        let mut fragment = emitter.finish(control);
        fragment.semantic_fidelity = SemanticFidelity {
            coverage: SemanticCoverage::ConservativeOverapproximation,
            determinism: DeterminismClass::Deterministic,
            choice_kinds: ChoiceKinds::NONE,
            facets: ObservableFacets::REGISTERS,
            approximation: architectura_core::ApproximationDirection::Overapproximation,
            evidence: ValidationEvidence::SPECIFICATION_REVIEW,
            reasons: FidelityReasons::MISSING_ARCHITECTURAL_STATE,
        };

        let analysis = FidelityAnalysis::derive(&fragment).unwrap();
        assert_eq!(
            analysis.terminal().coverage,
            SemanticCoverage::Exact,
            "register-only uncertainty must not contaminate a direct fallthrough"
        );
        assert_eq!(
            analysis
                .event(fragment.node_id(1).unwrap())
                .unwrap()
                .coverage,
            SemanticCoverage::ConservativeOverapproximation
        );
    }

    #[test]
    fn invalid_declaration_rejects_replay_before_backend_mutation() {
        let mut fragment = RtlEmitter::new().finish_legacy(ControlEffect::FallThrough);
        fragment.semantic_fidelity =
            SemanticFidelity::exact(ObservableFacets::CONTROL, DeterminismClass::Deterministic)
                .with_choice_kinds(ChoiceKinds::UNSPECIFIED);

        let mut recorder = crate::record::ActionRecorder::new();
        assert!(matches!(
            fragment.replay(&mut recorder),
            Err(crate::ir::ReplayError::InvalidFragment(error))
                if matches!(*error, crate::ir::ValidationError::InvalidFidelity(_))
        ));
        let recorded = recorder.finish(ControlEffect::FallThrough).unwrap();
        assert!(recorded.semantic_actions().next().is_none());
        assert_eq!(
            recorded.semantic_fidelity(),
            SemanticFidelity::UNKNOWN,
            "even metadata must not be partially emitted"
        );
    }
}
