//! Bounded comparison of finite instruction behavior sets.
//!
//! One concrete reference execution is only one member of a behavior set when
//! architectural choices or an external environment vary. This module keeps
//! that distinction explicit: callers supply a stable identity for the common
//! input domain and declare whether enumeration is complete. Partial evidence
//! can still prove refinement in one direction, but never equivalence.

use std::fmt;

use architectura_core::{
    BehaviorRelation, ChoiceContext, ChoiceSpec, ControlCall, ControlEdgeKind, ControlSuccessor,
    ControlTarget, ControlTransferInner, ControlTransferKind, DecodeTransitionIntent,
};

use crate::reference::{
    ArchitecturallyVisibleState, BitVector, ExecutionEvent, ReferenceArchitecturalExit,
    ReferenceCompletion, ReferenceExecution, ReferenceTraceEvent, StateDelta,
};

/// Caller-computed identity of the complete comparison domain.
///
/// The identity must bind the instruction, initial-state domain, observation
/// profile, preconditions, choice and environment domains, exploration bounds,
/// and assumptions. Different identities are intentionally incomparable. This
/// type is only the fixed-size identity; callers that persist a result must keep
/// the domain artifact from which it was computed alongside that result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BehaviorCaseIdentity([u8; 32]);

impl BehaviorCaseIdentity {
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Finite admission policy for one comparison set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BehaviorSetLimits {
    pub max_behaviors: usize,
    pub max_register_deltas_per_behavior: usize,
    pub max_memory_deltas_per_behavior: usize,
    pub max_events_per_behavior: usize,
    pub max_event_values_per_behavior: usize,
    pub max_trace_events_per_behavior: usize,
    pub max_choices_per_behavior: usize,
    pub max_control_successors_per_behavior: usize,
    pub max_boundaries: usize,
}

impl BehaviorSetLimits {
    pub const STANDARD: Self = Self {
        max_behaviors: 4_096,
        max_register_deltas_per_behavior: 4_096,
        max_memory_deltas_per_behavior: 4_096,
        max_events_per_behavior: 16_384,
        max_event_values_per_behavior: 65_536,
        max_trace_events_per_behavior: 16_384,
        max_choices_per_behavior: 4_096,
        max_control_successors_per_behavior: 4_096,
        max_boundaries: 256,
    };
}

impl Default for BehaviorSetLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BehaviorSetResource {
    Behaviors,
    RegisterDeltas,
    MemoryDeltas,
    Events,
    EventValues,
    TraceEvents,
    Choices,
    ControlSuccessors,
    Boundaries,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BehaviorSetError {
    LimitExceeded {
        resource: BehaviorSetResource,
        attempted: usize,
        limit: usize,
    },
    EmptyCompleteSet,
}

impl fmt::Display for BehaviorSetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "behavior-set {resource:?} usage {attempted} exceeds limit {limit}"
            ),
            Self::EmptyCompleteSet => {
                formatter.write_str("a complete instruction behavior set must not be empty")
            }
        }
    }
}

impl std::error::Error for BehaviorSetError {}

/// Why one reference execution could not be admitted as one exact behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BehaviorExtractionBoundary {
    CompletionError,
    CanonicalPrefixVisibility,
    PermittedMemorySubsetVisibility,
    UnsupportedVisibility,
    UnsupportedControl(ControlTransferKind),
    /// Execution stopped at a false modeled-domain requirement.
    RequirementViolated {
        reason: &'static str,
    },
}

/// Why one concrete execution could not be projected into the comparison
/// domain. Architectural/model boundaries make the resulting set incomplete;
/// resource exhaustion aborts construction instead of being mistaken for an
/// architectural behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BehaviorExtractionError {
    Boundary(BehaviorExtractionBoundary),
    LimitExceeded {
        resource: BehaviorSetResource,
        attempted: usize,
        limit: usize,
    },
}

impl From<BehaviorExtractionBoundary> for BehaviorExtractionError {
    fn from(boundary: BehaviorExtractionBoundary) -> Self {
        Self::Boundary(boundary)
    }
}

impl fmt::Display for BehaviorExtractionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Boundary(boundary) => {
                write!(formatter, "behavior extraction reached {boundary:?}")
            }
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "behavior extraction {resource:?} usage {attempted} exceeds limit {limit}"
            ),
        }
    }
}

impl std::error::Error for BehaviorExtractionError {}

/// Whether the caller has enumerated the complete behavior domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BehaviorSetCoverage {
    Complete,
    Partial,
}

/// A typed reason why a set remains incomplete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BehaviorSetBoundary {
    CallerDeclaredIncomplete,
    Extraction(BehaviorExtractionBoundary),
}

/// One concrete scoped choice retained independently from the event projection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopedChoiceBehavior {
    pub spec: ChoiceSpec,
    pub context: ChoiceContext,
    pub value: BitVector,
    pub cached: bool,
}

pub type BehaviorControlSuccessor =
    ControlSuccessor<BitVector, ControlTarget<BitVector>, DecodeTransitionIntent>;
pub type BehaviorControlCall =
    ControlCall<BitVector, ControlTarget<BitVector>, DecodeTransitionIntent>;

/// Exact terminal outcome supported by the finite comparator.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BehaviorCompletion {
    Edges {
        kind: ControlEdgeKind,
        successors: Vec<BehaviorControlSuccessor>,
    },
    Call(Box<BehaviorControlCall>),
    Fault(ReferenceArchitecturalExit),
}

/// One exact observable instruction behavior.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstructionBehavior {
    pub visible_state: StateDelta,
    pub choices: Vec<ScopedChoiceBehavior>,
    pub events: Vec<ExecutionEvent>,
    pub trace: Vec<ReferenceTraceEvent>,
    pub completion: BehaviorCompletion,
}

impl InstructionBehavior {
    /// Project one concrete execution without inventing rollback or progressive
    /// visibility. Unsupported set-valued outcomes return a typed boundary.
    pub fn from_execution(
        execution: &ReferenceExecution,
        limits: &BehaviorSetLimits,
    ) -> Result<Self, BehaviorExtractionError> {
        if let Ok(ReferenceCompletion::RequirementViolated { reason }) = &execution.completion {
            return Err(BehaviorExtractionBoundary::RequirementViolated { reason }.into());
        }
        if execution.outcome.unreported_memory_effects {
            return Err(BehaviorExtractionBoundary::UnsupportedVisibility.into());
        }
        let visible_state = match &execution.visible_state {
            ArchitecturallyVisibleState::Exact(state) => state.clone(),
            ArchitecturallyVisibleState::CanonicalPrefix(_) => {
                return Err(BehaviorExtractionBoundary::CanonicalPrefixVisibility.into())
            }
            ArchitecturallyVisibleState::PermittedMemorySubset { .. } => {
                return Err(BehaviorExtractionBoundary::PermittedMemorySubsetVisibility.into())
            }
            ArchitecturallyVisibleState::Aarch64StructuredStoreFault { .. }
            | ArchitecturallyVisibleState::Aarch64StructuredLoadFault { .. }
            | ArchitecturallyVisibleState::Unsupported { .. } => {
                return Err(BehaviorExtractionBoundary::UnsupportedVisibility.into())
            }
        };

        check_extraction_limit(
            BehaviorSetResource::RegisterDeltas,
            visible_state.registers.len(),
            limits.max_register_deltas_per_behavior,
        )?;
        check_extraction_limit(
            BehaviorSetResource::MemoryDeltas,
            visible_state.memory.len(),
            limits.max_memory_deltas_per_behavior,
        )?;
        check_extraction_limit(
            BehaviorSetResource::Events,
            event_count(&execution.outcome.events),
            limits.max_events_per_behavior,
        )?;
        check_extraction_limit(
            BehaviorSetResource::EventValues,
            event_value_count(&execution.outcome.events),
            limits.max_event_values_per_behavior,
        )?;
        check_extraction_limit(
            BehaviorSetResource::TraceEvents,
            execution.trace.len(),
            limits.max_trace_events_per_behavior,
        )?;

        let completion = match &execution.completion {
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) => BehaviorCompletion::Fault(*exit),
            Ok(ReferenceCompletion::RequirementViolated { reason }) => {
                return Err(BehaviorExtractionBoundary::RequirementViolated { reason }.into())
            }
            Ok(ReferenceCompletion::Control(control)) => match control.inner() {
                ControlTransferInner::Edges(edges) => BehaviorCompletion::Edges {
                    kind: edges.kind(),
                    successors: edges.successors().to_vec(),
                },
                ControlTransferInner::Call(call) => {
                    BehaviorCompletion::Call(Box::new(call.clone()))
                }
                ControlTransferInner::Repeat(_) | ControlTransferInner::LoopLatch(_) => {
                    return Err(
                        BehaviorExtractionBoundary::UnsupportedControl(control.kind()).into(),
                    )
                }
            },
            Err(_) => return Err(BehaviorExtractionBoundary::CompletionError.into()),
        };
        check_extraction_limit(
            BehaviorSetResource::ControlSuccessors,
            completion_successor_count(&completion),
            limits.max_control_successors_per_behavior,
        )?;

        let choices: Vec<_> = execution
            .outcome
            .events
            .iter()
            .filter_map(|event| match event {
                ExecutionEvent::Choice {
                    spec,
                    context,
                    value,
                    cached,
                } => Some(ScopedChoiceBehavior {
                    spec: *spec,
                    context: *context,
                    value: value.clone(),
                    cached: *cached,
                }),
                _ => None,
            })
            .collect();
        check_extraction_limit(
            BehaviorSetResource::Choices,
            choices.len(),
            limits.max_choices_per_behavior,
        )?;

        Ok(Self {
            visible_state,
            choices,
            events: execution.outcome.events.clone(),
            trace: execution.trace.clone(),
            completion,
        })
    }
}

/// Deduplicated finite behaviors plus explicit enumeration boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstructionBehaviorSet {
    case: BehaviorCaseIdentity,
    behaviors: Vec<InstructionBehavior>,
    boundaries: Vec<BehaviorSetBoundary>,
}

impl InstructionBehaviorSet {
    pub fn from_executions(
        case: BehaviorCaseIdentity,
        coverage: BehaviorSetCoverage,
        executions: &[ReferenceExecution],
        limits: &BehaviorSetLimits,
    ) -> Result<Self, BehaviorSetError> {
        check_limit(
            BehaviorSetResource::Behaviors,
            executions.len(),
            limits.max_behaviors,
        )?;

        let mut behaviors = Vec::new();
        let mut boundaries = Vec::new();
        if coverage == BehaviorSetCoverage::Partial {
            boundaries.push(BehaviorSetBoundary::CallerDeclaredIncomplete);
        }
        for execution in executions {
            match InstructionBehavior::from_execution(execution, limits) {
                Ok(behavior) => {
                    if !behaviors.contains(&behavior) {
                        behaviors.push(behavior);
                    }
                }
                Err(BehaviorExtractionError::Boundary(boundary)) => {
                    let boundary = BehaviorSetBoundary::Extraction(boundary);
                    if !boundaries.contains(&boundary) {
                        boundaries.push(boundary);
                    }
                }
                Err(BehaviorExtractionError::LimitExceeded {
                    resource,
                    attempted,
                    limit,
                }) => {
                    return Err(BehaviorSetError::LimitExceeded {
                        resource,
                        attempted,
                        limit,
                    })
                }
            }
        }
        check_limit(
            BehaviorSetResource::Behaviors,
            behaviors.len(),
            limits.max_behaviors,
        )?;
        check_limit(
            BehaviorSetResource::Boundaries,
            boundaries.len(),
            limits.max_boundaries,
        )?;
        if behaviors.is_empty() && boundaries.is_empty() {
            return Err(BehaviorSetError::EmptyCompleteSet);
        }
        Ok(Self {
            case,
            behaviors,
            boundaries,
        })
    }

    /// Construct from already normalized exact behaviors. This is useful for
    /// external finite enumerators that do not execute through `archsem-ref`.
    pub fn from_behaviors(
        case: BehaviorCaseIdentity,
        coverage: BehaviorSetCoverage,
        behaviors: Vec<InstructionBehavior>,
        limits: &BehaviorSetLimits,
    ) -> Result<Self, BehaviorSetError> {
        check_limit(
            BehaviorSetResource::Behaviors,
            behaviors.len(),
            limits.max_behaviors,
        )?;
        for behavior in &behaviors {
            validate_behavior_limits(behavior, limits)?;
        }
        let mut deduplicated = Vec::with_capacity(behaviors.len());
        for behavior in behaviors {
            if !deduplicated.contains(&behavior) {
                deduplicated.push(behavior);
            }
        }
        let boundaries = match coverage {
            BehaviorSetCoverage::Complete => Vec::new(),
            BehaviorSetCoverage::Partial => vec![BehaviorSetBoundary::CallerDeclaredIncomplete],
        };
        if deduplicated.is_empty() && boundaries.is_empty() {
            return Err(BehaviorSetError::EmptyCompleteSet);
        }
        Ok(Self {
            case,
            behaviors: deduplicated,
            boundaries,
        })
    }

    pub const fn case(&self) -> BehaviorCaseIdentity {
        self.case
    }

    pub fn behaviors(&self) -> &[InstructionBehavior] {
        &self.behaviors
    }

    pub fn boundaries(&self) -> &[BehaviorSetBoundary] {
        &self.boundaries
    }

    pub fn is_complete(&self) -> bool {
        self.boundaries.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BehaviorComparisonUnknown {
    DifferentCases,
    BothSetsIncomplete,
    IncompleteEvidence,
    CompleteSetsIncomparable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BehaviorComparison {
    /// Shared comparison-domain identity, or `None` when the inputs named
    /// different domains.
    case: Option<BehaviorCaseIdentity>,
    relation: BehaviorRelation,
    unknown: Option<BehaviorComparisonUnknown>,
}

impl BehaviorComparison {
    #[must_use]
    pub const fn case(self) -> Option<BehaviorCaseIdentity> {
        self.case
    }

    #[must_use]
    pub const fn relation(self) -> BehaviorRelation {
        self.relation
    }

    #[must_use]
    pub const fn unknown_reason(self) -> Option<BehaviorComparisonUnknown> {
        self.unknown
    }
}

/// Compare two finite sets without treating missing observations as absence.
#[must_use]
pub fn compare_instruction_behaviors(
    left: &InstructionBehaviorSet,
    right: &InstructionBehaviorSet,
) -> BehaviorComparison {
    if left.case != right.case {
        return unknown(None, BehaviorComparisonUnknown::DifferentCases);
    }

    let left_in_right = left
        .behaviors
        .iter()
        .all(|behavior| right.behaviors.contains(behavior));
    let right_in_left = right
        .behaviors
        .iter()
        .all(|behavior| left.behaviors.contains(behavior));
    match (left.is_complete(), right.is_complete()) {
        (true, true) if left_in_right && right_in_left => {
            known(left.case, BehaviorRelation::Equivalent)
        }
        (true, true) if left_in_right => known(left.case, BehaviorRelation::LeftRefinesRight),
        (true, true) if right_in_left => known(left.case, BehaviorRelation::RightRefinesLeft),
        (true, true) => unknown(
            Some(left.case),
            BehaviorComparisonUnknown::CompleteSetsIncomparable,
        ),
        // With one partial set, strict refinement is proven only when the
        // observed subset already contains a witness outside the complete set.
        // Equal observed sets cannot distinguish equality from a strict
        // superset and therefore remain unknown.
        (true, false) if left_in_right && !right_in_left => {
            known(left.case, BehaviorRelation::LeftRefinesRight)
        }
        (false, true) if right_in_left && !left_in_right => {
            known(left.case, BehaviorRelation::RightRefinesLeft)
        }
        (false, false) => unknown(
            Some(left.case),
            BehaviorComparisonUnknown::BothSetsIncomplete,
        ),
        _ => unknown(
            Some(left.case),
            BehaviorComparisonUnknown::IncompleteEvidence,
        ),
    }
}

const fn known(case: BehaviorCaseIdentity, relation: BehaviorRelation) -> BehaviorComparison {
    BehaviorComparison {
        case: Some(case),
        relation,
        unknown: None,
    }
}

const fn unknown(
    case: Option<BehaviorCaseIdentity>,
    reason: BehaviorComparisonUnknown,
) -> BehaviorComparison {
    BehaviorComparison {
        case,
        relation: BehaviorRelation::Unknown,
        unknown: Some(reason),
    }
}

fn check_limit(
    resource: BehaviorSetResource,
    attempted: usize,
    limit: usize,
) -> Result<(), BehaviorSetError> {
    if attempted > limit {
        Err(BehaviorSetError::LimitExceeded {
            resource,
            attempted,
            limit,
        })
    } else {
        Ok(())
    }
}

fn check_extraction_limit(
    resource: BehaviorSetResource,
    attempted: usize,
    limit: usize,
) -> Result<(), BehaviorExtractionError> {
    if attempted > limit {
        Err(BehaviorExtractionError::LimitExceeded {
            resource,
            attempted,
            limit,
        })
    } else {
        Ok(())
    }
}

fn validate_behavior_limits(
    behavior: &InstructionBehavior,
    limits: &BehaviorSetLimits,
) -> Result<(), BehaviorSetError> {
    check_limit(
        BehaviorSetResource::RegisterDeltas,
        behavior.visible_state.registers.len(),
        limits.max_register_deltas_per_behavior,
    )?;
    check_limit(
        BehaviorSetResource::MemoryDeltas,
        behavior.visible_state.memory.len(),
        limits.max_memory_deltas_per_behavior,
    )?;
    check_limit(
        BehaviorSetResource::Events,
        event_count(&behavior.events),
        limits.max_events_per_behavior,
    )?;
    check_limit(
        BehaviorSetResource::EventValues,
        event_value_count(&behavior.events),
        limits.max_event_values_per_behavior,
    )?;
    check_limit(
        BehaviorSetResource::TraceEvents,
        behavior.trace.len(),
        limits.max_trace_events_per_behavior,
    )?;
    check_limit(
        BehaviorSetResource::Choices,
        behavior.choices.len(),
        limits.max_choices_per_behavior,
    )?;
    check_limit(
        BehaviorSetResource::ControlSuccessors,
        completion_successor_count(&behavior.completion),
        limits.max_control_successors_per_behavior,
    )
}

fn event_count(events: &[ExecutionEvent]) -> usize {
    events.iter().fold(events.len(), |count, event| {
        if let ExecutionEvent::Opaque {
            memory_trace: Some(trace),
            ..
        } = event
        {
            count.saturating_add(trace.accesses.len())
        } else {
            count
        }
    })
}

fn event_value_count(events: &[ExecutionEvent]) -> usize {
    events.iter().fold(0usize, |count, event| {
        if let ExecutionEvent::Opaque {
            arguments,
            outputs,
            fault,
            memory_trace,
            ..
        } = event
        {
            count
                .saturating_add(arguments.len())
                .saturating_add(outputs.len())
                .saturating_add(usize::from(matches!(
                    fault,
                    Some(crate::reference::EnvironmentError::ArchitecturalValueFault { .. })
                )))
                .saturating_add(memory_trace.as_ref().map_or(0, |trace| {
                    // Each attempt retains two addresses and at most one value.
                    trace.accesses.len().saturating_mul(3)
                }))
        } else {
            count
        }
    })
}

fn completion_successor_count(completion: &BehaviorCompletion) -> usize {
    match completion {
        BehaviorCompletion::Edges { successors, .. } => successors.len(),
        BehaviorCompletion::Call(_) | BehaviorCompletion::Fault(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use architectura_core::{
        ChoiceId, ChoiceTemplate, ControlTransfer, FaultKind, RegisterDesc, RegisterWritePolicy,
        SemanticFidelity,
    };

    use super::*;
    use crate::reference::{
        ExecutionOutcome, ExecutionStats, ReferenceExitSource, ReferenceMetadata, RegisterDelta,
    };

    const CASE: BehaviorCaseIdentity = BehaviorCaseIdentity::new([0x11; 32]);
    const OTHER_CASE: BehaviorCaseIdentity = BehaviorCaseIdentity::new([0x22; 32]);

    fn behavior(value: u64) -> InstructionBehavior {
        InstructionBehavior {
            visible_state: StateDelta {
                registers: vec![RegisterDelta {
                    register: RegisterDesc::physical(0, 0, 64),
                    previous: Some(BitVector::from_u64(0, 64).unwrap()),
                    value: BitVector::from_u64(value, 64).unwrap(),
                    policy: RegisterWritePolicy::Default,
                }],
                memory: Vec::new(),
                reservation_clears: Vec::new(),
                reservation_establishes: Vec::new(),
            },
            choices: Vec::new(),
            events: Vec::new(),
            trace: Vec::new(),
            completion: BehaviorCompletion::Fault(ReferenceArchitecturalExit {
                kind: FaultKind::software("behavior.test"),
                source: ReferenceExitSource::UnconditionalFault,
                error_code: None,
            }),
        }
    }

    fn behavior_set(
        case: BehaviorCaseIdentity,
        coverage: BehaviorSetCoverage,
        values: &[u64],
    ) -> InstructionBehaviorSet {
        InstructionBehaviorSet::from_behaviors(
            case,
            coverage,
            values.iter().copied().map(behavior).collect(),
            &BehaviorSetLimits::STANDARD,
        )
        .unwrap()
    }

    #[test]
    fn complete_sets_report_equivalence_refinement_or_unknown() {
        let one = behavior_set(CASE, BehaviorSetCoverage::Complete, &[1]);
        let one_again = behavior_set(CASE, BehaviorSetCoverage::Complete, &[1, 1]);
        let one_two = behavior_set(CASE, BehaviorSetCoverage::Complete, &[1, 2]);
        let two = behavior_set(CASE, BehaviorSetCoverage::Complete, &[2]);

        assert_eq!(
            compare_instruction_behaviors(&one, &one_again).relation,
            BehaviorRelation::Equivalent
        );
        assert_eq!(
            compare_instruction_behaviors(&one, &one_two).relation,
            BehaviorRelation::LeftRefinesRight
        );
        assert_eq!(
            compare_instruction_behaviors(&one_two, &one).relation,
            BehaviorRelation::RightRefinesLeft
        );
        assert_eq!(
            compare_instruction_behaviors(&one, &two),
            unknown(
                Some(CASE),
                BehaviorComparisonUnknown::CompleteSetsIncomparable
            )
        );
    }

    #[test]
    fn partial_evidence_only_proves_the_sound_refinement_direction() {
        let complete = behavior_set(CASE, BehaviorSetCoverage::Complete, &[1]);
        let partial_superset = behavior_set(CASE, BehaviorSetCoverage::Partial, &[1, 2]);
        let partial_superset_again = behavior_set(CASE, BehaviorSetCoverage::Partial, &[1, 2]);
        let partial_equal = behavior_set(CASE, BehaviorSetCoverage::Partial, &[1]);

        assert_eq!(
            compare_instruction_behaviors(&complete, &partial_superset).relation,
            BehaviorRelation::LeftRefinesRight
        );
        assert_eq!(
            compare_instruction_behaviors(&partial_superset_again, &complete).relation,
            BehaviorRelation::RightRefinesLeft
        );
        assert_eq!(
            compare_instruction_behaviors(&partial_equal, &complete),
            unknown(Some(CASE), BehaviorComparisonUnknown::IncompleteEvidence)
        );
        assert_eq!(
            compare_instruction_behaviors(&partial_equal, &partial_superset),
            unknown(Some(CASE), BehaviorComparisonUnknown::BothSetsIncomplete)
        );
        assert_eq!(
            compare_instruction_behaviors(
                &complete,
                &behavior_set(OTHER_CASE, BehaviorSetCoverage::Complete, &[1])
            ),
            unknown(None, BehaviorComparisonUnknown::DifferentCases)
        );
    }

    #[test]
    fn execution_projection_retains_choices_events_trace_state_and_control() {
        let request = ChoiceTemplate::unspecified().resolve(1);
        let spec = request.materialize(ChoiceId(7));
        let context = ChoiceContext {
            instruction_execution: 3,
            observation: 4,
            session: 5,
            machine_profile: 6,
        };
        let value = BitVector::from_u64(1, 1).unwrap();
        let event = ExecutionEvent::Choice {
            spec,
            context,
            value: value.clone(),
            cached: false,
        };
        let control = ControlTransfer::fallthrough(
            DecodeTransitionIntent::default(),
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let execution = ReferenceExecution {
            outcome: ExecutionOutcome {
                events: vec![event.clone()],
                arm64_asimd_memory_attempts: Vec::new(),
                arm64_translation_attempts: Vec::new(),
                state_delta: StateDelta::default(),
                stats: ExecutionStats::default(),
                unreported_memory_effects: false,
            },
            trace: vec![ReferenceTraceEvent::External { event_index: 0 }],
            metadata: ReferenceMetadata::default(),
            visible_state: ArchitecturallyVisibleState::Exact(StateDelta::default()),
            completion: Ok(ReferenceCompletion::Control(Box::new(control))),
        };

        let projected =
            InstructionBehavior::from_execution(&execution, &BehaviorSetLimits::STANDARD).unwrap();
        assert_eq!(projected.events, vec![event]);
        assert_eq!(projected.trace, execution.trace);
        assert_eq!(
            projected.choices,
            vec![ScopedChoiceBehavior {
                spec,
                context,
                value,
                cached: false,
            }]
        );
        assert!(matches!(
            projected.completion,
            BehaviorCompletion::Edges {
                kind: ControlEdgeKind::Fallthrough,
                ..
            }
        ));

        let limits = BehaviorSetLimits {
            max_control_successors_per_behavior: 0,
            ..BehaviorSetLimits::STANDARD
        };
        assert!(matches!(
            InstructionBehavior::from_execution(&execution, &limits),
            Err(BehaviorExtractionError::LimitExceeded {
                resource: BehaviorSetResource::ControlSuccessors,
                attempted: 1,
                limit: 0,
            })
        ));
    }

    #[test]
    fn non_exact_visibility_becomes_a_typed_incomplete_boundary() {
        let execution = ReferenceExecution {
            outcome: ExecutionOutcome::default(),
            trace: Vec::new(),
            metadata: ReferenceMetadata::default(),
            visible_state: ArchitecturallyVisibleState::CanonicalPrefix(StateDelta::default()),
            completion: Ok(ReferenceCompletion::ArchitecturalExit(
                ReferenceArchitecturalExit {
                    kind: FaultKind::software("behavior.test"),
                    source: ReferenceExitSource::UnconditionalFault,
                    error_code: None,
                },
            )),
        };
        let set = InstructionBehaviorSet::from_executions(
            CASE,
            BehaviorSetCoverage::Complete,
            &[execution],
            &BehaviorSetLimits::STANDARD,
        )
        .unwrap();
        assert!(set.behaviors().is_empty());
        assert_eq!(
            set.boundaries(),
            &[BehaviorSetBoundary::Extraction(
                BehaviorExtractionBoundary::CanonicalPrefixVisibility
            )]
        );
        assert!(!set.is_complete());
    }

    #[test]
    fn limits_and_empty_complete_sets_fail_closed() {
        assert!(matches!(
            InstructionBehaviorSet::from_behaviors(
                CASE,
                BehaviorSetCoverage::Complete,
                Vec::new(),
                &BehaviorSetLimits::STANDARD,
            ),
            Err(BehaviorSetError::EmptyCompleteSet)
        ));
        let limits = BehaviorSetLimits {
            max_behaviors: 1,
            ..BehaviorSetLimits::STANDARD
        };
        assert!(matches!(
            InstructionBehaviorSet::from_behaviors(
                CASE,
                BehaviorSetCoverage::Complete,
                vec![behavior(1), behavior(2)],
                &limits,
            ),
            Err(BehaviorSetError::LimitExceeded {
                resource: BehaviorSetResource::Behaviors,
                ..
            })
        ));

        let execution = ReferenceExecution {
            outcome: ExecutionOutcome {
                events: vec![ExecutionEvent::RegisterRead {
                    register: RegisterDesc::physical(0, 0, 64),
                    value: BitVector::from_u64(0, 64).unwrap(),
                }],
                ..ExecutionOutcome::default()
            },
            trace: Vec::new(),
            metadata: ReferenceMetadata::default(),
            visible_state: ArchitecturallyVisibleState::Exact(StateDelta::default()),
            completion: Ok(ReferenceCompletion::ArchitecturalExit(
                ReferenceArchitecturalExit {
                    kind: FaultKind::software("behavior.test"),
                    source: ReferenceExitSource::UnconditionalFault,
                    error_code: None,
                },
            )),
        };
        let limits = BehaviorSetLimits {
            max_events_per_behavior: 0,
            ..BehaviorSetLimits::STANDARD
        };
        assert!(matches!(
            InstructionBehavior::from_execution(&execution, &limits),
            Err(BehaviorExtractionError::LimitExceeded {
                resource: BehaviorSetResource::Events,
                attempted: 1,
                limit: 0,
            })
        ));
        assert!(matches!(
            InstructionBehaviorSet::from_executions(
                CASE,
                BehaviorSetCoverage::Complete,
                &[execution],
                &limits,
            ),
            Err(BehaviorSetError::LimitExceeded {
                resource: BehaviorSetResource::Events,
                attempted: 1,
                limit: 0,
            })
        ));
    }
}
