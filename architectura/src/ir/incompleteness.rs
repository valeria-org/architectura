use std::collections::BTreeSet;
use std::fmt;

use architectura_core::{LimitExceeded, ResourceKind, ResourceLimits};

use crate::ir::{
    DecodeContextIdentity, ExternalOriginIdentity, ObservationCompleteness, OriginOptional,
};

/// Whether a producer supplied a completeness declaration for a lift result.
///
/// `Absent` is intentionally different from `Unknown`: the former is legacy or
/// hand-built IR with no declaration, while the latter is an explicit statement
/// that completeness could not be determined.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum IncompletenessState {
    #[default]
    Absent,
    Complete,
    Unknown,
    Unresolved,
}

impl IncompletenessState {
    pub const fn blocks_destructive_transforms(self) -> bool {
        !matches!(self, Self::Complete)
    }

    pub const fn has_unresolved_boundary(self) -> bool {
        matches!(self, Self::Unknown | Self::Unresolved)
    }
}

/// Stable, architecture-neutral reason classes for a lift frontier.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum IncompletenessReason {
    Unreadable,
    Decode,
    Malformed,
    Unsupported,
    Resource,
    Backend,
    DynamicMode,
    Delay,
    Control,
    Observation,
}

/// Whether the producer attempted to observe bytes/state at the frontier.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ObservationStatus {
    #[default]
    Unknown,
    NotObserved,
    Observed,
}

/// Decode and caller-supplied discovery identity at one frontier.
///
/// The decode fingerprint is the single source of CPU/decode mode, feature,
/// byte-order, and architecture-state identity. Caller discovery state remains
/// separate and is retained only when its producer deliberately supplies a
/// stable external identity.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct LiftingContextIdentity {
    pub decode: OriginOptional<DecodeContextIdentity>,
    pub discovery: OriginOptional<ExternalOriginIdentity>,
}

impl LiftingContextIdentity {
    pub fn decode(identity: DecodeContextIdentity) -> Self {
        Self {
            decode: OriginOptional::Known(identity),
            discovery: OriginOptional::Unknown,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum FrontierKind {
    Entry,
    Fallthrough,
    DirectControl,
    CallContinuation,
    DelaySlot,
    DynamicMode,
    Unknown,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum FrontierTarget {
    Address {
        address: u64,
        context: LiftingContextIdentity,
    },
    Indirect,
    DynamicMode {
        at: u64,
    },
    Unknown,
}

/// One deterministic edge into a region discovery did not materialize.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct IncompleteFrontier {
    pub source_address: OriginOptional<u64>,
    pub kind: FrontierKind,
    pub target: FrontierTarget,
}

/// One normalized unresolved lifting boundary.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct IncompletenessRecord {
    pub failing_address: u64,
    pub source_address: OriginOptional<u64>,
    pub context: LiftingContextIdentity,
    pub reason: IncompletenessReason,
    pub observation_status: ObservationStatus,
    pub observation_completeness: ObservationCompleteness,
    pub exact_bytes: OriginOptional<Vec<u8>>,
    pub observed_bytes: OriginOptional<Vec<u8>>,
    frontiers: Vec<IncompleteFrontier>,
}

impl IncompletenessRecord {
    pub fn new(
        failing_address: u64,
        context: LiftingContextIdentity,
        reason: IncompletenessReason,
    ) -> Self {
        Self {
            failing_address,
            source_address: OriginOptional::Unknown,
            context,
            reason,
            observation_status: ObservationStatus::Unknown,
            observation_completeness: ObservationCompleteness::Unknown,
            exact_bytes: OriginOptional::Unknown,
            observed_bytes: OriginOptional::Unknown,
            frontiers: Vec::new(),
        }
    }

    pub fn frontiers(&self) -> &[IncompleteFrontier] {
        &self.frontiers
    }

    /// Replace the frontier with a canonical, deterministic set.
    pub fn set_frontiers(&mut self, frontiers: impl IntoIterator<Item = IncompleteFrontier>) {
        let mut frontiers: Vec<_> = frontiers.into_iter().collect();
        frontiers.sort();
        frontiers.dedup();
        self.frontiers = frontiers;
    }

    pub fn add_frontier(&mut self, frontier: IncompleteFrontier) {
        match self.frontiers.binary_search(&frontier) {
            Ok(_) => {}
            Err(index) => self.frontiers.insert(index, frontier),
        }
    }

    fn payload_bytes(&self) -> u64 {
        optional_vec_bytes(&self.exact_bytes)
            .saturating_add(optional_vec_bytes(&self.observed_bytes))
    }

    fn context_bytes(&self) -> u64 {
        context_bytes(&self.context)
            .saturating_add(
                self.frontiers
                    .iter()
                    .map(|frontier| match &frontier.target {
                        FrontierTarget::Address { context, .. } => context_bytes(context),
                        _ => 0,
                    })
                    .fold(0_u64, u64::saturating_add),
            )
            .saturating_add(match &self.observation_completeness {
                ObservationCompleteness::Partial {
                    reason: OriginOptional::Known(reason),
                } => u64::try_from(reason.len()).unwrap_or(u64::MAX),
                ObservationCompleteness::Unknown
                | ObservationCompleteness::Complete
                | ObservationCompleteness::Partial { .. } => 0,
            })
    }

    fn validate(&self) -> Result<(), IncompletenessError> {
        if self.frontiers.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(IncompletenessError::NonCanonicalFrontier);
        }
        let has_bytes = matches!(self.exact_bytes, OriginOptional::Known(_))
            || matches!(self.observed_bytes, OriginOptional::Known(_));
        let contradictory = match self.observation_status {
            ObservationStatus::NotObserved => {
                has_bytes
                    || !matches!(
                        self.observation_completeness,
                        ObservationCompleteness::Unknown
                    )
            }
            ObservationStatus::Unknown => {
                matches!(self.observed_bytes, OriginOptional::Known(_))
                    || !matches!(
                        self.observation_completeness,
                        ObservationCompleteness::Unknown
                    )
            }
            ObservationStatus::Observed => false,
        };
        if contradictory {
            return Err(IncompletenessError::ContradictoryObservation);
        }
        Ok(())
    }
}

fn optional_vec_bytes(value: &OriginOptional<Vec<u8>>) -> u64 {
    match value {
        OriginOptional::Known(value) => u64::try_from(value.len()).unwrap_or(u64::MAX),
        OriginOptional::Unknown | OriginOptional::None => 0,
    }
}

fn identity_bytes(value: &OriginOptional<DecodeContextIdentity>) -> u64 {
    match value {
        OriginOptional::Known(identity) => u64::try_from(
            9usize
                .saturating_add(
                    identity
                        .enabled_features()
                        .as_slice()
                        .len()
                        .saturating_mul(2),
                )
                .saturating_add(identity.architecture_state().kind().len())
                .saturating_add(identity.architecture_state().value().len()),
        )
        .unwrap_or(u64::MAX),
        OriginOptional::Unknown | OriginOptional::None => 0,
    }
}

fn external_identity_bytes(value: &OriginOptional<ExternalOriginIdentity>) -> u64 {
    match value {
        OriginOptional::Known(ExternalOriginIdentity::Typed { kind, value }) => {
            u64::try_from(kind.len().saturating_add(value.len())).unwrap_or(u64::MAX)
        }
        OriginOptional::Known(ExternalOriginIdentity::Opaque(value)) => {
            u64::try_from(value.len()).unwrap_or(u64::MAX)
        }
        OriginOptional::Unknown | OriginOptional::None => 0,
    }
}

fn context_bytes(context: &LiftingContextIdentity) -> u64 {
    identity_bytes(&context.decode).saturating_add(external_identity_bytes(&context.discovery))
}

/// Finite admission policy for incompleteness diagnostics.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct IncompletenessLimits {
    pub max_records: u64,
    pub max_payload_bytes: u64,
    pub max_context_bytes: u64,
    pub max_frontier_edges: u64,
}

impl IncompletenessLimits {
    pub const STANDARD: Self = Self {
        max_records: ResourceLimits::STANDARD.diagnostics,
        max_payload_bytes: ResourceLimits::STANDARD.instruction_bytes * 2,
        max_context_bytes: ResourceLimits::STANDARD.string_bytes,
        max_frontier_edges: ResourceLimits::STANDARD.cfg_edges,
    };

    pub const fn from_resource_limits(limits: ResourceLimits) -> Self {
        Self {
            max_records: limits.diagnostics,
            max_payload_bytes: limits.instruction_bytes.saturating_mul(2),
            max_context_bytes: limits.string_bytes,
            max_frontier_edges: limits.cfg_edges,
        }
    }

    pub const fn validate(self) -> Result<(), IncompletenessError> {
        if self.max_records == 0 || self.max_frontier_edges == 0 {
            Err(IncompletenessError::InvalidLimits)
        } else {
            Ok(())
        }
    }
}

impl Default for IncompletenessLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// Bounded, canonical incompleteness metadata attached to a fragment/function.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LiftingIncompleteness {
    state: IncompletenessState,
    records: BTreeSet<IncompletenessRecord>,
    limits: IncompletenessLimits,
}

impl Default for LiftingIncompleteness {
    fn default() -> Self {
        Self {
            state: IncompletenessState::Absent,
            records: BTreeSet::new(),
            limits: IncompletenessLimits::STANDARD,
        }
    }
}

impl LiftingIncompleteness {
    pub fn with_limits(limits: IncompletenessLimits) -> Result<Self, IncompletenessError> {
        limits.validate()?;
        Ok(Self {
            limits,
            ..Self::default()
        })
    }

    pub const fn state(&self) -> IncompletenessState {
        self.state
    }

    pub const fn limits(&self) -> IncompletenessLimits {
        self.limits
    }

    pub fn records(&self) -> impl ExactSizeIterator<Item = &IncompletenessRecord> {
        self.records.iter()
    }

    pub fn declare_complete(&mut self) -> Result<(), IncompletenessError> {
        if !self.records.is_empty() {
            return Err(IncompletenessError::RecordsConflictWithState);
        }
        self.state = IncompletenessState::Complete;
        Ok(())
    }

    pub fn declare_unknown(&mut self) -> Result<(), IncompletenessError> {
        if !self.records.is_empty() {
            return Err(IncompletenessError::RecordsConflictWithState);
        }
        self.state = IncompletenessState::Unknown;
        Ok(())
    }

    pub fn set_limits(&mut self, limits: IncompletenessLimits) -> Result<(), IncompletenessError> {
        limits.validate()?;
        let previous = self.limits;
        self.limits = limits;
        if let Err(error) = self.validate() {
            self.limits = previous;
            return Err(error);
        }
        Ok(())
    }

    pub fn record(&mut self, record: IncompletenessRecord) -> Result<bool, IncompletenessError> {
        record.validate()?;
        if self.records.contains(&record) {
            self.state = IncompletenessState::Unresolved;
            return Ok(false);
        }
        check_limit(
            ResourceKind::Diagnostics,
            self.limits.max_records,
            u64::try_from(self.records.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1),
        )?;
        let payload = self
            .records
            .iter()
            .map(IncompletenessRecord::payload_bytes)
            .fold(record.payload_bytes(), u64::saturating_add);
        check_limit(
            ResourceKind::InstructionBytes,
            self.limits.max_payload_bytes,
            payload,
        )?;
        let contexts = self
            .records
            .iter()
            .map(IncompletenessRecord::context_bytes)
            .fold(record.context_bytes(), u64::saturating_add);
        check_limit(
            ResourceKind::StringBytes,
            self.limits.max_context_bytes,
            contexts,
        )?;
        let frontiers = self
            .records
            .iter()
            .map(|record| u64::try_from(record.frontiers.len()).unwrap_or(u64::MAX))
            .fold(
                u64::try_from(record.frontiers.len()).unwrap_or(u64::MAX),
                u64::saturating_add,
            );
        check_limit(
            ResourceKind::CfgEdges,
            self.limits.max_frontier_edges,
            frontiers,
        )?;
        self.records.insert(record);
        self.state = IncompletenessState::Unresolved;
        Ok(true)
    }

    pub fn validate(&self) -> Result<(), IncompletenessError> {
        self.limits.validate()?;
        match (self.state, self.records.is_empty()) {
            (IncompletenessState::Unresolved, false)
            | (IncompletenessState::Absent, true)
            | (IncompletenessState::Complete, true)
            | (IncompletenessState::Unknown, true) => {}
            _ => return Err(IncompletenessError::RecordsConflictWithState),
        }
        let mut checked = Self::with_limits(self.limits)?;
        for record in &self.records {
            checked.record(record.clone())?;
        }
        Ok(())
    }
}

impl crate::ir::Fragment {
    pub fn incompleteness(&self) -> &LiftingIncompleteness {
        &self.incompleteness
    }

    pub fn set_incompleteness_limits(
        &mut self,
        limits: IncompletenessLimits,
    ) -> Result<(), IncompletenessError> {
        self.incompleteness.set_limits(limits)
    }

    pub fn declare_incompleteness_complete(&mut self) -> Result<(), IncompletenessError> {
        self.incompleteness.declare_complete()
    }

    pub fn declare_incompleteness_unknown(&mut self) -> Result<(), IncompletenessError> {
        self.incompleteness.declare_unknown()
    }

    pub fn record_incompleteness(
        &mut self,
        record: IncompletenessRecord,
    ) -> Result<bool, IncompletenessError> {
        self.incompleteness.record(record)
    }
}

impl crate::ir::Function {
    pub fn incompleteness(&self) -> &LiftingIncompleteness {
        &self.incompleteness
    }

    pub fn set_incompleteness_limits(
        &mut self,
        limits: IncompletenessLimits,
    ) -> Result<(), IncompletenessError> {
        self.completion = crate::ir::Completion::Incomplete;
        self.incompleteness.set_limits(limits)
    }

    pub fn declare_incompleteness_complete(&mut self) -> Result<(), IncompletenessError> {
        self.incompleteness.declare_complete()?;
        self.completion = crate::ir::Completion::Incomplete;
        Ok(())
    }

    pub fn declare_incompleteness_unknown(&mut self) -> Result<(), IncompletenessError> {
        self.incompleteness.declare_unknown()?;
        self.completion = crate::ir::Completion::Incomplete;
        Ok(())
    }

    pub fn record_incompleteness(
        &mut self,
        record: IncompletenessRecord,
    ) -> Result<bool, IncompletenessError> {
        let inserted = self.incompleteness.record(record)?;
        self.completion = crate::ir::Completion::Incomplete;
        Ok(inserted)
    }
}

fn check_limit(resource: ResourceKind, limit: u64, actual: u64) -> Result<(), IncompletenessError> {
    if actual <= limit {
        Ok(())
    } else {
        Err(IncompletenessError::LimitExceeded(LimitExceeded::new(
            resource, limit, actual,
        )))
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum IncompletenessError {
    InvalidLimits,
    RecordsConflictWithState,
    NonCanonicalFrontier,
    ContradictoryObservation,
    LimitExceeded(LimitExceeded),
}

impl fmt::Display for IncompletenessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for IncompletenessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(all(test, feature = "record"))]
mod tests {
    use super::*;
    use architectura_core::{ControlEffect, IrEmitter};

    use crate::ir::{BasicBlock, BlockId, FunctionError, OptimizeConfig, RtlEmitter};

    fn record(address: u64, context: u8) -> IncompletenessRecord {
        let identity = LiftingContextIdentity {
            decode: OriginOptional::Unknown,
            discovery: OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![context])),
        };
        IncompletenessRecord::new(address, identity, IncompletenessReason::Decode)
    }

    #[test]
    fn states_distinguish_absent_complete_unknown_and_unresolved() {
        let mut metadata = LiftingIncompleteness::default();
        assert_eq!(metadata.state(), IncompletenessState::Absent);
        metadata.declare_complete().unwrap();
        assert_eq!(metadata.state(), IncompletenessState::Complete);
        metadata.declare_unknown().unwrap();
        assert_eq!(metadata.state(), IncompletenessState::Unknown);
        metadata.record(record(0x1000, 1)).unwrap();
        assert_eq!(metadata.state(), IncompletenessState::Unresolved);
    }

    #[test]
    fn same_address_context_clones_remain_distinct_and_sorted() {
        let mut metadata = LiftingIncompleteness::default();
        metadata.record(record(0x1000, 2)).unwrap();
        metadata.record(record(0x1000, 1)).unwrap();
        let contexts: Vec<_> = metadata
            .records()
            .map(|record| record.context.discovery.clone())
            .collect();
        assert_eq!(
            contexts,
            vec![
                OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![1])),
                OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![2])),
            ]
        );
    }

    #[test]
    fn payload_and_frontier_limits_are_enforced() {
        let limits = IncompletenessLimits {
            max_records: 1,
            max_payload_bytes: 1,
            max_context_bytes: 128,
            max_frontier_edges: 1,
        };
        let mut metadata = LiftingIncompleteness::with_limits(limits).unwrap();
        let mut too_wide = record(0x1000, 1);
        too_wide.observation_status = ObservationStatus::Observed;
        too_wide.observation_completeness = ObservationCompleteness::Complete;
        too_wide.exact_bytes = OriginOptional::Known(vec![1, 2]);
        assert!(matches!(
            metadata.record(too_wide),
            Err(IncompletenessError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::InstructionBytes,
                ..
            }))
        ));
    }

    #[test]
    fn frontiers_are_deterministic_and_deduplicated() {
        let context = LiftingContextIdentity::default();
        let low = IncompleteFrontier {
            source_address: OriginOptional::Known(1),
            kind: FrontierKind::Fallthrough,
            target: FrontierTarget::Address {
                address: 2,
                context: context.clone(),
            },
        };
        let high = IncompleteFrontier {
            source_address: OriginOptional::Known(3),
            kind: FrontierKind::DirectControl,
            target: FrontierTarget::Address {
                address: 4,
                context,
            },
        };
        let mut record = record(0x1000, 1);
        record.set_frontiers([high.clone(), low.clone(), high.clone()]);
        assert_eq!(record.frontiers(), &[low, high]);
        assert_eq!(record.frontiers().len(), 2);
    }

    #[test]
    fn unresolved_metadata_gates_fragment_and_function_destructive_passes() {
        let mut emitter = RtlEmitter::new();
        let _ = emitter.imm(1, 1);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.incompleteness = LiftingIncompleteness::default();
        assert!(matches!(
            fragment.optimize(OptimizeConfig::default()),
            Err(crate::ir::ValidationError::IncompleteFragment(
                IncompletenessState::Absent
            ))
        ));
        fragment.declare_incompleteness_unknown().unwrap();
        assert!(matches!(
            fragment.optimize(OptimizeConfig::default()),
            Err(crate::ir::ValidationError::IncompleteFragment(
                IncompletenessState::Unknown
            ))
        ));

        let mut function = crate::ir::Function::new(BlockId(0));
        function.insert_block(BasicBlock::new(BlockId(0), 0x1000));
        function.record_incompleteness(record(0x1000, 1)).unwrap();
        assert!(matches!(
            function.mark_complete(),
            Err(FunctionError::UnresolvedIncompleteness(
                IncompletenessState::Unresolved
            ))
        ));
    }

    #[test]
    fn fragment_replay_retains_completeness_metadata() {
        let mut emitter = RtlEmitter::new();
        let _ = emitter.imm(1, 1);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.declare_incompleteness_unknown().unwrap();

        let mut sink = crate::record::ActionRecorder::new();
        let replayed = fragment.replay_with_values(&mut sink).unwrap();
        assert_eq!(
            replayed.incompleteness().state(),
            IncompletenessState::Unknown
        );
    }

    #[test]
    fn explicit_function_completion_upgrades_an_absent_declaration() {
        let mut function = crate::ir::Function::new(BlockId(0));
        function.insert_block(BasicBlock::new(BlockId(0), 0x1000));
        assert_eq!(
            function.incompleteness().state(),
            IncompletenessState::Absent
        );
        function.mark_complete().unwrap();
        assert_eq!(
            function.incompleteness().state(),
            IncompletenessState::Complete
        );
    }

    #[test]
    fn observation_declarations_are_consistent_and_reason_bytes_are_bounded() {
        let mut contradictory = record(0x1000, 1);
        contradictory.observation_status = ObservationStatus::NotObserved;
        contradictory.observation_completeness = ObservationCompleteness::Complete;
        let mut metadata = LiftingIncompleteness::default();
        assert_eq!(
            metadata.record(contradictory),
            Err(IncompletenessError::ContradictoryObservation)
        );

        let limits = IncompletenessLimits {
            max_records: 1,
            max_payload_bytes: 16,
            max_context_bytes: 1,
            max_frontier_edges: 1,
        };
        let mut metadata = LiftingIncompleteness::with_limits(limits).unwrap();
        let mut partial = IncompletenessRecord::new(
            0x1000,
            LiftingContextIdentity::default(),
            IncompletenessReason::Observation,
        );
        partial.observation_status = ObservationStatus::Observed;
        partial.observation_completeness = ObservationCompleteness::Partial {
            reason: OriginOptional::Known("too long".to_owned()),
        };
        assert!(matches!(
            metadata.record(partial),
            Err(IncompletenessError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::StringBytes,
                ..
            }))
        ));
    }
}
