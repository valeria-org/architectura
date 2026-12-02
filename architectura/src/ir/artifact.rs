//! Immutable raw artifacts and explicitly profiled normalization results.
//!
//! A retained artifact never rewrites its raw input. Every normalization starts
//! from the current query generation, transforms a clone, validates the clone
//! and its lineage, and commits both only after all checks succeed.

use std::collections::BTreeSet;
use std::fmt;

use architectura_core::{ArchManifest, BehaviorRelation};

use crate::ir::{
    EventId, EventOperation, EventSite, Fragment, FragmentEventMapping, FragmentOriginMapping,
    FragmentTransformMappings, FragmentValueMapping, Function, FunctionDeletedPureMapping,
    FunctionError, FunctionEventMapping, FunctionOptimizeConfig, FunctionOriginMapping,
    FunctionTransformMappings, FunctionTransformPass, FunctionValueMapping, FunctionValueSite,
    OptimizeConfig, ValidationError, ValueId,
};

/// Resource limits for retained identities, lineage, and mapping reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArtifactLimits {
    pub max_history: usize,
    pub max_assumptions: usize,
    pub max_mapping_entries: usize,
    pub max_identity_bytes: usize,
}

impl ArtifactLimits {
    pub const STANDARD: Self = Self {
        max_history: 64,
        max_assumptions: 16,
        max_mapping_entries: 1_000_000,
        max_identity_bytes: 4_096,
    };

    pub const fn validate(self) -> Result<(), ArtifactError> {
        if self.max_history == 0 || self.max_mapping_entries == 0 || self.max_identity_bytes == 0 {
            Err(ArtifactError::InvalidLimits)
        } else {
            Ok(())
        }
    }
}

impl Default for ArtifactLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// Stable user-supplied identity for the original retained input.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactSourceIdentity {
    namespace: Option<String>,
    key: Option<String>,
    revision: Option<String>,
}

impl ArtifactSourceIdentity {
    pub const fn unknown() -> Self {
        Self {
            namespace: None,
            key: None,
            revision: None,
        }
    }

    pub fn try_named(
        namespace: &str,
        key: &str,
        revision: Option<&str>,
        limits: ArtifactLimits,
    ) -> Result<Self, ArtifactError> {
        limits.validate()?;
        if namespace.is_empty() {
            return Err(ArtifactError::EmptyIdentityField("namespace"));
        }
        if key.is_empty() {
            return Err(ArtifactError::EmptyIdentityField("key"));
        }
        if revision.is_some_and(str::is_empty) {
            return Err(ArtifactError::EmptyIdentityField("revision"));
        }
        let actual = namespace
            .len()
            .checked_add(key.len())
            .and_then(|size| size.checked_add(revision.map_or(0, str::len)))
            .ok_or(ArtifactError::IdentityTooLarge {
                actual: usize::MAX,
                limit: limits.max_identity_bytes,
            })?;
        if actual > limits.max_identity_bytes {
            return Err(ArtifactError::IdentityTooLarge {
                actual,
                limit: limits.max_identity_bytes,
            });
        }
        Ok(Self {
            namespace: Some(namespace.to_owned()),
            key: Some(key.to_owned()),
            revision: revision.map(str::to_owned),
        })
    }

    pub fn namespace(&self) -> Option<&str> {
        self.namespace.as_deref()
    }

    pub fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }

    pub fn revision(&self) -> Option<&str> {
        self.revision.as_deref()
    }

    fn validate(&self, limits: ArtifactLimits) -> Result<(), ArtifactError> {
        match (&self.namespace, &self.key) {
            (None, None) if self.revision.is_none() => Ok(()),
            (Some(namespace), Some(key)) => {
                Self::try_named(namespace, key, self.revision.as_deref(), limits).map(|_| ())
            }
            _ => Err(ArtifactError::MalformedSourceIdentity),
        }
    }
}

/// Stable profile family identifier. Its numeric representation is serialized
/// by consumers that persist normalization metadata.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NormalizationProfileKind {
    ConservativeStrict = 0,
    FaultBoundaryRegisterStateUnobserved = 1,
}

/// Stable profile family and semantic revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NormalizationProfileIdentity {
    kind: NormalizationProfileKind,
    revision: u16,
}

impl NormalizationProfileIdentity {
    pub const fn kind(self) -> NormalizationProfileKind {
        self.kind
    }

    pub const fn revision(self) -> u16 {
        self.revision
    }
}

/// A bounded, named nonarchitectural assumption.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NormalizationAssumption {
    kind: NormalizationAssumptionKind,
}

impl NormalizationAssumption {
    pub const fn kind(self) -> NormalizationAssumptionKind {
        self.kind
    }

    pub const fn name(self) -> &'static str {
        match self.kind {
            NormalizationAssumptionKind::FaultBoundaryRegisterStateUnobserved => {
                "fault-boundary-register-state-unobserved"
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NormalizationAssumptionKind {
    FaultBoundaryRegisterStateUnobserved,
}

const FAULT_REGISTER_STATE_UNOBSERVED: NormalizationAssumption = NormalizationAssumption {
    kind: NormalizationAssumptionKind::FaultBoundaryRegisterStateUnobserved,
};

/// Which generation occupies a side of a behavior claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArtifactVersionSide {
    InputGeneration,
    ResultGeneration,
}

/// Observation scope under which a behavior relation is claimed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BehaviorClaimScope {
    FullArchitecture,
    UnderAssumptions,
}

/// One explicitly sided and scoped behavior relation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BehaviorClaim {
    left: ArtifactVersionSide,
    right: ArtifactVersionSide,
    relation: BehaviorRelation,
    scope: BehaviorClaimScope,
}

impl BehaviorClaim {
    pub const fn left(self) -> ArtifactVersionSide {
        self.left
    }

    pub const fn right(self) -> ArtifactVersionSide {
        self.right
    }

    pub const fn relation(self) -> BehaviorRelation {
        self.relation
    }

    pub const fn scope(self) -> BehaviorClaimScope {
        self.scope
    }
}

/// Checked normalization policy and its honest behavior claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormalizationProfile {
    identity: NormalizationProfileIdentity,
}

impl NormalizationProfile {
    const REVISION: u16 = 1;

    pub const fn conservative_strict() -> Self {
        Self {
            identity: NormalizationProfileIdentity {
                kind: NormalizationProfileKind::ConservativeStrict,
                revision: Self::REVISION,
            },
        }
    }

    pub const fn assume_fault_boundary_register_state_unobserved() -> Self {
        Self {
            identity: NormalizationProfileIdentity {
                kind: NormalizationProfileKind::FaultBoundaryRegisterStateUnobserved,
                revision: Self::REVISION,
            },
        }
    }

    pub const fn identity(self) -> NormalizationProfileIdentity {
        self.identity
    }

    pub fn assumptions(self) -> &'static [NormalizationAssumption] {
        match self.identity.kind {
            NormalizationProfileKind::ConservativeStrict => &[],
            NormalizationProfileKind::FaultBoundaryRegisterStateUnobserved => {
                std::slice::from_ref(&FAULT_REGISTER_STATE_UNOBSERVED)
            }
        }
    }

    /// The strongest relation claimed by this profile in its declared scope.
    pub const fn behavior_claim(self) -> BehaviorClaim {
        match self.identity.kind {
            NormalizationProfileKind::ConservativeStrict => BehaviorClaim {
                left: ArtifactVersionSide::InputGeneration,
                right: ArtifactVersionSide::ResultGeneration,
                relation: BehaviorRelation::Equivalent,
                scope: BehaviorClaimScope::FullArchitecture,
            },
            NormalizationProfileKind::FaultBoundaryRegisterStateUnobserved => BehaviorClaim {
                left: ArtifactVersionSide::InputGeneration,
                right: ArtifactVersionSide::ResultGeneration,
                relation: BehaviorRelation::Equivalent,
                scope: BehaviorClaimScope::UnderAssumptions,
            },
        }
    }

    /// Relation claimed under full architectural observation.
    pub const fn full_architecture_relation(self) -> BehaviorRelation {
        match self.identity.kind {
            NormalizationProfileKind::ConservativeStrict => BehaviorRelation::Equivalent,
            NormalizationProfileKind::FaultBoundaryRegisterStateUnobserved => {
                BehaviorRelation::Unknown
            }
        }
    }
}

impl Default for NormalizationProfile {
    fn default() -> Self {
        Self::conservative_strict()
    }
}

/// Artifact-local generation number. Identities inside mappings are scoped to
/// one adjacent generation pair and are not stable artifact-wide IDs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NormalizationGeneration(u32);

impl NormalizationGeneration {
    pub const ZERO: Self = Self(0);

    pub const fn get(self) -> u32 {
        self.0
    }

    fn next(self) -> Result<Self, ArtifactError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(ArtifactError::GenerationOverflow)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArtifactError {
    InvalidLimits,
    EmptyIdentityField(&'static str),
    IdentityTooLarge {
        actual: usize,
        limit: usize,
    },
    MalformedSourceIdentity,
    HistoryLimit {
        limit: usize,
    },
    AssumptionLimit {
        actual: usize,
        limit: usize,
    },
    MappingLimit {
        actual: usize,
        limit: usize,
    },
    GenerationOverflow,
    NonAdjacentGenerations {
        input: NormalizationGeneration,
        result: NormalizationGeneration,
    },
    NonMonotonicMappingOrder,
    DuplicateMappingIdentity,
    OrphanDeletedPureMapping,
    InconsistentFunctionMappingViews,
    InvalidFragment(ValidationError),
    InvalidFunction(FunctionError),
}

impl fmt::Display for ArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ArtifactError {}

impl From<ValidationError> for ArtifactError {
    fn from(value: ValidationError) -> Self {
        Self::InvalidFragment(value)
    }
}

impl From<FunctionError> for ArtifactError {
    fn from(value: FunctionError) -> Self {
        Self::InvalidFunction(value)
    }
}

/// The semantic role of a retained value root.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArtifactRootRole {
    Control,
    ExternalOutput,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FragmentRootIdentity {
    role: ArtifactRootRole,
    ordinal: usize,
}

impl FragmentRootIdentity {
    pub const fn role(self) -> ArtifactRootRole {
        self.role
    }

    pub const fn ordinal(self) -> usize {
        self.ordinal
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FragmentRootRef {
    identity: FragmentRootIdentity,
    value: ValueId,
}

impl FragmentRootRef {
    pub const fn identity(self) -> FragmentRootIdentity {
        self.identity
    }

    pub const fn value(self) -> ValueId {
        self.value
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentRootMapping {
    old: FragmentRootRef,
    new: Option<FragmentRootRef>,
}

impl FragmentRootMapping {
    pub const fn old(self) -> FragmentRootRef {
        self.old
    }

    pub const fn result(self) -> Option<FragmentRootRef> {
        self.new
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragmentDeletedPureNode {
    source_event: EventId,
    source_values: Vec<ValueId>,
}

impl FragmentDeletedPureNode {
    pub const fn source_event(&self) -> EventId {
        self.source_event
    }

    pub fn source_values(&self) -> &[ValueId] {
        &self.source_values
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FunctionRootIdentity {
    block: crate::ir::BlockId,
    fragment: usize,
    role: ArtifactRootRole,
    ordinal: usize,
}

impl FunctionRootIdentity {
    pub const fn block(self) -> crate::ir::BlockId {
        self.block
    }

    pub const fn fragment(self) -> usize {
        self.fragment
    }

    pub const fn role(self) -> ArtifactRootRole {
        self.role
    }

    pub const fn ordinal(self) -> usize {
        self.ordinal
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FunctionRootRef {
    identity: FunctionRootIdentity,
    value: FunctionValueSite,
}

impl FunctionRootRef {
    pub const fn identity(self) -> FunctionRootIdentity {
        self.identity
    }

    pub const fn value(self) -> FunctionValueSite {
        self.value
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionRootMapping {
    old: FunctionRootRef,
    new: Option<FunctionRootRef>,
}

impl FunctionRootMapping {
    pub const fn old(self) -> FunctionRootRef {
        self.old
    }

    pub const fn result(self) -> Option<FunctionRootRef> {
        self.new
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionDeletedPureNode {
    source_event: EventSite,
    source_values: Vec<FunctionValueSite>,
}

impl FunctionDeletedPureNode {
    pub const fn source_event(&self) -> EventSite {
        self.source_event
    }

    pub fn source_values(&self) -> &[FunctionValueSite] {
        &self.source_values
    }
}

/// Pass label attached to a chronological artifact mapping stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArtifactMappingPass {
    FragmentTransform,
    FunctionTransform,
    Function(FunctionTransformPass),
    DerivedRoots,
}

/// Position of one mapping entry in its transform chronology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactMappingPosition {
    iteration: usize,
    stage: usize,
    sequence: usize,
    pass: ArtifactMappingPass,
}

impl ArtifactMappingPosition {
    pub const fn iteration(self) -> usize {
        self.iteration
    }

    pub const fn stage(self) -> usize {
        self.stage
    }

    pub const fn sequence(self) -> usize {
        self.sequence
    }

    pub const fn pass(self) -> ArtifactMappingPass {
        self.pass
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FragmentArtifactMapping {
    Value(FragmentValueMapping),
    Event(FragmentEventMapping),
    Origin(FragmentOriginMapping),
    DeletedPure(FragmentDeletedPureNode),
    Root(FragmentRootMapping),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragmentArtifactMappingEntry {
    position: ArtifactMappingPosition,
    mapping: FragmentArtifactMapping,
}

impl FragmentArtifactMappingEntry {
    pub const fn position(&self) -> ArtifactMappingPosition {
        self.position
    }

    pub const fn mapping(&self) -> &FragmentArtifactMapping {
        &self.mapping
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FragmentMappingTimeline {
    entries: Vec<FragmentArtifactMappingEntry>,
}

impl FragmentMappingTimeline {
    pub fn entries(&self) -> &[FragmentArtifactMappingEntry] {
        &self.entries
    }

    pub fn try_append(
        &mut self,
        mut later: Self,
        limits: ArtifactLimits,
    ) -> Result<(), ArtifactError> {
        self.validate(limits)?;
        later.validate(limits)?;
        let actual = mapping_units_fragment(&self.entries)
            .checked_add(mapping_units_fragment(&later.entries))
            .ok_or(ArtifactError::MappingLimit {
                actual: usize::MAX,
                limit: limits.max_mapping_entries,
            })?;
        if actual > limits.max_mapping_entries {
            return Err(ArtifactError::MappingLimit {
                actual,
                limit: limits.max_mapping_entries,
            });
        }
        rebase_fragment_entries(&self.entries, &mut later.entries)?;
        let mut candidate = self.clone();
        candidate.entries.append(&mut later.entries);
        candidate.validate(limits)?;
        *self = candidate;
        Ok(())
    }

    fn validate(&self, limits: ArtifactLimits) -> Result<(), ArtifactError> {
        limits.validate()?;
        let actual = mapping_units_fragment(&self.entries);
        if actual > limits.max_mapping_entries {
            return Err(ArtifactError::MappingLimit {
                actual,
                limit: limits.max_mapping_entries,
            });
        }
        let mut old_roots = BTreeSet::new();
        let mut new_roots = BTreeSet::new();
        let mut previous_stage = None;
        let mut values = BTreeSet::new();
        let mut events = BTreeSet::new();
        let mut deleted_events = BTreeSet::new();
        let mut origins = BTreeSet::new();
        let mut deletions = BTreeSet::new();
        for (sequence, entry) in self.entries.iter().enumerate() {
            validate_position(sequence, entry.position, &mut previous_stage)?;
            if previous_stage.is_some_and(|stage| stage != stage_key(entry.position)) {
                values.clear();
                events.clear();
                deleted_events.clear();
                origins.clear();
                deletions.clear();
            }
            let unique = match &entry.mapping {
                FragmentArtifactMapping::Value(mapping) => values.insert(mapping.old),
                FragmentArtifactMapping::Event(mapping) => {
                    if mapping.new.is_none() {
                        deleted_events.insert(mapping.old);
                    }
                    events.insert(mapping.old)
                }
                FragmentArtifactMapping::Origin(mapping) => {
                    origins.insert((mapping.old_event, mapping.old_origin))
                }
                FragmentArtifactMapping::DeletedPure(mapping) => {
                    if !deleted_events.contains(&mapping.source_event) {
                        return Err(ArtifactError::OrphanDeletedPureMapping);
                    }
                    deletions.insert(mapping.source_event)
                }
                FragmentArtifactMapping::Root(mapping) => {
                    let old = old_roots.insert(mapping.old.identity);
                    let new = mapping
                        .new
                        .is_none_or(|root| new_roots.insert(root.identity));
                    old && new
                }
            };
            if !unique {
                return Err(ArtifactError::DuplicateMappingIdentity);
            }
            previous_stage = Some(stage_key(entry.position));
        }
        Ok(())
    }

    fn push(
        &mut self,
        iteration: usize,
        stage: usize,
        pass: ArtifactMappingPass,
        mapping: FragmentArtifactMapping,
    ) {
        self.entries.push(FragmentArtifactMappingEntry {
            position: ArtifactMappingPosition {
                iteration,
                stage,
                sequence: self.entries.len(),
                pass,
            },
            mapping,
        });
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FunctionArtifactMapping {
    Value(FunctionValueMapping),
    Event(FunctionEventMapping),
    Origin(FunctionOriginMapping),
    DeletedPure(FunctionDeletedPureNode),
    Root(FunctionRootMapping),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionArtifactMappingEntry {
    position: ArtifactMappingPosition,
    mapping: FunctionArtifactMapping,
}

impl FunctionArtifactMappingEntry {
    pub const fn position(&self) -> ArtifactMappingPosition {
        self.position
    }

    pub const fn mapping(&self) -> &FunctionArtifactMapping {
        &self.mapping
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunctionMappingTimeline {
    entries: Vec<FunctionArtifactMappingEntry>,
}

impl FunctionMappingTimeline {
    pub fn entries(&self) -> &[FunctionArtifactMappingEntry] {
        &self.entries
    }

    pub fn try_append(
        &mut self,
        mut later: Self,
        limits: ArtifactLimits,
    ) -> Result<(), ArtifactError> {
        self.validate(limits)?;
        later.validate(limits)?;
        let actual = mapping_units_function(&self.entries)
            .checked_add(mapping_units_function(&later.entries))
            .ok_or(ArtifactError::MappingLimit {
                actual: usize::MAX,
                limit: limits.max_mapping_entries,
            })?;
        if actual > limits.max_mapping_entries {
            return Err(ArtifactError::MappingLimit {
                actual,
                limit: limits.max_mapping_entries,
            });
        }
        rebase_function_entries(&self.entries, &mut later.entries)?;
        let mut candidate = self.clone();
        candidate.entries.append(&mut later.entries);
        candidate.validate(limits)?;
        *self = candidate;
        Ok(())
    }

    fn validate(&self, limits: ArtifactLimits) -> Result<(), ArtifactError> {
        limits.validate()?;
        let actual = mapping_units_function(&self.entries);
        if actual > limits.max_mapping_entries {
            return Err(ArtifactError::MappingLimit {
                actual,
                limit: limits.max_mapping_entries,
            });
        }
        let mut old_roots = BTreeSet::new();
        let mut new_roots = BTreeSet::new();
        let mut previous_stage = None;
        let mut values = BTreeSet::new();
        let mut events = BTreeSet::new();
        let mut deleted_events = BTreeSet::new();
        let mut origins = BTreeSet::new();
        let mut deletions = BTreeSet::new();
        for (sequence, entry) in self.entries.iter().enumerate() {
            let current = stage_key(entry.position);
            if previous_stage.is_some_and(|stage| stage != current) {
                values.clear();
                events.clear();
                deleted_events.clear();
                origins.clear();
                deletions.clear();
            }
            validate_position(sequence, entry.position, &mut previous_stage)?;
            let unique = match &entry.mapping {
                FunctionArtifactMapping::Value(mapping) => values.insert(mapping.old),
                FunctionArtifactMapping::Event(mapping) => {
                    if mapping.new.is_none() {
                        deleted_events.insert(mapping.old);
                    }
                    events.insert(mapping.old)
                }
                FunctionArtifactMapping::Origin(mapping) => {
                    origins.insert((mapping.old_event, mapping.old_origin))
                }
                FunctionArtifactMapping::DeletedPure(mapping) => {
                    if !deleted_events.contains(&mapping.source_event) {
                        return Err(ArtifactError::OrphanDeletedPureMapping);
                    }
                    deletions.insert(mapping.source_event)
                }
                FunctionArtifactMapping::Root(mapping) => {
                    let old = old_roots.insert(mapping.old.identity);
                    let new = mapping
                        .new
                        .is_none_or(|root| new_roots.insert(root.identity));
                    old && new
                }
            };
            if !unique {
                return Err(ArtifactError::DuplicateMappingIdentity);
            }
            previous_stage = Some(current);
        }
        Ok(())
    }

    fn push(
        &mut self,
        iteration: usize,
        stage: usize,
        pass: ArtifactMappingPass,
        mapping: FunctionArtifactMapping,
    ) {
        self.entries.push(FunctionArtifactMappingEntry {
            position: ArtifactMappingPosition {
                iteration,
                stage,
                sequence: self.entries.len(),
                pass,
            },
            mapping,
        });
    }
}

fn stage_key(position: ArtifactMappingPosition) -> (usize, usize, ArtifactMappingPass) {
    (position.iteration, position.stage, position.pass)
}

fn validate_position(
    sequence: usize,
    position: ArtifactMappingPosition,
    previous: &mut Option<(usize, usize, ArtifactMappingPass)>,
) -> Result<(), ArtifactError> {
    if position.sequence != sequence {
        return Err(ArtifactError::NonMonotonicMappingOrder);
    }
    if let Some((previous_iteration, previous_stage, previous_pass)) = *previous {
        if position.iteration < previous_iteration
            || position.stage < previous_stage
            || (position.stage == previous_stage && position.pass != previous_pass)
            || (position.stage > previous_stage && position.stage != previous_stage + 1)
        {
            return Err(ArtifactError::NonMonotonicMappingOrder);
        }
    } else if position.stage != 0 {
        return Err(ArtifactError::NonMonotonicMappingOrder);
    }
    Ok(())
}

fn mapping_units_fragment(entries: &[FragmentArtifactMappingEntry]) -> usize {
    entries
        .iter()
        .map(|entry| match &entry.mapping {
            FragmentArtifactMapping::DeletedPure(mapping) => 1 + mapping.source_values.len(),
            _ => 1,
        })
        .sum()
}

fn mapping_units_function(entries: &[FunctionArtifactMappingEntry]) -> usize {
    entries
        .iter()
        .map(|entry| match &entry.mapping {
            FunctionArtifactMapping::DeletedPure(mapping) => 1 + mapping.source_values.len(),
            _ => 1,
        })
        .sum()
}

fn rebase_fragment_entries(
    prefix: &[FragmentArtifactMappingEntry],
    later: &mut [FragmentArtifactMappingEntry],
) -> Result<(), ArtifactError> {
    rebase_positions(
        prefix.last().map(|entry| entry.position),
        later.iter_mut().map(|entry| &mut entry.position),
    )
}

fn rebase_function_entries(
    prefix: &[FunctionArtifactMappingEntry],
    later: &mut [FunctionArtifactMappingEntry],
) -> Result<(), ArtifactError> {
    rebase_positions(
        prefix.last().map(|entry| entry.position),
        later.iter_mut().map(|entry| &mut entry.position),
    )
}

fn rebase_positions<'a>(
    prefix: Option<ArtifactMappingPosition>,
    positions: impl Iterator<Item = &'a mut ArtifactMappingPosition>,
) -> Result<(), ArtifactError> {
    let first_sequence = prefix.map_or(0, |position| position.sequence + 1);
    let mut next_stage = prefix.map_or(0, |position| position.stage + 1);
    let minimum_iteration = prefix.map_or(0, |position| position.iteration);
    let mut previous_input_stage = None;
    let mut output_stage = next_stage;
    for (next_sequence, position) in (first_sequence..).zip(positions) {
        let input_stage = (position.iteration, position.stage, position.pass);
        if position.iteration < minimum_iteration {
            return Err(ArtifactError::NonMonotonicMappingOrder);
        }
        if previous_input_stage != Some(input_stage) {
            if previous_input_stage.is_some() {
                next_stage += 1;
            }
            output_stage = next_stage;
            previous_input_stage = Some(input_stage);
        }
        position.stage = output_stage;
        position.sequence = next_sequence;
    }
    Ok(())
}

/// One committed, adjacent-generation normalization record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormalizationRecord<M> {
    artifact_source_identity: ArtifactSourceIdentity,
    profile: NormalizationProfileIdentity,
    input_generation: NormalizationGeneration,
    result_generation: NormalizationGeneration,
    claim: BehaviorClaim,
    full_architecture_relation: BehaviorRelation,
    assumptions: Vec<NormalizationAssumption>,
    mappings: M,
}

impl<M> NormalizationRecord<M> {
    pub const fn artifact_source_identity(&self) -> &ArtifactSourceIdentity {
        &self.artifact_source_identity
    }

    pub const fn profile(&self) -> NormalizationProfileIdentity {
        self.profile
    }

    pub const fn input_generation(&self) -> NormalizationGeneration {
        self.input_generation
    }

    pub const fn result_generation(&self) -> NormalizationGeneration {
        self.result_generation
    }

    pub const fn claim(&self) -> BehaviorClaim {
        self.claim
    }

    pub const fn full_architecture_relation(&self) -> BehaviorRelation {
        self.full_architecture_relation
    }

    pub fn assumptions(&self) -> &[NormalizationAssumption] {
        &self.assumptions
    }

    pub const fn mappings(&self) -> &M {
        &self.mappings
    }

    fn validate_common(
        &self,
        expected_source: &ArtifactSourceIdentity,
        limits: ArtifactLimits,
    ) -> Result<(), ArtifactError> {
        limits.validate()?;
        if &self.artifact_source_identity != expected_source {
            return Err(ArtifactError::MalformedSourceIdentity);
        }
        if self.input_generation.next()? != self.result_generation {
            return Err(ArtifactError::NonAdjacentGenerations {
                input: self.input_generation,
                result: self.result_generation,
            });
        }
        if self.assumptions.len() > limits.max_assumptions {
            return Err(ArtifactError::AssumptionLimit {
                actual: self.assumptions.len(),
                limit: limits.max_assumptions,
            });
        }
        let unique: BTreeSet<_> = self.assumptions.iter().map(|item| item.name()).collect();
        if unique.len() != self.assumptions.len() {
            return Err(ArtifactError::DuplicateMappingIdentity);
        }
        Ok(())
    }
}

pub type FragmentNormalizationRecord = NormalizationRecord<FragmentMappingTimeline>;
pub type FunctionNormalizationRecord = NormalizationRecord<FunctionMappingTimeline>;

/// Immutable source fragment plus an independently queryable normalized view.
#[derive(Clone, Debug)]
pub struct RetainedFragmentArtifact {
    raw: Fragment,
    normalized: Option<Fragment>,
    source_identity: ArtifactSourceIdentity,
    lineage: Vec<FragmentNormalizationRecord>,
    limits: ArtifactLimits,
}

impl RetainedFragmentArtifact {
    pub fn new(raw: Fragment) -> Result<Self, ArtifactError> {
        Self::try_new(
            raw,
            ArtifactSourceIdentity::unknown(),
            ArtifactLimits::STANDARD,
        )
    }

    pub fn try_new(
        raw: Fragment,
        source_identity: ArtifactSourceIdentity,
        limits: ArtifactLimits,
    ) -> Result<Self, ArtifactError> {
        limits.validate()?;
        source_identity.validate(limits)?;
        raw.validate()?;
        Ok(Self {
            raw,
            normalized: None,
            source_identity,
            lineage: Vec::new(),
            limits,
        })
    }

    pub const fn raw(&self) -> &Fragment {
        &self.raw
    }

    pub const fn normalized(&self) -> Option<&Fragment> {
        self.normalized.as_ref()
    }

    pub fn current(&self) -> &Fragment {
        self.normalized.as_ref().unwrap_or(&self.raw)
    }

    pub const fn source_identity(&self) -> &ArtifactSourceIdentity {
        &self.source_identity
    }

    pub fn lineage(&self) -> &[FragmentNormalizationRecord] {
        &self.lineage
    }

    pub fn latest_record(&self) -> Option<&FragmentNormalizationRecord> {
        self.lineage.last()
    }

    pub const fn limits(&self) -> ArtifactLimits {
        self.limits
    }

    pub fn normalize(&mut self, profile: NormalizationProfile) -> Result<&Fragment, ArtifactError> {
        self.try_normalize_with(profile, |candidate| {
            candidate
                .optimize(OptimizeConfig::default())
                .map(|stats| stats.mappings)
                .map_err(ArtifactError::from)
        })
    }

    /// Internal normalization boundary. Keeping the transform closure
    /// crate-private prevents external callers from pairing an arbitrary
    /// semantics-changing transform with a stronger built-in behavior claim.
    pub(crate) fn try_normalize_with(
        &mut self,
        profile: NormalizationProfile,
        transform: impl FnOnce(&mut Fragment) -> Result<FragmentTransformMappings, ArtifactError>,
    ) -> Result<&Fragment, ArtifactError> {
        self.preflight(profile)?;
        let input_generation = self.lineage.last().map_or(
            NormalizationGeneration::ZERO,
            NormalizationRecord::result_generation,
        );
        let result_generation = input_generation.next()?;
        let source = self.current();
        source.validate()?;
        if source
            .incompleteness()
            .state()
            .blocks_destructive_transforms()
        {
            return Err(
                ValidationError::IncompleteFragment(source.incompleteness().state()).into(),
            );
        }
        if source.observation_set().has_bindings() {
            return Err(ValidationError::ObservationBoundFragment.into());
        }
        let source_roots = snapshot_fragment_roots(source)?;
        let mut candidate = source.clone();
        let mappings = transform(&mut candidate)?;
        candidate.validate()?;
        let result_roots = snapshot_fragment_roots(&candidate)?;
        let timeline = build_fragment_timeline(
            source,
            &candidate,
            mappings,
            source_roots,
            result_roots,
            self.limits,
        )?;
        let record = NormalizationRecord {
            artifact_source_identity: self.source_identity.clone(),
            profile: profile.identity(),
            input_generation,
            result_generation,
            claim: profile.behavior_claim(),
            full_architecture_relation: profile.full_architecture_relation(),
            assumptions: profile.assumptions().to_vec(),
            mappings: timeline,
        };
        record.validate_common(&self.source_identity, self.limits)?;
        record.mappings.validate(self.limits)?;
        self.validate_lineage_append(&record)?;

        self.normalized = Some(candidate);
        self.lineage.push(record);
        Ok(self.normalized.as_ref().expect("just committed"))
    }

    fn preflight(&self, profile: NormalizationProfile) -> Result<(), ArtifactError> {
        if self.lineage.len() >= self.limits.max_history {
            return Err(ArtifactError::HistoryLimit {
                limit: self.limits.max_history,
            });
        }
        if profile.assumptions().len() > self.limits.max_assumptions {
            return Err(ArtifactError::AssumptionLimit {
                actual: profile.assumptions().len(),
                limit: self.limits.max_assumptions,
            });
        }
        Ok(())
    }

    fn validate_lineage_append(
        &self,
        record: &FragmentNormalizationRecord,
    ) -> Result<(), ArtifactError> {
        let expected = self.lineage.last().map_or(
            NormalizationGeneration::ZERO,
            NormalizationRecord::result_generation,
        );
        if record.input_generation != expected {
            return Err(ArtifactError::NonAdjacentGenerations {
                input: record.input_generation,
                result: record.result_generation,
            });
        }
        Ok(())
    }
}

/// Immutable source function plus an independently queryable normalized view.
#[derive(Clone, Debug)]
pub struct RetainedFunctionArtifact {
    raw: Function,
    normalized: Option<Function>,
    source_identity: ArtifactSourceIdentity,
    lineage: Vec<FunctionNormalizationRecord>,
    limits: ArtifactLimits,
}

impl RetainedFunctionArtifact {
    pub fn new(raw: Function) -> Result<Self, ArtifactError> {
        Self::try_new(
            raw,
            ArtifactSourceIdentity::unknown(),
            ArtifactLimits::STANDARD,
        )
    }

    pub fn try_new(
        raw: Function,
        source_identity: ArtifactSourceIdentity,
        limits: ArtifactLimits,
    ) -> Result<Self, ArtifactError> {
        limits.validate()?;
        source_identity.validate(limits)?;
        raw.validate()?;
        Ok(Self {
            raw,
            normalized: None,
            source_identity,
            lineage: Vec::new(),
            limits,
        })
    }

    pub const fn raw(&self) -> &Function {
        &self.raw
    }

    pub const fn normalized(&self) -> Option<&Function> {
        self.normalized.as_ref()
    }

    pub fn current(&self) -> &Function {
        self.normalized.as_ref().unwrap_or(&self.raw)
    }

    pub const fn source_identity(&self) -> &ArtifactSourceIdentity {
        &self.source_identity
    }

    pub fn lineage(&self) -> &[FunctionNormalizationRecord] {
        &self.lineage
    }

    pub fn latest_record(&self) -> Option<&FunctionNormalizationRecord> {
        self.lineage.last()
    }

    pub const fn limits(&self) -> ArtifactLimits {
        self.limits
    }

    pub fn normalize(
        &mut self,
        arch: &ArchManifest,
        profile: NormalizationProfile,
    ) -> Result<&Function, ArtifactError> {
        self.try_normalize_with(profile, |candidate| {
            let config = match profile.identity().kind() {
                NormalizationProfileKind::ConservativeStrict => FunctionOptimizeConfig::strict(),
                NormalizationProfileKind::FaultBoundaryRegisterStateUnobserved => {
                    FunctionOptimizeConfig::assume_fault_boundary_register_state_unobserved()
                }
            };
            candidate
                .optimize_function(arch, &config)
                .map(|stats| stats.mappings)
                .map_err(ArtifactError::from)
        })
    }

    /// Internal normalization boundary. Public normalization must go through
    /// [`Self::normalize`], which binds each profile identity to its checked
    /// transform configuration instead of trusting an arbitrary closure.
    pub(crate) fn try_normalize_with(
        &mut self,
        profile: NormalizationProfile,
        transform: impl FnOnce(&mut Function) -> Result<FunctionTransformMappings, ArtifactError>,
    ) -> Result<&Function, ArtifactError> {
        self.preflight(profile)?;
        let input_generation = self.lineage.last().map_or(
            NormalizationGeneration::ZERO,
            NormalizationRecord::result_generation,
        );
        let result_generation = input_generation.next()?;
        let source = self.current();
        source.validate()?;
        source.ensure_destructive_transform_allowed()?;
        let source_roots = snapshot_function_roots(source)?;
        let mut candidate = source.clone();
        let mappings = transform(&mut candidate)?;
        candidate.validate()?;
        let result_roots = snapshot_function_roots(&candidate)?;
        let timeline = build_function_timeline(
            source,
            &candidate,
            mappings,
            source_roots,
            result_roots,
            self.limits,
        )?;
        let record = NormalizationRecord {
            artifact_source_identity: self.source_identity.clone(),
            profile: profile.identity(),
            input_generation,
            result_generation,
            claim: profile.behavior_claim(),
            full_architecture_relation: profile.full_architecture_relation(),
            assumptions: profile.assumptions().to_vec(),
            mappings: timeline,
        };
        record.validate_common(&self.source_identity, self.limits)?;
        record.mappings.validate(self.limits)?;
        self.validate_lineage_append(&record)?;

        self.normalized = Some(candidate);
        self.lineage.push(record);
        Ok(self.normalized.as_ref().expect("just committed"))
    }

    fn preflight(&self, profile: NormalizationProfile) -> Result<(), ArtifactError> {
        if self.lineage.len() >= self.limits.max_history {
            return Err(ArtifactError::HistoryLimit {
                limit: self.limits.max_history,
            });
        }
        if profile.assumptions().len() > self.limits.max_assumptions {
            return Err(ArtifactError::AssumptionLimit {
                actual: profile.assumptions().len(),
                limit: self.limits.max_assumptions,
            });
        }
        Ok(())
    }

    fn validate_lineage_append(
        &self,
        record: &FunctionNormalizationRecord,
    ) -> Result<(), ArtifactError> {
        let expected = self.lineage.last().map_or(
            NormalizationGeneration::ZERO,
            NormalizationRecord::result_generation,
        );
        if record.input_generation != expected {
            return Err(ArtifactError::NonAdjacentGenerations {
                input: record.input_generation,
                result: record.result_generation,
            });
        }
        Ok(())
    }
}

impl Fragment {
    pub fn into_retained_artifact(self) -> Result<RetainedFragmentArtifact, ArtifactError> {
        RetainedFragmentArtifact::new(self)
    }

    pub fn into_retained_artifact_with(
        self,
        source_identity: ArtifactSourceIdentity,
        limits: ArtifactLimits,
    ) -> Result<RetainedFragmentArtifact, ArtifactError> {
        RetainedFragmentArtifact::try_new(self, source_identity, limits)
    }
}

impl Function {
    pub fn into_retained_artifact(self) -> Result<RetainedFunctionArtifact, ArtifactError> {
        RetainedFunctionArtifact::new(self)
    }

    pub fn into_retained_artifact_with(
        self,
        source_identity: ArtifactSourceIdentity,
        limits: ArtifactLimits,
    ) -> Result<RetainedFunctionArtifact, ArtifactError> {
        RetainedFunctionArtifact::try_new(self, source_identity, limits)
    }
}

fn snapshot_fragment_roots(fragment: &Fragment) -> Result<Vec<FragmentRootRef>, ArtifactError> {
    let roots = fragment
        .control_inputs()
        .ok_or(ValidationError::UnsupportedControlEffect)?;
    let control_count = roots
        .len()
        .checked_sub(fragment.external_roots.len())
        .ok_or(ArtifactError::DuplicateMappingIdentity)?;
    Ok(roots
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let (role, ordinal) = if index < control_count {
                (ArtifactRootRole::Control, index)
            } else {
                (ArtifactRootRole::ExternalOutput, index - control_count)
            };
            FragmentRootRef {
                identity: FragmentRootIdentity { role, ordinal },
                value,
            }
        })
        .collect())
}

fn snapshot_function_roots(function: &Function) -> Result<Vec<FunctionRootRef>, ArtifactError> {
    let mut roots = Vec::new();
    for (&block, body) in function.blocks() {
        for (fragment_index, fragment) in body.fragments.iter().enumerate() {
            roots.extend(snapshot_fragment_roots(fragment)?.into_iter().map(|root| {
                FunctionRootRef {
                    identity: FunctionRootIdentity {
                        block,
                        fragment: fragment_index,
                        role: root.identity.role,
                        ordinal: root.identity.ordinal,
                    },
                    value: FunctionValueSite {
                        block,
                        fragment: fragment_index,
                        value: root.value,
                    },
                }
            }));
        }
    }
    Ok(roots)
}

fn build_fragment_timeline(
    source: &Fragment,
    _result: &Fragment,
    mappings: FragmentTransformMappings,
    source_roots: Vec<FragmentRootRef>,
    result_roots: Vec<FragmentRootRef>,
    limits: ArtifactLimits,
) -> Result<FragmentMappingTimeline, ArtifactError> {
    let value_mappings = mappings.values.clone();
    let mut timeline = FragmentMappingTimeline::default();
    for mapping in mappings.values {
        timeline.push(
            0,
            0,
            ArtifactMappingPass::FragmentTransform,
            FragmentArtifactMapping::Value(mapping),
        );
    }
    for mapping in mappings.events {
        timeline.push(
            0,
            0,
            ArtifactMappingPass::FragmentTransform,
            FragmentArtifactMapping::Event(mapping),
        );
        if mapping.new.is_none()
            && let Some(event) = source.event(mapping.old)
            && let EventOperation::Node(node) = event.operation
            && node.is_removable_pure()
        {
            timeline.push(
                0,
                0,
                ArtifactMappingPass::FragmentTransform,
                FragmentArtifactMapping::DeletedPure(FragmentDeletedPureNode {
                    source_event: mapping.old,
                    source_values: node.outputs().into_vec(),
                }),
            );
        }
    }
    for mapping in mappings.origins {
        timeline.push(
            0,
            0,
            ArtifactMappingPass::FragmentTransform,
            FragmentArtifactMapping::Origin(mapping),
        );
    }
    let root_stage = usize::from(!timeline.entries.is_empty());
    for mapping in map_fragment_roots(&source_roots, &result_roots, &value_mappings) {
        timeline.push(
            0,
            root_stage,
            ArtifactMappingPass::DerivedRoots,
            FragmentArtifactMapping::Root(mapping),
        );
    }
    timeline.validate(limits)?;
    Ok(timeline)
}

fn build_function_timeline(
    source: &Function,
    _result: &Function,
    mappings: FunctionTransformMappings,
    source_roots: Vec<FunctionRootRef>,
    result_roots: Vec<FunctionRootRef>,
    limits: ArtifactLimits,
) -> Result<FunctionMappingTimeline, ArtifactError> {
    let value_mappings = mappings.values.clone();
    if !mappings.stages.is_empty() {
        let mut previous_iteration = 0;
        for (ordinal, stage) in mappings.stages.iter().enumerate() {
            if stage.ordinal != ordinal || stage.iteration < previous_iteration {
                return Err(ArtifactError::NonMonotonicMappingOrder);
            }
            previous_iteration = stage.iteration;
        }
        let staged_values: Vec<_> = mappings
            .stages
            .iter()
            .flat_map(|stage| stage.values.iter().copied())
            .collect();
        let staged_events: Vec<_> = mappings
            .stages
            .iter()
            .flat_map(|stage| stage.events.iter().copied())
            .collect();
        let staged_origins: Vec<_> = mappings
            .stages
            .iter()
            .flat_map(|stage| stage.origins.iter().copied())
            .collect();
        if staged_values != mappings.values
            || staged_events != mappings.events
            || staged_origins != mappings.origins
        {
            return Err(ArtifactError::InconsistentFunctionMappingViews);
        }
    }

    let mut timeline = FunctionMappingTimeline::default();
    if mappings.stages.is_empty() {
        let deleted_pure = derive_function_deletions(source, &mappings.events);
        push_function_mapping_stage(
            &mut timeline,
            0,
            0,
            ArtifactMappingPass::FunctionTransform,
            &mappings.values,
            &mappings.events,
            &mappings.origins,
            &deleted_pure,
        );
    } else {
        let mut artifact_stage = 0;
        for stage in &mappings.stages {
            if stage.values.is_empty()
                && stage.events.is_empty()
                && stage.origins.is_empty()
                && stage.deleted_pure.is_empty()
            {
                continue;
            }
            push_function_mapping_stage(
                &mut timeline,
                stage.iteration,
                artifact_stage,
                ArtifactMappingPass::Function(stage.pass),
                &stage.values,
                &stage.events,
                &stage.origins,
                &stage.deleted_pure,
            );
            artifact_stage += 1;
        }
    }
    let (root_iteration, root_stage) = timeline.entries.last().map_or((0, 0), |entry| {
        (entry.position.iteration, entry.position.stage + 1)
    });
    for mapping in map_function_roots(&source_roots, &result_roots, &value_mappings) {
        timeline.push(
            root_iteration,
            root_stage,
            ArtifactMappingPass::DerivedRoots,
            FunctionArtifactMapping::Root(mapping),
        );
    }
    timeline.validate(limits)?;
    Ok(timeline)
}

#[allow(clippy::too_many_arguments)]
fn push_function_mapping_stage(
    timeline: &mut FunctionMappingTimeline,
    iteration: usize,
    stage: usize,
    pass: ArtifactMappingPass,
    values: &[FunctionValueMapping],
    events: &[FunctionEventMapping],
    origins: &[FunctionOriginMapping],
    deleted_pure: &[FunctionDeletedPureMapping],
) {
    for &mapping in values {
        timeline.push(
            iteration,
            stage,
            pass,
            FunctionArtifactMapping::Value(mapping),
        );
    }
    for &mapping in events {
        timeline.push(
            iteration,
            stage,
            pass,
            FunctionArtifactMapping::Event(mapping),
        );
    }
    for mapping in deleted_pure {
        timeline.push(
            iteration,
            stage,
            pass,
            FunctionArtifactMapping::DeletedPure(FunctionDeletedPureNode {
                source_event: mapping.source_event,
                source_values: mapping.source_values.clone(),
            }),
        );
    }
    for &mapping in origins {
        timeline.push(
            iteration,
            stage,
            pass,
            FunctionArtifactMapping::Origin(mapping),
        );
    }
}

fn derive_function_deletions(
    source: &Function,
    events: &[FunctionEventMapping],
) -> Vec<FunctionDeletedPureMapping> {
    events
        .iter()
        .filter(|mapping| mapping.new.is_none())
        .filter_map(|mapping| {
            let event = source.resolve_event(mapping.old)?;
            let EventOperation::Node(node) = event.operation else {
                return None;
            };
            node.is_removable_pure()
                .then(|| FunctionDeletedPureMapping {
                    source_event: mapping.old,
                    source_values: node
                        .outputs()
                        .into_iter()
                        .map(|value| FunctionValueSite {
                            block: mapping.old.block,
                            fragment: mapping.old.fragment,
                            value,
                        })
                        .collect(),
                })
        })
        .collect()
}

fn map_fragment_roots(
    source: &[FragmentRootRef],
    result: &[FragmentRootRef],
    mappings: &[FragmentValueMapping],
) -> Vec<FragmentRootMapping> {
    let mut used = BTreeSet::new();
    source
        .iter()
        .copied()
        .map(|old| {
            let resolved = resolve_fragment_value(old.value, mappings);
            let new = resolved.and_then(|value| {
                choose_fragment_root(old, value, result, &used).inspect(|root| {
                    used.insert(root.identity);
                })
            });
            FragmentRootMapping { old, new }
        })
        .collect()
}

fn choose_fragment_root(
    old: FragmentRootRef,
    value: ValueId,
    result: &[FragmentRootRef],
    used: &BTreeSet<FragmentRootIdentity>,
) -> Option<FragmentRootRef> {
    result
        .iter()
        .copied()
        .filter(|root| !used.contains(&root.identity) && root.value == value)
        .min_by_key(|root| {
            (
                root.identity != old.identity,
                root.identity.role != old.identity.role,
                root.identity,
            )
        })
}

fn resolve_fragment_value(value: ValueId, mappings: &[FragmentValueMapping]) -> Option<ValueId> {
    let mut current = Some(value);
    for mapping in mappings {
        if current == Some(mapping.old) {
            current = mapping.new;
        }
    }
    current
}

fn map_function_roots(
    source: &[FunctionRootRef],
    result: &[FunctionRootRef],
    mappings: &[FunctionValueMapping],
) -> Vec<FunctionRootMapping> {
    let mut used = BTreeSet::new();
    source
        .iter()
        .copied()
        .map(|old| {
            let resolved = resolve_function_value(old.value, mappings);
            let new = resolved.and_then(|value| {
                choose_function_root(old, value, result, &used).inspect(|root| {
                    used.insert(root.identity);
                })
            });
            FunctionRootMapping { old, new }
        })
        .collect()
}

fn choose_function_root(
    old: FunctionRootRef,
    value: FunctionValueSite,
    result: &[FunctionRootRef],
    used: &BTreeSet<FunctionRootIdentity>,
) -> Option<FunctionRootRef> {
    result
        .iter()
        .copied()
        .filter(|root| !used.contains(&root.identity) && root.value == value)
        .min_by_key(|root| {
            (
                root.identity != old.identity,
                root.identity.role != old.identity.role,
                root.identity,
            )
        })
}

fn resolve_function_value(
    value: FunctionValueSite,
    mappings: &[FunctionValueMapping],
) -> Option<FunctionValueSite> {
    let mut current = Some(value);
    for mapping in mappings {
        if current == Some(mapping.old) {
            current = mapping.new;
        }
    }
    current
}

#[cfg(all(test, feature = "x86", feature = "record"))]
mod tests {
    use crate::record::ActionRecorder;
    use architectura_core::{
        BehaviorRelation, BinOp, ControlEffect, IrEmitter, RegisterDesc, Target,
    };

    use super::*;
    use crate::ir::{BasicBlock, BlockId, RtlEmitter, Terminator};

    fn redundant_fragment() -> (Fragment, ValueId, ValueId, EventId) {
        let mut emitter = RtlEmitter::new();
        let input = emitter.reg(RegisterDesc::physical(0, 1, 64));
        let mask = emitter.imm(0x55, 64);
        let first = emitter.binop(BinOp::Xor, input, mask, 64);
        let second = emitter.binop(BinOp::Xor, input, mask, 64);
        let _dead = emitter.imm(0xdead, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::Jump {
            target: Target::indirect(second),
        });
        fragment.external_roots.push(second);
        let dead_event = fragment.node_id(4).unwrap();
        (fragment, first, second, dead_event)
    }

    fn replay_actions(fragment: &Fragment) -> Vec<crate::record::SemanticAction> {
        let mut recorder = ActionRecorder::new();
        fragment.replay_with_values(&mut recorder).unwrap();
        recorder.actions
    }

    #[test]
    fn raw_is_immutable_and_normalized_is_an_independent_query() {
        let (fragment, first, second, dead_event) = redundant_fragment();
        let raw_actions = replay_actions(&fragment);
        let mut artifact = fragment.into_retained_artifact().unwrap();
        artifact
            .normalize(NormalizationProfile::conservative_strict())
            .unwrap();

        assert_eq!(replay_actions(artifact.raw()), raw_actions);
        let normalized = artifact.normalized().unwrap();
        let normalized_actions = replay_actions(normalized);
        assert!(normalized_actions.len() < raw_actions.len());
        assert_eq!(artifact.current().nodes.len(), normalized.nodes.len());

        let record = artifact.latest_record().unwrap();
        assert_eq!(record.claim().relation(), BehaviorRelation::Equivalent);
        assert_eq!(record.claim().scope(), BehaviorClaimScope::FullArchitecture);
        assert_eq!(
            record.full_architecture_relation(),
            BehaviorRelation::Equivalent
        );
        assert!(record.assumptions().is_empty());

        let mappings = record.mappings().entries();
        assert!(mappings.iter().any(|entry| matches!(
            entry.mapping(),
            FragmentArtifactMapping::Value(mapping)
                if mapping.old == second && mapping.new == Some(first)
        )));
        assert!(mappings.iter().any(|entry| matches!(
            entry.mapping(),
            FragmentArtifactMapping::Event(mapping)
                if mapping.old == crate::ir::NodeId(3) && mapping.new == Some(crate::ir::NodeId(2))
        )));
        assert!(mappings.iter().any(|entry| matches!(
            entry.mapping(),
            FragmentArtifactMapping::Origin(mapping)
                if mapping.old_event == crate::ir::NodeId(3)
                    && mapping.new_event == Some(crate::ir::NodeId(2))
        )));
        assert!(mappings.iter().any(|entry| matches!(
            entry.mapping(),
            FragmentArtifactMapping::DeletedPure(mapping)
                if mapping.source_event() == dead_event
        )));
        for role in [ArtifactRootRole::Control, ArtifactRootRole::ExternalOutput] {
            assert!(mappings.iter().any(|entry| matches!(
                entry.mapping(),
                FragmentArtifactMapping::Root(mapping)
                    if mapping.old().identity().role() == role
                        && mapping.old().value() == second
                        && mapping.result().is_some_and(|root| root.value() == first)
            )));
        }
    }

    #[test]
    fn fault_relaxed_profile_names_scope_and_makes_no_full_scope_claim() {
        let mut emitter = RtlEmitter::new();
        emitter.imm(1, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let mut artifact = function.into_retained_artifact().unwrap();
        artifact
            .normalize(
                &crate::x86::X86_MANIFEST,
                NormalizationProfile::assume_fault_boundary_register_state_unobserved(),
            )
            .unwrap();
        let record = artifact.latest_record().unwrap();
        assert_eq!(record.claim().relation(), BehaviorRelation::Equivalent);
        assert_eq!(record.claim().scope(), BehaviorClaimScope::UnderAssumptions);
        assert_eq!(
            record.full_architecture_relation(),
            BehaviorRelation::Unknown
        );
        assert_eq!(record.assumptions().len(), 1);
        assert_eq!(
            record.assumptions()[0].name(),
            "fault-boundary-register-state-unobserved"
        );
    }

    #[test]
    fn invalid_candidate_and_invalid_mapping_both_roll_back() {
        let (fragment, first, _, _) = redundant_fragment();
        let raw_actions = replay_actions(&fragment);
        let mut artifact = fragment.into_retained_artifact().unwrap();
        artifact
            .normalize(NormalizationProfile::conservative_strict())
            .unwrap();
        let before_actions = replay_actions(artifact.current());
        let before_lineage = artifact.lineage().to_vec();

        let error = artifact
            .try_normalize_with(NormalizationProfile::conservative_strict(), |candidate| {
                candidate.nodes.clear();
                Ok(FragmentTransformMappings::default())
            })
            .unwrap_err();
        assert!(matches!(error, ArtifactError::InvalidFragment(_)));
        assert_eq!(artifact.lineage(), before_lineage);
        assert_eq!(replay_actions(artifact.current()), before_actions);
        assert_eq!(replay_actions(artifact.raw()), raw_actions);

        let error = artifact
            .try_normalize_with(NormalizationProfile::conservative_strict(), |_| {
                Ok(FragmentTransformMappings {
                    values: vec![
                        FragmentValueMapping {
                            old: first,
                            new: Some(first),
                        },
                        FragmentValueMapping {
                            old: first,
                            new: Some(first),
                        },
                    ],
                    ..FragmentTransformMappings::default()
                })
            })
            .unwrap_err();
        assert_eq!(error, ArtifactError::DuplicateMappingIdentity);
        assert_eq!(artifact.lineage(), before_lineage);
        assert_eq!(replay_actions(artifact.current()), before_actions);
    }

    #[test]
    fn repeated_normalization_has_adjacent_lineage_and_preserves_raw() {
        let (fragment, _, _, _) = redundant_fragment();
        let raw_actions = replay_actions(&fragment);
        let identity = ArtifactSourceIdentity::try_named(
            "test",
            "fragment-1",
            Some("r7"),
            ArtifactLimits::STANDARD,
        )
        .unwrap();
        let mut artifact = fragment
            .into_retained_artifact_with(identity.clone(), ArtifactLimits::STANDARD)
            .unwrap();
        artifact
            .normalize(NormalizationProfile::conservative_strict())
            .unwrap();
        artifact
            .normalize(NormalizationProfile::conservative_strict())
            .unwrap();

        assert_eq!(artifact.lineage().len(), 2);
        assert_eq!(
            artifact.lineage()[0].input_generation(),
            NormalizationGeneration::ZERO
        );
        assert_eq!(artifact.lineage()[0].result_generation().get(), 1);
        assert_eq!(artifact.lineage()[1].input_generation().get(), 1);
        assert_eq!(artifact.lineage()[1].result_generation().get(), 2);
        assert_eq!(artifact.lineage()[1].artifact_source_identity(), &identity);
        assert_eq!(replay_actions(artifact.raw()), raw_actions);
    }

    #[test]
    fn function_pipeline_retains_pass_chronology() {
        let mut emitter = RtlEmitter::new();
        emitter.imm(1, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let stats = function
            .clone()
            .optimize_function(&crate::x86::X86_MANIFEST, &FunctionOptimizeConfig::strict())
            .unwrap();
        assert_eq!(stats.mappings.stages.len(), 4);
        assert_eq!(
            stats
                .mappings
                .stages
                .iter()
                .map(|stage| stage.pass)
                .collect::<Vec<_>>(),
            vec![
                FunctionTransformPass::ExpressionForward,
                FunctionTransformPass::RegisterSccp,
                FunctionTransformPass::ConstantControlFlow,
                FunctionTransformPass::RegisterDce,
            ]
        );
        assert!(stats
            .mappings
            .stages
            .iter()
            .enumerate()
            .all(|(ordinal, stage)| stage.iteration == 0 && stage.ordinal == ordinal));
    }

    #[test]
    fn intermediate_pure_deletion_uses_its_prior_stage_identity() {
        let mut emitter = RtlEmitter::new();
        let old_value = emitter.imm(1, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let old_event = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: crate::ir::NodeId(0),
        };
        let intermediate_event = EventSite {
            event: crate::ir::NodeId(99),
            ..old_event
        };
        let old_value = FunctionValueSite {
            block: BlockId(0),
            fragment: 0,
            value: old_value,
        };
        let intermediate_value = FunctionValueSite {
            value: ValueId(99),
            ..old_value
        };
        let values = vec![
            FunctionValueMapping {
                old: old_value,
                new: Some(intermediate_value),
            },
            FunctionValueMapping {
                old: intermediate_value,
                new: None,
            },
        ];
        let events = vec![
            FunctionEventMapping {
                old: old_event,
                new: Some(intermediate_event),
            },
            FunctionEventMapping {
                old: intermediate_event,
                new: None,
            },
        ];
        let stages = vec![
            crate::ir::FunctionTransformStage {
                iteration: 0,
                ordinal: 0,
                pass: FunctionTransformPass::ExpressionForward,
                values: vec![values[0]],
                events: vec![events[0]],
                origins: Vec::new(),
                deleted_pure: Vec::new(),
            },
            crate::ir::FunctionTransformStage {
                iteration: 0,
                ordinal: 1,
                pass: FunctionTransformPass::RegisterDce,
                values: vec![values[1]],
                events: vec![events[1]],
                origins: Vec::new(),
                deleted_pure: vec![FunctionDeletedPureMapping {
                    source_event: intermediate_event,
                    source_values: vec![intermediate_value],
                }],
            },
        ];

        let mut artifact = function.into_retained_artifact().unwrap();
        artifact
            .try_normalize_with(NormalizationProfile::conservative_strict(), |candidate| {
                let fragment = &mut candidate.block_mut(BlockId(0)).unwrap().fragments[0];
                fragment.nodes.clear();
                fragment.node_ids.clear();
                candidate.mark_complete()?;
                Ok(FunctionTransformMappings {
                    values,
                    events,
                    origins: Vec::new(),
                    stages,
                })
            })
            .unwrap();

        let entries = artifact.latest_record().unwrap().mappings().entries();
        let deletion = entries.iter().find_map(|entry| match entry.mapping() {
            FunctionArtifactMapping::DeletedPure(mapping) => Some((entry.position(), mapping)),
            _ => None,
        });
        let (position, deletion) = deletion.expect("intermediate deletion is retained");
        assert_eq!(position.stage(), 1);
        assert_eq!(
            position.pass(),
            ArtifactMappingPass::Function(FunctionTransformPass::RegisterDce)
        );
        assert_eq!(deletion.source_event(), intermediate_event);
        assert_eq!(deletion.source_values(), &[intermediate_value]);
    }

    #[test]
    fn mapping_append_is_bounded_and_deterministically_rebased() {
        let mut first = FragmentMappingTimeline::default();
        first.push(
            0,
            0,
            ArtifactMappingPass::FragmentTransform,
            FragmentArtifactMapping::Value(FragmentValueMapping {
                old: ValueId(0),
                new: Some(ValueId(1)),
            }),
        );
        let mut second = FragmentMappingTimeline::default();
        second.push(
            0,
            0,
            ArtifactMappingPass::DerivedRoots,
            FragmentArtifactMapping::Event(FragmentEventMapping {
                old: crate::ir::NodeId(0),
                new: None,
            }),
        );
        first
            .try_append(second.clone(), ArtifactLimits::STANDARD)
            .unwrap();
        assert_eq!(first.entries()[1].position().stage(), 1);
        assert_eq!(first.entries()[1].position().sequence(), 1);

        let limits = ArtifactLimits {
            max_mapping_entries: 1,
            ..ArtifactLimits::STANDARD
        };
        let mut bounded = FragmentMappingTimeline::default();
        bounded
            .try_append(second.clone(), limits)
            .expect("one entry fits");
        assert!(matches!(
            bounded.try_append(second, limits),
            Err(ArtifactError::MappingLimit { .. })
        ));
    }

    #[test]
    fn custom_transform_cannot_bypass_incompleteness_gate() {
        let mut emitter = RtlEmitter::new();
        emitter.imm(1, 8);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.declare_incompleteness_unknown().unwrap();
        let mut artifact = fragment.into_retained_artifact().unwrap();
        let mut called = false;
        let error = artifact
            .try_normalize_with(NormalizationProfile::conservative_strict(), |_| {
                called = true;
                Ok(FragmentTransformMappings::default())
            })
            .unwrap_err();
        assert!(!called);
        assert!(matches!(
            error,
            ArtifactError::InvalidFragment(ValidationError::IncompleteFragment(_))
        ));
        assert!(artifact.normalized().is_none());
        assert!(artifact.lineage().is_empty());
    }
}
