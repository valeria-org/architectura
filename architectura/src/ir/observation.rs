use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{
    AddrSpace, ControlDestination, ControlGuard, ControlSuccessor, ControlSuccessorId,
    ControlSuccessorRole, ControlTarget, ControlTransferInner, ControlTransferKind,
    DecodeTransitionIntent, LimitExceeded, RegisterDesc, RegisterRole, ResourceKind,
    ResourceLimits, SemanticControl,
};

use crate::ir::{
    DecodeContextIdentity, EventId, ExternalOriginIdentity, Fragment, OriginId, OriginOptional,
    ValueId,
};

pub const OBSERVATION_SCHEMA_NAME: &str = "archsem.execution-observation";
pub const OBSERVATION_SCHEMA_VERSION: ObservationSchemaVersion =
    ObservationSchemaVersion { major: 1, minor: 0 };

/// Version of the owned, solver-neutral execution-observation contract.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ObservationSchemaVersion {
    pub major: u16,
    pub minor: u16,
}

impl ObservationSchemaVersion {
    pub const fn validate_supported(self) -> Result<(), ObservationError> {
        if self.major != OBSERVATION_SCHEMA_VERSION.major {
            Err(ObservationError::UnsupportedSchemaMajor {
                actual: self.major,
                supported: OBSERVATION_SCHEMA_VERSION.major,
            })
        } else if self.minor > OBSERVATION_SCHEMA_VERSION.minor {
            Err(ObservationError::UnsupportedSchemaMinor {
                actual: self.minor,
                supported: OBSERVATION_SCHEMA_VERSION.minor,
            })
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ObservationId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct StateObservationId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct MemoryObservationId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct AssumptionId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TraceOrdinal(pub u64);

/// A finite admission policy for facts, hints, bindings, and trace sequences.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ObservationLimits {
    pub max_observations: u64,
    pub max_state_values: u64,
    pub max_memory_accesses: u64,
    pub max_assumptions: u64,
    pub max_bindings: u64,
    pub max_trace_occurrences: u64,
    pub max_metadata_entries: u64,
    pub max_limbs: u64,
    pub max_payload_bytes: u64,
    pub max_string_bytes: u64,
}

impl ObservationLimits {
    pub const STANDARD: Self = Self::from_resource_limits(ResourceLimits::STANDARD);

    pub const fn from_resource_limits(limits: ResourceLimits) -> Self {
        Self {
            max_observations: limits.diagnostics,
            max_state_values: limits.identifiers,
            max_memory_accesses: limits.ir_events,
            max_assumptions: limits.diagnostics,
            max_bindings: limits.dependency_edges,
            max_trace_occurrences: limits.expansion_ops,
            max_metadata_entries: limits.identifiers,
            max_limbs: limits.permutation_elements,
            max_payload_bytes: limits.input_bytes,
            max_string_bytes: limits.string_bytes,
        }
    }
}

impl Default for ObservationLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// A wide bitvector together with the mask of bits actually observed.
///
/// Unknown value bits are canonically zero. `unknown_mask_limbs` is derived as
/// the width-limited complement of `known_mask_limbs`, so the two masks cannot
/// contradict one another.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ObservedBitVector {
    bits: u16,
    value_limbs: Vec<u64>,
    known_mask_limbs: Vec<u64>,
}

impl ObservedBitVector {
    pub fn new(
        bits: u16,
        value_limbs: Vec<u64>,
        known_mask_limbs: Vec<u64>,
    ) -> Result<Self, ObservationError> {
        let value = Self {
            bits,
            value_limbs,
            known_mask_limbs,
        };
        value.validate_shape()?;
        Ok(value)
    }

    pub fn unknown(bits: u16) -> Result<Self, ObservationError> {
        let limbs = limb_count(bits)?;
        Self::new(bits, vec![0; limbs], vec![0; limbs])
    }

    pub fn fully_known(bits: u16, value_limbs: Vec<u64>) -> Result<Self, ObservationError> {
        let limbs = limb_count(bits)?;
        let mut mask = vec![u64::MAX; limbs];
        clear_padding(&mut mask, bits);
        Self::new(bits, value_limbs, mask)
    }

    pub const fn bits(&self) -> u16 {
        self.bits
    }

    pub fn value_limbs(&self) -> &[u64] {
        &self.value_limbs
    }

    pub fn known_mask_limbs(&self) -> &[u64] {
        &self.known_mask_limbs
    }

    pub fn unknown_mask_limbs(&self) -> Vec<u64> {
        let mut unknown: Vec<_> = self.known_mask_limbs.iter().map(|mask| !mask).collect();
        clear_padding(&mut unknown, self.bits);
        unknown
    }

    pub fn is_fully_known(&self) -> bool {
        self.unknown_mask_limbs().iter().all(|limb| *limb == 0)
    }

    fn validate_shape(&self) -> Result<(), ObservationError> {
        let expected = limb_count(self.bits)?;
        if self.value_limbs.len() != expected || self.known_mask_limbs.len() != expected {
            return Err(ObservationError::BitVectorLimbCount {
                bits: self.bits,
                expected,
                values: self.value_limbs.len(),
                masks: self.known_mask_limbs.len(),
            });
        }
        if self
            .value_limbs
            .iter()
            .zip(&self.known_mask_limbs)
            .any(|(value, mask)| value & !mask != 0)
        {
            return Err(ObservationError::UnknownBitsCarryValue);
        }
        if !self.bits.is_multiple_of(64) {
            let valid = (1_u64 << (self.bits % 64)) - 1;
            if self
                .value_limbs
                .last()
                .is_some_and(|value| value & !valid != 0)
                || self
                    .known_mask_limbs
                    .last()
                    .is_some_and(|mask| mask & !valid != 0)
            {
                return Err(ObservationError::NonZeroBitVectorPadding);
            }
        }
        Ok(())
    }
}

fn limb_count(bits: u16) -> Result<usize, ObservationError> {
    if bits == 0 {
        Err(ObservationError::ZeroBitWidth)
    } else {
        Ok(usize::from(bits).div_ceil(64))
    }
}

fn clear_padding(limbs: &mut [u64], bits: u16) {
    if !bits.is_multiple_of(64)
        && let Some(last) = limbs.last_mut()
    {
        *last &= (1_u64 << (bits % 64)) - 1;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StateObservationKind {
    Register,
    Flag,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ObservationMoment {
    Before,
    After,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct StateValueObservation {
    pub id: StateObservationId,
    pub moment: ObservationMoment,
    pub kind: StateObservationKind,
    pub register: RegisterDesc,
    pub value: OriginOptional<ObservedBitVector>,
}

impl StateValueObservation {
    fn validate(&self) -> Result<(), ObservationError> {
        if self.register.bits == 0 {
            return Err(ObservationError::ZeroRegisterWidth(self.id));
        }
        match self.kind {
            StateObservationKind::Flag
                if self.register.id.role != RegisterRole::Flag || self.register.bits != 1 =>
            {
                return Err(ObservationError::InvalidFlagDescriptor(self.id));
            }
            StateObservationKind::Register if self.register.id.role == RegisterRole::Flag => {
                return Err(ObservationError::FlagDeclaredAsRegister(self.id));
            }
            StateObservationKind::Register | StateObservationKind::Flag => {}
        }
        if let OriginOptional::Known(value) = &self.value {
            value.validate_shape()?;
            if value.bits() != self.register.bits {
                return Err(ObservationError::StateWidthMismatch {
                    id: self.id,
                    register_bits: self.register.bits,
                    value_bits: value.bits(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MemoryObservationKind {
    Read,
    Write,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ObservedFetchVisibility {
    Visible,
    NotVisible,
    CollectorOpaque(u16),
}

/// One observed memory transfer. Potentially executable writes remain ordinary
/// `Write` records; `potentially_executable` and `code_epoch` are evidence only.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct MemoryObservation {
    pub id: MemoryObservationId,
    pub kind: MemoryObservationKind,
    pub space: OriginOptional<AddrSpace>,
    pub address: OriginOptional<ObservedBitVector>,
    pub size_bytes: OriginOptional<u64>,
    pub value: OriginOptional<ObservedBitVector>,
    pub potentially_executable: OriginOptional<bool>,
    pub fetch_visibility: OriginOptional<ObservedFetchVisibility>,
    pub code_epoch: OriginOptional<ExternalOriginIdentity>,
    pub timestamp: OriginOptional<ObservationTimestamp>,
}

impl MemoryObservation {
    fn validate(&self) -> Result<(), ObservationError> {
        if matches!(self.size_bytes, OriginOptional::Known(0)) {
            return Err(ObservationError::ZeroMemorySize(self.id));
        }
        if let OriginOptional::Known(address) = &self.address {
            address.validate_shape()?;
        }
        if let OriginOptional::Known(value) = &self.value {
            value.validate_shape()?;
            if let OriginOptional::Known(bytes) = self.size_bytes {
                let bits = bytes
                    .checked_mul(8)
                    .ok_or(ObservationError::MemorySizeOverflow(self.id))?;
                if u64::from(value.bits()) != bits {
                    return Err(ObservationError::MemoryValueWidthMismatch {
                        id: self.id,
                        size_bytes: bytes,
                        value_bits: value.bits(),
                    });
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ObservationTimestamp {
    pub clock: OriginOptional<ExternalOriginIdentity>,
    pub ticks: u128,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum ObservedControlKind {
    Fallthrough,
    Branch,
    Jump,
    Call,
    Return,
    Switch,
    Trap,
    ConditionalTrap,
    Stop,
    Repeat,
    LoopLatch,
    /// Execution stopped at a faulting semantic event before reaching the
    /// fragment's terminal control transfer. This is an observed outcome, not
    /// a successor synthesized into [`SemanticControl`].
    Fault,
}

/// Exact identity of the selected unified-control successor. `Case(index)` in
/// `role` retains switch-arm identity without projecting it to a boolean
/// taken/not-taken result.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ObservedControlSuccessor {
    pub id: ControlSuccessorId,
    pub role: ControlSuccessorRole,
}

/// Resolution state for control evidence. Partial and unresolved captures are
/// explicit, so a known target with an unavailable successor identity is never
/// silently presented as complete evidence.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum ControlObservationCompleteness {
    #[default]
    Unknown,
    Complete,
    Partial {
        reason: OriginOptional<String>,
    },
    Unresolved {
        reason: OriginOptional<String>,
    },
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct ControlObservation {
    pub kind: OriginOptional<ObservedControlKind>,
    pub successor: OriginOptional<ObservedControlSuccessor>,
    /// Observed value of a boolean branch/conditional-trap predicate. The
    /// selected successor role determines whether `true` or `false` is valid.
    pub predicate: OriginOptional<bool>,
    pub target: OriginOptional<u64>,
    /// Owned architectural/runtime name. It is evidence, not an injected fault.
    pub fault_or_trap: OriginOptional<String>,
    pub completeness: ControlObservationCompleteness,
}

impl ControlObservation {
    fn validate_shape(&self) -> Result<(), ObservationError> {
        if matches!(&self.fault_or_trap, OriginOptional::Known(name) if name.is_empty()) {
            return Err(ObservationError::EmptyControlFaultName);
        }
        let has_known_fact = matches!(self.kind, OriginOptional::Known(_))
            || matches!(self.successor, OriginOptional::Known(_))
            || matches!(self.predicate, OriginOptional::Known(_))
            || matches!(self.target, OriginOptional::Known(_))
            || matches!(self.fault_or_trap, OriginOptional::Known(_));

        if matches!(self.kind, OriginOptional::Known(ObservedControlKind::Fault)) {
            if let OriginOptional::Known(successor) = self.successor {
                return Err(ObservationError::FaultOutcomeSuccessorNotApplicable(
                    successor.id,
                ));
            }
            if matches!(self.predicate, OriginOptional::Known(_)) {
                return Err(ObservationError::FaultOutcomePredicateNotApplicable);
            }
            if matches!(self.target, OriginOptional::Known(_)) {
                return Err(ObservationError::FaultOutcomeTargetNotApplicable);
            }
        }

        match self.completeness {
            ControlObservationCompleteness::Unknown if has_known_fact => {
                Err(ObservationError::ControlEvidenceCompletenessRequired)
            }
            ControlObservationCompleteness::Complete
                if matches!(self.kind, OriginOptional::Known(ObservedControlKind::Fault))
                    && !matches!(self.fault_or_trap, OriginOptional::Known(_)) =>
            {
                Err(ObservationError::CompleteFaultOutcomeMissingName)
            }
            ControlObservationCompleteness::Complete
                if !matches!(self.kind, OriginOptional::Known(ObservedControlKind::Fault))
                    && !matches!(self.successor, OriginOptional::Known(_)) =>
            {
                Err(ObservationError::CompleteControlMissingSuccessor)
            }
            ControlObservationCompleteness::Unknown
            | ControlObservationCompleteness::Complete
            | ControlObservationCompleteness::Partial { .. }
            | ControlObservationCompleteness::Unresolved { .. } => Ok(()),
        }
    }

    /// Validate observed control against the fragment's unified terminal
    /// record. Unknown/explicitly absent successor identity remains admissible
    /// only as partial or unresolved evidence; a known identity must match both
    /// the stable successor ID and its exact role (including switch case index).
    pub fn validate_against<V>(
        &self,
        control: &SemanticControl<V>,
    ) -> Result<(), ObservationError> {
        self.validate_shape()?;
        if matches!(self.kind, OriginOptional::Known(ObservedControlKind::Fault)) {
            // Faults arise at semantic events before terminal control is
            // reached. Their typed outcome is intentionally validated without
            // pretending that the fragment selected a unified successor.
            return Ok(());
        }
        if let OriginOptional::Known(observed) = self.kind {
            let semantic = observed_control_kind(control.kind());
            if observed != semantic {
                return Err(ObservationError::ControlKindMismatch { observed, semantic });
            }
        }

        let OriginOptional::Known(observed_successor) = self.successor else {
            // Partial/unresolved captures deliberately retain raw predicate or
            // target evidence without guessing which semantic successor it
            // belongs to. No constraint is inferred from these fields.
            return Ok(());
        };
        let successor = match semantic_successor(control, observed_successor.id) {
            Some(successor) => successor,
            None if matches!(
                control.kind(),
                ControlTransferKind::Repeat | ControlTransferKind::LoopLatch
            ) =>
            {
                return Err(ObservationError::UnnameableControlOutcome(control.kind()))
            }
            None => {
                return Err(ObservationError::MissingControlSuccessor(
                    observed_successor.id,
                ))
            }
        };
        if successor.role() != observed_successor.role {
            return Err(ObservationError::ControlSuccessorRoleMismatch {
                id: observed_successor.id,
                observed: observed_successor.role,
                semantic: successor.role(),
            });
        }

        if let OriginOptional::Known(observed) = self.predicate {
            let expected = match successor.guard() {
                ControlGuard::When(_) => true,
                ControlGuard::Unless(_) => false,
                ControlGuard::Always
                | ControlGuard::SelectorEquals { .. }
                | ControlGuard::SelectorDefault { .. }
                | _ => {
                    return Err(ObservationError::ControlPredicateNotApplicable(
                        observed_successor.id,
                    ))
                }
            };
            if observed != expected {
                return Err(ObservationError::ControlPredicateMismatch {
                    id: observed_successor.id,
                    observed,
                    expected,
                });
            }
        }

        match successor.destination() {
            ControlDestination::Target(ControlTarget::Direct(expected)) => {
                let expected = match successor.context() {
                    architectura_core::SuccessorDecodeContext::Next(intent) => {
                        intent.normalized_direct_target(*expected).map_err(|_| {
                            ObservationError::InvalidControlTargetContext(observed_successor.id)
                        })?
                    }
                    architectura_core::SuccessorDecodeContext::Terminal
                    | architectura_core::SuccessorDecodeContext::Unresolved => *expected,
                };
                if let OriginOptional::Known(observed) = self.target
                    && observed != expected
                {
                    return Err(ObservationError::ControlTargetMismatch {
                        id: observed_successor.id,
                        observed,
                        expected,
                    });
                }
                reject_non_fault_name(self, observed_successor.id)?;
            }
            ControlDestination::Target(
                ControlTarget::NextInstruction | ControlTarget::Indirect(_),
            )
            | ControlDestination::Target(_)
            | ControlDestination::Incomplete(_) => {
                reject_non_fault_name(self, observed_successor.id)?;
            }
            ControlDestination::Trap(_) => {
                if matches!(self.target, OriginOptional::Known(_)) {
                    return Err(ObservationError::ControlTargetNotApplicable(
                        observed_successor.id,
                    ));
                }
            }
            ControlDestination::Stop(_) => {
                if matches!(self.target, OriginOptional::Known(_)) {
                    return Err(ObservationError::ControlTargetNotApplicable(
                        observed_successor.id,
                    ));
                }
                reject_non_fault_name(self, observed_successor.id)?;
            }
        }
        Ok(())
    }
}

fn reject_non_fault_name(
    observation: &ControlObservation,
    successor: ControlSuccessorId,
) -> Result<(), ObservationError> {
    if matches!(observation.fault_or_trap, OriginOptional::Known(_)) {
        Err(ObservationError::ControlFaultNotApplicable(successor))
    } else {
        Ok(())
    }
}

fn observed_control_kind(kind: ControlTransferKind) -> ObservedControlKind {
    match kind {
        ControlTransferKind::Fallthrough => ObservedControlKind::Fallthrough,
        ControlTransferKind::Jump => ObservedControlKind::Jump,
        ControlTransferKind::Branch => ObservedControlKind::Branch,
        ControlTransferKind::Switch => ObservedControlKind::Switch,
        ControlTransferKind::Call => ObservedControlKind::Call,
        ControlTransferKind::Return => ObservedControlKind::Return,
        ControlTransferKind::Trap => ObservedControlKind::Trap,
        ControlTransferKind::ConditionalTrap => ObservedControlKind::ConditionalTrap,
        ControlTransferKind::Stop => ObservedControlKind::Stop,
        ControlTransferKind::Repeat => ObservedControlKind::Repeat,
        ControlTransferKind::LoopLatch => ObservedControlKind::LoopLatch,
    }
}

fn semantic_successor<V>(
    control: &SemanticControl<V>,
    id: ControlSuccessorId,
) -> Option<&ControlSuccessor<V, ControlTarget<V>, DecodeTransitionIntent>> {
    match control.inner() {
        ControlTransferInner::Edges(edges) => edges
            .successors()
            .iter()
            .find(|successor| successor.id() == id),
        ControlTransferInner::Call(call) => (call.target().id() == id).then_some(call.target()),
        ControlTransferInner::Repeat(repeat) => (repeat.exit().id() == id).then_some(repeat.exit()),
        ControlTransferInner::LoopLatch(_) => None,
    }
}

/// One dynamic instruction occurrence's observed facts.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ExecutionObservation {
    pub pc: OriginOptional<u64>,
    pub exact_bytes: OriginOptional<Vec<u8>>,
    pub observed_bytes: OriginOptional<Vec<u8>>,
    pub code_identity: OriginOptional<ExternalOriginIdentity>,
    pub code_epoch: OriginOptional<ExternalOriginIdentity>,
    pub decode_context: OriginOptional<DecodeContextIdentity>,
    pub execution: OriginOptional<ExternalOriginIdentity>,
    pub occurrence: OriginOptional<ExternalOriginIdentity>,
    pub timestamp: OriginOptional<ObservationTimestamp>,
    pub capture_completeness: crate::ir::ObservationCompleteness,
    pub control: ControlObservation,
    state: BTreeMap<StateObservationId, StateValueObservation>,
    memory: BTreeMap<MemoryObservationId, MemoryObservation>,
    opaque_metadata: BTreeMap<String, OriginOptional<Vec<u8>>>,
}

impl Default for ExecutionObservation {
    fn default() -> Self {
        Self {
            pc: OriginOptional::Unknown,
            exact_bytes: OriginOptional::Unknown,
            observed_bytes: OriginOptional::Unknown,
            code_identity: OriginOptional::Unknown,
            code_epoch: OriginOptional::Unknown,
            decode_context: OriginOptional::Unknown,
            execution: OriginOptional::Unknown,
            occurrence: OriginOptional::Unknown,
            timestamp: OriginOptional::Unknown,
            capture_completeness: crate::ir::ObservationCompleteness::Unknown,
            control: ControlObservation::default(),
            state: BTreeMap::new(),
            memory: BTreeMap::new(),
            opaque_metadata: BTreeMap::new(),
        }
    }
}

impl ExecutionObservation {
    pub fn state_values(
        &self,
    ) -> impl ExactSizeIterator<Item = (&StateObservationId, &StateValueObservation)> {
        self.state.iter()
    }

    pub fn memory_accesses(
        &self,
    ) -> impl ExactSizeIterator<Item = (&MemoryObservationId, &MemoryObservation)> {
        self.memory.iter()
    }

    pub fn opaque_metadata(
        &self,
    ) -> impl ExactSizeIterator<Item = (&String, &OriginOptional<Vec<u8>>)> {
        self.opaque_metadata.iter()
    }

    pub fn insert_state_value(
        &mut self,
        value: StateValueObservation,
        limits: ObservationLimits,
    ) -> Result<(), ObservationError> {
        value.validate()?;
        if self.state.contains_key(&value.id) {
            return Err(ObservationError::DuplicateStateObservation(value.id));
        }
        let mut cost = ObservationCost::default();
        cost.add_observation(self);
        cost.state_values = cost.state_values.saturating_add(1);
        cost.add_bitvector_optional(&value.value);
        cost.check(limits)?;
        self.state.insert(value.id, value);
        Ok(())
    }

    pub fn insert_memory_access(
        &mut self,
        access: MemoryObservation,
        limits: ObservationLimits,
    ) -> Result<(), ObservationError> {
        access.validate()?;
        if self.memory.contains_key(&access.id) {
            return Err(ObservationError::DuplicateMemoryObservation(access.id));
        }
        let mut cost = ObservationCost::default();
        cost.add_observation(self);
        cost.memory_accesses = cost.memory_accesses.saturating_add(1);
        cost.add_bitvector_optional(&access.address);
        cost.add_bitvector_optional(&access.value);
        cost.add_external_identity(&access.code_epoch);
        cost.add_timestamp(&access.timestamp);
        cost.check(limits)?;
        self.memory.insert(access.id, access);
        Ok(())
    }

    pub fn insert_opaque_metadata(
        &mut self,
        kind: String,
        value: OriginOptional<Vec<u8>>,
        limits: ObservationLimits,
    ) -> Result<(), ObservationError> {
        if kind.is_empty() {
            return Err(ObservationError::EmptyMetadataKind);
        }
        if self.opaque_metadata.contains_key(&kind) {
            return Err(ObservationError::DuplicateMetadata(kind));
        }
        let mut cost = ObservationCost::default();
        cost.add_observation(self);
        cost.metadata_entries = cost.metadata_entries.saturating_add(1);
        cost.string_bytes = cost
            .string_bytes
            .saturating_add(u64::try_from(kind.len()).unwrap_or(u64::MAX));
        cost.payload_bytes = cost.payload_bytes.saturating_add(optional_vec_len(&value));
        cost.check(limits)?;
        self.opaque_metadata.insert(kind, value);
        Ok(())
    }

    pub fn state_value(&self, id: StateObservationId) -> Option<&StateValueObservation> {
        self.state.get(&id)
    }

    pub fn memory_access(&self, id: MemoryObservationId) -> Option<&MemoryObservation> {
        self.memory.get(&id)
    }

    fn validate(&self) -> Result<(), ObservationError> {
        self.control.validate_shape()?;
        for (&id, value) in &self.state {
            if id != value.id {
                return Err(ObservationError::MismatchedStateObservationId {
                    key: id,
                    stored: value.id,
                });
            }
            value.validate()?;
        }
        for (&id, access) in &self.memory {
            if id != access.id {
                return Err(ObservationError::MismatchedMemoryObservationId {
                    key: id,
                    stored: access.id,
                });
            }
            access.validate()?;
        }
        if self.opaque_metadata.keys().any(String::is_empty) {
            return Err(ObservationError::EmptyMetadataKind);
        }
        Ok(())
    }
}

/// Caller-supplied hypotheses are stored separately from observed facts and are
/// never applied by `archsem-ir` itself.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum AssumptionValue {
    BitVector(ObservedBitVector),
    Boolean(bool),
    Address(u64),
    Bytes(Vec<u8>),
    Identity(ExternalOriginIdentity),
    Opaque(Vec<u8>),
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ObservationAssumption {
    pub id: AssumptionId,
    pub label: String,
    pub kind: String,
    pub value: OriginOptional<AssumptionValue>,
}

impl ObservationAssumption {
    fn validate(&self) -> Result<(), ObservationError> {
        if self.label.is_empty() {
            return Err(ObservationError::EmptyAssumptionLabel(self.id));
        }
        if self.kind.is_empty() {
            return Err(ObservationError::EmptyAssumptionKind(self.id));
        }
        if let OriginOptional::Known(AssumptionValue::BitVector(value)) = &self.value {
            value.validate_shape()?;
        }
        Ok(())
    }
}

/// Caller hypotheses are a separate collection from execution evidence.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct ObservationAssumptionSet {
    entries: BTreeMap<AssumptionId, ObservationAssumption>,
}

impl ObservationAssumptionSet {
    pub fn assumptions(
        &self,
    ) -> impl ExactSizeIterator<Item = (&AssumptionId, &ObservationAssumption)> {
        self.entries.iter()
    }

    pub fn assumption(&self, id: AssumptionId) -> Option<&ObservationAssumption> {
        self.entries.get(&id)
    }

    pub fn insert(
        &mut self,
        assumption: ObservationAssumption,
        limits: ObservationLimits,
    ) -> Result<(), ObservationError> {
        assumption.validate()?;
        if self.entries.contains_key(&assumption.id) {
            return Err(ObservationError::DuplicateAssumption(assumption.id));
        }
        let mut cost = ObservationCost {
            assumptions: u64::try_from(self.entries.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1),
            ..ObservationCost::default()
        };
        for existing in self.entries.values() {
            cost.add_assumption(existing);
        }
        cost.add_assumption(&assumption);
        cost.check(limits)?;
        self.entries.insert(assumption.id, assumption);
        Ok(())
    }

    fn insert_after_bundle_preflight(&mut self, assumption: ObservationAssumption) {
        self.entries.insert(assumption.id, assumption);
    }

    fn validate_new(&self, assumption: &ObservationAssumption) -> Result<(), ObservationError> {
        assumption.validate()?;
        if self.entries.contains_key(&assumption.id) {
            return Err(ObservationError::DuplicateAssumption(assumption.id));
        }
        Ok(())
    }

    fn validate(&self, limits: ObservationLimits) -> Result<(), ObservationError> {
        let mut cost = ObservationCost {
            assumptions: u64::try_from(self.entries.len()).unwrap_or(u64::MAX),
            ..ObservationCost::default()
        };
        for assumption in self.entries.values() {
            assumption.validate()?;
            cost.add_assumption(assumption);
        }
        cost.check(limits)?;
        Ok(())
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum ObservationFactField {
    ProgramCounter,
    ExactBytes,
    ObservedBytes,
    CodeIdentity,
    CodeEpoch,
    DecodeContext,
    ExecutionIdentity,
    OccurrenceIdentity,
    Timestamp,
    CaptureCompleteness,
    StateValue(StateObservationId),
    MemorySpace(MemoryObservationId),
    MemoryAddress(MemoryObservationId),
    MemorySize(MemoryObservationId),
    MemoryValue(MemoryObservationId),
    MemoryExecutability(MemoryObservationId),
    MemoryFetchVisibility(MemoryObservationId),
    MemoryCodeEpoch(MemoryObservationId),
    MemoryTimestamp(MemoryObservationId),
    ControlKind,
    ControlSuccessor,
    ControlPredicate,
    ControlTarget,
    FaultOrTrap,
    OpaqueMetadata(String),
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ObservationBindingSource {
    Fact {
        observation: ObservationId,
        field: ObservationFactField,
    },
    Assumption(AssumptionId),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ObservationBindingSite {
    Value(ValueId),
    Event(EventId),
    Terminal,
    Origin(OriginId),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum ObservationBindingRole {
    EqualValue,
    KnownBits,
    EffectiveAddress,
    TransferSize,
    TransferValue,
    EventOccurrence,
    EventOrder,
    ControlDecision,
    ControlTarget,
    FaultOutcome,
    Timestamp,
    SourceProvenance,
    CodeIdentity,
    AssumptionHint,
    Opaque,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ObservationBinding {
    /// `EqualValue` and `KnownBits` are the only constraint-bearing roles and
    /// require sufficiently known facts. Every other role is a typed metadata
    /// association; binding an explicit `Unknown`/`None` field through one of
    /// those roles records missing evidence and asserts no value constraint.
    pub source: ObservationBindingSource,
    pub site: ObservationBindingSite,
    pub role: ObservationBindingRole,
}

/// Facts, caller hypotheses, and their explicit neutral-IR bindings.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ObservationSet {
    version: ObservationSchemaVersion,
    limits: ObservationLimits,
    observations: BTreeMap<ObservationId, ExecutionObservation>,
    assumptions: ObservationAssumptionSet,
    bindings: BTreeSet<ObservationBinding>,
}

impl Default for ObservationSet {
    fn default() -> Self {
        Self {
            version: OBSERVATION_SCHEMA_VERSION,
            limits: ObservationLimits::STANDARD,
            observations: BTreeMap::new(),
            assumptions: ObservationAssumptionSet::default(),
            bindings: BTreeSet::new(),
        }
    }
}

impl ObservationSet {
    pub fn with_limits(limits: ObservationLimits) -> Self {
        Self {
            limits,
            ..Self::default()
        }
    }

    pub fn with_version_and_limits(
        version: ObservationSchemaVersion,
        limits: ObservationLimits,
    ) -> Result<Self, ObservationError> {
        version.validate_supported()?;
        Ok(Self {
            version,
            limits,
            observations: BTreeMap::new(),
            assumptions: ObservationAssumptionSet::default(),
            bindings: BTreeSet::new(),
        })
    }

    pub const fn version(&self) -> ObservationSchemaVersion {
        self.version
    }

    pub const fn limits(&self) -> ObservationLimits {
        self.limits
    }

    pub fn has_bindings(&self) -> bool {
        !self.bindings.is_empty()
    }

    pub fn set_limits(&mut self, limits: ObservationLimits) -> Result<(), ObservationError> {
        let previous = self.limits;
        self.limits = limits;
        if let Err(error) = self.validate_limits() {
            self.limits = previous;
            return Err(error);
        }
        Ok(())
    }

    pub fn observations(
        &self,
    ) -> impl ExactSizeIterator<Item = (&ObservationId, &ExecutionObservation)> {
        self.observations.iter()
    }

    pub fn assumption_set(&self) -> &ObservationAssumptionSet {
        &self.assumptions
    }

    pub fn bindings(&self) -> impl ExactSizeIterator<Item = &ObservationBinding> {
        self.bindings.iter()
    }

    pub fn observation(&self, id: ObservationId) -> Option<&ExecutionObservation> {
        self.observations.get(&id)
    }

    pub fn assumption(&self, id: AssumptionId) -> Option<&ObservationAssumption> {
        self.assumptions.assumption(id)
    }

    pub fn bindings_for_site(
        &self,
        site: ObservationBindingSite,
    ) -> impl Iterator<Item = &ObservationBinding> {
        self.bindings
            .iter()
            .filter(move |binding| binding.site == site)
    }

    pub fn insert_observation(
        &mut self,
        id: ObservationId,
        observation: ExecutionObservation,
    ) -> Result<(), ObservationError> {
        self.version.validate_supported()?;
        observation.validate()?;
        if self.observations.contains_key(&id) {
            return Err(ObservationError::DuplicateObservation(id));
        }
        let mut cost = ObservationCost::from_set(self);
        cost.add_observation(&observation);
        cost.check(self.limits)?;
        self.observations.insert(id, observation);
        Ok(())
    }

    pub fn insert_assumption(
        &mut self,
        assumption: ObservationAssumption,
    ) -> Result<(), ObservationError> {
        self.version.validate_supported()?;
        self.assumptions.validate_new(&assumption)?;
        let mut cost = ObservationCost::from_set(self);
        cost.assumptions = cost.assumptions.saturating_add(1);
        cost.add_assumption(&assumption);
        cost.check(self.limits)?;
        self.assumptions.insert_after_bundle_preflight(assumption);
        Ok(())
    }

    pub fn bind(
        &mut self,
        fragment: &Fragment,
        binding: ObservationBinding,
    ) -> Result<bool, ObservationError> {
        self.validate_binding_source(&binding.source)?;
        self.validate_binding_source_role(&binding)?;
        validate_binding_site(fragment, binding.site, binding.role)?;
        if self.bindings.contains(&binding) {
            return Ok(false);
        }
        check_limit(
            ResourceKind::DependencyEdges,
            self.limits.max_bindings,
            u64::try_from(self.bindings.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1),
        )?;
        self.bindings.insert(binding);
        Ok(true)
    }

    pub fn validate_for_fragment(&self, fragment: &Fragment) -> Result<(), ObservationError> {
        self.version.validate_supported()?;
        for observation in self.observations.values() {
            observation.validate()?;
            observation.control.validate_against(&fragment.control)?;
        }
        self.assumptions.validate(self.limits)?;
        for binding in &self.bindings {
            self.validate_binding_source(&binding.source)?;
            self.validate_binding_source_role(binding)?;
            validate_binding_site(fragment, binding.site, binding.role)?;
        }
        self.validate_limits()
    }

    fn validate_binding_source(
        &self,
        source: &ObservationBindingSource,
    ) -> Result<(), ObservationError> {
        match source {
            ObservationBindingSource::Fact { observation, field } => {
                let observation = self
                    .observations
                    .get(observation)
                    .ok_or(ObservationError::MissingObservation(*observation))?;
                validate_fact_field(observation, field)
            }
            ObservationBindingSource::Assumption(id) => self
                .assumptions
                .assumption(*id)
                .is_some()
                .then_some(())
                .ok_or(ObservationError::MissingAssumption(*id)),
        }
    }

    fn validate_binding_source_role(
        &self,
        binding: &ObservationBinding,
    ) -> Result<(), ObservationError> {
        if let ObservationBindingSource::Fact { field, .. } = &binding.source
            && binding.role != ObservationBindingRole::AssumptionHint
            && !fact_field_allows_role(field, binding.role)
        {
            return Err(ObservationError::FactRoleMismatch {
                field: field.clone(),
                role: binding.role,
            });
        }
        match (&binding.source, binding.role) {
            (ObservationBindingSource::Assumption(_), ObservationBindingRole::AssumptionHint) => {
                Ok(())
            }
            (ObservationBindingSource::Assumption(_), role) => {
                Err(ObservationError::AssumptionRoleRequired { role })
            }
            (ObservationBindingSource::Fact { .. }, ObservationBindingRole::AssumptionHint) => {
                Err(ObservationError::FactCannotBindAsAssumption)
            }
            (
                ObservationBindingSource::Fact {
                    observation: observation_id,
                    field,
                },
                role @ (ObservationBindingRole::EqualValue | ObservationBindingRole::KnownBits),
            ) => {
                let observation = self
                    .observations
                    .get(observation_id)
                    .ok_or(ObservationError::MissingObservation(*observation_id))?;
                let strength = assertion_strength(observation, field);
                let allowed = match role {
                    ObservationBindingRole::EqualValue => strength == AssertionStrength::Complete,
                    ObservationBindingRole::KnownBits => {
                        matches!(
                            strength,
                            AssertionStrength::Partial | AssertionStrength::Complete
                        )
                    }
                    _ => unreachable!("role was narrowed above"),
                };
                if allowed {
                    Ok(())
                } else {
                    Err(ObservationError::FactCannotAssert {
                        observation: *observation_id,
                        field: field.clone(),
                        role,
                    })
                }
            }
            (ObservationBindingSource::Fact { .. }, _) => Ok(()),
        }
    }

    fn validate_limits(&self) -> Result<(), ObservationError> {
        let cost = ObservationCost::from_set(self);
        cost.check(self.limits)
    }
}

fn fact_field_allows_role(field: &ObservationFactField, role: ObservationBindingRole) -> bool {
    match field {
        ObservationFactField::ProgramCounter => matches!(
            role,
            ObservationBindingRole::EqualValue
                | ObservationBindingRole::ControlTarget
                | ObservationBindingRole::SourceProvenance
        ),
        ObservationFactField::ExactBytes | ObservationFactField::ObservedBytes => matches!(
            role,
            ObservationBindingRole::SourceProvenance
                | ObservationBindingRole::CodeIdentity
                | ObservationBindingRole::Opaque
        ),
        ObservationFactField::CodeIdentity
        | ObservationFactField::CodeEpoch
        | ObservationFactField::DecodeContext => matches!(
            role,
            ObservationBindingRole::SourceProvenance
                | ObservationBindingRole::CodeIdentity
                | ObservationBindingRole::Opaque
        ),
        ObservationFactField::ExecutionIdentity | ObservationFactField::OccurrenceIdentity => {
            matches!(
                role,
                ObservationBindingRole::EventOccurrence
                    | ObservationBindingRole::SourceProvenance
                    | ObservationBindingRole::Opaque
            )
        }
        ObservationFactField::Timestamp | ObservationFactField::MemoryTimestamp(_) => matches!(
            role,
            ObservationBindingRole::Timestamp
                | ObservationBindingRole::EventOrder
                | ObservationBindingRole::Opaque
        ),
        ObservationFactField::CaptureCompleteness => matches!(
            role,
            ObservationBindingRole::SourceProvenance | ObservationBindingRole::Opaque
        ),
        ObservationFactField::StateValue(_) => matches!(
            role,
            ObservationBindingRole::EqualValue | ObservationBindingRole::KnownBits
        ),
        ObservationFactField::MemorySpace(_) => matches!(
            role,
            ObservationBindingRole::SourceProvenance | ObservationBindingRole::Opaque
        ),
        ObservationFactField::MemoryAddress(_) => matches!(
            role,
            ObservationBindingRole::EqualValue
                | ObservationBindingRole::KnownBits
                | ObservationBindingRole::EffectiveAddress
        ),
        ObservationFactField::MemorySize(_) => {
            matches!(role, ObservationBindingRole::TransferSize)
        }
        ObservationFactField::MemoryValue(_) => matches!(
            role,
            ObservationBindingRole::EqualValue
                | ObservationBindingRole::KnownBits
                | ObservationBindingRole::TransferValue
        ),
        ObservationFactField::MemoryExecutability(_)
        | ObservationFactField::MemoryFetchVisibility(_)
        | ObservationFactField::MemoryCodeEpoch(_) => matches!(
            role,
            ObservationBindingRole::SourceProvenance
                | ObservationBindingRole::CodeIdentity
                | ObservationBindingRole::Opaque
        ),
        ObservationFactField::ControlKind => matches!(
            role,
            ObservationBindingRole::SourceProvenance | ObservationBindingRole::Opaque
        ),
        ObservationFactField::ControlSuccessor => matches!(
            role,
            ObservationBindingRole::ControlDecision
                | ObservationBindingRole::SourceProvenance
                | ObservationBindingRole::Opaque
        ),
        ObservationFactField::ControlPredicate => matches!(
            role,
            ObservationBindingRole::EqualValue | ObservationBindingRole::ControlDecision
        ),
        ObservationFactField::ControlTarget => matches!(
            role,
            ObservationBindingRole::EqualValue | ObservationBindingRole::ControlTarget
        ),
        ObservationFactField::FaultOrTrap => {
            matches!(role, ObservationBindingRole::FaultOutcome)
        }
        ObservationFactField::OpaqueMetadata(_) => matches!(
            role,
            ObservationBindingRole::SourceProvenance | ObservationBindingRole::Opaque
        ),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AssertionStrength {
    None,
    Partial,
    Complete,
}

fn optional_strength<T>(value: &OriginOptional<T>) -> AssertionStrength {
    match value {
        OriginOptional::Known(_) => AssertionStrength::Complete,
        OriginOptional::Unknown | OriginOptional::None => AssertionStrength::None,
    }
}

fn bitvector_strength(value: &OriginOptional<ObservedBitVector>) -> AssertionStrength {
    match value {
        OriginOptional::Known(value) if value.is_fully_known() => AssertionStrength::Complete,
        OriginOptional::Known(value) if value.known_mask_limbs().iter().any(|mask| *mask != 0) => {
            AssertionStrength::Partial
        }
        OriginOptional::Known(_) | OriginOptional::Unknown | OriginOptional::None => {
            AssertionStrength::None
        }
    }
}

fn assertion_strength(
    observation: &ExecutionObservation,
    field: &ObservationFactField,
) -> AssertionStrength {
    match field {
        ObservationFactField::ProgramCounter => optional_strength(&observation.pc),
        ObservationFactField::ExactBytes => optional_strength(&observation.exact_bytes),
        ObservationFactField::ObservedBytes => optional_strength(&observation.observed_bytes),
        ObservationFactField::CodeIdentity => optional_strength(&observation.code_identity),
        ObservationFactField::CodeEpoch => optional_strength(&observation.code_epoch),
        ObservationFactField::DecodeContext => optional_strength(&observation.decode_context),
        ObservationFactField::ExecutionIdentity => optional_strength(&observation.execution),
        ObservationFactField::OccurrenceIdentity => optional_strength(&observation.occurrence),
        ObservationFactField::Timestamp => optional_strength(&observation.timestamp),
        ObservationFactField::CaptureCompleteness => match observation.capture_completeness {
            crate::ir::ObservationCompleteness::Complete => AssertionStrength::Complete,
            crate::ir::ObservationCompleteness::Partial { .. } => AssertionStrength::Partial,
            crate::ir::ObservationCompleteness::Unknown => AssertionStrength::None,
        },
        ObservationFactField::StateValue(id) => observation
            .state_value(*id)
            .map_or(AssertionStrength::None, |value| {
                bitvector_strength(&value.value)
            }),
        ObservationFactField::MemorySpace(id) => observation
            .memory_access(*id)
            .map_or(AssertionStrength::None, |memory| {
                optional_strength(&memory.space)
            }),
        ObservationFactField::MemoryAddress(id) => observation
            .memory_access(*id)
            .map_or(AssertionStrength::None, |memory| {
                bitvector_strength(&memory.address)
            }),
        ObservationFactField::MemorySize(id) => observation
            .memory_access(*id)
            .map_or(AssertionStrength::None, |memory| {
                optional_strength(&memory.size_bytes)
            }),
        ObservationFactField::MemoryValue(id) => observation
            .memory_access(*id)
            .map_or(AssertionStrength::None, |memory| {
                bitvector_strength(&memory.value)
            }),
        ObservationFactField::MemoryExecutability(id) => observation
            .memory_access(*id)
            .map_or(AssertionStrength::None, |memory| {
                optional_strength(&memory.potentially_executable)
            }),
        ObservationFactField::MemoryFetchVisibility(id) => observation
            .memory_access(*id)
            .map_or(AssertionStrength::None, |memory| {
                optional_strength(&memory.fetch_visibility)
            }),
        ObservationFactField::MemoryCodeEpoch(id) => observation
            .memory_access(*id)
            .map_or(AssertionStrength::None, |memory| {
                optional_strength(&memory.code_epoch)
            }),
        ObservationFactField::MemoryTimestamp(id) => observation
            .memory_access(*id)
            .map_or(AssertionStrength::None, |memory| {
                optional_strength(&memory.timestamp)
            }),
        ObservationFactField::ControlKind => optional_strength(&observation.control.kind),
        ObservationFactField::ControlSuccessor => optional_strength(&observation.control.successor),
        ObservationFactField::ControlPredicate => optional_strength(&observation.control.predicate),
        ObservationFactField::ControlTarget => optional_strength(&observation.control.target),
        ObservationFactField::FaultOrTrap => optional_strength(&observation.control.fault_or_trap),
        ObservationFactField::OpaqueMetadata(kind) => observation
            .opaque_metadata
            .get(kind)
            .map_or(AssertionStrength::None, optional_strength),
    }
}

impl Fragment {
    pub fn observation_set(&self) -> &ObservationSet {
        &self.observations
    }

    pub fn set_observation_limits(
        &mut self,
        limits: ObservationLimits,
    ) -> Result<(), ObservationError> {
        self.observations.set_limits(limits)
    }

    pub fn replace_observation_set(
        &mut self,
        observations: ObservationSet,
    ) -> Result<(), ObservationError> {
        observations.validate_for_fragment(self)?;
        self.observations = observations;
        Ok(())
    }

    pub fn insert_observation(
        &mut self,
        id: ObservationId,
        observation: ExecutionObservation,
    ) -> Result<(), ObservationError> {
        observation.control.validate_against(&self.control)?;
        self.observations.insert_observation(id, observation)
    }

    pub fn insert_observation_assumption(
        &mut self,
        assumption: ObservationAssumption,
    ) -> Result<(), ObservationError> {
        self.observations.insert_assumption(assumption)
    }

    pub fn bind_observation(
        &mut self,
        binding: ObservationBinding,
    ) -> Result<bool, ObservationError> {
        let mut observations = std::mem::take(&mut self.observations);
        let result = observations.bind(self, binding);
        self.observations = observations;
        result
    }
}

fn validate_fact_field(
    observation: &ExecutionObservation,
    field: &ObservationFactField,
) -> Result<(), ObservationError> {
    match field {
        ObservationFactField::StateValue(id) if observation.state_value(*id).is_none() => {
            Err(ObservationError::MissingStateObservation(*id))
        }
        ObservationFactField::MemorySpace(id)
        | ObservationFactField::MemoryAddress(id)
        | ObservationFactField::MemorySize(id)
        | ObservationFactField::MemoryValue(id)
        | ObservationFactField::MemoryExecutability(id)
        | ObservationFactField::MemoryFetchVisibility(id)
        | ObservationFactField::MemoryCodeEpoch(id)
        | ObservationFactField::MemoryTimestamp(id)
            if observation.memory_access(*id).is_none() =>
        {
            Err(ObservationError::MissingMemoryObservation(*id))
        }
        ObservationFactField::OpaqueMetadata(kind)
            if !observation.opaque_metadata.contains_key(kind) =>
        {
            Err(ObservationError::MissingMetadata(kind.clone()))
        }
        ObservationFactField::ProgramCounter
        | ObservationFactField::ExactBytes
        | ObservationFactField::ObservedBytes
        | ObservationFactField::CodeIdentity
        | ObservationFactField::CodeEpoch
        | ObservationFactField::DecodeContext
        | ObservationFactField::ExecutionIdentity
        | ObservationFactField::OccurrenceIdentity
        | ObservationFactField::Timestamp
        | ObservationFactField::CaptureCompleteness
        | ObservationFactField::StateValue(_)
        | ObservationFactField::MemorySpace(_)
        | ObservationFactField::MemoryAddress(_)
        | ObservationFactField::MemorySize(_)
        | ObservationFactField::MemoryValue(_)
        | ObservationFactField::MemoryExecutability(_)
        | ObservationFactField::MemoryFetchVisibility(_)
        | ObservationFactField::MemoryCodeEpoch(_)
        | ObservationFactField::MemoryTimestamp(_)
        | ObservationFactField::ControlKind
        | ObservationFactField::ControlSuccessor
        | ObservationFactField::ControlPredicate
        | ObservationFactField::ControlTarget
        | ObservationFactField::FaultOrTrap
        | ObservationFactField::OpaqueMetadata(_) => Ok(()),
    }
}

fn validate_binding_site(
    fragment: &Fragment,
    site: ObservationBindingSite,
    role: ObservationBindingRole,
) -> Result<(), ObservationError> {
    let valid_role = match site {
        ObservationBindingSite::Value(value) => {
            if fragment.bits(value).is_none() {
                return Err(ObservationError::MissingBoundValue(value));
            }
            matches!(
                role,
                ObservationBindingRole::EqualValue
                    | ObservationBindingRole::KnownBits
                    | ObservationBindingRole::EffectiveAddress
                    | ObservationBindingRole::TransferSize
                    | ObservationBindingRole::TransferValue
                    | ObservationBindingRole::ControlDecision
                    | ObservationBindingRole::ControlTarget
                    | ObservationBindingRole::AssumptionHint
                    | ObservationBindingRole::Opaque
            )
        }
        ObservationBindingSite::Event(event) => {
            if event == EventId::TERMINAL {
                return Err(ObservationError::TerminalMustUseTerminalSite);
            }
            if fragment.event(event).is_none() {
                return Err(ObservationError::MissingBoundEvent(event));
            }
            matches!(
                role,
                ObservationBindingRole::EffectiveAddress
                    | ObservationBindingRole::TransferSize
                    | ObservationBindingRole::TransferValue
                    | ObservationBindingRole::EventOccurrence
                    | ObservationBindingRole::EventOrder
                    | ObservationBindingRole::FaultOutcome
                    | ObservationBindingRole::Timestamp
                    | ObservationBindingRole::AssumptionHint
                    | ObservationBindingRole::Opaque
            )
        }
        ObservationBindingSite::Terminal => matches!(
            role,
            ObservationBindingRole::EventOccurrence
                | ObservationBindingRole::EventOrder
                | ObservationBindingRole::ControlDecision
                | ObservationBindingRole::ControlTarget
                | ObservationBindingRole::FaultOutcome
                | ObservationBindingRole::Timestamp
                | ObservationBindingRole::AssumptionHint
                | ObservationBindingRole::Opaque
        ),
        ObservationBindingSite::Origin(origin) => {
            if fragment.origin_graph().node(origin).is_none() {
                return Err(ObservationError::MissingBoundOrigin(origin));
            }
            matches!(
                role,
                ObservationBindingRole::EventOccurrence
                    | ObservationBindingRole::Timestamp
                    | ObservationBindingRole::SourceProvenance
                    | ObservationBindingRole::CodeIdentity
                    | ObservationBindingRole::AssumptionHint
                    | ObservationBindingRole::Opaque
            )
        }
    };
    if valid_role {
        Ok(())
    } else {
        Err(ObservationError::BindingRoleSiteMismatch { site, role })
    }
}

/// One item in an imported trace, retaining input order independently from PC.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TraceOccurrence {
    pub ordinal: TraceOrdinal,
    pub observation: ExecutionObservation,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TraceSequence {
    version: ObservationSchemaVersion,
    limits: ObservationLimits,
    occurrences: Vec<TraceOccurrence>,
}

impl TraceSequence {
    pub fn try_import(
        version: ObservationSchemaVersion,
        limits: ObservationLimits,
        observations: impl IntoIterator<Item = ExecutionObservation>,
    ) -> Result<Self, ObservationError> {
        version.validate_supported()?;
        let mut occurrences = Vec::new();
        let mut aggregate = ObservationCost::default();
        for observation in observations {
            observation.validate()?;
            let actual = u64::try_from(occurrences.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1);
            check_limit(
                ResourceKind::ExpansionOps,
                limits.max_trace_occurrences,
                actual,
            )?;
            aggregate.add_observation(&observation);
            // `max_observations` bounds a Fragment's bound set. Dynamic trace
            // length has its own independently selected occurrence limit.
            aggregate.observations = 0;
            aggregate.trace_occurrences = actual;
            aggregate.check(limits)?;
            let ordinal = TraceOrdinal(
                u64::try_from(occurrences.len()).map_err(|_| ObservationError::TraceOverflow)?,
            );
            occurrences.push(TraceOccurrence {
                ordinal,
                observation,
            });
        }
        Ok(Self {
            version,
            limits,
            occurrences,
        })
    }

    pub const fn version(&self) -> ObservationSchemaVersion {
        self.version
    }

    pub const fn limits(&self) -> ObservationLimits {
        self.limits
    }

    pub fn occurrences(&self) -> impl ExactSizeIterator<Item = &TraceOccurrence> {
        self.occurrences.iter()
    }

    pub fn occurrence(&self, ordinal: TraceOrdinal) -> Option<&TraceOccurrence> {
        usize::try_from(ordinal.0)
            .ok()
            .and_then(|index| self.occurrences.get(index))
    }
}

#[derive(Clone, Copy, Default)]
struct ObservationCost {
    observations: u64,
    state_values: u64,
    memory_accesses: u64,
    assumptions: u64,
    bindings: u64,
    trace_occurrences: u64,
    metadata_entries: u64,
    limbs: u64,
    payload_bytes: u64,
    string_bytes: u64,
}

impl ObservationCost {
    fn from_set(set: &ObservationSet) -> Self {
        let mut cost = Self {
            assumptions: u64::try_from(set.assumptions.entries.len()).unwrap_or(u64::MAX),
            bindings: u64::try_from(set.bindings.len()).unwrap_or(u64::MAX),
            ..Self::default()
        };
        for observation in set.observations.values() {
            cost.add_observation(observation);
        }
        for assumption in set.assumptions.entries.values() {
            cost.add_assumption(assumption);
        }
        for binding in &set.bindings {
            if let ObservationBindingSource::Fact {
                field: ObservationFactField::OpaqueMetadata(kind),
                ..
            } = &binding.source
            {
                cost.string_bytes = cost
                    .string_bytes
                    .saturating_add(u64::try_from(kind.len()).unwrap_or(u64::MAX));
            }
        }
        cost
    }

    fn add_observation(&mut self, observation: &ExecutionObservation) {
        self.observations = self.observations.saturating_add(1);
        self.state_values = self
            .state_values
            .saturating_add(u64::try_from(observation.state.len()).unwrap_or(u64::MAX));
        self.memory_accesses = self
            .memory_accesses
            .saturating_add(u64::try_from(observation.memory.len()).unwrap_or(u64::MAX));
        self.metadata_entries = self
            .metadata_entries
            .saturating_add(u64::try_from(observation.opaque_metadata.len()).unwrap_or(u64::MAX));
        self.payload_bytes = self
            .payload_bytes
            .saturating_add(optional_vec_len(&observation.exact_bytes))
            .saturating_add(optional_vec_len(&observation.observed_bytes));
        self.add_external_identity(&observation.code_identity);
        self.add_external_identity(&observation.code_epoch);
        self.add_decode_identity(&observation.decode_context);
        self.add_external_identity(&observation.execution);
        self.add_external_identity(&observation.occurrence);
        self.add_timestamp(&observation.timestamp);
        if let OriginOptional::Known(name) = &observation.control.fault_or_trap {
            self.string_bytes = self
                .string_bytes
                .saturating_add(u64::try_from(name.len()).unwrap_or(u64::MAX));
        }
        if let crate::ir::ObservationCompleteness::Partial {
            reason: OriginOptional::Known(reason),
        } = &observation.capture_completeness
        {
            self.string_bytes = self
                .string_bytes
                .saturating_add(u64::try_from(reason.len()).unwrap_or(u64::MAX));
        }
        if let ControlObservationCompleteness::Partial {
            reason: OriginOptional::Known(reason),
        }
        | ControlObservationCompleteness::Unresolved {
            reason: OriginOptional::Known(reason),
        } = &observation.control.completeness
        {
            self.string_bytes = self
                .string_bytes
                .saturating_add(u64::try_from(reason.len()).unwrap_or(u64::MAX));
        }
        for state in observation.state.values() {
            self.add_bitvector_optional(&state.value);
        }
        for memory in observation.memory.values() {
            self.add_bitvector_optional(&memory.address);
            self.add_bitvector_optional(&memory.value);
            self.add_external_identity(&memory.code_epoch);
            self.add_timestamp(&memory.timestamp);
        }
        for (kind, value) in &observation.opaque_metadata {
            self.string_bytes = self
                .string_bytes
                .saturating_add(u64::try_from(kind.len()).unwrap_or(u64::MAX));
            self.payload_bytes = self.payload_bytes.saturating_add(optional_vec_len(value));
        }
    }

    fn add_assumption(&mut self, assumption: &ObservationAssumption) {
        self.string_bytes = self
            .string_bytes
            .saturating_add(u64::try_from(assumption.label.len()).unwrap_or(u64::MAX))
            .saturating_add(u64::try_from(assumption.kind.len()).unwrap_or(u64::MAX));
        if let OriginOptional::Known(value) = &assumption.value {
            match value {
                AssumptionValue::BitVector(value) => self.add_bitvector(value),
                AssumptionValue::Bytes(value) | AssumptionValue::Opaque(value) => {
                    self.payload_bytes = self
                        .payload_bytes
                        .saturating_add(u64::try_from(value.len()).unwrap_or(u64::MAX));
                }
                AssumptionValue::Identity(identity) => self.add_identity(identity),
                AssumptionValue::Boolean(_) | AssumptionValue::Address(_) => {}
            }
        }
    }

    fn add_bitvector_optional(&mut self, value: &OriginOptional<ObservedBitVector>) {
        if let OriginOptional::Known(value) = value {
            self.add_bitvector(value);
        }
    }

    fn add_bitvector(&mut self, value: &ObservedBitVector) {
        let count = u64::try_from(value.value_limbs.len()).unwrap_or(u64::MAX);
        self.limbs = self.limbs.saturating_add(count.saturating_mul(2));
        self.payload_bytes = self.payload_bytes.saturating_add(count.saturating_mul(16));
    }

    fn add_external_identity(&mut self, identity: &OriginOptional<ExternalOriginIdentity>) {
        if let OriginOptional::Known(identity) = identity {
            self.add_identity(identity);
        }
    }

    fn add_identity(&mut self, identity: &ExternalOriginIdentity) {
        match identity {
            ExternalOriginIdentity::Typed { kind, value } => {
                self.string_bytes = self
                    .string_bytes
                    .saturating_add(u64::try_from(kind.len()).unwrap_or(u64::MAX));
                self.payload_bytes = self
                    .payload_bytes
                    .saturating_add(u64::try_from(value.len()).unwrap_or(u64::MAX));
            }
            ExternalOriginIdentity::Opaque(value) => {
                self.payload_bytes = self
                    .payload_bytes
                    .saturating_add(u64::try_from(value.len()).unwrap_or(u64::MAX));
            }
        }
    }

    fn add_decode_identity(&mut self, identity: &OriginOptional<DecodeContextIdentity>) {
        if let OriginOptional::Known(identity) = identity {
            self.string_bytes = self.string_bytes.saturating_add(
                u64::try_from(identity.architecture_state().kind().len()).unwrap_or(u64::MAX),
            );
            self.payload_bytes = self
                .payload_bytes
                .saturating_add(
                    u64::try_from(identity.architecture_state().value().len()).unwrap_or(u64::MAX),
                )
                .saturating_add(
                    u64::try_from(identity.enabled_features().as_slice().len())
                        .unwrap_or(u64::MAX)
                        .saturating_mul(2),
                )
                .saturating_add(9);
        }
    }

    fn add_timestamp(&mut self, timestamp: &OriginOptional<ObservationTimestamp>) {
        if let OriginOptional::Known(timestamp) = timestamp {
            self.add_external_identity(&timestamp.clock);
        }
    }

    fn check(self, limits: ObservationLimits) -> Result<(), ObservationError> {
        for (resource, limit, actual) in [
            (
                ResourceKind::Diagnostics,
                limits.max_observations,
                self.observations,
            ),
            (
                ResourceKind::Identifiers,
                limits.max_state_values,
                self.state_values,
            ),
            (
                ResourceKind::IrEvents,
                limits.max_memory_accesses,
                self.memory_accesses,
            ),
            (
                ResourceKind::Diagnostics,
                limits.max_assumptions,
                self.assumptions,
            ),
            (
                ResourceKind::DependencyEdges,
                limits.max_bindings,
                self.bindings,
            ),
            (
                ResourceKind::ExpansionOps,
                limits.max_trace_occurrences,
                self.trace_occurrences,
            ),
            (
                ResourceKind::Identifiers,
                limits.max_metadata_entries,
                self.metadata_entries,
            ),
            (
                ResourceKind::PermutationElements,
                limits.max_limbs,
                self.limbs,
            ),
            (
                ResourceKind::InputBytes,
                limits.max_payload_bytes,
                self.payload_bytes,
            ),
            (
                ResourceKind::StringBytes,
                limits.max_string_bytes,
                self.string_bytes,
            ),
        ] {
            check_limit(resource, limit, actual)?;
        }
        Ok(())
    }
}

fn optional_vec_len(value: &OriginOptional<Vec<u8>>) -> u64 {
    match value {
        OriginOptional::Known(value) => u64::try_from(value.len()).unwrap_or(u64::MAX),
        OriginOptional::Unknown | OriginOptional::None => 0,
    }
}

fn check_limit(resource: ResourceKind, limit: u64, actual: u64) -> Result<(), ObservationError> {
    if actual <= limit {
        Ok(())
    } else {
        Err(ObservationError::LimitExceeded(LimitExceeded::new(
            resource, limit, actual,
        )))
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum ObservationError {
    UnsupportedSchemaMajor {
        actual: u16,
        supported: u16,
    },
    UnsupportedSchemaMinor {
        actual: u16,
        supported: u16,
    },
    ZeroBitWidth,
    BitVectorLimbCount {
        bits: u16,
        expected: usize,
        values: usize,
        masks: usize,
    },
    UnknownBitsCarryValue,
    NonZeroBitVectorPadding,
    ZeroRegisterWidth(StateObservationId),
    InvalidFlagDescriptor(StateObservationId),
    FlagDeclaredAsRegister(StateObservationId),
    StateWidthMismatch {
        id: StateObservationId,
        register_bits: u16,
        value_bits: u16,
    },
    DuplicateStateObservation(StateObservationId),
    MismatchedStateObservationId {
        key: StateObservationId,
        stored: StateObservationId,
    },
    ZeroMemorySize(MemoryObservationId),
    MemorySizeOverflow(MemoryObservationId),
    MemoryValueWidthMismatch {
        id: MemoryObservationId,
        size_bytes: u64,
        value_bits: u16,
    },
    DuplicateMemoryObservation(MemoryObservationId),
    MismatchedMemoryObservationId {
        key: MemoryObservationId,
        stored: MemoryObservationId,
    },
    EmptyMetadataKind,
    DuplicateMetadata(String),
    EmptyAssumptionLabel(AssumptionId),
    EmptyAssumptionKind(AssumptionId),
    DuplicateObservation(ObservationId),
    DuplicateAssumption(AssumptionId),
    ControlEvidenceCompletenessRequired,
    CompleteControlMissingSuccessor,
    CompleteFaultOutcomeMissingName,
    EmptyControlFaultName,
    ControlKindMismatch {
        observed: ObservedControlKind,
        semantic: ObservedControlKind,
    },
    MissingControlSuccessor(ControlSuccessorId),
    UnnameableControlOutcome(ControlTransferKind),
    ControlSuccessorRoleMismatch {
        id: ControlSuccessorId,
        observed: ControlSuccessorRole,
        semantic: ControlSuccessorRole,
    },
    ControlPredicateNotApplicable(ControlSuccessorId),
    ControlPredicateMismatch {
        id: ControlSuccessorId,
        observed: bool,
        expected: bool,
    },
    ControlTargetNotApplicable(ControlSuccessorId),
    ControlTargetMismatch {
        id: ControlSuccessorId,
        observed: u64,
        expected: u64,
    },
    InvalidControlTargetContext(ControlSuccessorId),
    ControlFaultNotApplicable(ControlSuccessorId),
    FaultOutcomeSuccessorNotApplicable(ControlSuccessorId),
    FaultOutcomePredicateNotApplicable,
    FaultOutcomeTargetNotApplicable,
    MissingObservation(ObservationId),
    MissingAssumption(AssumptionId),
    MissingStateObservation(StateObservationId),
    MissingMemoryObservation(MemoryObservationId),
    MissingMetadata(String),
    MissingBoundValue(ValueId),
    MissingBoundEvent(EventId),
    MissingBoundOrigin(OriginId),
    TerminalMustUseTerminalSite,
    BindingRoleSiteMismatch {
        site: ObservationBindingSite,
        role: ObservationBindingRole,
    },
    AssumptionRoleRequired {
        role: ObservationBindingRole,
    },
    FactCannotBindAsAssumption,
    FactRoleMismatch {
        field: ObservationFactField,
        role: ObservationBindingRole,
    },
    FactCannotAssert {
        observation: ObservationId,
        field: ObservationFactField,
        role: ObservationBindingRole,
    },
    TraceOverflow,
    LimitExceeded(LimitExceeded),
}

impl fmt::Display for ObservationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ObservationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(all(test, feature = "record"))]
mod tests {
    use crate::record::ActionRecorder;
    use architectura_core::{
        ControlCaseConstant, ControlDelayPlan, ControlEffect, ControlSchedule, ControlTarget,
        ControlTransfer, DecodeTransitionIntent, IrEmitter, RegisterDesc, SemEntry, SemProgram,
        SemanticFidelity,
    };

    use super::*;
    use crate::ir::{
        BasicBlock, BlockId, Function, FunctionError, NodeId, OptimizeConfig, RtlEmitter,
    };

    fn fragment() -> (Fragment, ValueId) {
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(0x34, 8);
        (emitter.finish_legacy(ControlEffect::FallThrough), value)
    }

    fn complete_bits(bits: u16, value: u64) -> ObservedBitVector {
        ObservedBitVector::fully_known(bits, vec![value]).unwrap()
    }

    fn rich_observation(epoch: u8, byte: u8) -> ExecutionObservation {
        let mut observation = ExecutionObservation {
            pc: OriginOptional::Known(0x1000),
            exact_bytes: OriginOptional::Known(vec![byte]),
            observed_bytes: OriginOptional::Known(vec![byte]),
            code_identity: OriginOptional::Known(ExternalOriginIdentity::Typed {
                kind: "test.image".to_owned(),
                value: vec![1],
            }),
            code_epoch: OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![epoch])),
            execution: OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![9])),
            occurrence: OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![epoch])),
            timestamp: OriginOptional::Known(ObservationTimestamp {
                clock: OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![3])),
                ticks: u128::MAX - u128::from(epoch),
            }),
            capture_completeness: crate::ir::ObservationCompleteness::Complete,
            control: ControlObservation {
                kind: OriginOptional::Known(ObservedControlKind::Fallthrough),
                successor: OriginOptional::Known(ObservedControlSuccessor {
                    id: ControlSuccessorId::new(0),
                    role: ControlSuccessorRole::Fallthrough,
                }),
                predicate: OriginOptional::None,
                target: OriginOptional::Unknown,
                fault_or_trap: OriginOptional::None,
                completeness: ControlObservationCompleteness::Complete,
            },
            ..ExecutionObservation::default()
        };
        observation
            .insert_state_value(
                StateValueObservation {
                    id: StateObservationId(7),
                    moment: ObservationMoment::Before,
                    kind: StateObservationKind::Register,
                    register: RegisterDesc::physical(1, 7, 128),
                    value: OriginOptional::Known(
                        ObservedBitVector::fully_known(128, vec![1, 2]).unwrap(),
                    ),
                },
                ObservationLimits::STANDARD,
            )
            .unwrap();
        observation
            .insert_memory_access(
                MemoryObservation {
                    id: MemoryObservationId(4),
                    kind: MemoryObservationKind::Write,
                    space: OriginOptional::Known(AddrSpace::Data),
                    address: OriginOptional::Known(complete_bits(64, 0x3000)),
                    size_bytes: OriginOptional::Known(2),
                    value: OriginOptional::Known(complete_bits(16, 0xbeef)),
                    potentially_executable: OriginOptional::Known(true),
                    fetch_visibility: OriginOptional::Known(ObservedFetchVisibility::Visible),
                    code_epoch: OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![epoch])),
                    timestamp: OriginOptional::Unknown,
                },
                ObservationLimits::STANDARD,
            )
            .unwrap();
        observation
            .insert_opaque_metadata(
                "collector.vendor".to_owned(),
                OriginOptional::Known(vec![0xaa]),
                ObservationLimits::STANDARD,
            )
            .unwrap();
        observation
    }

    #[test]
    fn control_observation_validates_exact_successor_role_predicate_and_target() {
        let mut emitter = RtlEmitter::new();
        let condition = emitter.imm(1, 1);
        let control = ControlTransfer::branch(
            condition,
            ControlTarget::Direct(0x2000),
            DecodeTransitionIntent::Preserve,
            ControlTarget::Direct(0x1001),
            DecodeTransitionIntent::Preserve,
            ControlDelayPlan::None,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let mut fragment = emitter.finish(control);
        let valid = ExecutionObservation {
            control: ControlObservation {
                kind: OriginOptional::Known(ObservedControlKind::Branch),
                successor: OriginOptional::Known(ObservedControlSuccessor {
                    id: ControlSuccessorId::new(0),
                    role: ControlSuccessorRole::Taken,
                }),
                predicate: OriginOptional::Known(true),
                target: OriginOptional::Known(0x2000),
                fault_or_trap: OriginOptional::None,
                completeness: ControlObservationCompleteness::Complete,
            },
            ..ExecutionObservation::default()
        };
        fragment
            .insert_observation(ObservationId(0), valid.clone())
            .unwrap();

        let mut wrong_role = valid;
        wrong_role.control.successor = OriginOptional::Known(ObservedControlSuccessor {
            id: ControlSuccessorId::new(0),
            role: ControlSuccessorRole::NotTaken,
        });
        assert!(matches!(
            fragment.insert_observation(ObservationId(1), wrong_role),
            Err(ObservationError::ControlSuccessorRoleMismatch { .. })
        ));
    }

    #[test]
    fn control_observation_normalizes_address_bit_targets_and_switches_use_case_roles() {
        let emitter = RtlEmitter::new();
        let jump = ControlTransfer::jump(
            ControlTarget::Direct(0x3001),
            DecodeTransitionIntent::TargetAddressBit {
                bit: 0,
                set: architectura_core::CpuMode(1),
                clear: architectura_core::CpuMode(0),
            },
            ControlSchedule::InstructionBoundary,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let mut jump_fragment = emitter.finish(jump);
        jump_fragment
            .insert_observation(
                ObservationId(0),
                ExecutionObservation {
                    control: ControlObservation {
                        kind: OriginOptional::Known(ObservedControlKind::Jump),
                        successor: OriginOptional::Known(ObservedControlSuccessor {
                            id: ControlSuccessorId::new(0),
                            role: ControlSuccessorRole::Transfer,
                        }),
                        predicate: OriginOptional::None,
                        target: OriginOptional::Known(0x3000),
                        fault_or_trap: OriginOptional::None,
                        completeness: ControlObservationCompleteness::Complete,
                    },
                    ..ExecutionObservation::default()
                },
            )
            .unwrap();

        let mut emitter = RtlEmitter::new();
        let selector = emitter.imm(7, 8);
        let switch = ControlTransfer::switch(
            selector,
            vec![(
                ControlCaseConstant::try_u64(7, 8, &ResourceLimits::STANDARD).unwrap(),
                ControlTarget::Direct(0x4000),
                DecodeTransitionIntent::Preserve,
            )],
            (
                ControlTarget::Direct(0x4001),
                DecodeTransitionIntent::Preserve,
            ),
            SemanticFidelity::UNKNOWN,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let mut switch_fragment = emitter.finish(switch);
        let mut observation = ExecutionObservation {
            control: ControlObservation {
                kind: OriginOptional::Known(ObservedControlKind::Switch),
                successor: OriginOptional::Known(ObservedControlSuccessor {
                    id: ControlSuccessorId::new(0),
                    role: ControlSuccessorRole::Case(0),
                }),
                predicate: OriginOptional::None,
                target: OriginOptional::Known(0x4000),
                fault_or_trap: OriginOptional::None,
                completeness: ControlObservationCompleteness::Complete,
            },
            ..ExecutionObservation::default()
        };
        switch_fragment
            .insert_observation(ObservationId(0), observation.clone())
            .unwrap();
        observation.control.predicate = OriginOptional::Known(true);
        assert!(matches!(
            switch_fragment.insert_observation(ObservationId(1), observation),
            Err(ObservationError::ControlPredicateNotApplicable(_))
        ));
    }

    #[test]
    fn repeat_body_control_evidence_stays_explicitly_unresolved() {
        static EMPTY: SemProgram = SemProgram::new(0, &[]);
        let mut emitter = RtlEmitter::new();
        let condition = emitter.imm(1, 1);
        let mut fragment = emitter.finish_legacy(ControlEffect::Rep {
            cond: condition,
            body: &EMPTY,
            latch: &EMPTY,
            entry: SemEntry::native("OBS_REPEAT"),
        });
        fragment
            .insert_observation(
                ObservationId(0),
                ExecutionObservation {
                    control: ControlObservation {
                        kind: OriginOptional::Known(ObservedControlKind::Repeat),
                        successor: OriginOptional::Unknown,
                        predicate: OriginOptional::Known(true),
                        target: OriginOptional::Unknown,
                        fault_or_trap: OriginOptional::None,
                        completeness: ControlObservationCompleteness::Unresolved {
                            reason: OriginOptional::Known(
                                "repeat body has no named unified successor".to_owned(),
                            ),
                        },
                    },
                    ..ExecutionObservation::default()
                },
            )
            .unwrap();
        assert!(matches!(
            fragment.insert_observation(
                ObservationId(1),
                ExecutionObservation {
                    control: ControlObservation {
                        kind: OriginOptional::Known(ObservedControlKind::Repeat),
                        successor: OriginOptional::Known(ObservedControlSuccessor {
                            id: ControlSuccessorId::new(0),
                            role: ControlSuccessorRole::RepeatExit,
                        }),
                        completeness: ControlObservationCompleteness::Complete,
                        ..ControlObservation::default()
                    },
                    ..ExecutionObservation::default()
                },
            ),
            Err(ObservationError::UnnameableControlOutcome(
                ControlTransferKind::Repeat
            ))
        ));
    }

    #[test]
    fn pre_terminal_fault_is_complete_without_inventing_a_successor() {
        let (mut fragment, _) = fragment();
        let fault = ExecutionObservation {
            control: ControlObservation {
                kind: OriginOptional::Known(ObservedControlKind::Fault),
                successor: OriginOptional::None,
                predicate: OriginOptional::None,
                target: OriginOptional::None,
                fault_or_trap: OriginOptional::Known("x86.page-fault".to_owned()),
                completeness: ControlObservationCompleteness::Complete,
            },
            ..ExecutionObservation::default()
        };
        fragment
            .insert_observation(ObservationId(0), fault.clone())
            .unwrap();

        let mut missing_name = fault.clone();
        missing_name.control.fault_or_trap = OriginOptional::Unknown;
        assert_eq!(
            fragment.insert_observation(ObservationId(1), missing_name),
            Err(ObservationError::CompleteFaultOutcomeMissingName)
        );

        let mut invented_successor = fault.clone();
        invented_successor.control.successor = OriginOptional::Known(ObservedControlSuccessor {
            id: ControlSuccessorId::new(0),
            role: ControlSuccessorRole::Fallthrough,
        });
        assert_eq!(
            fragment.insert_observation(ObservationId(2), invented_successor),
            Err(ObservationError::FaultOutcomeSuccessorNotApplicable(
                ControlSuccessorId::new(0)
            ))
        );

        let mut invented_target = fault;
        invented_target.control.target = OriginOptional::Known(0x1000);
        assert_eq!(
            fragment.insert_observation(ObservationId(3), invented_target),
            Err(ObservationError::FaultOutcomeTargetNotApplicable)
        );
    }

    #[test]
    fn wide_known_masks_are_canonical_and_unknown_bits_carry_no_value() {
        let partial = ObservedBitVector::new(80, vec![0x55, 0], vec![0xff, 0]).unwrap();
        assert_eq!(partial.bits(), 80);
        assert!(!partial.is_fully_known());
        assert_eq!(partial.unknown_mask_limbs(), vec![!0xff, 0xffff]);
        assert_eq!(
            ObservedBitVector::new(8, vec![0x80], vec![0x7f]),
            Err(ObservationError::UnknownBitsCarryValue)
        );
        assert!(matches!(
            ObservedBitVector::new(65, vec![0, 0x2], vec![0, 0x2]),
            Err(ObservationError::NonZeroBitVectorPadding)
        ));
    }

    #[test]
    fn facts_and_assumptions_have_disjoint_binding_roles() {
        let (mut fragment, value) = fragment();
        fragment
            .insert_observation(ObservationId(0), rich_observation(1, 0x90))
            .unwrap();
        fragment
            .insert_observation_assumption(ObservationAssumption {
                id: AssumptionId(0),
                label: "caller branch hypothesis".to_owned(),
                kind: "test.bool".to_owned(),
                value: OriginOptional::Known(AssumptionValue::Boolean(true)),
            })
            .unwrap();

        let assumption_as_fact = ObservationBinding {
            source: ObservationBindingSource::Assumption(AssumptionId(0)),
            site: ObservationBindingSite::Value(value),
            role: ObservationBindingRole::EqualValue,
        };
        assert!(matches!(
            fragment.bind_observation(assumption_as_fact),
            Err(ObservationError::AssumptionRoleRequired {
                role: ObservationBindingRole::EqualValue
            })
        ));
        let fact_as_hint = ObservationBinding {
            source: ObservationBindingSource::Fact {
                observation: ObservationId(0),
                field: ObservationFactField::StateValue(StateObservationId(7)),
            },
            site: ObservationBindingSite::Value(value),
            role: ObservationBindingRole::AssumptionHint,
        };
        assert!(matches!(
            fragment.bind_observation(fact_as_hint),
            Err(ObservationError::FactCannotBindAsAssumption)
        ));
        fragment
            .bind_observation(ObservationBinding {
                source: ObservationBindingSource::Assumption(AssumptionId(0)),
                site: ObservationBindingSite::Value(value),
                role: ObservationBindingRole::AssumptionHint,
            })
            .unwrap();
        assert_eq!(fragment.observation_set().bindings().len(), 1);
        assert_eq!(
            fragment
                .observation_set()
                .assumption_set()
                .assumptions()
                .len(),
            1
        );
    }

    #[test]
    fn field_role_matrix_and_unknown_assertions_reject_nonsense() {
        let (mut fragment, value) = fragment();
        let mut observation = ExecutionObservation {
            pc: OriginOptional::Known(0x1000),
            ..ExecutionObservation::default()
        };
        observation
            .insert_state_value(
                StateValueObservation {
                    id: StateObservationId(0),
                    moment: ObservationMoment::Before,
                    kind: StateObservationKind::Register,
                    register: RegisterDesc::physical(1, 7, 8),
                    value: OriginOptional::Unknown,
                },
                ObservationLimits::STANDARD,
            )
            .unwrap();
        observation
            .insert_memory_access(
                MemoryObservation {
                    id: MemoryObservationId(0),
                    kind: MemoryObservationKind::Read,
                    space: OriginOptional::Unknown,
                    address: OriginOptional::Unknown,
                    size_bytes: OriginOptional::Known(1),
                    value: OriginOptional::Unknown,
                    potentially_executable: OriginOptional::Unknown,
                    fetch_visibility: OriginOptional::Unknown,
                    code_epoch: OriginOptional::Unknown,
                    timestamp: OriginOptional::Unknown,
                },
                ObservationLimits::STANDARD,
            )
            .unwrap();
        fragment
            .insert_observation(ObservationId(0), observation)
            .unwrap();

        for binding in [
            ObservationBinding {
                source: ObservationBindingSource::Fact {
                    observation: ObservationId(0),
                    field: ObservationFactField::ProgramCounter,
                },
                site: ObservationBindingSite::Value(value),
                role: ObservationBindingRole::KnownBits,
            },
            ObservationBinding {
                source: ObservationBindingSource::Fact {
                    observation: ObservationId(0),
                    field: ObservationFactField::MemorySize(MemoryObservationId(0)),
                },
                site: ObservationBindingSite::Value(value),
                role: ObservationBindingRole::ControlDecision,
            },
        ] {
            assert!(matches!(
                fragment.bind_observation(binding),
                Err(ObservationError::FactRoleMismatch { .. })
            ));
        }
        assert!(matches!(
            fragment.bind_observation(ObservationBinding {
                source: ObservationBindingSource::Fact {
                    observation: ObservationId(0),
                    field: ObservationFactField::StateValue(StateObservationId(0)),
                },
                site: ObservationBindingSite::Value(value),
                role: ObservationBindingRole::EqualValue,
            }),
            Err(ObservationError::FactCannotAssert { .. })
        ));
        assert_eq!(fragment.observation_set().bindings().len(), 0);
    }

    #[test]
    fn canonical_maps_and_limits_reject_before_set_mutation() {
        let mut set = ObservationSet::with_limits(ObservationLimits {
            max_observations: 2,
            max_payload_bytes: 1,
            ..ObservationLimits::STANDARD
        });
        let oversized = ExecutionObservation {
            exact_bytes: OriginOptional::Known(vec![1, 2]),
            ..ExecutionObservation::default()
        };
        assert!(matches!(
            set.insert_observation(ObservationId(2), oversized),
            Err(ObservationError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::InputBytes,
                ..
            }))
        ));
        assert_eq!(set.observations().len(), 0);

        let mut record = ExecutionObservation::default();
        assert!(matches!(
            record.insert_state_value(
                StateValueObservation {
                    id: StateObservationId(0),
                    moment: ObservationMoment::Before,
                    kind: StateObservationKind::Register,
                    register: RegisterDesc::physical(1, 7, 8),
                    value: OriginOptional::Unknown,
                },
                ObservationLimits {
                    max_state_values: 0,
                    ..ObservationLimits::STANDARD
                },
            ),
            Err(ObservationError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::Identifiers,
                ..
            }))
        ));
        assert_eq!(record.state_values().len(), 0);

        assert!(matches!(
            record.insert_memory_access(
                MemoryObservation {
                    id: MemoryObservationId(0),
                    kind: MemoryObservationKind::Read,
                    space: OriginOptional::Unknown,
                    address: OriginOptional::Unknown,
                    size_bytes: OriginOptional::Unknown,
                    value: OriginOptional::Unknown,
                    potentially_executable: OriginOptional::Unknown,
                    fetch_visibility: OriginOptional::Unknown,
                    code_epoch: OriginOptional::Unknown,
                    timestamp: OriginOptional::Unknown,
                },
                ObservationLimits {
                    max_memory_accesses: 0,
                    ..ObservationLimits::STANDARD
                },
            ),
            Err(ObservationError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::IrEvents,
                ..
            }))
        ));
        assert_eq!(record.memory_accesses().len(), 0);

        assert!(matches!(
            record.insert_opaque_metadata(
                "collector.test".to_owned(),
                OriginOptional::Known(vec![1]),
                ObservationLimits {
                    max_metadata_entries: 0,
                    ..ObservationLimits::STANDARD
                },
            ),
            Err(ObservationError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::Identifiers,
                ..
            }))
        ));
        assert_eq!(record.opaque_metadata().len(), 0);

        let mut set = ObservationSet::default();
        set.insert_observation(ObservationId(2), ExecutionObservation::default())
            .unwrap();
        set.insert_observation(ObservationId(1), ExecutionObservation::default())
            .unwrap();
        assert_eq!(
            set.observations().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![ObservationId(1), ObservationId(2)]
        );
    }

    #[test]
    fn trace_adapter_preserves_occurrences_order_partiality_and_code_writes() {
        let first = rich_observation(1, 0x90);
        let mut missing = ExecutionObservation {
            pc: OriginOptional::Known(0x1000),
            exact_bytes: OriginOptional::Unknown,
            observed_bytes: OriginOptional::None,
            occurrence: OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![2])),
            capture_completeness: crate::ir::ObservationCompleteness::Partial {
                reason: OriginOptional::Known("registers unavailable".to_owned()),
            },
            ..ExecutionObservation::default()
        };
        missing
            .insert_memory_access(
                MemoryObservation {
                    id: MemoryObservationId(0),
                    kind: MemoryObservationKind::Write,
                    space: OriginOptional::Known(AddrSpace::Code),
                    address: OriginOptional::Unknown,
                    size_bytes: OriginOptional::Unknown,
                    value: OriginOptional::Unknown,
                    potentially_executable: OriginOptional::Known(true),
                    fetch_visibility: OriginOptional::Unknown,
                    code_epoch: OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![2])),
                    timestamp: OriginOptional::None,
                },
                ObservationLimits::STANDARD,
            )
            .unwrap();
        let trace = TraceSequence::try_import(
            OBSERVATION_SCHEMA_VERSION,
            ObservationLimits::STANDARD,
            [first, missing],
        )
        .unwrap();
        assert_eq!(
            trace
                .occurrences()
                .map(|item| item.ordinal)
                .collect::<Vec<_>>(),
            vec![TraceOrdinal(0), TraceOrdinal(1)]
        );
        let second = &trace.occurrence(TraceOrdinal(1)).unwrap().observation;
        assert_eq!(second.pc, OriginOptional::Known(0x1000));
        assert_eq!(second.exact_bytes, OriginOptional::Unknown);
        let write = second.memory_access(MemoryObservationId(0)).unwrap();
        assert_eq!(write.kind, MemoryObservationKind::Write);
        assert_eq!(write.potentially_executable, OriginOptional::Known(true));
        assert!(matches!(write.code_epoch, OriginOptional::Known(_)));
    }

    #[test]
    fn bindings_survive_replay_and_gate_destructive_fragment_and_function_passes() {
        let (mut fragment, value) = fragment();
        fragment
            .insert_observation(ObservationId(0), rich_observation(1, 0x90))
            .unwrap();
        fragment
            .bind_observation(ObservationBinding {
                source: ObservationBindingSource::Fact {
                    observation: ObservationId(0),
                    field: ObservationFactField::StateValue(StateObservationId(7)),
                },
                site: ObservationBindingSite::Value(value),
                role: ObservationBindingRole::EqualValue,
            })
            .unwrap();
        let before = fragment.nodes.len();
        assert!(matches!(
            fragment.optimize(OptimizeConfig::default()),
            Err(crate::ir::ValidationError::ObservationBoundFragment)
        ));
        assert_eq!(fragment.nodes.len(), before);

        let mut sink = ActionRecorder::new();
        let replayed = fragment.replay_with_values(&mut sink).unwrap();
        assert_eq!(replayed.observations().bindings().len(), 1);

        let mut function = Function::new(BlockId(0));
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        function.insert_block(block);
        function.mark_complete().unwrap();
        assert!(matches!(
            function.canonicalize_cfg(),
            Err(FunctionError::ObservationBoundFragment {
                block: BlockId(0),
                fragment: 0
            })
        ));
        assert_eq!(function.blocks().len(), 1);
    }

    #[test]
    fn terminal_and_origin_sites_are_explicit_and_validated() {
        let (mut fragment, _) = fragment();
        fragment
            .insert_observation(ObservationId(0), rich_observation(1, 0x90))
            .unwrap();
        assert!(matches!(
            fragment.bind_observation(ObservationBinding {
                source: ObservationBindingSource::Fact {
                    observation: ObservationId(0),
                    field: ObservationFactField::ControlSuccessor,
                },
                site: ObservationBindingSite::Event(EventId::TERMINAL),
                role: ObservationBindingRole::ControlDecision,
            }),
            Err(ObservationError::TerminalMustUseTerminalSite)
        ));
        fragment
            .bind_observation(ObservationBinding {
                source: ObservationBindingSource::Fact {
                    observation: ObservationId(0),
                    field: ObservationFactField::ControlSuccessor,
                },
                site: ObservationBindingSite::Terminal,
                role: ObservationBindingRole::ControlDecision,
            })
            .unwrap();
        let origin = fragment.event_origin(NodeId(0)).unwrap();
        fragment
            .bind_observation(ObservationBinding {
                source: ObservationBindingSource::Fact {
                    observation: ObservationId(0),
                    field: ObservationFactField::CodeIdentity,
                },
                site: ObservationBindingSite::Origin(origin),
                role: ObservationBindingRole::CodeIdentity,
            })
            .unwrap();
        assert_eq!(fragment.observation_set().bindings().len(), 2);
    }
}
