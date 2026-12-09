use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use architectura_core::{
    ChoiceAlternativeRef, ChoiceContext, ChoiceDomainRef, ChoiceId, ChoiceKey, ChoiceRequest,
    ChoiceScope, ChoiceSpec, FaultKind, FenceRequest, MemoryAccessRequest, MemoryEventDescriptor,
    MemoryValidationError, OpaqueBitWidth, OpaqueExecutionId, OpaqueIntrinsic,
    OpaqueValidationError, RegisterDesc, RegisterWritePolicy,
};

use crate::reference::environment::{
    AtomicMemoryEffect, AtomicMemoryOperation, ExclusiveStoreEffect, FloatingPointRequest,
    ObservedOpaqueResult, OpaqueInvocation, OpaqueMemoryTrace, OpaqueResult, ReferenceEnvironment,
};
use crate::reference::{BitVector, EvaluationError, MAX_VALUE_BITS};

/// Deterministic denial-of-service bounds for one concrete execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExecutionConfig {
    /// Total pure and effectful node evaluations.
    pub max_steps: usize,
    /// Ordered externally observable events retained in the outcome.
    pub max_events: usize,
    /// Register, memory and local-monitor mutations retained in [`StateDelta`].
    pub max_state_deltas: usize,
    /// Distinct keyed architectural choices cached for correlation.
    pub max_choice_cache_entries: usize,
    /// Distinct structured opaque execution identities.
    pub max_opaque_invocations: usize,
    /// Outputs permitted from any one opaque invocation.
    pub max_opaque_outputs: usize,
}

impl ExecutionConfig {
    pub const STANDARD: Self = Self {
        max_steps: 65_536,
        max_events: 65_536,
        max_state_deltas: 65_536,
        max_choice_cache_entries: 4_096,
        max_opaque_invocations: 4_096,
        max_opaque_outputs: 256,
    };
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self::STANDARD
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ExecutionLimit {
    Steps,
    Events,
    StateDeltas,
    ChoiceCacheEntries,
    OpaqueInvocations,
    OpaqueOutputs,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnvironmentError {
    /// A guest service delivered a non-memory architectural exception.
    /// This is an instruction exit, distinct from an unsupported binding.
    ArchitecturalFault { kind: FaultKind },
    /// A guest-service exception with an exact language/runtime value. This
    /// payload is separate from a hardware trap's integer error code. It is
    /// retained in opaque events and the emitter fault trace.
    ArchitecturalValueFault {
        kind: FaultKind,
        value: Box<BitVector>,
    },
    Unsupported {
        surface: &'static str,
        detail: String,
    },
    Failure {
        surface: &'static str,
        detail: String,
    },
    /// A memory environment selected an architectural exceptional exit at the
    /// access boundary. This is distinct from an adapter or host failure: the
    /// reference emitter turns it into an architectural fault with the
    /// transaction/progress visibility declared by the semantic program.
    ArchitecturalMemoryFault {
        kind: FaultKind,
        access: MemoryAccessKind,
        /// One-based ordinal among accesses selected by the injector policy.
        ordinal: usize,
        aarch64_asimd_access: Option<Aarch64AsimdFaultAccess>,
    },
}

impl EnvironmentError {
    pub const fn architectural_fault(kind: FaultKind) -> Self {
        Self::ArchitecturalFault { kind }
    }
    pub fn architectural_fault_with_value(kind: FaultKind, value: BitVector) -> Self {
        Self::ArchitecturalValueFault {
            kind,
            value: Box::new(value),
        }
    }
    pub fn unsupported(surface: &'static str, detail: impl Into<String>) -> Self {
        Self::Unsupported {
            surface,
            detail: detail.into(),
        }
    }

    pub fn failure(surface: &'static str, detail: impl Into<String>) -> Self {
        Self::Failure {
            surface,
            detail: detail.into(),
        }
    }

    pub const fn architectural_memory_fault(
        kind: FaultKind,
        access: MemoryAccessKind,
        ordinal: usize,
    ) -> Self {
        Self::ArchitecturalMemoryFault {
            kind,
            access,
            ordinal,
            aarch64_asimd_access: None,
        }
    }

    /// Attach the subaccess location without replacing the logical element's fault.
    pub fn at_aarch64_asimd_byte(self, offset_bytes: u16, effective_address: u64) -> Self {
        match self {
            Self::ArchitecturalMemoryFault {
                kind,
                access,
                ordinal,
                ..
            } => Self::ArchitecturalMemoryFault {
                kind,
                access,
                ordinal,
                aarch64_asimd_access: Some(Aarch64AsimdFaultAccess {
                    offset_bytes,
                    effective_address,
                }),
            },
            error => error,
        }
    }
}

impl fmt::Display for EnvironmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArchitecturalFault { kind } => {
                write!(formatter, "architectural guest-service fault {}", kind.name)
            }
            Self::ArchitecturalValueFault { kind, value } => write!(
                formatter,
                "architectural guest-service fault {} with value {value:?}",
                kind.name
            ),
            Self::Unsupported { surface, detail } => {
                write!(
                    formatter,
                    "unsupported {surface} environment boundary: {detail}"
                )
            }
            Self::Failure { surface, detail } => {
                write!(formatter, "{surface} environment failure: {detail}")
            }
            Self::ArchitecturalMemoryFault {
                kind,
                access,
                ordinal,
                ..
            } => write!(
                formatter,
                "architectural {access:?} fault {} at selected memory access {ordinal}",
                kind.name
            ),
        }
    }
}

impl std::error::Error for EnvironmentError {}

/// Direction of one concrete architectural memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryAccessKind {
    Load,
    Store,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChoiceBoundary {
    InvalidWidth { id: ChoiceId, bits: u16 },
    MissingCorrelationKey { id: ChoiceId },
    UnexpectedCorrelationKey { id: ChoiceId },
    UnsupportedScope { id: ChoiceId },
    UnsupportedDomain { id: ChoiceId },
    NonCanonicalDomain { id: ChoiceId },
    ConflictingKnownBits { id: ChoiceId },
    ReversedRange { id: ChoiceId },
    EmptyFiniteDomain { id: ChoiceId },
    ValueOutsideDomain { id: ChoiceId },
    CorrelationMismatch { id: ChoiceId, key: ChoiceKey },
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReferenceError {
    Evaluation(EvaluationError),
    Environment(EnvironmentError),
    LimitExceeded {
        resource: ExecutionLimit,
        limit: usize,
    },
    WidthMismatch {
        surface: &'static str,
        expected: u16,
        actual: u16,
    },
    InvalidMemoryContract(MemoryValidationError),
    InvalidMemoryStoreProgress(&'static str),
    InvalidOpaqueEffects(&'static str),
    OpaqueAlreadyPending,
    NoPendingOpaque,
    OpaqueCompletionMismatch {
        expected: OpaqueExecutionId,
        actual: OpaqueExecutionId,
    },
    InvalidOpaqueDescriptor(OpaqueValidationError),
    Choice(ChoiceBoundary),
    DuplicateOpaqueExecution {
        execution: OpaqueExecutionId,
    },
    OpaqueOutputArity {
        expected: usize,
        actual: usize,
    },
    UnsupportedOpaqueWidth {
        input: usize,
    },
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Evaluation(error) => error.fmt(formatter),
            Self::Environment(error) => error.fmt(formatter),
            Self::LimitExceeded { resource, limit } => {
                write!(
                    formatter,
                    "reference execution exceeded {resource:?} limit {limit}"
                )
            }
            Self::WidthMismatch {
                surface,
                expected,
                actual,
            } => write!(
                formatter,
                "{surface} width mismatch: expected {expected} bits, got {actual}"
            ),
            Self::InvalidMemoryContract(error) => {
                write!(formatter, "invalid memory contract: {error}")
            }
            Self::OpaqueAlreadyPending => {
                formatter.write_str("an opaque invocation is awaiting completion")
            }
            Self::NoPendingOpaque => {
                formatter.write_str("no opaque invocation is awaiting completion")
            }
            Self::OpaqueCompletionMismatch { expected, actual } => write!(
                formatter,
                "opaque completion {} does not match pending execution {}",
                actual.0, expected.0
            ),
            Self::InvalidOpaqueEffects(detail) => {
                write!(formatter, "invalid opaque effect report: {detail}")
            }
            Self::InvalidMemoryStoreProgress(detail) => {
                write!(formatter, "invalid memory store progress: {detail}")
            }
            Self::InvalidOpaqueDescriptor(error) => {
                write!(formatter, "invalid opaque descriptor: {error}")
            }
            Self::Choice(error) => write!(formatter, "invalid choice boundary: {error:?}"),
            Self::DuplicateOpaqueExecution { execution } => write!(
                formatter,
                "opaque execution {} was invoked more than once",
                execution.0
            ),
            Self::OpaqueOutputArity { expected, actual } => write!(
                formatter,
                "opaque output arity mismatch: expected {expected}, got {actual}"
            ),
            Self::UnsupportedOpaqueWidth { input } => {
                write!(
                    formatter,
                    "opaque input {input} uses an unknown width contract"
                )
            }
        }
    }
}

impl std::error::Error for ReferenceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Evaluation(error) => Some(error),
            Self::Environment(error) => Some(error),
            Self::InvalidMemoryContract(error) => Some(error),
            Self::InvalidOpaqueDescriptor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<EvaluationError> for ReferenceError {
    fn from(error: EvaluationError) -> Self {
        Self::Evaluation(error)
    }
}

impl From<EnvironmentError> for ReferenceError {
    fn from(error: EnvironmentError) -> Self {
        Self::Environment(error)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisterDelta {
    pub register: RegisterDesc,
    pub previous: Option<BitVector>,
    pub value: BitVector,
    pub policy: RegisterWritePolicy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryDelta {
    pub address: BitVector,
    pub request: MemoryAccessRequest,
    pub previous: Option<BitVector>,
    pub value: BitVector,
    /// Resolution of a completed byte within an AArch64 structured element.
    pub aarch64_asimd_access: Option<Aarch64AsimdByteAccess>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aarch64AsimdByteAccess {
    /// Byte offset from the architectural element's raw address.
    pub offset_bytes: u16,
    pub effective_address: u64,
    pub backing_address: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aarch64AsimdFaultAccess {
    /// Byte offset from the architectural element's raw address.
    pub offset_bytes: u16,
    pub effective_address: u64,
}

/// Outcome of an attempted allocation-tag lookup in a concrete ASIMD access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aarch64TagLookup {
    Match(u8),
    SynchronousMismatch(u8),
    AsynchronousMismatch(u8),
    Invalid(u8),
    Unavailable,
}

/// One observation during the admission or transfer of an ASIMD unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aarch64AsimdObservation {
    Tag {
        unit: Aarch64AsimdByteAccess,
        backing_granule: u64,
        logical_tag: u8,
        outcome: Aarch64TagLookup,
    },
    Data {
        unit: Aarch64AsimdByteAccess,
        width_bits: u16,
    },
}

#[cfg(feature = "arm64-guest")]
impl Aarch64AsimdObservation {
    /// Project a returned tag as its own implicit read at the parent instruction.
    /// The caller can keep the observation index as the event identifier.
    pub fn implicit_tag_read(
        self,
        point: crate::arm64::release_scope::ProgramPoint,
    ) -> Option<crate::arm64::ordering::MemoryEffect<'static>> {
        use crate::arm64::ordering::{Access, MemoryEffect};
        match self {
            Self::Tag {
                outcome:
                    Aarch64TagLookup::Match(_)
                    | Aarch64TagLookup::SynchronousMismatch(_)
                    | Aarch64TagLookup::AsynchronousMismatch(_),
                ..
            } => Some(MemoryEffect {
                point,
                access: Access::ImplicitTagRead,
            }),
            _ => None,
        }
    }
}

/// The ordered observations and final status of one observed memory attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aarch64AsimdMemoryAttempt {
    /// Number of ordinary execution events preceding the attempt.
    pub preceding_events: usize,
    pub kind: MemoryAccessKind,
    pub address: BitVector,
    pub request: MemoryAccessRequest,
    /// Tag lookup and transfer order in the flat reference adapter. A split
    /// store admits units before committing writes. The unit identifies which
    /// lookup and transfer belong together for an architectural relation.
    pub observations: Vec<Aarch64AsimdObservation>,
    pub error: Option<EnvironmentError>,
}

/// One concrete stage-1 translation associated with a reached data access.
/// A descriptor's index in the walk distinguishes it from the explicit access
/// and from other reads at the same program point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aarch64TranslationAttempt {
    pub preceding_events: usize,
    pub request: MemoryAccessRequest,
    pub walk: super::aarch64_walk::Stage1WalkTrace,
    pub error: Option<EnvironmentError>,
}

/// Bounded, call-local sink for a memory environment's auxiliary observations.
#[derive(Default)]
pub struct MemoryObservations {
    bound: Option<usize>,
    observations: Vec<Aarch64AsimdObservation>,
    translation: Option<super::aarch64_walk::Stage1WalkTrace>,
    overflowed: bool,
}

impl MemoryObservations {
    pub fn record(&mut self, event: Aarch64AsimdObservation) {
        if let Some(bound) = self.bound {
            if self.auxiliary_count() < bound {
                self.observations.push(event);
            } else {
                self.overflowed = true;
            }
        }
    }

    pub fn record_translation(&mut self, walk: super::aarch64_walk::Stage1WalkTrace) {
        if let Some(bound) = self.bound {
            if self.translation.is_none()
                && walk.reads.len() <= bound.saturating_sub(self.auxiliary_count())
            {
                self.translation = Some(walk);
            } else {
                self.overflowed = true;
            }
        }
    }

    fn auxiliary_count(&self) -> usize {
        self.observations.len() + self.translation.as_ref().map_or(0, |walk| walk.reads.len())
    }
}

/// One completed, independently visible span of a logical byte-addressed
/// store. Offsets are relative to the original address. Fragments are reported
/// in completion order, which need not be ascending address order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryWriteFragment {
    pub offset_bytes: u16,
    pub width_bits: u16,
    pub previous: Option<BitVector>,
    pub aarch64_asimd_access: Option<Aarch64AsimdByteAccess>,
}

/// Exact progress from an environment's compound store callback. A successful
/// access covers the entire transfer once. A fault may cover any disjoint
/// subset, including none, but must be an architectural store fault.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryStoreProgress {
    pub writes: Vec<MemoryWriteFragment>,
    pub fault: Option<EnvironmentError>,
}

/// Ordered concrete mutations made by one execution. No alias coalescing is
/// attempted: doing so would introduce architecture/address-space policy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateDelta {
    pub registers: Vec<RegisterDelta>,
    pub memory: Vec<MemoryDelta>,
    /// Completed local-monitor clears.
    pub reservation_clears: Vec<architectura_core::ReservationId>,
    /// Completed reservation establishments. Execution events retain their
    /// order relative to clears and byte-memory effects.
    pub reservation_establishes: Vec<ReservationEstablish>,
}

impl StateDelta {
    fn mutation_count(&self) -> usize {
        self.registers.len()
            + self.memory.len()
            + self.reservation_clears.len()
            + self.reservation_establishes.len()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReservationEstablish {
    pub reservation: architectura_core::ReservationId,
    pub address: BitVector,
    pub width_bits: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExecutionEvent {
    RegisterRead {
        register: RegisterDesc,
        value: BitVector,
    },
    RegisterWrite(RegisterDelta),
    /// A completed local instruction-stream barrier.
    InstructionFence(FenceRequest),
    MemoryLoad {
        address: BitVector,
        request: MemoryAccessRequest,
        value: BitVector,
    },
    MemoryStore(MemoryDelta),
    MemoryLoadExclusive {
        mark: ReservationEstablish,
        request: MemoryAccessRequest,
        value: BitVector,
    },
    /// Failed store-exclusive attempts carry no write or release effect.
    MemoryStoreExclusive {
        address: BitVector,
        request: MemoryAccessRequest,
        descriptor: MemoryEventDescriptor,
        reservation: architectura_core::ReservationId,
        write: Option<MemoryDelta>,
    },
    /// One indivisible memory transaction. The original memory event
    /// descriptor carries the comparison-failure ordering.
    MemoryAtomic {
        address: BitVector,
        request: MemoryAccessRequest,
        descriptor: MemoryEventDescriptor,
        operation: AtomicMemoryOperation<BitVector>,
        observed: BitVector,
        write: Option<MemoryDelta>,
    },
    /// A write-permission probe the environment admitted: no data moved and
    /// no memory changed.
    MemoryWriteProbe {
        address: BitVector,
        request: MemoryAccessRequest,
    },
    /// A complete logical contract together with physical mutation witnesses.
    /// Fragment requests describe footprints, not new guest accesses; the root
    /// policy and payload remain here even when the access faults partway.
    MemoryStoreProgress {
        address: BitVector,
        request: MemoryAccessRequest,
        value: BitVector,
        writes: Vec<MemoryDelta>,
        completed: bool,
    },
    ReservationClear {
        reservation: architectura_core::ReservationId,
    },
    Choice {
        spec: ChoiceSpec,
        context: ChoiceContext,
        value: BitVector,
        cached: bool,
    },
    Opaque {
        execution: OpaqueExecutionId,
        descriptor: OpaqueIntrinsic,
        arguments: Vec<BitVector>,
        outputs: Vec<BitVector>,
        effects: Option<StateDelta>,
        fault: Option<EnvironmentError>,
        memory_trace: Option<OpaqueMemoryTrace>,
    },
    FloatingPoint {
        request: FloatingPointRequest,
        value: BitVector,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExecutionStats {
    pub steps: usize,
    pub events: usize,
    pub register_reads: usize,
    pub register_writes: usize,
    pub memory_reads: usize,
    /// Completed store visibility units: one for a legacy store, or one per
    /// resolver-reported physical fragment for a progress store.
    pub memory_writes: usize,
    pub memory_write_probes: usize,
    pub choice_observations: usize,
    pub opaque_invocations: usize,
    pub opaque_memory_accesses: usize,
    pub fp_invocations: usize,
    pub reservation_clears: usize,
    pub reservation_establishes: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExecutionOutcome {
    pub events: Vec<ExecutionEvent>,
    pub arm64_asimd_memory_attempts: Vec<Aarch64AsimdMemoryAttempt>,
    pub arm64_translation_attempts: Vec<Aarch64TranslationAttempt>,
    pub state_delta: StateDelta,
    pub stats: ExecutionStats,
    /// A progress callback violated its reporting contract after it could have
    /// mutated memory. The recorded delta is then incomplete and must not be
    /// interpreted as the complete raw or architectural state.
    pub unreported_memory_effects: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ChoiceCacheKey {
    Instruction(u64, ChoiceKey),
    Session(u64, ChoiceKey),
    Machine(u64, ChoiceKey),
    External(ChoiceKey),
}

/// Bounded recorder around an injected external-state environment.
pub struct ExecutionSession<'a, E> {
    environment: &'a mut E,
    config: ExecutionConfig,
    events: Vec<ExecutionEvent>,
    arm64_asimd_memory_attempts: Vec<Aarch64AsimdMemoryAttempt>,
    arm64_translation_attempts: Vec<Aarch64TranslationAttempt>,
    memory_observation_count: usize,
    state_delta: StateDelta,
    stats: ExecutionStats,
    choices: BTreeMap<ChoiceCacheKey, (ChoiceRequest, BitVector)>,
    opaque_executions: BTreeSet<OpaqueExecutionId>,
    pending_opaque: Option<PendingOpaque>,
    unreported_memory_effects: bool,
}

/// An admitted invocation. The session retains the request and its mutation
/// bound while the embedding runs or suspends the service. There is only one
/// outstanding invocation per session, so its reserved capacity cannot be used
/// by another instruction effect.
#[derive(Debug)]
struct PendingOpaque {
    execution: OpaqueExecutionId,
    descriptor: OpaqueIntrinsic,
    arguments: Vec<BitVector>,
    bound: Option<usize>,
    memory_trace_bound: Option<usize>,
}

impl PendingOpaque {
    fn invocation(&self) -> OpaqueInvocation<'_> {
        OpaqueInvocation {
            execution: self.execution,
            descriptor: &self.descriptor,
            arguments: &self.arguments,
        }
    }
}

/// Owned bookkeeping for an unfinished execution session. Suspending releases
/// the environment borrow without resetting counters, choices or opaque IDs.
/// This state is consumed on resume; it is not a snapshot of the environment.
#[derive(Debug)]
pub struct ExecutionSessionState {
    config: ExecutionConfig,
    events: Vec<ExecutionEvent>,
    arm64_asimd_memory_attempts: Vec<Aarch64AsimdMemoryAttempt>,
    arm64_translation_attempts: Vec<Aarch64TranslationAttempt>,
    memory_observation_count: usize,
    state_delta: StateDelta,
    stats: ExecutionStats,
    choices: BTreeMap<ChoiceCacheKey, (ChoiceRequest, BitVector)>,
    opaque_executions: BTreeSet<OpaqueExecutionId>,
    pending_opaque: Option<PendingOpaque>,
    unreported_memory_effects: bool,
}

impl ExecutionSessionState {
    /// The request already admitted before suspension. Inspecting it does not
    /// execute the service or repeat admission.
    pub fn pending_opaque(&self) -> Option<OpaqueInvocation<'_>> {
        self.pending_opaque.as_ref().map(PendingOpaque::invocation)
    }

    /// Reattach to the same logical environment. This continues the existing
    /// instruction and does not call `begin_fp_instruction` or reset its limits.
    /// Environment-owned FP/native state must be preserved by the embedding.
    pub fn resume<E: ReferenceEnvironment>(self, environment: &mut E) -> ExecutionSession<'_, E> {
        let Self {
            config,
            events,
            arm64_asimd_memory_attempts,
            arm64_translation_attempts,
            memory_observation_count,
            state_delta,
            stats,
            choices,
            opaque_executions,
            pending_opaque,
            unreported_memory_effects,
        } = self;
        ExecutionSession {
            environment,
            config,
            events,
            arm64_asimd_memory_attempts,
            arm64_translation_attempts,
            memory_observation_count,
            state_delta,
            stats,
            choices,
            opaque_executions,
            pending_opaque,
            unreported_memory_effects,
        }
    }
}

impl<'a, E: ReferenceEnvironment> ExecutionSession<'a, E> {
    pub fn new(environment: &'a mut E, config: ExecutionConfig) -> Self {
        environment.begin_fp_instruction();
        Self {
            environment,
            config,
            events: Vec::new(),
            arm64_asimd_memory_attempts: Vec::new(),
            arm64_translation_attempts: Vec::new(),
            memory_observation_count: 0,
            state_delta: StateDelta::default(),
            stats: ExecutionStats::default(),
            choices: BTreeMap::new(),
            opaque_executions: BTreeSet::new(),
            pending_opaque: None,
            unreported_memory_effects: false,
        }
    }

    pub const fn config(&self) -> ExecutionConfig {
        self.config
    }

    /// Release the environment borrow while retaining the complete session
    /// bookkeeping. Resume consumes the returned state without replaying work.
    pub fn suspend(self) -> ExecutionSessionState {
        let Self {
            environment: _,
            config,
            events,
            arm64_asimd_memory_attempts,
            arm64_translation_attempts,
            memory_observation_count,
            state_delta,
            stats,
            choices,
            opaque_executions,
            pending_opaque,
            unreported_memory_effects,
        } = self;
        ExecutionSessionState {
            config,
            events,
            arm64_asimd_memory_attempts,
            arm64_translation_attempts,
            memory_observation_count,
            state_delta,
            stats,
            choices,
            opaque_executions,
            pending_opaque,
            unreported_memory_effects,
        }
    }

    pub(crate) fn preflight_guest_atomicity(
        &self,
        policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), crate::reference::EnvironmentError> {
        self.environment.preflight_guest_atomicity(policy)
    }

    pub(crate) fn preflight_reservation_clear(
        &self,
        reservation: architectura_core::ReservationId,
    ) -> Result<(), crate::reference::EnvironmentError> {
        self.environment.preflight_reservation_clear(reservation)
    }

    pub fn clear_reservation(
        &mut self,
        reservation: architectura_core::ReservationId,
    ) -> Result<(), ReferenceError> {
        self.environment.preflight_reservation_clear(reservation)?;
        self.preflight_action(true)?;
        self.environment.clear_reservation(reservation)?;
        self.state_delta.reservation_clears.push(reservation);
        self.commit_event(ExecutionEvent::ReservationClear { reservation });
        self.stats.reservation_clears += 1;
        Ok(())
    }

    pub(crate) fn supports_instruction_fence(&self, request: &FenceRequest) -> bool {
        self.environment.supports_instruction_fence(request)
    }

    pub(crate) fn instruction_fence(
        &mut self,
        request: FenceRequest,
    ) -> Result<(), ReferenceError> {
        self.preflight_action(false)?;
        self.environment.instruction_fence(&request)?;
        self.commit_event(ExecutionEvent::InstructionFence(request));
        Ok(())
    }

    pub fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, ReferenceError> {
        validate_domain_width("register read", register.bits)?;
        self.preflight_action(false)?;
        let value = self.environment.read_register(register)?;
        expect_width("register read", register.bits, &value)?;
        self.commit_event(ExecutionEvent::RegisterRead {
            register,
            value: value.clone(),
        });
        self.stats.register_reads += 1;
        Ok(value)
    }

    pub fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<(), ReferenceError> {
        validate_domain_width("register write", register.bits)?;
        expect_width("register write", register.bits, value)?;
        self.preflight_action(true)?;
        let previous = self.environment.write_register(register, value, policy)?;
        if let Some(previous) = &previous {
            expect_width("previous register value", register.bits, previous)?;
        }
        let delta = RegisterDelta {
            register,
            previous,
            value: value.clone(),
            policy,
        };
        self.state_delta.registers.push(delta.clone());
        self.commit_event(ExecutionEvent::RegisterWrite(delta));
        self.stats.register_writes += 1;
        Ok(())
    }

    pub fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, ReferenceError> {
        self.load_memory_resolved(address, &self.resolve_memory_endian(request))
    }

    pub(crate) fn load_memory_resolved(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, ReferenceError> {
        validate_memory_request(address, request, None)?;
        self.preflight_action(false)?;
        let mut observations = self.prepare_memory_observations(request, MemoryAccessKind::Load)?;
        let result = if observations.bound.is_some() {
            self.environment
                .load_memory_observed(address, request, &mut observations)
        } else {
            self.environment.load_memory(address, request)
        };
        self.record_memory_observations(
            observations,
            MemoryAccessKind::Load,
            address,
            request,
            result.as_ref().err(),
        )?;
        let value = result?;
        expect_width("memory load", request.data_width_bits, &value)?;
        self.commit_event(ExecutionEvent::MemoryLoad {
            address: address.clone(),
            request: request.clone(),
            value: value.clone(),
        });
        self.stats.memory_reads += 1;
        Ok(value)
    }

    pub fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), ReferenceError> {
        let request = &self.resolve_memory_endian(request);
        let plan = self.plan_memory_store(address, value, request)?;
        self.store_memory_with_plan(address, value, request, plan)
    }

    pub(crate) fn resolve_memory_endian(
        &self,
        request: &MemoryAccessRequest,
    ) -> MemoryAccessRequest {
        let mut resolved = request.clone();
        resolved.endian = self.environment.memory_endian(request);
        resolved
    }

    pub(crate) fn supports_unprivileged_atomics(&self) -> bool {
        self.environment.supports_unprivileged_atomics()
    }

    pub(crate) fn supports_unprivileged_exclusives(&self) -> bool {
        self.environment.supports_unprivileged_exclusives()
    }

    pub(crate) fn load_unprivileged_exclusive(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        descriptor: MemoryEventDescriptor,
    ) -> Result<BitVector, ReferenceError> {
        use architectura_core::ReservationAction;
        validate_memory_request(address, request, None)?;
        request
            .validate_event(descriptor)
            .map_err(ReferenceError::InvalidMemoryContract)?;
        let ReservationAction::Establish(reservation) = request.reservation else {
            return Err(EnvironmentError::failure(
                "load-exclusive",
                "expected an establish action",
            )
            .into());
        };
        self.preflight_action(true)?;
        let value = self
            .environment
            .load_unprivileged_exclusive(address, request)?;
        if let Err(error) = expect_width("load-exclusive value", request.data_width_bits, &value) {
            self.unreported_memory_effects = true;
            return Err(error);
        }
        let mark = ReservationEstablish {
            reservation,
            address: address.clone(),
            width_bits: request.data_width_bits,
        };
        self.state_delta.reservation_establishes.push(mark.clone());
        self.stats.reservation_establishes += 1;
        self.stats.memory_reads += 1;
        self.commit_event(ExecutionEvent::MemoryLoadExclusive {
            mark,
            request: request.clone(),
            value: value.clone(),
        });
        Ok(value)
    }

    pub(crate) fn store_unprivileged_exclusive(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
        descriptor: MemoryEventDescriptor,
    ) -> Result<bool, ReferenceError> {
        use architectura_core::ReservationAction;
        validate_memory_request(address, request, Some(value))?;
        request
            .validate_event(descriptor)
            .map_err(ReferenceError::InvalidMemoryContract)?;
        let ReservationAction::TestAndClear(reservation) = request.reservation else {
            return Err(EnvironmentError::failure(
                "store-exclusive",
                "expected a test-and-clear action",
            )
            .into());
        };
        self.preflight_action(false)?;
        self.ensure_limit(
            ExecutionLimit::StateDeltas,
            self.state_delta.mutation_count(),
            2,
            self.config.max_state_deltas,
        )?;
        let effect = self
            .environment
            .store_unprivileged_exclusive(address, value, request)?;
        let write = match effect {
            ExclusiveStoreEffect::Failed => None,
            ExclusiveStoreEffect::Stored { previous } => {
                if let Some(previous) = &previous
                    && let Err(error) = expect_width(
                        "previous store-exclusive value",
                        request.data_width_bits,
                        previous,
                    )
                {
                    self.unreported_memory_effects = true;
                    return Err(error);
                }
                let delta = MemoryDelta {
                    address: address.clone(),
                    request: request.clone(),
                    previous,
                    value: value.clone(),
                    aarch64_asimd_access: None,
                };
                self.state_delta.memory.push(delta.clone());
                self.stats.memory_writes += 1;
                Some(delta)
            }
        };
        let stored = write.is_some();
        self.state_delta.reservation_clears.push(reservation);
        self.stats.reservation_clears += 1;
        self.commit_event(ExecutionEvent::MemoryStoreExclusive {
            address: address.clone(),
            request: request.clone(),
            descriptor,
            reservation,
            write,
        });
        Ok(stored)
    }

    pub(crate) fn unprivileged_atomic_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        descriptor: MemoryEventDescriptor,
        operation: AtomicMemoryOperation<&BitVector>,
    ) -> Result<BitVector, ReferenceError> {
        validate_memory_request(address, request, None)?;
        request
            .validate_event(descriptor)
            .map_err(ReferenceError::InvalidMemoryContract)?;
        let bits = request.data_width_bits;
        let owned_operation = match operation {
            AtomicMemoryOperation::ReadModifyWrite { op, value } => {
                expect_width("atomic operand", op.value_bits(bits), value)?;
                AtomicMemoryOperation::ReadModifyWrite {
                    op,
                    value: value.clone(),
                }
            }
            AtomicMemoryOperation::CompareExchange { expected, desired } => {
                expect_width("compare-exchange expected value", bits, expected)?;
                expect_width("compare-exchange desired value", bits, desired)?;
                AtomicMemoryOperation::CompareExchange {
                    expected: expected.clone(),
                    desired: desired.clone(),
                }
            }
        };
        self.preflight_action(true)?;
        let AtomicMemoryEffect { observed, written } = self
            .environment
            .unprivileged_atomic_memory(address, request, descriptor, operation)?;
        if let Err(error) = expect_width("atomic observed value", bits, &observed).and_then(|_| {
            written
                .as_ref()
                .map_or(Ok(()), |value| expect_width("atomic write", bits, value))
        }) {
            self.unreported_memory_effects = true;
            return Err(error);
        }
        let write = written.map(|value| {
            let delta = MemoryDelta {
                address: address.clone(),
                request: request.clone(),
                previous: Some(observed.clone()),
                value,
                aarch64_asimd_access: None,
            };
            self.state_delta.memory.push(delta.clone());
            self.stats.memory_writes += 1;
            delta
        });
        self.stats.memory_reads += 1;
        self.commit_event(ExecutionEvent::MemoryAtomic {
            address: address.clone(),
            request: request.clone(),
            descriptor,
            operation: owned_operation,
            observed: observed.clone(),
            write,
        });
        Ok(observed)
    }

    pub(crate) fn plan_memory_store(
        &self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<u16>, ReferenceError> {
        self.ensure_no_pending_opaque()?;
        validate_memory_request(address, request, Some(value))?;
        let plan = self
            .environment
            .memory_store_progress_bound(address, value, request)?;
        if let Some(bound) = plan {
            use architectura_core::{AddressableUnitWidth, Atomicity, MemoryEndian, TransferMask};
            let compound = matches!(
                request.atomicity,
                Atomicity::GuestDefined { group: None, .. }
            ) || request.structured_store_member.is_some();
            if request.addressable_unit != AddressableUnitWidth::Bits(8)
                || !request.data_width_bits.is_multiple_of(8)
                || !matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big)
                || !matches!(request.transfer_mask, TransferMask::All)
                || !compound
            {
                return Err(ReferenceError::InvalidMemoryStoreProgress(
                    "progress requires a complete byte transfer with an explicit split access contract",
                ));
            }
            if bound == 0 || bound > request.data_width_bits / 8 {
                return Err(ReferenceError::InvalidMemoryStoreProgress(
                    "invalid fragment bound",
                ));
            }
            if request.address_width_bits < 16
                && u32::from(request.data_width_bits / 8) > (1u32 << request.address_width_bits)
            {
                return Err(ReferenceError::InvalidMemoryStoreProgress(
                    "transfer wraps onto itself",
                ));
            }
        }
        Ok(plan)
    }

    pub(crate) fn event_count(&self) -> usize {
        self.events.len()
    }

    pub(crate) fn store_memory_with_plan(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
        plan: Option<u16>,
    ) -> Result<(), ReferenceError> {
        if let Some(bound) = plan {
            self.preflight_action(false)?;
            // Reserve the fault step as well, before the first physical write.
            self.ensure_limit(
                ExecutionLimit::Steps,
                self.stats.steps,
                2,
                self.config.max_steps,
            )?;
            self.ensure_limit(
                ExecutionLimit::StateDeltas,
                self.state_delta.mutation_count(),
                usize::from(bound),
                self.config.max_state_deltas,
            )?;
            let mut observations =
                self.prepare_memory_observations(request, MemoryAccessKind::Store)?;
            let result = if observations.bound.is_some() {
                self.environment.store_memory_progress_observed(
                    address,
                    value,
                    request,
                    &mut observations,
                )
            } else {
                self.environment
                    .store_memory_progress(address, value, request)
            };
            let error = match &result {
                Ok(progress) => progress.fault.as_ref(),
                Err(error) => Some(error),
            };
            self.record_memory_observations(
                observations,
                MemoryAccessKind::Store,
                address,
                request,
                error,
            )?;
            let progress = result?;
            let writes = match validate_store_progress(address, value, request, bound, &progress) {
                Ok(writes) => writes,
                Err(error) => {
                    self.unreported_memory_effects = true;
                    return Err(error);
                }
            };
            if !writes.is_empty() {
                self.state_delta.memory.extend(writes.iter().cloned());
                self.stats.memory_writes += writes.len();
                self.commit_event(ExecutionEvent::MemoryStoreProgress {
                    address: address.clone(),
                    request: request.clone(),
                    value: value.clone(),
                    writes,
                    completed: progress.fault.is_none(),
                });
            }
            return match progress.fault {
                Some(fault) => Err(fault.into()),
                None => Ok(()),
            };
        }
        self.preflight_action(true)?;
        let mut observations =
            self.prepare_memory_observations(request, MemoryAccessKind::Store)?;
        let result = if observations.bound.is_some() {
            self.environment
                .store_memory_observed(address, value, request, &mut observations)
        } else {
            self.environment.store_memory(address, value, request)
        };
        self.record_memory_observations(
            observations,
            MemoryAccessKind::Store,
            address,
            request,
            result.as_ref().err(),
        )?;
        let previous = result?;
        if let Some(previous) = &previous {
            expect_width("previous memory value", request.data_width_bits, previous)?;
        }
        let delta = MemoryDelta {
            address: address.clone(),
            request: request.clone(),
            previous,
            value: value.clone(),
            aarch64_asimd_access: None,
        };
        self.state_delta.memory.push(delta.clone());
        self.commit_event(ExecutionEvent::MemoryStore(delta));
        self.stats.memory_writes += 1;
        Ok(())
    }

    /// Check write permission for `request` at `address` exactly as a store
    /// would, without transferring data or recording a state delta.
    pub fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), ReferenceError> {
        self.probe_store_memory_resolved(address, &self.resolve_memory_endian(request))
    }

    pub(crate) fn probe_store_memory_resolved(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), ReferenceError> {
        validate_memory_request(address, request, None)?;
        self.preflight_action(false)?;
        self.environment.probe_store_memory(address, request)?;
        self.commit_event(ExecutionEvent::MemoryWriteProbe {
            address: address.clone(),
            request: request.clone(),
        });
        self.stats.memory_write_probes += 1;
        Ok(())
    }

    pub fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, ReferenceError> {
        let cache_key = validate_choice_spec(spec, context)?;
        self.preflight_action(false)?;
        if let Some(key) = cache_key {
            if let Some((request, value)) = self.choices.get(&key) {
                if *request != spec.request {
                    return Err(ReferenceError::Choice(
                        ChoiceBoundary::CorrelationMismatch {
                            id: spec.id,
                            key: spec.request.correlation.expect("validated keyed request"),
                        },
                    ));
                }
                let value = value.clone();
                self.commit_event(ExecutionEvent::Choice {
                    spec,
                    context,
                    value: value.clone(),
                    cached: true,
                });
                self.stats.choice_observations += 1;
                return Ok(value);
            }
            self.ensure_limit(
                ExecutionLimit::ChoiceCacheEntries,
                self.choices.len(),
                1,
                self.config.max_choice_cache_entries,
            )?;
        }

        let value = self.environment.choose(spec, context)?;
        validate_choice_value(spec, &value)?;
        if let Some(key) = cache_key {
            self.choices.insert(key, (spec.request, value.clone()));
        }
        self.commit_event(ExecutionEvent::Choice {
            spec,
            context,
            value: value.clone(),
            cached: false,
        });
        self.stats.choice_observations += 1;
        Ok(value)
    }

    /// Admit a service before the embedding executes any of its effects.
    /// Admission validates inputs, output capacity, the host mutation bound and
    /// all execution limits. Until completion, other execution actions fail
    /// with `OpaqueAlreadyPending`. Suspension retains the admitted request.
    /// Its execution ID remains consumed even if the service later fails.
    pub fn prepare_opaque(
        &mut self,
        execution: OpaqueExecutionId,
        descriptor: &OpaqueIntrinsic,
        arguments: &[BitVector],
    ) -> Result<(), ReferenceError> {
        self.ensure_no_pending_opaque()?;
        descriptor
            .validate(arguments.len())
            .map_err(ReferenceError::InvalidOpaqueDescriptor)?;
        if self.opaque_executions.contains(&execution) {
            return Err(ReferenceError::DuplicateOpaqueExecution { execution });
        }
        self.ensure_limit(
            ExecutionLimit::OpaqueInvocations,
            self.opaque_executions.len(),
            1,
            self.config.max_opaque_invocations,
        )?;
        self.ensure_limit(
            ExecutionLimit::OpaqueOutputs,
            0,
            descriptor.outputs.len(),
            self.config.max_opaque_outputs,
        )?;
        for (index, (input, value)) in descriptor.inputs.iter().zip(arguments).enumerate() {
            match input.width {
                OpaqueBitWidth::Exact(bits) => expect_width("opaque input", bits, value)?,
                OpaqueBitWidth::Range { min, max }
                    if value.bits() >= min && value.bits() <= max => {}
                OpaqueBitWidth::Range { min, .. } => {
                    return Err(ReferenceError::WidthMismatch {
                        surface: "opaque ranged input",
                        expected: min,
                        actual: value.bits(),
                    })
                }
                OpaqueBitWidth::Unknown => {
                    return Err(ReferenceError::UnsupportedOpaqueWidth { input: index })
                }
                _ => return Err(ReferenceError::UnsupportedOpaqueWidth { input: index }),
            }
        }
        for output in &descriptor.outputs {
            validate_domain_width("opaque output", output.bits)?;
        }
        self.preflight_action(false)?;
        let invocation = OpaqueInvocation {
            execution,
            descriptor,
            arguments,
        };
        let bound = self.environment.opaque_effect_bound(invocation)?;
        if let Some(bound) = bound {
            self.ensure_limit(
                ExecutionLimit::StateDeltas,
                self.state_delta.mutation_count(),
                bound,
                self.config.max_state_deltas,
            )?;
        }
        let memory_trace_bound = self.environment.opaque_memory_trace_bound(invocation);
        if let Some(bound) = memory_trace_bound {
            self.ensure_limit(
                ExecutionLimit::Events,
                self.retained_event_count(),
                bound.saturating_add(1),
                self.config.max_events,
            )?;
        }
        self.opaque_executions.insert(execution);
        self.pending_opaque = Some(PendingOpaque {
            execution,
            descriptor: descriptor.clone(),
            arguments: arguments.to_vec(),
            bound,
            memory_trace_bound,
        });
        Ok(())
    }

    /// The admitted request; accessing it never invokes the environment.
    pub fn pending_opaque(&self) -> Option<OpaqueInvocation<'_>> {
        self.pending_opaque.as_ref().map(PendingOpaque::invocation)
    }

    /// Accept the result of the admitted service exactly once, without invoking
    /// it again or repeating admission. The embedding must report its committed
    /// effects, including effects before an architectural fault. An invalid
    /// report or host failure consumes the request and cannot be retried with
    /// the same execution ID. External effects are never rolled back here.
    pub fn complete_opaque(
        &mut self,
        execution: OpaqueExecutionId,
        result: Result<OpaqueResult, EnvironmentError>,
    ) -> Result<Vec<BitVector>, ReferenceError> {
        self.complete_opaque_observed(execution, result.map(Into::into))
    }

    /// Complete a prepared service and include its admitted memory trace.
    pub fn complete_opaque_observed(
        &mut self,
        execution: OpaqueExecutionId,
        result: Result<ObservedOpaqueResult, EnvironmentError>,
    ) -> Result<Vec<BitVector>, ReferenceError> {
        let expected = self
            .pending_opaque
            .as_ref()
            .ok_or(ReferenceError::NoPendingOpaque)?
            .execution;
        if execution != expected {
            return Err(ReferenceError::OpaqueCompletionMismatch {
                expected,
                actual: execution,
            });
        }
        let PendingOpaque {
            execution,
            descriptor,
            arguments,
            bound,
            memory_trace_bound,
        } = self
            .pending_opaque
            .take()
            .ok_or(ReferenceError::NoPendingOpaque)?;
        // A traced service can already have made writes by completion time.
        // Keep that boundary visible if any part of its report is invalid.
        let prior_unreported = self.unreported_memory_effects;
        self.unreported_memory_effects |= memory_trace_bound.is_some();
        let ObservedOpaqueResult {
            result: report,
            memory_trace,
        } = result?;
        self.unreported_memory_effects |= memory_trace.is_some();
        let observed_reads = validate_opaque_memory_trace(
            memory_trace.as_ref(),
            memory_trace_bound,
            report.effects.as_ref(),
            &descriptor,
            report.fault.is_some(),
        )?;
        let outputs = report.outputs;
        if outputs.len() > descriptor.outputs.len()
            || report.fault.is_none() && outputs.len() != descriptor.outputs.len()
        {
            return Err(ReferenceError::OpaqueOutputArity {
                expected: descriptor.outputs.len(),
                actual: outputs.len(),
            });
        }
        for (output, declared) in outputs.iter().zip(&descriptor.outputs) {
            expect_width("opaque output", declared.bits, output)?;
        }
        if let Some(fault) = &report.fault
            && (matches!(
                descriptor.faults,
                architectura_core::OpaqueFaultBehavior::None
            ) || !matches!(
                fault,
                EnvironmentError::ArchitecturalFault { .. }
                    | EnvironmentError::ArchitecturalValueFault { .. }
                    | EnvironmentError::ArchitecturalMemoryFault { .. }
            ))
        {
            return Err(ReferenceError::InvalidOpaqueEffects(
                "exit is not an admitted architectural fault",
            ));
        }
        if let Some(effects) = &report.effects {
            let count = effects.mutation_count();
            if bound.is_none_or(|bound| count > bound) {
                return Err(ReferenceError::InvalidOpaqueEffects(
                    "mutations exceed the preflight bound",
                ));
            }
            for delta in &effects.registers {
                expect_width(
                    "opaque register mutation",
                    delta.register.bits,
                    &delta.value,
                )?;
                if let Some(previous) = &delta.previous {
                    expect_width(
                        "previous opaque register value",
                        delta.register.bits,
                        previous,
                    )?;
                }
                let admitted = descriptor.registers.iter().any(|effect| {
                    use architectura_core::{
                        OpaqueRegisterEffectKind as K, OpaqueRegisterTarget as T,
                    };
                    !matches!(effect.effect, K::Read | K::Preserved)
                        && match effect.target {
                            T::AllArchitecturalState => true,
                            T::AllFlags => {
                                delta.register.id.role == architectura_core::RegisterRole::Flag
                            }
                            T::Storage(id) => id == delta.register.id,
                            T::AllRegisters => {
                                delta.register.id.role != architectura_core::RegisterRole::Flag
                            }
                            T::Slice(register) | T::Flag(register) => register == delta.register,
                            _ => false,
                        }
                });
                if !admitted {
                    return Err(ReferenceError::InvalidOpaqueEffects(
                        "register mutation is outside the descriptor",
                    ));
                }
            }
            if !effects.memory.is_empty() && !descriptor.may_write_memory() {
                return Err(ReferenceError::InvalidOpaqueEffects(
                    "non-writing descriptor reported a store",
                ));
            }
            if (!effects.reservation_clears.is_empty()
                || !effects.reservation_establishes.is_empty())
                && !descriptor.registers.iter().any(|effect| {
                    matches!(
                        effect.target,
                        architectura_core::OpaqueRegisterTarget::AllArchitecturalState
                    ) && matches!(
                        effect.effect,
                        architectura_core::OpaqueRegisterEffectKind::ConservativeClobber
                    )
                })
            {
                return Err(ReferenceError::InvalidOpaqueEffects(
                    "undeclared local-monitor mutation",
                ));
            }
            for delta in &effects.memory {
                delta
                    .request
                    .validate()
                    .map_err(ReferenceError::InvalidMemoryContract)?;
                expect_width(
                    "opaque store address",
                    delta.request.address_width_bits,
                    &delta.address,
                )?;
                expect_width(
                    "opaque store value",
                    delta.request.data_width_bits,
                    &delta.value,
                )?;
                if let Some(previous) = &delta.previous {
                    expect_width(
                        "previous opaque store value",
                        delta.request.data_width_bits,
                        previous,
                    )?;
                }
            }
            self.state_delta
                .registers
                .extend(effects.registers.iter().cloned());
            self.state_delta
                .memory
                .extend(effects.memory.iter().cloned());
            self.state_delta
                .reservation_clears
                .extend(effects.reservation_clears.iter().copied());
            self.state_delta
                .reservation_establishes
                .extend(effects.reservation_establishes.iter().cloned());
            self.stats.register_writes += effects.registers.len();
            self.stats.memory_writes += effects.memory.len();
            self.stats.reservation_clears += effects.reservation_clears.len();
            self.stats.reservation_establishes += effects.reservation_establishes.len();
        } else if bound.is_some() {
            return Err(ReferenceError::InvalidOpaqueEffects(
                "bounded service omitted its mutation report",
            ));
        }
        self.commit_event(ExecutionEvent::Opaque {
            execution,
            descriptor,
            arguments,
            outputs: outputs.clone(),
            effects: report.effects,
            fault: report.fault.clone(),
            memory_trace,
        });
        self.stats.opaque_invocations += 1;
        self.stats.memory_reads += observed_reads;
        self.unreported_memory_effects = prior_unreported;
        if let Some(fault) = report.fault {
            return Err(ReferenceError::Environment(fault));
        }
        Ok(outputs)
    }

    pub fn invoke_opaque(
        &mut self,
        execution: OpaqueExecutionId,
        descriptor: &OpaqueIntrinsic,
        arguments: &[BitVector],
    ) -> Result<Vec<BitVector>, ReferenceError> {
        self.prepare_opaque(execution, descriptor, arguments)?;
        self.invoke_prepared_opaque()
    }

    pub(crate) fn invoke_prepared_opaque(&mut self) -> Result<Vec<BitVector>, ReferenceError> {
        let invocation = self
            .pending_opaque
            .as_ref()
            .ok_or(ReferenceError::NoPendingOpaque)?
            .invocation();
        let execution = invocation.execution;
        let report = self.environment.invoke_opaque_observed(invocation);
        self.complete_opaque_observed(execution, report)
    }

    pub fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, ReferenceError> {
        validate_fp_request(request)?;
        self.preflight_action(false)?;
        let value = self.environment.evaluate_fp(request)?;
        expect_width("floating-point result", request.output_bits(), &value)?;
        self.commit_event(ExecutionEvent::FloatingPoint {
            request: request.clone(),
            value: value.clone(),
        });
        self.stats.fp_invocations += 1;
        Ok(value)
    }

    /// The same request, answered with the IEEE exception status alongside the
    /// value. The recorded event is the ordinary floating-point one: the status
    /// is an extra output of the same operation, not a second operation.
    pub fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), ReferenceError> {
        validate_fp_request(request)?;
        self.preflight_action(false)?;
        let (value, status) = self.environment.evaluate_fp_with_status(request)?;
        expect_width("floating-point result", request.output_bits(), &value)?;
        self.commit_event(ExecutionEvent::FloatingPoint {
            request: request.clone(),
            value: value.clone(),
        });
        self.stats.fp_invocations += 1;
        Ok((value, status))
    }

    /// Charge a pure node that creates no event. Phase-2 fragment execution uses
    /// this before evaluating each concrete SSA definition.
    pub fn charge_pure_step(&mut self) -> Result<(), ReferenceError> {
        self.ensure_no_pending_opaque()?;
        self.ensure_limit(
            ExecutionLimit::Steps,
            self.stats.steps,
            1,
            self.config.max_steps,
        )?;
        self.stats.steps += 1;
        Ok(())
    }

    /// Return the recorded prefix. Clients must complete any pending opaque
    /// service before treating this as a complete instruction outcome; dropping
    /// its admission does not cancel or undo external service effects.
    pub fn finish(self) -> ExecutionOutcome {
        ExecutionOutcome {
            events: self.events,
            arm64_asimd_memory_attempts: self.arm64_asimd_memory_attempts,
            arm64_translation_attempts: self.arm64_translation_attempts,
            state_delta: self.state_delta,
            stats: self.stats,
            unreported_memory_effects: self.unreported_memory_effects,
        }
    }

    fn prepare_memory_observations(
        &self,
        request: &MemoryAccessRequest,
        kind: MemoryAccessKind,
    ) -> Result<MemoryObservations, ReferenceError> {
        let bound = match kind {
            MemoryAccessKind::Load => self.environment.load_memory_observation_bound(request),
            MemoryAccessKind::Store => self.environment.memory_observation_bound(request),
        };
        if let Some(bound) = bound {
            self.ensure_limit(
                ExecutionLimit::Events,
                self.memory_observation_count,
                bound.saturating_add(1),
                self.config.max_events,
            )?;
        }
        Ok(MemoryObservations {
            bound,
            ..MemoryObservations::default()
        })
    }

    fn record_memory_observations(
        &mut self,
        observations: MemoryObservations,
        kind: MemoryAccessKind,
        address: &BitVector,
        request: &MemoryAccessRequest,
        error: Option<&EnvironmentError>,
    ) -> Result<(), ReferenceError> {
        if observations.bound.is_none() {
            return Ok(());
        }
        if observations.overflowed {
            self.unreported_memory_effects = true;
            return Err(EnvironmentError::failure(
                "memory observations",
                "environment exceeded its declared observation bound",
            )
            .into());
        }
        let asimd = request.aarch64_asimd_access.is_some() || !observations.observations.is_empty();
        if asimd || observations.translation.is_some() {
            self.memory_observation_count += observations.auxiliary_count() + 1;
        }
        if let Some(walk) = observations.translation {
            self.arm64_translation_attempts
                .push(Aarch64TranslationAttempt {
                    preceding_events: self.events.len(),
                    request: request.clone(),
                    walk,
                    error: error.cloned(),
                });
        }
        if asimd {
            self.arm64_asimd_memory_attempts
                .push(Aarch64AsimdMemoryAttempt {
                    preceding_events: self.events.len(),
                    kind,
                    address: address.clone(),
                    request: request.clone(),
                    observations: observations.observations,
                    error: error.cloned(),
                });
        }
        Ok(())
    }

    fn ensure_no_pending_opaque(&self) -> Result<(), ReferenceError> {
        if self.pending_opaque.is_some() {
            Err(ReferenceError::OpaqueAlreadyPending)
        } else {
            Ok(())
        }
    }

    fn preflight_action(&self, state_delta: bool) -> Result<(), ReferenceError> {
        self.ensure_no_pending_opaque()?;
        self.ensure_limit(
            ExecutionLimit::Steps,
            self.stats.steps,
            1,
            self.config.max_steps,
        )?;
        self.ensure_limit(
            ExecutionLimit::Events,
            self.retained_event_count(),
            1,
            self.config.max_events,
        )?;
        if state_delta {
            self.ensure_limit(
                ExecutionLimit::StateDeltas,
                self.state_delta.mutation_count(),
                1,
                self.config.max_state_deltas,
            )?;
        }
        Ok(())
    }

    fn commit_event(&mut self, event: ExecutionEvent) {
        if let ExecutionEvent::Opaque {
            memory_trace: Some(trace),
            ..
        } = &event
        {
            self.stats.opaque_memory_accesses += trace.effect_count();
        }
        self.events.push(event);
        self.stats.events += 1;
        self.stats.steps += 1;
    }

    fn retained_event_count(&self) -> usize {
        self.events
            .len()
            .saturating_add(self.stats.opaque_memory_accesses)
    }

    fn ensure_limit(
        &self,
        resource: ExecutionLimit,
        current: usize,
        extra: usize,
        limit: usize,
    ) -> Result<(), ReferenceError> {
        if current
            .checked_add(extra)
            .is_some_and(|total| total <= limit)
        {
            Ok(())
        } else {
            Err(ReferenceError::LimitExceeded { resource, limit })
        }
    }
}

fn validate_opaque_memory_trace(
    trace: Option<&OpaqueMemoryTrace>,
    bound: Option<usize>,
    effects: Option<&StateDelta>,
    descriptor: &OpaqueIntrinsic,
    faulted: bool,
) -> Result<usize, ReferenceError> {
    let invalid = ReferenceError::InvalidOpaqueEffects;
    let (trace, bound) = match (trace, bound) {
        (None, None) => return Ok(0),
        (Some(trace), Some(bound)) => (trace, bound),
        _ => return Err(invalid("memory trace does not match admission")),
    };
    if trace.effect_count() > bound {
        return Err(invalid("memory trace exceeds the admitted bound"));
    }
    if trace.effect_count() != 0
        && matches!(
            descriptor.memory,
            architectura_core::OpaqueMemoryBehavior::None
        )
    {
        return Err(invalid("non-memory descriptor reported memory accesses"));
    }
    #[cfg(feature = "arm64-semantics")]
    if let super::OpaqueMemoryOrder::Aarch64GcsCompareExchange(event) = trace.order {
        if !trace.accesses.is_empty()
            || descriptor.identity.name != "aarch64.system.gcsss1.binding"
            || descriptor.identity.revision != 0
            || !descriptor.may_read_memory()
            || !descriptor.may_write_memory()
        {
            return Err(invalid("invalid GCSSS1 compare-exchange trace"));
        }
        return validate_gcs_compare_exchange(event, effects, faulted);
    }
    let switch_backing = if let super::OpaqueMemoryOrder::Aarch64GcsStackSwitch {
        backing_write_address,
        synchronized,
    } = trace.order
    {
        if descriptor.identity.name != "aarch64.system.gcsss2.binding"
            || descriptor.identity.revision != 1
            || trace.accesses.len() > 2
            || trace
                .accesses
                .first()
                .is_some_and(|access| access.kind != MemoryAccessKind::Load)
            || trace.accesses.get(1).is_some_and(|access| {
                access.kind != MemoryAccessKind::Store
                    || access.outcome.is_ok() != backing_write_address.is_some()
            })
            || (trace.accesses.len() == 2 && trace.accesses[0].outcome.is_err())
            || (backing_write_address.is_some() && trace.accesses.len() != 2)
            || (synchronized
                && (faulted
                    || backing_write_address.is_none()
                    || !effects.is_some_and(|delta| delta.registers.len() == 1)))
        {
            return Err(invalid("invalid GCSSS2 attempt trace"));
        }
        backing_write_address
    } else {
        None
    };
    let mut writes = effects.into_iter().flat_map(|delta| &delta.memory);
    let mut reads = 0;
    for access in &trace.accesses {
        let event_kind = match access.kind {
            MemoryAccessKind::Load if descriptor.may_read_memory() => {
                architectura_core::MemoryEventKind::Read
            }
            MemoryAccessKind::Store if descriptor.may_write_memory() => {
                architectura_core::MemoryEventKind::Write
            }
            _ => return Err(invalid("memory trace access is outside the descriptor")),
        };
        access
            .request
            .validate_for(event_kind)
            .map_err(ReferenceError::InvalidMemoryContract)?;
        let value = access.outcome.as_ref().ok();
        validate_memory_request(&access.virtual_address, &access.request, value)?;
        expect_width(
            "opaque logical address",
            access.request.address_width_bits,
            &access.logical_address,
        )?;
        match (&access.kind, &access.outcome) {
            (MemoryAccessKind::Load, Ok(_)) => reads += 1,
            (MemoryAccessKind::Store, Ok(value)) => {
                if !writes.next().is_some_and(|write| {
                    observed_write_address_matches(
                        &write.address,
                        &access.virtual_address,
                        switch_backing,
                    ) && write.request == access.request
                        && &write.value == value
                }) {
                    return Err(invalid(
                        "memory trace write differs from the mutation report",
                    ));
                }
            }
            (kind, Err(EnvironmentError::ArchitecturalMemoryFault { access, .. }))
                if kind == access => {}
            (
                _,
                Err(
                    EnvironmentError::ArchitecturalFault { .. }
                    | EnvironmentError::ArchitecturalValueFault { .. },
                ),
            ) => {}
            _ => return Err(invalid("memory trace reports an invalid access outcome")),
        }
    }
    if writes.next().is_some() {
        return Err(invalid("memory trace omitted a committed write"));
    }
    Ok(reads)
}

#[cfg(feature = "arm64-semantics")]
fn validate_gcs_compare_exchange(
    event: Option<super::OpaqueGcsCompareExchange>,
    effects: Option<&StateDelta>,
    faulted: bool,
) -> Result<usize, ReferenceError> {
    let invalid = ReferenceError::InvalidOpaqueEffects;
    let effects = effects.ok_or_else(|| invalid("missing GCSSS1 mutation report"))?;
    let data_writes = effects
        .memory
        .iter()
        .filter(|write| write.request.class != architectura_core::MemoryAccessClass::PageTable);
    let mut data_writes = data_writes.peekable();
    let Some(event) = event else {
        return if data_writes.peek().is_none() {
            Ok(0)
        } else {
            Err(invalid("data write without a GCSSS1 transaction"))
        };
    };
    let request = event.request();
    request
        .validate_event(event.descriptor())
        .map_err(ReferenceError::InvalidMemoryContract)?;
    if !event.valid_write(faulted)
        || !event.logical_address.is_multiple_of(8)
        || !event.location.virtual_address.is_multiple_of(8)
        || !event.location.backing_address.is_multiple_of(8)
    {
        return Err(invalid("invalid GCSSS1 compare-exchange outcome"));
    }
    match (event.written, data_writes.next(), data_writes.next()) {
        (None, None, None) => {}
        (Some(value), Some(delta), None)
            if observed_write_address_matches(
                &delta.address,
                &BitVector::from_u64(event.location.virtual_address, 64).unwrap(),
                Some(event.location.backing_address),
            ) && delta.request == request
                && delta.value.bits() == 64
                && delta.value.low_u64() == value
                && delta.previous.as_ref().is_some_and(|previous| {
                    previous.bits() == 64 && Some(previous.low_u64()) == event.observed
                }) => {}
        _ => {
            return Err(invalid(
                "GCSSS1 atomic write differs from the mutation report",
            ))
        }
    }
    Ok(usize::from(event.observed.is_some()))
}

fn observed_write_address_matches(
    delta_address: &BitVector,
    virtual_address: &BitVector,
    backing_address: Option<u64>,
) -> bool {
    if let Some(backing) = backing_address {
        delta_address.bits() == 64 && delta_address.low_u64() == backing
    } else {
        delta_address == virtual_address
    }
}

pub(super) fn validate_store_progress(
    address: &BitVector,
    value: &BitVector,
    request: &MemoryAccessRequest,
    bound: u16,
    progress: &MemoryStoreProgress,
) -> Result<Vec<MemoryDelta>, ReferenceError> {
    use architectura_core::{BinOp, MemoryEndian};
    let invalid = ReferenceError::InvalidMemoryStoreProgress;
    if progress.writes.len() > usize::from(bound) {
        return Err(invalid("fragment count exceeds the admitted bound"));
    }
    if progress.fault.as_ref().is_some_and(|fault| {
        !matches!(
            fault,
            EnvironmentError::ArchitecturalMemoryFault {
                access: MemoryAccessKind::Store,
                ..
            }
        )
    }) {
        return Err(invalid(
            "partial completion requires an architectural store fault",
        ));
    }
    let bytes = request.data_width_bits / 8;
    if let Some(EnvironmentError::ArchitecturalMemoryFault {
        aarch64_asimd_access: Some(access),
        ..
    }) = &progress.fault
        && (request.aarch64_asimd_access.is_none() || access.offset_bytes >= bytes)
    {
        return Err(invalid("invalid AArch64 structured byte fault provenance"));
    }
    let mut covered = vec![false; usize::from(bytes)];
    let mut writes = Vec::with_capacity(progress.writes.len());
    for fragment in &progress.writes {
        if fragment.width_bits == 0 || fragment.width_bits % 8 != 0 {
            return Err(invalid(
                "fragment width must be a positive whole number of bytes",
            ));
        }
        let end = u32::from(fragment.offset_bytes) + u32::from(fragment.width_bits / 8);
        if end > u32::from(bytes) {
            return Err(invalid("fragment lies outside the original transfer"));
        }
        if fragment.aarch64_asimd_access.is_some_and(|access| {
            request.aarch64_asimd_access.is_none()
                || fragment.width_bits != 8
                || access.offset_bytes != fragment.offset_bytes
        }) {
            return Err(invalid("invalid AArch64 structured byte provenance"));
        }
        for cell in &mut covered[usize::from(fragment.offset_bytes)..end as usize] {
            if *cell {
                return Err(invalid("fragment footprints overlap"));
            }
            *cell = true;
        }
        if let Some(previous) = &fragment.previous {
            expect_width("previous store fragment", fragment.width_bits, previous)?;
        }
        let offset = BitVector::from_u64(u64::from(fragment.offset_bytes), address.bits())?;
        let fragment_address = crate::reference::evaluate_binop(BinOp::Add, address, &offset)?;
        let value_offset = match request.endian {
            MemoryEndian::Little => u32::from(fragment.offset_bytes) * 8,
            MemoryEndian::Big => u32::from(request.data_width_bits) - end * 8,
            _ => unreachable!("validated progress plan"),
        };
        let mut footprint = request.clone();
        footprint.data_width_bits = fragment.width_bits;
        // A physical write fragment is not a new architectural element.
        // The root request on MemoryStoreProgress retains the group metadata.
        footprint.structured_store_member = None;
        footprint.aarch64_asimd_access = None;
        writes.push(MemoryDelta {
            address: fragment_address,
            request: footprint,
            previous: fragment.previous.clone(),
            value: value.extract_range(value_offset, fragment.width_bits)?,
            aarch64_asimd_access: fragment.aarch64_asimd_access,
        });
    }
    if progress.fault.is_none() && covered.iter().any(|cell| !cell) {
        return Err(invalid(
            "successful store did not cover the entire transfer",
        ));
    }
    Ok(writes)
}

fn validate_memory_request(
    address: &BitVector,
    request: &MemoryAccessRequest,
    value: Option<&BitVector>,
) -> Result<(), ReferenceError> {
    request
        .validate()
        .map_err(ReferenceError::InvalidMemoryContract)?;
    validate_domain_width("memory address", request.address_width_bits)?;
    validate_domain_width("memory data", request.data_width_bits)?;
    expect_width("memory address", request.address_width_bits, address)?;
    if let Some(value) = value {
        expect_width("memory store", request.data_width_bits, value)?;
    }
    Ok(())
}

fn validate_choice_spec(
    spec: ChoiceSpec,
    context: ChoiceContext,
) -> Result<Option<ChoiceCacheKey>, ReferenceError> {
    if !(1..=MAX_VALUE_BITS).contains(&spec.request.bits) {
        return Err(ReferenceError::Choice(ChoiceBoundary::InvalidWidth {
            id: spec.id,
            bits: spec.request.bits,
        }));
    }
    let cache = match (spec.request.scope, spec.request.correlation) {
        (ChoiceScope::FreshPerObservation | ChoiceScope::ProducedValue, None) => None,
        (ChoiceScope::InstructionExecution, Some(key)) => Some(ChoiceCacheKey::Instruction(
            context.instruction_execution,
            key,
        )),
        (ChoiceScope::ExecutionSession, Some(key)) => {
            Some(ChoiceCacheKey::Session(context.session, key))
        }
        (ChoiceScope::MachineProfile, Some(key)) => {
            Some(ChoiceCacheKey::Machine(context.machine_profile, key))
        }
        (ChoiceScope::ExternallySupplied, Some(key)) => Some(ChoiceCacheKey::External(key)),
        (
            ChoiceScope::InstructionExecution
            | ChoiceScope::ExecutionSession
            | ChoiceScope::MachineProfile
            | ChoiceScope::ExternallySupplied,
            None,
        ) => {
            return Err(ReferenceError::Choice(
                ChoiceBoundary::MissingCorrelationKey { id: spec.id },
            ))
        }
        (_, Some(_)) => {
            return Err(ReferenceError::Choice(
                ChoiceBoundary::UnexpectedCorrelationKey { id: spec.id },
            ))
        }
        _ => {
            return Err(ReferenceError::Choice(ChoiceBoundary::UnsupportedScope {
                id: spec.id,
            }))
        }
    };
    validate_choice_domain(spec)?;
    Ok(cache)
}

fn validate_choice_domain(spec: ChoiceSpec) -> Result<(), ReferenceError> {
    let id = spec.id;
    let bits = spec.request.bits;
    match spec.request.domain {
        ChoiceDomainRef::Any => Ok(()),
        ChoiceDomainRef::Masked {
            known_zero,
            known_one,
        } => {
            let zero = choice_constant(id, bits, known_zero)?;
            let one = choice_constant(id, bits, known_one)?;
            if zero
                .limbs()
                .iter()
                .zip(one.limbs())
                .any(|(&a, &b)| a & b != 0)
            {
                Err(ReferenceError::Choice(
                    ChoiceBoundary::ConflictingKnownBits { id },
                ))
            } else {
                Ok(())
            }
        }
        ChoiceDomainRef::UnsignedRange { min, max } => {
            let min = choice_constant(id, bits, min)?;
            let max = choice_constant(id, bits, max)?;
            if min.unsigned_cmp(&max)?.is_gt() {
                Err(ReferenceError::Choice(ChoiceBoundary::ReversedRange { id }))
            } else {
                Ok(())
            }
        }
        ChoiceDomainRef::Finite(values) => {
            if values.is_empty() {
                return Err(ReferenceError::Choice(ChoiceBoundary::EmptyFiniteDomain {
                    id,
                }));
            }
            for value in values {
                choice_constant(id, bits, value.limbs)?;
            }
            Ok(())
        }
        _ => Err(ReferenceError::Choice(ChoiceBoundary::UnsupportedDomain {
            id,
        })),
    }
}

fn validate_choice_value(spec: ChoiceSpec, value: &BitVector) -> Result<(), ReferenceError> {
    expect_width("choice value", spec.request.bits, value)?;
    let accepted = match spec.request.domain {
        ChoiceDomainRef::Any => true,
        ChoiceDomainRef::Masked {
            known_zero,
            known_one,
        } => value.limbs().iter().enumerate().all(|(index, &limb)| {
            let zero = known_zero.get(index).copied().unwrap_or(0);
            let one = known_one.get(index).copied().unwrap_or(0);
            limb & zero == 0 && limb & one == one
        }),
        ChoiceDomainRef::UnsignedRange { min, max } => {
            let min = choice_constant(spec.id, value.bits(), min)?;
            let max = choice_constant(spec.id, value.bits(), max)?;
            value.unsigned_cmp(&min)?.is_ge() && value.unsigned_cmp(&max)?.is_le()
        }
        ChoiceDomainRef::Finite(values) => values
            .iter()
            .map(|alternative| choice_alternative(spec.id, value.bits(), alternative))
            .collect::<Result<Vec<_>, _>>()?
            .iter()
            .any(|candidate| candidate == value),
        _ => {
            return Err(ReferenceError::Choice(ChoiceBoundary::UnsupportedDomain {
                id: spec.id,
            }))
        }
    };
    if accepted {
        Ok(())
    } else {
        Err(ReferenceError::Choice(ChoiceBoundary::ValueOutsideDomain {
            id: spec.id,
        }))
    }
}

fn choice_alternative(
    id: ChoiceId,
    bits: u16,
    alternative: &ChoiceAlternativeRef<'_>,
) -> Result<BitVector, ReferenceError> {
    choice_constant(id, bits, alternative.limbs)
}

fn choice_constant(id: ChoiceId, bits: u16, limbs: &[u64]) -> Result<BitVector, ReferenceError> {
    BitVector::from_limbs(bits, limbs)
        .map_err(|_| ReferenceError::Choice(ChoiceBoundary::NonCanonicalDomain { id }))
}

fn validate_fp_request(request: &FloatingPointRequest) -> Result<(), ReferenceError> {
    validate_domain_width("floating-point output", request.output_bits())?;
    match request {
        FloatingPointRequest::Binary {
            left, right, bits, ..
        } => {
            expect_width("floating-point operand", *bits, left)?;
            expect_width("floating-point operand", *bits, right)
        }
        FloatingPointRequest::FusedMultiplyAdd {
            left,
            right,
            addend,
            bits,
            ..
        } => {
            expect_width("floating-point operand", *bits, left)?;
            expect_width("floating-point operand", *bits, right)?;
            expect_width("floating-point operand", *bits, addend)
        }
        FloatingPointRequest::Unary { value, bits, .. }
        | FloatingPointRequest::Compare {
            left: value, bits, ..
        } => {
            expect_width("floating-point operand", *bits, value)?;
            if let FloatingPointRequest::Compare { right, .. } = request {
                expect_width("floating-point operand", *bits, right)?;
            }
            Ok(())
        }
        FloatingPointRequest::Convert {
            value, from_bits, ..
        } => expect_width("floating-point conversion input", *from_bits, value),
        FloatingPointRequest::ToInteger { value, .. } => {
            validate_domain_width("floating-point input", value.bits())
        }
        FloatingPointRequest::FromInteger { value, .. } => {
            validate_domain_width("integer FP input", value.bits())
        }
    }
}

fn validate_domain_width(surface: &'static str, bits: u16) -> Result<(), ReferenceError> {
    if (1..=MAX_VALUE_BITS).contains(&bits) {
        Ok(())
    } else {
        Err(ReferenceError::WidthMismatch {
            surface,
            expected: MAX_VALUE_BITS,
            actual: bits,
        })
    }
}

fn expect_width(
    surface: &'static str,
    expected: u16,
    value: &BitVector,
) -> Result<(), ReferenceError> {
    if value.bits() == expected {
        Ok(())
    } else {
        Err(ReferenceError::WidthMismatch {
            surface,
            expected,
            actual: value.bits(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use architectura_core::{
        ChoiceDomain, ChoiceKind, ChoiceScope, ChoiceTemplate, FpOp, MemoryEndian, OpaqueIntrinsic,
        RegisterId, RoundMode,
    };

    use crate::reference::environment::{
        ChoiceEnvironment, FloatingPointEnvironment, MemoryEnvironment, OpaqueEnvironment,
        RegisterEnvironment,
    };

    use super::*;

    #[derive(Default)]
    struct TestEnvironment {
        registers: BTreeMap<(RegisterId, u16), BitVector>,
        choice_calls: usize,
        opaque_calls: usize,
        next_choice: u64,
    }

    impl RegisterEnvironment for TestEnvironment {
        fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
            self.registers
                .get(&(register.id, register.bits))
                .cloned()
                .ok_or_else(|| EnvironmentError::unsupported("register", "uninitialized cell"))
        }

        fn write_register(
            &mut self,
            register: RegisterDesc,
            value: &BitVector,
            _policy: RegisterWritePolicy,
        ) -> Result<Option<BitVector>, EnvironmentError> {
            Ok(self
                .registers
                .insert((register.id, register.bits), value.clone()))
        }
    }

    impl MemoryEnvironment for TestEnvironment {
        fn load_memory(
            &mut self,
            _address: &BitVector,
            request: &MemoryAccessRequest,
        ) -> Result<BitVector, EnvironmentError> {
            BitVector::from_u64(0xa5, request.data_width_bits)
                .map_err(|error| EnvironmentError::failure("memory", error.to_string()))
        }

        fn store_memory(
            &mut self,
            _address: &BitVector,
            _value: &BitVector,
            _request: &MemoryAccessRequest,
        ) -> Result<Option<BitVector>, EnvironmentError> {
            Ok(None)
        }
    }

    impl ChoiceEnvironment for TestEnvironment {
        fn choose(
            &mut self,
            spec: ChoiceSpec,
            _context: ChoiceContext,
        ) -> Result<BitVector, EnvironmentError> {
            self.choice_calls += 1;
            self.next_choice += 1;
            BitVector::from_u64(self.next_choice, spec.request.bits)
                .map_err(|error| EnvironmentError::failure("choice", error.to_string()))
        }
    }

    impl OpaqueEnvironment for TestEnvironment {
        fn invoke_opaque(
            &mut self,
            invocation: OpaqueInvocation<'_>,
        ) -> Result<Vec<BitVector>, EnvironmentError> {
            self.opaque_calls += 1;
            invocation
                .descriptor
                .outputs
                .iter()
                .enumerate()
                .map(|(index, output)| {
                    BitVector::from_u64((index + 1) as u64, output.bits)
                        .map_err(|error| EnvironmentError::failure("opaque", error.to_string()))
                })
                .collect()
        }
    }

    impl FloatingPointEnvironment for TestEnvironment {
        fn evaluate_fp(
            &mut self,
            request: &FloatingPointRequest,
        ) -> Result<BitVector, EnvironmentError> {
            BitVector::zero(request.output_bits())
                .map_err(|error| EnvironmentError::failure("FP", error.to_string()))
        }
    }

    #[test]
    fn correlated_choices_call_the_environment_once_but_record_every_observation() {
        let key = ChoiceKey::new(0x55);
        let request = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::ExecutionSession,
            Some(key),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let mut environment = TestEnvironment::default();
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::default());
        let context = ChoiceContext {
            session: 7,
            ..ChoiceContext::default()
        };
        let first = session
            .choose(request.materialize(ChoiceId(1)), context)
            .unwrap();
        let second = session
            .choose(request.materialize(ChoiceId(2)), context)
            .unwrap();
        assert_eq!(first, second);
        let outcome = session.finish();
        assert_eq!(outcome.stats.choice_observations, 2);
        assert!(matches!(
            outcome.events[1],
            ExecutionEvent::Choice { cached: true, .. }
        ));
        assert_eq!(environment.choice_calls, 1);
    }

    #[test]
    fn suspended_sessions_retain_choice_cache_opaque_ids_and_deltas() {
        let request = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::ExecutionSession,
            Some(ChoiceKey::new(0x55)),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let context = ChoiceContext {
            session: 7,
            ..ChoiceContext::default()
        };
        let descriptor = OpaqueIntrinsic::legacy_multi("pair", 0, &[80, 128], &[], false);
        let register = RegisterDesc::physical(0, 0, 64);
        let mut environment = TestEnvironment::default();
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::default());
        let first = session
            .choose(request.materialize(ChoiceId(1)), context)
            .unwrap();
        session
            .invoke_opaque(OpaqueExecutionId(9), &descriptor, &[])
            .unwrap();
        session
            .write_register(
                register,
                &BitVector::from_u64(7, 64).unwrap(),
                RegisterWritePolicy::Default,
            )
            .unwrap();
        let state = session.suspend();
        assert_eq!(environment.opaque_calls, 1);
        let mut session = state.resume(&mut environment);
        assert_eq!(
            session
                .choose(request.materialize(ChoiceId(2)), context)
                .unwrap(),
            first
        );
        assert!(matches!(
            session.invoke_opaque(OpaqueExecutionId(9), &descriptor, &[]),
            Err(ReferenceError::DuplicateOpaqueExecution { .. })
        ));
        session
            .invoke_opaque(OpaqueExecutionId(10), &descriptor, &[])
            .unwrap();
        let outcome = session.finish();
        assert_eq!(outcome.stats.choice_observations, 2);
        assert_eq!(outcome.stats.opaque_invocations, 2);
        assert_eq!(outcome.state_delta.registers.len(), 1);
        assert!(matches!(
            outcome.events[3],
            ExecutionEvent::Choice { cached: true, .. }
        ));
        assert_eq!(environment.choice_calls, 1);
        assert_eq!(environment.opaque_calls, 2);
    }

    #[test]
    fn resuming_a_session_does_not_replenish_execution_limits() {
        let config = ExecutionConfig {
            max_steps: 2,
            ..ExecutionConfig::default()
        };
        let register = RegisterDesc::physical(0, 0, 64);
        let mut environment = TestEnvironment::default();
        let mut session = ExecutionSession::new(&mut environment, config);
        session.charge_pure_step().unwrap();
        session
            .write_register(
                register,
                &BitVector::from_u64(7, 64).unwrap(),
                RegisterWritePolicy::Default,
            )
            .unwrap();
        let mut session = session.suspend().resume(&mut environment);
        assert_eq!(session.config(), config);
        assert!(matches!(
            session.write_register(
                register,
                &BitVector::from_u64(9, 64).unwrap(),
                RegisterWritePolicy::Default
            ),
            Err(ReferenceError::LimitExceeded {
                resource: ExecutionLimit::Steps,
                ..
            })
        ));
        let outcome = session.finish();
        assert_eq!(outcome.stats.steps, 2);
        assert_eq!(outcome.events.len(), 1);
        assert_eq!(environment.registers[&(register.id, 64)].low_u64(), 7);
    }

    #[test]
    fn multi_output_opaque_is_exactly_one_environment_execution() {
        let descriptor = OpaqueIntrinsic::legacy_multi("pair", 0, &[80, 128], &[], false);
        let mut environment = TestEnvironment::default();
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::default());
        let outputs = session
            .invoke_opaque(OpaqueExecutionId(9), &descriptor, &[])
            .unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].bits(), 80);
        assert_eq!(outputs[1].bits(), 128);
        assert!(matches!(
            session.invoke_opaque(OpaqueExecutionId(9), &descriptor, &[]),
            Err(ReferenceError::DuplicateOpaqueExecution { .. })
        ));
        let outcome = session.finish();
        assert_eq!(outcome.stats.opaque_invocations, 1);
        assert_eq!(environment.opaque_calls, 1);
    }

    #[test]
    fn opaque_output_limit_rejects_before_invoking_the_environment() {
        let descriptor = OpaqueIntrinsic::legacy_multi("pair", 0, &[64, 64], &[], false);
        let mut environment = TestEnvironment::default();
        {
            let config = ExecutionConfig {
                max_opaque_outputs: 1,
                ..ExecutionConfig::default()
            };
            let mut session = ExecutionSession::new(&mut environment, config);
            assert!(matches!(
                session.invoke_opaque(OpaqueExecutionId(1), &descriptor, &[]),
                Err(ReferenceError::LimitExceeded {
                    resource: ExecutionLimit::OpaqueOutputs,
                    ..
                })
            ));
        }
        assert_eq!(environment.opaque_calls, 0);
    }

    #[test]
    fn limits_reject_before_environment_mutation() {
        let register = RegisterDesc::new(RegisterId::physical(0, 0), 64);
        let mut environment = TestEnvironment::default();
        let config = ExecutionConfig {
            max_events: 0,
            ..ExecutionConfig::default()
        };
        let mut session = ExecutionSession::new(&mut environment, config);
        assert!(matches!(
            session.write_register(
                register,
                &BitVector::from_u64(7, 64).unwrap(),
                RegisterWritePolicy::Default
            ),
            Err(ReferenceError::LimitExceeded {
                resource: ExecutionLimit::Events,
                ..
            })
        ));
        assert!(environment.registers.is_empty());
    }

    #[test]
    fn memory_and_fp_boundaries_retain_exact_contracts() {
        let request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            80,
            8,
            MemoryEndian::Little,
        );
        let address = BitVector::from_u64(0x1000, 64).unwrap();
        let mut environment = TestEnvironment::default();
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::default());
        assert_eq!(session.load_memory(&address, &request).unwrap().bits(), 80);
        let fp = FloatingPointRequest::Binary {
            op: FpOp::Add,
            left: BitVector::zero(128).unwrap(),
            right: BitVector::zero(128).unwrap(),
            bits: 128,
            round: RoundMode::Nearest,
        };
        assert_eq!(session.evaluate_fp(&fp).unwrap().bits(), 128);
        let outcome = session.finish();
        assert_eq!(outcome.events.len(), 2);
    }

    #[test]
    fn default_write_probe_refuses_and_records_nothing() {
        let request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            32,
            8,
            MemoryEndian::Little,
        );
        let address = BitVector::from_u64(0x1000, 64).unwrap();
        let mut environment = TestEnvironment::default();
        assert!(matches!(
            environment.probe_store_memory(&address, &request),
            Err(EnvironmentError::Unsupported {
                surface: "memory write probe",
                ..
            })
        ));
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::default());
        assert!(matches!(
            session.probe_store_memory(&address, &request),
            Err(ReferenceError::Environment(
                EnvironmentError::Unsupported { .. }
            ))
        ));
        let outcome = session.finish();
        assert!(outcome.events.is_empty());
        assert_eq!(outcome.stats.memory_write_probes, 0);
    }

    #[test]
    fn permitted_write_probe_records_an_event_and_stat_without_a_delta() {
        let request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            32,
            8,
            MemoryEndian::Little,
        );
        let address = BitVector::from_u64(0x1000, 64).unwrap();
        let mut environment = crate::reference::environment::ConcreteEnvironment::new();
        let mut session = ExecutionSession::new(&mut environment, ExecutionConfig::default());
        session.probe_store_memory(&address, &request).unwrap();
        let outcome = session.finish();
        assert!(matches!(
            outcome.events.as_slice(),
            [ExecutionEvent::MemoryWriteProbe { address: probed, request: probed_request }]
                if probed.low_u64() == 0x1000 && probed_request == &request
        ));
        assert_eq!(outcome.stats.memory_write_probes, 1);
        assert_eq!(outcome.stats.memory_writes, 0);
        assert!(outcome.state_delta.memory.is_empty());
        assert_eq!(
            environment.memory_byte(architectura_core::AddrSpace::Data, &address),
            None
        );
    }
}
