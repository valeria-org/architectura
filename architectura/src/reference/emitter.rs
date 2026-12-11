use core::fmt;

use architectura_core::{
    run_program_with_limits, Aarch64StructuredLoadDestinations, ArchManifest, ArchState, AtomicOp,
    BinOp, BinaryMode, ChoiceBindingError, ChoiceContext, ChoiceId, ChoiceRequest, CmpOp,
    ControlMapError, ControlTarget, DecodeTransitionIntent, FaultClass, FaultKind, FenceRequest,
    FpCmp, FpOp, FpUnOp, ImageReader, InsnView, IrEmitter, LiftCtx, LiftError, MemoryAccessRequest,
    MemoryEventContract, ModeProfile, OpaqueExecutionId, OpaqueIntrinsic, ProgressModel,
    ReduceKind, RegisterDesc, RegisterWritePolicy, ResourceLimits, RoundMode, SemEntry, SemProgram,
    SemanticControl, SemanticFidelity, SemanticSite, SemanticSiteRef, SemanticSiteRefinement,
    StaticRepeat, TransactionModel, UnOp,
};
use smallvec::SmallVec;

use crate::reference::{
    broadcast, evaluate_binop, evaluate_compare, evaluate_select, evaluate_unop, extract_element,
    insert_element, lut, mask_blend, shuffle_bytes, vector_binop, vector_compare, vector_reduce,
    vector_shift_var, vector_unop, AtomicMemoryOperation, BitVector, EnvironmentError,
    EvaluationError, ExecutionConfig, ExecutionEvent, ExecutionLimit, ExecutionOutcome,
    ExecutionSession, FloatingPointRequest, MemoryAccessKind, ReferenceEnvironment, ReferenceError,
    StateDelta, VectorShape,
};

/// A concrete value produced by the reference emitter.
///
/// The unavailable form is an internal propagation sentinel after the emitter
/// has retained its first typed error. It is deliberately visible through this
/// type so trait methods can remain total without inventing a concrete value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReferenceValue {
    bits: u16,
    concrete: Option<BitVector>,
}

impl ReferenceValue {
    fn concrete(value: BitVector) -> Self {
        Self {
            bits: value.bits(),
            concrete: Some(value),
        }
    }

    fn unavailable(bits: u16) -> Self {
        Self {
            bits,
            concrete: None,
        }
    }

    pub const fn bits(&self) -> u16 {
        self.bits
    }

    pub const fn as_bitvector(&self) -> Option<&BitVector> {
        self.concrete.as_ref()
    }

    pub fn into_bitvector(self) -> Option<BitVector> {
        self.concrete
    }
}

/// Deliberate limits of the independent concrete oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReferenceBoundary {
    FreshTemporary,
    FloatingPoint,
    Fence,
    AtomicReadModifyWrite,
    LoadExclusive,
    StoreExclusive,
    CompareExchange,
    ConditionalMemory,
    ControlValue,
}

/// First failure captured by a [`ReferenceEmitter`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReferenceEmitterError {
    Execution(ReferenceError),
    Unsupported {
        boundary: ReferenceBoundary,
        detail: &'static str,
    },
    UnavailableValue {
        surface: &'static str,
    },
    IdentifierExhausted {
        surface: &'static str,
    },
}

impl fmt::Display for ReferenceEmitterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Execution(error) => error.fmt(formatter),
            Self::Unsupported { boundary, detail } => {
                write!(
                    formatter,
                    "unsupported {boundary:?} reference boundary: {detail}"
                )
            }
            Self::UnavailableValue { surface } => {
                write!(
                    formatter,
                    "{surface} consumed an unavailable reference value"
                )
            }
            Self::IdentifierExhausted { surface } => {
                write!(
                    formatter,
                    "{surface} exhausted its deterministic identifier space"
                )
            }
        }
    }
}

impl std::error::Error for ReferenceEmitterError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Execution(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ReferenceError> for ReferenceEmitterError {
    fn from(error: ReferenceError) -> Self {
        Self::Execution(error)
    }
}

impl From<EvaluationError> for ReferenceEmitterError {
    fn from(error: EvaluationError) -> Self {
        Self::Execution(error.into())
    }
}

/// Configuration for one bounded emitter/VM execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenceEmitterConfig {
    pub execution: ExecutionConfig,
    pub control_limits: ResourceLimits,
    /// Base identities for architectural-choice correlation. The emitter owns
    /// and increments only the observation ordinal.
    pub choice_context: ChoiceContext,
    /// Execute an atomic read-modify-write as an ordinary load, apply, store.
    ///
    /// **This does not model atomicity, and enabling it is an assertion that
    /// nothing else can observe memory.** With no concurrent agent, an indivisible
    /// read-modify-write and a sequential load-modify-store produce the same final
    /// state, so the specialization is exact for a single-threaded oracle — and
    /// meaningless for anything else. It says nothing about ordering, and does not
    /// affect `fence`, which stays an explicit boundary.
    ///
    /// Off by default. The point of the default is that a caller who has not
    /// thought about concurrency gets the typed
    /// [`ReferenceBoundary::AtomicReadModifyWrite`] refusal rather than a
    /// plausible-looking answer.
    pub sequential_atomics: bool,
    /// Expand AES/SHA and/or x87 math opaques into authored IR.
    pub opaque_expansion: architectura_core::OpaqueExpansion,
}

impl Default for ReferenceEmitterConfig {
    fn default() -> Self {
        Self {
            execution: ExecutionConfig::STANDARD,
            control_limits: ResourceLimits::STANDARD,
            choice_context: ChoiceContext::default(),
            sequential_atomics: false,
            opaque_expansion: architectura_core::OpaqueExpansion::NONE,
        }
    }
}

/// Deterministic emitter-level events not represented by [`ExecutionOutcome`].
/// `External` entries refer into `ExecutionOutcome::events`, giving one order
/// that also includes faults, guarded suppression, and commit metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReferenceTraceEvent {
    External {
        event_index: usize,
    },
    Fault {
        kind: FaultKind,
    },
    /// Exact value delivered by a guest-service exception. Hardware trap error
    /// codes retain their separate guarded-fault representation.
    FaultWithValue {
        kind: FaultKind,
        value: BitVector,
    },
    GuardedFault {
        condition: BitVector,
        kind: FaultKind,
        taken: bool,
    },
    /// A guarded fault raised with an architectural error code (x86
    /// `#GP(selector)`), through `trap_if_with_error_code`.
    GuardedFaultWithErrorCode {
        condition: BitVector,
        kind: FaultKind,
        error_code: BitVector,
        taken: bool,
    },
    /// An explicit modeled-domain requirement (`IrEmitter::require`).
    /// `satisfied == false` ended execution with
    /// [`ReferenceCompletion::RequirementViolated`].
    Requirement {
        predicate: BitVector,
        reason: &'static str,
        satisfied: bool,
    },
    GuardedMemory {
        load: bool,
        condition: BitVector,
        request: MemoryAccessRequest,
        taken: bool,
    },
    /// A guarded write-permission probe; `taken == false` performed no check.
    GuardedWriteProbe {
        condition: BitVector,
        request: MemoryAccessRequest,
        taken: bool,
    },
    GuardedRegisterWrite {
        register: RegisterDesc,
        condition: BitVector,
        policy: RegisterWritePolicy,
        taken: bool,
    },
    /// A concrete memory environment selected an architectural exceptional exit before
    /// performing this access.
    MemoryFault {
        kind: FaultKind,
        access: MemoryAccessKind,
        ordinal: usize,
        address: BitVector,
        request: MemoryAccessRequest,
        aarch64_asimd_access: Option<super::Aarch64AsimdFaultAccess>,
    },
    /// An attempted load fault was reported to the graph; execution continued.
    SuppressedMemoryFault {
        kind: FaultKind,
        ordinal: usize,
        address: BitVector,
        request: MemoryAccessRequest,
        aarch64_asimd_access: Option<super::Aarch64AsimdFaultAccess>,
    },
    TransactionModel(TransactionModel),
    ProgressModel(ProgressModel),
    CommitCheckpoint {
        index: u32,
    },
}

/// Final semantic metadata retained alongside concrete events.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReferenceMetadata {
    pub transaction_model: TransactionModel,
    pub progress_model: ProgressModel,
    pub commit_checkpoints: u32,
    pub terminal_site: Option<SemanticSite>,
    pub fidelity: Option<SemanticFidelity>,
}

impl Default for ReferenceMetadata {
    fn default() -> Self {
        Self {
            transaction_model: TransactionModel::Restartable,
            progress_model: ProgressModel::Exact,
            commit_checkpoints: 0,
            terminal_site: None,
            fidelity: None,
        }
    }
}

pub type ConcreteControl = SemanticControl<BitVector>;

/// How concrete emission left the instruction behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReferenceExitSource {
    GuardedFault,
    UnconditionalFault,
    MemoryAccessFault,
    GuestServiceFault,
}

/// An architectural exceptional exit observed while executing emitter calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReferenceArchitecturalExit {
    pub kind: FaultKind,
    pub source: ReferenceExitSource,
    /// The error code the fault delivers, when it was raised through
    /// `trap_if_with_error_code` (x86 `#GP(selector)`, `#SS(0)`, ...).
    pub error_code: Option<u64>,
}

/// Successful concrete completion. Architectural faults are not execution
/// errors and therefore remain distinct from [`ReferenceCompletionError`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ReferenceCompletion {
    Control(Box<ConcreteControl>),
    ArchitecturalExit(ReferenceArchitecturalExit),
    /// An explicit modeled-domain requirement was false: execution stopped
    /// at that point because the semantics make no claim beyond it. This is
    /// neither an architectural fault nor an evaluator error.
    RequirementViolated {
        reason: &'static str,
    },
}

/// Why the generic environment cannot claim that its eagerly mutated state is
/// the architecturally visible state at an exceptional exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReferenceVisibilityBoundary {
    /// An admitted service was abandoned before its committed effects were reported.
    PendingOpaqueService,
    /// A restartable fault requires undoing mutations after the most recent
    /// checkpoint, but [`ReferenceEnvironment`] has no rollback transaction.
    RestartableRollbackRequired,
    /// Execution stopped at a violated modeled-domain requirement; the
    /// semantics claim nothing about the state at that point.
    RequirementViolated,
    /// Abort-class visibility is architecture-specific and not inferred.
    AbortVisibilityUnknown,
    /// The environment violated the compound-store report contract, so the
    /// engine cannot enumerate all actual memory effects.
    InvalidMemoryStoreProgress,
}

/// One ordered memory mutation that may be visible in an architecture-selected
/// subset. Every variant carries its stable raw event index. Concrete stores
/// retain their exact delta; an opaque execution retains its complete descriptor
/// rather than inventing a concrete memory delta that the environment did not
/// report.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[allow(clippy::large_enum_variant)] // Preserve the public inline visibility-record layout.
pub enum ReferenceMemoryMutation {
    Store {
        event_index: usize,
        delta: crate::reference::MemoryDelta,
    },
    /// One resolver-selected visibility unit of a compound logical access.
    /// Root metadata prevents treating the witness as a standalone guest store.
    StoreFragment {
        event_index: usize,
        fragment_index: usize,
        address: BitVector,
        request: MemoryAccessRequest,
        value: BitVector,
        delta: crate::reference::MemoryDelta,
    },
    Opaque {
        event_index: usize,
        execution: OpaqueExecutionId,
        descriptor: OpaqueIntrinsic,
    },
}

/// Architectural visibility of the raw mutations retained in
/// [`ReferenceExecution::outcome`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArchitecturallyVisibleState {
    Exact(StateDelta),
    /// The emitted prefix is guaranteed visible, but the ISA permits later
    /// effects in the same progressive transaction to have completed too.
    CanonicalPrefix(StateDelta),
    /// State through the latest checkpoint is guaranteed visible. Each ordered
    /// memory mutation in `optionally_visible` may independently be visible;
    /// no prefix or all-or-nothing relationship is implied. Register and other
    /// non-memory mutations after the checkpoint are rolled back.
    PermittedMemorySubset {
        known_visible: StateDelta,
        optionally_visible: Vec<ReferenceMemoryMutation>,
    },
    /// State through the latest checkpoint, with UNKNOWN bytes permitted in
    /// nonfaulting single-copy atomic units of the entire structured store.
    /// `request` identifies the reported element and the number and width of
    /// elements. The guest determines which physical units would fault,
    /// including when one element spans multiple units.
    Aarch64StructuredStoreFault {
        known_visible: StateDelta,
        base: BitVector,
        request: MemoryAccessRequest,
    },
    /// State through the latest checkpoint, with UNKNOWN values in the
    /// complete AdvSIMD destination list. Raw execution can still expose a
    /// particular implementation's register updates.
    Aarch64StructuredLoadFault {
        known_visible: StateDelta,
        destinations: Aarch64StructuredLoadDestinations,
    },
    Unsupported {
        boundary: ReferenceVisibilityBoundary,
        /// The prefix known to be visible even though the injected environment
        /// could not be brought back to that state.
        known_visible_prefix: StateDelta,
    },
}

/// Completion failure that still retains the deterministic partial outcome.
#[derive(Debug)]
#[non_exhaustive]
pub enum ReferenceCompletionError {
    Lift(LiftError),
    Emitter(ReferenceEmitterError),
    Control(ControlMapError<ReferenceEmitterError>),
}

impl fmt::Display for ReferenceCompletionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lift(error) => write!(formatter, "semantic VM rejected execution: {error}"),
            Self::Emitter(error) => error.fmt(formatter),
            Self::Control(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ReferenceCompletionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Lift(error) => Some(error),
            Self::Emitter(error) => Some(error),
            Self::Control(error) => Some(error),
        }
    }
}

/// Complete bounded result, including partial effects when execution stopped at
/// a typed reference boundary.
#[derive(Debug)]
#[non_exhaustive]
pub struct ReferenceExecution {
    /// Raw mutations actually performed against the injected environment.
    pub outcome: ExecutionOutcome,
    pub trace: Vec<ReferenceTraceEvent>,
    pub metadata: ReferenceMetadata,
    pub visible_state: ArchitecturallyVisibleState,
    pub completion: Result<ReferenceCompletion, ReferenceCompletionError>,
}

/// Independent concrete implementation of the neutral emitter vocabulary.
pub struct ReferenceEmitter<'a, E> {
    session: ExecutionSession<'a, E>,
    config: ReferenceEmitterConfig,
    first_error: Option<ReferenceEmitterError>,
    architectural_exit: Option<ReferenceArchitecturalExit>,
    /// Reason of the first false `require`; stops execution like an exit.
    requirement_violation: Option<&'static str>,
    trace: Vec<ReferenceTraceEvent>,
    metadata: ReferenceMetadata,
    current_site: Option<SemanticSite>,
    semantic_site_stack: Vec<Option<SemanticSite>>,
    next_choice_id: u32,
    next_choice_observation: u32,
    next_opaque_execution: u32,
    external_events: usize,
    last_commit_external_event: Option<usize>,
    /// The rounding source of the FP op currently being emitted, captured before
    /// the VM collapses it to a `RoundMode`.
    ///
    /// `RoundMode::Dynamic` says "read the architectural control register" but
    /// not which one, and x86 has two that differ in more than the rounding
    /// field. When this evaluator refuses an unresolved dynamic rounding, this
    /// is what lets the refusal name the register the program depended on
    rounding_source: Option<architectura_core::vm::RoundSrc>,
    active_repeat_parent: Option<SemanticSite>,
    segmentation_model: architectura_core::SegmentationModel,
}

/// Owned continuation of reference-emitter bookkeeping, without an environment
/// borrow. Resumption preserves all traces, budgets, choices, identifiers,
/// provenance, fault/requirement suppression and transaction visibility state.
/// The embedding still owns the environment and the semantic VM cursor.
#[derive(Debug)]
pub struct ReferenceEmitterState {
    session: crate::reference::ExecutionSessionState,
    config: ReferenceEmitterConfig,
    first_error: Option<ReferenceEmitterError>,
    architectural_exit: Option<ReferenceArchitecturalExit>,
    requirement_violation: Option<&'static str>,
    trace: Vec<ReferenceTraceEvent>,
    metadata: ReferenceMetadata,
    current_site: Option<SemanticSite>,
    semantic_site_stack: Vec<Option<SemanticSite>>,
    next_choice_id: u32,
    next_choice_observation: u32,
    next_opaque_execution: u32,
    external_events: usize,
    last_commit_external_event: Option<usize>,
    rounding_source: Option<architectura_core::vm::RoundSrc>,
    active_repeat_parent: Option<SemanticSite>,
    segmentation_model: architectura_core::SegmentationModel,
}

impl ReferenceEmitterState {
    /// The service admitted before suspension, if any. The embedding may run
    /// this request against the released environment and later supply its report.
    pub fn pending_opaque(&self) -> Option<crate::reference::OpaqueInvocation<'_>> {
        self.session.pending_opaque()
    }

    /// Reattach to the same logical environment. Its external state, including
    /// any per-instruction FP/native context, remains the embedding's
    /// responsibility. No fresh instruction is begun and no prefix is replayed.
    pub fn resume<E: ReferenceEnvironment>(self, environment: &mut E) -> ReferenceEmitter<'_, E> {
        let Self {
            session,
            config,
            first_error,
            architectural_exit,
            requirement_violation,
            trace,
            metadata,
            current_site,
            semantic_site_stack,
            next_choice_id,
            next_choice_observation,
            next_opaque_execution,
            external_events,
            last_commit_external_event,
            rounding_source,
            active_repeat_parent,
            segmentation_model,
        } = self;
        ReferenceEmitter {
            session: session.resume(environment),
            config,
            first_error,
            architectural_exit,
            requirement_violation,
            trace,
            metadata,
            current_site,
            semantic_site_stack,
            next_choice_id,
            next_choice_observation,
            next_opaque_execution,
            external_events,
            last_commit_external_event,
            rounding_source,
            active_repeat_parent,
            segmentation_model,
        }
    }
}

impl<'a, E: ReferenceEnvironment> ReferenceEmitter<'a, E> {
    pub fn new(environment: &'a mut E, config: ReferenceEmitterConfig) -> Self {
        Self {
            session: ExecutionSession::new(environment, config.execution),
            config,
            first_error: None,
            architectural_exit: None,
            requirement_violation: None,
            trace: Vec::new(),
            metadata: ReferenceMetadata::default(),
            current_site: None,
            semantic_site_stack: Vec::new(),
            next_choice_id: 0,
            next_choice_observation: config.choice_context.observation,
            next_opaque_execution: 0,
            external_events: 0,
            last_commit_external_event: None,
            rounding_source: None,
            active_repeat_parent: None,
            segmentation_model: architectura_core::SegmentationModel::Flat,
        }
    }

    /// Select the segmentation model address formation follows (default flat).
    pub fn with_segmentation_model(mut self, model: architectura_core::SegmentationModel) -> Self {
        self.segmentation_model = model;
        self
    }

    pub fn first_error(&self) -> Option<&ReferenceEmitterError> {
        self.first_error.as_ref()
    }

    /// Release the mutable environment borrow at a semantic service boundary,
    /// retaining emitter/session state for later resumption. This does not
    /// execute or complete the pending service, or snapshot external state.
    pub fn suspend(self) -> ReferenceEmitterState {
        let Self {
            session,
            config,
            first_error,
            architectural_exit,
            requirement_violation,
            trace,
            metadata,
            current_site,
            semantic_site_stack,
            next_choice_id,
            next_choice_observation,
            next_opaque_execution,
            external_events,
            last_commit_external_event,
            rounding_source,
            active_repeat_parent,
            segmentation_model,
        } = self;
        ReferenceEmitterState {
            session: session.suspend(),
            config,
            first_error,
            architectural_exit,
            requirement_violation,
            trace,
            metadata,
            current_site,
            semantic_site_stack,
            next_choice_id,
            next_choice_observation,
            next_opaque_execution,
            external_events,
            last_commit_external_event,
            rounding_source,
            active_repeat_parent,
            segmentation_model,
        }
    }

    /// Admit an opaque service before running its effects. On success the
    /// embedding can suspend this emitter, access the retained request and run
    /// or suspend the host service. Complete it before advancing the VM cursor.
    /// Admission failures are retained as the emitter's first typed error.
    pub fn prepare_opaque(
        &mut self,
        descriptor: &OpaqueIntrinsic,
        arguments: &[ReferenceValue],
    ) -> bool {
        let trace_slots = if matches!(
            descriptor.faults,
            architectura_core::OpaqueFaultBehavior::None
        ) {
            1
        } else {
            2 // the external event and a possible architectural-fault trace
        };
        if !self.reserve_trace(trace_slots) {
            return false;
        }
        let mut concrete = Vec::with_capacity(arguments.len());
        for argument in arguments {
            let Some(argument) = self.value(argument, "opaque argument").cloned() else {
                return false;
            };
            concrete.push(argument);
        }
        let Some(next_execution) = self.next_opaque_execution.checked_add(1) else {
            self.fail(ReferenceEmitterError::IdentifierExhausted {
                surface: "opaque execution",
            });
            return false;
        };
        match self.session.prepare_opaque(
            OpaqueExecutionId(self.next_opaque_execution),
            descriptor,
            &concrete,
        ) {
            Ok(()) => {
                self.next_opaque_execution = next_execution;
                true
            }
            Err(error) => {
                self.fail(error);
                false
            }
        }
    }

    /// Inspect the admitted request without executing the service.
    pub fn pending_opaque(&self) -> Option<crate::reference::OpaqueInvocation<'_>> {
        self.session.pending_opaque()
    }

    /// Record a host result exactly once without invoking the service again.
    /// The result must describe the request returned by `pending_opaque` and
    /// retain all committed effects, including effects before a guest fault.
    pub fn complete_opaque(
        &mut self,
        execution: OpaqueExecutionId,
        report: Result<crate::reference::OpaqueResult, EnvironmentError>,
    ) -> SmallVec<[ReferenceValue; 4]> {
        self.complete_opaque_observed(execution, report.map(Into::into))
    }

    /// Complete a pending guest service with its admitted memory trace.
    pub fn complete_opaque_observed(
        &mut self,
        execution: OpaqueExecutionId,
        report: Result<crate::reference::ObservedOpaqueResult, EnvironmentError>,
    ) -> SmallVec<[ReferenceValue; 4]> {
        let Some(descriptor) = self.session.pending_opaque().map(|p| p.descriptor.clone()) else {
            self.fail(ReferenceError::NoPendingOpaque);
            return SmallVec::new();
        };
        let result = self.session.complete_opaque_observed(execution, report);
        self.finish_opaque_result(descriptor, result)
    }

    fn finish_opaque_result(
        &mut self,
        descriptor: OpaqueIntrinsic,
        result: Result<Vec<BitVector>, ReferenceError>,
    ) -> SmallVec<[ReferenceValue; 4]> {
        let unavailable = || {
            descriptor
                .outputs
                .iter()
                .map(|output| ReferenceValue::unavailable(output.bits))
                .collect()
        };
        match result {
            Ok(outputs) => {
                self.push_external();
                outputs.into_iter().map(ReferenceValue::concrete).collect()
            }
            Err(ReferenceError::Environment(
                ref error @ (EnvironmentError::ArchitecturalFault { kind }
                | EnvironmentError::ArchitecturalValueFault { kind, .. }
                | EnvironmentError::ArchitecturalMemoryFault { kind, .. }),
            )) => {
                if self.session.event_count() > self.external_events {
                    self.push_external();
                }
                if matches!(
                    descriptor.faults,
                    architectura_core::OpaqueFaultBehavior::None
                ) {
                    self.fail(ReferenceError::Environment(EnvironmentError::failure(
                        "opaque fault contract",
                        "a non-faulting service reported an architectural exception",
                    )));
                } else {
                    self.trace.push(match error {
                        EnvironmentError::ArchitecturalValueFault { value, .. } => {
                            ReferenceTraceEvent::FaultWithValue {
                                kind,
                                value: value.as_ref().clone(),
                            }
                        }
                        _ => ReferenceTraceEvent::Fault { kind },
                    });
                    self.architectural_exit = Some(ReferenceArchitecturalExit {
                        kind,
                        source: ReferenceExitSource::GuestServiceFault,
                        error_code: None,
                    });
                }
                unavailable()
            }
            Err(error) => {
                self.fail(error);
                unavailable()
            }
        }
    }

    pub fn finish_vm(
        mut self,
        vm: Result<SemanticControl<ReferenceValue>, LiftError>,
    ) -> ReferenceExecution {
        let pending_opaque = self.session.pending_opaque().is_some();
        if pending_opaque {
            self.fail(ReferenceError::OpaqueAlreadyPending);
        }
        let completion = if let Some(error) = self.first_error.take() {
            Err(ReferenceCompletionError::Emitter(error))
        } else if let Some(exit) = self.architectural_exit {
            Ok(ReferenceCompletion::ArchitecturalExit(exit))
        } else if let Some(reason) = self.requirement_violation {
            Ok(ReferenceCompletion::RequirementViolated { reason })
        } else {
            match vm {
                Ok(control) => map_concrete_control(&control, &self.config.control_limits)
                    .map(Box::new)
                    .map(ReferenceCompletion::Control)
                    .map_err(ReferenceCompletionError::Control),
                Err(error) => Err(ReferenceCompletionError::Lift(error)),
            }
        };
        let outcome = self.session.finish();
        let visible_state = if pending_opaque {
            ArchitecturallyVisibleState::Unsupported {
                boundary: ReferenceVisibilityBoundary::PendingOpaqueService,
                known_visible_prefix: outcome.state_delta.clone(),
            }
        } else if self.requirement_violation.is_some() {
            ArchitecturallyVisibleState::Unsupported {
                boundary: ReferenceVisibilityBoundary::RequirementViolated,
                known_visible_prefix: StateDelta::default(),
            }
        } else {
            visible_state_at_completion(
                &outcome,
                &self.trace,
                self.architectural_exit,
                self.metadata.transaction_model,
                self.metadata.progress_model,
                self.last_commit_external_event,
            )
        };
        ReferenceExecution {
            outcome,
            trace: self.trace,
            metadata: self.metadata,
            visible_state,
            completion,
        }
    }

    fn fail(&mut self, error: impl Into<ReferenceEmitterError>) {
        if self.architectural_exit.is_none()
            && self.requirement_violation.is_none()
            && self.first_error.is_none()
        {
            self.first_error = Some(error.into());
        }
    }

    /// Whether a fault or violated requirement already ended execution.
    fn stopped(&self) -> bool {
        self.architectural_exit.is_some() || self.requirement_violation.is_some()
    }

    fn unsupported(&mut self, boundary: ReferenceBoundary, detail: &'static str) {
        self.fail(ReferenceEmitterError::Unsupported { boundary, detail });
    }

    fn charge_pure(&mut self) -> bool {
        if self.first_error.is_some() || self.stopped() {
            return false;
        }
        match self.session.charge_pure_step() {
            Ok(()) => true,
            Err(error) => {
                self.fail(error);
                false
            }
        }
    }

    fn reserve_trace(&mut self, extra: usize) -> bool {
        if self.first_error.is_some() || self.stopped() {
            return false;
        }
        if self.session.pending_opaque().is_some() {
            self.fail(ReferenceError::OpaqueAlreadyPending);
            return false;
        }
        if self
            .trace
            .len()
            .checked_add(extra)
            .is_some_and(|total| total <= self.config.execution.max_events)
        {
            true
        } else {
            self.fail(ReferenceError::LimitExceeded {
                resource: ExecutionLimit::Events,
                limit: self.config.execution.max_events,
            });
            false
        }
    }

    fn push_external(&mut self) {
        self.trace.push(ReferenceTraceEvent::External {
            event_index: self.external_events,
        });
        self.external_events += 1;
    }

    fn pure_value(
        &mut self,
        bits: u16,
        operation: impl FnOnce() -> Result<BitVector, EvaluationError>,
    ) -> ReferenceValue {
        if !self.charge_pure() {
            return ReferenceValue::unavailable(bits);
        }
        match operation() {
            Ok(value) => ReferenceValue::concrete(value),
            Err(error) => {
                self.fail(error);
                ReferenceValue::unavailable(bits)
            }
        }
    }

    fn value<'v>(
        &mut self,
        value: &'v ReferenceValue,
        surface: &'static str,
    ) -> Option<&'v BitVector> {
        match value.as_bitvector() {
            Some(value) => Some(value),
            None => {
                self.fail(ReferenceEmitterError::UnavailableValue { surface });
                None
            }
        }
    }

    fn exact_value(
        &mut self,
        value: &ReferenceValue,
        expected: u16,
        surface: &'static str,
    ) -> Option<BitVector> {
        let concrete = self.value(value, surface)?.clone();
        if concrete.bits() != expected {
            self.fail(ReferenceError::WidthMismatch {
                surface,
                expected,
                actual: concrete.bits(),
            });
            None
        } else {
            Some(concrete)
        }
    }

    fn boundary_value(
        &mut self,
        bits: u16,
        boundary: ReferenceBoundary,
        detail: &'static str,
    ) -> ReferenceValue {
        self.unsupported(boundary, detail);
        ReferenceValue::unavailable(bits)
    }

    fn rounding_source_detail(&self) -> Option<&'static str> {
        match self.rounding_source? {
            architectura_core::vm::RoundSrc::ControlReg(register)
            | architectura_core::vm::RoundSrc::EmbeddedWithControlReg(register) => Some(match register.cid {
                512 => "unresolved dynamic rounding: the program named MXCSR (SSE/AVX RC)",
                136 => {
                    "unresolved dynamic rounding: the program named x87 FPCW (RC *and* PC,                      which also narrows the significand)"
                }
                _ => "unresolved dynamic rounding: the program named an architectural control register",
            }),
            architectura_core::vm::RoundSrc::Operand(_) => Some(
                "unresolved dynamic rounding: the immediate selected the control register                  (x86 ROUND*/RNDSCALE imm8[2])",
            ),
            architectura_core::vm::RoundSrc::Embedded => Some(
                "unresolved dynamic rounding: no embedded-rounding decorator, and the op                  names no control register to fall back to",
            ),
            architectura_core::vm::RoundSrc::Static(_) => None,
        }
    }

    fn floating_value(&mut self, request: FloatingPointRequest) -> ReferenceValue {
        let bits = request.output_bits();
        if self.first_error.is_some() || !self.reserve_trace(1) {
            return ReferenceValue::unavailable(bits);
        }
        match self.session.evaluate_fp(&request) {
            Ok(value) => {
                self.push_external();
                ReferenceValue::concrete(value)
            }
            Err(error) => {
                // Prefer the register-naming detail when the refusal is about an
                // unresolved dynamic mode; otherwise report the environment's
                // own error unchanged.
                match self.rounding_source_detail() {
                    Some(detail) if request.rounding() == Some(RoundMode::Dynamic) => {
                        self.unsupported(ReferenceBoundary::FloatingPoint, detail);
                    }
                    _ => self.fail(error),
                }
                ReferenceValue::unavailable(bits)
            }
        }
    }

    /// The value and the IEEE status of one floating-point request.
    ///
    /// An environment that answers values but not statuses refuses here, and the
    /// refusal is an explicit boundary rather than an empty status: reporting
    /// "raised nothing" for an oracle that simply cannot say would be recorded
    /// as an architectural fact.
    fn floating_value_and_status(
        &mut self,
        request: FloatingPointRequest,
        bits: u16,
    ) -> (ReferenceValue, ReferenceValue) {
        if self.first_error.is_some() || !self.reserve_trace(1) {
            return (
                ReferenceValue::unavailable(bits),
                ReferenceValue::unavailable(32),
            );
        }
        match self.session.evaluate_fp_with_status(&request) {
            Ok((value, status)) => {
                self.push_external();
                match BitVector::from_u64(u64::from(status), 32) {
                    Ok(status) => (
                        ReferenceValue::concrete(value),
                        ReferenceValue::concrete(status),
                    ),
                    Err(_) => {
                        // A 32-bit status cannot fail to construct; treat it as
                        // the boundary it would be if it ever did.
                        self.unsupported(
                            ReferenceBoundary::FloatingPoint,
                            "the environment returned an unrepresentable IEEE status",
                        );
                        (
                            ReferenceValue::unavailable(bits),
                            ReferenceValue::unavailable(32),
                        )
                    }
                }
            }
            Err(error) => {
                match self.rounding_source_detail() {
                    Some(detail) if request.rounding() == Some(RoundMode::Dynamic) => {
                        self.unsupported(ReferenceBoundary::FloatingPoint, detail);
                    }
                    _ => self.fail(error),
                }
                (
                    ReferenceValue::unavailable(bits),
                    ReferenceValue::unavailable(32),
                )
            }
        }
    }

    fn false_load_value(&mut self, request: &MemoryAccessRequest) -> ReferenceValue {
        use architectura_core::{FalseGuardEffect, FalseLoadValue, GuardPolicy};

        let GuardPolicy::Conditional {
            false_effect,
            false_load,
            ..
        } = &request.guard
        else {
            return self.boundary_value(
                request.data_width_bits,
                ReferenceBoundary::ConditionalMemory,
                "load_cond requires a conditional memory contract",
            );
        };
        if *false_effect != FalseGuardEffect::SuppressAccessAndFaults {
            return self.boundary_value(
                request.data_width_bits,
                ReferenceBoundary::ConditionalMemory,
                "false-side address/fault observation needs an explicit environment model",
            );
        }
        let result = match false_load {
            FalseLoadValue::Zero => BitVector::zero(request.data_width_bits),
            FalseLoadValue::AllOnes => BitVector::ones(request.data_width_bits),
            FalseLoadValue::Constant(pattern) => {
                BitVector::from_limbs(pattern.bits(), pattern.limbs())
            }
            _ => {
                return self.boundary_value(
                    request.data_width_bits,
                    ReferenceBoundary::ConditionalMemory,
                    "false load value is not an exact embedded constant",
                );
            }
        };
        match result {
            Ok(value) => ReferenceValue::concrete(value),
            Err(error) => {
                self.fail(error);
                ReferenceValue::unavailable(request.data_width_bits)
            }
        }
    }

    fn active_request(request: &MemoryAccessRequest) -> MemoryAccessRequest {
        let mut active = request.clone();
        active.guard = architectura_core::GuardPolicy::Unconditional;
        active
    }

    fn execute_unprivileged_atomic(
        &mut self,
        address: ReferenceValue,
        event: &MemoryEventContract<ReferenceValue>,
        operation: AtomicMemoryOperation<&BitVector>,
    ) -> Option<BitVector> {
        let request = self.session.resolve_memory_endian(event.request());
        let address = self.exact_value(&address, request.address_width_bits, "atomic address")?;
        if !self.reserve_trace(1) {
            return None;
        }
        match self.session.unprivileged_atomic_memory(
            &address,
            &request,
            event.descriptor(),
            operation,
        ) {
            Ok(value) => {
                self.push_external();
                Some(value)
            }
            Err(error) => {
                self.handle_memory_error(error, MemoryAccessKind::Store, address, request);
                None
            }
        }
    }

    fn handle_memory_error(
        &mut self,
        error: ReferenceError,
        expected_access: MemoryAccessKind,
        address: BitVector,
        request: MemoryAccessRequest,
    ) {
        match error {
            ReferenceError::Environment(EnvironmentError::ArchitecturalMemoryFault {
                kind,
                access,
                ordinal,
                aarch64_asimd_access,
            }) if access == expected_access => {
                if self.reserve_trace(1) && self.charge_pure() {
                    self.trace.push(ReferenceTraceEvent::MemoryFault {
                        kind,
                        access,
                        ordinal,
                        address,
                        request,
                        aarch64_asimd_access,
                    });
                    self.architectural_exit = Some(ReferenceArchitecturalExit {
                        kind,
                        source: ReferenceExitSource::MemoryAccessFault,
                        error_code: None,
                    });
                }
            }
            ReferenceError::Environment(EnvironmentError::ArchitecturalMemoryFault {
                access,
                ..
            }) => self.fail(ReferenceError::Environment(EnvironmentError::failure(
                "memory fault injector",
                format!("reported {access:?} while executing {expected_access:?}"),
            ))),
            error => self.fail(error),
        }
    }
}

fn visible_state_at_completion(
    outcome: &ExecutionOutcome,
    trace: &[ReferenceTraceEvent],
    exit: Option<ReferenceArchitecturalExit>,
    transaction: TransactionModel,
    progress: ProgressModel,
    last_commit_external_event: Option<usize>,
) -> ArchitecturallyVisibleState {
    if outcome.unreported_memory_effects {
        return ArchitecturallyVisibleState::Unsupported {
            boundary: ReferenceVisibilityBoundary::InvalidMemoryStoreProgress,
            known_visible_prefix: StateDelta::default(),
        };
    }
    let raw = outcome.state_delta.clone();
    let Some(exit) = exit else {
        return ArchitecturallyVisibleState::Exact(raw);
    };
    if exit.kind.class == FaultClass::Fault
        && exit.source == ReferenceExitSource::MemoryAccessFault
        && let Some(destinations) = trace.iter().rev().find_map(|event| match event {
            ReferenceTraceEvent::MemoryFault {
                access: MemoryAccessKind::Load,
                request,
                ..
            } => request.aarch64_structured_load_destinations,
            _ => None,
        })
    {
        return ArchitecturallyVisibleState::Aarch64StructuredLoadFault {
            known_visible: state_delta_through_event(
                outcome,
                last_commit_external_event.unwrap_or_default(),
            ),
            destinations,
        };
    }
    match exit.kind.class {
        FaultClass::Trap => ArchitecturallyVisibleState::Exact(raw),
        FaultClass::Abort => ArchitecturallyVisibleState::Unsupported {
            boundary: ReferenceVisibilityBoundary::AbortVisibilityUnknown,
            known_visible_prefix: StateDelta::default(),
        },
        FaultClass::Fault => match transaction {
            TransactionModel::Progressive => match progress {
                ProgressModel::Exact => ArchitecturallyVisibleState::Exact(raw),
                ProgressModel::CanonicalPrefix => ArchitecturallyVisibleState::CanonicalPrefix(raw),
            },
            TransactionModel::Restartable => {
                let committed = state_delta_through_event(
                    outcome,
                    last_commit_external_event.unwrap_or_default(),
                );
                if committed == raw {
                    ArchitecturallyVisibleState::Exact(raw)
                } else {
                    ArchitecturallyVisibleState::Unsupported {
                        boundary: ReferenceVisibilityBoundary::RestartableRollbackRequired,
                        known_visible_prefix: committed,
                    }
                }
            }
            TransactionModel::PermittedMemorySubset => {
                let event_count = last_commit_external_event.unwrap_or_default();
                let known_visible = state_delta_through_event(outcome, event_count);
                // The permitted subset concerns byte-memory mutations. A
                // completed external monitor mutation needs its own rollback
                // adapter; do not silently omit it from that subset.
                if known_visible.reservation_clears != raw.reservation_clears
                    || known_visible.reservation_establishes != raw.reservation_establishes
                {
                    return ArchitecturallyVisibleState::Unsupported {
                        boundary: ReferenceVisibilityBoundary::RestartableRollbackRequired,
                        known_visible_prefix: known_visible,
                    };
                }
                ArchitecturallyVisibleState::PermittedMemorySubset {
                    known_visible,
                    optionally_visible: memory_mutations_after_event(outcome, event_count),
                }
            }
            TransactionModel::Aarch64StructuredStore => {
                let known_visible = state_delta_through_event(
                    outcome,
                    last_commit_external_event.unwrap_or_default(),
                );
                let footprint = trace.iter().rev().find_map(|event| {
                    let ReferenceTraceEvent::MemoryFault {
                        access: MemoryAccessKind::Store,
                        address,
                        request,
                        ..
                    } = event
                    else {
                        return None;
                    };
                    let member = request.structured_store_member?;
                    let offset_bytes =
                        u64::from(member.index) * u64::from(request.data_width_bits / 8);
                    let offset = BitVector::from_u64(offset_bytes, address.bits()).ok()?;
                    let base = evaluate_binop(BinOp::Sub, address, &offset).ok()?;
                    Some((base, request.clone()))
                });
                if let Some((base, request)) = footprint {
                    ArchitecturallyVisibleState::Aarch64StructuredStoreFault {
                        known_visible,
                        base,
                        request,
                    }
                } else if known_visible == raw {
                    ArchitecturallyVisibleState::Exact(known_visible)
                } else {
                    ArchitecturallyVisibleState::Unsupported {
                        boundary: ReferenceVisibilityBoundary::AbortVisibilityUnknown,
                        known_visible_prefix: known_visible,
                    }
                }
            }
        },
        _ => ArchitecturallyVisibleState::Unsupported {
            boundary: ReferenceVisibilityBoundary::AbortVisibilityUnknown,
            known_visible_prefix: StateDelta::default(),
        },
    }
}

fn memory_mutations_after_event(
    outcome: &ExecutionOutcome,
    event_count: usize,
) -> Vec<ReferenceMemoryMutation> {
    outcome
        .events
        .iter()
        .enumerate()
        .skip(event_count)
        .flat_map(|(event_index, event)| match event {
            ExecutionEvent::MemoryStore(delta) => vec![ReferenceMemoryMutation::Store {
                event_index,
                delta: delta.clone(),
            }],
            ExecutionEvent::MemoryAtomic {
                write: Some(delta), ..
            }
            | ExecutionEvent::MemoryStoreExclusive {
                write: Some(delta), ..
            } => {
                vec![ReferenceMemoryMutation::Store {
                    event_index,
                    delta: delta.clone(),
                }]
            }
            ExecutionEvent::MemoryStoreProgress {
                address,
                request,
                value,
                writes,
                ..
            } => writes
                .iter()
                .enumerate()
                .map(
                    |(fragment_index, delta)| ReferenceMemoryMutation::StoreFragment {
                        event_index,
                        fragment_index,
                        address: address.clone(),
                        request: request.clone(),
                        value: value.clone(),
                        delta: delta.clone(),
                    },
                )
                .collect(),
            ExecutionEvent::Opaque {
                effects: Some(effects),
                ..
            } => effects
                .memory
                .iter()
                .map(|delta| ReferenceMemoryMutation::Store {
                    event_index,
                    delta: delta.clone(),
                })
                .collect(),
            ExecutionEvent::Opaque {
                execution,
                descriptor,
                ..
            } if descriptor.may_write_memory() => vec![ReferenceMemoryMutation::Opaque {
                event_index,
                execution: *execution,
                descriptor: descriptor.clone(),
            }],
            _ => Vec::new(),
        })
        .collect()
}

fn state_delta_through_event(outcome: &ExecutionOutcome, event_count: usize) -> StateDelta {
    let mut visible = StateDelta::default();
    for event in outcome.events.iter().take(event_count) {
        match event {
            ExecutionEvent::RegisterWrite(delta) => visible.registers.push(delta.clone()),
            ExecutionEvent::MemoryStore(delta) => visible.memory.push(delta.clone()),
            ExecutionEvent::MemoryAtomic {
                write: Some(delta), ..
            } => visible.memory.push(delta.clone()),
            ExecutionEvent::MemoryLoadExclusive { mark, .. } => {
                visible.reservation_establishes.push(mark.clone());
            }
            ExecutionEvent::MemoryStoreExclusive {
                reservation, write, ..
            } => {
                visible.reservation_clears.push(*reservation);
                visible.memory.extend(write.iter().cloned());
            }
            ExecutionEvent::MemoryStoreProgress { writes, .. } => {
                visible.memory.extend(writes.iter().cloned())
            }
            ExecutionEvent::ReservationClear { reservation } => {
                visible.reservation_clears.push(*reservation)
            }
            ExecutionEvent::Opaque {
                effects: Some(delta),
                ..
            } => {
                visible.registers.extend(delta.registers.iter().cloned());
                visible.memory.extend(delta.memory.iter().cloned());
                visible
                    .reservation_clears
                    .extend(delta.reservation_clears.iter().copied());
                visible
                    .reservation_establishes
                    .extend(delta.reservation_establishes.iter().cloned());
            }
            _ => {}
        }
    }
    visible
}

/// Map every value-bearing part of a validated terminal control record into
/// exact concrete bitvectors.
pub fn map_concrete_control(
    control: &SemanticControl<ReferenceValue>,
    limits: &ResourceLimits,
) -> Result<ConcreteControl, ControlMapError<ReferenceEmitterError>> {
    let concrete = |value: &ReferenceValue, surface: &'static str| {
        value
            .as_bitvector()
            .cloned()
            .ok_or(ReferenceEmitterError::UnavailableValue { surface })
    };
    control.try_map_domains(
        limits,
        |value| concrete(value, "control guard/value"),
        |target| match target {
            ControlTarget::NextInstruction => Ok(ControlTarget::NextInstruction),
            ControlTarget::Direct(address) => Ok(ControlTarget::Direct(*address)),
            ControlTarget::Indirect(value) => {
                concrete(value, "indirect control target").map(ControlTarget::Indirect)
            }
            _ => Err(ReferenceEmitterError::Unsupported {
                boundary: ReferenceBoundary::ControlValue,
                detail: "unknown control-target variant",
            }),
        },
        |context: &DecodeTransitionIntent| Ok(*context),
        |repeat: &StaticRepeat| Ok(repeat.clone()),
        |value| Some(value.bits()),
    )
}

/// Inputs needed by the convenience [`execute_sem_program`] entry point.
pub struct ReferenceProgramInput<'a> {
    pub program: &'a SemProgram,
    pub arch: &'a ArchManifest,
    pub mode: architectura_core::CpuMode,
    pub profile: ModeProfile,
    pub insn_va: u64,
    pub next_va: u64,
    pub image: Option<&'a dyn ImageReader>,
    pub binary_mode: BinaryMode,
    pub arch_state: &'a mut dyn ArchState,
    pub insn: &'a dyn InsnView,
    pub entry: &'a SemEntry,
}

/// Validate and execute one semantic program with the independent emitter.
pub fn execute_sem_program<E: ReferenceEnvironment>(
    environment: &mut E,
    config: ReferenceEmitterConfig,
    input: ReferenceProgramInput<'_>,
) -> ReferenceExecution {
    let limits = config.control_limits;
    let mut emitter = ReferenceEmitter::new(environment, config);
    let vm = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: input.arch,
            mode: input.mode,
            profile: input.profile,
            insn_va: input.insn_va,
            next_va: input.next_va,
            image: input.image,
            binary_mode: input.binary_mode,
            arch_state: input.arch_state,
        };
        run_program_with_limits(
            input.program,
            &mut context,
            input.insn,
            input.entry,
            &limits,
        )
    };
    emitter.finish_vm(vm)
}

impl<E: ReferenceEnvironment> IrEmitter for ReferenceEmitter<'_, E> {
    type Value = ReferenceValue;

    fn opaque_expansion(&self) -> architectura_core::OpaqueExpansion {
        self.config.opaque_expansion
    }

    fn segmentation_model(&self) -> architectura_core::SegmentationModel {
        self.segmentation_model
    }

    fn predeclare_persistent_choices(
        &mut self,
        _requests: &[ChoiceRequest],
    ) -> Result<(), ChoiceBindingError> {
        Ok(())
    }

    fn arm_repeat_instruction_execution(&mut self, parent: SemanticSiteRef<'_>) {
        self.active_repeat_parent = Some(parent.to_owned());
    }

    fn can_continue_repeat_instruction_execution(&self, parent: SemanticSiteRef<'_>) -> bool {
        self.active_repeat_parent.as_ref().map(SemanticSite::as_ref) == Some(parent)
    }

    fn set_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
        self.semantic_site_stack.clear();
        self.current_site = site.map(SemanticSiteRef::to_owned);
    }

    fn push_semantic_site_refinement(&mut self, refinement: SemanticSiteRefinement) {
        self.semantic_site_stack.push(self.current_site.clone());
        self.current_site = self.current_site.as_ref().map(|site| {
            site.try_refine(refinement, &self.config.control_limits)
                .expect("verified semantic-site refinement remains within admitted limits")
        });
    }

    fn pop_semantic_site_refinement(&mut self) {
        if let Some(parent) = self.semantic_site_stack.pop() {
            self.current_site = parent;
        }
    }

    fn set_terminal_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
        self.metadata.terminal_site = site.map(SemanticSiteRef::to_owned);
    }

    fn temp(&mut self, bits: u16) -> Self::Value {
        self.boundary_value(
            bits,
            ReferenceBoundary::FreshTemporary,
            "concrete execution cannot choose an unconstrained temporary",
        )
    }

    fn choice(&mut self, request: ChoiceRequest) -> Self::Value {
        let bits = request.bits;
        if !self.reserve_trace(1) {
            return ReferenceValue::unavailable(bits);
        }
        let Some(next_id) = self.next_choice_id.checked_add(1) else {
            self.fail(ReferenceEmitterError::IdentifierExhausted {
                surface: "choice site",
            });
            return ReferenceValue::unavailable(bits);
        };
        let Some(next_observation) = self.next_choice_observation.checked_add(1) else {
            self.fail(ReferenceEmitterError::IdentifierExhausted {
                surface: "choice observation",
            });
            return ReferenceValue::unavailable(bits);
        };
        let spec = request.materialize(ChoiceId::new(self.next_choice_id));
        let context = ChoiceContext {
            observation: self.next_choice_observation,
            ..self.config.choice_context
        };
        match self.session.choose(spec, context) {
            Ok(value) => {
                self.next_choice_id = next_id;
                self.next_choice_observation = next_observation;
                self.push_external();
                ReferenceValue::concrete(value)
            }
            Err(error) => {
                self.fail(error);
                ReferenceValue::unavailable(bits)
            }
        }
    }

    fn imm(&mut self, value: u64, bits: u16) -> Self::Value {
        self.pure_value(bits, || BitVector::from_u64(value, bits))
    }

    fn imm_wide(&mut self, limbs: &[u64], bits: u16) -> Self::Value {
        let limb_count = usize::from(bits).div_ceil(64);
        let mut canonical = limbs.iter().copied().take(limb_count).collect::<Vec<_>>();
        canonical.resize(limb_count, 0);
        if bits != 0 && !bits.is_multiple_of(64) {
            let mask = (1_u64 << (bits % 64)) - 1;
            if let Some(last) = canonical.last_mut() {
                *last &= mask;
            }
        }
        self.pure_value(bits, || BitVector::from_limbs(bits, &canonical))
    }

    fn reg(&mut self, register: RegisterDesc) -> Self::Value {
        if !self.reserve_trace(1) {
            return ReferenceValue::unavailable(register.bits);
        }
        match self.session.read_register(register) {
            Ok(value) => {
                self.push_external();
                ReferenceValue::concrete(value)
            }
            Err(error) => {
                self.fail(error);
                ReferenceValue::unavailable(register.bits)
            }
        }
    }

    fn binop(
        &mut self,
        op: BinOp,
        left: Self::Value,
        right: Self::Value,
        bits: u16,
    ) -> Self::Value {
        let output_bits = if matches!(op, BinOp::MulWideU | BinOp::MulWideS) {
            bits.saturating_mul(2)
        } else {
            bits
        };
        let Some(left) = self.exact_value(&left, bits, "integer binary left operand") else {
            return ReferenceValue::unavailable(output_bits);
        };
        let Some(right) = self.exact_value(&right, bits, "integer binary right operand") else {
            return ReferenceValue::unavailable(output_bits);
        };
        self.pure_value(output_bits, || evaluate_binop(op, &left, &right))
    }

    fn unop(&mut self, op: UnOp, value: Self::Value, bits: u16) -> Self::Value {
        let Some(value) = self.exact_value(&value, bits, "integer unary operand") else {
            return ReferenceValue::unavailable(bits);
        };
        self.pure_value(bits, || evaluate_unop(op, &value))
    }

    fn compare(&mut self, op: CmpOp, left: Self::Value, right: Self::Value) -> Self::Value {
        let Some(left) = self
            .value(&left, "integer comparison left operand")
            .cloned()
        else {
            return ReferenceValue::unavailable(1);
        };
        let Some(right) = self
            .value(&right, "integer comparison right operand")
            .cloned()
        else {
            return ReferenceValue::unavailable(1);
        };
        self.pure_value(1, || evaluate_compare(op, &left, &right))
    }

    fn zext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
        let Some(value) = self.value(&value, "zero-extension operand").cloned() else {
            return ReferenceValue::unavailable(to_bits);
        };
        self.pure_value(to_bits, || value.zero_extend(to_bits))
    }

    fn sext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
        let Some(value) = self.value(&value, "sign-extension operand").cloned() else {
            return ReferenceValue::unavailable(to_bits);
        };
        self.pure_value(to_bits, || value.sign_extend(to_bits))
    }

    fn trunc(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
        let Some(value) = self.value(&value, "truncation operand").cloned() else {
            return ReferenceValue::unavailable(to_bits);
        };
        self.pure_value(to_bits, || value.truncate(to_bits))
    }

    fn load(&mut self, address: Self::Value, request: MemoryAccessRequest) -> Self::Value {
        let Some(address) =
            self.exact_value(&address, request.address_width_bits, "memory load address")
        else {
            return ReferenceValue::unavailable(request.data_width_bits);
        };
        if !self.reserve_trace(1) {
            return ReferenceValue::unavailable(request.data_width_bits);
        }
        let request = self.session.resolve_memory_endian(&request);
        match self.session.load_memory_resolved(&address, &request) {
            Ok(value) => {
                self.push_external();
                ReferenceValue::concrete(value)
            }
            Err(error) => {
                self.handle_memory_error(error, MemoryAccessKind::Load, address, request.clone());
                ReferenceValue::unavailable(request.data_width_bits)
            }
        }
    }

    fn preflight_fault_reporting_load(
        &self,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn load_try(
        &mut self,
        address: Self::Value,
        condition: Self::Value,
        request: MemoryAccessRequest,
    ) -> (Self::Value, Self::Value) {
        let unavailable = || {
            (
                ReferenceValue::unavailable(request.data_width_bits),
                ReferenceValue::unavailable(1),
            )
        };
        let Some(condition) = self.exact_value(&condition, 1, "reporting-load predicate") else {
            return unavailable();
        };
        if let Err(error) = request.validate() {
            self.fail(ReferenceError::InvalidMemoryContract(error));
            return unavailable();
        }
        if !matches!(
            request.guard,
            architectura_core::GuardPolicy::Conditional {
                false_effect: architectura_core::FalseGuardEffect::SuppressAccessAndFaults,
                false_load: architectura_core::FalseLoadValue::Zero,
                ..
            }
        ) {
            self.unsupported(
                ReferenceBoundary::ConditionalMemory,
                "reporting loads require exact suppression and a zero false-side result",
            );
            return unavailable();
        }
        let taken = !condition.is_zero();
        if !self.reserve_trace(if taken { 2 } else { 1 }) {
            return unavailable();
        }
        if !taken {
            let value = self.false_load_value(&request);
            self.trace.push(ReferenceTraceEvent::GuardedMemory {
                load: true,
                condition,
                request,
                taken: false,
            });
            return (
                value,
                ReferenceValue::concrete(BitVector::zero(1).expect("valid boolean width")),
            );
        }
        let Some(address) = self.exact_value(
            &address,
            request.address_width_bits,
            "reporting-load address",
        ) else {
            return unavailable();
        };
        let resolved = self.session.resolve_memory_endian(&request);
        let active = Self::active_request(&resolved);
        self.trace.push(ReferenceTraceEvent::GuardedMemory {
            load: true,
            condition,
            request: resolved.clone(),
            taken: true,
        });
        match self.session.load_memory_resolved(&address, &active) {
            Ok(value) => {
                self.push_external();
                (
                    ReferenceValue::concrete(value),
                    ReferenceValue::concrete(BitVector::zero(1).expect("valid boolean width")),
                )
            }
            Err(ReferenceError::Environment(EnvironmentError::ArchitecturalMemoryFault {
                kind,
                access: MemoryAccessKind::Load,
                ordinal,
                aarch64_asimd_access,
            })) => {
                self.trace.push(ReferenceTraceEvent::SuppressedMemoryFault {
                    kind,
                    ordinal,
                    address,
                    request: resolved,
                    aarch64_asimd_access,
                });
                (
                    ReferenceValue::concrete(
                        BitVector::zero(active.data_width_bits).expect("validated load width"),
                    ),
                    ReferenceValue::concrete(
                        BitVector::from_u64(1, 1).expect("valid boolean width"),
                    ),
                )
            }
            Err(error) => {
                self.handle_memory_error(error, MemoryAccessKind::Load, address, active);
                unavailable()
            }
        }
    }

    fn store(&mut self, address: Self::Value, value: Self::Value, request: MemoryAccessRequest) {
        let Some(address) =
            self.exact_value(&address, request.address_width_bits, "memory store address")
        else {
            return;
        };
        let Some(value) = self.exact_value(&value, request.data_width_bits, "memory store value")
        else {
            return;
        };
        let request = self.session.resolve_memory_endian(&request);
        let plan = match self.session.plan_memory_store(&address, &value, &request) {
            Ok(plan) => plan,
            Err(error) => {
                self.handle_memory_error(error, MemoryAccessKind::Store, address, request);
                return;
            }
        };
        if !self.reserve_trace(if plan.is_some() { 2 } else { 1 }) {
            return;
        }
        let before = self.session.event_count();
        let result = self
            .session
            .store_memory_with_plan(&address, &value, &request, plan);
        if self.session.event_count() != before {
            self.push_external();
        }
        if let Err(error) = result {
            self.handle_memory_error(error, MemoryAccessKind::Store, address, request);
        }
    }

    fn load_cond(
        &mut self,
        address: Self::Value,
        condition: Self::Value,
        request: MemoryAccessRequest,
    ) -> Self::Value {
        let Some(condition) = self.exact_value(&condition, 1, "conditional load predicate") else {
            return ReferenceValue::unavailable(request.data_width_bits);
        };
        if let Err(error) = request.validate() {
            self.fail(ReferenceError::InvalidMemoryContract(error));
            return ReferenceValue::unavailable(request.data_width_bits);
        }
        let taken = !condition.is_zero();
        let required_trace = if taken { 2 } else { 1 };
        if !self.reserve_trace(required_trace) {
            return ReferenceValue::unavailable(request.data_width_bits);
        }
        if !taken {
            if !self.charge_pure() {
                return ReferenceValue::unavailable(request.data_width_bits);
            }
            let result = self.false_load_value(&request);
            if self.first_error.is_none() {
                self.trace.push(ReferenceTraceEvent::GuardedMemory {
                    load: true,
                    condition,
                    request,
                    taken: false,
                });
            }
            return result;
        }
        let Some(address) = self.exact_value(
            &address,
            request.address_width_bits,
            "conditional load address",
        ) else {
            return ReferenceValue::unavailable(request.data_width_bits);
        };
        let request = self.session.resolve_memory_endian(&request);
        let active = Self::active_request(&request);
        match self.session.load_memory_resolved(&address, &active) {
            Ok(value) => {
                self.trace.push(ReferenceTraceEvent::GuardedMemory {
                    load: true,
                    condition,
                    request,
                    taken: true,
                });
                self.push_external();
                ReferenceValue::concrete(value)
            }
            Err(error) => {
                self.handle_memory_error(error, MemoryAccessKind::Load, address, active.clone());
                ReferenceValue::unavailable(active.data_width_bits)
            }
        }
    }

    fn store_cond(
        &mut self,
        address: Self::Value,
        value: Self::Value,
        condition: Self::Value,
        request: MemoryAccessRequest,
    ) {
        use architectura_core::{FalseGuardEffect, FalseLoadValue, GuardPolicy};

        let Some(condition) = self.exact_value(&condition, 1, "conditional store predicate") else {
            return;
        };
        if let Err(error) = request.validate() {
            self.fail(ReferenceError::InvalidMemoryContract(error));
            return;
        }
        match &request.guard {
            GuardPolicy::Conditional {
                false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                false_load: FalseLoadValue::NotApplicable,
                ..
            } => {}
            _ => {
                self.unsupported(
                    ReferenceBoundary::ConditionalMemory,
                    "store false-side behavior is not exact suppression",
                );
                return;
            }
        }
        let taken = !condition.is_zero();
        let required_trace = if taken { 2 } else { 1 };
        if !self.reserve_trace(required_trace) {
            return;
        }
        if !taken {
            if self.charge_pure() {
                self.trace.push(ReferenceTraceEvent::GuardedMemory {
                    load: false,
                    condition,
                    request,
                    taken: false,
                });
            }
            return;
        }
        let Some(address) = self.exact_value(
            &address,
            request.address_width_bits,
            "conditional store address",
        ) else {
            return;
        };
        let Some(value) =
            self.exact_value(&value, request.data_width_bits, "conditional store value")
        else {
            return;
        };
        let request = self.session.resolve_memory_endian(&request);
        let active = Self::active_request(&request);
        let plan = match self.session.plan_memory_store(&address, &value, &active) {
            Ok(plan) => plan,
            Err(error) => {
                self.handle_memory_error(error, MemoryAccessKind::Store, address, active);
                return;
            }
        };
        if plan.is_some() && !self.reserve_trace(3) {
            return;
        }
        let before = self.session.event_count();
        let result = self
            .session
            .store_memory_with_plan(&address, &value, &active, plan);
        if self.session.event_count() != before {
            self.trace.push(ReferenceTraceEvent::GuardedMemory {
                load: false,
                condition,
                request,
                taken: true,
            });
            self.push_external();
        }
        if let Err(error) = result {
            self.handle_memory_error(error, MemoryAccessKind::Store, address, active);
        }
    }

    fn probe_write(
        &mut self,
        address: Self::Value,
        condition: Option<Self::Value>,
        request: MemoryAccessRequest,
    ) {
        use architectura_core::{FalseGuardEffect, FalseLoadValue, GuardPolicy};

        if let Err(error) = request.validate() {
            self.fail(ReferenceError::InvalidMemoryContract(error));
            return;
        }
        let condition = match condition {
            None => None,
            Some(condition) => {
                let Some(condition) =
                    self.exact_value(&condition, 1, "conditional write-probe predicate")
                else {
                    return;
                };
                if !matches!(
                    request.guard,
                    GuardPolicy::Conditional {
                        false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                        false_load: FalseLoadValue::NotApplicable,
                        ..
                    }
                ) {
                    self.unsupported(
                        ReferenceBoundary::ConditionalMemory,
                        "write-probe false-side behavior is not exact suppression",
                    );
                    return;
                }
                Some(condition)
            }
        };
        let taken = condition
            .as_ref()
            .is_none_or(|condition| !condition.is_zero());
        let guarded = usize::from(condition.is_some());
        if !self.reserve_trace(usize::from(taken) + guarded) {
            return;
        }
        if !taken {
            if self.charge_pure() {
                self.trace.push(ReferenceTraceEvent::GuardedWriteProbe {
                    condition: condition.expect("an untaken probe is guarded"),
                    request,
                    taken: false,
                });
            }
            return;
        }
        let Some(address) =
            self.exact_value(&address, request.address_width_bits, "write-probe address")
        else {
            return;
        };
        let request = self.session.resolve_memory_endian(&request);
        let active = Self::active_request(&request);
        match self.session.probe_store_memory_resolved(&address, &active) {
            Ok(()) => {
                if let Some(condition) = condition {
                    self.trace.push(ReferenceTraceEvent::GuardedWriteProbe {
                        condition,
                        request,
                        taken: true,
                    });
                }
                self.push_external();
            }
            Err(error) => self.handle_memory_error(error, MemoryAccessKind::Store, address, active),
        }
    }

    fn write_reg(&mut self, register: RegisterDesc, value: Self::Value) {
        self.write_reg_with_policy(register, value, RegisterWritePolicy::Default);
    }

    fn preserves_guarded_register_writes(&self) -> bool {
        true
    }

    fn write_reg_cond_with_policy(
        &mut self,
        register: RegisterDesc,
        value: Self::Value,
        condition: Self::Value,
        policy: RegisterWritePolicy,
    ) {
        let Some(condition) = self.exact_value(&condition, 1, "conditional register predicate")
        else {
            return;
        };
        let taken = !condition.is_zero();
        if !self.reserve_trace(if taken { 2 } else { 1 }) {
            return;
        }
        self.trace.push(ReferenceTraceEvent::GuardedRegisterWrite {
            register,
            condition,
            policy,
            taken,
        });
        if taken {
            self.write_reg_with_policy(register, value, policy);
        } else {
            self.charge_pure();
        }
    }

    fn write_reg_with_policy(
        &mut self,
        register: RegisterDesc,
        value: Self::Value,
        policy: RegisterWritePolicy,
    ) {
        let Some(value) = self.exact_value(&value, register.bits, "register write value") else {
            return;
        };
        if !self.reserve_trace(1) {
            return;
        }
        match self.session.write_register(register, &value, policy) {
            Ok(()) => self.push_external(),
            Err(error) => self.fail(error),
        }
    }

    fn select(
        &mut self,
        condition: Self::Value,
        if_true: Self::Value,
        if_false: Self::Value,
    ) -> Self::Value {
        let output_bits = if_true.bits();
        let Some(condition) = self.exact_value(&condition, 1, "select predicate") else {
            return ReferenceValue::unavailable(output_bits);
        };
        let Some(if_true) = self.value(&if_true, "select true value").cloned() else {
            return ReferenceValue::unavailable(output_bits);
        };
        let Some(if_false) = self.value(&if_false, "select false value").cloned() else {
            return ReferenceValue::unavailable(output_bits);
        };
        self.pure_value(output_bits, || {
            evaluate_select(&condition, &if_true, &if_false)
        })
    }

    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        arguments: &[Self::Value],
    ) -> SmallVec<[Self::Value; 4]> {
        if !self.prepare_opaque(&descriptor, arguments) {
            return descriptor
                .outputs
                .iter()
                .map(|output| ReferenceValue::unavailable(output.bits))
                .collect();
        }
        let result = self.session.invoke_prepared_opaque();
        self.finish_opaque_result(descriptor, result)
    }

    fn fault(&mut self, kind: FaultKind) {
        if self.reserve_trace(1) && self.charge_pure() {
            self.trace.push(ReferenceTraceEvent::Fault { kind });
            self.architectural_exit = Some(ReferenceArchitecturalExit {
                kind,
                source: ReferenceExitSource::UnconditionalFault,
                error_code: None,
            });
        }
    }

    fn set_transaction_model(&mut self, model: TransactionModel) {
        if self.reserve_trace(1) && self.charge_pure() {
            self.metadata.transaction_model = model;
            self.trace
                .push(ReferenceTraceEvent::TransactionModel(model));
        }
    }

    fn set_progress_model(&mut self, model: ProgressModel) {
        if self.reserve_trace(1) && self.charge_pure() {
            self.metadata.progress_model = model;
            self.trace.push(ReferenceTraceEvent::ProgressModel(model));
        }
    }

    fn commit_effects(&mut self) {
        if !self.reserve_trace(1) || !self.charge_pure() {
            return;
        }
        let Some(index) = self.metadata.commit_checkpoints.checked_add(1) else {
            self.fail(ReferenceEmitterError::IdentifierExhausted {
                surface: "commit checkpoint",
            });
            return;
        };
        self.metadata.commit_checkpoints = index;
        self.last_commit_external_event = Some(self.external_events);
        self.trace
            .push(ReferenceTraceEvent::CommitCheckpoint { index });
    }

    fn preserves_guarded_faults(&self) -> bool {
        true
    }

    fn preserves_requirements(&self) -> bool {
        true
    }

    fn require(&mut self, predicate: Self::Value, reason: &'static str) {
        let Some(predicate) = self.exact_value(&predicate, 1, "requirement predicate") else {
            return;
        };
        if self.reserve_trace(1) && self.charge_pure() {
            let satisfied = !predicate.is_zero();
            self.trace.push(ReferenceTraceEvent::Requirement {
                predicate,
                reason,
                satisfied,
            });
            if !satisfied {
                self.requirement_violation = Some(reason);
            }
        }
    }

    /// The reference retains a structured opaque contract in full: the whole
    /// descriptor is handed to the environment's `invoke_opaque` and recorded
    /// verbatim as one `ExecutionEvent::Opaque` alongside its arguments and
    /// outputs. Nothing is decomposed into pure IR, and no declared
    /// register/memory/fault/control fact is dropped on the way.
    fn preflight_opaque_contract(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    /// Same reason: an operand-free `Pattern::Opaque` boundary stays one
    /// descriptor-carrying event, which is exactly "retained as the original
    /// source form" for an oracle that executes rather than compiles.
    fn preflight_preserved_opaque_form(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    /// Atomicity is admitted only under
    /// [`ReferenceEmitterConfig::sequential_atomics`], whose documented meaning
    /// is that nothing else can observe memory. Under that assertion an
    /// indivisible read-modify-write and a sequential load-modify-store reach
    /// the same final state, so the specialization is exact rather than
    /// approximate. Without it `atomic_rmw` refuses at a typed
    /// [`ReferenceBoundary`] anyway; refusing here names the switch that would
    /// admit it.
    fn preflight_atomic_contract(&self) -> Result<(), architectura_core::BackendCapabilityError> {
        if self.config.sequential_atomics {
            Ok(())
        } else {
            Err(
                architectura_core::BackendCapabilityError::new("atomic memory contract")
                    .with_detail(
                        "the reference oracle models no concurrent agent; set \
                     `ReferenceEmitterConfig::sequential_atomics` to assert that nothing else \
                     observes memory, which makes the load-modify-store specialization exact",
                    ),
            )
        }
    }

    fn preflight_fence_request(
        &self,
        request: &FenceRequest,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        if self.session.supports_instruction_fence(request) {
            Ok(())
        } else {
            self.preflight_fence_contract()
        }
    }

    fn preflight_unprivileged_atomic_contract(
        &self,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        if self.session.supports_unprivileged_atomics() {
            Ok(())
        } else {
            self.preflight_atomic_contract()
        }
    }

    fn preflight_unprivileged_exclusive_contract(
        &self,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        if self.session.supports_unprivileged_exclusives() {
            Ok(())
        } else {
            Err(
                architectura_core::BackendCapabilityError::new("unprivileged exclusive transfer")
                    .with_detail("reservation effects require a guest monitor adapter"),
            )
        }
    }

    fn preflight_guest_atomicity(
        &self,
        policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        self.session
            .preflight_guest_atomicity(policy)
            .map_err(|error| {
                architectura_core::BackendCapabilityError::new("guest atomicity policy")
                    .with_detail(error.to_string())
            })
    }

    fn preflight_reservation_clear(
        &self,
        reservation: architectura_core::ReservationId,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        self.session
            .preflight_reservation_clear(reservation)
            .map_err(|error| {
                architectura_core::BackendCapabilityError::new("reservation clear")
                    .with_detail(error.to_string())
            })
    }

    fn clear_reservation(&mut self, reservation: architectura_core::ReservationId) {
        if self.first_error.is_some() || !self.reserve_trace(1) {
            return;
        }
        match self.session.clear_reservation(reservation) {
            // A monitor adapter owns external state. Track the effect so a
            // later fault cannot claim rollback of an unmodeled monitor value.
            Ok(()) => self.push_external(),
            Err(error) => self.fail(error),
        }
    }

    fn trap_if(&mut self, condition: Self::Value, kind: FaultKind) {
        let Some(condition) = self.exact_value(&condition, 1, "guarded fault predicate") else {
            return;
        };
        if self.reserve_trace(1) && self.charge_pure() {
            let taken = !condition.is_zero();
            self.trace.push(ReferenceTraceEvent::GuardedFault {
                condition,
                kind,
                taken,
            });
            if taken {
                self.architectural_exit = Some(ReferenceArchitecturalExit {
                    kind,
                    source: ReferenceExitSource::GuardedFault,
                    error_code: None,
                });
            }
        }
    }

    fn preserves_fault_error_codes(&self) -> bool {
        true
    }

    fn trap_if_with_error_code(
        &mut self,
        condition: Self::Value,
        kind: FaultKind,
        error_code: Self::Value,
    ) {
        let Some(condition) = self.exact_value(&condition, 1, "guarded fault predicate") else {
            return;
        };
        let bits = error_code.bits();
        let Some(error_code) = self.exact_value(&error_code, bits, "guarded fault error code")
        else {
            return;
        };
        if self.reserve_trace(1) && self.charge_pure() {
            let taken = !condition.is_zero();
            let code = error_code.low_u64();
            self.trace
                .push(ReferenceTraceEvent::GuardedFaultWithErrorCode {
                    condition,
                    kind,
                    error_code,
                    taken,
                });
            if taken {
                self.architectural_exit = Some(ReferenceArchitecturalExit {
                    kind,
                    source: ReferenceExitSource::GuardedFault,
                    error_code: Some(code),
                });
            }
        }
    }

    fn fp_binop(
        &mut self,
        op: FpOp,
        left: Self::Value,
        right: Self::Value,
        bits: u16,
    ) -> Self::Value {
        let Some(left) = self.exact_value(&left, bits, "floating-point binary left operand") else {
            return ReferenceValue::unavailable(bits);
        };
        let Some(right) = self.exact_value(&right, bits, "floating-point binary right operand")
        else {
            return ReferenceValue::unavailable(bits);
        };
        self.floating_value(FloatingPointRequest::Binary {
            op,
            left,
            right,
            bits,
            round: RoundMode::Dynamic,
        })
    }

    fn fp_fma(
        &mut self,
        left: Self::Value,
        right: Self::Value,
        addend: Self::Value,
        bits: u16,
    ) -> Self::Value {
        let Some(left) = self.exact_value(&left, bits, "floating-point FMA left operand") else {
            return ReferenceValue::unavailable(bits);
        };
        let Some(right) = self.exact_value(&right, bits, "floating-point FMA right operand") else {
            return ReferenceValue::unavailable(bits);
        };
        let Some(addend) = self.exact_value(&addend, bits, "floating-point FMA addend") else {
            return ReferenceValue::unavailable(bits);
        };
        self.floating_value(FloatingPointRequest::FusedMultiplyAdd {
            left,
            right,
            addend,
            bits,
            round: RoundMode::Dynamic,
        })
    }

    fn note_rounding_source(&mut self, source: architectura_core::vm::RoundSrc) {
        self.rounding_source = Some(source);
    }

    fn fp_unop(&mut self, op: FpUnOp, value: Self::Value, bits: u16) -> Self::Value {
        let Some(value) = self.exact_value(&value, bits, "floating-point unary operand") else {
            return ReferenceValue::unavailable(bits);
        };
        let round = match op {
            FpUnOp::Round(round) => round,
            _ => RoundMode::Dynamic,
        };
        self.floating_value(FloatingPointRequest::Unary {
            op,
            value,
            bits,
            round,
        })
    }

    fn fp_fma_ex(
        &mut self,
        left: Self::Value,
        right: Self::Value,
        addend: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> Self::Value {
        let Some(left) = self.exact_value(&left, bits, "floating-point FMA left operand") else {
            return ReferenceValue::unavailable(bits);
        };
        let Some(right) = self.exact_value(&right, bits, "floating-point FMA right operand") else {
            return ReferenceValue::unavailable(bits);
        };
        let Some(addend) = self.exact_value(&addend, bits, "floating-point FMA addend") else {
            return ReferenceValue::unavailable(bits);
        };
        self.floating_value(FloatingPointRequest::FusedMultiplyAdd {
            left,
            right,
            addend,
            bits,
            round,
        })
    }

    fn fp_unop_ex(
        &mut self,
        op: FpUnOp,
        value: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> Self::Value {
        let Some(value) = self.exact_value(&value, bits, "floating-point unary operand") else {
            return ReferenceValue::unavailable(bits);
        };
        self.floating_value(FloatingPointRequest::Unary {
            op,
            value,
            bits,
            round,
        })
    }

    fn fp_convert(&mut self, value: Self::Value, from_bits: u16, to_bits: u16) -> Self::Value {
        let Some(value) = self.exact_value(&value, from_bits, "floating-point conversion input")
        else {
            return ReferenceValue::unavailable(to_bits);
        };
        self.floating_value(FloatingPointRequest::Convert {
            value,
            from_bits,
            to_bits,
            round: RoundMode::Dynamic,
        })
    }

    fn fp_convert_ex(
        &mut self,
        value: Self::Value,
        from_bits: u16,
        to_bits: u16,
        round: RoundMode,
    ) -> Self::Value {
        let Some(value) = self.exact_value(&value, from_bits, "floating-point conversion input")
        else {
            return ReferenceValue::unavailable(to_bits);
        };
        self.floating_value(FloatingPointRequest::Convert {
            value,
            from_bits,
            to_bits,
            round,
        })
    }

    fn fp_to_int(&mut self, value: Self::Value, to_bits: u16, signed: bool) -> Self::Value {
        let Some(value) = self
            .value(&value, "floating-point to integer input")
            .cloned()
        else {
            return ReferenceValue::unavailable(to_bits);
        };
        self.floating_value(FloatingPointRequest::ToInteger {
            value,
            to_bits,
            signed,
            round: RoundMode::Dynamic,
        })
    }

    fn fp_to_int_ex(
        &mut self,
        value: Self::Value,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    ) -> Self::Value {
        let Some(value) = self
            .value(&value, "floating-point to integer input")
            .cloned()
        else {
            return ReferenceValue::unavailable(to_bits);
        };
        self.floating_value(FloatingPointRequest::ToInteger {
            value,
            to_bits,
            signed,
            round,
        })
    }

    fn int_to_fp(&mut self, value: Self::Value, to_bits: u16, signed: bool) -> Self::Value {
        let Some(value) = self
            .value(&value, "integer to floating-point input")
            .cloned()
        else {
            return ReferenceValue::unavailable(to_bits);
        };
        self.floating_value(FloatingPointRequest::FromInteger {
            value,
            to_bits,
            signed,
            round: RoundMode::Dynamic,
        })
    }

    fn int_to_fp_ex(
        &mut self,
        value: Self::Value,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    ) -> Self::Value {
        let Some(value) = self
            .value(&value, "integer to floating-point input")
            .cloned()
        else {
            return ReferenceValue::unavailable(to_bits);
        };
        self.floating_value(FloatingPointRequest::FromInteger {
            value,
            to_bits,
            signed,
            round,
        })
    }

    fn fp_compare(
        &mut self,
        predicate: FpCmp,
        left: Self::Value,
        right: Self::Value,
        bits: u16,
    ) -> Self::Value {
        let Some(left) = self.exact_value(&left, bits, "floating-point compare left operand")
        else {
            return ReferenceValue::unavailable(1);
        };
        let Some(right) = self.exact_value(&right, bits, "floating-point compare right operand")
        else {
            return ReferenceValue::unavailable(1);
        };
        self.floating_value(FloatingPointRequest::Compare {
            predicate,
            left,
            right,
            bits,
        })
    }

    /// The comparison and the exceptions it raised.
    ///
    /// The default implementation reaches a two-output intrinsic, which this
    /// crate has no lowering for, so the whole program would stop here — and a
    /// scalar comparison is exactly where `COMIS`/`UCOMIS` produce their flags,
    /// so the differential could not run at all. Asking the environment for both
    /// outputs keeps the value path concrete and leaves the refusal, when there
    /// is one, an explicit boundary.
    fn fp_compare_status(
        &mut self,
        predicate: FpCmp,
        left: Self::Value,
        right: Self::Value,
        bits: u16,
    ) -> (Self::Value, Self::Value) {
        let unavailable = || {
            (
                ReferenceValue::unavailable(1),
                ReferenceValue::unavailable(32),
            )
        };
        let Some(left) = self.exact_value(&left, bits, "floating-point compare left operand")
        else {
            return unavailable();
        };
        let Some(right) = self.exact_value(&right, bits, "floating-point compare right operand")
        else {
            return unavailable();
        };
        self.floating_value_and_status(
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits,
            },
            1,
        )
    }

    fn extract_element(&mut self, vector: Self::Value, index: u32, elem_bits: u16) -> Self::Value {
        let Some(vector) = self.value(&vector, "vector extract input").cloned() else {
            return ReferenceValue::unavailable(elem_bits);
        };
        self.pure_value(elem_bits, || extract_element(&vector, index, elem_bits))
    }

    fn insert_element(
        &mut self,
        vector: Self::Value,
        element: Self::Value,
        index: u32,
        total_bits: u16,
    ) -> Self::Value {
        let Some(vector) = self.exact_value(&vector, total_bits, "vector insert input") else {
            return ReferenceValue::unavailable(total_bits);
        };
        let Some(element) = self.value(&element, "vector insert element").cloned() else {
            return ReferenceValue::unavailable(total_bits);
        };
        self.pure_value(total_bits, || insert_element(&vector, &element, index))
    }

    fn vec_binop(
        &mut self,
        op: BinOp,
        left: Self::Value,
        right: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let input_bits = elem_bits.saturating_mul(lanes);
        let output_bits = if matches!(op, BinOp::MulWideU | BinOp::MulWideS) {
            input_bits.saturating_mul(2)
        } else {
            input_bits
        };
        let Some(left) = self.exact_value(&left, input_bits, "vector binary left operand") else {
            return ReferenceValue::unavailable(output_bits);
        };
        let Some(right) = self.exact_value(&right, input_bits, "vector binary right operand")
        else {
            return ReferenceValue::unavailable(output_bits);
        };
        self.pure_value(output_bits, || {
            let shape = VectorShape::new(elem_bits, lanes)?;
            vector_binop(op, &left, &right, shape)
        })
    }

    fn vec_unop(
        &mut self,
        op: UnOp,
        value: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total_bits = elem_bits.saturating_mul(lanes);
        let Some(value) = self.exact_value(&value, total_bits, "vector unary operand") else {
            return ReferenceValue::unavailable(total_bits);
        };
        self.pure_value(total_bits, || {
            let shape = VectorShape::new(elem_bits, lanes)?;
            vector_unop(op, &value, shape)
        })
    }

    fn vec_compare(
        &mut self,
        predicate: CmpOp,
        left: Self::Value,
        right: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total_bits = elem_bits.saturating_mul(lanes);
        let Some(left) = self.exact_value(&left, total_bits, "vector comparison left operand")
        else {
            return ReferenceValue::unavailable(total_bits);
        };
        let Some(right) = self.exact_value(&right, total_bits, "vector comparison right operand")
        else {
            return ReferenceValue::unavailable(total_bits);
        };
        self.pure_value(total_bits, || {
            let shape = VectorShape::new(elem_bits, lanes)?;
            vector_compare(predicate, &left, &right, shape)
        })
    }

    fn vec_reduce(
        &mut self,
        kind: ReduceKind,
        value: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total_bits = elem_bits.saturating_mul(lanes);
        let Some(value) = self.exact_value(&value, total_bits, "vector reduction operand") else {
            return ReferenceValue::unavailable(elem_bits);
        };
        self.pure_value(elem_bits, || {
            let shape = VectorShape::new(elem_bits, lanes)?;
            vector_reduce(kind, &value, shape)
        })
    }

    fn vec_shift_var(
        &mut self,
        value: Self::Value,
        counts: Self::Value,
        signed: bool,
        elem_bits: u16,
        lanes: u16,
    ) -> Self::Value {
        let total_bits = elem_bits.saturating_mul(lanes);
        let Some(value) = self.exact_value(&value, total_bits, "variable vector shift value")
        else {
            return ReferenceValue::unavailable(total_bits);
        };
        let Some(counts) = self.exact_value(&counts, total_bits, "variable vector shift counts")
        else {
            return ReferenceValue::unavailable(total_bits);
        };
        self.pure_value(total_bits, || {
            let shape = VectorShape::new(elem_bits, lanes)?;
            vector_shift_var(&value, &counts, signed, shape)
        })
    }

    fn mask_blend(
        &mut self,
        computed: Self::Value,
        old: Self::Value,
        mask: Self::Value,
        elem_bits: u16,
        lanes: u16,
        zeroing: bool,
    ) -> Self::Value {
        let total_bits = elem_bits.saturating_mul(lanes);
        let Some(computed) = self.exact_value(&computed, total_bits, "masked vector result") else {
            return ReferenceValue::unavailable(total_bits);
        };
        let Some(old) = self.exact_value(&old, total_bits, "masked vector old value") else {
            return ReferenceValue::unavailable(total_bits);
        };
        let Some(mask) = self.value(&mask, "masked vector predicate").cloned() else {
            return ReferenceValue::unavailable(total_bits);
        };
        self.pure_value(total_bits, || {
            let shape = VectorShape::new(elem_bits, lanes)?;
            mask_blend(&computed, &old, &mask, shape, zeroing)
        })
    }

    fn shuffle(
        &mut self,
        left: Self::Value,
        right: Self::Value,
        mask: &[u8],
        total_bits: u16,
    ) -> Self::Value {
        let Some(left) = self.exact_value(&left, total_bits, "shuffle left operand") else {
            return ReferenceValue::unavailable(total_bits);
        };
        let Some(right) = self.exact_value(&right, total_bits, "shuffle right operand") else {
            return ReferenceValue::unavailable(total_bits);
        };
        self.pure_value(total_bits, || shuffle_bytes(&left, &right, mask))
    }

    fn broadcast(&mut self, scalar: Self::Value, elem_bits: u16, lanes: u16) -> Self::Value {
        let total_bits = elem_bits.saturating_mul(lanes);
        let Some(scalar) = self.exact_value(&scalar, elem_bits, "vector broadcast scalar") else {
            return ReferenceValue::unavailable(total_bits);
        };
        self.pure_value(total_bits, || broadcast(&scalar, lanes))
    }

    fn lut(&mut self, index: Self::Value, table: &[u8], bits: u16) -> Self::Value {
        let Some(index) = self.value(&index, "lookup-table index").cloned() else {
            return ReferenceValue::unavailable(bits);
        };
        self.pure_value(bits, || lut(&index, table, bits))
    }

    fn fence(&mut self, request: FenceRequest) {
        if !self.session.supports_instruction_fence(&request) {
            self.unsupported(
                ReferenceBoundary::Fence,
                "ordering requires a memory-model adapter",
            );
            return;
        }
        if self.reserve_trace(1) {
            match self.session.instruction_fence(request) {
                Ok(()) => self.push_external(),
                Err(error) => self.fail(error),
            }
        }
    }

    /// An atomic read-modify-write, refused by default.
    ///
    /// With `ReferenceEmitterConfig::sequential_atomics` set, this becomes an
    /// ordinary load, apply, store, returning the *pre-operation* value — which is
    /// what the architectures derive their flags and their exchange results from.
    /// See that field's documentation for the assumption this makes; in short, it
    /// is exact when nothing else can observe memory and meaningless otherwise.
    ///
    /// The signed and unsigned min/max operations reuse the fixed-width
    /// bitvector comparisons. Operations without a defined lowering stay refused.
    fn atomic_rmw(
        &mut self,
        op: AtomicOp,
        address: Self::Value,
        value: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> Self::Value {
        let request = event.request().clone();
        let bits = request.data_width_bits;
        if request.privilege == architectura_core::MemoryPrivilegePolicy::Unprivileged
            && self.session.supports_unprivileged_atomics()
        {
            let Some(operand) = self.exact_value(&value, op.value_bits(bits), "atomic operand")
            else {
                return ReferenceValue::unavailable(bits);
            };
            let operation = AtomicMemoryOperation::ReadModifyWrite {
                op,
                value: &operand,
            };
            return self
                .execute_unprivileged_atomic(address, &event, operation)
                .map_or_else(
                    || ReferenceValue::unavailable(bits),
                    ReferenceValue::concrete,
                );
        }
        if !self.config.sequential_atomics {
            return self.boundary_value(
                bits,
                ReferenceBoundary::AtomicReadModifyWrite,
                "atomic interleaving requires an explicit memory-model adapter",
            );
        }

        // The two constituent accesses are ordinary ones. Presenting them with the
        // atomic decoration still attached would be self-contradictory: the
        // environment rejects an atomic contract precisely because it cannot make
        // the access indivisible, and indivisibility is the property being
        // specialized away here. Ordering is *dropped*, not honored — which is
        // exactly what `sequential_atomics` warns about.
        let mut plain = request.clone();
        plain.atomicity = architectura_core::Atomicity::NonAtomic;
        plain.reservation = architectura_core::ReservationAction::None;
        // `Unordered` is the vocabulary's "ordinary non-atomic access". Leaving the
        // original `SequentiallyConsistent` on it would fail contract validation,
        // and rightly so — these two accesses carry no ordering guarantee.
        plain.ordering = architectura_core::MemoryOrdering::Unordered;

        let loaded = self.load(address.clone(), plain.clone());
        plain.aarch64_load_barrier_read_excluded = false;
        let Some(previous) = self.exact_value(&loaded, bits, "atomic read-modify-write load")
        else {
            return ReferenceValue::unavailable(bits);
        };
        let Some(operand) = self.exact_value(
            &value,
            op.value_bits(bits),
            "atomic read-modify-write operand",
        ) else {
            return ReferenceValue::unavailable(bits);
        };

        if let AtomicOp::CompareAdd(cond) = op {
            // Lane 0 is the comparand and lane 1 the addend; the condition is
            // the event's own comparison of the value it read.
            let lane = |index: u16| -> u64 {
                let limbs = operand.limbs();
                let packed = u128::from(limbs.first().copied().unwrap_or(0))
                    | (u128::from(limbs.get(1).copied().unwrap_or(0)) << 64);
                let shifted = packed >> (u32::from(index) * u32::from(bits));
                // Truncated to the access width below; `bits <= 64` here.
                shifted as u64
            };
            let (comparand, addend) = (lane(0), lane(1));
            let Some(holds) = architectura_core::compare_add_condition_holds(
                cond,
                previous.low_u64(),
                comparand,
                bits,
            ) else {
                return self.boundary_value(
                    bits,
                    ReferenceBoundary::AtomicReadModifyWrite,
                    "compare-add is evaluated for access widths of 1..=64 bits",
                );
            };
            let updated = if holds {
                BitVector::from_u64(addend, bits)
                    .and_then(|addend| evaluate_binop(BinOp::Add, &previous, &addend))
            } else {
                Ok(previous.clone())
            };
            match updated {
                // The unchanged value is still written: the instruction is one
                // locked read-modify-write whichever way the comparison goes.
                Ok(updated) => self.store(address, ReferenceValue::concrete(updated), plain),
                Err(error) => {
                    self.fail(error);
                    return ReferenceValue::unavailable(bits);
                }
            }
            return ReferenceValue::concrete(previous);
        }

        let updated = match op {
            AtomicOp::Xchg => Ok(operand.clone()),
            AtomicOp::Add => evaluate_binop(BinOp::Add, &previous, &operand),
            AtomicOp::Sub => evaluate_binop(BinOp::Sub, &previous, &operand),
            AtomicOp::And => evaluate_binop(BinOp::And, &previous, &operand),
            AtomicOp::Or => evaluate_binop(BinOp::Or, &previous, &operand),
            AtomicOp::Xor => evaluate_binop(BinOp::Xor, &previous, &operand),
            AtomicOp::SMin => evaluate_binop(BinOp::SMin, &previous, &operand),
            AtomicOp::SMax => evaluate_binop(BinOp::SMax, &previous, &operand),
            AtomicOp::UMin => evaluate_binop(BinOp::UMin, &previous, &operand),
            AtomicOp::UMax => evaluate_binop(BinOp::UMax, &previous, &operand),
            // `Clr` clears the operand's set bits: `previous & !operand`.
            AtomicOp::Clr => evaluate_unop(UnOp::Not, &operand)
                .and_then(|mask| evaluate_binop(BinOp::And, &previous, &mask)),
            AtomicOp::Not => evaluate_unop(UnOp::Not, &previous),
            AtomicOp::Neg => evaluate_unop(UnOp::Neg, &previous),
            _ => {
                return self.boundary_value(
                    bits,
                    ReferenceBoundary::AtomicReadModifyWrite,
                    "this atomic operation has no exact single-op lowering",
                )
            }
        };
        let updated = match updated {
            Ok(updated) => updated,
            Err(error) => {
                self.fail(error);
                return ReferenceValue::unavailable(bits);
            }
        };

        self.store(address, ReferenceValue::concrete(updated), plain);
        // The pre-operation value: x86's `LOCK BTS` reads CF out of it, and
        // `XCHG`/`XADD` return it.
        ReferenceValue::concrete(previous)
    }

    fn load_exclusive(
        &mut self,
        address: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> Self::Value {
        let request = self.session.resolve_memory_endian(event.request());
        let bits = request.data_width_bits;
        if request.privilege != architectura_core::MemoryPrivilegePolicy::Unprivileged
            || !self.session.supports_unprivileged_exclusives()
        {
            return self.boundary_value(
                bits,
                ReferenceBoundary::LoadExclusive,
                "reservation monitors require an explicit memory-model adapter",
            );
        }
        let Some(address) = self.exact_value(
            &address,
            request.address_width_bits,
            "load-exclusive address",
        ) else {
            return ReferenceValue::unavailable(bits);
        };
        if !self.reserve_trace(1) {
            return ReferenceValue::unavailable(bits);
        }
        match self
            .session
            .load_unprivileged_exclusive(&address, &request, event.descriptor())
        {
            Ok(value) => {
                self.push_external();
                ReferenceValue::concrete(value)
            }
            Err(error) => {
                self.handle_memory_error(error, MemoryAccessKind::Load, address, request);
                ReferenceValue::unavailable(bits)
            }
        }
    }

    fn store_exclusive(
        &mut self,
        address: Self::Value,
        value: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> Self::Value {
        let unavailable = || ReferenceValue::unavailable(1);
        let request = self.session.resolve_memory_endian(event.request());
        if request.privilege != architectura_core::MemoryPrivilegePolicy::Unprivileged
            || !self.session.supports_unprivileged_exclusives()
        {
            return self.boundary_value(
                1,
                ReferenceBoundary::StoreExclusive,
                "reservation monitors require an explicit memory-model adapter",
            );
        }
        let condition = if let Some(predicate) = &event.inputs().predicate {
            let Some(condition) = self.exact_value(predicate, 1, "store-exclusive predicate")
            else {
                return unavailable();
            };
            if condition.is_zero() {
                if !matches!(
                    request.guard,
                    architectura_core::GuardPolicy::Conditional {
                        false_effect: architectura_core::FalseGuardEffect::SuppressAccessAndFaults,
                        ..
                    }
                ) || event.descriptor().false_status
                    != architectura_core::FalseStatusValue::Failure
                {
                    return self.boundary_value(
                        1,
                        ReferenceBoundary::ConditionalMemory,
                        "unsupported false store-exclusive contract",
                    );
                }
                if !self.reserve_trace(1) || !self.charge_pure() {
                    return unavailable();
                }
                self.trace.push(ReferenceTraceEvent::GuardedMemory {
                    load: false,
                    condition,
                    request,
                    taken: false,
                });
                return ReferenceValue::concrete(BitVector::from_u64(0, 1).unwrap());
            }
            Some(condition)
        } else {
            None
        };
        let Some(address) = self.exact_value(
            &address,
            request.address_width_bits,
            "store-exclusive address",
        ) else {
            return unavailable();
        };
        let Some(value) = self.exact_value(&value, request.data_width_bits, "store-exclusive data")
        else {
            return unavailable();
        };
        if !self.reserve_trace(1 + usize::from(condition.is_some())) {
            return unavailable();
        }
        match self.session.store_unprivileged_exclusive(
            &address,
            &value,
            &request,
            event.descriptor(),
        ) {
            Ok(stored) => {
                if let Some(condition) = condition {
                    self.trace.push(ReferenceTraceEvent::GuardedMemory {
                        load: false,
                        condition,
                        request,
                        taken: true,
                    });
                }
                self.push_external();
                ReferenceValue::concrete(BitVector::from_u64(u64::from(stored), 1).unwrap())
            }
            Err(error) => {
                self.handle_memory_error(error, MemoryAccessKind::Store, address, request);
                unavailable()
            }
        }
    }

    fn fp_binop_ex(
        &mut self,
        op: FpOp,
        left: Self::Value,
        right: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let Some(left) = self.exact_value(&left, bits, "floating-point binary left operand") else {
            return (
                ReferenceValue::unavailable(bits),
                ReferenceValue::unavailable(32),
            );
        };
        let Some(right) = self.exact_value(&right, bits, "floating-point binary right operand")
        else {
            return (
                ReferenceValue::unavailable(bits),
                ReferenceValue::unavailable(32),
            );
        };
        self.floating_value_and_status(
            FloatingPointRequest::Binary {
                op,
                left,
                right,
                bits,
                round,
            },
            bits,
        )
    }

    fn vec_fp_binop_ex_status(
        &mut self,
        op: FpOp,
        a: Self::Value,
        b: Self::Value,
        elem_bits: u16,
        lanes: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let (ri, raised) = emitter.fp_binop_ex(op, ai, bi, elem_bits, round);
                    let inserted = emitter.insert_element(acc.clone(), ri, lane, total);
                    let combined =
                        emitter.binop(architectura_core::BinOp::Or, status.clone(), raised, 32);
                    (inserted, combined)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    fn vec_fp_compare_status(
        &mut self,
        pred: FpCmp,
        a: Self::Value,
        b: Self::Value,
        elem_bits: u16,
        lanes: u16,
    ) -> (Self::Value, Self::Value) {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let (bit, raised) = emitter.fp_compare_status(pred, ai, bi, elem_bits);
                    let ones = emitter.imm_signed(-1, elem_bits);
                    let zeros = emitter.imm(0, elem_bits);
                    let mask = emitter.select(bit, ones, zeros);
                    let inserted = emitter.insert_element(acc.clone(), mask, lane, total);
                    let combined =
                        emitter.binop(architectura_core::BinOp::Or, status.clone(), raised, 32);
                    (inserted, combined)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    fn fp_fma_status(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        c: Self::Value,
        bits: u16,
    ) -> (Self::Value, Self::Value) {
        self.rounding_source = None;
        self.fp_fma_ex_status(a, b, c, bits, RoundMode::Dynamic)
    }

    fn fp_fma_ex_status(
        &mut self,
        left: Self::Value,
        right: Self::Value,
        addend: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let unavailable = || {
            (
                ReferenceValue::unavailable(bits),
                ReferenceValue::unavailable(32),
            )
        };
        let Some(left) = self.exact_value(&left, bits, "floating-point FMA left operand") else {
            return unavailable();
        };
        let Some(right) = self.exact_value(&right, bits, "floating-point FMA right operand") else {
            return unavailable();
        };
        let Some(addend) = self.exact_value(&addend, bits, "floating-point FMA addend") else {
            return unavailable();
        };
        self.floating_value_and_status(
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits,
                round,
            },
            bits,
        )
    }

    fn fp_unop_ex_status(
        &mut self,
        op: FpUnOp,
        value: Self::Value,
        bits: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let Some(value) = self.exact_value(&value, bits, "floating-point unary operand") else {
            return (
                ReferenceValue::unavailable(bits),
                ReferenceValue::unavailable(32),
            );
        };
        self.floating_value_and_status(
            FloatingPointRequest::Unary {
                op,
                value,
                bits,
                round,
            },
            bits,
        )
    }

    fn vec_fp_fma_ex_status(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        c: Self::Value,
        elem_bits: u16,
        lanes: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let bi = emitter.extract_element(b.clone(), lane, elem_bits);
                    let ci = emitter.extract_element(c.clone(), lane, elem_bits);
                    let (ri, raised) = emitter.fp_fma_ex_status(ai, bi, ci, elem_bits, round);
                    let inserted = emitter.insert_element(acc.clone(), ri, lane, total);
                    let combined =
                        emitter.binop(architectura_core::BinOp::Or, status.clone(), raised, 32);
                    (inserted, combined)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    fn vec_fp_unary_ex_status(
        &mut self,
        op: FpUnOp,
        a: Self::Value,
        elem_bits: u16,
        lanes: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = elem_bits.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, elem_bits);
                    let (ri, raised) = emitter.fp_unop_ex_status(op, ai, elem_bits, round);
                    let inserted = emitter.insert_element(acc.clone(), ri, lane, total);
                    let combined =
                        emitter.binop(architectura_core::BinOp::Or, status.clone(), raised, 32);
                    (inserted, combined)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    // The status-bearing conversions. Without these the core default lowers
    // each one to a legacy opaque intrinsic with unknown input widths, which
    // the reference session cannot execute; here they become the same
    // environment FP requests as their value-only forms, with the IEEE status.
    fn fp_convert_status(
        &mut self,
        value: Self::Value,
        from_bits: u16,
        to_bits: u16,
    ) -> (Self::Value, Self::Value) {
        self.fp_convert_ex_status(value, from_bits, to_bits, RoundMode::Dynamic)
    }

    fn fp_convert_ex_status(
        &mut self,
        value: Self::Value,
        from_bits: u16,
        to_bits: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let Some(value) = self.exact_value(&value, from_bits, "floating-point conversion input")
        else {
            return (
                ReferenceValue::unavailable(to_bits),
                ReferenceValue::unavailable(32),
            );
        };
        self.floating_value_and_status(
            FloatingPointRequest::Convert {
                value,
                from_bits,
                to_bits,
                round,
            },
            to_bits,
        )
    }

    fn fp_to_int_ex_status(
        &mut self,
        value: Self::Value,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let Some(value) = self
            .value(&value, "floating-point to integer input")
            .cloned()
        else {
            return (
                ReferenceValue::unavailable(to_bits),
                ReferenceValue::unavailable(32),
            );
        };
        self.floating_value_and_status(
            FloatingPointRequest::ToInteger {
                value,
                to_bits,
                signed,
                round,
            },
            to_bits,
        )
    }

    fn int_to_fp_ex_status(
        &mut self,
        value: Self::Value,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let Some(value) = self
            .value(&value, "integer to floating-point input")
            .cloned()
        else {
            return (
                ReferenceValue::unavailable(to_bits),
                ReferenceValue::unavailable(32),
            );
        };
        self.floating_value_and_status(
            FloatingPointRequest::FromInteger {
                value,
                to_bits,
                signed,
                round,
            },
            to_bits,
        )
    }

    fn vec_fp_convert_ex_status(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = to.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, from);
                    let (ri, raised) = emitter.fp_convert_ex_status(ai, from, to, round);
                    let inserted = emitter.insert_element(acc.clone(), ri, lane, total);
                    let combined =
                        emitter.binop(architectura_core::BinOp::Or, status.clone(), raised, 32);
                    (inserted, combined)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    fn vec_fp_to_int_ex_status(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        signed: bool,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = to.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, from);
                    let (ri, raised) = emitter.fp_to_int_ex_status(ai, to, signed, round);
                    let inserted = emitter.insert_element(acc.clone(), ri, lane, total);
                    let combined =
                        emitter.binop(architectura_core::BinOp::Or, status.clone(), raised, 32);
                    (inserted, combined)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }

    fn vec_int_to_fp_ex_status(
        &mut self,
        a: Self::Value,
        from: u16,
        to: u16,
        lanes: u16,
        signed: bool,
        round: RoundMode,
    ) -> (Self::Value, Self::Value) {
        let total = to.saturating_mul(lanes);
        let mut acc = self.imm_wide(&[], total);
        let mut status = self.imm(0, 32);
        for lane in 0..lanes as u32 {
            let (next_acc, next_status) = self.with_semantic_site_refinement(
                SemanticSiteRefinement::new().with_lane(lane),
                |emitter| {
                    let ai = emitter.extract_element(a.clone(), lane, from);
                    let (ri, raised) = emitter.int_to_fp_ex_status(ai, to, signed, round);
                    let inserted = emitter.insert_element(acc.clone(), ri, lane, total);
                    let combined =
                        emitter.binop(architectura_core::BinOp::Or, status.clone(), raised, 32);
                    (inserted, combined)
                },
            );
            acc = next_acc;
            status = next_status;
        }
        (acc, status)
    }
    /// Under `sequential_atomics` (see [`Self::atomic_rmw`]) a compare-exchange
    /// compares the loaded value with `expected` and stores `desired` on
    /// success. Writeback events check write permission first and store the
    /// old value on failure. Both forms return the old value and success bit.
    fn atomic_cmpxchg(
        &mut self,
        address: Self::Value,
        expected: Self::Value,
        desired: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> (Self::Value, Self::Value) {
        let request = event.request().clone();
        let bits = request.data_width_bits;
        if request.privilege == architectura_core::MemoryPrivilegePolicy::Unprivileged
            && self.session.supports_unprivileged_atomics()
        {
            let unavailable = || {
                (
                    ReferenceValue::unavailable(bits),
                    ReferenceValue::unavailable(1),
                )
            };
            let Some(expected) = self.exact_value(&expected, bits, "compare-exchange expected")
            else {
                return unavailable();
            };
            let Some(desired) = self.exact_value(&desired, bits, "compare-exchange desired") else {
                return unavailable();
            };
            let operation = AtomicMemoryOperation::CompareExchange {
                expected: &expected,
                desired: &desired,
            };
            let Some(old) = self.execute_unprivileged_atomic(address, &event, operation) else {
                return unavailable();
            };
            let success = BitVector::from_u64(u64::from(old == expected), 1).unwrap();
            return (
                ReferenceValue::concrete(old),
                ReferenceValue::concrete(success),
            );
        }
        if !self.config.sequential_atomics {
            self.unsupported(
                ReferenceBoundary::CompareExchange,
                "atomic interleaving requires an explicit memory-model adapter",
            );
            return (
                ReferenceValue::unavailable(bits),
                ReferenceValue::unavailable(1),
            );
        }
        let mut plain = request;
        plain.atomicity = architectura_core::Atomicity::NonAtomic;
        plain.reservation = architectura_core::ReservationAction::None;
        plain.ordering = architectura_core::MemoryOrdering::Unordered;

        let writeback = event.descriptor().writeback_on_failure;
        if writeback {
            self.probe_write(address.clone(), None, plain.clone());
        }
        let loaded = self.load(address.clone(), plain.clone());
        plain.aarch64_load_barrier_read_excluded = false;
        let unavailable = || {
            (
                ReferenceValue::unavailable(bits),
                ReferenceValue::unavailable(1),
            )
        };
        let Some(previous) = self.exact_value(&loaded, bits, "compare-exchange load") else {
            return unavailable();
        };
        let Some(expected) = self.exact_value(&expected, bits, "compare-exchange expected") else {
            return unavailable();
        };
        let success = previous == expected;
        if success {
            self.store(address, desired, plain);
        } else if writeback {
            self.store(address, ReferenceValue::concrete(previous.clone()), plain);
        }
        let Ok(ok) = BitVector::from_u64(u64::from(success), 1) else {
            return unavailable();
        };
        (
            ReferenceValue::concrete(previous),
            ReferenceValue::concrete(ok),
        )
    }

    fn set_semantic_fidelity(&mut self, fidelity: SemanticFidelity) {
        self.metadata.fidelity = Some(fidelity);
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use std::num::NonZeroUsize;

    use architectura_core::{
        AddrSpace, AddressSpaceAliasGroup, AddressSpaceDesc, AddressingModel, Architecture,
        ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceScope, ChoiceTemplate, ControlDestination,
        ControlGuard, ControlTransferKind, ControlTrap, CpuMode, DecoderModeId, DeterminismClass,
        EffectSpec, Endian, FaultTrigger, FlagModel, FlowClass, ImmExpr, MemoryAccessClass,
        MemoryEndian, MicroOp, ModeDesc, NoState, ObservableFacets, OperandView, PrivilegeModel,
        RegRef, RegisterFile, StackDirection, StackModel, TrapImmediateRole, TrapImmediateSource,
        TrapPayload, TrapPayloadSpec, WriteRules, WritebackKind,
    };

    use super::*;
    use crate::reference::{
        ConcreteEnvironment, ExecutionEvent, FaultInjectingEnvironment, NthMemoryFault,
        PartialOperation,
    };

    fn fidelity() -> SemanticFidelity {
        SemanticFidelity::exact(
            ObservableFacets::CONTROL
                .union(ObservableFacets::FAULTS)
                .union(ObservableFacets::REGISTERS)
                .union(ObservableFacets::MEMORY),
            DeterminismClass::Deterministic,
        )
    }

    fn fallthrough() -> SemanticControl<ReferenceValue> {
        SemanticControl::fallthrough(DecodeTransitionIntent::Preserve, fidelity()).unwrap()
    }

    #[test]
    fn suspended_emitters_preserve_sites_checkpoints_and_fault_visibility() {
        let run = |suspend| {
            let mut environment = ConcreteEnvironment::new();
            let mut emitter =
                ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default())
                    .with_segmentation_model(architectura_core::SegmentationModel::Architectural);
            let identity = architectura_core::SemanticProgramIdentityRef::try_new(
                "emitter.suspend",
                architectura_core::SemanticProgramRevision::new(0),
                &ResourceLimits::STANDARD,
            )
            .unwrap();
            let path = [architectura_core::SemanticPathElement::Op(2)];
            let site =
                SemanticSiteRef::try_new(identity, &path, None, None, &ResourceLimits::STANDARD)
                    .unwrap();
            emitter.set_semantic_site(Some(site));
            emitter.arm_repeat_instruction_execution(site);
            emitter.set_semantic_fidelity(fidelity());
            emitter.set_transaction_model(TransactionModel::Restartable);
            emitter.set_progress_model(ProgressModel::Exact);
            let value = emitter.imm(7, 64);
            emitter.write_reg(TEST_SP, value);
            emitter.commit_effects();
            emitter.push_semantic_site_refinement(SemanticSiteRefinement::new().with_lane(3));
            if suspend {
                emitter = emitter.suspend().resume(&mut environment);
            }
            assert!(emitter.can_continue_repeat_instruction_execution(site));
            assert_eq!(
                emitter.segmentation_model(),
                architectura_core::SegmentationModel::Architectural
            );
            let value = emitter.imm(8, 64);
            emitter.write_reg(TEST_SP, value);
            emitter.pop_semantic_site_refinement();
            emitter.set_terminal_semantic_site(Some(site));
            let condition = emitter.imm(1, 1);
            let fault = FaultKind::new(
                "suspended.restartable",
                FaultTrigger::Page,
                architectura_core::FaultClass::Fault,
            );
            emitter.trap_if(condition, fault);
            if suspend {
                emitter = emitter.suspend().resume(&mut environment);
            }
            let value = emitter.imm(9, 64);
            emitter.write_reg(TEST_SP, value);
            emitter.finish_vm(Ok(fallthrough()))
        };
        let expected = run(false);
        let actual = run(true);
        assert_eq!(actual.trace, expected.trace);
        assert_eq!(actual.outcome, expected.outcome);
        assert_eq!(actual.metadata, expected.metadata);
        assert_eq!(actual.visible_state, expected.visible_state);
        assert!(
            matches!(actual.visible_state,ArchitecturallyVisibleState::Unsupported {boundary:ReferenceVisibilityBoundary::RestartableRollbackRequired,ref known_visible_prefix} if known_visible_prefix.registers.len()==1 && known_visible_prefix.registers[0].value.low_u64()==7)
        );
    }

    #[test]
    fn suspended_emitters_retain_errors_requirements_and_taken_faults() {
        for mode in 0..3 {
            let mut environment = ConcreteEnvironment::new();
            let mut emitter =
                ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
            let value = emitter.imm(9, 64);
            match mode {
                0 => {
                    emitter.temp(64);
                }
                1 => {
                    let condition = emitter.imm(0, 1);
                    emitter.require(condition, "suspended requirement");
                }
                _ => {
                    let condition = emitter.imm(1, 1);
                    emitter.trap_if(condition, GUARDED_FAULT);
                }
            }
            let first = emitter.first_error().cloned();
            let mut emitter = emitter.suspend().resume(&mut environment);
            assert_eq!(emitter.first_error(), first.as_ref());
            emitter.write_reg(TEST_SP, value);
            let result = emitter.finish_vm(Ok(fallthrough()));
            assert!(result.outcome.events.is_empty());
            match mode {
                0 => assert!(matches!(
                    result.completion,
                    Err(ReferenceCompletionError::Emitter(
                        ReferenceEmitterError::Unsupported {
                            boundary: ReferenceBoundary::FreshTemporary,
                            ..
                        }
                    ))
                )),
                1 => assert!(matches!(
                    result.completion,
                    Ok(ReferenceCompletion::RequirementViolated {
                        reason: "suspended requirement"
                    })
                )),
                _ => assert!(
                    matches!(result.completion,Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind==GUARDED_FAULT)
                ),
            }
        }
    }

    #[test]
    fn suspended_emitters_do_not_replenish_pure_or_effect_limits() {
        let mut environment = ConcreteEnvironment::new();
        let config = ReferenceEmitterConfig {
            execution: ExecutionConfig {
                max_steps: 3,
                ..ExecutionConfig::default()
            },
            ..ReferenceEmitterConfig::default()
        };
        let mut emitter = ReferenceEmitter::new(&mut environment, config);
        let value = emitter.imm(7, 64);
        emitter.write_reg(TEST_SP, value);
        let mut emitter = emitter.suspend().resume(&mut environment);
        let value = emitter.imm(9, 64);
        emitter.write_reg(TEST_SP, value);
        let result = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            result.completion,
            Err(ReferenceCompletionError::Emitter(
                ReferenceEmitterError::Execution(ReferenceError::LimitExceeded {
                    resource: crate::reference::ExecutionLimit::Steps,
                    ..
                })
            ))
        ));
        assert_eq!(result.outcome.stats.steps, 3);
        assert_eq!(result.outcome.events.len(), 1);
        assert_eq!(environment.register(TEST_SP).unwrap().low_u64(), 7);
    }

    #[test]
    fn suspended_emitters_retain_the_named_rounding_source() {
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        emitter.note_rounding_source(architectura_core::vm::RoundSrc::ControlReg(
            architectura_core::RegisterId::physical(136, 0),
        ));
        let mut emitter = emitter.suspend().resume(&mut environment);
        let a = emitter.imm(0, 64);
        let b = emitter.imm(0, 64);
        emitter.fp_binop(FpOp::Add, a, b, 64);
        assert!(
            matches!(emitter.first_error(),Some(ReferenceEmitterError::Unsupported {detail,..}) if detail.contains("x87 FPCW"))
        );
    }

    static TEST_SP: RegisterDesc = RegisterDesc::physical(0, u8::MAX, 64);
    static TEST_MODES: &[ModeDesc] = &[ModeDesc {
        id: CpuMode::new(0),
        decoder_mode: DecoderModeId(0),
        profile: ModeProfile::flat(64),
    }];
    static TEST_ADDRESS_SPACES: &[AddressSpaceDesc] = &[AddressSpaceDesc::fixed(
        AddrSpace::Data,
        "data",
        AddressSpaceAliasGroup(0),
        8,
        Endian::Little,
        MemoryAccessClass::NormalData,
    )];
    static TEST_MANIFEST: ArchManifest = ArchManifest {
        name: "reference-emitter-test",
        id: Architecture(u16::MAX),
        modes: TEST_MODES,
        branch_delay_slots: 0,
        register_file: RegisterFile {
            banks: &[],
            zero_register: None,
            link_register: None,
            stack_pointer: TEST_SP,
            write_rules: WriteRules::NONE,
        },
        flag_model: FlagModel::NONE,
        addressing: AddressingModel {
            has_segments: false,
            segment_bases: [None; 6],
            has_index_scale: false,
            has_writeback: WritebackKind::None,
            rip_relative: false,
            max_displacement_bits: 64,
            segment_caches: None,
        },
        privilege: PrivilegeModel::NONE,
        stack_model: StackModel {
            direction: StackDirection::Down,
            alignment_bytes: 8,
            sp: TEST_SP,
        },
        address_spaces: TEST_ADDRESS_SPACES,
        endianness: Endian::Little,
        extensions: &[],
        profiles: &[],
        architectural_value_kinds: &[],
        architectural_value_operations: &[],
        addressing_granularity_bits: 8,
    };

    struct TestInsn;

    impl InsnView for TestInsn {
        fn operand_count(&self) -> usize {
            0
        }

        fn operand(&self, _index: usize) -> OperandView {
            unreachable!("the guarded-fault fixture has no decoded operands")
        }

        fn operand_width(&self) -> u16 {
            64
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            1
        }

        fn address(&self) -> u64 {
            0x1000
        }

        fn next_address(&self) -> u64 {
            0x1001
        }
    }

    struct ImmediateTestInsn(architectura_core::DecodedImmediate);

    impl InsnView for ImmediateTestInsn {
        fn operand_count(&self) -> usize {
            1
        }

        fn operand(&self, index: usize) -> OperandView {
            assert_eq!(index, 0);
            OperandView::Immediate(self.0.clone())
        }

        fn operand_width(&self) -> u16 {
            self.0.bits()
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            2
        }

        fn address(&self) -> u64 {
            0x1000
        }

        fn next_address(&self) -> u64 {
            0x1002
        }
    }

    static GUARDED_FAULT: FaultKind = FaultKind::new(
        "test.guarded",
        architectura_core::FaultTrigger::DivByZero,
        architectura_core::FaultClass::Fault,
    );
    static TRUE_GUARD_PROGRAM: SemProgram = SemProgram::new(
        2,
        &[
            MicroOp::Const {
                dst: 0,
                val: ImmExpr::Lit(1),
                w: ImmExpr::Lit(1),
            },
            MicroOp::Const {
                dst: 1,
                val: ImmExpr::Lit(0x55),
                w: ImmExpr::Lit(64),
            },
            MicroOp::TrapIf {
                cond: 0,
                kind: GUARDED_FAULT,
            },
            MicroOp::WriteReg {
                reg: RegRef::StackPointer,
                src: 1,
                w: ImmExpr::Lit(64),
            },
            MicroOp::Return(EffectSpec::FallThrough),
        ],
    );
    static FALSE_GUARD_PROGRAM: SemProgram = SemProgram::new(
        2,
        &[
            MicroOp::Const {
                dst: 0,
                val: ImmExpr::Lit(0),
                w: ImmExpr::Lit(1),
            },
            MicroOp::Const {
                dst: 1,
                val: ImmExpr::Lit(0x55),
                w: ImmExpr::Lit(64),
            },
            MicroOp::TrapIf {
                cond: 0,
                kind: GUARDED_FAULT,
            },
            MicroOp::WriteReg {
                reg: RegRef::StackPointer,
                src: 1,
                w: ImmExpr::Lit(64),
            },
            MicroOp::Return(EffectSpec::FallThrough),
        ],
    );

    fn execute_guarded_program(
        program: &'static SemProgram,
    ) -> (ReferenceExecution, ConcreteEnvironment) {
        let mut environment = ConcreteEnvironment::new();
        let mut state = NoState;
        let entry = SemEntry::nop("GUARDED")
            .fidelity(fidelity())
            .program(program);
        let execution = execute_sem_program(
            &mut environment,
            ReferenceEmitterConfig::default(),
            ReferenceProgramInput {
                program,
                arch: &TEST_MANIFEST,
                mode: CpuMode::new(0),
                profile: ModeProfile::flat(64),
                insn_va: 0x1000,
                next_va: 0x1001,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
                insn: &TestInsn,
                entry: &entry,
            },
        );
        (execution, environment)
    }

    fn execute_terminal_program(
        program: &'static SemProgram,
        insn: &dyn InsnView,
    ) -> ReferenceExecution {
        let mut environment = ConcreteEnvironment::new();
        let mut state = NoState;
        let entry = SemEntry::nop("TERMINAL")
            .fidelity(fidelity())
            .program(program);
        execute_sem_program(
            &mut environment,
            ReferenceEmitterConfig::default(),
            ReferenceProgramInput {
                program,
                arch: &TEST_MANIFEST,
                mode: CpuMode::new(0),
                profile: ModeProfile::flat(64),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
                insn,
                entry: &entry,
            },
        )
    }

    #[test]
    fn terminal_trap_payloads_and_conditional_guards_map_concretely() {
        const INT: FaultKind = FaultKind::software("INT");
        static INT_PROGRAM: SemProgram = SemProgram::new(
            0,
            &[MicroOp::Return(EffectSpec::Trap {
                kind: INT,
                payload: TrapPayloadSpec::encoded_vector(0),
            })],
        );

        let immediate =
            ImmediateTestInsn(architectura_core::DecodedImmediate::try_from_u64(0x81, 8).unwrap());
        let int = execute_terminal_program(&INT_PROGRAM, &immediate);
        let ReferenceCompletion::Control(int) = int.completion.unwrap() else {
            panic!("INT must return concrete terminal control")
        };
        let ControlDestination::Trap(trap) = int.edges().unwrap().successors()[0].destination()
        else {
            panic!("INT terminal must be a trap")
        };
        let TrapPayload::Immediate(vector) = trap.payload() else {
            panic!("INT vector was lost")
        };
        assert_eq!(vector.role(), TrapImmediateRole::Vector);
        assert_eq!(vector.value(), 0x81);
        assert_eq!(vector.bits(), 8);
        assert_eq!(vector.source(), TrapImmediateSource::EncodedOperand(0));

        for expected in [1, 0] {
            let mut environment = ConcreteEnvironment::new();
            environment
                .set_register(
                    crate::x86::regmap::flag(crate::x86::regmap::OF),
                    BitVector::from_u64(expected, 1).unwrap(),
                )
                .unwrap();
            let mut state = NoState;
            let entry = SemEntry::nop("INTO")
                .fidelity(fidelity())
                .program(&crate::x86::programs::INTO);
            let execution = execute_sem_program(
                &mut environment,
                ReferenceEmitterConfig::default(),
                ReferenceProgramInput {
                    program: &crate::x86::programs::INTO,
                    arch: &crate::x86::X86_MANIFEST,
                    mode: crate::x86::PROT32,
                    profile: crate::x86::profile_of(crate::x86::PROT32).unwrap(),
                    insn_va: TestInsn.address(),
                    next_va: TestInsn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                    insn: &TestInsn,
                    entry: &entry,
                },
            );
            let ReferenceCompletion::Control(control) = execution.completion.unwrap() else {
                panic!("INTO must return concrete conditional control")
            };
            assert_eq!(control.kind(), ControlTransferKind::ConditionalTrap);
            let [taken, fallthrough] = control.edges().unwrap().successors() else {
                panic!("INTO must retain both terminal successors")
            };
            let (ControlGuard::When(taken_guard), ControlGuard::Unless(not_taken_guard)) =
                (taken.guard(), fallthrough.guard())
            else {
                panic!("INTO guards must remain complementary")
            };
            assert_eq!(taken_guard.low_u64(), expected);
            assert_eq!(not_taken_guard.low_u64(), expected);
            let ControlDestination::Trap(trap) = taken.destination() else {
                panic!("INTO taken successor must trap")
            };
            let TrapPayload::Immediate(vector) = trap.payload() else {
                panic!("INTO vector was lost")
            };
            assert_eq!(vector.value(), 4);
            assert_eq!(vector.source(), TrapImmediateSource::Implicit);
            assert!(matches!(
                fallthrough.destination(),
                ControlDestination::Target(ControlTarget::NextInstruction)
            ));
        }
    }

    #[test]
    fn wide_immediates_are_not_narrowed_by_the_emitter() {
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let value = emitter.imm_wide(&[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210], 128);
        assert_eq!(
            value.as_bitvector().unwrap().limbs(),
            &[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210]
        );
        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert_eq!(execution.outcome.stats.steps, 1);
    }

    #[test]
    fn register_and_memory_events_retain_program_order() {
        let source = RegisterDesc::physical(0, 1, 16);
        let destination = RegisterDesc::physical(0, 2, 16);
        let mut environment = ConcreteEnvironment::new();
        environment
            .set_register(source, BitVector::from_u64(0xbeef, 16).unwrap())
            .unwrap();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let value = emitter.reg(source);
        let address = emitter.imm(0x1000, 64);
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 16, 8, MemoryEndian::Little);
        emitter.store(address.clone(), value, request.clone());
        let loaded = emitter.load(address, request);
        emitter.write_reg(destination, loaded);

        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert!(matches!(
            execution.outcome.events.as_slice(),
            [
                ExecutionEvent::RegisterRead { .. },
                ExecutionEvent::MemoryStore(_),
                ExecutionEvent::MemoryLoad { .. },
                ExecutionEvent::RegisterWrite(_)
            ]
        ));
        assert_eq!(
            execution.trace,
            vec![
                ReferenceTraceEvent::External { event_index: 0 },
                ReferenceTraceEvent::External { event_index: 1 },
                ReferenceTraceEvent::External { event_index: 2 },
                ReferenceTraceEvent::External { event_index: 3 },
            ]
        );
    }

    #[test]
    fn keyed_choice_observations_remain_correlated() {
        static KNOWN_ZERO: &[u64] = &[0];
        static KNOWN_ONE: &[u64] = &[0x55, 0x1234];
        let request = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::InstructionExecution,
            Some(ChoiceKey::new(7)),
            ChoiceDomain::Masked {
                known_zero: KNOWN_ZERO,
                known_one: KNOWN_ONE,
            },
        )
        .resolve(80);
        let mut environment = ConcreteEnvironment::new();
        let mut emitter = ReferenceEmitter::new(
            &mut environment,
            ReferenceEmitterConfig {
                choice_context: ChoiceContext {
                    instruction_execution: 11,
                    session: 22,
                    machine_profile: 33,
                    observation: 41,
                },
                ..ReferenceEmitterConfig::default()
            },
        );
        let first = emitter.choice(request);
        let mut emitter = emitter.suspend().resume(&mut environment);
        let second = emitter.choice(request);
        assert_eq!(first, second);
        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.outcome.events.as_slice(),
            [
                ExecutionEvent::Choice { cached: false, .. },
                ExecutionEvent::Choice { cached: true, .. }
            ]
        ));
        let observations: Vec<_> = execution
            .outcome
            .events
            .iter()
            .filter_map(|event| match event {
                ExecutionEvent::Choice {
                    spec,
                    context,
                    cached,
                    ..
                } => Some((spec.id.0, context.observation, *cached)),
                _ => None,
            })
            .collect();
        assert_eq!(observations, [(0, 41, false), (1, 42, true)]);
    }

    #[test]
    fn taken_vm_trap_if_suppresses_following_write_but_false_guard_continues() {
        let (taken, taken_environment) = execute_guarded_program(&TRUE_GUARD_PROGRAM);
        assert!(matches!(
            taken.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit))
                if exit.kind == GUARDED_FAULT
                    && exit.source == ReferenceExitSource::GuardedFault
        ));
        assert!(taken.outcome.events.is_empty());
        assert!(taken_environment.register(TEST_SP).is_none());
        assert_eq!(
            taken.visible_state,
            ArchitecturallyVisibleState::Exact(StateDelta::default())
        );

        let (continued, continued_environment) = execute_guarded_program(&FALSE_GUARD_PROGRAM);
        assert!(matches!(
            continued.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert!(matches!(
            continued.outcome.events.as_slice(),
            [ExecutionEvent::RegisterWrite(_)]
        ));
        assert_eq!(
            continued_environment
                .register(TEST_SP)
                .expect("false guard permits the following write")
                .low_u64(),
            0x55
        );
    }

    #[test]
    fn restartable_fault_distinguishes_raw_mutation_from_visible_state() {
        let register = RegisterDesc::physical(0, 9, 64);
        let fault = FaultKind::new(
            "test.restartable",
            architectura_core::FaultTrigger::Page,
            architectura_core::FaultClass::Fault,
        );
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let value = emitter.imm(0x99, 64);
        emitter.write_reg(register, value);
        let condition = emitter.imm(1, 1);
        emitter.trap_if(condition, fault);
        let execution = emitter.finish_vm(Ok(fallthrough()));

        assert_eq!(execution.outcome.state_delta.registers.len(), 1);
        assert!(matches!(
            execution.visible_state,
            ArchitecturallyVisibleState::Unsupported {
                boundary: ReferenceVisibilityBoundary::RestartableRollbackRequired,
                ref known_visible_prefix,
            } if known_visible_prefix == &StateDelta::default()
        ));
        assert_eq!(
            environment
                .register(register)
                .expect("raw environment mutation is intentionally exposed")
                .low_u64(),
            0x99
        );
    }

    #[test]
    fn nth_memory_fault_is_an_architectural_exit_before_the_selected_store() {
        let fault = FaultKind::new(
            "test.nth-memory",
            architectura_core::FaultTrigger::Page,
            architectura_core::FaultClass::Fault,
        );
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
        let mut environment = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::stores(NonZeroUsize::new(2).unwrap(), fault),
        );
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let first_address = emitter.imm(0x1000, 64);
        let first_value = emitter.imm(0xaa, 8);
        emitter.store(first_address, first_value, request.clone());
        let faulting_address = emitter.imm(0x2000, 64);
        let faulting_value = emitter.imm(0xbb, 8);
        emitter.store(faulting_address, faulting_value, request.clone());
        let suppressed_address = emitter.imm(0x3000, 64);
        let suppressed_value = emitter.imm(0xcc, 8);
        emitter.store(suppressed_address, suppressed_value, request);

        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(
                ReferenceArchitecturalExit {
                    kind,
                    source: ReferenceExitSource::MemoryAccessFault,
                    error_code: None,
                }
            )) if kind == fault
        ));
        assert!(matches!(
            execution.outcome.events.as_slice(),
            [ExecutionEvent::MemoryStore(delta)] if delta.address.low_u64() == 0x1000
        ));
        assert!(matches!(
            execution.trace.as_slice(),
            [
                ReferenceTraceEvent::External { event_index: 0 },
                ReferenceTraceEvent::MemoryFault {
                    kind,
                    access: MemoryAccessKind::Store,
                    ordinal: 2,
                    address,
                    ..
                }
            ] if *kind == fault && address.low_u64() == 0x2000
        ));
        assert!(matches!(
            execution.visible_state,
            ArchitecturallyVisibleState::Unsupported {
                boundary: ReferenceVisibilityBoundary::RestartableRollbackRequired,
                ref known_visible_prefix,
            } if known_visible_prefix == &StateDelta::default()
        ));
        assert!(environment.injected());
        assert_eq!(environment.selected_accesses(), 2);
        assert_eq!(
            environment
                .inner()
                .memory_byte(AddrSpace::Data, &BitVector::from_u64(0x1000, 64).unwrap()),
            Some(0xaa)
        );
        assert_eq!(
            environment
                .inner()
                .memory_byte(AddrSpace::Data, &BitVector::from_u64(0x2000, 64).unwrap()),
            None,
            "the faulting store must not reach the inner environment"
        );
        assert_eq!(
            environment
                .inner()
                .memory_byte(AddrSpace::Data, &BitVector::from_u64(0x3000, 64).unwrap()),
            None,
            "architectural exit must suppress later accesses"
        );
    }

    #[test]
    fn suppressed_conditional_access_does_not_advance_fault_ordinal() {
        let fault = FaultKind::new(
            "test.conditional-nth-memory",
            architectura_core::FaultTrigger::Page,
            architectura_core::FaultClass::Fault,
        );
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
        let mut environment = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::stores(NonZeroUsize::new(1).unwrap(), fault),
        );
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        emitter.set_transaction_model(TransactionModel::Progressive);
        emitter.set_progress_model(ProgressModel::CanonicalPrefix);
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(0xaa, 8);
        let disabled = emitter.imm(0, 1);
        emitter.store_cond(
            address,
            value,
            disabled,
            request.clone().conventional_guarded_store(),
        );
        let faulting_address = emitter.imm(0x2000, 64);
        let faulting_value = emitter.imm(0xbb, 8);
        emitter.store(faulting_address, faulting_value, request);

        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit))
                if exit.kind == fault && exit.source == ReferenceExitSource::MemoryAccessFault
        ));
        assert!(matches!(
            execution.visible_state,
            ArchitecturallyVisibleState::CanonicalPrefix(ref state) if state == &StateDelta::default()
        ));
        assert!(matches!(
            execution.trace.as_slice(),
            [
                ReferenceTraceEvent::TransactionModel(TransactionModel::Progressive),
                ReferenceTraceEvent::ProgressModel(ProgressModel::CanonicalPrefix),
                ReferenceTraceEvent::GuardedMemory { taken: false, .. },
                ReferenceTraceEvent::MemoryFault { ordinal: 1, .. },
            ]
        ));
        assert_eq!(environment.selected_accesses(), 1);
    }

    fn probe_request() -> MemoryAccessRequest {
        MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little)
    }

    fn probe_fault() -> FaultKind {
        FaultKind::new(
            "test.write-probe",
            architectura_core::FaultTrigger::Page,
            architectura_core::FaultClass::Fault,
        )
    }

    fn seeded_memory() -> ConcreteEnvironment {
        let mut environment = ConcreteEnvironment::new();
        crate::reference::environment::MemoryEnvironment::store_memory(
            &mut environment,
            &BitVector::from_u64(0x1000, 64).unwrap(),
            &BitVector::from_u64(0x4433_2211, 32).unwrap(),
            &probe_request(),
        )
        .unwrap();
        environment
    }

    fn memory_bytes(environment: &ConcreteEnvironment, base: u64) -> Vec<Option<u8>> {
        (base..base + 4)
            .map(|address| {
                environment.memory_byte(AddrSpace::Data, &BitVector::from_u64(address, 64).unwrap())
            })
            .collect()
    }

    #[test]
    fn denied_write_probe_is_a_store_fault_that_changes_no_memory() {
        let fault = probe_fault();
        let mut environment = FaultInjectingEnvironment::new(
            seeded_memory(),
            NthMemoryFault::stores(NonZeroUsize::new(1).unwrap(), fault),
        );
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let address = emitter.imm(0x1000, 64);
        emitter.probe_write(address, None, probe_request());

        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit))
                if exit.kind == fault && exit.source == ReferenceExitSource::MemoryAccessFault
        ));
        assert!(execution.outcome.events.is_empty());
        assert!(execution.outcome.state_delta.memory.is_empty());
        assert!(matches!(
            execution.trace.as_slice(),
            [ReferenceTraceEvent::MemoryFault {
                kind,
                access: MemoryAccessKind::Store,
                ordinal: 1,
                address,
                ..
            }] if *kind == fault && address.low_u64() == 0x1000
        ));
        assert_eq!(
            memory_bytes(environment.inner(), 0x1000),
            [Some(0x11), Some(0x22), Some(0x33), Some(0x44)]
        );
    }

    #[test]
    fn permitted_write_probe_records_the_probe_and_writes_nothing() {
        let mut environment = seeded_memory();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let seeded = emitter.imm(0x1000, 64);
        emitter.probe_write(seeded, None, probe_request());
        let uninitialized = emitter.imm(0x2000, 64);
        emitter.probe_write(uninitialized, None, probe_request());

        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert!(matches!(
            execution.outcome.events.as_slice(),
            [
                ExecutionEvent::MemoryWriteProbe { address: first, request: first_request },
                ExecutionEvent::MemoryWriteProbe { address: second, .. },
            ] if first.low_u64() == 0x1000
                && second.low_u64() == 0x2000
                && first_request == &probe_request()
        ));
        assert_eq!(execution.outcome.stats.memory_write_probes, 2);
        assert_eq!(execution.outcome.stats.memory_writes, 0);
        assert!(execution.outcome.state_delta.memory.is_empty());
        assert!(matches!(
            execution.trace.as_slice(),
            [
                ReferenceTraceEvent::External { event_index: 0 },
                ReferenceTraceEvent::External { event_index: 1 },
            ]
        ));
        assert_eq!(
            memory_bytes(&environment, 0x1000),
            [Some(0x11), Some(0x22), Some(0x33), Some(0x44)]
        );
        assert_eq!(memory_bytes(&environment, 0x2000), [None; 4]);
    }

    #[test]
    fn false_guarded_write_probe_skips_the_environment_and_cannot_fault() {
        let fault = probe_fault();
        let mut environment = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::stores(NonZeroUsize::new(1).unwrap(), fault),
        );
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let address = emitter.imm(0x1000, 64);
        let disabled = emitter.imm(0, 1);
        emitter.probe_write(
            address,
            Some(disabled),
            probe_request().conventional_guarded_store(),
        );

        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert!(execution.outcome.events.is_empty());
        assert_eq!(execution.outcome.stats.memory_write_probes, 0);
        assert!(matches!(
            execution.trace.as_slice(),
            [ReferenceTraceEvent::GuardedWriteProbe { condition, taken: false, .. }]
                if condition.is_zero()
        ));
        assert!(!environment.injected());
        assert_eq!(environment.selected_accesses(), 0);
    }

    #[test]
    fn true_guarded_write_probe_behaves_as_unguarded() {
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let address = emitter.imm(0x1000, 64);
        let enabled = emitter.imm(1, 1);
        emitter.probe_write(
            address,
            Some(enabled),
            probe_request().conventional_guarded_store(),
        );
        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert!(matches!(
            execution.outcome.events.as_slice(),
            [ExecutionEvent::MemoryWriteProbe { address, .. }] if address.low_u64() == 0x1000
        ));
        assert_eq!(execution.outcome.stats.memory_write_probes, 1);
        assert!(matches!(
            execution.trace.as_slice(),
            [
                ReferenceTraceEvent::GuardedWriteProbe { taken: true, .. },
                ReferenceTraceEvent::External { event_index: 0 },
            ]
        ));
        assert_eq!(memory_bytes(&environment, 0x1000), [None; 4]);

        let fault = probe_fault();
        let mut faulting = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::stores(NonZeroUsize::new(1).unwrap(), fault),
        );
        let mut emitter = ReferenceEmitter::new(&mut faulting, ReferenceEmitterConfig::default());
        let address = emitter.imm(0x1000, 64);
        let enabled = emitter.imm(1, 1);
        emitter.probe_write(
            address,
            Some(enabled),
            probe_request().conventional_guarded_store(),
        );
        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit))
                if exit.kind == fault && exit.source == ReferenceExitSource::MemoryAccessFault
        ));
        assert!(matches!(
            execution.trace.as_slice(),
            [ReferenceTraceEvent::MemoryFault {
                access: MemoryAccessKind::Store,
                ordinal: 1,
                ..
            }]
        ));
    }

    #[test]
    fn write_probe_counts_as_a_store_for_nth_store_fault_injection() {
        let fault = probe_fault();
        let mut environment = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::stores(NonZeroUsize::new(2).unwrap(), fault),
        );
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let store_address = emitter.imm(0x1000, 64);
        let value = emitter.imm(0xaa, 8);
        emitter.store(
            store_address,
            value,
            MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little),
        );
        let probe_address = emitter.imm(0x2000, 64);
        emitter.probe_write(probe_address, None, probe_request());

        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit))
                if exit.kind == fault && exit.source == ReferenceExitSource::MemoryAccessFault
        ));
        assert!(matches!(
            execution.trace.as_slice(),
            [
                ReferenceTraceEvent::External { event_index: 0 },
                ReferenceTraceEvent::MemoryFault {
                    access: MemoryAccessKind::Store,
                    ordinal: 2,
                    address,
                    ..
                },
            ] if address.low_u64() == 0x2000
        ));
        assert!(environment.injected());
        assert_eq!(environment.selected_accesses(), 2);
    }

    #[test]
    fn unconditional_fault_is_terminal_and_checkpoint_prefix_is_reported() {
        let committed_register = RegisterDesc::physical(0, 10, 64);
        let rolled_back_register = RegisterDesc::physical(0, 11, 64);
        let fault = FaultKind::new(
            "test.unconditional",
            architectura_core::FaultTrigger::Page,
            architectura_core::FaultClass::Fault,
        );
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let committed_value = emitter.imm(0x11, 64);
        emitter.write_reg(committed_register, committed_value);
        emitter.commit_effects();
        let uncommitted_value = emitter.imm(0x22, 64);
        emitter.write_reg(rolled_back_register, uncommitted_value);
        let suppressed_value = emitter.imm(0x33, 64);
        emitter.fault(fault);
        emitter.write_reg(rolled_back_register, suppressed_value);

        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(
                ReferenceArchitecturalExit {
                    kind,
                    source: ReferenceExitSource::UnconditionalFault,
                    error_code: None,
                }
            )) if kind == fault
        ));
        assert_eq!(execution.outcome.state_delta.registers.len(), 2);
        let ArchitecturallyVisibleState::Unsupported {
            boundary: ReferenceVisibilityBoundary::RestartableRollbackRequired,
            known_visible_prefix,
        } = execution.visible_state
        else {
            panic!("restartable post-checkpoint mutation must require rollback")
        };
        assert_eq!(known_visible_prefix.registers.len(), 1);
        assert_eq!(
            known_visible_prefix.registers[0].register,
            committed_register
        );
        assert_eq!(
            environment
                .register(rolled_back_register)
                .expect("raw environment retains the uncommitted mutation")
                .low_u64(),
            0x22,
            "the post-fault write must be suppressed"
        );
    }

    #[test]
    fn permitted_memory_subset_keeps_checkpoint_and_ordered_optional_stores_distinct() {
        let committed_register = RegisterDesc::physical(0, 12, 64);
        let rolled_back_register = RegisterDesc::physical(0, 13, 64);
        let fault = FaultKind::new(
            "test.permitted-memory-subset",
            architectura_core::FaultTrigger::Page,
            architectura_core::FaultClass::Fault,
        );
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        emitter.set_transaction_model(TransactionModel::PermittedMemorySubset);
        let committed_value = emitter.imm(0x11, 64);
        emitter.write_reg(committed_register, committed_value);
        let committed_address = emitter.imm(0x1000, 64);
        let committed_byte = emitter.imm(0xaa, 8);
        emitter.store(committed_address, committed_byte, request.clone());
        emitter.commit_effects();

        let first_address = emitter.imm(0x2000, 64);
        let first_byte = emitter.imm(0xbb, 8);
        emitter.store(first_address, first_byte, request.clone());
        let rolled_back_value = emitter.imm(0x22, 64);
        emitter.write_reg(rolled_back_register, rolled_back_value);
        let second_address = emitter.imm(0x3000, 64);
        let second_byte = emitter.imm(0xcc, 8);
        emitter.store(second_address, second_byte, request);
        emitter.fault(fault);

        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert_eq!(
            execution.metadata.transaction_model,
            TransactionModel::PermittedMemorySubset
        );
        assert!(
            matches!(
                &execution.completion,
                Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == fault
            ),
            "unexpected completion: {:?}",
            execution.completion
        );
        let ArchitecturallyVisibleState::PermittedMemorySubset {
            known_visible,
            optionally_visible,
        } = execution.visible_state
        else {
            panic!("subset-visible stores must remain a relation, not one state")
        };
        assert_eq!(known_visible.registers.len(), 1);
        assert_eq!(known_visible.registers[0].register, committed_register);
        assert_eq!(known_visible.memory.len(), 1);
        assert_eq!(known_visible.memory[0].address.low_u64(), 0x1000);
        assert_eq!(optionally_visible.len(), 2);
        let ReferenceMemoryMutation::Store {
            event_index: first_event,
            delta: first,
        } = &optionally_visible[0]
        else {
            panic!("first optional mutation must retain its concrete store delta")
        };
        let ReferenceMemoryMutation::Store {
            event_index: second_event,
            delta: second,
        } = &optionally_visible[1]
        else {
            panic!("second optional mutation must retain its concrete store delta")
        };
        assert_eq!((*first_event, *second_event), (2, 4));
        assert_eq!(first.address.low_u64(), 0x2000);
        assert_eq!(second.address.low_u64(), 0x3000);
        assert!(known_visible
            .registers
            .iter()
            .all(|delta| delta.register != rolled_back_register));
        assert_eq!(execution.outcome.state_delta.registers.len(), 2);
        assert_eq!(execution.outcome.state_delta.memory.len(), 3);
    }

    #[test]
    fn partial_operations_capture_the_first_error_without_panicking() {
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let dividend = emitter.imm(1, 80);
        let zero = emitter.imm(0, 80);
        let result = emitter.binop(BinOp::UDiv, dividend, zero, 80);
        assert!(result.as_bitvector().is_none());
        let _ignored_after_failure = emitter.temp(64);
        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Err(ReferenceCompletionError::Emitter(
                ReferenceEmitterError::Execution(ReferenceError::Evaluation(
                    EvaluationError::Partial(PartialOperation::DivisionByZero { .. })
                ))
            ))
        ));
    }

    #[test]
    fn taken_guarded_fault_is_an_exit_and_suppresses_later_faults() {
        let fault = FaultKind::new("#DE", FaultTrigger::DivByZero, FaultClass::Fault);
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        emitter.set_transaction_model(TransactionModel::Progressive);
        emitter.set_progress_model(ProgressModel::CanonicalPrefix);
        emitter.commit_effects();
        let condition = emitter.imm(1, 1);
        emitter.trap_if(condition.clone(), fault);
        emitter.fault(fault);
        let control = SemanticControl::conditional_trap(
            condition,
            ControlTrap::new(fault, TrapPayload::None),
            ControlTarget::Direct(0x4010),
            DecodeTransitionIntent::Preserve,
            fidelity(),
        )
        .unwrap();

        let execution = emitter.finish_vm(Ok(control));
        let ReferenceCompletion::ArchitecturalExit(exit) = execution.completion.unwrap() else {
            panic!("taken guarded fault must be an architectural exit")
        };
        assert_eq!(exit.kind, fault);
        assert_eq!(exit.source, ReferenceExitSource::GuardedFault);
        assert_eq!(
            execution.metadata.transaction_model,
            TransactionModel::Progressive
        );
        assert_eq!(
            execution.metadata.progress_model,
            ProgressModel::CanonicalPrefix
        );
        assert_eq!(execution.metadata.commit_checkpoints, 1);
        assert!(execution
            .trace
            .iter()
            .any(|event| matches!(event, ReferenceTraceEvent::GuardedFault { taken: true, .. })));
        assert!(!execution
            .trace
            .iter()
            .any(|event| matches!(event, ReferenceTraceEvent::Fault { .. })));
        assert!(matches!(
            execution.visible_state,
            ArchitecturallyVisibleState::CanonicalPrefix(_)
        ));
    }

    #[test]
    fn requirements_continue_when_true_and_stop_with_their_reason_when_false() {
        let register = architectura_core::RegisterDesc::physical(1, 1, 8);
        let run = |predicate: u64| {
            let mut environment = ConcreteEnvironment::new();
            let mut emitter =
                ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
            assert!(emitter.preserves_requirements());
            let predicate = emitter.imm(predicate, 1);
            emitter.require(predicate, "test model needs the predicate");
            let value = emitter.imm(0x5a, 8);
            emitter.write_reg(register, value);
            emitter.finish_vm(Ok(fallthrough()))
        };

        let satisfied = run(1);
        assert!(matches!(
            satisfied.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert!(satisfied.trace.iter().any(|event| matches!(
            event,
            ReferenceTraceEvent::Requirement {
                satisfied: true,
                ..
            }
        )));
        assert_eq!(satisfied.outcome.state_delta.registers.len(), 1);

        let violated = run(0);
        let Ok(ReferenceCompletion::RequirementViolated { reason }) = violated.completion else {
            panic!("a false requirement must stop execution distinctly")
        };
        assert_eq!(reason, "test model needs the predicate");
        assert!(violated.trace.iter().any(|event| matches!(
            event,
            ReferenceTraceEvent::Requirement {
                satisfied: false,
                reason: "test model needs the predicate",
                ..
            }
        )));
        // Nothing after the violated requirement executes, and no state is
        // claimed visible.
        assert!(violated.outcome.state_delta.registers.is_empty());
        assert!(matches!(
            violated.visible_state,
            ArchitecturallyVisibleState::Unsupported {
                boundary: ReferenceVisibilityBoundary::RequirementViolated,
                ..
            }
        ));
    }

    #[test]
    fn exact_vector_override_uses_the_independent_lane_evaluator() {
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let left = emitter.imm(0xff01, 16);
        let right = emitter.imm(0x0101, 16);
        let result = emitter.vec_binop(BinOp::Add, left, right, 8, 2);
        assert_eq!(result.as_bitvector().unwrap().low_u64(), 0x0002);
        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
    }
    #[test]
    fn reporting_load_suppresses_false_guards_and_reports_only_guest_faults() {
        let fault = FaultKind::new(
            "test.reporting",
            architectura_core::FaultTrigger::Page,
            architectura_core::FaultClass::Fault,
        );
        let mut environment = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::loads(NonZeroUsize::new(1).unwrap(), fault),
        );
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little)
            .conventional_guarded_load();
        let address = emitter.imm(0x1000, 64);
        let no = emitter.imm(0, 1);
        let (data, failed) = emitter.load_try(address.clone(), no, request.clone());
        assert_eq!(data.as_bitvector().unwrap().low_u64(), 0);
        assert_eq!(failed.as_bitvector().unwrap().low_u64(), 0);
        let yes = emitter.imm(1, 1);
        let (data, failed) = emitter.load_try(address, yes, request);
        assert_eq!(data.as_bitvector().unwrap().low_u64(), 0);
        assert_eq!(failed.as_bitvector().unwrap().low_u64(), 1);
        let execution = emitter.finish_vm(Ok(fallthrough()));
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert!(execution.trace.iter().any(|e| matches!(e, ReferenceTraceEvent::SuppressedMemoryFault { kind, .. } if *kind == fault)));
        assert_eq!(environment.selected_accesses(), 1);
        assert!(execution.outcome.state_delta.memory.is_empty());
    }
    #[test]
    fn reporting_load_preserves_environment_errors_as_errors() {
        let mut environment = ConcreteEnvironment::new();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little)
            .conventional_guarded_load();
        let address = emitter.imm(0x1000, 64);
        let yes = emitter.imm(1, 1);
        let (data, failed) = emitter.load_try(address, yes, request);
        assert!(data.as_bitvector().is_none());
        assert!(failed.as_bitvector().is_none());
        assert!(emitter.finish_vm(Ok(fallthrough())).completion.is_err());
    }
}
