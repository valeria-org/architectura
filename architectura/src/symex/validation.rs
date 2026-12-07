//! Deterministic, solver-neutral instruction-validation obligations.
//!
//! This layer deliberately reuses [`crate::symex::ProofObligation`] as its sole term
//! language. It adds instruction identity, source/rewrite provenance, explicit
//! quantification, architectural state/control observations, and a snapshot of
//! every limit used to produce the bounded path artifact.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use crate::ir::{
    FunctionDeletedPureMapping, FunctionEventMapping, FunctionOriginMapping,
    FunctionTransformMappings, FunctionTransformPass, FunctionValueMapping, FunctionValueSite,
    SsaTarget,
};
use crate::simplify::FunctionSimplifyReport;
use architectura_core::{
    AddressSpaceResolution, ChoiceKey, ChoiceKind, ChoiceScope, ControlStopReason,
    MemoryAccessRequest, RegisterId, SemanticFidelity, SemanticProgramIdentity, SemanticSite,
    TrapPayload,
};

use crate::symex::obligation::{proof_has_definedness_root, proof_term_is_potentially_invalid};
use crate::symex::{
    BudgetKind, ConcolicBoundary, ConcolicLimits, ConcolicValue, ExecutionConfig, ExprError,
    ExprId, PathExit, PathResult, PolicyDomain, PolicyError, ProofChoice, ProofChoiceDomain,
    ProofFaultKind, ProofInput, ProofObligation, ProofObligationBuilder, ProofObligationError,
    ProofObligationLimits, ProofOutputKind, ProofRootKind, ProofTermName, ProofTermOp,
    SymbolicBlockId, SymbolicOrigin, SymbolicProgram, SymbolicStateDelta, SymbolicTarget,
    UnsupportedReason,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

pub const INSTRUCTION_VALIDATION_ARTIFACT_SCHEMA: &str = "archsem.symex-instruction-validation";
pub const INSTRUCTION_VALIDATION_ARTIFACT_VERSION: InstructionValidationArtifactVersion =
    InstructionValidationArtifactVersion { major: 2, minor: 0 };

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationArtifactVersion {
    pub major: u16,
    pub minor: u16,
}

/// Stable caller-owned identity of the instruction case being validated.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationIdentity {
    pub provider: String,
    pub architecture: String,
    pub address: Option<u64>,
    pub bytes: Vec<u8>,
    pub mnemonic: String,
    pub case_id: String,
    pub semantic_program: Option<SemanticProgramIdentity>,
}

impl InstructionValidationIdentity {
    pub fn new(
        provider: impl Into<String>,
        architecture: impl Into<String>,
        mnemonic: impl Into<String>,
        case_id: impl Into<String>,
    ) -> Self {
        Self {
            provider: provider.into(),
            architecture: architecture.into(),
            address: None,
            bytes: Vec::new(),
            mnemonic: mnemonic.into(),
            case_id: case_id.into(),
            semantic_program: None,
        }
    }

    pub const fn with_address(mut self, address: u64) -> Self {
        self.address = Some(address);
        self
    }

    pub fn with_bytes(mut self, bytes: impl Into<Vec<u8>>) -> Self {
        self.bytes = bytes.into();
        self
    }

    pub fn with_semantic_program(mut self, program: SemanticProgramIdentity) -> Self {
        self.semantic_program = Some(program);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationValueSite {
    pub block: u32,
    pub fragment: u32,
    pub value: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationEventSite {
    pub block: u32,
    pub fragment: u32,
    pub event: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationValueMapping {
    pub old: InstructionValidationValueSite,
    pub new: Option<InstructionValidationValueSite>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationEventMapping {
    pub old: InstructionValidationEventSite,
    pub new: Option<InstructionValidationEventSite>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationOriginMapping {
    pub old_event: InstructionValidationEventSite,
    pub old_origin: u32,
    pub new_event: Option<InstructionValidationEventSite>,
    pub new_origin: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationDeletedPureMapping {
    pub source_event: InstructionValidationEventSite,
    pub source_values: Vec<InstructionValidationValueSite>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationRewritePass {
    ExpressionForward,
    DirectedSimplify,
    RegisterSccp,
    ConstantControlFlow,
    RegisterDce,
    /// Compatibility projection for a producer which supplied only the
    /// historical flat mapping views.
    Unstaged,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationRewriteStage {
    pub iteration: u32,
    pub ordinal: u32,
    pub pass: InstructionValidationRewritePass,
    pub values: Vec<InstructionValidationValueMapping>,
    pub events: Vec<InstructionValidationEventMapping>,
    pub origins: Vec<InstructionValidationOriginMapping>,
    pub deleted_pure: Vec<InstructionValidationDeletedPureMapping>,
}

/// Optional stable link from one proof term to the neutral IR sites which
/// produced it. The sites name the post-rewrite function represented by the
/// obligation; rewrite stages can be walked backwards to recover source sites.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationTermSourceBinding {
    pub term: ProofTermName,
    pub values: Vec<InstructionValidationValueSite>,
    pub events: Vec<InstructionValidationEventSite>,
}

/// Optional stable link from an exported execution-event ordinal to the
/// post-rewrite neutral IR event which authored it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationExecutionEventSource {
    pub event: u32,
    pub site: InstructionValidationEventSite,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationProvenance {
    /// Canonically sorted union of semantic sites reachable from retained terms.
    pub source_sites: Vec<SemanticSite>,
    /// Chronological, stage-scoped old-to-result rewrite mappings.
    pub rewrite_stages: Vec<InstructionValidationRewriteStage>,
    /// Canonically ordered, optional links from proof terms to neutral sites.
    pub term_sources: Vec<InstructionValidationTermSourceBinding>,
    /// Canonically ordered, optional links from execution events to neutral events.
    pub execution_event_sources: Vec<InstructionValidationExecutionEventSource>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationInputSource {
    ArchitecturalRegister { register: RegisterId, bits: u16 },
    BlockParameter { register: RegisterId, bits: u16 },
    ArchitecturalUnknown { register: RegisterId, bits: u16 },
    Symbol { name: Option<String> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationInput {
    pub term: ProofTermName,
    pub bits: u16,
    pub name: Option<String>,
    pub sources: Vec<InstructionValidationInputSource>,
    /// A concrete assumption selected by the producer, not a solver model.
    pub concrete: Option<ConcolicValue>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationChoiceQuantifier {
    Universal,
    Existential,
    Fixed(ConcolicValue),
}

/// Stable provider-side selector for the Nth reachable choice with one
/// architectural identity. `occurrence` is zero-based in canonical term order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationChoiceSelector {
    pub kind: ChoiceKind,
    pub scope: ChoiceScope,
    pub correlation: Option<ChoiceKey>,
    pub occurrence: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationChoice {
    /// Obligation-local choice identity and correlation anchor.
    pub term: ProofTermName,
    pub bits: u16,
    /// Retains architectural kind, scope, correlation key, and exact domain.
    pub choice: ProofChoice,
    pub quantifier: InstructionValidationChoiceQuantifier,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationOutput {
    pub kind: ProofOutputKind,
    pub term: ProofTermName,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationRegisterDelta {
    pub register: RegisterId,
    pub bits: u16,
    pub before: Option<ProofTermName>,
    pub after: Option<ProofTermName>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationStateDelta {
    Complete {
        registers: Vec<InstructionValidationRegisterDelta>,
    },
    Unavailable,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationControlTarget {
    Block { id: u32 },
    Direct { va: u64 },
    Indirect { term: ProofTermName },
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationControlCompletion {
    Return {
        target: Option<ProofTermName>,
    },
    Trap {
        kind: ProofFaultKind,
        payload: TrapPayload,
    },
    Fault {
        kind: Option<ProofFaultKind>,
    },
    Stop {
        reason: ControlStopReason,
    },
    External {
        target: InstructionValidationControlTarget,
    },
    Call {
        target: InstructionValidationControlTarget,
        continuation: Option<InstructionValidationControlTarget>,
    },
    Unreachable,
    /// Execution stopped before an architectural completion was established.
    Unavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationBudgetKind {
    Steps,
    Paths,
    BlockVisits,
    ExpressionNodes,
    SubstitutionWork,
    FeasibilityRecursion,
    MemoryEvents,
    MemoryBytes,
    PathConstraints,
    ExceptionalOutcomes,
    EventTrace,
    ConcolicDecisions,
    ConcolicAlternatives,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationUnsupportedKind {
    Load,
    ConditionalLoad,
    Store,
    ConditionalStore,
    WriteProbe,
    Transaction,
    Fence,
    AtomicRmw,
    AtomicCmpxchg,
    LoadExclusive,
    StoreExclusive,
    Checkpoint,
    Fault,
    ExceptionalTransition,
    Intrinsic,
    Call,
    MissingBlock,
    /// An explicit modeled-domain requirement was false on the path.
    Requirement,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationBlockIdentity {
    Prologue,
    Block(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationUnsupportedBoundary {
    pub kind: InstructionValidationUnsupportedKind,
    pub request: Option<MemoryAccessRequest>,
    pub fault: Option<ProofFaultKind>,
    pub block: Option<InstructionValidationBlockIdentity>,
    /// The violated requirement's reason, present iff `kind` is `Requirement`.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub requirement: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationPolicyDomain {
    Memory,
    Intrinsic,
    Call,
    Effect,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationPolicyError {
    Expression,
    Rejected {
        domain: InstructionValidationPolicyDomain,
        message: String,
    },
    ResultArity {
        domain: InstructionValidationPolicyDomain,
        expected: usize,
        actual: usize,
    },
    ResultWidth {
        domain: InstructionValidationPolicyDomain,
        index: usize,
        expected: u16,
        actual: u16,
    },
    UnexpectedCallOutput {
        register: RegisterId,
        bits: u16,
    },
    MissingCallOutput {
        register: RegisterId,
        bits: u16,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum InstructionValidationBoundary {
    Complete,
    Unsupported(Box<InstructionValidationUnsupportedBoundary>),
    BudgetExceeded(InstructionValidationBudgetKind),
    PolicyError(InstructionValidationPolicyError),
    Concolic(ConcolicBoundary),
    ExpressionError,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationCoverage {
    pub fidelity: SemanticFidelity,
    pub provenance_truncated: bool,
    pub boundary: InstructionValidationBoundary,
}

/// Independent limits for the instruction-validation wrapper. The nested
/// proof limits govern its sole term language.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationLimits {
    pub max_input_bytes: usize,
    pub max_instruction_bytes: usize,
    pub max_string_bytes: usize,
    pub max_source_sites: usize,
    pub max_rewrite_stages: usize,
    pub max_rewrite_mappings: usize,
    pub max_term_source_bindings: usize,
    pub max_event_source_bindings: usize,
    pub max_bound_value_sites: usize,
    pub max_bound_event_sites: usize,
    pub max_inputs: usize,
    pub max_choices: usize,
    pub max_preconditions: usize,
    pub max_outputs: usize,
    pub max_state_delta_registers: usize,
    pub max_value_limbs: usize,
    pub proof: ProofObligationLimits,
}

impl InstructionValidationLimits {
    pub const STANDARD: Self = Self {
        max_input_bytes: 64 * 1024 * 1024,
        max_instruction_bytes: 64 * 1024,
        max_string_bytes: 16 * 1024 * 1024,
        max_source_sites: 1_000_000,
        max_rewrite_stages: 100_000,
        max_rewrite_mappings: 4_000_000,
        max_term_source_bindings: 1_000_000,
        max_event_source_bindings: 1_000_000,
        max_bound_value_sites: 4_000_000,
        max_bound_event_sites: 4_000_000,
        max_inputs: 100_000,
        max_choices: 100_000,
        max_preconditions: 1_000_000,
        max_outputs: 1_000_000,
        max_state_delta_registers: 100_000,
        max_value_limbs: 8_000_000,
        proof: ProofObligationLimits::STANDARD,
    };
}

impl Default for InstructionValidationLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// Exact exploration and admission policy claimed by the producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationLimitSnapshot {
    pub execution: ExecutionConfig,
    pub concolic: Option<ConcolicLimits>,
    pub admission: InstructionValidationLimits,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionValidationObligation {
    pub identity: InstructionValidationIdentity,
    pub provenance: InstructionValidationProvenance,
    pub inputs: Vec<InstructionValidationInput>,
    pub choices: Vec<InstructionValidationChoice>,
    pub preconditions: Vec<ProofTermName>,
    pub outputs: Vec<InstructionValidationOutput>,
    pub state_delta: InstructionValidationStateDelta,
    pub completion: InstructionValidationControlCompletion,
    pub coverage: InstructionValidationCoverage,
    pub limits: InstructionValidationLimitSnapshot,
    /// The only expression vocabulary in this artifact.
    pub proof: ProofObligation,
}

#[cfg(feature = "serde")]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionValidationArtifact {
    pub schema: String,
    pub version: InstructionValidationArtifactVersion,
    pub core_canonical_wire_revision: u16,
    pub payload: InstructionValidationObligation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InstructionValidationFormat {
    Json,
    Ron,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InstructionValidationResource {
    InputBytes,
    InstructionBytes,
    StringBytes,
    SourceSites,
    RewriteStages,
    RewriteMappings,
    TermSourceBindings,
    EventSourceBindings,
    BoundValueSites,
    BoundEventSites,
    Inputs,
    Choices,
    Preconditions,
    Outputs,
    StateDeltaRegisters,
    ValueLimbs,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum InstructionValidationError {
    Proof(ProofObligationError),
    Expression(ExprError),
    LimitExceeded {
        resource: InstructionValidationResource,
        attempted: usize,
        limit: usize,
    },
    Invalid {
        field: &'static str,
        reason: String,
    },
    WrongSchema {
        found: String,
    },
    IncompatibleMajor {
        found: u16,
        supported: u16,
    },
    UnsupportedMinor {
        found: u16,
        supported: u16,
    },
    WrongCoreCanonicalWireRevision {
        found: u16,
        supported: u16,
    },
    Syntax {
        format: InstructionValidationFormat,
        message: String,
    },
}

impl fmt::Display for InstructionValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Proof(error) => error.fmt(formatter),
            Self::Expression(error) => error.fmt(formatter),
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "instruction-validation {resource:?} usage {attempted} exceeds limit {limit}"
            ),
            Self::Invalid { field, reason } => {
                write!(formatter, "invalid instruction-validation {field}: {reason}")
            }
            Self::WrongSchema { found } => write!(
                formatter,
                "instruction validation uses schema {found:?}; expected {INSTRUCTION_VALIDATION_ARTIFACT_SCHEMA:?}"
            ),
            Self::IncompatibleMajor { found, supported } => write!(
                formatter,
                "instruction-validation major version {found} is incompatible with supported major {supported}"
            ),
            Self::UnsupportedMinor { found, supported } => write!(
                formatter,
                "instruction-validation minor version {found} is newer than supported minor {supported}"
            ),
            Self::WrongCoreCanonicalWireRevision { found, supported } => write!(
                formatter,
                "instruction validation uses core canonical wire revision {found}; supported revision is {supported}"
            ),
            Self::Syntax { format, message } => {
                write!(formatter, "invalid {format:?} instruction validation: {message}")
            }
        }
    }
}

impl std::error::Error for InstructionValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Proof(error) => Some(error),
            Self::Expression(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ProofObligationError> for InstructionValidationError {
    fn from(error: ProofObligationError) -> Self {
        Self::Proof(error)
    }
}

impl From<ExprError> for InstructionValidationError {
    fn from(error: ExprError) -> Self {
        Self::Expression(error)
    }
}

struct RawConcreteInput(InstructionValidationInputSource, ConcolicValue);

/// Provider-side construction API. Projection consumes one already bounded
/// terminal path and never invokes a solver or performs additional exploration.
pub struct InstructionValidationObligationBuilder<'a> {
    program: &'a SymbolicProgram,
    path: &'a PathResult,
    identity: InstructionValidationIdentity,
    execution: ExecutionConfig,
    concolic: Option<ConcolicLimits>,
    rewrites: Vec<InstructionValidationRewriteStage>,
    default_quantifier: InstructionValidationChoiceQuantifier,
    choice_quantifiers: Vec<(
        InstructionValidationChoiceSelector,
        InstructionValidationChoiceQuantifier,
    )>,
    concrete_inputs: Vec<RawConcreteInput>,
}

impl<'a> InstructionValidationObligationBuilder<'a> {
    pub fn new(
        program: &'a SymbolicProgram,
        path: &'a PathResult,
        identity: InstructionValidationIdentity,
        execution: ExecutionConfig,
    ) -> Self {
        Self {
            program,
            path,
            identity,
            execution,
            concolic: None,
            rewrites: Vec::new(),
            default_quantifier: InstructionValidationChoiceQuantifier::Universal,
            choice_quantifiers: Vec::new(),
            concrete_inputs: Vec::new(),
        }
    }

    pub fn concolic_limits(&mut self, limits: ConcolicLimits) -> &mut Self {
        self.concolic = Some(limits);
        self
    }

    pub fn default_choice_quantifier(
        &mut self,
        quantifier: InstructionValidationChoiceQuantifier,
    ) -> &mut Self {
        self.default_quantifier = quantifier;
        self
    }

    pub fn choice_quantifier(
        &mut self,
        selector: InstructionValidationChoiceSelector,
        quantifier: InstructionValidationChoiceQuantifier,
    ) -> Result<&mut Self, InstructionValidationError> {
        if selector.scope.requires_correlation_key() != selector.correlation.is_some() {
            return Err(invalid(
                "choices",
                "choice selector correlation key disagrees with its scope",
            ));
        }
        if self
            .choice_quantifiers
            .iter()
            .any(|(existing, _)| *existing == selector)
        {
            return Err(invalid("choices", "duplicate choice quantifier"));
        }
        self.choice_quantifiers.push((selector, quantifier));
        Ok(self)
    }

    pub fn concrete_input(
        &mut self,
        source: InstructionValidationInputSource,
        value: ConcolicValue,
    ) -> Result<&mut Self, InstructionValidationError> {
        if let Some(bits) = input_source_bits(&source) {
            validate_concrete_value(&value, bits)?;
        } else {
            if matches!(
                source,
                InstructionValidationInputSource::Symbol { name: None }
            ) {
                return Err(invalid(
                    "inputs",
                    "an unnamed symbol has no stable public concrete-input selector",
                ));
            }
            value
                .validate_canonical()
                .map_err(|error| invalid("inputs", format!("invalid concrete value: {error}")))?;
        }
        self.concrete_inputs.push(RawConcreteInput(source, value));
        Ok(self)
    }

    pub fn rewrite_mappings(
        &mut self,
        mappings: &FunctionTransformMappings,
    ) -> Result<&mut Self, InstructionValidationError> {
        self.rewrites = project_rewrite_mappings(mappings)?;
        Ok(self)
    }

    pub fn simplification(
        &mut self,
        report: &FunctionSimplifyReport,
    ) -> Result<&mut Self, InstructionValidationError> {
        self.rewrite_mappings(&report.mappings)
    }

    pub fn build(
        self,
        limits: &InstructionValidationLimits,
    ) -> Result<InstructionValidationObligation, InstructionValidationError> {
        let mut proof_builder = ProofObligationBuilder::from_program_path(self.program, self.path);
        if let SymbolicStateDelta::Complete { registers } = &self.path.state_delta {
            for delta in registers.values() {
                if let Some(before) = delta.before {
                    proof_builder.retain_expression(before)?;
                }
                if let Some(after) = delta.after {
                    proof_builder.retain_expression(after)?;
                }
            }
        }
        retain_exit_targets(&mut proof_builder, &self.path.exit)?;
        let (mut proof, names) = proof_builder.build_with_names(&limits.proof)?;

        // Every reachable symbol is a validation input; selection is no longer
        // dependent on incidental caller knowledge of arena-local SymbolIds.
        proof.inputs = proof
            .terms
            .iter()
            .filter_map(|term| match &term.op {
                ProofTermOp::Symbol { name } => Some(ProofInput {
                    term: term.name.clone(),
                    name: name.clone(),
                    bits: term.bits,
                }),
                _ => None,
            })
            .collect();
        proof.validate(&limits.proof)?;

        let mut inputs = derive_inputs(&proof);
        attach_concrete_inputs(&mut inputs, self.concrete_inputs)?;
        let choices = derive_choices(&proof, self.default_quantifier, self.choice_quantifiers)?;
        let preconditions = derive_preconditions(&proof);
        let outputs = derive_outputs(&proof);
        let state_delta = project_state_delta(&self.path.state_delta, &names)?;
        let completion = project_completion(&self.path.exit, &names)?;
        let coverage = InstructionValidationCoverage {
            fidelity: derived_fidelity(&proof),
            provenance_truncated: proof
                .terms
                .iter()
                .any(|term| term.metadata.provenance.truncated),
            boundary: project_boundary(&self.path.exit),
        };
        let obligation = InstructionValidationObligation {
            identity: self.identity,
            provenance: InstructionValidationProvenance {
                source_sites: derive_source_sites(&proof),
                rewrite_stages: self.rewrites,
                term_sources: Vec::new(),
                execution_event_sources: Vec::new(),
            },
            inputs,
            choices,
            preconditions,
            outputs,
            state_delta,
            completion,
            coverage,
            limits: InstructionValidationLimitSnapshot {
                execution: self.execution,
                concolic: self.concolic,
                admission: *limits,
            },
            proof,
        };
        obligation.validate(limits)?;
        Ok(obligation)
    }
}

impl InstructionValidationObligation {
    pub fn from_program_path(
        program: &SymbolicProgram,
        path: &PathResult,
        identity: InstructionValidationIdentity,
        execution: ExecutionConfig,
        limits: &InstructionValidationLimits,
    ) -> Result<Self, InstructionValidationError> {
        InstructionValidationObligationBuilder::new(program, path, identity, execution)
            .build(limits)
    }

    /// Associate a proof term with one or more stable post-rewrite neutral IR
    /// sites. Inputs are canonicalized; duplicate term bindings are rejected.
    pub fn bind_term_sources(
        &mut self,
        term: ProofTermName,
        mut values: Vec<InstructionValidationValueSite>,
        mut events: Vec<InstructionValidationEventSite>,
    ) -> Result<(), InstructionValidationError> {
        if self
            .provenance
            .term_sources
            .iter()
            .any(|binding| binding.term == term)
        {
            return Err(invalid(
                "provenance.term_sources",
                format!("term {term} already has a source binding"),
            ));
        }
        values.sort_unstable();
        values.dedup();
        events.sort_unstable();
        events.dedup();
        self.provenance
            .term_sources
            .push(InstructionValidationTermSourceBinding {
                term,
                values,
                events,
            });
        self.provenance
            .term_sources
            .sort_by_key(|binding| binding.term.index().unwrap_or(usize::MAX));
        Ok(())
    }

    /// Associate an exported execution-event ordinal with its stable
    /// post-rewrite neutral IR event site.
    pub fn bind_execution_event_source(
        &mut self,
        event: u32,
        site: InstructionValidationEventSite,
    ) -> Result<(), InstructionValidationError> {
        if self
            .provenance
            .execution_event_sources
            .iter()
            .any(|binding| binding.event == event)
        {
            return Err(invalid(
                "provenance.execution_event_sources",
                format!("execution event {event} already has a source binding"),
            ));
        }
        self.provenance
            .execution_event_sources
            .push(InstructionValidationExecutionEventSource { event, site });
        self.provenance
            .execution_event_sources
            .sort_unstable_by_key(|binding| binding.event);
        Ok(())
    }
}

fn invalid(field: &'static str, reason: impl Into<String>) -> InstructionValidationError {
    InstructionValidationError::Invalid {
        field,
        reason: reason.into(),
    }
}

fn check_limit(
    resource: InstructionValidationResource,
    attempted: usize,
    limit: usize,
) -> Result<(), InstructionValidationError> {
    if attempted > limit {
        return Err(InstructionValidationError::LimitExceeded {
            resource,
            attempted,
            limit,
        });
    }
    Ok(())
}

fn add_limited(
    used: &mut usize,
    amount: usize,
    resource: InstructionValidationResource,
    limit: usize,
) -> Result<(), InstructionValidationError> {
    let attempted = used.checked_add(amount).unwrap_or(usize::MAX);
    check_limit(resource, attempted, limit)?;
    *used = attempted;
    Ok(())
}

fn validate_concrete_value(
    value: &ConcolicValue,
    expected_bits: u16,
) -> Result<(), InstructionValidationError> {
    value
        .validate_canonical()
        .map_err(|error| invalid("inputs", format!("invalid concrete value: {error}")))?;
    if value.bits() != expected_bits {
        return Err(invalid(
            "inputs",
            format!(
                "concrete value is {} bits, expected {expected_bits}",
                value.bits()
            ),
        ));
    }
    Ok(())
}

fn input_source_bits(source: &InstructionValidationInputSource) -> Option<u16> {
    match source {
        InstructionValidationInputSource::ArchitecturalRegister { bits, .. }
        | InstructionValidationInputSource::BlockParameter { bits, .. }
        | InstructionValidationInputSource::ArchitecturalUnknown { bits, .. } => Some(*bits),
        InstructionValidationInputSource::Symbol { .. } => None,
    }
}

fn retain_exit_targets(
    builder: &mut ProofObligationBuilder<'_>,
    exit: &PathExit,
) -> Result<(), ProofObligationError> {
    let mut retain_target = |target: &SymbolicTarget| match target {
        SsaTarget::Indirect { value, .. } => builder.retain_expression(*value).map(|_| ()),
        SsaTarget::Block { .. } | SsaTarget::Direct { .. } => Ok(()),
    };
    match exit {
        PathExit::Return {
            target: Some(target),
        } => {
            builder.retain_expression(*target)?;
        }
        PathExit::External { target } => retain_target(target)?,
        PathExit::Call {
            target,
            continuation,
        } => {
            retain_target(target)?;
            if let Some(continuation) = continuation {
                retain_target(continuation)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn derive_inputs(proof: &ProofObligation) -> Vec<InstructionValidationInput> {
    proof
        .inputs
        .iter()
        .map(|input| {
            let term = proof_term(proof, &input.term)
                .expect("proof inputs were validated before validation projection");
            let mut sources = vec![InstructionValidationInputSource::Symbol {
                name: input.name.clone(),
            }];
            sources.extend(term.metadata.provenance.origins.iter().filter_map(
                |origin| match origin {
                    SymbolicOrigin::ArchitecturalInput { register, bits } => {
                        Some(InstructionValidationInputSource::ArchitecturalRegister {
                            register: *register,
                            bits: *bits,
                        })
                    }
                    SymbolicOrigin::BlockInput { register, bits } => {
                        Some(InstructionValidationInputSource::BlockParameter {
                            register: *register,
                            bits: *bits,
                        })
                    }
                    SymbolicOrigin::ArchitecturalUnknown { register, bits } => {
                        Some(InstructionValidationInputSource::ArchitecturalUnknown {
                            register: *register,
                            bits: *bits,
                        })
                    }
                    SymbolicOrigin::SemanticSite(_) => None,
                },
            ));
            sources.sort();
            sources.dedup();
            InstructionValidationInput {
                term: input.term.clone(),
                bits: input.bits,
                name: input.name.clone(),
                sources,
                concrete: None,
            }
        })
        .collect()
}

fn attach_concrete_inputs(
    inputs: &mut [InstructionValidationInput],
    concrete: Vec<RawConcreteInput>,
) -> Result<(), InstructionValidationError> {
    for RawConcreteInput(source, value) in concrete {
        let matches: Vec<_> = inputs
            .iter()
            .enumerate()
            .filter_map(|(index, input)| input.sources.contains(&source).then_some(index))
            .collect();
        if matches.len() != 1 {
            return Err(invalid(
                "inputs",
                format!(
                    "concrete input source matched {} projected inputs, expected one",
                    matches.len()
                ),
            ));
        }
        let index = matches[0];
        validate_concrete_value(&value, inputs[index].bits)?;
        if inputs[index].concrete.replace(value).is_some() {
            return Err(invalid("inputs", "duplicate concrete input assumption"));
        }
    }
    Ok(())
}

fn derive_choices(
    proof: &ProofObligation,
    default_quantifier: InstructionValidationChoiceQuantifier,
    selected: Vec<(
        InstructionValidationChoiceSelector,
        InstructionValidationChoiceQuantifier,
    )>,
) -> Result<Vec<InstructionValidationChoice>, InstructionValidationError> {
    let mut choices: Vec<_> = proof
        .terms
        .iter()
        .filter_map(|term| {
            let ProofTermOp::Choice(choice) = &term.op else {
                return None;
            };
            Some(InstructionValidationChoice {
                term: term.name.clone(),
                bits: term.bits,
                choice: choice.clone(),
                quantifier: default_quantifier.clone(),
            })
        })
        .collect();
    let mut assigned = BTreeSet::new();
    for (selector, quantifier) in selected {
        let Some(index) = choices
            .iter()
            .enumerate()
            .filter(|(_, choice)| {
                choice.choice.kind == selector.kind
                    && choice.choice.scope == selector.scope
                    && choice.choice.correlation == selector.correlation
            })
            .nth(selector.occurrence as usize)
            .map(|(index, _)| index)
        else {
            return Err(invalid(
                "choices",
                "choice selector has no matching reachable occurrence",
            ));
        };
        if !assigned.insert(index) {
            return Err(invalid(
                "choices",
                "multiple selectors resolve to the same choice term",
            ));
        }
        choices[index].quantifier = quantifier;
    }
    for choice in &choices {
        validate_choice_quantifier(choice)?;
    }
    Ok(choices)
}

fn derive_preconditions(proof: &ProofObligation) -> Vec<ProofTermName> {
    proof
        .roots
        .iter()
        .filter(|root| matches!(root.kind, ProofRootKind::Assumption))
        .map(|root| root.term.clone())
        .collect()
}

fn derive_outputs(proof: &ProofObligation) -> Vec<InstructionValidationOutput> {
    proof
        .roots
        .iter()
        .filter_map(|root| match &root.kind {
            ProofRootKind::Output(kind) => Some(InstructionValidationOutput {
                kind: kind.clone(),
                term: root.term.clone(),
            }),
            _ => None,
        })
        .collect()
}

fn derive_source_sites(proof: &ProofObligation) -> Vec<SemanticSite> {
    proof
        .terms
        .iter()
        .flat_map(|term| term.metadata.provenance.origins.iter())
        .filter_map(|origin| match origin {
            SymbolicOrigin::SemanticSite(site) => Some(site.clone()),
            _ => None,
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn derived_fidelity(proof: &ProofObligation) -> SemanticFidelity {
    SemanticFidelity::join_dependencies(proof.terms.iter().map(|term| term.metadata.fidelity))
        .unwrap_or(SemanticFidelity::UNKNOWN)
}

fn project_state_delta(
    delta: &SymbolicStateDelta,
    names: &HashMap<ExprId, ProofTermName>,
) -> Result<InstructionValidationStateDelta, InstructionValidationError> {
    Ok(match delta {
        SymbolicStateDelta::Complete { registers } => InstructionValidationStateDelta::Complete {
            registers: registers
                .iter()
                .map(|(register, delta)| {
                    Ok(InstructionValidationRegisterDelta {
                        register: register.id,
                        bits: register.bits,
                        before: delta
                            .before
                            .map(|value| required_name(names, value, "state_delta"))
                            .transpose()?,
                        after: delta
                            .after
                            .map(|value| required_name(names, value, "state_delta"))
                            .transpose()?,
                    })
                })
                .collect::<Result<Vec<_>, InstructionValidationError>>()?,
        },
        SymbolicStateDelta::Unavailable => InstructionValidationStateDelta::Unavailable,
    })
}

fn project_completion(
    exit: &PathExit,
    names: &HashMap<ExprId, ProofTermName>,
) -> Result<InstructionValidationControlCompletion, InstructionValidationError> {
    Ok(match exit {
        PathExit::Return { target } => InstructionValidationControlCompletion::Return {
            target: target
                .map(|value| required_name(names, value, "completion"))
                .transpose()?,
        },
        PathExit::Trap { trap } => InstructionValidationControlCompletion::Trap {
            kind: trap.kind().into(),
            payload: trap.payload(),
        },
        PathExit::Fault { kind } => InstructionValidationControlCompletion::Fault {
            kind: kind.map(Into::into),
        },
        PathExit::Stop { reason } => {
            InstructionValidationControlCompletion::Stop { reason: *reason }
        }
        PathExit::External { target } => InstructionValidationControlCompletion::External {
            target: project_target(target, names)?,
        },
        PathExit::Call {
            target,
            continuation,
        } => InstructionValidationControlCompletion::Call {
            target: project_target(target, names)?,
            continuation: continuation
                .as_ref()
                .map(|target| project_target(target, names))
                .transpose()?,
        },
        PathExit::Unreachable => InstructionValidationControlCompletion::Unreachable,
        PathExit::Unsupported(_)
        | PathExit::BudgetExceeded(_)
        | PathExit::PolicyError(_)
        | PathExit::ConcolicBoundary(_)
        | PathExit::Error(_) => InstructionValidationControlCompletion::Unavailable,
    })
}

fn project_target(
    target: &SymbolicTarget,
    names: &HashMap<ExprId, ProofTermName>,
) -> Result<InstructionValidationControlTarget, InstructionValidationError> {
    Ok(match target {
        SsaTarget::Block { id, .. } => InstructionValidationControlTarget::Block { id: id.0 },
        SsaTarget::Direct { va, .. } => InstructionValidationControlTarget::Direct { va: *va },
        SsaTarget::Indirect { value, .. } => InstructionValidationControlTarget::Indirect {
            term: required_name(names, *value, "completion")?,
        },
    })
}

fn required_name(
    names: &HashMap<ExprId, ProofTermName>,
    value: ExprId,
    field: &'static str,
) -> Result<ProofTermName, InstructionValidationError> {
    names
        .get(&value)
        .cloned()
        .ok_or_else(|| invalid(field, "retained expression has no projected term"))
}

fn project_boundary(exit: &PathExit) -> InstructionValidationBoundary {
    match exit {
        PathExit::Return { .. }
        | PathExit::Trap { .. }
        | PathExit::Fault { .. }
        | PathExit::Stop { .. }
        | PathExit::External { .. }
        | PathExit::Call { .. }
        | PathExit::Unreachable => InstructionValidationBoundary::Complete,
        PathExit::Unsupported(reason) => {
            InstructionValidationBoundary::Unsupported(Box::new(project_unsupported(reason)))
        }
        PathExit::BudgetExceeded(kind) => {
            InstructionValidationBoundary::BudgetExceeded(project_budget(*kind))
        }
        PathExit::PolicyError(error) => {
            InstructionValidationBoundary::PolicyError(project_policy_error(error))
        }
        PathExit::ConcolicBoundary(boundary) => {
            InstructionValidationBoundary::Concolic(boundary.clone())
        }
        PathExit::Error(_) => InstructionValidationBoundary::ExpressionError,
    }
}

fn project_budget(kind: BudgetKind) -> InstructionValidationBudgetKind {
    match kind {
        BudgetKind::Steps => InstructionValidationBudgetKind::Steps,
        BudgetKind::Paths => InstructionValidationBudgetKind::Paths,
        BudgetKind::BlockVisits => InstructionValidationBudgetKind::BlockVisits,
        BudgetKind::ExpressionNodes => InstructionValidationBudgetKind::ExpressionNodes,
        BudgetKind::SubstitutionWork => InstructionValidationBudgetKind::SubstitutionWork,
        BudgetKind::FeasibilityRecursion => InstructionValidationBudgetKind::FeasibilityRecursion,
        BudgetKind::MemoryEvents => InstructionValidationBudgetKind::MemoryEvents,
        BudgetKind::MemoryBytes => InstructionValidationBudgetKind::MemoryBytes,
        BudgetKind::PathConstraints => InstructionValidationBudgetKind::PathConstraints,
        BudgetKind::ExceptionalOutcomes => InstructionValidationBudgetKind::ExceptionalOutcomes,
        BudgetKind::EventTrace => InstructionValidationBudgetKind::EventTrace,
        BudgetKind::ConcolicDecisions => InstructionValidationBudgetKind::ConcolicDecisions,
        BudgetKind::ConcolicAlternatives => InstructionValidationBudgetKind::ConcolicAlternatives,
    }
}

fn project_unsupported(reason: &UnsupportedReason) -> InstructionValidationUnsupportedBoundary {
    let mut requirement = None;
    let (kind, request, fault, block) = match reason {
        UnsupportedReason::Load { request } => (
            InstructionValidationUnsupportedKind::Load,
            Some(request.clone()),
            None,
            None,
        ),
        UnsupportedReason::ConditionalLoad { request } => (
            InstructionValidationUnsupportedKind::ConditionalLoad,
            Some(request.clone()),
            None,
            None,
        ),
        UnsupportedReason::Store { request } => (
            InstructionValidationUnsupportedKind::Store,
            Some(request.clone()),
            None,
            None,
        ),
        UnsupportedReason::ConditionalStore { request } => (
            InstructionValidationUnsupportedKind::ConditionalStore,
            Some(request.clone()),
            None,
            None,
        ),
        UnsupportedReason::WriteProbe { request } => (
            InstructionValidationUnsupportedKind::WriteProbe,
            Some(request.clone()),
            None,
            None,
        ),
        UnsupportedReason::Transaction { .. } => (
            InstructionValidationUnsupportedKind::Transaction,
            None,
            None,
            None,
        ),
        UnsupportedReason::Fence { .. } => (
            InstructionValidationUnsupportedKind::Fence,
            None,
            None,
            None,
        ),
        UnsupportedReason::AtomicRmw { event, .. } => (
            InstructionValidationUnsupportedKind::AtomicRmw,
            Some(event.request().clone()),
            None,
            None,
        ),
        UnsupportedReason::AtomicCmpxchg { event } => (
            InstructionValidationUnsupportedKind::AtomicCmpxchg,
            Some(event.request().clone()),
            None,
            None,
        ),
        UnsupportedReason::LoadExclusive { event } => (
            InstructionValidationUnsupportedKind::LoadExclusive,
            Some(event.request().clone()),
            None,
            None,
        ),
        UnsupportedReason::StoreExclusive { event } => (
            InstructionValidationUnsupportedKind::StoreExclusive,
            Some(event.request().clone()),
            None,
            None,
        ),
        UnsupportedReason::Checkpoint => (
            InstructionValidationUnsupportedKind::Checkpoint,
            None,
            None,
            None,
        ),
        UnsupportedReason::Fault { kind, .. } => (
            InstructionValidationUnsupportedKind::Fault,
            None,
            Some((*kind).into()),
            None,
        ),
        UnsupportedReason::ExceptionalTransition { .. } => (
            InstructionValidationUnsupportedKind::ExceptionalTransition,
            None,
            None,
            None,
        ),
        UnsupportedReason::Intrinsic { .. } => (
            InstructionValidationUnsupportedKind::Intrinsic,
            None,
            None,
            None,
        ),
        UnsupportedReason::Call { .. } => {
            (InstructionValidationUnsupportedKind::Call, None, None, None)
        }
        UnsupportedReason::MissingBlock { block } => (
            InstructionValidationUnsupportedKind::MissingBlock,
            None,
            None,
            Some(match block {
                SymbolicBlockId::Prologue => InstructionValidationBlockIdentity::Prologue,
                SymbolicBlockId::Block(block) => InstructionValidationBlockIdentity::Block(block.0),
            }),
        ),
        UnsupportedReason::Requirement { reason } => {
            requirement = Some((*reason).to_owned());
            (
                InstructionValidationUnsupportedKind::Requirement,
                None,
                None,
                None,
            )
        }
    };
    InstructionValidationUnsupportedBoundary {
        kind,
        request,
        fault,
        block,
        requirement,
    }
}

fn project_policy_domain(domain: PolicyDomain) -> InstructionValidationPolicyDomain {
    match domain {
        PolicyDomain::Memory => InstructionValidationPolicyDomain::Memory,
        PolicyDomain::Intrinsic => InstructionValidationPolicyDomain::Intrinsic,
        PolicyDomain::Call => InstructionValidationPolicyDomain::Call,
        PolicyDomain::Effect => InstructionValidationPolicyDomain::Effect,
    }
}

fn project_policy_error(error: &PolicyError) -> InstructionValidationPolicyError {
    match error {
        PolicyError::Expression(_) => InstructionValidationPolicyError::Expression,
        PolicyError::Rejected { domain, message } => InstructionValidationPolicyError::Rejected {
            domain: project_policy_domain(*domain),
            message: message.to_string(),
        },
        PolicyError::ResultArity {
            domain,
            expected,
            actual,
        } => InstructionValidationPolicyError::ResultArity {
            domain: project_policy_domain(*domain),
            expected: *expected,
            actual: *actual,
        },
        PolicyError::ResultWidth {
            domain,
            index,
            expected,
            actual,
        } => InstructionValidationPolicyError::ResultWidth {
            domain: project_policy_domain(*domain),
            index: *index,
            expected: *expected,
            actual: *actual,
        },
        PolicyError::UnexpectedCallOutput { register } => {
            InstructionValidationPolicyError::UnexpectedCallOutput {
                register: register.id,
                bits: register.bits,
            }
        }
        PolicyError::MissingCallOutput { register } => {
            InstructionValidationPolicyError::MissingCallOutput {
                register: register.id,
                bits: register.bits,
            }
        }
    }
}

fn project_rewrite_mappings(
    mappings: &FunctionTransformMappings,
) -> Result<Vec<InstructionValidationRewriteStage>, InstructionValidationError> {
    if mappings.stages.is_empty() {
        if mappings.values.is_empty() && mappings.events.is_empty() && mappings.origins.is_empty() {
            return Ok(Vec::new());
        }
        return Ok(vec![project_rewrite_stage(
            0,
            0,
            InstructionValidationRewritePass::Unstaged,
            &mappings.values,
            &mappings.events,
            &mappings.origins,
            &[],
        )?]);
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
        return Err(invalid(
            "provenance.rewrite_stages",
            "authoritative stages disagree with flat mapping views",
        ));
    }

    mappings
        .stages
        .iter()
        .map(|stage| {
            project_rewrite_stage(
                usize_to_u32(stage.iteration, "rewrite iteration")?,
                usize_to_u32(stage.ordinal, "rewrite ordinal")?,
                project_rewrite_pass(stage.pass),
                &stage.values,
                &stage.events,
                &stage.origins,
                &stage.deleted_pure,
            )
        })
        .collect()
}

fn project_rewrite_pass(pass: FunctionTransformPass) -> InstructionValidationRewritePass {
    match pass {
        FunctionTransformPass::ExpressionForward => {
            InstructionValidationRewritePass::ExpressionForward
        }
        FunctionTransformPass::DirectedSimplify => {
            InstructionValidationRewritePass::DirectedSimplify
        }
        FunctionTransformPass::RegisterSccp => InstructionValidationRewritePass::RegisterSccp,
        FunctionTransformPass::ConstantControlFlow => {
            InstructionValidationRewritePass::ConstantControlFlow
        }
        FunctionTransformPass::RegisterDce => InstructionValidationRewritePass::RegisterDce,
    }
}

fn project_rewrite_stage(
    iteration: u32,
    ordinal: u32,
    pass: InstructionValidationRewritePass,
    values: &[FunctionValueMapping],
    events: &[FunctionEventMapping],
    origins: &[FunctionOriginMapping],
    deleted_pure: &[FunctionDeletedPureMapping],
) -> Result<InstructionValidationRewriteStage, InstructionValidationError> {
    let mut values = values
        .iter()
        .map(|mapping| {
            Ok(InstructionValidationValueMapping {
                old: project_value_site(mapping.old)?,
                new: mapping.new.map(project_value_site).transpose()?,
            })
        })
        .collect::<Result<Vec<_>, InstructionValidationError>>()?;
    let mut events = events
        .iter()
        .map(|mapping| {
            Ok(InstructionValidationEventMapping {
                old: project_event_site(mapping.old)?,
                new: mapping.new.map(project_event_site).transpose()?,
            })
        })
        .collect::<Result<Vec<_>, InstructionValidationError>>()?;
    let mut origins = origins
        .iter()
        .map(|mapping| {
            Ok(InstructionValidationOriginMapping {
                old_event: project_event_site(mapping.old_event)?,
                old_origin: mapping.old_origin.0,
                new_event: mapping.new_event.map(project_event_site).transpose()?,
                new_origin: mapping.new_origin.map(|origin| origin.0),
            })
        })
        .collect::<Result<Vec<_>, InstructionValidationError>>()?;
    let mut deleted_pure = deleted_pure
        .iter()
        .map(|mapping| {
            let mut source_values = mapping
                .source_values
                .iter()
                .copied()
                .map(project_value_site)
                .collect::<Result<Vec<_>, _>>()?;
            source_values.sort();
            Ok(InstructionValidationDeletedPureMapping {
                source_event: project_event_site(mapping.source_event)?,
                source_values,
            })
        })
        .collect::<Result<Vec<_>, InstructionValidationError>>()?;
    values.sort();
    events.sort();
    origins.sort();
    deleted_pure.sort();
    Ok(InstructionValidationRewriteStage {
        iteration,
        ordinal,
        pass,
        values,
        events,
        origins,
        deleted_pure,
    })
}

fn project_value_site(
    site: FunctionValueSite,
) -> Result<InstructionValidationValueSite, InstructionValidationError> {
    Ok(InstructionValidationValueSite {
        block: site.block.0,
        fragment: usize_to_u32(site.fragment, "rewrite fragment")?,
        value: site.value.0,
    })
}

fn project_event_site(
    site: crate::ir::EventSite,
) -> Result<InstructionValidationEventSite, InstructionValidationError> {
    Ok(InstructionValidationEventSite {
        block: site.block.0,
        fragment: usize_to_u32(site.fragment, "rewrite fragment")?,
        event: site.event.0,
    })
}

fn usize_to_u32(value: usize, field: &'static str) -> Result<u32, InstructionValidationError> {
    u32::try_from(value).map_err(|_| invalid("provenance.rewrite_stages", field))
}

fn proof_term<'a>(
    proof: &'a ProofObligation,
    name: &ProofTermName,
) -> Option<&'a crate::symex::ProofTerm> {
    let index = name.index()?;
    proof.terms.get(index).filter(|term| term.name == *name)
}

fn validate_choice_quantifier(
    choice: &InstructionValidationChoice,
) -> Result<(), InstructionValidationError> {
    let InstructionValidationChoiceQuantifier::Fixed(value) = &choice.quantifier else {
        return Ok(());
    };
    validate_concrete_value(value, choice.bits)
        .map_err(|error| invalid("choices", error.to_string()))?;
    let limbs = value.limbs();
    let admitted = match &choice.choice.domain {
        ProofChoiceDomain::Any => true,
        ProofChoiceDomain::Masked {
            known_zero,
            known_one,
        } => limbs
            .iter()
            .zip(known_zero)
            .zip(known_one)
            .all(|((value, zero), one)| value & zero == 0 && value & one == *one),
        ProofChoiceDomain::UnsignedRange { min, max } => {
            compare_limbs(limbs, min).is_ge() && compare_limbs(limbs, max).is_le()
        }
        ProofChoiceDomain::Finite(values) => values.iter().any(|candidate| candidate == limbs),
    };
    if !admitted {
        return Err(invalid(
            "choices",
            format!(
                "fixed value for {} is outside its architectural domain",
                choice.term
            ),
        ));
    }
    Ok(())
}

fn compare_limbs(left: &[u64], right: &[u64]) -> std::cmp::Ordering {
    left.iter().rev().cmp(right.iter().rev())
}

impl InstructionValidationObligation {
    pub fn validate(
        &self,
        limits: &InstructionValidationLimits,
    ) -> Result<(), InstructionValidationError> {
        self.validate_body(limits)?;
        if self.limits.admission != *limits {
            self.validate_body(&self.limits.admission)?;
        }
        Ok(())
    }

    fn validate_body(
        &self,
        limits: &InstructionValidationLimits,
    ) -> Result<(), InstructionValidationError> {
        self.proof.validate(&limits.proof)?;
        validate_identity(&self.identity, limits)?;
        check_limit(
            InstructionValidationResource::SourceSites,
            self.provenance.source_sites.len(),
            limits.max_source_sites,
        )?;
        check_limit(
            InstructionValidationResource::RewriteStages,
            self.provenance.rewrite_stages.len(),
            limits.max_rewrite_stages,
        )?;
        check_limit(
            InstructionValidationResource::TermSourceBindings,
            self.provenance.term_sources.len(),
            limits.max_term_source_bindings,
        )?;
        check_limit(
            InstructionValidationResource::EventSourceBindings,
            self.provenance.execution_event_sources.len(),
            limits.max_event_source_bindings,
        )?;
        check_limit(
            InstructionValidationResource::BoundValueSites,
            self.provenance
                .term_sources
                .iter()
                .map(|binding| binding.values.len())
                .fold(0usize, usize::saturating_add),
            limits.max_bound_value_sites,
        )?;
        check_limit(
            InstructionValidationResource::BoundEventSites,
            self.provenance
                .term_sources
                .iter()
                .map(|binding| binding.events.len())
                .chain(std::iter::once(
                    self.provenance.execution_event_sources.len(),
                ))
                .fold(0usize, usize::saturating_add),
            limits.max_bound_event_sites,
        )?;
        check_limit(
            InstructionValidationResource::Inputs,
            self.inputs.len(),
            limits.max_inputs,
        )?;
        check_limit(
            InstructionValidationResource::Choices,
            self.choices.len(),
            limits.max_choices,
        )?;
        check_limit(
            InstructionValidationResource::Preconditions,
            self.preconditions.len(),
            limits.max_preconditions,
        )?;
        check_limit(
            InstructionValidationResource::Outputs,
            self.outputs.len(),
            limits.max_outputs,
        )?;

        let expected_sites = derive_source_sites(&self.proof);
        if self.provenance.source_sites != expected_sites {
            return Err(invalid(
                "provenance.source_sites",
                "sites are not the canonical union of retained term provenance",
            ));
        }
        if let Some(program) = &self.identity.semantic_program
            && self
                .provenance
                .source_sites
                .iter()
                .any(|site| site.program() != program)
        {
            return Err(invalid(
                "identity.semantic_program",
                "source site belongs to a different semantic program",
            ));
        }
        validate_rewrites(&self.provenance.rewrite_stages, limits)?;
        validate_source_bindings(self)?;
        validate_inputs(self, limits)?;
        validate_choices(self, limits)?;
        if self.preconditions != derive_preconditions(&self.proof) {
            return Err(invalid(
                "preconditions",
                "preconditions do not exactly mirror proof assumption roots",
            ));
        }
        if self.outputs != derive_outputs(&self.proof) {
            return Err(invalid(
                "outputs",
                "outputs do not exactly mirror proof output roots",
            ));
        }
        validate_state_delta(self, limits)?;
        validate_completion(self)?;

        let expected_fidelity = derived_fidelity(&self.proof);
        self.coverage
            .fidelity
            .validate()
            .map_err(|error| invalid("coverage.fidelity", error.to_string()))?;
        if self.coverage.fidelity != expected_fidelity {
            return Err(invalid(
                "coverage.fidelity",
                "aggregate fidelity disagrees with retained term dependencies",
            ));
        }
        let truncated = self
            .proof
            .terms
            .iter()
            .any(|term| term.metadata.provenance.truncated);
        if self.coverage.provenance_truncated != truncated {
            return Err(invalid(
                "coverage.provenance_truncated",
                "truncation flag disagrees with retained term provenance",
            ));
        }
        validate_wrapper_strings(self, limits)?;
        Ok(())
    }
}

fn validate_identity(
    identity: &InstructionValidationIdentity,
    limits: &InstructionValidationLimits,
) -> Result<(), InstructionValidationError> {
    for (field, value) in [
        ("identity.provider", identity.provider.as_str()),
        ("identity.architecture", identity.architecture.as_str()),
        ("identity.mnemonic", identity.mnemonic.as_str()),
        ("identity.case_id", identity.case_id.as_str()),
    ] {
        if value.is_empty() {
            return Err(invalid(field, "field is empty"));
        }
    }
    check_limit(
        InstructionValidationResource::InstructionBytes,
        identity.bytes.len(),
        limits.max_instruction_bytes,
    )?;
    if let Some(program) = &identity.semantic_program {
        program
            .validate_with_limits(&architectura_core::ResourceLimits::STANDARD)
            .map_err(|error| invalid("identity.semantic_program", error.to_string()))?;
    }
    Ok(())
}

fn validate_rewrites(
    stages: &[InstructionValidationRewriteStage],
    limits: &InstructionValidationLimits,
) -> Result<(), InstructionValidationError> {
    let mut mapping_units = 0usize;
    let mut previous: Option<(u32, u32)> = None;
    for stage in stages {
        if let Some((iteration, ordinal)) = previous
            && (stage.iteration < iteration || stage.ordinal <= ordinal)
        {
            return Err(invalid(
                "provenance.rewrite_stages",
                "stages are not in strictly increasing chronological order",
            ));
        }
        previous = Some((stage.iteration, stage.ordinal));
        if matches!(stage.pass, InstructionValidationRewritePass::Unstaged)
            && (stages.len() != 1 || stage.iteration != 0 || stage.ordinal != 0)
        {
            return Err(invalid(
                "provenance.rewrite_stages",
                "unstaged compatibility mappings must occupy the sole zero stage",
            ));
        }
        require_unique_sorted_by(&stage.values, |mapping| mapping.old, "value mappings")?;
        require_unique_sorted_by(&stage.events, |mapping| mapping.old, "event mappings")?;
        require_unique_sorted_by(
            &stage.origins,
            |mapping| (mapping.old_event, mapping.old_origin),
            "origin mappings",
        )?;
        require_unique_sorted_by(
            &stage.deleted_pure,
            |mapping| mapping.source_event,
            "deleted-pure mappings",
        )?;
        for mapping in &stage.origins {
            if mapping.new_event.is_some() != mapping.new_origin.is_some() {
                return Err(invalid(
                    "provenance.rewrite_stages",
                    "origin mapping has only one result identity",
                ));
            }
        }
        for mapping in &stage.deleted_pure {
            if mapping
                .source_values
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
            {
                return Err(invalid(
                    "provenance.rewrite_stages",
                    "deleted-pure source values are not strictly sorted and unique",
                ));
            }
            if !stage
                .events
                .iter()
                .any(|event| event.old == mapping.source_event && event.new.is_none())
            {
                return Err(invalid(
                    "provenance.rewrite_stages",
                    "deleted-pure record has no deleted source event mapping",
                ));
            }
        }
        let units = stage
            .values
            .len()
            .saturating_add(stage.events.len())
            .saturating_add(stage.origins.len())
            .saturating_add(stage.deleted_pure.len())
            .saturating_add(
                stage
                    .deleted_pure
                    .iter()
                    .map(|mapping| mapping.source_values.len())
                    .sum::<usize>(),
            );
        mapping_units = mapping_units.saturating_add(units);
        check_limit(
            InstructionValidationResource::RewriteMappings,
            mapping_units,
            limits.max_rewrite_mappings,
        )?;
    }
    Ok(())
}

fn validate_source_bindings(
    obligation: &InstructionValidationObligation,
) -> Result<(), InstructionValidationError> {
    let mut previous_term = None;
    for binding in &obligation.provenance.term_sources {
        let Some(index) = binding.term.index() else {
            return Err(invalid(
                "provenance.term_sources",
                format!("{} is not a canonical proof term name", binding.term),
            ));
        };
        if previous_term.is_some_and(|previous| previous >= index) {
            return Err(invalid(
                "provenance.term_sources",
                "term bindings are not in strictly increasing term order",
            ));
        }
        previous_term = Some(index);
        if obligation
            .proof
            .terms
            .get(index)
            .is_none_or(|term| term.name != binding.term)
        {
            return Err(invalid(
                "provenance.term_sources",
                format!("{} does not name a retained proof term", binding.term),
            ));
        }
        if binding.values.is_empty() && binding.events.is_empty() {
            return Err(invalid(
                "provenance.term_sources",
                format!("{} has an empty source binding", binding.term),
            ));
        }
        if binding.values.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "provenance.term_sources",
                format!(
                    "{} value sites are not strictly sorted and unique",
                    binding.term
                ),
            ));
        }
        if binding.events.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "provenance.term_sources",
                format!(
                    "{} event sites are not strictly sorted and unique",
                    binding.term
                ),
            ));
        }
    }

    if obligation
        .provenance
        .execution_event_sources
        .windows(2)
        .any(|pair| pair[0].event >= pair[1].event)
    {
        return Err(invalid(
            "provenance.execution_event_sources",
            "event bindings are not in strictly increasing event order",
        ));
    }
    for binding in &obligation.provenance.execution_event_sources {
        if usize::try_from(binding.event)
            .ok()
            .is_none_or(|event| event >= obligation.proof.events.len())
        {
            return Err(invalid(
                "provenance.execution_event_sources",
                format!("execution event {} is not retained", binding.event),
            ));
        }
    }

    let Some(last) = obligation.provenance.rewrite_stages.last() else {
        return Ok(());
    };
    let final_values: BTreeSet<_> = last
        .values
        .iter()
        .filter_map(|mapping| mapping.new)
        .collect();
    let final_events: BTreeSet<_> = last
        .events
        .iter()
        .filter_map(|mapping| mapping.new)
        .collect();
    for binding in &obligation.provenance.term_sources {
        if binding
            .values
            .iter()
            .any(|site| !final_values.contains(site))
        {
            return Err(invalid(
                "provenance.term_sources",
                format!(
                    "{} names a value absent from the final rewrite stage",
                    binding.term
                ),
            ));
        }
        if binding
            .events
            .iter()
            .any(|site| !final_events.contains(site))
        {
            return Err(invalid(
                "provenance.term_sources",
                format!(
                    "{} names an event absent from the final rewrite stage",
                    binding.term
                ),
            ));
        }
    }
    if obligation
        .provenance
        .execution_event_sources
        .iter()
        .any(|binding| !final_events.contains(&binding.site))
    {
        return Err(invalid(
            "provenance.execution_event_sources",
            "an event binding is absent from the final rewrite stage",
        ));
    }
    Ok(())
}

fn require_unique_sorted_by<T, K: Ord + Copy>(
    values: &[T],
    key: impl Fn(&T) -> K,
    label: &'static str,
) -> Result<(), InstructionValidationError> {
    if values.windows(2).any(|pair| key(&pair[0]) >= key(&pair[1])) {
        return Err(invalid(
            "provenance.rewrite_stages",
            format!("{label} are not strictly sorted by source identity"),
        ));
    }
    Ok(())
}

fn validate_inputs(
    obligation: &InstructionValidationObligation,
    limits: &InstructionValidationLimits,
) -> Result<(), InstructionValidationError> {
    let expected_proof_inputs: Vec<_> = obligation
        .proof
        .terms
        .iter()
        .filter_map(|term| match &term.op {
            ProofTermOp::Symbol { name } => Some(ProofInput {
                term: term.name.clone(),
                name: name.clone(),
                bits: term.bits,
            }),
            _ => None,
        })
        .collect();
    if obligation.proof.inputs != expected_proof_inputs {
        return Err(invalid(
            "proof.inputs",
            "selected proof inputs are not exactly all reachable symbol terms",
        ));
    }
    let expected = derive_inputs(&obligation.proof);
    if obligation.inputs.len() != expected.len() {
        return Err(invalid(
            "inputs",
            "input mappings do not cover every reachable symbol term",
        ));
    }
    let mut value_limbs = 0usize;
    for (actual, expected) in obligation.inputs.iter().zip(expected) {
        if actual.term != expected.term
            || actual.bits != expected.bits
            || actual.name != expected.name
            || actual.sources != expected.sources
        {
            return Err(invalid(
                "inputs",
                "input identity or source mapping is non-canonical",
            ));
        }
        if let Some(value) = &actual.concrete {
            validate_concrete_value(value, actual.bits)?;
            add_limited(
                &mut value_limbs,
                value.limbs().len(),
                InstructionValidationResource::ValueLimbs,
                limits.max_value_limbs,
            )?;
        }
    }
    Ok(())
}

fn validate_choices(
    obligation: &InstructionValidationObligation,
    limits: &InstructionValidationLimits,
) -> Result<(), InstructionValidationError> {
    let expected: Vec<_> = obligation
        .proof
        .terms
        .iter()
        .filter_map(|term| match &term.op {
            ProofTermOp::Choice(choice) => Some((term.name.clone(), term.bits, choice)),
            _ => None,
        })
        .collect();
    if obligation.choices.len() != expected.len() {
        return Err(invalid(
            "choices",
            "choice quantifiers do not cover every reachable choice term",
        ));
    }
    let mut value_limbs = obligation
        .inputs
        .iter()
        .filter_map(|input| input.concrete.as_ref())
        .map(|value| value.limbs().len())
        .sum::<usize>();
    check_limit(
        InstructionValidationResource::ValueLimbs,
        value_limbs,
        limits.max_value_limbs,
    )?;
    for (actual, (term, bits, choice)) in obligation.choices.iter().zip(expected) {
        if actual.term != term || actual.bits != bits || &actual.choice != choice {
            return Err(invalid(
                "choices",
                "choice identity, width, scope, correlation, or domain disagrees with its term",
            ));
        }
        validate_choice_quantifier(actual)?;
        if let InstructionValidationChoiceQuantifier::Fixed(value) = &actual.quantifier {
            add_limited(
                &mut value_limbs,
                value.limbs().len(),
                InstructionValidationResource::ValueLimbs,
                limits.max_value_limbs,
            )?;
        }
    }
    Ok(())
}

fn validate_state_delta(
    obligation: &InstructionValidationObligation,
    limits: &InstructionValidationLimits,
) -> Result<(), InstructionValidationError> {
    let InstructionValidationStateDelta::Complete { registers } = &obligation.state_delta else {
        return Ok(());
    };
    check_limit(
        InstructionValidationResource::StateDeltaRegisters,
        registers.len(),
        limits.max_state_delta_registers,
    )?;
    if registers
        .windows(2)
        .any(|pair| (pair[0].register, pair[0].bits) >= (pair[1].register, pair[1].bits))
    {
        return Err(invalid(
            "state_delta",
            "register deltas are not strictly sorted and unique",
        ));
    }
    for delta in registers {
        if delta.bits == 0 || delta.bits > crate::symex::MAX_EXPR_BITS {
            return Err(invalid("state_delta", "register width is invalid"));
        }
        if delta.before.is_none() && delta.after.is_none() {
            return Err(invalid(
                "state_delta",
                "register delta has neither endpoint",
            ));
        }
        if delta.before.is_some() && delta.before == delta.after {
            return Err(invalid(
                "state_delta",
                "changed register has identical before and after terms",
            ));
        }
        for term in [&delta.before, &delta.after].into_iter().flatten() {
            if proof_term(&obligation.proof, term).map(|term| term.bits) != Some(delta.bits) {
                return Err(invalid(
                    "state_delta",
                    "endpoint term is absent or has the wrong width",
                ));
            }
            if proof_term_is_potentially_invalid(&obligation.proof, term)?
                && !proof_has_definedness_root(&obligation.proof, term)
            {
                return Err(invalid(
                    "state_delta",
                    "observed partial endpoint has no definedness root",
                ));
            }
        }
        if let Some(after) = &delta.after {
            let output = ProofOutputKind::Register {
                id: delta.register,
                bits: delta.bits,
            };
            if !obligation
                .outputs
                .iter()
                .any(|candidate| candidate.kind == output && candidate.term == *after)
            {
                return Err(invalid(
                    "state_delta",
                    "after-state term does not match the architectural register output",
                ));
            }
        }
    }
    Ok(())
}

fn validate_completion(
    obligation: &InstructionValidationObligation,
) -> Result<(), InstructionValidationError> {
    let complete = matches!(
        obligation.coverage.boundary,
        InstructionValidationBoundary::Complete
    );
    let unavailable = matches!(
        obligation.completion,
        InstructionValidationControlCompletion::Unavailable
    );
    if complete == unavailable {
        return Err(invalid(
            "completion",
            "completion availability disagrees with the execution boundary",
        ));
    }
    if let InstructionValidationBoundary::Unsupported(boundary) = &obligation.coverage.boundary {
        validate_unsupported_boundary(boundary)?;
    }

    let mut expected_control_outputs = Vec::new();
    match &obligation.completion {
        InstructionValidationControlCompletion::Return { target } => {
            if let Some(term) = target {
                require_term(&obligation.proof, term, "completion")?;
                expected_control_outputs.push(InstructionValidationOutput {
                    kind: ProofOutputKind::ReturnTarget,
                    term: term.clone(),
                });
            }
        }
        InstructionValidationControlCompletion::Trap { kind, .. } => {
            require_fault_observation(obligation, Some(kind))?;
        }
        InstructionValidationControlCompletion::Fault { kind } => {
            require_fault_observation(obligation, kind.as_ref())?;
        }
        InstructionValidationControlCompletion::External { target } => {
            if let Some(term) = validate_target(&obligation.proof, target)? {
                expected_control_outputs.push(InstructionValidationOutput {
                    kind: ProofOutputKind::ExternalTarget,
                    term: term.clone(),
                });
            }
        }
        InstructionValidationControlCompletion::Call {
            target,
            continuation,
        } => {
            if let Some(term) = validate_target(&obligation.proof, target)? {
                expected_control_outputs.push(InstructionValidationOutput {
                    kind: ProofOutputKind::CallTarget,
                    term: term.clone(),
                });
            }
            if let Some(continuation) = continuation
                && let Some(term) = validate_target(&obligation.proof, continuation)?
            {
                expected_control_outputs.push(InstructionValidationOutput {
                    kind: ProofOutputKind::CallContinuation,
                    term: term.clone(),
                });
            }
        }
        InstructionValidationControlCompletion::Stop { .. }
        | InstructionValidationControlCompletion::Unreachable
        | InstructionValidationControlCompletion::Unavailable => {}
    }
    let actual_control_outputs: Vec<_> = obligation
        .outputs
        .iter()
        .filter(|output| {
            matches!(
                output.kind,
                ProofOutputKind::ReturnTarget
                    | ProofOutputKind::ExternalTarget
                    | ProofOutputKind::CallTarget
                    | ProofOutputKind::CallContinuation
            )
        })
        .cloned()
        .collect();
    if actual_control_outputs != expected_control_outputs {
        return Err(invalid(
            "completion",
            "control completion disagrees with observable proof outputs",
        ));
    }
    Ok(())
}

fn validate_target<'a>(
    proof: &'a ProofObligation,
    target: &'a InstructionValidationControlTarget,
) -> Result<Option<&'a ProofTermName>, InstructionValidationError> {
    match target {
        InstructionValidationControlTarget::Indirect { term } => {
            require_term(proof, term, "completion")?;
            Ok(Some(term))
        }
        InstructionValidationControlTarget::Block { .. }
        | InstructionValidationControlTarget::Direct { .. } => Ok(None),
    }
}

fn require_term(
    proof: &ProofObligation,
    term: &ProofTermName,
    field: &'static str,
) -> Result<(), InstructionValidationError> {
    if proof_term(proof, term).is_none() {
        return Err(invalid(field, format!("unknown proof term {term}")));
    }
    if proof_term_is_potentially_invalid(proof, term)? && !proof_has_definedness_root(proof, term) {
        return Err(invalid(
            field,
            format!("observed partial term {term} has no definedness root"),
        ));
    }
    Ok(())
}

fn require_fault_observation(
    obligation: &InstructionValidationObligation,
    kind: Option<&ProofFaultKind>,
) -> Result<(), InstructionValidationError> {
    if !obligation
        .proof
        .faults
        .iter()
        .any(|fault| fault.kind.as_ref() == kind)
    {
        return Err(invalid(
            "completion",
            "architectural fault completion has no matching fault observation",
        ));
    }
    Ok(())
}

fn validate_unsupported_boundary(
    boundary: &InstructionValidationUnsupportedBoundary,
) -> Result<(), InstructionValidationError> {
    let request_expected = matches!(
        boundary.kind,
        InstructionValidationUnsupportedKind::Load
            | InstructionValidationUnsupportedKind::ConditionalLoad
            | InstructionValidationUnsupportedKind::Store
            | InstructionValidationUnsupportedKind::ConditionalStore
            | InstructionValidationUnsupportedKind::WriteProbe
            | InstructionValidationUnsupportedKind::AtomicRmw
            | InstructionValidationUnsupportedKind::AtomicCmpxchg
            | InstructionValidationUnsupportedKind::LoadExclusive
            | InstructionValidationUnsupportedKind::StoreExclusive
    );
    let fault_expected = matches!(boundary.kind, InstructionValidationUnsupportedKind::Fault);
    let block_expected = matches!(
        boundary.kind,
        InstructionValidationUnsupportedKind::MissingBlock
    );
    let requirement_expected = matches!(
        boundary.kind,
        InstructionValidationUnsupportedKind::Requirement
    );
    if boundary.request.is_some() != request_expected
        || boundary.fault.is_some() != fault_expected
        || boundary.block.is_some() != block_expected
        || boundary.requirement.is_some() != requirement_expected
        || boundary
            .requirement
            .as_ref()
            .is_some_and(|reason| reason.is_empty())
    {
        return Err(invalid(
            "coverage.boundary",
            "unsupported boundary payload disagrees with its kind",
        ));
    }
    if boundary
        .fault
        .as_ref()
        .is_some_and(|fault| fault.name.is_empty())
    {
        return Err(invalid(
            "coverage.boundary",
            "unsupported fault name is empty",
        ));
    }
    Ok(())
}

fn validate_wrapper_strings(
    obligation: &InstructionValidationObligation,
    limits: &InstructionValidationLimits,
) -> Result<(), InstructionValidationError> {
    let mut used = 0usize;
    let mut add = |value: &str| {
        add_limited(
            &mut used,
            value.len(),
            InstructionValidationResource::StringBytes,
            limits.max_string_bytes,
        )
    };
    add(&obligation.identity.provider)?;
    add(&obligation.identity.architecture)?;
    add(&obligation.identity.mnemonic)?;
    add(&obligation.identity.case_id)?;
    if let Some(program) = &obligation.identity.semantic_program {
        add(program.name())?;
    }
    for site in &obligation.provenance.source_sites {
        add(site.program().name())?;
    }
    for input in &obligation.inputs {
        if let Some(name) = &input.name {
            add(name)?;
        }
        for source in &input.sources {
            if let InstructionValidationInputSource::Symbol { name: Some(name) } = source {
                add(name)?;
            }
        }
    }
    for output in &obligation.outputs {
        if let ProofOutputKind::Named(name) = &output.kind {
            add(name)?;
        }
    }
    match &obligation.completion {
        InstructionValidationControlCompletion::Trap { kind, .. } => add(&kind.name)?,
        InstructionValidationControlCompletion::Fault { kind: Some(kind) } => add(&kind.name)?,
        _ => {}
    }
    match &obligation.coverage.boundary {
        InstructionValidationBoundary::Unsupported(boundary) => {
            if let Some(fault) = &boundary.fault {
                add(&fault.name)?;
            }
            if let Some(reason) = &boundary.requirement {
                add(reason)?;
            }
            if let Some(request) = &boundary.request
                && let AddressSpaceResolution::Resolved { name, .. } = &request.space_resolution
            {
                add(name)?;
            }
        }
        InstructionValidationBoundary::PolicyError(
            InstructionValidationPolicyError::Rejected { message, .. },
        ) => add(message)?,
        _ => {}
    }
    Ok(())
}

#[cfg(feature = "serde")]
impl InstructionValidationArtifact {
    pub fn new(
        payload: InstructionValidationObligation,
        limits: &InstructionValidationLimits,
    ) -> Result<Self, InstructionValidationError> {
        let artifact = Self {
            schema: INSTRUCTION_VALIDATION_ARTIFACT_SCHEMA.to_owned(),
            version: INSTRUCTION_VALIDATION_ARTIFACT_VERSION,
            core_canonical_wire_revision: architectura_core::CORE_CANONICAL_WIRE_REVISION,
            payload,
        };
        artifact.validate(limits)?;
        Ok(artifact)
    }

    pub fn validate(
        &self,
        limits: &InstructionValidationLimits,
    ) -> Result<(), InstructionValidationError> {
        validate_artifact_header(self)?;
        self.payload.validate(limits)
    }

    pub fn to_json(
        &self,
        limits: &InstructionValidationLimits,
    ) -> Result<String, InstructionValidationError> {
        self.validate(limits)?;
        let output = serde_json::to_string(self)
            .map_err(|error| validation_syntax(InstructionValidationFormat::Json, error))?;
        validate_serialized_size(&output, limits, &self.payload.limits.admission)?;
        Ok(output)
    }

    pub fn to_ron(
        &self,
        limits: &InstructionValidationLimits,
    ) -> Result<String, InstructionValidationError> {
        self.validate(limits)?;
        let output = ron::to_string(self)
            .map_err(|error| validation_syntax(InstructionValidationFormat::Ron, error))?;
        validate_serialized_size(&output, limits, &self.payload.limits.admission)?;
        Ok(output)
    }

    pub fn load_json(
        input: &str,
        limits: &InstructionValidationLimits,
    ) -> Result<Self, InstructionValidationError> {
        load_validation(input, InstructionValidationFormat::Json, limits)
    }

    pub fn load_ron(
        input: &str,
        limits: &InstructionValidationLimits,
    ) -> Result<Self, InstructionValidationError> {
        load_validation(input, InstructionValidationFormat::Ron, limits)
    }
}

#[cfg(feature = "serde")]
fn validate_artifact_header(
    artifact: &InstructionValidationArtifact,
) -> Result<(), InstructionValidationError> {
    validate_header_fields(
        &artifact.schema,
        artifact.version,
        artifact.core_canonical_wire_revision,
    )
}

#[cfg(feature = "serde")]
fn validate_header_fields(
    schema: &str,
    version: InstructionValidationArtifactVersion,
    core_revision: u16,
) -> Result<(), InstructionValidationError> {
    if schema != INSTRUCTION_VALIDATION_ARTIFACT_SCHEMA {
        return Err(InstructionValidationError::WrongSchema {
            found: schema.to_owned(),
        });
    }
    if version.major != INSTRUCTION_VALIDATION_ARTIFACT_VERSION.major {
        return Err(InstructionValidationError::IncompatibleMajor {
            found: version.major,
            supported: INSTRUCTION_VALIDATION_ARTIFACT_VERSION.major,
        });
    }
    if version.minor > INSTRUCTION_VALIDATION_ARTIFACT_VERSION.minor {
        return Err(InstructionValidationError::UnsupportedMinor {
            found: version.minor,
            supported: INSTRUCTION_VALIDATION_ARTIFACT_VERSION.minor,
        });
    }
    if core_revision != architectura_core::CORE_CANONICAL_WIRE_REVISION {
        return Err(InstructionValidationError::WrongCoreCanonicalWireRevision {
            found: core_revision,
            supported: architectura_core::CORE_CANONICAL_WIRE_REVISION,
        });
    }
    Ok(())
}

#[cfg(feature = "serde")]
#[derive(Deserialize)]
struct InstructionValidationHeader {
    schema: String,
    version: InstructionValidationArtifactVersion,
    core_canonical_wire_revision: u16,
    #[serde(rename = "payload")]
    _payload: serde::de::IgnoredAny,
}

#[cfg(feature = "serde")]
fn parse_validation<T: serde::de::DeserializeOwned>(
    input: &str,
    format: InstructionValidationFormat,
) -> Result<T, InstructionValidationError> {
    match format {
        InstructionValidationFormat::Json => serde_json::from_str(input)
            .map_err(|error| validation_syntax(InstructionValidationFormat::Json, error)),
        InstructionValidationFormat::Ron => ron::from_str(input)
            .map_err(|error| validation_syntax(InstructionValidationFormat::Ron, error)),
    }
}

#[cfg(feature = "serde")]
fn load_validation(
    input: &str,
    format: InstructionValidationFormat,
    limits: &InstructionValidationLimits,
) -> Result<InstructionValidationArtifact, InstructionValidationError> {
    check_limit(
        InstructionValidationResource::InputBytes,
        input.len(),
        limits.max_input_bytes,
    )?;
    let header: InstructionValidationHeader = parse_validation(input, format)?;
    validate_header_fields(
        &header.schema,
        header.version,
        header.core_canonical_wire_revision,
    )?;
    let artifact: InstructionValidationArtifact = parse_validation(input, format)?;
    artifact.validate(limits)?;
    check_limit(
        InstructionValidationResource::InputBytes,
        input.len(),
        artifact.payload.limits.admission.max_input_bytes,
    )?;
    Ok(artifact)
}

#[cfg(feature = "serde")]
fn validate_serialized_size(
    output: &str,
    external: &InstructionValidationLimits,
    recorded: &InstructionValidationLimits,
) -> Result<(), InstructionValidationError> {
    check_limit(
        InstructionValidationResource::InputBytes,
        output.len(),
        external.max_input_bytes,
    )?;
    check_limit(
        InstructionValidationResource::InputBytes,
        output.len(),
        recorded.max_input_bytes,
    )
}

#[cfg(feature = "serde")]
fn validation_syntax(
    format: InstructionValidationFormat,
    error: impl fmt::Display,
) -> InstructionValidationError {
    InstructionValidationError::Syntax {
        format,
        message: error.to_string(),
    }
}

#[cfg(all(test, feature = "x86-semantics"))]
pub(crate) mod tests {
    use std::collections::HashMap;

    use crate::ir::{BasicBlock, BlockId, BlockValue, Function, RtlEmitter, Terminator, ValueId};
    use architectura_core::{
        BinOp, ChoiceTemplate, ControlEffect, DeterminismClass, IrEmitter, ObservableFacets,
        RegisterDesc, ResourceLimits, SemanticPathElement, SemanticProgramRevision,
        ValidationEvidence,
    };

    use super::*;

    pub(crate) fn sample_obligation() -> InstructionValidationObligation {
        let semantic_program = SemanticProgramIdentity::try_new(
            "instruction-validation-test",
            SemanticProgramRevision::new(3),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let site = SemanticSite::try_new(
            semantic_program.clone(),
            [SemanticPathElement::Op(2)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let register = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_fidelity(
            SemanticFidelity::exact(
                ObservableFacets::REGISTERS.union(ObservableFacets::CONTROL),
                DeterminismClass::ArchitecturalChoice,
            )
            .with_choice_kinds(architectura_core::ChoiceKinds::from_kind(
                ChoiceKind::Unspecified,
            ))
            .with_evidence(ValidationEvidence::ALL),
        );
        emitter.set_semantic_site(Some(site.as_ref()));
        let input = emitter.reg(RegisterDesc::new(register.id, register.bits));
        let first = emitter.choice(ChoiceTemplate::unspecified().resolve(register.bits));
        let second = emitter.choice(ChoiceTemplate::unspecified().resolve(register.bits));
        let partial = emitter.binop(BinOp::Add, input, first, register.bits);
        let result = emitter.binop(BinOp::Add, partial, second, register.bits);
        emitter.write_reg(register, result);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut block = BasicBlock::new(BlockId(0), 0x401000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return {
            target: Some(BlockValue {
                fragment: 0,
                value: result,
            }),
        };
        let mut function = Function::new(BlockId(0));
        assert!(function.insert_block(block).is_none());
        function.mark_complete().unwrap();
        let mut program =
            crate::symex::build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let execution = ExecutionConfig::default();
        let report = crate::symex::execute(&mut program, &execution, &HashMap::new());
        assert_eq!(report.paths.len(), 1);

        let mappings = FunctionTransformMappings {
            values: vec![
                FunctionValueMapping {
                    old: FunctionValueSite {
                        block: BlockId(0),
                        fragment: 0,
                        value: ValueId(9),
                    },
                    new: Some(FunctionValueSite {
                        block: BlockId(0),
                        fragment: 0,
                        value: ValueId(3),
                    }),
                },
                FunctionValueMapping {
                    old: FunctionValueSite {
                        block: BlockId(0),
                        fragment: 0,
                        value: ValueId(2),
                    },
                    new: None,
                },
            ],
            ..FunctionTransformMappings::default()
        };
        let identity = InstructionValidationIdentity::new(
            "archsem-x86",
            "x86_64",
            "TEST_ADD_CHOICES",
            "register-return",
        )
        .with_address(0x401000)
        .with_bytes([0x90])
        .with_semantic_program(semantic_program);
        let limits = InstructionValidationLimits::default();
        let mut builder = InstructionValidationObligationBuilder::new(
            &program,
            &report.paths[0],
            identity,
            execution,
        );
        builder.rewrite_mappings(&mappings).unwrap();
        builder.build(&limits).unwrap()
    }

    #[test]
    fn provider_projection_is_canonical_and_has_no_arena_id_contract() {
        let obligation = sample_obligation();
        obligation
            .validate(&InstructionValidationLimits::default())
            .unwrap();
        assert_eq!(obligation.choices.len(), 2);
        assert!(obligation.choices.iter().all(|choice| matches!(
            choice.quantifier,
            InstructionValidationChoiceQuantifier::Universal
        )));
        assert_eq!(obligation.provenance.source_sites.len(), 1);
        assert_eq!(obligation.provenance.rewrite_stages.len(), 1);
        assert!(matches!(
            obligation.completion,
            InstructionValidationControlCompletion::Return { target: Some(_) }
        ));
        assert!(matches!(
            obligation.state_delta,
            InstructionValidationStateDelta::Complete { .. }
        ));
    }

    #[test]
    fn hostile_width_order_and_resource_counts_are_rejected() {
        let obligation = sample_obligation();
        let limits = InstructionValidationLimits::default();

        let mut wrong_width = obligation.clone();
        wrong_width.inputs[0].bits -= 1;
        assert!(matches!(
            wrong_width.validate(&limits),
            Err(InstructionValidationError::Invalid {
                field: "inputs",
                ..
            })
        ));

        let mut wrong_order = obligation.clone();
        wrong_order.provenance.rewrite_stages[0].values.reverse();
        assert!(matches!(
            wrong_order.validate(&limits),
            Err(InstructionValidationError::Invalid {
                field: "provenance.rewrite_stages",
                ..
            })
        ));

        let constrained = InstructionValidationLimits {
            max_choices: 1,
            ..limits
        };
        assert!(matches!(
            obligation.validate(&constrained),
            Err(InstructionValidationError::LimitExceeded {
                resource: InstructionValidationResource::Choices,
                attempted: 2,
                limit: 1,
            })
        ));

        let mut sourced = sample_obligation();
        let InstructionValidationControlCompletion::Return {
            target: Some(target),
        } = &sourced.completion
        else {
            panic!("sample has a return target")
        };
        let target = target.clone();
        sourced
            .bind_term_sources(
                target.clone(),
                vec![InstructionValidationValueSite {
                    block: 0,
                    fragment: 0,
                    value: 3,
                }],
                Vec::new(),
            )
            .unwrap();
        sourced.validate(&limits).unwrap();
        assert!(sourced
            .bind_term_sources(
                target,
                vec![InstructionValidationValueSite {
                    block: 0,
                    fragment: 0,
                    value: 3,
                }],
                Vec::new(),
            )
            .is_err());
        let no_term_bindings = InstructionValidationLimits {
            max_term_source_bindings: 0,
            ..limits
        };
        assert!(matches!(
            sourced.validate(&no_term_bindings),
            Err(InstructionValidationError::LimitExceeded {
                resource: InstructionValidationResource::TermSourceBindings,
                ..
            })
        ));
        let no_bound_values = InstructionValidationLimits {
            max_bound_value_sites: 0,
            ..limits
        };
        assert!(matches!(
            sourced.validate(&no_bound_values),
            Err(InstructionValidationError::LimitExceeded {
                resource: InstructionValidationResource::BoundValueSites,
                ..
            })
        ));

        let mut event_limited = sample_obligation();
        event_limited.provenance.execution_event_sources.push(
            InstructionValidationExecutionEventSource {
                event: 0,
                site: InstructionValidationEventSite {
                    block: 0,
                    fragment: 0,
                    event: 0,
                },
            },
        );
        let no_event_bindings = InstructionValidationLimits {
            max_event_source_bindings: 0,
            ..limits
        };
        assert!(matches!(
            event_limited.validate(&no_event_bindings),
            Err(InstructionValidationError::LimitExceeded {
                resource: InstructionValidationResource::EventSourceBindings,
                ..
            })
        ));
        let no_bound_events = InstructionValidationLimits {
            max_bound_event_sites: 0,
            ..limits
        };
        assert!(matches!(
            event_limited.validate(&no_bound_events),
            Err(InstructionValidationError::LimitExceeded {
                resource: InstructionValidationResource::BoundEventSites,
                ..
            })
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn owned_json_and_ron_round_trip_and_reject_hostile_headers_and_refs() {
        let limits = InstructionValidationLimits::default();
        let artifact = InstructionValidationArtifact::new(sample_obligation(), &limits).unwrap();

        let json = artifact.to_json(&limits).unwrap();
        let json_loaded = InstructionValidationArtifact::load_json(&json, &limits).unwrap();
        assert_eq!(json_loaded, artifact);
        assert_eq!(json_loaded.to_json(&limits).unwrap(), json);
        let ron = artifact.to_ron(&limits).unwrap();
        assert_eq!(
            InstructionValidationArtifact::load_ron(&ron, &limits).unwrap(),
            artifact
        );

        let mut wrong_version = artifact.clone();
        wrong_version.version.major += 1;
        assert!(matches!(
            wrong_version.validate(&limits),
            Err(InstructionValidationError::IncompatibleMajor { .. })
        ));

        let tiny = InstructionValidationLimits {
            max_input_bytes: 1,
            ..limits
        };
        assert!(matches!(
            InstructionValidationArtifact::load_json(&json, &tiny),
            Err(InstructionValidationError::LimitExceeded {
                resource: InstructionValidationResource::InputBytes,
                ..
            })
        ));

        let mut hostile: serde_json::Value = serde_json::from_str(&json).unwrap();
        hostile["payload"]["state_delta"]["complete"]["registers"][0]["before"] =
            serde_json::Value::String("t999999".to_owned());
        let hostile = serde_json::to_string(&hostile).unwrap();
        assert!(matches!(
            InstructionValidationArtifact::load_json(&hostile, &limits),
            Err(InstructionValidationError::Invalid {
                field: "state_delta",
                ..
            })
        ));
    }
}
