//! Checked import of complete, solver-neutral external counterexample models.
//!
//! The importer does not solve an obligation and does not guess missing model
//! values. It validates a complete externally-produced assignment against the
//! exact exported term DAG, then projects selectors and optional rewrite
//! provenance back to stable instruction and neutral-IR source identities.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{
    evaluate_binop, evaluate_compare, evaluate_unop, BitVecConversion, BitVecError, ExactBitVec,
    ExactEval, RegisterId, SemanticFidelity, SemanticSite, MAX_EXACT_BITS,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use smallvec::SmallVec;

use crate::symex::{
    ConcolicValue, ExprArena, ExprError, ExprId, InstructionValidationArtifact,
    InstructionValidationArtifactVersion, InstructionValidationBoundary,
    InstructionValidationChoice, InstructionValidationChoiceQuantifier,
    InstructionValidationChoiceSelector, InstructionValidationControlCompletion,
    InstructionValidationControlTarget, InstructionValidationError, InstructionValidationEventSite,
    InstructionValidationIdentity, InstructionValidationInputSource, InstructionValidationLimits,
    InstructionValidationStateDelta, InstructionValidationValueSite, ProofChoiceDomain,
    ProofExecutionEvent, ProofMemoryOperation, ProofOutputKind, ProofRootKind, ProofTermName,
    ProofTermOp, SymbolicOrigin,
};

pub const INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_SCHEMA: &str =
    "archsem.symex-external-counterexample";
pub const INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_VERSION: InstructionCounterexampleArtifactVersion =
    InstructionCounterexampleArtifactVersion { major: 1, minor: 0 };

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InstructionCounterexampleArtifactVersion {
    pub major: u16,
    pub minor: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InstructionCounterexampleFingerprintAlgorithm {
    Sha256,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InstructionCounterexampleFingerprint {
    pub algorithm: InstructionCounterexampleFingerprintAlgorithm,
    pub digest: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionValidationArtifactReference {
    pub schema: String,
    pub version: InstructionValidationArtifactVersion,
    pub core_canonical_wire_revision: u16,
    pub identity: InstructionValidationIdentity,
    pub fingerprint: InstructionCounterexampleFingerprint,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionCounterexampleInputAssignment {
    pub selector: InstructionValidationInputSource,
    pub term: ProofTermName,
    pub value: ConcolicValue,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionCounterexampleChoiceAssignment {
    pub selector: InstructionValidationChoiceSelector,
    pub term: ProofTermName,
    pub value: ConcolicValue,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InstructionCounterexampleTermValue {
    Value(ConcolicValue),
    Invalid,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionCounterexampleTermAssignment {
    pub term: ProofTermName,
    pub value: InstructionCounterexampleTermValue,
}

/// One externally claimed reference result. A counterexample must retain at
/// least one observable term whose model value differs from this value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionCounterexampleClaim {
    pub term: ProofTermName,
    pub expected: ConcolicValue,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionCounterexampleModel {
    pub inputs: Vec<InstructionCounterexampleInputAssignment>,
    pub choices: Vec<InstructionCounterexampleChoiceAssignment>,
    pub terms: Vec<InstructionCounterexampleTermAssignment>,
    pub claims: Vec<InstructionCounterexampleClaim>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InstructionCounterexampleLimits {
    pub max_input_bytes: usize,
    pub max_string_bytes: usize,
    pub max_input_assignments: usize,
    pub max_choice_assignments: usize,
    pub max_term_assignments: usize,
    pub max_claims: usize,
    pub max_value_limbs: usize,
    pub max_mapped_sites: usize,
    pub max_mapping_boundaries: usize,
    pub validation: InstructionValidationLimits,
}

impl InstructionCounterexampleLimits {
    pub const STANDARD: Self = Self {
        max_input_bytes: 64 * 1024 * 1024,
        max_string_bytes: 16 * 1024 * 1024,
        max_input_assignments: 100_000,
        max_choice_assignments: 100_000,
        max_term_assignments: 4_000_000,
        max_claims: 1_000_000,
        max_value_limbs: 16_000_000,
        max_mapped_sites: 4_000_000,
        max_mapping_boundaries: 4_000_000,
        validation: InstructionValidationLimits::STANDARD,
    };
}

impl Default for InstructionCounterexampleLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionCounterexample {
    pub validation: InstructionValidationArtifactReference,
    pub model: InstructionCounterexampleModel,
    /// Exact admission policy claimed by the producer.
    pub limits: InstructionCounterexampleLimits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionCounterexampleArtifact {
    pub schema: String,
    pub version: InstructionCounterexampleArtifactVersion,
    pub core_canonical_wire_revision: u16,
    pub payload: InstructionCounterexample,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InstructionCounterexampleFormat {
    Json,
    Ron,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InstructionCounterexampleResource {
    InputBytes,
    StringBytes,
    InputAssignments,
    ChoiceAssignments,
    TermAssignments,
    Claims,
    ValueLimbs,
    MappedSites,
    MappingBoundaries,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum InstructionCounterexampleError {
    Validation(InstructionValidationError),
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
    ValidationReferenceMismatch {
        field: &'static str,
    },
    FingerprintMismatch,
    IncompleteValidation,
    LimitExceeded {
        resource: InstructionCounterexampleResource,
        attempted: usize,
        limit: usize,
    },
    Invalid {
        field: &'static str,
        reason: String,
    },
    Syntax {
        format: InstructionCounterexampleFormat,
        message: String,
    },
}

impl fmt::Display for InstructionCounterexampleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(error) => write!(formatter, "invalid validation artifact: {error}"),
            Self::WrongSchema { found } => write!(
                formatter,
                "counterexample uses schema {found:?}; expected {INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_SCHEMA:?}"
            ),
            Self::IncompatibleMajor { found, supported } => write!(
                formatter,
                "counterexample major version {found} is incompatible with {supported}"
            ),
            Self::UnsupportedMinor { found, supported } => write!(
                formatter,
                "counterexample minor version {found} is newer than supported {supported}"
            ),
            Self::WrongCoreCanonicalWireRevision { found, supported } => write!(
                formatter,
                "counterexample core wire revision {found} differs from supported {supported}"
            ),
            Self::ValidationReferenceMismatch { field } => {
                write!(formatter, "counterexample validation reference mismatches {field}")
            }
            Self::FingerprintMismatch => {
                formatter.write_str("counterexample validation fingerprint does not match")
            }
            Self::IncompleteValidation => formatter.write_str(
                "counterexample target has an incomplete instruction-validation boundary",
            ),
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "counterexample {resource:?} used {attempted}, exceeding limit {limit}"
            ),
            Self::Invalid { field, reason } => {
                write!(formatter, "invalid counterexample {field}: {reason}")
            }
            Self::Syntax { format, message } => {
                write!(formatter, "invalid counterexample {format:?}: {message}")
            }
        }
    }
}

impl std::error::Error for InstructionCounterexampleError {}

impl From<InstructionValidationError> for InstructionCounterexampleError {
    fn from(error: InstructionValidationError) -> Self {
        Self::Validation(error)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum InstructionCounterexampleEventOperandRole {
    Predicate,
    DynamicTransferMask,
    FalseDataPassthrough,
    FalseStatusPassthrough,
    Address,
    Value,
    Expected,
    Desired,
    Condition,
    Result,
    Status,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum InstructionCounterexampleControlRole {
    Return,
    External,
    Call,
    CallContinuation,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InstructionCounterexampleTermRole {
    Input(InstructionValidationInputSource),
    Choice(InstructionValidationChoiceSelector),
    Precondition {
        ordinal: u32,
    },
    Definedness {
        subject: ProofTermName,
    },
    FaultPredicate {
        fault: u32,
    },
    Output(ProofOutputKind),
    StateBefore {
        register: RegisterId,
        bits: u16,
    },
    StateAfter {
        register: RegisterId,
        bits: u16,
    },
    EventOperand {
        event: u32,
        role: InstructionCounterexampleEventOperandRole,
    },
    ControlTarget(InstructionCounterexampleControlRole),
    Internal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum InstructionCounterexampleMappingBoundary {
    NoTermSourceBinding {
        term: ProofTermName,
    },
    NoExecutionEventSourceBinding {
        event: u32,
    },
    ProvenanceTruncated {
        term: ProofTermName,
    },
    NoSemanticSite {
        term: ProofTermName,
    },
    UnknownFidelity {
        term: ProofTermName,
    },
    ValueUnmappedAtStage {
        term: ProofTermName,
        stage: u32,
        site: InstructionValidationValueSite,
    },
    EventUnmappedAtStage {
        term: Option<ProofTermName>,
        event: Option<u32>,
        stage: u32,
        site: InstructionValidationEventSite,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImportedInstructionCounterexampleInput {
    pub selector: InstructionValidationInputSource,
    pub term: ProofTermName,
    pub value: ConcolicValue,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImportedInstructionCounterexampleTerm {
    pub term: ProofTermName,
    pub value: InstructionCounterexampleTermValue,
    pub roles: Vec<InstructionCounterexampleTermRole>,
    pub origins: Vec<SymbolicOrigin>,
    pub semantic_sites: Vec<SemanticSite>,
    pub source_values: Vec<InstructionValidationValueSite>,
    pub source_events: Vec<InstructionValidationEventSite>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImportedInstructionCounterexampleClaim {
    pub term: ProofTermName,
    pub actual: ConcolicValue,
    pub expected: ConcolicValue,
    pub semantic_sites: Vec<SemanticSite>,
    pub source_values: Vec<InstructionValidationValueSite>,
    pub source_events: Vec<InstructionValidationEventSite>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImportedInstructionCounterexampleEvent {
    pub event: u32,
    pub source_events: Vec<InstructionValidationEventSite>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImportedInstructionCounterexample {
    pub identity: InstructionValidationIdentity,
    pub fingerprint: InstructionCounterexampleFingerprint,
    pub inputs: Vec<ImportedInstructionCounterexampleInput>,
    pub choices: Vec<InstructionCounterexampleChoiceAssignment>,
    pub terms: Vec<ImportedInstructionCounterexampleTerm>,
    pub claims: Vec<ImportedInstructionCounterexampleClaim>,
    pub events: Vec<ImportedInstructionCounterexampleEvent>,
    pub mapping_boundaries: Vec<InstructionCounterexampleMappingBoundary>,
}

impl InstructionValidationArtifact {
    /// Hash the checked compact JSON form of the exact validation target. The
    /// validation schema version owns the canonical field and vector ordering.
    pub fn counterexample_fingerprint(
        &self,
        limits: &InstructionValidationLimits,
    ) -> Result<InstructionCounterexampleFingerprint, InstructionCounterexampleError> {
        let encoded = self.to_json(limits)?;
        let digest: [u8; 32] = Sha256::digest(encoded.as_bytes()).into();
        Ok(InstructionCounterexampleFingerprint {
            algorithm: InstructionCounterexampleFingerprintAlgorithm::Sha256,
            digest,
        })
    }
}

impl InstructionCounterexampleArtifact {
    pub fn new(
        validation: &InstructionValidationArtifact,
        model: InstructionCounterexampleModel,
        limits: &InstructionCounterexampleLimits,
    ) -> Result<Self, InstructionCounterexampleError> {
        validation.validate(&limits.validation)?;
        let fingerprint = validation.counterexample_fingerprint(&limits.validation)?;
        let artifact = Self {
            schema: INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_SCHEMA.to_owned(),
            version: INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_VERSION,
            core_canonical_wire_revision: architectura_core::CORE_CANONICAL_WIRE_REVISION,
            payload: InstructionCounterexample {
                validation: InstructionValidationArtifactReference {
                    schema: validation.schema.clone(),
                    version: validation.version,
                    core_canonical_wire_revision: validation.core_canonical_wire_revision,
                    identity: validation.payload.identity.clone(),
                    fingerprint,
                },
                model,
                limits: *limits,
            },
        };
        artifact.validate_against(validation, limits)?;
        Ok(artifact)
    }

    pub fn validate_against(
        &self,
        validation: &InstructionValidationArtifact,
        limits: &InstructionCounterexampleLimits,
    ) -> Result<ImportedInstructionCounterexample, InstructionCounterexampleError> {
        validate_counterexample_header(self)?;
        validation.validate(&limits.validation)?;
        validate_reference(&self.payload.validation, validation, limits)?;
        validate_counterexample_body(&self.payload, validation, limits)?;
        if self.payload.limits != *limits {
            validation.validate(&self.payload.limits.validation)?;
            validate_reference(&self.payload.validation, validation, &self.payload.limits)?;
            validate_counterexample_body(&self.payload, validation, &self.payload.limits)?;
            import_counterexample(&self.payload, validation, &self.payload.limits)?;
        }
        import_counterexample(&self.payload, validation, limits)
    }

    pub fn import(
        &self,
        validation: &InstructionValidationArtifact,
        limits: &InstructionCounterexampleLimits,
    ) -> Result<ImportedInstructionCounterexample, InstructionCounterexampleError> {
        self.validate_against(validation, limits)
    }

    pub fn to_json(
        &self,
        validation: &InstructionValidationArtifact,
        limits: &InstructionCounterexampleLimits,
    ) -> Result<String, InstructionCounterexampleError> {
        self.validate_against(validation, limits)?;
        let output = serde_json::to_string(self)
            .map_err(|error| syntax(InstructionCounterexampleFormat::Json, error))?;
        validate_serialized_size(&output, limits, &self.payload.limits)?;
        Ok(output)
    }

    pub fn to_ron(
        &self,
        validation: &InstructionValidationArtifact,
        limits: &InstructionCounterexampleLimits,
    ) -> Result<String, InstructionCounterexampleError> {
        self.validate_against(validation, limits)?;
        let output = ron::to_string(self)
            .map_err(|error| syntax(InstructionCounterexampleFormat::Ron, error))?;
        validate_serialized_size(&output, limits, &self.payload.limits)?;
        Ok(output)
    }

    pub fn load_json(
        input: &str,
        validation: &InstructionValidationArtifact,
        limits: &InstructionCounterexampleLimits,
    ) -> Result<Self, InstructionCounterexampleError> {
        load_counterexample(
            input,
            InstructionCounterexampleFormat::Json,
            validation,
            limits,
        )
    }

    pub fn load_ron(
        input: &str,
        validation: &InstructionValidationArtifact,
        limits: &InstructionCounterexampleLimits,
    ) -> Result<Self, InstructionCounterexampleError> {
        load_counterexample(
            input,
            InstructionCounterexampleFormat::Ron,
            validation,
            limits,
        )
    }
}

fn invalid(field: &'static str, reason: impl Into<String>) -> InstructionCounterexampleError {
    InstructionCounterexampleError::Invalid {
        field,
        reason: reason.into(),
    }
}

fn check_limit(
    resource: InstructionCounterexampleResource,
    attempted: usize,
    limit: usize,
) -> Result<(), InstructionCounterexampleError> {
    if attempted > limit {
        return Err(InstructionCounterexampleError::LimitExceeded {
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
    resource: InstructionCounterexampleResource,
    limit: usize,
) -> Result<(), InstructionCounterexampleError> {
    let attempted = used.checked_add(amount).unwrap_or(usize::MAX);
    check_limit(resource, attempted, limit)?;
    *used = attempted;
    Ok(())
}

fn validate_counterexample_header(
    artifact: &InstructionCounterexampleArtifact,
) -> Result<(), InstructionCounterexampleError> {
    validate_counterexample_header_fields(
        &artifact.schema,
        artifact.version,
        artifact.core_canonical_wire_revision,
    )
}

fn validate_counterexample_header_fields(
    schema: &str,
    version: InstructionCounterexampleArtifactVersion,
    core_revision: u16,
) -> Result<(), InstructionCounterexampleError> {
    if schema != INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_SCHEMA {
        return Err(InstructionCounterexampleError::WrongSchema {
            found: schema.to_owned(),
        });
    }
    if version.major != INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_VERSION.major {
        return Err(InstructionCounterexampleError::IncompatibleMajor {
            found: version.major,
            supported: INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_VERSION.major,
        });
    }
    if version.minor > INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_VERSION.minor {
        return Err(InstructionCounterexampleError::UnsupportedMinor {
            found: version.minor,
            supported: INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_VERSION.minor,
        });
    }
    if core_revision != architectura_core::CORE_CANONICAL_WIRE_REVISION {
        return Err(
            InstructionCounterexampleError::WrongCoreCanonicalWireRevision {
                found: core_revision,
                supported: architectura_core::CORE_CANONICAL_WIRE_REVISION,
            },
        );
    }
    Ok(())
}

fn validate_reference(
    reference: &InstructionValidationArtifactReference,
    validation: &InstructionValidationArtifact,
    limits: &InstructionCounterexampleLimits,
) -> Result<(), InstructionCounterexampleError> {
    if reference.schema != validation.schema {
        return Err(
            InstructionCounterexampleError::ValidationReferenceMismatch { field: "schema" },
        );
    }
    if reference.version != validation.version {
        return Err(
            InstructionCounterexampleError::ValidationReferenceMismatch { field: "version" },
        );
    }
    if reference.core_canonical_wire_revision != validation.core_canonical_wire_revision {
        return Err(
            InstructionCounterexampleError::ValidationReferenceMismatch {
                field: "core_canonical_wire_revision",
            },
        );
    }
    if reference.identity != validation.payload.identity {
        return Err(
            InstructionCounterexampleError::ValidationReferenceMismatch { field: "identity" },
        );
    }
    if reference.fingerprint != validation.counterexample_fingerprint(&limits.validation)? {
        return Err(InstructionCounterexampleError::FingerprintMismatch);
    }
    Ok(())
}

fn validate_counterexample_body(
    counterexample: &InstructionCounterexample,
    validation: &InstructionValidationArtifact,
    limits: &InstructionCounterexampleLimits,
) -> Result<(), InstructionCounterexampleError> {
    if !matches!(
        validation.payload.coverage.boundary,
        InstructionValidationBoundary::Complete
    ) {
        return Err(InstructionCounterexampleError::IncompleteValidation);
    }
    validate_counterexample_strings(counterexample, limits)?;
    check_limit(
        InstructionCounterexampleResource::InputAssignments,
        counterexample.model.inputs.len(),
        limits.max_input_assignments,
    )?;
    check_limit(
        InstructionCounterexampleResource::ChoiceAssignments,
        counterexample.model.choices.len(),
        limits.max_choice_assignments,
    )?;
    check_limit(
        InstructionCounterexampleResource::TermAssignments,
        counterexample.model.terms.len(),
        limits.max_term_assignments,
    )?;
    check_limit(
        InstructionCounterexampleResource::Claims,
        counterexample.model.claims.len(),
        limits.max_claims,
    )?;
    validate_model(&counterexample.model, validation, limits).map(|_| ())
}

fn validate_counterexample_strings(
    counterexample: &InstructionCounterexample,
    limits: &InstructionCounterexampleLimits,
) -> Result<(), InstructionCounterexampleError> {
    let mut used = 0usize;
    let mut add = |value: &str| {
        add_limited(
            &mut used,
            value.len(),
            InstructionCounterexampleResource::StringBytes,
            limits.max_string_bytes,
        )
    };
    add(&counterexample.validation.schema)?;
    for value in [
        counterexample.validation.identity.provider.as_str(),
        counterexample.validation.identity.architecture.as_str(),
        counterexample.validation.identity.mnemonic.as_str(),
        counterexample.validation.identity.case_id.as_str(),
    ] {
        add(value)?;
    }
    for input in &counterexample.model.inputs {
        add(input.term.as_str())?;
        if let InstructionValidationInputSource::Symbol { name: Some(name) } = &input.selector {
            add(name)?;
        }
    }
    for choice in &counterexample.model.choices {
        add(choice.term.as_str())?;
    }
    for term in &counterexample.model.terms {
        add(term.term.as_str())?;
    }
    for claim in &counterexample.model.claims {
        add(claim.term.as_str())?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct InstructionCounterexampleHeader {
    schema: String,
    version: InstructionCounterexampleArtifactVersion,
    core_canonical_wire_revision: u16,
    #[serde(rename = "payload")]
    _payload: serde::de::IgnoredAny,
}

fn parse_counterexample<T: serde::de::DeserializeOwned>(
    input: &str,
    format: InstructionCounterexampleFormat,
) -> Result<T, InstructionCounterexampleError> {
    match format {
        InstructionCounterexampleFormat::Json => serde_json::from_str(input)
            .map_err(|error| syntax(InstructionCounterexampleFormat::Json, error)),
        InstructionCounterexampleFormat::Ron => ron::from_str(input)
            .map_err(|error| syntax(InstructionCounterexampleFormat::Ron, error)),
    }
}

fn load_counterexample(
    input: &str,
    format: InstructionCounterexampleFormat,
    validation: &InstructionValidationArtifact,
    limits: &InstructionCounterexampleLimits,
) -> Result<InstructionCounterexampleArtifact, InstructionCounterexampleError> {
    check_limit(
        InstructionCounterexampleResource::InputBytes,
        input.len(),
        limits.max_input_bytes,
    )?;
    let header: InstructionCounterexampleHeader = parse_counterexample(input, format)?;
    validate_counterexample_header_fields(
        &header.schema,
        header.version,
        header.core_canonical_wire_revision,
    )?;
    let artifact: InstructionCounterexampleArtifact = parse_counterexample(input, format)?;
    artifact.validate_against(validation, limits)?;
    check_limit(
        InstructionCounterexampleResource::InputBytes,
        input.len(),
        artifact.payload.limits.max_input_bytes,
    )?;
    Ok(artifact)
}

fn validate_serialized_size(
    output: &str,
    external: &InstructionCounterexampleLimits,
    recorded: &InstructionCounterexampleLimits,
) -> Result<(), InstructionCounterexampleError> {
    check_limit(
        InstructionCounterexampleResource::InputBytes,
        output.len(),
        external.max_input_bytes,
    )?;
    check_limit(
        InstructionCounterexampleResource::InputBytes,
        output.len(),
        recorded.max_input_bytes,
    )
}

fn syntax(
    format: InstructionCounterexampleFormat,
    error: impl fmt::Display,
) -> InstructionCounterexampleError {
    InstructionCounterexampleError::Syntax {
        format,
        message: error.to_string(),
    }
}

fn validate_model(
    model: &InstructionCounterexampleModel,
    validation: &InstructionValidationArtifact,
    limits: &InstructionCounterexampleLimits,
) -> Result<Vec<InstructionCounterexampleTermValue>, InstructionCounterexampleError> {
    let obligation = &validation.payload;
    if model.inputs.len() != obligation.inputs.len() {
        return Err(invalid(
            "model.inputs",
            "assignments do not exactly cover validation inputs",
        ));
    }
    if model.choices.len() != obligation.choices.len() {
        return Err(invalid(
            "model.choices",
            "assignments do not exactly cover validation choices",
        ));
    }
    if model.terms.len() != obligation.proof.terms.len() {
        return Err(invalid(
            "model.terms",
            "assignments do not exactly cover the proof term table",
        ));
    }

    let mut value_limbs = 0usize;
    for (assignment, input) in model.inputs.iter().zip(&obligation.inputs) {
        let Some(selector) = input.sources.first() else {
            return Err(invalid(
                "validation.inputs",
                format!("{} has no canonical source selector", input.term),
            ));
        };
        if assignment.selector != *selector || assignment.term != input.term {
            return Err(invalid(
                "model.inputs",
                "assignment selector, term, or order is non-canonical",
            ));
        }
        validate_value(
            &assignment.value,
            input.bits,
            "model.inputs",
            &mut value_limbs,
            limits,
        )?;
        if input
            .concrete
            .as_ref()
            .is_some_and(|concrete| concrete != &assignment.value)
        {
            return Err(invalid(
                "model.inputs",
                format!("{} contradicts its concrete input assumption", input.term),
            ));
        }
    }

    for (index, (assignment, choice)) in model.choices.iter().zip(&obligation.choices).enumerate() {
        let selector = choice_selector(&obligation.choices, index)?;
        if assignment.selector != selector || assignment.term != choice.term {
            return Err(invalid(
                "model.choices",
                "assignment selector, term, or order is non-canonical",
            ));
        }
        validate_value(
            &assignment.value,
            choice.bits,
            "model.choices",
            &mut value_limbs,
            limits,
        )?;
        validate_choice_value(choice, &assignment.value)?;
    }

    let mut evaluated = Vec::with_capacity(obligation.proof.terms.len());
    for (index, (assignment, term)) in model.terms.iter().zip(&obligation.proof.terms).enumerate() {
        if assignment.term != term.name || term.name.index() != Some(index) {
            return Err(invalid(
                "model.terms",
                "term assignments are not the exact canonical term table order",
            ));
        }
        if let InstructionCounterexampleTermValue::Value(value) = &assignment.value {
            validate_value(value, term.bits, "model.terms", &mut value_limbs, limits)?;
        }
        let expected = evaluate_term(&term.name, term.bits, &term.op, &evaluated, model)?;
        if assignment.value != expected {
            return Err(invalid(
                "model.terms",
                format!("{} does not equal exact DAG evaluation", term.name),
            ));
        }
        evaluated.push(expected);
    }

    for root in &obligation.proof.roots {
        if matches!(
            root.kind,
            ProofRootKind::Assumption | ProofRootKind::Definedness { .. }
        ) && !term_value(&evaluated, &root.term)?
            .as_value()
            .is_some_and(|value| value.to_exact().is_ok_and(ExactBitVec::is_one))
        {
            return Err(invalid(
                "model.terms",
                format!("required root {} is not concretely true", root.term),
            ));
        }
    }

    if model.claims.is_empty() {
        return Err(invalid(
            "model.claims",
            "a counterexample must retain at least one observable mismatch",
        ));
    }
    let roles = derive_term_roles(validation)?;
    let mut previous_claim = None;
    for claim in &model.claims {
        let Some(index) = claim.term.index() else {
            return Err(invalid("model.claims", "claim term name is not canonical"));
        };
        if previous_claim.is_some_and(|previous| previous >= index) {
            return Err(invalid(
                "model.claims",
                "claims are not in strictly increasing unique term order",
            ));
        }
        previous_claim = Some(index);
        let Some(term) = obligation.proof.terms.get(index) else {
            return Err(invalid("model.claims", "claim names an unknown term"));
        };
        if term.name != claim.term {
            return Err(invalid(
                "model.claims",
                "claim term identity is non-canonical",
            ));
        }
        validate_value(
            &claim.expected,
            term.bits,
            "model.claims",
            &mut value_limbs,
            limits,
        )?;
        if !roles[index].iter().any(term_role_is_observable) {
            return Err(invalid(
                "model.claims",
                format!("{} is not an observable validation term", claim.term),
            ));
        }
        let Some(actual) = term_value(&evaluated, &claim.term)?.as_value() else {
            return Err(invalid(
                "model.claims",
                format!(
                    "{} evaluates invalid and cannot witness a value mismatch",
                    claim.term
                ),
            ));
        };
        if actual == &claim.expected {
            return Err(invalid(
                "model.claims",
                format!(
                    "{} does not differ from the claimed reference value",
                    claim.term
                ),
            ));
        }
    }
    Ok(evaluated)
}

impl InstructionCounterexampleTermValue {
    fn as_value(&self) -> Option<&ConcolicValue> {
        match self {
            Self::Value(value) => Some(value),
            Self::Invalid => None,
        }
    }
}

fn validate_value(
    value: &ConcolicValue,
    bits: u16,
    field: &'static str,
    value_limbs: &mut usize,
    limits: &InstructionCounterexampleLimits,
) -> Result<(), InstructionCounterexampleError> {
    value
        .validate_canonical()
        .map_err(|error| invalid(field, format!("invalid canonical bit-vector: {error}")))?;
    if value.bits() != bits {
        return Err(invalid(
            field,
            format!("value is {} bits, expected {bits}", value.bits()),
        ));
    }
    add_limited(
        value_limbs,
        value.limbs().len(),
        InstructionCounterexampleResource::ValueLimbs,
        limits.max_value_limbs,
    )
}

fn choice_selector(
    choices: &[InstructionValidationChoice],
    index: usize,
) -> Result<InstructionValidationChoiceSelector, InstructionCounterexampleError> {
    let Some(choice) = choices.get(index) else {
        return Err(invalid("model.choices", "choice index is out of range"));
    };
    let occurrence = choices[..index]
        .iter()
        .filter(|prior| {
            prior.choice.kind == choice.choice.kind
                && prior.choice.scope == choice.choice.scope
                && prior.choice.correlation == choice.choice.correlation
        })
        .count();
    Ok(InstructionValidationChoiceSelector {
        kind: choice.choice.kind,
        scope: choice.choice.scope,
        correlation: choice.choice.correlation,
        occurrence: u32::try_from(occurrence)
            .map_err(|_| invalid("model.choices", "choice occurrence exceeds u32"))?,
    })
}

fn validate_choice_value(
    choice: &InstructionValidationChoice,
    value: &ConcolicValue,
) -> Result<(), InstructionCounterexampleError> {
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
            limbs.iter().rev().cmp(min.iter().rev()).is_ge()
                && limbs.iter().rev().cmp(max.iter().rev()).is_le()
        }
        ProofChoiceDomain::Finite(values) => values.iter().any(|candidate| candidate == limbs),
    };
    if !admitted {
        return Err(invalid(
            "model.choices",
            format!("{} is outside its architectural domain", choice.term),
        ));
    }
    if let InstructionValidationChoiceQuantifier::Fixed(fixed) = &choice.quantifier
        && fixed != value
    {
        return Err(invalid(
            "model.choices",
            format!("{} contradicts its fixed quantifier", choice.term),
        ));
    }
    Ok(())
}

fn evaluate_term(
    term_name: &ProofTermName,
    bits: u16,
    op: &ProofTermOp,
    evaluated: &[InstructionCounterexampleTermValue],
    model: &InstructionCounterexampleModel,
) -> Result<InstructionCounterexampleTermValue, InstructionCounterexampleError> {
    let operand =
        |name| Ok::<_, InstructionCounterexampleError>(term_value(evaluated, name)?.as_value());
    let result = match op {
        ProofTermOp::Constant { limbs } => {
            let value = ConcolicValue::try_new(bits, limbs)
                .map_err(|error| invalid("model.terms", error.to_string()))?;
            if value.limbs() != limbs {
                return Err(invalid(
                    "validation.proof.terms",
                    "constant limbs are not canonical",
                ));
            }
            InstructionCounterexampleTermValue::Value(value)
        }
        ProofTermOp::Symbol { .. } => {
            let assignment = model
                .inputs
                .iter()
                .find(|assignment| &assignment.term == term_name)
                .ok_or_else(|| invalid("model.inputs", "symbol term has no input assignment"))?;
            InstructionCounterexampleTermValue::Value(assignment.value.clone())
        }
        ProofTermOp::Choice(_) => {
            let assignment = model
                .choices
                .iter()
                .find(|assignment| &assignment.term == term_name)
                .ok_or_else(|| invalid("model.choices", "choice term has no assignment"))?;
            InstructionCounterexampleTermValue::Value(assignment.value.clone())
        }
        ProofTermOp::Binary { op, left, right } => evaluate_operation(
            bits,
            [operand(left)?, operand(right)?],
            |values| evaluate_binop(*op, values[0], values[1]),
            |arena, values| arena.binary(*op, values[0], values[1]),
        )?,
        ProofTermOp::Unary { op, value } => evaluate_operation(
            bits,
            [operand(value)?],
            |values| evaluate_unop(*op, values[0]),
            |arena, values| arena.unary(*op, values[0]),
        )?,
        ProofTermOp::Compare { op, left, right } => evaluate_operation(
            bits,
            [operand(left)?, operand(right)?],
            |values| evaluate_compare(*op, values[0], values[1]),
            |arena, values| arena.compare(*op, values[0], values[1]),
        )?,
        ProofTermOp::ZeroExtend { value }
        | ProofTermOp::SignExtend { value }
        | ProofTermOp::Truncate { value } => {
            let kind = match op {
                ProofTermOp::ZeroExtend { .. } => BitVecConversion::ZeroExtend,
                ProofTermOp::SignExtend { .. } => BitVecConversion::SignExtend,
                _ => BitVecConversion::Truncate,
            };
            evaluate_operation(
                bits,
                [operand(value)?],
                |values| values[0].convert(kind, bits).map(ExactEval::Value),
                |arena, values| match kind {
                    BitVecConversion::ZeroExtend => arena.zext(values[0], bits),
                    BitVecConversion::SignExtend => arena.sext(values[0], bits),
                    BitVecConversion::Truncate => arena.trunc(values[0], bits),
                },
            )?
        }
        ProofTermOp::Select {
            condition,
            if_true,
            if_false,
        } => match (operand(condition)?, operand(if_true)?, operand(if_false)?) {
            (Some(condition), Some(if_true), Some(if_false)) => {
                InstructionCounterexampleTermValue::Value(
                    if condition.limbs() == [0] {
                        if_false
                    } else {
                        if_true
                    }
                    .clone(),
                )
            }
            _ => InstructionCounterexampleTermValue::Invalid,
        },
        ProofTermOp::SemanticProjection {
            namespace,
            operation,
            revision,
            ..
        } => {
            return Err(invalid(
                "validation.proof.terms",
                format!(
                    "semantic projection {namespace}.{operation}@{revision} requires a registered counterexample evaluator"
                ),
            ));
        }
        ProofTermOp::Defined { value } => {
            let defined = term_value(evaluated, value)?.as_value().is_some();
            InstructionCounterexampleTermValue::Value(
                ConcolicValue::from_u64(1, u64::from(defined))
                    .map_err(|error| invalid("model.terms", error.to_string()))?,
            )
        }
    };
    if let InstructionCounterexampleTermValue::Value(value) = &result
        && value.bits() != bits
    {
        return Err(invalid(
            "validation.proof.terms",
            "exact operation result width disagrees with term width",
        ));
    }
    Ok(result)
}

fn evaluate_operation<const N: usize>(
    bits: u16,
    inputs: [Option<&ConcolicValue>; N],
    scalar: impl FnOnce(&[ExactBitVec]) -> Result<ExactEval, BitVecError>,
    wide: impl FnOnce(&mut ExprArena, &[ExprId]) -> Result<ExprId, ExprError>,
) -> Result<InstructionCounterexampleTermValue, InstructionCounterexampleError> {
    let Some(inputs) = inputs.into_iter().collect::<Option<SmallVec<[_; 2]>>>() else {
        return Ok(InstructionCounterexampleTermValue::Invalid);
    };
    if bits <= MAX_EXACT_BITS && inputs.iter().all(|value| value.bits() <= MAX_EXACT_BITS) {
        let operands = inputs
            .iter()
            .map(|value| value.to_exact())
            .collect::<Result<SmallVec<[_; 2]>, _>>()
            .map_err(|error| invalid("model.terms", error.to_string()))?;
        return exact_eval(scalar(&operands));
    }

    // The logical-width shadow folds only a concrete operation here. No model
    // value is admitted merely because an operation could not be evaluated.
    let mut arena = ExprArena::default();
    let expression_error = |error: ExprError| invalid("model.terms", error.to_string());
    let operands = inputs
        .iter()
        .map(|value| arena.constant(value.limbs(), value.bits()))
        .collect::<Result<SmallVec<[_; 2]>, _>>()
        .map_err(expression_error)?;
    let result = wide(&mut arena, &operands).map_err(expression_error)?;
    if arena.bits(result).map_err(expression_error)? != bits {
        return Err(invalid(
            "validation.proof.terms",
            "exact operation result width disagrees with term width",
        ));
    }
    if let Some(guard) = arena
        .base_meaning(result)
        .map_err(expression_error)?
        .invalid
    {
        let value = arena
            .shadow
            .borrow_mut()
            .cx
            .as_const(guard)
            .map_err(|error| invalid("model.terms", error.to_string()))?;
        if value.is_some_and(|value| !value.is_zero()) {
            return Ok(InstructionCounterexampleTermValue::Invalid);
        }
        return Err(invalid(
            "model.terms",
            "concrete operation did not decide definedness",
        ));
    }
    let limbs = arena
        .constant_limbs(result)
        .map_err(expression_error)?
        .ok_or_else(|| {
            invalid(
                "model.terms",
                "concrete operation did not reduce to a value",
            )
        })?;
    let value = ConcolicValue::try_new(bits, limbs)
        .map_err(|error| invalid("model.terms", error.to_string()))?;
    Ok(InstructionCounterexampleTermValue::Value(value))
}

fn term_value<'a>(
    evaluated: &'a [InstructionCounterexampleTermValue],
    name: &ProofTermName,
) -> Result<&'a InstructionCounterexampleTermValue, InstructionCounterexampleError> {
    let index = name
        .index()
        .ok_or_else(|| invalid("model.terms", "operand term name is not canonical"))?;
    evaluated
        .get(index)
        .ok_or_else(|| invalid("model.terms", "operand is unknown or a forward reference"))
}

fn exact_eval(
    evaluation: Result<ExactEval, architectura_core::BitVecError>,
) -> Result<InstructionCounterexampleTermValue, InstructionCounterexampleError> {
    match evaluation.map_err(|error| invalid("model.terms", error.to_string()))? {
        ExactEval::Value(value) => Ok(InstructionCounterexampleTermValue::Value(
            concolic_from_exact(value)?,
        )),
        ExactEval::Invalid(_) => Ok(InstructionCounterexampleTermValue::Invalid),
        _ => Err(invalid(
            "model.terms",
            "exact evaluator returned an unsupported result variant",
        )),
    }
}

fn concolic_from_exact(
    value: ExactBitVec,
) -> Result<ConcolicValue, InstructionCounterexampleError> {
    ConcolicValue::try_new(value.bits(), value.limbs())
        .map_err(|error| invalid("model.terms", error.to_string()))
}

fn derive_term_roles(
    validation: &InstructionValidationArtifact,
) -> Result<Vec<Vec<InstructionCounterexampleTermRole>>, InstructionCounterexampleError> {
    let obligation = &validation.payload;
    let mut roles = vec![Vec::new(); obligation.proof.terms.len()];
    for input in &obligation.inputs {
        let selector = input
            .sources
            .first()
            .cloned()
            .ok_or_else(|| invalid("validation.inputs", "input has no source selector"))?;
        add_role(
            &mut roles,
            &input.term,
            InstructionCounterexampleTermRole::Input(selector),
        )?;
    }
    for (index, choice) in obligation.choices.iter().enumerate() {
        add_role(
            &mut roles,
            &choice.term,
            InstructionCounterexampleTermRole::Choice(choice_selector(&obligation.choices, index)?),
        )?;
    }
    let mut assumption = 0u32;
    for root in &obligation.proof.roots {
        let role = match &root.kind {
            ProofRootKind::Assumption => {
                let ordinal = assumption;
                assumption = assumption
                    .checked_add(1)
                    .ok_or_else(|| invalid("validation.proof.roots", "too many assumptions"))?;
                InstructionCounterexampleTermRole::Precondition { ordinal }
            }
            ProofRootKind::Definedness { subject } => {
                InstructionCounterexampleTermRole::Definedness {
                    subject: subject.clone(),
                }
            }
            ProofRootKind::FaultPredicate { fault } => {
                InstructionCounterexampleTermRole::FaultPredicate { fault: *fault }
            }
            ProofRootKind::Output(output) => {
                InstructionCounterexampleTermRole::Output(output.clone())
            }
        };
        add_role(&mut roles, &root.term, role)?;
    }
    if let InstructionValidationStateDelta::Complete { registers } = &obligation.state_delta {
        for register in registers {
            if let Some(before) = &register.before {
                add_role(
                    &mut roles,
                    before,
                    InstructionCounterexampleTermRole::StateBefore {
                        register: register.register,
                        bits: register.bits,
                    },
                )?;
            }
            if let Some(after) = &register.after {
                add_role(
                    &mut roles,
                    after,
                    InstructionCounterexampleTermRole::StateAfter {
                        register: register.register,
                        bits: register.bits,
                    },
                )?;
            }
        }
    }
    for index in 0..obligation.proof.events.len() {
        let event = u32::try_from(index)
            .map_err(|_| invalid("validation.proof.events", "event index exceeds u32"))?;
        let ProofExecutionEvent::Memory(memory) = event_ref(event, &obligation.proof.events)?
        else {
            continue;
        };
        if let Some(contract) = memory_contract(&memory.operation) {
            let inputs = contract.inputs();
            for (term, role) in [
                (
                    inputs.predicate.as_ref(),
                    InstructionCounterexampleEventOperandRole::Predicate,
                ),
                (
                    inputs.dynamic_transfer_mask.as_ref(),
                    InstructionCounterexampleEventOperandRole::DynamicTransferMask,
                ),
                (
                    inputs.false_data_passthrough.as_ref(),
                    InstructionCounterexampleEventOperandRole::FalseDataPassthrough,
                ),
                (
                    inputs.false_status_passthrough.as_ref(),
                    InstructionCounterexampleEventOperandRole::FalseStatusPassthrough,
                ),
            ] {
                if let Some(term) = term {
                    add_event_role(&mut roles, term, event, role)?;
                }
            }
        }
        for (term, role) in [
            (
                memory.address.as_ref(),
                InstructionCounterexampleEventOperandRole::Address,
            ),
            (
                memory.value.as_ref(),
                InstructionCounterexampleEventOperandRole::Value,
            ),
            (
                memory.expected.as_ref(),
                InstructionCounterexampleEventOperandRole::Expected,
            ),
            (
                memory.desired.as_ref(),
                InstructionCounterexampleEventOperandRole::Desired,
            ),
            (
                memory.condition.as_ref(),
                InstructionCounterexampleEventOperandRole::Condition,
            ),
            (
                memory.result.as_ref(),
                InstructionCounterexampleEventOperandRole::Result,
            ),
            (
                memory.status.as_ref(),
                InstructionCounterexampleEventOperandRole::Status,
            ),
        ] {
            if let Some(term) = term {
                add_event_role(&mut roles, term, event, role)?;
            }
        }
    }
    match &obligation.completion {
        InstructionValidationControlCompletion::Return {
            target: Some(target),
        } => add_role(
            &mut roles,
            target,
            InstructionCounterexampleTermRole::ControlTarget(
                InstructionCounterexampleControlRole::Return,
            ),
        )?,
        InstructionValidationControlCompletion::External { target } => add_control_role(
            &mut roles,
            target,
            InstructionCounterexampleControlRole::External,
        )?,
        InstructionValidationControlCompletion::Call {
            target,
            continuation,
        } => {
            add_control_role(
                &mut roles,
                target,
                InstructionCounterexampleControlRole::Call,
            )?;
            if let Some(continuation) = continuation {
                add_control_role(
                    &mut roles,
                    continuation,
                    InstructionCounterexampleControlRole::CallContinuation,
                )?;
            }
        }
        _ => {}
    }
    for term_roles in &mut roles {
        if term_roles.is_empty() {
            term_roles.push(InstructionCounterexampleTermRole::Internal);
        }
    }
    Ok(roles)
}

fn event_ref(
    event: u32,
    events: &[ProofExecutionEvent],
) -> Result<&ProofExecutionEvent, InstructionCounterexampleError> {
    events
        .get(event as usize)
        .ok_or_else(|| invalid("validation.proof.events", "event index is out of range"))
}

fn memory_contract(
    operation: &ProofMemoryOperation,
) -> Option<&architectura_core::MemoryEventContract<ProofTermName>> {
    match operation {
        ProofMemoryOperation::AtomicRmw { event, .. }
        | ProofMemoryOperation::AtomicCmpxchg { event }
        | ProofMemoryOperation::LoadExclusive { event }
        | ProofMemoryOperation::StoreExclusive { event } => Some(event),
        ProofMemoryOperation::Load { .. }
        | ProofMemoryOperation::Store { .. }
        | ProofMemoryOperation::WriteProbe { .. } => None,
    }
}

fn add_event_role(
    roles: &mut [Vec<InstructionCounterexampleTermRole>],
    term: &ProofTermName,
    event: u32,
    role: InstructionCounterexampleEventOperandRole,
) -> Result<(), InstructionCounterexampleError> {
    add_role(
        roles,
        term,
        InstructionCounterexampleTermRole::EventOperand { event, role },
    )
}

fn add_control_role(
    roles: &mut [Vec<InstructionCounterexampleTermRole>],
    target: &InstructionValidationControlTarget,
    role: InstructionCounterexampleControlRole,
) -> Result<(), InstructionCounterexampleError> {
    if let InstructionValidationControlTarget::Indirect { term } = target {
        add_role(
            roles,
            term,
            InstructionCounterexampleTermRole::ControlTarget(role),
        )?;
    }
    Ok(())
}

fn add_role(
    roles: &mut [Vec<InstructionCounterexampleTermRole>],
    term: &ProofTermName,
    role: InstructionCounterexampleTermRole,
) -> Result<(), InstructionCounterexampleError> {
    let index = term
        .index()
        .ok_or_else(|| invalid("validation.proof.terms", "role term name is not canonical"))?;
    let term_roles = roles
        .get_mut(index)
        .ok_or_else(|| invalid("validation.proof.terms", "role names an unknown term"))?;
    if !term_roles.contains(&role) {
        term_roles.push(role);
    }
    Ok(())
}

fn term_role_is_observable(role: &InstructionCounterexampleTermRole) -> bool {
    matches!(
        role,
        InstructionCounterexampleTermRole::FaultPredicate { .. }
            | InstructionCounterexampleTermRole::Output(_)
            | InstructionCounterexampleTermRole::StateAfter { .. }
            | InstructionCounterexampleTermRole::EventOperand { .. }
            | InstructionCounterexampleTermRole::ControlTarget(_)
    )
}

fn import_counterexample(
    counterexample: &InstructionCounterexample,
    validation: &InstructionValidationArtifact,
    limits: &InstructionCounterexampleLimits,
) -> Result<ImportedInstructionCounterexample, InstructionCounterexampleError> {
    let evaluated = validate_model(&counterexample.model, validation, limits)?;
    let roles = derive_term_roles(validation)?;
    let obligation = &validation.payload;
    let mut mapped_sites = 0usize;
    let mut boundaries = Vec::new();
    let mut terms = Vec::with_capacity(obligation.proof.terms.len());
    for (index, term) in obligation.proof.terms.iter().enumerate() {
        let origins = term.metadata.provenance.origins.clone();
        let semantic_sites: Vec<_> = origins
            .iter()
            .filter_map(|origin| match origin {
                SymbolicOrigin::SemanticSite(site) => Some(site.clone()),
                _ => None,
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if term.metadata.provenance.truncated {
            push_boundary(
                &mut boundaries,
                InstructionCounterexampleMappingBoundary::ProvenanceTruncated {
                    term: term.name.clone(),
                },
                limits,
            )?;
        }
        if semantic_sites.is_empty() {
            push_boundary(
                &mut boundaries,
                InstructionCounterexampleMappingBoundary::NoSemanticSite {
                    term: term.name.clone(),
                },
                limits,
            )?;
        }
        if term.metadata.fidelity == SemanticFidelity::UNKNOWN {
            push_boundary(
                &mut boundaries,
                InstructionCounterexampleMappingBoundary::UnknownFidelity {
                    term: term.name.clone(),
                },
                limits,
            )?;
        }
        let (source_values, source_events) = if let Some(binding) = obligation
            .provenance
            .term_sources
            .iter()
            .find(|binding| binding.term == term.name)
        {
            let values = reverse_values(
                &term.name,
                &binding.values,
                &obligation.provenance.rewrite_stages,
                &mut boundaries,
                &mut mapped_sites,
                limits,
            )?;
            let events = reverse_events(
                Some(&term.name),
                None,
                &binding.events,
                &obligation.provenance.rewrite_stages,
                &mut boundaries,
                &mut mapped_sites,
                limits,
            )?;
            (values, events)
        } else {
            push_boundary(
                &mut boundaries,
                InstructionCounterexampleMappingBoundary::NoTermSourceBinding {
                    term: term.name.clone(),
                },
                limits,
            )?;
            (Vec::new(), Vec::new())
        };
        terms.push(ImportedInstructionCounterexampleTerm {
            term: term.name.clone(),
            value: evaluated[index].clone(),
            roles: roles[index].clone(),
            origins,
            semantic_sites,
            source_values,
            source_events,
        });
    }

    let mut events = Vec::with_capacity(obligation.proof.events.len());
    for index in 0..obligation.proof.events.len() {
        let event = u32::try_from(index)
            .map_err(|_| invalid("validation.proof.events", "event index exceeds u32"))?;
        let source_events = if let Some(binding) = obligation
            .provenance
            .execution_event_sources
            .iter()
            .find(|binding| binding.event == event)
        {
            reverse_events(
                None,
                Some(event),
                &[binding.site],
                &obligation.provenance.rewrite_stages,
                &mut boundaries,
                &mut mapped_sites,
                limits,
            )?
        } else {
            push_boundary(
                &mut boundaries,
                InstructionCounterexampleMappingBoundary::NoExecutionEventSourceBinding { event },
                limits,
            )?;
            Vec::new()
        };
        events.push(ImportedInstructionCounterexampleEvent {
            event,
            source_events,
        });
    }

    let claims = counterexample
        .model
        .claims
        .iter()
        .map(|claim| {
            let index = claim
                .term
                .index()
                .ok_or_else(|| invalid("model.claims", "claim term is not canonical"))?;
            let imported = terms
                .get(index)
                .ok_or_else(|| invalid("model.claims", "claim term is unknown"))?;
            let actual = imported.value.as_value().cloned().ok_or_else(|| {
                invalid("model.claims", "claim term does not have a concrete value")
            })?;
            Ok(ImportedInstructionCounterexampleClaim {
                term: claim.term.clone(),
                actual,
                expected: claim.expected.clone(),
                semantic_sites: imported.semantic_sites.clone(),
                source_values: imported.source_values.clone(),
                source_events: imported.source_events.clone(),
            })
        })
        .collect::<Result<Vec<_>, InstructionCounterexampleError>>()?;

    Ok(ImportedInstructionCounterexample {
        identity: obligation.identity.clone(),
        fingerprint: counterexample.validation.fingerprint,
        inputs: counterexample
            .model
            .inputs
            .iter()
            .map(|input| ImportedInstructionCounterexampleInput {
                selector: input.selector.clone(),
                term: input.term.clone(),
                value: input.value.clone(),
            })
            .collect(),
        choices: counterexample.model.choices.clone(),
        terms,
        claims,
        events,
        mapping_boundaries: boundaries,
    })
}

fn push_boundary(
    boundaries: &mut Vec<InstructionCounterexampleMappingBoundary>,
    boundary: InstructionCounterexampleMappingBoundary,
    limits: &InstructionCounterexampleLimits,
) -> Result<(), InstructionCounterexampleError> {
    if !boundaries.contains(&boundary) {
        check_limit(
            InstructionCounterexampleResource::MappingBoundaries,
            boundaries.len().saturating_add(1),
            limits.max_mapping_boundaries,
        )?;
        boundaries.push(boundary);
    }
    Ok(())
}

fn reverse_values(
    term: &ProofTermName,
    final_sites: &[InstructionValidationValueSite],
    stages: &[crate::symex::InstructionValidationRewriteStage],
    boundaries: &mut Vec<InstructionCounterexampleMappingBoundary>,
    mapped_sites: &mut usize,
    limits: &InstructionCounterexampleLimits,
) -> Result<Vec<InstructionValidationValueSite>, InstructionCounterexampleError> {
    let mut current: BTreeSet<_> = final_sites.iter().copied().collect();
    add_limited(
        mapped_sites,
        current.len(),
        InstructionCounterexampleResource::MappedSites,
        limits.max_mapped_sites,
    )?;
    for stage in stages.iter().rev() {
        let mut reverse: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for mapping in &stage.values {
            if let Some(new) = mapping.new {
                reverse.entry(new).or_default().push(mapping.old);
            }
        }
        let mut prior = BTreeSet::new();
        for site in current {
            let Some(sources) = reverse.get(&site) else {
                push_boundary(
                    boundaries,
                    InstructionCounterexampleMappingBoundary::ValueUnmappedAtStage {
                        term: term.clone(),
                        stage: stage.ordinal,
                        site,
                    },
                    limits,
                )?;
                continue;
            };
            prior.extend(sources.iter().copied());
        }
        add_limited(
            mapped_sites,
            prior.len(),
            InstructionCounterexampleResource::MappedSites,
            limits.max_mapped_sites,
        )?;
        current = prior;
    }
    Ok(current.into_iter().collect())
}

#[allow(clippy::too_many_arguments)]
fn reverse_events(
    term: Option<&ProofTermName>,
    event: Option<u32>,
    final_sites: &[InstructionValidationEventSite],
    stages: &[crate::symex::InstructionValidationRewriteStage],
    boundaries: &mut Vec<InstructionCounterexampleMappingBoundary>,
    mapped_sites: &mut usize,
    limits: &InstructionCounterexampleLimits,
) -> Result<Vec<InstructionValidationEventSite>, InstructionCounterexampleError> {
    let mut current: BTreeSet<_> = final_sites.iter().copied().collect();
    add_limited(
        mapped_sites,
        current.len(),
        InstructionCounterexampleResource::MappedSites,
        limits.max_mapped_sites,
    )?;
    for stage in stages.iter().rev() {
        let mut reverse: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for mapping in &stage.events {
            if let Some(new) = mapping.new {
                reverse.entry(new).or_default().push(mapping.old);
            }
        }
        let mut prior = BTreeSet::new();
        for site in current {
            let Some(sources) = reverse.get(&site) else {
                push_boundary(
                    boundaries,
                    InstructionCounterexampleMappingBoundary::EventUnmappedAtStage {
                        term: term.cloned(),
                        event,
                        stage: stage.ordinal,
                        site,
                    },
                    limits,
                )?;
                continue;
            };
            prior.extend(sources.iter().copied());
        }
        add_limited(
            mapped_sites,
            prior.len(),
            InstructionCounterexampleResource::MappedSites,
            limits.max_mapped_sites,
        )?;
        current = prior;
    }
    Ok(current.into_iter().collect())
}

#[cfg(all(test, feature = "x86-semantics"))]
mod tests {
    use super::*;

    fn complete_model(
        validation: &InstructionValidationArtifact,
        input_value: u64,
        choice_values: &[u64],
    ) -> InstructionCounterexampleModel {
        let obligation = &validation.payload;
        assert_eq!(choice_values.len(), obligation.choices.len());
        let inputs = obligation
            .inputs
            .iter()
            .map(|input| InstructionCounterexampleInputAssignment {
                selector: input.sources[0].clone(),
                term: input.term.clone(),
                value: ConcolicValue::from_u64(input.bits, input_value).unwrap(),
            })
            .collect();
        let choices = obligation
            .choices
            .iter()
            .enumerate()
            .map(
                |(index, choice)| InstructionCounterexampleChoiceAssignment {
                    selector: choice_selector(&obligation.choices, index).unwrap(),
                    term: choice.term.clone(),
                    value: ConcolicValue::from_u64(choice.bits, choice_values[index]).unwrap(),
                },
            )
            .collect();
        let mut model = InstructionCounterexampleModel {
            inputs,
            choices,
            terms: Vec::new(),
            claims: Vec::new(),
        };
        let mut evaluated = Vec::new();
        for term in &obligation.proof.terms {
            let value = evaluate_term(&term.name, term.bits, &term.op, &evaluated, &model).unwrap();
            evaluated.push(value.clone());
            model.terms.push(InstructionCounterexampleTermAssignment {
                term: term.name.clone(),
                value,
            });
        }
        let InstructionValidationControlCompletion::Return {
            target: Some(target),
        } = &obligation.completion
        else {
            panic!("fixture must return a symbolic target")
        };
        let actual = evaluated[target.index().unwrap()].as_value().unwrap();
        let actual = actual.to_exact().unwrap().as_u64().unwrap();
        model.claims.push(InstructionCounterexampleClaim {
            term: target.clone(),
            expected: ConcolicValue::from_u64(
                obligation.proof.terms[target.index().unwrap()].bits,
                actual.wrapping_add(1),
            )
            .unwrap(),
        });
        model
    }

    fn fixture() -> (
        InstructionValidationArtifact,
        InstructionCounterexampleArtifact,
        InstructionCounterexampleLimits,
    ) {
        let limits = InstructionCounterexampleLimits::default();
        let mut obligation = crate::symex::validation::tests::sample_obligation();
        let InstructionValidationControlCompletion::Return {
            target: Some(target),
        } = &obligation.completion
        else {
            panic!("fixture must return a symbolic target")
        };
        let target = target.clone();
        obligation
            .bind_term_sources(
                target,
                vec![InstructionValidationValueSite {
                    block: 0,
                    fragment: 0,
                    value: 3,
                }],
                Vec::new(),
            )
            .unwrap();
        let validation =
            InstructionValidationArtifact::new(obligation, &limits.validation).unwrap();
        let model = complete_model(&validation, 0x100, &[1, 2]);
        let counterexample =
            InstructionCounterexampleArtifact::new(&validation, model, &limits).unwrap();
        (validation, counterexample, limits)
    }

    #[test]
    fn checked_round_trip_imports_source_level_mismatch() {
        let (validation, artifact, limits) = fixture();
        let imported = artifact.import(&validation, &limits).unwrap();
        assert_eq!(imported.identity, validation.payload.identity);
        assert_eq!(imported.claims.len(), 1);
        assert_ne!(imported.claims[0].actual, imported.claims[0].expected);
        assert_eq!(
            imported.claims[0].source_values,
            vec![InstructionValidationValueSite {
                block: 0,
                fragment: 0,
                value: 9,
            }]
        );

        let json = artifact.to_json(&validation, &limits).unwrap();
        let loaded =
            InstructionCounterexampleArtifact::load_json(&json, &validation, &limits).unwrap();
        assert_eq!(loaded, artifact);
        assert_eq!(loaded.to_json(&validation, &limits).unwrap(), json);
        let ron = artifact.to_ron(&validation, &limits).unwrap();
        assert_eq!(
            InstructionCounterexampleArtifact::load_ron(&ron, &validation, &limits).unwrap(),
            artifact
        );
    }

    #[test]
    fn hostile_headers_references_order_width_and_values_are_rejected() {
        let (validation, artifact, limits) = fixture();

        let mut wrong_schema = artifact.clone();
        wrong_schema.schema.push_str(".hostile");
        assert!(matches!(
            wrong_schema.import(&validation, &limits),
            Err(InstructionCounterexampleError::WrongSchema { .. })
        ));

        let mut wrong_version = artifact.clone();
        wrong_version.version.major += 1;
        assert!(matches!(
            wrong_version.import(&validation, &limits),
            Err(InstructionCounterexampleError::IncompatibleMajor { .. })
        ));

        let mut wrong_core = artifact.clone();
        wrong_core.core_canonical_wire_revision += 1;
        assert!(matches!(
            wrong_core.import(&validation, &limits),
            Err(InstructionCounterexampleError::WrongCoreCanonicalWireRevision { .. })
        ));

        let mut wrong_identity = artifact.clone();
        wrong_identity
            .payload
            .validation
            .identity
            .case_id
            .push_str("-other");
        assert!(matches!(
            wrong_identity.import(&validation, &limits),
            Err(InstructionCounterexampleError::ValidationReferenceMismatch { field: "identity" })
        ));

        let mut wrong_fingerprint = artifact.clone();
        wrong_fingerprint.payload.validation.fingerprint.digest[0] ^= 1;
        assert!(matches!(
            wrong_fingerprint.import(&validation, &limits),
            Err(InstructionCounterexampleError::FingerprintMismatch)
        ));

        let mut missing_term = artifact.clone();
        missing_term.payload.model.terms.pop();
        assert!(matches!(
            missing_term.import(&validation, &limits),
            Err(InstructionCounterexampleError::Invalid {
                field: "model.terms",
                ..
            })
        ));

        let mut wrong_choice_order = artifact.clone();
        wrong_choice_order.payload.model.choices.swap(0, 1);
        assert!(matches!(
            wrong_choice_order.import(&validation, &limits),
            Err(InstructionCounterexampleError::Invalid {
                field: "model.choices",
                ..
            })
        ));

        let mut wrong_width = artifact.clone();
        wrong_width.payload.model.inputs[0].value = ConcolicValue::from_u64(32, 1).unwrap();
        assert!(matches!(
            wrong_width.import(&validation, &limits),
            Err(InstructionCounterexampleError::Invalid {
                field: "model.inputs",
                ..
            })
        ));

        let mut forged_term = artifact.clone();
        let term = forged_term.payload.model.claims[0].term.index().unwrap();
        forged_term.payload.model.terms[term].value = InstructionCounterexampleTermValue::Value(
            ConcolicValue::from_u64(validation.payload.proof.terms[term].bits, 0xfeed).unwrap(),
        );
        assert!(matches!(
            forged_term.import(&validation, &limits),
            Err(InstructionCounterexampleError::Invalid {
                field: "model.terms",
                ..
            })
        ));

        let mut guessed_invalid = artifact.clone();
        let term = guessed_invalid.payload.model.claims[0]
            .term
            .index()
            .unwrap();
        guessed_invalid.payload.model.terms[term].value =
            InstructionCounterexampleTermValue::Invalid;
        assert!(matches!(
            guessed_invalid.import(&validation, &limits),
            Err(InstructionCounterexampleError::Invalid {
                field: "model.terms",
                ..
            })
        ));

        let mut no_mismatch = artifact.clone();
        let term = no_mismatch.payload.model.claims[0].term.index().unwrap();
        no_mismatch.payload.model.claims[0].expected = no_mismatch.payload.model.terms[term]
            .value
            .as_value()
            .unwrap()
            .clone();
        assert!(matches!(
            no_mismatch.import(&validation, &limits),
            Err(InstructionCounterexampleError::Invalid {
                field: "model.claims",
                ..
            })
        ));
    }

    #[test]
    fn domains_source_bindings_and_all_import_limits_are_checked() {
        let (validation, artifact, limits) = fixture();

        let mut fixed_validation = validation.clone();
        let fixed = fixed_validation.payload.choices[0].clone();
        fixed_validation.payload.choices[0].quantifier =
            InstructionValidationChoiceQuantifier::Fixed(
                ConcolicValue::from_u64(fixed.bits, 1).unwrap(),
            );
        fixed_validation.validate(&limits.validation).unwrap();
        let outside = complete_model(&fixed_validation, 0x100, &[2, 2]);
        assert!(matches!(
            InstructionCounterexampleArtifact::new(&fixed_validation, outside, &limits),
            Err(InstructionCounterexampleError::Invalid {
                field: "model.choices",
                ..
            })
        ));

        let mut bad_binding = validation.clone();
        bad_binding.payload.provenance.term_sources[0].values[0].value = 99;
        assert!(matches!(
            bad_binding.validate(&limits.validation),
            Err(InstructionValidationError::Invalid {
                field: "provenance.term_sources",
                ..
            })
        ));

        let mut unmapped_validation = validation.clone();
        unmapped_validation.payload.provenance.rewrite_stages[0].pass =
            crate::symex::InstructionValidationRewritePass::ExpressionForward;
        unmapped_validation.payload.provenance.rewrite_stages.push(
            crate::symex::InstructionValidationRewriteStage {
                iteration: 0,
                ordinal: 1,
                pass: crate::symex::InstructionValidationRewritePass::DirectedSimplify,
                values: vec![crate::symex::InstructionValidationValueMapping {
                    old: InstructionValidationValueSite {
                        block: 0,
                        fragment: 0,
                        value: 77,
                    },
                    new: Some(InstructionValidationValueSite {
                        block: 0,
                        fragment: 0,
                        value: 4,
                    }),
                }],
                events: Vec::new(),
                origins: Vec::new(),
                deleted_pure: Vec::new(),
            },
        );
        unmapped_validation.payload.provenance.term_sources[0].values[0].value = 4;
        unmapped_validation.validate(&limits.validation).unwrap();
        let unmapped_model = complete_model(&unmapped_validation, 0x100, &[1, 2]);
        let unmapped =
            InstructionCounterexampleArtifact::new(&unmapped_validation, unmapped_model, &limits)
                .unwrap()
                .import(&unmapped_validation, &limits)
                .unwrap();
        assert!(unmapped.mapping_boundaries.iter().any(|boundary| matches!(
            boundary,
            InstructionCounterexampleMappingBoundary::ValueUnmappedAtStage {
                stage: 0,
                site: InstructionValidationValueSite { value: 77, .. },
                ..
            }
        )));

        let tiny_terms = InstructionCounterexampleLimits {
            max_term_assignments: 1,
            ..limits
        };
        assert!(matches!(
            artifact.import(&validation, &tiny_terms),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::TermAssignments,
                ..
            })
        ));

        let tiny_strings = InstructionCounterexampleLimits {
            max_string_bytes: 1,
            ..limits
        };
        assert!(matches!(
            artifact.import(&validation, &tiny_strings),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::StringBytes,
                ..
            })
        ));

        let no_inputs = InstructionCounterexampleLimits {
            max_input_assignments: 0,
            ..limits
        };
        assert!(matches!(
            artifact.import(&validation, &no_inputs),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::InputAssignments,
                ..
            })
        ));

        let no_choices = InstructionCounterexampleLimits {
            max_choice_assignments: 0,
            ..limits
        };
        assert!(matches!(
            artifact.import(&validation, &no_choices),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::ChoiceAssignments,
                ..
            })
        ));

        let no_claims = InstructionCounterexampleLimits {
            max_claims: 0,
            ..limits
        };
        assert!(matches!(
            artifact.import(&validation, &no_claims),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::Claims,
                ..
            })
        ));

        let tiny_limbs = InstructionCounterexampleLimits {
            max_value_limbs: 1,
            ..limits
        };
        assert!(matches!(
            artifact.import(&validation, &tiny_limbs),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::ValueLimbs,
                ..
            })
        ));

        let no_mapping = InstructionCounterexampleLimits {
            max_mapped_sites: 0,
            ..limits
        };
        assert!(matches!(
            artifact.import(&validation, &no_mapping),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::MappedSites,
                ..
            })
        ));

        let no_boundaries = InstructionCounterexampleLimits {
            max_mapping_boundaries: 0,
            ..limits
        };
        assert!(matches!(
            artifact.import(&validation, &no_boundaries),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::MappingBoundaries,
                ..
            })
        ));

        let json = artifact.to_json(&validation, &limits).unwrap();
        let tiny_input = InstructionCounterexampleLimits {
            max_input_bytes: 1,
            ..limits
        };
        assert!(matches!(
            InstructionCounterexampleArtifact::load_json(&json, &validation, &tiny_input),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::InputBytes,
                ..
            })
        ));

        let mut dishonest_recorded_limit = artifact.clone();
        dishonest_recorded_limit.payload.limits.max_claims = 0;
        assert!(matches!(
            dishonest_recorded_limit.import(&validation, &limits),
            Err(InstructionCounterexampleError::LimitExceeded {
                resource: InstructionCounterexampleResource::Claims,
                ..
            })
        ));
    }
}
