//! Bounded request/result exchange for independently executed formal ISA models.
//!
//! This module is deliberately an exchange boundary, not a process runner. A
//! caller serializes one exact case, executes Arm ASL, K, ACL2 x86isa, or another
//! model in an independently managed sidecar, and admits the returned result
//! against the original request. No API in this module invokes a command, loads
//! model code, or selects a model toolchain.

use std::cmp::Ordering;
use std::fmt;
use std::fmt::Write as _;

use architectura_core::{
    CanonicalEncoder, CanonicalError, LimitExceeded, ResourceKind, ResourceLimits,
    CORE_CANONICAL_WIRE_REVISION,
};
use serde::de::{DeserializeOwned, Error as _};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

use crate::oracle::{
    canonical_unique_by_key, validate_event_ordinals, Admission, ArtifactBits, ContextEntry,
    EnvironmentInput, EnvironmentValue, InitialState, InstructionContext, MemoryBits, NamedBits,
    OracleArtifactError, OracleArtifactFormat, OracleDisagreementArtifact,
    OracleDisagreementPayload, OracleIdentity, OracleObservation, SuppliedChoice,
};

/// Request schema understood by this build.
pub const EXTERNAL_ORACLE_REQUEST_SCHEMA: &str = "archsem.external-oracle-request";
/// Response schema understood by this build.
pub const EXTERNAL_ORACLE_RESPONSE_SCHEMA: &str = "archsem.external-oracle-response";
/// Protocol version encoded by request and response headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalOracleProtocolVersion {
    pub major: u16,
    pub minor: u16,
}

/// Compatible request/response protocol version.
pub const EXTERNAL_ORACLE_VERSION: ExternalOracleProtocolVersion =
    ExternalOracleProtocolVersion { major: 1, minor: 0 };
/// Revision of the canonical request bytes hashed into every response binding.
pub const EXTERNAL_ORACLE_REQUEST_CANONICAL_REVISION: u16 = 1;

/// Failure while loading, admitting, binding, or comparing an external result.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExternalOracleError {
    LimitExceeded(LimitExceeded),
    Canonical(CanonicalError),
    InvalidPayload(OracleArtifactError),
    Syntax {
        format: OracleArtifactFormat,
        message: String,
    },
    WrongSchema {
        expected: &'static str,
        actual: String,
    },
    IncompatibleMajor {
        actual: u16,
        supported: u16,
    },
    UnsupportedMinor {
        actual: u16,
        supported: u16,
    },
    WrongCoreCanonicalWireRevision {
        actual: u16,
        expected: u16,
    },
    WrongRequestCanonicalRevision {
        actual: u16,
        expected: u16,
    },
    InvalidRequestDigest,
    RequestBindingMismatch {
        expected: OracleRequestBinding,
        actual: OracleRequestBinding,
    },
    CaseIdMismatch,
    ModelIdentityMismatch,
}

impl fmt::Display for ExternalOracleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(error) => error.fmt(formatter),
            Self::Canonical(error) => write!(formatter, "canonical request encoding failed: {error}"),
            Self::InvalidPayload(error) => write!(formatter, "invalid oracle payload: {error}"),
            Self::Syntax { format, message } => write!(formatter, "invalid {format}: {message}"),
            Self::WrongSchema { expected, actual } => {
                write!(formatter, "wrong external-oracle schema {actual:?}; expected {expected:?}")
            }
            Self::IncompatibleMajor { actual, supported } => write!(
                formatter,
                "external-oracle major version {actual} is incompatible with {supported}"
            ),
            Self::UnsupportedMinor { actual, supported } => write!(
                formatter,
                "external-oracle minor version {actual} is newer than {supported}"
            ),
            Self::WrongCoreCanonicalWireRevision { actual, expected } => write!(
                formatter,
                "external-oracle exchange uses core canonical wire revision {actual}; expected {expected}"
            ),
            Self::WrongRequestCanonicalRevision { actual, expected } => write!(
                formatter,
                "request binding uses canonical revision {actual}; expected {expected}"
            ),
            Self::InvalidRequestDigest => formatter.write_str(
                "request binding digest must be exactly 64 lowercase hexadecimal SHA-256 digits",
            ),
            Self::RequestBindingMismatch { .. } => formatter.write_str(
                "external response is not bound to the exact admitted oracle request",
            ),
            Self::CaseIdMismatch => {
                formatter.write_str("external response case_id does not match its request")
            }
            Self::ModelIdentityMismatch => formatter.write_str(
                "external response model identity/revision does not match its request",
            ),
        }
    }
}

impl std::error::Error for ExternalOracleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            Self::Canonical(error) => Some(error),
            Self::InvalidPayload(error) => Some(error),
            _ => None,
        }
    }
}

impl From<LimitExceeded> for ExternalOracleError {
    fn from(value: LimitExceeded) -> Self {
        Self::LimitExceeded(value)
    }
}

impl From<CanonicalError> for ExternalOracleError {
    fn from(value: CanonicalError) -> Self {
        Self::Canonical(value)
    }
}

impl From<OracleArtifactError> for ExternalOracleError {
    fn from(value: OracleArtifactError) -> Self {
        Self::InvalidPayload(value)
    }
}

/// Header-independent exact case supplied by an archsem differential runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalOracleRequestPayload {
    pub case_id: String,
    pub instruction: InstructionContext,
    pub initial_state: InitialState,
    /// Order is significant for fresh/per-observation choices.
    pub supplied_choices: Vec<SuppliedChoice>,
    /// Canonically sorted external environment inputs.
    pub environment: Vec<EnvironmentInput>,
    /// Exact external model implementation and model-source revision requested.
    pub requested_model: OracleIdentity,
}

/// One exact, bounded input case for an independently managed model sidecar.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalOracleRequest {
    pub schema: String,
    pub version: ExternalOracleProtocolVersion,
    pub core_canonical_wire_revision: u16,
    pub case_id: String,
    pub instruction: InstructionContext,
    pub initial_state: InitialState,
    /// Order is significant for fresh/per-observation choices.
    pub supplied_choices: Vec<SuppliedChoice>,
    /// Canonically sorted external environment inputs.
    pub environment: Vec<EnvironmentInput>,
    pub requested_model: OracleIdentity,
}

impl ExternalOracleRequest {
    /// Attach the current protocol header and admit one constructed case.
    pub fn new(
        payload: ExternalOracleRequestPayload,
        limits: &ResourceLimits,
    ) -> Result<Self, ExternalOracleError> {
        let request = Self {
            schema: EXTERNAL_ORACLE_REQUEST_SCHEMA.to_owned(),
            version: EXTERNAL_ORACLE_VERSION,
            core_canonical_wire_revision: CORE_CANONICAL_WIRE_REVISION,
            case_id: payload.case_id,
            instruction: payload.instruction,
            initial_state: payload.initial_state,
            supplied_choices: payload.supplied_choices,
            environment: payload.environment,
            requested_model: payload.requested_model,
        };
        request.validate(limits)?;
        Ok(request)
    }

    /// Validate headers, canonical ordering, exact-width values, and all limits.
    pub fn validate(&self, limits: &ResourceLimits) -> Result<(), ExternalOracleError> {
        validate_header(
            &self.schema,
            self.version,
            self.core_canonical_wire_revision,
            EXTERNAL_ORACLE_REQUEST_SCHEMA,
        )?;
        validate_case(
            &self.case_id,
            &self.instruction,
            &self.initial_state,
            &self.supplied_choices,
            &self.environment,
            &self.requested_model,
            limits,
        )?;
        // The canonical form is independently bounded, not only its JSON/RON form.
        let _ = canonical_request_bytes(self, limits)?;
        Ok(())
    }

    /// Compute the SHA-256 binding over revisioned canonical request bytes.
    pub fn binding(
        &self,
        limits: &ResourceLimits,
    ) -> Result<OracleRequestBinding, ExternalOracleError> {
        self.validate(limits)?;
        binding_unchecked(self, limits)
    }

    pub fn to_json(&self, limits: &ResourceLimits) -> Result<String, ExternalOracleError> {
        self.serialize(OracleArtifactFormat::Json, limits)
    }

    pub fn to_ron(&self, limits: &ResourceLimits) -> Result<String, ExternalOracleError> {
        self.serialize(OracleArtifactFormat::Ron, limits)
    }

    pub fn load_json(input: &str, limits: &ResourceLimits) -> Result<Self, ExternalOracleError> {
        load_request(input, OracleArtifactFormat::Json, limits)
    }

    pub fn load_ron(input: &str, limits: &ResourceLimits) -> Result<Self, ExternalOracleError> {
        load_request(input, OracleArtifactFormat::Ron, limits)
    }

    fn serialize(
        &self,
        format: OracleArtifactFormat,
        limits: &ResourceLimits,
    ) -> Result<String, ExternalOracleError> {
        self.validate(limits)?;
        serialize(self, format, limits)
    }
}

/// Digest algorithm used by an external response's exact-request binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum OracleRequestDigestAlgorithm {
    Sha256,
}

/// Cryptographic binding to all semantic fields of one exact request.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleRequestBinding {
    pub algorithm: OracleRequestDigestAlgorithm,
    pub canonical_revision: u16,
    /// Canonical lowercase hexadecimal SHA-256 digest.
    pub digest: String,
}

impl OracleRequestBinding {
    pub fn validate(&self) -> Result<(), ExternalOracleError> {
        if self.canonical_revision != EXTERNAL_ORACLE_REQUEST_CANONICAL_REVISION {
            return Err(ExternalOracleError::WrongRequestCanonicalRevision {
                actual: self.canonical_revision,
                expected: EXTERNAL_ORACLE_REQUEST_CANONICAL_REVISION,
            });
        }
        if self.digest.len() != 64
            || !self
                .digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        {
            return Err(ExternalOracleError::InvalidRequestDigest);
        }
        Ok(())
    }
}

/// A case is unsupported by the selected model, independently of availability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExternalOracleUnsupportedReason {
    Architecture,
    Profile,
    Instruction,
    Context,
    InitialState,
    Choice,
    Environment,
    ObservationVocabulary,
}

impl ExternalOracleUnsupportedReason {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Architecture => "architecture",
            Self::Profile => "profile",
            Self::Instruction => "instruction",
            Self::Context => "context",
            Self::InitialState => "initial_state",
            Self::Choice => "choice",
            Self::Environment => "environment",
            Self::ObservationVocabulary => "observation_vocabulary",
        }
    }
}

/// The selected model cannot currently be executed in the sidecar environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExternalOracleUnavailableReason {
    LicenseNotAccepted,
    ModelNotInstalled,
    ToolchainIncompatible,
    DependencyUnavailable,
    ResourceLimit,
    Timeout,
    ExecutionFailed,
}

impl ExternalOracleUnavailableReason {
    const fn as_str(self) -> &'static str {
        match self {
            Self::LicenseNotAccepted => "license_not_accepted",
            Self::ModelNotInstalled => "model_not_installed",
            Self::ToolchainIncompatible => "toolchain_incompatible",
            Self::DependencyUnavailable => "dependency_unavailable",
            Self::ResourceLimit => "resource_limit",
            Self::Timeout => "timeout",
            Self::ExecutionFailed => "execution_failed",
        }
    }
}

/// Typed result returned by a formal-model sidecar.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "snake_case", tag = "status")]
#[non_exhaustive]
pub enum ExternalOracleResult {
    Observed {
        observation: OracleObservation,
    },
    Unsupported {
        #[serde(
            serialize_with = "serialize_unsupported_reason",
            deserialize_with = "deserialize_unsupported_reason"
        )]
        reason: ExternalOracleUnsupportedReason,
        detail: String,
    },
    Unavailable {
        #[serde(
            serialize_with = "serialize_unavailable_reason",
            deserialize_with = "deserialize_unavailable_reason"
        )]
        reason: ExternalOracleUnavailableReason,
        detail: String,
    },
}

fn serialize_unsupported_reason<S: Serializer>(
    reason: &ExternalOracleUnsupportedReason,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(reason.as_str())
}

fn deserialize_unsupported_reason<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<ExternalOracleUnsupportedReason, D::Error> {
    let value = String::deserialize(deserializer)?;
    match value.as_str() {
        "architecture" => Ok(ExternalOracleUnsupportedReason::Architecture),
        "profile" => Ok(ExternalOracleUnsupportedReason::Profile),
        "instruction" => Ok(ExternalOracleUnsupportedReason::Instruction),
        "context" => Ok(ExternalOracleUnsupportedReason::Context),
        "initial_state" => Ok(ExternalOracleUnsupportedReason::InitialState),
        "choice" => Ok(ExternalOracleUnsupportedReason::Choice),
        "environment" => Ok(ExternalOracleUnsupportedReason::Environment),
        "observation_vocabulary" => Ok(ExternalOracleUnsupportedReason::ObservationVocabulary),
        _ => Err(D::Error::unknown_variant(
            &value,
            &[
                "architecture",
                "profile",
                "instruction",
                "context",
                "initial_state",
                "choice",
                "environment",
                "observation_vocabulary",
            ],
        )),
    }
}

fn serialize_unavailable_reason<S: Serializer>(
    reason: &ExternalOracleUnavailableReason,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(reason.as_str())
}

fn deserialize_unavailable_reason<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<ExternalOracleUnavailableReason, D::Error> {
    let value = String::deserialize(deserializer)?;
    match value.as_str() {
        "license_not_accepted" => Ok(ExternalOracleUnavailableReason::LicenseNotAccepted),
        "model_not_installed" => Ok(ExternalOracleUnavailableReason::ModelNotInstalled),
        "toolchain_incompatible" => Ok(ExternalOracleUnavailableReason::ToolchainIncompatible),
        "dependency_unavailable" => Ok(ExternalOracleUnavailableReason::DependencyUnavailable),
        "resource_limit" => Ok(ExternalOracleUnavailableReason::ResourceLimit),
        "timeout" => Ok(ExternalOracleUnavailableReason::Timeout),
        "execution_failed" => Ok(ExternalOracleUnavailableReason::ExecutionFailed),
        _ => Err(D::Error::unknown_variant(
            &value,
            &[
                "license_not_accepted",
                "model_not_installed",
                "toolchain_incompatible",
                "dependency_unavailable",
                "resource_limit",
                "timeout",
                "execution_failed",
            ],
        )),
    }
}

/// Raw sidecar response. It is not safe to compare until admitted for a request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalOracleResponse {
    pub schema: String,
    pub version: ExternalOracleProtocolVersion,
    pub core_canonical_wire_revision: u16,
    pub case_id: String,
    pub request_binding: OracleRequestBinding,
    pub model: OracleIdentity,
    pub result: ExternalOracleResult,
}

impl ExternalOracleResponse {
    /// Construct and bind a response to every field of `request`.
    pub fn new(
        request: &ExternalOracleRequest,
        result: ExternalOracleResult,
        limits: &ResourceLimits,
    ) -> Result<Self, ExternalOracleError> {
        request.validate(limits)?;
        let response = Self {
            schema: EXTERNAL_ORACLE_RESPONSE_SCHEMA.to_owned(),
            version: EXTERNAL_ORACLE_VERSION,
            core_canonical_wire_revision: CORE_CANONICAL_WIRE_REVISION,
            case_id: request.case_id.clone(),
            request_binding: binding_unchecked(request, limits)?,
            model: request.requested_model.clone(),
            result,
        };
        response.validate_for_request(request, limits)?;
        Ok(response)
    }

    /// Validate the response's own schema, values, ordering, and resource use.
    ///
    /// This does not admit it for comparison: use [`Self::validate_for_request`]
    /// or [`Self::admit_for_request`] to check the exact request binding.
    pub fn validate(&self, limits: &ResourceLimits) -> Result<(), ExternalOracleError> {
        validate_header(
            &self.schema,
            self.version,
            self.core_canonical_wire_revision,
            EXTERNAL_ORACLE_RESPONSE_SCHEMA,
        )?;
        self.request_binding.validate()?;
        let mut admission = Admission::new(limits);
        admission.text("response.case_id", &self.case_id)?;
        admission.text(
            "response.request_binding.digest",
            &self.request_binding.digest,
        )?;
        admission.oracle("response.model", &self.model)?;
        match &self.result {
            ExternalOracleResult::Observed { observation } => {
                validate_event_ordinals("external", &observation.events)?;
                admission.observation("external", observation)?;
            }
            ExternalOracleResult::Unsupported { detail, .. } => {
                admission.text("response.unsupported.detail", detail)?;
            }
            ExternalOracleResult::Unavailable { detail, .. } => {
                admission.text("response.unavailable.detail", detail)?;
            }
        }
        Ok(())
    }

    /// Validate this response against the exact request, not merely `case_id`.
    pub fn validate_for_request(
        &self,
        request: &ExternalOracleRequest,
        limits: &ResourceLimits,
    ) -> Result<(), ExternalOracleError> {
        request.validate(limits)?;
        self.validate(limits)?;
        if self.case_id != request.case_id {
            return Err(ExternalOracleError::CaseIdMismatch);
        }
        if self.model != request.requested_model {
            return Err(ExternalOracleError::ModelIdentityMismatch);
        }
        let expected = binding_unchecked(request, limits)?;
        if self.request_binding != expected {
            return Err(ExternalOracleError::RequestBindingMismatch {
                expected,
                actual: self.request_binding.clone(),
            });
        }
        Ok(())
    }

    /// Consume this raw response and retain the exact admitted request with it.
    pub fn admit_for_request(
        self,
        request: &ExternalOracleRequest,
        limits: &ResourceLimits,
    ) -> Result<AdmittedExternalOracleResponse, ExternalOracleError> {
        self.validate_for_request(request, limits)?;
        Ok(AdmittedExternalOracleResponse {
            request: request.clone(),
            response: self,
        })
    }

    pub fn to_json(&self, limits: &ResourceLimits) -> Result<String, ExternalOracleError> {
        self.serialize(OracleArtifactFormat::Json, limits)
    }

    pub fn to_ron(&self, limits: &ResourceLimits) -> Result<String, ExternalOracleError> {
        self.serialize(OracleArtifactFormat::Ron, limits)
    }

    pub fn load_json(input: &str, limits: &ResourceLimits) -> Result<Self, ExternalOracleError> {
        load_response(input, OracleArtifactFormat::Json, limits)
    }

    pub fn load_ron(input: &str, limits: &ResourceLimits) -> Result<Self, ExternalOracleError> {
        load_response(input, OracleArtifactFormat::Ron, limits)
    }

    pub fn load_json_for_request(
        input: &str,
        request: &ExternalOracleRequest,
        limits: &ResourceLimits,
    ) -> Result<AdmittedExternalOracleResponse, ExternalOracleError> {
        Self::load_json(input, limits)?.admit_for_request(request, limits)
    }

    pub fn load_ron_for_request(
        input: &str,
        request: &ExternalOracleRequest,
        limits: &ResourceLimits,
    ) -> Result<AdmittedExternalOracleResponse, ExternalOracleError> {
        Self::load_ron(input, limits)?.admit_for_request(request, limits)
    }

    fn serialize(
        &self,
        format: OracleArtifactFormat,
        limits: &ResourceLimits,
    ) -> Result<String, ExternalOracleError> {
        self.validate(limits)?;
        serialize(self, format, limits)
    }
}

/// Response that has been structurally and cryptographically admitted for one
/// retained exact request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedExternalOracleResponse {
    request: ExternalOracleRequest,
    response: ExternalOracleResponse,
}

impl AdmittedExternalOracleResponse {
    #[must_use]
    pub fn request(&self) -> &ExternalOracleRequest {
        &self.request
    }

    #[must_use]
    pub fn response(&self) -> &ExternalOracleResponse {
        &self.response
    }

    #[must_use]
    pub fn result(&self) -> &ExternalOracleResult {
        &self.response.result
    }
}

/// Result of comparing an admitted external response with archsem's observation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExternalOracleComparison {
    Agreement,
    Disagreement {
        artifact: Box<OracleDisagreementArtifact>,
    },
    Unsupported {
        reason: ExternalOracleUnsupportedReason,
        detail: String,
    },
    Unavailable {
        reason: ExternalOracleUnavailableReason,
        detail: String,
    },
}

/// Compare one admitted external result with an independently produced archsem
/// observation, preserving typed infrastructure boundaries.
pub fn compare_external_result(
    external: &AdmittedExternalOracleResponse,
    archsem_oracle: OracleIdentity,
    archsem_observation: OracleObservation,
    limits: &ResourceLimits,
) -> Result<ExternalOracleComparison, ExternalOracleError> {
    let mut admission = Admission::new(limits);
    admission.oracle("archsem_oracle", &archsem_oracle)?;
    validate_event_ordinals("archsem", &archsem_observation.events)?;
    admission.observation("archsem", &archsem_observation)?;
    if archsem_oracle == external.response.model {
        return Err(OracleArtifactError::SameOracleIdentity.into());
    }

    match &external.response.result {
        ExternalOracleResult::Observed { observation } if observation == &archsem_observation => {
            Ok(ExternalOracleComparison::Agreement)
        }
        ExternalOracleResult::Observed { observation } => {
            let request = &external.request;
            let artifact = OracleDisagreementArtifact::new(
                OracleDisagreementPayload {
                    case_id: request.case_id.clone(),
                    instruction: request.instruction.clone(),
                    initial_state: request.initial_state.clone(),
                    supplied_choices: request.supplied_choices.clone(),
                    environment: request.environment.clone(),
                    expected_oracle: external.response.model.clone(),
                    actual_oracle: archsem_oracle,
                    expected: observation.clone(),
                    actual: archsem_observation,
                },
                limits,
            )?;
            Ok(ExternalOracleComparison::Disagreement {
                artifact: Box::new(artifact),
            })
        }
        ExternalOracleResult::Unsupported { reason, detail } => {
            Ok(ExternalOracleComparison::Unsupported {
                reason: *reason,
                detail: detail.clone(),
            })
        }
        ExternalOracleResult::Unavailable { reason, detail } => {
            Ok(ExternalOracleComparison::Unavailable {
                reason: *reason,
                detail: detail.clone(),
            })
        }
    }
}

fn validate_case(
    case_id: &str,
    instruction: &InstructionContext,
    initial_state: &InitialState,
    supplied_choices: &[SuppliedChoice],
    environment: &[EnvironmentInput],
    model: &OracleIdentity,
    limits: &ResourceLimits,
) -> Result<(), ExternalOracleError> {
    if instruction.bytes.is_empty() {
        return Err(OracleArtifactError::EmptyInstructionBytes.into());
    }
    limits.check(
        ResourceKind::InstructionBytes,
        instruction.bytes.len() as u64,
    )?;
    canonical_unique_by_key("instruction.context", &instruction.context, |entry| {
        entry.key.as_str()
    })?;
    canonical_unique_by_key(
        "initial_state.registers",
        &initial_state.registers,
        |entry| entry.name.as_str(),
    )?;
    canonical_unique_by_key("initial_state.flags", &initial_state.flags, |entry| {
        entry.name.as_str()
    })?;
    validate_initial_memory_order(&initial_state.memory)?;
    canonical_unique_by_key("environment", environment, |entry| entry.name.as_str())?;

    let mut admission = Admission::new(limits);
    admission.text("request.case_id", case_id)?;
    admission.text(
        "request.instruction.architecture",
        &instruction.architecture,
    )?;
    admission.text("request.instruction.profile", &instruction.profile)?;
    for entry in &instruction.context {
        admission.text("request.instruction.context.key", &entry.key)?;
        admission.text("request.instruction.context.value", &entry.value)?;
    }
    admission.initial_state(initial_state)?;
    for choice in supplied_choices {
        admission.choice(choice)?;
    }
    for input in environment {
        admission.text("request.environment.name", &input.name)?;
        admission.environment_value(&input.value)?;
    }
    admission.oracle("request.requested_model", model)?;
    Ok(())
}

fn validate_initial_memory_order(values: &[MemoryBits]) -> Result<(), ExternalOracleError> {
    for pair in values.windows(2) {
        match compare_memory_location(&pair[0], &pair[1]) {
            Ordering::Less => {}
            Ordering::Equal => {
                return Err(OracleArtifactError::DuplicateKey {
                    field: "initial_state.memory",
                    key: pair[0].address_space.clone(),
                }
                .into());
            }
            Ordering::Greater => {
                return Err(OracleArtifactError::NonCanonicalOrdering {
                    field: "initial_state.memory",
                }
                .into());
            }
        }
    }
    Ok(())
}

fn compare_memory_location(left: &MemoryBits, right: &MemoryBits) -> Ordering {
    left.address_space
        .cmp(&right.address_space)
        .then_with(|| left.address.cmp(&right.address))
}

fn validate_header(
    schema: &str,
    version: ExternalOracleProtocolVersion,
    core_revision: u16,
    expected_schema: &'static str,
) -> Result<(), ExternalOracleError> {
    if schema != expected_schema {
        return Err(ExternalOracleError::WrongSchema {
            expected: expected_schema,
            actual: schema.to_owned(),
        });
    }
    if version.major != EXTERNAL_ORACLE_VERSION.major {
        return Err(ExternalOracleError::IncompatibleMajor {
            actual: version.major,
            supported: EXTERNAL_ORACLE_VERSION.major,
        });
    }
    if version.minor > EXTERNAL_ORACLE_VERSION.minor {
        return Err(ExternalOracleError::UnsupportedMinor {
            actual: version.minor,
            supported: EXTERNAL_ORACLE_VERSION.minor,
        });
    }
    if core_revision != CORE_CANONICAL_WIRE_REVISION {
        return Err(ExternalOracleError::WrongCoreCanonicalWireRevision {
            actual: core_revision,
            expected: CORE_CANONICAL_WIRE_REVISION,
        });
    }
    Ok(())
}

#[derive(Deserialize)]
struct ExchangeHeader {
    schema: String,
    version: ExternalOracleProtocolVersion,
    core_canonical_wire_revision: u16,
}

fn load_request(
    input: &str,
    format: OracleArtifactFormat,
    limits: &ResourceLimits,
) -> Result<ExternalOracleRequest, ExternalOracleError> {
    limits.check(ResourceKind::InputBytes, input.len() as u64)?;
    let header: ExchangeHeader = parse(input, format)?;
    validate_header(
        &header.schema,
        header.version,
        header.core_canonical_wire_revision,
        EXTERNAL_ORACLE_REQUEST_SCHEMA,
    )?;
    let request: ExternalOracleRequest = parse(input, format)?;
    request.validate(limits)?;
    Ok(request)
}

fn load_response(
    input: &str,
    format: OracleArtifactFormat,
    limits: &ResourceLimits,
) -> Result<ExternalOracleResponse, ExternalOracleError> {
    limits.check(ResourceKind::InputBytes, input.len() as u64)?;
    let header: ExchangeHeader = parse(input, format)?;
    validate_header(
        &header.schema,
        header.version,
        header.core_canonical_wire_revision,
        EXTERNAL_ORACLE_RESPONSE_SCHEMA,
    )?;
    let response: ExternalOracleResponse = parse(input, format)?;
    response.validate(limits)?;
    Ok(response)
}

fn parse<T: DeserializeOwned>(
    input: &str,
    format: OracleArtifactFormat,
) -> Result<T, ExternalOracleError> {
    match format {
        OracleArtifactFormat::Json => {
            serde_json::from_str(input).map_err(|error| ExternalOracleError::Syntax {
                format,
                message: error.to_string(),
            })
        }
        OracleArtifactFormat::Ron => {
            ron::from_str(input).map_err(|error| ExternalOracleError::Syntax {
                format,
                message: error.to_string(),
            })
        }
    }
}

fn serialize<T: Serialize>(
    value: &T,
    format: OracleArtifactFormat,
    limits: &ResourceLimits,
) -> Result<String, ExternalOracleError> {
    let output = match format {
        OracleArtifactFormat::Json => {
            serde_json::to_string(value).map_err(|error| ExternalOracleError::Syntax {
                format,
                message: error.to_string(),
            })?
        }
        OracleArtifactFormat::Ron => {
            ron::to_string(value).map_err(|error| ExternalOracleError::Syntax {
                format,
                message: error.to_string(),
            })?
        }
    };
    limits.check(ResourceKind::InputBytes, output.len() as u64)?;
    Ok(output)
}

fn binding_unchecked(
    request: &ExternalOracleRequest,
    limits: &ResourceLimits,
) -> Result<OracleRequestBinding, ExternalOracleError> {
    let bytes = canonical_request_bytes(request, limits)?;
    let digest = Sha256::digest(bytes);
    let mut encoded = String::with_capacity(64);
    for byte in digest {
        write!(&mut encoded, "{byte:02x}").expect("writing hexadecimal to String cannot fail");
    }
    Ok(OracleRequestBinding {
        algorithm: OracleRequestDigestAlgorithm::Sha256,
        canonical_revision: EXTERNAL_ORACLE_REQUEST_CANONICAL_REVISION,
        digest: encoded,
    })
}

fn canonical_request_bytes(
    request: &ExternalOracleRequest,
    limits: &ResourceLimits,
) -> Result<Vec<u8>, ExternalOracleError> {
    let limit = usize::try_from(limits.input_bytes).unwrap_or(usize::MAX);
    let mut encoder = CanonicalEncoder::new(limit)?;
    encoder.tag("archsem.external-oracle-request.canonical")?;
    encoder.u16(EXTERNAL_ORACLE_REQUEST_CANONICAL_REVISION)?;
    encoder.string(&request.schema)?;
    encoder.u16(request.version.major)?;
    encoder.u16(request.version.minor)?;
    encoder.u16(request.core_canonical_wire_revision)?;
    encoder.string(&request.case_id)?;
    encode_instruction(&mut encoder, &request.instruction)?;
    encode_initial_state(&mut encoder, &request.initial_state)?;
    encode_choices(&mut encoder, &request.supplied_choices)?;
    encode_environment(&mut encoder, &request.environment)?;
    encode_oracle_identity(&mut encoder, &request.requested_model)?;
    Ok(encoder.finish())
}

fn encode_instruction(
    encoder: &mut CanonicalEncoder,
    instruction: &InstructionContext,
) -> Result<(), CanonicalError> {
    encoder.string(&instruction.architecture)?;
    encoder.string(&instruction.profile)?;
    encoder.usize(instruction.context.len())?;
    for ContextEntry { key, value } in &instruction.context {
        encoder.string(key)?;
        encoder.string(value)?;
    }
    encoder.u64(instruction.address)?;
    encoder.bytes(&instruction.bytes)
}

fn encode_initial_state(
    encoder: &mut CanonicalEncoder,
    state: &InitialState,
) -> Result<(), CanonicalError> {
    encode_named_bits(encoder, &state.registers)?;
    encode_named_bits(encoder, &state.flags)?;
    encoder.usize(state.memory.len())?;
    for memory in &state.memory {
        encoder.string(&memory.address_space)?;
        encode_bits(encoder, &memory.address)?;
        encode_bits(encoder, &memory.value)?;
    }
    Ok(())
}

fn encode_named_bits(
    encoder: &mut CanonicalEncoder,
    values: &[NamedBits],
) -> Result<(), CanonicalError> {
    encoder.usize(values.len())?;
    for value in values {
        encoder.string(&value.name)?;
        encode_bits(encoder, &value.value)?;
    }
    Ok(())
}

fn encode_bits(encoder: &mut CanonicalEncoder, value: &ArtifactBits) -> Result<(), CanonicalError> {
    encoder.u16(value.bits)?;
    encoder.usize(value.limbs.len())?;
    for limb in &value.limbs {
        encoder.u64(*limb)?;
    }
    Ok(())
}

fn encode_choices(
    encoder: &mut CanonicalEncoder,
    choices: &[SuppliedChoice],
) -> Result<(), CanonicalError> {
    encoder.usize(choices.len())?;
    for choice in choices {
        encoder.string(&choice.site)?;
        encoder.string(&choice.kind)?;
        encoder.string(&choice.scope)?;
        match choice.correlation {
            Some(correlation) => {
                encoder.u8(1)?;
                encoder.u64(correlation)?;
            }
            None => encoder.u8(0)?,
        }
        encode_bits(encoder, &choice.value)?;
    }
    Ok(())
}

fn encode_environment(
    encoder: &mut CanonicalEncoder,
    environment: &[EnvironmentInput],
) -> Result<(), CanonicalError> {
    encoder.usize(environment.len())?;
    for input in environment {
        encoder.string(&input.name)?;
        match &input.value {
            EnvironmentValue::Bits(value) => {
                encoder.tag("bits")?;
                encode_bits(encoder, value)?;
            }
            EnvironmentValue::Text(value) => {
                encoder.tag("text")?;
                encoder.string(value)?;
            }
            EnvironmentValue::Boolean(value) => {
                encoder.tag("boolean")?;
                encoder.bool(*value)?;
            }
            EnvironmentValue::Unsigned(value) => {
                encoder.tag("unsigned")?;
                encoder.u64(*value)?;
            }
        }
    }
    Ok(())
}

fn encode_oracle_identity(
    encoder: &mut CanonicalEncoder,
    identity: &OracleIdentity,
) -> Result<(), CanonicalError> {
    encoder.string(&identity.name)?;
    encoder.string(&identity.version)?;
    encoder.string(&identity.model_revision)
}
