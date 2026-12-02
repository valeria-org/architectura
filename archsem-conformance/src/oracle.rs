//! Reproducible, solver- and oracle-neutral disagreement artifacts.
//!
//! Differential runners are intentionally external to the semantics provider,
//! but a failing case needs one stable handoff format. This module records the
//! exact instruction/context, initial state, supplied choices/environment, both
//! ordered state/event results, exception completion, and both oracle versions.
//! Loading is bounded and fail-closed before an artifact can enter a reducer or
//! regression corpus.

use std::fmt;

use architectura_core::{
    checked_cost, LimitExceeded, ResourceKind, ResourceLimits, SchemaVersion,
    CORE_CANONICAL_WIRE_REVISION,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub const ORACLE_DISAGREEMENT_SCHEMA: &str = "archsem.oracle-disagreement";
pub const ORACLE_DISAGREEMENT_VERSION: SchemaVersion = SchemaVersion { major: 1, minor: 0 };
pub const MAX_ARTIFACT_VALUE_BITS: u16 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OracleArtifactFormat {
    Json,
    Ron,
}

impl fmt::Display for OracleArtifactFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json => formatter.write_str("JSON"),
            Self::Ron => formatter.write_str("RON"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OracleArtifactError {
    LimitExceeded(LimitExceeded),
    Syntax {
        format: OracleArtifactFormat,
        message: String,
    },
    WrongSchema {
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
    EmptyField {
        field: &'static str,
    },
    EmptyInstructionBytes,
    InvalidBitWidth {
        field: &'static str,
        bits: u16,
    },
    NonCanonicalLimbCount {
        field: &'static str,
        bits: u16,
        expected: usize,
        actual: usize,
    },
    NonCanonicalHighBits {
        field: &'static str,
        bits: u16,
    },
    NonCanonicalOrdering {
        field: &'static str,
    },
    DuplicateKey {
        field: &'static str,
        key: String,
    },
    InvalidEventOrdinal {
        side: &'static str,
        index: usize,
        actual: u64,
    },
    SameOracleIdentity,
    NotADisagreement,
}

impl fmt::Display for OracleArtifactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(error) => error.fmt(formatter),
            Self::Syntax { format, message } => write!(formatter, "invalid {format}: {message}"),
            Self::WrongSchema { actual } => write!(
                formatter,
                "wrong oracle-disagreement schema {actual:?}; expected {ORACLE_DISAGREEMENT_SCHEMA:?}"
            ),
            Self::IncompatibleMajor { actual, supported } => write!(
                formatter,
                "oracle artifact major version {actual} is incompatible with {supported}"
            ),
            Self::UnsupportedMinor { actual, supported } => write!(
                formatter,
                "oracle artifact minor version {actual} is newer than {supported}"
            ),
            Self::WrongCoreCanonicalWireRevision { actual, expected } => write!(
                formatter,
                "oracle artifact uses core canonical wire revision {actual}; expected {expected}"
            ),
            Self::EmptyField { field } => write!(formatter, "{field} must not be empty"),
            Self::EmptyInstructionBytes => formatter.write_str("instruction bytes must not be empty"),
            Self::InvalidBitWidth { field, bits } => write!(
                formatter,
                "{field} has invalid width {bits}; expected 1..={MAX_ARTIFACT_VALUE_BITS}"
            ),
            Self::NonCanonicalLimbCount {
                field,
                bits,
                expected,
                actual,
            } => write!(
                formatter,
                "{field} ({bits} bits) has {actual} limbs; canonical form requires {expected}"
            ),
            Self::NonCanonicalHighBits { field, bits } => {
                write!(formatter, "{field} has set bits above its declared {bits}-bit width")
            }
            Self::NonCanonicalOrdering { field } => {
                write!(formatter, "{field} is not in canonical ascending order")
            }
            Self::DuplicateKey { field, key } => {
                write!(formatter, "{field} contains duplicate key {key:?}")
            }
            Self::InvalidEventOrdinal {
                side,
                index,
                actual,
            } => write!(
                formatter,
                "{side} event {index} carries ordinal {actual}; expected {index}"
            ),
            Self::SameOracleIdentity => {
                formatter.write_str("expected and actual oracle identities must differ")
            }
            Self::NotADisagreement => {
                formatter.write_str("expected and actual observations are identical")
            }
        }
    }
}

impl std::error::Error for OracleArtifactError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            _ => None,
        }
    }
}

impl From<LimitExceeded> for OracleArtifactError {
    fn from(value: LimitExceeded) -> Self {
        Self::LimitExceeded(value)
    }
}

/// Canonical little-endian bitvector used at the artifact boundary.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactBits {
    pub bits: u16,
    pub limbs: Vec<u64>,
}

impl ArtifactBits {
    #[must_use]
    pub fn from_u64(value: u64, bits: u16) -> Self {
        let mut limbs = vec![0; usize::from(bits.div_ceil(64))];
        if let Some(low) = limbs.first_mut() {
            *low = if bits < 64 {
                value & ((1_u64 << bits) - 1)
            } else {
                value
            };
        }
        Self { bits, limbs }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextEntry {
    pub key: String,
    pub value: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedBits {
    pub name: String,
    pub value: ArtifactBits,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryBits {
    pub address_space: String,
    pub address: ArtifactBits,
    pub value: ArtifactBits,
}

/// Complete initial architectural state. Entries are canonical and unique.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialState {
    pub registers: Vec<NamedBits>,
    pub flags: Vec<NamedBits>,
    pub memory: Vec<MemoryBits>,
}

/// Ordered visible mutations. Repeated writes are retained deliberately.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleStateDelta {
    pub registers: Vec<NamedBits>,
    pub flags: Vec<NamedBits>,
    pub memory: Vec<MemoryBits>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuppliedChoice {
    pub site: String,
    pub kind: String,
    pub scope: String,
    pub correlation: Option<u64>,
    pub value: ArtifactBits,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "snake_case", tag = "type", content = "value")]
#[non_exhaustive]
pub enum EnvironmentValue {
    Bits(ArtifactBits),
    Text(String),
    Boolean(bool),
    Unsigned(u64),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentInput {
    pub name: String,
    pub value: EnvironmentValue,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "snake_case", tag = "kind")]
#[non_exhaustive]
pub enum OracleEventKind {
    RegisterRead {
        register: String,
        value: ArtifactBits,
    },
    RegisterWrite {
        register: String,
        value: ArtifactBits,
        policy: String,
    },
    MemoryLoad {
        address_space: String,
        address: ArtifactBits,
        value: ArtifactBits,
        ordering: Option<String>,
    },
    MemoryStore {
        address_space: String,
        address: ArtifactBits,
        value: ArtifactBits,
        ordering: Option<String>,
    },
    Choice {
        choice: SuppliedChoice,
        cached: bool,
    },
    Fault {
        name: String,
        trigger: String,
        class: String,
    },
    Fence {
        ordering: String,
        scope: String,
    },
    /// Extension point for typed events not yet in this vocabulary.
    Typed {
        name: String,
        inputs: Vec<NamedBits>,
        outputs: Vec<NamedBits>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleEvent {
    pub ordinal: u64,
    pub event: OracleEventKind,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "snake_case", tag = "kind")]
#[non_exhaustive]
pub enum OracleCompletion {
    Control {
        control: String,
        target: Option<ArtifactBits>,
    },
    Fault {
        name: String,
        trigger: String,
        class: String,
    },
    Boundary {
        boundary: String,
        detail: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleObservation {
    pub state_delta: OracleStateDelta,
    pub events: Vec<OracleEvent>,
    pub completion: OracleCompletion,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstructionContext {
    pub architecture: String,
    pub profile: String,
    /// Canonically sorted architecture-/decoder-specific context fields.
    pub context: Vec<ContextEntry>,
    pub address: u64,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleIdentity {
    pub name: String,
    pub version: String,
    pub model_revision: String,
}

/// Header-independent payload supplied by a differential runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleDisagreementPayload {
    pub case_id: String,
    pub instruction: InstructionContext,
    pub initial_state: InitialState,
    pub supplied_choices: Vec<SuppliedChoice>,
    pub environment: Vec<EnvironmentInput>,
    pub expected_oracle: OracleIdentity,
    pub actual_oracle: OracleIdentity,
    pub expected: OracleObservation,
    pub actual: OracleObservation,
}

/// Self-contained differential failure ready for regression or minimization.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OracleDisagreementArtifact {
    pub schema: String,
    pub version: SchemaVersion,
    pub core_canonical_wire_revision: u16,
    pub case_id: String,
    pub instruction: InstructionContext,
    pub initial_state: InitialState,
    /// Observation order is significant for scoped/fresh choices.
    pub supplied_choices: Vec<SuppliedChoice>,
    /// Canonically sorted external environment bindings.
    pub environment: Vec<EnvironmentInput>,
    pub expected_oracle: OracleIdentity,
    pub actual_oracle: OracleIdentity,
    pub expected: OracleObservation,
    pub actual: OracleObservation,
}

impl OracleDisagreementArtifact {
    /// Attach the current schema/wire header and admit a constructed payload.
    pub fn new(
        payload: OracleDisagreementPayload,
        limits: &ResourceLimits,
    ) -> Result<Self, OracleArtifactError> {
        let artifact = Self {
            schema: ORACLE_DISAGREEMENT_SCHEMA.to_owned(),
            version: ORACLE_DISAGREEMENT_VERSION,
            core_canonical_wire_revision: CORE_CANONICAL_WIRE_REVISION,
            case_id: payload.case_id,
            instruction: payload.instruction,
            initial_state: payload.initial_state,
            supplied_choices: payload.supplied_choices,
            environment: payload.environment,
            expected_oracle: payload.expected_oracle,
            actual_oracle: payload.actual_oracle,
            expected: payload.expected,
            actual: payload.actual,
        };
        artifact.validate(limits)?;
        Ok(artifact)
    }

    pub fn validate(&self, limits: &ResourceLimits) -> Result<(), OracleArtifactError> {
        validate_header(self)?;
        if self.instruction.bytes.is_empty() {
            return Err(OracleArtifactError::EmptyInstructionBytes);
        }
        limits.check(
            ResourceKind::InstructionBytes,
            self.instruction.bytes.len() as u64,
        )?;
        if self.expected_oracle == self.actual_oracle {
            return Err(OracleArtifactError::SameOracleIdentity);
        }
        if self.expected == self.actual {
            return Err(OracleArtifactError::NotADisagreement);
        }

        canonical_unique_by_key("instruction.context", &self.instruction.context, |entry| {
            entry.key.as_str()
        })?;
        canonical_unique_by_key(
            "initial_state.registers",
            &self.initial_state.registers,
            |entry| entry.name.as_str(),
        )?;
        canonical_unique_by_key("initial_state.flags", &self.initial_state.flags, |entry| {
            entry.name.as_str()
        })?;
        if !self
            .initial_state
            .memory
            .windows(2)
            .all(|pair| pair[0] < pair[1])
        {
            return Err(OracleArtifactError::NonCanonicalOrdering {
                field: "initial_state.memory",
            });
        }
        if let Some(pair) = self.initial_state.memory.windows(2).find(|pair| {
            pair[0].address_space == pair[1].address_space && pair[0].address == pair[1].address
        }) {
            return Err(OracleArtifactError::DuplicateKey {
                field: "initial_state.memory",
                key: format!(
                    "{}:{}:{:?}",
                    pair[0].address_space, pair[0].address.bits, pair[0].address.limbs
                ),
            });
        }
        canonical_unique_by_key("environment", &self.environment, |entry| {
            entry.name.as_str()
        })?;
        validate_event_ordinals("expected", &self.expected.events)?;
        validate_event_ordinals("actual", &self.actual.events)?;

        let mut admission = Admission::new(limits);
        admission.text("case_id", &self.case_id)?;
        admission.text("instruction.architecture", &self.instruction.architecture)?;
        admission.text("instruction.profile", &self.instruction.profile)?;
        for entry in &self.instruction.context {
            admission.text("instruction.context.key", &entry.key)?;
            admission.text("instruction.context.value", &entry.value)?;
        }
        admission.initial_state(&self.initial_state)?;
        for choice in &self.supplied_choices {
            admission.choice(choice)?;
        }
        for environment in &self.environment {
            admission.text("environment.name", &environment.name)?;
            admission.environment_value(&environment.value)?;
        }
        admission.oracle("expected_oracle", &self.expected_oracle)?;
        admission.oracle("actual_oracle", &self.actual_oracle)?;
        admission.observation("expected", &self.expected)?;
        admission.observation("actual", &self.actual)?;
        Ok(())
    }

    pub fn to_json(&self, limits: &ResourceLimits) -> Result<String, OracleArtifactError> {
        self.serialize(OracleArtifactFormat::Json, limits)
    }

    pub fn to_ron(&self, limits: &ResourceLimits) -> Result<String, OracleArtifactError> {
        self.serialize(OracleArtifactFormat::Ron, limits)
    }

    pub fn load_json(input: &str, limits: &ResourceLimits) -> Result<Self, OracleArtifactError> {
        load(input, OracleArtifactFormat::Json, limits)
    }

    pub fn load_ron(input: &str, limits: &ResourceLimits) -> Result<Self, OracleArtifactError> {
        load(input, OracleArtifactFormat::Ron, limits)
    }

    fn serialize(
        &self,
        format: OracleArtifactFormat,
        limits: &ResourceLimits,
    ) -> Result<String, OracleArtifactError> {
        self.validate(limits)?;
        let output = match format {
            OracleArtifactFormat::Json => {
                serde_json::to_string(self).map_err(|error| syntax(format, error))?
            }
            OracleArtifactFormat::Ron => {
                ron::to_string(self).map_err(|error| syntax(format, error))?
            }
        };
        limits.check(ResourceKind::InputBytes, output.len() as u64)?;
        Ok(output)
    }
}

pub(crate) struct Admission<'a> {
    limits: &'a ResourceLimits,
    string_bytes: u64,
    identifiers: u64,
    values: u64,
    limbs: u64,
    events: u64,
}

impl<'a> Admission<'a> {
    pub(crate) fn new(limits: &'a ResourceLimits) -> Self {
        Self {
            limits,
            string_bytes: 0,
            identifiers: 0,
            values: 0,
            limbs: 0,
            events: 0,
        }
    }

    fn add(
        counter: &mut u64,
        amount: u64,
        kind: ResourceKind,
        limits: &ResourceLimits,
    ) -> Result<(), OracleArtifactError> {
        *counter = checked_cost(kind, limits.limit(kind), [*counter, amount])?;
        Ok(())
    }

    pub(crate) fn text(
        &mut self,
        field: &'static str,
        value: &str,
    ) -> Result<(), OracleArtifactError> {
        if value.is_empty() {
            return Err(OracleArtifactError::EmptyField { field });
        }
        Self::add(
            &mut self.string_bytes,
            value.len() as u64,
            ResourceKind::StringBytes,
            self.limits,
        )?;
        Self::add(
            &mut self.identifiers,
            1,
            ResourceKind::Identifiers,
            self.limits,
        )
    }

    fn bits(
        &mut self,
        field: &'static str,
        value: &ArtifactBits,
    ) -> Result<(), OracleArtifactError> {
        validate_bits(field, value)?;
        Self::add(&mut self.values, 1, ResourceKind::IrValues, self.limits)?;
        Self::add(
            &mut self.limbs,
            value.limbs.len() as u64,
            ResourceKind::DependencyEdges,
            self.limits,
        )
    }

    fn named(&mut self, field: &'static str, value: &NamedBits) -> Result<(), OracleArtifactError> {
        self.text(field, &value.name)?;
        self.bits(field, &value.value)
    }

    fn memory(
        &mut self,
        field: &'static str,
        value: &MemoryBits,
    ) -> Result<(), OracleArtifactError> {
        self.text(field, &value.address_space)?;
        self.bits(field, &value.address)?;
        self.bits(field, &value.value)
    }

    pub(crate) fn initial_state(
        &mut self,
        state: &InitialState,
    ) -> Result<(), OracleArtifactError> {
        for register in &state.registers {
            self.named("initial_state.register", register)?;
        }
        for flag in &state.flags {
            self.named("initial_state.flag", flag)?;
        }
        for memory in &state.memory {
            self.memory("initial_state.memory", memory)?;
        }
        Ok(())
    }

    fn state_delta(&mut self, delta: &OracleStateDelta) -> Result<(), OracleArtifactError> {
        for register in &delta.registers {
            self.named("state_delta.register", register)?;
        }
        for flag in &delta.flags {
            self.named("state_delta.flag", flag)?;
        }
        for memory in &delta.memory {
            self.memory("state_delta.memory", memory)?;
        }
        Ok(())
    }

    pub(crate) fn choice(&mut self, choice: &SuppliedChoice) -> Result<(), OracleArtifactError> {
        self.text("choice.site", &choice.site)?;
        self.text("choice.kind", &choice.kind)?;
        self.text("choice.scope", &choice.scope)?;
        self.bits("choice.value", &choice.value)
    }

    pub(crate) fn environment_value(
        &mut self,
        value: &EnvironmentValue,
    ) -> Result<(), OracleArtifactError> {
        match value {
            EnvironmentValue::Bits(value) => self.bits("environment.bits", value),
            EnvironmentValue::Text(value) => self.text("environment.text", value),
            EnvironmentValue::Boolean(_) | EnvironmentValue::Unsigned(_) => Ok(()),
        }
    }

    pub(crate) fn oracle(
        &mut self,
        field: &'static str,
        oracle: &OracleIdentity,
    ) -> Result<(), OracleArtifactError> {
        self.text(field, &oracle.name)?;
        self.text(field, &oracle.version)?;
        self.text(field, &oracle.model_revision)
    }

    pub(crate) fn observation(
        &mut self,
        side: &'static str,
        observation: &OracleObservation,
    ) -> Result<(), OracleArtifactError> {
        self.state_delta(&observation.state_delta)?;
        for event in &observation.events {
            Self::add(&mut self.events, 1, ResourceKind::IrEvents, self.limits)?;
            self.event(side, &event.event)?;
        }
        self.completion(side, &observation.completion)
    }

    fn event(
        &mut self,
        field: &'static str,
        event: &OracleEventKind,
    ) -> Result<(), OracleArtifactError> {
        match event {
            OracleEventKind::RegisterRead { register, value } => {
                self.text(field, register)?;
                self.bits(field, value)
            }
            OracleEventKind::RegisterWrite {
                register,
                value,
                policy,
            } => {
                self.text(field, register)?;
                self.text(field, policy)?;
                self.bits(field, value)
            }
            OracleEventKind::MemoryLoad {
                address_space,
                address,
                value,
                ordering,
            }
            | OracleEventKind::MemoryStore {
                address_space,
                address,
                value,
                ordering,
            } => {
                self.text(field, address_space)?;
                if let Some(ordering) = ordering {
                    self.text(field, ordering)?;
                }
                self.bits(field, address)?;
                self.bits(field, value)
            }
            OracleEventKind::Choice { choice, .. } => self.choice(choice),
            OracleEventKind::Fault {
                name,
                trigger,
                class,
            } => {
                self.text(field, name)?;
                self.text(field, trigger)?;
                self.text(field, class)
            }
            OracleEventKind::Fence { ordering, scope } => {
                self.text(field, ordering)?;
                self.text(field, scope)
            }
            OracleEventKind::Typed {
                name,
                inputs,
                outputs,
            } => {
                self.text(field, name)?;
                for input in inputs {
                    self.named(field, input)?;
                }
                for output in outputs {
                    self.named(field, output)?;
                }
                Ok(())
            }
        }
    }

    fn completion(
        &mut self,
        field: &'static str,
        completion: &OracleCompletion,
    ) -> Result<(), OracleArtifactError> {
        match completion {
            OracleCompletion::Control { control, target } => {
                self.text(field, control)?;
                if let Some(target) = target {
                    self.bits(field, target)?;
                }
                Ok(())
            }
            OracleCompletion::Fault {
                name,
                trigger,
                class,
            } => {
                self.text(field, name)?;
                self.text(field, trigger)?;
                self.text(field, class)
            }
            OracleCompletion::Boundary { boundary, detail } => {
                self.text(field, boundary)?;
                self.text(field, detail)
            }
        }
    }
}

fn validate_bits(field: &'static str, value: &ArtifactBits) -> Result<(), OracleArtifactError> {
    if value.bits == 0 || value.bits > MAX_ARTIFACT_VALUE_BITS {
        return Err(OracleArtifactError::InvalidBitWidth {
            field,
            bits: value.bits,
        });
    }
    let expected = usize::from(value.bits.div_ceil(64));
    if value.limbs.len() != expected {
        return Err(OracleArtifactError::NonCanonicalLimbCount {
            field,
            bits: value.bits,
            expected,
            actual: value.limbs.len(),
        });
    }
    let used = value.bits % 64;
    if used != 0 {
        let high_mask = !((1_u64 << used) - 1);
        if value.limbs.last().is_some_and(|last| last & high_mask != 0) {
            return Err(OracleArtifactError::NonCanonicalHighBits {
                field,
                bits: value.bits,
            });
        }
    }
    Ok(())
}

pub(crate) fn canonical_unique_by_key<T>(
    field: &'static str,
    values: &[T],
    key: impl Fn(&T) -> &str,
) -> Result<(), OracleArtifactError> {
    for pair in values.windows(2) {
        match key(&pair[0]).cmp(key(&pair[1])) {
            std::cmp::Ordering::Less => {}
            std::cmp::Ordering::Equal => {
                return Err(OracleArtifactError::DuplicateKey {
                    field,
                    key: key(&pair[0]).to_owned(),
                });
            }
            std::cmp::Ordering::Greater => {
                return Err(OracleArtifactError::NonCanonicalOrdering { field });
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_event_ordinals(
    side: &'static str,
    events: &[OracleEvent],
) -> Result<(), OracleArtifactError> {
    for (index, event) in events.iter().enumerate() {
        if event.ordinal != index as u64 {
            return Err(OracleArtifactError::InvalidEventOrdinal {
                side,
                index,
                actual: event.ordinal,
            });
        }
    }
    Ok(())
}

fn validate_header(artifact: &OracleDisagreementArtifact) -> Result<(), OracleArtifactError> {
    if artifact.schema != ORACLE_DISAGREEMENT_SCHEMA {
        return Err(OracleArtifactError::WrongSchema {
            actual: artifact.schema.clone(),
        });
    }
    if artifact.version.major != ORACLE_DISAGREEMENT_VERSION.major {
        return Err(OracleArtifactError::IncompatibleMajor {
            actual: artifact.version.major,
            supported: ORACLE_DISAGREEMENT_VERSION.major,
        });
    }
    if artifact.version.minor > ORACLE_DISAGREEMENT_VERSION.minor {
        return Err(OracleArtifactError::UnsupportedMinor {
            actual: artifact.version.minor,
            supported: ORACLE_DISAGREEMENT_VERSION.minor,
        });
    }
    if artifact.core_canonical_wire_revision != CORE_CANONICAL_WIRE_REVISION {
        return Err(OracleArtifactError::WrongCoreCanonicalWireRevision {
            actual: artifact.core_canonical_wire_revision,
            expected: CORE_CANONICAL_WIRE_REVISION,
        });
    }
    Ok(())
}

#[derive(Deserialize)]
struct ArtifactHeader {
    schema: String,
    version: SchemaVersion,
    core_canonical_wire_revision: u16,
}

fn load(
    input: &str,
    format: OracleArtifactFormat,
    limits: &ResourceLimits,
) -> Result<OracleDisagreementArtifact, OracleArtifactError> {
    limits.check(ResourceKind::InputBytes, input.len() as u64)?;
    let header: ArtifactHeader = parse(input, format)?;
    if header.schema != ORACLE_DISAGREEMENT_SCHEMA {
        return Err(OracleArtifactError::WrongSchema {
            actual: header.schema,
        });
    }
    if header.version.major != ORACLE_DISAGREEMENT_VERSION.major {
        return Err(OracleArtifactError::IncompatibleMajor {
            actual: header.version.major,
            supported: ORACLE_DISAGREEMENT_VERSION.major,
        });
    }
    if header.version.minor > ORACLE_DISAGREEMENT_VERSION.minor {
        return Err(OracleArtifactError::UnsupportedMinor {
            actual: header.version.minor,
            supported: ORACLE_DISAGREEMENT_VERSION.minor,
        });
    }
    if header.core_canonical_wire_revision != CORE_CANONICAL_WIRE_REVISION {
        return Err(OracleArtifactError::WrongCoreCanonicalWireRevision {
            actual: header.core_canonical_wire_revision,
            expected: CORE_CANONICAL_WIRE_REVISION,
        });
    }
    let artifact: OracleDisagreementArtifact = parse(input, format)?;
    artifact.validate(limits)?;
    Ok(artifact)
}

fn parse<T: DeserializeOwned>(
    input: &str,
    format: OracleArtifactFormat,
) -> Result<T, OracleArtifactError> {
    match format {
        OracleArtifactFormat::Json => {
            serde_json::from_str(input).map_err(|error| syntax(format, error))
        }
        OracleArtifactFormat::Ron => ron::from_str(input).map_err(|error| syntax(format, error)),
    }
}

fn syntax(format: OracleArtifactFormat, error: impl fmt::Display) -> OracleArtifactError {
    OracleArtifactError::Syntax {
        format,
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(value: u64) -> ArtifactBits {
        ArtifactBits::from_u64(value, 64)
    }

    fn identity(name: &str, version: &str) -> OracleIdentity {
        OracleIdentity {
            name: name.to_owned(),
            version: version.to_owned(),
            model_revision: "model-2026-07".to_owned(),
        }
    }

    fn observation(value: u64) -> OracleObservation {
        let register = NamedBits {
            name: "rax".to_owned(),
            value: bits(value),
        };
        OracleObservation {
            state_delta: OracleStateDelta {
                registers: vec![register.clone()],
                ..OracleStateDelta::default()
            },
            events: vec![OracleEvent {
                ordinal: 0,
                event: OracleEventKind::RegisterWrite {
                    register: "rax".to_owned(),
                    value: register.value,
                    policy: "replace".to_owned(),
                },
            }],
            completion: OracleCompletion::Control {
                control: "fallthrough".to_owned(),
                target: Some(bits(0x1002)),
            },
        }
    }

    fn sample_artifact(limits: &ResourceLimits) -> OracleDisagreementArtifact {
        OracleDisagreementArtifact::new(
            OracleDisagreementPayload {
                case_id: "x86.add.edge-0001".to_owned(),
                instruction: InstructionContext {
                    architecture: "x86".to_owned(),
                    profile: "long64".to_owned(),
                    context: vec![
                        ContextEntry {
                            key: "features".to_owned(),
                            value: "base".to_owned(),
                        },
                        ContextEntry {
                            key: "mode".to_owned(),
                            value: "64".to_owned(),
                        },
                    ],
                    address: 0x1000,
                    bytes: vec![0x48, 0x01, 0xd8],
                },
                initial_state: InitialState {
                    registers: vec![
                        NamedBits {
                            name: "rax".to_owned(),
                            value: bits(1),
                        },
                        NamedBits {
                            name: "rbx".to_owned(),
                            value: bits(2),
                        },
                    ],
                    ..InitialState::default()
                },
                supplied_choices: vec![SuppliedChoice {
                    site: "undefined-af".to_owned(),
                    kind: "unspecified".to_owned(),
                    scope: "produced-value".to_owned(),
                    correlation: None,
                    value: ArtifactBits::from_u64(0, 1),
                }],
                environment: vec![EnvironmentInput {
                    name: "memory-model".to_owned(),
                    value: EnvironmentValue::Text("single-thread".to_owned()),
                }],
                expected_oracle: identity("independent-model", "1.4"),
                actual_oracle: identity("archsem", "0.1"),
                expected: observation(3),
                actual: observation(4),
            },
            limits,
        )
        .unwrap()
    }

    #[test]
    fn json_and_ron_round_trip_deterministically() {
        let limits = ResourceLimits::STANDARD;
        let artifact = sample_artifact(&limits);
        let json = artifact.to_json(&limits).unwrap();
        let ron = artifact.to_ron(&limits).unwrap();
        assert_eq!(
            OracleDisagreementArtifact::load_json(&json, &limits).unwrap(),
            artifact
        );
        assert_eq!(
            OracleDisagreementArtifact::load_ron(&ron, &limits).unwrap(),
            artifact
        );
        assert_eq!(artifact.to_json(&limits).unwrap(), json);
        assert!(json.contains("x86.add.edge-0001"));
        assert!(json.contains("independent-model"));
        assert!(json.contains("model-2026-07"));
    }

    #[test]
    fn malformed_and_noncanonical_payloads_fail_closed() {
        let limits = ResourceLimits::STANDARD;
        let mut artifact = sample_artifact(&limits);

        artifact.instruction.context.swap(0, 1);
        assert!(matches!(
            artifact.validate(&limits),
            Err(OracleArtifactError::NonCanonicalOrdering {
                field: "instruction.context"
            })
        ));

        let mut artifact = sample_artifact(&limits);
        artifact.expected.events[0].ordinal = 7;
        assert!(matches!(
            artifact.validate(&limits),
            Err(OracleArtifactError::InvalidEventOrdinal {
                side: "expected",
                ..
            })
        ));

        let mut artifact = sample_artifact(&limits);
        artifact.initial_state.registers[0].value = ArtifactBits {
            bits: 65,
            limbs: vec![0, 2],
        };
        assert!(matches!(
            artifact.validate(&limits),
            Err(OracleArtifactError::NonCanonicalHighBits { .. })
        ));

        let artifact = sample_artifact(&limits);
        let json = artifact.to_json(&limits).unwrap();
        let tiny = ResourceLimits {
            input_bytes: (json.len() - 1) as u64,
            ..limits
        };
        assert!(matches!(
            OracleDisagreementArtifact::load_json(&json, &tiny),
            Err(OracleArtifactError::LimitExceeded(_))
        ));
    }

    #[test]
    fn incompatible_headers_and_equal_results_are_rejected() {
        let limits = ResourceLimits::STANDARD;
        let artifact = sample_artifact(&limits);
        let json = artifact.to_json(&limits).unwrap();
        let newer = json.replace(
            &format!(
                "\"version\":{{\"major\":{},\"minor\":{}}}",
                ORACLE_DISAGREEMENT_VERSION.major, ORACLE_DISAGREEMENT_VERSION.minor
            ),
            "\"version\":{\"major\":2,\"minor\":0}",
        );
        assert!(matches!(
            OracleDisagreementArtifact::load_json(&newer, &limits),
            Err(OracleArtifactError::IncompatibleMajor { .. })
        ));

        let mut equal = sample_artifact(&limits);
        equal.actual = equal.expected.clone();
        assert!(matches!(
            equal.validate(&limits),
            Err(OracleArtifactError::NotADisagreement)
        ));
    }
}
