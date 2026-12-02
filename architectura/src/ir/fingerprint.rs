//! Versioned canonical encodings and dual fingerprints for neutral fragments
//! and functions.
//!
//! A semantic-definition encoding retains the complete value/effect/control
//! graph and provenance-DAG topology while projecting instruction roots down to
//! their semantic-program identity.  It deliberately omits addresses, bytes,
//! decode/execution identities, observations, mnemonics, and annotations.  A
//! lift-instance encoding retains the full fragment and is prefixed by a
//! mandatory [`LiftInstanceKey`] whose explicit fields prevent an absent
//! decoder option or code epoch from being confused with forgotten metadata.
//!
//! Direct control-target and link addresses have a typed role and are redacted
//! to their shape in definition encodings. Relocatable PC-derived constants
//! retain their PC basis and signed displacement while the concrete base/value
//! is redacted from the definition projection. Non-relocatable PC arithmetic
//! remains typed but concrete. Generic constants are never inferred to be
//! addresses. Instance encodings retain every concrete value.

use std::collections::BTreeMap;
use std::fmt;

use architectura_core::{
    CanonicalEncode, CanonicalEncoder as CoreCanonicalEncoder, CanonicalError, ControlDestination,
    ControlGuard, ControlLinkValue, ControlTarget, ControlTransferInner, DecodeContextFingerprint,
    DecodeTransitionIntent, PcDerivedConstantOrigin, ProgramCounterBase,
    ProgramCounterDependencies, SemanticProgramIdentity, SemanticSite, SuccessorDecodeContext,
    CORE_CANONICAL_WIRE_REVISION,
};
use sha2::{Digest, Sha256};

use crate::ir::{
    ArchitectureIdentity, AssumptionValue, BundleMemberId, ControlObservation,
    DecodeContextIdentity, ExecutionObservation, ExternalOriginIdentity, Fragment, FrontierTarget,
    IncompleteFrontier, IncompletenessRecord, InstructionOrigin, LiftingContextIdentity,
    MemoryObservation, Node, ObservationAssumption, ObservationBinding, ObservationBindingRole,
    ObservationBindingSite, ObservationBindingSource, ObservationCompleteness,
    ObservationFactField, ObservationSet, ObservationTimestamp, ObservedBitVector, OriginNodeKind,
    OriginOptional, StateValueObservation, ValueId,
};

/// Stable wire-schema name for fragment canonical encodings.
pub const FRAGMENT_FINGERPRINT_SCHEMA_NAME: &str = "archsem.neutral-fragment-fingerprint";

/// Wire schema understood by this build.
pub const FRAGMENT_FINGERPRINT_SCHEMA_VERSION: FragmentFingerprintSchemaVersion =
    FragmentFingerprintSchemaVersion { major: 2, minor: 5 };

/// Stable wire-schema name for whole-function canonical encodings.
pub const FUNCTION_FINGERPRINT_SCHEMA_NAME: &str = "archsem.neutral-function-fingerprint";

/// Whole-function wire schema understood by this build.
pub const FUNCTION_FINGERPRINT_SCHEMA_VERSION: FragmentFingerprintSchemaVersion =
    FragmentFingerprintSchemaVersion { major: 2, minor: 5 };

/// Revision of the explicit, serde-independent core semantic wire embedded by
/// canonical fragment/function schema major 2.
pub const CORE_SEMANTIC_WIRE_REVISION: u16 = CORE_CANONICAL_WIRE_REVISION;

/// Explicit canonical-encoding schema version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FragmentFingerprintSchemaVersion {
    pub major: u16,
    pub minor: u16,
}

/// Digest algorithm fixed by schema major 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FingerprintAlgorithm {
    Sha256,
}

/// Finite admission policy for canonical encodings and instance metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FingerprintLimits {
    pub max_canonical_bytes: usize,
    pub max_exact_bytes: usize,
    pub max_function_fragments: usize,
    pub max_decoder_options: usize,
    pub max_decoder_option_key_bytes: usize,
    pub max_decoder_option_value_bytes: usize,
    pub max_identity_bytes: usize,
}

impl FingerprintLimits {
    pub const STANDARD: Self = Self {
        max_canonical_bytes: 64 * 1024 * 1024,
        max_exact_bytes: 64 * 1024,
        max_function_fragments: 1_000_000,
        max_decoder_options: 1_024,
        max_decoder_option_key_bytes: 4_096,
        max_decoder_option_value_bytes: 1024 * 1024,
        max_identity_bytes: 1024 * 1024,
    };

    pub const fn validate(self) -> Result<(), FingerprintError> {
        if self.max_canonical_bytes == 0
            || self.max_exact_bytes == 0
            || self.max_function_fragments == 0
            || self.max_decoder_options == 0
            || self.max_decoder_option_key_bytes == 0
            || self.max_decoder_option_value_bytes == 0
            || self.max_identity_bytes == 0
        {
            Err(FingerprintError::InvalidLimits)
        } else {
            Ok(())
        }
    }
}

/// Stable location of one instruction fragment in a whole-function artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FunctionFragmentSite {
    pub block: crate::ir::BlockId,
    pub fragment: usize,
}

/// Explicit per-fragment instance identities for a whole function.
///
/// A single [`LiftInstanceKey`] cannot describe a function containing many
/// instructions. This map requires one key for every fragment and no extras;
/// its deterministic site order is part of the function instance encoding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunctionInstanceKey {
    fragments: BTreeMap<FunctionFragmentSite, LiftInstanceKey>,
}

impl FunctionInstanceKey {
    pub fn try_from_entries(
        entries: impl IntoIterator<Item = (FunctionFragmentSite, LiftInstanceKey)>,
        limits: FingerprintLimits,
    ) -> Result<Self, FingerprintError> {
        limits.validate()?;
        let mut fragments = BTreeMap::new();
        for (site, key) in entries {
            key.validate(limits)?;
            if fragments.insert(site, key).is_some() {
                return Err(FingerprintError::DuplicateFunctionFragment(site));
            }
            if fragments.len() > limits.max_function_fragments {
                return Err(FingerprintError::FieldTooLarge {
                    field: "function fragment count",
                    actual: fragments.len(),
                    limit: limits.max_function_fragments,
                });
            }
        }
        Ok(Self { fragments })
    }

    pub fn get(&self, site: FunctionFragmentSite) -> Option<&LiftInstanceKey> {
        self.fragments.get(&site)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (FunctionFragmentSite, &LiftInstanceKey)> {
        self.fragments.iter().map(|(site, key)| (*site, key))
    }

    pub fn len(&self) -> usize {
        self.fragments.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fragments.is_empty()
    }

    fn validate(&self, limits: FingerprintLimits) -> Result<(), FingerprintError> {
        limits.validate()?;
        if self.fragments.len() > limits.max_function_fragments {
            return Err(FingerprintError::FieldTooLarge {
                field: "function fragment count",
                actual: self.fragments.len(),
                limit: limits.max_function_fragments,
            });
        }
        for key in self.fragments.values() {
            key.validate(limits)?;
        }
        Ok(())
    }
}

impl Default for FingerprintLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// A field for which omission is itself part of the lift-instance identity.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExplicitInstanceField<T> {
    Absent,
    Present(T),
}

/// Deterministically ordered decoder configuration.  Empty-present and absent
/// remain distinct states.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecoderOptionSet {
    entries: BTreeMap<String, Vec<u8>>,
}

impl DecoderOptionSet {
    pub fn try_from_entries(
        entries: impl IntoIterator<Item = (String, Vec<u8>)>,
        limits: FingerprintLimits,
    ) -> Result<Self, FingerprintError> {
        limits.validate()?;
        let mut ordered = BTreeMap::new();
        for (key, value) in entries {
            if key.is_empty() {
                return Err(FingerprintError::EmptyField("decoder option key"));
            }
            if key.len() > limits.max_decoder_option_key_bytes {
                return Err(FingerprintError::FieldTooLarge {
                    field: "decoder option key",
                    actual: key.len(),
                    limit: limits.max_decoder_option_key_bytes,
                });
            }
            if value.len() > limits.max_decoder_option_value_bytes {
                return Err(FingerprintError::FieldTooLarge {
                    field: "decoder option value",
                    actual: value.len(),
                    limit: limits.max_decoder_option_value_bytes,
                });
            }
            if ordered.insert(key.clone(), value).is_some() {
                return Err(FingerprintError::DuplicateDecoderOption(key));
            }
            if ordered.len() > limits.max_decoder_options {
                return Err(FingerprintError::FieldTooLarge {
                    field: "decoder option count",
                    actual: ordered.len(),
                    limit: limits.max_decoder_options,
                });
            }
        }
        Ok(Self { entries: ordered })
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &[u8])> {
        self.entries
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_slice()))
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn validate(&self, limits: FingerprintLimits) -> Result<(), FingerprintError> {
        if self.entries.len() > limits.max_decoder_options {
            return Err(FingerprintError::FieldTooLarge {
                field: "decoder option count",
                actual: self.entries.len(),
                limit: limits.max_decoder_options,
            });
        }
        for (key, value) in &self.entries {
            if key.is_empty() {
                return Err(FingerprintError::EmptyField("decoder option key"));
            }
            if key.len() > limits.max_decoder_option_key_bytes {
                return Err(FingerprintError::FieldTooLarge {
                    field: "decoder option key",
                    actual: key.len(),
                    limit: limits.max_decoder_option_key_bytes,
                });
            }
            if value.len() > limits.max_decoder_option_value_bytes {
                return Err(FingerprintError::FieldTooLarge {
                    field: "decoder option value",
                    actual: value.len(),
                    limit: limits.max_decoder_option_value_bytes,
                });
            }
        }
        Ok(())
    }
}

/// Specification family/revision used to interpret one lift.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpecificationRevision {
    name: String,
    revision: u32,
}

impl SpecificationRevision {
    pub fn try_new(
        name: impl Into<String>,
        revision: u32,
        limits: FingerprintLimits,
    ) -> Result<Self, FingerprintError> {
        limits.validate()?;
        let name = name.into();
        if name.is_empty() {
            return Err(FingerprintError::EmptyField("specification name"));
        }
        if name.len() > limits.max_identity_bytes {
            return Err(FingerprintError::FieldTooLarge {
                field: "specification name",
                actual: name.len(),
                limit: limits.max_identity_bytes,
            });
        }
        Ok(Self { name, revision })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub const fn revision(&self) -> u32 {
        self.revision
    }
}

/// Mandatory external identity for a concrete lift instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiftInstanceKey {
    specification: SpecificationRevision,
    architecture: ArchitectureIdentity,
    decode_context: DecodeContextIdentity,
    exact_bytes: Vec<u8>,
    address: u64,
    decoder_options: ExplicitInstanceField<DecoderOptionSet>,
    code_epoch: ExplicitInstanceField<ExternalOriginIdentity>,
    semantics: ExplicitInstanceField<SemanticProgramIdentity>,
}

impl LiftInstanceKey {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        specification: SpecificationRevision,
        architecture: ArchitectureIdentity,
        decode_context: DecodeContextIdentity,
        exact_bytes: Vec<u8>,
        address: u64,
        decoder_options: ExplicitInstanceField<DecoderOptionSet>,
        code_epoch: ExplicitInstanceField<ExternalOriginIdentity>,
        semantics: ExplicitInstanceField<SemanticProgramIdentity>,
        limits: FingerprintLimits,
    ) -> Result<Self, FingerprintError> {
        limits.validate()?;
        if exact_bytes.is_empty() {
            return Err(FingerprintError::EmptyField("exact instruction bytes"));
        }
        if exact_bytes.len() > limits.max_exact_bytes {
            return Err(FingerprintError::FieldTooLarge {
                field: "exact instruction bytes",
                actual: exact_bytes.len(),
                limit: limits.max_exact_bytes,
            });
        }
        validate_architecture_identity(&architecture, &decode_context)?;
        validate_external_identity_limit(&code_epoch, limits)?;
        if let ExplicitInstanceField::Present(semantics) = &semantics
            && semantics.name().len() > limits.max_identity_bytes
        {
            return Err(FingerprintError::FieldTooLarge {
                field: "semantic program name",
                actual: semantics.name().len(),
                limit: limits.max_identity_bytes,
            });
        }
        Ok(Self {
            specification,
            architecture,
            decode_context,
            exact_bytes,
            address,
            decoder_options,
            code_epoch,
            semantics,
        })
    }

    pub const fn specification(&self) -> &SpecificationRevision {
        &self.specification
    }
    pub const fn architecture(&self) -> &ArchitectureIdentity {
        &self.architecture
    }
    pub const fn decode_context(&self) -> &DecodeContextIdentity {
        &self.decode_context
    }
    pub fn exact_bytes(&self) -> &[u8] {
        &self.exact_bytes
    }
    pub const fn address(&self) -> u64 {
        self.address
    }
    pub const fn decoder_options(&self) -> &ExplicitInstanceField<DecoderOptionSet> {
        &self.decoder_options
    }
    pub const fn code_epoch(&self) -> &ExplicitInstanceField<ExternalOriginIdentity> {
        &self.code_epoch
    }
    pub const fn semantics(&self) -> &ExplicitInstanceField<SemanticProgramIdentity> {
        &self.semantics
    }

    fn validate(&self, limits: FingerprintLimits) -> Result<(), FingerprintError> {
        limits.validate()?;
        if self.specification.name.is_empty() {
            return Err(FingerprintError::EmptyField("specification name"));
        }
        if self.specification.name.len() > limits.max_identity_bytes {
            return Err(FingerprintError::FieldTooLarge {
                field: "specification name",
                actual: self.specification.name.len(),
                limit: limits.max_identity_bytes,
            });
        }
        if self.exact_bytes.is_empty() {
            return Err(FingerprintError::EmptyField("exact instruction bytes"));
        }
        if self.exact_bytes.len() > limits.max_exact_bytes {
            return Err(FingerprintError::FieldTooLarge {
                field: "exact instruction bytes",
                actual: self.exact_bytes.len(),
                limit: limits.max_exact_bytes,
            });
        }
        validate_architecture_identity(&self.architecture, &self.decode_context)?;
        if let ExplicitInstanceField::Present(options) = &self.decoder_options {
            options.validate(limits)?;
        }
        validate_external_identity_limit(&self.code_epoch, limits)?;
        if let ExplicitInstanceField::Present(semantics) = &self.semantics {
            if semantics.name().is_empty() {
                return Err(FingerprintError::EmptyField("semantic program name"));
            }
            if semantics.name().len() > limits.max_identity_bytes {
                return Err(FingerprintError::FieldTooLarge {
                    field: "semantic program name",
                    actual: semantics.name().len(),
                    limit: limits.max_identity_bytes,
                });
            }
        }
        Ok(())
    }
}

/// Resource-bounded canonical bytes.  The bytes are suitable for persistence
/// and golden fixtures; consumers need not reproduce an in-memory Rust layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalFragmentEncoding(Vec<u8>);

impl CanonicalFragmentEncoding {
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}

/// Resource-bounded canonical bytes for a validated whole function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalFunctionEncoding(Vec<u8>);

impl CanonicalFunctionEncoding {
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}

macro_rules! fingerprint_type {
    ($name:ident) => {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name([u8; 32]);

        impl $name {
            pub const fn algorithm() -> FingerprintAlgorithm {
                FingerprintAlgorithm::Sha256
            }

            pub const fn as_bytes(&self) -> &[u8; 32] {
                &self.0
            }

            pub fn to_hex(self) -> String {
                let mut result = String::with_capacity(64);
                for byte in self.0 {
                    use fmt::Write as _;
                    write!(&mut result, "{byte:02x}").expect("writing to String cannot fail");
                }
                result
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter
                    .debug_tuple(stringify!($name))
                    .field(&self.to_hex())
                    .finish()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(&self.to_hex())
            }
        }
    };
}

fingerprint_type!(SemanticDefinitionFingerprint);
fingerprint_type!(LiftInstanceFingerprint);
fingerprint_type!(FunctionSemanticDefinitionFingerprint);
fingerprint_type!(FunctionLiftInstanceFingerprint);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentFingerprints {
    pub definition: SemanticDefinitionFingerprint,
    pub instance: LiftInstanceFingerprint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionFingerprints {
    pub definition: FunctionSemanticDefinitionFingerprint,
    pub instance: FunctionLiftInstanceFingerprint,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum FingerprintError {
    InvalidLimits,
    EmptyField(&'static str),
    FieldTooLarge {
        field: &'static str,
        actual: usize,
        limit: usize,
    },
    DuplicateDecoderOption(String),
    DuplicateFunctionFragment(FunctionFragmentSite),
    MissingFunctionFragment(FunctionFragmentSite),
    UnexpectedFunctionFragment(FunctionFragmentSite),
    ArchitectureMismatch {
        declared: u16,
        context: u16,
    },
    InstanceMismatch {
        field: &'static str,
    },
    UnsupportedVariant(&'static str),
    CanonicalEncodingLimit {
        attempted: usize,
        limit: usize,
    },
    LengthOverflow(usize),
    InvalidFunction(Box<crate::ir::FunctionError>),
    InvalidFragment(Box<crate::ir::ValidationError>),
    CoreCanonical(CanonicalError),
}

impl fmt::Display for FingerprintError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits => formatter.write_str("invalid fingerprint resource limits"),
            Self::EmptyField(field) => write!(formatter, "fingerprint field {field} is empty"),
            Self::FieldTooLarge {
                field,
                actual,
                limit,
            } => write!(
                formatter,
                "fingerprint field {field} uses {actual} bytes/items, limit is {limit}"
            ),
            Self::DuplicateDecoderOption(key) => {
                write!(formatter, "duplicate decoder option {key:?}")
            }
            Self::DuplicateFunctionFragment(site) => {
                write!(
                    formatter,
                    "duplicate function fragment instance key at {site:?}"
                )
            }
            Self::MissingFunctionFragment(site) => {
                write!(
                    formatter,
                    "missing function fragment instance key at {site:?}"
                )
            }
            Self::UnexpectedFunctionFragment(site) => {
                write!(
                    formatter,
                    "unexpected function fragment instance key at {site:?}"
                )
            }
            Self::ArchitectureMismatch { declared, context } => write!(
                formatter,
                "declared architecture {declared} does not match decode context {context}"
            ),
            Self::InstanceMismatch { field } => {
                write!(
                    formatter,
                    "fragment provenance conflicts with instance field {field}"
                )
            }
            Self::UnsupportedVariant(kind) => {
                write!(formatter, "schema does not support {kind} variant")
            }
            Self::CanonicalEncodingLimit { attempted, limit } => write!(
                formatter,
                "canonical encoding would use {attempted} bytes, limit is {limit}"
            ),
            Self::LengthOverflow(value) => {
                write!(
                    formatter,
                    "canonical sequence length {value} does not fit u64"
                )
            }
            Self::InvalidFunction(error) => write!(formatter, "invalid function artifact: {error}"),
            Self::InvalidFragment(error) => write!(formatter, "invalid fragment artifact: {error}"),
            Self::CoreCanonical(error) => {
                write!(formatter, "core wire encoding failed: {error}")
            }
        }
    }
}

impl std::error::Error for FingerprintError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CoreCanonical(error) => Some(error),
            Self::InvalidFunction(error) => Some(error.as_ref()),
            Self::InvalidFragment(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<CanonicalError> for FingerprintError {
    fn from(value: CanonicalError) -> Self {
        Self::CoreCanonical(value)
    }
}

impl Fragment {
    pub fn canonical_definition_encoding(
        &self,
        limits: FingerprintLimits,
    ) -> Result<CanonicalFragmentEncoding, FingerprintError> {
        self.validate()
            .map_err(|error| FingerprintError::InvalidFragment(Box::new(error)))?;
        let mut encoder = CanonicalEncoder::new(limits)?;
        encoder.header("semantic-definition")?;
        encode_fragment(
            &mut encoder,
            self,
            ProvenanceMode::Definition,
            GroupIdentityEncoding::Redacted,
        )?;
        Ok(CanonicalFragmentEncoding(encoder.finish()))
    }

    pub fn semantic_definition_fingerprint(
        &self,
        limits: FingerprintLimits,
    ) -> Result<SemanticDefinitionFingerprint, FingerprintError> {
        let encoding = self.canonical_definition_encoding(limits)?;
        Ok(SemanticDefinitionFingerprint(digest(encoding.as_bytes())))
    }

    pub fn canonical_instance_encoding(
        &self,
        key: &LiftInstanceKey,
        limits: FingerprintLimits,
    ) -> Result<CanonicalFragmentEncoding, FingerprintError> {
        self.validate()
            .map_err(|error| FingerprintError::InvalidFragment(Box::new(error)))?;
        key.validate(limits)?;
        validate_fragment_instance(self, key)?;
        let mut encoder = CanonicalEncoder::new(limits)?;
        encoder.header("lift-instance")?;
        encode_instance_key(&mut encoder, key)?;
        encode_fragment(
            &mut encoder,
            self,
            ProvenanceMode::Instance,
            GroupIdentityEncoding::Exact,
        )?;
        Ok(CanonicalFragmentEncoding(encoder.finish()))
    }

    pub fn lift_instance_fingerprint(
        &self,
        key: &LiftInstanceKey,
        limits: FingerprintLimits,
    ) -> Result<LiftInstanceFingerprint, FingerprintError> {
        let encoding = self.canonical_instance_encoding(key, limits)?;
        Ok(LiftInstanceFingerprint(digest(encoding.as_bytes())))
    }

    pub fn dual_fingerprints(
        &self,
        key: &LiftInstanceKey,
        limits: FingerprintLimits,
    ) -> Result<FragmentFingerprints, FingerprintError> {
        Ok(FragmentFingerprints {
            definition: self.semantic_definition_fingerprint(limits)?,
            instance: self.lift_instance_fingerprint(key, limits)?,
        })
    }
}

impl crate::ir::Function {
    /// Encode the validated function while redacting instruction-instance
    /// addresses, bytes, observations, and dynamic origin identities.
    pub fn canonical_definition_encoding(
        &self,
        limits: FingerprintLimits,
    ) -> Result<CanonicalFunctionEncoding, FingerprintError> {
        self.validate()
            .map_err(|error| FingerprintError::InvalidFunction(Box::new(error)))?;
        let mut encoder = CanonicalEncoder::new(limits)?;
        encoder.function_header("semantic-definition")?;
        encode_function(&mut encoder, self, ProvenanceMode::Definition)?;
        Ok(CanonicalFunctionEncoding(encoder.finish()))
    }

    pub fn semantic_definition_fingerprint(
        &self,
        limits: FingerprintLimits,
    ) -> Result<FunctionSemanticDefinitionFingerprint, FingerprintError> {
        let encoding = self.canonical_definition_encoding(limits)?;
        Ok(FunctionSemanticDefinitionFingerprint(digest(
            encoding.as_bytes(),
        )))
    }

    /// Encode a validated whole-function lift instance. The key must name every
    /// fragment exactly once and must agree with retained fragment provenance.
    pub fn canonical_instance_encoding(
        &self,
        key: &FunctionInstanceKey,
        limits: FingerprintLimits,
    ) -> Result<CanonicalFunctionEncoding, FingerprintError> {
        self.validate()
            .map_err(|error| FingerprintError::InvalidFunction(Box::new(error)))?;
        key.validate(limits)?;
        validate_function_instance(self, key)?;
        let mut encoder = CanonicalEncoder::new(limits)?;
        encoder.function_header("lift-instance")?;
        encode_function_instance_key(&mut encoder, key)?;
        encode_function(&mut encoder, self, ProvenanceMode::Instance)?;
        Ok(CanonicalFunctionEncoding(encoder.finish()))
    }

    pub fn lift_instance_fingerprint(
        &self,
        key: &FunctionInstanceKey,
        limits: FingerprintLimits,
    ) -> Result<FunctionLiftInstanceFingerprint, FingerprintError> {
        let encoding = self.canonical_instance_encoding(key, limits)?;
        Ok(FunctionLiftInstanceFingerprint(digest(encoding.as_bytes())))
    }

    pub fn dual_fingerprints(
        &self,
        key: &FunctionInstanceKey,
        limits: FingerprintLimits,
    ) -> Result<FunctionFingerprints, FingerprintError> {
        Ok(FunctionFingerprints {
            definition: self.semantic_definition_fingerprint(limits)?,
            instance: self.lift_instance_fingerprint(key, limits)?,
        })
    }
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

struct CanonicalEncoder {
    bytes: Vec<u8>,
    limit: usize,
}

impl CanonicalEncoder {
    fn new(limits: FingerprintLimits) -> Result<Self, FingerprintError> {
        limits.validate()?;
        Ok(Self {
            bytes: Vec::new(),
            limit: limits.max_canonical_bytes,
        })
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }

    fn reserve(&self, additional: usize) -> Result<(), FingerprintError> {
        let attempted = self.bytes.len().checked_add(additional).ok_or(
            FingerprintError::CanonicalEncodingLimit {
                attempted: usize::MAX,
                limit: self.limit,
            },
        )?;
        if attempted > self.limit {
            Err(FingerprintError::CanonicalEncodingLimit {
                attempted,
                limit: self.limit,
            })
        } else {
            Ok(())
        }
    }

    fn raw(&mut self, bytes: &[u8]) -> Result<(), FingerprintError> {
        self.reserve(bytes.len())?;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    fn u8(&mut self, value: u8) -> Result<(), FingerprintError> {
        self.raw(&[value])
    }
    fn bool(&mut self, value: bool) -> Result<(), FingerprintError> {
        self.u8(u8::from(value))
    }
    fn u16(&mut self, value: u16) -> Result<(), FingerprintError> {
        self.raw(&value.to_le_bytes())
    }
    fn u32(&mut self, value: u32) -> Result<(), FingerprintError> {
        self.raw(&value.to_le_bytes())
    }
    fn u64(&mut self, value: u64) -> Result<(), FingerprintError> {
        self.raw(&value.to_le_bytes())
    }
    fn i64(&mut self, value: i64) -> Result<(), FingerprintError> {
        self.raw(&value.to_le_bytes())
    }
    fn u128(&mut self, value: u128) -> Result<(), FingerprintError> {
        self.raw(&value.to_le_bytes())
    }
    fn usize(&mut self, value: usize) -> Result<(), FingerprintError> {
        self.u64(u64::try_from(value).map_err(|_| FingerprintError::LengthOverflow(value))?)
    }
    fn bytes(&mut self, bytes: &[u8]) -> Result<(), FingerprintError> {
        self.usize(bytes.len())?;
        self.raw(bytes)
    }
    fn string(&mut self, value: &str) -> Result<(), FingerprintError> {
        self.bytes(value.as_bytes())
    }
    fn tag(&mut self, value: &str) -> Result<(), FingerprintError> {
        self.string(value)
    }
    fn option<T>(
        &mut self,
        value: Option<&T>,
        encode: impl FnOnce(&mut Self, &T) -> Result<(), FingerprintError>,
    ) -> Result<(), FingerprintError> {
        match value {
            None => self.u8(0),
            Some(value) => {
                self.u8(1)?;
                encode(self, value)
            }
        }
    }
    fn origin_optional<T>(
        &mut self,
        value: &OriginOptional<T>,
        encode: impl FnOnce(&mut Self, &T) -> Result<(), FingerprintError>,
    ) -> Result<(), FingerprintError> {
        match value {
            OriginOptional::Unknown => self.u8(0),
            OriginOptional::None => self.u8(1),
            OriginOptional::Known(value) => {
                self.u8(2)?;
                encode(self, value)
            }
        }
    }
    fn core<T: CanonicalEncode + ?Sized>(&mut self, value: &T) -> Result<(), FingerprintError> {
        self.reserve(std::mem::size_of::<u64>())?;
        let remaining = self
            .limit
            .saturating_sub(self.bytes.len())
            .saturating_sub(std::mem::size_of::<u64>());
        let mut core = CoreCanonicalEncoder::new(remaining).map_err(FingerprintError::from)?;
        if let Err(error) = value.encode_canonical(&mut core) {
            if let CanonicalError::LimitExceeded { attempted, .. } = error {
                return Err(FingerprintError::CanonicalEncodingLimit {
                    attempted: self.bytes.len().saturating_add(8).saturating_add(attempted),
                    limit: self.limit,
                });
            }
            return Err(FingerprintError::CoreCanonical(error));
        }
        self.bytes(core.as_bytes())
    }

    fn header(&mut self, domain: &str) -> Result<(), FingerprintError> {
        self.header_with_schema(
            FRAGMENT_FINGERPRINT_SCHEMA_NAME,
            FRAGMENT_FINGERPRINT_SCHEMA_VERSION,
            domain,
        )
    }

    fn function_header(&mut self, domain: &str) -> Result<(), FingerprintError> {
        self.header_with_schema(
            FUNCTION_FINGERPRINT_SCHEMA_NAME,
            FUNCTION_FINGERPRINT_SCHEMA_VERSION,
            domain,
        )
    }

    fn header_with_schema(
        &mut self,
        schema_name: &str,
        version: FragmentFingerprintSchemaVersion,
        domain: &str,
    ) -> Result<(), FingerprintError> {
        self.raw(b"ARCHSEM\0CANONICAL\0")?;
        self.string(schema_name)?;
        self.u16(version.major)?;
        self.u16(version.minor)?;
        self.u16(CORE_SEMANTIC_WIRE_REVISION)?;
        self.tag("sha256")?;
        self.tag(domain)
    }
}

#[derive(Clone, Copy)]
enum ProvenanceMode {
    Definition,
    Instance,
}

/// Projection of a function-local instruction-execution group identity.
///
/// A standalone fragment has no surrounding artifact in which to preserve an
/// equality relation, so its definition projection retains only presence and
/// role. Whole-function definitions instead assign dense ordinals in canonical
/// fragment order. Instance projections retain the concrete function-local ID.
#[derive(Clone, Copy)]
enum GroupIdentityEncoding {
    Redacted,
    DenseOrdinal(u64),
    Exact,
}

fn encode_function_instance_key(
    encoder: &mut CanonicalEncoder,
    key: &FunctionInstanceKey,
) -> Result<(), FingerprintError> {
    encoder.tag("function-instance-key")?;
    encoder.usize(key.fragments.len())?;
    for (site, fragment_key) in &key.fragments {
        encode_function_fragment_site(encoder, *site)?;
        encode_instance_key(encoder, fragment_key)?;
    }
    Ok(())
}

fn validate_function_instance(
    function: &crate::ir::Function,
    key: &FunctionInstanceKey,
) -> Result<(), FingerprintError> {
    for (&block, body) in function.blocks() {
        for (fragment, value) in body.fragments.iter().enumerate() {
            let site = FunctionFragmentSite { block, fragment };
            let fragment_key = key
                .get(site)
                .ok_or(FingerprintError::MissingFunctionFragment(site))?;
            validate_fragment_instance(value, fragment_key)?;
        }
    }
    for site in key.fragments.keys().copied() {
        let present = function
            .block(site.block)
            .and_then(|block| block.fragments.get(site.fragment))
            .is_some();
        if !present {
            return Err(FingerprintError::UnexpectedFunctionFragment(site));
        }
    }
    Ok(())
}

fn encode_function(
    encoder: &mut CanonicalEncoder,
    function: &crate::ir::Function,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    encoder.tag("function")?;
    encode_block_id(encoder, function.entry())?;
    encoder.tag(match function.completion() {
        crate::ir::Completion::Incomplete => "incomplete",
        crate::ir::Completion::Complete => "complete",
    })?;
    encode_incompleteness(encoder, function.incompleteness.as_ref(), mode)?;
    // A diagnostic frontier block with a construction-only `Unreachable`
    // terminator must never collide with an otherwise identical function that
    // intentionally models architectural unreachability. Keep the established
    // encoding byte-for-byte stable when no provisional blocks are present.
    if !function.provisional_blocks.is_empty() {
        encoder.tag("provisional-blocks")?;
        encoder.usize(function.provisional_blocks.len())?;
        for &block in &function.provisional_blocks {
            encode_block_id(encoder, block)?;
        }
    }

    let mut definition_group_ordinals = BTreeMap::new();
    encoder.usize(function.blocks().len())?;
    for (&id, block) in function.blocks() {
        encoder.tag("block")?;
        encode_block_id(encoder, id)?;
        if matches!(mode, ProvenanceMode::Instance) {
            encoder.u64(block.start_address)?;
        } else {
            encoder.tag("source-address-redacted")?;
        }
        encoder.option(block.mode.as_ref(), |encoder, mode| encoder.core(mode))?;
        encoder.usize(block.fragments.len())?;
        for fragment in &block.fragments {
            let group_identity = match mode {
                ProvenanceMode::Instance => GroupIdentityEncoding::Exact,
                ProvenanceMode::Definition => {
                    let ordinal = if let Some(group) = fragment.instruction_execution_group() {
                        if let Some(ordinal) = definition_group_ordinals.get(&group.id()) {
                            *ordinal
                        } else {
                            let ordinal =
                                u64::try_from(definition_group_ordinals.len()).map_err(|_| {
                                    FingerprintError::LengthOverflow(
                                        definition_group_ordinals.len(),
                                    )
                                })?;
                            definition_group_ordinals.insert(group.id(), ordinal);
                            ordinal
                        }
                    } else {
                        // The identity projection is ignored when the optional
                        // group field is absent.
                        0
                    };
                    GroupIdentityEncoding::DenseOrdinal(ordinal)
                }
            };
            encode_fragment(encoder, fragment, mode, group_identity)?;
        }
        encode_function_terminator(encoder, &block.terminator, mode)?;
        encoder.usize(block.exceptional_edges.len())?;
        for edge in &block.exceptional_edges {
            encode_event_site(encoder, edge.site)?;
            encoder.u16(edge.priority.0)?;
            encoder.option(edge.kind.as_ref(), |encoder, kind| encoder.core(kind))?;
            encode_block_id(encoder, edge.target)?;
        }
    }

    encoder.usize(function.ordered_bundles().len())?;
    for (&id, bundle) in function.ordered_bundles() {
        encoder.u32(id.0)?;
        encoder.u32(bundle.id.0)?;
        encoder.usize(bundle.members.len())?;
        for member in &bundle.members {
            encoder.u32(member.id.bundle.0)?;
            encoder.u16(member.id.local)?;
            encoder.u16(member.order)?;
            match member.role {
                crate::ir::BundleMemberRole::Head => encoder.tag("head")?,
                crate::ir::BundleMemberRole::DelaySlot { index } => {
                    encoder.tag("delay-slot")?;
                    encoder.u8(index)?;
                }
                crate::ir::BundleMemberRole::CompoundPart { role } => {
                    encoder.tag("compound-part")?;
                    match role {
                        architectura_core::CompoundMemberRole::Operation { index } => {
                            encoder.tag("operation")?;
                            encoder.u16(index)?;
                        }
                        architectura_core::CompoundMemberRole::MemoryAccess { index } => {
                            encoder.tag("memory-access")?;
                            encoder.u16(index)?;
                        }
                        architectura_core::CompoundMemberRole::Completion => {
                            encoder.tag("completion")?;
                        }
                        _ => {
                            return Err(FingerprintError::UnsupportedVariant(
                                "compound bundle member role",
                            ))
                        }
                    }
                }
            }
            encode_bundle_member_site(encoder, member.site)?;
            if matches!(mode, ProvenanceMode::Instance) {
                encoder.u64(member.source_address)?;
            } else {
                encoder.tag("source-address-redacted")?;
            }
            encoder.tag(match member.guard {
                crate::ir::BundleGuardRelation::Always => "always",
                crate::ir::BundleGuardRelation::PredicateTrue => "predicate-true",
            })?;
            encode_event_sites(encoder, &member.events)?;
            encode_event_sites(encoder, &member.effect_events)?;
            encode_event_sites(encoder, &member.fault_events)?;
            encoder.option(member.checkpoint.as_ref(), |encoder, site| {
                encode_event_site(encoder, *site)
            })?;
        }
        match &bundle.contract {
            crate::ir::OrderedBundleContract::Delayed {
                predicate,
                annul,
                link_state_timing,
            } => {
                encoder.tag("delayed")?;
                encoder.option(predicate.as_ref(), |encoder, predicate| {
                    encode_event_site(encoder, predicate.site)?;
                    encode_value(encoder, predicate.value)
                })?;
                encoder.core(annul)?;
                encoder.tag(match link_state_timing {
                    crate::ir::BundleLinkStateTiming::NotApplicable => "not-applicable",
                    crate::ir::BundleLinkStateTiming::BeforeMembers => "before-members",
                    crate::ir::BundleLinkStateTiming::AfterMembers => "after-members",
                    crate::ir::BundleLinkStateTiming::Unknown => "unknown",
                })?;
            }
            crate::ir::OrderedBundleContract::Compound => encoder.tag("compound")?,
        }
        encoder.tag(match bundle.commit_policy {
            crate::ir::BundleCommitPolicy::PerMember => "per-member",
            crate::ir::BundleCommitPolicy::WithFinalTransfer => "with-final-transfer",
        })?;
        encode_event_site(encoder, bundle.commit)?;
        encode_event_site(encoder, bundle.final_transfer)?;
    }
    Ok(())
}

fn encode_function_terminator(
    encoder: &mut CanonicalEncoder,
    terminator: &crate::ir::Terminator,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    match terminator {
        crate::ir::Terminator::Jump(target) => {
            encoder.tag("jump")?;
            encode_cfg_target(encoder, target, mode)
        }
        crate::ir::Terminator::Branch {
            condition,
            taken,
            fallthrough,
        } => {
            encoder.tag("branch")?;
            encoder.option(condition.as_ref(), |encoder, value| {
                encode_block_value(encoder, *value)
            })?;
            encode_cfg_target(encoder, taken, mode)?;
            encode_cfg_target(encoder, fallthrough, mode)
        }
        crate::ir::Terminator::Switch {
            selector,
            cases,
            default,
        } => {
            encoder.tag("switch")?;
            encoder.option(selector.as_ref(), |encoder, value| {
                encode_block_value(encoder, *value)
            })?;
            encoder.usize(cases.len())?;
            for (value, target) in cases {
                encode_control_case_constant(encoder, value)?;
                encode_cfg_target(encoder, target, mode)?;
            }
            encode_cfg_target(encoder, default, mode)
        }
        crate::ir::Terminator::Call {
            target,
            continuation,
        } => {
            encoder.tag("call")?;
            encode_cfg_target(encoder, target, mode)?;
            encoder.option(continuation.as_ref(), |encoder, target| {
                encode_cfg_target(encoder, target, mode)
            })
        }
        crate::ir::Terminator::Return { target } => {
            encoder.tag("return")?;
            encoder.option(target.as_ref(), |encoder, value| {
                encode_block_value(encoder, *value)
            })
        }
        crate::ir::Terminator::Trap { trap } => {
            encoder.tag("trap")?;
            encoder.core(trap)
        }
        crate::ir::Terminator::ConditionalTrap {
            condition,
            trap,
            fallthrough,
        } => {
            encoder.tag("conditional-trap")?;
            encode_block_value(encoder, *condition)?;
            encoder.core(trap)?;
            encode_cfg_target(encoder, fallthrough, mode)
        }
        crate::ir::Terminator::Stop { reason } => {
            encoder.tag("stop")?;
            encoder.core(reason)
        }
        crate::ir::Terminator::Repeat { continuation } => {
            encoder.tag("repeat")?;
            encode_cfg_target(encoder, continuation, mode)
        }
        crate::ir::Terminator::Unreachable => encoder.tag("unreachable"),
    }
}

fn encode_cfg_target(
    encoder: &mut CanonicalEncoder,
    target: &crate::ir::CfgTarget,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    match target {
        crate::ir::CfgTarget::Block { block, context } => {
            encoder.tag("block")?;
            encode_block_id(encoder, *block)?;
            encoder.core(context)
        }
        crate::ir::CfgTarget::Direct { va, context } => {
            encoder.tag("direct")?;
            if matches!(mode, ProvenanceMode::Instance) {
                encoder.u64(*va)?;
            } else {
                encoder.tag("address-redacted")?;
            }
            encoder.core(context)
        }
        crate::ir::CfgTarget::Indirect { value, context } => {
            encoder.tag("indirect")?;
            encoder.option(value.as_ref(), |encoder, value| {
                encode_block_value(encoder, *value)
            })?;
            encoder.core(context)
        }
    }
}

fn encode_control_case_constant(
    encoder: &mut CanonicalEncoder,
    value: &architectura_core::ControlCaseConstant,
) -> Result<(), FingerprintError> {
    encoder.u16(value.bits())?;
    encoder.usize(value.limbs().len())?;
    for limb in value.limbs() {
        encoder.u64(*limb)?;
    }
    Ok(())
}

fn encode_function_fragment_site(
    encoder: &mut CanonicalEncoder,
    site: FunctionFragmentSite,
) -> Result<(), FingerprintError> {
    encode_block_id(encoder, site.block)?;
    encoder.usize(site.fragment)
}

fn encode_bundle_member_site(
    encoder: &mut CanonicalEncoder,
    site: crate::ir::BundleMemberSite,
) -> Result<(), FingerprintError> {
    encode_block_id(encoder, site.block)?;
    encoder.usize(site.fragment)
}

fn encode_block_value(
    encoder: &mut CanonicalEncoder,
    value: crate::ir::BlockValue,
) -> Result<(), FingerprintError> {
    encoder.usize(value.fragment)?;
    encode_value(encoder, value.value)
}

fn encode_block_id(
    encoder: &mut CanonicalEncoder,
    block: crate::ir::BlockId,
) -> Result<(), FingerprintError> {
    encoder.u32(block.0)
}

fn encode_event_site(
    encoder: &mut CanonicalEncoder,
    site: crate::ir::EventSite,
) -> Result<(), FingerprintError> {
    encode_block_id(encoder, site.block)?;
    encoder.usize(site.fragment)?;
    encoder.u32(site.event.0)
}

fn encode_event_sites(
    encoder: &mut CanonicalEncoder,
    sites: &[crate::ir::EventSite],
) -> Result<(), FingerprintError> {
    encoder.usize(sites.len())?;
    for site in sites {
        encode_event_site(encoder, *site)?;
    }
    Ok(())
}

fn encode_fragment(
    encoder: &mut CanonicalEncoder,
    fragment: &Fragment,
    mode: ProvenanceMode,
    group_identity: GroupIdentityEncoding,
) -> Result<(), FingerprintError> {
    encoder.tag("fragment")?;
    encoder.usize(fragment.nodes.len())?;
    for (id, node) in fragment.nodes_with_ids() {
        encoder.u32(id.0)?;
        let pc_derived_constant = fragment_pc_derived_constant(fragment, id)?;
        encode_node(encoder, node, mode, pc_derived_constant)?;
    }
    encoder.usize(fragment.value_bits.len())?;
    for bits in &fragment.value_bits {
        encoder.u16(*bits)?;
    }
    encode_control(encoder, &fragment.control, mode)?;
    encoder.core(&fragment.semantic_fidelity)?;
    encoder.core(&fragment.recompilation)?;
    encode_incompleteness(encoder, &fragment.incompleteness, mode)?;
    if matches!(mode, ProvenanceMode::Instance) {
        encode_observation_set(encoder, fragment.observation_set())?;
    } else {
        encoder.tag("observations-redacted")?;
    }
    encode_origin_graph(encoder, fragment, mode)?;
    encoder.core(&fragment.transaction)?;
    encoder.core(&fragment.progress)?;
    match mode {
        ProvenanceMode::Definition => encoder.bool(fragment.transaction_region.is_some())?,
        ProvenanceMode::Instance => encoder
            .option(fragment.transaction_region.as_ref(), |encoder, region| {
                encoder.u32(region.0)
            })?,
    }
    encode_instruction_execution_group(
        encoder,
        fragment.instruction_execution_group(),
        group_identity,
    )?;
    encoder.usize(fragment.external_roots.len())?;
    for value in &fragment.external_roots {
        encode_value(encoder, *value)?;
    }
    if matches!(mode, ProvenanceMode::Instance) {
        encoder.option(fragment.source_address.as_ref(), |encoder, address| {
            encoder.u64(*address)
        })?;
        encoder.option(fragment.mnemonic.as_ref(), |encoder, mnemonic| {
            encoder.string(mnemonic)
        })?;
        encoder.usize(fragment.annotations.len())?;
        for (key, value) in &fragment.annotations {
            encoder.string(key)?;
            encoder.string(value)?;
        }
    } else {
        encoder.tag("instance-metadata-redacted")?;
    }
    Ok(())
}

fn encode_instruction_execution_group(
    encoder: &mut CanonicalEncoder,
    group: Option<architectura_core::InstructionExecutionGroup>,
    identity: GroupIdentityEncoding,
) -> Result<(), FingerprintError> {
    encoder.option(group.as_ref(), |encoder, group| {
        encoder.tag("instruction-execution-group")?;
        match identity {
            GroupIdentityEncoding::Redacted => encoder.tag("group-id-redacted")?,
            GroupIdentityEncoding::DenseOrdinal(ordinal) => {
                encoder.tag("group-ordinal")?;
                encoder.u64(ordinal)?;
            }
            GroupIdentityEncoding::Exact => {
                encoder.tag("group-id")?;
                encoder.u64(group.id().get())?;
            }
        }
        encoder.tag(match group.role() {
            architectura_core::InstructionExecutionRole::Root => "root",
            architectura_core::InstructionExecutionRole::RepeatBody => "repeat-body",
            architectura_core::InstructionExecutionRole::RepeatLatch => "repeat-latch",
        })
    })
}

fn encode_value(encoder: &mut CanonicalEncoder, value: ValueId) -> Result<(), FingerprintError> {
    encoder.u32(value.0)
}

fn encode_values(
    encoder: &mut CanonicalEncoder,
    values: &[ValueId],
) -> Result<(), FingerprintError> {
    encoder.usize(values.len())?;
    for value in values {
        encode_value(encoder, *value)?;
    }
    Ok(())
}

fn fragment_pc_derived_constant(
    fragment: &Fragment,
    event: crate::ir::EventId,
) -> Result<Option<PcDerivedConstantOrigin>, FingerprintError> {
    let origin = fragment.event_origin(event).ok_or_else(|| {
        FingerprintError::InvalidFragment(Box::new(crate::ir::ValidationError::MissingEventOrigin(
            event,
        )))
    })?;
    fragment
        .origin_graph()
        .semantic_site(origin)
        .map(|site| site.and_then(SemanticSite::pc_derived_constant))
        .map_err(|error| {
            FingerprintError::InvalidFragment(Box::new(
                crate::ir::ValidationError::InvalidOriginGraph(Box::new(error)),
            ))
        })
}

fn encode_node(
    encoder: &mut CanonicalEncoder,
    node: &Node,
    mode: ProvenanceMode,
    pc_derived_constant: Option<PcDerivedConstantOrigin>,
) -> Result<(), FingerprintError> {
    match node {
        Node::Const { dst, value } => {
            encoder.tag("const")?;
            encode_value(encoder, *dst)?;
            if matches!(mode, ProvenanceMode::Definition)
                && pc_derived_constant.is_some_and(PcDerivedConstantOrigin::is_relocatable)
            {
                encoder.tag("relocatable-pc-value-redacted")?;
                encode_pc_derived_constant(
                    encoder,
                    pc_derived_constant.expect("checked relocatable origin"),
                    mode,
                )
            } else {
                encoder.u64(*value)
            }
        }
        Node::WideConst { dst, limbs, bits } => {
            encoder.tag("wide-const")?;
            encode_value(encoder, *dst)?;
            encoder.u16(*bits)?;
            if matches!(mode, ProvenanceMode::Definition)
                && pc_derived_constant.is_some_and(PcDerivedConstantOrigin::is_relocatable)
            {
                encoder.tag("relocatable-pc-value-redacted")?;
                encode_pc_derived_constant(
                    encoder,
                    pc_derived_constant.expect("checked relocatable origin"),
                    mode,
                )?;
            } else {
                encoder.usize(limbs.len())?;
                for limb in limbs {
                    encoder.u64(*limb)?;
                }
            }
            Ok(())
        }
        Node::OpaqueValue { dst } => {
            encoder.tag("opaque-value")?;
            encode_value(encoder, *dst)
        }
        Node::Choice { dst, spec } => {
            encoder.tag("choice")?;
            encode_value(encoder, *dst)?;
            encoder.core(spec.as_ref())
        }
        Node::ReadReg { dst, reg } => {
            encoder.tag("read-reg")?;
            encode_value(encoder, *dst)?;
            encoder.core(reg)
        }
        Node::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        } => {
            encoder.tag("binop")?;
            encode_value(encoder, *dst)?;
            encoder.core(op)?;
            encode_value(encoder, *a)?;
            encode_value(encoder, *b)?;
            encoder.u16(*bits)
        }
        Node::UnOp { dst, op, a, bits } => {
            encoder.tag("unop")?;
            encode_value(encoder, *dst)?;
            encoder.core(op)?;
            encode_value(encoder, *a)?;
            encoder.u16(*bits)
        }
        Node::Compare { dst, op, a, b } => {
            encoder.tag("compare")?;
            encode_value(encoder, *dst)?;
            encoder.core(op)?;
            encode_value(encoder, *a)?;
            encode_value(encoder, *b)
        }
        Node::Convert {
            dst,
            kind,
            a,
            to_bits,
        } => {
            encoder.tag("convert")?;
            encode_value(encoder, *dst)?;
            encoder.tag(match kind {
                crate::ir::ConvertKind::Zext => "zext",
                crate::ir::ConvertKind::Sext => "sext",
                crate::ir::ConvertKind::Trunc => "trunc",
            })?;
            encode_value(encoder, *a)?;
            encoder.u16(*to_bits)
        }
        Node::Select {
            dst,
            cond,
            if_true,
            if_false,
        } => {
            encoder.tag("select")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *cond)?;
            encode_value(encoder, *if_true)?;
            encode_value(encoder, *if_false)
        }
        Node::ExtractElement {
            dst,
            vector,
            lane,
            element_bits,
        } => {
            encoder.tag("extract-element")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *vector)?;
            encoder.u32(*lane)?;
            encoder.u16(*element_bits)
        }
        Node::InsertElement {
            dst,
            vector,
            element,
            lane,
            total_bits,
        } => {
            encoder.tag("insert-element")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *vector)?;
            encode_value(encoder, *element)?;
            encoder.u32(*lane)?;
            encoder.u16(*total_bits)
        }
        Node::Load { dst, addr, request } => {
            encoder.tag("load")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *addr)?;
            encoder.core(request.as_ref())
        }
        Node::LoadCond {
            dst,
            addr,
            cond,
            request,
        } => {
            encoder.tag("load-cond")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *addr)?;
            encode_value(encoder, *cond)?;
            encoder.core(request.as_ref())
        }
        Node::LoadTry {
            dst,
            fault,
            addr,
            cond,
            request,
        } => {
            encoder.tag("fault-reporting-load")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *fault)?;
            encode_value(encoder, *addr)?;
            encode_value(encoder, *cond)?;
            encoder.core(request.as_ref())
        }
        Node::Store {
            addr,
            value,
            request,
        } => {
            encoder.tag("store")?;
            encode_value(encoder, *addr)?;
            encode_value(encoder, *value)?;
            encoder.core(request.as_ref())
        }
        Node::StoreCond {
            addr,
            value,
            cond,
            request,
        } => {
            encoder.tag("store-cond")?;
            encode_value(encoder, *addr)?;
            encode_value(encoder, *value)?;
            encode_value(encoder, *cond)?;
            encoder.core(request.as_ref())
        }
        Node::ProbeWrite {
            addr,
            cond,
            request,
        } => {
            encoder.tag("probe-write")?;
            encode_value(encoder, *addr)?;
            match cond {
                Some(cond) => {
                    encoder.tag("guarded")?;
                    encode_value(encoder, *cond)?;
                }
                None => encoder.tag("unconditional")?,
            }
            encoder.core(request.as_ref())
        }
        Node::WriteRegCond {
            reg,
            value,
            cond,
            policy,
        } => {
            encoder.tag("write-reg-cond")?;
            encoder.core(reg)?;
            encode_value(encoder, *value)?;
            encode_value(encoder, *cond)?;
            encoder.core(policy)
        }
        Node::WriteReg { reg, value, policy } => {
            encoder.tag("write-reg")?;
            encoder.core(reg)?;
            encode_value(encoder, *value)?;
            encoder.core(policy)
        }
        Node::IndexedRegisterRead { bank, index } => {
            encoder.tag("indexed-register-read")?;
            encoder.core(bank)?;
            encode_value(encoder, *index)
        }
        Node::IndexedRegisterWrite { bank, index, value } => {
            encoder.tag("indexed-register-write")?;
            encoder.core(bank)?;
            encode_value(encoder, *index)?;
            encode_value(encoder, *value)
        }
        Node::FpUnary {
            dst,
            status,
            kind,
            value,
            from_bits,
            to_bits,
            round,
            round_source,
            control,
        } => {
            encoder.tag("fp-unary")?;
            encode_value(encoder, *dst)?;
            encoder.option(status.as_ref(), |encoder, value| {
                encode_value(encoder, *value)
            })?;
            match kind {
                crate::ir::FpUnaryKind::Unary(op) => {
                    encoder.tag("unary")?;
                    encoder.core(op)?;
                }
                crate::ir::FpUnaryKind::Convert => encoder.tag("convert")?,
                crate::ir::FpUnaryKind::ToInteger { signed } => {
                    encoder.tag("to-integer")?;
                    encoder.core(signed)?;
                }
                crate::ir::FpUnaryKind::FromInteger { signed } => {
                    encoder.tag("from-integer")?;
                    encoder.core(signed)?;
                }
            }
            encode_value(encoder, *value)?;
            encoder.u16(*from_bits)?;
            encoder.u16(*to_bits)?;
            encoder.option(round.as_ref(), |encoder, round| encoder.core(round))?;
            encoder.option(round_source.as_ref(), |encoder, source| {
                encoder.core(source)
            })?;
            encoder.option(control.as_ref(), |encoder, (value, bits)| {
                encode_value(encoder, *value)?;
                encoder.u16(*bits)
            })
        }
        Node::FpCompare {
            dst,
            status,
            pred,
            a,
            b,
            bits,
        } => {
            encoder.tag("fp-compare")?;
            encode_value(encoder, *dst)?;
            encoder.option(status.as_ref(), |encoder, value| {
                encode_value(encoder, *value)
            })?;
            encoder.core(pred)?;
            encode_value(encoder, *a)?;
            encode_value(encoder, *b)?;
            encoder.u16(*bits)
        }
        Node::FpBinOpStatus {
            dst,
            status,
            op,
            a,
            b,
            bits,
            round,
            round_source,
            control,
        } => {
            encoder.tag("fp-binop-status")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *status)?;
            encoder.core(op)?;
            encode_value(encoder, *a)?;
            encode_value(encoder, *b)?;
            encoder.u16(*bits)?;
            encoder.core(round)?;
            encoder.option(round_source.as_ref(), |encoder, source| {
                encoder.core(source)
            })?;
            encoder.option(control.as_ref(), |encoder, (value, bits)| {
                encode_value(encoder, *value)?;
                encoder.u16(*bits)
            })
        }
        Node::FpBinOp {
            dst,
            op,
            a,
            b,
            bits,
        } => {
            encoder.tag("fp-binop")?;
            encode_value(encoder, *dst)?;
            encoder.core(op)?;
            encode_value(encoder, *a)?;
            encode_value(encoder, *b)?;
            encoder.u16(*bits)
        }
        Node::FpFma {
            dst,
            a,
            b,
            c,
            bits,
            round,
            round_source,
            control,
        } => {
            encoder.tag("fp-fma")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *a)?;
            encode_value(encoder, *b)?;
            encode_value(encoder, *c)?;
            encoder.u16(*bits)?;
            encoder.core(round)?;
            encoder.option(round_source.as_ref(), |encoder, source| {
                encoder.core(source)
            })?;
            encoder.option(control.as_ref(), |encoder, (value, bits)| {
                encode_value(encoder, *value)?;
                encoder.u16(*bits)
            })
        }
        Node::FpFmaStatus {
            dst,
            status,
            a,
            b,
            c,
            bits,
            round,
            round_source,
            control,
        } => {
            encoder.tag("fp-fma-status")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *status)?;
            encode_value(encoder, *a)?;
            encode_value(encoder, *b)?;
            encode_value(encoder, *c)?;
            encoder.u16(*bits)?;
            encoder.core(round)?;
            encoder.option(round_source.as_ref(), |encoder, source| {
                encoder.core(source)
            })?;
            encoder.option(control.as_ref(), |encoder, (value, bits)| {
                encode_value(encoder, *value)?;
                encoder.u16(*bits)
            })
        }
        Node::Intrinsic {
            execution,
            descriptor,
            dst,
            args,
        } => {
            encoder.tag("intrinsic")?;
            encoder.u32(execution.0)?;
            encoder.core(descriptor.as_ref())?;
            encoder.option(dst.as_ref(), |encoder, value| encode_value(encoder, *value))?;
            encode_values(encoder, args.as_ref())
        }
        Node::IntrinsicMulti {
            execution,
            descriptor,
            dsts,
            args,
        } => {
            encoder.tag("intrinsic-multi")?;
            encoder.u32(execution.0)?;
            encoder.core(descriptor.as_ref())?;
            encode_values(encoder, dsts.as_ref())?;
            encode_values(encoder, args.as_ref())
        }
        Node::AtomicRmw {
            dst,
            op,
            addr,
            value,
            event,
        } => {
            encoder.tag("atomic-rmw")?;
            encode_value(encoder, *dst)?;
            encoder.core(op)?;
            encode_value(encoder, *addr)?;
            encode_value(encoder, *value)?;
            encode_memory_event(encoder, event.as_ref())
        }
        Node::AtomicCmpxchg {
            old,
            ok,
            addr,
            expected,
            desired,
            event,
        } => {
            encoder.tag("atomic-cmpxchg")?;
            encode_value(encoder, *old)?;
            encode_value(encoder, *ok)?;
            encode_value(encoder, *addr)?;
            encode_value(encoder, *expected)?;
            encode_value(encoder, *desired)?;
            encode_memory_event(encoder, event.as_ref())
        }
        Node::LoadExcl { dst, addr, event } => {
            encoder.tag("load-exclusive")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *addr)?;
            encode_memory_event(encoder, event.as_ref())
        }
        Node::StoreExcl {
            dst,
            addr,
            value,
            event,
        } => {
            encoder.tag("store-exclusive")?;
            encode_value(encoder, *dst)?;
            encode_value(encoder, *addr)?;
            encode_value(encoder, *value)?;
            encode_memory_event(encoder, event.as_ref())
        }
        Node::Fence { request } => {
            encoder.tag("fence")?;
            encoder.core(request)
        }
        Node::ClearReservation { reservation } => {
            encoder.tag("clear_reservation")?;
            encoder.core(reservation)
        }
        Node::Commit => encoder.tag("commit"),
        Node::Fault { kind } => {
            encoder.tag("fault")?;
            encoder.core(kind)
        }
        Node::TrapIf {
            cond,
            kind,
            error_code,
        } => {
            encoder.tag("trap-if")?;
            encode_value(encoder, *cond)?;
            encoder.core(kind)?;
            // Absent for a fault without an error code, so such nodes keep
            // their historical encoding.
            match error_code {
                Some(code) => {
                    encoder.tag("error-code")?;
                    encode_value(encoder, *code)
                }
                None => Ok(()),
            }
        }
        Node::Require { pred, reason } => {
            encoder.tag("require")?;
            encode_value(encoder, *pred)?;
            encoder.string(reason)
        }
    }
}

fn encode_memory_event(
    encoder: &mut CanonicalEncoder,
    event: &architectura_core::MemoryEventContract<ValueId>,
) -> Result<(), FingerprintError> {
    encoder.core(event.request())?;
    encoder.core(&event.descriptor())?;
    let inputs = event.inputs();
    encoder.option(inputs.predicate.as_ref(), |encoder, value| {
        encode_value(encoder, *value)
    })?;
    encoder.option(inputs.dynamic_transfer_mask.as_ref(), |encoder, value| {
        encode_value(encoder, *value)
    })?;
    encoder.option(inputs.false_data_passthrough.as_ref(), |encoder, value| {
        encode_value(encoder, *value)
    })?;
    encoder.option(
        inputs.false_status_passthrough.as_ref(),
        |encoder, value| encode_value(encoder, *value),
    )
}

fn encode_control(
    encoder: &mut CanonicalEncoder,
    control: &architectura_core::SemanticControl<ValueId>,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    match control.inner() {
        ControlTransferInner::Edges(edges) => {
            encoder.tag("edges")?;
            encoder.core(&edges.kind())?;
            encoder.usize(edges.successors().len())?;
            for successor in edges.successors() {
                encode_successor(encoder, successor, mode)?;
            }
            Ok(())
        }
        ControlTransferInner::Call(call) => {
            encoder.tag("call")?;
            encode_successor(encoder, call.target(), mode)?;
            encoder.option(call.continuation(), |encoder, continuation| {
                encoder.u32(continuation.id().get())?;
                encode_target(encoder, continuation.target(), mode)?;
                encoder.core(continuation.context())?;
                encoder.core(&continuation.fidelity())
            })?;
            match call.link().return_address() {
                ControlLinkValue::NextInstruction => encoder.tag("link-next")?,
                ControlLinkValue::Direct(address) => {
                    encoder.tag("link-direct")?;
                    if matches!(mode, ProvenanceMode::Instance) {
                        encoder.u64(*address)?;
                    } else {
                        encoder.tag("address-redacted")?;
                    }
                }
                ControlLinkValue::Computed(value) => {
                    encoder.tag("link-computed")?;
                    encode_value(encoder, *value)?;
                }
            }
            encoder.core(&call.link().timing())
        }
        ControlTransferInner::Repeat(repeat) => {
            encoder.tag("repeat")?;
            encode_value(encoder, *repeat.condition())?;
            encode_static_repeat(encoder, repeat.body(), mode)?;
            encode_successor(encoder, repeat.exit(), mode)?;
            encoder.core(&repeat.fidelity())
        }
        ControlTransferInner::LoopLatch(latch) => {
            encoder.tag("loop-latch")?;
            encode_value(encoder, *latch.condition())
        }
    }
}

fn encode_static_repeat(
    encoder: &mut CanonicalEncoder,
    repeat: &architectura_core::StaticRepeat,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    encoder.core(repeat.body)?;
    encoder.core(repeat.latch)?;
    encoder.core(&repeat.entry)?;
    encoder.option(repeat.parent_site.as_ref(), |encoder, site| {
        encode_semantic_site(encoder, site, mode)
    })
}

fn encode_successor(
    encoder: &mut CanonicalEncoder,
    successor: &architectura_core::ControlSuccessor<
        ValueId,
        ControlTarget<ValueId>,
        DecodeTransitionIntent,
    >,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    encoder.u32(successor.id().get())?;
    encoder.core(&successor.role())?;
    match successor.guard() {
        ControlGuard::Always => encoder.tag("always")?,
        ControlGuard::When(value) => {
            encoder.tag("when")?;
            encode_value(encoder, *value)?;
        }
        ControlGuard::Unless(value) => {
            encoder.tag("unless")?;
            encode_value(encoder, *value)?;
        }
        ControlGuard::SelectorEquals { selector, value } => {
            encoder.tag("selector-equals")?;
            encode_value(encoder, *selector)?;
            encoder.u16(value.bits())?;
            encoder.usize(value.limbs().len())?;
            for limb in value.limbs() {
                encoder.u64(*limb)?;
            }
        }
        ControlGuard::SelectorDefault { selector } => {
            encoder.tag("selector-default")?;
            encode_value(encoder, *selector)?;
        }
        _ => return Err(FingerprintError::UnsupportedVariant("control guard")),
    }
    match successor.destination() {
        ControlDestination::Target(target) => {
            encoder.tag("target")?;
            encode_target(encoder, target, mode)?;
        }
        ControlDestination::Trap(trap) => {
            encoder.tag("trap")?;
            encoder.core(trap)?;
        }
        ControlDestination::Stop(stop) => {
            encoder.tag("stop")?;
            encoder.core(stop)?;
        }
        ControlDestination::Incomplete(target) => {
            encoder.tag("incomplete")?;
            encoder.core(target)?;
        }
    }
    match successor.context() {
        SuccessorDecodeContext::Next(intent) => {
            encoder.tag("context-next")?;
            encoder.core(intent)?;
        }
        SuccessorDecodeContext::Terminal => encoder.tag("context-terminal")?,
        SuccessorDecodeContext::Unresolved => encoder.tag("context-unresolved")?,
    }
    encoder.core(&successor.schedule())?;
    encoder.core(&successor.fidelity())
}

fn encode_target(
    encoder: &mut CanonicalEncoder,
    target: &ControlTarget<ValueId>,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    match target {
        ControlTarget::NextInstruction => encoder.tag("next-instruction"),
        ControlTarget::Direct(address) => {
            encoder.tag("direct")?;
            if matches!(mode, ProvenanceMode::Instance) {
                encoder.u64(*address)
            } else {
                encoder.tag("address-redacted")
            }
        }
        ControlTarget::Indirect(value) => {
            encoder.tag("indirect")?;
            encode_value(encoder, *value)
        }
        _ => Err(FingerprintError::UnsupportedVariant("control target")),
    }
}

fn encode_origin_graph(
    encoder: &mut CanonicalEncoder,
    fragment: &Fragment,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    let graph = fragment.origin_graph();
    encoder.usize(graph.len())?;
    for (id, node) in graph.nodes() {
        encoder.u32(id.0)?;
        match &node.kind {
            OriginNodeKind::Instruction(instruction) => {
                encoder.tag("instruction")?;
                match mode {
                    ProvenanceMode::Definition => {
                        encoder.origin_optional(
                            &instruction.semantic_program,
                            encode_program_identity,
                        )?;
                    }
                    ProvenanceMode::Instance => encode_instruction_origin(encoder, instruction)?,
                }
            }
            OriginNodeKind::SemanticSite { site } => {
                encoder.tag("semantic-site")?;
                encode_semantic_site(encoder, site, mode)?;
            }
            OriginNodeKind::BundleMember { member } => {
                encoder.tag("bundle-member")?;
                encode_bundle_member(encoder, *member, mode)?;
            }
            OriginNodeKind::Derived { operation } => {
                encoder.tag("derived")?;
                encoder.string(operation)?;
            }
            OriginNodeKind::Transform { name } => {
                encoder.tag("transform")?;
                encoder.string(name)?;
            }
            OriginNodeKind::Merge => encoder.tag("merge")?,
            OriginNodeKind::Truncated {
                reason,
                omitted_parents,
            } => {
                encoder.tag("truncated")?;
                encode_origin_truncation_reason(encoder, *reason)?;
                encoder.u64(*omitted_parents)?;
            }
        }
        encoder.usize(node.parents.len())?;
        for parent in &node.parents {
            encoder.u32(parent.0)?;
        }
    }
    encoder.usize(fragment.recorded_event_origins().len())?;
    for (event, origin) in fragment.recorded_event_origins() {
        encoder.u32(event.0)?;
        encoder.u32(origin.0)?;
    }
    Ok(())
}

fn encode_bundle_member(
    encoder: &mut CanonicalEncoder,
    member: BundleMemberId,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    if matches!(mode, ProvenanceMode::Instance) {
        encoder.u32(member.bundle.0)?;
    } else {
        encoder.tag("bundle-id-redacted")?;
    }
    encoder.u16(member.local)
}

fn encode_origin_truncation_reason(
    encoder: &mut CanonicalEncoder,
    reason: crate::ir::OriginTruncationReason,
) -> Result<(), FingerprintError> {
    encoder.tag(match reason {
        crate::ir::OriginTruncationReason::NodeLimit => "node-limit",
        crate::ir::OriginTruncationReason::ParentLimit => "parent-limit",
        crate::ir::OriginTruncationReason::MergeFanInLimit => "merge-fan-in-limit",
        crate::ir::OriginTruncationReason::DepthLimit => "depth-limit",
        crate::ir::OriginTruncationReason::PayloadLimit => "payload-limit",
        crate::ir::OriginTruncationReason::EmptyMerge => "empty-merge",
    })
}

fn encode_semantic_site(
    encoder: &mut CanonicalEncoder,
    site: &SemanticSite,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    encode_program_identity(encoder, site.program())?;
    encoder.usize(site.path().len())?;
    for element in site.path() {
        encoder.core(element)?;
    }
    encoder.option(site.operand().as_ref(), |encoder, operand| {
        encoder.u8(operand.index())?;
        encoder.core(&operand.role())
    })?;
    encoder.option(site.lane().as_ref(), |encoder, lane| encoder.u32(*lane))?;
    encoder.option(site.pc_derived_constant().as_ref(), |encoder, origin| {
        encode_pc_derived_constant(encoder, *origin, mode)
    })
}

fn encode_pc_derived_constant(
    encoder: &mut CanonicalEncoder,
    origin: PcDerivedConstantOrigin,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    match origin {
        PcDerivedConstantOrigin::Relocatable {
            base,
            base_value,
            displacement,
        } => {
            encoder.tag("relocatable")?;
            let base_tag = match base {
                ProgramCounterBase::InstructionAddress => "instruction-address",
                ProgramCounterBase::NextInstructionAddress => "next-instruction-address",
                _ => return Err(FingerprintError::UnsupportedVariant("program-counter base")),
            };
            encoder.tag(base_tag)?;
            if matches!(mode, ProvenanceMode::Instance) {
                encoder.u64(base_value)?;
            } else {
                encoder.tag("pc-base-redacted")?;
            }
            encoder.i64(displacement)
        }
        PcDerivedConstantOrigin::NonRelocatable { dependencies } => {
            encoder.tag("non-relocatable")?;
            let dependency_tag = match dependencies {
                ProgramCounterDependencies::InstructionAddress => "instruction-address",
                ProgramCounterDependencies::NextInstructionAddress => "next-instruction-address",
                ProgramCounterDependencies::Both => "instruction-and-next-address",
                _ => {
                    return Err(FingerprintError::UnsupportedVariant(
                        "program-counter dependencies",
                    ))
                }
            };
            encoder.tag(dependency_tag)
        }
        _ => Err(FingerprintError::UnsupportedVariant(
            "PC-derived constant origin",
        )),
    }
}

fn encode_program_identity(
    encoder: &mut CanonicalEncoder,
    identity: &SemanticProgramIdentity,
) -> Result<(), FingerprintError> {
    encoder.string(identity.name())?;
    encoder.u32(identity.revision().get())
}

fn encode_instruction_origin(
    encoder: &mut CanonicalEncoder,
    origin: &InstructionOrigin,
) -> Result<(), FingerprintError> {
    encoder.origin_optional(&origin.architecture, encode_architecture_identity)?;
    encoder.origin_optional(&origin.decode_context, encode_decode_context)?;
    encoder.origin_optional(&origin.address, |encoder, value| encoder.u64(*value))?;
    encoder.origin_optional(&origin.exact_bytes, |encoder, value| encoder.bytes(value))?;
    encoder.origin_optional(&origin.mnemonic, |encoder, value| encoder.string(value))?;
    encoder.origin_optional(&origin.semantic_program, encode_program_identity)?;
    encoder.origin_optional(&origin.execution, encode_external_identity)?;
    encoder.origin_optional(&origin.trace, encode_external_identity)?;
    encoder.origin_optional(&origin.occurrence, encode_external_identity)?;
    encoder.origin_optional(&origin.code_snapshot, encode_external_identity)?;
    encoder.origin_optional(&origin.code_epoch, encode_external_identity)?;
    encoder.origin_optional(&origin.observed_bytes, |encoder, value| {
        encoder.bytes(value)
    })?;
    encode_observation_completeness(encoder, &origin.observation_completeness)
}

fn encode_architecture_identity(
    encoder: &mut CanonicalEncoder,
    identity: &ArchitectureIdentity,
) -> Result<(), FingerprintError> {
    match identity {
        ArchitectureIdentity::Numeric(id) => {
            encoder.tag("numeric")?;
            encoder.u16(*id)
        }
        ArchitectureIdentity::Named(name) => {
            encoder.tag("named")?;
            encoder.string(name)
        }
        ArchitectureIdentity::NumericNamed { id, name } => {
            encoder.tag("numeric-named")?;
            encoder.u16(*id)?;
            encoder.string(name)
        }
        ArchitectureIdentity::Opaque(value) => {
            encoder.tag("opaque")?;
            encoder.bytes(value)
        }
    }
}

fn encode_decode_context(
    encoder: &mut CanonicalEncoder,
    context: &DecodeContextFingerprint,
) -> Result<(), FingerprintError> {
    encoder.core(context)
}

fn encode_external_identity(
    encoder: &mut CanonicalEncoder,
    identity: &ExternalOriginIdentity,
) -> Result<(), FingerprintError> {
    match identity {
        ExternalOriginIdentity::Typed { kind, value } => {
            encoder.tag("typed")?;
            encoder.string(kind)?;
            encoder.bytes(value)
        }
        ExternalOriginIdentity::Opaque(value) => {
            encoder.tag("opaque")?;
            encoder.bytes(value)
        }
    }
}

fn encode_observation_completeness(
    encoder: &mut CanonicalEncoder,
    completeness: &ObservationCompleteness,
) -> Result<(), FingerprintError> {
    match completeness {
        ObservationCompleteness::Unknown => encoder.tag("unknown"),
        ObservationCompleteness::Complete => encoder.tag("complete"),
        ObservationCompleteness::Partial { reason } => {
            encoder.tag("partial")?;
            encoder.origin_optional(reason, |encoder, reason| encoder.string(reason))
        }
    }
}

fn encode_instance_key(
    encoder: &mut CanonicalEncoder,
    key: &LiftInstanceKey,
) -> Result<(), FingerprintError> {
    encoder.tag("instance-key")?;
    encoder.string(key.specification.name())?;
    encoder.u32(key.specification.revision())?;
    encode_architecture_identity(encoder, &key.architecture)?;
    encode_decode_context(encoder, &key.decode_context)?;
    encoder.bytes(&key.exact_bytes)?;
    encoder.u64(key.address)?;
    match &key.decoder_options {
        ExplicitInstanceField::Absent => encoder.tag("decoder-options-absent")?,
        ExplicitInstanceField::Present(options) => {
            encoder.tag("decoder-options-present")?;
            encoder.usize(options.entries.len())?;
            for (name, value) in &options.entries {
                encoder.string(name)?;
                encoder.bytes(value)?;
            }
        }
    }
    match &key.code_epoch {
        ExplicitInstanceField::Absent => encoder.tag("code-epoch-absent")?,
        ExplicitInstanceField::Present(identity) => {
            encoder.tag("code-epoch-present")?;
            encode_external_identity(encoder, identity)?;
        }
    }
    match &key.semantics {
        ExplicitInstanceField::Absent => encoder.tag("semantics-absent"),
        ExplicitInstanceField::Present(identity) => {
            encoder.tag("semantics-present")?;
            encode_program_identity(encoder, identity)
        }
    }
}

fn validate_architecture_identity(
    architecture: &ArchitectureIdentity,
    context: &DecodeContextIdentity,
) -> Result<(), FingerprintError> {
    let declared = match architecture {
        ArchitectureIdentity::Numeric(id) | ArchitectureIdentity::NumericNamed { id, .. } => {
            Some(*id)
        }
        ArchitectureIdentity::Named(_) | ArchitectureIdentity::Opaque(_) => None,
    };
    if let Some(declared) = declared {
        let actual = context.architecture().0;
        if declared != actual {
            return Err(FingerprintError::ArchitectureMismatch {
                declared,
                context: actual,
            });
        }
    }
    Ok(())
}

fn validate_external_identity_limit(
    identity: &ExplicitInstanceField<ExternalOriginIdentity>,
    limits: FingerprintLimits,
) -> Result<(), FingerprintError> {
    let ExplicitInstanceField::Present(identity) = identity else {
        return Ok(());
    };
    let size = match identity {
        ExternalOriginIdentity::Typed { kind, value } => kind.len().saturating_add(value.len()),
        ExternalOriginIdentity::Opaque(value) => value.len(),
    };
    if size > limits.max_identity_bytes {
        Err(FingerprintError::FieldTooLarge {
            field: "code epoch identity",
            actual: size,
            limit: limits.max_identity_bytes,
        })
    } else {
        Ok(())
    }
}

fn validate_fragment_instance(
    fragment: &Fragment,
    key: &LiftInstanceKey,
) -> Result<(), FingerprintError> {
    if fragment
        .source_address
        .is_some_and(|address| address != key.address)
    {
        return Err(FingerprintError::InstanceMismatch { field: "address" });
    }
    for (_, node) in fragment.origin_graph().nodes() {
        let OriginNodeKind::Instruction(origin) = &node.kind else {
            continue;
        };
        check_origin_optional(&origin.address, &key.address, "address")?;
        check_origin_optional(&origin.exact_bytes, &key.exact_bytes, "exact bytes")?;
        check_origin_optional(
            &origin.decode_context,
            &key.decode_context,
            "decode context",
        )?;
        match (&origin.semantic_program, &key.semantics) {
            (OriginOptional::Known(left), ExplicitInstanceField::Present(right))
                if left == right => {}
            (OriginOptional::Known(_), _)
            | (OriginOptional::None, ExplicitInstanceField::Present(_)) => {
                return Err(FingerprintError::InstanceMismatch {
                    field: "semantic program",
                });
            }
            (OriginOptional::Unknown | OriginOptional::None, ExplicitInstanceField::Absent)
            | (OriginOptional::Unknown, ExplicitInstanceField::Present(_)) => {}
        }
        if let OriginOptional::Known(architecture) = &origin.architecture {
            validate_architecture_identity(architecture, &key.decode_context)?;
            if architecture != &key.architecture {
                return Err(FingerprintError::InstanceMismatch {
                    field: "architecture",
                });
            }
        }
        match (&origin.code_epoch, &key.code_epoch) {
            (OriginOptional::Known(left), ExplicitInstanceField::Present(right))
                if left == right => {}
            (OriginOptional::Known(_), _) => {
                return Err(FingerprintError::InstanceMismatch {
                    field: "code epoch",
                });
            }
            (OriginOptional::None, ExplicitInstanceField::Present(_)) => {
                return Err(FingerprintError::InstanceMismatch {
                    field: "code epoch",
                });
            }
            (OriginOptional::Unknown | OriginOptional::None, ExplicitInstanceField::Absent)
            | (OriginOptional::Unknown, ExplicitInstanceField::Present(_)) => {}
        }
    }
    Ok(())
}

fn check_origin_optional<T: PartialEq>(
    value: &OriginOptional<T>,
    expected: &T,
    field: &'static str,
) -> Result<(), FingerprintError> {
    if matches!(value, OriginOptional::Known(actual) if actual != expected) {
        Err(FingerprintError::InstanceMismatch { field })
    } else {
        Ok(())
    }
}

// The remaining canonical sub-encoders live below. Keeping them explicit makes
// unordered collections visibly sort before emission and gives schema review a
// single exhaustive location for every IR-owned variant.

fn encode_incompleteness(
    encoder: &mut CanonicalEncoder,
    incompleteness: &crate::ir::LiftingIncompleteness,
    mode: ProvenanceMode,
) -> Result<(), FingerprintError> {
    encode_incompleteness_state(encoder, incompleteness.state())?;
    match mode {
        ProvenanceMode::Instance => {
            encoder.usize(incompleteness.records().len())?;
            for record in incompleteness.records() {
                encode_incompleteness_record(encoder, record)?;
            }
        }
        ProvenanceMode::Definition => {
            // Instance locations and captured bytes are redacted. Sorting the
            // projected records makes two address-orderings encode identically.
            let mut summaries = Vec::new();
            for record in incompleteness.records() {
                summaries.push(incompleteness_definition_summary(record, encoder.limit)?);
            }
            summaries.sort();
            encoder.usize(summaries.len())?;
            for summary in summaries {
                encoder.bytes(&summary)?;
            }
        }
    }
    Ok(())
}

fn incompleteness_definition_summary(
    record: &IncompletenessRecord,
    limit: usize,
) -> Result<Vec<u8>, FingerprintError> {
    let mut encoder = CanonicalEncoder {
        bytes: Vec::new(),
        limit,
    };
    encode_incompleteness_reason(&mut encoder, record.reason)?;
    encoder.usize(record.frontiers().len())?;
    for frontier in record.frontiers() {
        encode_frontier_kind(&mut encoder, frontier.kind)?;
        match frontier.target {
            FrontierTarget::Address { .. } => encoder.tag("address")?,
            FrontierTarget::Indirect => encoder.tag("indirect")?,
            FrontierTarget::DynamicMode { .. } => encoder.tag("dynamic-mode")?,
            FrontierTarget::Unknown => encoder.tag("unknown")?,
        }
    }
    Ok(encoder.finish())
}

fn encode_incompleteness_record(
    encoder: &mut CanonicalEncoder,
    record: &IncompletenessRecord,
) -> Result<(), FingerprintError> {
    encoder.u64(record.failing_address)?;
    encoder.origin_optional(&record.source_address, |encoder, address| {
        encoder.u64(*address)
    })?;
    encode_lifting_context(encoder, &record.context)?;
    encode_incompleteness_reason(encoder, record.reason)?;
    encode_observation_status(encoder, record.observation_status)?;
    encode_observation_completeness(encoder, &record.observation_completeness)?;
    encoder.origin_optional(&record.exact_bytes, |encoder, bytes| encoder.bytes(bytes))?;
    encoder.origin_optional(&record.observed_bytes, |encoder, bytes| {
        encoder.bytes(bytes)
    })?;
    encoder.usize(record.frontiers().len())?;
    for frontier in record.frontiers() {
        encode_incomplete_frontier(encoder, frontier)?;
    }
    Ok(())
}

fn encode_incomplete_frontier(
    encoder: &mut CanonicalEncoder,
    frontier: &IncompleteFrontier,
) -> Result<(), FingerprintError> {
    encoder.origin_optional(&frontier.source_address, |encoder, address| {
        encoder.u64(*address)
    })?;
    encode_frontier_kind(encoder, frontier.kind)?;
    match &frontier.target {
        FrontierTarget::Address { address, context } => {
            encoder.tag("address")?;
            encoder.u64(*address)?;
            encode_lifting_context(encoder, context)
        }
        FrontierTarget::Indirect => encoder.tag("indirect"),
        FrontierTarget::DynamicMode { at } => {
            encoder.tag("dynamic-mode")?;
            encoder.u64(*at)
        }
        FrontierTarget::Unknown => encoder.tag("unknown"),
    }
}

fn encode_lifting_context(
    encoder: &mut CanonicalEncoder,
    context: &LiftingContextIdentity,
) -> Result<(), FingerprintError> {
    encoder.origin_optional(&context.decode, encode_decode_context)?;
    encoder.origin_optional(&context.discovery, encode_external_identity)
}

fn encode_incompleteness_state(
    encoder: &mut CanonicalEncoder,
    state: crate::ir::IncompletenessState,
) -> Result<(), FingerprintError> {
    encoder.tag(match state {
        crate::ir::IncompletenessState::Absent => "absent",
        crate::ir::IncompletenessState::Complete => "complete",
        crate::ir::IncompletenessState::Unknown => "unknown",
        crate::ir::IncompletenessState::Unresolved => "unresolved",
    })
}

fn encode_incompleteness_reason(
    encoder: &mut CanonicalEncoder,
    reason: crate::ir::IncompletenessReason,
) -> Result<(), FingerprintError> {
    encoder.tag(match reason {
        crate::ir::IncompletenessReason::Unreadable => "unreadable",
        crate::ir::IncompletenessReason::Decode => "decode",
        crate::ir::IncompletenessReason::Malformed => "malformed",
        crate::ir::IncompletenessReason::Unsupported => "unsupported",
        crate::ir::IncompletenessReason::Resource => "resource",
        crate::ir::IncompletenessReason::Backend => "backend",
        crate::ir::IncompletenessReason::DynamicMode => "dynamic-mode",
        crate::ir::IncompletenessReason::Delay => "delay",
        crate::ir::IncompletenessReason::Control => "control",
        crate::ir::IncompletenessReason::Observation => "observation",
    })
}

fn encode_observation_status(
    encoder: &mut CanonicalEncoder,
    status: crate::ir::ObservationStatus,
) -> Result<(), FingerprintError> {
    encoder.tag(match status {
        crate::ir::ObservationStatus::Unknown => "unknown",
        crate::ir::ObservationStatus::NotObserved => "not-observed",
        crate::ir::ObservationStatus::Observed => "observed",
    })
}

fn encode_frontier_kind(
    encoder: &mut CanonicalEncoder,
    kind: crate::ir::FrontierKind,
) -> Result<(), FingerprintError> {
    encoder.tag(match kind {
        crate::ir::FrontierKind::Entry => "entry",
        crate::ir::FrontierKind::Fallthrough => "fallthrough",
        crate::ir::FrontierKind::DirectControl => "direct-control",
        crate::ir::FrontierKind::CallContinuation => "call-continuation",
        crate::ir::FrontierKind::DelaySlot => "delay-slot",
        crate::ir::FrontierKind::DynamicMode => "dynamic-mode",
        crate::ir::FrontierKind::Unknown => "unknown",
    })
}

fn encode_observation_set(
    encoder: &mut CanonicalEncoder,
    set: &ObservationSet,
) -> Result<(), FingerprintError> {
    encoder.tag(crate::ir::OBSERVATION_SCHEMA_NAME)?;
    encoder.u16(set.version().major)?;
    encoder.u16(set.version().minor)?;
    encoder.usize(set.observations().len())?;
    for (id, observation) in set.observations() {
        encoder.u32(id.0)?;
        encode_execution_observation(encoder, observation)?;
    }
    let assumptions = set.assumption_set().assumptions();
    encoder.usize(assumptions.len())?;
    for (id, assumption) in assumptions {
        encoder.u32(id.0)?;
        encode_observation_assumption(encoder, assumption)?;
    }
    encoder.usize(set.bindings().len())?;
    for binding in set.bindings() {
        encode_observation_binding(encoder, binding)?;
    }
    Ok(())
}

fn encode_execution_observation(
    encoder: &mut CanonicalEncoder,
    observation: &ExecutionObservation,
) -> Result<(), FingerprintError> {
    encoder.origin_optional(&observation.pc, |encoder, value| encoder.u64(*value))?;
    encoder.origin_optional(&observation.exact_bytes, |encoder, value| {
        encoder.bytes(value)
    })?;
    encoder.origin_optional(&observation.observed_bytes, |encoder, value| {
        encoder.bytes(value)
    })?;
    encoder.origin_optional(&observation.code_identity, encode_external_identity)?;
    encoder.origin_optional(&observation.code_epoch, encode_external_identity)?;
    encoder.origin_optional(&observation.decode_context, encode_decode_context)?;
    encoder.origin_optional(&observation.execution, encode_external_identity)?;
    encoder.origin_optional(&observation.occurrence, encode_external_identity)?;
    encoder.origin_optional(&observation.timestamp, encode_observation_timestamp)?;
    encode_observation_completeness(encoder, &observation.capture_completeness)?;
    encode_control_observation(encoder, &observation.control)?;
    encoder.usize(observation.state_values().len())?;
    for (id, value) in observation.state_values() {
        encoder.u32(id.0)?;
        encode_state_observation(encoder, value)?;
    }
    encoder.usize(observation.memory_accesses().len())?;
    for (id, access) in observation.memory_accesses() {
        encoder.u32(id.0)?;
        encode_memory_observation(encoder, access)?;
    }
    encoder.usize(observation.opaque_metadata().len())?;
    for (kind, value) in observation.opaque_metadata() {
        encoder.string(kind)?;
        encoder.origin_optional(value, |encoder, bytes| encoder.bytes(bytes))?;
    }
    Ok(())
}

fn encode_observation_timestamp(
    encoder: &mut CanonicalEncoder,
    timestamp: &ObservationTimestamp,
) -> Result<(), FingerprintError> {
    encoder.origin_optional(&timestamp.clock, encode_external_identity)?;
    encoder.u128(timestamp.ticks)
}

fn encode_control_observation(
    encoder: &mut CanonicalEncoder,
    control: &ControlObservation,
) -> Result<(), FingerprintError> {
    encoder.origin_optional(&control.kind, |encoder, kind| {
        encoder.tag(match kind {
            crate::ir::ObservedControlKind::Fallthrough => "fallthrough",
            crate::ir::ObservedControlKind::Branch => "branch",
            crate::ir::ObservedControlKind::Jump => "jump",
            crate::ir::ObservedControlKind::Call => "call",
            crate::ir::ObservedControlKind::Return => "return",
            crate::ir::ObservedControlKind::Switch => "switch",
            crate::ir::ObservedControlKind::Fault => "fault",
            crate::ir::ObservedControlKind::Trap => "trap",
            crate::ir::ObservedControlKind::ConditionalTrap => "conditional-trap",
            crate::ir::ObservedControlKind::Stop => "stop",
            crate::ir::ObservedControlKind::Repeat => "repeat",
            crate::ir::ObservedControlKind::LoopLatch => "loop-latch",
        })
    })?;
    encoder.origin_optional(&control.successor, |encoder, successor| {
        encoder.u32(successor.id.get())?;
        encoder.core(&successor.role)
    })?;
    encoder.origin_optional(&control.predicate, |encoder, value| encoder.bool(*value))?;
    encoder.origin_optional(&control.target, |encoder, value| encoder.u64(*value))?;
    encoder.origin_optional(&control.fault_or_trap, |encoder, value| {
        encoder.string(value)
    })?;
    match &control.completeness {
        crate::ir::observation::ControlObservationCompleteness::Unknown => encoder.tag("unknown"),
        crate::ir::observation::ControlObservationCompleteness::Complete => encoder.tag("complete"),
        crate::ir::observation::ControlObservationCompleteness::Partial { reason } => {
            encoder.tag("partial")?;
            encoder.origin_optional(reason, |encoder, reason| encoder.string(reason))
        }
        crate::ir::observation::ControlObservationCompleteness::Unresolved { reason } => {
            encoder.tag("unresolved")?;
            encoder.origin_optional(reason, |encoder, reason| encoder.string(reason))
        }
    }
}

fn encode_state_observation(
    encoder: &mut CanonicalEncoder,
    value: &StateValueObservation,
) -> Result<(), FingerprintError> {
    encoder.u32(value.id.0)?;
    encoder.tag(match value.moment {
        crate::ir::ObservationMoment::Before => "before",
        crate::ir::ObservationMoment::After => "after",
    })?;
    encoder.tag(match value.kind {
        crate::ir::StateObservationKind::Register => "register",
        crate::ir::StateObservationKind::Flag => "flag",
    })?;
    encoder.core(&value.register)?;
    encoder.origin_optional(&value.value, encode_observed_bitvector)
}

fn encode_memory_observation(
    encoder: &mut CanonicalEncoder,
    access: &MemoryObservation,
) -> Result<(), FingerprintError> {
    encoder.u32(access.id.0)?;
    encoder.tag(match access.kind {
        crate::ir::MemoryObservationKind::Read => "read",
        crate::ir::MemoryObservationKind::Write => "write",
    })?;
    encoder.origin_optional(&access.space, |encoder, value| encoder.core(value))?;
    encoder.origin_optional(&access.address, encode_observed_bitvector)?;
    encoder.origin_optional(&access.size_bytes, |encoder, value| encoder.u64(*value))?;
    encoder.origin_optional(&access.value, encode_observed_bitvector)?;
    encoder.origin_optional(&access.potentially_executable, |encoder, value| {
        encoder.bool(*value)
    })?;
    encoder.origin_optional(&access.fetch_visibility, |encoder, value| match value {
        crate::ir::ObservedFetchVisibility::Visible => encoder.tag("visible"),
        crate::ir::ObservedFetchVisibility::NotVisible => encoder.tag("not-visible"),
        crate::ir::ObservedFetchVisibility::CollectorOpaque(value) => {
            encoder.tag("collector-opaque")?;
            encoder.u16(*value)
        }
    })?;
    encoder.origin_optional(&access.code_epoch, encode_external_identity)?;
    encoder.origin_optional(&access.timestamp, encode_observation_timestamp)
}

fn encode_observed_bitvector(
    encoder: &mut CanonicalEncoder,
    value: &ObservedBitVector,
) -> Result<(), FingerprintError> {
    encoder.u16(value.bits())?;
    encoder.usize(value.value_limbs().len())?;
    for limb in value.value_limbs() {
        encoder.u64(*limb)?;
    }
    encoder.usize(value.known_mask_limbs().len())?;
    for limb in value.known_mask_limbs() {
        encoder.u64(*limb)?;
    }
    Ok(())
}

fn encode_observation_assumption(
    encoder: &mut CanonicalEncoder,
    assumption: &ObservationAssumption,
) -> Result<(), FingerprintError> {
    encoder.u32(assumption.id.0)?;
    encoder.string(&assumption.label)?;
    encoder.string(&assumption.kind)?;
    encoder.origin_optional(&assumption.value, |encoder, value| match value {
        AssumptionValue::BitVector(value) => {
            encoder.tag("bitvector")?;
            encode_observed_bitvector(encoder, value)
        }
        AssumptionValue::Boolean(value) => {
            encoder.tag("boolean")?;
            encoder.bool(*value)
        }
        AssumptionValue::Address(value) => {
            encoder.tag("address")?;
            encoder.u64(*value)
        }
        AssumptionValue::Bytes(value) => {
            encoder.tag("bytes")?;
            encoder.bytes(value)
        }
        AssumptionValue::Identity(value) => {
            encoder.tag("identity")?;
            encode_external_identity(encoder, value)
        }
        AssumptionValue::Opaque(value) => {
            encoder.tag("opaque")?;
            encoder.bytes(value)
        }
    })
}

fn encode_observation_binding(
    encoder: &mut CanonicalEncoder,
    binding: &ObservationBinding,
) -> Result<(), FingerprintError> {
    match &binding.source {
        ObservationBindingSource::Fact { observation, field } => {
            encoder.tag("fact")?;
            encoder.u32(observation.0)?;
            encode_observation_fact_field(encoder, field)?;
        }
        ObservationBindingSource::Assumption(id) => {
            encoder.tag("assumption")?;
            encoder.u32(id.0)?;
        }
    }
    match binding.site {
        ObservationBindingSite::Value(value) => {
            encoder.tag("value")?;
            encode_value(encoder, value)?;
        }
        ObservationBindingSite::Event(event) => {
            encoder.tag("event")?;
            encoder.u32(event.0)?;
        }
        ObservationBindingSite::Terminal => encoder.tag("terminal")?,
        ObservationBindingSite::Origin(origin) => {
            encoder.tag("origin")?;
            encoder.u32(origin.0)?;
        }
    }
    encode_observation_binding_role(encoder, binding.role)
}

fn encode_observation_fact_field(
    encoder: &mut CanonicalEncoder,
    field: &ObservationFactField,
) -> Result<(), FingerprintError> {
    use ObservationFactField as F;
    match field {
        F::ProgramCounter => encoder.tag("program-counter"),
        F::ExactBytes => encoder.tag("exact-bytes"),
        F::ObservedBytes => encoder.tag("observed-bytes"),
        F::CodeIdentity => encoder.tag("code-identity"),
        F::CodeEpoch => encoder.tag("code-epoch"),
        F::DecodeContext => encoder.tag("decode-context"),
        F::ExecutionIdentity => encoder.tag("execution-identity"),
        F::OccurrenceIdentity => encoder.tag("occurrence-identity"),
        F::Timestamp => encoder.tag("timestamp"),
        F::CaptureCompleteness => encoder.tag("capture-completeness"),
        F::StateValue(id) => {
            encoder.tag("state-value")?;
            encoder.u32(id.0)
        }
        F::MemorySpace(id) => encode_memory_fact_id(encoder, "memory-space", id.0),
        F::MemoryAddress(id) => encode_memory_fact_id(encoder, "memory-address", id.0),
        F::MemorySize(id) => encode_memory_fact_id(encoder, "memory-size", id.0),
        F::MemoryValue(id) => encode_memory_fact_id(encoder, "memory-value", id.0),
        F::MemoryExecutability(id) => encode_memory_fact_id(encoder, "memory-executability", id.0),
        F::MemoryFetchVisibility(id) => {
            encode_memory_fact_id(encoder, "memory-fetch-visibility", id.0)
        }
        F::MemoryCodeEpoch(id) => encode_memory_fact_id(encoder, "memory-code-epoch", id.0),
        F::MemoryTimestamp(id) => encode_memory_fact_id(encoder, "memory-timestamp", id.0),
        F::ControlKind => encoder.tag("control-kind"),
        F::ControlSuccessor => encoder.tag("control-successor"),
        F::ControlPredicate => encoder.tag("control-predicate"),
        F::ControlTarget => encoder.tag("control-target"),
        F::FaultOrTrap => encoder.tag("fault-or-trap"),
        F::OpaqueMetadata(kind) => {
            encoder.tag("opaque-metadata")?;
            encoder.string(kind)
        }
    }
}

fn encode_memory_fact_id(
    encoder: &mut CanonicalEncoder,
    tag: &str,
    id: u32,
) -> Result<(), FingerprintError> {
    encoder.tag(tag)?;
    encoder.u32(id)
}

fn encode_observation_binding_role(
    encoder: &mut CanonicalEncoder,
    role: ObservationBindingRole,
) -> Result<(), FingerprintError> {
    encoder.tag(match role {
        ObservationBindingRole::EqualValue => "equal-value",
        ObservationBindingRole::KnownBits => "known-bits",
        ObservationBindingRole::EffectiveAddress => "effective-address",
        ObservationBindingRole::TransferSize => "transfer-size",
        ObservationBindingRole::TransferValue => "transfer-value",
        ObservationBindingRole::EventOccurrence => "event-occurrence",
        ObservationBindingRole::EventOrder => "event-order",
        ObservationBindingRole::ControlDecision => "control-decision",
        ObservationBindingRole::ControlTarget => "control-target",
        ObservationBindingRole::FaultOutcome => "fault-outcome",
        ObservationBindingRole::Timestamp => "timestamp",
        ObservationBindingRole::SourceProvenance => "source-provenance",
        ObservationBindingRole::CodeIdentity => "code-identity",
        ObservationBindingRole::AssumptionHint => "assumption-hint",
        ObservationBindingRole::Opaque => "opaque",
    })
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{
        ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceScope, ChoiceTemplate, ControlEffect,
        ControlSchedule, ControlTarget, ControlTransfer, DecodeContext, DecodeTransitionIntent,
        EnabledFeatures, FlagBehavior, InstructionExecutionGroup, InstructionExecutionGroupId,
        InstructionExecutionRole, IrEmitter, NoDecodeState, OpKind, Pattern, ResourceLimits,
        SemEntry, SemProgram, SemanticFidelity, SemanticPathElement, SemanticProgramRevision,
    };

    use super::*;
    use crate::ir::{
        BasicBlock, BlockId, ExecutionObservation, Function, ObservationId, RtlEmitter, Terminator,
    };

    fn fixture_hex(value: &str) -> Vec<u8> {
        fn nibble(value: u8) -> u8 {
            match value {
                b'0'..=b'9' => value - b'0',
                b'a'..=b'f' => value - b'a' + 10,
                b'A'..=b'F' => value - b'A' + 10,
                _ => panic!("invalid hexadecimal fixture byte"),
            }
        }

        let compact = value
            .bytes()
            .filter(|byte| !byte.is_ascii_whitespace())
            .collect::<Vec<_>>();
        let (chunks, remainder) = compact.as_chunks::<2>();
        assert!(remainder.is_empty());
        chunks
            .iter()
            .map(|pair| (nibble(pair[0]) << 4) | nibble(pair[1]))
            .collect()
    }

    fn assert_or_bless_fixture(path: &str, expected: &str, actual: &[u8]) {
        if std::env::var_os("ARCHSEM_BLESS_FINGERPRINT_FIXTURES").is_some() {
            use std::fmt::Write as _;

            let mut encoded = String::with_capacity(actual.len().saturating_mul(2));
            for chunk in actual.chunks(64) {
                for byte in chunk {
                    write!(&mut encoded, "{byte:02x}").unwrap();
                }
                encoded.push('\n');
            }
            std::fs::write(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path),
                encoded,
            )
            .unwrap();
        } else {
            assert_eq!(actual, fixture_hex(expected));
        }
    }

    fn assert_or_report_fingerprint(label: &str, actual: &str, expected: &str) {
        if std::env::var_os("ARCHSEM_BLESS_FINGERPRINT_FIXTURES").is_some() {
            eprintln!("{label}: {actual}");
        } else {
            assert_eq!(actual, expected);
        }
    }

    fn decode_context() -> DecodeContextIdentity {
        DecodeContext::for_manifest(
            &crate::x86::X86_MANIFEST,
            crate::x86::LONG64,
            EnabledFeatures::empty(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
        .fingerprint(&crate::x86::X86_MANIFEST, &ResourceLimits::STANDARD)
        .unwrap()
    }

    fn program(revision: u32) -> SemanticProgramIdentity {
        SemanticProgramIdentity::try_new(
            "test.fragment-fingerprint",
            SemanticProgramRevision::new(revision),
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn epoch(value: u8) -> ExternalOriginIdentity {
        ExternalOriginIdentity::Typed {
            kind: "test.code-epoch".to_owned(),
            value: vec![value],
        }
    }

    fn fragment(
        address: u64,
        program_revision: u32,
        high_limb: u64,
        choice_key: u64,
        epoch_value: u8,
        occurrence: u8,
        observed_byte: u8,
    ) -> Fragment {
        fragment_with_site(
            address,
            program_revision,
            high_limb,
            choice_key,
            epoch_value,
            occurrence,
            observed_byte,
            SemanticPathElement::Op(7),
            None,
            Some(3),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fragment_with_site(
        address: u64,
        program_revision: u32,
        high_limb: u64,
        choice_key: u64,
        epoch_value: u8,
        occurrence: u8,
        observed_byte: u8,
        path: SemanticPathElement,
        operand: Option<architectura_core::SemanticOperandSite>,
        lane: Option<u32>,
    ) -> Fragment {
        let identity = program(program_revision);
        let mut emitter = RtlEmitter::new();
        emitter.set_instruction_execution_root(InstructionExecutionGroupId::new(
            0x1122_3344_5566_7788,
        ));
        emitter.set_instruction_origin(InstructionOrigin {
            architecture: OriginOptional::Known(ArchitectureIdentity::NumericNamed {
                id: crate::x86::X86_MANIFEST.id.0,
                name: crate::x86::X86_MANIFEST.name.to_owned(),
            }),
            decode_context: OriginOptional::Known(decode_context()),
            address: OriginOptional::Known(address),
            exact_bytes: OriginOptional::Known(vec![0x90]),
            mnemonic: OriginOptional::Known("fixture".to_owned()),
            semantic_program: OriginOptional::Known(identity.clone()),
            occurrence: OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![occurrence])),
            code_epoch: OriginOptional::Known(epoch(epoch_value)),
            observed_bytes: OriginOptional::Known(vec![observed_byte]),
            observation_completeness: ObservationCompleteness::Complete,
            ..InstructionOrigin::default()
        });
        let site =
            SemanticSite::try_new(identity, [path], operand, lane, &ResourceLimits::STANDARD)
                .unwrap();
        emitter.set_semantic_site(Some(site.as_ref()));
        let _wide = emitter.imm_wide(&[0x0123_4567_89ab_cdef, high_limb], 128);
        let request = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::MachineProfile,
            Some(ChoiceKey::new(choice_key)),
            ChoiceDomain::Any,
        )
        .resolve(64);
        let _choice = emitter.choice(request);
        let control = ControlTransfer::jump(
            ControlTarget::Direct(address.wrapping_add(0x20)),
            DecodeTransitionIntent::Preserve,
            ControlSchedule::immediate(),
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        emitter.finish(control)
    }

    fn materialized_pc_fragment(
        address: u64,
        base: Option<ProgramCounterBase>,
        displacement: i64,
    ) -> Fragment {
        let identity = program(1);
        let mut emitter = RtlEmitter::new();
        emitter.set_instruction_origin(InstructionOrigin {
            architecture: OriginOptional::Known(ArchitectureIdentity::NumericNamed {
                id: crate::x86::X86_MANIFEST.id.0,
                name: crate::x86::X86_MANIFEST.name.to_owned(),
            }),
            decode_context: OriginOptional::Known(decode_context()),
            address: OriginOptional::Known(address),
            exact_bytes: OriginOptional::Known(vec![0x90]),
            mnemonic: OriginOptional::Known("pc-fixture".to_owned()),
            semantic_program: OriginOptional::Known(identity.clone()),
            observation_completeness: ObservationCompleteness::Complete,
            ..InstructionOrigin::default()
        });
        let site = SemanticSite::try_new(
            identity,
            [SemanticPathElement::Op(0)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let (site, value) = if let Some(base) = base {
            let base_value = match base {
                ProgramCounterBase::InstructionAddress => address,
                ProgramCounterBase::NextInstructionAddress => address + 1,
                _ => unreachable!("test covers current PC bases"),
            };
            (
                site.try_refine(
                    architectura_core::SemanticSiteRefinement::new().with_pc_derived_constant(
                        PcDerivedConstantOrigin::relocatable(base, base_value, displacement),
                    ),
                    &ResourceLimits::STANDARD,
                )
                .unwrap(),
                (base_value as i64).wrapping_add(displacement) as u64,
            )
        } else {
            (site, address.wrapping_add_signed(displacement))
        };
        emitter.set_semantic_site(Some(site.as_ref()));
        let _materialized = emitter.imm(value, 64);
        let control = ControlTransfer::jump(
            ControlTarget::Direct(address.wrapping_add(0x20)),
            DecodeTransitionIntent::Preserve,
            ControlSchedule::immediate(),
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        emitter.finish(control)
    }

    fn options(
        reversed: bool,
        limits: FingerprintLimits,
    ) -> ExplicitInstanceField<DecoderOptionSet> {
        let entries = if reversed {
            vec![
                ("vendor".to_owned(), b"generic".to_vec()),
                ("strict".to_owned(), vec![1]),
            ]
        } else {
            vec![
                ("strict".to_owned(), vec![1]),
                ("vendor".to_owned(), b"generic".to_vec()),
            ]
        };
        ExplicitInstanceField::Present(DecoderOptionSet::try_from_entries(entries, limits).unwrap())
    }

    fn instance_key(
        address: u64,
        program_revision: u32,
        epoch_value: u8,
        reversed_options: bool,
    ) -> LiftInstanceKey {
        let limits = FingerprintLimits::STANDARD;
        LiftInstanceKey::try_new(
            SpecificationRevision::try_new("intel-sdm", 202607, limits).unwrap(),
            ArchitectureIdentity::NumericNamed {
                id: crate::x86::X86_MANIFEST.id.0,
                name: crate::x86::X86_MANIFEST.name.to_owned(),
            },
            decode_context(),
            vec![0x90],
            address,
            options(reversed_options, limits),
            ExplicitInstanceField::Present(epoch(epoch_value)),
            ExplicitInstanceField::Present(program(program_revision)),
            limits,
        )
        .unwrap()
    }

    fn function_fixture(address: u64, epoch_value: u8) -> Function {
        let mut block = BasicBlock::new(BlockId(0), address);
        block
            .fragments
            .push(fragment(address, 1, 1, 9, epoch_value, 1, 0x90));
        block.terminator = Terminator::Unreachable;
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.validate().unwrap();
        function
    }

    fn function_key(address: u64, epoch_value: u8) -> FunctionInstanceKey {
        FunctionInstanceKey::try_from_entries(
            [(
                FunctionFragmentSite {
                    block: BlockId(0),
                    fragment: 0,
                },
                instance_key(address, 1, epoch_value, false),
            )],
            FingerprintLimits::STANDARD,
        )
        .unwrap()
    }

    fn add_observation(fragment: &mut Fragment, id: u32, address: u64, occurrence: u8) {
        let mut observation = ExecutionObservation::default();
        observation.pc = OriginOptional::Known(address);
        observation.exact_bytes = OriginOptional::Known(vec![0x90]);
        observation.observed_bytes = OriginOptional::Known(vec![0x90]);
        observation.code_epoch = OriginOptional::Known(epoch(1));
        observation.occurrence =
            OriginOptional::Known(ExternalOriginIdentity::Opaque(vec![occurrence]));
        observation.capture_completeness = ObservationCompleteness::Complete;
        fragment
            .insert_observation(ObservationId(id), observation)
            .unwrap();
    }

    #[test]
    fn definition_redacts_instance_provenance_but_preserves_semantics() {
        let limits = FingerprintLimits::STANDARD;
        let mut first = fragment(0x1000, 1, 1, 9, 1, 1, 0x90);
        let mut relocated = fragment(0x8000, 1, 1, 9, 2, 8, 0xcc);
        add_observation(&mut first, 0, 0x1000, 1);
        add_observation(&mut relocated, 0, 0x8000, 8);

        assert_eq!(
            first.semantic_definition_fingerprint(limits).unwrap(),
            relocated.semantic_definition_fingerprint(limits).unwrap()
        );
        assert_eq!(
            first.canonical_definition_encoding(limits).unwrap(),
            relocated.canonical_definition_encoding(limits).unwrap()
        );
        assert_ne!(
            first
                .lift_instance_fingerprint(&instance_key(0x1000, 1, 1, false), limits)
                .unwrap(),
            relocated
                .lift_instance_fingerprint(&instance_key(0x8000, 1, 2, false), limits)
                .unwrap()
        );
        assert_ne!(
            first
                .canonical_instance_encoding(&instance_key(0x1000, 1, 1, false), limits)
                .unwrap(),
            relocated
                .canonical_instance_encoding(&instance_key(0x8000, 1, 2, false), limits)
                .unwrap()
        );

        let changed_wide = fragment(0x1000, 1, 2, 9, 1, 1, 0x90);
        let changed_choice = fragment(0x1000, 1, 1, 10, 1, 1, 0x90);
        let changed_revision = fragment(0x1000, 2, 1, 9, 1, 1, 0x90);
        let baseline = first.semantic_definition_fingerprint(limits).unwrap();
        assert_ne!(
            baseline,
            changed_wide
                .semantic_definition_fingerprint(limits)
                .unwrap()
        );
        assert_ne!(
            baseline,
            changed_choice
                .semantic_definition_fingerprint(limits)
                .unwrap()
        );
        assert_ne!(
            baseline,
            changed_revision
                .semantic_definition_fingerprint(limits)
                .unwrap()
        );
    }

    #[test]
    fn group_ids_are_redacted_in_definitions_and_exact_in_instances() {
        let limits = FingerprintLimits::STANDARD;
        let mut first = fragment(0x1000, 1, 1, 9, 1, 1, 0x90);
        let mut second = first.clone();
        let mut different_role = first.clone();
        first.instruction_execution_group = Some(InstructionExecutionGroup::new(
            InstructionExecutionGroupId::new(7),
            InstructionExecutionRole::Root,
        ));
        second.instruction_execution_group = Some(InstructionExecutionGroup::new(
            InstructionExecutionGroupId::new(99),
            InstructionExecutionRole::Root,
        ));
        different_role.instruction_execution_group = Some(InstructionExecutionGroup::new(
            InstructionExecutionGroupId::new(7),
            InstructionExecutionRole::RepeatBody,
        ));

        assert_eq!(
            first.canonical_definition_encoding(limits).unwrap(),
            second.canonical_definition_encoding(limits).unwrap()
        );
        assert_ne!(
            first.canonical_definition_encoding(limits).unwrap(),
            different_role
                .canonical_definition_encoding(limits)
                .unwrap()
        );
        let key = instance_key(0x1000, 1, 1, false);
        assert_ne!(
            first.canonical_instance_encoding(&key, limits).unwrap(),
            second.canonical_instance_encoding(&key, limits).unwrap()
        );

        let mut first_function = function_fixture(0x1000, 1);
        let mut second_function = first_function.clone();
        first_function.block_mut(BlockId(0)).unwrap().fragments[0].instruction_execution_group =
            Some(InstructionExecutionGroup::new(
                InstructionExecutionGroupId::new(7),
                InstructionExecutionRole::Root,
            ));
        second_function.block_mut(BlockId(0)).unwrap().fragments[0].instruction_execution_group =
            Some(InstructionExecutionGroup::new(
                InstructionExecutionGroupId::new(99),
                InstructionExecutionRole::Root,
            ));
        assert_eq!(
            first_function
                .canonical_definition_encoding(limits)
                .unwrap(),
            second_function
                .canonical_definition_encoding(limits)
                .unwrap()
        );
        let key = function_key(0x1000, 1);
        assert_ne!(
            first_function
                .canonical_instance_encoding(&key, limits)
                .unwrap(),
            second_function
                .canonical_instance_encoding(&key, limits)
                .unwrap()
        );
    }

    #[test]
    fn function_definitions_preserve_group_equality_topology() {
        static EMPTY_PROGRAM: SemProgram = SemProgram::new(0, &[]);
        static REPEAT_ENTRY: SemEntry = SemEntry::sem(
            "FINGERPRINT_REPEAT",
            Pattern::Nop,
            OpKind::None,
            FlagBehavior::None,
        );

        fn repeat_site(role: InstructionExecutionRole) -> SemanticSite {
            let mut path = vec![SemanticPathElement::Op(0)];
            match role {
                InstructionExecutionRole::Root => {}
                InstructionExecutionRole::RepeatBody => {
                    path.extend([
                        SemanticPathElement::RepBody,
                        SemanticPathElement::ImplicitTerminal,
                    ]);
                }
                InstructionExecutionRole::RepeatLatch => {
                    path.extend([SemanticPathElement::RepLatch, SemanticPathElement::Op(0)]);
                }
            }
            SemanticSite::try_new(
                SemanticProgramIdentity::try_new(
                    "fingerprint.repeat",
                    SemanticProgramRevision::DEFAULT,
                    &ResourceLimits::STANDARD,
                )
                .unwrap(),
                path,
                None,
                None,
                &ResourceLimits::STANDARD,
            )
            .unwrap()
        }

        fn grouped_root(id: u64) -> Fragment {
            let mut emitter = RtlEmitter::new();
            emitter.set_instruction_execution_root(InstructionExecutionGroupId::new(id));
            emitter.set_terminal_semantic_site(Some(
                repeat_site(InstructionExecutionRole::Root).as_ref(),
            ));
            let condition = emitter.imm(1, 1);
            emitter.finish_legacy(ControlEffect::Rep {
                cond: condition,
                body: &EMPTY_PROGRAM,
                latch: &EMPTY_PROGRAM,
                entry: REPEAT_ENTRY,
            })
        }

        fn grouped_child(root: &Fragment, role: InstructionExecutionRole) -> Fragment {
            let mut emitter = RtlEmitter::new();
            emitter
                .continue_repeat_instruction_execution(root, role)
                .unwrap();
            emitter.set_terminal_semantic_site(Some(repeat_site(role).as_ref()));
            match role {
                InstructionExecutionRole::RepeatBody => {
                    emitter.finish_legacy(ControlEffect::FallThrough)
                }
                InstructionExecutionRole::RepeatLatch => {
                    let condition = emitter.imm(1, 1);
                    emitter.finish_legacy(ControlEffect::LoopLatch { cond: condition })
                }
                InstructionExecutionRole::Root => {
                    unreachable!("root fragments are constructed separately")
                }
            }
        }

        fn topology(first_children: u64, second_children: u64) -> Function {
            let first_root = grouped_root(10);
            let second_root = grouped_root(20);
            let child_root = |id| match id {
                10 => &first_root,
                20 => &second_root,
                _ => unreachable!("fixture uses only two instruction groups"),
            };
            let first_body = grouped_child(
                child_root(first_children),
                InstructionExecutionRole::RepeatBody,
            );
            let first_latch = grouped_child(
                child_root(first_children),
                InstructionExecutionRole::RepeatLatch,
            );
            let second_body = grouped_child(
                child_root(second_children),
                InstructionExecutionRole::RepeatBody,
            );
            let second_latch = grouped_child(
                child_root(second_children),
                InstructionExecutionRole::RepeatLatch,
            );
            let first_child_block = BlockId(2);
            let second_child_block = BlockId(3);
            let child_block_for = |group| {
                if first_children == group {
                    first_child_block
                } else {
                    debug_assert_eq!(second_children, group);
                    second_child_block
                }
            };
            let mut first_root_block = BasicBlock::new(BlockId(0), 0x1000);
            first_root_block.fragments.push(first_root);
            first_root_block.terminator =
                Terminator::Jump(crate::ir::test_cfg_block(child_block_for(10)));
            let mut second_root_block = BasicBlock::new(BlockId(1), 0x1010);
            second_root_block.fragments.push(second_root);
            second_root_block.terminator =
                Terminator::Jump(crate::ir::test_cfg_block(child_block_for(20)));
            let mut first_child_block = BasicBlock::new(first_child_block, 0x1020);
            first_child_block.fragments = vec![first_body, first_latch];
            first_child_block.terminator = Terminator::Return { target: None };
            let mut second_child_block = BasicBlock::new(second_child_block, 0x1030);
            second_child_block.fragments = vec![second_body, second_latch];
            second_child_block.terminator = Terminator::Return { target: None };
            let mut function = Function::new(BlockId(0));
            for block in [
                first_root_block,
                second_root_block,
                first_child_block,
                second_child_block,
            ] {
                function.insert_block(block);
            }
            function.validate().unwrap();
            function
        }

        let aligned = topology(10, 20);
        let crossed = topology(20, 10);
        assert_ne!(
            aligned
                .canonical_definition_encoding(FingerprintLimits::STANDARD)
                .unwrap(),
            crossed
                .canonical_definition_encoding(FingerprintLimits::STANDARD)
                .unwrap()
        );
    }

    #[test]
    fn semantic_site_fields_separate_both_canonical_projections_and_fingerprints() {
        let limits = FingerprintLimits::STANDARD;
        let baseline = fragment(0x1000, 1, 1, 9, 1, 1, 0x90);
        let changed_path = fragment_with_site(
            0x1000,
            1,
            1,
            9,
            1,
            1,
            0x90,
            SemanticPathElement::Op(8),
            None,
            Some(3),
        );
        let changed_operand = fragment_with_site(
            0x1000,
            1,
            1,
            9,
            1,
            1,
            0x90,
            SemanticPathElement::Op(7),
            Some(architectura_core::SemanticOperandSite::new(
                0,
                architectura_core::SemanticOperandRole::Read,
            )),
            Some(3),
        );
        let changed_lane = fragment_with_site(
            0x1000,
            1,
            1,
            9,
            1,
            1,
            0x90,
            SemanticPathElement::Op(7),
            None,
            Some(4),
        );
        let key = instance_key(0x1000, 1, 1, false);

        for changed in [&changed_path, &changed_operand, &changed_lane] {
            assert_ne!(
                baseline.canonical_definition_encoding(limits).unwrap(),
                changed.canonical_definition_encoding(limits).unwrap()
            );
            assert_ne!(
                baseline.canonical_instance_encoding(&key, limits).unwrap(),
                changed.canonical_instance_encoding(&key, limits).unwrap()
            );
            assert_ne!(
                baseline.semantic_definition_fingerprint(limits).unwrap(),
                changed.semantic_definition_fingerprint(limits).unwrap()
            );
            assert_ne!(
                baseline.lift_instance_fingerprint(&key, limits).unwrap(),
                changed.lift_instance_fingerprint(&key, limits).unwrap()
            );
        }
    }

    #[test]
    fn relocatable_pc_constants_redact_only_the_instance_base() {
        let limits = FingerprintLimits::STANDARD;
        let first =
            materialized_pc_fragment(0x1000, Some(ProgramCounterBase::InstructionAddress), 0x24);
        let relocated =
            materialized_pc_fragment(0x8000, Some(ProgramCounterBase::InstructionAddress), 0x24);
        assert_eq!(
            first.canonical_definition_encoding(limits).unwrap(),
            relocated.canonical_definition_encoding(limits).unwrap()
        );
        assert_eq!(
            first.semantic_definition_fingerprint(limits).unwrap(),
            relocated.semantic_definition_fingerprint(limits).unwrap()
        );
        assert_ne!(
            first
                .lift_instance_fingerprint(&instance_key(0x1000, 1, 1, false), limits)
                .unwrap(),
            relocated
                .lift_instance_fingerprint(&instance_key(0x8000, 1, 1, false), limits)
                .unwrap()
        );

        let next_base = materialized_pc_fragment(
            0x1000,
            Some(ProgramCounterBase::NextInstructionAddress),
            0x24,
        );
        let changed_displacement =
            materialized_pc_fragment(0x1000, Some(ProgramCounterBase::InstructionAddress), 0x28);
        let baseline = first.semantic_definition_fingerprint(limits).unwrap();
        assert_ne!(
            baseline,
            next_base.semantic_definition_fingerprint(limits).unwrap()
        );
        assert_ne!(
            baseline,
            changed_displacement
                .semantic_definition_fingerprint(limits)
                .unwrap()
        );

        let generic_first = materialized_pc_fragment(0x1000, None, 0x24);
        let generic_relocated = materialized_pc_fragment(0x8000, None, 0x24);
        assert_ne!(
            generic_first
                .semantic_definition_fingerprint(limits)
                .unwrap(),
            generic_relocated
                .semantic_definition_fingerprint(limits)
                .unwrap()
        );
    }

    #[test]
    fn mismatched_relocatable_pc_origin_is_rejected_before_fingerprinting() {
        let limits = FingerprintLimits::STANDARD;
        let mut fragment =
            materialized_pc_fragment(0x1000, Some(ProgramCounterBase::InstructionAddress), 0x24);
        let Node::Const { value, .. } = &mut fragment.nodes[0] else {
            panic!("fixture must materialize one narrow constant")
        };
        *value ^= 1;

        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::PcDerivedConstantMismatch { .. })
        ));
        assert!(matches!(
            fragment.canonical_definition_encoding(limits),
            Err(FingerprintError::InvalidFragment(error))
                if matches!(*error, crate::ir::ValidationError::PcDerivedConstantMismatch { .. })
        ));
    }

    #[test]
    fn unordered_inputs_have_one_instance_encoding() {
        let limits = FingerprintLimits::STANDARD;
        let base = fragment(0x1000, 1, 1, 9, 1, 1, 0x90);
        let mut left = base.clone();
        add_observation(&mut left, 1, 0x1000, 2);
        add_observation(&mut left, 0, 0x1000, 1);
        let mut right = base;
        add_observation(&mut right, 0, 0x1000, 1);
        add_observation(&mut right, 1, 0x1000, 2);

        assert_eq!(
            left.lift_instance_fingerprint(&instance_key(0x1000, 1, 1, false), limits)
                .unwrap(),
            right
                .lift_instance_fingerprint(&instance_key(0x1000, 1, 1, true), limits)
                .unwrap()
        );
    }

    #[test]
    fn explicit_absence_and_resource_limits_are_distinct_and_bounded() {
        let limits = FingerprintLimits::STANDARD;
        let fragment = fragment(0x1000, 1, 1, 9, 1, 1, 0x90);
        let present = instance_key(0x1000, 1, 1, false);
        let absent = LiftInstanceKey::try_new(
            present.specification.clone(),
            present.architecture.clone(),
            present.decode_context.clone(),
            present.exact_bytes.clone(),
            present.address,
            ExplicitInstanceField::Absent,
            present.code_epoch.clone(),
            present.semantics.clone(),
            limits,
        )
        .unwrap();
        assert_ne!(
            fragment
                .lift_instance_fingerprint(&present, limits)
                .unwrap(),
            fragment.lift_instance_fingerprint(&absent, limits).unwrap()
        );

        let tiny = FingerprintLimits {
            max_canonical_bytes: 32,
            ..limits
        };
        assert!(matches!(
            fragment.canonical_definition_encoding(tiny),
            Err(FingerprintError::CanonicalEncodingLimit { .. })
        ));
    }

    #[test]
    fn schema_two_has_stable_golden_fingerprints() {
        let limits = FingerprintLimits::STANDARD;
        let fragment = fragment(0x1000, 1, 1, 9, 1, 1, 0x90);
        let definition = fragment.canonical_definition_encoding(limits).unwrap();
        let instance = fragment
            .canonical_instance_encoding(&instance_key(0x1000, 1, 1, false), limits)
            .unwrap();
        assert_or_bless_fixture(
            "tests/ir/fixtures/neutral-fragment-v2-definition.hex",
            include_str!("../../tests/ir/fixtures/neutral-fragment-v2-definition.hex"),
            definition.as_bytes(),
        );
        assert_or_bless_fixture(
            "tests/ir/fixtures/neutral-fragment-v2-instance.hex",
            include_str!("../../tests/ir/fixtures/neutral-fragment-v2-instance.hex"),
            instance.as_bytes(),
        );
        let fingerprints = fragment
            .dual_fingerprints(&instance_key(0x1000, 1, 1, false), limits)
            .unwrap();
        assert_or_report_fingerprint(
            "fragment definition",
            &fingerprints.definition.to_hex(),
            "6bc16b7551a41382ac5d85bc83da0959eb0791c3d73b997cdfa9d451d6ab645e",
        );
        assert_or_report_fingerprint(
            "fragment instance",
            &fingerprints.instance.to_hex(),
            "07907109cf9eacae747be3dc2fcfc48d0e0ade959fc493a68fe9744352665a8a",
        );
    }

    #[test]
    fn typed_lane_fields_have_distinct_canonical_encodings() {
        fn lane_fragment(lane: u32, element_bits: u16, second_input: bool) -> Fragment {
            let mut emitter = RtlEmitter::new();
            let first = emitter.temp(128);
            let second = emitter.temp(128);
            let element = emitter.temp(element_bits);
            let vector = if second_input { second } else { first };
            let inserted = emitter.insert_element(vector, element, lane, 128);
            let extracted = emitter.extract_element(inserted, lane, element_bits);
            let mut fragment = emitter.finish_legacy(architectura_core::ControlEffect::FallThrough);
            fragment.external_roots.push(extracted);
            fragment
        }

        let limits = FingerprintLimits::STANDARD;
        let base = lane_fragment(1, 8, false)
            .canonical_definition_encoding(limits)
            .unwrap();
        let different_lane = lane_fragment(2, 8, false)
            .canonical_definition_encoding(limits)
            .unwrap();
        let different_width = lane_fragment(1, 16, false)
            .canonical_definition_encoding(limits)
            .unwrap();
        let different_input = lane_fragment(1, 8, true)
            .canonical_definition_encoding(limits)
            .unwrap();

        assert_ne!(base, different_lane);
        assert_ne!(base, different_width);
        assert_ne!(base, different_input);
        for tag in [b"extract-element".as_slice(), b"insert-element".as_slice()] {
            assert!(base
                .as_bytes()
                .windows(tag.len())
                .any(|window| window == tag));
        }
        assert_eq!(
            FRAGMENT_FINGERPRINT_SCHEMA_VERSION,
            FragmentFingerprintSchemaVersion { major: 2, minor: 5 }
        );
    }

    #[test]
    fn permitted_subset_has_a_distinct_revision_two_wire_discriminant() {
        let limits = FingerprintLimits::STANDARD;
        let baseline = fragment(0x1000, 1, 1, 9, 1, 1, 0x90);
        let mut progressive = baseline.clone();
        progressive.transaction = architectura_core::TransactionModel::Progressive;
        let mut permitted = baseline.clone();
        permitted.transaction = architectura_core::TransactionModel::PermittedMemorySubset;

        let baseline_encoding = baseline.canonical_definition_encoding(limits).unwrap();
        let progressive_encoding = progressive.canonical_definition_encoding(limits).unwrap();
        let permitted_encoding = permitted.canonical_definition_encoding(limits).unwrap();
        assert_ne!(baseline_encoding, progressive_encoding);
        assert_ne!(baseline_encoding, permitted_encoding);
        assert_ne!(progressive_encoding, permitted_encoding);
        assert!(permitted_encoding
            .as_bytes()
            .windows(b"permitted-memory-subset".len())
            .any(|window| window == b"permitted-memory-subset"));
        assert_eq!(CORE_SEMANTIC_WIRE_REVISION, 2);
    }

    #[test]
    fn whole_function_definition_relocates_but_instance_does_not() {
        let limits = FingerprintLimits::STANDARD;
        let first = function_fixture(0x1000, 1);
        let relocated = function_fixture(0x8000, 2);

        assert_eq!(
            first.semantic_definition_fingerprint(limits).unwrap(),
            relocated.semantic_definition_fingerprint(limits).unwrap()
        );
        assert_ne!(
            first
                .lift_instance_fingerprint(&function_key(0x1000, 1), limits)
                .unwrap(),
            relocated
                .lift_instance_fingerprint(&function_key(0x8000, 2), limits)
                .unwrap()
        );
    }

    #[test]
    fn provisional_cfg_frontiers_have_distinct_function_fingerprints() {
        let limits = FingerprintLimits::STANDARD;
        let mut architectural = Function::new(BlockId(0));
        architectural.insert_block(BasicBlock::new(BlockId(0), 0x1000));
        let mut provisional = Function::new(BlockId(0));
        provisional.insert_provisional_block(BasicBlock::new(BlockId(0), 0x1000));

        assert_ne!(
            architectural.canonical_definition_encoding(limits).unwrap(),
            provisional.canonical_definition_encoding(limits).unwrap()
        );
    }

    #[test]
    fn terminal_trap_payload_participates_in_function_fingerprints() {
        fn trap(vector: u64) -> architectura_core::ControlTrap {
            architectura_core::ControlTrap::new(
                architectura_core::FaultKind::software("INT"),
                architectura_core::TrapPayload::Immediate(
                    architectura_core::TrapImmediate::try_new(
                        architectura_core::TrapImmediateRole::Vector,
                        vector,
                        8,
                        architectura_core::TrapImmediateSource::EncodedOperand(0),
                    )
                    .unwrap(),
                ),
            )
        }

        let limits = FingerprintLimits::STANDARD;
        let mut first = function_fixture(0x1000, 1);
        first.block_mut(BlockId(0)).unwrap().terminator = Terminator::Trap { trap: trap(3) };
        first.validate().unwrap();
        let mut second = function_fixture(0x1000, 1);
        second.block_mut(BlockId(0)).unwrap().terminator = Terminator::Trap { trap: trap(4) };
        second.validate().unwrap();

        assert_ne!(
            first.semantic_definition_fingerprint(limits).unwrap(),
            second.semantic_definition_fingerprint(limits).unwrap()
        );
    }

    #[test]
    fn whole_function_instance_key_is_exact_and_bounded() {
        let limits = FingerprintLimits::STANDARD;
        let function = function_fixture(0x1000, 1);
        let empty = FunctionInstanceKey::try_from_entries([], limits).unwrap();
        assert!(matches!(
            function.canonical_instance_encoding(&empty, limits),
            Err(FingerprintError::MissingFunctionFragment(
                FunctionFragmentSite {
                    block: BlockId(0),
                    fragment: 0
                }
            ))
        ));

        let unexpected_site = FunctionFragmentSite {
            block: BlockId(7),
            fragment: 0,
        };
        let unexpected = FunctionInstanceKey::try_from_entries(
            [
                (
                    FunctionFragmentSite {
                        block: BlockId(0),
                        fragment: 0,
                    },
                    instance_key(0x1000, 1, 1, false),
                ),
                (unexpected_site, instance_key(0x1000, 1, 1, false)),
            ],
            limits,
        )
        .unwrap();
        assert!(matches!(
            function.canonical_instance_encoding(&unexpected, limits),
            Err(FingerprintError::UnexpectedFunctionFragment(site)) if site == unexpected_site
        ));

        let tiny = FingerprintLimits {
            max_function_fragments: 1,
            ..limits
        };
        let duplicate = FunctionInstanceKey::try_from_entries(
            [
                (
                    FunctionFragmentSite {
                        block: BlockId(0),
                        fragment: 0,
                    },
                    instance_key(0x1000, 1, 1, false),
                ),
                (
                    FunctionFragmentSite {
                        block: BlockId(0),
                        fragment: 1,
                    },
                    instance_key(0x1001, 1, 1, false),
                ),
            ],
            tiny,
        );
        assert!(matches!(
            duplicate,
            Err(FingerprintError::FieldTooLarge {
                field: "function fragment count",
                ..
            })
        ));
    }

    #[test]
    fn whole_function_schema_two_has_stable_golden_fingerprints() {
        let limits = FingerprintLimits::STANDARD;
        let function = function_fixture(0x1000, 1);
        let definition = function.canonical_definition_encoding(limits).unwrap();
        let instance = function
            .canonical_instance_encoding(&function_key(0x1000, 1), limits)
            .unwrap();
        assert_or_bless_fixture(
            "tests/ir/fixtures/neutral-function-v2-definition.hex",
            include_str!("../../tests/ir/fixtures/neutral-function-v2-definition.hex"),
            definition.as_bytes(),
        );
        assert_or_bless_fixture(
            "tests/ir/fixtures/neutral-function-v2-instance.hex",
            include_str!("../../tests/ir/fixtures/neutral-function-v2-instance.hex"),
            instance.as_bytes(),
        );
        let fingerprints = function
            .dual_fingerprints(&function_key(0x1000, 1), limits)
            .unwrap();
        assert_or_report_fingerprint(
            "function definition",
            &fingerprints.definition.to_hex(),
            "27bcfa36c0799374bcd2bfec8e8477c7b37f6d26256a9e22717cc9020c0aba25",
        );
        assert_or_report_fingerprint(
            "function instance",
            &fingerprints.instance.to_hex(),
            "b921023e8ef50bbdeafc1e41edfc3557685a4b08951bd560f56e1c3cbd05ab40",
        );
    }
}
