//! Architectural choices and deterministic provider/replay support.
//!
//! A choice is an ISA-level source of allowed behaviors.  It is a stable typed
//! value, never target-language poison.  Correlation is described explicitly by
//! [`ChoiceScope`]; [`ChoiceId`] identifies the producing semantic site.

use core::fmt;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Stable identity of a choice-producing site within a semantic definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChoiceId(pub u32);

impl ChoiceId {
    pub const fn new(id: u32) -> Self {
        Self(id)
    }
}

/// Stable key shared by choice sites that are architecturally correlated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChoiceKey(pub u64);

impl ChoiceKey {
    pub const fn new(key: u64) -> Self {
        Self(key)
    }
}

/// Why the architecture admits more than one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ChoiceKind {
    /// The ISA leaves the value unspecified within its declared domain.
    Unspecified,
    /// The ISA admits a constrained set of unpredictable alternatives.
    ConstrainedUnpredictable,
    /// The value is selected by an implementation or machine profile.
    ImplementationDefined,
    /// The value is supplied by architecture-visible external state.
    Environment,
    /// The instruction observes randomness or entropy.
    Entropy,
    /// Architectural state has not yet acquired a defined value.
    Uninitialized,
}

/// Lifetime and correlation of a choice selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ChoiceScope {
    /// Each explicit observation site selects independently.
    FreshPerObservation,
    /// One produced SSA value is selected once and is stable at all of its uses.
    ProducedValue,
    /// Sites carrying the request's key correlate within one instruction execution.
    InstructionExecution,
    /// Sites carrying the request's key correlate for an execution/session.
    ExecutionSession,
    /// Sites carrying the request's key correlate for a machine or implementation profile.
    MachineProfile,
    /// A caller must supply the value associated with the request's key.
    ExternallySupplied,
}

impl ChoiceScope {
    pub const fn requires_correlation_key(self) -> bool {
        matches!(
            self,
            Self::InstructionExecution
                | Self::ExecutionSession
                | Self::MachineProfile
                | Self::ExternallySupplied
        )
    }

    /// Whether one keyed selection outlives an individual instruction
    /// execution and therefore requires an explicit caller-owned binding
    /// environment (or a symbolic/capture sink that preserves the request).
    pub const fn is_persistent(self) -> bool {
        matches!(
            self,
            Self::ExecutionSession | Self::MachineProfile | Self::ExternallySupplied
        )
    }
}

/// One constant in a statically authored finite choice domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct ChoiceAlternativeRef<'a> {
    /// Canonical little-endian 64-bit limbs; omitted high limbs are zero.
    pub limbs: &'a [u64],
}

impl<'a> ChoiceAlternativeRef<'a> {
    pub const fn new(limbs: &'a [u64]) -> Self {
        Self { limbs }
    }
}

/// Statically authored finite-domain alternative.
pub type ChoiceAlternative = ChoiceAlternativeRef<'static>;

/// Values allowed at a choice site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
#[non_exhaustive]
pub enum ChoiceDomainRef<'a> {
    /// Every bitvector of the choice width is permitted.
    Any,
    /// Bits set in `known_zero` must be zero; bits set in `known_one` must be one.
    Masked {
        known_zero: &'a [u64],
        known_one: &'a [u64],
    },
    /// Inclusive unsigned range, represented in little-endian limbs.
    UnsignedRange { min: &'a [u64], max: &'a [u64] },
    /// A non-empty finite set of bitvectors.
    Finite(&'a [ChoiceAlternativeRef<'a>]),
}

/// Choice domain embedded in a statically authored semantic program.
pub type ChoiceDomain = ChoiceDomainRef<'static>;

/// Static portion of a choice embedded in a [`crate::vm::MicroOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct ChoiceTemplateRef<'a> {
    pub kind: ChoiceKind,
    pub scope: ChoiceScope,
    pub correlation: Option<ChoiceKey>,
    pub domain: ChoiceDomainRef<'a>,
}

impl<'a> ChoiceTemplateRef<'a> {
    pub const fn new(
        kind: ChoiceKind,
        scope: ChoiceScope,
        correlation: Option<ChoiceKey>,
        domain: ChoiceDomainRef<'a>,
    ) -> Self {
        Self {
            kind,
            scope,
            correlation,
            domain,
        }
    }

    /// The normal replacement for an architecturally undefined produced value.
    pub const fn unspecified() -> Self {
        Self::new(
            ChoiceKind::Unspecified,
            ChoiceScope::ProducedValue,
            None,
            ChoiceDomain::Any,
        )
    }

    /// Resolve the dynamic width of a statically authored choice.
    pub const fn resolve(self, bits: u16) -> ChoiceRequestRef<'a> {
        ChoiceRequestRef {
            bits,
            kind: self.kind,
            scope: self.scope,
            correlation: self.correlation,
            domain: self.domain,
        }
    }
}

/// Choice template embedded in a statically authored semantic program.
pub type ChoiceTemplate = ChoiceTemplateRef<'static>;

/// Fully resolved choice request passed to an emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct ChoiceRequestRef<'a> {
    pub bits: u16,
    pub kind: ChoiceKind,
    pub scope: ChoiceScope,
    pub correlation: Option<ChoiceKey>,
    pub domain: ChoiceDomainRef<'a>,
}

impl<'a> ChoiceRequestRef<'a> {
    pub const fn template(self) -> ChoiceTemplateRef<'a> {
        ChoiceTemplateRef::new(self.kind, self.scope, self.correlation, self.domain)
    }

    /// Attach the stable identity allocated by the materializing emitter.
    pub const fn materialize(self, id: ChoiceId) -> ChoiceSpecRef<'a> {
        ChoiceSpecRef { id, request: self }
    }

    pub fn validate(self) -> Result<(), ChoiceValidationError> {
        validate_scope(self.scope, self.correlation)?;
        validate_domain(self.bits, self.domain)
    }

    pub fn accepts(self, value: &ChoiceBits) -> Result<bool, ChoiceValidationError> {
        self.validate()?;
        if value.bits != self.bits {
            return Ok(false);
        }
        Ok(match self.domain {
            ChoiceDomainRef::Any => true,
            ChoiceDomainRef::Masked {
                known_zero,
                known_one,
            } => value.limbs.iter().enumerate().all(|(i, limb)| {
                let zero = known_zero.get(i).copied().unwrap_or(0);
                let one = known_one.get(i).copied().unwrap_or(0);
                limb & zero == 0 && limb & one == one
            }),
            ChoiceDomainRef::UnsignedRange { min, max } => {
                cmp_limbs(&value.limbs, min).is_ge() && cmp_limbs(&value.limbs, max).is_le()
            }
            ChoiceDomainRef::Finite(values) => values
                .iter()
                .any(|candidate| limbs_equal(&value.limbs, candidate.limbs)),
        })
    }
}

/// Resolved choice request whose domain has static storage.
pub type ChoiceRequest = ChoiceRequestRef<'static>;

/// Caller-assigned stable namespace for one persistent choice scope.
///
/// Namespace values are part of serialized/backend-visible choice identity.
/// Callers must therefore use distinct values for semantically distinct
/// sessions, machine profiles, or external binding sets. They are deliberately
/// explicit rather than process counters so identical lifts produce identical
/// backend IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChoiceBindingNamespace(pub u128);

impl ChoiceBindingNamespace {
    pub const fn new(namespace: u128) -> Self {
        Self(namespace)
    }
}

/// Scope-specific namespaces used by a [`ChoiceBindingEnvironment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChoiceBindingNamespaces {
    pub execution_session: ChoiceBindingNamespace,
    pub machine_profile: ChoiceBindingNamespace,
    pub externally_supplied: ChoiceBindingNamespace,
}

impl ChoiceBindingNamespaces {
    pub const fn new(
        execution_session: ChoiceBindingNamespace,
        machine_profile: ChoiceBindingNamespace,
        externally_supplied: ChoiceBindingNamespace,
    ) -> Self {
        Self {
            execution_session,
            machine_profile,
            externally_supplied,
        }
    }

    /// Return the explicit namespace for a persistent scope.
    pub const fn for_scope(self, scope: ChoiceScope) -> Option<ChoiceBindingNamespace> {
        match scope {
            ChoiceScope::ExecutionSession => Some(self.execution_session),
            ChoiceScope::MachineProfile => Some(self.machine_profile),
            ChoiceScope::ExternallySupplied => Some(self.externally_supplied),
            _ => None,
        }
    }
}

/// Backend-neutral identity of one persistent architectural choice binding.
///
/// This contains only semantic identifiers. Backends must materialize their own
/// module/routine-local values and must never store an SSA handle here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChoiceBindingIdentity {
    scope: ChoiceScope,
    namespace: ChoiceBindingNamespace,
    key: ChoiceKey,
}

impl ChoiceBindingIdentity {
    pub const fn scope(self) -> ChoiceScope {
        self.scope
    }

    pub const fn namespace(self) -> ChoiceBindingNamespace {
        self.namespace
    }

    pub const fn key(self) -> ChoiceKey {
        self.key
    }

    /// Stable compact tag used by backend encodings of the three supported
    /// persistent scopes.
    pub fn scope_tag(self) -> u8 {
        match self.scope {
            ChoiceScope::ExecutionSession => 1,
            ChoiceScope::MachineProfile => 2,
            ChoiceScope::ExternallySupplied => 3,
            _ => unreachable!("choice binding identities only use persistent scopes"),
        }
    }
}

/// Failure to register or reuse a persistent choice binding.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChoiceBindingError {
    InvalidRequest(ChoiceValidationError),
    UnsupportedScope(ChoiceScope),
    /// The emitter was not configured with a persistent binding environment.
    MissingEnvironment {
        scope: ChoiceScope,
        key: ChoiceKey,
    },
    IncompatibleRequest {
        identity: ChoiceBindingIdentity,
        existing: Box<ChoiceRequest>,
        requested: Box<ChoiceRequest>,
    },
}

impl fmt::Display for ChoiceBindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(error) => write!(f, "invalid persistent choice request: {error}"),
            Self::UnsupportedScope(scope) => {
                write!(f, "choice scope {scope:?} is not persistent across emitters")
            }
            Self::MissingEnvironment { scope, key } => write!(
                f,
                "persistent choice {scope:?}/{} requires an explicit binding environment",
                key.0
            ),
            Self::IncompatibleRequest { identity, .. } => write!(
                f,
                "persistent choice binding {:?}/0x{:032x}/{} was reused with an incompatible request",
                identity.scope, identity.namespace.0, identity.key.0
            ),
        }
    }
}

impl std::error::Error for ChoiceBindingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidRequest(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Debug)]
struct ChoiceBindingRegistry {
    namespaces: ChoiceBindingNamespaces,
    requests: Mutex<HashMap<ChoiceBindingIdentity, ChoiceRequest>>,
}

/// Caller-owned registry for persistent choices shared across emitters.
///
/// Clones share the same compatibility registry. The returned binding identity
/// is the deterministic tuple `(scope, explicit namespace, correlation key)`,
/// so separate backends can encode the same semantic source without sharing
/// backend-owned values. Independently-created environments that describe
/// distinct semantic worlds must use distinct explicit namespaces.
#[derive(Clone, Debug)]
pub struct ChoiceBindingEnvironment {
    registry: Arc<ChoiceBindingRegistry>,
}

impl ChoiceBindingEnvironment {
    pub fn new(namespaces: ChoiceBindingNamespaces) -> Self {
        Self {
            registry: Arc::new(ChoiceBindingRegistry {
                namespaces,
                requests: Mutex::new(HashMap::new()),
            }),
        }
    }

    pub fn namespaces(&self) -> ChoiceBindingNamespaces {
        self.registry.namespaces
    }

    /// Validate and register a persistent request, returning its stable
    /// backend-neutral identity. Reusing the identity with any different width,
    /// kind, scope, key, or domain is rejected across all clones.
    pub fn bind(
        &self,
        request: ChoiceRequest,
    ) -> Result<ChoiceBindingIdentity, ChoiceBindingError> {
        request
            .validate()
            .map_err(ChoiceBindingError::InvalidRequest)?;
        let Some(namespace) = self.registry.namespaces.for_scope(request.scope) else {
            return Err(ChoiceBindingError::UnsupportedScope(request.scope));
        };
        let key = request
            .correlation
            .expect("validated persistent choice request has a key");
        let identity = ChoiceBindingIdentity {
            scope: request.scope,
            namespace,
            key,
        };
        let mut requests = self
            .registry
            .requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = requests.get(&identity) {
            if *existing != request {
                return Err(ChoiceBindingError::IncompatibleRequest {
                    identity,
                    existing: Box::new(*existing),
                    requested: Box::new(request),
                });
            }
        } else {
            requests.insert(identity, request);
        }
        Ok(identity)
    }
}

/// A materialized choice with the stable identity of its produced value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct ChoiceSpecRef<'a> {
    pub id: ChoiceId,
    pub request: ChoiceRequestRef<'a>,
}

impl ChoiceSpecRef<'_> {
    pub fn validate(self) -> Result<(), ChoiceValidationError> {
        self.request.validate()
    }

    pub fn accepts(self, value: &ChoiceBits) -> Result<bool, ChoiceValidationError> {
        self.request.accepts(value)
    }
}

/// Materialized choice whose domain has static storage.
pub type ChoiceSpec = ChoiceSpecRef<'static>;

/// Owned canonical bitvector selected by a concrete choice provider.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct ChoiceBits {
    bits: u16,
    limbs: Box<[u64]>,
}

impl ChoiceBits {
    /// Construct a canonical value, rejecting bits outside the declared width.
    pub fn new(bits: u16, limbs: &[u64]) -> Result<Self, ChoiceValidationError> {
        validate_width(bits)?;
        let count = limb_count(bits);
        if limbs
            .get(count..)
            .is_some_and(|rest| rest.iter().any(|&x| x != 0))
        {
            return Err(ChoiceValidationError::ValueOutsideWidth);
        }
        if count != 0 && !bits.is_multiple_of(64) {
            let high_mask = !low_mask(bits % 64);
            if limbs.get(count - 1).copied().unwrap_or(0) & high_mask != 0 {
                return Err(ChoiceValidationError::ValueOutsideWidth);
            }
        }
        let mut canonical = vec![0; count];
        let copied = count.min(limbs.len());
        canonical[..copied].copy_from_slice(&limbs[..copied]);
        Ok(Self {
            bits,
            limbs: canonical.into_boxed_slice(),
        })
    }

    pub const fn bits(&self) -> u16 {
        self.bits
    }

    pub fn limbs(&self) -> &[u64] {
        &self.limbs
    }
}

/// The largest limb sequence that any supported `u16` bit width can require.
///
/// Serde must enforce this while consuming the sequence rather than first
/// collecting an attacker-controlled number of limbs into a `Vec`.
#[cfg(feature = "serde")]
const MAX_SERIALIZED_CHOICE_LIMBS: usize = (u16::MAX as usize).div_ceil(64);

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for ChoiceBits {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            bits: u16,
            limbs: BoundedChoiceLimbs,
        }

        let wire = Wire::deserialize(deserializer)?;
        Self::new(wire.bits, &wire.limbs.0).map_err(serde::de::Error::custom)
    }
}

/// Serde-only storage that caps allocation and rejects a 1,025th limb while
/// the input sequence is being consumed.
#[cfg(feature = "serde")]
struct BoundedChoiceLimbs(Vec<u64>);

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for BoundedChoiceLimbs {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BoundedChoiceLimbsVisitor;

        impl<'de> serde::de::Visitor<'de> for BoundedChoiceLimbsVisitor {
            type Value = BoundedChoiceLimbs;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    formatter,
                    "at most {MAX_SERIALIZED_CHOICE_LIMBS} little-endian u64 limbs"
                )
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let capacity = sequence
                    .size_hint()
                    .unwrap_or(0)
                    .min(MAX_SERIALIZED_CHOICE_LIMBS);
                let mut limbs = Vec::with_capacity(capacity);
                while limbs.len() < MAX_SERIALIZED_CHOICE_LIMBS {
                    let Some(limb) = sequence.next_element()? else {
                        return Ok(BoundedChoiceLimbs(limbs));
                    };
                    limbs.push(limb);
                }
                if sequence.next_element::<u64>()?.is_some() {
                    return Err(serde::de::Error::invalid_length(
                        MAX_SERIALIZED_CHOICE_LIMBS + 1,
                        &self,
                    ));
                }
                Ok(BoundedChoiceLimbs(limbs))
            }
        }

        deserializer.deserialize_seq(BoundedChoiceLimbsVisitor)
    }
}

/// Dynamic occurrence information supplied when a choice is observed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChoiceContext {
    /// Consumer-defined stable instruction-execution identity.
    pub instruction_execution: u64,
    /// Deterministic ordinal of this explicit observation in that execution.
    pub observation: u32,
    /// Consumer-defined execution/session identity.
    pub session: u64,
    /// Consumer-defined machine/profile identity.
    pub machine_profile: u64,
}

/// One deterministic provider observation, suitable for record/replay in tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChoiceObservation {
    pub spec: ChoiceSpec,
    pub context: ChoiceContext,
    pub value: ChoiceBits,
}

/// Failure to supply a valid architectural choice.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChoiceProviderError {
    MissingExternal {
        id: ChoiceId,
        key: ChoiceKey,
    },
    Unsupported {
        id: ChoiceId,
    },
    InvalidValue {
        id: ChoiceId,
        error: ChoiceValidationError,
    },
    ValueOutsideDomain {
        id: ChoiceId,
    },
    ReplayExhausted,
    ReplayMismatch {
        index: usize,
    },
    CorrelationMismatch {
        key: ChoiceKey,
    },
    Source(String),
}

impl fmt::Display for ChoiceProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingExternal { id, key } => {
                write!(
                    f,
                    "missing externally supplied choice {} for key {}",
                    id.0, key.0
                )
            }
            Self::Unsupported { id } => write!(f, "unsupported choice provider for {}", id.0),
            Self::InvalidValue { id, error } => {
                write!(f, "invalid value for choice {}: {error}", id.0)
            }
            Self::ValueOutsideDomain { id } => {
                write!(f, "provider value is outside choice {} domain", id.0)
            }
            Self::ReplayExhausted => f.write_str("choice replay is exhausted"),
            Self::ReplayMismatch { index } => {
                write!(f, "choice replay request differs at observation {index}")
            }
            Self::CorrelationMismatch { key } => {
                write!(
                    f,
                    "correlated choice key {} has incompatible requests",
                    key.0
                )
            }
            Self::Source(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ChoiceProviderError {}

/// Injectable source for concrete architectural choices.
pub trait ChoiceProvider {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<ChoiceBits, ChoiceProviderError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CorrelationInstance {
    Instruction(u64, ChoiceKey),
    Session(u64, ChoiceKey),
    Machine(u64, ChoiceKey),
    External(ChoiceKey),
}

/// Enforces [`ChoiceScope`] correlation around an arbitrary value source.
///
/// Fresh/per-produced requests reach the source every time. Keyed requests are
/// selected once for the corresponding instruction, session, machine profile,
/// or external key and then replayed from this cache. Reusing a key with an
/// incompatible request is rejected.
#[derive(Clone, Debug)]
pub struct ScopedChoiceProvider<P> {
    inner: P,
    correlated: HashMap<CorrelationInstance, (ChoiceRequest, ChoiceBits)>,
}

impl<P> ScopedChoiceProvider<P> {
    pub fn new(inner: P) -> Self {
        Self {
            inner,
            correlated: HashMap::new(),
        }
    }

    pub fn into_inner(self) -> P {
        self.inner
    }

    pub fn clear_instruction(&mut self, instruction_execution: u64) {
        self.correlated.retain(|instance, _| {
            !matches!(instance, CorrelationInstance::Instruction(id, _) if *id == instruction_execution)
        });
    }

    pub fn clear_session(&mut self, session: u64) {
        self.correlated.retain(|instance, _| {
            !matches!(instance, CorrelationInstance::Session(id, _) if *id == session)
        });
    }
}

impl<P: ChoiceProvider> ChoiceProvider for ScopedChoiceProvider<P> {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<ChoiceBits, ChoiceProviderError> {
        spec.validate()
            .map_err(|error| ChoiceProviderError::InvalidValue { id: spec.id, error })?;
        let request = spec.request;
        let instance = match (request.scope, request.correlation) {
            (ChoiceScope::FreshPerObservation | ChoiceScope::ProducedValue, None) => None,
            (ChoiceScope::InstructionExecution, Some(key)) => Some(
                CorrelationInstance::Instruction(context.instruction_execution, key),
            ),
            (ChoiceScope::ExecutionSession, Some(key)) => {
                Some(CorrelationInstance::Session(context.session, key))
            }
            (ChoiceScope::MachineProfile, Some(key)) => {
                Some(CorrelationInstance::Machine(context.machine_profile, key))
            }
            (ChoiceScope::ExternallySupplied, Some(key)) => {
                Some(CorrelationInstance::External(key))
            }
            _ => unreachable!("validated choice scope/key pairing"),
        };
        if let Some(instance) = instance {
            if let Some((cached_request, value)) = self.correlated.get(&instance) {
                if *cached_request != request {
                    return Err(ChoiceProviderError::CorrelationMismatch {
                        key: request.correlation.expect("keyed instance"),
                    });
                }
                return Ok(value.clone());
            }
            let value = self.inner.choose(spec, context)?;
            validate_provider_value(spec, &value)?;
            self.correlated.insert(instance, (request, value.clone()));
            return Ok(value);
        }
        let value = self.inner.choose(spec, context)?;
        validate_provider_value(spec, &value)?;
        Ok(value)
    }
}

/// Provider wrapper that validates and records every returned selection.
#[derive(Clone, Debug)]
pub struct RecordingChoiceProvider<P> {
    inner: P,
    observations: Vec<ChoiceObservation>,
}

impl<P> RecordingChoiceProvider<P> {
    pub fn new(inner: P) -> Self {
        Self {
            inner,
            observations: Vec::new(),
        }
    }

    pub fn observations(&self) -> &[ChoiceObservation] {
        &self.observations
    }

    pub fn into_parts(self) -> (P, Vec<ChoiceObservation>) {
        (self.inner, self.observations)
    }
}

impl<P: ChoiceProvider> ChoiceProvider for RecordingChoiceProvider<P> {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<ChoiceBits, ChoiceProviderError> {
        let value = self.inner.choose(spec, context)?;
        validate_provider_value(spec, &value)?;
        self.observations.push(ChoiceObservation {
            spec,
            context,
            value: value.clone(),
        });
        Ok(value)
    }
}

fn validate_provider_value(
    spec: ChoiceSpec,
    value: &ChoiceBits,
) -> Result<(), ChoiceProviderError> {
    match spec.accepts(value) {
        Ok(true) => Ok(()),
        Ok(false) => Err(ChoiceProviderError::ValueOutsideDomain { id: spec.id }),
        Err(error) => Err(ChoiceProviderError::InvalidValue { id: spec.id, error }),
    }
}

/// Deterministic provider that replays an exact observation sequence.
#[derive(Clone, Debug)]
pub struct ReplayChoiceProvider {
    observations: Vec<ChoiceObservation>,
    cursor: usize,
}

impl ReplayChoiceProvider {
    pub fn new(observations: Vec<ChoiceObservation>) -> Self {
        Self {
            observations,
            cursor: 0,
        }
    }

    pub const fn consumed(&self) -> usize {
        self.cursor
    }

    pub fn is_complete(&self) -> bool {
        self.cursor == self.observations.len()
    }
}

impl ChoiceProvider for ReplayChoiceProvider {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<ChoiceBits, ChoiceProviderError> {
        let index = self.cursor;
        let Some(observation) = self.observations.get(index) else {
            return Err(ChoiceProviderError::ReplayExhausted);
        };
        if observation.spec != spec || observation.context != context {
            return Err(ChoiceProviderError::ReplayMismatch { index });
        }
        validate_provider_value(spec, &observation.value)?;
        self.cursor += 1;
        Ok(observation.value.clone())
    }
}

/// Invalid choice metadata or a non-canonical bitvector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChoiceValidationError {
    ZeroWidth,
    MissingCorrelationKey,
    UnexpectedCorrelationKey,
    ValueOutsideWidth,
    ConflictingKnownBits,
    ReversedRange,
    EmptyFiniteDomain,
    NonCanonicalDomainValue,
}

impl fmt::Display for ChoiceValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroWidth => "choice width is zero",
            Self::MissingCorrelationKey => "choice scope requires a correlation key",
            Self::UnexpectedCorrelationKey => "choice scope does not accept a correlation key",
            Self::ValueOutsideWidth => "value has bits outside the choice width",
            Self::ConflictingKnownBits => "a choice bit is constrained to both zero and one",
            Self::ReversedRange => "choice range minimum exceeds its maximum",
            Self::EmptyFiniteDomain => "finite choice domain is empty",
            Self::NonCanonicalDomainValue => "choice domain contains a value outside its width",
        })
    }
}

impl std::error::Error for ChoiceValidationError {}

fn validate_scope(
    scope: ChoiceScope,
    correlation: Option<ChoiceKey>,
) -> Result<(), ChoiceValidationError> {
    match (scope.requires_correlation_key(), correlation.is_some()) {
        (true, false) => Err(ChoiceValidationError::MissingCorrelationKey),
        (false, true) => Err(ChoiceValidationError::UnexpectedCorrelationKey),
        _ => Ok(()),
    }
}

fn validate_width(bits: u16) -> Result<(), ChoiceValidationError> {
    if bits == 0 {
        Err(ChoiceValidationError::ZeroWidth)
    } else {
        Ok(())
    }
}

fn validate_domain(bits: u16, domain: ChoiceDomainRef<'_>) -> Result<(), ChoiceValidationError> {
    validate_width(bits)?;
    match domain {
        ChoiceDomainRef::Any => Ok(()),
        ChoiceDomainRef::Masked {
            known_zero,
            known_one,
        } => {
            validate_static_limbs(bits, known_zero)?;
            validate_static_limbs(bits, known_one)?;
            let count = limb_count(bits);
            if (0..count).any(|i| {
                known_zero.get(i).copied().unwrap_or(0) & known_one.get(i).copied().unwrap_or(0)
                    != 0
            }) {
                Err(ChoiceValidationError::ConflictingKnownBits)
            } else {
                Ok(())
            }
        }
        ChoiceDomainRef::UnsignedRange { min, max } => {
            validate_static_limbs(bits, min)?;
            validate_static_limbs(bits, max)?;
            if cmp_limbs(min, max).is_gt() {
                Err(ChoiceValidationError::ReversedRange)
            } else {
                Ok(())
            }
        }
        ChoiceDomainRef::Finite(values) => {
            if values.is_empty() {
                return Err(ChoiceValidationError::EmptyFiniteDomain);
            }
            for value in values {
                validate_static_limbs(bits, value.limbs)?;
            }
            Ok(())
        }
    }
}

fn validate_static_limbs(bits: u16, limbs: &[u64]) -> Result<(), ChoiceValidationError> {
    let count = limb_count(bits);
    if limbs
        .get(count..)
        .is_some_and(|rest| rest.iter().any(|&x| x != 0))
    {
        return Err(ChoiceValidationError::NonCanonicalDomainValue);
    }
    if count != 0 && !bits.is_multiple_of(64) {
        let high_mask = !low_mask(bits % 64);
        if limbs.get(count - 1).copied().unwrap_or(0) & high_mask != 0 {
            return Err(ChoiceValidationError::NonCanonicalDomainValue);
        }
    }
    Ok(())
}

const fn limb_count(bits: u16) -> usize {
    (bits as usize).div_ceil(64)
}

const fn low_mask(bits: u16) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

fn cmp_limbs(a: &[u64], b: &[u64]) -> core::cmp::Ordering {
    let count = a.len().max(b.len());
    for i in (0..count).rev() {
        match a
            .get(i)
            .copied()
            .unwrap_or(0)
            .cmp(&b.get(i).copied().unwrap_or(0))
        {
            core::cmp::Ordering::Equal => {}
            order => return order,
        }
    }
    core::cmp::Ordering::Equal
}

fn limbs_equal(a: &[u64], b: &[u64]) -> bool {
    cmp_limbs(a, b).is_eq()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASK_ZERO: &[u64] = &[0b1000];
    const MASK_ONE: &[u64] = &[0b0010];

    #[test]
    fn choice_bits_are_canonical_and_width_checked() {
        let value = ChoiceBits::new(80, &[7]).unwrap();
        assert_eq!(value.limbs(), &[7, 0]);
        assert_eq!(
            ChoiceBits::new(80, &[0, 1 << 16]),
            Err(ChoiceValidationError::ValueOutsideWidth)
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn choice_bits_serde_roundtrips_valid_wide_values() {
        for value in [
            ChoiceBits::new(80, &[u64::MAX, 0xabcd]).unwrap(),
            ChoiceBits::new(130, &[1, 2, 3]).unwrap(),
        ] {
            let json = serde_json::to_string(&value).unwrap();
            let decoded: ChoiceBits = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, value);
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn choice_bits_serde_revalidates_and_canonicalizes_limbs() {
        assert!(
            serde_json::from_str::<ChoiceBits>(r#"{"bits":0,"limbs":[]}"#).is_err(),
            "zero-width private state must not be materialized"
        );
        assert!(
            serde_json::from_str::<ChoiceBits>(r#"{"bits":80,"limbs":[0,65536]}"#).is_err(),
            "set bits above the declared width must be rejected"
        );
        assert!(
            serde_json::from_str::<ChoiceBits>(r#"{"bits":64,"limbs":[0,1]}"#).is_err(),
            "nonzero extra limbs must be rejected"
        );

        let short: ChoiceBits = serde_json::from_str(r#"{"bits":130,"limbs":[9]}"#).unwrap();
        assert_eq!(short.limbs(), &[9, 0, 0]);
        assert_eq!(
            serde_json::to_string(&short).unwrap(),
            r#"{"bits":130,"limbs":[9,0,0]}"#
        );

        let omitted: ChoiceBits = serde_json::from_str(r#"{"bits":130,"limbs":[]}"#).unwrap();
        assert_eq!(omitted.limbs(), &[0, 0, 0]);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn choice_bits_serde_rejects_hostile_limb_sequences_while_bounded() {
        let hostile = format!(
            r#"{{"bits":65535,"limbs":[{}]}}"#,
            std::iter::repeat_n("0", 10_000)
                .collect::<Vec<_>>()
                .join(",")
        );
        let error = serde_json::from_str::<ChoiceBits>(&hostile).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("at most 1024 little-endian u64 limbs"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn domains_validate_and_accept_wide_values() {
        let spec = ChoiceTemplate::new(
            ChoiceKind::ConstrainedUnpredictable,
            ChoiceScope::ProducedValue,
            None,
            ChoiceDomain::Masked {
                known_zero: MASK_ZERO,
                known_one: MASK_ONE,
            },
        )
        .resolve(130);
        assert!(spec
            .accepts(&ChoiceBits::new(130, &[0b0010]).unwrap())
            .unwrap());
        assert!(!spec
            .accepts(&ChoiceBits::new(130, &[0b1010]).unwrap())
            .unwrap());
    }

    #[derive(Clone, Debug)]
    struct ConstantProvider(ChoiceBits);

    impl ChoiceProvider for ConstantProvider {
        fn choose(
            &mut self,
            _spec: ChoiceSpec,
            _context: ChoiceContext,
        ) -> Result<ChoiceBits, ChoiceProviderError> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn provider_record_and_replay_are_deterministic() {
        let spec = ChoiceTemplate::unspecified()
            .resolve(8)
            .materialize(ChoiceId(9));
        let context = ChoiceContext {
            instruction_execution: 7,
            observation: 2,
            session: 1,
            machine_profile: 3,
        };
        let mut recording =
            RecordingChoiceProvider::new(ConstantProvider(ChoiceBits::new(8, &[0xa5]).unwrap()));
        assert_eq!(recording.choose(spec, context).unwrap().limbs(), &[0xa5]);
        let (_, observations) = recording.into_parts();
        let mut replay = ReplayChoiceProvider::new(observations);
        assert_eq!(replay.choose(spec, context).unwrap().limbs(), &[0xa5]);
        assert!(replay.is_complete());
    }

    #[test]
    fn replay_rejects_values_outside_the_recorded_domain_without_consuming() {
        const KNOWN_ZERO: &[u64] = &[0xfe];
        const KNOWN_ONE: &[u64] = &[0x01];
        let spec = ChoiceTemplate::new(
            ChoiceKind::ConstrainedUnpredictable,
            ChoiceScope::ProducedValue,
            None,
            ChoiceDomain::Masked {
                known_zero: KNOWN_ZERO,
                known_one: KNOWN_ONE,
            },
        )
        .resolve(8)
        .materialize(ChoiceId(10));
        let context = ChoiceContext {
            instruction_execution: 7,
            observation: 2,
            session: 1,
            machine_profile: 3,
        };
        let mut replay = ReplayChoiceProvider::new(vec![ChoiceObservation {
            spec,
            context,
            value: ChoiceBits::new(8, &[2]).unwrap(),
        }]);

        assert!(matches!(
            replay.choose(spec, context),
            Err(ChoiceProviderError::ValueOutsideDomain { id: ChoiceId(10) })
        ));
        assert_eq!(replay.consumed(), 0);
    }

    #[derive(Clone, Debug, Default)]
    struct IncrementingProvider(u64);

    impl ChoiceProvider for IncrementingProvider {
        fn choose(
            &mut self,
            spec: ChoiceSpec,
            _context: ChoiceContext,
        ) -> Result<ChoiceBits, ChoiceProviderError> {
            let value = self.0;
            self.0 += 1;
            ChoiceBits::new(spec.request.bits, &[value])
                .map_err(|error| ChoiceProviderError::InvalidValue { id: spec.id, error })
        }
    }

    #[test]
    fn scoped_provider_enforces_dynamic_correlation() {
        let key = ChoiceKey(0x55);
        let request = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::InstructionExecution,
            Some(key),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let mut provider = ScopedChoiceProvider::new(IncrementingProvider::default());
        let first_context = ChoiceContext {
            instruction_execution: 1,
            ..ChoiceContext::default()
        };
        let second_context = ChoiceContext {
            instruction_execution: 2,
            ..ChoiceContext::default()
        };
        let a = provider
            .choose(request.materialize(ChoiceId(1)), first_context)
            .unwrap();
        let b = provider
            .choose(request.materialize(ChoiceId(2)), first_context)
            .unwrap();
        let c = provider
            .choose(request.materialize(ChoiceId(3)), second_context)
            .unwrap();
        assert_eq!(a, b, "same key and instruction execution correlate");
        assert_ne!(a, c, "a new instruction execution selects independently");

        let produced = ChoiceTemplate::unspecified().resolve(8);
        let d = provider
            .choose(produced.materialize(ChoiceId(4)), first_context)
            .unwrap();
        let e = provider
            .choose(produced.materialize(ChoiceId(5)), first_context)
            .unwrap();
        assert_ne!(d, e, "separate produced values select independently");
    }

    #[test]
    fn scoped_provider_rejects_incompatible_reuse_of_a_key() {
        let key = ChoiceKey(7);
        let any = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::ExecutionSession,
            Some(key),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let masked = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::ExecutionSession,
            Some(key),
            ChoiceDomain::Masked {
                known_zero: &[1],
                known_one: &[],
            },
        )
        .resolve(8);
        let mut provider = ScopedChoiceProvider::new(IncrementingProvider::default());
        let context = ChoiceContext {
            session: 9,
            ..ChoiceContext::default()
        };
        provider
            .choose(any.materialize(ChoiceId(1)), context)
            .unwrap();
        assert_eq!(
            provider.choose(masked.materialize(ChoiceId(2)), context),
            Err(ChoiceProviderError::CorrelationMismatch { key })
        );
    }

    fn persistent_request(scope: ChoiceScope, key: u64, domain: ChoiceDomain) -> ChoiceRequest {
        ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            scope,
            Some(ChoiceKey::new(key)),
            domain,
        )
        .resolve(8)
    }

    fn binding_namespaces(base: u128) -> ChoiceBindingNamespaces {
        ChoiceBindingNamespaces::new(
            ChoiceBindingNamespace::new(base + 1),
            ChoiceBindingNamespace::new(base + 2),
            ChoiceBindingNamespace::new(base + 3),
        )
    }

    #[test]
    fn shared_binding_environment_assigns_stable_scope_namespaced_identities() {
        let namespaces = binding_namespaces(0x100);
        let environment = ChoiceBindingEnvironment::new(namespaces);
        let clone = environment.clone();

        for (scope, namespace) in [
            (ChoiceScope::ExecutionSession, namespaces.execution_session),
            (ChoiceScope::MachineProfile, namespaces.machine_profile),
            (
                ChoiceScope::ExternallySupplied,
                namespaces.externally_supplied,
            ),
        ] {
            let request = persistent_request(scope, 0x55, ChoiceDomain::Any);
            let first = environment.bind(request).unwrap();
            let second = clone.bind(request).unwrap();
            assert_eq!(first, second);
            assert_eq!(first.scope(), scope);
            assert_eq!(first.namespace(), namespace);
            assert_eq!(first.key(), ChoiceKey::new(0x55));
        }
    }

    #[test]
    fn explicit_namespaces_separate_binding_environments_deterministically() {
        let first = ChoiceBindingEnvironment::new(binding_namespaces(0x100));
        let second = ChoiceBindingEnvironment::new(binding_namespaces(0x200));
        let request = persistent_request(ChoiceScope::ExecutionSession, 7, ChoiceDomain::Any);

        let first_identity = first.bind(request).unwrap();
        let second_identity = second.bind(request).unwrap();
        assert_ne!(first_identity, second_identity);
        assert_eq!(first_identity.namespace().0, 0x101);
        assert_eq!(second_identity.namespace().0, 0x201);
    }

    #[test]
    fn shared_binding_environment_rejects_incompatible_cross_emitter_reuse() {
        static KNOWN_ZERO: &[u64] = &[1];

        let environment = ChoiceBindingEnvironment::new(binding_namespaces(0x300));
        let clone = environment.clone();
        let any = persistent_request(ChoiceScope::MachineProfile, 9, ChoiceDomain::Any);
        let masked = persistent_request(
            ChoiceScope::MachineProfile,
            9,
            ChoiceDomain::Masked {
                known_zero: KNOWN_ZERO,
                known_one: &[],
            },
        );
        let identity = environment.bind(any).unwrap();

        assert_eq!(
            clone.bind(masked),
            Err(ChoiceBindingError::IncompatibleRequest {
                identity,
                existing: Box::new(any),
                requested: Box::new(masked),
            })
        );
    }

    #[test]
    fn binding_environment_rejects_nonpersistent_scopes() {
        let environment = ChoiceBindingEnvironment::new(binding_namespaces(0x400));
        let request = ChoiceTemplate::unspecified().resolve(8);
        assert_eq!(
            environment.bind(request),
            Err(ChoiceBindingError::UnsupportedScope(
                ChoiceScope::ProducedValue
            ))
        );
    }
}
