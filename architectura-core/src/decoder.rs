//! The decoder abstraction — a zero-cost trait, monomorphized at compile time.
//! Both iced-x86 and farm64 expose effectively identical surfaces; the trait
//! captures that shared contract.
//!
//! # Object safety
//!
//! Providers are dispatched uniformly, so they receive `&dyn InsnView`. That trait
//! is deliberately free of associated types (object-safe). The mnemonic — a
//! decoder-specific dense enum used only to *index the semantic table* — lives on
//! [`DecodedInsn`], which is used generically at the dispatch site, never as a
//! trait object. Native L3 providers that need decoder-specific detail downcast
//! the concrete instruction via `Any`.

use crate::cond::Cond;
use crate::limits::{LimitExceeded, ResourceKind, ResourceLimits};
use crate::manifest::{ArchManifest, Architecture};
use crate::mode::{CpuMode, DecoderModeId};
use crate::operand::OperandView;
use crate::register::RegisterWritePolicy;
use crate::{CompareExchangeFailureOrdering, DecoderFailure, Endian, FenceRequest, MemoryOrdering};
use core::fmt;
use core::fmt::Debug;
use core::hash::Hash;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// The operation applied by a shifted-register operand before its instruction's
/// main operation.
///
/// This is deliberately separate from immediate-placement metadata such as
/// AArch64 `MOVK #imm, LSL #16`: only a register operand can carry this modifier.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RegisterShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

/// A decoded shifted-register modifier, retaining both its operation and count.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RegisterShift {
    pub kind: RegisterShiftKind,
    pub amount: u32,
}

impl RegisterShift {
    pub const fn new(kind: RegisterShiftKind, amount: u32) -> Self {
        Self { kind, amount }
    }
}

/// The operation applied by an extended-register operand before its
/// instruction's main operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RegisterExtendKind {
    Uxtb,
    Uxth,
    Uxtw,
    Uxtx,
    Sxtb,
    Sxth,
    Sxtw,
    Sxtx,
}

/// A decoded extended-register modifier and its post-extension left shift.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RegisterExtend {
    pub kind: RegisterExtendKind,
    pub amount: u32,
}

impl RegisterExtend {
    pub const fn new(kind: RegisterExtendKind, amount: u32) -> Self {
        Self { kind, amount }
    }
}

/// Stable manifest-local identity of one enabled decode feature.
///
/// Values index [`ArchManifest::extensions`]. The enclosing
/// [`EnabledFeatures`] keeps them sorted and unique, so equality, ordering, and
/// fingerprints never depend on caller insertion order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DecodeFeature(pub u16);

/// Canonical, finitely bounded set of features enabled for decoding.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct EnabledFeatures {
    features: Vec<DecodeFeature>,
}

impl EnabledFeatures {
    pub const fn empty() -> Self {
        Self {
            features: Vec::new(),
        }
    }

    pub fn try_from_iter(
        features: impl IntoIterator<Item = DecodeFeature>,
        limits: &ResourceLimits,
    ) -> Result<Self, DecodeContextError> {
        let mut canonical = Vec::new();
        for feature in features {
            let actual = u64::try_from(canonical.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1);
            limits.check(ResourceKind::Identifiers, actual)?;
            canonical.push(feature);
        }
        canonical.sort_unstable();
        canonical.dedup();
        Ok(Self {
            features: canonical,
        })
    }

    pub fn as_slice(&self) -> &[DecodeFeature] {
        &self.features
    }

    pub fn contains(&self, feature: DecodeFeature) -> bool {
        self.features.binary_search(&feature).is_ok()
    }

    fn validate_canonical(&self, limits: &ResourceLimits) -> Result<(), DecodeContextError> {
        limits.check(
            ResourceKind::Identifiers,
            u64::try_from(self.features.len()).unwrap_or(u64::MAX),
        )?;
        if self.features.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(DecodeContextError::NonCanonicalFeatures);
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for EnabledFeatures {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = EnabledFeatures;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a bounded sequence of decode-feature identifiers")
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let limit = ResourceLimits::STANDARD.identifiers;
                if u64::try_from(sequence.size_hint().unwrap_or(0)).unwrap_or(u64::MAX) > limit {
                    return Err(serde::de::Error::custom(LimitExceeded::new(
                        ResourceKind::Identifiers,
                        limit,
                        u64::try_from(sequence.size_hint().unwrap_or(usize::MAX))
                            .unwrap_or(u64::MAX),
                    )));
                }
                let capacity = sequence
                    .size_hint()
                    .unwrap_or(0)
                    .min(usize::try_from(limit).unwrap_or(usize::MAX));
                let mut features = Vec::with_capacity(capacity);
                while let Some(feature) = sequence.next_element::<DecodeFeature>()? {
                    let actual = u64::try_from(features.len())
                        .unwrap_or(u64::MAX)
                        .saturating_add(1);
                    if actual > limit {
                        return Err(serde::de::Error::custom(LimitExceeded::new(
                            ResourceKind::Identifiers,
                            limit,
                            actual,
                        )));
                    }
                    features.push(feature);
                }
                features.sort_unstable();
                features.dedup();
                Ok(EnabledFeatures { features })
            }
        }

        deserializer.deserialize_seq(Visitor)
    }
}

/// Bounded stable identity emitted by a typed architecture decode state.
///
/// This byte payload is an adapter for provenance and fingerprints only. The
/// decoder always receives the original typed state value.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct DecodeStateIdentity {
    kind: String,
    revision: u16,
    value: Vec<u8>,
}

impl DecodeStateIdentity {
    pub fn try_new(
        kind: impl Into<String>,
        revision: u16,
        value: Vec<u8>,
        limits: &ResourceLimits,
    ) -> Result<Self, DecodeContextError> {
        let kind = kind.into();
        if kind.is_empty() {
            return Err(DecodeContextError::EmptyStateIdentityKind);
        }
        limits.check(
            ResourceKind::StringBytes,
            u64::try_from(kind.len()).unwrap_or(u64::MAX),
        )?;
        limits.check(
            ResourceKind::InputBytes,
            u64::try_from(value.len()).unwrap_or(u64::MAX),
        )?;
        Ok(Self {
            kind,
            revision,
            value,
        })
    }

    pub fn kind(&self) -> &str {
        &self.kind
    }

    pub const fn revision(&self) -> u16 {
        self.revision
    }

    pub fn value(&self) -> &[u8] {
        &self.value
    }
}

/// Architecture-specific state that can affect decoding.
///
/// The associated decoder receives this typed value directly. `stable_identity`
/// is deliberately separate and is used only by provenance, discovery keys,
/// serialization, and fingerprints.
pub trait DecodeArchitectureState: Clone + Eq + Ord + Hash + Debug {
    fn stable_identity(
        &self,
        limits: &ResourceLimits,
    ) -> Result<DecodeStateIdentity, DecodeContextError>;
}

/// Decode state for architectures whose decoder is context-free beyond mode,
/// features, and byte order.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct NoDecodeState;

impl DecodeArchitectureState for NoDecodeState {
    fn stable_identity(
        &self,
        limits: &ResourceLimits,
    ) -> Result<DecodeStateIdentity, DecodeContextError> {
        DecodeStateIdentity::try_new("archsem.decode-state.none", 1, Vec::new(), limits)
    }
}

/// Complete typed input to one decoder invocation.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DecodeContext<S> {
    cpu_mode: CpuMode,
    decoder_mode: DecoderModeId,
    enabled_features: EnabledFeatures,
    endianness: Endian,
    architecture_state: S,
}

impl<S: DecodeArchitectureState> DecodeContext<S> {
    /// Construct an unvalidated typed context.
    ///
    /// This exists for deserialization and for callers that need to retain an
    /// invalid request for diagnostics. Pass the result through [`Self::validate`]
    /// or [`crate::decode_checked`] before invoking an untrusted decoder or
    /// mutating caller state.
    pub const fn new(
        cpu_mode: CpuMode,
        decoder_mode: DecoderModeId,
        enabled_features: EnabledFeatures,
        endianness: Endian,
        architecture_state: S,
    ) -> Self {
        Self {
            cpu_mode,
            decoder_mode,
            enabled_features,
            endianness,
            architecture_state,
        }
    }

    pub fn for_manifest(
        manifest: &ArchManifest,
        cpu_mode: CpuMode,
        enabled_features: EnabledFeatures,
        architecture_state: S,
        limits: &ResourceLimits,
    ) -> Result<Self, DecodeContextError> {
        let mode = manifest
            .modes
            .iter()
            .find(|candidate| candidate.id == cpu_mode)
            .ok_or(DecodeContextError::UnknownCpuMode(cpu_mode))?;
        let context = Self {
            cpu_mode,
            decoder_mode: mode.decoder_mode,
            enabled_features,
            endianness: mode.profile.endianness,
            architecture_state,
        };
        context.validate(manifest, limits)?;
        Ok(context)
    }

    pub fn validate(
        &self,
        manifest: &ArchManifest,
        limits: &ResourceLimits,
    ) -> Result<(), DecodeContextError> {
        let _identity = self.architecture_state.stable_identity(limits)?;
        validate_decode_context_parts(
            manifest,
            self.cpu_mode,
            self.decoder_mode,
            &self.enabled_features,
            self.endianness,
            limits,
        )
    }

    pub const fn cpu_mode(&self) -> CpuMode {
        self.cpu_mode
    }

    pub const fn decoder_mode(&self) -> DecoderModeId {
        self.decoder_mode
    }

    pub const fn enabled_features(&self) -> &EnabledFeatures {
        &self.enabled_features
    }

    pub const fn endianness(&self) -> Endian {
        self.endianness
    }

    pub const fn architecture_state(&self) -> &S {
        &self.architecture_state
    }

    pub fn fingerprint(
        &self,
        manifest: &ArchManifest,
        limits: &ResourceLimits,
    ) -> Result<DecodeContextFingerprint, DecodeContextError> {
        let architecture_state = self.architecture_state.stable_identity(limits)?;
        validate_decode_context_parts(
            manifest,
            self.cpu_mode,
            self.decoder_mode,
            &self.enabled_features,
            self.endianness,
            limits,
        )?;
        Ok(DecodeContextFingerprint {
            architecture: manifest.id,
            cpu_mode: self.cpu_mode,
            decoder_mode: self.decoder_mode,
            enabled_features: self.enabled_features.clone(),
            endianness: self.endianness,
            architecture_state,
        })
    }

    pub fn transition_to_mode(
        &self,
        manifest: &ArchManifest,
        next: CpuMode,
    ) -> Result<DecodeContextTransition<S>, DecodeContextError> {
        let mode = manifest
            .modes
            .iter()
            .find(|candidate| candidate.id == next)
            .ok_or(DecodeContextError::UnknownCpuMode(next))?;
        Ok(DecodeContextTransition {
            cpu_mode: DecodeFieldUpdate::Set(next),
            decoder_mode: DecodeFieldUpdate::Set(mode.decoder_mode),
            enabled_features: DecodeFieldUpdate::Preserve,
            endianness: DecodeFieldUpdate::Set(mode.profile.endianness),
            architecture_state: DecodeFieldUpdate::Preserve,
        })
    }
}

/// Canonical stable identity of a validated decode context.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct DecodeContextFingerprint {
    architecture: Architecture,
    cpu_mode: CpuMode,
    decoder_mode: DecoderModeId,
    enabled_features: EnabledFeatures,
    endianness: Endian,
    architecture_state: DecodeStateIdentity,
}

impl DecodeContextFingerprint {
    pub const fn architecture(&self) -> Architecture {
        self.architecture
    }

    pub const fn cpu_mode(&self) -> CpuMode {
        self.cpu_mode
    }

    pub const fn decoder_mode(&self) -> DecoderModeId {
        self.decoder_mode
    }

    pub const fn enabled_features(&self) -> &EnabledFeatures {
        &self.enabled_features
    }

    pub const fn endianness(&self) -> Endian {
        self.endianness
    }

    pub const fn architecture_state(&self) -> &DecodeStateIdentity {
        &self.architecture_state
    }
}

/// One explicit field update in a decoder-produced context transition.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum DecodeFieldUpdate<T> {
    #[default]
    Preserve,
    Set(T),
}

impl<T> DecodeFieldUpdate<T> {
    fn effective<'a>(&'a self, current: &'a T) -> &'a T {
        match self {
            Self::Preserve => current,
            Self::Set(value) => value,
        }
    }

    fn apply(self, current: &mut T) {
        if let Self::Set(value) = self {
            *current = value;
        }
    }
}

/// Explicit decoder output describing the context used by the next decode.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DecodeContextTransition<S> {
    pub cpu_mode: DecodeFieldUpdate<CpuMode>,
    pub decoder_mode: DecodeFieldUpdate<DecoderModeId>,
    pub enabled_features: DecodeFieldUpdate<EnabledFeatures>,
    pub endianness: DecodeFieldUpdate<Endian>,
    pub architecture_state: DecodeFieldUpdate<S>,
}

impl<S> Default for DecodeContextTransition<S> {
    fn default() -> Self {
        Self {
            cpu_mode: DecodeFieldUpdate::Preserve,
            decoder_mode: DecodeFieldUpdate::Preserve,
            enabled_features: DecodeFieldUpdate::Preserve,
            endianness: DecodeFieldUpdate::Preserve,
            architecture_state: DecodeFieldUpdate::Preserve,
        }
    }
}

impl<S: DecodeArchitectureState> DecodeContextTransition<S> {
    pub fn architecture_state(state: S) -> Self {
        Self {
            architecture_state: DecodeFieldUpdate::Set(state),
            ..Self::default()
        }
    }

    pub fn validate(
        &self,
        current: &DecodeContext<S>,
        manifest: &ArchManifest,
        limits: &ResourceLimits,
    ) -> Result<(), DecodeContextError> {
        let _identity = self
            .architecture_state
            .effective(&current.architecture_state)
            .stable_identity(limits)?;
        validate_decode_context_parts(
            manifest,
            *self.cpu_mode.effective(&current.cpu_mode),
            *self.decoder_mode.effective(&current.decoder_mode),
            self.enabled_features.effective(&current.enabled_features),
            *self.endianness.effective(&current.endianness),
            limits,
        )
    }

    /// Apply a transition after it has been validated. The prior context is
    /// consumed, so preserved typed architecture state is moved rather than
    /// cloned from hidden decoder storage.
    pub fn apply_checked(
        self,
        mut current: DecodeContext<S>,
        manifest: &ArchManifest,
        limits: &ResourceLimits,
    ) -> Result<DecodeContext<S>, DecodeContextError> {
        self.validate(&current, manifest, limits)?;
        self.cpu_mode.apply(&mut current.cpu_mode);
        self.decoder_mode.apply(&mut current.decoder_mode);
        self.enabled_features.apply(&mut current.enabled_features);
        self.endianness.apply(&mut current.endianness);
        self.architecture_state
            .apply(&mut current.architecture_state);
        Ok(current)
    }
}

/// Successful decode plus the explicit context transition for the next decode.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct DecodeOutcome<I, S> {
    pub instruction: I,
    pub transition: DecodeContextTransition<S>,
}

impl<I, S> DecodeOutcome<I, S> {
    pub const fn new(instruction: I, transition: DecodeContextTransition<S>) -> Self {
        Self {
            instruction,
            transition,
        }
    }

    pub fn unchanged(instruction: I) -> Self {
        Self::new(
            instruction,
            DecodeContextTransition {
                cpu_mode: DecodeFieldUpdate::Preserve,
                decoder_mode: DecodeFieldUpdate::Preserve,
                enabled_features: DecodeFieldUpdate::Preserve,
                endianness: DecodeFieldUpdate::Preserve,
                architecture_state: DecodeFieldUpdate::Preserve,
            },
        )
    }

    pub const fn instruction(&self) -> &I {
        &self.instruction
    }

    pub const fn transition(&self) -> &DecodeContextTransition<S> {
        &self.transition
    }

    pub fn into_parts(self) -> (I, DecodeContextTransition<S>) {
        (self.instruction, self.transition)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeContextError {
    LimitExceeded(LimitExceeded),
    UnknownCpuMode(CpuMode),
    DecoderModeMismatch {
        mode: CpuMode,
        expected: DecoderModeId,
        actual: DecoderModeId,
    },
    EndiannessMismatch {
        mode: CpuMode,
        expected: Endian,
        actual: Endian,
    },
    FeatureNotDeclared(DecodeFeature),
    NonCanonicalFeatures,
    EmptyStateIdentityKind,
}

impl fmt::Display for DecodeContextError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(error) => write!(formatter, "{error}"),
            Self::UnknownCpuMode(mode) => {
                write!(formatter, "manifest does not declare CPU mode {mode:?}")
            }
            Self::DecoderModeMismatch {
                mode,
                expected,
                actual,
            } => write!(
                formatter,
                "CPU mode {mode:?} requires decoder mode {expected:?}, not {actual:?}"
            ),
            Self::EndiannessMismatch {
                mode,
                expected,
                actual,
            } => write!(
                formatter,
                "CPU mode {mode:?} requires decode endianness {expected:?}, not {actual:?}"
            ),
            Self::FeatureNotDeclared(feature) => {
                write!(
                    formatter,
                    "manifest does not declare decode feature {feature:?}"
                )
            }
            Self::NonCanonicalFeatures => {
                formatter.write_str("decode features are not strictly sorted and unique")
            }
            Self::EmptyStateIdentityKind => {
                formatter.write_str("decode-state identity kind must not be empty")
            }
        }
    }
}

impl std::error::Error for DecodeContextError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            _ => None,
        }
    }
}

impl From<LimitExceeded> for DecodeContextError {
    fn from(value: LimitExceeded) -> Self {
        Self::LimitExceeded(value)
    }
}

fn validate_decode_context_parts(
    manifest: &ArchManifest,
    cpu_mode: CpuMode,
    decoder_mode: DecoderModeId,
    enabled_features: &EnabledFeatures,
    endianness: Endian,
    limits: &ResourceLimits,
) -> Result<(), DecodeContextError> {
    enabled_features.validate_canonical(limits)?;
    let mode = manifest
        .modes
        .iter()
        .find(|candidate| candidate.id == cpu_mode)
        .ok_or(DecodeContextError::UnknownCpuMode(cpu_mode))?;
    if decoder_mode != mode.decoder_mode {
        return Err(DecodeContextError::DecoderModeMismatch {
            mode: cpu_mode,
            expected: mode.decoder_mode,
            actual: decoder_mode,
        });
    }
    if endianness != mode.profile.endianness {
        return Err(DecodeContextError::EndiannessMismatch {
            mode: cpu_mode,
            expected: mode.profile.endianness,
            actual: endianness,
        });
    }
    for &feature in enabled_features.as_slice() {
        if usize::from(feature.0) >= manifest.extensions.len() {
            return Err(DecodeContextError::FeatureNotDeclared(feature));
        }
    }
    Ok(())
}

/// The dyn-safe operand/flow surface every provider works through.
pub trait InsnView {
    fn operand_count(&self) -> usize;
    /// The normalized view of operand `i`.
    fn operand(&self, i: usize) -> OperandView;
    /// The dominant operand width in bits (the instruction's "size").
    fn operand_width(&self) -> u16;
    /// Unified flow classification (both decoders already provide this).
    fn flow_control(&self) -> FlowClass;
    /// Encoded length in bytes.
    fn byte_len(&self) -> usize;
    fn address(&self) -> u64;
    fn next_address(&self) -> u64;

    /// Per-instruction predication (ARM32 cond field, Thumb IT state, Hexagon
    /// predicate regs). Defaulted `None`: x86/ARM64 adapters never touch it.
    fn predicate(&self) -> Option<Cond> {
        None
    }

    /// The x86 `REP`/`REPE`/`REPNE` string-repeat prefix, if present. Defaulted
    /// `None`; the iced bridge sets it so a string-op program can lift the loop
    /// (`EffectSpec::Rep`) rather than a single element.
    fn rep_prefix(&self) -> Option<RepPrefix> {
        None
    }

    /// Whether the instruction carries an explicitly encoded x86 `LOCK`
    /// prefix. This is deliberately independent of any semantic-table claim
    /// that a mnemonic is lock-capable: only the decoder can say whether this
    /// particular instruction requested locked execution.
    fn has_lock_prefix(&self) -> bool {
        false
    }

    /// The SIMD arrangement `(element_bits, lane_count)` for a NEON/vector
    /// instruction (`.16B`→`(8,16)`, `.4S`→`(32,4)`, ...), or `None` for a scalar
    /// instruction. Lets one width-generic vector program serve every arrangement:
    /// `ImmExpr::ElemBits`/`LaneCount` read it and `BuildPred::IsVector` branches
    /// scalar-vs-packed. Defaulted `None` — decoders that model SIMD override it.
    fn vector_shape(&self) -> Option<(u16, u16)> {
        None
    }

    /// For an element-indexed operand (`Vn.S[2]`), its `(element_bits, lane_index)`
    /// — the lane the whole-register operand view otherwise drops. `UMOV`/`SMOV`/
    /// `INS`/`DUP` element forms read it via `ImmExpr::OperandLane`/`OperandLaneBits`
    /// and `BuildPred::OperandHasLane`. Defaulted `None`.
    fn operand_lane(&self, _i: usize) -> Option<(u16, u32)> {
        None
    }

    /// The left-shift amount applied to operand `i` (`MOVK #imm, LSL #16`; a
    /// shifted-register ALU source), which the flattened operand value folds away.
    /// `MOVK` recovers its 16-bit field position via `ImmExpr::OperandShift`.
    /// Defaulted `None`.
    fn operand_shift(&self, _i: usize) -> Option<u32> {
        None
    }

    /// A shift applied to register operand `i` before the instruction's main
    /// operation. Unlike [`Self::operand_shift`], this never describes immediate
    /// placement (`MOVK`/`MOVZ`) and retains the shift operation as well as its
    /// amount.
    fn operand_register_shift(&self, _i: usize) -> Option<RegisterShift> {
        None
    }

    /// An extension applied to register operand `i` before the instruction's
    /// main operation, including its post-extension left-shift amount.
    fn operand_register_extension(&self, _i: usize) -> Option<RegisterExtend> {
        None
    }

    /// The AVX-512 write-mask (`{k1}{z}`) governing the destination: which element
    /// lanes are written (mask bit set) and whether masked-off lanes are zeroed
    /// (`{z}`) or merged from the old destination. `None` = no masking (all lanes
    /// written). `MicroOp::WriteMasked` consults it. Defaulted `None`.
    fn write_mask(&self) -> Option<WriteMask> {
        None
    }

    /// Memory fault suppression of memory operand `operand` under the
    /// [`write_mask`](Self::write_mask) (AVX-512 classes `E##`, SDM Vol. 1
    /// §15.6.1: "memory faults are suppressed for elements with a mask bit of
    /// 0"). `Some` means the operand is accessed element by element, each
    /// element only when one of the mask lanes that use it is set, so a
    /// masked-off element is neither read nor faulted on; see
    /// [`MemoryFaultSuppression`] for the element-to-lane map. `None` (the
    /// default) means the operand is one whole access, as for unmasked
    /// instructions and classes without fault suppression.
    fn memory_fault_suppression(&self, _operand: usize) -> Option<MemoryFaultSuppression> {
        None
    }

    fn register_write_policy(&self, _operand: usize) -> RegisterWritePolicy {
        RegisterWritePolicy::Default
    }

    /// Guest ordering encoded by an atomic instruction. `Unknown` is deliberate:
    /// a decoder that does not expose ordering must not silently strengthen the
    /// instruction to sequential consistency.
    fn atomic_ordering(&self) -> MemoryOrdering {
        MemoryOrdering::Unknown
    }

    /// Ordering of the read on a failed compare-exchange. This is independent of
    /// the success ordering and is never inferred by the core VM.
    fn compare_exchange_failure_ordering(&self) -> CompareExchangeFailureOrdering {
        CompareExchangeFailureOrdering::Unknown
    }

    /// A discarded AArch64 atomic result excludes its explicit read from the
    /// predecessor set of DMB LD and DSB LD.
    fn aarch64_load_barrier_read_excluded(&self) -> bool {
        false
    }

    /// Marks the explicit read of an AArch64 `LDNP`, which is eligible for
    /// the instruction reference's direct read-to-read dependency exception.
    fn aarch64_non_temporal_pair_read(&self) -> bool {
        false
    }

    /// The architecture supplies an explicit writeback operation in the
    /// selected program, after the structured transfer micro-op completes.
    fn structured_writeback_in_program(&self) -> bool {
        false
    }

    /// FEAT_PCDPHINT admits the optional immediate-form AArch64 PRFM IR hint.
    fn aarch64_prefetch_ir_enabled(&self) -> bool {
        false
    }

    /// Whether the decode context admits FEAT_GCS effects on ordinary A64
    /// branches with link and procedure returns.
    fn aarch64_gcs_implemented(&self) -> bool {
        false
    }

    /// Whether this decoded instruction belongs to a CPU implementing Apple APFLG.
    fn aarch64_apple_apflg_implemented(&self) -> bool {
        false
    }

    /// Whether this decoded instruction belongs to a CPU implementing Apple PRSV.
    fn aarch64_apple_prsv_implemented(&self) -> bool {
        false
    }

    /// Whether this decoded instruction belongs to a CPU implementing Apple AFP.
    fn aarch64_apple_afp_implemented(&self) -> bool {
        false
    }

    /// Opt in to the bounded Apple AFP scalar FMUL variant.
    fn aarch64_apple_afp_fmul_enabled(&self) -> bool {
        false
    }

    /// Opt in to the bounded Apple AFP scalar min/max variants.
    fn aarch64_apple_afp_minmax_enabled(&self) -> bool {
        false
    }

    /// Capability for an AArch64 range prefetch. A decoded legacy no-op
    /// must report false. Raw semantic views describe the enabled form.
    fn aarch64_rprfm_implemented(&self) -> bool {
        true
    }

    /// Fully decoded architecture barrier metadata when it depends on instruction
    /// operands (for example AArch64 DMB/DSB option fields).
    fn fence_request(&self) -> Option<FenceRequest> {
        None
    }

    /// The AVX-512 embedded-broadcast decorator (`[mem]{1toN}`): the memory source
    /// is a single element splatted across every lane before the operation.
    /// `BuildPred::HasBroadcast` branches on it. Defaulted `false`.
    fn is_broadcast(&self) -> bool {
        false
    }

    /// The full vector width, in bits, of operand `i` after embedded broadcast
    /// expansion (`128`/`256`/`512`), or `None` when operand `i` is not a
    /// broadcast memory source or the view does not report a separate vector
    /// width. [`ImmExprRef::OperandVectorWidth`](crate::vm::ImmExprRef::OperandVectorWidth)
    /// falls back to the operand's normal width when this returns `None`.
    fn operand_vector_bits(&self, _index: usize) -> Option<u16> {
        None
    }

    /// The AVX-512 static rounding override (`{rn-sae}`/`{rd-sae}`/…) that replaces
    /// the dynamic `MXCSR` rounding for this instruction, or `None`. `RoundSrc::
    /// Embedded` reads it and `BuildPred::HasEmbeddedRounding` branches on it.
    fn embedded_rounding(&self) -> Option<crate::ops::RoundMode> {
        None
    }

    /// The AVX-512 suppress-all-exceptions decorator (`{sae}`): the operation
    /// raises no floating-point exception and does not update the status
    /// register. `BuildPred::SuppressAllExceptions` branches on it.
    ///
    /// This is the *bare* decorator only. `{er}` implies SAE but is reported by
    /// [`Self::embedded_rounding`] instead, and the build predicate takes the
    /// disjunction, so a view implementing both need not conflate them.
    /// Defaulted `false`.
    fn suppresses_all_exceptions(&self) -> bool {
        false
    }

    /// The address width, in bits, of the execution mode this instruction was
    /// decoded in — the [`ModeProfile::addr_bits`](crate::ModeProfile) of the
    /// decode context's CPU mode (x86 long 64 / protected 32 / real 16, A64 64).
    /// `BuildPred::LongMode` and `BuildPred::LegacyMode16` branch on it, which
    /// is how a program says "64-bit mode" or "16-bit mode" without the core
    /// enumerating any architecture's modes.
    ///
    /// Defaulted `None` — "this view does not carry a mode". That is not a
    /// guess that some mode applies: the verifier and the effect summary then
    /// leave `LongMode` unresolved and keep *both* arms, rather than admitting
    /// one arm on an assumption. [`ValidatedInsn`](crate::lift::ValidatedInsn)
    /// always answers it, so every lifted program sees the real mode.
    fn mode_addr_bits(&self) -> Option<u16> {
        None
    }

    /// Instruction address-size attribute in bits when the encoding requires
    /// one (`LOOP`/`JCXZ` with a `67` prefix select ECX in 64-bit mode).
    /// `None` means the opcode does not pin an address size; `ImmExpr::AddrWidth`
    /// then uses the mode profile.
    fn required_address_bits(&self) -> Option<u16> {
        None
    }

    /// Intel MIC (Knights Corner) MVEX decorators: the `MVEX.SSS` swizzle /
    /// up-conversion / down-conversion / broadcast selector, the `MVEX.EH`
    /// eviction hint on a memory operand, and the literal SAE bit of a
    /// register-form static-rounding override. `None` for every non-MVEX
    /// encoding. `BuildPred::Mvex` branches on it. Unlike EVEX `{er}`, an MVEX
    /// static rounding override does *not* imply SAE, so the SAE bit is carried
    /// here rather than folded into [`Self::embedded_rounding`].
    fn mvex(&self) -> Option<MvexDecorators> {
        None
    }

    /// An architectural natural-alignment requirement on one of this
    /// instruction's explicit operands (x86 `MOVAPS m128`, legacy-SSE `m128`
    /// sources, `XSAVE`'s 64-byte area, ...). Defaulted `None`: no
    /// requirement beyond what the program itself authors. When present, every
    /// lifting VM entry checks the operand's address and raises
    /// [`MemoryAlignmentRequirement::fault`] when it is misaligned and the
    /// optional waiver bit is clear. The check normally precedes the program.
    fn memory_alignment(&self) -> Option<MemoryAlignmentRequirement> {
        None
    }

    /// Check the decoder's alignment requirement at the first operation
    /// naming its operand. This lets a semantic program check instruction
    /// enablement before checking the address, while still checking it once
    /// before any access to that operand.
    fn memory_alignment_on_operand_use(&self) -> bool {
        false
    }

    /// Number of low write-mask bits that enable the alignment check. When
    /// present, at least one of these lanes must be active. `None` leaves the
    /// requirement in force independently of the write mask.
    fn memory_alignment_mask_lanes(&self) -> Option<u8> {
        None
    }

    /// The encoding's operand-size attribute in bits (x86: 16, 32, or 64),
    /// where it differs from the dominant data width [`Self::operand_width`]
    /// reports (x86 `LGDT m16&32` has a 48-bit operand under both 16- and
    /// 32-bit operand sizes). Defaulted `None`: the view does not carry one.
    fn operand_size_attribute(&self) -> Option<u16> {
        None
    }

    /// The segment of the instruction's implicit guest-memory offsets under
    /// the architectural segmentation model: addresses formed from a general
    /// register's value (or from a pointer loaded through one) rather than
    /// from a decoded memory operand or the stack pointer, with any segment
    /// override the instruction honors already applied (x86 PadLock
    /// `ES:[rDI]`, MONITOR `DS:[rAX]`). Defaulted `None`: such addresses are
    /// linear.
    fn implicit_address_segment(&self) -> Option<crate::operand::Segment> {
        None
    }

    /// The instruction's raw encoded bytes, when the decoder retained them.
    /// Semantics that record encoding fields as architectural state (x87
    /// FOP keeps the escape byte's low bits and the ModR/M byte) read them
    /// here instead of reconstructing an encoding from decoded operands, which
    /// is not unique. Defaulted `None`: the view does not carry its bytes.
    fn encoding(&self) -> Option<InsnEncoding> {
        None
    }
}

/// The raw bytes of one decoded instruction (at most
/// [`InsnEncoding::MAX_BYTES`]), as reported by [`InsnView::encoding`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct InsnEncoding {
    len: u8,
    bytes: [u8; Self::MAX_BYTES],
}

impl InsnEncoding {
    /// The longest encoding any supported architecture produces (x86: 15).
    pub const MAX_BYTES: usize = 16;

    /// Retain `bytes`, or `None` when the slice is empty or too long.
    pub fn new(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() || bytes.len() > Self::MAX_BYTES {
            return None;
        }
        let mut out = [0u8; Self::MAX_BYTES];
        out[..bytes.len()].copy_from_slice(bytes);
        Some(Self {
            len: bytes.len() as u8,
            bytes: out,
        })
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }
}

/// An AVX-512 destination write-mask: the opmask register plus zero-vs-merge.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WriteMask {
    /// The opmask register (`k1`..`k7`) whose bit `i` predicates element lane `i`.
    pub reg: crate::register::RegisterId,
    /// `true` for `{z}` (zeroing) — masked-off lanes become 0; `false` merges the
    /// old destination lane.
    pub zeroing: bool,
}

/// How a write mask predicates the elements of one memory operand
/// ([`InsnView::memory_fault_suppression`]).
///
/// The operand's `n = size_bits / element_bits` elements are laid out from its
/// effective address upwards. Element `e` is used by the mask lanes
/// `j < lanes` with `j mod n == e`, and is accessed exactly when one of those
/// mask bits is set:
/// - one element per lane (`n == lanes`): a packed source whose element `j`
///   feeds destination lane `j` — element `e` is accessed iff `k[e]`;
/// - one element (`n == 1`): an embedded-broadcast or broadcast-instruction
///   source shared by every lane — accessed iff any of `k[lanes-1:0]`;
/// - `1 < n < lanes`: a replicated tuple (`VBROADCASTF32X4`) — element `e`
///   is accessed iff some lane `j ≡ e (mod n)` is set.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MemoryFaultSuppression {
    /// Width of one predicated memory element, in bits (a multiple of 8).
    pub element_bits: u16,
    /// Mask lanes (`k[lanes-1:0]`) governing the operand: at most 64 and a
    /// multiple of the element count.
    pub lanes: u16,
}

impl MemoryFaultSuppression {
    /// The mask bits that use element `element` of an operand of `elements`
    /// elements.
    pub fn element_lanes(self, element: u16, elements: u16) -> u64 {
        (0..self.lanes.min(64))
            .filter(|lane| lane % elements.max(1) == element)
            .fold(0, |bits, lane| bits | 1u64 << lane)
    }

    /// Whether this map is well formed for a memory operand of `size_bits`.
    pub fn fits(self, size_bits: u16) -> bool {
        self.element_bits != 0
            && self.element_bits.is_multiple_of(8)
            && size_bits.is_multiple_of(self.element_bits)
            && (1..=64).contains(&self.lanes)
            && size_bits / self.element_bits != 0
            && self.lanes.is_multiple_of(size_bits / self.element_bits)
    }
}

/// One Knights Corner `MVEX.SSS` operand transform (see [`InsnView::mvex`]).
/// The identity selectors (register `{dcba}`, memory "no conversion") are
/// reported as no transform at all.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum MvexTransform {
    /// Register swizzle `{cdab}`: swap inner pairs of each 4-element set.
    SwizzleCdab,
    /// Register swizzle `{badc}`: swap with two-away in each 4-element set.
    SwizzleBadc,
    /// Register swizzle `{dacb}`: cross-product rotation of `a,b,c`.
    SwizzleDacb,
    /// Register swizzle `{aaaa}`: element `a` of each 4-element set, replicated.
    SwizzleAaaa,
    /// Register swizzle `{bbbb}`.
    SwizzleBbbb,
    /// Register swizzle `{cccc}`.
    SwizzleCccc,
    /// Register swizzle `{dddd}`.
    SwizzleDddd,
    /// Memory `{1to16}` / `{1to8}`: one element broadcast to every element.
    Broadcast1,
    /// Memory `{4to16}` / `{4to8}`: four elements broadcast to every 4-element set.
    Broadcast4,
    /// Memory `{float16}`: binary16 in memory.
    Float16,
    /// Memory `{uint8}`: unsigned 8-bit integers in memory.
    Uint8,
    /// Memory `{sint8}`: signed 8-bit integers in memory.
    Sint8,
    /// Memory `{uint16}`: unsigned 16-bit integers in memory.
    Uint16,
    /// Memory `{sint16}`: signed 16-bit integers in memory.
    Sint16,
}

/// The decoded MVEX decorators of one Knights Corner instruction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MvexDecorators {
    /// The `MVEX.SSS` swizzle/conversion, `None` for the identity selector.
    pub transform: Option<MvexTransform>,
    /// `MVEX.EH` on a memory operand: the non-temporal eviction hint.
    pub eviction_hint: bool,
    /// `MVEX.EH` on a register form with `SSS[2]` set: suppress all exceptions.
    pub suppress_all_exceptions: bool,
}

/// A natural-alignment requirement supplied by decoder metadata (see
/// [`InsnView::memory_alignment`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MemoryAlignmentRequirement {
    /// The explicit operand whose address is checked: a memory operand (its
    /// effective address, as the program's own access computes it) or a
    /// register operand holding an address (its value).
    pub operand: u8,
    /// Required alignment in bytes: a power of two from 2 to 128.
    pub bytes: u16,
    /// What a misaligned address raises.
    pub fault: crate::FaultKind,
    /// A control-register bit that, when set, waives the requirement (AMD
    /// `MXCSR.MM` for non-explicitly-aligned legacy SSE). `None` = unwaivable.
    pub waiver: Option<AlignmentWaiver>,
}

/// One bit of an architectural register whose set state waives a
/// [`MemoryAlignmentRequirement`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AlignmentWaiver {
    pub register: crate::RegisterDesc,
    pub bit: u16,
}

/// The x86 string-repeat prefix.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RepPrefix {
    /// `REP` / `REPE` / `REPZ` — repeat while `RCX != 0` (and, for `SCAS`/`CMPS`,
    /// while `ZF == 1`).
    Rep,
    /// `REPNE` / `REPNZ` — repeat while `RCX != 0` and `ZF == 0`.
    RepNe,
}

/// A decoded instruction with a decoder-specific mnemonic, used generically at
/// the dispatch site. The associated `Mnemonic` is the decoder's own dense enum;
/// semantic tables are keyed by its discriminant, so lookup is one array read.
pub trait DecodedInsn: InsnView {
    type Mnemonic: Copy + Eq + Hash + Debug;
    fn mnemonic(&self) -> Self::Mnemonic;

    /// Mnemonic for instruction provenance, including decoder extensions
    /// that have no variant in the native mnemonic type.
    fn mnemonic_label(&self) -> String {
        format!("{:?}", self.mnemonic())
    }
}

/// A stateless decoder for one architecture.
///
/// Every input that can affect decoding lives in [`DecodeContext`]. Any context
/// change caused by decoding is returned in [`DecodeOutcome`]; implementations
/// must not retain implicit mutable mode, feature, endianness, or architecture
/// state between calls.
pub trait Decoder {
    type Insn: DecodedInsn;
    type State: DecodeArchitectureState;

    fn decode(
        &self,
        bytes: &[u8],
        address: u64,
        context: &DecodeContext<Self::State>,
    ) -> Result<DecodeOutcome<Self::Insn, Self::State>, DecoderFailure>;
}

/// Unified flow classification.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum FlowClass {
    Sequential,
    UnconditionalBranch,
    ConditionalBranch,
    Call,
    IndirectCall,
    IndirectBranch,
    Return,
    Interrupt,
    Exception,
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;
    use crate::{
        AddrSpace, AddressSpaceAliasGroup, AddressSpaceDesc, AddressingModel, DecoderFailureKind,
        FlagModel, MemoryAccessClass, ModeDesc, ModeProfile, PrivilegeModel, RegisterDesc,
        RegisterFile, StackDirection, StackModel, WriteRules, WritebackKind,
    };

    static TEST_SP: RegisterDesc = RegisterDesc::physical(0, u8::MAX, 64);
    static TEST_MODES: &[ModeDesc] = &[
        ModeDesc {
            id: CpuMode(0),
            decoder_mode: DecoderModeId(10),
            profile: ModeProfile::flat(64),
        },
        ModeDesc {
            id: CpuMode(1),
            decoder_mode: DecoderModeId(11),
            profile: ModeProfile {
                endianness: Endian::Big,
                ..ModeProfile::flat(32)
            },
        },
    ];
    static TEST_SPACES: &[AddressSpaceDesc] = &[AddressSpaceDesc::fixed(
        AddrSpace::Data,
        "data",
        AddressSpaceAliasGroup(0),
        8,
        Endian::Little,
        MemoryAccessClass::NormalData,
    )];
    static TEST_EXTENSIONS: &[crate::Extension] = &[
        crate::Extension::new("alpha"),
        crate::Extension::new("beta"),
        crate::Extension::new("gamma"),
    ];
    static TEST_MANIFEST: ArchManifest = ArchManifest {
        name: "decode-context-test",
        id: Architecture(0xfffe),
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
        address_spaces: TEST_SPACES,
        endianness: Endian::Little,
        extensions: TEST_EXTENSIONS,
        profiles: &[],
        architectural_value_kinds: &[],
        architectural_value_operations: &[],
        addressing_granularity_bits: 8,
    };

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
    #[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
    struct TestState(u8);

    impl DecodeArchitectureState for TestState {
        fn stable_identity(
            &self,
            limits: &ResourceLimits,
        ) -> Result<DecodeStateIdentity, DecodeContextError> {
            DecodeStateIdentity::try_new("test.decode-state", 1, vec![self.0], limits)
        }
    }

    fn features(items: impl IntoIterator<Item = u16>) -> EnabledFeatures {
        EnabledFeatures::try_from_iter(
            items.into_iter().map(DecodeFeature),
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn context(state: u8) -> DecodeContext<TestState> {
        DecodeContext::for_manifest(
            &TEST_MANIFEST,
            CpuMode(0),
            features([0, 1, 2]),
            TestState(state),
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    #[derive(Clone, Copy, Debug)]
    struct TestInsn {
        address: u64,
    }

    impl InsnView for TestInsn {
        fn operand_count(&self) -> usize {
            0
        }

        fn operand(&self, _i: usize) -> OperandView {
            unreachable!()
        }

        fn operand_width(&self) -> u16 {
            8
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            1
        }

        fn address(&self) -> u64 {
            self.address
        }

        fn next_address(&self) -> u64 {
            self.address + 1
        }
    }

    impl DecodedInsn for TestInsn {
        type Mnemonic = u8;

        fn mnemonic(&self) -> Self::Mnemonic {
            0
        }
    }

    struct CountingDecoder {
        calls: Cell<u32>,
        invalid_output: bool,
    }

    impl Decoder for CountingDecoder {
        type Insn = TestInsn;
        type State = TestState;

        fn decode(
            &self,
            bytes: &[u8],
            address: u64,
            _context: &DecodeContext<Self::State>,
        ) -> Result<DecodeOutcome<Self::Insn, Self::State>, DecoderFailure> {
            self.calls.set(self.calls.get() + 1);
            if bytes.is_empty() {
                return Err(DecoderFailure::new(
                    DecoderFailureKind::TruncatedInput,
                    address,
                    0,
                ));
            }
            let transition = if self.invalid_output {
                DecodeContextTransition {
                    decoder_mode: DecodeFieldUpdate::Set(DecoderModeId(99)),
                    ..DecodeContextTransition::default()
                }
            } else {
                DecodeContextTransition::architecture_state(TestState(2))
            };
            Ok(DecodeOutcome {
                instruction: TestInsn { address },
                transition,
            })
        }
    }

    #[test]
    fn feature_sets_are_canonical_bounded_and_manifest_checked() {
        let canonical = features([2, 0, 2, 1]);
        assert_eq!(
            canonical.as_slice(),
            &[DecodeFeature(0), DecodeFeature(1), DecodeFeature(2)]
        );

        let mut limits = ResourceLimits::STANDARD;
        limits.identifiers = 2;
        assert!(matches!(
            EnabledFeatures::try_from_iter(
                [DecodeFeature(0), DecodeFeature(1), DecodeFeature(1)],
                &limits,
            ),
            Err(DecodeContextError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::Identifiers,
                ..
            }))
        ));

        let undeclared = DecodeContext::new(
            CpuMode(0),
            DecoderModeId(10),
            features([3]),
            Endian::Little,
            TestState(0),
        );
        assert_eq!(
            undeclared.validate(&TEST_MANIFEST, &ResourceLimits::STANDARD),
            Err(DecodeContextError::FeatureNotDeclared(DecodeFeature(3)))
        );
    }

    #[test]
    fn state_identities_are_bounded_and_fingerprints_are_order_independent() {
        assert_eq!(
            DecodeStateIdentity::try_new("", 1, vec![], &ResourceLimits::STANDARD),
            Err(DecodeContextError::EmptyStateIdentityKind)
        );
        let mut limits = ResourceLimits::STANDARD;
        limits.input_bytes = 0;
        assert!(matches!(
            DecodeStateIdentity::try_new("state", 1, vec![1], &limits),
            Err(DecodeContextError::LimitExceeded(LimitExceeded {
                resource: ResourceKind::InputBytes,
                ..
            }))
        ));

        let left = DecodeContext::for_manifest(
            &TEST_MANIFEST,
            CpuMode(0),
            features([2, 0, 1, 2]),
            TestState(7),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let right = DecodeContext::for_manifest(
            &TEST_MANIFEST,
            CpuMode(0),
            features([1, 2, 0]),
            TestState(7),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        assert_eq!(
            left.fingerprint(&TEST_MANIFEST, &ResourceLimits::STANDARD),
            right.fingerprint(&TEST_MANIFEST, &ResourceLimits::STANDARD)
        );
    }

    #[test]
    fn checked_decode_rejects_input_and_output_before_caller_mutation() {
        let decoder = CountingDecoder {
            calls: Cell::new(0),
            invalid_output: false,
        };
        let invalid = DecodeContext::new(
            CpuMode(99),
            DecoderModeId(10),
            features([0]),
            Endian::Little,
            TestState(1),
        );
        assert!(matches!(
            crate::decode_checked(&decoder, &TEST_MANIFEST, &[0], 0x1000, &invalid),
            Err(crate::LiftError::MalformedDecodedInput(
                crate::MalformedDecodedInput::InvalidDecodeContext(
                    DecodeContextError::UnknownCpuMode(CpuMode(99))
                )
            ))
        ));
        assert_eq!(
            decoder.calls.get(),
            0,
            "invalid input never reaches decoder"
        );
        assert_eq!(invalid.architecture_state(), &TestState(1));

        let decoder = CountingDecoder {
            calls: Cell::new(0),
            invalid_output: true,
        };
        let current = context(1);
        assert!(matches!(
            crate::decode_checked(&decoder, &TEST_MANIFEST, &[0], 0x1000, &current),
            Err(crate::LiftError::MalformedDecodedInput(
                crate::MalformedDecodedInput::InvalidDecodeContext(
                    DecodeContextError::DecoderModeMismatch {
                        actual: DecoderModeId(99),
                        ..
                    }
                )
            ))
        ));
        assert_eq!(decoder.calls.get(), 1);
        assert_eq!(current.architecture_state(), &TestState(1));
        assert_eq!(current.decoder_mode(), DecoderModeId(10));
    }

    #[test]
    fn checked_application_and_mode_transition_are_atomic() {
        let current = context(1);
        let invalid = DecodeContextTransition {
            decoder_mode: DecodeFieldUpdate::Set(DecoderModeId(99)),
            architecture_state: DecodeFieldUpdate::Set(TestState(9)),
            ..DecodeContextTransition::default()
        };
        assert!(invalid
            .apply_checked(current.clone(), &TEST_MANIFEST, &ResourceLimits::STANDARD,)
            .is_err());
        assert_eq!(current.architecture_state(), &TestState(1));
        assert_eq!(current.decoder_mode(), DecoderModeId(10));

        let transition = current
            .transition_to_mode(&TEST_MANIFEST, CpuMode(1))
            .unwrap();
        let next = transition
            .apply_checked(current.clone(), &TEST_MANIFEST, &ResourceLimits::STANDARD)
            .unwrap();
        assert_eq!(next.cpu_mode(), CpuMode(1));
        assert_eq!(next.decoder_mode(), DecoderModeId(11));
        assert_eq!(next.endianness(), Endian::Big);
        assert_eq!(next.architecture_state(), current.architecture_state());
        assert_eq!(next.enabled_features(), current.enabled_features());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_canonicalizes_features_and_rejects_oversized_sequences() {
        let decoded: EnabledFeatures = serde_json::from_str("[2,0,2,1]").unwrap();
        assert_eq!(decoded, features([0, 1, 2]));

        let count = usize::try_from(ResourceLimits::STANDARD.identifiers).unwrap() + 1;
        let oversized = format!("[{}]", vec!["0"; count].join(","));
        assert!(serde_json::from_str::<EnabledFeatures>(&oversized).is_err());
    }
}
