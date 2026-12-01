//! Structured contracts for behavior that cannot be expressed by ordinary
//! semantic primitives.
//!
//! Opaque does not mean "silently touches everything". Every descriptor states
//! whether registers, memory, faults, and control are absent, known, or unknown.
//! Multi-output descriptors describe one execution whose outputs are allocated
//! together by an [`IrEmitter`](crate::IrEmitter).

use core::fmt;

use crate::{
    checked_cost, AddrSpace, ApproximationDirection, Atomicity, ChoiceKind, ChoiceKinds,
    ChoiceScope, DeterminismClass, FaultClass, FaultKind, FaultTrigger, FidelityReasons,
    LimitExceeded, MayFaultPolicy, MemoryAccessClass, MemoryEndian, MemoryEventKind,
    MemoryOrdering, MemoryVolatility, ModeSwitch, ObservableFacets, RegisterDesc, RegisterId,
    RegisterRole, RegisterWritePolicy, ResourceKind, ResourceLimits, SemanticCoverage,
    SemanticFidelity, ValidationEvidence,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Stable reason why an operation crosses a structured opaque boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum OpaqueReasonCode {
    LegacyAdapter = 0,
    MissingSemanticModel = 1,
    BackendFallback = 2,
    ArchitectureIntrinsic = 3,
    ExternalEnvironment = 4,
    ImplementationDefined = 5,
    PatternOpaque = 6,
}

/// Families of complex algorithms that stay opaque by default and may be
/// expanded into ordinary micro-ops when a backend opts in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueFamily {
    /// AES, SHA-1/SHA-256/SHA-512, SM3/SM4, and related crypto.
    Crypto,
    /// Transcendental and other math (`FSIN`/`FCOS`/`F2XM1`/…).
    Math,
}

/// Opt-in expansion of [`OpaqueFamily`] algorithms into generated IR.
///
/// The default is no expansion: complex algorithms remain a structured opaque
/// boundary. A backend that can consume the expanded micro-op stream sets the
/// matching flag, typically via [`crate::IrEmitter::opaque_expansion`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueExpansion {
    pub crypto: bool,
    pub math: bool,
}

impl OpaqueExpansion {
    pub const NONE: Self = Self {
        crypto: false,
        math: false,
    };
    pub const CRYPTO: Self = Self {
        crypto: true,
        math: false,
    };
    pub const MATH: Self = Self {
        crypto: false,
        math: true,
    };
    pub const ALL: Self = Self {
        crypto: true,
        math: true,
    };

    #[must_use]
    pub const fn expand(self, family: OpaqueFamily) -> bool {
        match family {
            OpaqueFamily::Crypto => self.crypto,
            OpaqueFamily::Math => self.math,
        }
    }
}

/// Stable operation identity independent of a target IR's intrinsic namespace.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueIntrinsicIdentity {
    pub name: String,
    /// Semantic contract revision, not a backend intrinsic version.
    pub revision: u32,
}

impl OpaqueIntrinsicIdentity {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            revision: 0,
        }
    }
}

/// Stable identity of one materialized invocation in an emitter's event stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueExecutionId(pub u32);

/// Role of one input consumed by an opaque invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueInputRole {
    Value,
    Address,
    Predicate,
    MemoryData,
    ControlTarget,
    ArchitectureState,
    /// Encoded identity selecting architecture-owned state (for example an
    /// AArch64 system register). This is not the selected state's value.
    StateSelector,
    Custom(u16),
    /// The static rounding control the instruction encodes, as the 3-bit
    /// [`crate::vm::ImmExprRef::EmbeddedRounding`] selector: the operation
    /// rounds by this input instead of the dynamic control register.
    RoundingControl,
}

/// Typed declaration corresponding one-to-one with an emitter argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueInput {
    pub width: OpaqueBitWidth,
    pub role: OpaqueInputRole,
}

impl OpaqueInput {
    /// Explicitly unknown width used only by compatibility adapters whose old
    /// API did not carry argument types.
    pub const LEGACY_UNKNOWN: Self = Self {
        width: OpaqueBitWidth::Unknown,
        role: OpaqueInputRole::Value,
    };

    pub const fn value(bits: u16) -> Self {
        Self {
            width: OpaqueBitWidth::Exact(bits),
            role: OpaqueInputRole::Value,
        }
    }
}

/// Role of one jointly produced bitvector output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueOutputRole {
    Value,
    Status,
    Predicate,
    ControlTarget,
    ArchitectureState,
    Custom(u16),
}

/// What is known about one produced bitvector before downstream dependencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueOutputState {
    /// A deterministic value whose formula is opaque at this layer.
    Defined,
    /// Architecturally undefined but stable for this produced SSA value.
    Undefined,
    /// A non-deterministic or externally selected value.
    Choice {
        kind: ChoiceKind,
        scope: ChoiceScope,
    },
    /// The descriptor cannot characterize the produced value more narrowly.
    Unknown,
}

/// Typed output of one opaque invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueOutput {
    /// Every produced emitter value has an exact, non-zero bit width.
    pub bits: u16,
    pub role: OpaqueOutputRole,
    pub state: OpaqueOutputState,
}

impl OpaqueOutput {
    pub const fn unknown(bits: u16) -> Self {
        Self {
            bits,
            role: OpaqueOutputRole::Value,
            state: OpaqueOutputState::Unknown,
        }
    }
}

/// Reference from a descriptor effect to an invocation input or output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum OpaqueValueRef {
    Input(u16),
    Output(u16),
}

/// Register/flag storage named by an opaque effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueRegisterTarget {
    Slice(RegisterDesc),
    /// One individually named one-bit architectural flag.
    Flag(RegisterDesc),
    /// Width is not known, but the physical storage identity is.
    Storage(RegisterId),
    AllRegisters,
    AllFlags,
    /// Explicit marker for a conservative clobber of every architectural
    /// register, flag, and other named state cell.
    AllArchitecturalState,
}

/// Effect on a declared register or flag target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueRegisterEffectKind {
    Read,
    Write {
        value: OpaqueValueRef,
        policy: RegisterWritePolicy,
    },
    Preserved,
    Undefined,
    /// The old API supplied only a storage-level clobber identity.
    ConservativeClobber,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueRegisterEffect {
    pub target: OpaqueRegisterTarget,
    pub effect: OpaqueRegisterEffectKind,
}

/// Exact, bounded, or unknown bit width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueBitWidth {
    Exact(u16),
    Range { min: u16, max: u16 },
    Unknown,
}

/// Address space of an opaque memory event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueAddressSpace {
    Exact(AddrSpace),
    Unknown,
}

/// One declared memory event performed by an opaque invocation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueMemoryEvent {
    pub kind: MemoryEventKind,
    pub address: Option<OpaqueValueRef>,
    pub data: Vec<OpaqueValueRef>,
    pub result: Option<u16>,
    pub address_space: OpaqueAddressSpace,
    pub address_width: OpaqueBitWidth,
    pub data_width: OpaqueBitWidth,
    pub endian: MemoryEndian,
    pub class: MemoryAccessClass,
    pub volatility: MemoryVolatility,
    pub ordering: MemoryOrdering,
    pub atomicity: Atomicity,
    pub may_fault: MayFaultPolicy,
}

/// Memory contract with an explicit distinction between none and unknown.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueMemoryBehavior {
    None,
    Events(Vec<OpaqueMemoryEvent>),
    Unknown,
}

/// Owned fault identity suitable for runtime descriptors and serialization.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueFaultKind {
    pub name: String,
    pub trigger: FaultTrigger,
    pub class: FaultClass,
}

impl From<FaultKind> for OpaqueFaultKind {
    fn from(kind: FaultKind) -> Self {
        Self {
            name: kind.name.to_owned(),
            trigger: kind.trigger,
            class: kind.class,
        }
    }
}

/// One explicitly named possible fault or trap.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueFault {
    pub kind: OpaqueFaultKind,
    /// Absent for unconditional behavior; otherwise an input/output predicate.
    pub condition: Option<OpaqueValueRef>,
}

/// Exceptional behavior with explicit none vs unknown.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueFaultBehavior {
    None,
    May(Vec<OpaqueFault>),
    Unknown,
}

/// Control behavior retained even when a target backend cannot directly lower it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpaqueControlBehavior {
    FallThrough,
    NoReturn,
    DirectJump {
        target: u64,
        mode: ModeSwitch,
    },
    IndirectJump {
        target: OpaqueValueRef,
        mode: ModeSwitch,
    },
    DirectCall {
        target: u64,
        return_to: u64,
        mode: ModeSwitch,
    },
    IndirectCall {
        target: OpaqueValueRef,
        return_to: u64,
        mode: ModeSwitch,
    },
    Return {
        target: Option<OpaqueValueRef>,
    },
    Unknown,
}

/// Explicit choice source associated with an input or jointly produced output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueChoice {
    pub value: OpaqueValueRef,
    pub kind: ChoiceKind,
    pub scope: ChoiceScope,
}

/// Const-friendly identity used by statically authored micro-op programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct OpaqueIntrinsicIdentityRef<'a> {
    pub name: &'a str,
    pub revision: u32,
}

impl<'a> OpaqueIntrinsicIdentityRef<'a> {
    pub const fn new(name: &'a str) -> Self {
        Self { name, revision: 0 }
    }

    fn into_owned(self) -> OpaqueIntrinsicIdentity {
        OpaqueIntrinsicIdentity {
            name: self.name.to_owned(),
            revision: self.revision,
        }
    }
}

/// Output metadata whose exact bit width is supplied by the verified VM slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueOutputContract {
    pub role: OpaqueOutputRole,
    pub state: OpaqueOutputState,
}

impl OpaqueOutputContract {
    pub const DEFINED_VALUE: Self = Self {
        role: OpaqueOutputRole::Value,
        state: OpaqueOutputState::Defined,
    };
    pub const UNKNOWN_VALUE: Self = Self {
        role: OpaqueOutputRole::Value,
        state: OpaqueOutputState::Unknown,
    };
}

/// Borrowed, const-authored mirror of [`OpaqueMemoryEvent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct OpaqueMemoryEventRef<'a> {
    pub kind: MemoryEventKind,
    pub address: Option<OpaqueValueRef>,
    pub data: &'a [OpaqueValueRef],
    pub result: Option<u16>,
    pub address_space: OpaqueAddressSpace,
    pub address_width: OpaqueBitWidth,
    pub data_width: OpaqueBitWidth,
    pub endian: MemoryEndian,
    pub class: MemoryAccessClass,
    pub volatility: MemoryVolatility,
    pub ordering: MemoryOrdering,
    pub atomicity: Atomicity,
    pub may_fault: MayFaultPolicy,
}

impl OpaqueMemoryEventRef<'_> {
    fn into_owned(self) -> OpaqueMemoryEvent {
        OpaqueMemoryEvent {
            kind: self.kind,
            address: self.address,
            data: self.data.to_vec(),
            result: self.result,
            address_space: self.address_space,
            address_width: self.address_width,
            data_width: self.data_width,
            endian: self.endian,
            class: self.class,
            volatility: self.volatility,
            ordering: self.ordering,
            atomicity: self.atomicity,
            may_fault: self.may_fault,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub enum OpaqueMemoryBehaviorRef<'a> {
    None,
    Events(&'a [OpaqueMemoryEventRef<'a>]),
    Unknown,
}

impl OpaqueMemoryBehaviorRef<'_> {
    fn into_owned(self) -> OpaqueMemoryBehavior {
        match self {
            Self::None => OpaqueMemoryBehavior::None,
            Self::Events(events) => OpaqueMemoryBehavior::Events(
                events
                    .iter()
                    .copied()
                    .map(OpaqueMemoryEventRef::into_owned)
                    .collect(),
            ),
            Self::Unknown => OpaqueMemoryBehavior::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct OpaqueFaultKindRef<'a> {
    pub name: &'a str,
    pub trigger: FaultTrigger,
    pub class: FaultClass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct OpaqueFaultRef<'a> {
    pub kind: OpaqueFaultKindRef<'a>,
    pub condition: Option<OpaqueValueRef>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub enum OpaqueFaultBehaviorRef<'a> {
    None,
    May(&'a [OpaqueFaultRef<'a>]),
    Unknown,
}

impl OpaqueFaultBehaviorRef<'_> {
    fn into_owned(self) -> OpaqueFaultBehavior {
        match self {
            Self::None => OpaqueFaultBehavior::None,
            Self::May(faults) => OpaqueFaultBehavior::May(
                faults
                    .iter()
                    .map(|fault| OpaqueFault {
                        kind: OpaqueFaultKind {
                            name: fault.kind.name.to_owned(),
                            trigger: fault.kind.trigger,
                            class: fault.kind.class,
                        },
                        condition: fault.condition,
                    })
                    .collect(),
            ),
            Self::Unknown => OpaqueFaultBehavior::Unknown,
        }
    }
}

/// Complete const-authored opaque contract template. Input and output widths
/// are resolved from verified VM slots; every other semantic dimension is
/// explicit here. Empty role/contract slices repeat the corresponding default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct OpaqueIntrinsicSpecRef<'a> {
    pub identity: OpaqueIntrinsicIdentityRef<'a>,
    pub reason: OpaqueReasonCode,
    pub default_input_role: OpaqueInputRole,
    pub input_roles: &'a [OpaqueInputRole],
    pub default_output: OpaqueOutputContract,
    pub outputs: &'a [OpaqueOutputContract],
    pub registers: &'a [OpaqueRegisterEffect],
    pub memory: OpaqueMemoryBehaviorRef<'a>,
    pub faults: OpaqueFaultBehaviorRef<'a>,
    pub control: OpaqueControlBehavior,
    pub choices: &'a [OpaqueChoice],
    pub volatile: bool,
    pub fidelity: SemanticFidelity,
}

impl<'a> OpaqueIntrinsicSpecRef<'a> {
    /// Deterministic opaque dataflow with no hidden architectural effects.
    pub const fn pure(name: &'a str) -> Self {
        Self {
            identity: OpaqueIntrinsicIdentityRef::new(name),
            reason: OpaqueReasonCode::ArchitectureIntrinsic,
            default_input_role: OpaqueInputRole::Value,
            input_roles: &[],
            default_output: OpaqueOutputContract::DEFINED_VALUE,
            outputs: &[],
            registers: &[],
            memory: OpaqueMemoryBehaviorRef::None,
            faults: OpaqueFaultBehaviorRef::None,
            control: OpaqueControlBehavior::FallThrough,
            choices: &[],
            volatile: false,
            fidelity: SemanticFidelity {
                coverage: SemanticCoverage::OpaqueDataflow,
                determinism: DeterminismClass::Deterministic,
                choice_kinds: ChoiceKinds::NONE,
                facets: ObservableFacets::EXTERNAL,
                approximation: ApproximationDirection::Unknown,
                evidence: ValidationEvidence::NONE,
                reasons: FidelityReasons::OPAQUE_PRIMITIVE,
            },
        }
    }

    /// Environment/architecture-state boundary with no implicit memory, fault,
    /// or control effect. Outputs are stable only as one invocation's values.
    pub const fn environment(name: &'a str, volatile: bool) -> Self {
        let facets = if volatile {
            ObservableFacets::EXTERNAL.union(ObservableFacets::ORDERING)
        } else {
            ObservableFacets::EXTERNAL
        };
        Self {
            identity: OpaqueIntrinsicIdentityRef::new(name),
            reason: OpaqueReasonCode::ExternalEnvironment,
            default_input_role: OpaqueInputRole::Value,
            input_roles: &[],
            default_output: OpaqueOutputContract::UNKNOWN_VALUE,
            outputs: &[],
            registers: &[],
            memory: OpaqueMemoryBehaviorRef::None,
            faults: OpaqueFaultBehaviorRef::None,
            control: OpaqueControlBehavior::FallThrough,
            choices: &[],
            volatile,
            fidelity: SemanticFidelity {
                coverage: SemanticCoverage::OpaqueDataflow,
                determinism: DeterminismClass::Unknown,
                choice_kinds: ChoiceKinds::NONE,
                facets,
                approximation: ApproximationDirection::Unknown,
                evidence: ValidationEvidence::NONE,
                reasons: FidelityReasons::OPAQUE_PRIMITIVE
                    .union(FidelityReasons::MISSING_ARCHITECTURAL_STATE),
            },
        }
    }

    pub fn materialize_with_limits(
        self,
        input_bits: &[u16],
        output_bits: &[u16],
        limits: &ResourceLimits,
    ) -> Result<OpaqueIntrinsic, OpaqueValidationError> {
        if !self.input_roles.is_empty() && self.input_roles.len() != input_bits.len() {
            return Err(OpaqueValidationError::InputContractArity {
                declared: self.input_roles.len(),
                arguments: input_bits.len(),
            });
        }
        if !self.outputs.is_empty() && self.outputs.len() != output_bits.len() {
            return Err(OpaqueValidationError::OutputContractArity {
                declared: self.outputs.len(),
                outputs: output_bits.len(),
            });
        }
        let inputs = input_bits
            .iter()
            .enumerate()
            .map(|(index, &bits)| OpaqueInput {
                width: OpaqueBitWidth::Exact(bits),
                role: self
                    .input_roles
                    .get(index)
                    .copied()
                    .unwrap_or(self.default_input_role),
            })
            .collect();
        let outputs = output_bits
            .iter()
            .enumerate()
            .map(|(index, &bits)| {
                let contract = self
                    .outputs
                    .get(index)
                    .copied()
                    .unwrap_or(self.default_output);
                OpaqueOutput {
                    bits,
                    role: contract.role,
                    state: contract.state,
                }
            })
            .collect();
        let descriptor = OpaqueIntrinsic {
            identity: self.identity.into_owned(),
            reason: self.reason,
            inputs,
            outputs,
            registers: self.registers.to_vec(),
            memory: self.memory.into_owned(),
            faults: self.faults.into_owned(),
            control: self.control,
            choices: self.choices.to_vec(),
            volatile: self.volatile,
            fidelity: self.fidelity,
        };
        descriptor.validate_with_limits(input_bits.len(), limits)?;
        Ok(descriptor)
    }
}

/// Owned, deserializable mirror of [`OpaqueIntrinsicSpecRef`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueIntrinsicSpec {
    pub identity: OpaqueIntrinsicIdentity,
    pub reason: OpaqueReasonCode,
    pub default_input_role: OpaqueInputRole,
    pub input_roles: Vec<OpaqueInputRole>,
    pub default_output: OpaqueOutputContract,
    pub outputs: Vec<OpaqueOutputContract>,
    pub registers: Vec<OpaqueRegisterEffect>,
    pub memory: OpaqueMemoryBehavior,
    pub faults: OpaqueFaultBehavior,
    pub control: OpaqueControlBehavior,
    pub choices: Vec<OpaqueChoice>,
    pub volatile: bool,
    pub fidelity: SemanticFidelity,
}

impl OpaqueIntrinsicSpec {
    pub fn materialize_with_limits(
        &self,
        input_bits: &[u16],
        output_bits: &[u16],
        limits: &ResourceLimits,
    ) -> Result<OpaqueIntrinsic, OpaqueValidationError> {
        if !self.input_roles.is_empty() && self.input_roles.len() != input_bits.len() {
            return Err(OpaqueValidationError::InputContractArity {
                declared: self.input_roles.len(),
                arguments: input_bits.len(),
            });
        }
        if !self.outputs.is_empty() && self.outputs.len() != output_bits.len() {
            return Err(OpaqueValidationError::OutputContractArity {
                declared: self.outputs.len(),
                outputs: output_bits.len(),
            });
        }
        let inputs = input_bits
            .iter()
            .enumerate()
            .map(|(index, &bits)| OpaqueInput {
                width: OpaqueBitWidth::Exact(bits),
                role: self
                    .input_roles
                    .get(index)
                    .copied()
                    .unwrap_or(self.default_input_role),
            })
            .collect();
        let outputs = output_bits
            .iter()
            .enumerate()
            .map(|(index, &bits)| {
                let contract = self
                    .outputs
                    .get(index)
                    .copied()
                    .unwrap_or(self.default_output);
                OpaqueOutput {
                    bits,
                    role: contract.role,
                    state: contract.state,
                }
            })
            .collect();
        let descriptor = OpaqueIntrinsic {
            identity: self.identity.clone(),
            reason: self.reason,
            inputs,
            outputs,
            registers: self.registers.clone(),
            memory: self.memory.clone(),
            faults: self.faults.clone(),
            control: self.control,
            choices: self.choices.clone(),
            volatile: self.volatile,
            fidelity: self.fidelity,
        };
        descriptor.validate_with_limits(input_bits.len(), limits)?;
        Ok(descriptor)
    }
}

/// Runtime projection used by both const-authored and deserialized programs.
#[derive(Clone, Copy, Debug)]
pub enum OpaqueIntrinsicTemplateRef<'a> {
    Borrowed(OpaqueIntrinsicSpecRef<'a>),
    Owned(&'a OpaqueIntrinsicSpec),
}

impl OpaqueIntrinsicTemplateRef<'_> {
    pub fn materialize_with_limits(
        self,
        input_bits: &[u16],
        output_bits: &[u16],
        limits: &ResourceLimits,
    ) -> Result<OpaqueIntrinsic, OpaqueValidationError> {
        match self {
            Self::Borrowed(spec) => spec.materialize_with_limits(input_bits, output_bits, limits),
            Self::Owned(spec) => spec.materialize_with_limits(input_bits, output_bits, limits),
        }
    }
}

#[cfg(feature = "serde")]
impl Serialize for OpaqueIntrinsicTemplateRef<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Borrowed(spec) => spec.serialize(serializer),
            Self::Owned(spec) => spec.serialize(serializer),
        }
    }
}

/// Complete structured contract for one opaque invocation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct OpaqueIntrinsic {
    pub identity: OpaqueIntrinsicIdentity,
    pub reason: OpaqueReasonCode,
    pub inputs: Vec<OpaqueInput>,
    pub outputs: Vec<OpaqueOutput>,
    pub registers: Vec<OpaqueRegisterEffect>,
    pub memory: OpaqueMemoryBehavior,
    pub faults: OpaqueFaultBehavior,
    pub control: OpaqueControlBehavior,
    pub choices: Vec<OpaqueChoice>,
    pub volatile: bool,
    pub fidelity: SemanticFidelity,
}

impl OpaqueIntrinsic {
    /// Conservative adapter for the legacy side-effecting intrinsic API.
    pub fn legacy_effect(
        name: impl Into<String>,
        argument_count: usize,
        clobbers: &[RegisterId],
        volatile: bool,
    ) -> Self {
        let registers = clobbers
            .iter()
            .copied()
            .map(|register| OpaqueRegisterEffect {
                target: OpaqueRegisterTarget::Storage(register),
                effect: OpaqueRegisterEffectKind::ConservativeClobber,
            })
            .collect();
        let mut facets = ObservableFacets::EXTERNAL
            .union(ObservableFacets::MEMORY)
            .union(ObservableFacets::FAULTS)
            .union(ObservableFacets::ORDERING);
        if clobbers
            .iter()
            .any(|register| register.role != RegisterRole::Flag)
        {
            facets = facets.union(ObservableFacets::REGISTERS);
        }
        if clobbers
            .iter()
            .any(|register| register.role == RegisterRole::Flag)
        {
            facets = facets.union(ObservableFacets::FLAGS);
        }
        Self {
            identity: OpaqueIntrinsicIdentity::new(name),
            reason: OpaqueReasonCode::LegacyAdapter,
            inputs: vec![OpaqueInput::LEGACY_UNKNOWN; argument_count],
            outputs: Vec::new(),
            registers,
            memory: OpaqueMemoryBehavior::Unknown,
            faults: OpaqueFaultBehavior::Unknown,
            control: OpaqueControlBehavior::FallThrough,
            choices: Vec::new(),
            volatile,
            fidelity: opaque_fidelity(facets, FidelityReasons::LEGACY_FALLBACK),
        }
    }

    /// Conservative adapter for the legacy value-producing API. Its historical
    /// contract is pure: unknown dataflow, but no implicit memory/control effect.
    pub fn legacy_value(name: impl Into<String>, argument_count: usize, bits: u16) -> Self {
        Self {
            identity: OpaqueIntrinsicIdentity::new(name),
            reason: OpaqueReasonCode::LegacyAdapter,
            inputs: vec![OpaqueInput::LEGACY_UNKNOWN; argument_count],
            outputs: vec![OpaqueOutput::unknown(bits)],
            registers: Vec::new(),
            memory: OpaqueMemoryBehavior::None,
            faults: OpaqueFaultBehavior::None,
            control: OpaqueControlBehavior::FallThrough,
            choices: Vec::new(),
            volatile: false,
            fidelity: opaque_fidelity(ObservableFacets::EXTERNAL, FidelityReasons::LEGACY_FALLBACK),
        }
    }

    /// Conservative adapter for one legacy multi-output invocation.
    pub fn legacy_multi(
        name: impl Into<String>,
        argument_count: usize,
        out_bits: &[u16],
        clobbers: &[RegisterId],
        volatile: bool,
    ) -> Self {
        let mut descriptor = if volatile || !clobbers.is_empty() {
            Self::legacy_effect(name, argument_count, clobbers, volatile)
        } else {
            Self::legacy_value(name, argument_count, out_bits.first().copied().unwrap_or(1))
        };
        descriptor.outputs = out_bits
            .iter()
            .copied()
            .map(OpaqueOutput::unknown)
            .collect();
        descriptor
    }

    /// The conservative generic contract of an opaque row with no operand-role
    /// schema.
    ///
    /// Reading every decoded operand would invent memory reads and faults for
    /// write-only forms, so the contract carries no explicit arguments and
    /// declares an aggregate architecture-state clobber instead. Authored
    /// `@preserve_form` programs spell exactly this descriptor
    /// (`reason: pattern_opaque`); coverage export reports it for rows still
    /// without a program. Instruction-specific semantics should use an
    /// authored `OpaqueIntrinsicSpecRef`.
    pub fn pattern_opaque(
        name: impl Into<String>,
        argument_count: usize,
        clobbers: &[RegisterId],
    ) -> Self {
        let mut descriptor = Self::legacy_effect(name, argument_count, clobbers, true);
        descriptor.reason = OpaqueReasonCode::PatternOpaque;
        descriptor.registers.push(OpaqueRegisterEffect {
            target: OpaqueRegisterTarget::AllArchitecturalState,
            effect: OpaqueRegisterEffectKind::ConservativeClobber,
        });
        descriptor.fidelity.facets = descriptor
            .fidelity
            .facets
            .union(ObservableFacets::REGISTERS)
            .union(ObservableFacets::FLAGS);
        descriptor.fidelity.reasons = FidelityReasons::OPAQUE_PRIMITIVE
            .union(FidelityReasons::UNSUPPORTED_FORM)
            .union(FidelityReasons::MISSING_ARCHITECTURAL_STATE);
        descriptor
    }

    /// Validate structure and all bounded costs before an emitter mutates state.
    pub fn validate_with_limits(
        &self,
        argument_count: usize,
        limits: &ResourceLimits,
    ) -> Result<(), OpaqueValidationError> {
        if self.identity.name.is_empty() {
            return Err(OpaqueValidationError::EmptyIdentity);
        }
        self.fidelity
            .validate()
            .map_err(OpaqueValidationError::InvalidFidelity)?;
        if !self
            .fidelity
            .reasons
            .contains(FidelityReasons::OPAQUE_PRIMITIVE)
        {
            return Err(OpaqueValidationError::MissingOpaqueReason);
        }
        let required_facets = required_facets(self);
        if !self.fidelity.facets.contains(required_facets) {
            return Err(OpaqueValidationError::MissingObservableFacets {
                required: required_facets,
                declared: self.fidelity.facets,
            });
        }

        if self.inputs.len() != argument_count {
            return Err(OpaqueValidationError::InputArity {
                declared: self.inputs.len(),
                arguments: argument_count,
            });
        }

        match &self.faults {
            OpaqueFaultBehavior::May(faults) => checked_cost(
                ResourceKind::StringBytes,
                limits.string_bytes,
                core::iter::once(self.identity.name.len() as u64)
                    .chain(faults.iter().map(|fault| fault.kind.name.len() as u64)),
            ),
            OpaqueFaultBehavior::None | OpaqueFaultBehavior::Unknown => limits
                .check(ResourceKind::StringBytes, self.identity.name.len() as u64)
                .map(|()| self.identity.name.len() as u64),
        }
        .map_err(OpaqueValidationError::Resource)?;
        let memory_data_refs = match &self.memory {
            OpaqueMemoryBehavior::Events(events) => checked_cost(
                ResourceKind::IntrinsicArguments,
                limits.intrinsic_arguments,
                events.iter().map(|event| event.data.len() as u64),
            )
            .map_err(OpaqueValidationError::Resource)?,
            OpaqueMemoryBehavior::None | OpaqueMemoryBehavior::Unknown => 0,
        };
        checked_cost(
            ResourceKind::IntrinsicArguments,
            limits.intrinsic_arguments,
            [argument_count as u64, memory_data_refs],
        )
        .map_err(OpaqueValidationError::Resource)?;
        limits
            .check(ResourceKind::ValueSlots, self.outputs.len() as u64)
            .map_err(OpaqueValidationError::Resource)?;
        limits
            .check(
                ResourceKind::RegisterListEntries,
                self.registers.len() as u64,
            )
            .map_err(OpaqueValidationError::Resource)?;
        let memory_events = match &self.memory {
            OpaqueMemoryBehavior::Events(events) => events.len(),
            OpaqueMemoryBehavior::None | OpaqueMemoryBehavior::Unknown => 0,
        };
        let faults = match &self.faults {
            OpaqueFaultBehavior::May(faults) => faults.len(),
            OpaqueFaultBehavior::None | OpaqueFaultBehavior::Unknown => 0,
        };
        checked_cost(
            ResourceKind::Identifiers,
            limits.identifiers,
            [
                1,
                self.inputs.len() as u64,
                self.outputs.len() as u64,
                self.registers.len() as u64,
                memory_events as u64,
                faults as u64,
                self.choices.len() as u64,
            ],
        )
        .map_err(OpaqueValidationError::Resource)?;

        for (index, input) in self.inputs.iter().enumerate() {
            if !valid_width(input.width) {
                return Err(OpaqueValidationError::InvalidInputWidth { input: index });
            }
        }
        for (index, output) in self.outputs.iter().enumerate() {
            if output.bits == 0 {
                return Err(OpaqueValidationError::InvalidOutputWidth { output: index });
            }
            validate_output_state(self, index, *output)?;
        }
        for effect in &self.registers {
            match effect.target {
                OpaqueRegisterTarget::Slice(register) => {
                    if register.bits == 0 {
                        return Err(OpaqueValidationError::ZeroRegisterWidth { register });
                    }
                    if register.id.role == RegisterRole::Flag {
                        return Err(OpaqueValidationError::FlagRequiresFlagTarget { register });
                    }
                }
                OpaqueRegisterTarget::Flag(register)
                    if register.bits != 1 || register.id.role != RegisterRole::Flag =>
                {
                    return Err(OpaqueValidationError::InvalidFlagTarget { register });
                }
                _ => {}
            }
            if matches!(
                effect.target,
                OpaqueRegisterTarget::AllRegisters
                    | OpaqueRegisterTarget::AllFlags
                    | OpaqueRegisterTarget::AllArchitecturalState
            ) && !matches!(
                effect.effect,
                OpaqueRegisterEffectKind::Read
                    | OpaqueRegisterEffectKind::Preserved
                    | OpaqueRegisterEffectKind::Undefined
                    | OpaqueRegisterEffectKind::ConservativeClobber
            ) {
                return Err(OpaqueValidationError::InvalidAllRegisterEffect);
            }
            if let OpaqueRegisterEffectKind::Write { value, .. } = effect.effect {
                validate_value_ref(value, argument_count, self.outputs.len())?;
            }
        }
        if let OpaqueMemoryBehavior::Events(events) = &self.memory {
            if events.is_empty() {
                return Err(OpaqueValidationError::EmptyMemoryEvents);
            }
            for (index, event) in events.iter().enumerate() {
                validate_width(event.address_width, index, true)?;
                validate_width(event.data_width, index, false)?;
                if let Some(address) = event.address {
                    validate_value_ref(address, argument_count, self.outputs.len())?;
                }
                for &data in &event.data {
                    validate_value_ref(data, argument_count, self.outputs.len())?;
                }
                if let Some(output) = event.result {
                    validate_output(output, self.outputs.len())?;
                }
            }
        }
        if let OpaqueFaultBehavior::May(faults) = &self.faults {
            if faults.is_empty() {
                return Err(OpaqueValidationError::EmptyFaults);
            }
            for fault in faults {
                if fault.kind.name.is_empty() {
                    return Err(OpaqueValidationError::EmptyFaultIdentity);
                }
                if let Some(condition) = fault.condition {
                    validate_value_ref(condition, argument_count, self.outputs.len())?;
                }
            }
        }
        validate_control(self.control, argument_count, self.outputs.len())?;
        for choice in &self.choices {
            validate_value_ref(choice.value, argument_count, self.outputs.len())?;
            require_choice_fidelity(self, choice.kind)?;
            if let OpaqueValueRef::Output(output) = choice.value {
                validate_choice_output(self, output, choice)?;
            }
        }
        Ok(())
    }

    pub fn validate(&self, argument_count: usize) -> Result<(), OpaqueValidationError> {
        self.validate_with_limits(argument_count, &ResourceLimits::STANDARD)
    }

    /// Explicitly named storage cells whose previous value may be destroyed.
    /// Aggregate targets intentionally remain separate so a consumer cannot
    /// accidentally narrow `AllArchitecturalState` to the registers it happened
    /// to observe elsewhere in the fragment.
    pub fn explicit_register_clobbers(&self) -> impl Iterator<Item = RegisterId> + '_ {
        self.registers.iter().filter_map(|effect| {
            let writes = matches!(
                effect.effect,
                OpaqueRegisterEffectKind::Write { .. }
                    | OpaqueRegisterEffectKind::Undefined
                    | OpaqueRegisterEffectKind::ConservativeClobber
            );
            writes.then_some(match effect.target {
                OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => {
                    Some(register.id)
                }
                OpaqueRegisterTarget::Storage(register) => Some(register),
                OpaqueRegisterTarget::AllRegisters
                | OpaqueRegisterTarget::AllFlags
                | OpaqueRegisterTarget::AllArchitecturalState => None,
            })?
        })
    }

    pub fn explicitly_read_registers(&self) -> impl Iterator<Item = RegisterId> + '_ {
        self.registers.iter().filter_map(|effect| {
            matches!(effect.effect, OpaqueRegisterEffectKind::Read).then_some(
                match effect.target {
                    OpaqueRegisterTarget::Slice(register)
                    | OpaqueRegisterTarget::Flag(register) => Some(register.id),
                    OpaqueRegisterTarget::Storage(register) => Some(register),
                    OpaqueRegisterTarget::AllRegisters
                    | OpaqueRegisterTarget::AllFlags
                    | OpaqueRegisterTarget::AllArchitecturalState => None,
                },
            )?
        })
    }

    pub fn reads_all_architectural_state(&self) -> bool {
        self.registers.iter().any(|effect| {
            effect.target == OpaqueRegisterTarget::AllArchitecturalState
                && matches!(effect.effect, OpaqueRegisterEffectKind::Read)
        })
    }

    pub fn reads_all_registers(&self) -> bool {
        self.reads_all_architectural_state()
            || self.registers.iter().any(|effect| {
                effect.target == OpaqueRegisterTarget::AllRegisters
                    && matches!(effect.effect, OpaqueRegisterEffectKind::Read)
            })
    }

    pub fn reads_all_flags(&self) -> bool {
        self.reads_all_architectural_state()
            || self.registers.iter().any(|effect| {
                effect.target == OpaqueRegisterTarget::AllFlags
                    && matches!(effect.effect, OpaqueRegisterEffectKind::Read)
            })
    }

    pub fn clobbers_all_architectural_state(&self) -> bool {
        self.registers.iter().any(|effect| {
            effect.target == OpaqueRegisterTarget::AllArchitecturalState
                && matches!(
                    effect.effect,
                    OpaqueRegisterEffectKind::Undefined
                        | OpaqueRegisterEffectKind::ConservativeClobber
                )
        })
    }

    pub fn clobbers_all_registers(&self) -> bool {
        self.clobbers_all_architectural_state()
            || self.registers.iter().any(|effect| {
                effect.target == OpaqueRegisterTarget::AllRegisters
                    && matches!(
                        effect.effect,
                        OpaqueRegisterEffectKind::Undefined
                            | OpaqueRegisterEffectKind::ConservativeClobber
                    )
            })
    }

    pub fn clobbers_all_flags(&self) -> bool {
        self.clobbers_all_architectural_state()
            || self.registers.iter().any(|effect| {
                effect.target == OpaqueRegisterTarget::AllFlags
                    && matches!(
                        effect.effect,
                        OpaqueRegisterEffectKind::Undefined
                            | OpaqueRegisterEffectKind::ConservativeClobber
                    )
            })
    }

    pub fn may_fault(&self) -> bool {
        if !matches!(self.faults, OpaqueFaultBehavior::None) {
            return true;
        }
        match &self.memory {
            OpaqueMemoryBehavior::None => false,
            OpaqueMemoryBehavior::Unknown => true,
            OpaqueMemoryBehavior::Events(events) => events
                .iter()
                .any(|event| !matches!(event.may_fault, MayFaultPolicy::Never)),
        }
    }

    pub fn may_read_memory(&self) -> bool {
        match &self.memory {
            OpaqueMemoryBehavior::None => false,
            OpaqueMemoryBehavior::Unknown => true,
            OpaqueMemoryBehavior::Events(events) => events.iter().any(|event| {
                matches!(
                    event.kind,
                    MemoryEventKind::Read
                        | MemoryEventKind::ReadModifyWrite
                        | MemoryEventKind::CompareExchange
                        | MemoryEventKind::LoadExclusive
                        | MemoryEventKind::Opaque
                )
            }),
        }
    }

    pub fn may_write_memory(&self) -> bool {
        match &self.memory {
            OpaqueMemoryBehavior::None => false,
            OpaqueMemoryBehavior::Unknown => true,
            OpaqueMemoryBehavior::Events(events) => events.iter().any(|event| {
                matches!(
                    event.kind,
                    MemoryEventKind::Write
                        | MemoryEventKind::ReadModifyWrite
                        | MemoryEventKind::CompareExchange
                        | MemoryEventKind::StoreExclusive
                        | MemoryEventKind::Opaque
                )
            }),
        }
    }

    pub fn has_memory_effect(&self) -> bool {
        !matches!(self.memory, OpaqueMemoryBehavior::None)
    }

    /// No architectural effect survives if the produced values are unused.
    pub fn is_removable_if_outputs_unused(&self) -> bool {
        self.registers.is_empty()
            && matches!(self.memory, OpaqueMemoryBehavior::None)
            && matches!(self.faults, OpaqueFaultBehavior::None)
            && matches!(self.control, OpaqueControlBehavior::FallThrough)
            && self.choices.is_empty()
            && !self.volatile
            && matches!(self.fidelity.determinism, DeterminismClass::Deterministic)
    }
}

fn opaque_fidelity(facets: ObservableFacets, reasons: FidelityReasons) -> SemanticFidelity {
    SemanticFidelity {
        coverage: SemanticCoverage::OpaqueDataflow,
        determinism: DeterminismClass::Unknown,
        choice_kinds: ChoiceKinds::NONE,
        facets,
        approximation: crate::ApproximationDirection::Unknown,
        evidence: ValidationEvidence::NONE,
        reasons: FidelityReasons::OPAQUE_PRIMITIVE.union(reasons),
    }
}

fn required_facets(descriptor: &OpaqueIntrinsic) -> ObservableFacets {
    let mut facets = ObservableFacets::EXTERNAL;
    for effect in &descriptor.registers {
        match effect.target {
            OpaqueRegisterTarget::Flag(_) | OpaqueRegisterTarget::AllFlags => {
                facets = facets.union(ObservableFacets::FLAGS);
            }
            OpaqueRegisterTarget::AllArchitecturalState => {
                facets = facets
                    .union(ObservableFacets::REGISTERS)
                    .union(ObservableFacets::FLAGS);
            }
            OpaqueRegisterTarget::Slice(_)
            | OpaqueRegisterTarget::Storage(_)
            | OpaqueRegisterTarget::AllRegisters => {
                facets = facets.union(ObservableFacets::REGISTERS);
            }
        }
    }
    match &descriptor.memory {
        OpaqueMemoryBehavior::None => {}
        OpaqueMemoryBehavior::Unknown => {
            facets = facets
                .union(ObservableFacets::MEMORY)
                .union(ObservableFacets::FAULTS)
                .union(ObservableFacets::ORDERING);
        }
        OpaqueMemoryBehavior::Events(events) => {
            facets = facets.union(ObservableFacets::MEMORY);
            if events
                .iter()
                .any(|event| !matches!(event.may_fault, MayFaultPolicy::Never))
            {
                facets = facets.union(ObservableFacets::FAULTS);
            }
            if events.iter().any(|event| {
                !matches!(
                    event.ordering,
                    MemoryOrdering::NotApplicable | MemoryOrdering::Unordered
                ) || !matches!(event.atomicity, Atomicity::NonAtomic)
                    || !matches!(event.volatility, MemoryVolatility::NonVolatile)
            }) {
                facets = facets.union(ObservableFacets::ORDERING);
            }
        }
    }
    if !matches!(descriptor.faults, OpaqueFaultBehavior::None) {
        facets = facets.union(ObservableFacets::FAULTS);
    }
    if !matches!(descriptor.control, OpaqueControlBehavior::FallThrough) {
        facets = facets.union(ObservableFacets::CONTROL);
    }
    if descriptor.volatile {
        facets = facets.union(ObservableFacets::ORDERING);
    }
    facets
}

fn validate_output(output: u16, outputs: usize) -> Result<(), OpaqueValidationError> {
    if usize::from(output) < outputs {
        Ok(())
    } else {
        Err(OpaqueValidationError::InvalidOutputReference { output, outputs })
    }
}

fn validate_value_ref(
    value: OpaqueValueRef,
    arguments: usize,
    outputs: usize,
) -> Result<(), OpaqueValidationError> {
    match value {
        OpaqueValueRef::Input(input) if usize::from(input) >= arguments => {
            Err(OpaqueValidationError::InvalidInputReference { input, arguments })
        }
        OpaqueValueRef::Output(output) => validate_output(output, outputs),
        OpaqueValueRef::Input(_) => Ok(()),
    }
}

const fn valid_width(width: OpaqueBitWidth) -> bool {
    match width {
        OpaqueBitWidth::Exact(bits) => bits != 0,
        OpaqueBitWidth::Range { min, max } => min != 0 && min <= max,
        OpaqueBitWidth::Unknown => true,
    }
}

fn validate_output_state(
    descriptor: &OpaqueIntrinsic,
    index: usize,
    output: OpaqueOutput,
) -> Result<(), OpaqueValidationError> {
    let value = OpaqueValueRef::Output(index as u16);
    let matching_choices = descriptor
        .choices
        .iter()
        .filter(|choice| choice.value == value);

    if descriptor.fidelity.determinism == DeterminismClass::Deterministic
        && output.state != OpaqueOutputState::Defined
    {
        return Err(OpaqueValidationError::DeterministicOutputState { output: index });
    }

    match output.state {
        OpaqueOutputState::Defined => {
            if matching_choices.count() != 0 {
                return Err(OpaqueValidationError::ChoiceOutputStateMismatch { output: index });
            }
        }
        OpaqueOutputState::Undefined => {
            let found = matching_choices.clone().any(|choice| {
                matches!(
                    choice.kind,
                    ChoiceKind::Unspecified | ChoiceKind::Uninitialized
                )
            });
            if !found {
                return Err(OpaqueValidationError::MissingOutputChoice { output: index });
            }
        }
        OpaqueOutputState::Choice { kind, scope } => {
            require_choice_fidelity(descriptor, kind)?;
            if !matching_choices
                .clone()
                .any(|choice| choice.kind == kind && choice.scope == scope)
            {
                return Err(OpaqueValidationError::MissingOutputChoice { output: index });
            }
        }
        OpaqueOutputState::Unknown => {
            if matching_choices.count() != 0 {
                return Err(OpaqueValidationError::ChoiceOutputStateMismatch { output: index });
            }
        }
    }
    Ok(())
}

fn validate_choice_output(
    descriptor: &OpaqueIntrinsic,
    output: u16,
    choice: &OpaqueChoice,
) -> Result<(), OpaqueValidationError> {
    let state = descriptor.outputs[usize::from(output)].state;
    let consistent = match state {
        OpaqueOutputState::Choice { kind, scope } => kind == choice.kind && scope == choice.scope,
        OpaqueOutputState::Undefined => matches!(
            choice.kind,
            ChoiceKind::Unspecified | ChoiceKind::Uninitialized
        ),
        OpaqueOutputState::Defined | OpaqueOutputState::Unknown => false,
    };
    if consistent {
        Ok(())
    } else {
        Err(OpaqueValidationError::ChoiceOutputStateMismatch {
            output: usize::from(output),
        })
    }
}

fn validate_width(
    width: OpaqueBitWidth,
    event: usize,
    address: bool,
) -> Result<(), OpaqueValidationError> {
    if !valid_width(width) {
        Err(OpaqueValidationError::InvalidMemoryWidth { event, address })
    } else {
        Ok(())
    }
}

fn validate_control(
    control: OpaqueControlBehavior,
    arguments: usize,
    outputs: usize,
) -> Result<(), OpaqueValidationError> {
    match control {
        OpaqueControlBehavior::IndirectJump { target, .. }
        | OpaqueControlBehavior::IndirectCall { target, .. } => {
            validate_value_ref(target, arguments, outputs)
        }
        OpaqueControlBehavior::Return {
            target: Some(target),
        } => validate_value_ref(target, arguments, outputs),
        _ => Ok(()),
    }
}

fn require_choice_fidelity(
    descriptor: &OpaqueIntrinsic,
    kind: ChoiceKind,
) -> Result<(), OpaqueValidationError> {
    if descriptor.fidelity.choice_kinds.contains_kind(kind) {
        Ok(())
    } else {
        Err(OpaqueValidationError::MissingChoiceFidelity { kind })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpaqueValidationError {
    EmptyIdentity,
    EmptyFaultIdentity,
    InvalidFidelity(crate::FidelityValidationError),
    MissingOpaqueReason,
    MissingObservableFacets {
        required: ObservableFacets,
        declared: ObservableFacets,
    },
    Resource(LimitExceeded),
    InputArity {
        declared: usize,
        arguments: usize,
    },
    InputContractArity {
        declared: usize,
        arguments: usize,
    },
    OutputContractArity {
        declared: usize,
        outputs: usize,
    },
    InvalidInputWidth {
        input: usize,
    },
    InvalidOutputWidth {
        output: usize,
    },
    DeterministicOutputState {
        output: usize,
    },
    MissingOutputChoice {
        output: usize,
    },
    ChoiceOutputStateMismatch {
        output: usize,
    },
    ZeroRegisterWidth {
        register: RegisterDesc,
    },
    FlagRequiresFlagTarget {
        register: RegisterDesc,
    },
    InvalidFlagTarget {
        register: RegisterDesc,
    },
    InvalidAllRegisterEffect,
    EmptyMemoryEvents,
    EmptyFaults,
    InvalidInputReference {
        input: u16,
        arguments: usize,
    },
    InvalidOutputReference {
        output: u16,
        outputs: usize,
    },
    InvalidMemoryWidth {
        event: usize,
        address: bool,
    },
    MissingChoiceFidelity {
        kind: ChoiceKind,
    },
}

impl fmt::Display for OpaqueValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyIdentity => formatter.write_str("opaque intrinsic identity is empty"),
            Self::EmptyFaultIdentity => formatter.write_str("opaque fault identity is empty"),
            Self::InvalidFidelity(error) => write!(formatter, "invalid opaque fidelity: {error}"),
            Self::MissingOpaqueReason => {
                formatter.write_str("opaque descriptor fidelity lacks OpaquePrimitive reason")
            }
            Self::MissingObservableFacets { required, declared } => write!(
                formatter,
                "opaque descriptor fidelity facets {declared:?} omit required {required:?}"
            ),
            Self::Resource(error) => write!(formatter, "opaque descriptor exceeds limits: {error}"),
            Self::InputArity {
                declared,
                arguments,
            } => write!(
                formatter,
                "opaque descriptor declares {declared} inputs for {arguments} arguments"
            ),
            Self::InputContractArity {
                declared,
                arguments,
            } => write!(
                formatter,
                "opaque authored template declares {declared} input roles for {arguments} arguments"
            ),
            Self::OutputContractArity { declared, outputs } => write!(
                formatter,
                "opaque authored template declares {declared} output contracts for {outputs} results"
            ),
            Self::InvalidInputWidth { input } => {
                write!(formatter, "opaque input {input} has an invalid width")
            }
            Self::InvalidOutputWidth { output } => {
                write!(formatter, "opaque output {output} has an invalid width")
            }
            Self::DeterministicOutputState { output } => write!(
                formatter,
                "deterministic opaque output {output} is not declared defined"
            ),
            Self::MissingOutputChoice { output } => write!(
                formatter,
                "opaque output {output} declares choice/undefined state without a matching choice"
            ),
            Self::ChoiceOutputStateMismatch { output } => write!(
                formatter,
                "opaque output {output} choice disagrees with its declared state"
            ),
            Self::ZeroRegisterWidth { register } => {
                write!(
                    formatter,
                    "opaque register slice {register:?} has zero width"
                )
            }
            Self::FlagRequiresFlagTarget { register } => write!(
                formatter,
                "opaque flag {register:?} must use the individual Flag target"
            ),
            Self::InvalidFlagTarget { register } => write!(
                formatter,
                "opaque individual flag target {register:?} is not a one-bit flag"
            ),
            Self::InvalidAllRegisterEffect => formatter.write_str(
                "all-state targets require preserved, undefined, or conservative-clobber effects",
            ),
            Self::EmptyMemoryEvents => {
                formatter.write_str("opaque memory event list is explicitly empty; use None")
            }
            Self::EmptyFaults => {
                formatter.write_str("opaque fault list is explicitly empty; use None")
            }
            Self::InvalidInputReference { input, arguments } => write!(
                formatter,
                "opaque input reference {input} exceeds argument count {arguments}"
            ),
            Self::InvalidOutputReference { output, outputs } => write!(
                formatter,
                "opaque output reference {output} exceeds output count {outputs}"
            ),
            Self::InvalidMemoryWidth { event, address } => write!(
                formatter,
                "opaque memory event {event} has an invalid {} width",
                if *address { "address" } else { "data" }
            ),
            Self::MissingChoiceFidelity { kind } => write!(
                formatter,
                "opaque choice {kind:?} is absent from descriptor fidelity"
            ),
        }
    }
}

impl std::error::Error for OpaqueValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidFidelity(error) => Some(error),
            Self::Resource(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_contracts_make_none_and_unknown_explicit() {
        let value = OpaqueIntrinsic::legacy_value("pure", 2, 32);
        assert!(matches!(value.memory, OpaqueMemoryBehavior::None));
        assert!(matches!(value.faults, OpaqueFaultBehavior::None));
        value.validate(2).unwrap();

        let effect = OpaqueIntrinsic::legacy_effect("effect", 0, &[], true);
        assert!(matches!(effect.memory, OpaqueMemoryBehavior::Unknown));
        assert!(matches!(effect.faults, OpaqueFaultBehavior::Unknown));
        effect.validate(0).unwrap();
    }

    #[test]
    fn authored_templates_materialize_exact_slot_widths_and_roles() {
        let spec = OpaqueIntrinsicSpecRef {
            input_roles: &[OpaqueInputRole::Address, OpaqueInputRole::Predicate],
            outputs: &[
                OpaqueOutputContract::DEFINED_VALUE,
                OpaqueOutputContract {
                    role: OpaqueOutputRole::Status,
                    state: OpaqueOutputState::Defined,
                },
            ],
            ..OpaqueIntrinsicSpecRef::pure("typed.template")
        };
        let descriptor = spec
            .materialize_with_limits(&[64, 1], &[80, 1], &ResourceLimits::STANDARD)
            .unwrap();

        assert_eq!(descriptor.inputs[0].width, OpaqueBitWidth::Exact(64));
        assert_eq!(descriptor.inputs[0].role, OpaqueInputRole::Address);
        assert_eq!(descriptor.inputs[1].width, OpaqueBitWidth::Exact(1));
        assert_eq!(descriptor.inputs[1].role, OpaqueInputRole::Predicate);
        assert_eq!(descriptor.outputs[0].bits, 80);
        assert_eq!(descriptor.outputs[0].role, OpaqueOutputRole::Value);
        assert_eq!(descriptor.outputs[1].bits, 1);
        assert_eq!(descriptor.outputs[1].role, OpaqueOutputRole::Status);

        assert!(matches!(
            spec.materialize_with_limits(&[64], &[80, 1], &ResourceLimits::STANDARD),
            Err(OpaqueValidationError::InputContractArity {
                declared: 2,
                arguments: 1
            })
        ));
        assert!(matches!(
            spec.materialize_with_limits(&[64, 1], &[80], &ResourceLimits::STANDARD),
            Err(OpaqueValidationError::OutputContractArity {
                declared: 2,
                outputs: 1
            })
        ));
    }

    #[test]
    fn pattern_opaque_is_an_explicit_all_state_compatibility_boundary() {
        let descriptor = OpaqueIntrinsic::pattern_opaque("unknown.form", 0, &[]);
        descriptor.validate(0).unwrap();

        assert!(descriptor.clobbers_all_architectural_state());
        assert!(matches!(descriptor.memory, OpaqueMemoryBehavior::Unknown));
        assert!(matches!(descriptor.faults, OpaqueFaultBehavior::Unknown));
        assert_eq!(descriptor.control, OpaqueControlBehavior::FallThrough);
        assert!(descriptor
            .fidelity
            .facets
            .contains(ObservableFacets::REGISTERS.union(ObservableFacets::FLAGS)));
        assert!(descriptor
            .fidelity
            .reasons
            .contains(FidelityReasons::MISSING_ARCHITECTURAL_STATE));
        assert!(!descriptor
            .fidelity
            .reasons
            .contains(FidelityReasons::LEGACY_FALLBACK));
    }

    #[test]
    fn validation_is_bounded_and_checks_cross_references_before_emission() {
        let mut descriptor = OpaqueIntrinsic::legacy_value("bounded", 0, 64);
        descriptor.registers.push(OpaqueRegisterEffect {
            target: OpaqueRegisterTarget::Slice(RegisterDesc::physical(1, 2, 64)),
            effect: OpaqueRegisterEffectKind::Write {
                value: OpaqueValueRef::Output(0),
                policy: RegisterWritePolicy::Default,
            },
        });
        descriptor.fidelity.facets = descriptor
            .fidelity
            .facets
            .union(ObservableFacets::REGISTERS);
        descriptor.validate(0).unwrap();

        descriptor.registers[0].effect = OpaqueRegisterEffectKind::Write {
            value: OpaqueValueRef::Input(0),
            policy: RegisterWritePolicy::Default,
        };
        assert!(matches!(
            descriptor.validate(0),
            Err(OpaqueValidationError::InvalidInputReference { .. })
        ));

        let mut limits = ResourceLimits::STANDARD;
        limits.string_bytes = 2;
        descriptor.inputs.push(OpaqueInput::LEGACY_UNKNOWN);
        assert!(matches!(
            descriptor.validate_with_limits(1, &limits),
            Err(OpaqueValidationError::Resource(LimitExceeded {
                resource: ResourceKind::StringBytes,
                ..
            }))
        ));
    }

    #[test]
    fn inputs_are_one_to_one_and_outputs_require_exact_nonzero_widths() {
        let mut descriptor = OpaqueIntrinsic::legacy_value("typed", 1, 32);
        assert!(matches!(
            descriptor.validate(0),
            Err(OpaqueValidationError::InputArity {
                declared: 1,
                arguments: 0
            })
        ));
        descriptor.inputs[0] = OpaqueInput::value(64);
        descriptor.validate(1).unwrap();

        descriptor.outputs[0].bits = 0;
        assert!(matches!(
            descriptor.validate(1),
            Err(OpaqueValidationError::InvalidOutputWidth { output: 0 })
        ));
    }

    #[test]
    fn output_choices_must_match_state_and_fidelity() {
        let mut descriptor = OpaqueIntrinsic::legacy_value("choice", 0, 8);
        descriptor.outputs[0].state = OpaqueOutputState::Choice {
            kind: ChoiceKind::Unspecified,
            scope: ChoiceScope::ProducedValue,
        };
        assert!(matches!(
            descriptor.validate(0),
            Err(OpaqueValidationError::MissingChoiceFidelity { .. })
        ));

        descriptor.fidelity.determinism = DeterminismClass::ArchitecturalChoice;
        descriptor.fidelity.choice_kinds = ChoiceKinds::UNSPECIFIED;
        descriptor.choices.push(OpaqueChoice {
            value: OpaqueValueRef::Output(0),
            kind: ChoiceKind::Unspecified,
            scope: ChoiceScope::ProducedValue,
        });
        descriptor.validate(0).unwrap();

        descriptor.fidelity.determinism = DeterminismClass::Deterministic;
        descriptor.fidelity.choice_kinds = ChoiceKinds::NONE;
        assert!(matches!(
            descriptor.validate(0),
            Err(OpaqueValidationError::DeterministicOutputState { output: 0 })
                | Err(OpaqueValidationError::InvalidFidelity(_))
        ));
    }

    #[test]
    fn nested_data_and_fault_names_are_preflight_bounded() {
        let mut descriptor = OpaqueIntrinsic::legacy_value("x", 0, 8);
        descriptor.memory = OpaqueMemoryBehavior::Events(vec![OpaqueMemoryEvent {
            kind: MemoryEventKind::Opaque,
            address: None,
            data: vec![OpaqueValueRef::Output(0); 3],
            result: None,
            address_space: OpaqueAddressSpace::Unknown,
            address_width: OpaqueBitWidth::Unknown,
            data_width: OpaqueBitWidth::Unknown,
            endian: MemoryEndian::Unknown,
            class: MemoryAccessClass::Opaque,
            volatility: MemoryVolatility::Unknown,
            ordering: MemoryOrdering::Unknown,
            atomicity: Atomicity::Unknown,
            may_fault: MayFaultPolicy::Unknown,
        }]);
        descriptor.fidelity.facets = descriptor
            .fidelity
            .facets
            .union(ObservableFacets::MEMORY)
            .union(ObservableFacets::FAULTS)
            .union(ObservableFacets::ORDERING);
        let mut limits = ResourceLimits::STANDARD;
        limits.intrinsic_arguments = 2;
        assert!(matches!(
            descriptor.validate_with_limits(0, &limits),
            Err(OpaqueValidationError::Resource(LimitExceeded {
                resource: ResourceKind::IntrinsicArguments,
                ..
            }))
        ));

        descriptor.memory = OpaqueMemoryBehavior::None;
        descriptor.faults = OpaqueFaultBehavior::May(vec![OpaqueFault {
            kind: OpaqueFaultKind {
                name: "long-fault-name".to_owned(),
                trigger: FaultTrigger::Software,
                class: FaultClass::Trap,
            },
            condition: None,
        }]);
        limits.intrinsic_arguments = ResourceLimits::STANDARD.intrinsic_arguments;
        limits.string_bytes = 4;
        assert!(matches!(
            descriptor.validate_with_limits(0, &limits),
            Err(OpaqueValidationError::Resource(LimitExceeded {
                resource: ResourceKind::StringBytes,
                ..
            }))
        ));
    }

    #[test]
    fn individual_flags_are_distinct_from_register_slices() {
        let flag = RegisterDesc::flag(1, 2);
        let mut descriptor = OpaqueIntrinsic::legacy_effect("flag", 0, &[], false);
        descriptor.registers.push(OpaqueRegisterEffect {
            target: OpaqueRegisterTarget::Flag(flag),
            effect: OpaqueRegisterEffectKind::Preserved,
        });
        descriptor.fidelity.facets = descriptor.fidelity.facets.union(ObservableFacets::FLAGS);
        descriptor.validate(0).unwrap();

        descriptor.registers[0].target = OpaqueRegisterTarget::Slice(flag);
        descriptor.fidelity.facets = descriptor
            .fidelity
            .facets
            .union(ObservableFacets::REGISTERS);
        assert!(matches!(
            descriptor.validate(0),
            Err(OpaqueValidationError::FlagRequiresFlagTarget { .. })
        ));
    }

    #[test]
    fn aggregate_read_queries_distinguish_registers_flags_and_all_state() {
        let mut descriptor = OpaqueIntrinsic::legacy_effect("aggregate.read", 0, &[], false);
        descriptor.registers.push(OpaqueRegisterEffect {
            target: OpaqueRegisterTarget::AllFlags,
            effect: OpaqueRegisterEffectKind::Read,
        });
        assert!(descriptor.reads_all_flags());
        assert!(!descriptor.reads_all_registers());
        assert!(!descriptor.reads_all_architectural_state());

        descriptor.registers[0].target = OpaqueRegisterTarget::AllRegisters;
        assert!(!descriptor.reads_all_flags());
        assert!(descriptor.reads_all_registers());
        assert!(!descriptor.reads_all_architectural_state());

        descriptor.registers[0].target = OpaqueRegisterTarget::AllArchitecturalState;
        assert!(descriptor.reads_all_flags());
        assert!(descriptor.reads_all_registers());
        assert!(descriptor.reads_all_architectural_state());
    }
}
