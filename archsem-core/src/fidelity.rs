//! Orthogonal, machine-readable semantic fidelity metadata.
//!
//! Fidelity is deliberately not one `Faithful/Partial/Opaque` enum. Coverage,
//! determinism, affected observables, approximation direction, validation
//! evidence, and reasons answer different consumer questions and must survive
//! independently through lifting and normalization.

use core::fmt;

use crate::ChoiceKind;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// How much of the declared behavior relation is represented.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum SemanticCoverage {
    /// The definition claims the architecture's full behavior set for its form.
    Exact,
    /// Every architectural behavior is retained, with additional behaviors.
    ConservativeOverapproximation,
    /// Some architectural behaviors are omitted.
    Underapproximation,
    /// Different facets/forms have different approximation directions.
    MixedPartial,
    /// Inputs/outputs/effects are declared, but the internal relation is opaque.
    OpaqueDataflow,
    /// The selected semantics provider cannot represent this behavior.
    Unsupported,
    /// No coverage claim has been established.
    Unknown,
}

/// Review label used by architecture coverage catalogs.
///
/// This intentionally stays coarser than [`SemanticCoverage`]: partial
/// definitions retain their exact over/under/mixed direction in the fidelity
/// record, while the label gives release tooling one stable four-way gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(rename_all = "snake_case")
)]
#[non_exhaustive]
pub enum CoverageLabel {
    /// Reviewed full behavior relation, lowered through modeled semantics.
    Faithful,
    /// Modeled semantics with an explicitly non-exact coverage claim.
    Partial,
    /// A structured black-box relation with declared dataflow/effects.
    Opaque,
    /// The selected provider explicitly has no executable semantics.
    Absent,
}

/// What the resolved implementation actually executes.
///
/// Coverage generation derives this from program/native/opaque resolution
/// without reading the claimed [`SemanticCoverage`]. Keeping claim and
/// implementation independent is what makes drift machine-detectable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(rename_all = "snake_case")
)]
#[non_exhaustive]
pub enum SemanticImplementationDisposition {
    /// The complete instruction relation is expressed by neutral modeled
    /// semantics.
    Modeled,
    /// Modeled instruction semantics compose with one or more typed opaque
    /// subrelations. The opaque boundary is narrower than the whole
    /// instruction, so this is neither fully modeled nor structured-opaque
    /// dataflow for the complete row.
    ModeledWithOpaqueBoundary,
    /// The complete instruction relation is a structured opaque boundary.
    StructuredOpaque,
    /// The selected provider has no executable semantics for the instruction.
    Unsupported,
}
/// What a recompiler may do with the decoded instruction form.
///
/// This is independent of semantic coverage: an exact semantic relation can
/// still require its original form to preserve a hint, scheduling point, or
/// target-specific state transition. A backend that cannot meet the selected
/// disposition must fail before it mutates target IR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(rename_all = "snake_case")
)]
#[non_exhaustive]
pub enum RecompilationDisposition {
    /// The modeled relation may be lowered or selected into another legal form.
    #[default]
    Lower,
    /// The original decoded instruction form and its sequencing must be retained.
    /// Core admits this only through a validated zero-operand `@preserve_form`
    /// program ([`crate::SemProgram::with_preserved_form`]).
    PreserveForm,
    /// This semantic provider deliberately offers no recompilation path.
    Reject,
}

impl RecompilationDisposition {
    #[must_use]
    pub const fn allows_lowering(self) -> bool {
        matches!(self, Self::Lower)
    }

    #[must_use]
    pub const fn requires_form_preservation(self) -> bool {
        matches!(self, Self::PreserveForm)
    }

    #[must_use]
    pub const fn requires_rejection(self) -> bool {
        matches!(self, Self::Reject)
    }
}

impl CoverageLabel {
    /// Check the exact mapping from a multidimensional coverage claim and the
    /// independently resolved implementation disposition.
    pub const fn classify(
        coverage: SemanticCoverage,
        disposition: SemanticImplementationDisposition,
    ) -> Result<Self, CoverageLabelError> {
        use SemanticCoverage::{
            ConservativeOverapproximation, Exact, MixedPartial, OpaqueDataflow, Underapproximation,
            Unknown, Unsupported,
        };
        use SemanticImplementationDisposition::{
            Modeled, ModeledWithOpaqueBoundary, StructuredOpaque,
        };

        match (coverage, disposition) {
            (Exact, Modeled) => Ok(Self::Faithful),
            (
                ConservativeOverapproximation | Underapproximation | MixedPartial,
                Modeled | ModeledWithOpaqueBoundary,
            ) => Ok(Self::Partial),
            (OpaqueDataflow, StructuredOpaque) => Ok(Self::Opaque),
            (Unsupported, SemanticImplementationDisposition::Unsupported) => Ok(Self::Absent),
            (Unknown, _) => Err(CoverageLabelError::UnreviewedCoverage),
            (coverage, disposition) => Err(CoverageLabelError::DispositionMismatch {
                coverage,
                disposition,
            }),
        }
    }
}

/// A coverage row could not receive one of the four reviewed labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoverageLabelError {
    /// `SemanticCoverage::Unknown` is not a release label.
    UnreviewedCoverage,
    /// The claim describes a different implementation tier than the one that
    /// actually resolved.
    DispositionMismatch {
        coverage: SemanticCoverage,
        disposition: SemanticImplementationDisposition,
    },
}

impl fmt::Display for CoverageLabelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnreviewedCoverage => {
                formatter.write_str("coverage is unreviewed (`SemanticCoverage::Unknown`)")
            }
            Self::DispositionMismatch {
                coverage,
                disposition,
            } => write!(
                formatter,
                "coverage claim {coverage:?} does not match resolved disposition {disposition:?}"
            ),
        }
    }
}

impl std::error::Error for CoverageLabelError {}

/// Whether repeated execution with the same architectural inputs has one result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum DeterminismClass {
    Deterministic,
    ArchitecturalChoice,
    EnvironmentInput,
    ImplementationDefined,
    ScheduleDependent,
    Mixed,
    Unknown,
}

/// Architectural choice kinds that may influence a definition.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ChoiceKinds(u16);

impl ChoiceKinds {
    pub const NONE: Self = Self(0);
    pub const UNSPECIFIED: Self = Self(1 << 0);
    pub const CONSTRAINED_UNPREDICTABLE: Self = Self(1 << 1);
    pub const IMPLEMENTATION_DEFINED: Self = Self(1 << 2);
    pub const ENVIRONMENT: Self = Self(1 << 3);
    pub const ENTROPY: Self = Self(1 << 4);
    pub const UNINITIALIZED: Self = Self(1 << 5);
    pub const ALL: Self = Self((1 << 6) - 1);

    pub const fn from_bits(bits: u16) -> Self {
        Self(bits & Self::ALL.0)
    }

    pub const fn bits(self) -> u16 {
        self.0
    }

    pub const fn from_kind(kind: ChoiceKind) -> Self {
        match kind {
            ChoiceKind::Unspecified => Self::UNSPECIFIED,
            ChoiceKind::ConstrainedUnpredictable => Self::CONSTRAINED_UNPREDICTABLE,
            ChoiceKind::ImplementationDefined => Self::IMPLEMENTATION_DEFINED,
            ChoiceKind::Environment => Self::ENVIRONMENT,
            ChoiceKind::Entropy => Self::ENTROPY,
            ChoiceKind::Uninitialized => Self::UNINITIALIZED,
        }
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn contains_kind(self, kind: ChoiceKind) -> bool {
        self.contains(Self::from_kind(kind))
    }

    pub const fn union(self, other: Self) -> Self {
        Self::from_bits(self.0 | other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Debug for ChoiceKinds {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "ChoiceKinds({:#x})", self.0)
    }
}

/// Set relation claimed between represented and architectural behaviors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ApproximationDirection {
    Exact,
    Overapproximation,
    Underapproximation,
    Mixed,
    Unknown,
    NotApplicable,
}

/// Architectural observable facets affected by a definition or dependency.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ObservableFacets(u32);

impl ObservableFacets {
    pub const NONE: Self = Self(0);
    pub const REGISTERS: Self = Self(1 << 0);
    pub const FLAGS: Self = Self(1 << 1);
    pub const MEMORY: Self = Self(1 << 2);
    pub const CONTROL: Self = Self(1 << 3);
    pub const FAULTS: Self = Self(1 << 4);
    pub const ORDERING: Self = Self(1 << 5);
    pub const EXTERNAL: Self = Self(1 << 6);
    pub const FP_STATUS: Self = Self(1 << 7);
    pub const DECODE_CONTEXT: Self = Self(1 << 8);
    pub const PROGRESS: Self = Self(1 << 9);
    pub const ALL: Self = Self((1 << 10) - 1);

    pub const fn from_bits(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self::from_bits(self.0 | other.0)
    }

    pub const fn intersection(self, other: Self) -> Self {
        Self::from_bits(self.0 & other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Debug for ObservableFacets {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "ObservableFacets({:#x})", self.0)
    }
}

/// Independent evidence that has actually been collected for a definition.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ValidationEvidence(u32);

impl ValidationEvidence {
    pub const NONE: Self = Self(0);
    pub const SPECIFICATION_REVIEW: Self = Self(1 << 0);
    pub const STATIC_VERIFICATION: Self = Self(1 << 1);
    pub const EXECUTABLE_REFERENCE: Self = Self(1 << 2);
    pub const INDEPENDENT_MODEL: Self = Self(1 << 3);
    pub const HARDWARE_DIFFERENTIAL: Self = Self(1 << 4);
    pub const FORMAL_CHECKING: Self = Self(1 << 5);
    pub const EXHAUSTIVE_SMALL_WIDTH: Self = Self(1 << 6);
    pub const RANDOMIZED_WIDE: Self = Self(1 << 7);
    pub const PROPERTY_TESTED: Self = Self(1 << 8);
    pub const BACKEND_CONFORMANCE: Self = Self(1 << 9);
    pub const CROSS_IMPLEMENTATION: Self = Self::INDEPENDENT_MODEL;
    pub const MODEL_CHECKED: Self = Self::FORMAL_CHECKING;
    pub const ALL: Self = Self((1 << 10) - 1);

    pub const fn from_bits(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self::from_bits(self.0 | other.0)
    }

    pub const fn intersection(self, other: Self) -> Self {
        Self::from_bits(self.0 & other.0)
    }
}

impl fmt::Debug for ValidationEvidence {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "ValidationEvidence({:#x})", self.0)
    }
}

/// Stable reason codes explaining incomplete or qualified fidelity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(rename_all = "snake_case")
)]
#[non_exhaustive]
#[repr(u8)]
pub enum FidelityReasonCode {
    UnsupportedInstruction = 0,
    UnsupportedForm = 1,
    BackendCapability = 2,
    OpaquePrimitive = 3,
    ImplementationDefinedResult = 4,
    ApproximateNumericResult = 5,
    MissingArchitecturalState = 6,
    MissingFaultDetail = 7,
    MissingOrderingDetail = 8,
    MissingFlagDetail = 9,
    MissingLaneDetail = 10,
    ExternalSummary = 11,
    ResourceBoundary = 12,
    LegacyFallback = 13,
}

impl FidelityReasonCode {
    pub const ALL: [Self; 14] = [
        Self::UnsupportedInstruction,
        Self::UnsupportedForm,
        Self::BackendCapability,
        Self::OpaquePrimitive,
        Self::ImplementationDefinedResult,
        Self::ApproximateNumericResult,
        Self::MissingArchitecturalState,
        Self::MissingFaultDetail,
        Self::MissingOrderingDetail,
        Self::MissingFlagDetail,
        Self::MissingLaneDetail,
        Self::ExternalSummary,
        Self::ResourceBoundary,
        Self::LegacyFallback,
    ];

    pub const fn mask(self) -> u64 {
        1 << self as u8
    }
}

/// Compact set of [`FidelityReasonCode`] values.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FidelityReasons(u64);

impl FidelityReasons {
    pub const NONE: Self = Self(0);
    pub const UNSUPPORTED_INSTRUCTION: Self = Self(1 << 0);
    pub const UNSUPPORTED_FORM: Self = Self(1 << 1);
    pub const BACKEND_CAPABILITY: Self = Self(1 << 2);
    pub const OPAQUE_PRIMITIVE: Self = Self(1 << 3);
    pub const IMPLEMENTATION_DEFINED_RESULT: Self = Self(1 << 4);
    pub const APPROXIMATE_NUMERIC_RESULT: Self = Self(1 << 5);
    pub const MISSING_ARCHITECTURAL_STATE: Self = Self(1 << 6);
    pub const MISSING_FAULT_DETAIL: Self = Self(1 << 7);
    pub const MISSING_ORDERING_DETAIL: Self = Self(1 << 8);
    pub const MISSING_FLAG_DETAIL: Self = Self(1 << 9);
    pub const MISSING_LANE_DETAIL: Self = Self(1 << 10);
    pub const EXTERNAL_SUMMARY: Self = Self(1 << 11);
    pub const RESOURCE_BOUNDARY: Self = Self(1 << 12);
    pub const LEGACY_FALLBACK: Self = Self(1 << 13);
    pub const ALL: Self = Self((1 << 14) - 1);

    pub const fn from_bits(bits: u64) -> Self {
        Self(bits & Self::ALL.0)
    }

    pub const fn bits(self) -> u64 {
        self.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// [`Self::is_empty`] by reference, for `serde(skip_serializing_if)`.
    pub(crate) fn is_empty_ref(&self) -> bool {
        self.is_empty()
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self::from_bits(self.0 | other.0)
    }

    pub const fn from_code(reason: FidelityReasonCode) -> Self {
        Self(reason.mask())
    }

    pub const fn contains_code(self, reason: FidelityReasonCode) -> bool {
        self.0 & reason.mask() != 0
    }

    pub fn codes(self) -> impl Iterator<Item = FidelityReasonCode> {
        FidelityReasonCode::ALL
            .into_iter()
            .filter(move |reason| self.contains_code(*reason))
    }
}

impl fmt::Debug for FidelityReasons {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "FidelityReasons({:#x})", self.0)
    }
}

#[cfg(feature = "serde")]
impl Serialize for FidelityReasons {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.collect_seq(self.codes())
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for FidelityReasons {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let codes = Vec::<FidelityReasonCode>::deserialize(deserializer)?;
        Ok(codes.into_iter().fold(Self::NONE, |reasons, code| {
            reasons.union(Self::from_code(code))
        }))
    }
}

/// Complete orthogonal fidelity record for one definition or derived value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SemanticFidelity {
    pub coverage: SemanticCoverage,
    pub determinism: DeterminismClass,
    pub choice_kinds: ChoiceKinds,
    pub facets: ObservableFacets,
    pub approximation: ApproximationDirection,
    pub evidence: ValidationEvidence,
    pub reasons: FidelityReasons,
}

impl SemanticFidelity {
    pub const UNKNOWN: Self = Self {
        coverage: SemanticCoverage::Unknown,
        determinism: DeterminismClass::Unknown,
        choice_kinds: ChoiceKinds::NONE,
        facets: ObservableFacets::NONE,
        approximation: ApproximationDirection::Unknown,
        evidence: ValidationEvidence::NONE,
        reasons: FidelityReasons::NONE,
    };

    pub const fn exact(facets: ObservableFacets, determinism: DeterminismClass) -> Self {
        Self {
            coverage: SemanticCoverage::Exact,
            determinism,
            choice_kinds: ChoiceKinds::NONE,
            facets,
            approximation: ApproximationDirection::Exact,
            evidence: ValidationEvidence::NONE,
            reasons: FidelityReasons::NONE,
        }
    }

    pub const fn unsupported(facets: ObservableFacets, reasons: FidelityReasons) -> Self {
        Self {
            coverage: SemanticCoverage::Unsupported,
            determinism: DeterminismClass::Unknown,
            choice_kinds: ChoiceKinds::NONE,
            facets,
            approximation: ApproximationDirection::NotApplicable,
            evidence: ValidationEvidence::NONE,
            reasons,
        }
    }

    /// Build the coverage component of one reviewed architecture-catalog label
    /// without guessing orthogonal determinism, affected facets, or evidence.
    ///
    /// Architecture audits may refine those independent fields afterwards.
    /// `Partial` uses `MixedPartial` because the coarse label deliberately does
    /// not claim a single approximation direction.
    pub const fn coverage_claim(label: CoverageLabel, reasons: FidelityReasons) -> Self {
        match label {
            CoverageLabel::Faithful => Self {
                coverage: SemanticCoverage::Exact,
                determinism: DeterminismClass::Unknown,
                choice_kinds: ChoiceKinds::NONE,
                facets: ObservableFacets::NONE,
                approximation: ApproximationDirection::Exact,
                evidence: ValidationEvidence::NONE,
                reasons,
            },
            CoverageLabel::Partial => Self {
                coverage: SemanticCoverage::MixedPartial,
                determinism: DeterminismClass::Unknown,
                choice_kinds: ChoiceKinds::NONE,
                facets: ObservableFacets::NONE,
                approximation: ApproximationDirection::Mixed,
                evidence: ValidationEvidence::NONE,
                reasons,
            },
            CoverageLabel::Opaque => Self {
                coverage: SemanticCoverage::OpaqueDataflow,
                determinism: DeterminismClass::Unknown,
                choice_kinds: ChoiceKinds::NONE,
                facets: ObservableFacets::NONE,
                approximation: ApproximationDirection::Unknown,
                evidence: ValidationEvidence::NONE,
                reasons,
            },
            CoverageLabel::Absent => Self {
                coverage: SemanticCoverage::Unsupported,
                determinism: DeterminismClass::Unknown,
                choice_kinds: ChoiceKinds::NONE,
                facets: ObservableFacets::NONE,
                approximation: ApproximationDirection::NotApplicable,
                evidence: ValidationEvidence::NONE,
                reasons,
            },
        }
    }

    /// Classify this claim against an independently resolved implementation.
    pub const fn coverage_label(
        self,
        disposition: SemanticImplementationDisposition,
    ) -> Result<CoverageLabel, CoverageLabelError> {
        CoverageLabel::classify(self.coverage, disposition)
    }

    pub const fn with_evidence(mut self, evidence: ValidationEvidence) -> Self {
        self.evidence = evidence;
        self
    }

    pub const fn with_choice_kinds(mut self, choice_kinds: ChoiceKinds) -> Self {
        self.choice_kinds = choice_kinds;
        self
    }

    pub const fn with_reasons(mut self, reasons: FidelityReasons) -> Self {
        self.reasons = reasons;
        self
    }

    /// Retain this value's authoritative coverage/approximation pair while
    /// copying independently authored metadata from another semantic object.
    ///
    /// Architecture coverage catalogs use this when a reviewed row label owns
    /// the complete-instruction coverage claim but structured subrelations own
    /// the determinism, choice, facet, evidence, and reason declarations. The
    /// dimensions are intentionally not reconstructed from the coarse label.
    pub const fn with_orthogonal_metadata_from(mut self, metadata: Self) -> Self {
        self.determinism = metadata.determinism;
        self.choice_kinds = self.choice_kinds.union(metadata.choice_kinds);
        self.facets = self.facets.union(metadata.facets);
        self.evidence = self.evidence.union(metadata.evidence);
        self.reasons = self.reasons.union(metadata.reasons);
        self
    }

    pub fn validate(self) -> Result<(), FidelityValidationError> {
        match (self.coverage, self.approximation) {
            (SemanticCoverage::Exact, ApproximationDirection::Exact)
            | (
                SemanticCoverage::ConservativeOverapproximation,
                ApproximationDirection::Overapproximation,
            )
            | (SemanticCoverage::Underapproximation, ApproximationDirection::Underapproximation)
            | (SemanticCoverage::MixedPartial, ApproximationDirection::Mixed)
            | (SemanticCoverage::OpaqueDataflow, ApproximationDirection::Unknown)
            | (SemanticCoverage::Unsupported, ApproximationDirection::NotApplicable)
            | (SemanticCoverage::Unknown, ApproximationDirection::Unknown) => {}
            _ => Err(FidelityValidationError::CoverageApproximationMismatch {
                coverage: self.coverage,
                approximation: self.approximation,
            })?,
        }
        if self.determinism == DeterminismClass::Deterministic && !self.choice_kinds.is_empty() {
            return Err(FidelityValidationError::DeterministicWithChoiceKinds);
        }
        if matches!(
            self.determinism,
            DeterminismClass::ArchitecturalChoice
                | DeterminismClass::EnvironmentInput
                | DeterminismClass::ImplementationDefined
        ) && self.choice_kinds.is_empty()
        {
            return Err(FidelityValidationError::MissingChoiceKinds {
                determinism: self.determinism,
            });
        }
        Ok(())
    }

    /// Conservatively combine dependencies. Facets and reasons accumulate;
    /// evidence is retained only when every dependency carries it.
    pub fn dependency_join(self, other: Self) -> Self {
        Self {
            coverage: join_coverage(self.coverage, other.coverage),
            determinism: join_determinism(self.determinism, other.determinism),
            choice_kinds: self.choice_kinds.union(other.choice_kinds),
            facets: self.facets.union(other.facets),
            approximation: join_approximation(self.approximation, other.approximation),
            evidence: self.evidence.intersection(other.evidence),
            reasons: self.reasons.union(other.reasons),
        }
    }

    pub fn join_dependencies(dependencies: impl IntoIterator<Item = Self>) -> Option<Self> {
        dependencies.into_iter().reduce(Self::dependency_join)
    }
}

impl Default for SemanticFidelity {
    fn default() -> Self {
        Self::UNKNOWN
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FidelityValidationError {
    CoverageApproximationMismatch {
        coverage: SemanticCoverage,
        approximation: ApproximationDirection,
    },
    DeterministicWithChoiceKinds,
    MissingChoiceKinds {
        determinism: DeterminismClass,
    },
}

impl fmt::Display for FidelityValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoverageApproximationMismatch {
                coverage,
                approximation,
            } => write!(
                formatter,
                "semantic coverage {coverage:?} is incoherent with approximation {approximation:?}"
            ),
            Self::DeterministicWithChoiceKinds => formatter.write_str(
                "deterministic fidelity cannot declare architectural choice kinds",
            ),
            Self::MissingChoiceKinds { determinism } => write!(
                formatter,
                "nondeterminism class {determinism:?} requires at least one architectural choice kind"
            ),
        }
    }
}

impl std::error::Error for FidelityValidationError {}

fn join_coverage(left: SemanticCoverage, right: SemanticCoverage) -> SemanticCoverage {
    use SemanticCoverage::*;
    match (left, right) {
        (Unsupported, _) | (_, Unsupported) => Unsupported,
        (Unknown, _) | (_, Unknown) => Unknown,
        (Exact, value) | (value, Exact) => value,
        (OpaqueDataflow, _) | (_, OpaqueDataflow) => OpaqueDataflow,
        (ConservativeOverapproximation, ConservativeOverapproximation) => {
            ConservativeOverapproximation
        }
        (Underapproximation, Underapproximation) => Underapproximation,
        (MixedPartial, _) | (_, MixedPartial) => MixedPartial,
        (ConservativeOverapproximation, Underapproximation)
        | (Underapproximation, ConservativeOverapproximation) => MixedPartial,
    }
}

fn join_determinism(left: DeterminismClass, right: DeterminismClass) -> DeterminismClass {
    use DeterminismClass::*;
    match (left, right) {
        (Unknown, _) | (_, Unknown) => Unknown,
        (Deterministic, value) | (value, Deterministic) => value,
        (left, right) if left == right => left,
        _ => Mixed,
    }
}

fn join_approximation(
    left: ApproximationDirection,
    right: ApproximationDirection,
) -> ApproximationDirection {
    use ApproximationDirection::*;
    match (left, right) {
        (NotApplicable, _) | (_, NotApplicable) => NotApplicable,
        (Unknown, _) | (_, Unknown) => Unknown,
        (Exact, value) | (value, Exact) => value,
        (left, right) if left == right => left,
        _ => Mixed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_and_approximation_are_coherent() {
        SemanticFidelity::exact(ObservableFacets::REGISTERS, DeterminismClass::Deterministic)
            .validate()
            .unwrap();
        SemanticFidelity::unsupported(
            ObservableFacets::MEMORY,
            FidelityReasons::BACKEND_CAPABILITY,
        )
        .validate()
        .unwrap();

        let invalid = SemanticFidelity {
            coverage: SemanticCoverage::Exact,
            approximation: ApproximationDirection::Overapproximation,
            ..SemanticFidelity::UNKNOWN
        };
        assert!(matches!(
            invalid.validate(),
            Err(FidelityValidationError::CoverageApproximationMismatch { .. })
        ));

        let missing_kind = SemanticFidelity::exact(
            ObservableFacets::REGISTERS,
            DeterminismClass::EnvironmentInput,
        );
        assert!(matches!(
            missing_kind.validate(),
            Err(FidelityValidationError::MissingChoiceKinds { .. })
        ));
    }

    #[test]
    fn release_labels_require_the_exact_claim_disposition_pairing() {
        use SemanticImplementationDisposition::{
            Modeled, ModeledWithOpaqueBoundary, StructuredOpaque, Unsupported,
        };

        assert_eq!(
            CoverageLabel::classify(SemanticCoverage::Exact, Modeled),
            Ok(CoverageLabel::Faithful)
        );
        for coverage in [
            SemanticCoverage::ConservativeOverapproximation,
            SemanticCoverage::Underapproximation,
            SemanticCoverage::MixedPartial,
        ] {
            assert_eq!(
                CoverageLabel::classify(coverage, Modeled),
                Ok(CoverageLabel::Partial)
            );
            assert_eq!(
                CoverageLabel::classify(coverage, ModeledWithOpaqueBoundary),
                Ok(CoverageLabel::Partial)
            );
        }
        assert_eq!(
            CoverageLabel::classify(SemanticCoverage::OpaqueDataflow, StructuredOpaque),
            Ok(CoverageLabel::Opaque)
        );
        assert_eq!(
            CoverageLabel::classify(SemanticCoverage::Unsupported, Unsupported),
            Ok(CoverageLabel::Absent)
        );
        assert_eq!(
            CoverageLabel::classify(SemanticCoverage::Unknown, Modeled),
            Err(CoverageLabelError::UnreviewedCoverage)
        );
        assert!(matches!(
            CoverageLabel::classify(SemanticCoverage::Exact, StructuredOpaque),
            Err(CoverageLabelError::DispositionMismatch { .. })
        ));
        assert!(matches!(
            CoverageLabel::classify(SemanticCoverage::Exact, ModeledWithOpaqueBoundary),
            Err(CoverageLabelError::DispositionMismatch { .. })
        ));
        assert!(matches!(
            CoverageLabel::classify(SemanticCoverage::OpaqueDataflow, ModeledWithOpaqueBoundary),
            Err(CoverageLabelError::DispositionMismatch { .. })
        ));

        for label in [
            CoverageLabel::Faithful,
            CoverageLabel::Partial,
            CoverageLabel::Opaque,
            CoverageLabel::Absent,
        ] {
            SemanticFidelity::coverage_claim(label, FidelityReasons::NONE)
                .validate()
                .expect("every catalog label creates coherent orthogonal coverage fields");
        }
    }

    #[test]
    fn coverage_claims_preserve_independently_authored_orthogonal_metadata() {
        let metadata = SemanticFidelity {
            coverage: SemanticCoverage::OpaqueDataflow,
            determinism: DeterminismClass::ImplementationDefined,
            choice_kinds: ChoiceKinds::IMPLEMENTATION_DEFINED,
            facets: ObservableFacets::EXTERNAL.union(ObservableFacets::MEMORY),
            approximation: ApproximationDirection::Unknown,
            evidence: ValidationEvidence::SPECIFICATION_REVIEW,
            reasons: FidelityReasons::OPAQUE_PRIMITIVE
                .union(FidelityReasons::IMPLEMENTATION_DEFINED_RESULT),
        };
        let claim = SemanticFidelity::coverage_claim(
            CoverageLabel::Partial,
            FidelityReasons::MISSING_FLAG_DETAIL,
        )
        .with_orthogonal_metadata_from(metadata);

        assert_eq!(claim.coverage, SemanticCoverage::MixedPartial);
        assert_eq!(claim.approximation, ApproximationDirection::Mixed);
        assert_eq!(claim.determinism, DeterminismClass::ImplementationDefined);
        assert!(claim
            .choice_kinds
            .contains(ChoiceKinds::IMPLEMENTATION_DEFINED));
        assert!(claim.facets.contains(ObservableFacets::MEMORY));
        assert!(claim
            .evidence
            .contains(ValidationEvidence::SPECIFICATION_REVIEW));
        assert!(claim.reasons.contains(FidelityReasons::MISSING_FLAG_DETAIL));
        assert!(claim
            .reasons
            .contains(FidelityReasons::IMPLEMENTATION_DEFINED_RESULT));
        claim.validate().unwrap();
    }

    #[test]
    fn dependency_join_is_conservative_and_keeps_dimensions_independent() {
        let exact =
            SemanticFidelity::exact(ObservableFacets::REGISTERS, DeterminismClass::Deterministic)
                .with_evidence(
                    ValidationEvidence::SPECIFICATION_REVIEW
                        .union(ValidationEvidence::STATIC_VERIFICATION),
                );
        let choice = SemanticFidelity {
            coverage: SemanticCoverage::ConservativeOverapproximation,
            determinism: DeterminismClass::ArchitecturalChoice,
            choice_kinds: ChoiceKinds::UNSPECIFIED,
            facets: ObservableFacets::FLAGS,
            approximation: ApproximationDirection::Overapproximation,
            evidence: ValidationEvidence::SPECIFICATION_REVIEW,
            reasons: FidelityReasons::MISSING_FLAG_DETAIL,
        };

        let joined = exact.dependency_join(choice);
        assert_eq!(
            joined.coverage,
            SemanticCoverage::ConservativeOverapproximation
        );
        assert_eq!(joined.determinism, DeterminismClass::ArchitecturalChoice);
        assert!(joined.choice_kinds.contains_kind(ChoiceKind::Unspecified));
        assert!(joined.facets.contains(ObservableFacets::REGISTERS));
        assert!(joined.facets.contains(ObservableFacets::FLAGS));
        assert_eq!(joined.evidence, ValidationEvidence::SPECIFICATION_REVIEW);
        assert!(joined
            .reasons
            .contains(FidelityReasons::MISSING_FLAG_DETAIL));
        assert!(joined
            .reasons
            .contains_code(FidelityReasonCode::MissingFlagDetail));
        assert_eq!(
            joined.reasons.codes().collect::<Vec<_>>(),
            vec![FidelityReasonCode::MissingFlagDetail]
        );
        joined.validate().unwrap();
    }

    #[test]
    fn opposing_refinement_directions_become_mixed() {
        let over = SemanticFidelity {
            coverage: SemanticCoverage::ConservativeOverapproximation,
            approximation: ApproximationDirection::Overapproximation,
            ..SemanticFidelity::UNKNOWN
        };
        let under = SemanticFidelity {
            coverage: SemanticCoverage::Underapproximation,
            approximation: ApproximationDirection::Underapproximation,
            ..SemanticFidelity::UNKNOWN
        };
        let joined = over.dependency_join(under);
        assert_eq!(joined.coverage, SemanticCoverage::MixedPartial);
        assert_eq!(joined.approximation, ApproximationDirection::Mixed);
        joined.validate().unwrap();
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_keeps_all_orthogonal_fields() {
        let record = SemanticFidelity::exact(
            ObservableFacets::REGISTERS.union(ObservableFacets::CONTROL),
            DeterminismClass::EnvironmentInput,
        )
        .with_choice_kinds(ChoiceKinds::ENVIRONMENT)
        .with_evidence(ValidationEvidence::HARDWARE_DIFFERENTIAL)
        .with_reasons(FidelityReasons::IMPLEMENTATION_DEFINED_RESULT);
        let json = serde_json::to_string(&record).unwrap();
        assert!(json.contains("implementation_defined_result"));
        let decoded: SemanticFidelity = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, record);
    }
}
