//! Architecture-neutral target-performance vocabulary.
//!
//! This module is intentionally independent from semantic dispatch and
//! canonicalization. A semantic program describes architectural behavior;
//! these records describe measured, documented, imported, or inferred costs
//! for one architecture-owned instruction form on one microarchitecture.

use core::fmt;

use crate::{Architecture, Cond, Flag, RegisterId};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Architecture-qualified stable identity of a CPU tuning model.
///
/// This is deliberately not an [`crate::ArchitectureProfileId`]. Profiles
/// select semantic catalog subsets; microarchitectures select performance data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MicroarchitectureId {
    architecture: Architecture,
    local: u64,
}

impl MicroarchitectureId {
    pub const fn new(architecture: Architecture, local: u64) -> Self {
        Self {
            architecture,
            local,
        }
    }

    pub const fn architecture(self) -> Architecture {
        self.architecture
    }

    pub const fn local(self) -> u64 {
        self.local
    }
}

/// Architecture-qualified stable identity of one exact machine-code form.
///
/// Architecture crates own the local namespace and its compatibility policy.
/// Decoder enum discriminants are not suitable local identifiers by themselves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InstructionFormId {
    architecture: Architecture,
    local: u64,
}

impl InstructionFormId {
    pub const fn new(architecture: Architecture, local: u64) -> Self {
        Self {
            architecture,
            local,
        }
    }

    pub const fn architecture(self) -> Architecture {
        self.architecture
    }

    pub const fn local(self) -> u64 {
        self.local
    }
}

/// Invalid rational performance quantity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RationalError {
    ZeroDenominator,
}

impl fmt::Display for RationalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDenominator => formatter.write_str("rational denominator must be nonzero"),
        }
    }
}

impl std::error::Error for RationalError {}

/// Reduced non-negative rational used for cycles, throughput, and counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct Rational {
    numerator: u64,
    denominator: u64,
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for Rational {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Repr {
            numerator: u64,
            denominator: u64,
        }

        let value = Repr::deserialize(deserializer)?;
        Rational::new(value.numerator, value.denominator).map_err(serde::de::Error::custom)
    }
}

impl Rational {
    pub const ZERO: Self = Self {
        numerator: 0,
        denominator: 1,
    };
    pub const ONE: Self = Self {
        numerator: 1,
        denominator: 1,
    };

    pub fn new(numerator: u64, denominator: u64) -> Result<Self, RationalError> {
        if denominator == 0 {
            return Err(RationalError::ZeroDenominator);
        }
        let divisor = gcd(numerator, denominator);
        Ok(Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        })
    }

    pub const fn integer(value: u64) -> Self {
        Self {
            numerator: value,
            denominator: 1,
        }
    }

    pub const fn numerator(self) -> u64 {
        self.numerator
    }

    pub const fn denominator(self) -> u64 {
        self.denominator
    }
}

const fn gcd(mut left: u64, mut right: u64) -> u64 {
    if left == 0 {
        return right;
    }
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

/// Cycles associated with a latency or resource occupancy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Cycles(pub Rational);

impl Cycles {
    pub const fn integer(value: u64) -> Self {
        Self(Rational::integer(value))
    }
}

/// Reciprocal throughput in cycles per instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CyclesPerInstruction(pub Rational);

impl CyclesPerInstruction {
    pub const fn integer(value: u64) -> Self {
        Self(Rational::integer(value))
    }
}

/// A source-faithful cost with explicit uncertainty and one-sided bounds.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(Serialize))]
#[non_exhaustive]
pub enum CostBound<T> {
    Exact(T),
    Range {
        lower: T,
        upper: T,
    },
    UpperBound(T),
    LowerBound(T),
    #[default]
    Unknown,
}

/// Invalid uncertainty bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CostBoundError {
    InvertedOrUnorderedRange,
}

impl fmt::Display for CostBoundError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvertedOrUnorderedRange => {
                formatter.write_str("cost range lower bound must not exceed its upper bound")
            }
        }
    }
}

impl std::error::Error for CostBoundError {}

impl<T> CostBound<T> {
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    pub fn as_ref(&self) -> CostBound<&T> {
        match self {
            Self::Exact(value) => CostBound::Exact(value),
            Self::Range { lower, upper } => CostBound::Range { lower, upper },
            Self::UpperBound(value) => CostBound::UpperBound(value),
            Self::LowerBound(value) => CostBound::LowerBound(value),
            Self::Unknown => CostBound::Unknown,
        }
    }

    pub fn try_map<U: PartialOrd>(
        self,
        map: impl Fn(T) -> U,
    ) -> Result<CostBound<U>, CostBoundError> {
        let mapped = match self {
            Self::Exact(value) => CostBound::Exact(map(value)),
            Self::Range { lower, upper } => CostBound::Range {
                lower: map(lower),
                upper: map(upper),
            },
            Self::UpperBound(value) => CostBound::UpperBound(map(value)),
            Self::LowerBound(value) => CostBound::LowerBound(map(value)),
            Self::Unknown => CostBound::Unknown,
        };
        mapped.validate()?;
        Ok(mapped)
    }
}

impl<T: PartialOrd> CostBound<T> {
    pub fn range(lower: T, upper: T) -> Result<Self, CostBoundError> {
        let range = Self::Range { lower, upper };
        range.validate()?;
        Ok(range)
    }

    pub fn validate(&self) -> Result<(), CostBoundError> {
        if let Self::Range { lower, upper } = self
            && !matches!(
                lower.partial_cmp(upper),
                Some(core::cmp::Ordering::Less | core::cmp::Ordering::Equal)
            )
        {
            return Err(CostBoundError::InvertedOrUnorderedRange);
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
impl<'de, T> Deserialize<'de> for CostBound<T>
where
    T: Deserialize<'de> + PartialOrd,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        enum Repr<T> {
            Exact(T),
            Range { lower: T, upper: T },
            UpperBound(T),
            LowerBound(T),
            Unknown,
        }

        let bound = match Repr::deserialize(deserializer)? {
            Repr::Exact(value) => Self::Exact(value),
            Repr::Range { lower, upper } => Self::Range { lower, upper },
            Repr::UpperBound(value) => Self::UpperBound(value),
            Repr::LowerBound(value) => Self::LowerBound(value),
            Repr::Unknown => Self::Unknown,
        };
        bound.validate().map_err(serde::de::Error::custom)?;
        Ok(bound)
    }
}

/// A concrete dependency endpoint within an instruction form.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OperandRole {
    ExplicitRegisterInput {
        operand: u8,
    },
    ExplicitRegisterOutput {
        operand: u8,
    },
    ImplicitRegisterInput {
        register: RegisterId,
    },
    ImplicitRegisterOutput {
        register: RegisterId,
    },
    FlagInput {
        flag: Flag,
    },
    FlagOutput {
        flag: Flag,
    },
    /// Architecture-specific flag not present in the conceptual [`Flag`] set.
    ArchitecturalFlagInput {
        register: RegisterId,
    },
    /// Architecture-specific flag not present in the conceptual [`Flag`] set.
    ArchitecturalFlagOutput {
        register: RegisterId,
    },
    MemoryDataInput {
        operand: u8,
    },
    MemoryDataOutput {
        operand: u8,
    },
    AddressBase {
        operand: u8,
    },
    AddressIndex {
        operand: u8,
    },
    ImmediateInput {
        operand: u8,
    },
}

/// Why an edge constrains scheduling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum DependencyKind {
    ExecutionLatency,
    Ordering,
}

/// Directed role-to-role latency or ordering edge.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LatencyEdge {
    pub from: OperandRole,
    pub to: OperandRole,
    pub dependency: DependencyKind,
    pub cycles: CostBound<Cycles>,
}

/// One named target resource, such as an execution port or pipeline unit.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ResourceId(pub String);

impl ResourceId {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }
}

/// Resources occupied together by one scheduling alternative.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ResourceAlternative {
    pub resources: Vec<ResourceId>,
    pub occupancy: CostBound<Cycles>,
}

/// A set of alternatives retained for pressure-aware consumers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ResourceUsage {
    pub alternatives: Vec<ResourceAlternative>,
    pub operations: CostBound<Rational>,
}

/// Counts in deliberately distinct pipeline domains.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PipelineUopCounts {
    pub frontend_decoded: CostBound<Rational>,
    pub allocation_slots: CostBound<Rational>,
    pub retire_slots: CostBound<Rational>,
    pub backend_executed: CostBound<Rational>,
    pub legacy_decode_mite: CostBound<Rational>,
    pub microcode_sequencer: CostBound<Rational>,
}

/// Throughput definitions that must not substitute for one another.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ThroughputCosts {
    pub measured_loop: CostBound<CyclesPerInstruction>,
    pub measured_unrolled: CostBound<CyclesPerInstruction>,
    pub port_derived: CostBound<CyclesPerInstruction>,
}

/// Concrete explicit-operand realization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ScenarioOperandKind {
    Register,
    Memory,
    Immediate,
    Branch,
    Other,
}

/// Encoded displacement class; the signed value itself is rarely a cost key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum DisplacementClass {
    None,
    Disp8,
    Disp16,
    Disp32,
    Disp64,
    Other(u8),
}

/// Effective-address facts retained for performance lookup.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AddressingScenario {
    pub operand: u8,
    pub has_base: bool,
    pub has_index: bool,
    pub scale: u8,
    pub displacement: DisplacementClass,
    pub rip_relative: bool,
}

/// A partial effective-address predicate. `None` means unconstrained.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AddressingPredicate {
    pub operand: u8,
    pub has_base: Option<bool>,
    pub has_index: Option<bool>,
    pub scale: Option<u8>,
    pub displacement: Option<DisplacementClass>,
    pub rip_relative: Option<bool>,
}

impl AddressingPredicate {
    pub fn matches(&self, address: &AddressingScenario) -> bool {
        self.operand == address.operand
            && self
                .has_base
                .is_none_or(|expected| expected == address.has_base)
            && self
                .has_index
                .is_none_or(|expected| expected == address.has_index)
            && self.scale.is_none_or(|expected| expected == address.scale)
            && self
                .displacement
                .is_none_or(|expected| expected == address.displacement)
            && self
                .rip_relative
                .is_none_or(|expected| expected == address.rip_relative)
    }
}

/// Instruction decorator relevant to a performance scenario.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum DecoratorKind {
    Mask,
    Zeroing,
    Broadcast,
    SuppressAllExceptions,
    EmbeddedRounding,
}

/// Rounding state retained separately from the presence of a decorator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RoundingScenario {
    Dynamic,
    Nearest,
    Down,
    Up,
    TowardZero,
    Unknown,
}

/// Cache assumption for memory-data costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum CacheLevel {
    L1,
    L2,
    L3,
    Memory,
    Unknown,
}

/// Whether timing varies with input data or values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum DataDependence {
    Independent,
    Dependent,
    Unknown,
}

/// Immediate/value class when a form has timing-relevant special cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ValueClass {
    Zero,
    One,
    NegativeOne,
    PowerOfTwo,
    Other,
    Unknown,
}

/// One fact in a resolved operand/addressing scenario.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ScenarioFact {
    ExecutionMode(u16),
    EncodingFamily(String),
    Prefix(String),
    Operand {
        operand: u8,
        kind: ScenarioOperandKind,
        width_bits: u16,
    },
    Addressing(AddressingScenario),
    Decorator {
        kind: DecoratorKind,
        enabled: bool,
    },
    Rounding(RoundingScenario),
    SameRegister {
        first: u8,
        second: u8,
        same: bool,
    },
    ZeroIdiom(bool),
    CacheLevel(CacheLevel),
    DataDependence(DataDependence),
    ValueClass {
        operand: u8,
        class: ValueClass,
    },
}

/// Predicate over a resolved scenario. Missing facts do not satisfy a predicate.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ScenarioPredicate {
    Fact(ScenarioFact),
    /// Partial explicit-operand constraint for conservative queries.
    Operand {
        operand: u8,
        kind: Option<ScenarioOperandKind>,
        width_bits: Option<u16>,
    },
    Addressing(AddressingPredicate),
}

/// Result of matching predicates against a possibly partial scenario.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScenarioCompatibility {
    Exact,
    Compatible,
    Conflict,
}

/// Contradictory or non-canonical concrete scenario facts.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScenarioValidationError {
    DuplicateFact(ScenarioFact),
    ContradictoryFacts {
        first: ScenarioFact,
        second: ScenarioFact,
    },
}

impl fmt::Display for ScenarioValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateFact(fact) => write!(formatter, "duplicate scenario fact: {fact:?}"),
            Self::ContradictoryFacts { first, second } => write!(
                formatter,
                "contradictory scenario facts: {first:?} and {second:?}"
            ),
        }
    }
}

impl std::error::Error for ScenarioValidationError {}

fn same_scenario_slot(left: &ScenarioFact, right: &ScenarioFact) -> bool {
    match (left, right) {
        (ScenarioFact::ExecutionMode(_), ScenarioFact::ExecutionMode(_))
        | (ScenarioFact::EncodingFamily(_), ScenarioFact::EncodingFamily(_))
        | (ScenarioFact::Rounding(_), ScenarioFact::Rounding(_))
        | (ScenarioFact::ZeroIdiom(_), ScenarioFact::ZeroIdiom(_))
        | (ScenarioFact::CacheLevel(_), ScenarioFact::CacheLevel(_))
        | (ScenarioFact::DataDependence(_), ScenarioFact::DataDependence(_)) => true,
        (
            ScenarioFact::Operand { operand: left, .. },
            ScenarioFact::Operand { operand: right, .. },
        )
        | (
            ScenarioFact::Addressing(AddressingScenario { operand: left, .. }),
            ScenarioFact::Addressing(AddressingScenario { operand: right, .. }),
        )
        | (
            ScenarioFact::ValueClass { operand: left, .. },
            ScenarioFact::ValueClass { operand: right, .. },
        ) => left == right,
        (
            ScenarioFact::Decorator { kind: left, .. },
            ScenarioFact::Decorator { kind: right, .. },
        ) => left == right,
        (
            ScenarioFact::SameRegister {
                first: left_first,
                second: left_second,
                ..
            },
            ScenarioFact::SameRegister {
                first: right_first,
                second: right_second,
                ..
            },
        ) => {
            let left = (
                (*left_first).min(*left_second),
                (*left_first).max(*left_second),
            );
            let right = (
                (*right_first).min(*right_second),
                (*right_first).max(*right_second),
            );
            left == right
        }
        // Multiple distinct prefixes may be present simultaneously.
        (ScenarioFact::Prefix(left), ScenarioFact::Prefix(right)) => left == right,
        _ => false,
    }
}

impl ScenarioPredicate {
    pub fn matches(&self, scenario: &InstructionScenario) -> bool {
        match self {
            Self::Fact(fact) => scenario.facts.contains(fact),
            Self::Operand {
                operand,
                kind,
                width_bits,
            } => scenario.facts.iter().any(|fact| {
                matches!(
                    fact,
                    ScenarioFact::Operand {
                        operand: actual_operand,
                        kind: actual_kind,
                        width_bits: actual_width,
                    } if actual_operand == operand
                        && kind.is_none_or(|expected| expected == *actual_kind)
                        && width_bits.is_none_or(|expected| expected == *actual_width)
                )
            }),
            Self::Addressing(predicate) => scenario.facts.iter().any(|fact| {
                matches!(fact, ScenarioFact::Addressing(address) if predicate.matches(address))
            }),
        }
    }

    pub fn compatibility(&self, scenario: &InstructionScenario) -> ScenarioCompatibility {
        match self {
            Self::Fact(expected) => {
                if scenario.facts.contains(expected) {
                    ScenarioCompatibility::Exact
                } else if scenario
                    .facts
                    .iter()
                    .any(|actual| same_scenario_slot(expected, actual))
                {
                    ScenarioCompatibility::Conflict
                } else {
                    ScenarioCompatibility::Compatible
                }
            }
            Self::Operand {
                operand,
                kind,
                width_bits,
            } => scenario
                .facts
                .iter()
                .find_map(|fact| match fact {
                    ScenarioFact::Operand {
                        operand: actual_operand,
                        kind: actual_kind,
                        width_bits: actual_width,
                    } if actual_operand == operand => Some(
                        if kind.is_none_or(|expected| expected == *actual_kind)
                            && width_bits.is_none_or(|expected| expected == *actual_width)
                        {
                            ScenarioCompatibility::Exact
                        } else {
                            ScenarioCompatibility::Conflict
                        },
                    ),
                    _ => None,
                })
                .unwrap_or(ScenarioCompatibility::Compatible),
            Self::Addressing(predicate) => scenario
                .facts
                .iter()
                .find_map(|fact| match fact {
                    ScenarioFact::Addressing(address) if address.operand == predicate.operand => {
                        Some(if predicate.matches(address) {
                            ScenarioCompatibility::Exact
                        } else {
                            ScenarioCompatibility::Conflict
                        })
                    }
                    _ => None,
                })
                .unwrap_or(ScenarioCompatibility::Compatible),
        }
    }
}

/// Concrete or partially known performance scenario.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct InstructionScenario {
    pub facts: Vec<ScenarioFact>,
}

impl InstructionScenario {
    pub fn matches(&self, predicates: &[ScenarioPredicate]) -> bool {
        self.validate().is_ok() && predicates.iter().all(|predicate| predicate.matches(self))
    }

    pub fn compatibility(
        &self,
        predicates: &[ScenarioPredicate],
    ) -> Result<ScenarioCompatibility, ScenarioValidationError> {
        self.validate()?;
        let mut result = ScenarioCompatibility::Exact;
        for predicate in predicates {
            match predicate.compatibility(self) {
                ScenarioCompatibility::Conflict => return Ok(ScenarioCompatibility::Conflict),
                ScenarioCompatibility::Compatible => result = ScenarioCompatibility::Compatible,
                ScenarioCompatibility::Exact => {}
            }
        }
        Ok(result)
    }

    pub fn validate(&self) -> Result<(), ScenarioValidationError> {
        for (index, fact) in self.facts.iter().enumerate() {
            for previous in &self.facts[..index] {
                if fact == previous {
                    return Err(ScenarioValidationError::DuplicateFact(fact.clone()));
                }
                if same_scenario_slot(fact, previous) {
                    return Err(ScenarioValidationError::ContradictoryFacts {
                        first: previous.clone(),
                        second: fact.clone(),
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for InstructionScenario {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Repr {
            facts: Vec<ScenarioFact>,
        }

        let scenario = Self {
            facts: Repr::deserialize(deserializer)?.facts,
        };
        scenario.validate().map_err(serde::de::Error::custom)?;
        Ok(scenario)
    }
}

/// Nature of the source behind one performance datum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ProvenanceKind {
    Measured,
    Documented,
    Inferred,
    Imported,
    ToolDerived,
}

/// Independently versioned provenance for performance records.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PerformanceProvenance {
    pub source: String,
    pub source_version: Option<String>,
    pub source_date: Option<String>,
    pub generator_version: String,
    pub schema_version: u32,
    pub kind: ProvenanceKind,
    /// `true` when a generator transported the datum from another dataset.
    /// This is orthogonal to whether the underlying evidence was measured,
    /// documented, inferred, or tool-derived.
    pub imported: bool,
    pub locator: Option<String>,
}

/// Addressable field within one [`InstructionPerformance`] record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum PerformanceField {
    LatencyEdge(u32),
    ResourceUsage(u32),
    FrontendDecodedUops,
    AllocationSlots,
    RetireSlots,
    BackendExecutedUops,
    LegacyDecodeMiteUops,
    MicrocodeSequencerUops,
    MeasuredLoopThroughput,
    MeasuredUnrolledThroughput,
    PortDerivedThroughput,
}

/// Per-datum provenance reference into a record's `provenance` table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PerformanceFieldProvenance {
    pub field: PerformanceField,
    pub provenance_index: u32,
}

/// Performance data for one form, target, and matching scenario predicate.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct InstructionPerformance {
    pub form: InstructionFormId,
    pub microarchitecture: MicroarchitectureId,
    pub applicable_when: Vec<ScenarioPredicate>,
    pub latency_edges: Vec<LatencyEdge>,
    pub resources: Vec<ResourceUsage>,
    pub pipeline_uops: PipelineUopCounts,
    pub throughput: ThroughputCosts,
    pub provenance: Vec<PerformanceProvenance>,
    pub field_provenance: Vec<PerformanceFieldProvenance>,
}

/// Invalid cross-field performance record.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PerformanceValidationError {
    ArchitectureMismatch {
        expected: Architecture,
        actual: Architecture,
        field: &'static str,
    },
    InvalidCostBound {
        field: String,
    },
    DuplicateLatencyEdge {
        first: usize,
        second: usize,
    },
    InvalidProvenanceIndex {
        index: u32,
        provenance_count: usize,
    },
    InvalidPerformanceFieldIndex {
        field: PerformanceField,
        available: usize,
    },
    EmptyFormPredicate,
}

impl fmt::Display for PerformanceValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArchitectureMismatch {
                expected,
                actual,
                field,
            } => write!(
                formatter,
                "{field} belongs to architecture {actual:?}, expected {expected:?}"
            ),
            Self::InvalidCostBound { field } => {
                write!(
                    formatter,
                    "performance field {field} has an invalid cost bound"
                )
            }
            Self::DuplicateLatencyEdge { first, second } => write!(
                formatter,
                "latency edges {first} and {second} have the same roles and dependency kind"
            ),
            Self::InvalidProvenanceIndex {
                index,
                provenance_count,
            } => write!(
                formatter,
                "field provenance index {index} is outside {provenance_count} records"
            ),
            Self::InvalidPerformanceFieldIndex { field, available } => write!(
                formatter,
                "field provenance target {field:?} is outside {available} available entries"
            ),
            Self::EmptyFormPredicate => formatter.write_str("form predicate has no alternatives"),
        }
    }
}

impl std::error::Error for PerformanceValidationError {}

impl InstructionPerformance {
    pub fn applies_to(&self, scenario: &InstructionScenario) -> bool {
        self.validate().is_ok() && scenario.matches(&self.applicable_when)
    }

    pub fn latencies_between<'a>(
        &'a self,
        from: &'a OperandRole,
        to: &'a OperandRole,
        dependency: DependencyKind,
    ) -> impl Iterator<Item = &'a CostBound<Cycles>> + 'a {
        self.latency_edges
            .iter()
            .filter(move |edge| {
                edge.from == *from && edge.to == *to && edge.dependency == dependency
            })
            .map(|edge| &edge.cycles)
    }

    pub fn latency_between(
        &self,
        from: &OperandRole,
        to: &OperandRole,
        dependency: DependencyKind,
    ) -> Result<Option<&CostBound<Cycles>>, PerformanceValidationError> {
        self.validate()?;
        Ok(self
            .latency_edges
            .iter()
            .find(|edge| edge.from == *from && edge.to == *to && edge.dependency == dependency)
            .map(|edge| &edge.cycles))
    }

    pub fn validate(&self) -> Result<(), PerformanceValidationError> {
        let architecture = self.microarchitecture.architecture();
        if self.form.architecture() != architecture {
            return Err(PerformanceValidationError::ArchitectureMismatch {
                expected: architecture,
                actual: self.form.architecture(),
                field: "instruction form",
            });
        }
        for (index, edge) in self.latency_edges.iter().enumerate() {
            if edge.cycles.validate().is_err() {
                return Err(PerformanceValidationError::InvalidCostBound {
                    field: format!("latency_edges[{index}]"),
                });
            }
            if let Some(first) = self.latency_edges[..index].iter().position(|previous| {
                previous.from == edge.from
                    && previous.to == edge.to
                    && previous.dependency == edge.dependency
            }) {
                return Err(PerformanceValidationError::DuplicateLatencyEdge {
                    first,
                    second: index,
                });
            }
        }
        for (index, usage) in self.resources.iter().enumerate() {
            if usage.operations.validate().is_err()
                || usage
                    .alternatives
                    .iter()
                    .any(|alternative| alternative.occupancy.validate().is_err())
            {
                return Err(PerformanceValidationError::InvalidCostBound {
                    field: format!("resources[{index}]"),
                });
            }
        }
        let count_bounds = [
            ("frontend_decoded", &self.pipeline_uops.frontend_decoded),
            ("allocation_slots", &self.pipeline_uops.allocation_slots),
            ("retire_slots", &self.pipeline_uops.retire_slots),
            ("backend_executed", &self.pipeline_uops.backend_executed),
            ("legacy_decode_mite", &self.pipeline_uops.legacy_decode_mite),
            (
                "microcode_sequencer",
                &self.pipeline_uops.microcode_sequencer,
            ),
        ];
        if let Some((field, _)) = count_bounds
            .into_iter()
            .find(|(_, bound)| bound.validate().is_err())
        {
            return Err(PerformanceValidationError::InvalidCostBound {
                field: field.to_string(),
            });
        }
        let throughput_bounds = [
            ("measured_loop", &self.throughput.measured_loop),
            ("measured_unrolled", &self.throughput.measured_unrolled),
            ("port_derived", &self.throughput.port_derived),
        ];
        if let Some((field, _)) = throughput_bounds
            .into_iter()
            .find(|(_, bound)| bound.validate().is_err())
        {
            return Err(PerformanceValidationError::InvalidCostBound {
                field: field.to_string(),
            });
        }
        if let Some(reference) = self
            .field_provenance
            .iter()
            .find(|reference| reference.provenance_index as usize >= self.provenance.len())
        {
            return Err(PerformanceValidationError::InvalidProvenanceIndex {
                index: reference.provenance_index,
                provenance_count: self.provenance.len(),
            });
        }
        for reference in &self.field_provenance {
            let invalid = match reference.field {
                PerformanceField::LatencyEdge(index) => {
                    (index as usize >= self.latency_edges.len()).then_some(self.latency_edges.len())
                }
                PerformanceField::ResourceUsage(index) => {
                    (index as usize >= self.resources.len()).then_some(self.resources.len())
                }
                PerformanceField::FrontendDecodedUops
                | PerformanceField::AllocationSlots
                | PerformanceField::RetireSlots
                | PerformanceField::BackendExecutedUops
                | PerformanceField::LegacyDecodeMiteUops
                | PerformanceField::MicrocodeSequencerUops
                | PerformanceField::MeasuredLoopThroughput
                | PerformanceField::MeasuredUnrolledThroughput
                | PerformanceField::PortDerivedThroughput => None,
            };
            if let Some(available) = invalid {
                return Err(PerformanceValidationError::InvalidPerformanceFieldIndex {
                    field: reference.field,
                    available,
                });
            }
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for InstructionPerformance {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Repr {
            form: InstructionFormId,
            microarchitecture: MicroarchitectureId,
            applicable_when: Vec<ScenarioPredicate>,
            latency_edges: Vec<LatencyEdge>,
            resources: Vec<ResourceUsage>,
            pipeline_uops: PipelineUopCounts,
            throughput: ThroughputCosts,
            provenance: Vec<PerformanceProvenance>,
            field_provenance: Vec<PerformanceFieldProvenance>,
        }

        let value = Repr::deserialize(deserializer)?;
        let record = Self {
            form: value.form,
            microarchitecture: value.microarchitecture,
            applicable_when: value.applicable_when,
            latency_edges: value.latency_edges,
            resources: value.resources,
            pipeline_uops: value.pipeline_uops,
            throughput: value.throughput,
            provenance: value.provenance,
            field_provenance: value.field_provenance,
        };
        record.validate().map_err(serde::de::Error::custom)?;
        Ok(record)
    }
}

/// Form selector used by relational fusion rules.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormPredicate {
    Exact(InstructionFormId),
    AnyOf(Vec<InstructionFormId>),
}

impl FormPredicate {
    pub fn matches(&self, form: InstructionFormId) -> bool {
        match self {
            Self::Exact(expected) => *expected == form,
            Self::AnyOf(forms) => forms.contains(&form),
        }
    }

    pub fn validate_architecture(
        &self,
        architecture: Architecture,
    ) -> Result<(), PerformanceValidationError> {
        let forms = match self {
            Self::Exact(form) => core::slice::from_ref(form),
            Self::AnyOf(forms) if forms.is_empty() => {
                return Err(PerformanceValidationError::EmptyFormPredicate)
            }
            Self::AnyOf(forms) => forms.as_slice(),
        };
        if let Some(form) = forms
            .iter()
            .find(|form| form.architecture() != architecture)
        {
            return Err(PerformanceValidationError::ArchitectureMismatch {
                expected: architecture,
                actual: form.architecture(),
                field: "fusion form predicate",
            });
        }
        Ok(())
    }
}

/// Condition selector for the second instruction in a macro-fusion pair.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ConditionPredicate {
    /// Any real decoded condition. An instruction with no condition never
    /// satisfies a macro-fusion Jcc predicate.
    Any,
    Exact(Cond),
    AnyOf(Vec<Cond>),
}

impl ConditionPredicate {
    pub fn matches(&self, condition: Option<Cond>) -> bool {
        match self {
            Self::Any => condition.is_some(),
            Self::Exact(expected) => condition == Some(*expected),
            Self::AnyOf(expected) => condition.is_some_and(|value| expected.contains(&value)),
        }
    }
}

/// Placement restrictions that cannot be assigned to either instruction alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FusionPlacement {
    pub adjacent: bool,
    pub first_address: u64,
    pub first_len: u8,
    pub second_len: u8,
}

/// Optional fetch/alignment boundary for a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FetchBoundaryRestriction {
    pub boundary_bytes: u16,
    pub may_cross: bool,
}

impl FetchBoundaryRestriction {
    pub fn allows(&self, placement: FusionPlacement) -> bool {
        if self.may_cross || self.boundary_bytes == 0 {
            return true;
        }
        let boundary = u64::from(self.boundary_bytes);
        let pair_len = u64::from(placement.first_len) + u64::from(placement.second_len);
        if pair_len == 0 {
            return false;
        }
        placement.first_address / boundary
            == placement.first_address.saturating_add(pair_len - 1) / boundary
    }
}

/// Relational restrictions for a macro-fusion pair.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MacroFusionRestrictions {
    pub first_scenario: Vec<ScenarioPredicate>,
    pub second_scenario: Vec<ScenarioPredicate>,
    pub allowed_modes: Vec<u16>,
    pub required_prefixes: Vec<String>,
    pub forbidden_prefixes: Vec<String>,
    pub required_adjacency: bool,
    pub fetch_boundary: Option<FetchBoundaryRestriction>,
}

/// Resulting total pipeline and resource usage of the fused pair.
///
/// These are replacement totals for the two-instruction pair, never deltas to
/// add to the individual instruction records.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FusionEffect {
    pub fused_pair_pipeline_uops: PipelineUopCounts,
    pub fused_pair_resources: Vec<ResourceUsage>,
}

/// One CPU-specific macro-fusion rule over an ordered instruction pair.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MacroFusionRule {
    pub microarchitecture: MicroarchitectureId,
    pub first: FormPredicate,
    pub second: FormPredicate,
    pub second_condition: ConditionPredicate,
    pub restrictions: MacroFusionRestrictions,
    pub result: FusionEffect,
    pub provenance: Vec<PerformanceProvenance>,
}

impl MacroFusionRule {
    pub fn validate(&self) -> Result<(), PerformanceValidationError> {
        let architecture = self.microarchitecture.architecture();
        self.first.validate_architecture(architecture)?;
        self.second.validate_architecture(architecture)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matches(
        &self,
        microarchitecture: MicroarchitectureId,
        first: InstructionFormId,
        first_scenario: &InstructionScenario,
        second: InstructionFormId,
        second_condition: Option<Cond>,
        second_scenario: &InstructionScenario,
        placement: FusionPlacement,
    ) -> bool {
        if self.validate().is_err()
            || self.microarchitecture != microarchitecture
            || !self.first.matches(first)
            || !self.second.matches(second)
            || !self.second_condition.matches(second_condition)
            || (self.restrictions.required_adjacency && !placement.adjacent)
            || !first_scenario.matches(&self.restrictions.first_scenario)
            || !second_scenario.matches(&self.restrictions.second_scenario)
        {
            return false;
        }
        if !self.restrictions.allowed_modes.is_empty() {
            let mode_matches = self.restrictions.allowed_modes.iter().any(|mode| {
                first_scenario
                    .facts
                    .contains(&ScenarioFact::ExecutionMode(*mode))
                    && second_scenario
                        .facts
                        .contains(&ScenarioFact::ExecutionMode(*mode))
            });
            if !mode_matches {
                return false;
            }
        }
        let has_prefix = |scenario: &InstructionScenario, prefix: &str| {
            scenario
                .facts
                .contains(&ScenarioFact::Prefix(prefix.to_owned()))
        };
        if self.restrictions.required_prefixes.iter().any(|prefix| {
            !has_prefix(first_scenario, prefix) && !has_prefix(second_scenario, prefix)
        }) || self
            .restrictions
            .forbidden_prefixes
            .iter()
            .any(|prefix| has_prefix(first_scenario, prefix) || has_prefix(second_scenario, prefix))
        {
            return false;
        }
        self.restrictions
            .fetch_boundary
            .is_none_or(|restriction| restriction.allows(placement))
    }
}

/// Pipeline decomposition represented by one micro-fusion rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MicroFusionKind {
    LoadAndOperation,
    StoreAddressAndData,
}

/// Counts before and after crossing a fused pipeline-domain boundary.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PipelineDomainCounts {
    pub fused: PipelineUopCounts,
    pub unfused: PipelineUopCounts,
}

/// CPU-specific rule that forces a fused form to unlaminate.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct UnlaminationRule {
    pub when: Vec<ScenarioPredicate>,
    pub source_count_above: Option<u8>,
    pub resulting_unfused: PipelineUopCounts,
    pub provenance: Vec<PerformanceProvenance>,
}

impl UnlaminationRule {
    pub fn matches(&self, scenario: &InstructionScenario, source_count: u8) -> bool {
        scenario.matches(&self.when)
            && self
                .source_count_above
                .is_none_or(|threshold| source_count > threshold)
    }
}

/// Per-form load/store micro-fusion and unlamination model.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MicroFusionRule {
    pub microarchitecture: MicroarchitectureId,
    pub form: FormPredicate,
    pub kind: MicroFusionKind,
    pub when: Vec<ScenarioPredicate>,
    pub maximum_source_count: Option<u8>,
    pub counts: PipelineDomainCounts,
    pub unlamination: Vec<UnlaminationRule>,
    pub provenance: Vec<PerformanceProvenance>,
}

/// Selected pipeline-domain result of a micro-fusion query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicroFusionSelection<'a> {
    Fused(&'a PipelineDomainCounts),
    Unlaminated(&'a PipelineUopCounts),
}

impl MicroFusionRule {
    pub fn validate(&self) -> Result<(), PerformanceValidationError> {
        self.form
            .validate_architecture(self.microarchitecture.architecture())
    }

    pub fn select(
        &self,
        microarchitecture: MicroarchitectureId,
        form: InstructionFormId,
        scenario: &InstructionScenario,
        source_count: u8,
    ) -> Option<MicroFusionSelection<'_>> {
        if self.validate().is_err()
            || self.microarchitecture != microarchitecture
            || !self.form.matches(form)
            || !scenario.matches(&self.when)
            || self
                .maximum_source_count
                .is_some_and(|maximum| source_count > maximum)
        {
            return None;
        }
        if let Some(rule) = self
            .unlamination
            .iter()
            .find(|rule| rule.matches(scenario, source_count))
        {
            return Some(MicroFusionSelection::Unlaminated(&rule.resulting_unfused));
        }
        Some(MicroFusionSelection::Fused(&self.counts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(local: u64) -> InstructionFormId {
        InstructionFormId::new(Architecture::AMD64, local)
    }

    fn cpu() -> MicroarchitectureId {
        MicroarchitectureId::new(Architecture::AMD64, 7)
    }

    fn counts(frontend: u64, retire: u64, backend: u64) -> PipelineUopCounts {
        PipelineUopCounts {
            frontend_decoded: CostBound::Exact(Rational::integer(frontend)),
            allocation_slots: CostBound::Unknown,
            retire_slots: CostBound::Exact(Rational::integer(retire)),
            backend_executed: CostBound::Exact(Rational::integer(backend)),
            ..PipelineUopCounts::default()
        }
    }

    #[test]
    fn rational_and_all_cost_bound_shapes_are_lossless() {
        assert_eq!(Rational::new(6, 8).unwrap(), Rational::new(3, 4).unwrap());
        assert_eq!(Rational::new(1, 0), Err(RationalError::ZeroDenominator));
        let values = [
            CostBound::Exact(2_u8),
            CostBound::Range { lower: 2, upper: 9 },
            CostBound::UpperBound(9),
            CostBound::LowerBound(2),
            CostBound::Unknown,
        ];
        assert!(matches!(values[1], CostBound::Range { lower: 2, upper: 9 }));
        assert!(matches!(values[2], CostBound::UpperBound(9)));
        assert!(matches!(values[3], CostBound::LowerBound(2)));
        assert!(values[4].is_unknown());
        assert_eq!(
            CostBound::range(9_u8, 2),
            Err(CostBoundError::InvertedOrUnorderedRange)
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn rational_deserialization_revalidates_and_canonicalizes() {
        let reduced: Rational = serde_json::from_str(r#"{"numerator":6,"denominator":8}"#).unwrap();
        assert_eq!(reduced, Rational::new(3, 4).unwrap());
        assert!(serde_json::from_str::<Rational>(r#"{"numerator":1,"denominator":0}"#).is_err());
        assert!(
            serde_json::from_str::<CostBound<u8>>(r#"{"Range":{"lower":9,"upper":2}}"#).is_err()
        );

        assert!(serde_json::from_str::<InstructionScenario>(
            r#"{"facts":[{"ExecutionMode":32},{"ExecutionMode":64}]}"#
        )
        .is_err());
    }

    #[test]
    fn roles_keep_address_data_and_individual_flags_distinct() {
        let cf = OperandRole::FlagInput { flag: Flag::Carry };
        let zf = OperandRole::FlagInput { flag: Flag::Zero };
        assert_ne!(cf, zf);
        assert_ne!(
            OperandRole::AddressBase { operand: 1 },
            OperandRole::AddressIndex { operand: 1 }
        );
        assert_ne!(
            OperandRole::AddressBase { operand: 1 },
            OperandRole::MemoryDataInput { operand: 1 }
        );

        let performance = InstructionPerformance {
            form: form(1),
            microarchitecture: cpu(),
            applicable_when: vec![],
            latency_edges: vec![LatencyEdge {
                from: cf.clone(),
                to: OperandRole::ExplicitRegisterOutput { operand: 0 },
                dependency: DependencyKind::ExecutionLatency,
                cycles: CostBound::Range {
                    lower: Cycles::integer(1),
                    upper: Cycles::integer(3),
                },
            }],
            resources: vec![],
            pipeline_uops: PipelineUopCounts::default(),
            throughput: ThroughputCosts::default(),
            provenance: vec![],
            field_provenance: vec![],
        };
        assert!(matches!(
            performance.latency_between(
                &cf,
                &OperandRole::ExplicitRegisterOutput { operand: 0 },
                DependencyKind::ExecutionLatency
            ),
            Ok(Some(CostBound::Range { .. }))
        ));
        assert!(performance
            .latency_between(
                &zf,
                &OperandRole::ExplicitRegisterOutput { operand: 0 },
                DependencyKind::ExecutionLatency
            )
            .unwrap()
            .is_none());
    }

    #[test]
    fn throughput_and_pipeline_domains_never_collapse() {
        let throughput = ThroughputCosts {
            measured_loop: CostBound::Exact(CyclesPerInstruction(Rational::new(1, 2).unwrap())),
            measured_unrolled: CostBound::Exact(CyclesPerInstruction(Rational::new(3, 4).unwrap())),
            port_derived: CostBound::UpperBound(CyclesPerInstruction(Rational::ONE)),
        };
        assert_ne!(throughput.measured_loop, throughput.measured_unrolled);
        assert!(matches!(throughput.port_derived, CostBound::UpperBound(_)));

        let counts = PipelineUopCounts {
            frontend_decoded: CostBound::Exact(Rational::integer(1)),
            allocation_slots: CostBound::Exact(Rational::integer(2)),
            retire_slots: CostBound::Exact(Rational::integer(3)),
            backend_executed: CostBound::Exact(Rational::integer(4)),
            legacy_decode_mite: CostBound::Exact(Rational::integer(5)),
            microcode_sequencer: CostBound::Exact(Rational::integer(6)),
        };
        assert_ne!(counts.frontend_decoded, counts.backend_executed);
        assert_ne!(counts.legacy_decode_mite, counts.microcode_sequencer);
        assert!(PipelineUopCounts::default().frontend_decoded.is_unknown());
    }

    #[test]
    fn per_field_provenance_and_architecture_admission_are_explicit() {
        let measured_import = PerformanceProvenance {
            source: "synthetic measurement".to_string(),
            source_version: Some("v1".to_string()),
            source_date: Some("2026-07-16".to_string()),
            generator_version: "test".to_string(),
            schema_version: 1,
            kind: ProvenanceKind::Measured,
            imported: true,
            locator: None,
        };
        let tool_import = PerformanceProvenance {
            kind: ProvenanceKind::ToolDerived,
            ..measured_import.clone()
        };
        let mut record = InstructionPerformance {
            form: form(5),
            microarchitecture: cpu(),
            applicable_when: vec![],
            latency_edges: vec![],
            resources: vec![],
            pipeline_uops: PipelineUopCounts::default(),
            throughput: ThroughputCosts {
                measured_loop: CostBound::Exact(CyclesPerInstruction::integer(1)),
                measured_unrolled: CostBound::Unknown,
                port_derived: CostBound::Exact(CyclesPerInstruction::integer(1)),
            },
            provenance: vec![measured_import, tool_import],
            field_provenance: vec![
                PerformanceFieldProvenance {
                    field: PerformanceField::MeasuredLoopThroughput,
                    provenance_index: 0,
                },
                PerformanceFieldProvenance {
                    field: PerformanceField::PortDerivedThroughput,
                    provenance_index: 1,
                },
            ],
        };
        assert!(record.validate().is_ok());
        assert!(record.provenance[0].imported);
        assert_ne!(record.provenance[0].kind, record.provenance[1].kind);

        record.field_provenance.push(PerformanceFieldProvenance {
            field: PerformanceField::LatencyEdge(0),
            provenance_index: 0,
        });
        assert!(matches!(
            record.validate(),
            Err(PerformanceValidationError::InvalidPerformanceFieldIndex {
                field: PerformanceField::LatencyEdge(0),
                available: 0,
            })
        ));
        record.field_provenance.pop();
        record.field_provenance.push(PerformanceFieldProvenance {
            field: PerformanceField::ResourceUsage(0),
            provenance_index: 0,
        });
        assert!(matches!(
            record.validate(),
            Err(PerformanceValidationError::InvalidPerformanceFieldIndex {
                field: PerformanceField::ResourceUsage(0),
                available: 0,
            })
        ));
        record.field_provenance.pop();

        record.form = InstructionFormId::new(Architecture::ARM64, 5);
        assert!(matches!(
            record.validate(),
            Err(PerformanceValidationError::ArchitectureMismatch { .. })
        ));
    }

    #[test]
    fn scenario_predicates_separate_register_memory_and_address_shapes() {
        let scenario = InstructionScenario {
            facts: vec![
                ScenarioFact::Operand {
                    operand: 1,
                    kind: ScenarioOperandKind::Memory,
                    width_bits: 64,
                },
                ScenarioFact::Addressing(AddressingScenario {
                    operand: 1,
                    has_base: true,
                    has_index: true,
                    scale: 4,
                    displacement: DisplacementClass::Disp8,
                    rip_relative: false,
                }),
                ScenarioFact::Decorator {
                    kind: DecoratorKind::Broadcast,
                    enabled: true,
                },
            ],
        };
        assert!(scenario.matches(&[
            ScenarioPredicate::Operand {
                operand: 1,
                kind: Some(ScenarioOperandKind::Memory),
                width_bits: None,
            },
            ScenarioPredicate::Addressing(AddressingPredicate {
                operand: 1,
                has_base: Some(true),
                has_index: Some(true),
                scale: Some(4),
                displacement: None,
                rip_relative: Some(false),
            }),
        ]));
        assert!(
            !scenario.matches(&[ScenarioPredicate::Fact(ScenarioFact::Operand {
                operand: 1,
                kind: ScenarioOperandKind::Register,
                width_bits: 64,
            },)])
        );

        let partial = InstructionScenario {
            facts: vec![ScenarioFact::ExecutionMode(64)],
        };
        assert_eq!(
            partial
                .compatibility(&[ScenarioPredicate::Operand {
                    operand: 1,
                    kind: Some(ScenarioOperandKind::Memory),
                    width_bits: None,
                }])
                .unwrap(),
            ScenarioCompatibility::Compatible
        );
        let contradictory = InstructionScenario {
            facts: vec![
                ScenarioFact::ExecutionMode(32),
                ScenarioFact::ExecutionMode(64),
            ],
        };
        assert!(matches!(
            contradictory.validate(),
            Err(ScenarioValidationError::ContradictoryFacts { .. })
        ));
    }

    #[test]
    fn macro_fusion_is_an_exact_ordered_pair_rule() {
        let mode = InstructionScenario {
            facts: vec![ScenarioFact::ExecutionMode(64)],
        };
        let rule = MacroFusionRule {
            microarchitecture: cpu(),
            first: FormPredicate::Exact(form(1)),
            second: FormPredicate::Exact(form(2)),
            second_condition: ConditionPredicate::Exact(Cond::Eq),
            restrictions: MacroFusionRestrictions {
                allowed_modes: vec![64],
                required_adjacency: true,
                fetch_boundary: Some(FetchBoundaryRestriction {
                    boundary_bytes: 16,
                    may_cross: false,
                }),
                ..MacroFusionRestrictions::default()
            },
            result: FusionEffect {
                fused_pair_pipeline_uops: counts(1, 1, 1),
                fused_pair_resources: vec![],
            },
            provenance: vec![],
        };
        let placement = FusionPlacement {
            adjacent: true,
            first_address: 0x1000,
            first_len: 3,
            second_len: 2,
        };
        assert!(rule.matches(
            cpu(),
            form(1),
            &mode,
            form(2),
            Some(Cond::Eq),
            &mode,
            placement
        ));
        assert!(!rule.matches(
            cpu(),
            form(1),
            &mode,
            form(2),
            Some(Cond::Ne),
            &mode,
            placement
        ));
        assert!(!rule.matches(
            cpu(),
            form(2),
            &mode,
            form(1),
            Some(Cond::Eq),
            &mode,
            placement
        ));
        assert!(!ConditionPredicate::Any.matches(None));
    }

    #[test]
    fn indexed_addressing_can_select_unlamination() {
        let indexed = ScenarioPredicate::Addressing(AddressingPredicate {
            operand: 1,
            has_base: None,
            has_index: Some(true),
            scale: None,
            displacement: None,
            rip_relative: None,
        });
        let rule = MicroFusionRule {
            microarchitecture: cpu(),
            form: FormPredicate::Exact(form(3)),
            kind: MicroFusionKind::LoadAndOperation,
            when: vec![],
            maximum_source_count: None,
            counts: PipelineDomainCounts {
                fused: counts(1, 1, 2),
                unfused: counts(2, 2, 2),
            },
            unlamination: vec![UnlaminationRule {
                when: vec![indexed],
                source_count_above: Some(2),
                resulting_unfused: counts(2, 2, 3),
                provenance: vec![],
            }],
            provenance: vec![],
        };
        let base_only = InstructionScenario {
            facts: vec![ScenarioFact::Addressing(AddressingScenario {
                operand: 1,
                has_base: true,
                has_index: false,
                scale: 1,
                displacement: DisplacementClass::None,
                rip_relative: false,
            })],
        };
        let indexed = InstructionScenario {
            facts: vec![ScenarioFact::Addressing(AddressingScenario {
                operand: 1,
                has_base: true,
                has_index: true,
                scale: 2,
                displacement: DisplacementClass::None,
                rip_relative: false,
            })],
        };
        assert!(matches!(
            rule.select(cpu(), form(3), &base_only, 3),
            Some(MicroFusionSelection::Fused(_))
        ));
        assert!(matches!(
            rule.select(cpu(), form(3), &indexed, 3),
            Some(MicroFusionSelection::Unlaminated(_))
        ));
    }

    #[test]
    fn semantic_entry_shape_and_canonical_wire_ignore_performance_data() {
        use crate::{CanonicalEncode, CanonicalEncoder, FlagBehavior, OpKind, Pattern, SemEntry};

        fn wire(entry: &SemEntry) -> Vec<u8> {
            let mut encoder = CanonicalEncoder::new(4096).unwrap();
            entry.encode_canonical(&mut encoder).unwrap();
            encoder.finish()
        }

        let entry = SemEntry::sem(
            "PERFORMANCE-SEPARATION-SENTINEL",
            Pattern::Nop,
            OpKind::None,
            FlagBehavior::None,
        );
        let before = wire(&entry);
        let canonical_sentinel = before.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        assert_eq!(canonical_sentinel, 16_465_396_109_692_326_030);
        let performance = InstructionPerformance {
            form: form(99),
            microarchitecture: cpu(),
            applicable_when: vec![],
            latency_edges: vec![],
            resources: vec![],
            pipeline_uops: PipelineUopCounts::default(),
            throughput: ThroughputCosts::default(),
            provenance: vec![],
            field_provenance: vec![],
        };
        assert!(performance.pipeline_uops.frontend_decoded.is_unknown());
        assert_eq!(before, wire(&entry));

        // This exhaustive destructure is a compile-time guard that SemEntry's
        // semantic surface did not acquire performance fields.
        let SemEntry {
            mnemonic,
            pattern,
            op,
            flags,
            atomic,
            carry_in,
            carry_preserved,
            narrow_bits,
            clobbers,
            fidelity,
            recompilation,
            program,
        } = entry;
        let _semantic_only = (
            mnemonic,
            pattern,
            op,
            flags,
            atomic,
            carry_in,
            carry_preserved,
            narrow_bits,
            clobbers,
            fidelity,
            recompilation,
            program,
        );
    }
}
