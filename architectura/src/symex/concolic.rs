//! Deterministic, observation-guided single-path execution contracts.

use std::fmt;

use architectura_core::{BitVecError, ExactBitVec};

use crate::symex::expr::{canonical_limbs, limbs_are_canonical};
use crate::symex::{ExecutionReport, ExprId, MAX_EXPR_BITS};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Canonical concrete value supplied by an external execution observation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ConcolicValue {
    bits: u16,
    limbs: Vec<u64>,
}

impl ConcolicValue {
    pub fn try_new(bits: u16, limbs: &[u64]) -> Result<Self, BitVecError> {
        validate_width(bits)?;
        Ok(Self {
            bits,
            limbs: canonical_limbs(limbs, bits),
        })
    }

    pub fn from_u64(bits: u16, value: u64) -> Result<Self, BitVecError> {
        Self::try_new(bits, &[value])
    }

    pub const fn bits(&self) -> u16 {
        self.bits
    }

    pub fn limbs(&self) -> &[u64] {
        &self.limbs
    }

    /// Convert to the shared scalar evaluator's bounded representation.
    pub fn to_exact(&self) -> Result<ExactBitVec, ConcolicValueError> {
        self.validate_canonical()?;
        ExactBitVec::new(self.bits, &self.limbs).map_err(ConcolicValueError::InvalidBitVector)
    }

    pub(crate) fn validate_canonical(&self) -> Result<(), ConcolicValueError> {
        validate_width(self.bits).map_err(ConcolicValueError::InvalidBitVector)?;
        if !limbs_are_canonical(&self.limbs, self.bits) {
            return Err(ConcolicValueError::NonCanonicalLimbs);
        }
        Ok(())
    }
}

fn validate_width(bits: u16) -> Result<(), BitVecError> {
    if !(1..=MAX_EXPR_BITS).contains(&bits) {
        return Err(BitVecError::InvalidWidth { bits });
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConcolicValueError {
    InvalidBitVector(BitVecError),
    NonCanonicalLimbs,
}

impl fmt::Display for ConcolicValueError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBitVector(error) => error.fmt(formatter),
            Self::NonCanonicalLimbs => {
                formatter.write_str("concolic value limbs are not canonical for its width")
            }
        }
    }
}

impl std::error::Error for ConcolicValueError {}

/// Kind expected at the next authored guidance boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ConcolicObservationKind {
    Branch,
    Switch,
    IndirectTarget,
    Load,
    Store,
    SuppressedLoad,
    SuppressedStore,
}

/// One caller-supplied observation, consumed strictly in authored execution
/// order. Ordinary memory observations are transcript entries, not an alias or
/// operating-system memory model.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ConcolicObservation {
    Branch {
        taken: bool,
    },
    Switch {
        selector: ConcolicValue,
    },
    IndirectTarget {
        target: ConcolicValue,
    },
    Load {
        address: ConcolicValue,
        value: ConcolicValue,
    },
    Store {
        address: ConcolicValue,
        value: ConcolicValue,
    },
    SuppressedLoad,
    SuppressedStore,
}

impl ConcolicObservation {
    pub const fn kind(&self) -> ConcolicObservationKind {
        match self {
            Self::Branch { .. } => ConcolicObservationKind::Branch,
            Self::Switch { .. } => ConcolicObservationKind::Switch,
            Self::IndirectTarget { .. } => ConcolicObservationKind::IndirectTarget,
            Self::Load { .. } => ConcolicObservationKind::Load,
            Self::Store { .. } => ConcolicObservationKind::Store,
            Self::SuppressedLoad => ConcolicObservationKind::SuppressedLoad,
            Self::SuppressedStore => ConcolicObservationKind::SuppressedStore,
        }
    }

    fn values(&self) -> impl Iterator<Item = &ConcolicValue> {
        let values: [Option<&ConcolicValue>; 2] = match self {
            Self::Switch { selector } => [Some(selector), None],
            Self::IndirectTarget { target } => [Some(target), None],
            Self::Load { address, value } | Self::Store { address, value } => {
                [Some(address), Some(value)]
            }
            Self::Branch { .. } | Self::SuppressedLoad | Self::SuppressedStore => [None, None],
        };
        values.into_iter().flatten()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ConcolicTrace {
    pub observations: Vec<ConcolicObservation>,
}

/// Independent admission limits for one guided request and its retained
/// decision diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ConcolicLimits {
    pub max_observations: usize,
    pub max_value_limbs: usize,
    pub max_consumed_decisions: usize,
    pub max_alternatives: usize,
}

impl ConcolicLimits {
    pub const STANDARD: Self = Self {
        max_observations: 100_000,
        max_value_limbs: 1_600_000,
        max_consumed_decisions: 100_000,
        max_alternatives: 100_000,
    };
}

impl Default for ConcolicLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConcolicResource {
    Observations,
    ValueLimbs,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConcolicInputError {
    LimitExceeded {
        resource: ConcolicResource,
        attempted: usize,
        limit: usize,
    },
    InvalidValue {
        observation: usize,
        kind: ConcolicObservationKind,
        source: ConcolicValueError,
    },
}

impl fmt::Display for ConcolicInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "concolic {resource:?} usage {attempted} exceeds limit {limit}"
            ),
            Self::InvalidValue {
                observation,
                kind,
                source,
            } => write!(
                formatter,
                "concolic observation {observation} ({kind:?}) has an invalid value: {source}"
            ),
        }
    }
}

impl std::error::Error for ConcolicInputError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidValue { source, .. } => Some(source),
            Self::LimitExceeded { .. } => None,
        }
    }
}

impl ConcolicTrace {
    pub fn validate(&self, limits: &ConcolicLimits) -> Result<(), ConcolicInputError> {
        if self.observations.len() > limits.max_observations {
            return Err(ConcolicInputError::LimitExceeded {
                resource: ConcolicResource::Observations,
                attempted: self.observations.len(),
                limit: limits.max_observations,
            });
        }
        let mut limbs = 0usize;
        for (index, observation) in self.observations.iter().enumerate() {
            for value in observation.values() {
                value
                    .validate_canonical()
                    .map_err(|source| ConcolicInputError::InvalidValue {
                        observation: index,
                        kind: observation.kind(),
                        source,
                    })?;
                limbs = limbs.saturating_add(value.limbs().len());
                if limbs > limits.max_value_limbs {
                    return Err(ConcolicInputError::LimitExceeded {
                        resource: ConcolicResource::ValueLimbs,
                        attempted: limbs,
                        limit: limits.max_value_limbs,
                    });
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ConcolicValueRole {
    Selector,
    Target,
    Address,
    Data,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ConcolicMismatchReason {
    WrongKind,
    Width {
        role: ConcolicValueRole,
        expected: u16,
        actual: u16,
    },
    Infeasible,
    SuppressionNotPermitted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ConcolicForkKind {
    ExceptionalRoute,
    UnsupportedControl,
}

/// Typed first boundary for an incomplete or inconsistent observation stream.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ConcolicBoundary {
    Missing {
        observation: usize,
        expected: ConcolicObservationKind,
    },
    Mismatch {
        observation: usize,
        expected: ConcolicObservationKind,
        actual: ConcolicObservationKind,
        reason: ConcolicMismatchReason,
    },
    Unused {
        observation: usize,
        remaining: usize,
    },
    UnsupportedFork {
        kind: ConcolicForkKind,
    },
}

/// Exact transcript entry retained after a caller observation is consumed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConsumedConcolicObservation {
    pub observation: usize,
    pub input: ConcolicObservation,
    pub constraints: Vec<ExprId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ConcolicAlternativeKind {
    Branch,
    Switch,
    IndirectTarget,
    ConditionalMemory,
}

/// Negation of one selected symbolic decision, suitable as a consumer's next
/// exploration seed. The expression remains program-relative.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConcolicAlternative {
    pub decision: usize,
    pub kind: ConcolicAlternativeKind,
    pub condition: ExprId,
}

/// One deterministic guided run. `path_condition` is copied from the sole
/// terminal path for direct consumer access; it is validated against that path
/// by the owned artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConcolicExecutionReport {
    pub execution: ExecutionReport,
    pub consumed: Vec<ConsumedConcolicObservation>,
    pub path_condition: Vec<ExprId>,
    pub alternatives: Vec<ConcolicAlternative>,
    pub next_observation: usize,
}

pub(crate) struct ConcolicRuntime<'a> {
    pub trace: &'a ConcolicTrace,
    pub limits: ConcolicLimits,
    pub cursor: usize,
    pub consumed: Vec<ConsumedConcolicObservation>,
    pub alternatives: Vec<ConcolicAlternative>,
}

impl<'a> ConcolicRuntime<'a> {
    pub fn new(trace: &'a ConcolicTrace, limits: ConcolicLimits) -> Self {
        Self {
            trace,
            limits,
            cursor: 0,
            consumed: Vec::new(),
            alternatives: Vec::new(),
        }
    }

    pub fn into_report(self, execution: ExecutionReport) -> ConcolicExecutionReport {
        let path_condition = execution
            .paths
            .first()
            .map(|path| path.constraints.clone())
            .unwrap_or_default();
        ConcolicExecutionReport {
            execution,
            consumed: self.consumed,
            path_condition,
            alternatives: self.alternatives,
            next_observation: self.cursor,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_and_trace_limits_are_canonical_and_independent() {
        let value = ConcolicValue::try_new(65, &[1, 1]).unwrap();
        assert_eq!(value.bits(), 65);
        assert_eq!(value.limbs(), &[1, 1]);
        let trace = ConcolicTrace {
            observations: vec![ConcolicObservation::IndirectTarget { target: value }],
        };
        trace.validate(&ConcolicLimits::default()).unwrap();
        assert!(matches!(
            trace.validate(&ConcolicLimits {
                max_observations: 0,
                ..ConcolicLimits::default()
            }),
            Err(ConcolicInputError::LimitExceeded {
                resource: ConcolicResource::Observations,
                ..
            })
        ));
        assert!(matches!(
            trace.validate(&ConcolicLimits {
                max_value_limbs: 1,
                ..ConcolicLimits::default()
            }),
            Err(ConcolicInputError::LimitExceeded {
                resource: ConcolicResource::ValueLimbs,
                ..
            })
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn hostile_noncanonical_value_is_rejected_after_deserialization() {
        let input = r#"{"observations":[{"indirect_target":{"target":{"bits":8,"limbs":[1,0]}}}]}"#;
        let trace: ConcolicTrace = serde_json::from_str(input).unwrap();
        assert!(matches!(
            trace.validate(&ConcolicLimits::default()),
            Err(ConcolicInputError::InvalidValue {
                source: ConcolicValueError::NonCanonicalLimbs,
                ..
            })
        ));
    }
}
