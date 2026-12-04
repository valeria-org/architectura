//! Stable, owned serialization for deterministic execution-result snapshots.
//!
//! Expression IDs deliberately remain references into the caller's symbolic
//! program. Exporting a self-contained expression DAG is a separate proof-
//! obligation contract; this artifact freezes path order, terminal outcomes,
//! output roots, and bounded diagnostics for reproducible semantic tests.

use std::fmt;

use crate::ir::{
    CallMemoryEffect, EdgeArguments, EventSite, ExceptionalEdge, ExceptionalMemoryState,
    MemoryMutation, MemoryMutationKind, ParentReg, RegisterState,
};
use architectura_core::{
    CanonicalEncode, CanonicalEncoder, CanonicalError, MemoryEventContract, RegisterId,
    CORE_CANONICAL_WIRE_REVISION,
};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::symex::{
    BudgetKind, ConcolicAlternativeKind, ConcolicBoundary, ConcolicExecutionReport,
    ConcolicForkKind, ConcolicInputError, ConcolicLimits, ConcolicMismatchReason,
    ConcolicObservation, ConcolicObservationKind, ConcolicResource, ConcolicTrace,
    ConcolicValueRole, ExceptionalOutcome, ExecutionReport, ExecutionStats, ExprId, PathExit,
    PathResult, PolicyDomain, PolicyError, SymbolicBlockId, SymbolicEventOutcome,
    SymbolicExecutionEvent, SymbolicMemoryOperation, SymbolicStateDelta, SymbolicTarget,
    TransactionEffect, UnsupportedReason,
};

pub const EXECUTION_REPORT_ARTIFACT_SCHEMA: &str = "archsem.symex-execution-report";
pub const EXECUTION_REPORT_ARTIFACT_VERSION: ExecutionReportArtifactVersion =
    ExecutionReportArtifactVersion { major: 1, minor: 3 };
pub const CONCOLIC_EXECUTION_ARTIFACT_SCHEMA: &str = "archsem.symex-concolic-execution";
pub const CONCOLIC_EXECUTION_ARTIFACT_VERSION: ConcolicExecutionArtifactVersion =
    ConcolicExecutionArtifactVersion { major: 1, minor: 0 };

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExecutionReportArtifactVersion {
    pub major: u16,
    pub minor: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ConcolicExecutionArtifactVersion {
    pub major: u16,
    pub minor: u16,
}

/// Admission limits for both trusted report projection and untrusted loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExecutionReportArtifactLimits {
    pub max_input_bytes: usize,
    pub max_paths: usize,
    pub max_constraints: usize,
    pub max_registers: usize,
    pub max_state_delta_registers: usize,
    pub max_exceptional_outcomes: usize,
    pub max_events: usize,
    pub max_block_visits: usize,
    pub max_canonical_bytes: usize,
}

impl ExecutionReportArtifactLimits {
    pub const STANDARD: Self = Self {
        max_input_bytes: 64 * 1024 * 1024,
        max_paths: 4_096,
        max_constraints: 1_000_000,
        max_registers: 1_000_000,
        max_state_delta_registers: 1_000_000,
        max_exceptional_outcomes: 1_000_000,
        max_events: 1_000_000,
        max_block_visits: 1_000_000,
        max_canonical_bytes: 64 * 1024 * 1024,
    };
}

impl Default for ExecutionReportArtifactLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// Independent admission limits for an owned guided-execution snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConcolicExecutionArtifactLimits {
    pub max_input_bytes: usize,
    pub max_consumed_observations: usize,
    pub max_value_limbs: usize,
    pub max_decision_constraints: usize,
    pub max_path_condition: usize,
    pub max_alternatives: usize,
    pub execution: ExecutionReportArtifactLimits,
}

impl ConcolicExecutionArtifactLimits {
    pub const STANDARD: Self = Self {
        max_input_bytes: 64 * 1024 * 1024,
        max_consumed_observations: 100_000,
        max_value_limbs: 1_600_000,
        max_decision_constraints: 1_000_000,
        max_path_condition: 1_000_000,
        max_alternatives: 100_000,
        execution: ExecutionReportArtifactLimits::STANDARD,
    };
}

impl Default for ConcolicExecutionArtifactLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionReportArtifact {
    pub schema: String,
    pub version: ExecutionReportArtifactVersion,
    pub core_canonical_wire_revision: u16,
    pub payload: OwnedExecutionReport,
}

/// Stable, owned projection of one deterministic guided run. Expression roots
/// remain references into the consumer's separately retained symbolic program.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConcolicExecutionArtifact {
    pub schema: String,
    pub version: ConcolicExecutionArtifactVersion,
    pub core_canonical_wire_revision: u16,
    pub payload: OwnedConcolicExecutionReport,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedConcolicExecutionReport {
    pub execution: OwnedExecutionReport,
    pub consumed: Vec<OwnedConsumedConcolicObservation>,
    pub path_condition: Vec<u32>,
    pub alternatives: Vec<OwnedConcolicAlternative>,
    pub next_observation: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedConsumedConcolicObservation {
    pub observation: usize,
    pub input: ConcolicObservation,
    pub constraints: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedConcolicAlternative {
    pub decision: usize,
    pub kind: ConcolicAlternativeKind,
    pub condition: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedExecutionReport {
    pub paths: Vec<OwnedPathResult>,
    pub stats: OwnedExecutionStats,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedPathResult {
    pub ordinal: u64,
    pub exit: OwnedExit,
    pub constraints: Vec<u32>,
    pub registers: Vec<OwnedRegisterValue>,
    #[serde(default)]
    pub state_delta: OwnedStateDelta,
    pub exceptional: Vec<OwnedExceptionalOutcome>,
    #[serde(default)]
    pub events: Vec<OwnedExecutionEvent>,
    pub steps: usize,
    pub memory_events: usize,
    pub memory_bytes: usize,
    pub block_visits: Vec<OwnedBlockVisit>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct OwnedRegisterValue {
    pub id: RegisterId,
    pub bits: u16,
    pub expression: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OwnedStateDelta {
    Complete {
        registers: Vec<OwnedRegisterDelta>,
    },
    #[default]
    Unavailable,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct OwnedRegisterDelta {
    pub id: RegisterId,
    pub bits: u16,
    pub before: Option<u32>,
    pub after: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OwnedSymbolicBlockId {
    Prologue,
    Block(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct OwnedBlockVisit {
    pub block: OwnedSymbolicBlockId,
    pub visits: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedExceptionalOutcome {
    /// Core-canonical encoding of the exact edge and visibility relation.
    pub canonical: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedExecutionEvent {
    pub kind: OwnedExecutionEventKind,
    /// Schema-owned canonical encoding of the exact contract, term references,
    /// policy outcome, and architectural visibility classification.
    pub canonical: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OwnedExecutionEventKind {
    Load,
    Store,
    WriteProbe,
    AtomicRmw,
    AtomicCmpxchg,
    LoadExclusive,
    StoreExclusive,
    Fence,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedExit {
    pub kind: OwnedExitKind,
    /// Schema-owned canonical encoding of the complete variant payload.
    pub canonical: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OwnedExitKind {
    Return,
    Trap,
    Fault,
    Stop,
    External,
    Call,
    Unreachable,
    Unsupported,
    BudgetExceeded,
    PolicyError,
    ConcolicBoundary,
    ExpressionError,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedExecutionStats {
    pub steps: usize,
    pub block_visits: usize,
    pub memory_events: usize,
    pub memory_bytes: usize,
    pub paths_created: usize,
    pub paths_completed: usize,
    pub paths_pruned: usize,
    pub forks: usize,
    pub budget_exits: usize,
    pub unsupported_exits: usize,
    pub error_exits: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArtifactResource {
    InputBytes,
    Paths,
    Constraints,
    Registers,
    StateDeltaRegisters,
    ExceptionalOutcomes,
    Events,
    BlockVisits,
    CanonicalBytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArtifactFormat {
    Json,
    Ron,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum ExecutionReportArtifactError {
    LimitExceeded {
        resource: ArtifactResource,
        attempted: usize,
        limit: usize,
    },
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
    InvalidPathOrdinal {
        index: usize,
        ordinal: u64,
    },
    NonCanonicalOrdering {
        path: usize,
        collection: &'static str,
    },
    InvalidStateDelta {
        path: usize,
        reason: &'static str,
    },
    EmptyCanonicalValue {
        path: usize,
        collection: &'static str,
    },
    InvalidCanonicalDiscriminator {
        path: usize,
        collection: &'static str,
    },
    InconsistentStatistics {
        field: &'static str,
    },
    Syntax {
        format: ArtifactFormat,
        message: String,
    },
    Canonical(CanonicalError),
}

impl fmt::Display for ExecutionReportArtifactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "symex report {resource:?} usage {attempted} exceeds limit {limit}"
            ),
            Self::WrongSchema { found } => write!(
                formatter,
                "symex report uses schema {found:?}; expected {EXECUTION_REPORT_ARTIFACT_SCHEMA:?}"
            ),
            Self::IncompatibleMajor { found, supported } => write!(
                formatter,
                "symex report major version {found} is incompatible with supported major {supported}"
            ),
            Self::UnsupportedMinor { found, supported } => write!(
                formatter,
                "symex report minor version {found} is newer than supported minor {supported}"
            ),
            Self::WrongCoreCanonicalWireRevision { found, supported } => write!(
                formatter,
                "symex report uses core canonical wire revision {found}; supported revision is {supported}"
            ),
            Self::InvalidPathOrdinal { index, ordinal } => write!(
                formatter,
                "symex report path {index} carries non-canonical ordinal {ordinal}"
            ),
            Self::NonCanonicalOrdering { path, collection } => write!(
                formatter,
                "symex report path {path} has non-canonical {collection} ordering"
            ),
            Self::InvalidStateDelta { path, reason } => write!(
                formatter,
                "symex report path {path} has invalid state delta: {reason}"
            ),
            Self::EmptyCanonicalValue { path, collection } => write!(
                formatter,
                "symex report path {path} contains an empty canonical {collection} value"
            ),
            Self::InvalidCanonicalDiscriminator { path, collection } => write!(
                formatter,
                "symex report path {path} has a canonical {collection} payload that disagrees with its discriminator"
            ),
            Self::InconsistentStatistics { field } => write!(
                formatter,
                "symex report aggregate statistic {field} disagrees with its admitted paths"
            ),
            Self::Syntax { format, message } => {
                write!(formatter, "invalid {format:?} symex report: {message}")
            }
            Self::Canonical(error) => write!(formatter, "canonical result encoding failed: {error}"),
        }
    }
}

impl std::error::Error for ExecutionReportArtifactError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Canonical(error) => Some(error),
            _ => None,
        }
    }
}

impl From<CanonicalError> for ExecutionReportArtifactError {
    fn from(error: CanonicalError) -> Self {
        Self::Canonical(error)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConcolicArtifactResource {
    InputBytes,
    ConsumedObservations,
    ValueLimbs,
    DecisionConstraints,
    PathCondition,
    Alternatives,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum ConcolicExecutionArtifactError {
    LimitExceeded {
        resource: ConcolicArtifactResource,
        attempted: usize,
        limit: usize,
    },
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
    InvalidExecutionPathCount {
        paths: usize,
    },
    InvalidObservationOrder {
        decision: usize,
        observation: usize,
    },
    InvalidNextObservation {
        found: usize,
        expected: usize,
    },
    PathConditionMismatch,
    InvalidAlternativeDecision {
        alternative: usize,
        decision: usize,
        consumed: usize,
    },
    NonCanonicalAlternativeOrdering {
        alternative: usize,
    },
    AlternativeKindMismatch {
        alternative: usize,
        decision: usize,
        observation: ConcolicObservationKind,
        kind: ConcolicAlternativeKind,
    },
    InvalidObservation(ConcolicInputError),
    Execution(ExecutionReportArtifactError),
    Syntax {
        format: ArtifactFormat,
        message: String,
    },
}

impl fmt::Display for ConcolicExecutionArtifactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "concolic artifact {resource:?} usage {attempted} exceeds limit {limit}"
            ),
            Self::WrongSchema { found } => write!(
                formatter,
                "concolic artifact uses schema {found:?}; expected {CONCOLIC_EXECUTION_ARTIFACT_SCHEMA:?}"
            ),
            Self::IncompatibleMajor { found, supported } => write!(
                formatter,
                "concolic artifact major version {found} is incompatible with supported major {supported}"
            ),
            Self::UnsupportedMinor { found, supported } => write!(
                formatter,
                "concolic artifact minor version {found} is newer than supported minor {supported}"
            ),
            Self::WrongCoreCanonicalWireRevision { found, supported } => write!(
                formatter,
                "concolic artifact uses core canonical wire revision {found}; supported revision is {supported}"
            ),
            Self::InvalidExecutionPathCount { paths } => write!(
                formatter,
                "concolic artifact must contain exactly one execution path, found {paths}"
            ),
            Self::InvalidObservationOrder {
                decision,
                observation,
            } => write!(
                formatter,
                "concolic decision {decision} carries non-canonical observation index {observation}"
            ),
            Self::InvalidNextObservation { found, expected } => write!(
                formatter,
                "concolic next-observation cursor is {found}; expected {expected}"
            ),
            Self::PathConditionMismatch => formatter.write_str(
                "concolic path condition does not match the sole execution path constraints",
            ),
            Self::InvalidAlternativeDecision {
                alternative,
                decision,
                consumed,
            } => write!(
                formatter,
                "concolic alternative {alternative} references decision {decision}, but only {consumed} decisions were consumed"
            ),
            Self::NonCanonicalAlternativeOrdering { alternative } => write!(
                formatter,
                "concolic alternative {alternative} is not strictly ordered by decision"
            ),
            Self::AlternativeKindMismatch {
                alternative,
                decision,
                observation,
                kind,
            } => write!(
                formatter,
                "concolic alternative {alternative} ({kind:?}) is incompatible with decision {decision} ({observation:?})"
            ),
            Self::InvalidObservation(error) => error.fmt(formatter),
            Self::Execution(error) => error.fmt(formatter),
            Self::Syntax { format, message } => {
                write!(formatter, "invalid {format:?} concolic artifact: {message}")
            }
        }
    }
}

impl std::error::Error for ConcolicExecutionArtifactError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidObservation(error) => Some(error),
            Self::Execution(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ExecutionReportArtifactError> for ConcolicExecutionArtifactError {
    fn from(error: ExecutionReportArtifactError) -> Self {
        Self::Execution(error)
    }
}

#[derive(Default)]
struct Usage {
    constraints: usize,
    registers: usize,
    state_delta_registers: usize,
    exceptional: usize,
    events: usize,
    block_visits: usize,
    canonical_bytes: usize,
}

impl ExecutionReportArtifact {
    pub fn from_report(
        report: &ExecutionReport,
        limits: &ExecutionReportArtifactLimits,
    ) -> Result<Self, ExecutionReportArtifactError> {
        check(
            ArtifactResource::Paths,
            report.paths.len(),
            limits.max_paths,
        )?;
        let mut usage = Usage::default();
        let paths = report
            .paths
            .iter()
            .map(|path| owned_path(path, &mut usage, limits))
            .collect::<Result<Vec<_>, _>>()?;
        let artifact = Self {
            schema: EXECUTION_REPORT_ARTIFACT_SCHEMA.to_owned(),
            version: EXECUTION_REPORT_ARTIFACT_VERSION,
            core_canonical_wire_revision: CORE_CANONICAL_WIRE_REVISION,
            payload: OwnedExecutionReport {
                paths,
                stats: report.stats.into(),
            },
        };
        artifact.validate(limits)?;
        Ok(artifact)
    }

    pub fn validate(
        &self,
        limits: &ExecutionReportArtifactLimits,
    ) -> Result<(), ExecutionReportArtifactError> {
        validate_header(self)?;
        check(
            ArtifactResource::Paths,
            self.payload.paths.len(),
            limits.max_paths,
        )?;
        let mut usage = Usage::default();
        let mut aggregate_steps = 0usize;
        let mut aggregate_block_visits = 0usize;
        let mut aggregate_memory_events = 0usize;
        let mut aggregate_memory_bytes = 0usize;
        let mut budget_exits = 0usize;
        let mut unsupported_exits = 0usize;
        let mut error_exits = 0usize;
        for (index, path) in self.payload.paths.iter().enumerate() {
            if path.ordinal != index as u64 {
                return Err(ExecutionReportArtifactError::InvalidPathOrdinal {
                    index,
                    ordinal: path.ordinal,
                });
            }
            if path.exit.canonical.is_empty() {
                return Err(ExecutionReportArtifactError::EmptyCanonicalValue {
                    path: index,
                    collection: "exit",
                });
            }
            if canonical_tag(&path.exit.canonical, 0).map(|(tag, _)| tag)
                != Some(exit_kind_tag(path.exit.kind))
            {
                return Err(
                    ExecutionReportArtifactError::InvalidCanonicalDiscriminator {
                        path: index,
                        collection: "exit",
                    },
                );
            }
            add_usage(
                &mut usage.canonical_bytes,
                path.exit.canonical.len(),
                ArtifactResource::CanonicalBytes,
                limits.max_canonical_bytes,
            )?;
            add_usage(
                &mut usage.constraints,
                path.constraints.len(),
                ArtifactResource::Constraints,
                limits.max_constraints,
            )?;
            add_usage(
                &mut usage.registers,
                path.registers.len(),
                ArtifactResource::Registers,
                limits.max_registers,
            )?;
            if !registers_strictly_sorted(&path.registers) {
                return Err(ExecutionReportArtifactError::NonCanonicalOrdering {
                    path: index,
                    collection: "registers",
                });
            }
            let delta_registers: &[OwnedRegisterDelta] = match &path.state_delta {
                OwnedStateDelta::Complete { registers } => registers,
                OwnedStateDelta::Unavailable => &[],
            };
            add_usage(
                &mut usage.state_delta_registers,
                delta_registers.len(),
                ArtifactResource::StateDeltaRegisters,
                limits.max_state_delta_registers,
            )?;
            if !delta_registers_strictly_sorted(delta_registers) {
                return Err(ExecutionReportArtifactError::NonCanonicalOrdering {
                    path: index,
                    collection: "state delta registers",
                });
            }
            for delta in delta_registers {
                if delta.before == delta.after {
                    return Err(ExecutionReportArtifactError::InvalidStateDelta {
                        path: index,
                        reason: "unchanged register retained in delta",
                    });
                }
                let terminal = path
                    .registers
                    .iter()
                    .find(|register| register.id == delta.id && register.bits == delta.bits);
                match (delta.after, terminal) {
                    (Some(after), Some(register)) if register.expression == after => {}
                    (None, None) => {}
                    _ => {
                        return Err(ExecutionReportArtifactError::InvalidStateDelta {
                            path: index,
                            reason: "delta after-value disagrees with full terminal state",
                        });
                    }
                }
            }
            add_usage(
                &mut usage.exceptional,
                path.exceptional.len(),
                ArtifactResource::ExceptionalOutcomes,
                limits.max_exceptional_outcomes,
            )?;
            for outcome in &path.exceptional {
                if outcome.canonical.is_empty() {
                    return Err(ExecutionReportArtifactError::EmptyCanonicalValue {
                        path: index,
                        collection: "exceptional outcome",
                    });
                }
                add_usage(
                    &mut usage.canonical_bytes,
                    outcome.canonical.len(),
                    ArtifactResource::CanonicalBytes,
                    limits.max_canonical_bytes,
                )?;
            }
            add_usage(
                &mut usage.events,
                path.events.len(),
                ArtifactResource::Events,
                limits.max_events,
            )?;
            for event in &path.events {
                if event.canonical.is_empty() {
                    return Err(ExecutionReportArtifactError::EmptyCanonicalValue {
                        path: index,
                        collection: "execution event",
                    });
                }
                if !event_discriminator_matches(event) {
                    return Err(
                        ExecutionReportArtifactError::InvalidCanonicalDiscriminator {
                            path: index,
                            collection: "execution event",
                        },
                    );
                }
                add_usage(
                    &mut usage.canonical_bytes,
                    event.canonical.len(),
                    ArtifactResource::CanonicalBytes,
                    limits.max_canonical_bytes,
                )?;
            }
            add_usage(
                &mut usage.block_visits,
                path.block_visits.len(),
                ArtifactResource::BlockVisits,
                limits.max_block_visits,
            )?;
            if !block_visits_strictly_sorted(&path.block_visits) {
                return Err(ExecutionReportArtifactError::NonCanonicalOrdering {
                    path: index,
                    collection: "block visits",
                });
            }
            aggregate_steps = aggregate_steps.saturating_add(path.steps);
            aggregate_block_visits = aggregate_block_visits.saturating_add(
                path.block_visits
                    .iter()
                    .fold(0usize, |total, visit| total.saturating_add(visit.visits)),
            );
            aggregate_memory_events = aggregate_memory_events.saturating_add(path.memory_events);
            aggregate_memory_bytes = aggregate_memory_bytes.saturating_add(path.memory_bytes);
            match path.exit.kind {
                OwnedExitKind::BudgetExceeded => budget_exits = budget_exits.saturating_add(1),
                OwnedExitKind::Unsupported => {
                    unsupported_exits = unsupported_exits.saturating_add(1)
                }
                OwnedExitKind::PolicyError | OwnedExitKind::ExpressionError => {
                    error_exits = error_exits.saturating_add(1)
                }
                _ => {}
            }
        }
        let stats = &self.payload.stats;
        for (field, actual, expected) in [
            ("steps", stats.steps, aggregate_steps),
            ("block_visits", stats.block_visits, aggregate_block_visits),
            (
                "memory_events",
                stats.memory_events,
                aggregate_memory_events,
            ),
            ("memory_bytes", stats.memory_bytes, aggregate_memory_bytes),
            (
                "paths_completed",
                stats.paths_completed,
                self.payload.paths.len(),
            ),
            ("budget_exits", stats.budget_exits, budget_exits),
            (
                "unsupported_exits",
                stats.unsupported_exits,
                unsupported_exits,
            ),
            ("error_exits", stats.error_exits, error_exits),
        ] {
            if actual != expected {
                return Err(ExecutionReportArtifactError::InconsistentStatistics { field });
            }
        }
        if stats.paths_created != stats.paths_completed.saturating_add(stats.paths_pruned)
            || stats.forks != stats.paths_created.saturating_sub(1)
        {
            return Err(ExecutionReportArtifactError::InconsistentStatistics {
                field: "path lifecycle",
            });
        }
        Ok(())
    }

    pub fn to_json(
        &self,
        limits: &ExecutionReportArtifactLimits,
    ) -> Result<String, ExecutionReportArtifactError> {
        self.validate(limits)?;
        let output =
            serde_json::to_string(self).map_err(|error| syntax(ArtifactFormat::Json, error))?;
        check(
            ArtifactResource::InputBytes,
            output.len(),
            limits.max_input_bytes,
        )?;
        Ok(output)
    }

    pub fn to_ron(
        &self,
        limits: &ExecutionReportArtifactLimits,
    ) -> Result<String, ExecutionReportArtifactError> {
        self.validate(limits)?;
        let output = ron::to_string(self).map_err(|error| syntax(ArtifactFormat::Ron, error))?;
        check(
            ArtifactResource::InputBytes,
            output.len(),
            limits.max_input_bytes,
        )?;
        Ok(output)
    }

    pub fn load_json(
        input: &str,
        limits: &ExecutionReportArtifactLimits,
    ) -> Result<Self, ExecutionReportArtifactError> {
        load(input, ArtifactFormat::Json, limits)
    }

    pub fn load_ron(
        input: &str,
        limits: &ExecutionReportArtifactLimits,
    ) -> Result<Self, ExecutionReportArtifactError> {
        load(input, ArtifactFormat::Ron, limits)
    }
}

impl ConcolicExecutionArtifact {
    pub fn from_report(
        report: &ConcolicExecutionReport,
        limits: &ConcolicExecutionArtifactLimits,
    ) -> Result<Self, ConcolicExecutionArtifactError> {
        check_concolic(
            ConcolicArtifactResource::ConsumedObservations,
            report.consumed.len(),
            limits.max_consumed_observations,
        )?;
        check_concolic(
            ConcolicArtifactResource::PathCondition,
            report.path_condition.len(),
            limits.max_path_condition,
        )?;
        check_concolic(
            ConcolicArtifactResource::Alternatives,
            report.alternatives.len(),
            limits.max_alternatives,
        )?;
        let mut decision_constraints = 0usize;
        let consumed = report
            .consumed
            .iter()
            .map(|decision| {
                add_concolic_usage(
                    &mut decision_constraints,
                    decision.constraints.len(),
                    ConcolicArtifactResource::DecisionConstraints,
                    limits.max_decision_constraints,
                )?;
                Ok(OwnedConsumedConcolicObservation {
                    observation: decision.observation,
                    input: decision.input.clone(),
                    constraints: decision.constraints.iter().map(|root| root.0).collect(),
                })
            })
            .collect::<Result<Vec<_>, ConcolicExecutionArtifactError>>()?;
        let execution = ExecutionReportArtifact::from_report(&report.execution, &limits.execution)?;
        let artifact = Self {
            schema: CONCOLIC_EXECUTION_ARTIFACT_SCHEMA.to_owned(),
            version: CONCOLIC_EXECUTION_ARTIFACT_VERSION,
            core_canonical_wire_revision: CORE_CANONICAL_WIRE_REVISION,
            payload: OwnedConcolicExecutionReport {
                execution: execution.payload,
                consumed,
                path_condition: report.path_condition.iter().map(|root| root.0).collect(),
                alternatives: report
                    .alternatives
                    .iter()
                    .map(|alternative| OwnedConcolicAlternative {
                        decision: alternative.decision,
                        kind: alternative.kind,
                        condition: alternative.condition.0,
                    })
                    .collect(),
                next_observation: report.next_observation,
            },
        };
        artifact.validate(limits)?;
        Ok(artifact)
    }

    pub fn validate(
        &self,
        limits: &ConcolicExecutionArtifactLimits,
    ) -> Result<(), ConcolicExecutionArtifactError> {
        validate_concolic_header(self)?;
        let execution = ExecutionReportArtifact {
            schema: EXECUTION_REPORT_ARTIFACT_SCHEMA.to_owned(),
            version: EXECUTION_REPORT_ARTIFACT_VERSION,
            core_canonical_wire_revision: self.core_canonical_wire_revision,
            payload: self.payload.execution.clone(),
        };
        execution.validate(&limits.execution)?;
        if self.payload.execution.paths.len() != 1 {
            return Err(ConcolicExecutionArtifactError::InvalidExecutionPathCount {
                paths: self.payload.execution.paths.len(),
            });
        }
        check_concolic(
            ConcolicArtifactResource::ConsumedObservations,
            self.payload.consumed.len(),
            limits.max_consumed_observations,
        )?;
        check_concolic(
            ConcolicArtifactResource::PathCondition,
            self.payload.path_condition.len(),
            limits.max_path_condition,
        )?;
        check_concolic(
            ConcolicArtifactResource::Alternatives,
            self.payload.alternatives.len(),
            limits.max_alternatives,
        )?;
        if self.payload.next_observation != self.payload.consumed.len() {
            return Err(ConcolicExecutionArtifactError::InvalidNextObservation {
                found: self.payload.next_observation,
                expected: self.payload.consumed.len(),
            });
        }
        if self.payload.path_condition != self.payload.execution.paths[0].constraints {
            return Err(ConcolicExecutionArtifactError::PathConditionMismatch);
        }

        let mut decision_constraints = 0usize;
        for (decision, observation) in self.payload.consumed.iter().enumerate() {
            if observation.observation != decision {
                return Err(ConcolicExecutionArtifactError::InvalidObservationOrder {
                    decision,
                    observation: observation.observation,
                });
            }
            add_concolic_usage(
                &mut decision_constraints,
                observation.constraints.len(),
                ConcolicArtifactResource::DecisionConstraints,
                limits.max_decision_constraints,
            )?;
        }
        let trace = ConcolicTrace {
            observations: self
                .payload
                .consumed
                .iter()
                .map(|decision| decision.input.clone())
                .collect(),
        };
        trace
            .validate(&ConcolicLimits {
                max_observations: limits.max_consumed_observations,
                max_value_limbs: limits.max_value_limbs,
                max_consumed_decisions: usize::MAX,
                max_alternatives: usize::MAX,
            })
            .map_err(|error| match error {
                ConcolicInputError::LimitExceeded {
                    resource: ConcolicResource::ValueLimbs,
                    attempted,
                    limit,
                } => ConcolicExecutionArtifactError::LimitExceeded {
                    resource: ConcolicArtifactResource::ValueLimbs,
                    attempted,
                    limit,
                },
                error => ConcolicExecutionArtifactError::InvalidObservation(error),
            })?;

        for (index, alternative) in self.payload.alternatives.iter().enumerate() {
            if alternative.decision >= self.payload.consumed.len() {
                return Err(ConcolicExecutionArtifactError::InvalidAlternativeDecision {
                    alternative: index,
                    decision: alternative.decision,
                    consumed: self.payload.consumed.len(),
                });
            }
            if index > 0 && self.payload.alternatives[index - 1].decision >= alternative.decision {
                return Err(
                    ConcolicExecutionArtifactError::NonCanonicalAlternativeOrdering {
                        alternative: index,
                    },
                );
            }
            let observation = self.payload.consumed[alternative.decision].input.kind();
            if !alternative_matches(observation, alternative.kind) {
                return Err(ConcolicExecutionArtifactError::AlternativeKindMismatch {
                    alternative: index,
                    decision: alternative.decision,
                    observation,
                    kind: alternative.kind,
                });
            }
        }
        Ok(())
    }

    pub fn to_json(
        &self,
        limits: &ConcolicExecutionArtifactLimits,
    ) -> Result<String, ConcolicExecutionArtifactError> {
        self.validate(limits)?;
        let output = serde_json::to_string(self)
            .map_err(|error| concolic_syntax(ArtifactFormat::Json, error))?;
        check_concolic(
            ConcolicArtifactResource::InputBytes,
            output.len(),
            limits.max_input_bytes,
        )?;
        Ok(output)
    }

    pub fn to_ron(
        &self,
        limits: &ConcolicExecutionArtifactLimits,
    ) -> Result<String, ConcolicExecutionArtifactError> {
        self.validate(limits)?;
        let output =
            ron::to_string(self).map_err(|error| concolic_syntax(ArtifactFormat::Ron, error))?;
        check_concolic(
            ConcolicArtifactResource::InputBytes,
            output.len(),
            limits.max_input_bytes,
        )?;
        Ok(output)
    }

    pub fn load_json(
        input: &str,
        limits: &ConcolicExecutionArtifactLimits,
    ) -> Result<Self, ConcolicExecutionArtifactError> {
        load_concolic(input, ArtifactFormat::Json, limits)
    }

    pub fn load_ron(
        input: &str,
        limits: &ConcolicExecutionArtifactLimits,
    ) -> Result<Self, ConcolicExecutionArtifactError> {
        load_concolic(input, ArtifactFormat::Ron, limits)
    }
}

impl From<ExecutionStats> for OwnedExecutionStats {
    fn from(stats: ExecutionStats) -> Self {
        Self {
            steps: stats.steps,
            block_visits: stats.block_visits,
            memory_events: stats.memory_events,
            memory_bytes: stats.memory_bytes,
            paths_created: stats.paths_created,
            paths_completed: stats.paths_completed,
            paths_pruned: stats.paths_pruned,
            forks: stats.forks,
            budget_exits: stats.budget_exits,
            unsupported_exits: stats.unsupported_exits,
            error_exits: stats.error_exits,
        }
    }
}

fn canonical_tag(bytes: &[u8], offset: usize) -> Option<(&str, usize)> {
    let length_bytes: [u8; 8] = bytes.get(offset..offset.checked_add(8)?)?.try_into().ok()?;
    let length = usize::try_from(u64::from_le_bytes(length_bytes)).ok()?;
    let start = offset.checked_add(8)?;
    let end = start.checked_add(length)?;
    Some((std::str::from_utf8(bytes.get(start..end)?).ok()?, end))
}

const fn exit_kind_tag(kind: OwnedExitKind) -> &'static str {
    match kind {
        OwnedExitKind::Return => "return",
        OwnedExitKind::Trap => "trap",
        OwnedExitKind::Fault => "fault",
        OwnedExitKind::Stop => "stop",
        OwnedExitKind::External => "external",
        OwnedExitKind::Call => "call",
        OwnedExitKind::Unreachable => "unreachable",
        OwnedExitKind::Unsupported => "unsupported",
        OwnedExitKind::BudgetExceeded => "budget-exceeded",
        OwnedExitKind::PolicyError => "policy-error",
        OwnedExitKind::ConcolicBoundary => "concolic-boundary",
        OwnedExitKind::ExpressionError => "expression-error",
    }
}

fn event_discriminator_matches(event: &OwnedExecutionEvent) -> bool {
    let Some((outer, offset)) = canonical_tag(&event.canonical, 0) else {
        return false;
    };
    match event.kind {
        OwnedExecutionEventKind::Fence => outer == "fence",
        kind => {
            let Some((operation, _)) = canonical_tag(&event.canonical, offset) else {
                return false;
            };
            outer == "memory"
                && operation
                    == match kind {
                        OwnedExecutionEventKind::Load => "load",
                        OwnedExecutionEventKind::Store => "store",
                        OwnedExecutionEventKind::WriteProbe => "write-probe",
                        OwnedExecutionEventKind::AtomicRmw => "atomic-rmw",
                        OwnedExecutionEventKind::AtomicCmpxchg => "atomic-cmpxchg",
                        OwnedExecutionEventKind::LoadExclusive => "load-exclusive",
                        OwnedExecutionEventKind::StoreExclusive => "store-exclusive",
                        OwnedExecutionEventKind::Fence => return false,
                    }
        }
    }
}

fn owned_path(
    path: &PathResult,
    usage: &mut Usage,
    limits: &ExecutionReportArtifactLimits,
) -> Result<OwnedPathResult, ExecutionReportArtifactError> {
    add_usage(
        &mut usage.constraints,
        path.constraints.len(),
        ArtifactResource::Constraints,
        limits.max_constraints,
    )?;
    add_usage(
        &mut usage.registers,
        path.registers.len(),
        ArtifactResource::Registers,
        limits.max_registers,
    )?;
    let delta_len = match &path.state_delta {
        SymbolicStateDelta::Complete { registers } => registers.len(),
        SymbolicStateDelta::Unavailable => 0,
    };
    add_usage(
        &mut usage.state_delta_registers,
        delta_len,
        ArtifactResource::StateDeltaRegisters,
        limits.max_state_delta_registers,
    )?;
    add_usage(
        &mut usage.exceptional,
        path.exceptional.len(),
        ArtifactResource::ExceptionalOutcomes,
        limits.max_exceptional_outcomes,
    )?;
    add_usage(
        &mut usage.events,
        path.events.len(),
        ArtifactResource::Events,
        limits.max_events,
    )?;
    add_usage(
        &mut usage.block_visits,
        path.block_visits.len(),
        ArtifactResource::BlockVisits,
        limits.max_block_visits,
    )?;

    let exit = OwnedExit {
        kind: exit_kind(&path.exit),
        canonical: encode_value(usage, limits, |encoder| encode_exit(encoder, &path.exit))?,
    };
    let exceptional = path
        .exceptional
        .iter()
        .map(|outcome| {
            Ok(OwnedExceptionalOutcome {
                canonical: encode_value(usage, limits, |encoder| {
                    encode_exceptional_outcome(encoder, outcome)
                })?,
            })
        })
        .collect::<Result<Vec<_>, ExecutionReportArtifactError>>()?;
    let events = path
        .events
        .iter()
        .map(|event| {
            Ok(OwnedExecutionEvent {
                kind: owned_event_kind(event),
                canonical: encode_value(usage, limits, |encoder| {
                    encode_execution_event(encoder, event)
                })?,
            })
        })
        .collect::<Result<Vec<_>, ExecutionReportArtifactError>>()?;
    Ok(OwnedPathResult {
        ordinal: path.ordinal,
        exit,
        constraints: path.constraints.iter().map(|id| id.0).collect(),
        registers: path
            .registers
            .iter()
            .map(|(register, expression)| OwnedRegisterValue {
                id: register.id,
                bits: register.bits,
                expression: expression.0,
            })
            .collect(),
        state_delta: match &path.state_delta {
            SymbolicStateDelta::Complete { registers } => OwnedStateDelta::Complete {
                registers: registers
                    .iter()
                    .map(|(register, delta)| OwnedRegisterDelta {
                        id: register.id,
                        bits: register.bits,
                        before: delta.before.map(|expression| expression.0),
                        after: delta.after.map(|expression| expression.0),
                    })
                    .collect(),
            },
            SymbolicStateDelta::Unavailable => OwnedStateDelta::Unavailable,
        },
        exceptional,
        events,
        steps: path.steps,
        memory_events: path.memory_events,
        memory_bytes: path.memory_bytes,
        block_visits: path
            .block_visits
            .iter()
            .map(|(block, visits)| OwnedBlockVisit {
                block: (*block).into(),
                visits: *visits,
            })
            .collect(),
    })
}

impl From<SymbolicBlockId> for OwnedSymbolicBlockId {
    fn from(block: SymbolicBlockId) -> Self {
        match block {
            SymbolicBlockId::Prologue => Self::Prologue,
            SymbolicBlockId::Block(block) => Self::Block(block.0),
        }
    }
}

fn encode_value(
    usage: &mut Usage,
    limits: &ExecutionReportArtifactLimits,
    encode: impl FnOnce(&mut CanonicalEncoder) -> Result<(), CanonicalError>,
) -> Result<Vec<u8>, ExecutionReportArtifactError> {
    if limits.max_canonical_bytes == 0 {
        return Err(ExecutionReportArtifactError::LimitExceeded {
            resource: ArtifactResource::CanonicalBytes,
            attempted: 1,
            limit: 0,
        });
    }
    let remaining = limits
        .max_canonical_bytes
        .saturating_sub(usage.canonical_bytes);
    if remaining == 0 {
        return Err(ExecutionReportArtifactError::LimitExceeded {
            resource: ArtifactResource::CanonicalBytes,
            attempted: usage.canonical_bytes.saturating_add(1),
            limit: limits.max_canonical_bytes,
        });
    }
    let mut encoder = CanonicalEncoder::new(remaining)?;
    if let Err(error) = encode(&mut encoder) {
        return match error {
            CanonicalError::LimitExceeded { attempted, .. } => {
                Err(ExecutionReportArtifactError::LimitExceeded {
                    resource: ArtifactResource::CanonicalBytes,
                    attempted: usage.canonical_bytes.saturating_add(attempted),
                    limit: limits.max_canonical_bytes,
                })
            }
            error => Err(ExecutionReportArtifactError::Canonical(error)),
        };
    }
    let bytes = encoder.finish();
    add_usage(
        &mut usage.canonical_bytes,
        bytes.len(),
        ArtifactResource::CanonicalBytes,
        limits.max_canonical_bytes,
    )?;
    Ok(bytes)
}

fn exit_kind(exit: &PathExit) -> OwnedExitKind {
    match exit {
        PathExit::Return { .. } => OwnedExitKind::Return,
        PathExit::Trap { .. } => OwnedExitKind::Trap,
        PathExit::Fault { .. } => OwnedExitKind::Fault,
        PathExit::Stop { .. } => OwnedExitKind::Stop,
        PathExit::External { .. } => OwnedExitKind::External,
        PathExit::Call { .. } => OwnedExitKind::Call,
        PathExit::Unreachable => OwnedExitKind::Unreachable,
        PathExit::Unsupported(_) => OwnedExitKind::Unsupported,
        PathExit::BudgetExceeded(_) => OwnedExitKind::BudgetExceeded,
        PathExit::PolicyError(_) => OwnedExitKind::PolicyError,
        PathExit::ConcolicBoundary(_) => OwnedExitKind::ConcolicBoundary,
        PathExit::Error(_) => OwnedExitKind::ExpressionError,
    }
}

fn encode_exit(encoder: &mut CanonicalEncoder, exit: &PathExit) -> Result<(), CanonicalError> {
    match exit {
        PathExit::Return { target } => {
            encoder.tag("return")?;
            encode_expr_option(encoder, *target)
        }
        PathExit::Trap { trap } => {
            encoder.tag("trap")?;
            trap.encode_canonical(encoder)
        }
        PathExit::Fault { kind } => {
            encoder.tag("fault")?;
            encode_fault_option(encoder, *kind)
        }
        PathExit::Stop { reason } => {
            encoder.tag("stop")?;
            reason.encode_canonical(encoder)
        }
        PathExit::External { target } => {
            encoder.tag("external")?;
            encode_target(encoder, target)
        }
        PathExit::Call {
            target,
            continuation,
        } => {
            encoder.tag("call")?;
            encode_target(encoder, target)?;
            match continuation {
                Some(target) => {
                    encoder.u8(1)?;
                    encode_target(encoder, target)
                }
                None => encoder.u8(0),
            }
        }
        PathExit::Unreachable => encoder.tag("unreachable"),
        PathExit::Unsupported(reason) => {
            encoder.tag("unsupported")?;
            encode_unsupported(encoder, reason)
        }
        PathExit::BudgetExceeded(kind) => {
            encoder.tag("budget-exceeded")?;
            encode_budget(encoder, *kind)
        }
        PathExit::PolicyError(error) => {
            encoder.tag("policy-error")?;
            encode_policy_error(encoder, error)
        }
        PathExit::ConcolicBoundary(boundary) => {
            encoder.tag("concolic-boundary")?;
            encode_concolic_boundary(encoder, boundary)
        }
        PathExit::Error(error) => {
            encoder.tag("expression-error")?;
            encoder.string(&format!("{error:?}"))
        }
    }
}

fn encode_unsupported(
    encoder: &mut CanonicalEncoder,
    reason: &UnsupportedReason,
) -> Result<(), CanonicalError> {
    match reason {
        UnsupportedReason::Load { request } => {
            encoder.tag("load")?;
            request.encode_canonical(encoder)
        }
        UnsupportedReason::ConditionalLoad { request } => {
            encoder.tag("conditional-load")?;
            request.encode_canonical(encoder)
        }
        UnsupportedReason::Store { request } => {
            encoder.tag("store")?;
            request.encode_canonical(encoder)
        }
        UnsupportedReason::ConditionalStore { request } => {
            encoder.tag("conditional-store")?;
            request.encode_canonical(encoder)
        }
        UnsupportedReason::WriteProbe { request } => {
            encoder.tag("write-probe")?;
            request.encode_canonical(encoder)
        }
        UnsupportedReason::Transaction { effect } => {
            encoder.tag("transaction")?;
            encode_transaction(encoder, *effect)
        }
        UnsupportedReason::Fence { request } => {
            encoder.tag("fence")?;
            request.encode_canonical(encoder)
        }
        UnsupportedReason::AtomicRmw { op, event } => {
            encoder.tag("atomic-rmw")?;
            op.encode_canonical(encoder)?;
            encode_memory_event(encoder, event)
        }
        UnsupportedReason::AtomicCmpxchg { event } => {
            encoder.tag("atomic-cmpxchg")?;
            encode_memory_event(encoder, event)
        }
        UnsupportedReason::LoadExclusive { event } => {
            encoder.tag("load-exclusive")?;
            encode_memory_event(encoder, event)
        }
        UnsupportedReason::StoreExclusive { event } => {
            encoder.tag("store-exclusive")?;
            encode_memory_event(encoder, event)
        }
        UnsupportedReason::Checkpoint => encoder.tag("checkpoint"),
        UnsupportedReason::Fault {
            kind,
            conditional,
            trap,
        } => {
            encoder.tag("fault")?;
            kind.encode_canonical(encoder)?;
            encoder.bool(*conditional)?;
            match trap {
                Some(trap) => {
                    encoder.u8(1)?;
                    trap.encode_canonical(encoder)
                }
                None => encoder.u8(0),
            }
        }
        UnsupportedReason::ExceptionalTransition { edge, memory } => {
            encoder.tag("exceptional-transition")?;
            encode_exceptional_edge(encoder, *edge)?;
            encode_exceptional_memory(encoder, memory)
        }
        UnsupportedReason::Intrinsic {
            execution,
            descriptor,
            outputs,
        } => {
            encoder.tag("intrinsic")?;
            encoder.u32(execution.0)?;
            descriptor.encode_canonical(encoder)?;
            encoder.usize(*outputs)
        }
        UnsupportedReason::Call {
            target,
            continuation,
            summary,
        } => {
            encoder.tag("call")?;
            encode_target(encoder, target)?;
            encode_target(encoder, continuation)?;
            encode_call_summary(encoder, summary)
        }
        UnsupportedReason::MissingBlock { block } => {
            encoder.tag("missing-block")?;
            encode_symbolic_block(encoder, *block)
        }
        UnsupportedReason::Requirement { reason } => {
            encoder.tag("requirement")?;
            encoder.string(reason)
        }
    }
}

fn encode_transaction(
    encoder: &mut CanonicalEncoder,
    effect: TransactionEffect,
) -> Result<(), CanonicalError> {
    encoder.u32(effect.block.0)?;
    encoder.usize(effect.fragment)?;
    effect.model.encode_canonical(encoder)?;
    effect.progress.encode_canonical(encoder)?;
    match effect.region {
        Some(region) => {
            encoder.u8(1)?;
            encoder.u32(region.0)?;
        }
        None => encoder.u8(0)?,
    }
    encoder.bool(effect.continues_region)
}

fn encode_memory_event(
    encoder: &mut CanonicalEncoder,
    event: &MemoryEventContract<ExprId>,
) -> Result<(), CanonicalError> {
    event.request().encode_canonical(encoder)?;
    event.descriptor().encode_canonical(encoder)?;
    let inputs = event.inputs();
    for input in [
        inputs.predicate,
        inputs.dynamic_transfer_mask,
        inputs.false_data_passthrough,
        inputs.false_status_passthrough,
    ] {
        encode_expr_option(encoder, input)?;
    }
    Ok(())
}

fn owned_event_kind(event: &SymbolicExecutionEvent<ExprId>) -> OwnedExecutionEventKind {
    match event {
        SymbolicExecutionEvent::Memory(event) => match &event.operation {
            SymbolicMemoryOperation::Load { .. } => OwnedExecutionEventKind::Load,
            SymbolicMemoryOperation::Store { .. } => OwnedExecutionEventKind::Store,
            SymbolicMemoryOperation::WriteProbe { .. } => OwnedExecutionEventKind::WriteProbe,
            SymbolicMemoryOperation::AtomicRmw { .. } => OwnedExecutionEventKind::AtomicRmw,
            SymbolicMemoryOperation::AtomicCmpxchg { .. } => OwnedExecutionEventKind::AtomicCmpxchg,
            SymbolicMemoryOperation::LoadExclusive { .. } => OwnedExecutionEventKind::LoadExclusive,
            SymbolicMemoryOperation::StoreExclusive { .. } => {
                OwnedExecutionEventKind::StoreExclusive
            }
        },
        SymbolicExecutionEvent::Fence { .. } => OwnedExecutionEventKind::Fence,
    }
}

fn encode_execution_event(
    encoder: &mut CanonicalEncoder,
    event: &SymbolicExecutionEvent<ExprId>,
) -> Result<(), CanonicalError> {
    match event {
        SymbolicExecutionEvent::Memory(event) => {
            encoder.tag("memory")?;
            match &event.operation {
                SymbolicMemoryOperation::Load { request } => {
                    encoder.tag("load")?;
                    request.encode_canonical(encoder)?;
                }
                SymbolicMemoryOperation::Store { request } => {
                    encoder.tag("store")?;
                    request.encode_canonical(encoder)?;
                }
                SymbolicMemoryOperation::WriteProbe { request } => {
                    encoder.tag("write-probe")?;
                    request.encode_canonical(encoder)?;
                }
                SymbolicMemoryOperation::AtomicRmw { op, event } => {
                    encoder.tag("atomic-rmw")?;
                    op.encode_canonical(encoder)?;
                    encode_memory_event(encoder, event)?;
                }
                SymbolicMemoryOperation::AtomicCmpxchg { event } => {
                    encoder.tag("atomic-cmpxchg")?;
                    encode_memory_event(encoder, event)?;
                }
                SymbolicMemoryOperation::LoadExclusive { event } => {
                    encoder.tag("load-exclusive")?;
                    encode_memory_event(encoder, event)?;
                }
                SymbolicMemoryOperation::StoreExclusive { event } => {
                    encoder.tag("store-exclusive")?;
                    encode_memory_event(encoder, event)?;
                }
            }
            for value in [
                event.address,
                event.value,
                event.expected,
                event.desired,
                event.condition,
                event.result,
                event.status,
            ] {
                encode_expr_option(encoder, value)?;
            }
            encode_event_outcome(encoder, event.outcome)?;
            encode_event_visibility(encoder, event.visibility)
        }
        SymbolicExecutionEvent::Fence {
            request,
            outcome,
            visibility,
        } => {
            encoder.tag("fence")?;
            request.encode_canonical(encoder)?;
            encode_event_outcome(encoder, *outcome)?;
            encode_event_visibility(encoder, *visibility)
        }
    }
}

fn encode_event_outcome(
    encoder: &mut CanonicalEncoder,
    outcome: SymbolicEventOutcome,
) -> Result<(), CanonicalError> {
    match outcome {
        SymbolicEventOutcome::Applied => encoder.tag("applied"),
        SymbolicEventOutcome::Suppressed => encoder.tag("suppressed"),
        SymbolicEventOutcome::Fault { kind } => {
            encoder.tag("fault")?;
            encode_fault_option(encoder, kind)
        }
        SymbolicEventOutcome::Unsupported => encoder.tag("unsupported"),
        SymbolicEventOutcome::PolicyError => encoder.tag("policy-error"),
        SymbolicEventOutcome::InvalidResult => encoder.tag("invalid-result"),
    }
}

fn encode_event_visibility(
    encoder: &mut CanonicalEncoder,
    visibility: crate::symex::EventVisibility,
) -> Result<(), CanonicalError> {
    encoder.tag(match visibility {
        crate::symex::EventVisibility::Visible => "visible",
        crate::symex::EventVisibility::AttemptedOnly => "attempted-only",
        crate::symex::EventVisibility::RolledBack => "rolled-back",
        crate::symex::EventVisibility::OptionallyVisible => "optionally-visible",
        crate::symex::EventVisibility::UnknownIfNonFaulting => "unknown-if-nonfaulting",
    })
}

fn encode_call_summary(
    encoder: &mut CanonicalEncoder,
    summary: &crate::ir::CallSummary,
) -> Result<(), CanonicalError> {
    encoder.usize(summary.inputs.len())?;
    for register in &summary.inputs {
        encode_parent_register(encoder, *register)?;
    }
    encoder.usize(summary.outputs.len())?;
    for register in &summary.outputs {
        encode_parent_register(encoder, *register)?;
    }
    encoder.tag(match summary.memory {
        CallMemoryEffect::None => "none",
        CallMemoryEffect::Read => "read",
        CallMemoryEffect::Write => "write",
        CallMemoryEffect::ReadWrite => "read-write",
        CallMemoryEffect::Unknown => "unknown",
    })?;
    encoder.bool(summary.returns)
}

fn encode_target(
    encoder: &mut CanonicalEncoder,
    target: &SymbolicTarget,
) -> Result<(), CanonicalError> {
    match target {
        SymbolicTarget::Block {
            id,
            block,
            arguments,
            context,
        } => {
            encoder.tag("block")?;
            encoder.u32(id.0)?;
            encode_symbolic_block(encoder, *block)?;
            encode_edge_arguments(encoder, arguments)?;
            match context {
                Some(context) => {
                    encoder.u8(1)?;
                    context.encode_canonical(encoder)
                }
                None => encoder.u8(0),
            }
        }
        SymbolicTarget::Direct { va, context, state } => {
            encoder.tag("direct")?;
            encoder.u64(*va)?;
            context.encode_canonical(encoder)?;
            encode_register_state(encoder, state)
        }
        SymbolicTarget::Indirect {
            value,
            context,
            state,
        } => {
            encoder.tag("indirect")?;
            encoder.u32(value.0)?;
            context.encode_canonical(encoder)?;
            encode_register_state(encoder, state)
        }
    }
}

fn encode_edge_arguments(
    encoder: &mut CanonicalEncoder,
    arguments: &EdgeArguments<ExprId>,
) -> Result<(), CanonicalError> {
    encoder.usize(arguments.assignments.len())?;
    for assignment in &arguments.assignments {
        encode_parent_register(encoder, assignment.reg)?;
        encoder.u32(assignment.parameter.0)?;
        encoder.u32(assignment.argument.0)?;
    }
    Ok(())
}

fn encode_register_state(
    encoder: &mut CanonicalEncoder,
    state: &RegisterState<ExprId>,
) -> Result<(), CanonicalError> {
    encoder.usize(state.values.len())?;
    for value in &state.values {
        encode_parent_register(encoder, value.reg)?;
        encoder.u32(value.value.0)?;
    }
    Ok(())
}

fn encode_parent_register(
    encoder: &mut CanonicalEncoder,
    register: ParentReg,
) -> Result<(), CanonicalError> {
    register.id.encode_canonical(encoder)?;
    encoder.u16(register.bits)
}

fn encode_exceptional_outcome(
    encoder: &mut CanonicalEncoder,
    outcome: &ExceptionalOutcome,
) -> Result<(), CanonicalError> {
    encode_exceptional_edge(encoder, outcome.edge)?;
    encode_exceptional_memory(encoder, &outcome.memory)
}

fn encode_exceptional_edge(
    encoder: &mut CanonicalEncoder,
    edge: ExceptionalEdge,
) -> Result<(), CanonicalError> {
    encode_event_site(encoder, edge.site)?;
    encoder.u16(edge.priority.0)?;
    encode_fault_option(encoder, edge.kind)?;
    encoder.u32(edge.target.0)
}

fn encode_exceptional_memory(
    encoder: &mut CanonicalEncoder,
    memory: &ExceptionalMemoryState,
) -> Result<(), CanonicalError> {
    match memory.checkpoint {
        Some(site) => {
            encoder.u8(1)?;
            encode_event_site(encoder, site)?;
        }
        None => encoder.u8(0)?,
    }
    memory.progress.encode_canonical(encoder)?;
    encode_mutations(encoder, &memory.known_visible)?;
    encode_mutations(encoder, &memory.optionally_visible)?;
    encode_mutations(encoder, &memory.rolled_back)?;
    if !memory.unknown_if_nonfaulting.is_empty() {
        encoder.tag("unknown-if-nonfaulting")?;
        encode_mutations(encoder, &memory.unknown_if_nonfaulting)?;
    }
    Ok(())
}

fn encode_mutations(
    encoder: &mut CanonicalEncoder,
    mutations: &[MemoryMutation],
) -> Result<(), CanonicalError> {
    encoder.usize(mutations.len())?;
    for mutation in mutations {
        encode_event_site(encoder, mutation.site)?;
        encoder.tag(match mutation.kind {
            MemoryMutationKind::Store => "store",
            MemoryMutationKind::ConditionalStore => "conditional-store",
            MemoryMutationKind::Atomic => "atomic",
            MemoryMutationKind::StoreExclusive => "store-exclusive",
            MemoryMutationKind::UnknownIntrinsic => "unknown-intrinsic",
        })?;
    }
    Ok(())
}

fn encode_event_site(
    encoder: &mut CanonicalEncoder,
    site: EventSite,
) -> Result<(), CanonicalError> {
    encoder.u32(site.block.0)?;
    encoder.usize(site.fragment)?;
    encoder.u32(site.event.0)
}

fn encode_symbolic_block(
    encoder: &mut CanonicalEncoder,
    block: SymbolicBlockId,
) -> Result<(), CanonicalError> {
    match block {
        SymbolicBlockId::Prologue => encoder.tag("prologue"),
        SymbolicBlockId::Block(block) => {
            encoder.tag("block")?;
            encoder.u32(block.0)
        }
    }
}

fn encode_expr_option(
    encoder: &mut CanonicalEncoder,
    expression: Option<ExprId>,
) -> Result<(), CanonicalError> {
    match expression {
        Some(expression) => {
            encoder.u8(1)?;
            encoder.u32(expression.0)
        }
        None => encoder.u8(0),
    }
}

fn encode_fault_option(
    encoder: &mut CanonicalEncoder,
    kind: Option<architectura_core::FaultKind>,
) -> Result<(), CanonicalError> {
    match kind {
        Some(kind) => {
            encoder.u8(1)?;
            kind.encode_canonical(encoder)
        }
        None => encoder.u8(0),
    }
}

fn encode_budget(encoder: &mut CanonicalEncoder, budget: BudgetKind) -> Result<(), CanonicalError> {
    encoder.tag(match budget {
        BudgetKind::Steps => "steps",
        BudgetKind::Paths => "paths",
        BudgetKind::BlockVisits => "block-visits",
        BudgetKind::ExpressionNodes => "expression-nodes",
        BudgetKind::SubstitutionWork => "substitution-work",
        BudgetKind::FeasibilityRecursion => "feasibility-recursion",
        BudgetKind::MemoryEvents => "memory-events",
        BudgetKind::MemoryBytes => "memory-bytes",
        BudgetKind::PathConstraints => "path-constraints",
        BudgetKind::ExceptionalOutcomes => "exceptional-outcomes",
        BudgetKind::EventTrace => "event-trace",
        BudgetKind::ConcolicDecisions => "concolic-decisions",
        BudgetKind::ConcolicAlternatives => "concolic-alternatives",
    })
}

fn encode_concolic_boundary(
    encoder: &mut CanonicalEncoder,
    boundary: &ConcolicBoundary,
) -> Result<(), CanonicalError> {
    match boundary {
        ConcolicBoundary::Missing {
            observation,
            expected,
        } => {
            encoder.tag("missing")?;
            encoder.u64(*observation as u64)?;
            encode_concolic_observation_kind(encoder, *expected)
        }
        ConcolicBoundary::Mismatch {
            observation,
            expected,
            actual,
            reason,
        } => {
            encoder.tag("mismatch")?;
            encoder.u64(*observation as u64)?;
            encode_concolic_observation_kind(encoder, *expected)?;
            encode_concolic_observation_kind(encoder, *actual)?;
            encode_concolic_mismatch(encoder, *reason)
        }
        ConcolicBoundary::Unused {
            observation,
            remaining,
        } => {
            encoder.tag("unused")?;
            encoder.u64(*observation as u64)?;
            encoder.u64(*remaining as u64)
        }
        ConcolicBoundary::UnsupportedFork { kind } => {
            encoder.tag("unsupported-fork")?;
            encoder.tag(match kind {
                ConcolicForkKind::ExceptionalRoute => "exceptional-route",
                ConcolicForkKind::UnsupportedControl => "unsupported-control",
            })
        }
    }
}

fn encode_concolic_observation_kind(
    encoder: &mut CanonicalEncoder,
    kind: ConcolicObservationKind,
) -> Result<(), CanonicalError> {
    encoder.tag(match kind {
        ConcolicObservationKind::Branch => "branch",
        ConcolicObservationKind::Switch => "switch",
        ConcolicObservationKind::IndirectTarget => "indirect-target",
        ConcolicObservationKind::Load => "load",
        ConcolicObservationKind::Store => "store",
        ConcolicObservationKind::SuppressedLoad => "suppressed-load",
        ConcolicObservationKind::SuppressedStore => "suppressed-store",
    })
}

fn encode_concolic_mismatch(
    encoder: &mut CanonicalEncoder,
    reason: ConcolicMismatchReason,
) -> Result<(), CanonicalError> {
    match reason {
        ConcolicMismatchReason::WrongKind => encoder.tag("wrong-kind"),
        ConcolicMismatchReason::Width {
            role,
            expected,
            actual,
        } => {
            encoder.tag("width")?;
            encoder.tag(match role {
                ConcolicValueRole::Selector => "selector",
                ConcolicValueRole::Target => "target",
                ConcolicValueRole::Address => "address",
                ConcolicValueRole::Data => "data",
            })?;
            encoder.u16(expected)?;
            encoder.u16(actual)
        }
        ConcolicMismatchReason::Infeasible => encoder.tag("infeasible"),
        ConcolicMismatchReason::SuppressionNotPermitted => encoder.tag("suppression-not-permitted"),
    }
}

fn encode_policy_error(
    encoder: &mut CanonicalEncoder,
    error: &PolicyError,
) -> Result<(), CanonicalError> {
    match error {
        PolicyError::Expression(error) => {
            encoder.tag("expression")?;
            encoder.string(&format!("{error:?}"))
        }
        PolicyError::Rejected { domain, message } => {
            encoder.tag("rejected")?;
            encode_policy_domain(encoder, *domain)?;
            encoder.string(message)
        }
        PolicyError::ResultArity {
            domain,
            expected,
            actual,
        } => {
            encoder.tag("result-arity")?;
            encode_policy_domain(encoder, *domain)?;
            encoder.usize(*expected)?;
            encoder.usize(*actual)
        }
        PolicyError::ResultWidth {
            domain,
            index,
            expected,
            actual,
        } => {
            encoder.tag("result-width")?;
            encode_policy_domain(encoder, *domain)?;
            encoder.usize(*index)?;
            encoder.u16(*expected)?;
            encoder.u16(*actual)
        }
        PolicyError::UnexpectedCallOutput { register } => {
            encoder.tag("unexpected-call-output")?;
            encode_parent_register(encoder, *register)
        }
        PolicyError::MissingCallOutput { register } => {
            encoder.tag("missing-call-output")?;
            encode_parent_register(encoder, *register)
        }
    }
}

fn encode_policy_domain(
    encoder: &mut CanonicalEncoder,
    domain: PolicyDomain,
) -> Result<(), CanonicalError> {
    encoder.tag(match domain {
        PolicyDomain::Memory => "memory",
        PolicyDomain::Intrinsic => "intrinsic",
        PolicyDomain::Call => "call",
        PolicyDomain::Effect => "effect",
    })
}

fn check(
    resource: ArtifactResource,
    attempted: usize,
    limit: usize,
) -> Result<(), ExecutionReportArtifactError> {
    if attempted > limit {
        Err(ExecutionReportArtifactError::LimitExceeded {
            resource,
            attempted,
            limit,
        })
    } else {
        Ok(())
    }
}

fn add_usage(
    usage: &mut usize,
    amount: usize,
    resource: ArtifactResource,
    limit: usize,
) -> Result<(), ExecutionReportArtifactError> {
    let attempted = usage.checked_add(amount).unwrap_or(usize::MAX);
    check(resource, attempted, limit)?;
    *usage = attempted;
    Ok(())
}

fn registers_strictly_sorted(values: &[OwnedRegisterValue]) -> bool {
    values
        .windows(2)
        .all(|pair| (pair[0].id, pair[0].bits) < (pair[1].id, pair[1].bits))
}

fn delta_registers_strictly_sorted(values: &[OwnedRegisterDelta]) -> bool {
    values
        .windows(2)
        .all(|pair| (pair[0].id, pair[0].bits) < (pair[1].id, pair[1].bits))
}

fn block_visits_strictly_sorted(values: &[OwnedBlockVisit]) -> bool {
    values.windows(2).all(|pair| pair[0].block < pair[1].block)
}

fn validate_header(artifact: &ExecutionReportArtifact) -> Result<(), ExecutionReportArtifactError> {
    if artifact.schema != EXECUTION_REPORT_ARTIFACT_SCHEMA {
        return Err(ExecutionReportArtifactError::WrongSchema {
            found: artifact.schema.clone(),
        });
    }
    if artifact.version.major != EXECUTION_REPORT_ARTIFACT_VERSION.major {
        return Err(ExecutionReportArtifactError::IncompatibleMajor {
            found: artifact.version.major,
            supported: EXECUTION_REPORT_ARTIFACT_VERSION.major,
        });
    }
    if artifact.version.minor > EXECUTION_REPORT_ARTIFACT_VERSION.minor {
        return Err(ExecutionReportArtifactError::UnsupportedMinor {
            found: artifact.version.minor,
            supported: EXECUTION_REPORT_ARTIFACT_VERSION.minor,
        });
    }
    if artifact.core_canonical_wire_revision != CORE_CANONICAL_WIRE_REVISION {
        return Err(
            ExecutionReportArtifactError::WrongCoreCanonicalWireRevision {
                found: artifact.core_canonical_wire_revision,
                supported: CORE_CANONICAL_WIRE_REVISION,
            },
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct Header {
    schema: String,
    version: ExecutionReportArtifactVersion,
    #[serde(rename = "core_canonical_wire_revision")]
    _core_canonical_wire_revision: serde::de::IgnoredAny,
    #[serde(rename = "payload")]
    _payload: serde::de::IgnoredAny,
}

fn parse<T: DeserializeOwned>(
    input: &str,
    format: ArtifactFormat,
) -> Result<T, ExecutionReportArtifactError> {
    match format {
        ArtifactFormat::Json => serde_json::from_str(input).map_err(|error| syntax(format, error)),
        ArtifactFormat::Ron => ron::from_str(input).map_err(|error| syntax(format, error)),
    }
}

fn load(
    input: &str,
    format: ArtifactFormat,
    limits: &ExecutionReportArtifactLimits,
) -> Result<ExecutionReportArtifact, ExecutionReportArtifactError> {
    check(
        ArtifactResource::InputBytes,
        input.len(),
        limits.max_input_bytes,
    )?;
    let header: Header = parse(input, format)?;
    if header.schema != EXECUTION_REPORT_ARTIFACT_SCHEMA {
        return Err(ExecutionReportArtifactError::WrongSchema {
            found: header.schema,
        });
    }
    if header.version.major != EXECUTION_REPORT_ARTIFACT_VERSION.major {
        return Err(ExecutionReportArtifactError::IncompatibleMajor {
            found: header.version.major,
            supported: EXECUTION_REPORT_ARTIFACT_VERSION.major,
        });
    }
    if header.version.minor > EXECUTION_REPORT_ARTIFACT_VERSION.minor {
        return Err(ExecutionReportArtifactError::UnsupportedMinor {
            found: header.version.minor,
            supported: EXECUTION_REPORT_ARTIFACT_VERSION.minor,
        });
    }
    let artifact: ExecutionReportArtifact = parse(input, format)?;
    artifact.validate(limits)?;
    Ok(artifact)
}

fn syntax(format: ArtifactFormat, error: impl fmt::Display) -> ExecutionReportArtifactError {
    ExecutionReportArtifactError::Syntax {
        format,
        message: error.to_string(),
    }
}

fn check_concolic(
    resource: ConcolicArtifactResource,
    attempted: usize,
    limit: usize,
) -> Result<(), ConcolicExecutionArtifactError> {
    if attempted > limit {
        Err(ConcolicExecutionArtifactError::LimitExceeded {
            resource,
            attempted,
            limit,
        })
    } else {
        Ok(())
    }
}

fn add_concolic_usage(
    usage: &mut usize,
    amount: usize,
    resource: ConcolicArtifactResource,
    limit: usize,
) -> Result<(), ConcolicExecutionArtifactError> {
    let attempted = usage.checked_add(amount).unwrap_or(usize::MAX);
    check_concolic(resource, attempted, limit)?;
    *usage = attempted;
    Ok(())
}

fn alternative_matches(
    observation: ConcolicObservationKind,
    alternative: ConcolicAlternativeKind,
) -> bool {
    matches!(
        (observation, alternative),
        (
            ConcolicObservationKind::Branch,
            ConcolicAlternativeKind::Branch
        ) | (
            ConcolicObservationKind::Switch,
            ConcolicAlternativeKind::Switch
        ) | (
            ConcolicObservationKind::IndirectTarget,
            ConcolicAlternativeKind::IndirectTarget
        ) | (
            ConcolicObservationKind::Load
                | ConcolicObservationKind::Store
                | ConcolicObservationKind::SuppressedLoad
                | ConcolicObservationKind::SuppressedStore,
            ConcolicAlternativeKind::ConditionalMemory
        )
    )
}

fn validate_concolic_header(
    artifact: &ConcolicExecutionArtifact,
) -> Result<(), ConcolicExecutionArtifactError> {
    if artifact.schema != CONCOLIC_EXECUTION_ARTIFACT_SCHEMA {
        return Err(ConcolicExecutionArtifactError::WrongSchema {
            found: artifact.schema.clone(),
        });
    }
    if artifact.version.major != CONCOLIC_EXECUTION_ARTIFACT_VERSION.major {
        return Err(ConcolicExecutionArtifactError::IncompatibleMajor {
            found: artifact.version.major,
            supported: CONCOLIC_EXECUTION_ARTIFACT_VERSION.major,
        });
    }
    if artifact.version.minor > CONCOLIC_EXECUTION_ARTIFACT_VERSION.minor {
        return Err(ConcolicExecutionArtifactError::UnsupportedMinor {
            found: artifact.version.minor,
            supported: CONCOLIC_EXECUTION_ARTIFACT_VERSION.minor,
        });
    }
    if artifact.core_canonical_wire_revision != CORE_CANONICAL_WIRE_REVISION {
        return Err(
            ConcolicExecutionArtifactError::WrongCoreCanonicalWireRevision {
                found: artifact.core_canonical_wire_revision,
                supported: CORE_CANONICAL_WIRE_REVISION,
            },
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct ConcolicHeader {
    schema: String,
    version: ConcolicExecutionArtifactVersion,
    #[serde(rename = "core_canonical_wire_revision")]
    _core_canonical_wire_revision: serde::de::IgnoredAny,
    #[serde(rename = "payload")]
    _payload: serde::de::IgnoredAny,
}

fn parse_concolic<T: DeserializeOwned>(
    input: &str,
    format: ArtifactFormat,
) -> Result<T, ConcolicExecutionArtifactError> {
    match format {
        ArtifactFormat::Json => {
            serde_json::from_str(input).map_err(|error| concolic_syntax(format, error))
        }
        ArtifactFormat::Ron => ron::from_str(input).map_err(|error| concolic_syntax(format, error)),
    }
}

fn load_concolic(
    input: &str,
    format: ArtifactFormat,
    limits: &ConcolicExecutionArtifactLimits,
) -> Result<ConcolicExecutionArtifact, ConcolicExecutionArtifactError> {
    check_concolic(
        ConcolicArtifactResource::InputBytes,
        input.len(),
        limits.max_input_bytes,
    )?;
    let header: ConcolicHeader = parse_concolic(input, format)?;
    if header.schema != CONCOLIC_EXECUTION_ARTIFACT_SCHEMA {
        return Err(ConcolicExecutionArtifactError::WrongSchema {
            found: header.schema,
        });
    }
    if header.version.major != CONCOLIC_EXECUTION_ARTIFACT_VERSION.major {
        return Err(ConcolicExecutionArtifactError::IncompatibleMajor {
            found: header.version.major,
            supported: CONCOLIC_EXECUTION_ARTIFACT_VERSION.major,
        });
    }
    if header.version.minor > CONCOLIC_EXECUTION_ARTIFACT_VERSION.minor {
        return Err(ConcolicExecutionArtifactError::UnsupportedMinor {
            found: header.version.minor,
            supported: CONCOLIC_EXECUTION_ARTIFACT_VERSION.minor,
        });
    }
    let artifact: ConcolicExecutionArtifact = parse_concolic(input, format)?;
    artifact.validate(limits)?;
    Ok(artifact)
}

fn concolic_syntax(
    format: ArtifactFormat,
    error: impl fmt::Display,
) -> ConcolicExecutionArtifactError {
    ConcolicExecutionArtifactError::Syntax {
        format,
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::symex::{ExecutionReport, PathExit, PathResult};

    fn report() -> ExecutionReport {
        ExecutionReport {
            paths: vec![PathResult {
                ordinal: 0,
                exit: PathExit::Return {
                    target: Some(ExprId(7)),
                },
                constraints: vec![ExprId(3)],
                registers: BTreeMap::new(),
                state_delta: SymbolicStateDelta::Unavailable,
                exceptional: Vec::new(),
                events: vec![SymbolicExecutionEvent::Fence {
                    request: architectura_core::FenceRequest::unknown(),
                    outcome: SymbolicEventOutcome::Applied,
                    visibility: crate::symex::EventVisibility::Visible,
                }],
                steps: 2,
                memory_events: 0,
                memory_bytes: 0,
                block_visits: BTreeMap::new(),
            }],
            stats: ExecutionStats {
                paths_created: 1,
                paths_completed: 1,
                // Report statistics are the aggregate of the per-path counters,
                // so this has to track the single path's `steps` above.
                steps: 2,
                ..ExecutionStats::default()
            },
        }
    }

    #[test]
    fn checked_json_and_ron_round_trip_the_owned_snapshot() {
        let limits = ExecutionReportArtifactLimits::default();
        let artifact = ExecutionReportArtifact::from_report(&report(), &limits).unwrap();
        let json = artifact.to_json(&limits).unwrap();
        let ron = artifact.to_ron(&limits).unwrap();
        assert_eq!(
            ExecutionReportArtifact::load_json(&json, &limits).unwrap(),
            artifact
        );
        assert_eq!(
            ExecutionReportArtifact::load_ron(&ron, &limits).unwrap(),
            artifact
        );
        assert_eq!(artifact.to_json(&limits).unwrap(), json);
    }

    fn concolic_report() -> ConcolicExecutionReport {
        ConcolicExecutionReport {
            execution: report(),
            consumed: vec![crate::symex::ConsumedConcolicObservation {
                observation: 0,
                input: ConcolicObservation::IndirectTarget {
                    target: crate::symex::ConcolicValue::from_u64(64, 0x401000).unwrap(),
                },
                constraints: vec![ExprId(3)],
            }],
            path_condition: vec![ExprId(3)],
            alternatives: vec![crate::symex::ConcolicAlternative {
                decision: 0,
                kind: ConcolicAlternativeKind::IndirectTarget,
                condition: ExprId(4),
            }],
            next_observation: 1,
        }
    }

    #[test]
    fn concolic_artifact_round_trips_for_an_expression_opaque_consumer() {
        let limits = ConcolicExecutionArtifactLimits::default();
        let artifact = ConcolicExecutionArtifact::from_report(&concolic_report(), &limits).unwrap();
        let json = artifact.to_json(&limits).unwrap();
        let ron = artifact.to_ron(&limits).unwrap();
        let json_loaded = ConcolicExecutionArtifact::load_json(&json, &limits).unwrap();
        let ron_loaded = ConcolicExecutionArtifact::load_ron(&ron, &limits).unwrap();

        assert_eq!(json_loaded, artifact);
        assert_eq!(ron_loaded, artifact);
        assert_eq!(json_loaded.payload.path_condition, vec![3]);
        assert_eq!(json_loaded.payload.consumed[0].constraints, vec![3]);
        assert_eq!(json_loaded.payload.alternatives[0].condition, 4);
        assert_eq!(artifact.to_json(&limits).unwrap(), json);
    }

    #[test]
    fn concolic_artifact_rejects_hostile_relationships_and_values() {
        let limits = ConcolicExecutionArtifactLimits::default();
        let artifact = ConcolicExecutionArtifact::from_report(&concolic_report(), &limits).unwrap();

        let mut wrong_path = artifact.clone();
        wrong_path.payload.path_condition[0] = 99;
        assert!(matches!(
            wrong_path.validate(&limits),
            Err(ConcolicExecutionArtifactError::PathConditionMismatch)
        ));

        let mut wrong_order = artifact.clone();
        wrong_order.payload.consumed[0].observation = 7;
        assert!(matches!(
            wrong_order.validate(&limits),
            Err(ConcolicExecutionArtifactError::InvalidObservationOrder { .. })
        ));

        let mut wrong_cursor = artifact.clone();
        wrong_cursor.payload.next_observation = 0;
        assert!(matches!(
            wrong_cursor.validate(&limits),
            Err(ConcolicExecutionArtifactError::InvalidNextObservation { .. })
        ));

        let mut wrong_decision = artifact.clone();
        wrong_decision.payload.alternatives[0].decision = 1;
        assert!(matches!(
            wrong_decision.validate(&limits),
            Err(ConcolicExecutionArtifactError::InvalidAlternativeDecision { .. })
        ));

        let mut wrong_kind = artifact.clone();
        wrong_kind.payload.alternatives[0].kind = ConcolicAlternativeKind::Switch;
        assert!(matches!(
            wrong_kind.validate(&limits),
            Err(ConcolicExecutionArtifactError::AlternativeKindMismatch { .. })
        ));

        let mut hostile: serde_json::Value =
            serde_json::from_str(&artifact.to_json(&limits).unwrap()).unwrap();
        hostile["payload"]["consumed"][0]["input"]["indirect_target"]["target"]["limbs"] =
            serde_json::json!([0x401000_u64, 0_u64]);
        let hostile = serde_json::to_string(&hostile).unwrap();
        assert!(matches!(
            ConcolicExecutionArtifact::load_json(&hostile, &limits),
            Err(ConcolicExecutionArtifactError::InvalidObservation(_))
        ));
    }

    #[test]
    fn concolic_artifact_limits_are_independent() {
        let standard = ConcolicExecutionArtifactLimits::default();
        let artifact =
            ConcolicExecutionArtifact::from_report(&concolic_report(), &standard).unwrap();
        let json = artifact.to_json(&standard).unwrap();

        let cases = [
            (
                ConcolicExecutionArtifactLimits {
                    max_consumed_observations: 0,
                    ..standard
                },
                ConcolicArtifactResource::ConsumedObservations,
            ),
            (
                ConcolicExecutionArtifactLimits {
                    max_value_limbs: 0,
                    ..standard
                },
                ConcolicArtifactResource::ValueLimbs,
            ),
            (
                ConcolicExecutionArtifactLimits {
                    max_decision_constraints: 0,
                    ..standard
                },
                ConcolicArtifactResource::DecisionConstraints,
            ),
            (
                ConcolicExecutionArtifactLimits {
                    max_path_condition: 0,
                    ..standard
                },
                ConcolicArtifactResource::PathCondition,
            ),
            (
                ConcolicExecutionArtifactLimits {
                    max_alternatives: 0,
                    ..standard
                },
                ConcolicArtifactResource::Alternatives,
            ),
        ];
        for (limits, resource) in cases {
            assert!(matches!(
                artifact.validate(&limits),
                Err(ConcolicExecutionArtifactError::LimitExceeded {
                    resource: found,
                    ..
                }) if found == resource
            ));
        }

        let tiny_input = ConcolicExecutionArtifactLimits {
            max_input_bytes: json.len() - 1,
            ..standard
        };
        assert!(matches!(
            ConcolicExecutionArtifact::load_json(&json, &tiny_input),
            Err(ConcolicExecutionArtifactError::LimitExceeded {
                resource: ConcolicArtifactResource::InputBytes,
                ..
            })
        ));
    }

    #[test]
    fn state_delta_round_trip_budget_and_terminal_consistency_are_checked() {
        let register = ParentReg {
            id: RegisterId::physical(9, 0),
            bits: 64,
        };
        let mut report = report();
        report.paths[0].registers.insert(register, ExprId(7));
        report.paths[0].state_delta = SymbolicStateDelta::Complete {
            registers: BTreeMap::from([(
                register,
                crate::symex::SymbolicRegisterDelta {
                    before: Some(ExprId(2)),
                    after: Some(ExprId(7)),
                },
            )]),
        };
        let standard = ExecutionReportArtifactLimits::default();
        let artifact = ExecutionReportArtifact::from_report(&report, &standard).unwrap();
        let json = artifact.to_json(&standard).unwrap();
        assert_eq!(
            ExecutionReportArtifact::load_json(&json, &standard).unwrap(),
            artifact
        );

        let no_delta = ExecutionReportArtifactLimits {
            max_state_delta_registers: 0,
            ..standard
        };
        assert!(matches!(
            artifact.validate(&no_delta),
            Err(ExecutionReportArtifactError::LimitExceeded {
                resource: ArtifactResource::StateDeltaRegisters,
                ..
            })
        ));

        let mut hostile = artifact.clone();
        let OwnedStateDelta::Complete { registers } = &mut hostile.payload.paths[0].state_delta
        else {
            panic!("fixture retains a complete delta")
        };
        registers[0].after = Some(99);
        assert!(matches!(
            hostile.validate(&standard),
            Err(ExecutionReportArtifactError::InvalidStateDelta { .. })
        ));

        let mut false_removal = artifact;
        let OwnedStateDelta::Complete { registers } =
            &mut false_removal.payload.paths[0].state_delta
        else {
            panic!("fixture retains a complete delta")
        };
        registers[0].after = None;
        assert!(matches!(
            false_removal.validate(&standard),
            Err(ExecutionReportArtifactError::InvalidStateDelta { .. })
        ));
    }

    #[test]
    fn loading_checks_bytes_versions_order_and_payload_limits() {
        let standard = ExecutionReportArtifactLimits::default();
        let artifact = ExecutionReportArtifact::from_report(&report(), &standard).unwrap();
        let json = artifact.to_json(&standard).unwrap();
        let tiny_input = ExecutionReportArtifactLimits {
            max_input_bytes: json.len() - 1,
            ..standard
        };
        assert!(matches!(
            ExecutionReportArtifact::load_json(&json, &tiny_input),
            Err(ExecutionReportArtifactError::LimitExceeded {
                resource: ArtifactResource::InputBytes,
                ..
            })
        ));

        let mut incompatible = artifact.clone();
        incompatible.version.major += 1;
        let incompatible = serde_json::to_string(&incompatible).unwrap();
        assert!(matches!(
            ExecutionReportArtifact::load_json(&incompatible, &standard),
            Err(ExecutionReportArtifactError::IncompatibleMajor { .. })
        ));

        let mut newer_minor = ExecutionReportArtifact::from_report(&report(), &standard).unwrap();
        newer_minor.version.minor += 1;
        let newer_minor = serde_json::to_string(&newer_minor).unwrap();
        assert!(matches!(
            ExecutionReportArtifact::load_json(&newer_minor, &standard),
            Err(ExecutionReportArtifactError::UnsupportedMinor { .. })
        ));

        let mut older_minor = ExecutionReportArtifact::from_report(&report(), &standard).unwrap();
        older_minor.version.minor = 0;
        let mut older_minor = serde_json::to_value(older_minor).unwrap();
        older_minor["payload"]["paths"][0]
            .as_object_mut()
            .unwrap()
            .remove("events");
        older_minor["payload"]["paths"][0]
            .as_object_mut()
            .unwrap()
            .remove("state_delta");
        let older_minor = serde_json::to_string(&older_minor).unwrap();
        let loaded = ExecutionReportArtifact::load_json(&older_minor, &standard).unwrap();
        assert!(loaded.payload.paths[0].events.is_empty());
        assert_eq!(
            loaded.payload.paths[0].state_delta,
            OwnedStateDelta::Unavailable
        );

        let mut wrong_wire = ExecutionReportArtifact::from_report(&report(), &standard).unwrap();
        wrong_wire.core_canonical_wire_revision += 1;
        let wrong_wire = serde_json::to_string(&wrong_wire).unwrap();
        assert!(matches!(
            ExecutionReportArtifact::load_json(&wrong_wire, &standard),
            Err(ExecutionReportArtifactError::WrongCoreCanonicalWireRevision { .. })
        ));

        let path_limit = ExecutionReportArtifactLimits {
            max_paths: 0,
            ..standard
        };
        assert!(matches!(
            ExecutionReportArtifact::load_json(&json, &path_limit),
            Err(ExecutionReportArtifactError::LimitExceeded {
                resource: ArtifactResource::Paths,
                ..
            })
        ));

        let mut unordered = artifact.clone();
        unordered.payload.paths[0].ordinal = 4;
        let unordered = serde_json::to_string(&unordered).unwrap();
        assert!(matches!(
            ExecutionReportArtifact::load_json(&unordered, &standard),
            Err(ExecutionReportArtifactError::InvalidPathOrdinal { .. })
        ));
    }

    #[test]
    fn every_owned_collection_limit_is_checked_independently() {
        let standard = ExecutionReportArtifactLimits::default();
        let mut artifact = ExecutionReportArtifact::from_report(&report(), &standard).unwrap();
        artifact.payload.paths[0]
            .registers
            .push(OwnedRegisterValue {
                id: RegisterId::physical(1, 1),
                bits: 64,
                expression: 9,
            });
        artifact.payload.paths[0]
            .exceptional
            .push(OwnedExceptionalOutcome { canonical: vec![1] });
        artifact.payload.paths[0]
            .block_visits
            .push(OwnedBlockVisit {
                block: OwnedSymbolicBlockId::Block(0),
                visits: 1,
            });

        for (limits, resource) in [
            (
                ExecutionReportArtifactLimits {
                    max_constraints: 0,
                    ..standard
                },
                ArtifactResource::Constraints,
            ),
            (
                ExecutionReportArtifactLimits {
                    max_registers: 0,
                    ..standard
                },
                ArtifactResource::Registers,
            ),
            (
                ExecutionReportArtifactLimits {
                    max_exceptional_outcomes: 0,
                    ..standard
                },
                ArtifactResource::ExceptionalOutcomes,
            ),
            (
                ExecutionReportArtifactLimits {
                    max_events: 0,
                    ..standard
                },
                ArtifactResource::Events,
            ),
            (
                ExecutionReportArtifactLimits {
                    max_block_visits: 0,
                    ..standard
                },
                ArtifactResource::BlockVisits,
            ),
            (
                ExecutionReportArtifactLimits {
                    max_canonical_bytes: 0,
                    ..standard
                },
                ArtifactResource::CanonicalBytes,
            ),
        ] {
            assert!(matches!(
                artifact.validate(&limits),
                Err(ExecutionReportArtifactError::LimitExceeded {
                    resource: actual,
                    ..
                }) if actual == resource
            ));
        }

        let mut unordered = artifact.clone();
        unordered.payload.paths[0].registers.insert(
            0,
            OwnedRegisterValue {
                id: RegisterId::physical(2, 1),
                bits: 64,
                expression: 10,
            },
        );
        assert!(matches!(
            unordered.validate(&standard),
            Err(ExecutionReportArtifactError::NonCanonicalOrdering {
                collection: "registers",
                ..
            })
        ));

        let mut duplicate_register = artifact.clone();
        duplicate_register.payload.paths[0]
            .registers
            .push(OwnedRegisterValue {
                id: RegisterId::physical(1, 1),
                bits: 64,
                expression: 10,
            });
        assert!(matches!(
            duplicate_register.validate(&standard),
            Err(ExecutionReportArtifactError::NonCanonicalOrdering {
                collection: "registers",
                ..
            })
        ));

        let mut duplicate_visit = artifact;
        duplicate_visit.payload.paths[0]
            .block_visits
            .push(OwnedBlockVisit {
                block: OwnedSymbolicBlockId::Block(0),
                visits: 2,
            });
        assert!(matches!(
            duplicate_visit.validate(&standard),
            Err(ExecutionReportArtifactError::NonCanonicalOrdering {
                collection: "block visits",
                ..
            })
        ));
    }

    #[test]
    fn artifact_bytes_are_stable_for_equal_reports() {
        let limits = ExecutionReportArtifactLimits::default();
        let first = ExecutionReportArtifact::from_report(&report(), &limits)
            .unwrap()
            .to_json(&limits)
            .unwrap();
        let second = ExecutionReportArtifact::from_report(&report(), &limits)
            .unwrap()
            .to_json(&limits)
            .unwrap();
        assert_eq!(first, second);
    }
}
