//! Explicit, independently selectable symbolic-execution resource limits.

use crate::symex::{DEFAULT_NODE_BUDGET, DEFAULT_SIMPLIFY_WORK};

/// Limits whose exhaustion terminates one symbolic path or execution request.
///
/// Each family is nested deliberately: callers can tighten one resource in a
/// test without inheriting an unrelated limit or relying on field order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExecutionConfig {
    pub paths: PathBudgets,
    pub expressions: ExpressionBudgets,
    pub substitution: SubstitutionBudgets,
    pub recursion: RecursionBudgets,
    pub memory: MemoryBudgets,
    pub diagnostics: DiagnosticBudgets,
    pub simplification: SimplificationBudgets,
}

impl ExecutionConfig {
    /// Standard deterministic limits.
    ///
    /// The path and expression values preserve the original executor defaults.
    /// A 512-bit memory operation transfers at most 64 bytes, so the standard
    /// memory and diagnostic limits cannot precede the legacy step limit. The
    /// substitution bound covers both passes over a full default-size ternary
    /// expression DAG. The recursion value exposes the former depth-64 cutoff.
    pub const STANDARD: Self = Self {
        paths: PathBudgets {
            max_steps_per_path: 100_000,
            max_paths: 1_024,
            max_block_visits_per_path: 32,
        },
        expressions: ExpressionBudgets {
            max_nodes: DEFAULT_NODE_BUDGET,
        },
        substitution: SubstitutionBudgets {
            max_work_items_per_phase: 10_000_000,
        },
        recursion: RecursionBudgets {
            max_feasibility_depth: 64,
        },
        memory: MemoryBudgets {
            max_events_per_path: 100_000,
            max_bytes_per_path: 6_400_000,
        },
        diagnostics: DiagnosticBudgets {
            max_constraints_per_path: 100_000,
            max_exceptional_outcomes_per_path: 100_000,
            max_event_trace_entries_per_path: 100_000,
        },
        simplification: SimplificationBudgets {
            enabled: true,
            max_work_per_expression: DEFAULT_SIMPLIFY_WORK,
            max_saturation_work_per_expression: 0,
        },
    };
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// Control-flow exploration limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PathBudgets {
    /// Maximum statements and terminators evaluated by one path.
    pub max_steps_per_path: usize,
    /// Maximum path leaves created by control-flow forks.
    pub max_paths: usize,
    /// Maximum visits to the same block by one path.
    pub max_block_visits_per_path: usize,
}

impl Default for PathBudgets {
    fn default() -> Self {
        ExecutionConfig::STANDARD.paths
    }
}

/// Expression-arena limits applied while executing an already-built program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExpressionBudgets {
    /// Absolute node ceiling. A smaller arena-owned ceiling remains authoritative.
    pub max_nodes: usize,
}

impl Default for ExpressionBudgets {
    fn default() -> Self {
        ExecutionConfig::STANDARD.expressions
    }
}

/// Iterative substitution and instantiation limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SubstitutionBudgets {
    /// Work-list items consumed by either discovery or rebuilding in one call.
    pub max_work_items_per_phase: usize,
}

impl Default for SubstitutionBudgets {
    fn default() -> Self {
        ExecutionConfig::STANDARD.substitution
    }
}

/// Limits for the few deliberately recursive analyses (none remain).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RecursionBudgets {
    /// No longer used. It bounded the recursion of the static domain path feasibility used
    /// before bitwright, which bounds its own work; it is kept so configurations stay valid.
    pub max_feasibility_depth: usize,
}

impl Default for RecursionBudgets {
    fn default() -> Self {
        ExecutionConfig::STANDARD.recursion
    }
}

/// Explicit guest-memory work admitted on one path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MemoryBudgets {
    /// Number of typed load/store/atomic/LL-SC events presented to policies.
    pub max_events_per_path: usize,
    /// Sum of `ceil(data_width_bits / 8)` across those events.
    pub max_bytes_per_path: usize,
}

impl Default for MemoryBudgets {
    fn default() -> Self {
        ExecutionConfig::STANDARD.memory
    }
}

/// Limits on variable-length diagnostic history retained in each result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiagnosticBudgets {
    /// Maximum non-constant path assumptions retained on one path.
    pub max_constraints_per_path: usize,
    /// Maximum caught exceptional transitions retained on one path.
    pub max_exceptional_outcomes_per_path: usize,
    /// Maximum authored memory/fence observations retained on one path.
    ///
    /// This is independent of `MemoryBudgets::max_events_per_path`: the memory
    /// budget limits policy work, while this limit bounds retained diagnostic
    /// history (and also covers fences, which transfer no bytes).
    pub max_event_trace_entries_per_path: usize,
}

impl Default for DiagnosticBudgets {
    fn default() -> Self {
        ExecutionConfig::STANDARD.diagnostics
    }
}

/// Simplification of the expressions a path produces, by bitwright (see
/// [`crate::symex::ExprArena::simplify_many`]).
///
/// When enabled, each path condition is simplified before it is decided or recorded, a guard
/// is simplified before it is decided, and a finished path's registers and event terms are
/// simplified before they are reported. With a saturation allowance, the reported expressions
/// are then also searched by bitwright's equality saturation (see
/// [`crate::symex::ExprArena::saturate_many`]), which finds cheaper forms the simplification does not
/// (factoring, expanding to cancel). Both keep every expression's meaning, including where it
/// is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimplificationBudgets {
    /// Whether to simplify at all.
    pub enabled: bool,
    /// The work allowance of one expression, in each kind of bitwright's engine work.
    pub max_work_per_expression: u64,
    /// The equality-saturation allowance of one reported expression, in bitwright e-nodes and
    /// in units of search work (and in each kind of rewrite-engine work, for comparing
    /// candidates' invalidity guards). 0, the standard value, turns the search off: on compiled
    /// code it finds next to nothing (the compiler already factored) and costs more than the
    /// simplification itself, while expressions built by hand or by an obfuscator often have
    /// cheaper forms only it finds. [`crate::symex::DEFAULT_SATURATION_WORK`] is a good allowance when
    /// it is on. A configuration serialized without this field comes from before the search,
    /// so it reads as 0.
    #[cfg_attr(feature = "serde", serde(default))]
    pub max_saturation_work_per_expression: u64,
}

impl Default for SimplificationBudgets {
    fn default() -> Self {
        ExecutionConfig::STANDARD.simplification
    }
}

#[cfg(all(test, feature = "serde"))]
mod tests {
    use super::*;

    /// A configuration serialized before equality saturation existed reads with the search off,
    /// which is what its producer did.
    #[test]
    fn a_configuration_without_a_saturation_allowance_reads_as_off() {
        let config = ExecutionConfig {
            simplification: SimplificationBudgets {
                max_saturation_work_per_expression: crate::symex::DEFAULT_SATURATION_WORK,
                ..SimplificationBudgets::default()
            },
            ..ExecutionConfig::default()
        };
        let mut value = serde_json::to_value(config).unwrap();
        let removed = value["simplification"]
            .as_object_mut()
            .unwrap()
            .remove("max_saturation_work_per_expression");
        assert!(removed.is_some());
        let read: ExecutionConfig = serde_json::from_value(value).unwrap();
        assert_eq!(read.simplification.max_saturation_work_per_expression, 0);
        assert_eq!(
            read.simplification.max_work_per_expression,
            config.simplification.max_work_per_expression
        );
    }
}
