//! FEAT_RLCS adjustment to a guest's Barrier-ordered-before relation.
//!
//! The caller supplies Barrier scope matches for the executed program order on
//! each PE. The Arm instruction definitions specify the effect of a match and
//! require SRLS immediately before the scoped instruction. The public ASL leaves
//! the hint implementation open. Multiple candidate boundaries therefore need
//! an explicit association from the caller.
use std::collections::{BTreeMap, BTreeSet};

pub const MARKER_INTRINSIC: &str = "aarch64.release_scope.marker";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseScopeHint {
    Boundary,
    Release { store_shared_stream: bool },
}

impl ReleaseScopeHint {
    pub(crate) const fn from_encoding(word: u32) -> Option<Self> {
        match word {
            0xd503_271f => Some(Self::Boundary),
            0xd503_26df | 0xd503_26ff => Some(Self::Release {
                store_shared_stream: word & 0x20 != 0,
            }),
            _ => None,
        }
    }

    /// Decode the resolved two-bit argument of the revision-zero intrinsic.
    /// Evaluate its feature-enable operand separately. A disabled hint has
    /// no scope effect even when this argument is a valid marker.
    pub const fn from_marker(marker: u64) -> Option<Self> {
        match marker {
            0 => Some(Self::Boundary),
            2 | 3 => Some(Self::Release {
                store_shared_stream: marker == 3,
            }),
            _ => None,
        }
    }
}

/// One executed instruction's role in scope matching. Preserve one entry for
/// every instruction, including those without a memory event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeInstruction {
    Other,
    Hint(ReleaseScopeHint),
    Release,
    Dmb,
}

#[cfg(feature = "record")]
impl ScopeInstruction {
    /// Project a checked A64 lift with its original instruction word and the
    /// resolved FEAT_RLCS state. A conditional release is a candidate target.
    /// Its actual effects and their edges still come from the guest execution.
    pub fn from_record(
        word: u32,
        record: &crate::record::RecordedInstruction,
        rlcs_enabled: bool,
    ) -> Self {
        use crate::record::SemanticAction;
        use architectura_core::{
            FenceCompletion, FenceKind, MemoryEventKind, MemoryOrdering, OpaqueMemoryBehavior,
        };

        let releases = |ordering| {
            matches!(
                ordering,
                MemoryOrdering::Release
                    | MemoryOrdering::AcquireRelease
                    | MemoryOrdering::ReleaseLimitedRegion
            )
        };
        for action in record.semantic_actions() {
            match action {
                SemanticAction::Fence { request }
                    if request.kind == FenceKind::Memory
                        && request.completion == FenceCompletion::OrderingOnly =>
                {
                    return Self::Dmb;
                }
                SemanticAction::Store { request, .. }
                | SemanticAction::StoreCond { request, .. }
                    if releases(request.ordering) =>
                {
                    return Self::Release;
                }
                SemanticAction::StoreExcl { event, .. }
                | SemanticAction::AtomicRmw { event, .. }
                | SemanticAction::AtomicCmpxchg { event, .. }
                    if releases(event.request().ordering) =>
                {
                    return Self::Release;
                }
                _ => {}
            }
            if let Some(descriptor) = action.intrinsic_descriptor() {
                if descriptor.identity.name == MARKER_INTRINSIC && descriptor.identity.revision == 0
                {
                    return if rlcs_enabled {
                        ReleaseScopeHint::from_encoding(word).map_or(Self::Other, Self::Hint)
                    } else {
                        Self::Other
                    };
                }
                if let OpaqueMemoryBehavior::Events(events) = &descriptor.memory
                    && events.iter().any(|event| {
                        matches!(
                            event.kind,
                            MemoryEventKind::Write
                                | MemoryEventKind::StoreExclusive
                                | MemoryEventKind::ReadModifyWrite
                                | MemoryEventKind::CompareExchange
                        ) && releases(event.ordering)
                    })
                {
                    return Self::Release;
                }
            }
        }
        Self::Other
    }
}

/// A guest-resolved match between SLBND and SRLS in one PE's program order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierScopeMatch {
    pub boundary: usize,
    pub scope_release: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessorTrace<'a> {
    pub pe: u32,
    pub instructions: &'a [ScopeInstruction],
    pub scopes: &'a [BarrierScopeMatch],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProgramPoint {
    pub pe: u32,
    pub instruction: usize,
}

/// Keep each reason for an ordering relationship until after scope filtering.
/// A dependency, a separate barrier, or a release-before-acquire rule can
/// independently require the same pair of effects to be ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderingCause {
    PriorToRelease,
    ThroughDmb(ProgramPoint),
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeError {
    DuplicateProcessor(u32),
    InvalidBoundary(ProgramPoint),
    InvalidScopeRelease(ProgramPoint),
    InvalidTarget(ProgramPoint),
    DuplicateTarget(ProgramPoint),
}

impl std::fmt::Display for ScopeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateProcessor(pe) => write!(f, "duplicate trace for PE {pe}"),
            Self::InvalidBoundary(point) => write!(f, "invalid SLBND at {point:?}"),
            Self::InvalidScopeRelease(point) => write!(f, "invalid SRLS at {point:?}"),
            Self::InvalidTarget(point) => write!(f, "missing release or DMB at {point:?}"),
            Self::DuplicateTarget(point) => write!(f, "multiple scopes for {point:?}"),
        }
    }
}
impl std::error::Error for ScopeError {}

/// Validated bounds for suppressing documented causes of ordering edges.
/// Base barrier/access rules, graph closure, and cross-PE communication are
/// supplied by the concurrency model using this filter.
#[derive(Debug, Default)]
pub struct ReleaseScopes {
    targets: BTreeMap<ProgramPoint, (usize, ScopeInstruction)>,
}

impl ReleaseScopes {
    pub fn resolve(traces: &[ProcessorTrace<'_>]) -> Result<Self, ScopeError> {
        let mut scopes = Self::default();
        let mut processors = BTreeSet::new();
        for trace in traces {
            if !processors.insert(trace.pe) {
                return Err(ScopeError::DuplicateProcessor(trace.pe));
            }
            let point = |instruction| ProgramPoint {
                pe: trace.pe,
                instruction,
            };
            for scope in trace.scopes {
                if scope.boundary >= scope.scope_release
                    || trace.instructions.get(scope.boundary)
                        != Some(&ScopeInstruction::Hint(ReleaseScopeHint::Boundary))
                {
                    return Err(ScopeError::InvalidBoundary(point(scope.boundary)));
                }
                if !matches!(
                    trace.instructions.get(scope.scope_release),
                    Some(ScopeInstruction::Hint(ReleaseScopeHint::Release { .. }))
                ) {
                    return Err(ScopeError::InvalidScopeRelease(point(scope.scope_release)));
                }
                let target = point(scope.scope_release + 1);
                let operation = match trace.instructions.get(target.instruction) {
                    Some(operation @ (ScopeInstruction::Release | ScopeInstruction::Dmb)) => {
                        *operation
                    }
                    _ => return Err(ScopeError::InvalidTarget(target)),
                };
                if scopes
                    .targets
                    .insert(target, (scope.boundary, operation))
                    .is_some()
                {
                    return Err(ScopeError::DuplicateTarget(target));
                }
            }
        }
        Ok(scopes)
    }

    /// Whether a base ordering edge retains this particular cause. Apply
    /// this before forming the union and transitive closure of the relations.
    pub fn retains(&self, before: ProgramPoint, after: ProgramPoint, cause: OrderingCause) -> bool {
        let (target, operation) = match cause {
            OrderingCause::PriorToRelease => (after, ScopeInstruction::Release),
            OrderingCause::ThroughDmb(dmb) if dmb.instruction < after.instruction => {
                (dmb, ScopeInstruction::Dmb)
            }
            _ => return true,
        };
        if before.pe != target.pe || after.pe != target.pe {
            return true;
        }
        self.targets
            .get(&target)
            .is_none_or(|&(boundary, actual)| actual != operation || before.instruction >= boundary)
    }
}
