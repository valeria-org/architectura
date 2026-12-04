//! The explicit data-access acquire and release clauses of Arm's
//! Barrier-ordered-before relation.

use super::release_scope::{OrderingCause, ProgramPoint, ReleaseScopes};
use architectura_core::{MemoryAccessClass, MemoryAccessRequest, MemoryEventKind, MemoryOrdering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccessOrder {
    Ordinary,
    RcscAcquire,
    RcpcAcquire,
    Release,
}

/// A completed plain load or store from an A64 data-memory trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataAccess {
    point: ProgramPoint,
    order: AccessOrder,
}

impl DataAccess {
    pub(crate) fn implicit_tag_read(point: ProgramPoint) -> Self {
        Self {
            point,
            order: AccessOrder::Ordinary,
        }
    }

    /// Project an explicit A64 read or write. The caller supplies its program
    /// point after resolving guards, execution faults and access occurrence.
    /// Other classes, including unresolved limited-region ordering and
    /// combined read-modify-write effects, need their own model clauses.
    pub fn from_request(
        point: ProgramPoint,
        kind: MemoryEventKind,
        request: &MemoryAccessRequest,
    ) -> Option<Self> {
        if request.class != MemoryAccessClass::NormalData {
            return None;
        }
        let order = match (kind, request.ordering) {
            (
                MemoryEventKind::Read | MemoryEventKind::Write,
                MemoryOrdering::Unordered | MemoryOrdering::Relaxed,
            ) => AccessOrder::Ordinary,
            (MemoryEventKind::Read, MemoryOrdering::Acquire) => AccessOrder::RcscAcquire,
            (MemoryEventKind::Read, MemoryOrdering::AcquirePerLocation) => AccessOrder::RcpcAcquire,
            (MemoryEventKind::Write, MemoryOrdering::Release) => AccessOrder::Release,
            _ => return None,
        };
        Some(Self { point, order })
    }
}

/// Independent reasons for an explicit data-access pair to be ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseAcquireCause {
    FollowingAcquire,
    PriorToRelease,
    ReleaseBeforeRcscAcquire,
}

/// Direct release/acquire causes between two accesses in program order. Form
/// their union with the model's other rules before taking transitive closure.
/// A single pair can have both following-acquire and prior-to-release causes.
pub fn direct_causes(
    before: DataAccess,
    after: DataAccess,
    release_scopes: &ReleaseScopes,
) -> impl Iterator<Item = ReleaseAcquireCause> {
    use ReleaseAcquireCause::*;

    let causes = if before.point.pe == after.point.pe
        && before.point.instruction < after.point.instruction
    {
        [
            matches!(
                before.order,
                AccessOrder::RcscAcquire | AccessOrder::RcpcAcquire
            )
            .then_some(FollowingAcquire),
            (after.order == AccessOrder::Release
                && release_scopes.retains(
                    before.point,
                    after.point,
                    OrderingCause::PriorToRelease,
                ))
            .then_some(PriorToRelease),
            (before.order == AccessOrder::Release && after.order == AccessOrder::RcscAcquire)
                .then_some(ReleaseBeforeRcscAcquire),
        ]
    } else {
        [None; 3]
    };
    causes.into_iter().flatten()
}
