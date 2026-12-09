//! Direct A64 ordering causes for explicit data accesses and implicit reads
//! of allocation tags. A guest supplies executed program points and resolved
//! address dependencies. The causes can join a larger observer-order model.

use super::address_dependency::AddressDependencyRules;
use super::release_acquire::{self, DataAccess, ReleaseAcquireCause};
use super::release_scope::{OrderingCause, ProgramPoint, ReleaseScopes};
use architectura_core::{
    FenceAccess, FenceCompletion, FenceKind, FenceRequest, MemoryAccessRequest, MemoryEventKind,
};

pub mod dependencies;
pub mod fetch;
pub mod gcs;
#[cfg(feature = "reference")]
pub mod mops;

pub mod observation;
pub mod speculation;
pub mod translation_scope;

/// A memory effect that occurred, after the caller has resolved access guards
/// and distinct read and write phases. An allocation-tag check produces an
/// implicit read only when the guest actually performs it.
#[derive(Clone, Copy, Debug)]
pub enum Access<'a> {
    Read(&'a MemoryAccessRequest),
    Write(&'a MemoryAccessRequest),
    ImplicitTagRead,
}

impl Access<'_> {
    fn release_acquire(self, point: ProgramPoint) -> Option<DataAccess> {
        match self {
            Self::Read(request) => DataAccess::from_request(point, MemoryEventKind::Read, request),
            Self::Write(request) => {
                DataAccess::from_request(point, MemoryEventKind::Write, request)
            }
            Self::ImplicitTagRead => Some(DataAccess::implicit_tag_read(point)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryEffect<'a> {
    pub point: ProgramPoint,
    pub access: Access<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BarrierKind {
    Dmb,
    Dsb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriorAccesses {
    All,
    Read,
    Write,
}

/// The ordering part of an executed DMB or DSB from a checked A64 lift.
/// Completion and maintenance use the separate `FenceRequest` contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Barrier {
    point: ProgramPoint,
    kind: BarrierKind,
    prior: PriorAccesses,
}

impl Barrier {
    pub fn from_request(point: ProgramPoint, request: &FenceRequest) -> Option<Self> {
        let kind = match (request.kind, request.completion) {
            (FenceKind::Memory, FenceCompletion::OrderingOnly) => BarrierKind::Dmb,
            (FenceKind::Memory, FenceCompletion::Aarch64DataSynchronization { .. }) => {
                BarrierKind::Dsb
            }
            _ => return None,
        };
        let prior = match request.access {
            FenceAccess::ReadsAndWrites => PriorAccesses::All,
            FenceAccess::Reads => PriorAccesses::Read,
            FenceAccess::Writes => PriorAccesses::Write,
            _ => return None,
        };
        Some(Self { point, kind, prior })
    }

    fn orders(self, before: Access<'_>, after: Access<'_>) -> bool {
        match self.prior {
            PriorAccesses::All => true,
            PriorAccesses::Read => match before {
                Access::Read(request) => !request.aarch64_load_barrier_read_excluded,
                Access::ImplicitTagRead => true,
                Access::Write(_) => false,
            },
            PriorAccesses::Write => {
                matches!(before, Access::Write(_))
                    && (self.kind == BarrierKind::Dsb || matches!(after, Access::Write(_)))
            }
        }
    }
}

/// Each cause is retained separately until a consumer combines relations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectOrderingCause {
    AddressDependency,
    Dependency(dependencies::DependencyCause),
    ReleaseAcquire(ReleaseAcquireCause),
    ThroughDmb(ProgramPoint),
    ThroughDsb(ProgramPoint),
    /// The Arm C25582 intrinsic edge from a MOPS read to a write of the same VA.
    MopsSameVirtualAddress,
}

pub struct OrderingProjection<'a> {
    pub address_dependencies: AddressDependencyRules,
    pub release_scopes: &'a ReleaseScopes,
}

impl OrderingProjection<'_> {
    /// Project the direct dependency, release/acquire, and memory-barrier
    /// causes from ArmARM-M.d-concurrency, with the selected LDNP rule and
    /// guest-resolved release scopes. Supply the resolved address dependency
    /// between these exact effects, including an implicit tag read as a possible
    /// target. Other relations, such as intrinsic
    /// instruction ordering, translation, and cross-PE communication, can
    /// contribute their own causes before taking transitive closure.
    pub fn direct_causes(
        &self,
        before: MemoryEffect<'_>,
        after: MemoryEffect<'_>,
        address_dependency: bool,
        barriers: impl IntoIterator<Item = Barrier>,
    ) -> Vec<DirectOrderingCause> {
        use DirectOrderingCause::*;

        let mut causes = Vec::new();
        if !precedes(before.point, after.point) {
            return causes;
        }

        if address_dependency && matches!(before.access, Access::Read(_)) {
            let retains = match after.access {
                Access::Read(request) => self
                    .address_dependencies
                    .retains_direct_read_dependency(request),
                Access::Write(_) | Access::ImplicitTagRead => true,
            };
            if retains {
                causes.push(AddressDependency);
            }
        }
        if let Some((before, after)) = before
            .access
            .release_acquire(before.point)
            .zip(after.access.release_acquire(after.point))
        {
            causes.extend(
                release_acquire::direct_causes(before, after, self.release_scopes)
                    .map(ReleaseAcquire),
            );
        }
        for barrier in barriers {
            if precedes(before.point, barrier.point)
                && precedes(barrier.point, after.point)
                && barrier.orders(before.access, after.access)
            {
                match barrier.kind {
                    BarrierKind::Dmb
                        if self.release_scopes.retains(
                            before.point,
                            after.point,
                            OrderingCause::ThroughDmb(barrier.point),
                        ) =>
                    {
                        causes.push(ThroughDmb(barrier.point))
                    }
                    BarrierKind::Dmb => {}
                    BarrierKind::Dsb => causes.push(ThroughDsb(barrier.point)),
                }
            }
        }
        causes
    }
}

fn precedes(before: ProgramPoint, after: ProgramPoint) -> bool {
    before.pe == after.pe && before.instruction < after.instruction
}
