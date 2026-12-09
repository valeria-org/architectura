//! Resolved instruction-fetch, context-barrier, and instruction-cache causes.

use super::{dependencies::EffectPoint, precedes};
use architectura_core::{FenceAccess, FenceCompletion, FenceKind, FenceRequest};
use std::collections::{BTreeMap, BTreeSet};

/// An executed context boundary. `OtherExceptionEntry` covers the CAT's
/// `EXC-ENTRY \ SVC` class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstructionBoundary {
    Isb,
    SupervisorCallEntry,
    /// An actual A64 service call or BRK entry. With ExS and EIS=0 the
    /// instruction does not impose a fetch barrier.
    CallOrBreakpointEntry,
    OtherExceptionEntry,
    ExceptionReturn,
}

impl InstructionBoundary {
    pub fn from_request(request: &FenceRequest) -> Option<Self> {
        (request.kind == FenceKind::InstructionSynchronization
            && request.access == FenceAccess::InstructionFetch
            && request.completion == FenceCompletion::SynchronizeInstructionStream)
            .then_some(Self::Isb)
    }
}

/// Effective exception synchronization controls at the boundary's EL.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextSynchronization {
    exs: bool,
    eis: bool,
    eos: bool,
}

impl ContextSynchronization {
    /// Use the target EL's SCTLR on entry and the returning EL's SCTLR on exit.
    pub const fn from_registers(mmfr0_el1: u64, sctlr: u64) -> Option<Self> {
        match mmfr0_el1 >> 44 & 15 {
            0 => Some(Self {
                exs: false,
                eis: false,
                eos: false,
            }),
            1 => Some(Self {
                exs: true,
                eis: sctlr & (1 << 22) != 0,
                eos: sctlr & (1 << 11) != 0,
            }),
            _ => None,
        }
    }

    pub const fn synchronizes_context(self, boundary: InstructionBoundary) -> bool {
        match boundary {
            InstructionBoundary::Isb => true,
            InstructionBoundary::SupervisorCallEntry
            | InstructionBoundary::CallOrBreakpointEntry
            | InstructionBoundary::OtherExceptionEntry => {
                !self.exs || self.eis
            }
            InstructionBoundary::ExceptionReturn => !self.exs || self.eos,
        }
    }

    /// ArmARM-M.d-concurrency's IFB class. Its non-SVC exception entries
    /// can carry an IFB even when the entry does not synchronize context.
    pub const fn is_instruction_fetch_barrier(self, boundary: InstructionBoundary) -> bool {
        matches!(boundary, InstructionBoundary::OtherExceptionEntry)
            || self.synchronizes_context(boundary)
    }
}

/// Effective instruction-to-data coherence for the modeled scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheCoherence {
    CleanAndInvalidate,
    Invalidate,
    Coherent,
}

impl CacheCoherence {
    pub const fn from_registers(ctr_el0: u64, clidr_el1: u64) -> Option<Self> {
        let idc = ctr_el0 & (1 << 28) != 0;
        let dic = ctr_el0 & (1 << 29) != 0;
        let loc = clidr_el1 >> 24 & 7;
        let louis = clidr_el1 >> 21 & 7;
        let louu = clidr_el1 >> 27 & 7;
        let effective_idc = idc || loc == 0 || (louis == 0 && louu == 0);
        match (dic, idc, effective_idc) {
            (true, false, _) => None,
            (true, true, _) => Some(Self::Coherent),
            (false, _, true) => Some(Self::Invalidate),
            (false, _, false) => Some(Self::CleanAndInvalidate),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchEvent {
    InstructionRead,
    /// The intrinsic `B` decision receiving the instruction bits.
    Decision,
    ConditionalBranch,
    ExplicitRead,
    ExplicitWrite,
    HardwareUpdate,
    ContextBoundary(InstructionBoundary, ContextSynchronization),
    InvalidateInstructionCache,
    CleanDataToPou,
    Other,
}

impl FetchEvent {
    fn is_ifb(self) -> bool {
        matches!(self, Self::ContextBoundary(kind, controls)
            if controls.is_instruction_fetch_barrier(kind))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FetchEdge {
    pub before: EffectPoint,
    pub after: EffectPoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IfbDependencyKind {
    Control,
    PickControl,
    Address,
    PickAddress,
}

/// A resolved explicit-read dependency to a conditional branch or an
/// explicit memory effect before an instruction fetch barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct IfbDependency {
    pub edge: FetchEdge,
    pub kind: IfbDependencyKind,
}

/// The caller supplies instruction-internal and system relations between
/// actual events. IC-after and DC-after are resolved with the cache scopes
/// and candidate choices that apply to the execution.
#[derive(Default)]
pub struct FetchRelations<'a> {
    pub intrinsic_data: &'a [FetchEdge],
    pub intrinsic_control: &'a [FetchEdge],
    pub ifb_dependencies: &'a [IfbDependency],
    pub dsb_ordered_before: &'a [FetchEdge],
    /// Oriented candidate relation. Fetch-to-IC feeds IC-ob and IC-to-fetch
    /// feeds IC-ca. Each candidate assigns one direction to a matching pair.
    pub ic_after: &'a [FetchEdge],
    /// Oriented maintenance-to-write or write-to-maintenance relation.
    pub dc_after: &'a [FetchEdge],
    pub coherence_after: &'a [FetchEdge],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum InstructionCacheHazardVia {
    Dsb(EffectPoint),
    InstructionBarrier {
        invalidate: EffectPoint,
        barrier: EffectPoint,
    },
    CoherenceAfter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FetchCause {
    ProgramOrder,
    Intrinsic {
        decision: EffectPoint,
        data_after_control: Option<EffectPoint>,
    },
    InstructionBarrier {
        barrier: EffectPoint,
        dependency: Option<IfbDependency>,
    },
    InstructionCacheHazard {
        later_fetch: EffectPoint,
        via: InstructionCacheHazardVia,
    },
    InstructionCacheObservation,
    DataCacheObservation,
    InstructionCacheCoherence {
        fetch: EffectPoint,
        write: EffectPoint,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchError {
    DuplicateEffect(EffectPoint),
    MissingEffect(EffectPoint),
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateEffect(point) => write!(f, "duplicate fetch-model effect at {point:?}"),
            Self::MissingEffect(point) => write!(f, "missing fetch-model effect at {point:?}"),
        }
    }
}

impl std::error::Error for FetchError {}

pub struct FetchProjection<'a> {
    events: BTreeMap<EffectPoint, FetchEvent>,
    relations: FetchRelations<'a>,
    cache: CacheCoherence,
}

impl<'a> FetchProjection<'a> {
    pub fn new(
        events: impl IntoIterator<Item = (EffectPoint, FetchEvent)>,
        relations: FetchRelations<'a>,
        cache: CacheCoherence,
    ) -> Result<Self, FetchError> {
        let mut projection = Self {
            events: BTreeMap::new(),
            relations,
            cache,
        };
        for (point, kind) in events {
            if projection.events.insert(point, kind).is_some() {
                return Err(FetchError::DuplicateEffect(point));
            }
        }
        let relations = &projection.relations;
        for edge in relations
            .intrinsic_data
            .iter()
            .copied()
            .chain(relations.intrinsic_control.iter().copied())
            .chain(
                relations
                    .ifb_dependencies
                    .iter()
                    .map(|dependency| dependency.edge),
            )
            .chain(relations.dsb_ordered_before.iter().copied())
            .chain(relations.ic_after.iter().copied())
            .chain(relations.dc_after.iter().copied())
            .chain(relations.coherence_after.iter().copied())
        {
            projection.effect(edge.before)?;
            projection.effect(edge.after)?;
        }
        Ok(projection)
    }

    /// Direct causes from the represented fetch and maintenance relations.
    /// Preserve these reasons until the consumer combines its edge sets.
    pub fn direct_causes(
        &self,
        before: EffectPoint,
        after: EffectPoint,
    ) -> Result<BTreeSet<FetchCause>, FetchError> {
        let source = self.effect(before)?;
        let target = self.effect(after)?;
        let mut causes = BTreeSet::new();
        if source == FetchEvent::InstructionRead {
            if target != FetchEvent::InstructionRead && po(before, after) {
                causes.insert(FetchCause::ProgramOrder);
            }
            if before.instruction == after.instruction {
                self.intrinsic_causes(before, after, &mut causes);
            }
            self.ic_hazards(before, after, &mut causes);
        }
        self.ifb_causes(before, after, &mut causes);
        self.cache_observations(before, after, &mut causes);
        self.ic_coherence(before, after, &mut causes);
        Ok(causes)
    }

    fn intrinsic_causes(
        &self,
        before: EffectPoint,
        after: EffectPoint,
        causes: &mut BTreeSet<FetchCause>,
    ) {
        for data in self.relations.intrinsic_data.iter().filter(|edge| {
            edge.before == before
                && edge.after.instruction == before.instruction
                && self.events[&edge.after] == FetchEvent::Decision
        }) {
            for control in self.relations.intrinsic_control.iter().filter(|edge| {
                edge.before == data.after && edge.after.instruction == before.instruction
            }) {
                if control.after == after {
                    causes.insert(FetchCause::Intrinsic {
                        decision: data.after,
                        data_after_control: None,
                    });
                }
                if self.relations.intrinsic_data.contains(&FetchEdge {
                    before: control.after,
                    after,
                }) {
                    causes.insert(FetchCause::Intrinsic {
                        decision: data.after,
                        data_after_control: Some(control.after),
                    });
                }
            }
        }
    }

    fn dsb_prefixes(
        &self,
        before: EffectPoint,
        after: EffectPoint,
    ) -> impl Iterator<Item = EffectPoint> + '_ {
        self.relations
            .dsb_ordered_before
            .iter()
            .filter_map(move |edge| {
                (edge.before == before
                    && po(before, edge.after)
                    && po(edge.after, after)
                    && self.events[&edge.after].is_ifb())
                .then_some(edge.after)
            })
    }

    fn ifb_causes(
        &self,
        before: EffectPoint,
        after: EffectPoint,
        causes: &mut BTreeSet<FetchCause>,
    ) {
        for barrier in self.dsb_prefixes(before, after) {
            causes.insert(FetchCause::InstructionBarrier {
                barrier,
                dependency: None,
            });
        }
        if self.events[&before] != FetchEvent::ExplicitRead {
            return;
        }
        for dependency in self
            .relations
            .ifb_dependencies
            .iter()
            .copied()
            .filter(|dependency| {
                dependency.edge.before == before && po(before, dependency.edge.after)
            })
        {
            let via = dependency.edge.after;
            let applies = match dependency.kind {
                IfbDependencyKind::Control | IfbDependencyKind::PickControl => {
                    self.events[&via] == FetchEvent::ConditionalBranch
                }
                IfbDependencyKind::Address | IfbDependencyKind::PickAddress => {
                    matches!(
                        self.events[&via],
                        FetchEvent::ExplicitRead | FetchEvent::ExplicitWrite
                    )
                }
            };
            if !applies {
                continue;
            }
            for (&barrier, &event) in &self.events {
                if event.is_ifb() && po(via, barrier) && po(barrier, after) {
                    causes.insert(FetchCause::InstructionBarrier {
                        barrier,
                        dependency: Some(dependency),
                    });
                }
            }
        }
    }

    fn ic_hazards(
        &self,
        before: EffectPoint,
        after: EffectPoint,
        causes: &mut BTreeSet<FetchCause>,
    ) {
        for (&later_fetch, &event) in &self.events {
            if event != FetchEvent::InstructionRead || !po(before, later_fetch) {
                continue;
            }
            for edge in self
                .relations
                .ic_after
                .iter()
                .filter(|edge| edge.before == later_fetch)
            {
                let invalidate = edge.after;
                if self.events[&invalidate] != FetchEvent::InvalidateInstructionCache {
                    continue;
                }
                if self.dsb_orders(invalidate, after) {
                    causes.insert(FetchCause::InstructionCacheHazard {
                        later_fetch,
                        via: InstructionCacheHazardVia::Dsb(invalidate),
                    });
                }
                for barrier in self.dsb_prefixes(invalidate, after) {
                    causes.insert(FetchCause::InstructionCacheHazard {
                        later_fetch,
                        via: InstructionCacheHazardVia::InstructionBarrier {
                            invalidate,
                            barrier,
                        },
                    });
                }
            }
            if self.cache == CacheCoherence::Coherent && self.ca_orders(later_fetch, after) {
                causes.insert(FetchCause::InstructionCacheHazard {
                    later_fetch,
                    via: InstructionCacheHazardVia::CoherenceAfter,
                });
            }
        }
    }

    fn ic_coherence(
        &self,
        before: EffectPoint,
        after: EffectPoint,
        causes: &mut BTreeSet<FetchCause>,
    ) {
        use CacheCoherence::*;

        if self.cache == Coherent {
            if self.ca_orders(before, after) {
                causes.insert(FetchCause::InstructionCacheCoherence {
                    fetch: before,
                    write: after,
                });
            }
            return;
        }
        if self.events[&before] != FetchEvent::InvalidateInstructionCache {
            return;
        }
        for link in self
            .relations
            .ic_after
            .iter()
            .filter(|edge| edge.before == before)
        {
            let fetch = link.after;
            for coherence in self
                .relations
                .coherence_after
                .iter()
                .filter(|edge| edge.before == fetch)
            {
                let write = coherence.after;
                if !self.ca_orders(fetch, write) {
                    continue;
                }
                let endpoint = match self.cache {
                    Invalidate => write == after,
                    CleanAndInvalidate => {
                        self.events[&write] == FetchEvent::ExplicitWrite
                            && self.events[&after] == FetchEvent::CleanDataToPou
                            && self.relations.dc_after.contains(&FetchEdge {
                                before: write,
                                after,
                            })
                    }
                    Coherent => unreachable!("handled coherent cache"),
                };
                if endpoint {
                    causes.insert(FetchCause::InstructionCacheCoherence { fetch, write });
                }
            }
        }
    }

    fn cache_observations(
        &self,
        before: EffectPoint,
        after: EffectPoint,
        causes: &mut BTreeSet<FetchCause>,
    ) {
        use FetchEvent::*;
        let edge = FetchEdge { before, after };
        let roles = (self.events[&before], self.events[&after]);
        if matches!(
            roles,
            (InstructionRead, InvalidateInstructionCache)
                | (InvalidateInstructionCache, InstructionRead)
        ) && self.relations.ic_after.contains(&edge)
        {
            causes.insert(FetchCause::InstructionCacheObservation);
        }
        if matches!(
            roles,
            (CleanDataToPou, ExplicitWrite) | (ExplicitWrite, CleanDataToPou)
        ) && self.relations.dc_after.contains(&edge)
        {
            causes.insert(FetchCause::DataCacheObservation);
        }
    }

    fn dsb_orders(&self, before: EffectPoint, after: EffectPoint) -> bool {
        self.events[&after] != FetchEvent::InstructionRead
            && po(before, after)
            && self
                .relations
                .dsb_ordered_before
                .contains(&FetchEdge { before, after })
    }

    fn ca_orders(&self, fetch: EffectPoint, write: EffectPoint) -> bool {
        self.events[&fetch] == FetchEvent::InstructionRead
            && matches!(
                self.events[&write],
                FetchEvent::ExplicitWrite | FetchEvent::HardwareUpdate
            )
            && self.relations.coherence_after.contains(&FetchEdge {
                before: fetch,
                after: write,
            })
    }

    fn effect(&self, point: EffectPoint) -> Result<FetchEvent, FetchError> {
        self.events
            .get(&point)
            .copied()
            .ok_or(FetchError::MissingEffect(point))
    }
}

fn po(before: EffectPoint, after: EffectPoint) -> bool {
    precedes(before.instruction, after.instruction)
}
