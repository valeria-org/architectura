//! Apple TSO preserved-program-order causes for a resolved AArch64 candidate.
//!
//! Apple documents selecting the mode per thread with ACTLR.TSOEN. The
//! ordering overlay follows the M1/M2 compound artifact's tso-ppo.cat,
//! compound.cat and prelude.cat at e97e3941582749c9924312999228c7e6632a9c83.
//! The caller resolves the mode for the whole candidate and the Normal data
//! location/phase of each included effect. The separately selected M1/M2
//! profile follows apple-ppo.cat and compound-apple.cat at the same revision.
//! Translation, other memory types, and runtime mode transitions are outside
//! both Apple projections.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Bound::Excluded,
};

use architectura_core::{
    FenceAccess, FenceCompletion, FenceKind, FenceRequest, MemoryAccessClass, MemoryOrdering,
    ResourceKind,
};

use super::{
    Access, Facts, GraphBuilder, MemoryEffect, ObservationCause, ObservationEdge, ObservationError,
    ObservationId, ObservationKind, ObservationLocation, ProgramPoint, VisibilityViolation,
};

/// ACTLR_EL1.EnTSO in the Apple XNU register definitions.
pub const ACTLR_TSOEN: u64 = 1 << 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DmbOption {
    Sy,
    Ish,
}

/// One completed DMB SY or DMB ISH. The original word provides the option:
/// the shared FenceRequest currently normalizes the DMB scope and domain.
#[derive(Clone, Copy, Debug)]
pub struct FullDmb {
    point: ProgramPoint,
    option: DmbOption,
}

impl FullDmb {
    pub fn from_completion(point: ProgramPoint, word: u32, request: &FenceRequest) -> Option<Self> {
        let option = match word {
            0xd503_3fbf => DmbOption::Sy,
            0xd503_3bbf => DmbOption::Ish,
            _ => return None,
        };
        (request.kind == FenceKind::Memory
            && request.access == FenceAccess::ReadsAndWrites
            && request.completion == FenceCompletion::OrderingOnly
            && request.ordering == MemoryOrdering::AcquireRelease)
            .then_some(Self { point, option })
    }

    #[cfg(feature = "reference")]
    pub fn from_execution(
        point: ProgramPoint,
        word: u32,
        event: &crate::reference::ExecutionEvent,
    ) -> Option<Self> {
        let crate::reference::ExecutionEvent::InstructionFence(request) = event else {
            return None;
        };
        Self::from_completion(point, word, request)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LockKind {
    Swap,
    Add,
    CompareExchange { equal: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LseForm {
    Swap,
    Add,
    CompareExchange,
}

impl LseForm {
    /// September 2026 Arm SWP, LDADD (including STADD), and CAS families.
    /// The masks include the byte and halfword forms and ignore A/R bits.
    fn from_word(word: u32) -> Option<Self> {
        match (word & 0x3f20_fc00, word & 0x3fa0_7c00) {
            (0x3820_8000, _) => Some(Self::Swap),
            (0x3820_0000, _) => Some(Self::Add),
            (_, 0x08a0_7c00) => Some(Self::CompareExchange),
            _ => None,
        }
    }

    fn width_bytes(word: u32) -> usize {
        1 << (word >> 30)
    }
}

/// Byte IDs for one resolved indivisible LSE operation. An embedding that
/// supplies a witness owns the link to the original instruction and the
/// concrete atomic outcome, including a failed CAS's actual writeback.
/// Candidate atomic pairs are cross-checked byte by byte.
#[derive(Clone, Copy, Debug)]
pub struct LockedAccess<'a> {
    point: ProgramPoint,
    word: u32,
    kind: LockKind,
    reads: &'a [ObservationId],
    writes: &'a [ObservationId],
}

impl<'a> LockedAccess<'a> {
    pub fn from_witness(
        point: ProgramPoint,
        word: u32,
        comparison_equal: Option<bool>,
        reads: &'a [ObservationId],
        writes: &'a [ObservationId],
    ) -> Option<Self> {
        let kind = match (LseForm::from_word(word)?, comparison_equal) {
            (LseForm::Swap, None) => LockKind::Swap,
            (LseForm::Add, None) => LockKind::Add,
            (LseForm::CompareExchange, Some(equal)) => LockKind::CompareExchange { equal },
            _ => return None,
        };
        let width = LseForm::width_bytes(word);
        let write_count_valid = writes.len() == width
            || writes.is_empty() && kind == (LockKind::CompareExchange { equal: false });
        (reads.len() == width && write_count_valid).then_some(Self {
            point,
            word,
            kind,
            reads,
            writes,
        })
    }

    /// The checked atomic trace carries an indivisible operation. The
    /// reference emitter's sequential fallback, exclusive transfers, and
    /// ordinary load/store events supply no such record.
    #[cfg(feature = "reference")]
    pub fn from_execution(
        point: ProgramPoint,
        word: u32,
        event: &crate::reference::ExecutionEvent,
        reads: &'a [ObservationId],
        writes: &'a [ObservationId],
    ) -> Option<Self> {
        use crate::reference::{AtomicMemoryOperation, ExecutionEvent};
        use architectura_core::{AtomicOp, ReservationAction};

        let ExecutionEvent::MemoryAtomic {
            request,
            operation,
            observed,
            write,
            ..
        } = event
        else {
            return None;
        };
        if request.data_width_bits as usize != 8 * LseForm::width_bytes(word)
            || request.reservation != ReservationAction::None
            || write.is_none() != writes.is_empty()
        {
            return None;
        }
        let equal = match (LseForm::from_word(word)?, operation) {
            (
                LseForm::Swap,
                AtomicMemoryOperation::ReadModifyWrite {
                    op: AtomicOp::Xchg, ..
                },
            )
            | (
                LseForm::Add,
                AtomicMemoryOperation::ReadModifyWrite {
                    op: AtomicOp::Add, ..
                },
            ) => None,
            (LseForm::CompareExchange, AtomicMemoryOperation::CompareExchange { expected, .. }) => {
                let equal = expected == observed;
                if !equal && write.as_ref().is_some_and(|delta| &delta.value != observed) {
                    return None;
                }
                Some(equal)
            }
            _ => return None,
        };
        Self::from_witness(point, word, equal, reads, writes)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cause {
    ProgramOrder,
    FullDmb {
        barrier: ProgramPoint,
        option: DmbOption,
    },
    IntoLockedRead {
        instruction: ProgramPoint,
        operation: LockKind,
    },
    OutOfLockedWrite {
        instruction: ProgramPoint,
        operation: LockKind,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceError {
    NormalData(ObservationId),
    FullDmb(ProgramPoint),
    LockedAccess(ProgramPoint),
    AcquireRead(ObservationId),
    LoadBarrier(ProgramPoint),
    CasRead(ObservationId),
}

impl std::fmt::Display for EvidenceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NormalData(id) => {
                write!(formatter, "invalid Normal data member {id:?} for Apple TSO")
            }
            Self::FullDmb(point) => write!(
                formatter,
                "invalid completed full DMB evidence at {point:?}"
            ),
            Self::LockedAccess(point) => {
                write!(formatter, "invalid indivisible LSE evidence at {point:?}")
            }
            Self::AcquireRead(id) => {
                write!(
                    formatter,
                    "invalid measured acquire read evidence for {id:?}"
                )
            }
            Self::LoadBarrier(point) => {
                write!(
                    formatter,
                    "invalid measured load barrier evidence at {point:?}"
                )
            }
            Self::CasRead(id) => {
                write!(
                    formatter,
                    "missing or inconsistent measured scalar CAS evidence for {id:?}"
                )
            }
        }
    }
}

impl std::error::Error for EvidenceError {}

/// Apple TSO evidence for a fixed choice of execution mode per PE.
///
/// Include only explicitly resolved Normal data phases in normal_data. Guest
/// effects outside that selection retain their existing Arm ordering. Initial
/// writes and implicit effects never belong to this list.
pub struct Projection<'a> {
    pub tso_pes: &'a BTreeSet<u32>,
    pub normal_data: &'a [ObservationId],
    pub completed_dmbs: &'a [FullDmb],
    pub locked_accesses: &'a [LockedAccess<'a>],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AcquireKind {
    Rcsc,
    Rcpc,
}

/// One byte of a completed Normal-data read with effective acquire ordering.
#[derive(Clone, Copy, Debug)]
pub struct AcquireRead {
    read: ObservationId,
    point: ProgramPoint,
    kind: AcquireKind,
}

impl AcquireRead {
    /// For an AMO, supply the resolved read-phase request, including the
    /// effective comparison-failure ordering when applicable.
    pub fn from_effect(read: ObservationId, phase: MemoryEffect<'_>) -> Option<Self> {
        let Access::Read(request) = phase.access else {
            return None;
        };
        if request.class != MemoryAccessClass::NormalData {
            return None;
        }
        let kind = match request.ordering {
            MemoryOrdering::Acquire => AcquireKind::Rcsc,
            MemoryOrdering::AcquirePerLocation => AcquireKind::Rcpc,
            _ => return None,
        };
        Some(Self {
            read,
            point: phase.point,
            kind,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LoadBarrierOption {
    DmbLd,
    DmbIshld,
    DsbLd,
    DsbIshld,
}

/// A checked load barrier. The original word identifies the prelude.cat
/// option even when the shared fence contract normalizes the domain.
#[derive(Clone, Copy, Debug)]
pub struct LoadBarrier {
    point: ProgramPoint,
    option: LoadBarrierOption,
}

impl LoadBarrier {
    pub fn from_completion(point: ProgramPoint, word: u32, request: &FenceRequest) -> Option<Self> {
        if request.kind != FenceKind::Memory
            || request.access != FenceAccess::Reads
            || request.ordering != MemoryOrdering::Acquire
        {
            return None;
        }
        use FenceCompletion::{Aarch64DataSynchronization, OrderingOnly};
        let option = match (word, request.completion) {
            (0xd503_3dbf, OrderingOnly) => LoadBarrierOption::DmbLd,
            (0xd503_39bf, OrderingOnly) => LoadBarrierOption::DmbIshld,
            (0xd503_3d9f, Aarch64DataSynchronization { .. }) => LoadBarrierOption::DsbLd,
            (0xd503_399f, Aarch64DataSynchronization { .. }) => LoadBarrierOption::DsbIshld,
            _ => return None,
        };
        Some(Self { point, option })
    }

    #[cfg(feature = "reference")]
    pub fn from_execution(
        point: ProgramPoint,
        word: u32,
        event: &crate::reference::ExecutionEvent,
    ) -> Option<Self> {
        let crate::reference::ExecutionEvent::InstructionFence(request) = event else {
            return None;
        };
        Self::from_completion(point, word, request)
    }
}

/// Identifies a completed scalar CAS read byte independently of whether it
/// has a corresponding atomic write phase.
#[derive(Clone, Copy, Debug)]
pub struct CasRead {
    read: ObservationId,
    point: ProgramPoint,
    word: u32,
}

impl CasRead {
    pub fn from_instruction(read: ObservationId, point: ProgramPoint, word: u32) -> Option<Self> {
        (LseForm::from_word(word) == Some(LseForm::CompareExchange)).then_some(Self {
            read,
            point,
            word,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MeasuredCause {
    /// A1: a store and later acquire read of the same location.
    SameLocationAcquire(AcquireKind),
    /// A2: a store and later data access separated by the named load barrier.
    AcrossLoadBarrier {
        barrier: ProgramPoint,
        option: LoadBarrierOption,
    },
    /// A3: a read and later write in program order.
    ReadBeforeWrite,
}

/// Additional evidence for the measured M1/M2 profile on the Normal data
/// selected by `Projection`. Include the complete executed acquire and
/// load-barrier evidence and every scalar CAS read byte in that selection in
/// either mode. CAS reads must have their own `LockedAccess` witnesses.
///
/// The Arm part still requires the earlier-access to release-write order and
/// the order from an acquire-release AMO's write to later data accesses
/// (arm-ppo.cat's `range([A]; amo; [L]); po`). Supply resolved edges absent
/// from the plain phase projection through `ObservationCandidate::hardware_required`.
/// The CAT applies A1 to both modes. The authors tested LDAXR for A1 only in
/// TSO mode, and did not establish the model for other hardware generations.
pub struct MeasuredProjection<'a> {
    pub acquire_reads: &'a [AcquireRead],
    pub load_barriers: &'a [LoadBarrier],
    pub cas_reads: &'a [CasRead],
}

struct MeasuredFacts {
    acquires: BTreeMap<ObservationId, AcquireKind>,
    barriers: BTreeMap<ProgramPoint, LoadBarrierOption>,
}

impl MeasuredFacts {
    fn new(
        facts: &Facts<'_>,
        projection: &Projection<'_>,
        measured: &MeasuredProjection<'_>,
        normal: &BTreeSet<ObservationId>,
        graph: &mut GraphBuilder<'_>,
    ) -> Result<Self, ObservationError> {
        use ObservationError::AppleTso;

        let is_normal_read = |read: ObservationId, point| {
            normal.contains(&read)
                && facts.events.get(read.0).is_some_and(|event| {
                    event.kind == ObservationKind::ExplicitRead && event.point == Some(point)
                })
        };
        let mut acquires = BTreeMap::new();
        for acquire in measured.acquire_reads {
            graph.step()?;
            if !is_normal_read(acquire.read, acquire.point)
                || acquires.insert(acquire.read, acquire.kind).is_some()
            {
                return Err(AppleTso(EvidenceError::AcquireRead(acquire.read)));
            }
        }

        let mut barriers = BTreeMap::new();
        for barrier in measured.load_barriers {
            graph.step()?;
            if barriers.insert(barrier.point, barrier.option).is_some() {
                return Err(AppleTso(EvidenceError::LoadBarrier(barrier.point)));
            }
        }
        if !barriers.is_empty() {
            for point in normal
                .iter()
                .filter_map(|id| facts.events[id.0].point)
                .chain(projection.completed_dmbs.iter().map(|dmb| dmb.point))
            {
                graph.step()?;
                if barriers.contains_key(&point) {
                    return Err(AppleTso(EvidenceError::LoadBarrier(point)));
                }
            }
        }

        let mut cas_reads = BTreeMap::new();
        for cas in measured.cas_reads {
            graph.step()?;
            if !is_normal_read(cas.read, cas.point)
                || cas_reads.insert(cas.read, (cas.point, cas.word)).is_some()
            {
                return Err(AppleTso(EvidenceError::CasRead(cas.read)));
            }
        }
        for access in projection.locked_accesses {
            graph.step()?;
            if matches!(access.kind, LockKind::CompareExchange { .. }) {
                for &read in access.reads {
                    graph.step()?;
                    if cas_reads.remove(&read) != Some((access.point, access.word)) {
                        return Err(AppleTso(EvidenceError::CasRead(read)));
                    }
                    if facts.atomic_writes[read.0].is_none() {
                        graph.violate(VisibilityViolation::AppleM1M2CasWithoutWriteback(read));
                    }
                }
            }
        }
        if let Some((&read, _)) = cas_reads.first_key_value() {
            return Err(AppleTso(EvidenceError::CasRead(read)));
        }
        Ok(Self { acquires, barriers })
    }
}

pub(super) fn project(
    facts: &Facts<'_>,
    projection: &Projection<'_>,
    measured: Option<&MeasuredProjection<'_>>,
    graph: &mut GraphBuilder<'_>,
) -> Result<(), ObservationError> {
    use EvidenceError::{FullDmb, LockedAccess, NormalData};
    use ObservationError::AppleTso;

    let measured_events = measured.map_or(0, |proof| {
        (proof.acquire_reads.len() as u64)
            .saturating_add(proof.load_barriers.len() as u64)
            .saturating_add(proof.cas_reads.len() as u64)
    });
    graph.limits.check(
        ResourceKind::IrEvents,
        (projection.tso_pes.len() as u64)
            .saturating_add(projection.normal_data.len() as u64)
            .saturating_add(projection.completed_dmbs.len() as u64)
            .saturating_add(projection.locked_accesses.len() as u64)
            .saturating_add(measured_events),
    )?;
    let mut fences = BTreeMap::new();
    for barrier in projection.completed_dmbs {
        graph.step()?;
        if fences.insert(barrier.point, barrier.option).is_some() {
            return Err(AppleTso(FullDmb(barrier.point)));
        }
    }
    let mut normal = BTreeSet::new();
    let mut effects = Vec::new();
    for &id in projection.normal_data {
        graph.step()?;
        let event = facts
            .events
            .get(id.0)
            .copied()
            .ok_or(AppleTso(NormalData(id)))?;
        let point = event.point.ok_or(AppleTso(NormalData(id)))?;
        if !matches!(event.location, ObservationLocation::Data(_))
            || !event.is_explicit()
            || !normal.insert(id)
        {
            return Err(AppleTso(NormalData(id)));
        }
        if fences.contains_key(&point) {
            return Err(AppleTso(FullDmb(point)));
        }
        if measured.is_some() || projection.tso_pes.contains(&point.pe) {
            effects.push((point, id, event.kind));
        }
    }
    let mut locks = BTreeMap::new();
    let mut lock_points = BTreeSet::new();
    for access in projection.locked_accesses {
        graph.work(1 + access.reads.len() as u64 + access.writes.len() as u64)?;
        let error = AppleTso(LockedAccess(access.point));
        if !lock_points.insert(access.point) || fences.contains_key(&access.point) {
            return Err(error);
        }
        let mut read_locations = BTreeSet::new();
        let mut writes: BTreeSet<_> = access.writes.iter().copied().collect();
        if writes.len() != access.writes.len() {
            return Err(error);
        }
        for &read in access.reads {
            let Some(event) = facts.events.get(read.0).filter(|event| {
                event.point == Some(access.point)
                    && event.kind == ObservationKind::ExplicitRead
                    && normal.contains(&read)
            }) else {
                return Err(error);
            };
            if !read_locations.insert(event.location) {
                return Err(error);
            }
            if let Some(write) = facts.atomic_writes[read.0] {
                let matched = writes.remove(&write)
                    && normal.contains(&write)
                    && facts.events[write.0].point == Some(access.point)
                    && (access.kind != (LockKind::CompareExchange { equal: false })
                        || facts.events[write.0].value == event.value);
                if !matched {
                    return Err(error);
                }
                locks.insert(write, access.kind);
            } else if !access.writes.is_empty() {
                return Err(error);
            }
            locks.insert(read, access.kind);
        }
        if !writes.is_empty() {
            return Err(error);
        }
    }

    let measured = measured
        .map(|proof| MeasuredFacts::new(facts, projection, proof, &normal, graph))
        .transpose()?;
    effects.sort_unstable_by_key(|&(point, id, _)| (point, id));
    for (index, &(from, before, before_kind)) in effects.iter().enumerate() {
        let tso = projection.tso_pes.contains(&from.pe);
        for &(to, after, after_kind) in &effects[index + 1..] {
            graph.step()?;
            if from.pe != to.pe {
                break;
            }
            if from == to {
                continue;
            }

            let edge = ObservationEdge::new(before, after);
            let before_write = before_kind == ObservationKind::ExplicitWrite;
            let after_read = after_kind == ObservationKind::ExplicitRead;
            if tso {
                let mut add = |cause| graph.add(edge, ObservationCause::AppleTso(cause));
                if before_write && after_read {
                    if let Some(&operation) = locks.get(&before) {
                        add(Cause::OutOfLockedWrite {
                            instruction: from,
                            operation,
                        })?;
                    }
                    if let Some(&operation) = locks.get(&after) {
                        add(Cause::IntoLockedRead {
                            instruction: to,
                            operation,
                        })?;
                    }
                } else {
                    add(Cause::ProgramOrder)?;
                }
                for (&barrier, &option) in fences.range((Excluded(from), Excluded(to))) {
                    add(Cause::FullDmb { barrier, option })?;
                }
            }

            if let Some(measured) = &measured {
                let mut add = |cause| graph.add(edge, ObservationCause::AppleM1M2(cause));
                if before_write {
                    if let Some(&acquire) = measured.acquires.get(&after)
                        && facts.events[before.0].location == facts.events[after.0].location
                    {
                        add(MeasuredCause::SameLocationAcquire(acquire))?;
                    }
                    for (&barrier, &option) in
                        measured.barriers.range((Excluded(from), Excluded(to)))
                    {
                        add(MeasuredCause::AcrossLoadBarrier { barrier, option })?;
                    }
                } else if !after_read {
                    add(MeasuredCause::ReadBeforeWrite)?;
                }
            }
        }
    }
    Ok(())
}
