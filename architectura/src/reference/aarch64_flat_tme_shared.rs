//! Bounded multi-PE flat TME with one shared publication owner.
//!
//! Arm DDI0617 A.a §B1.4 and C1. The initial executable profile retires
//! immutable code one scheduled PE at a time. Its register roles rule out
//! data, address, and control dependencies from memory, which the ordinary
//! scalar execution report does not yet carry across instructions.
use std::collections::BTreeMap;

use architectura_core::{
    AddrSpace, LimitExceeded, MemoryAccessRequest, MemoryEndian, ResourceKind, ResourceLimits,
};

use crate::arm64::{
    ordering::observation::{
        tme::{CommitInterval, Projection, ProjectionError, Verdict},
        ObservationCandidate, ObservationEdge, ObservationEvent, ObservationId, ObservationKind,
        ObservationLocation, VisibilityViolation,
    },
    release_scope::ProgramPoint,
    tme::Instruction,
};
use crate::reference::{BitVector, ExecutionEvent, ExecutionOutcome};

use super::{PeState, PreparedStep, Ram, Registers, Step, StepError};

const MEMORY_CONFLICT: u64 = (1 << 17) | (1 << 15);

/// The shared profile permits X19 as the immutable data address base,
/// X0–X7 as immutable store inputs, and X20–X27 as load-only destinations.
/// TME status and CBZ/CBNZ use X8–X15. TME destinations can also be XZR.
/// Each PE's immutable code and the shared concrete data region are disjoint.
/// All PEs use the same permission policy and have independent registers.
pub struct PeProgram {
    pub code_base: u64,
    pub entry: u64,
    pub words: Vec<u32>,
    pub registers: Registers,
}

/// Retired architectural transition and, on a memory-conflict abort, a frozen
/// candidate graph. Its observation IDs refer to the included diagnostic
/// history, which never becomes part of the executable committed history.
#[derive(Debug)]
pub struct SharedStep {
    pub retirement: Step,
    pub conflict: Option<Box<RejectedCandidate>>,
}

#[derive(Debug)]
pub struct RejectedCandidate {
    pub history: History,
    pub projection: Projection,
}

#[derive(Debug)]
pub enum SharedStepError {
    Execution(StepError),
    InvalidPe(u32),
    InvalidProgram(u32),
    InvalidMachine,
    OutsideCode { pe: u32, pc: u64 },
    OutOfProfile { pe: u32, word: u32 },
    Limit(LimitExceeded),
    Observation(ProjectionError),
    InvalidProvenance(&'static str),
    OrderingRejected(Box<RejectedCandidate>),
}

impl From<StepError> for SharedStepError {
    fn from(error: StepError) -> Self {
        Self::Execution(error)
    }
}

impl From<LimitExceeded> for SharedStepError {
    fn from(error: LimitExceeded) -> Self {
        Self::Limit(error)
    }
}

impl From<ProjectionError> for SharedStepError {
    fn from(error: ProjectionError) -> Self {
        Self::Observation(error)
    }
}

/// Append-only resolved witness. Numeric values are diagnostic while exact
/// write IDs fix each already committed read's source.
#[derive(Clone, Debug, Default)]
pub struct History {
    events: Vec<ObservationEvent>,
    coherence: Vec<ObservationId>,
    reads_from: Vec<ObservationEdge>,
    intervals: Vec<CommitInterval>,
}

impl History {
    pub fn candidate(&self) -> ObservationCandidate<'_> {
        ObservationCandidate {
            events: &self.events,
            coherence: &self.coherence,
            reads_from: &self.reads_from,
            atomic_pairs: &[],
            // Fixed address/data registers and branch roles ensure the shared
            // profile needs no unresolved instruction-local ordering causes.
            hardware_required: &[],
        }
    }

    pub fn intervals(&self) -> &[CommitInterval] {
        &self.intervals
    }

    fn append(
        &mut self,
        effects: &[ByteEffect],
        interval: Option<CommitInterval>,
    ) -> Result<BTreeMap<usize, ObservationId>, SharedStepError> {
        let first = self.events.len();
        let mut final_writes = BTreeMap::new();
        for (index, effect) in effects.iter().enumerate() {
            let id = ObservationId(self.events.len());
            match (effect.event.kind, effect.source) {
                (ObservationKind::ExplicitWrite, None) => {
                    self.coherence.push(id);
                    final_writes.insert(effect.offset, id);
                }
                (ObservationKind::ExplicitRead, Some(source)) => {
                    let source = match source {
                        Source::Committed(id) if id.0 < first => id,
                        Source::Pending(prior) if prior < index => ObservationId(first + prior),
                        _ => {
                            return Err(SharedStepError::InvalidProvenance(
                                "read source is not earlier",
                            ));
                        }
                    };
                    let write = self.events[source.0];
                    if write.kind != ObservationKind::ExplicitWrite
                        || write.value != effect.event.value
                        || write.location != effect.event.location
                    {
                        return Err(SharedStepError::InvalidProvenance(
                            "read source disagrees with observed byte",
                        ));
                    }
                    self.reads_from.push(ObservationEdge::new(source, id));
                }
                _ => {
                    return Err(SharedStepError::InvalidProvenance(
                        "invalid byte effect kind or source",
                    ));
                }
            }
            self.events.push(effect.event);
        }
        if let Some(interval) = interval {
            self.intervals.push(interval);
        }
        Ok(final_writes)
    }
}

#[derive(Clone, Copy)]
enum Source {
    Committed(ObservationId),
    Pending(usize),
}

#[derive(Clone, Copy)]
struct ByteEffect {
    offset: usize,
    event: ObservationEvent,
    source: Option<Source>,
}

struct Pending {
    start: ProgramPoint,
    effects: Vec<ByteEffect>,
    final_writes: BTreeMap<usize, usize>,
}

impl Pending {
    fn new(start: ProgramPoint) -> Self {
        Self {
            start,
            effects: Vec::new(),
            final_writes: BTreeMap::new(),
        }
    }

    fn append(&mut self, effects: Vec<ByteEffect>) {
        let first = self.effects.len();
        self.final_writes
            .extend(effects.iter().enumerate().filter_map(|(index, effect)| {
                (effect.event.kind == ObservationKind::ExplicitWrite)
                    .then_some((effect.offset, first + index))
            }));
        self.effects.extend(effects);
    }
}

struct Pe {
    state: PeState,
    code_base: u64,
    words: Vec<u32>,
    ordinal: usize,
    pending: Option<Pending>,
}

impl Pe {
    fn word(&self, pe: u32) -> Result<u32, SharedStepError> {
        let pc = self.state.pc;
        pc.checked_sub(self.code_base)
            .filter(|offset| offset % 4 == 0)
            .and_then(|offset| usize::try_from(offset / 4).ok())
            .and_then(|index| self.words.get(index))
            .copied()
            .ok_or(SharedStepError::OutsideCode { pe, pc })
    }
}

/// One owner schedules multiple independently checkpointed PEs and owns all
/// accesses to the shared flat RAM. Returning the write batch and selecting
/// the new version IDs happen in the same exclusive `&mut self` transition.
/// Resource and unsupported-order failures preserve this owner for retry.
pub struct SharedFlatTme {
    ram: Ram,
    pes: Vec<Pe>,
    versions: Vec<ObservationId>,
    history: History,
    limits: ResourceLimits,
}

impl SharedFlatTme {
    pub fn new(
        base: u64,
        bytes: Vec<u8>,
        writable: bool,
        programs: Vec<PeProgram>,
        limits: ResourceLimits,
    ) -> Result<Self, SharedStepError> {
        if programs.len() < 2 || u32::try_from(programs.len()).is_err() {
            return Err(SharedStepError::InvalidMachine);
        }
        limits.check(
            ResourceKind::IrEvents,
            bytes.len().max(programs.len()) as u64,
        )?;
        let program_size = programs.iter().fold(0u64, |total, program| {
            total.saturating_add(program.words.len() as u64)
        });
        limits.check(ResourceKind::ProgramOps, program_size)?;
        let ram = Ram::new(base, bytes, writable)?;
        let data_end = ram.base + ram.bytes.len() as u64;
        let mut pes = Vec::with_capacity(programs.len());
        for (index, program) in programs.into_iter().enumerate() {
            let invalid = || SharedStepError::InvalidProgram(index as u32);
            let size = (program.words.len() as u64)
                .checked_mul(4)
                .ok_or_else(invalid)?;
            let end = program.code_base.checked_add(size).ok_or_else(invalid)?;
            if program.code_base & 3 != 0
                || program.entry < program.code_base
                || program.entry >= end
                || (program.code_base < data_end && ram.base < end && ram.base != data_end)
            {
                return Err(invalid());
            }
            pes.push(Pe {
                state: PeState::new(program.entry, program.registers)?,
                code_base: program.code_base,
                words: program.words,
                ordinal: 0,
                pending: None,
            });
        }
        let events: Vec<_> = ram
            .bytes
            .iter()
            .copied()
            .enumerate()
            .map(|(offset, value)| ObservationEvent {
                point: None,
                location: ObservationLocation::Data(base + offset as u64),
                kind: ObservationKind::ExplicitWrite,
                value,
                single_copy_atomic: None,
            })
            .collect();
        let versions: Vec<_> = (0..events.len()).map(ObservationId).collect();
        let history = History {
            events,
            coherence: versions.clone(),
            ..History::default()
        };
        Ok(Self {
            ram,
            pes,
            versions,
            history,
            limits,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.ram.bytes
    }
    pub fn history(&self) -> &History {
        &self.history
    }
    pub fn pc(&self, pe: u32) -> Option<u64> {
        self.pes.get(pe as usize).map(|pe| pe.state.pc)
    }
    pub fn depth(&self, pe: u32) -> Option<u8> {
        self.pes.get(pe as usize).map(|pe| pe.state.depth())
    }
    pub fn registers(&self, pe: u32) -> Option<&Registers> {
        self.pes.get(pe as usize).map(|pe| &pe.state.registers)
    }

    pub fn step(&mut self, pe: u32) -> Result<SharedStep, SharedStepError> {
        let index = pe as usize;
        let current = self.pes.get(index).ok_or(SharedStepError::InvalidPe(pe))?;
        let word = current.word(pe)?;
        let form = admit(word).ok_or(SharedStepError::OutOfProfile { pe, word })?;
        let point = ProgramPoint {
            pe,
            instruction: current.ordinal,
        };
        let next_ordinal = current
            .ordinal
            .checked_add(1)
            .ok_or(SharedStepError::InvalidMachine)?;
        let mut next = current.state.clone();
        let prepared = next.prepare_step(word, &self.ram)?;
        let retirement = &prepared.retirement;

        let (effects, interval) = match retirement {
            Step::Speculative { observation, .. } => {
                if !prepared.publication.is_empty() {
                    return Err(SharedStepError::InvalidProvenance(
                        "speculative instruction prepared a RAM publication",
                    ));
                }
                let effects = self.record(
                    point,
                    form,
                    observation.as_deref(),
                    current.pending.as_ref(),
                )?;
                self.check_growth(effects.len() + usize::from(current.pending.is_none()))?;
                let current = &mut self.pes[index];
                current
                    .pending
                    .get_or_insert_with(|| Pending::new(point))
                    .append(effects);
                current.state = next;
                current.ordinal = next_ordinal;
                return Ok(SharedStep {
                    retirement: prepared.retirement,
                    conflict: None,
                });
            }
            Step::Committed { .. } => {
                let pending =
                    current
                        .pending
                        .as_ref()
                        .ok_or(SharedStepError::InvalidProvenance(
                            "commit has no pending interval",
                        ))?;
                (
                    pending.effects.clone(),
                    Some(CommitInterval {
                        start: pending.start,
                        commit: point,
                    }),
                )
            }
            Step::Aborted { .. } | Step::Fault(_) => (Vec::new(), None),
            Step::Retired { observation } => {
                let effects = self.record(point, form, observation.as_deref(), None)?;
                self.check_growth(effects.len())?;
                (effects, None)
            }
        };

        if effects.is_empty() && interval.is_none() {
            if !prepared.publication.is_empty() {
                return Err(SharedStepError::InvalidProvenance(
                    "publication lacks resolved memory effects",
                ));
            }
            self.install_pe(index, next, next_ordinal);
            return Ok(SharedStep {
                retirement: prepared.retirement,
                conflict: None,
            });
        }
        self.publish_candidate(index, next, next_ordinal, prepared, &effects, interval)
    }

    fn install_pe(&mut self, index: usize, state: PeState, ordinal: usize) {
        let pe = &mut self.pes[index];
        pe.state = state;
        pe.ordinal = ordinal;
        pe.pending = None;
    }

    fn check_growth(&self, extra: usize) -> Result<(), SharedStepError> {
        let committed =
            (self.history.events.len() as u64).saturating_add(self.history.intervals.len() as u64);
        let pending = self
            .pes
            .iter()
            .filter_map(|pe| pe.pending.as_ref())
            .fold(0u64, |total, tx| {
                total.saturating_add(1 + tx.effects.len() as u64)
            });
        self.limits.check(
            ResourceKind::IrEvents,
            committed
                .saturating_add(pending)
                .saturating_add(extra as u64),
        )?;
        Ok(())
    }

    fn publish_candidate(
        &mut self,
        index: usize,
        next: PeState,
        ordinal: usize,
        prepared: PreparedStep,
        effects: &[ByteEffect],
        interval: Option<CommitInterval>,
    ) -> Result<SharedStep, SharedStepError> {
        let mut history = self.history.clone();
        let versions = history.append(effects, interval)?;
        if prepared.publication.len() != versions.len()
            || prepared.publication.iter().any(|(offset, byte)| {
                versions
                    .get(offset)
                    .is_none_or(|id| history.events[id.0].value != *byte)
            })
        {
            return Err(SharedStepError::InvalidProvenance(
                "prepared stores differ from resolved final versions",
            ));
        }
        let projection =
            history
                .candidate()
                .analyze_flat_tme(history.intervals(), None, &self.limits)?;
        if matches!(&projection.verdict, Verdict::Consistent) {
            // Everything recoverably fallible is complete. These writes are
            // already in range and this owner cannot yield or call out here.
            self.ram.publish(prepared.publication);
            for (offset, id) in versions {
                self.versions[offset] = id;
            }
            self.history = history;
            self.install_pe(index, next, ordinal);
            return Ok(SharedStep {
                retirement: prepared.retirement,
                conflict: None,
            });
        }
        // A structurally valid fixed witness can fail external visibility
        // at any graph phase (DDI0617 §B1.4 RZRBP). The accepted prefix was
        // left intact and only this outer transaction's events and interval
        // were appended. Other ordinary violations describe inconsistent
        // execution facts, not an external-visibility cycle.
        let architectural_conflict = interval.is_some()
            && matches!(
                &projection.verdict,
                Verdict::OrdinaryViolation(VisibilityViolation::OrderedBeforeCycle)
                    | Verdict::CommitBoundaryCycle(_)
                    | Verdict::TransactionalObservationCycle(_)
            );
        let rejected = Box::new(RejectedCandidate {
            history,
            projection,
        });
        if architectural_conflict {
            // Only a cycle introduced by this outer candidate can reach
            // this rollback. Ordinary publications have no TSTART to fail.
            let mut rollback = self.pes[index].state.clone();
            let outer =
                rollback
                    .transaction
                    .continuation()
                    .ok_or(SharedStepError::InvalidProvenance(
                        "memory conflict has no outer continuation",
                    ))?;
            let retirement = rollback.abort(outer, MEMORY_CONFLICT, None);
            self.install_pe(index, rollback, ordinal);
            Ok(SharedStep {
                retirement,
                conflict: Some(rejected),
            })
        } else {
            Err(SharedStepError::OrderingRejected(rejected))
        }
    }

    fn record(
        &self,
        point: ProgramPoint,
        form: Form,
        outcome: Option<&ExecutionOutcome>,
        pending: Option<&Pending>,
    ) -> Result<Vec<ByteEffect>, SharedStepError> {
        let Some(access) = checked_access(form, outcome)? else {
            return Ok(Vec::new());
        };
        let first = access
            .address
            .low_u64()
            .checked_sub(self.ram.base)
            .and_then(|offset| usize::try_from(offset).ok())
            .filter(|offset| {
                offset
                    .checked_add(access.width)
                    .is_some_and(|end| end <= self.ram.bytes.len())
            })
            .ok_or(SharedStepError::InvalidProvenance(
                "effect lies outside backing RAM",
            ))?;
        let mut effects = Vec::with_capacity(access.width);
        for (delta, value) in access.value.low_u64().to_le_bytes()[..access.width]
            .iter()
            .copied()
            .enumerate()
        {
            let offset = first + delta;
            let event = ObservationEvent {
                point: Some(point),
                location: ObservationLocation::Data(self.ram.base + offset as u64),
                kind: access.kind,
                value,
                // Arm ARM M.d B2.2.1: one aligned scalar GPR access is SCA.
                // This per-instruction identity is not a transaction ID.
                single_copy_atomic: Some(0),
            };
            let source = if access.kind == ObservationKind::ExplicitRead {
                let (source, write) = if let Some((tx, id)) =
                    pending.and_then(|tx| tx.final_writes.get(&offset).map(|&id| (tx, id)))
                {
                    (Source::Pending(id), tx.effects[id].event)
                } else {
                    let id = self.versions[offset];
                    (Source::Committed(id), self.history.events[id.0])
                };
                if write.kind != ObservationKind::ExplicitWrite
                    || write.location != event.location
                    || write.value != value
                {
                    return Err(SharedStepError::InvalidProvenance(
                        "executed value disagrees with byte version",
                    ));
                }
                Some(source)
            } else {
                None
            };
            effects.push(ByteEffect {
                offset,
                event,
                source,
            });
        }
        Ok(effects)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    Inert,
    Load,
    Store,
}

fn admit(word: u32) -> Option<Form> {
    let tme_register = |destination| (8..=15).contains(&destination) || destination == 31;
    if let Some(instruction) = Instruction::from_word(word) {
        return match instruction {
            Instruction::Start { destination } | Instruction::Test { destination } => {
                tme_register(destination).then_some(Form::Inert)
            }
            Instruction::Commit | Instruction::Cancel { .. } => Some(Form::Inert),
        };
    }
    if word >> 16 == 0
        || word == 0xd503_201f
        || word & 0xffe0_001f == 0xd420_0000
        || word & 0xfc00_0000 == 0x1400_0000
        || word & 0x7e00_0000 == 0x3400_0000 && (8..=15).contains(&(word & 31))
    {
        return Some(Form::Inert);
    }
    if word & 0x3f80_0000 != 0x3900_0000 || word >> 5 & 31 != 19 {
        return None;
    }
    let reg = word & 31;
    match (word >> 22 & 1, reg) {
        (0, 0..=7) => Some(Form::Store),
        (1, 20..=27) => Some(Form::Load),
        _ => None,
    }
}

struct Access<'a> {
    kind: ObservationKind,
    address: &'a BitVector,
    value: &'a BitVector,
    width: usize,
}

fn checked_access(
    form: Form,
    outcome: Option<&ExecutionOutcome>,
) -> Result<Option<Access<'_>>, SharedStepError> {
    let invalid = || {
        SharedStepError::InvalidProvenance("checked instruction did not emit the admitted effect")
    };
    let mut observation = None;
    for event in outcome.into_iter().flat_map(|outcome| &outcome.events) {
        let (kind, address, request, value): (
            ObservationKind,
            &BitVector,
            &MemoryAccessRequest,
            &BitVector,
        ) = match event {
            ExecutionEvent::MemoryLoad {
                address,
                request,
                value,
            } if form == Form::Load => (ObservationKind::ExplicitRead, address, request, value),
            ExecutionEvent::MemoryStore(delta) if form == Form::Store => (
                ObservationKind::ExplicitWrite,
                &delta.address,
                &delta.request,
                &delta.value,
            ),
            ExecutionEvent::RegisterRead { .. } | ExecutionEvent::RegisterWrite(_) => continue,
            ExecutionEvent::Opaque {
                effects: Some(effects),
                memory_trace: None,
                fault: None,
                ..
            } if effects.memory.is_empty()
                && effects.reservation_clears.is_empty()
                && effects.reservation_establishes.is_empty() =>
            {
                continue;
            }
            _ => return Err(invalid()),
        };
        let width = usize::from(request.data_width_bits / 8);
        if observation.is_some()
            || !matches!(request.data_width_bits, 8 | 16 | 32 | 64)
            || request.address_space != AddrSpace::Data
            || request.endian != MemoryEndian::Little
            || address.bits() != 64
            || value.bits() != request.data_width_bits
            || address.low_u64() & (width as u64 - 1) != 0
        {
            return Err(invalid());
        }
        observation = Some(Access {
            kind,
            address,
            value,
            width,
        });
    }
    if (form == Form::Inert) != observation.is_none()
        || outcome.is_some_and(|outcome| {
            outcome.unreported_memory_effects
                || !outcome.arm64_asimd_memory_attempts.is_empty()
                || !outcome.arm64_translation_attempts.is_empty()
        })
    {
        return Err(invalid());
    }
    Ok(observation)
}
