//! Resolved data, allocation-tag and translation communication in the Arm A64 model.
//!
//! An execution supplies a reads-from choice for each read, a coherence order
//! for each location, and the hardware-required edges of its executed effects.
//! Location and single-copy atomic membership are resolved by the guest. The
//! graph implements the communication, explicit hazards, and visibility and
//! atomicity constraints for these effects in ArmARM-M.d-concurrency.

use super::{
    dependencies::{
        DependencyCause, DependencyError, DependencyProjection, EffectPoint, Provenance,
    },
    Access, Barrier, DirectOrderingCause, MemoryEffect, OrderingProjection,
};
use crate::arm64::release_scope::ProgramPoint;
use architectura_core::{LimitExceeded, ResourceKind, ResourceLimits};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub mod apple_tso;
mod bbm;
mod invalidation;
mod read_group;
mod search;
pub mod tme;
mod translation;
#[cfg(feature = "reference")]
mod walk;
pub use bbm::BreakBeforeMakeProjection;
pub use invalidation::TranslationScopePair;
pub use read_group::DescriptorReadGroup;
pub use search::{
    ObservationSearch, ObservationSearchError, ObservationSearchResult, ObservationWitness,
};
pub use translation::TranslationProjection;
#[cfg(feature = "reference")]
pub use walk::{append_stage1_walk, TranslationWalkError};

/// Index of one effect in the candidate's event list. Distinct effects of an
/// instruction retain different IDs even when they share a program point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ObservationId(pub usize);

/// One byte in physical memory, the tag of a translated granule, or an effect
/// without a memory location.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ObservationLocation {
    Data(u64),
    AllocationTag(u64),
    NonMemory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationKind {
    ExplicitRead,
    ExplicitWrite,
    ImplicitTagRead,
    TranslationTableRead,
    HardwareUpdate,
    TranslationFault { tlb_uncacheable: bool },
    TranslationInvalidation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObservationEvent {
    /// `None` represents an initial write without an executing PE.
    pub point: Option<ProgramPoint>,
    pub location: ObservationLocation,
    pub kind: ObservationKind,
    /// Observed memory value, or zero for an effect without a memory location.
    pub value: u8,
    /// Shared identifier for the explicit members of one SCA access. Its
    /// namespace is local to this dynamic instruction.
    pub single_copy_atomic: Option<u32>,
}

impl ObservationEvent {
    pub fn from_effect(
        effect: MemoryEffect<'_>,
        location: ObservationLocation,
        value: u8,
        single_copy_atomic: Option<u32>,
    ) -> Self {
        let kind = match effect.access {
            Access::Read(_) => ObservationKind::ExplicitRead,
            Access::Write(_) => ObservationKind::ExplicitWrite,
            Access::ImplicitTagRead => ObservationKind::ImplicitTagRead,
        };
        Self {
            point: Some(effect.point),
            location,
            kind,
            value,
            single_copy_atomic,
        }
    }

    fn is_write(self) -> bool {
        matches!(
            self.kind,
            ObservationKind::ExplicitWrite | ObservationKind::HardwareUpdate
        )
    }

    fn is_read(self) -> bool {
        matches!(
            self.kind,
            ObservationKind::ExplicitRead
                | ObservationKind::ImplicitTagRead
                | ObservationKind::TranslationTableRead
        )
    }

    fn is_explicit(self) -> bool {
        matches!(
            self.kind,
            ObservationKind::ExplicitRead | ObservationKind::ExplicitWrite
        )
    }

    fn is_explicit_or_tag(self) -> bool {
        self.is_explicit() || self.kind == ObservationKind::ImplicitTagRead
    }

    fn same_pe(self, other: Self) -> bool {
        self.point.map(|point| point.pe) == other.point.map(|point| point.pe)
    }

    fn precedes(self, other: Self) -> bool {
        matches!((self.point, other.point), (Some(before), Some(after))
            if before.pe == after.pe && before.instruction < after.instruction)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ObservationEdge {
    pub before: ObservationId,
    pub after: ObservationId,
}

impl ObservationEdge {
    pub const fn new(before: ObservationId, after: ObservationId) -> Self {
        Self { before, after }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ObservationCause {
    AppleTso(apple_tso::Cause),
    AppleM1M2(apple_tso::MeasuredCause),
    HardwareRequired,
    AtomicPair,
    LocalMemoryWriteSuccessor,
    ExternalReadsFrom,
    ExternalCoherence,
    ExternalFromRead,
    ExternalTagReadsFrom,
    ExternalTagFromRead,
    ExplicitHazard,
    TranslationReadsFrom,
    HardwareUpdateCoherenceAfter,
    UncacheableTranslationFromRead,
    TranslationInvalidationCoherenceAfter,
    TranslationIntrinsic,
    TranslationInvalidationHazard,
    TranslationThroughDsb,
    TranslationThroughDmb,
    TranslationThroughIfb,
    EnhancedTranslationFault,
    TranslationLocalSuccessor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ObservationOrder {
    pub edge: ObservationEdge,
    pub cause: ObservationCause,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisibilityViolation {
    ReadFromFutureWrite(ObservationEdge),
    TagReadFromFutureWrite(ObservationEdge),
    CoherenceReversesWrites(ObservationEdge),
    ReadBeforeLocalWrite(ObservationEdge),
    TagReadBeforeLocalWrite(ObservationEdge),
    InterveningAtomicWrite {
        pair: ObservationEdge,
        write: ObservationId,
    },
    TornDescriptorRead {
        reads_from: ObservationEdge,
        coherence_after: ObservationEdge,
    },
    OrderedBeforeCycle,
    /// A captured scalar CAS read has no atomic write in the M1/M2 profile.
    AppleM1M2CasWithoutWriteback(ObservationId),
    InvalidationOrderReversesLocalRequirement(ObservationEdge),
}

#[derive(Debug)]
pub enum ObservationError {
    Limit(LimitExceeded),
    InvalidEvent(ObservationId),
    InvalidCoherence(ObservationId),
    InvalidReadsFrom(ObservationEdge),
    ReadWithoutSource(ObservationId),
    InvalidAtomicPair(ObservationEdge),
    InvalidHardwareEdge(ObservationEdge),
    InvalidTranslationIntrinsic(ObservationEdge),
    InvalidTranslationInvalidation(ObservationEdge),
    InvalidTranslationAlias(ObservationEdge),
    InvalidTranslationContext(ObservationEdge),
    InvalidDescriptorReadGroup(ObservationId),
    MissingTranslationProjection(ObservationId),
    InvalidDescriptorEffect(ObservationId),
    InvalidBreakBeforeMakeScope(ObservationEdge),
    ProjectionCount { events: usize, effects: usize },
    InvalidProjectedEffect(ObservationId),
    Dependency(DependencyError),
    AppleTso(apple_tso::EvidenceError),
}

impl From<LimitExceeded> for ObservationError {
    fn from(error: LimitExceeded) -> Self {
        Self::Limit(error)
    }
}

impl std::fmt::Display for ObservationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use ObservationError::*;
        match self {
            Limit(error) => error.fmt(formatter),
            InvalidEvent(event) => write!(formatter, "invalid memory observation {event:?}"),
            InvalidCoherence(event) => write!(formatter, "invalid coherence rank for {event:?}"),
            InvalidReadsFrom(edge) => write!(formatter, "invalid reads-from edge {edge:?}"),
            ReadWithoutSource(event) => write!(formatter, "memory read {event:?} has no source"),
            InvalidAtomicPair(edge) => write!(formatter, "invalid atomic pair {edge:?}"),
            InvalidHardwareEdge(edge) => {
                write!(formatter, "invalid hardware-required edge {edge:?}")
            }
            InvalidTranslationIntrinsic(edge) => {
                write!(formatter, "invalid translation-intrinsic edge {edge:?}")
            }
            InvalidTranslationInvalidation(edge) => {
                write!(formatter, "invalid translation-invalidation edge {edge:?}")
            }
            InvalidTranslationAlias(edge) => {
                write!(formatter, "invalid translated-address alias {edge:?}")
            }
            InvalidTranslationContext(edge) => {
                write!(formatter, "invalid same-translation-context pair {edge:?}")
            }
            InvalidDescriptorReadGroup(first) => {
                write!(
                    formatter,
                    "invalid descriptor read group starting at {first:?}"
                )
            }
            MissingTranslationProjection(event) => {
                write!(formatter, "missing translation projection for {event:?}")
            }
            InvalidDescriptorEffect(event) => {
                write!(
                    formatter,
                    "invalid break-before-make descriptor effect {event:?}"
                )
            }
            InvalidBreakBeforeMakeScope(edge) => {
                write!(formatter, "invalid break-before-make scope {edge:?}")
            }
            ProjectionCount { events, effects } => {
                write!(formatter, "{events} events and {effects} projected slots")
            }
            InvalidProjectedEffect(event) => {
                write!(formatter, "projected effect disagrees with {event:?}")
            }
            Dependency(error) => error.fmt(formatter),
            AppleTso(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ObservationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Limit(error) => Some(error),
            Self::Dependency(error) => Some(error),
            Self::AppleTso(error) => Some(error),
            _ => None,
        }
    }
}

/// A candidate execution. The caller supplies one linearization of all writes
/// in `coherence`. Only the relative order of writes to each location is used.
/// `reads_from` edges run from the source write to the read. `atomic_pairs`
/// run from the read to the successful write of an AMO or an exclusive pair.
pub struct ObservationCandidate<'a> {
    pub events: &'a [ObservationEvent],
    pub coherence: &'a [ObservationId],
    pub reads_from: &'a [ObservationEdge],
    pub atomic_pairs: &'a [ObservationEdge],
    pub hardware_required: &'a [ObservationEdge],
}

/// Checked access descriptors and resolved dependencies indexed by the same
/// IDs as the candidate's bytes and tags. Initial writes and effects with
/// separately supplied hardware causes may omit their descriptor.
pub struct ObservationProjection<'a> {
    pub effects: &'a [Option<MemoryEffect<'a>>],
    pub instructions: &'a OrderingProjection<'a>,
    pub barriers: &'a [Barrier],
    pub provenance: &'a [Provenance],
}

/// Direct edges and a visibility verdict for the supplied execution. The
/// transitive closure is queried as reachability to retain a sparse graph.
#[derive(Debug)]
pub struct ObservationGraph {
    edges: BTreeSet<ObservationOrder>,
    successors: Vec<Vec<ObservationId>>,
    violation: Option<VisibilityViolation>,
    break_before_make_warnings: Option<Vec<ObservationEdge>>,
}

impl ObservationGraph {
    pub fn edges(&self) -> impl ExactSizeIterator<Item = ObservationOrder> + '_ {
        self.edges.iter().copied()
    }

    pub fn violation(&self) -> Option<VisibilityViolation> {
        self.violation
    }

    /// Descriptor changes for which the candidate lacks a break-before-make
    /// witness. `None` means the candidate supplied no BBM classifications.
    pub fn break_before_make_warnings(&self) -> Option<&[ObservationEdge]> {
        self.break_before_make_warnings.as_deref()
    }

    /// Membership in the transitive closure of the available `ob` sources.
    pub fn ordered_before(&self, before: ObservationId, after: ObservationId) -> bool {
        self.ordered_before_with(before, after, |_| Ok::<_, std::convert::Infallible>(()))
            .unwrap()
    }

    fn ordered_before_with<E>(
        &self,
        before: ObservationId,
        after: ObservationId,
        work: impl FnMut(u64) -> Result<(), E>,
    ) -> Result<bool, E> {
        reachable(&self.successors, before, after, work)
    }

    fn has_cycle(&self) -> bool {
        let mut incoming = vec![0usize; self.successors.len()];
        for event in self.successors.iter().flatten() {
            incoming[event.0] += 1;
        }
        let mut ready: VecDeque<_> = incoming
            .iter()
            .enumerate()
            .filter_map(|(id, count)| (*count == 0).then_some(id))
            .collect();
        let mut count = 0;
        while let Some(event) = ready.pop_front() {
            count += 1;
            for after in &self.successors[event] {
                incoming[after.0] -= 1;
                if incoming[after.0] == 0 {
                    ready.push_back(after.0);
                }
            }
        }
        count != self.successors.len()
    }
}

fn reachable<E>(
    successors: &[Vec<ObservationId>],
    before: ObservationId,
    after: ObservationId,
    mut work: impl FnMut(u64) -> Result<(), E>,
) -> Result<bool, E> {
    let Some(next) = successors.get(before.0) else {
        return Ok(false);
    };
    if after.0 >= successors.len() {
        return Ok(false);
    }
    work((successors.len() as u64).saturating_add(next.len() as u64))?;
    let mut visited = vec![false; successors.len()];
    let mut pending = next.clone();
    while let Some(event) = pending.pop() {
        if event == after {
            return Ok(true);
        }
        if !std::mem::replace(&mut visited[event.0], true) {
            let next = &successors[event.0];
            work(1 + next.len() as u64)?;
            pending.extend(next);
        }
    }
    Ok(false)
}

#[derive(Default)]
struct LocationEffects {
    reads: Vec<ObservationId>,
    writes: Vec<ObservationId>,
}

struct Facts<'a> {
    events: &'a [ObservationEvent],
    locations: BTreeMap<ObservationLocation, LocationEffects>,
    classes: BTreeMap<(ProgramPoint, u32), Vec<ObservationId>>,
    ranks: Vec<Option<usize>>,
    sources: Vec<Option<ObservationId>>,
    atomic_writes: Vec<Option<ObservationId>>,
}

struct EventFacts {
    locations: BTreeMap<ObservationLocation, LocationEffects>,
    classes: BTreeMap<(ProgramPoint, u32), Vec<ObservationId>>,
}

impl EventFacts {
    fn new(events: &[ObservationEvent]) -> Result<Self, ObservationError> {
        use ObservationError::*;

        let mut locations = BTreeMap::<_, LocationEffects>::new();
        let mut classes = BTreeMap::<_, Vec<ObservationId>>::new();
        let mut initial = BTreeSet::new();
        for (index, event) in events.iter().copied().enumerate() {
            let id = ObservationId(index);
            let valid_location = match event.location {
                ObservationLocation::Data(_) => {
                    event.is_explicit()
                        || event.kind == ObservationKind::TranslationTableRead
                        || event.kind == ObservationKind::HardwareUpdate
                }
                ObservationLocation::AllocationTag(address) => {
                    address % 16 == 0
                        && event.value <= 15
                        && (event.is_explicit() || event.kind == ObservationKind::ImplicitTagRead)
                }
                ObservationLocation::NonMemory => {
                    event.value == 0 && !event.is_read() && !event.is_write()
                }
            };
            if !valid_location {
                return Err(InvalidEvent(id));
            }
            if event.point.is_none()
                && (event.kind != ObservationKind::ExplicitWrite || !initial.insert(event.location))
            {
                return Err(InvalidEvent(id));
            }
            if let Some(class) = event.single_copy_atomic {
                let Some(point) = event.point.filter(|_| event.is_explicit()) else {
                    return Err(InvalidEvent(id));
                };
                classes.entry((point, class)).or_default().push(id);
            }
            if event.is_read() || event.is_write() {
                let location = locations.entry(event.location).or_default();
                if event.is_read() {
                    location.reads.push(id);
                }
            }
        }
        Ok(Self { locations, classes })
    }
}

fn validate_atomic_pairs(
    events: &[ObservationEvent],
    atomic_pairs: &[ObservationEdge],
) -> Result<Vec<Option<ObservationId>>, ObservationError> {
    use ObservationError::InvalidAtomicPair;

    let mut atomic_writes = vec![None; events.len()];
    let mut paired_writes = BTreeSet::new();
    for &edge in atomic_pairs {
        let (read, write) = pair(events, edge).ok_or(InvalidAtomicPair(edge))?;
        let valid_kinds = match (read.kind, write.kind) {
            (ObservationKind::ExplicitRead, ObservationKind::ExplicitWrite) => {
                read.precedes(write) || read.point == write.point
            }
            (ObservationKind::TranslationTableRead, ObservationKind::HardwareUpdate) => {
                read.point == write.point
            }
            _ => false,
        };
        if !valid_kinds
            || read.location != write.location
            || read.point.is_none()
            || atomic_writes[edge.before.0].replace(edge.after).is_some()
            || !paired_writes.insert(edge.after)
        {
            return Err(InvalidAtomicPair(edge));
        }
    }
    Ok(atomic_writes)
}

impl<'a> Facts<'a> {
    fn new(candidate: &ObservationCandidate<'a>) -> Result<Self, ObservationError> {
        use ObservationError::*;

        let events = candidate.events;
        let EventFacts {
            mut locations,
            classes,
        } = EventFacts::new(events)?;

        let mut ranks = vec![None; events.len()];
        for &id in candidate.coherence {
            let event = events
                .get(id.0)
                .copied()
                .filter(|event| event.is_write())
                .ok_or(InvalidCoherence(id))?;
            let writes = &mut locations.get_mut(&event.location).unwrap().writes;
            if ranks[id.0].is_some() || event.point.is_none() && !writes.is_empty() {
                return Err(InvalidCoherence(id));
            }
            ranks[id.0] = Some(writes.len());
            writes.push(id);
        }

        let mut sources = vec![None; events.len()];
        for &edge in candidate.reads_from {
            let (write, read) = pair(events, edge).ok_or(InvalidReadsFrom(edge))?;
            if !write.is_write()
                || !read.is_read()
                || write.location != read.location
                || write.value != read.value
                || sources[edge.after.0].replace(edge.before).is_some()
            {
                return Err(InvalidReadsFrom(edge));
            }
        }
        for (index, event) in events.iter().copied().enumerate() {
            let id = ObservationId(index);
            if event.is_write() && ranks[index].is_none() {
                return Err(InvalidCoherence(id));
            }
            if event.is_read() && sources[index].is_none() {
                return Err(ReadWithoutSource(id));
            }
        }

        let atomic_writes = validate_atomic_pairs(events, candidate.atomic_pairs)?;
        Ok(Self {
            events,
            locations,
            classes,
            ranks,
            sources,
            atomic_writes,
        })
    }

    fn event(&self, id: ObservationId) -> ObservationEvent {
        self.events[id.0]
    }

    fn class(&self, id: ObservationId) -> impl Iterator<Item = ObservationId> + '_ {
        let event = self.event(id);
        let members = event
            .point
            .zip(event.single_copy_atomic)
            .and_then(|key| self.classes.get(&key));
        std::iter::once(id).chain(
            members
                .into_iter()
                .flatten()
                .copied()
                .filter(move |&other| other != id),
        )
    }

    fn later_writes(&self, read: ObservationId) -> &[ObservationId] {
        let location = self.event(read).location;
        let rank = self.ranks[self.sources[read.0].unwrap().0].unwrap();
        &self.locations[&location].writes[rank + 1..]
    }

    fn coherence_after(&self, id: ObservationId) -> &[ObservationId] {
        if self.event(id).is_write() {
            let rank = self.ranks[id.0].unwrap();
            &self.locations[&self.event(id).location].writes[rank + 1..]
        } else {
            self.later_writes(id)
        }
    }
}

fn pair(
    events: &[ObservationEvent],
    edge: ObservationEdge,
) -> Option<(ObservationEvent, ObservationEvent)> {
    Some((*events.get(edge.before.0)?, *events.get(edge.after.0)?))
}

struct GraphBuilder<'a> {
    edges: BTreeSet<ObservationOrder>,
    violation: Option<VisibilityViolation>,
    limits: &'a ResourceLimits,
    steps: u64,
}

impl GraphBuilder<'_> {
    fn step(&mut self) -> Result<(), LimitExceeded> {
        self.work(1)
    }

    fn work(&mut self, work: u64) -> Result<(), LimitExceeded> {
        self.steps = self.steps.saturating_add(work);
        self.limits.check(ResourceKind::ExpansionOps, self.steps)
    }

    fn add(&mut self, edge: ObservationEdge, cause: ObservationCause) -> Result<(), LimitExceeded> {
        self.step()?;
        let relation = ObservationOrder { edge, cause };
        if !self.edges.contains(&relation) {
            self.limits
                .check(ResourceKind::DependencyEdges, self.edges.len() as u64 + 1)?;
            self.edges.insert(relation);
        }
        Ok(())
    }

    fn observe(
        &mut self,
        facts: &Facts<'_>,
        before: ObservationId,
        after: ObservationId,
        cause: ObservationCause,
    ) -> Result<(), LimitExceeded> {
        for after in facts.class(after) {
            self.add(ObservationEdge::new(before, after), cause)?;
        }
        Ok(())
    }

    fn violate(&mut self, violation: VisibilityViolation) {
        self.violation.get_or_insert(violation);
    }

    fn finish(self, count: usize) -> ObservationGraph {
        let mut successors = vec![Vec::new(); count];
        for relation in &self.edges {
            let edge = relation.edge;
            let next = &mut successors[edge.before.0];
            if next.last() != Some(&edge.after) {
                next.push(edge.after);
            }
        }
        let mut graph = ObservationGraph {
            edges: self.edges,
            successors,
            violation: self.violation,
            break_before_make_warnings: None,
        };
        if graph.violation.is_none() && graph.has_cycle() {
            graph.violation = Some(VisibilityViolation::OrderedBeforeCycle);
        }
        graph
    }
}

impl ObservationCandidate<'_> {
    /// Validate the candidate's resolved relations, then project its direct
    /// ordered-before edges and visibility verdict. Register dependencies and
    /// other hardware-required causes enter through `hardware_required`.
    pub fn analyze(&self, limits: &ResourceLimits) -> Result<ObservationGraph, ObservationError> {
        self.analyze_internal(limits, None, None)
    }

    /// Include local dependency, release/acquire and barrier edges obtained
    /// from the checked instruction effects before evaluating communication.
    pub fn analyze_projected(
        &self,
        projection: &ObservationProjection<'_>,
        limits: &ResourceLimits,
    ) -> Result<ObservationGraph, ObservationError> {
        self.analyze_internal(limits, Some(projection), None)
    }

    /// Include resolved translation provenance and invalidation choices in
    /// the same visibility graph as data and allocation-tag observations.
    pub fn analyze_translated(
        &self,
        translation: &TranslationProjection<'_>,
        instructions: Option<&ObservationProjection<'_>>,
        limits: &ResourceLimits,
    ) -> Result<ObservationGraph, ObservationError> {
        self.analyze_internal(limits, instructions, Some(translation))
    }

    /// Add the Apple TSO causes for the selected PEs to the existing Arm
    /// graph. The embedding may supply its checked Arm instruction/translation
    /// projections, or already-resolved Arm causes in hardware_required.
    pub fn analyze_apple_tso(
        &self,
        tso: &apple_tso::Projection<'_>,
        instructions: Option<&ObservationProjection<'_>>,
        translation: Option<&TranslationProjection<'_>>,
        limits: &ResourceLimits,
    ) -> Result<ObservationGraph, ObservationError> {
        self.analyze_with_profile(limits, instructions, translation, Some(tso), None)
    }

    /// Add the measured M1/M2 rules to both modes of the Apple compound
    /// profile. Supply base Arm AMO phase edges that the ordinary instruction
    /// projection does not capture through `hardware_required`. In
    /// particular, provide outgoing edges from the release write of an
    /// acquire-release AMO to its later explicit Normal effects.
    pub fn analyze_apple_m1_m2(
        &self,
        tso: &apple_tso::Projection<'_>,
        measured: &apple_tso::MeasuredProjection<'_>,
        instructions: Option<&ObservationProjection<'_>>,
        translation: Option<&TranslationProjection<'_>>,
        limits: &ResourceLimits,
    ) -> Result<ObservationGraph, ObservationError> {
        self.analyze_with_profile(limits, instructions, translation, Some(tso), Some(measured))
    }

    fn analyze_internal(
        &self,
        limits: &ResourceLimits,
        projection: Option<&ObservationProjection<'_>>,
        translation: Option<&TranslationProjection<'_>>,
    ) -> Result<ObservationGraph, ObservationError> {
        self.analyze_with_profile(limits, projection, translation, None, None)
    }

    fn analyze_with_profile(
        &self,
        limits: &ResourceLimits,
        projection: Option<&ObservationProjection<'_>>,
        translation: Option<&TranslationProjection<'_>>,
        tso: Option<&apple_tso::Projection<'_>>,
        measured: Option<&apple_tso::MeasuredProjection<'_>>,
    ) -> Result<ObservationGraph, ObservationError> {
        limits.check(ResourceKind::IrEvents, self.events.len() as u64)?;
        if translation.is_none() {
            reject_unprojected_translation(self.events)?;
        }
        let input_edges = (self.reads_from.len() as u64)
            .saturating_add(self.atomic_pairs.len() as u64)
            .saturating_add(self.hardware_required.len() as u64);
        limits.check(
            ResourceKind::DependencyEdges,
            input_edges.saturating_add(translation.map_or(0, TranslationProjection::edge_count)),
        )?;
        limits.check(ResourceKind::IrEvents, self.coherence.len() as u64)?;
        let facts = Facts::new(self)?;
        let mut graph = GraphBuilder {
            edges: BTreeSet::new(),
            violation: None,
            limits,
            steps: 0,
        };
        for &edge in self.hardware_required {
            pair(self.events, edge).ok_or(ObservationError::InvalidHardwareEdge(edge))?;
            graph.add(edge, ObservationCause::HardwareRequired)?;
        }
        for &edge in self.atomic_pairs {
            graph.add(edge, ObservationCause::AtomicPair)?;
        }
        if let Some(projection) = projection {
            project_instructions(&facts, projection, &mut graph)?;
        }
        project_communication(&facts, &mut graph)?;
        project_hazards(&facts, &mut graph)?;
        if let Some(translation) = translation {
            translation::project(&facts, translation, projection, &mut graph)?;
            invalidation::check_group_directions(&facts, translation, &mut graph)?;
            invalidation::check_local_requirements(
                &facts,
                translation.invalidation_order,
                &mut graph,
            )?;
        }
        if let Some(tso) = tso {
            apple_tso::project(&facts, tso, measured, &mut graph)?;
        }
        let steps = graph.steps;
        let mut graph = graph.finish(self.events.len());
        if let Some(bbm) = translation.and_then(|projection| projection.break_before_make) {
            graph.break_before_make_warnings =
                Some(bbm::warnings(&facts, &graph, bbm, limits, steps)?);
        }
        Ok(graph)
    }
}

fn reject_unprojected_translation(events: &[ObservationEvent]) -> Result<(), ObservationError> {
    if let Some(id) = events.iter().position(|event| !event.is_explicit_or_tag()) {
        return Err(ObservationError::MissingTranslationProjection(
            ObservationId(id),
        ));
    }
    Ok(())
}

struct InstructionFacts<'a> {
    effects: Vec<(EffectPoint, MemoryEffect<'a>)>,
    dependencies: DependencyProjection<'a>,
}

impl<'a> InstructionFacts<'a> {
    fn new(
        events: &[ObservationEvent],
        projection: &ObservationProjection<'a>,
        limits: &ResourceLimits,
    ) -> Result<Self, ObservationError> {
        use ObservationError::*;

        if projection.effects.len() != events.len() {
            return Err(ProjectionCount {
                events: events.len(),
                effects: projection.effects.len(),
            });
        }
        limits.check(
            ResourceKind::DependencyEdges,
            projection.provenance.len() as u64,
        )?;
        limits.check(ResourceKind::IrEvents, projection.barriers.len() as u64)?;
        let mut effects = Vec::new();
        for (index, effect) in projection.effects.iter().copied().enumerate() {
            let Some(effect) = effect else {
                continue;
            };
            let id = ObservationId(index);
            let event = events[index];
            let projected = ObservationEvent::from_effect(
                effect,
                event.location,
                event.value,
                event.single_copy_atomic,
            );
            if event != projected {
                return Err(InvalidProjectedEffect(id));
            }
            effects.push((
                EffectPoint {
                    instruction: effect.point,
                    effect: index,
                },
                effect,
            ));
        }
        let dependencies = DependencyProjection::new(
            projection.instructions.address_dependencies,
            effects
                .iter()
                .map(|(point, effect)| (*point, effect.access)),
            projection.provenance.iter().copied(),
        )
        .map_err(Dependency)?;
        Ok(Self {
            effects,
            dependencies,
        })
    }
}

fn project_instructions(
    facts: &Facts<'_>,
    projection: &ObservationProjection<'_>,
    graph: &mut GraphBuilder<'_>,
) -> Result<(), ObservationError> {
    use ObservationError::Dependency;

    let InstructionFacts {
        mut effects,
        dependencies,
    } = InstructionFacts::new(facts.events, projection, graph.limits)?;
    let same_location = |a: EffectPoint, b: EffectPoint| {
        facts.events[a.effect].location == facts.events[b.effect].location
    };
    let mut provenance_counts = BTreeMap::<EffectPoint, u64>::new();
    for provenance in projection.provenance {
        let read = match provenance {
            Provenance::Address { read, .. }
            | Provenance::Data { read, .. }
            | Provenance::Control { read, .. } => *read,
        };
        *provenance_counts.entry(read).or_default() += 1;
    }
    effects.sort_by_key(|(point, _)| *point);
    for (index, &(source, before)) in effects.iter().enumerate() {
        let successor_work = provenance_counts
            .get(&source)
            .copied()
            .unwrap_or(0)
            .saturating_mul(1 + effects.len() as u64);
        for &(target, after) in &effects[index + 1..] {
            if source.instruction.pe != target.instruction.pe {
                break;
            }
            graph.work((1 + projection.barriers.len() as u64).saturating_add(successor_work))?;
            let local = dependencies
                .direct_causes(source, target, &same_location)
                .map_err(Dependency)?;
            let additional_dependency = local.iter().any(|cause| {
                *cause
                    != DirectOrderingCause::Dependency(DependencyCause::LocalMemoryWriteSuccessor)
            });
            if additional_dependency
                || !projection
                    .instructions
                    .direct_causes(before, after, false, projection.barriers.iter().copied())
                    .is_empty()
            {
                let edge = ObservationEdge::new(
                    ObservationId(source.effect),
                    ObservationId(target.effect),
                );
                graph.add(edge, ObservationCause::HardwareRequired)?;
            }
        }
    }
    Ok(())
}

fn project_communication(
    facts: &Facts<'_>,
    graph: &mut GraphBuilder<'_>,
) -> Result<(), LimitExceeded> {
    use ObservationCause::*;
    use VisibilityViolation::*;

    for location in facts.locations.values() {
        for (rank, &before) in location.writes.iter().enumerate() {
            for &after in &location.writes[rank + 1..] {
                graph.step()?;
                let earlier = facts.event(before);
                let later = facts.event(after);
                if earlier.kind == ObservationKind::HardwareUpdate
                    || later.kind == ObservationKind::HardwareUpdate
                {
                    graph.add(
                        ObservationEdge::new(before, after),
                        HardwareUpdateCoherenceAfter,
                    )?;
                } else if !earlier.same_pe(later) {
                    graph.observe(facts, before, after, ExternalCoherence)?;
                } else if later.precedes(earlier) {
                    graph.violate(CoherenceReversesWrites(ObservationEdge::new(before, after)));
                    graph.observe(facts, after, before, LocalMemoryWriteSuccessor)?;
                } else if earlier.precedes(later) {
                    graph.observe(facts, before, after, LocalMemoryWriteSuccessor)?;
                }
            }
        }
        for &read in &location.reads {
            let source = facts.sources[read.0].unwrap();
            let event = facts.event(read);
            let source_event = facts.event(source);
            let is_tag = event.kind == ObservationKind::ImplicitTagRead;
            let is_ttd = event.kind == ObservationKind::TranslationTableRead;
            let atomic_write = facts.atomic_writes[read.0];
            if is_ttd || source_event.kind == ObservationKind::HardwareUpdate {
                graph.add(ObservationEdge::new(source, read), TranslationReadsFrom)?;
            } else if !event.same_pe(source_event) {
                let cause = if is_tag {
                    ExternalTagReadsFrom
                } else {
                    ExternalReadsFrom
                };
                graph.observe(facts, source, read, cause)?;
            } else if event.precedes(source_event) || atomic_write == Some(source) {
                let edge = ObservationEdge::new(source, read);
                graph.violate(if is_tag {
                    TagReadFromFutureWrite(edge)
                } else {
                    ReadFromFutureWrite(edge)
                });
            }
            let source_rank = facts.ranks[source.0].unwrap();
            if let Some(paired) = atomic_write {
                let paired_rank = facts.ranks[paired.0].unwrap();
                let intervening = location
                    .writes
                    .get(source_rank + 1..paired_rank)
                    .unwrap_or_default();
                graph.work(intervening.len() as u64)?;
                // The CAT exception subtracts the whole explicit pair when
                // fri;coi contains it through any intervening local write.
                if let Some(&write) = intervening.first()
                    && (is_ttd
                        || !intervening.iter().any(|&write| {
                            let intermediate = facts.event(write);
                            intermediate.is_explicit() && event.same_pe(intermediate)
                        }))
                {
                    graph.violate(InterveningAtomicWrite {
                        pair: ObservationEdge::new(read, paired),
                        write,
                    });
                }
            }
            for (rank, &after) in location.writes.iter().enumerate() {
                graph.step()?;
                let write = facts.event(after);
                let edge = ObservationEdge::new(read, after);
                if event.precedes(write) {
                    if write.is_explicit() {
                        graph.observe(facts, read, after, LocalMemoryWriteSuccessor)?;
                    } else if is_ttd {
                        graph.add(edge, LocalMemoryWriteSuccessor)?;
                    }
                }
                if rank <= source_rank {
                    continue;
                }
                if write.kind == ObservationKind::HardwareUpdate {
                    if event.is_explicit() {
                        graph.add(edge, HardwareUpdateCoherenceAfter)?;
                    }
                } else if is_ttd {
                    continue;
                } else if !event.same_pe(write) {
                    let cause = if is_tag {
                        ExternalTagFromRead
                    } else {
                        ExternalFromRead
                    };
                    graph.observe(facts, read, after, cause)?;
                } else if write.precedes(event) {
                    graph.violate(if is_tag {
                        TagReadBeforeLocalWrite(edge)
                    } else {
                        ReadBeforeLocalWrite(edge)
                    });
                }
            }
        }
    }
    Ok(())
}

/// A later local explicit read can expose the remote write it missed. The
/// middle read and the remote write may each be replaced by an explicit
/// member of their own single-copy atomic class.
fn project_hazards(facts: &Facts<'_>, graph: &mut GraphBuilder<'_>) -> Result<(), LimitExceeded> {
    for location in facts.locations.values() {
        for &first in &location.reads {
            let before = facts.event(first);
            if before.kind != ObservationKind::ExplicitRead {
                continue;
            }
            for &later in &location.reads {
                graph.step()?;
                let after = facts.event(later);
                if after.kind != ObservationKind::ExplicitRead || !before.precedes(after) {
                    continue;
                }
                for later in facts.class(later) {
                    graph.step()?;
                    let event = facts.event(later);
                    if event.kind != ObservationKind::ExplicitRead {
                        continue;
                    }
                    for &write in facts.later_writes(later) {
                        graph.step()?;
                        if !event.same_pe(facts.event(write)) {
                            for target in
                                facts.class(write).filter(|&id| facts.event(id).is_write())
                            {
                                graph.add(
                                    ObservationEdge::new(first, target),
                                    ObservationCause::ExplicitHazard,
                                )?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
