//! Bounded search over communication and translation-invalidation choices.

use super::{
    invalidation::Directions, pair, reject_unprojected_translation, translation,
    validate_atomic_pairs, EventFacts, InstructionFacts, ObservationCandidate, ObservationEdge,
    ObservationError, ObservationEvent, ObservationGraph, ObservationId, ObservationProjection,
    TranslationProjection, TranslationScopePair,
};
use architectura_core::{ResourceKind, ResourceLimits};
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;

/// A trace with known effects and values whose reads-from and coherence
/// relations still need to be chosen. Identities are indices into `events`.
pub struct ObservationSearch<'a> {
    pub events: &'a [ObservationEvent],
    pub atomic_pairs: &'a [ObservationEdge],
    pub hardware_required: &'a [ObservationEdge],
}

#[derive(Debug)]
pub struct ObservationWitness {
    pub coherence: Vec<ObservationId>,
    pub reads_from: Vec<ObservationEdge>,
    pub invalidation_order: Vec<ObservationEdge>,
    pub checked_candidates: u64,
    pub graph: ObservationGraph,
}

#[derive(Debug)]
pub enum ObservationSearchResult {
    Witness(ObservationWitness),
    Impossible { checked_candidates: u64 },
}

#[derive(Debug)]
pub enum ObservationSearchError {
    Analysis(ObservationError),
    CandidateLimit { checked_candidates: u64, limit: u64 },
}

impl From<ObservationError> for ObservationSearchError {
    fn from(error: ObservationError) -> Self {
        Self::Analysis(error)
    }
}

impl fmt::Display for ObservationSearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Analysis(error) => error.fmt(formatter),
            Self::CandidateLimit { limit, .. } => {
                write!(
                    formatter,
                    "observation search reached its limit of {limit} candidates"
                )
            }
        }
    }
}

impl std::error::Error for ObservationSearchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Analysis(error) => Some(error),
            Self::CandidateLimit { .. } => None,
        }
    }
}

impl ObservationSearch<'_> {
    /// Find a candidate consistent with the supplied hardware-required edges.
    /// Candidate and graph limits bound the work. Search retains one candidate
    /// at a time and uses linear auxiliary space outside the candidate graph.
    pub fn find(
        &self,
        max_candidates: u64,
        limits: &ResourceLimits,
    ) -> Result<ObservationSearchResult, ObservationSearchError> {
        self.find_internal(None, None, &[], max_candidates, limits)
    }

    /// Include the checked access, dependency, and barrier projection for
    /// each candidate exactly as in `ObservationCandidate::analyze_projected`.
    pub fn find_projected(
        &self,
        projection: &ObservationProjection<'_>,
        max_candidates: u64,
        limits: &ResourceLimits,
    ) -> Result<ObservationSearchResult, ObservationSearchError> {
        self.find_internal(Some(projection), None, &[], max_candidates, limits)
    }

    /// Search communication choices for a fixed set of translation relations.
    pub fn find_translated(
        &self,
        translation: &TranslationProjection<'_>,
        instructions: Option<&ObservationProjection<'_>>,
        max_candidates: u64,
        limits: &ResourceLimits,
    ) -> Result<ObservationSearchResult, ObservationSearchError> {
        self.find_internal(instructions, Some(translation), &[], max_candidates, limits)
    }

    /// Also search both orientations of each eligible unresolved descriptor
    /// and invalidation pair. Fixed directions in the projection are retained.
    pub fn find_with_translation_scope(
        &self,
        translation: &TranslationProjection<'_>,
        eligible: &[TranslationScopePair],
        instructions: Option<&ObservationProjection<'_>>,
        max_candidates: u64,
        limits: &ResourceLimits,
    ) -> Result<ObservationSearchResult, ObservationSearchError> {
        self.find_internal(
            instructions,
            Some(translation),
            eligible,
            max_candidates,
            limits,
        )
    }

    fn find_internal(
        &self,
        projection: Option<&ObservationProjection<'_>>,
        translation: Option<&TranslationProjection<'_>>,
        eligible: &[TranslationScopePair],
        max_candidates: u64,
        limits: &ResourceLimits,
    ) -> Result<ObservationSearchResult, ObservationSearchError> {
        let mut directions = Directions::new(
            self.events,
            translation.map_or(&[][..], |translation| translation.invalidation_order),
            translation.map_or(&[][..], |translation| translation.descriptor_read_groups),
            eligible,
            limits,
        )?;
        self.validate_inputs(projection, directions.apply(translation).as_ref(), limits)?;

        let mut writes_by_location = BTreeMap::<_, Vec<_>>::new();
        let mut writes_by_value = BTreeMap::<_, Vec<_>>::new();
        for (index, event) in self.events.iter().enumerate() {
            if event.is_write() {
                let id = ObservationId(index);
                writes_by_location
                    .entry(event.location)
                    .or_default()
                    .push(id);
                writes_by_value
                    .entry((event.location, event.value))
                    .or_default()
                    .push(id);
            }
        }
        let mut choices = Vec::new();
        let mut reads_from = Vec::new();
        for (index, event) in self
            .events
            .iter()
            .enumerate()
            .filter(|(_, event)| event.is_read())
        {
            let Some(sources) = writes_by_value.get(&(event.location, event.value)) else {
                return Ok(ObservationSearchResult::Impossible {
                    checked_candidates: 0,
                });
            };
            choices.push(sources.as_slice());
            reads_from.push(ObservationEdge::new(sources[0], ObservationId(index)));
        }
        let mut selected = vec![0; choices.len()];

        let mut coherence = Vec::new();
        let mut permutation_ranges = Vec::new();
        for (_, mut writes) in writes_by_location {
            // Initial writes are supplied explicitly. Each stays at the head
            // of its location's coherence order, whatever its effect index.
            writes.sort_unstable_by_key(|id| (self.events[id.0].point.is_some(), *id));
            let start = coherence.len() + usize::from(self.events[writes[0].0].point.is_none());
            coherence.extend(writes);
            let end = coherence.len();
            if end - start > 1 {
                permutation_ranges.push(start..end);
            }
        }

        let mut checked_candidates = 0;
        loop {
            if checked_candidates == max_candidates {
                return Err(ObservationSearchError::CandidateLimit {
                    checked_candidates,
                    limit: max_candidates,
                });
            }
            let candidate = ObservationCandidate {
                events: self.events,
                coherence: &coherence,
                reads_from: &reads_from,
                atomic_pairs: self.atomic_pairs,
                hardware_required: self.hardware_required,
            };
            let graph = candidate.analyze_internal(
                limits,
                projection,
                directions.apply(translation).as_ref(),
            )?;
            checked_candidates += 1;
            if graph.violation().is_none() {
                return Ok(ObservationSearchResult::Witness(ObservationWitness {
                    coherence,
                    reads_from,
                    invalidation_order: directions.edges().to_vec(),
                    checked_candidates,
                    graph,
                }));
            }
            if !directions.advance(self.events)
                && !advance_reads(&choices, &mut selected, &mut reads_from)
                && !advance_coherence(&permutation_ranges, &mut coherence)
            {
                return Ok(ObservationSearchResult::Impossible { checked_candidates });
            }
        }
    }

    fn validate_inputs(
        &self,
        projection: Option<&ObservationProjection<'_>>,
        translation: Option<&TranslationProjection<'_>>,
        limits: &ResourceLimits,
    ) -> Result<(), ObservationError> {
        limits.check(ResourceKind::IrEvents, self.events.len() as u64)?;
        let read_count = self.events.iter().filter(|event| event.is_read()).count() as u64;
        limits.check(
            ResourceKind::DependencyEdges,
            read_count
                .saturating_add(self.atomic_pairs.len() as u64)
                .saturating_add(self.hardware_required.len() as u64)
                .saturating_add(translation.map_or(0, TranslationProjection::edge_count)),
        )?;
        EventFacts::new(self.events)?;
        validate_atomic_pairs(self.events, self.atomic_pairs)?;
        for &edge in self.hardware_required {
            pair(self.events, edge).ok_or(ObservationError::InvalidHardwareEdge(edge))?;
        }
        if let Some(projection) = projection {
            InstructionFacts::new(self.events, projection, limits)?;
        }
        if let Some(translation) = translation {
            translation::validate(self.events, translation, projection, limits)?;
        } else {
            reject_unprojected_translation(self.events)?;
        }
        Ok(())
    }
}

fn advance_reads(
    choices: &[&[ObservationId]],
    selected: &mut [usize],
    reads_from: &mut [ObservationEdge],
) -> bool {
    for ((sources, selection), edge) in choices.iter().zip(selected).zip(reads_from).rev() {
        *selection += 1;
        if let Some(&next) = sources.get(*selection) {
            edge.before = next;
            return true;
        }
        *selection = 0;
        edge.before = sources[0];
    }
    false
}

fn advance_coherence(ranges: &[Range<usize>], coherence: &mut [ObservationId]) -> bool {
    for range in ranges.iter().rev() {
        let order = &mut coherence[range.clone()];
        let Some(pivot) = order.windows(2).rposition(|pair| pair[0] < pair[1]) else {
            order.reverse();
            continue;
        };
        let next = order.iter().rposition(|id| *id > order[pivot]).unwrap();
        order.swap(pivot, next);
        order[pivot + 1..].reverse();
        return true;
    }
    false
}
