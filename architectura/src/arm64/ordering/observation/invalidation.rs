//! Check and enumerate the directions of resolved invalidation pairs.

use super::{
    pair, reachable, DescriptorReadGroup, Facts, GraphBuilder, ObservationCause, ObservationEdge,
    ObservationError, ObservationEvent, ObservationId, ObservationKind, ObservationLocation,
    TranslationProjection, VisibilityViolation,
};
use architectura_core::{LimitExceeded, ResourceKind, ResourceLimits};
use std::collections::{BTreeMap, BTreeSet};

const DESCRIPTOR_BYTES: usize = 8;

/// One eligible TLBI and 64-bit descriptor-read pair. Each of the eight
/// consecutive descriptor byte effects takes the same direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TranslationScopePair {
    pub invalidation: ObservationId,
    pub descriptor_start: ObservationId,
}

pub(super) fn check_group_directions(
    facts: &Facts<'_>,
    projection: &TranslationProjection<'_>,
    graph: &mut GraphBuilder<'_>,
) -> Result<(), ObservationError> {
    if projection.descriptor_read_groups.is_empty() || projection.invalidation_order.is_empty() {
        return Ok(());
    }
    graph.work(
        (projection.descriptor_read_groups.len() as u64)
            .saturating_add(projection.invalidation_order.len() as u64),
    )?;
    let starts: BTreeSet<_> = projection
        .descriptor_read_groups
        .iter()
        .map(|group| group.first)
        .collect();
    let mut resolved = BTreeMap::<_, (ObservationEdge, bool, u8)>::new();
    for &edge in projection.invalidation_order {
        let forward = facts.event(edge.before).kind == ObservationKind::TranslationInvalidation;
        let (tlbi, read) = if forward {
            (edge.before, edge.after)
        } else {
            (edge.after, edge.before)
        };
        let Some(&first) = starts.range(..=read).next_back() else {
            continue;
        };
        let byte = read.0 - first.0;
        if byte >= DESCRIPTOR_BYTES {
            continue;
        }
        let (_, expected, covered) = resolved.entry((tlbi, first)).or_insert((edge, forward, 0));
        if *expected != forward {
            return Err(ObservationError::InvalidTranslationInvalidation(edge));
        }
        *covered |= 1 << byte;
    }
    for (edge, _, covered) in resolved.into_values() {
        if covered != u8::MAX {
            return Err(ObservationError::InvalidTranslationInvalidation(edge));
        }
    }
    Ok(())
}

pub(super) fn check_local_requirements(
    facts: &Facts<'_>,
    order: &[ObservationEdge],
    graph: &mut GraphBuilder<'_>,
) -> Result<(), LimitExceeded> {
    graph.work(order.len() as u64)?;
    let local = |edge: ObservationEdge| facts.event(edge.before).same_pe(facts.event(edge.after));
    if !order.iter().copied().any(local) {
        return Ok(());
    }
    graph.work((facts.events.len() as u64).saturating_add(graph.edges.len() as u64))?;
    let mut successors = vec![Vec::new(); facts.events.len()];
    for relation in &graph.edges {
        let edge = relation.edge;
        if local(edge) && local_cause(relation.cause) {
            let next = &mut successors[edge.before.0];
            if next.last() != Some(&edge.after) {
                next.push(edge.after);
            }
        }
    }
    for &edge in order.iter().filter(|&&edge| local(edge)) {
        if reachable(&successors, edge.after, edge.before, |work| {
            graph.work(work)
        })? {
            graph.violate(VisibilityViolation::InvalidationOrderReversesLocalRequirement(edge));
            break;
        }
    }
    Ok(())
}

fn local_cause(cause: ObservationCause) -> bool {
    use ObservationCause::*;
    matches!(
        cause,
        HardwareRequired
            | AtomicPair
            | LocalMemoryWriteSuccessor
            | TranslationIntrinsic
            | TranslationThroughDsb
            | TranslationThroughDmb
            | TranslationThroughIfb
            | EnhancedTranslationFault
            | TranslationLocalSuccessor
    )
}

pub(super) struct Directions {
    edges: Vec<ObservationEdge>,
    groups: Vec<DescriptorReadGroup>,
    fixed: usize,
}

impl Directions {
    pub(super) fn new(
        events: &[ObservationEvent],
        fixed: &[ObservationEdge],
        declared: &[DescriptorReadGroup],
        eligible: &[TranslationScopePair],
        limits: &ResourceLimits,
    ) -> Result<Self, ObservationError> {
        use ObservationError::InvalidTranslationInvalidation;
        use ObservationKind::{TranslationInvalidation, TranslationTableRead};

        limits.check(
            ResourceKind::DependencyEdges,
            (fixed.len() as u64)
                .saturating_add((eligible.len() as u64).saturating_mul(DESCRIPTOR_BYTES as u64)),
        )?;
        let unordered =
            |first: ObservationId, second: ObservationId| (first.min(second), first.max(second));
        let mut seen: BTreeSet<_> = fixed
            .iter()
            .map(|edge| unordered(edge.before, edge.after))
            .collect();
        let mut edges = fixed.to_vec();
        let mut group_starts: BTreeSet<_> = declared.iter().map(|group| group.first).collect();
        let mut groups = declared.to_vec();
        for &scope in eligible {
            let edge = ObservationEdge::new(scope.invalidation, scope.descriptor_start);
            let (tlbi, first) = pair(events, edge).ok_or(InvalidTranslationInvalidation(edge))?;
            let ObservationLocation::Data(base) = first.location else {
                return Err(InvalidTranslationInvalidation(edge));
            };
            if tlbi.kind != TranslationInvalidation || base % DESCRIPTOR_BYTES as u64 != 0 {
                return Err(InvalidTranslationInvalidation(edge));
            }
            if group_starts.insert(scope.descriptor_start) {
                groups.push(DescriptorReadGroup {
                    first: scope.descriptor_start,
                });
            }
            for byte in 0..DESCRIPTOR_BYTES {
                let id = ObservationId(scope.descriptor_start.0.saturating_add(byte));
                let after = events
                    .get(id.0)
                    .ok_or(InvalidTranslationInvalidation(edge))?;
                if after.kind != TranslationTableRead
                    || after.point != first.point
                    || after.location != ObservationLocation::Data(base + byte as u64)
                    || !seen.insert(unordered(scope.invalidation, id))
                {
                    return Err(InvalidTranslationInvalidation(edge));
                }
                edges.push(ObservationEdge::new(scope.invalidation, id));
            }
        }
        Ok(Self {
            edges,
            groups,
            fixed: fixed.len(),
        })
    }

    pub(super) fn edges(&self) -> &[ObservationEdge] {
        &self.edges
    }

    pub(super) fn apply<'a>(
        &'a self,
        translation: Option<&TranslationProjection<'a>>,
    ) -> Option<TranslationProjection<'a>> {
        translation.map(|projection| TranslationProjection {
            invalidation_order: self.edges(),
            descriptor_read_groups: &self.groups,
            ..*projection
        })
    }

    /// Advance the binary directions in place. Exhaustion restores the first
    /// orientation so the next coherence and reads-from candidate can use it.
    pub(super) fn advance(&mut self, events: &[ObservationEvent]) -> bool {
        for group in self.edges[self.fixed..].rchunks_exact_mut(DESCRIPTOR_BYTES) {
            let was_forward =
                events[group[0].before.0].kind == ObservationKind::TranslationInvalidation;
            for edge in group {
                std::mem::swap(&mut edge.before, &mut edge.after);
            }
            if was_forward {
                return true;
            }
        }
        false
    }
}
