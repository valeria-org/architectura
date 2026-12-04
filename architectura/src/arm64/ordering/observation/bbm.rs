//! Break-before-make diagnostics from ArmARM-M.d-concurrency.

use super::{
    Facts, ObservationEdge, ObservationError, ObservationEvent, ObservationGraph, ObservationId,
    ObservationKind, ObservationLocation,
};
use architectura_core::{ResourceKind, ResourceLimits};
use std::collections::{BTreeMap, BTreeSet};

/// Resolved classifications for the CAT break-before-make warning. Descriptor
/// attributes are interpreted by the guest in their translation regime.
#[derive(Clone, Copy, Debug)]
pub struct BreakBeforeMakeProjection<'a> {
    /// Ordered descriptor pairs whose change requires a break if the two
    /// cacheable effects are in coherence-after.
    pub changes: &'a [ObservationEdge],
    /// Descriptor effects that encode an invalid descriptor or cleared AF.
    pub uncacheable: &'a [ObservationId],
    /// Invalidation scope directed from a TLBI effect to a descriptor effect.
    pub invalidation_scope: &'a [ObservationEdge],
}

impl BreakBeforeMakeProjection<'_> {
    pub(super) fn edge_count(self) -> u64 {
        (self.changes.len() as u64).saturating_add(self.invalidation_scope.len() as u64)
    }

    pub(super) fn validate(
        self,
        events: &[ObservationEvent],
        limits: &ResourceLimits,
    ) -> Result<(), ObservationError> {
        limits.check(ResourceKind::IrEvents, self.uncacheable.len() as u64)?;
        for &id in self.uncacheable {
            descriptor(events, id)?;
        }
        for &edge in self.changes {
            descriptor(events, edge.before)?;
            descriptor(events, edge.after)?;
        }
        for &edge in self.invalidation_scope {
            if !events
                .get(edge.before.0)
                .is_some_and(|event| event.kind == ObservationKind::TranslationInvalidation)
            {
                return Err(ObservationError::InvalidBreakBeforeMakeScope(edge));
            }
            descriptor(events, edge.after)?;
        }
        Ok(())
    }
}

fn descriptor(events: &[ObservationEvent], id: ObservationId) -> Result<(), ObservationError> {
    if events
        .get(id.0)
        .is_some_and(|event| matches!(event.location, ObservationLocation::Data(_)))
    {
        return Ok(());
    }
    Err(ObservationError::InvalidDescriptorEffect(id))
}

pub(super) fn warnings(
    facts: &Facts<'_>,
    graph: &ObservationGraph,
    projection: BreakBeforeMakeProjection<'_>,
    limits: &ResourceLimits,
    mut steps: u64,
) -> Result<Vec<ObservationEdge>, ObservationError> {
    let mut work = |count: u64| {
        steps = steps.saturating_add(count);
        limits.check(ResourceKind::ExpansionOps, steps)
    };
    work(
        projection
            .edge_count()
            .saturating_add(projection.uncacheable.len() as u64),
    )?;
    projection.validate(facts.events, limits)?;
    if projection.changes.is_empty() {
        return Ok(Vec::new());
    }
    let uncacheable: BTreeSet<_> = projection.uncacheable.iter().copied().collect();
    let mut scope = BTreeMap::<_, BTreeSet<_>>::new();
    for &edge in projection.invalidation_scope {
        scope.entry(edge.after).or_default().insert(edge.before);
    }
    let mut result = BTreeSet::new();
    'changes: for &change in projection.changes {
        work(1)?;
        if uncacheable.contains(&change.before) || uncacheable.contains(&change.after) {
            continue;
        }
        let later = facts.coherence_after(change.before);
        work(later.len() as u64)?;
        if !later.contains(&change.after) {
            continue;
        }
        for &tlbi in scope.get(&change.after).into_iter().flatten() {
            if !graph.ordered_before_with(tlbi, change.after, &mut work)? {
                continue;
            }
            for &invalid in later {
                work(1)?;
                if uncacheable.contains(&invalid)
                    && graph.ordered_before_with(invalid, tlbi, &mut work)?
                {
                    continue 'changes;
                }
            }
        }
        result.insert(change);
    }
    Ok(result.into_iter().collect())
}
