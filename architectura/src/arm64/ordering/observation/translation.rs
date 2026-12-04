//! Translation relations of ArmARM-M.d-concurrency over resolved effects.

use super::{
    pair, read_group, BreakBeforeMakeProjection, DescriptorReadGroup, Facts, GraphBuilder,
    ObservationCause, ObservationEdge, ObservationError, ObservationEvent, ObservationId,
    ObservationKind, ObservationProjection,
};
use crate::arm64::ordering::{Access, Barrier, BarrierKind, PriorAccesses};
use crate::arm64::release_scope::ProgramPoint;
use architectura_core::{ResourceKind, ResourceLimits};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Unbounded};

/// Resolved translation relations and architectural capabilities.
#[derive(Clone, Copy)]
pub struct TranslationProjection<'a> {
    /// Descriptor read to the explicit access or MMU fault it produced.
    pub intrinsic: &'a [ObservationEdge],
    /// Fetch identity for separately represented bytes of an atomic descriptor read.
    pub descriptor_read_groups: &'a [DescriptorReadGroup],
    /// One direction per selected `TLBI-after` pair. The caller resolves the
    /// invalidation operand, scope and affected walk.
    pub invalidation_order: &'a [ObservationEdge],
    /// `same-low-order-bits & po` between resolved explicit access effects.
    pub low_order_aliases: &'a [ObservationEdge],
    /// Unordered pairs of TTD reads in the same translation context.
    pub same_translation_context: &'a [ObservationEdge],
    /// Executed instruction fetch barriers under the selected ExS/EIS/EOS
    /// policy. This includes qualifying exception transitions.
    pub instruction_fetch_barriers: &'a [ProgramPoint],
    pub ets2: bool,
    pub ets3: bool,
    pub break_before_make: Option<BreakBeforeMakeProjection<'a>>,
}

impl TranslationProjection<'_> {
    pub(super) fn edge_count(&self) -> u64 {
        (self.intrinsic.len() as u64)
            .saturating_add(self.invalidation_order.len() as u64)
            .saturating_add(self.low_order_aliases.len() as u64)
            .saturating_add(self.same_translation_context.len() as u64)
            .saturating_add(
                self.break_before_make
                    .map_or(0, BreakBeforeMakeProjection::edge_count),
            )
    }
}

struct Relations {
    translation_targets: BTreeMap<ObservationId, BTreeSet<ObservationId>>,
    translation_sources: BTreeMap<ObservationId, BTreeSet<ObservationId>>,
    reads_after_invalidation: BTreeMap<ObservationId, BTreeSet<ObservationId>>,
    reads_before_invalidation: BTreeMap<ObservationId, BTreeSet<ObservationId>>,
    aliases: BTreeMap<ObservationId, BTreeSet<ObservationId>>,
    contexts: BTreeSet<(ObservationId, ObservationId)>,
}

impl Relations {
    fn new(
        events: &[ObservationEvent],
        translation: &TranslationProjection<'_>,
        barriers: &[Barrier],
    ) -> Result<Self, ObservationError> {
        use ObservationError::*;
        use ObservationKind::*;

        let mut relations = Self {
            translation_targets: BTreeMap::new(),
            translation_sources: BTreeMap::new(),
            reads_after_invalidation: BTreeMap::new(),
            reads_before_invalidation: BTreeMap::new(),
            aliases: BTreeMap::new(),
            contexts: BTreeSet::new(),
        };
        for &edge in translation.intrinsic {
            let (read, target) = pair(events, edge).ok_or(InvalidTranslationIntrinsic(edge))?;
            if read.kind != TranslationTableRead
                || !(target.is_explicit() || matches!(target.kind, TranslationFault { .. }))
                || read.point != target.point
            {
                return Err(InvalidTranslationIntrinsic(edge));
            }
            relations
                .translation_targets
                .entry(edge.before)
                .or_default()
                .insert(edge.after);
            relations
                .translation_sources
                .entry(edge.after)
                .or_default()
                .insert(edge.before);
        }
        let last_full_dsb = barriers
            .iter()
            .filter(|barrier| is_full_dsb(**barrier))
            .fold(BTreeMap::<_, usize>::new(), |mut last, barrier| {
                let point = barrier.point;
                let index = last.entry(point.pe).or_default();
                *index = (*index).max(point.instruction);
                last
            });
        for &edge in translation.invalidation_order {
            let (before, after) = pair(events, edge).ok_or(InvalidTranslationInvalidation(edge))?;
            let (tlbi, read, tlbi_point, reads, opposite) = match (before.kind, after.kind) {
                (TranslationInvalidation, TranslationTableRead) => (
                    edge.before,
                    edge.after,
                    before.point,
                    &mut relations.reads_after_invalidation,
                    &relations.reads_before_invalidation,
                ),
                (TranslationTableRead, TranslationInvalidation) => (
                    edge.after,
                    edge.before,
                    after.point,
                    &mut relations.reads_before_invalidation,
                    &relations.reads_after_invalidation,
                ),
                _ => return Err(InvalidTranslationInvalidation(edge)),
            };
            let point = tlbi_point.unwrap();
            if before.point == after.point
                || !last_full_dsb
                    .get(&point.pe)
                    .is_some_and(|&index| index > point.instruction)
                || opposite
                    .get(&tlbi)
                    .is_some_and(|reads| reads.contains(&read))
            {
                return Err(InvalidTranslationInvalidation(edge));
            }
            reads.entry(tlbi).or_default().insert(read);
        }
        for &edge in translation.low_order_aliases {
            let (before, after) = pair(events, edge).ok_or(InvalidTranslationAlias(edge))?;
            if !before.is_explicit() || !after.is_explicit() || !before.precedes(after) {
                return Err(InvalidTranslationAlias(edge));
            }
            relations
                .aliases
                .entry(edge.after)
                .or_default()
                .insert(edge.before);
        }
        for &edge in translation.same_translation_context {
            let (before, after) = pair(events, edge).ok_or(InvalidTranslationContext(edge))?;
            if before.kind != TranslationTableRead || after.kind != TranslationTableRead {
                return Err(InvalidTranslationContext(edge));
            }
            relations
                .contexts
                .insert(unordered(edge.before, edge.after));
        }
        Ok(relations)
    }
}

fn unordered(first: ObservationId, second: ObservationId) -> (ObservationId, ObservationId) {
    (first.min(second), first.max(second))
}

pub(super) fn validate(
    events: &[ObservationEvent],
    translation: &TranslationProjection<'_>,
    instructions: Option<&ObservationProjection<'_>>,
    limits: &ResourceLimits,
) -> Result<(), ObservationError> {
    limits.check(
        ResourceKind::IrEvents,
        translation.instruction_fetch_barriers.len() as u64,
    )?;
    Relations::new(
        events,
        translation,
        instructions.map_or(&[][..], |instructions| instructions.barriers),
    )?;
    read_group::validate(events, translation.descriptor_read_groups, limits)?;
    if let Some(bbm) = translation.break_before_make {
        bbm.validate(events, limits)?;
    }
    Ok(())
}

pub(super) fn project(
    facts: &Facts<'_>,
    translation: &TranslationProjection<'_>,
    instructions: Option<&ObservationProjection<'_>>,
    graph: &mut GraphBuilder<'_>,
) -> Result<(), ObservationError> {
    graph.limits.check(
        ResourceKind::IrEvents,
        translation.instruction_fetch_barriers.len() as u64,
    )?;
    let barriers = instructions.map_or(&[][..], |instructions| instructions.barriers);
    let relations = Relations::new(facts.events, translation, barriers)?;
    read_group::constrain(facts, translation.descriptor_read_groups, graph)?;
    let ifb: BTreeSet<_> = translation
        .instruction_fetch_barriers
        .iter()
        .copied()
        .collect();
    for (&read, targets) in &relations.translation_targets {
        for &target in targets {
            let edge = ObservationEdge::new(read, target);
            graph.add(edge, ObservationCause::TranslationIntrinsic)?;
            project_translation_origin(facts, translation, edge, &ifb, graph)?;
        }
    }
    for (before, event) in facts.events.iter().copied().enumerate() {
        let before = ObservationId(before);
        let Some(point) = event.point else { continue };
        let returning_read = instructions
            .and_then(|projection| projection.effects[before.0])
            .is_some_and(|effect| {
                matches!(effect.access,
                Access::Read(request) if !request.aarch64_load_barrier_read_excluded)
            });
        for &barrier in barriers {
            graph.step()?;
            if !precedes(point, barrier.point) {
                continue;
            }
            for (after, target) in facts.events.iter().copied().enumerate() {
                graph.step()?;
                let Some(target_point) = target.point else {
                    continue;
                };
                if event.is_explicit_or_tag() && target.is_explicit_or_tag()
                    || !precedes(barrier.point, target_point)
                {
                    continue;
                }
                let edge = ObservationEdge::new(before, ObservationId(after));
                if barrier_orders(barrier, event, target, returning_read, translation) {
                    let cause = match barrier.kind {
                        BarrierKind::Dsb => ObservationCause::TranslationThroughDsb,
                        BarrierKind::Dmb => ObservationCause::TranslationThroughDmb,
                    };
                    graph.add(edge, cause)?;
                }
                if barrier.kind == BarrierKind::Dsb
                    && dsb_orders_prior(barrier.prior, event, returning_read, false)
                    && intervening_ifb(&ifb, barrier.point, target_point)
                {
                    graph.add(edge, ObservationCause::TranslationThroughIfb)?;
                }
            }
        }
    }
    for (&tlbi, reads) in &relations.reads_after_invalidation {
        for &read in reads {
            for &write in facts.later_writes(read) {
                graph.add(
                    ObservationEdge::new(tlbi, write),
                    ObservationCause::TranslationInvalidationCoherenceAfter,
                )?;
            }
        }
    }
    for (&tlbi, reads) in &relations.reads_before_invalidation {
        let tlbi_point = facts.event(tlbi).point.unwrap();
        for &barrier in barriers {
            graph.step()?;
            if !is_full_dsb(barrier) || !precedes(tlbi_point, barrier.point) {
                continue;
            }
            for (after, target) in facts.events.iter().copied().enumerate() {
                graph.step()?;
                let Some(target_point) = target.point else {
                    continue;
                };
                if !precedes(barrier.point, target_point) {
                    continue;
                }
                if !matches!(
                    target.kind,
                    ObservationKind::TranslationTableRead | ObservationKind::HardwareUpdate
                ) || translation.ets2
                    || translation.ets3
                    || intervening_ifb(&ifb, barrier.point, target_point)
                {
                    project_invalidation_hazards(
                        facts,
                        &relations,
                        reads,
                        ObservationId(after),
                        graph,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn project_translation_origin(
    facts: &Facts<'_>,
    translation: &TranslationProjection<'_>,
    edge: ObservationEdge,
    ifb: &BTreeSet<ProgramPoint>,
    graph: &mut GraphBuilder<'_>,
) -> Result<(), ObservationError> {
    use ObservationCause::*;
    use ObservationKind::*;
    let target = facts.event(edge.after);
    if matches!(
        target.kind,
        TranslationFault {
            tlb_uncacheable: true
        }
    ) {
        for &write in facts.later_writes(edge.before) {
            graph.add(
                ObservationEdge::new(edge.before, write),
                UncacheableTranslationFromRead,
            )?;
        }
    }
    let ordered_fault = translation.ets3 && matches!(target.kind, TranslationFault { .. })
        || translation.ets2
            && matches!(
                target.kind,
                TranslationFault {
                    tlb_uncacheable: true
                }
            );
    if target.is_explicit() || ordered_fault {
        for (index, event) in facts.events.iter().copied().enumerate() {
            graph.step()?;
            let id = ObservationId(index);
            if target.is_explicit() && event.is_write() && target.precedes(event) {
                graph.add(
                    ObservationEdge::new(edge.before, id),
                    TranslationLocalSuccessor,
                )?;
            }
            if target.is_explicit()
                && target
                    .point
                    .zip(event.point)
                    .is_some_and(|(before, after)| intervening_ifb(ifb, before, after))
            {
                graph.add(ObservationEdge::new(edge.before, id), TranslationThroughIfb)?;
            }
            if ordered_fault && event.is_explicit() && event.precedes(target) {
                graph.add(
                    ObservationEdge::new(id, edge.before),
                    EnhancedTranslationFault,
                )?;
            }
        }
    }
    Ok(())
}

fn project_invalidation_hazards(
    facts: &Facts<'_>,
    relations: &Relations,
    reads: &BTreeSet<ObservationId>,
    after: ObservationId,
    graph: &mut GraphBuilder<'_>,
) -> Result<(), ObservationError> {
    let cause = ObservationCause::TranslationInvalidationHazard;
    let target = facts.event(after);
    for &read in reads {
        graph.add(ObservationEdge::new(read, after), cause)?;
        for &access in relations
            .translation_targets
            .get(&read)
            .into_iter()
            .flatten()
        {
            graph.step()?;
            if !facts.event(access).same_pe(target) {
                graph.add(ObservationEdge::new(access, after), cause)?;
            }
            for earlier in relations.aliases.get(&access).into_iter().flatten() {
                graph.step()?;
                for &aliased_read in relations
                    .translation_sources
                    .get(earlier)
                    .into_iter()
                    .flatten()
                {
                    graph.step()?;
                    if !facts.event(aliased_read).same_pe(target)
                        && relations.contexts.contains(&unordered(aliased_read, read))
                    {
                        graph.add(ObservationEdge::new(aliased_read, after), cause)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn barrier_orders(
    barrier: Barrier,
    before: ObservationEvent,
    after: ObservationEvent,
    returning_read: bool,
    translation: &TranslationProjection<'_>,
) -> bool {
    use ObservationKind::*;
    match (barrier.kind, barrier.prior) {
        (BarrierKind::Dmb, prior) if matches!(after.kind, TranslationFault { .. }) => match prior {
            PriorAccesses::All => before.is_explicit_or_tag(),
            PriorAccesses::Read => returning_read || before.kind == ImplicitTagRead,
            PriorAccesses::Write => before.kind == ExplicitWrite,
        },
        (BarrierKind::Dmb, _) => false,
        (BarrierKind::Dsb, prior) => {
            let after_ttd = matches!(after.kind, TranslationTableRead | HardwareUpdate);
            if after_ttd && !translation.ets2 && !translation.ets3 {
                return false;
            }
            dsb_orders_prior(prior, before, returning_read, after_ttd)
        }
    }
}

fn dsb_orders_prior(
    prior: PriorAccesses,
    before: ObservationEvent,
    returning_read: bool,
    after_ttd: bool,
) -> bool {
    use ObservationKind::*;
    match prior {
        PriorAccesses::All => {
            before.is_read() || before.is_write() || before.kind == TranslationInvalidation
        }
        PriorAccesses::Read => returning_read || before.kind == ImplicitTagRead && !after_ttd,
        PriorAccesses::Write => before.kind == ExplicitWrite,
    }
}

fn intervening_ifb(
    ifbs: &BTreeSet<ProgramPoint>,
    before: ProgramPoint,
    after: ProgramPoint,
) -> bool {
    ifbs.range((Excluded(before), Unbounded))
        .next()
        .is_some_and(|&ifb| precedes(before, ifb) && precedes(ifb, after))
}

fn precedes(before: ProgramPoint, after: ProgramPoint) -> bool {
    before.pe == after.pe && before.instruction < after.instruction
}

fn is_full_dsb(barrier: Barrier) -> bool {
    barrier.kind == BarrierKind::Dsb && barrier.prior == PriorAccesses::All
}
