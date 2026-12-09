//! Bounded projection of the additional Arm DDI0617 A.a §B1.4 relations
//! over the current A64 flat explicit-data observation model.
//!
//! This checks one resolved RF/CO witness. It does not choose a witness,
//! change an observation, publish memory, or classify a stale version.
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use architectura_core::{LimitExceeded, ResourceKind, ResourceLimits};

use super::{
    ObservationCandidate, ObservationCause, ObservationEdge, ObservationError, ObservationEvent,
    ObservationGraph, ObservationId, ObservationLocation, ObservationProjection, ProgramPoint,
    VisibilityViolation,
};

/// One outer transaction considered committed in the supplied candidate.
/// Nested instructions contribute members to this single outer interval.
/// Program points use dynamic instruction order, independent of fetch PC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitInterval {
    pub start: ProgramPoint,
    pub commit: ProgramPoint,
}

/// Index into the caller's `CommitInterval` list.
pub type TransactionId = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TransactionCause {
    /// Program-ordered effects belong to different transactions (or only
    /// one belongs to a transaction). A participating interval is named.
    OutsideSameTransaction(TransactionId),
    /// A successful outer commit lies entirely between the two effects.
    /// This applies even when the interval has no memory effects.
    AcrossCommittedInterval(TransactionId),
    /// §B1.4 RKDFQ, first alternative. Replace the source of the original
    /// explicit Observed-by pair with a member of its transaction.
    ObservedBySourceMember {
        transaction: TransactionId,
        observation: ObservationEdge,
        origin: ObservationCause,
    },
    /// §B1.4 RKDFQ, second alternative. Replace the target of an original
    /// explicit Observed-by pair with a member of its transaction.
    ObservedByTargetMember {
        transaction: TransactionId,
        observation: ObservationEdge,
        origin: ObservationCause,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TransactionOrder {
    pub edge: ObservationEdge,
    pub cause: TransactionCause,
}

/// The anchor is novel relative to the preceding graph phase. The remaining
/// pairs return from anchor.after to anchor.before. Their independent reasons
/// are retained in `Projection::ordinary`, `boundaries`, and `observations`.
#[derive(Debug)]
pub struct CycleWitness {
    pub anchor: TransactionOrder,
    pub return_path: Vec<ObservationEdge>,
}

#[derive(Debug)]
pub enum Verdict {
    Consistent,
    OrdinaryViolation(VisibilityViolation),
    CommitBoundaryCycle(CycleWitness),
    TransactionalObservationCycle(CycleWitness),
}

#[derive(Debug)]
pub enum ProjectionError {
    Ordinary(ObservationError),
    Limit(LimitExceeded),
    InvalidInterval(TransactionId),
    UnsupportedEffect(ObservationId),
    EffectAtBoundary {
        effect: ObservationId,
        transaction: TransactionId,
    },
}

impl std::fmt::Display for ProjectionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ordinary(error) => error.fmt(formatter),
            Self::Limit(error) => error.fmt(formatter),
            Self::InvalidInterval(id) => write!(formatter, "invalid TME commit interval {id}"),
            Self::UnsupportedEffect(effect) => {
                write!(formatter, "effect {effect:?} is outside flat TME")
            }
            Self::EffectAtBoundary {
                effect,
                transaction,
            } => {
                write!(
                    formatter,
                    "memory effect {effect:?} at TME interval boundary {transaction}"
                )
            }
        }
    }
}

impl std::error::Error for ProjectionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ordinary(error) => Some(error),
            Self::Limit(error) => Some(error),
            _ => None,
        }
    }
}

impl From<LimitExceeded> for ProjectionError {
    fn from(error: LimitExceeded) -> Self {
        Self::Limit(error)
    }
}

/// Labels remain distinct even when a direct edge, a transaction boundary,
/// and a lifted observation have the same endpoints.
#[derive(Debug)]
pub struct Projection {
    pub ordinary: ObservationGraph,
    pub boundaries: BTreeSet<TransactionOrder>,
    pub observations: BTreeSet<TransactionOrder>,
    pub verdict: Verdict,
}

impl ObservationCandidate<'_> {
    /// Analyze the existing candidate as if all supplied intervals commit.
    /// Other active and aborted transaction effects must be absent. The
    /// caller owns a previously accepted history and must retain its chosen
    /// RF/CO when testing the new publication. Limits independently bound
    /// runtime observation analysis and this additional projection.
    pub fn analyze_flat_tme(
        &self,
        intervals: &[CommitInterval],
        instructions: Option<&ObservationProjection<'_>>,
        limits: &ResourceLimits,
    ) -> Result<Projection, ProjectionError> {
        limits.check(
            ResourceKind::IrEvents,
            (self.events.len() as u64).saturating_add(intervals.len() as u64),
        )?;
        let spans = Spans::new(self.events, intervals)?;
        let ordinary = match instructions {
            Some(instructions) => self.analyze_projected(instructions, limits),
            None => self.analyze(limits),
        }
        .map_err(ProjectionError::Ordinary)?;
        let mut budget = Budget {
            limits,
            work: 0,
            labels: ordinary.edges().len() as u64,
        };
        let boundaries = project_boundaries(self.events, &spans, &mut budget)?;
        let observations = project_observations(self.events, &ordinary, &spans, &mut budget)?;
        let verdict = if let Some(violation) = ordinary.violation() {
            Verdict::OrdinaryViolation(violation)
        } else {
            let mut adjacency: Vec<BTreeSet<ObservationId>> = ordinary
                .successors
                .iter()
                .map(|successors| successors.iter().copied().collect())
                .collect();
            if let Some(cycle) = extend_with_witness(&mut adjacency, &boundaries, &mut budget)? {
                Verdict::CommitBoundaryCycle(cycle)
            } else if let Some(cycle) =
                extend_with_witness(&mut adjacency, &observations, &mut budget)?
            {
                Verdict::TransactionalObservationCycle(cycle)
            } else {
                Verdict::Consistent
            }
        };
        Ok(Projection {
            ordinary,
            boundaries,
            observations,
            verdict,
        })
    }
}

struct Spans {
    by_pe: BTreeMap<u32, Vec<(TransactionId, CommitInterval)>>,
    membership: Vec<Option<TransactionId>>,
    members: Vec<Vec<ObservationId>>,
}

impl Spans {
    fn new(
        events: &[ObservationEvent],
        intervals: &[CommitInterval],
    ) -> Result<Self, ProjectionError> {
        let mut by_pe = BTreeMap::<_, Vec<(_, _)>>::new();
        for (id, interval) in intervals.iter().copied().enumerate() {
            if interval.start.pe != interval.commit.pe
                || interval.start.instruction >= interval.commit.instruction
            {
                return Err(ProjectionError::InvalidInterval(id));
            }
            by_pe
                .entry(interval.start.pe)
                .or_default()
                .push((id, interval));
        }
        for entries in by_pe.values_mut() {
            entries.sort_unstable_by_key(|(_, interval)| interval.start.instruction);
            for entries in entries.windows(2) {
                if entries[0].1.commit.instruction >= entries[1].1.start.instruction {
                    return Err(ProjectionError::InvalidInterval(entries[1].0));
                }
            }
        }
        let mut membership = vec![None; events.len()];
        let mut members = vec![Vec::new(); intervals.len()];
        for (index, event) in events.iter().copied().enumerate() {
            let effect = ObservationId(index);
            if !matches!(event.location, ObservationLocation::Data(_)) || !event.is_explicit() {
                return Err(ProjectionError::UnsupportedEffect(effect));
            }
            let Some(point) = event.point else {
                continue;
            };
            let Some(entries) = by_pe.get(&point.pe) else {
                continue;
            };
            let after = entries
                .partition_point(|(_, interval)| interval.start.instruction <= point.instruction);
            let Some((id, interval)) = after.checked_sub(1).map(|previous| entries[previous])
            else {
                continue;
            };
            if point == interval.start || point == interval.commit {
                return Err(ProjectionError::EffectAtBoundary {
                    effect,
                    transaction: id,
                });
            }
            if point.instruction < interval.commit.instruction {
                membership[index] = Some(id);
                members[id].push(effect);
            }
        }
        Ok(Self {
            by_pe,
            membership,
            members,
        })
    }
}

struct Budget<'a> {
    limits: &'a ResourceLimits,
    work: u64,
    labels: u64,
}

impl Budget<'_> {
    fn work(&mut self, work: u64) -> Result<(), LimitExceeded> {
        self.work = self.work.saturating_add(work);
        self.limits.check(ResourceKind::ExpansionOps, self.work)
    }

    fn add(
        &mut self,
        orders: &mut BTreeSet<TransactionOrder>,
        edge: ObservationEdge,
        cause: TransactionCause,
    ) -> Result<(), LimitExceeded> {
        let order = TransactionOrder { edge, cause };
        if !orders.contains(&order) {
            self.labels = self.labels.saturating_add(1);
            self.limits
                .check(ResourceKind::DependencyEdges, self.labels)?;
            orders.insert(order);
        }
        Ok(())
    }
}

fn project_boundaries(
    events: &[ObservationEvent],
    spans: &Spans,
    budget: &mut Budget<'_>,
) -> Result<BTreeSet<TransactionOrder>, ProjectionError> {
    let mut orders = BTreeSet::new();
    for (from, first) in events.iter().enumerate() {
        let Some(before) = first.point else {
            continue;
        };
        let Some(intervals) = spans.by_pe.get(&before.pe) else {
            continue;
        };
        for (to, last) in events.iter().enumerate() {
            budget.work(1)?;
            let Some(after) = last.point else {
                continue;
            };
            if before.pe != after.pe || before.instruction >= after.instruction {
                continue;
            }
            let edge = ObservationEdge::new(ObservationId(from), ObservationId(to));
            let (left, right) = (spans.membership[from], spans.membership[to]);
            if left != right {
                for transaction in [left, right].into_iter().flatten() {
                    budget.add(
                        &mut orders,
                        edge,
                        TransactionCause::OutsideSameTransaction(transaction),
                    )?;
                }
            }
            budget.work(intervals.len() as u64)?;
            for &(id, interval) in intervals {
                if before.instruction < interval.start.instruction
                    && interval.commit.instruction < after.instruction
                {
                    budget.add(
                        &mut orders,
                        edge,
                        TransactionCause::AcrossCommittedInterval(id),
                    )?;
                }
            }
        }
    }
    Ok(orders)
}

fn project_observations(
    events: &[ObservationEvent],
    ordinary: &ObservationGraph,
    spans: &Spans,
    budget: &mut Budget<'_>,
) -> Result<BTreeSet<TransactionOrder>, ProjectionError> {
    let mut orders = BTreeSet::new();
    // Only the original external explicit RF/CO/FR observation relation
    // is a seed. Neither transitive ob nor any lifted/ordering-only edge is.
    for relation in ordinary.edges() {
        budget.work(1)?;
        let origin = relation.cause;
        if !matches!(
            origin,
            ObservationCause::ExternalReadsFrom
                | ObservationCause::ExternalCoherence
                | ObservationCause::ExternalFromRead
        ) {
            continue;
        }
        let observation = relation.edge;
        let (Some(before), Some(after)) = (
            events[observation.before.0].point,
            events[observation.after.0].point,
        ) else {
            continue;
        };
        if before.pe == after.pe {
            continue;
        }
        if let Some(transaction) = spans.membership[observation.before.0] {
            for &member in &spans.members[transaction] {
                budget.work(1)?;
                let edge = ObservationEdge::new(member, observation.after);
                budget.add(
                    &mut orders,
                    edge,
                    TransactionCause::ObservedBySourceMember {
                        transaction,
                        observation,
                        origin,
                    },
                )?;
            }
        }
        if let Some(transaction) = spans.membership[observation.after.0] {
            for &member in &spans.members[transaction] {
                budget.work(1)?;
                let edge = ObservationEdge::new(observation.before, member);
                budget.add(
                    &mut orders,
                    edge,
                    TransactionCause::ObservedByTargetMember {
                        transaction,
                        observation,
                        origin,
                    },
                )?;
            }
        }
    }
    Ok(orders)
}

fn extend_with_witness(
    adjacency: &mut [BTreeSet<ObservationId>],
    phase: &BTreeSet<TransactionOrder>,
    budget: &mut Budget<'_>,
) -> Result<Option<CycleWitness>, LimitExceeded> {
    let mut novel = Vec::new();
    for &order in phase {
        budget.work(1)?;
        if adjacency[order.edge.before.0].insert(order.edge.after) {
            novel.push(order);
        }
    }
    // The preceding phase was acyclic. Every new cycle contains at least
    // one genuinely new pair, so an already-present pair cannot be its anchor.
    for anchor in novel {
        if let Some(return_path) = path(adjacency, anchor.edge.after, anchor.edge.before, budget)? {
            return Ok(Some(CycleWitness {
                anchor,
                return_path,
            }));
        }
    }
    Ok(None)
}

fn path(
    adjacency: &[BTreeSet<ObservationId>],
    from: ObservationId,
    to: ObservationId,
    budget: &mut Budget<'_>,
) -> Result<Option<Vec<ObservationEdge>>, LimitExceeded> {
    budget.work(adjacency.len() as u64)?;
    let mut previous = vec![None; adjacency.len()];
    let mut frontier = VecDeque::from([from]);
    previous[from.0] = Some(from);
    while let Some(current) = frontier.pop_front() {
        if current == to {
            let mut trail = Vec::new();
            let mut after = to;
            while after != from {
                let before = previous[after.0].expect("visited predecessor");
                trail.push(ObservationEdge::new(before, after));
                after = before;
            }
            trail.reverse();
            return Ok(Some(trail));
        }
        budget.work(1 + adjacency[current.0].len() as u64)?;
        for &next in &adjacency[current.0] {
            if previous[next.0].is_none() {
                previous[next.0] = Some(current);
                frontier.push_back(next);
            }
        }
    }
    Ok(None)
}
