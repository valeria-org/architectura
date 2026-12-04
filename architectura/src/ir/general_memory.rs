use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{MemoryAccessRequest, TransactionModel};

use crate::ir::ssa::{SsaEdge, SsaEdgeKind, SsaIncoming};
use crate::ir::{
    BlockId, Completion, EventSite, Function, FunctionError, Node, Terminator, TransactionRegionId,
};

/// Stable, caller-owned identity for one assumed memory partition.
///
/// The identity does not assert that two classes are disjoint. That assertion
/// belongs to the caller and is recorded in [`MemoryPartitioning`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct MemoryClassId(pub u32);

impl MemoryClassId {
    /// The sole class used by the default whole-space analysis.
    pub const WHOLE_SPACE: Self = Self(0);
}

/// Provenance of the partition used to construct memory versions.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum MemoryPartitioning {
    /// Alias-insensitive default: every memory event shares one version chain.
    WholeSpace,
    /// Classes are trusted because the caller supplied an external assumption
    /// or proof identified by `label`; this analysis does not verify it.
    CallerAssumption { label: Box<str> },
}

/// Request-backed event kind exposed to a partition policy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemoryRequestKind {
    FaultReportingLoad,
    Load,
    ConditionalLoad,
    Store,
    ConditionalStore,
    AtomicRmw,
    AtomicCompareExchange,
    LoadExclusive,
    StoreExclusive,
}

/// One memory event presented to a caller partition policy.
#[derive(Clone, Copy, Debug)]
pub struct MemoryRequestEvent<'a> {
    pub site: EventSite,
    pub kind: MemoryRequestKind,
    pub request: &'a MemoryAccessRequest,
}

/// Caller classification of a request-backed memory event.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum MemoryClassSelection {
    /// The event touches every declared class.
    All,
    /// The event touches these classes. An empty collection is treated as
    /// unclassified and conservatively widened to every declared class.
    Classes(Vec<MemoryClassId>),
    /// No classification is available; conservatively touches every class.
    Unclassified,
}

impl MemoryClassSelection {
    pub fn one(class: MemoryClassId) -> Self {
        Self::Classes(vec![class])
    }

    pub fn classes(classes: impl IntoIterator<Item = MemoryClassId>) -> Self {
        Self::Classes(classes.into_iter().collect())
    }
}

/// Explicit caller assumption used to partition request-backed memory events.
///
/// Every event carrying a [`MemoryAccessRequest`] is classifiable. Intrinsics,
/// fences, and calls remain outside this hook and conservatively touch every
/// declared class.
pub trait MemoryPartitionPolicy {
    /// Non-empty identifier for the external assumption or proof justifying
    /// the partition. It is copied into the analysis result.
    fn assumption_label(&self) -> &str;

    /// Stable universe of classes. Ordering and duplicates do not affect the
    /// result; the analysis canonicalizes it by [`MemoryClassId`].
    fn classes(&self) -> &[MemoryClassId];

    /// Classify one request-backed event. Returning
    /// [`MemoryClassSelection::Unclassified`] or an empty class list widens the
    /// event to the complete class universe.
    fn classify_request(&self, event: MemoryRequestEvent<'_>) -> MemoryClassSelection;
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct MemoryToken(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemoryTokenSite {
    Entry {
        class: MemoryClassId,
    },
    /// Stable location of the memory event or barrier defining this token.
    Event {
        site: EventSite,
        class: MemoryClassId,
    },
    /// Unknown call-return memory effect. Calls always define every class.
    Call {
        block: BlockId,
        class: MemoryClassId,
    },
    Phi {
        block: BlockId,
        class: MemoryClassId,
    },
    /// Opaque memory version selected from the architecture-permitted subsets
    /// retained in [`ExceptionalMemorySsaState::PermittedSubset`]. This token is
    /// intentionally not an exact event version.
    PermittedSubset {
        site: EventSite,
        class: MemoryClassId,
    },
    /// Opaque exceptional version. Nonfaulting units of an AArch64 structured
    /// store may have arbitrary values.
    UnknownIfNonFaulting {
        site: EventSite,
        class: MemoryClassId,
    },
}

pub type MemoryClassState = BTreeMap<MemoryClassId, MemoryToken>;

/// One candidate store footprint on an exceptional edge. `classes` identifies
/// the affected caller partitions. The exceptional state specifies whether
/// the authored write or UNKNOWN values may be visible.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct PermittedMemoryMutation {
    pub site: EventSite,
    pub classes: BTreeSet<MemoryClassId>,
}

/// Memory-SSA state carried by an exact or architecture-selected exceptional
/// outcome. A permitted-subset outcome keeps its committed baseline and ordered
/// optional events, while `successor` contains explicitly opaque summary tokens
/// suitable for CFG joins. It must never be interpreted as one exact outcome.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum ExceptionalMemorySsaState {
    Exact(MemoryClassState),
    PermittedSubset {
        known_visible: MemoryClassState,
        optionally_visible: Vec<PermittedMemoryMutation>,
        successor: MemoryClassState,
    },
    UnknownIfNonFaulting {
        checkpoint: MemoryClassState,
        candidates: Vec<PermittedMemoryMutation>,
        successor: MemoryClassState,
    },
}

impl ExceptionalMemorySsaState {
    pub fn successor_state(&self) -> &MemoryClassState {
        match self {
            Self::Exact(state) => state,
            Self::PermittedSubset { successor, .. } | Self::UnknownIfNonFaulting { successor, .. } => {
                successor
            }
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MemoryTokenPhi {
    pub class: MemoryClassId,
    pub output: MemoryToken,
    pub inputs: BTreeMap<SsaIncoming, MemoryToken>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MemoryCallSsa {
    /// Versions visible to the unknown callee.
    pub inputs: MemoryClassState,
    /// Conservatively clobbered versions returned by the call.
    pub outputs: MemoryClassState,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ConservativeMemorySsa {
    /// Whether this result uses the default whole-space chain or a labeled
    /// caller assumption. Consumers must not silently treat caller classes as
    /// proven alias facts.
    pub partitioning: MemoryPartitioning,
    /// Canonical class order used for token allocation and result iteration.
    pub classes: Vec<MemoryClassId>,
    pub values: Vec<MemoryTokenSite>,
    /// Memory versions observed by each reading event, keyed by touched class.
    pub reads: BTreeMap<EventSite, MemoryClassState>,
    /// New versions produced by mutations and ordering barriers.
    pub writes: BTreeMap<EventSite, MemoryClassState>,
    /// Unknown call inputs and all-class return clobbers.
    pub calls: BTreeMap<BlockId, MemoryCallSsa>,
    /// Per-class merge nodes, sorted by class within each block.
    pub phis: BTreeMap<BlockId, Vec<MemoryTokenPhi>>,
    pub entry_state: BTreeMap<BlockId, MemoryClassState>,
    pub exit_state: BTreeMap<BlockId, MemoryClassState>,
    /// Exact or explicitly nondeterministic memory state on each exceptional
    /// event edge.
    pub exceptional_state: BTreeMap<EventSite, ExceptionalMemorySsaState>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConservativeMemoryError {
    Function(FunctionError),
    EmptyAssumptionLabel,
    EmptyClassUniverse,
    UnknownSelectedClass {
        site: EventSite,
        class: MemoryClassId,
    },
}

impl fmt::Display for ConservativeMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ConservativeMemoryError {}

impl From<FunctionError> for ConservativeMemoryError {
    fn from(value: FunctionError) -> Self {
        Self::Function(value)
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct EventClassEffects {
    reads: BTreeSet<MemoryClassId>,
    writes: BTreeSet<MemoryClassId>,
}

impl EventClassEffects {
    fn read(classes: BTreeSet<MemoryClassId>) -> Self {
        Self {
            reads: classes,
            writes: BTreeSet::new(),
        }
    }

    fn write(classes: BTreeSet<MemoryClassId>) -> Self {
        Self {
            reads: BTreeSet::new(),
            writes: classes,
        }
    }

    fn read_write(classes: &BTreeSet<MemoryClassId>) -> Self {
        Self {
            reads: classes.clone(),
            writes: classes.clone(),
        }
    }
}

struct PartitionPlan<'a> {
    partitioning: MemoryPartitioning,
    classes: BTreeSet<MemoryClassId>,
    policy: Option<&'a dyn MemoryPartitionPolicy>,
}

impl ConservativeMemorySsa {
    /// Build sound alias-insensitive memory SSA using one whole-space class.
    pub fn build(function: &Function) -> Result<Self, ConservativeMemoryError> {
        let classes = BTreeSet::from([MemoryClassId::WHOLE_SPACE]);
        Self::build_with_plan(
            function,
            PartitionPlan {
                partitioning: MemoryPartitioning::WholeSpace,
                classes,
                policy: None,
            },
        )
    }

    /// Build memory SSA under an explicit, labeled caller partition.
    ///
    /// This method performs no symbolic alias analysis and does not verify the
    /// supplied assumption. Unknown classifications and legacy effects widen
    /// to all classes.
    pub fn build_with_partition(
        function: &Function,
        policy: &dyn MemoryPartitionPolicy,
    ) -> Result<Self, ConservativeMemoryError> {
        if policy.assumption_label().is_empty() {
            return Err(ConservativeMemoryError::EmptyAssumptionLabel);
        }
        let classes: BTreeSet<_> = policy.classes().iter().copied().collect();
        if classes.is_empty() {
            return Err(ConservativeMemoryError::EmptyClassUniverse);
        }
        Self::build_with_plan(
            function,
            PartitionPlan {
                partitioning: MemoryPartitioning::CallerAssumption {
                    label: policy.assumption_label().into(),
                },
                classes,
                policy: Some(policy),
            },
        )
    }

    fn build_with_plan(
        function: &Function,
        plan: PartitionPlan<'_>,
    ) -> Result<Self, ConservativeMemoryError> {
        if function.completion != Completion::Complete {
            return Err(FunctionError::IncompleteFunction.into());
        }
        function.validate()?;
        // Explicit CFG edges are the complete input relation to this SSA.
        // Even a value-bearing indirect target leaves possible re-entry blocks
        // unknown, so accepting it could omit a reaching memory definition.
        if let Some((&id, _)) = function
            .blocks
            .iter()
            .find(|(_, block)| block.terminator.has_indirect_target())
        {
            return Err(FunctionError::UnresolvedIndirectTarget(id).into());
        }

        let mut values = Vec::new();
        let mut root_tokens = BTreeMap::new();
        for &class in &plan.classes {
            let token = allocate_token(&mut values, MemoryTokenSite::Entry { class });
            root_tokens.insert(class, token);
        }

        let mut event_effects = BTreeMap::new();
        for (&block_id, block) in &function.blocks {
            scan_block(block_id, block, |site, node| {
                if let Some(effects) = classify_event(site, node, &plan)? {
                    event_effects.insert(site, effects);
                }
                Ok::<_, ConservativeMemoryError>(())
            })?;
        }
        let exceptional_visibility = function.exceptional_memory_states()?;
        let permitted_candidates: BTreeMap<_, Vec<_>> = exceptional_visibility
            .iter()
            .map(|(&site, state)| {
                let candidates = state
                    .optionally_visible
                    .iter()
                    .chain(&state.unknown_if_nonfaulting)
                    .map(|mutation| PermittedMemoryMutation {
                        site: mutation.site,
                        classes: event_effects[&mutation.site].writes.clone(),
                    })
                    .collect();
                (site, candidates)
            })
            .collect();

        let mut event_defs = BTreeMap::new();
        for (&block_id, block) in &function.blocks {
            scan_block(block_id, block, |site, _| {
                if let Some(effects) = event_effects.get(&site) {
                    for &class in &effects.writes {
                        let token =
                            allocate_token(&mut values, MemoryTokenSite::Event { site, class });
                        event_defs.insert((site, class), token);
                    }
                }
                Ok::<_, ConservativeMemoryError>(())
            })?;
        }

        let mut call_defs = BTreeMap::new();
        for (&block_id, block) in &function.blocks {
            if matches!(block.terminator, Terminator::Call { .. }) {
                let mut outputs = BTreeMap::new();
                for &class in &plan.classes {
                    let token = allocate_token(
                        &mut values,
                        MemoryTokenSite::Call {
                            block: block_id,
                            class,
                        },
                    );
                    outputs.insert(class, token);
                }
                call_defs.insert(block_id, outputs);
            }
        }

        // Feed successors with opaque summary versions. Each site and affected
        // class gets one token, with the candidate relation retained separately.
        let exceptional_summary_sites: BTreeMap<_, _> = function
            .blocks
            .values()
            .flat_map(|block| {
                block.exceptional_edges.iter().filter_map(|edge| {
                    block
                        .fragments
                        .get(edge.site.fragment)
                        .filter(|fragment| {
                            matches!(
                                fragment.transaction,
                                TransactionModel::PermittedMemorySubset
                                    | TransactionModel::Aarch64StructuredStore
                            )
                        })
                        .map(|fragment| (edge.site, fragment.transaction))
                })
            })
            .collect();
        let mut permitted_subset_defs = BTreeMap::new();
        for (site, transaction) in exceptional_summary_sites {
            let mut summary = BTreeMap::new();
            let affected: BTreeSet<_> = permitted_candidates[&site]
                .iter()
                .flat_map(|mutation| mutation.classes.iter().copied())
                .collect();
            for class in affected {
                let definition = if transaction == TransactionModel::Aarch64StructuredStore {
                    MemoryTokenSite::UnknownIfNonFaulting { site, class }
                } else {
                    MemoryTokenSite::PermittedSubset { site, class }
                };
                let token = allocate_token(&mut values, definition);
                summary.insert(class, token);
            }
            permitted_subset_defs.insert(site, summary);
        }

        let incoming_sources = incoming_sources(function);
        let mut phi_tokens = BTreeMap::new();
        let mut entry_state: BTreeMap<_, _> = function
            .blocks
            .keys()
            .map(|&block| (block, root_tokens.clone()))
            .collect();
        let mut exit_state = entry_state.clone();
        let mut exceptional_state = BTreeMap::new();
        for block in function.blocks.values() {
            for edge in &block.exceptional_edges {
                exceptional_state
                    .entry(edge.site)
                    .or_insert_with(|| ExceptionalMemorySsaState::Exact(root_tokens.clone()));
            }
        }

        loop {
            let mut changed = false;
            for (&block_id, block) in &function.blocks {
                let mut incoming = BTreeMap::new();
                for &class in &plan.classes {
                    let source_values: Vec<_> = incoming_sources[&block_id]
                        .iter()
                        .copied()
                        .map(|source| {
                            (
                                source,
                                source_token(
                                    source,
                                    class,
                                    &root_tokens,
                                    &exit_state,
                                    &exceptional_state,
                                ),
                            )
                        })
                        .collect();
                    let distinct: BTreeSet<_> =
                        source_values.iter().map(|(_, token)| *token).collect();
                    let token = if distinct.len() == 1 {
                        *distinct
                            .iter()
                            .next()
                            .expect("incoming source is non-empty")
                    } else {
                        *phi_tokens.entry((block_id, class)).or_insert_with(|| {
                            allocate_token(
                                &mut values,
                                MemoryTokenSite::Phi {
                                    block: block_id,
                                    class,
                                },
                            )
                        })
                    };
                    incoming.insert(class, token);
                }

                let (mut outgoing, exceptional) = scan_memory_states(
                    block_id,
                    block,
                    incoming.clone(),
                    &event_effects,
                    &event_defs,
                    &permitted_candidates,
                    &permitted_subset_defs,
                );
                if let Some(outputs) = call_defs.get(&block_id) {
                    outgoing.clone_from(outputs);
                }
                changed |= entry_state.get(&block_id) != Some(&incoming);
                changed |= exit_state.get(&block_id) != Some(&outgoing);
                entry_state.insert(block_id, incoming);
                exit_state.insert(block_id, outgoing);
                for (site, state) in exceptional {
                    if exceptional_state.get(&site) != Some(&state) {
                        exceptional_state.insert(site, state);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut phis: BTreeMap<BlockId, Vec<MemoryTokenPhi>> = BTreeMap::new();
        for ((block, class), output) in phi_tokens {
            let inputs = incoming_sources[&block]
                .iter()
                .copied()
                .map(|source| {
                    (
                        source,
                        source_token(source, class, &root_tokens, &exit_state, &exceptional_state),
                    )
                })
                .collect();
            phis.entry(block).or_default().push(MemoryTokenPhi {
                class,
                output,
                inputs,
            });
        }

        let mut reads = BTreeMap::new();
        let mut writes = BTreeMap::new();
        let mut calls = BTreeMap::new();
        for (&block_id, block) in &function.blocks {
            let mut current = entry_state[&block_id].clone();
            scan_block(block_id, block, |site, _| {
                let Some(effects) = event_effects.get(&site) else {
                    return Ok::<_, ConservativeMemoryError>(());
                };
                if !effects.reads.is_empty() {
                    reads.insert(site, selected_state(&current, &effects.reads));
                }
                if !effects.writes.is_empty() {
                    let outputs = effects
                        .writes
                        .iter()
                        .copied()
                        .map(|class| (class, event_defs[&(site, class)]))
                        .collect::<BTreeMap<_, _>>();
                    current.extend(outputs.iter().map(|(&class, &token)| (class, token)));
                    writes.insert(site, outputs);
                }
                Ok::<_, ConservativeMemoryError>(())
            })?;
            if let Some(outputs) = call_defs.get(&block_id) {
                calls.insert(
                    block_id,
                    MemoryCallSsa {
                        inputs: current,
                        outputs: outputs.clone(),
                    },
                );
            }
        }

        Ok(Self {
            partitioning: plan.partitioning,
            classes: plan.classes.iter().copied().collect(),
            values,
            reads,
            writes,
            calls,
            phis,
            entry_state,
            exit_state,
            exceptional_state,
        })
    }
}

fn allocate_token(values: &mut Vec<MemoryTokenSite>, site: MemoryTokenSite) -> MemoryToken {
    let token = MemoryToken(values.len() as u32);
    values.push(site);
    token
}

fn classify_event(
    site: EventSite,
    node: &Node,
    plan: &PartitionPlan<'_>,
) -> Result<Option<EventClassEffects>, ConservativeMemoryError> {
    let request_backed: Option<(MemoryRequestKind, &MemoryAccessRequest)> = match node {
        Node::Load { request, .. } => Some((MemoryRequestKind::Load, request.as_ref())),
        Node::LoadTry { request, .. } => {
            Some((MemoryRequestKind::FaultReportingLoad, request.as_ref()))
        }
        Node::LoadCond { request, .. } => {
            Some((MemoryRequestKind::ConditionalLoad, request.as_ref()))
        }
        Node::Store { request, .. } => Some((MemoryRequestKind::Store, request.as_ref())),
        Node::StoreCond { request, .. } => {
            Some((MemoryRequestKind::ConditionalStore, request.as_ref()))
        }
        Node::AtomicRmw { event, .. } => Some((MemoryRequestKind::AtomicRmw, event.request())),
        Node::AtomicCmpxchg { event, .. } => {
            Some((MemoryRequestKind::AtomicCompareExchange, event.request()))
        }
        Node::LoadExcl { event, .. } => Some((MemoryRequestKind::LoadExclusive, event.request())),
        Node::StoreExcl { event, .. } => Some((MemoryRequestKind::StoreExclusive, event.request())),
        _ => None,
    };
    if let Some((kind, request)) = request_backed {
        let classes = select_request_classes(
            plan,
            MemoryRequestEvent {
                site,
                kind,
                request,
            },
        )?;
        return Ok(Some(match kind {
            MemoryRequestKind::FaultReportingLoad
            | MemoryRequestKind::Load
            | MemoryRequestKind::ConditionalLoad
            | MemoryRequestKind::LoadExclusive => EventClassEffects::read(classes),
            MemoryRequestKind::Store | MemoryRequestKind::ConditionalStore => {
                EventClassEffects::write(classes)
            }
            MemoryRequestKind::AtomicRmw
            | MemoryRequestKind::AtomicCompareExchange
            | MemoryRequestKind::StoreExclusive => EventClassEffects::read_write(&classes),
        }));
    }

    Ok(match node {
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            match (descriptor.may_read_memory(), descriptor.may_write_memory()) {
                (false, false) => None,
                (true, false) => Some(EventClassEffects::read(plan.classes.clone())),
                (false, true) => Some(EventClassEffects::write(plan.classes.clone())),
                (true, true) => Some(EventClassEffects::read_write(&plan.classes)),
            }
        }
        Node::Fence { .. } => Some(EventClassEffects::read_write(&plan.classes)),
        _ => None,
    })
}

fn select_request_classes(
    plan: &PartitionPlan<'_>,
    event: MemoryRequestEvent<'_>,
) -> Result<BTreeSet<MemoryClassId>, ConservativeMemoryError> {
    let Some(policy) = plan.policy else {
        return Ok(plan.classes.clone());
    };
    let selected = match policy.classify_request(event) {
        MemoryClassSelection::All | MemoryClassSelection::Unclassified => {
            return Ok(plan.classes.clone());
        }
        MemoryClassSelection::Classes(classes) if classes.is_empty() => {
            return Ok(plan.classes.clone());
        }
        MemoryClassSelection::Classes(classes) => classes,
    };
    let selected: BTreeSet<_> = selected.into_iter().collect();
    for &class in &selected {
        if !plan.classes.contains(&class) {
            return Err(ConservativeMemoryError::UnknownSelectedClass {
                site: event.site,
                class,
            });
        }
    }
    Ok(selected)
}

fn scan_memory_states(
    block_id: BlockId,
    block: &crate::ir::BasicBlock,
    mut state: MemoryClassState,
    event_effects: &BTreeMap<EventSite, EventClassEffects>,
    event_defs: &BTreeMap<(EventSite, MemoryClassId), MemoryToken>,
    permitted_candidates: &BTreeMap<EventSite, Vec<PermittedMemoryMutation>>,
    permitted_subset_defs: &BTreeMap<EventSite, MemoryClassState>,
) -> (
    MemoryClassState,
    BTreeMap<EventSite, ExceptionalMemorySsaState>,
) {
    let exceptional_sites: BTreeSet<_> = block
        .exceptional_edges
        .iter()
        .map(|edge| edge.site)
        .collect();
    let mut exceptional = BTreeMap::new();
    let mut active_region: Option<TransactionRegionId> = None;
    let mut checkpoint = state.clone();
    for (fragment_index, fragment) in block.fragments.iter().enumerate() {
        let continues =
            fragment.transaction_region.is_some() && fragment.transaction_region == active_region;
        if !continues {
            checkpoint = state.clone();
        }
        active_region = fragment.transaction_region;
        for (event, node) in fragment.nodes_with_ids() {
            let site = EventSite {
                block: block_id,
                fragment: fragment_index,
                event,
            };
            if exceptional_sites.contains(&site) {
                exceptional.insert(
                    site,
                    exceptional_memory_state(
                        fragment.transaction,
                        &checkpoint,
                        &state,
                        permitted_candidates.get(&site).map(Vec::as_slice),
                        permitted_subset_defs.get(&site),
                    ),
                );
            }
            if matches!(node, Node::Commit) {
                checkpoint = state.clone();
            }
            if let Some(effects) = event_effects.get(&site) {
                for &class in &effects.writes {
                    state.insert(class, event_defs[&(site, class)]);
                }
            }
        }
        let terminal = EventSite {
            block: block_id,
            fragment: fragment_index,
            event: crate::ir::EventId::TERMINAL,
        };
        if exceptional_sites.contains(&terminal) {
            exceptional.insert(
                terminal,
                exceptional_memory_state(
                    fragment.transaction,
                    &checkpoint,
                    &state,
                    permitted_candidates.get(&terminal).map(Vec::as_slice),
                    permitted_subset_defs.get(&terminal),
                ),
            );
        }
    }
    (state, exceptional)
}

fn exceptional_memory_state(
    transaction: TransactionModel,
    checkpoint: &MemoryClassState,
    current: &MemoryClassState,
    permitted_candidates: Option<&[PermittedMemoryMutation]>,
    permitted_subset_summary: Option<&MemoryClassState>,
) -> ExceptionalMemorySsaState {
    match transaction {
        TransactionModel::Restartable => ExceptionalMemorySsaState::Exact(checkpoint.clone()),
        TransactionModel::Progressive => ExceptionalMemorySsaState::Exact(current.clone()),
        TransactionModel::PermittedMemorySubset | TransactionModel::Aarch64StructuredStore => {
            let permitted_candidates = permitted_candidates
                .expect("every relational exceptional site has a candidate relation");
            if permitted_candidates.is_empty() {
                return ExceptionalMemorySsaState::Exact(checkpoint.clone());
            }
            let summaries = permitted_subset_summary
                .expect("every relational exceptional site has summary tokens");
            let mut successor = checkpoint.clone();
            for class in permitted_candidates
                .iter()
                .flat_map(|mutation| mutation.classes.iter().copied())
            {
                successor.insert(class, summaries[&class]);
            }
            if transaction == TransactionModel::Aarch64StructuredStore {
                ExceptionalMemorySsaState::UnknownIfNonFaulting {
                    checkpoint: checkpoint.clone(),
                    candidates: permitted_candidates.to_vec(),
                    successor,
                }
            } else {
                ExceptionalMemorySsaState::PermittedSubset {
                    known_visible: checkpoint.clone(),
                    optionally_visible: permitted_candidates.to_vec(),
                    successor,
                }
            }
        }
    }
}

fn selected_state(state: &MemoryClassState, classes: &BTreeSet<MemoryClassId>) -> MemoryClassState {
    classes
        .iter()
        .copied()
        .map(|class| (class, state[&class]))
        .collect()
}

fn incoming_sources(function: &Function) -> BTreeMap<BlockId, Vec<SsaIncoming>> {
    let mut incoming: BTreeMap<_, Vec<_>> = function
        .blocks
        .keys()
        .map(|&block| (block, Vec::new()))
        .collect();
    for (&from, block) in &function.blocks {
        match block.terminator {
            Terminator::Call {
                continuation: Some(crate::ir::CfgTarget::Block { block: to, .. }),
                ..
            } => incoming
                .get_mut(&to)
                .expect("validated call continuation")
                .push(SsaIncoming::Edge(SsaEdge {
                    from,
                    to,
                    kind: SsaEdgeKind::CallReturn,
                    site: None,
                })),
            _ => {
                for to in block.successors() {
                    incoming
                        .get_mut(&to)
                        .expect("validated successor")
                        .push(SsaIncoming::Edge(SsaEdge {
                            from,
                            to,
                            kind: SsaEdgeKind::Normal,
                            site: None,
                        }));
                }
            }
        }
        for edge in &block.exceptional_edges {
            incoming
                .get_mut(&edge.target)
                .expect("validated exceptional successor")
                .push(SsaIncoming::Edge(SsaEdge {
                    from,
                    to: edge.target,
                    kind: SsaEdgeKind::Unwind,
                    site: Some(edge.site),
                }));
        }
    }

    let reachable = function.reachable();
    for (&block, sources) in &mut incoming {
        if block == function.entry || !reachable.contains(&block) || sources.is_empty() {
            sources.push(SsaIncoming::Root(block));
        }
        sources.sort_unstable();
        sources.dedup();
    }
    incoming
}

fn source_token(
    source: SsaIncoming,
    class: MemoryClassId,
    roots: &MemoryClassState,
    exit_state: &BTreeMap<BlockId, MemoryClassState>,
    exceptional_state: &BTreeMap<EventSite, ExceptionalMemorySsaState>,
) -> MemoryToken {
    match source {
        SsaIncoming::Root(_) => roots[&class],
        SsaIncoming::Edge(edge) if edge.kind == SsaEdgeKind::Unwind => exceptional_state
            [&edge.site.expect("unwind edge has an event site")]
            .successor_state()[&class],
        SsaIncoming::Edge(edge) => exit_state[&edge.from][&class],
    }
}

fn scan_block<E>(
    block_id: BlockId,
    block: &crate::ir::BasicBlock,
    mut f: impl FnMut(EventSite, &Node) -> Result<(), E>,
) -> Result<(), E> {
    for (fragment, item) in block.fragments.iter().enumerate() {
        for (event, value) in item.nodes_with_ids() {
            f(
                EventSite {
                    block: block_id,
                    fragment,
                    event,
                },
                value,
            )?;
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{
        AddrSpace, AtomicAccess, AtomicDomain, AtomicOp, AtomicScope, AtomicUnit, Atomicity,
        ControlEffect, FenceAccess, FenceCompletion, FenceDomain, FenceKind, FenceRequest,
        FenceScope, IrEmitter, MemoryEventContract, MemoryEventKind, MemoryOrdering, RegisterDesc,
        TransactionModel,
    };

    use super::*;
    use crate::ir::{BasicBlock, ExceptionalEdge, RtlEmitter};

    const DATA: MemoryClassId = MemoryClassId(2);
    const AUX: MemoryClassId = MemoryClassId(9);

    struct AddressSpacePolicy {
        classes: Vec<MemoryClassId>,
    }

    impl AddressSpacePolicy {
        fn new() -> Self {
            // Deliberately unsorted with a duplicate: results must canonicalize.
            Self {
                classes: vec![AUX, DATA, AUX],
            }
        }
    }

    impl MemoryPartitionPolicy for AddressSpacePolicy {
        fn assumption_label(&self) -> &str {
            "test:address-spaces-are-disjoint"
        }

        fn classes(&self) -> &[MemoryClassId] {
            &self.classes
        }

        fn classify_request(&self, event: MemoryRequestEvent<'_>) -> MemoryClassSelection {
            match event.request.address_space {
                AddrSpace::Data => MemoryClassSelection::one(DATA),
                AddrSpace::Code => MemoryClassSelection::one(AUX),
                _ => MemoryClassSelection::Unclassified,
            }
        }
    }

    fn request(space: AddrSpace, bits: u16) -> MemoryAccessRequest {
        let mut request = crate::ir::test_memory_request(bits);
        request.address_space = space;
        request
    }

    fn atomic_rmw_event(space: AddrSpace, bits: u16) -> MemoryEventContract<crate::ir::ValueId> {
        let mut request = request(space, bits);
        request.ordering = MemoryOrdering::SequentiallyConsistent;
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        MemoryEventContract::unconditional(request, MemoryEventKind::ReadModifyWrite)
            .expect("test atomic event is valid")
    }

    fn full_fence() -> FenceRequest {
        FenceRequest::new(
            FenceKind::Memory,
            MemoryOrdering::SequentiallyConsistent,
            FenceScope::System,
            FenceDomain::FullSystem,
            FenceAccess::ReadsAndWrites,
            FenceCompletion::CompleteAccesses,
        )
    }

    fn single_block(fragment: crate::ir::Fragment) -> Function {
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        function
    }

    #[test]
    fn arbitrary_address_store_def_reaches_load() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.reg(RegisterDesc::physical(7, 1, 64));
        let value = emitter.imm(42, 32);
        emitter.store(address, value, crate::ir::test_memory_request(32));
        let _loaded = emitter.load(address, crate::ir::test_memory_request(32));
        let function = single_block(emitter.finish_legacy(ControlEffect::FallThrough));

        let ssa = ConservativeMemorySsa::build(&function).unwrap();
        assert_eq!(ssa.partitioning, MemoryPartitioning::WholeSpace);
        assert_eq!(ssa.classes, vec![MemoryClassId::WHOLE_SPACE]);
        let written = ssa.writes.values().next().unwrap();
        let observed = ssa.reads.values().next().unwrap();
        assert_eq!(observed, written);
    }

    #[test]
    fn memory_sites_keep_stable_event_ids_across_index_changing_dce() {
        let mut emitter = RtlEmitter::new();
        let _dead = emitter.imm(99, 64);
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(42, 8);
        emitter.store(address, value, crate::ir::test_memory_request(8));
        let _loaded = emitter.load(address, crate::ir::test_memory_request(8));
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(fragment.node_index(crate::ir::EventId(3)), Some(2));
        assert_eq!(fragment.node_index(crate::ir::EventId(4)), Some(3));
        let function = single_block(fragment);

        let ssa = ConservativeMemorySsa::build(&function).unwrap();
        assert!(ssa.writes.contains_key(&EventSite {
            block: BlockId(0),
            fragment: 0,
            event: crate::ir::EventId(3),
        }));
        assert!(ssa.reads.contains_key(&EventSite {
            block: BlockId(0),
            fragment: 0,
            event: crate::ir::EventId(4),
        }));
    }

    #[test]
    fn memory_ssa_rejects_value_bearing_indirect_open_world_cfg() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let _ = emitter.load(address, crate::ir::test_memory_request(8));
        let target = emitter.imm(0x2000, 64);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Jump(crate::ir::CfgTarget::Indirect {
            value: Some(crate::ir::BlockValue {
                fragment: 0,
                value: target,
            }),
            context: crate::ir::test_decode_edge(),
        });
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        assert_eq!(
            ConservativeMemorySsa::build(&function),
            Err(ConservativeMemoryError::Function(
                FunctionError::UnresolvedIndirectTarget(BlockId(0))
            ))
        );
    }

    #[test]
    fn caller_classes_are_independent_and_deterministic() {
        let mut emitter = RtlEmitter::new();
        let data_addr = emitter.imm(0x1000, 64);
        let aux_addr = emitter.imm(0x2000, 64);
        let data_value = emitter.imm(1, 8);
        let aux_value = emitter.imm(2, 8);
        emitter.store(data_addr, data_value, request(AddrSpace::Data, 8));
        let data_store = crate::ir::EventId(4);
        emitter.store(aux_addr, aux_value, request(AddrSpace::Code, 8));
        let aux_store = crate::ir::EventId(5);
        let _ = emitter.load(data_addr, request(AddrSpace::Data, 8));
        let data_load = crate::ir::EventId(6);
        let _ = emitter.load(aux_addr, request(AddrSpace::Code, 8));
        let aux_load = crate::ir::EventId(7);
        let function = single_block(emitter.finish_legacy(ControlEffect::FallThrough));
        let policy = AddressSpacePolicy::new();

        let first = ConservativeMemorySsa::build_with_partition(&function, &policy).unwrap();
        let second = ConservativeMemorySsa::build_with_partition(&function, &policy).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.classes, vec![DATA, AUX]);
        assert_eq!(
            first.partitioning,
            MemoryPartitioning::CallerAssumption {
                label: "test:address-spaces-are-disjoint".into(),
            }
        );

        let site = |event| EventSite {
            block: BlockId(0),
            fragment: 0,
            event,
        };
        assert_eq!(
            first.reads[&site(data_load)][&DATA],
            first.writes[&site(data_store)][&DATA]
        );
        assert_eq!(
            first.reads[&site(aux_load)][&AUX],
            first.writes[&site(aux_store)][&AUX]
        );
        assert!(!first.reads[&site(data_load)].contains_key(&AUX));
        assert!(!first.reads[&site(aux_load)].contains_key(&DATA));
    }

    #[test]
    fn unclassified_effects_fences_and_calls_touch_every_class() {
        let policy = AddressSpacePolicy::new();
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(1, 8);
        emitter.store(address, value, request(AddrSpace::Vendor(7), 8));
        let unknown_store = crate::ir::EventId(2);
        emitter.intrinsic("unknown-memory-effect", &[], &[]);
        let intrinsic = crate::ir::EventId(3);
        let _ = emitter.atomic_rmw(
            AtomicOp::Add,
            address,
            value,
            atomic_rmw_event(AddrSpace::Vendor(7), 8),
        );
        let atomic = crate::ir::EventId(4);
        emitter.fence(full_fence());
        let fence = crate::ir::EventId(5);
        let _ = emitter.load(address, request(AddrSpace::Data, 8));
        let data_load = crate::ir::EventId(6);
        let _ = emitter.load(address, request(AddrSpace::Code, 8));
        let aux_load = crate::ir::EventId(7);
        let function = single_block(emitter.finish_legacy(ControlEffect::FallThrough));
        let ssa = ConservativeMemorySsa::build_with_partition(&function, &policy).unwrap();
        let site = |event| EventSite {
            block: BlockId(0),
            fragment: 0,
            event,
        };
        assert_eq!(ssa.writes[&site(unknown_store)].len(), 2);
        assert_eq!(ssa.reads[&site(intrinsic)].len(), 2);
        assert_eq!(ssa.writes[&site(intrinsic)].len(), 2);
        assert_eq!(ssa.reads[&site(atomic)].len(), 2);
        assert_eq!(ssa.writes[&site(atomic)].len(), 2);
        assert_eq!(ssa.reads[&site(fence)].len(), 2);
        assert_eq!(ssa.writes[&site(fence)].len(), 2);
        assert_eq!(
            ssa.reads[&site(data_load)][&DATA],
            ssa.writes[&site(fence)][&DATA]
        );
        assert_eq!(
            ssa.reads[&site(aux_load)][&AUX],
            ssa.writes[&site(fence)][&AUX]
        );

        let mut call = BasicBlock::new(BlockId(0), 0x2000);
        call.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0x9000),
            continuation: Some(crate::ir::test_cfg_block(BlockId(1))),
        };
        let mut continuation = BasicBlock::new(BlockId(1), 0x2001);
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let _ = emitter.load(address, request(AddrSpace::Data, 8));
        let load = crate::ir::EventId(1);
        continuation
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        continuation.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(call);
        function.insert_block(continuation);
        function.mark_complete().unwrap();

        let ssa = ConservativeMemorySsa::build_with_partition(&function, &policy).unwrap();
        assert_eq!(ssa.calls[&BlockId(0)].inputs.len(), 2);
        assert_eq!(ssa.calls[&BlockId(0)].outputs.len(), 2);
        assert_eq!(
            ssa.reads[&EventSite {
                block: BlockId(1),
                fragment: 0,
                event: load,
            }][&DATA],
            ssa.calls[&BlockId(0)].outputs[&DATA]
        );
    }

    #[test]
    fn request_backed_atomics_participate_in_caller_partitioning() {
        let policy = AddressSpacePolicy::new();
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(1, 8);
        let _ = emitter.atomic_rmw(
            AtomicOp::Add,
            address,
            value,
            atomic_rmw_event(AddrSpace::Data, 8),
        );
        let data_atomic = crate::ir::EventId(2);
        let _ = emitter.atomic_rmw(
            AtomicOp::Add,
            address,
            value,
            atomic_rmw_event(AddrSpace::Code, 8),
        );
        let code_atomic = crate::ir::EventId(3);
        let function = single_block(emitter.finish_legacy(ControlEffect::FallThrough));
        let ssa = ConservativeMemorySsa::build_with_partition(&function, &policy).unwrap();
        let site = |event| EventSite {
            block: BlockId(0),
            fragment: 0,
            event,
        };

        assert_eq!(
            ssa.reads[&site(data_atomic)]
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![DATA]
        );
        assert_eq!(
            ssa.writes[&site(data_atomic)]
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![DATA]
        );
        assert_eq!(
            ssa.reads[&site(code_atomic)]
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![AUX]
        );
        assert_eq!(
            ssa.writes[&site(code_atomic)]
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![AUX]
        );
    }

    #[test]
    fn joins_and_exceptional_paths_merge_per_class_versions() {
        let policy = AddressSpacePolicy::new();
        let mut source = BasicBlock::new(BlockId(0), 0x3000);
        let mut emitter = RtlEmitter::new();
        emitter.set_transaction_model(TransactionModel::Progressive);
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(1, 8);
        emitter.store(address, value, request(AddrSpace::Data, 8));
        let first_store = crate::ir::EventId(2);
        let _ = emitter.load(address, request(AddrSpace::Code, 8));
        let faulting_load = crate::ir::EventId(3);
        source
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        source.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let exceptional_site = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: faulting_load,
        };
        source
            .exceptional_edges
            .push(ExceptionalEdge::unresolved(exceptional_site, BlockId(2)));

        let mut normal = BasicBlock::new(BlockId(1), 0x3001);
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(2, 8);
        emitter.store(address, value, request(AddrSpace::Data, 8));
        normal
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        normal.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(2)));

        let mut join = BasicBlock::new(BlockId(2), 0x3002);
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let _ = emitter.load(address, request(AddrSpace::Data, 8));
        let joined_load = crate::ir::EventId(1);
        join.fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        join.terminator = Terminator::Return { target: None };

        let mut function = Function::new(BlockId(0));
        for block in [source, normal, join] {
            function.insert_block(block);
        }
        function.mark_complete().unwrap();

        let ssa = ConservativeMemorySsa::build_with_partition(&function, &policy).unwrap();
        let source_store_site = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: first_store,
        };
        let ExceptionalMemorySsaState::Exact(progressive_state) =
            &ssa.exceptional_state[&exceptional_site]
        else {
            panic!("progressive exact state must not be summarized")
        };
        assert_eq!(
            progressive_state[&DATA], ssa.writes[&source_store_site][&DATA],
            "progressive exceptional state retains the earlier class-local store"
        );
        let phis = &ssa.phis[&BlockId(2)];
        assert_eq!(phis.len(), 1, "the untouched class needs no merge");
        let phi = &phis[0];
        assert_eq!(phi.class, DATA);
        assert!(phi.inputs.keys().any(|source| matches!(
            source,
            SsaIncoming::Edge(SsaEdge {
                kind: SsaEdgeKind::Normal,
                ..
            })
        )));
        assert!(phi.inputs.keys().any(|source| matches!(
            source,
            SsaIncoming::Edge(SsaEdge {
                kind: SsaEdgeKind::Unwind,
                site: Some(site),
                ..
            }) if *site == exceptional_site
        )));
        assert_eq!(
            ssa.reads[&EventSite {
                block: BlockId(2),
                fragment: 0,
                event: joined_load,
            }][&DATA],
            phi.output
        );

        function.block_mut(BlockId(0)).unwrap().fragments[0].transaction =
            TransactionModel::Restartable;
        function.mark_complete().unwrap();
        let restartable = ConservativeMemorySsa::build_with_partition(&function, &policy).unwrap();
        let ExceptionalMemorySsaState::Exact(restartable_state) =
            &restartable.exceptional_state[&exceptional_site]
        else {
            panic!("restartable state must be exact")
        };
        assert_eq!(
            restartable_state[&DATA],
            restartable.entry_state[&BlockId(0)][&DATA],
            "restartable exceptional state rolls the earlier store back to entry"
        );

        function.block_mut(BlockId(0)).unwrap().fragments[0].transaction =
            TransactionModel::PermittedMemorySubset;
        function.mark_complete().unwrap();
        let permitted = ConservativeMemorySsa::build_with_partition(&function, &policy).unwrap();
        let ExceptionalMemorySsaState::PermittedSubset {
            known_visible,
            optionally_visible,
            successor,
        } = &permitted.exceptional_state[&exceptional_site]
        else {
            panic!("the store subset must remain explicit")
        };
        assert_eq!(known_visible, &permitted.entry_state[&BlockId(0)]);
        assert_eq!(optionally_visible.len(), 1);
        assert_eq!(optionally_visible[0].site, source_store_site);
        assert_eq!(optionally_visible[0].classes, BTreeSet::from([DATA]));
        assert_eq!(successor[&AUX], known_visible[&AUX]);
        assert!(matches!(
            permitted.values[successor[&DATA].0 as usize],
            MemoryTokenSite::PermittedSubset { site, class: DATA }
                if site == exceptional_site
        ));
        assert_ne!(
            successor[&DATA], permitted.writes[&source_store_site][&DATA],
            "the unwind state must not choose the authored full-store outcome"
        );
        let subset_phi = permitted.phis[&BlockId(2)]
            .iter()
            .find(|phi| phi.class == DATA)
            .expect("subset unwind and normal path require a data-memory phi");
        let unwind_input = subset_phi
            .inputs
            .iter()
            .find_map(|(incoming, token)| {
                matches!(
                    incoming,
                    SsaIncoming::Edge(SsaEdge {
                        kind: SsaEdgeKind::Unwind,
                        site: Some(site),
                        ..
                    }) if *site == exceptional_site
                )
                .then_some(*token)
            })
            .expect("subset unwind input");
        assert_eq!(unwind_input, successor[&DATA]);
    }

    #[test]
    fn permitted_subset_memory_ssa_relates_mutations_before_and_after_each_fault_site() {
        let mut emitter = RtlEmitter::new();
        emitter.set_transaction_model(TransactionModel::PermittedMemorySubset);
        let address = emitter.imm(0x1000, 64);
        let first = emitter.imm(1, 8);
        emitter.store(address, first, crate::ir::test_memory_request(8));
        let second = emitter.imm(2, 8);
        emitter.store(address, second, crate::ir::test_memory_request(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let first_fault = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: crate::ir::EventId(2),
        };
        let second_fault = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: crate::ir::EventId(4),
        };
        let mut entry = BasicBlock::new(BlockId(0), 0x3500);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Return { target: None };
        for site in [first_fault, second_fault] {
            entry
                .exceptional_edges
                .push(ExceptionalEdge::unresolved(site, BlockId(1)));
        }
        let mut unwind = BasicBlock::new(BlockId(1), 0x3510);
        unwind.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(unwind);
        function.mark_complete().unwrap();

        let ssa = ConservativeMemorySsa::build(&function).unwrap();
        for (fault, other) in [(first_fault, second_fault), (second_fault, first_fault)] {
            let ExceptionalMemorySsaState::PermittedSubset {
                known_visible,
                optionally_visible,
                successor,
            } = &ssa.exceptional_state[&fault]
            else {
                panic!("each pair-store fault needs a subset relation")
            };
            assert_eq!(known_visible, &ssa.entry_state[&BlockId(0)]);
            assert_eq!(optionally_visible.len(), 1);
            assert_eq!(optionally_visible[0].site, other);
            let token = successor[&MemoryClassId::WHOLE_SPACE];
            assert!(matches!(
                ssa.values[token.0 as usize],
                MemoryTokenSite::PermittedSubset {
                    site,
                    class: MemoryClassId::WHOLE_SPACE
                } if site == fault
            ));
        }
    }

    #[test]
    fn branch_join_places_whole_memory_phi() {
        let mut function = Function::new(BlockId(0));
        let mut entry = BasicBlock::new(BlockId(0), 0x4000);
        let mut entry_emitter = RtlEmitter::new();
        let condition = entry_emitter.imm(1, 1);
        entry
            .fragments
            .push(entry_emitter.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Branch {
            condition: Some(crate::ir::BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut stored = BasicBlock::new(BlockId(1), 0x4001);
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0xfeed, 64);
        let value = emitter.imm(1, 8);
        emitter.store(address, value, crate::ir::test_memory_request(8));
        stored
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        stored.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut clean = BasicBlock::new(BlockId(2), 0x4002);
        clean.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut join = BasicBlock::new(BlockId(3), 0x4003);
        join.terminator = Terminator::Return { target: None };
        for block in [entry, stored, clean, join] {
            function.insert_block(block);
        }
        function.mark_complete().unwrap();

        let ssa = ConservativeMemorySsa::build(&function).unwrap();
        assert_eq!(ssa.phis[&BlockId(3)][0].inputs.len(), 2);
    }
}
