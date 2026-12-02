use std::collections::BTreeMap;

use architectura_core::{MemoryEventKind, OpaqueMemoryBehavior, ProgressModel, TransactionModel};

use crate::ir::{EventId, EventSite, ExceptionalSite, Function, FunctionError, Node};

/// Compatibility name for the unified stable function-level event location.
pub type MemoryEffectSite = EventSite;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MemoryMutationKind {
    Store,
    ConditionalStore,
    Atomic,
    StoreExclusive,
    UnknownIntrinsic,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MemoryMutation {
    pub site: MemoryEffectSite,
    pub kind: MemoryMutationKind,
}

/// Memory visibility relative to the transaction's latest committed baseline.
///
/// `known_visible` is an ordered suffix guaranteed to be visible,
/// `optionally_visible` is an authored-order list of individually permitted
/// mutations from the complete checkpoint segment, excluding the faulting
/// mutation itself. The list imposes neither an execution-order nor prefix
/// requirement. `rolled_back` is an ordered suffix guaranteed not to be visible.
/// The three sets are deliberately distinct so a consumer cannot collapse an
/// architecture-selected subset to one concrete memory state.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct ExceptionalMemoryState {
    pub checkpoint: Option<MemoryEffectSite>,
    pub progress: ProgressModel,
    pub known_visible: Vec<MemoryMutation>,
    pub optionally_visible: Vec<MemoryMutation>,
    pub rolled_back: Vec<MemoryMutation>,
}

impl Function {
    pub fn exceptional_memory_states(
        &self,
    ) -> Result<BTreeMap<ExceptionalSite, ExceptionalMemoryState>, FunctionError> {
        self.validate()?;
        let mut states = BTreeMap::new();
        for (&block_id, block) in self.blocks() {
            let requested: std::collections::BTreeSet<_> = block
                .exceptional_edges
                .iter()
                .map(|edge| edge.site)
                .collect();
            let permitted_candidates = permitted_subset_candidates(block_id, block, &requested);
            let mut active_region = None;
            let mut checkpoint = None;
            let mut pending = Vec::new();
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                let continues = fragment.transaction_region.is_some()
                    && fragment.transaction_region == active_region;
                if !continues {
                    checkpoint = None;
                    pending.clear();
                }
                active_region = fragment.transaction_region;
                for (node_id, node) in fragment.nodes_with_ids() {
                    let site = EventSite {
                        block: block_id,
                        fragment: fragment_index,
                        event: node_id,
                    };
                    if requested.contains(&site) {
                        let (known_visible, optionally_visible, rolled_back) = classify_pending(
                            fragment.transaction,
                            &pending,
                            permitted_candidates.get(&site).map(Vec::as_slice),
                        );
                        states.insert(
                            site,
                            ExceptionalMemoryState {
                                checkpoint,
                                progress: fragment.progress,
                                known_visible,
                                optionally_visible,
                                rolled_back,
                            },
                        );
                    }
                    if matches!(node, Node::Commit) {
                        checkpoint = Some(site);
                        pending.clear();
                    } else if let Some(kind) = mutation_kind(node) {
                        pending.push(MemoryMutation { site, kind });
                    }
                }
                let terminal = EventSite {
                    block: block_id,
                    fragment: fragment_index,
                    event: EventId::TERMINAL,
                };
                if requested.contains(&terminal) {
                    let (known_visible, optionally_visible, rolled_back) = classify_pending(
                        fragment.transaction,
                        &pending,
                        permitted_candidates.get(&terminal).map(Vec::as_slice),
                    );
                    states.insert(
                        terminal,
                        ExceptionalMemoryState {
                            checkpoint,
                            progress: fragment.progress,
                            known_visible,
                            optionally_visible,
                            rolled_back,
                        },
                    );
                }
            }
        }
        Ok(states)
    }
}

fn classify_pending(
    transaction: TransactionModel,
    pending: &[MemoryMutation],
    permitted_candidates: Option<&[MemoryMutation]>,
) -> (
    Vec<MemoryMutation>,
    Vec<MemoryMutation>,
    Vec<MemoryMutation>,
) {
    match transaction {
        TransactionModel::Restartable => (Vec::new(), Vec::new(), pending.to_vec()),
        TransactionModel::Progressive => (pending.to_vec(), Vec::new(), Vec::new()),
        TransactionModel::PermittedMemorySubset => (
            Vec::new(),
            permitted_candidates
                .expect("every permitted-subset exceptional site has a candidate relation")
                .to_vec(),
            Vec::new(),
        ),
    }
}

fn permitted_subset_candidates(
    block_id: crate::ir::BlockId,
    block: &crate::ir::BasicBlock,
    requested: &std::collections::BTreeSet<ExceptionalSite>,
) -> BTreeMap<ExceptionalSite, Vec<MemoryMutation>> {
    fn finish_segment(
        faults: &mut Vec<ExceptionalSite>,
        mutations: &mut Vec<MemoryMutation>,
        result: &mut BTreeMap<ExceptionalSite, Vec<MemoryMutation>>,
    ) {
        for fault in faults.drain(..) {
            result.insert(
                fault,
                mutations
                    .iter()
                    .copied()
                    .filter(|mutation| mutation.site != fault)
                    .collect(),
            );
        }
        mutations.clear();
    }

    let mut result = BTreeMap::new();
    let mut active_region = None;
    let mut faults = Vec::new();
    let mut mutations = Vec::new();
    for (fragment_index, fragment) in block.fragments.iter().enumerate() {
        let continues =
            fragment.transaction_region.is_some() && fragment.transaction_region == active_region;
        if !continues {
            finish_segment(&mut faults, &mut mutations, &mut result);
        }
        active_region = fragment.transaction_region;
        for (event, node) in fragment.nodes_with_ids() {
            let site = EventSite {
                block: block_id,
                fragment: fragment_index,
                event,
            };
            if requested.contains(&site)
                && matches!(
                    fragment.transaction,
                    TransactionModel::PermittedMemorySubset
                )
            {
                faults.push(site);
            }
            if matches!(node, Node::Commit) {
                finish_segment(&mut faults, &mut mutations, &mut result);
            } else if let Some(kind) = mutation_kind(node) {
                mutations.push(MemoryMutation { site, kind });
            }
        }
        let terminal = EventSite {
            block: block_id,
            fragment: fragment_index,
            event: EventId::TERMINAL,
        };
        if requested.contains(&terminal)
            && matches!(
                fragment.transaction,
                TransactionModel::PermittedMemorySubset
            )
        {
            faults.push(terminal);
        }
    }
    finish_segment(&mut faults, &mut mutations, &mut result);
    result
}

pub(crate) fn mutation_kind(node: &Node) -> Option<MemoryMutationKind> {
    match node {
        Node::Store { .. } => Some(MemoryMutationKind::Store),
        Node::StoreCond { .. } => Some(MemoryMutationKind::ConditionalStore),
        Node::AtomicRmw { .. } | Node::AtomicCmpxchg { .. } => Some(MemoryMutationKind::Atomic),
        Node::StoreExcl { .. } => Some(MemoryMutationKind::StoreExclusive),
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            match &descriptor.memory {
                OpaqueMemoryBehavior::None => None,
                OpaqueMemoryBehavior::Unknown => Some(MemoryMutationKind::UnknownIntrinsic),
                OpaqueMemoryBehavior::Events(events)
                    if events.iter().any(|event| {
                        matches!(
                            event.kind,
                            MemoryEventKind::ReadModifyWrite | MemoryEventKind::CompareExchange
                        )
                    }) =>
                {
                    Some(MemoryMutationKind::Atomic)
                }
                OpaqueMemoryBehavior::Events(events)
                    if events
                        .iter()
                        .any(|event| matches!(event.kind, MemoryEventKind::StoreExclusive)) =>
                {
                    Some(MemoryMutationKind::StoreExclusive)
                }
                OpaqueMemoryBehavior::Events(events)
                    if events.iter().any(|event| {
                        matches!(event.kind, MemoryEventKind::Write | MemoryEventKind::Opaque)
                    }) =>
                {
                    Some(MemoryMutationKind::Store)
                }
                OpaqueMemoryBehavior::Events(_) => None,
                _ => Some(MemoryMutationKind::UnknownIntrinsic),
            }
        }
        _ => None,
    }
}
