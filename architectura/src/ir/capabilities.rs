use std::collections::BTreeSet;

use architectura_core::{ProgressModel, TransactionModel};

use crate::ir::Function;

/// Backend capabilities needed to replay non-baseline function semantics.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum ReplayCapability {
    /// Multiple CFG block instances may carry the same source address.
    ContextClonedBlocks,
    /// Faulting nodes can transfer to an explicit exceptional successor.
    ExceptionalControl,
    /// A transaction checkpoint can span multiple instruction fragments.
    CrossFragmentTransactions,
    /// Exceptional state can expose effects completed after the last commit.
    ProgressiveExceptionalState,
    /// Exceptional state can retain an architecture-selected subset of ordered
    /// memory mutations without choosing one concrete memory outcome.
    PermittedMemorySubsetExceptionalState,
    /// Exceptional state can retain memory values that are UNKNOWN on
    /// nonfaulting units of an AArch64 structured store.
    UnknownNonFaultingMemoryExceptionalState,
    /// An exceptional edge can carry architectural UNKNOWN register values.
    UnknownRegisterExceptionalState,
    /// The emitted progress is a guaranteed prefix, not an exhaustive outcome.
    CanonicalPrefixProgress,
    /// Keyed instruction-execution choices can be materialized at a grouped
    /// root and reused by repeat body/latch fragments in other CFG blocks.
    InstructionExecutionChoiceGroups,
}

/// Capabilities implemented by one executable-CFG replay sink.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayCapabilities {
    pub context_cloned_blocks: bool,
    pub exceptional_control: bool,
    pub cross_fragment_transactions: bool,
    pub progressive_exceptional_state: bool,
    pub permitted_memory_subset_exceptional_state: bool,
    pub unknown_nonfaulting_memory_exceptional_state: bool,
    pub unknown_register_exceptional_state: bool,
    pub canonical_prefix_progress: bool,
    pub instruction_execution_choice_groups: bool,
}

impl ReplayCapabilities {
    pub const fn none() -> Self {
        Self {
            context_cloned_blocks: false,
            exceptional_control: false,
            cross_fragment_transactions: false,
            progressive_exceptional_state: false,
            permitted_memory_subset_exceptional_state: false,
            unknown_nonfaulting_memory_exceptional_state: false,
            unknown_register_exceptional_state: false,
            canonical_prefix_progress: false,
            instruction_execution_choice_groups: false,
        }
    }

    pub fn supports(self, capability: ReplayCapability) -> bool {
        match capability {
            ReplayCapability::ContextClonedBlocks => self.context_cloned_blocks,
            ReplayCapability::ExceptionalControl => self.exceptional_control,
            ReplayCapability::CrossFragmentTransactions => self.cross_fragment_transactions,
            ReplayCapability::ProgressiveExceptionalState => self.progressive_exceptional_state,
            ReplayCapability::PermittedMemorySubsetExceptionalState => {
                self.permitted_memory_subset_exceptional_state
            }
            ReplayCapability::UnknownNonFaultingMemoryExceptionalState => {
                self.unknown_nonfaulting_memory_exceptional_state
            }
            ReplayCapability::UnknownRegisterExceptionalState => {
                self.unknown_register_exceptional_state
            }
            ReplayCapability::CanonicalPrefixProgress => self.canonical_prefix_progress,
            ReplayCapability::InstructionExecutionChoiceGroups => {
                self.instruction_execution_choice_groups
            }
        }
    }
}

/// The non-baseline replay contract derived from a concrete function.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplayRequirements {
    required: BTreeSet<ReplayCapability>,
}

impl ReplayRequirements {
    pub fn contains(&self, capability: ReplayCapability) -> bool {
        self.required.contains(&capability)
    }

    pub fn iter(&self) -> impl Iterator<Item = ReplayCapability> + '_ {
        self.required.iter().copied()
    }

    pub fn unsupported_by(&self, capabilities: ReplayCapabilities) -> Vec<ReplayCapability> {
        self.iter()
            .filter(|&capability| !capabilities.supports(capability))
            .collect()
    }
}

impl Function {
    /// Derive semantic capabilities a replay sink must implement. Transaction
    /// details become requirements only when an explicit exceptional edge can
    /// observe them; on normal completion every transaction has fully committed.
    pub fn replay_requirements(&self) -> ReplayRequirements {
        let mut required = BTreeSet::new();
        let mut addresses = BTreeSet::new();
        let instruction_choices = self.instruction_execution_choice_plan().unwrap_or_default();
        let mut instruction_group_members = std::collections::BTreeMap::new();

        for block in self.blocks().values() {
            if !addresses.insert(block.start_address) {
                required.insert(ReplayCapability::ContextClonedBlocks);
            }
            for edge in &block.exceptional_edges {
                required.insert(ReplayCapability::ExceptionalControl);
                let Some(fragment) = block.fragments.get(edge.site.fragment) else {
                    continue;
                };
                if fragment.transaction_region.is_some() {
                    required.insert(ReplayCapability::CrossFragmentTransactions);
                }
                if matches!(fragment.transaction, TransactionModel::Progressive) {
                    required.insert(ReplayCapability::ProgressiveExceptionalState);
                }
                if matches!(
                    fragment.transaction,
                    TransactionModel::PermittedMemorySubset
                ) {
                    required.insert(ReplayCapability::PermittedMemorySubsetExceptionalState);
                }
                if let Some(node) = fragment
                    .node_index(edge.site.event)
                    .and_then(|index| fragment.nodes.get(index))
                {
                    if matches!(
                        fragment.transaction,
                        TransactionModel::Aarch64StructuredStore
                    ) && matches!(node, crate::ir::Node::Store { request, .. }
                            if request.structured_store_member.is_some())
                    {
                        required.insert(ReplayCapability::UnknownNonFaultingMemoryExceptionalState);
                    }
                    if node.aarch64_load_fault_destinations().is_some() {
                        required.insert(ReplayCapability::UnknownRegisterExceptionalState);
                    }
                }
                if matches!(fragment.progress, ProgressModel::CanonicalPrefix) {
                    required.insert(ReplayCapability::CanonicalPrefixProgress);
                }
            }
            for fragment in &block.fragments {
                if let Some(group) = fragment.instruction_execution_group() {
                    *instruction_group_members
                        .entry(group.id())
                        .or_insert(0usize) += 1;
                }
            }
        }

        if instruction_choices.iter().any(|(group, requests)| {
            !requests.is_empty()
                && instruction_group_members
                    .get(group)
                    .is_some_and(|members| *members > 1)
        }) {
            required.insert(ReplayCapability::InstructionExecutionChoiceGroups);
        }

        ReplayRequirements { required }
    }
}
