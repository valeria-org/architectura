use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{
    ChoiceKey, ChoiceRequest, ChoiceScope, ControlCaseConstant, ControlStopReason,
    ControlTransferKind, ControlTrap, FaultKind, InstructionExecutionGroupId,
    InstructionExecutionRole, MaterializedDecodeEdge, SemanticPathElement, SemanticSite,
};

use crate::ir::{Event, EventSite, Fragment, ValidationError, ValueId};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BlockId(pub u32);

/// Destructive whole-function passes are forbidden until discovery has finalized
/// every block and edge.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Completion {
    #[default]
    Incomplete,
    Complete,
}

/// How control attempted to enter a detached repeat body/latch region.
///
/// A valid child program point follows its exact predecessor role either by
/// fragment adjacency or by a normal CFG edge. Every other entry would let
/// executable backends disagree about whether an instruction-execution choice
/// is still active.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum InstructionExecutionRegionEntryKind {
    FunctionEntry,
    MissingPredecessor,
    MissingRootPath,
    Normal,
    CallContinuation,
    Exceptional,
}

/// A function terminator's selector produced inside one instruction fragment of
/// the same block. Pure decoder-classified branches may leave this `None` until
/// their predicate is materialized by the CFG lifting driver.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlockValue {
    pub fragment: usize,
    pub value: ValueId,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CfgTarget {
    Block {
        block: BlockId,
        context: MaterializedDecodeEdge,
    },
    Direct {
        va: u64,
        context: MaterializedDecodeEdge,
    },
    Indirect {
        value: Option<BlockValue>,
        context: MaterializedDecodeEdge,
    },
}

impl CfgTarget {
    pub const fn context(&self) -> &MaterializedDecodeEdge {
        match self {
            Self::Block { context, .. }
            | Self::Direct { context, .. }
            | Self::Indirect { context, .. } => context,
        }
    }

    pub(crate) fn block(&self) -> Option<BlockId> {
        match self {
            Self::Block { block, .. } => Some(*block),
            Self::Direct { .. } | Self::Indirect { .. } => None,
        }
    }

    pub(crate) fn is_external(&self) -> bool {
        !matches!(self, Self::Block { .. })
    }

    fn value(&self) -> Option<BlockValue> {
        match self {
            Self::Indirect { value, .. } => *value,
            Self::Block { .. } | Self::Direct { .. } => None,
        }
    }

    fn is_indirect(&self) -> bool {
        matches!(self, Self::Indirect { .. })
    }

    fn has_unresolved_value(&self) -> bool {
        matches!(self, Self::Indirect { value: None, .. })
    }
}

/// Resolved CFG connectivity projected from each fragment's authoritative
/// [`architectura_core::SemanticControl`]. Every edge retains its materialized typed
/// decode-context transition; this projection never owns or duplicates the
/// instruction's schedules, fidelity, link, or repeat semantics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Terminator {
    Jump(CfgTarget),
    Branch {
        condition: Option<BlockValue>,
        taken: CfgTarget,
        fallthrough: CfgTarget,
    },
    Switch {
        selector: Option<BlockValue>,
        cases: Vec<(ControlCaseConstant, CfgTarget)>,
        default: CfgTarget,
    },
    /// The callee is outside this intraprocedural CFG. `continuation` is the
    /// return edge when known.
    Call {
        target: CfgTarget,
        continuation: Option<CfgTarget>,
    },
    Return {
        target: Option<BlockValue>,
    },
    Trap {
        trap: ControlTrap,
    },
    ConditionalTrap {
        condition: BlockValue,
        trap: ControlTrap,
        fallthrough: CfgTarget,
    },
    Stop {
        reason: ControlStopReason,
    },
    Repeat {
        continuation: CfgTarget,
    },
    Unreachable,
}

impl Terminator {
    /// Rewrite every fragment-local SSA reference carried by this terminator.
    ///
    /// The closure receives both the fragment index and value, which lets a
    /// function-level pass apply the remap returned by each fragment analysis.
    pub fn rewrite_values(&mut self, mut rewrite: impl FnMut(BlockValue) -> BlockValue) {
        fn target(target: &mut CfgTarget, rewrite: &mut impl FnMut(BlockValue) -> BlockValue) {
            if let CfgTarget::Indirect {
                value: Some(value), ..
            } = target
            {
                *value = rewrite(*value);
            }
        }

        match self {
            Self::Jump(to) => target(to, &mut rewrite),
            Self::Branch {
                condition,
                taken,
                fallthrough,
            } => {
                if let Some(value) = condition {
                    *value = rewrite(*value);
                }
                target(taken, &mut rewrite);
                target(fallthrough, &mut rewrite);
            }
            Self::Switch {
                selector,
                cases,
                default,
            } => {
                if let Some(value) = selector {
                    *value = rewrite(*value);
                }
                for (_, target_value) in cases {
                    target(target_value, &mut rewrite);
                }
                target(default, &mut rewrite);
            }
            Self::Call {
                target: call_target,
                continuation,
            } => {
                target(call_target, &mut rewrite);
                if let Some(continuation) = continuation {
                    target(continuation, &mut rewrite);
                }
            }
            Self::Return { target } => {
                if let Some(value) = target {
                    *value = rewrite(*value);
                }
            }
            Self::Repeat { continuation } => target(continuation, &mut rewrite),
            Self::ConditionalTrap {
                condition,
                fallthrough,
                ..
            } => {
                *condition = rewrite(*condition);
                target(fallthrough, &mut rewrite);
            }
            Self::Trap { .. } | Self::Stop { .. } | Self::Unreachable => {}
        }
    }

    pub fn successors(&self) -> Vec<BlockId> {
        let mut out = match self {
            Terminator::Jump(target) => target.block().into_iter().collect(),
            Terminator::Branch {
                taken, fallthrough, ..
            } => [taken, fallthrough]
                .into_iter()
                .filter_map(CfgTarget::block)
                .collect(),
            Terminator::Switch { cases, default, .. } => {
                let mut v: Vec<_> = cases
                    .iter()
                    .filter_map(|(_, target)| target.block())
                    .collect();
                v.extend(default.block());
                v
            }
            Terminator::Call { continuation, .. } => continuation
                .iter()
                .filter_map(|target| target.block())
                .collect(),
            Terminator::Repeat { continuation } => continuation.block().into_iter().collect(),
            Terminator::ConditionalTrap { fallthrough, .. } => {
                fallthrough.block().into_iter().collect()
            }
            Terminator::Return { .. }
            | Terminator::Trap { .. }
            | Terminator::Stop { .. }
            | Terminator::Unreachable => Vec::new(),
        };
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn exposes_register_state(&self) -> bool {
        match self {
            Terminator::Jump(target) => target.is_external(),
            Terminator::Branch {
                taken, fallthrough, ..
            } => taken.is_external() || fallthrough.is_external(),
            Terminator::Switch { cases, default, .. } => {
                default.is_external() || cases.iter().any(|(_, target)| target.is_external())
            }
            Terminator::Call { .. } | Terminator::Return { .. } | Terminator::Repeat { .. } => true,
            Terminator::ConditionalTrap { fallthrough, .. } => fallthrough.is_external(),
            Terminator::Stop { reason } => {
                !matches!(reason, ControlStopReason::ArchitecturallyUnreachable)
            }
            Terminator::Trap { .. } | Terminator::Unreachable => false,
        }
    }

    pub(crate) fn has_indirect_target(&self) -> bool {
        match self {
            Terminator::Jump(target) => target.is_indirect(),
            Terminator::Branch {
                taken, fallthrough, ..
            } => taken.is_indirect() || fallthrough.is_indirect(),
            Terminator::Switch { cases, default, .. } => {
                default.is_indirect() || cases.iter().any(|(_, target)| target.is_indirect())
            }
            Terminator::Call {
                target,
                continuation,
            } => target.is_indirect() || continuation.as_ref().is_some_and(CfgTarget::is_indirect),
            Terminator::Repeat { continuation } => continuation.is_indirect(),
            Terminator::ConditionalTrap { fallthrough, .. } => fallthrough.is_indirect(),
            Terminator::Return { .. }
            | Terminator::Trap { .. }
            | Terminator::Stop { .. }
            | Terminator::Unreachable => false,
        }
    }

    pub(crate) fn has_external_cfg_target(&self) -> bool {
        match self {
            Terminator::Jump(target) => target.is_external(),
            Terminator::Branch {
                taken, fallthrough, ..
            } => taken.is_external() || fallthrough.is_external(),
            Terminator::Switch { cases, default, .. } => {
                default.is_external() || cases.iter().any(|(_, target)| target.is_external())
            }
            Terminator::Call { .. } => true,
            Terminator::Repeat { continuation } => continuation.is_external(),
            Terminator::ConditionalTrap { fallthrough, .. } => fallthrough.is_external(),
            Terminator::Return { .. }
            | Terminator::Trap { .. }
            | Terminator::Stop { .. }
            | Terminator::Unreachable => false,
        }
    }

    fn has_unresolved_target(&self) -> bool {
        match self {
            Terminator::Jump(target) => target.has_unresolved_value(),
            Terminator::Branch {
                taken, fallthrough, ..
            } => taken.has_unresolved_value() || fallthrough.has_unresolved_value(),
            Terminator::Switch { cases, default, .. } => {
                default.has_unresolved_value()
                    || cases
                        .iter()
                        .any(|(_, target)| target.has_unresolved_value())
            }
            Terminator::Call {
                target,
                continuation,
            } => {
                target.has_unresolved_value()
                    || continuation
                        .as_ref()
                        .is_some_and(CfgTarget::has_unresolved_value)
            }
            Terminator::Repeat { continuation } => continuation.has_unresolved_value(),
            Terminator::ConditionalTrap { fallthrough, .. } => fallthrough.has_unresolved_value(),
            Terminator::Return { .. }
            | Terminator::Trap { .. }
            | Terminator::Stop { .. }
            | Terminator::Unreachable => false,
        }
    }

    fn value_refs(&self) -> Vec<BlockValue> {
        let mut values = Vec::new();
        match self {
            Terminator::Jump(to) => values.extend(to.value()),
            Terminator::Branch {
                condition,
                taken,
                fallthrough,
            } => {
                values.extend(*condition);
                values.extend(taken.value());
                values.extend(fallthrough.value());
            }
            Terminator::Switch {
                selector,
                cases,
                default,
            } => {
                values.extend(*selector);
                for (_, to) in cases {
                    values.extend(to.value());
                }
                values.extend(default.value());
            }
            Terminator::Call {
                target,
                continuation,
            } => {
                values.extend(target.value());
                values.extend(continuation.as_ref().and_then(CfgTarget::value));
            }
            Terminator::Return { target } => values.extend(*target),
            Terminator::Repeat { continuation } => values.extend(continuation.value()),
            Terminator::ConditionalTrap {
                condition,
                fallthrough,
                ..
            } => {
                values.push(*condition);
                values.extend(fallthrough.value());
            }
            Terminator::Trap { .. } | Terminator::Stop { .. } | Terminator::Unreachable => {}
        }
        values
    }

    fn targets(&self) -> Vec<&CfgTarget> {
        match self {
            Self::Jump(target) => vec![target],
            Self::Branch {
                taken, fallthrough, ..
            } => vec![taken, fallthrough],
            Self::Switch { cases, default, .. } => cases
                .iter()
                .map(|(_, target)| target)
                .chain(std::iter::once(default))
                .collect(),
            Self::Call {
                target,
                continuation,
            } => std::iter::once(target).chain(continuation.iter()).collect(),
            Self::Repeat { continuation } => vec![continuation],
            Self::ConditionalTrap { fallthrough, .. } => vec![fallthrough],
            Self::Return { .. } | Self::Trap { .. } | Self::Stop { .. } | Self::Unreachable => {
                Vec::new()
            }
        }
    }
}

#[derive(Clone, Debug)]
/// One CFG block instance. `start_address` is source-location metadata, not
/// identity: context cloning (notably annulled delay slots) may produce multiple
/// blocks at the same source VA with different successor context.
pub struct BasicBlock {
    pub id: BlockId,
    pub start_address: u64,
    /// Decode/semantic mode used for this block when known. Hand-built CFGs may
    /// leave it `None`; discovery drivers always set it.
    pub mode: Option<architectura_core::CpuMode>,
    pub fragments: Vec<Fragment>,
    pub terminator: Terminator,
    /// Exceptional transfers attached to exact potentially-faulting events.
    pub exceptional_edges: Vec<ExceptionalEdge>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ExceptionalEdge {
    pub site: ExceptionalSite,
    /// Lower values take architectural precedence when more than one exception
    /// can arise at this exact event. Equal values are explicitly unordered.
    pub priority: ExceptionPriority,
    /// `None` retains an unresolved memory/runtime exception class. Explicit
    /// `Fault`/`TrapIf` nodes and terminal traps must use their declared
    /// `FaultKind`.
    pub kind: Option<FaultKind>,
    pub target: BlockId,
}

impl ExceptionalEdge {
    pub const fn unresolved(site: ExceptionalSite, target: BlockId) -> Self {
        Self {
            site,
            priority: ExceptionPriority(0),
            kind: None,
            target,
        }
    }

    pub const fn fault(
        site: ExceptionalSite,
        target: BlockId,
        kind: FaultKind,
        priority: ExceptionPriority,
    ) -> Self {
        Self {
            site,
            priority,
            kind: Some(kind),
            target,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ExceptionPriority(pub u16);

/// Compatibility name for the unified stable function-level event location.
pub type ExceptionalSite = EventSite;

impl BasicBlock {
    pub fn new(id: BlockId, start_address: u64) -> Self {
        Self {
            id,
            start_address,
            mode: None,
            fragments: Vec::new(),
            terminator: Terminator::Unreachable,
            exceptional_edges: Vec::new(),
        }
    }

    pub fn successors(&self) -> Vec<BlockId> {
        self.terminator.successors()
    }

    pub fn cfg_successors(&self) -> Vec<BlockId> {
        let mut out = self.successors();
        for edge in &self.exceptional_edges {
            if !out.contains(&edge.target) {
                out.push(edge.target);
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct Function {
    pub(crate) entry: BlockId,
    pub(crate) blocks: BTreeMap<BlockId, BasicBlock>,
    /// Blocks whose default `Unreachable` terminator is a construction
    /// placeholder, not yet an architectural control decision.
    pub(crate) provisional_blocks: Box<[BlockId]>,
    /// Blocks entered from outside the function's own control flow besides
    /// `entry` (discovery's additional entries: exception handlers, ...).
    /// Passes that prune unreachable blocks keep them and their successors.
    pub(crate) additional_roots: Box<[BlockId]>,
    pub(crate) bundles: BTreeMap<crate::ir::OrderedBundleId, crate::ir::OrderedBundle>,
    pub(crate) completion: Completion,
    pub(crate) incompleteness: Box<crate::ir::LiftingIncompleteness>,
}

/// How a destructive whole-function pass establishes that its input is valid.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Admission {
    /// Validate the input: the pass is the outermost public operation.
    Validate,
    /// The caller validated the input, or the pass runs inside an outer
    /// [`Function::transactional_transform`] that validates the final
    /// candidate before publishing it.
    Prevalidated,
}

impl Function {
    pub fn new(entry: BlockId) -> Self {
        Self {
            entry,
            blocks: BTreeMap::new(),
            provisional_blocks: Box::default(),
            additional_roots: Box::default(),
            bundles: BTreeMap::new(),
            completion: Completion::Incomplete,
            incompleteness: Box::default(),
        }
    }

    /// Blocks entered from outside besides the entry (see `additional_roots`).
    pub fn additional_roots(&self) -> &[BlockId] {
        &self.additional_roots
    }

    /// Declares blocks entered from outside besides the entry; pruning keeps
    /// them.
    pub fn set_additional_roots(&mut self, roots: impl IntoIterator<Item = BlockId>) {
        let mut roots: Vec<BlockId> = roots.into_iter().collect();
        roots.sort_unstable();
        roots.dedup();
        self.additional_roots = roots.into_boxed_slice();
    }

    pub fn insert_block(&mut self, block: BasicBlock) -> Option<BasicBlock> {
        self.completion = Completion::Incomplete;
        self.remove_provisional_block(block.id);
        self.blocks.insert(block.id, block)
    }

    /// Insert a block whose current terminator is only a construction
    /// placeholder.
    ///
    /// Unlike ordinary [`Self::insert_block`], this block prevents
    /// [`Self::mark_complete`] until its terminator is explicitly sealed or the
    /// block is replaced through `insert_block`. This preserves the existing
    /// meaning of `BasicBlock::new` for callers that intentionally model an
    /// architectural `Unreachable` terminal.
    pub fn insert_provisional_block(&mut self, block: BasicBlock) -> Option<BasicBlock> {
        self.completion = Completion::Incomplete;
        self.add_provisional_block(block.id);
        self.blocks.insert(block.id, block)
    }

    /// Declare the current terminator of an existing provisional block to be
    /// architecturally intentional. Returns whether a provisional seal was
    /// removed.
    pub fn seal_block_terminator(&mut self, block: BlockId) -> bool {
        if !self.blocks.contains_key(&block) {
            return false;
        }
        let removed = self.remove_provisional_block(block);
        if removed {
            self.completion = Completion::Incomplete;
        }
        removed
    }

    /// Whether a block still carries a construction-only terminator.
    pub fn is_block_provisional(&self, block: BlockId) -> bool {
        self.provisional_blocks.binary_search(&block).is_ok()
    }

    fn add_provisional_block(&mut self, block: BlockId) {
        let Err(index) = self.provisional_blocks.binary_search(&block) else {
            return;
        };
        let mut blocks = self.provisional_blocks.to_vec();
        blocks.insert(index, block);
        self.provisional_blocks = blocks.into_boxed_slice();
    }

    fn remove_provisional_block(&mut self, block: BlockId) -> bool {
        let Ok(index) = self.provisional_blocks.binary_search(&block) else {
            return false;
        };
        let mut blocks = self.provisional_blocks.to_vec();
        blocks.remove(index);
        self.provisional_blocks = blocks.into_boxed_slice();
        true
    }

    pub fn entry(&self) -> BlockId {
        self.entry
    }

    pub fn blocks(&self) -> &BTreeMap<BlockId, BasicBlock> {
        &self.blocks
    }

    pub fn completion(&self) -> Completion {
        self.completion
    }

    pub fn block(&self, id: BlockId) -> Option<&BasicBlock> {
        self.blocks.get(&id)
    }

    pub fn block_mut(&mut self, id: BlockId) -> Option<&mut BasicBlock> {
        self.completion = Completion::Incomplete;
        self.blocks.get_mut(&id)
    }

    /// Resolve a stable function-level event location.
    pub fn resolve_event(&self, site: EventSite) -> Option<Event<'_>> {
        self.blocks
            .get(&site.block)?
            .fragments
            .get(site.fragment)?
            .event(site.event)
    }

    pub fn resolve_event_origin(
        &self,
        site: EventSite,
    ) -> Option<(&crate::ir::OriginGraph, crate::ir::OriginId)> {
        let fragment = self.blocks.get(&site.block)?.fragments.get(site.fragment)?;
        Some((fragment.origin_graph(), fragment.event_origin(site.event)?))
    }

    /// Resolve a site only when it denotes a potentially faulting event.
    pub fn resolve_fault_event(&self, site: EventSite) -> Option<Event<'_>> {
        self.resolve_event(site)
            .filter(|event| event.operation.may_fault())
    }

    /// Resolve a site only when it denotes a memory event.
    pub fn resolve_memory_event(&self, site: EventSite) -> Option<Event<'_>> {
        self.resolve_event(site)
            .filter(|event| event.operation.is_memory_event())
    }

    pub fn mark_complete(&mut self) -> Result<(), FunctionError> {
        let mut candidate = self.clone();
        candidate.sync_terminator_roots();
        candidate.validate()?;
        candidate.seal_complete_validated()?;
        *self = candidate;
        Ok(())
    }

    /// Mark a function complete whose terminator roots are synchronized and
    /// which the caller has just validated in full.
    ///
    /// Only the completion metadata changes, so only the checks of
    /// [`Self::validate`] that read it run again; the result is exactly as
    /// valid as a full revalidation would find it.
    fn seal_complete_validated(&mut self) -> Result<(), FunctionError> {
        self.validate_completion()?;
        if self.incompleteness.state() == crate::ir::IncompletenessState::Absent {
            self.incompleteness
                .declare_complete()
                .expect("absent incompleteness metadata carries no records");
        }
        self.completion = Completion::Complete;
        self.incompleteness
            .validate()
            .map_err(|source| FunctionError::InvalidIncompleteness(Box::new(source)))?;
        self.validate_completion()
    }

    pub(crate) fn ensure_destructive_transform_allowed(&self) -> Result<(), FunctionError> {
        if self.completion != Completion::Complete {
            return Err(FunctionError::IncompleteFunction);
        }
        for (&block, body) in &self.blocks {
            if let Some(fragment) = body
                .fragments
                .iter()
                .position(|fragment| fragment.observation_set().has_bindings())
            {
                return Err(FunctionError::ObservationBoundFragment { block, fragment });
            }
        }
        Ok(())
    }

    /// Optimize every fragment while preserving references owned by this
    /// function rather than by the fragment itself.
    ///
    /// Fragment value identifiers are local, but terminators and delayed
    /// ordered-bundle predicates retain them outside the fragment.  A local
    /// identity/CSE rewrite can replace such a value and delete its producer.
    /// This boundary seeds every outer reference as a root, consumes the value
    /// mappings returned by [`Fragment::optimize`], and updates all containing
    /// references before validation.  Whole-function passes (including
    /// register DCE) must use this helper instead of calling
    /// [`Fragment::optimize`] directly.
    ///
    pub fn optimize_fragments(
        &mut self,
        config: crate::ir::OptimizeConfig,
    ) -> Result<Vec<(BlockId, usize, crate::ir::OptimizeStats)>, FunctionError> {
        self.transactional_transform(|candidate| {
            candidate
                .optimize_fragments_preserving_outer_values_in_place(config, Admission::Validate)
        })
    }

    /// Return every fragment-local value retained by a containing function
    /// boundary.
    ///
    /// This includes terminator operands and delayed-bundle predicate captures.
    /// Custom whole-function transforms should root these sites before local
    /// DCE, then publish their aliases through
    /// [`Self::rewrite_outer_value_references`].
    pub fn outer_value_references(&self) -> Vec<crate::ir::FunctionValueSite> {
        let mut references = Vec::new();
        for (&block_id, block) in &self.blocks {
            for reference in block.terminator.value_refs() {
                references.push(crate::ir::FunctionValueSite {
                    block: block_id,
                    fragment: reference.fragment,
                    value: reference.value,
                });
            }
        }
        references.extend(self.bundles.values().filter_map(|bundle| {
            bundle
                .predicate()
                .map(|predicate| crate::ir::FunctionValueSite {
                    block: predicate.site.block,
                    fragment: predicate.site.fragment,
                    value: predicate.value,
                })
        }));
        references.sort_unstable();
        references.dedup();
        references
    }

    /// Transactionally rewrite all containing-function references to local SSA
    /// values while preserving their block and fragment coordinates.
    ///
    /// The closure is evaluated once per distinct site. Bundle producer event
    /// locations are refreshed after the value rewrite, and an invalid or
    /// producerless result is rolled back. This is the publication boundary for
    /// a custom pass that optimized fragments on a detached function candidate.
    /// The mutation invalidates function completion; callers must explicitly
    /// seal the completed transform with [`Self::mark_complete`].
    pub fn rewrite_outer_value_references(
        &mut self,
        mut rewrite: impl FnMut(crate::ir::FunctionValueSite) -> ValueId,
    ) -> Result<(), FunctionError> {
        let rewrites: BTreeMap<_, _> = self
            .outer_value_references()
            .into_iter()
            .map(|site| (site, rewrite(site)))
            .collect();
        self.transactional_transform(move |candidate| {
            candidate.completion = Completion::Incomplete;
            for (&block_id, block) in &mut candidate.blocks {
                block.terminator.rewrite_values(|mut reference| {
                    let site = crate::ir::FunctionValueSite {
                        block: block_id,
                        fragment: reference.fragment,
                        value: reference.value,
                    };
                    if let Some(&value) = rewrites.get(&site) {
                        reference.value = value;
                    }
                    reference
                });
            }
            for bundle in candidate.bundles.values_mut() {
                let crate::ir::OrderedBundleContract::Delayed {
                    predicate: Some(predicate),
                    ..
                } = &mut bundle.contract
                else {
                    continue;
                };
                let site = crate::ir::FunctionValueSite {
                    block: predicate.site.block,
                    fragment: predicate.site.fragment,
                    value: predicate.value,
                };
                if let Some(&value) = rewrites.get(&site) {
                    predicate.value = value;
                }
            }
            candidate.refresh_ordered_bundles()?;
            candidate.sync_terminator_roots();
            // The transaction validates the complete candidate before publishing.
            Ok(())
        })
    }

    /// In-place implementation for another transactional whole-function pass.
    /// Callers outside this crate use [`Self::optimize_fragments`] so a late
    /// cross-fragment validation failure cannot publish partial rewrites.
    ///
    /// The result is not validated here: every caller runs inside a
    /// [`Self::transactional_transform`] that validates the final candidate.
    pub(crate) fn optimize_fragments_preserving_outer_values_in_place(
        &mut self,
        config: crate::ir::OptimizeConfig,
        admission: Admission,
    ) -> Result<Vec<(BlockId, usize, crate::ir::OptimizeStats)>, FunctionError> {
        self.admit_destructive_transform(admission)?;

        let sites: Vec<_> = self
            .blocks
            .iter()
            .flat_map(|(&block, body)| {
                (0..body.fragments.len()).map(move |fragment| (block, fragment))
            })
            .collect();
        let mut results = Vec::with_capacity(sites.len());

        for (block_id, fragment_index) in sites {
            // The admitted function validated every fragment, and rewriting
            // one fragment's outer references never changes another fragment.
            let local = self
                .blocks
                .get_mut(&block_id)
                .expect("fragment site was collected from this function")
                .fragments[fragment_index]
                .optimize_prevalidated(config)
                .map_err(|source| FunctionError::InvalidFragment {
                    block: block_id,
                    source,
                })?;
            let remaps: BTreeMap<_, _> = local
                .mappings
                .values
                .iter()
                .map(|mapping| (mapping.old, mapping.new))
                .collect();
            let remap = |value: ValueId| remaps.get(&value).copied().flatten().unwrap_or(value);

            self.blocks
                .get_mut(&block_id)
                .expect("fragment site was collected from this function")
                .terminator
                .rewrite_values(|mut reference| {
                    if reference.fragment == fragment_index {
                        reference.value = remap(reference.value);
                    }
                    reference
                });
            for bundle in self.bundles.values_mut() {
                let crate::ir::OrderedBundleContract::Delayed {
                    predicate: Some(predicate),
                    ..
                } = &mut bundle.contract
                else {
                    continue;
                };
                if predicate.site.block == block_id && predicate.site.fragment == fragment_index {
                    predicate.value = remap(predicate.value);
                }
            }
            prune_exceptional_edges(
                self.blocks
                    .get_mut(&block_id)
                    .expect("fragment site was collected from this function"),
                fragment_index,
                &local.mappings,
            );
            results.push((block_id, fragment_index, local));
        }

        self.refresh_ordered_bundles()?;
        self.sync_terminator_roots();
        Ok(results)
    }

    /// Check that a destructive whole-function transform may run, and
    /// synchronize terminator roots. [`Admission::Validate`] also validates
    /// the function; [`Admission::Prevalidated`] trusts the caller.
    pub(crate) fn admit_destructive_transform(
        &mut self,
        admission: Admission,
    ) -> Result<(), FunctionError> {
        self.ensure_destructive_transform_allowed()?;
        self.sync_terminator_roots();
        if admission == Admission::Validate {
            self.validate()?;
        }
        Ok(())
    }

    /// Apply a destructive whole-function transform to a detached candidate,
    /// validate the complete candidate, and publish it only on success.
    ///
    /// Individual passes still validate their own preconditions so diagnostics
    /// remain local to the operation. This outer boundary protects callers from
    /// both a mid-pass error and a late cross-fragment/CFG validation failure,
    /// and is the only validation of the transform's result: nested passes run
    /// with [`Admission::Prevalidated`] and do not validate their own output.
    pub(crate) fn transactional_transform<T, E>(
        &mut self,
        transform: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<FunctionError>,
    {
        let mut candidate = self.clone();
        let result = transform(&mut candidate)?;
        candidate.validate().map_err(E::from)?;
        *self = candidate;
        Ok(result)
    }

    pub fn predecessors(&self, include_unwind: bool) -> BTreeMap<BlockId, Vec<BlockId>> {
        let mut preds: BTreeMap<BlockId, Vec<BlockId>> =
            self.blocks.keys().map(|&id| (id, Vec::new())).collect();
        for (&id, block) in &self.blocks {
            let successors = if include_unwind {
                block.cfg_successors()
            } else {
                block.successors()
            };
            for successor in successors {
                preds.entry(successor).or_default().push(id);
            }
        }
        for values in preds.values_mut() {
            values.sort_unstable();
            values.dedup();
        }
        preds
    }

    pub fn reachable(&self) -> BTreeSet<BlockId> {
        let mut seen = BTreeSet::new();
        let mut stack = vec![self.entry];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some(block) = self.blocks.get(&id) {
                stack.extend(block.cfg_successors());
            }
        }
        seen
    }

    /// Deterministic reverse-postorder for executable replay. Every reachable
    /// dominator precedes the blocks it dominates. Each unreachable component
    /// is appended in its own reverse-postorder, preferring a grouped
    /// instruction Root as the component seed so detached Body/Latch fragments
    /// never replay before their predeclaration boundary merely because their
    /// block identifiers are smaller.
    pub(crate) fn replay_block_order(&self) -> Vec<BlockId> {
        fn visit(
            function: &Function,
            id: BlockId,
            seen: &mut BTreeSet<BlockId>,
            postorder: &mut Vec<BlockId>,
        ) {
            if !seen.insert(id) {
                return;
            }
            if let Some(block) = function.blocks.get(&id) {
                for successor in block.cfg_successors() {
                    visit(function, successor, seen, postorder);
                }
            }
            postorder.push(id);
        }

        fn append_component(
            function: &Function,
            seed: BlockId,
            seen: &mut BTreeSet<BlockId>,
            order: &mut Vec<BlockId>,
        ) {
            let mut postorder = Vec::new();
            visit(function, seed, seen, &mut postorder);
            postorder.reverse();
            order.extend(postorder);
        }

        let mut seen = BTreeSet::new();
        let mut order = Vec::new();
        append_component(self, self.entry, &mut seen, &mut order);
        let seeds = self
            .blocks
            .iter()
            .filter(|(_, block)| {
                block.fragments.iter().any(|fragment| {
                    fragment
                        .instruction_execution_group()
                        .is_some_and(|group| group.role() == InstructionExecutionRole::Root)
                })
            })
            .map(|(&block, _)| block)
            .chain(self.blocks.keys().copied())
            .collect::<Vec<_>>();
        for seed in seeds {
            if !seen.contains(&seed) {
                append_component(self, seed, &mut seen, &mut order);
            }
        }
        order
    }

    pub(crate) fn instruction_execution_choice_plan(
        &self,
    ) -> Result<BTreeMap<InstructionExecutionGroupId, Vec<ChoiceRequest>>, FunctionError> {
        #[derive(Default)]
        struct GroupInfo {
            roles: BTreeMap<InstructionExecutionRole, (BlockId, usize)>,
            requests: BTreeMap<ChoiceKey, ChoiceRequest>,
        }

        let mut groups: BTreeMap<InstructionExecutionGroupId, GroupInfo> = BTreeMap::new();
        for (&block_id, block) in &self.blocks {
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                let Some(group) = fragment.instruction_execution_group() else {
                    continue;
                };
                let info = groups.entry(group.id()).or_default();
                if let Some(&(first_block, first_fragment)) = info.roles.get(&group.role()) {
                    return Err(FunctionError::DuplicateInstructionExecutionRole {
                        group: group.id(),
                        role: group.role(),
                        first_block,
                        first_fragment,
                        second_block: block_id,
                        second_fragment: fragment_index,
                    });
                }
                info.roles.insert(group.role(), (block_id, fragment_index));

                for node in &fragment.nodes {
                    let crate::ir::Node::Choice { spec, .. } = node else {
                        continue;
                    };
                    if spec.request.scope != ChoiceScope::InstructionExecution {
                        continue;
                    }
                    let key = spec
                        .request
                        .correlation
                        .expect("validated instruction-execution choices carry a key");
                    if let Some(existing) = info.requests.get(&key) {
                        if *existing != spec.request {
                            return Err(FunctionError::IncompatibleInstructionExecutionChoice {
                                group: group.id(),
                                key,
                            });
                        }
                    } else {
                        info.requests.insert(key, spec.request);
                    }
                }
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum RegionIncomingKind {
            Exceptional,
            CallContinuation,
            Normal,
        }
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct RegionIncoming {
            predecessor: BlockId,
            kind: RegionIncomingKind,
            predecessor_group: Option<(InstructionExecutionGroupId, InstructionExecutionRole)>,
        }
        let mut region_incoming: BTreeMap<BlockId, Vec<RegionIncoming>> = BTreeMap::new();
        for (&predecessor, block) in &self.blocks {
            let predecessor_group = block
                .fragments
                .last()
                .and_then(Fragment::instruction_execution_group)
                .map(|group| (group.id(), group.role()));
            let call_continuation = match &block.terminator {
                Terminator::Call {
                    continuation: Some(CfgTarget::Block { block, .. }),
                    ..
                } => Some(*block),
                _ => None,
            };
            for target in block.terminator.successors() {
                region_incoming
                    .entry(target)
                    .or_default()
                    .push(RegionIncoming {
                        predecessor,
                        kind: if call_continuation == Some(target) {
                            RegionIncomingKind::CallContinuation
                        } else {
                            RegionIncomingKind::Normal
                        },
                        predecessor_group,
                    });
            }
            for edge in &block.exceptional_edges {
                region_incoming
                    .entry(edge.target)
                    .or_default()
                    .push(RegionIncoming {
                        predecessor,
                        kind: RegionIncomingKind::Exceptional,
                        predecessor_group,
                    });
            }
        }
        for incoming in region_incoming.values_mut() {
            incoming.sort_unstable();
            incoming.dedup();
        }

        for (&group, info) in &groups {
            let Some(&(root_block, root_fragment)) =
                info.roles.get(&InstructionExecutionRole::Root)
            else {
                return Err(FunctionError::MissingInstructionExecutionRoot { group });
            };
            let body = info.roles.get(&InstructionExecutionRole::RepeatBody);
            let latch = info.roles.get(&InstructionExecutionRole::RepeatLatch);
            if body.is_some() != latch.is_some() {
                return Err(FunctionError::IncompleteInstructionExecutionRepeat { group });
            }
            let root = &self.blocks[&root_block].fragments[root_fragment];
            if body.is_none() {
                // Constant-control simplification may prune a repeat's entire
                // detached child region while retaining the authored root
                // control/provenance record. With no child there is no dynamic
                // correlation boundary to protect.
                continue;
            }
            if root.control.kind() != ControlTransferKind::Repeat {
                return Err(FunctionError::InvalidInstructionExecutionRoleControl {
                    group,
                    role: InstructionExecutionRole::Root,
                    block: root_block,
                    fragment: root_fragment,
                    expected: ControlTransferKind::Repeat,
                    actual: root.control.kind(),
                });
            }
            let Some(parent) = root
                .control
                .repeat()
                .and_then(|repeat| repeat.body().parent_site.as_ref())
                .filter(|parent| repeat_root_terminal_matches(root, parent))
            else {
                return Err(FunctionError::InvalidInstructionExecutionRepeatParent {
                    group,
                    block: root_block,
                    fragment: root_fragment,
                });
            };
            debug_assert!(parent.operand().is_none());

            let &(body_block, body_fragment) = body.expect("repeat body was established above");
            let &(latch_block, latch_fragment) = latch.expect("repeat latch was established above");
            let layout_error = || FunctionError::InvalidInstructionExecutionRegionLayout {
                group,
                root_block,
                root_fragment,
                body_block,
                body_fragment,
                latch_block,
                latch_fragment,
            };
            let allowed_predecessor =
                |target: InstructionExecutionRole, source: InstructionExecutionRole| {
                    matches!(
                        (target, source),
                        (
                            InstructionExecutionRole::RepeatBody,
                            InstructionExecutionRole::Root | InstructionExecutionRole::RepeatLatch
                        ) | (
                            InstructionExecutionRole::RepeatLatch,
                            InstructionExecutionRole::RepeatBody
                        )
                    )
                };
            let mut transitions = BTreeSet::new();
            for (role, child_block, child_fragment) in [
                (
                    InstructionExecutionRole::RepeatBody,
                    body_block,
                    body_fragment,
                ),
                (
                    InstructionExecutionRole::RepeatLatch,
                    latch_block,
                    latch_fragment,
                ),
            ] {
                if child_fragment > 0 {
                    let predecessor = self.blocks[&child_block].fragments[child_fragment - 1]
                        .instruction_execution_group()
                        .filter(|candidate| candidate.id() == group)
                        .map(|candidate| candidate.role());
                    let Some(predecessor) =
                        predecessor.filter(|&predecessor| allowed_predecessor(role, predecessor))
                    else {
                        return Err(layout_error());
                    };
                    transitions.insert((predecessor, role));
                    continue;
                }

                if self.entry == child_block {
                    return Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                        group,
                        child_block,
                        predecessor: None,
                        kind: InstructionExecutionRegionEntryKind::FunctionEntry,
                    });
                }
                let mut has_predecessor = false;
                for incoming in region_incoming.get(&child_block).into_iter().flatten() {
                    if incoming.kind == RegionIncomingKind::Exceptional {
                        return Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                            group,
                            child_block,
                            predecessor: Some(incoming.predecessor),
                            kind: InstructionExecutionRegionEntryKind::Exceptional,
                        });
                    }
                    if incoming.kind == RegionIncomingKind::CallContinuation {
                        return Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                            group,
                            child_block,
                            predecessor: Some(incoming.predecessor),
                            kind: InstructionExecutionRegionEntryKind::CallContinuation,
                        });
                    }
                    let predecessor = incoming.predecessor_group.and_then(
                        |(predecessor_group, predecessor_role)| {
                            (predecessor_group == group).then_some(predecessor_role)
                        },
                    );
                    let Some(predecessor) =
                        predecessor.filter(|&predecessor| allowed_predecessor(role, predecessor))
                    else {
                        return Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                            group,
                            child_block,
                            predecessor: Some(incoming.predecessor),
                            kind: InstructionExecutionRegionEntryKind::Normal,
                        });
                    };
                    if incoming.predecessor == child_block
                        && !matches!(
                            (role, predecessor),
                            (
                                InstructionExecutionRole::RepeatBody,
                                InstructionExecutionRole::RepeatLatch
                            )
                        )
                    {
                        return Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                            group,
                            child_block,
                            predecessor: Some(incoming.predecessor),
                            kind: InstructionExecutionRegionEntryKind::Normal,
                        });
                    }
                    has_predecessor = true;
                    transitions.insert((predecessor, role));
                }
                if !has_predecessor {
                    return Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                        group,
                        child_block,
                        predecessor: None,
                        kind: InstructionExecutionRegionEntryKind::MissingPredecessor,
                    });
                }
            }

            let mut reachable_roles = BTreeSet::from([InstructionExecutionRole::Root]);
            loop {
                let before = reachable_roles.len();
                for &(source, target) in &transitions {
                    if reachable_roles.contains(&source) {
                        reachable_roles.insert(target);
                    }
                }
                if reachable_roles.len() == before {
                    break;
                }
            }
            for (role, child_block) in [
                (InstructionExecutionRole::RepeatBody, body_block),
                (InstructionExecutionRole::RepeatLatch, latch_block),
            ] {
                if !reachable_roles.contains(&role) {
                    return Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                        group,
                        child_block,
                        predecessor: None,
                        kind: InstructionExecutionRegionEntryKind::MissingRootPath,
                    });
                }
            }

            let root_origin = fragment_instruction_origin(root);
            for role in [
                InstructionExecutionRole::RepeatBody,
                InstructionExecutionRole::RepeatLatch,
            ] {
                let Some(&(child_block, child_fragment)) = info.roles.get(&role) else {
                    continue;
                };
                let child = &self.blocks[&child_block].fragments[child_fragment];
                if child.source_address != root.source_address {
                    return Err(FunctionError::MismatchedInstructionExecutionSource {
                        group,
                        role,
                        root: root.source_address,
                        child: child.source_address,
                    });
                }
                if fragment_instruction_origin(child) != root_origin {
                    return Err(FunctionError::MismatchedInstructionExecutionOrigin {
                        group,
                        role,
                        root_block,
                        root_fragment,
                        child_block,
                        child_fragment,
                    });
                }
                let expected = match role {
                    InstructionExecutionRole::RepeatBody => ControlTransferKind::Fallthrough,
                    InstructionExecutionRole::RepeatLatch => ControlTransferKind::LoopLatch,
                    InstructionExecutionRole::Root => unreachable!(),
                };
                if child.control.kind() != expected {
                    return Err(FunctionError::InvalidInstructionExecutionRoleControl {
                        group,
                        role,
                        block: child_block,
                        fragment: child_fragment,
                        expected,
                        actual: child.control.kind(),
                    });
                }
                for event in child.events() {
                    let sites = child
                        .event_semantic_sites(event.identity.id)
                        .expect("validated fragment event origins resolve within their graph");
                    let is_terminal = event.identity.id == crate::ir::EventId::TERMINAL;
                    if (is_terminal && sites.is_empty())
                        || sites
                            .iter()
                            .any(|site| !repeat_child_site_matches(parent, role, site, is_terminal))
                    {
                        return Err(FunctionError::MismatchedInstructionExecutionAncestry {
                            group,
                            role,
                            root_block,
                            root_fragment,
                            child_block,
                            child_fragment,
                            event: event.identity.id,
                        });
                    }
                }
            }
        }

        Ok(groups
            .into_iter()
            .map(|(group, info)| (group, info.requests.into_values().collect()))
            .collect())
    }

    /// Deterministic complete set of persistent choice requests required by
    /// this function, ordered by `(scope, correlation key)`.
    ///
    /// All fragments, including unreachable blocks and dead/path-exclusive
    /// choice definitions, participate in compatibility admission.
    pub fn persistent_choice_plan(&self) -> Result<Vec<ChoiceRequest>, FunctionError> {
        self.collect_persistent_choice_plan(true)
    }

    /// [`Self::persistent_choice_plan`] for a function whose fragments the
    /// caller has just validated, as [`Self::validate`] has.
    fn persistent_choice_plan_validated(&self) -> Result<Vec<ChoiceRequest>, FunctionError> {
        self.collect_persistent_choice_plan(false)
    }

    fn collect_persistent_choice_plan(
        &self,
        validate_fragments: bool,
    ) -> Result<Vec<ChoiceRequest>, FunctionError> {
        let mut requests: BTreeMap<
            (ChoiceScope, ChoiceKey),
            (ChoiceRequest, BlockId, usize, crate::ir::EventId),
        > = BTreeMap::new();
        for (&block_id, block) in &self.blocks {
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                if validate_fragments {
                    fragment
                        .validate()
                        .map_err(|source| FunctionError::InvalidFragment {
                            block: block_id,
                            source,
                        })?;
                }
                for (event, node) in fragment.nodes_with_ids() {
                    let crate::ir::Node::Choice { spec, .. } = node else {
                        continue;
                    };
                    if !spec.request.scope.is_persistent() {
                        continue;
                    }
                    let key = spec
                        .request
                        .correlation
                        .expect("validated persistent choice carries a key");
                    let identity = (spec.request.scope, key);
                    if let Some(&(existing, first_block, first_fragment, first_event)) =
                        requests.get(&identity)
                    {
                        if existing != spec.request {
                            return Err(FunctionError::IncompatiblePersistentChoice {
                                scope: spec.request.scope,
                                key,
                                first_block,
                                first_fragment,
                                first_event,
                                second_block: block_id,
                                second_fragment: fragment_index,
                                second_event: event,
                            });
                        }
                    } else {
                        requests.insert(identity, (spec.request, block_id, fragment_index, event));
                    }
                }
            }
        }
        Ok(requests
            .into_values()
            .map(|(request, ..)| request)
            .collect())
    }

    pub fn validate(&self) -> Result<(), FunctionError> {
        self.incompleteness
            .validate()
            .map_err(|source| FunctionError::InvalidIncompleteness(Box::new(source)))?;
        if let Some(&block) = self
            .provisional_blocks
            .iter()
            .find(|block| !self.blocks.contains_key(block))
        {
            return Err(FunctionError::ProvisionalTerminator(block));
        }
        if !self.blocks.contains_key(&self.entry) {
            return Err(FunctionError::MissingEntry(self.entry));
        }
        for (&id, block) in &self.blocks {
            if id != block.id {
                return Err(FunctionError::MismatchedBlockId {
                    key: id,
                    stored: block.id,
                });
            }
            let mut transaction_regions = BTreeMap::new();
            let mut last_region = None;
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                fragment
                    .validate()
                    .map_err(|source| FunctionError::InvalidFragment { block: id, source })?;
                if fragment.transaction_region != last_region {
                    if let Some(region) = fragment.transaction_region {
                        if transaction_regions.contains_key(&region) {
                            return Err(FunctionError::NonContiguousTransactionRegion {
                                block: id,
                                fragment: fragment_index,
                                region,
                            });
                        }
                        transaction_regions
                            .insert(region, (fragment.transaction, fragment.progress));
                    }
                    last_region = fragment.transaction_region;
                } else if let Some(region) = fragment.transaction_region {
                    if transaction_regions[&region].0 != fragment.transaction {
                        return Err(FunctionError::MixedTransactionModel {
                            block: id,
                            fragment: fragment_index,
                            region,
                        });
                    }
                    if transaction_regions[&region].1 != fragment.progress {
                        return Err(FunctionError::MixedProgressModel {
                            block: id,
                            fragment: fragment_index,
                            region,
                        });
                    }
                }
            }
            for edge in &block.exceptional_edges {
                if edge.site.block != id || self.resolve_event(edge.site).is_none() {
                    return Err(FunctionError::InvalidExceptionalSite(edge.site));
                }
                let event = self
                    .resolve_event(edge.site)
                    .expect("exceptional site was validated");
                if !event.operation.may_fault() {
                    return Err(FunctionError::NonFaultingExceptionalSite(edge.site));
                }
                if let Some(kind) = event.operation.declared_fault_kind()
                    && edge.kind != Some(kind)
                {
                    return Err(FunctionError::MismatchedExceptionalKind {
                        site: edge.site,
                        node: kind,
                        edge: edge.kind,
                    });
                }
            }
            for reference in block.terminator.value_refs() {
                let fragment = block.fragments.get(reference.fragment).ok_or(
                    FunctionError::InvalidBlockValue {
                        block: id,
                        reference,
                    },
                )?;
                // Width entries survive value deletion so transformation
                // reports can still describe retired values.  A BlockValue is
                // executable only when a live node still produces it.
                if fragment.bits(reference.value).is_none()
                    || !fragment
                        .nodes
                        .iter()
                        .any(|node| node.outputs().contains(&reference.value))
                {
                    return Err(FunctionError::InvalidBlockValue {
                        block: id,
                        reference,
                    });
                }
            }
            if let Terminator::Branch {
                condition: Some(reference),
                ..
            } = block.terminator
            {
                let bits = block.fragments[reference.fragment]
                    .bits(reference.value)
                    .expect("terminator value was validated above");
                if bits != 1 {
                    return Err(FunctionError::InvalidBranchCondition {
                        block: id,
                        reference,
                        bits,
                    });
                }
            }
            if let Terminator::ConditionalTrap { condition, .. } = block.terminator {
                let bits = block.fragments[condition.fragment]
                    .bits(condition.value)
                    .expect("terminator value was validated above");
                if bits != 1 {
                    return Err(FunctionError::InvalidBranchCondition {
                        block: id,
                        reference: condition,
                        bits,
                    });
                }
            }
            for successor in block.cfg_successors() {
                if !self.blocks.contains_key(&successor) {
                    return Err(FunctionError::MissingSuccessor {
                        block: id,
                        successor,
                    });
                }
            }
            for target in block.terminator.targets() {
                let CfgTarget::Block {
                    block: successor,
                    context,
                } = target
                else {
                    continue;
                };
                // `targets()` is strictly larger than `cfg_successors()` — a
                // call target appears only here — so this cannot index blindly.
                let Some(body) = self.blocks.get(successor) else {
                    return Err(FunctionError::MissingSuccessor {
                        block: id,
                        successor: *successor,
                    });
                };
                if let Some(expected) = body.mode {
                    let actual = context.to().cpu_mode();
                    if actual != expected {
                        return Err(FunctionError::MismatchedSuccessorContextMode {
                            block: id,
                            successor: *successor,
                            expected,
                            actual,
                        });
                    }
                }
            }
        }
        self.instruction_execution_choice_plan()?;
        // Every fragment was validated above; do not validate them again.
        self.persistent_choice_plan_validated()?;
        self.validate_ordered_bundles()?;
        if self.completion == Completion::Complete {
            self.validate_completion()?;
        }
        Ok(())
    }

    fn validate_completion(&self) -> Result<(), FunctionError> {
        if self.incompleteness.state().has_unresolved_boundary() {
            return Err(FunctionError::UnresolvedIncompleteness(
                self.incompleteness.state(),
            ));
        }
        if let Some(&block) = self.provisional_blocks.first() {
            return Err(FunctionError::ProvisionalTerminator(block));
        }
        for (&id, block) in &self.blocks {
            match &block.terminator {
                Terminator::Branch {
                    condition: None, ..
                } => return Err(FunctionError::UnresolvedBranch(id)),
                Terminator::Switch { selector: None, .. } => {
                    return Err(FunctionError::UnresolvedSwitch(id));
                }
                Terminator::Repeat { .. } => return Err(FunctionError::UnsupportedRepeat(id)),
                _ if block.terminator.has_unresolved_target() => {
                    return Err(FunctionError::UnresolvedIndirectTarget(id));
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(crate) fn sync_terminator_roots(&mut self) {
        for block in self.blocks.values_mut() {
            for reference in block.terminator.value_refs() {
                if let Some(fragment) = block.fragments.get_mut(reference.fragment)
                    && !fragment.external_roots.contains(&reference.value)
                {
                    fragment.external_roots.push(reference.value);
                }
            }
        }
        let predicates: Vec<_> = self
            .bundles
            .values()
            .filter_map(|bundle| match bundle.contract {
                crate::ir::OrderedBundleContract::Delayed { predicate, .. } => predicate,
                crate::ir::OrderedBundleContract::Compound => None,
            })
            .filter(|predicate| {
                self.resolve_event(predicate.site).is_some_and(|event| {
                    matches!(event.operation, crate::ir::EventOperation::Node(node) if node.outputs().contains(&predicate.value))
                })
            })
            .collect();
        for predicate in predicates {
            if let Some(fragment) = self
                .blocks
                .get_mut(&predicate.site.block)
                .and_then(|block| block.fragments.get_mut(predicate.site.fragment))
                && !fragment.external_roots.contains(&predicate.value)
            {
                fragment.external_roots.push(predicate.value);
            }
        }
    }
}

/// Re-anchor `block`'s exceptional edges after `fragment_index` was optimized.
///
/// Fragment normalization retires potentially faulting events whose guard folds
/// to a constant zero, and rewrites a false-predicated `LoadCond` into a pure
/// node under the same event id. An edge anchored on such an event is dead: the
/// same constant proof that authorized retiring the node proves the exceptional
/// transfer can no longer be taken, so the edge is dropped rather than left to
/// dangle into [`Function::validate`] and roll the whole transform back.
///
/// Edges the transform did not describe are kept so validation still reports
/// them; this only removes anchors the fragment itself just invalidated.
fn prune_exceptional_edges(
    block: &mut BasicBlock,
    fragment_index: usize,
    mappings: &crate::ir::FragmentTransformMappings,
) {
    let remaps: BTreeMap<_, _> = mappings
        .events
        .iter()
        .map(|mapping| (mapping.old, mapping.new))
        .collect();
    let BasicBlock {
        id,
        fragments,
        exceptional_edges,
        ..
    } = block;
    let (id, fragment) = (*id, &fragments[fragment_index]);
    exceptional_edges.retain_mut(|edge| {
        if edge.site.block != id || edge.site.fragment != fragment_index {
            return true;
        }
        let Some(&mapped) = remaps.get(&edge.site.event) else {
            return true;
        };
        let Some(event) = mapped.and_then(|event| fragment.event(event)) else {
            return false;
        };
        if !event.operation.may_fault() {
            return false;
        }
        if event
            .operation
            .declared_fault_kind()
            .is_some_and(|kind| edge.kind != Some(kind))
        {
            return false;
        }
        edge.site.event = event.identity.id;
        true
    });
}

fn fragment_instruction_origin(fragment: &Fragment) -> Option<crate::ir::InstructionOrigin> {
    let terminal = fragment.event_origin(crate::ir::EventId::TERMINAL)?;
    let graph = fragment.origin_graph();
    let mut pending = vec![terminal];
    let mut visited = BTreeSet::new();
    let mut instruction = None;
    while let Some(origin) = pending.pop() {
        if !visited.insert(origin) {
            continue;
        }
        let node = graph.node(origin)?;
        match &node.kind {
            crate::ir::OriginNodeKind::Instruction(candidate) => match &instruction {
                Some(existing) if existing != candidate.as_ref() => return None,
                Some(_) => {}
                None => instruction = Some(candidate.as_ref().clone()),
            },
            _ => pending.extend(node.parents.iter().copied()),
        }
    }
    instruction
}

fn repeat_root_terminal_matches(root: &Fragment, parent: &SemanticSite) -> bool {
    if parent.operand().is_some()
        || parent.lane().is_some()
        || parent.pc_derived_constant().is_some()
    {
        return false;
    }
    let Some(sites) = root.event_semantic_sites(crate::ir::EventId::TERMINAL) else {
        return false;
    };
    !sites.is_empty() && sites.iter().all(|site| *site == parent)
}

fn repeat_child_site_matches(
    parent: &SemanticSite,
    role: InstructionExecutionRole,
    site: &SemanticSite,
    terminal: bool,
) -> bool {
    let relationship = match role {
        InstructionExecutionRole::RepeatBody => SemanticPathElement::RepBody,
        InstructionExecutionRole::RepeatLatch => SemanticPathElement::RepLatch,
        InstructionExecutionRole::Root => return false,
    };
    let parent_path = parent.path();
    let path = site.path();
    site.program() == parent.program()
        && path.len() > parent_path.len()
        && path.starts_with(parent_path)
        && path[parent_path.len()] == relationship
        && (!terminal
            || (site.operand().is_none()
                && site.lane().is_none()
                && site.pc_derived_constant().is_none()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FunctionError {
    InvalidIncompleteness(Box<crate::ir::IncompletenessError>),
    MissingEntry(BlockId),
    InvalidExceptionalSite(ExceptionalSite),
    NonFaultingExceptionalSite(ExceptionalSite),
    MismatchedExceptionalKind {
        site: ExceptionalSite,
        node: FaultKind,
        edge: Option<FaultKind>,
    },
    MissingSuccessor {
        block: BlockId,
        successor: BlockId,
    },
    MismatchedSuccessorContextMode {
        block: BlockId,
        successor: BlockId,
        expected: architectura_core::CpuMode,
        actual: architectura_core::CpuMode,
    },
    MismatchedBlockId {
        key: BlockId,
        stored: BlockId,
    },
    InvalidFragment {
        block: BlockId,
        source: ValidationError,
    },
    MissingInstructionExecutionRoot {
        group: InstructionExecutionGroupId,
    },
    DuplicateInstructionExecutionRole {
        group: InstructionExecutionGroupId,
        role: InstructionExecutionRole,
        first_block: BlockId,
        first_fragment: usize,
        second_block: BlockId,
        second_fragment: usize,
    },
    IncompleteInstructionExecutionRepeat {
        group: InstructionExecutionGroupId,
    },
    InvalidInstructionExecutionRegionLayout {
        group: InstructionExecutionGroupId,
        root_block: BlockId,
        root_fragment: usize,
        body_block: BlockId,
        body_fragment: usize,
        latch_block: BlockId,
        latch_fragment: usize,
    },
    InvalidInstructionExecutionRegionEntry {
        group: InstructionExecutionGroupId,
        child_block: BlockId,
        predecessor: Option<BlockId>,
        kind: InstructionExecutionRegionEntryKind,
    },
    InvalidInstructionExecutionRoleControl {
        group: InstructionExecutionGroupId,
        role: InstructionExecutionRole,
        block: BlockId,
        fragment: usize,
        expected: ControlTransferKind,
        actual: ControlTransferKind,
    },
    InvalidInstructionExecutionRepeatParent {
        group: InstructionExecutionGroupId,
        block: BlockId,
        fragment: usize,
    },
    MismatchedInstructionExecutionAncestry {
        group: InstructionExecutionGroupId,
        role: InstructionExecutionRole,
        root_block: BlockId,
        root_fragment: usize,
        child_block: BlockId,
        child_fragment: usize,
        event: crate::ir::EventId,
    },
    InstructionExecutionRootDoesNotDominate {
        group: InstructionExecutionGroupId,
        role: InstructionExecutionRole,
        root_block: BlockId,
        root_fragment: usize,
        child_block: BlockId,
        child_fragment: usize,
    },
    IncompatibleInstructionExecutionChoice {
        group: InstructionExecutionGroupId,
        key: ChoiceKey,
    },
    IncompatiblePersistentChoice {
        scope: ChoiceScope,
        key: ChoiceKey,
        first_block: BlockId,
        first_fragment: usize,
        first_event: crate::ir::EventId,
        second_block: BlockId,
        second_fragment: usize,
        second_event: crate::ir::EventId,
    },
    MismatchedInstructionExecutionSource {
        group: InstructionExecutionGroupId,
        role: InstructionExecutionRole,
        root: Option<u64>,
        child: Option<u64>,
    },
    MismatchedInstructionExecutionOrigin {
        group: InstructionExecutionGroupId,
        role: InstructionExecutionRole,
        root_block: BlockId,
        root_fragment: usize,
        child_block: BlockId,
        child_fragment: usize,
    },
    NonContiguousTransactionRegion {
        block: BlockId,
        fragment: usize,
        region: crate::ir::TransactionRegionId,
    },
    MixedTransactionModel {
        block: BlockId,
        fragment: usize,
        region: crate::ir::TransactionRegionId,
    },
    MixedProgressModel {
        block: BlockId,
        fragment: usize,
        region: crate::ir::TransactionRegionId,
    },
    InvalidBlockValue {
        block: BlockId,
        reference: BlockValue,
    },
    /// A construction-only default terminator was never explicitly sealed.
    ProvisionalTerminator(BlockId),
    UnresolvedBranch(BlockId),
    UnresolvedSwitch(BlockId),
    UnresolvedIndirectTarget(BlockId),
    UnsupportedRepeat(BlockId),
    /// A `Call` whose callee is an in-function block. Such a call delivers a
    /// predecessor edge that [`Terminator::successors`] does not report, so
    /// register-SSA construction cannot model it.
    UnsupportedBlockCall(BlockId),
    InvalidBranchCondition {
        block: BlockId,
        reference: BlockValue,
        bits: u16,
    },
    IncompleteFunction,
    /// The caller's [`crate::ir::ExitLivenessPolicy`] cannot mean what it says;
    /// nothing was transformed.
    InvalidRegisterDcePolicy(crate::ir::RegisterDcePolicyError),
    ObservationBoundFragment {
        block: BlockId,
        fragment: usize,
    },
    UnresolvedIncompleteness(crate::ir::IncompletenessState),
    InvalidOrderedBundle {
        bundle: crate::ir::OrderedBundleId,
        source: Box<crate::ir::OrderedBundleError>,
    },
}

impl fmt::Display for FunctionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FunctionError {}

#[cfg(all(test, feature = "x86"))]
mod instruction_execution_tests {
    use architectura_core::{
        ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceRequest, ChoiceScope, ChoiceTemplate,
        ControlEffect, InstructionExecutionGroupId, InstructionExecutionRole, IrEmitter,
        ResourceLimits, SemEntry, SemProgram, SemanticPathElement, SemanticProgramIdentity,
        SemanticProgramRevision, SemanticSite,
    };

    use super::*;
    use crate::ir::{Node, RtlEmitter};

    static EMPTY_REPEAT: SemProgram = SemProgram::new(0, &[]);

    fn repeat_site(role: InstructionExecutionRole) -> SemanticSite {
        let mut path = vec![SemanticPathElement::Op(0)];
        match role {
            InstructionExecutionRole::Root => {}
            InstructionExecutionRole::RepeatBody => path.extend([
                SemanticPathElement::RepBody,
                SemanticPathElement::ImplicitTerminal,
            ]),
            InstructionExecutionRole::RepeatLatch => {
                path.extend([SemanticPathElement::RepLatch, SemanticPathElement::Op(0)]);
            }
        }
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "function.repeat-region",
                SemanticProgramRevision::DEFAULT,
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            path,
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn repeat_fragments(group: InstructionExecutionGroupId) -> (Fragment, Fragment, Fragment) {
        repeat_fragments_with_conditions(group, 1, 1)
    }

    fn repeat_fragments_with_conditions(
        group: InstructionExecutionGroupId,
        root_condition: u64,
        latch_condition: u64,
    ) -> (Fragment, Fragment, Fragment) {
        repeat_fragments_with_body_choice(group, root_condition, latch_condition, None)
    }

    fn repeat_fragments_with_body_choice(
        group: InstructionExecutionGroupId,
        root_condition: u64,
        latch_condition: u64,
        body_choice: Option<ChoiceRequest>,
    ) -> (Fragment, Fragment, Fragment) {
        let parent = repeat_site(InstructionExecutionRole::Root);
        let mut root_emitter = RtlEmitter::new();
        root_emitter.set_instruction_execution_root(group);
        root_emitter.set_terminal_semantic_site(Some(parent.as_ref()));
        let root_condition = root_emitter.imm(root_condition, 1);
        let root = root_emitter.finish_legacy(ControlEffect::Rep {
            cond: root_condition,
            body: &EMPTY_REPEAT,
            latch: &EMPTY_REPEAT,
            entry: SemEntry::native("FUNCTION_REPEAT_REGION"),
        });

        let mut body_emitter = RtlEmitter::new();
        body_emitter
            .continue_repeat_instruction_execution(&root, InstructionExecutionRole::RepeatBody)
            .unwrap();
        let body_site = repeat_site(InstructionExecutionRole::RepeatBody);
        body_emitter.set_terminal_semantic_site(Some(body_site.as_ref()));
        if let Some(request) = body_choice {
            body_emitter.choice(request);
        }
        let body = body_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut latch_emitter = RtlEmitter::new();
        latch_emitter
            .continue_repeat_instruction_execution(&root, InstructionExecutionRole::RepeatLatch)
            .unwrap();
        let latch_site = repeat_site(InstructionExecutionRole::RepeatLatch);
        latch_emitter.set_terminal_semantic_site(Some(latch_site.as_ref()));
        let latch_condition = latch_emitter.imm(latch_condition, 1);
        let latch = latch_emitter.finish_legacy(ControlEffect::LoopLatch {
            cond: latch_condition,
        });
        (root, body, latch)
    }

    fn split_repeat(
        group: InstructionExecutionGroupId,
        root_id: BlockId,
        child_id: BlockId,
    ) -> Function {
        let (root, body, latch) = repeat_fragments(group);
        let mut root_block = BasicBlock::new(root_id, 0x1000);
        root_block.fragments.push(root);
        root_block.terminator = Terminator::Jump(crate::ir::test_cfg_block(child_id));
        let mut child_block = BasicBlock::new(child_id, 0x1010);
        child_block.fragments.extend([body, latch]);
        child_block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(root_id);
        function.insert_block(child_block);
        function.insert_block(root_block);
        function
    }

    fn transformable_repeat(root_value: u64, latch_value: u64) -> Function {
        transformable_repeat_with_body_choice(root_value, latch_value, None)
    }

    fn transformable_repeat_with_body_choice(
        root_value: u64,
        latch_value: u64,
        body_choice: Option<ChoiceRequest>,
    ) -> Function {
        let (root, body, latch) = repeat_fragments_with_body_choice(
            InstructionExecutionGroupId::new(0x70),
            root_value,
            latch_value,
            body_choice,
        );
        let root_condition = *root
            .control
            .repeat()
            .expect("fixture root retains repeat control")
            .condition();
        let latch_condition = match latch.control.inner() {
            architectura_core::ControlTransferInner::LoopLatch(latch) => *latch.condition(),
            _ => panic!("fixture latch retains loop-latch control"),
        };
        let mut root_block = BasicBlock::new(BlockId(9), 0x5000);
        root_block.fragments.push(root);
        root_block.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: root_condition,
            }),
            taken: crate::ir::test_cfg_block(BlockId(2)),
            fallthrough: crate::ir::test_cfg_block(BlockId(6)),
        };
        let mut child = BasicBlock::new(BlockId(2), 0x5010);
        child.fragments.extend([body, latch]);
        child.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 1,
                value: latch_condition,
            }),
            taken: crate::ir::test_cfg_block(BlockId(2)),
            fallthrough: crate::ir::test_cfg_block(BlockId(6)),
        };
        let mut exit = BasicBlock::new(BlockId(6), 0x5020);
        exit.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(9));
        for block in [child, exit, root_block] {
            function.insert_block(block);
        }
        function.mark_complete().unwrap();
        function
    }

    #[test]
    fn repeat_region_admits_split_coalesced_separate_and_pruned_forms() {
        split_repeat(InstructionExecutionGroupId::new(1), BlockId(9), BlockId(2))
            .validate()
            .unwrap();

        let (root, body, latch) = repeat_fragments(InstructionExecutionGroupId::new(2));
        let mut coalesced = BasicBlock::new(BlockId(0), 0x2000);
        coalesced.fragments.extend([root, body, latch]);
        coalesced.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(coalesced);
        function.validate().unwrap();

        let (root, body, latch) = repeat_fragments(InstructionExecutionGroupId::new(3));
        let mut root_block = BasicBlock::new(BlockId(8), 0x3000);
        root_block.fragments.push(root);
        root_block.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut body_block = BasicBlock::new(BlockId(3), 0x3010);
        body_block.fragments.push(body);
        body_block.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(6)));
        let mut latch_block = BasicBlock::new(BlockId(6), 0x3020);
        latch_block.fragments.push(latch);
        latch_block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(8));
        for block in [latch_block, root_block, body_block] {
            function.insert_block(block);
        }
        function.validate().unwrap();

        let (root, _, _) = repeat_fragments(InstructionExecutionGroupId::new(4));
        let mut pruned = BasicBlock::new(BlockId(0), 0x4000);
        pruned.fragments.push(root);
        pruned.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(pruned);
        function.validate().unwrap();
    }

    #[test]
    fn repeat_region_survives_real_control_folding_and_cfg_coalescing() {
        let mut pruned = transformable_repeat(0, 1);
        let folded = pruned.simplify_constant_control_flow().unwrap();
        assert_eq!(folded.branches_folded, 2);
        assert_eq!(folded.blocks_removed, 1);
        pruned.validate().unwrap();
        assert_eq!(
            pruned
                .blocks()
                .values()
                .flat_map(|block| &block.fragments)
                .filter_map(Fragment::instruction_execution_group)
                .map(|group| group.role())
                .collect::<Vec<_>>(),
            [InstructionExecutionRole::Root]
        );

        let mut coalesced = transformable_repeat(1, 0);
        let folded = coalesced.simplify_constant_control_flow().unwrap();
        assert_eq!(folded.branches_folded, 2);
        let canonicalized = coalesced.canonicalize_cfg().unwrap();
        assert!(canonicalized.blocks_coalesced >= 1);
        coalesced.validate().unwrap();
        assert!(coalesced.blocks().values().any(|block| {
            block
                .fragments
                .iter()
                .filter_map(Fragment::instruction_execution_group)
                .map(|group| group.role())
                .collect::<Vec<_>>()
                == [
                    InstructionExecutionRole::Root,
                    InstructionExecutionRole::RepeatBody,
                    InstructionExecutionRole::RepeatLatch,
                ]
        }));
    }

    #[test]
    fn persistent_choice_retains_detached_instruction_group_root() {
        let request = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::MachineProfile,
            Some(ChoiceKey::new(0x91)),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let mut function = transformable_repeat_with_body_choice(1, 1, Some(request));

        let mut entry_emitter = RtlEmitter::new();
        let condition = entry_emitter.imm(1, 1);
        let mut entry = BasicBlock::new(BlockId(0), 0x4ff0);
        entry
            .fragments
            .push(entry_emitter.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::ir::test_cfg_block(BlockId(6)),
            fallthrough: crate::ir::test_cfg_block(BlockId(9)),
        };
        function.entry = BlockId(0);
        function.insert_block(entry);
        function.mark_complete().unwrap();
        let plan = function.persistent_choice_plan().unwrap();

        function.simplify_constant_control_flow().unwrap();

        assert!(function.block(BlockId(9)).is_some());
        assert!(function.block(BlockId(2)).is_some());
        assert_eq!(function.persistent_choice_plan().unwrap(), plan);
        function.validate().unwrap();
    }

    #[test]
    fn empty_trampoline_cannot_reenter_repeat_body() {
        let group = InstructionExecutionGroupId::new(0x10);
        let mut function = split_repeat(group, BlockId(7), BlockId(2));
        function.block_mut(BlockId(2)).unwrap().terminator =
            Terminator::Jump(crate::ir::test_cfg_block(BlockId(5)));
        let mut trampoline = BasicBlock::new(BlockId(5), 0x1050);
        trampoline.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(2)));
        function.insert_block(trampoline);

        assert!(matches!(
            function.validate(),
            Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                group: actual,
                child_block: BlockId(2),
                predecessor: Some(BlockId(5)),
                kind: InstructionExecutionRegionEntryKind::Normal,
            }) if actual == group
        ));
    }

    #[test]
    fn another_root_cannot_interleave_before_repeat_body() {
        let group = InstructionExecutionGroupId::new(0x20);
        let other = InstructionExecutionGroupId::new(0x21);
        let mut function = split_repeat(group, BlockId(7), BlockId(2));
        let mut emitter = RtlEmitter::new();
        emitter.set_instruction_execution_root(other);
        function
            .block_mut(BlockId(7))
            .unwrap()
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));

        assert!(matches!(
            function.validate(),
            Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                group: actual,
                child_block: BlockId(2),
                predecessor: Some(BlockId(7)),
                kind: InstructionExecutionRegionEntryKind::Normal,
            }) if actual == group
        ));
    }

    #[test]
    fn call_and_exception_edges_cannot_enter_repeat_children() {
        let call_group = InstructionExecutionGroupId::new(0x30);
        let mut call_function = split_repeat(call_group, BlockId(7), BlockId(2));
        let mut caller = BasicBlock::new(BlockId(1), 0x1100);
        caller.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0x9000),
            continuation: Some(crate::ir::test_cfg_block(BlockId(2))),
        };
        call_function.insert_block(caller);
        assert!(matches!(
            call_function.validate(),
            Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                group: actual,
                predecessor: Some(BlockId(1)),
                kind: InstructionExecutionRegionEntryKind::CallContinuation,
                ..
            }) if actual == call_group
        ));

        let exception_group = InstructionExecutionGroupId::new(0x31);
        let mut exception_function = split_repeat(exception_group, BlockId(7), BlockId(2));
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let _ = emitter.load(address, crate::ir::test_memory_request(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let fault = fragment
            .nodes_with_ids()
            .find_map(|(event, node)| matches!(node, Node::Load { .. }).then_some(event))
            .unwrap();
        let mut source = BasicBlock::new(BlockId(1), 0x1200);
        source.fragments.push(fragment);
        source.terminator = Terminator::Return { target: None };
        source.exceptional_edges.push(ExceptionalEdge::unresolved(
            EventSite {
                block: BlockId(1),
                fragment: 0,
                event: fault,
            },
            BlockId(2),
        ));
        exception_function.insert_block(source);
        assert!(matches!(
            exception_function.validate(),
            Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                group: actual,
                predecessor: Some(BlockId(1)),
                kind: InstructionExecutionRegionEntryKind::Exceptional,
                ..
            }) if actual == exception_group
        ));
    }

    #[test]
    fn unreachable_self_loop_cannot_execute_children_before_its_root() {
        let group = InstructionExecutionGroupId::new(0x40);
        let (root, body, latch) = repeat_fragments(group);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.terminator = Terminator::Return { target: None };
        let mut malformed = BasicBlock::new(BlockId(5), 0x2000);
        malformed.fragments.extend([body, latch, root]);
        malformed.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(5)));
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(malformed);

        assert!(matches!(
            function.validate(),
            Err(FunctionError::InvalidInstructionExecutionRegionEntry {
                group: actual,
                child_block: BlockId(5),
                predecessor: Some(BlockId(5)),
                kind: InstructionExecutionRegionEntryKind::Normal,
            }) if actual == group
        ));
    }

    #[test]
    fn unreachable_repeat_components_replay_root_first_without_block_id_ordering() {
        let group = InstructionExecutionGroupId::new(0x50);
        let mut function = split_repeat(group, BlockId(10), BlockId(5));
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.terminator = Terminator::Return { target: None };
        function.entry = BlockId(0);
        function.insert_block(entry);
        function.validate().unwrap();

        assert_eq!(
            function.replay_block_order(),
            [BlockId(0), BlockId(10), BlockId(5)]
        );
    }
}

#[cfg(all(test, feature = "x86"))]
mod transactional_tests {
    use architectura_core::{BinOp, ControlEffect, IrEmitter, RegisterDesc};

    use super::*;
    use crate::ir::{Node, RtlEmitter};

    fn one_block_function() -> Function {
        let entry = BlockId(0);
        let mut function = Function::new(entry);
        function.insert_block(BasicBlock::new(entry, 0x1000));
        function.validate().unwrap();
        function
    }

    #[test]
    fn whole_function_transaction_rejects_invalid_candidate_without_commit() {
        let mut function = one_block_function();
        let entry = function.entry();

        let result: Result<(), FunctionError> = function.transactional_transform(|candidate| {
            candidate.blocks.remove(&entry);
            Ok(())
        });

        assert_eq!(result, Err(FunctionError::MissingEntry(entry)));
        assert!(function.blocks.contains_key(&entry));
        function.validate().unwrap();
    }

    #[test]
    fn whole_function_transaction_discards_mid_pass_error() {
        let mut function = one_block_function();
        let entry = function.entry();

        let result: Result<(), FunctionError> = function.transactional_transform(|candidate| {
            candidate.blocks.clear();
            Err(FunctionError::IncompleteFunction)
        });

        assert_eq!(result, Err(FunctionError::IncompleteFunction));
        assert!(function.blocks.contains_key(&entry));
        function.validate().unwrap();
    }

    fn identity_return_function() -> (Function, ValueId, ValueId) {
        let mut emitter = RtlEmitter::new();
        let source = emitter.reg(RegisterDesc::physical(0, 1, 64));
        let zero = emitter.imm(0, 64);
        let identity = emitter.binop(BinOp::Add, source, zero, 64);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let entry = BlockId(0);
        let mut block = BasicBlock::new(entry, 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return {
            target: Some(BlockValue {
                fragment: 0,
                value: identity,
            }),
        };
        let mut function = Function::new(entry);
        function.insert_block(block);
        (function, source, identity)
    }

    #[test]
    fn validation_rejects_typed_block_value_without_live_producer() {
        let (mut function, _, identity) = identity_return_function();
        function.blocks.get_mut(&BlockId(0)).unwrap().fragments[0]
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();

        assert!(function.blocks[&BlockId(0)].fragments[0]
            .bits(identity)
            .is_some());
        assert!(matches!(
            function.validate(),
            Err(FunctionError::InvalidBlockValue {
                block: BlockId(0),
                reference: BlockValue { value, .. },
            }) if value == identity
        ));
    }

    #[test]
    fn function_fragment_optimization_remaps_terminator_identity() {
        let (mut function, source, identity) = identity_return_function();
        function.mark_complete().unwrap();

        function.simplify_constant_control_flow().unwrap();

        let Terminator::Return {
            target: Some(target),
        } = function.blocks[&BlockId(0)].terminator
        else {
            panic!("fixture retains a return target");
        };
        assert_eq!(target.value, source);
        assert_ne!(target.value, identity);
        assert!(function.blocks[&BlockId(0)].fragments[0]
            .nodes
            .iter()
            .any(|node| node.outputs().contains(&target.value)));
        function.validate().unwrap();
    }

    fn div_by_zero() -> architectura_core::FaultKind {
        architectura_core::FaultKind::new(
            "div-by-zero",
            architectura_core::FaultTrigger::DivByZero,
            architectura_core::FaultClass::Fault,
        )
    }

    /// Entry block carrying `fragment` and one exceptional edge to a handler.
    fn guarded_entry_function(fragment: Fragment, edge: ExceptionalEdge) -> Function {
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.exceptional_edges.push(edge);
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let mut handler = BasicBlock::new(BlockId(1), 0x1010);
        handler.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(handler);
        function
    }

    #[test]
    fn fragment_optimization_drops_edges_anchored_on_deleted_faulting_events() {
        let kind = div_by_zero();
        let mut emitter = RtlEmitter::new();
        let never = emitter.imm(0, 1);
        emitter.trap_if(never, kind);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let site = ExceptionalSite {
            block: BlockId(0),
            fragment: 0,
            event: fragment.node_ids[1],
        };
        let mut function = guarded_entry_function(
            fragment,
            ExceptionalEdge::fault(site, BlockId(1), kind, ExceptionPriority(0)),
        );
        function.validate().unwrap();
        function.mark_complete().unwrap();

        function
            .optimize_fragments(crate::ir::OptimizeConfig::default())
            .unwrap();

        assert!(!function.blocks[&BlockId(0)].fragments[0]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::TrapIf { .. })));
        assert!(function.blocks[&BlockId(0)].exceptional_edges.is_empty());
        function.validate().unwrap();
    }

    #[test]
    fn fragment_optimization_drops_edges_anchored_on_reclassified_faulting_events() {
        let mut request = crate::ir::test_memory_request(32).conventional_guarded_load();
        request.may_fault = architectura_core::MayFaultPolicy::MayFault;
        let mut emitter = RtlEmitter::new();
        let addr = emitter.imm(0x2000, 64);
        let never = emitter.imm(0, 1);
        let loaded = emitter.load_cond(addr, never, request);
        emitter.write_reg(RegisterDesc::physical(0, 1, 32), loaded);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let site = ExceptionalSite {
            block: BlockId(0),
            fragment: 0,
            event: fragment.node_ids[2],
        };
        let mut function =
            guarded_entry_function(fragment, ExceptionalEdge::unresolved(site, BlockId(1)));
        function.validate().unwrap();
        function.mark_complete().unwrap();

        function
            .optimize_fragments(crate::ir::OptimizeConfig::default())
            .unwrap();

        assert!(!function.blocks[&BlockId(0)].fragments[0]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::LoadCond { .. })));
        assert!(function.blocks[&BlockId(0)].exceptional_edges.is_empty());
        function.validate().unwrap();
    }

    #[test]
    fn validation_reports_a_missing_call_target_rather_than_panicking() {
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.terminator = Terminator::Call {
            target: crate::ir::test_cfg_block(BlockId(7)),
            continuation: None,
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);

        assert_eq!(
            function.validate(),
            Err(FunctionError::MissingSuccessor {
                block: BlockId(0),
                successor: BlockId(7),
            })
        );
    }
}
