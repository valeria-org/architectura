//! Consumer-facing summaries of instruction-local architectural effects.
//!
//! This module deliberately summarizes only facts present in semantic RTL.  It
//! does not infer ABI liveness, memory aliasing, dispatcher structure, or OS
//! behavior.  Register preservation is reported only for an observable universe
//! supplied by the caller.  A manifest makes parent/slice aliasing and default
//! write rules precise; raw mode retains exact descriptors and declines to claim
//! preservation where an unresolved write policy could affect an alias.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{
    ArchManifest, Architecture, AtomicOp, ChoiceKind, ChoiceKinds, ChoiceSpec, ControlDestination,
    ControlMapError, ControlTransferKind, ControlValidationError, FalseStatusValue, FaultKind,
    FenceRequest, MayFaultPolicy, MemoryEventContract, MemoryEventDescriptor, MemoryEventInputs,
    MemoryEventKind, MemoryValidationError, OpaqueExecutionId, OpaqueFaultBehavior,
    OpaqueIntrinsic, OpaqueMemoryBehavior, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
    PrivilegeClass, RegisterDesc, RegisterId, RegisterRole, RegisterWritePolicy, ResourceLimits,
    SemanticControl, SemanticCoverage, SemanticFidelity, SubRegMap, WriteRules,
};

use crate::ir::{
    register_view, BlockId, Completion, EventClass, EventId, EventIdentity, EventOrdinal,
    ExceptionPriority, ExceptionalEdge, ExceptionalSite, FidelityAnalysis, FidelityAnalysisError,
    Fragment, Function, FunctionError, Node, ParentReg, RegisterView, Terminator, ValueId,
    WriteKind,
};

/// A value identity qualified by its fragment in a composed summary.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SummaryValue {
    pub fragment: usize,
    pub value: ValueId,
}

/// Position of a summary boundary in a straight-line fragment sequence.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SummaryPosition {
    /// The semantic-fidelity declaration applies at fragment entry.
    Entry,
    /// A stable RTL event, including the final terminal-control event.
    Event(EventIdentity),
}

/// Stable location of one reported effect or uncertainty boundary.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SummarySite {
    pub fragment: usize,
    pub position: SummaryPosition,
}

/// How register aliases were resolved while constructing a summary.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum RegisterNormalization {
    /// Only exact descriptors were available. Preservation is conservative
    /// across possibly aliased descriptors.
    Raw,
    /// Parent/slice relationships came from this architecture manifest.
    Manifest(RegisterLayout),
}

/// Owned register-layout identity used to reject composition across different
/// alias or default-write rules, even if two manifests reuse an architecture ID.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RegisterLayout {
    pub architecture: Architecture,
    pub banks: Vec<RegisterBankLayout>,
    pub zero_register: Option<RegisterId>,
    pub link_register: Option<RegisterDesc>,
    pub stack_pointer: RegisterDesc,
    pub write_rules: WriteRules,
}

/// Alias-relevant portion of one manifest register bank.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RegisterBankLayout {
    pub base_cid: u32,
    pub count: u16,
    pub widths: Vec<u16>,
    pub sub_register_map: SubRegMap,
    pub role: RegisterRole,
    pub banked_by: Option<PrivilegeClass>,
}

impl RegisterLayout {
    fn from_manifest(manifest: &ArchManifest) -> Self {
        Self {
            architecture: manifest.id,
            banks: manifest
                .register_file
                .banks
                .iter()
                .map(|bank| RegisterBankLayout {
                    base_cid: bank.base_cid,
                    count: bank.count,
                    widths: bank.widths.to_vec(),
                    sub_register_map: bank.sub_register_map,
                    role: bank.role,
                    banked_by: bank.banked_by,
                })
                .collect(),
            zero_register: manifest.register_file.zero_register,
            link_register: manifest.register_file.link_register,
            stack_pointer: manifest.register_file.stack_pointer,
            write_rules: manifest.register_file.write_rules,
        }
    }
}

/// Configuration for instruction or straight-line effect summarization.
#[derive(Clone, Copy, Debug)]
pub struct EffectSummaryConfig<'a> {
    pub manifest: Option<&'a ArchManifest>,
    /// The exact register/flag descriptors whose preserved portions the caller
    /// wants reported. An empty slice requests no preservation analysis.
    pub observable_registers: &'a [RegisterDesc],
}

impl<'a> EffectSummaryConfig<'a> {
    pub const fn raw(observable_registers: &'a [RegisterDesc]) -> Self {
        Self {
            manifest: None,
            observable_registers,
        }
    }

    pub const fn with_manifest(
        manifest: &'a ArchManifest,
        observable_registers: &'a [RegisterDesc],
    ) -> Self {
        Self {
            manifest: Some(manifest),
            observable_registers,
        }
    }
}

/// A concrete bit slice within one manifest-normalized parent variable.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RegisterSlice {
    pub parent: ParentReg,
    pub offset: u16,
    pub bits: u16,
}

/// One caller-selected observable and its summary storage coordinates.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegisterObservation {
    pub requested: RegisterDesc,
    pub slice: RegisterSlice,
}

/// A portion of an observable that no reported write or opaque clobber changes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PreservedRegisterSlice {
    pub observable: RegisterDesc,
    pub slice: RegisterSlice,
}

/// Exact register access plus an optional manifest-normalized view.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegisterAccess {
    pub register: RegisterDesc,
    pub manifest_view: Option<RegisterView>,
}

/// One ordered register or flag read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegisterReadEffect {
    pub access: RegisterAccess,
    pub output: SummaryValue,
}

/// Data uncertainty reaching an architectural output or control boundary.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OutputInfluence {
    pub choice_kinds: ChoiceKinds,
    /// `Unspecified` is the normal encoding for an architecturally undefined
    /// produced value; `Uninitialized` is also undefined at this observation.
    pub architecturally_undefined: bool,
    pub opaque: bool,
}

impl OutputInfluence {
    pub const fn choice_influenced(self) -> bool {
        !self.choice_kinds.is_empty()
    }

    fn from_fidelity(fidelity: SemanticFidelity) -> Self {
        Self {
            choice_kinds: fidelity.choice_kinds,
            architecturally_undefined: fidelity.choice_kinds.contains_kind(ChoiceKind::Unspecified)
                || fidelity
                    .choice_kinds
                    .contains_kind(ChoiceKind::Uninitialized),
            opaque: matches!(fidelity.coverage, SemanticCoverage::OpaqueDataflow),
        }
    }
}

/// One ordered explicit register or flag write.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegisterWriteEffect {
    pub access: RegisterAccess,
    pub value: SummaryValue,
    pub policy: RegisterWritePolicy,
    /// The one-bit commit predicate; false preserves all prior parent state.
    pub condition: Option<SummaryValue>,
    /// True for an architecture-declared zero register. The RTL write is
    /// ordered, but it does not update architectural storage.
    pub discarded: bool,
    pub influence: OutputInfluence,
}

/// One complete guest-memory event and its dataflow endpoints.
#[derive(Clone, Debug)]
pub struct MemoryEffect {
    /// Access faults are returned in a one-bit result rather than exceptional control.
    pub fault_reporting: bool,
    pub kind: MemoryEventKind,
    /// Present only when the event names the read-modify-write operator.
    pub atomic_op: Option<AtomicOp>,
    pub address: SummaryValue,
    /// Stored value, RMW operand, or compare-exchange expected/desired values.
    /// The address and event-local predicate/mask inputs are retained separately.
    pub data_inputs: Vec<SummaryValue>,
    pub outputs: Vec<SummaryValue>,
    pub contract: MemoryEventContract<SummaryValue>,
    pub influence: OutputInfluence,
}

/// Explicit architectural fault/trap node.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExplicitFaultEffect {
    pub kind: FaultKind,
    /// `None` is unconditional; `Some` is the one-bit trap predicate.
    pub condition: Option<SummaryValue>,
}

/// Explicit modeled-domain requirement (`Node::Require`). A false predicate
/// stops the behavior as outside the modeled domain; it is not a fault.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RequirementEffect {
    pub predicate: SummaryValue,
    pub reason: &'static str,
}

/// Why a source boundary is opaque or nondeterministic.
#[derive(Clone, Debug)]
pub enum UncertaintyEffect {
    /// The fragment-level fidelity declaration itself is incomplete,
    /// approximate, opaque, unsupported, or nondeterministic.
    SemanticDeclaration,
    Choice {
        output: SummaryValue,
        spec: ChoiceSpec,
    },
    OpaqueValue {
        output: SummaryValue,
    },
    Intrinsic {
        execution: OpaqueExecutionId,
        descriptor: OpaqueIntrinsic,
        args: Vec<SummaryValue>,
        outputs: Vec<SummaryValue>,
    },
}

/// One consumer-facing boundary in deterministic instruction order.
#[derive(Clone, Debug)]
// Keep the public boundary payloads inline: boxing `Uncertainty` alone would
// add allocation and a source-level API distinction to one otherwise uniform
// consumer event solely to satisfy a compiler-version-specific size heuristic.
#[allow(clippy::large_enum_variant)]
pub enum EffectBoundaryKind {
    RegisterRead(RegisterReadEffect),
    RegisterWrite(RegisterWriteEffect),
    Memory(Box<MemoryEffect>),
    Fence(FenceRequest),
    /// Local monitor state; does not impose inter-observer memory ordering.
    ReservationClear(architectura_core::ReservationId),
    /// Architectural state visibility checkpoint; not a memory fence.
    Commit,
    Fault(ExplicitFaultEffect),
    Requirement(RequirementEffect),
    Uncertainty(UncertaintyEffect),
    Control(SemanticControl<SummaryValue>),
}

/// One ordered effect or semantic uncertainty source with effective fidelity.
#[derive(Clone, Debug)]
pub struct EffectBoundary {
    pub site: SummarySite,
    pub kind: EffectBoundaryKind,
    pub fidelity: SemanticFidelity,
}

/// Fault behavior recoverable from one summary boundary.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FaultBehavior<'a> {
    Explicit(ExplicitFaultEffect),
    Memory {
        kind: MemoryEventKind,
        policy: MayFaultPolicy,
    },
    OpaqueIntrinsic {
        execution: OpaqueExecutionId,
        descriptor: &'a OpaqueIntrinsic,
    },
    TerminalTrap(FaultKind),
}

impl EffectBoundary {
    /// Return explicit or potential exceptional behavior without requiring a
    /// consumer to rediscover it from every node shape.
    pub fn fault_behavior(&self) -> Option<FaultBehavior<'_>> {
        match &self.kind {
            EffectBoundaryKind::Fault(effect) => Some(FaultBehavior::Explicit(*effect)),
            EffectBoundaryKind::Memory(effect)
                if !matches!(effect.contract.request().may_fault, MayFaultPolicy::Never) =>
            {
                Some(FaultBehavior::Memory {
                    kind: effect.kind,
                    policy: effect.contract.request().may_fault,
                })
            }
            EffectBoundaryKind::Uncertainty(UncertaintyEffect::Intrinsic {
                execution,
                descriptor,
                ..
            }) if opaque_may_fault(descriptor) => Some(FaultBehavior::OpaqueIntrinsic {
                execution: *execution,
                descriptor,
            }),
            EffectBoundaryKind::Control(control) => {
                terminal_trap(control).map(|trap| FaultBehavior::TerminalTrap(trap.kind()))
            }
            _ => None,
        }
    }
}

fn terminal_trap(
    control: &SemanticControl<SummaryValue>,
) -> Option<architectura_core::ControlTrap> {
    control.edges()?.successors().iter().find_map(|successor| {
        if let ControlDestination::Trap(trap) = successor.destination() {
            Some(*trap)
        } else {
            None
        }
    })
}

/// Minimal source metadata retained for every composed fragment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryFragment {
    pub source_address: Option<u64>,
    pub mnemonic: Option<String>,
    pub value_bits: Vec<u16>,
    /// Root/repeat membership retained because it determines the lifetime of
    /// keyed `InstructionExecution` choices across composed summaries.
    pub instruction_execution_group: Option<architectura_core::InstructionExecutionGroup>,
}

/// Deterministic semantics-only state/effect summary for one straight-line
/// fragment sequence.
#[derive(Clone, Debug)]
pub struct EffectSummary {
    normalization: RegisterNormalization,
    fragments: Vec<SummaryFragment>,
    boundaries: Vec<EffectBoundary>,
    observable_registers: Vec<RegisterObservation>,
    preserved_registers: Vec<PreservedRegisterSlice>,
    effective_fidelity: SemanticFidelity,
}

/// One intraprocedural CFG edge retained by a [`CfgEffectSummary`].
///
/// Normal edges are a conservative connectivity projection of the source
/// terminator. The complete branch/switch/call roles remain available on the
/// source block's cloned [`Terminator`]. Exceptional edges additionally retain
/// their exact faulting event, architectural priority, and known fault kind.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CfgSummaryEdge {
    pub from: BlockId,
    pub to: BlockId,
    pub kind: CfgSummaryEdgeKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CfgSummaryEdgeKind {
    Normal,
    Exceptional {
        site: ExceptionalSite,
        priority: ExceptionPriority,
        kind: Option<FaultKind>,
    },
}

/// A block with more than one incoming control or exceptional route.
#[derive(Clone, Debug)]
pub struct CfgSummaryJoin {
    pub block: BlockId,
    pub incoming: Vec<CfgSummaryEdge>,
}

/// One cyclic strongly connected region.
///
/// `entries` and `exits` are exact CFG edges crossing the component boundary.
/// A self-loop is represented as a one-member component. No loop header or
/// induction policy is guessed when the graph admits several entries.
#[derive(Clone, Debug)]
pub struct CfgSummaryLoop {
    pub members: Vec<BlockId>,
    pub entries: Vec<CfgSummaryEdge>,
    pub exits: Vec<CfgSummaryEdge>,
}

/// Effect and topology summary for one validated block.
#[derive(Clone, Debug)]
pub struct CfgBlockEffectSummary {
    id: BlockId,
    start_address: u64,
    effects: Option<EffectSummary>,
    terminator: Terminator,
    exceptional_edges: Vec<ExceptionalEdge>,
}

impl CfgBlockEffectSummary {
    pub const fn id(&self) -> BlockId {
        self.id
    }

    pub const fn start_address(&self) -> u64 {
        self.start_address
    }

    /// `None` means the block contains no instruction fragments. It does not
    /// mean the block's control terminator is absent.
    pub const fn effects(&self) -> Option<&EffectSummary> {
        self.effects.as_ref()
    }

    pub const fn terminator(&self) -> &Terminator {
        &self.terminator
    }

    pub fn exceptional_edges(&self) -> &[ExceptionalEdge] {
        &self.exceptional_edges
    }
}

/// A semantics-only region summary that preserves CFG shape instead of
/// unsoundly flattening alternative paths into one state delta.
///
/// Each block owns an ordinary straight-line [`EffectSummary`]. `edges`,
/// `joins`, and `loops` make alternative, cyclic, and exceptional composition
/// explicit. Consumers remain responsible for path selection and fixed-point
/// policy; archsem does not infer ABI meaning, aliases, or dispatcher roles.
#[derive(Clone, Debug)]
pub struct CfgEffectSummary {
    entry: BlockId,
    blocks: BTreeMap<BlockId, CfgBlockEffectSummary>,
    edges: Vec<CfgSummaryEdge>,
    joins: Vec<CfgSummaryJoin>,
    loops: Vec<CfgSummaryLoop>,
    effective_fidelity: SemanticFidelity,
}

impl Function {
    /// Summarize a complete intraprocedural CFG without collapsing paths,
    /// loops, or exceptional exits.
    pub fn cfg_effect_summary(
        &self,
        config: EffectSummaryConfig<'_>,
    ) -> Result<CfgEffectSummary, CfgEffectSummaryError> {
        CfgEffectSummary::from_function(self, config)
    }
}

impl CfgEffectSummary {
    pub fn from_function(
        function: &Function,
        config: EffectSummaryConfig<'_>,
    ) -> Result<Self, CfgEffectSummaryError> {
        function
            .validate()
            .map_err(CfgEffectSummaryError::InvalidFunction)?;
        if function.completion() != Completion::Complete {
            return Err(CfgEffectSummaryError::IncompleteFunction);
        }
        if let Some((&block, _)) = function
            .blocks()
            .iter()
            .find(|(_, body)| body.terminator.has_indirect_target())
        {
            return Err(CfgEffectSummaryError::OpenWorldIndirectTarget(block));
        }

        let mut blocks = BTreeMap::new();
        for (&id, block) in function.blocks() {
            let effects = if block.fragments.is_empty() {
                None
            } else {
                let fragments = block.fragments.iter().collect::<Vec<_>>();
                Some(
                    EffectSummary::from_straight_line(&fragments, config).map_err(|source| {
                        CfgEffectSummaryError::InvalidBlockSummary { block: id, source }
                    })?,
                )
            };
            blocks.insert(
                id,
                CfgBlockEffectSummary {
                    id,
                    start_address: block.start_address,
                    effects,
                    terminator: block.terminator.clone(),
                    exceptional_edges: block.exceptional_edges.clone(),
                },
            );
        }

        let edges = cfg_summary_edges(function);
        let mut incoming: BTreeMap<BlockId, Vec<CfgSummaryEdge>> = BTreeMap::new();
        for edge in &edges {
            incoming.entry(edge.to).or_default().push(*edge);
        }
        let joins = incoming
            .into_iter()
            .filter_map(|(block, incoming)| {
                (incoming.len() > 1).then_some(CfgSummaryJoin { block, incoming })
            })
            .collect();
        let loops = cfg_summary_loops(function, &edges);
        let effective_fidelity = SemanticFidelity::join_dependencies(
            blocks
                .values()
                .filter_map(|block| block.effects.as_ref())
                .map(EffectSummary::effective_fidelity),
        )
        .unwrap_or(SemanticFidelity::UNKNOWN);

        Ok(Self {
            entry: function.entry(),
            blocks,
            edges,
            joins,
            loops,
            effective_fidelity,
        })
    }

    pub const fn entry(&self) -> BlockId {
        self.entry
    }

    pub fn blocks(&self) -> &BTreeMap<BlockId, CfgBlockEffectSummary> {
        &self.blocks
    }

    pub fn block(&self, id: BlockId) -> Option<&CfgBlockEffectSummary> {
        self.blocks.get(&id)
    }

    pub fn edges(&self) -> &[CfgSummaryEdge] {
        &self.edges
    }

    pub fn joins(&self) -> &[CfgSummaryJoin] {
        &self.joins
    }

    pub fn loops(&self) -> &[CfgSummaryLoop] {
        &self.loops
    }

    pub const fn effective_fidelity(&self) -> SemanticFidelity {
        self.effective_fidelity
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum CfgEffectSummaryError {
    InvalidFunction(FunctionError),
    IncompleteFunction,
    /// A value-bearing indirect transfer is executable but does not close the
    /// materialized block/predecessor topology.
    OpenWorldIndirectTarget(BlockId),
    InvalidBlockSummary {
        block: BlockId,
        source: EffectSummaryError,
    },
}

impl fmt::Display for CfgEffectSummaryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFunction(error) => write!(formatter, "invalid function: {error}"),
            Self::IncompleteFunction => {
                formatter.write_str("cannot summarize an incomplete function")
            }
            Self::OpenWorldIndirectTarget(block) => write!(
                formatter,
                "cannot claim exact CFG topology with an indirect target in block {block:?}"
            ),
            Self::InvalidBlockSummary { block, source } => {
                write!(formatter, "cannot summarize block {block:?}: {source}")
            }
        }
    }
}

impl std::error::Error for CfgEffectSummaryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidFunction(error) => Some(error),
            Self::InvalidBlockSummary { source, .. } => Some(source),
            Self::IncompleteFunction | Self::OpenWorldIndirectTarget(_) => None,
        }
    }
}

fn cfg_summary_edges(function: &Function) -> Vec<CfgSummaryEdge> {
    let mut edges = Vec::new();
    for (&from, block) in function.blocks() {
        edges.extend(block.successors().into_iter().map(|to| CfgSummaryEdge {
            from,
            to,
            kind: CfgSummaryEdgeKind::Normal,
        }));
        edges.extend(block.exceptional_edges.iter().map(|edge| CfgSummaryEdge {
            from,
            to: edge.target,
            kind: CfgSummaryEdgeKind::Exceptional {
                site: edge.site,
                priority: edge.priority,
                kind: edge.kind,
            },
        }));
    }
    edges
}

fn cfg_summary_loops(function: &Function, edges: &[CfgSummaryEdge]) -> Vec<CfgSummaryLoop> {
    let mut forward: BTreeMap<BlockId, Vec<BlockId>> = function
        .blocks()
        .keys()
        .copied()
        .map(|block| (block, Vec::new()))
        .collect();
    let mut reverse = forward.clone();
    for edge in edges {
        forward.entry(edge.from).or_default().push(edge.to);
        reverse.entry(edge.to).or_default().push(edge.from);
    }
    for successors in forward.values_mut().chain(reverse.values_mut()) {
        successors.sort_unstable();
        successors.dedup();
    }

    let mut seen = BTreeSet::new();
    let mut finish = Vec::with_capacity(forward.len());
    for &root in forward.keys() {
        if seen.contains(&root) {
            continue;
        }
        let mut stack = vec![(root, false)];
        while let Some((block, expanded)) = stack.pop() {
            if expanded {
                finish.push(block);
                continue;
            }
            if !seen.insert(block) {
                continue;
            }
            stack.push((block, true));
            for &successor in forward[&block].iter().rev() {
                if !seen.contains(&successor) {
                    stack.push((successor, false));
                }
            }
        }
    }

    let mut assigned = BTreeSet::new();
    let mut loops = Vec::new();
    for &root in finish.iter().rev() {
        if !assigned.insert(root) {
            continue;
        }
        let mut members = Vec::new();
        let mut stack = vec![root];
        while let Some(block) = stack.pop() {
            members.push(block);
            for &predecessor in reverse[&block].iter().rev() {
                if assigned.insert(predecessor) {
                    stack.push(predecessor);
                }
            }
        }
        members.sort_unstable();
        let member_set = members.iter().copied().collect::<BTreeSet<_>>();
        let cyclic = members.len() > 1
            || forward[&members[0]]
                .iter()
                .any(|successor| *successor == members[0]);
        if !cyclic {
            continue;
        }
        let entries = edges
            .iter()
            .copied()
            .filter(|edge| member_set.contains(&edge.to) && !member_set.contains(&edge.from))
            .collect();
        let exits = edges
            .iter()
            .copied()
            .filter(|edge| member_set.contains(&edge.from) && !member_set.contains(&edge.to))
            .collect();
        loops.push(CfgSummaryLoop {
            members,
            entries,
            exits,
        });
    }
    loops.sort_by_key(|region| region.members[0]);
    loops
}

impl Fragment {
    /// Summarize this fragment without introducing ABI or platform policy.
    pub fn effect_summary(
        &self,
        config: EffectSummaryConfig<'_>,
    ) -> Result<EffectSummary, EffectSummaryError> {
        EffectSummary::from_fragment(self, config)
    }
}

impl EffectSummary {
    pub fn from_fragment(
        fragment: &Fragment,
        config: EffectSummaryConfig<'_>,
    ) -> Result<Self, EffectSummaryError> {
        Self::from_straight_line(&[fragment], config)
    }

    /// Summarize fragments that execute in the supplied order. Every fragment
    /// except the last must fall through; control-flow recovery is deliberately
    /// outside this analysis.
    pub fn from_straight_line(
        fragments: &[&Fragment],
        config: EffectSummaryConfig<'_>,
    ) -> Result<Self, EffectSummaryError> {
        if fragments.is_empty() {
            return Err(EffectSummaryError::EmptyComposition);
        }
        for (fragment, item) in fragments.iter().enumerate() {
            let state = item.incompleteness().state();
            if state.blocks_destructive_transforms() {
                return Err(EffectSummaryError::IncompleteFragment { fragment, state });
            }
        }
        validate_observables(config.observable_registers)?;

        let normalization = config
            .manifest
            .map_or(RegisterNormalization::Raw, |manifest| {
                RegisterNormalization::Manifest(RegisterLayout::from_manifest(manifest))
            });
        let observable_registers = config
            .observable_registers
            .iter()
            .copied()
            .map(|requested| RegisterObservation {
                requested,
                slice: observation_slice(requested, config.manifest),
            })
            .collect::<Vec<_>>();

        let mut summary = Self {
            normalization,
            fragments: Vec::with_capacity(fragments.len()),
            boundaries: Vec::new(),
            observable_registers,
            preserved_registers: Vec::new(),
            effective_fidelity: SemanticFidelity::UNKNOWN,
        };

        for (fragment_index, fragment) in fragments.iter().copied().enumerate() {
            if fragment_index + 1 != fragments.len()
                && fragment.control.kind() != ControlTransferKind::Fallthrough
            {
                return Err(EffectSummaryError::NonFallThroughBeforeEnd {
                    fragment: fragment_index,
                });
            }
            summary.push_fragment(fragment_index, fragment, config.manifest)?;
        }
        summary.finish_derived_fields();
        Ok(summary)
    }

    /// Compose already-derived straight-line summaries. Observable universes
    /// and normalization modes must match exactly, preventing silent alias-rule
    /// changes at summary boundaries.
    pub fn compose_straight_line(summaries: &[Self]) -> Result<Self, EffectSummaryError> {
        let Some(first) = summaries.first() else {
            return Err(EffectSummaryError::EmptyComposition);
        };
        let mut composed = Self {
            normalization: first.normalization.clone(),
            fragments: Vec::new(),
            boundaries: Vec::new(),
            observable_registers: first.observable_registers.clone(),
            preserved_registers: Vec::new(),
            effective_fidelity: SemanticFidelity::UNKNOWN,
        };

        for (summary_index, summary) in summaries.iter().enumerate() {
            if summary.normalization != composed.normalization {
                return Err(EffectSummaryError::NormalizationMismatch);
            }
            if summary.observable_registers != composed.observable_registers {
                return Err(EffectSummaryError::ObservableUniverseMismatch);
            }
            if summary_index + 1 != summaries.len() && !summary.falls_through() {
                return Err(EffectSummaryError::NonFallThroughBeforeEnd {
                    fragment: composed.fragments.len() + summary.fragments.len() - 1,
                });
            }

            let fragment_offset = composed.fragments.len();
            composed.fragments.extend(summary.fragments.iter().cloned());
            let shifted = summary
                .boundaries
                .iter()
                .cloned()
                .map(|boundary| shift_boundary(boundary, fragment_offset, &summary.fragments))
                .collect::<Result<Vec<_>, _>>()?;
            composed.boundaries.extend(shifted);
        }
        composed.finish_derived_fields();
        Ok(composed)
    }

    pub const fn normalization(&self) -> &RegisterNormalization {
        &self.normalization
    }

    pub fn fragments(&self) -> &[SummaryFragment] {
        &self.fragments
    }

    pub fn boundaries(&self) -> &[EffectBoundary] {
        &self.boundaries
    }

    pub fn observable_registers(&self) -> &[RegisterObservation] {
        &self.observable_registers
    }

    pub fn preserved_registers(&self) -> &[PreservedRegisterSlice] {
        &self.preserved_registers
    }

    pub const fn effective_fidelity(&self) -> SemanticFidelity {
        self.effective_fidelity
    }

    pub fn register_reads(&self) -> impl Iterator<Item = (&SummarySite, &RegisterReadEffect)> {
        self.boundaries
            .iter()
            .filter_map(|boundary| match &boundary.kind {
                EffectBoundaryKind::RegisterRead(effect) => Some((&boundary.site, effect)),
                _ => None,
            })
    }

    pub fn register_writes(&self) -> impl Iterator<Item = (&SummarySite, &RegisterWriteEffect)> {
        self.boundaries
            .iter()
            .filter_map(|boundary| match &boundary.kind {
                EffectBoundaryKind::RegisterWrite(effect) => Some((&boundary.site, effect)),
                _ => None,
            })
    }

    pub fn flag_reads(&self) -> impl Iterator<Item = (&SummarySite, &RegisterReadEffect)> {
        self.register_reads()
            .filter(|(_, effect)| effect.access.register.id.role == RegisterRole::Flag)
    }

    pub fn flag_writes(&self) -> impl Iterator<Item = (&SummarySite, &RegisterWriteEffect)> {
        self.register_writes()
            .filter(|(_, effect)| effect.access.register.id.role == RegisterRole::Flag)
    }

    pub fn undefined_writes(&self) -> impl Iterator<Item = (&SummarySite, &RegisterWriteEffect)> {
        self.register_writes()
            .filter(|(_, effect)| effect.influence.architecturally_undefined)
    }

    pub fn memory_effects(&self) -> impl Iterator<Item = (&SummarySite, &MemoryEffect)> {
        self.boundaries
            .iter()
            .filter_map(|boundary| match &boundary.kind {
                EffectBoundaryKind::Memory(effect) => Some((&boundary.site, effect.as_ref())),
                _ => None,
            })
    }

    pub fn fault_behaviors(&self) -> impl Iterator<Item = (&SummarySite, FaultBehavior<'_>)> {
        self.boundaries.iter().filter_map(|boundary| {
            boundary
                .fault_behavior()
                .map(|fault| (&boundary.site, fault))
        })
    }

    pub fn uncertainty_boundaries(
        &self,
    ) -> impl Iterator<Item = (&SummarySite, &UncertaintyEffect, SemanticFidelity)> {
        self.boundaries
            .iter()
            .filter_map(|boundary| match &boundary.kind {
                EffectBoundaryKind::Uncertainty(effect) => {
                    Some((&boundary.site, effect, boundary.fidelity))
                }
                _ => None,
            })
    }

    pub fn controls(
        &self,
    ) -> impl DoubleEndedIterator<Item = (&SummarySite, &SemanticControl<SummaryValue>)> {
        self.boundaries
            .iter()
            .filter_map(|boundary| match &boundary.kind {
                EffectBoundaryKind::Control(control) => Some((&boundary.site, control)),
                _ => None,
            })
    }

    fn falls_through(&self) -> bool {
        self.controls()
            .next_back()
            .is_some_and(|(_, control)| control.kind() == ControlTransferKind::Fallthrough)
    }

    fn push_fragment(
        &mut self,
        fragment_index: usize,
        fragment: &Fragment,
        manifest: Option<&ArchManifest>,
    ) -> Result<(), EffectSummaryError> {
        let fidelity = FidelityAnalysis::derive(fragment)?;
        self.fragments.push(SummaryFragment {
            source_address: fragment.source_address,
            mnemonic: fragment.mnemonic.clone(),
            value_bits: fragment.value_bits.clone(),
            instruction_execution_group: fragment.instruction_execution_group(),
        });

        if declaration_is_boundary(fidelity.declaration()) {
            self.boundaries.push(EffectBoundary {
                site: SummarySite {
                    fragment: fragment_index,
                    position: SummaryPosition::Entry,
                },
                kind: EffectBoundaryKind::Uncertainty(UncertaintyEffect::SemanticDeclaration),
                fidelity: fidelity.declaration(),
            });
        }

        for (index, node) in fragment.nodes.iter().enumerate() {
            let event = fragment.node_id(index).ok_or(EffectSummaryError::Fidelity(
                FidelityAnalysisError::MissingEventIdentity { index },
            ))?;
            let event_fidelity = fidelity
                .event(event)
                .ok_or(EffectSummaryError::MissingEventFidelity(event))?;
            let identity = EventIdentity {
                id: event,
                ordinal: EventOrdinal(index),
                class: EventClass::Node,
            };
            let site = SummarySite {
                fragment: fragment_index,
                position: SummaryPosition::Event(identity),
            };
            if let Some(kind) =
                summarize_node(fragment_index, event, node, event_fidelity, manifest)?
            {
                self.boundaries.push(EffectBoundary {
                    site,
                    kind,
                    fidelity: event_fidelity,
                });
            }
        }

        let terminal_fidelity = fidelity.terminal();
        self.boundaries.push(EffectBoundary {
            site: SummarySite {
                fragment: fragment_index,
                position: SummaryPosition::Event(EventIdentity {
                    id: EventId::TERMINAL,
                    ordinal: EventOrdinal(fragment.nodes.len()),
                    class: EventClass::Terminal,
                }),
            },
            kind: EffectBoundaryKind::Control(map_control(
                &fragment.control,
                fragment_index,
                &fragment.value_bits,
            )?),
            fidelity: terminal_fidelity,
        });
        Ok(())
    }

    fn finish_derived_fields(&mut self) {
        self.effective_fidelity = SemanticFidelity::join_dependencies(
            self.boundaries.iter().map(|boundary| boundary.fidelity),
        )
        .unwrap_or(SemanticFidelity::UNKNOWN);
        self.preserved_registers = derive_preserved(
            &self.normalization,
            &self.observable_registers,
            &self.boundaries,
        );
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum EffectSummaryError {
    EmptyComposition,
    IncompleteFragment {
        fragment: usize,
        state: crate::ir::IncompletenessState,
    },
    DuplicateObservable(RegisterDesc),
    NonFallThroughBeforeEnd {
        fragment: usize,
    },
    NormalizationMismatch,
    ObservableUniverseMismatch,
    Fidelity(FidelityAnalysisError),
    MissingEventFidelity(EventId),
    InvalidMemoryContract {
        event: EventId,
        source: MemoryValidationError,
    },
    InvalidControl(ControlValidationError),
}

impl fmt::Display for EffectSummaryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyComposition => formatter.write_str("cannot summarize an empty sequence"),
            Self::IncompleteFragment { fragment, state } => write!(
                formatter,
                "cannot summarize incomplete fragment {fragment} ({state:?})"
            ),
            Self::DuplicateObservable(register) => {
                write!(formatter, "duplicate observable register {register:?}")
            }
            Self::NonFallThroughBeforeEnd { fragment } => write!(
                formatter,
                "fragment {fragment} does not fall through before the end of the straight-line sequence"
            ),
            Self::NormalizationMismatch => {
                formatter.write_str("effect summaries use different register normalization modes")
            }
            Self::ObservableUniverseMismatch => {
                formatter.write_str("effect summaries use different observable register universes")
            }
            Self::Fidelity(error) => write!(formatter, "cannot derive effect fidelity: {error}"),
            Self::MissingEventFidelity(event) => {
                write!(formatter, "event {event:?} has no derived fidelity")
            }
            Self::InvalidMemoryContract { event, source } => {
                write!(formatter, "event {event:?} has an invalid memory contract: {source}")
            }
            Self::InvalidControl(error) => {
                write!(formatter, "invalid terminal control in effect summary: {error}")
            }
        }
    }
}

impl std::error::Error for EffectSummaryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Fidelity(error) => Some(error),
            Self::InvalidMemoryContract { source, .. } => Some(source),
            Self::InvalidControl(error) => Some(error),
            _ => None,
        }
    }
}

impl From<FidelityAnalysisError> for EffectSummaryError {
    fn from(error: FidelityAnalysisError) -> Self {
        Self::Fidelity(error)
    }
}

fn memory(effect: MemoryEffect) -> EffectBoundaryKind {
    EffectBoundaryKind::Memory(Box::new(effect))
}

fn summarize_node(
    fragment: usize,
    event: EventId,
    node: &Node,
    fidelity: SemanticFidelity,
    manifest: Option<&ArchManifest>,
) -> Result<Option<EffectBoundaryKind>, EffectSummaryError> {
    let value = |value| SummaryValue { fragment, value };
    let influence = OutputInfluence::from_fidelity(fidelity);
    Ok(Some(match node {
        Node::ReadReg { dst, reg } => EffectBoundaryKind::RegisterRead(RegisterReadEffect {
            access: register_access(*reg, manifest, None),
            output: value(*dst),
        }),
        Node::WriteReg {
            reg,
            value: input,
            policy,
        }
        | Node::WriteRegCond {
            reg,
            value: input,
            policy,
            ..
        } => EffectBoundaryKind::RegisterWrite(RegisterWriteEffect {
            access: register_access(*reg, manifest, Some(*policy)),
            value: value(*input),
            policy: *policy,
            condition: if let Node::WriteRegCond { cond, .. } = node {
                Some(value(*cond))
            } else {
                None
            },
            discarded: manifest
                .is_some_and(|manifest| manifest.register_file.zero_register == Some(reg.id)),
            influence,
        }),
        Node::Load { dst, addr, request } => memory(MemoryEffect {
            fault_reporting: false,
            kind: MemoryEventKind::Read,
            atomic_op: None,
            address: value(*addr),
            data_inputs: Vec::new(),
            outputs: vec![value(*dst)],
            contract: ordinary_contract(event, request, MemoryEventKind::Read, None, fragment)?,
            influence,
        }),
        Node::LoadCond {
            dst,
            addr,
            cond,
            request,
        } => memory(MemoryEffect {
            fault_reporting: false,
            kind: MemoryEventKind::Read,
            atomic_op: None,
            address: value(*addr),
            data_inputs: Vec::new(),
            outputs: vec![value(*dst)],
            contract: ordinary_contract(
                event,
                request,
                MemoryEventKind::Read,
                Some(*cond),
                fragment,
            )?,
            influence,
        }),
        Node::LoadTry {
            dst,
            fault,
            addr,
            cond,
            request,
        } => memory(MemoryEffect {
            fault_reporting: true,
            kind: MemoryEventKind::Read,
            atomic_op: None,
            address: value(*addr),
            data_inputs: Vec::new(),
            outputs: vec![value(*dst), value(*fault)],
            contract: ordinary_contract(
                event,
                request,
                MemoryEventKind::Read,
                Some(*cond),
                fragment,
            )?,
            influence,
        }),
        Node::Store {
            addr,
            value: input,
            request,
        } => memory(MemoryEffect {
            fault_reporting: false,
            kind: MemoryEventKind::Write,
            atomic_op: None,
            address: value(*addr),
            data_inputs: vec![value(*input)],
            outputs: Vec::new(),
            contract: ordinary_contract(event, request, MemoryEventKind::Write, None, fragment)?,
            influence,
        }),
        Node::StoreCond {
            addr,
            value: input,
            cond,
            request,
        } => memory(MemoryEffect {
            fault_reporting: false,
            kind: MemoryEventKind::Write,
            atomic_op: None,
            address: value(*addr),
            data_inputs: vec![value(*input)],
            outputs: Vec::new(),
            contract: ordinary_contract(
                event,
                request,
                MemoryEventKind::Write,
                Some(*cond),
                fragment,
            )?,
            influence,
        }),
        Node::ProbeWrite {
            addr,
            cond,
            request,
        } => memory(MemoryEffect {
            fault_reporting: false,
            kind: MemoryEventKind::WriteProbe,
            atomic_op: None,
            address: value(*addr),
            data_inputs: Vec::new(),
            outputs: Vec::new(),
            contract: ordinary_contract(
                event,
                request,
                MemoryEventKind::WriteProbe,
                *cond,
                fragment,
            )?,
            influence,
        }),
        Node::AtomicRmw {
            dst,
            op,
            addr,
            value: input,
            event: contract,
        } => memory(MemoryEffect {
            fault_reporting: false,
            kind: MemoryEventKind::ReadModifyWrite,
            atomic_op: Some(*op),
            address: value(*addr),
            data_inputs: vec![value(*input)],
            outputs: vec![value(*dst)],
            contract: contract.as_ref().clone().map_inputs(value),
            influence,
        }),
        Node::AtomicCmpxchg {
            old,
            ok,
            addr,
            expected,
            desired,
            event: contract,
        } => memory(MemoryEffect {
            fault_reporting: false,
            kind: MemoryEventKind::CompareExchange,
            atomic_op: None,
            address: value(*addr),
            data_inputs: vec![value(*expected), value(*desired)],
            outputs: vec![value(*old), value(*ok)],
            contract: contract.as_ref().clone().map_inputs(value),
            influence,
        }),
        Node::LoadExcl {
            dst,
            addr,
            event: contract,
        } => memory(MemoryEffect {
            fault_reporting: false,
            kind: MemoryEventKind::LoadExclusive,
            atomic_op: None,
            address: value(*addr),
            data_inputs: Vec::new(),
            outputs: vec![value(*dst)],
            contract: contract.as_ref().clone().map_inputs(value),
            influence,
        }),
        Node::StoreExcl {
            dst,
            addr,
            value: input,
            event: contract,
        } => memory(MemoryEffect {
            fault_reporting: false,
            kind: MemoryEventKind::StoreExclusive,
            atomic_op: None,
            address: value(*addr),
            data_inputs: vec![value(*input)],
            outputs: vec![value(*dst)],
            contract: contract.as_ref().clone().map_inputs(value),
            influence,
        }),
        Node::Fence { request } => EffectBoundaryKind::Fence(*request),
        Node::ClearReservation { reservation } => {
            EffectBoundaryKind::ReservationClear(*reservation)
        }
        Node::Commit => EffectBoundaryKind::Commit,
        Node::Fault { kind } => EffectBoundaryKind::Fault(ExplicitFaultEffect {
            kind: *kind,
            condition: None,
        }),
        Node::TrapIf { cond, kind, .. } => EffectBoundaryKind::Fault(ExplicitFaultEffect {
            kind: *kind,
            condition: Some(value(*cond)),
        }),
        Node::Require { pred, reason } => EffectBoundaryKind::Requirement(RequirementEffect {
            predicate: value(*pred),
            reason,
        }),
        Node::Choice { dst, spec } => EffectBoundaryKind::Uncertainty(UncertaintyEffect::Choice {
            output: value(*dst),
            spec: *spec.as_ref(),
        }),
        Node::OpaqueValue { dst } => {
            EffectBoundaryKind::Uncertainty(UncertaintyEffect::OpaqueValue {
                output: value(*dst),
            })
        }
        Node::Intrinsic {
            execution,
            descriptor,
            dst,
            args,
        } => EffectBoundaryKind::Uncertainty(UncertaintyEffect::Intrinsic {
            execution: *execution,
            descriptor: descriptor.as_ref().clone(),
            args: args.iter().copied().map(value).collect(),
            outputs: dst.iter().copied().map(value).collect(),
        }),
        Node::IntrinsicMulti {
            execution,
            descriptor,
            dsts,
            args,
        } => EffectBoundaryKind::Uncertainty(UncertaintyEffect::Intrinsic {
            execution: *execution,
            descriptor: descriptor.as_ref().clone(),
            args: args.iter().copied().map(value).collect(),
            outputs: dsts.iter().copied().map(value).collect(),
        }),
        Node::Const { .. }
        | Node::WideConst { .. }
        | Node::IndexedRegisterRead { .. }
        | Node::IndexedRegisterWrite { .. }
        | Node::BinOp { .. }
        | Node::UnOp { .. }
        | Node::Compare { .. }
        | Node::Convert { .. }
        | Node::Select { .. }
        | Node::ExtractElement { .. }
        | Node::InsertElement { .. }
        | Node::FpUnary { .. }
        | Node::FpCompare { .. }
        | Node::FpBinOpStatus { .. }
        | Node::FpBinOp { .. }
        | Node::FpFma { .. }
        | Node::FpFmaStatus { .. } => return Ok(None),
    }))
}

fn ordinary_contract(
    event: EventId,
    request: &architectura_core::MemoryAccessRequest,
    kind: MemoryEventKind,
    predicate: Option<ValueId>,
    fragment: usize,
) -> Result<MemoryEventContract<SummaryValue>, EffectSummaryError> {
    let descriptor = MemoryEventDescriptor::new(kind)
        .with_false_status(FalseStatusValue::NotApplicable)
        .with_compare_exchange_failure_ordering(
            architectura_core::CompareExchangeFailureOrdering::NotApplicable,
        );
    let inputs = MemoryEventInputs {
        predicate: predicate.map(|value| SummaryValue { fragment, value }),
        dynamic_transfer_mask: None,
        false_data_passthrough: None,
        false_status_passthrough: None,
    };
    MemoryEventContract::new(request.clone(), descriptor, inputs)
        .map_err(|source| EffectSummaryError::InvalidMemoryContract { event, source })
}

fn register_access(
    register: RegisterDesc,
    manifest: Option<&ArchManifest>,
    policy: Option<RegisterWritePolicy>,
) -> RegisterAccess {
    let manifest_view = manifest.map(|manifest| {
        let mut view = register_view(register, &manifest.register_file);
        if let Some(policy) = policy {
            match policy {
                RegisterWritePolicy::Default => {}
                RegisterWritePolicy::Merge if view.bits < view.parent.bits => {
                    view.write = WriteKind::Merge;
                }
                RegisterWritePolicy::ZeroUpper if view.bits < view.parent.bits => {
                    view.write = WriteKind::ZeroExtend;
                }
                RegisterWritePolicy::Merge | RegisterWritePolicy::ZeroUpper => {}
            }
        }
        view
    });
    RegisterAccess {
        register,
        manifest_view,
    }
}

fn declaration_is_boundary(fidelity: SemanticFidelity) -> bool {
    !matches!(fidelity.coverage, SemanticCoverage::Exact)
        || !matches!(
            fidelity.determinism,
            architectura_core::DeterminismClass::Deterministic
        )
        || !fidelity.choice_kinds.is_empty()
}

fn validate_observables(observables: &[RegisterDesc]) -> Result<(), EffectSummaryError> {
    for (index, observable) in observables.iter().copied().enumerate() {
        if observables[..index].contains(&observable) {
            return Err(EffectSummaryError::DuplicateObservable(observable));
        }
    }
    Ok(())
}

fn observation_slice(register: RegisterDesc, manifest: Option<&ArchManifest>) -> RegisterSlice {
    if let Some(manifest) = manifest {
        let view = register_view(register, &manifest.register_file);
        RegisterSlice {
            parent: view.parent,
            offset: view.offset,
            bits: view.bits,
        }
    } else {
        RegisterSlice {
            parent: ParentReg {
                id: register.id,
                bits: register.bits,
            },
            offset: 0,
            bits: register.bits,
        }
    }
}

fn derive_preserved(
    normalization: &RegisterNormalization,
    observations: &[RegisterObservation],
    boundaries: &[EffectBoundary],
) -> Vec<PreservedRegisterSlice> {
    let mut result = Vec::new();
    for observation in observations {
        let mut intervals = vec![(
            u32::from(observation.slice.offset),
            u32::from(observation.slice.offset) + u32::from(observation.slice.bits),
        )];
        for boundary in boundaries {
            match &boundary.kind {
                EffectBoundaryKind::RegisterWrite(write) => {
                    subtract_write(normalization, observation, write, &mut intervals)
                }
                EffectBoundaryKind::Uncertainty(UncertaintyEffect::Intrinsic {
                    descriptor,
                    ..
                }) => subtract_opaque_register_effects(
                    normalization,
                    observation,
                    descriptor,
                    &mut intervals,
                ),
                _ => {}
            }
            if intervals.is_empty() {
                break;
            }
        }
        result.extend(
            intervals
                .into_iter()
                .map(|(start, end)| PreservedRegisterSlice {
                    observable: observation.requested,
                    slice: RegisterSlice {
                        parent: observation.slice.parent,
                        offset: u16::try_from(start).expect("register offsets originate as u16"),
                        bits: u16::try_from(end - start).expect("register widths originate as u16"),
                    },
                }),
        );
    }
    result
}

fn subtract_write(
    normalization: &RegisterNormalization,
    observation: &RegisterObservation,
    write: &RegisterWriteEffect,
    intervals: &mut Vec<(u32, u32)>,
) {
    if write.discarded {
        return;
    }
    match normalization {
        RegisterNormalization::Manifest(_) => {
            let Some(view) = write.access.manifest_view else {
                intervals.clear();
                return;
            };
            if view.parent != observation.slice.parent {
                return;
            }
            match view.write {
                WriteKind::Merge => subtract_interval(
                    intervals,
                    u32::from(view.offset),
                    u32::from(view.offset) + u32::from(view.bits),
                ),
                WriteKind::Replace | WriteKind::ZeroExtend | WriteKind::Exact => {
                    intervals.clear();
                }
            }
        }
        RegisterNormalization::Raw => {
            if !same_physical_storage(observation.requested.id, write.access.register.id) {
                return;
            }
            if matches!(write.policy, RegisterWritePolicy::Merge)
                && observation.requested == write.access.register
            {
                subtract_interval(
                    intervals,
                    u32::from(observation.slice.offset),
                    u32::from(observation.slice.offset) + u32::from(observation.slice.bits),
                );
            } else {
                // Default and ZeroUpper need the manifest's alias/write rules;
                // differing exact descriptors may also alias. Do not claim a
                // preserved remainder in raw mode.
                intervals.clear();
            }
        }
    }
}

fn subtract_opaque_register_effects(
    normalization: &RegisterNormalization,
    observation: &RegisterObservation,
    descriptor: &OpaqueIntrinsic,
    intervals: &mut Vec<(u32, u32)>,
) {
    for effect in &descriptor.registers {
        if !matches!(
            effect.effect,
            OpaqueRegisterEffectKind::Write { .. }
                | OpaqueRegisterEffectKind::Undefined
                | OpaqueRegisterEffectKind::ConservativeClobber
        ) {
            continue;
        }
        let aliases = match effect.target {
            OpaqueRegisterTarget::AllArchitecturalState | OpaqueRegisterTarget::AllRegisters => {
                true
            }
            OpaqueRegisterTarget::AllFlags => observation.requested.id.role == RegisterRole::Flag,
            OpaqueRegisterTarget::Storage(register) => match normalization {
                RegisterNormalization::Manifest(_) => {
                    same_physical_storage(register, observation.slice.parent.id)
                }
                RegisterNormalization::Raw => {
                    same_physical_storage(register, observation.requested.id)
                }
            },
            OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => {
                match normalization {
                    RegisterNormalization::Manifest(_) => {
                        same_physical_storage(register.id, observation.slice.parent.id)
                    }
                    RegisterNormalization::Raw => {
                        same_physical_storage(register.id, observation.requested.id)
                    }
                }
            }
            _ => true,
        };
        if aliases {
            intervals.clear();
            return;
        }
    }
}

fn opaque_may_fault(descriptor: &OpaqueIntrinsic) -> bool {
    if !matches!(descriptor.faults, OpaqueFaultBehavior::None) {
        return true;
    }
    match &descriptor.memory {
        OpaqueMemoryBehavior::None => false,
        OpaqueMemoryBehavior::Unknown => true,
        OpaqueMemoryBehavior::Events(events) => events
            .iter()
            .any(|event| !matches!(event.may_fault, MayFaultPolicy::Never)),
        _ => true,
    }
}

fn same_physical_storage(left: RegisterId, right: RegisterId) -> bool {
    left.cid == right.cid && left.arch == right.arch && left.role == right.role
}

fn subtract_interval(intervals: &mut Vec<(u32, u32)>, remove_start: u32, remove_end: u32) {
    let mut retained = Vec::with_capacity(intervals.len() + 1);
    for &(start, end) in intervals.iter() {
        if remove_end <= start || end <= remove_start {
            retained.push((start, end));
            continue;
        }
        if start < remove_start {
            retained.push((start, remove_start.min(end)));
        }
        if remove_end < end {
            retained.push((remove_end.max(start), end));
        }
    }
    *intervals = retained;
}

fn map_control(
    control: &SemanticControl<ValueId>,
    fragment: usize,
    value_bits: &[u16],
) -> Result<SemanticControl<SummaryValue>, EffectSummaryError> {
    control
        .try_map_values(
            &ResourceLimits::STANDARD,
            |value| {
                Ok::<_, std::convert::Infallible>(SummaryValue {
                    fragment,
                    value: *value,
                })
            },
            |value| value_bits.get(value.0 as usize).copied(),
        )
        .map_err(|error| match error {
            ControlMapError::Mapping(never) => match never {},
            ControlMapError::InvalidControl(error) => EffectSummaryError::InvalidControl(error),
        })
}

fn shift_boundary(
    mut boundary: EffectBoundary,
    fragment_offset: usize,
    fragments: &[SummaryFragment],
) -> Result<EffectBoundary, EffectSummaryError> {
    boundary.site.fragment += fragment_offset;
    boundary.kind = shift_kind(boundary.kind, fragment_offset, fragments)?;
    Ok(boundary)
}

fn shift_value(mut value: SummaryValue, fragment_offset: usize) -> SummaryValue {
    value.fragment += fragment_offset;
    value
}

fn shift_kind(
    kind: EffectBoundaryKind,
    fragment_offset: usize,
    fragments: &[SummaryFragment],
) -> Result<EffectBoundaryKind, EffectSummaryError> {
    Ok(match kind {
        EffectBoundaryKind::RegisterRead(mut effect) => {
            effect.output = shift_value(effect.output, fragment_offset);
            EffectBoundaryKind::RegisterRead(effect)
        }
        EffectBoundaryKind::RegisterWrite(mut effect) => {
            effect.value = shift_value(effect.value, fragment_offset);
            effect.condition = effect
                .condition
                .map(|condition| shift_value(condition, fragment_offset));
            EffectBoundaryKind::RegisterWrite(effect)
        }
        EffectBoundaryKind::Memory(mut effect) => {
            effect.address = shift_value(effect.address, fragment_offset);
            effect.data_inputs = effect
                .data_inputs
                .into_iter()
                .map(|value| shift_value(value, fragment_offset))
                .collect();
            effect.outputs = effect
                .outputs
                .into_iter()
                .map(|value| shift_value(value, fragment_offset))
                .collect();
            effect.contract = effect
                .contract
                .map_inputs(|value| shift_value(value, fragment_offset));
            EffectBoundaryKind::Memory(effect)
        }
        EffectBoundaryKind::Fault(mut effect) => {
            effect.condition = effect
                .condition
                .map(|value| shift_value(value, fragment_offset));
            EffectBoundaryKind::Fault(effect)
        }
        EffectBoundaryKind::Requirement(mut effect) => {
            effect.predicate = shift_value(effect.predicate, fragment_offset);
            EffectBoundaryKind::Requirement(effect)
        }
        EffectBoundaryKind::Uncertainty(effect) => EffectBoundaryKind::Uncertainty(match effect {
            UncertaintyEffect::SemanticDeclaration => UncertaintyEffect::SemanticDeclaration,
            UncertaintyEffect::Choice { output, spec } => UncertaintyEffect::Choice {
                output: shift_value(output, fragment_offset),
                spec,
            },
            UncertaintyEffect::OpaqueValue { output } => UncertaintyEffect::OpaqueValue {
                output: shift_value(output, fragment_offset),
            },
            UncertaintyEffect::Intrinsic {
                execution,
                descriptor,
                args,
                outputs,
            } => UncertaintyEffect::Intrinsic {
                execution,
                descriptor,
                args: args
                    .into_iter()
                    .map(|value| shift_value(value, fragment_offset))
                    .collect(),
                outputs: outputs
                    .into_iter()
                    .map(|value| shift_value(value, fragment_offset))
                    .collect(),
            },
        }),
        EffectBoundaryKind::Control(control) => {
            EffectBoundaryKind::Control(shift_control(control, fragment_offset, fragments)?)
        }
        EffectBoundaryKind::Fence(request) => EffectBoundaryKind::Fence(request),
        EffectBoundaryKind::ReservationClear(reservation) => {
            EffectBoundaryKind::ReservationClear(reservation)
        }
        EffectBoundaryKind::Commit => EffectBoundaryKind::Commit,
    })
}

fn shift_control(
    control: SemanticControl<SummaryValue>,
    fragment_offset: usize,
    fragments: &[SummaryFragment],
) -> Result<SemanticControl<SummaryValue>, EffectSummaryError> {
    control
        .try_map_values(
            &ResourceLimits::STANDARD,
            |value| Ok::<_, std::convert::Infallible>(shift_value(*value, fragment_offset)),
            |value| {
                fragments
                    .get(value.fragment)
                    .and_then(|fragment| fragment.value_bits.get(value.value.0 as usize))
                    .copied()
            },
        )
        .map_err(|error| match error {
            ControlMapError::Mapping(never) => match never {},
            ControlMapError::InvalidControl(error) => EffectSummaryError::InvalidControl(error),
        })
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{
        AddrSpace, AtomicAccess, AtomicDomain, AtomicScope, AtomicUnit, Atomicity, BinOp,
        ChoiceTemplate, ControlCaseConstant, ControlEffect, ControlGuard, ControlTarget,
        ControlTransfer, DecodeTransitionIntent, FenceAccess, FenceCompletion, FenceDomain,
        FenceKind, FenceRequest, FenceScope, InstructionExecutionGroup,
        InstructionExecutionGroupId, InstructionExecutionRole, IrEmitter, MayFaultPolicy,
        MemoryEndian, MemoryEventKind, MemoryOrdering, OpaqueExecutionId, OpaqueIntrinsic,
        OpaqueMemoryBehavior, RegisterDesc, RegisterWritePolicy, ResourceLimits, SemEntry,
        SemProgram, SemanticPathElement, SemanticProgramIdentity, SemanticProgramRevision,
        SemanticSite, Target, TrapPayload,
    };

    use super::*;
    use crate::ir::RtlEmitter;

    fn rax(bits: u16) -> RegisterDesc {
        RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, bits)
    }

    #[test]
    fn manifest_summary_reports_order_undefined_flags_and_preserved_slices() {
        let rax64 = rax(64);
        let al = rax(8);
        let cf = RegisterDesc::flag(crate::x86::regmap::CF, crate::x86::regmap::ARCH);
        let mut emitter = RtlEmitter::new();
        let _entry_rax = emitter.reg(rax64);
        let undefined = emitter.choice(ChoiceTemplate::unspecified().resolve(8));
        emitter.write_reg(al, undefined);
        let flag = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        emitter.write_reg(cf, flag);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let summary = fragment
            .effect_summary(EffectSummaryConfig::with_manifest(
                &crate::x86::X86_MANIFEST,
                &[rax64, cf],
            ))
            .unwrap();

        assert_eq!(summary.register_reads().count(), 1);
        assert_eq!(summary.register_writes().count(), 2);
        assert_eq!(summary.flag_writes().count(), 1);
        assert_eq!(summary.undefined_writes().count(), 2);
        let write = summary.register_writes().next().unwrap().1;
        assert_eq!(write.access.manifest_view.unwrap().write, WriteKind::Merge);
        assert!(write.influence.choice_influenced());
        assert_eq!(
            summary.preserved_registers(),
            &[PreservedRegisterSlice {
                observable: rax64,
                slice: RegisterSlice {
                    parent: register_view(rax64, &crate::x86::X86_MANIFEST.register_file).parent,
                    offset: 8,
                    bits: 56,
                },
            }]
        );

        let positions: Vec<_> = summary
            .boundaries()
            .iter()
            .filter_map(|boundary| match boundary.site.position {
                SummaryPosition::Event(identity) => Some(identity.ordinal.0),
                SummaryPosition::Entry => None,
            })
            .collect();
        assert!(positions.windows(2).all(|window| window[0] <= window[1]));
    }

    #[test]
    fn summary_retains_instruction_execution_group_membership() {
        static EMPTY: SemProgram = SemProgram::new(0, &[]);
        let parent = SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "summary.repeat",
                SemanticProgramRevision::DEFAULT,
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            [SemanticPathElement::Op(0)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let child_terminal = SemanticSite::try_new(
            parent.program().clone(),
            [
                SemanticPathElement::Op(0),
                SemanticPathElement::RepBody,
                SemanticPathElement::ImplicitTerminal,
            ],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let group = InstructionExecutionGroup::new(
            InstructionExecutionGroupId::new(0x1234),
            InstructionExecutionRole::RepeatBody,
        );
        let mut root = RtlEmitter::new();
        root.set_instruction_execution_root(group.id());
        root.set_terminal_semantic_site(Some(parent.as_ref()));
        let condition = root.imm(1, 1);
        let root = root.finish_legacy(ControlEffect::Rep {
            cond: condition,
            body: &EMPTY,
            latch: &EMPTY,
            entry: SemEntry::native("SUMMARY_REPEAT"),
        });
        let mut emitter = RtlEmitter::new();
        emitter
            .continue_repeat_instruction_execution(&root, InstructionExecutionRole::RepeatBody)
            .unwrap();
        emitter.set_terminal_semantic_site(Some(child_terminal.as_ref()));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let summary = fragment
            .effect_summary(EffectSummaryConfig::raw(&[]))
            .unwrap();
        assert_eq!(
            summary.fragments()[0].instruction_execution_group,
            Some(group)
        );
    }

    #[test]
    fn manifest_default_zero_extension_changes_the_whole_parent() {
        let rax64 = rax(64);
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(7, 32);
        emitter.write_reg(rax(32), value);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let summary = fragment
            .effect_summary(EffectSummaryConfig::with_manifest(
                &crate::x86::X86_MANIFEST,
                &[rax64],
            ))
            .unwrap();

        assert!(summary.preserved_registers().is_empty());
        assert_eq!(
            summary
                .register_writes()
                .next()
                .unwrap()
                .1
                .access
                .manifest_view
                .unwrap()
                .write,
            WriteKind::ZeroExtend
        );
    }

    #[test]
    fn memory_fence_fault_and_control_contracts_remain_typed() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let operand = emitter.imm(3, 32);
        let mut request = architectura_core::MemoryAccessRequest::new(
            AddrSpace::Data,
            64,
            32,
            8,
            MemoryEndian::Little,
        );
        request.may_fault = MayFaultPolicy::MayFault;
        request.ordering = MemoryOrdering::AcquireRelease;
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        let contract =
            MemoryEventContract::unconditional(request, MemoryEventKind::ReadModifyWrite).unwrap();
        let old = emitter.atomic_rmw(AtomicOp::Add, address, operand, contract);
        emitter.fence(FenceRequest::new(
            FenceKind::Memory,
            MemoryOrdering::SequentiallyConsistent,
            FenceScope::System,
            FenceDomain::FullSystem,
            FenceAccess::ReadsAndWrites,
            FenceCompletion::OrderingOnly,
        ));
        let zero = emitter.imm(0, 32);
        let condition = emitter.compare(architectura_core::CmpOp::Eq, old, zero);
        let fault = FaultKind::software("summary-test");
        emitter.trap_if(condition, fault);
        let fragment = emitter.finish_legacy(ControlEffect::Jump {
            target: Target::indirect(address),
        });

        let summary = fragment
            .effect_summary(EffectSummaryConfig::raw(&[]))
            .unwrap();
        let memory = summary.memory_effects().next().unwrap().1;
        assert_eq!(memory.kind, MemoryEventKind::ReadModifyWrite);
        assert_eq!(memory.atomic_op, Some(AtomicOp::Add));
        assert_eq!(memory.contract.request().data_width_bits, 32);
        assert_eq!(
            memory.contract.request().ordering,
            MemoryOrdering::AcquireRelease
        );
        assert_eq!(summary.fault_behaviors().count(), 2);
        assert!(summary.boundaries().iter().any(|boundary| matches!(
            boundary.kind,
            EffectBoundaryKind::Fence(FenceRequest {
                scope: FenceScope::System,
                ..
            })
        )));
        let control = summary.controls().next_back().unwrap().1;
        assert_eq!(control.kind(), ControlTransferKind::Jump);
        assert!(matches!(
            control.edges().unwrap().successors()[0].destination(),
            ControlDestination::Target(architectura_core::ControlTarget::Indirect(SummaryValue {
                fragment: 0,
                ..
            }))
        ));
    }

    #[test]
    fn summary_preserves_wide_switch_and_conditional_trap_topology() {
        let mut switch_emitter = RtlEmitter::new();
        let selector = switch_emitter.imm_wide(&[0x0123, 0x4567], 128);
        let case = ControlCaseConstant::try_new(
            128,
            &[0xaaaa_bbbb_cccc_dddd, 0x1111_2222_3333_4444],
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let control = ControlTransfer::switch(
            selector,
            vec![(
                case.clone(),
                ControlTarget::Direct(0x2000),
                DecodeTransitionIntent::Preserve,
            )],
            (
                ControlTarget::Direct(0x3000),
                DecodeTransitionIntent::Preserve,
            ),
            SemanticFidelity::UNKNOWN,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let switch = switch_emitter.finish(control);
        let summary = switch
            .effect_summary(EffectSummaryConfig::raw(&[]))
            .unwrap();
        let control = summary.controls().next_back().unwrap().1;
        assert_eq!(control.kind(), ControlTransferKind::Switch);
        let successors = control.edges().unwrap().successors();
        assert!(matches!(
            successors[0].guard(),
            ControlGuard::SelectorEquals {
                selector: SummaryValue { fragment: 0, value },
                value: mapped,
            } if *value == selector && mapped.bits() == 128 && mapped.limbs() == case.limbs()
        ));
        assert!(matches!(
            successors[1].guard(),
            ControlGuard::SelectorDefault {
                selector: SummaryValue { fragment: 0, value },
            } if *value == selector
        ));

        let mut trap_emitter = RtlEmitter::new();
        let condition = trap_emitter.imm(1, 1);
        let fault = FaultKind::software("summary-conditional");
        let control = ControlTransfer::conditional_trap(
            condition,
            architectura_core::ControlTrap::new(fault, TrapPayload::None),
            ControlTarget::NextInstruction,
            DecodeTransitionIntent::Preserve,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let trap = trap_emitter.finish(control);
        let summary = trap.effect_summary(EffectSummaryConfig::raw(&[])).unwrap();
        let control = summary.controls().next_back().unwrap().1;
        assert_eq!(control.kind(), ControlTransferKind::ConditionalTrap);
        assert_eq!(control.edges().unwrap().successors().len(), 2);
        assert!(summary.fault_behaviors().any(|(_, behavior)| matches!(
            behavior,
            FaultBehavior::TerminalTrap(kind) if kind == fault
        )));
    }

    #[test]
    fn opaque_summary_retains_one_execution_and_complete_effect_contract() {
        let observable = rax(64);
        let descriptor =
            OpaqueIntrinsic::legacy_multi("summary.opaque", 0, &[32, 64], &[observable.id], true);
        let mut emitter = RtlEmitter::new();
        let outputs = emitter.opaque_intrinsic(descriptor, &[]);
        assert_eq!(outputs.len(), 2);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let summary = fragment
            .effect_summary(EffectSummaryConfig::with_manifest(
                &crate::x86::X86_MANIFEST,
                &[observable],
            ))
            .unwrap();
        let intrinsic = summary
            .boundaries()
            .iter()
            .find_map(|boundary| match &boundary.kind {
                EffectBoundaryKind::Uncertainty(UncertaintyEffect::Intrinsic {
                    execution,
                    descriptor,
                    outputs,
                    ..
                }) => Some((*execution, descriptor, outputs.len())),
                _ => None,
            })
            .expect("opaque summary boundary");
        assert_eq!(intrinsic.0, OpaqueExecutionId(0));
        assert_eq!(intrinsic.1.identity.name, "summary.opaque");
        assert_eq!(intrinsic.2, 2);
        assert!(matches!(intrinsic.1.memory, OpaqueMemoryBehavior::Unknown));
        assert!(summary.fault_behaviors().any(|(_, fault)| matches!(
            fault,
            FaultBehavior::OpaqueIntrinsic {
                execution: OpaqueExecutionId(0),
                ..
            }
        )));
        assert!(summary.preserved_registers().is_empty());
    }

    #[test]
    fn composition_qualifies_values_and_rejects_early_control() {
        let rbx = RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64);
        let make = |constant| {
            let mut emitter = RtlEmitter::new();
            let value = emitter.imm(constant, 64);
            emitter.write_reg(rbx, value);
            emitter.finish_legacy(ControlEffect::FallThrough)
        };
        let first = make(1);
        let second = make(2);
        let observable = [rbx];
        let config = EffectSummaryConfig::with_manifest(&crate::x86::X86_MANIFEST, &observable);
        let first_summary = first.effect_summary(config).unwrap();
        let second_summary = second.effect_summary(config).unwrap();
        let composed =
            EffectSummary::compose_straight_line(&[first_summary.clone(), second_summary]).unwrap();
        assert_eq!(composed.fragments().len(), 2);
        assert_eq!(
            composed
                .register_writes()
                .map(|(_, write)| write.value.fragment)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert!(composed.preserved_registers().is_empty());

        let mut branch_emitter = RtlEmitter::new();
        let one = branch_emitter.imm(1, 1);
        let branch = branch_emitter.finish_legacy(ControlEffect::Branch {
            cond: one,
            taken: Target::direct(0x2000),
            fallthrough: 0x1001,
            delay_slots: 0,
            annul: architectura_core::AnnulRule::None,
        });
        let branch_summary = branch.effect_summary(config).unwrap();
        assert!(matches!(
            EffectSummary::compose_straight_line(&[branch_summary, first_summary]),
            Err(EffectSummaryError::NonFallThroughBeforeEnd { .. })
        ));
    }

    #[test]
    fn raw_mode_does_not_claim_alias_preservation_without_a_manifest() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(1, 8);
        emitter.write_reg_with_policy(rax(8), value, RegisterWritePolicy::Merge);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let summary = fragment
            .effect_summary(EffectSummaryConfig::raw(&[rax(64)]))
            .unwrap();
        assert!(summary.preserved_registers().is_empty());

        // The summary still retains the unresolved raw write policy.
        assert_eq!(
            summary.register_writes().next().unwrap().1.policy,
            RegisterWritePolicy::Merge
        );
    }

    #[test]
    fn effect_summary_rejects_incomplete_fragment_preservation_claims() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(1, 64);
        emitter.write_reg(rax(64), value);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.declare_incompleteness_unknown().unwrap();
        let observable = [rax(64)];

        assert!(matches!(
            fragment.effect_summary(EffectSummaryConfig::with_manifest(
                &crate::x86::X86_MANIFEST,
                &observable,
            )),
            Err(EffectSummaryError::IncompleteFragment {
                fragment: 0,
                state: crate::ir::IncompletenessState::Unknown,
            })
        ));
    }

    #[test]
    fn straight_line_constructor_matches_explicit_composition() {
        let mut first_emitter = RtlEmitter::new();
        let one = first_emitter.imm(1, 64);
        let two = first_emitter.imm(2, 64);
        let sum = first_emitter.binop(BinOp::Add, one, two, 64);
        first_emitter.write_reg(rax(64), sum);
        let first = first_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut second_emitter = RtlEmitter::new();
        let read = second_emitter.reg(rax(64));
        second_emitter.write_reg(rax(64), read);
        let second = second_emitter.finish_legacy(ControlEffect::FallThrough);
        let observable = [rax(64)];
        let config = EffectSummaryConfig::with_manifest(&crate::x86::X86_MANIFEST, &observable);

        let direct = EffectSummary::from_straight_line(&[&first, &second], config).unwrap();
        let composed = EffectSummary::compose_straight_line(&[
            first.effect_summary(config).unwrap(),
            second.effect_summary(config).unwrap(),
        ])
        .unwrap();
        assert_eq!(direct.fragments(), composed.fragments());
        assert_eq!(
            direct.register_reads().count(),
            composed.register_reads().count()
        );
        assert_eq!(
            direct.register_writes().count(),
            composed.register_writes().count()
        );
        assert_eq!(direct.preserved_registers(), composed.preserved_registers());
    }

    #[test]
    fn cfg_summary_retains_joins_loops_and_exact_exceptional_edges() {
        fn predicate_fragment(value: u64) -> (Fragment, ValueId) {
            let mut emitter = RtlEmitter::new();
            let predicate = emitter.imm(value, 1);
            (emitter.finish_legacy(ControlEffect::FallThrough), predicate)
        }

        let ids = (0..5).map(BlockId).collect::<Vec<_>>();
        let mut function = Function::new(ids[0]);

        let (entry_fragment, entry_predicate) = predicate_fragment(1);
        let mut entry = crate::ir::BasicBlock::new(ids[0], 0x1000);
        entry.fragments.push(entry_fragment);
        entry.terminator = Terminator::Branch {
            condition: Some(crate::ir::BlockValue {
                fragment: 0,
                value: entry_predicate,
            }),
            taken: crate::ir::test_cfg_block(ids[1]),
            fallthrough: crate::ir::test_cfg_block(ids[2]),
        };
        function.insert_block(entry);

        let mut left = crate::ir::BasicBlock::new(ids[1], 0x1010);
        left.terminator = Terminator::Jump(crate::ir::test_cfg_block(ids[3]));
        function.insert_block(left);

        let mut faulting_emitter = RtlEmitter::new();
        let address = faulting_emitter.imm(0x2000, 64);
        let _loaded = faulting_emitter.load(address, crate::ir::test_memory_request(32));
        let faulting_fragment = faulting_emitter.finish_legacy(ControlEffect::FallThrough);
        let mut right = crate::ir::BasicBlock::new(ids[2], 0x1020);
        right.fragments.push(faulting_fragment);
        right.terminator = Terminator::Jump(crate::ir::test_cfg_block(ids[3]));
        let fault_site = ExceptionalSite {
            block: ids[2],
            fragment: 0,
            event: EventId(1),
        };
        right
            .exceptional_edges
            .push(ExceptionalEdge::unresolved(fault_site, ids[4]));
        function.insert_block(right);

        let (loop_fragment, loop_predicate) = predicate_fragment(0);
        let mut loop_block = crate::ir::BasicBlock::new(ids[3], 0x1030);
        loop_block.fragments.push(loop_fragment);
        loop_block.terminator = Terminator::Branch {
            condition: Some(crate::ir::BlockValue {
                fragment: 0,
                value: loop_predicate,
            }),
            taken: crate::ir::test_cfg_block(ids[3]),
            fallthrough: crate::ir::test_cfg_block(ids[4]),
        };
        function.insert_block(loop_block);

        let mut exit = crate::ir::BasicBlock::new(ids[4], 0x1040);
        exit.terminator = Terminator::Return { target: None };
        function.insert_block(exit);

        assert!(matches!(
            function.cfg_effect_summary(EffectSummaryConfig::raw(&[])),
            Err(CfgEffectSummaryError::IncompleteFunction)
        ));
        function.mark_complete().unwrap();

        let summary = function
            .cfg_effect_summary(EffectSummaryConfig::raw(&[]))
            .unwrap();
        assert_eq!(summary.entry(), ids[0]);
        assert_eq!(summary.blocks().len(), 5);
        assert_eq!(summary.edges().len(), 7);
        assert_eq!(
            summary
                .block(ids[2])
                .unwrap()
                .effects()
                .unwrap()
                .memory_effects()
                .count(),
            1
        );
        assert_eq!(
            summary.block(ids[2]).unwrap().exceptional_edges(),
            &[ExceptionalEdge::unresolved(fault_site, ids[4])]
        );
        assert!(summary.edges().iter().any(|edge| {
            edge.from == ids[2]
                && edge.to == ids[4]
                && matches!(
                    edge.kind,
                    CfgSummaryEdgeKind::Exceptional {
                        site,
                        priority: ExceptionPriority(0),
                        kind: None,
                    } if site == fault_site
                )
        }));

        let loop_summary = summary
            .loops()
            .iter()
            .find(|region| region.members == [ids[3]])
            .expect("self-loop is an explicit cyclic region");
        assert_eq!(loop_summary.entries.len(), 2);
        assert_eq!(loop_summary.exits.len(), 1);
        assert!(summary
            .joins()
            .iter()
            .any(|join| join.block == ids[3] && join.incoming.len() == 3));
        assert!(summary
            .joins()
            .iter()
            .any(|join| join.block == ids[4] && join.incoming.len() == 2));
    }

    #[test]
    fn cfg_summary_rejects_open_world_indirect_topology() {
        let mut emitter = RtlEmitter::new();
        let target = emitter.imm(0x5000, 64);
        let mut block = crate::ir::BasicBlock::new(BlockId(0), 0x4000);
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

        assert!(matches!(
            function.cfg_effect_summary(EffectSummaryConfig::raw(&[])),
            Err(CfgEffectSummaryError::OpenWorldIndirectTarget(BlockId(0)))
        ));
    }
}
