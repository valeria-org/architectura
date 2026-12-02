use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{
    PcDerivedConstantOrigin, ProgramCounterBase, ResourceLimits, SemanticProgramIdentity,
    SemanticSite, SemanticSiteError,
};

use crate::ir::{BlockId, BundleMemberId};

/// Stable, graph-local identity of one immutable provenance node.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct OriginId(pub u32);

/// Explicit availability for provenance supplied by decoders or consumers.
///
/// `Unknown` means the producer did not say. `None` means it explicitly stated
/// that the field does not apply. Neither is replaced with an inferred value.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub enum OriginOptional<T> {
    #[default]
    Unknown,
    None,
    Known(T),
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ArchitectureIdentity {
    Numeric(u16),
    Named(String),
    NumericNamed { id: u16, name: String },
    Opaque(Vec<u8>),
}

/// Canonical identity of one validated typed decoder context.
pub type DecodeContextIdentity = architectura_core::decoder::DecodeContextFingerprint;

/// Generic typed or opaque identity used by execution/occurrence/epoch fields.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ExternalOriginIdentity {
    Typed { kind: String, value: Vec<u8> },
    Opaque(Vec<u8>),
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub enum ObservationCompleteness {
    #[default]
    Unknown,
    Complete,
    Partial {
        reason: OriginOptional<String>,
    },
}

/// Lift-instance provenance for one decoded instruction.
///
/// The intentionally explicit tri-state fields distinguish information that
/// was unavailable from information known not to apply. Consumers may enrich
/// this before emission; the generic driver currently supplies architecture,
/// CPU-mode context, address, exact decoded bytes, and decoder mnemonic.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct InstructionOrigin {
    pub architecture: OriginOptional<ArchitectureIdentity>,
    pub decode_context: OriginOptional<DecodeContextIdentity>,
    pub address: OriginOptional<u64>,
    pub exact_bytes: OriginOptional<Vec<u8>>,
    pub mnemonic: OriginOptional<String>,
    pub semantic_program: OriginOptional<SemanticProgramIdentity>,
    pub execution: OriginOptional<ExternalOriginIdentity>,
    pub trace: OriginOptional<ExternalOriginIdentity>,
    pub occurrence: OriginOptional<ExternalOriginIdentity>,
    pub code_snapshot: OriginOptional<ExternalOriginIdentity>,
    pub code_epoch: OriginOptional<ExternalOriginIdentity>,
    pub observed_bytes: OriginOptional<Vec<u8>>,
    pub observation_completeness: ObservationCompleteness,
}

/// Consumer-supplied provenance fields applied atomically to an instruction
/// seed. The outer `Option` distinguishes "leave unchanged" from an explicit
/// provenance [`OriginOptional`] state.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct OriginSupplement {
    architecture: Option<OriginOptional<ArchitectureIdentity>>,
    decode_context: Option<OriginOptional<DecodeContextIdentity>>,
    execution: Option<OriginOptional<ExternalOriginIdentity>>,
    trace: Option<OriginOptional<ExternalOriginIdentity>>,
    occurrence: Option<OriginOptional<ExternalOriginIdentity>>,
    code_snapshot: Option<OriginOptional<ExternalOriginIdentity>>,
    code_epoch: Option<OriginOptional<ExternalOriginIdentity>>,
    observed_bytes: Option<OriginOptional<Vec<u8>>>,
    observation_completeness: Option<ObservationCompleteness>,
}

impl OriginSupplement {
    pub fn with_architecture(mut self, value: OriginOptional<ArchitectureIdentity>) -> Self {
        self.architecture = Some(value);
        self
    }

    pub fn with_decode_context(mut self, value: OriginOptional<DecodeContextIdentity>) -> Self {
        self.decode_context = Some(value);
        self
    }

    pub fn with_execution(mut self, value: OriginOptional<ExternalOriginIdentity>) -> Self {
        self.execution = Some(value);
        self
    }

    pub fn with_trace(mut self, value: OriginOptional<ExternalOriginIdentity>) -> Self {
        self.trace = Some(value);
        self
    }

    pub fn with_occurrence(mut self, value: OriginOptional<ExternalOriginIdentity>) -> Self {
        self.occurrence = Some(value);
        self
    }

    pub fn with_code_snapshot(mut self, value: OriginOptional<ExternalOriginIdentity>) -> Self {
        self.code_snapshot = Some(value);
        self
    }

    pub fn with_code_epoch(mut self, value: OriginOptional<ExternalOriginIdentity>) -> Self {
        self.code_epoch = Some(value);
        self
    }

    pub fn with_observed_bytes(mut self, value: OriginOptional<Vec<u8>>) -> Self {
        self.observed_bytes = Some(value);
        self
    }

    pub fn with_observation_completeness(mut self, value: ObservationCompleteness) -> Self {
        self.observation_completeness = Some(value);
        self
    }

    pub(crate) fn apply_to(&self, origin: &mut InstructionOrigin) -> Result<(), OriginGraphError> {
        fn supplement_identity<T: Clone + PartialEq>(
            field: &'static str,
            current: &mut OriginOptional<T>,
            incoming: &Option<OriginOptional<T>>,
        ) -> Result<(), OriginGraphError> {
            let Some(incoming) = incoming else {
                return Ok(());
            };
            if matches!(current, OriginOptional::Known(_)) && &*current != incoming {
                return Err(OriginGraphError::OriginSupplementConflict { field });
            }
            *current = incoming.clone();
            Ok(())
        }

        supplement_identity("architecture", &mut origin.architecture, &self.architecture)?;
        supplement_identity(
            "decode_context",
            &mut origin.decode_context,
            &self.decode_context,
        )?;
        supplement_identity("execution", &mut origin.execution, &self.execution)?;
        supplement_identity("trace", &mut origin.trace, &self.trace)?;
        supplement_identity("occurrence", &mut origin.occurrence, &self.occurrence)?;
        supplement_identity(
            "code_snapshot",
            &mut origin.code_snapshot,
            &self.code_snapshot,
        )?;
        supplement_identity("code_epoch", &mut origin.code_epoch, &self.code_epoch)?;
        supplement_identity(
            "observed_bytes",
            &mut origin.observed_bytes,
            &self.observed_bytes,
        )?;
        if let Some(value) = &self.observation_completeness {
            if !matches!(
                origin.observation_completeness,
                ObservationCompleteness::Unknown
            ) && &origin.observation_completeness != value
            {
                return Err(OriginGraphError::OriginSupplementConflict {
                    field: "observation_completeness",
                });
            }
            origin.observation_completeness = value.clone();
        }
        Ok(())
    }
}

/// Driver discovery site for one decoded instruction. `discovery_block` is the
/// scheduled block identity, not an address-derived surrogate, so context
/// clones at an identical PC remain distinct within this function. The block
/// number is graph-local and may change with discovery configuration;
/// persistent providers should prefer `discovery_context` when the caller's
/// [`crate::ir::DiscoveryState`] supplies that explicit stable identity. It is
/// never synthesized from `Debug` output.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OriginSupplementSite {
    discovery_block: BlockId,
    instruction_index: u32,
    discovery_context: OriginOptional<ExternalOriginIdentity>,
    placement: OriginSupplementPlacement,
}

impl OriginSupplementSite {
    pub fn ordinary(
        discovery_block: BlockId,
        discovery_context: OriginOptional<ExternalOriginIdentity>,
    ) -> Self {
        Self {
            discovery_block,
            instruction_index: 0,
            discovery_context,
            placement: OriginSupplementPlacement::Ordinary,
        }
    }

    pub fn delay_slot(
        discovery_block: BlockId,
        head_address: u64,
        index: u8,
        discovery_context: OriginOptional<ExternalOriginIdentity>,
    ) -> Self {
        Self {
            discovery_block,
            instruction_index: u32::from(index).saturating_add(1),
            discovery_context,
            placement: OriginSupplementPlacement::DelaySlot {
                head_address,
                index,
            },
        }
    }

    pub const fn discovery_block(&self) -> BlockId {
        self.discovery_block
    }

    pub const fn instruction_index(&self) -> u32 {
        self.instruction_index
    }

    pub const fn discovery_context(&self) -> &OriginOptional<ExternalOriginIdentity> {
        &self.discovery_context
    }

    pub const fn placement(&self) -> OriginSupplementPlacement {
        self.placement
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum OriginSupplementPlacement {
    Ordinary,
    DelaySlot { head_address: u64, index: u8 },
}

/// Read-only seed presented to a consumer provenance provider. A standalone
/// emitter has no discovery site and therefore returns `None`; reachable
/// lifting always supplies the explicit site above.
#[derive(Clone, Copy, Debug)]
pub struct OriginSupplementRequest<'a> {
    instruction: &'a InstructionOrigin,
    site: Option<&'a OriginSupplementSite>,
}

impl<'a> OriginSupplementRequest<'a> {
    pub(crate) const fn new(
        instruction: &'a InstructionOrigin,
        site: Option<&'a OriginSupplementSite>,
    ) -> Self {
        Self { instruction, site }
    }

    pub const fn instruction(self) -> &'a InstructionOrigin {
        self.instruction
    }

    pub const fn site(self) -> Option<&'a OriginSupplementSite> {
        self.site
    }
}

/// Consumer hook for execution/trace/snapshot provenance unavailable to a
/// decoder. It does not infer phase or control observations.
pub trait OriginSupplementProvider {
    type Error;

    fn supplement(
        &self,
        request: OriginSupplementRequest<'_>,
    ) -> Result<OriginSupplement, Self::Error>;
}

#[derive(Debug)]
#[non_exhaustive]
pub enum OriginSupplementApplyError<E> {
    Provider(E),
    InvalidOrigin(OriginGraphError),
}

impl<E: fmt::Display> fmt::Display for OriginSupplementApplyError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Provider(error) => {
                write!(formatter, "origin supplement provider failed: {error}")
            }
            Self::InvalidOrigin(error) => write!(formatter, "invalid origin supplement: {error}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for OriginSupplementApplyError<E> {}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum OriginTruncationReason {
    NodeLimit,
    ParentLimit,
    MergeFanInLimit,
    DepthLimit,
    PayloadLimit,
    EmptyMerge,
}

/// Immutable provenance node. Parents always have lower IDs, making the
/// storage order a deterministic topological serialization order.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum OriginNodeKind {
    Instruction(Box<InstructionOrigin>),
    /// Exact authored semantic-program site for a raw RTL event. Its parent is
    /// the instruction seed; later bundle membership remains a distinct node.
    SemanticSite {
        site: SemanticSite,
    },
    BundleMember {
        member: BundleMemberId,
    },
    Derived {
        operation: String,
    },
    Transform {
        name: String,
    },
    Merge,
    Truncated {
        reason: OriginTruncationReason,
        /// Lower bound when collection stopped at the configured fan-in cap.
        omitted_parents: u64,
    },
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct OriginNode {
    pub kind: OriginNodeKind,
    pub parents: Vec<OriginId>,
}

/// Finite resource policy for one origin DAG.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct OriginLimits {
    pub max_nodes: usize,
    pub max_parents_per_node: usize,
    pub max_merge_fan_in: usize,
    pub max_depth: usize,
    pub max_payload_bytes: usize,
}

impl OriginLimits {
    pub const STANDARD: Self = Self {
        max_nodes: 4_096,
        max_parents_per_node: 32,
        max_merge_fan_in: 32,
        max_depth: 64,
        max_payload_bytes: 64 * 1024,
    };

    pub const fn validate(self) -> Result<(), OriginGraphError> {
        if self.max_nodes == 0
            || self.max_nodes > u32::MAX as usize
            || self.max_parents_per_node > self.max_nodes
            || self.max_merge_fan_in > self.max_nodes
            || self.max_depth > self.max_nodes
        {
            Err(OriginGraphError::InvalidLimits)
        } else {
            Ok(())
        }
    }
}

impl Default for OriginLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum OriginGraphError {
    InvalidLimits,
    InvalidOrigin(OriginId),
    InvalidParent {
        child: OriginId,
        parent: OriginId,
    },
    InvalidNodeShape(OriginId),
    DuplicateInterningEntry(OriginId),
    InterningIndexMismatch(OriginId),
    LimitInvariant(OriginId),
    ArchitectureDecodeContextMismatch {
        architecture: u16,
        decode_context: u16,
    },
    InvalidSemanticSite(SemanticSiteError),
    InvalidSemanticProgramIdentity(SemanticSiteError),
    SemanticSiteParentNotInstruction {
        parent: OriginId,
    },
    SemanticProgramMismatch,
    PcDerivedBaseMismatch {
        declared: u64,
        expected: u64,
    },
    InvalidExternalIdentity,
    InvalidArchitectureIdentity,
    InstructionPayloadLimit {
        limit: usize,
        actual: usize,
    },
    OriginSupplementConflict {
        field: &'static str,
    },
}

impl fmt::Display for OriginGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for OriginGraphError {}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OriginGraph {
    limits: OriginLimits,
    nodes: Vec<OriginNode>,
    depths: Vec<usize>,
    interned: BTreeMap<OriginNode, OriginId>,
    node_limit_origin: OriginId,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct FunctionValueSite {
    pub block: crate::ir::BlockId,
    pub fragment: usize,
    pub value: crate::ir::ValueId,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FragmentValueMapping {
    pub old: crate::ir::ValueId,
    pub new: Option<crate::ir::ValueId>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FragmentEventMapping {
    pub old: crate::ir::EventId,
    pub new: Option<crate::ir::EventId>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FragmentOriginMapping {
    pub old_event: crate::ir::EventId,
    pub old_origin: OriginId,
    pub new_event: Option<crate::ir::EventId>,
    pub new_origin: Option<OriginId>,
}

#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct FragmentTransformMappings {
    pub values: Vec<FragmentValueMapping>,
    pub events: Vec<FragmentEventMapping>,
    pub origins: Vec<FragmentOriginMapping>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FunctionValueMapping {
    pub old: FunctionValueSite,
    pub new: Option<FunctionValueSite>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FunctionEventMapping {
    pub old: crate::ir::EventSite,
    pub new: Option<crate::ir::EventSite>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FunctionOriginMapping {
    pub old_event: crate::ir::EventSite,
    pub old_origin: OriginId,
    pub new_event: Option<crate::ir::EventSite>,
    pub new_origin: Option<OriginId>,
}

/// A removable pure node deleted from the input state of one function pass.
/// The payload is captured before that pass mutates the function, so it remains
/// available even when an earlier pass created the node during the same
/// fixed-point pipeline.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FunctionDeletedPureMapping {
    pub source_event: crate::ir::EventSite,
    pub source_values: Vec<FunctionValueSite>,
}

/// A whole-function pass that produced one chronological mapping stage.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum FunctionTransformPass {
    ExpressionForward,
    /// Effect-aware directed integer simplification from `archsem-simplify`.
    DirectedSimplify,
    RegisterSccp,
    ConstantControlFlow,
    RegisterDce,
}

/// Mappings produced by exactly one pass invocation.
///
/// `ordinal` is global within the containing optimization run. `iteration`
/// identifies the fixed-point iteration. Keeping this boundary avoids treating
/// a site reused by a later pass as though all category-grouped mappings were
/// produced simultaneously.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FunctionTransformStage {
    pub iteration: usize,
    pub ordinal: usize,
    pub pass: FunctionTransformPass,
    pub values: Vec<FunctionValueMapping>,
    pub events: Vec<FunctionEventMapping>,
    pub origins: Vec<FunctionOriginMapping>,
    pub deleted_pure: Vec<FunctionDeletedPureMapping>,
}

/// Mappings produced by one or more function passes.
///
/// The flat vectors remain convenient compatibility views. `stages` is the
/// authoritative chronological representation for a multi-pass pipeline.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct FunctionTransformMappings {
    pub values: Vec<FunctionValueMapping>,
    pub events: Vec<FunctionEventMapping>,
    pub origins: Vec<FunctionOriginMapping>,
    pub stages: Vec<FunctionTransformStage>,
}

impl FunctionTransformMappings {
    pub fn append_stage(
        &mut self,
        iteration: usize,
        ordinal: usize,
        pass: FunctionTransformPass,
        deleted_pure: Vec<FunctionDeletedPureMapping>,
        mut later: Self,
    ) {
        self.stages.push(FunctionTransformStage {
            iteration,
            ordinal,
            pass,
            values: later.values.clone(),
            events: later.events.clone(),
            origins: later.origins.clone(),
            deleted_pure,
        });
        self.values.append(&mut later.values);
        self.events.append(&mut later.events);
        self.origins.append(&mut later.origins);
    }
}

#[derive(Clone)]
pub(crate) struct FunctionMappingSnapshot {
    events: Vec<(crate::ir::EventSite, OriginId)>,
    values: Vec<FunctionValueSite>,
}

impl FunctionMappingSnapshot {
    pub(crate) fn capture(function: &crate::ir::Function) -> Self {
        let mut events = Vec::new();
        let mut values = Vec::new();
        for (&block, item) in &function.blocks {
            for (fragment_index, fragment) in item.fragments.iter().enumerate() {
                for event in fragment.events() {
                    let site = crate::ir::EventSite {
                        block,
                        fragment: fragment_index,
                        event: event.identity.id,
                    };
                    events.push((site, event.origin));
                    if let crate::ir::EventOperation::Node(node) = event.operation {
                        values.extend(node.outputs().into_iter().map(|value| FunctionValueSite {
                            block,
                            fragment: fragment_index,
                            value,
                        }));
                    }
                }
            }
        }
        Self { events, values }
    }

    pub(crate) fn finish(
        self,
        function: &crate::ir::Function,
        event_remaps: &BTreeMap<crate::ir::EventSite, Option<crate::ir::EventSite>>,
        value_remaps: &BTreeMap<FunctionValueSite, Option<FunctionValueSite>>,
    ) -> FunctionTransformMappings {
        let mut report = FunctionTransformMappings::default();
        for (old, old_origin) in self.events {
            let new = event_remaps
                .get(&old)
                .copied()
                .unwrap_or_else(|| function.resolve_event(old).is_some().then_some(old));
            let new_origin = new.and_then(|site| {
                function
                    .resolve_event_origin(site)
                    .map(|(_, origin)| origin)
            });
            report.events.push(FunctionEventMapping { old, new });
            report.origins.push(FunctionOriginMapping {
                old_event: old,
                old_origin,
                new_event: new,
                new_origin,
            });
        }
        for old in self.values {
            let new = value_remaps
                .get(&old)
                .copied()
                .unwrap_or_else(|| value_exists(function, old).then_some(old));
            report.values.push(FunctionValueMapping { old, new });
        }
        report
    }
}

fn value_exists(function: &crate::ir::Function, site: FunctionValueSite) -> bool {
    function
        .blocks
        .get(&site.block)
        .and_then(|block| block.fragments.get(site.fragment))
        .is_some_and(|fragment| {
            fragment
                .nodes
                .iter()
                .any(|node| node.outputs().contains(&site.value))
        })
}

impl Default for OriginGraph {
    fn default() -> Self {
        Self::with_limits(OriginLimits::STANDARD).expect("standard origin limits are valid")
    }
}

impl OriginGraph {
    pub fn with_limits(limits: OriginLimits) -> Result<Self, OriginGraphError> {
        limits.validate()?;
        let bootstrap = OriginNode {
            kind: OriginNodeKind::Truncated {
                reason: OriginTruncationReason::NodeLimit,
                omitted_parents: 0,
            },
            parents: Vec::new(),
        };
        Ok(Self {
            limits,
            nodes: vec![bootstrap.clone()],
            depths: vec![0],
            interned: BTreeMap::from([(bootstrap, OriginId(0))]),
            node_limit_origin: OriginId(0),
        })
    }

    pub const fn limits(&self) -> OriginLimits {
        self.limits
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn node(&self, id: OriginId) -> Option<&OriginNode> {
        self.nodes.get(id.0 as usize)
    }

    /// Resolve one unambiguous authored semantic site through transform,
    /// bundle-member, and merge ancestry. A merge of distinct sites, or of a
    /// known site with unknown/truncated ancestry, is deliberately `None`;
    /// provenance consumers must not invent one phase or choose one parent.
    pub fn semantic_site(
        &self,
        origin: OriginId,
    ) -> Result<Option<&SemanticSite>, OriginGraphError> {
        self.require_origin(origin)?;
        #[derive(Clone, Copy)]
        enum Resolution<'a> {
            Unknown,
            Known(&'a SemanticSite),
            Ambiguous,
        }
        fn combine<'a>(left: Resolution<'a>, right: Resolution<'a>) -> Resolution<'a> {
            match (left, right) {
                (Resolution::Ambiguous, _) | (_, Resolution::Ambiguous) => Resolution::Ambiguous,
                (Resolution::Unknown, Resolution::Unknown) => Resolution::Unknown,
                (Resolution::Known(left), Resolution::Known(right)) if left == right => {
                    Resolution::Known(left)
                }
                (Resolution::Known(_), Resolution::Known(_))
                | (Resolution::Unknown, Resolution::Known(_))
                | (Resolution::Known(_), Resolution::Unknown) => Resolution::Ambiguous,
            }
        }
        fn resolve<'a>(
            graph: &'a OriginGraph,
            origin: OriginId,
            memo: &mut BTreeMap<OriginId, Resolution<'a>>,
        ) -> Result<Resolution<'a>, OriginGraphError> {
            if let Some(resolution) = memo.get(&origin) {
                return Ok(*resolution);
            }
            let node = graph
                .node(origin)
                .ok_or(OriginGraphError::InvalidOrigin(origin))?;
            let resolution = match &node.kind {
                OriginNodeKind::SemanticSite { site } => Resolution::Known(site),
                OriginNodeKind::Instruction(_) | OriginNodeKind::Truncated { .. } => {
                    Resolution::Unknown
                }
                OriginNodeKind::BundleMember { .. }
                | OriginNodeKind::Derived { .. }
                | OriginNodeKind::Transform { .. }
                | OriginNodeKind::Merge => {
                    let mut resolution = Resolution::Unknown;
                    let mut first = true;
                    for parent in &node.parents {
                        let parent = resolve(graph, *parent, memo)?;
                        resolution = if first {
                            first = false;
                            parent
                        } else {
                            combine(resolution, parent)
                        };
                    }
                    resolution
                }
            };
            memo.insert(origin, resolution);
            Ok(resolution)
        }

        let resolution = resolve(self, origin, &mut BTreeMap::new())?;
        Ok(match resolution {
            Resolution::Known(site) => Some(site),
            Resolution::Unknown | Resolution::Ambiguous => None,
        })
    }

    /// Resolve the one instruction seed an origin descends from, through
    /// semantic-site, transform, bundle-member, derived, and merge ancestry.
    /// This is how a replay sink recovers an event's instruction address
    /// (`InstructionOrigin::address`) from the origins declared through
    /// `declare_fragment_origins`; the semantic-program identity of the same
    /// event is [`Self::semantic_site`]. A merge of distinct seeds, or of a
    /// seed with truncated ancestry, is deliberately `None`: a consumer must
    /// not attribute a value to one of several instructions.
    pub fn instruction_origin(
        &self,
        origin: OriginId,
    ) -> Result<Option<&InstructionOrigin>, OriginGraphError> {
        self.require_origin(origin)?;
        #[derive(Clone, Copy)]
        enum Resolution<'a> {
            Unknown,
            Known(&'a InstructionOrigin),
            Ambiguous,
        }
        fn combine<'a>(left: Resolution<'a>, right: Resolution<'a>) -> Resolution<'a> {
            match (left, right) {
                (Resolution::Ambiguous, _) | (_, Resolution::Ambiguous) => Resolution::Ambiguous,
                (Resolution::Unknown, Resolution::Unknown) => Resolution::Unknown,
                (Resolution::Known(left), Resolution::Known(right)) if left == right => {
                    Resolution::Known(left)
                }
                (Resolution::Known(_), Resolution::Known(_))
                | (Resolution::Unknown, Resolution::Known(_))
                | (Resolution::Known(_), Resolution::Unknown) => Resolution::Ambiguous,
            }
        }
        fn resolve<'a>(
            graph: &'a OriginGraph,
            origin: OriginId,
            memo: &mut BTreeMap<OriginId, Resolution<'a>>,
        ) -> Result<Resolution<'a>, OriginGraphError> {
            if let Some(resolution) = memo.get(&origin) {
                return Ok(*resolution);
            }
            let node = graph
                .node(origin)
                .ok_or(OriginGraphError::InvalidOrigin(origin))?;
            let resolution = match &node.kind {
                OriginNodeKind::Instruction(instruction) => Resolution::Known(instruction),
                OriginNodeKind::Truncated { .. } => Resolution::Unknown,
                OriginNodeKind::SemanticSite { .. }
                | OriginNodeKind::BundleMember { .. }
                | OriginNodeKind::Derived { .. }
                | OriginNodeKind::Transform { .. }
                | OriginNodeKind::Merge => {
                    let mut resolution = Resolution::Unknown;
                    let mut first = true;
                    for parent in &node.parents {
                        let parent = resolve(graph, *parent, memo)?;
                        resolution = if first {
                            first = false;
                            parent
                        } else {
                            combine(resolution, parent)
                        };
                    }
                    resolution
                }
            };
            memo.insert(origin, resolution);
            Ok(resolution)
        }

        let resolution = resolve(self, origin, &mut BTreeMap::new())?;
        Ok(match resolution {
            Resolution::Known(instruction) => Some(instruction),
            Resolution::Unknown | Resolution::Ambiguous => None,
        })
    }

    /// Whether `origin` retains the named ordered-bundle member anywhere in
    /// its ancestry. Transform and merge nodes therefore keep compound phase
    /// identity across stable-ID-preserving rewrites.
    pub fn has_bundle_member(
        &self,
        origin: OriginId,
        member: BundleMemberId,
    ) -> Result<bool, OriginGraphError> {
        self.require_origin(origin)?;
        let mut pending = vec![origin];
        let mut visited = BTreeSet::new();
        while let Some(current) = pending.pop() {
            if !visited.insert(current) {
                continue;
            }
            let node = self
                .node(current)
                .ok_or(OriginGraphError::InvalidOrigin(current))?;
            if matches!(node.kind, OriginNodeKind::BundleMember { member: found } if found == member)
            {
                return Ok(true);
            }
            pending.extend(node.parents.iter().copied());
        }
        Ok(false)
    }

    /// Deterministic ID/topological order suitable for a serializer.
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = (OriginId, &OriginNode)> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(index, node)| (OriginId(index as u32), node))
    }

    pub fn intern_instruction(
        &mut self,
        instruction: InstructionOrigin,
    ) -> Result<OriginId, OriginGraphError> {
        validate_instruction_origin(&instruction)?;
        self.intern_node(
            OriginNodeKind::Instruction(Box::new(instruction)),
            Vec::new(),
        )
    }

    /// Validate that an instruction seed can be retained exactly rather than
    /// represented by an explicit truncation node.
    pub fn validate_instruction_exact(
        &self,
        instruction: &InstructionOrigin,
    ) -> Result<(), OriginGraphError> {
        validate_instruction_origin(instruction)?;
        let actual = instruction_payload_bytes(instruction);
        if actual > self.limits.max_payload_bytes {
            return Err(OriginGraphError::InstructionPayloadLimit {
                limit: self.limits.max_payload_bytes,
                actual,
            });
        }
        Ok(())
    }

    pub fn intern_semantic_site(
        &mut self,
        site: SemanticSite,
        instruction: OriginId,
    ) -> Result<OriginId, OriginGraphError> {
        site.validate_with_limits(&ResourceLimits::STANDARD)
            .map_err(OriginGraphError::InvalidSemanticSite)?;
        let Some(OriginNode {
            kind: OriginNodeKind::Instruction(seed),
            ..
        }) = self.node(instruction)
        else {
            return Err(OriginGraphError::SemanticSiteParentNotInstruction {
                parent: instruction,
            });
        };
        if let OriginOptional::Known(program) = &seed.semantic_program
            && program != site.program()
        {
            return Err(OriginGraphError::SemanticProgramMismatch);
        }
        validate_pc_derived_base(&site, seed)?;
        self.intern_node(OriginNodeKind::SemanticSite { site }, vec![instruction])
    }

    pub fn intern_bundle_member(
        &mut self,
        member: BundleMemberId,
        parent: OriginId,
    ) -> Result<OriginId, OriginGraphError> {
        self.intern_node(OriginNodeKind::BundleMember { member }, vec![parent])
    }

    pub fn intern_derived(
        &mut self,
        operation: impl Into<String>,
        parents: impl IntoIterator<Item = OriginId>,
    ) -> Result<OriginId, OriginGraphError> {
        let (parents, truncated) = bounded_parents(parents, self.limits.max_parents_per_node);
        if truncated {
            return self.intern_truncated(OriginTruncationReason::ParentLimit, parents, 1);
        }
        self.intern_node(
            OriginNodeKind::Derived {
                operation: operation.into(),
            },
            parents,
        )
    }

    pub fn intern_transform(
        &mut self,
        name: impl Into<String>,
        parents: impl IntoIterator<Item = OriginId>,
    ) -> Result<OriginId, OriginGraphError> {
        let (parents, truncated) = bounded_parents(parents, self.limits.max_parents_per_node);
        if truncated {
            return self.intern_truncated(OriginTruncationReason::ParentLimit, parents, 1);
        }
        self.intern_node(OriginNodeKind::Transform { name: name.into() }, parents)
    }

    pub fn intern_merge(
        &mut self,
        parents: impl IntoIterator<Item = OriginId>,
    ) -> Result<OriginId, OriginGraphError> {
        let cap = self
            .limits
            .max_merge_fan_in
            .min(self.limits.max_parents_per_node);
        let (mut parents, truncated) = bounded_parents(parents, cap);
        if truncated {
            return self.intern_truncated(OriginTruncationReason::MergeFanInLimit, parents, 1);
        }
        parents.sort_unstable();
        parents.dedup();
        match parents.as_slice() {
            [] => self.intern_truncated(OriginTruncationReason::EmptyMerge, Vec::new(), 0),
            [only] => {
                self.require_origin(*only)?;
                Ok(*only)
            }
            _ if parents.len() > self.limits.max_merge_fan_in => {
                let keep = self
                    .limits
                    .max_merge_fan_in
                    .min(self.limits.max_parents_per_node);
                let omitted = parents.len().saturating_sub(keep) as u64;
                parents.truncate(keep);
                self.intern_truncated(OriginTruncationReason::MergeFanInLimit, parents, omitted)
            }
            _ => self.intern_node(OriginNodeKind::Merge, parents),
        }
    }

    /// Import one origin and its ancestry from another graph. IDs are interned
    /// in this graph and may therefore differ; repeated structure deduplicates.
    pub fn import_origin(
        &mut self,
        source: &OriginGraph,
        origin: OriginId,
    ) -> Result<OriginId, OriginGraphError> {
        source.require_origin(origin)?;
        let mut needed = BTreeSet::new();
        let mut work = vec![origin];
        while let Some(current) = work.pop() {
            if !needed.insert(current) {
                continue;
            }
            let node = source
                .node(current)
                .ok_or(OriginGraphError::InvalidOrigin(current))?;
            work.extend(node.parents.iter().copied());
        }
        let mut mapped = BTreeMap::new();
        for (source_id, node) in source.nodes().filter(|(id, _)| needed.contains(id)) {
            let parents = node
                .parents
                .iter()
                .map(|parent| {
                    mapped
                        .get(parent)
                        .copied()
                        .ok_or(OriginGraphError::InvalidParent {
                            child: source_id,
                            parent: *parent,
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let imported = self.intern_node(node.kind.clone(), parents)?;
            mapped.insert(source_id, imported);
        }
        mapped
            .get(&origin)
            .copied()
            .ok_or(OriginGraphError::InvalidOrigin(origin))
    }

    pub fn validate(&self) -> Result<(), OriginGraphError> {
        self.limits.validate()?;
        if self.nodes.is_empty()
            || self.nodes.len() != self.depths.len()
            || self.nodes.len() > self.limits.max_nodes
        {
            return Err(OriginGraphError::InvalidLimits);
        }
        // A node maps to its own index in `interned` only if no earlier node
        // equals it, so while every lookup matches no duplicate exists and
        // nothing is copied. From the first mismatch on, track earlier nodes
        // by reference to report the first duplicate exactly.
        let mut interning_matches = self.interned.len() == self.nodes.len();
        let mut earlier: Option<BTreeSet<&OriginNode>> = None;
        for (index, node) in self.nodes.iter().enumerate() {
            let id = OriginId(index as u32);
            if interning_matches && self.interned.get(node) != Some(&id) {
                interning_matches = false;
            }
            if !interning_matches {
                let seen = earlier.get_or_insert_with(|| self.nodes[..index].iter().collect());
                if !seen.insert(node) {
                    return Err(OriginGraphError::DuplicateInterningEntry(id));
                }
            }
            self.validate_shape(id, node)?;
            if node.parents.len() > self.limits.max_parents_per_node
                || matches!(node.kind, OriginNodeKind::Merge)
                    && node.parents.len() > self.limits.max_merge_fan_in
                || payload_bytes(&node.kind) > self.limits.max_payload_bytes
                || self.depths[index] > self.limits.max_depth
            {
                return Err(OriginGraphError::LimitInvariant(id));
            }
            let expected_depth = node
                .parents
                .iter()
                .map(|parent| self.depths[parent.0 as usize].saturating_add(1))
                .max()
                .unwrap_or(0);
            if self.depths[index] != expected_depth {
                return Err(OriginGraphError::LimitInvariant(id));
            }
        }
        if !interning_matches {
            return Err(OriginGraphError::InterningIndexMismatch(
                self.node_limit_origin,
            ));
        }
        Ok(())
    }

    fn intern_node(
        &mut self,
        kind: OriginNodeKind,
        mut parents: Vec<OriginId>,
    ) -> Result<OriginId, OriginGraphError> {
        for &parent in &parents {
            self.require_origin(parent)?;
        }
        parents.sort_unstable();
        parents.dedup();
        if parents.len() > self.limits.max_parents_per_node {
            let omitted = parents.len() - self.limits.max_parents_per_node;
            parents.truncate(self.limits.max_parents_per_node);
            return self.intern_truncated(
                OriginTruncationReason::ParentLimit,
                parents,
                omitted as u64,
            );
        }
        if payload_bytes(&kind) > self.limits.max_payload_bytes {
            return self.intern_truncated(OriginTruncationReason::PayloadLimit, parents, 0);
        }
        let depth = parents
            .iter()
            .map(|parent| self.depths[parent.0 as usize].saturating_add(1))
            .max()
            .unwrap_or(0);
        if depth > self.limits.max_depth {
            return self.intern_truncated(OriginTruncationReason::DepthLimit, parents, 0);
        }
        let candidate = OriginNode { kind, parents };
        self.validate_shape(OriginId(self.nodes.len() as u32), &candidate)?;
        if let Some(&existing) = self.interned.get(&candidate) {
            return Ok(existing);
        }
        if self.nodes.len() >= self.limits.max_nodes {
            return Ok(self.node_limit_origin);
        }
        let id = OriginId(self.nodes.len() as u32);
        self.nodes.push(candidate.clone());
        self.depths.push(depth);
        self.interned.insert(candidate, id);
        Ok(id)
    }

    fn intern_truncated(
        &mut self,
        reason: OriginTruncationReason,
        parents: Vec<OriginId>,
        omitted_parents: u64,
    ) -> Result<OriginId, OriginGraphError> {
        if self.nodes.len() >= self.limits.max_nodes {
            return Ok(self.node_limit_origin);
        }
        // Parent and depth limits may themselves preclude retaining ancestry;
        // the truncation node remains explicit even when its parents cannot be.
        let keep = self.limits.max_parents_per_node.min(parents.len());
        let additionally_omitted = parents.len().saturating_sub(keep) as u64;
        let mut parents = parents;
        parents.truncate(keep);
        let mut omitted_parents = omitted_parents.saturating_add(additionally_omitted);
        let max_parent_depth = parents
            .iter()
            .map(|parent| self.depths[parent.0 as usize].saturating_add(1))
            .max()
            .unwrap_or(0);
        if max_parent_depth > self.limits.max_depth {
            omitted_parents = omitted_parents.saturating_add(parents.len() as u64);
            parents.clear();
        }
        self.intern_node_unchecked_limits(
            OriginNodeKind::Truncated {
                reason,
                omitted_parents,
            },
            parents,
        )
    }

    fn intern_node_unchecked_limits(
        &mut self,
        kind: OriginNodeKind,
        parents: Vec<OriginId>,
    ) -> Result<OriginId, OriginGraphError> {
        for &parent in &parents {
            self.require_origin(parent)?;
        }
        let candidate = OriginNode { kind, parents };
        if let Some(&existing) = self.interned.get(&candidate) {
            return Ok(existing);
        }
        if self.nodes.len() >= self.limits.max_nodes {
            return Ok(self.node_limit_origin);
        }
        let depth = candidate
            .parents
            .iter()
            .map(|parent| self.depths[parent.0 as usize].saturating_add(1))
            .max()
            .unwrap_or(0);
        let id = OriginId(self.nodes.len() as u32);
        self.nodes.push(candidate.clone());
        self.depths.push(depth);
        self.interned.insert(candidate, id);
        Ok(id)
    }

    fn require_origin(&self, origin: OriginId) -> Result<(), OriginGraphError> {
        if self.node(origin).is_some() {
            Ok(())
        } else {
            Err(OriginGraphError::InvalidOrigin(origin))
        }
    }

    fn validate_shape(&self, child: OriginId, node: &OriginNode) -> Result<(), OriginGraphError> {
        for &parent in &node.parents {
            if parent.0 >= child.0 {
                return Err(OriginGraphError::InvalidParent { child, parent });
            }
        }
        if let OriginNodeKind::SemanticSite { site } = &node.kind {
            site.validate_with_limits(&ResourceLimits::STANDARD)
                .map_err(OriginGraphError::InvalidSemanticSite)?;
            if let Some(OriginNode {
                kind: OriginNodeKind::Instruction(seed),
                ..
            }) = node.parents.first().and_then(|parent| self.node(*parent))
            {
                if let OriginOptional::Known(program) = &seed.semantic_program
                    && program != site.program()
                {
                    return Err(OriginGraphError::SemanticProgramMismatch);
                }
                validate_pc_derived_base(site, seed)?;
            }
        }
        let valid = match node.kind {
            OriginNodeKind::Instruction(_) => node.parents.is_empty(),
            OriginNodeKind::SemanticSite { .. } => {
                node.parents.len() == 1
                    && matches!(
                        self.node(node.parents[0]).map(|parent| &parent.kind),
                        Some(OriginNodeKind::Instruction(_))
                    )
            }
            OriginNodeKind::BundleMember { .. }
            | OriginNodeKind::Derived { .. }
            | OriginNodeKind::Transform { .. } => !node.parents.is_empty(),
            OriginNodeKind::Merge => node.parents.len() >= 2,
            OriginNodeKind::Truncated { .. } => true,
        };
        if valid {
            Ok(())
        } else {
            Err(OriginGraphError::InvalidNodeShape(child))
        }
    }
}

fn validate_pc_derived_base(
    site: &SemanticSite,
    instruction: &InstructionOrigin,
) -> Result<(), OriginGraphError> {
    let Some(PcDerivedConstantOrigin::Relocatable {
        base, base_value, ..
    }) = site.pc_derived_constant()
    else {
        return Ok(());
    };
    let expected = match base {
        ProgramCounterBase::InstructionAddress => match &instruction.address {
            OriginOptional::Known(address) => Some(*address),
            OriginOptional::Unknown | OriginOptional::None => None,
        },
        ProgramCounterBase::NextInstructionAddress => {
            match (&instruction.address, &instruction.exact_bytes) {
                (OriginOptional::Known(address), OriginOptional::Known(bytes)) => {
                    Some(address.wrapping_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX)))
                }
                _ => None,
            }
        }
        _ => None,
    };
    if expected.is_some_and(|expected| expected != base_value) {
        Err(OriginGraphError::PcDerivedBaseMismatch {
            declared: base_value,
            expected: expected.expect("checked Some"),
        })
    } else {
        Ok(())
    }
}

fn validate_instruction_origin(instruction: &InstructionOrigin) -> Result<(), OriginGraphError> {
    if let OriginOptional::Known(identity) = &instruction.architecture {
        let valid = match identity {
            ArchitectureIdentity::Numeric(_) | ArchitectureIdentity::Opaque(_) => true,
            ArchitectureIdentity::Named(name) | ArchitectureIdentity::NumericNamed { name, .. } => {
                !name.is_empty()
            }
        };
        if !valid {
            return Err(OriginGraphError::InvalidArchitectureIdentity);
        }
    }
    if let OriginOptional::Known(program) = &instruction.semantic_program {
        program
            .validate_with_limits(&ResourceLimits::STANDARD)
            .map_err(OriginGraphError::InvalidSemanticProgramIdentity)?;
    }
    for identity in [
        &instruction.execution,
        &instruction.trace,
        &instruction.occurrence,
        &instruction.code_snapshot,
        &instruction.code_epoch,
    ] {
        if let OriginOptional::Known(ExternalOriginIdentity::Typed { kind, .. }) = identity
            && kind.is_empty()
        {
            return Err(OriginGraphError::InvalidExternalIdentity);
        }
    }
    let OriginOptional::Known(decode_context) = &instruction.decode_context else {
        return Ok(());
    };
    let OriginOptional::Known(architecture) = &instruction.architecture else {
        return Ok(());
    };
    let numeric = match architecture {
        ArchitectureIdentity::Numeric(id) | ArchitectureIdentity::NumericNamed { id, .. } => {
            Some(*id)
        }
        ArchitectureIdentity::Named(_) | ArchitectureIdentity::Opaque(_) => None,
    };
    if let Some(architecture) = numeric {
        let decode_context = decode_context.architecture().0;
        if architecture != decode_context {
            return Err(OriginGraphError::ArchitectureDecodeContextMismatch {
                architecture,
                decode_context,
            });
        }
    }
    Ok(())
}

fn bounded_parents(
    parents: impl IntoIterator<Item = OriginId>,
    limit: usize,
) -> (Vec<OriginId>, bool) {
    let mut kept = Vec::with_capacity(limit.min(32));
    for parent in parents {
        if kept.len() == limit {
            return (kept, true);
        }
        kept.push(parent);
    }
    (kept, false)
}

fn payload_bytes(kind: &OriginNodeKind) -> usize {
    match kind {
        OriginNodeKind::Instruction(instruction) => instruction_payload_bytes(instruction),
        OriginNodeKind::SemanticSite { site } => {
            site.program().name().len()
                + 4
                + site.path().len().saturating_mul(5)
                + usize::from(site.operand().is_some()).saturating_mul(2)
                + usize::from(site.lane().is_some()).saturating_mul(4)
                + usize::from(site.pc_derived_constant().is_some()).saturating_mul(17)
        }
        OriginNodeKind::Derived { operation } => operation.len(),
        OriginNodeKind::Transform { name } => name.len(),
        OriginNodeKind::BundleMember { .. }
        | OriginNodeKind::Merge
        | OriginNodeKind::Truncated { .. } => 0,
    }
}

fn instruction_payload_bytes(instruction: &InstructionOrigin) -> usize {
    fn optional_bytes<T>(value: &OriginOptional<T>, known: impl FnOnce(&T) -> usize) -> usize {
        match value {
            OriginOptional::Known(value) => known(value),
            OriginOptional::Unknown | OriginOptional::None => 0,
        }
    }
    fn identity_bytes(value: &ExternalOriginIdentity) -> usize {
        match value {
            ExternalOriginIdentity::Typed { kind, value } => kind.len() + value.len(),
            ExternalOriginIdentity::Opaque(value) => value.len(),
        }
    }

    optional_bytes(&instruction.architecture, |identity| match identity {
        ArchitectureIdentity::Numeric(_) => 2,
        ArchitectureIdentity::Named(name) => name.len(),
        ArchitectureIdentity::NumericNamed { name, .. } => 2 + name.len(),
        ArchitectureIdentity::Opaque(value) => value.len(),
    }) + optional_bytes(&instruction.decode_context, |context| {
        9 + context.enabled_features().as_slice().len() * 2
            + context.architecture_state().kind().len()
            + context.architecture_state().value().len()
    }) + optional_bytes(&instruction.address, |_| 8)
        + optional_bytes(&instruction.exact_bytes, Vec::len)
        + optional_bytes(&instruction.mnemonic, String::len)
        + optional_bytes(&instruction.semantic_program, |program| {
            program.name().len() + 4
        })
        + optional_bytes(&instruction.execution, identity_bytes)
        + optional_bytes(&instruction.trace, identity_bytes)
        + optional_bytes(&instruction.occurrence, identity_bytes)
        + optional_bytes(&instruction.code_snapshot, identity_bytes)
        + optional_bytes(&instruction.code_epoch, identity_bytes)
        + optional_bytes(&instruction.observed_bytes, Vec::len)
        + match &instruction.observation_completeness {
            ObservationCompleteness::Partial { reason } => optional_bytes(reason, String::len),
            ObservationCompleteness::Unknown | ObservationCompleteness::Complete => 0,
        }
}

#[cfg(all(test, feature = "x86", feature = "record"))]
mod tests {
    use architectura_core::{
        BinOp, ControlEffect, DecodeContext, EnabledFeatures, IrEmitter, NoDecodeState,
        RegisterDesc, ResourceLimits, Target,
    };

    use super::*;
    use crate::ir::{
        BasicBlock, BlockId, BlockValue, EventId, EventSite, Function, NodeId, OptimizeConfig,
        RtlEmitter, Terminator, ValidationError,
    };

    fn instruction(bytes: &[u8], epoch: &[u8]) -> InstructionOrigin {
        InstructionOrigin {
            address: OriginOptional::Known(0x1000),
            exact_bytes: OriginOptional::Known(bytes.to_vec()),
            code_epoch: OriginOptional::Known(ExternalOriginIdentity::Opaque(epoch.to_vec())),
            ..InstructionOrigin::default()
        }
    }

    #[test]
    fn same_address_with_different_bytes_or_epochs_is_distinct() {
        let mut graph = OriginGraph::default();
        let first = graph
            .intern_instruction(instruction(&[0x90], b"one"))
            .unwrap();
        let same = graph
            .intern_instruction(instruction(&[0x90], b"one"))
            .unwrap();
        let bytes = graph
            .intern_instruction(instruction(&[0xcc], b"one"))
            .unwrap();
        let epoch = graph
            .intern_instruction(instruction(&[0x90], b"two"))
            .unwrap();
        let observed = graph
            .intern_instruction(InstructionOrigin {
                observed_bytes: OriginOptional::Known(vec![0x91]),
                ..instruction(&[0x90], b"one")
            })
            .unwrap();
        let snapshot = graph
            .intern_instruction(InstructionOrigin {
                code_snapshot: OriginOptional::Known(ExternalOriginIdentity::Opaque(
                    b"snapshot".to_vec(),
                )),
                ..instruction(&[0x90], b"one")
            })
            .unwrap();
        assert_eq!(first, same);
        assert_ne!(first, bytes);
        assert_ne!(first, epoch);
        assert_ne!(first, observed);
        assert_ne!(first, snapshot);
        graph.validate().unwrap();
    }

    #[test]
    fn events_resolve_their_instruction_address_and_program_identity() {
        let limits = ResourceLimits::STANDARD;
        let program = architectura_core::SemanticProgramIdentityRef::try_new(
            "ir.provenance.instruction",
            architectura_core::SemanticProgramRevision::new(2),
            &limits,
        )
        .unwrap();
        let path = [architectura_core::SemanticPathElement::Op(0)];
        let site = architectura_core::SemanticSiteRef::try_new(program, &path, None, None, &limits)
            .unwrap();

        let mut emitter = RtlEmitter::new();
        emitter.set_instruction_origin(InstructionOrigin {
            address: OriginOptional::Known(0x4010),
            mnemonic: OriginOptional::Known("add".to_owned()),
            ..InstructionOrigin::default()
        });
        emitter.set_semantic_site(Some(site));
        let value = emitter.imm(1, 64);
        emitter.set_semantic_site(None);
        let wide = emitter.zext(value, 128);
        let _ = wide;
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        // What a `FunctionReplaySink::declare_fragment_origins` receives: the
        // fragment's graph and its event -> origin map. Both events resolve to
        // the instruction address; only the sited one names a program.
        let events = fragment.current_event_origins();
        let graph = fragment.origin_graph();
        for (event, origin) in &events {
            let instruction = graph.instruction_origin(*origin).unwrap().unwrap();
            assert_eq!(
                instruction.address,
                OriginOptional::Known(0x4010),
                "{event:?}"
            );
        }
        let sited = graph
            .semantic_site(fragment.event_origin(NodeId(0)).unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(sited.program().name(), "ir.provenance.instruction");
        assert!(graph
            .semantic_site(fragment.event_origin(NodeId(1)).unwrap())
            .unwrap()
            .is_none());

        // A transform keeps the attribution.
        fragment.transform_event_origin(NodeId(0), "test-transform");
        let graph = fragment.origin_graph();
        assert_eq!(
            graph
                .instruction_origin(fragment.event_origin(NodeId(0)).unwrap())
                .unwrap()
                .unwrap()
                .address,
            OriginOptional::Known(0x4010)
        );

        // Distinct seeds merged, or a seed merged with truncated ancestry,
        // attribute to no single instruction.
        let mut graph = OriginGraph::default();
        let first = graph
            .intern_instruction(InstructionOrigin {
                address: OriginOptional::Known(0x10),
                ..InstructionOrigin::default()
            })
            .unwrap();
        let second = graph
            .intern_instruction(InstructionOrigin {
                address: OriginOptional::Known(0x20),
                ..InstructionOrigin::default()
            })
            .unwrap();
        let same = graph.intern_transform("same", [first]).unwrap();
        let joined_same = graph.intern_merge([first, same]).unwrap();
        assert_eq!(
            graph
                .instruction_origin(joined_same)
                .unwrap()
                .unwrap()
                .address,
            OriginOptional::Known(0x10)
        );
        let joined = graph.intern_merge([first, second]).unwrap();
        assert!(graph.instruction_origin(joined).unwrap().is_none());
        let truncated = graph
            .intern_truncated(OriginTruncationReason::ParentLimit, Vec::new(), 1)
            .unwrap();
        let partly_unknown = graph.intern_merge([first, truncated]).unwrap();
        assert!(graph.instruction_origin(partly_unknown).unwrap().is_none());
        assert!(graph.instruction_origin(truncated).unwrap().is_none());
        assert!(matches!(
            graph.instruction_origin(OriginId(99)),
            Err(OriginGraphError::InvalidOrigin(OriginId(99)))
        ));
    }

    #[test]
    fn rtl_events_and_terminal_retain_structured_semantic_site_ancestry() {
        let limits = ResourceLimits::STANDARD;
        let program = architectura_core::SemanticProgramIdentityRef::try_new(
            "ir.provenance",
            architectura_core::SemanticProgramRevision::new(4),
            &limits,
        )
        .unwrap();
        let value_path = [architectura_core::SemanticPathElement::Op(0)];
        let terminal_path = [architectura_core::SemanticPathElement::Op(1)];
        let value_site = architectura_core::SemanticSiteRef::try_new(
            program,
            &value_path,
            Some(architectura_core::SemanticOperandSite::new(
                0,
                architectura_core::SemanticOperandRole::Read,
            )),
            None,
            &limits,
        )
        .unwrap();
        let terminal_site = architectura_core::SemanticSiteRef::try_new(
            program,
            &terminal_path,
            None,
            None,
            &limits,
        )
        .unwrap();

        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_site(Some(value_site));
        let _ = emitter.imm(7, 8);
        emitter.set_semantic_site(None);
        let _ = emitter.imm(9, 8);
        emitter.set_terminal_semantic_site(Some(terminal_site));
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let value_origin = fragment.event_origin(NodeId(0)).unwrap();
        let retained = fragment
            .origin_graph()
            .semantic_site(value_origin)
            .unwrap()
            .unwrap();
        assert_eq!(retained.program().name(), "ir.provenance");
        assert_eq!(retained.program().revision().get(), 4);
        assert_eq!(retained.path(), value_path);
        assert_eq!(
            retained.operand().unwrap().role(),
            architectura_core::SemanticOperandRole::Read
        );
        assert!(fragment
            .origin_graph()
            .semantic_site(fragment.event_origin(NodeId(1)).unwrap())
            .unwrap()
            .is_none());
        assert_eq!(
            fragment
                .origin_graph()
                .semantic_site(fragment.event_origin(EventId::TERMINAL).unwrap())
                .unwrap()
                .unwrap()
                .path(),
            terminal_path
        );

        fragment.transform_event_origin(NodeId(0), "test-transform");
        assert_eq!(
            fragment
                .origin_graph()
                .semantic_site(fragment.event_origin(NodeId(0)).unwrap())
                .unwrap()
                .unwrap()
                .path(),
            value_path
        );
        fragment.validate().unwrap();

        let mut invalid_parent = OriginGraph::default();
        let instruction = invalid_parent
            .intern_instruction(InstructionOrigin::default())
            .unwrap();
        let transform = invalid_parent
            .intern_transform("not-an-instruction-seed", [instruction])
            .unwrap();
        assert!(matches!(
            invalid_parent.intern_semantic_site(value_site.to_owned(), transform),
            Err(OriginGraphError::SemanticSiteParentNotInstruction { parent })
                if parent == transform
        ));
        let first_site = invalid_parent
            .intern_semantic_site(value_site.to_owned(), instruction)
            .unwrap();
        let other_path = [architectura_core::SemanticPathElement::Op(2)];
        let other_site =
            architectura_core::SemanticSiteRef::try_new(program, &other_path, None, None, &limits)
                .unwrap();
        let second_site = invalid_parent
            .intern_semantic_site(other_site.to_owned(), instruction)
            .unwrap();
        let merged = invalid_parent
            .intern_merge([first_site, second_site])
            .unwrap();
        assert!(invalid_parent.semantic_site(merged).unwrap().is_none());
        let partly_unknown = invalid_parent
            .intern_merge([first_site, instruction])
            .unwrap();
        assert!(invalid_parent
            .semantic_site(partly_unknown)
            .unwrap()
            .is_none());

        let other_program = architectura_core::SemanticProgramIdentityRef::try_new(
            "ir.other",
            architectura_core::SemanticProgramRevision::DEFAULT,
            &limits,
        )
        .unwrap();
        let mut mismatched = OriginGraph::default();
        let mismatched_seed = mismatched
            .intern_instruction(InstructionOrigin {
                semantic_program: OriginOptional::Known(other_program.to_owned()),
                ..InstructionOrigin::default()
            })
            .unwrap();
        assert!(matches!(
            mismatched.intern_semantic_site(value_site.to_owned(), mismatched_seed),
            Err(OriginGraphError::SemanticProgramMismatch)
        ));
    }

    #[test]
    fn consumer_origin_supplement_is_validated_before_commit() {
        struct Provider;
        impl OriginSupplementProvider for Provider {
            type Error = std::convert::Infallible;

            fn supplement(
                &self,
                request: OriginSupplementRequest<'_>,
            ) -> Result<OriginSupplement, Self::Error> {
                assert_eq!(
                    request.instruction().address,
                    OriginOptional::Known(0x401000)
                );
                Ok(OriginSupplement::default()
                    .with_execution(OriginOptional::Known(ExternalOriginIdentity::Typed {
                        kind: "execution-id".into(),
                        value: b"exec-1".to_vec(),
                    }))
                    .with_trace(OriginOptional::Known(ExternalOriginIdentity::Typed {
                        kind: "trace-id".into(),
                        value: b"trace-2".to_vec(),
                    }))
                    .with_occurrence(OriginOptional::Known(ExternalOriginIdentity::Opaque(
                        b"occurrence-3".to_vec(),
                    )))
                    .with_code_snapshot(OriginOptional::Known(ExternalOriginIdentity::Opaque(
                        b"snapshot-4".to_vec(),
                    )))
                    .with_code_epoch(OriginOptional::Known(ExternalOriginIdentity::Opaque(
                        b"epoch-5".to_vec(),
                    )))
                    .with_observed_bytes(OriginOptional::Known(vec![0x90]))
                    .with_observation_completeness(ObservationCompleteness::Complete))
            }
        }

        let mut emitter = RtlEmitter::new();
        emitter
            .try_set_instruction_origin(InstructionOrigin {
                address: OriginOptional::Known(0x401000),
                ..InstructionOrigin::default()
            })
            .unwrap();
        emitter.supplement_instruction_origin(&Provider).unwrap();
        let enriched = emitter.instruction_origin().clone();
        assert!(matches!(enriched.execution, OriginOptional::Known(_)));
        assert!(matches!(enriched.trace, OriginOptional::Known(_)));
        assert!(matches!(enriched.occurrence, OriginOptional::Known(_)));
        assert!(matches!(enriched.code_snapshot, OriginOptional::Known(_)));
        assert!(matches!(enriched.code_epoch, OriginOptional::Known(_)));
        assert_eq!(enriched.observed_bytes, OriginOptional::Known(vec![0x90]));
        assert_eq!(
            enriched.observation_completeness,
            ObservationCompleteness::Complete
        );

        let invalid = OriginSupplement::default().with_trace(OriginOptional::Known(
            ExternalOriginIdentity::Typed {
                kind: String::new(),
                value: vec![1],
            },
        ));
        let mut rejected = RtlEmitter::new();
        rejected
            .try_set_instruction_origin(InstructionOrigin {
                address: OriginOptional::Known(0x401000),
                ..InstructionOrigin::default()
            })
            .unwrap();
        let before_rejection = rejected.instruction_origin().clone();
        assert!(matches!(
            rejected.apply_origin_supplement(&invalid),
            Err(OriginGraphError::InvalidExternalIdentity)
        ));
        assert_eq!(rejected.instruction_origin(), &before_rejection);
        assert_eq!(emitter.instruction_origin(), &enriched);

        emitter
            .apply_origin_supplement(
                &OriginSupplement::default()
                    .with_architecture(OriginOptional::Known(ArchitectureIdentity::Numeric(1))),
            )
            .unwrap();
        let architecture_seeded = emitter.instruction_origin().clone();
        assert!(matches!(
            emitter.apply_origin_supplement(
                &OriginSupplement::default()
                    .with_architecture(OriginOptional::Known(ArchitectureIdentity::Numeric(2)),)
            ),
            Err(OriginGraphError::OriginSupplementConflict {
                field: "architecture"
            })
        ));
        assert_eq!(emitter.instruction_origin(), &architecture_seeded);

        let mut bounded = RtlEmitter::new();
        bounded
            .set_origin_limits(OriginLimits {
                max_payload_bytes: 4,
                ..OriginLimits::STANDARD
            })
            .unwrap();
        let bounded_seed = bounded.instruction_origin().clone();
        assert!(matches!(
            bounded.apply_origin_supplement(
                &OriginSupplement::default().with_observed_bytes(OriginOptional::Known(vec![0; 5]))
            ),
            Err(OriginGraphError::InstructionPayloadLimit {
                limit: 4,
                actual: 5
            })
        ));
        assert_eq!(bounded.instruction_origin(), &bounded_seed);
    }

    #[test]
    fn instruction_architecture_must_match_decode_context_before_interning() {
        let context = DecodeContext::for_manifest(
            &crate::x86::X86_MANIFEST,
            crate::x86::LONG64,
            EnabledFeatures::empty(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
        .fingerprint(&crate::x86::X86_MANIFEST, &ResourceLimits::STANDARD)
        .unwrap();
        let architecture = crate::x86::X86_MANIFEST.id.0 ^ 1;
        let decode_context = crate::x86::X86_MANIFEST.id.0;
        let mut graph = OriginGraph::default();
        let before = graph.len();

        assert_eq!(
            graph.intern_instruction(InstructionOrigin {
                architecture: OriginOptional::Known(ArchitectureIdentity::Numeric(architecture)),
                decode_context: OriginOptional::Known(context),
                ..InstructionOrigin::default()
            }),
            Err(OriginGraphError::ArchitectureDecodeContextMismatch {
                architecture,
                decode_context,
            })
        );
        assert_eq!(graph.len(), before);
    }

    #[test]
    fn merge_is_deduplicated_and_deterministically_parent_sorted() {
        let mut graph = OriginGraph::default();
        let a = graph.intern_instruction(instruction(&[1], b"a")).unwrap();
        let b = graph.intern_instruction(instruction(&[2], b"b")).unwrap();
        let merged = graph.intern_merge([b, a, b]).unwrap();
        assert_eq!(graph.node(merged).unwrap().parents, vec![a, b]);
        assert!(matches!(
            graph.node(merged).unwrap().kind,
            OriginNodeKind::Merge
        ));
        graph.validate().unwrap();
    }

    #[test]
    fn every_limit_materializes_truncation() {
        let mut graph = OriginGraph::with_limits(OriginLimits {
            max_nodes: 4,
            max_parents_per_node: 1,
            max_merge_fan_in: 1,
            max_depth: 1,
            max_payload_bytes: 16,
        })
        .unwrap();
        let a = graph
            .intern_instruction(InstructionOrigin::default())
            .unwrap();
        let oversized = graph
            .intern_instruction(InstructionOrigin {
                mnemonic: OriginOptional::Known("x".repeat(100)),
                ..InstructionOrigin::default()
            })
            .unwrap();
        assert!(matches!(
            graph.node(oversized).unwrap().kind,
            OriginNodeKind::Truncated {
                reason: OriginTruncationReason::PayloadLimit,
                ..
            }
        ));
        let deep = graph.intern_transform("one", [a]).unwrap();
        let truncated = graph.intern_transform("two", [deep]).unwrap();
        assert!(matches!(
            graph.node(truncated).unwrap().kind,
            OriginNodeKind::Truncated { .. }
        ));
        let merged = graph.intern_merge([a, deep]).unwrap();
        assert!(matches!(
            graph.node(merged).unwrap().kind,
            OriginNodeKind::Truncated { .. }
        ));
        graph.validate().unwrap();
    }

    #[test]
    fn node_parent_and_merge_bounds_each_produce_a_truncated_node() {
        let mut nodes = OriginGraph::with_limits(OriginLimits {
            max_nodes: 2,
            max_parents_per_node: 2,
            max_merge_fan_in: 2,
            max_depth: 2,
            ..OriginLimits::STANDARD
        })
        .unwrap();
        let base = nodes
            .intern_instruction(InstructionOrigin::default())
            .unwrap();
        let exhausted = nodes.intern_transform("overflow", [base]).unwrap();
        assert!(matches!(
            nodes.node(exhausted).unwrap().kind,
            OriginNodeKind::Truncated {
                reason: OriginTruncationReason::NodeLimit,
                ..
            }
        ));

        let mut parents = OriginGraph::with_limits(OriginLimits {
            max_parents_per_node: 1,
            ..OriginLimits::STANDARD
        })
        .unwrap();
        let a = parents.intern_instruction(instruction(&[1], b"a")).unwrap();
        let b = parents.intern_instruction(instruction(&[2], b"b")).unwrap();
        let bounded = parents.intern_derived("many", [a, b]).unwrap();
        assert!(matches!(
            parents.node(bounded).unwrap().kind,
            OriginNodeKind::Truncated {
                reason: OriginTruncationReason::ParentLimit,
                omitted_parents: 1,
            }
        ));

        let mut merge = OriginGraph::with_limits(OriginLimits {
            max_merge_fan_in: 1,
            ..OriginLimits::STANDARD
        })
        .unwrap();
        let a = merge.intern_instruction(instruction(&[1], b"a")).unwrap();
        let b = merge.intern_instruction(instruction(&[2], b"b")).unwrap();
        let bounded = merge.intern_merge([a, b]).unwrap();
        assert!(matches!(
            merge.node(bounded).unwrap().kind,
            OriginNodeKind::Truncated {
                reason: OriginTruncationReason::MergeFanInLimit,
                omitted_parents: 1,
            }
        ));
        nodes.validate().unwrap();
        parents.validate().unwrap();
        merge.validate().unwrap();
    }

    #[test]
    fn fragment_optimization_and_replay_preserve_explicit_origin_mappings() {
        let instruction = instruction(&[0x01, 0xd8], b"epoch");
        let mut emitter = RtlEmitter::new();
        emitter.set_instruction_origin(instruction);
        let one = emitter.imm(1, 64);
        let two = emitter.imm(2, 64);
        let sum = emitter.binop(BinOp::Add, one, two, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::Jump {
            target: Target::indirect(sum),
        });
        let sum_event = NodeId(2);
        let before = fragment.event_origin(sum_event).unwrap();

        let stats = fragment.optimize(OptimizeConfig::default()).unwrap();
        let after = fragment.event_origin(sum_event).unwrap();
        assert_ne!(before, after);
        assert!(matches!(
            fragment.origin_graph().node(after).unwrap().kind,
            OriginNodeKind::Transform { ref name } if name == "constant-fold"
        ));
        assert!(stats.mappings.origins.iter().any(|mapping| {
            mapping.old_event == sum_event
                && mapping.old_origin == before
                && mapping.new_event == Some(sum_event)
                && mapping.new_origin == Some(after)
        }));
        assert!(stats
            .mappings
            .events
            .iter()
            .any(|mapping| mapping.old == NodeId(0) && mapping.new.is_none()));

        let mut sink = crate::record::ActionRecorder::new();
        let replayed = fragment.replay_with_values(&mut sink).unwrap();
        assert_eq!(replayed.event_origins(), &fragment.current_event_origins());
        assert_eq!(
            replayed
                .origin_graph()
                .nodes()
                .map(|(_, node)| node.clone())
                .collect::<Vec<_>>(),
            fragment
                .origin_graph()
                .nodes()
                .map(|(_, node)| node.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn fragment_validation_rejects_missing_or_invalid_event_origins() {
        let mut emitter = RtlEmitter::new();
        emitter.imm(1, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut missing = fragment.clone();
        missing.event_origins.remove(&EventId::TERMINAL);
        assert!(matches!(
            missing.validate(),
            Err(ValidationError::MissingEventOrigin(EventId::TERMINAL))
        ));

        let mut invalid = fragment;
        invalid.event_origins.insert(NodeId(0), OriginId(u32::MAX));
        assert!(matches!(
            invalid.validate(),
            Err(ValidationError::InvalidEventOrigin {
                event: NodeId(0),
                origin: OriginId(u32::MAX),
            })
        ));
    }

    #[test]
    fn graph_rejects_foreign_parent_ids_without_mutating() {
        let mut graph = OriginGraph::default();
        let before = graph.len();
        assert_eq!(
            graph.intern_transform("invalid", [OriginId(99)]),
            Err(OriginGraphError::InvalidOrigin(OriginId(99)))
        );
        assert_eq!(graph.len(), before);
        graph.validate().unwrap();
    }

    #[test]
    fn event_origin_derivation_retains_current_parent_and_is_transactional() {
        let mut emitter = RtlEmitter::new();
        emitter.imm(1, 8);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let event = NodeId(0);
        let before_origin = fragment.event_origin(event).unwrap();
        let before_len = fragment.origin_graph().len();

        assert!(matches!(
            fragment.derive_event_origin(event, "invalid-parent", &[OriginId(99)]),
            Err(ValidationError::InvalidOriginGraph(error))
                if *error == OriginGraphError::InvalidOrigin(OriginId(99))
        ));
        assert_eq!(fragment.event_origin(event), Some(before_origin));
        assert_eq!(fragment.origin_graph().len(), before_len);

        let derived = fragment
            .derive_event_origin(event, "external-rewrite", &[])
            .unwrap();
        let node = fragment.origin_graph().node(derived).unwrap();
        assert!(matches!(
            &node.kind,
            OriginNodeKind::Transform { name } if name == "external-rewrite"
        ));
        assert_eq!(node.parents, [before_origin]);
        fragment.validate().unwrap();
    }

    #[test]
    fn common_subexpression_elimination_materializes_merge_provenance() {
        let mut emitter = RtlEmitter::new();
        let input = emitter.reg(RegisterDesc::physical(0, 1, 64));
        let mask = emitter.imm(0x55, 64);
        let first = emitter.binop(BinOp::Xor, input, mask, 64);
        let second = emitter.binop(BinOp::Xor, input, mask, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::Jump {
            target: Target::indirect(second),
        });
        fragment.transform_event_origin(NodeId(3), "preexisting-distinction");

        let stats = fragment.optimize(OptimizeConfig::default()).unwrap();
        let representative = fragment.event_origin(NodeId(2)).unwrap();
        let transformed = fragment.origin_graph().node(representative).unwrap();
        assert!(matches!(
            transformed.kind,
            OriginNodeKind::Transform { ref name }
                if name == "eliminate-common-subexpression"
        ));
        let merge = transformed.parents[0];
        assert!(matches!(
            fragment.origin_graph().node(merge).unwrap().kind,
            OriginNodeKind::Merge
        ));
        assert!(stats
            .mappings
            .events
            .iter()
            .any(|mapping| { mapping.old == NodeId(3) && mapping.new == Some(NodeId(2)) }));
        assert!(stats
            .mappings
            .values
            .iter()
            .any(|mapping| mapping.old == second && mapping.new == Some(first)));
        fragment.validate().unwrap();
    }

    #[test]
    fn constant_cfg_simplification_reports_terminal_origin_rewrite() {
        let mut emitter = RtlEmitter::new();
        let condition = emitter.imm(0, 1);
        let fragment = emitter.finish_legacy(ControlEffect::Branch {
            cond: condition,
            taken: Target::direct(0x2000),
            fallthrough: 0x3000,
            delay_slots: 0,
            annul: architectura_core::AnnulRule::None,
        });
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut taken = BasicBlock::new(BlockId(1), 0x2000);
        taken.terminator = Terminator::Return { target: None };
        let mut fallthrough = BasicBlock::new(BlockId(2), 0x3000);
        fallthrough.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(taken);
        function.insert_block(fallthrough);
        function.mark_complete().unwrap();

        let site = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: EventId::TERMINAL,
        };
        let before = function.resolve_event(site).unwrap().origin;
        let stats = function.simplify_constant_control_flow().unwrap();
        let after = function.resolve_event(site).unwrap().origin;
        assert_ne!(before, after);
        assert!(matches!(
            function.resolve_event_origin(site).unwrap().0.node(after).unwrap().kind,
            OriginNodeKind::Transform { ref name } if name == "fold-constant-control-flow"
        ));
        assert!(stats.mappings.origins.iter().any(|mapping| {
            mapping.old_event == site
                && mapping.old_origin == before
                && mapping.new_event == Some(site)
                && mapping.new_origin == Some(after)
        }));
        assert_eq!(stats.blocks_removed, 1);
        function.validate().unwrap();
    }
}
