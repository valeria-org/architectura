use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::fmt;
use std::ops::Range;

use architectura_core::decoder::{DecodeArchitectureState, DecodeContext};
use architectura_core::{
    decode_checked_with_limits, materialize_decode_edge, AnnulRule, ArchManifest, ArchState,
    BinaryMode, ControlDestination, ControlGuard, ControlMaterializationError, ControlSchedule,
    ControlSuccessor, ControlTarget, ControlTransfer, ControlTransferInner, ControlTransferKind,
    CpuMode, DecodeContextTransition, DecodeTransitionIntent, DecodedInsn, Decoder,
    DelaySlotCommitPolicy, DelaySlotDisposition, ImageReader, InsnView,
    InstructionExecutionGroupId, InstructionExecutionRole, IrEmitter, LiftCtx, LiftError,
    LinkTiming, MaterializedDecodeEdge, NoState, RegisterDesc, ResourceKind, ResourceLimits,
    SegmentationModel, SemanticControl, SuccessorDecodeContext, UnresolvedControlReason,
};

use crate::ir::{
    ArchitectureIdentity, BasicBlock, BlockId, BlockValue, BundleLinkStateTiming, BundleMemberSite,
    CfgTarget, DecodeContextIdentity, ExternalOriginIdentity, FrontierKind, FrontierTarget,
    Function, FunctionError, IncompleteFrontier, IncompletenessLimits, IncompletenessReason,
    IncompletenessRecord, InstructionOrigin, LiftingContextIdentity, ObservationCompleteness,
    ObservationStatus, OrderedBundleId, OriginGraphError, OriginLimits, OriginOptional,
    OriginSupplementApplyError, OriginSupplementProvider, OriginSupplementSite, RtlEmitter,
    Terminator, ValueId,
};

/// Lift-time state that can participate in reachable-CFG block identity.
///
/// `Key` is the consumer-controlled context-sensitivity boundary. It must
/// include every piece of path-carried state that can change subsequent decode,
/// semantics, or control-flow results. Examples include an externally supplied
/// virtual-PC selector, code snapshot/epoch, or architecture window state. The
/// driver only compares and stores keys; it assigns no ABI, VM-dispatcher, or
/// recovery meaning to them.
pub trait DiscoveryState: ArchState + Clone {
    type Key: Clone + Ord + fmt::Debug;

    fn discovery_key(&self) -> Self::Key;

    /// Stable identity for consumer state retained in incompleteness records.
    /// The default is explicitly unknown; a `Debug` key is never serialized.
    fn discovery_context_identity(&self) -> OriginOptional<ExternalOriginIdentity> {
        OriginOptional::Unknown
    }

    /// Adjust path-carried state when a statically known edge changes mode.
    fn enter_mode(&mut self, _from: CpuMode, _to: CpuMode) {}

    /// Resolve a path-dependent mode edge. Returning `None` leaves discovery
    /// conservative and terminates with [`CfgLiftError::DynamicMode`].
    fn resolve_dynamic_mode(&self, _from: CpuMode, _at_va: u64) -> Option<CpuMode> {
        None
    }
}

impl DiscoveryState for NoState {
    type Key = ();

    fn discovery_key(&self) -> Self::Key {}
}

/// Adds a consumer-defined discovery key to an existing architecture state.
///
/// The architecture state remains the value exposed through
/// [`ArchState::as_any_mut`], so existing native handlers can downcast it without
/// knowing about the wrapper. The additional context participates only in CFG
/// block identity and can therefore model a VPC, code epoch, trace occurrence,
/// or another consumer context without contaminating the architecture state
/// definition. Changing the context is an explicit consumer action; archsem does
/// not infer unpacking phases or dispatcher state.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextualDiscoveryState<S, K> {
    inner: S,
    context: K,
    context_identity: OriginOptional<ExternalOriginIdentity>,
}

impl<S, K> ContextualDiscoveryState<S, K> {
    pub const fn new(inner: S, context: K) -> Self {
        Self {
            inner,
            context,
            context_identity: OriginOptional::Unknown,
        }
    }

    pub const fn with_context_identity(
        inner: S,
        context: K,
        identity: ExternalOriginIdentity,
    ) -> Self {
        Self {
            inner,
            context,
            context_identity: OriginOptional::Known(identity),
        }
    }

    pub const fn inner(&self) -> &S {
        &self.inner
    }

    pub const fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }

    pub const fn context(&self) -> &K {
        &self.context
    }

    pub const fn context_mut(&mut self) -> &mut K {
        &mut self.context
    }

    pub const fn context_identity(&self) -> &OriginOptional<ExternalOriginIdentity> {
        &self.context_identity
    }

    pub fn set_context_identity(&mut self, identity: OriginOptional<ExternalOriginIdentity>) {
        self.context_identity = identity;
    }

    pub fn into_parts(self) -> (S, K) {
        (self.inner, self.context)
    }
}

impl<S: DiscoveryState, K> ArchState for ContextualDiscoveryState<S, K> {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self.inner.as_any_mut()
    }

    fn post_instruction(&mut self) -> Option<architectura_core::PendingBranch> {
        self.inner.post_instruction()
    }
}

impl<S, K> DiscoveryState for ContextualDiscoveryState<S, K>
where
    S: DiscoveryState,
    K: Clone + Ord + fmt::Debug,
{
    type Key = (S::Key, K);

    fn discovery_key(&self) -> Self::Key {
        (self.inner.discovery_key(), self.context.clone())
    }

    fn discovery_context_identity(&self) -> OriginOptional<ExternalOriginIdentity> {
        match &self.context_identity {
            OriginOptional::Unknown => self.inner.discovery_context_identity(),
            identity => identity.clone(),
        }
    }

    fn enter_mode(&mut self, from: CpuMode, to: CpuMode) {
        self.inner.enter_mode(from, to);
    }

    fn resolve_dynamic_mode(&self, from: CpuMode, at_va: u64) -> Option<CpuMode> {
        self.inner.resolve_dynamic_mode(from, at_va)
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct DiscoveryContext<K, S> {
    pub address: u64,
    pub decode: DecodeContext<S>,
    pub state: K,
}

#[derive(Debug)]
#[non_exhaustive]
pub struct StatefulCfgLiftOutcome<K, S> {
    pub function: Function,
    pub stats: CfgLiftStats,
    /// Includes context-cloned synthetic blocks as well as decoded blocks.
    pub contexts: BTreeMap<BlockId, DiscoveryContext<K, S>>,
}

/// Resource and address-scope limits for reachable CFG discovery.
///
/// Instructions whose start address is outside `address_range` remain explicit
/// direct exits. They are not decoded as part of this function. Calls are always
/// intraprocedural exits; only their continuation is followed.
#[derive(Clone, Debug)]
pub struct CfgLiftConfig {
    pub address_range: Option<Range<u64>>,
    /// Further ranges decoding may enter when `address_range` is set (a
    /// function's out-of-line chunks). Ignored without `address_range`.
    pub extra_ranges: Vec<Range<u64>>,
    /// Addresses discovered as block entries in addition to the entry
    /// address, with the entry's decode context and state. They are for code
    /// no normal edge reaches: the handlers of a table-driven exception
    /// model (CIL, C++ EH), which only exceptional edges enter. Each becomes
    /// its own block in the same function; the consumer attaches the
    /// exceptional edges that reach it afterwards. An address outside
    /// `address_range` is skipped.
    pub additional_entries: Vec<u64>,
    pub max_instruction_bytes: usize,
    /// Shared finite policy for decoder input, typed decode state, explicit
    /// decoder transitions, and the decode identities retained in provenance.
    pub decode_limits: ResourceLimits,
    pub max_instructions: usize,
    pub max_blocks: usize,
    pub max_total_bytes: usize,
    pub max_switch_cases: usize,
    pub binary_mode: BinaryMode,
    pub origin_limits: OriginLimits,
    /// Segmentation model every instruction fragment the driver captures
    /// (root, delay slots, repeat body and latch) follows. Default
    /// [`SegmentationModel::Flat`].
    pub segmentation_model: SegmentationModel,
    pub incompleteness_limits: IncompletenessLimits,
}

impl Default for CfgLiftConfig {
    fn default() -> Self {
        Self {
            address_range: None,
            extra_ranges: Vec::new(),
            additional_entries: Vec::new(),
            // x86 is the widest built-in decoder. Fixed-width decoders simply
            // ignore the extra readable bytes supplied to them.
            max_instruction_bytes: 15,
            decode_limits: ResourceLimits::STANDARD,
            max_instructions: 100_000,
            max_blocks: 100_000,
            max_total_bytes: 16 * 1024 * 1024,
            max_switch_cases: 16_384,
            binary_mode: BinaryMode::Image,
            origin_limits: OriginLimits::STANDARD,
            segmentation_model: SegmentationModel::Flat,
            incompleteness_limits: IncompletenessLimits::STANDARD,
        }
    }
}

impl CfgLiftConfig {
    fn contains(&self, address: u64) -> bool {
        self.address_range.as_ref().is_none_or(|range| {
            range.contains(&address)
                || self
                    .extra_ranges
                    .iter()
                    .any(|extra| extra.contains(&address))
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct ControlDelay {
    condition: Option<ValueId>,
    slots: u8,
    annul: AnnulRule,
    link_state_timing: BundleLinkStateTiming,
    commit_policy: DelaySlotCommitPolicy,
}

fn control_delay(control: &SemanticControl<ValueId>) -> Result<Option<ControlDelay>, ()> {
    match control.inner() {
        ControlTransferInner::Edges(edges) if control.kind() == ControlTransferKind::Branch => {
            let [taken, not_taken] = edges.successors() else {
                return Err(());
            };
            let condition = match (taken.guard(), not_taken.guard()) {
                (ControlGuard::When(taken), ControlGuard::Unless(not_taken))
                    if taken == not_taken =>
                {
                    *taken
                }
                _ => return Err(()),
            };
            let (slots, annul, commit_policy) = match (taken.schedule(), not_taken.schedule()) {
                (ControlSchedule::InstructionBoundary, ControlSchedule::InstructionBoundary) => {
                    (0, AnnulRule::None, DelaySlotCommitPolicy::PerInstruction)
                }
                (
                    ControlSchedule::AfterDelaySlots {
                        count: taken_count,
                        disposition: taken_disposition,
                        commits: taken_commits,
                    },
                    ControlSchedule::AfterDelaySlots {
                        count: not_taken_count,
                        disposition: not_taken_disposition,
                        commits: not_taken_commits,
                    },
                ) if taken_count == not_taken_count && taken_commits == not_taken_commits => {
                    let annul = match (taken_disposition, not_taken_disposition) {
                        (DelaySlotDisposition::Execute, DelaySlotDisposition::Execute) => {
                            AnnulRule::None
                        }
                        (DelaySlotDisposition::Execute, DelaySlotDisposition::Annul) => {
                            AnnulRule::AnnulIfNotTaken
                        }
                        // The current ordered-bundle projection has no predicate-false
                        // member guard. Reject rather than reversing the branch or
                        // silently executing architecturally annulled effects.
                        (DelaySlotDisposition::Annul, DelaySlotDisposition::Execute)
                        | (DelaySlotDisposition::Annul, DelaySlotDisposition::Annul) => {
                            return Err(())
                        }
                    };
                    (taken_count.get(), annul, taken_commits)
                }
                _ => return Err(()),
            };
            Ok(Some(ControlDelay {
                condition: Some(condition),
                slots,
                annul,
                link_state_timing: BundleLinkStateTiming::NotApplicable,
                commit_policy,
            }))
        }
        ControlTransferInner::Call(call) => {
            let (slots, commit_policy) = match call.target().schedule() {
                ControlSchedule::InstructionBoundary => return Ok(None),
                ControlSchedule::AfterDelaySlots {
                    count,
                    disposition: DelaySlotDisposition::Execute,
                    commits,
                } => (count.get(), commits),
                ControlSchedule::AfterDelaySlots { .. } => return Err(()),
            };
            let link_state_timing = match call.link().timing() {
                LinkTiming::BeforeDelaySlots => BundleLinkStateTiming::BeforeMembers,
                LinkTiming::AfterDelaySlots => BundleLinkStateTiming::AfterMembers,
                LinkTiming::BeforeTransfer => return Err(()),
            };
            Ok(Some(ControlDelay {
                condition: None,
                slots,
                annul: AnnulRule::None,
                link_state_timing,
                commit_policy,
            }))
        }
        _ => Ok(None),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CfgLiftStats {
    pub instructions: usize,
    pub blocks: usize,
    pub bytes: usize,
}

#[derive(Debug)]
#[non_exhaustive]
pub struct CfgLiftOutcome {
    pub function: Function,
    pub stats: CfgLiftStats,
}

/// Intended use of the function retained by a failed CFG discovery.
///
/// A failure snapshot is deliberately not an incremental builder checkpoint:
/// decoder state, the worklist, and instruction-local emitter state are not
/// retained. A retry, including one with a wider address scope, must start a
/// fresh discovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CfgLiftSnapshotDisposition {
    DiagnosticOnly,
}

/// Lifecycle metadata for the function retained by [`CfgLiftFailure`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CfgLiftSnapshotMetadata {
    pub disposition: CfgLiftSnapshotDisposition,
    /// Address scope used by the failed discovery. `None` means unbounded.
    pub address_scope: Option<Range<u64>>,
}

impl CfgLiftSnapshotMetadata {
    fn diagnostic(config: &CfgLiftConfig) -> Self {
        Self {
            disposition: CfgLiftSnapshotDisposition::DiagnosticOnly,
            address_scope: config.address_range.clone(),
        }
    }

    /// Failure snapshots cannot be resumed in place.
    pub const fn is_resumable(&self) -> bool {
        false
    }
}

/// A failed discovery retains an incomplete, diagnostic-only function.
///
/// Missing scheduled successors are represented by empty `Unreachable`
/// frontier blocks when their discovery context is known, making ordinary
/// mid-discovery failures structurally inspectable. These blocks do not assert
/// architectural unreachability: [`Self::snapshot`] marks the whole function as
/// diagnostic-only, and unresolved incompleteness prevents `mark_complete`.
/// Start a fresh lift to retry with wider limits, mappings, or address scope.
#[non_exhaustive]
pub struct CfgLiftFailure<E, O = Infallible> {
    pub function: Function,
    pub stats: CfgLiftStats,
    pub error: Box<CfgLiftError<E, O>>,
    pub snapshot: Box<CfgLiftSnapshotMetadata>,
}

impl<E, O> CfgLiftFailure<E, O> {
    /// Failure snapshots omit the live discovery worklist and are never
    /// resumable, regardless of the error category.
    pub const fn is_resumable(&self) -> bool {
        self.snapshot.is_resumable()
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum CfgLiftError<E, O = Infallible> {
    InvalidConfig(&'static str),
    EntryOutsideScope {
        address: u64,
    },
    UnknownMode(CpuMode),
    Unreadable {
        address: u64,
    },
    DecodeFailed {
        address: u64,
        source: LiftError,
    },
    InvalidDecodedAddress {
        requested: u64,
        decoded: u64,
    },
    InvalidInstructionLength {
        address: u64,
        length: usize,
        available: usize,
    },
    NonAdvancingInstruction {
        address: u64,
        next: u64,
    },
    InstructionLimit {
        next_address: u64,
        limit: usize,
    },
    BlockLimit {
        target: u64,
        limit: usize,
    },
    ByteLimit {
        address: u64,
        limit: usize,
    },
    SwitchCaseLimit {
        address: u64,
        cases: usize,
        limit: usize,
    },
    Architecture {
        address: u64,
        source: E,
    },
    OriginProvider {
        address: u64,
        source: O,
    },
    OriginSupplement {
        address: u64,
        source: OriginGraphError,
    },
    /// A built-in semantic subprogram (for example a REP body or latch) was
    /// rejected by the core lift trust boundary. This remains distinct from
    /// [`Self::Architecture`], which is the caller-supplied architecture
    /// callback's own error type.
    Semantics {
        address: u64,
        source: LiftError,
    },
    DynamicMode {
        address: u64,
    },
    ControlContext {
        address: u64,
        source: ControlMaterializationError,
    },
    IncompleteControl {
        address: u64,
        reason: UnresolvedControlReason,
    },
    DelaySlots {
        address: u64,
        slots: u8,
        annul: AnnulRule,
    },
    Repeat {
        address: u64,
    },
    UnsupportedControl {
        address: u64,
    },
    Function(FunctionError),
}

impl<E: fmt::Debug, O: fmt::Debug> fmt::Display for CfgLiftError<E, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl<E: fmt::Debug + 'static, O: fmt::Debug + 'static> std::error::Error for CfgLiftError<E, O> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::DecodeFailed { source, .. } | Self::Semantics { source, .. } => Some(source),
            Self::ControlContext { source, .. } => Some(source),
            Self::OriginSupplement { source, .. } => Some(source),
            Self::Function(error) => Some(error),
            // `E`/`O` intentionally need not implement Error: lightweight
            // callbacks/providers may use enum or string diagnostics. Typed
            // values remain available by pattern matching their variants.
            _ => None,
        }
    }
}

impl<E: fmt::Debug, O: fmt::Debug> fmt::Display for CfgLiftFailure<E, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl<E: fmt::Debug, O: fmt::Debug> fmt::Debug for CfgLiftFailure<E, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CfgLiftFailure")
            .field("stats", &self.stats)
            .field("error", &self.error)
            .field("snapshot", &self.snapshot)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug)]
struct DriverFailureSite {
    address: u64,
    source_address: OriginOptional<u64>,
    context: LiftingContextIdentity,
    observation_status: ObservationStatus,
    observation_completeness: ObservationCompleteness,
    exact_bytes: OriginOptional<Vec<u8>>,
    observed_bytes: OriginOptional<Vec<u8>>,
    frontier_kind: FrontierKind,
}

impl DriverFailureSite {
    fn new(address: u64, discovery: OriginOptional<ExternalOriginIdentity>) -> Self {
        let context = LiftingContextIdentity {
            decode: OriginOptional::Unknown,
            discovery,
        };
        Self {
            address,
            source_address: OriginOptional::Unknown,
            context,
            observation_status: ObservationStatus::NotObserved,
            observation_completeness: ObservationCompleteness::Unknown,
            exact_bytes: OriginOptional::Unknown,
            observed_bytes: OriginOptional::Unknown,
            frontier_kind: FrontierKind::Unknown,
        }
    }

    fn set_decode_context(&mut self, identity: DecodeContextIdentity) {
        self.context.decode = OriginOptional::Known(identity);
    }
}

fn lift_error_reason(error: &LiftError) -> IncompletenessReason {
    match error {
        LiftError::UnsupportedSemantics(_) => IncompletenessReason::Unsupported,
        LiftError::MalformedDecodedInput(_) | LiftError::MalformedSemantics(_) => {
            IncompletenessReason::Malformed
        }
        LiftError::DecoderFailure(_) => IncompletenessReason::Decode,
        LiftError::ResourceExhaustion(_) => IncompletenessReason::Resource,
        LiftError::BackendCapability(_) => IncompletenessReason::Backend,
        _ => IncompletenessReason::Unsupported,
    }
}

fn cfg_error_address<E, O>(error: &CfgLiftError<E, O>, fallback: u64) -> u64 {
    match error {
        CfgLiftError::EntryOutsideScope { address }
        | CfgLiftError::Unreadable { address }
        | CfgLiftError::DecodeFailed { address, .. }
        | CfgLiftError::InvalidInstructionLength { address, .. }
        | CfgLiftError::NonAdvancingInstruction { address, .. }
        | CfgLiftError::ByteLimit { address, .. }
        | CfgLiftError::SwitchCaseLimit { address, .. }
        | CfgLiftError::Architecture { address, .. }
        | CfgLiftError::OriginProvider { address, .. }
        | CfgLiftError::OriginSupplement { address, .. }
        | CfgLiftError::Semantics { address, .. }
        | CfgLiftError::DynamicMode { address }
        | CfgLiftError::ControlContext { address, .. }
        | CfgLiftError::IncompleteControl { address, .. }
        | CfgLiftError::DelaySlots { address, .. }
        | CfgLiftError::Repeat { address }
        | CfgLiftError::UnsupportedControl { address } => *address,
        CfgLiftError::InvalidDecodedAddress { requested, .. } => *requested,
        CfgLiftError::InstructionLimit { next_address, .. } => *next_address,
        CfgLiftError::BlockLimit { target, .. } => *target,
        CfgLiftError::InvalidConfig(_)
        | CfgLiftError::UnknownMode(_)
        | CfgLiftError::Function(_) => fallback,
    }
}

fn cfg_error_reason<E, O>(error: &CfgLiftError<E, O>) -> IncompletenessReason {
    match error {
        CfgLiftError::Unreadable { .. } => IncompletenessReason::Unreadable,
        CfgLiftError::DecodeFailed { source, .. } | CfgLiftError::Semantics { source, .. } => {
            lift_error_reason(source)
        }
        CfgLiftError::InvalidConfig(_)
        | CfgLiftError::InvalidDecodedAddress { .. }
        | CfgLiftError::InvalidInstructionLength { .. }
        | CfgLiftError::NonAdvancingInstruction { .. }
        | CfgLiftError::Function(_) => IncompletenessReason::Malformed,
        CfgLiftError::InstructionLimit { .. }
        | CfgLiftError::BlockLimit { .. }
        | CfgLiftError::ByteLimit { .. }
        | CfgLiftError::SwitchCaseLimit { .. } => IncompletenessReason::Resource,
        CfgLiftError::UnknownMode(_) | CfgLiftError::Architecture { .. } => {
            IncompletenessReason::Unsupported
        }
        CfgLiftError::OriginProvider { .. } => IncompletenessReason::Observation,
        CfgLiftError::OriginSupplement { .. } => IncompletenessReason::Malformed,
        CfgLiftError::DynamicMode { .. } => IncompletenessReason::DynamicMode,
        CfgLiftError::ControlContext { source, .. } => {
            if matches!(
                source,
                ControlMaterializationError::UnresolvedDynamicContext
            ) {
                IncompletenessReason::DynamicMode
            } else {
                IncompletenessReason::Malformed
            }
        }
        CfgLiftError::DelaySlots { .. } => IncompletenessReason::Delay,
        CfgLiftError::EntryOutsideScope { .. }
        | CfgLiftError::IncompleteControl { .. }
        | CfgLiftError::Repeat { .. }
        | CfgLiftError::UnsupportedControl { .. } => IncompletenessReason::Control,
    }
}

fn retain_cfg_failure<E, O>(
    function: &mut Function,
    error: &CfgLiftError<E, O>,
    site: &DriverFailureSite,
) {
    let address = cfg_error_address(error, site.address);
    let reason = cfg_error_reason(error);
    let mut record = IncompletenessRecord::new(address, site.context.clone(), reason);
    record.source_address = if address == site.address {
        site.source_address.clone()
    } else {
        OriginOptional::Known(site.address)
    };
    record.observation_status = site.observation_status;
    record.observation_completeness = site.observation_completeness.clone();
    record.exact_bytes = site.exact_bytes.clone();
    record.observed_bytes = site.observed_bytes.clone();
    let target = if reason == IncompletenessReason::DynamicMode {
        FrontierTarget::DynamicMode { at: address }
    } else {
        FrontierTarget::Address {
            address,
            context: site.context.clone(),
        }
    };
    record.add_frontier(IncompleteFrontier {
        source_address: record.source_address.clone(),
        kind: if reason == IncompletenessReason::DynamicMode {
            FrontierKind::DynamicMode
        } else {
            site.frontier_kind
        },
        target,
    });
    if function.record_incompleteness(record.clone()).is_ok() {
        return;
    }

    // The normalized failure itself is mandatory; optional byte and external
    // identity payloads are discarded deterministically if their configured
    // admission budget is tighter than the supplied context.
    record.exact_bytes = OriginOptional::Unknown;
    record.observed_bytes = OriginOptional::Unknown;
    record.context.decode = OriginOptional::Unknown;
    record.context.discovery = OriginOptional::Unknown;
    if let ObservationCompleteness::Partial { reason } = &mut record.observation_completeness {
        *reason = OriginOptional::Unknown;
    }
    let mut target_context = record.context.clone();
    target_context.decode = OriginOptional::Unknown;
    target_context.discovery = OriginOptional::Unknown;
    record.set_frontiers([IncompleteFrontier {
        source_address: record.source_address.clone(),
        kind: if reason == IncompletenessReason::DynamicMode {
            FrontierKind::DynamicMode
        } else {
            site.frontier_kind
        },
        target: if reason == IncompletenessReason::DynamicMode {
            FrontierTarget::DynamicMode { at: address }
        } else {
            FrontierTarget::Address {
                address,
                context: target_context,
            }
        },
    }]);
    function
        .record_incompleteness(record)
        .expect("validated driver limits always admit one payload-free failure record");
}

/// Close already-published CFG edges with diagnostic frontier blocks.
///
/// Scheduling allocates stable block identities before decoding their bodies.
/// If discovery then fails, an earlier decoded block can legitimately refer to
/// a scheduled block that was never inserted. Retaining an empty block for each
/// such known context preserves the edge and makes the diagnostic snapshot pass
/// structural validation without pretending that the body was decoded.
fn close_cfg_failure_frontiers<K, S>(
    function: &mut Function,
    contexts: &BTreeMap<BlockId, DiscoveryContext<K, S>>,
) where
    S: DecodeArchitectureState,
{
    let mut missing = function
        .blocks()
        .values()
        .flat_map(BasicBlock::cfg_successors)
        .filter(|block| function.block(*block).is_none())
        .collect::<Vec<_>>();
    missing.sort_unstable();
    missing.dedup();

    for block_id in missing {
        let Some(context) = contexts.get(&block_id) else {
            continue;
        };
        let mut frontier = BasicBlock::new(block_id, context.address);
        frontier.mode = Some(context.decode.cpu_mode());
        function.insert_provisional_block(frontier);
    }
}

struct NoOriginSupplementProvider;

impl OriginSupplementProvider for NoOriginSupplementProvider {
    type Error = Infallible;

    fn supplement(
        &self,
        _request: crate::ir::OriginSupplementRequest<'_>,
    ) -> Result<crate::ir::OriginSupplement, Self::Error> {
        Ok(crate::ir::OriginSupplement::default())
    }
}

/// Lift reachable instructions without consumer-supplied provenance.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::result_large_err)]
pub fn lift_reachable_stateful<D, L, E, S>(
    decoder: &D,
    image: &dyn ImageReader,
    arch: &ArchManifest,
    entry_address: u64,
    entry_decode_context: DecodeContext<D::State>,
    entry_state: S,
    config: &CfgLiftConfig,
    lift: L,
) -> Result<StatefulCfgLiftOutcome<S::Key, D::State>, CfgLiftFailure<E>>
where
    D: Decoder,
    S: DiscoveryState,
    L: for<'ctx> FnMut(
        &D::Insn,
        &mut LiftCtx<'ctx, RtlEmitter>,
    ) -> Result<SemanticControl<ValueId>, E>,
{
    lift_reachable_stateful_with_origin_provider(
        decoder,
        image,
        arch,
        entry_address,
        entry_decode_context,
        entry_state,
        config,
        &NoOriginSupplementProvider,
        lift,
    )
}

/// Lift every statically reachable instruction into a function CFG while
/// carrying architecture state along discovery edges. Block identity includes
/// the address, CPU mode, and the architecture-defined discovery-state key.
///
/// The callback owns architecture dispatch, including decoder-only control
/// semantics. It emits pure/effect nodes through the supplied `LiftCtx` and
/// returns a validated [`SemanticControl`]: branch predicates and indirect
/// targets must therefore be values allocated by that same `RtlEmitter`. The
/// driver deliberately does not infer a predicate or target from `FlowClass`.
///
/// Ordinary delay slots carry state in execution order. Taken-only annulled
/// slots are expanded into a context-cloned block reached only by the taken
/// edge. REP bodies are runtime loops, so their lift-time state is cloned from
/// the instruction boundary rather than iterated during discovery.
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::result_large_err
)]
pub fn lift_reachable_stateful_with_origin_provider<D, L, E, S, P>(
    decoder: &D,
    image: &dyn ImageReader,
    arch: &ArchManifest,
    entry_address: u64,
    entry_decode_context: DecodeContext<D::State>,
    entry_state: S,
    config: &CfgLiftConfig,
    origin_provider: &P,
    mut lift: L,
) -> Result<StatefulCfgLiftOutcome<S::Key, D::State>, CfgLiftFailure<E, P::Error>>
where
    D: Decoder,
    S: DiscoveryState,
    P: OriginSupplementProvider,
    L: for<'ctx> FnMut(
        &D::Insn,
        &mut LiftCtx<'ctx, RtlEmitter>,
    ) -> Result<SemanticControl<ValueId>, E>,
{
    // Perform the complete typed decode-context preflight before constructing
    // or mutating even the diagnostic function returned on failure. The
    // resulting identity is reused, so an architecture adapter cannot return
    // one identity during validation and a different one during provenance
    // emission at the entry boundary.
    let entry_decode_identity = entry_decode_context.fingerprint(arch, &config.decode_limits);

    let mut function = Function::new(BlockId(0));
    let mut stats = CfgLiftStats::default();
    let mut failure_site =
        DriverFailureSite::new(entry_address, entry_state.discovery_context_identity());
    failure_site.source_address = OriginOptional::None;
    failure_site.frontier_kind = FrontierKind::Entry;
    function
        .declare_incompleteness_complete()
        .expect("fresh function has no incompleteness records");

    macro_rules! fail {
        ($error:expr) => {{
            let error = $error;
            retain_cfg_failure(&mut function, &error, &failure_site);
            return Err(CfgLiftFailure {
                function,
                stats,
                error: Box::new(error),
                snapshot: Box::new(CfgLiftSnapshotMetadata::diagnostic(config)),
            });
        }};
    }

    if config.max_instruction_bytes == 0 {
        fail!(CfgLiftError::InvalidConfig(
            "max_instruction_bytes must be nonzero"
        ));
    }
    let instruction_bytes = u64::try_from(config.max_instruction_bytes).unwrap_or(u64::MAX);
    if let Err(limit) = config
        .decode_limits
        .check(ResourceKind::InstructionBytes, instruction_bytes)
    {
        fail!(CfgLiftError::DecodeFailed {
            address: entry_address,
            source: limit.into(),
        });
    }
    if config.max_instructions == 0 {
        fail!(CfgLiftError::InvalidConfig(
            "max_instructions must be nonzero"
        ));
    }
    if config.max_blocks == 0 {
        fail!(CfgLiftError::InvalidConfig("max_blocks must be nonzero"));
    }
    if config.origin_limits.validate().is_err() {
        fail!(CfgLiftError::InvalidConfig("origin limits are invalid"));
    }
    if config.incompleteness_limits.validate().is_err() {
        fail!(CfgLiftError::InvalidConfig(
            "incompleteness limits are invalid"
        ));
    }
    function
        .set_incompleteness_limits(config.incompleteness_limits)
        .expect("incompleteness limits were validated during preflight");
    if !config.contains(entry_address) {
        fail!(CfgLiftError::EntryOutsideScope {
            address: entry_address
        });
    }
    match entry_decode_identity {
        Ok(identity) => failure_site.set_decode_context(identity),
        Err(error) => fail!(CfgLiftError::DecodeFailed {
            address: entry_address,
            source: architectura_core::MalformedDecodedInput::InvalidDecodeContext(error).into(),
        }),
    }

    let entry_context = DiscoveryContext {
        address: entry_address,
        decode: entry_decode_context,
        state: entry_state.discovery_key(),
    };
    let mut ids = BTreeMap::from([(entry_context.clone(), BlockId(0))]);
    let mut contexts = BTreeMap::from([(BlockId(0), entry_context.clone())]);
    let mut worklist = VecDeque::from([(entry_context.clone(), entry_state.clone())]);
    let mut next_block_id = 1u32;
    let mut next_instruction_execution_group = 0u64;

    // Additional entries share the entry's decode context and state. They
    // are ordinary discovery contexts, so a later normal edge to the same
    // address joins the block instead of duplicating it.
    let mut additional_roots = Vec::new();
    for &address in &config.additional_entries {
        if !config.contains(address) {
            continue;
        }
        let context = DiscoveryContext {
            address,
            decode: entry_context.decode.clone(),
            state: entry_context.state.clone(),
        };
        if let Some(&id) = ids.get(&context) {
            if id != BlockId(0) {
                additional_roots.push(id);
            }
            continue;
        }
        let id = BlockId(next_block_id);
        next_block_id += 1;
        ids.insert(context.clone(), id);
        contexts.insert(id, context.clone());
        worklist.push_back((context, entry_state.clone()));
        additional_roots.push(id);
    }
    // Blocks only these entries reach survive unreachable-block pruning.
    function.set_additional_roots(additional_roots);

    // From this point onward, failure finalization can retain every scheduled
    // successor context. Shadow the preflight macro rather than moving
    // consumer-controlled discovery-key evaluation ahead of validation.
    macro_rules! fail {
        ($error:expr) => {{
            let error = $error;
            retain_cfg_failure(&mut function, &error, &failure_site);
            close_cfg_failure_frontiers(&mut function, &contexts);
            return Err(CfgLiftFailure {
                function,
                stats,
                error: Box::new(error),
                snapshot: Box::new(CfgLiftSnapshotMetadata::diagnostic(config)),
            });
        }};
    }

    while let Some((discovery_context, mut state)) = worklist.pop_front() {
        let address = discovery_context.address;
        let mode = discovery_context.decode.cpu_mode();
        failure_site = DriverFailureSite::new(address, state.discovery_context_identity());
        if ids[&discovery_context] == BlockId(0) {
            failure_site.source_address = OriginOptional::None;
            failure_site.frontier_kind = FrontierKind::Entry;
        }
        let Some(mode_desc) = arch.modes.iter().find(|desc| desc.id == mode).copied() else {
            fail!(CfgLiftError::UnknownMode(mode));
        };
        failure_site.set_decode_context(
            discovery_context
                .decode
                .fingerprint(arch, &config.decode_limits)
                .expect("scheduled decode contexts were validated before insertion"),
        );
        if stats.instructions >= config.max_instructions {
            fail!(CfgLiftError::InstructionLimit {
                next_address: address,
                limit: config.max_instructions,
            });
        }

        let bytes = match read_prefix(image, address, config.max_instruction_bytes) {
            Some(bytes) => bytes,
            None => fail!(CfgLiftError::Unreadable { address }),
        };
        failure_site.observation_status = ObservationStatus::Observed;
        failure_site.observation_completeness = ObservationCompleteness::Partial {
            reason: OriginOptional::Unknown,
        };
        failure_site.observed_bytes = OriginOptional::Known(bytes.clone());
        let decoded = match decode_checked_with_limits(
            decoder,
            arch,
            &bytes,
            address,
            &discovery_context.decode,
            &config.decode_limits,
        ) {
            Ok(decoded) => decoded,
            Err(source) => fail!(CfgLiftError::DecodeFailed { address, source }),
        };
        let insn = decoded.instruction;
        if insn.address() != address {
            fail!(CfgLiftError::InvalidDecodedAddress {
                requested: address,
                decoded: insn.address(),
            });
        }
        let length = insn.byte_len();
        if length == 0 || length > bytes.len() {
            fail!(CfgLiftError::InvalidInstructionLength {
                address,
                length,
                available: bytes.len(),
            });
        }
        let next_address = insn.next_address();
        if next_address == address {
            fail!(CfgLiftError::NonAdvancingInstruction {
                address,
                next: next_address,
            });
        }
        failure_site.exact_bytes = OriginOptional::Known(bytes[..length].to_vec());
        failure_site.observation_completeness = ObservationCompleteness::Complete;
        let instruction_failure_site = failure_site.clone();
        if stats.bytes.saturating_add(length) > config.max_total_bytes {
            fail!(CfgLiftError::ByteLimit {
                address,
                limit: config.max_total_bytes,
            });
        }
        let block_id = ids[&discovery_context];
        let instruction_execution_group =
            InstructionExecutionGroupId::new(next_instruction_execution_group);
        next_instruction_execution_group = match next_instruction_execution_group.checked_add(1) {
            Some(next) => next,
            None => fail!(CfgLiftError::InvalidConfig(
                "instruction execution group identity exhausted"
            )),
        };

        let decoded_origin = decoded_instruction_origin(
            arch,
            &discovery_context.decode,
            &insn,
            &bytes[..length],
            &config.decode_limits,
        );
        let mut emitter = RtlEmitter::new().with_segmentation_model(config.segmentation_model);
        emitter.set_instruction_execution_root(instruction_execution_group);
        emitter
            .set_origin_limits(config.origin_limits)
            .expect("origin limits were validated during preflight");
        emitter.set_instruction_origin(decoded_origin.clone());
        let origin_site =
            OriginSupplementSite::ordinary(block_id, state.discovery_context_identity());
        if let Err(error) = emitter.supplement_instruction_origin_at(origin_provider, &origin_site)
        {
            match error {
                OriginSupplementApplyError::Provider(source) => {
                    fail!(CfgLiftError::OriginProvider { address, source })
                }
                OriginSupplementApplyError::InvalidOrigin(source) => {
                    fail!(CfgLiftError::OriginSupplement { address, source })
                }
            }
        }
        let decoded_origin = emitter.instruction_origin().clone();
        apply_origin_evidence_to_failure_site(&mut failure_site, &decoded_origin);
        emitter.set_source_address(address);
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch,
            mode,
            profile: mode_desc.profile,
            insn_va: address,
            next_va: next_address,
            image: Some(image),
            binary_mode: config.binary_mode,
            arch_state: &mut state,
        };
        let control = match lift(&insn, &mut ctx) {
            Ok(control) => control,
            Err(source) => fail!(CfgLiftError::Architecture { address, source }),
        };
        let control =
            match apply_pending_branch(control, &mut state, &mut emitter, address, next_address) {
                Ok(control) => control,
                Err(error) => fail!(error),
            };
        let next_decode_context = decoded
            .transition
            .apply_checked(
                discovery_context.decode.clone(),
                arch,
                &config.decode_limits,
            )
            .expect("checked decode validated its explicit output transition");
        let state_before_slots = state.clone();
        let mut executed_state = state.clone();
        let decode_context_before_slots = next_decode_context.clone();
        let mut executed_decode_context = next_decode_context;
        let delay = match control_delay(&control) {
            Ok(delay) => delay,
            Err(()) => fail!(CfgLiftError::UnsupportedControl { address }),
        };
        let (delay_slots, annul, delay_predicate, link_state_timing, commit_policy) = delay.map_or(
            (
                0,
                AnnulRule::None,
                None,
                BundleLinkStateTiming::NotApplicable,
                DelaySlotCommitPolicy::PerInstruction,
            ),
            |delay| {
                (
                    delay.slots,
                    delay.annul,
                    delay.condition,
                    delay.link_state_timing,
                    delay.commit_policy,
                )
            },
        );
        let annulled_slots = delay_slots != 0 && matches!(annul, AnnulRule::AnnulIfNotTaken);
        let compound_instruction = emitter.compound_instruction().cloned();
        if compound_instruction.is_some() && delay_slots != 0 {
            fail!(CfgLiftError::UnsupportedControl { address });
        }
        if annulled_slots && commit_policy == DelaySlotCommitPolicy::WithTransfer {
            fail!(CfgLiftError::UnsupportedControl { address });
        }
        if delay_slots != 0
            && !annulled_slots
            && commit_policy == DelaySlotCommitPolicy::PerInstruction
        {
            emitter.commit_effects();
        }
        if compound_instruction.is_some() {
            emitter.commit_effects();
        }
        let mut fragment = emitter.finish(control.clone());
        let region = (delay_slots != 0).then_some(crate::ir::TransactionRegionId(block_id.0));
        if !annulled_slots {
            fragment.transaction_region = region;
        }

        let mut block = BasicBlock::new(block_id, address);
        block.mode = Some(mode);
        block.fragments.push(fragment);
        let mut slot_fragments = Vec::new();
        let mut slot_address = next_address;
        let mut delay_bytes = 0usize;
        for slot_index in 0..delay_slots {
            let slot_mode = executed_decode_context.cpu_mode();
            let Some(slot_mode_desc) = arch.modes.iter().find(|desc| desc.id == slot_mode).copied()
            else {
                fail!(CfgLiftError::UnknownMode(slot_mode));
            };
            failure_site =
                DriverFailureSite::new(slot_address, executed_state.discovery_context_identity());
            failure_site.set_decode_context(
                executed_decode_context
                    .fingerprint(arch, &config.decode_limits)
                    .expect("validated decoder transitions produce bounded identities"),
            );
            failure_site.source_address = OriginOptional::Known(address);
            failure_site.frontier_kind = FrontierKind::DelaySlot;
            if stats
                .instructions
                .saturating_add(1 + usize::from(slot_index))
                >= config.max_instructions
            {
                fail!(CfgLiftError::InstructionLimit {
                    next_address: slot_address,
                    limit: config.max_instructions,
                });
            }
            let slot_bytes = match read_prefix(image, slot_address, config.max_instruction_bytes) {
                Some(bytes) => bytes,
                None => fail!(CfgLiftError::Unreadable {
                    address: slot_address
                }),
            };
            failure_site.observation_status = ObservationStatus::Observed;
            failure_site.observation_completeness = ObservationCompleteness::Partial {
                reason: OriginOptional::Unknown,
            };
            failure_site.observed_bytes = OriginOptional::Known(slot_bytes.clone());
            let slot_decoded = match decode_checked_with_limits(
                decoder,
                arch,
                &slot_bytes,
                slot_address,
                &executed_decode_context,
                &config.decode_limits,
            ) {
                Ok(decoded) => decoded,
                Err(source) => fail!(CfgLiftError::DecodeFailed {
                    address: slot_address,
                    source,
                }),
            };
            let slot_insn = slot_decoded.instruction;
            if slot_insn.address() != slot_address {
                fail!(CfgLiftError::InvalidDecodedAddress {
                    requested: slot_address,
                    decoded: slot_insn.address(),
                });
            }
            let slot_length = slot_insn.byte_len();
            if slot_length == 0 || slot_length > slot_bytes.len() {
                fail!(CfgLiftError::InvalidInstructionLength {
                    address: slot_address,
                    length: slot_length,
                    available: slot_bytes.len(),
                });
            }
            let slot_next = slot_insn.next_address();
            if slot_next == slot_address {
                fail!(CfgLiftError::NonAdvancingInstruction {
                    address: slot_address,
                    next: slot_next,
                });
            }
            failure_site.exact_bytes = OriginOptional::Known(slot_bytes[..slot_length].to_vec());
            failure_site.observation_completeness = ObservationCompleteness::Complete;
            if stats
                .bytes
                .saturating_add(length)
                .saturating_add(delay_bytes)
                .saturating_add(slot_length)
                > config.max_total_bytes
            {
                fail!(CfgLiftError::ByteLimit {
                    address: slot_address,
                    limit: config.max_total_bytes,
                });
            }
            let mut slot_emitter =
                RtlEmitter::new().with_segmentation_model(config.segmentation_model);
            let slot_execution_group =
                InstructionExecutionGroupId::new(next_instruction_execution_group);
            next_instruction_execution_group = match next_instruction_execution_group.checked_add(1)
            {
                Some(next) => next,
                None => fail!(CfgLiftError::InvalidConfig(
                    "instruction execution group identity exhausted"
                )),
            };
            slot_emitter.set_instruction_execution_root(slot_execution_group);
            slot_emitter
                .set_origin_limits(config.origin_limits)
                .expect("origin limits were validated during preflight");
            slot_emitter.set_instruction_origin(decoded_instruction_origin(
                arch,
                &executed_decode_context,
                &slot_insn,
                &slot_bytes[..slot_length],
                &config.decode_limits,
            ));
            let origin_site = OriginSupplementSite::delay_slot(
                block_id,
                address,
                slot_index,
                executed_state.discovery_context_identity(),
            );
            if let Err(error) =
                slot_emitter.supplement_instruction_origin_at(origin_provider, &origin_site)
            {
                match error {
                    OriginSupplementApplyError::Provider(source) => {
                        fail!(CfgLiftError::OriginProvider {
                            address: slot_address,
                            source,
                        })
                    }
                    OriginSupplementApplyError::InvalidOrigin(source) => {
                        fail!(CfgLiftError::OriginSupplement {
                            address: slot_address,
                            source,
                        })
                    }
                }
            }
            apply_origin_evidence_to_failure_site(
                &mut failure_site,
                slot_emitter.instruction_origin(),
            );
            slot_emitter.set_source_address(slot_address);
            let mut slot_ctx = LiftCtx {
                emitter: &mut slot_emitter,
                arch,
                mode: slot_mode,
                profile: slot_mode_desc.profile,
                insn_va: slot_address,
                next_va: slot_next,
                image: Some(image),
                binary_mode: config.binary_mode,
                arch_state: &mut executed_state,
            };
            let slot_control = match lift(&slot_insn, &mut slot_ctx) {
                Ok(control) => control,
                Err(source) => fail!(CfgLiftError::Architecture {
                    address: slot_address,
                    source,
                }),
            };
            let slot_control = match apply_pending_branch(
                slot_control,
                &mut executed_state,
                &mut slot_emitter,
                slot_address,
                slot_next,
            ) {
                Ok(control) => control,
                Err(error) => fail!(error),
            };
            if slot_control.kind() != ControlTransferKind::Fallthrough {
                fail!(CfgLiftError::DelaySlots {
                    address: slot_address,
                    slots: delay_slots,
                    annul,
                });
            }
            executed_decode_context = slot_decoded
                .transition
                .apply_checked(executed_decode_context, arch, &config.decode_limits)
                .expect("checked delay-slot decode validated its output transition");
            if commit_policy == DelaySlotCommitPolicy::PerInstruction
                || slot_index + 1 == delay_slots
            {
                slot_emitter.commit_effects();
            }
            let mut slot_fragment = slot_emitter.finish(slot_control);
            slot_fragment.transaction_region = region;
            if annulled_slots {
                slot_fragments.push(slot_fragment);
            } else {
                block.fragments.push(slot_fragment);
            }
            delay_bytes += slot_length;
            slot_address = slot_next;
        }
        failure_site = instruction_failure_site;
        stats.instructions += 1 + usize::from(delay_slots);
        stats.bytes += length + delay_bytes;

        if let ControlTransferInner::Repeat(repeat) = control.inner() {
            let repeat_program = repeat.body();
            let Some(parent_site) = repeat_program.parent_site.as_ref() else {
                fail!(CfgLiftError::UnsupportedControl { address });
            };
            if usize::try_from(next_block_id).map_or(true, |count| count >= config.max_blocks) {
                fail!(CfgLiftError::BlockLimit {
                    target: address,
                    limit: config.max_blocks,
                });
            }
            let body_block_id = BlockId(next_block_id);
            next_block_id = match next_block_id.checked_add(1) {
                Some(next) => next,
                None => fail!(CfgLiftError::BlockLimit {
                    target: address,
                    limit: config.max_blocks,
                }),
            };
            let continuation = match lower_successor(
                repeat.exit(),
                next_address,
                true,
                address,
                &executed_decode_context,
                &state,
                arch,
                config,
                &mut ids,
                &mut contexts,
                &mut worklist,
                &mut next_block_id,
            ) {
                Ok(target) => target,
                Err(error) => fail!(error),
            };

            let mut body_emitter =
                RtlEmitter::new().with_segmentation_model(config.segmentation_model);
            if body_emitter
                .continue_repeat_instruction_execution(
                    &block.fragments[0],
                    InstructionExecutionRole::RepeatBody,
                )
                .is_err()
            {
                fail!(CfgLiftError::UnsupportedControl { address });
            }
            body_emitter
                .set_origin_limits(config.origin_limits)
                .expect("origin limits were validated during preflight");
            body_emitter.set_instruction_origin(decoded_origin.clone());
            body_emitter.set_source_address(address);
            let mut body_state = executed_state.clone();
            let mut body_ctx = LiftCtx {
                emitter: &mut body_emitter,
                arch,
                mode,
                profile: mode_desc.profile,
                insn_va: address,
                next_va: next_address,
                image: Some(image),
                binary_mode: config.binary_mode,
                arch_state: &mut body_state,
            };
            let body_control = match architectura_core::run_repeat_program_with_limits(
                repeat_program.body,
                architectura_core::RepeatProgramPart::Body,
                parent_site,
                &mut body_ctx,
                &insn,
                &repeat_program.entry,
                &config.decode_limits,
            ) {
                Ok(control) => control,
                Err(source) => fail!(CfgLiftError::Semantics { address, source }),
            };
            if body_control.kind() != ControlTransferKind::Fallthrough {
                fail!(CfgLiftError::UnsupportedControl { address });
            }
            body_emitter.commit_effects();
            let mut body_fragment = body_emitter.finish(body_control);

            let mut latch_emitter =
                RtlEmitter::new().with_segmentation_model(config.segmentation_model);
            if latch_emitter
                .continue_repeat_instruction_execution(
                    &block.fragments[0],
                    InstructionExecutionRole::RepeatLatch,
                )
                .is_err()
            {
                fail!(CfgLiftError::UnsupportedControl { address });
            }
            latch_emitter
                .set_origin_limits(config.origin_limits)
                .expect("origin limits were validated during preflight");
            latch_emitter.set_instruction_origin(decoded_origin.clone());
            latch_emitter.set_source_address(address);
            let mut latch_state = executed_state.clone();
            let mut latch_ctx = LiftCtx {
                emitter: &mut latch_emitter,
                arch,
                mode,
                profile: mode_desc.profile,
                insn_va: address,
                next_va: next_address,
                image: Some(image),
                binary_mode: config.binary_mode,
                arch_state: &mut latch_state,
            };
            let latch_control = match architectura_core::run_repeat_program_with_limits(
                repeat_program.latch,
                architectura_core::RepeatProgramPart::Latch,
                parent_site,
                &mut latch_ctx,
                &insn,
                &repeat_program.entry,
                &config.decode_limits,
            ) {
                Ok(control) => control,
                Err(source) => fail!(CfgLiftError::Semantics { address, source }),
            };
            let ControlTransferInner::LoopLatch(latch) = latch_control.inner() else {
                fail!(CfgLiftError::UnsupportedControl { address });
            };
            let latch_cond = *latch.condition();
            let mut latch_fragment = latch_emitter.finish(latch_control);
            let region = crate::ir::TransactionRegionId(body_block_id.0);
            body_fragment.transaction_region = Some(region);
            latch_fragment.transaction_region = Some(region);

            let (body_context_edge, _) = match materialize_control_context::<E, P::Error, _, _>(
                DecodeTransitionIntent::Preserve,
                None,
                address,
                &executed_decode_context,
                &executed_state,
                arch,
                config,
            ) {
                Ok(edge) => edge,
                Err(error) => fail!(error),
            };

            block.terminator = Terminator::Branch {
                condition: Some(BlockValue {
                    fragment: 0,
                    value: *repeat.condition(),
                }),
                taken: CfgTarget::Block {
                    block: body_block_id,
                    context: body_context_edge.clone(),
                },
                fallthrough: continuation.clone(),
            };
            let mut body_block = BasicBlock::new(body_block_id, address);
            body_block.mode = Some(mode);
            body_block.fragments = vec![body_fragment, latch_fragment];
            body_block.terminator = Terminator::Branch {
                condition: Some(BlockValue {
                    fragment: 1,
                    value: latch_cond,
                }),
                taken: CfgTarget::Block {
                    block: body_block_id,
                    context: body_context_edge,
                },
                fallthrough: continuation,
            };
            contexts.insert(
                body_block_id,
                DiscoveryContext {
                    address,
                    decode: executed_decode_context.clone(),
                    state: executed_state.discovery_key(),
                },
            );
            function.insert_block(block);
            function.insert_block(body_block);
            stats.blocks = function.blocks.len();
            continue;
        }

        if annulled_slots {
            let successors = control
                .edges()
                .expect("annulled delay slots occur only on branches")
                .successors();
            let [taken_successor, fallthrough_successor] = successors else {
                fail!(CfgLiftError::UnsupportedControl { address });
            };
            let cond = delay_predicate.expect("annulled branch has a predicate");
            if usize::try_from(next_block_id).map_or(true, |count| count >= config.max_blocks) {
                fail!(CfgLiftError::BlockLimit {
                    target: next_address,
                    limit: config.max_blocks,
                });
            }
            let slot_block_id = BlockId(next_block_id);
            next_block_id = match next_block_id.checked_add(1) {
                Some(next) => next,
                None => fail!(CfgLiftError::BlockLimit {
                    target: next_address,
                    limit: config.max_blocks,
                }),
            };
            let taken = match lower_successor(
                taken_successor,
                next_address,
                true,
                address,
                &executed_decode_context,
                &executed_state,
                arch,
                config,
                &mut ids,
                &mut contexts,
                &mut worklist,
                &mut next_block_id,
            ) {
                Ok(target) => target,
                Err(error) => fail!(error),
            };
            let fallthrough = match lower_successor(
                fallthrough_successor,
                next_address,
                true,
                address,
                &decode_context_before_slots,
                &state_before_slots,
                arch,
                config,
                &mut ids,
                &mut contexts,
                &mut worklist,
                &mut next_block_id,
            ) {
                Ok(target) => target,
                Err(error) => fail!(error),
            };
            block.terminator = Terminator::Branch {
                condition: Some(BlockValue {
                    fragment: 0,
                    value: cond,
                }),
                taken: {
                    let (context, _) = match materialize_control_context::<E, P::Error, _, _>(
                        DecodeTransitionIntent::Preserve,
                        None,
                        address,
                        &decode_context_before_slots,
                        &state_before_slots,
                        arch,
                        config,
                    ) {
                        Ok(edge) => edge,
                        Err(error) => fail!(error),
                    };
                    CfgTarget::Block {
                        block: slot_block_id,
                        context,
                    }
                },
                fallthrough,
            };
            let mut slot_block = BasicBlock::new(slot_block_id, next_address);
            slot_block.mode = Some(decode_context_before_slots.cpu_mode());
            slot_block.fragments = slot_fragments;
            slot_block.terminator = Terminator::Jump(taken);
            contexts.insert(
                slot_block_id,
                DiscoveryContext {
                    address: next_address,
                    decode: decode_context_before_slots.clone(),
                    state: state_before_slots.discovery_key(),
                },
            );
            function.insert_block(block);
            function.insert_block(slot_block);
            let mut members = vec![BundleMemberSite {
                block: block_id,
                fragment: 0,
            }];
            members.extend((0..delay_slots).map(|fragment| BundleMemberSite {
                block: slot_block_id,
                fragment: usize::from(fragment),
            }));
            if let Err(error) = function.attach_delay_slot_bundle(
                OrderedBundleId(block_id.0),
                members,
                delay_predicate,
                annul,
                link_state_timing,
                commit_policy,
            ) {
                fail!(CfgLiftError::Function(error));
            }
        } else {
            let terminator = match lower_control(
                &control,
                address,
                slot_address,
                &executed_decode_context,
                &executed_state,
                arch,
                config,
                &mut ids,
                &mut contexts,
                &mut worklist,
                &mut next_block_id,
            ) {
                Ok(terminator) => terminator,
                Err(error) => fail!(error),
            };
            block.terminator = terminator;
            let member_count = block.fragments.len();
            function.insert_block(block);
            if delay_slots != 0 {
                let members = (0..member_count)
                    .map(|fragment| BundleMemberSite {
                        block: block_id,
                        fragment,
                    })
                    .collect();
                if let Err(error) = function.attach_delay_slot_bundle(
                    OrderedBundleId(block_id.0),
                    members,
                    delay_predicate,
                    annul,
                    link_state_timing,
                    commit_policy,
                ) {
                    fail!(CfgLiftError::Function(error));
                }
            } else if let Some(compound) = &compound_instruction
                && let Err(error) = function.attach_compound_bundle(
                    OrderedBundleId(block_id.0),
                    BundleMemberSite {
                        block: block_id,
                        fragment: 0,
                    },
                    compound,
                )
            {
                fail!(CfgLiftError::Function(error));
            }
        }
        stats.blocks = function.blocks.len();
    }

    if let Err(error) = function.mark_complete() {
        fail!(CfgLiftError::Function(error));
    }
    stats.blocks = function.blocks.len();
    Ok(StatefulCfgLiftOutcome {
        function,
        stats,
        contexts,
    })
}

/// Stateless convenience wrapper for architectures without path-carried
/// lift-time state.
#[allow(clippy::result_large_err)]
pub fn lift_reachable_stateless<D, L, E>(
    decoder: &D,
    image: &dyn ImageReader,
    arch: &ArchManifest,
    entry_address: u64,
    entry_decode_context: DecodeContext<architectura_core::decoder::NoDecodeState>,
    config: &CfgLiftConfig,
    lift: L,
) -> Result<CfgLiftOutcome, CfgLiftFailure<E>>
where
    D: Decoder<State = architectura_core::decoder::NoDecodeState>,
    L: for<'ctx> FnMut(
        &D::Insn,
        &mut LiftCtx<'ctx, RtlEmitter>,
    ) -> Result<SemanticControl<ValueId>, E>,
{
    lift_reachable_stateful(
        decoder,
        image,
        arch,
        entry_address,
        entry_decode_context,
        NoState,
        config,
        lift,
    )
    .map(|outcome| CfgLiftOutcome {
        function: outcome.function,
        stats: outcome.stats,
    })
}

/// Stateless reachable lifting with consumer-supplied instruction provenance.
#[allow(clippy::too_many_arguments, clippy::result_large_err)]
pub fn lift_reachable_stateless_with_origin_provider<D, L, E, P>(
    decoder: &D,
    image: &dyn ImageReader,
    arch: &ArchManifest,
    entry_address: u64,
    entry_decode_context: DecodeContext<architectura_core::decoder::NoDecodeState>,
    config: &CfgLiftConfig,
    origin_provider: &P,
    lift: L,
) -> Result<CfgLiftOutcome, CfgLiftFailure<E, P::Error>>
where
    D: Decoder<State = architectura_core::decoder::NoDecodeState>,
    P: OriginSupplementProvider,
    L: for<'ctx> FnMut(
        &D::Insn,
        &mut LiftCtx<'ctx, RtlEmitter>,
    ) -> Result<SemanticControl<ValueId>, E>,
{
    lift_reachable_stateful_with_origin_provider(
        decoder,
        image,
        arch,
        entry_address,
        entry_decode_context,
        NoState,
        config,
        origin_provider,
        lift,
    )
    .map(|outcome| CfgLiftOutcome {
        function: outcome.function,
        stats: outcome.stats,
    })
}

fn apply_pending_branch<E, O, S: DiscoveryState>(
    control: SemanticControl<ValueId>,
    state: &mut S,
    emitter: &mut RtlEmitter,
    address: u64,
    next_address: u64,
) -> Result<SemanticControl<ValueId>, CfgLiftError<E, O>> {
    let Some(pending) = state.post_instruction() else {
        return Ok(control);
    };
    if control.kind() != ControlTransferKind::Fallthrough {
        return Err(CfgLiftError::UnsupportedControl { address });
    }
    let fidelity = control.edges().unwrap().successors()[0].fidelity();
    match pending.cond {
        Some(reg) => ControlTransfer::branch(
            emitter.reg(RegisterDesc::new(reg, 1)),
            ControlTarget::Direct(pending.target),
            DecodeTransitionIntent::Preserve,
            ControlTarget::Direct(next_address),
            DecodeTransitionIntent::Preserve,
            architectura_core::ControlDelayPlan::None,
            fidelity,
        )
        .map_err(|_| CfgLiftError::UnsupportedControl { address }),
        None => ControlTransfer::jump(
            ControlTarget::Direct(pending.target),
            DecodeTransitionIntent::Preserve,
            ControlSchedule::InstructionBoundary,
            fidelity,
        )
        .map_err(|_| CfgLiftError::UnsupportedControl { address }),
    }
}

fn read_prefix(image: &dyn ImageReader, address: u64, max: usize) -> Option<Vec<u8>> {
    let mut bytes = vec![0; max];
    for length in (1..=max).rev() {
        if image.read_bytes(address, &mut bytes[..length]) {
            bytes.truncate(length);
            return Some(bytes);
        }
    }
    None
}

fn decoded_instruction_origin<I: DecodedInsn, S: DecodeArchitectureState>(
    arch: &ArchManifest,
    context: &DecodeContext<S>,
    insn: &I,
    exact_bytes: &[u8],
    limits: &ResourceLimits,
) -> InstructionOrigin {
    InstructionOrigin {
        architecture: OriginOptional::Known(ArchitectureIdentity::NumericNamed {
            id: arch.id.0,
            name: arch.name.to_owned(),
        }),
        decode_context: OriginOptional::Known(
            context
                .fingerprint(arch, limits)
                .expect("decoded instruction contexts are validated before origin emission"),
        ),
        address: OriginOptional::Known(insn.address()),
        exact_bytes: OriginOptional::Known(exact_bytes.to_vec()),
        mnemonic: OriginOptional::Known(format!("{:?}", insn.mnemonic())),
        ..InstructionOrigin::default()
    }
}

fn apply_origin_evidence_to_failure_site(site: &mut DriverFailureSite, origin: &InstructionOrigin) {
    if !matches!(origin.observed_bytes, OriginOptional::Unknown) {
        site.observed_bytes = origin.observed_bytes.clone();
    }
    if !matches!(
        origin.observation_completeness,
        ObservationCompleteness::Unknown
    ) {
        site.observation_completeness = origin.observation_completeness.clone();
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_control<E, O, S: DiscoveryState, DS: DecodeArchitectureState>(
    control: &SemanticControl<ValueId>,
    address: u64,
    next_address: u64,
    decode_context: &DecodeContext<DS>,
    state: &S,
    arch: &ArchManifest,
    config: &CfgLiftConfig,
    ids: &mut BTreeMap<DiscoveryContext<S::Key, DS>, BlockId>,
    contexts: &mut BTreeMap<BlockId, DiscoveryContext<S::Key, DS>>,
    worklist: &mut VecDeque<(DiscoveryContext<S::Key, DS>, S)>,
    next_block_id: &mut u32,
) -> Result<Terminator, CfgLiftError<E, O>> {
    let block_value = |value| BlockValue { fragment: 0, value };
    match control.inner() {
        ControlTransferInner::Edges(edges) => match edges.kind() {
            architectura_core::ControlEdgeKind::Fallthrough
            | architectura_core::ControlEdgeKind::Jump => Ok(Terminator::Jump(lower_successor(
                &edges.successors()[0],
                next_address,
                true,
                address,
                decode_context,
                state,
                arch,
                config,
                ids,
                contexts,
                worklist,
                next_block_id,
            )?)),
            architectura_core::ControlEdgeKind::Branch => {
                let [taken_successor, fallthrough_successor] = edges.successors() else {
                    return Err(CfgLiftError::UnsupportedControl { address });
                };
                let condition = match (taken_successor.guard(), fallthrough_successor.guard()) {
                    (ControlGuard::When(taken), ControlGuard::Unless(not_taken))
                        if taken == not_taken =>
                    {
                        *taken
                    }
                    _ => return Err(CfgLiftError::UnsupportedControl { address }),
                };
                let taken = lower_successor(
                    taken_successor,
                    next_address,
                    true,
                    address,
                    decode_context,
                    state,
                    arch,
                    config,
                    ids,
                    contexts,
                    worklist,
                    next_block_id,
                )?;
                let fallthrough = if matches!(
                    fallthrough_successor.schedule(),
                    ControlSchedule::AfterDelaySlots {
                        disposition: DelaySlotDisposition::Execute,
                        ..
                    }
                ) {
                    let SuccessorDecodeContext::Next(intent) = fallthrough_successor.context()
                    else {
                        return Err(CfgLiftError::UnsupportedControl { address });
                    };
                    // The decoder has now consumed the complete delay window;
                    // branch fallthrough is the first instruction after it,
                    // not the delay-slot instruction named at the head boundary.
                    lower_direct(
                        next_address,
                        *intent,
                        true,
                        address,
                        decode_context,
                        state,
                        arch,
                        config,
                        ids,
                        contexts,
                        worklist,
                        next_block_id,
                    )?
                } else {
                    lower_successor(
                        fallthrough_successor,
                        next_address,
                        true,
                        address,
                        decode_context,
                        state,
                        arch,
                        config,
                        ids,
                        contexts,
                        worklist,
                        next_block_id,
                    )?
                };
                Ok(Terminator::Branch {
                    condition: Some(block_value(condition)),
                    taken,
                    fallthrough,
                })
            }
            architectura_core::ControlEdgeKind::Switch => {
                let case_count = edges.successors().len().saturating_sub(1);
                if case_count > config.max_switch_cases {
                    return Err(CfgLiftError::SwitchCaseLimit {
                        address,
                        cases: case_count,
                        limit: config.max_switch_cases,
                    });
                }
                let mut selector = None;
                let mut cases = Vec::with_capacity(case_count);
                let mut default = None;
                for successor in edges.successors() {
                    match successor.guard() {
                        ControlGuard::SelectorEquals {
                            selector: case_selector,
                            value,
                        } => {
                            selector.get_or_insert(*case_selector);
                            cases.push((
                                value.clone(),
                                lower_successor(
                                    successor,
                                    next_address,
                                    true,
                                    address,
                                    decode_context,
                                    state,
                                    arch,
                                    config,
                                    ids,
                                    contexts,
                                    worklist,
                                    next_block_id,
                                )?,
                            ));
                        }
                        ControlGuard::SelectorDefault {
                            selector: default_selector,
                        } => {
                            selector.get_or_insert(*default_selector);
                            default = Some(lower_successor(
                                successor,
                                next_address,
                                true,
                                address,
                                decode_context,
                                state,
                                arch,
                                config,
                                ids,
                                contexts,
                                worklist,
                                next_block_id,
                            )?);
                        }
                        _ => return Err(CfgLiftError::UnsupportedControl { address }),
                    }
                }
                Ok(Terminator::Switch {
                    selector: selector.map(block_value),
                    cases,
                    default: default.ok_or(CfgLiftError::UnsupportedControl { address })?,
                })
            }
            architectura_core::ControlEdgeKind::Return => {
                let successor = &edges.successors()[0];
                match successor.destination() {
                    ControlDestination::Target(ControlTarget::Indirect(value)) => {
                        Ok(Terminator::Return {
                            target: Some(block_value(*value)),
                        })
                    }
                    ControlDestination::Target(_) => Ok(Terminator::Jump(lower_successor(
                        successor,
                        next_address,
                        true,
                        address,
                        decode_context,
                        state,
                        arch,
                        config,
                        ids,
                        contexts,
                        worklist,
                        next_block_id,
                    )?)),
                    ControlDestination::Incomplete(target) => {
                        Err(CfgLiftError::IncompleteControl {
                            address,
                            reason: target.reason(),
                        })
                    }
                    _ => Err(CfgLiftError::UnsupportedControl { address }),
                }
            }
            architectura_core::ControlEdgeKind::Trap => match edges.successors()[0].destination() {
                ControlDestination::Trap(trap) => Ok(Terminator::Trap { trap: *trap }),
                _ => Err(CfgLiftError::UnsupportedControl { address }),
            },
            architectura_core::ControlEdgeKind::ConditionalTrap => {
                let [taken, fallthrough] = edges.successors() else {
                    return Err(CfgLiftError::UnsupportedControl { address });
                };
                let condition = match (taken.guard(), fallthrough.guard()) {
                    (ControlGuard::When(taken), ControlGuard::Unless(not_taken))
                        if taken == not_taken =>
                    {
                        *taken
                    }
                    _ => return Err(CfgLiftError::UnsupportedControl { address }),
                };
                let trap = match taken.destination() {
                    ControlDestination::Trap(trap) => *trap,
                    _ => return Err(CfgLiftError::UnsupportedControl { address }),
                };
                Ok(Terminator::ConditionalTrap {
                    condition: block_value(condition),
                    trap,
                    fallthrough: lower_successor(
                        fallthrough,
                        next_address,
                        true,
                        address,
                        decode_context,
                        state,
                        arch,
                        config,
                        ids,
                        contexts,
                        worklist,
                        next_block_id,
                    )?,
                })
            }
            architectura_core::ControlEdgeKind::Stop => match edges.successors()[0].destination() {
                ControlDestination::Stop(stop) => Ok(Terminator::Stop {
                    reason: stop.reason(),
                }),
                _ => Err(CfgLiftError::UnsupportedControl { address }),
            },
        },
        ControlTransferInner::Call(call) => {
            // The callee is deliberately not an intraprocedural successor.
            let target = lower_successor(
                call.target(),
                next_address,
                false,
                address,
                decode_context,
                state,
                arch,
                config,
                ids,
                contexts,
                worklist,
                next_block_id,
            )?;
            let continuation = call
                .continuation()
                .map(|continuation| {
                    lower_semantic_target(
                        continuation.target(),
                        continuation.context(),
                        next_address,
                        true,
                        address,
                        decode_context,
                        state,
                        arch,
                        config,
                        ids,
                        contexts,
                        worklist,
                        next_block_id,
                    )
                })
                .transpose()?;
            Ok(Terminator::Call {
                target,
                continuation,
            })
        }
        ControlTransferInner::Repeat(_) => Err(CfgLiftError::Repeat { address }),
        ControlTransferInner::LoopLatch(_) => Err(CfgLiftError::UnsupportedControl { address }),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_successor<E, O, S: DiscoveryState, DS: DecodeArchitectureState>(
    successor: &ControlSuccessor<ValueId, ControlTarget<ValueId>, DecodeTransitionIntent>,
    next_address: u64,
    follow_direct: bool,
    source_address: u64,
    decode_context: &DecodeContext<DS>,
    state: &S,
    arch: &ArchManifest,
    config: &CfgLiftConfig,
    ids: &mut BTreeMap<DiscoveryContext<S::Key, DS>, BlockId>,
    contexts: &mut BTreeMap<BlockId, DiscoveryContext<S::Key, DS>>,
    worklist: &mut VecDeque<(DiscoveryContext<S::Key, DS>, S)>,
    next_block_id: &mut u32,
) -> Result<CfgTarget, CfgLiftError<E, O>> {
    let intent = match successor.context() {
        SuccessorDecodeContext::Next(intent) => *intent,
        SuccessorDecodeContext::Unresolved => {
            let reason = match successor.destination() {
                ControlDestination::Incomplete(target) => target.reason(),
                _ => UnresolvedControlReason::DynamicDecodeContext,
            };
            return Err(CfgLiftError::IncompleteControl {
                address: source_address,
                reason,
            });
        }
        SuccessorDecodeContext::Terminal => {
            return Err(CfgLiftError::UnsupportedControl {
                address: source_address,
            });
        }
    };
    match successor.destination() {
        ControlDestination::Target(target) => lower_semantic_target(
            target,
            &intent,
            next_address,
            follow_direct,
            source_address,
            decode_context,
            state,
            arch,
            config,
            ids,
            contexts,
            worklist,
            next_block_id,
        ),
        ControlDestination::Incomplete(target) => Err(CfgLiftError::IncompleteControl {
            address: source_address,
            reason: target.reason(),
        }),
        ControlDestination::Trap(_) | ControlDestination::Stop(_) => {
            Err(CfgLiftError::UnsupportedControl {
                address: source_address,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_semantic_target<E, O, S: DiscoveryState, DS: DecodeArchitectureState>(
    target: &ControlTarget<ValueId>,
    intent: &DecodeTransitionIntent,
    next_address: u64,
    follow_direct: bool,
    source_address: u64,
    decode_context: &DecodeContext<DS>,
    state: &S,
    arch: &ArchManifest,
    config: &CfgLiftConfig,
    ids: &mut BTreeMap<DiscoveryContext<S::Key, DS>, BlockId>,
    contexts: &mut BTreeMap<BlockId, DiscoveryContext<S::Key, DS>>,
    worklist: &mut VecDeque<(DiscoveryContext<S::Key, DS>, S)>,
    next_block_id: &mut u32,
) -> Result<CfgTarget, CfgLiftError<E, O>> {
    match target {
        ControlTarget::NextInstruction => lower_direct(
            next_address,
            *intent,
            follow_direct,
            source_address,
            decode_context,
            state,
            arch,
            config,
            ids,
            contexts,
            worklist,
            next_block_id,
        ),
        ControlTarget::Direct(address) => lower_direct(
            *address,
            *intent,
            follow_direct,
            source_address,
            decode_context,
            state,
            arch,
            config,
            ids,
            contexts,
            worklist,
            next_block_id,
        ),
        ControlTarget::Indirect(value) => {
            let (context, _) = materialize_control_context(
                *intent,
                None,
                source_address,
                decode_context,
                state,
                arch,
                config,
            )?;
            Ok(CfgTarget::Indirect {
                value: Some(BlockValue {
                    fragment: 0,
                    value: *value,
                }),
                context,
            })
        }
        _ => Err(CfgLiftError::UnsupportedControl {
            address: source_address,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_direct<E, O, S: DiscoveryState, DS: DecodeArchitectureState>(
    address: u64,
    intent: DecodeTransitionIntent,
    follow: bool,
    source_address: u64,
    decode_context: &DecodeContext<DS>,
    state: &S,
    arch: &ArchManifest,
    config: &CfgLiftConfig,
    ids: &mut BTreeMap<DiscoveryContext<S::Key, DS>, BlockId>,
    contexts: &mut BTreeMap<BlockId, DiscoveryContext<S::Key, DS>>,
    worklist: &mut VecDeque<(DiscoveryContext<S::Key, DS>, S)>,
    next_block_id: &mut u32,
) -> Result<CfgTarget, CfgLiftError<E, O>> {
    let (context, successor_decode_context) = materialize_control_context(
        intent,
        Some(address),
        source_address,
        decode_context,
        state,
        arch,
        config,
    )?;
    let decode_address = intent.normalized_direct_target(address).map_err(|source| {
        CfgLiftError::ControlContext {
            address: source_address,
            source,
        }
    })?;
    if !follow || !config.contains(decode_address) {
        return Ok(CfgTarget::Direct {
            va: decode_address,
            context,
        });
    }
    let current_mode = decode_context.cpu_mode();
    let next_mode = successor_decode_context.cpu_mode();
    let mut successor_state = state.clone();
    successor_state.enter_mode(current_mode, next_mode);
    let block = schedule(
        decode_address,
        successor_decode_context,
        successor_state,
        config.max_blocks,
        ids,
        contexts,
        worklist,
        next_block_id,
    )
    .map_err(|()| CfgLiftError::BlockLimit {
        target: decode_address,
        limit: config.max_blocks,
    })?;
    let scheduled = contexts[&block]
        .decode
        .fingerprint(arch, &config.decode_limits)
        .map_err(|error| CfgLiftError::DecodeFailed {
            address: source_address,
            source: architectura_core::MalformedDecodedInput::InvalidDecodeContext(error).into(),
        })?;
    if &scheduled != context.to() {
        return Err(CfgLiftError::UnsupportedControl {
            address: source_address,
        });
    }
    Ok(CfgTarget::Block { block, context })
}

fn materialize_control_context<E, O, S: DiscoveryState, DS: DecodeArchitectureState>(
    intent: DecodeTransitionIntent,
    direct_target: Option<u64>,
    source_address: u64,
    decode_context: &DecodeContext<DS>,
    state: &S,
    arch: &ArchManifest,
    config: &CfgLiftConfig,
) -> Result<(MaterializedDecodeEdge, DecodeContext<DS>), CfgLiftError<E, O>> {
    let dynamic_mode = if intent == DecodeTransitionIntent::Dynamic {
        Some(
            state
                .resolve_dynamic_mode(
                    decode_context.cpu_mode(),
                    direct_target.unwrap_or(source_address),
                )
                .ok_or(CfgLiftError::DynamicMode {
                    address: source_address,
                })?,
        )
    } else {
        None
    };
    materialize_decode_edge(
        decode_context,
        &DecodeContextTransition::default(),
        intent,
        direct_target,
        dynamic_mode,
        arch,
        &config.decode_limits,
    )
    .map_err(|source| CfgLiftError::ControlContext {
        address: source_address,
        source,
    })
}

#[allow(clippy::too_many_arguments)]
fn schedule<S: DiscoveryState, DS: DecodeArchitectureState>(
    address: u64,
    decode: DecodeContext<DS>,
    state: S,
    max_blocks: usize,
    ids: &mut BTreeMap<DiscoveryContext<S::Key, DS>, BlockId>,
    contexts: &mut BTreeMap<BlockId, DiscoveryContext<S::Key, DS>>,
    worklist: &mut VecDeque<(DiscoveryContext<S::Key, DS>, S)>,
    next_block_id: &mut u32,
) -> Result<BlockId, ()> {
    let context = DiscoveryContext {
        address,
        decode,
        state: state.discovery_key(),
    };
    if let Some(&block) = ids.get(&context) {
        return Ok(block);
    }
    if usize::try_from(*next_block_id).map_or(true, |count| count >= max_blocks) {
        return Err(());
    }
    let block = BlockId(*next_block_id);
    *next_block_id = next_block_id.checked_add(1).ok_or(())?;
    ids.insert(context.clone(), block);
    contexts.insert(block, context.clone());
    worklist.push_back((context, state));
    Ok(block)
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use core::any::Any;
    use std::cell::RefCell;

    use crate::x86::decode::{sem_index as x86_sem_index, IcedInsn, IcedX86Decoder};
    use architectura_core::{
        CmpOp, ControlEffect, ControlLink, ControlLinkValue, DecodeOutcome, DecodedInsn,
        EffectSpec, EnabledFeatures, FaultKind, FaultTrigger, FlowClass, ImmExpr, MicroOp,
        ModeSwitch, NoDecodeState, OperandView, SemEntry, SemProgram, SemanticFidelity,
        SemanticPathElement, SemanticProgramIdentity, SemanticProgramRevision, SemanticSite,
        Target, UnsupportedSemanticsReason,
    };

    use super::*;
    use crate::ir::Completion;

    fn x86_context(mode: CpuMode) -> DecodeContext<NoDecodeState> {
        DecodeContext::for_manifest(
            &crate::x86::X86_MANIFEST,
            mode,
            EnabledFeatures::try_from_iter(
                (0..crate::x86::X86_MANIFEST.extensions.len()).map(|id| {
                    architectura_core::DecodeFeature(
                        u16::try_from(id).expect("test manifest is small"),
                    )
                }),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    #[derive(Clone, Copy, Debug)]
    struct TestInsn {
        opcode: u8,
        address: u64,
    }

    impl InsnView for TestInsn {
        fn operand_count(&self) -> usize {
            0
        }

        fn operand(&self, _i: usize) -> OperandView {
            panic!("test instruction has no operands")
        }

        fn operand_width(&self) -> u16 {
            64
        }

        fn flow_control(&self) -> FlowClass {
            // Deliberately useless: the driver must consume callback control,
            // not reconstruct it from this classification.
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            1
        }

        fn address(&self) -> u64 {
            self.address
        }

        fn next_address(&self) -> u64 {
            self.address + 1
        }
    }

    impl DecodedInsn for TestInsn {
        type Mnemonic = u8;

        fn mnemonic(&self) -> Self::Mnemonic {
            self.opcode
        }
    }

    struct TestDecoder;

    impl Decoder for TestDecoder {
        type Insn = TestInsn;
        type State = NoDecodeState;

        fn decode(
            &self,
            bytes: &[u8],
            address: u64,
            _context: &DecodeContext<Self::State>,
        ) -> Result<DecodeOutcome<Self::Insn, Self::State>, architectura_core::DecoderFailure>
        {
            let opcode = *bytes.first().ok_or_else(|| {
                architectura_core::DecoderFailure::new(
                    architectura_core::DecoderFailureKind::TruncatedInput,
                    address,
                    0,
                )
            })?;
            Ok(DecodeOutcome::unchanged(TestInsn { opcode, address }))
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
    struct ToggleDecodeState(u8);

    impl DecodeArchitectureState for ToggleDecodeState {
        fn stable_identity(
            &self,
            limits: &ResourceLimits,
        ) -> Result<architectura_core::DecodeStateIdentity, architectura_core::DecodeContextError>
        {
            architectura_core::DecodeStateIdentity::try_new(
                "test.toggle-decode-state",
                1,
                vec![self.0],
                limits,
            )
        }
    }

    struct ToggleDecoder;

    impl Decoder for ToggleDecoder {
        type Insn = TestInsn;
        type State = ToggleDecodeState;

        fn decode(
            &self,
            bytes: &[u8],
            address: u64,
            context: &DecodeContext<Self::State>,
        ) -> Result<DecodeOutcome<Self::Insn, Self::State>, architectura_core::DecoderFailure>
        {
            let opcode = *bytes.first().ok_or_else(|| {
                architectura_core::DecoderFailure::new(
                    architectura_core::DecoderFailureKind::TruncatedInput,
                    address,
                    0,
                )
            })?;
            let transition = if context.architecture_state().0 == 0 {
                architectura_core::DecodeContextTransition::architecture_state(ToggleDecodeState(1))
            } else {
                architectura_core::DecodeContextTransition::default()
            };
            Ok(DecodeOutcome::new(TestInsn { opcode, address }, transition))
        }
    }

    #[derive(Clone, Debug)]
    struct TestState {
        key: u8,
        pending_target: Option<u64>,
        dynamic_mode: Option<CpuMode>,
    }

    impl ArchState for TestState {
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }

        fn post_instruction(&mut self) -> Option<architectura_core::PendingBranch> {
            self.pending_target
                .take()
                .map(|target| architectura_core::PendingBranch { cond: None, target })
        }
    }

    impl DiscoveryState for TestState {
        type Key = u8;

        fn discovery_key(&self) -> Self::Key {
            self.key
        }

        fn discovery_context_identity(&self) -> OriginOptional<ExternalOriginIdentity> {
            OriginOptional::Known(ExternalOriginIdentity::Typed {
                kind: "test.discovery-state".to_owned(),
                value: vec![self.key],
            })
        }

        fn enter_mode(&mut self, from: CpuMode, to: CpuMode) {
            if from != to {
                self.key = self.key.saturating_add(10);
            }
        }

        fn resolve_dynamic_mode(&self, _from: CpuMode, _at_va: u64) -> Option<CpuMode> {
            self.dynamic_mode
        }
    }

    #[test]
    fn contextual_discovery_state_composes_external_and_architecture_keys() {
        let inner = TestState {
            key: 3,
            pending_target: Some(0x4000),
            dynamic_mode: Some(CpuMode(9)),
        };
        let mut state = ContextualDiscoveryState::new(inner, String::from("epoch-a"));

        assert_eq!(state.discovery_key(), (3, String::from("epoch-a")));
        assert_eq!(
            state.resolve_dynamic_mode(CpuMode(0), 0x1000),
            Some(CpuMode(9))
        );

        let downcast = state
            .as_any_mut()
            .downcast_mut::<TestState>()
            .expect("native handlers still see the wrapped architecture state");
        downcast.key = 4;
        assert_eq!(state.discovery_key(), (4, String::from("epoch-a")));

        state.enter_mode(CpuMode(0), CpuMode(1));
        *state.context_mut() = String::from("epoch-b");
        assert_eq!(state.discovery_key(), (14, String::from("epoch-b")));
        assert_eq!(
            state.post_instruction().map(|branch| branch.target),
            Some(0x4000)
        );

        let (inner, context) = state.into_parts();
        assert_eq!(inner.key, 14);
        assert_eq!(context, "epoch-b");
    }

    #[test]
    fn contextual_discovery_identity_is_explicit_and_never_debug_inferred() {
        let inner = TestState {
            key: 3,
            pending_target: None,
            dynamic_mode: None,
        };
        let ordinary = ContextualDiscoveryState::new(inner.clone(), String::from("secret"));
        assert_eq!(
            ordinary.discovery_context_identity(),
            OriginOptional::Known(ExternalOriginIdentity::Typed {
                kind: "test.discovery-state".to_owned(),
                value: vec![3],
            })
        );

        let identity = ExternalOriginIdentity::Typed {
            kind: "consumer.code-epoch".to_owned(),
            value: vec![7],
        };
        let explicit = ContextualDiscoveryState::with_context_identity(
            inner,
            String::from("secret"),
            identity.clone(),
        );
        assert_eq!(
            explicit.discovery_context_identity(),
            OriginOptional::Known(identity)
        );
    }

    struct SliceImage {
        base: u64,
        bytes: Vec<u8>,
    }

    #[derive(Clone, Copy)]
    enum TestProviderBehavior {
        Rich,
        Conflict,
        FailDelaySlot,
    }

    struct TestOriginProvider {
        behavior: TestProviderBehavior,
        requests: RefCell<Vec<(InstructionOrigin, OriginSupplementSite)>>,
    }

    impl TestOriginProvider {
        fn new(behavior: TestProviderBehavior) -> Self {
            Self {
                behavior,
                requests: RefCell::new(Vec::new()),
            }
        }
    }

    impl OriginSupplementProvider for TestOriginProvider {
        type Error = &'static str;

        fn supplement(
            &self,
            request: crate::ir::OriginSupplementRequest<'_>,
        ) -> Result<crate::ir::OriginSupplement, Self::Error> {
            let site = request.site().expect("reachable lifting supplies a site");
            self.requests
                .borrow_mut()
                .push((request.instruction().clone(), site.clone()));
            if matches!(self.behavior, TestProviderBehavior::FailDelaySlot)
                && matches!(
                    site.placement(),
                    crate::ir::origin::OriginSupplementPlacement::DelaySlot { .. }
                )
            {
                return Err("delay-slot observation failed");
            }
            if matches!(self.behavior, TestProviderBehavior::Conflict) {
                return Ok(crate::ir::OriginSupplement::default().with_architecture(
                    OriginOptional::Known(ArchitectureIdentity::Numeric(0xffff)),
                ));
            }

            let mut occurrence = site.discovery_block().0.to_le_bytes().to_vec();
            occurrence.extend_from_slice(&site.instruction_index().to_le_bytes());
            Ok(crate::ir::OriginSupplement::default()
                .with_code_snapshot(OriginOptional::Known(ExternalOriginIdentity::Typed {
                    kind: "test.snapshot".to_owned(),
                    value: vec![0x51],
                }))
                .with_code_epoch(OriginOptional::Known(ExternalOriginIdentity::Typed {
                    kind: "test.epoch".to_owned(),
                    value: vec![0x07],
                }))
                .with_occurrence(OriginOptional::Known(ExternalOriginIdentity::Typed {
                    kind: "test.discovery-site".to_owned(),
                    value: occurrence,
                }))
                .with_observed_bytes(OriginOptional::Known(vec![
                    0xe0 | u8::try_from(site.instruction_index()).unwrap_or(0x0f),
                ]))
                .with_observation_completeness(ObservationCompleteness::Partial {
                    reason: OriginOptional::Known("provider-sampled".to_owned()),
                }))
        }
    }

    fn fragment_instruction_origin(fragment: &crate::ir::Fragment) -> &InstructionOrigin {
        let terminal = fragment
            .event_origin(crate::ir::EventId::TERMINAL)
            .expect("terminal has instruction provenance");
        fragment
            .origin_graph()
            .instruction_origin(terminal)
            .expect("origin ancestry must be valid")
            .expect("terminal must retain unambiguous instruction ancestry")
    }

    impl ImageReader for SliceImage {
        fn read_bytes(&self, va: u64, out: &mut [u8]) -> bool {
            let Ok(offset) = usize::try_from(va.wrapping_sub(self.base)) else {
                return false;
            };
            let Some(end) = offset.checked_add(out.len()) else {
                return false;
            };
            let Some(source) = self.bytes.get(offset..end) else {
                return false;
            };
            out.copy_from_slice(source);
            true
        }
    }

    fn config(base: u64, len: usize) -> CfgLiftConfig {
        CfgLiftConfig {
            address_range: Some(base..base + len as u64),
            max_instruction_bytes: 15,
            ..CfgLiftConfig::default()
        }
    }

    fn only_incompleteness(function: &Function) -> &IncompletenessRecord {
        assert_eq!(
            function.incompleteness().state(),
            crate::ir::IncompletenessState::Unresolved
        );
        let records: Vec<_> = function.incompleteness().records().collect();
        assert_eq!(records.len(), 1);
        records[0]
    }

    fn test_control(effect: ControlEffect<ValueId>) -> SemanticControl<ValueId> {
        let identity = SemanticProgramIdentity::try_new(
            "DRIVER_TEST_CALLBACK",
            SemanticProgramRevision::DEFAULT,
            &ResourceLimits::STANDARD,
        )
        .expect("test semantic identity must be valid");
        let terminal_site = SemanticSite::try_new(
            identity,
            [SemanticPathElement::Op(0)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .expect("test terminal site must be valid");
        effect
            .into_unified(
                SemanticFidelity::UNKNOWN,
                Some(terminal_site),
                &ResourceLimits::STANDARD,
                |_| None,
            )
            .expect("test control must be valid")
    }

    fn lift_test(
        insn: &TestInsn,
        ctx: &mut LiftCtx<'_, RtlEmitter>,
    ) -> Result<SemanticControl<ValueId>, &'static str> {
        if matches!(insn.opcode, 0x0f | 0x10) {
            let (timing, commits) = if insn.opcode == 0x0f {
                (
                    LinkTiming::BeforeDelaySlots,
                    DelaySlotCommitPolicy::PerInstruction,
                )
            } else {
                (
                    LinkTiming::AfterDelaySlots,
                    DelaySlotCommitPolicy::WithTransfer,
                )
            };
            let schedule =
                ControlSchedule::after_delay_slots(1, DelaySlotDisposition::Execute, commits)
                    .expect("test delayed-call schedule is valid");
            return ControlTransfer::call_target(
                ControlTarget::Direct(insn.address + 0x100),
                DecodeTransitionIntent::Preserve,
                Some((
                    ControlTarget::Direct(insn.address + 2),
                    DecodeTransitionIntent::Preserve,
                    SemanticFidelity::UNKNOWN,
                )),
                ControlLink::new(ControlLinkValue::Direct(insn.address + 2), timing),
                schedule,
                SemanticFidelity::UNKNOWN,
            )
            .map_err(|_| "invalid delayed-call fixture");
        }
        if insn.opcode == 0x11 {
            let condition = ctx.emitter.imm(1, 1);
            return ControlTransfer::branch(
                condition,
                ControlTarget::Direct(insn.address + 3),
                DecodeTransitionIntent::Preserve,
                ControlTarget::Direct(insn.address + 2),
                DecodeTransitionIntent::Preserve,
                architectura_core::ControlDelayPlan::taken_only(
                    1,
                    DelaySlotCommitPolicy::WithTransfer,
                )
                .expect("test delayed-branch schedule is valid"),
                SemanticFidelity::UNKNOWN,
            )
            .map_err(|_| "invalid delayed-branch fixture");
        }
        let effect = match insn.opcode {
            0x01 => {
                let one = ctx.emitter.imm(1, 1);
                ControlEffect::Branch {
                    cond: one,
                    taken: Target::direct(insn.address + 2),
                    fallthrough: insn.address + 1,
                    delay_slots: 0,
                    annul: AnnulRule::None,
                }
            }
            // The legacy unresolved-return fixture used to be treated as a
            // terminal. Unified control correctly classifies a missing return
            // target as incomplete, so use an explicit terminal here.
            0x02 => ControlEffect::Trap {
                kind: FaultKind::software("test.stop"),
            },
            0x03 => {
                let target = ctx.emitter.imm(0xfeed, 64);
                ControlEffect::Jump {
                    target: Target::indirect(target),
                }
            }
            0x04 => ControlEffect::Jump {
                target: Target::Direct {
                    va: insn.address + 1,
                    mode: ModeSwitch::Dynamic,
                },
            },
            0x05 => {
                static BODY: SemProgram = SemProgram::new(0, &[]);
                static LATCH: SemProgram = SemProgram::new(
                    1,
                    &[
                        MicroOp::Const {
                            dst: 0,
                            val: ImmExpr::Lit(1),
                            w: ImmExpr::Lit(1),
                        },
                        MicroOp::Return(EffectSpec::LoopLatch { cond: 0 }),
                    ],
                );
                let one = ctx.emitter.imm(1, 1);
                ControlEffect::Rep {
                    cond: one,
                    body: &BODY,
                    latch: &LATCH,
                    entry: SemEntry::native("TEST_REP"),
                }
            }
            0x06 => {
                let one = ctx.emitter.imm(1, 1);
                ControlEffect::Branch {
                    cond: one,
                    taken: Target::direct(insn.address + 2),
                    fallthrough: insn.address + 2,
                    delay_slots: 1,
                    annul: AnnulRule::None,
                }
            }
            0x07 => {
                let five = ctx.emitter.imm(5, 64);
                let five_again = ctx.emitter.imm(5, 64);
                let equal = ctx.emitter.compare(CmpOp::Eq, five, five_again);
                ControlEffect::Branch {
                    cond: equal,
                    taken: Target::direct(insn.address + 2),
                    fallthrough: insn.address + 1,
                    delay_slots: 0,
                    annul: AnnulRule::None,
                }
            }
            0x08 => ControlEffect::Call {
                target: Target::direct(insn.address + 0x100),
                return_to: insn.address + 1,
            },
            0x09 => {
                let one = ctx.emitter.imm(1, 1);
                ControlEffect::Branch {
                    cond: one,
                    taken: Target::direct(insn.address + 3),
                    fallthrough: insn.address + 2,
                    delay_slots: 1,
                    annul: AnnulRule::AnnulIfNotTaken,
                }
            }
            0x0a => {
                let one = ctx.emitter.imm(1, 1);
                ControlEffect::Branch {
                    cond: one,
                    taken: Target::direct(insn.address + 1),
                    fallthrough: insn.address + 2,
                    delay_slots: 1,
                    annul: AnnulRule::AnnulIfNotTaken,
                }
            }
            0x0b => ControlEffect::Jump {
                target: Target::Direct {
                    va: insn.address + 1,
                    mode: ModeSwitch::To(crate::x86::PROT32),
                },
            },
            0x0c => ControlEffect::Jump {
                target: Target::Direct {
                    va: insn.address + 3,
                    mode: ModeSwitch::AddressBit {
                        bit: 0,
                        set: crate::x86::PROT32,
                        clear: crate::x86::REAL16,
                    },
                },
            },
            0x0d => ControlEffect::Jump {
                target: Target::Direct {
                    va: insn.address,
                    mode: ModeSwitch::To(crate::x86::PROT32),
                },
            },
            0x0e => {
                ctx.emitter.fault(FaultKind::software("test.delay-slot"));
                ControlEffect::FallThrough
            }
            _ => ControlEffect::FallThrough,
        };
        let control = test_control(effect);
        if let Some(parent) = control
            .repeat()
            .and_then(|repeat| repeat.body().parent_site.as_ref())
        {
            ctx.emitter
                .set_terminal_semantic_site(Some(parent.as_ref()));
        }
        Ok(control)
    }

    fn lift_state_test(
        insn: &TestInsn,
        ctx: &mut LiftCtx<'_, RtlEmitter>,
    ) -> Result<SemanticControl<ValueId>, &'static str> {
        let state = ctx
            .arch_state
            .as_any_mut()
            .downcast_mut::<TestState>()
            .ok_or("wrong test state")?;
        let effect = match insn.opcode {
            0x20 => {
                let one = ctx.emitter.imm(1, 1);
                ControlEffect::Branch {
                    cond: one,
                    taken: Target::direct(insn.address + 1),
                    fallthrough: insn.address + 2,
                    delay_slots: 0,
                    annul: AnnulRule::None,
                }
            }
            0x21 => {
                state.key = 1;
                ControlEffect::Jump {
                    target: Target::direct(insn.address + 2),
                }
            }
            0x22 => {
                state.key = 2;
                ControlEffect::Jump {
                    target: Target::direct(insn.address + 1),
                }
            }
            0x31 => {
                state.key = 5;
                ControlEffect::FallThrough
            }
            0x32 => {
                let one = ctx.emitter.imm(1, 1);
                ControlEffect::Branch {
                    cond: one,
                    taken: Target::direct(insn.address + 3),
                    fallthrough: insn.address + 2,
                    delay_slots: 1,
                    annul: AnnulRule::AnnulIfNotTaken,
                }
            }
            0x0b => ControlEffect::Jump {
                target: Target::Direct {
                    va: insn.address + 1,
                    mode: ModeSwitch::To(crate::x86::PROT32),
                },
            },
            0x04 => ControlEffect::Jump {
                target: Target::Direct {
                    va: insn.address + 1,
                    mode: ModeSwitch::Dynamic,
                },
            },
            0x02 => ControlEffect::Trap {
                kind: FaultKind::software("test.stop"),
            },
            _ => ControlEffect::FallThrough,
        };
        Ok(test_control(effect))
    }

    #[test]
    fn state_key_context_clones_same_address_and_mode() {
        let base = 0x4600;
        let image = SliceImage {
            base,
            bytes: vec![0x20, 0x21, 0x22, 0x02],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateful(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            TestState {
                key: 0,
                pending_target: None,
                dynamic_mode: None,
            },
            &config(base, 4),
            lift_state_test,
        )
        .unwrap();

        let common = outcome
            .contexts
            .values()
            .filter(|context| context.address == base + 3)
            .collect::<Vec<_>>();
        assert_eq!(common.len(), 2);
        assert!(common.iter().any(|context| context.state == 1));
        assert!(common.iter().any(|context| context.state == 2));
    }

    #[test]
    fn origin_provider_distinguishes_repeated_pc_context_clones_and_retains_partial_bytes() {
        let base = 0x4620;
        let image = SliceImage {
            base,
            bytes: vec![0x20, 0x21, 0x22, 0x02],
        };
        let provider = TestOriginProvider::new(TestProviderBehavior::Rich);
        let outcome = lift_reachable_stateful_with_origin_provider(
            &TestDecoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            TestState {
                key: 0,
                pending_target: None,
                dynamic_mode: None,
            },
            &config(base, 4),
            &provider,
            lift_state_test,
        )
        .unwrap();

        let clone_blocks = outcome
            .contexts
            .iter()
            .filter_map(|(block, context)| (context.address == base + 3).then_some(*block))
            .collect::<Vec<_>>();
        assert_eq!(clone_blocks.len(), 2);
        let mut occurrences = Vec::new();
        for block in clone_blocks {
            let fragment = &outcome.function.block(block).unwrap().fragments[0];
            let origin = fragment_instruction_origin(fragment);
            assert_eq!(origin.exact_bytes, OriginOptional::Known(vec![0x02]));
            assert_eq!(origin.observed_bytes, OriginOptional::Known(vec![0xe0]));
            assert_eq!(
                origin.observation_completeness,
                ObservationCompleteness::Partial {
                    reason: OriginOptional::Known("provider-sampled".to_owned())
                }
            );
            assert!(matches!(origin.code_snapshot, OriginOptional::Known(_)));
            assert!(matches!(origin.code_epoch, OriginOptional::Known(_)));
            let OriginOptional::Known(ExternalOriginIdentity::Typed { value, .. }) =
                &origin.occurrence
            else {
                panic!("provider occurrence identity must be retained")
            };
            occurrences.push(value.clone());
        }
        assert_ne!(occurrences[0], occurrences[1]);

        let clone_requests = provider
            .requests
            .borrow()
            .iter()
            .filter(|(origin, _)| origin.address == OriginOptional::Known(base + 3))
            .map(|(_, site)| site.discovery_context().clone())
            .collect::<Vec<_>>();
        assert!(
            clone_requests.contains(&OriginOptional::Known(ExternalOriginIdentity::Typed {
                kind: "test.discovery-state".to_owned(),
                value: vec![1]
            }))
        );
        assert!(
            clone_requests.contains(&OriginOptional::Known(ExternalOriginIdentity::Typed {
                kind: "test.discovery-state".to_owned(),
                value: vec![2]
            }))
        );
    }

    #[test]
    fn origin_provider_receives_delay_slot_site_and_enriches_slot_origin() {
        let base = 0x4650;
        let image = SliceImage {
            base,
            bytes: vec![0x06, 0x00, 0x02],
        };
        let provider = TestOriginProvider::new(TestProviderBehavior::Rich);
        let outcome = lift_reachable_stateless_with_origin_provider(
            &TestDecoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 3),
            &provider,
            lift_test,
        )
        .unwrap();
        let slot = &outcome.function.block(BlockId(0)).unwrap().fragments[1];
        let origin = fragment_instruction_origin(slot);
        assert_eq!(origin.exact_bytes, OriginOptional::Known(vec![0x00]));
        assert_eq!(origin.observed_bytes, OriginOptional::Known(vec![0xe1]));
        assert!(provider.requests.borrow().iter().any(|(_, site)| {
            site.discovery_block() == BlockId(0)
                && site.instruction_index() == 1
                && matches!(
                    site.placement(),
                    crate::ir::origin::OriginSupplementPlacement::DelaySlot {
                        head_address,
                        index: 0
                    } if head_address == base
                )
        }));
    }

    #[test]
    fn origin_provider_conflicts_and_delay_failures_commit_no_partial_instruction() {
        let base = 0x4670;
        let conflict = TestOriginProvider::new(TestProviderBehavior::Conflict);
        let failure = lift_reachable_stateless_with_origin_provider(
            &TestDecoder,
            &SliceImage {
                base,
                bytes: vec![0x00],
            },
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            &conflict,
            lift_test,
        )
        .unwrap_err();
        assert!(matches!(
            *failure.error,
            CfgLiftError::OriginSupplement {
                source: OriginGraphError::OriginSupplementConflict { .. },
                ..
            }
        ));
        assert!(failure.function.blocks().is_empty());
        assert_eq!(failure.stats.instructions, 0);

        let delay_failure = TestOriginProvider::new(TestProviderBehavior::FailDelaySlot);
        let failure = lift_reachable_stateless_with_origin_provider(
            &TestDecoder,
            &SliceImage {
                base,
                bytes: vec![0x06, 0x00, 0x02],
            },
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 3),
            &delay_failure,
            lift_test,
        )
        .unwrap_err();
        assert!(matches!(
            *failure.error,
            CfgLiftError::OriginProvider {
                address,
                source: "delay-slot observation failed"
            } if address == base + 1
        ));
        assert!(failure.function.blocks().is_empty());
        assert_eq!(failure.stats.instructions, 0);
    }

    #[test]
    fn origin_provider_evidence_survives_a_later_architecture_failure() {
        let base = 0x4680;
        let provider = TestOriginProvider::new(TestProviderBehavior::Rich);
        let failure = lift_reachable_stateless_with_origin_provider(
            &TestDecoder,
            &SliceImage {
                base,
                bytes: vec![0x00],
            },
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            &provider,
            |_, _| Err::<SemanticControl<ValueId>, _>("callback rejected instruction"),
        )
        .unwrap_err();

        assert!(matches!(
            *failure.error,
            CfgLiftError::Architecture {
                address,
                source: "callback rejected instruction"
            } if address == base
        ));
        assert!(failure.function.blocks().is_empty());
        assert_eq!(failure.stats.instructions, 0);
        let record = only_incompleteness(&failure.function);
        assert_eq!(record.exact_bytes, OriginOptional::Known(vec![0x00]));
        assert_eq!(record.observed_bytes, OriginOptional::Known(vec![0xe0]));
        assert_eq!(
            record.observation_completeness,
            ObservationCompleteness::Partial {
                reason: OriginOptional::Known("provider-sampled".to_owned())
            }
        );
    }

    #[test]
    fn decoder_state_keys_same_bytes_and_address_and_reaches_provenance() {
        let base = 0x4640;
        let image = SliceImage {
            base,
            bytes: vec![0x00],
        };
        let entry_decode_context = DecodeContext::for_manifest(
            &crate::x86::X86_MANIFEST,
            crate::x86::LONG64,
            EnabledFeatures::empty(),
            ToggleDecodeState(0),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let outcome = lift_reachable_stateful(
            &ToggleDecoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            entry_decode_context,
            NoState,
            &config(base, 1),
            |insn, _ctx| {
                Ok::<_, &'static str>(test_control(ControlEffect::Jump {
                    target: Target::direct(insn.address()),
                }))
            },
        )
        .unwrap();

        assert_eq!(outcome.stats.instructions, 2);
        assert_eq!(outcome.contexts.len(), 2);
        let mut observed_states = Vec::new();
        for (block, context) in &outcome.contexts {
            assert_eq!(context.address, base);
            let state = context.decode.architecture_state().0;
            observed_states.push(state);

            let fragment = &outcome.function.block(*block).unwrap().fragments[0];
            let origin = fragment.event_origin(crate::ir::EventId::TERMINAL).unwrap();
            let crate::ir::OriginNodeKind::Instruction(instruction) =
                &fragment.origin_graph().node(origin).unwrap().kind
            else {
                panic!("decoded instruction must retain its typed decode context")
            };
            let OriginOptional::Known(identity) = &instruction.decode_context else {
                panic!("decoded instruction must retain a known decode context")
            };
            assert_eq!(identity.architecture_state().value(), &[state]);
        }
        observed_states.sort_unstable();
        assert_eq!(observed_states, [0, 1]);
    }

    #[test]
    fn state_handles_known_and_dynamic_mode_transitions() {
        for (opcode, dynamic_mode) in [(0x0b, None), (0x04, Some(crate::x86::PROT32))] {
            let base = 0x4680;
            let image = SliceImage {
                base,
                bytes: vec![opcode, 0x02],
            };
            let decoder = TestDecoder;
            let outcome = lift_reachable_stateful(
                &decoder,
                &image,
                &crate::x86::X86_MANIFEST,
                base,
                x86_context(crate::x86::LONG64),
                TestState {
                    key: 1,
                    pending_target: None,
                    dynamic_mode,
                },
                &config(base, 2),
                lift_state_test,
            )
            .unwrap();
            assert!(outcome.contexts.values().any(|context| {
                context.address == base + 1
                    && context.decode.cpu_mode() == crate::x86::PROT32
                    && context.state == 11
            }));
        }
    }

    #[test]
    fn post_instruction_branch_is_materialized() {
        let base = 0x46c0;
        let image = SliceImage {
            base,
            bytes: vec![0x00, 0x02, 0x02],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateful(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            TestState {
                key: 0,
                pending_target: Some(base + 2),
                dynamic_mode: None,
            },
            &config(base, 3),
            lift_state_test,
        )
        .unwrap();
        assert!(matches!(
            outcome.function.block(BlockId(0)).unwrap().terminator,
            Terminator::Jump(CfgTarget::Block { block: target, .. })
                if outcome.function.block(target).unwrap().start_address == base + 2
        ));
    }

    #[test]
    fn annulled_delay_slot_state_only_reaches_taken_successor() {
        let base = 0x46e0;
        let image = SliceImage {
            base,
            bytes: vec![0x32, 0x31, 0x02, 0x02],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateful(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            TestState {
                key: 0,
                pending_target: None,
                dynamic_mode: None,
            },
            &config(base, 4),
            lift_state_test,
        )
        .unwrap();
        assert!(outcome
            .contexts
            .values()
            .any(|context| context.address == base + 2 && context.state == 0));
        assert!(outcome
            .contexts
            .values()
            .any(|context| context.address == base + 3 && context.state == 5));
        assert!(outcome
            .contexts
            .values()
            .any(|context| { context.address == base + 1 && context.state == 0 }));
    }

    #[test]
    fn callback_materializes_branch_and_reachable_blocks() {
        let base = 0x1000;
        let image = SliceImage {
            base,
            bytes: vec![0x07, 0x02, 0x02],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 3),
            lift_test,
        )
        .unwrap();

        assert_eq!(outcome.stats.instructions, 3);
        assert_eq!(outcome.function.completion, Completion::Complete);
        let entry = outcome.function.block(BlockId(0)).unwrap();
        assert!(matches!(
            entry.terminator,
            Terminator::Branch {
                condition: Some(_),
                taken: CfgTarget::Block { .. },
                fallthrough: CfgTarget::Block { .. },
            }
        ));
        assert_eq!(entry.fragments[0].external_roots.len(), 1);
        let fragment = &entry.fragments[0];
        let origin = fragment
            .event_origin(crate::ir::EventId::TERMINAL)
            .expect("lifted terminal has an origin");
        let crate::ir::OriginNodeKind::Instruction(instruction) =
            &fragment.origin_graph().node(origin).unwrap().kind
        else {
            panic!("ordinary lifted instruction must retain instruction origin")
        };
        assert_eq!(
            instruction.architecture,
            crate::ir::OriginOptional::Known(crate::ir::ArchitectureIdentity::NumericNamed {
                id: crate::x86::X86_MANIFEST.id.0,
                name: crate::x86::X86_MANIFEST.name.to_owned(),
            })
        );
        assert_eq!(
            instruction.exact_bytes,
            crate::ir::OriginOptional::Known(vec![0x07])
        );
        assert_eq!(
            instruction.decode_context,
            crate::ir::OriginOptional::Known(
                x86_context(crate::x86::LONG64)
                    .fingerprint(&crate::x86::X86_MANIFEST, &ResourceLimits::STANDARD)
                    .unwrap()
            )
        );
    }

    #[test]
    fn indirect_target_is_lossless_and_rooted() {
        let base = 0x2000;
        let image = SliceImage {
            base,
            bytes: vec![0x03],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            lift_test,
        )
        .unwrap();
        let entry = outcome.function.block(BlockId(0)).unwrap();
        assert!(matches!(
            entry.terminator,
            Terminator::Jump(CfgTarget::Indirect { value: Some(_), .. })
        ));
        assert_eq!(entry.fragments[0].external_roots.len(), 1);
    }

    #[test]
    fn scope_widening_uses_a_fresh_discovery_and_materializes_the_exit() {
        let base = 0x3000;
        let image = SliceImage {
            base,
            bytes: vec![0x00, 0x02],
        };
        let decoder = TestDecoder;
        let narrow = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            lift_test,
        )
        .unwrap();
        assert!(matches!(
            narrow.function.block(BlockId(0)).unwrap().terminator,
            Terminator::Jump(CfgTarget::Direct {
                va,
                ..
            }) if va == base + 1
        ));
        assert_eq!(narrow.stats.instructions, 1);
        assert_eq!(narrow.function.completion(), Completion::Complete);

        // Widening is a new discovery, not mutation or resumption of the
        // already-complete narrow-scope function.
        let wide = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 2),
            lift_test,
        )
        .unwrap();
        assert_eq!(wide.stats.instructions, 2);
        assert_eq!(wide.function.blocks().len(), 2);
        let Terminator::Jump(CfgTarget::Block {
            block: successor, ..
        }) = wide.function.block(BlockId(0)).unwrap().terminator
        else {
            panic!("wider scope must schedule the formerly external exit")
        };
        assert_eq!(
            wide.function.block(successor).unwrap().start_address,
            base + 1
        );

        assert!(matches!(
            narrow.function.block(BlockId(0)).unwrap().terminator,
            Terminator::Jump(CfgTarget::Direct { va, .. }) if va == base + 1
        ));
    }

    #[test]
    fn external_call_and_continuation_remain_lossless() {
        let base = 0x3800;
        let image = SliceImage {
            base,
            bytes: vec![0x08],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            lift_test,
        )
        .unwrap();
        assert!(matches!(
            outcome.function.block(BlockId(0)).unwrap().terminator,
            Terminator::Call {
                target: CfgTarget::Direct {
                    va: callee,
                    ..
                },
                continuation: Some(CfgTarget::Direct {
                    va: return_to,
                    ..
                }),
            } if callee == base + 0x100 && return_to == base + 1
        ));
    }

    #[test]
    fn dynamic_mode_returns_incomplete_partial_function() {
        let base = 0x4000;
        let image = SliceImage {
            base,
            bytes: vec![0x04, 0x02],
        };
        let decoder = TestDecoder;
        let failure = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 2),
            lift_test,
        )
        .unwrap_err();
        assert_eq!(failure.function.completion, Completion::Incomplete);
        assert!(matches!(*failure.error, CfgLiftError::DynamicMode { .. }));
        let record = only_incompleteness(&failure.function);
        assert_eq!(record.reason, IncompletenessReason::DynamicMode);
        assert!(matches!(
            record.frontiers()[0].target,
            FrontierTarget::DynamicMode { at } if at == base
        ));
    }

    #[test]
    fn known_mode_switches_are_followed_and_key_block_identity() {
        for (opcode, expected_address) in [(0x0b, 0x4701), (0x0c, 0x4702)] {
            let base = 0x4700;
            let image = SliceImage {
                base,
                bytes: vec![opcode, 0x02, 0x02],
            };
            let decoder = TestDecoder;
            let outcome = lift_reachable_stateless(
                &decoder,
                &image,
                &crate::x86::X86_MANIFEST,
                base,
                x86_context(crate::x86::LONG64),
                &config(base, 3),
                lift_test,
            )
            .unwrap();
            let Terminator::Jump(CfgTarget::Block { block: target, .. }) =
                outcome.function.block(BlockId(0)).unwrap().terminator
            else {
                panic!("known mode switch was not followed")
            };
            let target = outcome.function.block(target).unwrap();
            assert_eq!(target.start_address, expected_address);
            assert_eq!(target.mode, Some(crate::x86::PROT32));
        }
    }

    #[test]
    fn same_address_in_distinct_modes_has_distinct_blocks() {
        let base = 0x4780;
        let image = SliceImage {
            base,
            bytes: vec![0x0d],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            lift_test,
        )
        .unwrap();
        assert_eq!(outcome.function.blocks.len(), 2);
        let entry = outcome.function.block(BlockId(0)).unwrap();
        let Terminator::Jump(CfgTarget::Block {
            block: switched, ..
        }) = entry.terminator
        else {
            panic!("mode switch did not produce an internal successor")
        };
        let switched = outcome.function.block(switched).unwrap();
        assert_eq!(entry.start_address, switched.start_address);
        assert_eq!(entry.mode, Some(crate::x86::LONG64));
        assert_eq!(switched.mode, Some(crate::x86::PROT32));
        assert!(matches!(
            switched.terminator,
            Terminator::Jump(CfgTarget::Block { block: target, .. }) if target == switched.id
        ));
    }

    #[test]
    fn repeat_expands_to_preheader_body_latch_and_backedge() {
        let base = 0x4800;
        let image = SliceImage {
            base,
            bytes: vec![0x05, 0x02],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 2),
            lift_test,
        )
        .unwrap();

        assert_eq!(outcome.stats.instructions, 2);
        assert_eq!(outcome.stats.bytes, 2);
        let head = outcome.function.block(BlockId(0)).unwrap();
        let Terminator::Branch {
            condition: Some(_),
            taken: CfgTarget::Block { block: body, .. },
            fallthrough: CfgTarget::Block { block: exit, .. },
        } = head.terminator
        else {
            panic!("repeat head was not expanded into a conditional preheader")
        };
        let body_block = outcome.function.block(body).unwrap();
        assert_eq!(body_block.start_address, base);
        assert_eq!(body_block.fragments.len(), 2);
        assert!(matches!(
            body_block.fragments[0].nodes.last(),
            Some(crate::ir::Node::Commit)
        ));
        assert!(matches!(
            body_block.terminator,
            Terminator::Branch {
                condition: Some(BlockValue { fragment: 1, .. }),
                taken: CfgTarget::Block { block: backedge, .. },
                fallthrough: CfgTarget::Block { block: done, .. },
            } if backedge == body && done == exit
        ));
        assert_eq!(
            outcome.function.block(exit).unwrap().start_address,
            base + 1
        );
    }

    #[test]
    fn non_annulled_delay_slot_is_expanded_with_commit_region() {
        let base = 0x4900;
        let image = SliceImage {
            base,
            bytes: vec![0x06, 0x00, 0x02],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 3),
            lift_test,
        )
        .unwrap();
        assert_eq!(outcome.stats.instructions, 3);
        assert_eq!(outcome.stats.bytes, 3);
        let entry = outcome.function.block(BlockId(0)).unwrap();
        assert_eq!(entry.fragments.len(), 2);
        assert_eq!(
            entry.fragments[0].transaction_region,
            entry.fragments[1].transaction_region
        );
        assert!(entry.fragments[0].transaction_region.is_some());
        assert!(entry
            .fragments
            .iter()
            .all(|fragment| matches!(fragment.nodes.last(), Some(crate::ir::Node::Commit))));

        assert_eq!(outcome.function.ordered_bundles().len(), 1);
        let bundle = outcome.function.ordered_bundles().values().next().unwrap();
        assert_eq!(bundle.annul(), Some(AnnulRule::None));
        assert_eq!(
            bundle.link_state_timing(),
            Some(crate::ir::BundleLinkStateTiming::NotApplicable)
        );
        assert_eq!(
            bundle.commit_policy,
            crate::ir::BundleCommitPolicy::PerMember
        );
        assert_eq!(bundle.members.len(), 2);
        assert_eq!(bundle.members[0].role, crate::ir::BundleMemberRole::Head);
        assert_eq!(
            bundle.members[1].role,
            crate::ir::BundleMemberRole::DelaySlot { index: 0 }
        );
        assert!(bundle
            .members
            .iter()
            .all(|member| member.guard == crate::ir::BundleGuardRelation::Always));
        assert_eq!(bundle.members[0].site.block, BlockId(0));
        assert_eq!(bundle.members[1].site.block, BlockId(0));
        assert_eq!(bundle.members[0].site.fragment, 0);
        assert_eq!(bundle.members[1].site.fragment, 1);
        assert_eq!(bundle.commit, bundle.members[1].checkpoint.unwrap());
        assert_eq!(
            bundle.final_transfer,
            crate::ir::EventSite {
                block: BlockId(0),
                fragment: 0,
                event: crate::ir::EventId::TERMINAL,
            }
        );
    }

    #[test]
    fn delayed_calls_preserve_link_timing_and_transfer_commit_policy_end_to_end() {
        for (base, opcode, expected_timing, expected_policy) in [
            (
                0x49_20,
                0x0f,
                crate::ir::BundleLinkStateTiming::BeforeMembers,
                DelaySlotCommitPolicy::PerInstruction,
            ),
            (
                0x49_30,
                0x10,
                crate::ir::BundleLinkStateTiming::AfterMembers,
                DelaySlotCommitPolicy::WithTransfer,
            ),
        ] {
            let image = SliceImage {
                base,
                bytes: vec![opcode, 0x00, 0x02],
            };
            let outcome = lift_reachable_stateless(
                &TestDecoder,
                &image,
                &crate::x86::X86_MANIFEST,
                base,
                x86_context(crate::x86::LONG64),
                &config(base, 3),
                lift_test,
            )
            .unwrap();

            assert_eq!(outcome.stats.instructions, 3);
            assert_eq!(outcome.stats.bytes, 3);
            let entry = outcome.function.block(BlockId(0)).unwrap();
            assert_eq!(entry.fragments.len(), 2);
            assert!(matches!(
                entry.terminator,
                Terminator::Call {
                    target: CfgTarget::Direct { va: target, .. },
                    continuation: Some(CfgTarget::Block { block, .. }),
                } if target == base + 0x100
                    && outcome.function.block(block).unwrap().start_address == base + 2
            ));
            assert_eq!(
                entry.fragments[0].transaction_region,
                entry.fragments[1].transaction_region
            );
            assert!(entry.fragments[0].transaction_region.is_some());

            let head_commits = entry.fragments[0]
                .nodes
                .iter()
                .filter(|node| matches!(node, crate::ir::Node::Commit))
                .count();
            let slot_commits = entry.fragments[1]
                .nodes
                .iter()
                .filter(|node| matches!(node, crate::ir::Node::Commit))
                .count();
            assert_eq!(
                (head_commits, slot_commits),
                if expected_policy == DelaySlotCommitPolicy::PerInstruction {
                    (1, 1)
                } else {
                    (0, 1)
                }
            );

            let bundle = outcome.function.ordered_bundles().values().next().unwrap();
            assert_eq!(bundle.predicate(), None);
            assert_eq!(bundle.annul(), Some(AnnulRule::None));
            assert_eq!(bundle.link_state_timing(), Some(expected_timing));
            assert_eq!(bundle.commit_policy, expected_policy.into());
            assert_eq!(bundle.members.len(), 2);
            assert_eq!(bundle.members[0].checkpoint.is_some(), head_commits == 1);
            assert_eq!(bundle.commit, bundle.members[1].checkpoint.unwrap());
        }
    }

    #[test]
    fn delayed_call_slot_fault_retains_its_exact_precommit_site() {
        let base = 0x49_40;
        let outcome = lift_reachable_stateless(
            &TestDecoder,
            &SliceImage {
                base,
                bytes: vec![0x10, 0x0e, 0x02],
            },
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 3),
            lift_test,
        )
        .unwrap();

        let bundle = outcome.function.ordered_bundles().values().next().unwrap();
        assert_eq!(
            bundle.link_state_timing(),
            Some(crate::ir::BundleLinkStateTiming::AfterMembers)
        );
        assert_eq!(
            bundle.commit_policy,
            crate::ir::BundleCommitPolicy::WithFinalTransfer
        );
        let slot = &bundle.members[1];
        let [fault] = slot.fault_events.as_slice() else {
            panic!("delayed-call slot must retain one fault site")
        };
        let fault_ordinal = outcome
            .function
            .resolve_event(*fault)
            .unwrap()
            .identity
            .ordinal;
        let commit_ordinal = outcome
            .function
            .resolve_event(slot.checkpoint.unwrap())
            .unwrap()
            .identity
            .ordinal;
        assert!(matches!(
            outcome.function.resolve_event(*fault).unwrap().operation,
            crate::ir::EventOperation::Node(crate::ir::Node::Fault { kind })
                if *kind == FaultKind::software("test.delay-slot")
        ));
        assert!(fault_ordinal < commit_ordinal);
    }

    #[test]
    fn annulled_with_transfer_delay_commit_is_rejected_without_partial_cfg_state() {
        let base = 0x49_50;
        let failure = lift_reachable_stateless(
            &TestDecoder,
            &SliceImage {
                base,
                bytes: vec![0x11, 0x00, 0x02, 0x02],
            },
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 4),
            lift_test,
        )
        .unwrap_err();

        assert!(matches!(
            *failure.error,
            CfgLiftError::UnsupportedControl { address } if address == base
        ));
        assert_eq!(failure.stats.instructions, 0);
        assert_eq!(failure.stats.bytes, 0);
        assert!(failure.function.blocks().is_empty());
        assert!(failure.function.ordered_bundles().is_empty());
        assert_eq!(failure.function.completion(), Completion::Incomplete);
    }

    #[test]
    fn taken_only_annulled_slot_is_a_context_cloned_block() {
        let base = 0x4a00;
        let image = SliceImage {
            base,
            bytes: vec![0x09, 0x00, 0x02, 0x02],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 4),
            lift_test,
        )
        .unwrap();

        assert_eq!(outcome.stats.instructions, 4);
        assert_eq!(outcome.stats.bytes, 4);
        assert_eq!(outcome.function.blocks.len(), 4);
        let entry = outcome.function.block(BlockId(0)).unwrap();
        let Terminator::Branch {
            condition: Some(_),
            taken: CfgTarget::Block { block: slot, .. },
            fallthrough: CfgTarget::Block {
                block: not_taken, ..
            },
        } = entry.terminator
        else {
            panic!("annulled branch did not retain conditional control")
        };
        let slot = outcome.function.block(slot).unwrap();
        assert_eq!(slot.start_address, base + 1);
        assert_eq!(slot.fragments.len(), 1);
        assert!(matches!(
            slot.fragments[0].nodes.last(),
            Some(crate::ir::Node::Commit)
        ));
        assert!(slot.fragments[0].transaction_region.is_some());
        let Terminator::Jump(CfgTarget::Block { block: taken, .. }) = slot.terminator else {
            panic!("slot block did not continue to the taken target")
        };
        assert_eq!(
            outcome.function.block(not_taken).unwrap().start_address,
            base + 2
        );
        assert_eq!(
            outcome.function.block(taken).unwrap().start_address,
            base + 3
        );

        assert_eq!(outcome.function.ordered_bundles().len(), 1);
        let bundle = outcome.function.ordered_bundles().values().next().unwrap();
        assert_eq!(bundle.annul(), Some(AnnulRule::AnnulIfNotTaken));
        assert_eq!(bundle.members.len(), 2);
        assert_eq!(bundle.members[0].role, crate::ir::BundleMemberRole::Head);
        assert_eq!(
            bundle.members[1].role,
            crate::ir::BundleMemberRole::DelaySlot { index: 0 }
        );
        assert_eq!(
            bundle.members[1].guard,
            crate::ir::BundleGuardRelation::PredicateTrue
        );
        assert_eq!(bundle.members[0].site.block, BlockId(0));
        assert_eq!(bundle.members[1].site.block, slot.id);
        assert_eq!(bundle.commit, bundle.members[1].checkpoint.unwrap());
    }

    #[test]
    fn faulting_delay_slots_retain_exact_fault_sites_in_both_annul_modes() {
        for (base, bytes, annul) in [
            (0x4c00, vec![0x06, 0x0e, 0x02], AnnulRule::None),
            (
                0x4d00,
                vec![0x09, 0x0e, 0x02, 0x02],
                AnnulRule::AnnulIfNotTaken,
            ),
        ] {
            let decoder = TestDecoder;
            let outcome = lift_reachable_stateless(
                &decoder,
                &SliceImage {
                    base,
                    bytes: bytes.clone(),
                },
                &crate::x86::X86_MANIFEST,
                base,
                x86_context(crate::x86::LONG64),
                &config(base, bytes.len()),
                lift_test,
            )
            .unwrap();

            let bundle = outcome.function.ordered_bundles().values().next().unwrap();
            assert_eq!(bundle.annul(), Some(annul));
            let slot = &bundle.members[1];
            let [fault] = slot.fault_events.as_slice() else {
                panic!("delay slot must retain one exact fault site")
            };
            let event = outcome.function.resolve_fault_event(*fault).unwrap();
            assert!(matches!(
                event.operation,
                crate::ir::EventOperation::Node(crate::ir::Node::Fault { kind })
                    if *kind == FaultKind::software("test.delay-slot")
            ));
            let checkpoint = slot.checkpoint.unwrap();
            let fault_ordinal = outcome
                .function
                .resolve_event(*fault)
                .unwrap()
                .identity
                .ordinal;
            let checkpoint_ordinal = outcome
                .function
                .resolve_event(checkpoint)
                .unwrap()
                .identity
                .ordinal;
            assert!(fault_ordinal < checkpoint_ordinal);
        }
    }

    #[test]
    fn annulled_slot_clone_is_distinct_from_ordinary_entry_at_same_va() {
        let base = 0x4b00;
        let image = SliceImage {
            base,
            bytes: vec![0x0a, 0x00, 0x02],
        };
        let decoder = TestDecoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 3),
            lift_test,
        )
        .unwrap();

        let entry = outcome.function.block(BlockId(0)).unwrap();
        let Terminator::Branch {
            taken: CfgTarget::Block { block: clone, .. },
            ..
        } = entry.terminator
        else {
            panic!("annulled branch did not target its slot clone")
        };
        let clone = outcome.function.block(clone).unwrap();
        let Terminator::Jump(CfgTarget::Block {
            block: ordinary, ..
        }) = clone.terminator
        else {
            panic!("slot clone did not branch to ordinary target instance")
        };
        assert_ne!(clone.id, ordinary);
        assert_eq!(clone.start_address, base + 1);
        assert_eq!(
            outcome.function.block(ordinary).unwrap().start_address,
            base + 1
        );
    }

    #[test]
    fn instruction_limit_keeps_partial_cfg_incomplete() {
        let base = 0x5000;
        let image = SliceImage {
            base,
            bytes: vec![0x00, 0x02],
        };
        let decoder = TestDecoder;
        let mut cfg = config(base, 2);
        cfg.max_instructions = 1;
        let failure = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &cfg,
            lift_test,
        )
        .unwrap_err();
        assert!(!failure.is_resumable());
        assert_eq!(
            failure.snapshot.disposition,
            CfgLiftSnapshotDisposition::DiagnosticOnly
        );
        assert_eq!(failure.snapshot.address_scope, cfg.address_range);
        assert!(matches!(
            failure.error.as_ref(),
            CfgLiftError::InstructionLimit { .. }
        ));
        assert_eq!(failure.stats.instructions, 1);
        assert_eq!(failure.function.completion, Completion::Incomplete);
        assert_eq!(failure.stats.blocks, 1);
        assert_eq!(failure.function.blocks().len(), 2);
        failure
            .function
            .validate()
            .expect("diagnostic frontier closes the partial CFG structurally");

        let entry = failure.function.block(BlockId(0)).unwrap();
        let Terminator::Jump(CfgTarget::Block {
            block: frontier, ..
        }) = entry.terminator
        else {
            panic!("the decoded prefix must retain its scheduled successor")
        };
        let frontier = failure.function.block(frontier).unwrap();
        assert_eq!(frontier.start_address, base + 1);
        assert!(frontier.fragments.is_empty());
        assert!(matches!(frontier.terminator, Terminator::Unreachable));
        assert!(failure.function.is_block_provisional(frontier.id));

        let record = only_incompleteness(&failure.function);
        assert_eq!(record.reason, IncompletenessReason::Resource);
        assert_eq!(record.failing_address, base + 1);

        let mut diagnostic = failure.function;
        let block_count = diagnostic.blocks().len();
        assert!(matches!(
            diagnostic.mark_complete(),
            Err(FunctionError::UnresolvedIncompleteness(_))
        ));
        assert_eq!(diagnostic.completion(), Completion::Incomplete);
        assert_eq!(diagnostic.blocks().len(), block_count);
    }

    #[test]
    fn provisional_default_unreachable_requires_an_explicit_seal() {
        let block_id = BlockId(0);
        let mut provisional = Function::new(block_id);
        provisional.insert_provisional_block(BasicBlock::new(block_id, 0x5080));

        assert!(provisional.is_block_provisional(block_id));
        assert!(matches!(
            provisional.mark_complete(),
            Err(FunctionError::ProvisionalTerminator(id)) if id == block_id
        ));
        assert_eq!(provisional.completion(), Completion::Incomplete);
        assert!(provisional.is_block_provisional(block_id));

        assert!(provisional.seal_block_terminator(block_id));
        provisional
            .mark_complete()
            .expect("an explicitly sealed architectural Unreachable is complete");
        assert_eq!(provisional.completion(), Completion::Complete);
        assert!(matches!(
            provisional.block(block_id).unwrap().terminator,
            Terminator::Unreachable
        ));

        let later = BlockId(1);
        provisional.insert_provisional_block(BasicBlock::new(later, 0x5090));
        assert_eq!(provisional.completion(), Completion::Incomplete);
        assert!(matches!(
            provisional.mark_complete(),
            Err(FunctionError::ProvisionalTerminator(id)) if id == later
        ));
        provisional.insert_block(BasicBlock::new(later, 0x5090));
        assert!(!provisional.is_block_provisional(later));
        provisional.mark_complete().unwrap();

        // Ordinary insertion keeps its historical meaning: an Unreachable
        // terminator supplied by the caller is already intentional.
        let mut intentional = Function::new(block_id);
        intentional.insert_block(BasicBlock::new(block_id, 0x5080));
        intentional.mark_complete().unwrap();
        assert_eq!(intentional.completion(), Completion::Complete);
    }

    #[test]
    fn decoder_failure_retains_typed_category_without_a_partial_block() {
        struct RejectingDecoder;

        impl Decoder for RejectingDecoder {
            type Insn = TestInsn;
            type State = NoDecodeState;

            fn decode(
                &self,
                _bytes: &[u8],
                address: u64,
                _context: &DecodeContext<Self::State>,
            ) -> Result<DecodeOutcome<Self::Insn, Self::State>, architectura_core::DecoderFailure>
            {
                Err(architectura_core::DecoderFailure::new(
                    architectura_core::DecoderFailureKind::NoInstruction,
                    address,
                    1,
                ))
            }
        }

        let base = 0x5100;
        let image = SliceImage {
            base,
            bytes: vec![0],
        };
        let failure = lift_reachable_stateless(
            &RejectingDecoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            lift_test,
        )
        .unwrap_err();

        assert!(matches!(
            *failure.error,
            CfgLiftError::DecodeFailed {
                source: LiftError::DecoderFailure(architectura_core::DecoderFailure {
                    kind: architectura_core::DecoderFailureKind::NoInstruction,
                    ..
                }),
                ..
            }
        ));
        assert!(failure.function.blocks.is_empty());
        assert_eq!(failure.function.completion, Completion::Incomplete);
        let record = only_incompleteness(&failure.function);
        assert_eq!(record.reason, IncompletenessReason::Decode);
        assert_eq!(record.observation_status, ObservationStatus::Observed);
        assert_eq!(record.observed_bytes, OriginOptional::Known(vec![0]));
        assert!(matches!(
            &record.context.decode,
            OriginOptional::Known(identity)
                if identity.cpu_mode() == crate::x86::LONG64
                    && identity.decoder_mode().0 == 64
        ));
    }

    #[test]
    fn unreadable_entry_retains_an_unobserved_frontier() {
        let base = 0x5140;
        let decoder = TestDecoder;
        let failure = lift_reachable_stateless(
            &decoder,
            &SliceImage {
                base,
                bytes: Vec::new(),
            },
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            lift_test,
        )
        .unwrap_err();

        assert!(matches!(*failure.error, CfgLiftError::Unreadable { .. }));
        let record = only_incompleteness(&failure.function);
        assert_eq!(record.reason, IncompletenessReason::Unreadable);
        assert_eq!(record.observation_status, ObservationStatus::NotObserved);
        assert_eq!(record.source_address, OriginOptional::None);
        assert_eq!(record.frontiers()[0].kind, FrontierKind::Entry);
    }

    #[test]
    fn oversized_decode_window_is_resource_exhaustion_before_allocation() {
        let base = 0x5180;
        let image = SliceImage {
            base,
            bytes: vec![0],
        };
        let decoder = TestDecoder;
        let mut cfg = config(base, 1);
        cfg.max_instruction_bytes =
            usize::try_from(ResourceLimits::STANDARD.instruction_bytes + 1).unwrap();
        let failure = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &cfg,
            lift_test,
        )
        .unwrap_err();

        assert!(matches!(
            *failure.error,
            CfgLiftError::DecodeFailed {
                source: LiftError::ResourceExhaustion(architectura_core::LimitExceeded {
                    resource: ResourceKind::InstructionBytes,
                    ..
                }),
                ..
            }
        ));
        assert!(failure.function.blocks.is_empty());
        assert_eq!(
            only_incompleteness(&failure.function).reason,
            IncompletenessReason::Resource
        );
    }

    #[test]
    fn callback_error_discards_instruction_local_emission() {
        let base = 0x5200;
        let image = SliceImage {
            base,
            bytes: vec![0],
        };
        let decoder = TestDecoder;
        let failure = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            |_insn, ctx| {
                let _discarded = ctx.emitter.imm(0xdead, 64);
                Err::<SemanticControl<ValueId>, _>(LiftError::unsupported(
                    "TEST",
                    UnsupportedSemanticsReason::ExplicitlyUnsupported,
                ))
            },
        )
        .unwrap_err();

        assert!(matches!(
            *failure.error,
            CfgLiftError::Architecture {
                source: LiftError::UnsupportedSemantics(_),
                ..
            }
        ));
        assert!(failure.function.blocks.is_empty());
        assert_eq!(failure.function.completion, Completion::Incomplete);
        let record = only_incompleteness(&failure.function);
        assert_eq!(record.reason, IncompletenessReason::Unsupported);
        assert_eq!(record.exact_bytes, OriginOptional::Known(vec![0]));
    }

    #[test]
    fn malformed_repeat_subprogram_discards_the_whole_instruction() {
        static BAD_BODY: SemProgram = SemProgram::new(
            1,
            &[MicroOp::ReadOp {
                dst: 0,
                op: 0,
                w: ImmExpr::Lit(64),
            }],
        );
        static LATCH: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::Const {
                    dst: 0,
                    val: ImmExpr::Lit(1),
                    w: ImmExpr::Lit(1),
                },
                MicroOp::Return(EffectSpec::LoopLatch { cond: 0 }),
            ],
        );

        let base = 0x5300;
        let image = SliceImage {
            base,
            bytes: vec![0],
        };
        let decoder = TestDecoder;
        let failure = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            base,
            x86_context(crate::x86::LONG64),
            &config(base, 1),
            |_insn, ctx| {
                let cond = ctx.emitter.imm(1, 1);
                let control = test_control(ControlEffect::Rep {
                    cond,
                    body: &BAD_BODY,
                    latch: &LATCH,
                    entry: SemEntry::native("BAD_REP"),
                });
                let parent = control
                    .repeat()
                    .and_then(|repeat| repeat.body().parent_site.as_ref())
                    .expect("repeat fixture carries an authored parent");
                ctx.emitter
                    .set_terminal_semantic_site(Some(parent.as_ref()));
                Ok::<_, LiftError>(control)
            },
        )
        .unwrap_err();

        assert!(matches!(
            *failure.error,
            CfgLiftError::Semantics {
                source: LiftError::MalformedSemantics(_),
                ..
            }
        ));
        assert!(failure.function.blocks.is_empty());
        assert_eq!(failure.function.completion, Completion::Incomplete);
        assert_eq!(
            only_incompleteness(&failure.function).reason,
            IncompletenessReason::Malformed
        );
    }

    fn lift_real_x86(
        insn: &IcedInsn,
        ctx: &mut LiftCtx<'_, RtlEmitter>,
    ) -> Result<SemanticControl<ValueId>, LiftError> {
        ctx.emitter.set_mnemonic(&format!("{:?}", insn.mnemonic()));
        let index = x86_sem_index(insn.instruction()).ok_or_else(|| {
            LiftError::unsupported(
                format!("{:?}", insn.mnemonic()),
                UnsupportedSemanticsReason::MissingProgram,
            )
        })?;
        let entry = architectura_core::lookup_checked(crate::x86::X86_SEMANTICS, index)?;
        crate::x86::lift(ctx, insn, entry)
    }

    #[test]
    fn real_x86_decode_semantics_and_jcc_build_reachable_cfg() {
        const BASE: u64 = 0x6000;
        // mov eax,1; cmp eax,1; je taken; ret; taken: ret
        let image = SliceImage {
            base: BASE,
            bytes: vec![
                0xB8, 0x01, 0x00, 0x00, 0x00, // MOV EAX, 1
                0x83, 0xF8, 0x01, // CMP EAX, 1
                0x74, 0x01, // JE +1
                0xC3, // fallthrough RET
                0xC3, // taken RET
            ],
        };
        let decoder = IcedX86Decoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            BASE,
            x86_context(crate::x86::LONG64),
            &config(BASE, image.bytes.len()),
            lift_real_x86,
        )
        .unwrap();

        assert_eq!(outcome.stats.instructions, 5);
        let by_address: BTreeMap<_, _> = outcome
            .function
            .blocks
            .values()
            .map(|block| (block.start_address, block.id))
            .collect();
        let jcc = outcome.function.block(by_address[&(BASE + 8)]).unwrap();
        assert!(matches!(
            jcc.terminator,
            Terminator::Branch {
                condition: Some(_),
                taken: CfgTarget::Block { block: taken, .. },
                fallthrough: CfgTarget::Block {
                    block: fallthrough, ..
                },
            } if taken == by_address[&(BASE + 11)] && fallthrough == by_address[&(BASE + 10)]
        ));
        assert_eq!(jcc.fragments[0].mnemonic.as_deref(), Some("Je"));
    }

    #[test]
    fn real_x86_call_emits_validated_non_delay_compound_bundle() {
        const BASE: u64 = 0x6040;
        // CALL the next instruction, followed by RET. The direct form keeps the
        // proof focused on the architecturally ordered stack store and call
        // transfer rather than adding a separately faulting indirect target.
        let image = SliceImage {
            base: BASE,
            bytes: vec![0xe8, 0, 0, 0, 0, 0xc3],
        };
        let outcome = lift_reachable_stateless(
            &IcedX86Decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            BASE,
            x86_context(crate::x86::LONG64),
            &config(BASE, image.bytes.len()),
            lift_real_x86,
        )
        .unwrap();
        outcome.function.validate().unwrap();

        let bundle = outcome.function.ordered_bundle(OrderedBundleId(0)).unwrap();
        assert!(matches!(
            bundle.contract,
            crate::ir::OrderedBundleContract::Compound
        ));
        assert_eq!(
            bundle.commit_policy,
            crate::ir::BundleCommitPolicy::WithFinalTransfer
        );
        assert_eq!(bundle.members.len(), 3);
        assert_eq!(
            bundle.members[0].role,
            crate::ir::BundleMemberRole::CompoundPart {
                role: architectura_core::CompoundMemberRole::Operation { index: 0 }
            }
        );
        assert_eq!(
            bundle.members[1].role,
            crate::ir::BundleMemberRole::CompoundPart {
                role: architectura_core::CompoundMemberRole::MemoryAccess { index: 0 }
            }
        );
        assert_eq!(
            bundle.members[2].role,
            crate::ir::BundleMemberRole::CompoundPart {
                role: architectura_core::CompoundMemberRole::Completion
            }
        );
        assert!(bundle
            .members
            .windows(2)
            .all(|members| members[0].id.local + 1 == members[1].id.local));
        assert!(bundle
            .members
            .iter()
            .all(|member| member.site == bundle.members[0].site));

        let fragment = &outcome.function.blocks()[&BlockId(0)].fragments[0];
        let partition = bundle
            .members
            .iter()
            .flat_map(|member| member.events.iter().copied())
            .collect::<Vec<_>>();
        let expected = fragment
            .events()
            .map(|event| crate::ir::EventSite {
                block: BlockId(0),
                fragment: 0,
                event: event.identity.id,
            })
            .collect::<Vec<_>>();
        assert_eq!(partition, expected);

        let [stack_store] = bundle.members[1].fault_events.as_slice() else {
            panic!("CALL stack phase must retain exactly one faulting store")
        };
        assert!(matches!(
            outcome
                .function
                .resolve_event(*stack_store)
                .unwrap()
                .operation,
            crate::ir::EventOperation::Node(crate::ir::Node::Store { .. })
        ));
        let store_ordinal = outcome
            .function
            .resolve_event(*stack_store)
            .unwrap()
            .identity
            .ordinal;
        let completion = &bundle.members[2];
        let stack_write = completion
            .effect_events
            .iter()
            .copied()
            .find(|site| {
                matches!(
                    outcome.function.resolve_event(*site).map(|event| event.operation),
                    Some(crate::ir::EventOperation::Node(crate::ir::Node::WriteReg { reg, .. }))
                        if reg.id == crate::x86::X86_MANIFEST.stack_model.sp.id
                )
            })
            .expect("CALL completion must update the architectural stack pointer");
        let stack_write_ordinal = outcome
            .function
            .resolve_event(stack_write)
            .unwrap()
            .identity
            .ordinal;
        let commit_ordinal = outcome
            .function
            .resolve_event(bundle.commit)
            .unwrap()
            .identity
            .ordinal;
        let transfer_ordinal = outcome
            .function
            .resolve_event(bundle.final_transfer)
            .unwrap()
            .identity
            .ordinal;
        assert!(store_ordinal < stack_write_ordinal);
        assert!(stack_write_ordinal < commit_ordinal);
        assert!(commit_ordinal < transfer_ordinal);
        assert_eq!(completion.checkpoint, Some(bundle.commit));
        assert_eq!(bundle.final_transfer.event, crate::ir::EventId::TERMINAL);
        assert_eq!(fragment.control.kind(), ControlTransferKind::Call);
        assert!(matches!(
            outcome.function.blocks()[&BlockId(0)].terminator,
            Terminator::Call { .. }
        ));

        for member in &bundle.members {
            for event in &member.events {
                let (origins, origin) = outcome.function.resolve_event_origin(*event).unwrap();
                assert!(origins.has_bundle_member(origin, member.id).unwrap());
            }
        }

        let encoding = outcome
            .function
            .canonical_definition_encoding(crate::ir::FingerprintLimits::STANDARD)
            .unwrap();
        assert!(encoding
            .as_bytes()
            .windows("compound".len())
            .any(|window| window == b"compound"));
        assert!(encoding
            .as_bytes()
            .windows("memory-access".len())
            .any(|window| window == b"memory-access"));
        let baseline_fingerprint = outcome
            .function
            .semantic_definition_fingerprint(crate::ir::FingerprintLimits::STANDARD)
            .unwrap();
        assert_eq!(
            baseline_fingerprint,
            outcome
                .function
                .clone()
                .semantic_definition_fingerprint(crate::ir::FingerprintLimits::STANDARD)
                .unwrap()
        );

        let mut reclassified = outcome.function.clone();
        let mut reclassified_bundle = reclassified
            .ordered_bundle(OrderedBundleId(0))
            .unwrap()
            .clone();
        reclassified_bundle.members[0].role = crate::ir::BundleMemberRole::CompoundPart {
            role: architectura_core::CompoundMemberRole::Operation { index: 7 },
        };
        reclassified.insert_ordered_bundle(reclassified_bundle);
        reclassified.mark_complete().unwrap();
        assert_ne!(
            baseline_fingerprint,
            reclassified
                .semantic_definition_fingerprint(crate::ir::FingerprintLimits::STANDARD)
                .unwrap(),
            "typed compound member identity must participate in the definition fingerprint"
        );
    }

    #[test]
    fn real_x86_indirect_call_orders_target_load_fault_before_stack_store_fault() {
        const BASE: u64 = 0x6060;
        // CALL qword ptr [RSP], followed by RET. The target read uses the
        // original RSP and can fault before the return-address push store.
        let image = SliceImage {
            base: BASE,
            bytes: vec![0xff, 0x14, 0x24, 0xc3],
        };
        let outcome = lift_reachable_stateless(
            &IcedX86Decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            BASE,
            x86_context(crate::x86::LONG64),
            &config(BASE, image.bytes.len()),
            lift_real_x86,
        )
        .unwrap();
        outcome.function.validate().unwrap();

        let bundle = outcome.function.ordered_bundle(OrderedBundleId(0)).unwrap();
        assert_eq!(bundle.members.len(), 3);
        let [target_load] = bundle.members[0].fault_events.as_slice() else {
            panic!("indirect CALL preparation must retain exactly one faulting target load")
        };
        let [stack_store] = bundle.members[1].fault_events.as_slice() else {
            panic!("indirect CALL stack phase must retain exactly one faulting push store")
        };
        let load = outcome.function.resolve_event(*target_load).unwrap();
        let store = outcome.function.resolve_event(*stack_store).unwrap();
        assert!(matches!(
            load.operation,
            crate::ir::EventOperation::Node(crate::ir::Node::Load { .. })
        ));
        assert!(matches!(
            store.operation,
            crate::ir::EventOperation::Node(crate::ir::Node::Store { .. })
        ));
        assert!(load.identity.ordinal < store.identity.ordinal);
        assert!(
            store.identity.ordinal
                < outcome
                    .function
                    .resolve_event(bundle.commit)
                    .unwrap()
                    .identity
                    .ordinal
        );
        assert_eq!(bundle.final_transfer.event, crate::ir::EventId::TERMINAL);
        assert!(matches!(
            outcome.function.blocks()[&BlockId(0)].terminator,
            Terminator::Call {
                target: CfgTarget::Indirect { .. },
                ..
            }
        ));
    }

    #[test]
    fn real_x86_interrupt_cfg_retains_vectors_and_conditional_fallthrough() {
        fn trap_vector(trap: architectura_core::ControlTrap) -> architectura_core::TrapImmediate {
            let architectura_core::TrapPayload::Immediate(vector) = trap.payload() else {
                panic!("interrupt trap must carry a vector")
            };
            vector
        }

        const INT_BASE: u64 = 0x6080;
        let int_image = SliceImage {
            base: INT_BASE,
            bytes: vec![0xcd, 0x81],
        };
        let int = lift_reachable_stateless(
            &IcedX86Decoder,
            &int_image,
            &crate::x86::X86_MANIFEST,
            INT_BASE,
            x86_context(crate::x86::LONG64),
            &config(INT_BASE, int_image.bytes.len()),
            lift_real_x86,
        )
        .unwrap();
        let Terminator::Trap { trap } = int.function.block(BlockId(0)).unwrap().terminator else {
            panic!("INT must terminate the CFG in a trap")
        };
        assert_eq!(trap.kind().trigger, FaultTrigger::Software);
        let vector = trap_vector(trap);
        assert_eq!(vector.value(), 0x81);
        assert_eq!(vector.bits(), 8);
        assert_eq!(
            vector.source(),
            architectura_core::TrapImmediateSource::EncodedOperand(0)
        );

        const INTO_BASE: u64 = 0x6090;
        let into_image = SliceImage {
            base: INTO_BASE,
            bytes: vec![0xce, 0xc3],
        };
        let into = lift_reachable_stateless(
            &IcedX86Decoder,
            &into_image,
            &crate::x86::X86_MANIFEST,
            INTO_BASE,
            x86_context(crate::x86::PROT32),
            &config(INTO_BASE, into_image.bytes.len()),
            lift_real_x86,
        )
        .unwrap();
        let head = into.function.block(BlockId(0)).unwrap();
        let Terminator::ConditionalTrap {
            condition: _,
            trap,
            fallthrough: CfgTarget::Block { block, .. },
        } = head.terminator
        else {
            panic!("INTO must retain trap and fallthrough CFG successors")
        };
        assert_eq!(trap.kind().trigger, FaultTrigger::Overflow);
        assert_eq!(
            into.function.block(block).unwrap().start_address,
            INTO_BASE + 1
        );
        let vector = trap_vector(trap);
        assert_eq!(vector.value(), 4);
        assert_eq!(vector.bits(), 8);
        assert_eq!(
            vector.source(),
            architectura_core::TrapImmediateSource::Implicit
        );
    }

    #[test]
    fn real_rep_movsb_expands_to_executable_cfg_loop() {
        const BASE: u64 = 0x6100;
        let image = SliceImage {
            base: BASE,
            bytes: vec![0xf3, 0xa4, 0xc3],
        };
        let decoder = IcedX86Decoder;
        let outcome = lift_reachable_stateless(
            &decoder,
            &image,
            &crate::x86::X86_MANIFEST,
            BASE,
            x86_context(crate::x86::LONG64),
            &config(BASE, image.bytes.len()),
            lift_real_x86,
        )
        .unwrap();

        assert_eq!(outcome.stats.instructions, 2);
        assert_eq!(outcome.stats.bytes, 3);
        let head = outcome.function.block(BlockId(0)).unwrap();
        let Terminator::Branch {
            taken: CfgTarget::Block { block: body, .. },
            fallthrough: CfgTarget::Block { block: exit, .. },
            ..
        } = head.terminator
        else {
            panic!("real REP MOVSB did not produce a loop head")
        };
        let body = outcome.function.block(body).unwrap();
        assert_eq!(body.start_address, BASE);
        assert!(matches!(
            body.terminator,
            Terminator::Branch {
                taken: CfgTarget::Block { block: backedge, .. },
                fallthrough: CfgTarget::Block { block: done, .. },
                ..
            } if backedge == body.id && done == exit
        ));
        assert_eq!(
            outcome.function.block(exit).unwrap().start_address,
            BASE + 2
        );
    }

    #[test]
    fn segmentation_model_reaches_root_and_repeat_fragments() {
        fn traps(block: &BasicBlock) -> (usize, usize) {
            let mut traps = (0, 0);
            for node in block.fragments.iter().flat_map(|fragment| &fragment.nodes) {
                if let crate::ir::Node::TrapIf { error_code, .. } = node {
                    traps.0 += 1;
                    traps.1 += usize::from(error_code.is_some());
                }
            }
            traps
        }
        let lift = |bytes: Vec<u8>, base: u64, segmentation_model| {
            let image = SliceImage { base, bytes };
            let config = CfgLiftConfig {
                segmentation_model,
                ..config(base, image.bytes.len())
            };
            lift_reachable_stateless(
                &IcedX86Decoder,
                &image,
                &crate::x86::X86_MANIFEST,
                base,
                x86_context(crate::x86::PROT32),
                &config,
                lift_real_x86,
            )
            .unwrap()
            .function
        };

        // mov eax, [ebx]: the root fragment's DS access is limit/attribute
        // checked, raising #GP(0) with its error code, only under the
        // architectural model.
        let root_traps = |segmentation_model| {
            let function = lift(vec![0x8b, 0x03, 0xc3], 0x6200, segmentation_model);
            traps(function.block(BlockId(0)).unwrap())
        };
        let (traps_seen, coded) = root_traps(SegmentationModel::Architectural);
        assert!(traps_seen > 0 && coded > 0, "no error-coded segment fault");
        assert_eq!(root_traps(SegmentationModel::Flat), (0, 0));

        // rep movsb: the repeat body's DS:[ESI] and ES:[EDI] accesses are
        // segment-checked only under the architectural model.
        let body_traps = |segmentation_model| {
            let function = lift(vec![0xf3, 0xa4, 0xc3], 0x6300, segmentation_model);
            let Terminator::Branch {
                taken: CfgTarget::Block { block: body, .. },
                ..
            } = function.block(BlockId(0)).unwrap().terminator
            else {
                panic!("REP MOVSB did not produce a loop head")
            };
            traps(function.block(body).unwrap()).0
        };
        assert!(body_traps(SegmentationModel::Architectural) > 0);
        assert_eq!(body_traps(SegmentationModel::Flat), 0);
    }
}
