use std::collections::{BTreeMap, BTreeSet};

use architectura_core::{
    ArchManifest, ControlStopReason, MemoryAccessClass, OpaqueRegisterEffectKind,
    OpaqueRegisterTarget, RegisterDesc, RegisterFile, RegisterId, RegisterWritePolicy, SubRegMap,
    TransactionModel,
};

use crate::ir::function::Admission;
use crate::ir::{
    BasicBlock, BlockId, CallSite, CallSummary, CallSummaryProvider, CfgTarget, Function,
    FunctionError, Node, OptimizeConfig, Terminator,
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ParentReg {
    pub id: RegisterId,
    pub bits: u16,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WriteKind {
    Replace,
    Merge,
    ZeroExtend,
    /// The manifest declares no alias relationship; this exact descriptor is an
    /// independent variable.
    Exact,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegisterView {
    pub parent: ParentReg,
    pub offset: u16,
    pub bits: u16,
    pub write: WriteKind,
}

impl RegisterView {
    pub fn fully_defines_parent(self) -> bool {
        matches!(
            self.write,
            WriteKind::Replace | WriteKind::ZeroExtend | WriteKind::Exact
        )
    }
}

/// Resolve a concrete architectural slice to a conservative parent variable.
/// Aliasing is inferred only when the manifest explicitly declares it.
pub fn register_view(reg: RegisterDesc, file: &RegisterFile) -> RegisterView {
    let bank = file.banks.iter().find(|bank| {
        reg.id.cid >= bank.base_cid
            && reg.id.cid < bank.base_cid + bank.count as u32
            && reg.id.role == bank.role
    });
    let Some(bank) = bank else {
        return exact_view(reg);
    };
    let parent_bits = bank.widths.iter().copied().max().unwrap_or(reg.bits);
    match bank.sub_register_map {
        SubRegMap::X86Nested => {
            let parent = ParentReg {
                id: RegisterId {
                    offset: 0,
                    ..reg.id
                },
                bits: parent_bits,
            };
            let write = if reg.id.offset == 0 && reg.bits >= parent_bits {
                WriteKind::Replace
            } else if reg.id.offset == 0 && parent_bits == 64 && reg.bits == 32 {
                WriteKind::ZeroExtend
            } else {
                WriteKind::Merge
            };
            RegisterView {
                parent,
                offset: reg.id.offset,
                bits: reg.bits,
                write,
            }
        }
        SubRegMap::ArmLowHalf => {
            let parent = ParentReg {
                id: RegisterId {
                    offset: 0,
                    ..reg.id
                },
                bits: parent_bits,
            };
            let write = if reg.id.offset == 0 && reg.bits >= parent_bits {
                WriteKind::Replace
            } else if reg.id.offset == 0 && parent_bits == 64 && reg.bits == 32 {
                WriteKind::ZeroExtend
            } else {
                WriteKind::Merge
            };
            RegisterView {
                parent,
                offset: reg.id.offset,
                bits: reg.bits,
                write,
            }
        }
        SubRegMap::VectorNested => RegisterView {
            parent: ParentReg {
                id: RegisterId {
                    offset: 0,
                    ..reg.id
                },
                bits: parent_bits,
            },
            offset: reg.id.offset,
            bits: reg.bits,
            write: if reg.bits >= parent_bits {
                WriteKind::Replace
            } else {
                WriteKind::Merge
            },
        },
        SubRegMap::None => exact_view(reg),
        _ => exact_view(reg),
    }
}

pub(crate) fn register_write_view(
    reg: RegisterDesc,
    file: &RegisterFile,
    policy: RegisterWritePolicy,
) -> RegisterView {
    let mut view = register_view(reg, file);
    match policy {
        RegisterWritePolicy::Default => {}
        RegisterWritePolicy::Merge if view.bits < view.parent.bits => view.write = WriteKind::Merge,
        RegisterWritePolicy::ZeroUpper if view.bits < view.parent.bits => {
            view.write = WriteKind::ZeroExtend;
        }
        RegisterWritePolicy::Merge | RegisterWritePolicy::ZeroUpper => {}
    }
    view
}

fn exact_view(reg: RegisterDesc) -> RegisterView {
    RegisterView {
        parent: ParentReg {
            id: reg.id,
            bits: reg.bits,
        },
        offset: 0,
        bits: reg.bits,
        write: WriteKind::Exact,
    }
}

pub(crate) fn clobber_parent(id: RegisterId, file: &RegisterFile) -> ParentReg {
    let bank = file.banks.iter().find(|bank| {
        id.cid >= bank.base_cid
            && id.cid < bank.base_cid + bank.count as u32
            && id.role == bank.role
    });
    match bank {
        Some(bank) if !matches!(bank.sub_register_map, SubRegMap::None) => ParentReg {
            id: RegisterId { offset: 0, ..id },
            bits: bank.widths.iter().copied().max().unwrap_or(64),
        },
        Some(bank) => ParentReg {
            id,
            bits: bank.widths.iter().copied().max().unwrap_or(64),
        },
        None => ParentReg { id, bits: 64 },
    }
}

/// Resolve every tracked parent invalidated by a fixed [`RegisterId`] clobber.
///
/// Aliased GPR banks have one canonical parent. `SubRegMap::None` banks instead
/// model every exact access width as an independent analysis variable, so a
/// storage-level clobber must invalidate all tracked widths for the same
/// physical identity (XMM/YMM/ZMM and narrow AArch64 vector views).
pub(crate) fn clobbered_parents(
    id: RegisterId,
    tracked: &BTreeSet<ParentReg>,
    file: &RegisterFile,
) -> Vec<ParentReg> {
    let fallback = clobber_parent(id, file);
    let bank = file.banks.iter().find(|bank| {
        id.cid >= bank.base_cid
            && id.cid < bank.base_cid + bank.count as u32
            && id.role == bank.role
    });
    if !bank.is_some_and(|bank| matches!(bank.sub_register_map, SubRegMap::None)) {
        return vec![fallback];
    }

    let same_storage = |parent: &ParentReg| {
        parent.id.cid == id.cid
            && parent.id.arch == id.arch
            && parent.id.role == id.role
            && parent.id.offset == id.offset
    };
    let mut parents: BTreeSet<_> = tracked.iter().copied().filter(same_storage).collect();
    parents.insert(fallback);
    parents.into_iter().collect()
}

// One per function, never in a hot collection; boxing `PerExit` would change the public type.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, Default)]
pub enum ExitLiveness {
    /// Preserve every register written anywhere in the function at external
    /// exits. This is the safe default without an ABI/function summary.
    #[default]
    AllWritten,
    Explicit(BTreeSet<ParentReg>),
    /// Caller-selected architectural slices and flags. Each descriptor roots
    /// only its exact bit range within the manifest-normalized parent.
    ExplicitSlices(Vec<RegisterDesc>),
    /// One root set per kind of exit, plus callee effects at calls. The three
    /// variants above apply one root set to every exposing terminator; this
    /// one lets a consumer with an ABI or a callee summary say, for example,
    /// that flags are dead at every call while every written register stays
    /// live at a return. [`ExitLivenessPolicy::default`] reproduces
    /// [`ExitLiveness::AllWritten`] exactly.
    PerExit(ExitLivenessPolicy),
}

/// The registers that stay live at one kind of function exit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ExitRoots {
    /// Every register written anywhere in the function.
    #[default]
    AllWritten,
    /// Exactly these manifest-normalized parents, in full.
    Explicit(BTreeSet<ParentReg>),
    /// Exactly these architectural slices and flags; each descriptor roots
    /// only its bit range within the manifest-normalized parent.
    ExplicitSlices(Vec<RegisterDesc>),
}

/// The kinds of exit an [`ExitLivenessPolicy`] distinguishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ExitKind {
    /// [`Terminator::Return`].
    Return,
    /// [`Terminator::Call`]: the state the callee may observe, in addition
    /// to the summary's declared inputs.
    Call,
    /// An external [`CfgTarget::Direct`]: a tail jump, a branch or switch
    /// arm, a call continuation, or a conditional-trap fallthrough that
    /// leaves the lifted function for a known address.
    Direct,
    /// An external [`CfgTarget::Indirect`].
    Indirect,
    /// The pre-trap state of a [`Terminator::Trap`] or
    /// [`Terminator::ConditionalTrap`]. Applies only while
    /// [`ExceptionalStateRoots::terminal_traps`] observes terminal traps;
    /// that switch decides whether trap state is observed, this decides what.
    Trap,
    /// A [`Terminator::Stop`] other than an architecturally unreachable one.
    Stop,
    /// [`Terminator::Repeat`].
    Repeat,
}

impl ExitKind {
    /// Every kind, in declaration order.
    pub const ALL: [ExitKind; 7] = [
        ExitKind::Return,
        ExitKind::Call,
        ExitKind::Direct,
        ExitKind::Indirect,
        ExitKind::Trap,
        ExitKind::Stop,
        ExitKind::Repeat,
    ];
}

/// Per-exit-kind liveness roots and callee effects for register DCE.
///
/// Each field holds the roots for one [`ExitKind`]; the default of every
/// field is [`ExitRoots::AllWritten`], so `ExitLivenessPolicy::default()`
/// behaves exactly like [`ExitLiveness::AllWritten`]. A
/// [`Terminator::Call`] is additionally described by a [`CallSummary`]: the
/// summary's `inputs` are rooted at the call (the callee may read them), its
/// `outputs` are definitions on the continuation edge (a pre-call write to
/// such a register is dead unless something before the call, the callee's
/// inputs, or the `call` roots read it), and `returns == false` cuts the
/// continuation edge. `memory` is not consulted by register DCE. The
/// per-site map takes precedence over `calls`; a call with neither has no
/// callee effect beyond the `call` roots, which is today's behaviour.
///
/// This is the same vocabulary [`Function::replay_register_ssa`] receives
/// through a [`CallSummaryProvider`]; [`Self::summarize_calls`] fills the
/// per-site map from one so both analyses see one description of a callee.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExitLivenessPolicy {
    pub return_exit: ExitRoots,
    pub call: ExitRoots,
    pub direct: ExitRoots,
    pub indirect: ExitRoots,
    pub trap: ExitRoots,
    pub stop: ExitRoots,
    pub repeat: ExitRoots,
    /// The callee effect of every call that has no entry in `call_sites`.
    pub calls: Option<CallSummary>,
    /// Callee effects per call, keyed by the block whose terminator is the
    /// call. Every key must name such a block.
    pub call_sites: BTreeMap<BlockId, CallSummary>,
}

impl ExitLivenessPolicy {
    /// The roots for one exit kind.
    pub fn roots(&self, exit: ExitKind) -> &ExitRoots {
        match exit {
            ExitKind::Return => &self.return_exit,
            ExitKind::Call => &self.call,
            ExitKind::Direct => &self.direct,
            ExitKind::Indirect => &self.indirect,
            ExitKind::Trap => &self.trap,
            ExitKind::Stop => &self.stop,
            ExitKind::Repeat => &self.repeat,
        }
    }

    /// Set the roots for one exit kind.
    pub fn set_roots(&mut self, exit: ExitKind, roots: ExitRoots) -> &mut Self {
        *match exit {
            ExitKind::Return => &mut self.return_exit,
            ExitKind::Call => &mut self.call,
            ExitKind::Direct => &mut self.direct,
            ExitKind::Indirect => &mut self.indirect,
            ExitKind::Trap => &mut self.trap,
            ExitKind::Stop => &mut self.stop,
            ExitKind::Repeat => &mut self.repeat,
        } = roots;
        self
    }

    /// Set the same roots for every exit kind.
    pub fn with_all_roots(mut self, roots: ExitRoots) -> Self {
        for exit in ExitKind::ALL {
            self.set_roots(exit, roots.clone());
        }
        self
    }

    /// Fill `call_sites` from a [`CallSummaryProvider`] for every call in
    /// `function`. A site the provider declines (`None`) is left to `calls`.
    pub fn summarize_calls(
        &mut self,
        function: &Function,
        provider: &dyn CallSummaryProvider,
    ) -> &mut Self {
        for (&id, block) in function.blocks() {
            if let Terminator::Call { target, .. } = &block.terminator
                && let Some(summary) = provider.summarize(CallSite { block: id, target })
            {
                self.call_sites.insert(id, summary);
            }
        }
        self
    }

    fn call_summary(&self, block: BlockId) -> Option<&CallSummary> {
        self.call_sites.get(&block).or(self.calls.as_ref())
    }

    /// Reject a policy that cannot mean what it says: a per-site summary for
    /// a block that is not a call, or a root/summary register that is not a
    /// manifest-normalized parent and would therefore never match a tracked
    /// variable.
    fn validate(&self, function: &Function, file: &RegisterFile) -> Result<(), FunctionError> {
        for (&block, summary) in &self.call_sites {
            match function.blocks().get(&block) {
                None => {
                    return Err(FunctionError::InvalidRegisterDcePolicy(
                        RegisterDcePolicyError::CallSiteNotFound(block),
                    ));
                }
                Some(candidate) if !matches!(candidate.terminator, Terminator::Call { .. }) => {
                    return Err(FunctionError::InvalidRegisterDcePolicy(
                        RegisterDcePolicyError::CallSiteNotACall(block),
                    ));
                }
                Some(_) => {}
            }
            validate_summary_parents(summary, Some(block), file)?;
        }
        if let Some(summary) = &self.calls {
            validate_summary_parents(summary, None, file)?;
        }
        for exit in ExitKind::ALL {
            match self.roots(exit) {
                ExitRoots::AllWritten => {}
                ExitRoots::Explicit(parents) => {
                    for &parent in parents {
                        if !is_canonical_parent(parent, file) {
                            return Err(FunctionError::InvalidRegisterDcePolicy(
                                RegisterDcePolicyError::NonCanonicalExitRoot { exit, parent },
                            ));
                        }
                    }
                }
                ExitRoots::ExplicitSlices(registers) => {
                    for &register in registers {
                        if register.bits == 0 {
                            return Err(FunctionError::InvalidRegisterDcePolicy(
                                RegisterDcePolicyError::EmptyExitSlice { exit, register },
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn validate_summary_parents(
    summary: &CallSummary,
    site: Option<BlockId>,
    file: &RegisterFile,
) -> Result<(), FunctionError> {
    for &parent in summary.inputs.iter().chain(&summary.outputs) {
        if !is_canonical_parent(parent, file) {
            return Err(FunctionError::InvalidRegisterDcePolicy(
                RegisterDcePolicyError::NonCanonicalCallSummaryParent { site, parent },
            ));
        }
    }
    Ok(())
}

fn is_canonical_parent(parent: ParentReg, file: &RegisterFile) -> bool {
    parent.bits != 0
        && register_view(RegisterDesc::new(parent.id, parent.bits), file).parent == parent
}

/// Why an [`ExitLivenessPolicy`] was rejected before any transformation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RegisterDcePolicyError {
    /// `call_sites` names a block the function does not contain.
    CallSiteNotFound(BlockId),
    /// `call_sites` names a block whose terminator is not a call.
    CallSiteNotACall(BlockId),
    /// An explicit root is not a manifest-normalized parent register.
    NonCanonicalExitRoot { exit: ExitKind, parent: ParentReg },
    /// An explicit slice root has no bits.
    EmptyExitSlice {
        exit: ExitKind,
        register: RegisterDesc,
    },
    /// A call summary input or output is not a manifest-normalized parent.
    NonCanonicalCallSummaryParent {
        site: Option<BlockId>,
        parent: ParentReg,
    },
}

impl core::fmt::Display for RegisterDcePolicyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RegisterDcePolicyError {}

/// Faulting memory classes whose pre-fault register state is observable to the
/// caller's transformation policy. Memory events themselves always remain;
/// this controls only whether they cut register DCE/expression forwarding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemoryObservationRoots {
    #[default]
    All,
    None,
    Explicit(Vec<MemoryAccessClass>),
}

impl MemoryObservationRoots {
    pub fn observes(&self, class: MemoryAccessClass) -> bool {
        match self {
            Self::All => true,
            Self::None => false,
            Self::Explicit(classes) => classes.contains(&class),
        }
    }
}

/// Caller-selected exceptional sites that expose pre-fault architectural
/// register state. The strict default roots every such site; narrower policies
/// are explicit analysis assumptions and never remove the effect itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExceptionalStateRoots {
    pub memory: MemoryObservationRoots,
    pub opaque_intrinsics: bool,
    pub explicit_faults: bool,
    pub terminal_traps: bool,
}

impl ExceptionalStateRoots {
    pub fn strict() -> Self {
        Self {
            memory: MemoryObservationRoots::All,
            opaque_intrinsics: true,
            explicit_faults: true,
            terminal_traps: true,
        }
    }

    /// State at every exceptional boundary is assumed unobserved. Fault,
    /// memory, and intrinsic events remain ordered in the IR.
    pub fn assume_unobserved() -> Self {
        Self {
            memory: MemoryObservationRoots::None,
            opaque_intrinsics: false,
            explicit_faults: false,
            terminal_traps: false,
        }
    }

    pub(crate) fn observes_node(&self, node: &Node) -> bool {
        if !node.may_fault() {
            return false;
        }
        match node {
            Node::Load { request, .. }
            | Node::LoadTry { request, .. }
            | Node::LoadCond { request, .. }
            | Node::Store { request, .. }
            | Node::StoreCond { request, .. }
            | Node::ProbeWrite { request, .. } => self.memory.observes(request.class),
            Node::AtomicRmw { event, .. }
            | Node::AtomicCmpxchg { event, .. }
            | Node::LoadExcl { event, .. }
            | Node::StoreExcl { event, .. } => self.memory.observes(event.request().class),
            Node::Intrinsic { .. } | Node::IntrinsicMulti { .. } => self.opaque_intrinsics,
            Node::Fault { .. } | Node::TrapIf { .. } => self.explicit_faults,
            _ => false,
        }
    }

    pub(crate) fn observes_terminator(&self, terminator: &crate::ir::Terminator) -> bool {
        self.terminal_traps
            && matches!(
                terminator,
                crate::ir::Terminator::Trap { .. } | crate::ir::Terminator::ConditionalTrap { .. }
            )
    }
}

impl Default for ExceptionalStateRoots {
    fn default() -> Self {
        Self::strict()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LiveMask {
    limbs: Vec<u64>,
}

impl LiveMask {
    fn empty(parent: ParentReg) -> Self {
        Self {
            limbs: vec![0; usize::from(parent.bits).div_ceil(64)],
        }
    }

    fn range(parent: ParentReg, offset: u16, bits: u16) -> Self {
        let mut mask = Self::empty(parent);
        let end = offset.saturating_add(bits).min(parent.bits);
        for bit in offset.min(parent.bits)..end {
            mask.limbs[usize::from(bit / 64)] |= 1u64 << (bit % 64);
        }
        mask
    }

    fn full(parent: ParentReg) -> Self {
        Self::range(parent, 0, parent.bits)
    }

    fn union_assign(&mut self, other: &Self) {
        debug_assert_eq!(self.limbs.len(), other.limbs.len());
        for (left, right) in self.limbs.iter_mut().zip(&other.limbs) {
            *left |= *right;
        }
    }

    fn intersects(&self, other: &Self) -> bool {
        debug_assert_eq!(self.limbs.len(), other.limbs.len());
        self.limbs
            .iter()
            .zip(&other.limbs)
            .any(|(left, right)| left & right != 0)
    }

    fn subtract(&mut self, other: &Self) {
        debug_assert_eq!(self.limbs.len(), other.limbs.len());
        for (left, right) in self.limbs.iter_mut().zip(&other.limbs) {
            *left &= !right;
        }
    }

    fn is_empty(&self) -> bool {
        self.limbs.iter().all(|limb| *limb == 0)
    }
}

type RegisterLiveness = BTreeMap<ParentReg, LiveMask>;

fn add_live_mask(live: &mut RegisterLiveness, parent: ParentReg, mask: LiveMask) {
    live.entry(parent)
        .and_modify(|current| current.union_assign(&mask))
        .or_insert(mask);
}

fn add_live_range(live: &mut RegisterLiveness, parent: ParentReg, offset: u16, bits: u16) {
    add_live_mask(live, parent, LiveMask::range(parent, offset, bits));
}

fn add_live_parent(live: &mut RegisterLiveness, parent: ParentReg) {
    add_live_mask(live, parent, LiveMask::full(parent));
}

fn add_live_parents(live: &mut RegisterLiveness, parents: impl IntoIterator<Item = ParentReg>) {
    for parent in parents {
        add_live_parent(live, parent);
    }
}

fn merge_liveness(live: &mut RegisterLiveness, incoming: &RegisterLiveness) {
    for (&parent, mask) in incoming {
        add_live_mask(live, parent, mask.clone());
    }
}

fn range_for_write(view: RegisterView) -> LiveMask {
    match view.write {
        WriteKind::Merge => LiveMask::range(view.parent, view.offset, view.bits),
        WriteKind::Replace | WriteKind::ZeroExtend | WriteKind::Exact => {
            LiveMask::full(view.parent)
        }
    }
}

fn write_is_live(live: &RegisterLiveness, view: RegisterView) -> bool {
    live.get(&view.parent)
        .is_some_and(|current| current.intersects(&range_for_write(view)))
}

fn kill_written_range(live: &mut RegisterLiveness, view: RegisterView) {
    kill_live_mask(live, view.parent, range_for_write(view));
}

fn kill_exact_range(live: &mut RegisterLiveness, view: RegisterView) {
    kill_live_mask(
        live,
        view.parent,
        LiveMask::range(view.parent, view.offset, view.bits),
    );
}

fn kill_live_mask(live: &mut RegisterLiveness, parent: ParentReg, written: LiveMask) {
    let remove = if let Some(current) = live.get_mut(&parent) {
        current.subtract(&written);
        current.is_empty()
    } else {
        false
    };
    if remove {
        live.remove(&parent);
    }
}

/// The resolved exit roots of one DCE run: either one legacy seed applied to
/// every exposing terminator, or one seed per [`ExitKind`] plus the callee
/// summaries in effect at each call block.
enum ExitSeeds<'a> {
    Uniform(RegisterLiveness),
    PerExit {
        roots: BTreeMap<ExitKind, RegisterLiveness>,
        policy: &'a ExitLivenessPolicy,
    },
}

impl<'a> ExitSeeds<'a> {
    fn resolve(
        function: &Function,
        exit_liveness: &'a ExitLiveness,
        universe: &BTreeSet<ParentReg>,
        file: &RegisterFile,
    ) -> Result<Self, FunctionError> {
        Ok(match exit_liveness {
            ExitLiveness::AllWritten => {
                Self::Uniform(resolve_roots(&ExitRoots::AllWritten, universe, file))
            }
            ExitLiveness::Explicit(values) => {
                let mut seed = RegisterLiveness::new();
                add_live_parents(&mut seed, values.iter().copied());
                Self::Uniform(seed)
            }
            ExitLiveness::ExplicitSlices(values) => Self::Uniform(resolve_roots(
                &ExitRoots::ExplicitSlices(values.clone()),
                universe,
                file,
            )),
            ExitLiveness::PerExit(policy) => {
                policy.validate(function, file)?;
                Self::PerExit {
                    roots: ExitKind::ALL
                        .into_iter()
                        .map(|exit| (exit, resolve_roots(policy.roots(exit), universe, file)))
                        .collect(),
                    policy,
                }
            }
        })
    }

    /// The registers live at the boundary of `block`: its successors'
    /// live-in state plus whatever its terminator exposes to the outside.
    fn boundary_liveness(
        &self,
        id: BlockId,
        block: &BasicBlock,
        live_in: &BTreeMap<BlockId, RegisterLiveness>,
    ) -> RegisterLiveness {
        let mut live = RegisterLiveness::new();
        let merge_successor = |live: &mut RegisterLiveness, successor: BlockId| {
            if let Some(incoming) = live_in.get(&successor) {
                merge_liveness(live, incoming);
            }
        };
        match self {
            Self::Uniform(seed) => {
                for successor in block.successors() {
                    merge_successor(&mut live, successor);
                }
                if block.terminator.exposes_register_state() {
                    merge_liveness(&mut live, seed);
                }
            }
            Self::PerExit { roots, policy } => {
                let merge_target = |live: &mut RegisterLiveness, target: &CfgTarget| match target {
                    CfgTarget::Block { block, .. } => merge_successor(live, *block),
                    CfgTarget::Direct { .. } => merge_liveness(live, &roots[&ExitKind::Direct]),
                    CfgTarget::Indirect { .. } => {
                        merge_liveness(live, &roots[&ExitKind::Indirect]);
                    }
                };
                match &block.terminator {
                    Terminator::Call { continuation, .. } => {
                        let summary = policy.call_summary(id);
                        if summary.is_none_or(|summary| summary.returns) {
                            if let Some(continuation) = continuation {
                                merge_target(&mut live, continuation);
                            }
                            if let Some(summary) = summary {
                                for output in &summary.outputs {
                                    live.remove(output);
                                }
                            }
                        }
                        merge_liveness(&mut live, &roots[&ExitKind::Call]);
                        if let Some(summary) = summary {
                            add_live_parents(&mut live, summary.inputs.iter().copied());
                        }
                    }
                    Terminator::Jump(target) => merge_target(&mut live, target),
                    Terminator::Branch {
                        taken, fallthrough, ..
                    } => {
                        merge_target(&mut live, taken);
                        merge_target(&mut live, fallthrough);
                    }
                    Terminator::Switch { cases, default, .. } => {
                        for (_, target) in cases {
                            merge_target(&mut live, target);
                        }
                        merge_target(&mut live, default);
                    }
                    Terminator::ConditionalTrap { fallthrough, .. } => {
                        merge_target(&mut live, fallthrough);
                    }
                    Terminator::Repeat { continuation } => {
                        merge_target(&mut live, continuation);
                        merge_liveness(&mut live, &roots[&ExitKind::Repeat]);
                    }
                    Terminator::Return { .. } => {
                        merge_liveness(&mut live, &roots[&ExitKind::Return]);
                    }
                    Terminator::Stop { reason } => {
                        if !matches!(reason, ControlStopReason::ArchitecturallyUnreachable) {
                            merge_liveness(&mut live, &roots[&ExitKind::Stop]);
                        }
                    }
                    Terminator::Trap { .. } | Terminator::Unreachable => {}
                }
            }
        }
        live
    }

    /// The pre-trap state a terminal trap exposes when
    /// [`ExceptionalStateRoots::terminal_traps`] observes it.
    fn trap_roots(&self, universe: &BTreeSet<ParentReg>) -> RegisterLiveness {
        match self {
            Self::Uniform(_) => {
                let mut all = RegisterLiveness::new();
                add_live_parents(&mut all, universe.iter().copied());
                all
            }
            Self::PerExit { roots, .. } => roots[&ExitKind::Trap].clone(),
        }
    }
}

fn resolve_roots(
    roots: &ExitRoots,
    universe: &BTreeSet<ParentReg>,
    file: &RegisterFile,
) -> RegisterLiveness {
    let mut seed = RegisterLiveness::new();
    match roots {
        ExitRoots::AllWritten => add_live_parents(&mut seed, universe.iter().copied()),
        ExitRoots::Explicit(values) => add_live_parents(&mut seed, values.iter().copied()),
        ExitRoots::ExplicitSlices(values) => {
            for register in values {
                let view = register_view(*register, file);
                add_live_range(&mut seed, view.parent, view.offset, view.bits);
            }
        }
    }
    seed
}

#[derive(Clone, Debug)]
pub struct RegisterDceConfig {
    pub exit_liveness: ExitLiveness,
    pub exceptional_state: ExceptionalStateRoots,
}

impl Default for RegisterDceConfig {
    fn default() -> Self {
        Self {
            exit_liveness: ExitLiveness::AllWritten,
            exceptional_state: ExceptionalStateRoots::strict(),
        }
    }
}

#[derive(Clone, Default, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RegisterDceStats {
    pub register_writes_eliminated: usize,
    pub pure_nodes_eliminated: usize,
    pub dataflow_iterations: usize,
    pub mappings: crate::ir::FunctionTransformMappings,
}

impl Function {
    /// Remove cross-instruction register mutations proven overwritten before any
    /// read or declared exit. Liveness is tracked as exact bit ranges inside each
    /// manifest-normalized parent, including structured opaque slice effects.
    pub fn eliminate_dead_register_writes(
        &mut self,
        arch: &ArchManifest,
        config: &RegisterDceConfig,
    ) -> Result<RegisterDceStats, FunctionError> {
        self.transactional_transform(|candidate| {
            candidate.eliminate_dead_register_writes_in_place(arch, config, Admission::Validate)
        })
    }

    pub(crate) fn eliminate_dead_register_writes_in_place(
        &mut self,
        arch: &ArchManifest,
        config: &RegisterDceConfig,
        admission: Admission,
    ) -> Result<RegisterDceStats, FunctionError> {
        self.admit_destructive_transform(admission)?;
        let mapping_snapshot = crate::ir::origin::FunctionMappingSnapshot::capture(self);

        let mut stats = RegisterDceStats::default();
        for (_, _, local) in self.optimize_fragments_preserving_outer_values_in_place(
            OptimizeConfig::default(),
            Admission::Prevalidated,
        )? {
            stats.pure_nodes_eliminated += local.dead_nodes_eliminated;
        }

        let universe = collect_registers(self, &arch.register_file);
        let seeds =
            ExitSeeds::resolve(self, &config.exit_liveness, &universe, &arch.register_file)?;
        let trap_roots = seeds.trap_roots(&universe);
        let mut live_in: BTreeMap<_, RegisterLiveness> = self
            .blocks
            .keys()
            .map(|&id| (id, RegisterLiveness::new()))
            .collect();

        loop {
            stats.dataflow_iterations += 1;
            let mut changed = false;
            for (&id, block) in self.blocks.iter().rev() {
                let mut live = seeds.boundary_liveness(id, block, &live_in);
                transfer_block(
                    block,
                    &mut live,
                    &universe,
                    &trap_roots,
                    &arch.register_file,
                    &config.exceptional_state,
                );
                if live_in.get(&id) != Some(&live) {
                    live_in.insert(id, live);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let boundaries: BTreeMap<_, _> = self
            .blocks
            .iter()
            .map(|(&id, block)| (id, seeds.boundary_liveness(id, block, &live_in)))
            .collect();
        for (&id, block) in self.blocks.iter_mut() {
            let mut live = boundaries[&id].clone();
            let mut checkpoint_live = RegisterLiveness::new();
            root_terminal_exceptional_register_state(
                block,
                &mut live,
                &mut checkpoint_live,
                &trap_roots,
                &config.exceptional_state,
            );
            let continues_previous_transaction = (0..block.fragments.len())
                .map(|fragment| fragment_continues_previous_transaction(&block.fragments, fragment))
                .collect::<Vec<_>>();
            for (fragment_index, fragment) in block.fragments.iter_mut().enumerate().rev() {
                let mut kept = Vec::with_capacity(fragment.nodes.len());
                for (node_id, node) in fragment
                    .node_ids
                    .drain(..)
                    .zip(fragment.nodes.drain(..))
                    .rev()
                {
                    let observes_exception = config.exceptional_state.observes_node(&node);
                    if observes_exception {
                        root_exceptional_register_state(
                            fragment.transaction,
                            &mut live,
                            &mut checkpoint_live,
                            &universe,
                        );
                    }
                    if matches!(node, Node::Commit) {
                        discharge_checkpoint_liveness(&mut live, &mut checkpoint_live);
                    }
                    match &node {
                        Node::WriteRegCond { reg, policy, .. } => {
                            let view = register_write_view(*reg, &arch.register_file, *policy);
                            if !write_is_live(&live, view) {
                                stats.register_writes_eliminated += 1;
                                continue;
                            }
                            // False keeps the incoming range live.
                        }
                        Node::WriteReg { reg, policy, .. } => {
                            let view = register_write_view(*reg, &arch.register_file, *policy);
                            if !write_is_live(&live, view) {
                                stats.register_writes_eliminated += 1;
                                continue;
                            }
                            kill_written_range(&mut live, view);
                        }
                        Node::ReadReg { reg, .. } => {
                            let view = register_view(*reg, &arch.register_file);
                            add_live_range(&mut live, view.parent, view.offset, view.bits);
                        }
                        Node::Intrinsic { descriptor, .. }
                        | Node::IntrinsicMulti { descriptor, .. }
                            if !observes_exception
                                || !matches!(
                                    fragment.transaction,
                                    TransactionModel::Progressive
                                ) =>
                        {
                            apply_opaque_register_clobbers(
                                descriptor,
                                &mut live,
                                &arch.register_file,
                                &universe,
                            );
                            add_opaque_register_reads(
                                descriptor,
                                &mut live,
                                &arch.register_file,
                                &universe,
                            );
                        }
                        _ => {}
                    }
                    kept.push((node_id, node));
                }
                kept.reverse();
                (fragment.node_ids, fragment.nodes) = kept.into_iter().unzip();
                if !continues_previous_transaction[fragment_index] {
                    discharge_checkpoint_liveness(&mut live, &mut checkpoint_live);
                }
            }
        }
        for (_, _, local) in self.optimize_fragments_preserving_outer_values_in_place(
            OptimizeConfig::default(),
            Admission::Prevalidated,
        )? {
            stats.pure_nodes_eliminated += local.dead_nodes_eliminated;
        }
        self.refresh_ordered_bundles()?;
        // The enclosing transaction validates the result before publishing it.
        stats.mappings = mapping_snapshot.finish(self, &BTreeMap::new(), &BTreeMap::new());
        Ok(stats)
    }
}

impl Function {
    /// Every manifest-normalized parent register the function reads, writes,
    /// or names in an opaque register effect: the set [`ExitRoots::AllWritten`]
    /// roots. An opaque effect on all registers or flags contributes every
    /// parent the manifest's register file declares.
    pub fn referenced_parent_registers(&self, arch: &ArchManifest) -> BTreeSet<ParentReg> {
        collect_registers(self, &arch.register_file)
    }
}

fn collect_registers(function: &Function, file: &RegisterFile) -> BTreeSet<ParentReg> {
    let mut out = BTreeSet::new();
    for block in function.blocks.values() {
        for fragment in &block.fragments {
            for node in &fragment.nodes {
                match node {
                    Node::ReadReg { reg, .. }
                    | Node::WriteReg { reg, .. }
                    | Node::WriteRegCond { reg, .. } => {
                        out.insert(register_view(*reg, file).parent);
                    }
                    Node::Intrinsic { descriptor, .. }
                    | Node::IntrinsicMulti { descriptor, .. } => {
                        for effect in &descriptor.registers {
                            match effect.target {
                                OpaqueRegisterTarget::Slice(register)
                                | OpaqueRegisterTarget::Flag(register) => {
                                    out.insert(register_view(register, file).parent);
                                }
                                OpaqueRegisterTarget::Storage(id) => {
                                    out.insert(clobber_parent(id, file));
                                }
                                OpaqueRegisterTarget::AllRegisters
                                | OpaqueRegisterTarget::AllFlags
                                | OpaqueRegisterTarget::AllArchitecturalState => {
                                    out.extend(manifest_parent_registers(file));
                                }
                                _ => {
                                    out.extend(manifest_parent_registers(file));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

fn transfer_block(
    block: &crate::ir::BasicBlock,
    live: &mut RegisterLiveness,
    universe: &BTreeSet<ParentReg>,
    trap_roots: &RegisterLiveness,
    file: &RegisterFile,
    exceptional_state: &ExceptionalStateRoots,
) {
    let mut checkpoint_live = RegisterLiveness::new();
    root_terminal_exceptional_register_state(
        block,
        live,
        &mut checkpoint_live,
        trap_roots,
        exceptional_state,
    );
    for (fragment_index, fragment) in block.fragments.iter().enumerate().rev() {
        for node in fragment.nodes.iter().rev() {
            let observes_exception = exceptional_state.observes_node(node);
            if observes_exception {
                root_exceptional_register_state(
                    fragment.transaction,
                    live,
                    &mut checkpoint_live,
                    universe,
                );
            }
            if matches!(node, Node::Commit) {
                discharge_checkpoint_liveness(live, &mut checkpoint_live);
            }
            match node {
                Node::WriteReg { reg, policy, .. } => {
                    let view = register_write_view(*reg, file, *policy);
                    if write_is_live(live, view) {
                        kill_written_range(live, view);
                    }
                }
                Node::ReadReg { reg, .. } => {
                    let view = register_view(*reg, file);
                    add_live_range(live, view.parent, view.offset, view.bits);
                }
                Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. }
                    if !observes_exception
                        || !matches!(fragment.transaction, TransactionModel::Progressive) =>
                {
                    apply_opaque_register_clobbers(descriptor, live, file, universe);
                    add_opaque_register_reads(descriptor, live, file, universe);
                }
                _ => {}
            }
        }
        if !fragment_continues_previous_transaction(&block.fragments, fragment_index) {
            discharge_checkpoint_liveness(live, &mut checkpoint_live);
        }
    }
    debug_assert!(checkpoint_live.is_empty());
}

fn root_exceptional_register_state(
    transaction: TransactionModel,
    live: &mut RegisterLiveness,
    checkpoint_live: &mut RegisterLiveness,
    universe: &BTreeSet<ParentReg>,
) {
    match transaction {
        TransactionModel::Progressive => add_live_parents(live, universe.iter().copied()),
        TransactionModel::Restartable
        | TransactionModel::PermittedMemorySubset
        | TransactionModel::Aarch64StructuredStore => {
            add_live_parents(checkpoint_live, universe.iter().copied());
        }
    }
}

/// Root the state a terminal trap exposes: `trap_roots` is the whole
/// universe under the uniform exit policies and the [`ExitKind::Trap`] roots
/// under a per-exit policy. As for an in-fragment fault, a restartable
/// transaction exposes its checkpoint rather than its in-flight state.
fn root_terminal_exceptional_register_state(
    block: &crate::ir::BasicBlock,
    live: &mut RegisterLiveness,
    checkpoint_live: &mut RegisterLiveness,
    trap_roots: &RegisterLiveness,
    exceptional_state: &ExceptionalStateRoots,
) {
    if !exceptional_state.observes_terminator(&block.terminator) {
        return;
    }
    match block.fragments.last().map(|fragment| fragment.transaction) {
        Some(TransactionModel::Progressive) | None => merge_liveness(live, trap_roots),
        Some(
            TransactionModel::Restartable
            | TransactionModel::PermittedMemorySubset
            | TransactionModel::Aarch64StructuredStore,
        ) => {
            merge_liveness(checkpoint_live, trap_roots);
        }
    }
}

fn discharge_checkpoint_liveness(
    live: &mut RegisterLiveness,
    checkpoint_live: &mut RegisterLiveness,
) {
    merge_liveness(live, checkpoint_live);
    checkpoint_live.clear();
}

fn fragment_continues_previous_transaction(
    fragments: &[crate::ir::Fragment],
    fragment_index: usize,
) -> bool {
    let region = fragments[fragment_index].transaction_region;
    region.is_some()
        && fragment_index > 0
        && fragments[fragment_index - 1].transaction_region == region
}

pub(crate) fn manifest_parent_registers(
    file: &RegisterFile,
) -> impl Iterator<Item = ParentReg> + '_ {
    file.banks.iter().flat_map(move |bank| {
        let bits = bank.widths.iter().copied().max().unwrap_or(1);
        (0..u32::from(bank.count)).map(move |index| ParentReg {
            id: RegisterId {
                cid: bank.base_cid + index,
                arch: file.stack_pointer.id.arch,
                offset: 0,
                role: bank.role,
            },
            bits,
        })
    })
}

fn apply_opaque_register_clobbers(
    descriptor: &architectura_core::OpaqueIntrinsic,
    live: &mut RegisterLiveness,
    file: &RegisterFile,
    universe: &BTreeSet<ParentReg>,
) {
    for effect in &descriptor.registers {
        let policy = match effect.effect {
            OpaqueRegisterEffectKind::Write { policy, .. } => Some(policy),
            OpaqueRegisterEffectKind::Undefined | OpaqueRegisterEffectKind::ConservativeClobber => {
                None
            }
            OpaqueRegisterEffectKind::Read | OpaqueRegisterEffectKind::Preserved => continue,
            _ => {
                live.clear();
                continue;
            }
        };
        match effect.target {
            OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => {
                if let Some(policy) = policy {
                    kill_written_range(live, register_write_view(register, file, policy));
                } else {
                    kill_exact_range(live, register_view(register, file));
                }
            }
            OpaqueRegisterTarget::Storage(id) => {
                for parent in clobbered_parents(id, universe, file) {
                    live.remove(&parent);
                }
            }
            OpaqueRegisterTarget::AllArchitecturalState => live.clear(),
            OpaqueRegisterTarget::AllRegisters => {
                live.retain(|parent, _| parent.id.role == architectura_core::RegisterRole::Flag);
            }
            OpaqueRegisterTarget::AllFlags => {
                live.retain(|parent, _| parent.id.role != architectura_core::RegisterRole::Flag);
            }
            _ => live.clear(),
        }
    }
}

fn add_opaque_register_reads(
    descriptor: &architectura_core::OpaqueIntrinsic,
    live: &mut RegisterLiveness,
    file: &RegisterFile,
    universe: &BTreeSet<ParentReg>,
) {
    for effect in &descriptor.registers {
        if !matches!(effect.effect, OpaqueRegisterEffectKind::Read) {
            continue;
        }
        match effect.target {
            OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => {
                let view = register_view(register, file);
                add_live_range(live, view.parent, view.offset, view.bits);
            }
            OpaqueRegisterTarget::Storage(id) => {
                add_live_parents(live, clobbered_parents(id, universe, file));
            }
            OpaqueRegisterTarget::AllArchitecturalState => {
                add_live_parents(live, universe.iter().copied());
            }
            OpaqueRegisterTarget::AllRegisters => {
                add_live_parents(
                    live,
                    universe
                        .iter()
                        .copied()
                        .filter(|parent| parent.id.role != architectura_core::RegisterRole::Flag),
                );
            }
            OpaqueRegisterTarget::AllFlags => {
                add_live_parents(
                    live,
                    universe
                        .iter()
                        .copied()
                        .filter(|parent| parent.id.role == architectura_core::RegisterRole::Flag),
                );
            }
            _ => {
                add_live_parents(live, universe.iter().copied());
            }
        }
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use super::*;
    use architectura_core::{
        ControlEffect, ControlStopReason, FaultClass, FaultKind, FaultTrigger, IrEmitter,
        RegisterDesc, TransactionModel,
    };

    use crate::ir::{BasicBlock, BlockId, Fragment, RtlEmitter, Terminator, TransactionRegionId};

    fn rax() -> RegisterDesc {
        RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64)
    }

    fn rtl_fragment(
        transaction: TransactionModel,
        build: impl FnOnce(&mut RtlEmitter),
    ) -> Fragment {
        let mut emitter = RtlEmitter::new();
        emitter.set_transaction_model(transaction);
        build(&mut emitter);
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    fn write(emitter: &mut RtlEmitter, value: u64) {
        let value = emitter.imm(value, 64);
        emitter.write_reg(rax(), value);
    }

    fn fault(emitter: &mut RtlEmitter) {
        emitter.fault(FaultKind::new(
            "register-dce-test",
            FaultTrigger::Undefined,
            FaultClass::Fault,
        ));
    }

    fn complete_function(fragments: Vec<Fragment>) -> Function {
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments = fragments;
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        function
    }

    fn exceptional_only_config() -> RegisterDceConfig {
        RegisterDceConfig {
            exit_liveness: ExitLiveness::Explicit(BTreeSet::new()),
            exceptional_state: ExceptionalStateRoots::strict(),
        }
    }

    fn has_register_write(fragment: &Fragment) -> bool {
        fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::WriteReg { .. }))
    }

    fn remaining_write_constants(fragment: &Fragment) -> Vec<u64> {
        fragment
            .nodes
            .iter()
            .filter_map(|node| match node {
                Node::WriteReg { value, .. } => fragment.nodes.iter().find_map(|producer| {
                    if let Node::Const {
                        dst,
                        value: constant,
                    } = producer
                    {
                        (*dst == *value).then_some(*constant)
                    } else {
                        None
                    }
                }),
                _ => None,
            })
            .collect()
    }

    fn stopped_function(reason: ControlStopReason) -> Function {
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block
            .fragments
            .push(rtl_fragment(TransactionModel::Restartable, |emitter| {
                write(emitter, 1)
            }));
        block.terminator = Terminator::Stop { reason };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        function
    }

    #[test]
    fn halt_and_wait_root_exit_register_state_when_fault_state_is_unobserved() {
        for reason in [ControlStopReason::Halt, ControlStopReason::Wait] {
            let mut function = stopped_function(reason);
            let stats = function
                .eliminate_dead_register_writes(
                    &crate::x86::X86_MANIFEST,
                    &RegisterDceConfig {
                        exit_liveness: ExitLiveness::AllWritten,
                        exceptional_state: ExceptionalStateRoots::assume_unobserved(),
                    },
                )
                .unwrap();

            assert_eq!(stats.register_writes_eliminated, 0, "{reason:?}");
            assert!(has_register_write(
                &function.block(BlockId(0)).unwrap().fragments[0]
            ));
        }
    }

    #[test]
    fn architecturally_unreachable_stop_does_not_root_exit_register_state() {
        let mut function = stopped_function(ControlStopReason::ArchitecturallyUnreachable);
        let stats = function
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig {
                    exit_liveness: ExitLiveness::AllWritten,
                    exceptional_state: ExceptionalStateRoots::assume_unobserved(),
                },
            )
            .unwrap();

        assert_eq!(stats.register_writes_eliminated, 1);
        assert!(!has_register_write(
            &function.block(BlockId(0)).unwrap().fragments[0]
        ));
    }

    #[test]
    fn restartable_fault_roots_latest_explicit_commit() {
        let fragment = rtl_fragment(TransactionModel::Restartable, |emitter| {
            write(emitter, 1);
            emitter.commit_effects();
            write(emitter, 2);
            fault(emitter);
        });
        let mut function = complete_function(vec![fragment]);

        let stats = function
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &exceptional_only_config())
            .unwrap();

        assert_eq!(stats.register_writes_eliminated, 1);
        assert_eq!(
            remaining_write_constants(&function.block(BlockId(0)).unwrap().fragments[0]),
            vec![1],
            "the committed value, not the rolled-back post-commit value, is fault-visible"
        );
    }

    #[test]
    fn restartable_terminal_trap_roots_latest_commit_independently_of_exit_liveness() {
        let fragment = rtl_fragment(TransactionModel::Restartable, |emitter| {
            write(emitter, 1);
            emitter.commit_effects();
            write(emitter, 2);
        });
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Trap {
            trap: architectura_core::ControlTrap::new(
                FaultKind::new(
                    "register-dce-terminal-test",
                    FaultTrigger::Undefined,
                    FaultClass::Fault,
                ),
                architectura_core::TrapPayload::None,
            ),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let stats = function
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &exceptional_only_config())
            .unwrap();

        assert_eq!(stats.register_writes_eliminated, 1);
        assert_eq!(
            remaining_write_constants(&function.block(BlockId(0)).unwrap().fragments[0]),
            vec![1],
            "terminal exceptional state observes the checkpoint even when normal exit liveness is empty"
        );
    }

    #[test]
    fn rollback_fault_roots_the_entry_of_its_fragment_transaction() {
        for transaction in [
            TransactionModel::Restartable,
            TransactionModel::PermittedMemorySubset,
        ] {
            let first = rtl_fragment(TransactionModel::Restartable, |emitter| write(emitter, 1));
            let second = rtl_fragment(transaction, |emitter| {
                write(emitter, 2);
                fault(emitter);
            });
            let mut function = complete_function(vec![first, second]);

            function
                .eliminate_dead_register_writes(
                    &crate::x86::X86_MANIFEST,
                    &exceptional_only_config(),
                )
                .unwrap();

            let block = function.block(BlockId(0)).unwrap();
            assert!(
                has_register_write(&block.fragments[0]),
                "{transaction:?} must preserve the register state at the second fragment's entry"
            );
            assert!(
                !has_register_write(&block.fragments[1]),
                "{transaction:?} rolls the second fragment's write back on the fault"
            );
        }
    }

    #[test]
    fn shared_transaction_region_rolls_back_across_fragment_boundary() {
        let mut first = rtl_fragment(TransactionModel::Restartable, |emitter| write(emitter, 1));
        let mut second = rtl_fragment(TransactionModel::Restartable, |emitter| {
            write(emitter, 2);
            fault(emitter);
        });
        first.transaction_region = Some(TransactionRegionId(7));
        second.transaction_region = Some(TransactionRegionId(7));
        let mut function = complete_function(vec![first, second]);

        let stats = function
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &exceptional_only_config())
            .unwrap();

        assert_eq!(stats.register_writes_eliminated, 2);
        assert!(function
            .block(BlockId(0))
            .unwrap()
            .fragments
            .iter()
            .all(|fragment| !has_register_write(fragment)));
    }

    #[test]
    fn progressive_fault_roots_immediate_pre_fault_state() {
        let first = rtl_fragment(TransactionModel::Restartable, |emitter| write(emitter, 1));
        let second = rtl_fragment(TransactionModel::Progressive, |emitter| {
            write(emitter, 2);
            fault(emitter);
        });
        let mut function = complete_function(vec![first, second]);

        function
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &exceptional_only_config())
            .unwrap();

        let block = function.block(BlockId(0)).unwrap();
        assert!(!has_register_write(&block.fragments[0]));
        assert_eq!(remaining_write_constants(&block.fragments[1]), vec![2]);
    }

    // ───────────── per-exit liveness and call effects ─────────────

    fn rcx() -> RegisterDesc {
        RegisterDesc::physical(crate::x86::regmap::RCX, crate::x86::regmap::ARCH, 64)
    }

    fn zf() -> RegisterDesc {
        crate::x86::regmap::flag(crate::x86::regmap::ZF)
    }

    fn parent(register: RegisterDesc) -> ParentReg {
        register_view(register, &crate::x86::X86_MANIFEST.register_file).parent
    }

    fn parents(registers: impl IntoIterator<Item = RegisterDesc>) -> BTreeSet<ParentReg> {
        registers.into_iter().map(parent).collect()
    }

    fn write_to(emitter: &mut RtlEmitter, register: RegisterDesc, value: u64) {
        let value = emitter.imm(value, register.bits);
        emitter.write_reg(register, value);
    }

    fn complete_cfg(blocks: Vec<BasicBlock>) -> Function {
        let mut function = Function::new(blocks[0].id);
        for block in blocks {
            function.insert_block(block);
        }
        function.mark_complete().unwrap();
        function
    }

    fn summary(
        inputs: impl IntoIterator<Item = RegisterDesc>,
        outputs: impl IntoIterator<Item = RegisterDesc>,
        returns: bool,
    ) -> crate::ir::CallSummary {
        crate::ir::CallSummary {
            inputs: parents(inputs),
            outputs: parents(outputs),
            memory: crate::ir::CallMemoryEffect::Unknown,
            returns,
        }
    }

    fn per_exit(policy: ExitLivenessPolicy) -> RegisterDceConfig {
        RegisterDceConfig {
            exit_liveness: ExitLiveness::PerExit(policy),
            exceptional_state: ExceptionalStateRoots::strict(),
        }
    }

    /// `B0: write ZF; call f -> B1`, `B1: RAX = zext(ZF); return`.
    fn write_flag_call_read_flag() -> Function {
        let mut b0 = BasicBlock::new(BlockId(0), 0x1000);
        b0.fragments
            .push(rtl_fragment(TransactionModel::Restartable, |emitter| {
                write_to(emitter, zf(), 1)
            }));
        b0.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0xdead),
            continuation: Some(crate::ir::test_cfg_block(BlockId(1))),
        };
        let mut b1 = BasicBlock::new(BlockId(1), 0x1010);
        b1.fragments
            .push(rtl_fragment(TransactionModel::Restartable, |emitter| {
                let flag = emitter.reg(zf());
                let wide = emitter.zext(flag, 64);
                emitter.write_reg(rax(), wide);
            }));
        b1.terminator = Terminator::Return { target: None };
        complete_cfg(vec![b0, b1])
    }

    fn flag_writes_in(function: &Function, block: BlockId) -> usize {
        function.block(block).unwrap().fragments[0]
            .nodes
            .iter()
            .filter(|node| matches!(node, Node::WriteReg { reg, .. } if *reg == zf()))
            .count()
    }

    #[test]
    fn a_flag_written_before_a_call_and_read_after_it_dies_only_under_a_flags_dead_at_call_policy()
    {
        let mut default = write_flag_call_read_flag();
        let stats = default
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig::default(),
            )
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 0);
        assert_eq!(flag_writes_in(&default, BlockId(0)), 1);

        // The callee clobbers ZF and reads nothing: the pre-call write cannot
        // reach the continuation's read, and nothing else observes it.
        let policy = ExitLivenessPolicy {
            call: ExitRoots::Explicit(BTreeSet::new()),
            calls: Some(summary([], [zf()], true)),
            ..ExitLivenessPolicy::default()
        };
        let mut narrowed = write_flag_call_read_flag();
        let stats = narrowed
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);
        assert_eq!(flag_writes_in(&narrowed, BlockId(0)), 0);
        assert!(
            has_register_write(&narrowed.block(BlockId(1)).unwrap().fragments[0]),
            "the continuation's own write is untouched"
        );

        // Without a clobber the continuation's read keeps the write live even
        // though the call itself exposes nothing.
        let policy = ExitLivenessPolicy {
            call: ExitRoots::Explicit(BTreeSet::new()),
            calls: Some(summary([], [], true)),
            ..ExitLivenessPolicy::default()
        };
        let mut kept = write_flag_call_read_flag();
        let stats = kept
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 0);

        // A callee that reads ZF keeps it live even though it also clobbers it.
        let policy = ExitLivenessPolicy {
            call: ExitRoots::Explicit(BTreeSet::new()),
            calls: Some(summary([zf()], [zf()], true)),
            ..ExitLivenessPolicy::default()
        };
        let mut read_by_callee = write_flag_call_read_flag();
        let stats = read_by_callee
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 0);
    }

    /// `B0: RAX = 1; RCX = 2; call f -> B1`, `B1: return`.
    fn two_writes_then_call() -> Function {
        let mut b0 = BasicBlock::new(BlockId(0), 0x2000);
        b0.fragments
            .push(rtl_fragment(TransactionModel::Restartable, |emitter| {
                write_to(emitter, rax(), 1);
                write_to(emitter, rcx(), 2);
            }));
        b0.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0xbeef),
            continuation: Some(crate::ir::test_cfg_block(BlockId(1))),
        };
        let mut b1 = BasicBlock::new(BlockId(1), 0x2010);
        b1.terminator = Terminator::Return { target: None };
        complete_cfg(vec![b0, b1])
    }

    #[test]
    fn call_clobbers_kill_pre_call_writes_unless_the_callee_reads_them() {
        let mut default = two_writes_then_call();
        let stats = default
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig::default(),
            )
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 0);

        // The callee reads RCX and clobbers both; the return exposes every
        // written register, but that state is the callee's, not the caller's.
        let policy = ExitLivenessPolicy {
            call: ExitRoots::Explicit(BTreeSet::new()),
            calls: Some(summary([rcx()], [rax(), rcx()], true)),
            ..ExitLivenessPolicy::default()
        };
        let mut function = two_writes_then_call();
        let stats = function
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);
        assert_eq!(
            remaining_write_constants(&function.block(BlockId(0)).unwrap().fragments[0]),
            vec![2],
            "RCX (read by the callee) survives, RAX (clobbered, unread) does not"
        );

        // `AllWritten` call roots mean the callee may read anything, so a
        // clobber can never make a pre-call write dead.
        let policy = ExitLivenessPolicy {
            calls: Some(summary([], [rax(), rcx()], true)),
            ..ExitLivenessPolicy::default()
        };
        let mut function = two_writes_then_call();
        let stats = function
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 0);
    }

    #[test]
    fn a_non_returning_call_cuts_the_continuation_edge() {
        let policy = ExitLivenessPolicy {
            call: ExitRoots::Explicit(BTreeSet::new()),
            calls: Some(summary([], [], false)),
            ..ExitLivenessPolicy::default()
        };
        let mut function = write_flag_call_read_flag();
        let stats = function
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);
        assert_eq!(flag_writes_in(&function, BlockId(0)), 0);
    }

    #[test]
    fn per_site_summaries_override_the_default_and_must_name_call_blocks() {
        // The default summary would keep ZF (the callee reads it); the site
        // override says this particular callee clobbers it instead.
        let mut policy = ExitLivenessPolicy {
            call: ExitRoots::Explicit(BTreeSet::new()),
            calls: Some(summary([zf()], [], true)),
            ..ExitLivenessPolicy::default()
        };
        policy
            .call_sites
            .insert(BlockId(0), summary([], [zf()], true));
        let mut function = write_flag_call_read_flag();
        let stats = function
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);

        for (block, expected) in [
            (
                BlockId(1),
                FunctionError::InvalidRegisterDcePolicy(RegisterDcePolicyError::CallSiteNotACall(
                    BlockId(1),
                )),
            ),
            (
                BlockId(7),
                FunctionError::InvalidRegisterDcePolicy(RegisterDcePolicyError::CallSiteNotFound(
                    BlockId(7),
                )),
            ),
        ] {
            let mut policy = ExitLivenessPolicy::default();
            policy.call_sites.insert(block, summary([], [], true));
            let mut function = write_flag_call_read_flag();
            let error = function
                .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
                .unwrap_err();
            assert_eq!(error, expected);
            assert_eq!(
                flag_writes_in(&function, BlockId(0)),
                1,
                "a rejected policy transforms nothing"
            );
        }
    }

    #[test]
    fn summarize_calls_fills_the_per_site_map_from_a_provider() {
        struct ClobbersFlags;
        impl crate::ir::CallSummaryProvider for ClobbersFlags {
            fn summarize(&self, site: crate::ir::CallSite<'_>) -> Option<crate::ir::CallSummary> {
                assert_eq!(site.block, BlockId(0));
                assert!(matches!(
                    site.target,
                    crate::ir::CfgTarget::Direct { va: 0xdead, .. }
                ));
                Some(summary([], [zf()], true))
            }
        }
        let function = write_flag_call_read_flag();
        let mut policy = ExitLivenessPolicy {
            call: ExitRoots::Explicit(BTreeSet::new()),
            ..ExitLivenessPolicy::default()
        };
        policy.summarize_calls(&function, &ClobbersFlags);
        assert_eq!(policy.call_sites.len(), 1);
        assert_eq!(
            policy
                .summarize_calls(&function, &crate::ir::ConservativeCallSummaries)
                .call_sites
                .len(),
            1,
            "a declining provider leaves existing entries alone"
        );
        let mut function = function;
        let stats = function
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);
    }

    #[test]
    fn non_canonical_policy_registers_are_rejected_before_any_transformation() {
        let eax = ParentReg {
            id: rax().id,
            bits: 32,
        };
        let root_policy = ExitLivenessPolicy {
            return_exit: ExitRoots::Explicit([eax].into_iter().collect()),
            ..ExitLivenessPolicy::default()
        };
        let mut function = two_writes_then_call();
        assert_eq!(
            function
                .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(root_policy))
                .unwrap_err(),
            FunctionError::InvalidRegisterDcePolicy(RegisterDcePolicyError::NonCanonicalExitRoot {
                exit: ExitKind::Return,
                parent: eax,
            })
        );

        let summary_policy = ExitLivenessPolicy {
            calls: Some(crate::ir::CallSummary {
                inputs: BTreeSet::new(),
                outputs: [eax].into_iter().collect(),
                memory: crate::ir::CallMemoryEffect::Unknown,
                returns: true,
            }),
            ..ExitLivenessPolicy::default()
        };
        assert_eq!(
            function
                .eliminate_dead_register_writes(
                    &crate::x86::X86_MANIFEST,
                    &per_exit(summary_policy)
                )
                .unwrap_err(),
            FunctionError::InvalidRegisterDcePolicy(
                RegisterDcePolicyError::NonCanonicalCallSummaryParent {
                    site: None,
                    parent: eax,
                }
            )
        );

        let slice_policy = ExitLivenessPolicy {
            stop: ExitRoots::ExplicitSlices(vec![RegisterDesc::new(rax().id, 0)]),
            ..ExitLivenessPolicy::default()
        };
        assert!(matches!(
            function
                .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(slice_policy))
                .unwrap_err(),
            FunctionError::InvalidRegisterDcePolicy(RegisterDcePolicyError::EmptyExitSlice {
                exit: ExitKind::Stop,
                ..
            })
        ));
        assert_eq!(
            remaining_write_constants(&function.block(BlockId(0)).unwrap().fragments[0]),
            vec![1, 2]
        );
    }

    #[test]
    fn the_default_per_exit_policy_is_all_written() {
        let shapes: Vec<Box<dyn Fn() -> Function>> = vec![
            Box::new(write_flag_call_read_flag),
            Box::new(two_writes_then_call),
            Box::new(|| stopped_function(ControlStopReason::Halt)),
            Box::new(|| stopped_function(ControlStopReason::ArchitecturallyUnreachable)),
            Box::new(|| {
                let mut block = BasicBlock::new(BlockId(0), 0x3000);
                block
                    .fragments
                    .push(rtl_fragment(TransactionModel::Restartable, |emitter| {
                        write_to(emitter, rax(), 1);
                        emitter.commit_effects();
                        write_to(emitter, rax(), 2);
                    }));
                block.terminator = Terminator::Jump(crate::ir::test_cfg_direct(0x4000));
                complete_cfg(vec![block])
            }),
        ];
        for shape in shapes {
            for exceptional_state in [
                ExceptionalStateRoots::strict(),
                ExceptionalStateRoots::assume_unobserved(),
            ] {
                let mut uniform = shape();
                let uniform_stats = uniform
                    .eliminate_dead_register_writes(
                        &crate::x86::X86_MANIFEST,
                        &RegisterDceConfig {
                            exit_liveness: ExitLiveness::AllWritten,
                            exceptional_state: exceptional_state.clone(),
                        },
                    )
                    .unwrap();
                let mut per_exit = shape();
                let per_exit_stats = per_exit
                    .eliminate_dead_register_writes(
                        &crate::x86::X86_MANIFEST,
                        &RegisterDceConfig {
                            exit_liveness: ExitLiveness::PerExit(ExitLivenessPolicy::default()),
                            exceptional_state,
                        },
                    )
                    .unwrap();
                assert_eq!(
                    uniform_stats.register_writes_eliminated,
                    per_exit_stats.register_writes_eliminated
                );
                for (id, block) in uniform.blocks() {
                    let other = per_exit.block(*id).unwrap();
                    assert_eq!(block.fragments.len(), other.fragments.len());
                    for (left, right) in block.fragments.iter().zip(&other.fragments) {
                        assert_eq!(format!("{:?}", left.nodes), format!("{:?}", right.nodes));
                    }
                }
            }
        }
    }

    #[test]
    fn each_exit_kind_uses_its_own_roots() {
        // A tail jump out of the function: only the `direct` roots matter.
        let external_jump = || {
            let mut block = BasicBlock::new(BlockId(0), 0x5000);
            block
                .fragments
                .push(rtl_fragment(TransactionModel::Restartable, |emitter| {
                    write_to(emitter, rax(), 1)
                }));
            block.terminator = Terminator::Jump(crate::ir::test_cfg_direct(0x6000));
            complete_cfg(vec![block])
        };
        let mut kept = external_jump();
        let policy = ExitLivenessPolicy::default()
            .with_all_roots(ExitRoots::Explicit(BTreeSet::new()))
            .set_roots(ExitKind::Direct, ExitRoots::AllWritten)
            .clone();
        assert_eq!(
            kept.eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
                .unwrap()
                .register_writes_eliminated,
            0
        );
        let mut dropped = external_jump();
        let policy = ExitLivenessPolicy {
            direct: ExitRoots::Explicit(BTreeSet::new()),
            ..ExitLivenessPolicy::default()
        };
        assert_eq!(
            dropped
                .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
                .unwrap()
                .register_writes_eliminated,
            1
        );

        // A halt: only the `stop` roots matter.
        let mut dropped = stopped_function(ControlStopReason::Halt);
        let policy = ExitLivenessPolicy {
            stop: ExitRoots::Explicit(BTreeSet::new()),
            ..ExitLivenessPolicy::default()
        };
        assert_eq!(
            dropped
                .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
                .unwrap()
                .register_writes_eliminated,
            1
        );

        // A terminal trap: the `trap` roots decide what an observed trap
        // exposes, and a restartable fragment exposes its checkpoint.
        let trapping = || {
            let mut block = BasicBlock::new(BlockId(0), 0x7000);
            block
                .fragments
                .push(rtl_fragment(TransactionModel::Restartable, |emitter| {
                    write_to(emitter, rax(), 1);
                    emitter.commit_effects();
                    write_to(emitter, rax(), 2);
                }));
            block.terminator = Terminator::Trap {
                trap: architectura_core::ControlTrap::new(
                    FaultKind::new(
                        "register-dce-policy-test",
                        FaultTrigger::Undefined,
                        FaultClass::Fault,
                    ),
                    architectura_core::TrapPayload::None,
                ),
            };
            complete_cfg(vec![block])
        };
        let mut checkpoint = trapping();
        let policy = ExitLivenessPolicy {
            trap: ExitRoots::ExplicitSlices(vec![rax()]),
            ..ExitLivenessPolicy::default()
        };
        checkpoint
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
            .unwrap();
        assert_eq!(
            remaining_write_constants(&checkpoint.block(BlockId(0)).unwrap().fragments[0]),
            vec![1]
        );
        let mut unobserved = trapping();
        let policy = ExitLivenessPolicy {
            trap: ExitRoots::Explicit(BTreeSet::new()),
            ..ExitLivenessPolicy::default()
        };
        assert_eq!(
            unobserved
                .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &per_exit(policy))
                .unwrap()
                .register_writes_eliminated,
            2
        );
        // `ExceptionalStateRoots::terminal_traps` still decides whether the
        // trap is observed at all.
        let mut switched_off = trapping();
        let stats = switched_off
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig {
                    exit_liveness: ExitLiveness::PerExit(ExitLivenessPolicy::default()),
                    exceptional_state: ExceptionalStateRoots::assume_unobserved(),
                },
            )
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 2);
    }
}
