use std::fmt;

use architectura_core::{
    AtomicOp, BinOp, ChoiceBindingError, ChoiceId, ChoiceRequest, CmpOp, CompoundInstructionSpec,
    CompoundInstructionSpecRef, ControlEffect, ControlTransferKind, FaultKind, FenceRequest,
    FlagDemand, FpOp, IndexedRegisterBank, InsnView, InstructionExecutionGroup,
    InstructionExecutionGroupId, InstructionExecutionRole, IrEmitter, LiftCtx, LiftError,
    MemoryAccessRequest, MemoryEventContract, OpaqueExecutionId, OpaqueIntrinsic, ProgressModel,
    RecompilationDisposition, RegisterDesc, RegisterWritePolicy, RepeatProgramPart, ResourceLimits,
    SegmentationModel, SemanticControl, SemanticFidelity, SemanticSite, SemanticSiteRef,
    SemanticSiteRefinement, TransactionModel, UnOp,
};
use smallvec::SmallVec;

use crate::ir::ir::{ConvertKind, FpUnaryKind, Fragment, Node, NodeId, ValueId};
use crate::ir::{
    InstructionOrigin, OriginGraph, OriginGraphError, OriginLimits, OriginOptional,
    OriginSupplement, OriginSupplementApplyError, OriginSupplementProvider,
    OriginSupplementRequest, OriginSupplementSite,
};

/// Failure to bind detached neutral repeat capture to an already-captured root.
///
/// Callers cannot admit a body/latch from a raw semantic-site value. The root
/// fragment must carry a grouped repeat control record and the same exact
/// authored terminal site in its provenance graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RepeatCaptureError {
    InvalidRole(InstructionExecutionRole),
    InvalidRoot,
}

impl fmt::Display for RepeatCaptureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for RepeatCaptureError {}

/// Failure to lift the body or latch of a repeat instruction from its root
/// fragment with [`lift_repeat_part`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RepeatPartError {
    /// The root is not a grouped repeat root this emitter can continue.
    Capture(RepeatCaptureError),
    /// The static subprogram failed to lift.
    Lift(LiftError),
    /// The subprogram ended in control its part cannot have: a body falls
    /// through and a latch ends in a loop latch.
    UnexpectedControl(ControlTransferKind),
}

impl fmt::Display for RepeatPartError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capture(error) => write!(formatter, "repeat capture: {error}"),
            Self::Lift(error) => write!(formatter, "repeat subprogram: {error}"),
            Self::UnexpectedControl(kind) => {
                write!(formatter, "repeat subprogram ended in {kind:?} control")
            }
        }
    }
}

impl std::error::Error for RepeatPartError {}

/// Lift the static body or latch of the repeat instruction whose root
/// fragment is `root`, the fragment one decoded instruction lifted into when
/// its control is a repeat.
///
/// `root` must carry an instruction-execution group in the root role (see
/// [`RtlEmitter::set_instruction_execution_root`]). `ctx` and `insn` describe
/// the same decoded instruction the root was lifted from; `ctx.emitter` is a
/// fresh emitter configured like the root's (segmentation model, origin
/// limits, instruction origin, source address) and `ctx.arch_state` is the
/// state the root left. The captured fragment is moved out of `ctx.emitter`,
/// which is left empty. A body commits its effects and falls through; a
/// latch ends in a loop latch whose condition continues the repetition. The
/// CFG driver lifts every repeat instruction's members this way.
pub fn lift_repeat_part(
    root: &Fragment,
    part: RepeatProgramPart,
    ctx: &mut LiftCtx<'_, RtlEmitter>,
    insn: &dyn InsnView,
    limits: &ResourceLimits,
) -> Result<Fragment, RepeatPartError> {
    let (role, expected) = match part {
        RepeatProgramPart::Body => (
            InstructionExecutionRole::RepeatBody,
            ControlTransferKind::Fallthrough,
        ),
        RepeatProgramPart::Latch => (
            InstructionExecutionRole::RepeatLatch,
            ControlTransferKind::LoopLatch,
        ),
    };
    ctx.emitter
        .continue_repeat_instruction_execution(root, role)
        .map_err(RepeatPartError::Capture)?;
    let repeat = root
        .control
        .repeat()
        .expect("a continued repeat root has repeat control")
        .body();
    let parent = repeat
        .parent_site
        .as_ref()
        .expect("a continued repeat root has a parent site");
    let program = match part {
        RepeatProgramPart::Body => repeat.body,
        RepeatProgramPart::Latch => repeat.latch,
    };
    let control = architectura_core::run_repeat_program_with_limits(
        program,
        part,
        parent,
        ctx,
        insn,
        &repeat.entry,
        limits,
    )
    .map_err(RepeatPartError::Lift)?;
    if control.kind() != expected {
        return Err(RepeatPartError::UnexpectedControl(control.kind()));
    }
    if part == RepeatProgramPart::Body {
        ctx.emitter.commit_effects();
    }
    Ok(std::mem::take(ctx.emitter).finish(control))
}

/// Captures neutral semantics as typed SSA values plus one ordered node stream.
/// Register reads are explicit nodes, so replay preserves read-before-write
/// behavior for instructions such as `XCHG`.
#[derive(Default)]
pub struct RtlEmitter {
    nodes: Vec<Node>,
    rounding_source: Option<architectura_core::vm::RoundSrc>,
    value_bits: Vec<u16>,
    source_address: Option<u64>,
    mnemonic: Option<String>,
    annotations: Vec<(String, String)>,
    transaction: TransactionModel,
    progress: ProgressModel,
    semantic_fidelity: SemanticFidelity,
    recompilation: RecompilationDisposition,
    next_opaque_execution: u32,
    instruction_origin: InstructionOrigin,
    origin_limits: OriginLimits,
    node_semantic_sites: Vec<Option<SemanticSite>>,
    current_semantic_site: Option<SemanticSite>,
    semantic_site_stack: Vec<Option<SemanticSite>>,
    terminal_semantic_site: Option<SemanticSite>,
    compound_instruction: Option<CompoundInstructionSpec>,
    instruction_execution_group: Option<InstructionExecutionGroup>,
    repeat_instruction_execution_parent: Option<SemanticSite>,
    segmentation_model: SegmentationModel,
    flag_demand: FlagDemand,
}

impl RtlEmitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Select the segmentation model address formation follows (default
    /// [`SegmentationModel::Flat`]). Under
    /// [`SegmentationModel::Architectural`] segmented-mode accesses carry
    /// guarded limit/attribute faults, which this emitter always preserves.
    pub fn with_segmentation_model(mut self, model: SegmentationModel) -> Self {
        self.segmentation_model = model;
        self
    }

    /// In-place form of [`Self::with_segmentation_model`].
    pub fn set_segmentation_model(&mut self, model: SegmentationModel) {
        self.segmentation_model = model;
    }

    pub fn segmentation_model(&self) -> SegmentationModel {
        self.segmentation_model
    }

    /// Narrow the set of status flags semantic programs compute and write
    /// (default [`FlagDemand::ALL`]).
    ///
    /// Under the consumer flag-demand contract, only drop a flag when every
    /// path leaving the instruction overwrites it before any read.
    pub fn with_flag_demand(mut self, demand: FlagDemand) -> Self {
        self.flag_demand = demand;
        self
    }

    /// In-place form of [`Self::with_flag_demand`].
    pub fn set_flag_demand(&mut self, demand: FlagDemand) {
        self.flag_demand = demand;
    }

    pub fn flag_demand(&self) -> FlagDemand {
        self.flag_demand
    }

    pub fn set_instruction_origin(&mut self, origin: InstructionOrigin) {
        self.try_set_instruction_origin(origin)
            .expect("instruction origin must satisfy configured origin limits");
    }

    pub fn try_set_instruction_origin(
        &mut self,
        origin: InstructionOrigin,
    ) -> Result<(), OriginGraphError> {
        let graph = OriginGraph::with_limits(self.origin_limits)?;
        graph.validate_instruction_exact(&origin)?;
        self.source_address = match &origin.address {
            OriginOptional::Known(address) => Some(*address),
            OriginOptional::Unknown | OriginOptional::None => None,
        };
        self.mnemonic = match &origin.mnemonic {
            OriginOptional::Known(mnemonic) => Some(mnemonic.clone()),
            OriginOptional::Unknown | OriginOptional::None => None,
        };
        self.instruction_origin = origin;
        Ok(())
    }

    pub fn instruction_origin(&self) -> &InstructionOrigin {
        &self.instruction_origin
    }

    pub fn apply_origin_supplement(
        &mut self,
        supplement: &OriginSupplement,
    ) -> Result<(), OriginGraphError> {
        let mut candidate = self.instruction_origin.clone();
        supplement.apply_to(&mut candidate)?;
        self.try_set_instruction_origin(candidate)
    }

    pub fn supplement_instruction_origin<P: OriginSupplementProvider>(
        &mut self,
        provider: &P,
    ) -> Result<(), OriginSupplementApplyError<P::Error>> {
        let supplement = provider
            .supplement(OriginSupplementRequest::new(&self.instruction_origin, None))
            .map_err(OriginSupplementApplyError::Provider)?;
        self.apply_origin_supplement(&supplement)
            .map_err(OriginSupplementApplyError::InvalidOrigin)
    }

    /// Apply a consumer supplement for one explicit reachable-discovery site.
    /// Provider output is merged into a cloned seed and validated before the
    /// emitter is mutated.
    pub fn supplement_instruction_origin_at<P: OriginSupplementProvider>(
        &mut self,
        provider: &P,
        site: &OriginSupplementSite,
    ) -> Result<(), OriginSupplementApplyError<P::Error>> {
        let supplement = provider
            .supplement(OriginSupplementRequest::new(
                &self.instruction_origin,
                Some(site),
            ))
            .map_err(OriginSupplementApplyError::Provider)?;
        self.apply_origin_supplement(&supplement)
            .map_err(OriginSupplementApplyError::InvalidOrigin)
    }

    /// Set the source definition's orthogonal fidelity declaration. The
    /// finished fragment derives effective value/event fidelity from this seed.
    pub fn set_semantic_fidelity(&mut self, fidelity: SemanticFidelity) {
        self.semantic_fidelity = fidelity;
    }

    pub(crate) fn compound_instruction(&self) -> Option<&CompoundInstructionSpec> {
        self.compound_instruction.as_ref()
    }

    /// Associate the resulting fragment with the root of one explicit
    /// multi-fragment instruction execution. Ordinary standalone fragments
    /// leave this unset. Repeat body/latch membership can only be established
    /// through [`Self::continue_repeat_instruction_execution`].
    pub fn set_instruction_execution_root(&mut self, id: InstructionExecutionGroupId) {
        self.instruction_execution_group = Some(InstructionExecutionGroup::new(
            id,
            InstructionExecutionRole::Root,
        ));
        self.repeat_instruction_execution_parent = None;
    }

    /// Configure detached body/latch capture from one validated neutral root.
    ///
    /// The complete root fragment is the continuation credential: its group,
    /// repeat control, terminal provenance, and exact authored parent must agree
    /// before this emitter is changed. Function admission independently proves
    /// the captured child's provenance ancestry before replay.
    pub fn continue_repeat_instruction_execution(
        &mut self,
        root: &Fragment,
        role: InstructionExecutionRole,
    ) -> Result<(), RepeatCaptureError> {
        if !matches!(
            role,
            InstructionExecutionRole::RepeatBody | InstructionExecutionRole::RepeatLatch
        ) {
            return Err(RepeatCaptureError::InvalidRole(role));
        }
        root.validate()
            .map_err(|_| RepeatCaptureError::InvalidRoot)?;
        let group = root
            .instruction_execution_group()
            .filter(|group| group.role() == InstructionExecutionRole::Root)
            .ok_or(RepeatCaptureError::InvalidRoot)?;
        let parent = root
            .control
            .repeat()
            .and_then(|repeat| repeat.body().parent_site.as_ref())
            .ok_or(RepeatCaptureError::InvalidRoot)?;
        if parent.operand().is_some()
            || parent.lane().is_some()
            || parent.pc_derived_constant().is_some()
        {
            return Err(RepeatCaptureError::InvalidRoot);
        }
        let terminal_sites = root
            .event_semantic_sites(crate::ir::EventId::TERMINAL)
            .ok_or(RepeatCaptureError::InvalidRoot)?;
        if terminal_sites.is_empty() || terminal_sites.iter().any(|site| *site != parent) {
            return Err(RepeatCaptureError::InvalidRoot);
        }

        let parent = parent.clone();
        self.instruction_execution_group = Some(InstructionExecutionGroup::new(group.id(), role));
        self.repeat_instruction_execution_parent = Some(parent);
        Ok(())
    }

    pub fn set_origin_limits(&mut self, limits: OriginLimits) -> Result<(), OriginGraphError> {
        limits.validate()?;
        let graph = OriginGraph::with_limits(limits)?;
        graph.validate_instruction_exact(&self.instruction_origin)?;
        self.origin_limits = limits;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)] // Retains the complete typed FP request.
    fn capture_fp_unary(
        &mut self,
        kind: FpUnaryKind,
        value: ValueId,
        from_bits: u16,
        to_bits: u16,
        round: Option<architectura_core::RoundMode>,
        with_status: bool,
    ) -> (ValueId, Option<ValueId>) {
        let round_source = self.rounding_source.take();
        let control = if let Some(
            architectura_core::vm::RoundSrc::ControlReg(id)
            | architectura_core::vm::RoundSrc::EmbeddedWithControlReg(id),
        ) = round_source
        {
            let width = self.nodes.iter().rev().find_map(|node| match node {
                Node::ReadReg { reg, .. }
                | Node::WriteReg { reg, .. }
                | Node::WriteRegCond { reg, .. }
                    if reg.id == id =>
                {
                    Some(reg.bits)
                }
                _ => None,
            });
            width.map(|width| (self.reg(RegisterDesc::new(id, width)), width))
        } else {
            None
        };
        let dst = self.alloc(to_bits);
        let status = with_status.then(|| self.alloc(32));
        self.push_node(Node::FpUnary {
            dst,
            status,
            kind,
            value,
            from_bits,
            to_bits,
            round,
            round_source,
            control,
        });
        (dst, status)
    }

    fn capture_fp_compare(
        &mut self,
        pred: architectura_core::FpCmp,
        a: ValueId,
        b: ValueId,
        bits: u16,
        with_status: bool,
    ) -> (ValueId, Option<ValueId>) {
        let dst = self.alloc(1);
        let status = with_status.then(|| self.alloc(32));
        self.push_node(Node::FpCompare {
            dst,
            status,
            pred,
            a,
            b,
            bits,
        });
        (dst, status)
    }

    fn alloc(&mut self, bits: u16) -> ValueId {
        let id = ValueId(self.value_bits.len() as u32);
        self.value_bits.push(bits);
        id
    }

    fn push_node(&mut self, node: Node) {
        self.nodes.push(node);
        self.node_semantic_sites
            .push(self.current_semantic_site.clone());
    }

    fn convert(&mut self, kind: ConvertKind, a: ValueId, to_bits: u16) -> ValueId {
        // A conversion to the width the value already has is the identity, and
        // it is reachable from correct semantics: `MOVSX r16, r/m16` (`0F BF`
        // under a `66` prefix) sign-extends sixteen bits to sixteen, `SLDT
        // r/m16` zero-extends a sixteen-bit selector into a sixteen-bit
        // operand, and `LFS r16, m16:16` truncates a sixteen-bit segment slice
        // to sixteen. The program cannot branch around it either: the widths
        // are the decoded operands', and Asem's static predicates compare an
        // operand width against a literal, never against another operand's.
        //
        // Folding here rather than relaxing `Fragment::validate` keeps the
        // stricter invariant: a same-width `Convert` node stays a malformed
        // fragment, it just is not something the emitter can produce.
        if self.value_bits[a.0 as usize] == to_bits {
            return a;
        }
        let dst = self.alloc(to_bits);
        self.push_node(Node::Convert {
            dst,
            kind,
            a,
            to_bits,
        });
        dst
    }

    /// Bundle the emitted nodes with the architecture handler's validated,
    /// context-aware control record. Control values become optimizer roots.
    pub fn finish(self, control: SemanticControl<ValueId>) -> Fragment {
        let node_ids: Vec<_> = (0..self.nodes.len())
            .map(|index| NodeId(index as u32))
            .collect();
        let mut origin_graph = OriginGraph::with_limits(self.origin_limits)
            .expect("RtlEmitter stores only validated origin limits");
        let instruction_origin = origin_graph
            .intern_instruction(self.instruction_origin)
            .expect("instruction origins have no invalid parents");
        assert_eq!(
            node_ids.len(),
            self.node_semantic_sites.len(),
            "every RTL node must retain one explicit semantic-site state"
        );
        let mut event_origins = node_ids
            .iter()
            .copied()
            .zip(self.node_semantic_sites)
            .map(|(event, site)| {
                let origin = match site {
                    Some(site) => origin_graph
                        .intern_semantic_site(site, instruction_origin)
                        .expect("semantic sites have one valid instruction parent"),
                    None => instruction_origin,
                };
                (event, origin)
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let terminal_origin = match self.terminal_semantic_site {
            Some(site) => origin_graph
                .intern_semantic_site(site, instruction_origin)
                .expect("terminal semantic site has one valid instruction parent"),
            None => instruction_origin,
        };
        event_origins.insert(crate::ir::EventId::TERMINAL, terminal_origin);
        Fragment {
            nodes: self.nodes,
            node_ids,
            origin_graph,
            event_origins,
            semantic_fidelity: self.semantic_fidelity,
            recompilation: self.recompilation,
            incompleteness: {
                let mut metadata = crate::ir::LiftingIncompleteness::default();
                metadata
                    .declare_complete()
                    .expect("fresh incompleteness metadata has no records");
                metadata
            },
            observations: crate::ir::ObservationSet::default(),
            value_bits: self.value_bits,
            control,
            source_address: self.source_address,
            mnemonic: self.mnemonic,
            annotations: self.annotations,
            transaction: self.transaction,
            progress: self.progress,
            transaction_region: None,
            external_roots: Vec::new(),
            instruction_execution_group: self.instruction_execution_group,
        }
    }

    /// Explicit compatibility helper for fixture code that still authors the
    /// removed variant-style control surface. Production lifting APIs return
    /// [`SemanticControl`] and must call [`finish`](Self::finish) directly.
    pub fn finish_legacy(self, control: ControlEffect<ValueId>) -> Fragment {
        let fidelity = self.semantic_fidelity;
        let terminal_site = self.terminal_semantic_site.clone();
        let value_bits = self.value_bits.clone();
        let control = control
            .into_unified(
                fidelity,
                terminal_site,
                &architectura_core::ResourceLimits::STANDARD,
                |value| value_bits.get(value.0 as usize).copied(),
            )
            .expect("legacy control fixture must satisfy the unified control contract");
        self.finish(control)
    }
}

impl IrEmitter for RtlEmitter {
    type Value = ValueId;

    fn predeclare_persistent_choices(
        &mut self,
        _requests: &[ChoiceRequest],
    ) -> Result<(), ChoiceBindingError> {
        // Neutral capture retains the complete typed request on each choice
        // node; executable binding is admitted again at replay.
        Ok(())
    }

    fn supports_instruction_execution_choice_groups(&self) -> bool {
        true
    }

    fn can_continue_repeat_instruction_execution(&self, parent: SemanticSiteRef<'_>) -> bool {
        self.instruction_execution_group.is_some_and(|group| {
            matches!(
                group.role(),
                InstructionExecutionRole::RepeatBody | InstructionExecutionRole::RepeatLatch
            )
        }) && self
            .repeat_instruction_execution_parent
            .as_ref()
            .is_some_and(|expected| expected.as_ref() == parent)
    }

    fn set_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
        self.semantic_site_stack.clear();
        self.current_semantic_site = site.map(|site| {
            let site = site.to_owned();
            site.validate_with_limits(&architectura_core::ResourceLimits::STANDARD)
                .expect("semantic site must validate before RTL admission");
            site
        });
    }

    fn push_semantic_site_refinement(&mut self, refinement: SemanticSiteRefinement) {
        self.semantic_site_stack
            .push(self.current_semantic_site.clone());
        self.current_semantic_site = self.current_semantic_site.as_ref().map(|site| {
            site.try_refine(refinement, &architectura_core::ResourceLimits::STANDARD)
                .expect("semantic-site refinement must validate before RTL admission")
        });
    }

    fn pop_semantic_site_refinement(&mut self) {
        if let Some(parent) = self.semantic_site_stack.pop() {
            self.current_semantic_site = parent;
        }
    }

    fn set_terminal_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
        self.terminal_semantic_site = site.map(|site| {
            let site = site.to_owned();
            site.validate_with_limits(&architectura_core::ResourceLimits::STANDARD)
                .expect("terminal semantic site must validate before RTL admission");
            site
        });
    }

    fn set_compound_instruction(&mut self, spec: Option<CompoundInstructionSpecRef<'_>>) {
        self.compound_instruction = spec.map(CompoundInstructionSpec::from);
    }

    fn preserves_guarded_faults(&self) -> bool {
        true
    }

    fn preserves_requirements(&self) -> bool {
        true
    }

    fn segmentation_model(&self) -> SegmentationModel {
        self.segmentation_model
    }

    fn preflight_opaque_contract(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn preflight_preserved_opaque_form(
        &self,
        _descriptor: &OpaqueIntrinsic,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        // The neutral fragment retains the descriptor in one intrinsic node.
        Ok(())
    }
    fn preflight_atomic_contract(&self) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn preflight_fence_contract(&self) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn preflight_reservation_clear(
        &self,
        _reservation: architectura_core::ReservationId,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn preflight_guest_atomicity(
        &self,
        _policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn clear_reservation(&mut self, reservation: architectura_core::ReservationId) {
        self.push_node(Node::ClearReservation { reservation });
    }

    fn preflight_recompilation_disposition(
        &self,
        disposition: RecompilationDisposition,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        if disposition.requires_rejection() {
            return Err(architectura_core::BackendCapabilityError::new(
                "recompilation disposition",
            ));
        }
        Ok(())
    }

    fn set_semantic_fidelity(&mut self, fidelity: SemanticFidelity) {
        self.semantic_fidelity = fidelity;
    }

    fn set_recompilation_disposition(&mut self, disposition: RecompilationDisposition) {
        self.recompilation = disposition;
    }

    fn temp(&mut self, bits: u16) -> ValueId {
        let dst = self.alloc(bits);
        self.push_node(Node::OpaqueValue { dst });
        dst
    }

    fn choice(&mut self, request: ChoiceRequest) -> ValueId {
        let dst = self.alloc(request.bits);
        self.push_node(Node::Choice {
            dst,
            spec: Box::new(request.materialize(ChoiceId(dst.0))),
        });
        dst
    }

    fn imm(&mut self, value: u64, bits: u16) -> ValueId {
        let dst = self.alloc(bits);
        self.push_node(Node::Const {
            dst,
            value: value & width_mask(bits),
        });
        dst
    }

    fn imm_wide(&mut self, limbs: &[u64], bits: u16) -> ValueId {
        let dst = self.alloc(bits);
        let count = usize::from(bits).div_ceil(64);
        let mut limbs = limbs.iter().copied().take(count).collect::<Vec<_>>();
        limbs.resize(count, 0);
        if let Some(last) = limbs.last_mut() {
            let remainder = bits % 64;
            if remainder != 0 {
                *last &= (1u64 << remainder) - 1;
            }
        }
        self.push_node(Node::WideConst { dst, limbs, bits });
        dst
    }

    fn reg(&mut self, reg: RegisterDesc) -> ValueId {
        let dst = self.alloc(reg.bits);
        self.push_node(Node::ReadReg { dst, reg });
        dst
    }

    fn binop(&mut self, op: BinOp, a: ValueId, b: ValueId, bits: u16) -> ValueId {
        let out_bits = if matches!(op, BinOp::MulWideU | BinOp::MulWideS) {
            bits.saturating_mul(2)
        } else {
            bits
        };
        let dst = self.alloc(out_bits);
        self.push_node(Node::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        });
        dst
    }

    fn unop(&mut self, op: UnOp, a: ValueId, bits: u16) -> ValueId {
        let dst = self.alloc(bits);
        self.push_node(Node::UnOp { dst, op, a, bits });
        dst
    }

    fn compare(&mut self, op: CmpOp, a: ValueId, b: ValueId) -> ValueId {
        let dst = self.alloc(1);
        self.push_node(Node::Compare { dst, op, a, b });
        dst
    }

    fn zext(&mut self, value: ValueId, to_bits: u16) -> ValueId {
        self.convert(ConvertKind::Zext, value, to_bits)
    }

    fn sext(&mut self, value: ValueId, to_bits: u16) -> ValueId {
        self.convert(ConvertKind::Sext, value, to_bits)
    }

    fn trunc(&mut self, value: ValueId, to_bits: u16) -> ValueId {
        self.convert(ConvertKind::Trunc, value, to_bits)
    }

    fn extract_element(&mut self, vector: ValueId, lane: u32, element_bits: u16) -> ValueId {
        assert!(element_bits != 0, "vector element width must be non-zero");
        let vector_bits = self.value_bits[vector.0 as usize];
        let end = lane
            .checked_mul(u32::from(element_bits))
            .and_then(|offset| offset.checked_add(u32::from(element_bits)));
        assert!(
            end.is_some_and(|end| end <= u32::from(vector_bits)),
            "vector lane must fit its packed input"
        );
        let dst = self.alloc(element_bits);
        self.push_node(Node::ExtractElement {
            dst,
            vector,
            lane,
            element_bits,
        });
        dst
    }

    fn insert_element(
        &mut self,
        vector: ValueId,
        element: ValueId,
        lane: u32,
        total_bits: u16,
    ) -> ValueId {
        assert!(total_bits != 0, "packed vector width must be non-zero");
        let vector_bits = self.value_bits[vector.0 as usize];
        let element_bits = self.value_bits[element.0 as usize];
        assert_eq!(
            vector_bits, total_bits,
            "insert result width must match its packed input"
        );
        let end = lane
            .checked_mul(u32::from(element_bits))
            .and_then(|offset| offset.checked_add(u32::from(element_bits)));
        assert!(
            end.is_some_and(|end| end <= u32::from(total_bits)),
            "inserted lane must fit its packed result"
        );
        let dst = self.alloc(total_bits);
        self.push_node(Node::InsertElement {
            dst,
            vector,
            element,
            lane,
            total_bits,
        });
        dst
    }

    fn load(&mut self, addr: ValueId, request: MemoryAccessRequest) -> ValueId {
        let dst = self.alloc(request.data_width_bits);
        self.push_node(Node::Load {
            dst,
            addr,
            request: Box::new(request),
        });
        dst
    }

    fn load_cond(&mut self, addr: ValueId, cond: ValueId, request: MemoryAccessRequest) -> ValueId {
        let dst = self.alloc(request.data_width_bits);
        self.push_node(Node::LoadCond {
            dst,
            addr,
            cond,
            request: Box::new(request),
        });
        dst
    }

    fn preflight_fault_reporting_load(
        &self,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        Ok(())
    }

    fn load_try(
        &mut self,
        addr: ValueId,
        cond: ValueId,
        request: MemoryAccessRequest,
    ) -> (ValueId, ValueId) {
        let dst = self.alloc(request.data_width_bits);
        let fault = self.alloc(1);
        self.push_node(Node::LoadTry {
            dst,
            fault,
            addr,
            cond,
            request: Box::new(request),
        });
        (dst, fault)
    }

    fn store(&mut self, addr: ValueId, value: ValueId, request: MemoryAccessRequest) {
        self.push_node(Node::Store {
            addr,
            value,
            request: Box::new(request),
        });
    }

    fn store_cond(
        &mut self,
        addr: ValueId,
        value: ValueId,
        cond: ValueId,
        request: MemoryAccessRequest,
    ) {
        self.push_node(Node::StoreCond {
            addr,
            value,
            cond,
            request: Box::new(request),
        });
    }

    fn probe_write(&mut self, addr: ValueId, cond: Option<ValueId>, request: MemoryAccessRequest) {
        self.push_node(Node::ProbeWrite {
            addr,
            cond,
            request: Box::new(request),
        });
    }

    fn preserves_guarded_register_writes(&self) -> bool {
        true
    }

    fn write_reg_cond_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: ValueId,
        cond: ValueId,
        policy: RegisterWritePolicy,
    ) {
        self.push_node(Node::WriteRegCond {
            reg,
            value,
            cond,
            policy,
        });
    }

    fn write_reg(&mut self, reg: RegisterDesc, value: ValueId) {
        self.push_node(Node::WriteReg {
            reg,
            value,
            policy: RegisterWritePolicy::Default,
        });
    }

    fn write_reg_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: ValueId,
        policy: RegisterWritePolicy,
    ) {
        self.push_node(Node::WriteReg { reg, value, policy });
    }

    fn declare_indexed_register_read(&mut self, bank: IndexedRegisterBank, index: ValueId) {
        self.push_node(Node::IndexedRegisterRead { bank, index });
    }

    fn declare_indexed_register_write(
        &mut self,
        bank: IndexedRegisterBank,
        index: ValueId,
        value: ValueId,
    ) {
        self.push_node(Node::IndexedRegisterWrite { bank, index, value });
    }

    fn select(&mut self, cond: ValueId, if_true: ValueId, if_false: ValueId) -> ValueId {
        let bits = self.value_bits[if_true.0 as usize];
        let dst = self.alloc(bits);
        self.push_node(Node::Select {
            dst,
            cond,
            if_true,
            if_false,
        });
        dst
    }

    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[ValueId],
    ) -> SmallVec<[ValueId; 4]> {
        descriptor
            .validate(args.len())
            .expect("opaque descriptor must validate before RTL mutation");
        let execution = OpaqueExecutionId(self.next_opaque_execution);
        let next = self
            .next_opaque_execution
            .checked_add(1)
            .expect("opaque execution identity overflow");
        let dsts: Vec<ValueId> = descriptor
            .outputs
            .iter()
            .map(|output| self.alloc(output.bits))
            .collect();
        self.next_opaque_execution = next;
        if dsts.len() <= 1 {
            self.push_node(Node::Intrinsic {
                execution,
                descriptor: Box::new(descriptor),
                dst: dsts.first().copied(),
                args: args.to_vec().into_boxed_slice(),
            });
        } else {
            self.push_node(Node::IntrinsicMulti {
                execution,
                descriptor: Box::new(descriptor),
                dsts: dsts.clone().into_boxed_slice(),
                args: args.to_vec().into_boxed_slice(),
            });
        }
        dsts.into_iter().collect()
    }

    fn fp_unop(&mut self, op: architectura_core::FpUnOp, value: ValueId, bits: u16) -> ValueId {
        self.capture_fp_unary(FpUnaryKind::Unary(op), value, bits, bits, None, false)
            .0
    }

    fn fp_unop_ex(
        &mut self,
        op: architectura_core::FpUnOp,
        value: ValueId,
        bits: u16,
        round: architectura_core::RoundMode,
    ) -> ValueId {
        self.capture_fp_unary(
            FpUnaryKind::Unary(op),
            value,
            bits,
            bits,
            Some(round),
            false,
        )
        .0
    }

    fn fp_unop_ex_status(
        &mut self,
        op: architectura_core::FpUnOp,
        value: ValueId,
        bits: u16,
        round: architectura_core::RoundMode,
    ) -> (ValueId, ValueId) {
        let (value, status) =
            self.capture_fp_unary(FpUnaryKind::Unary(op), value, bits, bits, Some(round), true);
        (value, status.unwrap())
    }

    fn fp_convert(&mut self, value: ValueId, from_bits: u16, to_bits: u16) -> ValueId {
        self.capture_fp_unary(FpUnaryKind::Convert, value, from_bits, to_bits, None, false)
            .0
    }

    fn fp_convert_ex(
        &mut self,
        value: ValueId,
        from_bits: u16,
        to_bits: u16,
        round: architectura_core::RoundMode,
    ) -> ValueId {
        self.capture_fp_unary(
            FpUnaryKind::Convert,
            value,
            from_bits,
            to_bits,
            Some(round),
            false,
        )
        .0
    }

    fn fp_convert_ex_status(
        &mut self,
        value: ValueId,
        from_bits: u16,
        to_bits: u16,
        round: architectura_core::RoundMode,
    ) -> (ValueId, ValueId) {
        let (value, status) = self.capture_fp_unary(
            FpUnaryKind::Convert,
            value,
            from_bits,
            to_bits,
            Some(round),
            true,
        );
        (value, status.unwrap())
    }

    fn fp_convert_status(
        &mut self,
        value: ValueId,
        from_bits: u16,
        to_bits: u16,
    ) -> (ValueId, ValueId) {
        let (value, status) =
            self.capture_fp_unary(FpUnaryKind::Convert, value, from_bits, to_bits, None, true);
        (value, status.unwrap())
    }

    fn fp_to_int(&mut self, value: ValueId, to_bits: u16, signed: bool) -> ValueId {
        self.capture_fp_unary(
            FpUnaryKind::ToInteger { signed },
            value,
            self.value_bits[value.0 as usize],
            to_bits,
            None,
            false,
        )
        .0
    }

    fn fp_to_int_ex(
        &mut self,
        value: ValueId,
        to_bits: u16,
        signed: bool,
        round: architectura_core::RoundMode,
    ) -> ValueId {
        self.capture_fp_unary(
            FpUnaryKind::ToInteger { signed },
            value,
            self.value_bits[value.0 as usize],
            to_bits,
            Some(round),
            false,
        )
        .0
    }

    fn fp_to_int_ex_status(
        &mut self,
        value: ValueId,
        to_bits: u16,
        signed: bool,
        round: architectura_core::RoundMode,
    ) -> (ValueId, ValueId) {
        let (value, status) = self.capture_fp_unary(
            FpUnaryKind::ToInteger { signed },
            value,
            self.value_bits[value.0 as usize],
            to_bits,
            Some(round),
            true,
        );
        (value, status.unwrap())
    }

    fn int_to_fp(&mut self, value: ValueId, to_bits: u16, signed: bool) -> ValueId {
        self.capture_fp_unary(
            FpUnaryKind::FromInteger { signed },
            value,
            self.value_bits[value.0 as usize],
            to_bits,
            None,
            false,
        )
        .0
    }

    fn int_to_fp_ex(
        &mut self,
        value: ValueId,
        to_bits: u16,
        signed: bool,
        round: architectura_core::RoundMode,
    ) -> ValueId {
        self.capture_fp_unary(
            FpUnaryKind::FromInteger { signed },
            value,
            self.value_bits[value.0 as usize],
            to_bits,
            Some(round),
            false,
        )
        .0
    }

    fn int_to_fp_ex_status(
        &mut self,
        value: ValueId,
        to_bits: u16,
        signed: bool,
        round: architectura_core::RoundMode,
    ) -> (ValueId, ValueId) {
        let (value, status) = self.capture_fp_unary(
            FpUnaryKind::FromInteger { signed },
            value,
            self.value_bits[value.0 as usize],
            to_bits,
            Some(round),
            true,
        );
        (value, status.unwrap())
    }

    fn fp_compare(
        &mut self,
        pred: architectura_core::FpCmp,
        a: ValueId,
        b: ValueId,
        bits: u16,
    ) -> ValueId {
        self.capture_fp_compare(pred, a, b, bits, false).0
    }

    fn fp_compare_status(
        &mut self,
        pred: architectura_core::FpCmp,
        a: ValueId,
        b: ValueId,
        bits: u16,
    ) -> (ValueId, ValueId) {
        let (value, status) = self.capture_fp_compare(pred, a, b, bits, true);
        (value, status.unwrap())
    }

    fn fp_binop_ex(
        &mut self,
        op: FpOp,
        a: ValueId,
        b: ValueId,
        bits: u16,
        round: architectura_core::RoundMode,
    ) -> (ValueId, ValueId) {
        let source = self.rounding_source.take();
        let control = if let Some(
            architectura_core::vm::RoundSrc::ControlReg(id)
            | architectura_core::vm::RoundSrc::EmbeddedWithControlReg(id),
        ) = source
        {
            let width = self.nodes.iter().rev().find_map(|node| match node {
                Node::ReadReg { reg, .. }
                | Node::WriteReg { reg, .. }
                | Node::WriteRegCond { reg, .. }
                    if reg.id == id =>
                {
                    Some(reg.bits)
                }
                _ => None,
            });
            width.map(|width| (self.reg(RegisterDesc::new(id, width)), width))
        } else {
            None
        };
        let dst = self.alloc(bits);
        let status = self.alloc(32);
        self.push_node(Node::FpBinOpStatus {
            dst,
            status,
            op,
            a,
            b,
            bits,
            round,
            round_source: source,
            control,
        });
        (dst, status)
    }

    fn fp_binop(&mut self, op: FpOp, a: ValueId, b: ValueId, bits: u16) -> ValueId {
        self.rounding_source = None;
        let dst = self.alloc(bits);
        self.push_node(Node::FpBinOp {
            dst,
            op,
            a,
            b,
            bits,
        });
        dst
    }

    fn atomic_rmw(
        &mut self,
        op: AtomicOp,
        addr: ValueId,
        value: ValueId,
        event: MemoryEventContract<ValueId>,
    ) -> ValueId {
        let bits = event.request().data_width_bits;
        let dst = self.alloc(bits);
        self.push_node(Node::AtomicRmw {
            dst,
            op,
            addr,
            value,
            event: Box::new(event),
        });
        dst
    }

    fn atomic_cmpxchg(
        &mut self,
        addr: ValueId,
        expected: ValueId,
        desired: ValueId,
        event: MemoryEventContract<ValueId>,
    ) -> (ValueId, ValueId) {
        let bits = event.request().data_width_bits;
        let old = self.alloc(bits);
        let ok = self.alloc(1);
        self.push_node(Node::AtomicCmpxchg {
            old,
            ok,
            addr,
            expected,
            desired,
            event: Box::new(event),
        });
        (old, ok)
    }

    fn load_exclusive(&mut self, addr: ValueId, event: MemoryEventContract<ValueId>) -> ValueId {
        let bits = event.request().data_width_bits;
        let dst = self.alloc(bits);
        self.push_node(Node::LoadExcl {
            dst,
            addr,
            event: Box::new(event),
        });
        dst
    }

    fn store_exclusive(
        &mut self,
        addr: ValueId,
        value: ValueId,
        event: MemoryEventContract<ValueId>,
    ) -> ValueId {
        let dst = self.alloc(1);
        self.push_node(Node::StoreExcl {
            dst,
            addr,
            value,
            event: Box::new(event),
        });
        dst
    }

    fn fence(&mut self, request: FenceRequest) {
        self.push_node(Node::Fence { request });
    }

    fn fault(&mut self, kind: FaultKind) {
        self.push_node(Node::Fault { kind });
    }

    fn set_transaction_model(&mut self, model: TransactionModel) {
        self.transaction = model;
    }

    fn set_progress_model(&mut self, model: ProgressModel) {
        self.progress = model;
    }

    fn commit_effects(&mut self) {
        self.push_node(Node::Commit);
    }

    fn trap_if(&mut self, cond: ValueId, kind: FaultKind) {
        self.push_node(Node::TrapIf {
            cond,
            kind,
            error_code: None,
        });
    }

    fn preserves_fault_error_codes(&self) -> bool {
        true
    }

    fn trap_if_with_error_code(&mut self, cond: ValueId, kind: FaultKind, error_code: ValueId) {
        self.push_node(Node::TrapIf {
            cond,
            kind,
            error_code: Some(error_code),
        });
    }

    fn require(&mut self, pred: ValueId, reason: &'static str) {
        self.push_node(Node::Require { pred, reason });
    }

    fn set_source_address(&mut self, va: u64) {
        let mut candidate = self.instruction_origin.clone();
        candidate.address = OriginOptional::Known(va);
        self.try_set_instruction_origin(candidate)
            .expect("source address must fit configured origin limits");
    }

    fn note_rounding_source(&mut self, source: architectura_core::vm::RoundSrc) {
        self.rounding_source = Some(source);
    }

    fn fp_fma(&mut self, a: ValueId, b: ValueId, c: ValueId, bits: u16) -> ValueId {
        self.rounding_source = None;
        self.fp_fma_ex(a, b, c, bits, architectura_core::RoundMode::Dynamic)
    }

    fn fp_fma_ex(
        &mut self,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        bits: u16,
        round: architectura_core::RoundMode,
    ) -> ValueId {
        let source = self.rounding_source.take();
        let control = if let Some(
            architectura_core::vm::RoundSrc::ControlReg(id)
            | architectura_core::vm::RoundSrc::EmbeddedWithControlReg(id),
        ) = source
        {
            // The author supplies the whole control register's width through a
            // register access. Do not guess a width for an unbound source.
            let width = self.nodes.iter().rev().find_map(|node| match node {
                Node::ReadReg { reg, .. }
                | Node::WriteReg { reg, .. }
                | Node::WriteRegCond { reg, .. }
                    if reg.id == id =>
                {
                    Some(reg.bits)
                }
                _ => None,
            });
            width.map(|width| (self.reg(RegisterDesc::new(id, width)), width))
        } else {
            None
        };
        let dst = self.alloc(bits);
        self.push_node(Node::FpFma {
            dst,
            a,
            b,
            c,
            bits,
            round,
            round_source: source,
            control,
        });
        dst
    }

    fn fp_fma_status(
        &mut self,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        bits: u16,
    ) -> (ValueId, ValueId) {
        self.rounding_source = None;
        self.fp_fma_ex_status(a, b, c, bits, architectura_core::RoundMode::Dynamic)
    }

    fn fp_fma_ex_status(
        &mut self,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        bits: u16,
        round: architectura_core::RoundMode,
    ) -> (ValueId, ValueId) {
        let source = self.rounding_source.take();
        let control = if let Some(
            architectura_core::vm::RoundSrc::ControlReg(id)
            | architectura_core::vm::RoundSrc::EmbeddedWithControlReg(id),
        ) = source
        {
            // The author supplies the whole control register's width through a
            // register access. Do not guess a width for an unbound source.
            let width = self.nodes.iter().rev().find_map(|node| match node {
                Node::ReadReg { reg, .. }
                | Node::WriteReg { reg, .. }
                | Node::WriteRegCond { reg, .. }
                    if reg.id == id =>
                {
                    Some(reg.bits)
                }
                _ => None,
            });
            width.map(|width| (self.reg(RegisterDesc::new(id, width)), width))
        } else {
            None
        };
        let dst = self.alloc(bits);
        let status = self.alloc(32);
        self.push_node(Node::FpFmaStatus {
            status,
            dst,
            a,
            b,
            c,
            bits,
            round,
            round_source: source,
            control,
        });
        (dst, status)
    }

    fn set_mnemonic(&mut self, name: &str) {
        let mut candidate = self.instruction_origin.clone();
        candidate.mnemonic = OriginOptional::Known(name.into());
        self.try_set_instruction_origin(candidate)
            .expect("mnemonic must fit configured origin limits");
    }

    fn annotate(&mut self, key: &str, value: &str) {
        self.annotations.push((key.into(), value.into()));
    }

    fn flag_demand(&self) -> FlagDemand {
        self.flag_demand
    }
}

fn width_mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::{
        InstructionExecutionGroupId, InstructionExecutionRole, ResourceLimits, SemEntry,
        SemProgram, SemanticPathElement, SemanticProgramIdentity, SemanticProgramRevision,
    };

    fn parent_site(op: u32) -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "rtl.repeat.parent",
                SemanticProgramRevision::DEFAULT,
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            [SemanticPathElement::Op(op)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn repeat_root(parent: &SemanticSite) -> Fragment {
        static EMPTY: SemProgram = SemProgram::new(0, &[]);
        let mut emitter = RtlEmitter::new();
        emitter.set_instruction_execution_root(InstructionExecutionGroupId::new(1));
        emitter.set_terminal_semantic_site(Some(parent.as_ref()));
        let condition = emitter.imm(1, 1);
        emitter.finish_legacy(ControlEffect::Rep {
            cond: condition,
            body: &EMPTY,
            latch: &EMPTY,
            entry: SemEntry::native("RTL_REPEAT_TEST"),
        })
    }

    #[test]
    fn detached_repeat_capture_requires_the_exact_root_parent() {
        let parent = parent_site(0);
        let unrelated = parent_site(1);
        let root = repeat_root(&parent);
        let mut emitter = RtlEmitter::new();
        assert!(!emitter.can_continue_repeat_instruction_execution(parent.as_ref()));

        assert_eq!(
            emitter.continue_repeat_instruction_execution(&root, InstructionExecutionRole::Root),
            Err(RepeatCaptureError::InvalidRole(
                InstructionExecutionRole::Root
            ))
        );
        assert!(emitter.instruction_execution_group.is_none());
        assert!(emitter.repeat_instruction_execution_parent.is_none());
        assert!(emitter.nodes.is_empty());
        emitter
            .continue_repeat_instruction_execution(&root, InstructionExecutionRole::RepeatBody)
            .unwrap();
        assert!(emitter.can_continue_repeat_instruction_execution(parent.as_ref()));
        assert!(!emitter.can_continue_repeat_instruction_execution(unrelated.as_ref()));

        emitter
            .continue_repeat_instruction_execution(&root, InstructionExecutionRole::RepeatLatch)
            .unwrap();
        assert!(emitter.can_continue_repeat_instruction_execution(parent.as_ref()));
        assert!(!emitter.can_continue_repeat_instruction_execution(unrelated.as_ref()));
    }

    #[test]
    fn malformed_root_rejects_without_mutating_detached_emitter() {
        static EMPTY: SemProgram = SemProgram::new(0, &[]);
        let parent = parent_site(0);
        let mut root = RtlEmitter::new();
        root.set_instruction_execution_root(InstructionExecutionGroupId::new(1));
        let condition = root.imm(1, 1);
        let root = root.finish_legacy(ControlEffect::Rep {
            cond: condition,
            body: &EMPTY,
            latch: &EMPTY,
            entry: SemEntry::native("RTL_REPEAT_TEST"),
        });

        let mut emitter = RtlEmitter::new();
        let before_nodes = emitter.nodes.len();
        assert_eq!(
            emitter
                .continue_repeat_instruction_execution(&root, InstructionExecutionRole::RepeatBody),
            Err(RepeatCaptureError::InvalidRoot)
        );
        assert_eq!(emitter.nodes.len(), before_nodes);
        assert!(emitter.instruction_execution_group.is_none());
        assert!(emitter.repeat_instruction_execution_parent.is_none());
        assert!(!emitter.can_continue_repeat_instruction_execution(parent.as_ref()));
    }
}
