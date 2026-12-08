use std::collections::BTreeMap;
use std::convert::Infallible;
use std::fmt;

use architectura_core::{
    ChoiceBindingError, ChoiceRequest, ControlMapError, ControlValidationError,
    InstructionExecutionRole, IrEmitter, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
    RegisterDesc, RegisterWritePolicy, ResourceLimits, SemanticControl, SemanticSite,
};

use crate::ir::ir::{ConvertKind, Fragment, Node, ValueId};
use crate::ir::EventId;

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReplayError {
    MissingValue(ValueId),
    InvalidControl(ControlValidationError),
    InvalidFragment(Box<crate::ir::ValidationError>),
    InvalidFidelity(crate::ir::FidelityAnalysisError),
    InvalidOrigin(crate::ir::OriginGraphError),
    Recompilation(architectura_core::LiftError),
    /// A preserve-form fragment is not exactly one zero-operand Pattern::Opaque
    /// boundary followed by fall-through.
    InvalidPreservedOpaqueForm,
    NestedInstructionRequiresFunctionReplay {
        role: InstructionExecutionRole,
    },
    GroupedRepeatRequiresFunctionReplay,
    PersistentChoiceBinding(ChoiceBindingError),
    /// The fragment carries an explicit modeled-domain requirement but the
    /// target emitter does not report `preserves_requirements`; replaying it
    /// would silently assume the predicate.
    RequirementUnsupported {
        reason: &'static str,
    },
    BackendCapability(architectura_core::BackendCapabilityError),
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReplayError::MissingValue(v) => write!(f, "RTL value {v:?} has no replay definition"),
            ReplayError::InvalidControl(error) => write!(f, "invalid terminal control: {error}"),
            ReplayError::InvalidFragment(error) => write!(f, "invalid RTL fragment: {error}"),
            ReplayError::InvalidFidelity(error) => write!(f, "invalid RTL fidelity: {error}"),
            ReplayError::InvalidOrigin(error) => write!(f, "invalid RTL provenance: {error}"),
            ReplayError::Recompilation(error) => write!(f, "RTL recompilation rejected: {error}"),
            ReplayError::InvalidPreservedOpaqueForm => f.write_str(
                "preserve-form RTL fragment is not one zero-operand Pattern::Opaque boundary",
            ),
            ReplayError::NestedInstructionRequiresFunctionReplay { role } => {
                write!(f, "{role:?} fragment requires grouped function replay")
            }
            ReplayError::GroupedRepeatRequiresFunctionReplay => {
                write!(f, "grouped repeat root requires grouped function replay")
            }
            ReplayError::BackendCapability(error) => write!(f, "RTL backend capability: {error}"),
            ReplayError::PersistentChoiceBinding(error) => {
                write!(f, "persistent choice preflight failed: {error}")
            }
            ReplayError::RequirementUnsupported { reason } => write!(
                f,
                "target emitter cannot preserve explicit requirement `{reason}`"
            ),
        }
    }
}

impl std::error::Error for ReplayError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidFragment(error) => Some(error.as_ref()),
            Self::InvalidFidelity(error) => Some(error),
            Self::InvalidControl(error) => Some(error),
            Self::InvalidOrigin(error) => Some(error),
            Self::Recompilation(error) => Some(error),
            Self::PersistentChoiceBinding(error) => Some(error),
            Self::BackendCapability(error) => Some(error),
            _ => None,
        }
    }
}

/// The complete result of replaying one instruction fragment.
///
/// [`Fragment::replay`] intentionally exposes only `control` for compatibility
/// with instruction-at-a-time consumers. CFG replay additionally needs values
/// named by [`crate::ir::BlockValue`], so [`Fragment::replay_with_values`] retains
/// the backend value assigned to every still-defined [`ValueId`]. Entries may
/// be absent after dead-value elimination; an externally rooted value is
/// required to remain defined.
#[derive(Clone, Debug)]
pub struct ReplayedFragment<V> {
    control: SemanticControl<V>,
    values: Vec<Option<V>>,
    origin_graph: crate::ir::OriginGraph,
    event_origins: BTreeMap<EventId, crate::ir::OriginId>,
    fidelity: crate::ir::FidelityAnalysis,
    incompleteness: crate::ir::LiftingIncompleteness,
    observations: crate::ir::ObservationSet,
}

impl<V> ReplayedFragment<V> {
    pub const fn control(&self) -> &SemanticControl<V> {
        &self.control
    }

    pub fn into_control(self) -> SemanticControl<V> {
        self.control
    }
}

impl<V: Clone> ReplayedFragment<V> {
    pub fn value(&self, id: ValueId) -> Result<V, ReplayError> {
        self.values
            .get(id.0 as usize)
            .and_then(Clone::clone)
            .ok_or(ReplayError::MissingValue(id))
    }

    pub fn values(&self) -> &[Option<V>] {
        &self.values
    }

    pub fn origin_graph(&self) -> &crate::ir::OriginGraph {
        &self.origin_graph
    }

    pub fn event_origins(&self) -> &BTreeMap<EventId, crate::ir::OriginId> {
        &self.event_origins
    }

    /// Source declaration plus effective value/event fidelity from the replayed
    /// fragment. Backend lowering cannot silently discard this information.
    pub fn fidelity(&self) -> &crate::ir::FidelityAnalysis {
        &self.fidelity
    }

    pub fn incompleteness(&self) -> &crate::ir::LiftingIncompleteness {
        &self.incompleteness
    }

    pub fn observations(&self) -> &crate::ir::ObservationSet {
        &self.observations
    }
}

/// Register-specific interception for executable parent-register SSA replay.
///
/// The hook receives the original sink directly, rather than wrapping it, so
/// every non-register operation still dispatches to that sink's exact
/// [`IrEmitter`] override. Intrinsic clobbers are reported after the intrinsic
/// itself has been emitted, in their declared order.
pub(crate) trait RegisterReplayHooks<E: IrEmitter> {
    type Error;

    fn before_event(&mut self, _emitter: &mut E, _event: EventId) -> Result<(), Self::Error> {
        Ok(())
    }

    fn read_reg(
        &mut self,
        emitter: &mut E,
        node: usize,
        reg: RegisterDesc,
    ) -> Result<E::Value, Self::Error>;

    fn write_reg(
        &mut self,
        emitter: &mut E,
        event: EventId,
        reg: RegisterDesc,
        value: E::Value,
        value_bits: u16,
        policy: RegisterWritePolicy,
    ) -> Result<(), Self::Error>;

    fn preserves_guarded_register_writes(&self, _emitter: &E) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)] // Mirrors the typed guarded register event.
    fn write_reg_cond(
        &mut self,
        _emitter: &mut E,
        _event: EventId,
        _reg: RegisterDesc,
        _value: E::Value,
        _value_bits: u16,
        _cond: E::Value,
        _policy: RegisterWritePolicy,
    ) -> Result<(), Self::Error> {
        panic!("register replay hook does not preserve guarded writes");
    }

    fn intrinsic_clobber(
        &mut self,
        emitter: &mut E,
        event: EventId,
        clobber: usize,
        target: OpaqueRegisterTarget,
    ) -> Result<(), Self::Error>;

    fn supports_dynamic_fp_control(&self, _emitter: &E) -> bool {
        false
    }

    fn dynamic_fp_binop_status(
        &mut self,
        _emitter: &mut E,
        _request: crate::ir::DynamicFpBinOpRequest<E::Value>,
    ) -> Result<(E::Value, E::Value), Self::Error> {
        panic!("register replay hook does not support dynamic FP control");
    }

    fn dynamic_fp_unary(
        &mut self,
        _emitter: &mut E,
        _request: crate::ir::DynamicFpUnaryRequest<E::Value>,
    ) -> Result<crate::ir::DynamicFpOptionalStatus<E::Value>, Self::Error> {
        panic!("register replay hook does not support dynamic FP control");
    }

    fn dynamic_fp_fma(
        &mut self,
        _emitter: &mut E,
        _request: crate::ir::DynamicFpFmaRequest<E::Value>,
    ) -> Result<crate::ir::DynamicFpOptionalStatus<E::Value>, Self::Error> {
        panic!("register replay hook does not support dynamic FP control");
    }
}

#[derive(Debug)]
pub(crate) enum RegisterReplayError<E> {
    Replay(ReplayError),
    Hook(E),
}

impl<E> From<ReplayError> for RegisterReplayError<E> {
    fn from(error: ReplayError) -> Self {
        Self::Replay(error)
    }
}

struct RawRegisterReplay;

fn opaque_clobber_targets(
    descriptor: &architectura_core::OpaqueIntrinsic,
) -> impl Iterator<Item = OpaqueRegisterTarget> + '_ {
    descriptor.registers.iter().filter_map(|effect| {
        matches!(
            effect.effect,
            OpaqueRegisterEffectKind::Write { .. }
                | OpaqueRegisterEffectKind::Undefined
                | OpaqueRegisterEffectKind::ConservativeClobber
        )
        .then_some(effect.target)
    })
}

impl<E: IrEmitter> RegisterReplayHooks<E> for RawRegisterReplay {
    type Error = Infallible;

    fn read_reg(
        &mut self,
        emitter: &mut E,
        _node: usize,
        reg: RegisterDesc,
    ) -> Result<E::Value, Self::Error> {
        Ok(emitter.reg(reg))
    }

    fn write_reg(
        &mut self,
        emitter: &mut E,
        _event: EventId,
        reg: RegisterDesc,
        value: E::Value,
        _value_bits: u16,
        policy: RegisterWritePolicy,
    ) -> Result<(), Self::Error> {
        emitter.write_reg_with_policy(reg, value, policy);
        Ok(())
    }

    fn preserves_guarded_register_writes(&self, emitter: &E) -> bool {
        emitter.preserves_guarded_register_writes()
    }

    fn write_reg_cond(
        &mut self,
        emitter: &mut E,
        _event: EventId,
        reg: RegisterDesc,
        value: E::Value,
        _value_bits: u16,
        cond: E::Value,
        policy: RegisterWritePolicy,
    ) -> Result<(), Self::Error> {
        emitter.write_reg_cond_with_policy(reg, value, cond, policy);
        Ok(())
    }

    fn intrinsic_clobber(
        &mut self,
        _emitter: &mut E,
        _event: EventId,
        _clobber: usize,
        _target: OpaqueRegisterTarget,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl Fragment {
    /// Return the sole safe neutral representation of a preserved source form.
    fn preserved_opaque_form(&self) -> Option<&architectura_core::OpaqueIntrinsic> {
        if self.control.kind() != architectura_core::ControlTransferKind::Fallthrough {
            return None;
        }
        let [Node::Intrinsic {
            descriptor,
            dst: None,
            args,
            ..
        }] = self.nodes.as_slice()
        else {
            return None;
        };
        (args.is_empty()
            && descriptor.inputs.is_empty()
            && descriptor.outputs.is_empty()
            && descriptor.reason == architectura_core::OpaqueReasonCode::PatternOpaque)
            .then_some(descriptor.as_ref())
    }

    /// Replay this fragment into LLVM, reference execution, or any other emitter.
    /// The result remains control flow as data for the consumer's CFG builder.
    ///
    /// A successful replay clears the active semantic-event scope but leaves the
    /// fragment's resolved terminal site installed until the caller materializes
    /// the returned control. An error after replay emission begins clears both
    /// scopes; admission and preflight errors occur before emitter mutation and
    /// therefore preserve the caller's existing scopes.
    pub fn replay<E: IrEmitter>(
        &self,
        emitter: &mut E,
    ) -> Result<SemanticControl<E::Value>, ReplayError> {
        Ok(self.replay_with_values(emitter)?.control)
    }

    /// Replay this fragment and retain the target value corresponding to each
    /// surviving [`ValueId`]. Whole-function replay uses this map to resolve
    /// conditions and computed transfer targets stored as [`crate::ir::BlockValue`].
    /// It has the same semantic-site lifetime contract as [`Self::replay`].
    pub fn replay_with_values<E: IrEmitter>(
        &self,
        emitter: &mut E,
    ) -> Result<ReplayedFragment<E::Value>, ReplayError> {
        let mut hooks = RawRegisterReplay;
        self.replay_with_register_hooks(emitter, &mut hooks, false, &[])
            .map_err(|error| match error {
                RegisterReplayError::Replay(error) => error,
                RegisterReplayError::Hook(never) => match never {},
            })
    }

    /// Replay with register access redirected through `hooks` while every other
    /// node is emitted directly into `emitter` exactly as in raw replay.
    pub(crate) fn replay_with_register_hooks<E, H>(
        &self,
        emitter: &mut E,
        hooks: &mut H,
        grouped_function_replay: bool,
        instruction_choices: &[ChoiceRequest],
    ) -> Result<ReplayedFragment<E::Value>, RegisterReplayError<H::Error>>
    where
        E: IrEmitter,
        H: RegisterReplayHooks<E>,
    {
        if !grouped_function_replay && let Some(group) = self.instruction_execution_group() {
            if group.role() != InstructionExecutionRole::Root {
                return Err(RegisterReplayError::Replay(
                    ReplayError::NestedInstructionRequiresFunctionReplay { role: group.role() },
                ));
            }
            if self.control.kind() == architectura_core::ControlTransferKind::Repeat {
                return Err(RegisterReplayError::Replay(
                    ReplayError::GroupedRepeatRequiresFunctionReplay,
                ));
            }
        }

        // Validate the complete value/event graph before invoking any emitter
        // method: malformed memory contracts and late use/type failures must
        // never partially mutate a backend.
        self.validate()
            .map_err(|error| ReplayError::InvalidFragment(Box::new(error)))
            .map_err(RegisterReplayError::Replay)?;
        if self
            .nodes
            .iter()
            .any(|node| matches!(node, Node::WriteRegCond { .. }))
            && !hooks.preserves_guarded_register_writes(emitter)
        {
            return Err(RegisterReplayError::Replay(ReplayError::BackendCapability(
                architectura_core::BackendCapabilityError::new("guarded-register commits"),
            )));
        }
        let fidelity = crate::ir::FidelityAnalysis::derive(self)
            .map_err(ReplayError::InvalidFidelity)
            .map_err(RegisterReplayError::Replay)?;
        if !emitter.preserves_requirements()
            && let Some(reason) = self.nodes.iter().find_map(|node| match node {
                Node::Require { reason, .. } => Some(*reason),
                _ => None,
            })
        {
            return Err(RegisterReplayError::Replay(
                ReplayError::RequirementUnsupported { reason },
            ));
        }
        if self
            .nodes
            .iter()
            .any(|node| matches!(node, Node::LoadTry { .. }))
        {
            emitter
                .preflight_fault_reporting_load()
                .map_err(ReplayError::BackendCapability)
                .map_err(RegisterReplayError::Replay)?;
        }
        for node in &self.nodes {
            if let Some(policy) = node.guest_atomicity_policy() {
                emitter
                    .preflight_guest_atomicity(policy)
                    .map_err(ReplayError::BackendCapability)
                    .map_err(RegisterReplayError::Replay)?;
            }
            if let Node::ClearReservation { reservation } = node {
                emitter
                    .preflight_reservation_clear(*reservation)
                    .map_err(ReplayError::BackendCapability)
                    .map_err(RegisterReplayError::Replay)?;
            }
        }
        match self.recompilation {
            architectura_core::RecompilationDisposition::PreserveForm => {
                let descriptor = self
                    .preserved_opaque_form()
                    .ok_or(ReplayError::InvalidPreservedOpaqueForm)
                    .map_err(RegisterReplayError::Replay)?;
                architectura_core::preflight_preserved_opaque_form(
                    &*emitter,
                    self.mnemonic.as_deref().unwrap_or("<neutral-fragment>"),
                    self.recompilation,
                    descriptor,
                    &ResourceLimits::STANDARD,
                )
                .map_err(ReplayError::Recompilation)
                .map_err(RegisterReplayError::Replay)?;
            }
            disposition => {
                architectura_core::preflight_recompilation_disposition(
                    &*emitter,
                    self.mnemonic.as_deref().unwrap_or("<neutral-fragment>"),
                    disposition,
                )
                .map_err(ReplayError::Recompilation)
                .map_err(RegisterReplayError::Replay)?;
            }
        }
        let semantic_sites = self
            .current_event_origins()
            .into_iter()
            .map(|(event, origin)| {
                self.origin_graph
                    .semantic_site(origin)
                    .map(|site| (event, site.cloned()))
                    .map_err(ReplayError::InvalidOrigin)
                    .map_err(RegisterReplayError::Replay)
            })
            .collect::<Result<BTreeMap<EventId, Option<SemanticSite>>, _>>()?;

        if !grouped_function_replay {
            emitter
                .predeclare_persistent_choices(&self.persistent_choice_plan_validated())
                .map_err(ReplayError::PersistentChoiceBinding)
                .map_err(RegisterReplayError::Replay)?;
        }

        // Semantic sites are dynamic emitter scopes. Resolve every site before
        // backend mutation, then make cleanup unconditional: a hook or lowering
        // error must not leak the failed event's active/terminal site into the
        // caller's next emission. On success the terminal site deliberately
        // remains installed so an instruction recorder can attach it when the
        // returned control value is materialized.
        match self.instruction_execution_group() {
            Some(group) if grouped_function_replay => {
                emitter.enter_instruction_execution(group);
                if group.role() == InstructionExecutionRole::Root {
                    emitter.predeclare_instruction_execution_choices(instruction_choices);
                }
            }
            Some(group) if group.role() == InstructionExecutionRole::Root => {
                emitter.enter_instruction_execution(group)
            }
            Some(group) => {
                return Err(RegisterReplayError::Replay(
                    ReplayError::NestedInstructionRequiresFunctionReplay { role: group.role() },
                ));
            }
            None => emitter.begin_instruction(),
        }
        emitter.set_semantic_site(None);
        emitter.set_terminal_semantic_site(None);
        let replay_result = (|| {
            emitter.set_semantic_fidelity(self.semantic_fidelity);
            emitter.set_recompilation_disposition(self.recompilation);
            if self.transaction != architectura_core::TransactionModel::Restartable {
                emitter.set_transaction_model(self.transaction);
            }
            if self.progress != architectura_core::ProgressModel::Exact {
                emitter.set_progress_model(self.progress);
            }
            if let Some(va) = self.source_address {
                emitter.set_source_address(va);
            }
            if let Some(name) = &self.mnemonic {
                emitter.set_mnemonic(name);
            }
            for (key, value) in &self.annotations {
                emitter.annotate(key, value);
            }

            let mut values: Vec<Option<E::Value>> = vec![None; self.value_bits.len()];
            for (node_index, node) in self.nodes.iter().enumerate() {
                let event = self.node_id(node_index).expect("validated fragment");
                let site = semantic_sites
                    .get(&event)
                    .expect("every validated event has a resolved provenance entry")
                    .as_ref()
                    .map(SemanticSite::as_ref);
                emitter.set_semantic_site(site);
                hooks
                    .before_event(emitter, event)
                    .map_err(RegisterReplayError::Hook)?;
                let get = |id: ValueId, values: &Vec<Option<E::Value>>| {
                    values
                        .get(id.0 as usize)
                        .and_then(Clone::clone)
                        .ok_or(ReplayError::MissingValue(id))
                };
                match node {
                    Node::Const { dst, value } => put(
                        &mut values,
                        *dst,
                        emitter.imm(*value, self.value_bits[dst.0 as usize]),
                    ),
                    Node::WideConst { dst, limbs, bits } => {
                        put(&mut values, *dst, emitter.imm_wide(limbs, *bits))
                    }
                    Node::OpaqueValue { dst } => put(
                        &mut values,
                        *dst,
                        emitter.temp(self.value_bits[dst.0 as usize]),
                    ),
                    Node::Choice { dst, spec } => {
                        put(&mut values, *dst, emitter.choice(spec.as_ref().request))
                    }
                    Node::ReadReg { dst, reg } => put(
                        &mut values,
                        *dst,
                        hooks
                            .read_reg(emitter, node_index, *reg)
                            .map_err(RegisterReplayError::Hook)?,
                    ),
                    Node::BinOp {
                        dst,
                        op,
                        a,
                        b,
                        bits,
                    } => {
                        let (a, b) = (get(*a, &values)?, get(*b, &values)?);
                        put(&mut values, *dst, emitter.binop(*op, a, b, *bits));
                    }
                    Node::UnOp { dst, op, a, bits } => {
                        let a = get(*a, &values)?;
                        put(&mut values, *dst, emitter.unop(*op, a, *bits));
                    }
                    Node::Compare { dst, op, a, b } => {
                        let (a, b) = (get(*a, &values)?, get(*b, &values)?);
                        put(&mut values, *dst, emitter.compare(*op, a, b));
                    }
                    Node::Convert {
                        dst,
                        kind,
                        a,
                        to_bits,
                    } => {
                        let a = get(*a, &values)?;
                        let out = match kind {
                            ConvertKind::Zext => emitter.zext(a, *to_bits),
                            ConvertKind::Sext => emitter.sext(a, *to_bits),
                            ConvertKind::Trunc => emitter.trunc(a, *to_bits),
                        };
                        put(&mut values, *dst, out);
                    }
                    Node::Select {
                        dst,
                        cond,
                        if_true,
                        if_false,
                    } => {
                        let (c, t, e) = (
                            get(*cond, &values)?,
                            get(*if_true, &values)?,
                            get(*if_false, &values)?,
                        );
                        put(&mut values, *dst, emitter.select(c, t, e));
                    }
                    Node::ExtractElement {
                        dst,
                        vector,
                        lane,
                        element_bits,
                    } => {
                        let vector = get(*vector, &values)?;
                        put(
                            &mut values,
                            *dst,
                            emitter.extract_element(vector, *lane, *element_bits),
                        );
                    }
                    Node::InsertElement {
                        dst,
                        vector,
                        element,
                        lane,
                        total_bits,
                    } => {
                        let (vector, element) = (get(*vector, &values)?, get(*element, &values)?);
                        put(
                            &mut values,
                            *dst,
                            emitter.insert_element(vector, element, *lane, *total_bits),
                        );
                    }
                    Node::Load { dst, addr, request } => {
                        let addr = get(*addr, &values)?;
                        put(
                            &mut values,
                            *dst,
                            emitter.load(addr, request.as_ref().clone()),
                        );
                    }
                    Node::LoadCond {
                        dst,
                        addr,
                        cond,
                        request,
                    } => {
                        let (addr, cond) = (get(*addr, &values)?, get(*cond, &values)?);
                        put(
                            &mut values,
                            *dst,
                            emitter.load_cond(addr, cond, request.as_ref().clone()),
                        );
                    }
                    Node::LoadTry {
                        dst,
                        fault,
                        addr,
                        cond,
                        request,
                    } => {
                        let (result, failed) = emitter.load_try(
                            get(*addr, &values)?,
                            get(*cond, &values)?,
                            request.as_ref().clone(),
                        );
                        put(&mut values, *dst, result);
                        put(&mut values, *fault, failed);
                    }
                    Node::Store {
                        addr,
                        value,
                        request,
                    } => emitter.store(
                        get(*addr, &values)?,
                        get(*value, &values)?,
                        request.as_ref().clone(),
                    ),
                    Node::StoreCond {
                        addr,
                        value,
                        cond,
                        request,
                    } => {
                        emitter.store_cond(
                            get(*addr, &values)?,
                            get(*value, &values)?,
                            get(*cond, &values)?,
                            request.as_ref().clone(),
                        );
                    }
                    Node::ProbeWrite {
                        addr,
                        cond,
                        request,
                    } => {
                        let cond = match cond {
                            Some(cond) => Some(get(*cond, &values)?),
                            None => None,
                        };
                        emitter.probe_write(get(*addr, &values)?, cond, request.as_ref().clone());
                    }
                    Node::WriteRegCond {
                        reg,
                        value,
                        cond,
                        policy,
                    } => hooks
                        .write_reg_cond(
                            emitter,
                            event,
                            *reg,
                            get(*value, &values)?,
                            self.value_bits[value.0 as usize],
                            get(*cond, &values)?,
                            *policy,
                        )
                        .map_err(RegisterReplayError::Hook)?,
                    Node::WriteReg { reg, value, policy } => hooks
                        .write_reg(
                            emitter,
                            event,
                            *reg,
                            get(*value, &values)?,
                            self.value_bits[value.0 as usize],
                            *policy,
                        )
                        .map_err(RegisterReplayError::Hook)?,
                    Node::IndexedRegisterRead { bank, index } => {
                        emitter.declare_indexed_register_read(*bank, get(*index, &values)?);
                    }
                    Node::IndexedRegisterWrite { bank, index, value } => {
                        emitter.declare_indexed_register_write(
                            *bank,
                            get(*index, &values)?,
                            get(*value, &values)?,
                        );
                    }
                    Node::FpUnary {
                        dst,
                        status,
                        kind,
                        value,
                        from_bits,
                        to_bits,
                        round,
                        round_source,
                        control,
                    } => {
                        let effective_round = round.unwrap_or(match kind {
                            crate::ir::FpUnaryKind::Unary(architectura_core::FpUnOp::Round(
                                mode,
                            )) => *mode,
                            _ => architectura_core::RoundMode::Dynamic,
                        });
                        let value = get(*value, &values)?;
                        if effective_round == architectura_core::RoundMode::Dynamic
                            && hooks.supports_dynamic_fp_control(emitter)
                        {
                            let control = match control {
                                Some((v, w)) => Some((get(*v, &values)?, *w)),
                                None => None,
                            };
                            let (result, flags) = hooks
                                .dynamic_fp_unary(
                                    emitter,
                                    crate::ir::DynamicFpUnaryRequest {
                                        kind: *kind,
                                        value,
                                        from_bits: *from_bits,
                                        to_bits: *to_bits,
                                        round_source: *round_source,
                                        control,
                                        with_status: status.is_some(),
                                    },
                                )
                                .map_err(RegisterReplayError::Hook)?;
                            put(&mut values, *dst, result);
                            if let Some(status) = status {
                                let flags = flags.expect(
                                    "dynamic_fp_unary must return status when with_status is true",
                                );
                                put(&mut values, *status, flags);
                            }
                            continue;
                        }
                        if let Some(source) = round_source {
                            emitter.note_rounding_source(*source);
                        }
                        if let Some(status) = status {
                            let (result, flags) = match kind {
                                crate::ir::FpUnaryKind::Unary(op) => {
                                    emitter.fp_unop_ex_status(*op, value, *to_bits, effective_round)
                                }
                                crate::ir::FpUnaryKind::Convert if round.is_none() => {
                                    emitter.fp_convert_status(value, *from_bits, *to_bits)
                                }
                                crate::ir::FpUnaryKind::Convert => emitter.fp_convert_ex_status(
                                    value,
                                    *from_bits,
                                    *to_bits,
                                    effective_round,
                                ),
                                crate::ir::FpUnaryKind::ToInteger { signed } => emitter
                                    .fp_to_int_ex_status(value, *to_bits, *signed, effective_round),
                                crate::ir::FpUnaryKind::FromInteger { signed } => emitter
                                    .int_to_fp_ex_status(value, *to_bits, *signed, effective_round),
                            };
                            put(&mut values, *dst, result);
                            put(&mut values, *status, flags);
                        } else {
                            let result = match (kind, round) {
                                (crate::ir::FpUnaryKind::Unary(op), None) => {
                                    emitter.fp_unop(*op, value, *to_bits)
                                }
                                (crate::ir::FpUnaryKind::Unary(op), Some(round)) => {
                                    emitter.fp_unop_ex(*op, value, *to_bits, *round)
                                }
                                (crate::ir::FpUnaryKind::Convert, None) => {
                                    emitter.fp_convert(value, *from_bits, *to_bits)
                                }
                                (crate::ir::FpUnaryKind::Convert, Some(round)) => {
                                    emitter.fp_convert_ex(value, *from_bits, *to_bits, *round)
                                }
                                (crate::ir::FpUnaryKind::ToInteger { signed }, None) => {
                                    emitter.fp_to_int(value, *to_bits, *signed)
                                }
                                (crate::ir::FpUnaryKind::ToInteger { signed }, Some(round)) => {
                                    emitter.fp_to_int_ex(value, *to_bits, *signed, *round)
                                }
                                (crate::ir::FpUnaryKind::FromInteger { signed }, None) => {
                                    emitter.int_to_fp(value, *to_bits, *signed)
                                }
                                (crate::ir::FpUnaryKind::FromInteger { signed }, Some(round)) => {
                                    emitter.int_to_fp_ex(value, *to_bits, *signed, *round)
                                }
                            };
                            put(&mut values, *dst, result);
                        }
                    }
                    Node::FpCompare {
                        dst,
                        status,
                        pred,
                        a,
                        b,
                        bits,
                    } => {
                        let (a, b) = (get(*a, &values)?, get(*b, &values)?);
                        if let Some(status) = status {
                            let (result, flags) = emitter.fp_compare_status(*pred, a, b, *bits);
                            put(&mut values, *dst, result);
                            put(&mut values, *status, flags);
                        } else {
                            let result = emitter.fp_compare(*pred, a, b, *bits);
                            put(&mut values, *dst, result);
                        }
                    }
                    Node::FpBinOpStatus {
                        dst,
                        status,
                        op,
                        a,
                        b,
                        bits,
                        round,
                        round_source,
                        control,
                    } => {
                        let (a, b) = (get(*a, &values)?, get(*b, &values)?);
                        if *round == architectura_core::RoundMode::Dynamic
                            && hooks.supports_dynamic_fp_control(emitter)
                        {
                            let control = match control {
                                Some((v, w)) => Some((get(*v, &values)?, *w)),
                                None => None,
                            };
                            let (value, flags) = hooks
                                .dynamic_fp_binop_status(
                                    emitter,
                                    crate::ir::DynamicFpBinOpRequest {
                                        op: *op,
                                        a,
                                        b,
                                        bits: *bits,
                                        round_source: *round_source,
                                        control,
                                    },
                                )
                                .map_err(RegisterReplayError::Hook)?;
                            put(&mut values, *dst, value);
                            put(&mut values, *status, flags);
                            continue;
                        }
                        if let Some(source) = round_source {
                            emitter.note_rounding_source(*source);
                        }
                        let (value, flags) = emitter.fp_binop_ex(*op, a, b, *bits, *round);
                        put(&mut values, *dst, value);
                        put(&mut values, *status, flags);
                    }
                    Node::FpBinOp {
                        dst,
                        op,
                        a,
                        b,
                        bits,
                    } => {
                        let (a, b) = (get(*a, &values)?, get(*b, &values)?);
                        put(&mut values, *dst, emitter.fp_binop(*op, a, b, *bits));
                    }
                    Node::FpFma {
                        dst,
                        a,
                        b,
                        c,
                        bits,
                        round,
                        round_source,
                        control,
                    } => {
                        let (a, b, c) = (get(*a, &values)?, get(*b, &values)?, get(*c, &values)?);
                        if *round == architectura_core::RoundMode::Dynamic
                            && hooks.supports_dynamic_fp_control(emitter)
                        {
                            let control = match control {
                                Some((v, w)) => Some((get(*v, &values)?, *w)),
                                None => None,
                            };
                            let (result, _) = hooks
                                .dynamic_fp_fma(
                                    emitter,
                                    crate::ir::DynamicFpFmaRequest {
                                        a,
                                        b,
                                        c,
                                        bits: *bits,
                                        round_source: *round_source,
                                        control,
                                        with_status: false,
                                    },
                                )
                                .map_err(RegisterReplayError::Hook)?;
                            put(&mut values, *dst, result);
                            continue;
                        }
                        if let Some(source) = round_source {
                            emitter.note_rounding_source(*source);
                        }
                        let result = if round_source.is_none()
                            && *round == architectura_core::RoundMode::Dynamic
                        {
                            emitter.fp_fma(a, b, c, *bits)
                        } else {
                            emitter.fp_fma_ex(a, b, c, *bits, *round)
                        };
                        put(&mut values, *dst, result);
                    }
                    Node::FpFmaStatus {
                        dst,
                        status,
                        a,
                        b,
                        c,
                        bits,
                        round,
                        round_source,
                        control,
                    } => {
                        let (a, b, c) = (get(*a, &values)?, get(*b, &values)?, get(*c, &values)?);
                        if *round == architectura_core::RoundMode::Dynamic
                            && hooks.supports_dynamic_fp_control(emitter)
                        {
                            let control = match control {
                                Some((v, w)) => Some((get(*v, &values)?, *w)),
                                None => None,
                            };
                            let (result, flags) = hooks
                                .dynamic_fp_fma(
                                    emitter,
                                    crate::ir::DynamicFpFmaRequest {
                                        a,
                                        b,
                                        c,
                                        bits: *bits,
                                        round_source: *round_source,
                                        control,
                                        with_status: true,
                                    },
                                )
                                .map_err(RegisterReplayError::Hook)?;
                            let flags = flags.expect(
                                "dynamic_fp_fma must return status when with_status is true",
                            );
                            put(&mut values, *status, flags);
                            put(&mut values, *dst, result);
                            continue;
                        }
                        if let Some(source) = round_source {
                            emitter.note_rounding_source(*source);
                        }
                        let (result, flags) = if round_source.is_none()
                            && *round == architectura_core::RoundMode::Dynamic
                        {
                            emitter.fp_fma_status(a, b, c, *bits)
                        } else {
                            emitter.fp_fma_ex_status(a, b, c, *bits, *round)
                        };
                        put(&mut values, *status, flags);
                        put(&mut values, *dst, result);
                    }
                    Node::Intrinsic {
                        dst,
                        descriptor,
                        args,
                        ..
                    } => {
                        let args: Result<Vec<_>, _> =
                            args.iter().map(|&v| get(v, &values)).collect();
                        let mut outputs =
                            emitter.opaque_intrinsic(descriptor.as_ref().clone(), &args?);
                        match (dst, outputs.len()) {
                            (Some(dst), 1) => put(&mut values, *dst, outputs.remove(0)),
                            (None, 0) => {}
                            _ => {
                                return Err(RegisterReplayError::Replay(
                                    ReplayError::MissingValue(dst.unwrap_or(ValueId(u32::MAX))),
                                ));
                            }
                        }
                        for (clobber_index, target) in
                            opaque_clobber_targets(descriptor.as_ref()).enumerate()
                        {
                            hooks
                                .intrinsic_clobber(emitter, event, clobber_index, target)
                                .map_err(RegisterReplayError::Hook)?;
                        }
                    }
                    Node::IntrinsicMulti {
                        dsts,
                        descriptor,
                        args,
                        ..
                    } => {
                        let args: Result<Vec<_>, _> =
                            args.iter().map(|&v| get(v, &values)).collect();
                        let outs = emitter.opaque_intrinsic(descriptor.as_ref().clone(), &args?);
                        if outs.len() != dsts.len() {
                            return Err(RegisterReplayError::Replay(ReplayError::MissingValue(
                                dsts.first().copied().unwrap_or(ValueId(u32::MAX)),
                            )));
                        }
                        for (&dst, out) in dsts.iter().zip(outs) {
                            put(&mut values, dst, out);
                        }
                        for (clobber_index, target) in
                            opaque_clobber_targets(descriptor.as_ref()).enumerate()
                        {
                            hooks
                                .intrinsic_clobber(emitter, event, clobber_index, target)
                                .map_err(RegisterReplayError::Hook)?;
                        }
                    }
                    Node::AtomicRmw {
                        dst,
                        op,
                        addr,
                        value,
                        event: contract,
                    } => {
                        let (addr, value) = (get(*addr, &values)?, get(*value, &values)?);
                        let contract = contract
                            .as_ref()
                            .clone()
                            .try_map_inputs(|value| get(value, &values))?;
                        put(
                            &mut values,
                            *dst,
                            emitter.atomic_rmw(*op, addr, value, contract),
                        );
                    }
                    Node::AtomicCmpxchg {
                        old,
                        ok,
                        addr,
                        expected,
                        desired,
                        event: contract,
                    } => {
                        let contract = contract
                            .as_ref()
                            .clone()
                            .try_map_inputs(|value| get(value, &values))?;
                        let (old_v, ok_v) = emitter.atomic_cmpxchg(
                            get(*addr, &values)?,
                            get(*expected, &values)?,
                            get(*desired, &values)?,
                            contract,
                        );
                        put(&mut values, *old, old_v);
                        put(&mut values, *ok, ok_v);
                    }
                    Node::LoadExcl {
                        dst,
                        addr,
                        event: contract,
                    } => {
                        let addr = get(*addr, &values)?;
                        let contract = contract
                            .as_ref()
                            .clone()
                            .try_map_inputs(|value| get(value, &values))?;
                        put(&mut values, *dst, emitter.load_exclusive(addr, contract));
                    }
                    Node::StoreExcl {
                        dst,
                        addr,
                        value,
                        event: contract,
                    } => {
                        let (addr, value) = (get(*addr, &values)?, get(*value, &values)?);
                        let contract = contract
                            .as_ref()
                            .clone()
                            .try_map_inputs(|input| get(input, &values))?;
                        put(
                            &mut values,
                            *dst,
                            emitter.store_exclusive(addr, value, contract),
                        );
                    }
                    Node::Fence { request } => emitter.fence(*request),
                    Node::ClearReservation { reservation } => {
                        emitter.clear_reservation(*reservation);
                    }
                    Node::Commit => emitter.commit_effects(),
                    Node::Fault { kind } => emitter.fault(*kind),
                    Node::TrapIf {
                        cond,
                        kind,
                        error_code: None,
                    } => emitter.trap_if(get(*cond, &values)?, *kind),
                    Node::TrapIf {
                        cond,
                        kind,
                        error_code: Some(code),
                    } => emitter.trap_if_with_error_code(
                        get(*cond, &values)?,
                        *kind,
                        get(*code, &values)?,
                    ),
                    Node::Require { pred, reason } => emitter.require(get(*pred, &values)?, reason),
                }
            }
            emitter.set_semantic_site(None);
            let terminal_site = semantic_sites
                .get(&EventId::TERMINAL)
                .expect("validated terminal has a resolved provenance entry")
                .as_ref()
                .map(SemanticSite::as_ref);
            emitter.set_terminal_semantic_site(terminal_site);
            hooks
                .before_event(emitter, EventId::TERMINAL)
                .map_err(RegisterReplayError::Hook)?;
            let control = map_control(&self.control, &values, &self.value_bits)?;
            Ok(ReplayedFragment {
                control,
                values,
                origin_graph: self.origin_graph.clone(),
                event_origins: self.current_event_origins(),
                fidelity,
                incompleteness: self.incompleteness.clone(),
                observations: self.observations.clone(),
            })
        })();
        emitter.set_semantic_site(None);
        if replay_result.is_err() {
            emitter.set_terminal_semantic_site(None);
        }
        replay_result
    }
}

fn put<V>(values: &mut [Option<V>], id: ValueId, value: V) {
    values[id.0 as usize] = Some(value);
}

fn map_control<V: Clone>(
    effect: &SemanticControl<ValueId>,
    values: &[Option<V>],
    value_bits: &[u16],
) -> Result<SemanticControl<V>, ReplayError> {
    effect
        .try_map_values(
            &ResourceLimits::STANDARD,
            |value| {
                values
                    .get(value.0 as usize)
                    .and_then(Clone::clone)
                    .ok_or(ReplayError::MissingValue(*value))
            },
            |value| value_bits.get(value.0 as usize).copied(),
        )
        .map_err(|error| match error {
            ControlMapError::Mapping(error) => error,
            ControlMapError::InvalidControl(error) => ReplayError::InvalidControl(error),
        })
}

#[cfg(all(test, feature = "x86", feature = "record"))]
mod tests {
    use crate::record::{ActionRecorder, RecordedEventKind, SemanticAction};
    use architectura_core::{
        BinOp, ControlCaseConstant, ControlDelayPlan, ControlDestination, ControlEffect,
        ControlGuard, ControlLink, ControlLinkValue, ControlSuccessorRole, ControlTarget,
        ControlTransfer, ControlTransferKind, CpuMode, DecodeTransitionIntent,
        DelaySlotCommitPolicy, DelaySlotDisposition, FlagBehavior, IrEmitter, LinkTiming,
        ObservableFacets, OpKind, OpaqueExecutionId, OpaqueIntrinsicSpecRef, Pattern, RegisterDesc,
        RegisterId, ResourceLimits, SemEntry, SemProgram, SemanticFidelity, SemanticOperandRole,
        SemanticOperandSite, SemanticPathElement, SemanticProgramIdentity, SemanticProgramRevision,
        SemanticSite, StaticRepeat, SuccessorDecodeContext,
    };

    use super::*;
    use crate::ir::RtlEmitter;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum HookEvent {
        Read {
            node: usize,
            reg: RegisterDesc,
        },
        Write {
            event: EventId,
            reg: RegisterDesc,
        },
        Clobber {
            event: EventId,
            index: usize,
            reg: OpaqueRegisterTarget,
        },
    }

    #[derive(Default)]
    struct DelegatingHooks {
        events: Vec<HookEvent>,
    }

    #[test]
    fn unsupported_guarded_hooks_fail_before_any_backend_mutation() {
        let mut rtl = RtlEmitter::new();
        let reg = RegisterDesc::physical(3, 7, 64);
        let value = rtl.reg(reg);
        let predicate = rtl.imm(0, 1);
        rtl.write_reg_cond_with_policy(reg, value, predicate, RegisterWritePolicy::Default);
        let fragment = rtl.finish_legacy(ControlEffect::FallThrough);
        let mut recorder = ActionRecorder::new();
        let mut hooks = DelegatingHooks::default();
        assert!(matches!(
            fragment.replay_with_register_hooks(&mut recorder, &mut hooks, false, &[]),
            Err(RegisterReplayError::Replay(ReplayError::BackendCapability(
                _
            )))
        ));
        assert!(hooks.events.is_empty());
        assert!(recorder.actions.is_empty());
    }

    impl RegisterReplayHooks<ActionRecorder> for DelegatingHooks {
        type Error = &'static str;

        fn read_reg(
            &mut self,
            emitter: &mut ActionRecorder,
            node: usize,
            reg: RegisterDesc,
        ) -> Result<<ActionRecorder as IrEmitter>::Value, Self::Error> {
            self.events.push(HookEvent::Read { node, reg });
            Ok(emitter.reg(reg))
        }

        fn write_reg(
            &mut self,
            emitter: &mut ActionRecorder,
            event: EventId,
            reg: RegisterDesc,
            value: <ActionRecorder as IrEmitter>::Value,
            _value_bits: u16,
            policy: RegisterWritePolicy,
        ) -> Result<(), Self::Error> {
            self.events.push(HookEvent::Write { event, reg });
            emitter.write_reg_with_policy(reg, value, policy);
            Ok(())
        }

        fn intrinsic_clobber(
            &mut self,
            _emitter: &mut ActionRecorder,
            event: EventId,
            index: usize,
            reg: OpaqueRegisterTarget,
        ) -> Result<(), Self::Error> {
            self.events.push(HookEvent::Clobber { event, index, reg });
            Ok(())
        }
    }

    fn replay_site(
        op: u32,
        operand: Option<SemanticOperandSite>,
        lane: Option<u32>,
    ) -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "ir.replay-provenance",
                SemanticProgramRevision::new(3),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            [SemanticPathElement::Op(op)],
            operand,
            lane,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    #[test]
    fn replay_installs_active_and_terminal_semantic_sites_without_leaking_active_scope() {
        let action_site = replay_site(
            4,
            Some(SemanticOperandSite::new(1, SemanticOperandRole::Read)),
            Some(2),
        );
        let terminal_site = replay_site(9, None, None);
        let mut source = RtlEmitter::new();
        source.set_semantic_site(Some(action_site.as_ref()));
        let left = source.imm(1, 8);
        let right = source.imm(2, 8);
        let sum = source.binop(BinOp::Add, left, right, 8);
        source.set_semantic_site(None);
        source.set_terminal_semantic_site(Some(terminal_site.as_ref()));
        let fragment = source.finish_legacy(ControlEffect::Jump {
            target: architectura_core::Target::indirect(sum),
        });

        let mut recorder = ActionRecorder::new();
        let replayed = fragment.replay_with_values(&mut recorder).unwrap();
        let extra_left = recorder.imm(3, 8);
        let extra_right = recorder.imm(4, 8);
        let _extra = recorder.binop(BinOp::Xor, extra_left, extra_right, 8);
        let recorded = recorder.finish(replayed.control).unwrap();

        let action_events: Vec<_> = recorded
            .events()
            .iter()
            .filter(|event| matches!(event.kind, RecordedEventKind::Action(_)))
            .collect();
        assert_eq!(action_events.len(), 2);
        assert_eq!(
            recorded
                .semantic_site(action_events[0].semantic_site.unwrap())
                .unwrap(),
            &action_site
        );
        assert_eq!(action_events[1].semantic_site, None);
        let terminal = recorded.events().last().unwrap();
        assert!(matches!(terminal.kind, RecordedEventKind::Terminal(_)));
        assert_eq!(
            recorded
                .semantic_site(terminal.semantic_site.unwrap())
                .unwrap(),
            &terminal_site
        );
    }

    #[test]
    fn replay_preserves_fault_error_codes() {
        let mut source = RtlEmitter::new();
        assert!(source.preserves_fault_error_codes());
        let cond = source.imm(1, 1);
        let code = source.imm(0x20, 32);
        let kind = architectura_core::FaultKind::new(
            "#NP",
            architectura_core::FaultTrigger::Privileged,
            architectura_core::FaultClass::Fault,
        );
        source.trap_if_with_error_code(cond, kind, code);
        let plain = source.imm(0, 1);
        source.trap_if(plain, kind);
        let fragment = source.finish_legacy(ControlEffect::FallThrough);
        let mut recorder = ActionRecorder::new();
        fragment.replay_with_values(&mut recorder).unwrap();
        let traps: Vec<_> = recorder
            .actions
            .iter()
            .filter_map(|action| match action {
                crate::record::SemanticAction::TrapIfWithErrorCode { .. } => Some(true),
                crate::record::SemanticAction::TrapIf { .. } => Some(false),
                _ => None,
            })
            .collect();
        assert_eq!(traps, vec![true, false]);
    }

    #[test]
    fn replay_re_emits_write_probes_with_identical_operands_and_requests() {
        let guard_reg = RegisterDesc::physical(0, 0, 1);
        let unguarded = crate::ir::test_memory_request(32);
        let guarded = crate::ir::test_memory_request(16).conventional_guarded_store();
        let mut source = RtlEmitter::new();
        let address = source.imm(0x1000, 64);
        let cond = source.reg(guard_reg);
        source.probe_write(address, None, unguarded.clone());
        source.probe_write(address, Some(cond), guarded.clone());
        let fragment = source.finish_legacy(ControlEffect::FallThrough);
        fragment.validate().unwrap();

        let mut recorder = ActionRecorder::new();
        fragment.replay_with_values(&mut recorder).unwrap();
        let probes: Vec<_> = recorder
            .actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::ProbeWrite {
                    addr,
                    cond,
                    request,
                } => Some((addr.clone(), cond.clone(), request.clone())),
                _ => None,
            })
            .collect();
        let expected_address = crate::record::ValueRef::Imm {
            value: 0x1000,
            bits: 64,
        };
        assert_eq!(
            probes,
            vec![
                (expected_address.clone(), None, unguarded),
                (
                    expected_address,
                    Some(crate::record::ValueRef::Reg(guard_reg)),
                    guarded
                ),
            ]
        );
    }

    #[test]
    fn replay_preserves_all_sites_from_a_multi_lane_default_expansion() {
        let parent = replay_site(
            12,
            Some(SemanticOperandSite::new(0, SemanticOperandRole::Write)),
            None,
        );
        let mut source = RtlEmitter::new();
        let left = source.imm(0x0102, 16);
        let right = source.imm(0x0304, 16);
        source.set_semantic_site(Some(parent.as_ref()));
        let _vector = source.vec_binop(BinOp::Add, left, right, 8, 2);
        source.set_semantic_site(None);
        let fragment = source.finish_legacy(ControlEffect::FallThrough);

        let sites: Vec<_> = fragment
            .nodes_with_ids()
            .skip(2)
            .map(|(event, _)| {
                fragment
                    .event_origin(event)
                    .and_then(|origin| fragment.origin_graph().semantic_site(origin).unwrap())
                    .cloned()
                    .expect("authored vector node retains a semantic site")
            })
            .collect();
        assert_eq!(sites[0], parent);
        assert!(sites.iter().any(|site| site.lane() == Some(0)));
        assert!(sites.iter().any(|site| site.lane() == Some(1)));
        assert!(sites[1..].iter().all(|site| site.lane().is_some()));

        let mut recorder = ActionRecorder::new();
        let replayed = fragment.replay_with_values(&mut recorder).unwrap();
        let recorded = recorder.finish(replayed.control).unwrap();
        let replayed_sites: Vec<_> = recorded
            .events()
            .iter()
            .filter_map(|event| match &event.kind {
                RecordedEventKind::Action(_) => event
                    .semantic_site
                    .and_then(|site| recorded.semantic_site(site))
                    .map(SemanticSite::lane),
                RecordedEventKind::Terminal(_) => None,
            })
            .collect();
        assert!(replayed_sites.contains(&Some(0)));
        assert!(replayed_sites.contains(&Some(1)));
        assert!(replayed_sites.iter().all(Option::is_some));
    }

    struct FailBefore(EventId);

    impl RegisterReplayHooks<ActionRecorder> for FailBefore {
        type Error = &'static str;

        fn before_event(
            &mut self,
            _emitter: &mut ActionRecorder,
            event: EventId,
        ) -> Result<(), Self::Error> {
            if event == self.0 {
                Err("injected replay-hook failure")
            } else {
                Ok(())
            }
        }

        fn read_reg(
            &mut self,
            emitter: &mut ActionRecorder,
            _node: usize,
            reg: RegisterDesc,
        ) -> Result<<ActionRecorder as IrEmitter>::Value, Self::Error> {
            Ok(emitter.reg(reg))
        }

        fn write_reg(
            &mut self,
            emitter: &mut ActionRecorder,
            _event: EventId,
            reg: RegisterDesc,
            value: <ActionRecorder as IrEmitter>::Value,
            _value_bits: u16,
            policy: RegisterWritePolicy,
        ) -> Result<(), Self::Error> {
            emitter.write_reg_with_policy(reg, value, policy);
            Ok(())
        }

        fn intrinsic_clobber(
            &mut self,
            _emitter: &mut ActionRecorder,
            _event: EventId,
            _clobber: usize,
            _target: OpaqueRegisterTarget,
        ) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    #[test]
    fn replay_error_clears_failed_active_and_terminal_semantic_sites() {
        let action_site = replay_site(2, None, None);
        let terminal_site = replay_site(7, None, None);
        let mut source = RtlEmitter::new();
        source.set_semantic_site(Some(action_site.as_ref()));
        let left = source.imm(1, 8);
        let right = source.imm(2, 8);
        let sum = source.binop(BinOp::Add, left, right, 8);
        let _later = source.unop(architectura_core::UnOp::Not, sum, 8);
        source.set_semantic_site(None);
        source.set_terminal_semantic_site(Some(terminal_site.as_ref()));
        let fragment = source.finish_legacy(ControlEffect::FallThrough);

        let mut recorder = ActionRecorder::new();
        let error = fragment
            .replay_with_register_hooks(&mut recorder, &mut FailBefore(EventId(3)), false, &[])
            .unwrap_err();
        assert!(matches!(error, RegisterReplayError::Hook(_)));

        let extra_left = recorder.imm(3, 8);
        let extra_right = recorder.imm(4, 8);
        let _extra = recorder.binop(BinOp::Xor, extra_left, extra_right, 8);
        let recorded = recorder.finish(ControlEffect::FallThrough).unwrap();
        let action_events: Vec<_> = recorded
            .events()
            .iter()
            .filter(|event| matches!(event.kind, RecordedEventKind::Action(_)))
            .collect();
        assert_eq!(action_events.len(), 2);
        assert_eq!(
            recorded
                .semantic_site(action_events[0].semantic_site.unwrap())
                .unwrap(),
            &action_site
        );
        assert_eq!(action_events[1].semantic_site, None);
        assert_eq!(recorded.events().last().unwrap().semantic_site, None);
    }

    fn duplicate_expression_fragment(
        first_site: &SemanticSite,
        second_site: &SemanticSite,
    ) -> Fragment {
        let mut source = RtlEmitter::new();
        let input = source.reg(RegisterDesc::physical(0, 1, 64));
        let mask = source.imm(0x55, 64);
        source.set_semantic_site(Some(first_site.as_ref()));
        let _first = source.binop(BinOp::Xor, input, mask, 64);
        source.set_semantic_site(Some(second_site.as_ref()));
        let second = source.binop(BinOp::Xor, input, mask, 64);
        source.set_semantic_site(None);
        source.finish_legacy(ControlEffect::Jump {
            target: architectura_core::Target::indirect(second),
        })
    }

    #[test]
    fn replay_preserves_same_site_transforms_and_does_not_guess_distinct_site_merges() {
        let first_site = replay_site(10, None, None);
        let distinct_site = replay_site(11, None, None);

        let mut same = duplicate_expression_fragment(&first_site, &first_site);
        same.optimize(crate::ir::OptimizeConfig::default()).unwrap();
        let representative = EventId(2);
        assert_eq!(
            same.origin_graph()
                .semantic_site(same.event_origin(representative).unwrap())
                .unwrap(),
            Some(&first_site)
        );
        let mut same_recorder = ActionRecorder::new();
        let replayed = same.replay_with_values(&mut same_recorder).unwrap();
        let same_record = same_recorder.finish(replayed.control).unwrap();
        let same_binop = same_record
            .events()
            .iter()
            .find(|event| {
                matches!(
                    event.kind,
                    RecordedEventKind::Action(ref action)
                        if matches!(action.as_ref(), SemanticAction::BinOp { .. })
                )
            })
            .unwrap();
        assert_eq!(
            same_record
                .semantic_site(same_binop.semantic_site.unwrap())
                .unwrap(),
            &first_site
        );

        let mut ambiguous = duplicate_expression_fragment(&first_site, &distinct_site);
        ambiguous
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(
            ambiguous
                .origin_graph()
                .semantic_site(ambiguous.event_origin(representative).unwrap())
                .unwrap(),
            None
        );
        let mut ambiguous_recorder = ActionRecorder::new();
        let replayed = ambiguous
            .replay_with_values(&mut ambiguous_recorder)
            .unwrap();
        let ambiguous_record = ambiguous_recorder.finish(replayed.control).unwrap();
        let ambiguous_binop = ambiguous_record
            .events()
            .iter()
            .find(|event| {
                matches!(
                    event.kind,
                    RecordedEventKind::Action(ref action)
                        if matches!(action.as_ref(), SemanticAction::BinOp { .. })
                )
            })
            .unwrap();
        assert_eq!(ambiguous_binop.semantic_site, None);
    }

    #[test]
    fn unified_control_replay_preserves_branch_and_wide_switch_metadata() {
        let mut branch_emitter = RtlEmitter::new();
        let condition = branch_emitter.imm(1, 1);
        let indirect_target = branch_emitter.imm(0x2000, 64);
        let branch = ControlTransfer::branch(
            condition,
            ControlTarget::Indirect(indirect_target),
            DecodeTransitionIntent::ToMode(CpuMode(3)),
            ControlTarget::Direct(0x1004),
            DecodeTransitionIntent::Preserve,
            ControlDelayPlan::taken_only(2, DelaySlotCommitPolicy::WithTransfer).unwrap(),
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let branch = branch_emitter.finish(branch);
        let mut recorder = ActionRecorder::new();
        let replayed = branch.replay_with_values(&mut recorder).unwrap();
        let replayed_target = replayed.value(indirect_target).unwrap();
        assert_eq!(replayed.control.kind(), ControlTransferKind::Branch);
        let successors = replayed.control.edges().unwrap().successors();
        assert_eq!(successors[0].id().get(), 0);
        assert_eq!(successors[0].role(), ControlSuccessorRole::Taken);
        assert!(matches!(successors[0].guard(), ControlGuard::When(_)));
        assert!(matches!(
            successors[0].destination(),
            ControlDestination::Target(ControlTarget::Indirect(value))
                if value == &replayed_target
        ));
        assert!(matches!(
            successors[0].context(),
            SuccessorDecodeContext::Next(DecodeTransitionIntent::ToMode(CpuMode(3)))
        ));
        assert!(matches!(
            successors[0].schedule(),
            architectura_core::ControlSchedule::AfterDelaySlots {
                disposition: DelaySlotDisposition::Execute,
                commits: DelaySlotCommitPolicy::WithTransfer,
                ..
            }
        ));
        assert_eq!(successors[1].id().get(), 1);
        assert_eq!(successors[1].role(), ControlSuccessorRole::NotTaken);
        assert!(matches!(successors[1].guard(), ControlGuard::Unless(_)));
        assert!(matches!(
            successors[1].schedule(),
            architectura_core::ControlSchedule::AfterDelaySlots {
                disposition: DelaySlotDisposition::Annul,
                ..
            }
        ));

        let mut switch_emitter = RtlEmitter::new();
        let selector =
            switch_emitter.imm_wide(&[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210], 128);
        let case = ControlCaseConstant::try_new(
            128,
            &[0x1111_2222_3333_4444, 0xaaaa_bbbb_cccc_dddd],
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let switch = ControlTransfer::switch(
            selector,
            vec![(
                case.clone(),
                ControlTarget::Direct(0x4000),
                DecodeTransitionIntent::ToMode(CpuMode(4)),
            )],
            (
                ControlTarget::Direct(0x5000),
                DecodeTransitionIntent::Preserve,
            ),
            SemanticFidelity::UNKNOWN,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let switch = switch_emitter.finish(switch);
        let mut recorder = ActionRecorder::new();
        let replayed = switch.replay_with_values(&mut recorder).unwrap();
        let replayed_selector = replayed.value(selector).unwrap();
        assert_eq!(replayed.control.kind(), ControlTransferKind::Switch);
        let successors = replayed.control.edges().unwrap().successors();
        assert!(matches!(
            successors[0].guard(),
            ControlGuard::SelectorEquals { selector: mapped, value }
                if mapped == &replayed_selector
                    && value.bits() == 128
                    && value.limbs() == case.limbs()
        ));
        assert_eq!(successors[0].role(), ControlSuccessorRole::Case(0));
        assert_eq!(successors[1].role(), ControlSuccessorRole::Default);
        assert!(matches!(
            successors[1].guard(),
            ControlGuard::SelectorDefault { selector: mapped }
                if mapped == &replayed_selector
        ));
    }

    #[test]
    fn unified_control_replay_preserves_call_and_repeat_records() {
        let continuation_fidelity = SemanticFidelity::exact(
            ObservableFacets::CONTROL,
            architectura_core::DeterminismClass::Deterministic,
        );
        let mut call_emitter = RtlEmitter::new();
        let target = call_emitter.imm(0x2000, 64);
        let continuation = call_emitter.imm(0x1004, 64);
        let link = call_emitter.imm(0x1008, 64);
        let call = ControlTransfer::call_target(
            ControlTarget::Indirect(target),
            DecodeTransitionIntent::ToMode(CpuMode(5)),
            Some((
                ControlTarget::Indirect(continuation),
                DecodeTransitionIntent::Preserve,
                continuation_fidelity,
            )),
            ControlLink::new(ControlLinkValue::Computed(link), LinkTiming::BeforeTransfer),
            architectura_core::ControlSchedule::InstructionBoundary,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let call = call_emitter.finish(call);
        let mut recorder = ActionRecorder::new();
        let replayed = call.replay_with_values(&mut recorder).unwrap();
        let replayed_target = replayed.value(target).unwrap();
        let replayed_continuation = replayed.value(continuation).unwrap();
        let replayed_link = replayed.value(link).unwrap();
        assert_eq!(replayed.control.kind(), ControlTransferKind::Call);
        let call = replayed.control.call().unwrap();
        assert_eq!(call.target().id().get(), 0);
        assert!(matches!(
            call.target().destination(),
            ControlDestination::Target(ControlTarget::Indirect(value))
                if value == &replayed_target
        ));
        let deferred = call.continuation().unwrap();
        assert_eq!(deferred.id().get(), 1);
        assert_eq!(deferred.fidelity(), continuation_fidelity);
        assert!(matches!(
            deferred.target(),
            ControlTarget::Indirect(value)
                if value == &replayed_continuation
        ));
        assert!(matches!(
            call.link().return_address(),
            ControlLinkValue::Computed(value) if value == &replayed_link
        ));
        assert_eq!(call.link().timing(), LinkTiming::BeforeTransfer);

        static EMPTY_OPS: [architectura_core::MicroOp; 0] = [];
        static EMPTY_PROGRAM: SemProgram = SemProgram::new(0, &EMPTY_OPS);
        static REPEAT_ENTRY: SemEntry = SemEntry::sem(
            "REPLAY_REPEAT",
            Pattern::Nop,
            OpKind::None,
            FlagBehavior::None,
        );
        let mut repeat_emitter = RtlEmitter::new();
        let condition = repeat_emitter.imm(1, 1);
        let exit = repeat_emitter.imm(0x6000, 64);
        let repeat = ControlTransfer::repeat_loop(
            condition,
            StaticRepeat {
                body: &EMPTY_PROGRAM,
                latch: &EMPTY_PROGRAM,
                entry: REPEAT_ENTRY,
                parent_site: None,
            },
            ControlTarget::Indirect(exit),
            DecodeTransitionIntent::ToMode(CpuMode(6)),
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let repeat = repeat_emitter.finish(repeat);
        let mut recorder = ActionRecorder::new();
        let replayed = repeat.replay_with_values(&mut recorder).unwrap();
        let replayed_condition = replayed.value(condition).unwrap();
        let replayed_exit = replayed.value(exit).unwrap();
        assert_eq!(replayed.control.kind(), ControlTransferKind::Repeat);
        let repeat = replayed.control.repeat().unwrap();
        assert_eq!(repeat.condition(), &replayed_condition);
        assert!(std::ptr::eq(repeat.body().body, &EMPTY_PROGRAM));
        assert!(std::ptr::eq(repeat.body().latch, &EMPTY_PROGRAM));
        assert_eq!(repeat.body().entry.mnemonic, "REPLAY_REPEAT");
        assert_eq!(repeat.exit().id().get(), 1);
        assert!(matches!(
            repeat.exit().destination(),
            ControlDestination::Target(ControlTarget::Indirect(value))
                if value == &replayed_exit
        ));
    }

    #[test]
    fn standalone_grouped_repeat_root_rejects_before_emitter_mutation() {
        static EMPTY_PROGRAM: SemProgram = SemProgram::new(0, &[]);

        let mut source = RtlEmitter::new();
        source.set_instruction_execution_root(architectura_core::InstructionExecutionGroupId::new(
            0x51,
        ));
        let condition = source.imm(1, 1);
        let fragment = source.finish_legacy(ControlEffect::Rep {
            cond: condition,
            body: &EMPTY_PROGRAM,
            latch: &EMPTY_PROGRAM,
            entry: SemEntry::nop("GROUPED_REPEAT"),
        });

        let mut recorder = ActionRecorder::new();
        let error = fragment.replay(&mut recorder).unwrap_err();
        assert_eq!(error, ReplayError::GroupedRepeatRequiresFunctionReplay);
        assert!(
            recorder.actions.is_empty(),
            "standalone admission must fail before the emitter observes the grouped root"
        );
    }

    #[test]
    fn multi_output_opaque_replay_invokes_the_sink_once() {
        let descriptor = OpaqueIntrinsicSpecRef::pure("replay.multi")
            .materialize_with_limits(&[32], &[16, 64], &ResourceLimits::STANDARD)
            .unwrap();
        let mut rtl = RtlEmitter::new();
        let argument = rtl.imm(7, 32);
        let outputs = rtl.opaque_intrinsic(descriptor, &[argument]);
        assert_eq!(outputs.len(), 2);
        let fragment = rtl.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            fragment
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::IntrinsicMulti { .. }))
                .count(),
            1
        );

        let mut replay = ActionRecorder::new();
        fragment.replay_with_values(&mut replay).unwrap();
        assert_eq!(
            replay
                .actions
                .iter()
                .filter(|action| matches!(action, SemanticAction::IntrinsicMulti { .. }))
                .count(),
            1
        );
        assert!(matches!(
            replay.actions.as_slice(),
            [SemanticAction::IntrinsicMulti {
                execution: OpaqueExecutionId(0),
                descriptor,
                dsts,
                ..
            }] if descriptor.identity.name == "replay.multi" && dsts.len() == 2
        ));
    }

    #[test]
    fn register_hooks_preserve_raw_replay_and_receive_ordered_sites() {
        let reg = RegisterDesc::physical(3, 7, 64);
        let clobber0 = RegisterId::physical(8, 7);
        let clobber1 = RegisterId::physical(9, 7);
        let mut rtl = RtlEmitter::new();
        let old = rtl.reg(reg);
        let one = rtl.imm(1, 64);
        let next = rtl.binop(BinOp::Add, old, one, 64);
        rtl.write_reg(reg, next);
        rtl.intrinsic("test.clobber", &[next], &[clobber0, clobber1]);
        let fragment = rtl.finish_legacy(ControlEffect::FallThrough);

        let mut raw = ActionRecorder::new();
        fragment.replay_with_values(&mut raw).unwrap();

        let mut hooked = ActionRecorder::new();
        let mut hooks = DelegatingHooks::default();
        let replayed = fragment
            .replay_with_register_hooks(&mut hooked, &mut hooks, false, &[])
            .unwrap();

        assert_eq!(
            replayed.control.kind(),
            architectura_core::ControlTransferKind::Fallthrough
        );
        assert_eq!(hooked.actions, raw.actions);
        assert_eq!(
            hooks.events,
            vec![
                HookEvent::Read { node: 0, reg },
                HookEvent::Write {
                    event: EventId(3),
                    reg,
                },
                HookEvent::Clobber {
                    event: EventId(4),
                    index: 0,
                    reg: OpaqueRegisterTarget::Storage(clobber0),
                },
                HookEvent::Clobber {
                    event: EventId(4),
                    index: 1,
                    reg: OpaqueRegisterTarget::Storage(clobber1),
                },
            ]
        );
    }
}
