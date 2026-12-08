//! Executable parent-register SSA replay.
//!
//! Blocks receive only their live-in parent registers as parameters. Normal
//! edges carry one simultaneous assignment batch for the target's live-ins;
//! call-return edges carry explicit stable unknowns, while exceptional edges
//! capture the architectural state immediately before their faulting node.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{
    ArchManifest, BinOp, ChoiceBindingError, ControlCaseConstant, ControlStopReason, ControlTrap,
    IrEmitter, MaterializedDecodeEdge, RegisterDesc, RegisterFile,
};

use crate::ir::register::{clobber_parent, clobbered_parents, register_write_view};
use crate::ir::replay::{RegisterReplayError, RegisterReplayHooks};
use crate::ir::{
    register_view, BlockId, BlockValue, CfgTarget, Completion, EventId, EventSite, Function,
    FunctionError, Node, NodeSite, ParentReg, ReplayError, ReplayedFragment, Terminator, WriteKind,
};

type SinkReplayResult<S, T> =
    Result<T, RegisterSsaReplayError<<S as RegisterSsaReplaySink>::Error>>;
type LoweredTarget<S> = SsaTarget<<S as RegisterSsaReplaySink>::Block, <S as IrEmitter>::Value>;
type LoweredTerminator<S> =
    SsaTerminator<<S as RegisterSsaReplaySink>::Block, <S as IrEmitter>::Value>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum UnknownReason {
    IntrinsicClobber { site: EventSite, index: usize },
    CallReturn { from: BlockId },
    PreciseLoadFault { site: EventSite },
}

/// Location of a register access during SSA replay. Reads are transient SSA
/// definitions keyed by vector index; writes and clobbers are stable events.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RegisterAccessSite {
    Read(NodeSite),
    Effect(EventSite),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CallMemoryEffect {
    None,
    Read,
    Write,
    ReadWrite,
    Unknown,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CallSummary {
    /// Architectural parents whose incoming values are observable by the callee.
    pub inputs: BTreeSet<ParentReg>,
    /// Architectural parents defined or clobbered when the call returns.
    pub outputs: BTreeSet<ParentReg>,
    pub memory: CallMemoryEffect,
    pub returns: bool,
}

pub struct CallSite<'a> {
    pub block: BlockId,
    pub target: &'a CfgTarget,
}

pub trait CallSummaryProvider {
    /// Return `None` to request the conservative all-state/unknown-memory policy.
    fn summarize(&self, site: CallSite<'_>) -> Option<CallSummary>;
}

#[derive(Clone, Copy, Default, Debug)]
pub struct ConservativeCallSummaries;

impl CallSummaryProvider for ConservativeCallSummaries {
    fn summarize(&self, _site: CallSite<'_>) -> Option<CallSummary> {
        None
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisterValue<V> {
    pub reg: ParentReg,
    pub value: V,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisterState<V> {
    pub values: Vec<RegisterValue<V>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdgeAssignment<V> {
    pub reg: ParentReg,
    /// The successor block parameter receiving this edge's argument.
    pub parameter: V,
    /// The predecessor value assigned simultaneously with every other entry.
    pub argument: V,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdgeArguments<V> {
    pub assignments: Vec<EdgeAssignment<V>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SsaTarget<B, V> {
    Block {
        id: BlockId,
        block: B,
        arguments: EdgeArguments<V>,
        /// `None` is reserved for the synthetic prologue-to-entry edge.
        context: Option<MaterializedDecodeEdge>,
    },
    Direct {
        va: u64,
        context: MaterializedDecodeEdge,
        state: RegisterState<V>,
    },
    Indirect {
        value: V,
        context: MaterializedDecodeEdge,
        state: RegisterState<V>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SsaTerminator<B, V> {
    Jump(SsaTarget<B, V>),
    Branch {
        condition: V,
        taken: SsaTarget<B, V>,
        fallthrough: SsaTarget<B, V>,
    },
    Switch {
        selector: V,
        cases: Vec<(ControlCaseConstant, SsaTarget<B, V>)>,
        default: SsaTarget<B, V>,
    },
    Call {
        target: SsaTarget<B, V>,
        continuation: Option<SsaTarget<B, V>>,
        summary: CallSummary,
    },
    Return {
        target: Option<V>,
        state: RegisterState<V>,
    },
    Trap {
        trap: ControlTrap,
        state: RegisterState<V>,
    },
    ConditionalTrap {
        condition: V,
        trap: ControlTrap,
        fallthrough: SsaTarget<B, V>,
        trap_state: RegisterState<V>,
    },
    Stop {
        reason: ControlStopReason,
        state: RegisterState<V>,
    },
    Unreachable,
}

/// Value paired with an optional IEEE sticky-status word returned by
/// [`RegisterSsaReplaySink::emit_dynamic_fp_unary`] and
/// [`RegisterSsaReplaySink::emit_dynamic_fp_fma`].
pub type DynamicFpOptionalStatus<V> = (V, Option<V>);

/// Request delivered to [`RegisterSsaReplaySink::emit_dynamic_fp_binop_status`]
/// for a dynamically-rounded binary floating-point operation with status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicFpBinOpRequest<V> {
    pub op: architectura_core::FpOp,
    pub a: V,
    pub b: V,
    pub bits: u16,
    pub round_source: Option<architectura_core::vm::RoundSrc>,
    /// Live SSA value of the architectural FP control register (e.g. `MXCSR` or
    /// `FPCR`) and its bit width, when captured by the lifted node.
    pub control: Option<(V, u16)>,
}

/// Request delivered to [`RegisterSsaReplaySink::emit_dynamic_fp_unary`] for a
/// dynamically-rounded unary or conversion floating-point operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicFpUnaryRequest<V> {
    pub kind: crate::ir::FpUnaryKind,
    pub value: V,
    pub from_bits: u16,
    pub to_bits: u16,
    pub round_source: Option<architectura_core::vm::RoundSrc>,
    /// Live SSA value of the architectural FP control register (e.g. `MXCSR` or
    /// `FPCR`) and its bit width, when captured by the lifted node.
    pub control: Option<(V, u16)>,
    pub with_status: bool,
}

/// Request delivered to [`RegisterSsaReplaySink::emit_dynamic_fp_fma`] for a
/// dynamically-rounded fused multiply-add operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DynamicFpFmaRequest<V> {
    pub a: V,
    pub b: V,
    pub c: V,
    pub bits: u16,
    pub round_source: Option<architectura_core::vm::RoundSrc>,
    /// Live SSA value of the architectural FP control register (e.g. `MXCSR` or
    /// `FPCR`) and its bit width, when captured by the lifted node.
    pub control: Option<(V, u16)>,
    pub with_status: bool,
}

/// A CFG sink capable of receiving executable register SSA.
///
/// `create_prologue` supplies a synthetic function entry. The lowerer reads the
/// initial architectural registers only there and emits one parameterized edge
/// to the discovered entry block. Consequently, a backedge to the discovered
/// entry is an ordinary SSA edge rather than a special-case phi.
pub trait RegisterSsaReplaySink: IrEmitter {
    type Block: Clone;
    type Error: std::error::Error + 'static;

    /// Declare non-baseline CFG and exceptional-state contracts implemented by
    /// this sink. Generic replay checks these before any backend mutation.
    fn replay_capabilities(&self) -> crate::ir::ReplayCapabilities {
        crate::ir::ReplayCapabilities::none()
    }

    /// Opt into single-edge state inheritance. When this returns `true`, a
    /// non-entry block entered by exactly one CFG edge (counting each Branch
    /// arm, Switch case, returning call continuation, and exceptional route
    /// separately) whose source block replays earlier declares no block
    /// parameters: `declare_block_parameters` receives an empty register list
    /// for it, and that edge carries empty [`EdgeArguments`]. The successor's
    /// entry state is the state the edge would have passed, so its body and
    /// terminator reference values defined in the predecessor directly. This
    /// includes call-summary outputs and other `fresh_unknown` values, which
    /// the sink materializes in the predecessor before its terminator, and the
    /// rolled-back checkpoint state of an exceptional edge. The sink must
    /// accept such cross-block SSA references; they are always dominated by the
    /// sole predecessor. The default `false` keeps every block parameterized.
    fn single_edge_state_inheritance(&self) -> bool {
        false
    }

    /// Opt into receiving dynamically-rounded FP operations (`FpBinOpStatus`,
    /// `FpUnary`, `FpFma`, `FpFmaStatus` with `RoundMode::Dynamic`) together
    /// with their live SSA FP control-register snapshot (`MXCSR`/`FPCR`) via
    /// [`Self::emit_dynamic_fp_binop_status`], [`Self::emit_dynamic_fp_unary`],
    /// and [`Self::emit_dynamic_fp_fma`].
    ///
    /// Defaults to `false`, preserving preflight rejection with
    /// [`RegisterSsaReplayError::UnsupportedFpRounding`] /
    /// [`RegisterSsaReplayError::UnsupportedFmaRounding`].
    fn supports_dynamic_fp_control(&self) -> bool {
        false
    }

    /// Lower a dynamically-rounded binary FP operation with status using the
    /// explicit live SSA control-register snapshot in `request.control`.
    fn emit_dynamic_fp_binop_status(
        &mut self,
        _request: DynamicFpBinOpRequest<Self::Value>,
    ) -> Result<(Self::Value, Self::Value), Self::Error> {
        panic!(
            "RegisterSsaReplaySink opted into dynamic FP control without implementing emit_dynamic_fp_binop_status"
        );
    }

    /// Lower a dynamically-rounded unary/conversion FP operation using the
    /// explicit live SSA control-register snapshot in `request.control`.
    /// Must return `Some(status)` whenever `request.with_status` is `true`.
    fn emit_dynamic_fp_unary(
        &mut self,
        _request: DynamicFpUnaryRequest<Self::Value>,
    ) -> Result<DynamicFpOptionalStatus<Self::Value>, Self::Error> {
        panic!(
            "RegisterSsaReplaySink opted into dynamic FP control without implementing emit_dynamic_fp_unary"
        );
    }

    /// Lower a dynamically-rounded fused multiply-add using the explicit live
    /// SSA control-register snapshot in `request.control`.
    /// Must return `Some(status)` whenever `request.with_status` is `true`.
    fn emit_dynamic_fp_fma(
        &mut self,
        _request: DynamicFpFmaRequest<Self::Value>,
    ) -> Result<DynamicFpOptionalStatus<Self::Value>, Self::Error> {
        panic!(
            "RegisterSsaReplaySink opted into dynamic FP control without implementing emit_dynamic_fp_fma"
        );
    }

    fn declare_function_incompleteness(
        &mut self,
        _incompleteness: &crate::ir::LiftingIncompleteness,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Reject unsupported deterministic shapes before the caller-owned backend
    /// object is mutated.
    fn preflight(
        &mut self,
        function: &Function,
        registers: &[ParentReg],
    ) -> Result<(), Self::Error>;
    fn create_prologue(
        &mut self,
        entry: BlockId,
        entry_address: u64,
    ) -> Result<Self::Block, Self::Error>;
    fn create_block(&mut self, id: BlockId, start_address: u64)
        -> Result<Self::Block, Self::Error>;
    /// Declare stable ordered-instruction metadata before any block body is
    /// emitted. Sinks may retain it for delayed/compound lowering provenance.
    fn declare_ordered_bundle(
        &mut self,
        _bundle: &crate::ir::OrderedBundle,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Declare exact source-event provenance before replaying this fragment.
    fn declare_fragment_origins(
        &mut self,
        _block: &Self::Block,
        _fragment: usize,
        _graph: &crate::ir::OriginGraph,
        _events: &BTreeMap<EventId, crate::ir::OriginId>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    fn declare_fragment_incompleteness(
        &mut self,
        _block: &Self::Block,
        _fragment: usize,
        _incompleteness: &crate::ir::LiftingIncompleteness,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    fn declare_fragment_observations(
        &mut self,
        _block: &Self::Block,
        _fragment: usize,
        _observations: &crate::ir::ObservationSet,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Declare this block's live-in parameters before any body is replayed.
    /// Returned values must have the same length and order as `registers`.
    /// `registers` is empty for blocks that inherit their sole incoming edge's
    /// state (see [`Self::single_edge_state_inheritance`]).
    fn declare_block_parameters(
        &mut self,
        block: &Self::Block,
        registers: &[ParentReg],
    ) -> Result<Vec<Self::Value>, Self::Error>;
    fn set_entry(&mut self, prologue: &Self::Block) -> Result<(), Self::Error>;
    fn position_at_block(&mut self, block: &Self::Block) -> Result<(), Self::Error>;
    /// Produce one stable arbitrary definition. LLVM implementations must use
    /// e.g. `freeze undef`: raw `undef` (which may vary by use) and poison are
    /// both invalid. Register-machine sinks must define, not merely allocate,
    /// the returned temporary.
    fn fresh_unknown(
        &mut self,
        reason: UnknownReason,
        reg: ParentReg,
    ) -> Result<Self::Value, Self::Error>;
    /// Declares pending exceptional state before the block body. A sink that
    /// cannot attach it to real faulting/invoke edges must return an error; it
    /// must not fabricate a normal predecessor edge.
    fn emit_unwind_edge(
        &mut self,
        from: &Self::Block,
        to: &Self::Block,
        edge: crate::ir::ExceptionalEdge,
        memory: &crate::ir::ExceptionalMemoryState,
        arguments: EdgeArguments<Self::Value>,
    ) -> Result<(), Self::Error>;
    fn emit_ssa_terminator(
        &mut self,
        terminator: SsaTerminator<Self::Block, Self::Value>,
    ) -> Result<(), Self::Error>;
    fn finish_function(&mut self) -> Result<(), Self::Error>;
}

type TransactionCheckpoint<V> = (
    Option<crate::ir::TransactionRegionId>,
    BTreeMap<ParentReg, V>,
);

#[derive(Debug)]
#[non_exhaustive]
pub enum RegisterSsaReplayError<E> {
    InvalidFunction(FunctionError),
    UnsupportedCapabilities(Vec<crate::ir::ReplayCapability>),
    PersistentChoiceBinding(ChoiceBindingError),
    Sink(E),
    UnreachableBlock(BlockId),
    MissingBlock(BlockId),
    ParameterCount {
        block: BlockId,
        expected: usize,
        actual: usize,
    },
    MissingParent {
        site: RegisterAccessSite,
        parent: ParentReg,
    },
    UnsupportedRegisterSlice {
        site: RegisterAccessSite,
        reg: RegisterDesc,
        parent: ParentReg,
    },
    Fragment {
        block: BlockId,
        fragment: usize,
        source: ReplayError,
    },
    ReferencedValue {
        block: BlockId,
        reference: BlockValue,
        source: ReplayError,
    },
    UnresolvedControl(BlockId),
    UnsupportedFpRounding {
        block: BlockId,
        fragment: usize,
        node: usize,
    },
    UnsupportedFmaRounding {
        block: BlockId,
        fragment: usize,
        node: usize,
    },
    UnsupportedRepeat(BlockId),
    UnsupportedBlockCall(BlockId),
}

impl<E: fmt::Debug> fmt::Display for RegisterSsaReplayError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl<E: std::error::Error + 'static> std::error::Error for RegisterSsaReplayError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sink(source) => Some(source),
            Self::InvalidFunction(source) => Some(source),
            Self::PersistentChoiceBinding(source) => Some(source),
            _ => None,
        }
    }
}

impl Function {
    /// Replay this complete function as executable, state-threaded register SSA.
    ///
    /// Register reads/writes are consumed by the lowering and do not reach the
    /// target emitter. Memory, arithmetic, faults, atomics, and intrinsics still
    /// dispatch directly to the sink's exact [`IrEmitter`] overrides.
    pub fn replay_register_ssa<S: RegisterSsaReplaySink>(
        &self,
        arch: &ArchManifest,
        sink: &mut S,
    ) -> Result<(), RegisterSsaReplayError<S::Error>> {
        self.replay_register_ssa_with_calls(arch, sink, &ConservativeCallSummaries)
    }

    pub fn replay_register_ssa_with_calls<S: RegisterSsaReplaySink, P: CallSummaryProvider>(
        &self,
        arch: &ArchManifest,
        sink: &mut S,
        provider: &P,
    ) -> Result<(), RegisterSsaReplayError<S::Error>> {
        if self.completion != Completion::Complete {
            return Err(RegisterSsaReplayError::InvalidFunction(
                FunctionError::IncompleteFunction,
            ));
        }
        self.validate()
            .map_err(RegisterSsaReplayError::InvalidFunction)?;
        let unsupported = self
            .replay_requirements()
            .unsupported_by(sink.replay_capabilities());
        if !unsupported.is_empty() {
            return Err(RegisterSsaReplayError::UnsupportedCapabilities(unsupported));
        }
        for (&block, contents) in &self.blocks {
            for (fragment, body) in contents.fragments.iter().enumerate() {
                for (index, node) in body.nodes.iter().enumerate() {
                    // Dynamic FP/FMA resolves rounding control through the
                    // architectural FP control register (`MXCSR`/`FPCR`). Sinks
                    // that opt into `supports_dynamic_fp_control` receive that
                    // live SSA control snapshot explicitly; others reject
                    // before sink mutation.
                    if !sink.supports_dynamic_fp_control() {
                        if matches!(
                            node,
                            Node::FpFma {
                                round: architectura_core::RoundMode::Dynamic,
                                ..
                            } | Node::FpFmaStatus {
                                round: architectura_core::RoundMode::Dynamic,
                                ..
                            }
                        ) {
                            return Err(RegisterSsaReplayError::UnsupportedFmaRounding {
                                block,
                                fragment,
                                node: index,
                            });
                        }
                        if matches!(node, Node::FpUnary { kind, round, .. }
                            if round.unwrap_or(match kind {
                                crate::ir::FpUnaryKind::Unary(architectura_core::FpUnOp::Round(mode)) => *mode,
                                _ => architectura_core::RoundMode::Dynamic,
                            }) == architectura_core::RoundMode::Dynamic)
                        {
                            return Err(RegisterSsaReplayError::UnsupportedFpRounding {
                                block,
                                fragment,
                                node: index,
                            });
                        }
                        if matches!(
                            node,
                            Node::FpBinOpStatus {
                                round: architectura_core::RoundMode::Dynamic,
                                ..
                            }
                        ) {
                            return Err(RegisterSsaReplayError::UnsupportedFpRounding {
                                block,
                                fragment,
                                node: index,
                            });
                        }
                    }
                    if let Some(policy) = node.guest_atomicity_policy() {
                        sink.preflight_guest_atomicity(policy).map_err(|error| {
                            RegisterSsaReplayError::Fragment {
                                block,
                                fragment,
                                source: ReplayError::BackendCapability(error),
                            }
                        })?;
                    }
                    if matches!(node, Node::LoadTry { .. }) {
                        sink.preflight_fault_reporting_load().map_err(|error| {
                            RegisterSsaReplayError::Fragment {
                                block,
                                fragment,
                                source: ReplayError::BackendCapability(error),
                            }
                        })?;
                    }
                    if let Node::ClearReservation { reservation } = node {
                        sink.preflight_reservation_clear(*reservation)
                            .map_err(|error| RegisterSsaReplayError::Fragment {
                                block,
                                fragment,
                                source: ReplayError::BackendCapability(error),
                            })?;
                    }
                }
            }
        }
        let memory_states = self
            .exceptional_memory_states()
            .map_err(RegisterSsaReplayError::InvalidFunction)?;
        let instruction_choices = self
            .instruction_execution_choice_plan()
            .map_err(RegisterSsaReplayError::InvalidFunction)?;
        let persistent_choices = self
            .persistent_choice_plan()
            .map_err(RegisterSsaReplayError::InvalidFunction)?;
        let reachable = self.reachable();
        if let Some(&block) = self.blocks.keys().find(|block| !reachable.contains(block)) {
            return Err(RegisterSsaReplayError::UnreachableBlock(block));
        }
        for (&id, block) in &self.blocks {
            if matches!(
                block.terminator,
                Terminator::Call {
                    target: CfgTarget::Block { .. },
                    ..
                }
            ) {
                return Err(RegisterSsaReplayError::UnsupportedBlockCall(id));
            }
        }

        let dynamic_fp_control = sink.supports_dynamic_fp_control();
        let mut registers = collect_registers(self, &arch.register_file, dynamic_fp_control);
        let mut call_summaries = BTreeMap::new();
        for (&id, block) in &self.blocks {
            if let Terminator::Call {
                target,
                continuation,
            } = &block.terminator
            {
                let summary = provider.summarize(CallSite { block: id, target });
                if let Some(summary) = &summary {
                    registers.extend(summary.inputs.iter().copied());
                    registers.extend(summary.outputs.iter().copied());
                    registers.sort_unstable();
                    registers.dedup();
                }
                call_summaries.insert((id, continuation.is_some()), summary);
            }
        }
        let register_set: BTreeSet<_> = registers.iter().copied().collect();
        let resolved_call_summaries: BTreeMap<_, _> = call_summaries
            .into_iter()
            .map(|((id, has_continuation), summary)| {
                let summary = summary.unwrap_or_else(|| CallSummary {
                    inputs: register_set.clone(),
                    outputs: register_set.clone(),
                    memory: CallMemoryEffect::Unknown,
                    returns: has_continuation,
                });
                (id, summary)
            })
            .collect();
        let live_in = register_live_ins(
            self,
            &arch.register_file,
            &register_set,
            &resolved_call_summaries,
            dynamic_fp_control,
        );
        sink.predeclare_persistent_choices(&persistent_choices)
            .map_err(RegisterSsaReplayError::PersistentChoiceBinding)?;
        sink.preflight(self, &registers)
            .map_err(RegisterSsaReplayError::Sink)?;
        sink.declare_function_incompleteness(&self.incompleteness)
            .map_err(RegisterSsaReplayError::Sink)?;
        let entry_block = self.blocks[&self.entry].start_address;
        let prologue = sink
            .create_prologue(self.entry, entry_block)
            .map_err(RegisterSsaReplayError::Sink)?;
        let mut blocks = BTreeMap::new();
        for (&id, block) in &self.blocks {
            let handle = sink
                .create_block(id, block.start_address)
                .map_err(RegisterSsaReplayError::Sink)?;
            blocks.insert(id, handle);
        }
        for bundle in self.bundles.values() {
            sink.declare_ordered_bundle(bundle)
                .map_err(RegisterSsaReplayError::Sink)?;
        }

        let order = self.replay_block_order();
        let inheriting = if sink.single_edge_state_inheritance() {
            single_edge_blocks(self, &order, &resolved_call_summaries)
        } else {
            BTreeSet::new()
        };
        let mut parameters = BTreeMap::new();
        for (&id, handle) in &blocks {
            let block_registers: Vec<_> = if inheriting.contains(&id) {
                Vec::new()
            } else {
                live_in[&id].iter().copied().collect()
            };
            let values = sink
                .declare_block_parameters(handle, &block_registers)
                .map_err(RegisterSsaReplayError::Sink)?;
            if values.len() != block_registers.len() {
                return Err(RegisterSsaReplayError::ParameterCount {
                    block: id,
                    expected: block_registers.len(),
                    actual: values.len(),
                });
            }
            if !inheriting.contains(&id) {
                parameters.insert(id, block_registers.into_iter().zip(values).collect());
            }
        }
        let mut entries = BlockEntries {
            parameters,
            live_in,
            inherited: BTreeMap::new(),
        };

        sink.set_entry(&prologue)
            .map_err(RegisterSsaReplayError::Sink)?;
        sink.position_at_block(&prologue)
            .map_err(RegisterSsaReplayError::Sink)?;
        sink.set_semantic_site(None);
        sink.set_terminal_semantic_site(None);
        let entry = self.entry;
        let entry_registers: Vec<_> = entries.live_in[&entry].iter().copied().collect();
        let initial: BTreeMap<_, _> = entry_registers
            .iter()
            .copied()
            .map(|reg| (reg, sink.reg(RegisterDesc::new(reg.id, reg.bits))))
            .collect();
        let entry_handle = block_handle(&blocks, entry)?;
        let entry_arguments = entries.edge_arguments(entry, &initial)?;
        sink.emit_ssa_terminator(SsaTerminator::Jump(SsaTarget::Block {
            id: entry,
            block: entry_handle,
            arguments: entry_arguments,
            context: None,
        }))
        .map_err(RegisterSsaReplayError::Sink)?;

        for id in order {
            let block = &self.blocks[&id];
            let handle = block_handle(&blocks, id)?;
            sink.position_at_block(&handle)
                .map_err(RegisterSsaReplayError::Sink)?;
            sink.set_semantic_site(None);
            sink.set_terminal_semantic_site(None);

            let mut state = entries.entry_state(id);
            let mut fragments = Vec::with_capacity(block.fragments.len());
            let mut transaction_checkpoint: Option<TransactionCheckpoint<S::Value>> = None;
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                // Only the final fragment's returned control can contribute the
                // block terminator. Do not let an earlier terminal scope leak
                // through a later metadata/sink error.
                sink.set_semantic_site(None);
                sink.set_terminal_semantic_site(None);
                let origins = fragment.current_event_origins();
                sink.declare_fragment_origins(
                    &handle,
                    fragment_index,
                    fragment.origin_graph(),
                    &origins,
                )
                .map_err(RegisterSsaReplayError::Sink)?;
                sink.declare_fragment_incompleteness(
                    &handle,
                    fragment_index,
                    fragment.incompleteness(),
                )
                .map_err(RegisterSsaReplayError::Sink)?;
                sink.declare_fragment_observations(
                    &handle,
                    fragment_index,
                    fragment.observation_set(),
                )
                .map_err(RegisterSsaReplayError::Sink)?;
                let mut exceptional_edges: BTreeMap<_, Vec<_>> = block
                    .exceptional_edges
                    .iter()
                    .filter(|edge| edge.site.fragment == fragment_index)
                    .fold(BTreeMap::new(), |mut edges, edge| {
                        edges.entry(edge.site.event).or_default().push(*edge);
                        edges
                    });
                for routes in exceptional_edges.values_mut() {
                    routes.sort_by_key(|edge| edge.priority);
                }
                let checkpoint = match &transaction_checkpoint {
                    Some((region, checkpoint))
                        if fragment.transaction_region.is_some()
                            && *region == fragment.transaction_region =>
                    {
                        checkpoint.clone()
                    }
                    _ => state.clone(),
                };
                let commits = fragment
                    .nodes_with_ids()
                    .filter_map(|(event, node)| {
                        matches!(node, crate::ir::Node::Commit).then_some(event)
                    })
                    .collect();
                let mut hooks = StateHooks {
                    block: id,
                    fragment: fragment_index,
                    rtl: fragment,
                    file: &arch.register_file,
                    tracked: &register_set,
                    state: &mut state,
                    checkpoint,
                    transaction: fragment.transaction,
                    commits,
                    from: &handle,
                    blocks: &blocks,
                    entries: &mut entries,
                    exceptional_edges: &exceptional_edges,
                    memory_states: &memory_states,
                };
                let replayed = fragment
                    .replay_with_register_hooks(
                        sink,
                        &mut hooks,
                        true,
                        fragment
                            .instruction_execution_group()
                            .and_then(|group| instruction_choices.get(&group.id()))
                            .map(Vec::as_slice)
                            .unwrap_or(&[]),
                    )
                    .map_err(|error| match error {
                        RegisterReplayError::Replay(source) => RegisterSsaReplayError::Fragment {
                            block: id,
                            fragment: fragment_index,
                            source,
                        },
                        RegisterReplayError::Hook(error) => error,
                    })?;
                transaction_checkpoint =
                    Some((fragment.transaction_region, hooks.checkpoint.clone()));
                drop(hooks);
                fragments.push(replayed);
            }

            let terminator = match map_terminator(
                &block.terminator,
                id,
                &state,
                &fragments,
                &blocks,
                &mut entries,
                &registers,
                &resolved_call_summaries,
                sink,
            ) {
                Ok(terminator) => terminator,
                Err(error) => {
                    sink.set_semantic_site(None);
                    sink.set_terminal_semantic_site(None);
                    return Err(error);
                }
            };
            let emitted = sink
                .emit_ssa_terminator(terminator)
                .map_err(RegisterSsaReplayError::Sink);
            sink.set_semantic_site(None);
            sink.set_terminal_semantic_site(None);
            emitted?;
        }
        sink.finish_function().map_err(RegisterSsaReplayError::Sink)
    }
}

struct StateHooks<'a, S: RegisterSsaReplaySink> {
    block: BlockId,
    fragment: usize,
    rtl: &'a crate::ir::Fragment,
    file: &'a RegisterFile,
    tracked: &'a BTreeSet<ParentReg>,
    state: &'a mut BTreeMap<ParentReg, S::Value>,
    checkpoint: BTreeMap<ParentReg, S::Value>,
    transaction: architectura_core::TransactionModel,
    commits: BTreeSet<crate::ir::EventId>,
    from: &'a S::Block,
    blocks: &'a BTreeMap<BlockId, S::Block>,
    entries: &'a mut BlockEntries<S::Value>,
    exceptional_edges: &'a BTreeMap<crate::ir::EventId, Vec<crate::ir::ExceptionalEdge>>,
    memory_states: &'a BTreeMap<crate::ir::ExceptionalSite, crate::ir::ExceptionalMemoryState>,
}

impl<S: RegisterSsaReplaySink> RegisterReplayHooks<S> for StateHooks<'_, S> {
    type Error = RegisterSsaReplayError<S::Error>;

    fn before_event(
        &mut self,
        emitter: &mut S,
        event: crate::ir::EventId,
    ) -> Result<(), Self::Error> {
        if self.commits.contains(&event) {
            self.checkpoint.clone_from(self.state);
        }
        let Some(edges) = self.exceptional_edges.get(&event) else {
            return Ok(());
        };
        let visible = match self.transaction {
            architectura_core::TransactionModel::Restartable
            | architectura_core::TransactionModel::PermittedMemorySubset
            | architectura_core::TransactionModel::Aarch64StructuredStore => &self.checkpoint,
            architectura_core::TransactionModel::Progressive => &*self.state,
        };
        let mut fault_state = None;
        if let Some(destinations) = self
            .rtl
            .node_index(event)
            .and_then(|index| self.rtl.nodes[index].aarch64_load_fault_destinations())
        {
            let mut state = visible.clone();
            let site = self.event_site(event);
            for register in destinations.registers() {
                let parent = register_view(register, self.file).parent;
                let unknown = emitter
                    .fresh_unknown(UnknownReason::PreciseLoadFault { site }, parent)
                    .map_err(RegisterSsaReplayError::Sink)?;
                state.insert(parent, unknown);
            }
            fault_state = Some(state);
        }
        let visible = fault_state.as_ref().unwrap_or(visible);
        for edge in edges {
            let to = block_handle(self.blocks, edge.target)?;
            let arguments = self.entries.edge_arguments(edge.target, visible)?;
            emitter
                .emit_unwind_edge(
                    self.from,
                    &to,
                    *edge,
                    &self.memory_states[&edge.site],
                    arguments,
                )
                .map_err(RegisterSsaReplayError::Sink)?;
        }
        Ok(())
    }

    fn read_reg(
        &mut self,
        emitter: &mut S,
        node: usize,
        reg: RegisterDesc,
    ) -> Result<S::Value, Self::Error> {
        let site = self.node_site(node);
        let view = register_view(reg, self.file);
        let parent =
            self.state
                .get(&view.parent)
                .cloned()
                .ok_or(RegisterSsaReplayError::MissingParent {
                    site: RegisterAccessSite::Read(site),
                    parent: view.parent,
                })?;
        extract_slice(emitter, parent, view, RegisterAccessSite::Read(site), reg)
    }

    fn write_reg(
        &mut self,
        emitter: &mut S,
        event: EventId,
        reg: RegisterDesc,
        value: S::Value,
        value_bits: u16,
        policy: architectura_core::RegisterWritePolicy,
    ) -> Result<(), Self::Error> {
        let site = self.event_site(event);
        let view = register_write_view(reg, self.file, policy);
        let prior = self.state.get(&view.parent).cloned();
        let prior = match (view.write, prior) {
            (WriteKind::Merge, None) => {
                return Err(RegisterSsaReplayError::MissingParent {
                    site: RegisterAccessSite::Effect(site),
                    parent: view.parent,
                });
            }
            (_, Some(prior)) => prior,
            // A full definition does not inspect the prior parent. The value is
            // used only to satisfy the shared helper's argument.
            (_, None) => value.clone(),
        };
        let value = write_parent(
            emitter,
            prior,
            value,
            value_bits,
            view,
            RegisterAccessSite::Effect(site),
            reg,
        )?;
        self.state.insert(view.parent, value);
        Ok(())
    }

    fn preserves_guarded_register_writes(&self, _emitter: &S) -> bool {
        true
    }

    fn write_reg_cond(
        &mut self,
        emitter: &mut S,
        event: EventId,
        reg: RegisterDesc,
        value: S::Value,
        value_bits: u16,
        cond: S::Value,
        policy: architectura_core::RegisterWritePolicy,
    ) -> Result<(), Self::Error> {
        let site = self.event_site(event);
        let view = register_write_view(reg, self.file, policy);
        let prior =
            self.state
                .get(&view.parent)
                .cloned()
                .ok_or(RegisterSsaReplayError::MissingParent {
                    site: RegisterAccessSite::Effect(site),
                    parent: view.parent,
                })?;
        let written = write_parent(
            emitter,
            prior.clone(),
            value,
            value_bits,
            view,
            RegisterAccessSite::Effect(site),
            reg,
        )?;
        let selected = emitter.select(cond, written, prior);
        self.state.insert(view.parent, selected);
        Ok(())
    }

    fn intrinsic_clobber(
        &mut self,
        emitter: &mut S,
        event: EventId,
        index: usize,
        target: architectura_core::OpaqueRegisterTarget,
    ) -> Result<(), Self::Error> {
        let site = self.event_site(event);
        let parents: BTreeSet<_> = match target {
            architectura_core::OpaqueRegisterTarget::Slice(register)
            | architectura_core::OpaqueRegisterTarget::Flag(register) => {
                clobbered_parents(register.id, self.tracked, self.file)
                    .into_iter()
                    .collect()
            }
            architectura_core::OpaqueRegisterTarget::Storage(register) => {
                clobbered_parents(register, self.tracked, self.file)
                    .into_iter()
                    .collect()
            }
            architectura_core::OpaqueRegisterTarget::AllFlags => self
                .tracked
                .iter()
                .copied()
                .filter(|parent| parent.id.role == architectura_core::RegisterRole::Flag)
                .collect(),
            architectura_core::OpaqueRegisterTarget::AllRegisters
            | architectura_core::OpaqueRegisterTarget::AllArchitecturalState => {
                self.tracked.clone()
            }
            _ => self.tracked.clone(),
        };
        for parent in parents {
            let value = emitter
                .fresh_unknown(UnknownReason::IntrinsicClobber { site, index }, parent)
                .map_err(RegisterSsaReplayError::Sink)?;
            self.state.insert(parent, value);
        }
        Ok(())
    }

    fn supports_dynamic_fp_control(&self, emitter: &S) -> bool {
        emitter.supports_dynamic_fp_control()
    }

    fn dynamic_fp_binop_status(
        &mut self,
        emitter: &mut S,
        mut request: DynamicFpBinOpRequest<S::Value>,
    ) -> Result<(S::Value, S::Value), Self::Error> {
        if request.control.is_none() {
            request.control = self.resolve_dynamic_fp_control(request.round_source);
        }
        emitter
            .emit_dynamic_fp_binop_status(request)
            .map_err(RegisterSsaReplayError::Sink)
    }

    fn dynamic_fp_unary(
        &mut self,
        emitter: &mut S,
        mut request: DynamicFpUnaryRequest<S::Value>,
    ) -> Result<DynamicFpOptionalStatus<S::Value>, Self::Error> {
        if request.control.is_none() {
            request.control = self.resolve_dynamic_fp_control(request.round_source);
        }
        emitter
            .emit_dynamic_fp_unary(request)
            .map_err(RegisterSsaReplayError::Sink)
    }

    fn dynamic_fp_fma(
        &mut self,
        emitter: &mut S,
        mut request: DynamicFpFmaRequest<S::Value>,
    ) -> Result<DynamicFpOptionalStatus<S::Value>, Self::Error> {
        if request.control.is_none() {
            request.control = self.resolve_dynamic_fp_control(request.round_source);
        }
        emitter
            .emit_dynamic_fp_fma(request)
            .map_err(RegisterSsaReplayError::Sink)
    }
}

impl<S: RegisterSsaReplaySink> StateHooks<'_, S> {
    fn resolve_dynamic_fp_control(
        &self,
        round_source: Option<architectura_core::vm::RoundSrc>,
    ) -> Option<(S::Value, u16)> {
        let id = match round_source {
            Some(
                architectura_core::vm::RoundSrc::ControlReg(id)
                | architectura_core::vm::RoundSrc::EmbeddedWithControlReg(id),
            ) => id,
            _ => return None,
        };
        let parent = clobber_parent(id, self.file);
        self.state
            .get(&parent)
            .cloned()
            .map(|value| (value, parent.bits))
    }
    fn node_site(&self, node: usize) -> NodeSite {
        NodeSite {
            block: self.block,
            fragment: self.fragment,
            node,
        }
    }

    fn event_site(&self, event: EventId) -> EventSite {
        EventSite {
            block: self.block,
            fragment: self.fragment,
            event,
        }
    }
}

fn extract_slice<S: RegisterSsaReplaySink>(
    emitter: &mut S,
    mut value: S::Value,
    view: crate::ir::RegisterView,
    site: RegisterAccessSite,
    reg: RegisterDesc,
) -> Result<S::Value, RegisterSsaReplayError<S::Error>> {
    if view.offset.saturating_add(view.bits) > view.parent.bits {
        return Err(RegisterSsaReplayError::UnsupportedRegisterSlice {
            site,
            reg,
            parent: view.parent,
        });
    }
    if view.offset != 0 {
        let shift = emitter.imm(view.offset as u64, view.parent.bits);
        value = emitter.binop(BinOp::LShr, value, shift, view.parent.bits);
    }
    if view.bits < view.parent.bits {
        value = emitter.trunc(value, view.bits);
    }
    Ok(value)
}

fn write_parent<S: RegisterSsaReplaySink>(
    emitter: &mut S,
    prior: S::Value,
    value: S::Value,
    value_bits: u16,
    view: crate::ir::RegisterView,
    site: RegisterAccessSite,
    reg: RegisterDesc,
) -> Result<S::Value, RegisterSsaReplayError<S::Error>> {
    match view.write {
        WriteKind::Replace | WriteKind::Exact => {
            Ok(fit_unsigned(emitter, value, value_bits, view.parent.bits))
        }
        WriteKind::ZeroExtend => {
            let field = fit_unsigned(emitter, value, value_bits, view.bits);
            Ok(emitter.zext(field, view.parent.bits))
        }
        WriteKind::Merge if view.offset.saturating_add(view.bits) <= view.parent.bits => {
            let field = fit_unsigned(emitter, value, value_bits, view.bits);
            let field = fit_unsigned(emitter, field, view.bits, view.parent.bits);
            let inserted = if view.offset == 0 {
                field
            } else {
                let shift = emitter.imm(view.offset as u64, view.parent.bits);
                emitter.binop(BinOp::Shl, field, shift, view.parent.bits)
            };
            let keep_limbs = wide_keep_mask(view.parent.bits, view.offset, view.bits);
            let keep = emitter.imm_wide(&keep_limbs, view.parent.bits);
            let retained = emitter.binop(BinOp::And, prior, keep, view.parent.bits);
            Ok(emitter.binop(BinOp::Or, retained, inserted, view.parent.bits))
        }
        WriteKind::Merge => Err(RegisterSsaReplayError::UnsupportedRegisterSlice {
            site,
            reg,
            parent: view.parent,
        }),
    }
}

fn fit_unsigned<S: IrEmitter>(
    emitter: &mut S,
    value: S::Value,
    from_bits: u16,
    to_bits: u16,
) -> S::Value {
    match from_bits.cmp(&to_bits) {
        std::cmp::Ordering::Less => emitter.zext(value, to_bits),
        std::cmp::Ordering::Greater => emitter.trunc(value, to_bits),
        std::cmp::Ordering::Equal => value,
    }
}

fn dynamic_fp_control_reg(node: &Node) -> Option<architectura_core::RegisterId> {
    let round_source = match node {
        Node::FpBinOpStatus {
            round: architectura_core::RoundMode::Dynamic,
            round_source,
            ..
        }
        | Node::FpFma {
            round: architectura_core::RoundMode::Dynamic,
            round_source,
            ..
        }
        | Node::FpFmaStatus {
            round: architectura_core::RoundMode::Dynamic,
            round_source,
            ..
        } => *round_source,
        Node::FpUnary {
            kind,
            round,
            round_source,
            ..
        } if round.unwrap_or(match kind {
            crate::ir::FpUnaryKind::Unary(architectura_core::FpUnOp::Round(mode)) => *mode,
            _ => architectura_core::RoundMode::Dynamic,
        }) == architectura_core::RoundMode::Dynamic =>
        {
            *round_source
        }
        _ => None,
    };
    match round_source {
        Some(
            architectura_core::vm::RoundSrc::ControlReg(id)
            | architectura_core::vm::RoundSrc::EmbeddedWithControlReg(id),
        ) => Some(id),
        _ => None,
    }
}

fn collect_registers(
    function: &Function,
    file: &RegisterFile,
    include_dynamic_fp_control: bool,
) -> Vec<ParentReg> {
    let mut registers = BTreeSet::new();
    let mut named = BTreeSet::new();
    let mut aggregate = false;
    for block in function.blocks.values() {
        for fragment in &block.fragments {
            for node in &fragment.nodes {
                match node {
                    Node::ReadReg { reg, .. }
                    | Node::WriteReg { reg, .. }
                    | Node::WriteRegCond { reg, .. } => {
                        registers.insert(register_view(*reg, file).parent);
                    }
                    Node::Intrinsic { descriptor, .. }
                    | Node::IntrinsicMulti { descriptor, .. } => {
                        named.extend(descriptor.explicit_register_clobbers());
                        named.extend(descriptor.explicitly_read_registers());
                        aggregate |= descriptor.clobbers_all_registers()
                            || descriptor.clobbers_all_flags()
                            || descriptor.clobbers_all_architectural_state();
                    }
                    _ => {}
                }
                if include_dynamic_fp_control && let Some(id) = dynamic_fp_control_reg(node) {
                    named.insert(id);
                }
            }
        }
    }
    registers.extend(named.into_iter().map(|id| clobber_parent(id, file)));
    if aggregate {
        registers.extend(crate::ir::register::manifest_parent_registers(file));
    }
    registers.into_iter().collect()
}

fn register_live_ins(
    function: &Function,
    file: &RegisterFile,
    universe: &BTreeSet<ParentReg>,
    call_summaries: &BTreeMap<BlockId, CallSummary>,
    include_dynamic_fp_control: bool,
) -> BTreeMap<BlockId, BTreeSet<ParentReg>> {
    let mut live_in: BTreeMap<_, _> = function
        .blocks
        .keys()
        .map(|&id| (id, BTreeSet::new()))
        .collect();
    loop {
        let mut changed = false;
        for (&id, block) in function.blocks.iter().rev() {
            let mut live = BTreeSet::new();
            for successor in normal_state_successors(&block.terminator) {
                live.extend(live_in[&successor].iter().copied());
            }
            if let Some(summary) = call_summaries.get(&id) {
                live.extend(summary.inputs.iter().copied());
                if summary.returns
                    && let Terminator::Call {
                        continuation: Some(continuation),
                        ..
                    } = &block.terminator
                {
                    match continuation {
                        CfgTarget::Block { block: to, .. } => live.extend(
                            live_in[to]
                                .iter()
                                .filter(|reg| !summary.outputs.contains(reg))
                                .copied(),
                        ),
                        CfgTarget::Direct { .. } | CfgTarget::Indirect { .. } => live.extend(
                            universe
                                .iter()
                                .filter(|reg| !summary.outputs.contains(reg))
                                .copied(),
                        ),
                    }
                }
            } else if terminator_exports_full_state(&block.terminator) {
                live.extend(universe.iter().copied());
            }
            for (fragment_index, fragment) in block.fragments.iter().enumerate().rev() {
                let mut rollback_live = BTreeSet::new();
                for edge in block.exceptional_edges.iter().filter(|edge| {
                    edge.site.fragment == fragment_index
                        && edge.site.event == crate::ir::EventId::TERMINAL
                }) {
                    match fragment.transaction {
                        architectura_core::TransactionModel::Restartable
                        | architectura_core::TransactionModel::PermittedMemorySubset
                        | architectura_core::TransactionModel::Aarch64StructuredStore => {
                            rollback_live.extend(live_in[&edge.target].iter().copied());
                        }
                        architectura_core::TransactionModel::Progressive => {
                            live.extend(live_in[&edge.target].iter().copied());
                        }
                    }
                }
                for (node_index, node) in fragment.nodes.iter().enumerate().rev() {
                    if matches!(node, Node::Commit) {
                        live.extend(rollback_live.iter().copied());
                        rollback_live.clear();
                    }
                    match node {
                        Node::ReadReg { reg, .. } => {
                            live.insert(register_view(*reg, file).parent);
                        }
                        Node::WriteRegCond { reg, .. } => {
                            live.insert(register_view(*reg, file).parent);
                        }
                        Node::WriteReg { reg, policy, .. } => {
                            let view = register_write_view(*reg, file, *policy);
                            live.remove(&view.parent);
                            if matches!(view.write, WriteKind::Merge) {
                                live.insert(view.parent);
                            }
                        }
                        Node::Intrinsic { descriptor, .. }
                        | Node::IntrinsicMulti { descriptor, .. } => {
                            for id in descriptor.explicit_register_clobbers() {
                                for parent in clobbered_parents(id, universe, file) {
                                    live.remove(&parent);
                                }
                            }
                            if descriptor.clobbers_all_architectural_state()
                                || descriptor.clobbers_all_registers()
                            {
                                live.clear();
                            } else if descriptor.clobbers_all_flags() {
                                live.retain(|parent| {
                                    parent.id.role != architectura_core::RegisterRole::Flag
                                });
                            }
                            for id in descriptor.explicitly_read_registers() {
                                live.extend(clobbered_parents(id, universe, file));
                            }
                        }
                        _ => {}
                    }
                    if include_dynamic_fp_control && let Some(id) = dynamic_fp_control_reg(node) {
                        live.insert(clobber_parent(id, file));
                    }
                    let stable_node = fragment.node_id(node_index).expect("validated fragment");
                    for edge in block.exceptional_edges.iter().filter(|edge| {
                        edge.site.fragment == fragment_index && edge.site.event == stable_node
                    }) {
                        match fragment.transaction {
                            architectura_core::TransactionModel::Restartable
                            | architectura_core::TransactionModel::PermittedMemorySubset
                            | architectura_core::TransactionModel::Aarch64StructuredStore => {
                                rollback_live.extend(live_in[&edge.target].iter().copied());
                            }
                            architectura_core::TransactionModel::Progressive => {
                                live.extend(live_in[&edge.target].iter().copied());
                            }
                        }
                    }
                }
                live.extend(rollback_live);
            }
            if live_in[&id] != live {
                live_in.insert(id, live);
                changed = true;
            }
        }
        if !changed {
            return live_in;
        }
    }
}

fn normal_state_successors(terminator: &Terminator) -> Vec<BlockId> {
    let mut out = match terminator {
        Terminator::Jump(target) => target.block().into_iter().collect(),
        Terminator::Branch {
            taken, fallthrough, ..
        } => taken
            .block()
            .into_iter()
            .chain(fallthrough.block())
            .collect(),
        Terminator::Switch { cases, default, .. } => cases
            .iter()
            .filter_map(|(_, target)| target.block())
            .chain(default.block())
            .collect(),
        Terminator::ConditionalTrap { fallthrough, .. } => {
            fallthrough.block().into_iter().collect()
        }
        // Calls deliberately reseed their continuation state. Exceptional-edge
        // liveness is injected at its exact node below.
        Terminator::Call { .. }
        | Terminator::Return { .. }
        | Terminator::Trap { .. }
        | Terminator::Stop { .. }
        | Terminator::Repeat { .. }
        | Terminator::Unreachable => Vec::new(),
    };
    out.sort_unstable();
    out.dedup();
    out
}

fn terminator_exports_full_state(terminator: &Terminator) -> bool {
    match terminator {
        Terminator::Jump(target) => target.is_external(),
        Terminator::Branch {
            taken, fallthrough, ..
        } => taken.is_external() || fallthrough.is_external(),
        Terminator::Switch { cases, default, .. } => {
            default.is_external() || cases.iter().any(|(_, target)| target.is_external())
        }
        Terminator::Return { .. }
        | Terminator::Trap { .. }
        | Terminator::ConditionalTrap { .. }
        | Terminator::Stop { .. } => true,
        Terminator::Call { .. } => false,
        Terminator::Repeat { .. } | Terminator::Unreachable => false,
    }
}

fn block_handle<B: Clone, E>(
    blocks: &BTreeMap<BlockId, B>,
    id: BlockId,
) -> Result<B, RegisterSsaReplayError<E>> {
    blocks
        .get(&id)
        .cloned()
        .ok_or(RegisterSsaReplayError::MissingBlock(id))
}

fn state_values<V: Clone>(
    state: &BTreeMap<ParentReg, V>,
    registers: &[ParentReg],
) -> RegisterState<V> {
    RegisterState {
        values: registers
            .iter()
            .map(|reg| RegisterValue {
                reg: *reg,
                value: state[reg].clone(),
            })
            .collect(),
    }
}

/// Entry state of every block: parameter values for parameterized blocks, or
/// the state carried by the sole incoming edge for single-edge blocks.
struct BlockEntries<V> {
    parameters: BTreeMap<BlockId, BTreeMap<ParentReg, V>>,
    live_in: BTreeMap<BlockId, BTreeSet<ParentReg>>,
    /// States recorded by the sole edge into a block without parameters,
    /// taken when that block is replayed.
    inherited: BTreeMap<BlockId, BTreeMap<ParentReg, V>>,
}

impl<V: Clone> BlockEntries<V> {
    fn edge_arguments<E>(
        &mut self,
        target: BlockId,
        state: &BTreeMap<ParentReg, V>,
    ) -> Result<EdgeArguments<V>, RegisterSsaReplayError<E>> {
        let Some(target_parameters) = self.parameters.get(&target) else {
            let live = self
                .live_in
                .get(&target)
                .ok_or(RegisterSsaReplayError::MissingBlock(target))?;
            let entry = live.iter().map(|reg| (*reg, state[reg].clone())).collect();
            self.inherited.insert(target, entry);
            return Ok(EdgeArguments {
                assignments: Vec::new(),
            });
        };
        Ok(EdgeArguments {
            assignments: target_parameters
                .iter()
                .map(|(reg, parameter)| EdgeAssignment {
                    reg: *reg,
                    parameter: parameter.clone(),
                    argument: state[reg].clone(),
                })
                .collect(),
        })
    }

    fn entry_state(&mut self, block: BlockId) -> BTreeMap<ParentReg, V> {
        match self.parameters.get(&block) {
            Some(parameters) => parameters.clone(),
            None => self
                .inherited
                .remove(&block)
                .expect("a single-edge block's predecessor replays and emits its edge first"),
        }
    }
}

/// Non-entry blocks entered by exactly one CFG edge whose source replays
/// earlier in `order`. That source dominates the block, so the block can take
/// the edge's state directly instead of declaring parameters. Every Branch
/// arm, Switch case, returning call continuation, and exceptional route is a
/// separate edge; a call continuation that the summary never returns to is not
/// an edge because replay never emits it.
fn single_edge_blocks(
    function: &Function,
    order: &[BlockId],
    call_summaries: &BTreeMap<BlockId, CallSummary>,
) -> BTreeSet<BlockId> {
    let position: BTreeMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(index, &block)| (block, index))
        .collect();
    // Target -> (edge count, source of the first edge).
    let mut incoming: BTreeMap<BlockId, (usize, BlockId)> = BTreeMap::new();
    let mut add = |from: BlockId, to: BlockId| {
        incoming
            .entry(to)
            .and_modify(|(count, _)| *count += 1)
            .or_insert((1, from));
    };
    for (&id, block) in &function.blocks {
        let mut edge = |target: &CfgTarget| {
            if let Some(to) = target.block() {
                add(id, to);
            }
        };
        match &block.terminator {
            Terminator::Jump(target)
            | Terminator::Repeat {
                continuation: target,
            } => edge(target),
            Terminator::Branch {
                taken, fallthrough, ..
            } => {
                edge(taken);
                edge(fallthrough);
            }
            Terminator::Switch { cases, default, .. } => {
                cases.iter().for_each(|(_, target)| edge(target));
                edge(default);
            }
            Terminator::Call {
                target,
                continuation,
            } => {
                edge(target);
                if call_summaries
                    .get(&id)
                    .is_none_or(|summary| summary.returns)
                {
                    continuation.iter().for_each(&mut edge);
                }
            }
            Terminator::ConditionalTrap { fallthrough, .. } => edge(fallthrough),
            Terminator::Return { .. }
            | Terminator::Trap { .. }
            | Terminator::Stop { .. }
            | Terminator::Unreachable => {}
        }
        for exceptional in &block.exceptional_edges {
            add(id, exceptional.target);
        }
    }
    incoming
        .into_iter()
        .filter(|&(to, (count, from))| {
            count == 1
                && to != function.entry
                && matches!(
                    (position.get(&from), position.get(&to)),
                    (Some(from), Some(to)) if from < to
                )
        })
        .map(|(to, _)| to)
        .collect()
}

fn map_value<V: Clone, E>(
    fragments: &[ReplayedFragment<V>],
    block: BlockId,
    reference: BlockValue,
) -> Result<V, RegisterSsaReplayError<E>> {
    let Some(fragment) = fragments.get(reference.fragment) else {
        return Err(RegisterSsaReplayError::ReferencedValue {
            block,
            reference,
            source: ReplayError::MissingValue(reference.value),
        });
    };
    fragment
        .value(reference.value)
        .map_err(|source| RegisterSsaReplayError::ReferencedValue {
            block,
            reference,
            source,
        })
}

#[allow(clippy::too_many_arguments)]
fn map_target<S: RegisterSsaReplaySink>(
    target: &CfgTarget,
    current: BlockId,
    state: &BTreeMap<ParentReg, S::Value>,
    fragments: &[ReplayedFragment<S::Value>],
    blocks: &BTreeMap<BlockId, S::Block>,
    entries: &mut BlockEntries<S::Value>,
    registers: &[ParentReg],
) -> SinkReplayResult<S, LoweredTarget<S>> {
    Ok(match target {
        CfgTarget::Block { block, context } => SsaTarget::Block {
            id: *block,
            block: block_handle(blocks, *block)?,
            arguments: entries.edge_arguments(*block, state)?,
            context: Some(context.clone()),
        },
        CfgTarget::Direct { va, context } => SsaTarget::Direct {
            va: *va,
            context: context.clone(),
            state: state_values(state, registers),
        },
        CfgTarget::Indirect {
            value: Some(reference),
            context,
        } => SsaTarget::Indirect {
            value: map_value(fragments, current, *reference)?,
            context: context.clone(),
            state: state_values(state, registers),
        },
        CfgTarget::Indirect { value: None, .. } => {
            return Err(RegisterSsaReplayError::UnresolvedControl(current));
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn map_terminator<S: RegisterSsaReplaySink>(
    terminator: &Terminator,
    current: BlockId,
    state: &BTreeMap<ParentReg, S::Value>,
    fragments: &[ReplayedFragment<S::Value>],
    blocks: &BTreeMap<BlockId, S::Block>,
    entries: &mut BlockEntries<S::Value>,
    registers: &[ParentReg],
    call_summaries: &BTreeMap<BlockId, CallSummary>,
    sink: &mut S,
) -> SinkReplayResult<S, LoweredTerminator<S>> {
    let target = |target: &CfgTarget, state, entries: &mut BlockEntries<S::Value>| {
        map_target::<S>(
            target, current, state, fragments, blocks, entries, registers,
        )
    };
    Ok(match terminator {
        Terminator::Jump(to) => SsaTerminator::Jump(target(to, state, entries)?),
        Terminator::Branch {
            condition,
            taken,
            fallthrough,
        } => SsaTerminator::Branch {
            condition: map_value(
                fragments,
                current,
                condition.ok_or(RegisterSsaReplayError::UnresolvedControl(current))?,
            )?,
            taken: target(taken, state, entries)?,
            fallthrough: target(fallthrough, state, entries)?,
        },
        Terminator::Switch {
            selector,
            cases,
            default,
        } => SsaTerminator::Switch {
            selector: map_value(
                fragments,
                current,
                selector.ok_or(RegisterSsaReplayError::UnresolvedControl(current))?,
            )?,
            cases: cases
                .iter()
                .map(|(case, to)| Ok((case.clone(), target(to, state, entries)?)))
                .collect::<Result<_, RegisterSsaReplayError<S::Error>>>()?,
            default: target(default, state, entries)?,
        },
        Terminator::Call {
            target: callee,
            continuation,
        } => {
            let summary = call_summaries[&current].clone();
            let input_registers: Vec<_> = summary.inputs.iter().copied().collect();
            let callee = map_target::<S>(
                callee,
                current,
                state,
                fragments,
                blocks,
                entries,
                &input_registers,
            )?;
            let continuation = if summary.returns {
                if let Some(continuation) = continuation {
                    let mut returned = state.clone();
                    for &reg in &summary.outputs {
                        let value = sink
                            .fresh_unknown(UnknownReason::CallReturn { from: current }, reg)
                            .map_err(RegisterSsaReplayError::Sink)?;
                        returned.insert(reg, value);
                    }
                    Some(target(continuation, &returned, entries)?)
                } else {
                    None
                }
            } else {
                None
            };
            SsaTerminator::Call {
                target: callee,
                continuation,
                summary,
            }
        }
        Terminator::Return { target: value } => SsaTerminator::Return {
            target: value
                .map(|reference| map_value(fragments, current, reference))
                .transpose()?,
            state: state_values(state, registers),
        },
        Terminator::Trap { trap } => SsaTerminator::Trap {
            trap: *trap,
            state: state_values(state, registers),
        },
        Terminator::ConditionalTrap {
            condition,
            trap,
            fallthrough,
        } => SsaTerminator::ConditionalTrap {
            condition: map_value(fragments, current, *condition)?,
            trap: *trap,
            fallthrough: target(fallthrough, state, entries)?,
            trap_state: state_values(state, registers),
        },
        Terminator::Stop { reason } => SsaTerminator::Stop {
            reason: *reason,
            state: state_values(state, registers),
        },
        Terminator::Repeat { .. } => {
            return Err(RegisterSsaReplayError::UnsupportedRepeat(current));
        }
        Terminator::Unreachable => SsaTerminator::Unreachable,
    })
}

fn mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn wide_keep_mask(parent_bits: u16, offset: u16, field_bits: u16) -> Vec<u64> {
    let limb_count = usize::from(parent_bits).div_ceil(64);
    let mut limbs = vec![u64::MAX; limb_count];
    if let Some(last) = limbs.last_mut() {
        *last &= mask(parent_bits % 64);
        if parent_bits.is_multiple_of(64) {
            *last = u64::MAX;
        }
    }
    for bit in offset..offset.saturating_add(field_bits).min(parent_bits) {
        limbs[usize::from(bit / 64)] &= !(1u64 << (bit % 64));
    }
    limbs
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use std::convert::Infallible;

    use architectura_core::{
        AnnulRule, AtomicOp, ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceScope, ChoiceTemplate,
        CmpOp, ControlEffect, FaultKind, FenceRequest, MemoryEventContract, RegisterDesc,
        RegisterId, ResourceLimits, SemanticPathElement, SemanticProgramIdentity,
        SemanticProgramRevision, SemanticSite, SemanticSiteRef, Target, UnOp,
    };

    use super::*;
    use crate::ir::{test_cfg_block, test_cfg_direct, BasicBlock, BlockValue, RtlEmitter, ValueId};

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum TestValue {
        Entry(ParentReg),
        Param(BlockId, ParentReg),
        Imm(u64, u16),
        Unknown(UnknownReason, ParentReg),
        Op(u32),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TestBlock {
        Prologue,
        Block(BlockId),
    }

    #[test]
    fn guarded_zero_extension_selects_the_prior_parent_in_virtual_ssa_state() {
        let reg = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 32);
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(7, 32);
        let predicate = emitter.imm(0, 1);
        emitter.write_reg_cond_with_policy(
            reg,
            value,
            predicate,
            architectura_core::RegisterWritePolicy::ZeroUpper,
        );
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let mut sink = SsaRecorder::default();
        assert!(!sink.preserves_guarded_register_writes());
        function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .unwrap();
        assert!(sink.writes.is_empty());
        assert_eq!(sink.selects.len(), 1);
        assert_eq!(sink.selects[0].0, TestValue::Imm(0, 1));
        assert_eq!(
            sink.selects[0].2,
            TestValue::Param(
                BlockId(0),
                ParentReg {
                    id: reg.id,
                    bits: 64
                }
            )
        );
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Event {
        Create(TestBlock),
        Bundle(crate::ir::OrderedBundleId),
        Declare(BlockId),
        Position(TestBlock),
        Finish,
    }

    #[derive(Default)]
    struct SsaRecorder {
        next: u32,
        preflights: usize,
        current: Option<TestBlock>,
        events: Vec<Event>,
        reads: Vec<RegisterDesc>,
        writes: Vec<RegisterDesc>,
        binops: Vec<BinOp>,
        selects: Vec<(TestValue, TestValue, TestValue)>,
        terminators: Vec<(TestBlock, SsaTerminator<TestBlock, TestValue>)>,
        unwinds: Vec<(TestBlock, TestBlock, EdgeArguments<TestValue>)>,
        unwind_memory: Vec<crate::ir::ExceptionalMemoryState>,
        bundles: Vec<crate::ir::OrderedBundle>,
        origin_declarations: Vec<(TestBlock, usize, BTreeMap<EventId, crate::ir::OriginId>)>,
        dynamic_fp_control: bool,
        dynamic_fp_binops: Vec<DynamicFpBinOpRequest<TestValue>>,
        dynamic_fp_unaries: Vec<DynamicFpUnaryRequest<TestValue>>,
        dynamic_fp_fmas: Vec<DynamicFpFmaRequest<TestValue>>,
        origin_kinds: Vec<Vec<crate::ir::OriginNodeKind>>,
        active_site_changes: Vec<Option<SemanticSite>>,
        current_terminal_site: Option<SemanticSite>,
        terminator_semantic_sites: Vec<Option<SemanticSite>>,
        inherit_single_edge_state: bool,
        declared: BTreeMap<BlockId, Vec<ParentReg>>,
    }

    impl SsaRecorder {
        fn op(&mut self) -> TestValue {
            let value = TestValue::Op(self.next);
            self.next += 1;
            value
        }
    }

    impl IrEmitter for SsaRecorder {
        type Value = TestValue;

        fn set_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
            self.active_site_changes
                .push(site.map(SemanticSiteRef::to_owned));
        }

        fn set_terminal_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
            self.current_terminal_site = site.map(SemanticSiteRef::to_owned);
        }

        fn temp(&mut self, _bits: u16) -> Self::Value {
            self.op()
        }

        fn choice(&mut self, _request: architectura_core::ChoiceRequest) -> Self::Value {
            self.op()
        }

        fn imm(&mut self, value: u64, bits: u16) -> Self::Value {
            TestValue::Imm(value, bits)
        }

        fn reg(&mut self, reg: RegisterDesc) -> Self::Value {
            self.reads.push(reg);
            TestValue::Entry(ParentReg {
                id: reg.id,
                bits: reg.bits,
            })
        }

        fn binop(
            &mut self,
            op: BinOp,
            _a: Self::Value,
            _b: Self::Value,
            _bits: u16,
        ) -> Self::Value {
            self.binops.push(op);
            self.op()
        }

        fn unop(&mut self, _op: UnOp, _a: Self::Value, _bits: u16) -> Self::Value {
            self.op()
        }

        fn compare(&mut self, _op: CmpOp, _a: Self::Value, _b: Self::Value) -> Self::Value {
            self.op()
        }

        fn zext(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.op()
        }

        fn sext(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.op()
        }

        fn trunc(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.op()
        }

        fn load(
            &mut self,
            _addr: Self::Value,
            _request: architectura_core::MemoryAccessRequest,
        ) -> Self::Value {
            self.op()
        }

        fn store(
            &mut self,
            _addr: Self::Value,
            _value: Self::Value,
            _request: architectura_core::MemoryAccessRequest,
        ) {
        }

        fn write_reg(&mut self, reg: RegisterDesc, _value: Self::Value) {
            self.writes.push(reg);
        }

        fn select(
            &mut self,
            cond: Self::Value,
            if_true: Self::Value,
            if_false: Self::Value,
        ) -> Self::Value {
            self.selects.push((cond, if_true, if_false));
            self.op()
        }

        fn opaque_intrinsic(
            &mut self,
            descriptor: architectura_core::OpaqueIntrinsic,
            args: &[Self::Value],
        ) -> smallvec::SmallVec<[Self::Value; 4]> {
            descriptor.validate(args.len()).unwrap();
            descriptor.outputs.iter().map(|_| self.op()).collect()
        }

        fn intrinsic(&mut self, _name: &str, _args: &[Self::Value], _clobbers: &[RegisterId]) {}

        fn volatile_intrinsic(
            &mut self,
            _name: &str,
            _args: &[Self::Value],
            _clobbers: &[RegisterId],
        ) {
        }

        fn intrinsic_value(
            &mut self,
            _name: &str,
            _args: &[Self::Value],
            _bits: u16,
        ) -> Self::Value {
            self.op()
        }

        fn fault(&mut self, _kind: FaultKind) {}

        fn atomic_rmw(
            &mut self,
            _op: AtomicOp,
            _addr: Self::Value,
            _value: Self::Value,
            _event: MemoryEventContract<Self::Value>,
        ) -> Self::Value {
            self.op()
        }

        fn fence(&mut self, _request: FenceRequest) {}
    }

    impl RegisterSsaReplaySink for SsaRecorder {
        type Block = TestBlock;
        type Error = Infallible;

        fn single_edge_state_inheritance(&self) -> bool {
            self.inherit_single_edge_state
        }

        fn supports_dynamic_fp_control(&self) -> bool {
            self.dynamic_fp_control
        }

        fn emit_dynamic_fp_binop_status(
            &mut self,
            request: DynamicFpBinOpRequest<Self::Value>,
        ) -> Result<(Self::Value, Self::Value), Self::Error> {
            self.dynamic_fp_binops.push(request);
            Ok((self.op(), self.op()))
        }

        fn emit_dynamic_fp_unary(
            &mut self,
            request: DynamicFpUnaryRequest<Self::Value>,
        ) -> Result<DynamicFpOptionalStatus<Self::Value>, Self::Error> {
            let status = request.with_status.then(|| self.op());
            self.dynamic_fp_unaries.push(request);
            Ok((self.op(), status))
        }

        fn emit_dynamic_fp_fma(
            &mut self,
            request: DynamicFpFmaRequest<Self::Value>,
        ) -> Result<DynamicFpOptionalStatus<Self::Value>, Self::Error> {
            let status = request.with_status.then(|| self.op());
            self.dynamic_fp_fmas.push(request);
            Ok((self.op(), status))
        }

        fn replay_capabilities(&self) -> crate::ir::ReplayCapabilities {
            crate::ir::ReplayCapabilities {
                context_cloned_blocks: true,
                exceptional_control: true,
                cross_fragment_transactions: true,
                progressive_exceptional_state: true,
                permitted_memory_subset_exceptional_state: true,
                unknown_nonfaulting_memory_exceptional_state: false,
                unknown_register_exceptional_state: false,
                canonical_prefix_progress: true,
                instruction_execution_choice_groups: false,
            }
        }

        fn preflight(
            &mut self,
            _function: &Function,
            _registers: &[ParentReg],
        ) -> Result<(), Self::Error> {
            self.preflights += 1;
            Ok(())
        }

        fn create_prologue(
            &mut self,
            _entry: BlockId,
            _entry_address: u64,
        ) -> Result<Self::Block, Self::Error> {
            self.events.push(Event::Create(TestBlock::Prologue));
            Ok(TestBlock::Prologue)
        }

        fn create_block(
            &mut self,
            id: BlockId,
            _start_address: u64,
        ) -> Result<Self::Block, Self::Error> {
            let block = TestBlock::Block(id);
            self.events.push(Event::Create(block));
            Ok(block)
        }

        fn declare_ordered_bundle(
            &mut self,
            bundle: &crate::ir::OrderedBundle,
        ) -> Result<(), Self::Error> {
            self.events.push(Event::Bundle(bundle.id));
            self.bundles.push(bundle.clone());
            Ok(())
        }

        fn declare_fragment_origins(
            &mut self,
            block: &Self::Block,
            fragment: usize,
            graph: &crate::ir::OriginGraph,
            events: &BTreeMap<EventId, crate::ir::OriginId>,
        ) -> Result<(), Self::Error> {
            self.origin_declarations
                .push((*block, fragment, events.clone()));
            self.origin_kinds.push(
                events
                    .values()
                    .map(|origin| graph.node(*origin).unwrap().kind.clone())
                    .collect(),
            );
            Ok(())
        }

        fn declare_block_parameters(
            &mut self,
            block: &Self::Block,
            registers: &[ParentReg],
        ) -> Result<Vec<Self::Value>, Self::Error> {
            let TestBlock::Block(id) = block else {
                unreachable!()
            };
            self.events.push(Event::Declare(*id));
            self.declared.insert(*id, registers.to_vec());
            Ok(registers
                .iter()
                .map(|reg| TestValue::Param(*id, *reg))
                .collect())
        }

        fn set_entry(&mut self, _prologue: &Self::Block) -> Result<(), Self::Error> {
            Ok(())
        }

        fn position_at_block(&mut self, block: &Self::Block) -> Result<(), Self::Error> {
            self.current = Some(*block);
            self.events.push(Event::Position(*block));
            Ok(())
        }

        fn fresh_unknown(
            &mut self,
            reason: UnknownReason,
            reg: ParentReg,
        ) -> Result<Self::Value, Self::Error> {
            Ok(TestValue::Unknown(reason, reg))
        }

        fn emit_unwind_edge(
            &mut self,
            from: &Self::Block,
            to: &Self::Block,
            _edge: crate::ir::ExceptionalEdge,
            memory: &crate::ir::ExceptionalMemoryState,
            arguments: EdgeArguments<Self::Value>,
        ) -> Result<(), Self::Error> {
            self.unwinds.push((*from, *to, arguments));
            self.unwind_memory.push(memory.clone());
            Ok(())
        }

        fn emit_ssa_terminator(
            &mut self,
            terminator: SsaTerminator<Self::Block, Self::Value>,
        ) -> Result<(), Self::Error> {
            self.terminator_semantic_sites
                .push(self.current_terminal_site.clone());
            self.terminators.push((self.current.unwrap(), terminator));
            Ok(())
        }

        fn finish_function(&mut self) -> Result<(), Self::Error> {
            self.events.push(Event::Finish);
            Ok(())
        }
    }

    fn x86_reg(cid: u32, bits: u16) -> RegisterDesc {
        RegisterDesc::physical(cid, crate::x86::regmap::ARCH, bits)
    }

    fn assignment(arguments: &EdgeArguments<TestValue>, cid: u32) -> &EdgeAssignment<TestValue> {
        arguments
            .assignments
            .iter()
            .find(|assignment| assignment.reg.id.cid == cid)
            .unwrap()
    }

    #[test]
    fn dynamic_unary_and_binary_rounding_is_rejected_before_any_ssa_sink_mutation() {
        for (binary, status) in [(false, false), (false, true), (true, true)] {
            let mut e = RtlEmitter::new();
            let input = e.imm(1, 64);
            let value = if binary {
                e.fp_binop_ex(
                    architectura_core::FpOp::Add,
                    input,
                    input,
                    64,
                    architectura_core::RoundMode::Dynamic,
                )
                .0
            } else if status {
                e.int_to_fp_ex_status(input, 64, true, architectura_core::RoundMode::Dynamic)
                    .0
            } else {
                e.int_to_fp(input, 64, true)
            };
            e.write_reg(x86_reg(0, 64), value);
            let mut block = BasicBlock::new(BlockId(0), 0x1000);
            block
                .fragments
                .push(e.finish_legacy(ControlEffect::FallThrough));
            block.terminator = Terminator::Return { target: None };
            let mut function = Function::new(BlockId(0));
            function.insert_block(block);
            function.mark_complete().unwrap();
            let mut sink = SsaRecorder::default();
            let error = function
                .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
                .unwrap_err();
            assert!(matches!(
                error,
                RegisterSsaReplayError::UnsupportedFpRounding { .. }
            ));
            assert_eq!(sink.preflights, 0);
            assert_eq!(sink.next, 0);
            assert!(sink.events.is_empty());
            assert!(sink.reads.is_empty());
            assert!(sink.writes.is_empty());
        }
    }

    fn ssa_replay_site(op: u32) -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "ir.ssa-replay-provenance",
                SemanticProgramRevision::new(1),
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

    #[test]
    fn register_ssa_replay_scopes_sites_and_clears_empty_blocks() {
        let action_site = ssa_replay_site(1);
        let terminal_site = ssa_replay_site(2);
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_site(Some(action_site.as_ref()));
        let left = emitter.imm(1, 8);
        let right = emitter.imm(2, 8);
        let _sum = emitter.binop(BinOp::Add, left, right, 8);
        emitter.set_semantic_site(None);
        emitter.set_terminal_semantic_site(Some(terminal_site.as_ref()));

        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Jump(test_cfg_block(BlockId(1)));
        let mut exit = BasicBlock::new(BlockId(1), 0x1001);
        exit.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(exit);
        function.mark_complete().unwrap();

        let mut sink = SsaRecorder::default();
        function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .unwrap();
        assert!(sink
            .active_site_changes
            .iter()
            .any(|site| site.as_ref() == Some(&action_site)));
        assert_eq!(
            sink.terminator_semantic_sites,
            vec![None, Some(terminal_site), None]
        );
        assert_eq!(sink.current_terminal_site, None);
        assert_eq!(sink.active_site_changes.last(), Some(&None));
    }

    #[test]
    fn a_late_dynamic_fma_fails_before_register_ssa_sink_preflight() {
        for status_output in [false, true] {
            for explicit_source in [false, true] {
                let mut first = RtlEmitter::new();
                let value = first.imm(42, 64);
                first.write_reg(
                    RegisterDesc::physical(0, crate::x86::regmap::ARCH, 64),
                    value,
                );
                let mut fma = RtlEmitter::new();
                let ctrl = RegisterDesc::new(
                    architectura_core::RegisterId::system(0x1f80, crate::x86::regmap::ARCH),
                    32,
                );
                fma.reg(ctrl);
                let a = fma.imm(0x3f80_0001, 32);
                let b = fma.imm(0x3f7f_fffe, 32);
                let c = fma.imm(0xbf80_0000, 32);
                if explicit_source {
                    fma.note_rounding_source(architectura_core::vm::RoundSrc::ControlReg(ctrl.id));
                }
                let value = if status_output {
                    let (value, status) =
                        fma.fp_fma_ex_status(a, b, c, 32, architectura_core::RoundMode::Dynamic);
                    fma.write_reg(
                        RegisterDesc::physical(2, crate::x86::regmap::ARCH, 32),
                        status,
                    );
                    value
                } else {
                    fma.fp_fma_ex(a, b, c, 32, architectura_core::RoundMode::Dynamic)
                };
                fma.write_reg(
                    RegisterDesc::physical(1, crate::x86::regmap::ARCH, 32),
                    value,
                );
                let mut block = BasicBlock::new(BlockId(0), 0x1000);
                block.fragments = vec![
                    first.finish_legacy(ControlEffect::FallThrough),
                    fma.finish_legacy(ControlEffect::FallThrough),
                ];
                block.terminator = Terminator::Return { target: None };
                let mut function = Function::new(BlockId(0));
                function.insert_block(block);
                function.mark_complete().unwrap();
                let mut sink = SsaRecorder::default();
                let error = function
                    .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
                    .unwrap_err();
                assert!(matches!(
                    error,
                    RegisterSsaReplayError::UnsupportedFmaRounding { fragment: 1, .. }
                ));
                assert_eq!(sink.preflights, 0);
                assert_eq!(sink.next, 0);
                assert!(sink.events.is_empty());
                assert!(sink.reads.is_empty());
                assert!(sink.writes.is_empty());
            }
        }
    }

    #[test]
    fn a_late_monitor_clear_fails_before_register_ssa_sink_preflight() {
        let mut first = RtlEmitter::new();
        let value = first.imm(42, 64);
        first.write_reg(
            RegisterDesc::physical(0, crate::x86::regmap::ARCH, 64),
            value,
        );
        let mut clear = RtlEmitter::new();
        clear.clear_reservation(architectura_core::ReservationId(0));
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments = vec![
            first.finish_legacy(ControlEffect::FallThrough),
            clear.finish_legacy(ControlEffect::FallThrough),
        ];
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let mut sink = SsaRecorder::default();
        let error = function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .unwrap_err();
        assert!(error.to_string().contains("reservation clear"));
        assert_eq!(sink.preflights, 0);
        assert_eq!(sink.next, 0);
        assert!(sink.events.is_empty());
        assert!(sink.reads.is_empty());
        assert!(sink.writes.is_empty());
    }

    #[test]
    fn a_late_guest_policy_fails_before_register_ssa_sink_preflight() {
        let mut first = RtlEmitter::new();
        let value = first.imm(42, 64);
        first.write_reg(
            RegisterDesc::physical(0, crate::x86::regmap::ARCH, 64),
            value,
        );
        let mut access = RtlEmitter::new();
        let address = access.imm(0x4000, 64);
        let mut request = architectura_core::MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            64,
            8,
            architectura_core::MemoryEndian::Little,
        );
        request.atomicity = architectura_core::Atomicity::GuestDefined {
            policy: architectura_core::GuestAtomicityPolicy::new(
                architectura_core::Architecture::ARM64,
                19,
            ),
            group: None,
        };
        access.load(address, request);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments = vec![
            first.finish_legacy(ControlEffect::FallThrough),
            access.finish_legacy(ControlEffect::FallThrough),
        ];
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let mut sink = SsaRecorder::default();
        assert!(function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .is_err());
        assert_eq!(sink.preflights, 0);
        assert!(sink.events.is_empty());
        assert!(sink.reads.is_empty());
        assert!(sink.writes.is_empty());
    }

    #[test]
    fn register_ssa_persistent_choice_environment_fails_before_sink_preflight() {
        let request = ChoiceTemplate::new(
            ChoiceKind::Environment,
            ChoiceScope::ExternallySupplied,
            Some(ChoiceKey::new(0x81)),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let mut emitter = RtlEmitter::new();
        let _dead = emitter.choice(request);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let mut sink = SsaRecorder::default();
        assert!(matches!(
            function.replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink),
            Err(RegisterSsaReplayError::PersistentChoiceBinding(
                ChoiceBindingError::MissingEnvironment {
                    scope: ChoiceScope::ExternallySupplied,
                    key,
                }
            )) if key == ChoiceKey::new(0x81)
        ));
        assert!(sink.events.is_empty());
        assert!(sink.reads.is_empty());
        assert_eq!(sink.next, 0);
        assert_eq!(sink.preflights, 0);
    }

    #[test]
    fn register_ssa_replay_declares_ordered_bundles_before_parameters_and_bodies() {
        let mut head_emitter = RtlEmitter::new();
        head_emitter.set_source_address(0x9000);
        let predicate = head_emitter.imm(1, 1);
        head_emitter.commit_effects();
        let head = head_emitter.finish_legacy(ControlEffect::Branch {
            cond: predicate,
            taken: Target::direct(0xa000),
            fallthrough: 0xb000,
            delay_slots: 1,
            annul: AnnulRule::None,
        });
        let mut slot_emitter = RtlEmitter::new();
        slot_emitter.set_source_address(0x9004);
        slot_emitter.commit_effects();
        let slot = slot_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut block = BasicBlock::new(BlockId(0), 0x9000);
        block.fragments.extend([head, slot]);
        block.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: predicate,
            }),
            taken: test_cfg_direct(0xa000),
            fallthrough: test_cfg_direct(0xb000),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function
            .attach_delay_slot_bundle(
                crate::ir::OrderedBundleId(13),
                vec![
                    crate::ir::BundleMemberSite {
                        block: BlockId(0),
                        fragment: 0,
                    },
                    crate::ir::BundleMemberSite {
                        block: BlockId(0),
                        fragment: 1,
                    },
                ],
                Some(predicate),
                AnnulRule::None,
                crate::ir::BundleLinkStateTiming::NotApplicable,
                architectura_core::DelaySlotCommitPolicy::PerInstruction,
            )
            .unwrap();
        function.mark_complete().unwrap();

        let mut sink = SsaRecorder::default();
        function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .unwrap();
        assert_eq!(
            sink.bundles,
            function
                .ordered_bundles()
                .values()
                .cloned()
                .collect::<Vec<_>>()
        );
        assert_eq!(sink.origin_declarations.len(), 2);
        assert!(sink
            .origin_kinds
            .iter()
            .flatten()
            .all(|kind| matches!(kind, crate::ir::OriginNodeKind::BundleMember { .. })));
        let bundle = sink
            .events
            .iter()
            .position(|event| matches!(event, Event::Bundle(crate::ir::OrderedBundleId(13))))
            .unwrap();
        let parameters = sink
            .events
            .iter()
            .position(|event| matches!(event, Event::Declare(_)))
            .unwrap();
        let body = sink
            .events
            .iter()
            .position(|event| matches!(event, Event::Position(TestBlock::Block(_))))
            .unwrap();
        assert!(bundle < parameters && parameters < body);
    }

    #[test]
    fn loop_edges_batch_parallel_register_assignments() {
        let rax = x86_reg(crate::x86::regmap::RAX, 64);
        let rbx = x86_reg(crate::x86::regmap::RBX, 64);

        let mut entry_emitter = RtlEmitter::new();
        let one = entry_emitter.imm(1, 64);
        let two = entry_emitter.imm(2, 64);
        entry_emitter.write_reg(rax, one);
        entry_emitter.write_reg(rbx, two);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry
            .fragments
            .push(entry_emitter.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Jump(test_cfg_block(BlockId(1)));

        let mut loop_emitter = RtlEmitter::new();
        let old_rax = loop_emitter.reg(rax);
        let old_rbx = loop_emitter.reg(rbx);
        loop_emitter.write_reg(rax, old_rbx);
        loop_emitter.write_reg(rbx, old_rax);
        let condition = loop_emitter.imm(1, 1);
        let mut loop_block = BasicBlock::new(BlockId(1), 0x1010);
        loop_block
            .fragments
            .push(loop_emitter.finish_legacy(ControlEffect::FallThrough));
        loop_block.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: test_cfg_block(BlockId(1)),
            fallthrough: test_cfg_block(BlockId(2)),
        };

        let mut exit = BasicBlock::new(BlockId(2), 0x1020);
        exit.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(loop_block);
        function.insert_block(exit);
        function.mark_complete().unwrap();

        let mut sink = SsaRecorder::default();
        function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .unwrap();

        let first_position = sink
            .events
            .iter()
            .position(|event| matches!(event, Event::Position(_)))
            .unwrap();
        assert!(
            sink.events[..first_position]
                .iter()
                .filter(|event| matches!(event, Event::Declare(_)))
                .count()
                == 3
        );
        assert_eq!(
            sink.reads.len(),
            0,
            "entry definitions make the physical inputs dead"
        );
        assert!(
            sink.writes.is_empty(),
            "SSA replay emits no physical writes"
        );

        let (_, SsaTerminator::Jump(SsaTarget::Block { arguments, .. })) = &sink.terminators[1]
        else {
            panic!("entry must jump to the loop")
        };
        assert_eq!(
            assignment(arguments, crate::x86::regmap::RAX).argument,
            TestValue::Imm(1, 64)
        );
        assert_eq!(
            assignment(arguments, crate::x86::regmap::RBX).argument,
            TestValue::Imm(2, 64)
        );

        let (_, SsaTerminator::Branch { taken, .. }) = &sink.terminators[2] else {
            panic!("loop must branch")
        };
        let SsaTarget::Block { arguments, .. } = taken else {
            panic!("loop backedge must be internal")
        };
        assert_eq!(
            assignment(arguments, crate::x86::regmap::RAX).argument,
            TestValue::Param(
                BlockId(1),
                register_view(rbx, &crate::x86::X86_MANIFEST.register_file).parent
            )
        );
        assert_eq!(
            assignment(arguments, crate::x86::regmap::RBX).argument,
            TestValue::Param(
                BlockId(1),
                register_view(rax, &crate::x86::X86_MANIFEST.register_file).parent
            )
        );
    }

    #[test]
    fn call_return_is_unknown_and_restartable_fault_rolls_back_fragment_writes() {
        let rax = x86_reg(crate::x86::regmap::RAX, 64);
        let mut entry_emitter = RtlEmitter::new();
        let value = entry_emitter.imm(7, 64);
        entry_emitter.write_reg(rax, value);
        let condition = entry_emitter.temp(1);
        let mut entry = BasicBlock::new(BlockId(0), 0x2000);
        entry
            .fragments
            .push(entry_emitter.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: test_cfg_block(BlockId(1)),
            fallthrough: test_cfg_block(BlockId(2)),
        };

        let mut call = BasicBlock::new(BlockId(1), 0x2010);
        call.terminator = Terminator::Call {
            target: test_cfg_direct(0x9000),
            continuation: Some(test_cfg_block(BlockId(3))),
        };

        let mut normal = BasicBlock::new(BlockId(2), 0x2020);
        let mut faulting = RtlEmitter::new();
        let before_fault = faulting.imm(11, 64);
        faulting.write_reg(rax, before_fault);
        let address = faulting.imm(0x1000, 64);
        let _ = faulting.load(address, crate::ir::test_memory_request(8));
        faulting.commit_effects();
        let mut first = faulting.finish_legacy(ControlEffect::FallThrough);
        first.transaction_region = Some(crate::ir::TransactionRegionId(9));
        normal.fragments.push(first);
        let mut continuation = RtlEmitter::new();
        let after_fault = continuation.imm(22, 64);
        continuation.write_reg(rax, after_fault);
        let address = continuation.imm(0x1000, 64);
        let _ = continuation.load(address, crate::ir::test_memory_request(8));
        let mut second = continuation.finish_legacy(ControlEffect::FallThrough);
        second.transaction_region = Some(crate::ir::TransactionRegionId(9));
        normal.fragments.push(second);
        normal.terminator = Terminator::Jump(test_cfg_block(BlockId(3)));
        normal.exceptional_edges.push(crate::ir::ExceptionalEdge {
            site: crate::ir::ExceptionalSite {
                block: BlockId(2),
                fragment: 0,
                event: crate::ir::EventId(3),
            },
            priority: crate::ir::ExceptionPriority(0),
            kind: None,
            target: BlockId(3),
        });
        normal.exceptional_edges.push(crate::ir::ExceptionalEdge {
            site: crate::ir::ExceptionalSite {
                block: BlockId(2),
                fragment: 1,
                event: crate::ir::EventId(3),
            },
            priority: crate::ir::ExceptionPriority(0),
            kind: None,
            target: BlockId(3),
        });

        let mut join = BasicBlock::new(BlockId(3), 0x2030);
        join.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(call);
        function.insert_block(normal);
        function.insert_block(join);
        function.mark_complete().unwrap();

        let mut sink = SsaRecorder::default();
        function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .unwrap();

        let (_, SsaTerminator::Call { continuation, .. }) = sink
            .terminators
            .iter()
            .find(|(block, _)| *block == TestBlock::Block(BlockId(1)))
            .unwrap()
        else {
            panic!("block 1 must be the call")
        };
        let Some(SsaTarget::Block { arguments, .. }) = continuation else {
            panic!("call continuation must be internal")
        };
        assert!(matches!(
            assignment(arguments, crate::x86::regmap::RAX).argument,
            TestValue::Unknown(UnknownReason::CallReturn { from: BlockId(1) }, _)
        ));

        let (_, _, unwind_arguments) = &sink.unwinds[0];
        assert_eq!(
            assignment(unwind_arguments, crate::x86::regmap::RAX).argument,
            TestValue::Param(
                BlockId(2),
                register_view(rax, &crate::x86::X86_MANIFEST.register_file).parent
            )
        );
        let (_, _, after_commit_arguments) = &sink.unwinds[1];
        assert_eq!(
            assignment(after_commit_arguments, crate::x86::regmap::RAX).argument,
            TestValue::Imm(11, 64)
        );
        let (_, SsaTerminator::Jump(SsaTarget::Block { arguments, .. })) = sink
            .terminators
            .iter()
            .find(|(block, _)| *block == TestBlock::Block(BlockId(2)))
            .unwrap()
        else {
            panic!("block 2 must retain its normal edge")
        };
        assert_eq!(
            assignment(arguments, crate::x86::regmap::RAX).argument,
            TestValue::Imm(22, 64)
        );
    }

    #[test]
    fn permitted_memory_subset_rolls_back_registers_and_retains_optional_store_relation() {
        let rax = x86_reg(crate::x86::regmap::RAX, 64);
        let mut emitter = RtlEmitter::new();
        emitter.set_transaction_model(architectura_core::TransactionModel::PermittedMemorySubset);
        let written = emitter.imm(99, 64);
        emitter.write_reg(rax, written);
        let address = emitter.imm(0x1000, 64);
        let byte = emitter.imm(0xaa, 8);
        emitter.store(address, byte, crate::ir::test_memory_request(8));
        let _ = emitter.load(address, crate::ir::test_memory_request(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let fault_site = crate::ir::ExceptionalSite {
            block: BlockId(0),
            fragment: 0,
            event: crate::ir::EventId(5),
        };
        let mut entry = BasicBlock::new(BlockId(0), 0x3000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Return { target: None };
        entry.exceptional_edges.push(crate::ir::ExceptionalEdge {
            site: fault_site,
            priority: crate::ir::ExceptionPriority(0),
            kind: None,
            target: BlockId(1),
        });
        let mut unwind = BasicBlock::new(BlockId(1), 0x3010);
        unwind.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(unwind);
        function.mark_complete().unwrap();

        let mut sink = SsaRecorder::default();
        function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .unwrap();
        let (_, _, arguments) = &sink.unwinds[0];
        assert_eq!(
            assignment(arguments, crate::x86::regmap::RAX).argument,
            TestValue::Param(
                BlockId(0),
                register_view(rax, &crate::x86::X86_MANIFEST.register_file).parent
            ),
            "post-checkpoint register writes roll back even when stores are subset-visible"
        );
        let memory = &sink.unwind_memory[0];
        assert!(memory.known_visible.is_empty());
        assert!(memory.rolled_back.is_empty());
        assert_eq!(memory.optionally_visible.len(), 1);
        assert_eq!(
            memory.optionally_visible[0].site.event,
            crate::ir::EventId(4)
        );
    }

    struct FixedCallSummary(CallSummary);

    impl CallSummaryProvider for FixedCallSummary {
        fn summarize(&self, _site: CallSite<'_>) -> Option<CallSummary> {
            Some(self.0.clone())
        }
    }

    #[test]
    fn call_summary_narrows_inputs_preserves_state_and_clobbers_outputs() {
        let rax = x86_reg(crate::x86::regmap::RAX, 64);
        let rbx = x86_reg(crate::x86::regmap::RBX, 64);
        let rax_parent = register_view(rax, &crate::x86::X86_MANIFEST.register_file).parent;
        let rbx_parent = register_view(rbx, &crate::x86::X86_MANIFEST.register_file).parent;

        let mut entry_rtl = RtlEmitter::new();
        let seven = entry_rtl.imm(7, 64);
        let eight = entry_rtl.imm(8, 64);
        entry_rtl.write_reg(rax, seven);
        entry_rtl.write_reg(rbx, eight);
        let mut entry = BasicBlock::new(BlockId(0), 0x3000);
        entry
            .fragments
            .push(entry_rtl.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Jump(test_cfg_block(BlockId(1)));

        let mut call = BasicBlock::new(BlockId(1), 0x3010);
        call.terminator = Terminator::Call {
            target: test_cfg_direct(0x9000),
            continuation: Some(test_cfg_block(BlockId(2))),
        };

        let mut join_rtl = RtlEmitter::new();
        let a = join_rtl.reg(rax);
        let b = join_rtl.reg(rbx);
        let sum = join_rtl.binop(BinOp::Add, a, b, 64);
        let address = join_rtl.imm(0x1000, 64);
        join_rtl.store(address, sum, crate::ir::test_memory_request(64));
        let mut join = BasicBlock::new(BlockId(2), 0x3020);
        join.fragments
            .push(join_rtl.finish_legacy(ControlEffect::FallThrough));
        join.terminator = Terminator::Unreachable;

        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(call);
        function.insert_block(join);
        function.mark_complete().unwrap();

        let summary = CallSummary {
            inputs: [rax_parent].into_iter().collect(),
            outputs: [rbx_parent].into_iter().collect(),
            memory: CallMemoryEffect::Read,
            returns: true,
        };
        let mut sink = SsaRecorder::default();
        function
            .replay_register_ssa_with_calls(
                &crate::x86::X86_MANIFEST,
                &mut sink,
                &FixedCallSummary(summary.clone()),
            )
            .unwrap();

        let (
            _,
            SsaTerminator::Call {
                target,
                continuation,
                summary: emitted,
            },
        ) = sink
            .terminators
            .iter()
            .find(|(block, _)| *block == TestBlock::Block(BlockId(1)))
            .unwrap()
        else {
            panic!("block 1 must be a summarized call")
        };
        assert_eq!(emitted, &summary);
        let SsaTarget::Direct { state, .. } = target else {
            panic!("callee must remain direct")
        };
        assert_eq!(state.values.len(), 1);
        assert_eq!(state.values[0].reg, rax_parent);
        assert_eq!(
            state.values[0].value,
            TestValue::Param(BlockId(1), rax_parent)
        );
        let Some(SsaTarget::Block { arguments, .. }) = continuation else {
            panic!("returning summary must retain its continuation")
        };
        assert_eq!(
            assignment(arguments, crate::x86::regmap::RAX).argument,
            TestValue::Param(BlockId(1), rax_parent)
        );
        assert!(matches!(
            assignment(arguments, crate::x86::regmap::RBX).argument,
            TestValue::Unknown(UnknownReason::CallReturn { from: BlockId(1) }, _)
        ));

        let mut nonreturning = summary;
        nonreturning.returns = false;
        let mut sink = SsaRecorder::default();
        function
            .replay_register_ssa_with_calls(
                &crate::x86::X86_MANIFEST,
                &mut sink,
                &FixedCallSummary(nonreturning),
            )
            .unwrap();
        let (_, SsaTerminator::Call { continuation, .. }) = sink
            .terminators
            .iter()
            .find(|(block, _)| *block == TestBlock::Block(BlockId(1)))
            .unwrap()
        else {
            panic!("block 1 must remain a call")
        };
        assert!(continuation.is_none());
    }

    #[test]
    fn partial_register_write_builds_a_full_parent_value() {
        let ah = RegisterDesc::new(
            RegisterId::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH).at_offset(8),
            8,
        );
        let mut emitter = RtlEmitter::new();
        let byte = emitter.imm(0xaa, 8);
        emitter.write_reg(ah, byte);
        let mut block = BasicBlock::new(BlockId(0), 0x3000);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let mut sink = SsaRecorder::default();
        function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .unwrap();

        assert!(sink.binops.contains(&BinOp::Shl));
        assert!(sink.binops.contains(&BinOp::And));
        assert!(sink.binops.contains(&BinOp::Or));
        assert!(sink.writes.is_empty());
        let (_, SsaTerminator::Return { state, .. }) = &sink.terminators[1] else {
            panic!("block must return")
        };
        assert!(matches!(state.values[0].value, TestValue::Op(_)));
    }

    fn parent(reg: RegisterDesc) -> ParentReg {
        register_view(reg, &crate::x86::X86_MANIFEST.register_file).parent
    }

    fn replay_inheriting(
        function: &Function,
        inherit: bool,
        summary: Option<CallSummary>,
    ) -> SsaRecorder {
        let mut sink = SsaRecorder {
            inherit_single_edge_state: inherit,
            ..SsaRecorder::default()
        };
        match summary {
            Some(summary) => function.replay_register_ssa_with_calls(
                &crate::x86::X86_MANIFEST,
                &mut sink,
                &FixedCallSummary(summary),
            ),
            None => function.replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink),
        }
        .unwrap();
        sink
    }

    fn terminator_of(sink: &SsaRecorder, id: u32) -> &SsaTerminator<TestBlock, TestValue> {
        &sink
            .terminators
            .iter()
            .find(|(block, _)| *block == TestBlock::Block(BlockId(id)))
            .unwrap()
            .1
    }

    fn block_arguments(target: &SsaTarget<TestBlock, TestValue>) -> &EdgeArguments<TestValue> {
        let SsaTarget::Block { arguments, .. } = target else {
            panic!("expected an internal edge")
        };
        arguments
    }

    fn returned(sink: &SsaRecorder, id: u32, reg: ParentReg) -> TestValue {
        let SsaTerminator::Return { state, .. } = terminator_of(sink, id) else {
            panic!("block {id} must return")
        };
        state
            .values
            .iter()
            .find(|value| value.reg == reg)
            .unwrap()
            .value
            .clone()
    }

    fn rax_seven_entry(terminator: Terminator) -> (BasicBlock, ValueId) {
        let mut emitter = RtlEmitter::new();
        let seven = emitter.imm(7, 64);
        emitter.write_reg(x86_reg(crate::x86::regmap::RAX, 64), seven);
        let condition = emitter.temp(1);
        let mut entry = BasicBlock::new(BlockId(0), 0x5000);
        entry
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = terminator;
        (entry, condition)
    }

    fn returning_block(id: u32) -> BasicBlock {
        let mut block = BasicBlock::new(BlockId(id), 0x5000 + u64::from(id) * 0x10);
        block.terminator = Terminator::Return { target: None };
        block
    }

    fn branch_to(condition: ValueId, taken: u32, fallthrough: u32) -> Terminator {
        Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: test_cfg_block(BlockId(taken)),
            fallthrough: test_cfg_block(BlockId(fallthrough)),
        }
    }

    #[test]
    fn single_edge_chain_followers_inherit_state_without_parameters() {
        let rax = parent(x86_reg(crate::x86::regmap::RAX, 64));
        let rbx = x86_reg(crate::x86::regmap::RBX, 64);
        let rcx = x86_reg(crate::x86::regmap::RCX, 64);
        let (entry, _) = rax_seven_entry(Terminator::Jump(test_cfg_block(BlockId(1))));
        let mut copy = RtlEmitter::new();
        let value = copy.reg(rbx);
        copy.write_reg(rcx, value);
        let mut middle = BasicBlock::new(BlockId(1), 0x5010);
        middle
            .fragments
            .push(copy.finish_legacy(ControlEffect::FallThrough));
        middle.terminator = Terminator::Jump(test_cfg_block(BlockId(2)));
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(middle);
        function.insert_block(returning_block(2));
        function.mark_complete().unwrap();

        let off = replay_inheriting(&function, false, None);
        assert!(!off.declared[&BlockId(1)].is_empty());
        assert!(!off.declared[&BlockId(2)].is_empty());
        assert_eq!(
            returned(&off, 2, rax),
            TestValue::Param(BlockId(2), rax),
            "without the opt-in every block stays parameterized"
        );

        let on = replay_inheriting(&function, true, None);
        assert_eq!(
            on.declared[&BlockId(0)],
            off.declared[&BlockId(0)],
            "the entry keeps parameters"
        );
        assert!(on.declared[&BlockId(0)].contains(&parent(rbx)));
        assert!(on.declared[&BlockId(1)].is_empty());
        assert!(on.declared[&BlockId(2)].is_empty());
        for id in [0, 1] {
            let SsaTerminator::Jump(target) = terminator_of(&on, id) else {
                panic!("block {id} must jump")
            };
            assert!(block_arguments(target).assignments.is_empty());
        }
        let SsaTerminator::Return { state, .. } = terminator_of(&on, 2) else {
            panic!("block 2 must return")
        };
        for value in &state.values {
            let expected = if value.reg == rax {
                TestValue::Imm(7, 64)
            } else if value.reg == parent(rcx) {
                TestValue::Param(BlockId(0), parent(rbx))
            } else {
                TestValue::Param(BlockId(0), value.reg)
            };
            assert_eq!(value.value, expected);
        }
    }

    #[test]
    fn branch_arms_with_single_edges_inherit_but_a_doubled_edge_keeps_parameters() {
        let rax = parent(x86_reg(crate::x86::regmap::RAX, 64));
        let (entry, condition_value) = rax_seven_entry(Terminator::Unreachable);
        let mut split = entry.clone();
        split.terminator = branch_to(condition_value, 1, 2);
        let mut function = Function::new(BlockId(0));
        function.insert_block(split);
        function.insert_block(returning_block(1));
        function.insert_block(returning_block(2));
        function.mark_complete().unwrap();

        let on = replay_inheriting(&function, true, None);
        assert!(on.declared[&BlockId(1)].is_empty());
        assert!(on.declared[&BlockId(2)].is_empty());
        let SsaTerminator::Branch {
            taken, fallthrough, ..
        } = terminator_of(&on, 0)
        else {
            panic!("entry must branch")
        };
        assert!(block_arguments(taken).assignments.is_empty());
        assert!(block_arguments(fallthrough).assignments.is_empty());
        assert_eq!(returned(&on, 1, rax), TestValue::Imm(7, 64));
        assert_eq!(returned(&on, 2, rax), TestValue::Imm(7, 64));

        let mut same = entry;
        same.terminator = branch_to(condition_value, 1, 1);
        let mut function = Function::new(BlockId(0));
        function.insert_block(same);
        function.insert_block(returning_block(1));
        function.mark_complete().unwrap();

        let on = replay_inheriting(&function, true, None);
        assert!(on.declared[&BlockId(1)].contains(&rax));
        let SsaTerminator::Branch {
            taken, fallthrough, ..
        } = terminator_of(&on, 0)
        else {
            panic!("entry must branch")
        };
        for arm in [taken, fallthrough] {
            assert_eq!(
                assignment(block_arguments(arm), crate::x86::regmap::RAX).argument,
                TestValue::Imm(7, 64)
            );
        }
        assert_eq!(returned(&on, 1, rax), TestValue::Param(BlockId(1), rax));
    }

    #[test]
    fn call_continuation_inherits_summary_clobbers() {
        let rax = parent(x86_reg(crate::x86::regmap::RAX, 64));
        let rbx = parent(x86_reg(crate::x86::regmap::RBX, 64));
        let (entry, _) = rax_seven_entry(Terminator::Jump(test_cfg_block(BlockId(1))));
        let mut call = BasicBlock::new(BlockId(1), 0x5010);
        call.terminator = Terminator::Call {
            target: test_cfg_direct(0x9000),
            continuation: Some(test_cfg_block(BlockId(2))),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(call);
        function.insert_block(returning_block(2));
        function.mark_complete().unwrap();
        let summary = CallSummary {
            inputs: [rax].into_iter().collect(),
            outputs: [rbx].into_iter().collect(),
            memory: CallMemoryEffect::Read,
            returns: true,
        };

        let on = replay_inheriting(&function, true, Some(summary.clone()));
        assert!(on.declared[&BlockId(1)].is_empty());
        assert!(on.declared[&BlockId(2)].is_empty());
        let SsaTerminator::Call {
            target,
            continuation: Some(continuation),
            ..
        } = terminator_of(&on, 1)
        else {
            panic!("block 1 must call and return")
        };
        let SsaTarget::Direct { state, .. } = target else {
            panic!("callee must remain direct")
        };
        assert_eq!(state.values[0].value, TestValue::Imm(7, 64));
        assert!(block_arguments(continuation).assignments.is_empty());
        assert_eq!(returned(&on, 2, rax), TestValue::Imm(7, 64));
        assert_eq!(
            returned(&on, 2, rbx),
            TestValue::Unknown(UnknownReason::CallReturn { from: BlockId(1) }, rbx)
        );

        // A continuation the summary never returns to is not an edge, so its
        // block has no incoming edge and stays parameterized.
        let nonreturning = CallSummary {
            returns: false,
            ..summary
        };
        let on = replay_inheriting(&function, true, Some(nonreturning));
        assert!(!on.declared[&BlockId(2)].is_empty());
    }

    #[test]
    fn exceptional_successor_inherits_rolled_back_state() {
        let rax = x86_reg(crate::x86::regmap::RAX, 64);
        let mut emitter = RtlEmitter::new();
        emitter.set_transaction_model(architectura_core::TransactionModel::Restartable);
        let written = emitter.imm(99, 64);
        emitter.write_reg(rax, written);
        let address = emitter.imm(0x1000, 64);
        let _ = emitter.load(address, crate::ir::test_memory_request(8));
        let mut entry = BasicBlock::new(BlockId(0), 0x6000);
        entry
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Return { target: None };
        entry.exceptional_edges.push(crate::ir::ExceptionalEdge {
            site: crate::ir::ExceptionalSite {
                block: BlockId(0),
                fragment: 0,
                event: crate::ir::EventId(3),
            },
            priority: crate::ir::ExceptionPriority(0),
            kind: None,
            target: BlockId(1),
        });
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(returning_block(1));
        function.mark_complete().unwrap();

        let on = replay_inheriting(&function, true, None);
        assert!(on.declared[&BlockId(1)].is_empty());
        let (_, _, arguments) = &on.unwinds[0];
        assert!(arguments.assignments.is_empty());
        assert_eq!(
            returned(&on, 1, parent(rax)),
            TestValue::Param(BlockId(0), parent(rax)),
            "the handler sees the rolled-back checkpoint, not the faulting write"
        );
        assert_eq!(returned(&on, 0, parent(rax)), TestValue::Imm(99, 64));
    }

    #[test]
    fn unreachable_two_cycle_keeps_parameters_where_the_predecessor_replays_later() {
        let mut first = BasicBlock::new(BlockId(1), 0x7010);
        first.terminator = Terminator::Jump(test_cfg_block(BlockId(2)));
        let mut second = BasicBlock::new(BlockId(2), 0x7020);
        second.terminator = Terminator::Jump(test_cfg_block(BlockId(1)));
        let mut function = Function::new(BlockId(0));
        function.insert_block(returning_block(0));
        function.insert_block(first);
        function.insert_block(second);

        let order = function.replay_block_order();
        let inheriting = single_edge_blocks(&function, &order, &BTreeMap::new());
        let (earlier, later) = if order.iter().position(|&id| id == BlockId(1))
            < order.iter().position(|&id| id == BlockId(2))
        {
            (BlockId(1), BlockId(2))
        } else {
            (BlockId(2), BlockId(1))
        };
        assert!(
            !inheriting.contains(&earlier),
            "its sole predecessor replays later, so it has no state to inherit"
        );
        assert!(inheriting.contains(&later));
    }

    #[test]
    fn dynamic_fp_control_opt_in_threads_live_ssa_control_register_into_sink() {
        let mxcsr = crate::x86::regmap::system(crate::x86::regmap::MXCSR, 32);
        let rax = x86_reg(crate::x86::regmap::RAX, 64);

        let mut e = RtlEmitter::new();
        let _ctrl_read = e.reg(mxcsr);
        let a = e.imm(0x3f80_0000, 32);
        let b = e.imm(0x4000_0000, 32);
        let c = e.imm(0x4040_0000, 32);
        let round_src = architectura_core::vm::RoundSrc::ControlReg(mxcsr.id);

        e.note_rounding_source(round_src);
        let (sum, _st1) = e.fp_binop_ex(
            architectura_core::FpOp::Add,
            a,
            b,
            32,
            architectura_core::RoundMode::Dynamic,
        );
        e.note_rounding_source(round_src);
        let (conv, _st2) =
            e.fp_to_int_ex_status(sum, 64, true, architectura_core::RoundMode::Dynamic);
        e.note_rounding_source(round_src);
        let (fma, _st3) = e.fp_fma_ex_status(a, b, c, 32, architectura_core::RoundMode::Dynamic);
        let fma64 = e.zext(fma, 64);
        let combined = e.binop(BinOp::Xor, conv, fma64, 64);
        e.write_reg(rax, combined);

        let mut block = BasicBlock::new(BlockId(0), 0x8000);
        block
            .fragments
            .push(e.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let mut sink = SsaRecorder {
            dynamic_fp_control: true,
            ..SsaRecorder::default()
        };
        function
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut sink)
            .unwrap();

        let expected_mxcsr = Some((
            TestValue::Param(
                BlockId(0),
                ParentReg {
                    id: mxcsr.id,
                    bits: 32,
                },
            ),
            32,
        ));
        assert_eq!(sink.dynamic_fp_binops.len(), 1);
        assert_eq!(sink.dynamic_fp_binops[0].control, expected_mxcsr);
        assert_eq!(sink.dynamic_fp_unaries.len(), 1);
        assert_eq!(sink.dynamic_fp_unaries[0].control, expected_mxcsr);
        assert!(sink.dynamic_fp_unaries[0].with_status);
        assert_eq!(sink.dynamic_fp_fmas.len(), 1);
        assert_eq!(sink.dynamic_fp_fmas[0].control, expected_mxcsr);
        assert!(sink.dynamic_fp_fmas[0].with_status);

        // Even when no node in the function explicitly reads or writes MXCSR,
        // `supports_dynamic_fp_control` adds MXCSR to the SSA register universe
        // and supplies the live SSA value from `round_source`.
        let mut implicit_e = RtlEmitter::new();
        let x = implicit_e.imm(0x3f80_0000, 32);
        let y = implicit_e.imm(0x4000_0000, 32);
        let z = implicit_e.imm(0x4040_0000, 32);
        implicit_e.note_rounding_source(round_src);
        let out = implicit_e.fp_fma_ex(x, y, z, 32, architectura_core::RoundMode::Dynamic);
        let out64 = implicit_e.zext(out, 64);
        implicit_e.write_reg(rax, out64);
        let mut implicit_block = BasicBlock::new(BlockId(0), 0x8100);
        implicit_block
            .fragments
            .push(implicit_e.finish_legacy(ControlEffect::FallThrough));
        implicit_block.terminator = Terminator::Return { target: None };
        let mut implicit_fn = Function::new(BlockId(0));
        implicit_fn.insert_block(implicit_block);
        implicit_fn.mark_complete().unwrap();

        let mut implicit_sink = SsaRecorder {
            dynamic_fp_control: true,
            ..SsaRecorder::default()
        };
        implicit_fn
            .replay_register_ssa(&crate::x86::X86_MANIFEST, &mut implicit_sink)
            .unwrap();
        assert_eq!(implicit_sink.dynamic_fp_fmas.len(), 1);
        assert_eq!(implicit_sink.dynamic_fp_fmas[0].control, expected_mxcsr);
        assert!(!implicit_sink.dynamic_fp_fmas[0].with_status);
    }
}
