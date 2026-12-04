//! Backend-neutral replay of a discovered function CFG.
//!
//! This is deliberately separate from [`architectura_core::IrEmitter`]. Instruction
//! semantics remain unaware of basic blocks; a function-capable backend opts in
//! by implementing [`FunctionReplaySink`] in addition to `IrEmitter`.
//!
//! The current lowering is conservative and stateful: each fragment's
//! architectural register reads and writes are replayed exactly as ordered.
//! [`crate::ir::RegisterSsa`] remains an analysis side table and is not consumed by
//! this raw path. Consumers wanting executable block parameters and batched edge
//! assignments use [`crate::ir::Function::replay_register_ssa`] instead.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::fmt;

use architectura_core::{
    ChoiceBindingError, ControlCaseConstant, ControlStopReason, ControlTrap, IrEmitter,
    MaterializedDecodeEdge, OpaqueRegisterTarget, RegisterDesc,
};

use crate::ir::replay::{RegisterReplayError, RegisterReplayHooks};

use crate::ir::{
    BlockId, BlockValue, CfgTarget, Function, FunctionError, ReplayError, ReplayedFragment,
    Terminator,
};

/// A computed or structural transfer target after target-IR values and backend
/// block handles have been resolved.
#[derive(Clone, Debug)]
pub enum ReplayedTarget<B, V> {
    Block {
        block: B,
        context: MaterializedDecodeEdge,
    },
    Direct {
        va: u64,
        context: MaterializedDecodeEdge,
    },
    Indirect {
        value: Option<V>,
        context: MaterializedDecodeEdge,
    },
}

/// One fully mapped function terminator.
///
/// Optional conditions/selectors/indirect values are retained because the
/// incomplete CFG model permits decoder-only control flow to exist before its
/// value-producing fragment has been materialized. A code-generating sink may
/// reject such a snapshot; replay itself does not invent a predicate or target.
#[derive(Clone, Debug)]
pub enum ReplayedTerminator<B, V> {
    Jump(ReplayedTarget<B, V>),
    Branch {
        condition: Option<V>,
        taken: ReplayedTarget<B, V>,
        fallthrough: ReplayedTarget<B, V>,
    },
    Switch {
        selector: Option<V>,
        cases: Vec<(ControlCaseConstant, ReplayedTarget<B, V>)>,
        default: ReplayedTarget<B, V>,
    },
    Call {
        target: ReplayedTarget<B, V>,
        continuation: Option<ReplayedTarget<B, V>>,
    },
    Return {
        target: Option<V>,
    },
    Trap {
        trap: ControlTrap,
    },
    ConditionalTrap {
        condition: V,
        trap: ControlTrap,
        fallthrough: ReplayedTarget<B, V>,
    },
    Stop {
        reason: ControlStopReason,
    },
    Repeat {
        continuation: ReplayedTarget<B, V>,
    },
    Unreachable,
}

/// An [`IrEmitter`] that can also construct and terminate basic blocks.
///
/// All blocks are declared before any body is replayed, so forward and cyclic
/// edges are valid. Each `unwind_edge` callback occurs immediately before its
/// associated potentially-faulting node. The callback is explicit rather than
/// a default no-op so a backend cannot silently forget exceptional control.
pub trait FunctionReplaySink: IrEmitter {
    type Block: Clone;

    /// Exceptional/transaction features this sink can lower faithfully. Replay
    /// checks the complete requirement set before creating any backend block.
    fn replay_capabilities(&self) -> crate::ir::ReplayCapabilities;
    /// Whether this sink explicitly accepts a structurally valid but incomplete
    /// CFG snapshot. The safe default rejects incomplete functions before any
    /// backend block is created; diagnostic/capture sinks must opt in.
    fn accepts_incomplete_function_snapshots(&self) -> bool {
        false
    }
    /// Declare the function-level completeness boundary before backend blocks
    /// are created.
    fn declare_function_incompleteness(
        &mut self,
        _incompleteness: &crate::ir::LiftingIncompleteness,
    ) {
    }
    fn create_block(&mut self, id: BlockId, start_address: u64) -> Self::Block;
    /// Mark a declared block whose current terminator is construction-only.
    /// This callback is issued only to sinks that opted into incomplete
    /// snapshots, after every block handle has been created and before bodies
    /// are replayed.
    fn declare_provisional_block(&mut self, _block: &Self::Block) {}
    /// Declare stable ordered-instruction metadata before any block body is
    /// emitted. The default preserves source compatibility for sinks that do
    /// not yet consume bundle provenance.
    fn declare_ordered_bundle(&mut self, _bundle: &crate::ir::OrderedBundle) {}
    /// Declare exact source-event provenance before replaying this fragment.
    fn declare_fragment_origins(
        &mut self,
        _block: &Self::Block,
        _fragment: usize,
        _graph: &crate::ir::OriginGraph,
        _events: &BTreeMap<crate::ir::EventId, crate::ir::OriginId>,
    ) {
    }
    fn declare_fragment_incompleteness(
        &mut self,
        _block: &Self::Block,
        _fragment: usize,
        _incompleteness: &crate::ir::LiftingIncompleteness,
    ) {
    }
    fn declare_fragment_observations(
        &mut self,
        _block: &Self::Block,
        _fragment: usize,
        _observations: &crate::ir::ObservationSet,
    ) {
    }
    fn set_entry(&mut self, block: &Self::Block);
    fn position_at_block(&mut self, block: &Self::Block);
    fn emit_terminator(&mut self, terminator: ReplayedTerminator<Self::Block, Self::Value>);
    fn unwind_edge(
        &mut self,
        from: &Self::Block,
        to: &Self::Block,
        edge: crate::ir::ExceptionalEdge,
        memory: &crate::ir::ExceptionalMemoryState,
    );
    fn begin_transaction_region(
        &mut self,
        block: &Self::Block,
        region: crate::ir::TransactionRegionId,
        model: architectura_core::TransactionModel,
    );
    fn end_transaction_region(
        &mut self,
        block: &Self::Block,
        region: crate::ir::TransactionRegionId,
    );
}

#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum FunctionReplayError {
    InvalidFunction(FunctionError),
    UnsupportedCapabilities(Vec<crate::ir::ReplayCapability>),
    PersistentChoiceBinding(ChoiceBindingError),
    Fragment {
        block: BlockId,
        fragment: usize,
        source: ReplayError,
    },
    MissingBlock(BlockId),
    ReferencedValue {
        block: BlockId,
        reference: BlockValue,
        source: ReplayError,
    },
}

impl fmt::Display for FunctionReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FunctionReplayError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidFunction(source) => Some(source),
            Self::PersistentChoiceBinding(source) => Some(source),
            _ => None,
        }
    }
}

impl Function {
    /// Replay this CFG into a backend-neutral function sink.
    ///
    /// This method preserves the current function snapshot, including optional
    /// unresolved control values and node-specific exceptional edges. Incomplete
    /// snapshots are accepted only by sinks that explicitly opt in through
    /// [`FunctionReplaySink::accepts_incomplete_function_snapshots`]. It does not
    /// consume or lower register/memory SSA analysis side tables.
    pub fn replay_cfg<E: FunctionReplaySink>(
        &self,
        sink: &mut E,
    ) -> Result<(), FunctionReplayError> {
        self.validate()
            .map_err(FunctionReplayError::InvalidFunction)?;
        if self.completion() != crate::ir::Completion::Complete
            && !sink.accepts_incomplete_function_snapshots()
        {
            return Err(FunctionReplayError::InvalidFunction(
                FunctionError::IncompleteFunction,
            ));
        }
        let unsupported = self
            .replay_requirements()
            .unsupported_by(sink.replay_capabilities());
        if !unsupported.is_empty() {
            return Err(FunctionReplayError::UnsupportedCapabilities(unsupported));
        }
        if !sink.preserves_guarded_register_writes() {
            for (&block, contents) in &self.blocks {
                for (fragment, body) in contents.fragments.iter().enumerate() {
                    if body
                        .nodes
                        .iter()
                        .any(|node| matches!(node, crate::ir::Node::WriteRegCond { .. }))
                    {
                        return Err(FunctionReplayError::Fragment {
                            block,
                            fragment,
                            source: ReplayError::BackendCapability(
                                architectura_core::BackendCapabilityError::new(
                                    "guarded-register commits",
                                ),
                            ),
                        });
                    }
                }
            }
        }
        // Admit monitor effects in every block before any sink mutation, even
        // if the unsupported operation occurs late in the function.
        for (&block, contents) in &self.blocks {
            for (fragment, body) in contents.fragments.iter().enumerate() {
                for node in &body.nodes {
                    if let Some(policy) = node.guest_atomicity_policy() {
                        sink.preflight_guest_atomicity(policy).map_err(|error| {
                            FunctionReplayError::Fragment {
                                block,
                                fragment,
                                source: ReplayError::BackendCapability(error),
                            }
                        })?;
                    }
                    if matches!(node, crate::ir::Node::LoadTry { .. }) {
                        sink.preflight_fault_reporting_load().map_err(|error| {
                            FunctionReplayError::Fragment {
                                block,
                                fragment,
                                source: ReplayError::BackendCapability(error),
                            }
                        })?;
                    }
                    if let crate::ir::Node::ClearReservation { reservation } = node {
                        sink.preflight_reservation_clear(*reservation)
                            .map_err(|error| FunctionReplayError::Fragment {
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
            .map_err(FunctionReplayError::InvalidFunction)?;
        let instruction_choices = self
            .instruction_execution_choice_plan()
            .map_err(FunctionReplayError::InvalidFunction)?;
        let persistent_choices = self
            .persistent_choice_plan()
            .map_err(FunctionReplayError::InvalidFunction)?;

        sink.predeclare_persistent_choices(&persistent_choices)
            .map_err(FunctionReplayError::PersistentChoiceBinding)?;

        sink.declare_function_incompleteness(&self.incompleteness);

        let mut blocks = BTreeMap::new();
        for (&id, block) in &self.blocks {
            blocks.insert(id, sink.create_block(id, block.start_address));
        }
        for &id in &self.provisional_blocks {
            let block = block_handle(&blocks, id)?;
            sink.declare_provisional_block(&block);
        }
        for bundle in self.bundles.values() {
            sink.declare_ordered_bundle(bundle);
        }
        let entry = block_handle(&blocks, self.entry)?;
        sink.set_entry(&entry);

        let mut replayed: BTreeMap<BlockId, Vec<ReplayedFragment<E::Value>>> = BTreeMap::new();
        for id in self.replay_block_order() {
            let block = &self.blocks[&id];
            let handle = block_handle(&blocks, id)?;
            sink.position_at_block(&handle);
            sink.set_semantic_site(None);
            sink.set_terminal_semantic_site(None);
            let mut fragments = Vec::with_capacity(block.fragments.len());
            let mut active_region = None;
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                // A preceding fragment's returned control is not materialized
                // independently by CFG replay. Clear its terminal scope before
                // any callback for the next fragment can fail.
                sink.set_semantic_site(None);
                sink.set_terminal_semantic_site(None);
                let origins = fragment.current_event_origins();
                sink.declare_fragment_origins(
                    &handle,
                    fragment_index,
                    fragment.origin_graph(),
                    &origins,
                );
                sink.declare_fragment_incompleteness(
                    &handle,
                    fragment_index,
                    fragment.incompleteness(),
                );
                sink.declare_fragment_observations(
                    &handle,
                    fragment_index,
                    fragment.observation_set(),
                );
                if fragment.transaction_region != active_region {
                    if let Some(region) = active_region {
                        sink.end_transaction_region(&handle, region);
                    }
                    if let Some(region) = fragment.transaction_region {
                        sink.begin_transaction_region(&handle, region, fragment.transaction);
                    }
                    active_region = fragment.transaction_region;
                }
                let mut edges: BTreeMap<_, Vec<_>> = block
                    .exceptional_edges
                    .iter()
                    .filter(|edge| edge.site.fragment == fragment_index)
                    .fold(BTreeMap::new(), |mut edges, edge| {
                        edges.entry(edge.site.event).or_default().push(*edge);
                        edges
                    });
                for routes in edges.values_mut() {
                    routes.sort_by_key(|edge| edge.priority);
                }
                let mut hooks = RawCfgHooks {
                    from: &handle,
                    blocks: &blocks,
                    edges: &edges,
                    memory_states: &memory_states,
                };
                let result = fragment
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
                    .map_err(|error| {
                        let source = match error {
                            RegisterReplayError::Replay(source) => source,
                            RegisterReplayError::Hook(never) => match never {},
                        };
                        FunctionReplayError::Fragment {
                            block: id,
                            fragment: fragment_index,
                            source,
                        }
                    })?;
                fragments.push(result);
            }
            if let Some(region) = active_region {
                sink.end_transaction_region(&handle, region);
            }
            replayed.insert(id, fragments);

            let terminator = match map_terminator(&block.terminator, id, &blocks, &replayed) {
                Ok(terminator) => terminator,
                Err(error) => {
                    sink.set_semantic_site(None);
                    sink.set_terminal_semantic_site(None);
                    return Err(error);
                }
            };
            sink.emit_terminator(terminator);
            sink.set_semantic_site(None);
            sink.set_terminal_semantic_site(None);
        }
        Ok(())
    }
}

struct RawCfgHooks<'a, B> {
    from: &'a B,
    blocks: &'a BTreeMap<BlockId, B>,
    edges: &'a BTreeMap<crate::ir::EventId, Vec<crate::ir::ExceptionalEdge>>,
    memory_states: &'a BTreeMap<crate::ir::ExceptionalSite, crate::ir::ExceptionalMemoryState>,
}

impl<E: FunctionReplaySink> RegisterReplayHooks<E> for RawCfgHooks<'_, E::Block> {
    type Error = Infallible;

    fn before_event(
        &mut self,
        emitter: &mut E,
        event: crate::ir::EventId,
    ) -> Result<(), Self::Error> {
        for edge in self.edges.get(&event).into_iter().flatten() {
            emitter.unwind_edge(
                self.from,
                &self.blocks[&edge.target],
                *edge,
                &self.memory_states[&edge.site],
            );
        }
        Ok(())
    }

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
        _event: crate::ir::EventId,
        reg: RegisterDesc,
        value: E::Value,
        _value_bits: u16,
        policy: architectura_core::RegisterWritePolicy,
    ) -> Result<(), Self::Error> {
        emitter.write_reg_with_policy(reg, value, policy);
        Ok(())
    }

    fn intrinsic_clobber(
        &mut self,
        _emitter: &mut E,
        _event: crate::ir::EventId,
        _clobber: usize,
        _reg: OpaqueRegisterTarget,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
}

fn block_handle<B: Clone>(
    blocks: &BTreeMap<BlockId, B>,
    id: BlockId,
) -> Result<B, FunctionReplayError> {
    blocks
        .get(&id)
        .cloned()
        .ok_or(FunctionReplayError::MissingBlock(id))
}

fn map_value<V: Clone>(
    replayed: &BTreeMap<BlockId, Vec<ReplayedFragment<V>>>,
    block: BlockId,
    reference: BlockValue,
) -> Result<V, FunctionReplayError> {
    let Some(fragment) = replayed
        .get(&block)
        .and_then(|fragments| fragments.get(reference.fragment))
    else {
        return Err(FunctionReplayError::ReferencedValue {
            block,
            reference,
            source: ReplayError::MissingValue(reference.value),
        });
    };
    fragment
        .value(reference.value)
        .map_err(|source| FunctionReplayError::ReferencedValue {
            block,
            reference,
            source,
        })
}

fn map_target<B: Clone, V: Clone>(
    target: &CfgTarget,
    current: BlockId,
    blocks: &BTreeMap<BlockId, B>,
    replayed: &BTreeMap<BlockId, Vec<ReplayedFragment<V>>>,
) -> Result<ReplayedTarget<B, V>, FunctionReplayError> {
    Ok(match target {
        CfgTarget::Block { block, context } => ReplayedTarget::Block {
            block: block_handle(blocks, *block)?,
            context: context.clone(),
        },
        CfgTarget::Direct { va, context } => ReplayedTarget::Direct {
            va: *va,
            context: context.clone(),
        },
        CfgTarget::Indirect { value, context } => ReplayedTarget::Indirect {
            value: value
                .map(|reference| map_value(replayed, current, reference))
                .transpose()?,
            context: context.clone(),
        },
    })
}

fn map_terminator<B: Clone, V: Clone>(
    terminator: &Terminator,
    current: BlockId,
    blocks: &BTreeMap<BlockId, B>,
    replayed: &BTreeMap<BlockId, Vec<ReplayedFragment<V>>>,
) -> Result<ReplayedTerminator<B, V>, FunctionReplayError> {
    Ok(match terminator {
        Terminator::Jump(target) => {
            ReplayedTerminator::Jump(map_target(target, current, blocks, replayed)?)
        }
        Terminator::Branch {
            condition,
            taken,
            fallthrough,
        } => ReplayedTerminator::Branch {
            condition: condition
                .map(|reference| map_value(replayed, current, reference))
                .transpose()?,
            taken: map_target(taken, current, blocks, replayed)?,
            fallthrough: map_target(fallthrough, current, blocks, replayed)?,
        },
        Terminator::Switch {
            selector,
            cases,
            default,
        } => ReplayedTerminator::Switch {
            selector: selector
                .map(|reference| map_value(replayed, current, reference))
                .transpose()?,
            cases: cases
                .iter()
                .map(|(value, target)| {
                    Ok((
                        value.clone(),
                        map_target(target, current, blocks, replayed)?,
                    ))
                })
                .collect::<Result<_, FunctionReplayError>>()?,
            default: map_target(default, current, blocks, replayed)?,
        },
        Terminator::Call {
            target,
            continuation,
        } => ReplayedTerminator::Call {
            target: map_target(target, current, blocks, replayed)?,
            continuation: continuation
                .as_ref()
                .map(|target| map_target(target, current, blocks, replayed))
                .transpose()?,
        },
        Terminator::Return { target } => ReplayedTerminator::Return {
            target: target
                .map(|reference| map_value(replayed, current, reference))
                .transpose()?,
        },
        Terminator::Trap { trap } => ReplayedTerminator::Trap { trap: *trap },
        Terminator::ConditionalTrap {
            condition,
            trap,
            fallthrough,
        } => ReplayedTerminator::ConditionalTrap {
            condition: map_value(replayed, current, *condition)?,
            trap: *trap,
            fallthrough: map_target(fallthrough, current, blocks, replayed)?,
        },
        Terminator::Stop { reason } => ReplayedTerminator::Stop { reason: *reason },
        Terminator::Repeat { continuation } => ReplayedTerminator::Repeat {
            continuation: map_target(continuation, current, blocks, replayed)?,
        },
        Terminator::Unreachable => ReplayedTerminator::Unreachable,
    })
}

#[cfg(all(test, feature = "x86", feature = "record"))]
mod tests {
    use crate::record::{ActionRecorder, SemanticAction, ValueRef};
    use architectura_core::{
        AnnulRule, AtomicOp, BinOp, ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceRequest,
        ChoiceScope, ChoiceTemplate, CmpOp, ControlEffect, FaultKind, FenceRequest, FpOp,
        InstructionExecutionGroupId, InstructionExecutionRole, IrEmitter, MemoryEventContract,
        RegisterDesc, RegisterId, ResourceLimits, SemEntry, SemProgram, SemanticPathElement,
        SemanticProgramIdentity, SemanticProgramRevision, SemanticSite, SemanticSiteRef, Target,
        UnOp,
    };

    use super::*;
    use crate::ir::{test_cfg_block, BasicBlock, RtlEmitter};

    #[derive(Default)]
    struct CfgRecorder {
        actions: ActionRecorder,
        capabilities: Option<crate::ir::ReplayCapabilities>,
        accepts_incomplete: bool,
        created: Vec<(BlockId, u64)>,
        provisional: Vec<BlockId>,
        entry: Option<BlockId>,
        positions: Vec<BlockId>,
        current: Option<BlockId>,
        terminators: Vec<(BlockId, ReplayedTerminator<BlockId, ValueRef>)>,
        unwinds: Vec<(BlockId, BlockId)>,
        unwind_action_counts: Vec<usize>,
        bundles: Vec<crate::ir::OrderedBundle>,
        origin_declarations: Vec<(
            BlockId,
            usize,
            BTreeMap<crate::ir::EventId, crate::ir::OriginId>,
        )>,
        origin_kinds: Vec<Vec<crate::ir::OriginNodeKind>>,
        active_site_changes: Vec<Option<SemanticSite>>,
        current_terminal_site: Option<SemanticSite>,
        terminator_semantic_sites: Vec<Option<SemanticSite>>,
    }

    #[test]
    fn a_late_monitor_clear_is_rejected_before_any_cfg_mutation() {
        let mut initial = RtlEmitter::new();
        let value = initial.imm(42, 64);
        initial.write_reg(RegisterDesc::physical(0, 1, 64), value);
        let mut clear = RtlEmitter::new();
        clear.clear_reservation(architectura_core::ReservationId(0));
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments = vec![
            initial.finish_legacy(ControlEffect::FallThrough),
            clear.finish_legacy(ControlEffect::FallThrough),
        ];
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let mut sink = CfgRecorder::default();
        assert!(matches!(
            function.replay_cfg(&mut sink),
            Err(FunctionReplayError::Fragment {
                fragment: 1,
                source: ReplayError::BackendCapability(_),
                ..
            })
        ));
        assert!(sink.created.is_empty());
        assert!(sink.actions.actions.is_empty());
        assert!(sink.active_site_changes.is_empty());
    }

    #[test]
    fn a_late_guest_policy_is_rejected_before_any_cfg_mutation() {
        let mut initial = RtlEmitter::new();
        let value = initial.imm(42, 64);
        initial.write_reg(RegisterDesc::physical(0, 1, 64), value);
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
            initial.finish_legacy(ControlEffect::FallThrough),
            access.finish_legacy(ControlEffect::FallThrough),
        ];
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let mut sink = CfgRecorder::default();
        assert!(matches!(
            function.replay_cfg(&mut sink),
            Err(FunctionReplayError::Fragment {
                fragment: 1,
                source: ReplayError::BackendCapability(_),
                ..
            })
        ));
        assert!(sink.created.is_empty());
        assert!(sink.actions.actions.is_empty());
        assert!(sink.active_site_changes.is_empty());
    }

    #[test]
    fn a_late_guarded_fragment_is_rejected_before_creating_any_cfg_blocks() {
        let mut initial = RtlEmitter::new();
        let reg = RegisterDesc::physical(0, 1, 64);
        let value = initial.imm(42, 64);
        initial.write_reg(reg, value);
        let mut guarded = RtlEmitter::new();
        let value = guarded.imm(7, 64);
        let predicate = guarded.imm(0, 1);
        guarded.write_reg_cond_with_policy(
            reg,
            value,
            predicate,
            architectura_core::RegisterWritePolicy::Default,
        );
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments = vec![
            initial.finish_legacy(ControlEffect::FallThrough),
            guarded.finish_legacy(ControlEffect::FallThrough),
        ];
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let mut sink = CfgRecorder::default();
        assert!(matches!(
            function.replay_cfg(&mut sink),
            Err(FunctionReplayError::Fragment {
                fragment: 1,
                source: ReplayError::BackendCapability(_),
                ..
            })
        ));
        assert!(sink.created.is_empty());
        assert!(sink.positions.is_empty());
        assert!(sink.actions.actions.is_empty());
        assert!(sink.active_site_changes.is_empty());
    }

    impl IrEmitter for CfgRecorder {
        type Value = ValueRef;

        fn set_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
            self.active_site_changes
                .push(site.map(SemanticSiteRef::to_owned));
            self.actions.set_semantic_site(site);
        }

        fn set_terminal_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
            self.current_terminal_site = site.map(SemanticSiteRef::to_owned);
            self.actions.set_terminal_semantic_site(site);
        }

        fn temp(&mut self, bits: u16) -> Self::Value {
            self.actions.temp(bits)
        }

        fn choice(&mut self, request: ChoiceRequest) -> Self::Value {
            self.actions.choice(request)
        }

        fn imm(&mut self, value: u64, bits: u16) -> Self::Value {
            self.actions.imm(value, bits)
        }

        fn reg(&mut self, reg: RegisterDesc) -> Self::Value {
            self.actions.reg(reg)
        }

        fn binop(&mut self, op: BinOp, a: Self::Value, b: Self::Value, bits: u16) -> Self::Value {
            self.actions.binop(op, a, b, bits)
        }

        fn unop(&mut self, op: UnOp, a: Self::Value, bits: u16) -> Self::Value {
            self.actions.unop(op, a, bits)
        }

        fn compare(&mut self, op: CmpOp, a: Self::Value, b: Self::Value) -> Self::Value {
            self.actions.compare(op, a, b)
        }

        fn zext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
            self.actions.zext(value, to_bits)
        }

        fn sext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
            self.actions.sext(value, to_bits)
        }

        fn trunc(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
            self.actions.trunc(value, to_bits)
        }

        fn load(
            &mut self,
            addr: Self::Value,
            request: architectura_core::MemoryAccessRequest,
        ) -> Self::Value {
            self.actions.load(addr, request)
        }

        fn store(
            &mut self,
            addr: Self::Value,
            value: Self::Value,
            request: architectura_core::MemoryAccessRequest,
        ) {
            self.actions.store(addr, value, request);
        }

        fn write_reg(&mut self, reg: RegisterDesc, value: Self::Value) {
            self.actions.write_reg(reg, value);
        }

        fn select(
            &mut self,
            cond: Self::Value,
            if_true: Self::Value,
            if_false: Self::Value,
        ) -> Self::Value {
            self.actions.select(cond, if_true, if_false)
        }

        fn opaque_intrinsic(
            &mut self,
            descriptor: architectura_core::OpaqueIntrinsic,
            args: &[Self::Value],
        ) -> smallvec::SmallVec<[Self::Value; 4]> {
            self.actions.opaque_intrinsic(descriptor, args)
        }

        fn intrinsic(&mut self, name: &str, args: &[Self::Value], clobbers: &[RegisterId]) {
            self.actions.intrinsic(name, args, clobbers);
        }

        fn volatile_intrinsic(
            &mut self,
            name: &str,
            args: &[Self::Value],
            clobbers: &[RegisterId],
        ) {
            self.actions.volatile_intrinsic(name, args, clobbers);
        }

        fn intrinsic_value(&mut self, name: &str, args: &[Self::Value], bits: u16) -> Self::Value {
            self.actions.intrinsic_value(name, args, bits)
        }

        fn fault(&mut self, kind: FaultKind) {
            self.actions.fault(kind);
        }

        fn fp_binop(&mut self, op: FpOp, a: Self::Value, b: Self::Value, bits: u16) -> Self::Value {
            self.actions.fp_binop(op, a, b, bits)
        }

        fn atomic_rmw(
            &mut self,
            op: AtomicOp,
            addr: Self::Value,
            value: Self::Value,
            event: MemoryEventContract<Self::Value>,
        ) -> Self::Value {
            self.actions.atomic_rmw(op, addr, value, event)
        }

        fn fence(&mut self, request: FenceRequest) {
            self.actions.fence(request);
        }
    }

    impl FunctionReplaySink for CfgRecorder {
        type Block = BlockId;

        fn replay_capabilities(&self) -> crate::ir::ReplayCapabilities {
            self.capabilities.unwrap_or(crate::ir::ReplayCapabilities {
                context_cloned_blocks: true,
                exceptional_control: true,
                cross_fragment_transactions: true,
                progressive_exceptional_state: true,
                permitted_memory_subset_exceptional_state: true,
                unknown_nonfaulting_memory_exceptional_state: false,
                unknown_register_exceptional_state: false,
                canonical_prefix_progress: true,
                instruction_execution_choice_groups: false,
            })
        }

        fn accepts_incomplete_function_snapshots(&self) -> bool {
            self.accepts_incomplete
        }

        fn create_block(&mut self, id: BlockId, start_address: u64) -> Self::Block {
            self.created.push((id, start_address));
            id
        }

        fn declare_provisional_block(&mut self, block: &Self::Block) {
            self.provisional.push(*block);
        }

        fn set_entry(&mut self, block: &Self::Block) {
            self.entry = Some(*block);
        }

        fn declare_ordered_bundle(&mut self, bundle: &crate::ir::OrderedBundle) {
            self.bundles.push(bundle.clone());
        }

        fn declare_fragment_origins(
            &mut self,
            block: &Self::Block,
            fragment: usize,
            graph: &crate::ir::OriginGraph,
            events: &BTreeMap<crate::ir::EventId, crate::ir::OriginId>,
        ) {
            self.origin_declarations
                .push((*block, fragment, events.clone()));
            self.origin_kinds.push(
                events
                    .values()
                    .map(|origin| graph.node(*origin).unwrap().kind.clone())
                    .collect(),
            );
        }

        fn position_at_block(&mut self, block: &Self::Block) {
            self.current = Some(*block);
            self.positions.push(*block);
        }

        fn emit_terminator(&mut self, terminator: ReplayedTerminator<Self::Block, Self::Value>) {
            self.terminator_semantic_sites
                .push(self.current_terminal_site.clone());
            self.terminators.push((self.current.unwrap(), terminator));
        }

        fn unwind_edge(
            &mut self,
            from: &Self::Block,
            to: &Self::Block,
            _edge: crate::ir::ExceptionalEdge,
            _memory: &crate::ir::ExceptionalMemoryState,
        ) {
            self.unwinds.push((*from, *to));
            self.unwind_action_counts.push(self.actions.actions.len());
        }

        fn begin_transaction_region(
            &mut self,
            _block: &Self::Block,
            _region: crate::ir::TransactionRegionId,
            _model: architectura_core::TransactionModel,
        ) {
        }

        fn end_transaction_region(
            &mut self,
            _block: &Self::Block,
            _region: crate::ir::TransactionRegionId,
        ) {
        }
    }

    fn cfg_replay_site(op: u32) -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "ir.cfg-replay-provenance",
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

    fn repeat_site(role: InstructionExecutionRole, unrelated: bool) -> SemanticSite {
        let mut path = vec![SemanticPathElement::Op(u32::from(unrelated))];
        match role {
            InstructionExecutionRole::Root => {}
            InstructionExecutionRole::RepeatBody => path.extend([
                SemanticPathElement::RepBody,
                SemanticPathElement::ImplicitTerminal,
            ]),
            InstructionExecutionRole::RepeatLatch => {
                path.extend([SemanticPathElement::RepLatch, SemanticPathElement::Op(0)])
            }
        }
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "ir.cfg-repeat-parent",
                SemanticProgramRevision::new(1),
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

    fn grouped_repeat_function(unrelated_body_parent: bool) -> Function {
        static EMPTY: SemProgram = SemProgram::new(0, &[]);
        let group = InstructionExecutionGroupId::new(0x71);
        let parent = repeat_site(InstructionExecutionRole::Root, false);

        let mut root_emitter = RtlEmitter::new();
        root_emitter.set_instruction_execution_root(group);
        root_emitter.set_terminal_semantic_site(Some(parent.as_ref()));
        let condition = root_emitter.imm(1, 1);
        let root = root_emitter.finish_legacy(ControlEffect::Rep {
            cond: condition,
            body: &EMPTY,
            latch: &EMPTY,
            entry: SemEntry::native("CFG_REPEAT_REPLAY"),
        });

        let mut body_emitter = RtlEmitter::new();
        body_emitter
            .continue_repeat_instruction_execution(&root, InstructionExecutionRole::RepeatBody)
            .unwrap();
        let body_terminal =
            repeat_site(InstructionExecutionRole::RepeatBody, unrelated_body_parent);
        body_emitter.set_terminal_semantic_site(Some(body_terminal.as_ref()));
        let body = body_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut latch_emitter = RtlEmitter::new();
        latch_emitter
            .continue_repeat_instruction_execution(&root, InstructionExecutionRole::RepeatLatch)
            .unwrap();
        let latch_terminal = repeat_site(InstructionExecutionRole::RepeatLatch, false);
        latch_emitter.set_terminal_semantic_site(Some(latch_terminal.as_ref()));
        let latch_condition = latch_emitter.imm(1, 1);
        let latch = latch_emitter.finish_legacy(ControlEffect::LoopLatch {
            cond: latch_condition,
        });

        let mut root_block = BasicBlock::new(BlockId(0), 0x1000);
        root_block.fragments.push(root);
        root_block.terminator = Terminator::Jump(test_cfg_block(BlockId(1)));
        let mut repeat_block = BasicBlock::new(BlockId(1), 0x1001);
        repeat_block.fragments.extend([body, latch]);
        repeat_block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(root_block);
        function.insert_block(repeat_block);
        function
    }

    #[test]
    fn incomplete_cfg_replay_requires_explicit_sink_opt_in() {
        let mut function = Function::new(BlockId(0));
        function.insert_provisional_block(BasicBlock::new(BlockId(0), 0x1000));
        function.validate().unwrap();

        let mut executable_by_default = CfgRecorder::default();
        assert!(matches!(
            function.replay_cfg(&mut executable_by_default),
            Err(FunctionReplayError::InvalidFunction(
                FunctionError::IncompleteFunction
            ))
        ));
        assert!(executable_by_default.created.is_empty());

        let mut diagnostic = CfgRecorder {
            accepts_incomplete: true,
            ..CfgRecorder::default()
        };
        function.replay_cfg(&mut diagnostic).unwrap();
        assert_eq!(diagnostic.created, [(BlockId(0), 0x1000)]);
        assert_eq!(diagnostic.provisional, [BlockId(0)]);
    }

    #[test]
    fn grouped_repeat_exact_parent_validates_and_replays_empty_body() {
        let mut function = grouped_repeat_function(false);
        function.mark_complete().unwrap();

        let mut sink = CfgRecorder::default();
        function.replay_cfg(&mut sink).unwrap();
        assert_eq!(sink.created.len(), 2);
        assert_eq!(sink.terminators.len(), 2);
    }

    #[test]
    fn raw_replay_orders_an_unreachable_repeat_root_before_lower_id_children() {
        let template = grouped_repeat_function(false);
        let mut root = template.block(BlockId(0)).unwrap().clone();
        root.id = BlockId(10);
        root.terminator = Terminator::Jump(test_cfg_block(BlockId(5)));
        let mut children = template.block(BlockId(1)).unwrap().clone();
        children.id = BlockId(5);
        let mut entry = BasicBlock::new(BlockId(0), 0x9000);
        entry.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        for block in [children, root, entry] {
            function.insert_block(block);
        }
        function.mark_complete().unwrap();

        let mut sink = CfgRecorder::default();
        function.replay_cfg(&mut sink).unwrap();

        assert_eq!(sink.positions, [BlockId(0), BlockId(10), BlockId(5)]);
    }

    #[test]
    fn grouped_repeat_unrelated_parent_rejects_before_block_creation() {
        let function = grouped_repeat_function(true);
        assert!(matches!(
            function.validate(),
            Err(FunctionError::MismatchedInstructionExecutionAncestry {
                group,
                role: InstructionExecutionRole::RepeatBody,
                child_block: BlockId(1),
                child_fragment: 0,
                event: crate::ir::EventId::TERMINAL,
                ..
            }) if group == InstructionExecutionGroupId::new(0x71)
        ));

        let mut sink = CfgRecorder::default();
        assert!(matches!(
            function.replay_cfg(&mut sink),
            Err(FunctionReplayError::InvalidFunction(
                FunctionError::MismatchedInstructionExecutionAncestry { .. }
            ))
        ));
        assert!(sink.created.is_empty());
        assert!(sink.actions.actions.is_empty());
    }

    #[test]
    fn cfg_replay_scopes_event_and_terminal_sites_and_clears_empty_blocks() {
        let action_site = cfg_replay_site(1);
        let terminal_site = cfg_replay_site(2);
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

        let mut sink = CfgRecorder::default();
        function.replay_cfg(&mut sink).unwrap();
        assert!(sink
            .active_site_changes
            .iter()
            .any(|site| site.as_ref() == Some(&action_site)));
        assert_eq!(
            sink.terminator_semantic_sites,
            vec![Some(terminal_site), None]
        );
        assert_eq!(sink.current_terminal_site, None);
        assert_eq!(sink.active_site_changes.last(), Some(&None));
    }

    #[test]
    fn cfg_persistent_choice_plan_and_environment_fail_before_block_creation() {
        let request = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::ExecutionSession,
            Some(ChoiceKey::new(0x71)),
            ChoiceDomain::Any,
        );
        let mut first = RtlEmitter::new();
        let _dead_first = first.choice(request.resolve(8));
        let mut second = RtlEmitter::new();
        let _dead_second = second.choice(request.resolve(16));
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block
            .fragments
            .push(first.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Return { target: None };
        let mut unreachable = BasicBlock::new(BlockId(1), 0x2000);
        unreachable
            .fragments
            .push(second.finish_legacy(ControlEffect::FallThrough));
        unreachable.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.insert_block(unreachable);

        assert!(matches!(
            function.persistent_choice_plan(),
            Err(FunctionError::IncompatiblePersistentChoice {
                scope: ChoiceScope::ExecutionSession,
                key,
                first_block: BlockId(0),
                first_fragment: 0,
                second_block: BlockId(1),
                second_fragment: 0,
                ..
            }) if key == ChoiceKey::new(0x71)
        ));
        let mut sink = CfgRecorder::default();
        assert!(matches!(
            function.replay_cfg(&mut sink),
            Err(FunctionReplayError::InvalidFunction(
                FunctionError::IncompatiblePersistentChoice { .. }
            ))
        ));
        assert!(sink.created.is_empty());

        let mut source = RtlEmitter::new();
        let _dead = source.choice(request.resolve(8));
        let profile_two = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::MachineProfile,
            Some(ChoiceKey::new(2)),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let profile_one = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::MachineProfile,
            Some(ChoiceKey::new(1)),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let _dead_profile_two = source.choice(profile_two);
        let _dead_profile_one = source.choice(profile_one);
        let _duplicate = source.choice(request.resolve(8));
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block
            .fragments
            .push(source.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let plan = function.persistent_choice_plan().unwrap();
        assert_eq!(plan.len(), 3);
        assert_eq!(
            plan.iter()
                .map(|request| (request.scope, request.correlation.unwrap()))
                .collect::<Vec<_>>(),
            vec![
                (ChoiceScope::ExecutionSession, ChoiceKey::new(0x71)),
                (ChoiceScope::MachineProfile, ChoiceKey::new(1)),
                (ChoiceScope::MachineProfile, ChoiceKey::new(2)),
            ]
        );

        let mut sink = CfgRecorder::default();
        assert!(matches!(
            function.replay_cfg(&mut sink),
            Err(FunctionReplayError::PersistentChoiceBinding(
                ChoiceBindingError::MissingEnvironment {
                    scope: ChoiceScope::ExecutionSession,
                    key,
                }
            )) if key == ChoiceKey::new(0x71)
        ));
        assert!(sink.created.is_empty());
        assert!(sink.actions.actions.is_empty());
    }

    #[test]
    fn fragment_replay_can_retain_named_values() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(0x42, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut recorder = ActionRecorder::new();
        let replayed = fragment.replay_with_values(&mut recorder).unwrap();
        assert_eq!(
            replayed.value(value).unwrap(),
            ValueRef::Imm {
                value: 0x42,
                bits: 8
            }
        );
        assert_eq!(
            replayed.control().kind(),
            architectura_core::ControlTransferKind::Fallthrough
        );

        let mut recorder = ActionRecorder::new();
        assert_eq!(
            fragment.replay(&mut recorder).unwrap().kind(),
            architectura_core::ControlTransferKind::Fallthrough
        );
    }

    #[test]
    fn cfg_replay_declares_complete_ordered_bundle_metadata() {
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
            taken: crate::ir::test_cfg_direct(0xa000),
            fallthrough: crate::ir::test_cfg_direct(0xb000),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function
            .attach_delay_slot_bundle(
                crate::ir::OrderedBundleId(11),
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

        let mut sink = CfgRecorder::default();
        function.replay_cfg(&mut sink).unwrap();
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
    }

    #[test]
    fn cfg_replay_preserves_single_fragment_compound_member_contract() {
        let operation_site = cfg_replay_site(0);
        let memory_site = cfg_replay_site(1);
        let completion_site = cfg_replay_site(2);
        let mut emitter = RtlEmitter::new();
        emitter.set_source_address(0x9100);
        emitter.set_semantic_site(Some(operation_site.as_ref()));
        let address = emitter.imm(0x8000, 64);
        let value = emitter.imm(0xfeed_face, 64);
        emitter.set_semantic_site(Some(memory_site.as_ref()));
        emitter.store(address, value, crate::ir::test_memory_request(64));
        emitter.set_semantic_site(Some(completion_site.as_ref()));
        let stack = emitter.imm(0x7ff8, 64);
        emitter.write_reg(RegisterDesc::physical(0, 1, 64), stack);
        emitter.set_semantic_site(None);
        emitter.commit_effects();
        emitter.set_terminal_semantic_site(Some(completion_site.as_ref()));
        let fragment = emitter.finish_legacy(ControlEffect::Call {
            target: Target::direct(0xa100),
            return_to: 0x9105,
        });

        let mut block = BasicBlock::new(BlockId(0), 0x9100);
        block.fragments.push(fragment);
        block.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0xa100),
            continuation: Some(crate::ir::test_cfg_direct(0x9105)),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        let spec = architectura_core::CompoundInstructionSpec {
            members: vec![
                architectura_core::CompoundMemberSpec::new(
                    architectura_core::CompoundMemberRole::Operation { index: 0 },
                    0,
                    0,
                ),
                architectura_core::CompoundMemberSpec::new(
                    architectura_core::CompoundMemberRole::MemoryAccess { index: 0 },
                    1,
                    1,
                ),
                architectura_core::CompoundMemberSpec::new(
                    architectura_core::CompoundMemberRole::Completion,
                    2,
                    2,
                ),
            ],
        };
        function
            .attach_compound_bundle(
                crate::ir::OrderedBundleId(12),
                crate::ir::BundleMemberSite {
                    block: BlockId(0),
                    fragment: 0,
                },
                &spec,
            )
            .unwrap();
        function.mark_complete().unwrap();

        let expected = function
            .ordered_bundle(crate::ir::OrderedBundleId(12))
            .unwrap()
            .clone();
        assert_eq!(
            expected
                .members
                .iter()
                .flat_map(|member| member.events.iter())
                .count(),
            function.blocks()[&BlockId(0)].fragments[0].events().count()
        );

        let mut sink = CfgRecorder::default();
        function.replay_cfg(&mut sink).unwrap();
        assert_eq!(sink.bundles, vec![expected]);
        assert!(sink
            .origin_kinds
            .iter()
            .flatten()
            .all(|kind| matches!(kind, crate::ir::OriginNodeKind::BundleMember { .. })));
    }

    #[test]
    fn cfg_replay_preserves_values_effect_order_terminators_and_unwind() {
        let mut predicate_emitter = RtlEmitter::new();
        let addr = predicate_emitter.imm(0x1000, 64);
        let stored = predicate_emitter.imm(7, 32);
        predicate_emitter.store(addr, stored, crate::ir::test_memory_request(32));
        let left = predicate_emitter.imm(3, 32);
        let right = predicate_emitter.imm(3, 32);
        let condition = predicate_emitter.compare(CmpOp::Eq, left, right);
        let mut predicate = predicate_emitter.finish_legacy(ControlEffect::FallThrough);
        predicate.transaction = architectura_core::TransactionModel::PermittedMemorySubset;

        let mut return_emitter = RtlEmitter::new();
        let reg = RegisterDesc::physical(0, 1, 64);
        let result = return_emitter.imm(9, 64);
        return_emitter.write_reg(reg, result);
        let return_target = return_emitter.imm(0xfeed, 64);
        let return_fragment = return_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(predicate);
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        entry.exceptional_edges.push(crate::ir::ExceptionalEdge {
            site: crate::ir::ExceptionalSite {
                block: BlockId(0),
                fragment: 0,
                event: crate::ir::EventId(2),
            },
            priority: crate::ir::ExceptionPriority(9),
            kind: None,
            target: BlockId(2),
        });
        entry.exceptional_edges.push(crate::ir::ExceptionalEdge {
            site: crate::ir::ExceptionalSite {
                block: BlockId(0),
                fragment: 0,
                event: crate::ir::EventId(2),
            },
            priority: crate::ir::ExceptionPriority(1),
            kind: None,
            target: BlockId(1),
        });

        let mut taken = BasicBlock::new(BlockId(1), 0x1010);
        taken.fragments.push(return_fragment);
        taken.terminator = Terminator::Return {
            target: Some(BlockValue {
                fragment: 0,
                value: return_target,
            }),
        };

        let trap_kind = FaultKind::software("test.trap");
        let trap = ControlTrap::new(
            trap_kind,
            architectura_core::TrapPayload::Immediate(
                architectura_core::TrapImmediate::try_new(
                    architectura_core::TrapImmediateRole::Vector,
                    3,
                    8,
                    architectura_core::TrapImmediateSource::Implicit,
                )
                .unwrap(),
            ),
        );
        let mut fallthrough = BasicBlock::new(BlockId(2), 0x1020);
        fallthrough.terminator = Terminator::Trap { trap };

        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(taken);
        function.insert_block(fallthrough);
        function.mark_complete().unwrap();

        let mut unsupported = CfgRecorder {
            capabilities: Some(crate::ir::ReplayCapabilities::none()),
            ..CfgRecorder::default()
        };
        assert!(matches!(
            function.replay_cfg(&mut unsupported),
            Err(FunctionReplayError::UnsupportedCapabilities(ref missing))
                if missing.contains(
                    &crate::ir::ReplayCapability::PermittedMemorySubsetExceptionalState
                )
        ));
        assert!(
            unsupported.created.is_empty(),
            "preflight must not mutate sink"
        );

        let mut sink = CfgRecorder::default();
        function.replay_cfg(&mut sink).unwrap();

        assert_eq!(
            sink.created,
            vec![
                (BlockId(0), 0x1000),
                (BlockId(1), 0x1010),
                (BlockId(2), 0x1020)
            ]
        );
        assert_eq!(sink.entry, Some(BlockId(0)));
        assert_eq!(sink.positions, vec![BlockId(0), BlockId(2), BlockId(1)]);
        assert_eq!(
            sink.unwinds,
            vec![(BlockId(0), BlockId(1)), (BlockId(0), BlockId(2))]
        );
        assert_eq!(
            sink.unwind_action_counts,
            vec![0, 0],
            "unwind is declared before the block's faulting effects"
        );

        assert!(matches!(
            sink.actions.actions[0],
            SemanticAction::Store { .. }
        ));
        assert!(matches!(
            sink.actions.actions[1],
            SemanticAction::Compare { .. }
        ));
        assert!(matches!(
            sink.actions.actions[2],
            SemanticAction::WriteReg { .. }
        ));

        let entry_terminator = &sink
            .terminators
            .iter()
            .find(|(block, _)| *block == BlockId(0))
            .unwrap()
            .1;
        match entry_terminator {
            ReplayedTerminator::Branch {
                condition: Some(ValueRef::Temp(0)),
                taken:
                    ReplayedTarget::Block {
                        block: BlockId(1), ..
                    },
                fallthrough:
                    ReplayedTarget::Block {
                        block: BlockId(2), ..
                    },
            } => {}
            other => panic!("unexpected entry terminator: {other:?}"),
        }
        let return_terminator = &sink
            .terminators
            .iter()
            .find(|(block, _)| *block == BlockId(1))
            .unwrap()
            .1;
        match return_terminator {
            ReplayedTerminator::Return {
                target:
                    Some(ValueRef::Imm {
                        value: 0xfeed,
                        bits: 64,
                    }),
            } => {}
            other => panic!("unexpected return terminator: {other:?}"),
        }
        let trap_terminator = &sink
            .terminators
            .iter()
            .find(|(block, _)| *block == BlockId(2))
            .unwrap()
            .1;
        assert!(matches!(
            trap_terminator,
            ReplayedTerminator::Trap { trap: replayed } if *replayed == trap
        ));
    }

    #[test]
    fn cfg_replay_retains_unmaterialized_indirect_target() {
        let mut block = BasicBlock::new(BlockId(0), 0x2000);
        block.terminator = Terminator::Jump(CfgTarget::Indirect {
            value: None,
            context: crate::ir::test_decode_edge_with(
                architectura_core::DecodeTransitionIntent::Dynamic,
                None,
                Some(crate::x86::PROT32),
            ),
        });
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);

        let mut sink = CfgRecorder {
            accepts_incomplete: true,
            ..CfgRecorder::default()
        };
        function.replay_cfg(&mut sink).unwrap();
        assert!(matches!(
            sink.terminators[0].1,
            ReplayedTerminator::Jump(ReplayedTarget::Indirect {
                value: None,
                ref context,
            })
                if context.intent() == architectura_core::DecodeTransitionIntent::Dynamic
        ));
    }

    #[test]
    fn cfg_replay_preserves_external_call_continuation() {
        let mut block = BasicBlock::new(BlockId(0), 0x3000);
        block.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0x4000),
            continuation: Some(crate::ir::test_cfg_direct(0x3005)),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let mut sink = CfgRecorder::default();
        function.replay_cfg(&mut sink).unwrap();
        assert!(matches!(
            sink.terminators[0].1,
            ReplayedTerminator::Call {
                target: ReplayedTarget::Direct {
                    va: 0x4000,
                    ref context,
                },
                continuation: Some(ReplayedTarget::Direct {
                    va: 0x3005,
                    context: ref continuation_context,
                }),
            } if context.intent() == architectura_core::DecodeTransitionIntent::Preserve
                && continuation_context.intent()
                    == architectura_core::DecodeTransitionIntent::Preserve
        ));
    }
}
