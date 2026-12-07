use std::collections::{BTreeMap, BTreeSet};

use architectura_core::{
    ArchManifest, OpaqueIntrinsic, OpaqueRegisterEffectKind, OpaqueRegisterTarget, RegisterRole,
};

use crate::ir::register::{clobber_parent, clobbered_parents, register_write_view};
use crate::ir::{
    register_view, BlockId, Completion, EventSite, Function, FunctionError, Node, ParentReg,
    WriteKind,
};

type ClobberDefs =
    BTreeMap<(EventSite, usize), (OpaqueRegisterTarget, BTreeMap<ParentReg, SsaValue>)>;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SsaValue(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
/// Transient vector-index location used by register-SSA construction. This is
/// deliberately not an architectural effect/fault identity; use
/// [`crate::ir::EventSite`] for locations that must survive structural rewrites.
pub struct NodeSite {
    pub block: BlockId,
    pub fragment: usize,
    pub node: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum SsaEdgeKind {
    Normal,
    CallReturn,
    Unwind,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SsaEdge {
    pub from: BlockId,
    pub to: BlockId,
    pub kind: SsaEdgeKind,
    pub site: Option<crate::ir::ExceptionalSite>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum SsaIncoming {
    Root(BlockId),
    Edge(SsaEdge),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SsaDefSite {
    Root(BlockId),
    ResetEdge(SsaEdge),
    Write(EventSite),
    Clobber {
        site: EventSite,
        index: usize,
    },
    /// UNKNOWN on the exceptional edge, independent of successful-path writes.
    PreciseLoadFault(EventSite),
    Phi(BlockId),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SsaValueInfo {
    pub reg: ParentReg,
    pub site: SsaDefSite,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RegisterPhi {
    pub reg: ParentReg,
    pub output: SsaValue,
    pub inputs: BTreeMap<SsaIncoming, SsaValue>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegisterWriteSsa {
    pub reg: ParentReg,
    pub output: SsaValue,
    /// The preserved parent version for merging writes and the false side of
    /// every guarded write, including full replacements and zero extensions.
    pub prior: Option<SsaValue>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RegisterClobberSsa {
    pub declared: OpaqueRegisterTarget,
    pub outputs: BTreeMap<ParentReg, SsaValue>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RegisterSsa {
    pub values: Vec<SsaValueInfo>,
    pub phis: BTreeMap<BlockId, Vec<RegisterPhi>>,
    pub reads: BTreeMap<NodeSite, SsaValue>,
    pub writes: BTreeMap<EventSite, RegisterWriteSsa>,
    pub clobbers: BTreeMap<(EventSite, usize), RegisterClobberSsa>,
    pub entry_state: BTreeMap<BlockId, BTreeMap<ParentReg, SsaValue>>,
    pub exit_state: BTreeMap<BlockId, BTreeMap<ParentReg, SsaValue>>,
}

impl RegisterSsa {
    pub fn build(function: &Function, arch: &ArchManifest) -> Result<Self, FunctionError> {
        if function.completion != Completion::Complete {
            return Err(FunctionError::IncompleteFunction);
        }
        function.validate()?;
        Self::build_prevalidated(function, arch)
    }

    /// [`Self::build`] for a function the caller validated, or that a
    /// transaction validates before publishing anything derived from it.
    pub(crate) fn build_prevalidated(
        function: &Function,
        arch: &ArchManifest,
    ) -> Result<Self, FunctionError> {
        if function.completion != Completion::Complete {
            return Err(FunctionError::IncompleteFunction);
        }
        // A materialized indirect selector makes the transfer executable, but
        // it does not close the set of blocks that may be entered. Treat such
        // a CFG as open-world: an indirect re-entry can otherwise be omitted
        // from a phi and make one explicit predecessor look constant.
        if let Some((&id, _)) = function
            .blocks
            .iter()
            .find(|(_, block)| block.terminator.has_indirect_target())
        {
            return Err(FunctionError::UnresolvedIndirectTarget(id));
        }
        // `incoming_sources` derives predecessor edges from `successors()`,
        // which reports only a call's continuation. A callee that is itself a
        // block in this function would therefore contribute no phi input and
        // let a read fold to a value that only one path delivers. Reject the
        // shape as register-SSA replay already does.
        for (&id, block) in &function.blocks {
            if matches!(
                block.terminator,
                crate::ir::Terminator::Call {
                    target: crate::ir::CfgTarget::Block { .. },
                    ..
                }
            ) {
                return Err(FunctionError::UnsupportedBlockCall(id));
            }
        }
        let file = &arch.register_file;
        let mut values = Vec::new();
        let mut vars = BTreeSet::new();
        let mut declared_registers = BTreeSet::new();
        for block in function.blocks.values() {
            for fragment in &block.fragments {
                for node in &fragment.nodes {
                    match node {
                        Node::ReadReg { reg, .. }
                        | Node::WriteReg { reg, .. }
                        | Node::WriteRegCond { reg, .. } => {
                            vars.insert(register_view(*reg, file).parent);
                        }
                        Node::Intrinsic { descriptor, .. }
                        | Node::IntrinsicMulti { descriptor, .. } => {
                            declared_registers.extend(descriptor.explicit_register_clobbers());
                            declared_registers.extend(descriptor.explicitly_read_registers());
                        }
                        _ => {
                            if let Some(destinations) = node.aarch64_load_fault_destinations() {
                                vars.extend(
                                    destinations
                                        .registers()
                                        .map(|reg| register_view(reg, file).parent),
                                );
                            }
                        }
                    }
                }
            }
        }
        vars.extend(
            declared_registers
                .iter()
                .map(|&id| clobber_parent(id, file)),
        );
        if function.blocks.values().any(|block| {
            block.fragments.iter().any(|fragment| {
                fragment.nodes.iter().any(|node| {
                    node.intrinsic_descriptor().is_some_and(|descriptor| {
                        descriptor.clobbers_all_registers()
                            || descriptor.clobbers_all_flags()
                            || descriptor.clobbers_all_architectural_state()
                    })
                })
            })
        }) {
            vars.extend(crate::ir::register::manifest_parent_registers(file));
        }

        let mut fresh = |reg: ParentReg, site: SsaDefSite| {
            let value = SsaValue(values.len() as u32);
            values.push(SsaValueInfo { reg, site });
            value
        };

        let incoming_sources = incoming_sources(function);
        let mut root_values = BTreeMap::new();
        for &block in function.blocks.keys() {
            for &reg in &vars {
                root_values.insert((block, reg), fresh(reg, SsaDefSite::Root(block)));
            }
        }
        let reset_edges: BTreeSet<_> = incoming_sources
            .values()
            .flatten()
            .filter_map(|source| match source {
                SsaIncoming::Edge(edge) if matches!(edge.kind, SsaEdgeKind::CallReturn) => {
                    Some(*edge)
                }
                SsaIncoming::Root(_) | SsaIncoming::Edge(_) => None,
            })
            .collect();
        let mut reset_values = BTreeMap::new();
        for edge in reset_edges {
            for &reg in &vars {
                reset_values.insert((edge, reg), fresh(reg, SsaDefSite::ResetEdge(edge)));
            }
        }

        let mut write_defs = BTreeMap::new();
        let mut clobber_defs = BTreeMap::new();
        let mut fault_defs = BTreeMap::new();
        for (&block_id, block) in &function.blocks {
            let exceptional_sites: BTreeSet<_> = block
                .exceptional_edges
                .iter()
                .map(|edge| edge.site)
                .collect();
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                for (event, node) in fragment.nodes_with_ids() {
                    let site = EventSite {
                        block: block_id,
                        fragment: fragment_index,
                        event,
                    };
                    if exceptional_sites.contains(&site)
                        && let Some(destinations) = node.aarch64_load_fault_destinations()
                    {
                        let definitions = destinations
                            .registers()
                            .map(|reg| {
                                let parent = register_view(reg, file).parent;
                                (parent, fresh(parent, SsaDefSite::PreciseLoadFault(site)))
                            })
                            .collect();
                        fault_defs.insert(site, definitions);
                    }
                    match node {
                        Node::WriteReg { reg, policy, .. }
                        | Node::WriteRegCond { reg, policy, .. } => {
                            let parent = register_write_view(*reg, file, *policy).parent;
                            write_defs
                                .insert(site, (fresh(parent, SsaDefSite::Write(site)), parent));
                        }
                        Node::Intrinsic { descriptor, .. }
                        | Node::IntrinsicMulti { descriptor, .. } => {
                            for (index, target) in
                                opaque_clobber_targets(descriptor.as_ref()).enumerate()
                            {
                                let outputs = clobbered_target_parents(target, &vars, file)
                                    .into_iter()
                                    .map(|parent| {
                                        (parent, fresh(parent, SsaDefSite::Clobber { site, index }))
                                    })
                                    .collect();
                                clobber_defs.insert((site, index), (target, outputs));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut phi_values: BTreeMap<(BlockId, ParentReg), SsaValue> = BTreeMap::new();
        let mut entry_state: BTreeMap<_, _> = function
            .blocks
            .keys()
            .map(|&block| {
                let state = vars
                    .iter()
                    .copied()
                    .map(|reg| (reg, root_values[&(block, reg)]))
                    .collect();
                (block, state)
            })
            .collect();
        let mut exit_state = entry_state.clone();
        let mut exception_state = BTreeMap::new();

        loop {
            let mut changed = false;
            for (&block_id, block) in &function.blocks {
                let sources = &incoming_sources[&block_id];
                let mut incoming = BTreeMap::new();
                for &reg in &vars {
                    let source_values: Vec<_> = sources
                        .iter()
                        .map(|source| {
                            let value = source_value(
                                *source,
                                reg,
                                &exit_state,
                                &root_values,
                                &reset_values,
                                &exception_state,
                            );
                            (*source, value)
                        })
                        .collect();
                    let distinct: BTreeSet<_> =
                        source_values.iter().map(|(_, value)| *value).collect();
                    let value = if distinct.len() == 1 {
                        *distinct.iter().next().unwrap()
                    } else {
                        *phi_values
                            .entry((block_id, reg))
                            .or_insert_with(|| fresh(reg, SsaDefSite::Phi(block_id)))
                    };
                    incoming.insert(reg, value);
                }
                let (outgoing, exceptional) = scan_states(
                    block_id,
                    block,
                    incoming.clone(),
                    &write_defs,
                    &clobber_defs,
                    &fault_defs,
                );
                if entry_state.get(&block_id) != Some(&incoming) {
                    entry_state.insert(block_id, incoming);
                    changed = true;
                }
                if exit_state.get(&block_id) != Some(&outgoing) {
                    exit_state.insert(block_id, outgoing);
                    changed = true;
                }
                for (site, state) in exceptional {
                    if exception_state.get(&site) != Some(&state) {
                        exception_state.insert(site, state);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut phis: BTreeMap<BlockId, Vec<RegisterPhi>> = BTreeMap::new();
        for ((block, reg), output) in phi_values {
            let inputs = incoming_sources[&block]
                .iter()
                .copied()
                .map(|source| {
                    let value = source_value(
                        source,
                        reg,
                        &exit_state,
                        &root_values,
                        &reset_values,
                        &exception_state,
                    );
                    (source, value)
                })
                .collect();
            phis.entry(block).or_default().push(RegisterPhi {
                reg,
                output,
                inputs,
            });
        }
        for block_phis in phis.values_mut() {
            block_phis.sort_by_key(|phi| phi.reg);
        }

        let mut reads = BTreeMap::new();
        let mut writes = BTreeMap::new();
        let mut clobbers = BTreeMap::new();
        for (&block_id, block) in &function.blocks {
            let mut state = entry_state[&block_id].clone();
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                for (node_index, node) in fragment.nodes.iter().enumerate() {
                    let read_site = NodeSite {
                        block: block_id,
                        fragment: fragment_index,
                        node: node_index,
                    };
                    let effect_site = EventSite {
                        block: block_id,
                        fragment: fragment_index,
                        event: fragment.node_id(node_index).expect("validated fragment"),
                    };
                    match node {
                        Node::ReadReg { reg, .. } => {
                            let parent = register_view(*reg, file).parent;
                            reads.insert(read_site, state[&parent]);
                        }
                        Node::WriteReg { reg, policy, .. }
                        | Node::WriteRegCond { reg, policy, .. } => {
                            let view = register_write_view(*reg, file, *policy);
                            let output = write_defs[&effect_site].0;
                            let prior = (matches!(view.write, WriteKind::Merge)
                                || matches!(node, Node::WriteRegCond { .. }))
                            .then(|| state[&view.parent]);
                            writes.insert(
                                effect_site,
                                RegisterWriteSsa {
                                    reg: view.parent,
                                    output,
                                    prior,
                                },
                            );
                            state.insert(view.parent, output);
                        }
                        Node::Intrinsic { descriptor, .. }
                        | Node::IntrinsicMulti { descriptor, .. } => {
                            for (index, _) in
                                opaque_clobber_targets(descriptor.as_ref()).enumerate()
                            {
                                let (_, outputs) = &clobber_defs[&(effect_site, index)];
                                clobbers.insert(
                                    (effect_site, index),
                                    RegisterClobberSsa {
                                        declared: clobber_defs[&(effect_site, index)].0,
                                        outputs: outputs.clone(),
                                    },
                                );
                                for (&parent, &output) in outputs {
                                    state.insert(parent, output);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        Ok(Self {
            values,
            phis,
            reads,
            writes,
            clobbers,
            entry_state,
            exit_state,
        })
    }
}

fn scan_states(
    block_id: BlockId,
    block: &crate::ir::BasicBlock,
    mut state: BTreeMap<ParentReg, SsaValue>,
    writes: &BTreeMap<EventSite, (SsaValue, ParentReg)>,
    clobbers: &ClobberDefs,
    fault_defs: &BTreeMap<EventSite, BTreeMap<ParentReg, SsaValue>>,
) -> (
    BTreeMap<ParentReg, SsaValue>,
    BTreeMap<crate::ir::ExceptionalSite, BTreeMap<ParentReg, SsaValue>>,
) {
    let exceptional_sites: BTreeSet<_> = block
        .exceptional_edges
        .iter()
        .map(|edge| edge.site)
        .collect();
    let mut exceptional = BTreeMap::new();
    let mut active_region = None;
    let mut checkpoint = state.clone();
    for (fragment_index, fragment) in block.fragments.iter().enumerate() {
        let continues_region =
            fragment.transaction_region.is_some() && fragment.transaction_region == active_region;
        if !continues_region {
            checkpoint = state.clone();
        }
        active_region = fragment.transaction_region;
        for (node_index, node) in fragment.nodes.iter().enumerate() {
            let site = EventSite {
                block: block_id,
                fragment: fragment_index,
                event: fragment.node_id(node_index).expect("validated fragment"),
            };
            if exceptional_sites.contains(&site) {
                let visible = match fragment.transaction {
                    architectura_core::TransactionModel::Restartable
                    | architectura_core::TransactionModel::PermittedMemorySubset
                    | architectura_core::TransactionModel::Aarch64StructuredStore => &checkpoint,
                    architectura_core::TransactionModel::Progressive => &state,
                };
                let mut visible = visible.clone();
                if let Some(definitions) = fault_defs.get(&site) {
                    visible.extend(definitions);
                }
                exceptional.insert(site, visible);
            }
            match node {
                Node::Commit => checkpoint = state.clone(),
                Node::WriteReg { .. } | Node::WriteRegCond { .. } => {
                    let (output, parent) = writes[&site];
                    state.insert(parent, output);
                }
                Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
                    for (index, _) in opaque_clobber_targets(descriptor.as_ref()).enumerate() {
                        for (&parent, &output) in &clobbers[&(site, index)].1 {
                            state.insert(parent, output);
                        }
                    }
                }
                _ => {}
            }
        }
        let terminal_site = crate::ir::EventSite {
            block: block_id,
            fragment: fragment_index,
            event: crate::ir::EventId::TERMINAL,
        };
        if exceptional_sites.contains(&terminal_site) {
            let visible = match fragment.transaction {
                architectura_core::TransactionModel::Restartable
                | architectura_core::TransactionModel::PermittedMemorySubset
                | architectura_core::TransactionModel::Aarch64StructuredStore => &checkpoint,
                architectura_core::TransactionModel::Progressive => &state,
            };
            exceptional.insert(terminal_site, visible.clone());
        }
    }
    (state, exceptional)
}

fn opaque_clobber_targets(
    descriptor: &OpaqueIntrinsic,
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

fn clobbered_target_parents(
    target: OpaqueRegisterTarget,
    vars: &BTreeSet<ParentReg>,
    file: &architectura_core::RegisterFile,
) -> BTreeSet<ParentReg> {
    match target {
        OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => {
            clobbered_parents(register.id, vars, file)
                .into_iter()
                .collect()
        }
        OpaqueRegisterTarget::Storage(register) => clobbered_parents(register, vars, file)
            .into_iter()
            .collect(),
        OpaqueRegisterTarget::AllFlags => vars
            .iter()
            .copied()
            .filter(|parent| parent.id.role == RegisterRole::Flag)
            .collect(),
        OpaqueRegisterTarget::AllRegisters | OpaqueRegisterTarget::AllArchitecturalState => {
            vars.clone()
        }
        _ => vars.clone(),
    }
}

fn incoming_sources(function: &Function) -> BTreeMap<BlockId, Vec<SsaIncoming>> {
    let mut incoming: BTreeMap<_, Vec<_>> = function
        .blocks
        .keys()
        .map(|&block| (block, Vec::new()))
        .collect();
    for (&from, block) in &function.blocks {
        match block.terminator {
            crate::ir::Terminator::Call {
                continuation: Some(crate::ir::CfgTarget::Block { block: to, .. }),
                ..
            } => incoming
                .get_mut(&to)
                .unwrap()
                .push(SsaIncoming::Edge(SsaEdge {
                    from,
                    to,
                    kind: SsaEdgeKind::CallReturn,
                    site: None,
                })),
            _ => {
                for to in block.successors() {
                    incoming
                        .get_mut(&to)
                        .unwrap()
                        .push(SsaIncoming::Edge(SsaEdge {
                            from,
                            to,
                            kind: SsaEdgeKind::Normal,
                            site: None,
                        }));
                }
            }
        }
        for exceptional in &block.exceptional_edges {
            let to = exceptional.target;
            incoming
                .get_mut(&to)
                .unwrap()
                .push(SsaIncoming::Edge(SsaEdge {
                    from,
                    to,
                    kind: SsaEdgeKind::Unwind,
                    site: Some(exceptional.site),
                }));
        }
    }

    let reachable = function.reachable();
    for (&block, sources) in &mut incoming {
        if block == function.entry || !reachable.contains(&block) || sources.is_empty() {
            sources.push(SsaIncoming::Root(block));
        }
        sources.sort_unstable();
        sources.dedup();
    }
    incoming
}

fn source_value(
    source: SsaIncoming,
    reg: ParentReg,
    exit_state: &BTreeMap<BlockId, BTreeMap<ParentReg, SsaValue>>,
    root_values: &BTreeMap<(BlockId, ParentReg), SsaValue>,
    reset_values: &BTreeMap<(SsaEdge, ParentReg), SsaValue>,
    exception_state: &BTreeMap<crate::ir::ExceptionalSite, BTreeMap<ParentReg, SsaValue>>,
) -> SsaValue {
    match source {
        SsaIncoming::Root(block) => root_values[&(block, reg)],
        SsaIncoming::Edge(edge) if edge.kind == SsaEdgeKind::Normal => exit_state[&edge.from][&reg],
        SsaIncoming::Edge(edge) if edge.kind == SsaEdgeKind::Unwind => {
            exception_state[&edge.site.expect("unwind edge has a site")][&reg]
        }
        SsaIncoming::Edge(edge) => reset_values[&(edge, reg)],
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{ControlEffect, IrEmitter, RegisterDesc};

    use super::*;
    use crate::ir::{BasicBlock, CfgTarget, RtlEmitter, Terminator};

    /// `B0` calls `B2` directly and continues into `B1`, which also reaches
    /// `B2`.  `B2` therefore has two predecessors delivering different values,
    /// but only the continuation edge is visible to `Terminator::successors`.
    fn function_calling_an_in_function_block() -> Function {
        let reg = RegisterDesc::physical(0, 1, 64);
        let mut caller = RtlEmitter::new();
        let two = caller.imm(2, 64);
        caller.write_reg(reg, two);
        let mut fallthrough = RtlEmitter::new();
        let one = fallthrough.imm(1, 64);
        fallthrough.write_reg(reg, one);
        let mut callee = RtlEmitter::new();
        let observed = callee.reg(reg);
        callee.write_reg(RegisterDesc::physical(3, 1, 64), observed);

        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry
            .fragments
            .push(caller.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Call {
            target: crate::ir::test_cfg_block(BlockId(2)),
            continuation: Some(crate::ir::test_cfg_block(BlockId(1))),
        };
        let mut middle = BasicBlock::new(BlockId(1), 0x1010);
        middle
            .fragments
            .push(fallthrough.finish_legacy(ControlEffect::FallThrough));
        middle.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(2)));
        let mut target = BasicBlock::new(BlockId(2), 0x1020);
        target
            .fragments
            .push(callee.finish_legacy(ControlEffect::FallThrough));
        target.terminator = Terminator::Return { target: None };

        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(middle);
        function.insert_block(target);
        function.mark_complete().unwrap();
        function
    }

    #[test]
    fn register_ssa_rejects_a_call_into_a_block_of_this_function() {
        let function = function_calling_an_in_function_block();
        function.validate().unwrap();
        assert!(matches!(
            function.blocks[&BlockId(0)].terminator,
            Terminator::Call {
                target: CfgTarget::Block { .. },
                ..
            }
        ));

        assert_eq!(
            RegisterSsa::build(&function, &crate::x86::X86_MANIFEST),
            Err(FunctionError::UnsupportedBlockCall(BlockId(0)))
        );
    }

    #[test]
    fn constant_propagation_refuses_a_call_into_a_block_instead_of_folding_it() {
        let mut function = function_calling_an_in_function_block();

        assert_eq!(
            function.propagate_register_constants(&crate::x86::X86_MANIFEST),
            Err(FunctionError::UnsupportedBlockCall(BlockId(0)))
        );
        assert!(!function.blocks[&BlockId(2)].fragments[0]
            .nodes
            .iter()
            .any(|node| matches!(node, crate::ir::Node::Const { .. })));
    }

    #[test]
    fn register_ssa_rejects_value_bearing_indirect_open_world_cfg() {
        let mut emitter = RtlEmitter::new();
        let target = emitter.imm(0x4000, 64);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Jump(CfgTarget::Indirect {
            value: Some(crate::ir::BlockValue {
                fragment: 0,
                value: target,
            }),
            context: crate::ir::test_decode_edge(),
        });
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        assert_eq!(
            RegisterSsa::build(&function, &crate::x86::X86_MANIFEST),
            Err(FunctionError::UnresolvedIndirectTarget(BlockId(0)))
        );
        let mut candidate = function.clone();
        assert_eq!(
            candidate.propagate_register_constants(&crate::x86::X86_MANIFEST),
            Err(FunctionError::UnresolvedIndirectTarget(BlockId(0)))
        );
    }
}
