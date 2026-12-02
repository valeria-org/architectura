use std::collections::{BTreeMap, BTreeSet};

use architectura_core::ArchManifest;

use crate::ir::{
    function::Admission, register::register_write_view, register_view, BlockId, EventSite,
    Function, FunctionError, Node, OptimizeConfig, RegisterSsa, SsaDefSite, Terminator, WriteKind,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RegisterConstant {
    #[default]
    Unknown,
    Constant(u64),
    Overdefined,
}

#[derive(Clone, Default, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct RegisterSccpStats {
    pub register_reads_replaced: usize,
    pub local_nodes_eliminated: usize,
    pub iterations: usize,
    pub mappings: crate::ir::FunctionTransformMappings,
}

#[derive(Clone, Default, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct CfgSimplifyStats {
    pub branches_folded: usize,
    pub switches_folded: usize,
    pub blocks_removed: usize,
    pub mappings: crate::ir::FunctionTransformMappings,
}

impl Function {
    /// Sparse-style propagation over explicit parent-register SSA. This first
    /// implementation meets all currently reachable CFG predecessors; branch
    /// executability and CFG pruning are the next layer.
    pub fn propagate_register_constants(
        &mut self,
        arch: &ArchManifest,
    ) -> Result<RegisterSccpStats, FunctionError> {
        self.transactional_transform(|candidate| {
            candidate.propagate_register_constants_in_place(arch, Admission::Validate)
        })
    }

    pub(crate) fn propagate_register_constants_in_place(
        &mut self,
        arch: &ArchManifest,
        admission: Admission,
    ) -> Result<RegisterSccpStats, FunctionError> {
        self.admit_destructive_transform(admission)?;
        let mapping_snapshot = crate::ir::origin::FunctionMappingSnapshot::capture(self);
        let mut stats = RegisterSccpStats::default();

        loop {
            stats.iterations += 1;
            let local = self.optimize_fragments_preserving_outer_values_in_place(
                OptimizeConfig::default(),
                Admission::Prevalidated,
            )?;
            stats.local_nodes_eliminated += local
                .iter()
                .map(|(_, _, stats)| stats.dead_nodes_eliminated)
                .sum::<usize>();

            let ssa = RegisterSsa::build_prevalidated(self, arch)?;
            let (lattice, pc_derived) = evaluate_constants(self, arch, &ssa);
            let mut replacements = Vec::new();
            for (&site, &version) in &ssa.reads {
                let RegisterConstant::Constant(parent_value) = lattice[version.0 as usize] else {
                    continue;
                };
                // Re-materializing a relocatable PC-derived value under the
                // ReadReg event's ordinary site would launder an absolute
                // address into a plain literal and destabilize definition
                // fingerprints across relocation.
                if pc_derived[version.0 as usize] {
                    continue;
                }
                let node = &self.blocks[&site.block].fragments[site.fragment].nodes[site.node];
                let Node::ReadReg { dst, reg } = node else {
                    continue;
                };
                let view = register_view(*reg, &arch.register_file);
                if view.offset >= 64 || view.bits > 64 || view.offset.saturating_add(view.bits) > 64
                {
                    continue;
                }
                let value = (parent_value >> view.offset) & mask(view.bits);
                replacements.push((site, *dst, value));
            }
            if replacements.is_empty() {
                break;
            }
            stats.register_reads_replaced += replacements.len();
            for (site, dst, value) in replacements {
                let fragment =
                    &mut self.blocks.get_mut(&site.block).unwrap().fragments[site.fragment];
                let event = fragment
                    .node_id(site.node)
                    .expect("register SSA node belongs to its fragment");
                fragment.nodes[site.node] = Node::Const { dst, value };
                fragment.transform_event_origin(event, "propagate-register-constant");
            }
        }
        // The enclosing transaction validates the result before publishing it.
        stats.mappings = mapping_snapshot.finish(
            self,
            &std::collections::BTreeMap::new(),
            &std::collections::BTreeMap::new(),
        );
        Ok(stats)
    }

    /// Fold terminators whose selector is now constant, then remove unreachable
    /// blocks when no unresolved indirect edge could target them.
    pub fn simplify_constant_control_flow(&mut self) -> Result<CfgSimplifyStats, FunctionError> {
        self.transactional_transform(|candidate| {
            candidate.simplify_constant_control_flow_in_place(Admission::Validate)
        })
    }

    pub(crate) fn simplify_constant_control_flow_in_place(
        &mut self,
        admission: Admission,
    ) -> Result<CfgSimplifyStats, FunctionError> {
        self.admit_destructive_transform(admission)?;
        let mapping_snapshot = crate::ir::origin::FunctionMappingSnapshot::capture(self);
        let mut stats = CfgSimplifyStats::default();
        self.optimize_fragments_preserving_outer_values_in_place(
            OptimizeConfig::default(),
            Admission::Prevalidated,
        )?;
        for block in self.blocks.values_mut() {
            let replacement = match &block.terminator {
                Terminator::Branch {
                    condition: Some(reference),
                    taken,
                    fallthrough,
                } => fragment_const(&block.fragments[reference.fragment], reference.value).map(
                    |value| {
                        stats.branches_folded += 1;
                        if value == 0 {
                            Terminator::Jump(fallthrough.clone())
                        } else {
                            Terminator::Jump(taken.clone())
                        }
                    },
                ),
                Terminator::Switch {
                    selector: Some(reference),
                    cases,
                    default,
                } => fragment_const(&block.fragments[reference.fragment], reference.value)
                    .and_then(|value| {
                        let bits = *block.fragments[reference.fragment]
                            .value_bits
                            .get(reference.value.0 as usize)?;
                        let constant = architectura_core::ControlCaseConstant::try_u64(
                            value,
                            bits,
                            &architectura_core::ResourceLimits::STANDARD,
                        )
                        .ok()?;
                        stats.switches_folded += 1;
                        let target = cases
                            .iter()
                            .find_map(|(case, target)| (case == &constant).then_some(target))
                            .unwrap_or(default)
                            .clone();
                        Some(Terminator::Jump(target))
                    }),
                _ => None,
            };
            if let Some(replacement) = replacement {
                let reference = match &block.terminator {
                    Terminator::Branch { condition, .. } => *condition,
                    Terminator::Switch { selector, .. } => *selector,
                    _ => None,
                };
                if let Some(reference) = reference {
                    block.fragments[reference.fragment]
                        .external_roots
                        .retain(|value| *value != reference.value);
                    block.fragments[reference.fragment].transform_event_origin(
                        crate::ir::EventId::TERMINAL,
                        "fold-constant-control-flow",
                    );
                }
                block.terminator = replacement;
            }
        }

        let has_indirect = self
            .blocks
            .values()
            .any(|block| block.terminator.has_indirect_target());
        if !has_indirect {
            let mut retained = structurally_reachable(self);
            // Persistent choices are part of neutral artifact admission even in
            // unreachable/path-exclusive fragments. Keep their blocks and the
            // structural successor closure needed for a valid retained CFG.
            let mut pending: Vec<_> = self
                .blocks
                .iter()
                .filter_map(|(&id, block)| {
                    block
                        .fragments
                        .iter()
                        .flat_map(|fragment| &fragment.nodes)
                        .any(|node| {
                            matches!(node, Node::Choice { spec, .. } if spec.request.scope.is_persistent())
                        })
                        .then_some(id)
                })
                .collect();
            let mut instruction_groups = std::collections::BTreeMap::new();
            for (&id, block) in &self.blocks {
                for group in block
                    .fragments
                    .iter()
                    .filter_map(crate::ir::Fragment::instruction_execution_group)
                {
                    instruction_groups
                        .entry(group.id())
                        .or_insert_with(Vec::new)
                        .push(id);
                }
            }
            for blocks in instruction_groups.values_mut() {
                blocks.sort_unstable();
                blocks.dedup();
            }
            while let Some(id) = pending.pop() {
                if !retained.insert(id) {
                    continue;
                }
                if let Some(block) = self.blocks.get(&id) {
                    pending.extend(block.cfg_successors());
                    // A persistent choice in a detached repeat child still
                    // needs its Root predeclaration boundary. Retain every
                    // role of any instruction-execution group touched by the
                    // component, then close their successors in turn.
                    for group in block
                        .fragments
                        .iter()
                        .filter_map(crate::ir::Fragment::instruction_execution_group)
                    {
                        if let Some(group_blocks) = instruction_groups.get(&group.id()) {
                            pending.extend(group_blocks.iter().copied());
                        }
                    }
                }
            }
            let before = self.blocks.len();
            self.blocks.retain(|id, _| retained.contains(id));
            stats.blocks_removed = before - self.blocks.len();
        }
        self.prune_ordered_bundles_with_missing_members();
        self.refresh_ordered_bundles()?;
        // The enclosing transaction validates the result before publishing it.
        stats.mappings = mapping_snapshot.finish(
            self,
            &std::collections::BTreeMap::new(),
            &std::collections::BTreeMap::new(),
        );
        Ok(stats)
    }
}

fn evaluate_constants(
    function: &Function,
    arch: &ArchManifest,
    ssa: &RegisterSsa,
) -> (Vec<RegisterConstant>, Vec<bool>) {
    let mut values = vec![RegisterConstant::Unknown; ssa.values.len()];
    let mut pc_derived = vec![false; ssa.values.len()];
    for (index, info) in ssa.values.iter().enumerate() {
        if matches!(
            info.site,
            SsaDefSite::Root(_) | SsaDefSite::ResetEdge(_) | SsaDefSite::Clobber { .. }
        ) {
            values[index] = RegisterConstant::Overdefined;
        }
    }

    // Resolving a write's node position and its constant source are both
    // linear scans whose results are loop invariant: the function is borrowed
    // immutably, so no fragment can change between rounds. Index them once.
    let mut resolved: BTreeMap<EventSite, (usize, Option<(u64, bool)>)> = BTreeMap::new();
    for &site in ssa.writes.keys() {
        let fragment = &function.blocks[&site.block].fragments[site.fragment];
        let node_index = fragment
            .node_index(site.event)
            .expect("register SSA site was validated");
        let source = match &fragment.nodes[node_index] {
            Node::WriteReg { value, .. } | Node::WriteRegCond { value, .. } => {
                find_const_with_provenance(fragment, *value)
            }
            _ => None,
        };
        resolved.insert(site, (node_index, source));
    }

    loop {
        let mut changed = false;
        for (&site, write) in &ssa.writes {
            let fragment = &function.blocks[&site.block].fragments[site.fragment];
            let (node_index, source) = resolved[&site];
            let (Node::WriteReg { reg, policy, .. } | Node::WriteRegCond { reg, policy, .. }) =
                &fragment.nodes[node_index]
            else {
                continue;
            };
            // The write policy decides whether a sub-register write clears the
            // parent's upper bits; ignoring it models a Merge write as a
            // zero-extend and contradicts the SSA prior edge.
            let view = register_write_view(*reg, &arch.register_file, *policy);
            let (candidate, candidate_pc_derived) = match (view.write, source) {
                (
                    WriteKind::Replace | WriteKind::Exact | WriteKind::ZeroExtend,
                    Some((value, source_pc_derived)),
                ) => (
                    RegisterConstant::Constant(value & mask(view.parent.bits)),
                    source_pc_derived,
                ),
                (WriteKind::Merge, Some((field, source_pc_derived))) if view.parent.bits <= 64 => {
                    match write.prior.map(|v| values[v.0 as usize]) {
                        Some(RegisterConstant::Constant(prior)) => {
                            let field_mask =
                                mask(view.bits).checked_shl(view.offset as u32).unwrap_or(0);
                            (
                                RegisterConstant::Constant(
                                    ((prior & !field_mask)
                                        | ((field & mask(view.bits)) << view.offset))
                                        & mask(view.parent.bits),
                                ),
                                source_pc_derived
                                    || write
                                        .prior
                                        .is_some_and(|prior| pc_derived[prior.0 as usize]),
                            )
                        }
                        Some(RegisterConstant::Unknown) => (RegisterConstant::Unknown, false),
                        _ => (RegisterConstant::Overdefined, false),
                    }
                }
                _ => (RegisterConstant::Overdefined, false),
            };
            let (candidate, candidate_pc_derived) =
                if let Node::WriteRegCond { cond, .. } = &fragment.nodes[node_index] {
                    let prior = write
                        .prior
                        .expect("guarded SSA write retains false-side parent");
                    let prior_value = values[prior.0 as usize];
                    let prior_pc_derived = pc_derived[prior.0 as usize];
                    match find_const_with_provenance(fragment, *cond) {
                        Some((0, predicate_pc_derived)) => {
                            (prior_value, prior_pc_derived || predicate_pc_derived)
                        }
                        Some((_, predicate_pc_derived)) => {
                            (candidate, candidate_pc_derived || predicate_pc_derived)
                        }
                        None => (
                            meet(prior_value, candidate),
                            prior_pc_derived || candidate_pc_derived,
                        ),
                    }
                } else {
                    (candidate, candidate_pc_derived)
                };
            changed |= update(&mut values[write.output.0 as usize], candidate);
            if candidate_pc_derived && !pc_derived[write.output.0 as usize] {
                pc_derived[write.output.0 as usize] = true;
                changed = true;
            }
        }
        for phis in ssa.phis.values() {
            for phi in phis {
                let candidate = phi
                    .inputs
                    .values()
                    .map(|value| values[value.0 as usize])
                    .fold(RegisterConstant::Unknown, meet);
                changed |= update(&mut values[phi.output.0 as usize], candidate);
                if phi
                    .inputs
                    .values()
                    .any(|value| pc_derived[value.0 as usize])
                    && !pc_derived[phi.output.0 as usize]
                {
                    pc_derived[phi.output.0 as usize] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (values, pc_derived)
}

/// Block closure over every structural CFG target, including a call's callee
/// block. `Function::reachable` derives its edges from `Terminator::successors`,
/// which reports only a call's continuation, so seeding retention from it would
/// delete a block that `Function::validate` still resolves through the
/// terminator's full target list.
fn structurally_reachable(function: &Function) -> BTreeSet<BlockId> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![function.entry()];
    stack.extend(function.additional_roots.iter().copied());
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(block) = function.blocks.get(&id) else {
            continue;
        };
        stack.extend(block.cfg_successors());
        if let Terminator::Call { target, .. } = &block.terminator {
            stack.extend(target.block());
        }
    }
    seen
}

fn find_const(fragment: &crate::ir::Fragment, value: crate::ir::ValueId) -> Option<u64> {
    find_const_with_provenance(fragment, value).map(|(constant, _)| constant)
}

fn find_const_with_provenance(
    fragment: &crate::ir::Fragment,
    value: crate::ir::ValueId,
) -> Option<(u64, bool)> {
    fragment
        .nodes
        .iter()
        .enumerate()
        .find_map(|(index, node)| match node {
            Node::Const {
                dst,
                value: constant,
            } if *dst == value => {
                let event = fragment.node_id(index).expect("validated fragment node");
                let origin = fragment
                    .event_origin(event)
                    .expect("validated fragment event has an origin");
                let pc_derived = origin_may_be_pc_derived(fragment.origin_graph(), origin);
                Some((*constant, pc_derived))
            }
            _ => None,
        })
}

/// Unlike `OriginGraph::semantic_site`, this deliberately does not collapse an
/// ambiguous merge to `None`: any PC-derived ancestor taints the value. A
/// truncated or invalid ancestry is conservatively tainted because it may have
/// omitted exactly that authored site.
fn origin_may_be_pc_derived(graph: &crate::ir::OriginGraph, origin: crate::ir::OriginId) -> bool {
    let mut pending = vec![origin];
    let mut visited = BTreeSet::new();
    while let Some(current) = pending.pop() {
        if !visited.insert(current) {
            continue;
        }
        let Some(node) = graph.node(current) else {
            return true;
        };
        match &node.kind {
            crate::ir::OriginNodeKind::SemanticSite { site }
                if site.pc_derived_constant().is_some() =>
            {
                return true;
            }
            crate::ir::OriginNodeKind::Truncated { .. } => return true,
            _ => pending.extend(node.parents.iter().copied()),
        }
    }
    false
}

fn fragment_const(fragment: &crate::ir::Fragment, value: crate::ir::ValueId) -> Option<u64> {
    find_const(fragment, value)
}

fn meet(a: RegisterConstant, b: RegisterConstant) -> RegisterConstant {
    match (a, b) {
        (RegisterConstant::Unknown, value) | (value, RegisterConstant::Unknown) => value,
        (RegisterConstant::Constant(a), RegisterConstant::Constant(b)) if a == b => {
            RegisterConstant::Constant(a)
        }
        _ => RegisterConstant::Overdefined,
    }
}

fn update(slot: &mut RegisterConstant, candidate: RegisterConstant) -> bool {
    let next = meet(*slot, candidate);
    if next == *slot {
        false
    } else {
        *slot = next;
        true
    }
}

fn mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{
        ControlEffect, IrEmitter, PcDerivedConstantOrigin, ProgramCounterBase, RegisterDesc,
        RegisterId, RegisterWritePolicy, ResourceLimits, SemanticPathElement,
        SemanticProgramIdentity, SemanticProgramRevision, SemanticSite, SemanticSiteRefinement,
    };

    use super::*;
    use crate::ir::{BasicBlock, RtlEmitter};

    fn rax_id() -> RegisterId {
        RegisterId::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH)
    }

    fn rbx() -> RegisterDesc {
        RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64)
    }

    fn rtl_fragment(build: impl FnOnce(&mut RtlEmitter)) -> crate::ir::Fragment {
        let mut emitter = RtlEmitter::new();
        build(&mut emitter);
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    fn complete_function(blocks: Vec<BasicBlock>) -> Function {
        let mut function = Function::new(blocks[0].id);
        for block in blocks {
            function.insert_block(block);
        }
        function.mark_complete().unwrap();
        function
    }

    fn semantic_site(op: u32) -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "ir.sccp-provenance-test",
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

    fn relocatable_site(op: u32, value: u64) -> SemanticSite {
        semantic_site(op)
            .try_refine(
                SemanticSiteRefinement::new().with_pc_derived_constant(
                    PcDerivedConstantOrigin::relocatable(
                        ProgramCounterBase::InstructionAddress,
                        value,
                        0,
                    ),
                ),
                &ResourceLimits::STANDARD,
            )
            .unwrap()
    }

    /// A `Merge`-policy write of a 32-bit view keeps the parent's upper bits,
    /// exactly as the SSA prior edge records. Modelling it with the
    /// policy-blind view folds the read to `5` instead.
    #[test]
    fn merge_policy_register_write_preserves_the_parent_upper_bits() {
        let rax = RegisterDesc::new(rax_id(), 64);
        let eax = RegisterDesc::new(rax_id(), 32);
        let mut block = BasicBlock::new(BlockId(0), 0x8000);
        block.fragments.push(rtl_fragment(|e| {
            let value = e.imm(0x1_0000_0000, 64);
            e.write_reg(rax, value);
        }));
        block.fragments.push(rtl_fragment(|e| {
            let value = e.imm(5, 32);
            e.write_reg_with_policy(eax, value, RegisterWritePolicy::Merge);
        }));
        block.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx(), value);
        }));
        block.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![block]);

        let stats = function
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();

        assert_eq!(stats.register_reads_replaced, 1);
        assert!(function.block(BlockId(0)).unwrap().fragments[2]
            .nodes
            .iter()
            .any(|node| matches!(
                node,
                Node::Const {
                    value: 0x1_0000_0005,
                    ..
                }
            )));
    }

    #[test]
    fn does_not_launder_pc_derived_register_constant_into_plain_literal() {
        let rax = RegisterDesc::new(rax_id(), 64);
        let address = 0x401000;
        let mut defining = RtlEmitter::new();
        let pc_site = relocatable_site(0, address);
        defining.set_semantic_site(Some(pc_site.as_ref()));
        let value = defining.imm(address, 64);
        let write_site = semantic_site(1);
        defining.set_semantic_site(Some(write_site.as_ref()));
        defining.write_reg(rax, value);

        let mut observing = RtlEmitter::new();
        let read_site = semantic_site(2);
        observing.set_semantic_site(Some(read_site.as_ref()));
        let observed = observing.reg(rax);
        observing.write_reg(rbx(), observed);

        let mut block = BasicBlock::new(BlockId(0), address);
        block
            .fragments
            .push(defining.finish_legacy(ControlEffect::FallThrough));
        block
            .fragments
            .push(observing.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![block]);

        let stats = function
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 0);
        assert!(function.blocks[&BlockId(0)].fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::ReadReg { reg, .. } if *reg == rax)));
    }

    /// The write index hoisted out of the fixpoint must not change what the
    /// rounds observe: the merged parent here only becomes constant in the
    /// second round, once the phi over both arms has settled.
    #[test]
    fn merge_over_a_phi_folds_the_same_across_fixpoint_rounds() {
        let rax = RegisterDesc::new(rax_id(), 64);
        let ah = RegisterDesc::new(rax_id().at_offset(8), 8);
        let arm = |id, address| {
            let mut block = BasicBlock::new(id, address);
            block.fragments.push(rtl_fragment(|e| {
                let value = e.imm(0x1122_3344_5566_7788, 64);
                e.write_reg(rax, value);
            }));
            block.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
            block
        };

        let mut selector = RtlEmitter::new();
        let condition = selector.temp(1);
        let mut entry = BasicBlock::new(BlockId(0), 0x9000);
        entry
            .fragments
            .push(selector.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Branch {
            condition: Some(crate::ir::BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut join = BasicBlock::new(BlockId(3), 0x9030);
        join.fragments.push(rtl_fragment(|e| {
            let value = e.imm(0x99, 8);
            e.write_reg(ah, value);
        }));
        join.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx(), value);
        }));
        join.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![
            entry,
            arm(BlockId(1), 0x9010),
            arm(BlockId(2), 0x9020),
            join,
        ]);

        let stats = function
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();

        assert_eq!(stats.register_reads_replaced, 1);
        assert!(function.block(BlockId(3)).unwrap().fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(
                node,
                Node::Const {
                    value: 0x1122_3344_5566_9988,
                    ..
                }
            )));
    }

    /// A callee block reached only through `Terminator::Call` is a structural
    /// target, so block pruning must retain it; dropping it leaves the call
    /// target dangling and the transform is rejected.
    #[test]
    fn constant_control_flow_retains_a_block_reached_only_by_a_call() {
        let mut entry = BasicBlock::new(BlockId(0), 0xa000);
        entry.fragments.push(rtl_fragment(|e| {
            let value = e.imm(1, 64);
            e.write_reg(rbx(), value);
        }));
        entry.terminator = Terminator::Call {
            target: crate::ir::test_cfg_block(BlockId(1)),
            continuation: Some(crate::ir::test_cfg_block(BlockId(2))),
        };
        let mut callee = BasicBlock::new(BlockId(1), 0xa010);
        callee.fragments.push(rtl_fragment(|e| {
            let value = e.imm(7, 64);
            e.write_reg(rbx(), value);
        }));
        callee.terminator = Terminator::Return { target: None };
        let mut continuation = BasicBlock::new(BlockId(2), 0xa020);
        continuation.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![entry, callee, continuation]);

        let stats = function.simplify_constant_control_flow().unwrap();

        assert_eq!(stats.blocks_removed, 0);
        assert!(function.block(BlockId(1)).is_some());
    }
}
