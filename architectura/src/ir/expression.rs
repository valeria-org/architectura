use std::collections::{BTreeMap, BTreeSet, HashMap};

use architectura_core::{ArchManifest, RegisterDesc, RegisterId};

use crate::ir::function::Admission;
use crate::ir::{
    register_view, ExceptionalStateRoots, Function, FunctionError, Node, NodeId, NodeSite,
    ParentReg, ValueId,
};

#[derive(Clone, Debug)]
pub struct ExpressionForwardConfig {
    /// Exceptional sites that expose the pre-fault register state and therefore
    /// cut cross-fragment expression forwarding.
    pub exceptional_state: ExceptionalStateRoots,
}

impl ExpressionForwardConfig {
    pub fn strict() -> Self {
        Self {
            exceptional_state: ExceptionalStateRoots::strict(),
        }
    }

    /// Allow forwarding across fault boundaries only under the stated
    /// nonarchitectural observation assumption.
    pub fn assume_fault_boundary_register_state_unobserved() -> Self {
        Self {
            exceptional_state: ExceptionalStateRoots::assume_unobserved(),
        }
    }
}

impl Default for ExpressionForwardConfig {
    fn default() -> Self {
        Self::strict()
    }
}

#[derive(Clone, Default, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct ExpressionForwardStats {
    pub register_reads_replaced: usize,
    pub expressions_cloned: usize,
    pub mappings: crate::ir::FunctionTransformMappings,
}

#[derive(Clone)]
struct AvailableExpression {
    fragment: usize,
    value: ValueId,
    dependencies: Vec<(ParentReg, u64)>,
    fault_epoch: u64,
}

#[derive(Clone, Copy)]
struct Candidate {
    target: NodeSite,
    source_fragment: usize,
    source_value: ValueId,
}

impl Function {
    /// Forward a pure integer expression through a full-parent register
    /// write/read boundary inside one CFG block. The pass is deliberately
    /// explicit rather than part of the strict pipeline: it can remove state
    /// that would otherwise be visible at an intervening fault boundary.
    pub fn forward_pure_register_expressions(
        &mut self,
        arch: &ArchManifest,
        config: &ExpressionForwardConfig,
    ) -> Result<ExpressionForwardStats, FunctionError> {
        self.transactional_transform(|candidate| {
            candidate.forward_pure_register_expressions_in_place(arch, config, Admission::Validate)
        })
    }

    pub(crate) fn forward_pure_register_expressions_in_place(
        &mut self,
        arch: &ArchManifest,
        config: &ExpressionForwardConfig,
        admission: Admission,
    ) -> Result<ExpressionForwardStats, FunctionError> {
        self.ensure_destructive_transform_allowed()?;
        if admission == Admission::Validate {
            self.validate()?;
        }
        let mapping_snapshot = crate::ir::origin::FunctionMappingSnapshot::capture(self);
        let mut event_remaps = BTreeMap::new();
        let mut candidates = Vec::new();
        for (&block_id, block) in &self.blocks {
            let mut epochs: BTreeMap<ParentReg, u64> = BTreeMap::new();
            let mut available: BTreeMap<ParentReg, AvailableExpression> = BTreeMap::new();
            let mut fault_epoch = 0u64;
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                let definitions = definitions(fragment);
                // The epoch of each register read when it reads: an expression written
                // later stays valid only while its reads' registers keep those epochs.
                let mut read_epochs: HashMap<ValueId, u64> = HashMap::new();
                for (node_index, node) in fragment.nodes.iter().enumerate() {
                    if let Node::ReadReg { dst, reg } = node {
                        let parent = register_view(*reg, &arch.register_file).parent;
                        read_epochs.insert(*dst, epochs.get(&parent).copied().unwrap_or(0));
                    }
                    if let Node::ReadReg { reg, .. } = node {
                        let view = register_view(*reg, &arch.register_file);
                        if view.offset == 0
                            && view.bits == view.parent.bits
                            && let Some(expression) = available.get(&view.parent)
                        {
                            let dependencies_unchanged =
                                expression.dependencies.iter().all(|(parent, epoch)| {
                                    epochs.get(parent).copied().unwrap_or(0) == *epoch
                                });
                            let fault_safe = expression.fault_epoch == fault_epoch;
                            if expression.fragment != fragment_index
                                && dependencies_unchanged
                                && fault_safe
                            {
                                candidates.push(Candidate {
                                    target: NodeSite {
                                        block: block_id,
                                        fragment: fragment_index,
                                        node: node_index,
                                    },
                                    source_fragment: expression.fragment,
                                    source_value: expression.value,
                                });
                            }
                        }
                    }

                    if config.exceptional_state.observes_node(node) {
                        fault_epoch = fault_epoch.wrapping_add(1);
                    }
                    match node {
                        Node::WriteRegCond { reg, .. } => {
                            let parent = register_view(*reg, &arch.register_file).parent;
                            *epochs.entry(parent).or_default() += 1;
                            available.remove(&parent);
                        }
                        Node::WriteReg { reg, value, .. } => {
                            let view = register_view(*reg, &arch.register_file);
                            let parent = view.parent;
                            let expression = if view.offset == 0 && view.bits == parent.bits {
                                expression_dependencies(
                                    fragment,
                                    &definitions,
                                    *value,
                                    arch,
                                    &read_epochs,
                                )
                                // Re-materializing an expression in a later
                                // fragment must not turn an authored
                                // PC-derived constant into an ordinary
                                // absolute literal. Fragment-local
                                // optimization applies the same provenance
                                // restriction to folds and aliases.
                                .filter(|_| {
                                    !expression_contains_pc_derived_constant(
                                        fragment,
                                        &definitions,
                                        *value,
                                    )
                                })
                                .filter(|dependencies| !dependencies.contains_key(&parent))
                                .map(|dependencies| {
                                    AvailableExpression {
                                        fragment: fragment_index,
                                        value: *value,
                                        dependencies: dependencies.into_iter().collect(),
                                        fault_epoch,
                                    }
                                })
                            } else {
                                None
                            };
                            *epochs.entry(parent).or_default() += 1;
                            available.remove(&parent);
                            if let Some(expression) = expression {
                                available.insert(parent, expression);
                            }
                        }
                        Node::Intrinsic { descriptor, .. }
                        | Node::IntrinsicMulti { descriptor, .. } => {
                            let clobbers: Vec<_> =
                                descriptor.explicit_register_clobbers().collect();
                            invalidate_clobbers(&clobbers, arch, &mut epochs, &mut available);
                            if descriptor.clobbers_all_architectural_state()
                                || descriptor.clobbers_all_registers()
                            {
                                for epoch in epochs.values_mut() {
                                    *epoch = epoch.wrapping_add(1);
                                }
                                available.clear();
                            } else if descriptor.clobbers_all_flags() {
                                for (parent, epoch) in &mut epochs {
                                    if parent.id.role == architectura_core::RegisterRole::Flag {
                                        *epoch = epoch.wrapping_add(1);
                                    }
                                }
                                available.retain(|parent, _| {
                                    parent.id.role != architectura_core::RegisterRole::Flag
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        candidates.sort_by_key(|candidate| {
            (
                candidate.target.block,
                candidate.target.fragment,
                std::cmp::Reverse(candidate.target.node),
            )
        });
        let mut stats = ExpressionForwardStats::default();
        for candidate in candidates {
            let source =
                self.blocks[&candidate.target.block].fragments[candidate.source_fragment].clone();
            let target = &mut self
                .blocks
                .get_mut(&candidate.target.block)
                .unwrap()
                .fragments[candidate.target.fragment];
            let Node::ReadReg { dst, .. } = target.nodes[candidate.target.node] else {
                continue;
            };
            let next_value = target.value_bits.len() as u32;
            let next_node = target
                .node_ids
                .iter()
                .map(|id| id.0)
                .max()
                .unwrap_or(0)
                .saturating_add(1);
            let Some((nodes, ids, widths)) =
                clone_expression(&source, candidate.source_value, dst, next_value, next_node)
            else {
                continue;
            };
            let target_event = target
                .node_id(candidate.target.node)
                .expect("candidate node belongs to target fragment");
            let replacement_event = *ids
                .last()
                .expect("a cloned expression always contains its root node");
            event_remaps.insert(
                crate::ir::EventSite {
                    block: candidate.target.block,
                    fragment: candidate.target.fragment,
                    event: target_event,
                },
                Some(crate::ir::EventSite {
                    block: candidate.target.block,
                    fragment: candidate.target.fragment,
                    event: replacement_event,
                }),
            );
            let target_origin = target
                .event_origin(target_event)
                .expect("validated target event has an origin");
            let source_origin = source
                .value_origin(candidate.source_value)
                .expect("candidate source value has a defining origin");
            let imported_source = target
                .origin_graph
                .import_origin(source.origin_graph(), source_origin)
                .expect("source expression origin is valid");
            let merged = target
                .origin_graph
                .intern_merge([target_origin, imported_source])
                .expect("expression origins are valid");
            let derived = target
                .origin_graph
                .intern_derived("register-expression-clone", [merged])
                .expect("merged expression origin is valid");
            let forwarded = target
                .origin_graph
                .intern_transform("forward-register-expression", [derived])
                .expect("derived expression origin is valid");
            for &event in &ids {
                target.set_event_origin(event, forwarded);
            }
            stats.register_reads_replaced += 1;
            stats.expressions_cloned += nodes.len();
            target
                .nodes
                .splice(candidate.target.node..=candidate.target.node, nodes);
            target
                .node_ids
                .splice(candidate.target.node..=candidate.target.node, ids);
            for (value, bits) in widths {
                if target.value_bits.len() <= value.0 as usize {
                    target.value_bits.resize(value.0 as usize + 1, 0);
                }
                target.value_bits[value.0 as usize] = bits;
            }
        }
        self.refresh_ordered_bundles()?;
        self.sync_terminator_roots();
        // The enclosing transaction validates the result before publishing it.
        stats.mappings = mapping_snapshot.finish(self, &event_remaps, &BTreeMap::new());
        Ok(stats)
    }
}

fn invalidate_clobbers(
    clobbers: &[RegisterId],
    arch: &ArchManifest,
    epochs: &mut BTreeMap<ParentReg, u64>,
    available: &mut BTreeMap<ParentReg, AvailableExpression>,
) {
    for &id in clobbers {
        let bits = arch
            .register_file
            .banks
            .iter()
            .find(|bank| {
                bank.role == id.role
                    && id.cid >= bank.base_cid
                    && id.cid < bank.base_cid + u32::from(bank.count)
            })
            .and_then(|bank| bank.widths.iter().max().copied())
            .unwrap_or(1);
        let parent = register_view(RegisterDesc::new(id, bits), &arch.register_file).parent;
        *epochs.entry(parent).or_default() += 1;
        available.remove(&parent);
    }
}

fn definitions(fragment: &crate::ir::Fragment) -> HashMap<ValueId, usize> {
    fragment
        .nodes
        .iter()
        .enumerate()
        .flat_map(|(index, node)| node.outputs().into_iter().map(move |value| (value, index)))
        .collect()
}

/// The registers a pure expression reads, each with the epoch it had when read; `None` when
/// the expression is not pure, or reads one register at two epochs (a write between the reads).
fn expression_dependencies(
    fragment: &crate::ir::Fragment,
    definitions: &HashMap<ValueId, usize>,
    root: ValueId,
    arch: &ArchManifest,
    read_epochs: &HashMap<ValueId, u64>,
) -> Option<BTreeMap<ParentReg, u64>> {
    fn visit(
        fragment: &crate::ir::Fragment,
        definitions: &HashMap<ValueId, usize>,
        value: ValueId,
        arch: &ArchManifest,
        read_epochs: &HashMap<ValueId, u64>,
        seen: &mut BTreeSet<ValueId>,
        dependencies: &mut BTreeMap<ParentReg, u64>,
    ) -> Option<()> {
        if !seen.insert(value) {
            return Some(());
        }
        let node = fragment.nodes.get(*definitions.get(&value)?)?;
        match node {
            Node::Const { .. }
            | Node::WideConst { .. }
            | Node::BinOp { .. }
            | Node::UnOp { .. }
            | Node::Compare { .. }
            | Node::Convert { .. }
            | Node::Select { .. }
            | Node::ExtractElement { .. }
            | Node::InsertElement { .. } => {}
            Node::ReadReg { reg, .. } => {
                let parent = register_view(*reg, &arch.register_file).parent;
                let epoch = *read_epochs.get(&value)?;
                if *dependencies.entry(parent).or_insert(epoch) != epoch {
                    return None;
                }
            }
            _ => return None,
        }
        for input in node.inputs() {
            visit(
                fragment,
                definitions,
                input,
                arch,
                read_epochs,
                seen,
                dependencies,
            )?;
        }
        Some(())
    }
    let mut dependencies = BTreeMap::new();
    visit(
        fragment,
        definitions,
        root,
        arch,
        read_epochs,
        &mut BTreeSet::new(),
        &mut dependencies,
    )?;
    Some(dependencies)
}

fn expression_contains_pc_derived_constant(
    fragment: &crate::ir::Fragment,
    definitions: &HashMap<ValueId, usize>,
    root: ValueId,
) -> bool {
    fn visit(
        fragment: &crate::ir::Fragment,
        definitions: &HashMap<ValueId, usize>,
        value: ValueId,
        seen: &mut BTreeSet<ValueId>,
    ) -> bool {
        if !seen.insert(value) {
            return false;
        }
        let Some(&index) = definitions.get(&value) else {
            return false;
        };
        let Some(event) = fragment.node_id(index) else {
            return false;
        };
        let Some(origin) = fragment.event_origin(event) else {
            return true;
        };
        if origin_contains_pc_derived_constant(fragment, origin) {
            return true;
        }
        fragment.nodes[index]
            .inputs()
            .into_iter()
            .any(|input| visit(fragment, definitions, input, seen))
    }

    visit(fragment, definitions, root, &mut BTreeSet::new())
}

fn origin_contains_pc_derived_constant(
    fragment: &crate::ir::Fragment,
    root: crate::ir::OriginId,
) -> bool {
    let mut pending = vec![root];
    let mut visited = BTreeSet::new();
    while let Some(origin) = pending.pop() {
        if !visited.insert(origin) {
            continue;
        }
        let Some(node) = fragment.origin_graph().node(origin) else {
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

#[allow(clippy::type_complexity)]
fn clone_expression(
    source: &crate::ir::Fragment,
    root: ValueId,
    target_root: ValueId,
    mut next_value: u32,
    mut next_node: u32,
) -> Option<(Vec<Node>, Vec<NodeId>, Vec<(ValueId, u16)>)> {
    let definitions = definitions(source);
    let mut nodes = Vec::new();
    let mut widths = Vec::new();
    let mut mapped = HashMap::new();

    #[allow(clippy::too_many_arguments)]
    fn copy(
        value: ValueId,
        root: ValueId,
        target_root: ValueId,
        source: &crate::ir::Fragment,
        definitions: &HashMap<ValueId, usize>,
        mapped: &mut HashMap<ValueId, ValueId>,
        nodes: &mut Vec<Node>,
        widths: &mut Vec<(ValueId, u16)>,
        next_value: &mut u32,
    ) -> Option<ValueId> {
        if let Some(&mapped) = mapped.get(&value) {
            return Some(mapped);
        }
        let node = source.nodes.get(*definitions.get(&value)?)?;
        let mut input_map = HashMap::new();
        for input in node.inputs() {
            input_map.insert(
                input,
                copy(
                    input,
                    root,
                    target_root,
                    source,
                    definitions,
                    mapped,
                    nodes,
                    widths,
                    next_value,
                )?,
            );
        }
        let output = if value == root {
            target_root
        } else {
            let output = ValueId(*next_value);
            *next_value = next_value.checked_add(1)?;
            output
        };
        let mut cloned = match node {
            Node::Const { value, .. } => Node::Const {
                dst: output,
                value: *value,
            },
            Node::WideConst { limbs, bits, .. } => Node::WideConst {
                dst: output,
                limbs: limbs.clone(),
                bits: *bits,
            },
            Node::ReadReg { reg, .. } => Node::ReadReg {
                dst: output,
                reg: *reg,
            },
            Node::BinOp { op, a, b, bits, .. } => Node::BinOp {
                dst: output,
                op: *op,
                a: input_map[a],
                b: input_map[b],
                bits: *bits,
            },
            Node::UnOp { op, a, bits, .. } => Node::UnOp {
                dst: output,
                op: *op,
                a: input_map[a],
                bits: *bits,
            },
            Node::Compare { op, a, b, .. } => Node::Compare {
                dst: output,
                op: *op,
                a: input_map[a],
                b: input_map[b],
            },
            Node::Convert {
                kind, a, to_bits, ..
            } => Node::Convert {
                dst: output,
                kind: *kind,
                a: input_map[a],
                to_bits: *to_bits,
            },
            Node::Select {
                cond,
                if_true,
                if_false,
                ..
            } => Node::Select {
                dst: output,
                cond: input_map[cond],
                if_true: input_map[if_true],
                if_false: input_map[if_false],
            },
            Node::ExtractElement {
                vector,
                lane,
                element_bits,
                ..
            } => Node::ExtractElement {
                dst: output,
                vector: input_map[vector],
                lane: *lane,
                element_bits: *element_bits,
            },
            Node::InsertElement {
                vector,
                element,
                lane,
                total_bits,
                ..
            } => Node::InsertElement {
                dst: output,
                vector: input_map[vector],
                element: input_map[element],
                lane: *lane,
                total_bits: *total_bits,
            },
            _ => return None,
        };
        cloned.rewrite_inputs(|input| input);
        mapped.insert(value, output);
        widths.push((output, source.value_bits[value.0 as usize]));
        nodes.push(cloned);
        Some(output)
    }

    copy(
        root,
        root,
        target_root,
        source,
        &definitions,
        &mut mapped,
        &mut nodes,
        &mut widths,
        &mut next_value,
    )?;
    let ids = (0..nodes.len())
        .map(|_| {
            let id = NodeId(next_node);
            next_node += 1;
            id
        })
        .collect();
    Some((nodes, ids, widths))
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{
        BinOp, ControlEffect, IrEmitter, PcDerivedConstantOrigin, ProgramCounterBase, RegisterDesc,
        ResourceLimits, SemanticPathElement, SemanticProgramIdentity, SemanticProgramRevision,
        SemanticSite, SemanticSiteRefinement,
    };

    use super::*;
    use crate::ir::{BasicBlock, BlockId, RtlEmitter, Terminator};

    fn source_fragment() -> crate::ir::Fragment {
        let mut emitter = RtlEmitter::new();
        let input = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let seven = emitter.imm(7, 64);
        let expression = emitter.binop(BinOp::Xor, input, seven, 64);
        emitter.write_reg(RegisterDesc::physical(0, 1, 64), expression);
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    fn consumer_fragment() -> crate::ir::Fragment {
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(RegisterDesc::physical(0, 1, 64));
        emitter.write_reg(RegisterDesc::physical(2, 1, 64), value);
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    fn provenance_test_site(op: u32) -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "ir.expression-provenance-test",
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

    fn pc_derived_source_fragment(address: u64) -> crate::ir::Fragment {
        let mut emitter = RtlEmitter::new();
        let pc_site = provenance_test_site(0)
            .try_refine(
                SemanticSiteRefinement::new().with_pc_derived_constant(
                    PcDerivedConstantOrigin::relocatable(
                        ProgramCounterBase::InstructionAddress,
                        address,
                        0,
                    ),
                ),
                &ResourceLimits::STANDARD,
            )
            .unwrap();
        emitter.set_semantic_site(Some(pc_site.as_ref()));
        let value = emitter.imm(address, 64);
        emitter.set_semantic_site(Some(provenance_test_site(1).as_ref()));
        emitter.write_reg(RegisterDesc::physical(0, 1, 64), value);
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    fn function(fragments: Vec<crate::ir::Fragment>) -> Function {
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments = fragments;
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        function
    }

    /// An exchange writes each register's old value to the other; a later read of either must
    /// not be forwarded as a read of the other, which by then holds the swapped value.
    #[test]
    fn does_not_forward_a_read_its_own_fragment_overwrote() {
        let mut emitter = RtlEmitter::new();
        let a = emitter.reg(RegisterDesc::physical(0, 1, 64));
        let c = emitter.reg(RegisterDesc::physical(1, 1, 64));
        emitter.write_reg(RegisterDesc::physical(0, 1, 64), c);
        emitter.write_reg(RegisterDesc::physical(1, 1, 64), a);
        let exchange = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut emitter = RtlEmitter::new();
        let old_a = emitter.reg(RegisterDesc::physical(1, 1, 64));
        emitter.write_reg(RegisterDesc::physical(2, 1, 64), old_a);
        let consumer = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut function = function(vec![exchange, consumer]);
        let stats = function
            .forward_pure_register_expressions(
                &crate::x86::X86_MANIFEST,
                &ExpressionForwardConfig::strict(),
            )
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 0);
    }

    #[test]
    fn forwards_pure_expression_across_instruction_fragment() {
        let mut function = function(vec![source_fragment(), consumer_fragment()]);
        let stats = function
            .forward_pure_register_expressions(
                &crate::x86::X86_MANIFEST,
                &ExpressionForwardConfig::strict(),
            )
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 1);
        let consumer = &function.blocks[&BlockId(0)].fragments[1];
        assert!(consumer
            .nodes
            .iter()
            .any(|node| matches!(node, Node::BinOp { op: BinOp::Xor, .. })));
        assert!(!consumer
            .nodes
            .iter()
            .any(|node| { matches!(node, Node::ReadReg { reg, .. } if reg.id.cid == 0) }));
    }

    #[test]
    fn refuses_to_forward_pc_derived_literal_across_fragments() {
        let mut function = function(vec![
            pc_derived_source_fragment(0x1000),
            consumer_fragment(),
        ]);

        let stats = function
            .forward_pure_register_expressions(
                &crate::x86::X86_MANIFEST,
                &ExpressionForwardConfig::strict(),
            )
            .unwrap();

        assert_eq!(stats.register_reads_replaced, 0);
        assert!(function.blocks[&BlockId(0)].fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::ReadReg { reg, .. } if reg.id.cid == 0)));
    }

    #[test]
    fn forwards_typed_lane_expression_without_opaque_fallback() {
        let mut source = RtlEmitter::new();
        let input = source.reg(RegisterDesc::physical(1, 1, 64));
        let lane = source.extract_element(input, 3, 8);
        let packed = source.insert_element(input, lane, 0, 64);
        source.write_reg(RegisterDesc::physical(0, 1, 64), packed);
        let source = source.finish_legacy(ControlEffect::FallThrough);

        let mut function = function(vec![source, consumer_fragment()]);
        let stats = function
            .forward_pure_register_expressions(
                &crate::x86::X86_MANIFEST,
                &ExpressionForwardConfig::strict(),
            )
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 1);
        let consumer = &function.blocks[&BlockId(0)].fragments[1];
        assert!(consumer
            .nodes
            .iter()
            .any(|node| matches!(node, Node::ExtractElement { lane: 3, .. })));
        assert!(consumer
            .nodes
            .iter()
            .any(|node| matches!(node, Node::InsertElement { lane: 0, .. })));
        assert!(!consumer.nodes.iter().any(|node| {
            matches!(
                node,
                Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. }
                    if descriptor.identity.name.starts_with("vec.")
            )
        }));
    }

    #[test]
    fn explicit_unobserved_fault_state_assumption_can_cross_boundary() {
        let mut faulting = RtlEmitter::new();
        let address = faulting.reg(RegisterDesc::physical(3, 1, 64));
        let _ = faulting.load(address, crate::ir::test_memory_request(8));
        let faulting = faulting.finish_legacy(ControlEffect::FallThrough);

        let mut strict = function(vec![
            source_fragment(),
            faulting.clone(),
            consumer_fragment(),
        ]);
        let stats = strict
            .forward_pure_register_expressions(
                &crate::x86::X86_MANIFEST,
                &ExpressionForwardConfig::strict(),
            )
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 0);

        let mut aggressive = function(vec![source_fragment(), faulting, consumer_fragment()]);
        let stats = aggressive
            .forward_pure_register_expressions(
                &crate::x86::X86_MANIFEST,
                &ExpressionForwardConfig::assume_fault_boundary_register_state_unobserved(),
            )
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 1);
    }

    #[test]
    fn selected_memory_class_roots_cut_only_matching_forwarding_paths() {
        fn faulting(class: architectura_core::MemoryAccessClass) -> crate::ir::Fragment {
            let mut emitter = RtlEmitter::new();
            let address = emitter.reg(RegisterDesc::physical(3, 1, 64));
            let mut request = crate::ir::test_memory_request(8);
            request.class = class;
            let _ = emitter.load(address, request);
            emitter.finish_legacy(ControlEffect::FallThrough)
        }

        let config = ExpressionForwardConfig {
            exceptional_state: ExceptionalStateRoots {
                memory: crate::ir::MemoryObservationRoots::Explicit(vec![
                    architectura_core::MemoryAccessClass::Stack,
                ]),
                ..ExceptionalStateRoots::assume_unobserved()
            },
        };
        let mut ordinary = function(vec![
            source_fragment(),
            faulting(architectura_core::MemoryAccessClass::NormalData),
            consumer_fragment(),
        ]);
        let ordinary_stats = ordinary
            .forward_pure_register_expressions(&crate::x86::X86_MANIFEST, &config)
            .unwrap();
        assert_eq!(ordinary_stats.register_reads_replaced, 1);

        let mut stack = function(vec![
            source_fragment(),
            faulting(architectura_core::MemoryAccessClass::Stack),
            consumer_fragment(),
        ]);
        let stack_stats = stack
            .forward_pure_register_expressions(&crate::x86::X86_MANIFEST, &config)
            .unwrap();
        assert_eq!(stack_stats.register_reads_replaced, 0);
    }
}
