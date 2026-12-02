use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BlockId, BlockValue, CfgTarget, Function, FunctionError, Terminator};

#[derive(Clone, Default, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct CfgCanonicalizeStats {
    pub jumps_threaded: usize,
    pub blocks_coalesced: usize,
    pub blocks_removed: usize,
    pub mappings: crate::ir::FunctionTransformMappings,
}

impl Function {
    /// Canonicalize structurally redundant CFG nodes without interpreting
    /// indirect targets or architecture state. Empty jump trampolines are
    /// threaded, then uniquely-owned linear successors are merged.
    pub fn canonicalize_cfg(&mut self) -> Result<CfgCanonicalizeStats, FunctionError> {
        self.transactional_transform(Self::canonicalize_cfg_in_place)
    }

    fn canonicalize_cfg_in_place(&mut self) -> Result<CfgCanonicalizeStats, FunctionError> {
        self.ensure_destructive_transform_allowed()?;
        self.validate()?;
        let mapping_snapshot = crate::ir::origin::FunctionMappingSnapshot::capture(self);
        let mut event_remaps = BTreeMap::new();
        let mut value_remaps = BTreeMap::new();
        let mut stats = CfgCanonicalizeStats::default();

        // With any indirect transfer, every materialized block is a possible
        // address-taken/re-entry target. Predecessor counts are therefore not
        // closed, so neither trampoline deletion nor unique-owner coalescing
        // is justified. Keep canonicalization a successful conservative no-op.
        if self
            .blocks
            .values()
            .any(|block| block.terminator.has_indirect_target())
        {
            stats.mappings = mapping_snapshot.finish(self, &event_remaps, &value_remaps);
            return Ok(stats);
        }

        loop {
            let normal_predecessors = self.predecessors(false);
            let all_predecessors = self.predecessors(true);
            let candidates: BTreeMap<_, _> = self
                .blocks
                .iter()
                .filter_map(|(&id, block)| {
                    if id == self.entry
                        || !block.fragments.is_empty()
                        || !block.exceptional_edges.is_empty()
                        || normal_predecessors.get(&id) != all_predecessors.get(&id)
                    {
                        return None;
                    }
                    let Terminator::Jump(target) = &block.terminator else {
                        return None;
                    };
                    if matches!(target, CfgTarget::Block { block, .. } if *block == id) {
                        None
                    } else {
                        Some((id, target.clone()))
                    }
                })
                .collect();
            if candidates.is_empty() {
                break;
            }
            let mut removed = BTreeSet::new();
            for block in self.blocks.values_mut() {
                let rewritten =
                    rewrite_terminator_targets(&mut block.terminator, &candidates, &mut removed);
                stats.jumps_threaded += rewritten;
                if rewritten != 0
                    && let Some(fragment) = block.fragments.last_mut()
                {
                    fragment
                        .transform_event_origin(crate::ir::EventId::TERMINAL, "thread-cfg-jump");
                }
            }
            if removed.is_empty() {
                break;
            }
            for id in removed {
                self.blocks.remove(&id);
                stats.blocks_removed += 1;
            }
        }

        loop {
            let normal_predecessors = self.predecessors(false);
            let all_predecessors = self.predecessors(true);
            let candidate = self.blocks.iter().find_map(|(&id, block)| {
                let Terminator::Jump(CfgTarget::Block {
                    block: successor, ..
                }) = &block.terminator
                else {
                    return None;
                };
                let successor = *successor;
                if id == successor
                    || block
                        .exceptional_edges
                        .iter()
                        .any(|edge| edge.target == successor)
                    || normal_predecessors.get(&successor) != Some(&vec![id])
                    || all_predecessors.get(&successor) != Some(&vec![id])
                {
                    return None;
                }
                let successor_block = self.blocks.get(&successor)?;
                (block.mode == successor_block.mode).then_some((id, successor))
            });
            let Some((id, successor)) = candidate else {
                break;
            };
            let fragment_offset = self.blocks[&id].fragments.len();
            for (fragment, item) in self.blocks[&successor].fragments.iter().enumerate() {
                for event in item.events() {
                    let old = crate::ir::EventSite {
                        block: successor,
                        fragment,
                        event: event.identity.id,
                    };
                    event_remaps.insert(
                        old,
                        Some(crate::ir::EventSite {
                            block: id,
                            fragment: fragment + fragment_offset,
                            event: event.identity.id,
                        }),
                    );
                    if let crate::ir::EventOperation::Node(node) = event.operation {
                        for value in node.outputs() {
                            let old = crate::ir::FunctionValueSite {
                                block: successor,
                                fragment,
                                value,
                            };
                            value_remaps.insert(
                                old,
                                Some(crate::ir::FunctionValueSite {
                                    block: id,
                                    fragment: fragment + fragment_offset,
                                    value,
                                }),
                            );
                        }
                    }
                }
            }
            self.remap_ordered_bundle_block(successor, id, fragment_offset);
            let successor_block = self.blocks.remove(&successor).unwrap();
            let block = self.blocks.get_mut(&id).unwrap();
            block.fragments.extend(successor_block.fragments);
            block.terminator = successor_block.terminator;
            if let Some(fragment) = block.fragments.last_mut() {
                fragment.transform_event_origin(crate::ir::EventId::TERMINAL, "coalesce-cfg-block");
            }
            offset_terminator_values(&mut block.terminator, fragment_offset);
            block
                .exceptional_edges
                .extend(
                    successor_block
                        .exceptional_edges
                        .into_iter()
                        .map(|mut edge| {
                            edge.site = crate::ir::EventSite {
                                block: id,
                                fragment: edge.site.fragment + fragment_offset,
                                event: edge.site.event,
                            };
                            edge
                        }),
                );
            stats.blocks_coalesced += 1;
            stats.blocks_removed += 1;
        }

        self.prune_ordered_bundles_with_missing_members();
        self.refresh_ordered_bundles()?;
        self.sync_terminator_roots();
        self.validate()?;
        stats.mappings = mapping_snapshot.finish(self, &event_remaps, &value_remaps);
        Ok(stats)
    }
}

fn rewrite_terminator_targets(
    terminator: &mut Terminator,
    candidates: &BTreeMap<BlockId, CfgTarget>,
    removed: &mut BTreeSet<BlockId>,
) -> usize {
    let mut count = 0;
    visit_targets_mut(terminator, |target| {
        let original = target.clone();
        let mut resolved = original.clone();
        let mut seen = BTreeSet::new();
        let mut path = Vec::new();
        while let CfgTarget::Block {
            block: id,
            context: incoming,
        } = &resolved
        {
            let Some(next) = candidates.get(id) else {
                break;
            };
            // An empty trampoline is transparent only when its outgoing edge
            // starts at the incoming context and does not itself transition
            // decode state. Retain the original edge as the authoritative
            // context transition while replacing only the structural target.
            if incoming.to() != next.context().from()
                || next.context().from() != next.context().to()
            {
                break;
            }
            if !seen.insert(*id) {
                return;
            }
            path.push(*id);
            let context = incoming.clone();
            resolved = match next {
                CfgTarget::Block { block, .. } => CfgTarget::Block {
                    block: *block,
                    context,
                },
                CfgTarget::Direct { va, .. } => CfgTarget::Direct { va: *va, context },
                CfgTarget::Indirect { value, .. } => CfgTarget::Indirect {
                    value: *value,
                    context,
                },
            };
        }
        if resolved != original {
            *target = resolved;
            count += path.len();
            removed.extend(path);
        }
    });
    count
}

fn visit_targets_mut(terminator: &mut Terminator, mut f: impl FnMut(&mut CfgTarget)) {
    match terminator {
        Terminator::Jump(target) => f(target),
        Terminator::Branch {
            taken, fallthrough, ..
        } => {
            f(taken);
            f(fallthrough);
        }
        Terminator::Switch { cases, default, .. } => {
            for (_, target) in cases {
                f(target);
            }
            f(default);
        }
        Terminator::Call {
            target,
            continuation,
        } => {
            f(target);
            if let Some(continuation) = continuation {
                f(continuation);
            }
        }
        Terminator::Repeat { continuation } => f(continuation),
        Terminator::ConditionalTrap { fallthrough, .. } => f(fallthrough),
        Terminator::Return { .. }
        | Terminator::Trap { .. }
        | Terminator::Stop { .. }
        | Terminator::Unreachable => {}
    }
}

fn offset_terminator_values(terminator: &mut Terminator, offset: usize) {
    let offset_value = |value: &mut Option<BlockValue>| {
        if let Some(value) = value {
            value.fragment += offset;
        }
    };
    match terminator {
        Terminator::Jump(target) => offset_target_value(target, offset),
        Terminator::Branch {
            condition,
            taken,
            fallthrough,
        } => {
            offset_value(condition);
            offset_target_value(taken, offset);
            offset_target_value(fallthrough, offset);
        }
        Terminator::Switch {
            selector,
            cases,
            default,
        } => {
            offset_value(selector);
            for (_, target) in cases {
                offset_target_value(target, offset);
            }
            offset_target_value(default, offset);
        }
        Terminator::Call {
            target,
            continuation,
        } => {
            offset_target_value(target, offset);
            if let Some(continuation) = continuation {
                offset_target_value(continuation, offset);
            }
        }
        Terminator::Return { target } => offset_value(target),
        Terminator::Repeat { continuation } => offset_target_value(continuation, offset),
        Terminator::ConditionalTrap {
            condition,
            fallthrough,
            ..
        } => {
            condition.fragment += offset;
            offset_target_value(fallthrough, offset);
        }
        Terminator::Trap { .. } | Terminator::Stop { .. } | Terminator::Unreachable => {}
    }
}

fn offset_target_value(target: &mut CfgTarget, offset: usize) {
    if let CfgTarget::Indirect {
        value: Some(value), ..
    } = target
    {
        value.fragment += offset;
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{ControlEffect, IrEmitter};

    use super::*;
    use crate::ir::{BasicBlock, RtlEmitter};

    fn fragment(value: u64) -> crate::ir::Fragment {
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(value, 1);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.external_roots.push(value);
        fragment
    }

    #[test]
    fn threads_empty_jump_trampoline() {
        let mut function = Function::new(BlockId(0));
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let mut trampoline = BasicBlock::new(BlockId(1), 0x1001);
        trampoline.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(2)));
        let mut exit = BasicBlock::new(BlockId(2), 0x1002);
        exit.terminator = Terminator::Return { target: None };
        function.insert_block(entry);
        function.insert_block(trampoline);
        function.insert_block(exit);
        function.mark_complete().unwrap();

        let stats = function.canonicalize_cfg().unwrap();
        assert_eq!(stats.jumps_threaded, 1);
        assert!(!function.blocks.contains_key(&BlockId(1)));
        assert!(matches!(
            function.blocks[&BlockId(0)].terminator,
            Terminator::Return { target: None }
        ));
    }

    #[test]
    fn coalesces_linear_blocks_and_offsets_terminator_value() {
        let mut function = Function::new(BlockId(0));
        let mut entry = BasicBlock::new(BlockId(0), 0x2000);
        entry.fragments.push(fragment(0));
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let mut tail = BasicBlock::new(BlockId(1), 0x2001);
        tail.fragments.push(fragment(1));
        tail.terminator = Terminator::Return {
            target: Some(BlockValue {
                fragment: 0,
                value: crate::ir::ValueId(0),
            }),
        };
        function.insert_block(entry);
        function.insert_block(tail);
        function.mark_complete().unwrap();

        let stats = function.canonicalize_cfg().unwrap();
        assert_eq!(stats.blocks_coalesced, 1);
        let entry = &function.blocks[&BlockId(0)];
        assert_eq!(entry.fragments.len(), 2);
        assert!(matches!(
            entry.terminator,
            Terminator::Return {
                target: Some(BlockValue { fragment: 1, .. })
            }
        ));
    }

    #[test]
    fn does_not_thread_an_empty_jump_cycle_into_missing_blocks() {
        let mut function = Function::new(BlockId(0));
        let mut entry = BasicBlock::new(BlockId(0), 0x3000);
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let mut first = BasicBlock::new(BlockId(1), 0x3001);
        first.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(2)));
        let mut second = BasicBlock::new(BlockId(2), 0x3002);
        second.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        for block in [entry, first, second] {
            function.insert_block(block);
        }
        function.mark_complete().unwrap();

        let stats = function.canonicalize_cfg().unwrap();
        assert_eq!(stats.jumps_threaded, 0);
        assert_eq!(stats.blocks_coalesced, 1);
        assert_eq!(function.blocks.len(), 2);
        assert!(matches!(
            function.blocks[&BlockId(1)].terminator,
            Terminator::Jump(CfgTarget::Block {
                block: BlockId(1),
                ..
            })
        ));
        function.validate().unwrap();
    }

    #[test]
    fn indirect_target_makes_cfg_canonicalization_a_noop() {
        let mut function = Function::new(BlockId(0));
        let mut entry = BasicBlock::new(BlockId(0), 0x4000);
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let mut trampoline = BasicBlock::new(BlockId(1), 0x4001);
        trampoline.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(2)));
        let mut exit = BasicBlock::new(BlockId(2), 0x4002);
        exit.terminator = Terminator::Return { target: None };

        // This unreachable materialized block still proves the function has an
        // open indirect-entry universe; it may target the trampoline.
        let mut indirect = BasicBlock::new(BlockId(3), 0x4003);
        indirect.fragments.push(fragment(0x4001));
        indirect.terminator = Terminator::Jump(CfgTarget::Indirect {
            value: Some(BlockValue {
                fragment: 0,
                value: crate::ir::ValueId(0),
            }),
            context: crate::ir::test_decode_edge(),
        });
        for block in [entry, trampoline, exit, indirect] {
            function.insert_block(block);
        }
        function.mark_complete().unwrap();

        let stats = function.canonicalize_cfg().unwrap();
        assert_eq!(stats.jumps_threaded, 0);
        assert_eq!(stats.blocks_coalesced, 0);
        assert_eq!(stats.blocks_removed, 0);
        assert!(function.blocks.contains_key(&BlockId(1)));
    }
}
