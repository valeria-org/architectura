use archsem_core::{ControlEffect, IrEmitter, RegisterDesc, RegisterWritePolicy};
use archsem_record::{ActionRecorder, SemanticAction};

use crate::{
    BasicBlock, BlockId, DependencyKind, EffectSummary, EffectSummaryConfig, FingerprintLimits,
    Fragment, Function, Node, OptimizeConfig, RegisterDceConfig, RegisterSsa, RtlEmitter,
    Terminator,
};

fn reg(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, archsem_x86::regmap::ARCH, bits)
}

fn fragment(build: impl FnOnce(&mut RtlEmitter)) -> Fragment {
    let mut emitter = RtlEmitter::new();
    build(&mut emitter);
    emitter.finish_legacy(ControlEffect::FallThrough)
}

fn function(fragments: Vec<Fragment>) -> Function {
    let mut block = BasicBlock::new(BlockId(0), 0x1000);
    block.fragments = fragments;
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    function.insert_block(block);
    function.mark_complete().unwrap();
    function
}

#[test]
fn guard_is_a_control_dependency_and_survives_optimization_and_replay() {
    let rax = reg(archsem_x86::regmap::RAX, 32);
    let mut captured = fragment(|e| {
        let value = e.imm(7, 32);
        let predicate = e.imm(0, 1);
        e.write_reg_cond_with_policy(rax, value, predicate, RegisterWritePolicy::ZeroUpper);
    });
    captured.optimize(OptimizeConfig::default()).unwrap();
    let (event, value, predicate) = captured
        .nodes_with_ids()
        .find_map(|(event, node)| {
            if let Node::WriteRegCond { value, cond, .. } = node {
                Some((event, *value, *cond))
            } else {
                None
            }
        })
        .unwrap();
    let graph = captured.event_graph().unwrap();
    assert!(graph.dependencies().iter().any(
        |edge| edge.target == event && edge.kind == DependencyKind::ControlPredicate(predicate)
    ));
    assert!(graph
        .dependencies()
        .iter()
        .any(|edge| edge.target == event && edge.kind == DependencyKind::Value(value)));
    let mut recorder = ActionRecorder::new();
    let control = captured.replay(&mut recorder).unwrap();
    let record = recorder.finish(control).unwrap();
    record.validate().unwrap();
    assert!(record.semantic_actions().any(|action| matches!(action,
        SemanticAction::WriteRegCond { reg, policy: RegisterWritePolicy::ZeroUpper, .. } if *reg == rax)));
}

#[test]
fn guarded_commit_has_a_distinct_canonical_definition() {
    let make = |guarded| {
        fragment(|e| {
            let value = e.imm(7, 64);
            let predicate = e.imm(1, 1);
            let rax = reg(archsem_x86::regmap::RAX, 64);
            if guarded {
                e.write_reg_cond_with_policy(rax, value, predicate, RegisterWritePolicy::Default);
            } else {
                e.write_reg(rax, value);
            }
        })
    };
    assert_ne!(
        make(true)
            .semantic_definition_fingerprint(FingerprintLimits::default())
            .unwrap(),
        make(false)
            .semantic_definition_fingerprint(FingerprintLimits::default())
            .unwrap()
    );
}

#[test]
fn malformed_commit_predicates_fail_before_replay_mutates_the_backend() {
    let mut captured = fragment(|e| {
        let value = e.imm(7, 64);
        let predicate = e.imm(0, 1);
        e.write_reg_cond_with_policy(
            reg(archsem_x86::regmap::RAX, 64),
            value,
            predicate,
            RegisterWritePolicy::Default,
        );
    });
    captured.value_bits[1] = 2;
    let mut recorder = ActionRecorder::new();
    assert!(matches!(
        captured.replay(&mut recorder),
        Err(crate::ReplayError::InvalidFragment(_))
    ));
    assert!(recorder.actions.is_empty());
}

#[test]
fn summary_composition_qualifies_guard_values() {
    let rax = reg(archsem_x86::regmap::RAX, 64);
    let observable = [rax];
    let config = EffectSummaryConfig::with_manifest(&archsem_x86::X86_MANIFEST, &observable);
    let make = |predicate| {
        fragment(|e| {
            let value = e.imm(7, 64);
            let cond = e.imm(predicate, 1);
            e.write_reg_cond_with_policy(rax, value, cond, RegisterWritePolicy::Default);
        })
        .effect_summary(config)
        .unwrap()
    };
    let composed = EffectSummary::compose_straight_line(&[make(0), make(1)]).unwrap();
    assert_eq!(
        composed
            .register_writes()
            .map(|(_, write)| (write.value.fragment, write.condition.unwrap().fragment))
            .collect::<Vec<_>>(),
        vec![(0, 0), (1, 1)]
    );
    // A potential write is not a claim that the register is always preserved.
    assert!(composed.preserved_registers().is_empty());
}

#[test]
fn guarded_full_and_zero_upper_writes_retain_prior_ssa_state() {
    for width in [32, 64] {
        let function = function(vec![fragment(|e| {
            let value = e.imm(7, width);
            let predicate = e.imm(0, 1);
            e.write_reg_cond_with_policy(
                reg(archsem_x86::regmap::RAX, width),
                value,
                predicate,
                RegisterWritePolicy::Default,
            );
        })]);
        let ssa = RegisterSsa::build(&function, &archsem_x86::X86_MANIFEST).unwrap();
        ssa.validate(&function, &archsem_x86::X86_MANIFEST).unwrap();
        let write = ssa.writes.values().next().unwrap();
        assert_eq!(write.reg.bits, 64);
        assert_eq!(write.prior, Some(ssa.entry_state[&BlockId(0)][&write.reg]));
        assert_ne!(write.prior, Some(write.output));
    }
}

#[test]
fn guarded_write_invalidates_cross_fragment_forwarding() {
    let rax = reg(archsem_x86::regmap::RAX, 64);
    let mut function = function(vec![
        fragment(|e| {
            let value = e.imm(42, 64);
            e.write_reg(rax, value);
        }),
        fragment(|e| {
            let value = e.imm(7, 64);
            let guard = e.reg(reg(archsem_x86::regmap::RCX, 1));
            e.write_reg_cond_with_policy(rax, value, guard, RegisterWritePolicy::Default);
        }),
        fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(reg(archsem_x86::regmap::RBX, 64), value);
        }),
    ]);
    function
        .forward_pure_register_expressions(
            &archsem_x86::X86_MANIFEST,
            &crate::ExpressionForwardConfig::strict(),
        )
        .unwrap();
    assert!(function.block(BlockId(0)).unwrap().fragments[2]
        .nodes
        .iter()
        .any(|node| matches!(node, Node::ReadReg { reg, .. } if *reg == rax)));
}

#[test]
fn guarded_stack_pointer_updates_reject_fixed_stack_analysis() {
    let mut function = function(vec![fragment(|e| {
        let value = e.imm(0x4000, 64);
        let guard = e.imm(0, 1);
        e.write_reg_cond_with_policy(
            reg(archsem_x86::regmap::RSP, 64),
            value,
            guard,
            RegisterWritePolicy::Default,
        );
    })]);
    assert!(matches!(
        function.optimize_stack_memory(
            &archsem_x86::X86_MANIFEST,
            &crate::StackMemoryConfig::analysis()
        ),
        Err(crate::StackMemoryError::UnstableStackPointer(_))
    ));
}

#[test]
fn guarded_write_does_not_kill_an_earlier_live_parent_definition() {
    let rax = reg(archsem_x86::regmap::RAX, 64);
    let mut function = function(vec![fragment(|e| {
        let prior = e.imm(0xfedc_ba98_7654_3210, 64);
        e.write_reg(rax, prior);
        let next = e.imm(7, 32);
        let predicate = e.reg(reg(archsem_x86::regmap::RBX, 1));
        e.write_reg_cond_with_policy(
            reg(archsem_x86::regmap::RAX, 32),
            next,
            predicate,
            RegisterWritePolicy::ZeroUpper,
        );
    })]);
    function
        .eliminate_dead_register_writes(&archsem_x86::X86_MANIFEST, &RegisterDceConfig::default())
        .unwrap();
    let nodes = &function.block(BlockId(0)).unwrap().fragments[0].nodes;
    assert!(nodes
        .iter()
        .any(|node| matches!(node, Node::WriteReg { reg, .. } if *reg == rax)));
    assert!(nodes
        .iter()
        .any(|node| matches!(node, Node::WriteRegCond { .. })));
}

#[test]
fn constant_propagation_respects_false_true_and_unknown_guards() {
    let prior = 0xfedc_ba98_7654_3210;
    for predicate in [Some(0), Some(1), None] {
        let rax = reg(archsem_x86::regmap::RAX, 64);
        let mut function = function(vec![
            fragment(|e| {
                let value = e.imm(prior, 64);
                e.write_reg(rax, value);
            }),
            fragment(|e| {
                let value = e.imm(7, 32);
                let cond = match predicate {
                    Some(value) => e.imm(value, 1),
                    None => e.reg(reg(archsem_x86::regmap::RCX, 1)),
                };
                e.write_reg_cond_with_policy(
                    reg(archsem_x86::regmap::RAX, 32),
                    value,
                    cond,
                    RegisterWritePolicy::ZeroUpper,
                );
            }),
            fragment(|e| {
                let value = e.reg(rax);
                e.write_reg(reg(archsem_x86::regmap::RBX, 64), value);
            }),
        ]);
        function
            .propagate_register_constants(&archsem_x86::X86_MANIFEST)
            .unwrap();
        let nodes = &function.block(BlockId(0)).unwrap().fragments[2].nodes;
        if let Some(predicate) = predicate {
            let expected = if predicate == 0 { prior } else { 7 };
            assert!(nodes
                .iter()
                .any(|node| matches!(node, Node::Const { value, .. } if *value == expected)));
            assert!(!nodes
                .iter()
                .any(|node| matches!(node, Node::ReadReg { reg, .. } if *reg == rax)));
        } else {
            assert!(nodes
                .iter()
                .any(|node| matches!(node, Node::ReadReg { reg, .. } if *reg == rax)));
        }
    }
}
