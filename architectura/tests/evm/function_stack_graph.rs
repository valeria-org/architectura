use architectura::evm::{
    AnalysisLimits, EvmCode, EvmFork, EvmFunction, FunctionStackGraph, FunctionStackValue,
    StackBlockExit, StackBlockId,
};

fn id(leader: u32, entry_height: u16) -> StackBlockId {
    StackBlockId {
        leader,
        entry_height,
    }
}

fn result(block: StackBlockId, offset: u32) -> FunctionStackValue {
    FunctionStackValue::Result { block, offset }
}

fn phi(block: StackBlockId, slot: u16) -> FunctionStackValue {
    FunctionStackValue::Phi { block, slot }
}

fn parse(bytes: &[u8]) -> EvmCode {
    EvmCode::parse(bytes, EvmFork::default()).unwrap()
}

fn graph(bytes: &[u8]) -> FunctionStackGraph {
    EvmFunction::normalize_with_stack_graph(&parse(bytes), &AnalysisLimits::default(), 1 << 20)
        .1
        .unwrap()
}

#[test]
fn diamond_merges_only_distinct_definitions_and_names_incoming_edges() {
    let g = graph(&[
        0x5f, 0x34, 0x60, 10, 0x57, // x; conditional jump to 10
        0x60, 1, 0x60, 13, 0x56, // push 1; jump to join
        0x5b, 0x60, 2, // push 2; fall through to join
        0x5b, 0x01, 0x00, // join: add(x, incoming); stop
    ]);
    let entry = id(0, 0);
    let left = id(5, 1);
    let right = id(10, 1);
    let join = id(13, 2);
    assert_eq!(g.block(entry).unwrap().successors(), &[left, right]);
    let block = g.block(join).unwrap();
    let x = result(entry, 0);
    let merged = phi(join, 1);
    assert_eq!(block.entry(), &[x, merged]);
    assert!(g.phi_inputs(phi(join, 0)).is_none());
    assert_eq!(
        g.phi_inputs(merged).unwrap().collect::<Vec<_>>(),
        [(left, result(left, 5)), (right, result(right, 11))]
    );
    let add = block.instructions().nth(1).unwrap();
    assert_eq!(add.offset, 14);
    assert_eq!(add.inputs, &[merged, x]);
    assert_eq!(add.result, Some(result(join, 14)));
    assert_eq!(block.exit(), &StackBlockExit::End(vec![result(join, 14)]));
}

#[test]
fn loop_carried_arithmetic_phi_and_unchanged_loop_invariant() {
    let g = graph(&[
        0x5f, 0x5f, // invariant and initial counter
        0x5b, 0x60, 1, 0x01, 0x34, 0x60, 2, 0x57, // counter++; branch to 2
        0x00,
    ]);
    let entry = id(0, 0);
    let header = id(2, 2);
    let counter = phi(header, 1);
    let b = g.block(header).unwrap();
    assert_eq!(b.entry(), &[result(entry, 0), counter]);
    let increment = b.instructions().nth(2).unwrap();
    assert_eq!(increment.inputs, &[result(header, 3), counter]);
    assert_eq!(increment.result, Some(result(header, 5)));
    assert_eq!(
        g.phi_inputs(counter).unwrap().collect::<Vec<_>>(),
        [(entry, result(entry, 1)), (header, result(header, 5))]
    );
    assert_eq!(
        g.block(id(10, 2)).unwrap().entry(),
        &[result(entry, 0), result(header, 5)]
    );
}

#[test]
fn mutually_cyclic_slots_collapse_only_for_one_external_definition() {
    for second in [0x80, 0x5f] {
        // DUP1 or a distinct PUSH0 definition
        let g = graph(&[
            0x5f, second, 0x5b, 0x90, // header at 2: swap the two words
            0x5b, 0x34, 0x60, 2, 0x57, // through block 4 and back to 2
            0x00,
        ]);
        let entry = id(0, 0);
        let header = id(2, 2);
        let middle = id(4, 2);
        let x = result(entry, 0);
        if second == 0x80 {
            assert_eq!(
                g.block(entry)
                    .unwrap()
                    .instructions()
                    .nth(1)
                    .unwrap()
                    .result,
                Some(x)
            );
            assert_eq!(g.block(header).unwrap().entry(), &[x, x]);
            assert_eq!(g.block(middle).unwrap().entry(), &[x, x]);
        } else {
            let a = phi(header, 0);
            let b = phi(header, 1);
            assert_eq!(g.block(header).unwrap().entry(), &[a, b]);
            assert_eq!(g.block(middle).unwrap().entry(), &[b, a]);
            assert_eq!(
                g.phi_inputs(a).unwrap().collect::<Vec<_>>(),
                [(entry, x), (middle, b)]
            );
            assert_eq!(
                g.phi_inputs(b).unwrap().collect::<Vec<_>>(),
                [(entry, result(entry, 1)), (middle, a)]
            );
        }
    }
}

#[test]
fn caller_signatures_union_only_within_their_height() {
    for extra in [false, true] {
        let g = graph(&[
            0x60,
            5,
            0x60,
            14,
            0x56, // return to 5 via helper at 14
            0x5b,
            if extra { 0x5f } else { 0x5b }, // extra caller word or another leader
            0x60,
            12,
            0x60,
            14,
            0x56, // return to 12 via same helper
            0x5b,
            0x00,
            0x5b,
            0x5f,
            0x50,
            0x56, // helper: push; pop; return
        ]);
        let helper = id(14, 1);
        let a = g.block(helper).unwrap();
        assert_eq!(
            a.instructions().nth(1).unwrap().result,
            Some(result(helper, 15))
        );
        if extra {
            let deeper = id(14, 2);
            let b = g.block(deeper).unwrap();
            assert_eq!(a.successors(), &[id(5, 0)]);
            assert_eq!(b.successors(), &[id(12, 1)]);
            assert_eq!(a.entry(), &[result(id(0, 0), 0)]);
            assert_eq!(b.entry(), &[result(id(5, 0), 6), result(id(5, 0), 7)]);
            assert_eq!(
                b.instructions().nth(1).unwrap().result,
                Some(result(deeper, 15))
            );
        } else {
            assert_eq!(a.successors(), &[id(5, 0), id(12, 0)]);
            assert_eq!(a.entry(), &[phi(helper, 0)]);
            assert_eq!(g.phi_inputs(a.entry()[0]).unwrap().len(), 2);
        }
    }
}

#[test]
fn unknown_jumps_dispatch_only_to_real_jumpdests_and_stack_faults_have_no_edges() {
    let g = graph(&[
        0x5f, 0x34, 0x56, // carry one word to any JUMPDEST
        0x5b, 0x00, // STOP
        0x5b, 0x50, 0x57, // underflow at JUMPI; no fallthrough
        0x5b, 0xfe, // INVALID
    ]);
    assert_eq!(
        g.block(id(0, 0)).unwrap().successors(),
        &[id(3, 1), id(5, 1), id(8, 1)]
    );
    assert_eq!(
        g.block(id(5, 1)).unwrap().exit(),
        &StackBlockExit::Underflow(7)
    );
    for b in [id(3, 1), id(5, 1), id(8, 1)] {
        assert!(g.block(b).unwrap().successors().is_empty());
    }
    let mut bytes = vec![0x5f; 1025];
    bytes.push(0x5b);
    let overflow = graph(&bytes);
    assert_eq!(overflow.blocks().len(), 1);
    assert_eq!(overflow.blocks()[0].exit(), &StackBlockExit::Overflow(1024));
    assert!(overflow.blocks()[0].successors().is_empty());
}

#[test]
fn invalid_taken_edges_do_not_hide_fallthrough_and_eof_is_not_a_leader() {
    let invalid = graph(&[0x34, 0x60, 0xff, 0x57, 0x00]);
    assert_eq!(invalid.blocks()[0].successors(), &[id(4, 0)]);
    let invalid = graph(&[0x60, 0xff, 0x56]);
    assert!(invalid.blocks()[0].successors().is_empty());
    let eof = graph(&[0x5b, 0x34, 0x5f, 0x57]);
    assert_eq!(eof.blocks().len(), 1);
    assert_eq!(eof.blocks()[0].successors(), &[id(0, 0)]);
    let same = graph(&[0x34, 0x60, 4, 0x57, 0x5b]);
    assert_eq!(same.blocks()[0].successors(), &[id(4, 0)]);
    assert!(same.blocks()[1].successors().is_empty());
}

#[test]
fn budgets_preserve_the_raw_function_without_partial_graph_facts() {
    let mut bytes = vec![0x5f];
    for _ in 0..24 {
        bytes.extend([0x5b, 0x34, 0x56]); // one preserved word around a dense unknown-jump SCC
    }
    let code = parse(&bytes);
    let limits = AnalysisLimits {
        work_budget: 0,
        ..Default::default()
    };
    let (raw, coarse) = EvmFunction::normalize_with_stack_graph(&code, &limits, usize::MAX);
    assert!(coarse.is_none());
    assert!(!raw.precise_analysis());
    assert_eq!(raw.jump_targets()[&3].targets.len(), 24);
    let (raw, ssa) = EvmFunction::normalize_with_stack_ssa(&code, &AnalysisLimits::default());
    assert!(raw.precise_analysis());
    let ssa = ssa.unwrap();
    // Both target enumeration and cross-edge slot resolution are charged.
    for budget in [0, 600, 1100] {
        assert!(ssa.function_graph(budget).is_none());
    }
    let full = ssa.function_graph(10_000).unwrap();
    assert_eq!(full.blocks().len(), 25);
    for block in &full.blocks()[1..] {
        assert_eq!(block.successors().len(), 24);
        assert_eq!(block.entry(), &[result(id(0, 0), 0)]);
    }
}
