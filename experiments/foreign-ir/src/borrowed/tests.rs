use super::{execute::Visitor, fixtures::*, *};
use crate::{solve, Budget, Stop, Work};
use bitwright::{
    memory::{Endian, Memory},
    BitVec, SymbolKey,
};
const MODES: [Mode; 3] = [Mode::Handwritten, Mode::Eager, Mode::Lazy];

fn check(l: &Program, r: &Program, mode: Mode) -> Report {
    compare(
        l.graph(),
        r.graph(),
        mode,
        limits(),
        |_| false,
        &mut Timings::default(),
    )
}

#[test]
fn replay_rejects_mismatched_input_and_choice_widths() {
    for (key, width) in [
        (0, Width::W16),
        (1, Width::W1),
        (2, Width::W8),
        (1 << 32, Width::W16),
    ] {
        let model = vec![(SymbolKey::U64(key), BitVec::zero(width))];
        assert_eq!(Input::try_from(model), Err(Stop::BadWitness));
    }
}

#[test]
fn same_graph_same_observations_and_replayed_models() {
    for (name, l, r) in cases() {
        for mode in MODES {
            let report = check(&l, &r, mode);
            match name {
                "identity" | "swaps" | "sparse" | "dense" | "selected" => {
                    assert_eq!(report.decision, Decision::Equal, "{mode:?} {name}")
                }
                "open" => assert_eq!(report.decision, Decision::Unknown(Stop::Unresolved)),
                "partial" => {
                    let Decision::InconclusiveWithOpenEdge(i) = report.decision else {
                        panic!("{mode:?} {name} {report:?}")
                    };
                    assert_eq!(i.d, 1);
                    assert_eq!(
                        interpret(l.graph(), &i, 32).unwrap().destination,
                        Destination::Cut(5)
                    );
                    assert_eq!(
                        interpret(r.graph(), &i, 32).unwrap().destination,
                        Destination::Return(1)
                    );
                    let mut complete = l.clone();
                    complete.successor = r.successor.clone();
                    assert_eq!(check(&complete, &r, mode).decision, Decision::Equal);
                }
                "unsupported" => assert_eq!(report.decision, Decision::Unknown(Stop::Unsupported)),
                _ => {
                    let Decision::Different(i) = report.decision else {
                        panic!("{mode:?} {name} {report:?}")
                    };
                    assert_ne!(
                        interpret(l.graph(), &i, 32).unwrap(),
                        interpret(r.graph(), &i, 32).unwrap()
                    );
                    if name == "wide_shift" {
                        assert!(i.count >= 256);
                    }
                }
            }
        }
        let expected = MODES.map(|m| check(&l, &r, m));
        std::thread::scope(|s| {
            let workers = MODES.map(|m| {
                s.spawn({
                    let (l, r) = (&l, &r);
                    move || check(l, r, m)
                })
            });
            assert_eq!(expected, workers.map(|t| t.join().unwrap()));
        });
    }
}

#[test]
fn saved_paths_reuse_real_memory_and_drop_stale_cut_observations() {
    for mode in MODES {
        let graph = diamond();
        let mut cx = Context::new();
        let mut memory = Memory::new("bytes", Width::W8, Width::W8, Endian::Little).zeroed();
        let mut b = Budget {
            limits: limits(),
            work: Work::default(),
            cancelled: &mut |_| false,
        };
        let args = [0, 1, 2].map(|i| cx.symbol(SymbolKey::U64(i), Width::W8).unwrap());
        let count = cx.symbol(SymbolKey::U64(3), Width::W16).unwrap();
        let initial = memory.initial();
        let mut times = Timings::default();
        let other = diamond();
        let mut replacement = graph.successor.clone().unwrap();
        replacement.end = End::Fault(42);
        let partial = Graph {
            prefix: &graph.blocks,
            discovered: None,
        };
        let mut v = Visitor {
            graph: partial,
            mode,
            memory: &mut memory,
            count,
            times: &mut times,
        };
        let mut saved = v.start(args, initial, &mut cx, &mut b).unwrap();
        v.cuts(&mut saved, &mut cx, &mut b).unwrap();
        assert_eq!(saved.open.len(), 2);
        let cuts: Vec<_> = saved
            .exits
            .iter()
            .filter(|e| e.observation.destination == Destination::Cut(5))
            .collect();
        assert_eq!(cuts.len(), 2);
        assert!(cuts.iter().any(|e| e.observation.accesses.len() == 2));
        assert!(cuts.iter().all(|e| e.observation.open_choices.len() == 1));
        assert_eq!(
            v.discover(&mut saved, other.graph(), &mut cx, &mut b),
            Err(Stop::StaleFrontier)
        );
        let before = b.work.visits;
        v.discover(&mut saved, graph.graph(), &mut cx, &mut b)
            .unwrap();
        assert_eq!(b.work.visits - before, 2);
        assert!(saved.open.is_empty());
        // A second discovery cannot silently preserve the exits from the
        // old successor while changing the meaning of its block identity.
        let changed = Graph {
            prefix: &graph.blocks,
            discovered: Some(&replacement),
        };
        assert_eq!(
            v.discover(&mut saved, changed, &mut cx, &mut b),
            Err(Stop::StaleFrontier)
        );
        let fresh = v.start(args, initial, &mut cx, &mut b).unwrap();
        assert_eq!(fresh.exits.len(), saved.exits.len());
        let delta = compare::mismatch(
            &mut cx,
            &saved.exits,
            &fresh.exits,
            &mut b,
            &mut Timings::default(),
        )
        .unwrap();
        assert!(solve(&mut cx, delta, &mut b).unwrap().is_none());
    }
}

#[test]
fn simultaneous_back_edges_and_fresh_correlated_choices() {
    for mode in MODES {
        let mut program = swaps();
        let mut cx = Context::new();
        let mut memory = Memory::new("m", Width::W8, Width::W8, Endian::Little).zeroed();
        let mut b = Budget {
            limits: limits(),
            work: Work::default(),
            cancelled: &mut |_| false,
        };
        let args = [3, 9, 0].map(|n| cx.constant_u64(Width::W8, n).unwrap());
        let count = cx.zero(Width::W16).unwrap();
        let initial = memory.initial();
        let mut times = Timings::default();
        let mut v = Visitor {
            graph: program.graph(),
            mode,
            memory: &mut memory,
            count,
            times: &mut times,
        };
        let p = v.start(args, initial, &mut cx, &mut b).unwrap();
        assert_eq!(p.exits.len(), 1);
        assert_eq!(b.work.forks, 0, "fixed trip counts require no path copies");
        let result = p.exits[0].observation.live.unwrap();
        assert_eq!(
            result.map(|v| cx.as_const(v.bits()).unwrap().unwrap().to_u64().unwrap()),
            [9, 3, 3]
        );
        // Keep a different choice on each back-edge. An epoch-insensitive
        // cache would return the same byte for all three visits.
        program.blocks[0].code[5] = Inst::Xor(7, 2);
        let mut v = Visitor {
            graph: program.graph(),
            mode,
            memory: &mut memory,
            count,
            times: &mut times,
        };
        let p = v.start(args, initial, &mut cx, &mut b).unwrap();
        let inputs = [1, 4, 16]
            .into_iter()
            .enumerate()
            .map(|(i, k)| {
                (
                    SymbolKey::U64((9 << 32) + i as u64),
                    BitVec::from_u64(Width::W8, k).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        let output = p.exits[0].observation.live.unwrap().map(|v| v.bits());
        let actual = cx.eval(&output, &inputs[..]).unwrap();
        assert_eq!(
            actual
                .iter()
                .map(|v| v.to_u64().unwrap())
                .collect::<Vec<_>>(),
            [14, 22, 3]
        );
    }
}

#[test]
fn faults_invalid_branches_missing_inputs_and_order_remain_visible() {
    use Inst::*;
    let mut l = diamond();
    l.blocks[0].code[1] = PartialDiv(0, 1);
    let mut r = l.clone();
    r.blocks[0].code[1] = Div(0, 1);
    for mode in MODES {
        assert!(matches!(check(&l,&r,mode).decision,Decision::Different(i) if i.d==0));
        let mut a = diamond();
        let mut b = a.clone();
        a.blocks[1].end = End::Fault(1);
        b.blocks[1].end = End::Fault(2);
        assert!(matches!(
            check(&a, &b, mode).decision,
            Decision::Different(_)
        ));
        b.blocks[1].end = End::Fault(1);
        b.blocks[1].code.push(Store(2, 7));
        assert!(matches!(
            check(&a, &b, mode).decision,
            Decision::Different(_)
        ));
        for bad in [Add(30, 0), Add(8, 0), Add(10, 0)] {
            b.blocks[1].code.push(bad);
            assert_eq!(
                check(&b, &b, mode).decision,
                Decision::Unknown(Stop::MissingDefinition)
            );
            b.blocks[1].code.pop();
        }
        for mutation in 1..=12 {
            let mut other = diamond();
            other.blocks[1].code[4] = Const(90 + mutation);
            assert!(matches!(
                check(&diamond(), &other, mode).decision,
                Decision::Different(_)
            ));
        }
    }
}

#[test]
fn no_success_on_resource_exits_or_late_cancellation() {
    let p = diamond();
    let g = p.graph();
    for mode in MODES {
        let run = |limits| compare(g, g, mode, limits, |_| false, &mut Timings::default()).decision;
        for (limit, stop) in [
            (
                Limits {
                    steps: 2,
                    ..limits()
                },
                Stop::Steps,
            ),
            (
                Limits {
                    visits: 2,
                    ..limits()
                },
                Stop::Visits,
            ),
            (
                Limits {
                    memory_ops: 3,
                    ..limits()
                },
                Stop::Memory,
            ),
            (
                Limits {
                    expressions: 5,
                    ..limits()
                },
                Stop::Expressions,
            ),
            (
                Limits {
                    solver_slices: 0,
                    ..limits()
                },
                Stop::Search,
            ),
            (
                Limits {
                    circuit_nodes: 0,
                    ..limits()
                },
                Stop::Circuit,
            ),
        ] {
            assert_eq!(run(limit), Decision::Unknown(stop));
        }
        let mut n = 0;
        compare(
            g,
            g,
            mode,
            limits(),
            |_| {
                n += 1;
                false
            },
            &mut Timings::default(),
        );
        let mut polls = 0;
        let r = compare(
            g,
            g,
            mode,
            limits(),
            |_| {
                polls += 1;
                polls == n
            },
            &mut Timings::default(),
        );
        assert_eq!(r.decision, Decision::Unknown(Stop::Cancelled));
    }
}

#[test]
fn prove_generic_paths_against_the_handwritten_visitor_and_reject_missing_coverage() {
    for (name, l, r) in cases() {
        for p in [l, r] {
            let mut cx = Context::new();
            let mut memory = Memory::new("bytes", Width::W8, Width::W8, Endian::Little).zeroed();
            let mut b = Budget {
                limits: limits(),
                work: Work::default(),
                cancelled: &mut |_| false,
            };
            let x = cx.symbol(SymbolKey::U64(0), Width::W8).unwrap();
            let d = cx.symbol(SymbolKey::U64(1), Width::W8).unwrap();
            let zero = cx.zero(Width::W8).unwrap();
            let count = cx.symbol(SymbolKey::U64(2), Width::W16).unwrap();
            let initial = memory.initial();
            let mut times = Timings::default();
            let [hand, eager, lazy] = MODES.map(|mode| {
                let mut v = Visitor {
                    graph: p.graph(),
                    mode,
                    memory: &mut memory,
                    count,
                    times: &mut times,
                };
                let mut paths = v.start([x, d, zero], initial, &mut cx, &mut b)?;
                v.cuts(&mut paths, &mut cx, &mut b)?;
                Ok::<_, Stop>(paths)
            });
            let expected = match hand {
                Ok(paths) => paths,
                Err(stop) => {
                    assert_eq!(name, "unsupported");
                    assert_eq!(eager.err(), Some(stop));
                    assert_eq!(lazy.err(), Some(stop));
                    continue;
                }
            };
            for actual in [eager, lazy] {
                let paths = actual.unwrap();
                assert_eq!(paths.open.len(), expected.open.len());
                let delta = compare::mismatch(
                    &mut cx,
                    &expected.exits,
                    &paths.exits,
                    &mut b,
                    &mut Timings::default(),
                )
                .unwrap();
                assert!(solve(&mut cx, delta, &mut b).unwrap().is_none(), "{name}");
            }
            assert_eq!(
                compare::mismatch(
                    &mut cx,
                    &expected.exits,
                    &[],
                    &mut b,
                    &mut Timings::default()
                ),
                Err(Stop::MissingCoverage)
            );
        }
    }
}

#[test]
fn a_load_is_bound_before_a_later_aliasing_write() {
    use Inst::*;
    let mut before = diamond();
    before.blocks = vec![Block {
        code: vec![Load(2), Const(17), Store(2, 4)],
        end: End::Return(0, [3, 1, 2]),
    }];
    let mut after = before.clone();
    after.blocks[0].code.push(Load(2));
    after.blocks[0].end = End::Return(0, [6, 1, 2]);
    for mode in MODES {
        let mut equivalent = before.clone();
        equivalent.blocks[0].end = End::Return(0, [0, 1, 2]);
        assert_eq!(check(&before, &equivalent, mode).decision, Decision::Equal);
        let mut same_trace = after.clone();
        same_trace.blocks[0].end = End::Return(0, [3, 1, 2]);
        assert!(
            matches!(check(&same_trace,&after,mode).decision,Decision::Different(i) if i.x!=17)
        );
    }
}

#[test]
fn a_masked_invalid_value_cannot_invalidate_a_total_store() {
    use Inst::*;
    let p = Program {
        blocks: vec![Block {
            code: vec![
                PartialDiv(0, 2),
                Select {
                    cond: 2,
                    yes: 3,
                    no: 0,
                    strict: false,
                },
                Store(2, 4),
            ],
            end: End::Return(0, [0, 1, 2]),
        }],
        successor: None,
    };
    let mut other = p.clone();
    other.blocks[0].code[2] = Store(2, 0);
    for mode in MODES {
        assert_eq!(check(&p, &other, mode).decision, Decision::Equal);
    }
}

#[test]
fn longest_local_chain_polls_during_demand_and_rejects_larger_blocks() {
    let mut p = chain(true);
    let code = &mut p.blocks[0].code;
    while code.len() < 253 {
        code.push(Inst::Add((code.len() + 2) as Id, 1));
    }
    p.blocks[0].end = End::Return(0, [255, 1, 2]);
    let g = p.graph();
    let mut last = 0;
    let mut gap = 0;
    let result = compare(
        g,
        g,
        Mode::Lazy,
        limits(),
        |w| {
            gap = gap.max(w.expressions - last);
            last = w.expressions;
            false
        },
        &mut Timings::default(),
    );
    assert_eq!(result.decision, Decision::Equal);
    assert!(gap < 32);
    p.blocks[0].code.push(Inst::Const(0));
    assert_eq!(
        check(&p, &p, Mode::Lazy).decision,
        Decision::Unknown(Stop::Unsupported)
    );
}

#[test]
fn invalid_branch_conditions_cannot_hide_missing_edge_arguments() {
    for mode in MODES {
        let mut p = diamond();
        p.blocks[0].code = vec![Inst::PartialDiv(0, 2), Inst::Store(0, 1)];
        for bad in [4, 255] {
            p.blocks[0].end = End::If(3, Edge(1, [bad, 1, 2]), Edge(1, [0, 1, 2]));
            assert_eq!(
                check(&p, &p, mode).decision,
                Decision::Unknown(Stop::MissingDefinition)
            );
        }
    }
}

#[test]
fn choice_epochs_are_local_to_each_site_and_each_path() {
    for mode in MODES {
        let mut p = diamond();
        // Diverging arms encounter distinct extra sites. The next occurrence
        // of site 1 still has the same epoch on both paths after the join.
        p.blocks[0].code.push(Inst::Choice(1));
        p.blocks[1].code.push(Inst::Choice(255));
        p.blocks[2].code.push(Inst::Choice(0));
        p.blocks[3].code[2] = Inst::Choice(1);
        let mut same = p.clone();
        same.blocks[1].code.pop();
        same.blocks[2].code.pop();
        assert_eq!(check(&p, &same, mode).decision, Decision::Equal);
        p.blocks[1].code.push(Inst::Choice(1));
        assert!(
            matches!(check(&p, &same, mode).decision, Decision::Different(i) if i.x < 128 && i.d == 1)
        );
    }
}
