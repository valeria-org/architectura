use super::*;
use bitwright::BitVec;

fn run_pair(l: Diamond, r: Diamond) -> Report {
    compare(l, r, Limits::default(), |_| false)
}

fn witness(l: Diamond, r: Diamond) -> Input {
    let report = run_pair(l, r);
    let Verdict::Different(w) = report.verdict else {
        panic!("{report:?}")
    };
    assert_ne!(interpret(l, w).unwrap(), interpret(r, w).unwrap());
    w
}

#[test]
fn arithmetic_and_seeded_mutants_replay_in_rust() {
    let arith = Diamond {
        yes: Op::Add,
        ..BASE
    };
    assert_eq!(run_pair(BASE, BASE).verdict, Verdict::Equal);
    assert_eq!(
        run_pair(
            arith,
            Diamond {
                yes: Op::SubNeg,
                ..BASE
            }
        )
        .verdict,
        Verdict::Equal
    );
    assert_eq!(
        run_pair(
            arith,
            Diamond {
                yes: Op::BitSum,
                ..BASE
            }
        )
        .verdict,
        Verdict::Equal
    );
    for op in [Op::ZeroOnZero, Op::PartialDiv] {
        let changed = Diamond { yes: op, ..BASE };
        let w = witness(BASE, changed);
        assert_eq!(w.d, 0);
        assert!(w.x < 128);
        // A counterexample refutes equivalence. There are also inputs that
        // agree, including one with a zero divisor on the unselected arm.
        for equal in [Input { d: 1, ..w }, Input { x: 128, ..w }] {
            assert_eq!(
                interpret(BASE, equal).unwrap(),
                interpret(changed, equal).unwrap()
            );
        }
    }
    let count = witness(
        BASE,
        Diamond {
            no: Op::TruncatedShift,
            ..BASE
        },
    );
    assert!(count.count >= 256 && count.x >= 128);
    let alias = witness(
        BASE,
        Diamond {
            swap_stores: true,
            ..BASE
        },
    );
    assert!(alias.x < 128 && alias.x & 1 == 0);
    for n in 2..=21 {
        let w = witness(
            BASE,
            Diamond {
                successor: Some(n),
                ..BASE
            },
        );
        assert_eq!(w.d, 1);
    }
}

#[test]
fn malformed_witnesses_are_inconclusive_even_if_the_low_bits_work() {
    for (key, width) in [
        (0, Width::W16),
        (1, Width::W1),
        (2, Width::W8),
        (3, Width::W8),
    ] {
        let model = vec![(SymbolKey::U64(key), BitVec::zero(width))];
        assert_eq!(Input::from_model(model), Err(Stop::BadWitness));
    }
}

#[test]
fn incomplete_cfg_exposes_cut_and_reuses_the_join_when_resumed() {
    let partial = Diamond {
        successor: None,
        ..BASE
    };
    assert_eq!(
        run_pair(partial, partial).verdict,
        Verdict::Unknown(Stop::Unresolved)
    );
    for other in [
        BASE,
        Diamond {
            swap_stores: true,
            ..partial
        },
    ] {
        let Verdict::InconclusiveWithOpenEdge(w) = run_pair(partial, other).verdict else {
            panic!("a cut cannot establish a whole-program difference")
        };
        assert_ne!(interpret(partial, w).unwrap(), interpret(other, w).unwrap());
        if other.successor.is_some() {
            assert_eq!(w.d, 1);
        }
    }

    let mut budget = Budget {
        work: Work::default(),
        limits: Limits::default(),
        cancelled: &mut |_| false,
    };
    let mut cx = Context::new();
    let mut mem = Memory::new("bytes", Width::W8, Width::W8, Endian::Little).zeroed();
    let i = Inputs::new(&mut cx, &mut mem, &mut budget).unwrap();
    let mut saved = Frontier::lower(&mut cx, &mut mem, &i, partial, &mut budget).unwrap();
    let steps = budget.work.steps;
    saved.extend(&mut cx, 1, &mut budget).unwrap();
    assert_eq!(budget.work.steps, steps + 1);
    let fresh = Frontier::lower(&mut cx, &mut mem, &i, BASE, &mut budget).unwrap();
    let diff = saved.mismatch(&mut cx, &i, fresh, &mut budget).unwrap();
    assert_eq!(solve(&mut cx, diff, &mut budget).unwrap(), None);
}

#[test]
fn scalar_comparison_charges_initialization_edges_memory_and_replay() {
    let run = |visits, memory_ops| {
        compare(
            BASE,
            BASE,
            Limits {
                visits,
                memory_ops,
                ..Limits::default()
            },
            |_| false,
        )
    };
    for cap in 0..12 {
        let report = run(4, cap);
        assert_eq!(report.verdict, Verdict::Unknown(Stop::Memory));
        assert_eq!(report.work.memory_ops, cap);
    }
    for cap in 0..4 {
        let report = run(cap, 12);
        assert_eq!(report.verdict, Verdict::Unknown(Stop::Visits));
        assert_eq!(report.work.visits, cap);
    }
    let report = run(4, 12);
    assert_eq!(report.verdict, Verdict::Equal);
    assert_eq!((report.work.memory_ops, report.work.visits), (12, 4));
    let swap = Diamond {
        swap_stores: true,
        ..BASE
    };
    let stopped = compare(
        BASE,
        swap,
        Limits {
            memory_ops: 15,
            ..Limits::default()
        },
        |_| false,
    );
    assert_eq!(stopped.verdict, Verdict::Unknown(Stop::Memory));
    assert_eq!(stopped.work.memory_ops, 15);
}

#[test]
fn limits_and_cancellation_cannot_turn_into_success() {
    let limits = Limits::default();
    for (limits, expected) in [
        (Limits { steps: 2, ..limits }, Stop::Steps),
        (
            Limits {
                expressions: 4,
                ..limits
            },
            Stop::Expressions,
        ),
        (
            Limits {
                circuit_nodes: 0,
                ..limits
            },
            Stop::Circuit,
        ),
        (
            Limits {
                solver_slices: 0,
                ..limits
            },
            Stop::Search,
        ),
    ] {
        assert_eq!(
            compare(BASE, BASE, limits, |_| false).verdict,
            Verdict::Unknown(expected)
        );
    }
    let bad = Diamond {
        no: Op::UnsupportedCall,
        ..BASE
    };
    assert_eq!(
        run_pair(BASE, bad).verdict,
        Verdict::Unknown(Stop::Unsupported)
    );
    let cancelled = compare(BASE, BASE, limits, |w| w.steps == 4);
    assert_eq!(cancelled.verdict, Verdict::Unknown(Stop::Cancelled));
    assert_eq!(cancelled.work.steps, 4);
    assert_eq!(cancelled.work.questions, 0);
    for slice in [0, 1] {
        let cancelled = compare(BASE, BASE, limits, |w| {
            w.questions == 1 && w.slices == slice
        });
        assert_eq!(cancelled.verdict, Verdict::Unknown(Stop::Cancelled));
        assert_eq!(cancelled.work.slices, slice);
    }
}

#[test]
fn deterministic_across_host_worker_counts() {
    let cases = [
        BASE,
        Diamond {
            yes: Op::PartialDiv,
            ..BASE
        },
        Diamond {
            no: Op::TruncatedShift,
            ..BASE
        },
    ];
    let expected = cases.map(|r| run_pair(BASE, r));
    std::thread::scope(|s| {
        let handles = cases.map(|r| s.spawn(move || run_pair(BASE, r)));
        assert_eq!(expected, handles.map(|h| h.join().unwrap()));
    });
}

#[test]
fn mixed_width_shift_matches_concrete_boundaries() {
    let mut cx = Context::new();
    for bits in [4, 8, 16] {
        let w = Width::new(bits).unwrap();
        let x = cx.symbol(SymbolKey::U64(0), Width::W8).unwrap();
        let n = cx.symbol(SymbolKey::U64(bits.into()), w).unwrap();
        let shifted = total_shl(&mut cx, x, n).unwrap();
        for y in [0u64, 1, 7, 8, 9, 15, 255, 256, 257, 65535] {
            if y >= 1u64 << bits {
                continue;
            }
            for a in 0..=255u8 {
                let v = cx
                    .eval(
                        &[shifted],
                        &[
                            (
                                SymbolKey::U64(0),
                                BitVec::from_u64(Width::W8, a.into()).unwrap(),
                            ),
                            (SymbolKey::U64(bits.into()), BitVec::from_u64(w, y).unwrap()),
                        ][..],
                    )
                    .unwrap();
                assert_eq!(
                    v[0].limbs()[0],
                    u64::from(a.checked_shl(y as u32).unwrap_or(0))
                );
            }
        }
    }
}

#[cfg(feature = "interop")]
#[test]
fn scalar_domains_and_reachability_exhaustive_truth_table() {
    let mut cx = Context::new();
    for n in 0..64 {
        let [a, b, bad_a, bad_b, reached_a, reached_b] =
            [1, 2, 4, 8, 16, 32].map(|mask| n & mask != 0);
        let [x, y, t, u, p, q] =
            [a, b, bad_a, bad_b, reached_a, reached_b].map(|v| cx.bool(v).unwrap());
        let l = Value::partial(&cx, x, t).unwrap();
        let r = Value::partial(&cx, y, u).unwrap();
        let diff = l.differs(&mut cx, p, r, q).unwrap();
        let concrete = |reached: bool, invalid: bool, bits: bool| {
            reached.then_some((!invalid).then_some(bits))
        };
        let expected = concrete(reached_a, bad_a, a) != concrete(reached_b, bad_b, b);
        assert_eq!(
            cx.as_const(diff).unwrap().unwrap().is_zero(),
            !expected,
            "input {n}"
        );
    }
}

#[cfg(feature = "interop")]
#[test]
fn strict_select_and_guarded_merge_observe_different_inputs() {
    use architectura::core::BinOp;
    let mut cx = Context::new();
    let zero = cx.zero(Width::W8).unwrap();
    let one = cx.one(Width::W8).unwrap();
    let wide = cx.constant_u64(Width::W8, 8).unwrap();
    let yes = cx.bool(true).unwrap();
    let no = cx.bool(false).unwrap();
    let x = Value::total(one);
    for (op, operand) in [(BinOp::UDiv, zero), (BinOp::Shl, wide)] {
        let bad = Value::architectural_binary(&mut cx, op, x, Value::total(operand))
            .unwrap()
            .unwrap();
        let merge = Value::merge(&mut cx, Value::total(no), bad, x).unwrap();
        let strict = Value::strict_select(&mut cx, Value::total(no), bad, x).unwrap();
        for (v, differs) in [(strict, true), (merge, false)] {
            let mismatch = x.differs(&mut cx, yes, v, yes).unwrap();
            assert_eq!(cx.as_const(mismatch).unwrap().unwrap().is_zero(), !differs);
        }
    }
    let cond = Value::partial(&cx, no, yes).unwrap();
    let invalid = Value::merge(&mut cx, cond, x, x).unwrap();
    assert_eq!(invalid.invalid(), Some(yes));
    assert!(Value::partial(&cx, one, wide).is_err());
    assert!(x.differs(&mut cx, one, x, yes).is_err());
    assert!(x.differs(&mut cx, yes, Value::total(no), yes).is_err());
    let alien = Context::new().bool(false).unwrap();
    assert!(x.differs(&mut cx, alien, x, yes).is_err());
}

#[test]
fn guarded_unknown_keeps_its_condition_and_nonretryable_reason() {
    let mut cx = Context::new();
    let unless = cx.symbol(SymbolKey::U64(7), Width::W1).unwrap();
    let reason = Unknown::Guarded {
        unless,
        exact: true,
        why: Box::new(Unknown::TooLarge { nodes: 7 }),
    };
    let mut observed = false;
    let mut b = Budget {
        limits: Limits::default(),
        work: Work::default(),
        cancelled: &mut |_| false,
    };
    b.work.circuit_nodes = 11;
    let stop = b.undecided(&cx, &reason, 11, &mut |cx, received| {
        assert_eq!(received, &reason);
        assert_eq!(cx.width(unless).unwrap(), Width::W1);
        observed = true;
    });
    assert_eq!(stop, Stop::Circuit);
    assert_eq!(b.work.circuit_nodes, 18);
    assert!(observed);
}

#[test]
fn callbacks_see_live_arena_and_exhausted_solver_work() {
    let limits = Limits::default();
    let stopped = compare(BASE, BASE, limits, |w| w.expressions > 0);
    assert_eq!(stopped.verdict, Verdict::Unknown(Stop::Cancelled));
    assert!(stopped.work.expressions > 0 && stopped.work.questions == 0);

    let left = Diamond {
        yes: Op::Add,
        ..BASE
    };
    let right = Diamond {
        yes: Op::BitSum,
        ..BASE
    };
    let small = compare(
        left,
        right,
        Limits {
            circuit_nodes: 1,
            ..limits
        },
        |_| false,
    );
    assert_eq!(small.verdict, Verdict::Unknown(Stop::Circuit));
    assert!(small.work.circuit_nodes > 0);
    let mut budget_hits = 0;
    let slice = compare_observing(
        left,
        right,
        Limits {
            solver_slices: 1,
            ..limits
        },
        |_| false,
        |_, reason| {
            assert!(reason.is_budget());
            budget_hits += 1;
        },
    );
    assert_eq!(budget_hits, 1);
    assert_eq!(slice.verdict, Verdict::Unknown(Stop::Search));
    assert_eq!(slice.work.slices, 1);
    assert!(slice.work.propagations > 0);
    let interrupted = compare(left, right, limits, |w| w.propagations != 0);
    assert_eq!(interrupted.verdict, Verdict::Unknown(Stop::Cancelled));
    assert_eq!(interrupted.work, slice.work);
}

#[cfg(feature = "interop")]
#[test]
fn signed_overflow_is_visible_even_when_payload_bits_match() {
    use architectura::core::BinOp;
    let mut cx = Context::new();
    let min = cx.constant_u64(Width::W8, 128).unwrap();
    let neg_one = cx.ones(Width::W8).unwrap();
    let reached = cx.bool(true).unwrap();
    for (op, total, expected) in [
        (BinOp::SDiv, cx.sdiv(min, neg_one).unwrap(), 128),
        (BinOp::SRem, cx.srem(min, neg_one).unwrap(), 0),
    ] {
        assert_eq!(cx.as_const(total).unwrap().unwrap().limbs()[0], expected);
        let partial =
            Value::architectural_binary(&mut cx, op, Value::total(min), Value::total(neg_one))
                .unwrap()
                .unwrap();
        assert_eq!(partial.bits(), total);
        let mismatch = partial
            .differs(&mut cx, reached, Value::total(total), reached)
            .unwrap();
        assert_eq!(mismatch, reached);
    }
}

#[test]
fn joined_payload_and_memory_match_independent_execution() {
    // Check outputs themselves, not just agreement of two proof backends.
    for ir in [
        BASE,
        Diamond {
            yes: Op::PartialDiv,
            ..BASE
        },
        Diamond {
            swap_stores: true,
            ..BASE
        },
    ] {
        let mut b = Budget {
            work: Work::default(),
            limits: Limits::default(),
            cancelled: &mut |_| false,
        };
        let mut cx = Context::new();
        let mut memory = Memory::new("bytes", Width::W8, Width::W8, Endian::Little).zeroed();
        let i = Inputs::new(&mut cx, &mut memory, &mut b).unwrap();
        let join = Frontier::lower(&mut cx, &mut memory, &i, ir, &mut b).unwrap();
        let clear = cx.bool(false).unwrap();
        let roots = [
            join.value.bits(),
            join.successor.unwrap().bits(),
            join.value.invalid().unwrap_or(clear),
            join.cells[0],
            join.cells[1],
        ];
        for x in [0, 1, 2, 126, 127, 128, 129, 254, 255] {
            for d in [0, 1, 2, 127, 255] {
                for count in [0, 1, 7, 8, 255, 256, 257, 65535] {
                    let input = Input { x, d, count };
                    let env = [
                        (
                            SymbolKey::U64(0),
                            BitVec::from_u64(Width::W8, x.into()).unwrap(),
                        ),
                        (
                            SymbolKey::U64(1),
                            BitVec::from_u64(Width::W8, d.into()).unwrap(),
                        ),
                        (
                            SymbolKey::U64(2),
                            BitVec::from_u64(Width::W16, count.into()).unwrap(),
                        ),
                    ];
                    let results = cx.eval(&roots, &env[..]).unwrap();
                    let byte = |index: usize| results[index].to_u64().unwrap() as u8;
                    let actual = Observation {
                        at_cut: false,
                        payload: results[2].is_zero().then(|| byte(usize::from(d == 1))),
                        cells: [byte(3), byte(4)],
                    };
                    assert_eq!(actual, interpret(ir, input).unwrap(), "{ir:?} {input:?}");
                }
            }
        }
    }
}

#[test]
fn the_scalar_prover_never_discards_an_array_witness() {
    let mut cx = Context::new();
    let mut memory = Memory::new("unknown", Width::W8, Width::W8, Endian::Little).lazy();
    let addr = cx.symbol(SymbolKey::U64(0), Width::W8).unwrap();
    let cell = memory.load(&mut cx, memory.initial(), addr, 1).unwrap();
    let zero = cx.zero(Width::W8).unwrap();
    let mismatch = cx.ne(cell, zero).unwrap();
    let mut b = Budget {
        work: Work::default(),
        limits: Limits::default(),
        cancelled: &mut |_| false,
    };
    assert_eq!(solve(&mut cx, mismatch, &mut b), Err(Stop::Unsupported));
}
