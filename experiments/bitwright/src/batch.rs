//! An opt-in consumer of the proof API. No solver dependency for ordinary symex users.
use std::time::{Duration, Instant};

use architectura::{core::BinOp, symex::guarded::Value};
use bitwright::batch::{Answer, Ask, Config, Portfolio, Reply, Split};
use bitwright::prove::{Model, Unknown};
use bitwright::{Assumptions, BitVec, Context, Expr, Width};

struct Case {
    cx: Context,
    path: Assumptions,
    condition: Expr,
    x: Expr,
    y: Expr,
    sum: Expr,
    plain: Expr,
    same_domain: Expr,
    predicate: Expr,
    fixed: BitVec,
}

impl Case {
    fn new(bits: u16, odd: bool) -> Self {
        let w = Width::new(bits).unwrap();
        let mut cx = Context::new();
        let x = cx.symbol("x", w).unwrap();
        let y = cx.symbol("y", w).unwrap();
        let fixed = BitVec::from_u64(w, u64::from(odd)).unwrap();
        let c = cx.constant(&fixed).unwrap();
        let condition = cx.eq(x, c).unwrap();
        let mut path = Assumptions::default();
        path.assume_true(&mut cx, condition).unwrap();
        let and = cx.and(x, y).unwrap();
        let or = cx.or(x, y).unwrap();
        let sum = cx.add(and, or).unwrap();
        let plain = cx.add(x, y).unwrap();
        // Compare observations with identical payloads but different fault behavior.
        let div =
            Value::architectural_binary(&mut cx, BinOp::UDiv, Value::total(x), Value::total(y))
                .unwrap()
                .unwrap();
        let reached = cx.one(Width::W1).unwrap();
        let mismatch = div
            .differs(&mut cx, reached, Value::total(div.bits()), reached)
            .unwrap();
        let same_domain = cx.not(mismatch).unwrap();
        // x=0 has a counterexample y=1234. For x=1 the required square is 3 mod 4.
        let sq = cx.mul(y, y).unwrap();
        let plus = cx.add(sq, x).unwrap();
        let target = cx
            .constant(&BitVec::wrapping_from_u64(w, 1234 * 1234))
            .unwrap();
        let predicate = cx.ne(plus, target).unwrap();
        Self {
            cx,
            path,
            condition,
            x,
            y,
            sum,
            plain,
            same_domain,
            predicate,
            fixed,
        }
    }

    fn requests(&mut self) -> (&mut Context, Vec<Ask<'_>>) {
        (
            &mut self.cx,
            vec![
                Ask::simplify(self.sum).under(&self.path),
                Ask::equal(self.sum, self.plain),
                Ask::constant(self.x).under(&self.path),
                Ask::constant(self.y).under(&self.path),
                Ask::valid(self.same_domain).under(&self.path),
                Ask::valid(self.predicate).under(&self.path),
            ],
        )
    }

    fn replay(&mut self, model: &Model, expr: Expr) -> BitVec {
        let values = self
            .cx
            .eval(&[self.condition, expr], model.as_slice())
            .unwrap();
        assert_eq!(values[0], BitVec::ones(Width::W1));
        values[1]
    }

    fn verify(&mut self, replies: &[Reply], quality: &mut Quality) {
        let [rewrite, equality, constant, varying, partial, valid] = replies else {
            panic!("missing reply")
        };
        let Answer::Simplified { expr, .. } = rewrite.answer else {
            panic!("{rewrite:?}")
        };
        assert_eq!(self.cx.width(expr).unwrap(), self.fixed.width());
        quality.changed += usize::from(expr != self.sum);
        assert!(matches!(equality.answer, Answer::Proved));
        assert_eq!(constant.answer, Answer::Constant(self.fixed));
        let Answer::Varies(pair) = &varying.answer else {
            panic!("{varying:?}")
        };
        assert_ne!(self.replay(&pair.0, self.y), self.replay(&pair.1, self.y));
        quality.replayed += 2;
        // A falsifier only rules out validity. The domain predicate holds at y=1.
        let mut roots = vec![expr, self.plain, self.same_domain, self.predicate];
        let mut guards = vec![];
        for (index, reply) in [(2, partial), (3, valid)] {
            match &reply.answer {
                Answer::Proved => assert!(index == 3 && !self.fixed.is_zero()),
                Answer::Refuted(model) => {
                    assert!(index == 2 || self.fixed.is_zero());
                    assert!(self.replay(model, roots[index]).is_zero());
                    quality.replayed += 1;
                }
                Answer::Unknown(why) => {
                    quality.unknown += 1;
                    assert!(matches!(
                        why.reason(),
                        Unknown::TooLarge { .. } | Unknown::Budget { .. }
                    ));
                    if let Unknown::Guarded { unless, exact, .. } = why {
                        quality.guarded += 1;
                        guards.push((index, roots.len(), *exact));
                        roots.push(*unless);
                    }
                }
                other => panic!("{other:?}"),
            }
        }
        for y in (0..256).chain([1234, u64::MAX]) {
            let input = BitVec::wrapping_from_u64(self.fixed.width(), y);
            let model = [("x".into(), self.fixed), ("y".into(), input)];
            let out = self.cx.eval(&roots, &model[..]).unwrap();
            assert_eq!(out[0], out[1]);
            assert_eq!(out[2].is_zero(), input.is_zero());
            for &(goal, guard, exact) in &guards {
                if exact || out[guard].is_zero() {
                    assert_eq!(out[goal].is_zero(), !out[guard].is_zero());
                }
            }
        }
        for r in replies {
            quality.propagations += r.cost.propagations;
            quality.tasks += r.cost.tasks;
        }
    }
}

#[derive(Default, Debug, Eq, PartialEq)]
struct Quality {
    changed: usize,
    unknown: usize,
    guarded: usize,
    replayed: usize,
    propagations: u64,
    tasks: u64,
}

fn policy(threads: usize, adaptive: bool, cap: usize) -> Config {
    let mut cfg = Config::default()
        .with_threads(threads)
        .with_split(Split::none())
        .with_adaptive(adaptive)
        .with_store_nodes(32_768);
    cfg.prove.max_nodes = cap;
    cfg.prove.max_conflicts = 4096;
    cfg.prove.max_propagations = 200_000;
    cfg.prove.enumeration_work = 0;
    cfg.prove.samples = 0;
    cfg
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    Interleaved,
    PerWidth,
    Grouped,
}

fn trial(sessions: &[Portfolio], flip: bool, schedule: Schedule) -> (Duration, Quality) {
    // The second copy shares work. Identical symbol names with different widths cannot.
    let mut cases: Vec<_> = [8, 13, 32, 8, 13, 32]
        .into_iter()
        .map(|w| Case::new(w, flip))
        .collect();
    let mut req: Vec<_> = cases.iter_mut().map(Case::requests).collect();
    let mut groups: Vec<_> = req
        .iter_mut()
        .map(|(cx, asks)| (&mut **cx, asks.as_slice()))
        .collect();
    let start = Instant::now();
    let answers = if schedule == Schedule::Grouped {
        sessions[0].run_contexts(&mut groups).unwrap()
    } else {
        groups
            .into_iter()
            .enumerate()
            .map(|(i, (cx, asks))| sessions[i % sessions.len()].run(cx, asks).unwrap())
            .collect()
    };
    let elapsed = start.elapsed();
    let mut quality = Quality::default();
    assert_eq!(answers.len(), cases.len());
    for (case, replies) in cases.iter_mut().zip(answers) {
        case.verify(&replies, &mut quality);
    }
    (elapsed, quality)
}

fn run(
    reps: usize,
    threads: usize,
    schedule: Schedule,
    adaptive: bool,
    cap: usize,
    retry: bool,
) -> [Quality; 2] {
    let count = if schedule == Schedule::PerWidth { 3 } else { 1 };
    let sessions: Vec<_> = (0..count)
        .map(|_| {
            let p = Portfolio::new(policy(threads, adaptive, cap));
            if retry {
                p.with_retry(policy(threads, adaptive, 8192))
            } else {
                p
            }
        })
        .collect();
    let mut quality = [Quality::default(), Quality::default()];
    let mut times = [Duration::ZERO; 4];
    for rep in 0..reps {
        sessions.iter().for_each(Portfolio::forget);
        for (i, total) in times.iter_mut().enumerate() {
            let path = i % 2;
            let (elapsed, observed) = trial(&sessions, path == 1, schedule);
            *total += elapsed;
            if i < 2 && rep == 0 {
                quality[path] = observed;
            } else {
                assert_eq!(quality[path], observed);
            }
        }
    }
    let [cold, changed, warm, warm_changed] = times.map(|t| t.as_micros() / reps as u128);
    let mut stats = bitwright::batch::Stats::default();
    let mut retries = 0;
    for session in &sessions {
        let first = session.stages()[0].stats();
        stats.asks += first.asks;
        stats.asks_stored += first.asks_stored;
        stats.asks_repeated += first.asks_repeated;
        stats.tasks_solved += first.tasks_solved;
        retries += session.stages().get(1).map_or(0, |s| s.stats().asks);
    }
    println!("threads={threads} schedule={schedule:?} adaptive={adaptive} cap={cap} retry={retry} cold_us={cold} changed_us={changed} warm_us={warm} warm_changed_us={warm_changed} asks={} stored={} repeated={} solved={} retries={retries} {quality:?}", stats.asks, stats.asks_stored, stats.asks_repeated, stats.tasks_solved);
    quality
}

pub(super) fn measure(reps: usize) {
    use Schedule::*;
    let base = run(reps, 1, Interleaved, false, 8192, false);
    assert_eq!(base, run(reps, 1, PerWidth, false, 8192, false));
    assert_eq!(base, run(reps, 1, Grouped, false, 8192, false));
    assert_eq!(base, run(reps, 3, Grouped, false, 8192, false));
    let adaptive = run(reps, 3, Grouped, true, 8192, false);
    assert!(adaptive.iter().all(|q| q.unknown == 0));
    let limited = run(reps, 3, Grouped, true, 128, false);
    let retried = run(reps, 3, Grouped, true, 128, true);
    assert!(limited[0].guarded > 0);
    for (q, expected) in retried.iter().zip(base) {
        assert_eq!(q.unknown, 0);
        assert_eq!(q.replayed, expected.replayed);
    }
}

#[test]
fn guarded_batches_and_retries() {
    measure(1);
}

#[test]
fn guarded_constant_query_is_still_undecided() {
    let mut case = Case::new(13, false);
    let session = Portfolio::new(policy(1, true, 1));
    let asks = [Ask::constant(case.y).under(&case.path)];
    for _ in 0..2 {
        let reply = session.run(&mut case.cx, &asks).unwrap().remove(0);
        let Answer::Unknown(Unknown::Guarded { unless, why, .. }) = reply.answer else {
            panic!("expected an unresolved constant query, got {reply:?}");
        };
        assert!(matches!(why.reason(), Unknown::TooLarge { .. }));
        assert_eq!(case.cx.width(unless).unwrap(), Width::W1);
    }
}

#[test]
fn an_inconclusive_retry_keeps_guards_in_each_callers_context() {
    let portfolio = Portfolio::new(policy(1, true, 64)).with_retry(policy(1, true, 128));
    for _ in 0..2 {
        let (_, q) = trial(std::slice::from_ref(&portfolio), false, Schedule::Grouped);
        assert!(q.unknown > 0);
        assert_eq!(q.unknown, q.guarded);
    }
    assert!(portfolio.stages()[1].stats().asks > 0);
}

#[test]
fn a_cancelled_request_alone_never_reaches_the_retry_stage() {
    let mut case = Case::new(32, false);
    let cancel = bitwright::batch::Cancel::new();
    cancel.cancel();
    let query = Ask::valid(case.predicate)
        .under(&case.path)
        .cancellable(&cancel);
    let portfolio = Portfolio::new(policy(1, true, 128)).with_retry(policy(1, true, 8192));
    let replies = portfolio.run(&mut case.cx, &[query]).unwrap();
    assert!(matches!(replies[0].answer, Answer::Cancelled));
    assert_eq!(portfolio.stages()[1].stats().asks, 0);
}
