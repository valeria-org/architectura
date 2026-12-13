//! Counterbalanced jobs. Each mode receives the same graph by reference.
//! Phase probes, heap accounting and concurrent throughput run separately.
#[path = "../meter/mod.rs"]
mod meter;

use foreign_ir::{
    borrowed::{
        compare,
        fixtures::{self, Program},
        limits, Decision, Mode, Strategy, Timings,
    },
    Stop, Work,
};
use std::hint::black_box;
use std::time::{Duration, Instant};

const RUNS: usize = 16;
const BATCHES: usize = 21;
const PROBES: usize = 64;

fn sample(name: &str, l: &Program, r: &Program, mode: Mode, trial: usize) {
    let strategy = Strategy {
        mode,
        discover_left: name == "discovery",
    };
    let cancel = |w: &Work| name == "cancel" && w.steps >= 14;
    let run = || {
        compare(
            black_box(l.graph()),
            black_box(r.graph()),
            strategy,
            limits(),
            cancel,
            &mut Timings::default(),
        )
    };
    let expected = run();
    let w = expected.work;
    match (&expected.decision, name) {
        (Decision::Unknown(Stop::Cancelled), "cancel")
        | (Decision::Unknown(Stop::Unresolved), "open")
        | (Decision::InconclusiveWithOpenEdge(_), "partial")
        | (Decision::Unknown(Stop::Unsupported), "unsupported")
        | (Decision::Equal, "identity" | "swaps" | "sparse" | "dense" | "discovery" | "selected")
        | (
            Decision::Different(_),
            "alias" | "destination" | "wide_shift" | "domain" | "unselected",
        ) => {}
        _ => panic!("{name} {mode:?} {expected:?}"),
    }
    let job = || assert_eq!(black_box(run()), expected);
    let (_, heap) = meter::measure(job);
    assert_eq!(heap.live, 0);
    let mut ns = [0; BATCHES];
    for n in &mut ns {
        let start = Instant::now();
        for _ in 0..RUNS {
            job();
        }
        *n = start.elapsed().as_nanos() / RUNS as u128;
    }
    let serial = ns.iter().sum::<u128>();
    ns.sort_unstable();
    let start = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..RUNS * BATCHES / 4 {
                    job();
                }
            });
        }
    });
    let parallel = start.elapsed().as_nanos();
    let rate = |elapsed| (RUNS * BATCHES) as u128 * 1_000_000_000 / elapsed;
    let mut t = Timings {
        enabled: true,
        ..Timings::default()
    };
    let mut gaps = [0; PROBES];
    for gap in &mut gaps {
        assert_eq!(
            compare(l.graph(), r.graph(), strategy, limits(), cancel, &mut t),
            expected
        );
        let mut last = Instant::now();
        let result = compare(
            l.graph(),
            r.graph(),
            strategy,
            limits(),
            |w| {
                let now = Instant::now();
                *gap = (*gap).max(now.duration_since(last).as_nanos());
                last = now;
                cancel(w)
            },
            &mut Timings::default(),
        );
        *gap = (*gap).max(last.elapsed().as_nanos());
        assert_eq!(result, expected);
    }
    gaps.sort_unstable();
    let avg = |d: Duration| d.as_nanos() / PROBES as u128;
    let residual = t.execution.saturating_sub(t.scalar + t.lookup + t.memory);
    let metrics = [
        ns[BATCHES / 2],
        ns[(BATCHES * 95).div_ceil(100) - 1],
        gaps[(PROBES * 95).div_ceil(100) - 1],
        gaps[PROBES - 1],
        rate(serial * RUNS as u128),
        rate(parallel),
        heap.calls as u128,
        heap.peak as u128,
        avg(t.execution),
        avg(residual),
        avg(t.lookup),
        avg(t.scalar),
        avg(t.memory),
        avg(t.observations),
        avg(t.proof),
        avg(t.replay),
        (t.lookups / PROBES) as u128,
        (t.lowered / PROBES) as u128,
        w.steps.into(),
        w.visits.into(),
        w.forks.into(),
        w.memory_ops.into(),
        w.expressions as u128,
        w.questions.into(),
        w.slices.into(),
        w.circuit_nodes as u128,
        w.conflicts.into(),
        w.propagations.into(),
        w.decisions.into(),
        u128::from(matches!(
            expected.decision,
            Decision::Unknown(Stop::Unsupported)
        )),
        u128::from(matches!(
            expected.decision,
            Decision::Unknown(_) | Decision::InconclusiveWithOpenEdge(_)
        )),
    ];
    print!("{trial},{name},{mode:?}");
    for n in metrics {
        print!(",{n}");
    }
    println!(",\"{:?}\"", expected.decision);
}

fn main() {
    println!("trial,fixture,mode,median_ns,p95_ns,p95_max_poll_gap_ns,max_poll_gap_ns,serial_jobs_s,four_worker_jobs_s,allocations,peak_bytes,execution_ns,traversal_and_state_ns,lookup_ns,scalar_ns,memory_ns,observations_ns,proof_ns,replay_ns,lookups,lowered,steps,visits,forks,memory_ops,expressions,questions,slices,aig_nodes,conflicts,propagations,decisions,unsupported,inconclusive,decision");
    let mut cases = fixtures::cases();
    for name in ["discovery", "cancel"] {
        cases.push((name, fixtures::diamond(), fixtures::diamond()));
    }
    let mut modes = [Mode::Handwritten, Mode::Eager, Mode::Lazy];
    for trial in 1..=3 {
        for (name, l, r) in &cases {
            for mode in modes {
                sample(name, l, r, mode, trial);
            }
        }
        modes.rotate_left(1);
    }
}
