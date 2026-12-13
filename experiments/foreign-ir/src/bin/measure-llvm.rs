//! Offline differential benchmark. All LLVM modules exist before each batch.
//! Invoke via cargo run --release --features live-llvm --bin measure-llvm.

#[path = "../live_llvm/fixtures.rs"]
mod fixtures;
#[path = "../meter/mod.rs"]
mod meter;

use bitwright::{
    transform::{self, Config, Mismatch, Verdict},
    Context,
};
use fixtures::{Module, PAIRS};
use foreign_ir::{
    live_llvm::{refine, Function, Profile},
    Budget, Limits, Work,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

const RUNS: u32 = 25;
const BATCHES: usize = 11;

fn live(a: &Function<'_>, b: &Function<'_>, expected: Option<Mismatch>, p: &mut Profile) -> Work {
    let mut budget = Budget {
        limits: Limits {
            steps: 1024,
            ..Limits::default()
        },
        work: Work::default(),
        cancelled: &mut |_| false,
    };
    let mut cx = Context::new();
    cx.set_max_nodes(budget.limits.expressions);
    let result = refine(a, b, &mut cx, &mut budget, p).unwrap();
    assert_eq!(black_box(result).map(|w| w.reason), expected);
    budget.work
}

#[derive(Default)]
struct Text {
    print: Duration,
    parse: Duration,
    verify: Duration,
}

fn text(a: &Module, b: &Module, expected: Option<Mismatch>, t: &mut Text) {
    let start = Instant::now();
    let (a, b) = (a.render(), b.render());
    t.print += start.elapsed();
    let start = Instant::now();
    let pairs = transform::pairs(&a, Some(&b)).unwrap();
    assert_eq!(pairs.len(), 1);
    t.parse += start.elapsed();
    let start = Instant::now();
    let verdict = transform::verify(&pairs[0], &Config::default()).verdict();
    t.verify += start.elapsed();
    let reason = match black_box(verdict) {
        Verdict::Valid => None,
        Verdict::Invalid(w) => Some(w.mismatch),
        other => panic!("undecided text baseline: {other:?}"),
    };
    assert_eq!(reason, expected);
}

fn measure(name: &str, direction: &str, a: &Module, b: &Module, expected: Option<Mismatch>) {
    let (fa, fb) = (a.borrow().unwrap(), b.borrow().unwrap());
    // Separate warmed runs for work, allocations and instrumented FFI.
    let mut ffi = Profile {
        ffi_time: Some(Duration::ZERO),
        ..Profile::default()
    };
    let w = live(&fa, &fb, expected, &mut ffi);
    text(a, b, expected, &mut Text::default());
    let (work, heap) = meter::measure(|| live(&fa, &fb, expected, &mut Profile::default()));
    let (_, strings) = meter::measure(|| text(a, b, expected, &mut Text::default()));
    assert_eq!(w, work);
    assert_eq!((heap.live, strings.live), (0, 0));

    for batch in 0..BATCHES {
        let start = Instant::now();
        for _ in 0..RUNS {
            black_box((a.borrow().unwrap(), b.borrow().unwrap()));
        }
        let borrow = start.elapsed();
        let mut p = Profile::default();
        let start = Instant::now();
        for _ in 0..RUNS {
            assert_eq!(live(&fa, &fb, expected, &mut p), w);
        }
        let native = start.elapsed();
        let mut t = Text::default();
        let start = Instant::now();
        for _ in 0..RUNS {
            text(a, b, expected, &mut t);
        }
        let textual = start.elapsed();
        // Bracket each C API call only in a separate pass.
        let mut timed = Profile {
            ffi_time: Some(Duration::ZERO),
            ..Profile::default()
        };
        for _ in 0..RUNS {
            assert_eq!(live(&fa, &fb, expected, &mut timed), w);
        }
        assert_eq!(timed.calls, ffi.calls * u64::from(RUNS));
        let ns = |d: Duration| d.as_nanos() / u128::from(RUNS);
        println!(
            "{name},{direction},{batch},{RUNS},{expected:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            ns(borrow), ns(native), ns(p.lowering), ns(p.proof), ns(p.replay),
            ffi.calls, ns(timed.ffi_time.unwrap()), ns(textual), ns(t.print), ns(t.parse), ns(t.verify),
            heap.calls, heap.peak, strings.calls, strings.peak,
            w.steps, w.visits, w.expressions, w.questions, w.circuit_nodes, w.conflicts, w.propagations
        );
    }
}

fn main() {
    println!("case,direction,batch,runs,mismatch,borrow_ns,live_ns,lower_ns,proof_ns,replay_ns,ffi_calls,instrumented_ffi_ns,text_ns,print_ns,parse_ns,verify_ns,live_allocs,live_peak_bytes,text_allocs,text_peak_bytes,steps,visits,expressions,questions,aig_nodes,conflicts,propagations");
    for pair in PAIRS {
        let (a, b) = (Module::new(pair.source), Module::new(pair.target));
        measure(pair.name, "forward", &a, &b, None);
        measure(pair.name, "reverse", &b, &a, pair.reverse);
    }
}
