//! Offline measurement binary. Neither library installs an allocator or pool.
use foreign_ir::{compare, Diamond, Limits, Op, Stop, Verdict, Work, BASE};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

#[derive(Clone, Copy, Default)]
struct Heap {
    calls: usize,
    live: usize,
    peak: usize,
}

thread_local! {
    static METER: Cell<Option<Heap>> = const { Cell::new(None) };
}

fn account(up: usize, down: usize) {
    // No locks, formatting or allocation inside allocator hooks.
    let _ = METER.try_with(|m| {
        if let Some(mut stats) = m.get() {
            stats.calls = stats.calls.wrapping_add(usize::from(up != 0));
            stats.live = stats.live.saturating_sub(down).saturating_add(up);
            stats.peak = stats.peak.max(stats.live);
            m.set(Some(stats));
        }
    });
}

struct Meter;

// SAFETY: Layout and pointers pass directly to System. Each successful
// allocation is counted on this thread. The standard realloc fallback uses
// the same hooks, including the transient overlap of old and new storage.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            account(layout.size(), 0);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        account(0, layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Meter = Meter;

const RUNS: usize = 100;
const BATCHES: usize = 21;

fn measure(label: &str, left: Diamond, right: Diamond, cancel: fn(&Work) -> bool) {
    let run = || compare(left, right, Limits::default(), cancel);
    let expected = run();
    assert!(
        !matches!(expected.verdict, Verdict::Unknown(s) if s != Stop::Cancelled && s != Stop::Unresolved && s != Stop::Unsupported),
        "{label} {expected:?}"
    );
    METER.set(Some(Heap::default()));
    let result = run();
    let heap = METER.replace(None).unwrap();
    assert_eq!(expected, result);
    assert_eq!(heap.live, 0, "unexpected retained storage");
    let mut samples = [0; BATCHES];
    for t in &mut samples {
        let start = Instant::now();
        for _ in 0..RUNS {
            assert_eq!(black_box(run()), expected);
        }
        *t = start.elapsed().as_nanos() / RUNS as u128;
    }
    samples.sort_unstable();
    // Separate from the latency sample. Include initialization, construction,
    // a solver slice, and return/teardown in the observed polling intervals.
    let mut gaps = [0; RUNS];
    for gap in &mut gaps {
        let mut last = Instant::now();
        let result = compare(left, right, Limits::default(), |w| {
            let now = Instant::now();
            *gap = (*gap).max(now.duration_since(last).as_nanos());
            last = now;
            cancel(w)
        });
        *gap = (*gap).max(last.elapsed().as_nanos());
        assert_eq!(expected, result);
    }
    gaps.sort_unstable();
    let w = expected.work;
    let mode = if cfg!(feature = "interop") {
        "shared"
    } else {
        "direct"
    };
    println!(
        "{mode},{label},{},{},{},{},{},{},{},{},{},{},{},{},{},{},\"{:?}\"",
        samples[BATCHES / 2],
        samples[(BATCHES * 95).div_ceil(100) - 1],
        gaps[(RUNS * 95).div_ceil(100) - 1],
        heap.calls,
        heap.peak,
        w.steps,
        w.expressions,
        w.questions,
        w.slices,
        w.circuit_nodes,
        w.conflicts,
        w.propagations,
        w.decisions,
        RUNS * BATCHES,
        expected.verdict
    );
}

fn main() {
    println!("mode,fixture,median_ns,p95_ns,p95_max_poll_gap_ns,allocations,peak_bytes,steps,expressions,questions,slices,aig_nodes,conflicts,propagations,decisions,runs,verdict");
    let arith = Diamond {
        yes: Op::Add,
        ..BASE
    };
    let other = Diamond {
        yes: Op::BitSum,
        ..BASE
    };
    let open = Diamond {
        successor: None,
        ..BASE
    };
    for (name, left, right) in [
        ("identity", BASE, BASE),
        ("arithmetic", arith, other),
        (
            "zero",
            BASE,
            Diamond {
                yes: Op::ZeroOnZero,
                ..BASE
            },
        ),
        (
            "domain",
            BASE,
            Diamond {
                yes: Op::PartialDiv,
                ..BASE
            },
        ),
        (
            "shift",
            BASE,
            Diamond {
                no: Op::TruncatedShift,
                ..BASE
            },
        ),
        (
            "alias",
            BASE,
            Diamond {
                swap_stores: true,
                ..BASE
            },
        ),
        ("open", open, open),
        (
            "unsupported",
            BASE,
            Diamond {
                no: Op::UnsupportedCall,
                ..BASE
            },
        ),
    ] {
        measure(name, left, right, |_| false);
    }
    measure("cancel_lower", BASE, BASE, |w| w.steps == 4);
    measure("cancel_solve", arith, other, |w| w.slices == 1);
}
