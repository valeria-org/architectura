//! Profile the standard strategy on a signed fault predicate. Keep the
//! observer out of the main timing loop in the division example.
use bitwright::engine::{Allowance, Budget, Engine, Event, Observer, Run};
use bitwright::{traps, Context, Width};
use std::time::{Duration, Instant};

// Column order follows the ten phases of Strategy::standard in both releases.
struct Timing {
    start: Instant,
    phases: [Duration; 10],
}

impl Observer for Timing {
    fn event(&mut self, e: Event<'_>) {
        match e {
            Event::PhaseBegin { .. } => self.start = Instant::now(),
            Event::PhaseEnd { phase, .. } => self.phases[phase] += self.start.elapsed(),
            _ => {}
        }
    }
}

fn main() {
    println!(
        "bits,total_ns,factfold,local1,linear,xor,casts,invert,compares,bitwise,demanded,local2"
    );
    let engine = Engine::standard();
    for w in [Width::W32, Width::W128] {
        let mut t = Timing {
            start: Instant::now(),
            phases: [Duration::ZERO; 10],
        };
        let mut sum = Duration::ZERO;
        for i in 0..=1000 {
            let mut cx = Context::new();
            let x = cx.symbol("x", w).unwrap();
            let y = cx.symbol("y", w).unwrap();
            let g = traps::sdiv(&mut cx, x, y).unwrap();
            let mut b = Budget::UNLIMITED;
            b.mba_calls = 0;
            b.eqsat_nodes = 0;
            b.eqsat_work = 0;
            let mut a = Allowance::new(b);
            let start = Instant::now();
            let r = engine
                .run(
                    &mut cx,
                    &[g],
                    Run::default().with_allowance(&mut a).with_observer(&mut t),
                )
                .unwrap();
            assert_eq!(r.roots[0].expr, g);
            if i == 0 {
                t.phases.fill(Duration::ZERO)
            } else {
                sum += start.elapsed()
            }
        }
        print!("{},{}", w.bits(), sum.as_nanos() / 1000);
        for p in t.phases {
            print!(",{}", p.as_nanos() / 1000);
        }
        println!();
    }
}
