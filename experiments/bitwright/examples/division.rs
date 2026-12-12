//! Separate Bitwright's quotient work from its divide-fault predicate.
//! This example can also run as a standalone binary with only bitwright.
use bitwright::engine::{Allowance, Budget, End, Engine, Run, Strategy};
use bitwright::{traps, BitVec, Context, Expr, Width};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
enum Shape {
    Quotient,
    SignedGuard,
    UnsignedGuard,
    Eager,
}

fn sample(engine: &Engine, bits: u16, shape: Shape, check: bool) -> (Duration, Budget) {
    let mut cx = Context::new();
    let w = Width::new(bits).unwrap();
    let x = cx.symbol("x", w).unwrap();
    let y = cx.symbol("y", w).unwrap();
    let q = cx.sdiv(x, y).unwrap();
    let zero = cx.sub(q, q).unwrap();
    let fault = traps::sdiv(&mut cx, x, y).unwrap();
    let by_zero = traps::udiv(&mut cx, x, y).unwrap();
    assert_eq!(cx.as_const(zero).unwrap(), Some(BitVec::zero(w)));

    let mut limit = Budget::ZERO;
    limit.node_visits = 200_000;
    limit.candidates = 200_000;
    limit.match_steps = 200_000;
    limit.rewrites = 200_000;
    limit.new_nodes = 200_000;
    limit.fact_work = 200_000;
    limit.pass_work = 200_000;
    let mut allowance = Allowance::new(limit);
    let mut run = |roots: &[Expr]| {
        let out = engine
            .run(
                &mut cx,
                roots,
                Run::default().with_allowance(&mut allowance),
            )
            .unwrap();
        assert!(out.roots.iter().all(|r| matches!(r.end, End::Completed)));
        out.roots
    };
    let start = Instant::now();
    let out = match shape {
        Shape::Quotient => run(&[q]),
        Shape::SignedGuard => run(&[fault]),
        Shape::UnsignedGuard => run(&[by_zero]),
        Shape::Eager => {
            let cancelled = run(&[zero, fault]);
            assert_eq!(cancelled[0].expr, zero);
            run(&[q, fault])
        }
    };
    let elapsed = start.elapsed();
    if check {
        let mut pair = [q, fault];
        match shape {
            Shape::Quotient => pair[0] = out[0].expr,
            Shape::SignedGuard | Shape::UnsignedGuard => pair[1] = out[0].expr,
            Shape::Eager => pair = [out[0].expr, out[1].expr],
        }
        let edge = [
            BitVec::zero(w),
            BitVec::one(w),
            BitVec::smin(w),
            BitVec::ones(w),
        ];
        for a in edge {
            for b in edge {
                let env = [("x".into(), a), ("y".into(), b)];
                let values = cx.eval(&[q, pair[0], pair[1]], &env[..]).unwrap();
                assert_eq!(values[0], values[1]);
                let overflow = a == BitVec::smin(w) && b == BitVec::ones(w);
                let invalid = b.is_zero() || (!matches!(shape, Shape::UnsignedGuard) && overflow);
                assert_eq!(!values[2].is_zero(), invalid);
            }
        }
    }
    (elapsed, allowance.spent())
}

fn main() {
    let reps: u32 = std::env::args()
        .nth(1)
        .map(|s| s.parse().unwrap())
        .unwrap_or(500);
    assert!(reps > 0);
    let normal = Engine::standard();
    // In 0.34.0 these are the same phases with context push left off.
    let phases = Strategy::new("standard", Strategy::standard().phases);
    let plain = Engine::builder()
        .builtin()
        .strategy(phases)
        .build()
        .unwrap();
    println!("shape,bits,mean_ns,visits,pass_work,fact_work");
    for (name, shape, engine) in [
        ("quotient", Shape::Quotient, &normal),
        ("signed", Shape::SignedGuard, &normal),
        ("unsigned", Shape::UnsignedGuard, &normal),
        ("eager", Shape::Eager, &normal),
        ("signed_no_push", Shape::SignedGuard, &plain),
    ] {
        for bits in [4, 8, 13, 32, 64, 128] {
            let (_, work) = sample(engine, bits, shape, true);
            let mut time = Duration::ZERO;
            for _ in 0..reps {
                let (dt, observed) = sample(engine, bits, shape, false);
                assert_eq!(observed, work);
                time += dt;
            }
            println!(
                "{name},{bits},{},{},{},{}",
                time.as_nanos() / u128::from(reps),
                work.node_visits,
                work.pass_work,
                work.fact_work
            );
        }
    }
}
