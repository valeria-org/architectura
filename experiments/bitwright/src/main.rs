//! Run in release mode. Keep assertion and measurement paths identical in both builds.
use std::hint::black_box;
use std::time::Instant;

use architectura::core::{BinOp, CmpOp};
use architectura::symex::{ExprArena, ExprFactDb, ExprId, DEFAULT_SIMPLIFY_WORK};

#[cfg(feature = "batch")]
mod batch;

const WIDTHS: [u16; 6] = [4, 8, 13, 32, 64, 128];

fn workload() -> (ExprArena, Vec<ExprId>) {
    let mut arena = ExprArena::default();
    let mut roots = vec![];
    for w in WIDTHS {
        let x = arena.named_symbol(format!("x{w}"), w).unwrap();
        let y = arena.named_symbol(format!("y{w}"), w).unwrap();
        let and = arena.binary(BinOp::And, x, y).unwrap();
        let or = arena.binary(BinOp::Or, x, y).unwrap();
        roots.push(arena.binary(BinOp::Add, and, or).unwrap());
        // A sparse low demand through a product and two different extensions.
        let a = arena.sext(x, w * 2).unwrap();
        let b = arena.zext(y, w * 2).unwrap();
        let product = arena.binary(BinOp::Mul, a, b).unwrap();
        let mask = arena.imm(5, w * 2).unwrap();
        roots.push(arena.binary(BinOp::And, product, mask).unwrap());
        // Cancelling the payload must preserve invalidity.
        for op in [BinOp::SDiv, BinOp::AShr] {
            let partial = arena.binary(op, x, y).unwrap();
            roots.push(arena.binary(BinOp::Sub, partial, partial).unwrap());
        }
    }
    (arena, roots)
}

fn native(reps: usize) {
    let (mut arena, roots) = workload();
    let size = |a: &ExprArena, ids: &[ExprId]| {
        a.dependency_slice(ids, &Default::default())
            .unwrap()
            .statistics
            .unique_nodes
    };
    let before = size(&arena, &roots);
    let result = arena.simplify_many(&roots, DEFAULT_SIMPLIFY_WORK).unwrap();
    let changed = roots.iter().zip(&result).filter(|(a, b)| a != b).count();
    for (&a, &b) in roots.iter().zip(&result) {
        assert_eq!(arena.bits(a).unwrap(), arena.bits(b).unwrap());
        assert_eq!(
            arena.may_be_invalid(a).unwrap(),
            arena.may_be_invalid(b).unwrap()
        );
    }
    let (mut retry, ids) = workload();
    retry.simplify_many(&ids[..1], 1).unwrap();
    let recovered = retry.simplify(ids[0]).unwrap() != ids[0];
    println!(
        "nodes={before}->{} changed={changed}/{} retry={recovered}",
        size(&arena, &result),
        roots.len()
    );

    let start = Instant::now();
    for _ in 0..reps {
        let (mut fresh, ids) = workload();
        black_box(fresh.simplify_many(&ids, DEFAULT_SIMPLIFY_WORK).unwrap());
    }
    let cold = start.elapsed().as_nanos() / reps as u128;
    let start = Instant::now();
    for _ in 0..reps * 100 {
        black_box(arena.simplify_many(&roots, DEFAULT_SIMPLIFY_WORK).unwrap());
    }
    let warm = start.elapsed().as_nanos() / (reps as u128 * 100);
    let x = arena.named_symbol("path", 13).unwrap();
    let zero = arena.zero(13).unwrap();
    let cond = arena.compare(CmpOp::Eq, x, zero).unwrap();
    let db = ExprFactDb::default();
    let start = Instant::now();
    for taken in [true, false].into_iter().cycle().take(reps * 2) {
        let bits = db
            .known_bits_under(&arena, x, cond, taken)
            .unwrap()
            .unwrap();
        assert_eq!(bits.constant_limbs(), taken.then_some(&[0][..]));
    }
    let facts = start.elapsed().as_nanos() / (reps as u128 * 2);
    println!("reps={reps} cold_ns={cold} warm_ns={warm} alternating_facts_ns={facts}");
}

// Attribute cold time to root families. Each family starts with a fresh
// shadow. Setup and destruction are outside these non-additive intervals.
fn families(reps: usize) {
    for (offset, label) in ["carry", "sparse", "sdiv", "ashr"].into_iter().enumerate() {
        let mut elapsed = std::time::Duration::ZERO;
        let mut changed = 0;
        for i in 0..=reps {
            let (mut arena, roots) = workload();
            let ids: Vec<_> = roots.into_iter().skip(offset).step_by(4).collect();
            let start = Instant::now();
            let out = arena.simplify_many(&ids, DEFAULT_SIMPLIFY_WORK).unwrap();
            let cost = start.elapsed();
            if i > 0 {
                elapsed += cost;
            }
            changed = ids.iter().zip(out).filter(|(a, b)| **a != *b).count();
        }
        let ns = elapsed.as_nanos() / reps as u128;
        println!("{label}_ns={ns} changed={changed}/{}", WIDTHS.len());
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_else(|| "native".into());
    let reps = args.next().map(|n| n.parse().unwrap()).unwrap_or(100);
    assert!(reps > 0);
    match mode.as_str() {
        "native" => native(reps),
        "families" => families(reps),
        #[cfg(feature = "batch")]
        "batch" => batch::measure(reps),
        _ => panic!("expected native, families or batch (requires --features batch)"),
    }
}

#[test]
fn check_native_workload() {
    native(1);
}
