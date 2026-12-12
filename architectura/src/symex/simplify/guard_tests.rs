use super::{BinOp, ExprArena, ExprId, Simplifier, DEFAULT_SIMPLIFY_WORK};
use crate::symex::shadow::tests::{build, reference, Rng};
use architectura_core::ExactBitVec;
use std::collections::HashMap;

fn carry(arena: &mut ExprArena, a: ExprId, b: ExprId) -> ExprId {
    let and = arena.binary(BinOp::And, a, b).unwrap();
    let or = arena.binary(BinOp::Or, a, b).unwrap();
    arena.binary(BinOp::Add, and, or).unwrap()
}

#[test]
fn cancelled_division_only_charges_for_the_quotient() {
    // Compare fresh contexts so a warm memo cannot hide an eager guard pass.
    let work = |cancelled| {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let q = arena.binary(BinOp::SDiv, x, y).unwrap();
        let root = arena.binary(BinOp::Sub, q, q).unwrap();
        assert!(arena.base_meaning(root).unwrap().invalid.is_some());
        let mut s = Simplifier::new(DEFAULT_SIMPLIFY_WORK, 0);
        if cancelled {
            assert_eq!(s.simplify(&mut arena, root).unwrap(), root);
        } else {
            let value = arena.base_meaning(q).unwrap().value.scalar().unwrap();
            assert_eq!(s.run(&arena, &[value]).unwrap(), [value]);
        }
        assert!(!s.interrupted);
        s.allowance.spent()
    };
    assert_eq!(work(true), work(false));
}

#[test]
fn cancelled_signed_payload_still_simplifies_its_guarded_child() {
    for op in [BinOp::SDiv, BinOp::SRem] {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 4).unwrap();
        let y = arena.named_symbol("y", 4).unwrap();
        let q = arena.binary(op, x, y).unwrap();
        let child = carry(&mut arena, q, x);
        let root = arena.binary(BinOp::Sub, child, child).unwrap();

        // The payload is already zero. Its child still has useful work.
        arena.simplify_many(&[root], 1).unwrap();
        assert_eq!(arena.settled(root).unwrap(), None);
        let done = arena
            .simplify_many(&[root, child], DEFAULT_SIMPLIFY_WORK)
            .unwrap();
        let plain = arena.binary(BinOp::Add, q, x).unwrap();
        assert_ne!(child, plain);
        assert_eq!(done[1], plain);
        assert_eq!(done[0], arena.binary(BinOp::Sub, plain, plain).unwrap());
        assert_eq!(arena.simplify_many(&[root, child], 0).unwrap(), done);
        let guard = |id| arena.base_meaning(id).unwrap().invalid;
        assert!(guard(q).is_some());
        assert_eq!(guard(child), guard(done[1]));
        assert_eq!(guard(root), guard(done[0]));

        let symbol = |v| arena.symbol_id(v).unwrap().unwrap();
        let exact = |n| ExactBitVec::new(4, &[n]).unwrap();
        for a in 0..16 {
            for b in 0..16 {
                let env = HashMap::from([(symbol(x), exact(a)), (symbol(y), exact(b))]);
                let mut memo = HashMap::new();
                let mut eval = |id| reference(&arena, &env, id, &mut memo);
                let valid = b != 0 && (a, b) != (8, 15);
                assert_eq!(eval(done[0]), valid.then(|| exact(0)));
                assert_eq!(eval(done[1]), eval(child));
            }
        }
    }
}

#[test]
fn dropping_a_partial_operand_requires_an_impossible_guard() {
    let mut arena = ExprArena::default();
    let x = arena.named_symbol("x", 8).unwrap();
    let y = arena.named_symbol("y", 8).unwrap();
    let one = arena.one(8).unwrap();
    let odd = arena.binary(BinOp::Or, y, one).unwrap();
    let sum = carry(&mut arena, x, y);
    let plain = arena.binary(BinOp::Add, x, y).unwrap();
    for op in [BinOp::UDiv, BinOp::SDiv] {
        // Odd excludes zero, but still admits −1, including at the signed minimum.
        let q = arena.binary(op, x, odd).unwrap();
        let cancelled = arena.binary(BinOp::Sub, q, q).unwrap();
        let root = arena.binary(BinOp::Add, sum, cancelled).unwrap();
        assert!(arena.may_be_invalid(root).unwrap());
        let done = arena.simplify(root).unwrap();
        if op == BinOp::UDiv {
            assert_eq!(done, plain);
        } else {
            assert_eq!(done, arena.binary(BinOp::Add, plain, cancelled).unwrap());
            assert!(arena.may_be_invalid(done).unwrap());
        }
    }
}

#[test]
#[ignore = "extended differential check for the signed division benchmark"]
fn generated_signed_graphs_match_the_reference_cold_and_warm() {
    let mut checks = 0;
    let mut invalid = 0;
    for seed in 0..2048_u64 {
        let mut rng = Rng(0xd1a1_0000 + seed);
        let bits = [1_u16, 2, 3, 4, 8, 13, 64, 100][(seed % 8) as usize];
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", bits).unwrap();
        let y = arena.named_symbol("y", bits).unwrap();
        let sx = arena.symbol_id(x).unwrap().unwrap();
        let sy = arena.symbol_id(y).unwrap().unwrap();
        let u = build(&mut arena, &mut rng, &[x, y], bits, 4);
        let v = build(&mut arena, &mut rng, &[x, y], bits, 3);
        let op = if (seed / 8).is_multiple_of(2) {
            BinOp::SDiv
        } else {
            BinOp::SRem
        };
        let q = arena.binary(op, u, v).unwrap();
        let sum = carry(&mut arena, q, x);
        let cancelled = arena.binary(BinOp::Sub, sum, sum).unwrap();
        let test = arena.binary(BinOp::Add, u, cancelled).unwrap();
        let roots = [test, cancelled, sum, q, u, v];
        let cold = arena.simplify_many(&roots, DEFAULT_SIMPLIFY_WORK).unwrap();
        let warm = arena.simplify_many(&roots, DEFAULT_SIMPLIFY_WORK).unwrap();

        let count = if bits <= 4 { 1 << (bits * 2) } else { 48 };
        let mask = (1_u128 << bits) - 1;
        let min = 1_u128 << (bits - 1);
        let exact = |n: u128| {
            let n = n & mask;
            let limbs = [n as u64, (n >> 64) as u64];
            ExactBitVec::new(bits, &limbs[..usize::from(bits).div_ceil(64)]).unwrap()
        };
        for i in 0..count {
            let mut draw = || (u128::from(rng.next()) << 64) | u128::from(rng.next());
            let (a, b) = if bits <= 4 {
                (i as u128, (i >> bits) as u128)
            } else if i < 4 {
                (min, [0, mask, 1, min][i])
            } else {
                (draw(), draw())
            };
            let env = HashMap::from([(sx, exact(a)), (sy, exact(b))]);
            let mut memo = HashMap::new();
            for ((root, c), w) in roots.iter().zip(&cold).zip(&warm) {
                let expected = reference(&arena, &env, *root, &mut memo);
                for &id in [c, w] {
                    assert_eq!(arena.bits(id).unwrap(), bits);
                    assert_eq!(
                        reference(&arena, &env, id, &mut memo),
                        expected,
                        "seed {seed}, case {i}"
                    );
                }
                checks += 1;
                invalid += usize::from(expected.is_none());
            }
        }
    }
    eprintln!("{checks} root/input pairs, {invalid} invalid");
}
