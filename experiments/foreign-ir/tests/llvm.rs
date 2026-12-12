//! LLVM refinement checks via Bitwright's scalar IR subset. No LLVM installation required.
//! See https://llvm.org/docs/UndefinedBehavior.html for immediate UB and poison.

use bitwright::transform::{validate, Config, Mismatch, Shown, Verdict};
use bitwright::BitVec;

fn verdict(source: &str, target: &str) -> Verdict {
    let reports = validate(source, Some(target), &Config::default()).unwrap();
    assert_eq!(reports.len(), 1);
    reports[0].verdict()
}

// Check both directions and retain the actual one-argument counterexample.
fn one_way(source: &str, target: &str, expected: Mismatch) -> BitVec {
    let forward = verdict(source, target);
    assert!(matches!(forward, Verdict::Valid), "{forward:?}");
    let reverse = verdict(target, source);
    let Verdict::Invalid(witness) = reverse else {
        panic!("expected a counterexample, got {reverse:?}");
    };
    assert_eq!(witness.mismatch, expected);
    let Shown::Value(n) = &witness.inputs[0].2 else {
        panic!("the input is noundef");
    };
    *n
}

#[test]
fn masking_oversized_shift_poison_is_a_one_way_refinement() {
    let plain = "define i8 @shift(i8 noundef %n) {
  %s = shl i8 1, %n
  ret i8 %s
}";
    let masked = "define i8 @shift(i8 noundef %n) {
  %s = shl i8 1, %n
  %small = icmp ult i8 %n, 8
  %r = select i1 %small, i8 %s, i8 0
  ret i8 %r
}";
    let n = one_way(plain, masked, Mismatch::TargetPoison);
    assert!(n.to_u64().unwrap() >= 8);

    #[cfg(feature = "interop")]
    check_observation(n);
}

#[cfg(feature = "interop")]
fn check_observation(count: BitVec) {
    use architectura::symex::guarded::Value;
    use bitwright::{traps, Context, Width};

    // Replay the witness. The same invalidity bit can model this local poison.
    // Symmetric observation equality must reject even the valid LLVM direction.
    let mut cx = Context::new();
    let n = cx.constant(&count).unwrap();
    let x = cx.one(Width::W8).unwrap();
    let bits = cx.shl(x, n).unwrap();
    let invalid = traps::shift(&mut cx, n).unwrap();
    let plain = Value::partial(&cx, bits, invalid).unwrap();
    let zero = Value::total(cx.zero(Width::W8).unwrap());
    let small = Value::total(cx.not(invalid).unwrap());
    let masked = Value::merge(&mut cx, small, plain, zero).unwrap();
    let reached = cx.bool(true).unwrap();
    let differs = plain.differs(&mut cx, reached, masked, reached).unwrap();
    assert_eq!(cx.as_const(differs).unwrap(), Some(BitVec::one(Width::W1)));
    let differs = masked.differs(&mut cx, reached, zero, reached).unwrap();
    assert_eq!(cx.as_const(differs).unwrap(), Some(BitVec::zero(Width::W1)));
}

#[test]
fn select_cannot_suppress_an_executed_division_by_zero() {
    let eager = "define i8 @divide(i8 noundef %n) {
  %q = udiv i8 17, %n
  %nz = icmp ne i8 %n, 0
  %r = select i1 %nz, i8 %q, i8 0
  ret i8 %r
}";
    let guarded = "define i8 @divide(i8 noundef %n) {
entry:
  %nz = icmp ne i8 %n, 0
  br i1 %nz, label %divide, label %fallback
divide:
  %q = udiv i8 17, %n
  ret i8 %q
fallback:
  ret i8 0
}";
    let n = one_way(eager, guarded, Mismatch::TargetUb);
    assert!(n.is_zero());
}
