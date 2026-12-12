//! Differential LLVM 21 refinement pilot, restricted to acyclic integer
//! functions. Traversal reads verified LLVM handles directly. The text route
//! in the tests is a separate oracle, never a fallback for unsupported IR.

mod native;
mod replay;
mod symbolic;

use crate::{solve, Budget, Model, Stop};
use bitwright::{transform::Mismatch, Context, Expr, Width};
use native::Id;
use std::time::{Duration, Instant};

pub use native::Function;

/// Opt into per-call timing by setting `ffi_time` to `Some(Duration::ZERO)`.
/// This includes clock overhead. Run separately from throughput measurements.
#[derive(Default, Debug)]
pub struct Profile {
    pub calls: u64,
    pub ffi_time: Option<Duration>,
    pub lowering: Duration,
    pub proof: Duration,
    pub replay: Duration,
}

impl Profile {
    fn call<T>(&mut self, f: impl FnOnce() -> T) -> T {
        self.calls += 1;
        if let Some(time) = &mut self.ffi_time {
            let start = Instant::now();
            let result = f();
            *time += start.elapsed();
            result
        } else {
            f()
        }
    }
}

#[derive(Default)]
struct Choices<'m> {
    // Program order of first encounter, independent of pointer values.
    symbols: Vec<(Id<'m>, Expr, Width)>,
}

impl<'m> Choices<'m> {
    fn at(&mut self, id: Id<'m>, width: Width, cx: &mut Context) -> Result<Expr, Stop> {
        if let Some((_, e, _)) = self.symbols.iter().find(|(i, _, _)| *i == id) {
            return Ok(*e);
        }
        let choice = cx.fresh_symbol(width)?;
        self.symbols.push((id, choice, width));
        Ok(choice)
    }

    fn assignments(&self) -> Result<impl Iterator<Item = Vec<u64>>, Stop> {
        let mut count = 1u64;
        for (_, _, width) in &self.symbols {
            count = count
                .checked_mul(1u64.checked_shl(width.bits().into()).ok_or(Stop::Search)?)
                .ok_or(Stop::Search)?;
        }
        Ok((0..count).map(|mut n| {
            self.symbols
                .iter()
                .map(|(_, _, w)| {
                    let v = n & ((1u64 << w.bits()) - 1);
                    n >>= w.bits();
                    v
                })
                .collect()
        }))
    }
}

/// Stable values only. A source may have multiple failing executions. The
/// reason records the first, after replay has rejected *all* source choices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Witness {
    pub inputs: Vec<u64>,
    pub target_choices: Vec<u64>,
    pub reason: Mismatch,
}

fn read_model(cx: &Context, model: &Model, symbol: Expr) -> Result<u64, Stop> {
    let id = cx.symbol_id(symbol)?.ok_or(Stop::BadWitness)?;
    let key = cx.symbol_key(id).ok_or(Stop::BadWitness)?;
    // Zero completes a don't-care symbol eliminated by the prover.
    Ok(model
        .iter()
        .find(|(k, _)| k == key)
        .map_or(0, |(_, v)| v.limbs()[0]))
}

struct Pair<'a, 'm> {
    source: &'a Function<'m>,
    target: &'a Function<'m>,
    inputs: Vec<Expr>,
    lhs: symbolic::Summary<'m>,
    rhs: symbolic::Summary<'m>,
}

impl<'a, 'm> Pair<'a, 'm> {
    fn lower(
        source: &'a Function<'m>,
        target: &'a Function<'m>,
        cx: &mut Context,
        b: &mut Budget<'_>,
        p: &mut Profile,
    ) -> Result<Self, Stop> {
        b.poll(cx)?;
        if source.result != target.result || source.params.len() != target.params.len() {
            return Err(Stop::Unsupported);
        }
        let start = Instant::now();
        let mut inputs = Vec::new();
        for ((_, left), (_, right)) in source.params.iter().zip(&target.params) {
            b.step(cx)?;
            if left != right {
                return Err(Stop::Unsupported);
            }
            inputs.push(cx.fresh_symbol(*left)?);
        }
        let lhs = symbolic::lower(source, &inputs, cx, b, p)?;
        let rhs = symbolic::lower(target, &inputs, cx, b, p)?;
        p.lowering += start.elapsed();
        Ok(Self {
            source,
            target,
            inputs,
            lhs,
            rhs,
        })
    }

    fn reason(
        &self,
        inputs: &[u64],
        target_choices: &[u64],
        cx: &Context,
        b: &mut Budget<'_>,
        p: &mut Profile,
    ) -> Result<Mismatch, Stop> {
        let start = Instant::now();
        let fits = |n: u64, w: Width| n <= (u64::MAX >> (64 - w.bits()));
        if inputs.len() != self.inputs.len()
            || target_choices.len() != self.rhs.choices.symbols.len()
            || inputs
                .iter()
                .zip(&self.source.params)
                .any(|(n, (_, w))| !fits(*n, *w))
            || target_choices
                .iter()
                .zip(&self.rhs.choices.symbols)
                .any(|(n, (_, _, w))| !fits(*n, *w))
        {
            return Err(Stop::BadWitness);
        }
        let mut interpreter = replay::Interpreter {
            inputs,
            cx,
            b,
            profile: p,
        };
        let actual = interpreter.run(self.target, &self.rhs.choices, target_choices)?;
        let mut reason = None;
        for assignment in self.lhs.choices.assignments()? {
            let expected = interpreter.run(self.source, &self.lhs.choices, &assignment)?;
            let mismatch = actual.mismatch(expected).ok_or(Stop::BadWitness)?;
            reason.get_or_insert(mismatch);
        }
        p.replay += start.elapsed();
        b.poll(cx)?;
        reason.ok_or(Stop::BadWitness)
    }
}

impl Witness {
    /// Check an externally supplied witness without invoking the prover.
    /// Reconstruct the choice order, then run the independent interpreter.
    pub fn replay(
        &self,
        source: &Function<'_>,
        target: &Function<'_>,
        cx: &mut Context,
        b: &mut Budget<'_>,
        p: &mut Profile,
    ) -> Result<(), Stop> {
        let pair = Pair::lower(source, target, cx, b, p)?;
        if pair.reason(&self.inputs, &self.target_choices, cx, b, p)? != self.reason {
            return Err(Stop::BadWitness);
        }
        Ok(())
    }
}

/// Check whether target refines source. `Ok(None)` is a proof, `Ok(Some(..))`
/// is a concretely replayed counterexample and every stop is inconclusive.
/// Supply the same caller-owned context and budget for both sides of one job.
pub fn refine(
    source: &Function<'_>,
    target: &Function<'_>,
    cx: &mut Context,
    b: &mut Budget<'_>,
    p: &mut Profile,
) -> Result<Option<Witness>, Stop> {
    let pair = Pair::lower(source, target, cx, b, p)?;
    let start = Instant::now();
    let mismatch = symbolic::mismatch(&pair.lhs, &pair.rhs, cx, b)?;
    p.lowering += start.elapsed();
    let start = Instant::now();
    let answer = solve(cx, mismatch, b);
    p.proof += start.elapsed();
    let answer = answer?;
    b.poll(cx)?;
    let Some(model) = answer else { return Ok(None) };
    let start = Instant::now();
    let mut inputs = Vec::new();
    let mut target_choices = Vec::new();
    for symbol in &pair.inputs {
        b.step(cx)?;
        inputs.push(read_model(cx, &model, *symbol)?);
    }
    for (_, symbol, _) in &pair.rhs.choices.symbols {
        b.step(cx)?;
        target_choices.push(read_model(cx, &model, *symbol)?);
    }
    p.replay += start.elapsed();
    let reason = pair.reason(&inputs, &target_choices, cx, b, p)?;
    Ok(Some(Witness {
        inputs,
        target_choices,
        reason,
    }))
}
