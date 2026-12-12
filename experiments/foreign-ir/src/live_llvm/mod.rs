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

fn read_model(
    cx: &Context,
    mut model: Model,
    inputs: &[Expr],
    choices: &Choices<'_>,
    b: &mut Budget<'_>,
) -> Result<(Vec<u64>, Vec<u64>), Stop> {
    let mut take = |symbol| {
        b.step(cx)?;
        let id = cx.symbol_id(symbol)?.ok_or(Stop::BadWitness)?;
        let key = cx.symbol_key(id).ok_or(Stop::BadWitness)?;
        let Some(index) = model.iter().position(|(k, _)| k == key) else {
            // Replay checks the zero completion of omitted don't-care symbols.
            return Ok(0);
        };
        let (_, value) = model.swap_remove(index);
        if value.width() != cx.width(symbol)? {
            return Err(Stop::BadWitness);
        }
        value.to_u64().ok_or(Stop::BadWitness)
    };
    let mut arguments = Vec::with_capacity(inputs.len());
    let mut target_choices = Vec::with_capacity(choices.symbols.len());
    for symbol in inputs {
        arguments.push(take(*symbol)?);
    }
    for (_, symbol, _) in &choices.symbols {
        target_choices.push(take(*symbol)?);
    }
    // Source choices were eliminated. Leftovers are duplicate or unknown keys.
    if !model.is_empty() {
        return Err(Stop::BadWitness);
    }
    Ok((arguments, target_choices))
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
    let (inputs, target_choices) = read_model(cx, model, &pair.inputs, &pair.rhs.choices, b)?;
    p.replay += start.elapsed();
    let reason = pair.reason(&inputs, &target_choices, cx, b, p)?;
    Ok(Some(Witness {
        inputs,
        target_choices,
        reason,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Limits, Work};
    use bitwright::{BitVec, SymbolKey};

    #[test]
    fn model_assignments_must_match_each_declared_symbol_at_most_once() {
        let mut cx = Context::new();
        let x = cx.symbol(SymbolKey::U64(0), Width::W8).unwrap();
        let mut b = Budget {
            limits: Limits::default(),
            work: Work::default(),
            cancelled: &mut |_| false,
        };
        let mut read = |model| read_model(&cx, model, &[x], &Choices::default(), &mut b);
        let entry = |key, width| (SymbolKey::U64(key), BitVec::one(width));
        assert_eq!(read(vec![]), Ok((vec![0], vec![])));
        assert_eq!(read(vec![entry(0, Width::W8)]), Ok((vec![1], vec![])));
        for model in [
            vec![entry(0, Width::W16)],
            vec![entry(1, Width::W8)],
            vec![entry(0, Width::W8), entry(0, Width::W8)],
        ] {
            assert_eq!(read(model), Err(Stop::BadWitness));
        }
    }
}
