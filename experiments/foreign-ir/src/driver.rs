//! A host-driven, statically dispatched traversal experiment. No IR objects
//! live here. A frontend owns the meaning of an edge, including PHI bindings,
//! assumptions, effects, and the ordering of exceptions.

use crate::{Budget, Stop};
use bitwright::Context;

pub type Step<F> = Result<
    Transition<<F as Frontend>::Cursor, <F as Frontend>::State, <F as Frontend>::Exit>,
    Stop,
>;

pub trait Frontend {
    type Cursor;
    type State;
    type Exit;

    /// Advance a bounded span. Charge steps inside the span, including on
    /// back-edges. A fork leaves one successor in place and returns the other.
    fn advance(
        &mut self,
        cursor: &mut Self::Cursor,
        state: &mut Self::State,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Step<Self>;
}

pub enum Transition<C, S, E> {
    Continue,
    Fork(C, S),
    Exit(E),
    Unresolved,
    Yield,
    /// Only for a proved contradiction.
    Pruned,
}

pub struct Paths<C, S, E> {
    pub exits: Vec<E>,
    pub open: Vec<(C, S)>,
}

/// One independent job. The host can suspend between any two spans or
/// extract open edges and resume them after validating graph revisions.
pub struct Search<C, S, E> {
    pending: Vec<(C, S)>,
    stopped: Option<Stop>,
    pub paths: Paths<C, S, E>,
}

impl<C, S, E> Search<C, S, E> {
    pub fn new(cursor: C, state: S) -> Self {
        Self {
            pending: vec![(cursor, state)],
            stopped: None,
            paths: Paths {
                exits: Vec::new(),
                open: Vec::new(),
            },
        }
    }

    /// Returns true when all scheduled paths are accounted for. A stopped
    /// job is inconclusive and must be discarded, including partial results.
    pub fn span<F: Frontend<Cursor = C, State = S, Exit = E>>(
        &mut self,
        f: &mut F,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<bool, Stop> {
        if let Some(reason) = self.stopped {
            return Err(reason);
        }
        let result = self.advance(f, cx, b);
        self.stopped = result.as_ref().err().copied();
        result
    }

    fn advance<F: Frontend<Cursor = C, State = S, Exit = E>>(
        &mut self,
        f: &mut F,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<bool, Stop> {
        b.poll(cx)?;
        let Some((mut cursor, mut state)) = self.pending.pop() else {
            return Ok(true);
        };
        let before = b.work.steps;
        let result = f.advance(&mut cursor, &mut state, cx, b).inspect_err(|_| {
            // A failed operation may have created expressions since the last
            // poll. Keep the original cause of failure when charging them.
            let _ = b.poll(cx);
        })?;
        match result {
            Transition::Exit(e) => self.paths.exits.push(e),
            Transition::Unresolved => self.paths.open.push((cursor, state)),
            Transition::Pruned => {}
            other => {
                // A frontend yielding without progress cannot bypass the limit.
                if before == b.work.steps {
                    b.step(cx)?;
                }
                if let Transition::Fork(c, s) = other {
                    b.work.forks += 1;
                    self.pending.push((c, s));
                }
                self.pending.push((cursor, state));
            }
        }
        b.poll(cx)?;
        Ok(self.pending.is_empty())
    }
}

pub type Results<F> = Paths<<F as Frontend>::Cursor, <F as Frontend>::State, <F as Frontend>::Exit>;

pub fn drive<F: Frontend>(
    frontend: &mut F,
    cursor: F::Cursor,
    state: F::State,
    cx: &mut Context,
    b: &mut Budget<'_>,
) -> Result<Results<F>, Stop> {
    let mut search = Search::new(cursor, state);
    while !search.span(frontend, cx, b)? {}
    Ok(search.paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Limits, Work};

    struct Stalled;
    impl Frontend for Stalled {
        type Cursor = ();
        type State = ();
        type Exit = ();
        fn advance(
            &mut self,
            _: &mut (),
            _: &mut (),
            _: &mut Context,
            _: &mut Budget<'_>,
        ) -> Step<Self> {
            Ok(Transition::Yield)
        }
    }

    #[test]
    fn zero_progress_yields_cannot_conceal_an_exhausted_job() {
        let mut cx = Context::new();
        let mut runner = Search::new((), ());
        let mut b = Budget {
            limits: Limits {
                steps: 1,
                ..Limits::default()
            },
            work: Work::default(),
            cancelled: &mut |_| false,
        };
        assert_eq!(runner.span(&mut Stalled, &mut cx, &mut b), Ok(false));
        assert_eq!(runner.span(&mut Stalled, &mut cx, &mut b), Err(Stop::Steps));
        assert_eq!(runner.span(&mut Stalled, &mut cx, &mut b), Err(Stop::Steps));
    }
}
