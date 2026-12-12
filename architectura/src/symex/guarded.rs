//! Experimental scalar interop for a host that already owns a Bitwright context.
//!
//! Use one context for both sides. A value carries the domain on which it is
//! defined. An edge guard says whether it was observed at all. The host owns
//! control flow, observable effects, exceptions and correspondence between exits.
//! Keep distinct faults as distinct outputs when the fault kind is observable.
//! All operations here build a bounded number of expressions and run no solver.
//! Available to external callers with the `symex-interop` feature.
//!
//! [`Value::merge`] is a branch join. [`Value::strict_select`] evaluates both arms.
//! Use [`Value::architectural_binary`] only for Architectura's partial operations.
//! For a total host operation such as SMT-LIB division, build its total result in
//! Bitwright, propagating any invalid inputs according to the host's contract.

use super::shadow::{binary, lift};
use super::ExprError;
use architectura_core::BinOp;
use bitwright::{Context, Expr};

/// A scalar expression and an optional one-bit invalidity predicate.
/// The expression has no observable meaning where the predicate is true.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    pub(super) value: Expr,
    pub(super) invalid: Option<Expr>,
}

fn either(cx: &mut Context, a: Option<Expr>, b: Option<Expr>) -> Result<Option<Expr>, ExprError> {
    Ok(match (a, b) {
        (None, g) | (g, None) => g,
        (Some(x), Some(y)) => Some(cx.or(x, y).map_err(lift)?),
    })
}

impl Value {
    /// Apply the scalar translation used by the native validator. An operation
    /// outside this translation returns `Ok(None)` and cannot justify a proof.
    pub fn architectural_binary(
        cx: &mut Context,
        op: BinOp,
        a: Self,
        b: Self,
    ) -> Result<Option<Self>, ExprError> {
        let Some((value, trap)) = binary(cx, op, a.value, b.value)? else {
            return Ok(None);
        };
        let inputs = either(cx, a.invalid, b.invalid)?;
        Ok(Some(Self {
            value,
            invalid: either(cx, inputs, trap)?,
        }))
    }

    /// Strict expression select. A bad input invalidates the result even if the
    /// other value is selected. This is the contract of the expression arena.
    pub fn strict_select(
        cx: &mut Context,
        condition: Self,
        yes: Self,
        no: Self,
    ) -> Result<Self, ExprError> {
        let value = cx
            .select(condition.value, yes.value, no.value)
            .map_err(lift)?;
        let inner = either(cx, condition.invalid, yes.invalid)?;
        Ok(Self {
            value,
            invalid: either(cx, inner, no.invalid)?,
        })
    }

    /// Lazy control-flow merge. Only the chosen edge contributes invalidity.
    /// The condition itself is always evaluated.
    #[cfg(any(feature = "symex-interop", feature = "transform-check"))]
    pub fn merge(
        cx: &mut Context,
        condition: Self,
        yes: Self,
        no: Self,
    ) -> Result<Self, ExprError> {
        let arm = match (yes.invalid, no.invalid) {
            (None, None) => None,
            (t, f) => {
                let clear = cx.zero(bitwright::Width::W1).map_err(lift)?;
                Some(
                    cx.select(condition.value, t.unwrap_or(clear), f.unwrap_or(clear))
                        .map_err(lift)?,
                )
            }
        };
        Ok(Self {
            value: cx
                .select(condition.value, yes.value, no.value)
                .map_err(lift)?,
            invalid: either(cx, condition.invalid, arm)?,
        })
    }
}

#[cfg(feature = "symex-interop")]
fn predicate(cx: &Context, guard: Expr) -> Result<(), ExprError> {
    let actual = cx.width(guard).map_err(lift)?.bits();
    if actual != 1 {
        return Err(ExprError::WidthMismatch {
            context: "guarded scalar predicate",
            expected: 1,
            actual,
        });
    }
    Ok(())
}

#[cfg(feature = "symex-interop")]
impl Value {
    /// The host declares this expression defined on every input.
    pub fn total(value: Expr) -> Self {
        Self {
            value,
            invalid: None,
        }
    }

    /// Attach the host's own invalidity condition. Both handles belong to `cx`.
    pub fn partial(cx: &Context, value: Expr, invalid: Expr) -> Result<Self, ExprError> {
        cx.width(value).map_err(lift)?;
        predicate(cx, invalid)?;
        Ok(Self {
            value,
            invalid: Some(invalid),
        })
    }

    /// The totalized bits. Preserve the accompanying invalidity condition.
    pub fn bits(self) -> Expr {
        self.value
    }

    /// One where invalid. Absence means unconditionally defined.
    pub fn invalid(self) -> Option<Expr> {
        self.invalid
    }

    /// Build a mismatch predicate for one pair of corresponding observations.
    /// Different reachability or definedness is a mismatch in its own right.
    /// Distinct payloads matter only where both observations are defined.
    /// Reach predicates must be total. Represent a failing branch condition
    /// explicitly, for example as a separate fault observation.
    pub fn differs(
        self,
        cx: &mut Context,
        reached: Expr,
        other: Self,
        other_reached: Expr,
    ) -> Result<Expr, ExprError> {
        predicate(cx, reached)?;
        predicate(cx, other_reached)?;
        let reach_diff = cx.xor(reached, other_reached).map_err(lift)?;
        let bits_diff = cx.ne(self.value, other.value).map_err(lift)?;
        let observed_diff = if self.invalid.is_none() && other.invalid.is_none() {
            bits_diff
        } else {
            let clear = cx.zero(bitwright::Width::W1).map_err(lift)?;
            let a = self.invalid.unwrap_or(clear);
            let b = other.invalid.unwrap_or(clear);
            let domain_diff = cx.xor(a, b).map_err(lift)?;
            let payload = cx.select(a, clear, bits_diff).map_err(lift)?;
            cx.or(domain_diff, payload).map_err(lift)?
        };
        // If only one side was reached, reach_diff already determines the answer.
        let observable = cx.and(reached, observed_diff).map_err(lift)?;
        cx.or(reach_diff, observable).map_err(lift)
    }
}
