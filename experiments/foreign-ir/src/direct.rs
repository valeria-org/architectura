//! Benchmark control only. Direct Bitwright expressions in place of interop.
//! Kept independent so CI can build the consumer with no Architectura dependency.
use super::{Context, Expr, Stop};

#[derive(Clone, Copy)]
pub(super) struct Value(Expr, Option<Expr>);

impl Value {
    pub fn total(e: Expr) -> Self {
        Self(e, None)
    }
    pub fn partial(_: &Context, value: Expr, invalid: Expr) -> Result<Self, Stop> {
        Ok(Self(value, Some(invalid)))
    }
    pub fn bits(self) -> Expr {
        self.0
    }
    pub fn invalid(self) -> Option<Expr> {
        self.1
    }

    pub fn merge(cx: &mut Context, cond: Self, t: Self, f: Self) -> Result<Self, Stop> {
        // Only total conditions occur in the fixture.
        if cond.1.is_some() {
            return Err(Stop::Unsupported);
        }
        let bits = cx.select(cond.0, t.0, f.0)?;
        if t.1.is_none() && f.1.is_none() {
            return Ok(Self::total(bits));
        }
        let zero = cx.bool(false)?;
        let invalid = cx.select(cond.0, t.1.unwrap_or(zero), f.1.unwrap_or(zero))?;
        Self::partial(cx, bits, invalid)
    }

    pub fn differs(self, cx: &mut Context, g: Expr, other: Self, h: Expr) -> Result<Expr, Stop> {
        if g != h {
            return Err(Stop::Unsupported);
        }
        let mut diff = cx.ne(self.0, other.0)?;
        if self.1.is_some() || other.1.is_some() {
            let zero = cx.bool(false)?;
            let l = self.1.unwrap_or(zero);
            let r = other.1.unwrap_or(zero);
            let invalid = cx.or(l, r)?;
            let bits = cx.select(invalid, zero, diff)?;
            let domain = cx.ne(l, r)?;
            diff = cx.or(domain, bits)?;
        }
        Ok(cx.and(g, diff)?)
    }
}

pub(super) fn partial_div(cx: &mut Context, x: Expr, d: Expr) -> Result<Value, Stop> {
    let q = cx.udiv(x, d)?;
    let bad = bitwright::traps::udiv(cx, x, d)?;
    Value::partial(cx, q, bad)
}
