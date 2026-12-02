//! The shared condition vocabulary. x86's 16 predicates (`Jcc`/`SETcc`/`CMOVcc`
//! over EFLAGS) and ARM64's 16 condition fields (`B.cond`/`CSEL`/`CCMP` over
//! NZCV) are *the same boolean formulas* over differently named bits — with one
//! twist, the inverted carry polarity on subtraction, which the manifest's
//! [`FlagModel`](crate::manifest::FlagModel) captures. One vocabulary and one
//! evaluator (`LiftCtx::eval_cond`, in `ctx.rs`) cover both.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// A condition predicate, evaluated against the flag bank by `eval_cond`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Cond {
    /// Equal (`ZF == 1` / `Z == 1`).
    Eq,
    /// Not equal.
    Ne,
    /// Unsigned `<` (carry/borrow formula, polarity from manifest).
    ULt,
    /// Unsigned `>=`.
    UGe,
    /// Unsigned `<=`.
    ULe,
    /// Unsigned `>`.
    UGt,
    /// Signed `<` (`SF ^ OF` / `N ^ V`).
    SLt,
    /// Signed `>=`.
    SGe,
    /// Signed `<=`.
    SLe,
    /// Signed `>`.
    SGt,
    /// Negative (`SF`/`N` set).
    Neg,
    /// Non-negative.
    Pos,
    /// Overflow (`OF`/`V` set).
    Ovf,
    /// No overflow.
    NoOvf,
    /// Parity even (x86 only).
    ParityEven,
    /// Parity odd (x86 only).
    ParityOdd,
    /// Unconditional.
    Always,
}

impl Cond {
    /// The logical negation of this predicate.
    pub const fn invert(self) -> Cond {
        match self {
            Cond::Eq => Cond::Ne,
            Cond::Ne => Cond::Eq,
            Cond::ULt => Cond::UGe,
            Cond::UGe => Cond::ULt,
            Cond::ULe => Cond::UGt,
            Cond::UGt => Cond::ULe,
            Cond::SLt => Cond::SGe,
            Cond::SGe => Cond::SLt,
            Cond::SLe => Cond::SGt,
            Cond::SGt => Cond::SLe,
            Cond::Neg => Cond::Pos,
            Cond::Pos => Cond::Neg,
            Cond::Ovf => Cond::NoOvf,
            Cond::NoOvf => Cond::Ovf,
            Cond::ParityEven => Cond::ParityOdd,
            Cond::ParityOdd => Cond::ParityEven,
            Cond::Always => Cond::Always,
        }
    }
}
