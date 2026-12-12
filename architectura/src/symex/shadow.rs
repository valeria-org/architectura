//! The meaning of arena expressions in bitwright.
//!
//! Architectura's expressions are partial: division by zero, signed division overflow, an
//! out-of-range shift or rotate count and a byte swap of a non-byte width are *invalid*, and an
//! invalid input makes every user invalid (strictly, through `select` too). bitwright's
//! operators are total. So each arena node is translated into a pair: its total bitwright
//! **value**, equal to the Architectura value wherever that is defined, and an **invalid** guard, a
//! 1-bit bitwright expression that is 1 exactly when evaluating the node meets an invalid
//! operation (absent when that can never happen).
//!
//! Every node is translated when it is built (its *base* meaning, kept beside the node), and the
//! arena identifies nodes by it: see `ExprArena::build`. In the base meaning a semantic projection
//! is an opaque value, so it never changes. Once semantic operations are mapped to bitwright
//! extension operations (see `semantic_ext.rs`), their projections mean those operations; such
//! *interpreted* meanings are translated lazily, memoized, and forgotten when the mapping changes.
//! Facts, definedness, feasibility and simplification are answered by bitwright over meanings.

use architectura_core::{BinOp, CmpOp, UnOp};
use bitwright::{BitVec, CmpOpExt, Context, Expr, SymbolKey, Width};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use crate::symex::expr::{ExprArena, ExprError, ExprKind, ExprNode};
use crate::symex::ExprId;

mod wide;

/// The bitwright meaning of one arena node.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Meaning {
    /// The value wherever the node is defined.
    pub(crate) value: ShadowValue,
    /// 1 exactly when the node is invalid; `None` when it never is.
    pub(crate) invalid: Option<Expr>,
}

/// One logical bit vector. Wide values use low-first bitwright values of
/// `Width::MAX_BITS` bits, except for a possibly shorter last limb.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ShadowValue {
    Scalar(Expr),
    Wide(Arc<[Expr]>),
}

impl ShadowValue {
    pub(crate) fn scalar(&self) -> Option<Expr> {
        match self {
            Self::Scalar(value) => Some(*value),
            Self::Wide(_) => None,
        }
    }

    pub(crate) fn limbs(&self) -> &[Expr] {
        match self {
            Self::Scalar(value) => std::slice::from_ref(value),
            Self::Wide(values) => values,
        }
    }

    pub(crate) fn constant_limbs(&self, cx: &Context) -> Result<Option<Vec<u64>>, ExprError> {
        let mut result = Vec::new();
        for &limb in self.limbs() {
            let Some(value) = cx.as_const(limb).map_err(lift)? else {
                return Ok(None);
            };
            result.extend_from_slice(value.limbs());
        }
        Ok(Some(result))
    }
}

/// The arena's bitwright context and the memo of interpreted meanings.
#[derive(Debug, Default)]
pub(crate) struct Shadow {
    pub(crate) cx: Context,
    /// Interpreted meanings (only kept while some semantic operation is mapped).
    memo: Vec<Option<Meaning>>,
    /// Semantic operations that are bitwright extension operations in `cx`'s registry: the
    /// operation and its position in `mapped`.
    pub(crate) semantics:
        std::collections::HashMap<crate::symex::SemanticOpId, (bitwright::ext::ExtId, usize)>,
    /// Custom extension contracts verified in this context, including refusals.
    pub(super) checked: Vec<(crate::symex::SemanticOpDescriptor, bool)>,
    /// Invoked operations whose contracts failed in the current registry.
    pub(super) rejected: std::collections::HashSet<crate::symex::SemanticOpId>,
    /// The registry epoch `semantics` reflects and how many invocations it has seen under
    /// it (see `ExprArena::sync_semantics`).
    pub(crate) semantic_key: Option<(u64, usize)>,
    /// Every descriptor registered in `cx`'s registry, in its order (including ones since
    /// unmapped: a bitwright registry only grows).
    pub(crate) mapped: Vec<crate::symex::SemanticOpDescriptor>,
}

/// The arena's [`Shadow`]. Queries through a shared arena lock it; construction, which has the
/// arena exclusively, does not.
#[derive(Debug, Default)]
pub(crate) struct ShadowCell {
    inner: Mutex<Shadow>,
    fact_owner: OnceLock<Arc<()>>,
}

impl ShadowCell {
    /// A stable identity for external fact caches. The token survives arena
    /// moves and prevents address reuse without keeping the arena alive.
    pub(super) fn fact_owner(&self) -> &Arc<()> {
        self.fact_owner.get_or_init(|| Arc::new(()))
    }

    /// The shadow, for a query through a shared arena. No caller holds it across a call that
    /// locks it again.
    pub(crate) fn borrow_mut(&self) -> MutexGuard<'_, Shadow> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The shadow, without locking.
    pub(crate) fn get_mut(&mut self) -> &mut Shadow {
        self.inner.get_mut().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The key of an arena symbol in the bitwright context.
fn symbol_key(symbol: u32) -> u64 {
    u64::from(symbol)
}

/// The key of a materialized architectural choice: its own node, a stable produced value.
fn choice_key(node: ExprId) -> u64 {
    (1 << 63) | node.index() as u64
}

/// The key of a node whose meaning is not modelled here: a semantic projection (no registry is
/// visible here) or an operator this translation does not know.
fn opaque_key(node: ExprId) -> u64 {
    (1 << 62) | node.index() as u64
}

/// The key of the unknown definedness of an opaque node.
fn opaque_validity_key(node: ExprId) -> SymbolKey {
    SymbolKey::U64((3 << 62) | node.index() as u64)
}

pub(crate) fn width(bits: u16) -> Result<Width, ExprError> {
    Width::new(bits).map_err(|_| ExprError::InvalidWidth { bits })
}

pub(crate) fn lift(e: bitwright::Error) -> ExprError {
    match e {
        bitwright::Error::ArenaFull { limit } => ExprError::NodeBudgetExceeded {
            limit: limit as usize,
        },
        e => ExprError::Semantics {
            message: e.to_string(),
        },
    }
}

fn missing(what: &str) -> ExprError {
    ExprError::Semantics {
        message: format!("{what} is not translated"),
    }
}

impl Shadow {
    fn get(&self, id: ExprId) -> Option<Meaning> {
        self.memo.get(id.index()).cloned().flatten()
    }

    fn set(&mut self, id: ExprId, m: Meaning) {
        if self.memo.len() <= id.index() {
            self.memo.resize(id.index() + 1, None);
        }
        self.memo[id.index()] = Some(m);
    }

    /// An opaque value for node `n`, invalid when an input is or when its own unknown
    /// definedness says so.
    fn opaque(&mut self, n: ExprId, bits: u16, inner: Option<Expr>) -> Result<Meaning, ExprError> {
        let value = wide::symbol(&mut self.cx, opaque_key(n), bits)?;
        let unknown = self.unknown_validity(n)?;
        Ok(Meaning {
            value,
            invalid: self.either(inner, Some(unknown))?,
        })
    }

    /// The unknown definedness of node `n`.
    fn unknown_validity(&mut self, n: ExprId) -> Result<Expr, ExprError> {
        self.cx
            .symbol(opaque_validity_key(n), Width::W1)
            .map_err(lift)
    }

    /// `a | b` over optional guards.
    fn either(&mut self, a: Option<Expr>, b: Option<Expr>) -> Result<Option<Expr>, ExprError> {
        Ok(match (a, b) {
            (None, g) | (g, None) => g,
            (Some(x), Some(y)) => Some(self.cx.or(x, y).map_err(lift)?),
        })
    }

    /// `m` with a guard that construction folded to 0 dropped.
    pub(crate) fn normalized(&self, m: Meaning) -> Result<Meaning, ExprError> {
        Ok(match m.invalid {
            Some(g)
                if self
                    .cx
                    .as_const(g)
                    .map_err(lift)?
                    .is_some_and(|v| v.is_zero()) =>
            {
                Meaning { invalid: None, ..m }
            }
            _ => m,
        })
    }

    /// Drops every interpreted translation (for example after semantic operations became
    /// meaningful); the bitwright nodes stay, so translating again reuses them.
    pub(crate) fn forget_translations(&mut self) {
        self.memo.clear();
    }

    /// The meaning of `node` from the meanings of its inputs (`kid`). `n` is the node's own
    /// identity; without it, a node whose meaning names itself (a symbol, a choice, a projection,
    /// an operator not translated here) is `None`. With `interpret`, a projection of a mapped
    /// semantic operation is that operation.
    pub(crate) fn translate(
        &mut self,
        node: &ExprNode,
        n: Option<ExprId>,
        kid: impl Fn(&Shadow, ExprId) -> Option<Meaning>,
        interpret: bool,
    ) -> Result<Option<Meaning>, ExprError> {
        let sh = self;
        let bits = node.bits;
        let kid = |sh: &Shadow, c: ExprId| -> Result<Meaning, ExprError> {
            kid(sh, c).ok_or_else(|| missing("an input"))
        };
        Ok(Some(match &node.kind {
            ExprKind::Constant(limbs) => Meaning {
                value: wide::constant(&mut sh.cx, limbs, bits)?,
                invalid: None,
            },
            ExprKind::Symbol(symbol) => {
                let Some(n) = n else { return Ok(None) };
                Meaning {
                    value: wide::symbol(&mut sh.cx, symbol_key(symbol.0), bits)?,
                    // A derived symbol stands for a value whose definedness is unknown.
                    invalid: if node.may_be_invalid {
                        Some(sh.unknown_validity(n)?)
                    } else {
                        None
                    },
                }
            }
            ExprKind::Choice(_) => {
                let Some(n) = n else { return Ok(None) };
                Meaning {
                    value: wide::symbol(&mut sh.cx, choice_key(n), bits)?,
                    invalid: None,
                }
            }
            ExprKind::Binary { op, a, b } => {
                let (ma, mb) = (kid(sh, *a)?, kid(sh, *b)?);
                let inner = sh.either(ma.invalid, mb.invalid)?;
                let result = match (ma.value.scalar(), mb.value.scalar()) {
                    (Some(a), Some(b)) if bits <= Width::MAX_BITS => binary(&mut sh.cx, *op, a, b)?
                        .map(|(value, trap)| (ShadowValue::Scalar(value), trap)),
                    _ => Some(wide::binary(&mut sh.cx, *op, &ma.value, &mb.value, bits)?),
                };
                match result {
                    Some((value, trap)) => Meaning {
                        value,
                        invalid: sh.either(inner, trap)?,
                    },
                    None => match n {
                        Some(n) => sh.opaque(n, bits, inner)?,
                        None => return Ok(None),
                    },
                }
            }
            ExprKind::Unary { op, value } => {
                let m = kid(sh, *value)?;
                let result = match m.value.scalar() {
                    Some(value) => unary(&mut sh.cx, *op, value, width(bits)?)?
                        .map(|(value, trap)| (ShadowValue::Scalar(value), trap)),
                    None => Some(wide::unary(&mut sh.cx, *op, &m.value, bits)?),
                };
                match result {
                    Some((value, trap)) => Meaning {
                        value,
                        invalid: sh.either(m.invalid, trap)?,
                    },
                    None => match n {
                        Some(n) => sh.opaque(n, bits, m.invalid)?,
                        None => return Ok(None),
                    },
                }
            }
            ExprKind::Compare { op, a, b } => {
                let (ma, mb) = (kid(sh, *a)?, kid(sh, *b)?);
                let inner = sh.either(ma.invalid, mb.invalid)?;
                let value = match (ma.value.scalar(), mb.value.scalar()) {
                    (Some(a), Some(b)) => compare(*op)
                        .map(|op| sh.cx.cmp(op, a, b).map_err(lift))
                        .transpose()?,
                    _ => Some(wide::compare(&mut sh.cx, *op, &ma.value, &mb.value)?),
                };
                match value {
                    Some(value) => Meaning {
                        value: ShadowValue::Scalar(value),
                        invalid: inner,
                    },
                    None => match n {
                        Some(n) => sh.opaque(n, bits, inner)?,
                        None => return Ok(None),
                    },
                }
            }
            ExprKind::Zext { value } | ExprKind::Sext { value } | ExprKind::Trunc { value } => {
                let m = kid(sh, *value)?;
                Meaning {
                    value: wide::convert(
                        &mut sh.cx,
                        &m.value,
                        bits,
                        matches!(node.kind, ExprKind::Sext { .. }),
                    )?,
                    invalid: m.invalid,
                }
            }
            ExprKind::Select {
                cond,
                if_true,
                if_false,
            } => {
                let (mc, mt, mf) = (kid(sh, *cond)?, kid(sh, *if_true)?, kid(sh, *if_false)?);
                // Strict: an invalid input makes the select invalid, whichever arm is taken.
                let inner = sh.either(mc.invalid, mt.invalid)?;
                Meaning {
                    value: wide::select(
                        &mut sh.cx,
                        mc.value.scalar().expect("a select condition is one bit"),
                        &mt.value,
                        &mf.value,
                        bits,
                    )?,
                    invalid: sh.either(inner, mf.invalid)?,
                }
            }
            ExprKind::SemanticProjection {
                op, output, args, ..
            } => {
                let Some(n) = n else { return Ok(None) };
                let mut invalid = None;
                let mut values = Vec::with_capacity(args.len());
                for &a in args.iter() {
                    let m = kid(sh, a)?;
                    invalid = sh.either(invalid, m.invalid)?;
                    values.push(m.value.scalar());
                }
                // An operation the registry made meaningful is a bitwright extension call.
                if interpret
                    && let Some(&(ext, _)) = sh.semantics.get(op)
                    && let Some(values) = values.into_iter().collect::<Option<Vec<_>>>()
                    && let Ok(value) = sh.cx.ext_output(ext, usize::from(*output), &values)
                    && sh.cx.width(value).map_err(lift)?.bits() == bits
                {
                    Meaning {
                        value: ShadowValue::Scalar(value),
                        invalid,
                    }
                } else if node.may_be_invalid {
                    // A partial operation's own definedness is unknown here.
                    sh.opaque(n, bits, invalid)?
                } else {
                    Meaning {
                        value: wide::symbol(&mut sh.cx, opaque_key(n), bits)?,
                        invalid,
                    }
                }
            }
        }))
    }
}

impl ExprArena {
    /// The bitwright meaning of `id`: its base meaning, or, while semantic operations are
    /// mapped, its interpreted meaning (translating it, and everything below it not yet
    /// translated, on first use).
    pub(crate) fn meaning(&self, id: ExprId) -> Result<Meaning, ExprError> {
        let base = self.base_meaning(id)?;
        let mut sh = self.shadow.borrow_mut();
        if sh.semantics.is_empty() {
            return Ok(base);
        }
        if let Some(m) = sh.get(id) {
            return Ok(m);
        }
        // Iterative post-order over the untranslated part.
        let mut stack: Vec<(ExprId, bool)> = vec![(id, false)];
        while let Some((n, expanded)) = stack.pop() {
            if sh.get(n).is_some() {
                continue;
            }
            if !expanded {
                stack.push((n, true));
                for c in self.node(n)?.inputs() {
                    if sh.get(c).is_none() {
                        stack.push((c, false));
                    }
                }
                continue;
            }
            let m = sh
                .translate(self.node(n)?, Some(n), |sh, c| sh.get(c), true)?
                .ok_or_else(|| missing("the node"))?;
            let m = sh.normalized(m)?;
            sh.set(n, m);
        }
        sh.get(id).ok_or_else(|| missing("the node"))
    }
}

/// The comparison `op` in bitwright's spelling (`None` for one this translation does not know).
pub(crate) fn compare(op: CmpOp) -> Option<CmpOpExt> {
    Some(match op {
        CmpOp::Eq => CmpOpExt::Eq,
        CmpOp::Ne => CmpOpExt::Ne,
        CmpOp::ULt => CmpOpExt::Ult,
        CmpOp::ULe => CmpOpExt::Ule,
        CmpOp::UGt => CmpOpExt::Ugt,
        CmpOp::UGe => CmpOpExt::Uge,
        CmpOp::SLt => CmpOpExt::Slt,
        CmpOp::SLe => CmpOpExt::Sle,
        CmpOp::SGt => CmpOpExt::Sgt,
        CmpOp::SGe => CmpOpExt::Sge,
        _ => return None,
    })
}

/// A value and its own trap guard (1 when the operation is invalid); `None` for an operator this
/// translation does not know.
pub(crate) type Translated = Option<(Expr, Option<Expr>)>;

/// The value of `a op b`, and its own trap guard.
pub(crate) fn binary(
    cx: &mut Context,
    op: BinOp,
    a: Expr,
    b: Expr,
) -> Result<Translated, ExprError> {
    use bitwright::traps;
    let r = |e: Result<Expr, bitwright::Error>| e.map_err(lift);
    Ok(Some(match op {
        BinOp::Add => (r(cx.add(a, b))?, None),
        BinOp::Sub => (r(cx.sub(a, b))?, None),
        BinOp::Mul => (r(cx.mul(a, b))?, None),
        BinOp::MulWideU => (r(cx.mul_wide_u(a, b))?, None),
        BinOp::MulWideS => (r(cx.mul_wide_s(a, b))?, None),
        BinOp::UDiv => (r(cx.udiv(a, b))?, Some(r(traps::udiv(cx, a, b))?)),
        BinOp::URem => (r(cx.urem(a, b))?, Some(r(traps::urem(cx, a, b))?)),
        BinOp::SDiv => (r(cx.sdiv(a, b))?, Some(r(traps::sdiv(cx, a, b))?)),
        BinOp::SRem => (r(cx.srem(a, b))?, Some(r(traps::srem(cx, a, b))?)),
        BinOp::And => (r(cx.and(a, b))?, None),
        BinOp::Or => (r(cx.or(a, b))?, None),
        BinOp::Xor => (r(cx.xor(a, b))?, None),
        BinOp::AndNot => (r(cx.andn(a, b))?, None),
        BinOp::OrNot => (r(cx.orn(a, b))?, None),
        BinOp::Xnor => (r(cx.xnor(a, b))?, None),
        BinOp::SMin => (r(cx.smin(a, b))?, None),
        BinOp::SMax => (r(cx.smax(a, b))?, None),
        BinOp::UMin => (r(cx.umin(a, b))?, None),
        BinOp::UMax => (r(cx.umax(a, b))?, None),
        BinOp::Shl => (r(cx.shl(a, b))?, Some(r(traps::shift(cx, b))?)),
        BinOp::LShr => (r(cx.lshr(a, b))?, Some(r(traps::shift(cx, b))?)),
        BinOp::AShr => (r(cx.ashr(a, b))?, Some(r(traps::shift(cx, b))?)),
        BinOp::Rol => (r(cx.rotl(a, b))?, Some(r(traps::rotate(cx, b))?)),
        BinOp::Ror => (r(cx.rotr(a, b))?, Some(r(traps::rotate(cx, b))?)),
        BinOp::AddSatU => (r(cx.add_sat_u(a, b))?, None),
        BinOp::AddSatS => (r(cx.add_sat_s(a, b))?, None),
        BinOp::SubSatU => (r(cx.sub_sat_u(a, b))?, None),
        BinOp::SubSatS => (r(cx.sub_sat_s(a, b))?, None),
        _ => return Ok(None),
    }))
}

/// The value of `op(a)` at width `w`, and its own trap guard.
pub(crate) fn unary(
    cx: &mut Context,
    op: UnOp,
    a: Expr,
    w: Width,
) -> Result<Translated, ExprError> {
    let r = |e: Result<Expr, bitwright::Error>| e.map_err(lift);
    Ok(Some(match op {
        UnOp::Not => (r(cx.not(a))?, None),
        UnOp::Neg => (r(cx.neg(a))?, None),
        UnOp::Popcnt => (r(cx.popcnt(a))?, None),
        UnOp::Clz => (r(cx.clz(a))?, None),
        UnOp::Ctz => (r(cx.ctz(a))?, None),
        UnOp::BitReverse => (r(cx.bitrev(a))?, None),
        UnOp::Bswap => {
            if w.bits().is_multiple_of(8) {
                (r(cx.bswap(a))?, None)
            } else {
                // Always invalid: the value is never observed.
                (
                    r(cx.zero(w))?,
                    Some(r(cx.constant(&BitVec::one(Width::W1)))?),
                )
            }
        }
        _ => return Ok(None),
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use architectura_core::{
        evaluate_binop, evaluate_compare, evaluate_unop, BitVecConversion, ExactBitVec, ExactEval,
    };

    use super::*;
    use crate::symex::{ExprView, SymbolId};

    /// An arena can be shared between threads: queries lock its bitwright context.
    #[test]
    fn an_arena_is_send_and_sync() {
        fn shareable<T: Send + Sync>() {}
        shareable::<ExprArena>();
        shareable::<crate::symex::SemanticExprArena>();
    }

    const BINOPS: [BinOp; 25] = [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::UDiv,
        BinOp::SDiv,
        BinOp::URem,
        BinOp::SRem,
        BinOp::And,
        BinOp::Or,
        BinOp::Xor,
        BinOp::AndNot,
        BinOp::OrNot,
        BinOp::Xnor,
        BinOp::Shl,
        BinOp::LShr,
        BinOp::AShr,
        BinOp::Rol,
        BinOp::Ror,
        BinOp::SMin,
        BinOp::SMax,
        BinOp::UMin,
        BinOp::UMax,
        BinOp::AddSatS,
        BinOp::AddSatU,
        BinOp::SubSatS,
    ];
    const UNOPS: [UnOp; 7] = [
        UnOp::Not,
        UnOp::Neg,
        UnOp::Popcnt,
        UnOp::Clz,
        UnOp::Ctz,
        UnOp::Bswap,
        UnOp::BitReverse,
    ];
    const CMPS: [CmpOp; 10] = [
        CmpOp::Eq,
        CmpOp::Ne,
        CmpOp::ULt,
        CmpOp::ULe,
        CmpOp::UGt,
        CmpOp::UGe,
        CmpOp::SLt,
        CmpOp::SLe,
        CmpOp::SGt,
        CmpOp::SGe,
    ];

    pub(crate) struct Rng(pub(crate) u64);
    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        pub(crate) fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// A random expression of width `bits` over the symbols `syms` (all of width `bits`).
    pub(crate) fn build(
        arena: &mut ExprArena,
        rng: &mut Rng,
        syms: &[ExprId],
        bits: u16,
        depth: u32,
    ) -> ExprId {
        if depth == 0 || rng.below(5) == 0 {
            return match rng.below(3) {
                0 => {
                    let w = u64::from(bits);
                    let v = [
                        0,
                        1,
                        w,
                        w.saturating_sub(1),
                        u64::MAX,
                        // The sign bit, where it fits in the u64 an immediate takes.
                        1u64.checked_shl(u32::from(bits - 1)).unwrap_or(0),
                        rng.next(),
                    ][rng.below(7) as usize];
                    let v = if bits >= 64 { v } else { v & ((1 << bits) - 1) };
                    arena.imm(v, bits).unwrap()
                }
                _ => syms[rng.below(syms.len() as u64) as usize],
            };
        }
        let d = depth - 1;
        match rng.below(8) {
            0 => {
                let v = build(arena, rng, syms, bits, d);
                arena.unop(UNOPS[rng.below(7) as usize], v, bits).unwrap()
            }
            1 => {
                // A comparison, extended back.
                let a = build(arena, rng, syms, bits, d);
                let b = build(arena, rng, syms, bits, d);
                let c = arena.compare(CMPS[rng.below(10) as usize], a, b).unwrap();
                if bits == 1 {
                    c
                } else if rng.below(2) == 0 {
                    arena.zext(c, bits).unwrap()
                } else {
                    arena.sext(c, bits).unwrap()
                }
            }
            2 => {
                let c = build(arena, rng, syms, bits, d);
                let c = if bits == 1 {
                    c
                } else {
                    arena.trunc(c, 1).unwrap()
                };
                let t = build(arena, rng, syms, bits, d);
                let f = build(arena, rng, syms, bits, d);
                arena.select(c, t, f).unwrap()
            }
            3 if bits >= 2 => {
                // A widening multiply, truncated back.
                let a = build(arena, rng, syms, bits, d);
                let b = build(arena, rng, syms, bits, d);
                let op = if rng.below(2) == 0 {
                    BinOp::MulWideU
                } else {
                    BinOp::MulWideS
                };
                let m = arena.binary(op, a, b).unwrap();
                if rng.below(2) == 0 {
                    arena.trunc(m, bits).unwrap()
                } else {
                    // The high half.
                    let sh = arena.imm(u64::from(bits), bits * 2).unwrap();
                    let hi = arena.binary(BinOp::LShr, m, sh).unwrap();
                    arena.trunc(hi, bits).unwrap()
                }
            }
            _ => {
                let a = build(arena, rng, syms, bits, d);
                let b = build(arena, rng, syms, bits, d);
                let op = if rng.below(26) == 25 {
                    BinOp::SubSatU
                } else {
                    BINOPS[rng.below(25) as usize]
                };
                arena.binary(op, a, b).unwrap()
            }
        }
    }

    /// Architectura's own meaning: the exact value, or `None` when invalid (strictly).
    pub(crate) fn reference(
        arena: &ExprArena,
        env: &HashMap<SymbolId, ExactBitVec>,
        id: ExprId,
        memo: &mut HashMap<ExprId, Option<ExactBitVec>>,
    ) -> Option<ExactBitVec> {
        if let Some(v) = memo.get(&id) {
            return *v;
        }
        let bits = arena.bits(id).unwrap();
        let val = |e: ExactEval| e.value();
        let r = match arena.view(id).unwrap() {
            ExprView::Constant(limbs) => Some(ExactBitVec::new(bits, limbs).unwrap()),
            ExprView::Symbol(s) => Some(env[&s]),
            ExprView::Binary { op, a, b } => {
                let (x, y) = (
                    reference(arena, env, a, memo),
                    reference(arena, env, b, memo),
                );
                match (x, y) {
                    (Some(x), Some(y)) => val(evaluate_binop(op, x, y).unwrap()),
                    _ => None,
                }
            }
            ExprView::Unary { op, value } => {
                reference(arena, env, value, memo).and_then(|x| val(evaluate_unop(op, x).unwrap()))
            }
            ExprView::Compare { op, a, b } => {
                let (x, y) = (
                    reference(arena, env, a, memo),
                    reference(arena, env, b, memo),
                );
                match (x, y) {
                    (Some(x), Some(y)) => val(evaluate_compare(op, x, y).unwrap()),
                    _ => None,
                }
            }
            ExprView::Zext { value } => reference(arena, env, value, memo)
                .map(|x| x.convert(BitVecConversion::ZeroExtend, bits).unwrap()),
            ExprView::Sext { value } => reference(arena, env, value, memo)
                .map(|x| x.convert(BitVecConversion::SignExtend, bits).unwrap()),
            ExprView::Trunc { value } => reference(arena, env, value, memo)
                .map(|x| x.convert(BitVecConversion::Truncate, bits).unwrap()),
            ExprView::Select {
                cond,
                if_true,
                if_false,
            } => {
                let c = reference(arena, env, cond, memo);
                let t = reference(arena, env, if_true, memo);
                let f = reference(arena, env, if_false, memo);
                match (c, t, f) {
                    (Some(c), Some(t), Some(f)) => Some(if c.is_zero() { f } else { t }),
                    _ => None,
                }
            }
            v => panic!("unexpected node {v:?}"),
        };
        memo.insert(id, r);
        r
    }

    /// Every node of random Architectura DAGs, at every assignment of two symbols of widths 1
    /// to 4 and at sampled wide ones: the bitwright value equals Architectura's wherever it is
    /// defined, and the invalid guard is 1 exactly where it is not.
    #[test]
    fn meanings_agree_with_the_exact_evaluator() {
        let mut checked = 0u64;
        let mut invalid = 0u64;
        for seed in 0..600u64 {
            let mut rng = Rng(0x5ad0_0000 + seed);
            let bits = [1u16, 2, 3, 4, 8, 13, 64, 100][(seed % 8) as usize];
            let mut arena = ExprArena::default();
            let x = arena.named_symbol("x", bits).unwrap();
            let y = arena.named_symbol("y", bits).unwrap();
            let root = build(&mut arena, &mut rng, &[x, y], bits, 4);
            let nodes: Vec<ExprId> = (0..arena.len() as u32).map(ExprId).collect();
            let meanings: Vec<Meaning> = nodes.iter().map(|&n| arena.meaning(n).unwrap()).collect();
            let _ = root;
            let (sx, sy) = (
                arena.symbol_id(x).unwrap().unwrap(),
                arena.symbol_id(y).unwrap().unwrap(),
            );
            let assignments: Vec<(u64, u64)> = if bits <= 4 {
                let n = 1u64 << bits;
                (0..n * n).map(|k| (k % n, k / n)).collect()
            } else {
                (0..64).map(|_| (rng.next(), rng.next())).collect()
            };
            for (vx, vy) in assignments {
                let exact = |v: u64| {
                    let limbs = [v, v.rotate_left(13), !v, v ^ 0x55];
                    let n = usize::from(bits).div_ceil(64);
                    let mut l = limbs[..n].to_vec();
                    if !bits.is_multiple_of(64) {
                        l[n - 1] &= (1u64 << (bits % 64)) - 1;
                    }
                    ExactBitVec::new(bits, &l).unwrap()
                };
                let (ex, ey) = (exact(vx), exact(vy));
                let env: HashMap<SymbolId, ExactBitVec> =
                    [(sx, ex), (sy, ey)].into_iter().collect();
                let benv: HashMap<SymbolKey, BitVec> = [
                    (
                        SymbolKey::U64(symbol_key(sx.0)),
                        BitVec::from_limbs(width(bits).unwrap(), ex.limbs()).unwrap(),
                    ),
                    (
                        SymbolKey::U64(symbol_key(sy.0)),
                        BitVec::from_limbs(width(bits).unwrap(), ey.limbs()).unwrap(),
                    ),
                ]
                .into_iter()
                .collect();
                let mut memo = HashMap::new();
                for (n, m) in nodes.iter().zip(&meanings) {
                    let want = reference(&arena, &env, *n, &mut memo);
                    let v = arena
                        .shadow
                        .borrow_mut()
                        .cx
                        .eval(&[m.value.scalar().unwrap()], &benv)
                        .unwrap()[0];
                    let bad = match m.invalid {
                        Some(g) => {
                            !arena.shadow.borrow_mut().cx.eval(&[g], &benv).unwrap()[0].is_zero()
                        }
                        None => false,
                    };
                    checked += 1;
                    match want {
                        Some(w) => {
                            assert!(
                                !bad,
                                "seed {seed}: {n:?} is valid but the guard says invalid"
                            );
                            assert_eq!(
                                v.limbs(),
                                w.limbs(),
                                "seed {seed}: {n:?} at x={ex:?} y={ey:?}"
                            );
                        }
                        None => {
                            invalid += 1;
                            assert!(
                                bad,
                                "seed {seed}: {n:?} is invalid but the guard says valid"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            checked > 500_000 && invalid > 50_000,
            "{checked} checked, {invalid} invalid"
        );
    }
}
