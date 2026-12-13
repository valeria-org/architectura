use super::{
    native::{Cursor, Id},
    Choices, Function, Profile,
};
use crate::{
    driver::{drive, Frontend, Transition},
    Budget, Stop,
};
use bitwright::{traps, CmpOpExt, Context, Expr};
use llvm_sys::{prelude::LLVMBasicBlockRef, LLVMIntPredicate::*, LLVMOpcode::*};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy)]
struct Value {
    bits: Expr,
    poison: Expr,
}

impl Value {
    fn select(cx: &mut Context, cond: Expr, yes: Self, no: Self) -> Result<Self, Stop> {
        Ok(Self {
            bits: cx.select(cond, yes.bits, no.bits)?,
            poison: cx.select(cond, yes.poison, no.poison)?,
        })
    }
}

#[derive(Clone)]
struct State<'m> {
    env: HashMap<Id<'m>, Value>,
    visited: HashSet<LLVMBasicBlockRef>,
    path: Expr,
    ub: Expr,
}

impl<'m> State<'m> {
    fn get(&self, id: Id<'m>, cx: &mut Context, p: &mut Profile) -> Result<Value, Stop> {
        if let Some(value) = self.env.get(&id) {
            return Ok(*value);
        }
        let (w, n) = id.literal(p)?;
        Ok(Value {
            bits: cx.constant_u64(w, n.unwrap_or(0))?,
            poison: cx.bool(n.is_none())?,
        })
    }
}

struct Visitor<'a, 'm> {
    profile: &'a mut Profile,
    choices: Choices<'m>,
}

struct Exit {
    path: Expr,
    result: Value,
    ub: Expr,
}

impl<'m> Frontend for Visitor<'_, 'm> {
    type Cursor = Cursor<'m>;
    type State = State<'m>;
    type Exit = Exit;

    fn advance(
        &mut self,
        cursor: &mut Cursor<'m>,
        s: &mut State<'m>,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<Transition<Cursor<'m>, State<'m>, Exit>, Stop> {
        let p = &mut *self.profile;
        if cursor.first {
            b.visit(cx)?;
            // This pilot is acyclic. A back-edge requires simultaneous PHI
            // rebinding and a fresh dynamic choice epoch.
            if !s.visited.insert(cursor.block) {
                return Err(Stop::Unsupported);
            }
        }
        for _ in 0..16 {
            b.step(cx)?;
            let op = cursor.checked_opcode(p)?;
            let value = match op {
                LLVMRet => {
                    let result = s.get(cursor.operand(0, p)?, cx, p)?;
                    return Ok(Transition::Exit(Exit {
                        path: s.path,
                        result,
                        ub: s.ub,
                    }));
                }
                LLVMBr => {
                    let yes = cursor.successor(0, p)?;
                    if let Some(cond) = cursor.condition(p)? {
                        let no = cursor.successor(1, p)?;
                        let cond = s.get(cond, cx, p)?;
                        s.ub = cx.or(s.ub, cond.poison)?;
                        let mut other = s.clone();
                        let negative = cx.not(cond.bits)?;
                        other.path = cx.and(s.path, negative)?;
                        s.path = cx.and(s.path, cond.bits)?;
                        *cursor = yes;
                        return Ok(Transition::Fork(no, other));
                    }
                    *cursor = yes;
                    return Ok(Transition::Continue);
                }
                // On an acyclic path every selected operand dominates the
                // predecessor, so it cannot depend on this block's other PHIs.
                LLVMPHI => s.get(cursor.incoming(cx, b, p)?, cx, p)?,
                LLVMSelect => {
                    let cond = s.get(cursor.operand(0, p)?, cx, p)?;
                    let yes = s.get(cursor.operand(1, p)?, cx, p)?;
                    let no = s.get(cursor.operand(2, p)?, cx, p)?;
                    let mut v = Value::select(cx, cond.bits, yes, no)?;
                    v.poison = cx.or(cond.poison, v.poison)?;
                    v
                }
                LLVMFreeze => {
                    let input = cursor.operand(0, p)?;
                    let w = cursor.id().width(p)?;
                    let v = if input.undef(p) {
                        Value {
                            bits: cx.zero(w)?,
                            poison: cx.bool(true)?,
                        }
                    } else {
                        s.get(input, cx, p)?
                    };
                    if cx.as_const(v.poison)?.is_some_and(|x| x.is_zero()) {
                        v
                    } else {
                        let choice = self.choices.at(cursor.id(), w, cx)?;
                        Value {
                            bits: cx.select(v.poison, choice, v.bits)?,
                            poison: cx.bool(false)?,
                        }
                    }
                }
                _ => {
                    let lhs = s.get(cursor.operand(0, p)?, cx, p)?;
                    let rhs = s.get(cursor.operand(1, p)?, cx, p)?;
                    let (x, y) = (lhs.bits, rhs.bits);
                    let mut poison = cx.or(lhs.poison, rhs.poison)?;
                    let bits = match op {
                        LLVMAdd => cx.add(x, y)?,
                        LLVMXor => cx.xor(x, y)?,
                        LLVMICmp => cx.cmp(
                            match cursor.predicate(p)? {
                                LLVMIntEQ => CmpOpExt::Eq,
                                LLVMIntNE => CmpOpExt::Ne,
                                LLVMIntULT => CmpOpExt::Ult,
                                LLVMIntULE => CmpOpExt::Ule,
                                LLVMIntUGT => CmpOpExt::Ugt,
                                LLVMIntUGE => CmpOpExt::Uge,
                                LLVMIntSLT => CmpOpExt::Slt,
                                LLVMIntSLE => CmpOpExt::Sle,
                                LLVMIntSGT => CmpOpExt::Sgt,
                                LLVMIntSGE => CmpOpExt::Sge,
                            },
                            x,
                            y,
                        )?,
                        LLVMShl | LLVMLShr | LLVMAShr => {
                            let big = traps::shift(cx, y)?;
                            poison = cx.or(poison, big)?;
                            match op {
                                LLVMShl => cx.shl(x, y)?,
                                LLVMLShr => cx.lshr(x, y)?,
                                _ => cx.ashr(x, y)?,
                            }
                        }
                        LLVMUDiv | LLVMSDiv => {
                            // Even an unused divide executes. Poison in the
                            // divisor is immediate UB. For signed -1 a poison
                            // dividend could also be INT_MIN, matching Bitwright's
                            // transform encoder.
                            s.ub = cx.or(s.ub, rhs.poison)?;
                            if op == LLVMUDiv {
                                let zero = traps::udiv(cx, x, y)?;
                                s.ub = cx.or(s.ub, zero)?;
                                cx.udiv(x, y)?
                            } else {
                                let trap = traps::sdiv(cx, x, y)?;
                                let minus_one = cx.ones(cx.width(y)?)?;
                                let negated = cx.eq(y, minus_one)?;
                                let possible = cx.and(lhs.poison, negated)?;
                                s.ub = cx.or(s.ub, trap)?;
                                s.ub = cx.or(s.ub, possible)?;
                                cx.sdiv(x, y)?
                            }
                        }
                        _ => return Err(Stop::Unsupported),
                    };
                    Value { bits, poison }
                }
            };
            s.env.insert(cursor.id(), value);
            cursor.advance(p)?;
        }
        Ok(Transition::Yield)
    }
}

pub(super) struct Summary<'m> {
    result: Value,
    ub: Expr,
    pub choices: Choices<'m>,
}

pub(super) fn lower<'m>(
    function: &Function<'m>,
    inputs: &[Expr],
    cx: &mut Context,
    b: &mut Budget<'_>,
    profile: &mut Profile,
) -> Result<Summary<'m>, Stop> {
    let defined = cx.bool(false)?;
    let mut state = State {
        env: HashMap::new(),
        visited: HashSet::new(),
        path: cx.bool(true)?,
        ub: defined,
    };
    for ((id, _), bits) in function.params.iter().zip(inputs) {
        b.step(cx)?;
        state.env.insert(
            *id,
            Value {
                bits: *bits,
                poison: defined,
            },
        );
    }
    let mut visitor = Visitor {
        profile,
        choices: Choices::default(),
    };
    let mut paths = drive(&mut visitor, function.entry, state, cx, b)?;
    if !paths.open.is_empty() {
        return Err(Stop::Unresolved);
    }
    // Every fork above schedules both disjoint and complementary arms.
    // No pruning. A successful drive covers the full input/choice space.
    let mut out = paths.exits.pop().ok_or(Stop::Unresolved)?;
    for exit in paths.exits {
        b.step(cx)?;
        out.result = Value::select(cx, exit.path, exit.result, out.result)?;
        out.ub = cx.select(exit.path, exit.ub, out.ub)?;
    }
    Ok(Summary {
        result: out.result,
        ub: out.ub,
        choices: visitor.choices,
    })
}

pub(super) fn mismatch(
    source: &Summary<'_>,
    target: &Summary<'_>,
    cx: &mut Context,
    b: &mut Budget<'_>,
) -> Result<Expr, Stop> {
    b.step(cx)?;
    let changed = cx.ne(source.result.bits, target.result.bits)?;
    let bad_value = cx.or(target.result.poison, changed)?;
    let concrete = cx.not(source.result.poison)?;
    let bad_result = cx.and(concrete, bad_value)?;
    let target_bad = cx.or(target.ub, bad_result)?;
    let defined_execution = cx.not(source.ub)?;
    let bad = cx.and(defined_execution, target_bad)?;
    if source.choices.symbols.is_empty() {
        return Ok(bad);
    }

    // A counterexample fixes inputs and target choices, and must defeat
    // *every* source execution. Exhaust finite source choices within budget.
    let mut every = cx.bool(true)?;
    let mut map = Vec::new();
    for assignment in source.choices.assignments()? {
        b.step(cx)?;
        map.clear();
        for ((_, symbol, width), n) in source.choices.symbols.iter().zip(assignment) {
            map.push((*symbol, cx.constant_u64(*width, n)?));
        }
        let fixed = cx.substitute(&[bad], &map)?[0];
        every = cx.and(every, fixed)?;
    }
    Ok(every)
}
