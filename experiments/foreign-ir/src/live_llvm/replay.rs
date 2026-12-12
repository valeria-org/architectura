//! Concrete replay on one path. No symbolic operations, no expression
//! evaluation, no shared arithmetic with the symbolic interpreter.

use super::{native::Id, Choices, Function, Profile};
use crate::{Budget, Stop};
use bitwright::{transform::Mismatch, Context};
use llvm_sys::{LLVMIntPredicate::*, LLVMOpcode::*};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(super) enum ResultValue {
    Ub,
    Return(Option<u64>), // None is poison
}

impl ResultValue {
    pub fn mismatch(self, source: Self) -> Option<Mismatch> {
        use ResultValue::*;
        match (source, self) {
            (Ub, _) => None,
            (_, Ub) => Some(Mismatch::TargetUb),
            (Return(None), _) => None,
            (_, Return(None)) => Some(Mismatch::TargetPoison),
            (Return(x), Return(y)) => (x != y).then_some(Mismatch::Value),
        }
    }
}

fn lookup<'m>(
    values: &HashMap<Id<'m>, Option<u64>>,
    id: Id<'m>,
    p: &mut Profile,
) -> Result<Option<u64>, Stop> {
    match values.get(&id) {
        Some(v) => Ok(*v),
        None => Ok(id.literal(p)?.1),
    }
}

pub(super) struct Interpreter<'a, 'c> {
    pub inputs: &'a [u64],
    pub cx: &'a Context,
    pub b: &'a mut Budget<'c>,
    pub profile: &'a mut Profile,
}

impl Interpreter<'_, '_> {
    pub fn run<'m>(
        &mut self,
        f: &Function<'m>,
        choices: &Choices<'m>,
        assignment: &[u64],
    ) -> Result<ResultValue, Stop> {
        let p = &mut *self.profile;
        let mut env = HashMap::new();
        for ((id, _), n) in f.params.iter().zip(self.inputs) {
            self.b.step(self.cx)?;
            env.insert(*id, Some(*n));
        }
        let mut i = f.entry;
        loop {
            self.b.step(self.cx)?;
            if i.first {
                self.b.visit(self.cx)?;
            }
            let code = i.checked_opcode(p)?;
            let value = match code {
                LLVMRet => return Ok(ResultValue::Return(lookup(&env, i.operand(0, p)?, p)?)),
                LLVMBr => {
                    let edge = match i.condition(p)? {
                        None => 0,
                        Some(id) => match lookup(&env, id, p)? {
                            Some(bit) => u32::from(bit == 0),
                            None => return Ok(ResultValue::Ub),
                        },
                    };
                    i = i.successor(edge, p)?;
                    continue;
                }
                LLVMPHI => lookup(&env, i.incoming(self.cx, self.b, p)?, p)?,
                LLVMSelect => match lookup(&env, i.operand(0, p)?, p)? {
                    Some(bit) => lookup(&env, i.operand(if bit == 0 { 2 } else { 1 }, p)?, p)?,
                    None => None,
                },
                LLVMFreeze => {
                    let input = i.operand(0, p)?;
                    let v = if input.undef(p) {
                        None
                    } else {
                        lookup(&env, input, p)?
                    };
                    match v {
                        Some(n) => Some(n),
                        None => {
                            let index = choices
                                .symbols
                                .iter()
                                .position(|(id, _, _)| *id == i.id())
                                .ok_or(Stop::BadWitness)?;
                            Some(*assignment.get(index).ok_or(Stop::BadWitness)?)
                        }
                    }
                }
                _ => {
                    let left = i.operand(0, p)?;
                    let w = left.width(p)?.bits();
                    let mask = u64::MAX >> (64 - w);
                    let signed = |n: u64| ((n << (64 - w)) as i64) >> (64 - w);
                    let a = lookup(&env, left, p)?;
                    let b = lookup(&env, i.operand(1, p)?, p)?;
                    let division = matches!(code, LLVMUDiv | LLVMSDiv);
                    let overflow = code == LLVMSDiv
                        && b == Some(mask)
                        && (a.is_none() || a == Some(1 << (w - 1)));
                    if (division && matches!(b, None | Some(0))) || overflow {
                        return Ok(ResultValue::Ub);
                    }
                    match (a, b) {
                        (Some(x), Some(y)) => match code {
                            LLVMAdd => Some(x.wrapping_add(y) & mask),
                            LLVMXor => Some(x ^ y),
                            LLVMUDiv => Some(x / y),
                            LLVMSDiv => Some((signed(x) / signed(y)) as u64 & mask),
                            LLVMShl | LLVMLShr | LLVMAShr if y >= u64::from(w) => None,
                            LLVMShl => Some((x << y) & mask),
                            LLVMLShr => Some(x >> y),
                            LLVMAShr => Some((signed(x) >> y) as u64 & mask),
                            LLVMICmp => Some(u64::from(match i.predicate(p)? {
                                LLVMIntEQ => x == y,
                                LLVMIntNE => x != y,
                                LLVMIntULT => x < y,
                                LLVMIntULE => x <= y,
                                LLVMIntUGT => x > y,
                                LLVMIntUGE => x >= y,
                                LLVMIntSLT => signed(x) < signed(y),
                                LLVMIntSLE => signed(x) <= signed(y),
                                LLVMIntSGT => signed(x) > signed(y),
                                LLVMIntSGE => signed(x) >= signed(y),
                            })),
                            _ => return Err(Stop::Unsupported),
                        },
                        _ => None,
                    }
                }
            };
            env.insert(i.id(), value);
            i.advance(p)?;
        }
    }
}
