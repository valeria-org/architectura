//! Consume typed raw instructions in place. The caller supplies initialized
//! register bytes and a flat, non-faulting, little-endian RAM version. Calls
//! end a batch at the callee. There is no implicit summary of the callee.
use crate::{
    driver::{self, Frontend, Step, Transition},
    Budget, Stop,
};
use architectura::pcode::{InstructionBatch, Language, Opcode, PcodeOp, Space, Varnode};
use bitwright::{
    memory::{Endian, Memory, Version},
    Assumptions, BitVec, Context, Expr, Width,
};
use std::collections::BTreeMap;

fn width(v: Varnode) -> Result<Width, Stop> {
    if !(1..=8).contains(&v.size_bytes)
        || v.offset.checked_add(u64::from(v.size_bytes - 1)).is_none() && v.space != Space::Const
    {
        return Err(Stop::Unsupported);
    }
    Width::new(u16::from(v.size_bytes) * 8).map_err(|_| Stop::Unsupported)
}

#[derive(Clone, Default)]
pub struct Bytes(BTreeMap<u64, Expr>);

impl Bytes {
    pub fn write(&mut self, cx: &mut Context, offset: u64, value: Expr) -> Result<(), Stop> {
        let bits = cx.width(value)?.bits();
        if bits > 64
            || !bits.is_multiple_of(8)
            || offset.checked_add(u64::from(bits / 8 - 1)).is_none()
        {
            return Err(Stop::Unsupported);
        }
        for i in 0..bits / 8 {
            self.0
                .insert(offset + u64::from(i), cx.extract(value, 8 * i, Width::W8)?);
        }
        Ok(())
    }

    pub fn read(&self, cx: &mut Context, offset: u64, size: u8) -> Result<Expr, Stop> {
        let mut result = None;
        if size > 8 {
            return Err(Stop::Unsupported);
        }
        for i in (0..size).rev() {
            let key = offset.checked_add(u64::from(i)).ok_or(Stop::Unsupported)?;
            let byte = *self.0.get(&key).ok_or(Stop::MissingDefinition)?;
            result = Some(match result {
                None => byte,
                Some(hi) => cx.concat(hi, byte)?,
            });
        }
        let value = result.ok_or(Stop::Unsupported)?;
        cx.width(value)?;
        Ok(value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    Fallthrough,
    Jump,
    Call,
    Return,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Load(Expr, Expr),
    Store(Expr, Expr),
}

pub struct Exit {
    pub guard: Expr,
    pub next: Expr,
    pub transfer: Transfer,
    pub registers: Bytes,
    pub memory: Version,
    pub accesses: Vec<Access>,
}

#[derive(Clone, Copy)]
enum Cursor {
    Op(usize),
    Exit(Transfer, Expr),
}

#[derive(Clone)]
struct State {
    guard: Expr,
    facts: Assumptions,
    registers: Bytes,
    unique: Bytes,
    memory: Version,
    accesses: Vec<Access>,
}

impl State {
    fn read(&self, cx: &mut Context, v: Varnode) -> Result<Expr, Stop> {
        let w = width(v)?;
        match v.space {
            Space::Const => Ok(cx.constant(&BitVec::wrapping_from_u64(w, v.offset))?),
            Space::Unique => self.unique.read(cx, v.offset, v.size_bytes),
            Space::Register => self.registers.read(cx, v.offset, v.size_bytes),
            Space::Ram => Err(Stop::Unsupported),
        }
    }

    fn write(&mut self, cx: &mut Context, v: Varnode, e: Expr) -> Result<(), Stop> {
        if width(v)? != cx.width(e)? {
            return Err(Stop::Unsupported);
        }
        let dst = match v.space {
            // The pinned AArch64 PC occupies register bytes 0..8. Only a
            // transfer or fallthrough may update it in this profile.
            Space::Register if v.offset >= 8 => &mut self.registers,
            Space::Unique => &mut self.unique,
            _ => return Err(Stop::Unsupported),
        };
        dst.write(cx, v.offset, e)
    }

    fn restrict(&mut self, cx: &mut Context, pred: Expr) -> Result<(), Stop> {
        self.guard = cx.and(self.guard, pred)?;
        self.facts.assume_true(cx, pred)?;
        Ok(())
    }
}

struct Reader<'a> {
    batch: &'a InstructionBatch,
    ram: &'a mut Memory,
}

fn shift_count(cx: &mut Context, e: Expr, w: Width) -> Result<Expr, Stop> {
    let original = cx.width(e)?;
    Ok(match original.cmp(&w) {
        std::cmp::Ordering::Less => cx.zext(e, w)?,
        std::cmp::Ordering::Equal => e,
        std::cmp::Ordering::Greater => {
            let limit = cx.constant_u64(original, w.bits().into())?;
            let in_range = cx.ult(e, limit)?;
            let small = cx.trunc(e, w)?;
            let max = cx.constant_u64(w, w.bits().into())?;
            cx.select(in_range, small, max)?
        }
    })
}

fn scalar(cx: &mut Context, s: &State, op: &PcodeOp, output: Varnode) -> Result<Expr, Stop> {
    use Opcode::*;
    let w = width(output)?;
    match *op.inputs.as_slice() {
        [v] => {
            let a = s.read(cx, v)?;
            Ok(match op.opcode {
                Copy => a,
                IntZext if w > cx.width(a)? => cx.zext(a, w)?,
                IntSext if w > cx.width(a)? => cx.sext(a, w)?,
                Int2comp => cx.neg(a)?,
                IntNegate => cx.not(a)?,
                BoolNegate if v.size_bytes == 1 && w == Width::W8 => {
                    // Ghidra 12.0.4 toggles the low bit, including for
                    // noncanonical bytes received from an external reader.
                    let one = cx.one(w)?;
                    cx.xor(a, one)?
                }
                _ => return Err(Stop::Unsupported),
            })
        }
        [x, y] => {
            let a = s.read(cx, x)?;
            let b = s.read(cx, y)?;
            if matches!(op.opcode, Subpiece) {
                if y.space != Space::Const
                    || y.offset > 8
                    || y.offset + u64::from(output.size_bytes) > u64::from(x.size_bytes)
                {
                    return Err(Stop::Unsupported);
                }
                return Ok(cx.extract(a, 8 * y.offset as u16, w)?);
            }
            if matches!(op.opcode, IntLeft | IntRight | IntSright) {
                let count = shift_count(cx, b, cx.width(a)?)?;
                return Ok(match op.opcode {
                    IntLeft => cx.shl(a, count)?,
                    IntRight => cx.lshr(a, count)?,
                    _ => cx.ashr(a, count)?,
                });
            }
            if x.size_bytes != y.size_bytes {
                return Err(Stop::Unsupported);
            }
            let value = match op.opcode {
                IntAdd => cx.add(a, b)?,
                IntSub => cx.sub(a, b)?,
                IntMult => cx.mul(a, b)?,
                IntAnd => cx.and(a, b)?,
                IntOr => cx.or(a, b)?,
                IntXor => cx.xor(a, b)?,
                IntEqual => cx.eq(a, b)?,
                IntNotequal => cx.ne(a, b)?,
                IntLess => cx.ult(a, b)?,
                IntLessequal => cx.ule(a, b)?,
                IntSless => cx.slt(a, b)?,
                IntSlessequal => cx.sle(a, b)?,
                _ => return Err(Stop::Unsupported),
            };
            if cx.width(value)? == Width::W1 {
                Ok(cx.zext(value, Width::W8)?)
            } else {
                Ok(value)
            }
        }
        _ => Err(Stop::Unsupported),
    }
}

impl Reader<'_> {
    fn target(&self, cx: &mut Context, pc: usize, v: Varnode) -> Result<Cursor, Stop> {
        match (v.space, v.size_bytes) {
            (Space::Ram, 8) => Ok(Cursor::Exit(
                Transfer::Jump,
                cx.constant_u64(Width::W64, v.offset)?,
            )),
            (Space::Const, 4) if v.offset <= u64::from(u32::MAX) => {
                let dst = pc
                    .checked_add_signed(v.offset as i32 as isize)
                    .ok_or(Stop::Unsupported)?;
                if dst > self.batch.ops.len() {
                    return Err(Stop::Unsupported);
                }
                Ok(Cursor::Op(dst))
            }
            _ => Err(Stop::Unsupported),
        }
    }

    fn access(
        &mut self,
        cx: &mut Context,
        s: &mut State,
        op: &PcodeOp,
        b: &mut Budget<'_>,
    ) -> Result<(), Stop> {
        let [space, addr, rest @ ..] = op.inputs.as_slice() else {
            return Err(Stop::Unsupported);
        };
        let ram = Language::AARCH64_LE.ram_space_id;
        if *space != Varnode::new(Space::Const, ram.into(), 4) || addr.size_bytes != 8 {
            return Err(Stop::Unsupported);
        }
        let a = s.read(cx, *addr)?;
        b.memory(cx)?;
        match (op.opcode, op.output, rest) {
            (Opcode::Load, Some(dst), []) => {
                width(dst)?;
                let v =
                    self.ram
                        .load_endian(cx, s.memory, a, dst.size_bytes.into(), Endian::Little)?;
                s.write(cx, dst, v)?;
                s.accesses.push(Access::Load(a, v));
            }
            (Opcode::Store, None, &[src]) => {
                let v = s.read(cx, src)?;
                s.memory = self.ram.store_endian(cx, s.memory, a, v, Endian::Little)?;
                s.accesses.push(Access::Store(a, v));
            }
            _ => return Err(Stop::Unsupported),
        }
        Ok(())
    }
}

impl Frontend for Reader<'_> {
    type State = State;
    type Cursor = Cursor;
    type Exit = Exit;
    fn advance(
        &mut self,
        c: &mut Cursor,
        s: &mut State,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Step<Self> {
        use Opcode::*;
        if s.facts.is_infeasible() {
            return Ok(Transition::Pruned);
        }
        b.visit(cx)?;
        for _ in 0..8 {
            b.step(cx)?;
            let pc = match *c {
                Cursor::Op(i) => i,
                Cursor::Exit(transfer, next) => {
                    s.registers.write(cx, 0, next)?;
                    return Ok(Transition::Exit(Exit {
                        guard: s.guard,
                        next,
                        transfer,
                        registers: std::mem::take(&mut s.registers),
                        memory: s.memory,
                        accesses: std::mem::take(&mut s.accesses),
                    }));
                }
            };
            if pc == self.batch.ops.len() {
                let next = self.batch.address.wrapping_add(self.batch.length.into());
                *c = Cursor::Exit(Transfer::Fallthrough, cx.constant_u64(Width::W64, next)?);
                continue;
            }
            let op = self.batch.ops.get(pc).ok_or(Stop::Unsupported)?;
            *c = Cursor::Op(pc + 1);
            match (op.opcode, op.output, op.inputs.as_slice()) {
                (Load | Store, _, _) => self.access(cx, s, op, b)?,
                (Branch, None, &[v]) => {
                    *c = self.target(cx, pc, v)?;
                    return Ok(Transition::Continue);
                }
                (Cbranch, None, &[v, cond]) if cond.size_bytes == 1 => {
                    let taken = self.target(cx, pc, v)?;
                    let pred = s.read(cx, cond)?;
                    let zero = cx.zero(Width::W8)?;
                    let test = cx.ne(pred, zero)?;
                    let mut other = s.clone();
                    other.restrict(cx, test)?;
                    let no = cx.not(test)?;
                    s.restrict(cx, no)?;
                    return Ok(Transition::Fork(taken, other));
                }
                (Call, None, &[v]) if v.space == Space::Ram && v.size_bytes == 8 => {
                    *c = Cursor::Exit(Transfer::Call, cx.constant_u64(Width::W64, v.offset)?);
                }
                (Branchind | Callind | Return, None, &[v]) if v.size_bytes == 8 => {
                    let kind = match op.opcode {
                        Callind => Transfer::Call,
                        Return => Transfer::Return,
                        _ => Transfer::Jump,
                    };
                    *c = Cursor::Exit(kind, s.read(cx, v)?);
                }
                (_, Some(out), _) => {
                    let value = scalar(cx, s, op, out)?;
                    s.write(cx, out, value)?;
                }
                _ => return Err(Stop::Unsupported),
            }
        }
        Ok(Transition::Yield)
    }
}

/// No P-Code transport or parser is involved. Each invocation gets fresh
/// unique storage. Registers and RAM versions may flow into the next batch.
/// The caller resolves the next address under the exit guard. The selected
/// batch address supplies the PC on entry and every exit stores its next PC.
pub fn execute(
    batch: &InstructionBatch,
    mut registers: Bytes,
    ram: &mut Memory,
    version: Version,
    cx: &mut Context,
    b: &mut Budget<'_>,
) -> Result<Vec<Exit>, Stop> {
    b.poll(cx)?;
    if batch.length != 4
        || !batch.address.is_multiple_of(4)
        || ram.addr_width() != Width::W64
        || ram.cell_width() != Width::W8
    {
        return Err(Stop::Unsupported);
    }
    let pc = cx.constant_u64(Width::W64, batch.address)?;
    registers.write(cx, 0, pc).inspect_err(|_| {
        let _ = b.poll(cx);
    })?;
    b.poll(cx)?;
    let state = State {
        guard: cx.bool(true)?,
        facts: Assumptions::new(),
        registers,
        unique: Bytes::default(),
        memory: version,
        accesses: vec![],
    };
    let paths = driver::drive(&mut Reader { batch, ram }, Cursor::Op(0), state, cx, b)?;
    if !paths.open.is_empty() || paths.exits.is_empty() {
        return Err(Stop::Unresolved);
    }
    Ok(paths.exits)
}
