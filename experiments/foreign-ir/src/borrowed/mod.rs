//! Independent byte SSA host. Definitions are block-local array indices.
//! Each block binds three parameters simultaneously, then defines values
//! numbered from 3. The common driver sees none of these conventions.
mod compare;
mod concrete;
mod execute;
pub mod fixtures;

use crate::Limits;
use bitwright::{
    translate::{Lowering, Semantics},
    Context, Expr, Width,
};
pub use compare::{compare, Decision, Report, Strategy};
pub use concrete::{interpret, Input};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Handwritten,
    Eager,
    Lazy,
}

pub type Id = u8;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge(pub usize, pub [Id; 3]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Jump(Edge),
    If(Id, Edge, Edge),
    Return(u8, [Id; 3]),
    Fault(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inst {
    Const(u8),
    Add(Id, Id),
    And(Id, Id),
    Xor(Id, Id),
    Less(Id, Id),
    Div(Id, Id),
    PartialDiv(Id, Id),
    Shift(Id),
    TruncatedShift(Id),
    Select {
        cond: Id,
        yes: Id,
        no: Id,
        strict: bool,
    },
    Choice(u8),
    Load(Id),
    Store(Id, Id),
    Call,
}

impl Inst {
    fn inputs(self) -> impl Iterator<Item = Id> {
        use Inst::*;
        match self {
            Const(_) | Choice(_) | Call => [None; 3],
            Shift(x) | TruncatedShift(x) | Load(x) => [Some(x), None, None],
            Add(x, y)
            | And(x, y)
            | Xor(x, y)
            | Less(x, y)
            | Div(x, y)
            | PartialDiv(x, y)
            | Store(x, y) => [Some(x), Some(y), None],
            Select { cond, yes, no, .. } => [Some(cond), Some(yes), Some(no)],
        }
        .into_iter()
        .flatten()
    }
}

// Only matching total operations use the generic translation. Never let
// Lowering invent a free input for a missing internal definition.
struct Pure(Id, Inst);
impl Semantics for Pure {
    type Value = Id;
    fn result(&self) -> Option<Id> {
        Some(self.0)
    }
    fn lower(&self, lw: &mut Lowering<'_, Id>) -> Result<Expr, bitwright::Error> {
        use Inst::*;
        let get = |id| {
            lw.get(id)
                .ok_or_else(|| bitwright::Error::Unsupported("undefined SSA operand".into()))
        };
        let op = self.1;
        if let Const(n) = op {
            return lw.context().constant_u64(Width::W8, n.into());
        }
        let (a, b) = match op {
            Add(a, b) | Xor(a, b) | And(a, b) | Less(a, b) | Div(a, b) => (get(a)?, get(b)?),
            _ => return Err(bitwright::Error::Unsupported("host operation".into())),
        };
        let cx = lw.context();
        match op {
            Add(..) => cx.add(a, b),
            Xor(..) => cx.xor(a, b),
            And(..) => cx.and(a, b),
            Less(..) => {
                let p = cx.ult(a, b)?;
                cx.zext(p, Width::W8)
            }
            Div(..) => cx.udiv(a, b),
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Block {
    pub code: Vec<Inst>,
    pub end: End,
}

/// Discovery can only append block prefix.len(). The prefix stays borrowed
/// and immutable while a frontier exists. All other absent edges remain open.
#[derive(Clone, Copy)]
pub struct Graph<'a> {
    pub prefix: &'a [Block],
    pub discovered: Option<&'a Block>,
}
impl Graph<'_> {
    fn block(&self, id: usize) -> Option<&Block> {
        if id == self.prefix.len() {
            self.discovered
        } else {
            self.prefix.get(id)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Destination {
    Return(u8),
    Fault(u8),
    InvalidBranch,
    Cut(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Access<T> {
    Read(T, T),
    Write(T, T),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Observation<T, V> {
    pub destination: Destination,
    pub live: Option<[V; 3]>,
    pub cells: [T; 2],
    pub accesses: Vec<Access<T>>,
    pub open_choices: Vec<u64>,
}

pub fn limits() -> Limits {
    Limits {
        steps: 8192,
        expressions: 8192,
        circuit_nodes: 32768,
        ..Limits::default()
    }
}

/// Optional timing probes. Leave disabled for the latency and allocation runs.
/// Memory and scalar durations are nested within execution.
#[derive(Default, Debug)]
pub struct Timings {
    pub enabled: bool,
    pub execution: Duration,
    pub scalar: Duration,
    pub lookup: Duration,
    pub memory: Duration,
    pub observations: Duration,
    pub proof: Duration,
    pub replay: Duration,
    pub lookups: usize,
    pub lowered: usize,
}

impl Timings {
    fn start(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }
    fn elapsed(t: Option<Instant>) -> Duration {
        t.map(|x| x.elapsed()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests;
