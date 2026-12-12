//! Witness replay using Rust bytes. Each definition is evaluated exactly once
//! in program order. No expression handles, assumptions or symbolic memory.
use super::{Access, Destination, End, Graph, Id, Inst, Observation};
use crate::{Model, Stop};
use bitwright::{SymbolKey, Width};
use std::collections::BTreeMap;

#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Input {
    pub x: u8,
    pub d: u8,
    pub count: u16,
    pub choices: BTreeMap<u64, u8>,
}

impl TryFrom<Model> for Input {
    type Error = Stop;
    fn try_from(model: Model) -> Result<Self, Stop> {
        let mut i = Self::default();
        for (k, v) in model {
            let n = v.to_u64().ok_or(Stop::BadWitness)?;
            match (k, v.width()) {
                (SymbolKey::U64(0), Width::W8) => i.x = n as u8,
                (SymbolKey::U64(1), Width::W8) => i.d = n as u8,
                (SymbolKey::U64(2), Width::W16) => i.count = n as u16,
                (SymbolKey::U64(k), Width::W8) if (1..=256).contains(&(k >> 32)) => {
                    i.choices.insert(k, n as u8);
                }
                _ => return Err(Stop::BadWitness),
            }
        }
        Ok(i)
    }
}

pub(super) enum Charge {
    Visit,
    Step,
    Memory,
}

type Output = Observation<u8, Option<u8>>;
pub fn interpret(ir: Graph<'_>, i: &Input, visits: u32) -> Result<Output, Stop> {
    replay(ir, i, visits, |_| Ok(()))
}

pub(super) fn replay(
    ir: Graph<'_>,
    i: &Input,
    visits: u32,
    mut charge: impl FnMut(Charge) -> Result<(), Stop>,
) -> Result<Output, Stop> {
    let mut args = [Some(i.x), Some(i.d), Some(0)];
    let mut cells = [i.x, i.d];
    let mut accesses = vec![];
    let mut choices = vec![];
    let mut epochs = [0u32; 256];
    let mut dest = 0;
    for _ in 0..visits {
        charge(Charge::Visit)?;
        let Some(block) = ir.block(dest) else {
            return Ok(Output {
                destination: Destination::Cut(dest),
                live: Some(args),
                cells,
                accesses,
                open_choices: choices,
            });
        };
        let mut values = args.to_vec();
        let mut stores = vec![];
        for op in &block.code {
            charge(Charge::Step)?;
            use Inst::*;
            let get = |id: Id| -> Result<Option<u8>, Stop> {
                if stores.contains(&(id as usize)) {
                    return Err(Stop::MissingDefinition);
                }
                values
                    .get(id as usize)
                    .copied()
                    .ok_or(Stop::MissingDefinition)
            };
            let pair = |a, b| -> Result<_, Stop> { Ok(get(a)?.zip(get(b)?)) };
            let v = match *op {
                Const(k) => Some(k),
                Add(a, b) => pair(a, b)?.map(|(x, y)| x.wrapping_add(y)),
                And(a, b) => pair(a, b)?.map(|(x, y)| x & y),
                Xor(a, b) => pair(a, b)?.map(|(x, y)| x ^ y),
                Less(a, b) => pair(a, b)?.map(|(x, y)| u8::from(x < y)),
                PartialDiv(a, b) => pair(a, b)?.and_then(|(x, y)| x.checked_div(y)),
                Div(a, b) => pair(a, b)?.map(|(x, y)| x.checked_div(y).unwrap_or(255)),
                Shift(x) => get(x)?.map(|n| n.checked_shl(i.count.into()).unwrap_or(0)),
                TruncatedShift(x) => {
                    get(x)?.map(|n| n.checked_shl((i.count as u8).into()).unwrap_or(0))
                }
                Select {
                    cond,
                    yes,
                    no,
                    strict,
                } => {
                    let (p, t, f) = (get(cond)?, get(yes)?, get(no)?);
                    if strict && (t.is_none() || f.is_none()) {
                        None
                    } else {
                        p.and_then(|b| if b != 0 { t } else { f })
                    }
                }
                Choice(site) => {
                    let epoch = &mut epochs[site as usize];
                    let key = ((u64::from(site) + 1) << 32) + u64::from(*epoch);
                    *epoch += 1;
                    choices.push(key);
                    Some(i.choices.get(&key).copied().unwrap_or(0))
                }
                Load(a) => {
                    charge(Charge::Memory)?;
                    let address = get(a)?.ok_or(Stop::Unsupported)? & 1;
                    let val = cells[usize::from(address)];
                    accesses.push(Access::Read(address, val));
                    Some(val)
                }
                Store(a, x) => {
                    charge(Charge::Memory)?;
                    let address = get(a)?.ok_or(Stop::Unsupported)? & 1;
                    let val = get(x)?.ok_or(Stop::Unsupported)?;
                    cells[usize::from(address)] = val;
                    accesses.push(Access::Write(address, val));
                    stores.push(values.len());
                    None
                }
                Call => return Err(Stop::Unsupported),
            };
            values.push(v);
        }
        let get = |id: Id| {
            if stores.contains(&(id as usize)) {
                Err(Stop::MissingDefinition)
            } else {
                values
                    .get(id as usize)
                    .copied()
                    .ok_or(Stop::MissingDefinition)
            }
        };
        let bind = |[x, y, z]: [Id; 3]| -> Result<_, Stop> { Ok([get(x)?, get(y)?, get(z)?]) };
        let exit = |destination, live| Output {
            destination,
            live,
            cells,
            accesses: accesses.clone(),
            open_choices: vec![],
        };
        let edge = match block.end {
            End::Jump(e) => e,
            End::If(c, t, f) => match get(c)? {
                Some(0) => f,
                Some(_) => t,
                None => return Ok(exit(Destination::InvalidBranch, None)),
            },
            End::Return(id, ids) => return Ok(exit(Destination::Return(id), Some(bind(ids)?))),
            End::Fault(kind) => return Ok(exit(Destination::Fault(kind), None)),
        };
        args = bind(edge.1)?;
        dest = edge.0;
    }
    Err(Stop::Visits)
}
