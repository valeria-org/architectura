use super::*;
use crate::{
    driver::{self, Frontend, Transition},
    partial_div, total_shl, Budget, Stop, Value,
};
use bitwright::{
    memory::{Memory, Version},
    translate::Lowered,
    Assumptions, SymbolKey,
};

#[derive(Clone)]
struct Path {
    guard: Expr,
    facts: Assumptions,
    args: [Value; 3],
    version: Version,
    trace: Vec<Access<Expr>>,
    choices: Vec<u64>,
    // Indexed by the byte-sized choice site. History remains in encounter
    // order for cut observations, without scanning it at every new choice.
    epochs: Vec<u32>,
}

impl Path {
    fn restrict(&mut self, cx: &mut Context, cond: Expr) -> Result<(), Stop> {
        self.guard = cx.and(self.guard, cond)?;
        self.facts.assume_true(cx, cond)?;
        Ok(())
    }
}

pub(super) struct Cursor {
    predecessor: Option<usize>,
    block: usize,
    pc: usize,
    checked: bool,
    failed: bool,
}

impl Cursor {
    fn enter(predecessor: Option<usize>, block: usize) -> Self {
        Self {
            predecessor,
            block,
            pc: 0,
            checked: false,
            failed: false,
        }
    }
}

// One cache per dynamic visit. Local identities never outlive a binding,
// version snapshot, or graph revision. Reads and choices bind at their site.
#[derive(Default)]
struct Frame {
    values: Lowered<Id>,
    invalid: Vec<Option<Expr>>,
}

pub(super) struct State {
    path: Path,
    frame: Frame,
}

impl State {
    fn new(path: Path) -> Self {
        Self {
            path,
            frame: Frame::default(),
        }
    }
}

struct Eval<'a, 'b> {
    code: &'a [Inst],
    frame: &'a mut Frame,
    cx: &'a mut Context,
    count: Expr,
    b: &'a mut Budget<'b>,
    times: &'a mut Timings,
}

impl Eval<'_, '_> {
    fn bind(&mut self, id: Id, val: Value) -> Result<(), Stop> {
        let mut lw = std::mem::take(&mut self.frame.values).attach(self.cx);
        lw.define(id, val.bits())?;
        self.frame.values = lw.detach();
        self.frame.invalid[id as usize] = val.invalid();
        Ok(())
    }

    fn get(&mut self, id: Id) -> Result<Value, Stop> {
        self.times.lookups += 1;
        let start = self.times.start();
        let cached = self.frame.values.get(id);
        self.times.lookup += Timings::elapsed(start);
        if let Some(bits) = cached {
            return guarded(self.cx, bits, self.frame.invalid[id as usize]);
        }
        let inst = *self
            .code
            .get((id as usize).wrapping_sub(3))
            .ok_or(Stop::MissingDefinition)?;
        self.b.step(self.cx)?;
        // Operand edges point strictly backwards (validated during the scan).
        // Each block has at most 253 definitions, including constants.
        let before = self.b.work.steps;
        let mut invalid = None;
        for input in inst.inputs() {
            if input >= id {
                return Err(Stop::MissingDefinition);
            }
            if let Some(bad) = self.get(input)?.invalid() {
                invalid = Some(if let Some(prev) = invalid {
                    self.cx.or(prev, bad)?
                } else {
                    bad
                });
            }
        }
        let start = self.times.start();
        // Demand can descend through a long def-use chain. Poll on
        // the way back up before constructing each dependent expression.
        if self.b.work.steps != before {
            self.b.poll(self.cx)?;
        }
        self.times.lowered += 1;
        let mut lw = std::mem::take(&mut self.frame.values).attach(self.cx);
        let lookup = |id| lw.get(id).ok_or(Stop::MissingDefinition);
        use Inst::*;
        let bits = match inst {
            Shift(x) | TruncatedShift(x) => {
                let x = lookup(x)?;
                let cx = lw.context();
                if matches!(inst, Shift(_)) {
                    total_shl(cx, x, self.count)?
                } else {
                    let n = cx.trunc(self.count, Width::W8)?;
                    cx.shl(x, n)?
                }
            }
            PartialDiv(x, y) => {
                let (x, y) = (lookup(x)?, lookup(y)?);
                let cx = lw.context();
                let v = partial_div(cx, x, y)?;
                let bad = v.invalid().ok_or(Stop::Backend)?;
                invalid = Some(if let Some(old) = invalid {
                    cx.or(old, bad)?
                } else {
                    bad
                });
                v.bits()
            }
            Select {
                cond,
                yes,
                no,
                strict,
            } => {
                let (c, t, f) = (lookup(cond)?, lookup(yes)?, lookup(no)?);
                let cx = lw.context();
                let zero = cx.zero(Width::W8)?;
                let test = cx.ne(c, zero)?;
                if !strict {
                    let clear = cx.bool(false)?;
                    let bad = |id: Id| self.frame.invalid[id as usize].unwrap_or(clear);
                    let selected = cx.select(test, bad(yes), bad(no))?;
                    invalid = Some(cx.or(bad(cond), selected)?);
                }
                cx.select(test, t, f)?
            }
            Choice(_) | Load(_) | Store(..) | Call => return Err(Stop::MissingDefinition),
            _ => Pure(id, inst).lower(&mut lw)?,
        };
        lw.define(id, bits)?;
        self.frame.values = lw.detach();
        self.frame.invalid[id as usize] = invalid;
        self.times.scalar += Timings::elapsed(start);
        guarded(self.cx, bits, invalid)
    }

    fn args(&mut self, [a, b, c]: [Id; 3]) -> Result<[Value; 3], Stop> {
        Ok([self.get(a)?, self.get(b)?, self.get(c)?])
    }

    fn total(&mut self, id: Id) -> Result<Expr, Stop> {
        let v = self.get(id)?;
        if let Some(bad) = v.invalid()
            && !self.cx.as_const(bad)?.is_some_and(|flag| flag.is_zero())
        {
            return Err(Stop::Unsupported);
        }
        Ok(v.bits())
    }

    fn validate_operand(&self, id: Id, before: usize) -> Result<(), Stop> {
        if id >= 3 {
            let index = usize::from(id) - 3;
            if index >= before || matches!(self.code[index], Inst::Store(..)) {
                return Err(Stop::MissingDefinition);
            }
        }
        Ok(())
    }

    fn scan(
        &mut self,
        pc: usize,
        path: &mut Path,
        memory: &mut Memory,
        lazy: bool,
    ) -> Result<(), Stop> {
        use Inst::*;
        let id = (pc + 3) as Id;
        let inst = self.code[pc];
        self.b.step(self.cx)?;
        for arg in inst.inputs() {
            self.validate_operand(arg, pc)?;
        }
        match inst {
            Call => return Err(Stop::Unsupported),
            Choice(site) => {
                let slot = usize::from(site);
                if path.epochs.len() <= slot {
                    path.epochs.resize(slot + 1, 0);
                }
                let epoch = &mut path.epochs[slot];
                let key = ((u64::from(site) + 1) << 32) | u64::from(*epoch);
                *epoch = epoch.checked_add(1).ok_or(Stop::Visits)?;
                path.choices.push(key);
                let bits = self.cx.symbol(SymbolKey::U64(key), Width::W8)?;
                self.bind(id, Value::total(bits))?;
            }
            Store(addr, _) | Load(addr) => {
                let a = self.total(addr)?;
                let store = if let Store(_, v) = inst {
                    Some(self.total(v)?)
                } else {
                    None
                };
                self.b.memory(self.cx)?;
                let start = self.times.start();
                // This host defines a two-cell address space.
                let one = self.cx.one(Width::W8)?;
                let a = self.cx.and(a, one)?;
                if let Some(v) = store {
                    path.version = memory.store(self.cx, path.version, a, v)?;
                    path.trace.push(Access::Write(a, v));
                } else {
                    let v = memory.load(self.cx, path.version, a, 1)?;
                    self.bind(id, Value::total(v))?;
                    path.trace.push(Access::Read(a, v));
                }
                self.times.memory += Timings::elapsed(start);
            }
            _ if !lazy => {
                self.get(id)?;
            }
            _ => {}
        }
        Ok(())
    }
}

fn guarded(cx: &Context, bits: Expr, bad: Option<Expr>) -> Result<Value, Stop> {
    Ok(match bad {
        Some(g) => Value::partial(cx, bits, g)?,
        None => Value::total(bits),
    })
}

pub(super) struct Exit {
    pub guard: Expr,
    pub observation: Observation<Expr, Value>,
}

pub(super) struct Visitor<'a> {
    pub graph: Graph<'a>,
    pub mode: Mode,
    pub memory: &'a mut Memory,
    pub count: Expr,
    pub times: &'a mut Timings,
}

type ResultStep = Result<Transition<Cursor, State, Exit>, Stop>;
pub(super) type Paths = driver::Paths<Cursor, State, Exit>;

impl<'a> Visitor<'a> {
    fn observe(
        &mut self,
        path: &Path,
        destination: Destination,
        live: Option<[Value; 3]>,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<Exit, Stop> {
        let start = self.times.start();
        let zero = cx.zero(Width::W8)?;
        let one = cx.one(Width::W8)?;
        b.memory(cx)?;
        let x = self.memory.load(cx, path.version, zero, 1)?;
        b.memory(cx)?;
        let y = self.memory.load(cx, path.version, one, 1)?;
        self.times.memory += Timings::elapsed(start);
        Ok(Exit {
            guard: path.guard,
            observation: Observation {
                destination,
                live,
                cells: [x, y],
                accesses: path.trace.clone(),
                open_choices: if matches!(destination, Destination::Cut(_)) {
                    path.choices.clone()
                } else {
                    vec![]
                },
            },
        })
    }

    fn begin(
        &mut self,
        c: &Cursor,
        s: &mut State,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<Option<Transition<Cursor, State, Exit>>, Stop> {
        if s.path.facts.is_infeasible() {
            return Ok(Some(Transition::Pruned));
        }
        if c.failed {
            return Ok(Some(Transition::Exit(self.observe(
                &s.path,
                Destination::InvalidBranch,
                None,
                cx,
                b,
            )?)));
        }
        let Some(block) = self.graph.block(c.block) else {
            return Ok(Some(Transition::Unresolved));
        };
        if c.pc == 0 && s.frame.invalid.is_empty() {
            b.visit(cx)?;
            if block.code.len() > 253 {
                return Err(Stop::Unsupported);
            }
            s.frame.invalid.resize(block.code.len() + 3, None);
            let mut lw = Lowering::new(cx);
            for (i, v) in s.path.args.iter().enumerate() {
                lw.define(i as Id, v.bits())?;
                s.frame.invalid[i] = v.invalid();
            }
            s.frame.values = lw.detach();
        }
        Ok(None)
    }

    fn finish(
        &mut self,
        c: &mut Cursor,
        s: &mut State,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> ResultStep {
        b.step(cx)?;
        let block = self.graph.block(c.block).ok_or(Stop::Unresolved)?;
        let mut ev = Eval {
            code: &block.code,
            frame: &mut s.frame,
            count: self.count,
            cx,
            b,
            times: self.times,
        };
        let from = Some(c.block);
        match block.end {
            End::Return(id, ids) => {
                let args = ev.args(ids)?;
                Ok(Transition::Exit(self.observe(
                    &s.path,
                    Destination::Return(id),
                    Some(args),
                    cx,
                    b,
                )?))
            }
            End::Fault(kind) => Ok(Transition::Exit(self.observe(
                &s.path,
                Destination::Fault(kind),
                None,
                cx,
                b,
            )?)),
            End::Jump(Edge(to, ids)) => {
                s.path.args = ev.args(ids)?;
                s.frame = Frame::default();
                *c = Cursor::enter(from, to);
                Ok(Transition::Continue)
            }
            End::If(id, Edge(yes, y), Edge(no, n)) => {
                let cond = ev.get(id)?;
                if !c.checked
                    && let Some(bad) = cond.invalid()
                {
                    // Check both sets of bindings before pruning the normal
                    // edge, without demanding their payloads on an invalid path.
                    for arg in y.into_iter().chain(n) {
                        ev.validate_operand(arg, block.code.len())?;
                    }
                    // Invalidity is its own exit. Never use invalid bits as a guard.
                    c.checked = true;
                    let mut failure = s.path.clone();
                    failure.restrict(cx, bad)?;
                    let valid = cx.not(bad)?;
                    s.path.restrict(cx, valid)?;
                    let mut failed = Cursor::enter(c.predecessor, c.block);
                    failed.failed = true;
                    return Ok(Transition::Fork(failed, State::new(failure)));
                }
                let yt = ev.args(y)?;
                let nt = ev.args(n)?;
                let zero = cx.zero(Width::W8)?;
                let pred = cx.ne(cond.bits(), zero)?;
                // A fixed trip count can otherwise leave a clone of the
                // entire trace on the worklist for every loop iteration.
                if let Some(flag) = cx.as_const(pred)? {
                    let (to, args) = if flag.is_zero() { (no, nt) } else { (yes, yt) };
                    s.path.args = args;
                    s.frame = Frame::default();
                    *c = Cursor::enter(from, to);
                    return Ok(Transition::Continue);
                }
                let mut other = s.path.clone();
                other.args = nt;
                let not = cx.not(pred)?;
                other.restrict(cx, not)?;
                s.path.args = yt;
                s.path.restrict(cx, pred)?;
                s.frame = Frame::default();
                *c = Cursor::enter(from, yes);
                Ok(Transition::Fork(Cursor::enter(from, no), State::new(other)))
            }
        }
    }

    // Control: a native stack and a whole-block for loop. No span dispatcher
    // or generic worklist. Lowering, transfers and observations are identical.
    fn handwritten(
        &mut self,
        entry: Cursor,
        state: State,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<Paths, Stop> {
        let mut pending = vec![(entry, state)];
        let mut paths = Paths {
            exits: vec![],
            open: vec![],
        };
        while let Some((mut c, mut s)) = pending.pop() {
            loop {
                b.poll(cx)?;
                let next = if let Some(done) = self.begin(&c, &mut s, cx, b)? {
                    done
                } else {
                    let code = &self.graph.block(c.block).unwrap().code;
                    let mut ev = Eval {
                        code,
                        frame: &mut s.frame,
                        count: self.count,
                        cx,
                        b,
                        times: self.times,
                    };
                    for pc in c.pc..code.len() {
                        ev.scan(pc, &mut s.path, self.memory, false)?;
                    }
                    c.pc = code.len();
                    self.finish(&mut c, &mut s, cx, b)?
                };
                match next {
                    Transition::Pruned => break,
                    Transition::Exit(e) => {
                        paths.exits.push(e);
                        break;
                    }
                    Transition::Unresolved => {
                        paths.open.push((c, s));
                        break;
                    }
                    Transition::Fork(c, s) => {
                        b.work.forks += 1;
                        pending.push((c, s));
                    }
                    Transition::Continue => {}
                    Transition::Yield => unreachable!(),
                }
            }
        }
        b.poll(cx)?;
        Ok(paths)
    }

    fn run(
        &mut self,
        c: Cursor,
        s: State,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<Paths, Stop> {
        match self.mode {
            Mode::Handwritten => self.handwritten(c, s, cx, b),
            _ => driver::drive(self, c, s, cx, b),
        }
    }

    pub fn start(
        &mut self,
        args: [Expr; 3],
        version: Version,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<Paths, Stop> {
        let path = Path {
            guard: cx.bool(true)?,
            facts: Assumptions::new(),
            args: args.map(Value::total),
            version,
            trace: vec![],
            choices: vec![],
            epochs: vec![],
        };
        self.run(Cursor::enter(None, 0), State::new(path), cx, b)
    }

    pub fn cuts(
        &mut self,
        paths: &mut Paths,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<(), Stop> {
        for (c, s) in &paths.open {
            b.step(cx)?;
            paths.exits.push(self.observe(
                &s.path,
                Destination::Cut(c.block),
                Some(s.path.args),
                cx,
                b,
            )?);
        }
        Ok(())
    }

    pub fn discover(
        &mut self,
        paths: &mut Paths,
        updated: Graph<'a>,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> Result<(), Stop> {
        if !std::ptr::eq(self.graph.prefix, updated.prefix)
            || self.graph.discovered.is_some()
            || updated.discovered.is_none()
        {
            return Err(Stop::StaleFrontier);
        }
        paths
            .exits
            .retain(|e| !matches!(e.observation.destination, Destination::Cut(_)));
        // Consume this graph revision before advancing any waiting path.
        // On error the caller must discard the partial search.
        self.graph = updated;
        for (c, s) in std::mem::take(&mut paths.open) {
            b.step(cx)?;
            let more = self.run(c, s, cx, b)?;
            paths.exits.extend(more.exits);
            paths.open.extend(more.open);
        }
        b.poll(cx)
    }
}

impl Frontend for Visitor<'_> {
    type Cursor = Cursor;
    type State = State;
    type Exit = Exit;
    fn advance(
        &mut self,
        c: &mut Cursor,
        s: &mut State,
        cx: &mut Context,
        b: &mut Budget<'_>,
    ) -> ResultStep {
        if let Some(done) = self.begin(c, s, cx, b)? {
            return Ok(done);
        }
        let code = &self.graph.block(c.block).unwrap().code;
        let mut ev = Eval {
            code,
            frame: &mut s.frame,
            count: self.count,
            cx,
            b,
            times: self.times,
        };
        let end = code.len().min(c.pc + 8);
        while c.pc < end {
            ev.scan(c.pc, &mut s.path, self.memory, self.mode == Mode::Lazy)?;
            c.pc += 1;
        }
        if c.pc < code.len() {
            return Ok(Transition::Yield);
        }
        self.finish(c, s, cx, b)
    }
}
