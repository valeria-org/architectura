//! One checked machine instruction, emitted straight into a caller-owned
//! Bitwright context. Values are immutable snapshots. Only effects, choices
//! and exit predicates survive alongside the original terminal control.
use std::collections::BTreeMap;

use architectura::core::{
    BinOp, ChoiceBindingError, ChoiceDomain, ChoiceKey, ChoiceRequest, ChoiceScope, CmpOp,
    ControlDestination, ControlGuard, ControlLinkValue, ControlTarget, ControlValidationError,
    DecodeTransitionIntent, FaultClass, FaultKind, FlagDemand, IndexedRegisterBank, IrEmitter,
    LiftError, MemoryAccessRequest, MemoryEventKind, OpaqueIntrinsic, ProgressModel, RegisterDesc,
    RegisterFile, RegisterWritePolicy, ResourceLimits, SemanticControl, SemanticCoverage,
    SemanticFidelity, SuccessorDecodeContext, TransactionModel, TrapPayload, UnOp,
};
use architectura::ir::{register_view, ParentReg, WriteKind};
use architectura::symex::guarded::Value;
use bitwright::memory::{Memory, Version};
use bitwright::{BitVec, Context, Expr, Width};
use smallvec::SmallVec;

use crate::{Budget, Stop};

mod access;
pub use access::{AccessFault, Permissions};

/// Every read needs an explicit parent binding. The session, machine and
/// external choice environments are supplied by the host, including their
/// exact requests. Never equate unrelated choices by symbol name.
#[derive(Clone, Debug)]
pub struct State {
    pub registers: BTreeMap<ParentReg, Expr>,
    pub memory: Version,
    pub bindings: BTreeMap<(ChoiceScope, ChoiceKey), (ChoiceRequest, Expr)>,
}

impl State {
    pub fn new(memory: Version) -> Self {
        Self {
            registers: BTreeMap::new(),
            memory,
            bindings: BTreeMap::new(),
        }
    }
}

#[derive(Debug)]
pub struct Event {
    /// This guard describes the attempt, even if a later fault rolls it back.
    pub guard: Expr,
    pub effect: Effect,
}

#[derive(Debug)]
pub enum Effect {
    Write {
        reg: RegisterDesc,
        policy: RegisterWritePolicy,
        value: Expr,
        parent: ParentReg,
        after: Expr,
    },
    Access {
        kind: MemoryEventKind,
        address: Expr,
        request: Box<MemoryAccessRequest>,
        value: Expr,
        completed: Expr,
        after: Version,
    },
    Choice(ChoiceRequest, Expr),
    Commit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    /// Invalid partial arithmetic has no architectural fault kind.
    Invalid(BinOp),
    Fault {
        kind: FaultKind,
        code: Option<Expr>,
        payload: TrapPayload,
    },
}

#[derive(Debug)]
pub struct Exceptional {
    pub guard: Expr,
    pub reason: Failure,
    /// Number of trace entries leading to this exceptional edge.
    pub attempted: usize,
    /// Only this prefix contributes to the visible architectural state.
    pub committed: usize,
}

#[derive(Debug)]
pub struct Execution<'s> {
    entry: &'s State,
    pub events: Vec<Event>,
    pub failures: Vec<Exceptional>,
    /// Normal successors are additionally gated by this predicate. Terminal
    /// traps have already been split into `failures`.
    pub normal: Expr,
    pub control: SemanticControl<Expr>,
}

impl Execution<'_> {
    /// Materialize a state only when the host needs it. Each snapshot already
    /// includes the effect's predicate, including false parent-write guards.
    fn state_at(&self, prefix: usize) -> State {
        let mut state = self.entry.clone();
        for event in &self.events[..prefix] {
            match &event.effect {
                Effect::Write { parent, after, .. } => {
                    state.registers.insert(*parent, *after);
                }
                Effect::Access { after, .. } => state.memory = *after,
                Effect::Commit | Effect::Choice(..) => {}
            }
        }
        state
    }

    /// Meaningful only under `normal` and the selected control edge.
    pub fn normal_state(&self) -> State {
        self.state_at(self.events.len())
    }

    /// Invalid arithmetic carries no architectural successor.
    pub fn fault_state(&self, index: usize) -> Option<State> {
        let exit = self.failures.get(index)?;
        matches!(exit.reason, Failure::Fault { .. }).then(|| self.state_at(exit.committed))
    }
}

/// A fresh emitter is required per instruction. Construction does not mutate
/// the entry state. On failure, arena allocations and unreachable memory
/// versions still count against host resource limits.
pub struct Emitter<'a, 's, 'b> {
    cx: &'a mut Context,
    budget: &'a mut Budget<'b>,
    file: &'a RegisterFile,
    memory: &'a mut Memory,
    permissions: &'a Permissions<'a>,
    entry: &'s State,
    writes: BTreeMap<ParentReg, Expr>,
    version: Version,
    choices: BTreeMap<ChoiceKey, (ChoiceRequest, Expr)>,
    events: Vec<Event>,
    failures: Vec<Exceptional>,
    checkpoint: usize,
    transaction: TransactionModel,
    normal: Expr,
    one: Expr,
    zero: Expr,
    started: bool,
    error: Option<Stop>,
    /// The caller must establish deadness on every exit before narrowing.
    pub flags: FlagDemand,
}

fn exact(fidelity: SemanticFidelity) -> bool {
    fidelity.coverage == SemanticCoverage::Exact && fidelity.reasons.is_empty()
}

fn width(bits: u16) -> Result<Width, Stop> {
    Width::new(bits).map_err(|_| Stop::Unsupported)
}

impl<'a, 's, 'b> Emitter<'a, 's, 'b> {
    pub fn new(
        cx: &'a mut Context,
        budget: &'a mut Budget<'b>,
        file: &'a RegisterFile,
        memory: &'a mut Memory,
        permissions: &'a Permissions<'a>,
        entry: &'s State,
    ) -> Result<Self, Stop> {
        budget.visit(cx)?;
        let constants = cx
            .one(Width::W1)
            .and_then(|one| cx.zero(Width::W1).map(|zero| (one, zero)));
        let poll = budget.poll(cx);
        let (one, zero) = constants?;
        poll?;
        Ok(Self {
            cx,
            budget,
            file,
            memory,
            permissions,
            entry,
            writes: BTreeMap::new(),
            version: entry.memory,
            choices: BTreeMap::new(),
            events: Vec::new(),
            failures: Vec::new(),
            checkpoint: 0,
            transaction: TransactionModel::Restartable,
            normal: one,
            one,
            zero,
            started: false,
            error: None,
            flags: FlagDemand::ALL,
        })
    }

    pub fn finish(
        mut self,
        result: Result<SemanticControl<Expr>, LiftError>,
    ) -> Result<Execution<'s>, Stop> {
        let control = self.check_control(result);
        // Charge even a failed lift, preserving the first deferred error.
        let poll = self.budget.poll(self.cx);
        let control = control?;
        poll?;
        Ok(Execution {
            entry: self.entry,
            events: self.events,
            failures: self.failures,
            normal: self.normal,
            control,
        })
    }

    fn check_control(
        &mut self,
        result: Result<SemanticControl<Expr>, LiftError>,
    ) -> Result<SemanticControl<Expr>, Stop> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let control = result.map_err(|error| match error {
            LiftError::ResourceExhaustion(limit)
            | LiftError::MalformedControl(ControlValidationError::LimitExceeded(limit)) => {
                Stop::LiftLimit(limit)
            }
            _ => Stop::Unsupported,
        })?;
        if !self.started {
            return Err(Stop::Backend);
        }
        control
            .validate_with_widths(&ResourceLimits::STANDARD, |e| {
                self.cx.width(*e).ok().map(Width::bits)
            })
            .map_err(|err| match err {
                ControlValidationError::LimitExceeded(limit) => Stop::LiftLimit(limit),
                _ => Stop::Backend,
            })?;
        // Width validation permits unknown widths and treats destinations
        // as opaque. Verify membership in this job for every control use.
        let edges = if let Some(edges) = control.edges() {
            edges.successors()
        } else if let Some(call) = control.call() {
            if let ControlLinkValue::Computed(link) = call.link().return_address() {
                self.cx.width(*link)?;
            }
            if let Some(continuation) = call.continuation() {
                if let ControlTarget::Indirect(target) = continuation.target() {
                    self.cx.width(*target)?;
                }
                if !exact(continuation.fidelity()) {
                    return Err(Stop::Unsupported);
                }
                if continuation.context() == &DecodeTransitionIntent::Dynamic {
                    return Err(Stop::Unresolved);
                }
            }
            std::slice::from_ref(call.target())
        } else {
            // Repeat body and latch need a dynamic driver.
            return Err(Stop::Unsupported);
        };
        for edge in edges {
            self.budget.step(self.cx)?;
            if let Some(guard) = edge.guard().value() {
                self.cx.width(*guard)?;
            }
            if let ControlDestination::Target(ControlTarget::Indirect(target)) = edge.destination()
            {
                self.cx.width(*target)?;
            }
            if !exact(edge.fidelity()) || edge.schedule().delay_slots() != 0 {
                return Err(Stop::Unsupported);
            }
            if matches!(
                edge.context(),
                SuccessorDecodeContext::Unresolved
                    | SuccessorDecodeContext::Next(DecodeTransitionIntent::Dynamic)
            ) {
                return Err(Stop::Unresolved);
            }
            match edge.destination() {
                ControlDestination::Incomplete(_) => return Err(Stop::Unresolved),
                ControlDestination::Trap(trap) => {
                    let guard = match edge.guard() {
                        ControlGuard::Always => self.one,
                        ControlGuard::When(cond) => *cond,
                        ControlGuard::Unless(cond) => self.cx.not(*cond)?,
                        _ => return Err(Stop::Unsupported),
                    };
                    self.split(
                        guard,
                        Failure::Fault {
                            kind: trap.kind(),
                            code: None,
                            payload: trap.payload(),
                        },
                    )?;
                }
                _ => {}
            }
        }
        Ok(control)
    }

    // IrEmitter's infallible callbacks need a well-formed placeholder on
    // failure. No subsequent callback observes it and finish rejects the job.
    fn emit<T>(&mut self, fallback: T, f: impl FnOnce(&mut Self) -> Result<T, Stop>) -> T {
        if self.error.is_some() {
            return fallback;
        }
        match self.budget.step(self.cx).and_then(|_| f(self)) {
            Ok(value) => value,
            Err(error) => {
                self.error = Some(error);
                fallback
            }
        }
    }

    fn scalar(&mut self, f: impl FnOnce(&mut Self) -> Result<Expr, Stop>) -> Expr {
        self.emit(self.zero, f)
    }

    fn check(&self, value: Expr, bits: u16) -> Result<(), Stop> {
        if self.cx.width(value)? != width(bits)? {
            return Err(Stop::Backend);
        }
        Ok(())
    }

    fn split(&mut self, condition: Expr, reason: Failure) -> Result<(), Stop> {
        let guard = self.cx.and(self.normal, condition)?;
        if guard == self.zero {
            return Ok(());
        }
        let committed = match reason {
            Failure::Fault { kind, .. } => match kind.class {
                FaultClass::Fault if self.transaction == TransactionModel::Restartable => {
                    self.checkpoint
                }
                FaultClass::Fault | FaultClass::Trap => self.events.len(),
                _ => return Err(Stop::Unsupported),
            },
            Failure::Invalid(_) => 0,
        };
        let pass = self.cx.not(condition)?;
        self.normal = self.cx.and(self.normal, pass)?;
        self.failures.push(Exceptional {
            guard,
            reason,
            attempted: self.events.len(),
            committed,
        });
        self.budget.work.forks = self.budget.work.forks.checked_add(1).ok_or(Stop::Steps)?;
        Ok(())
    }

    fn parent(&self, parent: ParentReg) -> Result<Expr, Stop> {
        let value = self
            .writes
            .get(&parent)
            .or_else(|| self.entry.registers.get(&parent))
            .copied()
            .ok_or(Stop::MissingDefinition)?;
        self.check(value, parent.bits)?;
        Ok(value)
    }

    fn read(&mut self, reg: RegisterDesc) -> Result<Expr, Stop> {
        if self.file.zero_register == Some(reg.id) {
            return Ok(self.cx.zero(width(reg.bits)?)?);
        }
        let view = register_view(reg, self.file);
        let parent = self.parent(view.parent)?;
        Ok(self.cx.extract(parent, view.offset, width(view.bits)?)?)
    }

    fn write(
        &mut self,
        reg: RegisterDesc,
        value: Expr,
        cond: Expr,
        policy: RegisterWritePolicy,
    ) -> Result<(), Stop> {
        self.check(value, reg.bits)?;
        let guard = self.cx.and(self.normal, cond)?;
        if guard == self.zero || self.file.zero_register == Some(reg.id) {
            return Ok(());
        }
        let view = register_view(reg, self.file);
        let parent = view.parent;
        let kind = match policy {
            RegisterWritePolicy::Merge if view.bits < parent.bits => WriteKind::Merge,
            RegisterWritePolicy::ZeroUpper if view.bits < parent.bits => WriteKind::ZeroExtend,
            _ => view.write,
        };
        let replacement = match kind {
            WriteKind::Replace | WriteKind::Exact => value,
            WriteKind::ZeroExtend if view.offset == 0 => {
                self.cx.zext(value, width(parent.bits)?)?
            }
            WriteKind::ZeroExtend => return Err(Stop::Unsupported),
            WriteKind::Merge => {
                let old = self.parent(parent)?;
                let end = view.offset.checked_add(view.bits).ok_or(Stop::Backend)?;
                let mut result = value;
                if view.offset != 0 {
                    let low = self.cx.extract(old, 0, width(view.offset)?)?;
                    result = self.cx.concat(result, low)?;
                }
                if end < parent.bits {
                    let high = self.cx.extract(old, end, width(parent.bits - end)?)?;
                    result = self.cx.concat(high, result)?;
                }
                result
            }
        };
        self.check(replacement, parent.bits)?;
        // A path reaching this write already satisfies normal. A symbolic
        // predicate must suppress the entire parent update on the false arm.
        let after = if cond == self.one {
            replacement
        } else {
            self.cx.select(cond, replacement, self.parent(parent)?)?
        };
        self.writes.insert(parent, after);
        self.events.push(Event {
            guard,
            effect: Effect::Write {
                reg,
                value,
                policy,
                parent,
                after,
            },
        });
        Ok(())
    }

    fn choose(&mut self, request: ChoiceRequest) -> Result<Expr, Stop> {
        request.validate().map_err(|_| Stop::Unsupported)?;
        if request.domain != ChoiceDomain::Any {
            return Err(Stop::Unsupported);
        }
        let bits = width(request.bits)?;
        let (source, value) = match (request.scope, request.correlation) {
            (ChoiceScope::FreshPerObservation | ChoiceScope::ProducedValue, None) => {
                (request, self.cx.fresh_symbol(bits)?)
            }
            (ChoiceScope::InstructionExecution, Some(key)) => {
                if let Some(existing) = self.choices.get(&key) {
                    *existing
                } else {
                    let observed = (request, self.cx.fresh_symbol(bits)?);
                    self.choices.insert(key, observed);
                    observed
                }
            }
            (scope, Some(key)) if scope.is_persistent() => *self
                .entry
                .bindings
                .get(&(scope, key))
                .ok_or(Stop::MissingDefinition)?,
            _ => return Err(Stop::Unsupported),
        };
        if source != request {
            return Err(Stop::Unsupported);
        }
        self.check(value, request.bits)?;
        self.events.push(Event {
            guard: self.normal,
            effect: Effect::Choice(request, value),
        });
        Ok(value)
    }
}

impl IrEmitter for Emitter<'_, '_, '_> {
    type Value = Expr;

    fn begin_instruction(&mut self) {
        if self.started {
            self.error.get_or_insert(Stop::Backend);
        }
        self.started = true;
    }

    fn set_semantic_fidelity(&mut self, fidelity: SemanticFidelity) {
        if !exact(fidelity) {
            self.error.get_or_insert(Stop::Unsupported);
        }
    }

    fn flag_demand(&self) -> FlagDemand {
        self.flags
    }

    fn temp(&mut self, bits: u16) -> Expr {
        self.scalar(|s| Ok(s.cx.fresh_symbol(width(bits)?)?))
    }

    fn predeclare_persistent_choices(
        &mut self,
        requests: &[ChoiceRequest],
    ) -> Result<(), ChoiceBindingError> {
        for &request in requests {
            request
                .validate()
                .map_err(ChoiceBindingError::InvalidRequest)?;
            let scope = request.scope;
            let key = request
                .correlation
                .ok_or(ChoiceBindingError::UnsupportedScope(scope))?;
            if !scope.is_persistent() || request.domain != ChoiceDomain::Any {
                return Err(ChoiceBindingError::UnsupportedScope(scope));
            }
            if !self
                .entry
                .bindings
                .get(&(scope, key))
                .is_some_and(|(source, value)| {
                    *source == request
                        && self
                            .cx
                            .width(*value)
                            .is_ok_and(|w| w.bits() == request.bits)
                })
            {
                self.error.get_or_insert(Stop::MissingDefinition);
                return Err(ChoiceBindingError::MissingEnvironment { scope, key });
            }
        }
        Ok(())
    }

    fn choice(&mut self, request: ChoiceRequest) -> Expr {
        self.scalar(|s| s.choose(request))
    }

    fn imm(&mut self, value: u64, bits: u16) -> Expr {
        self.imm_wide(&[value], bits)
    }

    fn imm_wide(&mut self, limbs: &[u64], bits: u16) -> Expr {
        self.scalar(|s| {
            Ok(s.cx.constant(&BitVec::wrapping_from_limbs(width(bits)?, limbs))?)
        })
    }

    fn reg(&mut self, reg: RegisterDesc) -> Expr {
        self.scalar(|s| s.read(reg))
    }

    fn read_indexed_register(&mut self, bank: IndexedRegisterBank, index: Expr) -> Expr {
        self.scalar(|s| {
            bank.validate().map_err(|_| Stop::Backend)?;
            s.check(index, bank.index_bits())?;
            if let Some(constant) = s.cx.as_const(index)? {
                let reg = constant
                    .to_u64()
                    .and_then(|i| u16::try_from(i).ok())
                    .and_then(|i| bank.register(i))
                    .ok_or(Stop::Unsupported)?;
                return s.read(reg);
            }
            // Checked VM execution proves the selector is in range. The
            // trait's default unreachable choice would add a spurious event.
            let mut selected = s.read(bank.register(0).ok_or(Stop::Backend)?)?;
            let bits = width(bank.index_bits())?;
            for slot in 1..bank.count() {
                s.budget.step(s.cx)?;
                let candidate = s.cx.constant_u64(bits, u64::from(slot))?;
                let hit = s.cx.eq(index, candidate)?;
                let value = s.read(bank.register(slot).ok_or(Stop::Backend)?)?;
                selected = s.cx.select(hit, value, selected)?;
            }
            Ok(selected)
        })
    }

    fn snapshot(&mut self, value: Expr, bits: u16) -> Expr {
        self.scalar(|s| {
            s.check(value, bits)?;
            Ok(value)
        })
    }

    fn binop(&mut self, op: BinOp, a: Expr, b: Expr, bits: u16) -> Expr {
        self.scalar(|s| {
            s.check(a, bits)?;
            s.check(b, bits)?;
            let value = Value::architectural_binary(s.cx, op, Value::total(a), Value::total(b))?
                .ok_or(Stop::Unsupported)?;
            // This push interface has already evaluated both operands. Even
            // unused partial operations can invalidate the current path.
            if let Some(bad) = value.invalid() {
                s.split(bad, Failure::Invalid(op))?;
            }
            Ok(value.bits())
        })
    }

    fn unop(&mut self, op: UnOp, a: Expr, bits: u16) -> Expr {
        self.scalar(|s| {
            s.check(a, bits)?;
            Ok(match op {
                UnOp::Not => s.cx.not(a)?,
                UnOp::Neg => s.cx.neg(a)?,
                UnOp::Popcnt => s.cx.popcnt(a)?,
                UnOp::Clz => s.cx.clz(a)?,
                UnOp::Ctz => s.cx.ctz(a)?,
                UnOp::BitReverse => s.cx.bitrev(a)?,
                UnOp::Bswap if bits.is_multiple_of(8) => s.cx.bswap(a)?,
                _ => return Err(Stop::Unsupported),
            })
        })
    }

    fn compare(&mut self, op: CmpOp, a: Expr, b: Expr) -> Expr {
        self.scalar(|s| {
            Ok(match op {
                CmpOp::Eq => s.cx.eq(a, b)?,
                CmpOp::Ne => s.cx.ne(a, b)?,
                CmpOp::ULt => s.cx.ult(a, b)?,
                CmpOp::ULe => s.cx.ule(a, b)?,
                CmpOp::UGt => s.cx.ult(b, a)?,
                CmpOp::UGe => s.cx.ule(b, a)?,
                CmpOp::SLt => s.cx.slt(a, b)?,
                CmpOp::SLe => s.cx.sle(a, b)?,
                CmpOp::SGt => s.cx.slt(b, a)?,
                CmpOp::SGe => s.cx.sle(b, a)?,
                _ => return Err(Stop::Unsupported),
            })
        })
    }

    fn zext(&mut self, value: Expr, bits: u16) -> Expr {
        self.scalar(|s| Ok(s.cx.zext(value, width(bits)?)?))
    }

    fn sext(&mut self, value: Expr, bits: u16) -> Expr {
        self.scalar(|s| Ok(s.cx.sext(value, width(bits)?)?))
    }

    fn trunc(&mut self, value: Expr, bits: u16) -> Expr {
        self.scalar(|s| Ok(s.cx.trunc(value, width(bits)?)?))
    }

    fn select(&mut self, cond: Expr, yes: Expr, no: Expr) -> Expr {
        self.scalar(|s| Ok(s.cx.select(cond, yes, no)?))
    }

    fn load(&mut self, addr: Expr, request: MemoryAccessRequest) -> Expr {
        self.scalar(|s| s.access(addr, None, None, request))
    }

    fn load_cond(&mut self, addr: Expr, cond: Expr, request: MemoryAccessRequest) -> Expr {
        self.scalar(|s| s.access(addr, None, Some(cond), request))
    }

    fn store(&mut self, addr: Expr, value: Expr, request: MemoryAccessRequest) {
        self.scalar(|s| s.access(addr, Some(value), None, request));
    }

    fn store_cond(&mut self, addr: Expr, value: Expr, cond: Expr, request: MemoryAccessRequest) {
        self.scalar(|s| s.access(addr, Some(value), Some(cond), request));
    }

    fn preserves_guarded_register_writes(&self) -> bool {
        true
    }

    fn write_indexed_register(&mut self, bank: IndexedRegisterBank, index: Expr, value: Expr) {
        // Selecting between the old and new subregister first would also
        // apply zero-extension to every unselected parent. Guard the write.
        self.emit((), |s| {
            bank.validate().map_err(|_| Stop::Backend)?;
            s.check(index, bank.index_bits())?;
            s.check(value, bank.element_bits())?;
            let bits = width(bank.index_bits())?;
            for slot in 0..bank.count() {
                s.budget.step(s.cx)?;
                let candidate = s.cx.constant_u64(bits, u64::from(slot))?;
                let selected = s.cx.eq(index, candidate)?;
                let register = bank.register(slot).ok_or(Stop::Backend)?;
                s.write(register, value, selected, RegisterWritePolicy::Default)?;
            }
            Ok(())
        });
    }

    fn write_reg(&mut self, reg: RegisterDesc, value: Expr) {
        self.write_reg_with_policy(reg, value, RegisterWritePolicy::Default);
    }

    fn write_reg_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: Expr,
        policy: RegisterWritePolicy,
    ) {
        self.write_reg_cond_with_policy(reg, value, self.one, policy);
    }

    fn write_reg_cond_with_policy(
        &mut self,
        reg: RegisterDesc,
        value: Expr,
        cond: Expr,
        policy: RegisterWritePolicy,
    ) {
        self.emit((), |s| s.write(reg, value, cond, policy));
    }

    fn opaque_intrinsic(&mut self, descriptor: OpaqueIntrinsic, _: &[Expr]) -> SmallVec<[Expr; 4]> {
        self.error.get_or_insert(Stop::Unsupported);
        smallvec::smallvec![self.zero; descriptor.outputs.len()]
    }

    fn set_transaction_model(&mut self, model: TransactionModel) {
        if !matches!(
            model,
            TransactionModel::Restartable | TransactionModel::Progressive
        ) || !self.events.is_empty()
            || !self.failures.is_empty()
        {
            self.error.get_or_insert(Stop::Unsupported);
        }
        self.transaction = model;
    }

    fn set_progress_model(&mut self, model: ProgressModel) {
        if model != ProgressModel::Exact {
            self.error.get_or_insert(Stop::Unsupported);
        }
    }

    fn commit_effects(&mut self) {
        self.emit((), |s| {
            s.events.push(Event {
                guard: s.normal,
                effect: Effect::Commit,
            });
            s.checkpoint = s.events.len();
            Ok(())
        });
    }

    fn fault(&mut self, kind: FaultKind) {
        self.trap_if(self.one, kind);
    }

    fn preserves_guarded_faults(&self) -> bool {
        true
    }
    fn preserves_fault_error_codes(&self) -> bool {
        true
    }

    fn trap_if(&mut self, cond: Expr, kind: FaultKind) {
        self.emit((), |s| {
            s.split(
                cond,
                Failure::Fault {
                    kind,
                    code: None,
                    payload: TrapPayload::None,
                },
            )
        });
    }

    fn trap_if_with_error_code(&mut self, cond: Expr, kind: FaultKind, code: Expr) {
        self.emit((), |s| {
            s.cx.width(code)?;
            s.split(
                cond,
                Failure::Fault {
                    kind,
                    code: Some(code),
                    payload: TrapPayload::None,
                },
            )
        });
    }
}
