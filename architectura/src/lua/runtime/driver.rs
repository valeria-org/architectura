//! Executes lifted programs, never a second Rust implementation of Lua opcodes.
use super::*;
use crate::lua::{
    LuaFunction, LUA_COMPARE_ROUND, LUA_COMPARE_TEMP, LUA_FRAME, LUA_LIMIT_TEMP, LUA_LINK,
    LUA_MOD_TEMP, LUA_POWER_TEMP,
};
use crate::reference::{BitVector, EnvironmentError, OpaqueInvocation, ReferenceEnvironment};
use architectura_core::RegisterWritePolicy;
use std::sync::Arc;
mod activation;
use activation::ActivationContinuation;
mod call_service;
use call_service::CallContinuation;
mod callable;
mod coroutine;
mod instruction;
mod invocation;
use instruction::InstructionContinuation;
use invocation::InvocationContinuation;
pub(super) const JIT_CURSOR_TAG: u128 = 9u128 << 64;
mod finalizers;
mod gc;
pub use finalizers::{FinalizedCollection, VmEventOutputFunction};
mod protected;
pub use protected::ProtectedCall;
mod shutdown;
pub(super) use shutdown::ShutdownState;
pub use shutdown::{ShutdownFailure, ShutdownReport};

/// A host callback may create objects and reenter `call_function`. Its own work
/// must terminate; all reentered Lua instructions share the outer run's budget.
pub type NativeCallback<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    &[u128],
) -> Result<Vec<u128>, EnvironmentError>;

/// Execute a host-managed LuaJIT cdata callable. The binding decides whether
/// the value is a ctype constructor, function pointer, or invalid callable,
/// and performs all target ABI conversions before returning boxed Lua values.
pub type CdataCallFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    u128,
    &[u128],
) -> Result<Vec<u128>, EnvironmentError>;

/// Convert a host-managed cdata operand for LuaJIT's bit operators. Returns
/// the raw 64-bit integer and whether this operand has uint64_t rank. The
/// runtime performs operands in VM order and retains Lua-number FP effects.
pub type CdataBitConversionFunction<E> = for<'m, 'data> fn(
    &mut RuntimeEnvironment<'m, 'data, E>,
    u128,
)
    -> Result<(u64, bool), EnvironmentError>;

#[derive(Clone, Copy, Debug)]
pub struct RunConfig {
    pub instructions: u64,
    pub call_depth: usize,
    pub values_per_frame: usize,
    pub decoded_rows: usize,
    /// Start of reserved, disjoint logical frames in LUA_STATE_SPACE.
    pub frame_base: u64,
}
impl Default for RunConfig {
    fn default() -> Self {
        Self {
            instructions: 1_000_000,
            call_depth: 32,
            values_per_frame: 4096,
            decoded_rows: 1_000_000,
            frame_base: 0x100_0000,
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct RunStats {
    pub instructions: u64,
    pub peak_depth: usize,
    pub tail_calls: u64,
}

/// A bounded host step through an active Lua run. A pending run retains its
/// driver, frames and ASEM continuations for a later `resume_run` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunProgress {
    Pending,
    Yielded(Vec<u128>),
    Returned(Vec<u128>),
}

/// Runtime-scoped identity of a paused cooperative run. A parked run keeps its
/// frames, continuations and guest roots until it is selected again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParkedRunId {
    namespace: u32,
    serial: u64,
}

const RUN_REGISTERS: [architectura_core::RegisterDesc; 7] = [
    LUA_FRAME,
    LUA_LINK,
    LUA_LIMIT_TEMP,
    LUA_MOD_TEMP,
    LUA_POWER_TEMP,
    LUA_COMPARE_TEMP,
    LUA_COMPARE_ROUND,
];

pub(super) struct ParkedRun {
    driver: DriverState,
    // Host-parked runs stay rooted by their ParkedRunId. A guest-parked run
    // belongs to its Lua thread and is traced only when that thread is live.
    guest_thread: Option<u128>,
    owned_frames: std::collections::BTreeSet<u64>,
    // An unused ASEM scratch register can still be uninitialized in the host.
    // Preserve that distinction without assigning it a value during parking.
    registers: Vec<Option<BitVector>>,
    last_error: Option<RuntimeError>,
    last_run: Option<RunStats>,
    last_failure: Option<RunFailureReport>,
    thread_environment: u128,
    current_thread: Option<u128>,
}

/// Snapshot of an active Lua activation, excluding native callback frames.
/// Instruction addresses include synthetic helpers; `origin` is a serialized
/// bytecode address and `location` is its validated debug lookup, when present.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveLuaFrame<'a> {
    pub frame: u64,
    pub callable: u128,
    pub prototype: usize,
    pub instruction: Option<u64>,
    pub origin: Option<u64>,
    pub location: Option<crate::lua::LuaSourceLocation<'a>>,
}

enum Completion {
    Returned(Vec<u128>),
    Tail {
        callable: u128,
        arguments: Vec<u128>,
    },
}
struct Frame {
    prototype: usize,
    callable: u128,
    instruction: Option<u64>,
    origin: Option<u64>,
    visible: bool,
    initialized: std::collections::BTreeSet<u64>,
    gc_top: usize,
    top: usize,
    varargs: Vec<u128>,
    prepared: bool,
    completion: Option<Completion>,
    instruction_execution: Option<Box<InstructionContinuation>>,
    activation: ActivationContinuation,
    call_execution: Option<Box<CallContinuation>>,
    jit_iter_cursors: BTreeMap<u64, u32>,
}
struct InvocationRoots {
    current: Vec<u128>,
    host: Vec<u128>,
    guest: bool,
}
#[derive(Clone, Copy)]
pub(super) struct ErrorSite {
    pub frame: u64,
    pub prototype: usize,
    pub origin: u64,
}

pub(super) struct DriverState {
    pub error_site: Option<ErrorSite>,
    config: RunConfig,
    depth: usize,
    stats: RunStats,
    frames: BTreeMap<u64, Frame>,
    functions: BTreeMap<usize, Arc<LuaFunction>>,
    decoded_rows: usize,
    // LuaJIT MULTRES belongs to the interpreter's C frame, not a Lua activation.
    // Store the actual count here (the assembly representation is count + 1).
    multres: usize,
    protections: Vec<protected::Protection>,
    invocations: Vec<InvocationContinuation>,
    saved_reports: Vec<Vec<u128>>,
    cooperative: bool,
    running: bool,
    yielded: bool,
    nonyieldable_depth: usize,
}
impl DriverState {
    pub(super) fn native_result_limit(&self) -> usize {
        self.config.values_per_frame
    }

    /// Stack level for luaL_where called by a native base function. Native
    /// invocations consume levels even though they have no source line.
    pub(super) fn library_where_site(&self, level: i64) -> Option<ErrorSite> {
        let level = usize::try_from(level).ok()?;
        if level == 0 {
            return None;
        }
        let caller = self.invocations.iter().rev().nth(level)?;
        if caller.is_native_callback() {
            return None;
        }
        let frame = self.frames.get(&caller.frame)?;
        if !frame.visible {
            return None;
        }
        Some(ErrorSite {
            frame: caller.frame,
            prototype: frame.prototype,
            origin: frame.origin?,
        })
    }

    pub(super) fn library_error_caller(&self) -> Option<ErrorSite> {
        let depth = self.depth.checked_sub(2)?;
        let frame =
            self.config.frame_base + depth as u64 * self.config.values_per_frame as u64 * 16;
        let caller = self.frames.get(&frame)?;
        Some(ErrorSite {
            frame,
            prototype: caller.prototype,
            origin: caller.origin?,
        })
    }
    fn new(config: RunConfig) -> Self {
        Self {
            error_site: None,
            config,
            depth: 0,
            stats: RunStats::default(),
            frames: BTreeMap::new(),
            functions: BTreeMap::new(),
            decoded_rows: 0,
            multres: 0,
            protections: Vec::new(),
            invocations: Vec::new(),
            saved_reports: Vec::new(),
            cooperative: false,
            running: false,
            yielded: false,
            nonyieldable_depth: 0,
        }
    }
}

impl<'m, 'data, E: ReferenceEnvironment> RuntimeEnvironment<'m, 'data, E> {
    /// Inspect active Lua frames from innermost to outermost. Snapshots own
    /// their frame records and borrow only the retained module's source bytes.
    /// Completed tail-call activations are absent; an inactive runtime returns
    /// an empty list. This is Lua-frame inspection, not the debug library's
    /// combined Lua/native/tail-placeholder level numbering.
    /// LuaJIT native-tail callers stay bound for cleanup but are not visible.
    pub fn active_lua_frames(&self) -> Vec<ActiveLuaFrame<'data>> {
        let Some(driver) = &self.runtime.driver else {
            return vec![];
        };
        driver
            .frames
            .iter()
            .rev()
            .filter(|(_, active)| active.visible)
            .map(|(&frame, active)| ActiveLuaFrame {
                frame,
                callable: active.callable,
                prototype: active.prototype,
                instruction: active.instruction,
                origin: active.origin,
                location: active.origin.and_then(|origin| {
                    self.runtime
                        .module
                        .source_location(active.prototype, origin)
                }),
            })
            .collect()
    }
    pub fn register_native(&mut self, callback: NativeCallback<E>) -> Result<u128, RuntimeError> {
        let value = self
            .runtime
            .heap
            .insert(Object::Native(Vec::new()), NATIVE_TAG)?;
        self.callbacks.insert(value, callback);
        Ok(value)
    }
    /// Park a paused host-stepped run so another run can use this runtime's
    /// shared heap. Select it later before calling `resume_run` or
    /// `resume_yielded`. Each run must use a disjoint frame arena.
    pub fn park_run(&mut self) -> Result<ParkedRunId, EnvironmentError> {
        self.park_driver(false, None)
    }
    fn park_guest_thread(&mut self, thread: u128) -> Result<ParkedRunId, EnvironmentError> {
        self.park_driver(false, Some(thread))
    }
    /// A coroutine callback is still on the native stack while its caller is
    /// switched out. Its invocation and register state live in the parked
    /// driver until the callback selects it again.
    fn park_driver(
        &mut self,
        nested_callback: bool,
        guest_thread: Option<u128>,
    ) -> Result<ParkedRunId, EnvironmentError> {
        let admitted = self.runtime.driver.as_ref().is_some_and(|d| {
            if nested_callback {
                (!d.cooperative || d.running)
                    && d.invocations.last().is_some_and(|i| i.is_native_callback())
            } else {
                d.cooperative && !d.running
            }
        });
        if !admitted {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        if self.runtime.parked_runs.len() >= self.runtime.heap.limits.objects {
            return Err(self.object_error(RuntimeError::ObjectLimit));
        }
        let serial = self
            .runtime
            .next_parked_run
            .checked_add(1)
            .ok_or_else(|| self.object_error(RuntimeError::ObjectLimit))?;
        let registers = RUN_REGISTERS
            .iter()
            .map(|&register| match self.inner.read_register(register) {
                Ok(value) => Ok(Some(value)),
                Err(EnvironmentError::Unsupported {
                    surface: "register read",
                    detail,
                }) if detail == "exact register cell is uninitialized" => Ok(None),
                Err(error) => Err(error),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let driver = self.runtime.driver.as_ref().unwrap();
        let config = driver.config;
        let end =
            config.frame_base + config.values_per_frame as u64 * 16 * config.call_depth as u64;
        let mut owned_frames: std::collections::BTreeSet<_> =
            driver.frames.keys().copied().collect();
        owned_frames.extend(
            self.runtime
                .activations
                .range(config.frame_base..end)
                .map(|(&frame, _)| frame),
        );
        self.runtime.next_parked_run = serial;
        self.runtime.parked_runs.insert(
            serial,
            ParkedRun {
                driver: self.runtime.driver.take().unwrap(),
                guest_thread,
                owned_frames,
                registers,
                last_error: self.runtime.last_error.take(),
                last_run: self.runtime.last_run.take(),
                last_failure: self.runtime.last_failure.take(),
                thread_environment: self.runtime.thread_environment,
                current_thread: self.runtime.current_thread,
            },
        );
        Ok(ParkedRunId {
            namespace: self.runtime.heap.namespace,
            serial,
        })
    }
    /// Select a parked run when no other run is active. A refused register
    /// write leaves the parked run available for a retry.
    pub fn select_run(&mut self, id: ParkedRunId) -> Result<(), EnvironmentError> {
        if id.namespace != self.runtime.heap.namespace
            || self.runtime.driver.is_some()
            || self.runtime.shutdown.is_some()
        {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        let Some(parked) = self.runtime.parked_runs.get(&id.serial) else {
            return Err(self.object_error(RuntimeError::InvalidHandle));
        };
        let registers = parked.registers.clone();
        for (&register, value) in RUN_REGISTERS.iter().zip(&registers) {
            if let Some(value) = value {
                self.inner
                    .write_register(register, value, RegisterWritePolicy::Default)?;
            }
        }
        let parked = self.runtime.parked_runs.remove(&id.serial).unwrap();
        self.runtime.driver = Some(parked.driver);
        self.runtime.last_error = parked.last_error;
        self.runtime.last_run = parked.last_run;
        self.runtime.last_failure = parked.last_failure;
        self.runtime.thread_environment = parked.thread_environment;
        self.runtime.current_thread = parked.current_thread;
        Ok(())
    }
    /// Start an independent run. FRAME/LINK are initialized to zero; nested
    /// callees preserve their caller's values. Existing host bindings remain.
    /// A runtime whose shutdown has detached bindings rejects new runs.
    pub fn run(
        &mut self,
        callable: u128,
        arguments: &[u128],
        config: RunConfig,
    ) -> Result<Vec<u128>, EnvironmentError> {
        if self.runtime.driver.is_some() || self.runtime.shutdown.is_some() {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        self.runtime.last_failure = None;
        let result = self.with_driver(config, false, |e| e.invoke(callable, arguments, 0));
        self.finish_run_report(&result);
        result
    }
    fn finish_run_report(&mut self, result: &Result<Vec<u128>, EnvironmentError>) {
        if let Err(error) = result {
            if self
                .runtime
                .last_failure
                .as_ref()
                .is_none_or(|r| r.error != *error)
            {
                self.runtime.last_failure = Some(RunFailureReport {
                    error: error.clone(),
                    frames: vec![],
                    handler_failures: vec![],
                    close_failures: vec![],
                });
            }
        } else {
            self.runtime.last_failure = None;
        }
    }
    fn with_driver<T>(
        &mut self,
        config: RunConfig,
        close_bound_frames: bool,
        operation: impl FnOnce(&mut Self) -> Result<T, EnvironmentError>,
    ) -> Result<T, EnvironmentError> {
        self.begin_driver(config, close_bound_frames)?;
        let result = operation(self);
        self.end_driver(&result);
        result
    }
    fn begin_driver(
        &mut self,
        config: RunConfig,
        close_bound_frames: bool,
    ) -> Result<(), EnvironmentError> {
        self.runtime.last_run = None;
        self.runtime.last_error = None;
        if config.values_per_frame < 256 || config.call_depth == 0 || config.call_depth > 64 {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        let stride = u64::try_from(config.values_per_frame)
            .ok()
            .and_then(|n| n.checked_mul(16));
        let end = stride
            .and_then(|n| n.checked_mul(config.call_depth as u64))
            .and_then(|n| config.frame_base.checked_add(n))
            .ok_or_else(|| self.object_error(RuntimeError::AddressOverflow))?;
        if self.runtime.parked_runs.values().any(|parked| {
            let occupied = parked.driver.config;
            let occupied_end = occupied.frame_base
                + occupied.values_per_frame as u64 * 16 * occupied.call_depth as u64;
            config.frame_base < occupied_end && occupied.frame_base < end
        }) {
            return Err(self.object_error(RuntimeError::InvalidActivation));
        }
        if !close_bound_frames
            && self
                .runtime
                .activations
                .range(config.frame_base..end)
                .next()
                .is_some()
        {
            return Err(self.object_error(RuntimeError::InvalidActivation));
        }
        if let Some((&base, &c)) = self
            .runtime
            .activations
            .range(..config.frame_base)
            .next_back()
            .filter(|_| !close_bound_frames)
        {
            let p = self
                .runtime
                .closure_prototype(c)
                .map_err(|e| self.object_error(e))?;
            if base + u64::from(self.runtime.module.prototypes()[p].max_stack_size) * 16
                > config.frame_base
            {
                return Err(self.object_error(RuntimeError::InvalidActivation));
            }
        }
        self.register(LUA_FRAME, 0)?;
        self.register(LUA_LINK, 0)?;
        self.runtime.driver = Some(DriverState::new(config));
        Ok(())
    }
    fn end_driver<T>(&mut self, result: &Result<T, EnvironmentError>) {
        self.runtime.last_run = self.runtime.driver.take().map(|d| d.stats);
        if result.is_ok() {
            self.runtime.last_error = None;
        }
    }
    /// Start a host-stepped run. `quantum` bounds driver transitions, not the
    /// shared instruction budget. A native callback can explicitly yield to
    /// the host; synchronous services still complete before returning.
    pub fn start_run(
        &mut self,
        callable: u128,
        arguments: &[u128],
        config: RunConfig,
        quantum: u64,
    ) -> Result<RunProgress, EnvironmentError> {
        if quantum == 0 || self.runtime.driver.is_some() || self.runtime.shutdown.is_some() {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        self.runtime.last_failure = None;
        if let Err(error) = self.begin_driver(config, false) {
            self.finish_run_report(&Err(error.clone()));
            return Err(error);
        }
        let driver = self.runtime.driver.as_mut().unwrap();
        driver.cooperative = true;
        driver.running = true;
        let result = self
            .admit_invocation(callable, arguments, 0, false, false)
            .and_then(|()| self.drive_invocations_until(0, Some(quantum)));
        self.finish_run_step(result)
    }
    /// Continue an owned host-stepped run after inspecting state or collecting.
    /// A paused run cannot be entered through `call_function` from the host.
    pub fn resume_run(&mut self, quantum: u64) -> Result<RunProgress, EnvironmentError> {
        if quantum == 0
            || self
                .runtime
                .driver
                .as_ref()
                .is_none_or(|d| !d.cooperative || d.running || d.yielded)
        {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        self.runtime.driver.as_mut().unwrap().running = true;
        let result = self.drive_invocations_until(0, Some(quantum));
        self.finish_run_step(result)
    }
    /// Continue a run suspended by a native callback. These values become
    /// that callback's return values; invalid values leave the yield pending.
    pub fn resume_yielded(
        &mut self,
        values: &[u128],
        quantum: u64,
    ) -> Result<RunProgress, EnvironmentError> {
        self.check_yield_resume(quantum)?;
        self.values(values)?;
        let driver = self.runtime.driver.as_mut().unwrap();
        driver.yielded = false;
        driver.running = true;
        let result = self
            .resume_native_invocation(Ok(values.to_vec()))
            .and_then(|root| {
                if let Some(root) = root {
                    Ok(invocation::InvocationProgress::Returned(root))
                } else {
                    self.drive_invocations_until(0, Some(quantum))
                }
            });
        self.finish_run_step(result)
    }
    /// Resume a yielded native call by raising an error value at that call
    /// boundary. Invalid values leave the yield pending for a retry.
    pub fn resume_yielded_error(
        &mut self,
        value: u128,
        quantum: u64,
    ) -> Result<RunProgress, EnvironmentError> {
        self.check_yield_resume(quantum)?;
        self.runtime
            .heap
            .validate(value)
            .map_err(|error| self.object_error(error))?;
        let error = self.raise(value);
        let driver = self.runtime.driver.as_mut().unwrap();
        driver.yielded = false;
        driver.running = true;
        let result = self.resume_native_invocation(Err(error)).and_then(|root| {
            if let Some(root) = root {
                Ok(invocation::InvocationProgress::Returned(root))
            } else {
                self.drive_invocations_until(0, Some(quantum))
            }
        });
        self.finish_run_step(result)
    }
    fn check_yield_resume(&mut self, quantum: u64) -> Result<(), EnvironmentError> {
        if quantum == 0
            || self
                .runtime
                .driver
                .as_ref()
                .is_none_or(|d| !d.cooperative || d.running || !d.yielded)
        {
            Err(self.object_error(RuntimeError::InvalidFrameState))
        } else {
            Ok(())
        }
    }
    fn finish_run_step(
        &mut self,
        result: Result<invocation::InvocationProgress, EnvironmentError>,
    ) -> Result<RunProgress, EnvironmentError> {
        match result {
            Ok(invocation::InvocationProgress::Pending) => {
                self.runtime.driver.as_mut().unwrap().running = false;
                Ok(RunProgress::Pending)
            }
            Ok(invocation::InvocationProgress::Yielded(values)) => {
                let driver = self.runtime.driver.as_mut().unwrap();
                driver.running = false;
                driver.yielded = true;
                Ok(RunProgress::Yielded(values))
            }
            finished => {
                let finished = finished.map(|progress| match progress {
                    invocation::InvocationProgress::Returned(values) => values,
                    _ => unreachable!(),
                });
                self.end_driver(&finished);
                self.finish_run_report(&finished);
                finished.map(RunProgress::Returned)
            }
        }
    }
    /// Request a host handoff from a currently running native callback.
    /// Return the resulting error from the callback without catching it.
    pub fn yield_current(&mut self, values: &[u128]) -> EnvironmentError {
        let allowed = self.runtime.driver.as_ref().is_some_and(|d| {
            d.cooperative
                && d.running
                && d.nonyieldable_depth == 0
                && d.invocations
                    .last()
                    .is_some_and(|i| i.is_native_callback() && !i.has_yield_request())
        });
        if !allowed {
            return self.object_error(RuntimeError::InvalidFrameState);
        }
        if let Err(error) = self.values(values) {
            return error;
        }
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .last_mut()
            .unwrap()
            .yield_request = Some(values.to_vec());
        EnvironmentError::architectural_fault(invocation::LUA_NATIVE_YIELD)
    }
    /// Reenter an active run, preserving registers and sharing all its limits.
    /// LuaJIT gets a fresh C-frame result-count context; its caller's context is
    /// restored on success or failure. Internal metamethod calls share it instead.
    pub fn call_function(
        &mut self,
        callable: u128,
        arguments: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        if self.runtime.driver.as_ref().is_none_or(|d| {
            d.cooperative && !d.running
                || d.invocations.last().is_some_and(|i| i.has_yield_request())
        }) {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        self.invoke_c_frame(callable, arguments)
    }
    fn register(
        &mut self,
        r: architectura_core::RegisterDesc,
        value: u64,
    ) -> Result<(), EnvironmentError> {
        self.inner
            .write_register(
                r,
                &BitVector::from_u64(value, 64).unwrap(),
                RegisterWritePolicy::Default,
            )
            .map(|_| ())
    }
    pub(super) fn step(&mut self) -> Result<(), EnvironmentError> {
        let d = self.runtime.driver.as_mut().unwrap();
        if d.stats.instructions >= d.config.instructions {
            return Err(self.object_error(RuntimeError::InstructionLimit));
        }
        d.stats.instructions += 1;
        Ok(())
    }
    fn values(&mut self, values: &[u128]) -> Result<(), EnvironmentError> {
        if values.len()
            > self
                .runtime
                .driver
                .as_ref()
                .unwrap()
                .config
                .values_per_frame
        {
            return Err(self.object_error(RuntimeError::ValueLimit));
        }
        for &v in values {
            self.runtime
                .heap
                .validate(v)
                .map_err(|e| self.object_error(e))?;
        }
        Ok(())
    }
    pub(super) fn invoke(
        &mut self,
        callable: u128,
        arguments: &[u128],
        link: u64,
    ) -> Result<Vec<u128>, EnvironmentError> {
        self.invoke_at_depth(callable, arguments, link, false, false)
    }
    fn function(&mut self, prototype: usize) -> Result<Arc<LuaFunction>, EnvironmentError> {
        if let Some(f) = self
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .functions
            .get(&prototype)
        {
            return Ok(Arc::clone(f));
        }
        let d = self.runtime.driver.as_ref().unwrap();
        let limits = architectura_core::ResourceLimits {
            decode_rows: d.config.decoded_rows.saturating_sub(d.decoded_rows) as u64,
            ..architectura_core::ResourceLimits::STANDARD
        };
        let function = match self.runtime.restored_snapshots.get(&prototype) {
            Some(snapshot) => match snapshot.header_word {
                Some(header) => self
                    .runtime
                    .module
                    .decode_function_restored_with_header_and_limits(
                        prototype,
                        header,
                        &snapshot.trace_starts,
                        &limits,
                    ),
                None => self.runtime.module.decode_function_restored_with_limits(
                    prototype,
                    &snapshot.trace_starts,
                    &limits,
                ),
            },
            None => self
                .runtime
                .module
                .decode_function_with_limits(prototype, &limits),
        }
        .map_err(|e| EnvironmentError::failure("Lua function admission", e.to_string()))?;
        let d = self.runtime.driver.as_mut().unwrap();
        if function.instructions().len() > d.config.decoded_rows.saturating_sub(d.decoded_rows) {
            return Err(EnvironmentError::failure(
                "Lua function admission",
                "decoded-row budget exhausted",
            ));
        }
        d.decoded_rows += function.instructions().len();
        let f = Arc::new(function);
        d.functions.insert(prototype, Arc::clone(&f));
        Ok(f)
    }
    pub(super) fn owns_frame_service(i: OpaqueInvocation<'_>) -> bool {
        (i.descriptor.identity.revision == 1
            && i.descriptor.identity.name.as_str() == "lua.runtime.tailcall")
            || (i.descriptor.identity.revision == 0
                && matches!(
                    i.descriptor.identity.name.as_str(),
                    "lua.runtime.call"
                        | "lua.runtime.jit.isnext"
                        | "lua.runtime.jit.iter_step"
                        | "lua.runtime.return"
                        | "lua.runtime.vararg"
                        | "lua.runtime.vararg.prepare"
                        | "lua.runtime.frame.range_count"
                        | "lua.runtime.frame.restore_top"
                        | "lua.runtime.table.store_range"
                ))
    }
    fn frame(&mut self, frame: u64, prototype: usize) -> Result<&mut Frame, EnvironmentError> {
        self.runtime
            .active(frame, prototype)
            .map_err(|e| self.object_error(e))?;
        if self.runtime.driver.as_ref().is_none_or(|d| {
            d.frames
                .get(&frame)
                .is_none_or(|f| f.prototype != prototype)
        }) {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        Ok(self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&frame)
            .unwrap())
    }
    fn range(
        &mut self,
        frame: u64,
        address: u64,
        count: u64,
        multiple: bool,
    ) -> Result<(usize, usize), EnvironmentError> {
        let first = address
            .checked_sub(frame)
            .filter(|n| n % 16 == 0)
            .and_then(|n| usize::try_from(n / 16).ok())
            .ok_or_else(|| self.object_error(RuntimeError::InvalidFrameState))?;
        let d = self.runtime.driver.as_ref().unwrap();
        let f = &d.frames[&frame];
        let n = if multiple {
            usize::try_from(count)
                .ok()
                .and_then(|n| n.checked_add(d.multres))
        } else if count == crate::lua::calls::OPEN {
            f.top.checked_sub(first)
        } else {
            usize::try_from(count).ok()
        };
        let n = n
            .filter(|&n| {
                first <= d.config.values_per_frame && n <= d.config.values_per_frame - first
            })
            .ok_or_else(|| self.object_error(RuntimeError::ValueLimit))?;
        Ok((first, n))
    }
    fn collect(
        &mut self,
        frame: u64,
        address: u64,
        count: u64,
        multiple: bool,
    ) -> Result<Vec<u128>, EnvironmentError> {
        let (first, n) = self.range(frame, address, count, multiple)?;
        (0..n)
            .map(|i| self.read_slot(frame + (first + i) as u64 * 16))
            .collect()
    }
    pub(super) fn write_slot(&mut self, address: u64, value: u128) -> Result<(), EnvironmentError> {
        self.inner
            .store_memory(
                &BitVector::from_u64(address, 64).unwrap(),
                &BitVector::from_u128(value, 128).unwrap(),
                &architectura_core::MemoryAccessRequest::new(
                    crate::lua::LUA_STATE_SPACE,
                    64,
                    128,
                    8,
                    architectura_core::MemoryEndian::Little,
                ),
            )
            .map(|_| ())?;
        self.note_gc_slot(address);
        Ok(())
    }
    pub(super) fn scope_gc_top(&mut self, frame: u64, top: usize) {
        if let Some(active) = self
            .runtime
            .driver
            .as_mut()
            .and_then(|d| d.frames.get_mut(&frame))
        {
            active.gc_top = top;
        }
    }
    fn set_multres(&mut self, count: usize) {
        if self.runtime.module.header().version.is_luajit() {
            self.runtime.driver.as_mut().unwrap().multres = count;
        }
    }
    pub(super) fn concat_top(
        &mut self,
        frame: u64,
        prototype: usize,
        top: usize,
    ) -> Result<(), EnvironmentError> {
        if self.runtime.driver.is_some() {
            let v = self.runtime.module.header().version;
            let f = self.frame(frame, prototype)?;
            if matches!(
                v,
                flua::Version::Lua52 | flua::Version::Lua53 | flua::Version::Lua54
            ) {
                f.top = top;
            }
        }
        Ok(())
    }
    pub(super) fn finish_concat(
        &mut self,
        frame: u64,
        prototype: usize,
    ) -> Result<(), EnvironmentError> {
        let size = self
            .runtime
            .module
            .prototypes()
            .get(prototype)
            .ok_or_else(|| self.object_error(RuntimeError::InvalidActivation))?
            .max_stack_size;
        if matches!(
            self.runtime.module.header().version,
            flua::Version::Lua52 | flua::Version::Lua53
        ) {
            self.concat_top(frame, prototype, usize::from(size))?;
        }
        Ok(())
    }
    fn deliver(
        &mut self,
        frame: u64,
        prototype: usize,
        address: u64,
        wanted: u64,
        values: &[u128],
    ) -> Result<(), EnvironmentError> {
        let version = self.runtime.module.header().version;
        let n = if wanted == crate::lua::calls::OPEN {
            values.len()
        } else {
            usize::try_from(wanted).map_err(|_| self.object_error(RuntimeError::ValueLimit))?
        };
        let copied = if version.is_luajit() {
            n.max(values.len())
        } else {
            n
        };
        let (first, _) = self.range(frame, address, copied as u64, false)?;
        for i in 0..copied {
            self.write_slot(address + i as u64 * 16, values.get(i).copied().unwrap_or(0))?;
            // Keep the committed result prefix rooted if a later store refuses
            // delivery, even after outgoing arguments died.
            let active = self
                .runtime
                .driver
                .as_mut()
                .unwrap()
                .frames
                .get_mut(&frame)
                .unwrap();
            active.gc_top = active.gc_top.max(first + i + 1);
        }
        let size = usize::from(self.runtime.module.prototypes()[prototype].max_stack_size);
        let f = self.frame(frame, prototype)?;
        f.top = if version.is_luajit() {
            size.max(first + n)
        } else if version == flua::Version::Lua54 || wanted == crate::lua::calls::OPEN {
            first + n
        } else {
            size
        };
        f.gc_top = f.top;
        Ok(())
    }
    fn store_table_range(
        &mut self,
        frame: u64,
        table: u128,
        source: u64,
        first: u64,
        count: u64,
        options: u64,
    ) -> Result<(), EnvironmentError> {
        if !matches!(options, 0 | 4 | 11) {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        self.runtime
            .heap
            .validate(table)
            .map_err(|e| self.object_error(e))?;
        if table >> 64 != 5 {
            return Err(self.object_error(RuntimeError::TypeError));
        }
        let (_, n) = self.range(frame, source, count, false)?;
        if n == 0 {
            if options == 0 {
                // Lua 5.4 grows the array to C + EXTRAARG*256 + n even when
                // no values follow the table in an open SETLIST.
                let last = first
                    .checked_sub(1)
                    .filter(|&last| last <= u64::from(u32::MAX))
                    .ok_or_else(|| self.object_error(RuntimeError::TableOverflow))?;
                let capacity = usize::try_from(last)
                    .map_err(|_| self.object_error(RuntimeError::TableSlotLimit))?;
                self.runtime
                    .heap
                    .ensure_table_array_capacity(table, capacity)
                    .map_err(|e| self.object_error(e))?;
            }
            return Ok(());
        }
        let signed = options & 2 != 0;
        let start = if signed {
            first as u32 as i32 as i64
        } else {
            i64::try_from(first).map_err(|_| self.object_error(RuntimeError::TableOverflow))?
        };
        let end = start
            .checked_add(n as i64 - 1)
            .ok_or_else(|| self.object_error(RuntimeError::TableOverflow))?;
        let limit = if options & 8 != 0 {
            1 << 27
        } else if options & 4 != 0 {
            i64::from(i32::MAX)
        } else {
            i64::from(u32::MAX)
        };
        if end > limit || (!signed && start < 0) {
            return Err(self.object_error(RuntimeError::TableOverflow));
        }
        if options == 0 {
            let capacity = usize::try_from(end)
                .map_err(|_| self.object_error(RuntimeError::TableSlotLimit))?;
            self.runtime
                .heap
                .ensure_table_array_capacity(table, capacity)
                .map_err(|e| self.object_error(e))?;
        }
        for index in 0..n {
            let offset = if options & 1 != 0 {
                index
            } else {
                n - 1 - index
            };
            let value = self.read_slot(source + offset as u64 * 16)?;
            let key = if signed {
                (first as u32).wrapping_add(offset as u32) as i32 as i64
            } else {
                start + offset as i64
            };
            self.runtime
                .heap
                .raw_set(
                    table,
                    crate::lua::INTEGER_TAG | u128::from(key as u64),
                    value,
                )
                .map_err(|e| self.object_error(e))?;
        }
        Ok(())
    }
    fn jit_iterator_service(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        // This marker is private to the abstract frame. The native VM uses
        // LJ_KEYINDEX in a 64-bit tagged slot; the cursor binding owns its
        // array/hash meaning, while other bytecodes must not consume it.
        let args = i.arguments;
        let prepare = i.descriptor.identity.name == "lua.runtime.jit.isnext";
        let widths: &[u16] = if prepare {
            &[64, 64, 64, 64, 128, 128, 128]
        } else {
            &[64, 64, 64, 128]
        };
        if args.len() != widths.len() || args.iter().zip(widths).any(|(v, &w)| v.bits() != w) {
            return Err(EnvironmentError::failure(
                "LuaJIT iterator service",
                "invalid argument shape",
            ));
        }
        let value = |n: usize| u128::from(args[n].low_u64()) | u128::from(args[n].limbs()[1]) << 64;
        let frame = args[0].low_u64();
        let prototype = usize::try_from(args[1].low_u64())
            .map_err(|_| self.object_error(RuntimeError::InvalidActivation))?;
        let pc = args[2].low_u64();
        self.frame(frame, prototype)?;
        if prepare {
            let target = args[3].low_u64();
            let generator = value(4);
            let state = value(5);
            let control = value(6);
            let patch = (prototype, pc);
            let specialized = !self.luajit_iter_patches.contains(&patch)
                && self.luajit_table_cursor.is_some()
                && self.luajit_next_functions.contains(&generator)
                && state >> 64 == 5
                && control == 0;
            if specialized {
                self.runtime
                    .heap
                    .validate(state)
                    .map_err(|e| self.object_error(e))?;
                let control_address = frame
                    .checked_add(
                        u64::from(
                            self.runtime.driver.as_ref().unwrap().frames[&frame]
                                .activation
                                .function
                                .instruction_at(pc)
                                .unwrap()
                                .instruction()
                                .a()
                                .unwrap()
                                - 1,
                        ) * 16,
                    )
                    .ok_or_else(|| self.object_error(RuntimeError::AddressOverflow))?;
                self.write_slot(control_address, JIT_CURSOR_TAG)?;
                self.frame(frame, prototype)?
                    .jit_iter_cursors
                    .insert(target, 0);
            } else {
                self.luajit_iter_patches.insert(patch);
                self.frame(frame, prototype)?
                    .jit_iter_cursors
                    .remove(&target);
            }
            return Ok(vec![]);
        }
        let state = value(3);
        let cursor = self
            .frame(frame, prototype)?
            .jit_iter_cursors
            .get(&pc)
            .copied();
        let cursor = cursor.ok_or_else(|| self.object_error(RuntimeError::InvalidFrameState))?;
        let a = self.runtime.driver.as_ref().unwrap().frames[&frame]
            .activation
            .function
            .instruction_at(pc)
            .unwrap()
            .instruction()
            .a()
            .unwrap();
        let control_address = frame + u64::from(a - 1) * 16;
        if self.read_internal_slot(control_address)? != JIT_CURSOR_TAG | u128::from(cursor) {
            return Err(EnvironmentError::unsupported(
                "LuaJIT ITERN cursor",
                "loop body changed the native iterator control slot",
            ));
        }
        let result = self.luajit_table_cursor.as_mut().ok_or_else(|| {
            EnvironmentError::unsupported("LuaJIT ITERN cursor", "target traversal is not bound")
        })?(&self.runtime.heap, state, cursor)?;
        if let Some((next, key, value)) = result {
            if next <= cursor || key == 0 || value == 0 {
                return Err(EnvironmentError::failure(
                    "LuaJIT ITERN cursor",
                    "binding returned an invalid successor",
                ));
            }
            self.runtime
                .heap
                .validate(key)
                .and_then(|()| self.runtime.heap.validate(value))
                .map_err(|e| self.object_error(e))?;
            if self.runtime.heap.raw_get(state, key).ok() != Some(value) {
                return Err(EnvironmentError::failure(
                    "LuaJIT ITERN cursor",
                    "binding returned a missing or mismatched table entry",
                ));
            }
            self.write_slot(control_address, JIT_CURSOR_TAG | u128::from(next))?;
            self.frame(frame, prototype)?
                .jit_iter_cursors
                .insert(pc, next);
            Ok(vec![
                BitVector::from_u128(1, 128).unwrap(),
                BitVector::from_u128(key, 128).unwrap(),
                BitVector::from_u128(value, 128).unwrap(),
            ])
        } else {
            Ok(vec![
                BitVector::from_u128(0, 128).unwrap(),
                BitVector::from_u128(0, 128).unwrap(),
                BitVector::from_u128(0, 128).unwrap(),
            ])
        }
    }

    pub(super) fn frame_service(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Option<Result<Vec<BitVector>, EnvironmentError>> {
        if !Self::owns_frame_service(i) {
            return None;
        }
        if matches!(
            i.descriptor.identity.name.as_str(),
            "lua.runtime.jit.isnext" | "lua.runtime.jit.iter_step"
        ) {
            return Some(self.jit_iterator_service(i));
        }
        if matches!(
            i.descriptor.identity.name.as_str(),
            "lua.runtime.call" | "lua.runtime.tailcall"
        ) {
            return Some(self.run_frame_call(i));
        }
        Some((|| {
            let args = i.arguments;
            let name = i.descriptor.identity.name.as_str();
            let widths: &[u16] = match name {
                "lua.runtime.return" => &[64, 64, 64, 64, 64, 64],
                "lua.runtime.vararg" => &[64, 64, 64, 64],
                "lua.runtime.frame.range_count" => &[64, 64, 64, 64, 64],
                "lua.runtime.table.store_range" => &[64, 64, 128, 64, 64, 64, 64],
                _ => &[64, 64],
            };
            if args.len() != widths.len() || args.iter().zip(widths).any(|(v, &w)| v.bits() != w) {
                return Err(EnvironmentError::failure(
                    "Lua frame service",
                    "invalid argument shape",
                ));
            }
            let get = |n: usize| args[n].low_u64();
            let frame = get(0);
            let prototype = usize::try_from(get(1))
                .map_err(|_| self.object_error(RuntimeError::InvalidActivation))?;
            self.frame(frame, prototype)?;
            match name {
                "lua.runtime.frame.range_count" => {
                    if get(4) > 1 {
                        return Err(self.object_error(RuntimeError::InvalidFrameState));
                    }
                    let (_, count) = self.range(frame, get(2), get(3), get(4) != 0)?;
                    return Ok(vec![BitVector::from_u64(count as u64, 64).unwrap()]);
                }
                "lua.runtime.frame.restore_top" => {
                    let size =
                        usize::from(self.runtime.module.prototypes()[prototype].max_stack_size);
                    self.frame(frame, prototype)?.top = size;
                }
                "lua.runtime.table.store_range" => {
                    let table = u128::from(get(2)) | u128::from(args[2].limbs()[1]) << 64;
                    self.store_table_range(frame, table, get(3), get(4), get(5), get(6))?;
                }
                "lua.runtime.return" => {
                    let (first, count) = self.range(frame, get(2), get(3), get(4) != 0)?;
                    // Publish before result loads/copies, including continuation
                    // returns. Padding/truncation never changes the actual count.
                    self.set_multres(count);
                    let values = self.collect(frame, get(2), count as u64, false)?;
                    self.frame(frame, prototype)?.completion = Some(Completion::Returned(values));
                    if self.runtime.module.header().version == flua::Version::Lua54 {
                        self.scope_gc_top(frame, first + count);
                    }
                    if get(5) != 0 {
                        let closed = if self.runtime.module.header().version == flua::Version::Lua54
                        {
                            self.close_return_scope(frame, prototype)
                        } else {
                            self.close_upvalues(frame, prototype, 0)
                        };
                        if let Err(error) = closed {
                            self.frame(frame, prototype)?.completion = None;
                            return Err(error);
                        }
                    }
                }
                "lua.runtime.vararg" => {
                    let values = self.frame(frame, prototype)?.varargs.clone();
                    let wanted = get(3);
                    let n = if wanted == crate::lua::calls::OPEN {
                        values.len() as u64
                    } else {
                        wanted
                    };
                    let (first, count) = self.range(frame, get(2), n, false)?;
                    if wanted == crate::lua::calls::OPEN {
                        self.set_multres(values.len());
                    }
                    for index in 0..count {
                        self.write_slot(
                            get(2) + index as u64 * 16,
                            values.get(index).copied().unwrap_or(0),
                        )?;
                    }
                    if wanted == crate::lua::calls::OPEN
                        && !self.runtime.module.header().version.is_luajit()
                    {
                        self.frame(frame, prototype)?.top = first + count;
                    }
                }
                "lua.runtime.vararg.prepare" => {
                    let fixed = usize::from(self.runtime.module.prototypes()[prototype].num_params);
                    let active = self.frame(frame, prototype)?;
                    active.top = fixed;
                    active.prepared = true;
                }
                _ => {
                    self.frame(frame, prototype)?.prepared = true;
                }
            }
            Ok(vec![])
        })())
    }
}
