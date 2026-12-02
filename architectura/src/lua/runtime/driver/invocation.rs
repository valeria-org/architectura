//! Owned invocation bookkeeping, independent of a Rust callback's stack frame.
use super::activation::ActivationStep;
use super::call_service::{CallInputs, CallPreparation, CallRequest};
use super::instruction::ServiceRequest;
use super::*;
use crate::reference::OpaqueEnvironment;

pub(super) const LUA_NATIVE_YIELD: architectura_core::FaultKind =
    architectura_core::FaultKind::software("LUA_NATIVE_YIELD");

enum InvocationPhase {
    Resolve,
    Lua,
    Protected { saved_site: Option<ErrorSite> },
    ProtectedFinished,
    Pairs { saved_site: Option<ErrorSite> },
    PairsFinished,
    Native { saved_site: Option<ErrorSite> },
    NativeYielded,
    Completing,
}

struct PendingCall {
    call: CallRequest,
    service: Box<ServiceRequest>,
}

struct PendingMetamethodCall {
    service: Box<ServiceRequest>,
    result: super::super::environment::MetamethodResult,
}

struct PendingScopeClose {
    service: Box<ServiceRequest>,
    close: super::super::environment::DeferredScopeClose,
}

enum ConcatContinuation {
    Finished(u128),
    Invoke(super::super::environment::DeferredMetamethod),
}

enum InvocationWork {
    Continue,
    Invoke(CallInputs),
    Yield(Vec<u128>),
    Finish(Result<Vec<u128>, EnvironmentError>),
}

pub(super) enum InvocationProgress {
    Pending,
    Yielded(Vec<u128>),
    Returned(Vec<u128>),
}

/// One logical invocation, including native tail calls that reuse Lua depth.
/// Its input/return ownership, saved registers and error state belong to the
/// driver stack. Ordinary Lua calls are scheduled from these records; native
/// callbacks, metamethods, protected calls, and cleanup still run synchronously.
pub(super) struct InvocationContinuation {
    pub(super) frame: u64,
    callable: u128,
    pub(super) arguments: Vec<u128>,
    link: u64,
    reuse_native: bool,
    pub(super) roots: InvocationRoots,
    saved_frame: BitVector,
    saved_link: BitVector,
    saved_propagation: Option<protected::SavedPropagation>,
    saved_failure: Option<RunFailureReport>,
    saved_multres: Option<usize>,
    phase: InvocationPhase,
    pending_call: Option<PendingCall>,
    pending_metamethod: Option<PendingMetamethodCall>,
    pending_scope_close: Option<PendingScopeClose>,
    pending_resume_call: Option<CallInputs>,
    pub(super) yield_request: Option<Vec<u128>>,
    yielded_values: Option<Vec<u128>>,
    result: Option<Result<Vec<u128>, EnvironmentError>>,
}

impl InvocationContinuation {
    pub(super) fn gc_roots(&self, roots: &mut Vec<u128>) {
        roots.extend(self.roots.current.iter().chain(&self.roots.host).copied());
        if let Some(values) = &self.yield_request {
            roots.extend(values.iter().copied());
        }
        if let Some(values) = &self.yielded_values {
            roots.extend(values.iter().copied());
        }
        if let Some(result) = &self.result {
            match result {
                Ok(values) => roots.extend(values.iter().copied()),
                Err(error) => super::super::gc::error_roots(error, roots),
            }
        }
        if let Some(call) = &self.pending_resume_call {
            roots.push(call.callable);
            roots.extend(call.arguments.iter().copied());
        }
        if let Some(pending) = &self.pending_scope_close {
            roots.push(pending.close.callable);
            roots.extend(pending.close.arguments);
            if let Some(previous) = &pending.close.previous {
                roots.extend(super::super::gc::failure_roots(previous));
            }
        }
    }
    pub(super) fn is_native_callback(&self) -> bool {
        matches!(self.phase, InvocationPhase::Native { .. })
    }
    pub(super) fn has_yield_request(&self) -> bool {
        self.yield_request.is_some()
    }
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(in crate::lua::runtime) fn current_native_callable(&self) -> Option<u128> {
        let current = self.runtime.driver.as_ref()?.invocations.last()?;
        current.is_native_callback().then_some(current.callable)
    }
    pub(super) fn invoke_at_depth(
        &mut self,
        callable: u128,
        arguments: &[u128],
        link: u64,
        reuse_native: bool,
        guest: bool,
    ) -> Result<Vec<u128>, EnvironmentError> {
        let base = self.runtime.driver.as_ref().unwrap().invocations.len();
        self.admit_invocation(callable, arguments, link, reuse_native, guest)?;
        self.runtime.driver.as_mut().unwrap().nonyieldable_depth += 1;
        let result = self.drive_invocations_until(base, None);
        self.runtime.driver.as_mut().unwrap().nonyieldable_depth -= 1;
        match result? {
            InvocationProgress::Returned(values) => Ok(values),
            _ => Err(self.object_error(RuntimeError::InvalidFrameState)),
        }
    }

    /// A native API call owns its separate LuaJIT result-count context until
    /// this invocation completes, including reentrant callbacks and handlers.
    pub(super) fn invoke_c_frame(
        &mut self,
        callable: u128,
        arguments: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        let base = self.runtime.driver.as_ref().unwrap().invocations.len();
        let saved = self.runtime.driver.as_ref().unwrap().multres;
        self.runtime.driver.as_mut().unwrap().multres = 0;
        if let Err(error) = self.admit_invocation(callable, arguments, 0, false, false) {
            self.runtime.driver.as_mut().unwrap().multres = saved;
            return Err(error);
        }
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .last_mut()
            .unwrap()
            .saved_multres = Some(saved);
        self.runtime.driver.as_mut().unwrap().nonyieldable_depth += 1;
        let result = self.drive_invocations_until(base, None);
        self.runtime.driver.as_mut().unwrap().nonyieldable_depth -= 1;
        match result? {
            InvocationProgress::Returned(values) => Ok(values),
            _ => Err(self.object_error(RuntimeError::InvalidFrameState)),
        }
    }

    pub(super) fn admit_invocation(
        &mut self,
        callable: u128,
        arguments: &[u128],
        link: u64,
        reuse_native: bool,
        guest: bool,
    ) -> Result<(), EnvironmentError> {
        debug_assert!(!reuse_native || callable >> 64 == 7);
        self.values(arguments)?;
        let saved_frame = self.inner.read_register(LUA_FRAME)?;
        let saved_link = self.inner.read_register(LUA_LINK)?;
        let saved_propagation = self.save_propagation();
        self.begin_raised_error();
        let d = self.runtime.driver.as_mut().unwrap();
        if !reuse_native && d.depth >= d.config.call_depth {
            return Err(self.object_error(RuntimeError::CallDepthLimit));
        }
        if !reuse_native {
            d.depth += 1;
        }
        d.stats.peak_depth = d.stats.peak_depth.max(d.depth);
        let frame =
            d.config.frame_base + (d.depth as u64 - 1) * d.config.values_per_frame as u64 * 16;
        let saved_failure = self.runtime.last_failure.take();
        self.retain_failure_roots(saved_failure.as_ref());
        self.retain_propagation(saved_propagation.as_ref());
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .push(InvocationContinuation {
                frame,
                callable,
                arguments: arguments.to_vec(),
                link,
                reuse_native,
                roots: InvocationRoots {
                    current: arguments
                        .iter()
                        .copied()
                        .chain(std::iter::once(callable))
                        .collect(),
                    host: if guest {
                        vec![]
                    } else {
                        arguments
                            .iter()
                            .copied()
                            .chain(std::iter::once(callable))
                            .collect()
                    },
                    guest,
                },
                saved_frame,
                saved_link,
                saved_propagation,
                saved_failure,
                saved_multres: None,
                phase: InvocationPhase::Resolve,
                pending_call: None,
                pending_metamethod: None,
                pending_scope_close: None,
                pending_resume_call: None,
                yield_request: None,
                yielded_values: None,
                result: None,
            });
        Ok(())
    }

    /// A nested synchronous callback invocation stops at its own stack base.
    /// Only the loop that admitted a Lua callee consumes its parent's call
    /// continuation, so native reentry cannot steal an unrelated result.
    pub(super) fn drive_invocations_until(
        &mut self,
        base: usize,
        quantum: Option<u64>,
    ) -> Result<InvocationProgress, EnvironmentError> {
        let mut steps = 0;
        loop {
            if quantum.is_some_and(|limit| steps >= limit) {
                return Ok(InvocationProgress::Pending);
            }
            steps += 1;
            let work = match self.advance_invocation() {
                Ok(work) => work,
                Err(error) => InvocationWork::Finish(Err(error)),
            };
            match work {
                InvocationWork::Continue => {}
                InvocationWork::Yield(values) => return Ok(InvocationProgress::Yielded(values)),
                InvocationWork::Invoke(inputs) => {
                    if let Err(error) = self.admit_invocation(
                        inputs.callable,
                        &inputs.arguments,
                        inputs.link,
                        inputs.reuse_native,
                        true,
                    ) {
                        self.complete_pending_call(Err(error))?;
                    }
                }
                InvocationWork::Finish(result) => {
                    let result = self.complete_invocation(result);
                    if self.runtime.driver.as_ref().unwrap().invocations.len() == base {
                        return result.map(InvocationProgress::Returned);
                    }
                    self.complete_pending_call(result)?;
                }
            }
        }
    }

    pub(super) fn resume_native_invocation(
        &mut self,
        result: Result<Vec<u128>, EnvironmentError>,
    ) -> Result<Option<Vec<u128>>, EnvironmentError> {
        let driver = self.runtime.driver.as_mut().unwrap();
        let active = driver.invocations.last_mut().unwrap();
        if !matches!(active.phase, InvocationPhase::NativeYielded) {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        active.yielded_values = None;
        if let Ok(values) = &result {
            self.set_multres(values.len());
        }
        let result = self.complete_invocation(result);
        if self.runtime.driver.as_ref().unwrap().invocations.is_empty() {
            return result.map(Some);
        }
        self.complete_pending_call(result)?;
        Ok(None)
    }

    fn complete_pending_call(
        &mut self,
        result: Result<Vec<u128>, EnvironmentError>,
    ) -> Result<(), EnvironmentError> {
        if let Some(pending) = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .last_mut()
            .unwrap()
            .pending_scope_close
            .take()
        {
            let close = pending.close;
            let outcome = match result {
                Ok(_) => {
                    self.runtime.last_failure = close.previous;
                    let saved_capture = std::mem::replace(&mut self.scope_close_capture, true);
                    let outcome = self.close_scope_inner(
                        close.frame,
                        close.prototype,
                        close.first,
                        None,
                        false,
                        close.keep_top,
                    );
                    self.scope_close_capture = saved_capture;
                    outcome.map(|_| ())
                }
                Err(error) => {
                    self.record_close_failure(
                        (close.frame, close.slot),
                        None,
                        close.previous,
                        vec![],
                        &error,
                    );
                    Err(error)
                }
            };
            if let Some(next) = self.deferred_scope_close.take() {
                let active = self
                    .runtime
                    .driver
                    .as_mut()
                    .unwrap()
                    .invocations
                    .last_mut()
                    .unwrap();
                active.pending_resume_call = Some(CallInputs {
                    callable: next.callable,
                    arguments: next.arguments.to_vec(),
                    link: 0,
                    reuse_native: false,
                });
                active.pending_scope_close = Some(PendingScopeClose {
                    service: pending.service,
                    close: next,
                });
                return Ok(());
            }
            if outcome.is_err()
                && pending.service.invocation().descriptor.identity.name == "lua.runtime.return"
            {
                self.frame(close.frame, close.prototype)?.completion = None;
            }
            return self.complete_instruction_service(
                *pending.service,
                super::super::environment::service_report(outcome.map(|()| vec![])),
            );
        }
        if matches!(
            self.runtime
                .driver
                .as_ref()
                .unwrap()
                .invocations
                .last()
                .unwrap()
                .phase,
            InvocationPhase::Pairs { .. }
        ) {
            let result = result.map(|mut values| {
                values.resize(3, 0);
                values.truncate(3);
                values
            });
            if let Ok(values) = &result {
                self.set_multres(values.len());
            }
            let driver = self.runtime.driver.as_mut().unwrap();
            let InvocationPhase::Pairs { saved_site } = driver.invocations.last().unwrap().phase
            else {
                unreachable!()
            };
            driver.error_site = saved_site;
            let active = driver.invocations.last_mut().unwrap();
            active.phase = InvocationPhase::PairsFinished;
            active.result = Some(result);
            return Ok(());
        }
        if let Some(pending) = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .last_mut()
            .unwrap()
            .pending_metamethod
            .take()
        {
            if let super::super::environment::MetamethodResult::Concat {
                frame,
                prototype,
                source,
                remaining,
            } = pending.result
            {
                let continuation = result.and_then(|values| {
                    self.continue_concat_metamethod(
                        frame,
                        prototype,
                        source,
                        remaining,
                        values.first().copied().unwrap_or(0),
                    )
                });
                return match continuation {
                    Ok(ConcatContinuation::Invoke(deferred)) => {
                        let active = self
                            .runtime
                            .driver
                            .as_mut()
                            .unwrap()
                            .invocations
                            .last_mut()
                            .unwrap();
                        active.pending_metamethod = Some(PendingMetamethodCall {
                            service: pending.service,
                            result: deferred.result,
                        });
                        active.pending_resume_call = Some(CallInputs {
                            callable: deferred.callable,
                            arguments: deferred.arguments,
                            link: 0,
                            reuse_native: false,
                        });
                        Ok(())
                    }
                    finished => {
                        let outputs = finished.map(|continuation| {
                            let ConcatContinuation::Finished(value) = continuation else {
                                unreachable!()
                            };
                            vec![BitVector::from_u128(value, 128).unwrap()]
                        });
                        let report = super::super::environment::service_report(outputs);
                        self.complete_instruction_service(*pending.service, report)
                    }
                };
            }
            let outputs = result.map(|values| {
                let first = values.first().copied().unwrap_or(0);
                match pending.result {
                    super::super::environment::MetamethodResult::First => {
                        vec![BitVector::from_u128(first, 128).unwrap()]
                    }
                    super::super::environment::MetamethodResult::Ignore => vec![],
                    super::super::environment::MetamethodResult::Truthy
                    | super::super::environment::MetamethodResult::NotTruthy => {
                        let truthy = first != 0 && first != FALSE_VALUE;
                        let invert = matches!(
                            pending.result,
                            super::super::environment::MetamethodResult::NotTruthy
                        );
                        vec![BitVector::from_u64(u64::from(truthy ^ invert), 1).unwrap()]
                    }
                    super::super::environment::MetamethodResult::Concat { .. } => unreachable!(),
                }
            });
            let report = super::super::environment::service_report(outputs);
            return self.complete_instruction_service(*pending.service, report);
        }
        if matches!(
            self.runtime
                .driver
                .as_ref()
                .unwrap()
                .invocations
                .last()
                .unwrap()
                .phase,
            InvocationPhase::Protected { .. }
        ) {
            let result = self
                .finish_protection(result)
                .map(|(outcome, _)| match outcome {
                    protected::ProtectedCall::Returned(values) => {
                        std::iter::once(TRUE_VALUE).chain(values).collect()
                    }
                    protected::ProtectedCall::Raised(value) => vec![FALSE_VALUE, value],
                });
            if let Ok(values) = &result {
                self.set_multres(values.len());
            }
            let driver = self.runtime.driver.as_mut().unwrap();
            let InvocationPhase::Protected { saved_site } =
                driver.invocations.last().unwrap().phase
            else {
                unreachable!()
            };
            driver.error_site = saved_site;
            let active = driver.invocations.last_mut().unwrap();
            active.phase = InvocationPhase::ProtectedFinished;
            active.result = Some(result);
            return Ok(());
        }
        let pending = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .last_mut()
            .unwrap()
            .pending_call
            .take()
            .expect("a scheduled Lua callee has an owned caller continuation");
        let frame = pending.call.frame();
        self.store_frame_call_result(pending.call, result)?;
        let report = super::super::environment::service_report(self.finish_frame_call(frame));
        self.complete_instruction_service(*pending.service, report)
    }

    fn continue_concat_metamethod(
        &mut self,
        frame: u64,
        prototype: usize,
        source: u64,
        remaining: usize,
        value: u128,
    ) -> Result<ConcatContinuation, EnvironmentError> {
        let left = source
            .checked_add((remaining as u64 - 2) * 16)
            .ok_or_else(|| self.object_error(RuntimeError::AddressOverflow))?;
        self.write_slot(left, value)?;
        let count = remaining - 1;
        let first = ((source - frame) / 16) as usize;
        self.concat_top(frame, prototype, first + count)?;
        if count == 1 {
            return self.read_slot(source).map(ConcatContinuation::Finished);
        }
        let saved_capture = self
            .metamethod_capture
            .replace(super::super::environment::MetamethodResult::First);
        let saved_deferred = self.deferred_metamethod.take();
        let result = self.concat(frame, prototype, source, count as u64);
        let deferred = self.deferred_metamethod.take();
        self.metamethod_capture = saved_capture;
        self.deferred_metamethod = saved_deferred;
        if let Some(deferred) = deferred {
            return Ok(ConcatContinuation::Invoke(deferred));
        }
        result.map(ConcatContinuation::Finished)
    }

    fn advance_invocation(&mut self) -> Result<InvocationWork, EnvironmentError> {
        let active = self
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .invocations
            .last()
            .unwrap();
        match active.phase {
            InvocationPhase::Resolve => self.resolve_invocation(),
            InvocationPhase::Lua => self.advance_lua_invocation(),
            InvocationPhase::ProtectedFinished | InvocationPhase::PairsFinished => {
                let result = self
                    .runtime
                    .driver
                    .as_mut()
                    .unwrap()
                    .invocations
                    .last_mut()
                    .unwrap()
                    .result
                    .take()
                    .unwrap();
                Ok(InvocationWork::Finish(result))
            }
            InvocationPhase::Protected { .. }
            | InvocationPhase::Pairs { .. }
            | InvocationPhase::Native { .. }
            | InvocationPhase::NativeYielded
            | InvocationPhase::Completing => {
                Err(self.object_error(RuntimeError::InvalidFrameState))
            }
        }
    }

    fn resolve_invocation(&mut self) -> Result<InvocationWork, EnvironmentError> {
        // Call resolution can insert __call arguments. Publish its complete
        // prefix even on failure, retaining the actual failing callable.
        let active = self
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .invocations
            .last()
            .unwrap();
        let (mut callable, mut arguments) = (active.callable, active.arguments.clone());
        let resolved = self.resolve_call_values(&mut callable, &mut arguments);
        let active = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .last_mut()
            .unwrap();
        active.callable = callable;
        active.arguments = arguments.clone();
        active.roots.current.clear();
        active
            .roots
            .current
            .extend(active.arguments.iter().copied());
        active.roots.current.push(callable);
        resolved?;
        let (frame, link) = (active.frame, active.link);
        if self.runtime.driver.as_ref().unwrap().cooperative
            && self.runtime.module.header().version != flua::Version::Lua51
            && let Some(&xpcall) = self.protected_callbacks.get(&callable)
        {
            return self.begin_scheduled_protection(&arguments, xpcall);
        }
        if self.runtime.driver.as_ref().unwrap().cooperative
            && self.runtime.module.header().version == flua::Version::Lua54
            && self.pairs_callbacks.contains(&callable)
            && let Some(&table) = arguments.first()
        {
            let method = self.metamethod_for(table, b"__pairs")?;
            if method != 0 {
                self.step()?;
                let driver = self.runtime.driver.as_mut().unwrap();
                let saved_site = driver.error_site.take();
                driver.invocations.last_mut().unwrap().phase =
                    InvocationPhase::Pairs { saved_site };
                return Ok(InvocationWork::Invoke(CallInputs {
                    callable: method,
                    arguments: vec![table],
                    link: 0,
                    reuse_native: false,
                }));
            }
        }
        if matches!(callable >> 64, 7 | 8) {
            self.step()?;
            let native = callable >> 64 == 7;
            let callback = if native {
                Some(self.callbacks.get(&callable).copied().ok_or_else(|| {
                    EnvironmentError::unsupported(
                        "Lua native callback",
                        "no callback binding for this handle",
                    )
                })?)
            } else {
                None
            };
            let d = self.runtime.driver.as_mut().unwrap();
            let saved_site = d.error_site.take();
            let active = d.invocations.last_mut().unwrap();
            active.phase = InvocationPhase::Native { saved_site };
            let arguments = active.arguments.clone();
            let called = if let Some(callback) = callback {
                callback(self, &arguments)
            } else {
                let binding = self.cdata_call.ok_or_else(|| {
                    EnvironmentError::unsupported(
                        "LuaJIT FFI call",
                        "cdata call requires a target FFI binding",
                    )
                })?;
                self.runtime.driver.as_mut().unwrap().nonyieldable_depth += 1;
                let result = binding(self, callable, &arguments);
                self.runtime.driver.as_mut().unwrap().nonyieldable_depth -= 1;
                result
            };
            let d = self.runtime.driver.as_mut().unwrap();
            let yield_request = d.invocations.last_mut().unwrap().yield_request.take();
            let InvocationPhase::Native { saved_site } = &d.invocations.last().unwrap().phase
            else {
                unreachable!("native callback preserves its caller's invocation");
            };
            d.error_site = *saved_site;
            if let Some(values) = yield_request {
                if matches!(&called, Err(EnvironmentError::ArchitecturalFault { kind }) if *kind == LUA_NATIVE_YIELD)
                {
                    let active = d.invocations.last_mut().unwrap();
                    active.phase = InvocationPhase::NativeYielded;
                    active.yielded_values = Some(values.clone());
                    return Ok(InvocationWork::Yield(values));
                }
                return Err(self.object_error(RuntimeError::InvalidFrameState));
            }
            let values = match called {
                Ok(values) => values,
                Err(error) => {
                    self.raised_value(&error)
                        .map_err(|e| self.object_error(e))?;
                    return Err(error);
                }
            };
            self.values(&values)?;
            self.set_multres(values.len());
            return Ok(InvocationWork::Finish(Ok(values)));
        }
        let prototype = self
            .runtime
            .closure_prototype(callable)
            .map_err(|e| self.object_error(e))?;
        let active = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .last_mut()
            .unwrap();
        active.phase = InvocationPhase::Lua;
        let arguments = active.arguments.clone();
        self.start_activation(frame, callable, prototype, &arguments, link)?;
        Ok(InvocationWork::Continue)
    }

    fn begin_scheduled_protection(
        &mut self,
        args: &[u128],
        xpcall: bool,
    ) -> Result<InvocationWork, EnvironmentError> {
        self.step()?;
        let callable = args
            .first()
            .copied()
            .ok_or_else(|| self.object_error(RuntimeError::TypeError))?;
        self.runtime
            .heap
            .validate(callable)
            .map_err(|e| self.object_error(e))?;
        let handler = if xpcall {
            let handler = args
                .get(1)
                .copied()
                .ok_or_else(|| self.object_error(RuntimeError::TypeError))?;
            Some(handler)
        } else {
            None
        };
        self.begin_protection(handler)?;
        let driver = self.runtime.driver.as_mut().unwrap();
        let saved_site = driver.error_site.take();
        driver.invocations.last_mut().unwrap().phase = InvocationPhase::Protected { saved_site };
        Ok(InvocationWork::Invoke(CallInputs {
            callable,
            arguments: args[if xpcall { 2 } else { 1 }..].to_vec(),
            link: 0,
            reuse_native: false,
        }))
    }

    fn advance_lua_invocation(&mut self) -> Result<InvocationWork, EnvironmentError> {
        if let Some(inputs) = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .last_mut()
            .unwrap()
            .pending_resume_call
            .take()
        {
            return Ok(InvocationWork::Invoke(inputs));
        }
        let frame = self
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .invocations
            .last()
            .unwrap()
            .frame;
        match self.advance_activation(frame)? {
            ActivationStep::Continue => Ok(InvocationWork::Continue),
            ActivationStep::Service(request) => {
                self.begin_instruction_service(&request)?;
                let name = request.invocation().descriptor.identity.name.as_str();
                let call = matches!(name, "lua.runtime.call" | "lua.runtime.tailcall");
                if call {
                    let result = self.prepare_frame_call(request.invocation());
                    match result {
                        Ok(CallPreparation::Complete(outputs)) => {
                            let report = super::super::environment::service_report(Ok(outputs));
                            self.complete_instruction_service(*request, report)?;
                        }
                        Ok(CallPreparation::Invoke(call)) => {
                            self.begin_frame_call(&call)?;
                            let inputs = self.take_frame_call_inputs(&call)?;
                            self.runtime
                                .driver
                                .as_mut()
                                .unwrap()
                                .invocations
                                .last_mut()
                                .unwrap()
                                .pending_call = Some(PendingCall {
                                call,
                                service: request,
                            });
                            return Ok(InvocationWork::Invoke(inputs));
                        }
                        Err(error) => {
                            let report = super::super::environment::service_report(Err(error));
                            self.complete_instruction_service(*request, report)?;
                        }
                    }
                } else {
                    let capture = self.runtime.driver.as_ref().unwrap().cooperative
                        && self.runtime.module.header().version != flua::Version::Lua51;
                    let selected = if capture {
                        match name {
                            "lua.runtime.length"
                            | "lua.runtime.concat"
                            | "lua.runtime.arithmetic.method"
                            | "lua.runtime.arithmetic.coerce"
                            | "lua.runtime.table.get"
                            | "lua.runtime.global.get" => {
                                Some(super::super::environment::MetamethodResult::First)
                            }
                            "lua.runtime.table.set" | "lua.runtime.global.set" => {
                                Some(super::super::environment::MetamethodResult::Ignore)
                            }
                            "lua.runtime.compare" => {
                                Some(super::super::environment::MetamethodResult::Truthy)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let saved_capture = std::mem::replace(&mut self.metamethod_capture, selected);
                    let saved_deferred = self.deferred_metamethod.take();
                    let close_capture = capture
                        && self.runtime.module.header().version == flua::Version::Lua54
                        && matches!(name, "lua.runtime.scope.close" | "lua.runtime.return");
                    let saved_close_capture =
                        std::mem::replace(&mut self.scope_close_capture, close_capture);
                    let saved_close = self.deferred_scope_close.take();
                    let report = self.invoke_opaque_with_effects(request.invocation());
                    let deferred = self.deferred_metamethod.take();
                    let deferred_close = self.deferred_scope_close.take();
                    self.metamethod_capture = saved_capture;
                    self.deferred_metamethod = saved_deferred;
                    self.scope_close_capture = saved_close_capture;
                    self.deferred_scope_close = saved_close;
                    if let Some(close) = deferred_close {
                        let inputs = CallInputs {
                            callable: close.callable,
                            arguments: close.arguments.to_vec(),
                            link: 0,
                            reuse_native: false,
                        };
                        self.runtime
                            .driver
                            .as_mut()
                            .unwrap()
                            .invocations
                            .last_mut()
                            .unwrap()
                            .pending_scope_close = Some(PendingScopeClose {
                            service: request,
                            close,
                        });
                        return Ok(InvocationWork::Invoke(inputs));
                    }
                    if let Some(deferred) = deferred {
                        self.runtime
                            .driver
                            .as_mut()
                            .unwrap()
                            .invocations
                            .last_mut()
                            .unwrap()
                            .pending_metamethod = Some(PendingMetamethodCall {
                            service: request,
                            result: deferred.result,
                        });
                        return Ok(InvocationWork::Invoke(CallInputs {
                            callable: deferred.callable,
                            arguments: deferred.arguments,
                            link: 0,
                            reuse_native: false,
                        }));
                    }
                    self.complete_instruction_service(*request, report)?;
                }
                Ok(InvocationWork::Continue)
            }
            ActivationStep::Complete => match self.finish_activation(frame)? {
                Completion::Returned(values) => Ok(InvocationWork::Finish(Ok(values))),
                Completion::Tail {
                    callable,
                    arguments,
                } => {
                    let d = self.runtime.driver.as_mut().unwrap();
                    d.stats.tail_calls += 1;
                    let active = d.invocations.last_mut().unwrap();
                    active.callable = callable;
                    active.arguments = arguments;
                    active.roots.guest = true;
                    active.phase = InvocationPhase::Resolve;
                    active.roots.current.clear();
                    active
                        .roots
                        .current
                        .extend(active.arguments.iter().copied());
                    active.roots.current.push(callable);
                    self.inner.write_register(
                        LUA_FRAME,
                        &active.saved_frame,
                        RegisterWritePolicy::Default,
                    )?;
                    self.inner.write_register(
                        LUA_LINK,
                        &active.saved_link,
                        RegisterWritePolicy::Default,
                    )?;
                    Ok(InvocationWork::Continue)
                }
            },
        }
    }

    fn complete_invocation(
        &mut self,
        result: Result<Vec<u128>, EnvironmentError>,
    ) -> Result<Vec<u128>, EnvironmentError> {
        let active = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .invocations
            .last_mut()
            .unwrap();
        active.phase = InvocationPhase::Completing;
        active.result = Some(result);
        // Message handlers may reenter Lua and collect. Keep both the invocation
        // and its unhandled result owned/rooted until interception completes.
        if let Some(Err(error)) = &active.result {
            let error = error.clone();
            let error = self.intercept_raised(error);
            self.runtime
                .driver
                .as_mut()
                .unwrap()
                .invocations
                .last_mut()
                .unwrap()
                .result = Some(Err(error));
        }
        let d = self.runtime.driver.as_mut().unwrap();
        let active = d.invocations.last().unwrap();
        if !active.reuse_native {
            d.depth -= 1;
        }
        let (frame, callable) = (active.frame, active.callable);
        if let Some(Err(error)) = &active.result {
            let error = error.clone();
            if self
                .runtime
                .last_failure
                .as_ref()
                .and_then(|r| r.frames.last())
                .is_none_or(|f| f.frame != frame || f.callable != callable)
            {
                self.record_failure(RunFailureFrame {
                    frame,
                    callable,
                    prototype: None,
                    phase: if matches!(callable >> 64, 7 | 8) {
                        RunFailurePhase::Native
                    } else {
                        RunFailurePhase::Setup
                    },
                    instruction: None,
                    origin: None,
                    error,
                    cleanup_errors: vec![],
                    execution: None,
                });
            }
        }
        let active = self
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .invocations
            .last()
            .unwrap();
        let restore_frame =
            self.inner
                .write_register(LUA_FRAME, &active.saved_frame, RegisterWritePolicy::Default);
        let restore_link =
            self.inner
                .write_register(LUA_LINK, &active.saved_link, RegisterWritePolicy::Default);
        let cleanup_errors: Vec<_> = [restore_frame.err(), restore_link.err()]
            .into_iter()
            .flatten()
            .collect();
        let d = self.runtime.driver.as_mut().unwrap();
        d.saved_reports.pop().unwrap();
        let mut active = d.invocations.pop().unwrap();
        if let Some(saved) = active.saved_multres {
            d.multres = saved;
        }
        let result = active.result.take().expect("the invocation is completing");
        if let Some(error) = cleanup_errors.first().cloned() {
            self.record_failure(RunFailureFrame {
                frame,
                callable,
                prototype: None,
                phase: RunFailurePhase::RegisterRestore,
                instruction: None,
                origin: None,
                error: result.as_ref().err().unwrap_or(&error).clone(),
                cleanup_errors,
                execution: None,
            });
            return Err(error);
        }
        if result.is_ok() {
            self.restore_propagation(active.saved_propagation);
            self.runtime.last_failure = active.saved_failure;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{ConcreteEnvironment, RegisterEnvironment};
    use architectura_core::RegisterDesc;

    type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;
    const CHECKS: RegisterDesc = RegisterDesc::physical(101, 255, 64);
    const STACK_MIN: RegisterDesc = RegisterDesc::physical(104, 255, 64);
    const STACK_MAX: RegisterDesc = RegisterDesc::physical(105, 255, 64);
    const GUESTS: &[&[u8]] = &[
        include_bytes!("../../../../tests/lua/fixtures/gc51.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc52.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc53.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc54.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc-luajit.luac"),
    ];
    const ITERATIVE_GUESTS: &[&[u8]] = &[
        include_bytes!("../../../../tests/lua/fixtures/iterative-call51.luac"),
        include_bytes!("../../../../tests/lua/fixtures/iterative-call52.luac"),
        include_bytes!("../../../../tests/lua/fixtures/iterative-call53.luac"),
        include_bytes!("../../../../tests/lua/fixtures/iterative-call54.luac"),
        include_bytes!("../../../../tests/lua/fixtures/iterative-call-luajit.luac"),
        include_bytes!("../../../../tests/lua/fixtures/iterative-call-luajit-fr1.luac"),
    ];
    const YIELD_RESULT_GUESTS: &[&[u8]] = &[
        include_bytes!("../../../../tests/lua/fixtures/yield-results51.luac"),
        include_bytes!("../../../../tests/lua/fixtures/yield-results52.luac"),
        include_bytes!("../../../../tests/lua/fixtures/yield-results53.luac"),
        include_bytes!("../../../../tests/lua/fixtures/yield-results54.luac"),
        include_bytes!("../../../../tests/lua/fixtures/yield-results-luajit.luac"),
    ];

    fn observe_stack(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let marker = 0_u8;
        let address = (&marker as *const u8 as usize) as u64;
        let min = e.inner.read_register(STACK_MIN)?.low_u64().min(address);
        let max = e.inner.read_register(STACK_MAX)?.low_u64().max(address);
        e.inner.write_register(
            STACK_MIN,
            &BitVector::from_u64(min, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        e.inner.write_register(
            STACK_MAX,
            &BitVector::from_u64(max, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        let count = e.inner.read_register(CHECKS)?.low_u64();
        e.inner.write_register(
            CHECKS,
            &BitVector::from_u64(count + 1, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        let driver = e.runtime.driver.as_ref().unwrap();
        assert_eq!(driver.invocations.len(), driver.frames.len() + 1);
        assert!(driver.invocations[..driver.invocations.len() - 1]
            .iter()
            .all(|i| matches!(i.phase, InvocationPhase::Lua) && i.pending_call.is_some()));
        if count == 20 || count == 40 {
            e.collect_garbage(&[])?;
        }
        Ok(vec![])
    }

    fn fail_midway(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let count = e.inner.read_register(CHECKS)?.low_u64() + 1;
        e.inner.write_register(
            CHECKS,
            &BitVector::from_u64(count, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        if count == 20 {
            let payload = e.runtime.heap.new_table().unwrap();
            return Err(e.raise(payload));
        }
        Ok(vec![])
    }

    fn yield_table(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let payload = e.runtime.heap.new_table().unwrap();
        let handoff = e.yield_current(&[payload]);
        e.collect_garbage(&[])?;
        e.runtime.heap.validate(payload).unwrap();
        Err(handoff)
    }

    fn yield_midway(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let count = e.inner.read_register(CHECKS)?.low_u64() + 1;
        e.inner.write_register(
            CHECKS,
            &BitVector::from_u64(count, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        if count == 20 {
            let payload = e.runtime.heap.new_table().unwrap();
            return Err(e.yield_current(&[payload]));
        }
        Ok(vec![])
    }

    fn nested_yield(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        Err(e.yield_current(&[]))
    }

    fn call_nested_yielder(
        e: &mut Env<'_, '_>,
        arguments: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        let error = e.call_function(arguments[0], &[]).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::InvalidFrameState));
        assert!(
            !matches!(error, EnvironmentError::ArchitecturalFault { kind } if kind == LUA_NATIVE_YIELD)
        );
        Ok(vec![crate::lua::TRUE_VALUE])
    }

    fn swallow_yield(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let _ = e.yield_current(&[crate::lua::TRUE_VALUE]);
        Ok(vec![])
    }

    fn return_empty(_: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        Ok(vec![])
    }

    fn yield_then_try_reentry(
        e: &mut Env<'_, '_>,
        arguments: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        let payload = e.runtime.heap.new_table().unwrap();
        let handoff = e.yield_current(&[payload]);
        assert!(e.call_function(arguments[0], &[]).is_err());
        e.collect_garbage(&[])?;
        e.runtime.heap.validate(payload).unwrap();
        Err(handoff)
    }

    #[test]
    fn pending_yield_belongs_to_its_native_invocation_during_reentry() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let inner = e.register_native(return_empty).unwrap();
            let outer = e.register_native(yield_then_try_reentry).unwrap();
            let yielded = e
                .start_run(outer, &[inner], RunConfig::default(), 1)
                .unwrap();
            let RunProgress::Yielded(values) = yielded else {
                panic!("outer callback must retain its yield request");
            };
            assert_eq!(values.len(), 1);
            e.collect_garbage(&[]).unwrap();
            e.runtime.heap.validate(values[0]).unwrap();
            assert_eq!(
                e.resume_yielded(&[crate::lua::TRUE_VALUE], 1).unwrap(),
                RunProgress::Returned(vec![crate::lua::TRUE_VALUE])
            );
        }
    }

    fn yield_result(
        e: &mut Env<'_, '_>,
        arguments: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        assert_eq!(arguments, &[crate::lua::NIL_VALUE]);
        Err(e.yield_current(&[crate::lua::TRUE_VALUE]))
    }

    fn return_three(
        _: &mut Env<'_, '_>,
        arguments: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        assert_eq!(arguments, &[crate::lua::NIL_VALUE]);
        Ok(vec![
            crate::lua::TRUE_VALUE,
            crate::lua::NIL_VALUE,
            crate::lua::FALSE_VALUE,
        ])
    }

    #[test]
    fn resumed_native_results_keep_nil_holes_and_luajit_result_count() {
        for &bytes in YIELD_RESULT_GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(yield_result).unwrap();
            let next = e.runtime.heap.intern(b"next").unwrap();
            let mut head = 0;
            for _ in 0..40 {
                let node = e.runtime.heap.new_table().unwrap();
                e.runtime.heap.raw_set(node, next, head).unwrap();
                head = node;
            }
            let config = RunConfig {
                call_depth: 64,
                ..RunConfig::default()
            };
            let mut progress = e.start_run(root, &[callback, head], config, 16).unwrap();
            let yielded = loop {
                match progress {
                    RunProgress::Pending => progress = e.resume_run(16).unwrap(),
                    RunProgress::Yielded(values) => break values,
                    RunProgress::Returned(_) => panic!("native callback must yield"),
                }
            };
            assert_eq!(yielded, vec![crate::lua::TRUE_VALUE]);
            assert!(e.runtime.driver.as_ref().unwrap().frames.len() >= 40);
            e.collect_garbage(&[]).unwrap();
            let resumed = [
                crate::lua::TRUE_VALUE,
                crate::lua::NIL_VALUE,
                crate::lua::FALSE_VALUE,
            ];
            let mut progress = e.resume_yielded(&resumed, 16).unwrap();
            let values = loop {
                match progress {
                    RunProgress::Pending => progress = e.resume_run(16).unwrap(),
                    RunProgress::Returned(values) => break values,
                    RunProgress::Yielded(_) => panic!("callback must yield only once"),
                }
            };
            assert_eq!(values, resumed);
            let stepped = e.runtime.last_run.unwrap();
            let direct = e.register_native(return_three).unwrap();
            assert_eq!(e.run(root, &[direct, head], config).unwrap(), resumed);
            assert_eq!(
                e.runtime.last_run.unwrap().instructions,
                stepped.instructions
            );
        }
    }

    #[test]
    fn native_yield_rejects_synchronous_reentry_and_swallowed_requests() {
        let module = crate::lua::LuaModule::parse(GUESTS[0]).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let inner = e.register_native(nested_yield).unwrap();
        let outer = e.register_native(call_nested_yielder).unwrap();
        assert_eq!(
            e.start_run(outer, &[inner], RunConfig::default(), 1)
                .unwrap(),
            RunProgress::Returned(vec![crate::lua::TRUE_VALUE])
        );
        let swallowed = e.register_native(swallow_yield).unwrap();
        assert!(e
            .start_run(swallowed, &[], RunConfig::default(), 1)
            .is_err());
        assert!(e.runtime.driver.is_none());
    }

    #[test]
    fn native_yield_handoff_roots_payload_and_accepts_resume_values() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(yield_table).unwrap();
            let yielded = e.start_run(callback, &[], RunConfig::default(), 1).unwrap();
            let RunProgress::Yielded(values) = yielded else {
                panic!("native callback must yield");
            };
            assert_eq!(values.len(), 1);
            assert!(e.resume_run(1).is_err());
            assert!(e.resume_yielded(&[u128::MAX], 1).is_err());
            e.collect_garbage(&[]).unwrap();
            e.runtime.heap.validate(values[0]).unwrap();
            assert_eq!(
                e.resume_yielded(&[crate::lua::TRUE_VALUE], 1).unwrap(),
                RunProgress::Returned(vec![crate::lua::TRUE_VALUE])
            );
            assert!(e.runtime.driver.is_none());
        }
    }

    #[test]
    fn native_yield_preserves_deep_lua_callers_across_vm_versions() {
        for &bytes in ITERATIVE_GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(yield_midway).unwrap();
            let next = e.runtime.heap.intern(b"next").unwrap();
            let mut head = 0;
            for _ in 0..40 {
                let node = e.runtime.heap.new_table().unwrap();
                e.runtime.heap.raw_set(node, next, head).unwrap();
                head = node;
            }
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            let config = RunConfig {
                call_depth: 64,
                ..RunConfig::default()
            };
            let mut progress = e.start_run(root, &[callback, head], config, 16).unwrap();
            let mut steps = 0;
            let yielded = loop {
                steps += 1;
                assert!(steps < 1_000);
                match progress {
                    RunProgress::Pending => progress = e.resume_run(16).unwrap(),
                    RunProgress::Yielded(values) => break values,
                    RunProgress::Returned(_) => panic!("deep callback must yield"),
                }
            };
            assert_eq!(yielded.len(), 1);
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 20);
            assert!(e.runtime.driver.as_ref().unwrap().frames.len() >= 20);
            e.collect_garbage(&[]).unwrap();
            e.runtime.heap.validate(yielded[0]).unwrap();
            let mut progress = e.resume_yielded(&[], 16).unwrap();
            let values = loop {
                steps += 1;
                assert!(steps < 1_000);
                match progress {
                    RunProgress::Pending => progress = e.resume_run(16).unwrap(),
                    RunProgress::Returned(values) => break values,
                    RunProgress::Yielded(_) => panic!("callback yields only once"),
                }
            };
            assert_eq!(values, vec![crate::lua::TRUE_VALUE]);
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 41);
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
        }
    }

    #[test]
    fn host_error_resume_unwinds_deep_yielded_callers_and_retains_the_value() {
        for &bytes in ITERATIVE_GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(yield_midway).unwrap();
            let next = e.runtime.heap.intern(b"next").unwrap();
            let mut head = 0;
            for _ in 0..40 {
                let node = e.runtime.heap.new_table().unwrap();
                e.runtime.heap.raw_set(node, next, head).unwrap();
                head = node;
            }
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            let config = RunConfig {
                call_depth: 64,
                ..RunConfig::default()
            };
            let mut progress = e.start_run(root, &[callback, head], config, 16).unwrap();
            loop {
                match progress {
                    RunProgress::Pending => progress = e.resume_run(16).unwrap(),
                    RunProgress::Yielded(_) => break,
                    RunProgress::Returned(_) => panic!("callback must yield"),
                }
            }
            assert!(e.resume_yielded_error(u128::MAX, 1).is_err());
            assert!(e.runtime.driver.as_ref().unwrap().yielded);
            let payload = e.runtime.heap.new_table().unwrap();
            let mut progress = e.resume_yielded_error(payload, 16);
            let error = loop {
                match progress {
                    Ok(RunProgress::Pending) => progress = e.resume_run(16),
                    Ok(RunProgress::Yielded(_)) => panic!("callback must yield only once"),
                    Ok(RunProgress::Returned(_)) => panic!("error must unwind"),
                    Err(error) => break error,
                }
            };
            assert_eq!(e.raised_value(&error).unwrap(), Some(payload));
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 20);
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
            e.collect_garbage(&[]).unwrap();
            e.runtime.heap.validate(payload).unwrap();
        }
    }

    #[test]
    fn ordinary_lua_calls_use_constant_rust_stack_across_vm_versions() {
        for &bytes in ITERATIVE_GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(observe_stack).unwrap();
            let next = e.runtime.heap.intern(b"next").unwrap();
            let mut head = 0;
            for _ in 0..40 {
                let node = e.runtime.heap.new_table().unwrap();
                e.runtime.heap.raw_set(node, next, head).unwrap();
                head = node;
            }
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            e.inner
                .set_register(STACK_MIN, BitVector::from_u64(u64::MAX, 64).unwrap())
                .unwrap();
            e.inner
                .set_register(STACK_MAX, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            let values = e
                .run(
                    root,
                    &[callback, head],
                    RunConfig {
                        call_depth: 64,
                        ..RunConfig::default()
                    },
                )
                .unwrap();
            assert_eq!(values, vec![crate::lua::TRUE_VALUE]);
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 41);
            let min = e.inner.read_register(STACK_MIN).unwrap().low_u64();
            let max = e.inner.read_register(STACK_MAX).unwrap().low_u64();
            assert!(max - min <= 1024, "Rust stack grew by {} bytes", max - min);
            assert_eq!(e.runtime.last_run.unwrap().peak_depth, 42);
            assert!(e.runtime.activations.is_empty());
        }
    }

    #[test]
    fn host_steps_pause_owned_callers_and_resume_without_replaying_bytecode() {
        for &bytes in ITERATIVE_GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(observe_stack).unwrap();
            let next = e.runtime.heap.intern(b"next").unwrap();
            let mut head = 0;
            for _ in 0..40 {
                let node = e.runtime.heap.new_table().unwrap();
                e.runtime.heap.raw_set(node, next, head).unwrap();
                head = node;
            }
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            e.inner
                .set_register(STACK_MIN, BitVector::from_u64(u64::MAX, 64).unwrap())
                .unwrap();
            e.inner
                .set_register(STACK_MAX, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            let mut progress = e
                .start_run(
                    root,
                    &[callback, head],
                    RunConfig {
                        call_depth: 64,
                        ..RunConfig::default()
                    },
                    1,
                )
                .unwrap();
            let mut pauses = 0;
            let values = loop {
                match progress {
                    RunProgress::Pending => {
                        pauses += 1;
                        assert!(pauses < 10_000);
                        let driver = e.runtime.driver.as_ref().unwrap();
                        assert!(driver.cooperative && !driver.running);
                        assert!(!driver.invocations.is_empty());
                        if pauses == 1 {
                            let instructions = driver.stats.instructions;
                            assert!(e.call_function(callback, &[]).is_err());
                            assert!(e
                                .collect_with_finalizers(&[], RunConfig::default())
                                .is_err());
                            assert_eq!(
                                e.runtime.driver.as_ref().unwrap().stats.instructions,
                                instructions
                            );
                        }
                        if pauses % 17 == 0 {
                            e.collect_garbage(&[]).unwrap();
                        }
                        progress = e.resume_run(1).unwrap();
                    }
                    RunProgress::Returned(values) => break values,
                    RunProgress::Yielded(_) => panic!("observer must not yield"),
                }
            };
            assert!(pauses > 200);
            assert_eq!(values, vec![crate::lua::TRUE_VALUE]);
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 41);
            let stepped = e.runtime.last_run.unwrap();
            assert_eq!(stepped.peak_depth, 42);
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            assert_eq!(
                e.run(
                    root,
                    &[callback, head],
                    RunConfig {
                        call_depth: 64,
                        ..RunConfig::default()
                    },
                )
                .unwrap(),
                values
            );
            let direct = e.runtime.last_run.unwrap();
            assert_eq!(direct.instructions, stepped.instructions);
            assert_eq!(direct.peak_depth, stepped.peak_depth);
            assert_eq!(direct.tail_calls, stepped.tail_calls);
        }
    }

    #[test]
    fn deep_callee_errors_unwind_all_scheduled_callers() {
        for &bytes in ITERATIVE_GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(fail_midway).unwrap();
            let next = e.runtime.heap.intern(b"next").unwrap();
            let mut head = 0;
            for _ in 0..40 {
                let node = e.runtime.heap.new_table().unwrap();
                e.runtime.heap.raw_set(node, next, head).unwrap();
                head = node;
            }
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            let error = e
                .run(
                    root,
                    &[callback, head],
                    RunConfig {
                        call_depth: 64,
                        ..RunConfig::default()
                    },
                )
                .unwrap_err();
            let payload = e.raised_value(&error).unwrap().unwrap();
            assert_eq!(payload >> 64, 5);
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 20);
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
            e.collect_garbage(&[]).unwrap();
            e.runtime.heap.validate(payload).unwrap();
        }
    }

    #[test]
    fn host_steps_unwind_paused_callers_after_a_deep_error() {
        for &bytes in ITERATIVE_GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(fail_midway).unwrap();
            let next = e.runtime.heap.intern(b"next").unwrap();
            let mut head = 0;
            for _ in 0..40 {
                let node = e.runtime.heap.new_table().unwrap();
                e.runtime.heap.raw_set(node, next, head).unwrap();
                head = node;
            }
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            let mut progress = e.start_run(
                root,
                &[callback, head],
                RunConfig {
                    call_depth: 64,
                    ..RunConfig::default()
                },
                1,
            );
            let mut pauses = 0;
            let error = loop {
                match progress {
                    Ok(RunProgress::Pending) => {
                        pauses += 1;
                        assert!(pauses < 10_000);
                        if pauses % 13 == 0 {
                            e.collect_garbage(&[]).unwrap();
                        }
                        progress = e.resume_run(1);
                    }
                    Ok(RunProgress::Returned(_)) => panic!("the native callback must raise"),
                    Ok(RunProgress::Yielded(_)) => panic!("the native callback must raise"),
                    Err(error) => break error,
                }
            };
            assert!(pauses > 100);
            let payload = e.raised_value(&error).unwrap().unwrap();
            assert_eq!(payload >> 64, 5);
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 20);
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
            e.collect_garbage(&[]).unwrap();
            e.runtime.heap.validate(payload).unwrap();
        }
    }

    #[test]
    fn stepped_run_setup_refusal_retains_run_diagnostics() {
        let module = crate::lua::LuaModule::parse(GUESTS[3]).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let root = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let error = e
            .start_run(
                root,
                &[],
                RunConfig {
                    call_depth: 0,
                    ..RunConfig::default()
                },
                1,
            )
            .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::InvalidFrameState));
        assert_eq!(e.runtime.last_failure.as_ref().unwrap().error, error);
        assert!(e.runtime.last_run.is_none());
        assert!(e.runtime.driver.is_none());
        assert!(e.runtime.activations.is_empty());
    }

    fn snapshot(e: &Env<'_, '_>) -> Vec<(u64, u128, u64, u64)> {
        let driver = e.runtime.driver.as_ref().unwrap();
        assert!(driver.invocations.len() > driver.frames.len());
        driver
            .invocations
            .iter()
            .map(|i| {
                match i.phase {
                    InvocationPhase::Lua => assert!(
                        i.arguments.is_empty(),
                        "initialized Lua parameters have no retained invocation copy"
                    ),
                    InvocationPhase::Native { .. } => {
                        assert!(i.roots.current.contains(&i.callable))
                    }
                    _ => panic!("callback ancestors are active Lua/native invocations"),
                }
                assert!(i.result.is_none());
                (
                    i.frame,
                    i.callable,
                    i.saved_frame.low_u64(),
                    i.saved_link.low_u64(),
                )
            })
            .collect()
    }
    fn echo(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        snapshot(e);
        let driver = e.runtime.driver.as_ref().unwrap();
        assert_eq!(driver.multres, 0);
        assert_eq!(driver.invocations.last().unwrap().saved_multres, Some(17));
        Ok(args.to_vec())
    }
    fn echo_failure(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        assert_eq!(e.runtime.driver.as_ref().unwrap().multres, 0);
        assert_eq!(
            e.runtime
                .driver
                .as_ref()
                .unwrap()
                .invocations
                .last()
                .unwrap()
                .saved_multres,
            Some(17)
        );
        Err(EnvironmentError::failure(
            "nested Lua native call",
            "test refusal",
        ))
    }
    fn observe(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let before = snapshot(e);
        let active = e
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .invocations
            .last()
            .unwrap();
        assert_eq!(active.arguments, args);
        assert!(matches!(
            active.phase,
            InvocationPhase::Native {
                saved_site: Some(_)
            }
        ));
        let nested = e.register_native(echo).unwrap();
        let prior_multres = e.runtime.driver.as_ref().unwrap().multres;
        e.runtime.driver.as_mut().unwrap().multres = 17;
        assert!(e.call_function(nested, &[u128::MAX]).is_err());
        assert_eq!(e.runtime.driver.as_ref().unwrap().multres, 17);
        assert_eq!(snapshot(e), before);
        assert_eq!(e.call_function(nested, args)?, args);
        assert_eq!(e.runtime.driver.as_ref().unwrap().multres, 17);
        let failing = e.register_native(echo_failure).unwrap();
        assert!(e.call_function(failing, &[]).is_err());
        assert_eq!(e.runtime.driver.as_ref().unwrap().multres, 17);
        e.runtime.driver.as_mut().unwrap().multres = prior_multres;
        assert_eq!(snapshot(e), before);
        e.collect_garbage(&[])?;
        assert_eq!(snapshot(e), before);
        let count = e.inner.read_register(CHECKS)?.low_u64();
        e.inner.write_register(
            CHECKS,
            &BitVector::from_u64(count + 1, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        Ok(vec![])
    }

    #[test]
    fn callback_reentry_retains_owned_invocations_and_releases_guest_inputs() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(observe).unwrap();
            let key = e.runtime.heap.intern(b"collect").unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), key, callback)
                .unwrap();
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            let table = e.runtime.heap.new_table().unwrap();
            let args = [crate::lua::TRUE_VALUE, table, crate::lua::INTEGER_TAG | 19];
            assert_eq!(e.run(root, &args, RunConfig::default()).unwrap(), args);
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 2);
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
            assert!(e.runtime.last_failure.is_none());
        }
    }

    fn raises_new_object(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let value = e.runtime.heap.new_table().unwrap();
        Err(e.raise(value))
    }
    fn handler(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let before = e.runtime.driver.as_ref().unwrap().invocations.len();
        let active = e
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .invocations
            .iter()
            .rev()
            .nth(1)
            .unwrap();
        assert!(matches!(active.phase, InvocationPhase::Completing));
        assert!(active.arguments.is_empty());
        assert!(active.saved_propagation.is_some());
        assert_eq!(active.saved_frame.low_u64(), 0xabc);
        assert_eq!(active.saved_link.low_u64(), 0xdef);
        let Some(Err(error)) = &active.result else {
            panic!("the raised result is owned during handling")
        };
        assert_eq!(e.raised_value(error).unwrap(), Some(args[0]));
        let mut owned_roots = vec![];
        active.gc_roots(&mut owned_roots);
        assert!(owned_roots.contains(&args[0]));
        e.collect_garbage(&[])?;
        assert!(e.runtime.heap.validate(args[0]).is_ok());
        assert_eq!(e.runtime.driver.as_ref().unwrap().invocations.len(), before);
        Ok(args.to_vec())
    }
    fn protected(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        e.register(LUA_FRAME, 0xabc)?;
        e.register(LUA_LINK, 0xdef)?;
        let callable = e.register_native(raises_new_object).unwrap();
        let handler = e.register_native(handler).unwrap();
        let ProtectedCall::Raised(value) = e.protected_call(callable, &[], Some(handler))? else {
            panic!("explicit table-valued error must be caught")
        };
        assert_eq!(e.inner.read_register(LUA_FRAME)?.low_u64(), 0xabc);
        assert_eq!(e.inner.read_register(LUA_LINK)?.low_u64(), 0xdef);
        assert_eq!(e.runtime.driver.as_ref().unwrap().invocations.len(), 1);
        assert!(e.runtime.last_failure.is_none());
        Ok(vec![value])
    }

    #[test]
    fn completion_owns_error_results_during_reentrant_message_handling() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callable = e.register_native(protected).unwrap();
            let returned = e.run(callable, &[], RunConfig::default()).unwrap();
            assert_eq!(returned.len(), 1);
            assert_eq!(returned[0] >> 64, 5);
            e.runtime.heap.validate(returned[0]).unwrap();
            assert_eq!(e.inner.read_register(LUA_FRAME).unwrap().low_u64(), 0);
            assert_eq!(e.inner.read_register(LUA_LINK).unwrap().low_u64(), 0);
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.last_failure.is_none());
        }
    }
}
