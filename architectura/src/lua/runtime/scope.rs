//! Lua 5.4 TBC registration and explicit close/error continuations.
use super::*;
use crate::reference::{EnvironmentError, ReferenceEnvironment};

impl LuaRuntime<'_, '_> {
    /// Pending TBC slots, including retained activations after a host refusal.
    pub fn pending_close_slots(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.close_slots.keys().copied()
    }
    /// Detached entries retained after an interrupted consuming shutdown.
    pub fn pending_shutdown_scopes(&self) -> usize {
        self.shutdown.as_ref().map_or(0, |s| s.pending_count())
    }
    pub(super) fn has_close_slots(&self, frame: u64) -> bool {
        self.close_slots
            .range((frame, 0)..=(frame, u32::MAX))
            .next()
            .is_some()
    }
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Register a current Lua 5.4 slot. Nil/false are ignored; any non-nil raw
    /// __close field admits the value, with late lookup/callability at closing.
    /// Registrations must increase within an activation. Their independent
    /// count is bounded by HeapLimits::objects.
    pub fn mark_to_close(
        &mut self,
        frame: u64,
        prototype: usize,
        slot: usize,
    ) -> Result<(), EnvironmentError> {
        self.runtime
            .active(frame, prototype)
            .map_err(|e| self.object_error(e))?;
        if self.runtime.module.header().version != flua::Version::Lua54 {
            return Err(self.object_error(RuntimeError::UnsupportedLibrary));
        }
        if slot >= usize::from(self.runtime.module.prototypes()[prototype].max_stack_size)
            || self
                .runtime
                .close_slots
                .range((frame, 0)..=(frame, u32::MAX))
                .next_back()
                .is_some_and(|(&(owner, last), _)| owner == frame && last as usize >= slot)
        {
            return Err(self.object_error(RuntimeError::InvalidCapture));
        }
        let value = self.read_slot(frame + slot as u64 * 16)?;
        if matches!(value, 0 | FALSE_VALUE) {
            return Ok(());
        }
        frame
            .checked_add((slot as u64 + 2) * 16)
            .ok_or_else(|| self.object_error(RuntimeError::AddressOverflow))?;
        let method = self
            .runtime
            .heap
            .metamethod(value, b"__close")
            .map_err(|e| self.object_error(e))?;
        if method == 0 {
            return Err(self.vm_nonclosable(frame, prototype, slot as u32));
        }
        if self.runtime.close_slots.len() + self.runtime.pending_shutdown_scopes()
            >= self.runtime.heap.limits.objects
        {
            return Err(self.object_error(RuntimeError::ValueLimit));
        }
        self.runtime.close_slots.insert((frame, slot as u32), ());
        Ok(())
    }

    /// Close captures first, then TBC slots at/above first in reverse order.
    /// Each slot is removed before invoking its current __close(value, nil).
    /// Calls need an active bounded run. Host failures retain the unattempted
    /// entries for recovery; the activation cannot be unbound while it has TBCs.
    pub fn close_scope(
        &mut self,
        frame: u64,
        prototype: usize,
        first: usize,
    ) -> Result<(), EnvironmentError> {
        match self.close_scope_inner(frame, prototype, first, None, false, false)? {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    pub(super) fn close_return_scope(
        &mut self,
        frame: u64,
        prototype: usize,
    ) -> Result<(), EnvironmentError> {
        match self.close_scope_inner(frame, prototype, 0, None, false, true)? {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Close a retained activation with an already constructed/handled Lua
    /// value fault. Ok(error) is the original or replacement Lua error to
    /// propagate; Err(refusal) is a host/model/admission/cleanup interruption.
    /// Unattempted slots remain bound. Run this under a bounded driver with a
    /// disjoint arena when recovering an inactive retained activation.
    pub fn unwind_scope(
        &mut self,
        frame: u64,
        prototype: usize,
        error: EnvironmentError,
    ) -> Result<EnvironmentError, EnvironmentError> {
        if self
            .raised_value(&error)
            .map_err(|e| self.object_error(e))?
            .is_none()
        {
            return Err(self.object_error(RuntimeError::InvalidValue));
        }
        self.close_scope_inner(frame, prototype, 0, Some(error), true, false)
            .map(|error| error.unwrap())
    }

    pub(super) fn close_scope_inner(
        &mut self,
        frame: u64,
        prototype: usize,
        first: usize,
        mut cause: Option<EnvironmentError>,
        unwinding: bool,
        keep_top: bool,
    ) -> Result<Option<EnvironmentError>, EnvironmentError> {
        self.runtime
            .active(frame, prototype)
            .map_err(|e| self.object_error(e))?;
        if first > usize::from(self.runtime.module.prototypes()[prototype].max_stack_size) {
            return Err(self.object_error(RuntimeError::InvalidCapture));
        }
        let pending = self
            .runtime
            .close_slots
            .range((frame, first as u32)..=(frame, u32::MAX))
            .next()
            .is_some();
        if pending && self.runtime.driver.is_none() {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        self.close_upvalues(frame, prototype, first)?;
        while let Some((&(_, slot), _)) = self
            .runtime
            .close_slots
            .range((frame, first as u32)..=(frame, u32::MAX))
            .next_back()
        {
            let error_value = match &cause {
                Some(error) => self
                    .raised_value(error)
                    .map_err(|e| self.object_error(e))?
                    .ok_or_else(|| self.object_error(RuntimeError::InvalidValue))?,
                None => 0,
            };
            self.step()?;
            let value = self.read_slot(frame + u64::from(slot) * 16)?;
            let method = self
                .runtime
                .heap
                .metamethod(value, b"__close")
                .map_err(|e| self.object_error(e))?;
            self.runtime.close_slots.remove(&(frame, slot));
            if !keep_top {
                // LUA_OK/error closing places its error object immediately
                // after the closing slot and trims the native live window.
                // RETURN uses CLOSEKTOP instead, preserving result storage.
                self.write_slot(frame + (u64::from(slot) + 1) * 16, error_value)?;
                self.scope_gc_top(frame, slot as usize + 2);
            }
            let previous = self.runtime.last_failure.take();
            let cause_handlers = if cause.is_some() {
                self.scope_handler_failures()
            } else {
                vec![]
            };
            let mut roots = previous.as_ref().map_or_else(Vec::new, gc::failure_roots);
            if let Some(error) = &cause {
                gc::error_roots(error, &mut roots);
            }
            if self.scope_close_capture && cause.is_none() && !unwinding {
                self.deferred_scope_close = Some(super::environment::DeferredScopeClose {
                    frame,
                    prototype,
                    first,
                    keep_top,
                    slot,
                    callable: method,
                    arguments: [value, error_value],
                    previous,
                });
                return Ok(None);
            }
            self.push_gc_roots(roots);
            let result = self.call_function(method, &[value, error_value]);
            self.pop_gc_roots();
            match result {
                Ok(_) => self.runtime.last_failure = previous,
                Err(error) => {
                    let explicit = self
                        .raised_value(&error)
                        .map_err(|e| self.object_error(e))?
                        .is_some()
                        && !self.protected_cleanup_failed(&error);
                    self.record_close_failure(
                        (frame, slot),
                        cause.clone(),
                        previous,
                        cause_handlers,
                        &error,
                    );
                    if !explicit {
                        return Err(error);
                    }
                    cause = Some(error);
                    if !unwinding {
                        break;
                    }
                }
            }
        }
        Ok(cause)
    }

    pub(super) fn record_close_failure(
        &mut self,
        (frame, slot): (u64, u32),
        cause: Option<EnvironmentError>,
        previous: Option<RunFailureReport>,
        mut cause_handlers: Vec<ErrorHandlerFailure>,
        error: &EnvironmentError,
    ) {
        let mut report = self
            .runtime
            .last_failure
            .take()
            .unwrap_or_else(|| RunFailureReport {
                error: error.clone(),
                frames: vec![],
                handler_failures: vec![],
                close_failures: vec![],
            });
        let mut cause_frames = vec![];
        if let Some(previous) = previous.filter(|report| cause.as_ref() == Some(&report.error)) {
            cause_frames = previous.frames;
            cause_handlers.extend(previous.handler_failures);
            let mut earlier = previous.close_failures;
            earlier.append(&mut report.close_failures);
            report.close_failures = earlier;
        }
        report.error = error.clone();
        report.close_failures.push(ScopeCloseFailure {
            frame,
            slot,
            cause,
            error: error.clone(),
            cause_frames,
            cause_handler_failures: cause_handlers,
        });
        self.runtime.last_failure = Some(report);
    }
}
