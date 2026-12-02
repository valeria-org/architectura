//! Protected explicit Lua errors, with handlers invoked before frame unwind.
use super::*;

/// A completed protected call. An explicit nil error is `Raised(0)`, distinct
/// from successful empty results. Host/model/limit/cleanup errors stay in Err.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtectedCall {
    Returned(Vec<u128>),
    Raised(u128),
}

pub(super) struct Protection {
    handler: Option<u128>,
    saved_failure: Option<RunFailureReport>,
    saved_error: Option<RuntimeError>,
    saved_roots: Vec<u128>,
    handling: usize,
    handling_values: Vec<u128>,
    failures: Vec<ErrorHandlerFailure>,
    // Only propagation is suppressed. A new error raised while a handler runs
    // must reenter that handler, even when it has the same value as its cause.
    propagating: Option<EnvironmentError>,
}

pub(super) struct SavedPropagation {
    depth: usize,
    propagating: Option<EnvironmentError>,
    failures: Vec<ErrorHandlerFailure>,
    roots: Vec<u128>,
}

impl Protection {
    pub(super) fn gc_roots(&self, roots: &mut Vec<u128>) {
        roots.extend(self.handler);
        roots.extend(self.saved_roots.iter().copied());
        roots.extend(self.handling_values.iter().copied());
        if let Some(error) = &self.propagating {
            super::super::gc::error_roots(error, roots);
        }
        for failure in &self.failures {
            roots.push(failure.original);
            super::super::gc::error_roots(&failure.error, roots);
        }
    }
}

impl<E> RuntimeEnvironment<'_, '_, E> {
    pub(in crate::lua::runtime) fn scope_handler_failures(&self) -> Vec<ErrorHandlerFailure> {
        self.runtime
            .driver
            .as_ref()
            .and_then(|d| d.protections.last())
            .map_or_else(Vec::new, |p| p.failures.clone())
    }
    pub(super) fn save_propagation(&self) -> Option<SavedPropagation> {
        let driver = self.runtime.driver.as_ref()?;
        let protection = driver.protections.last()?;
        let mut roots = vec![];
        protection.gc_roots(&mut roots);
        Some(SavedPropagation {
            depth: driver.protections.len(),
            propagating: protection.propagating.clone(),
            failures: protection.failures.clone(),
            roots,
        })
    }
    pub(super) fn retain_propagation(&mut self, saved: Option<&SavedPropagation>) {
        if let Some(saved) = saved {
            self.runtime
                .driver
                .as_mut()
                .unwrap()
                .saved_reports
                .last_mut()
                .unwrap()
                .extend(saved.roots.iter().copied());
        }
    }
    pub(super) fn restore_propagation(&mut self, saved: Option<SavedPropagation>) {
        if let Some(saved) = saved {
            let driver = self.runtime.driver.as_mut().unwrap();
            debug_assert_eq!(driver.protections.len(), saved.depth);
            let protection = driver.protections.last_mut().unwrap();
            protection.propagating = saved.propagating;
            protection.failures = saved.failures;
        }
    }
    pub(in crate::lua::runtime) fn begin_raised_error(&mut self) {
        if let Some(protection) = self
            .runtime
            .driver
            .as_mut()
            .and_then(|d| d.protections.last_mut())
        {
            protection.propagating = None;
            // Retain an uncaught handler chain, not a history of earlier
            // failures a native callback caught before starting new work.
            protection.failures.clear();
        }
    }
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Reenter an active bounded run and catch explicit `LUA_ERROR` and
    /// `LUA_GC_ERROR` values. Finalizer errors bypass the message handler.
    /// With a handler, invoke it before unwinding the failing Lua activation;
    /// its first result (nil when absent) replaces the error value. Errors
    /// raised by a PUC handler reenter it; LuaJIT replaces them with its fixed
    /// error-in-handling value. All work shares the outer execution limits.
    /// Lua 5.1/5.2 also admit a value with a function-valued `__call` handler;
    /// newer PUC and LuaJIT require an actual function handler.
    ///
    /// This is the underlying value/error-handler primitive. The registered
    /// pcall/xpcall callbacks add their library result shape. VmErrorPolicy
    /// controls supported VM error-object construction, and
    /// PUC handler recursion limits do not synthesize LUA_ERRERR. Host failures,
    /// unsupported bindings, admission limits and cleanup errors propagate.
    /// Return a caught Err to propagate it; use `raise` to start a fresh error
    /// even when its boxed value equals one that was already handled.
    pub fn protected_call(
        &mut self,
        callable: u128,
        arguments: &[u128],
        handler: Option<u128>,
    ) -> Result<ProtectedCall, EnvironmentError> {
        self.protected_call_report(callable, arguments, handler)
            .map(|(result, _)| result)
    }

    pub(super) fn protected_call_report(
        &mut self,
        callable: u128,
        arguments: &[u128],
        handler: Option<u128>,
    ) -> Result<(ProtectedCall, Option<RunFailureReport>), EnvironmentError> {
        self.begin_protection(handler)?;
        let result = self.call_function(callable, arguments);
        self.finish_protection(result)
    }

    /// Keep a protection record on the owned driver while a scheduled callee
    /// runs, including across cooperative yields.
    pub(super) fn begin_protection(
        &mut self,
        handler: Option<u128>,
    ) -> Result<(), EnvironmentError> {
        if self.runtime.driver.is_none() {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        if let Some(handler) = handler {
            self.runtime
                .heap
                .validate(handler)
                .map_err(|e| self.object_error(e))?;
            let callable_method = if matches!(
                self.runtime.module.header().version,
                flua::Version::Lua51 | flua::Version::Lua52
            ) && !matches!(handler >> 64, 6 | 7)
            {
                self.runtime
                    .heap
                    .metamethod(handler, b"__call")
                    .map_err(|error| self.object_error(error))?
            } else {
                0
            };
            if !matches!(handler >> 64, 6 | 7) && !matches!(callable_method >> 64, 6 | 7) {
                return Err(self.object_error(RuntimeError::TypeError));
            }
        }
        let saved_failure = self.runtime.last_failure.take();
        let mut saved_roots = saved_failure
            .as_ref()
            .map_or_else(Vec::new, super::super::gc::failure_roots);
        saved_roots.retain(|&value| self.runtime.heap.validate(value).is_ok());
        let saved_error = self.runtime.last_error.take();
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .protections
            .push(Protection {
                handler,
                saved_failure,
                saved_error,
                saved_roots,
                handling: 0,
                handling_values: vec![],
                failures: vec![],
                propagating: None,
            });
        Ok(())
    }

    pub(super) fn finish_protection(
        &mut self,
        result: Result<Vec<u128>, EnvironmentError>,
    ) -> Result<(ProtectedCall, Option<RunFailureReport>), EnvironmentError> {
        let mut protection = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .protections
            .pop()
            .unwrap();
        let result = match result {
            Ok(values) => Ok(ProtectedCall::Returned(values)),
            Err(error) => {
                // A failed snapshot/unbind/register restore is an embedding
                // failure, including one reporting a Lua-looking fault value.
                if self.protected_cleanup_failed(&error) {
                    Err(error)
                } else {
                    match self.raised_value(&error) {
                        Ok(Some(value)) => Ok(ProtectedCall::Raised(value)),
                        Ok(None) => Err(error),
                        Err(invalid) => Err(self.object_error(invalid)),
                    }
                }
            }
        };
        let caught_report = if matches!(result, Ok(ProtectedCall::Raised(_))) {
            self.runtime.last_failure.take()
        } else {
            None
        };
        if let Err(error) = &result {
            if !protection.failures.is_empty() {
                let report = self
                    .runtime
                    .last_failure
                    .get_or_insert_with(|| RunFailureReport {
                        error: error.clone(),
                        frames: vec![],
                        handler_failures: vec![],
                        close_failures: vec![],
                    });
                report.handler_failures.extend(protection.failures);
            }
        } else {
            self.runtime.last_failure = protection.saved_failure.take();
            self.runtime.last_error = protection.saved_error.take();
        }
        result.map(|result| (result, caught_report))
    }

    pub(super) fn intercept_raised(&mut self, error: EnvironmentError) -> EnvironmentError {
        // LUA_ERRGCMM is raised after the finalizer's own protected call. It
        // bypasses the enclosing message handler in PUC 5.2/5.3.
        if matches!(&error, EnvironmentError::ArchitecturalValueFault { kind, .. }
            if *kind == LUA_FINALIZER_ERROR)
        {
            return error;
        }
        let Some(protection) = self
            .runtime
            .driver
            .as_ref()
            .and_then(|d| d.protections.last())
        else {
            return error;
        };
        if protection.propagating.as_ref() == Some(&error) {
            return error;
        }
        let handler = protection.handler;
        let handling = protection.handling;
        if self.protected_cleanup_failed(&error) {
            return error;
        }
        let value = match self.raised_value(&error) {
            Ok(Some(value)) => value,
            Ok(None) => return error,
            Err(invalid) => return self.object_error(invalid),
        };
        let error = if handling != 0 && self.runtime.module.header().version.is_luajit() {
            match self.runtime.heap.intern(b"error in error handling") {
                Ok(value) => self.raise(value),
                Err(error) => self.object_error(error),
            }
        } else if let Some(handler) = handler {
            // Leave propagating unset while executing a handler: errors in
            // that execution need their own handler invocation before unwind.
            self.runtime
                .driver
                .as_mut()
                .unwrap()
                .protections
                .last_mut()
                .unwrap()
                .handling += 1;
            self.runtime
                .driver
                .as_mut()
                .unwrap()
                .protections
                .last_mut()
                .unwrap()
                .handling_values
                .push(value);
            let handled = self.call_function(handler, &[value]);
            self.runtime
                .driver
                .as_mut()
                .unwrap()
                .protections
                .last_mut()
                .unwrap()
                .handling_values
                .pop()
                .unwrap();
            self.runtime
                .driver
                .as_mut()
                .unwrap()
                .protections
                .last_mut()
                .unwrap()
                .handling -= 1;
            match handled {
                Ok(values) => self.raise(values.first().copied().unwrap_or(0)),
                Err(error) => {
                    self.runtime
                        .driver
                        .as_mut()
                        .unwrap()
                        .protections
                        .last_mut()
                        .unwrap()
                        .failures
                        .push(ErrorHandlerFailure {
                            original: value,
                            error: error.clone(),
                        });
                    error
                }
            }
        } else {
            error
        };
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .protections
            .last_mut()
            .unwrap()
            .propagating = Some(error.clone());
        error
    }

    pub(in crate::lua::runtime) fn protected_cleanup_failed(
        &self,
        error: &EnvironmentError,
    ) -> bool {
        self.runtime.last_failure.as_ref().is_some_and(|report| {
            report.error == *error && report.frames.iter().any(|f| !f.cleanup_errors.is_empty())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{ConcreteEnvironment, RegisterEnvironment};
    use architectura_core::RegisterDesc;

    type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;
    const SAVED_VALUE: RegisterDesc = RegisterDesc::physical(106, 255, 128);
    const GUESTS: &[&[u8]] = &[
        include_bytes!("../../../../tests/lua/fixtures/gc51.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc52.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc53.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc54.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc-luajit.luac"),
    ];

    fn saved(e: &mut Env<'_, '_>) -> Result<u128, EnvironmentError> {
        let value = e.inner.read_register(SAVED_VALUE)?;
        Ok(u128::from(value.low_u64()) | u128::from(value.limbs()[1]) << 64)
    }
    fn inspect(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let value = saved(e)?;
        let protection = e
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .protections
            .last()
            .unwrap();
        assert_eq!(e.runtime.last_error, None);
        assert_eq!(
            e.raised_value(&protection.saved_failure.as_ref().unwrap().error)
                .unwrap(),
            Some(value)
        );
        assert_eq!(protection.saved_error, Some(RuntimeError::TypeError));
        assert!(protection.saved_roots.contains(&value));
        e.collect_garbage(&[])?;
        e.runtime.heap.validate(value).unwrap();
        Ok(vec![])
    }
    fn outer(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let value = e.runtime.heap.new_table().unwrap();
        e.inner.write_register(
            SAVED_VALUE,
            &BitVector::from_u128(value, 128).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        let error = e.raise(value);
        e.runtime.last_failure = Some(RunFailureReport {
            error: error.clone(),
            frames: vec![],
            handler_failures: vec![],
            close_failures: vec![],
        });
        e.runtime.last_error = Some(RuntimeError::TypeError);
        let observer = e.register_native(inspect).unwrap();
        assert_eq!(
            e.protected_call(observer, &[], None)?,
            ProtectedCall::Returned(vec![])
        );
        assert_eq!(e.runtime.last_failure.as_ref().unwrap().error, error);
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        e.collect_garbage(&[])?;
        e.runtime.heap.validate(value).unwrap();
        Ok(vec![value])
    }

    #[test]
    fn protection_owns_prior_failure_and_error_during_reentry_and_gc() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callback = e.register_native(outer).unwrap();
            let values = e.run(callback, &[], RunConfig::default()).unwrap();
            assert_eq!(values.len(), 1);
            e.runtime.heap.validate(values[0]).unwrap();
            assert!(e.runtime.driver.is_none());
        }
    }
}
