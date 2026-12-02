//! Explicit table and LuaJIT cdata finalization through the bounded call driver.
use super::*;

/// Target output for LuaJIT's `VM handler failed: ...` stderr diagnostic.
/// The writer receives prefix, message and newline in source order.
pub type VmEventOutputFunction = dyn FnMut(&[u8]) -> Result<(), EnvironmentError> + Send;

/// One explicit collection. `collection == None` means Lua 5.4 refused a
/// recursive request from a finalizer, matching lua_gc's disallowed operation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FinalizedCollection {
    /// Sweep statistics, before finalizer allocations and nested collections.
    pub collection: Option<CollectionStats>,
    /// Consumed queue entries, including entries whose method was removed.
    pub finalizers: usize,
    /// Owned Lua 5.4 warning text. A configured `warning` binding also receives
    /// the native `lua_warning` chunks.
    /// Diagnostics are bounded by the shared instruction budget and by
    /// HeapLimits::string_bytes across warning and event-failure text; messages
    /// contain no heap handles and do not keep finalized objects alive.
    pub warnings: Vec<Vec<u8>>,
    /// Owned LuaJIT ERRFIN handler error text. A configured
    /// `vm_event_output` binding also receives the native stderr chunks;
    /// non-string errors use `?`. Host and execution-limit failures propagate.
    pub event_failures: Vec<Vec<u8>>,
    diagnostic_bytes: usize,
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Collect and run registered PUC 5.2-5.4 table and LuaJIT cdata finalizers. Outside a run,
    /// `config` creates an independent driver (and updates last_run). Reentry
    /// shares the existing driver's limits, ignoring config. Extra roots stay
    /// alive throughout finalizers, including nested collections.
    ///
    /// Queue entries are consumed before their late-bound method is invoked.
    /// A host/limit/cleanup failure propagates and leaves unattempted entries
    /// rooted for a later call. Completed sweeping/finalizer effects persist.
    /// PUC 5.2/5.3 explicit Lua errors become LUA_GC_ERROR (LUA_ERRGCMM) and
    /// bypass outer message handlers; Lua 5.4 captures them as warnings. LuaJIT
    /// sends caught finalizer errors to the installed ERRFIN handler, when any.
    /// Modeled VM faults still require target error-object construction and propagate.
    /// Lua 5.3 collection during shutdown requires native collector phase/counter
    /// binding and returns UnsupportedCollection; some native phases do not
    /// terminate. This does not install collectgarbage or automatic GC. Consuming
    /// shutdown is a separate API.
    pub fn collect_with_finalizers(
        &mut self,
        extra_roots: &[u128],
        config: RunConfig,
    ) -> Result<FinalizedCollection, EnvironmentError> {
        if self
            .runtime
            .driver
            .as_ref()
            .is_some_and(|d| d.cooperative && !d.running)
        {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        if self.runtime.shutdown.is_some() && self.runtime.driver.is_none() {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        // PUC 5.3 can loop inside luaC_runtilstate during lua_close when its
        // pending-finalizer batch counter is zero. Abstract GC has no native
        // phase/counter profile to distinguish that from a terminating cycle.
        if self.runtime.heap.finalizer_shutdown
            && self.runtime.module.header().version == flua::Version::Lua53
        {
            return Err(self.object_error(RuntimeError::UnsupportedCollection));
        }
        if (self.runtime.finalizer_depth != 0 || self.runtime.heap.finalizer_shutdown)
            && self.runtime.module.header().version == flua::Version::Lua54
        {
            return Ok(FinalizedCollection::default());
        }
        if extra_roots.len() > self.runtime.heap.limits.objects {
            return Err(self.object_error(RuntimeError::ValueLimit));
        }
        for &value in extra_roots {
            self.runtime
                .heap
                .validate(value)
                .map_err(|e| self.object_error(e))?;
        }
        if self.runtime.driver.is_none() {
            self.with_driver(config, false, |e| e.collect_finalizers_active(extra_roots))
        } else {
            self.collect_finalizers_active(extra_roots)
        }
    }

    fn collect_finalizers_active(
        &mut self,
        extra_roots: &[u128],
    ) -> Result<FinalizedCollection, EnvironmentError> {
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .saved_reports
            .push(extra_roots.to_vec());
        let result = (|| {
            let mut report = FinalizedCollection::default();
            // Full native collections first finish finalizers left over from
            // a prior failed cycle, then start the next mark/sweep cycle.
            self.drain_finalizers(&mut report, true)?;
            report.collection = Some(self.collect_heap(extra_roots, true)?);
            self.drain_finalizers(&mut report, true)?;
            Ok(report)
        })();
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .saved_reports
            .pop()
            .unwrap();
        result
    }

    pub(super) fn drain_finalizers(
        &mut self,
        report: &mut FinalizedCollection,
        propagate_errors: bool,
    ) -> Result<(), EnvironmentError> {
        while let Some(&object) = self.runtime.heap.pending_finalizers.front() {
            // Include scheduler work, even skipped methods, in the bounded run.
            // Admission fails before consuming an unattempted queue entry.
            self.step()?;
            let cdata = object >> 64 == 8;
            let index = self.runtime.heap.index(object).unwrap();
            let method = if cdata {
                self.runtime
                    .heap
                    .cdata_finalizers
                    .get(&index)
                    .map_or(0, |&(_, method)| method)
            } else {
                self.runtime
                    .heap
                    .metamethod(object, b"__gc")
                    .map_err(|e| self.object_error(e))?
            };
            self.runtime.heap.pending_finalizers.pop_front();
            if cdata {
                self.runtime.heap.cdata_finalizers.remove(&index);
            } else {
                self.runtime.heap.finalizers.remove(&index);
            }
            report.finalizers += 1;
            let version = self.runtime.module.header().version;
            if method == 0
                || version != flua::Version::Lua54
                    && !matches!(method >> 64, 6 | 7)
                    && !(cdata && method >> 64 == 8)
            {
                continue;
            }
            let mut callable = method;
            let mut arguments = vec![object];
            let saved_error = self.runtime.last_error.take();
            let saved_propagation = self.save_propagation();
            if let Err(error) = self.resolve_call_values(&mut callable, &mut arguments) {
                if version == flua::Version::Lua54
                    && self.runtime.last_error == Some(RuntimeError::TypeError)
                {
                    let name = self.vm_type_name(callable);
                    let warning = self.finalizer_warning(
                        report,
                        [
                            b"attempt to call a ".as_slice(),
                            &name,
                            b" value (metamethod '__gc')",
                        ]
                        .concat(),
                    );
                    self.runtime.last_error = saved_error;
                    self.restore_propagation(saved_propagation);
                    warning?;
                    continue;
                }
                return Err(error);
            }
            self.runtime.last_error = saved_error;
            self.runtime.finalizer_depth += 1;
            let result = self.protected_call_report(callable, &arguments, None);
            self.runtime.finalizer_depth -= 1;
            let (outcome, failure) = result?;
            if let ProtectedCall::Raised(value) = outcome {
                if matches!(
                    version,
                    flua::Version::LuaJit21 | flua::Version::LuaJit21BitOps
                ) {
                    self.luajit_errfin(report, value)?;
                    continue;
                }
                let is_54 = version == flua::Version::Lua54;
                // lua_close suppresses finalizer errors in these dialects;
                // Lua 5.4 still reports warnings during shutdown.
                if !propagate_errors && !is_54 {
                    continue;
                }
                // An inner explicit collection can already carry LUA_ERRGCMM.
                // Native 5.2/5.3 wrap only LUA_ERRRUN, never that status again.
                if !is_54
                    && failure.as_ref().is_some_and(|r| {
                        matches!(
                    &r.error, EnvironmentError::ArchitecturalValueFault { kind, .. }
                    if *kind == LUA_FINALIZER_ERROR)
                    })
                {
                    let failure = failure.unwrap();
                    let error = failure.error.clone();
                    self.runtime.last_failure = Some(failure);
                    return Err(error);
                }
                let message: &[u8] = if value >> 64 == 4 {
                    self.runtime
                        .heap
                        .string(value)
                        .expect("validated raised string")
                } else if is_54 {
                    b"error object is not a string"
                } else {
                    b"no message"
                };
                // Both native paths format through a NUL-terminated C string.
                let message = &message[..message
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(message.len())];
                if is_54 {
                    if let Err(error) = self.finalizer_warning(report, message.to_vec()) {
                        return Err(self.finalizer_failure(failure, error));
                    }
                } else {
                    let mut text = b"error in __gc metamethod (".to_vec();
                    text.extend_from_slice(message);
                    text.push(b')');
                    let value = match self.runtime.heap.intern(&text) {
                        Ok(value) => value,
                        Err(error) => {
                            let error = self.object_error(error);
                            return Err(self.finalizer_failure(failure, error));
                        }
                    };
                    let error = EnvironmentError::architectural_fault_with_value(
                        LUA_FINALIZER_ERROR,
                        BitVector::from_u128(value, 128).unwrap(),
                    );
                    return Err(self.finalizer_failure(failure, error));
                }
            }
        }
        Ok(())
    }

    fn finalizer_failure(
        &mut self,
        failure: Option<RunFailureReport>,
        error: EnvironmentError,
    ) -> EnvironmentError {
        let mut failure = failure.unwrap_or_else(|| RunFailureReport {
            error: error.clone(),
            frames: vec![],
            handler_failures: vec![],
            close_failures: vec![],
        });
        failure.error = error.clone();
        self.runtime.last_failure = Some(failure);
        error
    }

    fn finalizer_warning(
        &mut self,
        report: &mut FinalizedCollection,
        message: Vec<u8>,
    ) -> Result<(), EnvironmentError> {
        let mut text = b"error in __gc (".to_vec();
        text.extend_from_slice(&message);
        text.push(b')');
        self.reserve_finalizer_diagnostic(report, text.len())?;
        if let Some(warn) = self.warning.as_mut() {
            for (part, continued) in [
                (b"error in ".as_slice(), true),
                (b"__gc".as_slice(), true),
                (b" (".as_slice(), true),
                (message.as_slice(), true),
                (b")".as_slice(), false),
            ] {
                warn(part, continued)?;
            }
        }
        report.warnings.push(text);
        Ok(())
    }

    fn reserve_finalizer_diagnostic(
        &mut self,
        report: &mut FinalizedCollection,
        bytes: usize,
    ) -> Result<(), EnvironmentError> {
        report.diagnostic_bytes = report
            .diagnostic_bytes
            .checked_add(bytes)
            .filter(|&n| n <= self.runtime.heap.limits.string_bytes)
            .ok_or_else(|| self.object_error(RuntimeError::StringLimit))?;
        Ok(())
    }

    fn luajit_errfin(
        &mut self,
        report: &mut FinalizedCollection,
        value: u128,
    ) -> Result<(), EnvironmentError> {
        let handler = self.runtime.heap.errfin_handler;
        if handler == 0 || self.runtime.errfin_depth != 0 {
            return Ok(());
        }
        self.runtime.errfin_depth += 1;
        self.runtime.driver.as_mut().unwrap().nonyieldable_depth += 1;
        let result = self.protected_call_report(handler, &[value], None);
        self.runtime.driver.as_mut().unwrap().nonyieldable_depth -= 1;
        self.runtime.errfin_depth -= 1;
        let (outcome, _) = result?;
        if let ProtectedCall::Raised(failed) = outcome {
            let text = if failed >> 64 == 4 {
                let bytes = match self.runtime.heap.string(failed) {
                    Ok(bytes) => bytes,
                    Err(error) => return Err(self.object_error(error)),
                };
                bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())].to_vec()
            } else {
                b"?".to_vec()
            };
            self.reserve_finalizer_diagnostic(report, text.len())?;
            if let Some(output) = self.vm_event_output.as_mut() {
                output(b"VM handler failed: ")?;
                output(&text)?;
                output(b"\n")?;
            }
            report.event_failures.push(text);
        }
        Ok(())
    }
}
