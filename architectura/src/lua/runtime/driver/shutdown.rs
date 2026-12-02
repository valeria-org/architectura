//! Explicit, consuming shutdown; Rust Drop never executes guest callbacks.
use super::*;

struct DetachedScopes {
    pending: BTreeMap<(u64, u32), u128>,
    // Preserve lower logical stack prefixes until each close lowers the top.
    live: BTreeMap<u64, u128>,
    owners: BTreeMap<u64, u128>,
}

#[derive(Default)]
pub(in crate::lua::runtime) struct ShutdownState {
    // A failed callback can leave new bindings. A retry detaches those on top
    // of the old continuation, even if its arena overlaps the original frames.
    scopes: Vec<DetachedScopes>,
    cause: Option<EnvironmentError>,
}
impl ShutdownState {
    pub(in crate::lua::runtime) fn pending_count(&self) -> usize {
        self.scopes.iter().map(|s| s.pending.len()).sum()
    }
    pub(in crate::lua::runtime) fn gc_roots(&self, roots: &mut Vec<u128>) {
        for scopes in &self.scopes {
            roots.extend(scopes.pending.values().copied());
            roots.extend(scopes.live.values().copied());
            roots.extend(scopes.owners.values().copied());
        }
        if let Some(cause) = &self.cause {
            super::super::gc::error_roots(cause, roots);
        }
    }
}

#[derive(Clone, Debug)]
pub struct ShutdownReport {
    /// Scope entries consumed in this attempt, before table finalization.
    pub close_scopes: usize,
    /// Direct shutdown dispatches/warnings in this attempt, excluding reports
    /// from nested explicit collections. No ordinary collection is implied;
    /// nested explicit collections retain their normal dialect semantics.
    pub finalization: FinalizedCollection,
    /// Objects/bytes/entries released when the remaining runtime is dropped.
    /// This excludes objects already swept by nested explicit collections.
    pub released: CollectionStats,
    pub run: RunStats,
}

/// A host/admission/cleanup refusal interrupted shutdown. The returned
/// environment retains unattempted finalizers and original diagnostics. Repair
/// its binding/budget and call shutdown again. Once bindings are detached,
/// independent run/GC entrypoints reject the closing runtime.
pub struct ShutdownFailure<'m, 'data, E> {
    pub error: EnvironmentError,
    pub environment: Box<RuntimeEnvironment<'m, 'data, E>>,
    /// Progress from this attempt, including warnings before the refusal.
    pub finalization: FinalizedCollection,
    pub close_scopes: usize,
}
impl<E> fmt::Debug for ShutdownFailure<'_, '_, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShutdownFailure")
            .field("error", &self.error)
            .field("finalization", &self.finalization)
            .field("close_scopes", &self.close_scopes)
            .finish_non_exhaustive()
    }
}
impl<E> fmt::Display for ShutdownFailure<'_, '_, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Lua shutdown: {}", self.error)
    }
}
impl<E> std::error::Error for ShutdownFailure<'_, '_, E> {}

impl<'m, 'data, E: ReferenceEnvironment> RuntimeEnvironment<'m, 'data, E> {
    /// Consume an inactive runtime, close its abstract open cells, finalize all
    /// registered tables and LuaJIT cdata regardless of reachability, and release the heap and
    /// callback registry. Return the host environment and an owned report.
    ///
    /// The initial queue is snapshotted once, after pending entries from earlier
    /// GC cycles. Newly registered/re-registered 5.2/5.3 objects are not added to
    /// that snapshot; a 5.2 finalizer's explicit nested GC can still find them.
    /// Lua 5.3 shutdown GC needs a native phase/counter binding and returns
    /// UnsupportedCollection; some native phases do not terminate. Lua 5.4
    /// disables registration and nested GC during the finalizer phase, after
    /// scope methods finish. Finalizer Lua errors are suppressed in 5.2/5.3
    /// and captured as warnings in 5.4. Host/limit/cleanup
    /// failures return the owned environment for retry without repeating already
    /// attempted finalizers or re-snapshotting new registrations.
    ///
    /// Driver setup and all open-cell/scope-prefix reads validate before any
    /// bindings are detached. Prefix values are bounded by the checked arena
    /// capacity (values_per_frame * call_depth); increase it to retry admission.
    /// Bound logical frames are closed/unbound before callbacks
    /// can reuse the arena. Lua 5.4 scopes run first, with nil initially and the
    /// most recent explicit Lua error thereafter. Those errors are suppressed;
    /// no message handler or warning is invoked. This does not implement native
    /// C-stack layouts, userdata/coroutine shutdown, allocator replay or Drop GC.
    pub fn shutdown(
        mut self,
        config: RunConfig,
    ) -> Result<(E, ShutdownReport), Box<ShutdownFailure<'m, 'data, E>>> {
        let mut finalization = FinalizedCollection::default();
        let mut close_scopes = 0;
        let result = if self.runtime.driver.is_some() || !self.runtime.parked_runs.is_empty() {
            Err(self.object_error(RuntimeError::InvalidFrameState))
        } else {
            self.with_driver(config, true, |e| {
                e.detach_shutdown_scopes()?;
                e.drain_shutdown_scopes(&mut close_scopes)?;
                e.prepare_shutdown_finalizers();
                e.drain_finalizers(&mut finalization, false)
            })
        };
        match result {
            Ok(()) => {
                let heap = &self.runtime.heap;
                let report = ShutdownReport {
                    close_scopes,
                    finalization,
                    released: CollectionStats {
                        objects_collected: heap.objects.len(),
                        objects_remaining: 0,
                        string_bytes_collected: heap.string_bytes,
                        table_entries_collected: heap.table_entries,
                    },
                    run: self.runtime.last_run.unwrap(),
                };
                Ok((self.inner, report))
            }
            Err(error) => Err(Box::new(ShutdownFailure {
                error,
                environment: Box::new(self),
                finalization,
                close_scopes,
            })),
        }
    }

    fn detach_shutdown_scopes(&mut self) -> Result<(), EnvironmentError> {
        // The checked arena capacity is also the snapshot-value budget. A
        // larger RunConfig can recover a snapshot refusal without changing the
        // immutable heap profile or reusing still-bound frame addresses.
        let config = self.runtime.driver.as_ref().unwrap().config;
        let snapshot_limit = config.values_per_frame.saturating_mul(config.call_depth);
        // Closing an inactive environment can recover retained host-bound
        // activations. Validate every open cell before changing any of them.
        let cells: Vec<_> = self
            .runtime
            .open
            .iter()
            .rev()
            .map(|(&key, &id)| (key, id))
            .collect();
        let mut snapshots = Vec::with_capacity(cells.len());
        for ((frame, slot), id) in cells {
            let UpvalueState::Open {
                address,
                frame: owner,
                slot: local,
            } = self.runtime.cell(id).map_err(|e| self.object_error(e))?
            else {
                return Err(self.object_error(RuntimeError::InvalidCapture));
            };
            if frame != owner || slot != local || !self.runtime.activations.contains_key(&frame) {
                return Err(self.object_error(RuntimeError::InvalidCapture));
            }
            snapshots.push((id, self.read_slot(address)?));
        }
        let mut detached = DetachedScopes {
            pending: BTreeMap::new(),
            live: BTreeMap::new(),
            owners: BTreeMap::new(),
        };
        if let Some((&(last_frame, last_slot), _)) = self.runtime.close_slots.last_key_value() {
            let retained = self
                .runtime
                .shutdown
                .as_ref()
                .map_or(0, |s| s.scopes.iter().map(|s| s.live.len()).sum());
            let bindings: Vec<_> = self
                .runtime
                .activations
                .range(..=last_frame)
                .map(|(&frame, &closure)| (frame, closure))
                .collect();
            for (frame, closure) in bindings {
                let prototype = self
                    .runtime
                    .closure_prototype(closure)
                    .map_err(|e| self.object_error(e))?;
                let count = if frame == last_frame {
                    last_slot + 1
                } else {
                    u32::from(self.runtime.module.prototypes()[prototype].max_stack_size)
                };
                if detached
                    .live
                    .len()
                    .checked_add(retained)
                    .and_then(|n| n.checked_add(count as usize))
                    .is_none_or(|n| n > snapshot_limit)
                {
                    return Err(self.object_error(RuntimeError::ValueLimit));
                }
                detached.owners.insert(frame, closure);
                for slot in 0..count {
                    let address = frame + u64::from(slot) * 16;
                    detached.live.insert(address, self.read_slot(address)?);
                }
            }
            let keys: Vec<_> = self.runtime.close_slots.keys().copied().collect();
            for key @ (frame, slot) in keys {
                let value = detached
                    .live
                    .get(&(frame + u64::from(slot) * 16))
                    .copied()
                    .ok_or_else(|| self.object_error(RuntimeError::InvalidCapture))?;
                detached.pending.insert(key, value);
            }
        }
        // No binding/cell/queue mutation until all reads and admissions succeed.
        for (id, value) in snapshots {
            self.runtime
                .set_cell(id, UpvalueState::Closed(value))
                .expect("prevalidated open cell");
        }
        self.runtime.open.clear();
        self.runtime.close_slots.clear();
        self.runtime.activations.clear();
        self.runtime.environments.clear();
        let state = self
            .runtime
            .shutdown
            .get_or_insert_with(ShutdownState::default);
        if !detached.pending.is_empty() {
            state.scopes.push(detached);
        }
        Ok(())
    }

    fn drain_shutdown_scopes(&mut self, consumed: &mut usize) -> Result<(), EnvironmentError> {
        loop {
            let state = self.runtime.shutdown.as_mut().unwrap();
            let Some(scopes) = state.scopes.last_mut() else {
                break;
            };
            let Some((&(frame, slot), &value)) = scopes.pending.last_key_value() else {
                state.scopes.pop();
                continue;
            };
            let cause = state.cause.clone();
            let error_value = match &cause {
                Some(error) => self
                    .raised_value(error)
                    .map_err(|e| self.object_error(e))?
                    .ok_or_else(|| self.object_error(RuntimeError::InvalidValue))?,
                None => 0,
            };
            // Charge scheduling before consuming; a refusal inside the method
            // leaves only unattempted entries, never a replay of its prefix.
            self.step()?;
            let method = self
                .runtime
                .heap
                .metamethod(value, b"__close")
                .map_err(|e| self.object_error(e))?;
            let scopes = self
                .runtime
                .shutdown
                .as_mut()
                .unwrap()
                .scopes
                .last_mut()
                .unwrap();
            scopes.pending.remove(&(frame, slot));
            let address = frame + u64::from(slot) * 16;
            scopes.live.retain(|&key, _| key <= address);
            scopes.owners.retain(|&key, _| key <= frame);
            *consumed += 1;
            let previous = self.runtime.last_failure.take();
            let roots = previous
                .as_ref()
                .map_or_else(Vec::new, super::super::gc::failure_roots);
            self.push_gc_roots(roots);
            let result = self.call_function(method, &[value, error_value]);
            self.pop_gc_roots();
            let state = self.runtime.shutdown.as_mut().unwrap();
            if state.scopes.last().unwrap().pending.is_empty() {
                // No continuation needs this prefix, including on a host
                // refusal. Repeated retries must not accumulate empty batches.
                state.scopes.pop();
            }
            match result {
                Ok(_) => self.runtime.last_failure = previous,
                Err(error) => {
                    let explicit = self
                        .raised_value(&error)
                        .map_err(|e| self.object_error(e))?
                        .is_some()
                        && !self.protected_cleanup_failed(&error);
                    self.record_close_failure((frame, slot), cause, previous, vec![], &error);
                    if !explicit {
                        return Err(error);
                    }
                    self.runtime.shutdown.as_mut().unwrap().cause = Some(error);
                }
            }
        }
        self.runtime.shutdown.as_mut().unwrap().cause = None;
        Ok(())
    }

    fn prepare_shutdown_finalizers(&mut self) {
        // A retry can retain new recovery activations after a failed finalizer
        // cleanup. Close those too, but never rebuild the initial queue.
        if self.runtime.heap.finalizer_shutdown {
            return;
        }
        let heap = &mut self.runtime.heap;
        let pending: std::collections::BTreeSet<_> = heap
            .pending_finalizers
            .iter()
            .map(|&v| (v as u32 - 1) as usize)
            .collect();
        let mut all: Vec<_> = heap
            .finalizers
            .iter()
            .filter(|(index, _)| !pending.contains(index))
            .map(|(&index, &order)| (order, index))
            .collect();
        all.extend(
            heap.cdata_finalizers
                .iter()
                .filter(|(index, _)| !pending.contains(index))
                .map(|(&index, &(order, _))| (order, index)),
        );
        all.sort_unstable_by(|a, b| b.cmp(a));
        for (_, index) in all {
            let tag = if heap.cdata_finalizers.contains_key(&index) {
                CDATA_TAG
            } else {
                TABLE_TAG
            };
            let value = tag | (u128::from(heap.namespace) << 32) | (index as u128 + 1);
            heap.pending_finalizers.push_back(value);
            if heap.finalizer_version == flua::Version::Lua52 {
                heap.finalized_52.insert(index);
            }
        }
        heap.finalizer_shutdown = true;
    }
}
