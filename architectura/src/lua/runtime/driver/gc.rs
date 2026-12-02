//! Stop-the-world root discovery at explicit host/native callback safepoints.
use super::*;
use crate::reference::MemoryEnvironment;
use std::collections::BTreeSet;

#[derive(Default)]
struct StackRoots {
    values: Vec<u128>,
    addresses: BTreeSet<u64>,
    dead_slots: BTreeSet<u64>,
}

fn guest_owner(frame: u64, owners: &BTreeMap<u64, u128>) -> Option<u128> {
    owners.get(&frame).copied()
}

fn driver_roots(
    driver: &DriverState,
    heap: &LuaHeap,
    scan: &mut StackRoots,
    cursor_slots: &mut BTreeMap<u64, u128>,
) {
    for (&base, frame) in &driver.frames {
        for (&pc, &cursor) in &frame.jit_iter_cursors {
            let a = frame
                .activation
                .function
                .instruction_at(pc)
                .expect("verified ITERN cursor")
                .instruction()
                .a()
                .unwrap();
            cursor_slots.insert(
                base + u64::from(a - 1) * 16,
                JIT_CURSOR_TAG | u128::from(cursor),
            );
        }
        scan.values.push(frame.callable);
        for &address in &frame.initialized {
            if (address - base) / 16 < frame.gc_top as u64 {
                scan.addresses.insert(address);
            } else {
                scan.dead_slots.insert(address);
            }
        }
        scan.values.extend(frame.varargs.iter().copied());
        if let Some(completion) = &frame.completion {
            completion.gc_roots(&mut scan.values);
        }
        frame.activation.gc_roots(&mut scan.values);
        if let Some(call) = &frame.call_execution {
            call.gc_roots(&mut scan.values);
        }
        if let Some(instruction) = &frame.instruction_execution {
            instruction.gc_roots(heap, &mut scan.values);
        }
    }
    for invocation in &driver.invocations {
        invocation.gc_roots(&mut scan.values);
    }
    for values in &driver.saved_reports {
        scan.values.extend(values.iter().copied());
    }
    for protection in &driver.protections {
        protection.gc_roots(&mut scan.values);
    }
}

impl<E> RuntimeEnvironment<'_, '_, E> {
    pub(in crate::lua::runtime) fn push_gc_roots(&mut self, roots: Vec<u128>) {
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .saved_reports
            .push(roots);
    }
    pub(in crate::lua::runtime) fn pop_gc_roots(&mut self) {
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .saved_reports
            .pop()
            .unwrap();
    }
    pub(in crate::lua::runtime) fn note_gc_slot(&mut self, address: u64) {
        let Some(driver) = &mut self.runtime.driver else {
            return;
        };
        if let Some((&base, frame)) = driver.frames.range_mut(..=address).next_back() {
            let offset = address - base;
            if offset.is_multiple_of(16) && offset / 16 < driver.config.values_per_frame as u64 {
                frame.initialized.insert(address);
            }
        }
    }
    pub(super) fn retain_failure_roots(&mut self, report: Option<&RunFailureReport>) {
        let mut roots = report.map_or_else(Vec::new, super::super::gc::failure_roots);
        roots.retain(|&value| self.runtime.heap.validate(value).is_ok());
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .saved_reports
            .push(roots);
    }
}

impl<E: MemoryEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Explicit full collection with dialect-specific weak/ephemeron tables.
    /// Extra roots are host-held
    /// values, including callback locals/results not already rooted with RootId.
    /// Active and reachable suspended guest slots, native arguments, handlers,
    /// captures and retained error diagnostics are included automatically.
    /// No allocation triggers GC.
    ///
    /// Root reads and validation finish before any heap/cache mutation. A host
    /// memory-read refusal leaves the heap intact. Dead stack slots are then
    /// nil-cleared through the memory binding; a refusing store can leave its
    /// completed prefix, but never commits heap sweeping or weak clearing.
    /// Pending registered PUC 5.2-5.4 table or LuaJIT cdata finalizers return
    /// UnsupportedCollection; use collect_with_finalizers with a full reference
    /// environment to execute them. Collection never discards finalizers.
    /// Lua 5.3 shutdown collection also needs a native phase/counter binding.
    pub fn collect_garbage(
        &mut self,
        extra_roots: &[u128],
    ) -> Result<CollectionStats, EnvironmentError> {
        self.collect_heap(extra_roots, false)
    }

    pub(super) fn collect_heap(
        &mut self,
        extra_roots: &[u128],
        allow_finalizers: bool,
    ) -> Result<CollectionStats, EnvironmentError> {
        if self.runtime.shutdown.is_some() && self.runtime.driver.is_none() {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        if self.runtime.module.header().version == flua::Version::Lua54
            && (self.runtime.finalizer_depth != 0 || self.runtime.heap.finalizer_shutdown)
            || self.runtime.finalizer_depth != 0
                && self.runtime.heap.finalizer_shutdown
                && self.runtime.module.header().version == flua::Version::Lua53
        {
            return Err(self.object_error(RuntimeError::UnsupportedCollection));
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
        let owners: BTreeMap<_, _> = self
            .runtime
            .parked_runs
            .values()
            .filter_map(|parked| {
                parked
                    .guest_thread
                    .map(|thread| (thread, &parked.owned_frames))
            })
            .flat_map(|(thread, frames)| frames.iter().map(move |&frame| (frame, thread)))
            .collect();
        let mut base = StackRoots {
            values: extra_roots.to_vec(),
            ..StackRoots::default()
        };
        let mut guests: BTreeMap<u128, StackRoots> = self
            .runtime
            .parked_runs
            .values()
            .filter_map(|parked| {
                parked
                    .guest_thread
                    .map(|thread| (thread, StackRoots::default()))
            })
            .collect();
        if let Some(shutdown) = &self.runtime.shutdown {
            shutdown.gc_roots(&mut base.values);
        }
        base.values.push(self.runtime.globals);
        base.values.push(self.runtime.thread_environment);
        base.values.extend(self.runtime.main_thread);
        base.values.extend(self.runtime.current_thread);
        base.values
            .extend(self.runtime.cdata_constants.values().copied());
        if let Some(report) = &self.runtime.last_failure {
            base.values.extend(
                super::super::gc::failure_roots(report)
                    .into_iter()
                    .filter(|&value| self.runtime.heap.validate(value).is_ok()),
            );
        }
        let mut cursor_slots = BTreeMap::new();
        if let Some(driver) = &self.runtime.driver {
            driver_roots(driver, &self.runtime.heap, &mut base, &mut cursor_slots);
        }
        for parked in self.runtime.parked_runs.values() {
            let scan = parked
                .guest_thread
                .map(|thread| guests.get_mut(&thread).unwrap())
                .unwrap_or(&mut base);
            scan.values.push(parked.thread_environment);
            scan.values.extend(parked.current_thread);
            if let Some(report) = &parked.last_failure {
                scan.values.extend(
                    super::super::gc::failure_roots(report)
                        .into_iter()
                        .filter(|&value| self.runtime.heap.validate(value).is_ok()),
                );
            }
            driver_roots(&parked.driver, &self.runtime.heap, scan, &mut cursor_slots);
        }
        for (&frame, &environment) in &self.runtime.environments {
            if let Some(owner) = guest_owner(frame, &owners) {
                guests.get_mut(&owner).unwrap().values.push(environment);
            } else {
                base.values.push(environment);
            }
        }
        let activations: Vec<_> = self
            .runtime
            .activations
            .iter()
            .map(|(&frame, &closure)| (frame, closure))
            .collect();
        for (frame, closure) in activations {
            let scan = if let Some(owner) = guest_owner(frame, &owners) {
                guests.get_mut(&owner).unwrap()
            } else {
                &mut base
            };
            scan.values.push(closure);
            if self
                .runtime
                .driver
                .iter()
                .any(|d| d.frames.contains_key(&frame))
                || self
                    .runtime
                    .parked_runs
                    .values()
                    .any(|parked| parked.driver.frames.contains_key(&frame))
            {
                continue;
            }
            let prototype = self
                .runtime
                .closure_prototype(closure)
                .map_err(|e| self.object_error(e))?;
            for slot in 0..self.runtime.module.prototypes()[prototype].max_stack_size {
                scan.addresses.insert(frame + u64::from(slot) * 16);
            }
        }
        for &(frame, slot) in self.runtime.close_slots.keys() {
            let address = frame + u64::from(slot) * 16;
            let scan = if let Some(owner) = guest_owner(frame, &owners) {
                guests.get_mut(&owner).unwrap()
            } else {
                &mut base
            };
            scan.addresses.insert(address);
            scan.dead_slots.remove(&address);
        }
        let mut open = BTreeMap::new();
        let cells: Vec<_> = self
            .runtime
            .open
            .iter()
            .map(|(&(frame, _), &id)| (frame, id))
            .collect();
        for (frame, id) in cells {
            let UpvalueState::Open { address, .. } =
                self.runtime.cell(id).map_err(|e| self.object_error(e))?
            else {
                return Err(self.object_error(RuntimeError::InvalidCapture));
            };
            let value = self.read_slot(address)?;
            let scan = if let Some(owner) = guest_owner(frame, &owners) {
                guests.get_mut(&owner).unwrap()
            } else {
                &mut base
            };
            scan.values.push(id.0);
            scan.values.push(value);
            open.insert(id.0, value);
            scan.addresses.remove(&address);
            scan.dead_slots.remove(&address);
        }
        for scan in std::iter::once(&mut base).chain(guests.values_mut()) {
            for address in std::mem::take(&mut scan.addresses) {
                let value = self.read_internal_slot(address)?;
                if cursor_slots.get(&address) == Some(&value) {
                    continue;
                }
                self.runtime
                    .heap
                    .validate(value)
                    .map_err(|e| self.object_error(e))?;
                scan.values.push(value);
            }
        }
        let thread_roots: BTreeMap<_, _> = guests
            .iter_mut()
            .map(|(&thread, scan)| (thread, std::mem::take(&mut scan.values)))
            .collect();
        let marked = self
            .runtime
            .heap
            .collection_marks(
                &base.values,
                &open,
                &thread_roots,
                matches!(
                    self.runtime.module.header().version,
                    flua::Version::Lua52 | flua::Version::Lua53 | flua::Version::Lua54
                ),
                allow_finalizers,
            )
            .map_err(|e| self.object_error(e))?;
        let dead_runs: Vec<_> = self
            .runtime
            .parked_runs
            .iter()
            .filter_map(|(&serial, parked)| parked.guest_thread.map(|thread| (serial, thread)))
            .filter_map(
                |(serial, thread)| match marked.contains(&self.runtime.heap, thread) {
                    Ok(false) => Some(Ok((serial, thread))),
                    Ok(true) => None,
                    Err(error) => Some(Err(error)),
                },
            )
            .collect::<Result<_, _>>()
            .map_err(|e| self.object_error(e))?;
        let dead_threads: BTreeSet<_> = dead_runs.iter().map(|&(_, thread)| thread).collect();
        let dead_frames: BTreeSet<_> = owners
            .iter()
            .filter(|&(_, thread)| dead_threads.contains(thread))
            .map(|(&frame, _)| frame)
            .collect();
        let mut dead_slots = base.dead_slots;
        for scan in guests.values() {
            dead_slots.extend(scan.dead_slots.iter().copied());
        }
        for &(serial, _) in &dead_runs {
            let parked = &self.runtime.parked_runs[&serial];
            for frame in parked.driver.frames.values() {
                dead_slots.extend(frame.initialized.iter().copied());
            }
        }
        for &(frame, slot) in self
            .runtime
            .open
            .keys()
            .chain(self.runtime.close_slots.keys())
        {
            if dead_frames.contains(&frame) {
                dead_slots.insert(frame + u64::from(slot) * 16);
            }
        }
        // Native collectors clear dead stack space before reclaiming its
        // objects. Do the same for disjoint logical caller argument windows,
        // so a later safepoint never reads stale boxed handles. A refusing
        // store can leave a nil-cleared prefix, but never commits a heap sweep.
        let request = architectura_core::MemoryAccessRequest::new(
            crate::lua::LUA_STATE_SPACE,
            64,
            128,
            8,
            architectura_core::MemoryEndian::Little,
        );
        let nil = BitVector::from_u128(0, 128).unwrap();
        for address in dead_slots {
            self.inner
                .store_memory(&BitVector::from_u64(address, 64).unwrap(), &nil, &request)?;
        }
        // Lua frees unreachable coroutine stacks by closing their captured
        // cells without running __close methods. Publish snapshots only after
        // all host memory reads and nil stores have succeeded.
        let detached_cells: Vec<_> = self
            .runtime
            .open
            .iter()
            .filter(|&(&(frame, _), _)| dead_frames.contains(&frame))
            .map(|(&key, &id)| (key, id, open[&id.0]))
            .collect();
        for (key, id, value) in detached_cells {
            self.runtime
                .set_cell(id, UpvalueState::Closed(value))
                .map_err(|e| self.object_error(e))?;
            self.runtime.open.remove(&key);
        }
        self.runtime
            .close_slots
            .retain(|&(frame, _), _| !dead_frames.contains(&frame));
        self.runtime
            .environments
            .retain(|&frame, _| !dead_frames.contains(&frame));
        self.runtime
            .activations
            .retain(|&frame, _| !dead_frames.contains(&frame));
        for (serial, _) in dead_runs {
            self.runtime.parked_runs.remove(&serial);
        }
        let stats = self.runtime.heap.sweep(&marked);
        let heap = &self.runtime.heap;
        self.callbacks
            .retain(|&value, _| heap.validate(value).is_ok());
        self.protected_callbacks
            .retain(|&value, _| heap.validate(value).is_ok());
        self.pairs_callbacks
            .retain(|&value| heap.validate(value).is_ok());
        self.string_iterators
            .retain(|&value, _| heap.validate(value).is_ok());
        self.runtime
            .closure_cache
            .retain(|_, value| heap.validate(*value).is_ok());
        for value in &mut self.string_arithmetic_callbacks {
            if heap.validate(*value).is_err() {
                *value = 0;
            }
        }
        Ok(stats)
    }
}
