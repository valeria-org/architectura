//! Explicit strong/weak heap collection and host roots. Runtime safepoints live in
//! driver::gc; no collection is hidden inside a heap allocation.
use super::*;
use std::collections::BTreeSet;

/// Heap-scoped, non-reused host-root identity. Release it explicitly when the
/// host no longer needs the value; copying a token does not create a new root.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RootId {
    namespace: u32,
    serial: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CollectionStats {
    pub objects_collected: usize,
    pub objects_remaining: usize,
    pub string_bytes_collected: usize,
    pub table_entries_collected: usize,
}

#[derive(Clone, Copy, Default)]
struct WeakMode {
    keys: bool,
    values: bool,
}

pub(super) struct CollectionPlan {
    marked: BTreeSet<usize>,
    clears: BTreeMap<usize, Vec<Key>>,
    finalizers: Vec<u128>,
}
impl CollectionPlan {
    pub(super) fn contains(&self, heap: &LuaHeap, value: u128) -> Result<bool, RuntimeError> {
        Ok(self.marked.contains(&heap.index(value)?))
    }
}

#[derive(Default)]
struct MarkState {
    marked: BTreeSet<usize>,
    weak_tables: BTreeMap<usize, WeakMode>,
    ephemerons: BTreeMap<usize, Vec<u128>>,
}

fn key_object(key: Key) -> Option<u128> {
    match key {
        Key::Object(tag, id) => Some(u128::from(tag) << 64 | u128::from(id)),
        _ => None,
    }
}
fn weak_object(value: u128) -> bool {
    matches!(value >> 64, 5..=8 | 10)
}

impl LuaHeap {
    /// Install or clear LuaJIT's ERRFIN VM-event function. The handler receives
    /// the original boxed error from a failed finalizer. Only Lua and native
    /// functions qualify, matching the native VM event table's function check.
    /// The heap roots the handler until it is replaced or cleared.
    pub fn set_errfin_handler(&mut self, handler: u128) -> Result<(), RuntimeError> {
        if !matches!(
            self.finalizer_version,
            flua::Version::LuaJit21 | flua::Version::LuaJit21BitOps
        ) {
            return Err(RuntimeError::UnsupportedCollection);
        }
        self.validate(handler)?;
        if handler != 0 && !matches!(handler >> 64, 6 | 7) {
            return Err(RuntimeError::TypeError);
        }
        self.errfin_handler = handler;
        Ok(())
    }

    /// Host-side equivalent of LuaJIT `ffi.gc` for an external pointer or
    /// aggregate cdata object. The target binding classifies its ctype and
    /// calls this only for eligible objects. `None` cancels a registration;
    /// replacing an existing callable preserves its scheduling position.
    pub fn set_cdata_finalizer(
        &mut self,
        value: u128,
        callable: Option<u128>,
    ) -> Result<(), RuntimeError> {
        if !matches!(
            self.finalizer_version,
            flua::Version::LuaJit21 | flua::Version::LuaJit21BitOps
        ) || self.finalizer_shutdown
        {
            return Err(RuntimeError::UnsupportedCollection);
        }
        if !matches!(self.cdata(value)?, CdataValue::External { .. }) {
            return Err(RuntimeError::TypeError);
        }
        if let Some(method) = callable {
            self.validate(method)?;
            if !matches!(method >> 64, 6..=8) {
                return Err(RuntimeError::TypeError);
            }
            if method >> 64 == 8 && !matches!(self.cdata(method)?, CdataValue::External { .. }) {
                return Err(RuntimeError::TypeError);
            }
        }
        let index = self.index(value)?;
        if let Some(method) = callable {
            if let Some((_, old)) = self.cdata_finalizers.get_mut(&index) {
                *old = method;
            } else {
                self.next_finalizer = self
                    .next_finalizer
                    .checked_add(1)
                    .ok_or(RuntimeError::ObjectLimit)?;
                self.cdata_finalizers
                    .insert(index, (self.next_finalizer, method));
            }
        } else {
            self.cdata_finalizers.remove(&index);
            self.pending_finalizers.retain(|&pending| pending != value);
        }
        Ok(())
    }

    /// Keep a host-owned value alive across explicit collections. Root count
    /// is independently bounded by HeapLimits::objects. Scalars are admitted.
    pub fn root(&mut self, value: u128) -> Result<RootId, RuntimeError> {
        self.validate(value)?;
        if self.roots.len() >= self.limits.objects {
            return Err(RuntimeError::ObjectLimit);
        }
        let serial = self
            .next_root
            .checked_add(1)
            .ok_or(RuntimeError::ObjectLimit)?;
        self.next_root = serial;
        self.roots.insert(serial, value);
        Ok(RootId {
            namespace: self.namespace,
            serial,
        })
    }
    pub fn root_value(&self, root: RootId) -> Result<u128, RuntimeError> {
        if root.namespace != self.namespace {
            return Err(RuntimeError::InvalidHandle);
        }
        self.roots
            .get(&root.serial)
            .copied()
            .ok_or(RuntimeError::InvalidHandle)
    }
    /// Release one token. The returned value needs another root or inclusion
    /// in the next collection's extra roots if the host keeps using it.
    pub fn release_root(&mut self, root: RootId) -> Result<u128, RuntimeError> {
        if root.namespace != self.namespace {
            return Err(RuntimeError::InvalidHandle);
        }
        self.roots
            .remove(&root.serial)
            .ok_or(RuntimeError::InvalidHandle)
    }

    fn collection_field(&self, table: usize, name: &[u8]) -> Result<u128, RuntimeError> {
        let Some(&mt) = self.table_metatables.get(&table) else {
            return Ok(0);
        };
        let Some(&key) = self.strings.get(name) else {
            return Ok(0);
        };
        self.raw_get(mt, key)
    }

    fn weak_mode(&self, table: usize) -> Result<WeakMode, RuntimeError> {
        let value = self.collection_field(table, b"__mode")?;
        let mut mode = WeakMode::default();
        if value >> 64 == 4 {
            // The VMs inspect a NUL-terminated C string, not the full Lua byte
            // sequence. Numeric/boolean fields are not coerced to strings.
            for &byte in self.string(value)?.iter().take_while(|&&byte| byte != 0) {
                mode.keys |= byte == b'k';
                mode.values |= byte == b'v';
            }
        }
        Ok(mode)
    }

    fn weak_dead(&self, value: u128, marked: &BTreeSet<usize>) -> Result<bool, RuntimeError> {
        Ok(weak_object(value) && !marked.contains(&self.index(value)?))
    }

    pub(super) fn collection_marks(
        &self,
        roots: &[u128],
        open: &BTreeMap<u128, u128>,
        threads: &BTreeMap<u128, Vec<u128>>,
        modern_puc: bool,
        allow_finalizers: bool,
    ) -> Result<CollectionPlan, RuntimeError> {
        let mut pending = roots.to_vec();
        pending.extend(self.roots.values().copied());
        pending.extend(self.base_metatables);
        pending.extend(self.pending_finalizers.iter().copied());
        pending.extend(self.cdata_finalizers.values().map(|(_, method)| *method));
        pending.push(self.errfin_handler);
        let mut state = MarkState::default();
        self.trace_marks(&mut pending, open, threads, modern_puc, &mut state)?;
        let mut candidates: Vec<_> = self
            .finalizers
            .iter()
            .filter(|(index, _)| !state.marked.contains(index))
            .map(|(&index, &order)| (order, index))
            .collect();
        candidates.extend(
            self.cdata_finalizers
                .iter()
                .filter(|(index, _)| !state.marked.contains(index))
                .map(|(&index, &(order, _))| (order, index)),
        );
        candidates.sort_unstable_by(|a, b| b.cmp(a));
        if !allow_finalizers && (!candidates.is_empty() || !self.pending_finalizers.is_empty()) {
            return Err(RuntimeError::UnsupportedCollection);
        }
        // Weak values disappear before transient resurrection. Weak keys and
        // weak tables first discovered through finalizers use the later marks.
        let mut clears = self.weak_clears(&state, &state.marked, false)?;
        let finalizers: Vec<_> = candidates
            .into_iter()
            .map(|(_, index)| {
                let tag = if self.cdata_finalizers.contains_key(&index) {
                    CDATA_TAG
                } else {
                    TABLE_TAG
                };
                tag | (u128::from(self.namespace) << 32) | (index as u128 + 1)
            })
            .collect();
        pending.extend(finalizers.iter().copied());
        self.trace_marks(&mut pending, open, threads, modern_puc, &mut state)?;
        for (index, keys) in self.weak_clears(&state, &state.marked, true)? {
            clears.entry(index).or_default().extend(keys);
        }
        Ok(CollectionPlan {
            marked: state.marked,
            clears,
            finalizers,
        })
    }

    fn trace_marks(
        &self,
        pending: &mut Vec<u128>,
        open: &BTreeMap<u128, u128>,
        threads: &BTreeMap<u128, Vec<u128>>,
        modern_puc: bool,
        state: &mut MarkState,
    ) -> Result<(), RuntimeError> {
        let MarkState {
            marked,
            weak_tables,
            ephemerons,
        } = state;
        while let Some(value) = pending.pop() {
            if value >> 64 != 255 {
                self.validate(value)?;
            }
            if value >> 64 < 4 {
                continue;
            }
            let index = self.index(value)?;
            if !marked.insert(index) {
                continue;
            }
            // Wake values waiting on this key, reaching the ephemeron fixed
            // point without repeatedly scanning every weak table.
            if let Some(values) = ephemerons.remove(&index) {
                pending.extend(values);
            }
            match &self.objects[&index] {
                Object::String(_) | Object::Cdata(_) => {}
                Object::Thread(thread) => {
                    pending.push(thread.entry);
                    pending.extend(thread.error);
                    if let Some(stack) = threads.get(&value) {
                        pending.extend(stack.iter().copied());
                    }
                }
                Object::Native(roots) => pending.extend(roots.iter().copied()),
                Object::Table(data) => {
                    let mode = self.weak_mode(index)?;
                    if mode.keys || mode.values {
                        weak_tables.insert(index, mode);
                    }
                    if let Some(&mt) = self.table_metatables.get(&index) {
                        pending.push(mt);
                    }
                    for (&key, &value) in &data.entries {
                        let object = key_object(key);
                        if let Some(key) = object
                            && (!mode.keys || !weak_object(key))
                        {
                            pending.push(key);
                        }
                        if modern_puc
                            && mode.keys
                            && !mode.values
                            && let Some(key) = object.filter(|&key| weak_object(key))
                        {
                            let key = self.index(key)?;
                            if !marked.contains(&key) {
                                ephemerons.entry(key).or_default().push(value);
                                continue;
                            }
                        }
                        // Strings/scalars are never weak; legacy 5.1/JIT
                        // weak-key tables mark all their values strongly.
                        if !mode.values || !weak_object(value) {
                            pending.push(value);
                        }
                    }
                }
                Object::Closure {
                    upvalues,
                    environment,
                    ..
                } => {
                    pending.push(*environment);
                    pending.extend(upvalues.iter().map(|id| id.0));
                }
                Object::Upvalue(UpvalueState::Closed(value)) => pending.push(*value),
                Object::Upvalue(UpvalueState::Open { .. }) => {
                    pending.push(*open.get(&value).ok_or(RuntimeError::InvalidCapture)?)
                }
            }
        }
        Ok(())
    }

    fn weak_clears(
        &self,
        state: &MarkState,
        marked: &BTreeSet<usize>,
        keys: bool,
    ) -> Result<BTreeMap<usize, Vec<Key>>, RuntimeError> {
        let mut clears = BTreeMap::new();
        for (&index, mode) in &state.weak_tables {
            let Object::Table(data) = &self.objects[&index] else {
                unreachable!()
            };
            let mut dead = vec![];
            for (&key, &value) in &data.entries {
                let dead_key = keys
                    && mode.keys
                    && match key_object(key) {
                        Some(key) => self.weak_dead(key, marked)?,
                        None => false,
                    };
                if dead_key || mode.values && self.weak_dead(value, marked)? {
                    dead.push(key);
                }
            }
            if !dead.is_empty() {
                clears.insert(index, dead);
            }
        }
        Ok(clears)
    }

    pub(super) fn sweep(&mut self, plan: &CollectionPlan) -> CollectionStats {
        let before = self.objects.len();
        let bytes = self.string_bytes;
        let entries = self.table_entries;
        for (index, keys) in &plan.clears {
            let Object::Table(data) = self.objects.get_mut(index).unwrap() else {
                unreachable!()
            };
            for key in keys {
                if data.entries.remove(key).is_some() {
                    data.dead.insert(*key);
                }
            }
        }
        let marked = &plan.marked;
        self.objects.retain(|index, _| marked.contains(index));
        self.strings
            .retain(|_, value| marked.contains(&((*value as u32 - 1) as usize)));
        self.table_metatables
            .retain(|index, _| marked.contains(index));
        self.finalizers.retain(|index, _| marked.contains(index));
        self.cdata_finalizers
            .retain(|index, _| marked.contains(index));
        self.finalized_52.retain(|index| marked.contains(index));
        if self.finalizer_version == flua::Version::Lua52 {
            self.finalized_52
                .extend(plan.finalizers.iter().map(|v| (*v as u32 - 1) as usize));
        }
        self.pending_finalizers
            .extend(plan.finalizers.iter().copied());
        self.string_bytes = self
            .objects
            .values()
            .map(|object| match object {
                Object::String(s) => s.len(),
                _ => 0,
            })
            .sum();
        self.table_entries = self
            .objects
            .values()
            .map(|object| match object {
                Object::Table(t) => t.entries.len(),
                _ => 0,
            })
            .sum();
        self.table_slots = self
            .objects
            .values()
            .map(|object| match object {
                Object::Table(t) => t.entries.len() + t.dead.len() + t.reserved_slots,
                _ => 0,
            })
            .sum();
        CollectionStats {
            objects_collected: before - self.objects.len(),
            objects_remaining: self.objects.len(),
            string_bytes_collected: bytes - self.string_bytes,
            table_entries_collected: entries - self.table_entries,
        }
    }
}

pub(super) fn error_roots(error: &crate::reference::EnvironmentError, roots: &mut Vec<u128>) {
    if let crate::reference::EnvironmentError::ArchitecturalValueFault { kind, value } = error
        && matches!(*kind, LUA_RAISED_ERROR | LUA_FINALIZER_ERROR)
        && value.bits() == 128
    {
        roots.push(u128::from(value.low_u64()) | u128::from(value.limbs()[1]) << 64);
    }
}

pub(super) fn execution_error_roots(
    execution: &crate::reference::ReferenceExecution,
    roots: &mut Vec<u128>,
) {
    for event in &execution.trace {
        if let crate::reference::ReferenceTraceEvent::FaultWithValue { kind, value } = event
            && matches!(*kind, LUA_RAISED_ERROR | LUA_FINALIZER_ERROR)
            && value.bits() == 128
        {
            roots.push(u128::from(value.low_u64()) | u128::from(value.limbs()[1]) << 64);
        }
    }
    for event in &execution.outcome.events {
        if let crate::reference::ExecutionEvent::Opaque {
            fault: Some(error), ..
        } = event
        {
            error_roots(error, roots);
        }
    }
}

pub(super) fn failure_roots(report: &RunFailureReport) -> Vec<u128> {
    let mut roots = vec![];
    error_roots(&report.error, &mut roots);
    for failure in &report.handler_failures {
        roots.push(failure.original);
        error_roots(&failure.error, &mut roots);
    }
    for close in &report.close_failures {
        for failure in &close.cause_handler_failures {
            roots.push(failure.original);
            error_roots(&failure.error, &mut roots);
        }
        if let Some(cause) = &close.cause {
            error_roots(cause, &mut roots);
        }
        error_roots(&close.error, &mut roots);
    }
    for frame in report.frames.iter().chain(
        report
            .close_failures
            .iter()
            .flat_map(|close| close.cause_frames.iter()),
    ) {
        roots.push(frame.callable);
        error_roots(&frame.error, &mut roots);
        for error in &frame.cleanup_errors {
            error_roots(error, &mut roots);
        }
        if let Some(execution) = &frame.execution {
            execution_error_roots(execution, &mut roots);
        }
    }
    roots
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exhausting_monotonic_ids_never_reuses_a_collected_handle() {
        let mut heap = LuaHeap::new(HeapLimits::default()).unwrap();
        heap.next_object = u32::MAX - 1;
        let last = heap.new_table().unwrap();
        assert_eq!(last as u32, u32::MAX);
        heap.validate(last).unwrap();
        assert_eq!(heap.new_table(), Err(RuntimeError::ObjectLimit));
        let marks = heap
            .collection_marks(&[], &BTreeMap::new(), &BTreeMap::new(), true, false)
            .unwrap();
        assert_eq!(heap.sweep(&marks).objects_collected, 1);
        assert_eq!(heap.object_count(), 0);
        assert_eq!(heap.validate(last), Err(RuntimeError::InvalidHandle));
        assert_eq!(heap.new_table(), Err(RuntimeError::ObjectLimit));
    }
}
