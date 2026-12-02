//! Bounded concrete object services for lifted Lua instructions.
//!
//! This heap uses abstract handles, never native Lua pointers. Handles belong
//! to one heap, are not reused, and keep object identity stable. This initial
//! adapter supports strings/tables/globals, shared upvalues/closures, coroutine
//! thread values and bounded execution of lifted calls, indexing, comparisons,
//! lengths and concatenation.
//! Explicit collection with weak/ephemeron tables is supported at host/callback
//! safepoints, including dialect-specific table finalizers and explicit consuming
//! shutdown. Automatic/native GC profiles and remaining metamethod families need
//! further work.
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::atomic::{AtomicU32, Ordering},
};

use crate::lua::{LuaConstant, LuaModule, FALSE_VALUE, TRUE_VALUE};

pub const STRING_TAG: u128 = 4u128 << 64;
pub const TABLE_TAG: u128 = 5u128 << 64;
pub const CLOSURE_TAG: u128 = 6u128 << 64;
pub const NATIVE_TAG: u128 = 7u128 << 64;
pub const CDATA_TAG: u128 = 8u128 << 64;
pub const THREAD_TAG: u128 = 10u128 << 64;
const UPVALUE_TAG: u128 = 255u128 << 64;

#[derive(Clone, Copy, Debug)]
pub struct HeapLimits {
    /// Live GC-object count (including closures and cells), and independent
    /// maxima for host roots, extra collection roots and activation/environment
    /// bindings and pending TBC slots (including detached shutdown entries).
    /// Collected ids are never reused.
    pub objects: usize,
    /// Total bytes in distinct interned strings.
    pub string_bytes: usize,
    /// Total live entries across all tables, including globals. Retained
    /// deleted-key traversal slots have a separate derived cap of twice this
    /// value; new keys can reuse slots in the same table.
    pub table_entries: usize,
}
impl Default for HeapLimits {
    fn default() -> Self {
        Self {
            objects: 65_536,
            string_bytes: 16 * 1024 * 1024,
            table_entries: 1_048_576,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeError {
    InvalidValue,
    InvalidHandle,
    InvalidConstant,
    TypeError,
    InvalidKey,
    InvalidNextKey,
    ObjectLimit,
    StringLimit,
    TableEntryLimit,
    TableSlotLimit,
    UnsupportedConstant,
    UnsupportedLibrary,
    UnsupportedCollection,
    InvalidActivation,
    InvalidCapture,
    AddressOverflow,
    ValueLimit,
    InstructionLimit,
    CallDepthLimit,
    InvalidFrameState,
    NonClosableValue,
    TableOverflow,
    IndexChainLoop,
    NewIndexChainLoop,
    OrderError,
    LengthError,
    ConcatError,
    ArithmeticError,
    BitwiseError,
    IntegerRepresentationError,
    ForInitialError,
    ForLimitError,
    ForStepError,
}
impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Lua runtime: {self:?}")
    }
}
impl std::error::Error for RuntimeError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Boolean(bool),
    Integer(i64),
    Float(u64),
    Object(u64, u64),
}
#[derive(Debug, Default)]
struct TableData {
    entries: BTreeMap<Key, u128>,
    /// Deleted keys retain their traversal position until this table reuses a
    /// slot. They do not hold GC objects alive.
    dead: BTreeSet<Key>,
    /// Empty array/hash slots retained by preallocation or table.clear.
    reserved_slots: usize,
    /// Explicit array allocation lower bound from constructors and SETLIST.
    array_capacity: usize,
}
#[derive(Debug)]
enum Object {
    String(Vec<u8>),
    Table(TableData),
    Closure {
        prototype: usize,
        upvalues: Vec<UpvalueId>,
        environment: u128,
    },
    Upvalue(UpvalueState),
    Native(Vec<u128>),
    Cdata(CdataValue),
    Thread(ThreadData),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThreadState {
    New,
    Running,
    Suspended(driver::ParkedRunId),
    Closing(driver::ParkedRunId),
    Dead,
}

#[derive(Clone, Copy, Debug)]
struct ThreadData {
    entry: u128,
    state: ThreadState,
    error: Option<u128>,
    config: driver::RunConfig,
}

/// LuaJIT cdata: three serialized constant forms and one host-managed form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CdataValue {
    Int64(i64),
    Uint64(u64),
    /// IEEE-754 binary64 bit patterns, preserving NaN payloads and signed zero.
    Complex64 {
        real: u64,
        imag: u64,
    },
    /// Host-owned ctype identity and payload token. The target FFI binding
    /// interprets both fields; serialized bytecode never produces this form.
    External {
        ctype: u64,
        payload: u64,
    },
}

/// Opaque cell identity, shared by all closures capturing the same variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct UpvalueId(u128);
#[derive(Clone, Copy, Debug)]
enum UpvalueState {
    Open { frame: u64, slot: u32, address: u64 },
    Closed(u128),
}

static NEXT_HEAP: AtomicU32 = AtomicU32::new(1);

/// A stable-handle, bounded live-object store. Object ids are never reused;
/// collecting an object releases its storage without aliasing stale handles.
#[derive(Debug)]
pub struct LuaHeap {
    namespace: u32,
    objects: BTreeMap<usize, Object>,
    next_object: u32,
    roots: BTreeMap<u64, u128>,
    next_root: u64,
    strings: BTreeMap<Vec<u8>, u128>,
    table_metatables: BTreeMap<usize, u128>,
    finalizer_version: flua::Version,
    finalizers: BTreeMap<usize, u64>,
    /// LuaJIT ffi.gc registrations: registration order and strongly held callable.
    cdata_finalizers: BTreeMap<usize, (u64, u128)>,
    /// Optional LuaJIT ERRFIN VM-event handler, retained as a GC root.
    errfin_handler: u128,
    next_finalizer: u64,
    finalized_52: std::collections::BTreeSet<usize>,
    pending_finalizers: std::collections::VecDeque<u128>,
    finalizer_shutdown: bool,
    /// Nil, boolean, number, string, function (Lua/native), and thread.
    base_metatables: [u128; 6],
    string_bytes: usize,
    table_entries: usize,
    table_slots: usize,
    limits: HeapLimits,
}
impl LuaHeap {
    pub fn new(limits: HeapLimits) -> Result<Self, RuntimeError> {
        #[allow(deprecated)]
        let namespace = NEXT_HEAP
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| RuntimeError::ObjectLimit)?;
        Ok(Self {
            namespace,
            objects: BTreeMap::new(),
            next_object: 0,
            roots: BTreeMap::new(),
            next_root: 0,
            strings: BTreeMap::new(),
            table_metatables: BTreeMap::new(),
            finalizer_version: flua::Version::Lua51,
            finalizers: BTreeMap::new(),
            cdata_finalizers: BTreeMap::new(),
            errfin_handler: 0,
            next_finalizer: 0,
            finalized_52: std::collections::BTreeSet::new(),
            pending_finalizers: std::collections::VecDeque::new(),
            finalizer_shutdown: false,
            base_metatables: [0; 6],
            string_bytes: 0,
            table_entries: 0,
            table_slots: 0,
            limits,
        })
    }
    fn insert(&mut self, object: Object, tag: u128) -> Result<u128, RuntimeError> {
        if self.objects.len() >= self.limits.objects || self.next_object == u32::MAX {
            return Err(RuntimeError::ObjectLimit);
        }
        let index = self.next_object as usize;
        let handle = u64::from(self.namespace) << 32 | (u64::from(self.next_object) + 1);
        self.next_object += 1;
        self.objects.insert(index, object);
        Ok(tag | u128::from(handle))
    }
    fn index(&self, value: u128) -> Result<usize, RuntimeError> {
        let id = value as u64;
        if id >> 32 != u64::from(self.namespace) || id as u32 == 0 {
            return Err(RuntimeError::InvalidHandle);
        }
        let index = (id as u32 - 1) as usize;
        let object = self
            .objects
            .get(&index)
            .ok_or(RuntimeError::InvalidHandle)?;
        let tag = match object {
            Object::String(_) => STRING_TAG,
            Object::Table(_) => TABLE_TAG,
            Object::Closure { .. } => CLOSURE_TAG,
            Object::Upvalue(_) => UPVALUE_TAG,
            Object::Native(_) => NATIVE_TAG,
            Object::Cdata(_) => CDATA_TAG,
            Object::Thread(_) => THREAD_TAG,
        };
        if value & (!0u128 << 64) != tag {
            return Err(RuntimeError::InvalidHandle);
        }
        Ok(index)
    }
    pub fn validate(&self, value: u128) -> Result<(), RuntimeError> {
        match value >> 64 {
            0 if value != 0 => Err(RuntimeError::InvalidValue),
            0 | 2 | 3 => Ok(()),
            1 if matches!(value, FALSE_VALUE | TRUE_VALUE) => Ok(()),
            4..=8 | 10 => self.index(value).map(|_| ()),
            _ => Err(RuntimeError::InvalidValue),
        }
    }
    pub(super) fn set_native_roots(
        &mut self,
        native: u128,
        roots: &[u128],
    ) -> Result<(), RuntimeError> {
        for &root in roots {
            self.validate(root)?;
        }
        let index = self.index(native)?;
        let Some(Object::Native(captures)) = self.objects.get_mut(&index) else {
            return Err(RuntimeError::InvalidHandle);
        };
        captures.clear();
        captures.extend_from_slice(roots);
        Ok(())
    }
    fn native_roots(&self, native: u128) -> Result<&[u128], RuntimeError> {
        let index = self.index(native)?;
        match self.objects.get(&index) {
            Some(Object::Native(roots)) => Ok(roots),
            _ => Err(RuntimeError::TypeError),
        }
    }
    pub fn intern(&mut self, bytes: &[u8]) -> Result<u128, RuntimeError> {
        if let Some(&value) = self.strings.get(bytes) {
            return Ok(value);
        }
        let total = self
            .string_bytes
            .checked_add(bytes.len())
            .filter(|&n| n <= self.limits.string_bytes)
            .ok_or(RuntimeError::StringLimit)?;
        let value = self.insert(Object::String(bytes.to_vec()), STRING_TAG)?;
        self.strings.insert(bytes.to_vec(), value);
        self.string_bytes = total;
        Ok(value)
    }
    pub fn string(&self, value: u128) -> Result<&[u8], RuntimeError> {
        self.validate(value)?;
        if value >> 64 != 4 {
            return Err(RuntimeError::TypeError);
        }
        match &self.objects[&self.index(value)?] {
            Object::String(s) => Ok(s),
            _ => Err(RuntimeError::TypeError),
        }
    }
    /// Inspect cdata without conflating its value with its heap identity.
    /// Table keys use the handle; target FFI bindings interpret external data.
    pub fn cdata(&self, value: u128) -> Result<CdataValue, RuntimeError> {
        self.validate(value)?;
        if value >> 64 != 8 {
            return Err(RuntimeError::TypeError);
        }
        match &self.objects[&self.index(value)?] {
            Object::Cdata(data) => Ok(*data),
            _ => Err(RuntimeError::TypeError),
        }
    }
    /// Allocate LuaJIT cdata with fresh identity, including host-managed forms.
    pub fn new_cdata(&mut self, value: CdataValue) -> Result<u128, RuntimeError> {
        self.insert(Object::Cdata(value), CDATA_TAG)
    }
    fn new_thread(&mut self, entry: u128, config: driver::RunConfig) -> Result<u128, RuntimeError> {
        if entry != 0 {
            self.validate(entry)?;
            if !matches!(entry >> 64, 6 | 7) {
                return Err(RuntimeError::TypeError);
            }
        }
        self.insert(
            Object::Thread(ThreadData {
                entry,
                state: ThreadState::New,
                error: None,
                config,
            }),
            THREAD_TAG,
        )
    }
    fn thread(&self, value: u128) -> Result<ThreadData, RuntimeError> {
        let index = self.index(value)?;
        match self.objects.get(&index) {
            Some(Object::Thread(thread)) => Ok(*thread),
            _ => Err(RuntimeError::TypeError),
        }
    }
    fn set_thread_state(&mut self, value: u128, state: ThreadState) -> Result<(), RuntimeError> {
        let index = self.index(value)?;
        match self.objects.get_mut(&index) {
            Some(Object::Thread(thread)) => {
                thread.state = state;
                if state == ThreadState::Dead {
                    thread.entry = 0;
                }
                Ok(())
            }
            _ => Err(RuntimeError::TypeError),
        }
    }
    fn set_thread_error(&mut self, value: u128, error: Option<u128>) -> Result<(), RuntimeError> {
        if let Some(error) = error {
            self.validate(error)?;
        }
        let index = self.index(value)?;
        match self.objects.get_mut(&index) {
            Some(Object::Thread(thread)) => {
                thread.error = error;
                Ok(())
            }
            _ => Err(RuntimeError::TypeError),
        }
    }
    pub fn new_table(&mut self) -> Result<u128, RuntimeError> {
        self.insert(Object::Table(TableData::default()), TABLE_TAG)
    }
    /// Allocate an abstract table with retained empty array/hash slots.
    /// Hosts still supply native traversal and border policies separately.
    pub fn new_table_with_capacity(
        &mut self,
        array_slots: usize,
        hash_slots: usize,
    ) -> Result<u128, RuntimeError> {
        let reserved_slots = array_slots
            .checked_add(hash_slots)
            .ok_or(RuntimeError::TableSlotLimit)?;
        let total = self
            .table_slots
            .checked_add(reserved_slots)
            .ok_or(RuntimeError::TableSlotLimit)?;
        if total > self.limits.table_entries.saturating_mul(2) {
            return Err(RuntimeError::TableSlotLimit);
        }
        let table = self.insert(
            Object::Table(TableData {
                reserved_slots,
                array_capacity: array_slots,
                ..TableData::default()
            }),
            TABLE_TAG,
        )?;
        self.table_slots = total;
        Ok(table)
    }
    /// Account for an explicit array expansion before Lua 5.4 SETLIST writes.
    /// Native placement and rehashing remain the host's responsibility.
    pub fn ensure_table_array_capacity(
        &mut self,
        table: u128,
        array_slots: usize,
    ) -> Result<(), RuntimeError> {
        self.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        let index = self.index(table)?;
        let Object::Table(data) = self.objects.get(&index).ok_or(RuntimeError::TypeError)? else {
            return Err(RuntimeError::TypeError);
        };
        if array_slots <= data.array_capacity {
            return Ok(());
        }
        let growth = array_slots - data.array_capacity;
        let total = self
            .table_slots
            .checked_add(growth)
            .ok_or(RuntimeError::TableSlotLimit)?;
        if total > self.limits.table_entries.saturating_mul(2) {
            return Err(RuntimeError::TableSlotLimit);
        }
        let Object::Table(data) = self.objects.get_mut(&index).unwrap() else {
            unreachable!()
        };
        data.array_capacity = array_slots;
        data.reserved_slots += growth;
        self.table_slots = total;
        Ok(())
    }
    /// Minimum array allocation explicitly represented in the abstract heap.
    pub fn table_array_capacity(&self, table: u128) -> Result<usize, RuntimeError> {
        self.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        let Object::Table(data) = self.objects.get(&self.index(table)?).unwrap() else {
            unreachable!()
        };
        Ok(data.array_capacity)
    }
    /// Remove every entry while retaining the table's abstract slot capacity
    /// and metatable, as LuaJIT's `table.clear` does.
    pub fn clear_table(&mut self, table: u128) -> Result<(), RuntimeError> {
        self.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        let index = self.index(table)?;
        let Object::Table(data) = self
            .objects
            .get_mut(&index)
            .ok_or(RuntimeError::TypeError)?
        else {
            return Err(RuntimeError::TypeError);
        };
        let live = data.entries.len();
        data.reserved_slots += live + data.dead.len();
        data.entries.clear();
        data.dead.clear();
        self.table_entries -= live;
        Ok(())
    }
    fn key(&self, value: u128) -> Result<Option<Key>, RuntimeError> {
        self.validate(value)?;
        Ok(match value >> 64 {
            0 => None,
            1 => Some(Key::Boolean(value == TRUE_VALUE)),
            2 => Some(Key::Integer(value as u64 as i64)),
            3 => {
                let n = f64::from_bits(value as u64);
                if n.is_nan() {
                    None
                }
                // Use the half-open signed range before any float-to-int cast.
                // This canonicalizes -0 and every exactly integral double,
                // without rounding an integer key through floating point.
                else if (-9223372036854775808.0..9223372036854775808.0).contains(&n)
                    && n.trunc() == n
                {
                    Some(Key::Integer(n as i64))
                } else {
                    Some(Key::Float(value as u64))
                }
            }
            tag => Some(Key::Object(tag as u64, value as u64)),
        })
    }
    pub fn raw_get(&self, table: u128, key: u128) -> Result<u128, RuntimeError> {
        self.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        let Object::Table(data) = &self.objects[&self.index(table)?] else {
            return Err(RuntimeError::TypeError);
        };
        Ok(self
            .key(key)?
            .and_then(|k| data.entries.get(&k).copied())
            .unwrap_or(0))
    }
    /// Return the next logical table entry in key order. Native array/hash
    /// traversal can choose a different order; hosts can bind that separately.
    pub fn raw_next(
        &self,
        table: u128,
        previous: u128,
        integer_width: Option<u8>,
        number_width: u8,
        integral_only: bool,
    ) -> Result<Option<(u128, u128)>, RuntimeError> {
        self.raw_next_layout(
            table,
            previous,
            integer_width,
            number_width,
            integral_only,
            false,
        )
    }
    /// Logical `next` for a LuaJIT dual-number build: signed-32 integer keys
    /// retain their integer tag, while wider numeric keys use doubles.
    pub fn raw_next_dualnum(
        &self,
        table: u128,
        previous: u128,
    ) -> Result<Option<(u128, u128)>, RuntimeError> {
        self.raw_next_layout(table, previous, Some(4), 8, false, true)
    }
    fn raw_next_key(
        &self,
        table: u128,
        previous: u128,
    ) -> Result<Option<(Key, u128)>, RuntimeError> {
        use std::ops::Bound::{Excluded, Unbounded};

        self.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        let Object::Table(data) = &self.objects[&self.index(table)?] else {
            unreachable!()
        };
        let entry = if previous == 0 {
            data.entries.iter().next()
        } else {
            let key = self.key(previous)?.ok_or(RuntimeError::InvalidNextKey)?;
            if !data.entries.contains_key(&key) && !data.dead.contains(&key) {
                return Err(RuntimeError::InvalidNextKey);
            }
            data.entries.range((Excluded(key), Unbounded)).next()
        };
        Ok(entry.map(|(&key, &value)| (key, value)))
    }
    fn raw_next_layout(
        &self,
        table: u128,
        previous: u128,
        integer_width: Option<u8>,
        number_width: u8,
        integral_only: bool,
        integer_float_fallback: bool,
    ) -> Result<Option<(u128, u128)>, RuntimeError> {
        let Some((key, value)) = self.raw_next_key(table, previous)? else {
            return Ok(None);
        };
        let boxed = match key {
            Key::Boolean(false) => FALSE_VALUE,
            Key::Boolean(true) => TRUE_VALUE,
            Key::Integer(n)
                if integer_width.is_some()
                    && !(integer_float_fallback
                        && integer_width == Some(4)
                        && i32::try_from(n).is_err()) =>
            {
                if integer_width == Some(4) && i32::try_from(n).is_err()
                    || !matches!(integer_width, Some(4 | 8))
                {
                    return Err(RuntimeError::IntegerRepresentationError);
                }
                crate::lua::INTEGER_TAG | u128::from(n as u64)
            }
            Key::Integer(n) => {
                let float = if number_width == 4 {
                    (n as f32) as f64
                } else if number_width == 8 {
                    n as f64
                } else {
                    return Err(RuntimeError::IntegerRepresentationError);
                };
                if float >= 9223372036854775808.0 || float as i64 != n {
                    return Err(RuntimeError::IntegerRepresentationError);
                }
                crate::lua::FLOAT_TAG | u128::from(float.to_bits())
            }
            Key::Float(bits) => {
                let float = f64::from_bits(bits);
                if integral_only
                    || (number_width == 4 && (float as f32) as f64 != float)
                    || !matches!(number_width, 4 | 8)
                {
                    return Err(RuntimeError::IntegerRepresentationError);
                }
                crate::lua::FLOAT_TAG | u128::from(bits)
            }
            Key::Object(tag, id) => u128::from(tag) << 64 | u128::from(id),
        };
        Ok(Some((boxed, value)))
    }
    pub fn raw_set(&mut self, table: u128, key: u128, value: u128) -> Result<(), RuntimeError> {
        self.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        let index = self.index(table)?;
        if !matches!(self.objects[&index], Object::Table(_)) {
            return Err(RuntimeError::TypeError);
        }
        self.validate(value)?;
        let key = self.key(key)?.ok_or(RuntimeError::InvalidKey)?;
        let Object::Table(data) = self.objects.get_mut(&index).unwrap() else {
            unreachable!()
        };
        if value == 0 {
            if data.entries.remove(&key).is_some() {
                data.dead.insert(key);
                self.table_entries -= 1;
            }
        } else {
            let new = !data.entries.contains_key(&key);
            if new && self.table_entries >= self.limits.table_entries {
                return Err(RuntimeError::TableEntryLimit);
            }
            if new && !data.dead.remove(&key) {
                if let Some(old) = data.dead.iter().next().copied() {
                    data.dead.remove(&old);
                } else if data.reserved_slots > 0 {
                    data.reserved_slots -= 1;
                } else if self.table_slots >= self.limits.table_entries.saturating_mul(2) {
                    return Err(RuntimeError::TableSlotLimit);
                } else {
                    self.table_slots += 1;
                }
            }
            data.entries.insert(key, value);
            self.table_entries += usize::from(new);
        }
        Ok(())
    }
    pub fn object_count(&self) -> usize {
        self.objects.len()
    }
    pub fn table_entry_count(&self) -> usize {
        self.table_entries
    }
    /// Live entries plus retained deleted-key and reserved empty slots.
    pub fn table_slot_count(&self) -> usize {
        self.table_slots
    }
}

/// Runtime state bound to one retained module. Globals are a real table in the
/// same heap, so host setup and lifted GETGLOBAL/SETGLOBAL share exact state.
pub struct LuaRuntime<'m, 'data> {
    module: &'m LuaModule<'data>,
    pub heap: LuaHeap,
    /// Validated captured LuaJIT bodies to replay with interpreter semantics.
    restored_snapshots: BTreeMap<usize, RestoredSnapshot>,
    globals: u128,
    thread_environment: u128,
    environments: BTreeMap<u64, u128>,
    activations: BTreeMap<u64, u128>,
    open: BTreeMap<(u64, u32), UpvalueId>,
    close_slots: BTreeMap<(u64, u32), ()>,
    closure_cache: BTreeMap<usize, u128>,
    cdata_constants: BTreeMap<(usize, usize), u128>,
    pub last_error: Option<RuntimeError>,
    pub last_run: Option<driver::RunStats>,
    /// Full diagnostics for the last failed independent run; cleared on success.
    pub last_failure: Option<errors::RunFailureReport>,
    driver: Option<driver::DriverState>,
    parked_runs: BTreeMap<u64, driver::ParkedRun>,
    next_parked_run: u64,
    main_thread: Option<u128>,
    current_thread: Option<u128>,
    next_thread_frame: u64,
    coroutine_depth: usize,
    shutdown: Option<driver::ShutdownState>,
    finalizer_depth: usize,
    errfin_depth: usize,
}
struct RestoredSnapshot {
    header_word: Option<u32>,
    trace_starts: Vec<(u16, u32)>,
    used_traces: BTreeSet<u16>,
}
/// One captured LuaJIT prototype to admit for interpreter replay.
#[derive(Clone, Copy, Debug)]
pub struct InterpreterSnapshot<'a> {
    pub prototype: usize,
    pub header_word: Option<u32>,
    pub trace_starts: &'a [(u16, u32)],
}
impl<'m, 'data> LuaRuntime<'m, 'data> {
    pub fn new(module: &'m LuaModule<'data>, limits: HeapLimits) -> Result<Self, RuntimeError> {
        let mut heap = LuaHeap::new(limits)?;
        heap.finalizer_version = module.header().version;
        let globals = heap.new_table()?;
        Ok(Self {
            module,
            heap,
            restored_snapshots: BTreeMap::new(),
            globals,
            thread_environment: globals,
            environments: BTreeMap::new(),
            activations: BTreeMap::new(),
            open: BTreeMap::new(),
            close_slots: BTreeMap::new(),
            closure_cache: BTreeMap::new(),
            cdata_constants: BTreeMap::new(),
            last_error: None,
            last_run: None,
            last_failure: None,
            driver: None,
            parked_runs: BTreeMap::new(),
            next_parked_run: 0,
            main_thread: None,
            current_thread: None,
            next_thread_frame: 0x1_0000_0000,
            coroutine_depth: 0,
            shutdown: None,
            finalizer_depth: 0,
            errfin_depth: 0,
        })
    }
    pub const fn globals(&self) -> u128 {
        self.globals
    }
    /// Current Lua 5.1/LuaJIT thread environment. Initially the global table.
    pub const fn thread_environment(&self) -> u128 {
        self.thread_environment
    }
    /// Replace the legacy thread environment used by C functions and newly
    /// created root closures. Existing Lua closures retain their own binding.
    pub fn set_thread_environment(&mut self, table: u128) -> Result<(), RuntimeError> {
        let version = self.module.header().version;
        if version != flua::Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.heap.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        self.thread_environment = table;
        Ok(())
    }
    /// Retained module metadata for host callbacks and runtime bindings.
    pub const fn module(&self) -> &'m LuaModule<'data> {
        self.module
    }
    /// Admit a captured LuaJIT body, optionally checking its separate live
    /// function header, for interpreter replay. This restores patched words
    /// using the supplied trace starts; it does not enter native traces or
    /// reproduce side exits. Install captured prototypes before a run.
    /// Failed validation leaves the previous snapshot intact.
    pub fn install_interpreter_snapshot(
        &mut self,
        prototype: usize,
        header_word: Option<u32>,
        trace_starts: &[(u16, u32)],
    ) -> Result<(), crate::lua::LuaDecodeError> {
        self.install_interpreter_snapshots(&[InterpreterSnapshot {
            prototype,
            header_word,
            trace_starts,
        }])
    }
    /// Validate and install a group of captured LuaJIT prototypes atomically.
    /// Trace IDs referenced by live J patches have one start across the group
    /// and all previously installed prototypes not replaced by this group.
    /// Unused entries in a shared trace-start table do not claim an ID and
    /// are discarded after their IDs have been validated.
    pub fn install_interpreter_snapshots(
        &mut self,
        snapshots: &[InterpreterSnapshot<'_>],
    ) -> Result<(), crate::lua::LuaDecodeError> {
        self.update_interpreter_snapshots(snapshots, false)
    }
    /// Replace the complete captured LuaJIT snapshot set in one transaction.
    /// An empty set resumes ordinary bytecode admission for every prototype.
    /// Failed validation retains all previously installed snapshots.
    pub fn replace_interpreter_snapshots(
        &mut self,
        snapshots: &[InterpreterSnapshot<'_>],
    ) -> Result<(), crate::lua::LuaDecodeError> {
        self.update_interpreter_snapshots(snapshots, true)
    }
    fn update_interpreter_snapshots(
        &mut self,
        snapshots: &[InterpreterSnapshot<'_>],
        replace_all: bool,
    ) -> Result<(), crate::lua::LuaDecodeError> {
        if self.driver.is_some() || !self.parked_runs.is_empty() || self.shutdown.is_some() {
            return Err(crate::lua::LuaDecodeError::invalid(
                0,
                "cannot change a LuaJIT snapshot during an active or parked run or shutdown",
            ));
        }
        if !self.module.header().version.is_luajit() {
            return Err(crate::lua::LuaDecodeError::invalid(
                0,
                "interpreter snapshots require a LuaJIT dialect",
            ));
        }
        if snapshots.len() > self.module.prototypes().len() {
            return Err(crate::lua::LuaDecodeError::invalid(
                0,
                "too many LuaJIT interpreter snapshots for module",
            ));
        }
        let mut prepared = BTreeMap::new();
        for snapshot in snapshots {
            if prepared.contains_key(&snapshot.prototype) {
                return Err(crate::lua::LuaDecodeError::invalid(
                    0,
                    "duplicate LuaJIT interpreter snapshot prototype",
                ));
            }
            if let Some(header) = snapshot.header_word {
                self.module.decode_function_restored_with_header(
                    snapshot.prototype,
                    header,
                    snapshot.trace_starts,
                )?;
            } else {
                self.module
                    .decode_function_restored(snapshot.prototype, snapshot.trace_starts)?;
            }
            let used_traces = self.snapshot_trace_ids(snapshot.prototype, snapshot.header_word);
            prepared.insert(
                snapshot.prototype,
                RestoredSnapshot {
                    header_word: snapshot.header_word,
                    trace_starts: snapshot
                        .trace_starts
                        .iter()
                        .copied()
                        .filter(|(id, _)| used_traces.contains(id))
                        .collect(),
                    used_traces,
                },
            );
        }
        let mut owners = BTreeMap::new();
        let retained = self
            .restored_snapshots
            .iter()
            .filter(|(prototype, _)| !replace_all && !prepared.contains_key(prototype));
        for (prototype, saved) in retained.chain(prepared.iter()) {
            for &id in &saved.used_traces {
                if owners.insert(id, prototype).is_some() {
                    return Err(crate::lua::LuaDecodeError::invalid(
                        0,
                        "LuaJIT trace ID patches multiple prototypes",
                    ));
                }
            }
        }
        if replace_all {
            self.restored_snapshots = prepared;
        } else {
            self.restored_snapshots.extend(prepared);
        }
        Ok(())
    }
    fn snapshot_trace_ids(&self, prototype: usize, header_word: Option<u32>) -> BTreeSet<u16> {
        let version = self.module.header().version;
        let mut ids = BTreeSet::new();
        if let Some(word) = header_word {
            let code = flua::decode_word(version, word, 0).code();
            if matches!(code, flua::Code::LjJfuncf | flua::Code::LjJfuncv) {
                ids.insert((word >> 16) as u16);
            }
        }
        let prototype = &self.module.prototypes()[prototype];
        let start = prototype.code_offset();
        let bytes = &self.module.bytes()[start..start + prototype.instructions().len() * 4];
        for position in 0..prototype.instructions().len() {
            let word = &bytes[position * 4..position * 4 + 4];
            let word = match self.module.header().endianness {
                flua::Endianness::Little => u32::from_le_bytes(word.try_into().unwrap()),
                flua::Endianness::Big => u32::from_be_bytes(word.try_into().unwrap()),
            };
            let raw = flua::decode_word(version, word, 0);
            if matches!(
                raw.code(),
                flua::Code::LjJforl | flua::Code::LjJiterl | flua::Code::LjJloop
            ) {
                ids.insert(raw.d().unwrap() as u16);
            }
        }
        ids
    }
    /// Remove a snapshot before a run. A still-patched body will then fail
    /// ordinary admission when called.
    pub fn clear_interpreter_snapshot(&mut self, prototype: usize) -> Result<(), RuntimeError> {
        if self.driver.is_some() || !self.parked_runs.is_empty() || self.shutdown.is_some() {
            return Err(RuntimeError::InvalidFrameState);
        }
        if prototype >= self.module.prototypes().len() {
            return Err(RuntimeError::InvalidConstant);
        }
        self.restored_snapshots.remove(&prototype);
        Ok(())
    }
    pub fn environment(&self, frame: u64) -> u128 {
        self.environments
            .get(&frame)
            .copied()
            .or_else(|| {
                self.activations
                    .get(&frame)
                    .and_then(|&c| self.closure(c).ok().map(|(_, _, env)| env))
            })
            .unwrap_or(self.thread_environment)
    }
    /// Bind a Lua 5.1/LuaJIT activation to its function environment table.
    /// The default for a host-created activation is this runtime's current
    /// thread environment table.
    pub fn set_environment(&mut self, frame: u64, table: u128) -> Result<(), RuntimeError> {
        self.heap.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        if !self.environments.contains_key(&frame)
            && self.environments.len() >= self.heap.limits.objects
        {
            return Err(RuntimeError::ObjectLimit);
        }
        self.environments.insert(frame, table);
        Ok(())
    }
    pub fn clear_environment(&mut self, frame: u64) {
        self.environments.remove(&frame);
    }
    pub fn constant(&mut self, prototype: usize, index: usize) -> Result<u128, RuntimeError> {
        let constant = self
            .module
            .constants(prototype)
            .and_then(|p| p.values.get(index))
            .ok_or(RuntimeError::InvalidConstant)?;
        match constant {
            LuaConstant::String(s) => self.heap.intern(s),
            LuaConstant::Object { kind, bytes } if (2..=4).contains(kind) => {
                if let Some(&value) = self.cdata_constants.get(&(prototype, index)) {
                    return Ok(value);
                }
                let data = decode_cdata(*kind, bytes)?;
                let value = self.heap.new_cdata(data)?;
                self.cdata_constants.insert((prototype, index), value);
                Ok(value)
            }
            other => other.boxed_bits().ok_or(RuntimeError::UnsupportedConstant),
        }
    }
}

fn decode_cdata(kind: u32, bytes: &[u8]) -> Result<CdataValue, RuntimeError> {
    fn word(bytes: &[u8], cursor: &mut usize) -> Result<u64, RuntimeError> {
        let mut value = 0u64;
        let mut shift = 0;
        loop {
            let byte = *bytes.get(*cursor).ok_or(RuntimeError::InvalidConstant)?;
            *cursor += 1;
            if shift >= 64 {
                return Err(RuntimeError::InvalidConstant);
            }
            value |= u64::from(byte & 127) << shift;
            if byte & 128 == 0 {
                return Ok(value);
            }
            shift += 7;
        }
    }
    fn bits(bytes: &[u8], cursor: &mut usize) -> Result<u64, RuntimeError> {
        let low = word(bytes, cursor)?;
        let high = word(bytes, cursor)?;
        if low > u32::MAX as u64 || high > u32::MAX as u64 {
            return Err(RuntimeError::InvalidConstant);
        }
        Ok(low | high << 32)
    }
    let mut cursor = 0;
    // The first ULEB is the KGC tag, followed by low/high 32-bit words.
    if word(bytes, &mut cursor)? != u64::from(kind) {
        return Err(RuntimeError::InvalidConstant);
    }
    let first = bits(bytes, &mut cursor)?;
    let result = match kind {
        2 => CdataValue::Int64(first as i64),
        3 => CdataValue::Uint64(first),
        4 => CdataValue::Complex64 {
            real: first,
            imag: bits(bytes, &mut cursor)?,
        },
        _ => return Err(RuntimeError::UnsupportedConstant),
    };
    if cursor != bytes.len() {
        return Err(RuntimeError::InvalidConstant);
    }
    Ok(result)
}

mod access;
mod arithmetic;
mod base;
mod comparison;
mod concat;
mod iterators;
mod length;
mod loops;
mod scope;
mod string_arithmetic;
mod string_dump;
mod string_format;
mod string_library;
mod string_pack;
mod string_pattern;
mod text;
mod type_checks;
pub use base::{
    CdataToNumberFunction, GcControlFunction, GcOperation, GcOutcome, ObjectStringFunction,
    PrintOutputFunction, SortNumberLessFunction, SortPivotRandomFunction, WarningFunction,
};
pub use comparison::{
    c_locale_string_order, x64_cdata_number_conversion, x64_cdata_number_conversion_with_fp,
    CdataNumberConversion, CdataNumberConversionWithFp, CdataOperation, CdataOperationFunction,
    CdataOutcome, StringOrderFunction,
};
pub use iterators::{
    x64_jit_int32_from_float_with_fp, JitIteratorIndexConversion, JitIteratorIndexConversionWithFp,
    JitTableCursorFunction, TableNextFunction,
};
pub use length::TableBorderFunction;
pub use loops::{x64_jit_for_integer_check_with_fp, JitForIntegerCheckWithFp};
pub use metatables::{CdataIndexFunction, CdataMetamethodFunction};
pub use string_dump::{StringDumpFunction, StringDumpOptions};
pub use string_format::{
    LegacyFormatIntegerConversionWithFp, StringFormatFloatFunction, StringFormatPointerFunction,
};
pub use string_library::{LegacyIntegerConversionWithFp, StringCaseFunction};
pub use string_pack::StringPackProfile;
pub use string_pattern::StringPatternClassFunction;
pub use text::{c_locale_number_string, IntegralNumberFormatFunction, NumberStringFunction};
mod math;
mod numbers;
mod numeric;
pub use numbers::{
    c_locale_luajit_dualnum_string_number, c_locale_string_number, BaseNumberFunction,
    BaseNumberInput, IntegralBaseNumberFunction, StringNumberFunction, StringNumberInput,
    StringNumberWithFpFunction,
};
mod metatables;
pub use math::{
    host_power, host_power32, IntegralArithmeticFunction, IntegralNumberStringFunction,
    Power32Function, PowerFunction,
};
mod driver;
mod gc;
pub use gc::{CollectionStats, RootId};
mod errors;
mod vm_errors;
pub use errors::{
    ErrorHandlerFailure, RunFailureFrame, RunFailurePhase, RunFailureReport, ScopeCloseFailure,
    LUA_FINALIZER_ERROR, LUA_RAISED_ERROR,
};
pub use vm_errors::VmErrorPolicy;
mod templates;
pub use driver::{
    ActiveLuaFrame, CdataBitConversionFunction, CdataCallFunction, FinalizedCollection,
    NativeCallback, ParkedRunId, ProtectedCall, RunConfig, RunProgress, RunStats, ShutdownFailure,
    ShutdownReport, VmEventOutputFunction,
};
mod upvalues;

mod environment;
pub use environment::RuntimeEnvironment;
