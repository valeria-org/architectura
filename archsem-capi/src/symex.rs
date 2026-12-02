//! Bounded symbolic execution of a lifted function (`archsem_symex_*`).
//!
//! Compiled only with the `symex` feature: `archsem-symex` depends on
//! bitwright, which is licensed under the PolyForm Noncommercial License, so
//! the default library stays MIT only. Without the feature every
//! entry point here reports `ARCHSEM_STATUS_UNSUPPORTED`.

use std::ffi::c_char;
use std::ptr;

use crate::abi;
use crate::{guarded, invalid, Error, FunctionView};

/// Opaque report handle.
pub struct SymbolicReport {
    #[cfg(feature = "symex")]
    inner: imp::Report,
}

/// Non-zero when the library was built with symbolic execution.
#[unsafe(no_mangle)]
pub extern "C" fn archsem_symex_available() -> i32 {
    i32::from(cfg!(feature = "symex"))
}

/// Explore every path of `function` symbolically, within the budgets in
/// `options` (null for defaults).
///
/// # Safety
///
/// `function` must be live, `options` null or valid (with readable region
/// arrays), `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_symex_run(
    function: *const FunctionView,
    options: *const abi::SymexOptions,
    out: *mut *mut SymbolicReport,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let function = unsafe { function.as_ref() }.ok_or_else(|| invalid("null function"))?;
        // SAFETY: guaranteed by the caller.
        let options = unsafe { crate::sized(options, "archsem_symex_options") }?;
        #[cfg(feature = "symex")]
        {
            let report = imp::run(function, options)?;
            // SAFETY: as above.
            unsafe { *out = Box::into_raw(Box::new(SymbolicReport { inner: report })) };
            Ok(())
        }
        #[cfg(not(feature = "symex"))]
        {
            let _ = (function, options);
            Err(crate::lift::Failure::new(
                abi::STATUS_UNSUPPORTED,
                "this library was built without symbolic execution (the `symex` feature)",
            ))
        }
    })
}

/// # Safety
///
/// `report` must be null or a report that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_symbolic_report_free(report: *mut SymbolicReport) {
    if !report.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(report) });
    }
}

/// Every expression the report refers to, indexed by `archsem_sym_expr`
/// operand/constraint/value indices. Operands always precede their users.
///
/// # Safety
///
/// `report` must be null or live; `count` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_symbolic_report_exprs(
    report: *const SymbolicReport,
    count: *mut usize,
) -> *const abi::SymExpr {
    #[cfg(feature = "symex")]
    {
        // SAFETY: guaranteed by the caller.
        let exprs = unsafe { report.as_ref() }.map_or(&[][..], |report| report.inner.exprs());
        crate::write_count(count, exprs.len());
        if exprs.is_empty() {
            ptr::null()
        } else {
            exprs.as_ptr()
        }
    }
    #[cfg(not(feature = "symex"))]
    {
        let _ = report;
        crate::write_count(count, 0);
        ptr::null()
    }
}

/// Every terminal path, in exploration order.
///
/// # Safety
///
/// `report` must be null or live; `count` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_symbolic_report_paths(
    report: *const SymbolicReport,
    count: *mut usize,
) -> *const abi::SymPath {
    #[cfg(feature = "symex")]
    {
        // SAFETY: guaranteed by the caller.
        let paths = unsafe { report.as_ref() }.map_or(&[][..], |report| report.inner.paths());
        crate::write_count(count, paths.len());
        if paths.is_empty() {
            ptr::null()
        } else {
            paths.as_ptr()
        }
    }
    #[cfg(not(feature = "symex"))]
    {
        let _ = report;
        crate::write_count(count, 0);
        ptr::null()
    }
}

/// Expression `index` rendered as text (bounded length), or null. Cached.
///
/// # Safety
///
/// `report` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_symbolic_expr_text(
    report: *const SymbolicReport,
    index: u32,
) -> *const c_char {
    #[cfg(feature = "symex")]
    {
        // SAFETY: guaranteed by the caller.
        unsafe { report.as_ref() }.map_or(ptr::null(), |report| report.inner.text(index))
    }
    #[cfg(not(feature = "symex"))]
    {
        let _ = (report, index);
        ptr::null()
    }
}

#[cfg(feature = "symex")]
mod imp {
    use std::collections::{BTreeMap, HashMap};
    use std::ffi::{c_char, CString};
    use std::fmt::Write as _;
    use std::ptr;
    use std::sync::OnceLock;

    use architectura::ir::{ParentReg, SsaTarget};
    use architectura::symex::{
        build_symbolic_program, execute_with_context, ExecutionConfig, ExecutionContext, ExprArena,
        ExprId, ExprView, MemoryLoad, MemoryLoadDecision, MemoryPolicy, MemoryStore,
        MemoryStoreDecision, PathExit, PolicyError, SymbolicProgram, SymbolicStateDelta,
        UnsupportedCallPolicy, UnsupportedEffectPolicy, UnsupportedIntrinsicPolicy,
        UnsupportedMemoryPolicy,
    };
    use architectura::symex::{
        CallDecision, CallPolicy, IntrinsicCall, IntrinsicDecision, IntrinsicPolicy, SummaryCall,
    };
    use architectura_core::{
        AddrSpace, AddressableUnitWidth, BinOp, MemoryAccessRequest, MemoryEndian, RegisterDesc,
        ReservationAction, TransferMask,
    };

    use crate::abi::{self, NO_VALUE};
    use crate::lift::Failure;
    use crate::view::{register, Strings};
    use crate::FunctionView;

    /// Rendered expression text is cut off beyond this many bytes.
    const MAX_TEXT: usize = 4096;

    pub(super) struct Report {
        program: SymbolicProgram,
        /// Dense index -> arena id.
        ids: Vec<ExprId>,
        names: HashMap<ExprId, String>,
        exprs: Vec<abi::SymExpr>,
        paths: Vec<abi::SymPath>,
        texts: Vec<OnceLock<CString>>,
        _operands: Vec<Box<[u32]>>,
        _limbs: Vec<Box<[u64]>>,
        _constraints: Vec<Box<[u32]>>,
        _registers: Vec<Box<[abi::SymRegister]>>,
        _strings: Strings,
    }

    impl Report {
        pub(super) fn exprs(&self) -> &[abi::SymExpr] {
            &self.exprs
        }

        pub(super) fn paths(&self) -> &[abi::SymPath] {
            &self.paths
        }

        pub(super) fn text(&self, index: u32) -> *const c_char {
            let Some(slot) = self.texts.get(index as usize) else {
                return ptr::null();
            };
            slot.get_or_init(|| {
                let mut out = String::new();
                render(
                    self.program.arena(),
                    &self.names,
                    self.ids[index as usize],
                    &mut out,
                );
                if out.len() > MAX_TEXT {
                    let mut cut = MAX_TEXT;
                    while !out.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    out.truncate(cut);
                    out.push('…');
                }
                CString::new(out.replace('\0', "?")).expect("NULs were replaced")
            })
            .as_ptr()
        }
    }

    fn render(arena: &ExprArena, names: &HashMap<ExprId, String>, id: ExprId, out: &mut String) {
        if out.len() > MAX_TEXT {
            return;
        }
        let bits = arena.bits(id).unwrap_or(0);
        let Ok(view) = arena.view(id) else {
            out.push('?');
            return;
        };
        let sub = |out: &mut String, id: ExprId| render(arena, names, id, out);
        match view {
            ExprView::Constant(limbs) => {
                if limbs.len() <= 1 {
                    let _ = write!(out, "{:#x}:{bits}", limbs.first().copied().unwrap_or(0));
                } else {
                    out.push_str("0x");
                    for limb in limbs.iter().rev() {
                        let _ = write!(out, "{limb:016x}");
                    }
                    let _ = write!(out, ":{bits}");
                }
            }
            ExprView::Symbol(_) | ExprView::Choice(_) => {
                out.push_str(names.get(&id).map_or("?", String::as_str));
            }
            ExprView::Binary { op, a, b } => {
                let _ = write!(out, "{}(", format!("{op:?}").to_lowercase());
                sub(out, a);
                out.push_str(", ");
                sub(out, b);
                out.push(')');
            }
            ExprView::Unary { op, value } => {
                let _ = write!(out, "{}(", format!("{op:?}").to_lowercase());
                sub(out, value);
                out.push(')');
            }
            ExprView::Compare { op, a, b } => {
                let _ = write!(out, "{}(", format!("{op:?}").to_lowercase());
                sub(out, a);
                out.push_str(", ");
                sub(out, b);
                out.push(')');
            }
            ExprView::Zext { value } | ExprView::Sext { value } | ExprView::Trunc { value } => {
                let name = match view {
                    ExprView::Zext { .. } => "zext",
                    ExprView::Sext { .. } => "sext",
                    _ => "trunc",
                };
                let _ = write!(out, "{name}{bits}(");
                sub(out, value);
                out.push(')');
            }
            ExprView::Select {
                cond,
                if_true,
                if_false,
            } => {
                out.push_str("select(");
                sub(out, cond);
                out.push_str(", ");
                sub(out, if_true);
                out.push_str(", ");
                sub(out, if_false);
                out.push(')');
            }
            ExprView::SemanticProjection { args, output, .. } => {
                let _ = write!(
                    out,
                    "{}#{output}(",
                    names.get(&id).map_or("semantic", String::as_str)
                );
                for (index, arg) in args.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    sub(out, *arg);
                }
                out.push(')');
            }
            #[allow(unreachable_patterns)]
            _ => out.push('?'),
        }
    }

    // ── memory ──────────────────────────────────────────────────────────

    type ByteKey = (u8, u16, u64);

    fn space_key(space: AddrSpace) -> Option<(u8, u16)> {
        Some(match space {
            AddrSpace::Data => (abi::ADDRESS_SPACE_DATA, 0),
            AddrSpace::Code => (abi::ADDRESS_SPACE_CODE, 0),
            AddrSpace::Io => (abi::ADDRESS_SPACE_IO, 0),
            AddrSpace::Vendor(id) => (abi::ADDRESS_SPACE_VENDOR, id),
            #[allow(unreachable_patterns)]
            _ => return None,
        })
    }

    /// Byte-granular memory at concrete addresses. Seeded bytes are
    /// constants; with `symbolic`, a byte never written or seeded reads as the
    /// named symbol `mem[0x…]`, so initial memory is an unknown input.
    /// Symbolic addresses, masked/predicated/reservation accesses, and
    /// non-byte addressable units end the path as unsupported. Accesses are
    /// assumed not to fault.
    struct ByteMemory {
        seeds: HashMap<ByteKey, u8>,
        symbolic: bool,
    }

    struct Access {
        space: (u8, u16),
        base: u64,
        mask: u64,
        count: usize,
        endian: MemoryEndian,
    }

    impl ByteMemory {
        fn access(
            arena: &ExprArena,
            address: Option<ExprId>,
            condition: Option<ExprId>,
            request: &MemoryAccessRequest,
        ) -> Result<Option<Access>, PolicyError> {
            if let Some(condition) = condition
                && arena.constant_u64(condition)? != Some(1)
            {
                return Ok(None);
            }
            if !matches!(request.addressable_unit, AddressableUnitWidth::Bits(8))
                || !matches!(request.transfer_mask, TransferMask::All)
                || !matches!(request.reservation, ReservationAction::None)
                || !matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big)
                || !request.data_width_bits.is_multiple_of(8)
                || request.address_width_bits == 0
                || request.address_width_bits > 64
            {
                return Ok(None);
            }
            let Some(address) = address else {
                return Ok(None);
            };
            let Some(base) = arena.constant_u64(address)? else {
                return Ok(None);
            };
            let Some(space) = space_key(request.address_space) else {
                return Ok(None);
            };
            let mask = if request.address_width_bits == 64 {
                u64::MAX
            } else {
                (1u64 << request.address_width_bits) - 1
            };
            Ok(Some(Access {
                space,
                base: base & mask,
                mask,
                count: usize::from(request.data_width_bits / 8),
                endian: request.endian,
            }))
        }

        fn index(access: &Access, byte: usize) -> usize {
            match access.endian {
                MemoryEndian::Big => access.count - 1 - byte,
                _ => byte,
            }
        }
    }

    /// Per-path memory: bytes written on the path, and how many times a
    /// havocked call has clobbered memory (after which the initial contents
    /// are no longer known).
    #[derive(Clone, Default)]
    struct MemoryState {
        bytes: HashMap<ByteKey, ExprId>,
        epoch: u32,
    }

    /// Memory models that can forget what they know, for calls that may
    /// write memory.
    trait Clobber: MemoryPolicy {
        fn clobber(state: &mut Self::State);
    }

    impl Clobber for UnsupportedMemoryPolicy {
        fn clobber(_state: &mut Self::State) {}
    }

    impl Clobber for ByteMemory {
        fn clobber(state: &mut Self::State) {
            state.bytes.clear();
            state.epoch += 1;
        }
    }

    impl MemoryPolicy for ByteMemory {
        type State = MemoryState;

        fn initial_state(&self) -> Self::State {
            MemoryState::default()
        }

        fn load(
            &self,
            arena: &mut ExprArena,
            state: &mut Self::State,
            access: MemoryLoad<'_>,
        ) -> Result<MemoryLoadDecision, PolicyError> {
            let Some(shape) =
                Self::access(arena, access.address, access.condition, access.request)?
            else {
                return Ok(MemoryLoadDecision::Unsupported);
            };
            let bits = access.request.data_width_bits;
            let mut value = arena.imm(0, bits)?;
            for byte in 0..shape.count {
                let address = shape.base.wrapping_add(byte as u64) & shape.mask;
                let key = (shape.space.0, shape.space.1, address);
                let seed = if state.epoch == 0 {
                    self.seeds.get(&key)
                } else {
                    None
                };
                let cell = match (state.bytes.get(&key), seed) {
                    (Some(&cell), _) => cell,
                    (None, Some(&seed)) => arena.imm(u64::from(seed), 8)?,
                    (None, None) if self.symbolic => {
                        let epoch = if state.epoch == 0 {
                            String::new()
                        } else {
                            format!(".{}", state.epoch)
                        };
                        let name = if shape.space == (abi::ADDRESS_SPACE_DATA, 0) {
                            format!("mem{epoch}[{address:#x}]")
                        } else {
                            format!(
                                "mem{}.{}{epoch}[{address:#x}]",
                                shape.space.0, shape.space.1
                            )
                        };
                        arena.named_symbol(name, 8)?
                    }
                    (None, None) => return Ok(MemoryLoadDecision::Unsupported),
                };
                let wide = if bits == 8 {
                    cell
                } else {
                    arena.zext(cell, bits)?
                };
                let shift = 8 * Self::index(&shape, byte) as u64;
                let placed = if shift == 0 {
                    wide
                } else {
                    let amount = arena.imm(shift, bits)?;
                    arena.binop(BinOp::Shl, wide, amount, bits)?
                };
                value = arena.binop(BinOp::Or, value, placed, bits)?;
            }
            Ok(MemoryLoadDecision::Value(value))
        }

        fn store(
            &self,
            arena: &mut ExprArena,
            state: &mut Self::State,
            access: MemoryStore<'_>,
        ) -> Result<MemoryStoreDecision, PolicyError> {
            let Some(shape) =
                Self::access(arena, access.address, access.condition, access.request)?
            else {
                return Ok(MemoryStoreDecision::Unsupported);
            };
            let Some(value) = access.value else {
                return Ok(MemoryStoreDecision::Unsupported);
            };
            let bits = access.request.data_width_bits;
            for byte in 0..shape.count {
                let address = shape.base.wrapping_add(byte as u64) & shape.mask;
                let shift = 8 * Self::index(&shape, byte) as u64;
                let shifted = if shift == 0 {
                    value
                } else {
                    let amount = arena.imm(shift, bits)?;
                    arena.binop(BinOp::LShr, value, amount, bits)?
                };
                let cell = if bits == 8 {
                    shifted
                } else {
                    arena.trunc(shifted, 8)?
                };
                state
                    .bytes
                    .insert((shape.space.0, shape.space.1, address), cell);
            }
            Ok(MemoryStoreDecision::Applied)
        }
    }

    // ── running ─────────────────────────────────────────────────────────

    pub(super) fn run(
        function: &FunctionView,
        options: Option<&abi::SymexOptions>,
    ) -> Result<Report, Failure> {
        let (lifted, manifest) = &function.source;
        let mut program = build_symbolic_program(lifted, manifest).map_err(|error| {
            Failure::new(
                abi::STATUS_UNSUPPORTED,
                format!("symbolic program: {error:?}"),
            )
        })?;
        let mut config = ExecutionConfig::default();
        let mut model = abi::SYMEX_MEMORY_NONE;
        let mut seeds = HashMap::new();
        if let Some(options) = options {
            let set = |value: u64, slot: &mut usize| {
                if value != 0 {
                    *slot = usize::try_from(value).unwrap_or(usize::MAX);
                }
            };
            set(options.max_paths, &mut config.paths.max_paths);
            set(
                options.max_steps_per_path,
                &mut config.paths.max_steps_per_path,
            );
            set(
                options.max_block_visits_per_path,
                &mut config.paths.max_block_visits_per_path,
            );
            model = options.memory;
            if options.flags & !abi::SYMEX_KNOWN_FLAGS != 0 {
                return Err(crate::invalid("unknown symbolic execution flags"));
            }
            // SAFETY: the entry point's caller vouched for the array.
            let regions = unsafe {
                crate::array(options.regions, options.region_count, "memory region array")
            }?;
            for region in regions {
                // SAFETY: as above, each region's bytes are readable.
                let bytes = unsafe { crate::bytes(region.bytes, region.len) }?;
                for (offset, &byte) in bytes.iter().enumerate() {
                    seeds.insert(
                        (
                            abi::ADDRESS_SPACE_DATA,
                            0,
                            region.address.wrapping_add(offset as u64),
                        ),
                        byte,
                    );
                }
            }
        }
        let mut bindings = HashMap::new();
        if let Some(options) = options {
            // SAFETY: the entry point's caller vouched for the array.
            let values = unsafe {
                crate::array(
                    options.registers,
                    options.register_count,
                    "register value array",
                )
            }?;
            if !values.is_empty() {
                bind_registers(&mut program, manifest, values, &mut bindings)?;
            }
        }
        let havoc = options
            .filter(|options| options.flags & abi::SYMEX_HAVOC_INTRINSICS != 0)
            .map(|options| HavocIntrinsics {
                assume_no_faults: options.flags & abi::SYMEX_ASSUME_NO_INTRINSIC_FAULTS != 0,
            });
        let calls = options
            .filter(|options| options.flags & abi::SYMEX_HAVOC_CALLS != 0)
            .map(|_| HavocCalls {
                namer: function.namer,
            });
        let report = match model {
            abi::SYMEX_MEMORY_NONE => explore(
                &mut program,
                config,
                UnsupportedMemoryPolicy,
                havoc,
                calls,
                &bindings,
            ),
            abi::SYMEX_MEMORY_CONCRETE | abi::SYMEX_MEMORY_SYMBOLIC => explore(
                &mut program,
                config,
                ByteMemory {
                    seeds,
                    symbolic: model == abi::SYMEX_MEMORY_SYMBOLIC,
                },
                havoc,
                calls,
                &bindings,
            ),
            other => {
                return Err(crate::invalid(&format!(
                    "unknown symbolic memory model {other}"
                )));
            }
        };

        let mut builder = Builder {
            program: &program,
            index: HashMap::new(),
            ids: Vec::new(),
            names: HashMap::new(),
            exprs: Vec::new(),
            operands: Vec::new(),
            limbs: Vec::new(),
            strings: Strings::default(),
        };
        // Name every initial register symbol after its register.
        for (parent, symbol) in prologue_arguments(&program) {
            builder
                .names
                .entry(symbol)
                .or_insert_with(|| (function.namer)(parent_desc(&parent)));
        }

        let mut constraints = Vec::new();
        let mut registers = Vec::new();
        let mut paths = Vec::new();
        for path in &report.paths {
            let path_constraints: Box<[u32]> = path
                .constraints
                .iter()
                .map(|&id| builder.intern(id))
                .collect();
            let initial = match &path.state_delta {
                SymbolicStateDelta::Complete { registers } => registers
                    .iter()
                    .filter_map(|(parent, delta)| delta.before.map(|before| (*parent, before)))
                    .collect::<BTreeMap<ParentReg, ExprId>>(),
                _ => BTreeMap::new(),
            };
            let path_registers: Box<[abi::SymRegister]> = path
                .registers
                .iter()
                .map(|(parent, &value)| {
                    let before = initial.get(parent).copied();
                    let initial_index = before.map_or(NO_VALUE, |id| builder.intern(id));
                    let final_index = builder.intern(value);
                    abi::SymRegister {
                        reg: register(function.namer, parent_desc(parent), &mut builder.strings),
                        initial: initial_index,
                        value: final_index,
                        changed: u8::from(before != Some(value)),
                        reserved: [0; 7],
                    }
                })
                .collect();
            let mut record = abi::SymPath {
                exit: abi::PATH_OTHER,
                target: NO_VALUE,
                address: 0,
                has_address: 0,
                reserved: [0; 7],
                constraints: ptr::null(),
                constraint_count: path_constraints.len() as u32,
                register_count: path_registers.len() as u32,
                registers: ptr::null(),
                steps: path.steps as u64,
                detail: ptr::null(),
            };
            let target = |record: &mut abi::SymPath,
                          target: &architectura::symex::SymbolicTarget,
                          builder: &mut Builder<'_>| {
                match target {
                    SsaTarget::Direct { va, .. } => {
                        record.address = *va;
                        record.has_address = 1;
                    }
                    SsaTarget::Indirect { value, .. } => record.target = builder.intern(*value),
                    SsaTarget::Block { .. } => {}
                    #[allow(unreachable_patterns)]
                    _ => {}
                }
            };
            let detail: Option<String> = match &path.exit {
                PathExit::Return { target: value } => {
                    record.exit = abi::PATH_RETURN;
                    record.target = value.map_or(NO_VALUE, |id| builder.intern(id));
                    None
                }
                PathExit::Trap { trap } => {
                    record.exit = abi::PATH_TRAP;
                    Some(trap.kind().name.to_string())
                }
                PathExit::Fault { kind } => {
                    record.exit = abi::PATH_FAULT;
                    kind.map(|kind| kind.name.to_string())
                }
                PathExit::Stop { reason } => {
                    record.exit = abi::PATH_STOP;
                    Some(format!("{reason:?}"))
                }
                PathExit::External { target: to } => {
                    record.exit = abi::PATH_EXTERNAL;
                    target(&mut record, to, &mut builder);
                    None
                }
                PathExit::Call { target: to, .. } => {
                    record.exit = abi::PATH_CALL;
                    target(&mut record, to, &mut builder);
                    None
                }
                PathExit::Unreachable => {
                    record.exit = abi::PATH_UNREACHABLE;
                    None
                }
                // A call the executor did not cross (no call policy): the
                // path ends at the call, with its state there.
                PathExit::Unsupported(architectura::symex::UnsupportedReason::Call {
                    target: to,
                    ..
                }) => {
                    record.exit = abi::PATH_CALL;
                    target(&mut record, to, &mut builder);
                    Some("the call was not crossed (no call policy)".to_string())
                }
                PathExit::Unsupported(architectura::symex::UnsupportedReason::Requirement {
                    reason,
                }) => {
                    record.exit = abi::PATH_REQUIREMENT;
                    Some((*reason).to_string())
                }
                PathExit::Unsupported(reason) => {
                    record.exit = abi::PATH_UNSUPPORTED;
                    Some(format!("{reason:?}"))
                }
                PathExit::BudgetExceeded(kind) => {
                    record.exit = abi::PATH_BUDGET;
                    Some(format!("{kind:?}"))
                }
                other => {
                    record.exit = abi::PATH_ERROR;
                    Some(format!("{other:?}"))
                }
            };
            record.detail = builder.strings.intern(detail.as_deref().unwrap_or(""));
            if !path_constraints.is_empty() {
                record.constraints = path_constraints.as_ptr();
            }
            if !path_registers.is_empty() {
                record.registers = path_registers.as_ptr();
            }
            constraints.push(path_constraints);
            registers.push(path_registers);
            paths.push(record);
        }

        let Builder {
            ids,
            names,
            exprs,
            operands,
            limbs,
            strings,
            ..
        } = builder;
        let texts = (0..exprs.len()).map(|_| OnceLock::new()).collect();
        Ok(Report {
            program,
            ids,
            names,
            exprs,
            paths,
            texts,
            _operands: operands,
            _limbs: limbs,
            _constraints: constraints,
            _registers: registers,
            _strings: strings,
        })
    }

    /// Run the program under `memory`, with opaque operations and calls
    /// either unsupported or havocked.
    fn explore<M: Clobber>(
        program: &mut SymbolicProgram,
        config: ExecutionConfig,
        memory: M,
        intrinsics: Option<HavocIntrinsics>,
        calls: Option<HavocCalls>,
        bindings: &HashMap<ExprId, ExprId>,
    ) -> architectura::symex::ExecutionReport {
        match intrinsics {
            Some(intrinsics) => explore_calls(program, config, memory, intrinsics, calls, bindings),
            None => explore_calls(
                program,
                config,
                memory,
                UnsupportedIntrinsicPolicy,
                calls,
                bindings,
            ),
        }
    }

    fn explore_calls<M: Clobber, I: IntrinsicPolicy<M>>(
        program: &mut SymbolicProgram,
        config: ExecutionConfig,
        memory: M,
        intrinsics: I,
        calls: Option<HavocCalls>,
        bindings: &HashMap<ExprId, ExprId>,
    ) -> architectura::symex::ExecutionReport {
        match calls {
            Some(calls) => {
                let context = ExecutionContext::new(
                    config,
                    memory,
                    intrinsics,
                    calls,
                    UnsupportedEffectPolicy,
                );
                execute_with_context(program, &context, bindings)
            }
            None => {
                let context = ExecutionContext::new(
                    config,
                    memory,
                    intrinsics,
                    UnsupportedCallPolicy,
                    UnsupportedEffectPolicy,
                );
                execute_with_context(program, &context, bindings)
            }
        }
    }

    /// Calls that return: every register the call summary says the callee
    /// defines or clobbers becomes a fresh symbol (`call@target#n.reg`), and
    /// a callee that may write memory makes the memory model forget what it
    /// knew. The callee is not explored.
    struct HavocCalls {
        namer: crate::names::Namer,
    }

    impl<M: Clobber> CallPolicy<M> for HavocCalls {
        type State = u64;

        fn initial_state(&self) -> Self::State {
            0
        }

        fn call(
            &self,
            _memory: &M,
            arena: &mut ExprArena,
            memory_state: &mut M::State,
            state: &mut Self::State,
            call: SummaryCall<'_>,
        ) -> Result<CallDecision, PolicyError> {
            let invocation = *state;
            *state += 1;
            let target = match call.target {
                SsaTarget::Direct { va, .. } => format!("{va:#x}"),
                _ => "indirect".to_string(),
            };
            if !matches!(
                call.summary.memory,
                architectura::ir::CallMemoryEffect::None | architectura::ir::CallMemoryEffect::Read
            ) {
                M::clobber(memory_state);
            }
            let outputs = call
                .summary
                .outputs
                .iter()
                .map(|parent| {
                    let name = (self.namer)(parent_desc(parent));
                    arena
                        .named_symbol(format!("call@{target}#{invocation}.{name}"), parent.bits)
                        .map(|symbol| (*parent, symbol))
                })
                .collect::<Result<BTreeMap<_, _>, _>>()?;
            Ok(CallDecision::Return { outputs })
        }
    }

    /// Opaque operations with no register, memory, fault, or control effect
    /// produce fresh symbols (`name#n.k`: the path's `n`-th such invocation,
    /// output `k`). Whatever the operation computes, a fresh symbol covers it;
    /// operations with other effects still end the path as unsupported,
    /// since dropping an effect would be unsound. `assume_no_faults` admits
    /// operations that may fault, under the stated assumption that they don't.
    struct HavocIntrinsics {
        assume_no_faults: bool,
    }

    impl<M: MemoryPolicy> IntrinsicPolicy<M> for HavocIntrinsics {
        type State = u64;

        fn initial_state(&self) -> Self::State {
            0
        }

        fn invoke(
            &self,
            _memory: &M,
            arena: &mut ExprArena,
            _memory_state: &mut M::State,
            state: &mut Self::State,
            call: IntrinsicCall<'_>,
        ) -> Result<IntrinsicDecision, PolicyError> {
            let descriptor = call.descriptor;
            let effect_free = descriptor.registers.is_empty()
                && matches!(
                    descriptor.memory,
                    architectura_core::OpaqueMemoryBehavior::None
                )
                && (self.assume_no_faults
                    || matches!(
                        descriptor.faults,
                        architectura_core::OpaqueFaultBehavior::None
                    ))
                && matches!(
                    descriptor.control,
                    architectura_core::OpaqueControlBehavior::FallThrough
                );
            if !effect_free {
                return Ok(IntrinsicDecision::Unsupported);
            }
            let invocation = *state;
            *state += 1;
            let name = descriptor.identity.name.as_str();
            let outputs = call
                .result_widths
                .iter()
                .enumerate()
                .map(|(index, &bits)| {
                    arena.named_symbol(format!("{name}#{invocation}.{index}"), bits)
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(IntrinsicDecision::Results(outputs))
        }
    }

    /// Each register's initial symbol: the prologue's edge arguments.
    fn prologue_arguments(program: &SymbolicProgram) -> BTreeMap<ParentReg, ExprId> {
        match program
            .block(architectura::symex::SymbolicBlockId::Prologue)
            .map(|block| &block.terminator)
        {
            Some(architectura::symex::SymbolicTerminator::Jump(SsaTarget::Block {
                arguments,
                ..
            })) => arguments
                .assignments
                .iter()
                .map(|assignment| (assignment.reg, assignment.argument))
                .collect(),
            _ => BTreeMap::new(),
        }
    }

    /// Bind named registers' initial values: the prologue's edge arguments
    /// are exactly the initial register symbols.
    fn bind_registers(
        program: &mut SymbolicProgram,
        manifest: &architectura_core::ArchManifest,
        values: &[abi::SymRegisterValue],
        bindings: &mut HashMap<ExprId, ExprId>,
    ) -> Result<(), Failure> {
        let platform = crate::platform::Platform::of_manifest(manifest)
            .ok_or_else(|| crate::invalid("unknown function architecture"))?;
        let prologue = prologue_arguments(program);
        for value in values {
            if value.name.is_null() {
                return Err(crate::invalid("null register name"));
            }
            // SAFETY: the entry point's caller passed NUL-terminated names.
            let name = unsafe { std::ffi::CStr::from_ptr(value.name) }.to_string_lossy();
            let desc = platform
                .register_by_name(&name)
                .map_err(|message| crate::invalid(&message))?;
            let parent = architectura::ir::register_view(desc, &manifest.register_file).parent;
            if desc.id.offset != 0 || parent.bits != desc.bits || parent.id != desc.id {
                return Err(crate::invalid(&format!(
                    "bind the full register, not the {name:?} slice"
                )));
            }
            // SAFETY: as above, `limbs` holds `limb_count` values.
            let mut limbs =
                unsafe { crate::array(value.limbs, value.limb_count, "limbs") }?.to_vec();
            limbs.resize(usize::from(desc.bits).div_ceil(64), 0);
            // Registers the function never reads have no initial symbol.
            if let Some(&symbol) = prologue.get(&parent) {
                let constant = program
                    .arena_mut()
                    .constant(&limbs, desc.bits)
                    .map_err(|error| crate::invalid(&format!("{name}: {error:?}")))?;
                bindings.insert(symbol, constant);
            }
        }
        Ok(())
    }

    fn parent_desc(parent: &ParentReg) -> RegisterDesc {
        RegisterDesc::new(parent.id, parent.bits)
    }

    /// Assigns dense, operands-first indices to the reachable DAG.
    struct Builder<'a> {
        program: &'a SymbolicProgram,
        index: HashMap<ExprId, u32>,
        ids: Vec<ExprId>,
        names: HashMap<ExprId, String>,
        exprs: Vec<abi::SymExpr>,
        operands: Vec<Box<[u32]>>,
        limbs: Vec<Box<[u64]>>,
        strings: Strings,
    }

    impl Builder<'_> {
        fn intern(&mut self, root: ExprId) -> u32 {
            if let Some(&index) = self.index.get(&root) {
                return index;
            }
            // Iterative post-order: expression DAGs can be deep.
            let mut stack = vec![(root, false)];
            while let Some((id, expanded)) = stack.pop() {
                if self.index.contains_key(&id) {
                    continue;
                }
                let children = self.children(id);
                if !expanded {
                    stack.push((id, true));
                    for child in children.into_iter().rev() {
                        if !self.index.contains_key(&child) {
                            stack.push((child, false));
                        }
                    }
                    continue;
                }
                let record = self.record(id, &children);
                let index = self.exprs.len() as u32;
                self.exprs.push(record);
                self.ids.push(id);
                self.index.insert(id, index);
            }
            self.index[&root]
        }

        fn children(&self, id: ExprId) -> Vec<ExprId> {
            match self.program.arena().view(id) {
                Ok(ExprView::Binary { a, b, .. } | ExprView::Compare { a, b, .. }) => vec![a, b],
                Ok(
                    ExprView::Unary { value, .. }
                    | ExprView::Zext { value }
                    | ExprView::Sext { value }
                    | ExprView::Trunc { value },
                ) => vec![value],
                Ok(ExprView::Select {
                    cond,
                    if_true,
                    if_false,
                }) => vec![cond, if_true, if_false],
                Ok(ExprView::SemanticProjection { args, .. }) => args.to_vec(),
                _ => Vec::new(),
            }
        }

        fn record(&mut self, id: ExprId, children: &[ExprId]) -> abi::SymExpr {
            let arena = self.program.arena();
            let bits = arena.bits(id).unwrap_or(0);
            let operands: Box<[u32]> = children.iter().map(|child| self.index[child]).collect();
            let mut record = abi::SymExpr {
                kind: abi::SYM_OTHER,
                op: abi::OP_NONE,
                bits,
                reserved: 0,
                operand_count: operands.len() as u32,
                operands: if operands.is_empty() {
                    ptr::null()
                } else {
                    operands.as_ptr()
                },
                limbs: ptr::null(),
                limb_count: 0,
                reserved2: 0,
                name: ptr::null(),
            };
            self.operands.push(operands);
            match arena.view(id) {
                Ok(ExprView::Constant(limbs)) => {
                    record.kind = abi::SYM_CONSTANT;
                    let boxed: Box<[u64]> = limbs.into();
                    record.limbs = boxed.as_ptr();
                    record.limb_count = boxed.len() as u32;
                    self.limbs.push(boxed);
                }
                Ok(ExprView::Symbol(symbol)) => {
                    record.kind = abi::SYM_SYMBOL;
                    let name = self
                        .names
                        .get(&id)
                        .cloned()
                        .or_else(|| arena.symbol_name(symbol).map(str::to_string))
                        .unwrap_or_else(|| format!("sym{}", self.exprs.len()));
                    self.names.insert(id, name.clone());
                    record.name = self.strings.intern(&name);
                }
                Ok(ExprView::Choice(spec)) => {
                    record.kind = abi::SYM_CHOICE;
                    let name = format!("choice{}", self.exprs.len());
                    self.names.insert(id, name.clone());
                    record.name = self.strings.intern(&name);
                    let _ = spec;
                }
                Ok(ExprView::Binary { op, .. }) => {
                    record.kind = abi::SYM_BINARY;
                    record.op = crate::view::binop_code(op);
                    record.name = self.strings.intern(&format!("{op:?}"));
                }
                Ok(ExprView::Unary { op, .. }) => {
                    record.kind = abi::SYM_UNARY;
                    record.op = crate::view::unop_code(op);
                    record.name = self.strings.intern(&format!("{op:?}"));
                }
                Ok(ExprView::Compare { op, .. }) => {
                    record.kind = abi::SYM_COMPARE;
                    record.op = crate::view::cmp_code(op);
                    record.name = self.strings.intern(&format!("{op:?}"));
                }
                Ok(ExprView::Zext { .. }) => record.kind = abi::SYM_ZEXT,
                Ok(ExprView::Sext { .. }) => record.kind = abi::SYM_SEXT,
                Ok(ExprView::Trunc { .. }) => record.kind = abi::SYM_TRUNC,
                Ok(ExprView::Select { .. }) => record.kind = abi::SYM_SELECT,
                Ok(ExprView::SemanticProjection { op, output, .. }) => {
                    record.kind = abi::SYM_SEMANTIC;
                    record.op = u32::from(output);
                    let name = format!("{op:?}");
                    self.names.insert(id, name.clone());
                    record.name = self.strings.intern(&name);
                }
                _ => {}
            }
            record
        }
    }
}
