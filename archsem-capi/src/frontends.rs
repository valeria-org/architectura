//! Bytecode frontends: Lua/LuaJIT, WebAssembly, EVM and .NET CIL.
//!
//! They lift a whole code object to the same neutral CFG as machine code, so
//! their results are ordinary `archsem_function`s.

use std::collections::BTreeMap;
use std::ffi::{c_char, CString};
use std::ptr;

use architectura::ir::Function;
use architectura_core::{InsnView, ResourceLimits};

use crate::abi;
use crate::lift::{flow_code, Failure, InsnMeta, LiftedFunction};
use crate::names::{cil_name, evm_name, lua_name, wasm_name};
use crate::{bytes, guarded, invalid, Error, FunctionView};

// ─── Lua/LuaJIT ───────────────────────────────────────────────────────────

/// Owning Lua chunk inventory. Predecoding avoids self-referential borrowing;
/// malformed function streams remain inventory entries with a lift diagnostic.
pub struct LuaModuleHandle {
    bytes: Vec<u8>,
    functions: Vec<Result<architectura::lua::LuaFunction, String>>,
    sources: Vec<CString>,
    lines: Vec<(u64, architectura::lua::LuaDebugInfo)>,
    root: u32,
}

/// Saved original LuaJIT instruction for an in-memory J-loop trace ID.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LuaTraceStart {
    pub trace_id: u16,
    pub start_word: u32,
}

/// Parse a Lua/LuaJIT binary chunk, owning a copy of its bytes.
///
/// # Safety
/// `bytes_ptr` must be readable for `len` bytes, `out` writable, and `error`
/// null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lua_module_open(
    bytes_ptr: *const u8,
    len: usize,
    out: *mut *mut LuaModuleHandle,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per caller contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let data = unsafe { bytes(bytes_ptr, len) }?;
        ResourceLimits::STANDARD
            .check(architectura_core::ResourceKind::InputBytes, len as u64)
            .map_err(|e| Failure::new(abi::STATUS_DECODE_FAILED, e.to_string()))?;
        let data = data.to_vec();
        let module = architectura::lua::LuaModule::parse(&data)
            .map_err(|e| Failure::new(abi::STATUS_DECODE_FAILED, e.to_string()))?;
        let root = module.root_index() as u32;
        let sources = module
            .prototypes()
            .iter()
            .enumerate()
            .map(|(index, _)| {
                let source = String::from_utf8_lossy(module.source_name(index).unwrap_or_default());
                CString::new(source.replace('\0', "\u{FFFD}")).expect("NULs were replaced")
            })
            .collect();
        let lines = module
            .prototypes()
            .iter()
            .enumerate()
            .map(|(index, p)| {
                (
                    p.code_offset() as u64,
                    module.debug_info(index).unwrap().clone(),
                )
            })
            .collect();
        let functions = (0..module.prototypes().len())
            .map(|i| module.decode_function(i).map_err(|e| e.to_string()))
            .collect();
        // SAFETY: as above. No borrowed chunk data escapes this scope.
        unsafe {
            *out = Box::into_raw(Box::new(LuaModuleHandle {
                bytes: data,
                functions,
                sources,
                lines,
                root,
            }))
        };
        Ok(())
    })
}

/// # Safety
/// `module` must be null or a live handle not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lua_module_free(module: *mut LuaModuleHandle) {
    if !module.is_null() {
        // SAFETY: caller guarantees unique live ownership.
        drop(unsafe { Box::from_raw(module) });
    }
}

/// Number of prototypes (including nested functions), or zero for null.
/// # Safety
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lua_function_count(module: *const LuaModuleHandle) -> u32 {
    // SAFETY: caller contract.
    unsafe { module.as_ref() }.map_or(0, |m| m.functions.len() as u32)
}

/// Root prototype index; LuaJIT inventories need not put it first.
/// Returns UINT32_MAX for null.
/// # Safety
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lua_root_index(module: *const LuaModuleHandle) -> u32 {
    // SAFETY: caller contract.
    unsafe { module.as_ref() }.map_or(u32::MAX, |m| m.root)
}

/// Source filename (not a function name), empty when stripped, null out of range.
/// Owned by the module; non-UTF8 bytes and embedded NULs are replaced.
/// # Safety
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lua_function_source(
    module: *const LuaModuleHandle,
    index: u32,
) -> *const c_char {
    // SAFETY: caller contract.
    unsafe { module.as_ref() }
        .and_then(|m| m.sources.get(index as usize))
        .map_or(ptr::null(), |s| s.as_ptr())
}

/// Source line of an aligned original serialized instruction, or NO_SOURCE_LINE.
/// # Safety
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lua_function_line(
    module: *const LuaModuleHandle,
    index: u32,
    origin: u64,
) -> u32 {
    let Some((base, info)) = unsafe { module.as_ref() }.and_then(|m| m.lines.get(index as usize))
    else {
        return abi::NO_SOURCE_LINE;
    };
    let Some(offset) = origin.checked_sub(*base) else {
        return abi::NO_SOURCE_LINE;
    };
    if offset % 4 != 0 {
        return abi::NO_SOURCE_LINE;
    }
    usize::try_from(offset / 4)
        .ok()
        .and_then(|pc| info.lines().get(pc))
        .copied()
        .unwrap_or(abi::NO_SOURCE_LINE)
}

/// Original chunk bytes, borrowed until the module is freed. A runtime adapter
/// can resolve constants and prototype metadata here when handling opaque ops.
/// # Safety
/// `module` must be null or live; `len` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lua_module_bytes(
    module: *const LuaModuleHandle,
    len: *mut usize,
) -> *const u8 {
    // SAFETY: caller contract.
    let module = unsafe { module.as_ref() };
    crate::write_count(len, module.map_or(0, |m| m.bytes.len()));
    module.map_or(ptr::null(), |m| m.bytes.as_ptr())
}

/// Lift a prototype to a CFG. "frame"/"link" identify the activation, and
/// "loop_limit", "modulo" and "power" are compiler-owned helper temporaries.
/// Guest values occupy 16-byte memory slots. Dynamic operations are opaque runtime contracts.
/// # Safety
/// `module` must be live, `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lift_lua_function(
    module: *const LuaModuleHandle,
    index: u32,
    flags: u32,
    out: *mut *mut FunctionView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; caller guarantees writable output.
        unsafe { *out = ptr::null_mut() };
        if flags & !abi::FUNCTION_KNOWN_FLAGS != 0 {
            return Err(invalid("unknown function flags"));
        }
        // SAFETY: caller contract.
        let module = unsafe { module.as_ref() }.ok_or_else(|| invalid("null module"))?;
        let function = module
            .functions
            .get(index as usize)
            .ok_or_else(|| invalid("prototype index is out of range"))?
            .as_ref()
            .map_err(|e| Failure::new(abi::STATUS_DECODE_FAILED, e.clone()))?;
        lift_lua_decoded(function, flags, out)
    })
}

/// Lift a captured LuaJIT prototype after restoring interpreter bytecode
/// using the supplied trace start words. This does not execute native traces.
///
/// # Safety
/// `module` must be live; `traces` must be readable for `trace_count` entries
/// when nonzero; `out` writable; and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lift_lua_function_restored(
    module: *const LuaModuleHandle,
    index: u32,
    traces: *const LuaTraceStart,
    trace_count: usize,
    flags: u32,
    out: *mut *mut FunctionView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; caller guarantees writable output.
        unsafe { *out = ptr::null_mut() };
        if flags & !abi::FUNCTION_KNOWN_FLAGS != 0 {
            return Err(invalid("unknown function flags"));
        }
        ResourceLimits::STANDARD
            .check(
                architectura_core::ResourceKind::DecodeRows,
                trace_count as u64,
            )
            .map_err(|e| Failure::new(abi::STATUS_DECODE_FAILED, e.to_string()))?;
        if trace_count != 0 && traces.is_null() {
            return Err(invalid("null trace start table"));
        }
        let starts = if trace_count == 0 {
            &[][..]
        } else {
            // SAFETY: caller contract and non-null check above.
            unsafe { std::slice::from_raw_parts(traces, trace_count) }
        };
        let starts: Vec<_> = starts
            .iter()
            .map(|entry| (entry.trace_id, entry.start_word))
            .collect();
        // SAFETY: caller contract.
        let module = unsafe { module.as_ref() }.ok_or_else(|| invalid("null module"))?;
        let parsed = architectura::lua::LuaModule::parse(&module.bytes)
            .map_err(|e| Failure::new(abi::STATUS_DECODE_FAILED, e.to_string()))?;
        let function = parsed
            .decode_function_restored(index as usize, &starts)
            .map_err(|e| Failure::new(abi::STATUS_DECODE_FAILED, e.to_string()))?;
        lift_lua_decoded(&function, flags, out)
    })
}

/// Lift a captured LuaJIT prototype after validating its separate in-memory
/// function header and restoring patched body words. Native traces are not run.
///
/// # Safety
/// `module` must be live; `traces` readable for `trace_count` entries when
/// nonzero; `out` writable; and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lift_lua_function_restored_with_header(
    module: *const LuaModuleHandle,
    index: u32,
    header_word: u32,
    traces: *const LuaTraceStart,
    trace_count: usize,
    flags: u32,
    out: *mut *mut FunctionView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; caller guarantees writable output.
        unsafe { *out = ptr::null_mut() };
        if flags & !abi::FUNCTION_KNOWN_FLAGS != 0 {
            return Err(invalid("unknown function flags"));
        }
        ResourceLimits::STANDARD
            .check(
                architectura_core::ResourceKind::DecodeRows,
                trace_count as u64,
            )
            .map_err(|e| Failure::new(abi::STATUS_DECODE_FAILED, e.to_string()))?;
        if trace_count != 0 && traces.is_null() {
            return Err(invalid("null trace start table"));
        }
        let starts = if trace_count == 0 {
            &[][..]
        } else {
            // SAFETY: caller contract and non-null check above.
            unsafe { std::slice::from_raw_parts(traces, trace_count) }
        };
        let starts: Vec<_> = starts
            .iter()
            .map(|entry| (entry.trace_id, entry.start_word))
            .collect();
        // SAFETY: caller contract.
        let module = unsafe { module.as_ref() }.ok_or_else(|| invalid("null module"))?;
        let parsed = architectura::lua::LuaModule::parse(&module.bytes)
            .map_err(|e| Failure::new(abi::STATUS_DECODE_FAILED, e.to_string()))?;
        let function = parsed
            .decode_function_restored_with_header(index as usize, header_word, &starts)
            .map_err(|e| Failure::new(abi::STATUS_DECODE_FAILED, e.to_string()))?;
        lift_lua_decoded(&function, flags, out)
    })
}

fn lift_lua_decoded(
    function: &architectura::lua::LuaFunction,
    flags: u32,
    out: *mut *mut FunctionView,
) -> Result<(), Failure> {
    let lifted = |function: Function, meta| LiftedFunction {
        namer: lua_name,
        manifest: &architectura::lua::LUA_MANIFEST,
        isa: None,
        function,
        meta,
    };
    let result = match architectura::lua::lift_decoded_function_cfg(
        function.clone(),
        &ResourceLimits::STANDARD,
    ) {
        Ok(done) => {
            let metas = done
                .function
                .instructions()
                .iter()
                .map(|insn| {
                    let (address, mut record) = meta(
                        insn,
                        insn.instruction().mnemonic().as_str().to_uppercase(),
                        insn.route().as_str().to_string(),
                    );
                    if insn.is_synthetic() {
                        record.disassembly = format!(
                            "{} ; synthetic for {:#x}",
                            record.disassembly,
                            insn.origin_address()
                        );
                    }
                    (address, record)
                })
                .collect();
            Ok(lifted(done.outcome.function, metas))
        }
        Err(architectura::lua::CfgError::Driver(failure)) => {
            let failure = *failure;
            let message = format!("cfg driver: {:?}", failure.error);
            let partial = (flags & abi::FUNCTION_KEEP_PARTIAL != 0)
                .then(|| Box::new(lifted(failure.function, BTreeMap::new())));
            Err((Failure::new(abi::STATUS_INCOMPLETE, message), partial))
        }
        Err(e) => Err((Failure::new(abi::STATUS_LIFT_FAILED, e.to_string()), None)),
    };
    publish(out, result, flags)
}

fn meta<I: InsnView>(insn: &I, mnemonic: String, route: String) -> (u64, InsnMeta) {
    (
        insn.address(),
        InsnMeta {
            length: insn.byte_len() as u32,
            disassembly: mnemonic.to_lowercase(),
            mnemonic,
            flow: flow_code(insn.flow_control()),
            semantic_row: route,
            provider: "asem-route",
            coverage: abi::COVERAGE_UNKNOWN,
            ..InsnMeta::default()
        },
    )
}

/// Write `function` (or, when discovery failed with `keep_partial`, the
/// diagnostic snapshot) to `out`, canonicalizing its CFG first when `flags`
/// ask for it.
fn publish(
    out: *mut *mut FunctionView,
    result: Result<LiftedFunction, (Failure, Option<Box<LiftedFunction>>)>,
    flags: u32,
) -> Result<(), Failure> {
    let result = result.and_then(|mut lifted| {
        if flags & abi::FUNCTION_CANONICALIZE_CFG == 0 {
            return Ok(lifted);
        }
        match crate::optimize::canonicalize(&mut lifted.function) {
            Ok(()) => Ok(lifted),
            Err(failure) => {
                let partial = (flags & abi::FUNCTION_KEEP_PARTIAL != 0).then(|| Box::new(lifted));
                Err((failure, partial))
            }
        }
    });
    match result {
        Ok(function) => {
            // SAFETY: the entry point checked `out`.
            unsafe { *out = Box::into_raw(Box::new(FunctionView::new(function))) };
            Ok(())
        }
        Err((failure, partial)) => {
            if let Some(partial) = partial {
                // SAFETY: as above.
                unsafe { *out = Box::into_raw(Box::new(FunctionView::new(*partial))) };
            }
            Err(failure)
        }
    }
}

// ─── EVM ─────────────────────────────────────────────────────────────────

fn evm_fork(fork: u32) -> Option<architectura::evm::EvmFork> {
    use architectura::evm::EvmFork as F;
    Some(match fork {
        abi::EVM_FORK_FRONTIER => F::Frontier,
        abi::EVM_FORK_HOMESTEAD => F::Homestead,
        abi::EVM_FORK_BYZANTIUM => F::Byzantium,
        abi::EVM_FORK_CONSTANTINOPLE => F::Constantinople,
        abi::EVM_FORK_ISTANBUL => F::Istanbul,
        abi::EVM_FORK_LONDON => F::London,
        abi::EVM_FORK_PARIS => F::Paris,
        abi::EVM_FORK_SHANGHAI => F::Shanghai,
        abi::EVM_FORK_CANCUN => F::Cancun,
        abi::EVM_FORK_PRAGUE => F::Prague,
        abi::EVM_FORK_OSAKA => F::Osaka,
        _ => return None,
    })
}

fn lift_evm(
    code: &[u8],
    fork: u32,
    keep_partial: bool,
) -> Result<LiftedFunction, (Failure, Option<Box<LiftedFunction>>)> {
    let fork =
        evm_fork(fork).ok_or_else(|| (invalid(&format!("unknown EVM fork {fork}")), None))?;
    let code = architectura::evm::EvmCode::parse(code, fork).map_err(|error| {
        (
            Failure::new(abi::STATUS_DECODE_FAILED, error.to_string()),
            None,
        )
    })?;
    let lifted = |function: Function, meta| LiftedFunction {
        namer: evm_name,
        manifest: &architectura::evm::EVM_MANIFEST,
        isa: None,
        function,
        meta,
    };
    match architectura::evm::lift_code_cfg(&code, &ResourceLimits::STANDARD) {
        Ok(lifted_code) => {
            let metas = lifted_code
                .function
                .instructions()
                .iter()
                .map(|insn| {
                    let mnemonic = insn
                        .opcode()
                        .map_or_else(|| "SYNTHETIC".to_string(), |opcode| format!("{opcode:?}"));
                    meta(insn, mnemonic, format!("{:?}", insn.route()))
                })
                .collect();
            Ok(lifted(lifted_code.outcome.function, metas))
        }
        Err(architectura::evm::CfgError::Driver(failure)) => {
            let failure = *failure;
            let message = format!("cfg driver: {:?}", failure.error);
            let partial = keep_partial.then(|| Box::new(lifted(failure.function, BTreeMap::new())));
            Err((Failure::new(abi::STATUS_INCOMPLETE, message), partial))
        }
        Err(error) => Err((
            Failure::new(abi::STATUS_LIFT_FAILED, error.to_string()),
            None,
        )),
    }
}

/// Lift EVM bytecode (runtime or init code) for `fork` (`ARCHSEM_EVM_FORK_*`)
/// to a complete CFG. Jump targets are resolved by archsem's value-set
/// analysis.
///
/// # Safety
///
/// `code` must be readable for `len` bytes, `out` writable, and `error` null
/// or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lift_evm(
    code: *const u8,
    len: usize,
    fork: u32,
    flags: u32,
    out: *mut *mut FunctionView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        if flags & !abi::FUNCTION_KNOWN_FLAGS != 0 {
            return Err(invalid("unknown function flags"));
        }
        // SAFETY: guaranteed by the caller.
        let code = unsafe { bytes(code, len) }?;
        publish(
            out,
            lift_evm(code, fork, flags & abi::FUNCTION_KEEP_PARTIAL != 0),
            flags,
        )
    })
}

// ─── CIL ─────────────────────────────────────────────────────────────────

/// Opaque .NET module handle: an owned copy of the PE image plus its method
/// names. The image is re-parsed per call (parsing is cheap), which keeps the
/// handle free of self-references.
pub struct CilModuleHandle {
    image: Vec<u8>,
    names: Vec<CString>,
    entry: u32,
}

fn cil_failure(error: impl std::fmt::Display) -> Failure {
    Failure::new(abi::STATUS_DECODE_FAILED, error.to_string())
}

fn default_mode(module: &architectura::cil::CilModule<'_>) -> architectura_core::CpuMode {
    module.forced_mode().unwrap_or(architectura::cil::CIL64)
}

/// Open a .NET PE image (`.dll`/`.exe`). The bytes are copied.
///
/// # Safety
///
/// `image` must be readable for `len` bytes, `out` writable, and `error` null
/// or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_cil_module_open(
    image: *const u8,
    len: usize,
    out: *mut *mut CilModuleHandle,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let image = unsafe { bytes(image, len) }?.to_vec();
        let module = architectura::cil::CilModule::parse(&image).map_err(cil_failure)?;
        let mode = default_mode(&module);
        let names = module
            .methods()
            .map(|rid| {
                let name = module
                    .method(rid, mode)
                    .map_or_else(|_| String::new(), |method| method.name.into_owned());
                CString::new(name.replace('\0', "\u{FFFD}")).expect("NULs were replaced")
            })
            .collect();
        let entry = module.entry_point().map_or(0, |rid| rid.get());
        drop(module);
        // SAFETY: as above.
        unsafe {
            *out = Box::into_raw(Box::new(CilModuleHandle {
                image,
                names,
                entry,
            }))
        };
        Ok(())
    })
}

/// # Safety
///
/// `module` must be null or a module that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_cil_module_free(module: *mut CilModuleHandle) {
    if !module.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(module) });
    }
}

/// The number of methods; method ids run from 1 to this count.
///
/// # Safety
///
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_cil_method_count(module: *const CilModuleHandle) -> u32 {
    // SAFETY: guaranteed by the caller.
    unsafe { module.as_ref() }.map_or(0, |module| module.names.len() as u32)
}

/// The name of method `id` (1-based), or null. Owned by the module.
///
/// # Safety
///
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_cil_method_name(
    module: *const CilModuleHandle,
    id: u32,
) -> *const c_char {
    // SAFETY: guaranteed by the caller.
    unsafe { module.as_ref() }
        .and_then(|module| module.names.get((id as usize).checked_sub(1)?))
        .map_or(ptr::null(), |name| name.as_ptr())
}

/// The id of the first method named `name`, or 0.
///
/// # Safety
///
/// `module` must be null or live; `name` must be null or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_cil_find_method(
    module: *const CilModuleHandle,
    name: *const c_char,
) -> u32 {
    // SAFETY: guaranteed by the caller.
    let (Some(module), false) = (unsafe { module.as_ref() }, name.is_null()) else {
        return 0;
    };
    // SAFETY: guaranteed by the caller.
    let name = unsafe { std::ffi::CStr::from_ptr(name) };
    module
        .names
        .iter()
        .position(|candidate| candidate.as_c_str() == name)
        .map_or(0, |index| index as u32 + 1)
}

/// The entry point's method id, or 0.
///
/// # Safety
///
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_cil_entry_point(module: *const CilModuleHandle) -> u32 {
    // SAFETY: guaranteed by the caller.
    unsafe { module.as_ref() }.map_or(0, |module| module.entry)
}

/// Lift method `id` to a complete CFG with its exception handlers and
/// exceptional edges. `pointer_bits` is 32 or 64, or 0 for the image's
/// required width (64 when it has none).
///
/// # Safety
///
/// `module` must be live, `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lift_cil_method(
    module: *const CilModuleHandle,
    id: u32,
    pointer_bits: u32,
    flags: u32,
    out: *mut *mut FunctionView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        if flags & !abi::FUNCTION_KNOWN_FLAGS != 0 {
            return Err(invalid("unknown function flags"));
        }
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { module.as_ref() }.ok_or_else(|| invalid("null module"))?;
        if id == 0 || id as usize > handle.names.len() {
            return Err(invalid(&format!("no method with id {id}")));
        }
        let module = architectura::cil::CilModule::parse(&handle.image).map_err(cil_failure)?;
        let mode = match pointer_bits {
            0 => default_mode(&module),
            32 => architectura::cil::CIL32,
            64 => architectura::cil::CIL64,
            other => return Err(invalid(&format!("pointer width {other} is not 32 or 64"))),
        };
        let body = module
            .method_body(architectura::cil::cildec::Rid::new(id), mode)
            .map_err(|error| Failure::new(abi::STATUS_UNSUPPORTED, error.to_string()))?;
        let keep_partial = flags & abi::FUNCTION_KEEP_PARTIAL != 0;
        let result =
            match architectura::cil::lift_method_cfg(&module, &body, &ResourceLimits::STANDARD) {
                Ok(lifted) => {
                    let metas = cil_metas(lifted.function.instructions());
                    Ok(LiftedFunction {
                        namer: cil_name,
                        manifest: &architectura::cil::CIL_MANIFEST,
                        isa: None,
                        function: lifted.outcome.function,
                        meta: metas,
                    })
                }
                Err(architectura::cil::CfgError::Driver(failure)) => {
                    let failure = *failure;
                    let message = format!("cfg driver: {:?}", failure.error);
                    let partial = keep_partial.then(|| {
                        Box::new(LiftedFunction {
                            namer: cil_name,
                            manifest: &architectura::cil::CIL_MANIFEST,
                            isa: None,
                            function: failure.function,
                            meta: BTreeMap::new(),
                        })
                    });
                    Err((Failure::new(abi::STATUS_INCOMPLETE, message), partial))
                }
                Err(error) => Err((
                    Failure::new(abi::STATUS_UNSUPPORTED, error.to_string()),
                    None,
                )),
            };
        publish(out, result, flags)
    })
}

fn cil_metas(instructions: &[architectura::cil::CilInsn]) -> BTreeMap<u64, InsnMeta> {
    instructions
        .iter()
        .map(|insn| {
            let mnemonic = if insn.is_synthetic() {
                "SYNTHETIC".to_string()
            } else {
                format!("{:?}", insn.opcode()).to_uppercase()
            };
            meta(insn, mnemonic, format!("{:?}", insn.route()))
        })
        .collect()
}

// ─── WebAssembly ─────────────────────────────────────────────────────────

/// Opaque WebAssembly module handle (validated, owning its bytes).
pub struct WasmModuleHandle {
    module: architectura::wasm::WasmModule,
    names: Vec<CString>,
}

/// Parse and validate a WebAssembly module (all standardized proposals
/// enabled). The bytes are copied.
///
/// # Safety
///
/// `bytes` must be readable for `len` bytes, `out` writable, and `error` null
/// or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_wasm_module_open(
    bytes_ptr: *const u8,
    len: usize,
    out: *mut *mut WasmModuleHandle,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let data = unsafe { bytes(bytes_ptr, len) }?;
        let module = architectura::wasm::WasmModule::parse(data)
            .map_err(|error| Failure::new(abi::STATUS_DECODE_FAILED, error.to_string()))?;
        let names = module
            .functions()
            .iter()
            .map(|function| {
                let name = module.function_name(function.index).unwrap_or("");
                CString::new(name.replace('\0', "\u{FFFD}")).expect("NULs were replaced")
            })
            .collect();
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(Box::new(WasmModuleHandle { module, names })) };
        Ok(())
    })
}

/// # Safety
///
/// `module` must be null or a module that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_wasm_module_free(module: *mut WasmModuleHandle) {
    if !module.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(module) });
    }
}

/// The size of the function index space (imports first).
///
/// # Safety
///
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_wasm_function_count(module: *const WasmModuleHandle) -> u32 {
    // SAFETY: guaranteed by the caller.
    unsafe { module.as_ref() }.map_or(0, |module| module.names.len() as u32)
}

/// Function `index`'s name from the name section ("" when it has none), or
/// null for an index out of range. Owned by the module.
///
/// # Safety
///
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_wasm_function_name(
    module: *const WasmModuleHandle,
    index: u32,
) -> *const c_char {
    // SAFETY: guaranteed by the caller.
    unsafe { module.as_ref() }
        .and_then(|module| module.names.get(index as usize))
        .map_or(ptr::null(), |name| name.as_ptr())
}

/// Non-zero when function `index` is imported (has no body to lift).
///
/// # Safety
///
/// `module` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_wasm_function_is_imported(
    module: *const WasmModuleHandle,
    index: u32,
) -> i32 {
    // SAFETY: guaranteed by the caller.
    unsafe { module.as_ref() }
        .and_then(|module| module.module.function(index))
        .map_or(0, |function| i32::from(function.is_imported()))
}

/// Lift defined function `index` to a complete CFG. Its registers are
/// "local0", "stack3", "global1", "sp", "link"; a `call` exits with the
/// callee's function index as its direct target.
///
/// # Safety
///
/// `module` must be live, `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lift_wasm_function(
    module: *const WasmModuleHandle,
    index: u32,
    flags: u32,
    out: *mut *mut FunctionView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        if flags & !abi::FUNCTION_KNOWN_FLAGS != 0 {
            return Err(invalid("unknown function flags"));
        }
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { module.as_ref() }.ok_or_else(|| invalid("null module"))?;
        let keep_partial = flags & abi::FUNCTION_KEEP_PARTIAL != 0;
        let lifted = |function: Function, meta| LiftedFunction {
            namer: wasm_name,
            manifest: &architectura::wasm::WASM_MANIFEST,
            isa: None,
            function,
            meta,
        };
        let result = match architectura::wasm::lift_function_cfg(
            &handle.module,
            index,
            &ResourceLimits::STANDARD,
        ) {
            Ok(done) => {
                let metas = done
                    .function
                    .instructions()
                    .iter()
                    .map(|insn| {
                        meta(
                            insn,
                            insn.mnemonic_id().as_str().to_uppercase(),
                            insn.mnemonic_id().as_str().to_string(),
                        )
                    })
                    .collect();
                Ok(lifted(done.outcome.function, metas))
            }
            Err(architectura::wasm::CfgError::Decode(error)) => Err((
                Failure::new(abi::STATUS_INVALID_ARGUMENT, error.to_string()),
                None,
            )),
            Err(architectura::wasm::CfgError::Driver(failure)) => {
                let failure = *failure;
                let message = format!("cfg driver: {:?}", failure.error);
                let partial =
                    keep_partial.then(|| Box::new(lifted(failure.function, BTreeMap::new())));
                Err((Failure::new(abi::STATUS_INCOMPLETE, message), partial))
            }
            Err(error) => Err((
                Failure::new(abi::STATUS_LIFT_FAILED, error.to_string()),
                None,
            )),
        };
        publish(out, result, flags)
    })
}
