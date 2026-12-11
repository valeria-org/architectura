//! C ABI for lifting x86 and AArch64 machine code with archsem.
//!
//! This crate is the native-library face of archsem for C and C++ consumers.
//! The contract is `include/archsem.h`; `include/archsem.hpp` wraps it in a
//! header-only C++17 API with RAII ownership and exceptions. See `README.md`.
//!
//! The surface is intentionally narrow: decode and lift one instruction, or
//! discover and lift a reachable CFG from an in-memory image, then walk the
//! typed RTL through flat, pointer-stable records. Everything the flat records
//! summarize (memory contracts, opaque descriptors, choice specifications) is
//! also available exactly, as text or as the checked JSON action record.
//!
//! # Conventions
//!
//! * Fallible calls return an `archsem_status` and, when the caller passes a
//!   non-null `archsem_error **`, a heap error the caller frees.
//! * Every pointer returned by an accessor is owned by the object it came from
//!   and remains valid until that object is freed. Objects are immutable once
//!   created, so concurrent reads from several threads are safe; a lifter may
//!   be shared by threads lifting concurrently.
//! * No Rust panic crosses the boundary: one is reported as
//!   `ARCHSEM_STATUS_INTERNAL`.

use std::ffi::{c_char, c_int, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

pub mod abi;
mod analysis;
mod bit_facts;
mod details;
mod frontends;
mod lift;
mod machine;
mod machine_ffi;
mod names;
mod optimize;
mod platform;
mod records;
mod registers;
mod symex;
mod view;

pub use analysis::*;
pub use bit_facts::*;
pub use frontends::*;
use lift::{Failure, Lifter};
pub use machine_ffi::*;
pub use symex::*;
pub use view::{FragmentView, FunctionView};

/// An error reported through an `archsem_error **` out-parameter.
pub struct Error {
    status: i32,
    message: CString,
}

impl Error {
    fn new(failure: Failure) -> Self {
        let message = failure.message.replace('\0', "\u{FFFD}");
        Self {
            status: failure.status,
            message: CString::new(message).expect("NULs were replaced"),
        }
    }
}

/// Opaque lifter handle.
pub struct LifterHandle(pub(crate) Lifter);

fn report(error: *mut *mut Error, failure: Failure) -> i32 {
    let status = failure.status;
    if !error.is_null() {
        // SAFETY: the caller passed a writable `archsem_error **`.
        unsafe { *error = Box::into_raw(Box::new(Error::new(failure))) };
    }
    status
}

/// Run a fallible entry point, converting panics and failures to a status.
pub(crate) fn guarded(error: *mut *mut Error, body: impl FnOnce() -> Result<(), Failure>) -> i32 {
    if !error.is_null() {
        // SAFETY: the caller passed a writable `archsem_error **`.
        unsafe { *error = ptr::null_mut() };
    }
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => abi::STATUS_OK,
        Ok(Err(failure)) => report(error, failure),
        Err(panic) => {
            let detail = panic
                .downcast_ref::<&str>()
                .map(|text| (*text).to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic payload".to_string());
            report(
                error,
                Failure::new(abi::STATUS_INTERNAL, format!("internal error: {detail}")),
            )
        }
    }
}

pub(crate) fn invalid(message: &str) -> Failure {
    Failure::new(abi::STATUS_INVALID_ARGUMENT, message)
}

/// Borrow a caller byte buffer; a null pointer is only valid with length 0.
///
/// # Safety
///
/// `data` must be null or point at `len` readable bytes.
pub(crate) unsafe fn bytes<'a>(data: *const u8, len: usize) -> Result<&'a [u8], Failure> {
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() {
        return Err(invalid("null byte buffer with non-zero length"));
    }
    // SAFETY: guaranteed by the caller.
    Ok(unsafe { std::slice::from_raw_parts(data, len) })
}

pub(crate) fn write_count(out: *mut usize, len: usize) {
    if !out.is_null() {
        // SAFETY: the caller passed a writable `size_t *`.
        unsafe { *out = len };
    }
}

/// Borrow a caller-sized options record whose first field is `struct_size`.
///
/// A record smaller than this revision's is rejected; a larger one (from a
/// newer header) is accepted and its unknown tail ignored.
///
/// # Safety
///
/// `record` must be null or point at a readable record of at least
/// `struct_size` bytes.
pub(crate) unsafe fn sized<'a, T>(record: *const T, what: &str) -> Result<Option<&'a T>, Failure> {
    if record.is_null() {
        return Ok(None);
    }
    if !record.is_aligned() {
        return Err(invalid(&format!("{what} pointer is misaligned")));
    }
    // SAFETY: every sized record starts with a `uint32_t struct_size`.
    let size = unsafe { record.cast::<u32>().read_unaligned() } as usize;
    if size < std::mem::size_of::<T>() {
        return Err(invalid(&format!(
            "{what}.struct_size is {size}, expected at least {}",
            std::mem::size_of::<T>()
        )));
    }
    // SAFETY: guaranteed by the caller.
    Ok(Some(unsafe { &*record }))
}

/// Copy a caller-sized options record whose first field is `struct_size`.
///
/// Unlike [`sized`], this accepts a record from an older header of the same
/// ABI version: one at least `min_size` bytes long, whose missing tail takes
/// the zero default. A larger record (from a newer header) is accepted and its
/// unknown tail ignored.
///
/// # Safety
///
/// `record` must be null or point at a readable record of at least
/// `struct_size` bytes, and `T` must be a plain `#[repr(C)]` record for which
/// all-zero bytes are a valid value (integers, raw pointers, optional
/// function pointers).
pub(crate) unsafe fn versioned<T: Copy>(
    record: *const T,
    min_size: usize,
    what: &str,
) -> Result<Option<T>, Failure> {
    if record.is_null() {
        return Ok(None);
    }
    // SAFETY: every sized record starts with a `uint32_t struct_size`.
    let size = unsafe { record.cast::<u32>().read_unaligned() } as usize;
    if size < min_size {
        return Err(invalid(&format!(
            "{what}.struct_size is {size}, expected at least {min_size}"
        )));
    }
    let mut copy = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: the caller's record holds at least `size` readable bytes, the
    // copy is bounded by both sizes, and a zeroed tail is valid per the
    // contract on `T`.
    Ok(Some(unsafe {
        ptr::copy_nonoverlapping(
            record.cast::<u8>(),
            copy.as_mut_ptr().cast::<u8>(),
            size.min(std::mem::size_of::<T>()),
        );
        copy.assume_init()
    }))
}

/// Borrow a caller array; a null pointer is only valid with count 0.
///
/// # Safety
///
/// `data` must be null or point at `count` readable elements.
pub(crate) unsafe fn array<'a, T>(
    data: *const T,
    count: usize,
    what: &str,
) -> Result<&'a [T], Failure> {
    if count == 0 {
        return Ok(&[]);
    }
    if data.is_null() {
        return Err(invalid(&format!("null {what} with non-zero count")));
    }
    if !data.is_aligned() {
        return Err(invalid(&format!("{what} pointer is misaligned")));
    }
    // SAFETY: guaranteed by the caller.
    Ok(unsafe { std::slice::from_raw_parts(data, count) })
}

// ─── version and errors ──────────────────────────────────────────────────

/// The ABI revision this library implements (`ARCHSEM_ABI_VERSION`).
#[unsafe(no_mangle)]
pub extern "C" fn archsem_abi_version() -> u32 {
    abi::ABI_VERSION
}

/// The compatible revision of that ABI (`ARCHSEM_ABI_MINOR_VERSION`).
#[unsafe(no_mangle)]
pub extern "C" fn archsem_abi_minor_version() -> u32 {
    abi::ABI_MINOR_VERSION
}

/// The library's semantic version as a static NUL-terminated string.
#[unsafe(no_mangle)]
pub extern "C" fn archsem_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// # Safety
///
/// `error` must be null or a live error returned by this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_error_status(error: *const Error) -> i32 {
    // SAFETY: guaranteed by the caller.
    unsafe { error.as_ref() }.map_or(abi::STATUS_INVALID_ARGUMENT, |error| error.status)
}

/// # Safety
///
/// `error` must be null or a live error returned by this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_error_message(error: *const Error) -> *const c_char {
    // SAFETY: guaranteed by the caller.
    unsafe { error.as_ref() }.map_or(ptr::null(), |error| error.message.as_ptr())
}

/// # Safety
///
/// `error` must be null or an error returned by this library that has not
/// been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_error_free(error: *mut Error) {
    if !error.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(error) });
    }
}

// ─── lifter ──────────────────────────────────────────────────────────────

/// Create a lifter with the architecture's default decoder extensions.
/// Select AArch64 opt-in profiles through [`archsem_lifter_new_with_options`].
///
/// # Safety
///
/// `out` must be writable; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lifter_new(
    arch: u32,
    flags: u32,
    out: *mut *mut LifterHandle,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        let lifter = Lifter::new(arch, flags, abi::SEGMENTATION_FLAT, None, None)?;
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(Box::new(LifterHandle(lifter))) };
        Ok(())
    })
}

/// Create a lifter from an `archsem_lifter_options` record; a null `options`
/// behaves like `archsem_lifter_new(arch, 0, ...)`. An unknown
/// `segmentation` value is rejected.
///
/// # Safety
///
/// `options` must be null or a valid record whose string array holds
/// `extension_count` NUL-terminated strings; `out` must be writable; `error`
/// must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lifter_new_with_options(
    arch: u32,
    options: *const abi::LifterOptions,
    out: *mut *mut LifterHandle,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let options = unsafe {
            versioned(
                options,
                abi::LifterOptions::V1_SIZE,
                "archsem_lifter_options",
            )
        }?;
        let options = options.as_ref();
        let flags = options.map_or(0, |options| options.flags);
        let platform = lift::architecture(arch).map(|(isa, _, _)| platform::Platform::of_isa(isa));
        // SAFETY: guaranteed by the caller.
        let optimize = unsafe {
            optimize_settings(
                options.map_or(ptr::null(), |options| options.optimize),
                platform,
            )
        }?;
        let segmentation = options.map_or(abi::SEGMENTATION_FLAT, |options| options.segmentation);
        let extensions = match options {
            Some(options) if !options.extensions.is_null() => {
                // SAFETY: guaranteed by the caller.
                let names = unsafe {
                    array(
                        options.extensions,
                        options.extension_count,
                        "extension array",
                    )
                }?;
                let names = names
                    .iter()
                    .map(|&name| {
                        if name.is_null() {
                            return Err(invalid("null extension name"));
                        }
                        // SAFETY: guaranteed by the caller.
                        unsafe { std::ffi::CStr::from_ptr(name) }
                            .to_str()
                            .map(str::to_string)
                            .map_err(|_| invalid("extension name is not UTF-8"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Some(names)
            }
            _ => None,
        };
        let lifter = Lifter::new(arch, flags, segmentation, extensions.as_deref(), optimize)?;
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(Box::new(LifterHandle(lifter))) };
        Ok(())
    })
}

/// Parse an optional `archsem_optimize_options` record.
///
/// # Safety
///
/// `record` must be null or a valid record whose arrays hold their counts.
pub(crate) unsafe fn optimize_settings(
    record: *const abi::OptimizeOptions,
    platform: Option<platform::Platform>,
) -> Result<Option<optimize::OptimizeSettings>, Failure> {
    // SAFETY: guaranteed by the caller.
    let Some(record) = (unsafe {
        versioned(
            record,
            std::mem::size_of::<abi::OptimizeOptions>(),
            "archsem_optimize_options",
        )
    })?
    else {
        return Ok(None);
    };
    // SAFETY: guaranteed by the caller.
    unsafe { optimize::OptimizeSettings::parse(&record, platform) }.map(Some)
}

/// The number of decoder extensions `arch` defines (0 for an unknown arch).
#[unsafe(no_mangle)]
pub extern "C" fn archsem_arch_extension_count(arch: u32) -> usize {
    lift::architecture(arch).map_or(0, |(_, manifest, _)| manifest.extensions.len())
}

/// The name of decoder extension `index` of `arch`, or null. Static storage.
#[unsafe(no_mangle)]
pub extern "C" fn archsem_arch_extension_name(arch: u32, index: usize) -> *const c_char {
    static NAMES: std::sync::OnceLock<Vec<Vec<CString>>> = std::sync::OnceLock::new();
    let names = NAMES.get_or_init(|| {
        (0..=abi::ARCH_AARCH64)
            .map(|arch| {
                lift::architecture(arch).map_or_else(Vec::new, |(_, manifest, _)| {
                    manifest
                        .extensions
                        .iter()
                        .map(|extension| CString::new(extension.name).expect("no NULs"))
                        .collect()
                })
            })
            .collect()
    });
    names
        .get(arch as usize)
        .and_then(|names| names.get(index))
        .map_or(ptr::null(), |name| name.as_ptr())
}

/// # Safety
///
/// `lifter` must be null or a lifter returned by this library that has not
/// been freed, and no other thread may be using it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lifter_free(lifter: *mut LifterHandle) {
    if !lifter.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(lifter) });
    }
}

// ─── single instructions ─────────────────────────────────────────────────

/// Decode the first instruction in `bytes` (at virtual address `address`) and
/// lift it to a fragment. Trailing bytes are ignored; the fragment's info
/// reports the decoded length.
///
/// # Safety
///
/// `lifter` must be a live lifter, `bytes` must point at `len` readable bytes,
/// `out` must be writable, and `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lift_instruction(
    lifter: *const LifterHandle,
    bytes: *const u8,
    len: usize,
    address: u64,
    out: *mut *mut FragmentView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let lifter = unsafe { lifter.as_ref() }.ok_or_else(|| invalid("null lifter"))?;
        // SAFETY: guaranteed by the caller.
        let bytes = unsafe { self::bytes(bytes, len) }?;
        let lifted = lifter.0.lift_instruction(bytes, address)?;
        let view = Box::new(FragmentView::from_instruction(lifted));
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(view) };
        Ok(())
    })
}

/// Free a fragment returned by `archsem_lift_instruction`. Fragments borrowed
/// from a function must not be freed.
///
/// # Safety
///
/// `fragment` must be null or an owned fragment that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_free(fragment: *mut FragmentView) {
    if !fragment.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(fragment) });
    }
}

/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_get_info(
    fragment: *const FragmentView,
) -> *const abi::FragmentInfo {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }.map_or(ptr::null(), |fragment| fragment.info())
}

/// The fixed-width native FP operation of the source instruction, if present.
///
/// # Safety
///
/// `fragment` must be null or live. The returned pointer is borrowed from it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_aarch64_native_fp(
    fragment: *const FragmentView,
) -> *const abi::Aarch64NativeFp {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }
        .and_then(|f| f.native_fp.as_ref())
        .map_or(ptr::null(), ptr::from_ref)
}

/// The fragment's nodes in program order.
///
/// # Safety
///
/// `fragment` must be null or live; `count` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_nodes(
    fragment: *const FragmentView,
    count: *mut usize,
) -> *const abi::Node {
    // SAFETY: guaranteed by the caller.
    let nodes = unsafe { fragment.as_ref() }.map_or(&[][..], FragmentView::nodes);
    write_count(count, nodes.len());
    if nodes.is_empty() {
        ptr::null()
    } else {
        nodes.as_ptr()
    }
}

/// Bit width of every value, indexed by value id.
///
/// # Safety
///
/// `fragment` must be null or live; `count` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_value_bits(
    fragment: *const FragmentView,
    count: *mut usize,
) -> *const u16 {
    // SAFETY: guaranteed by the caller.
    let bits = unsafe { fragment.as_ref() }.map_or(&[][..], FragmentView::value_bits);
    write_count(count, bits.len());
    if bits.is_empty() {
        ptr::null()
    } else {
        bits.as_ptr()
    }
}

/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_control(
    fragment: *const FragmentView,
) -> *const abi::Control {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }.map_or(ptr::null(), |fragment| fragment.control())
}

/// A human-readable listing of the fragment. Computed on first use and cached.
///
/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_text(fragment: *const FragmentView) -> *const c_char {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }.map_or(ptr::null(), FragmentView::text)
}

/// The semantic program the instruction's semantic-table row runs, rendered
/// as text (empty for native handlers, opaque rows, and decoder-lowered
/// branches). Computed on first use and cached.
///
/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_semantics(
    fragment: *const FragmentView,
) -> *const c_char {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }.map_or(ptr::null(), FragmentView::semantics)
}

/// The fragment replayed into archsem's checked action record, as JSON.
/// Computed on first use and cached; the string is owned by the fragment.
///
/// # Safety
///
/// `fragment` must be live, `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_json(
    fragment: *const FragmentView,
    out: *mut *const c_char,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null() };
        // SAFETY: guaranteed by the caller.
        let fragment = unsafe { fragment.as_ref() }.ok_or_else(|| invalid("null fragment"))?;
        let json = fragment
            .json()
            .map_err(|message| Failure::new(abi::STATUS_LIFT_FAILED, message))?;
        // SAFETY: as above.
        unsafe { *out = json };
        Ok(())
    })
}

// ─── functions ───────────────────────────────────────────────────────────

/// Discover and lift every instruction reachable from `entry` inside the image
/// `[base, base + len)`. Edges leaving the image are reported as direct
/// targets rather than followed.
///
/// On a discovery failure the status describes it; with
/// `ARCHSEM_FUNCTION_KEEP_PARTIAL`, `*out` additionally receives the
/// diagnostic snapshot of what was lifted, which reports itself incomplete.
///
/// # Safety
///
/// `lifter` must be live, `image` must point at `len` readable bytes, `out`
/// must be writable, and `error` must be null or writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn archsem_lift_function(
    lifter: *const LifterHandle,
    image: *const u8,
    len: usize,
    base: u64,
    entry: u64,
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
        // SAFETY: guaranteed by the caller.
        let lifter = unsafe { lifter.as_ref() }.ok_or_else(|| invalid("null lifter"))?;
        // SAFETY: guaranteed by the caller.
        let image = unsafe { bytes(image, len) }?;
        if flags & !abi::FUNCTION_KNOWN_FLAGS != 0 {
            return Err(invalid("unknown function flags"));
        }
        let record = abi::DiscoveryOptions {
            struct_size: std::mem::size_of::<abi::DiscoveryOptions>() as u32,
            flags,
            additional_entries: ptr::null(),
            additional_entry_count: 0,
            scope_start: 0,
            scope_end: 0,
            max_instructions: 0,
            max_blocks: 0,
            max_total_bytes: 0,
            max_switch_cases: 0,
            optimize: ptr::null(),
            extra_scopes: ptr::null(),
            extra_scope_count: 0,
        };
        let slice = slice_image(image, base)?;
        let config = discovery_config(lifter, &record, Some(slice.range.clone()), image.len())?;
        discover(lifter, &slice, entry, &config, flags, None, out)
    })
}

fn slice_image(bytes: &[u8], base: u64) -> Result<lift::SliceImage<'_>, Failure> {
    let end = base
        .checked_add(bytes.len() as u64)
        .ok_or_else(|| invalid("image wraps the address space"))?;
    Ok(lift::SliceImage {
        range: base..end,
        bytes,
    })
}

fn limit(value: u64, default: usize) -> usize {
    if value == 0 {
        default
    } else {
        usize::try_from(value).unwrap_or(usize::MAX)
    }
}

fn discovery_config(
    lifter: &LifterHandle,
    options: &abi::DiscoveryOptions,
    default_scope: Option<std::ops::Range<u64>>,
    default_bytes: usize,
) -> Result<architectura::ir::CfgLiftConfig, Failure> {
    let defaults = architectura::ir::CfgLiftConfig::default();
    let scope = match (options.scope_start, options.scope_end) {
        (0, 0) => default_scope,
        (start, end) if start < end => Some(start..end),
        _ => return Err(invalid("discovery scope is empty or reversed")),
    };
    // SAFETY: the caller of the entry point vouched for the array.
    let additional = unsafe {
        array(
            options.additional_entries,
            options.additional_entry_count,
            "additional entry array",
        )
    }?;
    // SAFETY: the caller of the entry point vouched for the array.
    let extra = unsafe {
        array(
            options.extra_scopes,
            options.extra_scope_count.saturating_mul(2),
            "extra scope array",
        )
    }?;
    let mut extra_ranges = Vec::with_capacity(extra.len() / 2);
    for pair in extra.as_chunks::<2>().0 {
        if pair[0] >= pair[1] {
            return Err(invalid("extra discovery scope is empty or reversed"));
        }
        extra_ranges.push(pair[0]..pair[1]);
    }
    Ok(architectura::ir::CfgLiftConfig {
        address_range: scope,
        extra_ranges,
        additional_entries: additional.to_vec(),
        max_instructions: limit(options.max_instructions, defaults.max_instructions),
        max_blocks: limit(options.max_blocks, defaults.max_blocks),
        max_total_bytes: limit(options.max_total_bytes, default_bytes),
        max_switch_cases: limit(options.max_switch_cases, defaults.max_switch_cases),
        segmentation_model: lifter.0.segmentation_model(),
        ..defaults
    })
}

fn discover(
    lifter: &LifterHandle,
    image: &dyn architectura_core::ImageReader,
    entry: u64,
    config: &architectura::ir::CfgLiftConfig,
    flags: u32,
    optimize: Option<&optimize::OptimizeSettings>,
    out: *mut *mut FunctionView,
) -> Result<(), Failure> {
    let keep_partial = flags & abi::FUNCTION_KEEP_PARTIAL != 0;
    let canonicalize = flags & abi::FUNCTION_CANONICALIZE_CFG != 0;
    match lifter
        .0
        .lift_function(image, entry, config, keep_partial, optimize, canonicalize)
    {
        Ok(function) => {
            // SAFETY: the entry point checked `out` and it is writable.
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

/// Discover and lift a CFG with full control over the image and discovery.
///
/// `image` is either a byte buffer (`read` null) or a reader callback. The
/// default scope is the buffer's range for a buffer image and unbounded for a
/// callback image (calls are never followed either way). `options` may be
/// null for defaults.
///
/// # Safety
///
/// `lifter` must be live; `image` must be a valid record whose buffer (or
/// callback and context) stays usable for the duration of the call; the
/// callback must not unwind; `options` must be null or valid; `out` must be
/// writable; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_discover_function(
    lifter: *const LifterHandle,
    image: *const abi::Image,
    entry: u64,
    options: *const abi::DiscoveryOptions,
    out: *mut *mut FunctionView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let lifter = unsafe { lifter.as_ref() }.ok_or_else(|| invalid("null lifter"))?;
        // SAFETY: guaranteed by the caller.
        let image =
            unsafe { sized(image, "archsem_image") }?.ok_or_else(|| invalid("null image"))?;
        // SAFETY: guaranteed by the caller.
        let options = unsafe {
            versioned(
                options,
                abi::DiscoveryOptions::V1_SIZE,
                "archsem_discovery_options",
            )
        }?
        .unwrap_or(abi::DiscoveryOptions {
            struct_size: std::mem::size_of::<abi::DiscoveryOptions>() as u32,
            flags: 0,
            additional_entries: ptr::null(),
            additional_entry_count: 0,
            scope_start: 0,
            scope_end: 0,
            max_instructions: 0,
            max_blocks: 0,
            max_total_bytes: 0,
            max_switch_cases: 0,
            optimize: ptr::null(),
            extra_scopes: ptr::null(),
            extra_scope_count: 0,
        });
        if options.flags & !abi::FUNCTION_KNOWN_FLAGS != 0 {
            return Err(invalid("unknown function flags"));
        }
        // SAFETY: guaranteed by the caller.
        let optimize = unsafe { optimize_settings(options.optimize, Some(lifter.0.platform())) }?;
        match image.read {
            None => {
                // SAFETY: guaranteed by the caller.
                let bytes = unsafe { bytes(image.bytes, image.len) }?;
                let slice = slice_image(bytes, image.base)?;
                let config =
                    discovery_config(lifter, &options, Some(slice.range.clone()), bytes.len())?;
                discover(
                    lifter,
                    &slice,
                    entry,
                    &config,
                    options.flags,
                    optimize.as_ref(),
                    out,
                )
            }
            Some(read) => {
                let reader = lift::CallbackImage {
                    read,
                    context: image.context,
                };
                let default_bytes = architectura::ir::CfgLiftConfig::default().max_total_bytes;
                let config = discovery_config(lifter, &options, None, default_bytes)?;
                discover(
                    lifter,
                    &reader,
                    entry,
                    &config,
                    options.flags,
                    optimize.as_ref(),
                    out,
                )
            }
        }
    })
}

/// # Safety
///
/// `function` must be null or a function that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_free(function: *mut FunctionView) {
    if !function.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(function) });
    }
}

/// Non-zero when discovery completed and the CFG is closed.
///
/// # Safety
///
/// `function` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_is_complete(function: *const FunctionView) -> c_int {
    // SAFETY: guaranteed by the caller.
    unsafe { function.as_ref() }.map_or(0, |function| c_int::from(function.complete()))
}

/// The id of the entry block.
///
/// # Safety
///
/// `function` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_entry_block(function: *const FunctionView) -> u32 {
    // SAFETY: guaranteed by the caller.
    unsafe { function.as_ref() }.map_or(u32::MAX, FunctionView::entry)
}

/// Every block, ordered by ascending id.
///
/// # Safety
///
/// `function` must be null or live; `count` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_blocks(
    function: *const FunctionView,
    count: *mut usize,
) -> *const abi::Block {
    // SAFETY: guaranteed by the caller.
    let blocks = unsafe { function.as_ref() }.map_or(&[][..], FunctionView::blocks);
    write_count(count, blocks.len());
    if blocks.is_empty() {
        ptr::null()
    } else {
        blocks.as_ptr()
    }
}

/// The block with `id`, or null.
///
/// # Safety
///
/// `function` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_find_block(
    function: *const FunctionView,
    id: u32,
) -> *const abi::Block {
    // SAFETY: guaranteed by the caller.
    let blocks = unsafe { function.as_ref() }.map_or(&[][..], FunctionView::blocks);
    blocks
        .binary_search_by_key(&id, |block| block.id)
        .map_or(ptr::null(), |index| &blocks[index])
}

// ─── optimization ────────────────────────────────────────────────────────

/// Optimize a copy of a complete function with `options` (null for the
/// defaults `ARCHSEM_LIFTER_OPTIMIZE` selects). The input is not changed and
/// need not have been optimized before.
///
/// # Safety
///
/// `function` must be live; `options` must be null or a valid record; `out`
/// must be writable; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_optimize(
    function: *const FunctionView,
    options: *const abi::OptimizeOptions,
    out: *mut *mut FunctionView,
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
        let (source, manifest) = (&function.source.0, function.source.1);
        // SAFETY: guaranteed by the caller.
        let settings =
            unsafe { optimize_settings(options, platform::Platform::of_manifest(manifest)) }?
                .unwrap_or_default();
        if !function.complete() {
            return Err(Failure::new(
                abi::STATUS_INCOMPLETE,
                "an incomplete function cannot be optimized",
            ));
        }
        let mut optimized = source.clone();
        settings.optimize_function(manifest, &mut optimized)?;
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(Box::new(function.rebuild(optimized))) };
        Ok(())
    })
}

/// Run the instruction-local passes of `options` (null for the defaults) over
/// a copy of `fragment`, which may be owned or borrowed from a function. The
/// result is owned: free it with `archsem_fragment_free`.
///
/// # Safety
///
/// `fragment` must be live; `options` must be null or a valid record; `out`
/// must be writable; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_optimize(
    fragment: *const FragmentView,
    options: *const abi::OptimizeOptions,
    out: *mut *mut FragmentView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let fragment = unsafe { fragment.as_ref() }.ok_or_else(|| invalid("null fragment"))?;
        // SAFETY: guaranteed by the caller.
        let settings =
            unsafe { optimize_settings(options, fragment.platform) }?.unwrap_or_default();
        let mut optimized = fragment.fragment().clone();
        settings.optimize_fragment(&mut optimized)?;
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(Box::new(fragment.rebuild(optimized))) };
        Ok(())
    })
}

// ─── register files ──────────────────────────────────────────────────────

/// Every register view of `arch` (null and 0 for an unknown arch). Static
/// storage.
///
/// # Safety
///
/// `count` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_arch_registers(
    arch: u32,
    count: *mut usize,
) -> *const abi::RegisterInfo {
    let entries = registers::table(arch).map_or(&[][..], registers::RegisterTable::entries);
    write_count(count, entries.len());
    if entries.is_empty() {
        ptr::null()
    } else {
        entries.as_ptr()
    }
}

/// The entry for exactly `reg` (identity and width), or null.
///
/// # Safety
///
/// `reg` must be null or a readable record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_arch_find_register(
    arch: u32,
    reg: *const abi::Register,
) -> *const abi::RegisterInfo {
    // SAFETY: guaranteed by the caller.
    let Some(reg) = (unsafe { reg.as_ref() }) else {
        return ptr::null();
    };
    registers::pointer(registers::table(arch).and_then(|table| table.find(reg)))
}

/// The storage parent of `reg`, any view or slice of an `arch` register, or
/// null for storage outside the architecture's register file.
///
/// # Safety
///
/// `reg` must be null or a readable record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_arch_register_parent(
    arch: u32,
    reg: *const abi::Register,
) -> *const abi::RegisterInfo {
    // SAFETY: guaranteed by the caller.
    let Some(reg) = (unsafe { reg.as_ref() }) else {
        return ptr::null();
    };
    registers::pointer(registers::table(arch).and_then(|table| table.parent(reg)))
}

/// The entry a conventional name ("rax", "ah", "zf", "xmm0", "x0", "n")
/// names, or null.
///
/// # Safety
///
/// `name` must be null or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_arch_find_register_by_name(
    arch: u32,
    name: *const c_char,
) -> *const abi::RegisterInfo {
    if name.is_null() {
        return ptr::null();
    }
    // SAFETY: guaranteed by the caller.
    let Ok(name) = unsafe { std::ffi::CStr::from_ptr(name) }.to_str() else {
        return ptr::null();
    };
    registers::pointer(registers::table(arch).and_then(|table| table.by_name(name)))
}

// ─── typed node details ──────────────────────────────────────────────────

/// The floating-point operation node `node` performs (an `FP_BINOP`, or an
/// `INTRINSIC` named `fp.*`, `sint.to_fp`, or `uint.to_fp`), or null.
///
/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_node_fp(
    fragment: *const FragmentView,
    node: usize,
) -> *const abi::FpInfo {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }
        .and_then(|fragment| fragment.details().fp(node))
        .map_or(ptr::null(), |info| info as *const _)
}

/// The structured descriptor of an `INTRINSIC` node, or null.
///
/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_node_intrinsic(
    fragment: *const FragmentView,
    node: usize,
) -> *const abi::IntrinsicInfo {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }
        .and_then(|fragment| fragment.records().intrinsic(node))
        .map_or(ptr::null(), |record| record as *const _)
}

/// The typed access contract of a memory node (loads, stores, atomics,
/// exclusives), or null.
///
/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_node_memory(
    fragment: *const FragmentView,
    node: usize,
) -> *const abi::MemoryAccess {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }
        .and_then(|fragment| fragment.records().memory(node))
        .map_or(ptr::null(), |record| record as *const _)
}

/// The specification of a `CHOICE` node, or null.
///
/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_node_choice(
    fragment: *const FragmentView,
    node: usize,
) -> *const abi::ChoiceInfo {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }
        .and_then(|fragment| fragment.records().choice(node))
        .map_or(ptr::null(), |record| record as *const _)
}

/// The request of a `FENCE` node, or null.
///
/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_node_fence(
    fragment: *const FragmentView,
    node: usize,
) -> *const abi::FenceInfo {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }
        .and_then(|fragment| fragment.records().fence(node))
        .map_or(ptr::null(), |record| record as *const _)
}

/// The fault a `FAULT` or `TRAP_IF` node raises, or null.
///
/// # Safety
///
/// `fragment` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_node_fault(
    fragment: *const FragmentView,
    node: usize,
) -> *const abi::FaultInfo {
    // SAFETY: guaranteed by the caller.
    unsafe { fragment.as_ref() }
        .and_then(|fragment| fragment.records().fault(node))
        .map_or(ptr::null(), |record| record as *const _)
}
