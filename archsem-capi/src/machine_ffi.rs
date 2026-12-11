//! Exported functions for concrete execution (`archsem_machine_*`).

use std::ffi::{c_char, CStr, CString};
use std::ptr;

use architectura_core::{RegisterDesc, RegisterId, RegisterRole, RegisterWritePolicy};

use crate::abi;
use crate::lift::Failure;
use crate::machine::{Exit, Machine};
use crate::platform::Platform;
use crate::view::{register, Strings};
use crate::{
    bytes, guarded, invalid, write_count, Error, FragmentView, FunctionView, LifterHandle,
};

/// Opaque machine handle: the machine plus the flat records describing its
/// most recent execution.
pub struct MachineHandle {
    machine: Machine,
    detail: CString,
    register_writes: Vec<abi::RegisterWrite>,
    memory_writes: Vec<abi::MemoryWrite>,
    fault_value: Option<architectura::reference::BitVector>,
    strings: Strings,
}

impl MachineHandle {
    fn new(machine: Machine) -> Self {
        Self {
            machine,
            detail: CString::default(),
            register_writes: Vec::new(),
            memory_writes: Vec::new(),
            fault_value: None,
            strings: Strings::default(),
        }
    }

    /// Rebuild the flat effect records after an execution.
    fn publish(&mut self, exit: &Exit, instructions: u64, out: &mut abi::ExecutionResult) {
        let namer = self.machine.platform().namer();
        self.register_writes = self
            .machine
            .register_writes
            .iter()
            .map(|write| abi::RegisterWrite {
                reg: register(namer, write.register, &mut self.strings),
                value: write.value.as_ptr(),
                limb_count: write.value.len() as u32,
                reserved: 0,
            })
            .collect();
        self.memory_writes = self
            .machine
            .memory_writes
            .iter()
            .map(|write| abi::MemoryWrite {
                address: write.address,
                bytes: write.bytes.as_ptr(),
                size: write.bytes.len() as u32,
                vendor_space: write.vendor,
                space: write.space,
                reserved: 0,
            })
            .collect();
        let pc = self.machine.pc();
        let mut block = u32::MAX;
        let mut error_code = None;
        self.fault_value = None;
        let (kind, address, detail) = match exit {
            Exit::Next { address } => (abi::EXIT_NEXT, Some(*address), String::new()),
            Exit::Fault {
                name,
                error_code: code,
                value,
            } => {
                error_code = *code;
                self.fault_value.clone_from(value);
                (abi::EXIT_FAULT, Some(pc), name.clone())
            }
            Exit::Stop { reason } => (abi::EXIT_STOP, Some(pc), reason.clone()),
            Exit::Unmapped { address } => (
                abi::EXIT_UNMAPPED,
                Some(*address),
                format!("byte at {address:#x} is not mapped"),
            ),
            Exit::Boundary { reason } => (abi::EXIT_BOUNDARY, Some(pc), reason.clone()),
            Exit::Requirement { reason } => (abi::EXIT_REQUIREMENT, Some(pc), reason.clone()),
            Exit::Budget => (abi::EXIT_BUDGET, Some(pc), String::new()),
            Exit::Return { address } => (
                abi::EXIT_RETURN,
                *address,
                if address.is_some() {
                    String::new()
                } else {
                    "return target unknown".into()
                },
            ),
            Exit::Call { target, resume } => {
                block = resume.unwrap_or(u32::MAX);
                (abi::EXIT_CALL, *target, String::new())
            }
        };
        self.detail = CString::new(detail.replace('\0', "\u{FFFD}")).expect("NULs were replaced");
        *out = abi::ExecutionResult {
            exit: kind,
            control: self.machine.last_control,
            address: address.unwrap_or(0),
            instructions,
            detail: self.detail.as_ptr(),
            block,
            has_address: u8::from(address.is_some()),
            has_error_code: u8::from(error_code.is_some()),
            reserved: [0; 2],
            error_code: error_code.unwrap_or(0),
        };
    }
}

/// # Safety
///
/// `handle` must be null or live.
unsafe fn machine<'a>(handle: *mut MachineHandle) -> Result<&'a mut MachineHandle, Failure> {
    // SAFETY: guaranteed by the caller.
    unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))
}

fn named(machine: &Machine, name: *const c_char) -> Result<RegisterDesc, Failure> {
    if name.is_null() {
        return Err(invalid("null register name"));
    }
    // SAFETY: the entry point's caller passed a NUL-terminated string.
    let name = unsafe { CStr::from_ptr(name) }
        .to_str()
        .map_err(|_| invalid("register name is not UTF-8"))?;
    machine
        .platform()
        .register_by_name(name)
        .map_err(|message| invalid(&message))
}

fn by_id(reg: *const abi::Register) -> Result<RegisterDesc, Failure> {
    // SAFETY: the entry point's caller passed a readable record or null.
    let reg = unsafe { reg.as_ref() }.ok_or_else(|| invalid("null register"))?;
    register_from_record(reg)
}

/// The structural identity of a caller's register record (its name is not
/// consulted).
pub(crate) fn register_from_record(reg: &abi::Register) -> Result<RegisterDesc, Failure> {
    let role = match reg.role {
        abi::REGISTER_ROLE_PHYSICAL => RegisterRole::Physical,
        abi::REGISTER_ROLE_FLAG => RegisterRole::Flag,
        abi::REGISTER_ROLE_SYSTEM => RegisterRole::System,
        abi::REGISTER_ROLE_PROGRAM_COUNTER => RegisterRole::ProgramCounter,
        _ => return Err(invalid("unknown register role")),
    };
    if reg.bits == 0 {
        return Err(invalid("register width is zero"));
    }
    Ok(RegisterDesc::new(
        RegisterId {
            cid: reg.cid,
            arch: reg.bank,
            offset: reg.offset,
            role,
        },
        reg.bits,
    ))
}

fn set(machine: &mut Machine, reg: RegisterDesc, limbs: &[u64]) -> Result<(), Failure> {
    let needed = usize::from(reg.bits).div_ceil(64);
    if limbs.len() > needed && limbs[needed..].iter().any(|&limb| limb != 0) {
        return Err(invalid(&format!(
            "value does not fit the {}-bit register",
            reg.bits
        )));
    }
    let mut value = limbs.to_vec();
    value.resize(needed, 0);
    if !reg.bits.is_multiple_of(64) && value[needed - 1] >> (reg.bits % 64) != 0 {
        return Err(invalid(&format!(
            "value does not fit the {}-bit register",
            reg.bits
        )));
    }
    // An architectural write: `al` merges into `rax`, `eax` zero-extends
    // into it, AArch64 `s0` zeroes the rest of `v0`.
    machine
        .write_register(reg, &value, RegisterWritePolicy::Default)
        .map(|_| ())
        .map_err(|message| invalid(&message))
}

fn get(
    machine: &Machine,
    reg: RegisterDesc,
    out: *mut u64,
    capacity: usize,
    bits: *mut u16,
) -> Result<(), Failure> {
    if !bits.is_null() {
        // SAFETY: the entry point's caller passed a writable pointer.
        unsafe { *bits = reg.bits };
    }
    let value = machine
        .read_register(reg)
        .map_err(|message| Failure::new(abi::STATUS_INVALID_ARGUMENT, message))?;
    if capacity < value.len() {
        return Err(invalid(&format!(
            "the {}-bit register needs {} limbs",
            reg.bits,
            value.len()
        )));
    }
    if out.is_null() {
        return Err(invalid("null output buffer"));
    }
    // SAFETY: `out` holds at least `capacity >= value.len()` limbs.
    unsafe { ptr::copy_nonoverlapping(value.as_ptr(), out, value.len()) };
    Ok(())
}

fn out_result<'a>(out: *mut abi::ExecutionResult) -> Result<&'a mut abi::ExecutionResult, Failure> {
    // SAFETY: the entry point's caller passed a writable record or null.
    unsafe { out.as_mut() }.ok_or_else(|| invalid("null result"))
}

/// Create a machine: an empty register file and memory for `arch`.
///
/// # Safety
///
/// `out` must be writable; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_new(
    arch: u32,
    flags: u32,
    out: *mut *mut MachineHandle,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        let machine = Machine::new(arch, flags)?;
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(Box::new(MachineHandle::new(machine))) };
        Ok(())
    })
}

/// An independent copy of the machine's state (a snapshot), or null.
///
/// # Safety
///
/// `handle` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_clone(handle: *const MachineHandle) -> *mut MachineHandle {
    // SAFETY: guaranteed by the caller.
    match unsafe { handle.as_ref() } {
        Some(handle) => Box::into_raw(Box::new(MachineHandle::new(handle.machine.clone()))),
        None => ptr::null_mut(),
    }
}

/// # Safety
///
/// `handle` must be null or a machine that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_free(handle: *mut MachineHandle) {
    if !handle.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// # Safety
///
/// `handle` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_pc(handle: *const MachineHandle) -> u64 {
    // SAFETY: guaranteed by the caller.
    unsafe { handle.as_ref() }.map_or(0, |handle| handle.machine.pc())
}

/// # Safety
///
/// `handle` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_pc(handle: *mut MachineHandle, pc: u64) {
    // SAFETY: guaranteed by the caller.
    if let Some(handle) = unsafe { handle.as_mut() } {
        handle.machine.set_pc(pc);
    }
}

/// Set a register by name ("rax", "eax", "ah", "zf", "xmm0", "x0", "w0",
/// "q1", "n", ...). `limbs` is little-endian 64-bit limbs; fewer limbs than
/// the width are zero-extended. The write behaves like an instruction's:
/// `al` merges into `rax` (which must then be initialized), `eax`
/// zero-extends into `rax`, and AArch64 `s0` zeroes the rest of `v0`.
///
/// # Safety
///
/// `handle` must be live, `name` NUL-terminated, `limbs` readable for
/// `limb_count` elements, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_register(
    handle: *mut MachineHandle,
    name: *const c_char,
    limbs: *const u64,
    limb_count: usize,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { machine(handle) }?;
        let reg = named(&handle.machine, name)?;
        // SAFETY: guaranteed by the caller.
        let limbs = unsafe { crate::array(limbs, limb_count, "limb array") }?;
        set(&mut handle.machine, reg, limbs)
    })
}

/// Read a register by name into `out` (`capacity` limbs). `*bits` receives
/// the register's width even when the read fails.
///
/// # Safety
///
/// `handle` must be live, `name` NUL-terminated, `out` writable for
/// `capacity` limbs, `bits` null or writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_get_register(
    handle: *const MachineHandle,
    name: *const c_char,
    out: *mut u64,
    capacity: usize,
    bits: *mut u16,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { handle.as_ref() }.ok_or_else(|| invalid("null machine"))?;
        let reg = named(&handle.machine, name)?;
        get(&handle.machine, reg, out, capacity, bits)
    })
}

/// Set a register by its structural identity, e.g. `archsem_node.reg`.
///
/// # Safety
///
/// As `archsem_machine_set_register`, with `reg` a readable record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_register_by_id(
    handle: *mut MachineHandle,
    reg: *const abi::Register,
    limbs: *const u64,
    limb_count: usize,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { machine(handle) }?;
        let reg = by_id(reg)?;
        // SAFETY: guaranteed by the caller.
        let limbs = unsafe { crate::array(limbs, limb_count, "limb array") }?;
        set(&mut handle.machine, reg, limbs)
    })
}

/// Read a register by its structural identity.
///
/// # Safety
///
/// As `archsem_machine_get_register`, with `reg` a readable record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_get_register_by_id(
    handle: *const MachineHandle,
    reg: *const abi::Register,
    out: *mut u64,
    capacity: usize,
    bits: *mut u16,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { handle.as_ref() }.ok_or_else(|| invalid("null machine"))?;
        let reg = by_id(reg)?;
        get(&handle.machine, reg, out, capacity, bits)
    })
}

/// Map and write `len` bytes of data memory at `address`.
///
/// # Safety
///
/// `handle` must be live and `bytes` readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_write_memory(
    handle: *mut MachineHandle,
    address: u64,
    data: *const u8,
    len: usize,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { machine(handle) }?;
        // SAFETY: guaranteed by the caller.
        let data = unsafe { bytes(data, len) }?;
        handle
            .machine
            .write_memory((abi::ADDRESS_SPACE_DATA, 0), address, data);
        Ok(())
    })
}

/// Copy data memory at `address` into `out`; returns how many leading bytes
/// were mapped (and copied).
///
/// # Safety
///
/// `handle` must be null or live, and `out` writable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_read_memory(
    handle: *const MachineHandle,
    address: u64,
    out: *mut u8,
    len: usize,
) -> usize {
    // SAFETY: guaranteed by the caller.
    let Some(handle) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    if out.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: guaranteed by the caller.
    let out = unsafe { std::slice::from_raw_parts_mut(out, len) };
    handle
        .machine
        .read_memory((abi::ADDRESS_SPACE_DATA, 0), address, out)
}

/// Unmap `len` bytes of data memory at `address`.
///
/// # Safety
///
/// `handle` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_unmap(handle: *mut MachineHandle, address: u64, len: u64) {
    // SAFETY: guaranteed by the caller.
    if let Some(handle) = unsafe { handle.as_mut() } {
        handle.machine.unmap(address, len);
    }
}

/// Execute one already-lifted fragment against the machine. The fragment's
/// address and length (when known) supply the fallthrough address; on
/// `ARCHSEM_EXIT_NEXT` the program counter moves to the successor.
///
/// # Safety
///
/// `handle` and `fragment` must be live, `out` writable, and `error` null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_execute(
    handle: *mut MachineHandle,
    fragment: *const FragmentView,
    out: *mut abi::ExecutionResult,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { machine(handle) }?;
        // SAFETY: guaranteed by the caller.
        let fragment = unsafe { fragment.as_ref() }.ok_or_else(|| invalid("null fragment"))?;
        let out = out_result(out)?;
        let info = fragment.info();
        let next = (info.has_address != 0 && info.length != 0)
            .then(|| info.address.wrapping_add(u64::from(info.length)));
        handle.machine.clear_effects();
        let exit = handle.machine.execute_fragment(fragment.fragment(), next);
        let completed = u64::from(matches!(exit, Exit::Next { .. }));
        handle.publish(&exit, completed, out);
        Ok(())
    })
}

/// Fetch the instruction at the program counter from machine memory, lift it
/// with `lifter`, and execute it (a `REP` instruction runs to completion).
/// A completed instruction reports `ARCHSEM_EXIT_NEXT`.
///
/// # Safety
///
/// `handle` and `lifter` must be live, `out` writable, and `error` null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_step(
    handle: *mut MachineHandle,
    lifter: *const LifterHandle,
    out: *mut abi::ExecutionResult,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: forwarded from the caller.
        unsafe { run(handle, lifter, 1, &[], out, false) }
    })
}

/// Step until an exit other than NEXT, the program counter reaches one of
/// `breakpoints` (BREAKPOINT, checked after each instruction), or
/// `max_instructions` complete (BUDGET). Effects accumulate over the run.
///
/// # Safety
///
/// `handle` and `lifter` must be live, `breakpoints` readable for
/// `breakpoint_count` elements, `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_run(
    handle: *mut MachineHandle,
    lifter: *const LifterHandle,
    max_instructions: u64,
    breakpoints: *const u64,
    breakpoint_count: usize,
    out: *mut abi::ExecutionResult,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let breakpoints = unsafe { crate::array(breakpoints, breakpoint_count, "breakpoints") }?;
        // SAFETY: forwarded from the caller.
        unsafe { run(handle, lifter, max_instructions, breakpoints, out, true) }
    })
}

/// # Safety
///
/// As `archsem_machine_run`.
unsafe fn run(
    handle: *mut MachineHandle,
    lifter: *const LifterHandle,
    max_instructions: u64,
    breakpoints: &[u64],
    out: *mut abi::ExecutionResult,
    report_budget: bool,
) -> Result<(), Failure> {
    // SAFETY: guaranteed by the caller.
    let handle = unsafe { machine(handle) }?;
    // SAFETY: guaranteed by the caller.
    let lifter = unsafe { lifter.as_ref() }.ok_or_else(|| invalid("null lifter"))?;
    let out = out_result(out)?;
    if !handle.machine.compatible(&lifter.0) {
        return Err(invalid("the lifter and machine architectures differ"));
    }
    handle.machine.clear_effects();
    let mut completed = 0u64;
    let mut breakpoint = false;
    let exit = loop {
        if completed == max_instructions {
            break if report_budget {
                Exit::Budget
            } else {
                Exit::Next {
                    address: handle.machine.pc(),
                }
            };
        }
        match handle.machine.step(&lifter.0) {
            Exit::Next { address } => {
                completed += 1;
                if breakpoints.contains(&address) {
                    breakpoint = true;
                    break Exit::Next { address };
                }
            }
            other => break other,
        }
    };
    handle.publish(&exit, completed, out);
    if breakpoint {
        out.exit = abi::EXIT_BREAKPOINT;
    }
    Ok(())
}

/// Register writes committed by the most recent execute/step/run, in order.
///
/// # Safety
///
/// `handle` must be null or live; `count` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_register_writes(
    handle: *const MachineHandle,
    count: *mut usize,
) -> *const abi::RegisterWrite {
    // SAFETY: guaranteed by the caller.
    let writes = unsafe { handle.as_ref() }.map_or(&[][..], |handle| &handle.register_writes[..]);
    write_count(count, writes.len());
    if writes.is_empty() {
        ptr::null()
    } else {
        writes.as_ptr()
    }
}

/// Memory stores committed by the most recent execute/step/run, in order.
///
/// # Safety
///
/// `handle` must be null or live; `count` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_memory_writes(
    handle: *const MachineHandle,
    count: *mut usize,
) -> *const abi::MemoryWrite {
    // SAFETY: guaranteed by the caller.
    let writes = unsafe { handle.as_ref() }.map_or(&[][..], |handle| &handle.memory_writes[..]);
    write_count(count, writes.len());
    if writes.is_empty() {
        ptr::null()
    } else {
        writes.as_ptr()
    }
}

/// Value carried by the most recently published fault, if any. The returned
/// limbs are owned by the machine until the next published execution or free.
/// Missing values (including a null machine) return null and zero both counts.
/// # Safety
/// `handle` must be null or live; output pointers must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_fault_value(
    handle: *const MachineHandle,
    bits: *mut u16,
    limb_count: *mut u32,
) -> *const u64 {
    let value = unsafe { handle.as_ref() }.and_then(|handle| handle.fault_value.as_ref());
    unsafe {
        if let Some(bits) = bits.as_mut() {
            *bits = value.map_or(0, |value| value.bits());
        }
        if let Some(count) = limb_count.as_mut() {
            *count = value.map_or(0, |value| value.limbs().len() as u32);
        }
    }
    value.map_or(ptr::null(), |value| value.limbs().as_ptr())
}

/// Install (or, with a null `handler`, remove) the floating-point handler.
/// Without one, floating-point instructions stop at `ARCHSEM_EXIT_BOUNDARY`.
/// A clone inherits the handler.
///
/// # Safety
///
/// `handle` must be null or live; `handler` must be callable with `context`
/// for as long as it is installed, and must not unwind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_fp_handler(
    handle: *mut MachineHandle,
    handler: Option<abi::FpFn>,
    context: *mut std::ffi::c_void,
) {
    // SAFETY: guaranteed by the caller.
    if let Some(handle) = unsafe { handle.as_mut() } {
        handle.machine.fp = handler.map(|function| crate::machine::Handler { function, context });
    }
}

/// Install (or remove) the handler for opaque operations (`CPUID`,
/// `RDTSC`, system instructions, ...). Without one they stop at
/// `ARCHSEM_EXIT_BOUNDARY`. A clone inherits the handler.
///
/// # Safety
///
/// As `archsem_machine_set_fp_handler`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_opaque_handler(
    handle: *mut MachineHandle,
    handler: Option<abi::OpaqueFn>,
    context: *mut std::ffi::c_void,
) {
    // SAFETY: guaranteed by the caller.
    if let Some(handle) = unsafe { handle.as_mut() } {
        handle.machine.opaque =
            handler.map(|function| crate::machine::Handler { function, context });
    }
}

/// Install a guest service that returns explicit mutations and architectural
/// exits. It takes priority over both the legacy opaque handler and built-ins.
/// A zero return declines execution without changing machine state. Mutation
/// limits are preflighted by the reference executor before the callback runs.
/// # Safety
/// As `archsem_machine_set_opaque_handler`. Report buffers must stay readable
/// through the enclosing machine call. The callback must not reenter a machine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_guest_service_handler(
    handle: *mut MachineHandle,
    handler: Option<abi::GuestServiceFn>,
    context: *mut std::ffi::c_void,
    max_mutations: u32,
) {
    if let Some(handle) = unsafe { handle.as_mut() } {
        handle.machine.guest_service = handler.map(|function| {
            crate::machine::GuestServiceHandler::V1(crate::machine::Handler { function, context })
        });
        handle.machine.guest_service_bound = max_mutations as usize;
    }
}

/// Install or remove one exact identity/revision service. A named service
/// overrides the global handler for that identity; other built-ins stay active.
/// # Safety
/// `name` must be NUL-terminated and readable for this call. Other safety
/// requirements match `archsem_machine_set_guest_service_handler`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_named_guest_service_handler(
    handle: *mut MachineHandle,
    name: *const c_char,
    revision: u32,
    handler: Option<abi::GuestServiceFn>,
    context: *mut std::ffi::c_void,
    max_mutations: u32,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if name.is_null() {
            return Err(invalid("null service identity"));
        }
        let name = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| invalid("service identity is not UTF-8"))?;
        if name.is_empty() || name.len() > 4096 {
            return Err(invalid("invalid service identity"));
        }
        let key = (name.to_owned(), revision);
        if let Some(function) = handler {
            handle.machine.named_guest_services.insert(
                key,
                (
                    crate::machine::GuestServiceHandler::V1(crate::machine::Handler {
                        function,
                        context,
                    }),
                    max_mutations as usize,
                ),
            );
        } else {
            handle.machine.named_guest_services.remove(&key);
        }
        Ok(())
    })
}

/// Install or remove the global guest service with exact fault-value support.
/// Replaces any v1 handler in the same slot; clones inherit the binding.
/// # Safety
/// As `archsem_machine_set_guest_service_handler`, including report lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_guest_service_handler_v2(
    handle: *mut MachineHandle,
    handler: Option<abi::GuestServiceFnV2>,
    context: *mut std::ffi::c_void,
    max_mutations: u32,
) {
    if let Some(handle) = unsafe { handle.as_mut() } {
        handle.machine.guest_service = handler.map(|function| {
            crate::machine::GuestServiceHandler::V2(crate::machine::Handler { function, context })
        });
        handle.machine.guest_service_bound = max_mutations as usize;
    }
}

/// Install or remove a v2 handler for one exact service identity/revision.
/// Replaces any v1 handler for that identity; exact bindings override global ones.
/// # Safety
/// As `archsem_machine_set_named_guest_service_handler`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_named_guest_service_handler_v2(
    handle: *mut MachineHandle,
    name: *const c_char,
    revision: u32,
    handler: Option<abi::GuestServiceFnV2>,
    context: *mut std::ffi::c_void,
    max_mutations: u32,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if name.is_null() {
            return Err(invalid("null service identity"));
        }
        let name = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| invalid("service identity is not UTF-8"))?;
        if name.is_empty() || name.len() > 4096 {
            return Err(invalid("invalid service identity"));
        }
        let key = (name.to_owned(), revision);
        if let Some(function) = handler {
            handle.machine.named_guest_services.insert(
                key,
                (
                    crate::machine::GuestServiceHandler::V2(crate::machine::Handler {
                        function,
                        context,
                    }),
                    max_mutations as usize,
                ),
            );
        } else {
            handle.machine.named_guest_services.remove(&key);
        }
        Ok(())
    })
}

/// Install explicit effective AArch64 numeric/scalable-state policy. Feature
/// positions are `architectura::arm64::guest::FEATURE_NAMES`; permissions select
/// SVE/SME/SIMD/FA64/ZT0/halted/IsSVEEnabled in bits 0..6. An installed opaque
/// handler takes priority. Other system/memory services use that handler.
///
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64(
    handle: *mut MachineHandle,
    vl: u16,
    svl: u16,
    features: u64,
    permissions: u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 {
            return Err(invalid("AArch64 bindings require an AArch64 machine"));
        }
        let policy = architectura::arm64::guest::Bindings::configured(
            vl,
            svl,
            features,
            permissions,
            Some(architectura_core::FaultKind::new(
                "aarch64.access_trap",
                architectura_core::FaultTrigger::Privileged,
                architectura_core::FaultClass::Fault,
            )),
        )
        .map_err(|error| invalid(&error.to_string()))?;
        handle.machine.arm64_bindings = Some(policy);
        Ok(())
    })
}

/// Select the separately represented SVE2.2 capability of a bound guest.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_sve2p2(
    handle: *mut MachineHandle,
    implemented: u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 || implemented > 1 {
            return Err(invalid("invalid AArch64 SVE2.2 capability"));
        }
        let bindings = handle
            .machine
            .arm64_bindings
            .as_mut()
            .ok_or_else(|| invalid("configure the AArch64 guest before selecting SVE2.2"))?;
        bindings.sve2p2 = implemented == 1;
        Ok(())
    })
}

/// Configure the optional non-streaming and streaming bit-permute capabilities.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_bit_permute(
    handle: *mut MachineHandle,
    sve: u8,
    streaming: u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 || sve > 1 || streaming > 1 {
            return Err(invalid("invalid AArch64 bit-permute capabilities"));
        }
        let bindings =
            handle.machine.arm64_bindings.as_mut().ok_or_else(|| {
                invalid("configure the AArch64 guest before selecting bit permutes")
            })?;
        bindings.bit_permute = architectura::arm64::sve::BitPermuteFeatures {
            sve: sve == 1,
            streaming: streaming == 1,
        };
        Ok(())
    })
}

/// Configure the effective CHKFEAT and GCS controls for a bound guest.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_chkfeat(
    handle: *mut MachineHandle,
    implemented: u8,
    gcs_enabled: u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 || implemented > 1 || gcs_enabled > 1 {
            return Err(invalid("invalid AArch64 CHKFEAT controls"));
        }
        let bindings = handle
            .machine
            .arm64_bindings
            .as_mut()
            .ok_or_else(|| invalid("configure the AArch64 guest before selecting CHKFEAT"))?;
        bindings.chkfeat = architectura::arm64::guest::ChkfeatState {
            implemented: implemented == 1,
            gcs_enabled: gcs_enabled == 1,
        };
        Ok(())
    })
}

/// Select the M1..M5 AMX value model and the machine's byte memory.
/// AMX remains disabled until SET executes. GXF uses a separate guest handler.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_apple_amx(
    handle: *mut MachineHandle,
    generation: u32,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 {
            return Err(invalid("AMX bindings require AArch64"));
        }
        let generation = match generation {
            1 => architectura::arm64::apple::Generation::M1,
            2 => architectura::arm64::apple::Generation::M2,
            3 => architectura::arm64::apple::Generation::M3,
            4 => architectura::arm64::apple::Generation::M4,
            5 => architectura::arm64::apple::Generation::M5,
            _ => return Err(invalid("AMX generation must be 1..5")),
        };
        handle.machine.apple_amx = Some((
            generation,
            architectura::arm64::apple::amx::State::default(),
        ));
        Ok(())
    })
}

/// Resolve the byte-memory policy for decoder additions and MOPS. `flags`:
/// bit0 big endian, bit1 SP alignment, bit2 ZT alignment, bit3 option A,
/// bit4 forward non-overlap, bit5/6 zero-size checks, bit7 enable MOPS.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_memory(
    handle: *mut MachineHandle,
    flags: u32,
    address_mask: u64,
    pre_bytes: u64,
    post_bytes: u64,
    block_bytes: u64,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 || flags & !255 != 0 {
            return Err(invalid("invalid AArch64 memory policy"));
        }
        if flags & 128 != 0 && (block_bytes == 0 || block_bytes > 65536) {
            return Err(invalid("MOPS block size must be 1..65536"));
        }
        let policy = architectura::reference::aarch64_guest::MemoryPolicy {
            endian: if flags & 1 != 0 {
                architectura_core::MemoryEndian::Big
            } else {
                architectura_core::MemoryEndian::Little
            },
            enforce_sp_alignment: flags & 2 != 0,
            enforce_zt_alignment: flags & 4 != 0,
            address_mask,
            mops: (flags & 128 != 0).then_some(architectura::arm64::mops::StagePolicy {
                option_a: flags & 8 != 0,
                forward_nonoverlap: flags & 16 != 0,
                pre_bytes,
                post_bytes,
                block_bytes,
                zero_size_check: flags & 32 != 0,
                stage_zero_size_check: flags & 64 != 0,
            }),
        };
        handle.machine.arm64_services.memory = Some(policy);
        Ok(())
    })
}

/// Configure the flat Normal-memory alignment and LSE2 granule for AdvSIMD structures.
/// Use zero bytes for pre-LSE2 and `UINT64_MAX` for the unbounded granule.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_asimd_memory(
    handle: *mut MachineHandle,
    alignment_check: u8,
    lse2_granule_bytes: u64,
    error: *mut *mut Error,
) -> i32 {
    use architectura::arm64::pair_memory::ScaGranule;
    use architectura::reference::aarch64_asimd_access::{
        AsimdDevicePagePolicy, AsimdStructuredMemoryControls,
    };
    use std::num::NonZeroU64;

    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 || alignment_check > 1 {
            return Err(invalid("invalid AArch64 AdvSIMD alignment control"));
        }
        let sca_granule = match lse2_granule_bytes {
            0 => ScaGranule::NoLse2,
            u64::MAX => ScaGranule::Unbounded,
            bytes if bytes >= 16 && bytes.is_power_of_two() => {
                ScaGranule::Bytes(NonZeroU64::new(bytes).unwrap())
            }
            _ => return Err(invalid("invalid AArch64 LSE2 granule")),
        };
        handle.machine.arm64_asimd_memory = Some(AsimdStructuredMemoryControls {
            alignment_enforced: alignment_check == 1,
            sca_granule,
            device_page: AsimdDevicePagePolicy::Allow,
        });
        Ok(())
    })
}

/// Configure CPA from the ID register and the SCTLR2 selected by the guest.
/// Flags select EL0 controls (bit 0), a halted PE (bit 1), and the checked
/// alternative for structured AddressIncrement (bit 2).
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_cpa(
    handle: *mut MachineHandle,
    id_aa64isar3_el1: u64,
    effective_sctlr2: u64,
    flags: u8,
    error: *mut *mut Error,
) -> i32 {
    use architectura::arm64::{CpaLevel, CpaPolicy};
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 || flags & !7 != 0 {
            return Err(invalid("invalid AArch64 CPA policy"));
        }
        let level = CpaLevel::from_isar3(id_aa64isar3_el1)
            .ok_or_else(|| invalid("reserved ID_AA64ISAR3_EL1.CPA value"))?;
        handle.machine.arm64_services.cpa = Some(
            CpaPolicy::from_sctlr2(level, effective_sctlr2, flags & 1 != 0, flags & 2 != 0)
                .with_checked_address_increment(flags & 4 != 0),
        );
        Ok(())
    })
}

/// Configure the per-machine LORegion bank from LORID_EL1 and the writable
/// physical-address width. Initial accesses use Non-secure EL1 controls.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_lor(
    handle: *mut MachineHandle,
    lorid_el1: u64,
    pa_bits: u8,
    descriptor_priority: u8,
    error: *mut *mut Error,
) -> i32 {
    use architectura::arm64::limited_order::{AccessControls, DescriptorPriority, RegionBank};
    use architectura::reference::aarch64_guest::LimitedOrderPolicy;
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 {
            return Err(invalid("LORegion bindings require AArch64"));
        }
        let priority = match descriptor_priority {
            0 => DescriptorPriority::LowestIndex,
            1 => DescriptorPriority::HighestIndex,
            _ => return Err(invalid("invalid LORegion descriptor priority")),
        };
        let regions = RegionBank::from_lorid(lorid_el1, pa_bits, priority)
            .ok_or_else(|| invalid("invalid LORegion physical address width"))?;
        let access = AccessControls {
            implemented: true,
            current_el: 1,
            ..AccessControls::default()
        };
        handle.machine.arm64_services.limited_order = Some(LimitedOrderPolicy { regions, access });
        Ok(())
    })
}

/// Update effective LORegion system register controls without clearing descriptors.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_arm64_lor_access(
    handle: *mut MachineHandle,
    current_el: u8,
    flags: u8,
    scr_el3: u64,
    hfgrtr_el2: u64,
    hfgwtr_el2: u64,
    error: *mut *mut Error,
) -> i32 {
    use architectura::arm64::limited_order::AccessControls;
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if flags & !0x7f != 0 || current_el > 3 || current_el == 3 && flags & 2 == 0 {
            return Err(invalid("invalid LORegion access controls"));
        }
        let policy = handle
            .machine
            .arm64_services
            .limited_order
            .as_mut()
            .ok_or_else(|| invalid("machine has no LORegion binding"))?;
        policy.access = AccessControls {
            implemented: flags & 1 != 0,
            current_el,
            scr_el3: (flags & 2 != 0).then_some(scr_el3),
            el2_enabled: flags & 4 != 0,
            hcr_tlor: flags & 8 != 0,
            fgt_enabled: flags & 16 != 0,
            hfgrtr_el2,
            hfgwtr_el2,
            el3_sdd_undef_priority: flags & 32 != 0,
            el3_sdd_undef: flags & 64 != 0,
        };
        Ok(())
    })
}

/// Resolve the region of a translated physical memory unit.
/// # Safety
/// `handle` must be live, `region` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_arm64_loregion(
    handle: *const MachineHandle,
    address: u64,
    physical_space: u8,
    cached_enable: u8,
    region: *mut u16,
    error: *mut *mut Error,
) -> i32 {
    use architectura::arm64::limited_order::{PhysicalAddressSpace, PhysicalLocation};
    guarded(error, || {
        let handle = unsafe { handle.as_ref() }.ok_or_else(|| invalid("null machine"))?;
        let policy = handle
            .machine
            .arm64_services
            .limited_order
            .as_ref()
            .ok_or_else(|| invalid("machine has no LORegion binding"))?;
        let space = match physical_space {
            0 => PhysicalAddressSpace::NonSecure,
            1 => PhysicalAddressSpace::Secure,
            2 => PhysicalAddressSpace::Realm,
            3 => PhysicalAddressSpace::Root,
            _ => return Err(invalid("invalid physical address space")),
        };
        let cached_enable = match cached_enable {
            0 => None,
            1 => Some(false),
            2 => Some(true),
            _ => return Err(invalid("invalid cached LORegion enable")),
        };
        if region.is_null() {
            return Err(invalid("null region output"));
        }
        let result = policy
            .regions
            .region(PhysicalLocation { address, space }, cached_enable)
            .filter(|_| policy.access.implemented)
            .map_or(u16::MAX, u16::from);
        unsafe { region.write(result) };
        Ok(())
    })
}

/// Configure DC ZVA for the flat AArch64 memory image. The size is DCZID_EL0.BS
/// and trap_el is 0 for an allowed instruction or 1/2 for the effective trap EL.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_dczva(
    handle: *mut MachineHandle,
    bs: u8,
    trap_el: u8,
    error: *mut *mut Error,
) -> i32 {
    use architectura::reference::aarch64_guest::{DcZvaAccess, DcZvaPolicy};
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 {
            return Err(invalid("DC ZVA bindings require AArch64"));
        }
        let access = match trap_el {
            0 => DcZvaAccess::Allowed,
            1 => DcZvaAccess::TrapToEl1,
            2 => DcZvaAccess::TrapToEl2,
            _ => return Err(invalid("DC ZVA trap target must be 0, 1 or 2")),
        };
        let policy =
            DcZvaPolicy::from_dczid_bs(bs, access).map_err(|error| invalid(&error.to_string()))?;
        handle.machine.arm64_services.dc_zva = Some(policy);
        Ok(())
    })
}

/// Select the single-agent RCW/LSFE atomic oracle. flags bit0 THE, bit1 D128,
/// bit2 LSFE, bit3 protection, bit4 WRITEFAILEDRCWCAS choice.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_atomic(
    handle: *mut MachineHandle,
    flags: u32,
    rcwmask_lo: u64,
    rcwmask_hi: u64,
    rcwsmask_lo: u64,
    rcwsmask_hi: u64,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 || flags & !31 != 0 {
            return Err(invalid("invalid AArch64 atomic policy"));
        }
        handle.machine.arm64_services.atomic =
            Some(architectura::reference::aarch64_guest::AtomicPolicy {
                single_agent: true,
                the: flags & 1 != 0,
                d128: flags & 2 != 0,
                lsfe: flags & 4 != 0,
                protection_enabled: flags & 8 != 0,
                write_failed_cas: flags & 16 != 0,
                rcwmask: [rcwmask_lo, rcwmask_hi],
                rcwsmask: [rcwsmask_lo, rcwsmask_hi],
            });
        Ok(())
    })
}

/// Configure resolved TIndex state. flags bit0 POE2 implemented, bit1 enabled,
/// bit2 TEV, bit3 unique vectors, bit4 fine-grained change trap.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_tindex(
    handle: *mut MachineHandle,
    flags: u32,
    current_el: u8,
    index: u8,
    saved_index: u8,
    implemented_lo: u64,
    implemented_hi: u64,
    enter_vector: u64,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64
            || flags & !31 != 0
            || current_el > 3
            || index > 127
            || saved_index > 127
        {
            return Err(invalid("invalid TIndex policy"));
        }
        let mut implemented_indices = [false; 128];
        for (n, v) in implemented_indices.iter_mut().enumerate() {
            *v = if n < 64 {
                implemented_lo >> n & 1 != 0
            } else {
                implemented_hi >> (n - 64) & 1 != 0
            };
        }
        let state = architectura::arm64::tindex::TIndexState {
            current_el,
            poe2_implemented: flags & 1 != 0,
            poe2_enabled: flags & 2 != 0,
            tev_implemented: flags & 4 != 0,
            unique_vectors_enabled: flags & 8 != 0,
            fine_grained_change_trap: flags & 16 != 0,
            implemented_indices,
            index,
            saved_index,
        };
        handle
            .machine
            .write_register(
                architectura::arm64::regmap::system(architectura::arm64::regmap::TINDEX, 7),
                &[index.into()],
                RegisterWritePolicy::Default,
            )
            .map_err(|e| invalid(&e))?;
        handle
            .machine
            .write_register(
                architectura::arm64::regmap::system(architectura::arm64::regmap::SAVED_TINDEX, 7),
                &[saved_index.into()],
                RegisterWritePolicy::Default,
            )
            .map_err(|e| invalid(&e))?;
        handle.machine.arm64_services.tindex = Some(
            architectura::reference::aarch64_guest::TIndexPolicy::new(state, enter_vector),
        );
        Ok(())
    })
}
/// Install one resolved transition-table entry, kind 0 forward/1 backward/2 enter.
/// flags bit0 permitted, bit1 speculation barrier. Missing entries refuse.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_arm64_tindex_entry(
    handle: *mut MachineHandle,
    kind: u8,
    old: u8,
    target: u8,
    flags: u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if old > 127 || target > 127 || flags & !3 != 0 {
            return Err(invalid("invalid transition entry"));
        }
        let kind = match kind {
            0 => architectura::arm64::tindex::TransitionKind::Forward,
            1 => architectura::arm64::tindex::TransitionKind::Backward,
            2 => architectura::arm64::tindex::TransitionKind::Enter,
            _ => return Err(invalid("invalid transition kind")),
        };
        let policy = handle
            .machine
            .arm64_services
            .tindex
            .as_mut()
            .ok_or_else(|| invalid("TIndex policy is not configured"))?;
        policy
            .table
            .insert((kind, old, target), Ok((flags & 1 != 0, flags & 2 != 0)));
        Ok(())
    })
}

/// Select MTE tag-memory and random-tag policy for the machine byte oracle.
/// flags bit0 allocation-tag access enabled, bit1 RRND entropy selection.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_mte(
    handle: *mut MachineHandle,
    flags: u32,
    current_el: u8,
    exclude: u16,
    seed: u16,
    tag: u8,
    gmid_bytes: u16,
    dczid_bytes: u16,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64
            || flags & !3 != 0
            || current_el > 3
            || tag > 15
            || !(16..=256).contains(&gmid_bytes)
            || !gmid_bytes.is_power_of_two()
            || !(16..=8192).contains(&dczid_bytes)
            || !dczid_bytes.is_power_of_two()
        {
            return Err(invalid("invalid MTE policy"));
        }
        handle
            .machine
            .write_register(
                architectura::arm64::regmap::system(architectura::arm64::regmap::RGSR_SEED, 16),
                &[seed.into()],
                RegisterWritePolicy::Default,
            )
            .map_err(|e| invalid(&e))?;
        handle
            .machine
            .write_register(
                architectura::arm64::regmap::system(architectura::arm64::regmap::RGSR_TAG, 4),
                &[tag.into()],
                RegisterWritePolicy::Default,
            )
            .map_err(|e| invalid(&e))?;
        handle.machine.arm64_services.mte =
            Some(architectura::reference::aarch64_guest::MtePolicy {
                enabled: flags & 1 != 0,
                rrnd: flags & 2 != 0,
                current_el,
                exclude,
                seed,
                tag,
                gmid_bytes,
                dczid_bytes,
            });
        Ok(())
    })
}
fn ls64_oracle_response(
    _word: u32,
    _address: u64,
) -> Result<(bool, u64), architectura::reference::EnvironmentError> {
    Ok((true, 0))
}
/// Select the single-agent LS64 memory oracle. flags bit0 LS64, bit1 LS64_V,
/// bit2 LS64_ACCDATA. All mapped regions accept status stores with status zero.
/// Device-specific responses use the embedding guest's opaque handler.
/// # Safety
/// `handle` must be live; `error` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_bind_arm64_ls64(
    handle: *mut MachineHandle,
    flags: u32,
    accdata: u64,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        let handle = unsafe { handle.as_mut() }.ok_or_else(|| invalid("null machine"))?;
        if handle.machine.platform() != Platform::Aarch64 || flags & !7 != 0 {
            return Err(invalid("invalid LS64 policy"));
        }
        handle.machine.arm64_services.ls64 =
            Some(architectura::reference::aarch64_guest::Ls64Policy {
                implemented: flags & 1 != 0,
                status_implemented: flags & 2 != 0,
                accdata_implemented: flags & 4 != 0,
                accdata,
                response: Some(ls64_oracle_response),
            });
        Ok(())
    })
}

/// Install (or remove) the handler for architecturally unspecified values
/// (flags an instruction leaves undefined, implementation-defined results,
/// ...). The handler may return zero to take the default: the least value the
/// domain permits. A value outside the domain stops execution at a boundary.
///
/// # Safety
///
/// As `archsem_machine_set_fp_handler`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_set_choice_handler(
    handle: *mut MachineHandle,
    handler: Option<abi::ChoiceFn>,
    context: *mut std::ffi::c_void,
) {
    // SAFETY: guaranteed by the caller.
    if let Some(handle) = unsafe { handle.as_mut() } {
        handle.machine.choice =
            handler.map(|function| crate::machine::Handler { function, context });
    }
}

/// A machine for the platform of a lifted function (x86, AArch64, EVM, CIL,
/// or WebAssembly), to run that platform's functions with
/// `archsem_machine_run_function`. It cannot be stepped by a lifter; use
/// `archsem_machine_new` for that.
///
/// # Safety
///
/// `function` must be live, `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_new_for_function(
    function: *const FunctionView,
    flags: u32,
    out: *mut *mut MachineHandle,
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
        let platform = Platform::of_manifest(function.source.1)
            .ok_or_else(|| invalid("unknown function architecture"))?;
        let machine = Machine::for_platform(platform, None, flags)?;
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(Box::new(MachineHandle::new(machine))) };
        Ok(())
    })
}

/// Run a lifted function on the machine, from block `start_block`
/// (`ARCHSEM_ENTRY_BLOCK` for the entry) until control leaves it. Exits:
/// NEXT (a jump out of the function; `address`), RETURN (`address` when the
/// return target is known), CALL (`address` is the callee when known, a Wasm
/// function index for Wasm; `block` is where to resume with this function
/// once the callee is done), or a fault/boundary/unmapped/budget stop.
/// `max_blocks` of 0 selects a default of 2^20. The program counter follows
/// the instruction being run.
///
/// A `REP` instruction's grouped fragments cannot run here; step such code
/// with `archsem_machine_step`.
///
/// # Safety
///
/// `handle` and `function` must be live, `out` writable, and `error` null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_run_function(
    handle: *mut MachineHandle,
    function: *const FunctionView,
    start_block: u32,
    max_blocks: u64,
    out: *mut abi::ExecutionResult,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { machine(handle) }?;
        // SAFETY: guaranteed by the caller.
        let function = unsafe { function.as_ref() }.ok_or_else(|| invalid("null function"))?;
        let out = out_result(out)?;
        if Platform::of_manifest(function.source.1) != Some(handle.machine.platform()) {
            return Err(invalid("the function and machine architectures differ"));
        }
        let lifted = &function.source.0;
        let start = if start_block == abi::ENTRY_BLOCK {
            None
        } else {
            let id = architectura::ir::BlockId(start_block);
            if lifted.block(id).is_none() {
                return Err(invalid(&format!("no block {start_block}")));
            }
            Some(id)
        };
        let budget = if max_blocks == 0 { 1 << 20 } else { max_blocks };
        handle.machine.clear_effects();
        let (exit, completed) = handle.machine.run_function(lifted, start, budget);
        handle.publish(&exit, completed, out);
        Ok(())
    })
}

/// Map and write memory in any address space (`ARCHSEM_ADDRESS_SPACE_*`,
/// with `vendor_space` for `ARCHSEM_ADDRESS_SPACE_VENDOR`). The EVM stack,
/// for example, is vendor space 0.
///
/// # Safety
///
/// `handle` must be live and `data` readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_write_memory_in(
    handle: *mut MachineHandle,
    space: u32,
    vendor_space: u32,
    address: u64,
    data: *const u8,
    len: usize,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let handle = unsafe { machine(handle) }?;
        let key = space_key(space, vendor_space)?;
        // SAFETY: guaranteed by the caller.
        let data = unsafe { bytes(data, len) }?;
        handle.machine.write_memory(key, address, data);
        Ok(())
    })
}

/// `archsem_machine_read_memory` for any address space.
///
/// # Safety
///
/// `handle` must be null or live, and `out` writable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_machine_read_memory_in(
    handle: *const MachineHandle,
    space: u32,
    vendor_space: u32,
    address: u64,
    out: *mut u8,
    len: usize,
) -> usize {
    // SAFETY: guaranteed by the caller.
    let Some(handle) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    let Ok(key) = space_key(space, vendor_space) else {
        return 0;
    };
    if out.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: guaranteed by the caller.
    let out = unsafe { std::slice::from_raw_parts_mut(out, len) };
    handle.machine.read_memory(key, address, out)
}

fn space_key(space: u32, vendor_space: u32) -> Result<(u8, u16), Failure> {
    let vendor =
        u16::try_from(vendor_space).map_err(|_| invalid("vendor space exceeds 16 bits"))?;
    match space {
        s if s == u32::from(abi::ADDRESS_SPACE_DATA)
            || s == u32::from(abi::ADDRESS_SPACE_CODE)
            || s == u32::from(abi::ADDRESS_SPACE_IO) =>
        {
            Ok((s as u8, 0))
        }
        s if s == u32::from(abi::ADDRESS_SPACE_VENDOR) => Ok((s as u8, vendor)),
        other => Err(invalid(&format!("unknown address space {other}"))),
    }
}
