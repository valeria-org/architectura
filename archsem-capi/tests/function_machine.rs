//! Running lifted functions of any platform on a machine.

use std::ffi::{CStr, CString};
use std::ptr;

use archsem::abi;
use archsem::*;

fn text(pointer: *const std::ffi::c_char) -> String {
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

fn message(error: *mut Error) -> String {
    if error.is_null() {
        return String::new();
    }
    let message = text(unsafe { archsem_error_message(error) });
    unsafe { archsem_error_free(error) };
    message
}

struct Run {
    exit: u32,
    control: u32,
    address: Option<u64>,
    block: u32,
    instructions: u64,
    detail: String,
}

impl std::fmt::Debug for Run {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "exit={} control={} address={:?} block={} n={} detail={:?}",
            self.exit, self.control, self.address, self.block, self.instructions, self.detail
        )
    }
}

fn machine_for(function: *const FunctionView, flags: u32) -> *mut MachineHandle {
    let mut machine = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status =
        unsafe { archsem_machine_new_for_function(function, flags, &mut machine, &mut error) };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    machine
}

fn run(machine: *mut MachineHandle, function: *const FunctionView, start: u32) -> Run {
    let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_machine_run_function(machine, function, start, 0, &mut result, &mut error)
    };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    Run {
        exit: result.exit,
        control: result.control,
        address: (result.has_address != 0).then_some(result.address),
        block: result.block,
        instructions: result.instructions,
        detail: text(result.detail),
    }
}

fn set(machine: *mut MachineHandle, name: &str, value: u64) {
    let name = CString::new(name).unwrap();
    let mut error = ptr::null_mut();
    let status =
        unsafe { archsem_machine_set_register(machine, name.as_ptr(), &value, 1, &mut error) };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
}

fn get(machine: *mut MachineHandle, name: &str) -> u64 {
    let name = CString::new(name).unwrap();
    let mut value = [0u64; 4];
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_machine_get_register(
            machine,
            name.as_ptr(),
            value.as_mut_ptr(),
            4,
            ptr::null_mut(),
            &mut error,
        )
    };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    value[0]
}

fn leb(mut value: u32, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn section(id: u8, payload: Vec<u8>, out: &mut Vec<u8>) {
    out.push(id);
    leb(payload.len() as u32, out);
    out.extend(payload);
}

/// `(i32) -> i32` functions; `import` adds an imported `env.f` as index 0.
/// Each body is (local declarations, code).
fn wasm(import: bool, bodies: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    section(1, vec![0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f], &mut out);
    if import {
        section(
            2,
            vec![0x01, 0x03, b'e', b'n', b'v', 0x01, b'f', 0x00, 0x00],
            &mut out,
        );
    }
    let mut functions = Vec::new();
    leb(bodies.len() as u32, &mut functions);
    functions.extend(std::iter::repeat_n(0x00, bodies.len()));
    section(3, functions, &mut out);
    let mut code = Vec::new();
    leb(bodies.len() as u32, &mut code);
    for (locals, body) in bodies {
        let mut entry = locals.to_vec();
        entry.extend_from_slice(body);
        leb(entry.len() as u32, &mut code);
        code.extend(entry);
    }
    section(10, code, &mut out);
    out
}

fn lift_wasm(bytes: &[u8], index: u32) -> (*mut WasmModuleHandle, *mut FunctionView) {
    let mut module = ptr::null_mut();
    assert_eq!(
        unsafe {
            archsem_wasm_module_open(bytes.as_ptr(), bytes.len(), &mut module, ptr::null_mut())
        },
        abi::STATUS_OK
    );
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe { archsem_lift_wasm_function(module, index, 0, &mut function, &mut error) };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    (module, function)
}

#[test]
fn a_wasm_loop_runs_to_the_function_exit() {
    // (func (param $n i32) (result i32) (local $acc i32)
    //   loop  acc += n ; n -= 1 ; br_if (n != 0)  end  local.get $acc)
    let body: &[u8] = &[
        0x03, 0x40, 0x20, 0x01, 0x20, 0x00, 0x6a, 0x21, 0x01, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x22,
        0x00, 0x0d, 0x00, 0x0b, 0x20, 0x01, 0x0b,
    ];
    let bytes = wasm(false, &[(&[0x01, 0x01, 0x7f], body)]);
    let (module, function) = lift_wasm(&bytes, 0);
    let machine = machine_for(function, abi::MACHINE_ZERO_REGISTERS);
    set(machine, "local0:32", 5);
    set(machine, "local1:32", 0);
    let outcome = run(machine, function, abi::ENTRY_BLOCK);
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(get(machine, "local1:32"), 15, "5+4+3+2+1");
    assert_eq!(
        get(machine, "stack0:32"),
        15,
        "the result is on the operand stack"
    );
    assert!(outcome.instructions > 20);
    // Unqualified names of multi-width slots are refused with a hint.
    let name = CString::new("local0").unwrap();
    let mut error = ptr::null_mut();
    let status = unsafe { archsem_machine_set_register(machine, name.as_ptr(), &1, 1, &mut error) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    assert!(message(error).contains("local0:"));
    unsafe {
        archsem_machine_free(machine);
        archsem_function_free(function);
        archsem_wasm_module_free(module);
    }
}

/// Stands in for the callee: every opaque output is 41.
unsafe extern "C" fn callee_returns_41(
    context: *mut std::ffi::c_void,
    call: *const abi::OpaqueCall,
    outputs: *const *mut u64,
) -> std::ffi::c_int {
    let call = unsafe { &*call };
    let seen = unsafe { &mut *(context as *mut Vec<String>) };
    seen.push(text(call.name));
    for index in 0..call.output_count as usize {
        unsafe { **outputs.add(index) = 41 };
    }
    1
}

#[test]
fn a_wasm_call_exits_and_resumes_after_it() {
    // Function 1: local.get 0 ; call 0 (the import) ; i32.const 1 ; i32.add ; end
    let bytes = wasm(
        true,
        &[(&[0x00], &[0x20, 0x00, 0x10, 0x00, 0x41, 0x01, 0x6a, 0x0b])],
    );
    let (module, function) = lift_wasm(&bytes, 1);
    let machine = machine_for(function, abi::MACHINE_ZERO_REGISTERS);
    set(machine, "local0:32", 41);
    // The call's result is an environment value: the callee is not here.
    let mut seen: Vec<String> = Vec::new();
    unsafe {
        archsem_machine_set_opaque_handler(
            machine,
            Some(callee_returns_41),
            &mut seen as *mut Vec<String> as *mut _,
        )
    };
    let call = run(machine, function, abi::ENTRY_BLOCK);
    assert!(!seen.is_empty(), "the call's result came from the handler");
    assert_eq!(call.exit, abi::EXIT_CALL, "{call:?}");
    assert_eq!(call.control, abi::CONTROL_CALL);
    assert_eq!(call.address, Some(0), "the callee's function index");
    assert_ne!(call.block, u32::MAX, "a resume block");
    let done = run(machine, function, call.block);
    assert_eq!(done.exit, abi::EXIT_NEXT, "{done:?}");
    assert_eq!(get(machine, "stack0:32"), 42);
    unsafe {
        archsem_machine_free(machine);
        archsem_function_free(function);
        archsem_wasm_module_free(module);
    }
}

#[test]
fn a_pre_lifted_x86_function_returns_through_its_stack() {
    let mut lifter = ptr::null_mut();
    unsafe {
        archsem_lifter_new(
            abi::ARCH_X86_64,
            abi::LIFTER_OPTIMIZE,
            &mut lifter,
            ptr::null_mut(),
        )
    };
    // lea eax, [rdi + rsi*2] ; ret
    let code = [0x8d, 0x04, 0x77, 0xc3];
    let mut function = ptr::null_mut();
    let status = unsafe {
        archsem_lift_function(
            lifter,
            code.as_ptr(),
            code.len(),
            0x1000,
            0x1000,
            0,
            &mut function,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_OK);
    // A lifter-arch machine runs functions of its platform too.
    let mut machine = ptr::null_mut();
    unsafe { archsem_machine_new(abi::ARCH_X86_64, 0, &mut machine, ptr::null_mut()) };
    set(machine, "rdi", 10);
    set(machine, "rsi", 16);
    set(machine, "rax", 0);
    set(machine, "rsp", 0x8000);
    let ret = 0x4242u64.to_le_bytes();
    unsafe { archsem_machine_write_memory(machine, 0x8000, ret.as_ptr(), 8, ptr::null_mut()) };
    let outcome = run(machine, function, abi::ENTRY_BLOCK);
    assert_eq!(outcome.exit, abi::EXIT_RETURN, "{outcome:?}");
    assert_eq!(outcome.address, Some(0x4242));
    assert_eq!(get(machine, "rax"), 42);
    assert_eq!(unsafe { archsem_machine_pc(machine) }, 0x4242);

    // A function of another platform is refused.
    let bytes = wasm(false, &[(&[0x00], &[0x20, 0x00, 0x0b])]);
    let (module, wasm_function) = lift_wasm(&bytes, 0);
    let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
    let status = unsafe {
        archsem_machine_run_function(
            machine,
            wasm_function,
            abi::ENTRY_BLOCK,
            0,
            &mut result,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    unsafe {
        archsem_machine_free(machine);
        archsem_function_free(function);
        archsem_function_free(wasm_function);
        archsem_wasm_module_free(module);
        archsem_lifter_free(lifter);
    }
}

#[test]
fn evm_bytecode_runs_with_its_stack_in_vendor_memory() {
    // PUSH1 1 ; PUSH1 2 ; ADD ; STOP
    let code = [0x60, 0x01, 0x60, 0x02, 0x01, 0x00];
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_lift_evm(
            code.as_ptr(),
            code.len(),
            abi::EVM_FORK_OSAKA,
            0,
            &mut function,
            &mut error,
        )
    };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    let machine = machine_for(function, 0);
    set(machine, "sp", 0);
    let outcome = run(machine, function, abi::ENTRY_BLOCK);
    assert_eq!(outcome.exit, abi::EXIT_STOP, "{outcome:?}");
    let depth = get(machine, "sp");
    assert_eq!(depth, 1, "one word left on the stack");
    // The stack is 32-byte big-endian words in vendor space 0.
    let mut word = [0u8; 32];
    let copied = unsafe {
        archsem_machine_read_memory_in(
            machine,
            u32::from(abi::ADDRESS_SPACE_VENDOR),
            0,
            0,
            word.as_mut_ptr(),
            32,
        )
    };
    assert_eq!(copied, 32);
    assert_eq!(word[31], 3, "{word:?}");
    unsafe {
        archsem_machine_free(machine);
        archsem_function_free(function);
    }
}
