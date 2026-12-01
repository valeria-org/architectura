//! Bounded symbolic execution through the exported functions.
#![cfg(feature = "symex")]

use std::ffi::{CStr, CString};
use std::ptr;

use archsem::abi;
use archsem::*;

fn text(pointer: *const std::ffi::c_char) -> String {
    assert!(!pointer.is_null());
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

fn slice<'a, T>(data: *const T, count: u32) -> &'a [T] {
    if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data, count as usize) }
    }
}

fn lift(code: &[u8], base: u64) -> *mut FunctionView {
    let mut lifter = ptr::null_mut();
    unsafe { archsem_lifter_new(abi::ARCH_X86_64, 0, &mut lifter, ptr::null_mut()) };
    let mut function = ptr::null_mut();
    let status = unsafe {
        archsem_lift_function(
            lifter,
            code.as_ptr(),
            code.len(),
            base,
            base,
            0,
            &mut function,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_OK);
    unsafe { archsem_lifter_free(lifter) };
    function
}

fn options(memory: u32, registers: &[abi::SymRegisterValue]) -> abi::SymexOptions {
    abi::SymexOptions {
        struct_size: std::mem::size_of::<abi::SymexOptions>() as u32,
        memory,
        max_paths: 0,
        max_steps_per_path: 0,
        max_block_visits_per_path: 0,
        regions: ptr::null(),
        region_count: 0,
        registers: registers.as_ptr(),
        register_count: registers.len(),
        flags: 0,
        reserved: 0,
    }
}

struct Report(*mut SymbolicReport);

impl Report {
    fn run(function: *const FunctionView, options: &abi::SymexOptions) -> Self {
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe { archsem_symex_run(function, options, &mut out, &mut error) };
        assert_eq!(status, abi::STATUS_OK, "{}", unsafe {
            if error.is_null() {
                String::new()
            } else {
                text(archsem_error_message(error))
            }
        });
        Self(out)
    }

    fn paths(&self) -> &[abi::SymPath] {
        let mut count = 0;
        let paths = unsafe { archsem_symbolic_report_paths(self.0, &mut count) };
        unsafe { std::slice::from_raw_parts(paths, count) }
    }

    fn exprs(&self) -> &[abi::SymExpr] {
        let mut count = 0;
        let exprs = unsafe { archsem_symbolic_report_exprs(self.0, &mut count) };
        unsafe { std::slice::from_raw_parts(exprs, count) }
    }

    fn text(&self, index: u32) -> String {
        text(unsafe { archsem_symbolic_expr_text(self.0, index) })
    }

    fn register<'a>(&self, path: &'a abi::SymPath, name: &str) -> Option<&'a abi::SymRegister> {
        let registers = slice(path.registers, path.register_count);
        registers.iter().find(|r| text(r.reg.name) == name)
    }
}

impl Drop for Report {
    fn drop(&mut self) {
        unsafe { archsem_symbolic_report_free(self.0) }
    }
}

#[test]
fn a_branch_forks_into_two_constrained_paths() {
    assert_eq!(archsem_symex_available(), 1);
    // cmp edi, 5 ; ja big ; mov eax, 1 ; ret ; big: mov eax, 2 ; ret
    let code = [
        0x83, 0xff, 0x05, 0x77, 0x06, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3, 0xb8, 0x02, 0x00, 0x00,
        0x00, 0xc3,
    ];
    let function = lift(&code, 0x1000);
    let rsp = CString::new("rsp").unwrap();
    let stack = [0x8000u64];
    let bound = [abi::SymRegisterValue {
        name: rsp.as_ptr(),
        limbs: stack.as_ptr(),
        limb_count: 1,
    }];
    let report = Report::run(function, &options(abi::SYMEX_MEMORY_SYMBOLIC, &bound));
    let paths = report.paths();
    assert_eq!(paths.len(), 2, "one path per branch direction");
    let exprs = report.exprs();
    let mut results = Vec::new();
    for path in paths {
        assert_eq!(path.exit, abi::PATH_RETURN, "{}", text(path.detail));
        // The return target is loaded from the (symbolic) stack.
        let target = report.text(path.target);
        assert!(target.contains("mem[0x8000]"), "{target}");
        // Each path is constrained by the comparison on edi.
        let constraints = slice(path.constraints, path.constraint_count);
        assert!(!constraints.is_empty());
        let rendered: Vec<String> = constraints.iter().map(|&c| report.text(c)).collect();
        assert!(rendered.iter().any(|c| c.contains("rdi")), "{rendered:?}");

        let rax = report.register(path, "rax").expect("rax is written");
        assert_eq!(rax.changed, 1);
        let value = &exprs[rax.value as usize];
        assert_eq!(value.kind, abi::SYM_CONSTANT);
        results.push(unsafe { *value.limbs });
        let rsp = report.register(path, "rsp").unwrap();
        assert_eq!(report.text(rsp.value), "0x8008:64");
    }
    results.sort();
    assert_eq!(results, [1, 2]);

    // Operands precede their users.
    for (index, expr) in exprs.iter().enumerate() {
        let operands = slice(expr.operands, expr.operand_count);
        assert!(operands.iter().all(|&o| (o as usize) < index));
    }
    unsafe { archsem_function_free(function) };
}

#[test]
fn without_a_memory_model_a_load_ends_the_path() {
    let function = lift(&[0xc3], 0x1000); // ret
    let report = Report::run(function, &options(abi::SYMEX_MEMORY_NONE, &[]));
    assert_eq!(report.paths().len(), 1);
    assert_eq!(report.paths()[0].exit, abi::PATH_UNSUPPORTED);

    let bogus = CString::new("eax").unwrap();
    let values = [1u64];
    let slice = [abi::SymRegisterValue {
        name: bogus.as_ptr(),
        limbs: values.as_ptr(),
        limb_count: 1,
    }];
    let mut out = ptr::null_mut();
    let status = unsafe {
        archsem_symex_run(
            function,
            &options(abi::SYMEX_MEMORY_NONE, &slice),
            &mut out,
            ptr::null_mut(),
        )
    };
    assert_eq!(
        status,
        abi::STATUS_INVALID_ARGUMENT,
        "eax is a slice of rax"
    );
    unsafe { archsem_function_free(function) };
}

#[test]
fn havoc_turns_effect_free_opaque_results_into_symbols() {
    // (import "env" "f" (func (param i32) (result i32)))
    // (func (param i32) (result i32) local.get 0 call 0 i32.const 1 i32.add)
    let wasm: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01,
        0x7f, 0x02, 0x09, 0x01, 0x03, b'e', b'n', b'v', 0x01, b'f', 0x00, 0x00, 0x03, 0x02, 0x01,
        0x00, 0x0a, 0x0b, 0x01, 0x09, 0x00, 0x20, 0x00, 0x10, 0x00, 0x41, 0x01, 0x6a, 0x0b,
    ];
    let mut module = ptr::null_mut();
    assert_eq!(
        unsafe {
            archsem_wasm_module_open(wasm.as_ptr(), wasm.len(), &mut module, ptr::null_mut())
        },
        abi::STATUS_OK
    );
    let mut function = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_lift_wasm_function(module, 1, 0, &mut function, ptr::null_mut()) },
        abi::STATUS_OK
    );
    let strict = Report::run(function, &options(abi::SYMEX_MEMORY_NONE, &[]));
    assert!(
        strict
            .paths()
            .iter()
            .all(|path| path.exit == abi::PATH_UNSUPPORTED),
        "without havoc the call's opaque result ends the path"
    );

    // The callee may trap, so havoc alone still refuses it...
    let havoc = abi::SymexOptions {
        flags: abi::SYMEX_HAVOC_INTRINSICS,
        ..options(abi::SYMEX_MEMORY_NONE, &[])
    };
    let refused = Report::run(function, &havoc);
    assert!(refused
        .paths()
        .iter()
        .all(|path| path.exit == abi::PATH_UNSUPPORTED));
    // ...until the caller assumes it does not.
    let assume = abi::SymexOptions {
        flags: abi::SYMEX_HAVOC_INTRINSICS | abi::SYMEX_ASSUME_NO_INTRINSIC_FAULTS,
        ..options(abi::SYMEX_MEMORY_NONE, &[])
    };
    let report = Report::run(function, &assume);
    let path = &report.paths()[0];
    assert_eq!(path.exit, abi::PATH_CALL, "{}", text(path.detail));
    assert_eq!(path.has_address, 1);
    assert_eq!(path.address, 0, "the callee's function index");
    // The callee's result is a fresh symbol flowing into the caller's state.
    let exprs = report.exprs();
    assert!(
        exprs
            .iter()
            .any(|e| e.kind == abi::SYM_SYMBOL && text(e.name).contains('#')),
        "an opaque result symbol"
    );

    // Crossing the call: the callee's outputs are symbols, and the caller's
    // `+ 1` applies to them.
    let cross = abi::SymexOptions {
        flags: abi::SYMEX_HAVOC_INTRINSICS
            | abi::SYMEX_ASSUME_NO_INTRINSIC_FAULTS
            | abi::SYMEX_HAVOC_CALLS,
        ..options(abi::SYMEX_MEMORY_NONE, &[])
    };
    let crossed = Report::run(function, &cross);
    let path = &crossed.paths()[0];
    assert_eq!(path.exit, abi::PATH_EXTERNAL, "{}", text(path.detail));
    let result = crossed.register(path, "stack0").expect("the result slot");
    let rendered = crossed.text(result.value);
    assert!(
        rendered.starts_with("add(") && rendered.contains("call@0x0#0.stack0"),
        "{rendered}"
    );

    let bogus = abi::SymexOptions {
        flags: 1 << 7,
        ..options(abi::SYMEX_MEMORY_NONE, &[])
    };
    let mut out = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_symex_run(function, &bogus, &mut out, ptr::null_mut()) },
        abi::STATUS_INVALID_ARGUMENT
    );
    unsafe {
        archsem_function_free(function);
        archsem_wasm_module_free(module);
    }
}
