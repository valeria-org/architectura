//! Exact exception values across the native guest-service boundary.

use std::ffi::{c_void, CStr};
use std::ptr;

use archsem::abi;
use archsem::*;

const SERVICE: &[u8] = b"lua.runtime.vararg.prepare\0";

struct Fixture {
    module: *mut LuaModuleHandle,
    function: *mut FunctionView,
    machine: *mut MachineHandle,
    fragment: *const FragmentView,
}

fn check(status: i32, error: *mut Error) {
    let message = if error.is_null() {
        String::new()
    } else {
        let message = unsafe { CStr::from_ptr(archsem_error_message(error)) }
            .to_string_lossy()
            .into_owned();
        unsafe { archsem_error_free(error) };
        message
    };
    assert_eq!(status, abi::STATUS_OK, "{message}");
}

impl Fixture {
    fn new() -> Self {
        let bytes = include_bytes!("../../architectura/tests/lua/fixtures/numbers54.luac");
        let (mut module, mut function, mut machine, mut error) = (
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        unsafe {
            check(
                archsem_lua_module_open(bytes.as_ptr(), bytes.len(), &mut module, &mut error),
                error,
            );
            check(
                archsem_lift_lua_function(
                    module,
                    archsem_lua_root_index(module),
                    0,
                    &mut function,
                    &mut error,
                ),
                error,
            );
            check(
                archsem_machine_new_for_function(
                    function,
                    abi::MACHINE_ZERO_REGISTERS | abi::MACHINE_ZERO_MEMORY,
                    &mut machine,
                    &mut error,
                ),
                error,
            );
            let mut count = 0;
            let blocks = archsem_function_blocks(function, &mut count);
            let fragment = std::slice::from_raw_parts(blocks, count)
                .iter()
                .flat_map(|b| std::slice::from_raw_parts(b.fragments, b.fragment_count as usize))
                .copied()
                .find(|&fragment| {
                    CStr::from_ptr(archsem_fragment_text(fragment))
                        .to_bytes()
                        .windows(SERVICE.len() - 1)
                        .any(|w| w == &SERVICE[..SERVICE.len() - 1])
                })
                .expect("vararg service fragment");
            Self {
                module,
                function,
                machine,
                fragment,
            }
        }
    }

    fn execute(&self) -> abi::ExecutionResult {
        let mut result = unsafe { std::mem::zeroed() };
        let mut error = ptr::null_mut();
        check(
            unsafe {
                archsem_machine_execute(self.machine, self.fragment, &mut result, &mut error)
            },
            error,
        );
        result
    }

    fn value(&self) -> Option<(u16, Vec<u64>)> {
        let (mut bits, mut count) = (u16::MAX, u32::MAX);
        let value = unsafe { archsem_machine_fault_value(self.machine, &mut bits, &mut count) };
        if value.is_null() {
            assert_eq!((bits, count), (0, 0));
            None
        } else {
            Some((
                bits,
                unsafe { std::slice::from_raw_parts(value, count as usize) }.to_vec(),
            ))
        }
    }

    fn bind(&self, context: *mut Context) {
        unsafe {
            archsem_machine_set_guest_service_handler_v2(
                self.machine,
                Some(service),
                context.cast(),
                1,
            )
        };
    }
}

struct OwnedContext(*mut Context);

impl OwnedContext {
    fn new(value: [u64; 2]) -> Self {
        Self(Box::into_raw(Box::new(Context::new(value))))
    }

    fn as_ptr(&self) -> *mut Context {
        self.0
    }
}

impl Drop for OwnedContext {
    fn drop(&mut self) {
        // SAFETY: `self.0` was allocated by `Box::into_raw` and tests drop
        // `Fixture` before `OwnedContext`.
        unsafe { drop(Box::from_raw(self.0)) };
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe {
            archsem_machine_free(self.machine);
            archsem_function_free(self.function);
            archsem_lua_module_free(self.module);
        }
    }
}

struct Context {
    value: [u64; 2],
    byte: u8,
    write: abi::MemoryWrite,
    mode: u32,
    calls: usize,
}
impl Context {
    fn new(value: [u64; 2]) -> Self {
        Self {
            value,
            byte: 47,
            write: abi::MemoryWrite {
                address: 0x4000,
                bytes: ptr::null(),
                size: 1,
                vendor_space: 0,
                space: abi::ADDRESS_SPACE_DATA,
                reserved: 0,
            },
            mode: 0,
            calls: 0,
        }
    }
}

unsafe extern "C" fn service(
    context: *mut c_void,
    _call: *const abi::GuestServiceCall,
    _outputs: *const *mut u64,
    report: *mut abi::GuestServiceReportV2,
) -> i32 {
    let context = unsafe { &mut *context.cast::<Context>() };
    context.calls += 1;
    let report = unsafe { &mut *report };
    report.effects.fault = abi::GUEST_FAULT_LUA_ERROR;
    report.effects.fault_class = 1;
    context.write.bytes = &context.byte;
    report.effects.memory_count = 1;
    report.effects.memory_writes = &context.write;
    report.fault_bits = 128;
    report.fault_limb_count = 2;
    report.fault_value = context.value.as_ptr();
    match context.mode {
        1 => report.struct_size = 0,
        2 => report.reserved = 1,
        3 => report.reserved2 = 1,
        4 => report.effects.struct_size = 0,
        5 => report.effects.reserved = 1,
        6 => report.effects.fault = 0,
        7 => report.fault_bits = 0,
        8 => report.fault_limb_count = 1,
        9 => report.fault_value = ptr::null(),
        10 => report.fault_bits = architectura::reference::MAX_VALUE_BITS + 1,
        11 => {
            report.effects.fault = 6;
            report.fault_bits = 65;
        }
        12 => report.effects.fault_class = 0,
        13 => {
            report.fault_bits = 64;
            report.fault_limb_count = 1;
        }
        14 => report.effects.fault = 999,
        15 => {
            report.fault_bits = 0;
            report.fault_limb_count = 0;
            report.fault_value = ptr::null();
        }
        16 => {
            report.struct_size = 0;
            return 0;
        }
        17 => {
            report.effects.fault = 6;
            report.fault_bits = 65;
        }
        18 => {
            report.effects.fault = 6;
            report.fault_bits = 0;
            report.fault_limb_count = 0;
            report.fault_value = ptr::null();
        }
        19 => {
            report.effects.fault = 0;
            report.effects.fault_class = 0;
            report.effects.memory_count = 0;
            report.effects.memory_writes = ptr::null();
            report.fault_bits = 0;
            report.fault_limb_count = 0;
            report.fault_value = ptr::null();
        }
        20 => report.effects.fault = abi::GUEST_FAULT_LUA_GC_ERROR,
        21 => {
            report.effects.fault = abi::GUEST_FAULT_LUA_GC_ERROR;
            report.effects.fault_class = 0;
        }
        22 => {
            report.effects.fault = abi::GUEST_FAULT_LUA_GC_ERROR;
            report.fault_bits = 64;
            report.fault_limb_count = 1;
        }
        _ => {}
    }
    1
}

unsafe extern "C" fn legacy(
    _context: *mut c_void,
    _call: *const abi::GuestServiceCall,
    _outputs: *const *mut u64,
    report: *mut abi::GuestServiceReport,
) -> i32 {
    unsafe {
        (*report).fault = 6;
        (*report).fault_class = 1;
    }
    1
}

#[test]
fn native_fault_values_preserve_bits_and_completed_effects() {
    for value in [
        [0, 0],
        [1, 1],
        [0x8000_0000_0000_0000, 3],
        [0x7ff8_1234_5678_9abc, 3],
        [0x1234_5678, 5],
        [u64::MAX, u64::MAX],
    ] {
        let context = OwnedContext::new(value);
        let ctx = context.as_ptr();
        let fixture = Fixture::new();
        fixture.bind(ctx);
        assert_eq!(fixture.value(), None);
        let result = fixture.execute();
        assert_eq!(result.exit, abi::EXIT_FAULT);
        assert_eq!(
            unsafe { CStr::from_ptr(result.detail) }.to_bytes(),
            b"LUA_ERROR"
        );
        assert_eq!(result.has_error_code, 0);
        assert_eq!(fixture.value(), Some((128, value.to_vec())));
        unsafe { (*ctx).value.fill(0) };
        assert_eq!(
            fixture.value(),
            Some((128, value.to_vec())),
            "machine owns copied limbs"
        );
        let mut byte = 0;
        assert_eq!(
            unsafe { archsem_machine_read_memory(fixture.machine, 0x4000, &mut byte, 1) },
            1
        );
        assert_eq!(byte, 47);
        let mut count = 0;
        unsafe { archsem_machine_memory_writes(fixture.machine, &mut count) };
        assert_eq!(count, 1);
        let cloned = unsafe { archsem_machine_clone(fixture.machine) };
        assert!(!cloned.is_null());
        assert!(
            unsafe { archsem_machine_fault_value(cloned, ptr::null_mut(), ptr::null_mut()) }
                .is_null()
        );
        unsafe { archsem_machine_free(cloned) };
        unsafe { (*ctx).mode = 16 };
        assert_eq!(fixture.execute().exit, abi::EXIT_BOUNDARY);
        assert_eq!(fixture.value(), None);
    }
}

#[test]
fn finalizer_fault_kind_preserves_the_owned_value_and_effects() {
    let context = OwnedContext::new([0x1234_5678, 4]);
    let ctx = context.as_ptr();
    unsafe { (*ctx).mode = 20 };
    let fixture = Fixture::new();
    fixture.bind(ctx);
    let result = fixture.execute();
    assert_eq!(result.exit, abi::EXIT_FAULT);
    assert_eq!(
        unsafe { CStr::from_ptr(result.detail) }.to_bytes(),
        b"LUA_GC_ERROR"
    );
    assert_eq!(fixture.value(), Some((128, vec![0x1234_5678, 4])));
    unsafe { (*ctx).value.fill(0) };
    assert_eq!(fixture.value(), Some((128, vec![0x1234_5678, 4])));
    assert_eq!(result.has_error_code, 0);
}

#[test]
fn invalid_reports_never_publish_values_or_commit_mutations() {
    for mode in (1..=16).chain([21, 22]) {
        let context = OwnedContext::new([11, u64::MAX]);
        let ctx = context.as_ptr();
        unsafe { (*ctx).mode = mode };
        let fixture = Fixture::new();
        fixture.bind(ctx);
        let result = fixture.execute();
        assert_eq!(result.exit, abi::EXIT_BOUNDARY, "mode {mode}");
        assert_eq!(fixture.value(), None, "mode {mode}");
        let mut count = 99;
        unsafe { archsem_machine_memory_writes(fixture.machine, &mut count) };
        assert_eq!(count, 0, "mode {mode}");
        let mut byte = 99;
        assert_eq!(
            unsafe { archsem_machine_read_memory(fixture.machine, 0x4000, &mut byte, 1) },
            0
        );
        assert_eq!(byte, 99, "mode {mode}");
        assert_eq!(unsafe { (*ctx).calls }, 1);
    }
}

#[test]
fn generic_faults_allow_other_widths_and_absent_values() {
    let context = OwnedContext::new([u64::MAX, 1]);
    let ctx = context.as_ptr();
    let fixture = Fixture::new();
    fixture.bind(ctx);
    unsafe { (*ctx).mode = 17 };
    assert_eq!(fixture.execute().exit, abi::EXIT_FAULT);
    assert_eq!(fixture.value(), Some((65, vec![u64::MAX, 1])));
    unsafe { (*ctx).mode = 18 };
    assert_eq!(fixture.execute().exit, abi::EXIT_FAULT);
    assert_eq!(fixture.value(), None);
}

#[test]
fn named_and_global_versions_share_slots_and_exact_revision_priority() {
    let context = OwnedContext::new([21, 5]);
    let ctx = context.as_ptr();
    let fixture = Fixture::new();
    fixture.bind(ctx);
    let mut error = ptr::null_mut();
    unsafe {
        check(
            archsem_machine_set_named_guest_service_handler(
                fixture.machine,
                SERVICE.as_ptr().cast(),
                0,
                Some(legacy),
                ptr::null_mut(),
                0,
                &mut error,
            ),
            error,
        );
    }
    assert_eq!(fixture.execute().exit, abi::EXIT_FAULT);
    assert_eq!(fixture.value(), None);
    assert_eq!(unsafe { (*ctx).calls }, 0);
    unsafe {
        check(
            archsem_machine_set_named_guest_service_handler_v2(
                fixture.machine,
                SERVICE.as_ptr().cast(),
                0,
                Some(service),
                ctx.cast(),
                1,
                &mut error,
            ),
            error,
        );
        archsem_machine_set_guest_service_handler(
            fixture.machine,
            Some(legacy),
            ptr::null_mut(),
            0,
        );
    }
    assert_eq!(fixture.execute().exit, abi::EXIT_FAULT);
    assert_eq!(fixture.value(), Some((128, vec![21, 5])));
    unsafe {
        // Removing through v1 also removes a v2 registration.
        check(
            archsem_machine_set_named_guest_service_handler(
                fixture.machine,
                SERVICE.as_ptr().cast(),
                0,
                None,
                ptr::null_mut(),
                0,
                &mut error,
            ),
            error,
        );
    }
    assert_eq!(fixture.execute().exit, abi::EXIT_FAULT);
    assert_eq!(fixture.value(), None);
    unsafe {
        check(
            archsem_machine_set_named_guest_service_handler_v2(
                fixture.machine,
                SERVICE.as_ptr().cast(),
                1,
                Some(service),
                ctx.cast(),
                1,
                &mut error,
            ),
            error,
        );
    }
    assert_eq!(fixture.execute().exit, abi::EXIT_FAULT);
    assert_eq!(fixture.value(), None, "other revisions do not match");
    assert_eq!(unsafe { (*ctx).calls }, 1);
    fixture.bind(ctx);
    assert_eq!(fixture.execute().exit, abi::EXIT_FAULT);
    assert_eq!(fixture.value(), Some((128, vec![21, 5])));
}

#[test]
fn null_machine_has_no_fault_value() {
    let (mut bits, mut count) = (1, 1);
    assert!(unsafe { archsem_machine_fault_value(ptr::null(), &mut bits, &mut count) }.is_null());
    assert_eq!((bits, count), (0, 0));
}

#[test]
fn successful_execution_clears_payload_and_invalid_api_calls_do_not_publish() {
    let context = OwnedContext::new([11, 5]);
    let ctx = context.as_ptr();
    let fixture = Fixture::new();
    fixture.bind(ctx);
    assert_eq!(fixture.execute().exit, abi::EXIT_FAULT);
    assert_eq!(fixture.value(), Some((128, vec![11, 5])));
    let mut result = unsafe { std::mem::zeroed() };
    assert_eq!(
        unsafe {
            archsem_machine_execute(fixture.machine, ptr::null(), &mut result, ptr::null_mut())
        },
        abi::STATUS_INVALID_ARGUMENT
    );
    assert_eq!(fixture.value(), Some((128, vec![11, 5])));
    unsafe { (*ctx).mode = 19 };
    assert_eq!(fixture.execute().exit, abi::EXIT_NEXT);
    assert_eq!(fixture.value(), None);
}
