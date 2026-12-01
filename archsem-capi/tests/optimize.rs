//! Caller-selected optimization: pass toggles, exit liveness (including the
//! ABI preset), fault-state assumptions, re-optimization of lifted code, and
//! functions with open-world indirect targets.

use std::ffi::{c_char, CStr, CString};
use std::ptr;

use archsem::abi;
use archsem::*;

fn message(error: *mut Error) -> String {
    if error.is_null() {
        return String::new();
    }
    let text = unsafe { CStr::from_ptr(archsem_error_message(error)) }
        .to_string_lossy()
        .into_owned();
    unsafe { archsem_error_free(error) };
    text
}

fn options() -> abi::OptimizeOptions {
    abi::OptimizeOptions {
        struct_size: std::mem::size_of::<abi::OptimizeOptions>() as u32,
        flags: 0,
        disabled_fragment_passes: 0,
        disabled_function_passes: 0,
        max_iterations: 0,
        exit_liveness: abi::EXIT_LIVENESS_ALL_WRITTEN,
        live_registers: ptr::null(),
        live_register_count: 0,
        exit_roots: ptr::null(),
        exit_root_count: 0,
        call_summary: ptr::null(),
    }
}

fn discovery(optimize: Option<&abi::OptimizeOptions>) -> abi::DiscoveryOptions {
    abi::DiscoveryOptions {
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
        optimize: optimize.map_or(ptr::null(), |options| options as *const _),
        extra_scopes: ptr::null(),
        extra_scope_count: 0,
    }
}

struct Lifter(*mut LifterHandle);

impl Lifter {
    fn new(arch: u32, flags: u32) -> Self {
        let mut out = ptr::null_mut();
        let status = unsafe { archsem_lifter_new(arch, flags, &mut out, ptr::null_mut()) };
        assert_eq!(status, abi::STATUS_OK);
        Self(out)
    }

    fn with_optimize(arch: u32, optimize: &abi::OptimizeOptions) -> Self {
        let record = abi::LifterOptions {
            struct_size: std::mem::size_of::<abi::LifterOptions>() as u32,
            flags: 0,
            extensions: ptr::null(),
            extension_count: 0,
            segmentation: abi::SEGMENTATION_FLAT,
            reserved: 0,
            optimize,
        };
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status =
            unsafe { archsem_lifter_new_with_options(arch, &record, &mut out, &mut error) };
        assert_eq!(status, abi::STATUS_OK, "{}", message(error));
        Self(out)
    }

    fn discover(
        &self,
        image: &[u8],
        base: u64,
        options: &abi::DiscoveryOptions,
    ) -> Result<Function, (i32, String, Option<Function>)> {
        let record = abi::Image {
            struct_size: std::mem::size_of::<abi::Image>() as u32,
            reserved: 0,
            bytes: image.as_ptr(),
            len: image.len(),
            base,
            read: None,
            context: ptr::null_mut(),
        };
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_discover_function(self.0, &record, base, options, &mut out, &mut error)
        };
        let partial = (!out.is_null()).then_some(Function(out));
        if status == abi::STATUS_OK {
            Ok(partial.unwrap())
        } else {
            Err((status, message(error), partial))
        }
    }

    fn function(&self, image: &[u8], base: u64) -> Function {
        match self.discover(image, base, &discovery(None)) {
            Ok(function) => function,
            Err((status, message, _)) => panic!("lift failed ({status}): {message}"),
        }
    }
}

impl Drop for Lifter {
    fn drop(&mut self) {
        unsafe { archsem_lifter_free(self.0) }
    }
}

#[derive(Debug)]
struct Function(*mut FunctionView);

impl Function {
    fn blocks(&self) -> &[abi::Block] {
        let mut count = 0;
        let blocks = unsafe { archsem_function_blocks(self.0, &mut count) };
        unsafe { std::slice::from_raw_parts(blocks, count) }
    }

    fn nodes(&self) -> Vec<abi::Node> {
        let mut nodes = Vec::new();
        for block in self.blocks() {
            let fragments = unsafe {
                std::slice::from_raw_parts(block.fragments, block.fragment_count as usize)
            };
            for &fragment in fragments {
                let mut count = 0;
                let data = unsafe { archsem_fragment_nodes(fragment, &mut count) };
                if count != 0 {
                    nodes.extend_from_slice(unsafe { std::slice::from_raw_parts(data, count) });
                }
            }
        }
        nodes
    }

    /// WRITE_REG nodes of flag registers.
    fn flag_writes(&self) -> usize {
        self.nodes()
            .iter()
            .filter(|node| {
                node.kind == abi::NODE_WRITE_REG && node.reg.role == abi::REGISTER_ROLE_FLAG
            })
            .count()
    }

    fn complete(&self) -> bool {
        unsafe { archsem_function_is_complete(self.0) != 0 }
    }

    fn optimize(&self, options: Option<&abi::OptimizeOptions>) -> Result<Function, (i32, String)> {
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_function_optimize(
                self.0,
                options.map_or(ptr::null(), |options| options as *const _),
                &mut out,
                &mut error,
            )
        };
        if status == abi::STATUS_OK {
            Ok(Function(out))
        } else {
            assert!(out.is_null());
            Err((status, message(error)))
        }
    }
}

impl Drop for Function {
    fn drop(&mut self) {
        unsafe { archsem_function_free(self.0) }
    }
}

/// x86-64 at 0x1000:
///   cmp rdi, rsi ; jl L ; add rax, rbx ; ret ; L: sub rax, 1 ; ret
const X86_CHAIN: [u8; 14] = [
    0x48, 0x39, 0xf7, // cmp rdi, rsi
    0x7c, 0x04, // jl 0x1009
    0x48, 0x01, 0xd8, // add rax, rbx
    0xc3, // ret
    0x48, 0x83, 0xe8, 0x01, // sub rax, 1
    0xc3, // ret
];

/// AArch64 at 0x1000:
///   cmp x0, x1 ; b.lt L ; adds x0, x0, x1 ; ret ; L: subs x0, x0, #1 ; ret
fn arm64_chain() -> Vec<u8> {
    [
        0xEB01_001Fu32, // cmp x0, x1
        0x5400_006B,    // b.lt 0x1010
        0xAB01_0000,    // adds x0, x0, x1
        0xD65F_03C0,    // ret
        0xF100_0400,    // subs x0, x0, #1
        0xD65F_03C0,    // ret
    ]
    .iter()
    .flat_map(|word| word.to_le_bytes())
    .collect()
}

fn abi_options(flags: u32) -> abi::OptimizeOptions {
    abi::OptimizeOptions {
        exit_liveness: abi::EXIT_LIVENESS_ABI,
        flags,
        ..options()
    }
}

#[test]
fn abi_liveness_removes_flag_writes_all_written_keeps() {
    let raw = Lifter::new(abi::ARCH_X86_64, 0).function(&X86_CHAIN, 0x1000);
    // cmp, add and sub each write CF PF AF ZF SF OF.
    assert_eq!(raw.flag_writes(), 18);

    // Every written register is live at a return: add's and sub's flags stay,
    // cmp's die except SF and OF, which jl reads.
    let optimized =
        Lifter::new(abi::ARCH_X86_64, abi::LIFTER_OPTIMIZE).function(&X86_CHAIN, 0x1000);
    assert!(optimized.complete());
    assert_eq!(optimized.flag_writes(), 14);
    let unobserved = options_with(abi::OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED);
    assert_eq!(
        raw.optimize(Some(&unobserved)).unwrap().flag_writes(),
        14,
        "AllWritten keeps flags live at the return whatever the fault policy"
    );

    // Status flags are dead at a return under the ABI. x86 RET pops its
    // target, and a load that may fault observes every register under the
    // strict fault policy, so the ABI roots alone change nothing here...
    assert_eq!(
        raw.optimize(Some(&abi_options(0))).unwrap().flag_writes(),
        14
    );
    // ...and with fault-boundary register state unobserved only jl's inputs
    // survive.
    let abi = abi_options(abi::OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED);
    let reoptimized = raw.optimize(Some(&abi)).unwrap();
    assert_eq!(reoptimized.flag_writes(), 2);
    // The input function is not changed.
    assert_eq!(raw.flag_writes(), 18);

    // The same settings apply per lifter and per discovery call.
    let lifter = Lifter::with_optimize(abi::ARCH_X86_64, &abi);
    assert_eq!(lifter.function(&X86_CHAIN, 0x1000).flag_writes(), 2);
    let plain = Lifter::new(abi::ARCH_X86_64, 0);
    let per_call = plain
        .discover(&X86_CHAIN, 0x1000, &discovery(Some(&abi)))
        .unwrap_or_else(|error| panic!("{error:?}"));
    assert_eq!(per_call.flag_writes(), 2);
    // A per-call record overrides the lifter's.
    let overridden = lifter
        .discover(&X86_CHAIN, 0x1000, &discovery(Some(&options())))
        .unwrap_or_else(|error| panic!("{error:?}"));
    assert_eq!(overridden.flag_writes(), 14);
}

fn options_with(flags: u32) -> abi::OptimizeOptions {
    abi::OptimizeOptions { flags, ..options() }
}

#[test]
fn aarch64_abi_liveness_needs_no_fault_assumption() {
    let image = arm64_chain();
    let raw = Lifter::new(abi::ARCH_AARCH64, 0).function(&image, 0x1000);
    assert_eq!(raw.flag_writes(), 12);
    let all_written = raw.optimize(None).unwrap();
    // b.lt reads N and V; adds and subs keep all four at the returns.
    assert_eq!(all_written.flag_writes(), 10);
    // AArch64 RET reads X30 and touches no memory.
    assert_eq!(
        raw.optimize(Some(&abi_options(0))).unwrap().flag_writes(),
        2
    );
}

#[test]
fn explicit_and_per_exit_roots() {
    let raw = Lifter::new(abi::ARCH_X86_64, 0).function(&X86_CHAIN, 0x1000);
    let unobserved = abi::OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED;

    // Only RAX is live at exits: every flag write but jl's inputs dies. The
    // register is named rather than given structurally.
    let rax = CString::new("rax").unwrap();
    let by_name = [register_named(&rax)];
    let explicit = abi::OptimizeOptions {
        flags: unobserved,
        exit_liveness: abi::EXIT_LIVENESS_EXPLICIT,
        live_registers: by_name.as_ptr(),
        live_register_count: by_name.len(),
        ..options()
    };
    assert_eq!(raw.optimize(Some(&explicit)).unwrap().flag_writes(), 2);

    // ZF slices at every exit keep add's and sub's ZF writes.
    let zf = abi::Register {
        cid: 4,
        offset: 0,
        bits: 1,
        bank: 0,
        role: abi::REGISTER_ROLE_FLAG,
        reserved: [0; 6],
        name: ptr::null(),
    };
    let slices = abi::OptimizeOptions {
        exit_liveness: abi::EXIT_LIVENESS_EXPLICIT_SLICES,
        live_registers: &zf,
        live_register_count: 1,
        ..explicit
    };
    assert_eq!(raw.optimize(Some(&slices)).unwrap().flag_writes(), 4);

    // Per exit kind: status flags dead at returns only.
    let roots = [abi::ExitRoots {
        kind: abi::EXIT_ROOTS_ALL_WRITTEN_EXCEPT_STATUS_FLAGS,
        reserved: 0,
        registers: ptr::null(),
        register_count: 0,
    }];
    let per_exit = abi::OptimizeOptions {
        flags: unobserved,
        exit_liveness: abi::EXIT_LIVENESS_PER_EXIT,
        exit_roots: roots.as_ptr(),
        exit_root_count: roots.len(),
        ..options()
    };
    assert_eq!(raw.optimize(Some(&per_exit)).unwrap().flag_writes(), 2);

    // Malformed records are refused.
    let unknown = abi::OptimizeOptions {
        exit_liveness: 99,
        ..options()
    };
    assert_eq!(
        raw.optimize(Some(&unknown)).err().unwrap().0,
        abi::STATUS_INVALID_ARGUMENT
    );
    let too_many = abi::OptimizeOptions {
        exit_root_count: 8,
        ..per_exit
    };
    assert_eq!(
        raw.optimize(Some(&too_many)).err().unwrap().0,
        abi::STATUS_INVALID_ARGUMENT
    );
    let bogus = CString::new("r99").unwrap();
    let bad_name = [register_named(&bogus)];
    let named = abi::OptimizeOptions {
        live_registers: bad_name.as_ptr(),
        ..explicit
    };
    let (status, text) = raw.optimize(Some(&named)).err().unwrap();
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    assert!(text.contains("r99"), "{text}");
}

fn register_named(name: &CStr) -> abi::Register {
    abi::Register {
        name: name.as_ptr() as *const c_char,
        ..abi::Register::NONE
    }
}

#[test]
fn per_exit_call_summary_kills_clobbered_flags_before_a_call() {
    // cmp rdi, rsi ; call 0x2000 ; ret   (the callee is outside the image)
    let image = [
        0x48, 0x39, 0xf7, // cmp rdi, rsi
        0xe8, 0xf8, 0x0f, 0x00, 0x00, // call 0x2000
        0xc3, // ret
    ];
    let raw = Lifter::new(abi::ARCH_X86_64, 0).function(&image, 0x1000);
    let unobserved = abi::OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED;
    // The callee may read the flags: cmp's writes stay.
    assert_eq!(
        raw.optimize(Some(&options_with(unobserved)))
            .unwrap()
            .flag_writes(),
        6
    );
    // Under the ABI they are dead at the call and clobbered by it.
    assert_eq!(
        raw.optimize(Some(&abi_options(unobserved)))
            .unwrap()
            .flag_writes(),
        0
    );
}

#[test]
fn disabled_passes_are_skipped() {
    let raw = Lifter::new(abi::ARCH_X86_64, 0).function(&X86_CHAIN, 0x1000);
    let nothing = abi::OptimizeOptions {
        disabled_fragment_passes: abi::FRAGMENT_PASSES_ALL,
        disabled_function_passes: abi::FUNCTION_PASSES_ALL,
        ..abi_options(abi::OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED)
    };
    let untouched = raw.optimize(Some(&nothing)).unwrap();
    assert_eq!(untouched.nodes().len(), raw.nodes().len());
    assert_eq!(untouched.flag_writes(), 18);

    let no_dce = abi::OptimizeOptions {
        disabled_function_passes: abi::FUNCTION_PASS_REGISTER_DCE,
        ..nothing
    };
    assert_eq!(raw.optimize(Some(&no_dce)).unwrap().flag_writes(), 18);

    let unknown = abi::OptimizeOptions {
        disabled_function_passes: 1 << 30,
        ..options()
    };
    assert_eq!(
        raw.optimize(Some(&unknown)).err().unwrap().0,
        abi::STATUS_INVALID_ARGUMENT
    );
}

#[test]
fn fragment_optimize_copies_with_selected_passes() {
    let lifter = Lifter::new(abi::ARCH_X86_64, 0);
    // xor eax, eax
    let bytes = [0x31, 0xc0];
    let mut fragment = ptr::null_mut();
    let status = unsafe {
        archsem_lift_instruction(
            lifter.0,
            bytes.as_ptr(),
            bytes.len(),
            0x1000,
            &mut fragment,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_OK);
    let count = |fragment: *const FragmentView| {
        let mut count = 0;
        unsafe { archsem_fragment_nodes(fragment, &mut count) };
        count
    };
    let optimize = |options: Option<&abi::OptimizeOptions>| {
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_fragment_optimize(
                fragment,
                options.map_or(ptr::null(), |options| options as *const _),
                &mut out,
                &mut error,
            )
        };
        assert_eq!(status, abi::STATUS_OK, "{}", message(error));
        out
    };
    let none = abi::OptimizeOptions {
        disabled_fragment_passes: abi::FRAGMENT_PASSES_ALL,
        ..options()
    };
    let same = optimize(Some(&none));
    let smaller = optimize(None);
    assert_eq!(count(same), count(fragment));
    assert!(count(smaller) < count(fragment));
    // The copy keeps the instruction facts.
    let info = unsafe { &*archsem_fragment_get_info(smaller) };
    assert_eq!(info.address, 0x1000);
    assert_eq!(info.length, 2);
    assert_eq!(
        unsafe { CStr::from_ptr(info.mnemonic) }.to_str().unwrap(),
        "XOR"
    );
    for owned in [same, smaller, fragment] {
        unsafe { archsem_fragment_free(owned) };
    }
}

#[test]
fn records_from_the_first_abi_revision_are_accepted() {
    assert_eq!(archsem_abi_minor_version(), abi::ABI_MINOR_VERSION);
    // A caller built against the header before `optimize` existed.
    let record = abi::LifterOptions {
        struct_size: abi::LifterOptions::V1_SIZE as u32,
        flags: abi::LIFTER_OPTIMIZE,
        extensions: ptr::null(),
        extension_count: 0,
        // Beyond the caller's struct_size: never read.
        segmentation: u32::MAX,
        reserved: u32::MAX,
        optimize: ptr::dangling(),
    };
    let mut out = ptr::null_mut();
    let status = unsafe {
        archsem_lifter_new_with_options(abi::ARCH_X86_64, &record, &mut out, ptr::null_mut())
    };
    assert_eq!(status, abi::STATUS_OK);
    let lifter = Lifter(out);
    let old = abi::DiscoveryOptions {
        struct_size: abi::DiscoveryOptions::V1_SIZE as u32,
        optimize: ptr::dangling(),
        ..discovery(None)
    };
    let function = lifter
        .discover(&X86_CHAIN, 0x1000, &old)
        .unwrap_or_else(|error| panic!("{error:?}"));
    assert_eq!(function.flag_writes(), 14);
}

#[test]
fn functions_with_indirect_jumps_lift_with_optimization() {
    let lifter = Lifter::new(abi::ARCH_X86_64, abi::LIFTER_OPTIMIZE);
    let abi_lifter = Lifter::with_optimize(
        abi::ARCH_X86_64,
        &abi_options(abi::OPTIMIZE_ASSUME_FAULT_STATE_UNOBSERVED),
    );
    // An import thunk: jmp qword ptr [rip+0x10]
    let thunk = [0xff, 0x25, 0x10, 0x00, 0x00, 0x00];
    // mov rax, rdi ; add rax, 8 ; jmp rax
    let register = [0x48, 0x89, 0xf8, 0x48, 0x83, 0xc0, 0x08, 0xff, 0xe0];
    // cmp edi, 3 ; ja out ; jmp [rip+0] ; out: ret
    let guarded = [
        0x83, 0xff, 0x03, // cmp edi, 3
        0x77, 0x06, // ja 0x100b
        0xff, 0x25, 0x00, 0x00, 0x00, 0x00, // jmp [rip+0]
        0xc3, // ret
    ];
    for image in [&thunk[..], &register[..], &guarded[..]] {
        for lifter in [&lifter, &abi_lifter] {
            let function = match lifter.discover(image, 0x1000, &discovery(None)) {
                Ok(function) => function,
                Err((status, text, _)) => panic!("{image:02x?}: status {status}: {text}"),
            };
            assert!(function.complete());
            let indirect = function.blocks().iter().any(|block| {
                let terminator = &block.terminator;
                terminator.target_count != 0
                    && unsafe {
                        std::slice::from_raw_parts(
                            terminator.targets,
                            terminator.target_count as usize,
                        )
                    }
                    .iter()
                    .any(|target| target.kind == abi::TARGET_INDIRECT)
            });
            assert!(indirect, "{image:02x?}");
        }
    }
}
