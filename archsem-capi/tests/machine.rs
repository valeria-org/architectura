//! Concrete execution through the exported `archsem_machine_*` functions.

use std::ffi::{CStr, CString};
use std::ptr;

use archsem::abi;
use archsem::*;

#[test]
fn apple_amx_generation_five_genlut_and_lookup_use_bound_state() {
    let bind = |m: &Machine, generation| unsafe {
        archsem_machine_bind_apple_amx(m.raw, generation, ptr::null_mut())
    };
    let validation = Machine::new(abi::ARCH_AARCH64, 0);
    for generation in 1..=5 {
        assert_eq!(bind(&validation, generation), abi::STATUS_OK);
    }
    for generation in [0, 6] {
        assert_eq!(bind(&validation, generation), abi::STATUS_INVALID_ARGUMENT);
    }
    for generation in [4, 5] {
        let m = Machine::new(abi::ARCH_AARCH64, 0);
        unsafe { archsem_machine_set_opaque_handler(m.raw, None, ptr::null_mut()) };
        assert_eq!(bind(&m, generation), abi::STATUS_OK);
        let mut pc = 0x1000;
        let mut execute = |word: u32, x0| {
            m.set("x0", x0);
            m.load(pc, &word.to_le_bytes());
            let outcome = m.step();
            assert_eq!(outcome.exit, abi::EXIT_NEXT, "{word:#x}: {outcome:?}");
            pc += 4;
            assert_eq!(m.pc(), pc);
        };
        m.write(0x4000, &[0x5a; 64]);
        let table: Vec<_> = (42_u32..58).flat_map(u32::to_le_bytes).collect();
        m.write(0x4100, &table);
        execute(0x0020_1220, 0); // SET zeroes the AMX state.
        execute(0x0020_1000, (2 << 56) | 0x4000); // LDX X2
        execute(0x0020_1020, (3 << 56) | 0x4100); // LDY Y3
        execute(0x0020_12c0, 0x3860_0000_0020_0000); // generate I32, X0/Y3 -> X2
        execute(0x0020_1040, (2 << 56) | 0x4200); // STX X2
        let mut generated = [0x5a; 64];
        if generation == 4 {
            generated.fill(0);
            generated[..8].fill(0xff);
        }
        assert_eq!(m.read(0x4200, 64), generated, "generation {generation}");
        execute(0x0020_12c0, 0x3960_0000_0020_0000); // lookup U4 -> U32, X0/Y3 -> X2
        execute(0x0020_1040, (2 << 56) | 0x4200);
        assert_eq!(m.read(0x4200, 64), 42_u32.to_le_bytes().repeat(16));
    }
}

struct Lifter(*mut LifterHandle);

impl Lifter {
    fn new(arch: u32) -> Self {
        Self::with_segmentation(arch, abi::SEGMENTATION_FLAT)
    }

    fn with_segmentation(arch: u32, segmentation: u32) -> Self {
        Self::with_options(arch, 0, segmentation)
    }

    fn with_flags(arch: u32, flags: u32) -> Self {
        Self::with_options(arch, flags, abi::SEGMENTATION_FLAT)
    }

    fn with_options(arch: u32, flags: u32, segmentation: u32) -> Self {
        let options = abi::LifterOptions {
            struct_size: std::mem::size_of::<abi::LifterOptions>() as u32,
            flags,
            extensions: ptr::null(),
            extension_count: 0,
            segmentation,
            reserved: 0,
            optimize: ptr::null(),
        };
        let mut out = ptr::null_mut();
        assert_eq!(
            unsafe { archsem_lifter_new_with_options(arch, &options, &mut out, ptr::null_mut()) },
            abi::STATUS_OK
        );
        Self(out)
    }
}

impl Drop for Lifter {
    fn drop(&mut self) {
        unsafe { archsem_lifter_free(self.0) }
    }
}

struct Machine {
    raw: *mut MachineHandle,
    lifter: Lifter,
}

#[derive(Debug)]
struct Outcome {
    exit: u32,
    control: u32,
    address: u64,
    instructions: u64,
    detail: String,
    error_code: Option<u64>,
}

impl Machine {
    fn new(arch: u32, flags: u32) -> Self {
        Self::with_lifter(arch, flags, Lifter::new(arch))
    }

    fn with_lifter(arch: u32, flags: u32, lifter: Lifter) -> Self {
        let mut raw = ptr::null_mut();
        assert_eq!(
            unsafe { archsem_machine_new(arch, flags, &mut raw, ptr::null_mut()) },
            abi::STATUS_OK
        );
        if arch == abi::ARCH_AARCH64 {
            // These fixed-width execution fixtures explicitly model SVE disabled.
            unsafe {
                archsem_machine_set_opaque_handler(raw, Some(non_sve_fixture), ptr::null_mut())
            };
            // V writes may preserve modeled Z storage above the active extent.
            // Give that storage a declared initial value before testing writes.
            let zeros = [0u64; 32];
            for r in 0..32 {
                let name = CString::new(format!("z{r}")).unwrap();
                assert_eq!(
                    unsafe {
                        archsem_machine_set_register(
                            raw,
                            name.as_ptr(),
                            zeros.as_ptr(),
                            zeros.len(),
                            ptr::null_mut(),
                        )
                    },
                    abi::STATUS_OK
                );
            }
        }
        Self { raw, lifter }
    }

    #[allow(dead_code)]
    fn try_set(&self, name: &str, value: u64) -> Result<(), String> {
        let name = CString::new(name).unwrap();
        let mut error = ptr::null_mut();
        let status =
            unsafe { archsem_machine_set_register(self.raw, name.as_ptr(), &value, 1, &mut error) };
        if status == abi::STATUS_OK {
            Ok(())
        } else {
            Err(message(error))
        }
    }

    fn set(&self, name: &str, value: u64) {
        self.try_set(name, value).unwrap();
    }

    fn get_wide(&self, name: &str) -> Result<Vec<u64>, String> {
        let name = CString::new(name).unwrap();
        let mut limbs = [0u64; 8];
        let mut bits = 0u16;
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_machine_get_register(
                self.raw,
                name.as_ptr(),
                limbs.as_mut_ptr(),
                limbs.len(),
                &mut bits,
                &mut error,
            )
        };
        if status != abi::STATUS_OK {
            return Err(message(error));
        }
        Ok(limbs[..usize::from(bits).div_ceil(64)].to_vec())
    }

    fn get(&self, name: &str) -> u64 {
        self.get_wide(name).unwrap()[0]
    }

    fn write(&self, address: u64, bytes: &[u8]) {
        let status = unsafe {
            archsem_machine_write_memory(
                self.raw,
                address,
                bytes.as_ptr(),
                bytes.len(),
                ptr::null_mut(),
            )
        };
        assert_eq!(status, abi::STATUS_OK);
    }

    fn read(&self, address: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0; len];
        let copied =
            unsafe { archsem_machine_read_memory(self.raw, address, out.as_mut_ptr(), len) };
        out.truncate(copied);
        out
    }

    fn load(&self, address: u64, code: &[u8]) {
        self.write(address, code);
        unsafe { archsem_machine_set_pc(self.raw, address) };
    }

    fn outcome(status: i32, error: *mut Error, result: abi::ExecutionResult) -> Outcome {
        assert_eq!(status, abi::STATUS_OK, "{}", message(error));
        Outcome {
            exit: result.exit,
            control: result.control,
            address: result.address,
            instructions: result.instructions,
            detail: unsafe { CStr::from_ptr(result.detail) }
                .to_string_lossy()
                .into_owned(),
            error_code: (result.has_error_code != 0).then_some(result.error_code),
        }
    }

    fn run(&self, max: u64, breakpoints: &[u64]) -> Outcome {
        let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_machine_run(
                self.raw,
                self.lifter.0,
                max,
                breakpoints.as_ptr(),
                breakpoints.len(),
                &mut result,
                &mut error,
            )
        };
        Self::outcome(status, error, result)
    }

    fn step(&self) -> Outcome {
        let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
        let mut error = ptr::null_mut();
        let status =
            unsafe { archsem_machine_step(self.raw, self.lifter.0, &mut result, &mut error) };
        Self::outcome(status, error, result)
    }

    fn pc(&self) -> u64 {
        unsafe { archsem_machine_pc(self.raw) }
    }

    fn register_writes(&self) -> Vec<(String, u64)> {
        let mut count = 0;
        let writes = unsafe { archsem_machine_register_writes(self.raw, &mut count) };
        (0..count)
            .map(|i| unsafe {
                let write = &*writes.add(i);
                (
                    CStr::from_ptr(write.reg.name)
                        .to_string_lossy()
                        .into_owned(),
                    *write.value,
                )
            })
            .collect()
    }

    fn memory_writes(&self) -> Vec<(u64, Vec<u8>)> {
        let mut count = 0;
        let writes = unsafe { archsem_machine_memory_writes(self.raw, &mut count) };
        (0..count)
            .map(|i| unsafe {
                let write = &*writes.add(i);
                (
                    write.address,
                    std::slice::from_raw_parts(write.bytes, write.size as usize).to_vec(),
                )
            })
            .collect()
    }
}

impl Drop for Machine {
    fn drop(&mut self) {
        unsafe { archsem_machine_free(self.raw) }
    }
}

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

#[test]
fn x86_add_updates_registers_and_flags() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.set("rax", u64::MAX);
    machine.set("rbx", 1);
    machine.load(0x1000, &[0x48, 0x01, 0xd8]); // add rax, rbx
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(outcome.control, abi::CONTROL_FALLTHROUGH);
    assert_eq!(outcome.address, 0x1003);
    assert_eq!(outcome.instructions, 1);
    assert_eq!(machine.pc(), 0x1003);
    assert_eq!(machine.get("rax"), 0);
    assert_eq!(machine.get("zf"), 1);
    assert_eq!(machine.get("cf"), 1);
    assert_eq!(machine.get("of"), 0);
    let writes = machine.register_writes();
    assert!(writes.contains(&("rax".to_string(), 0)), "{writes:?}");
}

#[test]
fn x86_subregisters_alias_their_parent() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.set("rax", 0x1122_3344_5566_7788);
    machine.load(
        0x1000,
        &[
            0xb0, 0xff, // mov al, 0xff
            0x88, 0xc4, // mov ah, al
        ],
    );
    assert_eq!(machine.run(2, &[]).exit, abi::EXIT_BUDGET);
    assert_eq!(machine.get("rax"), 0x1122_3344_5566_ffff);
    assert_eq!(machine.get("ax"), 0xffff);
    assert_eq!(machine.get("ah"), 0xff);

    machine.load(0x2000, &[0xb8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1
    machine.step();
    assert_eq!(machine.get("rax"), 1, "32-bit writes zero-extend");

    // Setting a sub-register through the API merges too. Merging into an
    // uninitialized parent leaves its other bits unknown rather than
    // inventing them: the slice reads back, the parent does not.
    machine.set("bl", 0x42);
    assert_eq!(machine.get("bl"), 0x42);
    assert!(machine
        .get_wide("rbx")
        .unwrap_err()
        .contains("partly uninitialized"));
    machine.set("rbx", 0xaaaa_0000);
    machine.set("bh", 0x55);
    assert_eq!(machine.get("rbx"), 0xaaaa_5500);
}

#[test]
fn x86_vector_writes_respect_their_policy() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    enable_simd(&machine);
    let name = |n: &str| CString::new(n).unwrap();
    let set_wide = |reg: &str, limbs: &[u64]| {
        let reg = name(reg);
        let status = unsafe {
            archsem_machine_set_register(
                machine.raw,
                reg.as_ptr(),
                limbs.as_ptr(),
                limbs.len(),
                ptr::null_mut(),
            )
        };
        assert_eq!(status, abi::STATUS_OK);
    };
    set_wide("zmm0", &[1, 2, 3, 4, 5, 6, 7, 8]);
    set_wide("zmm1", &[0x10, 0x20, 0, 0, 0, 0, 0, 0]);
    set_wide("zmm2", &[0x100, 0x200, 0, 0, 0, 0, 0, 0]);
    // por xmm0, xmm1: legacy SSE merges, the upper lanes survive.
    machine.load(0x1000, &[0x66, 0x0f, 0xeb, 0xc1]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(
        machine.get_wide("zmm0").unwrap(),
        [0x11, 0x22, 3, 4, 5, 6, 7, 8]
    );
    // vpor xmm0, xmm1, xmm2: VEX zeroes everything above bit 127.
    machine.load(0x2000, &[0xc5, 0xf1, 0xeb, 0xc2]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(
        machine.get_wide("zmm0").unwrap(),
        [0x110, 0x220, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(machine.get_wide("xmm0").unwrap(), [0x110, 0x220]);
}

#[test]
fn x86_stack_memory_and_a_loop_run_to_a_breakpoint() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    const RETURN: u64 = 0xdead_0000;
    machine.set("rsp", 0x8000);
    // `xor eax, eax` reads eax, so it must hold a value.
    machine.set("rax", 99);
    machine.write(0x8000, &RETURN.to_le_bytes());
    // Sum 5+4+3+2+1 into eax, then return.
    machine.load(
        0x1000,
        &[
            0xb9, 0x05, 0x00, 0x00, 0x00, // mov ecx, 5
            0x31, 0xc0, // xor eax, eax
            0x01, 0xc8, // L: add eax, ecx
            0xff, 0xc9, // dec ecx
            0x75, 0xfa, // jnz L
            0xc3, // ret
        ],
    );
    let outcome = machine.run(1000, &[RETURN]);
    assert_eq!(outcome.exit, abi::EXIT_BREAKPOINT, "{outcome:?}");
    assert_eq!(outcome.control, abi::CONTROL_RETURN);
    assert_eq!(outcome.address, RETURN);
    assert_eq!(outcome.instructions, 2 + 3 * 5 + 1);
    assert_eq!(machine.get("rax"), 15);
    assert_eq!(machine.get("rsp"), 0x8008);

    // Budget exhaustion is its own exit.
    machine.load(0x3000, &[0xeb, 0xfe]); // jmp $
    let outcome = machine.run(10, &[]);
    assert_eq!(outcome.exit, abi::EXIT_BUDGET);
    assert_eq!(outcome.instructions, 10);
}

#[test]
fn x86_push_reports_its_memory_write() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.set("rsp", 0x8000);
    machine.set("rbx", 0x0102_0304_0506_0708);
    machine.load(0x1000, &[0x53]); // push rbx
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(
        machine.memory_writes(),
        [(0x7ff8, vec![8, 7, 6, 5, 4, 3, 2, 1])]
    );
    assert_eq!(machine.read(0x7ff8, 8), [8, 7, 6, 5, 4, 3, 2, 1]);
    assert_eq!(machine.read(0x7ff0, 16).len(), 0, "0x7ff0 is unmapped");
}

#[test]
fn x86_rep_movsb_runs_to_completion_in_one_step() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.write(0x4000, b"abcd");
    machine.write(0x5000, &[0; 4]);
    machine.set("rsi", 0x4000);
    machine.set("rdi", 0x5000);
    machine.set("rcx", 4);
    machine.set("df", 0);
    machine.load(0x1000, &[0xf3, 0xa4]); // rep movsb
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(outcome.address, 0x1002);
    assert_eq!(machine.read(0x5000, 4), b"abcd");
    assert_eq!(machine.get("rcx"), 0);
    assert_eq!(machine.get("rsi"), 0x4004);
}

#[test]
fn faults_leave_only_architecturally_visible_state() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.set("rax", 10);
    machine.set("rdx", 0);
    machine.set("rcx", 0);
    machine.load(0x1000, &[0x48, 0xf7, 0xf1]); // div rcx
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_FAULT, "{outcome:?}");
    assert!(!outcome.detail.is_empty());
    assert_eq!(outcome.address, 0x1000);
    assert_eq!(machine.pc(), 0x1000, "a fault does not advance");
    assert_eq!(machine.get("rax"), 10);

    machine.load(0x2000, &[0x0f, 0x0b]); // ud2
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_FAULT, "{outcome:?}");
}

#[test]
fn invalid_x86_encodings_raise_ud_at_the_instruction() {
    for bytes in [
        &[0xf0, 0x89, 0x18][..],   // lock mov [rax], ebx: MOV is not lockable
        &[0xf0, 0x01, 0xc3],       // lock add ebx, eax: register destination
        &[0xf0, 0x0f, 0xa3, 0x18], // lock bt [rax], ebx: BT is not lockable
        &[0x06],                   // push es: invalid in 64-bit mode
        &[0xd6],                   // salc
        &[0x37],                   // aaa
        &[0x60],                   // pusha
    ] {
        // Followed by mapped code, and with nothing mapped after it: a whole
        // instruction faults at its own address either way, never as a fetch
        // of the following byte.
        for trailing in [&[0x90u8, 0x90][..], &[]] {
            let machine = Machine::new(abi::ARCH_X86_64, 0);
            machine.set("rax", 0x4000);
            machine.set("rbx", 0x1234);
            machine.write(0x4000, &[0; 4]);
            machine.load(0x1000, &[bytes, trailing].concat());
            let outcome = machine.step();
            assert_eq!(outcome.exit, abi::EXIT_FAULT, "{bytes:02x?}: {outcome:?}");
            assert_eq!(outcome.detail, "#UD", "{bytes:02x?}");
            assert_eq!(outcome.address, 0x1000, "{bytes:02x?}");
            assert_eq!(machine.pc(), 0x1000, "{bytes:02x?}");
            assert!(machine.memory_writes().is_empty(), "{bytes:02x?}");
            assert_eq!(machine.read(0x4000, 4), [0; 4], "{bytes:02x?}");
        }
    }
    // An instruction that does continue into unmapped memory is a fetch fault
    // at the first unmapped byte.
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.load(0x1000, &[0xf0, 0x89]);
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_UNMAPPED, "{outcome:?}");
    assert_eq!(outcome.address, 0x1002);
}

#[test]
fn amd_decode_honours_66h_on_64_bit_near_branches() {
    let amd = || {
        Machine::with_lifter(
            abi::ARCH_X86_64,
            0,
            Lifter::with_flags(abi::ARCH_X86_64, abi::LIFTER_X86_AMD_DECODE),
        )
    };
    let jmp = [0x66, 0xe9, 0x10, 0x00, 0x00, 0x00];
    // Intel (the default) ignores 66h: a six-byte JMP rel32.
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.load(0x1000, &jmp);
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(outcome.address, 0x1016);
    // AMD honours it: a four-byte JMP rel16.
    let machine = amd();
    machine.load(0x1000, &jmp);
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(outcome.address, 0x1014);
    // ...which needs only its four bytes, where Intel's needs six.
    let machine = amd();
    machine.load(0x1000, &jmp[..4]);
    assert_eq!(machine.step().address, 0x1014);
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.load(0x1000, &jmp[..4]);
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_UNMAPPED, "{outcome:?}");
    assert_eq!(outcome.address, 0x1004);
    // The new IP is 16 bits: 0x1004 + 0xf000 wraps to 0x0004.
    let machine = amd();
    machine.load(0x1000, &[0x66, 0xe9, 0x00, 0xf0]);
    assert_eq!(machine.step().address, 0x0004);

    // RET pops a two-byte IP under AMD, an eight-byte RIP under Intel.
    for (machine, rip, rsp) in [
        (Machine::new(abi::ARCH_X86_64, 0), 0x5678_0000_1234, 0x8008),
        (amd(), 0x1234, 0x8002),
    ] {
        machine.set("rsp", 0x8000);
        machine.write(0x8000, &0x5678_0000_1234u64.to_le_bytes());
        machine.load(0x1000, &[0x66, 0xc3]);
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
        assert_eq!(outcome.address, rip);
        assert_eq!(machine.get("rsp"), rsp);
    }

    // The personality is x86's; an AArch64 lifter refuses it.
    let options = abi::LifterOptions {
        struct_size: std::mem::size_of::<abi::LifterOptions>() as u32,
        flags: abi::LIFTER_X86_AMD_DECODE,
        extensions: ptr::null(),
        extension_count: 0,
        segmentation: abi::SEGMENTATION_FLAT,
        reserved: 0,
        optimize: ptr::null(),
    };
    let mut out = ptr::null_mut();
    assert_eq!(
        unsafe {
            archsem_lifter_new_with_options(abi::ARCH_AARCH64, &options, &mut out, ptr::null_mut())
        },
        abi::STATUS_INVALID_ARGUMENT
    );
    assert!(out.is_null());
}

#[test]
fn arm64_clrex_exposes_the_monitor_effect_and_requires_an_execution_adapter() {
    for crm in 0..16 {
        let word = 0xd503_305f_u32 | crm << 8;
        let machine = Machine::new(abi::ARCH_AARCH64, 0);
        machine.set("x0", 0x1234);
        machine.write(0x4000, &[0xa5; 8]);
        machine.load(0x1000, &word.to_le_bytes());
        let mut fragment = ptr::null_mut();
        assert_eq!(
            unsafe {
                archsem_lift_instruction(
                    machine.lifter.0,
                    word.to_le_bytes().as_ptr(),
                    4,
                    0x1000,
                    &mut fragment,
                    ptr::null_mut(),
                )
            },
            abi::STATUS_OK
        );
        let mut count = 0;
        let nodes = unsafe { archsem_fragment_nodes(fragment, &mut count) };
        assert_eq!(count, 1);
        let node = unsafe { &*nodes };
        assert_eq!(node.kind, abi::NODE_CLEAR_RESERVATION);
        assert_eq!(node.constant, 0);
        assert_eq!(node.input_count, 0);
        assert_eq!(node.output_count, 0);
        unsafe { archsem_fragment_free(fragment) };
        for outcome in [machine.step(), machine.run(2, &[])] {
            assert_eq!(outcome.exit, abi::EXIT_BOUNDARY, "{outcome:?}");
            assert!(outcome.detail.contains("reservation clear"), "{outcome:?}");
            assert_eq!(outcome.instructions, 0);
            assert_eq!(outcome.address, 0x1000);
            assert_eq!(machine.pc(), 0x1000);
            assert_eq!(machine.get("x0"), 0x1234);
            assert_eq!(machine.read(0x4000, 8), vec![0xa5; 8]);
            assert!(machine.register_writes().is_empty());
            assert!(machine.memory_writes().is_empty());
        }
    }
}

#[test]
fn arm64_udf_immediates_fault_at_the_instruction_without_state_mutation() {
    for immediate in [0u32, 1, 0xff, 0x100, 0x1234, 0x8000, 0xfffe, 0xffff] {
        for run in [false, true] {
            let machine = Machine::new(abi::ARCH_AARCH64, 0);
            for index in 0..31 {
                machine.set(&format!("x{index}"), 0xfedc_ba98_7654_3200 | index);
            }
            for (name, value) in [
                ("sp", 0x8000),
                ("fpcr", 0x01c0_0000),
                ("fpsr", 0x0800_009f),
                ("n", 1),
                ("z", 0),
                ("c", 1),
                ("v", 0),
            ] {
                machine.set(name, value);
            }
            machine.write(0x4000, &[0xa5; 16]);
            let mut code = immediate.to_le_bytes().to_vec();
            code.extend_from_slice(&0xd280_0020u32.to_le_bytes()); // mov x0, #1 must not execute
            machine.load(0x1000, &code);
            let outcome = if run {
                machine.run(2, &[])
            } else {
                machine.step()
            };
            assert_eq!(outcome.exit, abi::EXIT_FAULT, "{outcome:?}");
            assert_eq!(outcome.control, abi::CONTROL_TRAP, "{outcome:?}");
            assert_eq!(outcome.address, 0x1000);
            assert_eq!(machine.pc(), 0x1000);
            assert_eq!(
                outcome.instructions, 0,
                "a faulting instruction does not retire"
            );
            assert!(
                outcome.detail.contains("aarch64.undefined_instruction"),
                "{outcome:?}"
            );
            assert!(machine.register_writes().is_empty());
            assert!(machine.memory_writes().is_empty());
            for index in 0..31 {
                assert_eq!(
                    machine.get(&format!("x{index}")),
                    0xfedc_ba98_7654_3200 | index
                );
            }
            for (name, value) in [
                ("sp", 0x8000),
                ("fpcr", 0x01c0_0000),
                ("fpsr", 0x0800_009f),
                ("n", 1),
                ("z", 0),
                ("c", 1),
                ("v", 0),
            ] {
                assert_eq!(machine.get(name), value);
            }
            assert_eq!(machine.read(0x4000, 16), [0xa5; 16]);
        }
    }
}

#[test]
fn unmapped_memory_and_uninitialized_registers_stop_cleanly() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.set("rax", 7);
    machine.set("rbx", 0x5000);
    machine.load(0x1000, &[0x48, 0x8b, 0x03]); // mov rax, [rbx]
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_UNMAPPED, "{outcome:?}");
    assert_eq!(outcome.address, 0x5000);
    assert_eq!(machine.get("rax"), 7);
    assert_eq!(machine.pc(), 0x1000);
    // Map it and retry.
    machine.write(0x5000, &42u64.to_le_bytes());
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("rax"), 42);

    // Fetching from unmapped memory.
    unsafe { archsem_machine_set_pc(machine.raw, 0x9_0000) };
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_UNMAPPED);
    assert_eq!(outcome.address, 0x9_0000);

    // rdx was never set.
    machine.load(0x2000, &[0x48, 0x89, 0xd0]); // mov rax, rdx
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_BOUNDARY, "{outcome:?}");
    assert!(outcome.detail.contains("rdx"), "{}", outcome.detail);

    let zeroing = Machine::new(abi::ARCH_X86_64, abi::MACHINE_ZERO_REGISTERS);
    zeroing.load(0x2000, &[0x48, 0x89, 0xd0]);
    assert_eq!(zeroing.step().exit, abi::EXIT_NEXT);
    assert_eq!(zeroing.get("rax"), 0);
}

#[test]
fn a_lifted_fragment_executes_directly_and_clones_are_independent() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.set("rax", 2);
    machine.set("rbx", 3);
    let mut fragment = ptr::null_mut();
    let bytes = [0x48, 0x0f, 0xaf, 0xc3]; // imul rax, rbx
    assert_eq!(
        unsafe {
            archsem_lift_instruction(
                machine.lifter.0,
                bytes.as_ptr(),
                bytes.len(),
                0x1000,
                &mut fragment,
                ptr::null_mut(),
            )
        },
        abi::STATUS_OK
    );
    let snapshot = unsafe { archsem_machine_clone(machine.raw) };
    let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
    let status =
        unsafe { archsem_machine_execute(machine.raw, fragment, &mut result, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_OK);
    assert_eq!(result.exit, abi::EXIT_NEXT);
    assert_eq!(result.address, 0x1004);
    assert_eq!(machine.get("rax"), 6);

    // The snapshot still has the old value; read it by structural identity
    // taken from the fragment's own register-read node.
    let mut count = 0;
    let nodes = unsafe { archsem_fragment_nodes(fragment, &mut count) };
    let read_rax = (0..count)
        .map(|i| unsafe { &*nodes.add(i) })
        .find(|node| {
            node.kind == abi::NODE_READ_REG
                && unsafe { CStr::from_ptr(node.reg.name) }.to_bytes() == b"rax"
        })
        .unwrap();
    let mut value = 0u64;
    let mut bits = 0;
    let status = unsafe {
        archsem_machine_get_register_by_id(
            snapshot,
            &read_rax.reg,
            &mut value,
            1,
            &mut bits,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_OK);
    assert_eq!((value, bits), (2, 64));
    unsafe {
        archsem_machine_free(snapshot);
        archsem_fragment_free(fragment);
    }
}

#[test]
fn aarch64_loads_stores_and_branches() {
    let machine = Machine::new(abi::ARCH_AARCH64, 0);
    machine.set("x0", 0x6000);
    machine.set("x1", 3);
    machine.write(0x6000, &[0; 8]);
    let words: [u32; 5] = [
        0xf9000001, // str x1, [x0]
        0xf9400002, // ldr x2, [x0]
        0xd1000421, // sub x1, x1, #1
        0xb5ffffc1, // cbnz x1, -8  (back to the sub)
        0xd65f03c0, // ret
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    machine.set("x30", 0xbeef_0000);
    machine.load(0x1000, &code);
    let outcome = machine.run(100, &[0xbeef_0000]);
    assert_eq!(outcome.exit, abi::EXIT_BREAKPOINT, "{outcome:?}");
    assert_eq!(machine.get("x2"), 3);
    assert_eq!(machine.get("x1"), 0);
    assert_eq!(machine.read(0x6000, 8), 3u64.to_le_bytes());

    // A W-register write zero-extends into X.
    machine.set("x3", u64::MAX);
    machine.load(0x2000, &0x2a0203e3u32.to_le_bytes()); // mov w3, w2
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("x3"), 3);
}

#[test]
fn aarch64_vector_views_alias_and_floating_point_is_a_boundary() {
    let machine = Machine::new(abi::ARCH_AARCH64, 0);
    let q = CString::new("q1").unwrap();
    let limbs = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888];
    unsafe {
        archsem_machine_set_register(machine.raw, q.as_ptr(), limbs.as_ptr(), 2, ptr::null_mut())
    };
    assert_eq!(machine.get("d1"), 0x1111_2222_3333_4444);
    assert_eq!(machine.get("s1"), 0x3333_4444);
    machine.set("s2", 1);
    assert_eq!(
        machine.get_wide("q2").unwrap(),
        [1, 0],
        "narrow writes zero the rest"
    );

    machine.load(0x1000, &0x1e222820u32.to_le_bytes()); // fadd s0, s1, s2
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_BOUNDARY, "{outcome:?}");
    assert_eq!(machine.pc(), 0x1000);
}

#[test]
fn machine_arguments_are_checked() {
    let mut raw = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_machine_new(99, 0, &mut raw, ptr::null_mut()) },
        abi::STATUS_INVALID_ARGUMENT
    );
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    let bogus = CString::new("rzz").unwrap();
    assert_eq!(
        unsafe {
            archsem_machine_set_register(machine.raw, bogus.as_ptr(), &1, 1, ptr::null_mut())
        },
        abi::STATUS_INVALID_ARGUMENT
    );
    let al = CString::new("al").unwrap();
    machine.set("rax", 0);
    assert_eq!(
        unsafe {
            archsem_machine_set_register(machine.raw, al.as_ptr(), &0x100, 1, ptr::null_mut())
        },
        abi::STATUS_INVALID_ARGUMENT,
        "0x100 does not fit AL"
    );
    // An AArch64 lifter cannot drive an x86 machine.
    let arm = Lifter::new(abi::ARCH_AARCH64);
    let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
    assert_eq!(
        unsafe { archsem_machine_step(machine.raw, arm.0, &mut result, ptr::null_mut()) },
        abi::STATUS_INVALID_ARGUMENT
    );
}

/// A minimal handler: binary64 add/mul under round-to-nearest, via the host.
unsafe extern "C" fn host_f64(
    _context: *mut std::ffi::c_void,
    request: *const abi::FpRequest,
    result: *mut u64,
    status: *mut u32,
) -> std::ffi::c_int {
    let request = unsafe { &*request };
    if request.kind != abi::FP_BINARY
        || request.bits != 64
        || request.round != abi::ROUND_NEAREST_EVEN
    {
        return abi::FP_UNSUPPORTED;
    }
    let (a, b) = (
        f64::from_bits(request.operands[0][0]),
        f64::from_bits(request.operands[1][0]),
    );
    let value = match request.op {
        abi::FPOP_ADD => a + b,
        abi::FPOP_MUL => a * b,
        _ => return abi::FP_UNSUPPORTED,
    };
    unsafe {
        *result = value.to_bits();
        // Exact for the operands the test uses.
        *status = 0;
    }
    abi::FP_VALUE_AND_STATUS
}

#[test]
fn floating_point_runs_through_the_callers_handler() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    enable_simd(&machine);
    let set_xmm = |name: &str, value: f64| {
        let name = CString::new(name).unwrap();
        let limbs = [value.to_bits(), 0];
        unsafe {
            archsem_machine_set_register(
                machine.raw,
                name.as_ptr(),
                limbs.as_ptr(),
                2,
                ptr::null_mut(),
            )
        };
    };
    set_xmm("xmm0", 1.5);
    set_xmm("xmm1", 2.25);
    machine.set("mxcsr", 0x1f80); // round to nearest, all exceptions masked
    machine.load(0x1000, &[0xf2, 0x0f, 0x58, 0xc1]); // addsd xmm0, xmm1
    let outcome = machine.step();
    assert_eq!(
        outcome.exit,
        abi::EXIT_BOUNDARY,
        "no handler yet: {outcome:?}"
    );

    unsafe { archsem_machine_set_fp_handler(machine.raw, Some(host_f64), ptr::null_mut()) };
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(f64::from_bits(machine.get_wide("xmm0").unwrap()[0]), 3.75);
    assert_eq!(machine.get("mxcsr"), 0x1f80, "exact: no sticky flags");

    // Round-toward-zero in MXCSR reaches the handler, which declines it.
    machine.set("mxcsr", 0x7f80);
    machine.load(0x2000, &[0xf2, 0x0f, 0x58, 0xc1]);
    assert_eq!(machine.step().exit, abi::EXIT_BOUNDARY);
}

unsafe extern "C" fn fnmul_fp_handler(
    context: *mut std::ffi::c_void,
    request: *const abi::FpRequest,
    result: *mut u64,
    status: *mut u32,
) -> std::ffi::c_int {
    let request = unsafe { &*request };
    let seen = unsafe { &mut *(context as *mut Vec<(u32, u32, u16)>) };
    seen.push((request.kind, request.round, request.bits));
    let a = request.operands[0][0];
    let b = request.operands[1][0];
    let value = match (request.kind, request.op, request.bits) {
        // (1 + ulp)^2 = 1 + 2*ulp + ulp^2: only upward rounding
        // selects the next larger encoding. This oracle uses that exact
        // identity rather than host rounding for the inexact cases below.
        (abi::FP_BINARY, abi::FPOP_MUL, 32) if a == 0x3f80_0001 && b == a => {
            0x3f80_0002 + u64::from(request.round == abi::ROUND_UP)
        }
        (abi::FP_BINARY, abi::FPOP_MUL, 64) if a == 0x3ff0_0000_0000_0001 && b == a => {
            0x3ff0_0000_0000_0002 + u64::from(request.round == abi::ROUND_UP)
        }
        (abi::FP_BINARY, abi::FPOP_MUL, 32) => {
            u64::from((f32::from_bits(a as u32) * f32::from_bits(b as u32)).to_bits())
        }
        (abi::FP_BINARY, abi::FPOP_MUL, 64) => (f64::from_bits(a) * f64::from_bits(b)).to_bits(),
        (abi::FP_UNARY, abi::FPUNOP_NEG, bits @ (32 | 64)) => a ^ (1 << (bits - 1)),
        _ => return abi::FP_UNSUPPORTED,
    };
    unsafe {
        *result = value;
        *status = if request.kind == abi::FP_BINARY {
            abi::FP_STATUS_INEXACT
        } else {
            0
        };
    }
    abi::FP_VALUE_AND_STATUS
}

#[test]
fn aarch64_integer_estimates_execute_all_buckets_preserve_state_and_clear_q0() {
    fn oracle(value: u32, rsqrt: bool) -> u32 {
        let bucket = u64::from(value >> 23);
        if bucket < if rsqrt { 128 } else { 256 } {
            return u32::MAX;
        }
        let r = if rsqrt {
            let a = if bucket < 256 {
                2 * bucket + 1
            } else {
                2 * (bucket & !1) + 2
            };
            // Integer square root of floor((2^28-1)/a), independently of
            // the semantic program's candidate-product binary lifting.
            let target = ((1_u64 << 28) - 1) / a;
            let (mut lo, mut hi) = (0, 65536_u64);
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if mid * mid <= target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo.div_ceil(2)
        } else {
            let d = 2 * bucket + 1;
            ((1 << 19) + d) / (2 * d)
        };
        (r as u32) << 23
    }
    let mut low_patterns = vec![0_u32, 1, 0x007f_ffff, 0x003f_ffff, 0x0055_5555, 0x002a_aaaa];
    low_patterns.extend((0..23).map(|bit| 1 << bit));
    for (base, rsqrt) in [(0x0ea1_c800_u32, false), (0x2ea1_c800, true)] {
        for q in 0..=1 {
            let count = 2_usize << q;
            for first in (0..512_u32).step_by(count) {
                for (rotation, low) in low_patterns.iter().copied().enumerate() {
                    let mut data = 0_u128;
                    let mut expected = 0_u128;
                    for lane in 0..4 {
                        let value = if lane < count {
                            ((first + lane as u32) << 23) | low
                        } else if rotation & 1 == 0 {
                            u32::MAX
                        } else {
                            0
                        };
                        data |= u128::from(value) << (32 * lane);
                        if lane < count {
                            expected |= u128::from(oracle(value, rsqrt)) << (32 * lane);
                        }
                    }
                    for (rd, rn) in [(0, 1), (1, 1), (31, 31), (0, 31)] {
                        for status in [0x125, 0x0800_0125] {
                            let machine = Machine::new(abi::ARCH_AARCH64, 0);
                            for (number, value) in [(0, u128::MAX), (1, data), (31, data)] {
                                let register = CString::new(format!("q{number}")).unwrap();
                                let limbs = [value as u64, (value >> 64) as u64];
                                assert_eq!(
                                    unsafe {
                                        archsem_machine_set_register(
                                            machine.raw,
                                            register.as_ptr(),
                                            limbs.as_ptr(),
                                            2,
                                            ptr::null_mut(),
                                        )
                                    },
                                    abi::STATUS_OK
                                );
                            }
                            machine.set("fpsr", status);
                            let fpcr = if rotation & 1 == 0 {
                                0
                            } else {
                                u32::MAX as u64
                            };
                            machine.set("fpcr", fpcr);
                            for (flag, value) in [("n", 1), ("z", 0), ("c", 1), ("v", 0)] {
                                machine.set(flag, value);
                            }
                            let word = base | (q << 30) | (rn << 5) | rd;
                            machine.load(0x1000, &word.to_le_bytes());
                            let step = machine.step();
                            assert_eq!(step.exit, abi::EXIT_NEXT, "{word:08x}: {step:?}");
                            assert_eq!(
                                machine.get_wide(&format!("q{rd}")).unwrap(),
                                [expected as u64, (expected >> 64) as u64],
                                "{word:08x} first={first} low={low:06x}"
                            );
                            if rd != rn {
                                assert_eq!(
                                    machine.get_wide(&format!("q{rn}")).unwrap(),
                                    [data as u64, (data >> 64) as u64]
                                );
                            }
                            for (flag, value) in [
                                ("n", 1),
                                ("z", 0),
                                ("c", 1),
                                ("v", 0),
                                ("fpsr", status),
                                ("fpcr", fpcr),
                            ] {
                                assert_eq!(machine.get(flag), value);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn aarch64_crc_real_bytes_cover_aliases_zero_registers_and_w_parent_clearing() {
    fn oracle(acc: u32, data: u64, bits: u32, castagnoli: bool) -> u32 {
        let poly = (1_u128 << 32) | if castagnoli { 0x1edc_6f41 } else { 0x04c1_1db7 };
        let mut dividend = (u128::from(acc.reverse_bits()) << bits)
            ^ (u128::from(data.reverse_bits() >> (64 - bits)) << 32);
        for degree in (32..32 + bits).rev() {
            if dividend & (1_u128 << degree) != 0 {
                dividend ^= poly << (degree - 32);
            }
        }
        (dividend as u32).reverse_bits()
    }
    for castagnoli in [false, true] {
        for size in 0..4 {
            let bits = 8 << size;
            let mut samples = vec![
                0,
                1,
                u64::MAX,
                0x8000_0000_0000_0000,
                0x1234_5678_9abc_def0,
                0x0102_0304_0506_0708,
            ];
            samples.extend((0..bits).map(|i| 1_u64 << i));
            for data in samples {
                for (rd, rn, rm) in [
                    (0, 1, 2),
                    (1, 1, 2),
                    (2, 1, 2),
                    (0, 1, 1),
                    (31, 1, 2),
                    (0, 31, 2),
                    (0, 1, 31),
                    (31, 31, 31),
                ] {
                    let initial = [0xfedc_ba98_7654_3210_u64, 0xffff_ffff_1357_9bdf, data];
                    let cell = |n: u32| if n == 31 { 0 } else { initial[n as usize] };
                    let expected = oracle(cell(rn) as u32, cell(rm), bits, castagnoli);
                    let machine = Machine::new(abi::ARCH_AARCH64, 0);
                    for (n, value) in initial.into_iter().enumerate() {
                        machine.set(&format!("x{n}"), value);
                    }
                    machine.set("sp", 0x1234_0000);
                    for (flag, value) in [("n", 1), ("z", 0), ("c", 1), ("v", 1)] {
                        machine.set(flag, value);
                    }
                    machine.set("fpsr", 0x0800_0125);
                    machine.set("fpcr", 0x600000);
                    let word = 0x1ac0_4000_u32
                        | (u32::from(castagnoli) << 12)
                        | (size << 10)
                        | (u32::from(size == 3) << 31)
                        | (rm << 16)
                        | (rn << 5)
                        | rd;
                    machine.load(0x1000, &word.to_le_bytes());
                    let step = machine.step();
                    assert_eq!(step.exit, abi::EXIT_NEXT, "{word:08x}: {step:?}");
                    for n in 0..3 {
                        assert_eq!(
                            machine.get(&format!("x{n}")),
                            if n == rd {
                                u64::from(expected)
                            } else {
                                initial[n as usize]
                            },
                            "{word:08x}/{data:016x}"
                        );
                    }
                    assert_eq!(machine.get("sp"), 0x1234_0000);
                    for (flag, value) in [
                        ("n", 1),
                        ("z", 0),
                        ("c", 1),
                        ("v", 1),
                        ("fpsr", 0x0800_0125),
                        ("fpcr", 0x600000),
                    ] {
                        assert_eq!(machine.get(flag), value);
                    }
                }
            }
        }
    }
}

#[test]
fn aarch64_flag_extensions_execute_truth_tables_masks_rotations_and_zero_sources() {
    fn check(word: u32, old: u64, source: u64, expected: u64) {
        let machine = Machine::new(abi::ARCH_AARCH64, 0);
        machine.set("x0", source);
        machine.set("sp", 0x1234_0000);
        machine.set("fpcr", 0x600000);
        machine.set("fpsr", 0x0800_0125);
        for (index, flag) in ["n", "z", "c", "v"].into_iter().enumerate() {
            machine.set(flag, (old >> (3 - index)) & 1);
        }
        machine.load(0x1000, &word.to_le_bytes());
        let step = machine.step();
        assert_eq!(step.exit, abi::EXIT_NEXT, "{word:08x}: {step:?}");
        let flags = ["n", "z", "c", "v"]
            .into_iter()
            .fold(0, |value, flag| (value << 1) | machine.get(flag));
        assert_eq!(
            flags, expected,
            "{word:08x} old={old:04b} source={source:016x}"
        );
        assert_eq!(machine.get("x0"), source);
        assert_eq!(machine.get("sp"), 0x1234_0000);
        assert_eq!(machine.get("fpcr"), 0x600000);
        assert_eq!(machine.get("fpsr"), 0x0800_0125);
    }
    for old in 0..16 {
        let z = old & 4 != 0;
        let c = old & 2 != 0;
        let v = old & 1 != 0;
        check(0xd500_401f, old, u64::MAX, old ^ 2);
        check(
            0xd500_405f,
            old,
            u64::MAX,
            (u64::from(z || v) << 2) | (u64::from(c && !v) << 1),
        );
        check(
            0xd500_403f,
            old,
            u64::MAX,
            (u64::from(!c && !z) << 3)
                | (u64::from(z && c) << 2)
                | (u64::from(c || z) << 1)
                | u64::from(!c && z),
        );
        for shift in 0..64 {
            for mask in 0..16 {
                for low in [0, 1, 2, 4, 8, 15] {
                    let source = (0xa5a5_5a5a_c3c3_3c30_u64 | low).rotate_left(shift);
                    check(
                        0xba00_0400 | (shift << 15) | mask as u32,
                        old,
                        source,
                        (old & !mask) | (low & mask),
                    );
                }
                check(
                    0xba00_0400 | (shift << 15) | (31 << 5) | mask as u32,
                    old,
                    u64::MAX,
                    old & !mask,
                );
            }
        }
        for (base, bits) in [(0x3a00_080d, 8), (0x3a00_480d, 16)] {
            let mask = (1_u64 << bits) - 1;
            for source in [
                0,
                1,
                mask,
                mask + 1,
                1 << (bits - 1),
                (1 << (bits - 1)) - 1,
                (1 << (bits - 1)) + 1,
                (1 << (bits + 1)) - 1,
                u64::MAX,
                0xffff_ffff_0000_0000,
            ] {
                let n = (source >> (bits - 1)) & 1;
                let z = u64::from(source & mask == 0);
                let v = ((source >> bits) ^ n) & 1;
                check(base, old, source, (n << 3) | (z << 2) | (old & 2) | v);
            }
            check(base | (31 << 5), old, u64::MAX, 4 | (old & 2));
        }
    }
}

#[test]
fn aarch64_saturating_shift_narrows_and_sqshlu_execute_real_encodings() {
    for (base, name) in [
        (0x0f00_9400_u32, "SQSHRN"),
        (0x2f00_9400, "UQSHRN"),
        (0x0f00_9c00, "SQRSHRN"),
        (0x2f00_9c00, "UQRSHRN"),
        (0x2f00_8400, "SQSHRUN"),
        (0x2f00_8c00, "SQRSHRUN"),
        (0x2f00_6400, "SQSHLU"),
    ] {
        let left = name == "SQSHLU";
        for size in 0..if left { 4 } else { 3 } {
            let bits = 8_usize << size;
            let source_bits = if left { bits } else { bits * 2 };
            let source_mask = (1_u128 << source_bits) - 1;
            let result_mask = (1_u128 << bits) - 1;
            let signed_dest = !name.starts_with('U') && !name.contains("SHRUN") && !left;
            let lower = if signed_dest {
                -(1_i128 << (bits - 1))
            } else {
                0
            };
            let upper = if signed_dest {
                (1_i128 << (bits - 1)) - 1
            } else {
                result_mask as i128
            };
            for index in 0..bits {
                let shift = if left { index } else { index + 1 };
                let round = if name.contains("RSH") {
                    1_i128 << (shift - 1)
                } else {
                    0
                };
                let mut samples = vec![
                    0,
                    1,
                    2,
                    source_mask,
                    source_mask - 1,
                    1 << (source_bits - 1),
                    (1 << (source_bits - 1)) - 1,
                ];
                if !left {
                    for edge in [lower, upper, upper + 1, 0] {
                        for delta in [-1_i128, 0, 1] {
                            samples.push((((edge << shift) - round + delta) as u128) & source_mask);
                        }
                    }
                } else {
                    samples.extend([result_mask >> shift, (result_mask >> shift) + 1]);
                }
                for form in 0..3 {
                    if left && bits == 64 && form == 0 {
                        continue;
                    }
                    let high = !left && form == 1;
                    let count = if form == 2 {
                        1
                    } else if left {
                        (64_usize << form) / bits
                    } else {
                        64 / bits
                    };
                    let prefix = match form {
                        0 => 0,
                        1 => 1 << 30,
                        _ => 0x5000_0000,
                    };
                    for first in (0..samples.len()).step_by(count) {
                        let mut data = 0_u128;
                        for lane in 0..128 / source_bits {
                            data |= samples[(first + lane) % samples.len()] << (lane * source_bits);
                        }
                        for (rd, rn) in [(0, 1), (1, 1), (31, 31)] {
                            let old = if rd == rn { data } else { u128::MAX };
                            let mut expected = if high { old & u128::from(u64::MAX) } else { 0 };
                            let mut qc = false;
                            for lane in 0..count {
                                let value = (data >> (lane * source_bits)) & source_mask;
                                let x = if !name.starts_with('U')
                                    && value & (1 << (source_bits - 1)) != 0
                                {
                                    value as i128 - (1_i128 << source_bits)
                                } else {
                                    value as i128
                                };
                                let raw = if left {
                                    x << shift
                                } else {
                                    (x + round) >> shift
                                };
                                let out = raw.clamp(lower, upper);
                                qc |= out != raw;
                                expected |= (out as u128 & result_mask)
                                    << (lane * bits + if high { 64 } else { 0 });
                            }
                            for status in [0x125, 0x0800_0125] {
                                let machine = Machine::new(abi::ARCH_AARCH64, 0);
                                for (number, value) in [(0, old), (1, data), (31, data)] {
                                    let register = CString::new(format!("q{number}")).unwrap();
                                    let limbs = [value as u64, (value >> 64) as u64];
                                    assert_eq!(
                                        unsafe {
                                            archsem_machine_set_register(
                                                machine.raw,
                                                register.as_ptr(),
                                                limbs.as_ptr(),
                                                2,
                                                ptr::null_mut(),
                                            )
                                        },
                                        abi::STATUS_OK
                                    );
                                }
                                machine.set("fpsr", status);
                                let encoded = if left { bits + shift } else { 2 * bits - shift };
                                let word =
                                    base | prefix | ((encoded as u32) << 16) | (rn << 5) | rd;
                                machine.load(0x1000, &word.to_le_bytes());
                                let step = machine.step();
                                assert_eq!(step.exit, abi::EXIT_NEXT, "{word:08x}: {step:?}");
                                assert_eq!(machine.get_wide(&format!("q{rd}")).unwrap(), [expected as u64, (expected >> 64) as u64], "{name} bits={bits} shift={shift} form={form} rd={rd} first={first}");
                                assert_eq!(
                                    machine.get("fpsr"),
                                    status | (u64::from(qc) << 27),
                                    "{name} QC"
                                );
                                if rd != rn {
                                    assert_eq!(
                                        machine.get_wide(&format!("q{rn}")).unwrap(),
                                        [data as u64, (data >> 64) as u64]
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn aarch64_adjusted_shifts_execute_counts_immediates_aliases_and_parent_effects() {
    fn oracle(
        value: u128,
        byte: u8,
        bits: usize,
        signed: bool,
        rounding: bool,
        saturating: bool,
    ) -> (u128, bool) {
        let mask = (1_u128 << bits) - 1;
        let sign = 1_i128 << (bits - 1);
        let x = if signed && value & sign as u128 != 0 {
            value as i128 - (1_i128 << bits)
        } else {
            value as i128
        };
        let shift = i16::from(byte as i8);
        let lower = if signed { -sign } else { 0 };
        let upper = if signed { sign - 1 } else { mask as i128 };
        if shift >= bits as i16 {
            return if saturating && x != 0 {
                ((if x < 0 { lower } else { upper }) as u128 & mask, true)
            } else {
                (0, false)
            };
        }
        let raw = if shift >= 0 {
            x << shift
        } else if -shift > bits as i16 {
            if x < 0 && !rounding {
                -1
            } else {
                0
            }
        } else {
            (x + if rounding { 1_i128 << (-shift - 1) } else { 0 }) >> -shift
        };
        let result = if saturating {
            raw.clamp(lower, upper)
        } else {
            raw
        };
        (result as u128 & mask, saturating && result != raw)
    }
    for (base, u, name) in [
        (0x0e20_5400_u32, 0, "SRSHL"),
        (0x0e20_5400, 1, "URSHL"),
        (0x0e20_4c00, 0, "SQSHL"),
        (0x0e20_4c00, 1, "UQSHL"),
        (0x0e20_5c00, 0, "SQRSHL"),
        (0x0e20_5c00, 1, "UQRSHL"),
    ] {
        let saturating = name.contains('Q');
        for size in 0..4 {
            let bits = 8_usize << size;
            let mask = (1_u128 << bits) - 1;
            let sign = 1_u128 << (bits - 1);
            let samples = [0, 1, 2, sign - 1, sign, sign + 1, mask - 1, mask];
            let boundaries = [
                0,
                1,
                bits - 1,
                bits,
                bits + 1,
                127,
                255,
                254,
                257 - bits,
                256 - bits,
                255 - bits,
                128,
            ];
            for form in 0..3 {
                if size == 3 && form == 0 || !saturating && form == 2 && size != 3 {
                    continue;
                }
                let count = match form {
                    0 => 64 / bits,
                    1 => 128 / bits,
                    _ => 1,
                };
                let prefix = match form {
                    0 => 0,
                    1 => 1 << 30,
                    _ => 0x5000_0000,
                };
                let mut cases = boundaries
                    .iter()
                    .map(|&byte| (false, byte))
                    .collect::<Vec<_>>();
                if matches!(name, "SQSHL" | "UQSHL") {
                    cases.extend((0..bits).map(|shift| (true, shift)));
                }
                for (immediate, byte) in cases {
                    for rotation in 0..8 {
                        let mut data = 0_u128;
                        let mut counts = 0_u128;
                        for lane in 0..128 / bits {
                            data |= (if lane < count {
                                samples[(lane + rotation) % 8]
                            } else {
                                sign
                            }) << (lane * bits);
                            counts |= ((mask & !255) | byte as u128) << (lane * bits);
                        }
                        for (rd, rn, rm) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (31, 31, 31)] {
                            let actual_counts = if rn == rm { data } else { counts };
                            let mut expected = 0_u128;
                            let mut qc = false;
                            for lane in 0..count {
                                let c = if immediate {
                                    byte as u8
                                } else {
                                    (actual_counts >> (lane * bits)) as u8
                                };
                                let (out, saturated) = oracle(
                                    (data >> (lane * bits)) & mask,
                                    c,
                                    bits,
                                    u == 0,
                                    name.contains('R'),
                                    saturating,
                                );
                                expected |= out << (lane * bits);
                                qc |= saturated;
                            }
                            let machine = Machine::new(abi::ARCH_AARCH64, 0);
                            for (number, value) in
                                [(0, u128::MAX), (1, data), (2, counts), (31, data)]
                            {
                                let name = CString::new(format!("q{number}")).unwrap();
                                let limbs = [value as u64, (value >> 64) as u64];
                                assert_eq!(
                                    unsafe {
                                        archsem_machine_set_register(
                                            machine.raw,
                                            name.as_ptr(),
                                            limbs.as_ptr(),
                                            2,
                                            ptr::null_mut(),
                                        )
                                    },
                                    abi::STATUS_OK
                                );
                            }
                            let status = if rotation % 2 == 0 {
                                0x125
                            } else {
                                0x0800_0125
                            };
                            machine.set("fpsr", status);
                            let word = if immediate {
                                0x0f00_7400
                                    | (u << 29)
                                    | (((bits + byte) as u32) << 16)
                                    | (rn << 5)
                                    | rd
                                    | prefix
                            } else {
                                base | (u << 29)
                                    | (size << 22)
                                    | (rm << 16)
                                    | (rn << 5)
                                    | rd
                                    | prefix
                            };
                            machine.load(0x1000, &word.to_le_bytes());
                            let step = machine.step();
                            assert_eq!(step.exit, abi::EXIT_NEXT, "{word:08x}: {step:?}");
                            assert_eq!(machine.get_wide(&format!("q{rd}")).unwrap(), [expected as u64, (expected >> 64) as u64], "{name} bits={bits} form={form} byte={byte} rotation={rotation} rd={rd}");
                            assert_eq!(
                                machine.get("fpsr"),
                                status | (u64::from(qc) << 27),
                                "{name} QC"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn aarch64_unary_and_mixed_saturation_update_qc_and_clear_scalar_parents() {
    for (base, u, name) in [
        (0x0e20_7800_u32, 0, "SQABS"),
        (0x0e20_7800, 1, "SQNEG"),
        (0x0e20_3800, 0, "SUQADD"),
        (0x0e20_3800, 1, "USQADD"),
    ] {
        for size in 0..4 {
            let bits = 8 << size;
            let mask = (1_u128 << bits) - 1;
            let sign = 1_u128 << (bits - 1);
            let samples = [0, 1, 2, sign - 1, sign, sign + 1, mask - 1, mask];
            let signed = |x: u128| {
                if x & sign != 0 {
                    x as i128 - (1_i128 << bits)
                } else {
                    x as i128
                }
            };
            for form in 0..3 {
                if size == 3 && form == 0 {
                    continue;
                }
                let count = match form {
                    0 => 64 / bits,
                    1 => 128 / bits,
                    _ => 1,
                };
                for alias in [false, true] {
                    let rd = if alias { 31 } else { 0 };
                    for rotation in 0..samples.len() {
                        let mut source = 0_u128;
                        let mut old = 0_u128;
                        for lane in 0..128 / bits {
                            source |= if lane < count {
                                samples[(lane + rotation) % samples.len()]
                            } else {
                                sign
                            } << (lane * bits);
                            old |=
                                samples[(lane * 3 + rotation * 5) % samples.len()] << (lane * bits);
                        }
                        if alias {
                            old = source;
                        }
                        let mut expected = 0_u128;
                        let mut saturated = false;
                        for lane in 0..count {
                            let s = (source >> (lane * bits)) & mask;
                            let d = (old >> (lane * bits)) & mask;
                            let (raw, lower, upper) = match name {
                                "SQABS" => (signed(s).abs(), -(sign as i128), sign as i128 - 1),
                                "SQNEG" => (-signed(s), -(sign as i128), sign as i128 - 1),
                                "SUQADD" => {
                                    (s as i128 + signed(d), -(sign as i128), sign as i128 - 1)
                                }
                                "USQADD" => (signed(s) + d as i128, 0, mask as i128),
                                _ => unreachable!(),
                            };
                            let clamped = raw.clamp(lower, upper);
                            saturated |= raw != clamped;
                            expected |= (clamped as u128 & mask) << (lane * bits);
                        }
                        for status in [0x125, 0x0800_0125] {
                            let machine = Machine::new(abi::ARCH_AARCH64, 0);
                            for (number, value) in [(rd, old), (31, source)] {
                                let name = CString::new(format!("q{number}")).unwrap();
                                let limbs = [value as u64, (value >> 64) as u64];
                                assert_eq!(
                                    unsafe {
                                        archsem_machine_set_register(
                                            machine.raw,
                                            name.as_ptr(),
                                            limbs.as_ptr(),
                                            2,
                                            ptr::null_mut(),
                                        )
                                    },
                                    abi::STATUS_OK
                                );
                            }
                            machine.set("fpsr", status);
                            let word = base
                                | (u << 29)
                                | (size << 22)
                                | (31 << 5)
                                | rd
                                | match form {
                                    0 => 0,
                                    1 => 1 << 30,
                                    _ => 0x5000_0000,
                                };
                            machine.load(0x1000, &word.to_le_bytes());
                            let result = machine.step();
                            assert_eq!(result.exit, abi::EXIT_NEXT, "{word:08x}: {result:?}");
                            assert_eq!(
                                machine.get_wide(&format!("q{rd}")).unwrap(),
                                [expected as u64, (expected >> 64) as u64],
                                "{name} bits={bits} form={form} rotation={rotation} alias={alias}"
                            );
                            assert_eq!(
                                machine.get("fpsr"),
                                status | (u64::from(saturated) << 27),
                                "{name} sticky QC"
                            );
                            if !alias {
                                assert_eq!(
                                    machine.get_wide("q31").unwrap(),
                                    [source as u64, (source >> 64) as u64]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn aarch64_difference_and_long_shift_execute_all_arrangements_and_aliases() {
    for (base, long, accumulate) in [
        (0x0e20_7400_u32, false, false),
        (0x0e20_7c00, false, true),
        (0x0e20_7000, true, false),
        (0x0e20_5000, true, true),
        (0x0e20_2400, false, false),
        (0x2e21_3800, true, false),
    ] {
        let fixed_shift = base == 0x2e21_3800;
        for unsigned in [false, true] {
            if fixed_shift && unsigned {
                continue;
            }
            for q in 0..=1 {
                for size in 0..3 {
                    let narrow = 8 << size;
                    let wide = if long { narrow * 2 } else { narrow };
                    let active = if long { 128 } else { 64 << q };
                    let count = active / wide;
                    let offset = if long && q != 0 { count } else { 0 };
                    let mask = (1_u128 << wide) - 1;
                    for (rd, rn, rm) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (31, 31, 31)] {
                        let cells = [
                            (0, [u64::MAX, u64::MAX]),
                            (1, [0x7f80_ffff_0000_01ff, 0x89ab_cdef_fedc_ba98]),
                            (2, [0x807f_0000_ffff_0100, 0x0123_4567_89ab_cdef]),
                            (31, [0xdead_beef_ffff_ffff, 0xfedc_ba98_7654_3210]),
                        ];
                        let value = |number| {
                            let limbs = cells.iter().find(|(n, _)| *n == number).unwrap().1;
                            u128::from(limbs[0]) | (u128::from(limbs[1]) << 64)
                        };
                        let source = |number, lane| {
                            let bits =
                                (value(number) >> (lane * narrow)) & ((1_u128 << narrow) - 1);
                            if !unsigned && (bits & (1_u128 << (narrow - 1))) != 0_u128 {
                                bits as i128 - (1_i128 << narrow)
                            } else {
                                bits as i128
                            }
                        };
                        let mut expected = 0_u128;
                        for lane in 0..count {
                            let difference = if fixed_shift {
                                (source(rn, lane + offset) << narrow) as u128
                            } else if base == 0x0e20_2400 {
                                ((source(rn, lane + offset) - source(rm, lane + offset)) >> 1)
                                    as u128
                            } else {
                                (source(rn, lane + offset) - source(rm, lane + offset))
                                    .unsigned_abs()
                            };
                            let old = if accumulate {
                                (value(rd) >> (lane * wide)) & mask
                            } else {
                                0
                            };
                            expected |= ((old + difference) & mask) << (lane * wide);
                        }
                        let machine = Machine::new(abi::ARCH_AARCH64, 0);
                        for (number, limbs) in cells {
                            let name = CString::new(format!("q{number}")).unwrap();
                            assert_eq!(
                                unsafe {
                                    archsem_machine_set_register(
                                        machine.raw,
                                        name.as_ptr(),
                                        limbs.as_ptr(),
                                        2,
                                        ptr::null_mut(),
                                    )
                                },
                                abi::STATUS_OK
                            );
                        }
                        let fp_status = if q == 0 { 0x11 } else { 0x0800_0011 };
                        machine.set("fpsr", fp_status);
                        let word = base
                            | (u32::from(unsigned) << 29)
                            | (q << 30)
                            | (size << 22)
                            | if fixed_shift { 0 } else { rm << 16 }
                            | (rn << 5)
                            | rd;
                        machine.load(0x1000, &word.to_le_bytes());
                        let result = machine.step();
                        assert_eq!(result.exit, abi::EXIT_NEXT, "{word:08x}: {result:?}");
                        assert_eq!(
                            machine.get_wide(&format!("q{rd}")).unwrap(),
                            [expected as u64, (expected >> 64) as u64],
                            "{word:08x}"
                        );
                        assert_eq!(machine.get("fpsr"), fp_status);
                    }
                }
            }
        }
    }
}

#[test]
fn aarch64_fnmul_resolves_fpcr_rounding_and_writes_full_parent() {
    for (size, bits) in [(0, 32), (1, 64)] {
        for rd in [0, 1, 2, 31] {
            for nep in [0, 4] {
                for (mode, expected_round) in [
                    abi::ROUND_NEAREST_EVEN,
                    abi::ROUND_UP,
                    abi::ROUND_DOWN,
                    abi::ROUND_ZERO,
                ]
                .into_iter()
                .enumerate()
                {
                    // A positive inexact product followed by sign inversion
                    // differs from negating an input before upward rounding.
                    let (a, b, expected) = if bits == 32 {
                        (
                            0x3f80_0001,
                            0x3f80_0001,
                            0xbf80_0002 + u64::from(expected_round == abi::ROUND_UP),
                        )
                    } else {
                        (
                            0x3ff0_0000_0000_0001,
                            0x3ff0_0000_0000_0001,
                            0xbff0_0000_0000_0002 + u64::from(expected_round == abi::ROUND_UP),
                        )
                    };
                    let machine = Machine::new(abi::ARCH_AARCH64, 0);
                    let parent = [
                        if bits == 32 {
                            0x1234_5678_0000_0000 | a
                        } else {
                            a
                        },
                        0x9876_5432_10fe_dcba,
                    ];
                    let q1 = CString::new("q1").unwrap();
                    assert_eq!(
                        unsafe {
                            archsem_machine_set_register(
                                machine.raw,
                                q1.as_ptr(),
                                parent.as_ptr(),
                                2,
                                ptr::null_mut(),
                            )
                        },
                        abi::STATUS_OK
                    );
                    machine.set("q2", b);
                    machine.set("fpcr", ((mode as u64) << 22) | nep);
                    let word = 0x1e22_8820_u32 | (size << 22) | rd;
                    machine.load(0x1000, &word.to_le_bytes());
                    assert_eq!(machine.step().exit, abi::EXIT_BOUNDARY);
                    let mut seen = Vec::<(u32, u32, u16)>::new();
                    let mut opaque = Vec::<String>::new();
                    unsafe {
                        archsem_machine_set_fp_handler(
                            machine.raw,
                            Some(fnmul_fp_handler),
                            (&mut seen as *mut Vec<_>).cast(),
                        );
                        archsem_machine_set_opaque_handler(
                            machine.raw,
                            Some(afp_guest),
                            (&mut opaque as *mut Vec<_>).cast(),
                        );
                    }
                    let outcome = machine.step();
                    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
                    let full = machine.get_wide(&format!("q{rd}")).unwrap();
                    assert_eq!(
                        full[0],
                        expected
                            | if nep != 0 && bits == 32 {
                                parent[0] & 0xffff_ffff_0000_0000
                            } else {
                                0
                            }
                    );
                    assert_eq!(full[1], if nep != 0 { parent[1] } else { 0 });
                    assert_eq!(seen[0], (abi::FP_BINARY, expected_round, bits));
                    assert_eq!(seen[1].0, abi::FP_UNARY);
                    assert_eq!(
                        opaque,
                        ["aarch64.fp.round.controls", "aarch64.fnmul.effects"]
                    );
                }
            }
        }
    }
}

#[test]
fn aarch64_limited_order_memory_preserves_contract_and_stops_without_region_model() {
    for (base, width, load) in [
        (0x88df_7c00_u32, 32, true),
        (0xc8df_7c00, 64, true),
        (0x08df_7c00, 8, true),
        (0x48df_7c00, 16, true),
        (0x889f_7c00, 32, false),
        (0xc89f_7c00, 64, false),
        (0x089f_7c00, 8, false),
        (0x489f_7c00, 16, false),
    ] {
        for offset in [0_i32] {
            for (rd, rn) in [(0, 1), (1, 1), (31, 1), (0, 31)] {
                let machine = Machine::new(abi::ARCH_AARCH64, 0);
                machine.set("x0", u64::MAX);
                machine.set("x1", 0x4000);
                machine.set("sp", 0x4000);
                machine.write(0x3e00, &[0x55; 1024]);
                let word = base | ((offset as u32 & 511) << 12) | (rn << 5) | rd;
                machine.load(0x1000, &word.to_le_bytes());
                let mut fragment = ptr::null_mut();
                assert_eq!(
                    unsafe {
                        archsem_lift_instruction(
                            machine.lifter.0,
                            word.to_le_bytes().as_ptr(),
                            4,
                            0x1000,
                            &mut fragment,
                            ptr::null_mut(),
                        )
                    },
                    abi::STATUS_OK
                );
                let mut count = 0;
                let nodes = unsafe { archsem_fragment_nodes(fragment, &mut count) };
                let accesses: Vec<_> = (0..count)
                    .map(|i| unsafe { &*nodes.add(i) })
                    .filter(|node| {
                        node.kind
                            == if load {
                                abi::NODE_LOAD
                            } else {
                                abi::NODE_STORE
                            }
                    })
                    .collect();
                assert_eq!(accesses.len(), 1);
                assert_eq!(accesses[0].memory.data_bits, width);
                assert_eq!(accesses[0].memory.privilege, abi::MEMORY_PRIVILEGE_CURRENT);
                let detail = unsafe { CStr::from_ptr(accesses[0].memory.detail) }
                    .to_str()
                    .unwrap();
                assert!(
                    // LDLAR sets the access descriptor's acquire bit for every Rt.
                    detail.contains(if load {
                        "AcquireLimitedRegion"
                    } else {
                        "ReleaseLimitedRegion"
                    }),
                    "{detail}"
                );
                unsafe {
                    archsem_fragment_free(fragment);
                }
                let outcome = machine.step();
                assert_eq!(outcome.exit, abi::EXIT_BOUNDARY, "{outcome:?}");
                assert!(
                    outcome.detail.contains("limited-region ordering"),
                    "{outcome:?}"
                );
                assert_eq!(machine.get("x0"), u64::MAX);
                assert_eq!(machine.get("x1"), 0x4000);
                assert_eq!(machine.get("sp"), 0x4000);
                assert_eq!(machine.read(0x3e00, 1024), vec![0x55; 1024]);
                assert!(machine.memory_writes().is_empty());
            }
        }
    }
}

#[test]
fn aarch64_unprivileged_memory_preserves_lifted_policy_and_stops_without_permissions() {
    for (base, width, load) in [
        (0xb840_0800_u32, 32, true),
        (0xf840_0800, 64, true),
        (0x3840_0800, 8, true),
        (0x7840_0800, 16, true),
        (0x38c0_0800, 8, true),
        (0x3880_0800, 8, true),
        (0x78c0_0800, 16, true),
        (0x7880_0800, 16, true),
        (0xb880_0800, 32, true),
        (0xb800_0800, 32, false),
        (0xf800_0800, 64, false),
        (0x3800_0800, 8, false),
        (0x7800_0800, 16, false),
    ] {
        for offset in [-256_i32, -1, 0, 255] {
            for (rd, rn) in [(0, 1), (1, 1), (31, 1), (0, 31)] {
                let machine = Machine::new(abi::ARCH_AARCH64, 0);
                machine.set("x0", u64::MAX);
                machine.set("x1", 0x4000);
                machine.set("sp", 0x4000);
                machine.write(0x3e00, &[0x55; 1024]);
                let word = base | ((offset as u32 & 511) << 12) | (rn << 5) | rd;
                machine.load(0x1000, &word.to_le_bytes());
                let mut fragment = ptr::null_mut();
                assert_eq!(
                    unsafe {
                        archsem_lift_instruction(
                            machine.lifter.0,
                            word.to_le_bytes().as_ptr(),
                            4,
                            0x1000,
                            &mut fragment,
                            ptr::null_mut(),
                        )
                    },
                    abi::STATUS_OK
                );
                let mut count = 0;
                let nodes = unsafe { archsem_fragment_nodes(fragment, &mut count) };
                let accesses: Vec<_> = (0..count)
                    .map(|i| unsafe { &*nodes.add(i) })
                    .filter(|node| {
                        node.kind
                            == if load {
                                abi::NODE_LOAD
                            } else {
                                abi::NODE_STORE
                            }
                    })
                    .collect();
                assert_eq!(accesses.len(), 1);
                assert_eq!(accesses[0].memory.data_bits, width);
                assert_eq!(
                    accesses[0].memory.privilege,
                    abi::MEMORY_PRIVILEGE_UNPRIVILEGED
                );
                unsafe {
                    archsem_fragment_free(fragment);
                }
                let outcome = machine.step();
                assert_eq!(outcome.exit, abi::EXIT_BOUNDARY, "{outcome:?}");
                assert!(outcome.detail.contains("memory privilege"), "{outcome:?}");
                assert_eq!(machine.get("x0"), u64::MAX);
                assert_eq!(machine.get("x1"), 0x4000);
                assert_eq!(machine.get("sp"), 0x4000);
                assert_eq!(machine.read(0x3e00, 1024), vec![0x55; 1024]);
                assert!(machine.memory_writes().is_empty());
            }
        }
    }
}

#[test]
fn aarch64_scalar_fcvtxn_rounds_odd_and_merges_destination_parent() {
    struct Conversion {
        input: u64,
        output: u64,
        calls: usize,
    }
    unsafe extern "C" fn convert(
        context: *mut std::ffi::c_void,
        request: *const abi::FpRequest,
        result: *mut u64,
        _status: *mut u32,
    ) -> std::ffi::c_int {
        let request = unsafe { &*request };
        let conversion = unsafe { &mut *(context as *mut Conversion) };
        if request.kind != abi::FP_CONVERT
            || request.round != abi::ROUND_ODD
            || request.bits != 64
            || request.result_bits != 32
            || request.operand_count != 1
            || request.operands[0][0] != conversion.input
        {
            return abi::FP_UNSUPPORTED;
        }
        conversion.calls += 1;
        unsafe {
            *result = conversion.output;
        }
        abi::FP_VALUE
    }
    for (input, output) in [
        (0x3ff0_0000_0000_0000, 0x3f80_0000),
        (0x3ff0_0000_1000_0000, 0x3f80_0001),
        (0x8000_0000_0000_0000, 0x8000_0000),
        (1, 1),
        (0x8000_0000_0000_0001, 0x8000_0001),
        (0x7fef_ffff_ffff_ffff, 0x7f7f_ffff),
        (0x7ff0_0000_0000_0000, 0x7f80_0000),
    ] {
        for rd in [0, 1, 31] {
            for mode in 0..4_u64 {
                for nep in [0, 4] {
                    let machine = Machine::new(abi::ARCH_AARCH64, 0);
                    let source = [input, 0x1122_3344_5566_7788];
                    let before = if rd == 1 {
                        source
                    } else {
                        [0xaabb_ccdd_eeff_9876, 0xfedc_ba98_7654_3210]
                    };
                    for (reg, value) in [(1, source), (rd, before)] {
                        let name = CString::new(format!("q{reg}")).unwrap();
                        assert_eq!(
                            unsafe {
                                archsem_machine_set_register(
                                    machine.raw,
                                    name.as_ptr(),
                                    value.as_ptr(),
                                    2,
                                    ptr::null_mut(),
                                )
                            },
                            abi::STATUS_OK
                        );
                    }
                    let fpcr = (mode << 22) | nep | 2;
                    machine.set("fpcr", fpcr);
                    machine.set("fpsr", 0x0800_0125);
                    for (flag, value) in [("n", 1), ("z", 0), ("c", 1), ("v", 0)] {
                        machine.set(flag, value);
                    }
                    let word = 0x7e61_6820_u32 | rd;
                    machine.load(0x1000, &word.to_le_bytes());
                    assert_eq!(machine.step().exit, abi::EXIT_BOUNDARY);
                    assert_eq!(machine.get_wide(&format!("q{rd}")).unwrap(), before);
                    let mut conversion = Conversion {
                        input,
                        output,
                        calls: 0,
                    };
                    unsafe {
                        archsem_machine_set_fp_handler(
                            machine.raw,
                            Some(convert),
                            (&mut conversion as *mut Conversion).cast(),
                        );
                    }
                    // Without the FP-state marker handler the boundary still
                    // precedes the complete destination write.
                    assert_eq!(machine.step().exit, abi::EXIT_BOUNDARY);
                    assert_eq!(machine.get_wide(&format!("q{rd}")).unwrap(), before);
                    let mut opaque = Vec::<String>::new();
                    unsafe {
                        archsem_machine_set_opaque_handler(
                            machine.raw,
                            Some(afp_guest),
                            (&mut opaque as *mut Vec<_>).cast(),
                        );
                    }
                    let outcome = machine.step();
                    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
                    assert_eq!(
                        machine.get_wide(&format!("q{rd}")).unwrap(),
                        [
                            output
                                | if nep != 0 {
                                    before[0] & 0xffff_ffff_0000_0000
                                } else {
                                    0
                                },
                            if nep != 0 { before[1] } else { 0 },
                        ]
                    );
                    if rd != 1 {
                        assert_eq!(machine.get_wide("q1").unwrap(), source);
                    }
                    assert_eq!(machine.get("fpcr"), fpcr);
                    assert_eq!(machine.get("fpsr"), 0x0800_0125);
                    for (flag, value) in [("n", 1), ("z", 0), ("c", 1), ("v", 0)] {
                        assert_eq!(machine.get(flag), value);
                    }
                    assert_eq!(conversion.calls, 2);
                    assert_eq!(
                        opaque,
                        ["aarch64.fp.round.controls", "aarch64.fcvtxn.scalar.effects"]
                    );
                }
            }
        }
    }
}

#[test]
fn arm_fp_control_status_and_mode_names_have_exact_architectural_widths() {
    let machine = Machine::new(abi::ARCH_AARCH64, 0);
    machine.set("fpcr", 0x1234);
    machine.set("fpsr", 0x5678);
    machine.set("fpmr", u64::MAX);
    assert_eq!(machine.get("fpcr"), 0x1234);
    assert_eq!(machine.get("fpsr"), 0x5678);
    assert_eq!(machine.get("fpmr"), u64::MAX);
    assert!(machine.try_set("fpcr:64", 1).is_err());
    assert!(machine.try_set("fpsr:64", 1).is_err());
}

unsafe fn fixture_write_extent(call: &abi::OpaqueCall, outputs: *const *mut u64) -> bool {
    if unsafe { CStr::from_ptr(call.name) }.to_bytes() != b"aarch64.simd.write_extent" {
        return false;
    }
    assert_eq!(call.output_count, 1);
    unsafe {
        **outputs = 128;
    }
    true
}
unsafe extern "C" fn non_sve_fixture(
    _: *mut std::ffi::c_void,
    call: *const abi::OpaqueCall,
    outputs: *const *mut u64,
) -> std::ffi::c_int {
    i32::from(unsafe { fixture_write_extent(&*call, outputs) })
}
unsafe extern "C" fn fake_cpuid(
    context: *mut std::ffi::c_void,
    call: *const abi::OpaqueCall,
    outputs: *const *mut u64,
) -> std::ffi::c_int {
    let call = unsafe { &*call };
    if unsafe { fixture_write_extent(call, outputs) } {
        return 1;
    }
    let seen = unsafe { &mut *(context as *mut Vec<String>) };
    seen.push(
        unsafe { CStr::from_ptr(call.name) }
            .to_string_lossy()
            .into_owned(),
    );
    for i in 0..call.output_count as usize {
        unsafe { **outputs.add(i) = 0x4141_0000 + i as u64 };
    }
    1
}
/// `fake_cpuid` for a guest with FEAT_AFP outside Streaming SVE mode: the
/// effective FPCR controls (AH, IsMerging, FIZ) are the raw AH, NEP and FIZ.
unsafe extern "C" fn afp_guest(
    context: *mut std::ffi::c_void,
    call: *const abi::OpaqueCall,
    outputs: *const *mut u64,
) -> std::ffi::c_int {
    let result = unsafe { fake_cpuid(context, call, outputs) };
    let call = unsafe { &*call };
    if unsafe { CStr::from_ptr(call.name) }.to_bytes() == b"aarch64.fp.round.controls" {
        assert_eq!((call.argument_count, call.output_count), (1, 1));
        let fpcr = unsafe { **call.arguments };
        unsafe { **outputs = ((fpcr >> 1) & 3) | ((fpcr & 1) << 2) };
    }
    result
}

#[test]
fn opaque_operations_run_through_the_callers_handler() {
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.set("rax", 0);
    machine.set("rcx", 0);
    machine.set("rbx", 0);
    machine.set("rdx", 0);
    machine.load(0x1000, &[0x0f, 0xa2]); // cpuid
    let first = machine.step();
    assert_eq!(first.exit, abi::EXIT_BOUNDARY, "{first:?}");

    let mut seen: Vec<String> = Vec::new();
    unsafe {
        archsem_machine_set_opaque_handler(
            machine.raw,
            Some(fake_cpuid),
            &mut seen as *mut Vec<String> as *mut _,
        )
    };
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_BOUNDARY, "{outcome:?}");
    assert!(outcome.detail.contains("fence contract"), "{outcome:?}");
    assert!(
        seen.is_empty(),
        "CPUID was invoked before admission: {seen:?}"
    );
    assert_eq!(machine.pc(), 0x1000);
    assert_eq!(machine.get("rbx"), 0);

    machine.load(0x2000, &[0x0f, 0x33]); // rdpmc
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(seen, ["x86.rdpmc"]);
    assert_eq!(machine.get("rax"), 0x4141_0000);
    assert_eq!(machine.get("rdx"), 0);
}

#[test]
fn aarch64_q0_vector_writes_clear_the_upper_half() {
    // add v0.8b, v1.8b, v2.8b: a 64-bit arrangement of the 128-bit registers.
    let machine = Machine::new(abi::ARCH_AARCH64, 0);
    let set_q = |name: &str, limbs: [u64; 2]| {
        let name = CString::new(name).unwrap();
        let status = unsafe {
            archsem_machine_set_register(
                machine.raw,
                name.as_ptr(),
                limbs.as_ptr(),
                2,
                ptr::null_mut(),
            )
        };
        assert_eq!(status, abi::STATUS_OK);
    };
    set_q("q0", [u64::MAX, u64::MAX]);
    set_q("q1", [0x0101_0101_0101_0101, 0xdead_beef]);
    set_q("q2", [0x0202_0202_0202_02ff, 0xfeed_face]);
    machine.load(0x1000, &0x0e228420u32.to_le_bytes());
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(
        machine.get_wide("q0").unwrap(),
        [0x0303_0303_0303_0300, 0],
        "per-lane add (0x01 + 0xff wraps), upper half cleared"
    );
}

/// Real encodings for the lane-indexed MOV aliases, by-element integer
/// multiplies, and vector CLS.  Every source lane holds a distinct value, so
/// reading the wrong lane (or the scalar program for a vector form) is visible.
#[test]
fn aarch64_lane_aliases_by_element_multiplies_and_vector_cls_use_the_named_lanes() {
    fn mask(bits: u32) -> u128 {
        if bits == 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        }
    }
    fn lane(value: u128, bits: u32, index: u32) -> u128 {
        (value >> (bits * index)) & mask(bits)
    }
    fn sext(value: u128, bits: u32) -> i128 {
        ((value << (128 - bits)) as i128) >> (128 - bits)
    }
    fn pack(bits: u32, lanes: impl IntoIterator<Item = u128>) -> u128 {
        lanes
            .into_iter()
            .enumerate()
            .fold(0, |acc, (i, v)| acc | (v & mask(bits)) << (bits * i as u32))
    }
    fn cls(value: u128, bits: u32) -> u128 {
        let value = value & mask(bits);
        let folded = if value >> (bits - 1) & 1 == 1 {
            !value & mask(bits)
        } else {
            value
        };
        let leading = if folded == 0 {
            bits
        } else {
            bits - 1 - (127 - folded.leading_zeros())
        };
        u128::from(leading - 1)
    }
    const Q0: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    const Q1: u128 = 0xf0e1_d2c3_b4a5_9687_7869_5a4b_3c2d_1e0f;
    const Q2: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
    const Q4: u128 = 0x2222_3333_4444_5555_1111_1111_1111_1111;
    const Q5: u128 = 0x0f1e_2d3c_4b5a_6978_8796_a5b4_c3d2_e1f0;
    let run = |word: u32| {
        let machine = Machine::new(abi::ARCH_AARCH64, 0);
        for (number, value) in [(0, Q0), (1, Q1), (2, Q2), (3, u128::MAX), (4, Q4), (5, Q5)] {
            let name = CString::new(format!("q{number}")).unwrap();
            let limbs = [value as u64, (value >> 64) as u64];
            let status = unsafe {
                archsem_machine_set_register(
                    machine.raw,
                    name.as_ptr(),
                    limbs.as_ptr(),
                    2,
                    ptr::null_mut(),
                )
            };
            assert_eq!(status, abi::STATUS_OK);
        }
        machine.set("x0", u64::MAX);
        machine.set("x1", 0x0000_0fff_ffff_ffff);
        machine.load(0x1000, &word.to_le_bytes());
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_NEXT, "{word:#010x}: {outcome:?}");
        machine
    };
    let q = |machine: &Machine, name: &str| {
        let limbs = machine.get_wide(name).unwrap();
        u128::from(limbs[0]) | u128::from(limbs[1]) << 64
    };

    // MOV aliases of UMOV: zero-extended source lane in the GP register.
    assert_eq!(
        run(0x4e18_3c20).get("x0") as u128,
        lane(Q1, 64, 1),
        "mov x0, v1.d[1]"
    );
    assert_eq!(
        run(0x0e14_3c20).get("x0") as u128,
        lane(Q1, 32, 2),
        "mov w0, v1.s[2]"
    );
    // MOV aliases of scalar DUP: the lane, rest of the Q register cleared.
    for (word, name, expected) in [
        (0x5e18_0484_u32, "mov d4, v4.d[1]", ("q4", lane(Q4, 64, 1))),
        (0x5e1c_04a3, "mov s3, v5.s[3]", ("q3", lane(Q5, 32, 3))),
        (0x5e1a_04a3, "mov h3, v5.h[6]", ("q3", lane(Q5, 16, 6))),
        (0x5e13_04a3, "mov b3, v5.b[9]", ("q3", lane(Q5, 8, 9))),
    ] {
        assert_eq!(q(&run(word), expected.0), expected.1, "{name}");
    }

    // Vector MUL/MLA: by-element forms broadcast Vm.T[i].
    let mul = |bits: u32, lanes: u32, index: Option<u32>| {
        pack(
            bits,
            (0..lanes).map(|i| lane(Q1, bits, i).wrapping_mul(lane(Q2, bits, index.unwrap_or(i)))),
        )
    };
    assert_eq!(
        q(&run(0x0fa2_8020), "q0"),
        mul(32, 2, Some(1)),
        "mul v0.2s, v1.2s, v2.s[1]"
    );
    assert_eq!(
        q(&run(0x4f52_8820), "q0"),
        mul(16, 8, Some(5)),
        "mul v0.8h, v1.8h, v2.h[5]"
    );
    assert_eq!(
        q(&run(0x4ea2_9c20), "q0"),
        mul(32, 4, None),
        "mul v0.4s, v1.4s, v2.4s"
    );
    assert_eq!(
        q(&run(0x6fa2_0820), "q0"),
        pack(
            32,
            (0..4).map(|i| lane(Q0, 32, i) + lane(mul(32, 4, Some(3)), 32, i))
        ),
        "mla v0.4s, v1.4s, v2.s[3]"
    );

    // Widening multiply-accumulate by element: (word, wide bits, lanes, high,
    // signed, subtract).
    for (word, name, wide, lanes, high, signed, subtract, index) in [
        (
            0x0f62_2820_u32,
            "smlal v0.4s, v1.4h, v2.h[6]",
            32,
            4,
            false,
            true,
            false,
            6,
        ),
        (
            0x6fa2_2820,
            "umlal2 v0.2d, v1.4s, v2.s[3]",
            64,
            2,
            true,
            false,
            false,
            3,
        ),
        (
            0x0fa2_6020,
            "smlsl v0.2d, v1.2s, v2.s[1]",
            64,
            2,
            false,
            true,
            true,
            1,
        ),
        (
            0x6f72_6820,
            "umlsl2 v0.4s, v1.8h, v2.h[7]",
            32,
            4,
            true,
            false,
            true,
            7,
        ),
    ] {
        let narrow = wide / 2;
        let extend = |v: u128| {
            if signed {
                sext(v, narrow) as u128
            } else {
                v
            }
        };
        let expected = pack(
            wide,
            (0..lanes).map(|i| {
                let source = if high { i + lanes } else { i };
                let product =
                    extend(lane(Q1, narrow, source)).wrapping_mul(extend(lane(Q2, narrow, index)));
                let old = lane(Q0, wide, i);
                if subtract {
                    old.wrapping_sub(product)
                } else {
                    old.wrapping_add(product)
                }
            }),
        );
        assert_eq!(q(&run(word), "q0"), expected, "{name}");
    }

    // Vector CLS counts per lane; Q=0 clears the upper half.
    for (word, name, bits, lanes) in [
        (0x4ea0_4820_u32, "cls v0.4s, v1.4s", 32, 4),
        (0x4e60_4820, "cls v0.8h, v1.8h", 16, 8),
        (0x0e20_4820, "cls v0.8b, v1.8b", 8, 8),
    ] {
        let expected = pack(bits, (0..lanes).map(|i| cls(lane(Q1, bits, i), bits)));
        assert_eq!(q(&run(word), "q0"), expected, "{name}");
    }
    // Scalar CLS is unchanged: x1 = 0x0000_0fff_ffff_ffff has 19 redundant sign bits.
    assert_eq!(run(0xdac0_1420).get("x0"), 19, "cls x0, x1");
}

#[test]
fn aarch64_replicate_loads_roll_back_on_a_later_unmapped_element() {
    for (opcode, count) in [(0x0d60_c000_u32, 2), (0x0d40_e000, 3), (0x0d60_e000, 4)] {
        for mapped in 1..=count {
            let machine = Machine::new(abi::ARCH_AARCH64, 0);
            machine.set("x5", 0x4000);
            for offset in 0..count {
                let name = CString::new(format!("q{}", (31 + offset) % 32)).unwrap();
                let old = [u64::MAX, u64::MAX];
                assert_eq!(
                    unsafe {
                        archsem_machine_set_register(
                            machine.raw,
                            name.as_ptr(),
                            old.as_ptr(),
                            2,
                            ptr::null_mut(),
                        )
                    },
                    abi::STATUS_OK
                );
            }
            let bytes = [0x81, 0x42, 0x23, 0x14];
            machine.write(0x4000, &bytes[..mapped]);
            // LDnR {V31.8B, V0.8B, ...}, [X5], #n.
            machine.load(
                0x1000,
                &(opcode | 0x009f_0000 | (5 << 5) | 31).to_le_bytes(),
            );
            let outcome = machine.step();
            if mapped < count {
                assert_eq!(outcome.exit, abi::EXIT_UNMAPPED, "{outcome:?}");
                assert_eq!(machine.pc(), 0x1000);
                assert_eq!(machine.get("x5"), 0x4000);
                assert!(machine.register_writes().is_empty());
                for offset in 0..count {
                    assert_eq!(
                        machine
                            .get_wide(&format!("q{}", (31 + offset) % 32))
                            .unwrap(),
                        [u64::MAX, u64::MAX]
                    );
                }
            } else {
                assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
                assert_eq!(machine.pc(), 0x1004);
                assert_eq!(machine.get("x5"), 0x4000 + count as u64);
                for (offset, &byte) in bytes[..count].iter().enumerate() {
                    assert_eq!(
                        machine
                            .get_wide(&format!("q{}", (31 + offset) % 32))
                            .unwrap(),
                        [u64::from(byte) * 0x0101_0101_0101_0101, 0]
                    );
                }
            }
        }
    }
}

#[test]
fn aarch64_acquire_release_accesses_execute_at_the_transfer_width() {
    for size in 0..4 {
        let width = 1_usize << size;
        for load in [false, true] {
            for (base, base_name) in [(5, "x5"), (31, "sp")] {
                for data in [0, 31] {
                    let machine = Machine::new(abi::ARCH_AARCH64, 0);
                    let initial = 0xfedc_ba98_7654_80ff_u64;
                    machine.set("x0", initial);
                    machine.set(base_name, 0x4000);
                    let bytes = [0xff, 0x80, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe];
                    machine.write(0x4000, &bytes[..width]);
                    let word = 0x089f_fc00_u32
                        | (u32::from(load) << 22)
                        | (size << 30)
                        | (base << 5)
                        | data;
                    machine.load(0x1000, &word.to_le_bytes());
                    let outcome = machine.step();
                    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{word:08x}: {outcome:?}");
                    assert_eq!(machine.get(base_name), 0x4000);
                    if load {
                        let mask = if size == 3 {
                            u64::MAX
                        } else {
                            (1_u64 << (width * 8)) - 1
                        };
                        assert_eq!(
                            machine.get("x0"),
                            if data == 31 { initial } else { initial & mask }
                        );
                    } else {
                        assert_eq!(
                            machine.read(0x4000, width),
                            if data == 31 {
                                vec![0; width]
                            } else {
                                bytes[..width].to_vec()
                            }
                        );
                    }
                }
            }
        }
    }
    // A discarded acquire result still accesses memory and reports its fault.
    let machine = Machine::new(abi::ARCH_AARCH64, 0);
    machine.set("x5", 0x4000);
    machine.load(0x1000, &0x08df_fcbf_u32.to_le_bytes()); // LDARB WZR, [X5]
    assert_eq!(machine.step().exit, abi::EXIT_UNMAPPED);
    assert_eq!(machine.pc(), 0x1000);
    assert!(machine.register_writes().is_empty());
    // STLR X0, [X5, #-8]! writes the original source and then the base.
    machine.set("x0", 0x0123_4567_89ab_cdef);
    machine.load(0x2000, &0xd980_08a0_u32.to_le_bytes());
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("x5"), 0x3ff8);
    assert_eq!(
        machine.read(0x3ff8, 8),
        0x0123_4567_89ab_cdef_u64.to_le_bytes()
    );
}

#[test]
fn aarch64_rcpc_memory_executes_integer_fp_and_post_index_forms() {
    let bytes = 0xfedc_ba98_7654_80ff_u64.to_le_bytes();
    for size in 0..4 {
        for load in [false, true] {
            for data in [0, 31] {
                for offset in [-256_i32, -1, 0, 255] {
                    let machine = Machine::new(abi::ARCH_AARCH64, 0);
                    machine.set("x0", u64::from_le_bytes(bytes));
                    machine.set("x5", 0x4000);
                    let address = (0x4000_i64 + i64::from(offset)) as u64;
                    let count = 1_usize << size;
                    machine.write(address, &bytes[..count]);
                    let word = 0x1900_0000_u32
                        | size << 30
                        | u32::from(load) << 22
                        | ((offset as u32 & 511) << 12)
                        | 5 << 5
                        | data;
                    machine.load(0x1000, &word.to_le_bytes());
                    let outcome = machine.step();
                    if !address.is_multiple_of(count as u64) {
                        assert_eq!(outcome.exit, abi::EXIT_FAULT, "{word:08x}: {outcome:?}");
                        assert_eq!(machine.get("x5"), 0x4000);
                        assert!(machine.register_writes().is_empty());
                        continue;
                    }
                    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{word:08x}: {outcome:?}");
                    assert_eq!(machine.get("x5"), 0x4000);
                    if load {
                        let mask = u64::MAX >> (64 - count * 8);
                        assert_eq!(
                            machine.get("x0"),
                            if data == 31 {
                                u64::from_le_bytes(bytes)
                            } else {
                                u64::from_le_bytes(bytes) & mask
                            }
                        );
                    } else {
                        assert_eq!(
                            machine.read(address, count),
                            if data == 31 {
                                vec![0; count]
                            } else {
                                bytes[..count].to_vec()
                            }
                        );
                    }
                }
            }
        }
    }
    let simd_machine = || {
        let machine = Machine::new(abi::ARCH_AARCH64, 0);
        // The guest handles ordered-SIMD preparation and fixed-width vector writes.
        let features = (1 << 42) | (1 << 52); // FEAT_LRCPC3 and AdvSIMD
        let permissions = 1 << 2; // SIMD access
        unsafe {
            archsem_machine_set_opaque_handler(machine.raw, None, ptr::null_mut());
            assert_eq!(
                archsem_machine_bind_arm64(
                    machine.raw,
                    128,
                    128,
                    features,
                    permissions,
                    ptr::null_mut()
                ),
                abi::STATUS_OK
            );
        }
        machine
    };
    for (size, width, opc_load, opc_store) in [
        (0, 8, 1, 0),
        (1, 16, 1, 0),
        (2, 32, 1, 0),
        (3, 64, 1, 0),
        (0, 128, 3, 2),
    ] {
        for load in [false, true] {
            for data in [0, 31] {
                let machine = simd_machine();
                machine.set("sp", 0x4000);
                let name = CString::new(format!("q{data}")).unwrap();
                let initial = [u64::MAX; 2];
                assert_eq!(
                    unsafe {
                        archsem_machine_set_register(
                            machine.raw,
                            name.as_ptr(),
                            initial.as_ptr(),
                            2,
                            ptr::null_mut(),
                        )
                    },
                    abi::STATUS_OK
                );
                let count = width / 8;
                let data_bytes = (0..16).map(|i| (i * 29 + 0x81) as u8).collect::<Vec<_>>();
                let opc = if load { opc_load } else { opc_store };
                let instruction = |offset: i32| {
                    0x1d00_0800_u32
                        | size << 30
                        | opc << 22
                        | ((offset as u32 & 511) << 12)
                        | 31 << 5
                        | data
                };
                if count > 1 {
                    // In the flat baseline profile an access spanning this boundary faults.
                    machine.write(0x3fff, &data_bytes[..count]);
                    machine.load(0x1000, &instruction(-1).to_le_bytes());
                    let fault = machine.step();
                    assert_eq!(fault.exit, abi::EXIT_FAULT, "{fault:?}");
                    assert!(
                        fault.detail.contains("aarch64.ordered_simd.alignment"),
                        "{fault:?}"
                    );
                    assert_eq!(machine.get_wide(&format!("q{data}")).unwrap(), initial);
                    assert_eq!(machine.read(0x3fff, count), data_bytes[..count]);
                }
                machine.write(0x3ff0, &data_bytes[..count]);
                let word = instruction(-16);
                machine.load(0x1000, &word.to_le_bytes());
                let outcome = machine.step();
                assert_eq!(outcome.exit, abi::EXIT_NEXT, "{word:08x}: {outcome:?}");
                assert_eq!(machine.get("sp"), 0x4000);
                if load {
                    let mut expected = [0_u8; 16];
                    expected[..count].copy_from_slice(&data_bytes[..count]);
                    let value = u128::from_le_bytes(expected);
                    assert_eq!(
                        machine.get_wide(&format!("q{data}")).unwrap(),
                        vec![value as u64, (value >> 64) as u64]
                    );
                } else {
                    assert_eq!(machine.read(0x3ff0, count), vec![0xff; count]);
                }
            }
        }
    }
    for size in [2, 3] {
        for data in [0, 1, 31] {
            let machine = Machine::new(abi::ARCH_AARCH64, 0);
            machine.set("x0", u64::MAX);
            machine.set("x1", 0x4000);
            let count = 1_usize << size;
            machine.write(0x4000, &bytes[..count]);
            let word = 0x19c0_0800_u32 | size << 30 | 1 << 5 | data;
            machine.load(0x1000, &word.to_le_bytes());
            assert_eq!(machine.step().exit, abi::EXIT_NEXT);
            let value = u64::from_le_bytes(bytes) & (u64::MAX >> (64 - count * 8));
            assert_eq!(
                machine.get("x1"),
                if data == 1 {
                    value
                } else {
                    0x4000 + count as u64
                }
            );
            assert_eq!(machine.get("x0"), if data == 0 { value } else { u64::MAX });
        }
    }
    let machine = simd_machine();
    machine.set("x5", 0x4000);
    machine.load(0x1000, &0x38bf_c0bf_u32.to_le_bytes()); // LDAPRB WZR, [X5]
    assert_eq!(machine.step().exit, abi::EXIT_UNMAPPED);
    assert_eq!(machine.pc(), 0x1000);
    assert!(machine.register_writes().is_empty());
    machine.set("q0", 0x1234);
    machine.write(0x4000, &[0x81; 8]);
    machine.load(0x2000, &0x1dc0_08a0_u32.to_le_bytes()); // LDAPUR Q0, [X5]
    assert_eq!(machine.step().exit, abi::EXIT_UNMAPPED);
    assert_eq!(machine.pc(), 0x2000);
    assert_eq!(machine.get_wide("q0").unwrap(), vec![0x1234, 0]);
    assert!(machine.register_writes().is_empty());
}

unsafe extern "C" fn choose_ones(
    context: *mut std::ffi::c_void,
    request: *const abi::ChoiceRequest,
    value: *mut u64,
) -> std::ffi::c_int {
    let request = unsafe { &*request };
    let log = unsafe { &mut *(context as *mut Vec<(u32, u32, u16)>) };
    log.push((request.kind, request.domain, request.bits));
    for limb in 0..request.limb_count as usize {
        unsafe { *value.add(limb) = u64::MAX };
    }
    1
}

unsafe extern "C" fn decline(
    _context: *mut std::ffi::c_void,
    _request: *const abi::ChoiceRequest,
    _value: *mut u64,
) -> std::ffi::c_int {
    0
}

#[test]
fn architecturally_unspecified_values_come_from_the_choice_handler() {
    unsafe extern "C" fn choose_xor_af(
        context: *mut std::ffi::c_void,
        request: *const abi::ChoiceRequest,
        value: *mut u64,
    ) -> std::ffi::c_int {
        let request = unsafe { &*request };
        let log = unsafe { &mut *(context as *mut Vec<(u32, u32, u16)>) };
        log.push((request.kind, request.domain, request.bits));
        if request.kind != abi::CHOICE_KIND_UNSPECIFIED {
            // Leave the implementation-defined AF-clear profile disabled.
            return 0;
        }
        unsafe { *value = 1 };
        1
    }

    let run = |handler: Option<abi::ChoiceFn>, log: &mut Vec<(u32, u32, u16)>| {
        let machine = Machine::new(abi::ARCH_X86_64, 0);
        machine.set("rax", 7);
        unsafe {
            archsem_machine_set_choice_handler(machine.raw, handler, log as *mut _ as *mut _)
        };
        machine.load(0x1000, &[0x31, 0xc0]); // xor eax, eax: AF is undefined
        assert_eq!(machine.step().exit, abi::EXIT_NEXT);
        machine.get("af")
    };
    let mut log = Vec::new();
    assert_eq!(run(None, &mut log), 0, "default: the least permitted value");
    assert_eq!(
        run(Some(decline), &mut log),
        0,
        "declining takes the default"
    );
    assert_eq!(run(Some(choose_xor_af), &mut log), 1);
    assert_eq!(
        log,
        [
            (abi::CHOICE_KIND_UNSPECIFIED, abi::CHOICE_DOMAIN_ANY, 1),
            (
                abi::CHOICE_KIND_IMPLEMENTATION_DEFINED,
                abi::CHOICE_DOMAIN_ANY,
                1
            ),
        ]
    );
}

#[test]
fn architectural_segment_faults_report_their_error_code() {
    let flags = abi::MACHINE_ZERO_REGISTERS | abi::MACHINE_ZERO_MEMORY;
    let architectural = || {
        let machine = Machine::with_lifter(
            abi::ARCH_X86_32,
            flags,
            Lifter::with_segmentation(abi::ARCH_X86_32, abi::SEGMENTATION_ARCHITECTURAL),
        );
        // Protected mode (CR0.PE) with every hidden DS cache field zero: a
        // dword read at DS:0 lies past the zero limit, so it is #GP(0).
        machine.set("cr0:64", 1);
        machine.set("eax", 0x1234);
        machine
    };
    let mov_eax_ebx = [0x8b, 0x03];

    // Lifted straight into the reference emitter.
    let machine = architectural();
    machine.load(0x1000, &mov_eax_ebx);
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_FAULT, "{outcome:?}");
    assert_eq!(outcome.detail, "#GP");
    assert_eq!(outcome.error_code, Some(0));
    assert_eq!(outcome.address, 0x1000);
    assert_eq!(machine.pc(), 0x1000);
    assert_eq!(
        machine.get("eax"),
        0x1234,
        "the faulting load has no effect"
    );

    // The lifted RTL fragment replays its TRAP_IF error code.
    let machine = architectural();
    let mut fragment = ptr::null_mut();
    assert_eq!(
        unsafe {
            archsem_lift_instruction(
                machine.lifter.0,
                mov_eax_ebx.as_ptr(),
                mov_eax_ebx.len(),
                0x1000,
                &mut fragment,
                ptr::null_mut(),
            )
        },
        abi::STATUS_OK
    );
    unsafe { archsem_machine_set_pc(machine.raw, 0x1000) };
    let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
    let mut error = ptr::null_mut();
    let status = unsafe { archsem_machine_execute(machine.raw, fragment, &mut result, &mut error) };
    let outcome = Machine::outcome(status, error, result);
    assert_eq!(outcome.exit, abi::EXIT_FAULT, "{outcome:?}");
    assert_eq!(outcome.error_code, Some(0));
    unsafe { archsem_fragment_free(fragment) };

    // Under the flat model the same load completes.
    let machine = Machine::new(abi::ARCH_X86_32, flags);
    machine.load(0x1000, &mov_eax_ebx);
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(outcome.error_code, None);

    // A fault without an error code reports none.
    let machine = Machine::new(abi::ARCH_X86_32, flags);
    machine.load(0x1000, &[0x0f, 0x0b]); // ud2
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_FAULT, "{outcome:?}");
    assert_eq!(outcome.error_code, None);
}

/// Write an x86 system register by structural identity at the width the
/// semantics access it (the hidden descriptor caches and table registers
/// have no names).
fn set_system(machine: &Machine, cid: u32, value: u64) {
    // Registers of a `SubRegMap::None` bank with several widths are distinct
    // per width, so each is written at the one width the semantics access:
    // GDTR/IDTR limits are 16 bits and the LDTR/TR cache limits and
    // attributes 32. LDTR and TR (the selector halves) sit outside the banks
    // at 16 bits.
    use architectura::x86::regmap as r;
    let bits = match cid {
        r::GDTR_LIMIT | r::IDTR_LIMIT | r::LDTR | r::TR => 16,
        r::LDTR_LIMIT | r::LDTR_ATTR | r::TR_LIMIT | r::TR_ATTR => 32,
        _ => architectura::x86::X86_MANIFEST
            .register_file
            .banks
            .iter()
            .find(|bank| {
                bank.role == architectura_core::RegisterRole::System
                    && (bank.base_cid..bank.base_cid + u32::from(bank.count)).contains(&cid)
            })
            .map(|bank| *bank.widths.iter().max().unwrap())
            .unwrap_or_else(|| panic!("no system bank holds cid {cid:#x}")),
    };
    let reg = abi::Register {
        cid,
        offset: 0,
        bits,
        bank: architectura::x86::regmap::ARCH,
        role: abi::REGISTER_ROLE_SYSTEM,
        reserved: [0; 6],
        name: ptr::null(),
    };
    let limbs = vec![value; usize::from(bits).div_ceil(64)]
        .into_iter()
        .enumerate()
        .map(|(i, limb)| if i == 0 { limb } else { 0 })
        .collect::<Vec<_>>();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_machine_set_register_by_id(
            machine.raw,
            &reg,
            limbs.as_ptr(),
            limbs.len(),
            &mut error,
        )
    };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
}

fn segment_descriptor(base: u32, limit: u32, access: u8, flags: u8) -> u64 {
    u64::from(limit & 0xffff)
        | (u64::from(base & 0x00ff_ffff) << 16)
        | (u64::from(access) << 40)
        | (u64::from((limit >> 16) & 0xf) << 48)
        | (u64::from(flags & 0xf) << 52)
        | (u64::from(base >> 24) << 56)
}

fn call_gate(selector: u16, offset: u32, access: u8) -> u64 {
    u64::from(offset & 0xffff)
        | (u64::from(selector) << 16)
        | (u64::from(access) << 40)
        | (u64::from(offset >> 16) << 48)
}

const GDT: u64 = 0x1000;
const TSS: u64 = 0x5000;

/// Legacy 32-bit protected mode on the C machine, CPL 0, flat segments, and a
/// GDT at 1000h: 08 ring-0 code, 10 ring-0 data, 18 ring-3 data, 20 data not
/// present, 28 busy 32-bit TSS at 5000h (TR), 30 ring-3 call gate to
/// 08:00402000, 38 ring-3 code, 40 ring-3 data.
fn protected_machine() -> Machine {
    use architectura::x86::regmap as r;
    let machine = Machine::with_lifter(
        abi::ARCH_X86_32,
        abi::MACHINE_ZERO_REGISTERS | abi::MACHINE_ZERO_MEMORY,
        Lifter::with_segmentation(abi::ARCH_X86_32, abi::SEGMENTATION_ARCHITECTURAL),
    );
    for (i, selector, attributes) in [
        (0u32, 0x10u64, 0xc093u64),
        (1, 0x08, 0xc09b),
        (2, 0x10, 0xc093),
        (3, 0x10, 0xc093),
        (4, 0x10, 0xc093),
        (5, 0x10, 0xc093),
    ] {
        set_system(&machine, r::SEG_BASE + i, selector);
        let base = match i {
            4 => r::FS_BASE,
            5 => r::GS_BASE,
            _ => r::SEG_CACHE_BASE + i,
        };
        set_system(&machine, base, 0);
        set_system(&machine, r::SEG_LIMIT_BASE + i, 0xffff_ffff);
        set_system(&machine, r::SEG_ATTR_BASE + i, attributes);
    }
    for (cid, value) in [
        (r::CR_BASE, 1),
        (r::CR_BASE + 4, 0),
        (r::RFLAGS_CONTROL, 2),
        (r::GDTR_BASE, GDT),
        (r::GDTR_LIMIT, 0xff),
        (r::LDTR, 0),
        (r::LDTR_ATTR, 0x1_0000),
        (r::TR, 0x28),
        (r::TR_BASE, TSS),
        (r::TR_LIMIT, 0x67),
        (r::TR_ATTR, 0x8b),
    ] {
        set_system(&machine, cid, value);
    }
    machine.set("esp", 0x8000);
    for (n, entry) in [
        0,
        segment_descriptor(0, 0xfffff, 0x9b, 0xc),
        segment_descriptor(0, 0xfffff, 0x92, 0xc),
        segment_descriptor(0, 0xfffff, 0xf2, 0xc),
        segment_descriptor(0, 0xfffff, 0x12, 0xc),
        segment_descriptor(TSS as u32, 0x67, 0x8b, 0),
        call_gate(0x08, 0x0040_2000, 0xec),
        segment_descriptor(0, 0xfffff, 0xfb, 0xc),
        segment_descriptor(0, 0xfffff, 0xf3, 0xc),
    ]
    .into_iter()
    .enumerate()
    {
        machine.write(GDT + 8 * n as u64, &entry.to_le_bytes());
    }
    machine
}

/// Run the instruction at `pc` both ways the C machine can: lifted straight
/// into the reference executor (`step`), and as a lifted RTL fragment
/// (`execute`), each from a fresh `setup()` machine.
fn both_ways(setup: impl Fn() -> Machine, code: &[u8], pc: u64) -> [(Outcome, Machine); 2] {
    let stepped = setup();
    stepped.load(pc, code);
    let step = stepped.step();

    let executed = setup();
    let execute = execute_lifted(&executed, code, pc);
    [(step, stepped), (execute, executed)]
}

/// Load `code` at `pc`, lift it with the machine's lifter into an RTL
/// fragment, and execute that fragment (`archsem_machine_execute`).
fn execute_lifted(machine: &Machine, code: &[u8], pc: u64) -> Outcome {
    machine.load(pc, code);
    let mut fragment = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_lift_instruction(
            machine.lifter.0,
            code.as_ptr(),
            code.len(),
            pc,
            &mut fragment,
            &mut error,
        )
    };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
    let mut error = ptr::null_mut();
    let status = unsafe { archsem_machine_execute(machine.raw, fragment, &mut result, &mut error) };
    let outcome = Machine::outcome(status, error, result);
    unsafe { archsem_fragment_free(fragment) };
    outcome
}

#[test]
fn architectural_mov_ds_faults_deliver_the_selector_error_code() {
    // mov ds, ax with a not-present descriptor: #NP(20h); with a selector
    // past the GDT limit: #GP(100h). Neither has any effect.
    for (selector, fault) in [(0x20u64, "#NP"), (0x100, "#GP")] {
        let setup = || {
            let machine = protected_machine();
            machine.set("eax", selector);
            machine
        };
        for (outcome, machine) in both_ways(setup, &[0x8e, 0xd8], 0x3000) {
            assert_eq!(outcome.exit, abi::EXIT_FAULT, "{selector:#x}: {outcome:?}");
            assert_eq!(outcome.detail, fault);
            assert_eq!(outcome.error_code, Some(selector));
            assert_eq!(outcome.address, 0x3000);
            assert_eq!(machine.pc(), 0x3000);
            assert_eq!(machine.get("ds"), 0x10, "the faulting load has no effect");
        }
    }
    // A valid ring-0 data selector loads.
    let setup = || {
        let machine = protected_machine();
        machine.set("eax", 0x10);
        machine
    };
    for (outcome, machine) in both_ways(setup, &[0x8e, 0xd8], 0x3000) {
        assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
        assert_eq!(machine.pc(), 0x3002);
    }
}

#[test]
fn architectural_far_call_through_a_call_gate_switches_to_the_inner_stack() {
    use architectura::x86::regmap as r;
    let ring3 = |cr4: u64| {
        move || {
            let machine = protected_machine();
            // CPL 3: CS = 3Bh (ring-3 code), SS = 43h (ring-3 data).
            set_system(&machine, r::SEG_BASE + 1, 0x3b);
            set_system(&machine, r::SEG_ATTR_BASE + 1, 0xc0fb);
            set_system(&machine, r::SEG_BASE + 2, 0x43);
            set_system(&machine, r::SEG_ATTR_BASE + 2, 0xc0f3);
            set_system(&machine, r::CR_BASE + 4, cr4);
            // TSS: ESP0 = 9000h, SS0 = 10h.
            machine.write(TSS + 4, &0x9000u32.to_le_bytes());
            machine.write(TSS + 8, &0x10u16.to_le_bytes());
            machine
        }
    };
    // call far 0033:0 through the ring-3 call gate (RPL 3).
    let call_far = [0x9a, 0x00, 0x00, 0x00, 0x00, 0x33, 0x00];
    for (outcome, machine) in both_ways(ring3(0), &call_far, 0x3000) {
        assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
        assert_eq!(machine.pc(), 0x0040_2000);
        assert_eq!(machine.get("cs"), 0x08);
        assert_eq!(machine.get("ss"), 0x10);
        assert_eq!(machine.get("esp"), 0x8ff0);
        // The outer SS:ESP and CS:EIP are pushed on the inner stack.
        assert_eq!(machine.read(0x8ffc, 2), 0x43u16.to_le_bytes());
        assert_eq!(machine.read(0x8ff8, 4), 0x8000u32.to_le_bytes());
        assert_eq!(machine.read(0x8ff4, 2), 0x3bu16.to_le_bytes());
        assert_eq!(machine.read(0x8ff0, 4), 0x3007u32.to_le_bytes());
    }

    // With CR4.CET set the CET-less far-transfer route's requirement is
    // false: the machine stops at ARCHSEM_EXIT_REQUIREMENT, naming it, with no
    // effect.
    for (outcome, machine) in both_ways(ring3(1 << 23), &call_far, 0x3000) {
        assert_eq!(outcome.exit, abi::EXIT_REQUIREMENT, "{outcome:?}");
        assert!(
            outcome
                .detail
                .contains("architectural transfers with CET require a CET route"),
            "{outcome:?}"
        );
        assert_eq!(outcome.error_code, None);
        assert_eq!(outcome.address, 0x3000);
        assert_eq!(machine.pc(), 0x3000);
        assert_eq!(machine.get("cs"), 0x3b);
        assert_eq!(machine.get("esp"), 0x8000);
        assert!(machine.read(0x8ff0, 16).iter().all(|&byte| byte == 0));
    }
}

/// A flat-model 16-bit machine (real mode unless `cr0` sets PE) with the
/// stack at 8000h, every register and byte zero, and RFLAGS bit 1 set.
fn flat16(cr0: u64, control: u64) -> Machine {
    let machine = Machine::new(
        abi::ARCH_X86_16,
        abi::MACHINE_ZERO_REGISTERS | abi::MACHINE_ZERO_MEMORY,
    );
    machine.set("cr0:64", cr0);
    machine.set("rflags.control", control);
    machine.set("sp", 0x8000);
    machine
}

#[test]
fn real_mode_popf_writes_if_and_iopl_whatever_the_cs_rpl() {
    // Real-address mode runs at CPL 0: CS & 3 is not a privilege level.
    for cs in [0x1000, 0x1003] {
        let machine = flat16(0, 2);
        machine.set("cs", cs);
        machine.write(0x8000, &0x3200u16.to_le_bytes());
        machine.load(0x1000, &[0x9d]); // popf
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_NEXT, "{cs:#x}: {outcome:?}");
        assert_eq!(machine.get("rflags.control"), 0x3202, "{cs:#x}");
        assert_eq!(machine.get("sp"), 0x8002, "{cs:#x}");
    }
    // Protected mode at CPL 3 with IOPL 0 still drops IF and IOPL.
    let machine = flat16(1, 2);
    machine.set("cs", 0x1003);
    machine.write(0x8000, &0x3200u16.to_le_bytes());
    machine.load(0x1000, &[0x9d]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("rflags.control"), 0x2);
}

#[test]
fn virtual_8086_pushf_popf_are_iopl_sensitive() {
    const VM: u64 = 1 << 17;
    // IOPL < 3 without CR4.VME: PUSHF, POPF and their 32-bit forms are
    // #GP(0) with no effect.
    for code in [
        &[0x9d][..],
        &[0x9c][..],
        &[0x66, 0x9d][..],
        &[0x66, 0x9c][..],
    ] {
        let machine = flat16(1, VM | 2);
        machine.write(0x8000, &0x3200u32.to_le_bytes());
        machine.load(0x1000, code);
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_FAULT, "{code:02x?}: {outcome:?}");
        assert_eq!(outcome.detail, "#GP", "{code:02x?}");
        assert_eq!(machine.pc(), 0x1000, "{code:02x?}");
        assert_eq!(machine.get("rflags.control"), VM | 2, "{code:02x?}");
        assert_eq!(machine.get("sp"), 0x8000, "{code:02x?}");
    }
    // IOPL 3 (CPL 3): POPF loads IF but not IOPL.
    let machine = flat16(1, VM | 0x3002);
    machine.write(0x8000, &0x0200u16.to_le_bytes());
    machine.load(0x1000, &[0x9d]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("rflags.control"), VM | 0x3202);
}

#[test]
fn virtual_8086_pushf_popf_under_cr4_vme_use_vif() {
    const VM: u64 = 1 << 17;
    const VIF: u64 = 1 << 19;
    const VIP: u64 = 1 << 20;
    let vme = |control: u64| {
        let machine = flat16(1, control);
        machine.set("cr4:64", 1);
        machine
    };
    // POPF: the image's IF goes to VIF; IF and IOPL are unchanged.
    let machine = vme(VM | 2);
    machine.write(0x8000, &0x3200u16.to_le_bytes());
    machine.load(0x1000, &[0x9d]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("rflags.control"), VM | VIF | 2);
    assert_eq!(machine.get("sp"), 0x8002);
    // PUSHF: VIF in the IF position and IOPL 3.
    let machine = vme(VM | VIF | 2);
    machine.load(0x1000, &[0x9c]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.read(0x7ffe, 2), 0x3202u16.to_le_bytes());
    // POPF of an image with TF, or with IF while VIP is pending, is #GP(0);
    // so is the 32-bit POPFD, which CR4.VME does not cover.
    for (control, image, code) in [
        (VM | 2, 0x0100u32, &[0x9d][..]),
        (VM | VIP | 2, 0x0200, &[0x9d][..]),
        (VM | 2, 0x0000, &[0x66, 0x9d][..]),
    ] {
        let machine = vme(control);
        machine.write(0x8000, &image.to_le_bytes());
        machine.load(0x1000, code);
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_FAULT, "{image:#x}: {outcome:?}");
        assert_eq!(outcome.detail, "#GP");
        assert_eq!(machine.get("rflags.control"), control);
    }
}

unsafe extern "C" fn record_io_permission(
    context: *mut std::ffi::c_void,
    call: *const abi::OpaqueCall,
    _outputs: *const *mut u64,
) -> std::ffi::c_int {
    let call = unsafe { &*call };
    let name = unsafe { CStr::from_ptr(call.name) }.to_string_lossy();
    if name == "x86.io_permission" {
        let seen = unsafe { &mut *(context as *mut Vec<u64>) };
        seen.push(unsafe { **call.arguments.add(2) });
    }
    1
}

#[test]
fn io_permission_bitmap_is_consulted_by_mode_not_by_cs_rpl() {
    const VM: u64 = 1 << 17;
    // (CR0, CS, RFLAGS control, consults the bitmap)
    for (cr0, cs, control, consults) in [
        (0, 0x1003, 2, 0),           // real mode: CPL 0, never checked
        (1, 0x0003, 2, 1),           // CPL 3 > IOPL 0
        (1, 0x0003, 0x3002, 0),      // CPL 3 <= IOPL 3
        (1, 0x0000, 2, 0),           // CPL 0
        (1, 0x1000, VM | 0x3002, 1), // virtual-8086 mode: always
    ] {
        let machine = flat16(cr0, control);
        machine.set("cs", cs);
        let mut seen: Vec<u64> = Vec::new();
        unsafe {
            archsem_machine_set_opaque_handler(
                machine.raw,
                Some(record_io_permission),
                &mut seen as *mut Vec<u64> as *mut _,
            )
        };
        // Port I/O carries typed fences, which the lifted fragment retains.
        let outcome = execute_lifted(&machine, &[0xee], 0x1000); // out dx, al
        assert_eq!(seen, [consults], "{cr0} {cs:#x} {control:#x}: {outcome:?}");
    }
}

#[test]
fn outs_reads_through_a_segment_override() {
    // Only FS:[RSI] (linear 11000h) is mapped; the unprefixed DS:[RSI] (1000h)
    // is not. As in the SDM's OUTS pseudocode, the I/O permission check
    // precedes the source load, which precedes the typed fence around the port
    // write; the reference machine stops at that fence (a memory-model
    // boundary), so the observable result is which load ran.
    let run = |code: &[u8]| {
        let machine = Machine::new(abi::ARCH_X86_64, abi::MACHINE_ZERO_REGISTERS);
        let mut seen: Vec<u64> = Vec::new();
        unsafe {
            archsem_machine_set_opaque_handler(
                machine.raw,
                Some(record_io_permission),
                &mut seen as *mut Vec<u64> as *mut _,
            )
        };
        machine.set("fs.base", 0x10000);
        machine.set("rsi", 0x1000);
        machine.set("rdx", 0x80);
        machine.write(0x11000, &[0xab]);
        let outcome = execute_lifted(&machine, code, 0x4000);
        (outcome, seen)
    };
    // outsb dx, byte fs:[rsi]: the permission check runs (CPL 0, so the
    // bitmap is not consulted) and the load hits 11000h.
    let (outcome, seen) = run(&[0x64, 0x6e]);
    assert_ne!(outcome.exit, abi::EXIT_UNMAPPED, "{outcome:?}");
    assert_eq!(seen, [0], "{outcome:?}");
    // outsb dx, byte [rsi]: DS has no base in 64-bit mode, so after the same
    // permission check the load hits the unmapped 1000h.
    let (outcome, seen) = run(&[0x6e]);
    assert_eq!(outcome.exit, abi::EXIT_UNMAPPED, "{outcome:?}");
    assert_eq!(outcome.address, 0x1000, "{outcome:?}");
    assert_eq!(seen, [0], "{outcome:?}");
}

/// Every environment input (MSR) reads as all ones; implementation-defined
/// machine-profile choices take the profile bit in `context`.
unsafe extern "C" fn msrs_ones_profile(
    context: *mut std::ffi::c_void,
    request: *const abi::ChoiceRequest,
    value: *mut u64,
) -> std::ffi::c_int {
    let request = unsafe { &*request };
    let profile = unsafe { *(context as *const u64) };
    let fill = if request.kind == abi::CHOICE_KIND_IMPLEMENTATION_DEFINED && profile == 0 {
        0
    } else {
        u64::MAX
    };
    for limb in 0..request.limb_count as usize {
        unsafe { *value.add(limb) = fill };
    }
    1
}

/// An architectural-segmentation machine with every register and byte zero
/// (so real-address mode for 16/32-bit code), 64 KiB CS/SS/DS limits, the
/// stack at 8000h, and the MSR choice handler under `profile`.
fn architectural(arch: u32, profile: &mut u64) -> Machine {
    use architectura::x86::regmap as r;
    let machine = Machine::with_lifter(
        arch,
        abi::MACHINE_ZERO_REGISTERS | abi::MACHINE_ZERO_MEMORY,
        Lifter::with_segmentation(arch, abi::SEGMENTATION_ARCHITECTURAL),
    );
    for i in 0..4 {
        set_system(&machine, r::SEG_LIMIT_BASE + i, 0xffff);
        set_system(
            &machine,
            r::SEG_ATTR_BASE + i,
            if i == 1 { 0x9b } else { 0x93 },
        );
    }
    set_system(&machine, r::RFLAGS_CONTROL, 2);
    machine.set("rsp", 0x8000);
    unsafe {
        archsem_machine_set_choice_handler(
            machine.raw,
            Some(msrs_ones_profile),
            profile as *mut u64 as *mut _,
        )
    };
    machine
}

unsafe extern "C" fn record_opaque_names(
    context: *mut std::ffi::c_void,
    call: *const abi::OpaqueCall,
    _outputs: *const *mut u64,
) -> std::ffi::c_int {
    let call = unsafe { &*call };
    let seen = unsafe { &mut *(context as *mut Vec<String>) };
    seen.push(
        unsafe { CStr::from_ptr(call.name) }
            .to_string_lossy()
            .into_owned(),
    );
    0
}

#[test]
fn prot32_privilege_checks_never_read_cr0_or_cr4() {
    // 32-bit default code is protected mode with VM = 0: CPL is CS.RPL and
    // CR0/CR4 stay unread, so a machine that never seeds them still runs
    // POPFD, OUT and SYSCALL (no register is zero-initialized here).
    let machine = Machine::new(abi::ARCH_X86_32, 0);
    machine.set("esp", 0x8000);
    machine.set("cs", 0x1b);
    machine.set("rflags.control", 2);
    machine.write(0x8000, &0x3200u32.to_le_bytes());
    machine.load(0x1000, &[0x9d]); // popfd
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(
        machine.get("rflags.control"),
        0x2,
        "CPL 3 drops IF and IOPL"
    );
    assert_eq!(machine.get("esp"), 0x8004);

    let machine = Machine::new(abi::ARCH_X86_32, 0);
    machine.set("cs", 0x1b);
    machine.set("rflags.control", 2);
    machine.set("edx", 0x80);
    machine.set("eax", 0x5a);
    let mut seen: Vec<u64> = Vec::new();
    unsafe {
        archsem_machine_set_opaque_handler(
            machine.raw,
            Some(record_io_permission),
            &mut seen as *mut Vec<u64> as *mut _,
        )
    };
    let outcome = execute_lifted(&machine, &[0xee], 0x1000); // out dx, al
    assert_eq!(seen, [1], "CPL 3 > IOPL 0: {outcome:?}");

    let machine = Machine::new(abi::ARCH_X86_32, 0);
    let mut names: Vec<String> = Vec::new();
    unsafe {
        archsem_machine_set_opaque_handler(
            machine.raw,
            Some(record_opaque_names),
            &mut names as *mut Vec<String> as *mut _,
        )
    };
    machine.load(0x1000, &[0x0f, 0x05]); // syscall
    let outcome = machine.step();
    assert_eq!(names, ["x86.syscall.legacy"], "{outcome:?}");
}

#[test]
fn flat_real_mode_syscall_is_ud_before_the_opaque_transition() {
    // Real mode: #UD on both vendors, whatever EFER.SCE says; the opaque
    // legacy transition is never reached.
    let machine = flat16(0, 2);
    let mut seen: Vec<String> = Vec::new();
    unsafe {
        archsem_machine_set_opaque_handler(
            machine.raw,
            Some(record_opaque_names),
            &mut seen as *mut Vec<String> as *mut _,
        )
    };
    machine.load(0x1000, &[0x0f, 0x05]);
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_FAULT, "{outcome:?}");
    assert_eq!(outcome.detail, "#UD");
    assert_eq!(machine.pc(), 0x1000);
    assert!(seen.is_empty(), "{seen:?}");
    assert_eq!(machine.get("ecx"), 0);

    // Protected mode reaches the transition boundary.
    let machine = flat16(1, 2);
    let mut seen: Vec<String> = Vec::new();
    unsafe {
        archsem_machine_set_opaque_handler(
            machine.raw,
            Some(record_opaque_names),
            &mut seen as *mut Vec<String> as *mut _,
        )
    };
    machine.load(0x1000, &[0x0f, 0x05]);
    let outcome = machine.step();
    assert_ne!(outcome.exit, abi::EXIT_FAULT, "{outcome:?}");
    assert_eq!(seen, ["x86.syscall.legacy"], "{outcome:?}");
}

#[test]
fn architectural_real_mode_syscall_and_sysret_fault() {
    // With EFER.SCE set, real-mode SYSCALL is #UD and AMD's legacy SYSRET is
    // #GP(0) (`!PROTECTED_MODE`); neither transfers control.
    for (code, fault, error_code) in [
        (&[0x0f, 0x05][..], "#UD", None),
        (&[0x0f, 0x07][..], "#GP", Some(0)),
    ] {
        let mut profile = 1;
        let machine = architectural(abi::ARCH_X86_16, &mut profile);
        machine.set("rcx", 0x5000);
        machine.load(0x1000, code);
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_FAULT, "{code:02x?}: {outcome:?}");
        assert_eq!(outcome.detail, fault, "{code:02x?}");
        assert_eq!(outcome.error_code, error_code, "{code:02x?}");
        assert_eq!(machine.pc(), 0x1000, "{code:02x?}");
    }
}

#[test]
fn architectural_sysexitq_checks_both_new_pointers_are_canonical() {
    const NON_CANONICAL: u64 = 0x8000_0000_0000_1000;
    for (rcx, rdx, faults) in [
        (NON_CANONICAL, 0x2000, true),
        (0x3000, NON_CANONICAL, true),
        (0x3000, 0x2000, false),
    ] {
        let mut profile = 1;
        let machine = architectural(abi::ARCH_X86_64, &mut profile);
        machine.set("rcx", rcx);
        machine.set("rdx", rdx);
        machine.load(0x1000, &[0x48, 0x0f, 0x35]); // sysexitq
        let outcome = machine.step();
        if faults {
            assert_eq!(
                outcome.exit,
                abi::EXIT_FAULT,
                "{rcx:#x} {rdx:#x}: {outcome:?}"
            );
            assert_eq!(outcome.detail, "#GP");
            assert_eq!(outcome.error_code, Some(0));
            assert_eq!(machine.get("rsp"), 0x8000);
        } else {
            assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
            assert_eq!(machine.pc(), 0x2000);
            assert_eq!(machine.get("rsp"), 0x3000);
        }
    }
}

#[test]
fn architectural_syscall_saves_rf_in_r11_by_machine_profile() {
    // RFLAGS = RF | IF. Key 8712: Intel (0) saves RFLAGS as is; AMD (1)
    // clears RF in the saved copy. RFLAGS itself leaves with RF clear.
    for (mut profile, r11) in [(0u64, 0x1_0202u64), (1, 0x0202)] {
        let machine = architectural(abi::ARCH_X86_64, &mut profile);
        set_system(
            &machine,
            architectura::x86::regmap::RFLAGS_CONTROL,
            0x1_0202,
        );
        machine.load(0x1000, &[0x0f, 0x05]); // syscall
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_NEXT, "{profile}: {outcome:?}");
        assert_eq!(machine.get("r11"), r11, "profile {profile}");
        assert_eq!(machine.get("rcx"), 0x1002);
        assert_eq!(machine.get("rflags.control") & (1 << 16), 0);
    }
}

#[test]
fn architectural_iret_never_loads_reserved_eflags_bits() {
    // Real mode: IRET pops IP 2000h, CS 0, FLAGS 8028h (bits 15, 5 and 3,
    // all reserved).
    let mut profile = 1;
    let machine = architectural(abi::ARCH_X86_16, &mut profile);
    machine.write(0x8000, &[0x00, 0x20, 0x00, 0x00, 0x28, 0x80]);
    machine.load(0x1000, &[0xcf]);
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(machine.pc(), 0x2000);
    assert_eq!(machine.get("rflags.control"), 0x2);
    assert_eq!(machine.get("sp"), 0x8006);
}

#[test]
fn architectural_virtual_8086_iretd_loads_rf() {
    // Virtual-8086 mode, IOPL 3: IRETD pops EIP 2000h, CS 0 and EFLAGS
    // RF | IF | 8028h. RF and IF load; VM and IOPL are kept; the reserved
    // bits are dropped.
    let mut profile = 1;
    let machine = architectural(abi::ARCH_X86_16, &mut profile);
    machine.set("cr0:64", 1);
    set_system(
        &machine,
        architectura::x86::regmap::RFLAGS_CONTROL,
        0x2_3002,
    );
    let mut stack = Vec::new();
    for slot in [0x2000u32, 0, 0x1_8228] {
        stack.extend_from_slice(&slot.to_le_bytes());
    }
    machine.write(0x8000, &stack);
    machine.load(0x1000, &[0x66, 0xcf]);
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(machine.pc(), 0x2000);
    assert_eq!(machine.get("rflags.control"), 0x3_3202);
}

/// A zero-initialized machine whose choices all resolve to ones (`ones`) or to
/// the default least permitted value, zero.
fn known_machine(arch: u32, ones: bool, log: &mut Vec<(u32, u32, u16)>) -> Machine {
    let machine = Machine::new(arch, abi::MACHINE_KNOWN_FLAGS);
    if ones {
        unsafe {
            archsem_machine_set_choice_handler(
                machine.raw,
                Some(choose_ones),
                log as *mut _ as *mut _,
            )
        };
    }
    machine
}

#[test]
fn x86_cmpxchg16b_without_lock_faults_on_a_misaligned_operand() {
    let mut log = Vec::new();
    let machine = known_machine(abi::ARCH_X86_64, false, &mut log);
    machine.write(0x4000, &[0; 32]);
    machine.set("rsi", 0x4008);
    machine.load(0x1000, &[0x48, 0x0f, 0xc7, 0x0e]); // cmpxchg16b [rsi]
    let outcome = machine.step();
    assert_eq!(outcome.exit, abi::EXIT_FAULT, "{outcome:?}");
    assert_eq!(outcome.detail, "#GP");
    assert_eq!(machine.pc(), 0x1000);
    assert!(machine.read(0x4000, 32).iter().all(|&byte| byte == 0));

    // Aligned: equal halves exchange RCX:RBX in and set ZF.
    machine.set("rsi", 0x4010);
    machine.set("rbx", 0x1111);
    machine.set("rcx", 0x2222);
    machine.load(0x1000, &[0x48, 0x0f, 0xc7, 0x0e]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("zf"), 1);
    assert_eq!(machine.read(0x4010, 1), [0x11]);
    assert_eq!(machine.read(0x4018, 1), [0x22]);

    // CMPXCHG8B has no alignment requirement.
    machine.set("rsi", 0x4004);
    machine.load(0x1000, &[0x0f, 0xc7, 0x0e]); // cmpxchg8b [rsi]
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
}

/// CMPXCHG r/m32 with a register destination, failure path, 64-bit mode:
/// implementation-defined key 8711 (1 = Intel's zero-extending write-back,
/// 0 = AMD leaves the destination). EAX gets the destination either way.
#[test]
fn x86_cmpxchg_r32_failure_write_back_is_implementation_defined() {
    for ones in [false, true] {
        let mut log = Vec::new();
        let machine = known_machine(abi::ARCH_X86_64, ones, &mut log);
        machine.set("rax", 0xdead_0000_0001);
        machine.set("rcx", 0xffff_ffff_0000_0002);
        machine.load(0x1000, &[0x0f, 0xb1, 0xc1]); // cmpxchg ecx, eax
        assert_eq!(machine.step().exit, abi::EXIT_NEXT);
        assert_eq!(machine.get("zf"), 0);
        assert_eq!(machine.get("rax"), 2);
        let expected = if ones { 2 } else { 0xffff_ffff_0000_0002 };
        assert_eq!(machine.get("rcx"), expected, "writes back: {ones}");
        if ones {
            assert!(log.contains(&(
                abi::CHOICE_KIND_IMPLEMENTATION_DEFINED,
                abi::CHOICE_DOMAIN_ANY,
                1
            )));
        }
    }
}

/// The plain (non-LOCK) CMPXCHG memory form writes the old value back on
/// failure and loads it into the accumulator.
#[test]
fn x86_cmpxchg_memory_failure_loads_the_accumulator() {
    let mut log = Vec::new();
    let machine = known_machine(abi::ARCH_X86_64, false, &mut log);
    machine.write(0x4000, &0x0123_4567u32.to_le_bytes());
    machine.set("rax", 0xffff_ffff_0000_0000);
    machine.set("rdi", 0x4000);
    machine.set("rcx", 0x89);
    machine.load(0x1000, &[0x0f, 0xb1, 0x0f]); // cmpxchg [rdi], ecx
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("rax"), 0x0123_4567);
    assert_eq!(machine.read(0x4000, 4), 0x0123_4567u32.to_le_bytes());
}

/// BT/BTS with a register bit offset into memory form the word displacement
/// at the operand width before adding it at the address width.
#[test]
fn x86_bit_string_offsets_are_formed_at_the_operand_width() {
    // REAL16: `bt [bx], eax` with eax = 0x10000 tests bit 0 of 0x100 + 0x2000.
    let mut log = Vec::new();
    let machine = known_machine(abi::ARCH_X86_16, false, &mut log);
    machine.write(0x100, &[0]);
    machine.write(0x2100, &[0x01]);
    machine.set("bx", 0x100);
    machine.set("eax", 0x10000);
    machine.load(0x1000, &[0x66, 0x0f, 0xa3, 0x07]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("cf"), 1);

    // Plain and LOCK BTS take the same word.
    for code in [
        &[0x66, 0x0f, 0xab, 0x07][..],
        &[0xf0, 0x66, 0x0f, 0xab, 0x07][..],
    ] {
        let machine = known_machine(abi::ARCH_X86_16, false, &mut log);
        machine.set("bx", 0x100);
        machine.set("eax", 0x10003);
        machine.write(0x100, &[0]);
        machine.write(0x2100, &[0]);
        machine.load(0x1000, code);
        assert_eq!(machine.step().exit, abi::EXIT_NEXT, "{code:02x?}");
        assert_eq!(machine.read(0x2100, 1), [0x08], "{code:02x?}");
        assert_eq!(machine.read(0x100, 1), [0x00], "{code:02x?}");
    }

    // LONG64: a negative offset selects the preceding qword.
    let machine = known_machine(abi::ARCH_X86_64, false, &mut log);
    machine.set("rdi", 0x4010);
    machine.set("rcx", u64::MAX);
    machine.write(0x4008, &[0; 16]);
    machine.load(0x1000, &[0x48, 0x0f, 0xab, 0x0f]); // bts [rdi], rcx
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.read(0x4008, 8), (1u64 << 63).to_le_bytes());

    // LONG64 with 67h: the displacement wraps at the 32-bit address size,
    // 0xf000_0000 + 0x2000_0000 -> 0x1000_0000 (not 0x1_1000_0000).
    let machine = known_machine(abi::ARCH_X86_64, false, &mut log);
    machine.set("rsi", 0xf000_0000);
    machine.set("rbx", 0x1_0000_0005);
    machine.write(0x1000_0000, &[0]);
    machine.write(0x1_1000_0000, &[0]);
    machine.load(0x1000, &[0x67, 0x48, 0x0f, 0xab, 0x1e]); // bts [esi], rbx
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.read(0x1000_0000, 1), [0x20]);
    assert_eq!(machine.read(0x1_1000_0000, 1), [0x00]);
}

/// SDM-undefined integer flags are unspecified choices, so a choice handler
/// returning ones observes them where a fixed formula used to answer.
///
/// The handler declines implementation-defined requests, keeping the generic
/// machine profile: a measured profile (e.g. the 386EX bit-test profile, which
/// derives OF from the rotated operand) may define a flag the SDM leaves
/// undefined, and that would answer for it instead of the choice.
#[test]
fn x86_undefined_bit_test_shift_and_rotate_flags_are_choices() {
    unsafe extern "C" fn choose_unspecified_ones(
        context: *mut std::ffi::c_void,
        request: *const abi::ChoiceRequest,
        value: *mut u64,
    ) -> std::ffi::c_int {
        if unsafe { (*request).kind } != abi::CHOICE_KIND_UNSPECIFIED {
            return 0;
        }
        unsafe { choose_ones(context, request, value) }
    }

    let run = |code: &[u8], setup: &dyn Fn(&Machine), flag: &str| {
        let mut values = Vec::new();
        for ones in [false, true] {
            let mut log = Vec::new();
            let machine = known_machine(abi::ARCH_X86_64, false, &mut log);
            if ones {
                unsafe {
                    archsem_machine_set_choice_handler(
                        machine.raw,
                        Some(choose_unspecified_ones),
                        &mut log as *mut _ as *mut _,
                    )
                };
            }
            machine.write(0x4000, &[0; 8]);
            setup(&machine);
            machine.load(0x1000, code);
            assert_eq!(machine.step().exit, abi::EXIT_NEXT, "{code:02x?}");
            values.push(machine.get(flag));
        }
        values
    };
    // bt [rdi], eax: OF is undefined for the memory bit-string form.
    let bt = run(&[0x0f, 0xa3, 0x07], &|m| m.set("rdi", 0x4000), "of");
    assert_eq!(bt, [0, 1]);
    // shl al, 8: CF is undefined once the count reaches the operand width
    // (bit 0, the last bit shifted out, is set).
    let shl = run(&[0xc0, 0xe0, 0x08], &|m| m.set("rax", 1), "cf");
    assert_eq!(shl, [0, 1]);
    // shr ax, 16: likewise for the 16-bit form (bit 15 set).
    let shr = run(&[0x66, 0xc1, 0xe8, 0x10], &|m| m.set("rax", 0x8000), "cf");
    assert_eq!(shr, [0, 1]);
    // A nonzero multi-bit rotate has an unspecified OF.
    let rcl = run(&[0xc0, 0xd0, 2], &|m| m.set("rax", 0x81), "of");
    assert_eq!(rcl, [0, 1]);
}

#[test]
fn x86_effective_zero_carry_rotates_preserve_the_operand_and_flags() {
    // RCL AL,9 and RCR AX,17 rotate the carry and operand by one full turn.
    for code in [&[0xc0, 0xd0, 9][..], &[0x66, 0xc1, 0xd8, 17]] {
        for cf in [0, 1] {
            for of in [0, 1] {
                let mut log = Vec::new();
                let machine = known_machine(abi::ARCH_X86_64, false, &mut log);
                machine.set("rax", 0x5a5a_8001);
                machine.set("cf", cf);
                machine.set("of", of);
                machine.load(0x1000, code);
                assert_eq!(machine.step().exit, abi::EXIT_NEXT);
                assert_eq!(machine.get("rax"), 0x5a5a_8001);
                assert_eq!((machine.get("cf"), machine.get("of")), (cf, of));
            }
        }
    }
}

/// BSF/BSR with a zero source leave the destination's operand-size bits
/// unchanged. For r32 in 64-bit mode, implementation-defined key 8710 decides
/// whether RAX[63:32] is preserved (1, AMD) or cleared (0, Intel).
///
/// All ones is outside the domain of the enumerated status-flag profile
/// (key 8720, values 0..=5), so the `ones` handler declines enumerated
/// choices, leaving them at their least value.
#[test]
fn x86_bit_scan_zero_source_leaves_the_destination() {
    unsafe extern "C" fn choose_free_ones(
        context: *mut std::ffi::c_void,
        request: *const abi::ChoiceRequest,
        value: *mut u64,
    ) -> std::ffi::c_int {
        if unsafe { (*request).domain } == abi::CHOICE_DOMAIN_FINITE {
            return 0;
        }
        unsafe { choose_ones(context, request, value) }
    }

    const OLD: u64 = 0x1b5a_71dd_f52b_2409;
    let scan = |code: &[u8], ones: bool| {
        let mut log = Vec::new();
        let machine = known_machine(abi::ARCH_X86_64, false, &mut log);
        if ones {
            unsafe {
                archsem_machine_set_choice_handler(
                    machine.raw,
                    Some(choose_free_ones),
                    &mut log as *mut _ as *mut _,
                )
            };
        }
        machine.set("rax", OLD);
        machine.set("rbx", 0xa909_118b_0000_0000);
        machine.load(0x1000, code);
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_NEXT, "{code:02x?}: {outcome:?}");
        assert_eq!(machine.get("zf"), 1, "{code:02x?}");
        machine.get("rax")
    };
    for code in [&[0x0f, 0xbc, 0xc3][..], &[0x0f, 0xbd, 0xc3][..]] {
        assert_eq!(scan(code, false), OLD & 0xffff_ffff, "{code:02x?}");
        assert_eq!(scan(code, true), OLD, "{code:02x?}");
    }
    // bsf ax, bx / bsr ax, bx: BX is zero, AX untouched.
    for code in [&[0x66, 0x0f, 0xbc, 0xc3][..], &[0x66, 0x0f, 0xbd, 0xc3][..]] {
        assert_eq!(scan(code, false), OLD, "{code:02x?}");
    }
    // bsf rax, rcx with rcx = 0 (rcx is zero-initialized).
    for code in [&[0x48, 0x0f, 0xbc, 0xc1][..], &[0x48, 0x0f, 0xbd, 0xc1][..]] {
        assert_eq!(scan(code, false), OLD, "{code:02x?}");
    }
}

/// Quiet IEEE compares on binary32/64 through the host, for the x86 compare
/// tests below. It cannot flush: it declines any subnormal operand that
/// arrives while `denormals_are_zero` is set, so MXCSR.DAZ must already have
/// been applied by the semantics. It reports INVALID for an sNaN operand (the
/// quiet vocabulary) and SUBNORMAL_INPUT for a subnormal one.
unsafe extern "C" fn quiet_compare_handler(
    _context: *mut std::ffi::c_void,
    request: *const abi::FpRequest,
    result: *mut u64,
    status: *mut u32,
) -> std::ffi::c_int {
    let request = unsafe { &*request };
    if request.kind != abi::FP_COMPARE || !matches!(request.bits, 32 | 64) {
        return abi::FP_UNSUPPORTED;
    }
    let (mantissa, exponent_mask, quiet_bit) = if request.bits == 32 {
        (23, 0xff_u64, 1_u64 << 22)
    } else {
        (52, 0x7ff_u64, 1_u64 << 51)
    };
    let classify = |raw: u64| {
        let exponent = (raw >> mantissa) & exponent_mask;
        let fraction = raw & ((1 << mantissa) - 1);
        let subnormal = exponent == 0 && fraction != 0;
        let signalling = exponent == exponent_mask && fraction != 0 && fraction & quiet_bit == 0;
        (subnormal, signalling)
    };
    let (a_raw, b_raw) = (request.operands[0][0], request.operands[1][0]);
    let (a_sub, a_snan) = classify(a_raw);
    let (b_sub, b_snan) = classify(b_raw);
    if request.denormals_are_zero != 0 && (a_sub || b_sub) {
        return abi::FP_UNSUPPORTED;
    }
    let (a, b) = if request.bits == 32 {
        (
            f64::from(f32::from_bits(a_raw as u32)),
            f64::from(f32::from_bits(b_raw as u32)),
        )
    } else {
        (f64::from_bits(a_raw), f64::from_bits(b_raw))
    };
    let unordered = a.is_nan() || b.is_nan();
    let value = match request.op {
        abi::FPCMP_OEQ => a == b,
        abi::FPCMP_ONE => !unordered && a != b,
        abi::FPCMP_OLT => a < b,
        abi::FPCMP_OLE => a <= b,
        abi::FPCMP_OGT => a > b,
        abi::FPCMP_OGE => a >= b,
        abi::FPCMP_ORD => !unordered,
        abi::FPCMP_UNO => unordered,
        abi::FPCMP_UEQ => unordered || a == b,
        abi::FPCMP_UNE => unordered || a != b,
        _ => return abi::FP_UNSUPPORTED,
    };
    let mut flags = 0;
    if a_snan || b_snan {
        flags |= abi::FP_STATUS_INVALID;
    }
    if a_sub || b_sub {
        flags |= abi::FP_STATUS_SUBNORMAL_INPUT;
    }
    unsafe {
        *result = u64::from(value);
        *status = flags;
    }
    abi::FP_VALUE_AND_STATUS
}

fn set_vector(machine: &Machine, name: &str, limbs: &[u64]) {
    let name = CString::new(name).unwrap();
    let status = unsafe {
        archsem_machine_set_register(
            machine.raw,
            name.as_ptr(),
            limbs.as_ptr(),
            limbs.len(),
            ptr::null_mut(),
        )
    };
    assert_eq!(status, abi::STATUS_OK);
}

/// Enable SSE and AVX the way an operating system does: CR0.EM and CR0.TS
/// clear; CR4.OSFXSR, CR4.OSXMMEXCPT and CR4.OSXSAVE set; and XCR0 enabling
/// the x87, SSE and AVX state components.
fn enable_simd(machine: &Machine) {
    machine.set("cr0:64", 0);
    machine.set("cr4:64", (1 << 9) | (1 << 10) | (1 << 18));
    set_system(machine, architectura::x86::regmap::XCR0, 7);
}

/// MXCSR.DAZ reads a denormal COMISS/UCOMISS source as zero, so comparing the
/// smallest binary32 denormal with +0 reports equal and raises no DE. Without
/// DAZ the denormal compares greater and DE is set.
#[test]
fn x86_comiss_reads_a_denormal_as_zero_under_daz() {
    for (name, code) in [
        ("comiss", &[0x0f, 0x2f, 0xc1][..]),
        ("ucomiss", &[0x0f, 0x2e, 0xc1][..]),
        ("vcomiss", &[0xc5, 0xf8, 0x2f, 0xc1][..]),
    ] {
        for (mxcsr, zf, mxcsr_after) in [
            (0x1fc0, 1, 0x1fc0), // DAZ: +denormal reads as +0.0, equal, no DE
            (0x1f80, 0, 0x1f82), // IEEE: +denormal > +0.0, DE
        ] {
            let machine = Machine::new(abi::ARCH_X86_64, 0);
            unsafe {
                archsem_machine_set_fp_handler(
                    machine.raw,
                    Some(quiet_compare_handler),
                    ptr::null_mut(),
                )
            };
            enable_simd(&machine);
            set_vector(&machine, "xmm0", &[0x0000_0001, 0]);
            set_vector(&machine, "xmm1", &[0, 0]);
            machine.set("mxcsr", mxcsr);
            machine.load(0x1000, code);
            let outcome = machine.step();
            assert_eq!(
                outcome.exit,
                abi::EXIT_NEXT,
                "{name} mxcsr={mxcsr:#x}: {outcome:?}"
            );
            assert_eq!(
                (machine.get("zf"), machine.get("pf"), machine.get("cf")),
                (zf, 0, 0),
                "{name} mxcsr={mxcsr:#x}"
            );
            assert_eq!(machine.get("mxcsr"), mxcsr_after, "{name} mxcsr={mxcsr:#x}");
        }
    }
}

/// VCMPPS imm8[4] flips each predicate between its signalling and quiet form:
/// with a QNaN operand, GT_OS (0x0E) raises IE and GT_OQ (0x1E) does not; EQ_OQ
/// (0x00) does not and EQ_OS (0x10) does; TRUE_UQ (0x0F) does not and TRUE_US
/// (0x1F) does. The legacy CMPPS table keeps LT (1) signalling and EQ (0) quiet.
#[test]
fn x86_vcmpps_imm8_bit_4_selects_the_signalling_form() {
    const QNAN: u64 = 0x7fc0_0000_7fc0_0000;
    const ONE: u64 = 0x3f80_0000_3f80_0000;
    let run = |code: &[u8]| {
        let machine = Machine::new(abi::ARCH_X86_64, 0);
        enable_simd(&machine);
        unsafe {
            archsem_machine_set_fp_handler(
                machine.raw,
                Some(quiet_compare_handler),
                ptr::null_mut(),
            )
        };
        set_vector(&machine, "xmm0", &[QNAN, QNAN]);
        set_vector(&machine, "xmm1", &[QNAN, QNAN]);
        set_vector(&machine, "xmm2", &[ONE, ONE]);
        machine.set("mxcsr", 0x1f80);
        machine.load(0x1000, code);
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_NEXT, "{code:02x?}: {outcome:?}");
        (machine.get_wide("xmm0").unwrap(), machine.get("mxcsr") & 1)
    };
    // vcmpps xmm0, xmm1, xmm2, imm8
    for (imm, mask, ie) in [
        (0x0e, 0, 1),        // GT_OS
        (0x1e, 0, 0),        // GT_OQ
        (0x00, 0, 0),        // EQ_OQ
        (0x10, 0, 1),        // EQ_OS
        (0x0f, u64::MAX, 0), // TRUE_UQ
        (0x1f, u64::MAX, 1), // TRUE_US
        (0x11, 0, 0),        // LT_OQ
        (0x01, 0, 1),        // LT_OS
    ] {
        assert_eq!(
            run(&[0xc5, 0xf0, 0xc2, 0xc2, imm]),
            (vec![mask, mask], ie),
            "vcmpps imm8 {imm:#04x}"
        );
    }
    // cmpps xmm0, xmm2, imm8: xmm0 holds the QNaNs.
    for (imm, ie) in [(0x00, 0), (0x01, 1), (0x03, 0), (0x05, 1)] {
        assert_eq!(run(&[0x0f, 0xc2, 0xc2, imm]).1, ie, "cmpps imm8 {imm:#04x}");
    }
}

/// The VEX.128 PCMPxSTRM forms zero XMM0 bits (MAXVL-1:128); the legacy SSE
/// forms leave them unchanged.
#[test]
fn x86_vex_pcmpstrm_zeroes_the_upper_xmm0_lanes() {
    for (name, code, vex) in [
        (
            "vpcmpistrm",
            &[0xc4, 0xe3, 0x79, 0x62, 0xc1, 0x40][..],
            true,
        ),
        (
            "vpcmpestrm",
            &[0xc4, 0xe3, 0x79, 0x60, 0xc1, 0x40][..],
            true,
        ),
        (
            "pcmpistrm",
            &[0x66, 0x0f, 0x3a, 0x62, 0xc1, 0x40][..],
            false,
        ),
        (
            "pcmpestrm",
            &[0x66, 0x0f, 0x3a, 0x60, 0xc1, 0x40][..],
            false,
        ),
    ] {
        let machine = Machine::new(abi::ARCH_X86_64, 0);
        enable_simd(&machine);
        set_vector(&machine, "zmm0", &[0x6463_6261, 0, 5, 5, 6, 6, 7, 7]);
        set_vector(&machine, "zmm1", &[0x6463_6261, 0, 0, 0, 0, 0, 0, 0]);
        machine.set("rax", 4);
        machine.set("rdx", 4);
        machine.load(0x1000, code);
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_NEXT, "{name}: {outcome:?}");
        let upper = machine.get_wide("zmm0").unwrap()[2..].to_vec();
        let expected = if vex {
            vec![0; 6]
        } else {
            vec![5, 5, 6, 6, 7, 7]
        };
        assert_eq!(upper, expected, "{name}");
    }
}

/// PCMPxSTRx follow SDM Exceptions Type 4: the legacy forms need CR0.EM clear
/// and CR4.OSFXSR set, the VEX forms CR4.OSXSAVE and XCR0[2:1], and both raise
/// #NM while CR0.TS is set.
#[test]
fn x86_pcmpstr_forms_check_sse_and_avx_activation() {
    const CR0_EM: u64 = 1 << 2;
    const CR0_TS: u64 = 1 << 3;
    const CR4_ENABLED: u64 = (1 << 9) | (1 << 10) | (1 << 18);
    const CR4_OSFXSR: u64 = 1 << 9;
    const CR4_OSXSAVE: u64 = 1 << 18;
    for (name, code, vex) in [
        (
            "pcmpestri",
            &[0x66, 0x0f, 0x3a, 0x61, 0xc1, 0x00][..],
            false,
        ),
        (
            "pcmpestrm",
            &[0x66, 0x0f, 0x3a, 0x60, 0xc1, 0x00][..],
            false,
        ),
        (
            "pcmpistri",
            &[0x66, 0x0f, 0x3a, 0x63, 0xc1, 0x00][..],
            false,
        ),
        (
            "pcmpistrm",
            &[0x66, 0x0f, 0x3a, 0x62, 0xc1, 0x00][..],
            false,
        ),
        (
            "vpcmpestri",
            &[0xc4, 0xe3, 0x79, 0x61, 0xc1, 0x00][..],
            true,
        ),
        (
            "vpcmpestrm",
            &[0xc4, 0xe3, 0x79, 0x60, 0xc1, 0x00][..],
            true,
        ),
        (
            "vpcmpistri",
            &[0xc4, 0xe3, 0x79, 0x63, 0xc1, 0x00][..],
            true,
        ),
        (
            "vpcmpistrm",
            &[0xc4, 0xe3, 0x79, 0x62, 0xc1, 0x00][..],
            true,
        ),
    ] {
        // (case, CR0, CR4, XCR0, expected fault)
        let mut cases = vec![
            ("enabled", 0, CR4_ENABLED, 7, None),
            ("CR0.TS", CR0_TS, CR4_ENABLED, 7, Some("#NM")),
        ];
        if vex {
            cases.extend([
                ("CR0.EM", CR0_EM, CR4_ENABLED, 7, None),
                ("no OSXSAVE", 0, CR4_ENABLED & !CR4_OSXSAVE, 7, Some("#UD")),
                ("XCR0 without YMM", 0, CR4_ENABLED, 3, Some("#UD")),
            ]);
        } else {
            cases.extend([
                ("CR0.EM", CR0_EM, CR4_ENABLED, 7, Some("#UD")),
                ("no OSFXSR", 0, CR4_ENABLED & !CR4_OSFXSR, 7, Some("#UD")),
                ("XCR0 without YMM", 0, CR4_ENABLED, 3, None),
            ]);
        }
        for (case, cr0, cr4, xcr0, fault) in cases {
            let machine = Machine::new(abi::ARCH_X86_64, 0);
            machine.set("cr0:64", cr0);
            machine.set("cr4:64", cr4);
            set_system(&machine, architectura::x86::regmap::XCR0, xcr0);
            set_vector(&machine, "zmm0", &[0x6463_6261, 0, 0, 0, 0, 0, 0, 0]);
            set_vector(&machine, "zmm1", &[0x6463_6261, 0, 0, 0, 0, 0, 0, 0]);
            machine.set("rax", 4);
            machine.set("rdx", 4);
            machine.load(0x1000, code);
            let outcome = machine.step();
            match fault {
                None => assert_eq!(outcome.exit, abi::EXIT_NEXT, "{name} {case}: {outcome:?}"),
                Some(fault) => {
                    assert_eq!(outcome.exit, abi::EXIT_FAULT, "{name} {case}: {outcome:?}");
                    assert_eq!(outcome.detail, fault, "{name} {case}");
                }
            }
        }
    }
}

/// binary32 -> int32 truncation through the host, for the CVTT test below. Like
/// `quiet_compare_handler` it cannot flush, so it declines a subnormal operand
/// that arrives while `denormals_are_zero` is set.
unsafe extern "C" fn truncating_f32_handler(
    _context: *mut std::ffi::c_void,
    request: *const abi::FpRequest,
    result: *mut u64,
    status: *mut u32,
) -> std::ffi::c_int {
    let request = unsafe { &*request };
    if request.kind != abi::FP_TO_INTEGER
        || request.bits != 32
        || request.is_signed == 0
        || request.round != abi::ROUND_ZERO
    {
        return abi::FP_UNSUPPORTED;
    }
    let raw = request.operands[0][0] as u32;
    let subnormal = raw & 0x7f80_0000 == 0 && raw & 0x007f_ffff != 0;
    if request.denormals_are_zero != 0 && subnormal {
        return abi::FP_UNSUPPORTED;
    }
    let value = f64::from(f32::from_bits(raw));
    let truncated = value.trunc();
    let mut flags = 0;
    if truncated != value {
        flags |= abi::FP_STATUS_INEXACT;
    }
    if subnormal {
        flags |= abi::FP_STATUS_SUBNORMAL_INPUT;
    }
    unsafe {
        *result = u64::from(truncated as i32 as u32);
        *status = flags;
    }
    abi::FP_VALUE_AND_STATUS
}

/// MIN/MAX select the second operand on unordered comparisons. A quiet NaN
/// raises IE even though the underlying quiet comparison reports no invalid
/// status. A denormal in the same lane cannot also raise DE.
#[test]
fn x86_min_max_select_the_rhs_and_accumulate_invalid_for_either_nan() {
    for (prefix, double, packed) in [
        (None, false, true),
        (Some(0x66), true, true),
        (Some(0xf3), false, false),
        (Some(0xf2), true, false),
    ] {
        let (one, qnan, snan) = if double {
            (1f64.to_bits(), 0x7ff8_0000_0000_0042, 0x7ff0_0000_0000_0042)
        } else {
            (u64::from(1f32.to_bits()), 0x7fc0_0042, 0x7f80_0042)
        };
        // Exercise the last lane of packed forms and lane zero of scalar forms.
        let vector = |lane| match (packed, double) {
            (true, false) => [0, lane << 32],
            (true, true) => [0, lane],
            (false, _) => [lane, 0],
        };
        for opcode in [0x5d, 0x5f] {
            let code: Vec<_> = prefix.into_iter().chain([0x0f, opcode, 0xc1]).collect();
            for (lhs, rhs, raised) in [
                (qnan, 1, 1),
                (1, qnan, 1),
                (one, snan, 1),
                (snan, one, 1),
                (one, one, 0),
            ] {
                let machine = Machine::new(abi::ARCH_X86_64, 0);
                unsafe {
                    archsem_machine_set_fp_handler(
                        machine.raw,
                        Some(quiet_compare_handler),
                        ptr::null_mut(),
                    )
                };
                set_vector(&machine, "xmm0", &vector(lhs));
                set_vector(&machine, "xmm1", &vector(rhs));
                machine.set("mxcsr", 0x1f84); // All exceptions masked, ZE already sticky.
                enable_simd(&machine);
                machine.load(0x1000, &code);
                assert_eq!(machine.step().exit, abi::EXIT_NEXT, "{code:02x?}");
                assert_eq!(
                    machine.get_wide("xmm0").unwrap(),
                    vector(rhs),
                    "{code:02x?}"
                );
                assert_eq!(
                    machine.get("mxcsr"),
                    0x1f84 | raised,
                    "{code:02x?} {lhs:x} {rhs:x}"
                );
            }
        }
    }
}

/// MXCSR.DAZ applies lane-wise to MINPS: a denormal SRC1 lane is read as a zero
/// of its sign, so that zero (not the denormal) is what MIN selects, and DE is
/// not raised. Without DAZ the denormal itself is selected and DE is set.
#[test]
fn x86_minps_selects_flushed_denormal_lanes_under_daz() {
    // minps xmm0, xmm1
    // SRC1 = [+denormal, -denormal, 1.0, 2.0], SRC2 = [1.0, 1.0, 2.0, 1.0]
    for (mxcsr, expected, mxcsr_after) in [
        (
            0x1fc0,
            [0x8000_0000_0000_0000_u64, 0x3f80_0000_3f80_0000],
            0x1fc0,
        ),
        (
            0x1f80,
            [0x8000_0002_0000_0001_u64, 0x3f80_0000_3f80_0000],
            0x1f82,
        ),
    ] {
        let machine = Machine::new(abi::ARCH_X86_64, 0);
        enable_simd(&machine);
        unsafe {
            archsem_machine_set_fp_handler(
                machine.raw,
                Some(quiet_compare_handler),
                ptr::null_mut(),
            )
        };
        set_vector(
            &machine,
            "xmm0",
            &[0x8000_0002_0000_0001, 0x4000_0000_3f80_0000],
        );
        set_vector(
            &machine,
            "xmm1",
            &[0x3f80_0000_3f80_0000, 0x3f80_0000_4000_0000],
        );
        machine.set("mxcsr", mxcsr);
        machine.load(0x1000, &[0x0f, 0x5d, 0xc1]);
        let outcome = machine.step();
        assert_eq!(
            outcome.exit,
            abi::EXIT_NEXT,
            "mxcsr={mxcsr:#x}: {outcome:?}"
        );
        assert_eq!(
            machine.get_wide("xmm0").unwrap(),
            expected,
            "mxcsr={mxcsr:#x}"
        );
        assert_eq!(machine.get("mxcsr"), mxcsr_after, "mxcsr={mxcsr:#x}");
    }
}

/// CVTTPS2DQ can report invalid and precision. The fractional normal lanes
/// raise precision with either DAZ setting. Subnormal inputs never raise DE.
#[test]
fn x86_cvttps2dq_flushes_denormal_lanes_under_daz() {
    // cvttps2dq xmm0, xmm1; xmm1 = [+denormal, -denormal, 1.5, 2.5]
    for (mxcsr, mxcsr_after) in [(0x1fc0, 0x1fe0), (0x1f80, 0x1fa0)] {
        let machine = Machine::new(abi::ARCH_X86_64, 0);
        unsafe {
            archsem_machine_set_fp_handler(
                machine.raw,
                Some(truncating_f32_handler),
                ptr::null_mut(),
            )
        };
        set_vector(
            &machine,
            "xmm1",
            &[0x8000_0001_0000_0001, 0x4020_0000_3fc0_0000],
        );
        machine.set("mxcsr", mxcsr);
        enable_simd(&machine);
        machine.load(0x1000, &[0xf3, 0x0f, 0x5b, 0xc1]);
        let outcome = machine.step();
        assert_eq!(
            outcome.exit,
            abi::EXIT_NEXT,
            "mxcsr={mxcsr:#x}: {outcome:?}"
        );
        assert_eq!(
            machine.get_wide("xmm0").unwrap(),
            [0, 0x0000_0002_0000_0001],
            "mxcsr={mxcsr:#x}"
        );
        assert_eq!(machine.get("mxcsr"), mxcsr_after, "mxcsr={mxcsr:#x}");
    }
}

#[test]
fn real_mode_67h_addresses_use_the_full_32_bit_offset() {
    // lea eax, [eax + ecx] at address size 32: the 32-bit offset, not its low
    // 16 bits.
    let machine = flat16(0, 2);
    machine.set("eax", 0x12345);
    machine.set("ecx", 0x10000);
    machine.load(0x1000, &[0x66, 0x67, 0x8d, 0x04, 0x08]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("eax"), 0x22345);

    // mov eax, [eax + ecx] reads 10010h.
    let machine = flat16(0, 2);
    machine.set("eax", 0x10);
    machine.set("ecx", 0x10000);
    machine.write(0x10010, &0xdead_beefu32.to_le_bytes());
    machine.load(0x1000, &[0x66, 0x67, 0x8b, 0x04, 0x08]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("eax"), 0xdead_beef);

    // mov ax, [10000h] (moffs32).
    let machine = flat16(0, 2);
    machine.write(0x10000, &[0x34, 0x12]);
    machine.load(0x1000, &[0x67, 0xa1, 0x00, 0x00, 0x01, 0x00]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("ax"), 0x1234);

    // xlat with ebx = 10000h, al = 5 reads 10005h.
    let machine = flat16(0, 2);
    machine.set("ebx", 0x10000);
    machine.set("al", 5);
    machine.write(0x10005, &[0x77]);
    machine.load(0x1000, &[0x67, 0xd7]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("al"), 0x77);

    // movsb through esi/edi copies 10000h to 20000h.
    let machine = flat16(0, 2);
    machine.set("esi", 0x10000);
    machine.set("edi", 0x20000);
    machine.write(0x10000, &[0x5a]);
    machine.load(0x1000, &[0x67, 0xa4]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.read(0x20000, 1), [0x5a]);
    assert_eq!(machine.get("esi"), 0x10001);
    assert_eq!(machine.get("edi"), 0x20001);
}

#[test]
fn real_mode_word_at_offset_ffff_is_contiguous_flat_and_faults_architecturally() {
    // Flat model: mov ax, [bx] with bx = FFFFh covers FFFFh and 10000h.
    let machine = flat16(0, 2);
    machine.set("rbx", 0xffff);
    machine.write(0x0, &[0x33]);
    machine.write(0xffff, &[0x11, 0x22]);
    machine.load(0x1000, &[0x8b, 0x07]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("ax"), 0x2211);

    // Architectural model, 64 KiB DS limit: the word's last byte is past the
    // limit, and so is a 32-bit (`67`) offset of 10010h. Both are #GP(0).
    for (code, rax, rbx, rcx) in [
        (&[0x8b, 0x07][..], 0, 0xffff, 0),
        (&[0x66, 0x67, 0x8b, 0x04, 0x08][..], 0x10, 0, 0x10000),
    ] {
        let mut profile = 1;
        let machine = architectural(abi::ARCH_X86_16, &mut profile);
        machine.set("rax", rax);
        machine.set("rbx", rbx);
        machine.set("rcx", rcx);
        machine.load(0x1000, code);
        let outcome = machine.step();
        assert_eq!(outcome.exit, abi::EXIT_FAULT, "{code:02x?}: {outcome:?}");
        assert_eq!(outcome.detail, "#GP", "{code:02x?}");
        assert_eq!(outcome.error_code, Some(0), "{code:02x?}");
        assert_eq!(machine.pc(), 0x1000, "{code:02x?}");
    }
}

#[test]
fn lea_ignores_the_segment_base() {
    // lea rax, fs:[rax]: the offset only; the FS base is not added.
    let machine = Machine::new(abi::ARCH_X86_64, 0);
    machine.set("fs.base", 0x10000);
    machine.set("rax", 0x1000);
    machine.load(0x1000, &[0x64, 0x48, 0x8d, 0x00]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("rax"), 0x1000);
}

#[test]
fn real_mode_32_bit_near_transfers_reach_the_full_eip() {
    // jmp rel32 under 66h lands at 11006h ...
    let machine = flat16(0, 2);
    machine.load(0x1000, &[0x66, 0xe9, 0x00, 0x00, 0x01, 0x00]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.pc(), 0x11006);

    // ... and so do a 32-bit RET popping 11006h and jmp eax.
    let machine = flat16(0, 2);
    machine.write(0x8000, &0x11006u32.to_le_bytes());
    machine.load(0x1000, &[0x66, 0xc3]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.pc(), 0x11006);
    assert_eq!(machine.get("sp"), 0x8004);

    let machine = flat16(0, 2);
    machine.set("eax", 0x11006);
    machine.load(0x1000, &[0x66, 0xff, 0xe0]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.pc(), 0x11006);
}

#[test]
fn real_mode_stack_offsets_still_wrap_at_sixteen_bits() {
    // The flat model widens a 16-bit offset to the 32-bit linear width, but
    // SP itself wraps: push ax with SP = 0 stores at FFFEh, not FFFFFFFEh.
    let machine = flat16(0, 2);
    machine.set("sp", 0);
    machine.set("ax", 0x1234);
    machine.write(0xfffe, &[0, 0]);
    machine.load(0x1000, &[0x50]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.memory_writes(), [(0xfffe, vec![0x34, 0x12])]);
    assert_eq!(machine.get("sp"), 0xfffe);
    // pop ax back: SP wraps forward to 0.
    machine.load(0x1001, &[0x58]);
    assert_eq!(machine.step().exit, abi::EXIT_NEXT);
    assert_eq!(machine.get("ax"), 0x1234);
    assert_eq!(machine.get("sp"), 0);
}

#[test]
fn aarch64_fixed_point_converts_execute_natively_without_custom_opaque_handler() {
    let bind = |machine: &Machine| {
        // Enable FP16 (bit 26) and AdvSIMD (bit 52), plus SIMD access permission (bit 2).
        let features = (1u64 << 26) | (1u64 << 52);
        let permissions = 1u8 << 2;
        unsafe {
            archsem_machine_set_opaque_handler(machine.raw, None, ptr::null_mut());
            assert_eq!(
                archsem_machine_bind_arm64(
                    machine.raw,
                    128,
                    128,
                    features,
                    permissions,
                    ptr::null_mut(),
                ),
                abi::STATUS_OK
            );
        }
    };

    // 1. Issue #16 reproducer: `ucvtf d0, w8, #3` (`0x1e43_f500`), `(double)1000 * 0.125 = 125.0`.
    let m = Machine::new(abi::ARCH_AARCH64, 0);
    bind(&m);
    m.set("fpcr", 0);
    m.set("fpsr", 0);
    m.set("x8", 1000);
    m.load(0x1000, &0x1e43_f500_u32.to_le_bytes());
    let outcome = m.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(
        m.get_wide("q0").unwrap(),
        [125.0_f64.to_bits(), 0],
        "ucvtf d0, w8, #3 must compute 1000 * 2^-3 = 125.0"
    );

    // 2. `scvtf s0, w1, #8` (`0x1e02_e020`): `-384 * 2^-8 = -1.5f`.
    let m = Machine::new(abi::ARCH_AARCH64, 0);
    bind(&m);
    m.set("fpcr", 0);
    m.set("fpsr", 0);
    m.set("x1", (-384i32 as u32) as u64);
    m.load(0x1000, &0x1e02_e020_u32.to_le_bytes());
    let outcome = m.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(m.get_wide("q0").unwrap(), [(-1.5_f32).to_bits() as u64, 0]);

    // 3. `fcvtzs w4, s5, #7` (`0x1e18_e4a4`): `trunc(-1.5f * 128) = -192`.
    let m = Machine::new(abi::ARCH_AARCH64, 0);
    bind(&m);
    m.set("fpcr", 0);
    m.set("fpsr", 0);
    m.set("q5", (-1.5_f32).to_bits() as u64);
    m.load(0x1000, &0x1e18_e4a4_u32.to_le_bytes());
    let outcome = m.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(m.get("x4"), (-192i32 as u32) as u64);

    // 4. `fcvtzu x6, d7, #32` (`0x9e59_80e6`): `trunc(1.5 * 2^32) = 0x1_8000_0000`.
    let m = Machine::new(abi::ARCH_AARCH64, 0);
    bind(&m);
    m.set("fpcr", 0);
    m.set("fpsr", 0);
    m.set("q7", 1.5_f64.to_bits());
    m.load(0x1000, &0x9e59_80e6_u32.to_le_bytes());
    let outcome = m.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(m.get("x6"), 0x1_8000_0000);

    // 5. FP16 `scvtf h0, w1, #3` (`0x1ec2_f420`): `-12 * 2^-3 = -1.5h` (`0xbe00`).
    let m = Machine::new(abi::ARCH_AARCH64, 0);
    bind(&m);
    m.set("fpcr", 0);
    m.set("fpsr", 0);
    m.set("x1", (-12i32 as u32) as u64);
    m.load(0x1000, &0x1ec2_f420_u32.to_le_bytes());
    let outcome = m.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(m.get_wide("q0").unwrap(), [0xbe00, 0]);

    // 6. Vector `ucvtf v0.4s, v1.4s, #2`: `[4, 6, 8, 10] * 0.25 = [1.0, 1.5, 2.0, 2.5]`.
    // 0:Q=1:U=1:011110:immh=0111:immb=110:11100:1:Rn=1:Rd=0 -> 2*32-2=62 -> 0b111110 -> immh=0111, immb=110
    let ucvtf_4s = (1u32 << 30)
        | (1 << 29)
        | (0b011110 << 23)
        | (0b0111 << 19)
        | (0b110 << 16)
        | (0b11100 << 11)
        | (1 << 10)
        | (1 << 5);
    let m = Machine::new(abi::ARCH_AARCH64, 0);
    bind(&m);
    m.set("fpcr", 0);
    m.set("fpsr", 0);
    let q1 = CString::new("q1").unwrap();
    let lanes_in = [(6u64 << 32) | 4u64, (10u64 << 32) | 8u64];
    assert_eq!(
        unsafe {
            archsem_machine_set_register(m.raw, q1.as_ptr(), lanes_in.as_ptr(), 2, ptr::null_mut())
        },
        abi::STATUS_OK
    );
    m.load(0x1000, &ucvtf_4s.to_le_bytes());
    let outcome = m.step();
    assert_eq!(outcome.exit, abi::EXIT_NEXT, "{outcome:?}");
    assert_eq!(
        m.get_wide("q0").unwrap(),
        [
            ((1.5_f32.to_bits() as u64) << 32) | (1.0_f32.to_bits() as u64),
            ((2.5_f32.to_bits() as u64) << 32) | (2.0_f32.to_bits() as u64),
        ]
    );
}
