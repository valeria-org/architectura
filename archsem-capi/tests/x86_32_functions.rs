//! Whole i386 functions through the public C surface, in 32-bit protected
//! mode: CFG discovery with `archsem_lift_function`, execution of the lifted
//! CFG with `archsem_machine_run_function`, execution from memory with
//! `archsem_machine_run`, and single-instruction lifting of the encodings that
//! exist (or differ) only outside long mode.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::ptr;

use archsem::abi;
use archsem::*;

// ─── the corpus ─────────────────────────────────────────────────────────────

const BASE: u64 = 0x0040_1000;
const MAIN: u64 = 0x0040_1000;
const ADD3: u64 = 0x0040_1040;
const DOUBLE: u64 = 0x0040_1050;
const COPY_AND_SWITCH: u64 = 0x0040_1060;
/// `call [FUNCTION_POINTER]` in `main` reads `DOUBLE` from here.
const FUNCTION_POINTER: u64 = 0x0040_2100;

const ARRAY: u64 = 0x0040_2000;
const DESTINATION: u64 = 0x0040_3000;
const STACK: u64 = 0x0010_0000;
const RETURN: u64 = 0xdead_0000;

/// `int main(int *p, int n)` — cdecl with an EBP frame:
/// sum `n` dwords at `p` with a `jecxz`-guarded `loop`, inside a
/// PUSHAD/POPAD bracket; pass the sum to `add3` (cdecl, `call rel32`), pass
/// that to `double` (stdcall, `call [mem]`); bounce AX through a 16-bit
/// `push`/`pop` into DX; `leave; ret`.
const MAIN_CODE: &[u8] = &[
    0x55, //                         401000 push ebp
    0x89, 0xe5, //                   401001 mov ebp, esp
    0x83, 0xec, 0x08, //             401003 sub esp, 8
    0x60, //                         401006 pushad
    0x8b, 0x4d, 0x0c, //             401007 mov ecx, [ebp+0Ch]
    0x8b, 0x75, 0x08, //             40100a mov esi, [ebp+8]
    0x31, 0xc0, //                   40100d xor eax, eax
    0xe3, 0x07, //                   40100f jecxz 401018
    0x03, 0x06, //                   401011 add eax, [esi]
    0x83, 0xc6, 0x04, //             401013 add esi, 4
    0xe2, 0xf9, //                   401016 loop 401011
    0x89, 0x45, 0xfc, //             401018 mov [ebp-4], eax
    0x61, //                         40101b popad
    0x8b, 0x45, 0xfc, //             40101c mov eax, [ebp-4]
    0x50, //                         40101f push eax
    0xe8, 0x1b, 0x00, 0x00, 0x00, // 401020 call 401040 (add3)
    0x83, 0xc4, 0x04, //             401025 add esp, 4
    0x50, //                         401028 push eax
    0xff, 0x15, 0x00, 0x21, 0x40, 0x00, // 401029 call [402100] (double)
    0x66, 0x50, //                   40102f push ax
    0x66, 0x5a, //                   401031 pop dx
    0xc9, //                         401033 leave
    0xc3, //                         401034 ret
];

/// `int add3(int x)` — cdecl, frameless.
const ADD3_CODE: &[u8] = &[
    0x8b, 0x44, 0x24, 0x04, // 401040 mov eax, [esp+4]
    0x83, 0xc0, 0x03, //       401044 add eax, 3
    0xc3, //                   401047 ret
];

/// `int __stdcall double(int x)` — `enter`/`leave` frame, `ret 4`.
const DOUBLE_CODE: &[u8] = &[
    0xc8, 0x00, 0x00, 0x00, // 401050 enter 0, 0
    0x8b, 0x45, 0x08, //       401054 mov eax, [ebp+8]
    0x01, 0xc0, //             401057 add eax, eax
    0xc9, //                   401059 leave
    0xc2, 0x04, 0x00, //       40105a ret 4
];

/// `int copy_and_switch(int *dst, int *src, int n, int sel)` — cdecl:
/// `rep movsd` n dwords, then a bounds-checked `jmp [table + eax*4]` over
/// three cases (10, 20, 30; default -1), then add 3 with a `dec edx; jnz`
/// counted loop.
const COPY_AND_SWITCH_CODE: &[u8] = &[
    0x56, //                               401060 push esi
    0x57, //                               401061 push edi
    0x8b, 0x7c, 0x24, 0x0c, //             401062 mov edi, [esp+0Ch]
    0x8b, 0x74, 0x24, 0x10, //             401066 mov esi, [esp+10h]
    0x8b, 0x4c, 0x24, 0x14, //             40106a mov ecx, [esp+14h]
    0xf3, 0xa5, //                         40106e rep movsd
    0x8b, 0x44, 0x24, 0x18, //             401070 mov eax, [esp+18h]
    0x83, 0xf8, 0x02, //                   401074 cmp eax, 2
    0x77, 0x1c, //                         401077 ja 401095
    0xff, 0x24, 0x85, 0xa8, 0x10, 0x40, 0x00, // 401079 jmp [eax*4+4010A8h]
    0xb8, 0x0a, 0x00, 0x00, 0x00, //       401080 mov eax, 10
    0xeb, 0x13, //                         401085 jmp 40109a
    0xb8, 0x14, 0x00, 0x00, 0x00, //       401087 mov eax, 20
    0xeb, 0x0c, //                         40108c jmp 40109a
    0xb8, 0x1e, 0x00, 0x00, 0x00, //       40108e mov eax, 30
    0xeb, 0x05, //                         401093 jmp 40109a
    0xb8, 0xff, 0xff, 0xff, 0xff, //       401095 mov eax, -1
    0xba, 0x03, 0x00, 0x00, 0x00, //       40109a mov edx, 3
    0x83, 0xc0, 0x01, //                   40109f add eax, 1
    0x4a, //                               4010a2 dec edx
    0x75, 0xfa, //                         4010a3 jnz 40109f
    0x5f, //                               4010a5 pop edi
    0x5e, //                               4010a6 pop esi
    0xc3, //                               4010a7 ret
    // 4010a8: the jump table.
    0x80, 0x10, 0x40, 0x00, //
    0x87, 0x10, 0x40, 0x00, //
    0x8e, 0x10, 0x40, 0x00, //
];

/// The image: each function at its address, `int3` padding between them.
fn image() -> Vec<u8> {
    let mut image = vec![0xcc; 0xb4];
    for (address, code) in [
        (MAIN, MAIN_CODE),
        (ADD3, ADD3_CODE),
        (DOUBLE, DOUBLE_CODE),
        (COPY_AND_SWITCH, COPY_AND_SWITCH_CODE),
    ] {
        let start = (address - BASE) as usize;
        image[start..start + code.len()].copy_from_slice(code);
    }
    image
}

// ─── C-surface wrappers ─────────────────────────────────────────────────────

fn text(pointer: *const std::ffi::c_char) -> String {
    if pointer.is_null() {
        return String::new();
    }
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

struct Lifter(*mut LifterHandle);

impl Lifter {
    fn x86_32() -> Self {
        Self::with_flags(0)
    }

    /// `LIFTER_OPTIMIZE`'s function summary refuses any open-world indirect
    /// transfer (`call [mem]`, a jump table) in every mode, x86-64 included,
    /// so the corpus is lifted without it. Discovery keeps one instruction per
    /// block either way.
    fn with_flags(flags: u32) -> Self {
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe { archsem_lifter_new(abi::ARCH_X86_32, flags, &mut out, &mut error) };
        assert_eq!(status, abi::STATUS_OK, "{}", message(error));
        Self(out)
    }

    fn function(&self, image: &[u8], entry: u64) -> Function {
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_lift_function(
                self.0,
                image.as_ptr(),
                image.len(),
                BASE,
                entry,
                0,
                &mut out,
                &mut error,
            )
        };
        assert_eq!(status, abi::STATUS_OK, "{entry:#x}: {}", message(error));
        Function(out)
    }

    /// `archsem_discover_function` over the buffer, with extra entry points
    /// (the targets a consumer read out of a jump table).
    fn discover(&self, image: &[u8], entry: u64, additional: &[u64]) -> Function {
        let record = abi::Image {
            struct_size: std::mem::size_of::<abi::Image>() as u32,
            reserved: 0,
            bytes: image.as_ptr(),
            len: image.len(),
            base: BASE,
            read: None,
            context: ptr::null_mut(),
        };
        let options = abi::DiscoveryOptions {
            struct_size: std::mem::size_of::<abi::DiscoveryOptions>() as u32,
            flags: 0,
            additional_entries: additional.as_ptr(),
            additional_entry_count: additional.len(),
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
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_discover_function(self.0, &record, entry, &options, &mut out, &mut error)
        };
        assert_eq!(status, abi::STATUS_OK, "{entry:#x}: {}", message(error));
        Function(out)
    }

    /// Lift one instruction; `Err` carries the status and message.
    fn instruction(&self, bytes: &[u8], address: u64) -> Result<u32, (i32, String)> {
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_lift_instruction(
                self.0,
                bytes.as_ptr(),
                bytes.len(),
                address,
                &mut out,
                &mut error,
            )
        };
        if status != abi::STATUS_OK {
            return Err((status, message(error)));
        }
        let kind = unsafe { (*archsem_fragment_control(out)).kind };
        unsafe { archsem_fragment_free(out) };
        Ok(kind)
    }
}

impl Drop for Lifter {
    fn drop(&mut self) {
        unsafe { archsem_lifter_free(self.0) }
    }
}

struct Function(*mut FunctionView);

/// One block as `(terminator kind, [(target kind, block start or address)])`,
/// with block targets resolved to their start addresses.
type Shape = (u32, Vec<(u32, u64)>);

impl Function {
    fn complete(&self) -> bool {
        unsafe { archsem_function_is_complete(self.0) != 0 }
    }

    fn blocks(&self) -> &[abi::Block] {
        let mut count = 0;
        let blocks = unsafe { archsem_function_blocks(self.0, &mut count) };
        if count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(blocks, count) }
        }
    }

    fn entry_start(&self) -> u64 {
        let entry = unsafe { archsem_function_entry_block(self.0) };
        unsafe { (*archsem_function_find_block(self.0, entry)).start_address }
    }

    /// Every block keyed by start address.
    fn shape(&self) -> BTreeMap<u64, Shape> {
        let start_of =
            |id: u32| unsafe { (*archsem_function_find_block(self.0, id)).start_address };
        self.blocks()
            .iter()
            .map(|block| {
                let terminator = &block.terminator;
                let targets = if terminator.target_count == 0 {
                    &[][..]
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            terminator.targets,
                            terminator.target_count as usize,
                        )
                    }
                };
                let targets = targets
                    .iter()
                    .map(|target| match target.kind {
                        abi::TARGET_BLOCK => (target.kind, start_of(target.block)),
                        _ => (target.kind, target.address),
                    })
                    .collect();
                (block.start_address, (terminator.kind, targets))
            })
            .collect()
    }

    /// The id of the block starting at `address`.
    fn block_at(&self, address: u64) -> u32 {
        self.blocks()
            .iter()
            .find(|block| block.start_address == address)
            .unwrap_or_else(|| panic!("no block at {address:#x}"))
            .id
    }
}

impl Drop for Function {
    fn drop(&mut self) {
        unsafe { archsem_function_free(self.0) }
    }
}

struct Machine(*mut MachineHandle);

/// One `archsem_machine_run_function` outcome; `detail` (the fault or
/// boundary reason) is read through `Debug` in assertion messages.
#[derive(Debug)]
struct Run {
    exit: u32,
    address: Option<u64>,
    block: u32,
    #[allow(dead_code)]
    detail: String,
}

impl Machine {
    fn x86_32() -> Self {
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe { archsem_machine_new(abi::ARCH_X86_32, 0, &mut out, &mut error) };
        assert_eq!(status, abi::STATUS_OK, "{}", message(error));
        Self(out)
    }

    fn set(&self, name: &str, value: u64) {
        let name = CString::new(name).unwrap();
        let mut error = ptr::null_mut();
        let status =
            unsafe { archsem_machine_set_register(self.0, name.as_ptr(), &value, 1, &mut error) };
        assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    }

    fn get(&self, name: &str) -> u64 {
        let c_name = CString::new(name).unwrap();
        let mut value = [0u64; 4];
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_machine_get_register(
                self.0,
                c_name.as_ptr(),
                value.as_mut_ptr(),
                value.len(),
                ptr::null_mut(),
                &mut error,
            )
        };
        assert_eq!(status, abi::STATUS_OK, "{name}: {}", message(error));
        value[0]
    }

    fn write(&self, address: u64, bytes: &[u8]) {
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_machine_write_memory(self.0, address, bytes.as_ptr(), bytes.len(), &mut error)
        };
        assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    }

    fn write_dwords(&self, address: u64, values: &[u32]) {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.write(address, &bytes);
    }

    fn read_dwords(&self, address: u64, count: usize) -> Vec<u32> {
        let mut bytes = vec![0; count * 4];
        let copied = unsafe {
            archsem_machine_read_memory(self.0, address, bytes.as_mut_ptr(), bytes.len())
        };
        assert_eq!(copied, bytes.len());
        bytes
            .chunks(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    /// Every general-purpose register, the flags the corpus reads before it
    /// writes them, and a cdecl call frame: `RETURN` at ESP, then `args`.
    fn enter(&self, args: &[u32]) {
        for (name, value) in [
            ("eax", 0x1111_1111),
            ("ebx", 0x2222_2222),
            ("ecx", 0x3333_3333),
            ("edx", 0x4444_4444),
            ("esi", 0x5555_5555),
            ("edi", 0x6666_6666),
            ("ebp", 0x7777_7777),
            ("esp", STACK),
            ("df", 0),
        ] {
            self.set(name, value);
        }
        let mut frame = vec![RETURN as u32];
        frame.extend_from_slice(args);
        self.write_dwords(STACK, &frame);
    }

    fn run_function(&self, function: &Function, start: u32) -> Run {
        let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_machine_run_function(self.0, function.0, start, 0, &mut result, &mut error)
        };
        assert_eq!(status, abi::STATUS_OK, "{}", message(error));
        Run {
            exit: result.exit,
            address: (result.has_address != 0).then_some(result.address),
            block: result.block,
            detail: text(result.detail),
        }
    }

    /// Run from memory at `pc` until `RETURN` is reached.
    fn run_to_return(&self, lifter: &Lifter, pc: u64) -> (u32, u64, String) {
        unsafe { archsem_machine_set_pc(self.0, pc) };
        let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_machine_run(
                self.0,
                lifter.0,
                10_000,
                &RETURN,
                1,
                &mut result,
                &mut error,
            )
        };
        assert_eq!(status, abi::STATUS_OK, "{}", message(error));
        (result.exit, result.address, text(result.detail))
    }
}

impl Drop for Machine {
    fn drop(&mut self) {
        unsafe { archsem_machine_free(self.0) }
    }
}

// ─── CFG shape ──────────────────────────────────────────────────────────────

/// Every block of an unoptimized function is one instruction. Check that the
/// blocks are exactly `instructions`, that each control transfer has
/// `transfers[address]`'s shape, and that every other block falls through to
/// the next instruction.
fn assert_cfg(function: &Function, instructions: &[u64], transfers: &BTreeMap<u64, Shape>) {
    assert!(function.complete());
    assert_eq!(function.entry_start(), instructions[0]);
    let shape = function.shape();
    assert_eq!(
        shape.keys().copied().collect::<Vec<_>>(),
        instructions,
        "{shape:#x?}"
    );
    for (index, address) in instructions.iter().enumerate() {
        let (kind, targets) = &shape[address];
        let got = (*kind, sorted(targets));
        match transfers.get(address) {
            Some(expected) => assert_eq!(got, *expected, "{address:#x}"),
            None => assert_eq!(
                got,
                (
                    abi::TERM_JUMP,
                    vec![(abi::TARGET_BLOCK, instructions[index + 1])]
                ),
                "{address:#x} is straight-line"
            ),
        }
    }
}

#[test]
fn cdecl_and_stdcall_functions_discover_closed_cfgs() {
    let lifter = Lifter::x86_32();
    let image = image();
    use abi::{TARGET_BLOCK as B, TARGET_DIRECT as D, TARGET_INDIRECT as I};

    // main: the jecxz guard, the `loop` body, two calls each continuing in
    // the caller, and the return.
    let main = lifter.function(&image, MAIN);
    let indirect = main.shape()[&0x40_1029].1.clone();
    let indirect_value = indirect
        .iter()
        .find(|(kind, _)| *kind == I)
        .copied()
        .unwrap_or_else(|| panic!("call [mem] has an indirect callee: {indirect:#x?}"));
    assert_cfg(
        &main,
        &[
            0x40_1000, 0x40_1001, 0x40_1003, 0x40_1006, 0x40_1007, 0x40_100a, 0x40_100d, 0x40_100f,
            0x40_1011, 0x40_1013, 0x40_1016, 0x40_1018, 0x40_101b, 0x40_101c, 0x40_101f, 0x40_1020,
            0x40_1025, 0x40_1028, 0x40_1029, 0x40_102f, 0x40_1031, 0x40_1033, 0x40_1034,
        ],
        &BTreeMap::from([
            // jecxz: into the loop, or straight past it.
            (
                0x40_100f,
                (abi::TERM_BRANCH, vec![(B, 0x40_1011), (B, 0x40_1018)]),
            ),
            // loop: back to its head, or out.
            (
                0x40_1016,
                (abi::TERM_BRANCH, vec![(B, 0x40_1011), (B, 0x40_1018)]),
            ),
            // call rel32: the internal callee, continuing after the call.
            (0x40_1020, (abi::TERM_CALL, vec![(B, 0x40_1025), (D, ADD3)])),
            // call [mem]: an indirect callee, continuing after the call.
            (
                0x40_1029,
                (abi::TERM_CALL, sorted(&[(B, 0x40_102f), indirect_value])),
            ),
            (0x40_1034, (abi::TERM_RETURN, vec![])),
        ]),
    );

    assert_cfg(
        &lifter.function(&image, ADD3),
        &[0x40_1040, 0x40_1044, 0x40_1047],
        &BTreeMap::from([(0x40_1047, (abi::TERM_RETURN, vec![]))]),
    );
    assert_cfg(
        &lifter.function(&image, DOUBLE),
        &[0x40_1050, 0x40_1054, 0x40_1057, 0x40_1059, 0x40_105a],
        &BTreeMap::from([(0x40_105a, (abi::TERM_RETURN, vec![]))]),
    );
    // The optimizing lifter discovers the same CFG where no indirect transfer
    // is involved.
    let optimizing = Lifter::with_flags(abi::LIFTER_OPTIMIZE);
    assert_eq!(
        optimizing.function(&image, ADD3).shape(),
        lifter.function(&image, ADD3).shape()
    );
    assert_eq!(
        optimizing.function(&image, DOUBLE).shape(),
        lifter.function(&image, DOUBLE).shape()
    );

    // copy_and_switch: rep movsd (a self-loop branch: repeat, or exit to the
    // next instruction), the bounds check, the table jump over three cases,
    // and the dec/jnz loop.
    //
    // x86 discovery does not recover jump tables in any mode (switch edges
    // come only from semantic switches such as Wasm `br_table`): the table
    // jump is an indirect jump, and lifting from the entry alone never reaches
    // the cases.
    let entry_only = lifter.function(&image, COPY_AND_SWITCH);
    assert!(entry_only.complete());
    let shape = entry_only.shape();
    assert_eq!(shape[&0x40_1079], (abi::TERM_JUMP, vec![(I, 0)]));
    assert!(!shape.contains_key(&0x40_1080));
    // A consumer that reads the table supplies its targets as extra entries,
    // and the whole function is then one closed CFG.
    let table = (0x40_10a8 - BASE) as usize;
    let cases: Vec<u64> = image[table..table + 12]
        .chunks(4)
        .map(|entry| u64::from(u32::from_le_bytes(entry.try_into().unwrap())))
        .collect();
    assert_eq!(cases, [0x40_1080, 0x40_1087, 0x40_108e]);
    let copy = lifter.discover(&image, COPY_AND_SWITCH, &cases);
    assert_cfg(
        &copy,
        &[
            0x40_1060, 0x40_1061, 0x40_1062, 0x40_1066, 0x40_106a, 0x40_106e, 0x40_1070, 0x40_1074,
            0x40_1077, 0x40_1079, 0x40_1080, 0x40_1085, 0x40_1087, 0x40_108c, 0x40_108e, 0x40_1093,
            0x40_1095, 0x40_109a, 0x40_109f, 0x40_10a2, 0x40_10a3, 0x40_10a5, 0x40_10a6, 0x40_10a7,
        ],
        &BTreeMap::from([
            (
                0x40_106e,
                (abi::TERM_BRANCH, vec![(B, 0x40_106e), (B, 0x40_1070)]),
            ),
            (
                0x40_1077,
                (abi::TERM_BRANCH, vec![(B, 0x40_1079), (B, 0x40_1095)]),
            ),
            (0x40_1079, (abi::TERM_JUMP, vec![(I, 0)])),
            (0x40_1085, (abi::TERM_JUMP, vec![(B, 0x40_109a)])),
            (0x40_108c, (abi::TERM_JUMP, vec![(B, 0x40_109a)])),
            (0x40_1093, (abi::TERM_JUMP, vec![(B, 0x40_109a)])),
            (
                0x40_10a3,
                (abi::TERM_BRANCH, vec![(B, 0x40_109f), (B, 0x40_10a5)]),
            ),
            (0x40_10a7, (abi::TERM_RETURN, vec![])),
        ]),
    );
}

fn sorted(targets: &[(u32, u64)]) -> Vec<(u32, u64)> {
    let mut targets = targets.to_vec();
    targets.sort_unstable();
    targets
}

// ─── execution ──────────────────────────────────────────────────────────────

#[test]
fn lifted_cfgs_run_a_call_chain_to_the_architectural_result() {
    let lifter = Lifter::x86_32();
    let image = image();
    let main = lifter.function(&image, MAIN);
    let add3 = lifter.function(&image, ADD3);
    let double = lifter.function(&image, DOUBLE);
    let machine = Machine::x86_32();
    machine.enter(&[ARRAY as u32, 4]);
    machine.write_dwords(ARRAY, &[1, 2, 3, 4]);
    machine.write_dwords(FUNCTION_POINTER, &[DOUBLE as u32]);

    // main runs to its first call: add3, which returns into the block after it.
    let run = machine.run_function(&main, abi::ENTRY_BLOCK);
    assert_eq!(
        (run.exit, run.address),
        (abi::EXIT_CALL, Some(ADD3)),
        "{run:?}"
    );
    assert_eq!(run.block, main.block_at(0x40_1025));
    // The call pushed a 4-byte return address below the argument.
    assert_eq!(machine.get("esp"), STACK - 4 - 8 - 4 - 4);
    assert_eq!(
        machine.read_dwords(machine.get("esp"), 2),
        [0x0040_1025, 10],
        "return address, then the loop's sum"
    );
    let callee = machine.run_function(&add3, abi::ENTRY_BLOCK);
    assert_eq!(
        (callee.exit, callee.address),
        (abi::EXIT_RETURN, Some(0x40_1025)),
        "{callee:?}"
    );
    assert_eq!(machine.get("eax"), 13);

    // Back in main, the indirect call reads its target from memory.
    let run = machine.run_function(&main, run.block);
    assert_eq!(
        (run.exit, run.address),
        (abi::EXIT_CALL, Some(DOUBLE)),
        "{run:?}"
    );
    assert_eq!(run.block, main.block_at(0x40_102f));
    let callee = machine.run_function(&double, abi::ENTRY_BLOCK);
    assert_eq!(
        (callee.exit, callee.address),
        (abi::EXIT_RETURN, Some(0x40_102f)),
        "{callee:?}"
    );
    assert_eq!(machine.get("eax"), 26);

    let run = machine.run_function(&main, run.block);
    assert_eq!(
        (run.exit, run.address),
        (abi::EXIT_RETURN, Some(RETURN)),
        "{run:?}"
    );
    assert_eq!(machine.get("eax"), 26);
    // stdcall released its argument, cdecl's caller released add3's, and
    // `leave; ret` popped the frame and the return address.
    assert_eq!(machine.get("esp"), STACK + 4);
    assert_eq!(machine.get("ebp"), 0x7777_7777);
    // PUSHAD/POPAD restored every register main touched.
    assert_eq!(machine.get("ecx"), 0x3333_3333);
    assert_eq!(machine.get("esi"), 0x5555_5555);
    assert_eq!(machine.get("ebx"), 0x2222_2222);
    assert_eq!(machine.get("edi"), 0x6666_6666);
    // `push ax; pop dx` replaced DX only.
    assert_eq!(machine.get("edx"), 0x4444_0000 | 26);
    // The frame slot below the saved EBP holds the sum.
    assert_eq!(machine.read_dwords(STACK - 8, 1), [10]);
}

#[test]
fn a_rep_movsd_and_jump_table_function_runs_from_memory() {
    let lifter = Lifter::x86_32();
    for (selector, expected) in [(0u32, 13u32), (1, 23), (2, 33), (7, 2)] {
        let machine = Machine::x86_32();
        machine.write(BASE, &image());
        machine.write_dwords(ARRAY, &[0xa, 0xb, 0xc, 0xd]);
        machine.write_dwords(DESTINATION, &[0; 4]);
        machine.enter(&[DESTINATION as u32, ARRAY as u32, 4, selector]);
        let (exit, address, detail) = machine.run_to_return(&lifter, COPY_AND_SWITCH);
        assert_eq!((exit, address), (abi::EXIT_BREAKPOINT, RETURN), "{detail}");
        assert_eq!(
            machine.get("eax"),
            u64::from(expected),
            "selector {selector}"
        );
        assert_eq!(machine.read_dwords(DESTINATION, 4), [0xa, 0xb, 0xc, 0xd]);
        assert_eq!(machine.get("ecx"), 0, "REP ran ECX down");
        assert_eq!(machine.get("edx"), 0);
        assert_eq!(machine.get("esi"), 0x5555_5555);
        assert_eq!(machine.get("edi"), 0x6666_6666);
        assert_eq!(machine.get("esp"), STACK + 4);
    }
}

// ─── single instructions ────────────────────────────────────────────────────

#[test]
fn legacy_mode_instruction_families_reach_c_consumers() {
    let lifter = Lifter::x86_32();
    for (bytes, control, what) in [
        (&[0x27][..], abi::CONTROL_FALLTHROUGH, "daa"),
        (&[0x37], abi::CONTROL_FALLTHROUGH, "aaa"),
        (
            &[0xd4, 0x0a],
            abi::CONTROL_FALLTHROUGH,
            "aam 10 (a nonzero base cannot #DE)",
        ),
        (&[0xd5, 0x0a], abi::CONTROL_FALLTHROUGH, "aad 10"),
        (&[0x60], abi::CONTROL_FALLTHROUGH, "pushad"),
        (&[0x66, 0x60], abi::CONTROL_FALLTHROUGH, "pusha"),
        (&[0x61], abi::CONTROL_FALLTHROUGH, "popad"),
        (&[0x66, 0x61], abi::CONTROL_FALLTHROUGH, "popa"),
        (
            &[0xc8, 0x10, 0x00, 0x01],
            abi::CONTROL_FALLTHROUGH,
            "enter (32-bit)",
        ),
        (
            &[0x66, 0xc8, 0x10, 0x00, 0x01],
            abi::CONTROL_FALLTHROUGH,
            "enter (16-bit)",
        ),
        (&[0xc9], abi::CONTROL_FALLTHROUGH, "leave (32-bit)"),
        (&[0x66, 0xc9], abi::CONTROL_FALLTHROUGH, "leave (16-bit)"),
        (&[0xe3, 0x10], abi::CONTROL_BRANCH, "jecxz"),
        (&[0x67, 0xe3, 0x10], abi::CONTROL_BRANCH, "jcxz"),
        (&[0x66, 0xe8, 0x10, 0x00], abi::CONTROL_CALL, "call rel16"),
        (&[0x66, 0xff, 0xd0], abi::CONTROL_CALL, "call ax"),
        (&[0x66, 0xc3], abi::CONTROL_RETURN, "ret (16-bit)"),
        (
            &[0x66, 0xc2, 0x04, 0x00],
            abi::CONTROL_RETURN,
            "ret 4 (16-bit)",
        ),
    ] {
        assert_eq!(lifter.instruction(bytes, 0x40_1000), Ok(control), "{what}");
    }
}

#[test]
fn sixteen_bit_call_and_ret_run_with_two_byte_slots() {
    let lifter = Lifter::x86_32();
    let machine = Machine::x86_32();
    machine.enter(&[]);
    // 66 E8 rel16 at 0x1000: pushes IP 0x1004 in two bytes, jumps to 0x1010.
    // 66 C3 at 0x1010 pops it and returns to the zero-extended IP.
    machine.write(0x1000, &[0x66, 0xe8, 0x0c, 0x00]);
    machine.write(0x1010, &[0x66, 0xc3]);
    machine.write(STACK - 4, &[0xaa, 0xbb, 0xcc, 0xdd]);
    unsafe { archsem_machine_set_pc(machine.0, 0x1000) };
    let breakpoints = [0x1004_u64];
    let mut result = unsafe { std::mem::zeroed::<abi::ExecutionResult>() };
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_machine_run(
            machine.0,
            lifter.0,
            1,
            breakpoints.as_ptr(),
            0,
            &mut result,
            &mut error,
        )
    };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    assert_eq!(unsafe { archsem_machine_pc(machine.0) }, 0x1010);
    assert_eq!(machine.get("esp"), STACK - 2);
    assert_eq!(
        machine.read_dwords(STACK - 4, 1),
        [0x1004_bbaa],
        "only the two bytes below ESP were written"
    );
    let status = unsafe {
        archsem_machine_run(
            machine.0,
            lifter.0,
            10,
            breakpoints.as_ptr(),
            breakpoints.len(),
            &mut result,
            &mut error,
        )
    };
    assert_eq!(status, abi::STATUS_OK, "{}", message(error));
    assert_eq!(
        (result.exit, result.address),
        (abi::EXIT_BREAKPOINT, 0x1004)
    );
    assert_eq!(machine.get("esp"), STACK);
}
