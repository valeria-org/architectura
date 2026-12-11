//! Exercise the exported C functions from Rust, exactly as a C caller would.

use std::ffi::CStr;
use std::ptr;

use archsem::abi;
use archsem::*;

struct Lifter(*mut LifterHandle);

impl Lifter {
    fn new(arch: u32, flags: u32) -> Self {
        let mut out = ptr::null_mut();
        let status = unsafe { archsem_lifter_new(arch, flags, &mut out, ptr::null_mut()) };
        assert_eq!(status, abi::STATUS_OK);
        Self(out)
    }

    fn with_segmentation(arch: u32, segmentation: u32) -> Result<Self, (i32, String)> {
        let options = abi::LifterOptions {
            struct_size: std::mem::size_of::<abi::LifterOptions>() as u32,
            flags: 0,
            extensions: ptr::null(),
            extension_count: 0,
            segmentation,
            reserved: 0,
            optimize: ptr::null(),
        };
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status =
            unsafe { archsem_lifter_new_with_options(arch, &options, &mut out, &mut error) };
        if status == abi::STATUS_OK {
            Ok(Self(out))
        } else {
            assert!(out.is_null());
            let message = unsafe { text(archsem_error_message(error)) };
            unsafe { archsem_error_free(error) };
            Err((status, message))
        }
    }

    fn lift(&self, bytes: &[u8], address: u64) -> Result<Fragment, (i32, String)> {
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
        if status == abi::STATUS_OK {
            assert!(error.is_null());
            Ok(Fragment(out))
        } else {
            assert!(out.is_null());
            let message = unsafe { text(archsem_error_message(error)) };
            assert_eq!(unsafe { archsem_error_status(error) }, status);
            unsafe { archsem_error_free(error) };
            Err((status, message))
        }
    }
}

impl Drop for Lifter {
    fn drop(&mut self) {
        unsafe { archsem_lifter_free(self.0) }
    }
}

struct Fragment(*mut FragmentView);

impl Fragment {
    fn assert_native_fp(&self, word: u32, name: &str, bits: u16, lanes: u16) -> u32 {
        let fp = unsafe { archsem_fragment_aarch64_native_fp(self.0).as_ref() }
            .unwrap_or_else(|| panic!("missing native identity for {name} ({word:#010x})"));
        assert_eq!(unsafe { text(fp.operation) }, name.to_ascii_uppercase());
        assert_eq!(
            (fp.encoding, fp.element_bits, fp.lanes),
            (word, bits, lanes)
        );
        fp.fpcr_mask
    }

    fn nodes(&self) -> &[abi::Node] {
        let mut count = 0;
        let nodes = unsafe { archsem_fragment_nodes(self.0, &mut count) };
        if count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(nodes, count) }
        }
    }

    fn info(&self) -> &abi::FragmentInfo {
        unsafe { &*archsem_fragment_get_info(self.0) }
    }

    fn control(&self) -> &abi::Control {
        unsafe { &*archsem_fragment_control(self.0) }
    }

    fn successors(&self) -> &[abi::Successor] {
        let control = self.control();
        if control.successor_count == 0 {
            &[]
        } else {
            unsafe {
                std::slice::from_raw_parts(control.successors, control.successor_count as usize)
            }
        }
    }

    fn text(&self) -> String {
        unsafe { text(archsem_fragment_text(self.0)) }
    }

    fn value_bits(&self) -> &[u16] {
        let mut count = 0;
        let bits = unsafe { archsem_fragment_value_bits(self.0, &mut count) };
        if count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(bits, count) }
        }
    }
}

impl Drop for Fragment {
    fn drop(&mut self) {
        unsafe { archsem_fragment_free(self.0) }
    }
}

unsafe fn text(pointer: *const std::ffi::c_char) -> String {
    assert!(!pointer.is_null());
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

fn names(fragment: &Fragment, kind: u32) -> Vec<String> {
    fragment
        .nodes()
        .iter()
        .filter(|node| node.kind == kind)
        .map(|node| unsafe { text(node.reg.name) })
        .collect()
}

#[test]
fn abi_version_matches_the_header_constant() {
    assert_eq!(archsem_abi_version(), abi::ABI_VERSION);
    assert!(!unsafe { text(archsem_version()) }.is_empty());
}

#[test]
fn x86_add_reads_and_writes_named_registers() {
    let lifter = Lifter::new(abi::ARCH_X86_64, 0);
    // add rax, rbx ; trailing bytes are not part of the instruction.
    let fragment = lifter.lift(&[0x48, 0x01, 0xd8, 0x90], 0x401000).unwrap();
    println!("{}", fragment.text());

    let info = fragment.info();
    assert_eq!(info.address, 0x401000);
    assert_eq!(info.length, 3);
    assert_eq!(unsafe { text(info.mnemonic) }, "ADD");
    assert_eq!(unsafe { text(info.disassembly) }, "add rax,rbx");

    let reads = names(&fragment, abi::NODE_READ_REG);
    assert!(reads.contains(&"rax".to_string()) && reads.contains(&"rbx".to_string()));
    let writes = names(&fragment, abi::NODE_WRITE_REG);
    for expected in ["rax", "cf", "zf", "sf", "of"] {
        assert!(
            writes.iter().any(|name| name == expected),
            "{expected} in {writes:?}"
        );
    }
    let add = fragment
        .nodes()
        .iter()
        .find(|node| node.kind == abi::NODE_BINOP && node.op == abi::BINOP_ADD)
        .expect("an add node");
    assert_eq!(add.bits, 64);
    assert_eq!(add.input_count, 2);
    assert_eq!(unsafe { text(add.op_name) }, "Add");

    assert_eq!(fragment.control().kind, abi::CONTROL_FALLTHROUGH);
    let successors = fragment.successors();
    assert_eq!(successors.len(), 1);
    assert_eq!(successors[0].destination, abi::DEST_NEXT_INSTRUCTION);
    assert_eq!(successors[0].address, 0x401003);
}

#[test]
fn x86_near_branches_lift_through_their_semantic_rows() {
    let lifter = Lifter::new(abi::ARCH_X86_64, 0);

    // jne +5
    let jcc = lifter.lift(&[0x75, 0x05], 0x1000).unwrap();
    println!("{}", jcc.text());
    assert_eq!(jcc.control().kind, abi::CONTROL_BRANCH);
    assert_eq!(names(&jcc, abi::NODE_READ_REG), ["zf"]);
    let successors = jcc.successors();
    let taken = successors
        .iter()
        .find(|s| s.role == abi::ROLE_TAKEN)
        .unwrap();
    assert_eq!(taken.destination, abi::DEST_DIRECT);
    assert_eq!(taken.address, 0x1007);
    assert_ne!(taken.guard_value, abi::NO_VALUE);
    let not_taken = successors
        .iter()
        .find(|s| s.role == abi::ROLE_NOT_TAKEN)
        .unwrap();
    assert_eq!(not_taken.address, 0x1002);

    // jmp rax
    let jmp = lifter.lift(&[0xff, 0xe0], 0x1000).unwrap();
    assert_eq!(jmp.control().kind, abi::CONTROL_JUMP);
    assert_eq!(jmp.successors()[0].destination, abi::DEST_INDIRECT);
    assert_eq!(names(&jmp, abi::NODE_READ_REG), ["rax"]);

    // jmp qword [rip+0x10] loads the target.
    let jmp = lifter
        .lift(&[0xff, 0x25, 0x10, 0x00, 0x00, 0x00], 0x1000)
        .unwrap();
    println!("{}", jmp.text());
    let load = jmp
        .nodes()
        .iter()
        .find(|node| node.kind == abi::NODE_LOAD)
        .expect("indirect jump through memory loads its target");
    assert_eq!(load.memory.data_bits, 64);
    assert_eq!(load.memory.space, abi::ADDRESS_SPACE_DATA);

    // jmp rel32
    let jmp = lifter
        .lift(&[0xe9, 0x00, 0x01, 0x00, 0x00], 0x1000)
        .unwrap();
    assert_eq!(jmp.control().kind, abi::CONTROL_JUMP);
    assert_eq!(jmp.successors()[0].address, 0x1105);

    // jrcxz tests RCX, not a flag predicate: it lifts through its own semantic
    // row (a count-register comparison), never through the flag-predicate path.
    let jrcxz = lifter.lift(&[0xe3, 0x05], 0x1000).unwrap();
    assert_eq!(jrcxz.control().kind, abi::CONTROL_BRANCH);
    assert_eq!(names(&jrcxz, abi::NODE_READ_REG), ["rcx"]);

    // jmp far [rax] loads CS through the selector: the far route, an indirect
    // transfer whose target is selected after the descriptor load.
    let far = lifter.lift(&[0xff, 0x28], 0x1000).unwrap();
    println!("{}", far.text());
    assert_eq!(far.control().kind, abi::CONTROL_JUMP);
    assert_eq!(far.successors()[0].destination, abi::DEST_INDIRECT);
    let pointer = far
        .nodes()
        .iter()
        .find(|node| node.kind == abi::NODE_LOAD)
        .expect("far jump through memory loads the far pointer");
    assert_eq!(pointer.memory.data_bits, 48);
    assert!(far
        .nodes()
        .iter()
        .any(|node| matches!(node.kind, abi::NODE_INTRINSIC | abi::NODE_OPAQUE_VALUE)));
}

#[test]
fn x86_32_indirect_jump_through_a_16_bit_operand_zero_extends_the_target() {
    let lifter = Lifter::new(abi::ARCH_X86_32, 0);
    // o16 jmp ax: EIP = zext(AX).
    let jmp = lifter.lift(&[0x66, 0xff, 0xe0], 0x1000).unwrap();
    println!("{}", jmp.text());
    assert_eq!(jmp.control().kind, abi::CONTROL_JUMP);
    let target = jmp.successors()[0];
    assert_eq!(target.destination, abi::DEST_INDIRECT);
    let zext = jmp
        .nodes()
        .iter()
        .find(|node| node.kind == abi::NODE_CONVERT && node.op == abi::CONVERT_ZEXT)
        .expect("the 16-bit target is zero-extended");
    assert_eq!(zext.bits, 32);
    assert_eq!(unsafe { *zext.outputs }, target.target_value);

    // o16 jmp rel16 wraps within the 64 KiB IP space.
    let jmp = lifter.lift(&[0x66, 0xe9, 0x00, 0xf0], 0xfff0).unwrap();
    assert_eq!(jmp.successors()[0].destination, abi::DEST_DIRECT);
    assert_eq!(jmp.successors()[0].address, (0xfff4 + 0xf000) & 0xffff);
}

#[test]
fn x86_call_and_ret_carry_stack_effects() {
    let lifter = Lifter::new(abi::ARCH_X86_64, 0);
    let call = lifter
        .lift(&[0xe8, 0x00, 0x00, 0x00, 0x00], 0x2000)
        .unwrap();
    println!("{}", call.text());
    assert_eq!(call.control().kind, abi::CONTROL_CALL);
    assert!(call.nodes().iter().any(|node| node.kind == abi::NODE_STORE));
    let roles: Vec<_> = call.successors().iter().map(|s| s.role).collect();
    assert!(roles.contains(&abi::ROLE_CALL_TARGET));

    let ret = lifter.lift(&[0xc3], 0x2000).unwrap();
    println!("{}", ret.text());
    assert_eq!(ret.control().kind, abi::CONTROL_RETURN);
}

#[test]
fn x86_optimized_lift_is_smaller_and_still_valid() {
    let plain = Lifter::new(abi::ARCH_X86_64, 0);
    let optimized = Lifter::new(abi::ARCH_X86_64, abi::LIFTER_OPTIMIZE);
    // xor eax, eax
    let bytes = [0x31, 0xc0];
    let before = plain.lift(&bytes, 0).unwrap();
    let after = optimized.lift(&bytes, 0).unwrap();
    println!("{}\n{}", before.text(), after.text());
    assert!(after.nodes().len() <= before.nodes().len());
}

#[test]
fn x86_json_is_the_checked_action_record() {
    let lifter = Lifter::new(abi::ARCH_X86_64, 0);
    let fragment = lifter.lift(&[0x48, 0x01, 0xd8], 0x401000).unwrap();
    let mut json = ptr::null();
    let status = unsafe { archsem_fragment_json(fragment.0, &mut json, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_OK);
    let value: serde_json::Value = serde_json::from_str(&unsafe { text(json) }).unwrap();
    assert!(value.is_object(), "{value}");
    // Cached: the same pointer comes back.
    let mut again = ptr::null();
    unsafe { archsem_fragment_json(fragment.0, &mut again, ptr::null_mut()) };
    assert_eq!(json, again);
}

#[test]
fn x86_modes_and_failures_have_distinct_statuses() {
    let lifter = Lifter::new(abi::ARCH_X86_32, 0);
    let fragment = lifter.lift(&[0x01, 0xd8], 0).unwrap(); // add eax, ebx
    assert_eq!(names(&fragment, abi::NODE_READ_REG), ["eax", "ebx"]);
    // The manifest's write rule zero-extends a 32-bit GPR write into its parent.
    assert!(names(&fragment, abi::NODE_WRITE_REG).contains(&"rax".to_string()));

    let long = Lifter::new(abi::ARCH_X86_64, 0);
    let (status, message) = long.lift(&[0x0f], 0).err().unwrap();
    assert_eq!(status, abi::STATUS_DECODE_FAILED, "{message}");
    // A complete encoding that does not exist lifts (to the #UD trap); only
    // running out of bytes is a decode failure.
    for bytes in [&[0x06][..], &[0xf0, 0x89, 0x18]] {
        if let Err((status, message)) = long.lift(bytes, 0) {
            panic!("{bytes:02x?}: status {status}: {message}");
        }
    }
    let (status, message) = long.lift(&[0xf0, 0x89], 0).err().unwrap();
    assert_eq!(status, abi::STATUS_DECODE_FAILED, "{message}");
    let (status, _) = long.lift(&[], 0).err().unwrap();
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    let msr_list = long.lift(&[0xf2, 0x0f, 0x01, 0xc6], 0).unwrap();
    assert_eq!(unsafe { text(msr_list.info().mnemonic) }, "RDMSRLIST");
    assert_eq!(
        unsafe { (*archsem_fragment_control(msr_list.0)).kind },
        abi::CONTROL_REPEAT
    );

    let mut out = ptr::null_mut();
    let status = unsafe { archsem_lifter_new(99, 0, &mut out, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    assert!(out.is_null());
    let status =
        unsafe { archsem_lifter_new(abi::ARCH_X86_64, 1 << 20, &mut out, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
}

#[test]
fn aarch64_branches_and_data_processing() {
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);

    // add x0, x1, x2
    let add = lifter.lift(&0x8b020020u32.to_le_bytes(), 0x4000).unwrap();
    println!("{}", add.text());
    assert_eq!(unsafe { text(add.info().mnemonic) }, "ADD");
    assert_eq!(names(&add, abi::NODE_WRITE_REG), ["x0"]);

    // cbz x3, +8
    let cbz = lifter.lift(&0xb4000043u32.to_le_bytes(), 0x4000).unwrap();
    println!("{}", cbz.text());
    assert_eq!(cbz.control().kind, abi::CONTROL_BRANCH);
    assert_eq!(names(&cbz, abi::NODE_READ_REG), ["x3"]);
    let taken = cbz
        .successors()
        .iter()
        .find(|s| s.role == abi::ROLE_TAKEN)
        .unwrap();
    assert_eq!(taken.address, 0x4008);

    // tbnz w5, #3, +16
    let tbnz = lifter.lift(&0x37180085u32.to_le_bytes(), 0x4000).unwrap();
    println!("{}", tbnz.text());
    assert_eq!(tbnz.control().kind, abi::CONTROL_BRANCH);

    // b.eq +12
    let bcond = lifter.lift(&0x54000060u32.to_le_bytes(), 0x4000).unwrap();
    assert_eq!(bcond.control().kind, abi::CONTROL_BRANCH);
    assert_eq!(names(&bcond, abi::NODE_READ_REG), ["z"]);

    // b +0x100
    let b = lifter.lift(&0x14000040u32.to_le_bytes(), 0x4000).unwrap();
    assert_eq!(b.control().kind, abi::CONTROL_JUMP);
    assert_eq!(b.successors()[0].address, 0x4100);

    // ret
    let ret = lifter.lift(&0xd65f03c0u32.to_le_bytes(), 0x4000).unwrap();
    assert_eq!(ret.control().kind, abi::CONTROL_RETURN);
}

fn lift_function(arch: u32, image: &[u8], base: u64, flags: u32) -> (i32, *mut FunctionView) {
    let lifter = Lifter::new(arch, 0);
    let mut out = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_lift_function(
            lifter.0,
            image.as_ptr(),
            image.len(),
            base,
            base,
            flags,
            &mut out,
            &mut error,
        )
    };
    if !error.is_null() {
        println!("function lift: {}", unsafe {
            text(archsem_error_message(error))
        });
        unsafe { archsem_error_free(error) };
    }
    (status, out)
}

fn blocks<'a>(function: *const FunctionView) -> &'a [abi::Block] {
    let mut count = 0;
    let blocks = unsafe { archsem_function_blocks(function, &mut count) };
    unsafe { std::slice::from_raw_parts(blocks, count) }
}

#[test]
fn x86_function_cfg_has_branch_and_return_blocks() {
    const BASE: u64 = 0x6000;
    let image = [
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x83, 0xF8, 0x01, // cmp eax, 1
        0x74, 0x01, // je +1
        0xC3, // ret
        0xC3, // ret
    ];
    let (status, function) = lift_function(abi::ARCH_X86_64, &image, BASE, 0);
    assert_eq!(status, abi::STATUS_OK);
    assert_eq!(unsafe { archsem_function_is_complete(function) }, 1);
    let blocks = blocks(function);
    // The discovery driver does not coalesce straight-line blocks.
    assert_eq!(blocks.len(), 5);

    let entry =
        unsafe { &*archsem_function_find_block(function, archsem_function_entry_block(function)) };
    assert_eq!(entry.start_address, BASE);
    assert_eq!(entry.terminator.kind, abi::TERM_JUMP);

    let branch = blocks
        .iter()
        .find(|block| block.start_address == BASE + 8)
        .unwrap();
    assert_eq!(branch.terminator.kind, abi::TERM_BRANCH);
    let targets = unsafe { std::slice::from_raw_parts(branch.terminator.targets, 2) };
    assert!(targets
        .iter()
        .all(|target| target.kind == abi::TARGET_BLOCK));
    let taken = unsafe { &*archsem_function_find_block(function, targets[0].block) };
    assert_eq!(taken.start_address, BASE + 11);
    assert_eq!(branch.terminator.condition.fragment, 0);
    assert_ne!(branch.terminator.condition.value, abi::NO_VALUE);

    let fragments =
        unsafe { std::slice::from_raw_parts(branch.fragments, branch.fragment_count as usize) };
    let info = unsafe { &*archsem_fragment_get_info(fragments[0]) };
    assert_eq!(unsafe { text(info.mnemonic) }, "JE");
    assert_eq!(
        unsafe { text(info.disassembly) },
        "je short 000000000000600Bh"
    );
    assert_eq!(info.length, 2);
    let returns = blocks
        .iter()
        .filter(|block| block.terminator.kind == abi::TERM_RETURN)
        .count();
    assert_eq!(returns, 2);
    unsafe { archsem_function_free(function) };
}

#[test]
fn x86_function_with_rep_expands_repeat_blocks() {
    // rep movsb ; ret
    let (status, function) = lift_function(abi::ARCH_X86_64, &[0xf3, 0xa4, 0xc3], 0x7000, 0);
    assert_eq!(status, abi::STATUS_OK);
    let blocks = blocks(function);
    let controls = |block: &abi::Block| -> Vec<u32> {
        let fragments =
            unsafe { std::slice::from_raw_parts(block.fragments, block.fragment_count as usize) };
        fragments
            .iter()
            .map(|fragment| unsafe { (*archsem_fragment_control(*fragment)).kind })
            .collect()
    };
    // The root tests the count, then a self-looping body+latch block repeats.
    assert_eq!(controls(&blocks[0]), [abi::CONTROL_REPEAT]);
    let body = blocks
        .iter()
        .find(|block| controls(block).last() == Some(&abi::CONTROL_LOOP_LATCH))
        .expect("an expanded repeat body");
    assert_eq!(body.terminator.kind, abi::TERM_BRANCH);
    let targets = unsafe { std::slice::from_raw_parts(body.terminator.targets, 2) };
    assert!(targets.iter().any(|target| target.block == body.id));
    unsafe { archsem_function_free(function) };
}

#[test]
fn function_discovery_failure_can_keep_the_partial_snapshot() {
    // A valid NOP precedes a truncated two-byte opcode.
    let image = [0x90, 0x0f];
    let (status, function) = lift_function(abi::ARCH_X86_64, &image, 0x8000, 0);
    assert_eq!(status, abi::STATUS_DECODE_FAILED);
    assert!(function.is_null());

    let (status, function) =
        lift_function(abi::ARCH_X86_64, &image, 0x8000, abi::FUNCTION_KEEP_PARTIAL);
    assert_eq!(status, abi::STATUS_DECODE_FAILED);
    assert!(!function.is_null());
    assert_eq!(unsafe { archsem_function_is_complete(function) }, 0);
    unsafe { archsem_function_free(function) };
}

#[test]
fn x86_functions_with_indirect_jumps_lift_with_optimization() {
    let lifter = Lifter::new(abi::ARCH_X86_64, abi::LIFTER_OPTIMIZE);
    // An import thunk (jmp qword ptr [rip+0x10]); mov rax, rdi ; add rax, 8 ;
    // jmp rax; and a guarded thunk (cmp edi, 3 ; ja out ; jmp [rip] ; out: ret).
    let images: [&[u8]; 3] = [
        &[0xff, 0x25, 0x10, 0x00, 0x00, 0x00],
        &[0x48, 0x89, 0xf8, 0x48, 0x83, 0xc0, 0x08, 0xff, 0xe0],
        &[
            0x83, 0xff, 0x03, 0x77, 0x06, 0xff, 0x25, 0x00, 0x00, 0x00, 0x00, 0xc3,
        ],
    ];
    for image in images {
        let mut out = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            archsem_lift_function(
                lifter.0,
                image.as_ptr(),
                image.len(),
                0x1000,
                0x1000,
                abi::FUNCTION_KEEP_PARTIAL,
                &mut out,
                &mut error,
            )
        };
        let message = if error.is_null() {
            String::new()
        } else {
            let message = unsafe { text(archsem_error_message(error)) };
            unsafe { archsem_error_free(error) };
            message
        };
        assert_eq!(status, abi::STATUS_OK, "{image:02x?}: {message}");
        assert_eq!(unsafe { archsem_function_is_complete(out) }, 1);
        let indirect = blocks(out).iter().any(|block| {
            let terminator = &block.terminator;
            terminator.target_count != 0
                && unsafe {
                    std::slice::from_raw_parts(terminator.targets, terminator.target_count as usize)
                }
                .iter()
                .any(|target| target.kind == abi::TARGET_INDIRECT)
        });
        assert!(indirect, "{image:02x?}");
        unsafe { archsem_function_free(out) };
    }
}

#[test]
fn aarch64_function_follows_cbz() {
    const BASE: u64 = 0x9000;
    let words: [u32; 3] = [
        0xb4000040, // cbz x0, +8
        0xd65f03c0, // ret
        0xd65f03c0, // ret
    ];
    let image: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let (status, function) = lift_function(abi::ARCH_AARCH64, &image, BASE, 0);
    assert_eq!(status, abi::STATUS_OK);
    assert_eq!(blocks(function).len(), 3);
    unsafe { archsem_function_free(function) };
}

#[test]
fn null_arguments_are_rejected_without_crashing() {
    let mut out = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_lift_instruction(ptr::null(), [0x90].as_ptr(), 1, 0, &mut out, &mut error)
    };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    assert!(!error.is_null());
    unsafe { archsem_error_free(error) };

    let lifter = Lifter::new(abi::ARCH_X86_64, 0);
    let status =
        unsafe { archsem_lift_instruction(lifter.0, ptr::null(), 4, 0, &mut out, ptr::null_mut()) };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    assert!(unsafe { archsem_fragment_get_info(ptr::null()) }.is_null());
    let mut count = 7;
    assert!(unsafe { archsem_fragment_nodes(ptr::null(), &mut count) }.is_null());
    assert_eq!(count, 0);
}

#[test]
fn extensions_are_listed_and_selectable() {
    let names: Vec<_> = (0..archsem_arch_extension_count(abi::ARCH_X86_64))
        .map(|index| unsafe { text(archsem_arch_extension_name(abi::ARCH_X86_64, index)) })
        .collect();
    assert!(names.contains(&"avx".to_string()), "{names:?}");
    assert!(archsem_arch_extension_name(abi::ARCH_X86_64, names.len()).is_null());
    assert_eq!(archsem_arch_extension_count(77), 0);

    // Only SSE2: an AVX encoding no longer decodes.
    let sse2 = std::ffi::CString::new("sse2").unwrap();
    let list = [sse2.as_ptr()];
    let options = abi::LifterOptions {
        struct_size: std::mem::size_of::<abi::LifterOptions>() as u32,
        flags: 0,
        extensions: list.as_ptr(),
        extension_count: 1,
        segmentation: abi::SEGMENTATION_FLAT,
        reserved: 0,
        optimize: ptr::null(),
    };
    let mut raw = ptr::null_mut();
    let status = unsafe {
        archsem_lifter_new_with_options(abi::ARCH_X86_64, &options, &mut raw, ptr::null_mut())
    };
    assert_eq!(status, abi::STATUS_OK);
    let restricted = Lifter(raw);
    let vaddps = [0xc5, 0xf4, 0x58, 0xc2]; // vaddps ymm0, ymm1, ymm2
    assert_eq!(
        restricted.lift(&vaddps, 0).err().unwrap().0,
        abi::STATUS_DECODE_FAILED
    );
    assert!(Lifter::new(abi::ARCH_X86_64, 0).lift(&vaddps, 0).is_ok());
    // addps xmm0, xmm1 is SSE and still lifts.
    assert!(restricted.lift(&[0x0f, 0x58, 0xc1], 0).is_ok());

    // Unknown names and undersized records are rejected.
    let bogus = std::ffi::CString::new("avx9000").unwrap();
    let list = [bogus.as_ptr()];
    let mut error = ptr::null_mut();
    let options = abi::LifterOptions {
        extensions: list.as_ptr(),
        ..options
    };
    let status = unsafe {
        archsem_lifter_new_with_options(abi::ARCH_X86_64, &options, &mut raw, &mut error)
    };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
    assert!(unsafe { text(archsem_error_message(error)) }.contains("avx9000"));
    unsafe { archsem_error_free(error) };
    let small = abi::LifterOptions {
        struct_size: 4,
        ..options
    };
    let status = unsafe {
        archsem_lifter_new_with_options(abi::ARCH_X86_64, &small, &mut raw, ptr::null_mut())
    };
    assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
}

/// A sparse two-region address space served through the callback.
struct Sparse {
    regions: Vec<(u64, Vec<u8>)>,
    reads: std::cell::Cell<usize>,
}

unsafe extern "C" fn read_sparse(
    context: *mut std::ffi::c_void,
    address: u64,
    out: *mut u8,
    len: usize,
) -> std::ffi::c_int {
    let sparse = unsafe { &*(context as *const Sparse) };
    sparse.reads.set(sparse.reads.get() + 1);
    for (base, bytes) in &sparse.regions {
        let end = base + bytes.len() as u64;
        if address >= *base && address + len as u64 <= end {
            let start = (address - base) as usize;
            unsafe { std::ptr::copy_nonoverlapping(bytes[start..].as_ptr(), out, len) };
            return 1;
        }
    }
    0
}

fn discover(
    image: &abi::Image,
    entry: u64,
    options: Option<&abi::DiscoveryOptions>,
) -> (i32, *mut FunctionView, String) {
    let lifter = Lifter::new(abi::ARCH_X86_64, 0);
    let mut out = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_discover_function(
            lifter.0,
            image,
            entry,
            options.map_or(ptr::null(), |options| options as *const _),
            &mut out,
            &mut error,
        )
    };
    let message = if error.is_null() {
        String::new()
    } else {
        let message = unsafe { text(archsem_error_message(error)) };
        unsafe { archsem_error_free(error) };
        message
    };
    (status, out, message)
}

fn default_options() -> abi::DiscoveryOptions {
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
        optimize: ptr::null(),
        extra_scopes: ptr::null(),
        extra_scope_count: 0,
    }
}

#[test]
fn discovery_through_a_reader_callback_follows_jumps_across_regions() {
    // 0x1000: jmp 0x5000   ... 0x5000: ret
    let sparse = Sparse {
        regions: vec![
            (0x1000, vec![0xe9, 0xfb, 0x3f, 0x00, 0x00]),
            (0x5000, vec![0xc3]),
        ],
        reads: std::cell::Cell::new(0),
    };
    let image = abi::Image {
        struct_size: std::mem::size_of::<abi::Image>() as u32,
        reserved: 0,
        bytes: ptr::null(),
        len: 0,
        base: 0,
        read: Some(read_sparse),
        context: &sparse as *const Sparse as *mut _,
    };
    let (status, function, message) = discover(&image, 0x1000, None);
    assert_eq!(status, abi::STATUS_OK, "{message}");
    assert!(sparse.reads.get() > 0);
    let starts: Vec<_> = blocks(function).iter().map(|b| b.start_address).collect();
    assert_eq!(starts, [0x1000, 0x5000]);
    unsafe { archsem_function_free(function) };

    // Scoped to the first region, the jump becomes a direct exit.
    let options = abi::DiscoveryOptions {
        scope_start: 0x1000,
        scope_end: 0x2000,
        ..default_options()
    };
    let (status, function, message) = discover(&image, 0x1000, Some(&options));
    assert_eq!(status, abi::STATUS_OK, "{message}");
    let only = blocks(function);
    assert_eq!(only.len(), 1);
    let target = unsafe { &*only[0].terminator.targets };
    assert_eq!(target.kind, abi::TARGET_DIRECT);

    assert_eq!(target.address, 0x5000);
    unsafe { archsem_function_free(function) };

    // An extra scope over the second region lets the jump in again.
    let extra = [0x5000u64, 0x6000];
    let options = abi::DiscoveryOptions {
        scope_start: 0x1000,
        scope_end: 0x2000,
        extra_scopes: extra.as_ptr(),
        extra_scope_count: 1,
        ..default_options()
    };
    let (status, function, message) = discover(&image, 0x1000, Some(&options));
    assert_eq!(status, abi::STATUS_OK, "{message}");
    assert_eq!(blocks(function).len(), 2);
    unsafe { archsem_function_free(function) };

    // An unreadable entry is reported, not crashed on.
    let (status, function, _) = discover(&image, 0x9000, None);
    assert_eq!(status, abi::STATUS_INCOMPLETE);
    assert!(function.is_null());
}

#[test]
fn discovery_options_add_entries_and_enforce_limits() {
    // 0x100: ret ; 0x101: nop ; ret   (0x101 is only an additional entry)
    let bytes = [0xc3, 0x90, 0xc3];
    let image = abi::Image {
        struct_size: std::mem::size_of::<abi::Image>() as u32,
        reserved: 0,
        bytes: bytes.as_ptr(),
        len: bytes.len(),
        base: 0x100,
        read: None,
        context: ptr::null_mut(),
    };
    let (status, function, _) = discover(&image, 0x100, None);
    assert_eq!(status, abi::STATUS_OK);
    assert_eq!(blocks(function).len(), 1);
    unsafe { archsem_function_free(function) };

    let extra = [0x101u64];
    let options = abi::DiscoveryOptions {
        additional_entries: extra.as_ptr(),
        additional_entry_count: 1,
        ..default_options()
    };
    let (status, function, message) = discover(&image, 0x100, Some(&options));
    assert_eq!(status, abi::STATUS_OK, "{message}");
    assert!(blocks(function).iter().any(|b| b.start_address == 0x101));
    unsafe { archsem_function_free(function) };

    let options = abi::DiscoveryOptions {
        additional_entries: extra.as_ptr(),
        additional_entry_count: 1,
        max_instructions: 1,
        flags: abi::FUNCTION_KEEP_PARTIAL,
        ..default_options()
    };
    let (status, function, message) = discover(&image, 0x100, Some(&options));
    assert_eq!(status, abi::STATUS_INCOMPLETE, "{message}");
    assert!(!function.is_null());
    assert_eq!(unsafe { archsem_function_is_complete(function) }, 0);
    unsafe { archsem_function_free(function) };

    let reversed = abi::DiscoveryOptions {
        scope_start: 0x200,
        scope_end: 0x100,
        ..default_options()
    };
    assert_eq!(
        discover(&image, 0x100, Some(&reversed)).0,
        abi::STATUS_INVALID_ARGUMENT
    );
}

#[test]
fn fragment_info_carries_decoder_and_catalog_facts() {
    let lifter = Lifter::new(abi::ARCH_X86_64, 0);
    let cmov = lifter.lift(&[0x48, 0x0f, 0x44, 0xc3], 0).unwrap(); // cmove rax, rbx
    let info = cmov.info();
    assert_eq!(info.flow, abi::FLOW_SEQUENTIAL);
    assert_eq!(unsafe { text(info.semantic_row) }, "CMOVcc");
    assert_eq!(info.coverage, abi::COVERAGE_EXACT);
    assert!(!unsafe { text(info.provider) }.is_empty());
    assert!(
        unsafe { text(info.profiles) }.contains("x86"),
        "{}",
        unsafe { text(info.profiles) }
    );
    assert!(unsafe { text(info.fidelity) }.contains("Exact"));
    let semantics = unsafe { text(archsem_fragment_semantics(cmov.0)) };
    println!("{semantics}");

    let jcc = lifter.lift(&[0x74, 0x00], 0).unwrap();
    let info = jcc.info();
    assert_eq!(info.flow, abi::FLOW_CONDITIONAL_BRANCH);
    assert_eq!(unsafe { text(info.provider) }, "architecture-program");
    assert_eq!(unsafe { text(info.semantic_row) }, "Jcc");
    assert_eq!(info.coverage, abi::COVERAGE_EXACT);
    assert!(!unsafe { text(archsem_fragment_semantics(jcc.0)) }.is_empty());

    let ret = lifter.lift(&[0xc3], 0).unwrap();
    assert_eq!(ret.info().flow, abi::FLOW_RETURN);
    assert!(!unsafe { text(archsem_fragment_semantics(ret.0)) }.is_empty());

    let arm = Lifter::new(abi::ARCH_AARCH64, 0);
    let add = arm.lift(&0x8b020020u32.to_le_bytes(), 0).unwrap();
    assert_eq!(unsafe { text(add.info().semantic_row) }, "ADD");
    assert_eq!(add.info().flow, abi::FLOW_SEQUENTIAL);
}

#[cfg(not(feature = "symex"))]
#[test]
fn symex_is_reported_unavailable_when_disabled() {
    assert_eq!(archsem_symex_available(), 0);
    let mut out = ptr::null_mut();
    let mut error = ptr::null_mut();
    // Any live function will do; the stub rejects before looking at it.
    let bytes = [0xc3];
    let lifter = Lifter::new(abi::ARCH_X86_64, 0);
    let mut function = ptr::null_mut();
    unsafe {
        archsem_lift_function(
            lifter.0,
            bytes.as_ptr(),
            1,
            0,
            0,
            0,
            &mut function,
            ptr::null_mut(),
        )
    };
    let status = unsafe { archsem_symex_run(function, ptr::null(), &mut out, &mut error) };
    assert_eq!(status, abi::STATUS_UNSUPPORTED);
    assert!(unsafe { text(archsem_error_message(error)) }.contains("symex"));
    unsafe {
        archsem_error_free(error);
        archsem_function_free(function);
    }
}

/// The TRAP_IF nodes of `nodes` that carry an error code, checked against the
/// flat-record contract: the code is a 32-bit value and the node's second input.
fn coded_traps(nodes: &[abi::Node], bits: &[u16]) -> usize {
    let mut coded = 0;
    for node in nodes {
        if node.kind != abi::NODE_TRAP_IF {
            assert_eq!(node.error_code, abi::NO_VALUE, "kind {}", node.kind);
            continue;
        }
        if node.error_code == abi::NO_VALUE {
            assert_eq!(node.input_count, 1);
            continue;
        }
        coded += 1;
        assert_eq!(node.input_count, 2);
        let inputs = unsafe { std::slice::from_raw_parts(node.inputs, 2) };
        assert_eq!(inputs[1], node.error_code);
        assert_eq!(bits[node.error_code as usize], 32);
        assert!(unsafe { text(node.op_name) }.starts_with('#'));
    }
    coded
}

#[test]
fn architectural_segmentation_exposes_fault_error_codes() {
    let lifter =
        Lifter::with_segmentation(abi::ARCH_X86_32, abi::SEGMENTATION_ARCHITECTURAL).unwrap();

    // mov eax, [ebx]: protected-mode address formation checks DS's cached
    // limit and attributes, raising #GP(0) through a TRAP_IF whose error code
    // is an explicit 32-bit value.
    let mov_eax_ebx = [0x8b, 0x03];
    let fragment = lifter.lift(&mov_eax_ebx, 0x1000).unwrap();
    let coded = coded_traps(fragment.nodes(), fragment.value_bits());
    assert!(coded > 0, "{}", fragment.text());
    assert!(
        fragment.text().contains(" error_code v"),
        "{}",
        fragment.text()
    );
    let trap = fragment
        .nodes()
        .iter()
        .find(|node| node.kind == abi::NODE_TRAP_IF && node.error_code != abi::NO_VALUE)
        .unwrap();
    assert_eq!(unsafe { text(trap.op_name) }, "#GP");
    let code = fragment
        .nodes()
        .iter()
        .find(|node| node.output_count == 1 && unsafe { *node.outputs } == trap.error_code)
        .unwrap();
    assert_eq!((code.kind, code.constant), (abi::NODE_CONST, 0));

    // The flat model (the default, or selected explicitly) emits no segment
    // checks for the same operand.
    let traps = |lifter: &Lifter| {
        let fragment = lifter.lift(&mov_eax_ebx, 0x1000).unwrap();
        coded_traps(fragment.nodes(), fragment.value_bits());
        fragment
            .nodes()
            .iter()
            .filter(|node| node.kind == abi::NODE_TRAP_IF)
            .count()
    };
    assert_eq!(traps(&Lifter::new(abi::ARCH_X86_32, 0)), 0);
    let explicit_flat =
        Lifter::with_segmentation(abi::ARCH_X86_32, abi::SEGMENTATION_FLAT).unwrap();
    assert_eq!(traps(&explicit_flat), 0);

    // CFG discovery lifts every instruction under the lifter's model.
    let image = [0x8b, 0x03, 0xc3]; // mov eax, [ebx]; ret
    let mut function = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe {
        archsem_lift_function(
            lifter.0,
            image.as_ptr(),
            image.len(),
            0x1000,
            0x1000,
            0,
            &mut function,
            &mut error,
        )
    };
    assert_eq!(status, abi::STATUS_OK, "{}", unsafe {
        if error.is_null() {
            String::new()
        } else {
            text(archsem_error_message(error))
        }
    });
    let mut discovered = 0;
    for block in blocks(function) {
        let fragments =
            unsafe { std::slice::from_raw_parts(block.fragments, block.fragment_count as usize) };
        for &fragment in fragments {
            let mut count = 0;
            let nodes = unsafe { archsem_fragment_nodes(fragment, &mut count) };
            let nodes = unsafe { std::slice::from_raw_parts(nodes, count) };
            let mut bit_count = 0;
            let bits = unsafe { archsem_fragment_value_bits(fragment, &mut bit_count) };
            let bits = unsafe { std::slice::from_raw_parts(bits, bit_count) };
            discovered += coded_traps(nodes, bits);
        }
    }
    assert!(discovered > 0);
    unsafe { archsem_function_free(function) };
}

#[test]
fn architectural_descriptor_routes_lift_with_their_requirements() {
    let lifter =
        Lifter::with_segmentation(abi::ARCH_X86_32, abi::SEGMENTATION_ARCHITECTURAL).unwrap();
    // call far 003B:0 and mov ds, ax: descriptor routes that previously
    // failed with ARCHSEM_STATUS_LIFT_FAILED under this model.
    let call_far = [0x9a, 0x00, 0x00, 0x00, 0x00, 0x3b, 0x00];
    let fragment = lifter.lift(&call_far, 0x3000).unwrap();
    let require = fragment
        .nodes()
        .iter()
        .find(|node| node.kind == abi::NODE_REQUIRE)
        .unwrap_or_else(|| panic!("no REQUIRE node:\n{}", fragment.text()));
    assert_eq!(require.input_count, 1);
    assert_eq!(require.output_count, 0);
    assert_eq!(require.error_code, abi::NO_VALUE);
    let pred = unsafe { *require.inputs };
    assert_eq!(fragment.value_bits()[pred as usize], 1);
    let reason = unsafe { text(require.op_name) };
    assert_eq!(
        reason,
        "architectural transfers with CET require a CET route"
    );
    assert_eq!(unsafe { text(require.detail) }, reason);
    assert!(
        fragment
            .text()
            .contains(&format!("require v{pred} {reason}")),
        "{}",
        fragment.text()
    );

    let mov_ds = [0x8e, 0xd8];
    assert!(lifter.lift(&mov_ds, 0x3000).is_ok());
}

#[test]
fn lifter_options_reject_unknown_segmentation_models() {
    for model in [2, 7, u32::MAX] {
        let (status, message) = Lifter::with_segmentation(abi::ARCH_X86_32, model)
            .err()
            .unwrap();
        assert_eq!(status, abi::STATUS_INVALID_ARGUMENT);
        assert!(message.contains("segmentation"), "{message}");
    }
    // Both known models are accepted for every architecture.
    for arch in [
        abi::ARCH_X86_64,
        abi::ARCH_X86_32,
        abi::ARCH_X86_16,
        abi::ARCH_AARCH64,
    ] {
        for model in [abi::SEGMENTATION_FLAT, abi::SEGMENTATION_ARCHITECTURAL] {
            assert!(Lifter::with_segmentation(arch, model).is_ok());
        }
    }
}
#[test]
fn arm64_reciprocal_fma_has_typed_inputs_and_rounding_metadata() {
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    for word in [
        0x5e22_fc20u32,
        0x5e62_fc20,
        0x0e22_fc20,
        0x4e22_fc20,
        0x4e62_fc20,
        0x5ea2_fc20,
        0x5ee2_fc20,
        0x0ea2_fc20,
        0x4ea2_fc20,
        0x4ee2_fc20,
    ] {
        let fragment = lifter.lift(&word.to_le_bytes(), 0x1000).unwrap();
        let fmas: Vec<_> = fragment
            .nodes()
            .iter()
            .filter(|n| n.kind == abi::NODE_FP_FMA_STATUS)
            .collect();
        let bits = if word & (1 << 22) == 0 { 32 } else { 64 };
        let lanes = if word & (1 << 28) != 0 {
            1
        } else if word & (1 << 30) == 0 || bits == 64 {
            2
        } else {
            4
        };
        assert_eq!(fmas.len(), 2 * lanes);
        for pair in fmas.as_chunks::<2>().0 {
            assert_eq!(pair[0].input_count, 4);
            assert_eq!(pair[1].input_count, 3);
            assert!(unsafe { text(pair[0].detail) }.contains("ControlReg"));
            assert!(unsafe { text(pair[1].op_name) }.contains("Nearest"));
        }
        let mut count = 0usize;
        let widths = unsafe { archsem_fragment_value_bits(fragment.0, &mut count) };
        let widths = unsafe { std::slice::from_raw_parts(widths, count) };
        for node in &fmas {
            assert_eq!(node.output_count, 2);
            assert_eq!(node.bits, bits);
            let outputs = unsafe { std::slice::from_raw_parts(node.outputs, 2) };
            assert_eq!(widths[outputs[0] as usize], node.bits);
            assert_eq!(widths[outputs[1] as usize], 32);
        }
        assert!(unsafe { text(fmas[0].detail) }.contains("ControlReg"));
        assert!(unsafe { text(fmas[1].op_name) }.contains("Nearest"));
        assert!(fragment.text().contains("fma.status.dynamic"));
        assert_eq!(abi::NODE_FP_BINOP, 19);
        assert_eq!(abi::NODE_CLEAR_RESERVATION, 32);
        assert_eq!(abi::NODE_FP_FMA, 33);
        assert_eq!(abi::NODE_FP_FMA_STATUS, 34);
    }
}

#[test]
fn native_fp_identity_is_scoped_to_the_fixed_width_reference_forms() {
    assert!(unsafe { archsem_fragment_aarch64_native_fp(ptr::null()) }.is_null());
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    // SVE FRINTN with a shared mnemonic, scalar FRINT32X, and scalar FADD.
    for word in [0x6580_a020u32, 0x1e28_c020, 0x1e22_2820] {
        let fragment = lifter.lift(&word.to_le_bytes(), 0x1000).unwrap();
        assert!(unsafe { archsem_fragment_aarch64_native_fp(fragment.0) }.is_null());
    }
}

#[test]
fn arm64_scalar_comparisons_have_integer_flags_and_ordered_four_argument_effects() {
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    for bits in [16, 32, 64] {
        let width = match bits {
            16 => 3,
            32 => 0,
            _ => 1,
        } << 22;
        for (base, marker) in [
            (0x1e212000u32, "aarch64.fcmp.quiet.effects"),
            (0x1e212010, "aarch64.fcmpe.signaling.effects"),
            (0x1e202008, "aarch64.fcmp.quiet.effects"),
            (0x1e202018, "aarch64.fcmpe.signaling.effects"),
            (0x1e21040a, "aarch64.fccmp.quiet.effects"),
            (0x1e21041a, "aarch64.fccmpe.signaling.effects"),
        ] {
            let fragment = lifter.lift(&(base | width).to_le_bytes(), 0x1000).unwrap();
            let nodes = fragment.nodes();
            let name = marker.split('.').nth(1).unwrap();
            let mask = fragment.assert_native_fp(base | width, name, bits, 1);
            assert_eq!(mask, if bits == 16 { 0x0008_0100 } else { 0x0100_8103 });
            let intrinsics: Vec<_> = nodes
                .iter()
                .filter(|n| n.kind == abi::NODE_INTRINSIC)
                .collect();
            assert_eq!(intrinsics.len(), 2);
            assert_eq!(
                unsafe { text(intrinsics[0].op_name) },
                "aarch64.fp.round.controls"
            );
            assert_eq!(intrinsics[0].bits, 3);
            assert_eq!(unsafe { text(intrinsics[1].op_name) }, marker);
            assert_eq!(intrinsics[1].input_count, 4);
            assert_eq!(intrinsics[1].output_count, 0);
            assert!(unsafe { text(intrinsics[1].detail) }.contains("revision: 1"));
            let boundary = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_INTRINSIC && unsafe { text(n.op_name) } == marker)
                .unwrap();
            let sticky = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_WRITE_REG_COND && n.reg.cid == 513)
                .unwrap();
            assert!(boundary < sticky);
            let writes: Vec<_> = nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.kind == abi::NODE_WRITE_REG)
                .collect();
            assert_eq!(writes.len(), 4);
            for (index, n) in writes {
                assert!(sticky < index);
                assert!((0x80..=0x83).contains(&n.reg.cid));
                assert_eq!(n.bits, 1);
            }
        }
    }
}

#[test]
fn arm64_fjcvtzs_exposes_modular_value_flags_and_an_ordered_guest_boundary() {
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    for d in 0..32u32 {
        for n in 0..32u32 {
            let word = 0x1e7e0000 | (n << 5) | d;
            let fragment = lifter.lift(&word.to_le_bytes(), 0x1000).unwrap();
            let nodes = fragment.nodes();
            let mask = fragment.assert_native_fp(word, "FJCVTZS", 64, 1);
            assert_eq!(mask, 0x0100_9103);
            let intrinsics: Vec<_> = nodes
                .iter()
                .filter(|n| n.kind == abi::NODE_INTRINSIC)
                .collect();
            assert_eq!(intrinsics.len(), 2);
            assert_eq!(
                unsafe { text(intrinsics[0].op_name) },
                "aarch64.fp.round.controls"
            );
            assert_eq!(intrinsics[0].input_count, 1);
            assert_eq!(intrinsics[0].output_count, 1);
            assert_eq!(intrinsics[0].bits, 3);
            assert_eq!(
                unsafe { text(intrinsics[1].op_name) },
                "aarch64.fjcvtzs.effects"
            );
            assert_eq!(intrinsics[1].input_count, 2);
            assert_eq!(intrinsics[1].output_count, 0);
            assert!(unsafe { text(intrinsics[1].detail) }.contains("revision: 1"));
            let boundary = nodes
                .iter()
                .position(|n| {
                    n.kind == abi::NODE_INTRINSIC
                        && unsafe { text(n.op_name) } == "aarch64.fjcvtzs.effects"
                })
                .unwrap();
            let sticky = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_WRITE_REG_COND && n.reg.cid == 513)
                .unwrap();
            assert!(boundary < sticky);
            let dest = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_WRITE_REG && n.reg.cid < 32);
            if d == 31 {
                assert!(dest.is_none());
            } else {
                let dest = dest.unwrap();
                assert!(sticky < dest);
                assert_eq!(nodes[dest].reg.cid, d);
                assert_eq!(nodes[dest].bits, 64);
            }
            for cid in 0x80..=0x83 {
                let flag = nodes
                    .iter()
                    .position(|n| n.kind == abi::NODE_WRITE_REG && n.reg.cid == cid)
                    .unwrap();
                assert!(sticky < flag);
                assert_eq!(nodes[flag].bits, 1);
            }
        }
    }
}

#[test]
fn arm64_range_frint_values_are_explicit_and_guest_effects_have_no_value_output() {
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    for (scalar, vector, marker) in [
        (0x1e28c000u32, 0x2e21e800u32, "aarch64.frint32x.effects"),
        (0x1e284000, 0x0e21e800, "aarch64.frint32z.effects"),
        (0x1e29c000, 0x2e21f800, "aarch64.frint64x.effects"),
        (0x1e294000, 0x0e21f800, "aarch64.frint64z.effects"),
    ] {
        for word in [
            scalar,
            scalar | (1 << 22),
            vector,
            vector | (1 << 30),
            vector | (1 << 30) | (1 << 22),
        ] {
            let fragment = lifter.lift(&(word | 0x20).to_le_bytes(), 0x1000).unwrap();
            let nodes = fragment.nodes();
            let intrinsics: Vec<_> = nodes
                .iter()
                .filter(|n| {
                    n.kind == abi::NODE_INTRINSIC
                        && unsafe { text(n.op_name) } != "aarch64.simd.write_extent"
                })
                .collect();
            assert_eq!(intrinsics.len(), 2);
            assert_eq!(
                unsafe { text(intrinsics[0].op_name) },
                "aarch64.fp.round.controls"
            );
            assert_eq!(intrinsics[0].input_count, 1);
            assert_eq!(intrinsics[0].output_count, 1);
            assert_eq!(intrinsics[0].bits, 3);
            assert_eq!(unsafe { text(intrinsics[1].op_name) }, marker);
            assert_eq!(intrinsics[1].input_count, 2);
            assert_eq!(intrinsics[1].output_count, 0);
            assert!(unsafe { text(intrinsics[1].detail) }.contains("revision: 1"));
            assert!(!nodes.iter().any(|n| matches!(
                n.kind,
                abi::NODE_FP_BINOP | abi::NODE_FP_FMA | abi::NODE_FP_FMA_STATUS
            )));
            let boundary = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_INTRINSIC && unsafe { text(n.op_name) } == marker)
                .unwrap();
            let sticky = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_WRITE_REG_COND && n.reg.cid == 513)
                .unwrap();
            let destination = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_WRITE_REG && n.reg.cid == 0x100)
                .unwrap();
            assert!(boundary < sticky && sticky < destination);
            assert_eq!(nodes[destination].bits, 128);
        }
    }
}
#[test]
fn arm64_frint_forms_expose_integer_values_ordered_traces_and_sticky_writes() {
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    for (scalar, vector, marker) in [
        (0x1e244000u32, 0x0e218800u32, "aarch64.frintn.effects"),
        (0x1e264000, 0x2e218800, "aarch64.frinta.effects"),
        (0x1e24c000, 0x0ea18800, "aarch64.frintp.effects"),
        (0x1e254000, 0x0e219800, "aarch64.frintm.effects"),
        (0x1e25c000, 0x0ea19800, "aarch64.frintz.effects"),
        (0x1e27c000, 0x2ea19800, "aarch64.frinti.effects"),
        (0x1e274000, 0x2e219800, "aarch64.frintx.exact.effects"),
    ] {
        for (word, bits, lanes) in [
            (scalar, 32, 1),
            (scalar | (3 << 22), 16, 1),
            (scalar | (1 << 22), 64, 1),
            (vector, 32, 2),
            (vector | (1 << 30), 32, 4),
            (vector | (1 << 30) | (1 << 22), 64, 2),
            (vector | 0x580000, 16, 4),
            (vector | 0x580000 | (1 << 30), 16, 8),
        ] {
            let fragment = lifter.lift(&(word | 0x20).to_le_bytes(), 0x1000).unwrap();
            let nodes = fragment.nodes();
            let name = marker.split('.').nth(1).unwrap();
            let mask = fragment.assert_native_fp(word | 0x20, name, bits, lanes);
            let mode = match name {
                "frinti" => 0x00c0_0000,
                "frintx" => 0x00c0_1000,
                _ => 0,
            };
            let format = if bits == 16 { 0x0208_0102 } else { 0x0300_8103 };
            assert_eq!(mask, format | mode | if lanes == 1 { 4 } else { 0 });
            let intrinsics: Vec<_> = nodes
                .iter()
                .filter(|n| {
                    n.kind == abi::NODE_INTRINSIC
                        && unsafe { text(n.op_name) } != "aarch64.simd.write_extent"
                })
                .collect();
            assert_eq!(intrinsics.len(), 2);
            assert_eq!(
                unsafe { text(intrinsics[0].op_name) },
                "aarch64.fp.round.controls"
            );
            assert_eq!(intrinsics[0].input_count, 1);
            assert_eq!(intrinsics[0].output_count, 1);
            assert_eq!(intrinsics[0].bits, 3);
            assert_eq!(unsafe { text(intrinsics[1].op_name) }, marker);
            assert_eq!(intrinsics[1].input_count, 2);
            assert_eq!(intrinsics[1].output_count, 0);
            assert!(unsafe { text(intrinsics[1].detail) }.contains("revision: 1"));
            assert!(!nodes.iter().any(|n| matches!(
                n.kind,
                abi::NODE_FP_BINOP | abi::NODE_FP_FMA | abi::NODE_FP_FMA_STATUS
            )));
            let boundary = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_INTRINSIC && unsafe { text(n.op_name) } == marker)
                .unwrap();
            let sticky = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_WRITE_REG_COND && n.reg.cid == 513)
                .unwrap();
            let destination = nodes
                .iter()
                .position(|n| n.kind == abi::NODE_WRITE_REG && n.reg.cid == 0x100)
                .unwrap();
            assert!(boundary < sticky && sticky < destination);
        }
    }
}
#[test]
fn arm64_fp_mask_comparisons_expose_all_shapes_ordered_traces_and_parent_writes() {
    // Independently assembled H/S/D, scalar/short/full vectors and zero forms.
    mod forms {
        include!("../../architectura-lang/tests/fixtures/arm64_fp_mask_compare_forms.rs");
        pub fn all() -> &'static [(usize, u16, Option<u16>, bool, u32)] {
            FORMS
        }
    }
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    let names = [
        "fcmeq", "fcmgt", "fcmge", "fcmlt", "fcmle", "facge", "facgt",
    ];
    for &(kind, bits, lanes, zero, word) in forms::all() {
        let fragment = lifter.lift(&word.to_le_bytes(), 0x1000).unwrap();
        let nodes = fragment.nodes();
        let mask = fragment.assert_native_fp(word, names[kind], bits, lanes.unwrap_or(1));
        let format = if bits == 16 { 0x0008_0100 } else { 0x0100_8103 };
        assert_eq!(mask, format | if lanes.is_none() && !zero { 4 } else { 0 });
        let intrinsics: Vec<_> = nodes
            .iter()
            .filter(|n| {
                n.kind == abi::NODE_INTRINSIC
                    && unsafe { text(n.op_name) } != "aarch64.simd.write_extent"
            })
            .collect();
        assert_eq!(intrinsics.len(), 2);
        assert_eq!(
            unsafe { text(intrinsics[0].op_name) },
            "aarch64.fp.round.controls"
        );
        assert_eq!(intrinsics[0].bits, 3);
        assert_eq!(intrinsics[0].input_count, 1);
        assert_eq!(intrinsics[0].output_count, 1);
        let marker = format!("aarch64.{}.effects", names[kind]);
        assert_eq!(unsafe { text(intrinsics[1].op_name) }, marker);
        assert_eq!(intrinsics[1].input_count, 3);
        assert_eq!(intrinsics[1].output_count, 0);
        assert!(unsafe { text(intrinsics[1].detail) }.contains("revision: 1"));
        let mut count = 0;
        let widths = unsafe { archsem_fragment_value_bits(fragment.0, &mut count) };
        let widths = unsafe { std::slice::from_raw_parts(widths, count) };
        let inputs = unsafe { std::slice::from_raw_parts(intrinsics[1].inputs, 3) };
        assert_eq!(widths[inputs[2] as usize], 256);
        assert!(!nodes.iter().any(|n| matches!(
            n.kind,
            abi::NODE_FP_BINOP | abi::NODE_FP_FMA | abi::NODE_FP_FMA_STATUS
        )));
        let boundary = nodes
            .iter()
            .position(|n| n.kind == abi::NODE_INTRINSIC && unsafe { text(n.op_name) } == marker)
            .unwrap();
        let sticky = nodes
            .iter()
            .position(|n| n.kind == abi::NODE_WRITE_REG_COND && n.reg.cid == 513)
            .unwrap();
        let destination = nodes
            .iter()
            .position(|n| n.kind == abi::NODE_WRITE_REG && n.reg.cid == 0x100)
            .unwrap();
        assert!(boundary < sticky && sticky < destination);
        assert_eq!(nodes[destination].bits, 128);
    }
}
#[test]
fn arm64_fp_sign_operations_expose_only_bit_graphs_and_guest_controls() {
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    for word in [
        0x1ee0c020u32,
        0x1e20c020,
        0x1e60c020,
        0x0ef8f820,
        0x4ef8f820,
        0x0ea0f820,
        0x4ea0f820,
        0x4ee0f820,
        0x1ee14020,
        0x1e214020,
        0x1e614020,
        0x2ef8f820,
        0x6ef8f820,
        0x2ea0f820,
        0x6ea0f820,
        0x6ee0f820,
    ] {
        let f = lifter.lift(&word.to_le_bytes(), 0x1000).unwrap();
        let query: Vec<_> = f
            .nodes()
            .iter()
            .filter(|n| {
                n.kind == abi::NODE_INTRINSIC
                    && unsafe { text(n.op_name) } != "aarch64.simd.write_extent"
            })
            .collect();
        assert_eq!(query.len(), 1);
        assert_eq!(
            unsafe { text(query[0].op_name) },
            "aarch64.fp.sign.controls"
        );
        assert_eq!(query[0].input_count, 1);
        assert_eq!(query[0].output_count, 1);
        assert_eq!(query[0].bits, 2);
        assert!(!f.nodes().iter().any(|n| matches!(
            n.kind,
            abi::NODE_FP_BINOP | abi::NODE_FP_FMA | abi::NODE_FP_FMA_STATUS
        )));
        assert!(!f.nodes().iter().any(|n| matches!(
            n.kind,
            abi::NODE_READ_REG | abi::NODE_WRITE_REG | abi::NODE_WRITE_REG_COND
        ) && n.reg.cid == 513));
    }
}
#[test]
fn arm64_fp_minmax_exposes_integer_results_sme_underflow_queries_and_ordered_trace() {
    mod forms {
        include!("../../architectura-lang/tests/fixtures/arm64_fp_minmax_forms.rs");
        pub fn all() -> &'static [(usize, u16, Option<u16>, bool, u32)] {
            FORMS
        }
    }
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    let names = ["fmin", "fmax", "fminnm", "fmaxnm"];
    for &(kind, bits, lanes, _, word) in forms::all() {
        let fragment = lifter.lift(&word.to_le_bytes(), 0x1000).unwrap();
        let nodes = fragment.nodes();
        let mask = fragment.assert_native_fp(word, names[kind], bits, lanes.unwrap_or(1));
        let format = if bits == 16 { 0x0208_0902 } else { 0x0300_8903 };
        let inexact = if bits != 16 && kind >= 2 { 1 << 12 } else { 0 };
        assert_eq!(mask, format | inexact | if lanes.is_none() { 4 } else { 0 });
        let queries: Vec<_> = nodes
            .iter()
            .filter(|n| {
                n.kind == abi::NODE_INTRINSIC
                    && unsafe { text(n.op_name) } != "aarch64.simd.write_extent"
            })
            .collect();
        assert_eq!(queries.len(), 2 + usize::from(lanes.unwrap_or(1)));
        assert_eq!(
            unsafe { text(queries[0].op_name) },
            "aarch64.fp.round.controls"
        );
        assert_eq!(queries[0].bits, 3);
        for query in &queries[1..queries.len() - 1] {
            assert_eq!(
                unsafe { text(query.op_name) },
                "aarch64.fp.minmax.underflow_enabled"
            );
            assert_eq!(query.input_count, 1);
            assert_eq!(query.output_count, 1);
            assert_eq!(query.bits, 1);
        }
        let marker = format!("aarch64.{}.effects", names[kind]);
        let effects = queries.last().unwrap();
        assert_eq!(unsafe { text(effects.op_name) }, marker);
        assert_eq!(effects.input_count, 3);
        assert_eq!(effects.output_count, 0);
        assert!(unsafe { text(effects.detail) }.contains("revision: 1"));
        let mut count = 0;
        let widths = unsafe { archsem_fragment_value_bits(fragment.0, &mut count) };
        let widths = unsafe { std::slice::from_raw_parts(widths, count) };
        let inputs = unsafe { std::slice::from_raw_parts(effects.inputs, 3) };
        assert_eq!(widths[inputs[0] as usize], bits * lanes.unwrap_or(1));
        assert_eq!(widths[inputs[1] as usize], bits * lanes.unwrap_or(1));
        assert_eq!(widths[inputs[2] as usize], 512);
        assert!(!nodes.iter().any(|n| matches!(
            n.kind,
            abi::NODE_FP_BINOP | abi::NODE_FP_FMA | abi::NODE_FP_FMA_STATUS
        )));
        let boundary = nodes
            .iter()
            .position(|n| n.kind == abi::NODE_INTRINSIC && unsafe { text(n.op_name) } == marker)
            .unwrap();
        let sticky = nodes
            .iter()
            .position(|n| n.kind == abi::NODE_WRITE_REG_COND && n.reg.cid == 513)
            .unwrap();
        let destination = nodes
            .iter()
            .position(|n| n.kind == abi::NODE_WRITE_REG && n.reg.cid == 0x100)
            .unwrap();
        assert!(boundary < sticky && sticky < destination);
        assert_eq!(nodes[destination].bits, 128);
    }
}
#[test]
fn arm64_fp_minmax_reduce_exposes_integer_results_sme_underflow_queries_and_ordered_trace() {
    mod forms {
        include!("../../architectura-lang/tests/fixtures/arm64_fp_minmax_reduce_forms.rs");
        pub fn all() -> &'static [(usize, u16, u16, bool, u32)] {
            FORMS
        }
    }
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    let names = [
        "fminp", "fmaxp", "fminnmp", "fmaxnmp", "fminv", "fmaxv", "fminnmv", "fmaxnmv",
    ];
    for &(kind, bits, lanes, scalar, word) in forms::all() {
        let fragment = lifter.lift(&word.to_le_bytes(), 0x1000).unwrap();
        let nodes = fragment.nodes();
        let mask = fragment.assert_native_fp(word, names[kind], bits, lanes);
        let format = if bits == 16 { 0x0208_0902 } else { 0x0300_8903 };
        let inexact = if bits != 16 && names[kind].contains("nm") {
            1 << 12
        } else {
            0
        };
        assert_eq!(mask, format | inexact);
        let queries: Vec<_> = nodes
            .iter()
            .filter(|n| {
                n.kind == abi::NODE_INTRINSIC
                    && unsafe { text(n.op_name) } != "aarch64.simd.write_extent"
            })
            .collect();
        let operations = if kind >= 4 {
            lanes - 1
        } else if scalar {
            1
        } else {
            lanes
        };
        assert_eq!(queries.len(), 2 + usize::from(operations));
        assert_eq!(
            unsafe { text(queries[0].op_name) },
            "aarch64.fp.round.controls"
        );
        assert_eq!(queries[0].bits, 3);
        for query in &queries[1..queries.len() - 1] {
            assert_eq!(
                unsafe { text(query.op_name) },
                "aarch64.fp.minmax.underflow_enabled"
            );
            assert_eq!(query.input_count, 1);
            assert_eq!(query.output_count, 1);
            assert_eq!(query.bits, 1);
        }
        let suffix = if kind >= 4 {
            "effects"
        } else if scalar {
            "scalar.effects"
        } else {
            "vector.effects"
        };
        let marker = format!("aarch64.{}.{}", names[kind], suffix);
        let effects = queries.last().unwrap();
        assert_eq!(unsafe { text(effects.op_name) }, marker);
        let inputs_count = if scalar { 2 } else { 3 };
        assert_eq!(effects.input_count, inputs_count);
        assert_eq!(effects.output_count, 0);
        assert!(unsafe { text(effects.detail) }.contains("revision: 1"));
        let mut count = 0;
        let widths = unsafe { archsem_fragment_value_bits(fragment.0, &mut count) };
        let widths = unsafe { std::slice::from_raw_parts(widths, count) };
        let inputs = unsafe { std::slice::from_raw_parts(effects.inputs, inputs_count as usize) };
        assert_eq!(widths[inputs[0] as usize], bits * lanes);
        if !scalar {
            assert_eq!(widths[inputs[1] as usize], bits * lanes);
        }
        assert_eq!(widths[*inputs.last().unwrap() as usize], 512);
        assert!(!nodes.iter().any(|n| matches!(
            n.kind,
            abi::NODE_FP_BINOP | abi::NODE_FP_FMA | abi::NODE_FP_FMA_STATUS
        )));
        let boundary = nodes
            .iter()
            .position(|n| n.kind == abi::NODE_INTRINSIC && unsafe { text(n.op_name) } == marker)
            .unwrap();
        let sticky = nodes
            .iter()
            .position(|n| n.kind == abi::NODE_WRITE_REG_COND && n.reg.cid == 513)
            .unwrap();
        let destination = nodes
            .iter()
            .position(|n| n.kind == abi::NODE_WRITE_REG && n.reg.cid == 0x100)
            .unwrap();
        assert!(boundary < sticky && sticky < destination);
        assert_eq!(nodes[destination].bits, 128);
    }
}
#[test]
fn arm64_estimates_keep_integer_values_and_typed_guest_feature_queries() {
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    for word in [
        0x5ea1_d820u32,
        0x5ee1_d820,
        0x0ea1_d820,
        0x4ea1_d820,
        0x4ee1_d820,
        0x7ea1_d820,
        0x7ee1_d820,
        0x2ea1_d820,
        0x6ea1_d820,
        0x6ee1_d820,
    ] {
        let fragment = lifter.lift(&word.to_le_bytes(), 0x1000).unwrap();
        assert!(!fragment
            .nodes()
            .iter()
            .any(|n| n.kind == abi::NODE_FP_BINOP || n.kind == abi::NODE_FP_FMA));
        let precision: Vec<_> = fragment
            .nodes()
            .iter()
            .filter(|n| {
                n.kind == abi::NODE_INTRINSIC
                    && unsafe { text(n.op_name) }
                        .contains("aarch64.fp.estimate.increased_precision")
            })
            .collect();
        assert_eq!(precision.len(), usize::from(word & (1 << 22) == 0));
        for n in precision {
            assert_eq!(n.input_count, 1);
            assert_eq!(n.output_count, 1);
            assert_eq!(n.bits, 1);
        }
    }
}

#[test]
fn arm64_reciprocal_status_boundaries_expose_trace_and_guarded_sticky_write() {
    let lifter = Lifter::new(abi::ARCH_AARCH64, 0);
    for word in [
        0x5ea1f820u32,
        0x5ee1f820,
        0x5ea1d820,
        0x5ee1d820,
        0x0ea1d820,
        0x4ea1d820,
        0x4ee1d820,
        0x7ea1d820,
        0x7ee1d820,
        0x2ea1d820,
        0x6ea1d820,
        0x6ee1d820,
        0x5e22fc20,
        0x5e62fc20,
        0x0e22fc20,
        0x4e22fc20,
        0x4e62fc20,
        0x5ea2fc20,
        0x5ee2fc20,
        0x0ea2fc20,
        0x4ea2fc20,
        0x4ee2fc20,
    ] {
        let fragment = lifter.lift(&word.to_le_bytes(), 0x1000).unwrap();
        let boundary = fragment
            .nodes()
            .iter()
            .position(|n| {
                n.kind == abi::NODE_INTRINSIC && unsafe { text(n.op_name) }.ends_with(".effects")
            })
            .unwrap();
        let marker = &fragment.nodes()[boundary];
        let refinement = matches!(
            unsafe { text(marker.op_name) }.as_str(),
            "aarch64.frecps.effects" | "aarch64.frsqrts.effects"
        );
        assert_eq!(marker.input_count, if refinement { 3 } else { 2 });
        assert_eq!(marker.output_count, 0);
        let mut count = 0usize;
        let widths = unsafe { archsem_fragment_value_bits(fragment.0, &mut count) };
        let widths = unsafe { std::slice::from_raw_parts(widths, count) };
        let inputs =
            unsafe { std::slice::from_raw_parts(marker.inputs, marker.input_count as usize) };
        let lanes = if word & (1 << 28) != 0 {
            1
        } else if word & (1 << 30) == 0 {
            2
        } else if word & (1 << 22) == 0 {
            4
        } else {
            2
        };
        assert_eq!(widths[*inputs.last().unwrap() as usize], 32 * lanes);

        assert!(unsafe { text(marker.detail) }.contains("revision: 1"));
        let write = fragment
            .nodes()
            .iter()
            .position(|n| n.kind == abi::NODE_WRITE_REG_COND && n.reg.cid == 513)
            .unwrap();
        assert!(write > boundary);
        assert_eq!(fragment.nodes()[write].bits, 32);
    }
}

#[test]
fn aarch64_scalar_writes_support_optimization_and_full_z_bit_effects() {
    let raw = Lifter::new(abi::ARCH_AARCH64, 0);
    let optimized = Lifter::new(abi::ARCH_AARCH64, abi::LIFTER_OPTIMIZE);
    for word in [
        0x1e6e_9008_u32, // FMOV D8, #1.25
        0x1e60_2900,     // FADD D0, D8, D0
        0x1e43_f500,     // UCVTF D0, W8, #3
    ] {
        let bytes = word.to_le_bytes();
        let fragment = raw.lift(&bytes, 0x1000).unwrap();
        assert!(fragment.value_bits().contains(&2048));
        optimized.lift(&bytes, 0x1000).unwrap();

        let mut analysis = ptr::null_mut();
        let status =
            unsafe { archsem_fragment_bit_analysis(fragment.0, &mut analysis, ptr::null_mut()) };
        assert_eq!(status, abi::STATUS_OK, "{word:08x}");
        unsafe { archsem_bit_analysis_free(analysis) };

        let mut effects = ptr::null_mut();
        let status = unsafe {
            archsem_fragment_bit_effects(fragment.0, ptr::null(), &mut effects, ptr::null_mut())
        };
        assert_eq!(status, abi::STATUS_OK, "{word:08x}");
        let mut count = 0;
        let writes = unsafe { archsem_bit_effects_writes(effects, &mut count) };
        assert!(count > 0);
        let writes = unsafe { std::slice::from_raw_parts(writes, count) };
        assert!(writes
            .iter()
            .any(|w| w.reg.bits == 2048 && w.limb_count == 32));
        // The guest may preserve lanes above its current vector length.
        // That makes the old register's top limb a real input to the write.
        let reads = unsafe { archsem_bit_effects_reads(effects, &mut count) };
        assert!(count > 0);
        let reads = unsafe { std::slice::from_raw_parts(reads, count) };
        let parent = reads.iter().find(|r| r.reg.bits == 2048).unwrap();
        assert_eq!(parent.limb_count, 32);
        assert_eq!(unsafe { *parent.demanded.add(31) }, u64::MAX);
        unsafe { archsem_bit_effects_free(effects) };
    }
}

#[test]
fn bit_facts_expose_zeroing_idioms_narrowed_demand_and_repeats() {
    let lifter = Lifter::new(abi::ARCH_X86_64, 0);

    // xor eax, eax: no demanded reads, RAX = 0, ZF/PF = 1, CF/SF/OF = 0, AF choice-dependent.
    let xor = lifter.lift(&[0x31, 0xc0], 0x1000).unwrap();
    let mut effects = ptr::null_mut();
    let mut err = ptr::null_mut();
    let status =
        unsafe { archsem_fragment_bit_effects(xor.0, ptr::null(), &mut effects, &mut err) };
    assert_eq!(status, abi::STATUS_OK);
    assert!(err.is_null());
    let mut read_count = 0usize;
    let reads = unsafe { archsem_bit_effects_reads(effects, &mut read_count) };
    let reads = if read_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(reads, read_count) }
    };
    assert!(reads.iter().all(|r| r.demanded_bit_count == 0));

    let mut write_count = 0usize;
    let writes = unsafe { archsem_bit_effects_writes(effects, &mut write_count) };
    let writes = unsafe { std::slice::from_raw_parts(writes, write_count) };
    let rax_write = writes
        .iter()
        .find(|w| unsafe { text(w.reg.name) } == "rax")
        .unwrap();
    assert_eq!(rax_write.may_be_invalid, 0);
    assert_eq!(rax_write.limb_count, 1);
    assert_eq!(unsafe { *rax_write.known_zero }, u64::MAX);
    assert_eq!(unsafe { *rax_write.known_one }, 0);
    assert_eq!(rax_write.has_unsigned_range, 1);
    assert_eq!(unsafe { *rax_write.range_min }, 0);
    assert_eq!(unsafe { *rax_write.range_max }, 0);
    let af_write = writes
        .iter()
        .find(|w| unsafe { text(w.reg.name) } == "af")
        .unwrap();
    assert_eq!(af_write.choice_dependent, 1);
    unsafe { archsem_bit_effects_free(effects) };

    // Reusable analysis on `add rax, rbx`: drop flags and narrow RAX to low 8 bits.
    let add = lifter.lift(&[0x48, 0x01, 0xd8], 0x1000).unwrap();
    let mut analysis = ptr::null_mut();
    let status = unsafe { archsem_fragment_bit_analysis(add.0, &mut analysis, &mut err) };
    assert_eq!(status, abi::STATUS_OK);
    let rax_name = std::ffi::CString::new("rax").unwrap();
    let mask = [0xffu64];
    let mut reg_entry = abi::RegisterDemand {
        reg: abi::Register::NONE,
        limbs: mask.as_ptr(),
        limb_count: 1,
        reserved: 0,
    };
    reg_entry.reg.name = rax_name.as_ptr();
    let demand = abi::BitDemand {
        struct_size: std::mem::size_of::<abi::BitDemand>() as u32,
        flags: abi::BIT_DEMAND_DROP_FLAGS,
        registers: &reg_entry,
        register_count: 1,
    };
    let mut narrowed = ptr::null_mut();
    let status =
        unsafe { archsem_bit_analysis_effects(analysis, &demand, &mut narrowed, &mut err) };
    assert_eq!(status, abi::STATUS_OK);
    let mut rcount = 0usize;
    let rptr = unsafe { archsem_bit_effects_reads(narrowed, &mut rcount) };
    let rslice = unsafe { std::slice::from_raw_parts(rptr, rcount) };
    for name in ["rax", "rbx"] {
        let entry = rslice
            .iter()
            .find(|r| unsafe { text(r.reg.name) } == name)
            .unwrap();
        assert_eq!(entry.demanded_bit_count, 8);
        assert_eq!(unsafe { *entry.demanded }, 0xff);
    }
    unsafe {
        archsem_bit_effects_free(narrowed);
        archsem_bit_analysis_free(analysis);
    }

    // REP instruction via single-call lifter repeat analysis and via standalone fragment refusal.
    let rep_bytes = [0xf3u8, 0xa4]; // rep movsb
    let rep_frag = lifter.lift(&rep_bytes, 0x2000).unwrap();
    let mut rejected = ptr::null_mut();
    let status = unsafe { archsem_fragment_bit_analysis(rep_frag.0, &mut rejected, &mut err) };
    assert_eq!(status, abi::STATUS_UNSUPPORTED);
    assert!(rejected.is_null());
    unsafe { archsem_error_free(err) };

    let mut rep_analysis = ptr::null_mut();
    let status = unsafe {
        archsem_lifter_repeat_bit_analysis(
            lifter.0,
            rep_bytes.as_ptr(),
            rep_bytes.len(),
            0x2000,
            &mut rep_analysis,
            &mut err,
        )
    };
    assert_eq!(status, abi::STATUS_OK);
    let mut rep_effects = ptr::null_mut();
    let status = unsafe {
        archsem_bit_analysis_effects(rep_analysis, ptr::null(), &mut rep_effects, &mut err)
    };
    assert_eq!(status, abi::STATUS_OK);
    let mut rep_rcount = 0usize;
    let rep_rptr = unsafe { archsem_bit_effects_reads(rep_effects, &mut rep_rcount) };
    assert!(rep_rcount > 0 && !rep_rptr.is_null());
    let mut rep_wcount = 0usize;
    let rep_wptr = unsafe { archsem_bit_effects_writes(rep_effects, &mut rep_wcount) };
    let rep_writes = unsafe { std::slice::from_raw_parts(rep_wptr, rep_wcount) };
    assert!(rep_writes.iter().any(|w| w.conditional != 0));
    unsafe {
        archsem_bit_effects_free(rep_effects);
        archsem_bit_analysis_free(rep_analysis);
    }
}
