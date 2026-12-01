//! CFG canonicalization: jump threading and block coalescing.

use std::collections::BTreeSet;
use std::ffi::CString;
use std::ptr;

use archsem::abi;
use archsem::*;

struct Function(*mut FunctionView);

impl Drop for Function {
    fn drop(&mut self) {
        unsafe { archsem_function_free(self.0) }
    }
}

impl Function {
    fn blocks(&self) -> &[abi::Block] {
        let mut count = 0;
        let blocks = unsafe { archsem_function_blocks(self.0, &mut count) };
        unsafe { std::slice::from_raw_parts(blocks, count) }
    }

    fn ids(&self) -> BTreeSet<u32> {
        self.blocks().iter().map(|block| block.id).collect()
    }

    fn fragments(&self) -> usize {
        self.blocks()
            .iter()
            .map(|block| block.fragment_count as usize)
            .sum()
    }

    fn entry(&self) -> u32 {
        unsafe { archsem_function_entry_block(self.0) }
    }

    /// Run the function from its entry with zeroed state; RAX at the return.
    fn run(&self, rdi: u64) -> u64 {
        let mut machine = ptr::null_mut();
        assert_eq!(
            unsafe {
                archsem_machine_new_for_function(
                    self.0,
                    abi::MACHINE_ZERO_REGISTERS | abi::MACHINE_ZERO_MEMORY,
                    &mut machine,
                    ptr::null_mut(),
                )
            },
            abi::STATUS_OK
        );
        let rdi_name = CString::new("rdi").unwrap();
        unsafe {
            archsem_machine_set_register(machine, rdi_name.as_ptr(), &rdi, 1, ptr::null_mut())
        };
        let mut result = std::mem::MaybeUninit::<abi::ExecutionResult>::zeroed();
        let status = unsafe {
            archsem_machine_run_function(
                machine,
                self.0,
                abi::ENTRY_BLOCK,
                0,
                result.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        assert_eq!(status, abi::STATUS_OK);
        assert_eq!(unsafe { result.assume_init() }.exit, abi::EXIT_RETURN);
        let rax = CString::new("rax").unwrap();
        let mut value = 0u64;
        unsafe {
            archsem_machine_get_register(
                machine,
                rax.as_ptr(),
                &mut value,
                1,
                ptr::null_mut(),
                ptr::null_mut(),
            );
            archsem_machine_free(machine);
        }
        value
    }

    fn optimize(&self, options: &abi::OptimizeOptions) -> Function {
        let mut out = ptr::null_mut();
        let status =
            unsafe { archsem_function_optimize(self.0, options, &mut out, ptr::null_mut()) };
        assert_eq!(status, abi::STATUS_OK);
        Function(out)
    }
}

fn lift(arch: u32, lifter_flags: u32, image: &[u8], function_flags: u32) -> Function {
    let mut lifter = ptr::null_mut();
    assert_eq!(
        unsafe { archsem_lifter_new(arch, lifter_flags, &mut lifter, ptr::null_mut()) },
        abi::STATUS_OK
    );
    let mut out = ptr::null_mut();
    let status = unsafe {
        archsem_lift_function(
            lifter,
            image.as_ptr(),
            image.len(),
            0x1000,
            0x1000,
            function_flags,
            &mut out,
            ptr::null_mut(),
        )
    };
    unsafe { archsem_lifter_free(lifter) };
    assert_eq!(status, abi::STATUS_OK);
    Function(out)
}

/// mov eax, 1 ; add eax, 2 ; cmp edi, 3 ; jne L ; add eax, 4 ; L: add rax, rax ; ret
const DIAMOND: [u8; 20] = [
    0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
    0x83, 0xc0, 0x02, // add eax, 2
    0x83, 0xff, 0x03, // cmp edi, 3
    0x75, 0x03, // jne 0x1010
    0x83, 0xc0, 0x04, // add eax, 4
    0x48, 0x01, 0xc0, // add rax, rax
    0xc3, // ret
];

fn no_passes(flags: u32) -> abi::OptimizeOptions {
    abi::OptimizeOptions {
        struct_size: std::mem::size_of::<abi::OptimizeOptions>() as u32,
        flags,
        disabled_fragment_passes: abi::FRAGMENT_PASSES_ALL,
        disabled_function_passes: abi::FUNCTION_PASSES_ALL,
        max_iterations: 0,
        exit_liveness: abi::EXIT_LIVENESS_ALL_WRITTEN,
        live_registers: ptr::null(),
        live_register_count: 0,
        exit_roots: ptr::null(),
        exit_root_count: 0,
        call_summary: ptr::null(),
    }
}

#[test]
fn coalescing_merges_straight_line_blocks() {
    let raw = lift(abi::ARCH_X86_64, 0, &DIAMOND, 0);
    // One block per instruction.
    assert_eq!(raw.blocks().len(), 7);
    assert_eq!(raw.fragments(), 7);

    let merged = lift(
        abi::ARCH_X86_64,
        0,
        &DIAMOND,
        abi::FUNCTION_CANONICALIZE_CFG,
    );
    // cmp..jne ; add eax, 4 ; add rax, rax..ret (two predecessors)
    assert_eq!(merged.blocks().len(), 3);
    assert_eq!(merged.fragments(), 7);
    let mut shapes: Vec<_> = merged
        .blocks()
        .iter()
        .map(|block| (block.start_address, block.fragment_count))
        .collect();
    shapes.sort_unstable();
    assert_eq!(shapes, [(0x1000, 4), (0x100d, 1), (0x1010, 2)]);
    // Surviving blocks keep their ids; the entry is unchanged.
    assert!(merged.ids().is_subset(&raw.ids()));
    assert_eq!(merged.entry(), raw.entry());
    let id_at = |function: &Function, start| {
        function
            .blocks()
            .iter()
            .find(|block| block.start_address == start)
            .map(|block| block.id)
    };
    for start in [0x1000, 0x100d, 0x1010] {
        assert_eq!(id_at(&merged, start), id_at(&raw, start));
    }
    // The branch condition now names a fragment of the merged block.
    let entry = merged.entry();
    let branch = &merged
        .blocks()
        .iter()
        .find(|block| block.id == entry)
        .unwrap()
        .terminator;
    assert_eq!(branch.kind, abi::TERM_BRANCH);
    assert_eq!(branch.condition.fragment, 3);

    // The same, after the fact, and with the same meaning.
    let after = raw.optimize(&no_passes(abi::OPTIMIZE_CANONICALIZE_CFG));
    assert_eq!(after.ids(), merged.ids());
    for rdi in [3, 7] {
        assert_eq!(raw.run(rdi), merged.run(rdi), "rdi = {rdi}");
    }
    assert_eq!(raw.run(3), 14);
    assert_eq!(raw.run(7), 6);
}

#[test]
fn canonicalization_follows_optimization() {
    let optimized = lift(
        abi::ARCH_X86_64,
        abi::LIFTER_OPTIMIZE,
        &DIAMOND,
        abi::FUNCTION_CANONICALIZE_CFG,
    );
    assert!(optimized.blocks().len() <= 3);
    assert_eq!(optimized.run(3), 14);
    assert_eq!(optimized.run(9), 6);
}

#[test]
fn an_open_world_cfg_is_left_alone() {
    // mov rax, rdi ; add rax, 8 ; jmp rax: any block may be re-entered.
    let image = [0x48, 0x89, 0xf8, 0x48, 0x83, 0xc0, 0x08, 0xff, 0xe0];
    let raw = lift(abi::ARCH_X86_64, 0, &image, 0);
    let merged = lift(abi::ARCH_X86_64, 0, &image, abi::FUNCTION_CANONICALIZE_CFG);
    assert_eq!(merged.ids(), raw.ids());
}

#[test]
fn frontends_accept_the_flag() {
    // PUSH1 1 ; PUSH1 2 ; ADD ; STOP
    let code = [0x60, 0x01, 0x60, 0x02, 0x01, 0x00];
    let lift_evm = |flags| {
        let mut out = ptr::null_mut();
        let status = unsafe {
            archsem_lift_evm(
                code.as_ptr(),
                code.len(),
                abi::EVM_FORK_OSAKA,
                flags,
                &mut out,
                ptr::null_mut(),
            )
        };
        assert_eq!(status, abi::STATUS_OK);
        Function(out)
    };
    let raw = lift_evm(0);
    let merged = lift_evm(abi::FUNCTION_CANONICALIZE_CFG);
    assert!(merged.blocks().len() <= raw.blocks().len());
    assert_eq!(merged.fragments(), raw.fragments());
}
