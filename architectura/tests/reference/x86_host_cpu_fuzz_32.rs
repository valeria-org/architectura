//! Host-CPU differential of archsem's 32-bit (`PROT32`) x86 semantics.
//!
//! Every iced `Code` valid in 32-bit mode is encoded with bitness 32 and
//! executed twice: through `archsem-ref` (decode, `lift_with_limits` in a
//! `PROT32` lift context, concrete reference execution) and on the executing
//! CPU in 32-bit compatibility mode. A mismatch is a semantic bug. Encodings
//! the CPU rejects (`#UD`) or that archsem refuses (lift error) are skips,
//! not failures, and are counted per category.
//!
//! Compatibility-mode entry: the guest code page, data arena and stack live
//! below 4 GiB (`MAP_32BIT`). The harness raises `SIGUSR1`; its handler (on a
//! `sigaltstack`, because frames cannot go on the small guest stack) rewrites
//! the interrupted `ucontext` to `CS=0x23`/`SS=0x2b` with the guest GPRs,
//! EFLAGS, XMM/YMM and MXCSR, so `rt_sigreturn` lands in 32-bit code. DS/ES
//! are loaded with `0x2b` from 64-bit code beforehand (sigreturn does not
//! restore them and a null DS faults in compatibility mode) and restored
//! afterwards. The page is filled with `INT3`, so the fallthrough and every
//! in-page branch target trap; the fault handler snapshots the 32-bit state
//! from the `ucontext` and `siglongjmp`s back. Transfers to addresses outside
//! the page (16-bit truncated branch targets) end in an instruction-fetch
//! fault whose RIP is the exit EIP.
//!
//! Memory is a 4 KiB arena: archsem sees the same bytes, and an access outside
//! it is a modelled `#PF` whose address is compared against the host
//! `si_addr` (this is how 16-bit address-size forms, whose linear addresses
//! are always below `vm.mmap_min_addr`, are compared). Access order within
//! one instruction is not architectural, so the host address must fall inside
//! the hull of every unmapped byte archsem touched (for MASKMOV* anywhere in
//! the destination: faults on zero-mask bytes are implementation-specific).
//!
//! MXCSR exception-status bits are compared only when archsem did not consult
//! the host IEEE oracle (which reports no status); control bits are always
//! compared.
//!
//! x87 state (FCW, FSW incl. TOP, abridged tags, physical ST0-7, FOP, FIP,
//! FDP) is seeded through the signal frame and compared. FSW C0/C2/C3 are
//! compared only for instructions that define them (environment/state
//! save-restore and the compare/examine family); the SDM leaves them
//! undefined for the other x87 instructions.
//!
//! Alignment: explicit memory operands are placed at 32-byte-aligned
//! addresses (`[ESI]` = arena+0x200, `[EDI+0x20]` = arena+0x2a0) and, for
//! vector-width (>= 16-byte) memory forms, also at `[EDI+0x28]` / `[EDI+0x30]`
//! (8 and 16 bytes off natural alignment, categories `mem-misaligned8` /
//! `mem-misaligned16`). archsem raises the architectural alignment `#GP` of
//! legacy-SSE `m128` forms and explicitly aligned moves (MOVAPS/VMOVAPS ymm,
//! MOVNT*, ...), which the host delivers as SIGSEGV, and leaves the unaligned
//! forms to complete, so both directions are compared.
//!
//! Segmentation: `ldt_segmentation_matches_the_host_cpu_in_compatibility_mode`
//! installs LDT data segments with `modify_ldt(2)` (non-zero bases, small
//! byte/page-granular limits, expand-up writable/read-only, expand-down with
//! B set and clear, null selectors), loads them into DS/ES/GS from 64-bit
//! code and into SS through the entry `sigreturn`, and compares data, stack
//! and string memory forms against archsem under the architectural
//! segmentation model seeded with the caches the CPU loaded (descriptors read
//! back with `modify_ldt(0)` and cross-checked with `LAR`/`LSL`). Faults are
//! matched by exception vector (`#GP(0)`, `#SS(0)`, `#PF` address) and, for
//! segment faults, by an unchanged register and memory state.
//!
//! `ARCHSEM_PROT32_MISMATCH_OUT=<path>` writes the complete mismatch
//! inventory and category counts to `<path>`.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

#[path = "support/host_profile.rs"]
mod host_profile;
#[path = "support/host_vector.rs"]
mod host_vector;

use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{LazyLock, Mutex};

use architectura::reference::{
    ArchitecturallyVisibleState, BitVector, ChoiceEnvironment, ConcreteControl,
    ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    MemoryAccessKind, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion,
    ReferenceCompletionError, ReferenceEmitter, ReferenceEmitterConfig, ReferenceValue,
    ReferenceVisibilityBoundary, RegisterDelta, RegisterEnvironment,
};
use architectura::x86::decode::sem_index;
use architectura::x86::{profile_of, regmap, PROT32, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, run_repeat_program_with_limits, AddrSpace, AlignmentUnit, BinaryMode, ChoiceContext,
    ChoiceSpec, ControlDestination, ControlGuard, ControlTarget, ControlTransferInner,
    ControlTransferKind, DecodeContext, DecodeFeature, Decoder as ArchDecoder, EnabledFeatures,
    FaultClass, FaultKind, FaultTrigger, FpCmp, FpOp, FpUnOp, InsnView, LiftCtx,
    MemoryAccessRequest, MemoryAlignment, NoDecodeState, NoState, OpaqueExpansion, RegisterDesc,
    RegisterId, RegisterRole, RegisterWritePolicy, RepeatProgramPart, ResourceLimits,
    SegmentationModel,
};
use iced_x86::{
    Code, CpuidFeature, Decoder, Encoder, EncodingKind, FlowControl, Instruction, MemoryOperand,
    Mnemonic, OpCodeOperandKind, OpKind, Register, RflagsBits,
};

const MXCSR_MASKED: u32 = 0x1F80;
const MXCSR_STATUS: u32 = 0x3F;
const EFLAGS_FIXED: u32 = 0x202;
const EFLAGS_CF: u32 = 1 << 0;
const EFLAGS_PF: u32 = 1 << 2;
const EFLAGS_AF: u32 = 1 << 4;
const EFLAGS_ZF: u32 = 1 << 6;
const EFLAGS_SF: u32 = 1 << 7;
const EFLAGS_DF: u32 = 1 << 10;
const EFLAGS_OF: u32 = 1 << 11;
const STATUS_MASK: u32 =
    EFLAGS_CF | EFLAGS_PF | EFLAGS_AF | EFLAGS_ZF | EFLAGS_SF | EFLAGS_OF | EFLAGS_DF;

const USER_CS32: u16 = 0x23;
const USER_DS: u16 = 0x2b;

const CODE_LEN: usize = 4096;
const ARENA_LEN: usize = 4096;
const WINDOW_OFF: u32 = 0x180;
const WINDOW_LEN: usize = 0x480;
const ESI_OFF: u32 = 0x200;
const EDI_OFF: u32 = 0x280;
/// Displacement of the `[EDI+disp8]` form; keeps the operand 32-byte aligned.
const EDI_DISP: u32 = 0x20;
const EBP_OFF: u32 = 0x3A0;
const STACK_TOP_OFF: u32 = 0x3E0;
const BRANCH_TARGET_OFF: u32 = 0x20;
const BOUND_LOW: u32 = 0x100;
const BOUND_HIGH: u32 = 0x200;
/// Inaccessible bytes on each side of the arena; covers the farthest ENTER
/// frame (`0xFFFF` bytes below the stack top).
const GUARD_LEN: usize = 0x11000;
/// Seed x87 state: default control word, TOP=4 with physical 4..7 holding
/// finite values (logical ST0..ST3), recognisable last-instruction pointers.
const X87_SEED_FCW: u16 = 0x037F;
const X87_SEED_TOP: u16 = 4;
const X87_SEED_ABRIDGED: u8 = 0xF0;
const X87_SEED_FOP: u16 = 0x01D9;
const X87_SEED_FIP: u64 = 0x0804_1234;
const X87_SEED_FDP: u64 = 0x0806_5678;
/// x87/SSE images placed in memory for FLDENV/FRSTOR/FXRSTOR.
const X87_IMAGE_FCW: u32 = 0x027F;
const X87_IMAGE_FSW: u32 = 0x5900;
const X87_IMAGE_FTW: u32 = 0x0FFF;
const X87_IMAGE_ABRIDGED: u8 = 0xC0;
const MXCSR_IMAGE: u32 = 0x7F80;

const EAX: usize = 0;
const ECX: usize = 1;
const EBX: usize = 3;
const ESP: usize = 4;
const EBP: usize = 5;
const ESI: usize = 6;
const EDI: usize = 7;

const SEG_ES: usize = 0;
const SEG_CS: usize = 1;
const SEG_SS: usize = 2;
const SEG_DS: usize = 3;
const SEG_FS: usize = 4;
const SEG_GS: usize = 5;
const SEG_NAMES: [&str; 6] = ["es", "cs", "ss", "ds", "fs", "gs"];
const GPR_NAMES: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];

const GPR32_SLOTS: [Register; 4] = [Register::EAX, Register::EBX, Register::ECX, Register::EDX];
const GPR16_SLOTS: [Register; 4] = [Register::AX, Register::BX, Register::CX, Register::DX];
const GPR8_SLOTS: [Register; 4] = [Register::AL, Register::BL, Register::CL, Register::DL];
const GPR8H_SLOTS: [Register; 4] = [Register::AH, Register::BH, Register::CH, Register::DH];
const MM_SLOTS: [Register; 4] = [Register::MM0, Register::MM1, Register::MM2, Register::MM3];
const XMM_SLOTS: [Register; 4] = [
    Register::XMM0,
    Register::XMM1,
    Register::XMM2,
    Register::XMM3,
];
const YMM_SLOTS: [Register; 4] = [
    Register::YMM0,
    Register::YMM1,
    Register::YMM2,
    Register::YMM3,
];

/// x87 FPU state as seen through FXSAVE (physical register order).
#[derive(Clone, Copy, PartialEq, Eq)]
struct X87 {
    fcw: u16,
    /// Includes TOP in bits 11..13.
    fsw: u16,
    /// FXSAVE abridged tag: bit p set when physical register p is non-empty.
    ftw: u8,
    fop: u16,
    fip: u64,
    fdp: u64,
    st: [[u8; 10]; 8],
}

impl X87 {
    /// Processor state after FNINIT (and the XSAVE init configuration).
    const INIT: Self = Self {
        fcw: 0x037F,
        fsw: 0,
        ftw: 0,
        fop: 0,
        fip: 0,
        fdp: 0,
        st: [[0; 10]; 8],
    };

    fn signal_image(mut self) -> Self {
        if host_profile::FX.xsave_zero_idle_pointers && self.fsw & 0x80 == 0 {
            self.fop = 0;
            self.fip = 0;
            self.fdp = 0;
        }
        self
    }

    fn top(&self) -> usize {
        usize::from((self.fsw >> 11) & 7)
    }
}

/// Architectural 32-bit state visible to the differential.
#[derive(Clone, Copy, PartialEq, Eq)]
struct State {
    gpr: [u32; 8],
    eflags: u32,
    mxcsr: u32,
    ymm: [[u8; 32]; 8],
    seg: [u16; 6],
    x87: X87,
    /// Exit EIP (only meaningful in results).
    eip: u32,
}

impl State {
    const ZERO: Self = Self {
        gpr: [0; 8],
        eflags: EFLAGS_FIXED,
        mxcsr: MXCSR_MASKED,
        ymm: [[0; 32]; 8],
        seg: [0; 6],
        x87: X87::INIT,
        eip: 0,
    };

    fn summary(&self) -> String {
        let mut out = String::new();
        for (index, name) in GPR_NAMES.iter().enumerate() {
            out.push_str(&format!("{name}={:08x} ", self.gpr[index]));
        }
        out.push_str(&format!("efl={:03x}", self.eflags & STATUS_MASK));
        out
    }
}

// ---------------------------------------------------------------------------
// Memory below 4 GiB: guest code page and data/stack arena.

fn map_low(len: usize, prot: i32) -> usize {
    let mapped = unsafe {
        libc::mmap(
            ptr::null_mut(),
            len,
            prot,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_32BIT,
            -1,
            0,
        )
    };
    assert!(mapped != libc::MAP_FAILED, "MAP_32BIT mapping failed");
    let addr = mapped as usize;
    assert!(addr as u64 + len as u64 <= u64::from(u32::MAX));
    addr
}

fn code_ptr() -> *mut u8 {
    static CODE: LazyLock<usize> = LazyLock::new(|| {
        map_low(
            CODE_LEN,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        )
    });
    *CODE as *mut u8
}

fn code_addr() -> u32 {
    code_ptr() as u32
}

fn branch_target() -> u32 {
    code_addr() + BRANCH_TARGET_OFF
}

/// The data arena, bracketed by inaccessible guard pages so that an access
/// just outside it faults on the host exactly as the reference model reports
/// (ENTER frames, in particular, may place the final stack top below it).
fn arena_ptr() -> *mut u8 {
    static ARENA: LazyLock<usize> = LazyLock::new(|| {
        let base = map_low(ARENA_LEN + 2 * GUARD_LEN, libc::PROT_NONE);
        let arena = base + GUARD_LEN;
        let rc = unsafe {
            libc::mprotect(
                arena as *mut libc::c_void,
                ARENA_LEN,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        assert_eq!(rc, 0, "arena mprotect failed");
        arena
    });
    *ARENA as *mut u8
}

fn arena_addr() -> u32 {
    arena_ptr() as u32
}

/// Linear base of the guard page currently mapped read-only (0: none).
static READ_ONLY_PAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The guard page currently mapped read-only, if any.
fn read_only_page() -> Option<std::ops::Range<u64>> {
    match READ_ONLY_PAGE.load(std::sync::atomic::Ordering::SeqCst) {
        0 => None,
        base => Some(base..base + 0x1000),
    }
}

/// Map the guard page at `base` read-only (or, with `None`, restore the
/// previous one to inaccessible).
fn set_read_only_page(base: Option<u64>) {
    use std::sync::atomic::Ordering::SeqCst;
    let (page, prot) = match base {
        Some(base) => (base, libc::PROT_READ),
        None => (READ_ONLY_PAGE.load(SeqCst), libc::PROT_NONE),
    };
    if page != 0 {
        let rc = unsafe { libc::mprotect(page as *mut libc::c_void, 0x1000, prot) };
        assert_eq!(rc, 0, "read-only page mprotect failed");
    }
    READ_ONLY_PAGE.store(base.unwrap_or(0), SeqCst);
}

fn fill_arena_pattern() {
    let ptr = arena_ptr();
    unsafe {
        for index in 0..ARENA_LEN {
            *ptr.add(index) = 0xA5 ^ index as u8;
        }
    }
}

fn write_arena(offset: u32, bytes: &[u8]) {
    assert!(offset as usize + bytes.len() <= ARENA_LEN);
    unsafe {
        ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            arena_ptr().add(offset as usize),
            bytes.len(),
        );
    }
}

fn arena_bytes() -> Vec<u8> {
    let mut bytes = vec![0u8; ARENA_LEN];
    unsafe {
        ptr::copy_nonoverlapping(arena_ptr(), bytes.as_mut_ptr(), ARENA_LEN);
    }
    bytes
}

fn snapshot_window() -> [u8; WINDOW_LEN] {
    let mut out = [0u8; WINDOW_LEN];
    unsafe {
        ptr::copy_nonoverlapping(
            arena_ptr().add(WINDOW_OFF as usize),
            out.as_mut_ptr(),
            WINDOW_LEN,
        );
    }
    out
}

static DIFF_LOCK: Mutex<()> = Mutex::new(());

// ---------------------------------------------------------------------------
// Instruction classification.

fn denied_mnemonic(mnemonic: Mnemonic) -> bool {
    matches!(
        mnemonic,
        Mnemonic::Cpuid
            | Mnemonic::Rdtsc
            | Mnemonic::Rdtscp
            | Mnemonic::Rdpmc
            | Mnemonic::Rdrand
            | Mnemonic::Rdseed
            | Mnemonic::Rdpid
            | Mnemonic::Rdpru
            | Mnemonic::Rdpkru
            | Mnemonic::Wrpkru
            | Mnemonic::Syscall
            | Mnemonic::Sysret
            | Mnemonic::Sysenter
            | Mnemonic::Sysexit
            | Mnemonic::Hlt
            | Mnemonic::Cli
            | Mnemonic::Sti
            | Mnemonic::Clts
            | Mnemonic::Invd
            | Mnemonic::Wbinvd
            | Mnemonic::Wbnoinvd
            | Mnemonic::In
            | Mnemonic::Out
            | Mnemonic::Insb
            | Mnemonic::Insw
            | Mnemonic::Insd
            | Mnemonic::Outsb
            | Mnemonic::Outsw
            | Mnemonic::Outsd
            | Mnemonic::Int
            | Mnemonic::Int1
            | Mnemonic::Int3
            | Mnemonic::Into
            | Mnemonic::Iret
            | Mnemonic::Iretd
            | Mnemonic::Iretq
            | Mnemonic::Ud0
            | Mnemonic::Ud1
            | Mnemonic::Ud2
            | Mnemonic::Xgetbv
            | Mnemonic::Xsetbv
            | Mnemonic::Monitor
            | Mnemonic::Mwait
            | Mnemonic::Monitorx
            | Mnemonic::Mwaitx
            | Mnemonic::Umonitor
            | Mnemonic::Umwait
            | Mnemonic::Tpause
            | Mnemonic::Ptwrite
            | Mnemonic::Enqcmd
            | Mnemonic::Enqcmds
            | Mnemonic::Maskmovq
            | Mnemonic::Vzeroall
            | Mnemonic::Vzeroupper
            | Mnemonic::Ldmxcsr
            | Mnemonic::Stmxcsr
            | Mnemonic::Vldmxcsr
            | Mnemonic::Vstmxcsr
            | Mnemonic::Xsave
            | Mnemonic::Xrstor
            | Mnemonic::Xsaveopt
            | Mnemonic::Xsaves
            | Mnemonic::Xrstors
            | Mnemonic::Xsavec
            // Descriptor-table / environment-sensitive reads (UMIP emulation).
            | Mnemonic::Sgdt
            | Mnemonic::Sidt
            | Mnemonic::Sldt
            | Mnemonic::Str
            | Mnemonic::Smsw
            | Mnemonic::Lar
            | Mnemonic::Lsl
            | Mnemonic::Verr
            | Mnemonic::Verw
            // FS selector loads would break the host TLS (FS-based) used by the
            // handler; GS is unused by x86-64 Linux user space and is restored.
            | Mnemonic::Lfs
            | Mnemonic::Jmpe
            | Mnemonic::Xbegin
            | Mnemonic::Xabort
            | Mnemonic::Xend
            | Mnemonic::Xtest
            | Mnemonic::Encls
            | Mnemonic::Enclu
            | Mnemonic::Getsec
            | Mnemonic::Clui
            | Mnemonic::Stui
            | Mnemonic::Testui
            | Mnemonic::Senduipi
    )
}

fn denied_code(code: Code) -> bool {
    matches!(code, Code::Popw_FS | Code::Popd_FS)
}

fn op_kind_is_string_mem(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::MemorySegSI
            | OpKind::MemorySegESI
            | OpKind::MemorySegRSI
            | OpKind::MemorySegDI
            | OpKind::MemorySegEDI
            | OpKind::MemorySegRDI
            | OpKind::MemoryESDI
            | OpKind::MemoryESEDI
            | OpKind::MemoryESRDI
    )
}

fn operand_kind_is_string_mem(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::seg_rSI
            | OpCodeOperandKind::es_rDI
            | OpCodeOperandKind::seg_rDI
            | OpCodeOperandKind::seg_rBX_al
    )
}

fn operand_kind_is_rm(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::r8_or_mem
            | OpCodeOperandKind::r16_or_mem
            | OpCodeOperandKind::r32_or_mem
            | OpCodeOperandKind::r32_or_mem_mpx
            | OpCodeOperandKind::xmm_or_mem
            | OpCodeOperandKind::ymm_or_mem
            | OpCodeOperandKind::mm_or_mem
    )
}

fn operand_kind_is_unsupported(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::cr_reg
            | OpCodeOperandKind::dr_reg
            | OpCodeOperandKind::tr_reg
            | OpCodeOperandKind::seg_reg
            | OpCodeOperandKind::bnd_or_mem_mpx
            | OpCodeOperandKind::bnd_reg
            | OpCodeOperandKind::mem_mpx
            | OpCodeOperandKind::tmm_reg
            | OpCodeOperandKind::tmm_rm
            | OpCodeOperandKind::tmm_vvvv
            | OpCodeOperandKind::k_or_mem
            | OpCodeOperandKind::k_reg
            | OpCodeOperandKind::kp1_reg
            | OpCodeOperandKind::k_rm
            | OpCodeOperandKind::k_vvvv
            | OpCodeOperandKind::zmm_or_mem
            | OpCodeOperandKind::zmm_reg
            | OpCodeOperandKind::zmm_rm
            | OpCodeOperandKind::zmm_vvvv
            | OpCodeOperandKind::zmmp3_vvvv
            | OpCodeOperandKind::mem_offs
            | OpCodeOperandKind::mem_vsib32x
            | OpCodeOperandKind::mem_vsib64x
            | OpCodeOperandKind::mem_vsib32y
            | OpCodeOperandKind::mem_vsib64y
            | OpCodeOperandKind::mem_vsib32z
            | OpCodeOperandKind::mem_vsib64z
            | OpCodeOperandKind::mem_mib
            | OpCodeOperandKind::sibmem
            | OpCodeOperandKind::xbegin_2
            | OpCodeOperandKind::xbegin_4
            | OpCodeOperandKind::brdisp_2
            | OpCodeOperandKind::brdisp_4
            | OpCodeOperandKind::r64_or_mem
            | OpCodeOperandKind::r64_or_mem_mpx
            | OpCodeOperandKind::r64_reg
            | OpCodeOperandKind::r64_rm
            | OpCodeOperandKind::r64_opcode
            | OpCodeOperandKind::r64_vvvv
            | OpCodeOperandKind::rax
            | OpCodeOperandKind::imm64
            | OpCodeOperandKind::imm32sex64
            | OpCodeOperandKind::imm8sex64
            | OpCodeOperandKind::br64_1
            | OpCodeOperandKind::br64_4
            | OpCodeOperandKind::r16_reg_mem
            | OpCodeOperandKind::r32_reg_mem
            | OpCodeOperandKind::r64_reg_mem
    )
}

fn has_imm(code: Code) -> bool {
    code.op_code().op_kinds().iter().any(|kind| {
        matches!(
            kind,
            OpCodeOperandKind::imm8
                | OpCodeOperandKind::imm16
                | OpCodeOperandKind::imm32
                | OpCodeOperandKind::imm8sex16
                | OpCodeOperandKind::imm8sex32
                | OpCodeOperandKind::imm4_m2z
        )
    })
}

fn is_branch_flow(instr: &Instruction) -> bool {
    matches!(
        instr.flow_control(),
        FlowControl::ConditionalBranch
            | FlowControl::UnconditionalBranch
            | FlowControl::Call
            | FlowControl::Return
            | FlowControl::IndirectBranch
            | FlowControl::IndirectCall
    )
}

fn is_far_flow(instr: &Instruction) -> bool {
    matches!(
        instr.mnemonic(),
        Mnemonic::Retf | Mnemonic::Jmp | Mnemonic::Call
    ) && (instr.mnemonic() == Mnemonic::Retf
        || (0..instr.op_count())
            .any(|i| matches!(instr.op_kind(i), OpKind::FarBranch16 | OpKind::FarBranch32))
        || matches!(
            instr.code(),
            Code::Jmp_m1616 | Code::Jmp_m1632 | Code::Call_m1616 | Code::Call_m1632
        ))
}

fn has_rep(instr: &Instruction) -> bool {
    instr.has_rep_prefix() || instr.has_repe_prefix() || instr.has_repne_prefix()
}

fn uses_string_memory(instr: &Instruction) -> bool {
    (0..instr.op_count()).any(|i| op_kind_is_string_mem(instr.op_kind(i)))
}

fn uses_vector(instr: &Instruction) -> bool {
    (0..instr.op_count()).any(|i| {
        let reg = instr.op_register(i);
        reg.is_xmm() || reg.is_ymm()
    })
}

fn dest_size_bytes(instr: &Instruction) -> Option<usize> {
    if instr.op_count() == 0 || instr.op_kind(0) != OpKind::Register {
        return None;
    }
    match instr.op_register(0).size() {
        0 => None,
        bytes => Some(bytes),
    }
}

fn rflags_bits_to_eflags(bits: u32) -> u32 {
    let mut mask = 0;
    for (iced, eflags) in [
        (RflagsBits::CF, EFLAGS_CF),
        (RflagsBits::PF, EFLAGS_PF),
        (RflagsBits::AF, EFLAGS_AF),
        (RflagsBits::ZF, EFLAGS_ZF),
        (RflagsBits::SF, EFLAGS_SF),
        (RflagsBits::OF, EFLAGS_OF),
        (RflagsBits::DF, EFLAGS_DF),
    ] {
        if bits & iced != 0 {
            mask |= eflags;
        }
    }
    mask
}

fn status_flags_read(instr: &Instruction) -> u32 {
    rflags_bits_to_eflags(instr.rflags_read())
}

fn undefined_status_mask(instr: &Instruction) -> u32 {
    rflags_bits_to_eflags(instr.rflags_undefined())
}

fn fp_elem_bytes(instr: &Instruction) -> Option<usize> {
    let name = format!("{:?}", instr.mnemonic()).to_ascii_uppercase();
    if name.ends_with("PS") || name.ends_with("SS") {
        Some(4)
    } else if name.ends_with("PD") || name.ends_with("SD") {
        Some(8)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Catalog.

#[derive(Clone)]
struct Case {
    instr: Instruction,
    bytes: Vec<u8>,
    category: &'static str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MemForm {
    /// `[ESI]`
    Esi,
    /// `[EDI+0x20]`
    EdiDisp,
    /// `[SI]` (67 prefix, 16-bit addressing)
    Si16,
    /// `[EDI+0x28]`: 8 bytes past a 32-byte boundary.
    EdiMisaligned8,
    /// `[EDI+0x30]`: 16 bytes past a 32-byte boundary.
    EdiMisaligned16,
}

impl MemForm {
    fn operand(self) -> MemoryOperand {
        match self {
            Self::Esi => MemoryOperand::with_base(Register::ESI),
            Self::EdiDisp => MemoryOperand::with_base_displ(Register::EDI, i64::from(EDI_DISP)),
            Self::Si16 => MemoryOperand::with_base(Register::SI),
            Self::EdiMisaligned8 => {
                MemoryOperand::with_base_displ(Register::EDI, i64::from(EDI_DISP + 8))
            }
            Self::EdiMisaligned16 => {
                MemoryOperand::with_base_displ(Register::EDI, i64::from(EDI_DISP + 16))
            }
        }
    }

    fn category(self) -> &'static str {
        match self {
            Self::Esi => "mem",
            Self::EdiDisp => "mem-disp",
            Self::Si16 => "addr16",
            Self::EdiMisaligned8 => "mem-misaligned8",
            Self::EdiMisaligned16 => "mem-misaligned16",
        }
    }
}

/// Memory placements for one code: the aligned forms always, plus the two
/// misaligned placements when the operand is vector-width (>= 16 bytes).
fn mem_forms(code: Code) -> Vec<MemForm> {
    let mut forms = vec![MemForm::Esi, MemForm::EdiDisp, MemForm::Si16];
    if code.op_code().memory_size().size() >= 16 {
        forms.extend([MemForm::EdiMisaligned8, MemForm::EdiMisaligned16]);
    }
    forms
}

enum EncOp {
    Reg(Register),
    Imm(i32),
    Mem,
}

fn pick_operand(kind: OpCodeOperandKind, slot: usize, imm: i32, high8: bool) -> Option<EncOp> {
    let slot = slot % 4;
    Some(match kind {
        OpCodeOperandKind::r8_or_mem | OpCodeOperandKind::r8_reg | OpCodeOperandKind::r8_opcode => {
            EncOp::Reg(if high8 {
                GPR8H_SLOTS[slot]
            } else {
                GPR8_SLOTS[slot]
            })
        }
        OpCodeOperandKind::r16_or_mem
        | OpCodeOperandKind::r16_reg
        | OpCodeOperandKind::r16_rm
        | OpCodeOperandKind::r16_opcode => EncOp::Reg(GPR16_SLOTS[slot]),
        OpCodeOperandKind::r32_or_mem
        | OpCodeOperandKind::r32_or_mem_mpx
        | OpCodeOperandKind::r32_reg
        | OpCodeOperandKind::r32_rm
        | OpCodeOperandKind::r32_opcode
        | OpCodeOperandKind::r32_vvvv => EncOp::Reg(GPR32_SLOTS[slot]),
        OpCodeOperandKind::xmm_or_mem
        | OpCodeOperandKind::xmm_reg
        | OpCodeOperandKind::xmm_rm
        | OpCodeOperandKind::xmm_vvvv
        | OpCodeOperandKind::xmmp3_vvvv
        | OpCodeOperandKind::xmm_is4
        | OpCodeOperandKind::xmm_is5 => EncOp::Reg(XMM_SLOTS[slot]),
        OpCodeOperandKind::ymm_or_mem
        | OpCodeOperandKind::ymm_reg
        | OpCodeOperandKind::ymm_rm
        | OpCodeOperandKind::ymm_vvvv
        | OpCodeOperandKind::ymm_is4
        | OpCodeOperandKind::ymm_is5 => EncOp::Reg(YMM_SLOTS[slot]),
        OpCodeOperandKind::al => EncOp::Reg(Register::AL),
        OpCodeOperandKind::cl => EncOp::Reg(Register::CL),
        OpCodeOperandKind::ax => EncOp::Reg(Register::AX),
        OpCodeOperandKind::dx => EncOp::Reg(Register::DX),
        OpCodeOperandKind::eax => EncOp::Reg(Register::EAX),
        OpCodeOperandKind::es => EncOp::Reg(Register::ES),
        OpCodeOperandKind::cs => EncOp::Reg(Register::CS),
        OpCodeOperandKind::ss => EncOp::Reg(Register::SS),
        OpCodeOperandKind::ds => EncOp::Reg(Register::DS),
        OpCodeOperandKind::fs => EncOp::Reg(Register::FS),
        OpCodeOperandKind::gs => EncOp::Reg(Register::GS),
        OpCodeOperandKind::mem => EncOp::Mem,
        OpCodeOperandKind::mm_or_mem | OpCodeOperandKind::mm_reg | OpCodeOperandKind::mm_rm => {
            EncOp::Reg(MM_SLOTS[slot])
        }
        OpCodeOperandKind::st0 => EncOp::Reg(Register::ST0),
        OpCodeOperandKind::sti_opcode => EncOp::Reg(Register::ST1),
        OpCodeOperandKind::imm4_m2z
        | OpCodeOperandKind::imm8
        | OpCodeOperandKind::imm8sex16
        | OpCodeOperandKind::imm8sex32 => EncOp::Imm(imm as i8 as i32),
        OpCodeOperandKind::imm8_const_1 => EncOp::Imm(1),
        OpCodeOperandKind::imm16 => EncOp::Imm(imm as i16 as i32),
        OpCodeOperandKind::imm32 => EncOp::Imm(imm),
        _ => return None,
    })
}

fn assemble(code: Code, ops: &[EncOp], mem: MemoryOperand) -> Option<Instruction> {
    if ops.len() != code.op_code().op_count() as usize {
        return None;
    }
    let built = match ops {
        [] => Ok(Instruction::with(code)),
        [EncOp::Reg(a)] => Instruction::with1(code, *a),
        [EncOp::Imm(a)] => Instruction::with1(code, *a),
        [EncOp::Mem] => Instruction::with1(code, mem),
        [EncOp::Imm(a), EncOp::Imm(b)] => Instruction::with2(code, *a, *b),
        [EncOp::Reg(a), EncOp::Reg(b)] => Instruction::with2(code, *a, *b),
        [EncOp::Reg(a), EncOp::Imm(b)] => Instruction::with2(code, *a, *b),
        [EncOp::Reg(a), EncOp::Mem] => Instruction::with2(code, *a, mem),
        [EncOp::Mem, EncOp::Reg(a)] => Instruction::with2(code, mem, *a),
        [EncOp::Mem, EncOp::Imm(a)] => Instruction::with2(code, mem, *a),
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Reg(c)] => Instruction::with3(code, *a, *b, *c),
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Imm(c)] => Instruction::with3(code, *a, *b, *c),
        [EncOp::Reg(a), EncOp::Mem, EncOp::Imm(c)] => Instruction::with3(code, *a, mem, *c),
        [EncOp::Mem, EncOp::Reg(b), EncOp::Imm(c)] => Instruction::with3(code, mem, *b, *c),
        [EncOp::Mem, EncOp::Reg(b), EncOp::Reg(c)] => Instruction::with3(code, mem, *b, *c),
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Mem] => Instruction::with3(code, *a, *b, mem),
        [EncOp::Reg(a), EncOp::Mem, EncOp::Reg(c)] => Instruction::with3(code, *a, mem, *c),
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Reg(c), EncOp::Reg(d)] => {
            Instruction::with4(code, *a, *b, *c, *d)
        }
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Reg(c), EncOp::Imm(d)] => {
            Instruction::with4(code, *a, *b, *c, *d)
        }
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Mem, EncOp::Imm(d)] => {
            Instruction::with4(code, *a, *b, mem, *d)
        }
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Mem, EncOp::Reg(d)] => {
            Instruction::with4(code, *a, *b, mem, *d)
        }
        _ => return None,
    };
    built.ok()
}

fn encode_at(instr: &Instruction, ip: u64) -> Option<Vec<u8>> {
    let mut encoder = Encoder::new(32);
    encoder.encode(instr, ip).ok()?;
    let bytes = encoder.take_buffer();
    (bytes.len() <= 15).then_some(bytes)
}

/// Decode `bytes` at the guest code address so the case's `Instruction`
/// matches what both executors see.
fn decode_at_guest(bytes: &[u8]) -> Option<Instruction> {
    let mut decoder =
        Decoder::with_ip(32, bytes, u64::from(code_addr()), host_profile::decoder().0);
    if !decoder.can_decode() {
        return None;
    }
    let instr = decoder.decode();
    (!instr.is_invalid() && instr.len() == bytes.len()).then_some(instr)
}

fn register_is_acceptable(reg: Register, allow_segment: bool) -> bool {
    if reg == Register::None {
        return true;
    }
    if matches!(
        reg,
        Register::ESP
            | Register::SP
            | Register::EIP
            | Register::ESI
            | Register::SI
            | Register::EDI
            | Register::DI
    ) || reg.is_cr()
        || reg.is_dr()
        || reg.is_k()
        || reg.is_zmm()
        || reg.is_gpr64()
    {
        return false;
    }
    if reg.is_segment_register() {
        return allow_segment;
    }
    true
}

fn acceptable(instr: &Instruction) -> bool {
    if instr.has_lock_prefix() || instr.is_privileged() || denied_mnemonic(instr.mnemonic()) {
        return false;
    }
    if denied_code(instr.code()) {
        return false;
    }
    if matches!(instr.segment_prefix(), Register::FS | Register::GS) {
        return false;
    }
    let allow_segment = instr.is_stack_instruction();
    for i in 0..instr.op_count() {
        let kind = instr.op_kind(i);
        match kind {
            OpKind::Register => {
                if !register_is_acceptable(instr.op_register(i), allow_segment) {
                    return false;
                }
            }
            OpKind::Memory => {
                if matches!(instr.memory_segment(), Register::FS | Register::GS) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn category_for(instr: &Instruction, mem: Option<MemForm>, high8: bool) -> &'static str {
    if is_far_flow(instr) {
        "far"
    } else if is_branch_flow(instr) {
        "branch"
    } else if instr.is_stack_instruction() {
        "stack"
    } else if instr.cpuid_features().contains(&CpuidFeature::FPU)
        || matches!(instr.mnemonic(), Mnemonic::Fxsave | Mnemonic::Fxrstor)
    {
        "x87"
    } else if (0..instr.op_count()).any(|i| {
        instr.op_kind(i) == OpKind::Register
            && (Register::MM0..=Register::MM7).contains(&instr.op_register(i))
    }) || instr.mnemonic() == Mnemonic::Emms
    {
        if mem.is_some() {
            "mmx-mem"
        } else {
            "mmx"
        }
    } else if let Some(form) = mem {
        form.category()
    } else if !instr.code().op_code().mode64() {
        "legacy32"
    } else if high8 {
        "high8"
    } else if uses_vector(instr) {
        "vector"
    } else {
        "reg"
    }
}

fn push_case(
    cases: &mut Vec<Case>,
    instr: &Instruction,
    ip: u64,
    mem: Option<MemForm>,
    high8: bool,
) {
    if !acceptable(instr) {
        return;
    }
    let Some(bytes) = encode_at(instr, ip) else {
        return;
    };
    let Some(decoded) = decode_at_guest(&bytes) else {
        return;
    };
    if decoded.code() != instr.code() || !acceptable(&decoded) {
        return;
    }
    let category = category_for(&decoded, mem, high8);
    cases.push(Case {
        instr: decoded,
        bytes,
        category,
    });
}

fn code_is_candidate(code: Code) -> bool {
    if code == Code::INVALID {
        return false;
    }
    let info = code.op_code();
    if !info.mode32() {
        return false;
    }
    if !matches!(code.encoding(), EncodingKind::Legacy | EncodingKind::VEX) {
        return false;
    }
    !denied_mnemonic(code.mnemonic()) && !denied_code(code)
}

/// Explicit-operand forms: register-only (GPR/high-8/XMM/YMM, immediates),
/// memory forms through `[ESI]`, `[EDI+0x20]` and 67-prefixed `[SI]`, stack
/// forms, segment push/pop, and near/far branches.
fn catalog_explicit_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let guest_ip = u64::from(code_addr());
    'codes: for code in Code::values() {
        if !code_is_candidate(code) {
            continue;
        }
        let info = code.op_code();
        let kinds: Vec<OpCodeOperandKind> = info.op_kinds().to_vec();
        if kinds.iter().any(|kind| operand_kind_is_unsupported(*kind)) {
            continue;
        }
        if kinds.iter().any(|kind| operand_kind_is_string_mem(*kind)) {
            continue;
        }

        // Near branches.
        if let Some(index) = kinds.iter().position(|kind| {
            matches!(
                kind,
                OpCodeOperandKind::br16_1
                    | OpCodeOperandKind::br32_1
                    | OpCodeOperandKind::br16_2
                    | OpCodeOperandKind::br32_4
            )
        }) {
            if kinds.len() != 1 || index != 0 {
                continue;
            }
            let (ip, target) = if info.operand_size() == 16 {
                let low = u64::from(code_addr() & 0xFFFF);
                (low, low + u64::from(BRANCH_TARGET_OFF))
            } else {
                (guest_ip, u64::from(branch_target()))
            };
            if let Ok(instr) = Instruction::with_branch(code, target) {
                push_case(&mut cases, &instr, ip, None, false);
            }
            continue;
        }
        // Direct far branches.
        if kinds.iter().any(|kind| {
            matches!(
                kind,
                OpCodeOperandKind::farbr2_2 | OpCodeOperandKind::farbr4_2
            )
        }) {
            let offset = if kinds[0] == OpCodeOperandKind::farbr2_2 {
                branch_target() & 0xFFFF
            } else {
                branch_target()
            };
            if let Ok(instr) = Instruction::with_far_branch(code, USER_CS32, offset) {
                push_case(&mut cases, &instr, guest_ip, None, false);
            }
            continue;
        }

        // ENTER: frame sizes and nesting levels across the whole range,
        // including frames whose final stack top falls below the arena into
        // the guard region, where the Intel probe of that byte faults.
        if code.mnemonic() == Mnemonic::Enter {
            for size in [0u32, 4, 8, 0x3E0, 0x3E4, 0x400, 0x1000, 0xFFFF] {
                for level in [0u32, 1, 3, 31, 0x21] {
                    if let Ok(instr) = Instruction::with2(code, size, level) {
                        push_case(&mut cases, &instr, guest_ip, None, false);
                    }
                }
            }
            continue;
        }
        let imms: &[i32] = if has_imm(code) {
            &[0, 1, -1, 0x7F, -0x80, 0x1234_5678]
        } else {
            &[0]
        };
        let has_r8 = kinds.iter().any(|kind| {
            matches!(
                kind,
                OpCodeOperandKind::r8_or_mem
                    | OpCodeOperandKind::r8_reg
                    | OpCodeOperandKind::r8_opcode
            )
        });
        let mem_only = kinds.contains(&OpCodeOperandKind::mem);
        let rm_index = kinds.iter().rposition(|kind| operand_kind_is_rm(*kind));
        for &imm in imms {
            // Register-only (memory-only kinds still need a memory operand).
            for high8 in [false, true] {
                if high8 && (!has_r8 || mem_only) {
                    continue;
                }
                let mut ops = Vec::with_capacity(kinds.len());
                for (index, kind) in kinds.iter().enumerate() {
                    match pick_operand(*kind, index, imm, high8) {
                        Some(op) => ops.push(op),
                        None => continue 'codes,
                    }
                }
                let forms: Vec<MemForm> = if mem_only {
                    mem_forms(code)
                } else {
                    vec![MemForm::Esi]
                };
                for form in forms {
                    if let Some(instr) = assemble(code, &ops, form.operand()) {
                        push_case(
                            &mut cases,
                            &instr,
                            guest_ip,
                            mem_only.then_some(form),
                            high8,
                        );
                    }
                }
            }
            // r/m operand as memory.
            if let Some(rm) = rm_index {
                let mut ops = Vec::with_capacity(kinds.len());
                for (index, kind) in kinds.iter().enumerate() {
                    if index == rm {
                        ops.push(EncOp::Mem);
                        continue;
                    }
                    match pick_operand(*kind, index, imm, false) {
                        Some(op) => ops.push(op),
                        None => continue 'codes,
                    }
                }
                for form in mem_forms(code) {
                    if let Some(instr) = assemble(code, &ops, form.operand()) {
                        push_case(&mut cases, &instr, guest_ip, Some(form), false);
                    }
                }
            }
        }
    }
    cases
}

fn decode_seed_cases(seeds: &[&[u8]], category: &'static str) -> Vec<Case> {
    let mut cases = Vec::new();
    for seed in seeds {
        let Some(instr) = decode_at_guest(seed) else {
            continue;
        };
        if !acceptable(&instr) {
            continue;
        }
        cases.push(Case {
            instr,
            bytes: seed.to_vec(),
            category,
        });
    }
    cases
}

fn catalog_string_cases() -> Vec<Case> {
    const SEEDS: &[&[u8]] = &[
        &[0xAA],
        &[0xAB],
        &[0x66, 0xAB],
        &[0xAC],
        &[0xAD],
        &[0x66, 0xAD],
        &[0xA4],
        &[0xA5],
        &[0x66, 0xA5],
        &[0xA6],
        &[0xA7],
        &[0x66, 0xA7],
        &[0xAE],
        &[0xAF],
        &[0x66, 0xAF],
        &[0xD7],
        &[0xFC],
        &[0xFD],
        &[0x67, 0xAA],
        &[0x67, 0xAB],
        &[0x67, 0xAC],
        &[0x67, 0xA4],
        &[0x67, 0xA6],
        &[0x67, 0xAE],
        &[0x67, 0xD7],
        // MASKMOVQ / MASKMOVDQU / VMASKMOVDQU store through DS:[EDI] (67: [DI]).
        &[0x0F, 0xF7, 0xC1],
        &[0x66, 0x0F, 0xF7, 0xC1],
        &[0x67, 0x66, 0x0F, 0xF7, 0xC1],
        &[0xC5, 0xF9, 0xF7, 0xC1],
    ];
    decode_seed_cases(SEEDS, "string")
}

fn catalog_rep_cases() -> Vec<Case> {
    const SEEDS: &[&[u8]] = &[
        &[0xF3, 0xAA],
        &[0xF3, 0xAB],
        &[0x66, 0xF3, 0xAB],
        &[0xF3, 0xA4],
        &[0xF3, 0xA5],
        &[0x66, 0xF3, 0xA5],
        &[0xF3, 0xAC],
        &[0xF3, 0xAD],
        &[0xF3, 0xAE],
        &[0xF2, 0xAE],
        &[0xF3, 0xAF],
        &[0xF2, 0xAF],
        &[0x66, 0xF2, 0xAF],
        &[0xF3, 0xA6],
        &[0xF2, 0xA6],
        &[0xF3, 0xA7],
        &[0xF2, 0xA7],
        &[0x67, 0xF3, 0xAA],
        &[0x67, 0xF3, 0xA4],
        &[0x67, 0xF3, 0xAE],
        &[0xF3, 0x67, 0xA5],
    ];
    decode_seed_cases(SEEDS, "rep")
        .into_iter()
        .filter(|case| has_rep(&case.instr))
        .collect()
}

fn catalog_cases() -> Vec<Case> {
    let mut cases = catalog_explicit_cases();
    cases.extend(catalog_string_cases());
    cases.extend(catalog_rep_cases());
    cases
}

fn random_bytes(seed: &mut u64, len: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(len);
    for _ in 0..len {
        *seed = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(17)
            .wrapping_add(1);
        bytes.push(*seed as u8);
    }
    bytes
}

/// Register-only random 32-bit encodings with plain fallthrough.
fn fuzz_bytes_case(bytes: &[u8]) -> Option<Case> {
    let mut decoder =
        Decoder::with_ip(32, bytes, u64::from(code_addr()), host_profile::decoder().0);
    if !decoder.can_decode() {
        return None;
    }
    let instr = decoder.decode();
    if instr.is_invalid() || instr.len() == 0 {
        return None;
    }
    if instr.flow_control() != FlowControl::Next
        || instr.is_stack_instruction()
        || has_rep(&instr)
        || !matches!(instr.encoding(), EncodingKind::Legacy | EncodingKind::VEX)
        || !acceptable(&instr)
    {
        return None;
    }
    for i in 0..instr.op_count() {
        let kind = instr.op_kind(i);
        if !matches!(
            kind,
            OpKind::Register
                | OpKind::Immediate8
                | OpKind::Immediate8_2nd
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
        ) {
            return None;
        }
        let reg = instr.op_register(i);
        if kind == OpKind::Register
            && (reg.is_segment_register()
                || (Register::ST0..=Register::ST7).contains(&reg)
                || reg.is_tr())
        {
            return None;
        }
    }
    Some(Case {
        bytes: bytes[..instr.len()].to_vec(),
        instr,
        category: "random",
    })
}

// ---------------------------------------------------------------------------
// Start states and arena fixups.

fn gpr_index(reg: Register) -> Option<usize> {
    let full = reg.full_register32();
    if !(Register::EAX..=Register::EDI).contains(&full) {
        return None;
    }
    Some(full as usize - Register::EAX as usize)
}

fn host_fs_gs() -> (u16, u16) {
    static SELECTORS: LazyLock<(u16, u16)> = LazyLock::new(|| {
        let fs: u16;
        let gs: u16;
        unsafe {
            core::arch::asm!(
                "mov {0:x}, fs",
                "mov {1:x}, gs",
                out(reg) fs,
                out(reg) gs,
                options(nomem, nostack, preserves_flags),
            );
        }
        (fs, gs)
    });
    *SELECTORS
}

/// An 80-bit extended value: finite, normal, sign/exponent/mantissa derived
/// from `bits`.
fn extended_from(bits: u64, exponent_bias: u16) -> [u8; 10] {
    let mut out = [0u8; 10];
    let mantissa = bits | (1 << 63);
    out[..8].copy_from_slice(&mantissa.to_le_bytes());
    let sign = if bits & 1 != 0 { 0x8000 } else { 0 };
    let exponent = 0x3FFF - 8 + (exponent_bias & 0xF);
    out[8..].copy_from_slice(&(sign | exponent).to_le_bytes());
    out
}

fn fill_state(pattern: u64, eflags: u32) -> State {
    let mut state = State::ZERO;
    for (index, slot) in state.gpr.iter_mut().enumerate() {
        let wide = pattern.rotate_left((index as u32 * 7) & 63) ^ index as u64;
        *slot = (wide ^ (wide >> 32)) as u32;
    }
    state.eflags = EFLAGS_FIXED | (eflags & STATUS_MASK);
    for (vec_index, ymm) in state.ymm.iter_mut().enumerate() {
        let limb = pattern.rotate_left((vec_index as u32 * 11) & 63) ^ 0x9E37_79B9_7F4A_7C15;
        for (byte_index, byte) in ymm.iter_mut().enumerate() {
            *byte = (limb >> ((byte_index % 8) * 8)) as u8 ^ byte_index as u8;
        }
    }
    let (fs, gs) = host_fs_gs();
    state.seg = [USER_DS, USER_CS32, USER_DS, USER_DS, fs, gs];
    state.x87 = X87 {
        fcw: X87_SEED_FCW,
        fsw: X87_SEED_TOP << 11,
        ftw: X87_SEED_ABRIDGED,
        fop: X87_SEED_FOP,
        fip: X87_SEED_FIP,
        fdp: X87_SEED_FDP,
        st: std::array::from_fn(|physical| {
            extended_from(
                pattern.rotate_left(physical as u32 * 9) ^ 0x5DEE_CE66_D1CE_4E5B,
                physical as u16,
            )
        }),
    };
    state
}

/// Pin pointer registers into the arena and set registers whose value selects
/// the control-flow target.
fn bind_state(instr: &Instruction, state: &mut State) {
    let arena = arena_addr();
    state.gpr[ESP] = arena + STACK_TOP_OFF;
    state.gpr[EBP] = arena + EBP_OFF;
    state.gpr[ESI] = arena + ESI_OFF;
    state.gpr[EDI] = arena + EDI_OFF;
    if has_rep(instr) {
        state.gpr[ECX] = 2;
    }
    if instr.mnemonic() == Mnemonic::Clzero {
        state.gpr[EAX] = arena + ESI_OFF + 7;
    }
    if instr.mnemonic() == Mnemonic::Xlatb {
        state.gpr[EBX] = arena + ESI_OFF;
    }
    if matches!(
        instr.mnemonic(),
        Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
    ) && (0..instr.op_count()).any(|i| instr.op_kind(i) == OpKind::Memory)
    {
        for slot in [EAX, ECX, 2, EBX] {
            state.gpr[slot] &= 0x3f;
        }
    }
    if matches!(
        instr.flow_control(),
        FlowControl::IndirectBranch | FlowControl::IndirectCall
    ) && instr.op_count() == 1
        && instr.op_kind(0) == OpKind::Register
        && let Some(index) = gpr_index(instr.op_register(0))
    {
        state.gpr[index] = branch_target();
    }
}

fn seed_states(instr: &Instruction) -> Vec<State> {
    let patterns: [u64; 8] = [
        0,
        u64::MAX,
        0xAAAA_AAAA_AAAA_AAAA,
        0x5555_5555_5555_5555,
        0x8000_0000_8000_0000,
        1,
        0x0123_4567_89AB_CDEF,
        0xFEDC_BA98_7654_3210,
    ];
    let mixed_flags = [
        0,
        STATUS_MASK & !EFLAGS_DF,
        EFLAGS_CF | EFLAGS_OF,
        EFLAGS_ZF | EFLAGS_SF | EFLAGS_PF | EFLAGS_AF,
    ];
    let mut out = Vec::new();
    for (index, &pattern) in patterns.iter().enumerate() {
        out.push(fill_state(pattern, mixed_flags[index % mixed_flags.len()]));
    }
    let mut reads = status_flags_read(instr);
    if uses_string_memory(instr) || has_rep(instr) {
        reads |= EFLAGS_DF;
    }
    if reads != 0 {
        let mut combos = vec![0, reads];
        for bit in [
            EFLAGS_CF, EFLAGS_PF, EFLAGS_AF, EFLAGS_ZF, EFLAGS_SF, EFLAGS_OF, EFLAGS_DF,
        ] {
            if reads & bit != 0 {
                combos.push(bit);
            }
        }
        if reads & EFLAGS_CF != 0 && reads & EFLAGS_ZF != 0 {
            combos.push(EFLAGS_CF | EFLAGS_ZF);
        }
        if reads & EFLAGS_SF != 0 && reads & EFLAGS_OF != 0 {
            combos.push(EFLAGS_SF | EFLAGS_OF);
        }
        if reads & EFLAGS_CF != 0 && reads & EFLAGS_AF != 0 {
            combos.push(EFLAGS_CF | EFLAGS_AF);
        }
        combos.sort_unstable();
        combos.dedup();
        for &pattern in &[0, u64::MAX, 0x0123_4567_89AB_CDEF] {
            for &flags in &combos {
                out.push(fill_state(pattern, flags));
            }
        }
    }
    // BCD adjustments: digits around the decimal-adjust boundaries.
    if matches!(
        instr.mnemonic(),
        Mnemonic::Aaa
            | Mnemonic::Aas
            | Mnemonic::Daa
            | Mnemonic::Das
            | Mnemonic::Aad
            | Mnemonic::Aam
    ) {
        for al in [
            0x00u32, 0x09, 0x0A, 0x0F, 0x19, 0x99, 0x9A, 0xF9, 0xFA, 0xFF,
        ] {
            for flags in [0, EFLAGS_CF, EFLAGS_AF, EFLAGS_CF | EFLAGS_AF] {
                let mut state = fill_state(0x0123_4567_89AB_CDEF, flags);
                state.gpr[EAX] = (state.gpr[EAX] & !0xFFFF) | 0x0300 | al;
                out.push(state);
            }
        }
    }
    // Loop/JCXZ counters around the zero and 16-bit boundaries.
    if matches!(
        instr.mnemonic(),
        Mnemonic::Loop | Mnemonic::Loope | Mnemonic::Loopne | Mnemonic::Jcxz | Mnemonic::Jecxz
    ) {
        for ecx in [0u32, 1, 2, 0x1_0000, 0x1_0001] {
            for flags in [0, EFLAGS_ZF] {
                let mut state = fill_state(0x5555_5555_5555_5555, flags);
                state.gpr[ECX] = ecx;
                out.push(state);
            }
        }
    }
    // BOUND: inside, on both inclusive limits, below, and above.
    if instr.mnemonic() == Mnemonic::Bound {
        for value in [
            0x150u32,
            BOUND_LOW,
            BOUND_HIGH,
            BOUND_LOW - 1,
            BOUND_HIGH + 1,
            0xFFFF_FF00,
        ] {
            let mut state = fill_state(0xAAAA_AAAA_AAAA_AAAA, 0);
            if let Some(index) = gpr_index(instr.op_register(0)) {
                state.gpr[index] = value;
            }
            out.push(state);
        }
    }
    // SHLD/SHRD by CL: every count, so the 16-bit overshift (17..31, skipped
    // as undefined) and the defined count == 16 edge are both reached.
    if matches!(instr.mnemonic(), Mnemonic::Shld | Mnemonic::Shrd)
        && double_shift_count(instr, &fill_state(0, 0)).is_some()
        && instr.op_kind(2) == OpKind::Register
    {
        for count in 0..64u32 {
            for pattern in [0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210] {
                let mut state = fill_state(pattern, count & EFLAGS_CF);
                state.gpr[ECX] = (state.gpr[ECX] & !0xFF) | count;
                out.push(state);
            }
        }
    }
    // MMX: MMn is the raw low 64 bits of physical Rn, so seed arbitrary
    // (not x87-normal) mantissas, lane-boundary values, and small shift
    // counts in MM1 (the slot every `mm, mm/m64` count operand uses).
    let uses_mm = (0..instr.op_count()).any(|i| {
        instr.op_kind(i) == OpKind::Register
            && (Register::MM0..=Register::MM7).contains(&instr.op_register(i))
    });
    if uses_mm {
        let lanes: [u64; 8] = [
            0x7FFF_8000_0001_FFFF,
            0x8000_7FFF_FFFF_0001,
            0x80FF_7F01_00FE_8180,
            0x7F80_0000_FF80_0000,
            0x3F80_0000_C000_0000,
            0x0000_0001_8000_0000,
            0xFFFF_FFFF_0000_0000,
            0x1234_5678_9ABC_DEF0,
        ];
        for (index, &pattern) in patterns.iter().chain(lanes.iter()).enumerate() {
            let mut state = fill_state(pattern, mixed_flags[index % mixed_flags.len()]);
            for (physical, st) in state.x87.st.iter_mut().enumerate() {
                let value = pattern.rotate_left(physical as u32 * 13) ^ lanes[physical];
                st[..8].copy_from_slice(&value.to_le_bytes());
            }
            out.push(state);
        }
        for count in [
            0u64,
            1,
            3,
            7,
            8,
            15,
            16,
            17,
            31,
            32,
            33,
            63,
            64,
            65,
            1 << 32,
        ] {
            let mut state = fill_state(0xFEDC_BA98_7654_3210, 0);
            state.x87.st[0][..8].copy_from_slice(&lanes[1].to_le_bytes());
            state.x87.st[1][..8].copy_from_slice(&count.to_le_bytes());
            out.push(state);
        }
    }
    for state in &mut out {
        bind_state(instr, state);
    }
    out
}

fn le32(value: u32) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

fn le16(value: u32) -> Vec<u8> {
    (value as u16).to_le_bytes().to_vec()
}

/// Memory the instruction consumes that must hold a specific value for the
/// guest to stay in the harness: return addresses, far pointers, selectors,
/// EFLAGS images, BOUND limits.
fn arena_fixups(instr: &Instruction, start: &State) -> Vec<(u32, Vec<u8>)> {
    let target = branch_target();
    let stack = STACK_TOP_OFF;
    let popped_flags = ((!start.eflags) & STATUS_MASK) | EFLAGS_FIXED;
    match instr.code() {
        Code::Retnw | Code::Retnw_imm16 => vec![(stack, le16(target))],
        Code::Retnd | Code::Retnd_imm16 => vec![(stack, le32(target))],
        Code::Retfw | Code::Retfw_imm16 => vec![
            (stack, le16(target)),
            (stack + 2, le16(u32::from(USER_CS32))),
        ],
        Code::Retfd | Code::Retfd_imm16 => vec![
            (stack, le32(target)),
            (stack + 4, le32(0xA5A5_0000 | u32::from(USER_CS32))),
        ],
        Code::Popfw => vec![(stack, le16(popped_flags))],
        Code::Popfd => vec![(stack, le32(popped_flags))],
        Code::Popw_ES | Code::Popw_SS | Code::Popw_DS | Code::Popw_GS => {
            vec![(stack, le16(u32::from(USER_DS)))]
        }
        Code::Popd_ES | Code::Popd_SS | Code::Popd_DS | Code::Popd_GS => {
            vec![(stack, le32(0xA5A5_0000 | u32::from(USER_DS)))]
        }
        Code::Jmp_m1616 | Code::Call_m1616 => {
            mem_fixup(instr, &[(0, le16(target)), (2, le16(u32::from(USER_CS32)))])
        }
        Code::Jmp_m1632 | Code::Call_m1632 => {
            mem_fixup(instr, &[(0, le32(target)), (4, le16(u32::from(USER_CS32)))])
        }
        Code::Lds_r16_m1616 | Code::Les_r16_m1616 | Code::Lss_r16_m1616 | Code::Lgs_r16_m1616 => {
            mem_fixup(instr, &[(2, le16(u32::from(USER_DS)))])
        }
        Code::Lds_r32_m1632 | Code::Les_r32_m1632 | Code::Lss_r32_m1632 | Code::Lgs_r32_m1632 => {
            mem_fixup(instr, &[(4, le16(u32::from(USER_DS)))])
        }
        // x87 images: masked control word, a non-zero TOP and condition codes,
        // a partly valid tag word, and (FXRSTOR) a non-default valid MXCSR.
        // The remaining fields keep the arena pattern.
        Code::Fldenv_m14byte | Code::Frstor_m94byte => mem_fixup(
            instr,
            &[
                (0, le16(X87_IMAGE_FCW)),
                (2, le16(X87_IMAGE_FSW)),
                (4, le16(X87_IMAGE_FTW)),
            ],
        ),
        Code::Fldenv_m28byte | Code::Frstor_m108byte => mem_fixup(
            instr,
            &[
                (0, le16(X87_IMAGE_FCW)),
                (4, le16(X87_IMAGE_FSW)),
                (8, le16(X87_IMAGE_FTW)),
            ],
        ),
        Code::Fxrstor_m512byte => mem_fixup(
            instr,
            &[
                (0, le16(X87_IMAGE_FCW)),
                (2, le16(X87_IMAGE_FSW)),
                (4, vec![X87_IMAGE_ABRIDGED]),
                (24, le32(MXCSR_IMAGE)),
            ],
        ),
        Code::Bound_r16_m1616 => mem_fixup(instr, &[(0, le16(BOUND_LOW)), (2, le16(BOUND_HIGH))]),
        Code::Bound_r32_m3232 => mem_fixup(instr, &[(0, le32(BOUND_LOW)), (4, le32(BOUND_HIGH))]),
        Code::Jmp_rm16 | Code::Call_rm16 => mem_fixup(instr, &[(0, le16(target))]),
        Code::Jmp_rm32 | Code::Call_rm32 => mem_fixup(instr, &[(0, le32(target))]),
        // FBLD: a valid negative 18-digit BCD operand (a digit above 9 makes
        // the result architecturally undefined).
        Code::Fbld_m80bcd => mem_fixup(
            instr,
            &[(
                0,
                vec![0x89, 0x67, 0x45, 0x23, 0x01, 0x98, 0x76, 0x54, 0x32, 0x80],
            )],
        ),
        _ => Vec::new(),
    }
}

/// Fixups relative to the explicit memory operand (`[ESI]` or `[EDI+0x20]`;
/// 16-bit address forms fault before reading).
fn mem_fixup(instr: &Instruction, items: &[(u32, Vec<u8>)]) -> Vec<(u32, Vec<u8>)> {
    if !(0..instr.op_count()).any(|i| instr.op_kind(i) == OpKind::Memory) {
        return Vec::new();
    }
    let base = match (instr.memory_base(), instr.memory_displacement32()) {
        (Register::ESI, 0) => ESI_OFF,
        (Register::EDI, disp) => EDI_OFF + disp,
        _ => return Vec::new(),
    };
    items
        .iter()
        .map(|(offset, bytes)| (base + offset, bytes.clone()))
        .collect()
}

fn prepare_arena(instr: &Instruction, start: &State) {
    fill_arena_pattern();
    for (offset, bytes) in arena_fixups(instr, start) {
        write_arena(offset, &bytes);
    }
}

fn double_shift_count(instr: &Instruction, start: &State) -> Option<u32> {
    if !matches!(instr.mnemonic(), Mnemonic::Shld | Mnemonic::Shrd) {
        return None;
    }
    let last = instr.op_count().checked_sub(1)?;
    match instr.op_kind(last) {
        OpKind::Immediate8 | OpKind::Immediate8_2nd => Some(u32::from(instr.immediate8())),
        OpKind::Register if instr.op_register(last) == Register::CL => Some(start.gpr[ECX] & 0xFF),
        _ => None,
    }
}

/// Architecturally undefined *results* (not just flags): skip those states.
fn is_undefined_result(instr: &Instruction, start: &State) -> bool {
    if instr.mnemonic() == Mnemonic::Bswap && dest_size_bytes(instr) == Some(2) {
        return true;
    }
    if let Some(count) = double_shift_count(instr, start) {
        let bits = match dest_size_bytes(instr) {
            Some(bytes) => bytes as u32 * 8,
            None if instr.memory_size().size() > 0 => instr.memory_size().size() as u32 * 8,
            None => return false,
        };
        if (count & 0x1f) > bits {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// archsem side.

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        PROT32,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                DecodeFeature(u16::try_from(id).expect("x86 extension catalog fits u16"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("all x86 extensions form a valid feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("prot32 decode context")
}

/// Full-width cell that a scalar register slice aliases: GPRs (64-bit
/// parent), the x87 control/status/tag words (16-bit parents, addressed by
/// bit-offset slices such as FPSW.C1) and the x87 last-instruction/data
/// pointers (64-bit parents read at 32 or 64 bits). The x87 TOP pointer is
/// read both as a 3-bit and an 8-bit cell (8-bit parent).
fn gpr_parent(register: RegisterDesc) -> Option<RegisterDesc> {
    let id = register.id;
    match id.role {
        RegisterRole::Physical if id.cid < 16 => Some(regmap::gpr(id.cid, 64)),
        RegisterRole::Physical
            if id.cid == regmap::FPCW || id.cid == regmap::FPSW || id.cid == regmap::FPTW =>
        {
            Some(RegisterDesc::physical(id.cid, regmap::ARCH, 16))
        }
        RegisterRole::Physical if id.cid == regmap::X87_TOP => {
            Some(RegisterDesc::physical(id.cid, regmap::ARCH, 8))
        }
        RegisterRole::System if id.cid == regmap::FPU_IP || id.cid == regmap::FPU_DP => {
            Some(regmap::system(id.cid, 64))
        }
        _ => None,
    }
}

/// The 80-bit physical x87 register that a narrower view of it (the 64-bit
/// MMX register MMn = Rn[63:0]) aliases.
fn st_parent(register: RegisterDesc) -> Option<RegisterDesc> {
    let id = register.id;
    (id.role == RegisterRole::Physical
        && (regmap::ST_BASE..regmap::ST_BASE + 8).contains(&id.cid)
        && register.bits < 80)
        .then(|| RegisterDesc::physical(id.cid, regmap::ARCH, 80))
}

fn env_fail(op: &'static str, error: impl ToString) -> EnvironmentError {
    EnvironmentError::failure(op, error.to_string())
}

fn extract_gpr(full: u64, offset: u16, bits: u16) -> BitVector {
    let value = if bits >= 64 {
        full
    } else {
        (full >> offset) & ((1u64 << bits) - 1)
    };
    BitVector::from_u64(value, bits).expect("gpr slice width")
}

fn deposit_gpr(full: u64, offset: u16, bits: u16, value: u64) -> u64 {
    if bits >= 64 {
        return value;
    }
    if bits == 32 && offset == 0 {
        return value & 0xFFFF_FFFF;
    }
    let mask = ((1u64 << bits) - 1) << offset;
    (full & !mask) | ((value << offset) & mask)
}

fn insert_low_vec(parent: &BitVector, value: &BitVector) -> BitVector {
    let mut limbs = parent.limbs().to_vec();
    let count = value.limbs().len().min(limbs.len());
    limbs[..count].copy_from_slice(&value.limbs()[..count]);
    BitVector::from_limbs(parent.bits(), &limbs).expect("vector insert")
}

const MISALIGNED_FAULT: FaultKind =
    FaultKind::new("#GP", FaultTrigger::Alignment, FaultClass::Fault);

/// Concrete environment mirroring the host: GPR/vector sub-register aliasing,
/// the arena as the only mapped memory, and the host IEEE oracle.
///
/// Accesses outside the arena are a `#PF`. The order in which an instruction
/// touches several memory locations is not architectural (CMPS reads DS:ESI
/// and ES:EDI, FXRSTOR its 512-byte image, in implementation order), so the
/// environment does not stop at the first one: it records the hull of every
/// unmapped byte (loads read zero, stores are dropped) and the outcome is a
/// `#PF` whose host-reported address must fall inside that hull.
struct HostEnv {
    inner: ConcreteEnvironment,
    unmapped: Option<(u64, u64)>,
    fp_requests: usize,
}

impl HostEnv {
    fn new() -> Self {
        Self {
            inner: ConcreteEnvironment::new(),
            unmapped: None,
            fp_requests: 0,
        }
    }

    fn set_register(&mut self, register: RegisterDesc, value: BitVector) {
        self.write_register(register, &value, RegisterWritePolicy::Default)
            .expect("host env register init");
    }

    /// `Ok(true)` when the access lies inside the arena.
    fn check_mapped(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        access: MemoryAccessKind,
    ) -> Result<bool, EnvironmentError> {
        let start = address.low_u64();
        if let MemoryAlignment::Required { boundary, unit } = request.alignment {
            let bytes = match unit {
                AlignmentUnit::Bit => u64::from(boundary / 8),
                // x86 addressable units are bytes.
                _ => u64::from(boundary),
            };
            if bytes > 1 && !start.is_multiple_of(bytes) {
                return Err(EnvironmentError::architectural_memory_fault(
                    MISALIGNED_FAULT,
                    access,
                    1,
                ));
            }
        }
        let end = start + u64::from(request.data_width_bits / 8);
        let arena = u64::from(arena_addr());
        let arena_end = arena + ARENA_LEN as u64;
        if start >= arena && end <= arena_end {
            return Ok(true);
        }
        // A page the host maps read-only next to the arena: readable, while a
        // store or write probe of any of its bytes is a `#PF`.
        let read_only = read_only_page();
        if let Some(page) = read_only.clone()
            && start.max(page.start) < end.min(page.end)
            && start >= page.start.min(arena)
            && end <= page.end.max(arena_end)
        {
            if access == MemoryAccessKind::Load {
                return Ok(true);
            }
            let (lo, hi) = (start.max(page.start), end.min(page.end));
            self.unmapped = Some(match self.unmapped {
                Some((old_lo, old_hi)) => (old_lo.min(lo), old_hi.max(hi)),
                None => (lo, hi),
            });
            return Ok(false);
        }
        let (lo, hi) = if start < arena {
            (start, end.min(arena))
        } else {
            (start.max(arena_end), end)
        };
        self.unmapped = Some(match self.unmapped {
            Some((old_lo, old_hi)) => (old_lo.min(lo), old_hi.max(hi)),
            None => (lo, hi),
        });
        Ok(false)
    }

    fn snapshot_window(&self) -> [u8; WINDOW_LEN] {
        let mut out = [0xFFu8; WINDOW_LEN];
        let base = arena_addr() + WINDOW_OFF;
        for (index, byte) in out.iter_mut().enumerate() {
            let address = BitVector::from_u64(u64::from(base) + index as u64, 32).unwrap();
            if let Some(value) = self.inner.memory_byte(AddrSpace::Data, &address) {
                *byte = value;
            }
        }
        out
    }
}

impl RegisterEnvironment for HostEnv {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        if let Some(parent) = gpr_parent(register) {
            let full = self.inner.read_register(parent)?;
            return Ok(extract_gpr(
                full.low_u64(),
                register.id.offset,
                register.bits,
            ));
        }
        if let Some(parent) = st_parent(register) {
            let full = self.inner.read_register(parent)?;
            return full
                .truncate(register.bits)
                .map_err(|error| env_fail("register read", error));
        }
        if let Some(parent) = host_vector::parent(register) {
            return host_vector::read(&mut self.inner, parent, register);
        }
        self.inner
            .read_register(register)
            .map_err(|error| match error {
                EnvironmentError::Unsupported { surface, detail } => EnvironmentError::unsupported(
                    surface,
                    format!(
                        "{detail}: {:?} cid {:#x} offset {} bits {}",
                        register.id.role, register.id.cid, register.id.offset, register.bits
                    ),
                ),
                other => other,
            })
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        if value.bits() != register.bits {
            return Err(env_fail(
                "register write",
                "value width differs from the register",
            ));
        }
        if let Some(parent) = gpr_parent(register) {
            let previous_full = match self.inner.read_register(parent) {
                Ok(value) => value,
                Err(_) if register.bits == parent.bits && register.id.offset == 0 => {
                    return self
                        .inner
                        .write_register(parent, value, RegisterWritePolicy::Default);
                }
                Err(error) => return Err(error),
            };
            let previous = extract_gpr(previous_full.low_u64(), register.id.offset, register.bits);
            let mut next = deposit_gpr(
                previous_full.low_u64(),
                register.id.offset,
                register.bits,
                value.low_u64(),
            );
            if parent.bits < 64 {
                next &= (1u64 << parent.bits) - 1;
            }
            self.inner.write_register(
                parent,
                &BitVector::from_u64(next, parent.bits)
                    .map_err(|error| env_fail("register write", error))?,
                RegisterWritePolicy::Default,
            )?;
            return Ok(Some(previous));
        }
        if let Some(parent) = st_parent(register) {
            let previous_full = self.inner.read_register(parent)?;
            let previous = previous_full
                .truncate(register.bits)
                .map_err(|error| env_fail("register write", error))?;
            let next = insert_low_vec(&previous_full, value);
            self.inner
                .write_register(parent, &next, RegisterWritePolicy::Default)?;
            return Ok(Some(previous));
        }
        if let Some(parent) = host_vector::parent(register) {
            return host_vector::write(&mut self.inner, parent, register, value, policy);
        }
        self.inner.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for HostEnv {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        if !self.check_mapped(address, request, MemoryAccessKind::Load)? {
            return BitVector::zero(request.data_width_bits)
                .map_err(|error| env_fail("memory read", error));
        }
        self.inner.load_memory(address, request)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        if !self.check_mapped(address, request, MemoryAccessKind::Store)? {
            return Ok(None);
        }
        self.inner.store_memory(address, value, request)
    }

    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.check_mapped(address, request, MemoryAccessKind::Store)
            .map(|_| ())
    }
}

impl ChoiceEnvironment for HostEnv {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let correlation = spec.request.correlation;
        if correlation.is_some_and(|key| key.0 == PUSH_SREG_ZERO_FILL_KEY) {
            return BitVector::from_u64(u64::from(*PUSH_SREG_ZERO_FILL), spec.request.bits)
                .map_err(|error| env_fail("selector push width", error));
        }
        if let Some(value) = correlation.and_then(|key| host_profile::choice(key.0)) {
            return BitVector::from_u64(value, spec.request.bits)
                .map_err(|error| env_fail("choice", error));
        }
        self.inner.choose(spec, context)
    }
}

impl OpaqueEnvironment for HostEnv {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.inner.invoke_opaque(invocation)
    }
}

fn host_f32(op: FpOp, left: u32, right: u32) -> Option<u32> {
    let a = f32::from_bits(left);
    let b = f32::from_bits(right);
    Some(match op {
        FpOp::Add => (a + b).to_bits(),
        FpOp::Sub => (a - b).to_bits(),
        FpOp::Mul => (a * b).to_bits(),
        FpOp::Div => (a / b).to_bits(),
        FpOp::Rem => (a % b).to_bits(),
        _ => return None,
    })
}

fn host_f64(op: FpOp, left: u64, right: u64) -> Option<u64> {
    let a = f64::from_bits(left);
    let b = f64::from_bits(right);
    Some(match op {
        FpOp::Add => (a + b).to_bits(),
        FpOp::Sub => (a - b).to_bits(),
        FpOp::Mul => (a * b).to_bits(),
        FpOp::Div => (a / b).to_bits(),
        FpOp::Rem => (a % b).to_bits(),
        _ => return None,
    })
}

fn host_cmp(pred: FpCmp, a: f64, b: f64) -> bool {
    let uno = a.is_nan() || b.is_nan();
    match pred {
        FpCmp::Oeq => a == b,
        FpCmp::One => !uno && a != b,
        FpCmp::Olt => a < b,
        FpCmp::Ole => a <= b,
        FpCmp::Ogt => a > b,
        FpCmp::Oge => a >= b,
        FpCmp::Ord => !uno,
        FpCmp::Uno => uno,
        FpCmp::Ueq => uno || a == b,
        FpCmp::Une => uno || a != b,
        _ => false,
    }
}

fn fp_bits(value: u64, bits: u16) -> Result<BitVector, EnvironmentError> {
    BitVector::from_u64(value, bits)
        .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))
}

impl FloatingPointEnvironment for HostEnv {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.evaluate_fp_with_status(request)
            .map(|(value, _)| value)
    }

    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.fp_requests += 1;
        let fail =
            |detail: &str| EnvironmentError::unsupported("floating point", detail.to_string());
        // The Rust operators below round to nearest. A directed binary
        // operation runs on the host under that MXCSR.RC; negation is exact.
        if let Some(rc) = request.rounding().and_then(host_profile::directed_rc) {
            match request {
                FloatingPointRequest::Binary {
                    op,
                    left,
                    right,
                    bits,
                    ..
                } => {
                    let value = host_profile::directed_binop(
                        *op,
                        *bits,
                        left.low_u64(),
                        right.low_u64(),
                        rc,
                    )
                    .ok_or_else(|| fail("unsupported directed binop"))?;
                    return Ok((fp_bits(value, *bits)?, 0));
                }
                FloatingPointRequest::Unary {
                    op: FpUnOp::Neg, ..
                } => {}
                _ => return Err(fail("directed rounding outside the host IEEE oracle")),
            }
        }
        let value = match request {
            FloatingPointRequest::Binary {
                op,
                left,
                right,
                bits: 32,
                ..
            } => {
                let bits = host_f32(*op, left.low_u64() as u32, right.low_u64() as u32)
                    .ok_or_else(|| fail("unsupported f32 binop"))?;
                fp_bits(u64::from(bits), 32)?
            }
            FloatingPointRequest::Binary {
                op,
                left,
                right,
                bits: 64,
                ..
            } => {
                let bits = host_f64(*op, left.low_u64(), right.low_u64())
                    .ok_or_else(|| fail("unsupported f64 binop"))?;
                fp_bits(bits, 64)?
            }
            FloatingPointRequest::Unary {
                op: FpUnOp::Sqrt,
                value,
                bits: 32,
                ..
            } => fp_bits(
                u64::from(f32::from_bits(value.low_u64() as u32).sqrt().to_bits()),
                32,
            )?,
            FloatingPointRequest::Unary {
                op: FpUnOp::Sqrt,
                value,
                bits: 64,
                ..
            } => fp_bits(f64::from_bits(value.low_u64()).sqrt().to_bits(), 64)?,
            FloatingPointRequest::Unary {
                op: FpUnOp::Neg,
                value,
                bits: 32,
                ..
            } => fp_bits(value.low_u64() ^ (1 << 31), 32)?,
            FloatingPointRequest::Unary {
                op: FpUnOp::Neg,
                value,
                bits: 64,
                ..
            } => fp_bits(value.low_u64() ^ (1 << 63), 64)?,
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits: 32,
            } => fp_bits(
                u64::from(host_cmp(
                    *predicate,
                    f64::from(f32::from_bits(left.low_u64() as u32)),
                    f64::from(f32::from_bits(right.low_u64() as u32)),
                )),
                1,
            )?,
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits: 64,
            } => fp_bits(
                u64::from(host_cmp(
                    *predicate,
                    f64::from_bits(left.low_u64()),
                    f64::from_bits(right.low_u64()),
                )),
                1,
            )?,
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits: 32,
                ..
            } => fp_bits(
                u64::from(
                    f32::from_bits(left.low_u64() as u32)
                        .mul_add(
                            f32::from_bits(right.low_u64() as u32),
                            f32::from_bits(addend.low_u64() as u32),
                        )
                        .to_bits(),
                ),
                32,
            )?,
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits: 64,
                ..
            } => fp_bits(
                f64::from_bits(left.low_u64())
                    .mul_add(
                        f64::from_bits(right.low_u64()),
                        f64::from_bits(addend.low_u64()),
                    )
                    .to_bits(),
                64,
            )?,
            _ => return Err(fail("request outside host IEEE oracle")),
        };
        Ok((value, 0))
    }
}

fn prot32_ctx<'a, 'e>(
    emitter: &'a mut ReferenceEmitter<'e, HostEnv>,
    arch_state: &'a mut NoState,
    insn_va: u64,
    next_va: u64,
) -> LiftCtx<'a, ReferenceEmitter<'e, HostEnv>> {
    LiftCtx {
        emitter,
        arch: &X86_MANIFEST,
        mode: PROT32,
        profile: profile_of(PROT32).expect("prot32 profile"),
        insn_va,
        next_va,
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state,
    }
}

fn predicate_is_set(value: &ReferenceValue) -> Result<bool, String> {
    let bits = value.as_bitvector().ok_or("rep predicate unavailable")?;
    Ok(bits.low_u64() != 0)
}

fn expand_static_repeats(
    mut control: Result<
        architectura_core::SemanticControl<ReferenceValue>,
        architectura_core::LiftError,
    >,
    emitter: &mut ReferenceEmitter<'_, HostEnv>,
    arch_state: &mut NoState,
    insn: &dyn InsnView,
    insn_va: u64,
    next_va: u64,
) -> Result<architectura_core::SemanticControl<ReferenceValue>, architectura_core::LiftError> {
    let Ok(root) = &control else {
        return control;
    };
    let Some(repeat) = root.repeat() else {
        return control;
    };
    let entry_taken = match predicate_is_set(repeat.condition()) {
        Ok(taken) => taken,
        Err(_) => return control,
    };
    if !entry_taken {
        return control;
    }
    let program = repeat.body().clone();
    let Some(parent) = program.parent_site.clone() else {
        return control;
    };
    let limits = ResourceLimits::STANDARD;
    for _ in 0..8 {
        let body = {
            let mut context = prot32_ctx(&mut *emitter, &mut *arch_state, insn_va, next_va);
            run_repeat_program_with_limits(
                program.body,
                RepeatProgramPart::Body,
                &parent,
                &mut context,
                insn,
                &program.entry,
                &limits,
            )
        };
        let body = body?;
        if body.kind() != ControlTransferKind::Fallthrough {
            control = Ok(body);
            break;
        }
        let latch = {
            let mut context = prot32_ctx(&mut *emitter, &mut *arch_state, insn_va, next_va);
            run_repeat_program_with_limits(
                program.latch,
                RepeatProgramPart::Latch,
                &parent,
                &mut context,
                insn,
                &program.entry,
                &limits,
            )
        };
        let latch = latch?;
        let continue_loop = match latch.inner() {
            ControlTransferInner::LoopLatch(pred) => match predicate_is_set(pred.condition()) {
                Ok(taken) => taken,
                Err(_) => return Ok(latch),
            },
            _ => return Ok(latch),
        };
        control = Ok(latch);
        // A completed iteration is architecturally visible: a fault in a later
        // one leaves the updated count and pointers (and this iteration's
        // stores), exactly as when the repeat is resumed one iteration at a
        // time.
        architectura_core::IrEmitter::commit_effects(&mut *emitter);
        if !continue_loop {
            break;
        }
    }
    control
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AsemFault {
    name: &'static str,
    /// For an access outside the arena: hull `[lo, hi)` of every unmapped
    /// byte the instruction touched.
    address: Option<(u32, u32)>,
    /// Error code delivered with the fault, when archsem raised one.
    error_code: Option<u64>,
}

enum ControlExit {
    Eip(u64),
    Fault(&'static str),
}

fn guard_holds(guard: &ControlGuard<BitVector>) -> Result<bool, String> {
    match guard {
        ControlGuard::Always => Ok(true),
        ControlGuard::When(value) => Ok(value.low_u64() != 0),
        ControlGuard::Unless(value) => Ok(value.low_u64() == 0),
        other => Err(format!("unsupported guard {other:?}")),
    }
}

fn destination_exit(
    destination: &ControlDestination<ControlTarget<BitVector>>,
    next_va: u64,
) -> Result<ControlExit, String> {
    match destination {
        ControlDestination::Target(ControlTarget::NextInstruction) => Ok(ControlExit::Eip(next_va)),
        ControlDestination::Target(ControlTarget::Direct(address)) => {
            Ok(ControlExit::Eip(*address))
        }
        ControlDestination::Target(ControlTarget::Indirect(value)) => {
            Ok(ControlExit::Eip(value.low_u64()))
        }
        ControlDestination::Trap(trap) => Ok(ControlExit::Fault(trap.kind().name)),
        other => Err(format!("unresolved destination {other:?}")),
    }
}

fn control_exit(control: &ConcreteControl, next_va: u64) -> Result<ControlExit, String> {
    match control.inner() {
        ControlTransferInner::Edges(edges) => {
            for successor in edges.successors() {
                if guard_holds(successor.guard())? {
                    return destination_exit(successor.destination(), next_va);
                }
            }
            Err("no control successor guard holds".into())
        }
        ControlTransferInner::Call(call) => {
            let target = call.target();
            if !guard_holds(target.guard())? {
                return Err("call target guard does not hold".into());
            }
            destination_exit(target.destination(), next_va)
        }
        ControlTransferInner::Repeat(repeat) => {
            if repeat.condition().low_u64() != 0 {
                return Err("repeat entered without expansion".into());
            }
            destination_exit(repeat.exit().destination(), next_va)
        }
        ControlTransferInner::LoopLatch(latch) => {
            if latch.condition().low_u64() != 0 {
                return Err("repeat did not finish within the expansion bound".into());
            }
            Ok(ControlExit::Eip(next_va))
        }
    }
}

enum AsemError {
    /// Decode, semantic-table, admission, or lift refusal.
    Refused(String),
    /// Reference-execution boundary (opaque intrinsic, FP request outside the
    /// host oracle, uninitialised state the harness does not model).
    Boundary(String),
    /// Reference execution failed for a reason other than a declared boundary
    /// (for example an operand-width mismatch in the lifted program). Counted
    /// as a mismatch.
    Failed(String),
}

struct AsemOutcome {
    state: State,
    fault: Option<AsemFault>,
    mem: [u8; WINDOW_LEN],
    used_fp_oracle: bool,
    /// Registers and memory window the architectural exit leaves visible.
    fault_state: Option<(State, [u8; WINDOW_LEN])>,
}

fn apply_register_delta(state: &mut State, delta: &RegisterDelta, encoding: EncodingKind) {
    let id = delta.register.id;
    if id.role == RegisterRole::Flag {
        let mask = match id.cid {
            cid if cid == regmap::CF => EFLAGS_CF,
            cid if cid == regmap::PF => EFLAGS_PF,
            cid if cid == regmap::AF => EFLAGS_AF,
            cid if cid == regmap::ZF => EFLAGS_ZF,
            cid if cid == regmap::SF => EFLAGS_SF,
            cid if cid == regmap::OF => EFLAGS_OF,
            cid if cid == regmap::DF => EFLAGS_DF,
            _ => return,
        };
        if delta.value.low_u64() != 0 {
            state.eflags |= mask;
        } else {
            state.eflags &= !mask;
        }
        return;
    }
    if id.role == RegisterRole::Physical && id.cid < 8 {
        let cid = id.cid as usize;
        let value = delta.value.low_u64() as u32;
        match (delta.register.bits, id.offset) {
            (64, _) | (32, _) => state.gpr[cid] = value,
            (16, _) => state.gpr[cid] = (state.gpr[cid] & !0xFFFF) | (value & 0xFFFF),
            (8, 8) => state.gpr[cid] = (state.gpr[cid] & !0xFF00) | ((value & 0xFF) << 8),
            (8, _) => state.gpr[cid] = (state.gpr[cid] & !0xFF) | (value & 0xFF),
            _ => {}
        }
        return;
    }
    if id.role == RegisterRole::Physical
        && id.cid >= regmap::VEC_BASE
        && id.cid < regmap::VEC_BASE + 8
    {
        let vec = (id.cid - regmap::VEC_BASE) as usize;
        host_vector::apply_delta(&mut state.ymm[vec], delta, encoding);
        return;
    }
    if id.role == RegisterRole::System {
        if id.cid >= regmap::SEG_BASE && id.cid < regmap::SEG_BASE + 6 {
            state.seg[(id.cid - regmap::SEG_BASE) as usize] = delta.value.low_u64() as u16;
        } else if id.cid == regmap::MXCSR {
            state.mxcsr = delta.value.low_u64() as u32;
        }
    }
}

/// MXCSR_MASK reported by this CPU's FXSAVE (capability input for archsem).
fn host_mxcsr_mask() -> u32 {
    static MASK: LazyLock<u32> = LazyLock::new(|| {
        #[repr(C, align(16))]
        struct Area([u8; 512]);
        let mut area = Area([0; 512]);
        unsafe {
            core::arch::asm!("fxsave [{0}]", in(reg) area.0.as_mut_ptr(), options(nostack));
        }
        match u32::from_le_bytes(area.0[28..32].try_into().unwrap()) {
            0 => 0xFFBF,
            mask => mask,
        }
    });
    *MASK
}

/// Full x87 tag for a non-empty physical register from its contents.
fn x87_tag(value: &[u8; 10]) -> u16 {
    let mantissa = u64::from_le_bytes(value[..8].try_into().unwrap());
    let exponent = u16::from_le_bytes([value[8], value[9]]) & 0x7FFF;
    if exponent == 0x7FFF {
        2
    } else if exponent == 0 {
        if mantissa == 0 {
            1
        } else {
            2
        }
    } else if mantissa >> 63 == 0 {
        2
    } else {
        0
    }
}

fn st_bits(value: &[u8; 10]) -> BitVector {
    let low = u64::from_le_bytes(value[..8].try_into().unwrap());
    let high = u64::from(u16::from_le_bytes([value[8], value[9]]));
    BitVector::from_limbs(80, &[low, high]).unwrap()
}

fn seed_x87(environment: &mut HostEnv, x87: &X87) {
    let physical16 = |cid| RegisterDesc::physical(cid, regmap::ARCH, 16);
    let value16 = |value: u16| BitVector::from_u64(u64::from(value), 16).unwrap();
    let mut tags = 0u16;
    for (physical, value) in x87.st.iter().enumerate() {
        let tag = if x87.ftw & (1 << physical) != 0 {
            x87_tag(value)
        } else {
            3
        };
        tags |= tag << (2 * physical);
        environment.set_register(
            RegisterDesc::physical(regmap::ST_BASE + physical as u32, regmap::ARCH, 80),
            st_bits(value),
        );
    }
    environment.set_register(physical16(regmap::FPCW), value16(x87.fcw));
    environment.set_register(physical16(regmap::FPSW), value16(x87.fsw));
    environment.set_register(
        RegisterDesc::physical(regmap::X87_TOP, regmap::ARCH, 8),
        BitVector::from_u64(x87.top() as u64, 8).unwrap(),
    );
    environment.set_register(physical16(regmap::FPTW), value16(tags));
    environment.set_register(regmap::system(regmap::FPU_OP, 16), value16(x87.fop));
    environment.set_register(
        regmap::system(regmap::FPU_IP, 64),
        BitVector::from_u64(x87.fip, 64).unwrap(),
    );
    environment.set_register(
        regmap::system(regmap::FPU_DP, 64),
        BitVector::from_u64(x87.fdp, 64).unwrap(),
    );
    // No CET shadow stack is active for a compatibility-mode Linux task.
    environment.set_register(
        regmap::system(regmap::SHSTK_ENABLED, 1),
        BitVector::from_u64(0, 1).unwrap(),
    );
    environment.set_register(
        regmap::system(regmap::SSP, 64),
        BitVector::from_u64(0, 64).unwrap(),
    );
    // This CPU deprecates FCS/FDS: they are saved as zero.
    environment.set_register(regmap::system(regmap::FPU_CS, 16), value16(0));
    environment.set_register(regmap::system(regmap::FPU_DS, 16), value16(0));
    // The signal frame restores FIP/FDP with a 64-bit XRSTOR.
    let byte = |value: u64| BitVector::from_u64(value, 8).unwrap();
    environment.set_register(
        regmap::system(regmap::FPU_POINTER_BITS, 8),
        byte(host_profile::FX.fip_bits),
    );
    environment.set_register(regmap::system(regmap::FPU_POINTER_KNOWN_BITS, 8), byte(64));
    environment.set_register(
        regmap::system(regmap::FPU_RESTORE_SSE, 1),
        BitVector::from_u64(1, 1).unwrap(),
    );
    environment.set_register(
        regmap::system(regmap::MXCSR_MASK, 32),
        BitVector::from_u64(u64::from(host_mxcsr_mask()), 32).unwrap(),
    );
}

/// Final x87 state from the environment (FSW with archsem's separate TOP
/// folded into bits 11..13; tags reduced to the FXSAVE abridged form).
fn read_x87(environment: &mut HostEnv, start: &X87) -> X87 {
    let mut read = |register: RegisterDesc| environment.read_register(register).ok();
    let physical = |cid, bits| RegisterDesc::physical(cid, regmap::ARCH, bits);
    let mut out = *start;
    if let Some(value) = read(physical(regmap::FPCW, 16)) {
        out.fcw = value.low_u64() as u16;
    }
    let top = read(physical(regmap::X87_TOP, 3)).map_or(start.top() as u16, |v| v.low_u64() as u16);
    if let Some(value) = read(physical(regmap::FPSW, 16)) {
        out.fsw = (value.low_u64() as u16 & !0x3800) | ((top & 7) << 11);
    }
    if let Some(value) = read(physical(regmap::FPTW, 16)) {
        let tags = value.low_u64();
        out.ftw = (0..8).fold(0u8, |acc, p| {
            if (tags >> (2 * p)) & 3 != 3 {
                acc | (1 << p)
            } else {
                acc
            }
        });
    }
    if let Some(value) = read(regmap::system(regmap::FPU_OP, 16)) {
        out.fop = value.low_u64() as u16 & 0x7FF;
    }
    if let Some(value) = read(regmap::system(regmap::FPU_IP, 64)) {
        out.fip = value.low_u64();
    }
    if let Some(value) = read(regmap::system(regmap::FPU_DP, 64)) {
        out.fdp = value.low_u64();
    }
    for p in 0..8u32 {
        if let Some(value) = read(physical(regmap::ST_BASE + p, 80)) {
            let limbs = value.limbs();
            out.st[p as usize][..8].copy_from_slice(&limbs[0].to_le_bytes());
            let high = limbs.get(1).copied().unwrap_or(0) as u16;
            out.st[p as usize][8..].copy_from_slice(&high.to_le_bytes());
        }
    }
    out
}

fn execute_archsem(bytes: &[u8], start: &State) -> Result<AsemOutcome, AsemError> {
    execute_archsem_in(bytes, start, None)
}

/// Hidden descriptor cache of one segment register: byte-granular limit and
/// VMX-layout access rights (`type | S<<4 | DPL<<5 | P<<7 | AVL<<12 | L<<13 |
/// DB<<14 | G<<15 | unusable<<16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SegCache {
    base: u32,
    limit: u32,
    attr: u32,
}

/// Lift and execute `bytes` from `start`; with `segments`, under the
/// architectural segmentation model with those hidden caches (`ES..GS`),
/// protection enabled and IA-32e mode active (the host runs the guest in
/// compatibility mode), else under the flat model.
fn execute_archsem_in(
    bytes: &[u8],
    start: &State,
    segments: Option<&[SegCache; 6]>,
) -> Result<AsemOutcome, AsemError> {
    let va = u64::from(code_addr());
    let decoded = host_profile::decoder()
        .decode(bytes, va, &decode_context())
        .map_err(|error| AsemError::Refused(format!("decode: {error}")))?;
    let instruction = decoded.instruction;
    let Some(index) = sem_index(instruction.instruction()) else {
        return Err(AsemError::Refused("no semantic index".into()));
    };
    let entry = lookup(X86_SEMANTICS, index)
        .ok_or_else(|| AsemError::Refused("semantic index out of range".into()))?;

    let mut environment = HostEnv::new();
    // The compatibility-mode guest shares the task's OS-managed extended
    // state, including the XFD arming of AMX tile data without permission.
    let xstate = &*host_profile::XSTATE;
    for (cid, value) in [
        (regmap::CR_BASE, 0x8005_0033),
        (
            regmap::CR_BASE + 4,
            0x600 | (u64::from(xstate.osxsave) << 18),
        ),
        (regmap::XCR0, xstate.xcr0),
        (
            regmap::IA32_XFD,
            u64::from(xstate.tiles && !xstate.tile_data) << 18,
        ),
    ] {
        environment.set_register(
            regmap::system(cid, 64),
            BitVector::from_u64(value, 64).unwrap(),
        );
    }
    // The host harness does not enable MPX in its 32-bit guest state.
    environment.set_register(
        regmap::system(regmap::MPX_ENABLED, 1),
        BitVector::zero(1).unwrap(),
    );
    for cid in 0..16u32 {
        let value = start.gpr.get(cid as usize).copied().unwrap_or(0);
        environment.set_register(
            regmap::gpr(cid, 64),
            BitVector::from_u64(u64::from(value), 64).unwrap(),
        );
    }
    for (cid, mask) in [
        (regmap::CF, EFLAGS_CF),
        (regmap::PF, EFLAGS_PF),
        (regmap::AF, EFLAGS_AF),
        (regmap::ZF, EFLAGS_ZF),
        (regmap::SF, EFLAGS_SF),
        (regmap::OF, EFLAGS_OF),
        (regmap::DF, EFLAGS_DF),
    ] {
        environment.set_register(
            regmap::flag(cid),
            BitVector::from_u64(u64::from(start.eflags & mask != 0), 1).unwrap(),
        );
    }
    environment.set_register(
        regmap::system(regmap::RFLAGS_CONTROL, 64),
        BitVector::from_u64(u64::from(start.eflags & !STATUS_MASK), 64).unwrap(),
    );
    for vec in 0..16u32 {
        let mut limbs = [0u64; 4];
        if let Some(bytes) = start.ymm.get(vec as usize) {
            for (limb_index, limb) in limbs.iter_mut().enumerate() {
                let offset = limb_index * 8;
                *limb = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
            }
        }
        environment.set_register(
            RegisterDesc::physical(regmap::VEC_BASE + vec, regmap::ARCH, 256),
            BitVector::from_limbs(256, &limbs).unwrap(),
        );
    }
    environment.set_register(
        RegisterDesc::new(RegisterId::system(regmap::MXCSR, regmap::ARCH), 32),
        BitVector::from_u64(u64::from(start.mxcsr), 32).unwrap(),
    );
    seed_x87(&mut environment, &start.x87);
    for (index, selector) in start.seg.iter().enumerate() {
        environment.set_register(
            regmap::system(regmap::SEG_BASE + index as u32, 16),
            BitVector::from_u64(u64::from(*selector), 16).unwrap(),
        );
    }
    environment
        .inner
        .initialize_memory_bytes(
            AddrSpace::Data,
            &BitVector::from_u64(u64::from(arena_addr()), 32).unwrap(),
            &arena_bytes(),
        )
        .map_err(|error| AsemError::Boundary(format!("arena: {error}")))?;
    if let Some(page) = read_only_page() {
        let len = (page.end - page.start) as usize;
        let mut contents = vec![0u8; len];
        // SAFETY: the page is mapped readable while the probe is installed.
        unsafe { ptr::copy_nonoverlapping(page.start as *const u8, contents.as_mut_ptr(), len) };
        environment
            .inner
            .initialize_memory_bytes(
                AddrSpace::Data,
                &BitVector::from_u64(page.start, 32).unwrap(),
                &contents,
            )
            .map_err(|error| AsemError::Boundary(format!("read-only page: {error}")))?;
    }
    if let Some(caches) = segments {
        let value = |value: u64, bits: u16| BitVector::from_u64(value, bits).unwrap();
        for (index, cache) in caches.iter().enumerate() {
            let base = match index {
                SEG_FS => regmap::system(regmap::FS_BASE, 64),
                SEG_GS => regmap::system(regmap::GS_BASE, 64),
                _ => regmap::system(regmap::SEG_CACHE_BASE + index as u32, 32),
            };
            environment.set_register(base, value(u64::from(cache.base), base.bits));
            environment.set_register(
                regmap::system(regmap::SEG_LIMIT_BASE + index as u32, 32),
                value(u64::from(cache.limit), 32),
            );
            environment.set_register(
                regmap::system(regmap::SEG_ATTR_BASE + index as u32, 32),
                value(u64::from(cache.attr), 32),
            );
        }
        environment.set_register(regmap::system(regmap::A20M, 1), value(0, 1));
        environment.set_register(regmap::system(regmap::EFER_LMA, 1), value(1, 1));
    }

    let emitter = ReferenceEmitter::new(
        &mut environment,
        ReferenceEmitterConfig {
            opaque_expansion: OpaqueExpansion::CRYPTO,
            sequential_atomics: SEQUENTIAL_ATOMICS.with(std::cell::Cell::get),
            ..ReferenceEmitterConfig::default()
        },
    );
    let mut emitter = if segments.is_some() {
        emitter.with_segmentation_model(SegmentationModel::Architectural)
    } else {
        emitter
    };
    let mut arch_state = NoState;
    let insn_va = instruction.address();
    let next_va = instruction.next_address();
    let control = {
        let mut context = prot32_ctx(&mut emitter, &mut arch_state, insn_va, next_va);
        architectura::x86::lift_with_limits(
            &mut context,
            &instruction,
            entry,
            &ResourceLimits::STANDARD,
        )
    };
    if let Err(error) = &control {
        return Err(AsemError::Refused(format!("lift: {error}")));
    }
    let control = expand_static_repeats(
        control,
        &mut emitter,
        &mut arch_state,
        &instruction,
        insn_va,
        next_va,
    );
    let execution = emitter.finish_vm(control);
    if let Err(ReferenceCompletionError::Lift(error)) = &execution.completion {
        return Err(AsemError::Refused(format!("lift: {error}")));
    }
    let (exit_eip, fault) = if let Some((lo, hi)) = environment.unmapped {
        (
            0,
            Some(AsemFault {
                name: "#PF",
                address: Some((lo as u32, hi as u32)),
                error_code: None,
            }),
        )
    } else {
        match &execution.completion {
            Ok(ReferenceCompletion::Control(control)) => match control_exit(control, next_va) {
                Ok(ControlExit::Eip(eip)) => (eip as u32, None),
                Ok(ControlExit::Fault(name)) => (
                    0,
                    Some(AsemFault {
                        name,
                        address: None,
                        error_code: None,
                    }),
                ),
                Err(error) => return Err(AsemError::Boundary(format!("control: {error}"))),
            },
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) => (
                0,
                Some(AsemFault {
                    name: exit.kind.name,
                    address: None,
                    error_code: exit.error_code,
                }),
            ),
            Err(error) => {
                let text = format!("{error}");
                // Declared boundaries name themselves; anything else (width
                // mismatches, malformed programs) is a defect, not a skip.
                return Err(
                    if text.contains("unsupported")
                        || text.contains("boundary")
                        || text.contains("opaque")
                    {
                        AsemError::Boundary(text)
                    } else {
                        AsemError::Failed(text)
                    },
                );
            }
            Ok(other) => return Err(AsemError::Boundary(format!("completion: {other:?}"))),
        }
    };

    let encoding = instruction.instruction().encoding();
    let mut out = *start;
    for delta in &execution.outcome.state_delta.registers {
        apply_register_delta(&mut out, delta, encoding);
    }
    out.eip = exit_eip;
    out.x87 = read_x87(&mut environment, &start.x87);
    // At an architectural exit, the state the fault leaves visible: the
    // committed prefix of a restartable fault (later register writes and
    // stores of the faulting attempt are rolled back).
    let visible_at_exit = match &execution.completion {
        Ok(ReferenceCompletion::ArchitecturalExit(_)) => match &execution.visible_state {
            ArchitecturallyVisibleState::Exact(delta)
            | ArchitecturallyVisibleState::CanonicalPrefix(delta)
            | ArchitecturallyVisibleState::PermittedMemorySubset {
                known_visible: delta,
                ..
            }
            | ArchitecturallyVisibleState::Unsupported {
                boundary: ReferenceVisibilityBoundary::RestartableRollbackRequired,
                known_visible_prefix: delta,
            } => Some(delta),
            _ => None,
        },
        _ => None,
    };
    let fault_state = visible_at_exit.map(|delta| {
        let mut state = *start;
        for register in &delta.registers {
            apply_register_delta(&mut state, register, encoding);
        }
        state.x87 = out.x87;
        let mut mem = [0xFFu8; WINDOW_LEN];
        let initial = arena_bytes();
        mem.copy_from_slice(&initial[WINDOW_OFF as usize..WINDOW_OFF as usize + WINDOW_LEN]);
        let window = u64::from(arena_addr() + WINDOW_OFF);
        for store in &delta.memory {
            let address = store.address.low_u64();
            let bytes: Vec<u8> = store
                .value
                .limbs()
                .iter()
                .flat_map(|limb| limb.to_le_bytes())
                .take(usize::from(store.request.data_width_bits / 8))
                .collect();
            for (index, byte) in bytes.into_iter().enumerate() {
                let at = address + index as u64;
                if (window..window + WINDOW_LEN as u64).contains(&at) {
                    mem[(at - window) as usize] = byte;
                }
            }
        }
        (state, mem)
    });
    Ok(AsemOutcome {
        state: out,
        fault,
        mem: environment.snapshot_window(),
        used_fp_oracle: environment.fp_requests != 0,
        fault_state,
    })
}

// ---------------------------------------------------------------------------
// Host side: compatibility-mode execution via signal-frame rewriting.

mod host {
    use super::*;

    #[repr(C)]
    struct JmpBuf([u64; 32]);

    unsafe extern "C" {
        #[link_name = "__sigsetjmp"]
        fn sigsetjmp(env: *mut JmpBuf, savemask: i32) -> i32;
        fn siglongjmp(env: *mut JmpBuf, val: i32) -> !;
    }

    const PHASE_IDLE: u32 = 0;
    const PHASE_ENTER: u32 = 1;
    const PHASE_GUEST: u32 = 2;
    const FP_XSTATE_MAGIC1: u32 = 0x4650_5853;
    const FX_FCW: usize = 0;
    const FX_FSW: usize = 2;
    const FX_FTW: usize = 4;
    const FX_FOP: usize = 6;
    const FX_FIP: usize = 8;
    const FX_FDP: usize = 16;
    const FX_MXCSR: usize = 24;
    const FX_ST: usize = 32;
    const FX_XMM: usize = 160;
    const FX_SW_MAGIC: usize = 464;
    const XSAVE_HEADER_BV: usize = 512;
    const XSAVE_YMM_HI: usize = 576;
    const UC_SIGCONTEXT_SS: libc::c_ulong = 0x2;
    const UC_STRICT_RESTORE_SS: libc::c_ulong = 0x4;
    const SIGNALS: [i32; 6] = [
        libc::SIGUSR1,
        libc::SIGTRAP,
        libc::SIGSEGV,
        libc::SIGILL,
        libc::SIGFPE,
        libc::SIGBUS,
    ];

    static PHASE: AtomicU32 = AtomicU32::new(PHASE_IDLE);
    static mut JMP_BUF: MaybeUninit<JmpBuf> = MaybeUninit::uninit();
    static mut ENTRY: State = State::ZERO;
    static mut ENTRY_EIP: u32 = 0;
    static mut EXIT: HostExit = HostExit::EMPTY;
    /// DS, ES, FS, GS of the host context around a guest run.
    static mut SAVED_SELECTORS: [u16; 4] = [0; 4];
    static mut OLD_ACTIONS: MaybeUninit<[libc::sigaction; 6]> = MaybeUninit::uninit();
    static mut HAVE_YMM_FRAME: bool = true;

    unsafe fn restore_selectors() {
        unsafe {
            let [ds, es, _, gs] = ptr::read_volatile(ptr::addr_of!(SAVED_SELECTORS));
            load_ds_es_gs(ds, es, gs);
            // A guest stack segment from the LDT survives delivery of the
            // trap signal when it is a valid writable data segment.
            core::arch::asm!(
                "mov ss, {0:x}",
                in(reg) USER_DS,
                options(nostack, preserves_flags),
            );
        }
    }

    #[derive(Clone, Copy)]
    pub struct HostExit {
        pub state: State,
        pub sig: i32,
        pub rip: u64,
        pub si_addr: u64,
        /// Exception vector and error code reported in the signal frame.
        pub trapno: u64,
        pub err: u64,
    }

    impl HostExit {
        const EMPTY: Self = Self {
            state: State::ZERO,
            sig: 0,
            rip: 0,
            si_addr: 0,
            trapno: 0,
            err: 0,
        };
    }

    /// DS, ES, FS, GS selectors of the current context.
    pub(super) unsafe fn read_selectors() -> [u16; 4] {
        let ds: u16;
        let es: u16;
        let fs: u16;
        let gs: u16;
        unsafe {
            core::arch::asm!(
                "mov {0:x}, ds",
                "mov {1:x}, es",
                "mov {2:x}, fs",
                "mov {3:x}, gs",
                out(reg) ds,
                out(reg) es,
                out(reg) fs,
                out(reg) gs,
                options(nomem, nostack, preserves_flags),
            );
        }
        [ds, es, fs, gs]
    }

    /// Load DS, ES and GS (FS carries the host TLS and is never changed).
    unsafe fn load_ds_es_gs(ds: u16, es: u16, gs: u16) {
        unsafe {
            core::arch::asm!(
                "mov ds, {0:x}",
                "mov es, {1:x}",
                "mov gs, {2:x}",
                in(reg) ds,
                in(reg) es,
                in(reg) gs,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe fn write_x87(fp: *mut u8, x87: &X87) {
        unsafe {
            ptr::write_unaligned(fp.add(FX_FCW).cast::<u16>(), x87.fcw);
            ptr::write_unaligned(fp.add(FX_FSW).cast::<u16>(), x87.fsw);
            *fp.add(FX_FTW) = x87.ftw;
            ptr::write_unaligned(fp.add(FX_FOP).cast::<u16>(), x87.fop);
            ptr::write_unaligned(fp.add(FX_FIP).cast::<u64>(), x87.fip);
            ptr::write_unaligned(fp.add(FX_FDP).cast::<u64>(), x87.fdp);
            // The image holds ST(i) in logical order.
            let top = x87.top();
            for logical in 0..8 {
                let slot = fp.add(FX_ST + 16 * logical);
                ptr::write_bytes(slot, 0, 16);
                ptr::copy_nonoverlapping(x87.st[(top + logical) & 7].as_ptr(), slot, 10);
            }
        }
    }

    unsafe fn read_x87(fp: *const u8) -> X87 {
        unsafe {
            let mut x87 = X87 {
                fcw: ptr::read_unaligned(fp.add(FX_FCW).cast::<u16>()),
                fsw: ptr::read_unaligned(fp.add(FX_FSW).cast::<u16>()),
                ftw: *fp.add(FX_FTW),
                fop: ptr::read_unaligned(fp.add(FX_FOP).cast::<u16>()) & 0x7FF,
                fip: ptr::read_unaligned(fp.add(FX_FIP).cast::<u64>()),
                fdp: ptr::read_unaligned(fp.add(FX_FDP).cast::<u64>()),
                st: [[0; 10]; 8],
            };
            let top = x87.top();
            for logical in 0..8 {
                ptr::copy_nonoverlapping(
                    fp.add(FX_ST + 16 * logical),
                    x87.st[(top + logical) & 7].as_mut_ptr(),
                    10,
                );
            }
            x87
        }
    }

    unsafe fn enter_guest(uc: *mut libc::ucontext_t) {
        unsafe {
            let entry = ptr::read(ptr::addr_of!(ENTRY));
            let g = &mut (*uc).uc_mcontext.gregs;
            let regs = [
                libc::REG_RAX,
                libc::REG_RCX,
                libc::REG_RDX,
                libc::REG_RBX,
                libc::REG_RSP,
                libc::REG_RBP,
                libc::REG_RSI,
                libc::REG_RDI,
            ];
            for (index, reg) in regs.into_iter().enumerate() {
                g[reg as usize] = i64::from(entry.gpr[index]);
            }
            g[libc::REG_RIP as usize] = i64::from(ptr::read(ptr::addr_of!(ENTRY_EIP)));
            g[libc::REG_EFL as usize] = i64::from(entry.eflags);
            let selectors = ptr::addr_of_mut!(g[libc::REG_CSGSFS as usize]).cast::<u16>();
            *selectors = USER_CS32;
            *selectors.add(3) = entry.seg[SEG_SS];
            (*uc).uc_flags |= UC_SIGCONTEXT_SS | UC_STRICT_RESTORE_SS;
            let fp = (*uc).uc_mcontext.fpregs.cast::<u8>();
            ptr::write_unaligned(fp.add(FX_MXCSR).cast::<u32>(), entry.mxcsr);
            write_x87(fp, &entry.x87);
            for (index, ymm) in entry.ymm.iter().enumerate() {
                ptr::copy_nonoverlapping(ymm.as_ptr(), fp.add(FX_XMM + 16 * index), 16);
            }
            if ptr::read_unaligned(fp.add(FX_SW_MAGIC).cast::<u32>()) == FP_XSTATE_MAGIC1 {
                let bv = fp.add(XSAVE_HEADER_BV).cast::<u64>();
                ptr::write_unaligned(bv, ptr::read_unaligned(bv) | 0x7);
                for (index, ymm) in entry.ymm.iter().enumerate() {
                    ptr::copy_nonoverlapping(
                        ymm.as_ptr().add(16),
                        fp.add(XSAVE_YMM_HI + 16 * index),
                        16,
                    );
                }
            } else {
                HAVE_YMM_FRAME = false;
            }
        }
    }

    unsafe fn snapshot_guest(sig: i32, info: *mut libc::siginfo_t, uc: *mut libc::ucontext_t) {
        unsafe {
            let g = &(*uc).uc_mcontext.gregs;
            let mut state = State::ZERO;
            let regs = [
                libc::REG_RAX,
                libc::REG_RCX,
                libc::REG_RDX,
                libc::REG_RBX,
                libc::REG_RSP,
                libc::REG_RBP,
                libc::REG_RSI,
                libc::REG_RDI,
            ];
            for (index, reg) in regs.into_iter().enumerate() {
                state.gpr[index] = g[reg as usize] as u32;
            }
            state.eflags = g[libc::REG_EFL as usize] as u32;
            let selectors = ptr::addr_of!(g[libc::REG_CSGSFS as usize]).cast::<u16>();
            state.seg[SEG_CS] = *selectors;
            state.seg[SEG_SS] = *selectors.add(3);
            // The kernel leaves DS/ES/FS/GS untouched on 64-bit signal delivery.
            let [ds, es, fs, gs] = read_selectors();
            state.seg[SEG_DS] = ds;
            state.seg[SEG_ES] = es;
            state.seg[SEG_FS] = fs;
            state.seg[SEG_GS] = gs;
            let fp = (*uc).uc_mcontext.fpregs.cast::<u8>();
            state.mxcsr = ptr::read_unaligned(fp.add(FX_MXCSR).cast::<u32>());
            let xsave = ptr::read_unaligned(fp.add(FX_SW_MAGIC).cast::<u32>()) == FP_XSTATE_MAGIC1;
            let bv = if xsave {
                ptr::read_unaligned(fp.add(XSAVE_HEADER_BV).cast::<u64>())
            } else {
                0x3
            };
            state.x87 = if bv & 0x1 != 0 {
                read_x87(fp)
            } else {
                X87::INIT
            };
            for (index, ymm) in state.ymm.iter_mut().enumerate() {
                if bv & 0x2 != 0 {
                    ptr::copy_nonoverlapping(fp.add(FX_XMM + 16 * index), ymm.as_mut_ptr(), 16);
                }
                if bv & 0x4 != 0 {
                    ptr::copy_nonoverlapping(
                        fp.add(XSAVE_YMM_HI + 16 * index),
                        ymm.as_mut_ptr().add(16),
                        16,
                    );
                }
            }
            let exit = HostExit {
                state,
                sig,
                rip: g[libc::REG_RIP as usize] as u64,
                si_addr: (*info).si_addr() as u64,
                trapno: g[libc::REG_TRAPNO as usize] as u64,
                err: g[libc::REG_ERR as usize] as u64,
            };
            ptr::write(ptr::addr_of_mut!(EXIT), exit);
        }
    }

    extern "C" fn handler(sig: i32, info: *mut libc::siginfo_t, uctx: *mut libc::c_void) {
        unsafe {
            let uc = uctx.cast::<libc::ucontext_t>();
            match PHASE.load(Ordering::SeqCst) {
                PHASE_ENTER if sig == libc::SIGUSR1 => {
                    enter_guest(uc);
                    PHASE.store(PHASE_GUEST, Ordering::SeqCst);
                }
                PHASE_GUEST => {
                    snapshot_guest(sig, info, uc);
                    PHASE.store(PHASE_IDLE, Ordering::SeqCst);
                    siglongjmp(ptr::addr_of_mut!(JMP_BUF).cast(), 1);
                }
                _ => {
                    let msg = b"x86_host_cpu_fuzz_32: unexpected signal outside the guest\n";
                    libc::write(2, msg.as_ptr().cast(), msg.len());
                    libc::_exit(101);
                }
            }
        }
    }

    /// Per-thread signal stack owned by a thread-local; it is unregistered
    /// before its buffer is freed.
    struct AltStack {
        buffer: Vec<u8>,
    }

    impl AltStack {
        fn install() -> Self {
            let mut buffer = vec![0u8; 1 << 18];
            let mut ss: libc::stack_t = unsafe { MaybeUninit::zeroed().assume_init() };
            ss.ss_sp = buffer.as_mut_ptr().cast();
            ss.ss_size = buffer.len();
            assert_eq!(unsafe { libc::sigaltstack(&ss, ptr::null_mut()) }, 0);
            Self { buffer }
        }
    }

    impl Drop for AltStack {
        fn drop(&mut self) {
            let mut ss: libc::stack_t = unsafe { MaybeUninit::zeroed().assume_init() };
            ss.ss_flags = libc::SS_DISABLE;
            let mut current: libc::stack_t = unsafe { MaybeUninit::zeroed().assume_init() };
            unsafe {
                libc::sigaltstack(ptr::null(), &mut current);
                if current.ss_sp == self.buffer.as_mut_ptr().cast() {
                    libc::sigaltstack(&ss, ptr::null_mut());
                }
            }
        }
    }

    thread_local! {
        static ALTSTACK: std::cell::RefCell<Option<AltStack>> = const { std::cell::RefCell::new(None) };
    }

    fn ensure_altstack() {
        ALTSTACK.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.is_none() {
                *slot = Some(AltStack::install());
            }
        });
    }

    unsafe fn install_handlers() {
        unsafe {
            let mut fresh: libc::sigaction = MaybeUninit::zeroed().assume_init();
            fresh.sa_sigaction = handler as *const () as usize;
            fresh.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_NODEFER;
            libc::sigemptyset(&mut fresh.sa_mask);
            let old = ptr::addr_of_mut!(OLD_ACTIONS).cast::<libc::sigaction>();
            for (index, sig) in SIGNALS.into_iter().enumerate() {
                assert_eq!(libc::sigaction(sig, &fresh, old.add(index)), 0);
            }
        }
    }

    unsafe fn restore_handlers() {
        unsafe {
            let old = ptr::addr_of!(OLD_ACTIONS).cast::<libc::sigaction>();
            for (index, sig) in SIGNALS.into_iter().enumerate() {
                libc::sigaction(sig, old.add(index), ptr::null_mut());
            }
        }
    }

    /// Run `bytes` at the guest code address in 32-bit compatibility mode from
    /// `start` (DS, ES, GS loaded from 64-bit code and SS installed by the
    /// entry `sigreturn`, all from `start.seg`) and return the trapped state.
    pub fn execute(bytes: &[u8], start: &State) -> HostExit {
        assert!(bytes.len() <= 15);
        ensure_altstack();
        unsafe {
            let code = code_ptr();
            ptr::write_bytes(code, 0xCC, CODE_LEN);
            ptr::copy_nonoverlapping(bytes.as_ptr(), code, bytes.len());
            ptr::write(ptr::addr_of_mut!(ENTRY), *start);
            ptr::write(ptr::addr_of_mut!(ENTRY_EIP), code_addr());
            install_handlers();
            ptr::write_volatile(ptr::addr_of_mut!(SAVED_SELECTORS), read_selectors());
            load_ds_es_gs(start.seg[SEG_DS], start.seg[SEG_ES], start.seg[SEG_GS]);
            PHASE.store(PHASE_ENTER, Ordering::SeqCst);
            if sigsetjmp(ptr::addr_of_mut!(JMP_BUF).cast(), 1) == 0 {
                libc::raise(libc::SIGUSR1);
                // The entry handler redirects sigreturn into the guest; the
                // guest always leaves through the trap handler's siglongjmp.
                restore_selectors();
                PHASE.store(PHASE_IDLE, Ordering::SeqCst);
                restore_handlers();
                panic!("compatibility-mode entry handler did not run");
            }
            restore_selectors();
            restore_handlers();
            assert!(
                ptr::read_volatile(ptr::addr_of!(HAVE_YMM_FRAME)),
                "signal frame lacks the XSAVE extension; YMM state cannot be injected"
            );
            ptr::read_volatile(ptr::addr_of!(EXIT))
        }
    }
}

// ---------------------------------------------------------------------------
// Comparison.

#[derive(Debug)]
enum HostOutcome {
    /// The instruction completed; `state.eip` is the exit EIP.
    Exit(Box<State>),
    /// The instruction faulted (signal reported at the instruction address).
    Fault { sig: i32, si_addr: u64 },
    /// #UD.
    Undefined,
    /// A signal the harness cannot classify.
    Unexpected { sig: i32, rip: u64 },
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} eip={:08x}", self.summary(), self.eip)
    }
}

fn classify_host(exit: host::HostExit) -> HostOutcome {
    let start = u64::from(code_addr());
    let page_end = start + CODE_LEN as u64;
    let mut state = exit.state;
    match exit.sig {
        libc::SIGTRAP => {
            let int3 = exit.rip.wrapping_sub(1);
            if int3 >= start && int3 < page_end {
                state.eip = int3 as u32;
                HostOutcome::Exit(Box::new(state))
            } else {
                HostOutcome::Unexpected {
                    sig: exit.sig,
                    rip: exit.rip,
                }
            }
        }
        libc::SIGILL if exit.rip == start => HostOutcome::Undefined,
        _ if exit.rip == start => HostOutcome::Fault {
            sig: exit.sig,
            si_addr: exit.si_addr,
        },
        libc::SIGSEGV if exit.rip < start || exit.rip >= page_end => {
            // Instruction-fetch fault at a transfer target outside the page.
            state.eip = exit.rip as u32;
            HostOutcome::Exit(Box::new(state))
        }
        _ => HostOutcome::Unexpected {
            sig: exit.sig,
            rip: exit.rip,
        },
    }
}

/// Linear range of a MASKMOVQ/(V)MASKMOVDQU destination. The SDM leaves it
/// implementation-specific whether bytes with a zero mask bit are accessed
/// for fault purposes, so a host fault anywhere in the destination matches an
/// archsem `#PF` raised by the selected bytes.
fn masked_store_operand(instr: &Instruction, start: &State) -> Option<std::ops::Range<u64>> {
    let size = match instr.mnemonic() {
        Mnemonic::Maskmovq => 8,
        Mnemonic::Maskmovdqu | Mnemonic::Vmaskmovdqu => 16,
        _ => return None,
    };
    let base = if (0..instr.op_count()).any(|i| instr.op_kind(i) == OpKind::MemorySegDI) {
        u64::from(start.gpr[EDI] & 0xFFFF)
    } else {
        u64::from(start.gpr[EDI])
    };
    Some(base..base + size)
}

fn expected_signal(fault: &str) -> Option<i32> {
    Some(match fault {
        "#DE" => libc::SIGFPE,
        "#BR" | "#GP" | "#PF" | "#OF" | "#NP" => libc::SIGSEGV,
        "#SS" | "#AC" => libc::SIGBUS,
        "#UD" => libc::SIGILL,
        "#XM" | "#MF" => libc::SIGFPE,
        _ => return None,
    })
}

fn signal_name(sig: i32) -> &'static str {
    match sig {
        libc::SIGSEGV => "SIGSEGV",
        libc::SIGBUS => "SIGBUS",
        libc::SIGFPE => "SIGFPE",
        libc::SIGILL => "SIGILL",
        libc::SIGTRAP => "SIGTRAP",
        _ => "signal",
    }
}

fn ymm_equal(host: &[u8; 32], asem: &[u8; 32], elem: Option<usize>) -> bool {
    if host == asem {
        return true;
    }
    let Some(elem) = elem else {
        return false;
    };
    host.chunks(elem).zip(asem.chunks(elem)).all(|(h, a)| {
        if h == a {
            return true;
        }
        match elem {
            4 => {
                f32::from_bits(u32::from_le_bytes(h.try_into().unwrap())).is_nan()
                    && f32::from_bits(u32::from_le_bytes(a.try_into().unwrap())).is_nan()
            }
            8 => {
                f64::from_bits(u64::from_le_bytes(h.try_into().unwrap())).is_nan()
                    && f64::from_bits(u64::from_le_bytes(a.try_into().unwrap())).is_nan()
            }
            _ => false,
        }
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn diff_window(host: &[u8; WINDOW_LEN], asem: &[u8; WINDOW_LEN]) -> Option<String> {
    let first = host.iter().zip(asem).position(|(h, a)| h != a)?;
    let last = host.iter().zip(asem).rposition(|(h, a)| h != a)?;
    let lo = first & !3;
    let hi = (last | 3) + 1;
    Some(format!(
        "mem[arena+{:#x}..{:#x}]: host={} asem={}",
        WINDOW_OFF as usize + lo,
        WINDOW_OFF as usize + hi,
        hex(&host[lo..hi.min(WINDOW_LEN)]),
        hex(&asem[lo..hi.min(WINDOW_LEN)])
    ))
}

const FSW_C0_C2_C3: u16 = (1 << 8) | (1 << 10) | (1 << 14);

/// Whether FSW C0/C2/C3 are architecturally defined after `instr`: true for
/// non-x87 instructions (preserved), x87 state save/restore/initialise, and
/// the compare/examine/partial-remainder family; the SDM leaves them
/// undefined for the other x87 instructions.
fn x87_condition_codes_defined(instr: &Instruction) -> bool {
    if !instr.cpuid_features().contains(&CpuidFeature::FPU) {
        return true;
    }
    matches!(
        instr.mnemonic(),
        Mnemonic::Fnstenv
            | Mnemonic::Fstenv
            | Mnemonic::Fldenv
            | Mnemonic::Fnsave
            | Mnemonic::Fsave
            | Mnemonic::Frstor
            | Mnemonic::Fninit
            | Mnemonic::Finit
            | Mnemonic::Fnclex
            | Mnemonic::Fclex
            | Mnemonic::Fldcw
            | Mnemonic::Fnstcw
            | Mnemonic::Fstcw
            | Mnemonic::Fnstsw
            | Mnemonic::Fstsw
            | Mnemonic::Fcom
            | Mnemonic::Fcomp
            | Mnemonic::Fcompp
            | Mnemonic::Fucom
            | Mnemonic::Fucomp
            | Mnemonic::Fucompp
            | Mnemonic::Ficom
            | Mnemonic::Ficomp
            | Mnemonic::Ftst
            | Mnemonic::Fxam
            | Mnemonic::Fprem
            | Mnemonic::Fprem1
    )
}

fn compare_x87(instr: &Instruction, host: &X87, asem: &X87) -> Vec<String> {
    let asem = &asem.signal_image();
    let mut diffs = Vec::new();
    let fsw_mask = if x87_condition_codes_defined(instr) {
        u16::MAX
    } else {
        !FSW_C0_C2_C3
    };
    let fields = [
        ("fcw", u64::from(host.fcw), u64::from(asem.fcw)),
        (
            "fsw",
            u64::from(host.fsw & fsw_mask),
            u64::from(asem.fsw & fsw_mask),
        ),
        ("ftw(abridged)", u64::from(host.ftw), u64::from(asem.ftw)),
        ("fop", u64::from(host.fop), u64::from(asem.fop)),
        ("fip", host.fip, asem.fip),
        ("fdp", host.fdp, asem.fdp),
    ];
    for (name, host_value, asem_value) in fields {
        if host_value != asem_value {
            diffs.push(format!(
                "x87 {name}: host={host_value:#x} asem={asem_value:#x}"
            ));
        }
    }
    for physical in 0..8 {
        if host.st[physical] != asem.st[physical] {
            diffs.push(format!(
                "x87 R{physical}: host={} asem={}",
                hex(&host.st[physical]),
                hex(&asem.st[physical])
            ));
        }
    }
    diffs
}

fn compare_states(
    instr: &Instruction,
    host: &State,
    host_mem: &[u8; WINDOW_LEN],
    asem: &AsemOutcome,
) -> Vec<String> {
    let undef = undefined_status_mask(instr);
    let mut diffs = Vec::new();
    for (index, name) in GPR_NAMES.iter().enumerate() {
        if host.gpr[index] != asem.state.gpr[index] {
            diffs.push(format!(
                "{name}: host={:08x} asem={:08x}",
                host.gpr[index], asem.state.gpr[index]
            ));
        }
    }
    let host_flags = host.eflags & STATUS_MASK & !undef;
    let asem_flags = asem.state.eflags & STATUS_MASK & !undef;
    if host_flags != asem_flags {
        diffs.push(format!(
            "eflags: host={host_flags:03x} asem={asem_flags:03x} (undef={undef:03x})"
        ));
    }
    let elem = fp_elem_bytes(instr);
    for vec in 0..8 {
        if !ymm_equal(&host.ymm[vec], &asem.state.ymm[vec], elem) {
            diffs.push(format!(
                "ymm{vec}: host={} asem={}",
                hex(&host.ymm[vec]),
                hex(&asem.state.ymm[vec])
            ));
        }
    }
    let mxcsr_mask = if asem.used_fp_oracle {
        !MXCSR_STATUS
    } else {
        u32::MAX
    };
    if host.mxcsr & mxcsr_mask != asem.state.mxcsr & mxcsr_mask {
        diffs.push(format!(
            "mxcsr: host={:08x} asem={:08x}",
            host.mxcsr, asem.state.mxcsr
        ));
    }
    diffs.extend(compare_x87(instr, &host.x87, &asem.state.x87));
    for (index, name) in SEG_NAMES.iter().enumerate() {
        if host.seg[index] != asem.state.seg[index] {
            diffs.push(format!(
                "{name}: host={:04x} asem={:04x}",
                host.seg[index], asem.state.seg[index]
            ));
        }
    }
    if host.eip != asem.state.eip {
        let base = code_addr();
        diffs.push(format!(
            "exit eip: host={:08x} (code{:+#x}) asem={:08x} (code{:+#x})",
            host.eip,
            i64::from(host.eip) - i64::from(base),
            asem.state.eip,
            i64::from(asem.state.eip) - i64::from(base)
        ));
    }
    if let Some(diff) = diff_window(host_mem, &asem.mem) {
        diffs.push(diff);
    }
    diffs
}

// ---------------------------------------------------------------------------
// Driver.

#[derive(Clone, Debug)]
struct Mismatch {
    category: &'static str,
    code: Code,
    bytes: Vec<u8>,
    start: String,
    detail: String,
}

#[derive(Default, Clone)]
struct CategoryStats {
    cases: u64,
    compared: u64,
    mismatched: u64,
    refused: u64,
    undefined: u64,
    boundary: u64,
    executions: u64,
    fault_executions: u64,
}

#[derive(Default)]
struct Stats {
    categories: BTreeMap<&'static str, CategoryStats>,
    refusals: BTreeMap<String, Vec<Code>>,
    boundaries: BTreeMap<String, Vec<Code>>,
    legacy32: BTreeMap<String, &'static str>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CaseOutcome {
    Compared,
    Mismatch,
    Refused,
    Undefined,
    Boundary,
}

fn reason_key(reason: &str) -> String {
    let mut key: String = reason.chars().take(140).collect();
    if let Some(cut) = key.find(" at ") {
        key.truncate(cut);
    }
    key
}

fn run_case(case: &Case, stats: &mut Stats, mismatches: &mut Vec<Mismatch>) -> CaseOutcome {
    run_case_with(case, stats, mismatches, &|_| {})
}

fn run_case_with(
    case: &Case,
    stats: &mut Stats,
    mismatches: &mut Vec<Mismatch>,
    corrupt: &dyn Fn(&mut AsemOutcome),
) -> CaseOutcome {
    let _guard = DIFF_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let instr = &case.instr;
    let bytes = &case.bytes;
    let mismatch = |start: &State, detail: String| Mismatch {
        category: case.category,
        code: instr.code(),
        bytes: bytes.clone(),
        start: start.summary(),
        detail,
    };
    let states = seed_states(instr);
    let mut outcome = None;
    let mut executions = 0u64;
    let mut fault_executions = 0u64;
    let mut boundary = None;
    for start in &states {
        if is_undefined_result(instr, start) {
            continue;
        }
        prepare_arena(instr, start);
        let asem = match execute_archsem(bytes, start) {
            Ok(mut asem) => {
                corrupt(&mut asem);
                asem
            }
            Err(AsemError::Refused(reason)) => {
                stats
                    .refusals
                    .entry(reason_key(&reason))
                    .or_default()
                    .push(instr.code());
                outcome = Some(CaseOutcome::Refused);
                break;
            }
            Err(AsemError::Boundary(reason)) => {
                boundary.get_or_insert(reason);
                continue;
            }
            Err(AsemError::Failed(reason)) => {
                mismatches.push(mismatch(
                    start,
                    format!("archsem reference execution failed: {reason}"),
                ));
                outcome = Some(CaseOutcome::Mismatch);
                break;
            }
        };
        prepare_arena(instr, start);
        let host_exit = host::execute(bytes, start);
        let host_mem = snapshot_window();
        match classify_host(host_exit) {
            HostOutcome::Undefined => {
                outcome = Some(CaseOutcome::Undefined);
                break;
            }
            HostOutcome::Unexpected { sig, rip } => {
                mismatches.push(mismatch(
                    start,
                    format!(
                        "unclassified host {} at rip={rip:#x} (code={:#x}); archsem {}",
                        signal_name(sig),
                        code_addr(),
                        match asem.fault {
                            Some(fault) => format!("faulted {}", fault.name),
                            None => format!("exited at {:08x}", asem.state.eip),
                        }
                    ),
                ));
                outcome = Some(CaseOutcome::Mismatch);
                break;
            }
            HostOutcome::Fault { sig, si_addr } => match asem.fault {
                Some(fault) => {
                    let signal_ok = expected_signal(fault.name) == Some(sig);
                    let address_ok = match fault.address {
                        Some((lo, hi)) => {
                            (u64::from(lo)..u64::from(hi)).contains(&si_addr)
                                || masked_store_operand(instr, start)
                                    .is_some_and(|range| range.contains(&si_addr))
                        }
                        None => true,
                    };
                    if signal_ok && address_ok {
                        executions += 1;
                        fault_executions += 1;
                    } else {
                        mismatches.push(mismatch(
                            start,
                            format!(
                                "fault differs: host {} si_addr={si_addr:#x}; archsem {} addr={:?}",
                                signal_name(sig),
                                fault.name,
                                fault.address.map(|(lo, hi)| format!("[{lo:#x}, {hi:#x})"))
                            ),
                        ));
                        outcome = Some(CaseOutcome::Mismatch);
                        break;
                    }
                }
                None => {
                    mismatches.push(mismatch(
                        start,
                        format!(
                            "host {} (si_addr={si_addr:#x}) but archsem completed: exit eip={:08x}",
                            signal_name(sig),
                            asem.state.eip
                        ),
                    ));
                    outcome = Some(CaseOutcome::Mismatch);
                    break;
                }
            },
            HostOutcome::Exit(host_state) => {
                if let Some(fault) = asem.fault {
                    mismatches.push(mismatch(
                        start,
                        format!(
                            "archsem faulted {} (addr={:?}) but host completed: exit eip={:08x}",
                            fault.name,
                            fault.address.map(|(lo, hi)| format!("[{lo:#x}, {hi:#x})")),
                            host_state.eip
                        ),
                    ));
                    outcome = Some(CaseOutcome::Mismatch);
                    break;
                }
                let diffs = compare_states(instr, &host_state, &host_mem, &asem);
                if diffs.is_empty() {
                    executions += 1;
                } else {
                    mismatches.push(mismatch(start, diffs.join("; ")));
                    outcome = Some(CaseOutcome::Mismatch);
                    break;
                }
            }
        }
    }
    let outcome = outcome.unwrap_or(if executions > 0 {
        CaseOutcome::Compared
    } else if boundary.is_some() {
        CaseOutcome::Boundary
    } else {
        CaseOutcome::Compared
    });
    if outcome == CaseOutcome::Boundary
        && let Some(reason) = boundary
    {
        stats
            .boundaries
            .entry(reason_key(&reason))
            .or_default()
            .push(instr.code());
    }
    let entry = stats.categories.entry(case.category).or_default();
    entry.cases += 1;
    entry.executions += executions;
    entry.fault_executions += fault_executions;
    match outcome {
        CaseOutcome::Compared => entry.compared += 1,
        CaseOutcome::Mismatch => entry.mismatched += 1,
        CaseOutcome::Refused => entry.refused += 1,
        CaseOutcome::Undefined => entry.undefined += 1,
        CaseOutcome::Boundary => entry.boundary += 1,
    }
    if !instr.code().op_code().mode64() {
        let label = match outcome {
            CaseOutcome::Compared => "compared",
            CaseOutcome::Mismatch => "MISMATCH",
            CaseOutcome::Refused => "refused",
            CaseOutcome::Undefined => "#UD",
            CaseOutcome::Boundary => "boundary",
        };
        let key = format!("{:?}", instr.code());
        let slot = stats.legacy32.entry(key).or_insert(label);
        if label == "MISMATCH" || *slot == "refused" {
            *slot = label;
        }
    }
    outcome
}

fn report(stats: &Stats, mismatches: &[Mismatch]) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{:<10} {:>6} {:>8} {:>8} {:>8} {:>6} {:>8} {:>10} {:>8}\n",
        "category",
        "cases",
        "compared",
        "mismatch",
        "refused",
        "#UD",
        "boundary",
        "executions",
        "faults"
    ));
    let mut total = CategoryStats::default();
    for (name, cat) in &stats.categories {
        out.push_str(&format!(
            "{:<10} {:>6} {:>8} {:>8} {:>8} {:>6} {:>8} {:>10} {:>8}\n",
            name,
            cat.cases,
            cat.compared,
            cat.mismatched,
            cat.refused,
            cat.undefined,
            cat.boundary,
            cat.executions,
            cat.fault_executions
        ));
        total.cases += cat.cases;
        total.compared += cat.compared;
        total.mismatched += cat.mismatched;
        total.refused += cat.refused;
        total.undefined += cat.undefined;
        total.boundary += cat.boundary;
        total.executions += cat.executions;
        total.fault_executions += cat.fault_executions;
    }
    out.push_str(&format!(
        "{:<10} {:>6} {:>8} {:>8} {:>8} {:>6} {:>8} {:>10} {:>8}\n",
        "TOTAL",
        total.cases,
        total.compared,
        total.mismatched,
        total.refused,
        total.undefined,
        total.boundary,
        total.executions,
        total.fault_executions
    ));
    out.push_str("\n32-bit-only codes:\n");
    for (code, label) in &stats.legacy32 {
        out.push_str(&format!("  {code} {label}\n"));
    }
    out.push_str("\nrefusal reasons:\n");
    for (reason, codes) in &stats.refusals {
        let mut names: Vec<String> = codes.iter().map(|c| format!("{c:?}")).collect();
        names.sort();
        names.dedup();
        out.push_str(&format!(
            "  [{}] {reason}: {}\n",
            codes.len(),
            names.join(" ")
        ));
    }
    out.push_str("\nboundary reasons:\n");
    for (reason, codes) in &stats.boundaries {
        let mut names: Vec<String> = codes.iter().map(|c| format!("{c:?}")).collect();
        names.sort();
        names.dedup();
        out.push_str(&format!(
            "  [{}] {reason}: {}\n",
            codes.len(),
            names.join(" ")
        ));
    }
    out.push_str(&format!("\nmismatches: {}\n", mismatches.len()));
    for item in mismatches {
        out.push_str(&format!(
            "MISMATCH [{}] {:?} {} | start {} | {}\n",
            item.category,
            item.code,
            hex(&item.bytes),
            item.start,
            item.detail
        ));
    }
    out
}

fn run_corpus(cases: &[Case]) -> (Stats, Vec<Mismatch>) {
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    for case in cases {
        run_case(case, &mut stats, &mut mismatches);
    }
    (stats, mismatches)
}

// A 32-bit segment push can overwrite two or four bytes of its stack slot.
const PUSH_SREG_ZERO_FILL_KEY: u64 = 8601;
static PUSH_SREG_ZERO_FILL: LazyLock<bool> = LazyLock::new(|| {
    let _guard = DIFF_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut start = fill_state(0, 0);
    let stack = map_low(4096, libc::PROT_READ | libc::PROT_WRITE);
    start.gpr[ESP] = stack as u32 + 4096;
    // PUSH 0x1234fedc; POP EAX; PUSH DS; POP EAX.
    let exit = host::execute(&[0x68, 0xdc, 0xfe, 0x34, 0x12, 0x58, 0x1e, 0x58], &start);
    assert_eq!(unsafe { libc::munmap(stack as *mut libc::c_void, 4096) }, 0);
    let HostOutcome::Exit(state) = classify_host(exit) else {
        panic!("segment push probe did not complete");
    };
    assert_eq!(state.gpr[ESP], start.gpr[ESP]);
    assert_eq!(state.gpr[EAX] as u16, start.seg[SEG_DS]);
    match state.gpr[EAX] >> 16 {
        0 => true,
        0x1234 => false,
        other => panic!("unexpected upper half of segment push: {other:#x}"),
    }
});

fn require_host() {
    assert!(
        std::is_x86_feature_detected!("avx"),
        "the compatibility-mode harness injects YMM state; this host must implement AVX"
    );
    LazyLock::force(&PUSH_SREG_ZERO_FILL);
}

/// SHLD/SHRD at every width, register and memory destination (all address
/// forms), imm8 and CL counts, including every CL count 0..=63.
#[test]
fn double_shifts_match_the_host_cpu_in_compatibility_mode() {
    require_host();
    let cases: Vec<Case> = catalog_cases()
        .into_iter()
        .filter(|case| matches!(case.instr.mnemonic(), Mnemonic::Shld | Mnemonic::Shrd))
        .collect();
    let codes: std::collections::BTreeSet<_> = cases.iter().map(|case| case.instr.code()).collect();
    let (stats, mismatches) = run_corpus(&cases);
    let text = report(&stats, &mismatches);
    let summary_end = text.find("\n32-bit-only codes:").unwrap_or(text.len());
    eprintln!(
        "SHLD/SHRD: {} cases, {} codes\n{}",
        cases.len(),
        codes.len(),
        &text[..summary_end]
    );
    for item in mismatches.iter().take(16) {
        eprintln!(
            "MISMATCH {:?} {} | {} | {}",
            item.code,
            hex(&item.bytes),
            item.start,
            item.detail
        );
    }
    assert!(
        mismatches.is_empty(),
        "{} SHLD/SHRD mismatches",
        mismatches.len()
    );
    // SHLD/SHRD rm16 and rm32, imm8 and CL (the rm64 codes are 64-bit only).
    assert_eq!(codes.len(), 8, "every SHLD/SHRD code: {codes:?}");
    for category in ["reg", "mem", "mem-disp", "addr16"] {
        let cat = stats.categories.get(category).cloned().unwrap_or_default();
        assert!(
            cat.compared > 0,
            "SHLD/SHRD {category} produced no comparisons"
        );
    }
    let overshift = cases
        .iter()
        .flat_map(|case| {
            seed_states(&case.instr)
                .into_iter()
                .filter(|start| is_undefined_result(&case.instr, start))
        })
        .count();
    assert!(overshift > 0, "the 16-bit overshift was never reached");
}

/// The x87/SSE state images through their default exact routes in
/// compatibility mode: FNSTENV, FLDENV, FNSAVE, FRSTOR (14/28 and 94/108
/// bytes), FXSAVE and FXRSTOR in every catalog address form, with the
/// implementation choices bound to `INTEL_CORE_POLICY`. The written image
/// (memory window) and the restored x87/MXCSR/XMM state must match the CPU
/// exactly. (FSTENV/FSAVE decode as WAIT plus the non-waiting form.)
#[test]
fn x87_state_images_match_the_host_cpu_in_compatibility_mode() {
    require_host();
    const IMAGES: [Mnemonic; 6] = [
        Mnemonic::Fnstenv,
        Mnemonic::Fldenv,
        Mnemonic::Fnsave,
        Mnemonic::Frstor,
        Mnemonic::Fxsave,
        Mnemonic::Fxrstor,
    ];
    let cases: Vec<Case> = catalog_cases()
        .into_iter()
        .filter(|case| IMAGES.contains(&case.instr.mnemonic()))
        .collect();
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let mut compared: BTreeMap<String, u64> = BTreeMap::new();
    let total = |stats: &Stats| {
        stats
            .categories
            .values()
            .map(|cat| cat.compared)
            .sum::<u64>()
    };
    for case in &cases {
        let before = total(&stats);
        run_case(case, &mut stats, &mut mismatches);
        *compared
            .entry(format!("{:?}", case.instr.mnemonic()))
            .or_default() += total(&stats) - before;
    }
    let text = report(&stats, &mismatches);
    let summary_end = text.find("\n32-bit-only codes:").unwrap_or(text.len());
    eprintln!(
        "x87 image sweep: {} cases, compared={compared:?}\n{}",
        cases.len(),
        &text[..summary_end]
    );
    for item in mismatches.iter().take(16) {
        eprintln!(
            "MISMATCH {:?} {} | {} | {}",
            item.code,
            hex(&item.bytes),
            item.start,
            item.detail
        );
    }
    assert!(
        mismatches.is_empty(),
        "{} x87 image mismatches",
        mismatches.len()
    );
    for mnemonic in IMAGES {
        let name = format!("{mnemonic:?}");
        assert!(
            compared.get(&name).is_some_and(|&count| count > 0),
            "{name} was never compared: {compared:?}"
        );
    }
}

thread_local! {
    /// Execute atomic events through the reference emitter's
    /// `sequential_atomics` specialization. One host instruction on one
    /// thread, with no other agent touching the arena, is a sequential witness
    /// for the locked access, so the specialization of the single event is
    /// exact. Only the locked-RMW sweep turns this on.
    static SEQUENTIAL_ATOMICS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The locked read-modify-writes in compatibility mode: every LOCK-prefixed
/// memory-destination form of the lock-capable rows, plus the implicitly
/// locked memory XCHG, in every catalog address form. Each lifts to one
/// first-class atomic event, executed under `sequential_atomics`.
#[test]
fn locked_rmw_semantics_match_the_host_cpu_in_compatibility_mode() {
    require_host();
    let lockable = |mnemonic: Mnemonic| {
        matches!(
            mnemonic,
            Mnemonic::Add
                | Mnemonic::Adc
                | Mnemonic::And
                | Mnemonic::Or
                | Mnemonic::Sbb
                | Mnemonic::Sub
                | Mnemonic::Xor
                | Mnemonic::Inc
                | Mnemonic::Dec
                | Mnemonic::Neg
                | Mnemonic::Not
                | Mnemonic::Btc
                | Mnemonic::Btr
                | Mnemonic::Bts
                | Mnemonic::Xadd
                | Mnemonic::Xchg
                | Mnemonic::Cmpxchg
                | Mnemonic::Cmpxchg8b
        )
    };
    let mut cases = Vec::new();
    for case in catalog_cases() {
        let mnemonic = case.instr.mnemonic();
        if !lockable(mnemonic) || case.instr.op0_kind() != OpKind::Memory {
            continue;
        }
        if mnemonic == Mnemonic::Xchg {
            // Implicitly locked: no prefix to add.
            cases.push(case);
            continue;
        }
        let mut locked = case.instr;
        locked.set_has_lock_prefix(true);
        let Some(bytes) = encode_at(&locked, u64::from(code_addr())) else {
            continue;
        };
        let Some(decoded) = decode_at_guest(&bytes) else {
            continue;
        };
        if decoded.code() != case.instr.code() || !decoded.has_lock_prefix() {
            continue;
        }
        cases.push(Case {
            instr: decoded,
            bytes,
            category: case.category,
        });
    }
    let mnemonics: std::collections::BTreeSet<_> = cases
        .iter()
        .map(|case| format!("{:?}", case.instr.mnemonic()))
        .collect();
    for expected in ["Add", "Xchg", "Xadd", "Cmpxchg", "Cmpxchg8b", "Bts", "Neg"] {
        assert!(
            mnemonics.contains(expected),
            "{expected} missing from {mnemonics:?}"
        );
    }

    SEQUENTIAL_ATOMICS.with(|cell| cell.set(true));
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let mut refused = Vec::new();
    for case in &cases {
        match run_case(case, &mut stats, &mut mismatches) {
            CaseOutcome::Refused | CaseOutcome::Boundary => {
                refused.push(format!("{:?} {}", case.instr.code(), hex(&case.bytes)));
            }
            _ => {}
        }
    }
    SEQUENTIAL_ATOMICS.with(|cell| cell.set(false));
    let text = report(&stats, &mismatches);
    let summary_end = text.find("\n32-bit-only codes:").unwrap_or(text.len());
    eprintln!(
        "locked RMW (compat): {} cases\n{}",
        cases.len(),
        &text[..summary_end]
    );
    for item in mismatches.iter().take(16) {
        eprintln!(
            "MISMATCH {:?} {} | {} | {}",
            item.code,
            hex(&item.bytes),
            item.start,
            item.detail
        );
    }
    for item in refused.iter().take(16) {
        eprintln!("REFUSED {item}");
    }
    assert!(
        mismatches.is_empty(),
        "{} locked-RMW mismatches",
        mismatches.len()
    );
    assert!(
        refused.is_empty(),
        "{} locked forms refused or crossed a boundary",
        refused.len()
    );
    let compared: u64 = stats.categories.values().map(|cat| cat.compared).sum();
    assert!(
        compared as usize >= cases.len(),
        "compared {compared} of {} cases",
        cases.len()
    );
}

/// Write-permission checks against a read-only page next to the arena: the
/// final stack-top probe of ENTER (Intel, key 8850) and the bytes FXSAVE and
/// FNSTENV/FNSAVE leave unwritten (or write under a reserved-fill choice)
/// fault on the host as a store would, though nothing is written there.
/// archsem's write probes (`probe_write`) must raise the same `#PF` at an
/// address inside the read-only page, and a faulting FXSAVE/FNSTENV/FNSAVE
/// leaves the writable arena unchanged on the host.
#[test]
fn write_probes_of_a_read_only_page_match_the_host_cpu_in_compatibility_mode() {
    require_host();
    let _guard = DIFF_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let arena = u64::from(arena_addr());
    let below = arena - 0x1000;
    let above = arena + ARENA_LEN as u64;
    // (bytes, read-only page, EDI override, image instruction)
    let cases: [(&[u8], u64, Option<u64>, bool); 7] = [
        // enter 0x400, 0 / enter 0x400, 1 / o16 enter 0x400, 0: the final
        // stack top lies 0x24.. bytes below the arena.
        (&[0xC8, 0x00, 0x04, 0x00], below, None, false),
        (&[0xC8, 0x00, 0x04, 0x01], below, None, false),
        (&[0x66, 0xC8, 0x00, 0x04, 0x00], below, None, false),
        // fxsave [edi]: bytes 464..511 (never written) on the read-only page.
        (&[0x0F, 0xAE, 0x07], above, Some(above - 464), true),
        // fxsave [edi]: rows 416..511 on the read-only page.
        (&[0x0F, 0xAE, 0x07], above, Some(above - 416), true),
        // fnstenv [edi] / fnsave [edi]: the reserved FDS half (bytes 26..27)
        // and beyond on the read-only page.
        (&[0xD9, 0x37], above, Some(above - 26), true),
        (&[0xDD, 0x37], above, Some(above - 26), true),
    ];
    let mut mismatches = Vec::new();
    let mut compared = 0;
    for (bytes, page, edi, image) in cases {
        let instr = decode_at_guest(bytes).expect("decodes");
        for mut start in seed_states(&instr).into_iter().take(3) {
            if let Some(edi) = edi {
                start.gpr[EDI] = edi as u32;
            }
            let case = format!("{} edi={:#x}", hex(bytes), start.gpr[EDI]);
            set_read_only_page(Some(page));
            prepare_arena(&instr, &start);
            let asem = execute_archsem(bytes, &start);
            prepare_arena(&instr, &start);
            let before = arena_bytes();
            let host = classify_host(host::execute(bytes, &start));
            let after = arena_bytes();
            set_read_only_page(None);
            let asem = match asem {
                Ok(asem) => asem,
                Err(AsemError::Refused(reason) | AsemError::Boundary(reason))
                | Err(AsemError::Failed(reason)) => {
                    mismatches.push(format!("{case}: archsem {reason}"));
                    continue;
                }
            };
            match (host, asem.fault) {
                (HostOutcome::Fault { sig, si_addr }, Some(fault))
                    if sig == libc::SIGSEGV
                        && fault.name == "#PF"
                        && (page..page + 0x1000).contains(&si_addr)
                        && fault.address.is_some_and(|(lo, hi)| {
                            (u64::from(lo)..u64::from(hi)).contains(&si_addr)
                        }) =>
                {
                    if image && before != after {
                        mismatches
                            .push(format!("{case}: the host wrote the arena before faulting"));
                    } else {
                        compared += 1;
                    }
                }
                (host, fault) => mismatches.push(format!(
                    "{case}: host {host:?}, archsem {:?}",
                    fault.map(|fault| (fault.name, fault.address))
                )),
            }
        }
    }
    for item in &mismatches {
        eprintln!("MISMATCH {item}");
    }
    assert!(
        mismatches.is_empty(),
        "{} read-only page mismatches",
        mismatches.len()
    );
    assert!(compared >= 7, "compared {compared} cases");
}

#[test]
fn compat_mode_trampoline_executes_32bit_code() {
    require_host();
    let _guard = DIFF_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    // 0x48 is `DEC EAX` in 32-bit mode (a REX prefix in 64-bit mode).
    let mut start = fill_state(0x0123_4567_89AB_CDEF, 0);
    let empty = Instruction::default();
    bind_state(&empty, &mut start);
    start.gpr[EAX] = 0x8000_0000;
    fill_arena_pattern();
    let HostOutcome::Exit(state) = classify_host(host::execute(&[0x48], &start)) else {
        panic!("DEC EAX did not complete in compatibility mode");
    };
    assert_eq!(state.gpr[EAX], 0x7FFF_FFFF);
    assert_eq!(state.eflags & EFLAGS_OF, EFLAGS_OF);
    assert_eq!(state.eip, code_addr() + 1);
    assert_eq!(state.seg[SEG_CS], USER_CS32);
    assert_eq!(state.seg[SEG_SS], USER_DS);
    assert_eq!(state.seg[SEG_DS], USER_DS);
    assert_eq!(state.ymm, start.ymm, "YMM injection must round-trip");
    assert!(
        state.x87 == start.x87.signal_image(),
        "x87 injection must round-trip"
    );
    assert_eq!(state.gpr[ESP], start.gpr[ESP]);
    // PUSH EAX; the 32-bit slot lands in the arena.
    start.gpr[EAX] = 0xDEAD_BEEF;
    fill_arena_pattern();
    let HostOutcome::Exit(state) = classify_host(host::execute(&[0x50], &start)) else {
        panic!("PUSH EAX did not complete in compatibility mode");
    };
    assert_eq!(state.gpr[ESP], start.gpr[ESP] - 4);
    let window = snapshot_window();
    let slot = (STACK_TOP_OFF - 4 - WINDOW_OFF) as usize;
    assert_eq!(&window[slot..slot + 4], &0xDEAD_BEEFu32.to_le_bytes());
}

#[test]
fn harness_reports_a_corrupted_archsem_result() {
    require_host();
    let bytes = [0x01, 0xD8]; // add eax, ebx
    let case = Case {
        instr: decode_at_guest(&bytes).expect("add eax, ebx"),
        bytes: bytes.to_vec(),
        category: "selftest",
    };
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    assert_eq!(
        run_case(&case, &mut stats, &mut mismatches),
        CaseOutcome::Compared,
        "{mismatches:?}"
    );
    for corrupt in [
        (|asem: &mut AsemOutcome| asem.state.gpr[EAX] ^= 1) as fn(&mut AsemOutcome),
        |asem| asem.state.eflags ^= EFLAGS_ZF,
        |asem| asem.state.ymm[7][31] ^= 0x80,
        |asem| asem.state.eip += 1,
        |asem| asem.mem[WINDOW_LEN - 1] ^= 1,
        |asem| asem.state.seg[SEG_DS] ^= 4,
        |asem| asem.state.x87.st[5][9] ^= 0x40,
        |asem| asem.state.x87.fcw ^= 1,
    ] {
        let mut mismatches = Vec::new();
        assert_eq!(
            run_case_with(&case, &mut stats, &mut mismatches, &corrupt),
            CaseOutcome::Mismatch
        );
        assert_eq!(mismatches.len(), 1);
    }

    // A pending x87 exception makes its IP observable in the signal frame
    // even on CPUs that save zero pointers while FSW.ES is clear.
    let _guard = DIFF_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut start = fill_state(0, 0);
    bind_state(&case.instr, &mut start);
    start.x87.fcw &= !1;
    start.x87.fsw |= 0x8081;
    let HostOutcome::Exit(host) = classify_host(host::execute(&bytes, &start)) else {
        panic!("ADD EAX, EBX did not complete with a pending x87 exception");
    };
    assert_eq!(host.x87.fip, start.x87.fip);
    assert!(compare_x87(&case.instr, &host.x87, &start.x87).is_empty());
    let mut corrupt = start.x87;
    corrupt.fip ^= 1;
    assert!(compare_x87(&case.instr, &host.x87, &corrupt)
        .iter()
        .any(|diff| diff.starts_with("x87 fip:")));
}

#[test]
fn prot32_semantics_match_the_host_cpu_in_compatibility_mode() {
    require_host();
    let mut cases = catalog_cases();
    let iterations = std::env::var("ARCHSEM_HOST_FUZZ_ITERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4096usize);
    let mut seed = 0x32C0_FFEE_1234_5678;
    for _ in 0..iterations {
        let bytes = random_bytes(&mut seed, 15);
        if let Some(case) = fuzz_bytes_case(&bytes) {
            cases.push(case);
        }
    }
    eprintln!("prot32 host differential: {} cases", cases.len());
    let (stats, mismatches) = run_corpus(&cases);
    let text = report(&stats, &mismatches);
    if let Ok(path) = std::env::var("ARCHSEM_PROT32_MISMATCH_OUT") {
        std::fs::write(&path, &text).expect("write mismatch inventory");
    }
    let summary_end = text.find("\n32-bit-only codes:").unwrap_or(text.len());
    eprintln!("{}", &text[..summary_end]);
    for item in mismatches.iter().take(40) {
        eprintln!(
            "MISMATCH [{}] {:?} {} | start {} | {}",
            item.category,
            item.code,
            hex(&item.bytes),
            item.start,
            item.detail
        );
    }
    let compared: u64 = stats.categories.values().map(|cat| cat.compared).sum();
    assert!(
        compared > 500,
        "expected a substantial compared corpus, got {compared}"
    );
    for required in [
        "reg",
        "mem",
        "addr16",
        "string",
        "rep",
        "stack",
        "branch",
        "legacy32",
        "high8",
        "vector",
        "mem-misaligned8",
        "mem-misaligned16",
    ] {
        let cat = stats.categories.get(required).cloned().unwrap_or_default();
        assert!(
            cat.compared + cat.mismatched > 0,
            "category {required} produced no compared encodings"
        );
    }
    // Near JMP and every Jcc have semantic rows: none may be refused.
    let refused_branches: Vec<String> = stats
        .refusals
        .iter()
        .flat_map(|(reason, codes)| codes.iter().map(move |code| (reason, *code)))
        .filter(|(_, code)| {
            let near_jmp = code.mnemonic() == Mnemonic::Jmp
                && !matches!(
                    code,
                    Code::Jmp_ptr1616 | Code::Jmp_ptr1632 | Code::Jmp_m1616 | Code::Jmp_m1632
                );
            let jcc = code.condition_code() != iced_x86::ConditionCode::None
                && code.flow_control() == FlowControl::ConditionalBranch
                && format!("{:?}", code.mnemonic()).starts_with('J');
            near_jmp || jcc
        })
        .map(|(reason, code)| format!("{code:?}: {reason}"))
        .collect();
    assert!(
        refused_branches.is_empty(),
        "near JMP/Jcc refused by archsem: {refused_branches:#?}"
    );
    assert!(
        mismatches.is_empty(),
        "{} PROT32 encodings disagree with the host CPU (first 40 above)",
        mismatches.len()
    );
}

// ---------------------------------------------------------------------------
// LDT segmentation differential (architectural segmentation model).

/// `struct user_desc` of `modify_ldt(2)`.
#[repr(C)]
struct UserDesc {
    entry_number: u32,
    base_addr: u32,
    limit: u32,
    flags: u32,
}

/// `user_desc` flag bits: `seg_32bit`, `contents` = 1 (expand-down data),
/// `read_exec_only`, `limit_in_pages`.
const UD_SEG_32BIT: u32 = 1 << 0;
const UD_EXPAND_DOWN: u32 = 1 << 1;
const UD_READ_EXEC_ONLY: u32 = 1 << 3;
const UD_LIMIT_IN_PAGES: u32 = 1 << 4;

/// VMX access-rights bits used by the differential.
const AR_WRITABLE: u32 = 1 << 1;
const AR_DB: u32 = 1 << 14;
const AR_G: u32 = 1 << 15;
const AR_UNUSABLE: u32 = 1 << 16;

/// LDT entries of the segments a case installs.
const LDT_DS: u32 = 0;
const LDT_ES: u32 = 1;
const LDT_GS: u32 = 2;
const LDT_SS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SegKind {
    /// The host's flat ring-3 data segment (`0x2b`).
    Flat,
    /// Null selector (unusable cache).
    Null,
    Up,
    UpReadOnly,
    Down,
    DownReadOnly,
}

/// One segment of a case: selector, the hidden cache the CPU loads for it,
/// and the offset whose linear address is `arena + anchor` (accessible
/// offsets are chosen around it so every access the CPU can perform lands in
/// or next to the arena).
#[derive(Clone, Copy, Debug)]
struct SegSetup {
    kind: SegKind,
    selector: u16,
    cache: SegCache,
    anchor_off: u32,
}

fn rng_below(seed: &mut u64, bound: u64) -> u64 {
    let bytes: [u8; 8] = random_bytes(seed, 8).try_into().unwrap();
    u64::from_le_bytes(bytes) % bound
}

fn modify_ldt_write(entry: u32, base: u32, raw_limit: u32, flags: u32) {
    let desc = UserDesc {
        entry_number: entry,
        base_addr: base,
        limit: raw_limit,
        flags,
    };
    let rc = unsafe {
        libc::syscall(
            libc::SYS_modify_ldt,
            1,
            ptr::addr_of!(desc),
            std::mem::size_of::<UserDesc>(),
        )
    };
    assert_eq!(
        rc,
        0,
        "modify_ldt(1) failed: {}",
        std::io::Error::last_os_error()
    );
}

/// The raw 8-byte LDT descriptor `entry`, read back with `modify_ldt(0)`.
fn modify_ldt_read(entry: u32) -> u64 {
    let mut table = [0u64; 8];
    let rc = unsafe {
        libc::syscall(
            libc::SYS_modify_ldt,
            0,
            table.as_mut_ptr(),
            std::mem::size_of_val(&table),
        )
    };
    assert!(
        rc >= i64::from(8 * (entry + 1)),
        "modify_ldt(0) returned {rc}: {}",
        std::io::Error::last_os_error()
    );
    table[entry as usize]
}

/// The hidden cache a segment load fills from a code/data descriptor.
fn cache_from_descriptor(raw: u64) -> SegCache {
    let base = ((raw >> 16) & 0xFF_FFFF) | (((raw >> 56) & 0xFF) << 24);
    let raw_limit = (raw & 0xFFFF) | (((raw >> 48) & 0xF) << 16);
    let attr = ((raw >> 40) & 0xFF) | (((raw >> 52) & 0xF) << 12);
    let limit = if attr & u64::from(AR_G) != 0 {
        (raw_limit << 12) | 0xFFF
    } else {
        raw_limit
    };
    SegCache {
        base: base as u32,
        limit: limit as u32,
        attr: attr as u32,
    }
}

/// `LAR`/`LSL` of `selector` on this CPU: (VMX access rights, byte limit).
fn host_lar_lsl(selector: u16) -> Option<(u32, u32)> {
    let ar: u32;
    let limit: u32;
    let ar_ok: u8;
    let limit_ok: u8;
    unsafe {
        core::arch::asm!(
            "lar {ar:e}, {sel:e}",
            "setz {ar_ok}",
            "lsl {limit:e}, {sel:e}",
            "setz {limit_ok}",
            sel = in(reg) u32::from(selector),
            ar = inout(reg) 0u32 => ar,
            limit = inout(reg) 0u32 => limit,
            ar_ok = out(reg_byte) ar_ok,
            limit_ok = out(reg_byte) limit_ok,
            options(nomem, nostack),
        );
    }
    (ar_ok != 0 && limit_ok != 0).then_some(((ar >> 8) & 0xF0FF, limit))
}

/// Cache of a flat GDT segment of the host (base 0).
fn flat_cache(selector: u16) -> SegCache {
    let (attr, limit) = host_lar_lsl(selector).expect("flat GDT selector");
    SegCache {
        base: 0,
        limit,
        attr,
    }
}

fn is_expand_down(cache: &SegCache) -> bool {
    // Data segment (S=1, code=0) with E set.
    cache.attr & 0x1C == 0x14
}

fn segment_upper(cache: &SegCache) -> u32 {
    if cache.attr & AR_DB != 0 {
        u32::MAX
    } else {
        0xFFFF
    }
}

/// Whether the byte at `offset` is inside the segment (SDM Vol. 3A 5.3).
fn byte_in_segment(cache: &SegCache, offset: u32) -> bool {
    if cache.attr & AR_UNUSABLE != 0 {
        false
    } else if is_expand_down(cache) {
        offset > cache.limit && offset <= segment_upper(cache)
    } else {
        offset <= cache.limit
    }
}

/// Install (or select) one segment of `kind`, randomising base, limit,
/// granularity, B and the arena anchor.
fn make_segment(seed: &mut u64, entry: u32, kind: SegKind) -> SegSetup {
    let arena = arena_addr();
    let anchor = 0x1C0 + rng_below(seed, 0x400) as u32;
    match kind {
        SegKind::Flat => {
            return SegSetup {
                kind,
                selector: USER_DS,
                cache: flat_cache(USER_DS),
                anchor_off: arena + anchor,
            };
        }
        SegKind::Null => {
            return SegSetup {
                kind,
                selector: 0,
                cache: SegCache {
                    base: 0,
                    limit: 0,
                    attr: AR_UNUSABLE,
                },
                anchor_off: anchor,
            };
        }
        _ => {}
    }
    let down = matches!(kind, SegKind::Down | SegKind::DownReadOnly);
    let read_only = matches!(kind, SegKind::UpReadOnly | SegKind::DownReadOnly);
    let pages = rng_below(seed, 4) == 0;
    let big = rng_below(seed, 2) == 0;
    let raw_limit = match (down, pages, big) {
        (false, false, _) => {
            let span = [0x100, 0x1000, 0x10000][rng_below(seed, 3) as usize];
            rng_below(seed, span) as u32
        }
        (_, true, false) | (false, true, true) => rng_below(seed, 0x10) as u32,
        (true, false, false) => rng_below(seed, 0x10000) as u32,
        (true, false, true) => rng_below(seed, 0x10_0000) as u32,
        (true, true, true) => {
            if rng_below(seed, 2) == 0 {
                0xF_FFF0 + rng_below(seed, 0x10) as u32
            } else {
                rng_below(seed, 0x10_0000) as u32
            }
        }
    };
    let limit = if pages {
        (raw_limit << 12) | 0xFFF
    } else {
        raw_limit
    };
    let anchor_off = if !down {
        limit
    } else if big && rng_below(seed, 2) == 0 {
        u32::MAX
    } else {
        limit.wrapping_add(1)
    };
    let base = (arena + anchor).wrapping_sub(anchor_off);
    let mut flags = 0;
    if big {
        flags |= UD_SEG_32BIT;
    }
    if down {
        flags |= UD_EXPAND_DOWN;
    }
    if read_only {
        flags |= UD_READ_EXEC_ONLY;
    }
    if pages {
        flags |= UD_LIMIT_IN_PAGES;
    }
    modify_ldt_write(entry, base, raw_limit, flags);
    let cache = cache_from_descriptor(modify_ldt_read(entry));
    let selector = ((entry << 3) | 7) as u16;
    assert_eq!(
        (cache.base, cache.limit),
        (base, limit),
        "LDT descriptor read back"
    );
    assert_eq!(
        (
            is_expand_down(&cache),
            cache.attr & AR_WRITABLE == 0,
            cache.attr & AR_DB != 0,
            cache.attr & AR_G != 0
        ),
        (down, read_only, big, pages),
        "LDT descriptor type {:#x}",
        cache.attr
    );
    assert_eq!(
        host_lar_lsl(selector),
        Some((cache.attr, cache.limit)),
        "LAR/LSL agree with the descriptor read back"
    );
    SegSetup {
        kind,
        selector,
        cache,
        anchor_off,
    }
}

/// Whether every access the guest may make within 32 bytes of `offset`
/// (offsets reduced by `mask`) either violates the segment or lands in the
/// arena, its guard pages, or the never-mapped page zero region.
fn offset_is_safe(seg: &SegSetup, offset: u32, mask: u32) -> bool {
    let arena = u64::from(arena_addr());
    let lo = arena - GUARD_LEN as u64;
    let hi = arena + (ARENA_LEN + GUARD_LEN) as u64;
    (-32i32..=32).all(|delta| {
        let byte = offset.wrapping_add_signed(delta) & mask;
        if !byte_in_segment(&seg.cache, byte) {
            return true;
        }
        let linear = u64::from(seg.cache.base.wrapping_add(byte));
        (lo..hi).contains(&linear) || linear < 0x1_0000
    })
}

/// An offset into `seg`: around its limit edges (straddling and past them),
/// near the anchor, or anywhere in range; always [`offset_is_safe`].
fn pick_offset(seed: &mut u64, seg: &SegSetup, mask: u32) -> u32 {
    let cache = &seg.cache;
    let upper = segment_upper(cache);
    for _ in 0..64 {
        let delta = rng_below(seed, 17) as i32 - 8;
        let candidate = match rng_below(seed, 8) {
            0..=3 => {
                let edges = match seg.kind {
                    SegKind::Flat | SegKind::Null => [seg.anchor_off, seg.anchor_off],
                    SegKind::Up | SegKind::UpReadOnly => [cache.limit.wrapping_add(1), 0],
                    SegKind::Down | SegKind::DownReadOnly => {
                        [cache.limit.wrapping_add(1), upper.wrapping_add(1)]
                    }
                };
                edges[rng_below(seed, 2) as usize].wrapping_add_signed(delta)
            }
            4..=5 => seg
                .anchor_off
                .wrapping_add_signed(rng_below(seed, 0x81) as i32 - 0x40),
            _ => match seg.kind {
                SegKind::Flat => seg
                    .anchor_off
                    .wrapping_add_signed(rng_below(seed, 0x201) as i32 - 0x100),
                SegKind::Null => rng_below(seed, 1 << 32) as u32,
                SegKind::Up | SegKind::UpReadOnly => {
                    rng_below(seed, u64::from(cache.limit) + 1) as u32
                }
                SegKind::Down | SegKind::DownReadOnly => {
                    let span = u64::from(upper).saturating_sub(u64::from(cache.limit));
                    cache
                        .limit
                        .wrapping_add(1)
                        .wrapping_add(rng_below(seed, span.max(1)) as u32)
                }
            },
        } & mask;
        if offset_is_safe(seg, candidate, mask) {
            return candidate;
        }
    }
    let fallback = seg.anchor_off & mask;
    assert!(
        offset_is_safe(seg, fallback, mask),
        "no safe offset for {seg:?} under mask {mask:#x}"
    );
    fallback
}

/// A memory-operand form of the segmentation differential: the GPRs that
/// hold offsets, with the segment each addresses and whether it is an
/// implicit stack pointer (sized by `SS.B`).
struct SegForm {
    name: &'static str,
    bytes: &'static [u8],
    ptrs: &'static [(usize, usize, bool)],
    addr16: bool,
    rep: bool,
}

const fn seg_form(
    name: &'static str,
    bytes: &'static [u8],
    ptrs: &'static [(usize, usize, bool)],
) -> SegForm {
    SegForm {
        name,
        bytes,
        ptrs,
        addr16: false,
        rep: false,
    }
}

const EBX_DS: &[(usize, usize, bool)] = &[(EBX, SEG_DS, false)];
const EBX_ES: &[(usize, usize, bool)] = &[(EBX, SEG_ES, false)];
const EBX_GS: &[(usize, usize, bool)] = &[(EBX, SEG_GS, false)];
const EBX_SS: &[(usize, usize, bool)] = &[(EBX, SEG_SS, false)];
const EBP_SS: &[(usize, usize, bool)] = &[(EBP, SEG_SS, false)];
const EBP_DS: &[(usize, usize, bool)] = &[(EBP, SEG_DS, false)];
const EBX_DS_STACK: &[(usize, usize, bool)] = &[(EBX, SEG_DS, false), (ESP, SEG_SS, true)];
const STACK: &[(usize, usize, bool)] = &[(ESP, SEG_SS, true)];
const FRAME: &[(usize, usize, bool)] = &[(EBP, SEG_SS, true)];
const SI_DS_DI_ES: &[(usize, usize, bool)] = &[(ESI, SEG_DS, false), (EDI, SEG_ES, false)];
const SI_ES_DI_ES: &[(usize, usize, bool)] = &[(ESI, SEG_ES, false), (EDI, SEG_ES, false)];
const SI_GS_DI_ES: &[(usize, usize, bool)] = &[(ESI, SEG_GS, false), (EDI, SEG_ES, false)];
const SI_DS: &[(usize, usize, bool)] = &[(ESI, SEG_DS, false)];
const SI_GS: &[(usize, usize, bool)] = &[(ESI, SEG_GS, false)];
const SI_SS: &[(usize, usize, bool)] = &[(ESI, SEG_SS, false)];
const DI_ES: &[(usize, usize, bool)] = &[(EDI, SEG_ES, false)];

const fn rep(mut form: SegForm) -> SegForm {
    form.rep = true;
    form
}

const fn a16(mut form: SegForm) -> SegForm {
    form.addr16 = true;
    form
}

const SEG_FORMS: &[SegForm] = &[
    seg_form("mov r32,m32", &[0x8B, 0x03], EBX_DS),
    seg_form("mov m32,r32", &[0x89, 0x03], EBX_DS),
    seg_form("mov r16,m16", &[0x66, 0x8B, 0x03], EBX_DS),
    seg_form("mov m16,r16", &[0x66, 0x89, 0x03], EBX_DS),
    seg_form("mov r8,m8", &[0x8A, 0x03], EBX_DS),
    seg_form("mov m8,r8", &[0x88, 0x03], EBX_DS),
    seg_form(
        "mov m32,imm32",
        &[0xC7, 0x03, 0x78, 0x56, 0x34, 0x12],
        EBX_DS,
    ),
    seg_form("add r32,m32", &[0x03, 0x03], EBX_DS),
    seg_form("add m32,r32", &[0x01, 0x03], EBX_DS),
    seg_form("add m8,imm8", &[0x80, 0x03, 0x05], EBX_DS),
    seg_form("cmp r32,m32", &[0x3B, 0x03], EBX_DS),
    seg_form("cmp m16,r16", &[0x66, 0x39, 0x03], EBX_DS),
    seg_form("xadd m32,r32", &[0x0F, 0xC1, 0x03], EBX_DS),
    seg_form("xchg m32,r32", &[0x87, 0x03], EBX_DS),
    seg_form("movzx r32,m16", &[0x0F, 0xB7, 0x03], EBX_DS),
    seg_form("es: mov r32,m32", &[0x26, 0x8B, 0x03], EBX_ES),
    seg_form("es: mov m32,r32", &[0x26, 0x89, 0x03], EBX_ES),
    seg_form("gs: mov r32,m32", &[0x65, 0x8B, 0x03], EBX_GS),
    seg_form("gs: add m16,r16", &[0x65, 0x66, 0x01, 0x03], EBX_GS),
    seg_form("ss: mov r32,m32", &[0x36, 0x8B, 0x03], EBX_SS),
    seg_form("ss: mov m8,r8", &[0x36, 0x88, 0x03], EBX_SS),
    seg_form("mov r32,[ebp]", &[0x8B, 0x45, 0x00], EBP_SS),
    seg_form("mov [ebp],r32", &[0x89, 0x45, 0x00], EBP_SS),
    seg_form("ds: mov r32,[ebp]", &[0x3E, 0x8B, 0x45, 0x00], EBP_DS),
    a16(seg_form("mov r32,[bx]", &[0x67, 0x8B, 0x07], EBX_DS)),
    a16(seg_form("mov [bx],r16", &[0x67, 0x66, 0x89, 0x07], EBX_DS)),
    seg_form("push m32", &[0xFF, 0x33], EBX_DS_STACK),
    seg_form("push m16", &[0x66, 0xFF, 0x33], EBX_DS_STACK),
    seg_form("pop m32", &[0x8F, 0x03], EBX_DS_STACK),
    seg_form("pop m16", &[0x66, 0x8F, 0x03], EBX_DS_STACK),
    seg_form("push r32", &[0x50], STACK),
    seg_form("push r16", &[0x66, 0x50], STACK),
    seg_form("pop r32", &[0x58], STACK),
    seg_form("push imm32", &[0x68, 0x78, 0x56, 0x34, 0x12], STACK),
    seg_form("leave", &[0xC9], FRAME),
    seg_form("movsb", &[0xA4], SI_DS_DI_ES),
    seg_form("movsw", &[0x66, 0xA5], SI_DS_DI_ES),
    seg_form("movsd", &[0xA5], SI_DS_DI_ES),
    seg_form("stosb", &[0xAA], DI_ES),
    seg_form("stosd", &[0xAB], DI_ES),
    seg_form("lodsb", &[0xAC], SI_DS),
    seg_form("lodsd", &[0xAD], SI_DS),
    seg_form("cmpsb", &[0xA6], SI_DS_DI_ES),
    seg_form("cmpsd", &[0xA7], SI_DS_DI_ES),
    seg_form("scasb", &[0xAE], DI_ES),
    seg_form("scasd", &[0xAF], DI_ES),
    seg_form("es: movsb", &[0x26, 0xA4], SI_ES_DI_ES),
    seg_form("gs: movsd", &[0x65, 0xA5], SI_GS_DI_ES),
    seg_form("gs: lodsb", &[0x65, 0xAC], SI_GS),
    seg_form("ss: lodsd", &[0x36, 0xAD], SI_SS),
    seg_form("gs: cmpsb", &[0x65, 0xA6], SI_GS_DI_ES),
    rep(seg_form("rep movsb", &[0xF3, 0xA4], SI_DS_DI_ES)),
    rep(seg_form("rep movsd", &[0xF3, 0xA5], SI_DS_DI_ES)),
    rep(seg_form("rep stosb", &[0xF3, 0xAA], DI_ES)),
    rep(seg_form("rep stosd", &[0xF3, 0xAB], DI_ES)),
    rep(seg_form("rep lodsb", &[0xF3, 0xAC], SI_DS)),
    rep(seg_form("repe cmpsb", &[0xF3, 0xA6], SI_DS_DI_ES)),
    rep(seg_form("repe cmpsd", &[0xF3, 0xA7], SI_DS_DI_ES)),
    rep(seg_form("repne scasb", &[0xF2, 0xAE], DI_ES)),
    rep(seg_form("repne scasd", &[0xF2, 0xAF], DI_ES)),
    rep(seg_form("rep gs: movsb", &[0xF3, 0x65, 0xA4], SI_GS_DI_ES)),
    a16(seg_form("a16 movsb", &[0x67, 0xA4], SI_DS_DI_ES)),
    a16(rep(seg_form("a16 rep stosb", &[0x67, 0xF3, 0xAA], DI_ES))),
    a16(rep(seg_form(
        "a16 rep movsw",
        &[0x67, 0xF3, 0x66, 0xA5],
        SI_DS_DI_ES,
    ))),
];

/// Exception vector of an archsem fault name.
fn fault_vector(name: &str) -> Option<u64> {
    Some(match name {
        "#SS" => 12,
        "#GP" => 13,
        "#PF" => 14,
        _ => return None,
    })
}

#[derive(Default)]
struct SegFormStats {
    cases: u64,
    completed: u64,
    gp: u64,
    ss: u64,
    pf: u64,
    mismatched: u64,
}

/// Run one randomised case of `form`; `Err` describes a disagreement.
fn run_segmentation_case(
    seed: &mut u64,
    form: &SegForm,
    stats: &mut SegFormStats,
) -> Result<(), String> {
    let pick_kind = |seed: &mut u64, stack: bool| {
        let roll = rng_below(seed, 16);
        if stack {
            match roll {
                0..=1 => SegKind::Flat,
                2..=7 => SegKind::Up,
                _ => SegKind::Down,
            }
        } else {
            match roll {
                0 => SegKind::Flat,
                1 => SegKind::Null,
                2..=5 => SegKind::Up,
                6..=7 => SegKind::UpReadOnly,
                8..=12 => SegKind::Down,
                _ => SegKind::DownReadOnly,
            }
        }
    };
    let kinds = [
        pick_kind(seed, false),
        pick_kind(seed, false),
        pick_kind(seed, false),
        pick_kind(seed, true),
    ];
    let ds = make_segment(seed, LDT_DS, kinds[0]);
    let es = make_segment(seed, LDT_ES, kinds[1]);
    let gs = make_segment(seed, LDT_GS, kinds[2]);
    let ss = make_segment(seed, LDT_SS, kinds[3]);
    let (fs, _) = host_fs_gs();
    assert_eq!(fs, 0, "a 64-bit Linux task runs with a null FS selector");
    let unusable = SegCache {
        base: 0,
        limit: 0,
        attr: AR_UNUSABLE,
    };
    let mut setups = [None; 6];
    setups[SEG_ES] = Some(es);
    setups[SEG_SS] = Some(ss);
    setups[SEG_DS] = Some(ds);
    setups[SEG_GS] = Some(gs);
    let caches = [
        es.cache,
        flat_cache(USER_CS32),
        ss.cache,
        ds.cache,
        unusable,
        gs.cache,
    ];

    let pattern = random_bytes(seed, 8);
    let eflags = rng_below(seed, 1 << 32) as u32;
    let mut start = fill_state(u64::from_le_bytes(pattern.try_into().unwrap()), eflags);
    start.seg = [
        es.selector,
        USER_CS32,
        ss.selector,
        ds.selector,
        fs,
        gs.selector,
    ];
    for &(gpr, segment, implicit_stack) in form.ptrs {
        let seg = setups[segment].expect("form segment is installed");
        let small_stack = implicit_stack && seg.cache.attr & AR_DB == 0;
        let mask = if form.addr16 || small_stack {
            0xFFFF
        } else {
            u32::MAX
        };
        let offset = pick_offset(seed, &seg, mask);
        start.gpr[gpr] = if mask == 0xFFFF {
            // Only the low half addresses; the upper half must survive.
            ((rng_below(seed, 0x1_0000) as u32) << 16) | offset
        } else {
            offset
        };
    }
    if form.rep {
        let count = rng_below(seed, 5) as u32;
        start.gpr[ECX] = if form.addr16 {
            ((rng_below(seed, 0x1_0000) as u32) << 16) | count
        } else {
            count
        };
    }

    let linear: Vec<String> = form
        .ptrs
        .iter()
        .map(|&(gpr, segment, _)| {
            let seg = setups[segment].expect("form segment is installed");
            format!(
                "{}:{}={:#x}",
                SEG_NAMES[segment],
                GPR_NAMES[gpr],
                seg.cache.base.wrapping_add(start.gpr[gpr])
            )
        })
        .collect();
    let describe = |detail: String| {
        format!(
            "{} [{}] | ds={:x?} es={:x?} gs={:x?} ss={:x?} | arena={:#x} linear {} | {} | {detail}",
            form.name,
            hex(form.bytes),
            (ds.kind, ds.cache),
            (es.kind, es.cache),
            (gs.kind, gs.cache),
            (ss.kind, ss.cache),
            arena_addr(),
            linear.join(" "),
            start.summary()
        )
    };
    match segmented_differential(form.bytes, &start, &caches)
        .map_err(describe)?
        .0
    {
        SegOutcome::Completed => stats.completed += 1,
        SegOutcome::Fault(13) => stats.gp += 1,
        SegOutcome::Fault(12) => stats.ss += 1,
        SegOutcome::Fault(_) => stats.pf += 1,
    }
    Ok(())
}

/// How a segmented case ended, once host and archsem agreed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SegOutcome {
    Completed,
    /// Exception vector of the fault both reported.
    Fault(u64),
}

/// Execute both paths with the same segment caches and compare architectural
/// state and memory, including the state visible at a segment fault.
fn segmented_differential(
    bytes: &[u8],
    start: &State,
    caches: &[SegCache; 6],
) -> Result<(SegOutcome, State), String> {
    let instr = decode_at_guest(bytes).expect("segmentation form decodes");
    fill_arena_pattern();
    let mut asem = match execute_archsem_in(bytes, start, Some(caches)) {
        Ok(asem) => asem,
        Err(AsemError::Refused(reason)) => return Err(format!("archsem refused: {reason}")),
        Err(AsemError::Boundary(reason)) => return Err(format!("archsem boundary: {reason}")),
        Err(AsemError::Failed(reason)) => return Err(format!("archsem failed: {reason}")),
    };
    fill_arena_pattern();
    let exit = host::execute(bytes, start);
    let host_mem = snapshot_window();
    let code = u64::from(code_addr());
    let page = code..code + CODE_LEN as u64;
    let mut host_state = exit.state;
    if exit.sig == libc::SIGTRAP && page.contains(&exit.rip.wrapping_sub(1)) {
        if let Some(fault) = asem.fault {
            return Err(format!(
                "archsem faulted {} (addr={:?}) but host completed",
                fault.name, fault.address
            ));
        }
        host_state.eip = (exit.rip - 1) as u32;
        let diffs = compare_states(&instr, &host_state, &host_mem, &asem);
        if !diffs.is_empty() {
            return Err(diffs.join("; "));
        }
        return Ok((SegOutcome::Completed, host_state));
    }
    if exit.rip != code || !matches!(exit.sig, libc::SIGSEGV | libc::SIGBUS) {
        return Err(format!(
            "unclassified host {} at rip={:#x} trap={} err={:#x}",
            signal_name(exit.sig),
            exit.rip,
            exit.trapno,
            exit.err
        ));
    }
    let Some(fault) = asem.fault else {
        return Err(format!(
            "host {} vector {} err={:#x} si_addr={:#x} but archsem completed",
            signal_name(exit.sig),
            exit.trapno,
            exit.err,
            exit.si_addr
        ));
    };
    let vector_ok = fault_vector(fault.name) == Some(exit.trapno)
        && expected_signal(fault.name) == Some(exit.sig);
    let detail_ok = match fault.address {
        // A page fault: the host address lies in the hull archsem touched.
        Some((lo, hi)) => (u64::from(lo)..u64::from(hi)).contains(&exit.si_addr),
        // #GP(0) / #SS(0).
        None => exit.err == fault.error_code.unwrap_or(0),
    };
    if !vector_ok || !detail_ok {
        return Err(format!(
            "fault differs: host {} vector {} err={:#x} si_addr={:#x}; archsem {} addr={:?} code={:?}",
            signal_name(exit.sig),
            exit.trapno,
            exit.err,
            exit.si_addr,
            fault.name,
            fault.address,
            fault.error_code
        ));
    }
    if fault.address.is_none() {
        let Some((visible, visible_mem)) = asem.fault_state else {
            return Err(format!(
                "archsem {} leaves no architecturally visible state",
                fault.name
            ));
        };
        host_state.eip = 0;
        asem.state = visible;
        asem.state.eip = 0;
        asem.mem = visible_mem;
        let diffs = compare_states(&instr, &host_state, &host_mem, &asem);
        if !diffs.is_empty() {
            return Err(format!(
                "state after {} differs: {}",
                fault.name,
                diffs.join("; ")
            ));
        }
    }
    Ok((SegOutcome::Fault(exit.trapno), host_state))
}

/// Data, stack and string memory forms through LDT data segments installed
/// with `modify_ldt(2)` (non-zero bases, small byte- and page-granular
/// limits, expand-up writable/read-only, expand-down with B set and clear,
/// null selectors) in DS, ES, GS and SS, against archsem under the
/// architectural segmentation model with the same hidden caches. Offsets
/// straddle every limit edge, so the host's #GP/#SS must match archsem's
/// guarded faults with no state change.
#[test]
fn ldt_segmentation_matches_the_host_cpu_in_compatibility_mode() {
    require_host();
    let iterations = std::env::var("ARCHSEM_HOST_SEG_ITERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8192usize);
    let mut seed = 0x5E6D_E5C2_1D7A_0001;
    let mut stats: BTreeMap<&'static str, SegFormStats> = BTreeMap::new();
    let mut mismatches = Vec::new();
    // The implicitly locked XCHG is one atomic event; this thread is the only
    // agent touching the arena.
    SEQUENTIAL_ATOMICS.with(|cell| cell.set(true));
    for index in 0..iterations {
        let form = &SEG_FORMS[index % SEG_FORMS.len()];
        let entry = stats.entry(form.name).or_default();
        entry.cases += 1;
        let _guard = DIFF_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Err(detail) = run_segmentation_case(&mut seed, form, entry) {
            entry.mismatched += 1;
            mismatches.push(detail);
        }
    }
    SEQUENTIAL_ATOMICS.with(|cell| cell.set(false));
    let mut total = SegFormStats::default();
    let mut text = format!(
        "{:<18} {:>6} {:>9} {:>6} {:>6} {:>6} {:>8}\n",
        "form", "cases", "completed", "#GP", "#SS", "#PF", "mismatch"
    );
    for (name, cat) in &stats {
        text.push_str(&format!(
            "{:<18} {:>6} {:>9} {:>6} {:>6} {:>6} {:>8}\n",
            name, cat.cases, cat.completed, cat.gp, cat.ss, cat.pf, cat.mismatched
        ));
        total.cases += cat.cases;
        total.completed += cat.completed;
        total.gp += cat.gp;
        total.ss += cat.ss;
        total.pf += cat.pf;
        total.mismatched += cat.mismatched;
    }
    text.push_str(&format!(
        "{:<18} {:>6} {:>9} {:>6} {:>6} {:>6} {:>8}\n",
        "TOTAL", total.cases, total.completed, total.gp, total.ss, total.pf, total.mismatched
    ));
    eprintln!("LDT segmentation host differential:\n{text}");
    for detail in mismatches.iter().take(40) {
        eprintln!("MISMATCH {detail}");
    }
    assert!(
        mismatches.is_empty(),
        "{} segmented accesses disagree with the host CPU (first 40 above)",
        mismatches.len()
    );
    for (name, cat) in &stats {
        assert!(
            cat.completed > 0 && cat.gp + cat.ss > 0,
            "form {name} lacks completed or segment-faulting executions"
        );
    }
    assert!(total.ss > 0, "no #SS was exercised");
}

/// One expand-up, writable, byte-granular 32-bit LDT data segment.
fn fixed_up_segment(entry: u32, base: u32, limit: u32) -> SegSetup {
    modify_ldt_write(entry, base, limit, UD_SEG_32BIT);
    let cache = cache_from_descriptor(modify_ldt_read(entry));
    assert_eq!(
        (cache.base, cache.limit),
        (base, limit),
        "LDT descriptor read back"
    );
    SegSetup {
        kind: SegKind::Up,
        selector: ((entry << 3) | 7) as u16,
        cache,
        anchor_off: 0,
    }
}

/// A hand-placed string case whose fault position is known: DS, ES and (when
/// `ss_limit` is set) SS are expand-up segments based at
/// `arena + REP_FAULT_BASE` with the given limits.
struct RepFaultCase {
    name: &'static str,
    bytes: &'static [u8],
    ds_limit: u32,
    es_limit: u32,
    ss_limit: Option<u32>,
    esi: u32,
    edi: u32,
    ecx: u32,
    eax: u32,
    df: bool,
    /// Exception vector the host must raise.
    vector: u64,
    /// Iterations the host completes before it (`ECX` progress).
    completed: u32,
}

const REP_FAULT_BASE: u32 = 0x300;

/// Compare the register state and fault vector following completed string
/// comparisons under segment limits. The SS override distinguishes the two
/// operand faults when both offsets exceed their limits.
#[test]
fn rep_compare_faults_after_completed_iterations_match_the_host_cpu() {
    require_host();
    let cases = [
        RepFaultCase {
            name: "repe cmpsb, ES limit at iteration 3",
            bytes: &[0xF3, 0xA6],
            ds_limit: 0xFF,
            es_limit: 0x41,
            ss_limit: None,
            esi: 0x40,
            edi: 0x40,
            ecx: 5,
            eax: 0,
            df: false,
            vector: 13,
            completed: 2,
        },
        RepFaultCase {
            name: "repe cmpsd, ES limit at iteration 3",
            bytes: &[0xF3, 0xA7],
            ds_limit: 0xFF,
            es_limit: 0x47,
            ss_limit: None,
            esi: 0x40,
            edi: 0x40,
            ecx: 5,
            eax: 0,
            df: false,
            vector: 13,
            completed: 2,
        },
        RepFaultCase {
            name: "repe cmpsb DF=1, offset wraps below 0 at iteration 3",
            bytes: &[0xF3, 0xA6],
            ds_limit: 0xFF,
            es_limit: 0xFF,
            ss_limit: None,
            esi: 1,
            edi: 1,
            ecx: 5,
            eax: 0,
            df: true,
            vector: 13,
            completed: 2,
        },
        RepFaultCase {
            name: "repne scasb, ES limit at iteration 3",
            bytes: &[0xF2, 0xAE],
            ds_limit: 0xFF,
            es_limit: 0x41,
            ss_limit: None,
            esi: 0,
            edi: 0x40,
            ecx: 5,
            eax: 0,
            df: false,
            vector: 13,
            completed: 2,
        },
        RepFaultCase {
            name: "repne scasd DF=1, offset wraps below 0 at iteration 3",
            bytes: &[0xF2, 0xAF],
            ds_limit: 0xFF,
            es_limit: 0xFF,
            ss_limit: None,
            esi: 0,
            edi: 4,
            ecx: 5,
            eax: 0,
            df: true,
            vector: 13,
            completed: 2,
        },
        RepFaultCase {
            name: "repe ss: cmpsb, both operands fault at iteration 2",
            bytes: &[0xF3, 0x36, 0xA6],
            ds_limit: 0xFF,
            es_limit: 0x40,
            ss_limit: Some(0x40),
            esi: 0x40,
            edi: 0x40,
            ecx: 5,
            eax: 0,
            df: false,
            vector: 13,
            completed: 1,
        },
        RepFaultCase {
            name: "ss: cmpsb, both operands fault",
            bytes: &[0x36, 0xA6],
            ds_limit: 0xFF,
            es_limit: 0x3F,
            ss_limit: Some(0x3F),
            esi: 0x40,
            edi: 0x40,
            ecx: 5,
            eax: 0,
            df: false,
            vector: 13,
            completed: 0,
        },
    ];
    let _guard = DIFF_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let base = arena_addr() + REP_FAULT_BASE;
    let (fs, gs) = host_fs_gs();
    let unusable = SegCache {
        base: 0,
        limit: 0,
        attr: AR_UNUSABLE,
    };
    let mut mismatches = Vec::new();
    for case in &cases {
        let ds = fixed_up_segment(LDT_DS, base, case.ds_limit);
        let es = fixed_up_segment(LDT_ES, base, case.es_limit);
        let (ss_selector, ss_cache) = match case.ss_limit {
            Some(limit) => {
                let ss = fixed_up_segment(LDT_SS, base, limit);
                (ss.selector, ss.cache)
            }
            None => (USER_DS, flat_cache(USER_DS)),
        };
        let caches = [
            es.cache,
            flat_cache(USER_CS32),
            ss_cache,
            ds.cache,
            unusable,
            if gs == 0 { unusable } else { flat_cache(gs) },
        ];
        // Status flags opposite to an equal compare's, so restored flags are
        // distinguishable from the last completed iteration's.
        let mut eflags = EFLAGS_CF | EFLAGS_AF | EFLAGS_SF | EFLAGS_OF;
        if case.df {
            eflags |= EFLAGS_DF;
        }
        let mut start = fill_state(0x0123_4567_89AB_CDEF, eflags);
        start.seg = [es.selector, USER_CS32, ss_selector, ds.selector, fs, gs];
        start.gpr[ESI] = case.esi;
        start.gpr[EDI] = case.edi;
        start.gpr[ECX] = case.ecx;
        start.gpr[EAX] = case.eax;
        let (outcome, host) = match segmented_differential(case.bytes, &start, &caches) {
            Ok(result) => result,
            Err(detail) => {
                mismatches.push(format!("{}: {detail}", case.name));
                continue;
            }
        };
        let rep = case.bytes[0] == 0xF3 || case.bytes[0] == 0xF2;
        let expected_ecx = if rep {
            case.ecx - case.completed
        } else {
            case.ecx
        };
        let es_first = if rep {
            host_profile::CMPS.rep_es_first
        } else {
            host_profile::CMPS.es_first
        };
        let vector = if case.ss_limit.is_some() && !es_first {
            12
        } else {
            case.vector
        };
        let expected_flags = if host_profile::CMPS.progress_flags && rep && case.completed > 0 {
            let mut prefix = start;
            prefix.gpr[ECX] = case.completed;
            let exit = host::execute(case.bytes, &prefix);
            assert_eq!(exit.sig, libc::SIGTRAP);
            exit.state.eflags
        } else {
            start.eflags
        };
        if outcome != SegOutcome::Fault(vector)
            || host.gpr[ECX] != expected_ecx
            || host.eflags & STATUS_MASK != expected_flags & STATUS_MASK
        {
            mismatches.push(format!(
                "{}: host scenario differs: {outcome:?} ecx={:#x} (expected {expected_ecx:#x}) \
                 eflags={:03x} (expected {:03x})",
                case.name,
                host.gpr[ECX],
                host.eflags & STATUS_MASK,
                expected_flags & STATUS_MASK
            ));
        }
    }
    for detail in &mismatches {
        eprintln!("MISMATCH {detail}");
    }
    assert!(
        mismatches.is_empty(),
        "{} REP compare fault cases disagree",
        mismatches.len()
    );
}
