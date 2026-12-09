//! x86-64 register identities. The `cid` layout assigns canonical bank-local IDs
//! so consumers can reconstruct exact register references: GPR `cid` 0..15,
//! per-bit flags `cid` 1..7 (distinguished by the `Flag` role), vector bank at
//! `0x100`. The architecture byte is `0`.

use architectura_core::{RegisterDesc, RegisterId};

/// Architecture byte for x86-64.
pub const ARCH: u8 = 0;

// GPR cids (== iced `Register::full() - RAX`).
pub const RAX: u32 = 0;
pub const RCX: u32 = 1;
pub const RDX: u32 = 2;
pub const RBX: u32 = 3;
pub const RSP: u32 = 4;
pub const RBP: u32 = 5;
pub const RSI: u32 = 6;
pub const RDI: u32 = 7;
pub const R11: u32 = 11;
/// The legacy GPRs and the upper sixteen registers introduced by Intel APX.
pub const GPR_COUNT: u16 = 32;

// Per-bit flag cids.
pub const CF: u32 = 1;
pub const PF: u32 = 2;
pub const AF: u32 = 3;
pub const ZF: u32 = 4;
pub const SF: u32 = 5;
pub const OF: u32 = 6;
pub const DF: u32 = 7;

/// Vector bank base (`XMM/YMM/ZMM` alias one cid).
pub const VEC_BASE: u32 = 0x100;

/// AVX-512 opmask bank base (`K0`..`K7`; `K0` = the "no mask" all-ones register).
pub const K_BASE: u32 = 0x90;
/// AMX tile bank base (`TMM0`..`TMM7`; each a 2-D tile register).
pub const TMM_BASE: u32 = 0x98;
/// Reserved identity range for legacy `MM0`..`MM7` decoder operands.
///
/// Archsem deliberately does not model the MMX/x87 alias state yet. Keeping a
/// distinct decoded identity lets lifting reject the unsupported legacy profile
/// before emission instead of silently treating a 64-bit MMX form as XMM data.
pub const MMX_BASE: u32 = 0xA0;

// ── x87 FPU ── (cids: stack base 0x80, CW/SW/TOP/TW 0x88..0x8B)
/// `ST(0)`..`ST(7)` — the 80-bit physical stack slots.
pub const ST_BASE: u32 = 0x80;
/// x87 control word (`FPU_CW_CID`).
pub const FPCW: u32 = 0x88;
/// x87 status word (`FPU_SW_CID`; C0/C2/C3 are its bit-8/10/14 slices).
pub const FPSW: u32 = 0x89;
/// The x87 stack top pointer (`FPU_TOP_CID`, 3-bit 0..7).
pub const X87_TOP: u32 = 0x8A;
/// x87 tag word (`FPU_TW_CID`).
pub const FPTW: u32 = 0x8B;

// ── Architectural control state ──
// Keep these as system-role identities rather than pretending that they are
// operand-selectable GPRs.  The numeric cids are private to the x86 manifest;
// `RegisterRole::System` also prevents collisions with physical/vector banks.
/// SSE floating-point control/status register.
pub const MXCSR: u32 = 0x200;
/// The non-condition-code portion of RFLAGS used when packing/unpacking PUSHF.
/// CF/PF/AF/ZF/SF/DF/OF remain independently addressable flag identities.
pub const RFLAGS_CONTROL: u32 = 0x201;
/// Privileged control registers `CR0`..`CR15`.
pub const CR_BASE: u32 = 0x210;
/// Protection key rights for user pages (two bits per protection key).
pub const PKRU: u32 = 0x2dc;
/// Debug registers `DR0`..`DR15`.
pub const DR_BASE: u32 = 0x220;
/// Segment-selector registers `ES`, `CS`, `SS`, `DS`, `FS`, and `GS`.
pub const SEG_BASE: u32 = 0x230;
/// The linear bases used by FS/GS addressing and `SWAPGS`.
pub const FS_BASE: u32 = 0x240;
pub const GS_BASE: u32 = 0x241;
pub const KERNEL_GS_BASE: u32 = 0x242;
/// Current architectural CET shadow-stack pointer.
pub const SSP: u32 = 0x243;
/// Whether CET shadow-stack semantics are enabled for the current privilege level.
pub const SHSTK_ENABLED: u32 = 0x244;
/// CET control and tracker state for CPL 3 (MSR 0x6a0).
pub const IA32_U_CET: u32 = 0x2dd;
/// CET control and tracker state for CPL 0 through 2 (MSR 0x6a2).
pub const IA32_S_CET: u32 = 0x2de;
/// Saved shadow-stack pointers for CPL 0 through 3 (MSRs 0x6a4 through 0x6a7).
/// Ring-0 shadow stack pointer, also used as IA32_FRED_SSP0.
pub const IA32_PL0_SSP: u32 = 0x2df;
pub const IA32_PL1_SSP: u32 = 0x2e0;
pub const IA32_PL2_SSP: u32 = 0x2e1;
pub const IA32_PL3_SSP: u32 = 0x2e2;
/// `CPUID.80000008H:EAX[15:8]`, independent of the current paging mode.
pub const MAX_LINEAR_ADDRESS_BITS: u32 = 0x2e3;
/// Base of the IA-32e IST shadow-stack pointer table (MSR 0x6a8).
pub const IA32_INTERRUPT_SSP_TABLE_ADDR: u32 = 0x2e4;
/// FRED current stack level, entry point, and entry configuration (MSR 0x1d4).
pub const IA32_FRED_CONFIG: u32 = 0x2e6;
/// Event-specific FRED stack levels (MSR 0x1d0).
pub const IA32_FRED_STKLVLS: u32 = 0x2e7;
/// FRED stack pointers for levels 0 through 3 (MSRs 0x1cc through 0x1cf).
pub const IA32_FRED_RSP0: u32 = 0x2e8;
pub const IA32_FRED_RSP1: u32 = 0x2e9;
pub const IA32_FRED_RSP2: u32 = 0x2ea;
pub const IA32_FRED_RSP3: u32 = 0x2eb;
/// FRED shadow stack pointers for levels 1 through 3 (MSRs 0x1d1 through 0x1d3).
pub const IA32_FRED_SSP1: u32 = 0x2ec;
pub const IA32_FRED_SSP2: u32 = 0x2ed;
pub const IA32_FRED_SSP3: u32 = 0x2ee;
/// Blocking by STI and the pending single-step debug trap, respectively.
pub const STI_BLOCKED: u32 = 0x2ef;
pub const SINGLE_STEP_PENDING: u32 = 0x2f0;
/// Extended state components enabled by XSETBV.
pub const XCR0: u32 = 0x2f1;
/// Extended feature disable and the components responsible for an XFD #NM.
pub const IA32_XFD: u32 = 0x2f2;
pub const IA32_XFD_ERR: u32 = 0x2f3;
/// The canonical 64-byte AMX tile configuration image.
pub const TILECFG: u32 = 0x2f4;
/// AMD SVM's physical global interrupt flag.
pub const SVM_GIF: u32 = 0x2f5;
/// The active guest's VMCB virtual global interrupt flag.
pub const SVM_VGIF: u32 = 0x2f6;
/// The LDT segment selector held in LDTR — the half of the register `SLDT`
/// stores. Its hidden descriptor cache is [`LDTR_BASE`]/[`LDTR_LIMIT`]/
/// [`LDTR_ATTR`], read and written only by the architectural segmentation model.
pub const LDTR: u32 = 0x245;
/// The task-state segment selector held in the task register — the half of the
/// register `STR` stores; its hidden cache is [`TR_BASE`]/[`TR_LIMIT`]/[`TR_ATTR`].
pub const TR: u32 = 0x246;
/// The executing CPU's valid MXCSR bits (not loaded by LDMXCSR/FXRSTOR).
/// Supplied as architectural capability state by the consumer.
pub const MXCSR_MASK: u32 = 0x247;
/// Last x87 instruction/data pointers and opcode.
pub const FPU_IP: u32 = 0x248;
pub const FPU_DP: u32 = 0x249;
pub const FPU_OP: u32 = 0x24a;
pub const FPU_CS: u32 = 0x24b;
pub const FPU_DS: u32 = 0x24c;
/// CPU model input: implemented FIP/FDP width (1..64).
/// These describe implementation policy; they are not instruction operands.
pub const FPU_POINTER_BITS: u32 = 0x24d;
/// Effective CPU/OS policy for restoring SSE state (OSFXSR-dependent).
pub const FPU_RESTORE_SSE: u32 = 0x24f;
/// Architectural NMI blocking state. IRET unblocks NMIs even on a fault.
pub const NMI_BLOCKED: u32 = 0x250;
/// Model-input precision of captured FIP/FDP state: 32 or 64 known bits.
/// FXRSTOR establishes all 64 bits, including legacy zero extension.
pub const FPU_POINTER_KNOWN_BITS: u32 = 0x251;
// ── Architectural segmentation (opt-in `SegmentationModel::Architectural`) ──
// The hidden descriptor caches behind the segment selectors, the descriptor
// table registers, and the A20M# input. Only the architectural segmentation
// model reads or writes them; the default flat model never mentions them.
/// Hidden 32-bit base of `ES`, `CS`, `SS`, `DS` (`SEG_CACHE_BASE + 0..4`).
/// `FS`/`GS` use [`FS_BASE`]/[`GS_BASE`] (the low 32 bits outside long mode).
pub const SEG_CACHE_BASE: u32 = 0x260;
/// Hidden byte-granular limit of segment `i` (`ES..GS`), 32 bits, with the
/// descriptor's G scaling already applied.
pub const SEG_LIMIT_BASE: u32 = 0x268;
/// Hidden access rights of segment `i`, 32 bits in the VMX access-rights layout:
/// `type[3:0]` `S[4]` `DPL[6:5]` `P[7]` `AVL[12]` `L[13]` `D/B[14]` `G[15]` `unusable[16]`.
pub const SEG_ATTR_BASE: u32 = 0x270;
/// Global/interrupt descriptor-table registers: 64-bit base, 16-bit limit.
pub const GDTR_BASE: u32 = 0x278;
pub const GDTR_LIMIT: u32 = 0x279;
pub const IDTR_BASE: u32 = 0x27a;
pub const IDTR_LIMIT: u32 = 0x27b;
/// LDTR / TR hidden descriptor caches (selectors are [`LDTR`] / [`TR`]).
pub const LDTR_BASE: u32 = 0x27c;
pub const LDTR_LIMIT: u32 = 0x27d;
pub const LDTR_ATTR: u32 = 0x27e;
pub const TR_BASE: u32 = 0x27f;
pub const TR_LIMIT: u32 = 0x280;
pub const TR_ATTR: u32 = 0x281;
/// The A20M# input (1 = asserted: real-address-mode linear bit 20 is masked).
pub const A20M: u32 = 0x282;
/// IA32_EFER.LMA (1 = IA-32e mode active). The architectural segmentation
/// routes model legacy protected mode and require this clear where
/// compatibility mode would change the descriptor formats.
pub const EFER_LMA: u32 = 0x283;
/// VIA PadLock ACE hidden state: the control-word latch (128 bits) and the
/// sixteen 128-bit extended-key RAM entries (`ACE_KEY_BASE + 0..16`) that
/// `REP XCRYPT*` loads when `EFLAGS[30]` is clear and reuses when it is set.
pub const ACE_CONTROL: u32 = 0x290;
pub const ACE_KEY_BASE: u32 = 0x291;
/// Cyrix SMM header pointer register (`RDSHR`/`WRSHR`), 32 bits.
pub const CYRIX_SMHR: u32 = 0x2a1;
/// The user-interrupt flag (UIF, Intel UINTR): set by STUI/UIRET, cleared by
/// CLUI and by user-interrupt delivery, read by TESTUI. One bit.
pub const UIF: u32 = 0x2c0;
/// MPX bounds registers BND0–BND3. Each is a lower and complemented upper qword.
pub const BND_BASE: u32 = 0x2d0;
/// Intel MPX bounds-fault status, including a directory address for error 2.
pub const BNDSTATUS: u32 = 0x2d4;
/// Effective Intel MPX enable at the current CPL, supplied by the machine.
pub const MPX_ENABLED: u32 = 0x2d5;
/// Whether the XSAVE BNDREGS component is currently in use.
pub const BND_IN_USE: u32 = 0x2d6;
/// User and supervisor MPX configuration registers.
pub const BNDCFGU: u32 = 0x2d7;
pub const BNDCFGS: u32 = 0x2d8;
/// Effective CPUID.7.0:ECX.MAWAU setting, in bits.
pub const MPX_MAWAU: u32 = 0x2d9;
/// Whether XCR0 enables both BNDREGS and BNDCSR. The machine supplies its
/// initial value and a successful XSETBV of XCR0 updates it.
pub const MPX_XCR0_ENABLED: u32 = 0x2da;

/// A GPR of the given width.
pub const fn gpr(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, ARCH, bits)
}

/// A 1-bit flag register.
pub const fn flag(cid: u32) -> RegisterDesc {
    RegisterDesc::flag(cid, ARCH)
}

/// A system/control register of the given width.
pub const fn system(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::new(RegisterId::system(cid, ARCH), bits)
}

/// Whether a normalized register belongs to the reserved legacy MMX range.
pub const fn is_mmx(register: RegisterDesc) -> bool {
    register.id.arch == ARCH && register.id.cid >= MMX_BASE && register.id.cid < MMX_BASE + 8
}

/// The stack pointer (`RSP`).
pub const REG_SP: RegisterDesc = gpr(RSP, 64);

/// The zero-register identity — x86 has none.
pub const ZERO_REGISTER: Option<RegisterId> = None;
