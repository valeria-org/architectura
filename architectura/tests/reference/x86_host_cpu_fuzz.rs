//! Exhaustive differential of modelled x86 semantics against the executing CPU.
//!
//! Legacy/VEX/EVEX 64-bit user-mode encodings are generated from iced's
//! catalog, executed through `archsem-ref`, and executed on the host. A
//! mismatch is a semantic bug. Encodings the CPU rejects (`#UD`) or that
//! archsem honestly refuses (partial/opaque) are skips, not failures.
//! Register-only forms plus `[RSI]` memory (naturally aligned, and displaced
//! by 8/16 bytes for vector forms so alignment `#GP` is compared too), 67-prefix
//! string ops, MMX
//! register forms, near branches, `PUSH`/`POP`/`PUSHFQ`, and bounded
//! `REP`/`REPE`/`REPNE` string ops (`RCX=2`) are included. Stack and branch
//! encodings use an INT3 trap trampoline on `sigaltstack`.
//!
//! This is an integration test so the signal handlers live in their own
//! process. Host execution is mutex-serialized.

#![cfg(target_arch = "x86_64")]
#![cfg(unix)]

#[path = "support/host_profile.rs"]
mod host_profile;
#[path = "support/host_vector.rs"]
mod host_vector;

use std::mem::{offset_of, MaybeUninit};
use std::ptr;
use std::sync::{LazyLock, Mutex};

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceCompletionError, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceValue, RegisterDelta, RegisterEnvironment,
};
use architectura::x86::decode::sem_index;
use architectura::x86::{coverage, profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, run_repeat_program_with_limits, AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec,
    ControlTransferInner, ControlTransferKind, DecodeContext, DecodeFeature,
    Decoder as ArchDecoder, EnabledFeatures, FpCmp, FpOp, FpUnOp, InsnView, LiftCtx,
    MemoryAccessRequest, NoDecodeState, NoState, OpaqueExpansion, RegisterDesc, RegisterId,
    RegisterRole, RegisterWritePolicy, RepeatProgramPart, ResourceLimits, SemanticCoverage,
};
use iced_x86::{
    Code, CpuidFeature, Decoder, Encoder, EncodingKind, FlowControl, Instruction, MemoryOperand,
    Mnemonic, OpCodeOperandKind, OpKind, Register, RflagsBits,
};

const VA: u64 = 0x1000;
const MXCSR_MASKED: u32 = 0x1F80;
const RFLAGS_ONE: u64 = 1 << 1;
const RFLAGS_CF: u64 = 1 << 0;
const RFLAGS_PF: u64 = 1 << 2;
const RFLAGS_AF: u64 = 1 << 4;
const RFLAGS_ZF: u64 = 1 << 6;
const RFLAGS_SF: u64 = 1 << 7;
const RFLAGS_DF: u64 = 1 << 10;
const RFLAGS_OF: u64 = 1 << 11;
const STATUS_MASK: u64 =
    RFLAGS_CF | RFLAGS_PF | RFLAGS_AF | RFLAGS_ZF | RFLAGS_SF | RFLAGS_OF | RFLAGS_DF;

const GPR_SLOTS: [Register; 4] = [Register::RAX, Register::RBX, Register::RCX, Register::RDX];
const GPR32_SLOTS: [Register; 4] = [Register::EAX, Register::EBX, Register::ECX, Register::EDX];
const GPR16_SLOTS: [Register; 4] = [Register::AX, Register::BX, Register::CX, Register::DX];
const GPR8_SLOTS: [Register; 4] = [Register::AL, Register::BL, Register::CL, Register::DL];
const GPR8H_SLOTS: [Register; 4] = [Register::AH, Register::BH, Register::CH, Register::DH];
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

const STRING_ARENA_LEN: usize = 4096;
const STRING_WINDOW_OFF: u64 = 0x180;
const STRING_WINDOW_LEN: usize = 640;
const STRING_RSI_OFF: u64 = 0x200;
const STRING_RDI_OFF: u64 = 0x280;
const STACK_TOP_OFF: u64 = 0x3E0;
const BRANCH_TARGET_OFF: u64 = 0x20;

/// One FXSAVE64 image: FCW 0, FSW 2 (TOP in 13:11), abridged FTW 4, FOP 6,
/// FIP 8, FDP 16, MXCSR 24, ST(i) at 32 + 16*i (logical order).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Fx([u8; 512]);

impl Fx {
    fn u16_at(&self, at: usize) -> u16 {
        u16::from_le_bytes([self.0[at], self.0[at + 1]])
    }
    fn u64_at(&self, at: usize) -> u64 {
        u64::from_le_bytes(self.0[at..at + 8].try_into().unwrap())
    }
    fn set(&mut self, at: usize, bytes: &[u8]) {
        self.0[at..at + bytes.len()].copy_from_slice(bytes);
    }
    fn project_error_pointers(&mut self, zero_idle: bool) {
        if zero_idle && self.u16_at(2) & 0x80 == 0 {
            self.0[6..24].fill(0);
        }
    }
    fn top(&self) -> usize {
        usize::from((self.u16_at(2) >> 11) & 7)
    }
    /// ST(i) as 10 bytes.
    fn st(&self, i: usize) -> [u8; 10] {
        self.0[32 + 16 * i..42 + 16 * i].try_into().unwrap()
    }
}

const X87_SEED_FIP: u64 = 0x0000_7f12_3456_7890;
const X87_SEED_FDP: u64 = 0x0000_7f65_4321_0000;

#[repr(C)]
#[derive(Clone, Copy)]
struct HostState {
    gpr: [u64; 16],
    rflags: u64,
    mxcsr: u32,
    _pad: u32,
    ymm: [[u8; 32]; 16],
    /// x87 state, restored before and saved after the host instruction.
    fx: Fx,
    /// Address the instruction ran at (FIP is compared relative to it).
    code: u64,
}

impl HostState {
    fn blank() -> Self {
        let mut fx = Fx([0; 512]);
        fx.set(0, &0x037fu16.to_le_bytes());
        fx.set(24, &MXCSR_MASKED.to_le_bytes());
        Self {
            gpr: [0; 16],
            rflags: RFLAGS_ONE,
            mxcsr: MXCSR_MASKED,
            _pad: 0,
            ymm: [[0; 32]; 16],
            fx,
            code: VA,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum HostFault {
    Ill,
    Segv,
    Fpe,
    Bus,
    Trap,
    #[allow(dead_code)]
    Other(i32),
}

impl HostFault {
    fn from_sig(sig: i32) -> Self {
        match sig {
            libc::SIGILL => Self::Ill,
            libc::SIGSEGV => Self::Segv,
            libc::SIGFPE => Self::Fpe,
            libc::SIGBUS => Self::Bus,
            libc::SIGTRAP => Self::Trap,
            other => Self::Other(other),
        }
    }
}

enum EncOp {
    Reg(Register),
    Imm(i32),
    Imm64(i64),
    Mem,
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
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
    .expect("long64 decode context")
}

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
            | Mnemonic::Rdpkru
            | Mnemonic::Wrpkru
            // Without UINTR, F3-prefixed CLUI/STUI execute as RDPKRU/WRPKRU.
            | Mnemonic::Clui
            | Mnemonic::Stui
            | Mnemonic::Wrfsbase
            | Mnemonic::Wrgsbase
            | Mnemonic::Swapgs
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
            | Mnemonic::Ptwrite
            | Mnemonic::Enqcmd
            | Mnemonic::Enqcmds
            | Mnemonic::Xlatb
            | Mnemonic::Maskmovq
            | Mnemonic::Pusha
            | Mnemonic::Pushad
            | Mnemonic::Popa
            | Mnemonic::Popad
            | Mnemonic::Emms
            | Mnemonic::Vzeroall
            | Mnemonic::Vzeroupper
            | Mnemonic::Ldmxcsr
            | Mnemonic::Stmxcsr
            | Mnemonic::Vldmxcsr
            | Mnemonic::Vstmxcsr
            | Mnemonic::Xsave
            | Mnemonic::Xsave64
            | Mnemonic::Xrstor
            | Mnemonic::Xrstor64
            | Mnemonic::Xsaveopt
            | Mnemonic::Xsaveopt64
            | Mnemonic::Xsaves
            | Mnemonic::Xsaves64
            | Mnemonic::Xrstors
            | Mnemonic::Xrstors64
            | Mnemonic::Xsavec
            | Mnemonic::Xsavec64
    )
}

fn operand_kind_is_memory_only(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::mem
            | OpCodeOperandKind::mem_offs
            | OpCodeOperandKind::mem_mpx
            | OpCodeOperandKind::mem_mib
            | OpCodeOperandKind::mem_vsib32x
            | OpCodeOperandKind::mem_vsib64x
            | OpCodeOperandKind::mem_vsib32y
            | OpCodeOperandKind::mem_vsib64y
            | OpCodeOperandKind::mem_vsib32z
            | OpCodeOperandKind::mem_vsib64z
            | OpCodeOperandKind::sibmem
            | OpCodeOperandKind::seg_rSI
            | OpCodeOperandKind::es_rDI
            | OpCodeOperandKind::seg_rDI
            | OpCodeOperandKind::seg_rBX_al
            | OpCodeOperandKind::farbr2_2
            | OpCodeOperandKind::farbr4_2
            | OpCodeOperandKind::br16_1
            | OpCodeOperandKind::br32_1
            | OpCodeOperandKind::br64_1
            | OpCodeOperandKind::br16_2
            | OpCodeOperandKind::br32_4
            | OpCodeOperandKind::br64_4
            | OpCodeOperandKind::xbegin_2
            | OpCodeOperandKind::xbegin_4
            | OpCodeOperandKind::brdisp_2
            | OpCodeOperandKind::brdisp_4
            | OpCodeOperandKind::r16_reg_mem
            | OpCodeOperandKind::r32_reg_mem
            | OpCodeOperandKind::r64_reg_mem
    )
}

fn operand_kind_is_system(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::cr_reg
            | OpCodeOperandKind::dr_reg
            | OpCodeOperandKind::tr_reg
            | OpCodeOperandKind::seg_reg
            | OpCodeOperandKind::es
            | OpCodeOperandKind::cs
            | OpCodeOperandKind::ss
            | OpCodeOperandKind::ds
            | OpCodeOperandKind::fs
            | OpCodeOperandKind::gs
            | OpCodeOperandKind::mm_or_mem
            | OpCodeOperandKind::mm_reg
            | OpCodeOperandKind::mm_rm
            | OpCodeOperandKind::bnd_or_mem_mpx
            | OpCodeOperandKind::bnd_reg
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
    )
}

fn operand_kind_is_string_mem(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::seg_rSI | OpCodeOperandKind::es_rDI | OpCodeOperandKind::seg_rDI
    )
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

fn is_string_form(code: Code) -> bool {
    code.op_code()
        .op_kinds()
        .iter()
        .any(|kind| operand_kind_is_string_mem(*kind))
}

fn uses_string_memory(instr: &Instruction) -> bool {
    (0..instr.op_count()).any(|i| op_kind_is_string_mem(instr.op_kind(i)))
}

fn uses_high8(instr: &Instruction) -> bool {
    (0..instr.op_count()).any(|i| {
        matches!(
            instr.op_register(i),
            Register::AH | Register::BH | Register::CH | Register::DH
        )
    })
}

fn is_mixed_width_alias(instr: &Instruction) -> bool {
    let mut xmm = [false; 16];
    let mut ymm = [false; 16];
    for i in 0..instr.op_count() {
        let reg = instr.op_register(i);
        let n = reg.number();
        if n >= 16 {
            continue;
        }
        if reg.is_xmm() {
            xmm[n] = true;
        }
        if reg.is_ymm() {
            ymm[n] = true;
        }
    }
    xmm.iter().zip(ymm).any(|(&x, y)| x && y)
}

fn pick_operand(kind: OpCodeOperandKind, slot: usize, imm: i32) -> Option<EncOp> {
    let slot = slot % 4;
    Some(match kind {
        OpCodeOperandKind::None => return None,
        OpCodeOperandKind::r8_or_mem | OpCodeOperandKind::r8_reg | OpCodeOperandKind::r8_opcode => {
            EncOp::Reg(GPR8_SLOTS[slot])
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
        OpCodeOperandKind::r64_or_mem
        | OpCodeOperandKind::r64_or_mem_mpx
        | OpCodeOperandKind::r64_reg
        | OpCodeOperandKind::r64_rm
        | OpCodeOperandKind::r64_opcode
        | OpCodeOperandKind::r64_vvvv => EncOp::Reg(GPR_SLOTS[slot]),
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
        OpCodeOperandKind::rax => EncOp::Reg(Register::RAX),
        // x87 register forms: ST(0) and ST(1) (both seeded non-empty).
        OpCodeOperandKind::st0 => EncOp::Reg(Register::ST0),
        OpCodeOperandKind::sti_opcode => EncOp::Reg(Register::ST1),
        OpCodeOperandKind::imm4_m2z
        | OpCodeOperandKind::imm8
        | OpCodeOperandKind::imm8sex16
        | OpCodeOperandKind::imm8sex32
        | OpCodeOperandKind::imm8sex64 => EncOp::Imm(imm as i8 as i32),
        OpCodeOperandKind::imm8_const_1 => EncOp::Imm(1),
        OpCodeOperandKind::imm16 => EncOp::Imm(imm as i16 as i32),
        OpCodeOperandKind::imm32 | OpCodeOperandKind::imm32sex64 => EncOp::Imm(imm),
        OpCodeOperandKind::imm64 => EncOp::Imm64(i64::from(imm)),
        _ => return None,
    })
}

fn build_instruction(code: Code, imm: i32) -> Option<Instruction> {
    let info = code.op_code();
    if !info.mode64() {
        return None;
    }
    match code.encoding() {
        EncodingKind::Legacy | EncodingKind::VEX | EncodingKind::EVEX => {}
        _ => return None,
    }
    if denied_mnemonic(code.mnemonic()) {
        return None;
    }
    let count = info.op_count() as usize;
    let mut ops = Vec::with_capacity(count);
    for i in 0..count {
        let kind = info.op_kind(i as u32);
        if operand_kind_is_system(kind) {
            return None;
        }
        if operand_kind_is_string_mem(kind) {
            continue;
        }
        if operand_kind_is_memory_only(kind) {
            return None;
        }
        ops.push(pick_operand(kind, i, imm)?);
    }
    assemble(code, &ops)
}

fn rsi_mem() -> MemoryOperand {
    MemoryOperand::with_base(Register::RSI)
}

fn assemble(code: Code, ops: &[EncOp]) -> Option<Instruction> {
    if ops.len() != code.op_code().op_count() as usize {
        return None;
    }
    let mem = rsi_mem();
    let built = match ops {
        [] => Ok(Instruction::with(code)),
        [EncOp::Reg(a)] => Instruction::with1(code, *a),
        [EncOp::Imm(a)] => Instruction::with1(code, *a),
        [EncOp::Imm64(a)] => Instruction::with1(code, i32::try_from(*a).ok()?),
        [EncOp::Mem] => Instruction::with1(code, mem),
        [EncOp::Reg(a), EncOp::Reg(b)] => Instruction::with2(code, *a, *b),
        [EncOp::Reg(a), EncOp::Imm(b)] => Instruction::with2(code, *a, *b),
        [EncOp::Reg(a), EncOp::Imm64(b)] => Instruction::with2(code, *a, *b),
        [EncOp::Reg(a), EncOp::Mem] => Instruction::with2(code, *a, mem),
        [EncOp::Mem, EncOp::Reg(a)] => Instruction::with2(code, mem, *a),
        [EncOp::Mem, EncOp::Imm(a)] => Instruction::with2(code, mem, *a),
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Reg(c)] => Instruction::with3(code, *a, *b, *c),
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Imm(c)] => Instruction::with3(code, *a, *b, *c),
        [EncOp::Reg(a), EncOp::Mem, EncOp::Imm(c)] => Instruction::with3(code, *a, mem, *c),
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Mem] => Instruction::with3(code, *a, *b, mem),
        [EncOp::Reg(a), EncOp::Mem, EncOp::Reg(c)] => Instruction::with3(code, *a, mem, *c),
        [EncOp::Mem, EncOp::Reg(a), EncOp::Reg(b)] => Instruction::with3(code, mem, *a, *b),
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Reg(c), EncOp::Reg(d)] => {
            Instruction::with4(code, *a, *b, *c, *d)
        }
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Reg(c), EncOp::Imm(d)] => {
            Instruction::with4(code, *a, *b, *c, *d)
        }
        [EncOp::Reg(a), EncOp::Reg(b), EncOp::Mem, EncOp::Imm(d)] => {
            Instruction::with4(code, *a, *b, mem, *d)
        }
        _ => return None,
    };
    let instr = built.ok()?;
    if instr.has_lock_prefix() || instr.is_stack_instruction() || is_branch_flow(&instr) {
        return None;
    }
    for i in 0..instr.op_count() {
        let kind = instr.op_kind(i);
        if op_kind_is_string_mem(kind) || kind == OpKind::Memory {
            continue;
        }
        if matches!(
            kind,
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
        ) {
            continue;
        }
        if !matches!(
            kind,
            OpKind::Register
                | OpKind::Immediate8
                | OpKind::Immediate8_2nd
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate64
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
                | OpKind::Immediate8to64
                | OpKind::Immediate32to64
        ) {
            return None;
        }
        if kind == OpKind::Register {
            let reg = instr.op_register(i);
            if matches!(
                reg,
                Register::RSP
                    | Register::ESP
                    | Register::SP
                    | Register::SPL
                    | Register::RIP
                    | Register::EIP
                    | Register::RSI
                    | Register::ESI
                    | Register::SI
                    | Register::SIL
            ) || reg.is_cr()
                || reg.is_dr()
                || reg.is_segment_register()
                || (Register::TMM0..=Register::TMM7).contains(&reg)
            {
                return None;
            }
        }
    }
    Some(instr)
}

fn encode(instr: &Instruction) -> Option<Vec<u8>> {
    let mut encoder = Encoder::new(64);
    encoder.encode(instr, VA).ok()?;
    Some(encoder.take_buffer())
}

fn uses_vector(instr: &Instruction) -> bool {
    (0..instr.op_count()).any(|i| {
        let reg = instr.op_register(i);
        reg.is_xmm() || reg.is_ymm() || reg.is_zmm()
    })
}

fn uses_ymm(instr: &Instruction) -> bool {
    (0..instr.op_count()).any(|i| instr.op_register(i).is_ymm())
}

fn is_classic_avx(instr: &Instruction) -> bool {
    if instr.encoding() != EncodingKind::VEX {
        return false;
    }
    instr.code().cpuid_features().iter().any(|feature| {
        matches!(
            *feature,
            CpuidFeature::AVX
                | CpuidFeature::AVX2
                | CpuidFeature::FMA
                | CpuidFeature::F16C
                | CpuidFeature::FMA4
                | CpuidFeature::AVX_VNNI
                | CpuidFeature::AVX_VNNI_INT8
                | CpuidFeature::AVX_VNNI_INT16
                | CpuidFeature::AVX_NE_CONVERT
                | CpuidFeature::SHA512
                | CpuidFeature::SM3
                | CpuidFeature::SM4
                | CpuidFeature::VAES
                | CpuidFeature::VPCLMULQDQ
                | CpuidFeature::GFNI
        )
    })
}

fn dest_size_bytes(instr: &Instruction) -> Option<usize> {
    if instr.op_count() == 0 || instr.op_kind(0) != OpKind::Register {
        return None;
    }
    let bytes = instr.op_register(0).size();
    if bytes == 0 {
        None
    } else {
        Some(bytes)
    }
}

fn status_flags_read(instr: &Instruction) -> u64 {
    let read = instr.rflags_read();
    let mut mask = 0;
    if read & RflagsBits::CF != 0 {
        mask |= RFLAGS_CF;
    }
    if read & RflagsBits::PF != 0 {
        mask |= RFLAGS_PF;
    }
    if read & RflagsBits::AF != 0 {
        mask |= RFLAGS_AF;
    }
    if read & RflagsBits::ZF != 0 {
        mask |= RFLAGS_ZF;
    }
    if read & RflagsBits::SF != 0 {
        mask |= RFLAGS_SF;
    }
    if read & RflagsBits::OF != 0 {
        mask |= RFLAGS_OF;
    }
    if read & RflagsBits::DF != 0 {
        mask |= RFLAGS_DF;
    }
    mask
}

fn note_compared(instr: &Instruction, start: &HostState, stats: &mut Stats) {
    stats.compared += 1;
    match dest_size_bytes(instr) {
        Some(1) => stats.compared_w8 += 1,
        Some(2) => stats.compared_w16 += 1,
        Some(4) => stats.compared_w32 += 1,
        Some(8) => stats.compared_w64 += 1,
        Some(16) => stats.compared_w128 += 1,
        Some(32) => stats.compared_w256 += 1,
        _ => {}
    }
    if status_flags_read(instr) != 0 {
        stats.flag_sensitive_compared += 1;
    }
    if uses_high8(instr) {
        stats.compared_ah += 1;
    }
    if uses_string_memory(instr)
        || instr.mnemonic() == Mnemonic::Cld
        || instr.mnemonic() == Mnemonic::Std
    {
        stats.compared_df += 1;
    }
    if has_rep(instr) {
        stats.compared_rep += 1;
        if start.rflags & RFLAGS_DF != 0 {
            stats.compared_rep_bwd += 1;
        } else {
            stats.compared_rep_fwd += 1;
        }
    }
    if is_mixed_width_alias(instr) {
        stats.compared_mixed_width += 1;
    }
    if uses_explicit_memory(instr) {
        stats.compared_mem += 1;
    }
    if (0..instr.op_count()).any(|i| {
        let r = instr.op_register(i);
        (Register::MM0..=Register::MM7).contains(&r)
    }) {
        stats.compared_mmx += 1;
    }
    if !is_classic_avx(instr) {
        return;
    }
    stats.avx_compared += 1;
    if uses_ymm(instr) {
        stats.ymm_compared += 1;
    }
    if instr.code().cpuid_features().contains(&CpuidFeature::AVX2) {
        stats.avx2_compared += 1;
    }
}

fn fill_state(pattern: u64, rflags: u64, uses_vec: bool) -> HostState {
    let mut state = HostState::blank();
    for (gpr_index, slot) in state.gpr.iter_mut().enumerate() {
        *slot = pattern.rotate_left((gpr_index as u32 * 7) & 63) ^ (gpr_index as u64);
    }
    state.gpr[4] = 0;
    state.rflags = rflags;
    if uses_vec {
        for (vec_index, ymm) in state.ymm.iter_mut().enumerate() {
            let limb = pattern.rotate_left((vec_index as u32 * 11) & 63) ^ 0x9E37_79B9_7F4A_7C15;
            for (byte_index, byte) in ymm.iter_mut().enumerate() {
                *byte = (limb >> ((byte_index % 8) * 8)) as u8 ^ byte_index as u8;
            }
        }
    }
    // x87: default masked control word, TOP = 4 with ST(0)..ST(3) (physical
    // 4..7) holding normal finite values, recognisable last pointers.
    state.fx.set(2, &(4u16 << 11).to_le_bytes());
    state.fx.0[4] = 0xF0;
    state.fx.set(6, &0x01D9u16.to_le_bytes());
    state.fx.set(8, &X87_SEED_FIP.to_le_bytes());
    state.fx.set(16, &X87_SEED_FDP.to_le_bytes());
    for logical in 0..4 {
        let bits = pattern.rotate_left(logical as u32 * 9) ^ 0x5DEE_CE66_D1CE_4E5B;
        let mut value = [0u8; 10];
        value[..8].copy_from_slice(&(bits | (1 << 63)).to_le_bytes());
        let sign = if bits & 1 != 0 { 0x8000u16 } else { 0 };
        let exponent = 0x3FFF - 8 + (logical as u16 & 0xF);
        value[8..].copy_from_slice(&(sign | exponent).to_le_bytes());
        state.fx.set(32 + 16 * logical, &value);
    }
    state
}

fn seed_states(instr: &Instruction) -> Vec<HostState> {
    let uses_vec = uses_vector(instr);
    let patterns: [u64; 8] = [
        0,
        u64::MAX,
        0xAAAA_AAAA_AAAA_AAAA,
        0x5555_5555_5555_5555,
        0x8000_0000_0000_0000,
        1,
        0x0123_4567_89AB_CDEF,
        0xFEDC_BA98_7654_3210,
    ];
    let mixed_flags = [
        RFLAGS_ONE,
        RFLAGS_ONE | STATUS_MASK,
        RFLAGS_ONE | RFLAGS_CF | RFLAGS_OF,
        RFLAGS_ONE | RFLAGS_ZF | RFLAGS_SF | RFLAGS_PF | RFLAGS_AF,
    ];
    let mut out = Vec::new();
    for (index, &pattern) in patterns.iter().enumerate() {
        out.push(fill_state(
            pattern,
            mixed_flags[index % mixed_flags.len()],
            uses_vec,
        ));
    }
    let mut reads = status_flags_read(instr);
    if uses_string_memory(instr) || has_rep(instr) {
        reads |= RFLAGS_DF;
    }
    if reads != 0 {
        let mut flag_combos = vec![RFLAGS_ONE, RFLAGS_ONE | reads];
        for bit in [
            RFLAGS_CF, RFLAGS_PF, RFLAGS_AF, RFLAGS_ZF, RFLAGS_SF, RFLAGS_OF, RFLAGS_DF,
        ] {
            if reads & bit != 0 {
                flag_combos.push(RFLAGS_ONE | bit);
            }
        }
        if reads & RFLAGS_CF != 0 && reads & RFLAGS_ZF != 0 {
            flag_combos.push(RFLAGS_ONE | RFLAGS_CF | RFLAGS_ZF);
        }
        if reads & RFLAGS_SF != 0 && reads & RFLAGS_OF != 0 {
            flag_combos.push(RFLAGS_ONE | RFLAGS_SF | RFLAGS_OF);
        }
        flag_combos.sort_unstable();
        flag_combos.dedup();
        for &pattern in &[0, u64::MAX, 0x0123_4567_89AB_CDEF] {
            for &flags in &flag_combos {
                out.push(fill_state(pattern, flags, uses_vec));
            }
        }
    }
    if uses_data_arena(instr) || needs_trap(instr) {
        prepare_string_arena();
        let bit_op = matches!(
            instr.mnemonic(),
            Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc
        );
        for state in &mut out {
            bind_data_pointers(instr, state);
            if instr.has_rep_prefix() || instr.has_repe_prefix() || instr.has_repne_prefix() {
                state.gpr[1] = 2;
            }
            if bit_op {
                for (cid, slot) in state.gpr.iter_mut().enumerate() {
                    if cid == 4 || cid == 6 || cid == 7 {
                        continue;
                    }
                    *slot &= 0x3f;
                }
            }
        }
    }
    out
}

fn undefined_status_mask(instr: &Instruction) -> u64 {
    let undef = instr.rflags_undefined();
    let mut mask = 0;
    if undef & RflagsBits::CF != 0 {
        mask |= RFLAGS_CF;
    }
    if undef & RflagsBits::PF != 0 {
        mask |= RFLAGS_PF;
    }
    if undef & RflagsBits::AF != 0 {
        mask |= RFLAGS_AF;
    }
    if undef & RflagsBits::ZF != 0 {
        mask |= RFLAGS_ZF;
    }
    if undef & RflagsBits::SF != 0 {
        mask |= RFLAGS_SF;
    }
    if undef & RflagsBits::OF != 0 {
        mask |= RFLAGS_OF;
    }
    if undef & RflagsBits::DF != 0 {
        mask |= RFLAGS_DF;
    }
    mask
}

fn apply_register_delta(state: &mut HostState, delta: &RegisterDelta, encoding: EncodingKind) {
    let id = delta.register.id;
    if id.role == RegisterRole::Flag {
        let mask = match id.cid {
            cid if cid == regmap::CF => RFLAGS_CF,
            cid if cid == regmap::PF => RFLAGS_PF,
            cid if cid == regmap::AF => RFLAGS_AF,
            cid if cid == regmap::ZF => RFLAGS_ZF,
            cid if cid == regmap::SF => RFLAGS_SF,
            cid if cid == regmap::OF => RFLAGS_OF,
            cid if cid == regmap::DF => RFLAGS_DF,
            _ => return,
        };
        if delta.value.low_u64() != 0 {
            state.rflags |= mask;
        } else {
            state.rflags &= !mask;
        }
        return;
    }
    if id.role == RegisterRole::Physical && id.cid < 16 {
        let cid = id.cid as usize;
        let value = delta.value.low_u64();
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
        && id.cid < regmap::VEC_BASE + 16
    {
        let vec = (id.cid - regmap::VEC_BASE) as usize;
        host_vector::apply_delta(&mut state.ymm[vec], delta, encoding);
    }
}

fn string_arena_ptr() -> *mut u8 {
    // Corpus preflights also initialize these bytes while other tests are executing.
    struct Arena(*mut u8);
    impl Drop for Arena {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.0.cast(), STRING_ARENA_LEN) };
        }
    }
    thread_local! {
        static ARENA: Arena = {
            let mapped = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    STRING_ARENA_LEN,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_32BIT,
                    -1,
                    0,
                )
            };
            assert!(mapped != libc::MAP_FAILED);
            Arena(mapped.cast())
        };
    }
    ARENA.with(|arena| arena.0)
}

fn string_arena_addr() -> u64 {
    string_arena_ptr() as u64
}

#[test]
fn concurrent_cpu_tests_have_independent_data_arenas() {
    let active = string_arena_addr();
    let other = std::thread::spawn(string_arena_addr).join().unwrap();
    assert_ne!(active, other);
}

static DIFF_LOCK: Mutex<()> = Mutex::new(());

fn prepare_string_arena() {
    let ptr = string_arena_ptr();
    unsafe {
        for index in 0..STRING_ARENA_LEN {
            *ptr.add(index) = 0xA5 ^ index as u8;
        }
        // A valid MXCSR where an FXRSTOR image at `[RSI]` keeps it (bytes
        // 24..27), so the restore runs instead of raising #GP on the arena
        // pattern's reserved bits. Every other byte keeps the pattern.
        let mxcsr = (STRING_RSI_OFF + 24) as usize;
        ptr::copy_nonoverlapping(MXCSR_MASKED.to_le_bytes().as_ptr(), ptr.add(mxcsr), 4);
    }
}

/// MXCSR_MASK reported by this CPU's FXSAVE (capability input for archsem).
fn host_mxcsr_mask() -> u32 {
    static MASK: LazyLock<u32> = LazyLock::new(|| {
        #[repr(C, align(16))]
        struct Area([u8; 512]);
        let mut area = Area([0; 512]);
        unsafe {
            core::arch::asm!("fxsave64 [{0}]", in(reg) area.0.as_mut_ptr(), options(nostack));
        }
        match u32::from_le_bytes(area.0[28..32].try_into().unwrap()) {
            0 => 0xFFBF,
            mask => mask,
        }
    });
    *MASK
}

fn snapshot_string_window() -> [u8; STRING_WINDOW_LEN] {
    let mut out = [0u8; STRING_WINDOW_LEN];
    unsafe {
        ptr::copy_nonoverlapping(
            string_arena_ptr().add(STRING_WINDOW_OFF as usize),
            out.as_mut_ptr(),
            STRING_WINDOW_LEN,
        );
    }
    out
}

fn gpr_parent(register: RegisterDesc) -> Option<RegisterDesc> {
    if register.id.role != RegisterRole::Physical || register.id.cid >= 16 {
        return None;
    }
    Some(regmap::gpr(register.id.cid, 64))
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

struct HostFpEnv {
    inner: ConcreteEnvironment,
    /// When non-empty, the only mapped linear bytes: an access reaching
    /// outside them raises a restartable `#PF` before it is performed.
    mapped: Vec<std::ops::Range<u64>>,
    /// Mapped bytes a store (or write probe) may not write: such an access
    /// raises the same restartable `#PF`.
    read_only: Vec<std::ops::Range<u64>>,
    /// Linear bytes `[lo, hi)` of the access that raised that `#PF`.
    page_fault: Option<(u64, u64)>,
    /// Whether that access was a store or write probe.
    page_fault_store: bool,
}

/// The page fault the `mapped` window raises.
const PAGE_FAULT: architectura_core::FaultKind = architectura_core::FaultKind::new(
    "#PF",
    architectura_core::FaultTrigger::Page,
    architectura_core::FaultClass::Fault,
);

impl HostFpEnv {
    fn new() -> Self {
        Self {
            inner: ConcreteEnvironment::new(),
            mapped: Vec::new(),
            read_only: Vec::new(),
            page_fault: None,
            page_fault_store: false,
        }
    }

    fn check_mapped(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        access: architectura::reference::MemoryAccessKind,
    ) -> Result<(), EnvironmentError> {
        if self.mapped.is_empty() {
            return Ok(());
        }
        let lo = address.low_u64();
        let hi = lo.saturating_add(u64::from(request.data_width_bits.div_ceil(8)));
        let denied = |range: &std::ops::Range<u64>| range.start < hi && lo < range.end;
        let writes = access != architectura::reference::MemoryAccessKind::Load;
        if self
            .mapped
            .iter()
            .any(|range| range.start <= lo && hi <= range.end)
            && !(writes && self.read_only.iter().any(denied))
        {
            return Ok(());
        }
        self.page_fault = Some((lo, hi));
        self.page_fault_store = writes;
        Err(EnvironmentError::architectural_memory_fault(
            PAGE_FAULT, access, 1,
        ))
    }

    fn set_register(&mut self, register: RegisterDesc, value: BitVector) {
        self.write_register(register, &value, RegisterWritePolicy::Default)
            .expect("host env register init");
    }

    fn initialize_memory_bytes(
        &mut self,
        space: AddrSpace,
        base: &BitVector,
        bytes: &[u8],
    ) -> Result<(), EnvironmentError> {
        self.inner.initialize_memory_bytes(space, base, bytes)
    }

    fn memory_byte(&self, space: AddrSpace, address: &BitVector) -> Option<u8> {
        self.inner.memory_byte(space, address)
    }

    fn snapshot_string_window(&self) -> [u8; STRING_WINDOW_LEN] {
        let mut out = [0xFFu8; STRING_WINDOW_LEN];
        let base = string_arena_addr() + STRING_WINDOW_OFF;
        for (index, byte) in out.iter_mut().enumerate() {
            let address = BitVector::from_u64(base + index as u64, 64).expect("arena address");
            if let Some(value) = self.memory_byte(AddrSpace::Data, &address) {
                *byte = value;
            }
        }
        out
    }
}

impl RegisterEnvironment for HostFpEnv {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        if let Some(parent) = gpr_parent(register) {
            let full = self.inner.read_register(parent)?;
            return Ok(extract_gpr(
                full.low_u64(),
                register.id.offset,
                register.bits,
            ));
        }
        if let Some(parent) = host_vector::parent(register) {
            return host_vector::read(&mut self.inner, parent, register);
        }
        self.inner.read_register(register)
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
                Err(_) if register.bits == 64 && register.id.offset == 0 => {
                    return self
                        .inner
                        .write_register(parent, value, RegisterWritePolicy::Default);
                }
                Err(error) => return Err(error),
            };
            let previous = extract_gpr(previous_full.low_u64(), register.id.offset, register.bits);
            let next = deposit_gpr(
                previous_full.low_u64(),
                register.id.offset,
                register.bits,
                value.low_u64(),
            );
            self.inner.write_register(
                parent,
                &BitVector::from_u64(next, 64)
                    .map_err(|error| env_fail("register write", error))?,
                RegisterWritePolicy::Default,
            )?;
            return Ok(Some(previous));
        }
        if let Some(parent) = host_vector::parent(register) {
            return host_vector::write(&mut self.inner, parent, register, value, policy);
        }
        self.inner.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for HostFpEnv {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.check_mapped(
            address,
            request,
            architectura::reference::MemoryAccessKind::Load,
        )?;
        self.inner.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.check_mapped(
            address,
            request,
            architectura::reference::MemoryAccessKind::Store,
        )?;
        self.inner.store_memory(address, value, request)
    }
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.check_mapped(
            address,
            request,
            architectura::reference::MemoryAccessKind::Store,
        )?;
        self.inner.probe_store_memory(address, request)
    }
}

impl ChoiceEnvironment for HostFpEnv {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let correlation = spec.request.correlation;
        if let Some(value) = correlation.and_then(|key| host_profile::choice(key.0)) {
            return BitVector::from_u64(value, spec.request.bits)
                .map_err(|error| env_fail("choice", error));
        }
        self.inner.choose(spec, context)
    }
}

impl OpaqueEnvironment for HostFpEnv {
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

fn host_cmp_f32(pred: FpCmp, left: u32, right: u32) -> bool {
    let a = f32::from_bits(left);
    let b = f32::from_bits(right);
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

fn host_cmp_f64(pred: FpCmp, left: u64, right: u64) -> bool {
    let a = f64::from_bits(left);
    let b = f64::from_bits(right);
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

impl FloatingPointEnvironment for HostFpEnv {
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
                    let value = BitVector::from_u64(value, *bits).map_err(|error| {
                        EnvironmentError::failure("floating point", error.to_string())
                    })?;
                    return Ok((value, 0));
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
                BitVector::from_u64(u64::from(bits), 32).map_err(|error| {
                    EnvironmentError::failure("floating point", error.to_string())
                })?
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
                BitVector::from_u64(bits, 64).map_err(|error| {
                    EnvironmentError::failure("floating point", error.to_string())
                })?
            }
            FloatingPointRequest::Unary {
                op: FpUnOp::Sqrt,
                value,
                bits: 32,
                ..
            } => BitVector::from_u64(
                u64::from(f32::from_bits(value.low_u64() as u32).sqrt().to_bits()),
                32,
            )
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?,
            FloatingPointRequest::Unary {
                op: FpUnOp::Sqrt,
                value,
                bits: 64,
                ..
            } => BitVector::from_u64(f64::from_bits(value.low_u64()).sqrt().to_bits(), 64)
                .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?,
            FloatingPointRequest::Unary {
                op: FpUnOp::Neg,
                value,
                bits: 32,
                ..
            } => BitVector::from_u64(value.low_u64() ^ (1 << 31), 32)
                .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?,
            FloatingPointRequest::Unary {
                op: FpUnOp::Neg,
                value,
                bits: 64,
                ..
            } => BitVector::from_u64(value.low_u64() ^ (1 << 63), 64)
                .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?,
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits: 32,
            } => {
                let bit = u64::from(host_cmp_f32(
                    *predicate,
                    left.low_u64() as u32,
                    right.low_u64() as u32,
                ));
                BitVector::from_u64(bit, 1).map_err(|error| {
                    EnvironmentError::failure("floating point", error.to_string())
                })?
            }
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits: 64,
            } => {
                let bit = u64::from(host_cmp_f64(*predicate, left.low_u64(), right.low_u64()));
                BitVector::from_u64(bit, 1).map_err(|error| {
                    EnvironmentError::failure("floating point", error.to_string())
                })?
            }
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits: 32,
                ..
            } => BitVector::from_u64(
                u64::from(
                    f32::from_bits(left.low_u64() as u32)
                        .mul_add(
                            f32::from_bits(right.low_u64() as u32),
                            f32::from_bits(addend.low_u64() as u32),
                        )
                        .to_bits(),
                ),
                32,
            )
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?,
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits: 64,
                ..
            } => BitVector::from_u64(
                f64::from_bits(left.low_u64())
                    .mul_add(
                        f64::from_bits(right.low_u64()),
                        f64::from_bits(addend.low_u64()),
                    )
                    .to_bits(),
                64,
            )
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?,
            _ => return Err(fail("request outside host IEEE oracle")),
        };
        Ok((value, 0))
    }
}

struct ArchsemOutcome {
    state: HostState,
    /// The architectural exit's fault name.
    fault: Option<&'static str>,
    /// TILECFG afterwards, when the host OS enabled AMX.
    tiles: Option<[u8; 64]>,
    mem: Option<[u8; STRING_WINDOW_LEN]>,
}

fn start_uses_string_arena(start: &HostState) -> bool {
    let addr = string_arena_addr();
    let end = addr + STRING_ARENA_LEN as u64;
    [4usize, 6, 7].iter().any(|&cid| {
        let value = start.gpr[cid];
        value >= addr && value < end
    })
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
    emitter: &mut ReferenceEmitter<'_, HostFpEnv>,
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
            let mut context = LiftCtx {
                emitter: &mut *emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).expect("long64 profile"),
                insn_va,
                next_va,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut *arch_state,
            };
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
            let mut context = LiftCtx {
                emitter: &mut *emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).expect("long64 profile"),
                insn_va,
                next_va,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut *arch_state,
            };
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
        // one leaves its count, pointer and store progress committed.
        architectura_core::IrEmitter::commit_effects(&mut *emitter);
        if !continue_loop {
            break;
        }
    }
    control
}

/// Full x87 tag of a non-empty register from its contents.
fn x87_tag(value: &[u8; 10]) -> u16 {
    let mantissa = u64::from_le_bytes(value[..8].try_into().unwrap());
    let exponent = u16::from_le_bytes([value[8], value[9]]) & 0x7FFF;
    if exponent == 0 && mantissa == 0 {
        1
    } else if exponent == 0 || exponent == 0x7FFF || mantissa >> 63 == 0 {
        2
    } else {
        0
    }
}

fn x87_physical(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, regmap::ARCH, bits)
}

/// Seed archsem's x87 state (physical registers, separate TOP, full tags,
/// pointers, this host's pointer width and deprecated selectors) from an
/// FXSAVE image.
fn seed_x87(environment: &mut HostFpEnv, fx: &Fx) {
    let bv = |value: u64, bits: u16| BitVector::from_u64(value, bits).unwrap();
    let top = fx.top();
    let mut tags = 0u16;
    for logical in 0..8 {
        let physical = (top + logical) & 7;
        let value = fx.st(logical);
        let tag = if fx.0[4] & (1 << physical) != 0 {
            x87_tag(&value)
        } else {
            3
        };
        tags |= tag << (2 * physical);
        let low = u64::from_le_bytes(value[..8].try_into().unwrap());
        let high = u64::from(u16::from_le_bytes([value[8], value[9]]));
        environment.set_register(
            x87_physical(regmap::ST_BASE + physical as u32, 80),
            BitVector::from_limbs(80, &[low, high]).unwrap(),
        );
    }
    environment.set_register(
        x87_physical(regmap::FPCW, 16),
        bv(u64::from(fx.u16_at(0)), 16),
    );
    environment.set_register(
        x87_physical(regmap::FPSW, 16),
        bv(u64::from(fx.u16_at(2)), 16),
    );
    environment.set_register(x87_physical(regmap::X87_TOP, 3), bv(top as u64, 3));
    environment.set_register(x87_physical(regmap::FPTW, 16), bv(u64::from(tags), 16));
    environment.set_register(
        regmap::system(regmap::FPU_OP, 16),
        bv(u64::from(fx.u16_at(6)), 16),
    );
    environment.set_register(regmap::system(regmap::FPU_IP, 64), bv(fx.u64_at(8), 64));
    environment.set_register(regmap::system(regmap::FPU_DP, 64), bv(fx.u64_at(16), 64));
    environment.set_register(regmap::system(regmap::FPU_CS, 16), bv(0, 16));
    environment.set_register(regmap::system(regmap::FPU_DS, 16), bv(0, 16));
    environment.set_register(
        regmap::system(regmap::FPU_POINTER_BITS, 8),
        bv(host_profile::FX.fip_bits, 8),
    );
    environment.set_register(regmap::system(regmap::FPU_POINTER_KNOWN_BITS, 8), bv(64, 8));
    // CR4.OSFXSR is set (FXSAVE/FXRSTOR transfer MXCSR and XMM) and the
    // CPU's MXCSR_MASK is this host's.
    environment.set_register(regmap::system(regmap::FPU_RESTORE_SSE, 1), bv(1, 1));
    environment.set_register(
        regmap::system(regmap::MXCSR_MASK, 32),
        bv(u64::from(host_mxcsr_mask()), 32),
    );
    for segment in 0..6 {
        environment.set_register(regmap::system(regmap::SEG_BASE + segment, 16), bv(0, 16));
    }
}

/// Fold archsem's final x87 state back into an FXSAVE image (FSW with the
/// separate TOP in 13:11, tags abridged).
fn read_x87(environment: &mut HostFpEnv, fx: &mut Fx) {
    let mut read = |register: RegisterDesc| environment.read_register(register).ok();
    if let Some(value) = read(x87_physical(regmap::FPCW, 16)) {
        fx.set(0, &(value.low_u64() as u16).to_le_bytes());
    }
    let top =
        read(x87_physical(regmap::X87_TOP, 3)).map_or(fx.top() as u16, |v| v.low_u64() as u16);
    if let Some(value) = read(x87_physical(regmap::FPSW, 16)) {
        let fsw = (value.low_u64() as u16 & !0x3800) | ((top & 7) << 11);
        fx.set(2, &fsw.to_le_bytes());
    }
    if let Some(value) = read(x87_physical(regmap::FPTW, 16)) {
        let tags = value.low_u64();
        fx.0[4] = (0..8).fold(0u8, |acc, p| {
            if (tags >> (2 * p)) & 3 != 3 {
                acc | (1 << p)
            } else {
                acc
            }
        });
    }
    if let Some(value) = read(regmap::system(regmap::FPU_OP, 16)) {
        fx.set(6, &((value.low_u64() as u16) & 0x7FF).to_le_bytes());
    }
    if let Some(value) = read(regmap::system(regmap::FPU_IP, 64)) {
        fx.set(8, &value.low_u64().to_le_bytes());
    }
    if let Some(value) = read(regmap::system(regmap::FPU_DP, 64)) {
        fx.set(16, &value.low_u64().to_le_bytes());
    }
    for logical in 0..8 {
        let physical = (usize::from(top) + logical) & 7;
        if let Some(value) = read(x87_physical(regmap::ST_BASE + physical as u32, 80)) {
            let limbs = value.limbs();
            let mut bytes = [0u8; 10];
            bytes[..8].copy_from_slice(&limbs[0].to_le_bytes());
            let high = limbs.get(1).copied().unwrap_or(0) as u16;
            bytes[8..].copy_from_slice(&high.to_le_bytes());
            fx.set(32 + 16 * logical, &bytes);
        }
    }
}

const FSW_C0_C2_C3: u16 = (1 << 8) | (1 << 10) | (1 << 14);

/// Whether FSW C0/C2/C3 are architecturally defined after `instr` (the SDM
/// leaves them undefined for most x87 data instructions).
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

/// x87 differences between the host and archsem FXSAVE images. FIP is
/// compared relative to the address each side executed at.
fn compare_x87(instr: &Instruction, host: &HostState, asem: &HostState) -> Vec<String> {
    let fsw_mask = if x87_condition_codes_defined(instr) {
        u16::MAX
    } else {
        !FSW_C0_C2_C3
    };
    // A recorded FIP points at the instruction, which ran at a different
    // address on each side; every other value (seed, FNINIT's zero, an
    // image-loaded pointer) is compared as is.
    let fip = |state: &HostState| {
        let fip = state.fx.u64_at(8);
        let offset = fip.wrapping_sub(state.code);
        if offset < 16 {
            offset
        } else {
            fip
        }
    };
    let fields = [
        (
            "fcw",
            u64::from(host.fx.u16_at(0)),
            u64::from(asem.fx.u16_at(0)),
        ),
        (
            "fsw",
            u64::from(host.fx.u16_at(2) & fsw_mask),
            u64::from(asem.fx.u16_at(2) & fsw_mask),
        ),
        (
            "ftw(abridged)",
            u64::from(host.fx.0[4]),
            u64::from(asem.fx.0[4]),
        ),
        (
            "fop",
            u64::from(host.fx.u16_at(6)),
            u64::from(asem.fx.u16_at(6)),
        ),
        ("fip", fip(host), fip(asem)),
        ("fdp", host.fx.u64_at(16), asem.fx.u64_at(16)),
    ];
    let mut diffs = Vec::new();
    for (name, host_value, asem_value) in fields {
        if host_value != asem_value {
            diffs.push(format!(
                "x87 {name}: host={host_value:#x} asem={asem_value:#x}"
            ));
        }
    }
    for logical in 0..8 {
        if host.fx.st(logical) != asem.fx.st(logical) {
            diffs.push(format!(
                "x87 ST{logical}: host={:02x?} asem={:02x?}",
                host.fx.st(logical),
                asem.fx.st(logical)
            ));
        }
    }
    diffs
}

/// Return this thread's tile configuration to its initial state.
fn release_tiles() {
    // tilerelease
    unsafe { core::arch::asm!(".byte 0xc4, 0xe2, 0x78, 0x49, 0xc0", options(nostack)) };
}

/// This thread's tile configuration image.
fn tile_config() -> [u8; 64] {
    let mut image = [0u8; 64];
    // sttilecfg [rdi]
    unsafe {
        core::arch::asm!(
            ".byte 0xc4, 0xe2, 0x79, 0x49, 0x07",
            in("rdi") image.as_mut_ptr(),
            options(nostack, preserves_flags),
        );
    }
    image
}

/// Linux keeps the LA57 flag in /proc/cpuinfo only while it runs 5-level
/// paging (CR4.LA57).
static LA57: LazyLock<bool> = LazyLock::new(|| {
    std::fs::read_to_string("/proc/cpuinfo")
        .is_ok_and(|info| info.split_whitespace().any(|flag| flag == "la57"))
});

/// Linux user-mode execution enables x87 and SSE, and FSGSBASE when the
/// kernel reports it in AT_HWCAP2. CR4.OSXSAVE, CR4.LA57, XCR0 and the AMX
/// tile-data permission are this process's, which has not enabled linear
/// address masking (CR3.LAM_U48/U57 clear; the page-table base is not
/// modeled). RDFSBASE/RDGSBASE read this thread's bases. `run_case` releases
/// the host tiles before each case, so TILECFG starts in its initial state.
fn seed_host_control_registers(environment: &mut HostFpEnv) {
    const HWCAP2_FSGSBASE: u64 = 1 << 1;
    const ARCH_GET_FS: i64 = 0x1003;
    const ARCH_GET_GS: i64 = 0x1004;
    let xstate = &*host_profile::XSTATE;
    let osxsave = u64::from(xstate.osxsave);
    let la57 = u64::from(*LA57);
    let fsgsbase = u64::from(unsafe { libc::getauxval(libc::AT_HWCAP2) } & HWCAP2_FSGSBASE != 0);
    let xfd = u64::from(xstate.tiles && !xstate.tile_data) << 18;
    let base = |code: i64| {
        let mut base = 0u64;
        let status = unsafe { libc::syscall(libc::SYS_arch_prctl, code, &raw mut base) };
        assert_eq!(status, 0, "arch_prctl({code:#x})");
        base
    };
    for (cid, value) in [
        (regmap::CR_BASE, 0x8005_0033),
        (regmap::CR_BASE + 3, 0),
        (
            regmap::CR_BASE + 4,
            0x600 | (la57 << 12) | (fsgsbase << 16) | (osxsave << 18),
        ),
        (regmap::XCR0, xstate.xcr0),
        (regmap::IA32_XFD, xfd),
        (regmap::FS_BASE, base(ARCH_GET_FS)),
        (regmap::GS_BASE, base(ARCH_GET_GS)),
    ] {
        environment.set_register(
            regmap::system(cid, 64),
            BitVector::from_u64(value, 64).unwrap(),
        );
    }
    environment.set_register(
        regmap::system(regmap::TILECFG, 512),
        BitVector::zero(512).unwrap(),
    );
}

fn execute_archsem(bytes: &[u8], start: &HostState) -> Result<ArchsemOutcome, String> {
    execute_archsem_in(bytes, start, false)
}

/// When the host lacks an instruction, the software oracle models a CPU that
/// implements it, whose operating system has enabled the x87, SSE, AVX and
/// AVX-512 state components (CR4.OSXSAVE, XCR0 = 0xe7). The host's own XCR0
/// may lack them, which would make archsem raise #UD for an EVEX form the
/// oracle executes.
fn execute_archsem_for_oracle(bytes: &[u8], start: &HostState) -> Result<ArchsemOutcome, String> {
    execute_archsem_in(bytes, start, true)
}

fn execute_archsem_in(
    bytes: &[u8],
    start: &HostState,
    oracle_cpu: bool,
) -> Result<ArchsemOutcome, String> {
    let decoded = host_profile::decoder()
        .decode(bytes, VA, &decode_context())
        .map_err(|error| format!("decode: {error}"))?;
    let instruction = decoded.instruction;
    // iced encodes the waiting x87 forms (`9B DF E0` FSTSW AX, FINIT, ...)
    // but decodes them as WAIT followed by the non-waiting instruction; the
    // host runs both, so only an exact-length decode is comparable.
    if instruction.next_address() - VA != bytes.len() as u64 {
        return Err("decoder consumed a prefix of the encoding".into());
    }
    let Some(index) = sem_index(instruction.instruction()) else {
        return Err("no semantic index".into());
    };
    let entry = lookup(X86_SEMANTICS, index).ok_or("semantic index out of range")?;
    let fidelity = coverage::audited_fidelity_for_form(entry, true);
    if !matches!(
        fidelity.coverage,
        SemanticCoverage::Exact | SemanticCoverage::OpaqueDataflow
    ) {
        return Err(format!("not admitted: {:?}", fidelity.coverage));
    }

    let mut environment = HostFpEnv::new();
    seed_host_control_registers(&mut environment);
    if oracle_cpu {
        const CR4_OSXSAVE: u64 = 1 << 18;
        const XCR0_X87_SSE_AVX_AVX512: u64 = 0xe7;
        for (cid, bits) in [
            (regmap::CR_BASE + 4, CR4_OSXSAVE),
            (regmap::XCR0, XCR0_X87_SSE_AVX_AVX512),
        ] {
            let id = regmap::system(cid, 64);
            let value = environment
                .read_register(id)
                .expect("control register is seeded")
                .low_u64()
                | bits;
            environment.set_register(id, BitVector::from_u64(value, 64).unwrap());
        }
    }
    for cid in 0..16u32 {
        if cid == regmap::RSP && start.gpr[regmap::RSP as usize] == 0 {
            continue;
        }
        environment.set_register(
            regmap::gpr(cid, 64),
            BitVector::from_u64(start.gpr[cid as usize], 64).unwrap(),
        );
    }
    for (cid, mask) in [
        (regmap::CF, RFLAGS_CF),
        (regmap::PF, RFLAGS_PF),
        (regmap::AF, RFLAGS_AF),
        (regmap::ZF, RFLAGS_ZF),
        (regmap::SF, RFLAGS_SF),
        (regmap::OF, RFLAGS_OF),
        (regmap::DF, RFLAGS_DF),
    ] {
        environment.set_register(
            regmap::flag(cid),
            BitVector::from_u64(u64::from(start.rflags & mask != 0), 1).unwrap(),
        );
    }
    for vec in 0..16u32 {
        let mut limbs = [0u64; 4];
        let bytes = &start.ymm[vec as usize];
        for (limb_index, limb) in limbs.iter_mut().enumerate() {
            let offset = limb_index * 8;
            *limb = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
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
    seed_x87(&mut environment, &start.fx);
    if start_uses_string_arena(start) {
        let mut bytes = vec![0u8; STRING_ARENA_LEN];
        unsafe {
            ptr::copy_nonoverlapping(string_arena_ptr(), bytes.as_mut_ptr(), STRING_ARENA_LEN);
        }
        environment
            .initialize_memory_bytes(
                AddrSpace::Data,
                &BitVector::from_u64(string_arena_addr(), 64).unwrap(),
                &bytes,
            )
            .map_err(|error| format!("string arena: {error}"))?;
    }

    let mut emitter = ReferenceEmitter::new(
        &mut environment,
        ReferenceEmitterConfig {
            opaque_expansion: OpaqueExpansion::CRYPTO,
            sequential_atomics: SEQUENTIAL_ATOMICS.with(std::cell::Cell::get),
            ..ReferenceEmitterConfig::default()
        },
    );
    let mut arch_state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long64 profile"),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut arch_state,
        };
        architectura::x86::lift(&mut context, &instruction, entry)
    };
    let control = expand_static_repeats(
        control,
        &mut emitter,
        &mut arch_state,
        &instruction,
        instruction.address(),
        instruction.next_address(),
    );
    let execution = emitter.finish_vm(control);
    match execution.completion {
        Ok(ReferenceCompletion::Control(_)) => {}
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
            return Ok(ArchsemOutcome {
                state: *start,
                fault: Some(exit.kind.name),
                tiles: None,
                mem: None,
            });
        }
        Err(ReferenceCompletionError::Lift(error)) => return Err(format!("lift: {error}")),
        Err(ReferenceCompletionError::Emitter(error)) => {
            return Err(format!("emitter: {error}"));
        }
        Err(ReferenceCompletionError::Control(error)) => {
            return Err(format!("control: {error}"));
        }
        Ok(other) => return Err(format!("unexpected completion: {other:?}")),
        Err(error) => return Err(format!("completion: {error}")),
    }

    let mut out = *start;
    read_x87(&mut environment, &mut out.fx);
    out.fx
        .project_error_pointers(if needs_trap(instruction.instruction()) {
            host_profile::FX.xsave_zero_idle_pointers
        } else {
            host_profile::FX.zero_idle_pointers
        });
    for delta in &execution.outcome.state_delta.registers {
        apply_register_delta(&mut out, delta, instruction.instruction().encoding());
    }
    let mem = start_uses_string_arena(start).then(|| environment.snapshot_string_window());
    let tiles = host_profile::XSTATE.tiles.then(|| {
        let config = environment
            .read_register(regmap::system(regmap::TILECFG, 512))
            .expect("TILECFG is seeded");
        let mut image = [0u8; 64];
        for (bytes, limb) in image.as_chunks_mut::<8>().0.iter_mut().zip(config.limbs()) {
            *bytes = limb.to_le_bytes();
        }
        image
    });
    Ok(ArchsemOutcome {
        state: out,
        fault: None,
        tiles,
        mem,
    })
}

mod host {
    use super::*;

    #[repr(C)]
    struct JmpBuf([u64; 32]);

    unsafe extern "C" {
        #[link_name = "__sigsetjmp"]
        fn sigsetjmp(env: *mut JmpBuf, savemask: i32) -> i32;
        fn siglongjmp(env: *mut JmpBuf, val: i32) -> !;
    }

    static mut JMP_BUF: MaybeUninit<JmpBuf> = MaybeUninit::uninit();
    static mut HOST_YMM: [[u8; 32]; 16] = [[0; 32]; 16];
    static mut HOST_MXCSR: u32 = MXCSR_MASKED;

    struct ExecPage {
        ptr: *mut u8,
        len: usize,
    }

    impl ExecPage {
        fn new() -> Self {
            unsafe {
                let ptr = libc::mmap(
                    ptr::null_mut(),
                    4096,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                );
                assert!(ptr != libc::MAP_FAILED);
                Self {
                    ptr: ptr.cast(),
                    len: 4096,
                }
            }
        }

        fn install(&mut self, bytes: &[u8]) -> *const u8 {
            self.install_with_exit(bytes, false)
        }

        fn install_int3(&mut self, bytes: &[u8]) -> *const u8 {
            self.install_with_exit(bytes, true)
        }

        fn install_with_exit(&mut self, bytes: &[u8], int3: bool) -> *const u8 {
            assert!(bytes.len() <= 15);
            unsafe {
                ptr::write_bytes(self.ptr, 0xCC, self.len);
                ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr, bytes.len());
                if !int3 {
                    *self.ptr.add(bytes.len()) = 0xC3;
                    *self.ptr.add(bytes.len() + 1) = 0x0F;
                    *self.ptr.add(bytes.len() + 2) = 0x0B;
                }
                assert_eq!(
                    libc::mprotect(self.ptr.cast(), self.len, libc::PROT_READ | libc::PROT_EXEC),
                    0
                );
            }
            self.ptr
        }
    }

    impl Drop for ExecPage {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.ptr.cast(), self.len);
            }
        }
    }

    extern "C" fn fault_handler(sig: i32) {
        unsafe {
            siglongjmp(ptr::addr_of_mut!(JMP_BUF).cast(), sig);
        }
    }

    fn install_handlers() -> [libc::sigaction; 5] {
        unsafe {
            let mut fresh: libc::sigaction = mem_zeroed();
            fresh.sa_sigaction = fault_handler as *const () as usize;
            fresh.sa_flags = libc::SA_NODEFER;
            libc::sigemptyset(&mut fresh.sa_mask);
            let signals = [
                libc::SIGILL,
                libc::SIGSEGV,
                libc::SIGFPE,
                libc::SIGBUS,
                libc::SIGTRAP,
            ];
            let mut old = [mem_zeroed(); 5];
            for (index, sig) in signals.into_iter().enumerate() {
                assert_eq!(libc::sigaction(sig, &fresh, &mut old[index]), 0);
            }
            old
        }
    }

    fn restore_handlers(old: &[libc::sigaction; 5]) {
        let signals = [
            libc::SIGILL,
            libc::SIGSEGV,
            libc::SIGFPE,
            libc::SIGBUS,
            libc::SIGTRAP,
        ];
        unsafe {
            for (index, sig) in signals.into_iter().enumerate() {
                libc::sigaction(sig, &old[index], ptr::null_mut());
            }
        }
    }

    fn mem_zeroed<T>() -> T {
        unsafe { MaybeUninit::<T>::zeroed().assume_init() }
    }

    fn save_host_simd() {
        unsafe {
            core::arch::asm!(
                "vmovdqu [{base} + 0x00], ymm0",
                "vmovdqu [{base} + 0x20], ymm1",
                "vmovdqu [{base} + 0x40], ymm2",
                "vmovdqu [{base} + 0x60], ymm3",
                "vmovdqu [{base} + 0x80], ymm4",
                "vmovdqu [{base} + 0xA0], ymm5",
                "vmovdqu [{base} + 0xC0], ymm6",
                "vmovdqu [{base} + 0xE0], ymm7",
                "vmovdqu [{base} + 0x100], ymm8",
                "vmovdqu [{base} + 0x120], ymm9",
                "vmovdqu [{base} + 0x140], ymm10",
                "vmovdqu [{base} + 0x160], ymm11",
                "vmovdqu [{base} + 0x180], ymm12",
                "vmovdqu [{base} + 0x1A0], ymm13",
                "vmovdqu [{base} + 0x1C0], ymm14",
                "vmovdqu [{base} + 0x1E0], ymm15",
                "stmxcsr [{mxcsr}]",
                base = in(reg) ptr::addr_of_mut!(HOST_YMM),
                mxcsr = in(reg) ptr::addr_of_mut!(HOST_MXCSR),
                options(nostack),
            );
        }
    }

    fn restore_host_simd() {
        unsafe {
            core::arch::asm!(
                "vmovdqu ymm0, [{base} + 0x00]",
                "vmovdqu ymm1, [{base} + 0x20]",
                "vmovdqu ymm2, [{base} + 0x40]",
                "vmovdqu ymm3, [{base} + 0x60]",
                "vmovdqu ymm4, [{base} + 0x80]",
                "vmovdqu ymm5, [{base} + 0xA0]",
                "vmovdqu ymm6, [{base} + 0xC0]",
                "vmovdqu ymm7, [{base} + 0xE0]",
                "vmovdqu ymm8, [{base} + 0x100]",
                "vmovdqu ymm9, [{base} + 0x120]",
                "vmovdqu ymm10, [{base} + 0x140]",
                "vmovdqu ymm11, [{base} + 0x160]",
                "vmovdqu ymm12, [{base} + 0x180]",
                "vmovdqu ymm13, [{base} + 0x1A0]",
                "vmovdqu ymm14, [{base} + 0x1C0]",
                "vmovdqu ymm15, [{base} + 0x1E0]",
                "ldmxcsr [{mxcsr}]",
                "cld",
                base = in(reg) ptr::addr_of!(HOST_YMM),
                mxcsr = in(reg) ptr::addr_of!(HOST_MXCSR),
                options(nostack),
            );
        }
    }
    fn trampoline(state: *mut HostState, stub: *const u8) {
        const GPR: usize = offset_of!(HostState, gpr);
        const RFLAGS: usize = offset_of!(HostState, rflags);
        const MXCSR: usize = offset_of!(HostState, mxcsr);
        const YMM: usize = offset_of!(HostState, ymm);
        const FX: usize = offset_of!(HostState, fx);
        unsafe {
            core::arch::asm!(
                "push rbp",
                "push rbx",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                "pushfq",
                "push {state}",
                "push {stub}",
                "mov rdi, [rsp + 8]",
                // x87 first: FXRSTOR also loads MXCSR and XMM, which the
                // explicit loads below then override.
                "fxrstor64 [rdi + {fx}]",
                "ldmxcsr [rdi + {mxcsr}]",
                "vmovdqu ymm0,  [rdi + {ymm} + 0x00]",
                "vmovdqu ymm1,  [rdi + {ymm} + 0x20]",
                "vmovdqu ymm2,  [rdi + {ymm} + 0x40]",
                "vmovdqu ymm3,  [rdi + {ymm} + 0x60]",
                "vmovdqu ymm4,  [rdi + {ymm} + 0x80]",
                "vmovdqu ymm5,  [rdi + {ymm} + 0xA0]",
                "vmovdqu ymm6,  [rdi + {ymm} + 0xC0]",
                "vmovdqu ymm7,  [rdi + {ymm} + 0xE0]",
                "vmovdqu ymm8,  [rdi + {ymm} + 0x100]",
                "vmovdqu ymm9,  [rdi + {ymm} + 0x120]",
                "vmovdqu ymm10, [rdi + {ymm} + 0x140]",
                "vmovdqu ymm11, [rdi + {ymm} + 0x160]",
                "vmovdqu ymm12, [rdi + {ymm} + 0x180]",
                "vmovdqu ymm13, [rdi + {ymm} + 0x1A0]",
                "vmovdqu ymm14, [rdi + {ymm} + 0x1C0]",
                "vmovdqu ymm15, [rdi + {ymm} + 0x1E0]",
                "mov rax, [rdi + {gpr} + 8*0]",
                "mov rcx, [rdi + {gpr} + 8*1]",
                "mov rdx, [rdi + {gpr} + 8*2]",
                "mov rbx, [rdi + {gpr} + 8*3]",
                "mov rbp, [rdi + {gpr} + 8*5]",
                "mov rsi, [rdi + {gpr} + 8*6]",
                "mov r8,  [rdi + {gpr} + 8*8]",
                "mov r9,  [rdi + {gpr} + 8*9]",
                "mov r10, [rdi + {gpr} + 8*10]",
                "mov r11, [rdi + {gpr} + 8*11]",
                "mov r12, [rdi + {gpr} + 8*12]",
                "mov r13, [rdi + {gpr} + 8*13]",
                "mov r14, [rdi + {gpr} + 8*14]",
                "mov r15, [rdi + {gpr} + 8*15]",
                "push qword ptr [rdi + {rflags}]",
                "mov rdi, [rdi + {gpr} + 8*7]",
                "popfq",
                "call qword ptr [rsp]",
                "pushfq",
                "push rdi",
                "mov rdi, [rsp + 24]",
                "pop qword ptr [rdi + {gpr} + 8*7]",
                "pop qword ptr [rdi + {rflags}]",
                "mov [rdi + {gpr} + 8*0], rax",
                "mov [rdi + {gpr} + 8*1], rcx",
                "mov [rdi + {gpr} + 8*2], rdx",
                "mov [rdi + {gpr} + 8*3], rbx",
                "mov [rdi + {gpr} + 8*5], rbp",
                "mov [rdi + {gpr} + 8*6], rsi",
                "mov [rdi + {gpr} + 8*8], r8",
                "mov [rdi + {gpr} + 8*9], r9",
                "mov [rdi + {gpr} + 8*10], r10",
                "mov [rdi + {gpr} + 8*11], r11",
                "mov [rdi + {gpr} + 8*12], r12",
                "mov [rdi + {gpr} + 8*13], r13",
                "mov [rdi + {gpr} + 8*14], r14",
                "mov [rdi + {gpr} + 8*15], r15",
                "vmovdqu [rdi + {ymm} + 0x00], ymm0",
                "vmovdqu [rdi + {ymm} + 0x20], ymm1",
                "vmovdqu [rdi + {ymm} + 0x40], ymm2",
                "vmovdqu [rdi + {ymm} + 0x60], ymm3",
                "vmovdqu [rdi + {ymm} + 0x80], ymm4",
                "vmovdqu [rdi + {ymm} + 0xA0], ymm5",
                "vmovdqu [rdi + {ymm} + 0xC0], ymm6",
                "vmovdqu [rdi + {ymm} + 0xE0], ymm7",
                "vmovdqu [rdi + {ymm} + 0x100], ymm8",
                "vmovdqu [rdi + {ymm} + 0x120], ymm9",
                "vmovdqu [rdi + {ymm} + 0x140], ymm10",
                "vmovdqu [rdi + {ymm} + 0x160], ymm11",
                "vmovdqu [rdi + {ymm} + 0x180], ymm12",
                "vmovdqu [rdi + {ymm} + 0x1A0], ymm13",
                "vmovdqu [rdi + {ymm} + 0x1C0], ymm14",
                "vmovdqu [rdi + {ymm} + 0x1E0], ymm15",
                "stmxcsr [rdi + {mxcsr}]",
                // Non-waiting save, then the ABI's empty x87 stack.
                "fxsave64 [rdi + {fx}]",
                "fninit",
                "add rsp, 16",
                "popfq",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop rbx",
                "pop rbp",
                state = in(reg) state,
                stub = in(reg) stub,
                gpr = const GPR,
                rflags = const RFLAGS,
                mxcsr = const MXCSR,
                ymm = const YMM,
                fx = const FX,
                out("rax") _,
                out("rcx") _,
                out("rdx") _,
                lateout("rdi") _,
                lateout("rsi") _,
                out("r8") _,
                out("r9") _,
                out("r10") _,
                out("r11") _,
                out("ymm0") _,
                out("ymm1") _,
                out("ymm2") _,
                out("ymm3") _,
                out("ymm4") _,
                out("ymm5") _,
                out("ymm6") _,
                out("ymm7") _,
                out("ymm8") _,
                out("ymm9") _,
                out("ymm10") _,
                out("ymm11") _,
                out("ymm12") _,
                out("ymm13") _,
                out("ymm14") _,
                out("ymm15") _,
                out("st(0)") _,
                out("st(1)") _,
                out("st(2)") _,
                out("st(3)") _,
                out("st(4)") _,
                out("st(5)") _,
                out("st(6)") _,
                out("st(7)") _,
            );
        }
    }

    const TRAP_OK: i32 = 0x10000;
    static mut TRAP_STATE: *mut HostState = ptr::null_mut();
    static mut TRAP_STUB: *const u8 = ptr::null();
    static mut TRAP_FETCH_TARGET: Option<u64> = None;
    const ALTSTACK_LEN: usize = 1 << 16;
    static mut ALTSTACK: [u8; ALTSTACK_LEN] = [0; ALTSTACK_LEN];
    static mut ALTSTACK_READY: bool = false;

    unsafe fn save_trap_state(uctx: *mut libc::c_void) {
        unsafe {
            let state = TRAP_STATE;
            if state.is_null() {
                return;
            }
            let uc = uctx.cast::<libc::ucontext_t>();
            let g = (*uc).uc_mcontext.gregs;
            (*state).gpr[0] = g[libc::REG_RAX as usize] as u64;
            (*state).gpr[1] = g[libc::REG_RCX as usize] as u64;
            (*state).gpr[2] = g[libc::REG_RDX as usize] as u64;
            (*state).gpr[3] = g[libc::REG_RBX as usize] as u64;
            (*state).gpr[4] = g[libc::REG_RSP as usize] as u64;
            (*state).gpr[5] = g[libc::REG_RBP as usize] as u64;
            (*state).gpr[6] = g[libc::REG_RSI as usize] as u64;
            (*state).gpr[7] = g[libc::REG_RDI as usize] as u64;
            (*state).gpr[8] = g[libc::REG_R8 as usize] as u64;
            (*state).gpr[9] = g[libc::REG_R9 as usize] as u64;
            (*state).gpr[10] = g[libc::REG_R10 as usize] as u64;
            (*state).gpr[11] = g[libc::REG_R11 as usize] as u64;
            (*state).gpr[12] = g[libc::REG_R12 as usize] as u64;
            (*state).gpr[13] = g[libc::REG_R13 as usize] as u64;
            (*state).gpr[14] = g[libc::REG_R14 as usize] as u64;
            (*state).gpr[15] = g[libc::REG_R15 as usize] as u64;
            (*state).rflags = g[libc::REG_EFL as usize] as u64;
            let fp = (*uc).uc_mcontext.fpregs.cast::<u8>();
            ptr::copy_nonoverlapping(fp, (*state).fx.0.as_mut_ptr(), 512);
        }
    }

    extern "C" fn trap_handler(sig: i32, info: *mut libc::siginfo_t, uctx: *mut libc::c_void) {
        unsafe {
            let g = &(*uctx.cast::<libc::ucontext_t>()).uc_mcontext.gregs;
            let rip = g[libc::REG_RIP as usize] as u64;
            // A taken AMD 16-bit near branch can leave the mapped code page.
            let reached_target = sig == libc::SIGSEGV
                && g[libc::REG_ERR as usize] & 16 != 0
                && TRAP_FETCH_TARGET == Some(rip)
                && (*info).si_addr() as u64 == rip;
            if sig == libc::SIGTRAP || reached_target {
                save_trap_state(uctx);
                siglongjmp(ptr::addr_of_mut!(JMP_BUF).cast(), TRAP_OK);
            }
            siglongjmp(ptr::addr_of_mut!(JMP_BUF).cast(), sig);
        }
    }

    fn ensure_altstack() {
        unsafe {
            if ALTSTACK_READY {
                return;
            }
            let mut ss: libc::stack_t = mem_zeroed();
            ss.ss_sp = ptr::addr_of_mut!(ALTSTACK).cast();
            ss.ss_size = ALTSTACK_LEN;
            assert_eq!(libc::sigaltstack(&ss, ptr::null_mut()), 0);
            ALTSTACK_READY = true;
        }
    }

    fn trampoline_trap(state: *mut HostState, _stub: *const u8) -> ! {
        const GPR: usize = offset_of!(HostState, gpr);
        const FX: usize = offset_of!(HostState, fx);
        const RFLAGS: usize = offset_of!(HostState, rflags);
        const MXCSR: usize = offset_of!(HostState, mxcsr);
        const YMM: usize = offset_of!(HostState, ymm);
        unsafe {
            core::arch::asm!(
                "mov r10, {state}",
                "fxrstor64 [r10 + {fx}]",
                "ldmxcsr [r10 + {mxcsr}]",
                "vmovdqu ymm0,  [r10 + {ymm} + 0x00]",
                "vmovdqu ymm1,  [r10 + {ymm} + 0x20]",
                "vmovdqu ymm2,  [r10 + {ymm} + 0x40]",
                "vmovdqu ymm3,  [r10 + {ymm} + 0x60]",
                "vmovdqu ymm4,  [r10 + {ymm} + 0x80]",
                "vmovdqu ymm5,  [r10 + {ymm} + 0xA0]",
                "vmovdqu ymm6,  [r10 + {ymm} + 0xC0]",
                "vmovdqu ymm7,  [r10 + {ymm} + 0xE0]",
                "vmovdqu ymm8,  [r10 + {ymm} + 0x100]",
                "vmovdqu ymm9,  [r10 + {ymm} + 0x120]",
                "vmovdqu ymm10, [r10 + {ymm} + 0x140]",
                "vmovdqu ymm11, [r10 + {ymm} + 0x160]",
                "vmovdqu ymm12, [r10 + {ymm} + 0x180]",
                "vmovdqu ymm13, [r10 + {ymm} + 0x1A0]",
                "vmovdqu ymm14, [r10 + {ymm} + 0x1C0]",
                "vmovdqu ymm15, [r10 + {ymm} + 0x1E0]",
                "mov rax, [r10 + {gpr} + 8*0]",
                "mov rcx, [r10 + {gpr} + 8*1]",
                "mov rdx, [r10 + {gpr} + 8*2]",
                "mov rbx, [r10 + {gpr} + 8*3]",
                "mov rbp, [r10 + {gpr} + 8*5]",
                "mov rsi, [r10 + {gpr} + 8*6]",
                "mov rdi, [r10 + {gpr} + 8*7]",
                "mov r8,  [r10 + {gpr} + 8*8]",
                "mov r9,  [r10 + {gpr} + 8*9]",
                "mov r11, [r10 + {rflags}]",
                "mov r12, [r10 + {gpr} + 8*12]",
                "mov r13, [r10 + {gpr} + 8*13]",
                "mov r14, [r10 + {gpr} + 8*14]",
                "mov r15, [r10 + {gpr} + 8*15]",
                "push r11",
                "popfq",
                "mov r11, [r10 + {gpr} + 8*11]",
                "mov rsp, [r10 + {gpr} + 8*4]",
                "mov r10, [r10 + {gpr} + 8*10]",
                "jmp qword ptr [rip + {stub}]",
                state = in(reg) state,
                stub = sym TRAP_STUB,
                gpr = const GPR,
                rflags = const RFLAGS,
                fx = const FX,
                mxcsr = const MXCSR,
                ymm = const YMM,
                options(noreturn),
            );
        }
    }

    pub fn execute(bytes: &[u8], start: &HostState, trap: bool) -> Result<HostState, HostFault> {
        let mut page = ExecPage::new();
        let stub = if trap {
            page.install_int3(bytes)
        } else {
            page.install(bytes)
        };
        let mut state = *start;
        state.mxcsr = MXCSR_MASKED;
        state.fx.set(24, &MXCSR_MASKED.to_le_bytes());
        state.code = stub as u64;
        if trap && state.gpr[4] != 0 && bytes == [0xC3] {
            let ret = stub as u64 + BRANCH_TARGET_OFF;
            let rsp = state.gpr[4];
            let addr = string_arena_addr();
            if rsp >= addr && rsp + 8 <= addr + STRING_ARENA_LEN as u64 {
                unsafe {
                    ptr::copy_nonoverlapping(
                        ret.to_le_bytes().as_ptr(),
                        string_arena_ptr().add((rsp - addr) as usize),
                        8,
                    );
                }
            }
        }
        save_host_simd();
        let mut caller = Fx([0; 512]);
        let old = if trap {
            let insn = Decoder::with_ip(64, bytes, stub as u64, host_profile::decoder().0).decode();
            unsafe {
                core::arch::asm!("fxsave64 [{0}]", in(reg) caller.0.as_mut_ptr(), options(nostack));
                TRAP_FETCH_TARGET =
                    (insn.op0_kind() == OpKind::NearBranch16).then(|| insn.near_branch_target());
            }
            unsafe {
                TRAP_STATE = &mut state;
                TRAP_STUB = stub;
            }
            install_trap_handlers()
        } else {
            install_handlers()
        };
        let rc = unsafe { sigsetjmp(ptr::addr_of_mut!(JMP_BUF).cast(), 1) };
        let result = if rc == TRAP_OK {
            Ok(state)
        } else if rc != 0 {
            Err(HostFault::from_sig(rc))
        } else if trap {
            trampoline_trap(&mut state, stub);
        } else {
            trampoline(&mut state, stub);
            Ok(state)
        };
        restore_handlers(&old);
        // A faulting instruction leaves the guest's x87 state behind.
        unsafe { core::arch::asm!("fninit") };
        if trap {
            unsafe {
                core::arch::asm!("fxrstor64 [{0}]", in(reg) caller.0.as_ptr(), options(nostack));
            }
        }
        restore_host_simd();
        unsafe {
            TRAP_STATE = ptr::null_mut();
        }
        result
    }

    fn install_trap_handlers() -> [libc::sigaction; 5] {
        ensure_altstack();
        unsafe {
            let mut fresh: libc::sigaction = mem_zeroed();
            fresh.sa_sigaction = trap_handler as *const () as usize;
            fresh.sa_flags = libc::SA_NODEFER | libc::SA_SIGINFO | libc::SA_ONSTACK;
            libc::sigemptyset(&mut fresh.sa_mask);
            let signals = [
                libc::SIGILL,
                libc::SIGSEGV,
                libc::SIGFPE,
                libc::SIGBUS,
                libc::SIGTRAP,
            ];
            let mut old = [mem_zeroed(); 5];
            for (index, sig) in signals.into_iter().enumerate() {
                assert_eq!(libc::sigaction(sig, &fresh, &mut old[index]), 0);
            }
            old
        }
    }
}

#[derive(Debug)]
struct Mismatch {
    mnemonic: String,
    bytes: Vec<u8>,
    detail: String,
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
                let hv = u32::from_le_bytes(h.try_into().unwrap());
                let av = u32::from_le_bytes(a.try_into().unwrap());
                f32::from_bits(hv).is_nan() && f32::from_bits(av).is_nan()
            }
            8 => {
                let hv = u64::from_le_bytes(h.try_into().unwrap());
                let av = u64::from_le_bytes(a.try_into().unwrap());
                f64::from_bits(hv).is_nan() && f64::from_bits(av).is_nan()
            }
            _ => false,
        }
    })
}

fn compare(
    instr: &Instruction,
    bytes: &[u8],
    start: &HostState,
    host: &HostState,
    asem: &HostState,
    host_mem: Option<&[u8; STRING_WINDOW_LEN]>,
    asem_mem: Option<&[u8; STRING_WINDOW_LEN]>,
) -> Option<String> {
    let undef = undefined_status_mask(instr);
    let mut diffs = Vec::new();
    for cid in 0..16 {
        if cid == 4 && !instr.is_stack_instruction() && !is_branch_flow(instr) {
            continue;
        }
        if host.gpr[cid] != asem.gpr[cid] {
            diffs.push(format!(
                "r{cid}: host={:#018x} asem={:#018x}",
                host.gpr[cid], asem.gpr[cid]
            ));
        }
    }
    let host_flags = host.rflags & STATUS_MASK & !undef;
    let asem_flags = asem.rflags & STATUS_MASK & !undef;
    if host_flags != asem_flags {
        diffs.push(format!(
            "flags: host={host_flags:#x} asem={asem_flags:#x} undef={undef:#x} start={:#x}",
            start.rflags & STATUS_MASK
        ));
    }
    if uses_vector(instr) {
        let elem = fp_elem_bytes(instr);
        for vec in 0..16 {
            if !ymm_equal(&host.ymm[vec], &asem.ymm[vec], elem) {
                diffs.push(format!(
                    "ymm{vec}: host={:02x?} asem={:02x?}",
                    host.ymm[vec], asem.ymm[vec]
                ));
            }
        }
    }
    if let (Some(host_mem), Some(asem_mem)) = (host_mem, asem_mem) {
        let stack_control = matches!(
            instr.flow_control(),
            FlowControl::Call | FlowControl::Return
        );
        if !stack_control && host_mem != asem_mem {
            diffs.push(format!("mem: host={host_mem:02x?} asem={asem_mem:02x?}"));
        }
    }
    diffs.extend(compare_x87(instr, host, asem));
    if diffs.is_empty() {
        None
    } else {
        Some(format!(
            "{:?} {:02x?} {}",
            instr.code(),
            bytes,
            diffs.join("; ")
        ))
    }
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

fn catalog_high8_cases() -> Vec<(Instruction, Vec<u8>)> {
    let mut cases = Vec::new();
    'codes: for code in Code::values() {
        if code == Code::INVALID {
            continue;
        }
        let info = code.op_code();
        if !info.mode64() || code.encoding() != EncodingKind::Legacy {
            continue;
        }
        if denied_mnemonic(code.mnemonic()) {
            continue;
        }
        let count = info.op_count() as usize;
        let mut kinds = Vec::with_capacity(count);
        let mut has_r8 = false;
        for i in 0..count {
            let kind = info.op_kind(i as u32);
            if operand_kind_is_memory_only(kind) || operand_kind_is_system(kind) {
                continue 'codes;
            }
            match kind {
                OpCodeOperandKind::r8_or_mem
                | OpCodeOperandKind::r8_reg
                | OpCodeOperandKind::r8_opcode => has_r8 = true,
                OpCodeOperandKind::al
                | OpCodeOperandKind::cl
                | OpCodeOperandKind::ax
                | OpCodeOperandKind::dx
                | OpCodeOperandKind::eax
                | OpCodeOperandKind::rax
                | OpCodeOperandKind::r16_or_mem
                | OpCodeOperandKind::r16_reg
                | OpCodeOperandKind::r16_rm
                | OpCodeOperandKind::r16_opcode
                | OpCodeOperandKind::r32_or_mem
                | OpCodeOperandKind::r32_or_mem_mpx
                | OpCodeOperandKind::r32_reg
                | OpCodeOperandKind::r32_rm
                | OpCodeOperandKind::r32_opcode
                | OpCodeOperandKind::r32_vvvv
                | OpCodeOperandKind::r64_or_mem
                | OpCodeOperandKind::r64_or_mem_mpx
                | OpCodeOperandKind::r64_reg
                | OpCodeOperandKind::r64_rm
                | OpCodeOperandKind::r64_opcode
                | OpCodeOperandKind::r64_vvvv
                | OpCodeOperandKind::imm4_m2z
                | OpCodeOperandKind::imm8
                | OpCodeOperandKind::imm8sex16
                | OpCodeOperandKind::imm8sex32
                | OpCodeOperandKind::imm8sex64
                | OpCodeOperandKind::imm8_const_1
                | OpCodeOperandKind::imm16
                | OpCodeOperandKind::imm32
                | OpCodeOperandKind::imm32sex64
                | OpCodeOperandKind::imm64 => {}
                _ => continue 'codes,
            }
            kinds.push(kind);
        }
        if !has_r8 {
            continue;
        }
        for slot in 0..4 {
            let mut ops = Vec::with_capacity(kinds.len());
            for (index, kind) in kinds.iter().enumerate() {
                let op = match kind {
                    OpCodeOperandKind::r8_or_mem
                    | OpCodeOperandKind::r8_reg
                    | OpCodeOperandKind::r8_opcode => EncOp::Reg(GPR8H_SLOTS[(slot + index) % 4]),
                    _ => match pick_operand(*kind, index, 1) {
                        Some(op) => op,
                        None => continue 'codes,
                    },
                };
                ops.push(op);
            }
            let Some(instr) = assemble(code, &ops) else {
                continue;
            };
            let Some(bytes) = encode(&instr) else {
                continue;
            };
            cases.push((instr, bytes));
        }
    }
    cases
}

fn catalog_mixed_width_alias_cases() -> Vec<(Instruction, Vec<u8>)> {
    let mut cases = Vec::new();
    for code in Code::values() {
        if code == Code::INVALID || code.encoding() != EncodingKind::VEX {
            continue;
        }
        if !is_string_form(code) {
            let kinds: Vec<_> = code.op_code().op_kinds().to_vec();
            let has_xmm = kinds.iter().any(|kind| {
                matches!(
                    kind,
                    OpCodeOperandKind::xmm_or_mem
                        | OpCodeOperandKind::xmm_reg
                        | OpCodeOperandKind::xmm_rm
                        | OpCodeOperandKind::xmm_vvvv
                        | OpCodeOperandKind::xmmp3_vvvv
                        | OpCodeOperandKind::xmm_is4
                        | OpCodeOperandKind::xmm_is5
                )
            });
            let has_ymm = kinds.iter().any(|kind| {
                matches!(
                    kind,
                    OpCodeOperandKind::ymm_or_mem
                        | OpCodeOperandKind::ymm_reg
                        | OpCodeOperandKind::ymm_rm
                        | OpCodeOperandKind::ymm_vvvv
                        | OpCodeOperandKind::ymm_is4
                        | OpCodeOperandKind::ymm_is5
                )
            });
            if !(has_xmm && has_ymm) {
                continue;
            }
        } else {
            continue;
        }
        let Some(instr) = build_instruction_same_slot(code) else {
            continue;
        };
        let Some(bytes) = encode(&instr) else {
            continue;
        };
        cases.push((instr, bytes));
    }
    cases
}

fn build_instruction_same_slot(code: Code) -> Option<Instruction> {
    let info = code.op_code();
    if !info.mode64() {
        return None;
    }
    match code.encoding() {
        EncodingKind::Legacy | EncodingKind::VEX => {}
        _ => return None,
    }
    if denied_mnemonic(code.mnemonic()) {
        return None;
    }
    let count = info.op_count() as usize;
    let mut ops = Vec::with_capacity(count);
    for i in 0..count {
        let kind = info.op_kind(i as u32);
        if operand_kind_is_system(kind) || operand_kind_is_memory_only(kind) {
            return None;
        }
        ops.push(pick_operand(kind, 0, 1)?);
    }
    assemble(code, &ops)
}

fn catalog_string_and_df_cases() -> Vec<(Instruction, Vec<u8>)> {
    const SEEDS: &[&[u8]] = &[
        &[0xAA],
        &[0x66, 0xAB],
        &[0xAB],
        &[0x48, 0xAB],
        &[0xAC],
        &[0xA4],
        &[0xAE],
        &[0xA6],
        &[0xFC],
        &[0xFD],
        &[0x67, 0xAA],
        &[0x67, 0xAC],
        &[0x67, 0xA4],
    ];
    let mut cases = Vec::new();
    for seed in SEEDS {
        let mut decoder = Decoder::with_ip(64, seed, VA, host_profile::decoder().0);
        if !decoder.can_decode() {
            continue;
        }
        let instr = decoder.decode();
        if instr.is_invalid() || instr.len() != seed.len() {
            continue;
        }
        cases.push((instr, seed.to_vec()));
    }
    cases
}

fn has_rep(instr: &Instruction) -> bool {
    instr.has_rep_prefix() || instr.has_repe_prefix() || instr.has_repne_prefix()
}

fn catalog_rep_cases() -> Vec<(Instruction, Vec<u8>)> {
    const SEEDS: &[&[u8]] = &[
        &[0xF3, 0xAA],
        &[0xF3, 0xAB],
        &[0x66, 0xF3, 0xAB],
        &[0xF3, 0x48, 0xAB],
        &[0xF3, 0xA4],
        &[0xF3, 0xA5],
        &[0xF3, 0x48, 0xA5],
        &[0xF3, 0xAC],
        &[0xF3, 0xAD],
        &[0xF3, 0xAE],
        &[0xF2, 0xAE],
        &[0xF3, 0xA6],
        &[0xF2, 0xA6],
        &[0xF3, 0xAF],
        &[0xF2, 0xAF],
        &[0x67, 0xF3, 0xAA],
        &[0x67, 0xF3, 0xA4],
        &[0x67, 0xF3, 0xAE],
        &[0xF3, 0x67, 0xAA],
    ];
    let mut cases = Vec::new();
    for seed in SEEDS {
        let mut decoder = Decoder::with_ip(64, seed, VA, host_profile::decoder().0);
        if !decoder.can_decode() {
            continue;
        }
        let instr = decoder.decode();
        if instr.is_invalid() || instr.len() != seed.len() || !has_rep(&instr) {
            continue;
        }
        cases.push((instr, seed.to_vec()));
    }
    cases
}

fn operand_kind_is_rm_mem(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::mem
            | OpCodeOperandKind::r8_or_mem
            | OpCodeOperandKind::r16_or_mem
            | OpCodeOperandKind::r32_or_mem
            | OpCodeOperandKind::r32_or_mem_mpx
            | OpCodeOperandKind::r64_or_mem
            | OpCodeOperandKind::r64_or_mem_mpx
            | OpCodeOperandKind::xmm_or_mem
            | OpCodeOperandKind::ymm_or_mem
            | OpCodeOperandKind::zmm_or_mem
            | OpCodeOperandKind::k_or_mem
            | OpCodeOperandKind::mm_or_mem
            | OpCodeOperandKind::mem_offs
    )
}

fn uses_explicit_memory(instr: &Instruction) -> bool {
    (0..instr.op_count()).any(|i| instr.op_kind(i) == OpKind::Memory)
}

fn uses_data_arena(instr: &Instruction) -> bool {
    instr.mnemonic() == Mnemonic::Clzero
        || uses_string_memory(instr)
        || uses_explicit_memory(instr)
        || instr.is_stack_instruction()
        || instr.has_rep_prefix()
        || instr.has_repe_prefix()
        || instr.has_repne_prefix()
}

fn is_branch_flow(instr: &Instruction) -> bool {
    matches!(
        instr.flow_control(),
        FlowControl::ConditionalBranch
            | FlowControl::UnconditionalBranch
            | FlowControl::Call
            | FlowControl::Return
            | FlowControl::IndirectBranch
    )
}
fn needs_trap(instr: &Instruction) -> bool {
    instr.is_stack_instruction() || is_branch_flow(instr)
}

thread_local! {
    /// Byte displacement added to the `[RSI]` data pointer; non-zero only while
    /// the misaligned-vector sweep runs on this thread.
    static RSI_MISALIGN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// Execute atomic events through the reference emitter's
    /// `sequential_atomics` specialization. The host runs one instruction on
    /// one thread with no other agent touching the arena, so the CPU's own
    /// locked execution is a sequential witness and the load/store
    /// specialization of the single event is exact. Only the locked-RMW sweep
    /// turns this on.
    static SEQUENTIAL_ATOMICS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn bind_data_pointers(instr: &Instruction, state: &mut HostState) {
    let addr = string_arena_addr();
    if instr.mnemonic() == Mnemonic::Clzero {
        state.gpr[0] = addr + STRING_RSI_OFF + 7;
    }
    state.gpr[6] = addr + STRING_RSI_OFF + RSI_MISALIGN.with(std::cell::Cell::get);
    state.gpr[7] = addr + STRING_RDI_OFF;
    state.gpr[4] = addr + STACK_TOP_OFF;
}

fn catalog_memory_cases() -> Vec<(Instruction, Vec<u8>)> {
    let mut cases = Vec::new();
    'codes: for code in Code::values() {
        if code == Code::INVALID {
            continue;
        }
        let info = code.op_code();
        if !info.mode64() {
            continue;
        }
        match code.encoding() {
            EncodingKind::Legacy | EncodingKind::VEX | EncodingKind::EVEX => {}
            _ => continue,
        }
        if denied_mnemonic(code.mnemonic()) {
            continue;
        }
        let count = info.op_count() as usize;
        let kinds: Vec<_> = (0..count).map(|i| info.op_kind(i as u32)).collect();
        let Some(mem_i) = kinds.iter().rposition(|kind| operand_kind_is_rm_mem(*kind)) else {
            continue;
        };
        if kinds.iter().any(|kind| {
            operand_kind_is_system(*kind)
                || matches!(
                    kind,
                    OpCodeOperandKind::mem_offs
                        | OpCodeOperandKind::mem_vsib32x
                        | OpCodeOperandKind::mem_vsib64x
                        | OpCodeOperandKind::mem_vsib32y
                        | OpCodeOperandKind::mem_vsib64y
                        | OpCodeOperandKind::mem_vsib32z
                        | OpCodeOperandKind::mem_vsib64z
                        | OpCodeOperandKind::mem_mib
                        | OpCodeOperandKind::sibmem
                )
        }) {
            continue;
        }
        let mut ops = Vec::with_capacity(count);
        for (index, kind) in kinds.iter().enumerate() {
            if index == mem_i {
                ops.push(EncOp::Mem);
            } else if operand_kind_is_string_mem(*kind) {
                continue 'codes;
            } else {
                match pick_operand(*kind, index, 1) {
                    Some(op) => ops.push(op),
                    None => continue 'codes,
                }
            }
        }
        let Some(instr) = assemble(code, &ops) else {
            continue;
        };
        if is_branch_flow(&instr) || instr.is_stack_instruction() || instr.is_privileged() {
            continue;
        }
        let Some(bytes) = encode(&instr) else {
            continue;
        };
        cases.push((instr, bytes));
    }
    cases
}

fn catalog_mmx_cases() -> Vec<(Instruction, Vec<u8>)> {
    const MM: [Register; 4] = [Register::MM0, Register::MM1, Register::MM2, Register::MM3];
    let mut cases = Vec::new();
    'codes: for code in Code::values() {
        if code == Code::INVALID || !code.op_code().mode64() {
            continue;
        }
        if code.encoding() != EncodingKind::Legacy {
            continue;
        }
        let info = code.op_code();
        let count = info.op_count() as usize;
        let mut ops = Vec::with_capacity(count);
        let mut saw_mm = false;
        for i in 0..count {
            let kind = info.op_kind(i as u32);
            let op = match kind {
                OpCodeOperandKind::mm_reg
                | OpCodeOperandKind::mm_rm
                | OpCodeOperandKind::mm_or_mem => {
                    saw_mm = true;
                    EncOp::Reg(MM[i % 4])
                }
                _ => match pick_operand(kind, i, 1) {
                    Some(op) => op,
                    None => continue 'codes,
                },
            };
            ops.push(op);
        }
        if !saw_mm {
            continue;
        }
        let Some(instr) = assemble(code, &ops) else {
            continue;
        };
        let Some(bytes) = encode(&instr) else {
            continue;
        };
        cases.push((instr, bytes));
    }
    cases
}

fn catalog_branch_cases() -> Vec<(Instruction, Vec<u8>)> {
    let mut cases = Vec::new();
    let target = VA + BRANCH_TARGET_OFF;
    for code in Code::values() {
        if code == Code::INVALID || !code.op_code().mode64() {
            continue;
        }
        if denied_mnemonic(code.mnemonic())
            || matches!(
                code.mnemonic(),
                Mnemonic::Xbegin | Mnemonic::Xabort | Mnemonic::Xend | Mnemonic::Xtest
            )
        {
            continue;
        }
        let Some(instr) = std::panic::catch_unwind(|| Instruction::with_branch(code, target))
            .ok()
            .and_then(Result::ok)
        else {
            continue;
        };
        if !is_branch_flow(&instr) || instr.is_privileged() {
            continue;
        }
        let Some(bytes) = encode(&instr) else {
            continue;
        };
        if bytes.len() > 15 {
            continue;
        }
        cases.push((instr, bytes));
    }
    let ret = Instruction::with(Code::Retnq);
    if let Some(bytes) = encode(&ret) {
        cases.push((ret, bytes));
    }
    cases
}
fn catalog_stack_cases() -> Vec<(Instruction, Vec<u8>)> {
    let mut cases = Vec::new();
    let push = Instruction::with1(Code::Push_r64, Register::RAX);
    let pop = Instruction::with1(Code::Pop_r64, Register::RAX);
    let pushfq = Instruction::with(Code::Pushfq);
    for instr in [push.ok(), pop.ok(), Some(pushfq)].into_iter().flatten() {
        if let Some(bytes) = encode(&instr) {
            cases.push((instr, bytes));
        }
    }
    cases
}

fn catalog_cases() -> Vec<(Instruction, Vec<u8>)> {
    let mut cases = Vec::new();
    for code in Code::values() {
        if code == Code::INVALID {
            continue;
        }
        for &imm in &[0i32, 1, -1, 0x7F, -0x80] {
            let Some(instr) = build_instruction(code, imm) else {
                continue;
            };
            let Some(bytes) = encode(&instr) else {
                continue;
            };
            cases.push((instr, bytes));
            if code.op_code().op_kinds().iter().all(|kind| {
                !matches!(
                    kind,
                    OpCodeOperandKind::imm8
                        | OpCodeOperandKind::imm16
                        | OpCodeOperandKind::imm32
                        | OpCodeOperandKind::imm64
                        | OpCodeOperandKind::imm8sex16
                        | OpCodeOperandKind::imm8sex32
                        | OpCodeOperandKind::imm8sex64
                        | OpCodeOperandKind::imm32sex64
                )
            }) {
                break;
            }
        }
    }
    cases.extend(catalog_high8_cases());
    cases.extend(catalog_mixed_width_alias_cases());
    cases.extend(catalog_string_and_df_cases());
    cases.extend(catalog_rep_cases());
    cases.extend(catalog_memory_cases());
    cases.extend(catalog_mmx_cases());
    cases.extend(catalog_branch_cases());
    cases.extend(catalog_stack_cases());
    cases
}

fn fuzz_bytes_case(bytes: &[u8]) -> Option<(Instruction, Vec<u8>)> {
    let mut decoder = Decoder::with_ip(64, bytes, VA, host_profile::decoder().0);
    if !decoder.can_decode() {
        return None;
    }
    let instr = decoder.decode();
    if instr.is_invalid() || instr.len() == 0 {
        return None;
    }
    if instr.flow_control() != FlowControl::Next
        || instr.is_privileged()
        || instr.is_stack_instruction()
        || denied_mnemonic(instr.mnemonic())
    {
        return None;
    }
    match instr.encoding() {
        EncodingKind::Legacy | EncodingKind::VEX => {}
        _ => return None,
    }
    for i in 0..instr.op_count() {
        let kind = instr.op_kind(i);
        if op_kind_is_string_mem(kind) {
            continue;
        }
        if !matches!(
            kind,
            OpKind::Register
                | OpKind::Immediate8
                | OpKind::Immediate8_2nd
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate64
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
                | OpKind::Immediate8to64
                | OpKind::Immediate32to64
        ) {
            return None;
        }
        if kind == OpKind::Register {
            let reg = instr.op_register(i);
            if matches!(
                reg,
                Register::RSP | Register::ESP | Register::SP | Register::SPL
            ) || reg.is_cr()
                || reg.is_dr()
                || reg.is_segment_register()
                || reg.is_k()
            {
                return None;
            }
        }
    }
    if instr.has_rep_prefix() || instr.has_repe_prefix() || instr.has_repne_prefix() {
        return None;
    }
    let used = &bytes[..instr.len()];
    Some((instr, used.to_vec()))
}

fn vec_num(reg: Register) -> usize {
    reg.number()
}

fn ymm_qwords(state: &HostState, reg: Register) -> [u64; 4] {
    let bytes = &state.ymm[vec_num(reg)];
    let mut out = [0u64; 4];
    for (index, qword) in out.iter_mut().enumerate() {
        let offset = index * 8;
        *qword = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
    }
    out
}

fn xmm_qwords(state: &HostState, reg: Register) -> [u64; 2] {
    let q = ymm_qwords(state, reg);
    [q[0], q[1]]
}

fn sm3_dwords(instr: &Instruction, operand: u32, state: &HostState) -> [u32; 4] {
    let window;
    let bytes = match instr.op_kind(operand) {
        OpKind::Register => &state.ymm[vec_num(instr.op_register(operand))][..16],
        OpKind::Memory => {
            let address = instr
                .virtual_address(operand, 0, |reg, _, _| match reg {
                    Register::DS | Register::SS => Some(0),
                    _ if reg.is_gpr() => Some(state.gpr[reg.number()]),
                    _ => None,
                })
                .expect("SM3 data address");
            let offset = address
                .checked_sub(string_arena_addr() + STRING_WINDOW_OFF)
                .expect("SM3 source below data window") as usize;
            window = snapshot_string_window();
            &window[offset..offset + 16]
        }
        kind => panic!("unexpected SM3 source {kind:?}"),
    };
    std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}

fn store_qwords(bytes: &mut [u8], qwords: &[u64]) {
    for (index, qword) in qwords.iter().enumerate() {
        let offset = index * 8;
        bytes[offset..offset + 8].copy_from_slice(&qword.to_le_bytes());
    }
}

fn store_dwords(bytes: &mut [u8], dwords: &[u32]) {
    for (index, dword) in dwords.iter().enumerate() {
        let offset = index * 4;
        bytes[offset..offset + 4].copy_from_slice(&dword.to_le_bytes());
    }
}

fn write_vec_dest(state: &mut HostState, dest: Register, data: &[u8]) {
    let vec = vec_num(dest);
    if dest.is_xmm() {
        state.ymm[vec] = [0; 32];
        state.ymm[vec][..16].copy_from_slice(&data[..16]);
    } else {
        state.ymm[vec].copy_from_slice(&data[..32]);
    }
}

fn ror64(value: u64, count: u32) -> u64 {
    value.rotate_right(count)
}

fn rol32(value: u32, count: u32) -> u32 {
    value.rotate_left(count)
}

fn sha512_s0(value: u64) -> u64 {
    ror64(value, 1) ^ ror64(value, 8) ^ (value >> 7)
}

fn sha512_s1(value: u64) -> u64 {
    ror64(value, 19) ^ ror64(value, 61) ^ (value >> 6)
}

fn sha512_cap_sigma0(value: u64) -> u64 {
    ror64(value, 28) ^ ror64(value, 34) ^ ror64(value, 39)
}

fn sha512_cap_sigma1(value: u64) -> u64 {
    ror64(value, 14) ^ ror64(value, 18) ^ ror64(value, 41)
}

fn sha512_ch(e: u64, f: u64, g: u64) -> u64 {
    (e & f) ^ (g & !e)
}

fn sha512_maj(a: u64, b: u64, c: u64) -> u64 {
    (a & b) ^ (a & c) ^ (b & c)
}

fn sm3_p1(value: u32) -> u32 {
    value ^ rol32(value, 15) ^ rol32(value, 23)
}

fn cvt_f32_to_bf16(src: u32) -> u16 {
    let abs = src & 0x7fff_ffff;
    if abs < 0x0080_0000 {
        return ((src >> 16) as u16) & 0x8000;
    }
    if abs > 0x7f80_0000 {
        return ((src >> 16) as u16) | 0x0040;
    }
    let lsb = (src >> 16) & 1;
    let rounded = src.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn remaining_crypto_oracle(instr: &Instruction, start: &HostState) -> Option<HostState> {
    let dest = instr.op_register(0);
    let mut out = *start;
    match instr.mnemonic() {
        Mnemonic::Vsha512msg1 => {
            let w = ymm_qwords(start, dest);
            let src = xmm_qwords(start, instr.op_register(1));
            let result = [
                w[0].wrapping_add(sha512_s0(w[1])),
                w[1].wrapping_add(sha512_s0(w[2])),
                w[2].wrapping_add(sha512_s0(w[3])),
                w[3].wrapping_add(sha512_s0(src[0])),
            ];
            store_qwords(&mut out.ymm[vec_num(dest)], &result);
        }
        Mnemonic::Vsha512msg2 => {
            let a = ymm_qwords(start, dest);
            let b = ymm_qwords(start, instr.op_register(1));
            let w16 = a[0].wrapping_add(sha512_s1(b[2]));
            let w17 = a[1].wrapping_add(sha512_s1(b[3]));
            let w18 = a[2].wrapping_add(sha512_s1(w16));
            let w19 = a[3].wrapping_add(sha512_s1(w17));
            store_qwords(&mut out.ymm[vec_num(dest)], &[w16, w17, w18, w19]);
        }
        Mnemonic::Vsha512rnds2 => {
            let dest_q = ymm_qwords(start, dest);
            let src = ymm_qwords(start, instr.op_register(1));
            let wk = xmm_qwords(start, instr.op_register(2));
            let mut a = src[3];
            let mut b = src[2];
            let mut c = dest_q[3];
            let mut d = dest_q[2];
            let mut e = src[1];
            let mut f = src[0];
            let mut g = dest_q[1];
            let mut h = dest_q[0];
            for &wk_i in &wk {
                let t1 = h
                    .wrapping_add(sha512_cap_sigma1(e))
                    .wrapping_add(sha512_ch(e, f, g))
                    .wrapping_add(wk_i);
                let t2 = sha512_cap_sigma0(a).wrapping_add(sha512_maj(a, b, c));
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            store_qwords(&mut out.ymm[vec_num(dest)], &[f, e, b, a]);
        }
        Mnemonic::Vsm3msg1 => {
            let a = sm3_dwords(instr, 0, start);
            let b = sm3_dwords(instr, 1, start);
            let c = sm3_dwords(instr, 2, start);
            let tmp0 = a[0] ^ c[0] ^ rol32(b[0], 15);
            let tmp1 = a[1] ^ c[1] ^ rol32(b[1], 15);
            let tmp2 = a[2] ^ c[2] ^ rol32(b[2], 15);
            let tmp3 = a[3] ^ c[3];
            let mut bytes = [0u8; 16];
            store_dwords(
                &mut bytes,
                &[sm3_p1(tmp0), sm3_p1(tmp1), sm3_p1(tmp2), sm3_p1(tmp3)],
            );
            write_vec_dest(&mut out, dest, &bytes);
        }
        Mnemonic::Vsm3msg2 => {
            let wt = sm3_dwords(instr, 0, start);
            let b = sm3_dwords(instr, 1, start);
            let c = sm3_dwords(instr, 2, start);
            let w16 = rol32(b[0], 7) ^ c[0] ^ wt[0];
            let w17 = rol32(b[1], 7) ^ c[1] ^ wt[1];
            let w18 = rol32(b[2], 7) ^ c[2] ^ wt[2];
            let mut w19 = rol32(b[3], 7) ^ c[3] ^ wt[3];
            w19 ^= rol32(w16, 6) ^ rol32(w16, 15) ^ rol32(w16, 30);
            let mut bytes = [0u8; 16];
            store_dwords(&mut bytes, &[w16, w17, w18, w19]);
            write_vec_dest(&mut out, dest, &bytes);
        }
        Mnemonic::Vcvtneps2bf16 => {
            if instr.op_kind(1) != OpKind::Register {
                return None;
            }
            let src = instr.op_register(1);
            if !src.is_xmm() && !src.is_ymm() {
                return None;
            }
            let lanes = if src.is_ymm() { 8 } else { 4 };
            let mut packed = [0u8; 16];
            for lane in 0..lanes {
                let offset = lane * 4;
                let src_bits = u32::from_le_bytes(
                    start.ymm[vec_num(src)][offset..offset + 4]
                        .try_into()
                        .unwrap(),
                );
                packed[lane * 2..lane * 2 + 2]
                    .copy_from_slice(&cvt_f32_to_bf16(src_bits).to_le_bytes());
            }
            write_vec_dest(&mut out, dest, &packed);
        }
        _ => return None,
    }
    out.fx
        .project_error_pointers(host_profile::FX.zero_idle_pointers);
    Some(out)
}

fn probe_state(instr: &Instruction) -> HostState {
    if uses_data_arena(instr) || needs_trap(instr) {
        prepare_string_arena();
        let mut state = HostState::blank();
        bind_data_pointers(instr, &mut state);
        if instr.has_rep_prefix() || instr.has_repe_prefix() || instr.has_repne_prefix() {
            state.gpr[1] = 2;
        }
        state
    } else {
        HostState::blank()
    }
}

fn double_shift_count(instr: &Instruction, start: &HostState) -> Option<u64> {
    if !matches!(instr.mnemonic(), Mnemonic::Shld | Mnemonic::Shrd) {
        return None;
    }
    let last = instr.op_count().checked_sub(1)?;
    match instr.op_kind(last) {
        OpKind::Immediate8 | OpKind::Immediate8_2nd => Some(u64::from(instr.immediate8())),
        OpKind::Register if instr.op_register(last) == Register::CL => {
            Some(u64::from(start.gpr[1] as u8))
        }
        _ => None,
    }
}

fn is_undefined_result(instr: &Instruction, start: &HostState) -> bool {
    if instr.mnemonic() == Mnemonic::Bswap && dest_size_bytes(instr) == Some(2) {
        return true;
    }
    if let Some(count) = double_shift_count(instr, start) {
        // A memory destination has no register size; its width is the
        // operand's memory size (`SHLD m16, r16, CL` reaches counts 17..31,
        // whose result and CF/SF/ZF/PF are architecturally undefined).
        let bits = match dest_size_bytes(instr) {
            Some(bytes) => bytes * 8,
            None if instr.memory_size().size() > 0 => instr.memory_size().size() * 8,
            None => return false,
        };
        let mask = if bits == 64 { 0x3f } else { 0x1f };
        if (count & mask) > bits as u64 {
            return true;
        }
    }
    // FBLD of a digit above 9 has an architecturally undefined result.
    if instr.mnemonic() == Mnemonic::Fbld {
        prepare_string_arena();
        let base = string_arena_addr();
        let rsi = start.gpr[6];
        if rsi >= base && rsi + 10 <= base + STRING_ARENA_LEN as u64 {
            let mut digits = [0u8; 9];
            unsafe {
                ptr::copy_nonoverlapping(
                    string_arena_ptr().add((rsi - base) as usize),
                    digits.as_mut_ptr(),
                    9,
                );
            }
            return digits.iter().any(|byte| byte & 0xF > 9 || byte >> 4 > 9);
        }
    }
    false
}

fn run_case(instr: &Instruction, bytes: &[u8], mismatches: &mut Vec<Mismatch>, stats: &mut Stats) {
    let _guard = DIFF_LOCK.lock().expect("host differential lock");
    stats.candidates += 1;
    if execute_archsem(bytes, &probe_state(instr)).is_err() {
        stats.skipped_archsem += 1;
        return;
    }
    let arena = uses_data_arena(instr) || needs_trap(instr);
    let trap = needs_trap(instr);
    let states = seed_states(instr);
    for start in &states {
        if is_undefined_result(instr, start) {
            continue;
        }
        if arena {
            prepare_string_arena();
        }
        if host_profile::XSTATE.tiles {
            release_tiles();
        }
        let host = match host::execute(bytes, start, trap) {
            Ok(state) => state,
            Err(HostFault::Ill) => {
                if let Some(expected) = remaining_crypto_oracle(instr, start) {
                    match execute_archsem_for_oracle(bytes, start) {
                        Ok(asem) => {
                            if asem.fault.is_some() {
                                stats.mismatches += 1;
                                mismatches.push(Mismatch {
                                    mnemonic: format!("{:?}", instr.mnemonic()),
                                    bytes: bytes.to_vec(),
                                    detail: "archsem faulted; software oracle did not".into(),
                                });
                            } else {
                                note_compared(instr, start, stats);
                                if let Some(detail) =
                                    compare(instr, bytes, start, &expected, &asem.state, None, None)
                                {
                                    stats.mismatches += 1;
                                    mismatches.push(Mismatch {
                                        mnemonic: format!("{:?}", instr.mnemonic()),
                                        bytes: bytes.to_vec(),
                                        detail: format!("software-oracle {detail}"),
                                    });
                                    return;
                                }
                            }
                        }
                        Err(error) => {
                            stats.mismatches += 1;
                            mismatches.push(Mismatch {
                                mnemonic: format!("{:?}", instr.mnemonic()),
                                bytes: bytes.to_vec(),
                                detail: format!("archsem failed under software oracle: {error}"),
                            });
                            return;
                        }
                    }
                    continue;
                }
                stats.skipped_ud += 1;
                return;
            }
            Err(HostFault::Fpe) => {
                match execute_archsem(bytes, start) {
                    Ok(asem) if asem.fault.is_some() => {
                        note_compared(instr, start, stats);
                    }
                    Ok(_) => {
                        stats.mismatches += 1;
                        mismatches.push(Mismatch {
                            mnemonic: format!("{:?}", instr.mnemonic()),
                            bytes: bytes.to_vec(),
                            detail: "host #DE/#FPE but archsem did not fault".into(),
                        });
                    }
                    Err(_) => stats.skipped_archsem += 1,
                }
                continue;
            }
            Err(HostFault::Segv) if RSI_MISALIGN.with(std::cell::Cell::get) != 0 => {
                // Misaligned sweep: the host's alignment #GP arrives as SIGSEGV.
                match execute_archsem(bytes, start) {
                    Ok(asem) if asem.fault.is_some() => stats.compared_faults += 1,
                    Ok(_) => {
                        stats.mismatches += 1;
                        mismatches.push(Mismatch {
                            mnemonic: format!("{:?}", instr.mnemonic()),
                            bytes: bytes.to_vec(),
                            detail: "host #GP (misaligned) but archsem did not fault".into(),
                        });
                    }
                    Err(_) => stats.skipped_archsem += 1,
                }
                continue;
            }
            Err(HostFault::Segv) => {
                // SIGSEGV delivers #GP, #SS and #PF, as for an invalid
                // LDTILECFG image.
                match execute_archsem(bytes, start) {
                    Ok(asem) if matches!(asem.fault, Some("#GP" | "#SS" | "#PF")) => {
                        stats.compared_faults += 1;
                    }
                    Ok(asem) => {
                        stats.mismatches += 1;
                        mismatches.push(Mismatch {
                            mnemonic: format!("{:?}", instr.mnemonic()),
                            bytes: bytes.to_vec(),
                            detail: format!("host SIGSEGV but archsem {:?}", asem.fault),
                        });
                    }
                    Err(_) => stats.skipped_archsem += 1,
                }
                continue;
            }
            Err(_) => {
                stats.skipped_host += 1;
                return;
            }
        };
        let host_tiles = host_profile::XSTATE.tiles.then(tile_config);
        let host_mem = arena.then(snapshot_string_window);
        if arena {
            prepare_string_arena();
        }
        match execute_archsem(bytes, start) {
            Ok(asem) => {
                if asem.fault.is_some() {
                    stats.mismatches += 1;
                    mismatches.push(Mismatch {
                        mnemonic: format!("{:?}", instr.mnemonic()),
                        bytes: bytes.to_vec(),
                        detail: "archsem faulted; host did not".into(),
                    });
                    continue;
                }
                note_compared(instr, start, stats);
                if let Some(detail) = compare(
                    instr,
                    bytes,
                    start,
                    &host,
                    &asem.state,
                    host_mem.as_ref(),
                    asem.mem.as_ref(),
                ) {
                    stats.mismatches += 1;
                    mismatches.push(Mismatch {
                        mnemonic: format!("{:?}", instr.mnemonic()),
                        bytes: bytes.to_vec(),
                        detail,
                    });
                    return;
                }
                if host_tiles != asem.tiles {
                    stats.mismatches += 1;
                    mismatches.push(Mismatch {
                        mnemonic: format!("{:?}", instr.mnemonic()),
                        bytes: bytes.to_vec(),
                        detail: format!("TILECFG: host={host_tiles:02x?} asem={:02x?}", asem.tiles),
                    });
                    return;
                }
            }
            Err(_) => stats.skipped_archsem += 1,
        }
    }
}

#[derive(Default)]
struct Stats {
    candidates: u64,
    compared: u64,
    skipped_archsem: u64,
    skipped_ud: u64,
    skipped_host: u64,
    mismatches: u64,
    avx_compared: u64,
    avx2_compared: u64,
    ymm_compared: u64,
    compared_w8: u64,
    compared_w16: u64,
    compared_w32: u64,
    compared_w64: u64,
    compared_w128: u64,
    compared_w256: u64,
    flag_sensitive_compared: u64,
    compared_ah: u64,
    compared_df: u64,
    compared_mixed_width: u64,
    compared_mem: u64,
    compared_mmx: u64,
    compared_rep: u64,
    compared_rep_fwd: u64,
    compared_rep_bwd: u64,
    compared_faults: u64,
}

/// SHLD/SHRD at every width, register and memory destination, imm8 and CL
/// counts. CL forms sweep every count 0..=63: counts above the operand width
/// (16-bit forms only, after the 5-bit mask) leave the result and CF/SF/ZF/PF
/// undefined and are skipped; every other count must match the CPU exactly.
#[test]
fn double_shifts_match_the_host_cpu_at_every_width_and_count() {
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let mut undefined = 0u64;
    let mut forms = std::collections::BTreeSet::new();
    // The generic catalog has no `m, r, imm8` shape; add every imm8 count for
    // the memory-destination imm8 codes.
    let mut cases: Vec<_> = catalog_cases()
        .into_iter()
        .filter(|(instr, _)| matches!(instr.mnemonic(), Mnemonic::Shld | Mnemonic::Shrd))
        .collect();
    for (code, reg) in [
        (Code::Shld_rm16_r16_imm8, Register::BX),
        (Code::Shld_rm32_r32_imm8, Register::EBX),
        (Code::Shld_rm64_r64_imm8, Register::RBX),
        (Code::Shrd_rm16_r16_imm8, Register::BX),
        (Code::Shrd_rm32_r32_imm8, Register::EBX),
        (Code::Shrd_rm64_r64_imm8, Register::RBX),
    ] {
        for count in 0..64i32 {
            let Ok(instr) = Instruction::with3(code, rsi_mem(), reg, count) else {
                continue;
            };
            if let Some(bytes) = encode(&instr) {
                cases.push((instr, bytes));
            }
        }
    }
    for (instr, bytes) in cases {
        forms.insert(format!(
            "{:?}{}",
            instr.code(),
            if uses_explicit_memory(&instr) {
                ":mem"
            } else {
                ":reg"
            }
        ));
        run_case(&instr, &bytes, &mut mismatches, &mut stats);
        if double_shift_count(&instr, &HostState::blank()).is_none()
            || matches!(instr.op_kind(2), OpKind::Immediate8)
        {
            continue;
        }
        let arena = uses_data_arena(&instr);
        for seed in seed_states(&instr).into_iter().take(4) {
            for count in 0..64u64 {
                let _guard = DIFF_LOCK.lock().expect("host differential lock");
                let mut start = seed;
                start.gpr[1] = (start.gpr[1] & !0xFF) | count;
                if is_undefined_result(&instr, &start) {
                    undefined += 1;
                    continue;
                }
                if arena {
                    prepare_string_arena();
                }
                let Ok(host) = host::execute(&bytes, &start, false) else {
                    stats.skipped_host += 1;
                    continue;
                };
                let host_mem = arena.then(snapshot_string_window);
                if arena {
                    prepare_string_arena();
                }
                let asem = match execute_archsem(&bytes, &start) {
                    Ok(asem) if asem.fault.is_none() => asem,
                    Ok(_) => {
                        mismatches.push(Mismatch {
                            mnemonic: format!("{:?}", instr.mnemonic()),
                            bytes: bytes.clone(),
                            detail: format!("count {count}: archsem faulted"),
                        });
                        continue;
                    }
                    Err(error) => {
                        mismatches.push(Mismatch {
                            mnemonic: format!("{:?}", instr.mnemonic()),
                            bytes: bytes.clone(),
                            detail: format!("count {count}: {error}"),
                        });
                        continue;
                    }
                };
                note_compared(&instr, &start, &mut stats);
                if let Some(detail) = compare(
                    &instr,
                    &bytes,
                    &start,
                    &host,
                    &asem.state,
                    host_mem.as_ref(),
                    asem.mem.as_ref(),
                ) {
                    mismatches.push(Mismatch {
                        mnemonic: format!("{:?}", instr.mnemonic()),
                        bytes: bytes.clone(),
                        detail: format!("count {count}: {detail}"),
                    });
                }
            }
        }
    }
    eprintln!(
        "SHLD/SHRD sweep: forms={} compared={} mem={} undefined_skipped={} skipped_archsem={} mismatches={}",
        forms.len(),
        stats.compared,
        stats.compared_mem,
        undefined,
        stats.skipped_archsem,
        mismatches.len()
    );
    for item in mismatches.iter().take(16) {
        eprintln!(
            "MISMATCH {} {:02x?} {}",
            item.mnemonic, item.bytes, item.detail
        );
    }
    assert!(
        mismatches.is_empty(),
        "{} SHLD/SHRD mismatches",
        mismatches.len()
    );
    assert_eq!(
        forms.len(),
        24,
        "every SHLD/SHRD code as reg and mem: {forms:?}"
    );
    assert!(undefined > 0 && stats.compared_mem > 100);
}

/// Vector memory forms with `[RSI]` displaced off natural alignment: legacy
/// SSE `m128` forms and the explicitly aligned moves must raise #GP exactly where
/// the CPU does, and the unaligned forms (MOVUPS, VEX non-moves, scalar m32/m64,
/// LDDQU, PCMPxSTRx, ...) must complete with the CPU's result.
#[test]
fn misaligned_vector_memory_operands_match_the_host_cpu() {
    assert!(
        std::is_x86_feature_detected!("avx"),
        "the trampoline stores YMM; this host must implement AVX"
    );
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let mut ymm_faults = 0u64;
    for (instr, bytes) in catalog_memory_cases() {
        if !uses_vector(&instr) || instr.memory_size().size() < 4 {
            continue;
        }
        for offset in [8u64, 16] {
            if offset >= instr.memory_size().size() as u64 {
                continue;
            }
            RSI_MISALIGN.with(|cell| cell.set(offset));
            let before = stats.compared_faults;
            run_case(&instr, &bytes, &mut mismatches, &mut stats);
            if offset == 16 && uses_ymm(&instr) && stats.compared_faults > before {
                ymm_faults += 1;
            }
            RSI_MISALIGN.with(|cell| cell.set(0));
        }
        if mismatches.len() >= 32 {
            break;
        }
    }
    eprintln!(
        "misaligned vector sweep: compared={} faults={} ymm16_faults={} skipped_archsem={} mismatches={}",
        stats.compared, stats.compared_faults, ymm_faults, stats.skipped_archsem, stats.mismatches
    );
    if !mismatches.is_empty() {
        for item in mismatches.iter().take(16) {
            eprintln!(
                "MISMATCH {} {:02x?} {}",
                item.mnemonic, item.bytes, item.detail
            );
        }
        panic!(
            "{} misaligned-vector mismatches; compared {} executions",
            mismatches.len(),
            stats.compared
        );
    }
    assert!(
        stats.compared_faults > 500 && stats.compared > 500 && ymm_faults >= 3,
        "misaligned sweep incomplete: faults={} completions={} ymm16_faults={}",
        stats.compared_faults,
        stats.compared,
        ymm_faults
    );
}

/// The locked read-modify-writes against the CPU: every LOCK-prefixed memory
/// form of the lock-capable rows, implicitly locked memory XCHG, and all
/// CMPccXADD encodings, each lifted to its one first-class atomic event and
/// executed under `sequential_atomics`.
#[test]
fn locked_rmw_semantics_match_the_host_cpu() {
    assert!(
        std::is_x86_feature_detected!("avx"),
        "the trampoline stores YMM; this host must implement AVX"
    );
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
                | Mnemonic::Cmpxchg16b
        )
    };
    let mut cases = Vec::new();
    let mut cmpccxadd = 0usize;
    for (instr, bytes) in catalog_memory_cases() {
        let mnemonic = instr.mnemonic();
        let implicitly_locked =
            mnemonic == Mnemonic::Xchg || instr.cpuid_features().contains(&CpuidFeature::CMPCCXADD);
        if implicitly_locked {
            // Implicitly locked: no prefix to add.
            cmpccxadd += usize::from(mnemonic != Mnemonic::Xchg);
            cases.push((instr, bytes));
        } else if lockable(mnemonic) && instr.op0_kind() == OpKind::Memory {
            // LOCK is legal only with a memory destination.
            let mut locked = instr;
            locked.set_has_lock_prefix(true);
            if let Some(bytes) = encode(&locked) {
                cases.push((locked, bytes));
            }
        }
    }
    assert_eq!(cmpccxadd, 32, "every CMPccXADD encoding is in the sweep");

    SEQUENTIAL_ATOMICS.with(|cell| cell.set(true));
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let mut refused = Vec::new();
    for (instr, bytes) in &cases {
        if let Err(error) = execute_archsem(bytes, &probe_state(instr)) {
            refused.push(format!("{:?} {bytes:02x?}: {error}", instr.code()));
        }
        run_case(instr, bytes, &mut mismatches, &mut stats);
    }
    for item in refused.iter().take(40) {
        eprintln!("REFUSED {item}");
    }
    SEQUENTIAL_ATOMICS.with(|cell| cell.set(false));
    eprintln!(
        "locked RMW sweep: cases={} compared={} skipped_archsem={} mismatches={}",
        cases.len(),
        stats.compared,
        stats.skipped_archsem,
        stats.mismatches
    );
    if !mismatches.is_empty() {
        for item in mismatches.iter().take(16) {
            eprintln!(
                "MISMATCH {} {:02x?} {}",
                item.mnemonic, item.bytes, item.detail
            );
        }
        panic!(
            "{} locked-RMW mismatches; compared {} executions",
            mismatches.len(),
            stats.compared
        );
    }
    assert_eq!(
        stats.skipped_archsem, 0,
        "every locked form must lift and execute exactly"
    );
    assert!(
        stats.compared > cases.len() as u64,
        "compared {}",
        stats.compared
    );
}

#[test]
fn operand_width_and_flag_sensitive_semantics_match_the_host_cpu() {
    assert!(
        std::is_x86_feature_detected!("avx"),
        "the trampoline stores YMM; this host must implement AVX"
    );
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    for (instr, bytes) in catalog_cases() {
        let gpr_width = matches!(dest_size_bytes(&instr), Some(1 | 2 | 4 | 8));
        let flag_in = status_flags_read(&instr) != 0;
        if !gpr_width && !flag_in {
            continue;
        }
        run_case(&instr, &bytes, &mut mismatches, &mut stats);
        if mismatches.len() >= 32 {
            break;
        }
    }
    eprintln!(
        "width/flag sweep: compared={} w8={} w16={} w32={} w64={} flag_in={} mismatches={}",
        stats.compared,
        stats.compared_w8,
        stats.compared_w16,
        stats.compared_w32,
        stats.compared_w64,
        stats.flag_sensitive_compared,
        stats.mismatches
    );
    if !mismatches.is_empty() {
        for item in mismatches.iter().take(16) {
            eprintln!(
                "MISMATCH {} {:02x?} {}",
                item.mnemonic, item.bytes, item.detail
            );
        }
        panic!(
            "{} width/flag mismatches; compared {} executions",
            mismatches.len(),
            stats.compared
        );
    }
    assert!(
        stats.compared_w8 > 10
            && stats.compared_w16 > 10
            && stats.compared_w32 > 10
            && stats.compared_w64 > 10,
        "GPR width sweep incomplete: 8={} 16={} 32={} 64={}",
        stats.compared_w8,
        stats.compared_w16,
        stats.compared_w32,
        stats.compared_w64
    );
    assert!(
        stats.flag_sensitive_compared > 50,
        "expected isolated CF/PF/AF/ZF/SF/OF on CMOV/SET/ADC/SBB, got {}",
        stats.flag_sensitive_compared
    );
}

#[test]
fn x86_semantics_match_the_host_cpu() {
    assert!(
        std::is_x86_feature_detected!("avx"),
        "the trampoline stores YMM; this host must implement AVX"
    );
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();

    let catalog = catalog_cases();
    eprintln!("catalog register-only encodings: {}", catalog.len());
    for (instr, bytes) in &catalog {
        run_case(instr, bytes, &mut mismatches, &mut stats);
        if mismatches.len() >= 32 {
            break;
        }
    }

    let extra = std::env::var("ARCHSEM_HOST_FUZZ_ITERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4096usize);
    let mut seed = 0xC0FF_EE12_3456_789A;
    for _ in 0..extra {
        if mismatches.len() >= 32 {
            break;
        }
        let bytes = random_bytes(&mut seed, 15);
        let Some((instr, used)) = fuzz_bytes_case(&bytes) else {
            continue;
        };
        run_case(&instr, &used, &mut mismatches, &mut stats);
    }

    eprintln!(
        "host-cpu fuzz: candidates={} compared={} avx={} avx2={} ymm={} w8={} w16={} w32={} w64={} w128={} w256={} flag_in={} ah={} df={} mixed={} mem={} mmx={} rep={} skip_asem={} skip_ud={} skip_host={} mismatches={}",
        stats.candidates,
        stats.compared,
        stats.avx_compared,
        stats.avx2_compared,
        stats.ymm_compared,
        stats.compared_w8,
        stats.compared_w16,
        stats.compared_w32,
        stats.compared_w64,
        stats.compared_w128,
        stats.compared_w256,
        stats.flag_sensitive_compared,
        stats.compared_ah,
        stats.compared_df,
        stats.compared_mixed_width,
        stats.compared_mem,
        stats.compared_mmx,
        stats.compared_rep,
        stats.skipped_archsem,
        stats.skipped_ud,
        stats.skipped_host,
        stats.mismatches
    );
    if !mismatches.is_empty() {
        for item in mismatches.iter().take(16) {
            eprintln!(
                "MISMATCH {} {:02x?} {}",
                item.mnemonic, item.bytes, item.detail
            );
        }
        panic!(
            "{} host-cpu mismatches (showing up to 16); compared {} executions",
            mismatches.len(),
            stats.compared
        );
    }
    assert!(
        stats.compared > 100,
        "expected a substantial compared corpus, got {}",
        stats.compared
    );
    assert_width_and_flag_coverage(&stats);
}

fn assert_width_and_flag_coverage(stats: &Stats) {
    assert!(
        stats.compared_w8 > 10,
        "expected 8-bit register encodings compared, got {}",
        stats.compared_w8
    );
    assert!(
        stats.compared_w16 > 10,
        "expected 16-bit register encodings compared, got {}",
        stats.compared_w16
    );
    assert!(
        stats.compared_w32 > 10,
        "expected 32-bit register encodings compared, got {}",
        stats.compared_w32
    );
    assert!(
        stats.compared_w64 > 10,
        "expected 64-bit register encodings compared, got {}",
        stats.compared_w64
    );
    assert!(
        stats.compared_w128 > 10,
        "expected 128-bit vector encodings compared, got {}",
        stats.compared_w128
    );
    assert!(
        stats.compared_w256 > 10,
        "expected 256-bit vector encodings compared, got {}",
        stats.compared_w256
    );
    assert!(
        stats.flag_sensitive_compared > 50,
        "expected flag-consuming encodings (CMOV/SET/ADC/SBB/…) compared under isolated CF/PF/ZF/SF/OF, got {}",
        stats.flag_sensitive_compared
    );
    assert!(
        stats.compared_ah > 10,
        "expected high-8 AH/BH/CH/DH encodings compared, got {}",
        stats.compared_ah
    );
    assert!(
        stats.compared_df > 0,
        "expected DF-sensitive CLD/STD/string encodings compared, got {}",
        stats.compared_df
    );
    assert!(
        stats.compared_mixed_width > 0,
        "expected mixed-width XMM/YMM alias encodings compared, got {}",
        stats.compared_mixed_width
    );
    assert!(
        stats.compared_mem > 10,
        "expected explicit memory encodings compared, got {}",
        stats.compared_mem
    );
    assert!(
        stats.compared_rep > 0,
        "expected REP encodings compared, got {}",
        stats.compared_rep
    );
}

#[test]
fn rep_string_semantics_match_the_host_cpu() {
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let cases = catalog_rep_cases();
    eprintln!("REP encodings: {}", cases.len());
    for (instr, bytes) in &cases {
        run_case(instr, bytes, &mut mismatches, &mut stats);
        if mismatches.len() >= 16 {
            break;
        }
    }
    eprintln!(
        "REP: candidates={} compared={} fwd={} bwd={} skip_asem={} skip_ud={} skip_host={} mismatches={}",
        stats.candidates,
        stats.compared,
        stats.compared_rep_fwd,
        stats.compared_rep_bwd,
        stats.skipped_archsem,
        stats.skipped_ud,
        stats.skipped_host,
        stats.mismatches
    );
    if !mismatches.is_empty() {
        for item in mismatches.iter().take(16) {
            eprintln!(
                "MISMATCH {} {:02x?} {}",
                item.mnemonic, item.bytes, item.detail
            );
        }
        panic!(
            "{} REP mismatches; compared {}",
            mismatches.len(),
            stats.compared
        );
    }
    assert!(
        stats.compared_rep_fwd > 0 && stats.compared_rep_bwd > 0,
        "expected REP both DF directions, fwd={} bwd={}",
        stats.compared_rep_fwd,
        stats.compared_rep_bwd
    );
}

#[test]
fn stack_and_branch_semantics_match_the_host_cpu() {
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let mut cases = catalog_stack_cases();
    cases.extend(catalog_branch_cases());
    eprintln!("stack/branch encodings: {}", cases.len());
    // Near JMP and every Jcc have semantic rows: archsem must lift each one
    // (a refusal here would silently drop it from the comparison).
    let mut refused_branches = Vec::new();
    for (instr, bytes) in &cases {
        let near_jump_or_jcc = matches!(
            instr.flow_control(),
            FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch
        ) && (instr.mnemonic() == Mnemonic::Jmp
            || instr.condition_code() != iced_x86::ConditionCode::None
                && format!("{:?}", instr.mnemonic()).starts_with('J'))
            // iced also encodes the AMD-only 64-bit rel16 forms; the Intel
            // decode (archsem's and the host's) reads those bytes differently.
            && Decoder::with_ip(64, bytes, VA, host_profile::decoder().0).decode().code() == instr.code();
        if near_jump_or_jcc && let Err(error) = execute_archsem(bytes, &probe_state(instr)) {
            refused_branches.push(format!("{:?} {bytes:02x?}: {error}", instr.code()));
        }
    }
    assert!(
        refused_branches.is_empty(),
        "near JMP/Jcc refused by archsem: {refused_branches:#?}"
    );
    for (instr, bytes) in &cases {
        run_case(instr, bytes, &mut mismatches, &mut stats);
        if mismatches.len() >= 16 {
            break;
        }
    }
    eprintln!(
        "stack/branch: candidates={} compared={} skip_asem={} skip_ud={} skip_host={} mismatches={}",
        stats.candidates,
        stats.compared,
        stats.skipped_archsem,
        stats.skipped_ud,
        stats.skipped_host,
        stats.mismatches
    );
    if !mismatches.is_empty() {
        for item in mismatches.iter().take(16) {
            eprintln!(
                "MISMATCH {} {:02x?} {}",
                item.mnemonic, item.bytes, item.detail
            );
        }
        panic!(
            "{} stack/branch mismatches; compared {}",
            mismatches.len(),
            stats.compared
        );
    }
    assert!(
        stats.compared > 0,
        "expected stack/branch encodings compared, got {}",
        stats.compared
    );
}

#[test]
fn avx_avx2_ymm_register_semantics_match_the_host_cpu() {
    assert!(
        std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("avx2"),
        "AVX/AVX2 host required"
    );
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let catalog = catalog_cases();
    let mut avx_encodings = 0u64;
    for (instr, bytes) in &catalog {
        if !is_classic_avx(instr) {
            continue;
        }
        avx_encodings += 1;
        run_case(instr, bytes, &mut mismatches, &mut stats);
        if mismatches.len() >= 32 {
            break;
        }
    }
    eprintln!(
        "AVX/AVX2/YMM host-cpu: encodings={avx_encodings} candidates={} compared={} avx={} avx2={} ymm={} skip_asem={} skip_ud={} mismatches={}",
        stats.candidates,
        stats.compared,
        stats.avx_compared,
        stats.avx2_compared,
        stats.ymm_compared,
        stats.skipped_archsem,
        stats.skipped_ud,
        stats.mismatches
    );
    if !mismatches.is_empty() {
        for item in mismatches.iter().take(16) {
            eprintln!(
                "MISMATCH {} {:02x?} {}",
                item.mnemonic, item.bytes, item.detail
            );
        }
        panic!(
            "{} AVX host-cpu mismatches; compared {} executions",
            mismatches.len(),
            stats.compared
        );
    }
    assert!(
        stats.avx_compared > 200,
        "expected a substantial AVX compared corpus, got {}",
        stats.avx_compared
    );
    assert!(
        stats.avx2_compared > 100,
        "expected AVX2 encodings compared against the host, got {}",
        stats.avx2_compared
    );
    assert!(
        stats.ymm_compared > 100,
        "expected 256-bit YMM encodings compared against the host, got {}",
        stats.ymm_compared
    );
}

#[test]
fn remaining_crypto_ir_matches_software_oracle() {
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    for (instr, bytes) in catalog_cases() {
        if !matches!(
            instr.mnemonic(),
            Mnemonic::Vsha512msg1
                | Mnemonic::Vsha512msg2
                | Mnemonic::Vsha512rnds2
                | Mnemonic::Vsm3msg1
                | Mnemonic::Vsm3msg2
                | Mnemonic::Vcvtneps2bf16
        ) {
            continue;
        }
        run_case(&instr, &bytes, &mut mismatches, &mut stats);
    }
    eprintln!(
        "remaining-crypto IR oracle: candidates={} compared={} skip_ud={} mismatches={}",
        stats.candidates, stats.compared, stats.skipped_ud, stats.mismatches
    );
    if !mismatches.is_empty() {
        for item in mismatches.iter().take(16) {
            eprintln!(
                "MISMATCH {} {:02x?} {}",
                item.mnemonic, item.bytes, item.detail
            );
        }
        panic!(
            "{} remaining-crypto IR mismatches; compared {} executions",
            mismatches.len(),
            stats.compared
        );
    }
    assert!(
        stats.compared >= 8,
        "expected SHA512/SM3/NE-CONVERT IR to interpret, got {}",
        stats.compared
    );
}

fn encode_regs(code: Code, regs: &[Register]) -> Option<(Instruction, Vec<u8>)> {
    let ops: Vec<EncOp> = regs.iter().copied().map(EncOp::Reg).collect();
    let instr = assemble(code, &ops)?;
    let bytes = encode(&instr)?;
    Some((instr, bytes))
}

fn remaining_crypto_operand_shapes() -> Vec<(Instruction, Vec<u8>)> {
    let mut cases = Vec::new();
    let two_ymm_xmm = [
        [Register::YMM0, Register::XMM1],
        [Register::YMM0, Register::XMM0],
        [Register::YMM3, Register::XMM2],
        [Register::YMM7, Register::XMM7],
    ];
    for regs in two_ymm_xmm {
        if let Some(case) = encode_regs(Code::VEX_Vsha512msg1_ymm_xmm, &regs) {
            cases.push(case);
        }
    }
    let two_ymm = [
        [Register::YMM0, Register::YMM1],
        [Register::YMM0, Register::YMM0],
        [Register::YMM3, Register::YMM2],
        [Register::YMM7, Register::YMM7],
    ];
    for regs in two_ymm {
        if let Some(case) = encode_regs(Code::VEX_Vsha512msg2_ymm_ymm, &regs) {
            cases.push(case);
        }
    }
    let three_ymm_ymm_xmm = [
        [Register::YMM0, Register::YMM1, Register::XMM2],
        [Register::YMM0, Register::YMM0, Register::XMM1],
        [Register::YMM2, Register::YMM1, Register::XMM2],
        [Register::YMM0, Register::YMM0, Register::XMM0],
        [Register::YMM5, Register::YMM6, Register::XMM7],
    ];
    for regs in three_ymm_ymm_xmm {
        if let Some(case) = encode_regs(Code::VEX_Vsha512rnds2_ymm_ymm_xmm, &regs) {
            cases.push(case);
        }
    }
    let three_xmm = [
        [Register::XMM0, Register::XMM1, Register::XMM2],
        [Register::XMM0, Register::XMM0, Register::XMM1],
        [Register::XMM0, Register::XMM1, Register::XMM0],
        [Register::XMM0, Register::XMM0, Register::XMM0],
        [Register::XMM3, Register::XMM2, Register::XMM1],
    ];
    for regs in three_xmm {
        if let Some(case) = encode_regs(Code::VEX_Vsm3msg1_xmm_xmm_xmmm128, &regs) {
            cases.push(case);
        }
        if let Some(case) = encode_regs(Code::VEX_Vsm3msg2_xmm_xmm_xmmm128, &regs) {
            cases.push(case);
        }
    }
    let two_xmm = [
        [Register::XMM0, Register::XMM1],
        [Register::XMM0, Register::XMM0],
        [Register::XMM3, Register::XMM2],
    ];
    for regs in two_xmm {
        if let Some(case) = encode_regs(Code::VEX_Vcvtneps2bf16_xmm_xmmm128, &regs) {
            cases.push(case);
        }
    }
    let xmm_ymm = [
        [Register::XMM0, Register::YMM1],
        [Register::XMM0, Register::YMM0],
        [Register::XMM2, Register::YMM3],
        [Register::XMM3, Register::YMM7],
    ];
    for regs in xmm_ymm {
        if let Some(case) = encode_regs(Code::VEX_Vcvtneps2bf16_xmm_ymmm256, &regs) {
            cases.push(case);
        }
    }
    cases
}

#[test]
fn remaining_crypto_ir_matches_software_oracle_across_operand_shapes() {
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let cases = remaining_crypto_operand_shapes();
    assert!(
        cases.len() >= 20,
        "expected dest=src and swapped-register shapes, got {}",
        cases.len()
    );
    for (instr, bytes) in &cases {
        assert!(
            remaining_crypto_oracle(instr, &HostState::blank()).is_some(),
            "shape {:?} {:02x?} must be an expanded remaining-crypto encoding",
            instr.code(),
            bytes
        );
        run_case(instr, bytes, &mut mismatches, &mut stats);
    }
    eprintln!(
        "remaining-crypto operand-shapes: encodings={} candidates={} compared={} mismatches={}",
        cases.len(),
        stats.candidates,
        stats.compared,
        stats.mismatches
    );
    if !mismatches.is_empty() {
        for item in mismatches.iter().take(16) {
            eprintln!(
                "MISMATCH {} {:02x?} {}",
                item.mnemonic, item.bytes, item.detail
            );
        }
        panic!(
            "{} remaining-crypto operand-shape mismatches; compared {} executions",
            mismatches.len(),
            stats.compared
        );
    }
    assert!(
        stats.compared >= 40,
        "expected aliased and distinct operand shapes to interpret, got {}",
        stats.compared
    );
}

/// The x87/SSE state images through their default exact routes: FNSTENV,
/// FLDENV, FNSAVE, FRSTOR (14/28 and 94/108 bytes), FXSAVE/FXSAVE64 and
/// FXRSTOR/FXRSTOR64 at `[RSI]`, with the implementation choices bound to
/// `INTEL_CORE_POLICY`. The written image (memory window) and the restored
/// x87/MXCSR/XMM state must match the CPU exactly. (FSTENV/FSAVE decode as
/// WAIT plus the non-waiting form and are not single instructions here.)
#[test]
fn x87_state_images_match_the_host_cpu() {
    const IMAGES: [Mnemonic; 8] = [
        Mnemonic::Fnstenv,
        Mnemonic::Fldenv,
        Mnemonic::Fnsave,
        Mnemonic::Frstor,
        Mnemonic::Fxsave,
        Mnemonic::Fxsave64,
        Mnemonic::Fxrstor,
        Mnemonic::Fxrstor64,
    ];
    let mut stats = Stats::default();
    let mut mismatches = Vec::new();
    let mut compared = std::collections::BTreeMap::new();
    for (instr, bytes) in catalog_memory_cases() {
        if !IMAGES.contains(&instr.mnemonic()) {
            continue;
        }
        let before = stats.compared;
        run_case(&instr, &bytes, &mut mismatches, &mut stats);
        *compared
            .entry(format!("{:?}", instr.mnemonic()))
            .or_insert(0u64) += stats.compared - before;
    }
    eprintln!(
        "x87 image sweep: compared={compared:?} skipped_archsem={} skipped_host={} mismatches={}",
        stats.skipped_archsem, stats.skipped_host, stats.mismatches
    );
    for item in mismatches.iter().take(16) {
        eprintln!(
            "MISMATCH {} {:02x?} {}",
            item.mnemonic, item.bytes, item.detail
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

// ---------------------------------------------------------------------------
// GS-relative FXSAVE/FXRSTOR: the 16-byte alignment check and the image
// location follow the linear address (GS base + offset).

const GS_FX_ARENA_LEN: usize = 0x2000;
/// The arena offset of every aligned linear image in the GS cases.
const GS_FX_IMAGE_AT: usize = 0x400;
/// `ARCH_SET_GS` (`asm/prctl.h`).
const GS_FX_ARCH_SET_GS: libc::c_int = 0x1001;

#[repr(C, align(4096))]
struct GsFxArena([u8; GS_FX_ARENA_LEN]);

/// `gs: fxsave/fxsave64/fxrstor/fxrstor64 [rsi]`.
const GS_FX_FORMS: [&[u8]; 4] = [
    &[0x65, 0x0F, 0xAE, 0x06],
    &[0x65, 0x48, 0x0F, 0xAE, 0x06],
    &[0x65, 0x0F, 0xAE, 0x0E],
    &[0x65, 0x48, 0x0F, 0xAE, 0x0E],
];

/// The trap number of the last fault the GS-case handler skipped (-1: none).
static GS_FX_TRAP: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);
/// The instruction under test, little-endian packed, and its length.
static GS_FX_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GS_FX_LEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// SIGSEGV/SIGBUS handler for the GS cases: records the trap number and
/// resumes after the instruction under test. A fault anywhere else aborts.
extern "C" fn gs_fx_fault(
    _signal: libc::c_int,
    _info: *mut libc::siginfo_t,
    context: *mut libc::c_void,
) {
    use std::sync::atomic::Ordering::SeqCst;
    unsafe {
        let context = context.cast::<libc::ucontext_t>();
        let gregs = &mut (*context).uc_mcontext.gregs;
        let rip = gregs[libc::REG_RIP as usize] as u64;
        let len = GS_FX_LEN.load(SeqCst);
        let expected = GS_FX_BYTES.load(SeqCst);
        for index in 0..len {
            let byte = ptr::read_volatile((rip + index) as *const u8);
            if u64::from(byte) != (expected >> (8 * index)) & 0xFF {
                libc::abort();
            }
        }
        GS_FX_TRAP.store(gregs[libc::REG_TRAPNO as usize], SeqCst);
        gregs[libc::REG_RIP as usize] += len as i64;
    }
}

/// The host x87/SSE state the GS cases run under: the current FXSAVE64 image
/// with two stack values, distinctive pointers/FOP and XMM rows.
fn gs_fx_seed_image() -> Fx {
    let mut fx = Fx([0; 512]);
    unsafe {
        core::arch::asm!("fxsave64 [{0}]", in(reg) fx.0.as_mut_ptr(), options(nostack));
    }
    fx.set(0, &0x037Fu16.to_le_bytes());
    // TOP = 6: ST(0) = 1.0 (physical 6), ST(1) = -2.5 (physical 7).
    fx.set(2, &(6u16 << 11).to_le_bytes());
    fx.0[4] = 0b1100_0000;
    fx.set(6, &0x01D9u16.to_le_bytes());
    fx.set(8, &X87_SEED_FIP.to_le_bytes());
    fx.set(16, &X87_SEED_FDP.to_le_bytes());
    fx.set(24, &MXCSR_MASKED.to_le_bytes());
    for logical in 0..8 {
        fx.set(32 + 16 * logical, &[0; 16]);
    }
    fx.set(32, &0x8000_0000_0000_0000u64.to_le_bytes());
    fx.set(40, &0x3FFFu16.to_le_bytes());
    fx.set(48, &0xA000_0000_0000_0000u64.to_le_bytes());
    fx.set(56, &0xC000u16.to_le_bytes());
    for (index, byte) in fx.0[160..416].iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(7) ^ 0x3C;
    }
    fx
}

/// The FXRSTOR image: different control, stack, pointers, MXCSR and XMM.
fn gs_fx_restore_image(seed: &Fx) -> Fx {
    let mut fx = *seed;
    fx.set(0, &0x027Fu16.to_le_bytes());
    // TOP = 3: ST(0) = 3.0 (physical 3).
    fx.set(2, &(3u16 << 11).to_le_bytes());
    fx.0[4] = 0b0000_1000;
    fx.set(6, &0x0123u16.to_le_bytes());
    fx.set(8, &0x0000_0045_6789_ABCDu64.to_le_bytes());
    fx.set(16, &0x0000_0067_89AB_CDE0u64.to_le_bytes());
    fx.set(24, &(MXCSR_MASKED | 0x2000).to_le_bytes());
    for logical in 0..8 {
        fx.set(32 + 16 * logical, &[0; 16]);
    }
    fx.set(32, &0xC000_0000_0000_0000u64.to_le_bytes());
    fx.set(40, &0x4000u16.to_le_bytes());
    for (index, byte) in fx.0[160..416].iter_mut().enumerate() {
        *byte = (index as u8).wrapping_mul(13) ^ 0xA5;
    }
    fx
}

/// Run `bytes` (`gs: ... [rsi]`) on the host under `seed` with the given GS
/// base and RSI: the trap number of a fault, and the x87/SSE state after.
fn gs_fx_host(
    bytes: &[u8],
    gs_base: u64,
    offset: u64,
    seed: &Fx,
    arena: &mut GsFxArena,
) -> (Option<i64>, Fx) {
    use std::sync::atomic::Ordering::SeqCst;
    let mut packed = 0u64;
    for (index, &byte) in bytes.iter().enumerate() {
        packed |= u64::from(byte) << (8 * index);
    }
    GS_FX_BYTES.store(packed, SeqCst);
    GS_FX_LEN.store(bytes.len() as u64, SeqCst);
    GS_FX_TRAP.store(-1, SeqCst);
    let mut save = Fx([0; 512]);
    let mut after = Fx([0; 512]);
    let arena_ptr = arena.0.as_mut_ptr();
    let mut previous: [libc::sigaction; 2] = unsafe { MaybeUninit::zeroed().assume_init() };
    unsafe {
        let mut action: libc::sigaction = MaybeUninit::zeroed().assume_init();
        action.sa_sigaction = gs_fx_fault as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut action.sa_mask);
        for (signal, old) in [libc::SIGSEGV, libc::SIGBUS]
            .into_iter()
            .zip(previous.iter_mut())
        {
            assert_eq!(libc::sigaction(signal, &action, old), 0);
        }
        assert_eq!(
            libc::syscall(libc::SYS_arch_prctl, GS_FX_ARCH_SET_GS, gs_base),
            0,
            "arch_prctl(ARCH_SET_GS)"
        );
        macro_rules! run {
            ($insn:literal) => {
                core::arch::asm!(
                    "fxsave64 [{save}]",
                    "fxrstor64 [{seed}]",
                    $insn,
                    "fxsave64 [{after}]",
                    "fxrstor64 [{save}]",
                    save = in(reg) save.0.as_mut_ptr(),
                    seed = in(reg) seed.0.as_ptr(),
                    after = in(reg) after.0.as_mut_ptr(),
                    in("rsi") offset,
                    in("rdi") arena_ptr,
                    options(nostack),
                )
            };
        }
        match bytes {
            [0x65, 0x0F, 0xAE, 0x06] => run!(".byte 0x65, 0x0f, 0xae, 0x06"),
            [0x65, 0x48, 0x0F, 0xAE, 0x06] => run!(".byte 0x65, 0x48, 0x0f, 0xae, 0x06"),
            [0x65, 0x0F, 0xAE, 0x0E] => run!(".byte 0x65, 0x0f, 0xae, 0x0e"),
            [0x65, 0x48, 0x0F, 0xAE, 0x0E] => run!(".byte 0x65, 0x48, 0x0f, 0xae, 0x0e"),
            _ => unreachable!("not a GS FX form: {bytes:02x?}"),
        }
        assert_eq!(
            libc::syscall(libc::SYS_arch_prctl, GS_FX_ARCH_SET_GS, 0u64),
            0
        );
        for (signal, old) in [libc::SIGSEGV, libc::SIGBUS]
            .into_iter()
            .zip(previous.iter())
        {
            assert_eq!(libc::sigaction(signal, old, ptr::null_mut()), 0);
        }
    }
    let trap = GS_FX_TRAP.load(SeqCst);
    ((trap >= 0).then_some(trap), after)
}

/// Run `bytes` through `archsem-ref` with the GS base register, RSI, the
/// `seed` x87/SSE state and the arena: the fault name of an architectural
/// exit, and the final environment.
fn gs_fx_archsem(
    bytes: &[u8],
    gs_base: u64,
    offset: u64,
    seed: &Fx,
    mxcsr_mask: u32,
    arena_addr: u64,
    arena: &[u8],
) -> Result<(Option<&'static str>, HostFpEnv), String> {
    let bv = |value: u64, bits: u16| BitVector::from_u64(value, bits).unwrap();
    let decoded = host_profile::decoder()
        .decode(bytes, VA, &decode_context())
        .map_err(|error| format!("decode: {error}"))?;
    let instruction = decoded.instruction;
    let index = sem_index(instruction.instruction()).ok_or("no semantic index")?;
    let entry = lookup(X86_SEMANTICS, index).ok_or("semantic index out of range")?;
    let mut environment = HostFpEnv::new();
    seed_host_control_registers(&mut environment);
    environment.set_register(regmap::gpr(regmap::RSI, 64), bv(offset, 64));
    environment.set_register(regmap::system(regmap::GS_BASE, 64), bv(gs_base, 64));
    seed_fx_environment(&mut environment, seed, mxcsr_mask);
    environment
        .initialize_memory_bytes(AddrSpace::Data, &bv(arena_addr, 64), arena)
        .map_err(|error| format!("arena: {error}"))?;
    let completion = {
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let mut arch_state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).expect("long64 profile"),
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut arch_state,
            };
            architectura::x86::lift(&mut context, &instruction, entry)
        };
        emitter.finish_vm(control).completion
    };
    let fault = match completion {
        Ok(ReferenceCompletion::Control(_)) => None,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => Some(exit.kind.name),
        other => return Err(format!("completion: {other:?}")),
    };
    Ok((fault, environment))
}

/// GS-relative FXSAVE/FXSAVE64/FXRSTOR/FXRSTOR64 against the CPU. The GS
/// base (`arch_prctl(ARCH_SET_GS)`) is a 16-byte-aligned arena plus 0 or 8,
/// and RSI is chosen so that the offset and the linear address are aligned
/// independently: the 16-byte `#GP(0)` must follow the linear address, and a
/// completed instruction must write the same arena bytes (FXSAVE) or restore
/// the same x87/MXCSR/XMM state (FXRSTOR) as the CPU.
#[test]
fn gs_based_fx_images_match_the_host_cpu() {
    let _guard = DIFF_LOCK.lock().expect("host differential lock");
    let mut arena = Box::new(GsFxArena([0; GS_FX_ARENA_LEN]));
    let arena_addr = arena.0.as_ptr() as u64;
    let seed = gs_fx_seed_image();
    let restore = gs_fx_restore_image(&seed);
    let mxcsr_mask = match u32::from_le_bytes(seed.0[28..32].try_into().unwrap()) {
        0 => 0xFFBF,
        mask => mask,
    };
    let mut mismatches = Vec::new();
    let (mut faults, mut completions) = (0, 0);
    for bytes in GS_FX_FORMS {
        let saves = bytes[bytes.len() - 1] == 0x06;
        // (GS base delta, RSI): offset aligned/linear aligned, offset
        // misaligned/linear aligned, offset aligned/linear misaligned,
        // offset misaligned/linear misaligned.
        for (delta, offset) in [(0u64, 0x400u64), (8, 0x3F8), (8, 0x400), (0, 0x408)] {
            for (index, byte) in arena.0.iter_mut().enumerate() {
                *byte = (index as u8).wrapping_mul(37) ^ 0x5A;
            }
            arena.0[GS_FX_IMAGE_AT..GS_FX_IMAGE_AT + 512].copy_from_slice(&restore.0);
            let start = arena.0.to_vec();
            let gs_base = arena_addr + delta;
            let (trap, after) = gs_fx_host(bytes, gs_base, offset, &seed, &mut arena);
            let case = format!("{bytes:02x?} gs_base=arena+{delta} rsi={offset:#x}");
            let (fault, mut environment) = match gs_fx_archsem(
                bytes, gs_base, offset, &seed, mxcsr_mask, arena_addr, &start,
            ) {
                Ok(result) => result,
                Err(error) => {
                    mismatches.push(format!("{case}: archsem {error}"));
                    continue;
                }
            };
            let linear_aligned = (gs_base + offset).is_multiple_of(16);
            match (trap, fault) {
                (Some(13), Some("#GP")) => {
                    faults += 1;
                    if linear_aligned {
                        mismatches.push(format!("{case}: both fault on an aligned linear address"));
                    }
                    continue;
                }
                (None, None) => completions += 1,
                (trap, fault) => {
                    mismatches.push(format!(
                        "{case}: host trap {trap:?}, archsem fault {fault:?}"
                    ));
                    continue;
                }
            }
            if saves {
                for (index, &host) in arena.0.iter().enumerate() {
                    let address = BitVector::from_u64(arena_addr + index as u64, 64).unwrap();
                    let asem = environment.memory_byte(AddrSpace::Data, &address);
                    if asem != Some(host) {
                        mismatches.push(format!(
                            "{case}: arena byte {index:#x}: host {host:#04x}, archsem {asem:?}"
                        ));
                    }
                }
            } else {
                let mut asem = seed;
                read_x87(&mut environment, &mut asem);
                asem.project_error_pointers(host_profile::FX.zero_idle_pointers);
                let mxcsr = environment
                    .read_register(RegisterDesc::new(
                        RegisterId::system(regmap::MXCSR, regmap::ARCH),
                        32,
                    ))
                    .map_err(|error| error.to_string());
                match mxcsr {
                    Ok(value) => asem.set(24, &(value.low_u64() as u32).to_le_bytes()),
                    Err(error) => mismatches.push(format!("{case}: MXCSR {error}")),
                }
                for vec in 0..16u32 {
                    let register =
                        RegisterDesc::physical(regmap::VEC_BASE + vec, regmap::ARCH, 128);
                    match environment.read_register(register) {
                        Ok(value) => {
                            let limbs = value.limbs();
                            let at = 160 + 16 * vec as usize;
                            asem.set(at, &limbs[0].to_le_bytes());
                            asem.set(at + 8, &limbs.get(1).copied().unwrap_or(0).to_le_bytes());
                        }
                        Err(error) => mismatches.push(format!("{case}: XMM{vec} {error}")),
                    }
                }
                let mut fields: Vec<(&str, std::ops::Range<usize>)> = vec![
                    ("FCW", 0..2),
                    ("FSW", 2..4),
                    ("FTW", 4..5),
                    ("FOP", 6..8),
                    ("FIP", 8..16),
                    ("FDP", 16..24),
                    ("MXCSR", 24..28),
                    ("XMM", 160..416),
                ];
                fields.extend((0..8).map(|i| ("ST", 32 + 16 * i..42 + 16 * i)));
                for (name, range) in fields {
                    if after.0[range.clone()] != asem.0[range.clone()] {
                        mismatches.push(format!(
                            "{case}: {name} {range:?}: host {:02x?}, archsem {:02x?}",
                            &after.0[range.clone()],
                            &asem.0[range.clone()]
                        ));
                    }
                }
            }
        }
    }
    eprintln!(
        "GS FX images: faults={faults} completions={completions} mismatches={}",
        mismatches.len()
    );
    for item in mismatches.iter().take(16) {
        eprintln!("MISMATCH {item}");
    }
    assert!(
        mismatches.is_empty(),
        "{} GS FX mismatches",
        mismatches.len()
    );
    assert_eq!((faults, completions), (8, 8));
}

// ---------------------------------------------------------------------------
// REPE/REPNE CMPS/SCAS page faults after completed iterations.

const REP_PF_PAGE: u64 = 0x1000;

/// `[guard][data A][guard][data B][guard]`: two writable pages, each between
/// inaccessible ones. Returns the addresses of A and B.
fn rep_pf_pages() -> (u64, u64) {
    static PAGES: LazyLock<usize> = LazyLock::new(|| {
        let page = REP_PF_PAGE as usize;
        let base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                5 * page,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert!(base != libc::MAP_FAILED, "guarded page mapping failed");
        for index in [1usize, 3] {
            let rc = unsafe {
                libc::mprotect(
                    base.cast::<u8>().add(index * page).cast(),
                    page,
                    libc::PROT_READ | libc::PROT_WRITE,
                )
            };
            assert_eq!(rc, 0, "guarded page mprotect failed");
        }
        base as usize
    });
    let base = *PAGES as u64;
    (base + REP_PF_PAGE, base + 3 * REP_PF_PAGE)
}

/// Data page contents: byte `i` is a function of `i & 0xFF` only, so offsets
/// with equal low bytes compare equal across and within the pages.
fn rep_pf_page_bytes() -> Vec<u8> {
    (0..REP_PF_PAGE as usize)
        .map(|index| ((index & 0xFF) as u8).wrapping_mul(7).wrapping_add(3))
        .collect()
}

/// Trap number and fault address of the last fault the REP-fault handler
/// skipped (-1: none), and the instruction under test.
static REP_PF_TRAP: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);
static REP_PF_ADDR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REP_PF_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REP_PF_LEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Page-fault error code of that fault (bit 1: a write access).
static REP_PF_ERR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// SIGSEGV/SIGBUS handler for the REP-fault cases: records the trap number and
/// faulting address and resumes after the instruction under test with the
/// fault-time registers and flags. A fault anywhere else aborts.
extern "C" fn rep_pf_fault(
    _signal: libc::c_int,
    info: *mut libc::siginfo_t,
    context: *mut libc::c_void,
) {
    use std::sync::atomic::Ordering::SeqCst;
    unsafe {
        let context = context.cast::<libc::ucontext_t>();
        let gregs = &mut (*context).uc_mcontext.gregs;
        let rip = gregs[libc::REG_RIP as usize] as u64;
        let len = REP_PF_LEN.load(SeqCst);
        let expected = REP_PF_BYTES.load(SeqCst);
        for index in 0..len {
            let byte = ptr::read_volatile((rip + index) as *const u8);
            if u64::from(byte) != (expected >> (8 * index)) & 0xFF {
                libc::abort();
            }
        }
        REP_PF_TRAP.store(gregs[libc::REG_TRAPNO as usize], SeqCst);
        REP_PF_ERR.store(gregs[libc::REG_ERR as usize] as u64, SeqCst);
        REP_PF_ADDR.store((*info).si_addr() as u64, SeqCst);
        gregs[libc::REG_RIP as usize] += len as i64;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RepPfRegs {
    rcx: u64,
    rsi: u64,
    rdi: u64,
    rflags: u64,
}

/// Run `bytes` on the host from `start`: the (trap number, fault address) of
/// a fault, and RCX/RSI/RDI/RFLAGS where execution stopped.
fn rep_pf_host(bytes: &[u8], rax: u64, start: RepPfRegs) -> (Option<(i64, u64)>, RepPfRegs) {
    use std::sync::atomic::Ordering::SeqCst;
    let mut packed = 0u64;
    for (index, &byte) in bytes.iter().enumerate() {
        packed |= u64::from(byte) << (8 * index);
    }
    REP_PF_BYTES.store(packed, SeqCst);
    REP_PF_LEN.store(bytes.len() as u64, SeqCst);
    REP_PF_TRAP.store(-1, SeqCst);
    let RepPfRegs {
        mut rcx,
        mut rsi,
        mut rdi,
        mut rflags,
    } = start;
    let mut previous: [libc::sigaction; 2] = unsafe { MaybeUninit::zeroed().assume_init() };
    unsafe {
        let mut action: libc::sigaction = MaybeUninit::zeroed().assume_init();
        action.sa_sigaction = rep_pf_fault as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut action.sa_mask);
        for (signal, old) in [libc::SIGSEGV, libc::SIGBUS]
            .into_iter()
            .zip(previous.iter_mut())
        {
            assert_eq!(libc::sigaction(signal, &action, old), 0);
        }
        // The instruction runs under `start.rflags`; the caller's RFLAGS
        // (DF clear) is restored afterwards.
        macro_rules! run {
            ($insn:literal) => {
                core::arch::asm!(
                    "pushfq",
                    "push {flags}",
                    "popfq",
                    $insn,
                    "pushfq",
                    "pop {flags}",
                    "popfq",
                    flags = inout(reg) rflags,
                    inout("rcx") rcx,
                    inout("rsi") rsi,
                    inout("rdi") rdi,
                    in("rax") rax,
                )
            };
        }
        match bytes {
            [0xF3, 0xA6] => run!(".byte 0xf3, 0xa6"),
            [0xF2, 0xA6] => run!(".byte 0xf2, 0xa6"),
            [0xF3, 0x48, 0xA7] => run!(".byte 0xf3, 0x48, 0xa7"),
            [0xF2, 0xAE] => run!(".byte 0xf2, 0xae"),
            [0xF2, 0xAF] => run!(".byte 0xf2, 0xaf"),
            _ => unreachable!("not a REP-fault form: {bytes:02x?}"),
        }
        for (signal, old) in [libc::SIGSEGV, libc::SIGBUS]
            .into_iter()
            .zip(previous.iter())
        {
            assert_eq!(libc::sigaction(signal, old, ptr::null_mut()), 0);
        }
    }
    let trap = REP_PF_TRAP.load(SeqCst);
    (
        (trap >= 0).then(|| (trap, REP_PF_ADDR.load(SeqCst))),
        RepPfRegs {
            rcx,
            rsi,
            rdi,
            rflags,
        },
    )
}

/// Run `bytes` through `archsem-ref` with only `pages` mapped: the linear
/// bytes of the access that raised `#PF` (if one did), and RCX/RSI/RDI/RFLAGS
/// in the architecturally visible state at the exit.
fn rep_pf_archsem(
    bytes: &[u8],
    rax: u64,
    start: RepPfRegs,
    pages: &[(u64, Vec<u8>)],
) -> Result<(Option<(u64, u64)>, RepPfRegs), String> {
    let bv = |value: u64, bits: u16| BitVector::from_u64(value, bits).unwrap();
    let decoded = host_profile::decoder()
        .decode(bytes, VA, &decode_context())
        .map_err(|error| format!("decode: {error}"))?;
    let instruction = decoded.instruction;
    let index = sem_index(instruction.instruction()).ok_or("no semantic index")?;
    let entry = lookup(X86_SEMANTICS, index).ok_or("semantic index out of range")?;
    let mut environment = HostFpEnv::new();
    seed_host_control_registers(&mut environment);
    for (cid, value) in [
        (regmap::RAX, rax),
        (regmap::RCX, start.rcx),
        (regmap::RSI, start.rsi),
        (regmap::RDI, start.rdi),
    ] {
        environment.set_register(regmap::gpr(cid, 64), bv(value, 64));
    }
    for (cid, mask) in [
        (regmap::CF, RFLAGS_CF),
        (regmap::PF, RFLAGS_PF),
        (regmap::AF, RFLAGS_AF),
        (regmap::ZF, RFLAGS_ZF),
        (regmap::SF, RFLAGS_SF),
        (regmap::OF, RFLAGS_OF),
        (regmap::DF, RFLAGS_DF),
    ] {
        environment.set_register(
            regmap::flag(cid),
            bv(u64::from(start.rflags & mask != 0), 1),
        );
    }
    for (base, contents) in pages {
        environment
            .initialize_memory_bytes(AddrSpace::Data, &bv(*base, 64), contents)
            .map_err(|error| format!("page: {error}"))?;
        environment
            .mapped
            .push(*base..*base + contents.len() as u64);
    }
    let execution = {
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let mut arch_state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).expect("long64 profile"),
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut arch_state,
            };
            architectura::x86::lift(&mut context, &instruction, entry)
        };
        let control = expand_static_repeats(
            control,
            &mut emitter,
            &mut arch_state,
            &instruction,
            instruction.address(),
            instruction.next_address(),
        );
        emitter.finish_vm(control)
    };
    let delta = match &execution.completion {
        Ok(ReferenceCompletion::Control(_)) => &execution.outcome.state_delta,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
            if exit.kind.name != "#PF" {
                return Err(format!("unexpected fault {}", exit.kind.name));
            }
            match &execution.visible_state {
                architectura::reference::ArchitecturallyVisibleState::Exact(delta)
                | architectura::reference::ArchitecturallyVisibleState::CanonicalPrefix(delta)
                | architectura::reference::ArchitecturallyVisibleState::Unsupported {
                    boundary: architectura::reference::ReferenceVisibilityBoundary::RestartableRollbackRequired,
                    known_visible_prefix: delta,
                } => delta,
                other => return Err(format!("visible state: {other:?}")),
            }
        }
        other => return Err(format!("completion: {other:?}")),
    };
    let mut state = HostState::blank();
    state.gpr[regmap::RCX as usize] = start.rcx;
    state.gpr[regmap::RSI as usize] = start.rsi;
    state.gpr[regmap::RDI as usize] = start.rdi;
    state.rflags = start.rflags;
    for register in &delta.registers {
        apply_register_delta(&mut state, register, instruction.instruction().encoding());
    }
    Ok((
        environment.page_fault,
        RepPfRegs {
            rcx: state.gpr[regmap::RCX as usize],
            rsi: state.gpr[regmap::RSI as usize],
            rdi: state.gpr[regmap::RDI as usize],
            rflags: state.rflags,
        },
    ))
}

/// Compare the flags, count, pointers and fault address when iteration
/// three faults. Simultaneous operand faults also check the host's CMPS order.
#[test]
fn rep_compare_page_faults_after_completed_iterations_match_the_host_cpu() {
    let _guard = DIFF_LOCK.lock().expect("host differential lock");
    let (a, b) = rep_pf_pages();
    let contents = rep_pf_page_bytes();
    for base in [a, b] {
        unsafe {
            ptr::copy_nonoverlapping(contents.as_ptr(), base as *mut u8, contents.len());
        }
    }
    let pages = [(a, contents.clone()), (b, contents)];
    // Status flags opposite to an equal compare's.
    let flags = RFLAGS_ONE | RFLAGS_CF | RFLAGS_AF | RFLAGS_SF | RFLAGS_OF;
    let up = |rsi: u64, rdi: u64| RepPfRegs {
        rcx: 5,
        rsi,
        rdi,
        rflags: flags,
    };
    let down = |rsi: u64, rdi: u64| RepPfRegs {
        rcx: 5,
        rsi,
        rdi,
        rflags: flags | RFLAGS_DF,
    };
    let cases: [(&str, &[u8], u64, RepPfRegs); 9] = [
        (
            "repe cmpsb, DS:[rsi] faults",
            &[0xF3, 0xA6],
            0,
            up(a + 0xFFE, b + 0x0FE),
        ),
        (
            "repe cmpsb, ES:[rdi] faults",
            &[0xF3, 0xA6],
            0,
            up(a + 0x0FE, b + 0xFFE),
        ),
        (
            "repe cmpsb, both operands fault",
            &[0xF3, 0xA6],
            0,
            up(a + 0xFFE, b + 0xFFE),
        ),
        (
            "repne cmpsb, DS:[rsi] faults",
            &[0xF2, 0xA6],
            0,
            up(a + 0xFFE, b + 0x0FD),
        ),
        (
            "repe cmpsq, DS:[rsi] faults",
            &[0xF3, 0x48, 0xA7],
            0,
            up(a + 0xFF0, b + 0x0F0),
        ),
        (
            "repne scasb, ES:[rdi] faults",
            &[0xF2, 0xAE],
            0,
            up(0, b + 0xFFE),
        ),
        (
            "repe cmpsb DF=1, DS:[rsi] faults",
            &[0xF3, 0xA6],
            0,
            down(a + 1, b + 0x101),
        ),
        (
            "repe cmpsb DF=1, both operands fault",
            &[0xF3, 0xA6],
            0,
            down(a + 1, b + 1),
        ),
        (
            "repne scasd DF=1, ES:[rdi] faults",
            &[0xF2, 0xAF],
            0,
            down(0, b + 4),
        ),
    ];
    let mut mismatches = Vec::new();
    for (name, bytes, rax, start) in cases {
        let (host_fault, host) = rep_pf_host(bytes, rax, start);
        let Some((14, host_address)) = host_fault else {
            mismatches.push(format!("{name}: host did not page-fault ({host_fault:?})"));
            continue;
        };
        let expected_flags = if host_profile::CMPS.progress_flags {
            let (fault, prefix) = rep_pf_host(bytes, rax, RepPfRegs { rcx: 2, ..start });
            assert!(fault.is_none());
            prefix.rflags
        } else {
            start.rflags
        };
        if host.rcx != start.rcx - 2 || host.rflags & STATUS_MASK != expected_flags & STATUS_MASK {
            mismatches.push(format!(
                "{name}: host scenario differs: {host:x?} from {start:x?}"
            ));
        }
        match rep_pf_archsem(bytes, rax, start, &pages) {
            Ok((Some((lo, hi)), asem)) => {
                if !(lo..hi).contains(&host_address) {
                    mismatches.push(format!(
                        "{name}: host faulted at {host_address:#x}, archsem on [{lo:#x}, {hi:#x})"
                    ));
                }
                let mask = |regs: RepPfRegs| RepPfRegs {
                    rflags: regs.rflags & STATUS_MASK,
                    ..regs
                };
                if mask(asem) != mask(host) {
                    mismatches.push(format!(
                        "{name}: visible state at #PF: host {:x?}, archsem {:x?}",
                        mask(host),
                        mask(asem)
                    ));
                }
            }
            Ok((None, asem)) => {
                mismatches.push(format!("{name}: archsem completed: {asem:x?}"));
            }
            Err(error) => mismatches.push(format!("{name}: archsem {error}")),
        }
    }
    for item in &mismatches {
        eprintln!("MISMATCH {item}");
    }
    assert!(
        mismatches.is_empty(),
        "{} REP compare page-fault mismatches",
        mismatches.len()
    );
}

/// Seed the x87/SSE state of `environment` from the FXSAVE image `seed`
/// (FIP/FDP at 32 bits, as the non-REX image routes read them).
fn seed_fx_environment(environment: &mut HostFpEnv, seed: &Fx, mxcsr_mask: u32) {
    let bv = |value: u64, bits: u16| BitVector::from_u64(value, bits).unwrap();
    seed_x87(environment, seed);
    environment.set_register(
        RegisterDesc::new(RegisterId::system(regmap::MXCSR, regmap::ARCH), 32),
        bv(
            u64::from(u32::from_le_bytes(seed.0[24..28].try_into().unwrap())),
            32,
        ),
    );
    for vec in 0..16usize {
        let row = &seed.0[160 + 16 * vec..176 + 16 * vec];
        let low = u64::from_le_bytes(row[..8].try_into().unwrap());
        let high = u64::from_le_bytes(row[8..].try_into().unwrap());
        environment.set_register(
            RegisterDesc::physical(regmap::VEC_BASE + vec as u32, regmap::ARCH, 256),
            BitVector::from_limbs(256, &[low, high, 0, 0]).unwrap(),
        );
    }
    environment.set_register(
        regmap::system(regmap::MXCSR_MASK, 32),
        bv(u64::from(mxcsr_mask), 32),
    );
    environment.set_register(regmap::system(regmap::FPU_RESTORE_SSE, 1), bv(1, 1));
    environment.set_register(
        regmap::system(regmap::FPU_IP, 32),
        bv(seed.u64_at(8) & 0xFFFF_FFFF, 32),
    );
    environment.set_register(
        regmap::system(regmap::FPU_DP, 32),
        bv(seed.u64_at(16) & 0xFFFF_FFFF, 32),
    );
}

// ---------------------------------------------------------------------------
// Write-permission probes against a read-only page.

/// `[read-only][writable][read-only]` pages; returns the writable page.
fn write_probe_pages() -> u64 {
    static PAGES: LazyLock<usize> = LazyLock::new(|| {
        let page = 0x1000usize;
        let base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                3 * page,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert!(base != libc::MAP_FAILED, "write-probe page mapping failed");
        let rc = unsafe {
            libc::mprotect(
                base.cast::<u8>().add(page).cast(),
                page,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        assert_eq!(rc, 0, "write-probe page mprotect failed");
        base as usize
    });
    *PAGES as u64 + 0x1000
}

/// Run `bytes` on the host with RDI = `rdi` and RSP/RBP = `stack` (when
/// given), under the x87/SSE state `seed`: the (trap number, error code,
/// fault address) of a fault. The fault is taken on an alternate signal
/// stack, since the guest stack may sit next to the read-only page.
fn write_probe_host(
    bytes: &[u8],
    rdi: u64,
    stack: Option<u64>,
    seed: &Fx,
) -> Option<(i64, u64, u64)> {
    use std::sync::atomic::Ordering::SeqCst;
    let mut packed = 0u64;
    for (index, &byte) in bytes.iter().enumerate() {
        packed |= u64::from(byte) << (8 * index);
    }
    REP_PF_BYTES.store(packed, SeqCst);
    REP_PF_LEN.store(bytes.len() as u64, SeqCst);
    REP_PF_TRAP.store(-1, SeqCst);
    let mut save = Fx([0; 512]);
    let mut alternate = vec![0u8; 1 << 16];
    let mut previous: [libc::sigaction; 2] = unsafe { MaybeUninit::zeroed().assume_init() };
    let mut previous_stack: libc::stack_t = unsafe { MaybeUninit::zeroed().assume_init() };
    unsafe {
        let stack_spec = libc::stack_t {
            ss_sp: alternate.as_mut_ptr().cast(),
            ss_flags: 0,
            ss_size: alternate.len(),
        };
        assert_eq!(libc::sigaltstack(&stack_spec, &mut previous_stack), 0);
        let mut action: libc::sigaction = MaybeUninit::zeroed().assume_init();
        action.sa_sigaction = rep_pf_fault as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
        libc::sigemptyset(&mut action.sa_mask);
        for (signal, old) in [libc::SIGSEGV, libc::SIGBUS]
            .into_iter()
            .zip(previous.iter_mut())
        {
            assert_eq!(libc::sigaction(signal, &action, old), 0);
        }
        macro_rules! image {
            ($insn:literal) => {
                core::arch::asm!(
                    "fxsave64 [{save}]",
                    "fxrstor64 [{seed}]",
                    $insn,
                    "fxrstor64 [{save}]",
                    save = in(reg) save.0.as_mut_ptr(),
                    seed = in(reg) seed.0.as_ptr(),
                    in("rdi") rdi,
                    options(nostack),
                )
            };
        }
        macro_rules! enter {
            ($insn:literal) => {
                core::arch::asm!(
                    "mov r12, rsp",
                    "mov r13, rbp",
                    "mov rsp, {stack}",
                    "mov rbp, {stack}",
                    $insn,
                    "mov rsp, r12",
                    "mov rbp, r13",
                    stack = in(reg) stack.expect("ENTER stack"),
                    out("r12") _,
                    out("r13") _,
                )
            };
        }
        match bytes {
            [0x0F, 0xAE, 0x07] => image!(".byte 0x0f, 0xae, 0x07"),
            [0x48, 0x0F, 0xAE, 0x07] => image!(".byte 0x48, 0x0f, 0xae, 0x07"),
            [0xD9, 0x37] => image!(".byte 0xd9, 0x37"),
            [0xDD, 0x37] => image!(".byte 0xdd, 0x37"),
            [0xC8, 0x00, 0x04, 0x00] => enter!(".byte 0xc8, 0x00, 0x04, 0x00"),
            [0xC8, 0x00, 0x04, 0x01] => enter!(".byte 0xc8, 0x00, 0x04, 0x01"),
            [0x66, 0xC8, 0x00, 0x04, 0x00] => enter!(".byte 0x66, 0xc8, 0x00, 0x04, 0x00"),
            _ => unreachable!("not a write-probe form: {bytes:02x?}"),
        }
        for (signal, old) in [libc::SIGSEGV, libc::SIGBUS]
            .into_iter()
            .zip(previous.iter())
        {
            assert_eq!(libc::sigaction(signal, old, ptr::null_mut()), 0);
        }
        assert_eq!(libc::sigaltstack(&previous_stack, ptr::null_mut()), 0);
    }
    let trap = REP_PF_TRAP.load(SeqCst);
    (trap >= 0).then(|| (trap, REP_PF_ERR.load(SeqCst), REP_PF_ADDR.load(SeqCst)))
}

/// A probe's page fault (linear bytes, store-probe flag), if any.
type ProbeFault = Option<(u64, u64, bool)>;

/// Run `bytes` through `archsem-ref` with the three probe pages mapped (the
/// outer two read-only) and `contents` as their bytes: the page fault's
/// linear bytes and whether a store or write probe raised it, and the final
/// environment.
fn write_probe_archsem(
    bytes: &[u8],
    rdi: u64,
    stack: Option<u64>,
    seed: &Fx,
    mxcsr_mask: u32,
    contents: &[u8],
) -> Result<(ProbeFault, HostFpEnv), String> {
    let bv = |value: u64, bits: u16| BitVector::from_u64(value, bits).unwrap();
    let page = write_probe_pages();
    let decoded = host_profile::decoder()
        .decode(bytes, VA, &decode_context())
        .map_err(|error| format!("decode: {error}"))?;
    let instruction = decoded.instruction;
    let index = sem_index(instruction.instruction()).ok_or("no semantic index")?;
    let entry = lookup(X86_SEMANTICS, index).ok_or("semantic index out of range")?;
    let mut environment = HostFpEnv::new();
    seed_host_control_registers(&mut environment);
    environment.set_register(regmap::gpr(regmap::RDI, 64), bv(rdi, 64));
    if let Some(stack) = stack {
        environment.set_register(regmap::gpr(regmap::RSP, 64), bv(stack, 64));
        environment.set_register(regmap::gpr(regmap::RBP, 64), bv(stack, 64));
    }
    seed_fx_environment(&mut environment, seed, mxcsr_mask);
    environment
        .initialize_memory_bytes(AddrSpace::Data, &bv(page - 0x1000, 64), contents)
        .map_err(|error| format!("pages: {error}"))?;
    environment.mapped.push(page - 0x1000..page + 0x2000);
    environment.read_only.push(page - 0x1000..page);
    environment.read_only.push(page + 0x1000..page + 0x2000);
    let completion = {
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let mut arch_state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).expect("long64 profile"),
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut arch_state,
            };
            architectura::x86::lift(&mut context, &instruction, entry)
        };
        emitter.finish_vm(control).completion
    };
    let fault = match completion {
        Ok(ReferenceCompletion::Control(_)) => None,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == "#PF" => {
            let (lo, hi) = environment.page_fault.ok_or("#PF without an access")?;
            Some((lo, hi, environment.page_fault_store))
        }
        other => return Err(format!("completion: {other:?}")),
    };
    Ok((fault, environment))
}

/// Write-permission checks against a read-only page (64-bit, flat): ENTER's
/// implementation-defined probe of the final stack top (Intel, key 8850) and
/// the bytes FXSAVE/FXSAVE64 never write (464..511, and 416..463 under the
/// Intel policy) and those FNSTENV/FNSAVE fill under the reserved-fill
/// choice. The CPU raises a write `#PF` (error code bit 1) inside the
/// read-only page; archsem must raise `#PF` from a store or write probe
/// whose bytes contain the host's fault address, and for the image
/// instructions neither may have written the writable page.
#[test]
fn write_probes_of_a_read_only_page_match_the_host_cpu() {
    let _guard = DIFF_LOCK.lock().expect("host differential lock");
    let page = write_probe_pages();
    let seed = gs_fx_seed_image();
    let mxcsr_mask = match u32::from_le_bytes(seed.0[28..32].try_into().unwrap()) {
        0 => 0xFFBF,
        mask => mask,
    };
    let above = page + 0x1000;
    // (bytes, RDI, stack, image instruction)
    let cases: [(&[u8], u64, Option<u64>, bool); 9] = [
        (&[0x0F, 0xAE, 0x07], above - 464, None, true),
        (&[0x0F, 0xAE, 0x07], above - 416, None, true),
        (&[0x48, 0x0F, 0xAE, 0x07], above - 464, None, true),
        (&[0xD9, 0x37], above - 26, None, true),
        (&[0xD9, 0x37], above - 2, None, true),
        (&[0xDD, 0x37], above - 26, None, true),
        // The final stack top lies below the writable page.
        (&[0xC8, 0x00, 0x04, 0x00], 0, Some(page + 0x3E0), false),
        (&[0xC8, 0x00, 0x04, 0x01], 0, Some(page + 0x3E0), false),
        (
            &[0x66, 0xC8, 0x00, 0x04, 0x00],
            0,
            Some(page + 0x3E0),
            false,
        ),
    ];
    let mut mismatches = Vec::new();
    for (bytes, rdi, stack, image) in cases {
        let case = format!("{bytes:02x?} rdi={rdi:#x} stack={stack:x?}");
        let writable = unsafe { std::slice::from_raw_parts_mut(page as *mut u8, 0x1000) };
        for (index, byte) in writable.iter_mut().enumerate() {
            *byte = (index as u8).wrapping_mul(29) ^ 0xC3;
        }
        let before = writable.to_vec();
        let contents =
            unsafe { std::slice::from_raw_parts((page - 0x1000) as *const u8, 0x3000) }.to_vec();
        let host = write_probe_host(bytes, rdi, stack, &seed);
        let host_after = unsafe { std::slice::from_raw_parts(page as *const u8, 0x1000) }.to_vec();
        let (fault, environment) =
            match write_probe_archsem(bytes, rdi, stack, &seed, mxcsr_mask, &contents) {
                Ok(result) => result,
                Err(error) => {
                    mismatches.push(format!("{case}: archsem {error}"));
                    continue;
                }
            };
        let Some((14, error_code, address)) = host else {
            mismatches.push(format!("{case}: host did not page-fault ({host:?})"));
            continue;
        };
        let read_only =
            (page - 0x1000..page).contains(&address) || (above..above + 0x1000).contains(&address);
        if error_code & 2 == 0 || !read_only {
            mismatches.push(format!(
                "{case}: host fault is not a write to the read-only page: err={error_code:#x} addr={address:#x}"
            ));
        }
        match fault {
            // The order in which an image instruction checks its bytes is not
            // architectural: its faulting store or probe need only lie on the
            // read-only page the host faulted on. ENTER's probe is one byte.
            Some((lo, hi, true))
                if (lo..hi).contains(&address)
                    || (image
                        && lo & !0xFFF == address & !0xFFF
                        && (hi - 1) & !0xFFF == lo & !0xFFF) => {}
            other => mismatches.push(format!(
                "{case}: host write #PF at {address:#x}; archsem {other:x?}"
            )),
        }
        if image {
            if host_after != before {
                mismatches.push(format!(
                    "{case}: the host wrote the writable page before faulting"
                ));
            }
            for (index, &expected) in before.iter().enumerate() {
                let address = BitVector::from_u64(page + index as u64, 64).unwrap();
                if environment.memory_byte(AddrSpace::Data, &address) != Some(expected) {
                    mismatches.push(format!(
                        "{case}: archsem wrote byte {index:#x} before faulting"
                    ));
                    break;
                }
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
}
