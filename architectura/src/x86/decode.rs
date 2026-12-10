//! iced-x86 decoder adapter (feature `iced`). Bridges real x86 bytes to the
//! neutral [`InsnView`]/[`DecodedInsn`] surface so the shared handlers lift
//! actual machine code. The mnemonic → [`SemIndex`] map (built from
//! [`X86_SEMANTICS`]) collapses the `SETcc`/`CMOVcc`
//! condition families onto their single table entries; the per-condition
//! predicate is read from iced.
//!
//! This is the reference path — correct, not maximally fast: it looks up the
//! table by the uppercased mnemonic name once per instruction. A production
//! build would generate a dense `[SemIndex; Mnemonic::COUNT]` array at build time
//! (the design's `build.rs` step).

use std::collections::HashMap;
use std::sync::OnceLock;

use architectura_core::decoder::{DecodeContext, DecodeOutcome, NoDecodeState};
use architectura_core::{AddrSpace, ArchitectureProfileId, Segment};
use architectura_core::{
    CompareExchangeFailureOrdering, Cond, DecodeFeature, DecodedImmediate, DecodedImmediateError,
    DecodedInsn, Decoder, DecoderFailure, DecoderFailureKind, FlowClass, InsnView, MemoryOrdering,
    MemoryView, OperandView, RegisterDesc, RegisterId, RegisterWritePolicy, SemIndex, WriteMask,
    Writeback,
};
use iced_x86::{
    Code, ConditionCode, CpuidFeature, Decoder as IcedDecoder, DecoderError, DecoderOptions,
    EncodingKind, FlowControl, Instruction, InstructionInfoFactory, InstructionInfoOptions,
    MemorySize, Mnemonic, OpAccess, OpCodeOperandKind, OpKind, Register,
};

use crate::x86::manifest::{
    X86_FEATURE_ADX, X86_FEATURE_APX_F, X86_FEATURE_BMI1, X86_FEATURE_BMI2, X86_FEATURE_ENQCMD,
    X86_FEATURE_INVPCID, X86_FEATURE_LZCNT, X86_FEATURE_MOVBE, X86_FEATURE_MOVDIR64B,
    X86_FEATURE_MOVDIRI, X86_FEATURE_POPCNT, X86_FEATURE_RAO_INT, X86_FEATURE_VMX, X86_MANIFEST,
    X86_PROFILE_AVX, X86_PROFILE_AVX512, X86_PROFILE_BASELINE, X86_PROFILE_CRYPTO,
    X86_PROFILE_LEGACY_BASE, X86_PROFILE_LEGACY_MMX, X86_PROFILE_MVEX, X86_PROFILE_OTHER_EXTENSION,
    X86_PROFILE_SSE, X86_PROFILE_X87,
};
use crate::x86::regmap;
use crate::x86::table::X86_SEMANTICS;

mod apx_alu;
mod apx_amx;
mod apx_bmi;
mod apx_cmpccxadd;
mod apx_conditional;
mod apx_kmov;
mod apx_memory;
mod evex_egpr;
mod msr;
mod rex2;
use apx_alu::{AluForm, AluInsn};
use apx_amx::{AmxForm, AmxInsn};
use apx_bmi::{BmiForm, BmiInsn};
use apx_cmpccxadd::{CmpccxaddForm, CmpccxaddInsn};
use apx_conditional::{ConditionalForm, ConditionalInsn};
use apx_kmov::{KmovForm, KmovInsn};
use apx_memory::{MemoryForm, MemoryInsn};
use msr::{MsrForm, MsrInsn};

/// A decoded iced-x86 instruction, viewed through the neutral surface, with
/// its raw bytes when it was decoded from a byte slice.
pub struct IcedInsn(
    Instruction,
    Option<architectura_core::InsnEncoding>,
    /// iced-x86 decoder options governing the target's operand behavior.
    u32,
    /// MPX rejects this legacy reserved-NOP encoding only when enabled.
    bool,
    /// Supplemental encodings have no iced Code.
    Option<ApxInsn>,
    /// REX2 reuses the legacy iced Code and projects its extended operands.
    Option<rex2::Rex2>,
);

#[derive(Clone, Copy)]
enum ApxOpcode {
    PushPair,
    PushPairHint,
    PopPair,
    PopPairHint,
    PushHint,
    PopHint,
    Push16,
    Push64,
    Pop16,
    Pop64,
    JumpAbsolute,
    Alu(AluForm),
    Bmi(BmiForm),
    Conditional(ConditionalForm),
    Memory(MemoryForm),
    Amx(AmxForm),
    Cmpccxadd(CmpccxaddForm),
    Kmov(KmovForm),
    Msr(MsrForm),
}

impl ApxOpcode {
    const ALL: [Self; 11] = [
        Self::PushPair,
        Self::PushPairHint,
        Self::PopPair,
        Self::PopPairHint,
        Self::PushHint,
        Self::PopHint,
        Self::Push16,
        Self::Push64,
        Self::Pop16,
        Self::Pop64,
        Self::JumpAbsolute,
    ];

    const fn mnemonic(self) -> &'static str {
        match self {
            Self::PushPair => "PUSH2",
            Self::PushPairHint => "PUSH2P",
            Self::PopPair => "POP2",
            Self::PopPairHint => "POP2P",
            Self::PushHint => "PUSHP",
            Self::PopHint => "POPP",
            Self::Push16 | Self::Push64 => "PUSH",
            Self::Pop16 | Self::Pop64 => "POP",
            Self::JumpAbsolute => "JMPABS",
            Self::Alu(form) => form.mnemonic(),
            Self::Bmi(form) => form.mnemonic(),
            Self::Conditional(form) => form.mnemonic(),
            Self::Memory(form) => form.mnemonic(),
            Self::Amx(form) => form.mnemonic(),
            Self::Cmpccxadd(form) => form.mnemonic(),
            Self::Kmov(form) => form.mnemonic(),
            Self::Msr(form) => form.mnemonic(),
        }
    }

    const fn semantic_row(self) -> &'static str {
        match self {
            Self::Push16 | Self::Push64 => "PUSH_REX2",
            Self::Pop16 | Self::Pop64 => "POP_REX2",
            Self::Alu(form) => form.semantic_row(),
            Self::Bmi(form) => form.semantic_row(),
            Self::Conditional(form) => form.semantic_row(),
            Self::Memory(form) => form.semantic_row(),
            Self::Amx(form) => form.semantic_row(),
            Self::Cmpccxadd(form) => form.semantic_row(),
            Self::Kmov(form) => form.semantic_row(),
            Self::Msr(form) => form.semantic_row(),
            _ => self.mnemonic(),
        }
    }

    fn decoder_name(self) -> String {
        match self {
            Self::Push16 | Self::Push64 | Self::Pop16 | Self::Pop64 => {
                format!("APX_{}_R{}", self.mnemonic(), self.width())
            }
            Self::Alu(form) => form.decoder_name(),
            Self::Bmi(form) => form.decoder_name(),
            Self::Conditional(form) => form.decoder_name(),
            Self::Memory(form) => form.decoder_name(),
            Self::Amx(form) => form.decoder_name(),
            Self::Cmpccxadd(form) => form.decoder_name(),
            Self::Kmov(form) => form.decoder_name(),
            Self::Msr(form) => form.decoder_name(),
            _ => format!("APX_{}", self.mnemonic()),
        }
    }

    const fn is_pop(self) -> bool {
        matches!(
            self,
            Self::PopPair | Self::PopPairHint | Self::PopHint | Self::Pop16 | Self::Pop64
        )
    }

    const fn operand_count(self) -> usize {
        match self {
            Self::PushPair | Self::PushPairHint | Self::PopPair | Self::PopPairHint => 2,
            Self::Alu(form) => form.operand_count(),
            Self::Bmi(form) => form.operand_count(),
            Self::Conditional(form) => form.operand_count(),
            Self::Amx(form) => form.operand_count(),
            Self::Cmpccxadd(_) => 3,
            Self::Kmov(_) | Self::Memory(_) | Self::Msr(_) => 2,
            _ => 1,
        }
    }

    const fn width(self) -> u16 {
        match self {
            Self::Push16 | Self::Pop16 => 16,
            Self::Alu(form) => form.width(),
            Self::Bmi(form) => form.width(),
            Self::Conditional(form) => form.width(),
            Self::Memory(form) => form.width(),
            Self::Amx(form) => form.width(),
            Self::Cmpccxadd(form) => form.width(),
            Self::Kmov(form) => form.width(),
            _ => 64,
        }
    }

    const fn flow(self) -> FlowClass {
        match self {
            Self::JumpAbsolute => FlowClass::UnconditionalBranch,
            _ => FlowClass::Sequential,
        }
    }
}

#[derive(Clone, Copy)]
enum ApxInsn {
    Stack {
        opcode: ApxOpcode,
        registers: [u8; 2],
    },
    JumpAbsolute(u64),
    Alu(AluInsn),
    Bmi(BmiInsn),
    Conditional(ConditionalInsn),
    Memory(MemoryInsn),
    Amx(AmxInsn),
    Cmpccxadd(CmpccxaddInsn),
    Kmov(KmovInsn),
    Msr(MsrInsn),
}

impl ApxInsn {
    const fn opcode(self) -> ApxOpcode {
        match self {
            Self::Stack { opcode, .. } => opcode,
            Self::JumpAbsolute(_) => ApxOpcode::JumpAbsolute,
            Self::Alu(insn) => ApxOpcode::Alu(insn.form()),
            Self::Bmi(insn) => ApxOpcode::Bmi(insn.form()),
            Self::Conditional(insn) => ApxOpcode::Conditional(insn.form()),
            Self::Memory(insn) => ApxOpcode::Memory(insn.form()),
            Self::Amx(insn) => ApxOpcode::Amx(insn.form()),
            Self::Cmpccxadd(insn) => ApxOpcode::Cmpccxadd(insn.form()),
            Self::Kmov(insn) => ApxOpcode::Kmov(insn.form()),
            Self::Msr(insn) => ApxOpcode::Msr(insn.form()),
        }
    }

    fn operand(self, index: usize) -> OperandView {
        assert!(index < self.opcode().operand_count());
        match self {
            Self::Stack { opcode, registers } => {
                OperandView::Register(regmap::gpr(u32::from(registers[index]), opcode.width()))
            }
            Self::JumpAbsolute(address) => OperandView::Immediate(
                DecodedImmediate::try_from_u64(address, 64).expect("a 64-bit absolute address"),
            ),
            Self::Alu(insn) => insn.operand(index),
            Self::Bmi(insn) => insn.operand(index),
            Self::Conditional(insn) => insn.operand(index),
            Self::Memory(insn) => insn.operand(index),
            Self::Amx(insn) => insn.operand(index),
            Self::Cmpccxadd(insn) => insn.operand(index),
            Self::Kmov(insn) => insn.operand(index),
            Self::Msr(insn) => insn.operand(index),
        }
    }

    fn disassembly(self) -> String {
        match self {
            Self::JumpAbsolute(target) => format!("jmpabs {target:#x}"),
            Self::Alu(insn) => insn.disassembly(),
            Self::Bmi(insn) => insn.disassembly(),
            Self::Conditional(insn) => insn.disassembly(),
            Self::Memory(insn) => insn.disassembly(),
            Self::Amx(insn) => insn.disassembly(),
            Self::Cmpccxadd(insn) => insn.disassembly(),
            Self::Kmov(insn) => insn.disassembly(),
            Self::Msr(insn) => insn.disassembly(),
            Self::Stack { opcode, registers } => {
                let [first, second] = registers;
                let mnemonic = opcode.mnemonic().to_ascii_lowercase();
                let first = apx_gpr_name(first, opcode.width());
                if opcode.operand_count() == 2 {
                    let second = apx_gpr_name(second, opcode.width());
                    format!("{mnemonic} {first},{second}")
                } else {
                    format!("{mnemonic} {first}")
                }
            }
        }
    }
}

fn apx_gpr_name(id: u8, bits: u16) -> String {
    const LEGACY: [[&str; 8]; 4] = [
        ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil"],
        ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"],
        ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"],
        ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi"],
    ];
    let (row, suffix) = match bits {
        8 => (0, "b"),
        16 => (1, "w"),
        32 => (2, "d"),
        64 => (3, ""),
        _ => unreachable!("unsupported APX GPR width"),
    };
    LEGACY[row]
        .get(usize::from(id))
        .map_or_else(|| format!("r{id}{suffix}"), |name| (*name).to_owned())
}

impl IcedInsn {
    /// Inspect the decoder-native instruction without bypassing this adapter's
    /// checked construction boundary. Supplemental encodings retain their
    /// address, length and mode in a `Code::INVALID` sentinel. A generic REX2
    /// instruction retains its legacy iced Code, with EGPRs available through
    /// the normalized operands.
    pub const fn instruction(&self) -> &Instruction {
        &self.0
    }

    /// Architectural mnemonic for a valid encoding outside iced-x86's catalog.
    #[must_use]
    pub fn supplemental_mnemonic(&self) -> Option<&'static str> {
        self.4.map(|insn| insn.opcode().mnemonic())
    }

    /// Intel-syntax disassembly for encodings outside iced-x86's catalog.
    #[must_use]
    pub fn supplemental_disassembly(&self) -> Option<String> {
        self.4
            .map(ApxInsn::disassembly)
            .or_else(|| self.5.and_then(|rex2| rex2.disassembly(&self.0)))
    }

    /// Uppercase architectural mnemonic for either decoder path.
    #[must_use]
    pub fn mnemonic_name(&self) -> String {
        self.mnemonic_label().to_uppercase()
    }

    /// Symbolic identity published in [`decoder_catalog`].
    #[must_use]
    pub fn decoder_form_name(&self) -> String {
        if let Some(insn) = self.4 {
            insn.opcode().decoder_name()
        } else {
            format!("{:?}", self.0.code())
        }
    }

    /// Architecture-owned catalog profiles for either decoder path.
    #[must_use]
    pub fn architecture_profiles(&self) -> Vec<ArchitectureProfileId> {
        if self.4.is_some() {
            vec![X86_PROFILE_OTHER_EXTENSION]
        } else {
            architecture_profiles_for_code(self.0.code())
        }
    }

    /// Resolve the semantic row, including execution-state-dependent decoding
    /// recovered from the original instruction bytes.
    #[must_use]
    pub fn semantic_index(&self) -> Option<SemIndex> {
        if let Some(insn) = self.4 {
            index_of(insn.opcode().semantic_row())
        } else if self.3 {
            index_of("MPX_INVALID")
        } else {
            sem_index(&self.0)
        }
    }

    /// Return the native iced value. Supplemental encodings retain only their
    /// address, length and mode in this representation.
    pub fn into_instruction(self) -> Instruction {
        self.0
    }

    /// Attach the bytes this instruction was decoded from. Bytes past the
    /// instruction's length are ignored; a shorter slice attaches nothing.
    #[must_use]
    pub fn with_encoding(mut self, bytes: &[u8]) -> Self {
        self.1 = bytes
            .get(..self.0.len())
            .and_then(architectura_core::InsnEncoding::new);
        self
    }

    /// Whether this is a complete encoding the processor rejects with `#UD`
    /// (an opcode, prefix combination or operand form that does not exist in
    /// the decode mode). It carries iced's [`Code::INVALID`] and lifts through
    /// the `UD2` row's `#UD` trap; see [`sem_index`].
    pub fn is_undefined_opcode(&self) -> bool {
        self.4.is_none() && self.0.code() == Code::INVALID
    }

    /// The `#UD` instruction for the complete invalid encoding of `len` bytes
    /// at `address`. Only the decoder builds one, after it has established
    /// that the bytes form a whole instruction: a raw iced `INVALID` is
    /// otherwise indistinguishable from truncated input, which is why
    /// [`Self::checked`] still refuses it.
    fn undefined_opcode(address: u64, len: usize, bitness: u32, bytes: &[u8]) -> Self {
        Self::without_iced_code(address, len, bitness, bytes, None)
    }

    fn without_iced_code(
        address: u64,
        len: usize,
        bitness: u32,
        bytes: &[u8],
        apx: Option<ApxInsn>,
    ) -> Self {
        let mut insn = Instruction::default();
        insn.set_len(len);
        insn.set_code_size(match bitness {
            16 => iced_x86::CodeSize::Code16,
            32 => iced_x86::CodeSize::Code32,
            _ => iced_x86::CodeSize::Code64,
        });
        insn.set_ip(address);
        insn.set_next_ip(address.wrapping_add(len as u64));
        Self(insn, None, DecoderOptions::NONE, false, apx, None).with_encoding(bytes)
    }

    /// The checked construction boundary. `bytes` are the bytes the
    /// instruction was decoded from, when the caller has them.
    fn checked(
        insn: Instruction,
        bytes: Option<&[u8]>,
        decoder_options: u32,
    ) -> Result<Self, DecoderFailure> {
        if insn.is_invalid() || insn.len() == 0 {
            return Err(DecoderFailure::new(
                DecoderFailureKind::InvalidEncoding,
                insn.ip(),
                insn.len(),
            ));
        }
        for operand in 0..insn.op_count() {
            convert_operand(&insn, operand).map_err(|error| {
                DecoderFailure::new(DecoderFailureKind::AdapterFailure, insn.ip(), insn.len())
                    .with_detail(format!("iced produced an invalid immediate: {error}"))
            })?;
        }
        let checked = Self(insn, None, decoder_options, false, None, None);
        let checked = match bytes {
            Some(bytes) => checked.with_encoding(bytes),
            None => checked,
        };
        // iced drops `MVEX.SSS[1:0]` for these forms (see
        // `mvex_dropped_static_rounding`); without the bytes the static
        // rounding mode is unknowable, and guessing MXCSR would be wrong.
        if mvex_dropped_static_rounding(&checked.0)
            && checked
                .1
                .and_then(|encoding| mvex_sss(encoding.as_bytes()))
                .is_none()
        {
            return Err(DecoderFailure::new(
                DecoderFailureKind::AdapterFailure,
                checked.0.ip(),
                checked.0.len(),
            )
            .with_detail(
                "MVEX static rounding of this register form is only in the encoded bytes; decode it through IcedX86DecoderWithOptions",
            ));
        }
        Ok(checked)
    }
}

impl TryFrom<Instruction> for IcedInsn {
    type Error = DecoderFailure;

    fn try_from(insn: Instruction) -> Result<Self, Self::Error> {
        Self::checked(insn, None, DecoderOptions::NONE)
    }
}

impl InsnView for IcedInsn {
    fn operand_count(&self) -> usize {
        if let Some(insn) = self.4 {
            return insn.opcode().operand_count();
        }
        self.0.op_count() as usize
            + usize::from(has_far_pointer_immediate(&self.0))
            + register_group(self.0.code()).map_or(0, |(_, members)| members as usize - 1)
    }
    fn operand(&self, i: usize) -> OperandView {
        if let Some(insn) = self.4 {
            return insn.operand(i);
        }
        // A direct far pointer (`ptr16:16`/`ptr16:32`) is one iced operand
        // holding both halves. It is presented as the offset (operand 0, at the
        // operand size) followed by the 16-bit selector (operand 1): the
        // normalized vocabulary has no far-pointer kind, and two immediates are
        // exactly what the encoding carries.
        if i == 1 && has_far_pointer_immediate(&self.0) {
            return OperandView::Immediate(
                DecodedImmediate::try_from_u64(u64::from(self.0.far_branch_selector()), 16)
                    .expect("a far-pointer selector is a 16-bit immediate"),
            );
        }
        // The remaining members of a register group follow iced's operands
        // (see `register_group`).
        let iced_operands = self.0.op_count() as usize;
        if i >= iced_operands
            && let Some((operand, members)) = register_group(self.0.code())
        {
            let member = (i - iced_operands + 1) as u32;
            assert!(
                member < members,
                "register-group member {member} is out of range"
            );
            return OperandView::Register(map_reg(register_group_member(
                &self.0, operand, members, member,
            )));
        }
        let mut operand = convert_operand(&self.0, i as u32)
            .expect("IcedInsn construction prevalidated every normalized operand");
        if i == 1
            && self.2 & DecoderOptions::AMD != 0
            && self.0.code() == Code::Movsxd_r16_rm16
            && let OperandView::Memory(memory) = &mut operand
        {
            // AMD APM Vol. 2 §2.5.9 and Vol. 3 MOVSXD: the memory source
            // is a doubleword even when the destination is a word.
            memory.size_bits = 32;
        }
        if let Some(rex2) = self.5 {
            return rex2.project(&self.0, i as u32, operand);
        }
        operand
    }
    fn operand_width(&self) -> u16 {
        if let Some(insn) = self.4 {
            return insn.opcode().width();
        }
        if let Some(bits) = stack_operand_size(self.0.code()) {
            return bits;
        }
        // The instruction's dominant operand size is normally the destination
        // width. Iced also reports source-memory metadata for register forms
        // of mixed-width instructions (for example CVTTSS2SI r64, xmm32), so
        // consulting `memory_size()` first silently narrows their result.
        if self.0.op_count() > 0 {
            let bits = operand_bits(&self.0, 0);
            if bits == 0 && self.0.op_kind(0) == OpKind::Memory {
                // Address-only operands such as INVLPG have no data-transfer
                // size in iced. Match `convert_memory()`'s pointer-width
                // normalization so checked lifting sees a coherent nonzero
                // dominant width without inventing a memory read.
                convert_memory(&self.0).size_bits
            } else {
                bits
            }
        } else {
            let bytes = self.0.memory_size().size();
            if bytes != 0 {
                (bytes * 8) as u16
            } else {
                64
            }
        }
    }
    fn flow_control(&self) -> FlowClass {
        if let Some(insn) = self.4 {
            return insn.opcode().flow();
        }
        map_flow(self.0.flow_control())
    }
    fn byte_len(&self) -> usize {
        self.0.len()
    }
    fn address(&self) -> u64 {
        self.0.ip()
    }
    fn next_address(&self) -> u64 {
        self.0.next_ip()
    }
    fn predicate(&self) -> Option<Cond> {
        match self.4 {
            Some(ApxInsn::Conditional(insn)) => insn.form().predicate(),
            Some(ApxInsn::Cmpccxadd(insn)) => insn.form().predicate(),
            _ => map_condition(self.0.condition_code()),
        }
    }
    fn vector_shape(&self) -> Option<(u16, u16)> {
        vsib_vector_shape(&self.0)
    }
    fn rep_prefix(&self) -> Option<architectura_core::RepPrefix> {
        if self.0.has_repne_prefix() {
            Some(architectura_core::RepPrefix::RepNe)
        } else if self.0.has_rep_prefix() {
            Some(architectura_core::RepPrefix::Rep)
        } else {
            None
        }
    }
    fn has_lock_prefix(&self) -> bool {
        self.0.has_lock_prefix()
    }
    fn write_mask(&self) -> Option<WriteMask> {
        // The EVEX opmask `{k1}`..`{k7}` (`K0` means "no mask" → all lanes) and the
        // `{z}` zeroing qualifier.
        let k = self.0.op_mask();
        if k == Register::None || k == Register::K0 {
            return None;
        }
        Some(WriteMask {
            reg: map_reg(k).id,
            zeroing: self.0.zeroing_masking(),
        })
    }
    fn memory_fault_suppression(
        &self,
        operand: usize,
    ) -> Option<architectura_core::MemoryFaultSuppression> {
        crate::x86::fault_suppression::memory_fault_suppression(
            &self.0,
            u32::try_from(operand).ok()?,
        )
    }
    fn register_write_policy(&self, operand: usize) -> RegisterWritePolicy {
        let OperandView::Register(reg) = self.operand(operand) else {
            return RegisterWritePolicy::Default;
        };
        let apx_zero_upper = match self.4 {
            Some(ApxInsn::Alu(insn)) => insn.form().zero_upper(),
            Some(ApxInsn::Conditional(insn)) => insn.form().zero_upper(),
            _ => false,
        };
        if operand == 0 && apx_zero_upper {
            return RegisterWritePolicy::ZeroUpper;
        }
        if reg.id.cid < regmap::VEC_BASE || reg.id.cid >= regmap::VEC_BASE + 32 {
            return RegisterWritePolicy::Default;
        }
        match self.0.encoding() {
            iced_x86::EncodingKind::Legacy => RegisterWritePolicy::Merge,
            iced_x86::EncodingKind::VEX
            | iced_x86::EncodingKind::EVEX
            | iced_x86::EncodingKind::XOP => RegisterWritePolicy::ZeroUpper,
            _ => RegisterWritePolicy::Default,
        }
    }
    fn atomic_ordering(&self) -> MemoryOrdering {
        MemoryOrdering::SequentiallyConsistent
    }
    fn compare_exchange_failure_ordering(&self) -> CompareExchangeFailureOrdering {
        CompareExchangeFailureOrdering::SameAsEvent
    }
    fn is_broadcast(&self) -> bool {
        self.0.is_broadcast()
    }
    fn operand_vector_bits(&self, index: usize) -> Option<u16> {
        if !self.0.is_broadcast() {
            return None;
        }
        let op = u32::try_from(index).ok()?;
        if op >= self.0.op_count() || self.0.op_kind(op) != OpKind::Memory {
            return None;
        }
        match self.0.code().op_code().op_kind(op) {
            OpCodeOperandKind::xmm_or_mem => Some(128),
            OpCodeOperandKind::ymm_or_mem => Some(256),
            OpCodeOperandKind::zmm_or_mem => Some(512),
            _ => None,
        }
    }
    fn mode_addr_bits(&self) -> Option<u16> {
        // iced stamps every decoded instruction with the decoder's bitness,
        // which is configured from the decode context's mode below.
        match self.0.code_size() {
            iced_x86::CodeSize::Code16 => Some(16),
            iced_x86::CodeSize::Code32 => Some(32),
            iced_x86::CodeSize::Code64 => Some(64),
            iced_x86::CodeSize::Unknown => None,
        }
    }
    fn required_address_bits(&self) -> Option<u16> {
        if let Some(rex2) = self.5 {
            return Some(rex2.address_bits());
        }
        match self.4 {
            Some(ApxInsn::Alu(insn)) => return Some(insn.address_bits()),
            Some(ApxInsn::Bmi(insn)) => return Some(insn.address_bits()),
            Some(ApxInsn::Conditional(insn)) => return Some(insn.address_bits()),
            Some(ApxInsn::Memory(insn)) => return Some(insn.address_bits()),
            Some(ApxInsn::Amx(insn)) => return Some(insn.address_bits()),
            Some(ApxInsn::Cmpccxadd(insn)) => return Some(insn.address_bits()),
            Some(ApxInsn::Kmov(insn)) => return Some(insn.address_bits()),
            Some(_) => return Some(64),
            None => {}
        }
        // String instructions share one `Code` across address sizes; the `67`
        // prefix is visible only in which implicit SI/DI operand iced decodes.
        // That width sizes the pointer and count registers (SI/DI/CX vs
        // ESI/EDI/ECX vs RSI/RDI/RCX).
        if let Some(bits) = string_address_bits(&self.0) {
            return Some(bits);
        }
        if self.0.code() == Code::Loadall386 {
            // LOADALL386 addresses its image through ES:(E)DI. iced exposes
            // no operand for the image, so recover 67h from the encoding.
            let address_override = self
                .1
                .as_ref()
                .is_some_and(|encoding| encoding.as_bytes().contains(&0x67));
            return match (self.mode_addr_bits(), address_override) {
                (Some(16), true) => Some(32),
                (Some(32), true) => Some(16),
                (bits, _) => bits,
            };
        }
        let strided_sib = self
            .0
            .code()
            .op_code()
            .op_kinds()
            .contains(&OpCodeOperandKind::sibmem);
        if strided_sib || (self.0.is_vsib() && self.0.encoding() != EncodingKind::MVEX) {
            let base = self.0.memory_base();
            let bytes = if base == Register::None {
                // Displacement-only SIBs report 4 or 8 from iced according to
                // the address size, even though both encode a disp32.
                self.0.memory_displ_size() as usize
            } else {
                base.size()
            };
            if matches!(bytes, 4 | 8) {
                return Some((bytes * 8) as u16);
            }
        }
        match self.0.code().op_code().address_size() {
            16 | 32 | 64 => Some(self.0.code().op_code().address_size() as u16),
            _ => None,
        }
    }
    fn suppresses_all_exceptions(&self) -> bool {
        // The bare `{sae}` decorator. iced reports the `{er}` forms through
        // `rounding_control` instead, and `BuildPred::SuppressAllExceptions`
        // takes the disjunction, so this stays the literal decorator.
        self.0.suppress_all_exceptions()
    }
    fn embedded_rounding(&self) -> Option<architectura_core::ops::RoundMode> {
        // EVEX `{er}` static rounding (`{rn-sae}`/…). Pure `{sae}` leaves rounding
        // dynamic (`RoundingControl::None`) and is not reported here.
        use architectura_core::ops::RoundMode;
        use iced_x86::RoundingControl as Rc;
        if mvex_dropped_static_rounding(&self.0) {
            // Construction guaranteed the bytes parse (see `IcedInsn::checked`).
            let sss = self.1.and_then(|encoding| mvex_sss(encoding.as_bytes()))?;
            return Some(match sss & 3 {
                0 => RoundMode::Nearest,
                1 => RoundMode::Down,
                2 => RoundMode::Up,
                _ => RoundMode::Zero,
            });
        }
        match self.0.rounding_control() {
            Rc::None => None,
            Rc::RoundToNearest => Some(RoundMode::Nearest),
            Rc::RoundDown => Some(RoundMode::Down),
            Rc::RoundUp => Some(RoundMode::Up),
            Rc::RoundTowardZero => Some(RoundMode::Zero),
        }
    }
    fn memory_alignment(&self) -> Option<architectura_core::MemoryAlignmentRequirement> {
        x86_memory_alignment(&self.0, self.2)
    }
    fn memory_alignment_on_operand_use(&self) -> bool {
        // These programs check vector state before accessing an operand.
        x86_is_aligned_vector_move(&self.0)
    }
    fn memory_alignment_mask_lanes(&self) -> Option<u8> {
        let insn = &self.0;
        if self.2 & MASKED_ALIGNMENT_OPTION == 0
            || insn.encoding() != EncodingKind::EVEX
            || !x86_is_aligned_vector_move(insn)
            || matches!(insn.op_mask(), Register::None | Register::K0)
            || !insn.op_kinds().any(|kind| kind == OpKind::Memory)
        {
            return None;
        }
        u8::try_from(insn.memory_size().element_count()).ok()
    }
    fn operand_size_attribute(&self) -> Option<u16> {
        if let Some(insn) = self.4 {
            return Some(insn.opcode().width());
        }
        match self.0.code().op_code().operand_size() {
            bits @ (16 | 32 | 64) => Some(bits as u16),
            _ => None,
        }
    }
    fn implicit_address_segment(&self) -> Option<architectura_core::Segment> {
        implicit_address_segment(&self.0)
    }
    fn mvex(&self) -> Option<architectura_core::MvexDecorators> {
        (self.0.encoding() == EncodingKind::MVEX).then(|| mvex_decorators(&self.0))
    }
    fn encoding(&self) -> Option<architectura_core::InsnEncoding> {
        self.1
    }
}

/// KNC `VCVTFXPNTDQ2PS`/`VCVTFXPNTUDQ2PS` register forms with `MVEX.EH = 1`.
/// The KNC ISA (pp. 157, 177, Operation) defines `SSS[2]` as SAE and
/// `SSS[1:0]` as the static rounding mode there, but iced's MVEX metadata for
/// these two codes admits SAE only and discards `SSS[1:0]`. EH = 1 on a
/// register form is visible as the absence of any register swizzle.
fn mvex_dropped_static_rounding(insn: &Instruction) -> bool {
    matches!(
        insn.code(),
        Code::MVEX_Vcvtfxpntdq2ps_zmm_k1_zmmmt_imm8 | Code::MVEX_Vcvtfxpntudq2ps_zmm_k1_zmmmt_imm8
    ) && insn.op_count() > 1
        && insn.op_kind(1) == OpKind::Register
        && insn.mvex_reg_mem_conv() == iced_x86::MvexRegMemConv::None
}

/// `MVEX.SSS` (P2 bits 6:4) from raw bytes: legacy prefixes, then `62`, then
/// the three payload bytes P0 P1 P2 (KNC ISA §3.1, Figure 3.3).
fn mvex_sss(bytes: &[u8]) -> Option<u8> {
    let start = bytes.iter().position(|byte| {
        !matches!(
            byte,
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3
        )
    })?;
    (bytes.get(start) == Some(&0x62)).then_some(())?;
    bytes.get(start + 3).map(|p2| (p2 >> 4) & 7)
}

/// The Knights Corner MVEX decorators iced decoded for one instruction. The
/// identity selectors (`{dcba}`, memory "no conversion") and the register
/// static-rounding forms (`EH = 1`, where `SSS` is a rounding mode, which
/// [`InsnView::embedded_rounding`] reports) carry no transform.
fn mvex_decorators(insn: &Instruction) -> architectura_core::MvexDecorators {
    use architectura_core::MvexTransform as T;
    use iced_x86::MvexRegMemConv as C;
    let transform = match insn.mvex_reg_mem_conv() {
        C::None | C::RegSwizzleNone | C::MemConvNone => None,
        C::RegSwizzleCdab => Some(T::SwizzleCdab),
        C::RegSwizzleBadc => Some(T::SwizzleBadc),
        C::RegSwizzleDacb => Some(T::SwizzleDacb),
        C::RegSwizzleAaaa => Some(T::SwizzleAaaa),
        C::RegSwizzleBbbb => Some(T::SwizzleBbbb),
        C::RegSwizzleCccc => Some(T::SwizzleCccc),
        C::RegSwizzleDddd => Some(T::SwizzleDddd),
        C::MemConvBroadcast1 => Some(T::Broadcast1),
        C::MemConvBroadcast4 => Some(T::Broadcast4),
        C::MemConvFloat16 => Some(T::Float16),
        C::MemConvUint8 => Some(T::Uint8),
        C::MemConvSint8 => Some(T::Sint8),
        C::MemConvUint16 => Some(T::Uint16),
        C::MemConvSint16 => Some(T::Sint16),
        // `MvexRegMemConv` is `#[non_exhaustive]`; iced 1.21 has no other
        // selector, and an unknown future one is no transform we model.
        _ => None,
    };
    architectura_core::MvexDecorators {
        transform,
        eviction_hint: insn.is_mvex_eviction_hint(),
        suppress_all_exceptions: insn.suppress_all_exceptions(),
    }
}

/// Knights Corner memory alignment (Xeon Phi ISA reference 327364-001 §2.1.3,
/// §2.2): every MVEX memory operand must be aligned to the number of bytes it
/// actually accesses — before up-conversion/broadcast for loads, after
/// down-conversion for stores, one element for `VLOADUNPACK*`/`VPACKSTORE*` —
/// or the instruction raises `#GP(0)`. iced's MVEX memory size is exactly that
/// access size. Gathers and scatters check each active element in their
/// programs (a masked-off element cannot fault), and the prefetch/evict hints
/// never fault, so neither carries an operand-level requirement.
fn mvex_alignment(insn: &Instruction) -> Option<architectura_core::MemoryAlignmentRequirement> {
    if insn.is_vsib()
        || matches!(
            insn.mnemonic(),
            Mnemonic::Vprefetchnta
                | Mnemonic::Vprefetch0
                | Mnemonic::Vprefetch1
                | Mnemonic::Vprefetch2
                | Mnemonic::Vprefetchenta
                | Mnemonic::Vprefetche0
                | Mnemonic::Vprefetche1
                | Mnemonic::Vprefetche2
                | Mnemonic::Clevict0
                | Mnemonic::Clevict1
        )
    {
        return None;
    }
    let operand = (0..insn.op_count()).find(|&i| insn.op_kind(i) == OpKind::Memory)?;
    let bytes = u16::try_from(insn.memory_size().size()).ok()?;
    (bytes >= 2).then_some(architectura_core::MemoryAlignmentRequirement {
        operand: u8::try_from(operand).ok()?,
        bytes,
        fault: ALIGNMENT_GP,
        waiver: None,
    })
}

impl DecodedInsn for IcedInsn {
    type Mnemonic = Mnemonic;
    fn mnemonic(&self) -> Mnemonic {
        self.0.mnemonic()
    }

    fn mnemonic_label(&self) -> String {
        self.supplemental_mnemonic()
            .map_or_else(|| format!("{:?}", self.0.mnemonic()), str::to_owned)
    }
}

/// The x86 alignment `#GP(0)` (SDM vol. 1 §4.1.1; vol. 2 exception classes).
const ALIGNMENT_GP: architectura_core::FaultKind = architectura_core::FaultKind::new(
    "#GP",
    architectura_core::FaultTrigger::Alignment,
    architectura_core::FaultClass::Fault,
);

/// AMD `MXCSR.MM` (bit 17, misaligned-SSE mode). LDMXCSR/FXRSTOR admit it only
/// when the CPU's `MXCSR_MASK` does, so on Intel (where it is reserved) the bit
/// is architecturally always clear and the waiver never applies.
const MXCSR_MM_BIT: u16 = 17;

fn x86_is_aligned_vector_move(insn: &Instruction) -> bool {
    use EncodingKind::{Legacy, EVEX, VEX};
    use Mnemonic::*;

    matches!(
        (insn.encoding(), insn.mnemonic()),
        (
            Legacy,
            Movaps | Movapd | Movdqa | Movntps | Movntpd | Movntdq | Movntdqa
        ) | (
            VEX | EVEX,
            Vmovaps | Vmovapd | Vmovntps | Vmovntpd | Vmovntdq | Vmovntdqa
        ) | (VEX, Vmovdqa)
            | (EVEX, Vmovdqa32 | Vmovdqa64)
    )
}

/// The architectural natural-alignment requirement of one decoded form.
///
/// - Explicitly aligned vector moves (SDM exception type 1 / E1: `MOVAPS`,
///   `MOVAPD`, `MOVDQA`, `MOVNTPS`, `MOVNTPD`, `MOVNTDQ`, `MOVNTDQA` and their
///   VEX/EVEX forms, `VMOVDQA32/64`): the memory operand must be aligned to its
///   full width (16/32/64 bytes) regardless of masking, and `MXCSR.MM` does
///   not waive it.
/// - Every other legacy-SSE form whose `xmm/m128` slot is realized as memory
///   (exception types 2 and 4, including AES/SHA/PCLMULQDQ/GFNI and the
///   `mm, xmm/m128` conversions) needs 16-byte alignment unless AMD's
///   `MXCSR.MM` is set — except the architecturally unaligned `MOVUPS`,
///   `MOVUPD`, `MOVDQU`, `LDDQU` and `PCMPxSTRx`. Narrower scalar/`m64`/`m32`
///   forms and all VEX/EVEX non-moves carry no requirement. With the AMD
///   personality, legacy SHA1/SHA256 memory operands also allow unaligned access.
///
/// FXSAVE/FXRSTOR, CMPXCHG16B, AES, PCLMULQDQ, GFNI and covered packed SSE
/// arithmetic, comparisons, rounding and conversions author their own checks.
/// MOVDIR64B aligns the linear ES destination after its explicit source load.
/// XSAVE-family and CET shadow-stack alignment stays inside their opaque
/// boundaries along with the higher-priority enablement `#UD`.
fn x86_memory_alignment(
    insn: &Instruction,
    decoder_options: u32,
) -> Option<architectura_core::MemoryAlignmentRequirement> {
    if insn.encoding() == EncodingKind::MVEX {
        return mvex_alignment(insn);
    }
    if matches!(
        insn.mnemonic(),
        Mnemonic::Aesenc
            | Mnemonic::Aesenclast
            | Mnemonic::Aesdec
            | Mnemonic::Aesdeclast
            | Mnemonic::Aesimc
            | Mnemonic::Aeskeygenassist
            | Mnemonic::Cvtpd2pi
            | Mnemonic::Cvttpd2pi
            | Mnemonic::Cvtdq2ps
            | Mnemonic::Cvtpd2dq
            | Mnemonic::Cvtpd2ps
            | Mnemonic::Cvtps2dq
            | Mnemonic::Cvttpd2dq
            | Mnemonic::Cvttps2dq
            | Mnemonic::Pclmulqdq
            | Mnemonic::Gf2p8mulb
            | Mnemonic::Gf2p8affineqb
            | Mnemonic::Gf2p8affineinvqb
            | Mnemonic::Sqrtps
            | Mnemonic::Sqrtpd
            | Mnemonic::Addps
            | Mnemonic::Addpd
            | Mnemonic::Subps
            | Mnemonic::Subpd
            | Mnemonic::Mulps
            | Mnemonic::Mulpd
            | Mnemonic::Divps
            | Mnemonic::Divpd
            | Mnemonic::Minps
            | Mnemonic::Minpd
            | Mnemonic::Maxps
            | Mnemonic::Maxpd
            | Mnemonic::Cmpps
            | Mnemonic::Cmppd
            | Mnemonic::Roundps
            | Mnemonic::Roundpd
            | Mnemonic::Haddps
            | Mnemonic::Haddpd
            | Mnemonic::Hsubps
            | Mnemonic::Hsubpd
            | Mnemonic::Addsubps
            | Mnemonic::Addsubpd
            | Mnemonic::Dpps
            | Mnemonic::Dppd
            | Mnemonic::Shufps
            | Mnemonic::Shufpd
            | Mnemonic::Unpcklps
            | Mnemonic::Unpckhps
            | Mnemonic::Unpcklpd
            | Mnemonic::Unpckhpd
            | Mnemonic::Movsldup
            | Mnemonic::Movshdup
            | Mnemonic::Pblendvb
            | Mnemonic::Blendvps
            | Mnemonic::Blendvpd
            | Mnemonic::Pblendw
            | Mnemonic::Blendps
            | Mnemonic::Blendpd
            | Mnemonic::Pshufd
            | Mnemonic::Pshufhw
            | Mnemonic::Pshuflw
            | Mnemonic::Psignb
            | Mnemonic::Psignw
            | Mnemonic::Psignd
            | Mnemonic::Palignr
            | Mnemonic::Pxor
            | Mnemonic::Pand
            | Mnemonic::Por
            | Mnemonic::Pandn
            | Mnemonic::Andps
            | Mnemonic::Andpd
            | Mnemonic::Andnps
            | Mnemonic::Andnpd
            | Mnemonic::Orps
            | Mnemonic::Orpd
            | Mnemonic::Xorps
            | Mnemonic::Xorpd
            | Mnemonic::Paddb
            | Mnemonic::Paddw
            | Mnemonic::Paddd
            | Mnemonic::Paddq
            | Mnemonic::Psubb
            | Mnemonic::Psubw
            | Mnemonic::Psubd
            | Mnemonic::Psubq
            | Mnemonic::Pmaddwd
            | Mnemonic::Pmaddubsw
            | Mnemonic::Phaddw
            | Mnemonic::Phaddd
            | Mnemonic::Phaddsw
            | Mnemonic::Phsubw
            | Mnemonic::Phsubd
            | Mnemonic::Phsubsw
            | Mnemonic::Pmulhrsw
            | Mnemonic::Pshufb
            | Mnemonic::Phminposuw
            | Mnemonic::Ptest
            | Mnemonic::Mpsadbw
            | Mnemonic::Psllw
            | Mnemonic::Pslld
            | Mnemonic::Psllq
            | Mnemonic::Psrlw
            | Mnemonic::Psrld
            | Mnemonic::Psrlq
            | Mnemonic::Psraw
            | Mnemonic::Psrad
            | Mnemonic::Punpcklbw
            | Mnemonic::Punpckhbw
            | Mnemonic::Punpcklwd
            | Mnemonic::Punpckhwd
            | Mnemonic::Punpckldq
            | Mnemonic::Punpckhdq
            | Mnemonic::Punpcklqdq
            | Mnemonic::Punpckhqdq
            | Mnemonic::Packsswb
            | Mnemonic::Packssdw
            | Mnemonic::Packuswb
            | Mnemonic::Packusdw
            | Mnemonic::Paddsb
            | Mnemonic::Paddsw
            | Mnemonic::Paddusb
            | Mnemonic::Paddusw
            | Mnemonic::Psubsb
            | Mnemonic::Psubsw
            | Mnemonic::Psubusb
            | Mnemonic::Psubusw
            | Mnemonic::Pminub
            | Mnemonic::Pminuw
            | Mnemonic::Pminud
            | Mnemonic::Pminsb
            | Mnemonic::Pminsw
            | Mnemonic::Pminsd
            | Mnemonic::Pmaxub
            | Mnemonic::Pmaxuw
            | Mnemonic::Pmaxud
            | Mnemonic::Pmaxsb
            | Mnemonic::Pmaxsw
            | Mnemonic::Pmaxsd
            | Mnemonic::Pcmpeqb
            | Mnemonic::Pcmpeqw
            | Mnemonic::Pcmpeqd
            | Mnemonic::Pcmpeqq
            | Mnemonic::Pcmpgtb
            | Mnemonic::Pcmpgtw
            | Mnemonic::Pcmpgtd
            | Mnemonic::Pcmpgtq
            | Mnemonic::Pabsb
            | Mnemonic::Pabsw
            | Mnemonic::Pabsd
            | Mnemonic::Pmulhw
            | Mnemonic::Pmulhuw
            | Mnemonic::Pmuldq
            | Mnemonic::Pmuludq
            | Mnemonic::Pmullw
            | Mnemonic::Pmulld
            | Mnemonic::Pavgb
            | Mnemonic::Pavgw
            | Mnemonic::Psadbw
    ) {
        // The programs check SSE enablement and applicable pending faults
        // before memory alignment.
        return None;
    }
    x86_form_memory_alignment(insn, decoder_options)
}

/// Classify the memory form before choosing where its alignment check runs.
pub(super) fn x86_form_memory_alignment(
    insn: &Instruction,
    decoder_options: u32,
) -> Option<architectura_core::MemoryAlignmentRequirement> {
    use architectura_core::{AlignmentWaiver, MemoryAlignmentRequirement};
    let operand = (0..insn.op_count()).find(|&i| insn.op_kind(i) == OpKind::Memory)?;
    let bytes = u16::try_from(insn.memory_size().size()).ok()?;
    let encoding = insn.encoding();
    let operand = u8::try_from(operand).ok()?;
    if x86_is_aligned_vector_move(insn) {
        return matches!(bytes, 16 | 32 | 64).then_some(MemoryAlignmentRequirement {
            operand,
            bytes,
            fault: ALIGNMENT_GP,
            waiver: None,
        });
    }
    let unaligned = matches!(
        insn.mnemonic(),
        Mnemonic::Movups
            | Mnemonic::Movupd
            | Mnemonic::Movdqu
            | Mnemonic::Lddqu
            | Mnemonic::Pcmpestri
            | Mnemonic::Pcmpestri64
            | Mnemonic::Pcmpestrm
            | Mnemonic::Pcmpestrm64
            | Mnemonic::Pcmpistri
            | Mnemonic::Pcmpistrm
    );
    // The AMD SHA instructions accept unaligned m128, even with MXCSR.MM clear.
    let unaligned = unaligned
        || (decoder_options & DecoderOptions::AMD != 0
            && insn.cpuid_features().contains(&CpuidFeature::SHA));
    let legacy_sse_m128 = encoding == EncodingKind::Legacy
        && bytes == 16
        && insn.code().op_code().op_kind(u32::from(operand)) == OpCodeOperandKind::xmm_or_mem;
    (legacy_sse_m128 && !unaligned).then_some(MemoryAlignmentRequirement {
        operand,
        bytes: 16,
        fault: ALIGNMENT_GP,
        waiver: Some(AlignmentWaiver {
            register: regmap::system(regmap::MXCSR, 32),
            bit: MXCSR_MM_BIT,
        }),
    })
}

/// A stateless x86 decoder over iced-x86 with the baseline instruction map.
/// MPX encodings retain their decode so their DSL programs can read the
/// machine's effective MPX enable at execution time.
pub struct IcedX86Decoder;

impl Decoder for IcedX86Decoder {
    type Insn = IcedInsn;
    type State = NoDecodeState;

    fn decode(
        &self,
        bytes: &[u8],
        address: u64,
        context: &DecodeContext<Self::State>,
    ) -> Result<DecodeOutcome<IcedInsn, Self::State>, DecoderFailure> {
        decode_with_options(bytes, address, context, DecoderOptions::NONE)
    }
}

/// A stateless x86 decoder over iced-x86 with explicit iced
/// [`DecoderOptions`] bits selecting an alternative decoder personality.
///
/// The personalities reassign opcode space, so they are a property of the
/// target processor rather than extensions to enable alongside the default
/// map: [`DecoderOptions::KNC`] decodes Knights Corner (Intel Xeon Phi x100)
/// code, whose MVEX prefix and KNC VEX mask/scalar map replace EVEX and the
/// AVX-512 VEX opmask instructions in 64-bit mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IcedX86DecoderWithOptions(pub u32);

impl IcedX86DecoderWithOptions {
    /// Knights Corner: MVEX and the KNC VEX map, 64-bit mode only.
    pub const KNC: Self = Self(DecoderOptions::KNC);
    /// Cyrix 6x86MX/MII: the EMMI extended multimedia instructions (and the
    /// other Cyrix-only opcodes), which reassign part of the `0F 5x` SSE map.
    pub const CYRIX: Self = Self(DecoderOptions::CYRIX);
    /// 80286 `LOADALL` (`0F 05`), which the default map decodes as `SYSCALL`.
    pub const LOADALL286: Self = Self(DecoderOptions::LOADALL286);
    /// 80386 `LOADALL` (`0F 07`), which the default map decodes as `SYSRET`.
    pub const LOADALL386: Self = Self(DecoderOptions::LOADALL386);
    /// 386/486 ICE `UMOV` (`0F 10`-`0F 13`), which replaces the SSE moves.
    pub const UMOV: Self = Self(DecoderOptions::UMOV);
    /// 80386 A0-B0 `XBTS`/`IBTS` (`0F A6`/`0F A7`).
    pub const XBTS: Self = Self(DecoderOptions::XBTS);
    /// Cyrix 6x86-era `SMINT` at `0F 7E`.
    pub const CYRIX_SMINT_0F7E: Self = Self(DecoderOptions::CYRIX_SMINT_0F7E);
    /// AMD Geode GX/LX `DMINT`/`RDM` (`0F 39`/`0F 3A`).
    pub const CYRIX_DMI: Self = Self(DecoderOptions::CYRIX_DMI);
    /// Centaur `ALTINST` (`0F 3F`).
    pub const ALTINST: Self = Self(DecoderOptions::ALTINST);
    /// 80286 ICE `STOREALL` (`0F 04`) is decoded under the 80286 LOADALL
    /// personality as well; it is not a separate iced option.
    pub const STOREALL: Self = Self(DecoderOptions::LOADALL286);
    /// Intel SCC (Single-chip Cloud Computer) `CL1INVMB` (`0F 0A`).
    pub const CL1INVMB: Self = Self(DecoderOptions::CL1INVMB);
    /// The undocumented Intel `RDUDBG`/`WRUDBG` (`0F 0E`/`0F 0F`), which
    /// replace the 3DNow! escape.
    pub const UDBG: Self = Self(DecoderOptions::UDBG);
    /// Decode `F3 0F BC /r` as `BSF` for targets that execute the encoding
    /// without `TZCNT` support. Some Intel CPUs execute `TZCNT` even when
    /// CPUID does not advertise BMI1.
    pub const NO_TZCNT: Self = Self(DecoderOptions::NO_MPFX_0FBC);
    /// Decode `F3 0F BD /r` as `BSR` for targets without `LZCNT` support.
    pub const NO_LZCNT: Self = Self(DecoderOptions::NO_MPFX_0FBD);
    /// 8086/8088 personality: `0F` is `POP CS` (in 16-bit mode), not the
    /// two-byte escape every later processor makes it. iced has no decoder
    /// option for this, so the bit is this adapter's own ([`POP_CS_OPTION`]);
    /// it never reaches iced.
    pub const POP_CS: Self = Self(POP_CS_OPTION);
    /// Use the emulator profile that skips aligned EVEX move alignment
    /// checks when every destination lane is masked off.
    pub const SUPPRESS_EMPTY_MASK_ALIGNMENT: Self = Self(MASKED_ALIGNMENT_OPTION);
    /// AMD personality: the decode differences between AMD and Intel
    /// processors. In 64-bit mode AMD honours the `66` operand-size prefix
    /// on near branches (`Jcc`/`JMP`/`CALL rel16`, `RET`, `CALL`/`JMP r/m16`),
    /// which Intel ignores: `66 E9 rel16` is four bytes and its target is
    /// truncated to 16 bits. AMD also has no `REX.W` far `CALL`/`JMP [mem]`
    /// or `LSS`/`LFS`/`LGS` with a 64-bit offset, decodes `UD0` without a
    /// ModRM byte, and reads `LOCK MOV CR0` as `MOV CR8`.
    /// Its legacy SHA1/SHA256 memory operands permit unaligned access, and
    /// `MOVSXD r16, [mem]` reads a doubleword.
    pub const AMD: Self = Self(DecoderOptions::AMD);
}

/// Adapter-owned decoder option bit selecting the 8086 `POP CS` decoding of
/// `0F`. It lies outside every iced [`DecoderOptions`] bit and is stripped
/// before the options reach iced.
pub const POP_CS_OPTION: u32 = 0x8000_0000;
// This adapter-owned option follows the aligned masked move behavior in
// Bochs. The default keeps the alignment requirement in Intel's E1 table.
const MASKED_ALIGNMENT_OPTION: u32 = 0x4000_0000;

/// The 8086 prefixes: segment overrides, `LOCK`, `REPNE`, `REP`. (`64`-`67`
/// are not prefixes on the 8086; they alias the `7x` conditional jumps.)
fn is_8086_prefix(byte: u8) -> bool {
    matches!(byte, 0x26 | 0x2e | 0x36 | 0x3e | 0xf0 | 0xf2 | 0xf3)
}

/// Under [`POP_CS_OPTION`] in 16-bit mode, an `0F` opcode byte after any
/// 8086 prefixes is `POP CS`: one opcode byte, no operand bytes. A segment
/// override does not apply to the stack access, and the 8086 neither traps
/// `LOCK` nor repeats under `REP`, so the prefixes only count toward the
/// length.
fn decode_pop_cs(bytes: &[u8], address: u64) -> Option<Instruction> {
    let prefixes = bytes
        .iter()
        .take_while(|&&byte| is_8086_prefix(byte))
        .count();
    if bytes.get(prefixes) != Some(&0x0f) {
        return None;
    }
    let mut insn = Instruction::with1(Code::Popw_CS, Register::CS).ok()?;
    let len = prefixes + 1;
    insn.set_len(len);
    insn.set_code_size(iced_x86::CodeSize::Code16);
    insn.set_ip(address);
    insn.set_next_ip(address.wrapping_add(len as u64));
    Some(insn)
}

impl Decoder for IcedX86DecoderWithOptions {
    type Insn = IcedInsn;
    type State = NoDecodeState;

    fn decode(
        &self,
        bytes: &[u8],
        address: u64,
        context: &DecodeContext<Self::State>,
    ) -> Result<DecodeOutcome<IcedInsn, Self::State>, DecoderFailure> {
        decode_with_options(bytes, address, context, self.0)
    }
}

fn decode_with_options(
    bytes: &[u8],
    address: u64,
    context: &DecodeContext<NoDecodeState>,
    options: u32,
) -> Result<DecodeOutcome<IcedInsn, NoDecodeState>, DecoderFailure> {
    let bitness = match context.decoder_mode().0 {
        16 => 16,
        32 => 32,
        64 => 64,
        _ => {
            return Err(DecoderFailure::new(
                DecoderFailureKind::UnsupportedMode,
                address,
                bytes.len(),
            ))
        }
    };
    if bitness == 16
        && options & POP_CS_OPTION != 0
        && let Some(insn) = decode_pop_cs(bytes, address)
    {
        return IcedInsn::checked(insn, Some(bytes), options).map(DecodeOutcome::unchanged);
    }
    if bitness == 64
        && options & DecoderOptions::KNC == 0
        && let Some(insn) = decode_supplemental(bytes, address, context, options)
    {
        return insn.map(DecodeOutcome::unchanged);
    }
    decode_iced(bytes, address, context, options, bitness)
}

/// The iced-backed decoder without the supplemental (APX and MSR) encodings,
/// which also decodes the canonical form an extended encoding overlays.
fn decode_iced(
    bytes: &[u8],
    address: u64,
    context: &DecodeContext<NoDecodeState>,
    options: u32,
    bitness: u32,
) -> Result<DecodeOutcome<IcedInsn, NoDecodeState>, DecoderFailure> {
    // iced makes even ordinary MPX instructions reserved NOPs by default.
    // Select the MPX encoding map for the baseline, and preserve explicit
    // decoder personalities, including AMD and FORCE_RESERVED_NOP.
    let decode_options = options & !MASKED_ALIGNMENT_OPTION;
    let mut iced_options = if decode_options == DecoderOptions::NONE {
        DecoderOptions::MPX
    } else {
        decode_options & !POP_CS_OPTION
    };
    // On CPUs lacking these extensions the legacy prefixed encodings
    // execute as BSF/BSR. The EVEX count forms have their own feature checks.
    if !context.enabled_features().contains(X86_FEATURE_BMI1) {
        iced_options |= DecoderOptions::NO_MPFX_0FBC;
    }
    if !context.enabled_features().contains(X86_FEATURE_LZCNT) {
        iced_options |= DecoderOptions::NO_MPFX_0FBD;
    }
    let mut dec = IcedDecoder::with_ip(bitness, bytes, address, iced_options);
    if !dec.can_decode() {
        return Err(DecoderFailure::new(
            DecoderFailureKind::TruncatedInput,
            address,
            bytes.len(),
        ));
    }
    let insn = dec.decode();
    // A complete encoding that does not exist (an opcode invalid in this mode,
    // LOCK on a non-lockable instruction or a register destination, a
    // reserved operand form) raises #UD at its own address, as UD2 does
    // (SDM Vol. 3A §6.15, interrupt 6). It decodes to the #UD instruction
    // rather than failing, so every lifter, CFG walk and machine sees the
    // trap. Running out of bytes is not that: the rest of the instruction is
    // unknown, and fetching it is the caller's fault to report.
    if insn.is_invalid() {
        let mpx_encoding = iced_options & DecoderOptions::MPX != 0
            && iced_options & DecoderOptions::FORCE_RESERVED_NOP == 0
            && has_mpx_opcode(bytes, bitness);
        let len = if dec.last_error() == DecoderError::NoMoreBytes {
            // These opcodes always have a ModRM byte and its full address
            // encoding. An invalid bounds-register field does not turn a
            // missing SIB or displacement byte into iced's phantom read.
            match if mpx_encoding {
                None
            } else {
                truncated_invalid_length(bytes, bitness, address, iced_options)
            } {
                Some(len) => len,
                None => {
                    return Err(DecoderFailure::new(
                        DecoderFailureKind::TruncatedInput,
                        address,
                        bytes.len(),
                    ))
                }
            }
        } else {
            insn.len()
        };
        // iced stops at the 15-byte architectural limit and reports a longer
        // instruction as invalid, at exactly 15 bytes; an invalid encoding
        // that happens to end on byte 15 looks the same. The first raises
        // #GP(0), not #UD (SDM Vol. 2A §2.3.11), so neither is guessed.
        if len >= MAX_INSTRUCTION_BYTES {
            return Err(DecoderFailure::new(
                DecoderFailureKind::InvalidEncoding,
                address,
                bytes.len(),
            )
            .with_detail(
                "invalid encoding at the 15-byte instruction limit (#UD, or #GP(0) when longer)",
            ));
        }
        if mpx_encoding
            && let Some(nop) = decode_mpx_reserved_nop(bytes, len, address, bitness, iced_options)
        {
            let mut decoded = IcedInsn::checked(nop, Some(bytes), options)?;
            decoded.3 = true;
            return Ok(DecodeOutcome::unchanged(decoded));
        }
        return Ok(DecodeOutcome::unchanged(IcedInsn::undefined_opcode(
            address, len, bitness, bytes,
        )));
    }
    // VEX/EVEX/XOP/MVEX encodings, and the instructions real-address mode
    // does not recognize, are #UD there (see the two predicates).
    if bitness == 16
        && (!encoding_admitted_in_real_mode(insn.encoding())
            || !mnemonic_admitted_in_real_mode(insn.mnemonic()))
    {
        return Ok(DecodeOutcome::unchanged(IcedInsn::undefined_opcode(
            address,
            insn.len(),
            bitness,
            bytes,
        )));
    }
    for &(cpuid, feature) in &[
        (CpuidFeature::SSE2, DecodeFeature(0)),
        (CpuidFeature::AVX, DecodeFeature(1)),
        (CpuidFeature::AVX2, DecodeFeature(2)),
        (CpuidFeature::BMI2, X86_FEATURE_BMI2),
        (CpuidFeature::AES, DecodeFeature(4)),
        (CpuidFeature::ADX, X86_FEATURE_ADX),
        (CpuidFeature::BMI1, X86_FEATURE_BMI1),
        (CpuidFeature::MOVBE, X86_FEATURE_MOVBE),
        (CpuidFeature::POPCNT, X86_FEATURE_POPCNT),
        (CpuidFeature::MOVDIRI, X86_FEATURE_MOVDIRI),
        (CpuidFeature::MOVDIR64B, X86_FEATURE_MOVDIR64B),
        (CpuidFeature::ENQCMD, X86_FEATURE_ENQCMD),
        (CpuidFeature::RAO_INT, X86_FEATURE_RAO_INT),
        (CpuidFeature::VMX, X86_FEATURE_VMX),
        (CpuidFeature::INVPCID, X86_FEATURE_INVPCID),
    ] {
        if insn.cpuid_features().contains(&cpuid) && !context.enabled_features().contains(feature) {
            return Err(DecoderFailure::new(
                DecoderFailureKind::InvalidEncoding,
                address,
                bytes.len(),
            )
            .with_detail(format!(
                "instruction requires disabled x86 feature {cpuid:?}"
            )));
        }
    }
    IcedInsn::checked(insn, Some(bytes), options).map(DecodeOutcome::unchanged)
}

fn decode_supplemental(
    bytes: &[u8],
    address: u64,
    context: &DecodeContext<NoDecodeState>,
    options: u32,
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let features = context.enabled_features();
    let prefix_len = bytes
        .iter()
        .take(MAX_INSTRUCTION_BYTES)
        .take_while(|&&byte| is_8086_prefix(byte) || matches!(byte, 0x40..=0x4f | 0x64..=0x67))
        .count();
    let (prefixes, rest) = bytes.split_at(prefix_len);
    match rest.first() {
        Some(0x0f) => apx_alu::decode_legacy_movrs(bytes, address, features, prefixes, rest)
            .or_else(|| msr::decode(bytes, address, features, prefixes, rest)),
        Some(0xc4) => apx_amx::decode(bytes, address, features, prefixes, rest)
            .or_else(|| msr::decode(bytes, address, features, prefixes, rest)),
        Some(0xd5) => Some(
            decode_apx_rex2(bytes, address, features, prefixes, rest)
                .unwrap_or_else(|| rex2::decode(bytes, address, context, options, prefixes, rest)),
        ),
        Some(0x62) => decode_apx_stack_pair(bytes, address, features, prefixes, rest)
            .or_else(|| apx_alu::decode(bytes, address, features, prefixes, rest))
            .or_else(|| apx_bmi::decode(bytes, address, features, prefixes, rest))
            .or_else(|| apx_conditional::decode(bytes, address, features, prefixes, rest))
            .or_else(|| apx_memory::decode(bytes, address, features, prefixes, rest))
            .or_else(|| apx_amx::decode(bytes, address, features, prefixes, rest))
            .or_else(|| apx_cmpccxadd::decode(bytes, address, features, prefixes, rest))
            .or_else(|| apx_kmov::decode(bytes, address, features, prefixes, rest))
            .or_else(|| msr::decode(bytes, address, features, prefixes, rest))
            .or_else(|| evex_egpr::decode(bytes, address, context, options, prefixes, rest)),
        _ => None,
    }
}

/// Intel APX rev. 9 §§3.1.2.1, 4.2.19, 4.2.20 and chapters 7 and 9.
fn decode_apx_rex2(
    bytes: &[u8],
    address: u64,
    features: &architectura_core::EnabledFeatures,
    prefixes: &[u8],
    rest: &[u8],
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let &[0xd5, rex2, instruction, ..] = rest else {
        return features.contains(X86_FEATURE_APX_F).then(|| {
            Err(DecoderFailure::new(
                DecoderFailureKind::TruncatedInput,
                address,
                bytes.len(),
            ))
        });
    };
    if rex2 & 0x80 != 0 {
        return None;
    }
    let operand_size_override = prefixes.contains(&0x66);
    let wide = rex2 & 8 != 0;
    let opcode = match (instruction, wide, operand_size_override) {
        (0xa1, _, _) => ApxOpcode::JumpAbsolute,
        (0x50..=0x57, true, _) => ApxOpcode::PushHint,
        (0x58..=0x5f, true, _) => ApxOpcode::PopHint,
        (0x50..=0x57, false, true) => ApxOpcode::Push16,
        (0x58..=0x5f, false, true) => ApxOpcode::Pop16,
        (0x50..=0x57, false, false) => ApxOpcode::Push64,
        (0x58..=0x5f, false, false) => ApxOpcode::Pop64,
        _ => return None,
    };
    let is_jump = matches!(opcode, ApxOpcode::JumpAbsolute);
    let opcode_end = prefixes.len() + 3;
    let invalid = prefixes
        .last()
        .is_some_and(|&byte| matches!(byte, 0x40..=0x4f))
        || prefixes.contains(&0xf0)
        || is_jump
            && (wide
                || prefixes
                    .iter()
                    .any(|&byte| matches!(byte, 0x40..=0x4f | 0x66 | 0x67 | 0xf2 | 0xf3)))
        || !features.contains(X86_FEATURE_APX_F);
    // A rejected opcode or prefix combination does not consume an immediate.
    let len = opcode_end + if is_jump && !invalid { 8 } else { 0 };
    if len > MAX_INSTRUCTION_BYTES {
        return Some(Err(DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            address,
            bytes.len(),
        )
        .with_detail("APX REX2 encoding exceeds the 15-byte instruction limit")));
    }
    if invalid {
        return Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    }
    let decoded = if is_jump {
        let Some(target) = rest[3..].first_chunk::<8>() else {
            return Some(Err(DecoderFailure::new(
                DecoderFailureKind::TruncatedInput,
                address,
                bytes.len(),
            )));
        };
        ApxInsn::JumpAbsolute(u64::from_le_bytes(*target))
    } else {
        let register = (instruction & 7) | ((rex2 & 1) << 3) | (rex2 & 0x10);
        ApxInsn::Stack {
            opcode,
            registers: [register, 0],
        }
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(decoded),
    )))
}

/// Intel APX rev. 9, EVEX map 4 and exception class APX-EVEX-PP2. Only
/// register forms belong to this overlay. Other encodings stay with iced.
fn decode_apx_stack_pair(
    bytes: &[u8],
    address: u64,
    features: &architectura_core::EnabledFeatures,
    prefixes: &[u8],
    rest: &[u8],
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let [0x62, p0, p1, p2, opcode @ (0xff | 0x8f), ..] = *rest else {
        return None;
    };
    if p0 & 7 != 4 {
        return None;
    }
    let len = prefixes.len() + 6;
    if len > MAX_INSTRUCTION_BYTES {
        return Some(Err(DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            address,
            bytes.len(),
        )
        .with_detail(
            "APX stack-pair encoding exceeds the 15-byte instruction limit",
        )));
    }
    let Some(&modrm) = rest.get(5) else {
        return Some(Err(DecoderFailure::new(
            DecoderFailureKind::TruncatedInput,
            address,
            bytes.len(),
        )));
    };
    let opcode = match (opcode, modrm & 0xf8, p1 & 0x80 != 0) {
        (0xff, 0xf0, false) => ApxOpcode::PushPair,
        (0xff, 0xf0, true) => ApxOpcode::PushPairHint,
        (0x8f, 0xc0, false) => ApxOpcode::PopPair,
        (0x8f, 0xc0, true) => ApxOpcode::PopPairHint,
        _ => return None,
    };
    let first = ((!p1 >> 3) & 0xf) | ((!p2 & 8) << 1);
    let second = (modrm & 7) | ((!p0 & 0x20) >> 2) | ((p0 & 8) << 1);
    let invalid_prefix = prefixes
        .iter()
        .any(|&byte| matches!(byte, 0x40..=0x4f | 0x66 | 0xf0 | 0xf2 | 0xf3));
    if invalid_prefix
        || p1 & 7 != 4
        || p2 & 0xf7 != 0x10
        || [first, second].contains(&(regmap::RSP as u8))
        || opcode.is_pop() && first == second
        || !features.contains(X86_FEATURE_APX_F)
    {
        return Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    }
    let pair = ApxInsn::Stack {
        opcode,
        registers: [first, second],
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(pair),
    )))
}

fn has_mpx_opcode(bytes: &[u8], bitness: u32) -> bool {
    let bytes = &bytes[..bytes.len().min(MAX_INSTRUCTION_BYTES)];
    let prefix_len = bytes
        .iter()
        .take_while(|&&byte| {
            is_8086_prefix(byte)
                || matches!(byte, 0x64..=0x67)
                || bitness == 64 && matches!(byte, 0x40..=0x4f)
        })
        .count();
    matches!(bytes.get(prefix_len..), Some([0x0f, 0x1a | 0x1b, ..]))
}

/// Intel SDM Vol. 1 Appendix E.4.1 and E.5.1. A strictly rejected MPX form
/// can still be a legacy NOP with MPX disabled. Accept only a complete
/// second strict decode of the same length in iced's legacy map.
fn decode_mpx_reserved_nop(
    bytes: &[u8],
    length: usize,
    address: u64,
    bitness: u32,
    options: u32,
) -> Option<Instruction> {
    let bytes = bytes.get(..length)?;
    let mut decoder = IcedDecoder::with_ip(
        bitness,
        bytes,
        address,
        (options & !DecoderOptions::NO_INVALID_CHECK) | DecoderOptions::FORCE_RESERVED_NOP,
    );
    let nop = decoder.decode();
    (nop.mnemonic() == Mnemonic::Reservednop && nop.len() == length && !nop.has_lock_prefix())
        .then_some(nop)
}

/// The length of the #UD instruction at the start of `bytes`, which iced
/// rejected after running out of input, or `None` when the instruction
/// really continues past them (the caller must fetch more bytes; a fault
/// fetching them outranks #UD, SDM Vol. 3A Table 6-2).
///
/// iced reports `NoMoreBytes` whenever it reads past the input, so the bytes
/// are decoded again padded to the 15-byte limit:
/// - An invalid instruction that ends inside the available bytes never read
///   the padding: it is complete.
/// - A valid instruction, or an invalid one that is valid without iced's
///   invalid-encoding checks (LOCK placement, reserved operand forms: `f0 89`
///   is a `MOV r/m` whose ModRM is missing), needs the missing bytes.
/// - An opcode that does not exist at all (`06`, `37`, `CE` in 64-bit mode,
///   reserved `0F xx`) goes to iced's invalid-opcode handler, which consumes
///   one ModRM byte that no instruction defines. Only that phantom byte may
///   lie past the input; the opcode itself was complete.
fn truncated_invalid_length(
    bytes: &[u8],
    bitness: u32,
    address: u64,
    options: u32,
) -> Option<usize> {
    // iced reports `NoMoreBytes` only when fewer than 15 bytes remain.
    let available = &bytes[..bytes.len().min(MAX_INSTRUCTION_BYTES)];
    let mut padded = [0u8; MAX_INSTRUCTION_BYTES];
    padded[..available.len()].copy_from_slice(available);
    let decode = |options| IcedDecoder::with_ip(bitness, &padded, address, options).decode();
    let checked = decode(options);
    if !checked.is_invalid() {
        return None;
    }
    if checked.len() <= available.len() {
        return Some(checked.len());
    }
    let unchecked = decode(options | DecoderOptions::NO_INVALID_CHECK);
    (unchecked.is_invalid() && unchecked.len() == available.len() + 1).then_some(available.len())
}

/// The architectural x86 instruction-length limit (SDM Vol. 2A §2.3.11).
const MAX_INSTRUCTION_BYTES: usize = 15;

/// Whether an encoding scheme exists in real-address mode, which is what this
/// model's 16-bit mode ([`crate::x86::REAL16`]) is.
///
/// iced's `mode16` means a 16-bit code size, which includes 16-bit protected
/// mode, so it decodes `C4`/`C5`/`62`/`8F` as VEX/EVEX/XOP there. In
/// real-address (and virtual-8086) mode those prefixes raise #UD (SDM Vol. 2A
/// §2.8 exception tables, "VEX prefix" row; §2.7 for EVEX); the bytes would be
/// LES/LDS/BOUND/POP with a register r/m or a nonzero reg field, which are #UD
/// as well. The decoder decodes them as the #UD instruction in 16-bit mode,
/// and the decoder catalog and the `.asem` form mode check use the same
/// answer.
pub(crate) fn encoding_admitted_in_real_mode(encoding: EncodingKind) -> bool {
    !matches!(
        encoding,
        EncodingKind::VEX | EncodingKind::EVEX | EncodingKind::XOP | EncodingKind::MVEX
    )
}

/// Whether an instruction is recognized in real-address mode. The SDM's
/// real-address-mode exception sections name these as "#UD: not recognized in
/// real-address mode": the descriptor-table and selector instructions (LAR,
/// LSL, VERR, VERW, ARPL, LLDT, LTR, SLDT, STR), the VMX root-operation
/// instructions (VMCALL and VMFUNC instead exit from a real-mode guest), the
/// CET shadow-stack instructions, and the SGX leaf dispatchers.
pub(crate) fn mnemonic_admitted_in_real_mode(mnemonic: Mnemonic) -> bool {
    !matches!(
        mnemonic,
        Mnemonic::Lar
            | Mnemonic::Lsl
            | Mnemonic::Verr
            | Mnemonic::Verw
            | Mnemonic::Arpl
            | Mnemonic::Lldt
            | Mnemonic::Ltr
            | Mnemonic::Sldt
            | Mnemonic::Str
            | Mnemonic::Vmxon
            | Mnemonic::Vmxoff
            | Mnemonic::Vmlaunch
            | Mnemonic::Vmresume
            | Mnemonic::Vmptrld
            | Mnemonic::Vmptrst
            | Mnemonic::Vmclear
            | Mnemonic::Vmread
            | Mnemonic::Vmwrite
            | Mnemonic::Invept
            | Mnemonic::Invvpid
            | Mnemonic::Incsspd
            | Mnemonic::Incsspq
            | Mnemonic::Rdsspd
            | Mnemonic::Rdsspq
            | Mnemonic::Saveprevssp
            | Mnemonic::Rstorssp
            | Mnemonic::Wrssd
            | Mnemonic::Wrssq
            | Mnemonic::Wrussd
            | Mnemonic::Wrussq
            | Mnemonic::Setssbsy
            | Mnemonic::Clrssbsy
            | Mnemonic::Encls
            | Mnemonic::Enclu
            | Mnemonic::Enclv
    )
}

/// Whether this model admits `code` in the execution mode with the given
/// code size: iced's per-mode admission, with real-address mode applied to
/// the 16-bit one. iced also lists `Popw_CS` for 32-bit code, but POP CS
/// exists only on the 8086/8088, which has no 32-bit mode;
/// [`IcedX86DecoderWithOptions::POP_CS`] decodes it in 16-bit mode only.
pub(crate) fn code_admitted_in_mode(code: Code, bits: u16) -> bool {
    let opcode = code.op_code();
    match bits {
        16 => {
            opcode.mode16()
                && encoding_admitted_in_real_mode(code.encoding())
                && mnemonic_admitted_in_real_mode(code.mnemonic())
        }
        32 => opcode.mode32() && code != Code::Popw_CS,
        64 => opcode.mode64(),
        _ => false,
    }
}

// ───────────────────────── mnemonic → SemIndex ─────────────────────────

fn table_index() -> &'static HashMap<String, u16> {
    static MAP: OnceLock<HashMap<String, u16>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = HashMap::with_capacity(X86_SEMANTICS.len());
        for (index, entry) in X86_SEMANTICS.iter().enumerate() {
            assert!(
                map.insert(entry.mnemonic.to_string(), index as u16)
                    .is_none(),
                "duplicate x86 semantic-table mnemonic {:?}",
                entry.mnemonic
            );
        }
        map
    })
}

fn index_of(name: &str) -> Option<SemIndex> {
    table_index().get(name).map(|&i| SemIndex::new(i))
}

fn sem_index_from_decoder_metadata(
    mnemonic: Mnemonic,
    condition: ConditionCode,
    flow: FlowControl,
    is_string: bool,
    is_far_transfer: bool,
) -> Option<SemIndex> {
    // Far CALL/JMP share iced's `Call`/`Jmp` mnemonic with the near forms.
    // They load CS through a selector and land in a descriptor-chosen mode,
    // which the near programs know nothing about; they have rows of their own.
    if is_far_transfer {
        return match mnemonic {
            Mnemonic::Call => index_of("CALLF"),
            Mnemonic::Jmp => index_of("JMPF"),
            _ => None,
        };
    }

    // SETcc / CMOVcc: cc-bearing, non-branch. Distinguish by name prefix.
    if condition != ConditionCode::None && flow == FlowControl::Next {
        let dbg = format!("{mnemonic:?}");
        if dbg.starts_with("Cmov") {
            return index_of("CMOVcc");
        }
        if dbg.starts_with("Set") {
            return index_of("SETcc");
        }
        // CMPccXADD (`Cmpbexadd`, `Cmplxadd`, …): 16 cc variants -> one entry;
        // the cc is recovered by the handler via `predicate()`.
        if dbg.ends_with("xadd") {
            return index_of("CMPccXADD");
        }
    }

    // Jcc: the sixteen condition codes share one row (like SETcc/CMOVcc);
    // the program evaluates the decoded `predicate()`. LOOPE/LOOPNE carry a
    // condition too, but they also decrement the count register and keep
    // rows of their own, so only the `J`-spelled conditional branches map
    // here (JCXZ/JECXZ/JRCXZ have no condition code).
    if condition != ConditionCode::None
        && flow == FlowControl::ConditionalBranch
        && format!("{mnemonic:?}").starts_with('J')
    {
        return index_of("Jcc");
    }

    let name = format!("{mnemonic:?}").to_uppercase();
    // MASKMOVQ has an implicit RDI memory operand, but it is not a repeatable
    // string instruction. Do not strip its element-size suffix into the
    // nonexistent `MASKMOV` row merely because iced exposes MemorySegRDI.
    if name == "MASKMOVQ" {
        return index_of(&name);
    }
    // String ops carry an implicit SI/DI memory operand. Collapse the
    // size-suffixed spellings onto a width-generic table entry. The metadata
    // gate prevents SSE `MOVSD`/`CMPSD` from being collapsed.
    if is_string {
        // Port-I/O strings retain distinct B/W/D rows. Unlike MOVS/CMPS, no
        // width-generic INS/OUTS row exists.
        if name.starts_with("INS") || name.starts_with("OUTS") {
            return index_of(&name);
        }
        return index_of(name.strip_suffix(['B', 'W', 'D', 'Q']).unwrap_or(&name));
    }
    index_of(&name)
}

fn code_has_operand(code: Code, expected: OpCodeOperandKind) -> bool {
    code.op_code().op_kinds().contains(&expected)
}

/// `ptr16:16` / `ptr16:32`: the far pointer is encoded in the instruction.
fn code_is_far_branch(code: Code) -> bool {
    code.op_code().op_kinds().iter().any(|kind| {
        matches!(
            kind,
            OpCodeOperandKind::farbr2_2 | OpCodeOperandKind::farbr4_2
        )
    })
}

fn has_far_pointer_immediate(insn: &Instruction) -> bool {
    insn.op_count() != 0 && matches!(insn.op_kind(0), OpKind::FarBranch16 | OpKind::FarBranch32)
}

/// The register-group operand of `code`, as `(iced operand index, members)`.
///
/// AVX512_4FMAPS/4VNNIW name a block of four consecutive vector registers
/// (`zmm2+3`, `xmm2+3`) whose first member is the encoded register rounded
/// down to a multiple of four, and VP2INTERSECTD/Q write an even/odd pair of
/// mask registers (`k1+1`) whose first member is the encoded register with its
/// low bit cleared (SDM: `src_base := src_reg_id & ~3`,
/// `dest_base := dest_mask_reg_id & ~1`). iced decodes one operand for the
/// group; the adapter presents that operand as the group's first member and
/// appends the remaining members, in order, as explicit register operands
/// after iced's own — the same normalization the far pointer above receives,
/// because the normalized vocabulary has no register-group kind.
fn register_group(code: Code) -> Option<(u32, u32)> {
    let opcode = code.op_code();
    opcode
        .op_kinds()
        .iter()
        .take(opcode.op_count() as usize)
        .enumerate()
        .find_map(|(index, kind)| match kind {
            OpCodeOperandKind::xmmp3_vvvv | OpCodeOperandKind::zmmp3_vvvv => {
                Some((index as u32, 4))
            }
            OpCodeOperandKind::kp1_reg => Some((index as u32, 2)),
            _ => None,
        })
}

/// Member `member` of the register group decoded as iced operand `operand`.
fn register_group_member(insn: &Instruction, operand: u32, members: u32, member: u32) -> Register {
    let encoded = insn.op_register(operand);
    let first = if encoded.is_k() {
        Register::K0
    } else if encoded.is_zmm() {
        Register::ZMM0
    } else {
        Register::XMM0
    };
    let base = (encoded as u32 - first as u32) & !(members - 1);
    first + base + member
}

/// A far CALL or JMP: a direct far pointer, or an `m16:16`/`m16:32`/`m16:64`
/// memory operand holding one (`FF /3`, `FF /5`). Iced spells both with the
/// near mnemonic, so the memory forms are recognised by their pointer size.
fn code_is_far_transfer(code: Code) -> bool {
    matches!(code.mnemonic(), Mnemonic::Call | Mnemonic::Jmp)
        && (code_is_far_branch(code)
            || matches!(
                code.op_code().memory_size(),
                MemorySize::SegPtr16 | MemorySize::SegPtr32 | MemorySize::SegPtr64
            ))
}

fn code_is_string(code: Code) -> bool {
    code_has_operand(code, OpCodeOperandKind::seg_rSI)
        || code_has_operand(code, OpCodeOperandKind::es_rDI)
}

/// The decoded register an encoding's MMX operands carry, by explicit operand
/// index (`None` for an operand that is not an MMX register), for the decoder
/// identity `encoding` (an iced `Code` spelling). Distinct operands name
/// distinct registers (`MMn` with `n` the operand index), the way a decoded
/// instruction presents them to a program's rebased register access.
#[must_use]
pub fn mmx_operand_registers(encoding: &str) -> Vec<Option<RegisterDesc>> {
    let Some(code) = Code::values().find(|code| format!("{code:?}") == encoding) else {
        return Vec::new();
    };
    code.op_code()
        .op_kinds()
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            matches!(
                kind,
                OpCodeOperandKind::mm_or_mem | OpCodeOperandKind::mm_reg | OpCodeOperandKind::mm_rm
            )
            .then(|| RegisterDesc::physical(regmap::MMX_BASE + index as u32, regmap::ARCH, 64))
        })
        .collect()
}

pub(crate) fn code_is_legacy_mmx(code: Code) -> bool {
    code.op_code().op_kinds().iter().any(|kind| {
        matches!(
            kind,
            OpCodeOperandKind::mm_or_mem | OpCodeOperandKind::mm_reg | OpCodeOperandKind::mm_rm
        )
    }) || matches!(code.mnemonic(), Mnemonic::Emms | Mnemonic::Femms)
}

/// The operand-size attribute of an encoding whose explicit operands do not
/// carry it: near CALL/RET, ENTER/LEAVE, PUSHA/POPA, JCXZ/JECXZ/JRCXZ, and
/// PUSH/POP of a segment register (whose operand is a 16-bit selector while
/// the stack slot is the operand size: `66 1E` in 32-bit mode is `Pushw_DS`).
///
/// Their programs size the stack slot (or the near-branch IP) from
/// `dst_width`, and their operands say nothing about it — RET and LEAVE have
/// none, `RET imm16`/`ENTER` carry a release count and a nesting level, and a
/// near-branch operand is the decoded target. The opcode pins it instead:
/// `66 C3` is `Retnw` in 32-bit mode and pops two bytes. Every listed code
/// has a nonzero iced operand size, so `None` means "not one of these".
fn stack_operand_size(code: Code) -> Option<u16> {
    let listed = matches!(
        code,
        Code::Call_rel16
            | Code::Call_rel32_32
            | Code::Call_rel32_64
            | Code::Call_rm16
            | Code::Call_rm32
            | Code::Call_rm64
            | Code::Retnw
            | Code::Retnd
            | Code::Retnq
            | Code::Retnw_imm16
            | Code::Retnd_imm16
            | Code::Retnq_imm16
            | Code::Enterw_imm16_imm8
            | Code::Enterd_imm16_imm8
            | Code::Enterq_imm16_imm8
            | Code::Leavew
            | Code::Leaved
            | Code::Leaveq
            | Code::Pushaw
            | Code::Pushad
            | Code::Popaw
            | Code::Popad
            | Code::Jcxz_rel8_16
            | Code::Jcxz_rel8_32
            | Code::Jecxz_rel8_16
            | Code::Jecxz_rel8_32
            | Code::Jecxz_rel8_64
            | Code::Jrcxz_rel8_16
            | Code::Jrcxz_rel8_64
            // Far CALL/JMP/RET: the pushed/popped CS and offset slots are the
            // operand size. The direct forms' offset immediate already has it,
            // but an `m16:xx` operand is the whole far pointer (offset plus
            // selector), and RETF has no operand at all.
            | Code::Call_ptr1616
            | Code::Call_ptr1632
            | Code::Call_m1616
            | Code::Call_m1632
            | Code::Call_m1664
            | Code::Jmp_ptr1616
            | Code::Jmp_ptr1632
            | Code::Jmp_m1616
            | Code::Jmp_m1632
            | Code::Jmp_m1664
            | Code::Retfw
            | Code::Retfd
            | Code::Retfq
            | Code::Retfw_imm16
            | Code::Retfd_imm16
            | Code::Retfq_imm16
    ) || code_is_segment_stack_move(code);
    match code.op_code().operand_size() {
        bits @ (16 | 32 | 64) if listed => Some(bits as u16),
        _ => None,
    }
}

/// A PUSH or POP whose operand is a segment register named by the opcode
/// itself (`PUSH DS`, `POP FS`, ...), rather than a GPR or r/m.
fn code_is_segment_stack_move(code: Code) -> bool {
    matches!(code.mnemonic(), Mnemonic::Push | Mnemonic::Pop)
        && code.op_code().op_kinds().iter().any(|kind| {
            matches!(
                kind,
                OpCodeOperandKind::es
                    | OpCodeOperandKind::cs
                    | OpCodeOperandKind::ss
                    | OpCodeOperandKind::ds
                    | OpCodeOperandKind::fs
                    | OpCodeOperandKind::gs
            )
        })
}

/// The row of a segment PUSH/POP. They do not share the general-purpose
/// `PUSH`/`POP` rows: the stack slot is the operand size while the operand is a
/// 16-bit selector, and loading a segment register crosses the opaque
/// descriptor-load boundary, which would otherwise become the fidelity of
/// every GPR `POP` too. `semantics/x86/segmentation.asem` routes both. The
/// 8086-only `POP CS` has no row: it is not a selector load but a transfer.
fn segment_stack_move_index(code: Code) -> Option<SemIndex> {
    match code.mnemonic() {
        Mnemonic::Push => index_of("PUSH_SREG"),
        Mnemonic::Pop if code != Code::Popw_CS => index_of("POP_SREG"),
        _ => None,
    }
}

/// The row of a MOV to or from a control or debug register. They do not share
/// the general-purpose `MOV` row: every access is #GP(0) unless CPL = 0, a
/// debug-register access is #DB under DR7.GD, and a load crosses the opaque
/// system-state boundary, which would otherwise become the fidelity of every
/// GPR `MOV` too. `semantics/x86/system_state.asem` routes all four. The
/// 386/486 test-register moves stay on the `MOV` row.
fn system_register_move_index(code: Code) -> Option<SemIndex> {
    let name = match code {
        Code::Mov_r32_cr | Code::Mov_r64_cr => "MOV_FROM_CR",
        Code::Mov_cr_r32 | Code::Mov_cr_r64 => "MOV_TO_CR",
        Code::Mov_r32_dr | Code::Mov_r64_dr => "MOV_FROM_DR",
        Code::Mov_dr_r32 | Code::Mov_dr_r64 => "MOV_TO_DR",
        _ => return None,
    };
    index_of(name)
}

fn code_has_simd_operand(code: Code) -> bool {
    code.op_code().op_kinds().iter().any(|kind| {
        matches!(
            kind,
            OpCodeOperandKind::xmm_or_mem
                | OpCodeOperandKind::xmm_reg
                | OpCodeOperandKind::xmm_rm
                | OpCodeOperandKind::xmm_vvvv
                | OpCodeOperandKind::xmmp3_vvvv
                | OpCodeOperandKind::xmm_is4
                | OpCodeOperandKind::xmm_is5
                | OpCodeOperandKind::ymm_or_mem
                | OpCodeOperandKind::ymm_reg
                | OpCodeOperandKind::ymm_rm
                | OpCodeOperandKind::ymm_vvvv
                | OpCodeOperandKind::ymm_is4
                | OpCodeOperandKind::ymm_is5
                | OpCodeOperandKind::zmm_or_mem
                | OpCodeOperandKind::zmm_reg
                | OpCodeOperandKind::zmm_rm
                | OpCodeOperandKind::zmm_vvvv
                | OpCodeOperandKind::zmmp3_vvvv
        )
    })
}

fn code_has_x87_operand(code: Code) -> bool {
    code.op_code()
        .op_kinds()
        .iter()
        .any(|kind| matches!(kind, OpCodeOperandKind::st0 | OpCodeOperandKind::sti_opcode))
}

fn code_has_tile_operand(code: Code) -> bool {
    code.op_code().op_kinds().iter().any(|kind| {
        matches!(
            kind,
            OpCodeOperandKind::tmm_reg | OpCodeOperandKind::tmm_rm | OpCodeOperandKind::tmm_vvvv
        )
    })
}

fn cpuid_is_base(feature: CpuidFeature) -> bool {
    matches!(
        feature,
        CpuidFeature::INTEL8086
            | CpuidFeature::INTEL8086_ONLY
            | CpuidFeature::INTEL186
            | CpuidFeature::INTEL286
            | CpuidFeature::INTEL286_ONLY
            | CpuidFeature::INTEL386
            | CpuidFeature::INTEL386_ONLY
            | CpuidFeature::INTEL386_A0_ONLY
            | CpuidFeature::INTEL486
            | CpuidFeature::INTEL486_A_ONLY
            | CpuidFeature::UMOV
            | CpuidFeature::X64
            | CpuidFeature::CMOV
            | CpuidFeature::CPUID
            | CpuidFeature::CX8
            | CpuidFeature::MULTIBYTENOP
    )
}

fn cpuid_is_sse(feature: CpuidFeature) -> bool {
    matches!(
        feature,
        CpuidFeature::SSE
            | CpuidFeature::SSE2
            | CpuidFeature::SSE3
            | CpuidFeature::SSE4_1
            | CpuidFeature::SSE4_2
            | CpuidFeature::SSE4A
            | CpuidFeature::SSSE3
            | CpuidFeature::FXSR
    )
}

fn cpuid_is_avx(feature: CpuidFeature) -> bool {
    matches!(
        feature,
        CpuidFeature::AVX
            | CpuidFeature::AVX2
            | CpuidFeature::F16C
            | CpuidFeature::FMA
            | CpuidFeature::AVX_VNNI
            | CpuidFeature::AVX_IFMA
            | CpuidFeature::AVX_NE_CONVERT
            | CpuidFeature::AVX_VNNI_INT8
            | CpuidFeature::AVX_VNNI_INT16
    )
}

fn cpuid_is_x87(feature: CpuidFeature) -> bool {
    matches!(
        feature,
        CpuidFeature::FPU
            | CpuidFeature::FPU287
            | CpuidFeature::FPU287XL_ONLY
            | CpuidFeature::FPU387
            | CpuidFeature::FPU387SL_ONLY
            | CpuidFeature::CYRIX_FPU
    )
}

fn cpuid_is_legacy_mmx(feature: CpuidFeature) -> bool {
    matches!(
        feature,
        CpuidFeature::MMX
            | CpuidFeature::D3NOW
            | CpuidFeature::D3NOWEXT
            | CpuidFeature::CYRIX_D3NOW
            | CpuidFeature::CYRIX_EMMI
    )
}

fn cpuid_is_crypto(feature: CpuidFeature) -> bool {
    matches!(
        feature,
        CpuidFeature::AES
            | CpuidFeature::GFNI
            | CpuidFeature::PCLMULQDQ
            | CpuidFeature::SHA
            | CpuidFeature::VAES
            | CpuidFeature::VPCLMULQDQ
            | CpuidFeature::KL
            | CpuidFeature::AESKLE
            | CpuidFeature::WIDE_KL
            | CpuidFeature::SHA512
            | CpuidFeature::SM3
            | CpuidFeature::SM4
            | CpuidFeature::PADLOCK_ACE
            | CpuidFeature::PADLOCK_PHE
            | CpuidFeature::PADLOCK_PMM
            | CpuidFeature::PADLOCK_RNG
            | CpuidFeature::PADLOCK_GMI
            | CpuidFeature::CENTAUR_AIS
            | CpuidFeature::RDRAND
            | CpuidFeature::RDSEED
    )
}

fn cpuid_is_tile(feature: CpuidFeature) -> bool {
    matches!(
        feature,
        CpuidFeature::AMX_BF16
            | CpuidFeature::AMX_TILE
            | CpuidFeature::AMX_INT8
            | CpuidFeature::AMX_FP16
            | CpuidFeature::AMX_COMPLEX
    )
}

fn append_mode_base_profiles(code: Code, profiles: &mut Vec<ArchitectureProfileId>) {
    let opcode = code.op_code();
    if opcode.mode64() {
        profiles.push(X86_PROFILE_BASELINE);
    }
    if opcode.mode16() || opcode.mode32() {
        profiles.push(X86_PROFILE_LEGACY_BASE);
    }
}

fn canonical_profiles(
    code: Code,
    mut profiles: Vec<ArchitectureProfileId>,
) -> Vec<ArchitectureProfileId> {
    profiles.sort_unstable();
    profiles.dedup();
    assert!(
        !profiles.is_empty(),
        "x86 decoder code {code:?} has no architecture profile"
    );
    for profile in &profiles {
        assert!(
            X86_MANIFEST.architecture_profile(*profile).is_some(),
            "x86 decoder code {code:?} references unknown architecture profile {profile:?}"
        );
    }
    profiles
}

/// Return this encoding's architecture-owned semantic-catalog profiles.
///
/// These selectors describe catalog membership, not the CPUID state enabled
/// for one decode. Membership may overlap: for example AES-NI is both fixed
/// width SSE and crypto, while VAES is both AVX/AVX-512 and crypto. Scalar VEX
/// forms such as BMI2 and AMX tile forms are deliberately not inferred to be
/// AVX merely from their prefix.
pub fn architecture_profiles_for_code(code: Code) -> Vec<ArchitectureProfileId> {
    let features = code.cpuid_features();
    let is_crypto = features.iter().copied().any(cpuid_is_crypto);
    let mut profiles = Vec::with_capacity(2);

    if code.encoding() == EncodingKind::MVEX {
        profiles.push(X86_PROFILE_MVEX);
    } else if code_has_tile_operand(code) || features.iter().copied().any(cpuid_is_tile) {
        profiles.push(X86_PROFILE_OTHER_EXTENSION);
    } else if code_has_x87_operand(code) || features.iter().copied().any(cpuid_is_x87) {
        profiles.push(X86_PROFILE_X87);
    } else if code_is_legacy_mmx(code)
        || code.encoding() == EncodingKind::D3NOW
        || features.iter().copied().any(cpuid_is_legacy_mmx)
    {
        profiles.push(X86_PROFILE_LEGACY_MMX);
    } else {
        match code.encoding() {
            EncodingKind::EVEX => profiles.push(X86_PROFILE_AVX512),
            EncodingKind::VEX
                if code_has_simd_operand(code) || features.iter().copied().any(cpuid_is_avx) =>
            {
                profiles.push(X86_PROFILE_AVX);
            }
            // XOP is an AMD vendor extension, while scalar VEX encodings such
            // as BMI2 are not members of the AVX semantic family.
            EncodingKind::VEX | EncodingKind::XOP => {
                profiles.push(X86_PROFILE_OTHER_EXTENSION);
            }
            EncodingKind::Legacy
                if code_has_simd_operand(code) || features.iter().copied().any(cpuid_is_sse) =>
            {
                profiles.push(X86_PROFILE_SSE);
            }
            EncodingKind::Legacy if is_crypto => {}
            EncodingKind::Legacy if features.iter().copied().all(cpuid_is_base) => {
                append_mode_base_profiles(code, &mut profiles);
            }
            _ => profiles.push(X86_PROFILE_OTHER_EXTENSION),
        }
    }

    if is_crypto {
        profiles.push(X86_PROFILE_CRYPTO);
    }
    if profiles.is_empty() {
        // This is reachable only for decoder sentinels with no admitted mode;
        // real catalog entries always acquire a mode or extension family.
        profiles.push(X86_PROFILE_OTHER_EXTENSION);
    }
    canonical_profiles(code, profiles)
}

/// AVX512-FP16 encodings whose program needs the vector length as a route
/// parameter: the narrowing conversions (KL is the *source* element count and
/// the destination register does not determine it) and `VFPCLASSPH` (a mask
/// destination). A `{1toN}` broadcast source reports only its element width,
/// so neither operand carries VL; the encoding identity does. They resolve to
/// `<MNEMONIC>_<VL>` rows generated from `semantics/x86/fp16.asem`.
fn fp16_vector_length_index(code: Code) -> Option<SemIndex> {
    let name = match code.mnemonic() {
        Mnemonic::Vcvtps2phx => "VCVTPS2PHX",
        Mnemonic::Vcvtpd2ph => "VCVTPD2PH",
        Mnemonic::Vcvtdq2ph => "VCVTDQ2PH",
        Mnemonic::Vcvtudq2ph => "VCVTUDQ2PH",
        Mnemonic::Vcvtqq2ph => "VCVTQQ2PH",
        Mnemonic::Vcvtuqq2ph => "VCVTUQQ2PH",
        Mnemonic::Vfpclassph => "VFPCLASSPH",
        _ => return None,
    };
    let vector_length = code
        .op_code()
        .op_kinds()
        .iter()
        .find_map(|kind| match kind {
            OpCodeOperandKind::xmm_or_mem => Some(128),
            OpCodeOperandKind::ymm_or_mem => Some(256),
            OpCodeOperandKind::zmm_or_mem => Some(512),
            _ => None,
        })?;
    index_of(&format!("{name}_{vector_length}"))
}

/// Resolve one iced encoding identity without fabricating an instruction.
///
/// Coverage tooling uses this to audit every decoder encoding. It shares the
/// exact canonicalization path with [`sem_index`], including condition-family
/// and string-instruction aliases.
pub fn sem_index_for_code(code: Code) -> Option<SemIndex> {
    if code_is_knc(code) {
        return knc_code_index(code);
    }
    if let Some(index) = vendor_code_index(code) {
        return Some(index);
    }
    if code_is_segment_stack_move(code) {
        return segment_stack_move_index(code);
    }
    if let Some(index) = system_register_move_index(code) {
        return Some(index);
    }
    if let Some(index) = fp16_vector_length_index(code) {
        return Some(index);
    }
    if let Some(index) = cyrix_pmulhrw_index(code) {
        return Some(index);
    }
    sem_index_from_decoder_metadata(
        code.mnemonic(),
        code.condition_code(),
        code.flow_control(),
        code_is_string(code),
        code_is_far_transfer(code),
    )
}

/// Knights Corner (Intel Xeon Phi x100) encodings: every MVEX code and the
/// KNC-only VEX mask/scalar map. They decode only under
/// [`IcedX86DecoderWithOptions::KNC`].
fn code_is_knc(code: Code) -> bool {
    code.encoding() == EncodingKind::MVEX || code.cpuid_features().contains(&CpuidFeature::KNC)
}

/// KNC rows are keyed by code family rather than by the shared mnemonic: an
/// MVEX `VADDPS` swizzles/up-converts its source, masks with a 16-bit `k`,
/// and has no `{z}`, and a KNC VEX `KAND` is not the AVX-512 `KANDW`, so
/// none of them may fall into the EVEX/VEX row of the same name. Every KNC
/// mnemonic resolves to its own `KNC_<MNEMONIC>` row.
fn knc_code_index(code: Code) -> Option<SemIndex> {
    index_of(&format!(
        "KNC_{}",
        format!("{:?}", code.mnemonic()).to_uppercase()
    ))
}

/// One real encoding in iced's generated decoder catalog.
///
/// This decoder-neutral snapshot lets coverage tooling audit mappings without
/// depending directly on iced's enum types.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderCatalogEntry {
    pub encoding: String,
    pub mnemonic: String,
    pub mode16: bool,
    pub mode32: bool,
    pub mode64: bool,
    /// Canonical architecture-owned semantic-catalog memberships. These are
    /// selectors, not decoder enable bits, and may overlap.
    pub profiles: Vec<ArchitectureProfileId>,
    pub flow: FlowClass,
    pub semantic_index: Option<SemIndex>,
    /// Why this encoding is refused before semantic emission, if it is —
    /// `unmodelled_encoding_reason`, the same answer resolution uses.
    pub unmodelled: Option<&'static str>,
    /// Every normalized register-vs-memory realization admitted by this
    /// encoding. These are decoder-form contracts, not an exhaustive set of
    /// immediate values or EVEX decorator combinations.
    pub operand_profiles: Vec<DecoderOperandProfile>,
}

/// Normalized operand shape exposed by the iced adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecoderOperandKind {
    Register,
    Immediate,
    Memory,
}

/// iced's architectural access role for one explicit operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecoderOperandAccess {
    None,
    Read,
    ConditionalRead,
    Write,
    ConditionalWrite,
    ReadWrite,
    ReadConditionalWrite,
    Address,
}

/// One concrete normalized operand in a decoder-form profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DecoderOperandProfileEntry {
    pub kind: DecoderOperandKind,
    pub bits: u16,
    pub access: DecoderOperandAccess,
    /// VSIB vector-index register width for a memory form.
    pub memory_index_width: Option<u16>,
}

/// One concrete choice of every explicit operand for an iced encoding.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DecoderOperandProfile {
    pub operands: Vec<DecoderOperandProfileEntry>,
    pub dominant_width: u16,
    pub has_predicate: bool,
    /// Concrete packed arrangement required by decoder metadata when the form
    /// uses a VSIB index. Other x86 vector forms remain width-driven.
    pub vector_shape: Option<(u16, u16)>,
    /// The encoding requires a non-K0 EVEX/MVEX write mask. Optional decorator
    /// variants are outside this representative form profile.
    pub has_write_mask: bool,
}

fn vsib_kind_shape(kind: OpCodeOperandKind) -> Option<(u16, u16)> {
    use OpCodeOperandKind::*;
    Some(match kind {
        mem_vsib32x => (32, 128),
        mem_vsib64x => (64, 128),
        mem_vsib32y => (32, 256),
        mem_vsib64y => (64, 256),
        mem_vsib32z => (32, 512),
        mem_vsib64z => (64, 512),
        _ => return Option::None,
    })
}

fn catalog_vsib_vector_shape(
    code: Code,
    operands: &[DecoderOperandProfileEntry],
) -> Option<(u16, u16)> {
    let (index_bits, index_width) = code
        .op_code()
        .op_kinds()
        .iter()
        .find_map(|&kind| vsib_kind_shape(kind))?;
    // A zero element size has no catalog shape; this answers `None` rather
    // than dividing by zero.
    let data_bits = Some(catalog_memory_bits(code)).filter(|&bits| bits != 0)?;
    let data_width = operands
        .iter()
        .filter(|operand| operand.kind == DecoderOperandKind::Register && operand.bits >= 128)
        .map(|operand| operand.bits)
        .max()?;
    let lanes = (index_width / index_bits).min(data_width / data_bits);
    (data_bits != 0 && lanes != 0).then_some((data_bits, lanes))
}

fn vsib_vector_shape(insn: &Instruction) -> Option<(u16, u16)> {
    if !insn.is_vsib() {
        return None;
    }
    let data_bits = u16::try_from(insn.memory_size().size().saturating_mul(8)).ok()?;
    let index_bits = if insn.is_vsib64() { 64 } else { 32 };
    let index_width = u16::try_from(insn.memory_index().size().saturating_mul(8)).ok()?;
    let data_width = (0..insn.op_count())
        .filter(|&index| insn.op_kind(index) == OpKind::Register)
        .filter_map(|index| u16::try_from(insn.op_register(index).size().saturating_mul(8)).ok())
        .filter(|&bits| bits >= 128)
        .max()?;
    let lanes = (index_width / index_bits).min(data_width / data_bits);
    (data_bits != 0 && lanes != 0).then_some((data_bits, lanes))
}

fn map_access(access: OpAccess) -> DecoderOperandAccess {
    match access {
        OpAccess::None => DecoderOperandAccess::None,
        OpAccess::Read => DecoderOperandAccess::Read,
        OpAccess::CondRead => DecoderOperandAccess::ConditionalRead,
        OpAccess::Write => DecoderOperandAccess::Write,
        OpAccess::CondWrite => DecoderOperandAccess::ConditionalWrite,
        OpAccess::ReadWrite => DecoderOperandAccess::ReadWrite,
        OpAccess::ReadCondWrite => DecoderOperandAccess::ReadConditionalWrite,
        OpAccess::NoMemAccess => DecoderOperandAccess::Address,
    }
}

fn catalog_operand_access(
    code: Code,
    index: usize,
    kind: DecoderOperandKind,
    reported: OpAccess,
) -> DecoderOperandAccess {
    if kind == DecoderOperandKind::Memory && has_mpx_mib(code) {
        return DecoderOperandAccess::Address;
    }
    // AMD INSERTQ preserves the destination bits outside the inserted field,
    // so operand 0 is architecturally read-modify-write. iced's synthetic
    // InstructionInfo query reports it as write-only for the immediate form;
    // retain the stronger semantic role in the exported decoder contract.
    if matches!(
        code.mnemonic(),
        Mnemonic::Insertq | Mnemonic::Rdsspq | Mnemonic::Rdsspd
    ) && index == 0
    {
        return DecoderOperandAccess::ReadWrite;
    }
    if index == 0 && matches!(code.mnemonic(), Mnemonic::Tileloadd | Mnemonic::Tileloaddt1) {
        // A resumed load preserves the destination rows preceding start_row.
        return DecoderOperandAccess::ReadWrite;
    }
    if kind == DecoderOperandKind::Immediate {
        DecoderOperandAccess::Read
    } else {
        map_access(reported)
    }
}

fn register_bits(kind: OpCodeOperandKind) -> Option<u16> {
    use OpCodeOperandKind::*;
    Some(match kind {
        r8_or_mem | r8_reg | r8_opcode | al | cl => 8,
        r16_or_mem | r16_reg | r16_reg_mem | r16_rm | r16_opcode | seg_reg | es | cs | ss | ds
        | fs | gs | ax | dx => 16,
        r32_or_mem | r32_or_mem_mpx | r32_reg | r32_reg_mem | r32_rm | r32_opcode | r32_vvvv
        | eax => 32,
        r64_or_mem | r64_or_mem_mpx | r64_reg | r64_reg_mem | r64_rm | r64_opcode | r64_vvvv
        | rax => 64,
        mm_or_mem | mm_reg | mm_rm | k_or_mem | k_reg | kp1_reg | k_rm | k_vvvv => 64,
        xmm_or_mem | xmm_reg | xmm_rm | xmm_vvvv | xmmp3_vvvv | xmm_is4 | xmm_is5 => 128,
        ymm_or_mem | ymm_reg | ymm_rm | ymm_vvvv | ymm_is4 | ymm_is5 => 256,
        zmm_or_mem | zmm_reg | zmm_rm | zmm_vvvv | zmmp3_vvvv => 512,
        st0 | sti_opcode => 80,
        bnd_or_mem_mpx | bnd_reg => 128,
        tmm_reg | tmm_rm | tmm_vvvv => 8192,
        cr_reg | dr_reg | tr_reg => 64,
        _ => return Option::None,
    })
}

fn immediate_bits(kind: OpCodeOperandKind) -> Option<u16> {
    use OpCodeOperandKind::*;
    Some(match kind {
        imm4_m2z => 4,
        imm8 | imm8_const_1 => 8,
        imm8sex16 => 16,
        imm8sex32 => 32,
        imm8sex64 => 64,
        imm16 => 16,
        imm32 => 32,
        imm32sex64 => 64,
        imm64 => 64,
        br16_1 | br16_2 | farbr2_2 => 16,
        br32_1 | br32_4 | brdisp_2 | brdisp_4 | farbr4_2 | xbegin_2 | xbegin_4 => 32,
        br64_1 | br64_4 => 64,
        _ => return Option::None,
    })
}

fn memory_only(kind: OpCodeOperandKind) -> bool {
    use OpCodeOperandKind::*;
    matches!(
        kind,
        mem_offs
            | mem
            | mem_mpx
            | mem_mib
            | mem_vsib32x
            | mem_vsib64x
            | mem_vsib32y
            | mem_vsib64y
            | mem_vsib32z
            | mem_vsib64z
            | seg_rSI
            | es_rDI
            | seg_rDI
            | seg_rBX_al
            | sibmem
            | r16_reg_mem
            | r32_reg_mem
            | r64_reg_mem
    )
}

fn register_or_memory(kind: OpCodeOperandKind) -> bool {
    use OpCodeOperandKind::*;
    matches!(
        kind,
        r8_or_mem
            | r16_or_mem
            | r32_or_mem
            | r32_or_mem_mpx
            | r64_or_mem
            | r64_or_mem_mpx
            | mm_or_mem
            | xmm_or_mem
            | ymm_or_mem
            | zmm_or_mem
            | bnd_or_mem_mpx
            | k_or_mem
    )
}

fn operand_alternatives(
    kind: OpCodeOperandKind,
    memory_bits: u16,
) -> Vec<DecoderOperandProfileEntry> {
    if let Some(bits) = immediate_bits(kind) {
        return vec![DecoderOperandProfileEntry {
            kind: DecoderOperandKind::Immediate,
            bits,
            access: DecoderOperandAccess::None,
            memory_index_width: None,
        }];
    }
    if register_or_memory(kind) {
        let register_bits = register_bits(kind).expect("r/m kind has a register width");
        return vec![
            DecoderOperandProfileEntry {
                kind: DecoderOperandKind::Register,
                bits: register_bits,
                access: DecoderOperandAccess::None,
                memory_index_width: None,
            },
            DecoderOperandProfileEntry {
                kind: DecoderOperandKind::Memory,
                // An r/m vector spelling can name a full physical register
                // while its memory realization has a narrower encoded storage
                // extent (`xmmm64`, `xmmm32`). Preserve those distinct decoder
                // contracts instead of inflating memory to the register width.
                bits: if memory_bits == 0 {
                    register_bits
                } else {
                    memory_bits
                },
                access: DecoderOperandAccess::None,
                memory_index_width: vsib_kind_shape(kind).map(|(_, width)| width),
            },
        ];
    }
    if memory_only(kind) {
        return vec![DecoderOperandProfileEntry {
            kind: DecoderOperandKind::Memory,
            bits: memory_bits.max(1),
            access: DecoderOperandAccess::None,
            memory_index_width: vsib_kind_shape(kind).map(|(_, width)| width),
        }];
    }
    vec![DecoderOperandProfileEntry {
        kind: DecoderOperandKind::Register,
        bits: register_bits(kind).unwrap_or(64),
        access: DecoderOperandAccess::None,
        memory_index_width: None,
    }]
}

fn representative_register(bits: u16, index: usize) -> Register {
    match (bits, index % 5) {
        (8, 0) => Register::AL,
        (8, 1) => Register::CL,
        (8, 2) => Register::DL,
        (8, 3) => Register::BL,
        (8, _) => Register::SPL,
        (16, 0) => Register::AX,
        (16, 1) => Register::CX,
        (16, 2) => Register::DX,
        (16, 3) => Register::BX,
        (16, _) => Register::SP,
        (32, 0) => Register::EAX,
        (32, 1) => Register::ECX,
        (32, 2) => Register::EDX,
        (32, 3) => Register::EBX,
        (32, _) => Register::ESP,
        (64, 0) => Register::RAX,
        (64, 1) => Register::RCX,
        (64, 2) => Register::RDX,
        (64, 3) => Register::RBX,
        (64, _) => Register::RSP,
        (80, 0) => Register::ST0,
        (80, 1) => Register::ST1,
        (80, 2) => Register::ST2,
        (80, 3) => Register::ST3,
        (80, _) => Register::ST4,
        (128, 0) => Register::XMM0,
        (128, 1) => Register::XMM1,
        (128, 2) => Register::XMM2,
        (128, 3) => Register::XMM3,
        (128, _) => Register::XMM4,
        (256, 0) => Register::YMM0,
        (256, 1) => Register::YMM1,
        (256, 2) => Register::YMM2,
        (256, 3) => Register::YMM3,
        (256, _) => Register::YMM4,
        (512, 0) => Register::ZMM0,
        (512, 1) => Register::ZMM1,
        (512, 2) => Register::ZMM2,
        (512, 3) => Register::ZMM3,
        (512, _) => Register::ZMM4,
        (8192, 0) => Register::TMM0,
        (8192, 1) => Register::TMM1,
        (8192, 2) => Register::TMM2,
        (8192, 3) => Register::TMM3,
        (8192, _) => Register::TMM4,
        _ => Register::RAX,
    }
}

/// The memory-operand size, in bits, of an encoding's representative form.
///
/// The MVEX (KNC) gathers, scatters and sparse prefetches (`*_mvt`) report
/// `MemorySize::Unknown`, because `MVEX.SSS` picks the up/down-conversion,
/// and with it the element size, per instruction. The catalog's
/// representative form is the no-conversion one (`SSS = 000`), whose element
/// is the instruction's own: 32 bits for `W0` (`dd`/`dps`), 64 for `W1`
/// (`dq`/`dpd`) (KNC ISA §2.2.2-2.2.3).
fn catalog_memory_bits(code: Code) -> u16 {
    let opcode = code.op_code();
    let bits = decoded_memory_bits(opcode.memory_size());
    if has_mpx_mib(code) {
        return 64;
    }
    if bits == 0
        && code.encoding() == EncodingKind::MVEX
        && opcode
            .op_kinds()
            .iter()
            .any(|&kind| vsib_kind_shape(kind).is_some())
    {
        return if opcode.w() == 1 { 64 } else { 32 };
    }
    bits
}

fn decoded_memory_bits(size: MemorySize) -> u16 {
    // Iced reports zero bytes for SIBMEM because TILECFG sets the accessed
    // extent. The operand contract describes the maximum palette-1 tile.
    if size == MemorySize::Tile {
        return 8192;
    }
    u16::try_from(size.size().saturating_mul(8)).unwrap_or(u16::MAX)
}

fn has_mpx_mib(code: Code) -> bool {
    matches!(code, Code::Bndldx_bnd_mib | Code::Bndstx_mib_bnd)
}

fn operand_profiles(code: Code) -> Vec<DecoderOperandProfile> {
    let opcode = code.op_code();
    let memory_bits = catalog_memory_bits(code);
    let mut profiles = vec![Vec::new()];
    for (index, &kind) in opcode
        .op_kinds()
        .iter()
        .take(opcode.op_count() as usize)
        .enumerate()
    {
        let mut alternatives = operand_alternatives(kind, memory_bits);
        if code == Code::Movsxd_r16_rm16
            && index == 1
            && let Some(&memory) = alternatives
                .iter()
                .find(|operand| operand.kind == DecoderOperandKind::Memory)
        {
            // Catalog both the Intel memory width and the AMD personality's
            // additional memory form. The register widths are identical.
            alternatives.push(DecoderOperandProfileEntry { bits: 32, ..memory });
        }
        let mut expanded = Vec::with_capacity(profiles.len().saturating_mul(alternatives.len()));
        for profile in profiles {
            for &alternative in &alternatives {
                let mut next = profile.clone();
                next.push(alternative);
                expanded.push(next);
            }
        }
        profiles = expanded;
    }
    if code_is_far_branch(code) {
        // The adapter presents the encoded selector as operand 1 (see
        // `IcedInsn::operand`).
        for profile in &mut profiles {
            profile.push(DecoderOperandProfileEntry {
                kind: DecoderOperandKind::Immediate,
                bits: 16,
                access: DecoderOperandAccess::None,
                memory_index_width: None,
            });
        }
    }
    let group = register_group(code);
    if let Some((operand, members)) = group {
        // The adapter appends the group's remaining members after iced's
        // operands (see `register_group`).
        for profile in &mut profiles {
            let member = profile[operand as usize];
            profile.extend((1..members).map(|_| member));
        }
    }
    let has_predicate = code.condition_code() != ConditionCode::None;
    let has_write_mask = opcode.require_op_mask_register();
    profiles
        .into_iter()
        .map(|mut operands| {
            let mut instruction = Instruction::default();
            instruction.set_code(code);
            for (index, operand) in operands.iter().enumerate().take(opcode.op_count() as usize) {
                let index = index as u32;
                match operand.kind {
                    DecoderOperandKind::Register => {
                        instruction.set_op_kind(index, OpKind::Register);
                        let register = match opcode.op_kind(index) {
                            OpCodeOperandKind::bnd_reg | OpCodeOperandKind::bnd_or_mem_mpx => {
                                if index == 0 {
                                    Register::BND0
                                } else {
                                    Register::BND1
                                }
                            }
                            _ => representative_register(operand.bits, index as usize),
                        };
                        instruction.set_op_register(index, register);
                    }
                    DecoderOperandKind::Immediate => {
                        instruction.set_op_kind(index, OpKind::Immediate8);
                    }
                    DecoderOperandKind::Memory => {
                        instruction.set_op_kind(index, OpKind::Memory);
                    }
                }
            }
            let mut factory = InstructionInfoFactory::new();
            let info = factory.info_options(
                &instruction,
                InstructionInfoOptions::NO_REGISTER_USAGE | InstructionInfoOptions::NO_MEMORY_USAGE,
            );
            for (index, operand) in operands.iter_mut().enumerate() {
                // iced reports `None` for encoded immediates because they do
                // not access register or memory state. The normalized decoder
                // contract records semantic operand roles, so immediates are
                // explicit read inputs. Appended register-group members share
                // the access of the operand iced decodes for the group.
                let iced_index = match group {
                    Some((group_operand, _)) if index >= opcode.op_count() as usize => {
                        group_operand
                    }
                    _ => index as u32,
                };
                operand.access =
                    catalog_operand_access(code, index, operand.kind, info.op_access(iced_index));
            }
            let dominant_width = stack_operand_size(code).unwrap_or_else(|| {
                if code == Code::Movsxd_r16_rm16 {
                    return operands[0].bits;
                }
                operands
                    .iter()
                    .find(|operand| operand.kind == DecoderOperandKind::Memory)
                    .map(|operand| operand.bits)
                    .or_else(|| operands.first().map(|operand| operand.bits))
                    .unwrap_or(64)
            });
            DecoderOperandProfile {
                vector_shape: catalog_vsib_vector_shape(code, &operands),
                has_write_mask,
                operands,
                dominant_width,
                has_predicate,
            }
        })
        .collect()
}

/// Enumerate the iced and supplemental encodings admitted by the adapter.
pub fn decoder_catalog() -> Vec<DecoderCatalogEntry> {
    Code::values()
        .filter_map(|code| {
            let mode16 = code_admitted_in_mode(code, 16);
            let mode32 = code_admitted_in_mode(code, 32);
            let mode64 = code_admitted_in_mode(code, 64);
            (mode16 || mode32 || mode64).then(|| DecoderCatalogEntry {
                encoding: format!("{code:?}"),
                mnemonic: format!("{:?}", code.mnemonic()).to_uppercase(),
                mode16,
                mode32,
                mode64,
                profiles: architecture_profiles_for_code(code),
                flow: map_flow(code.flow_control()),
                semantic_index: sem_index_for_code(code),
                unmodelled: unmodelled_encoding_reason(code),
                operand_profiles: operand_profiles(code),
            })
        })
        .chain(ApxOpcode::ALL.into_iter().map(|op| {
            let mnemonic = op.mnemonic();
            let is_jump = matches!(op, ApxOpcode::JumpAbsolute);
            let operand = DecoderOperandProfileEntry {
                kind: if is_jump {
                    DecoderOperandKind::Immediate
                } else {
                    DecoderOperandKind::Register
                },
                bits: op.width(),
                access: if op.is_pop() {
                    DecoderOperandAccess::Write
                } else {
                    DecoderOperandAccess::Read
                },
                memory_index_width: None,
            };
            DecoderCatalogEntry {
                encoding: op.decoder_name(),
                mnemonic: mnemonic.to_owned(),
                mode16: false,
                mode32: false,
                mode64: true,
                profiles: vec![X86_PROFILE_OTHER_EXTENSION],
                flow: op.flow(),
                semantic_index: index_of(op.semantic_row()),
                unmodelled: None,
                operand_profiles: vec![DecoderOperandProfile {
                    operands: vec![operand; op.operand_count()],
                    dominant_width: op.width(),
                    has_predicate: false,
                    vector_shape: None,
                    has_write_mask: false,
                }],
            }
        }))
        .chain(apx_alu::catalog())
        .chain(apx_bmi::catalog())
        .chain(apx_conditional::catalog())
        .chain(apx_memory::catalog())
        .chain(apx_amx::catalog())
        .chain(apx_cmpccxadd::catalog())
        .chain(apx_kmov::catalog())
        .chain(msr::catalog())
        .collect()
}

/// Enumerate exactly the decoder encodings admitted by one architecture
/// profile selector.
///
/// Unknown manifest-local ids are rejected explicitly. Results preserve catalog
/// order, with supplemental encodings following the iced encodings.
pub fn decoder_catalog_for_profile(
    profile: ArchitectureProfileId,
) -> Option<Vec<DecoderCatalogEntry>> {
    X86_MANIFEST.architecture_profile(profile)?;
    Some(
        decoder_catalog()
            .into_iter()
            .filter(|entry| entry.profiles.binary_search(&profile).is_ok())
            .collect(),
    )
}

/// The Cyrix EMMI `0F 59` PMULHRW shares its mnemonic with the 3DNow!
/// `0F 0F /r B7` PMULHRW but rounds and scales differently (Application Note
/// 108: bits 30..15 of `a*b + 4000h`), so it has its own row.
fn cyrix_pmulhrw_index(code: Code) -> Option<SemIndex> {
    (code == Code::Pmulhrw_mm_mmm64)
        .then(|| index_of("PMULHRW_CYRIX"))
        .flatten()
}

/// Why this encoding has no program to lift it, if it has none.
///
/// This is the single answer to "may this encoding be lifted", and both callers
/// take it from here: [`sem_index`] refuses when it is `Some`, and the decoder
/// catalog publishes the encoding as `explicit_unsupported` carrying this exact
/// reason. Nothing else decides it, because when two things decided it they
/// disagreed in both directions — the catalog published `ENTER` at every stack
/// size as `implemented` while lifting produced 64-bit addresses in real mode,
/// and it published all 31 admitted legacy-MMX encodings as `absent` while
/// lifting ran a real program for each.
///
/// A runtime form table would subsume most of this: nearly every entry is an
/// encoding whose `.asem` unit declares no `form` for it. Until there is one,
/// the modules that have stated what they do not cover get it honoured.
pub(crate) fn unmodelled_encoding_reason(code: Code) -> Option<&'static str> {
    // Every legacy-MMX encoding (an `mm` operand, EMMS or FEMMS) lifts through
    // `mmx.asem`, which owns the MMX/x87 alias state for all of them.
    // `sem_index` resolves by mnemonic and most MMX mnemonics are shared with
    // an SSE2 row whose program is 128-bit; `programs::mmx_program_for` routes
    // every instruction with an MMX register operand away from those programs
    // (the fuzzer once found `Paddq_mm_mmm64` lifting through the XMM program)
    // and refuses rather than falls back for a row with no MMX program.
    //
    // iced decodes these KNC opcodes (`MVEX_Undoc_*`, `VEX_KNC_Undoc_*`) from
    // observed hardware behaviour, but neither the Intel Xeon Phi Coprocessor
    // ISA Reference Manual (327364-001) nor any other public source assigns
    // them an instruction (sandpile.org's K1OM opcode maps list the same slots
    // as "UNDOCUMENTED"): there is no specification to model. They are
    // reserved encodings, not gaps, and the coverage export classifies them
    // by this reason.
    if code_is_knc(code) && code.mnemonic() == Mnemonic::Undoc {
        return Some("undocumented_reserved_encoding");
    }
    // iced's pseudo-codes are assembler directives and the decoder's
    // "no instruction here" sentinel, not instructions: `DeclareByte`/`Word`/
    // `Dword`/`Qword` are `db`/`dw`/`dd`/`dq` data, `Zero_bytes` is the
    // zero-length placeholder, and `INVALID` is what an undecodable byte
    // sequence becomes. There is nothing to execute, so nothing to lift; the
    // coverage export classifies them by this reason instead of as gaps.
    if code_is_pseudo_instruction(code) {
        return Some("not_an_instruction");
    }
    None
}

fn code_is_pseudo_instruction(code: Code) -> bool {
    matches!(
        code,
        Code::INVALID
            | Code::DeclareByte
            | Code::DeclareWord
            | Code::DeclareDword
            | Code::DeclareQword
            | Code::Zero_bytes
    )
}

/// Vendor and obsolete encodings whose semantic row is not their iced
/// mnemonic.
///
/// * `UMOV` (386/486 `0F 10`-`0F 13`) is the ICE "user move": an ICE bond-out
///   part in HALT mode uses it to reach user memory instead of ICE host
///   memory. "If UMOV is executed by a user program, it will appear it is an
///   alias for MOV" (R. Collins, rcollins.org/secrets/opcodes/UMOV.html), with
///   MOV's operand forms, so it is the `MOV` row. The ICE address-space split
///   does not exist outside a bond-out part.
/// * `LOADALL` is two different instructions under one iced mnemonic: the
///   80286 `0F 05` fixed-table form and the 80386 `0F 07` ES:EDI form.
/// * iced spells the Cyrix reserved FPU opcodes and the Zhaoxin
///   REP MONTMUL2 (`F3 0F A6 F0`) / REP XMODEXP (`F3 0F A6 F8`) all `UNDOC`.
/// * The PadLock/GMI codes are keyed by `Code` so that none of their
///   mnemonics can be mangled by the string-instruction suffix folding.
/// * 8086 `POP CS` (`Popw_CS`, only from [`IcedX86DecoderWithOptions::POP_CS`])
///   shares the `POP` mnemonic but is a far transfer, not a segment load.
fn vendor_code_index(code: Code) -> Option<SemIndex> {
    let name = match code {
        Code::Umov_rm8_r8
        | Code::Umov_rm16_r16
        | Code::Umov_rm32_r32
        | Code::Umov_r8_rm8
        | Code::Umov_r16_rm16
        | Code::Umov_r32_rm32 => "MOV",
        Code::Loadall286 => "LOADALL286",
        Code::Loadall386 => "LOADALL386",
        Code::Popw_CS => "POP_CS",
        Code::Cyrix_D9D7
        | Code::Cyrix_D9E2
        | Code::Cyrix_D9E7
        | Code::Cyrix_DED8
        | Code::Cyrix_DEDA
        | Code::Cyrix_DEDC
        | Code::Cyrix_DEDD
        | Code::Cyrix_DEDE => "CYRIX_UNDOC_FPU",
        Code::Via_undoc_F30FA6F0_16 | Code::Via_undoc_F30FA6F0_32 | Code::Via_undoc_F30FA6F0_64 => {
            "MONTMUL2"
        }
        Code::Via_undoc_F30FA6F8_16 | Code::Via_undoc_F30FA6F8_32 | Code::Via_undoc_F30FA6F8_64 => {
            "XMODEXP"
        }
        Code::Xstore_16 | Code::Xstore_32 | Code::Xstore_64 => "XSTORE",
        Code::Xstore_alt_16 | Code::Xstore_alt_32 | Code::Xstore_alt_64 => "XSTORE_ALT",
        Code::Xcryptecb_16 | Code::Xcryptecb_32 | Code::Xcryptecb_64 => "XCRYPTECB",
        Code::Xcryptcbc_16 | Code::Xcryptcbc_32 | Code::Xcryptcbc_64 => "XCRYPTCBC",
        Code::Xcryptctr_16 | Code::Xcryptctr_32 | Code::Xcryptctr_64 => "XCRYPTCTR",
        Code::Xcryptcfb_16 | Code::Xcryptcfb_32 | Code::Xcryptcfb_64 => "XCRYPTCFB",
        Code::Xcryptofb_16 | Code::Xcryptofb_32 | Code::Xcryptofb_64 => "XCRYPTOFB",
        Code::Xsha1_16 | Code::Xsha1_32 | Code::Xsha1_64 => "XSHA1",
        Code::Xsha256_16 | Code::Xsha256_32 | Code::Xsha256_64 => "XSHA256",
        Code::Xsha512_16 | Code::Xsha512_32 | Code::Xsha512_64 => "XSHA512",
        Code::Xsha512_alt_16 | Code::Xsha512_alt_32 | Code::Xsha512_alt_64 => "XSHA512_ALT",
        Code::Montmul_16 | Code::Montmul_32 | Code::Montmul_64 => "MONTMUL",
        Code::Ccs_hash_16 | Code::Ccs_hash_32 | Code::Ccs_hash_64 => "CCS_HASH",
        Code::Ccs_encrypt_16 | Code::Ccs_encrypt_32 | Code::Ccs_encrypt_64 => "CCS_ENCRYPT",
        _ => return None,
    };
    index_of(name)
}

/// The semantic row that lifts a native iced instruction, if any. When the
/// adapter decoded the bytes, [`IcedInsn::semantic_index`] also accounts for
/// MPX validation that depends on execution state.
///
/// A decoded [`Code::INVALID`] is the #UD instruction the decoder builds for a
/// complete encoding that does not exist ([`IcedInsn::is_undefined_opcode`]).
/// It lifts through the `UD2` row, whose program is exactly the #UD trap.
pub fn sem_index(insn: &Instruction) -> Option<SemIndex> {
    if insn.code() == Code::INVALID {
        return index_of("UD2");
    }
    // Intel SDM Vol. 2B, PREFETCHh: the instruction-prefetch encodings are NOPs
    // unless they use RIP-relative addressing in 64-bit mode. The decoder's
    // opcode table names both encodings even for other memory addresses.
    // The address-size override truncates the relative address to 32 bits.
    if matches!(insn.code(), Code::Prefetchit0_m8 | Code::Prefetchit1_m8)
        && !insn.is_ip_rel_memory_operand()
    {
        return index_of("RESERVEDNOP");
    }
    // [`sem_index_for_code`] deliberately keeps resolving the refused encodings:
    // it answers "which semantic row does this encoding correspond to", which is
    // what the coverage catalog annotates an unsupported entry with. This
    // answers "which program may lift this instruction", and for those there is
    // none.
    if unmodelled_encoding_reason(insn.code()).is_some() {
        return None;
    }
    if let Some(index) = vendor_code_index(insn.code()) {
        return Some(index);
    }
    if code_is_knc(insn.code()) {
        return knc_code_index(insn.code());
    }
    if code_is_segment_stack_move(insn.code()) {
        return segment_stack_move_index(insn.code());
    }
    if let Some(index) = system_register_move_index(insn.code()) {
        return Some(index);
    }
    if let Some(index) = fp16_vector_length_index(insn.code()) {
        return Some(index);
    }
    if let Some(index) = cyrix_pmulhrw_index(insn.code()) {
        return Some(index);
    }
    sem_index_from_decoder_metadata(
        insn.mnemonic(),
        insn.condition_code(),
        insn.flow_control(),
        is_string_op(insn),
        code_is_far_transfer(insn.code()),
    )
}

/// Whether the instruction has an implicit string memory operand (SI/DI).
fn is_string_op(insn: &Instruction) -> bool {
    (0..insn.op_count()).any(|i| {
        matches!(
            insn.op_kind(i),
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
    })
}

/// Address size of a string instruction, named by its implicit DS:rSI or
/// ES:rDI operand. MASKMOVQ/MASKMOVDQU's DS:rDI operand is deliberately not
/// matched: their program addresses through the operand's effective address at
/// the mode width rather than stepping pointer registers.
fn string_address_bits(insn: &Instruction) -> Option<u16> {
    (0..insn.op_count()).find_map(|i| match insn.op_kind(i) {
        OpKind::MemorySegSI | OpKind::MemoryESDI => Some(16),
        OpKind::MemorySegESI | OpKind::MemoryESEDI => Some(32),
        OpKind::MemorySegRSI | OpKind::MemoryESRDI => Some(64),
        _ => None,
    })
}

// ───────────────────────── operand conversion ─────────────────────────

fn decoded_immediate(value: u64, bits: u16) -> Result<OperandView, DecodedImmediateError> {
    // iced exposes sign-extending immediate forms as a sign-extended `u64`.
    // Their declared operand width is authoritative, so canonicalize the
    // redundant extension rather than treating it as payload above that width.
    let canonical = if bits == 64 {
        value
    } else {
        value & ((1_u64 << bits) - 1)
    };
    DecodedImmediate::try_from_u64(canonical, bits).map(OperandView::Immediate)
}

/// The register operand `i` names, as the instruction architecturally uses it.
///
/// ARPL is a 16-bit operation whatever the operand-size attribute (the SDM lists
/// only `ARPL r/m16, r16`). iced spells the operand-size-32 identity
/// `Arpl_r32m16_r32` with 32-bit registers, but the instruction reads and
/// writes only their low 16 bits: presenting EAX would make the destination
/// write a 32-bit one, which zero-extends and replaces bits 16-31.
fn decoded_register(insn: &Instruction, i: u32) -> Register {
    let register = insn.op_register(i);
    if insn.code() == Code::Arpl_r32m16_r32 && register.is_gpr32() {
        return Register::AX + (register as u32 - Register::EAX as u32);
    }
    if let Some((operand, members)) = register_group(insn.code())
        && operand == i
    {
        return register_group_member(insn, operand, members, 0);
    }
    register
}

fn convert_operand(insn: &Instruction, i: u32) -> Result<OperandView, DecodedImmediateError> {
    Ok(match insn.op_kind(i) {
        OpKind::Register => OperandView::Register(map_reg(decoded_register(insn, i))),
        OpKind::Memory => OperandView::Memory(convert_memory(insn)),
        kind @ (OpKind::MemorySegSI
        | OpKind::MemorySegESI
        | OpKind::MemorySegRSI
        | OpKind::MemorySegDI
        | OpKind::MemorySegEDI
        | OpKind::MemorySegRDI
        | OpKind::MemoryESDI
        | OpKind::MemoryESEDI
        | OpKind::MemoryESRDI) => OperandView::Memory(convert_string_memory(insn, kind)),
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
            return decoded_immediate(insn.near_branch_target(), 64);
        }
        OpKind::FarBranch16 => return decoded_immediate(u64::from(insn.far_branch16()), 16),
        OpKind::FarBranch32 => return decoded_immediate(u64::from(insn.far_branch32()), 32),
        OpKind::Immediate8
        | OpKind::Immediate8_2nd
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate64
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64
        | OpKind::Immediate32to64 => {
            return decoded_immediate(insn.immediate(i), operand_bits(insn, i));
        }
    })
}

/// Normalize iced's implicit string operands without asking its immediate API
/// to interpret a non-immediate `OpKind` (which panics). Source operands retain
/// the decoded segment override; the architectural destination is always ES.
fn convert_string_memory(insn: &Instruction, kind: OpKind) -> MemoryView {
    let (base, segment) = match kind {
        OpKind::MemorySegSI => (Register::SI, map_segment(insn.memory_segment())),
        OpKind::MemorySegESI => (Register::ESI, map_segment(insn.memory_segment())),
        OpKind::MemorySegRSI => (Register::RSI, map_segment(insn.memory_segment())),
        OpKind::MemorySegDI => (Register::DI, map_segment(insn.memory_segment())),
        OpKind::MemorySegEDI => (Register::EDI, map_segment(insn.memory_segment())),
        OpKind::MemorySegRDI => (Register::RDI, map_segment(insn.memory_segment())),
        OpKind::MemoryESDI => (Register::DI, Some(Segment::Es)),
        OpKind::MemoryESEDI => (Register::EDI, Some(Segment::Es)),
        OpKind::MemoryESRDI => (Register::RDI, Some(Segment::Es)),
        _ => unreachable!("caller admits only iced string-memory operand kinds"),
    };
    MemoryView {
        base: Some(map_reg(base)),
        index: None,
        index_signed: false,
        displacement: 0,
        size_bits: (insn.memory_size().size() * 8) as u16,
        segment,
        writeback: Writeback::None,
        space: AddrSpace::Data,
    }
}

/// Width of operand `i` in bits.
fn operand_bits(insn: &Instruction, i: u32) -> u16 {
    match insn.op_kind(i) {
        OpKind::Register => (decoded_register(insn, i).size() * 8) as u16,
        OpKind::Memory
        | OpKind::MemorySegSI
        | OpKind::MemorySegESI
        | OpKind::MemorySegRSI
        | OpKind::MemorySegDI
        | OpKind::MemorySegEDI
        | OpKind::MemorySegRDI
        | OpKind::MemoryESDI
        | OpKind::MemoryESEDI
        | OpKind::MemoryESRDI => (insn.memory_size().size() * 8) as u16,
        OpKind::Immediate8 | OpKind::Immediate8_2nd => 8,
        OpKind::Immediate16 => 16,
        OpKind::Immediate32 | OpKind::Immediate8to32 => 32,
        OpKind::Immediate64 | OpKind::Immediate8to64 | OpKind::Immediate32to64 => 64,
        OpKind::Immediate8to16 => 16,
        _ => 64,
    }
}

fn convert_memory(insn: &Instruction) -> MemoryView {
    // Data width of the access. iced reports `MemorySize::Unknown` (size 0) for
    // an address-only operand — `LEA`, `PREFETCH*`, branch hints — which perform
    // no sized load/store. Such an operand still has a well-defined *address*
    // width, so fall back to the addressing registers' width (the pointer size),
    // defaulting to 64. This keeps operand validation and the effective-address
    // computation coherent instead of rejecting the instruction outright.
    let mpx_mib = has_mpx_mib(insn.code());
    let size = insn.memory_size();
    let size_bits = match decoded_memory_bits(size) {
        0 if mpx_mib => match insn.code_size() {
            iced_x86::CodeSize::Code16 | iced_x86::CodeSize::Code32 => 32,
            _ => 64,
        },
        0 => {
            let base_w = reg_opt(insn.memory_base()).map_or(0, |r| r.bits);
            let index_w = reg_opt(insn.memory_index()).map_or(0, |r| r.bits);
            match base_w.max(index_w) {
                0 => 64,
                w => w,
            }
        }
        bits => bits,
    };
    // These programs use the decoded segment to distinguish noncanonical
    // #SS from #GP. In 64-bit mode, CS/DS/ES/SS overrides are ignored.
    let use_default_long_segment = matches!(size, MemorySize::Tile | MemorySize::Tilecfg)
        || (insn.code_size() == iced_x86::CodeSize::Code64
            && (matches!(size, MemorySize::Xsave | MemorySize::Xsave64)
                || matches!(
                    insn.mnemonic(),
                    Mnemonic::Movdiri | Mnemonic::Movdir64b | Mnemonic::Enqcmd | Mnemonic::Enqcmds
                )));
    let segment = match (use_default_long_segment, insn.segment_prefix()) {
        (true, Register::CS | Register::DS | Register::ES | Register::SS) => {
            match insn.memory_base() {
                Register::RSP | Register::RBP | Register::ESP | Register::EBP => Register::SS,
                _ => Register::DS,
            }
        }
        _ => insn.memory_segment(),
    };
    // RIP-relative resolves to an absolute address.
    if insn.is_ip_rel_memory_operand() {
        return MemoryView {
            base: None,
            index: None,
            index_signed: false,
            displacement: insn.ip_rel_memory_address() as i64,
            size_bits,
            segment: map_segment(segment),
            writeback: Writeback::None,
            space: AddrSpace::Data,
        };
    }
    let base = reg_opt(insn.memory_base());
    let index = reg_opt(insn.memory_index()).map(|r| (r, insn.memory_index_scale() as u8));
    // Intel MPX MIB has two independent inputs: the linear address of the
    // pointer slot and the unscaled index register's pointer value. An absent
    // base makes the pointer slot offset zero, even if a displacement was
    // encoded. Keep the index for the DSL's raw memory_index expression.
    let displacement = if mpx_mib && base.is_none() {
        0
    } else {
        insn.memory_displacement64() as i64
    };
    MemoryView {
        base,
        index,
        index_signed: false,
        displacement,
        size_bits,
        segment: map_segment(segment),
        writeback: Writeback::None,
        space: AddrSpace::Data,
    }
}

fn reg_opt(reg: Register) -> Option<RegisterDesc> {
    if reg == Register::None {
        None
    } else {
        Some(map_reg(reg))
    }
}

/// Map an iced register to a neutral [`RegisterDesc`], matching the crate's cid
/// layout (GPR `full - RAX`; vector at `VEC_BASE`).
fn map_reg(reg: Register) -> RegisterDesc {
    let bits = (reg.size() * 8) as u16;
    if reg.is_gpr() {
        let full = reg.full_register();
        let cid = (full as u32).wrapping_sub(Register::RAX as u32);
        let offset = if matches!(
            reg,
            Register::AH | Register::BH | Register::CH | Register::DH
        ) {
            8
        } else {
            0
        };
        RegisterDesc::new(
            RegisterId::physical(cid, regmap::ARCH).at_offset(offset),
            bits,
        )
    } else if reg.is_xmm() || reg.is_ymm() || reg.is_zmm() {
        let full = reg.full_register();
        let cid = regmap::VEC_BASE + (full as u32).wrapping_sub(Register::ZMM0 as u32);
        RegisterDesc::physical(cid, regmap::ARCH, bits)
    } else if (Register::ST0 as u32..=Register::ST7 as u32).contains(&(reg as u32)) {
        // x87 stack register `ST(i)` → the ST bank at its syntactic index.
        let cid = regmap::ST_BASE + (reg as u32 - Register::ST0 as u32);
        RegisterDesc::physical(cid, regmap::ARCH, 80)
    } else if (Register::K0 as u32..=Register::K7 as u32).contains(&(reg as u32)) {
        // AVX-512 opmask `k0`..`k7`.
        let cid = regmap::K_BASE + (reg as u32 - Register::K0 as u32);
        RegisterDesc::physical(cid, regmap::ARCH, 64)
    } else if (Register::TMM0 as u32..=Register::TMM7 as u32).contains(&(reg as u32)) {
        // AMX tile `tmm0`..`tmm7` — a 2-D register, sized to the 1 KiB maximum.
        let cid = regmap::TMM_BASE + (reg as u32 - Register::TMM0 as u32);
        RegisterDesc::physical(cid, regmap::ARCH, 8192)
    } else if (Register::MM0 as u32..=Register::MM7 as u32).contains(&(reg as u32)) {
        // Preserve MMX identity even though the legacy MMX/x87 alias profile is
        // intentionally unsupported. The lift preflight rejects these operands
        // before emitter mutation; mapping them onto XMM would be unsound.
        let cid = regmap::MMX_BASE + (reg as u32 - Register::MM0 as u32);
        RegisterDesc::physical(cid, regmap::ARCH, 64)
    } else if (Register::CR0 as u32..=Register::CR15 as u32).contains(&(reg as u32)) {
        let cid = regmap::CR_BASE + (reg as u32 - Register::CR0 as u32);
        regmap::system(cid, bits.max(32))
    } else if (Register::DR0 as u32..=Register::DR15 as u32).contains(&(reg as u32)) {
        let cid = regmap::DR_BASE + (reg as u32 - Register::DR0 as u32);
        regmap::system(cid, bits.max(32))
    } else if (Register::BND0 as u32..=Register::BND3 as u32).contains(&(reg as u32)) {
        let cid = regmap::BND_BASE + (reg as u32 - Register::BND0 as u32);
        regmap::system(cid, 128)
    } else if (Register::ES as u32..=Register::GS as u32).contains(&(reg as u32)) {
        let cid = regmap::SEG_BASE + (reg as u32 - Register::ES as u32);
        regmap::system(cid, 16)
    } else {
        // Segment/IP/other — a distinct sentinel bank so it doesn't alias a GPR.
        RegisterDesc::physical(0xFF00 + reg as u32, regmap::ARCH, bits.max(16))
    }
}

fn map_segment(seg: Register) -> Option<Segment> {
    match seg {
        Register::ES => Some(Segment::Es),
        Register::CS => Some(Segment::Cs),
        Register::SS => Some(Segment::Ss),
        Register::DS => Some(Segment::Ds),
        Register::FS => Some(Segment::Fs),
        Register::GS => Some(Segment::Gs),
        _ => None,
    }
}

/// The documented segment of the guest offsets an instruction takes from a
/// general register rather than a decoded memory operand (and of pointers it
/// loads through them); see [`InsnView::implicit_address_segment`]. `None`:
/// the instruction has no such offsets, or the register holds a linear or
/// physical address (INVLPGA/INVLPGB, PVALIDATE/RMP*, GETSEC, 80286 LOADALL).
///
/// * ES, overrides ignored: VIA PadLock (Programming Guide rev 1.66: XSTORE
///   "always relative to the segment specified in ES, and any segment prefix
///   on the instruction will be ignored"; every REP XCRYPT and REP XSHA pointer
///   "always relative to the segment specified in ES"; REP MONTMUL "All
///   addresses assume the ES segment selector, which may not be overridden")
///   and Zhaoxin (Padlock Instruction Set Reference: every XSTORE, REP XRNG2,
///   XCRYPT, XSHA, MONTMUL2 and XMODEXP pointer "Assumes ES segment"). The GMI
///   manual gives no segment for CCS_HASH/CCS_ENCRYPT, whose register
///   interface is the PadLock XSHA/XCRYPT one; they follow the same rule.
///   MOVDIR64B, ENQCMD, ENQCMDS (SDM: the destination register is "an offset
///   into the ES segment", which "cannot be overridden"). 80386 LOADALL reads
///   its table at ES:EDI.
/// * DS, overrides honored: MONITOR, UMONITOR (SDM: "By default, the DS
///   segment is used ... Segment overrides can be used"), MONITORX and CLZERO
///   (AMD APM: DS:rAX, segment override allowed).
/// * DS, overrides ignored: ENCLS/ENCLU/ENCLV (SDM: "The DS segment is used to
///   create linear addresses. Segment override prefixes ... are ignored").
fn implicit_address_segment(insn: &Instruction) -> Option<Segment> {
    let overridable = |default| map_segment(insn.segment_prefix()).or(Some(default));
    match insn.code() {
        Code::Xstore_16
        | Code::Xstore_32
        | Code::Xstore_64
        | Code::Xstore_alt_16
        | Code::Xstore_alt_32
        | Code::Xstore_alt_64
        | Code::Xcryptecb_16
        | Code::Xcryptecb_32
        | Code::Xcryptecb_64
        | Code::Xcryptcbc_16
        | Code::Xcryptcbc_32
        | Code::Xcryptcbc_64
        | Code::Xcryptctr_16
        | Code::Xcryptctr_32
        | Code::Xcryptctr_64
        | Code::Xcryptcfb_16
        | Code::Xcryptcfb_32
        | Code::Xcryptcfb_64
        | Code::Xcryptofb_16
        | Code::Xcryptofb_32
        | Code::Xcryptofb_64
        | Code::Xsha1_16
        | Code::Xsha1_32
        | Code::Xsha1_64
        | Code::Xsha256_16
        | Code::Xsha256_32
        | Code::Xsha256_64
        | Code::Xsha512_16
        | Code::Xsha512_32
        | Code::Xsha512_64
        | Code::Xsha512_alt_16
        | Code::Xsha512_alt_32
        | Code::Xsha512_alt_64
        | Code::Montmul_16
        | Code::Montmul_32
        | Code::Montmul_64
        | Code::Via_undoc_F30FA6F0_16
        | Code::Via_undoc_F30FA6F0_32
        | Code::Via_undoc_F30FA6F0_64
        | Code::Via_undoc_F30FA6F8_16
        | Code::Via_undoc_F30FA6F8_32
        | Code::Via_undoc_F30FA6F8_64
        | Code::Ccs_hash_16
        | Code::Ccs_hash_32
        | Code::Ccs_hash_64
        | Code::Ccs_encrypt_16
        | Code::Ccs_encrypt_32
        | Code::Ccs_encrypt_64
        | Code::Movdir64b_r16_m512
        | Code::Movdir64b_r32_m512
        | Code::Movdir64b_r64_m512
        | Code::Enqcmd_r16_m512
        | Code::Enqcmd_r32_m512
        | Code::Enqcmd_r64_m512
        | Code::Enqcmds_r16_m512
        | Code::Enqcmds_r32_m512
        | Code::Enqcmds_r64_m512
        | Code::Loadall386 => Some(Segment::Es),
        Code::Monitorw
        | Code::Monitord
        | Code::Monitorq
        | Code::Monitorxw
        | Code::Monitorxd
        | Code::Monitorxq
        | Code::Umonitor_r16
        | Code::Umonitor_r32
        | Code::Umonitor_r64
        | Code::Clzerow
        | Code::Clzerod
        | Code::Clzeroq => overridable(Segment::Ds),
        Code::Encls | Code::Enclu | Code::Enclv => Some(Segment::Ds),
        _ => None,
    }
}

fn map_flow(fc: FlowControl) -> FlowClass {
    match fc {
        FlowControl::Next => FlowClass::Sequential,
        FlowControl::UnconditionalBranch => FlowClass::UnconditionalBranch,
        FlowControl::ConditionalBranch => FlowClass::ConditionalBranch,
        FlowControl::Call => FlowClass::Call,
        FlowControl::IndirectCall => FlowClass::IndirectCall,
        FlowControl::IndirectBranch => FlowClass::IndirectBranch,
        FlowControl::Return => FlowClass::Return,
        FlowControl::Interrupt => FlowClass::Interrupt,
        FlowControl::Exception => FlowClass::Exception,
        _ => FlowClass::Sequential,
    }
}

fn map_condition(cc: ConditionCode) -> Option<Cond> {
    Some(match cc {
        ConditionCode::None => return None,
        ConditionCode::o => Cond::Ovf,
        ConditionCode::no => Cond::NoOvf,
        ConditionCode::b => Cond::ULt,
        ConditionCode::ae => Cond::UGe,
        ConditionCode::e => Cond::Eq,
        ConditionCode::ne => Cond::Ne,
        ConditionCode::be => Cond::ULe,
        ConditionCode::a => Cond::UGt,
        ConditionCode::s => Cond::Neg,
        ConditionCode::ns => Cond::Pos,
        ConditionCode::p => Cond::ParityEven,
        ConditionCode::np => Cond::ParityOdd,
        ConditionCode::l => Cond::SLt,
        ConditionCode::ge => Cond::SGe,
        ConditionCode::le => Cond::SLe,
        ConditionCode::g => Cond::SGt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::{DecodeContext, EnabledFeatures, ResourceLimits};

    fn context() -> DecodeContext<NoDecodeState> {
        DecodeContext::for_manifest(
            &crate::x86::X86_MANIFEST,
            crate::x86::LONG64,
            EnabledFeatures::try_from_iter(
                (0..crate::x86::X86_MANIFEST.extensions.len()).map(|id| {
                    architectura_core::DecodeFeature(
                        u16::try_from(id).expect("test manifest is small"),
                    )
                }),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    /// The GPR an operand names (register or memory base/index), for the
    /// APX EVEX tests: `Reg(cid)`, `Base(cid)`, `Index(cid)`.
    #[derive(Debug, PartialEq)]
    enum Gpr {
        Reg(u32),
        Base(u32),
        Index(u32),
    }

    fn gprs(instruction: &IcedInsn) -> Vec<Gpr> {
        let mut out = Vec::new();
        for index in 0..instruction.operand_count() {
            match instruction.operand(index) {
                OperandView::Register(register) if register.id.cid < 32 => {
                    out.push(Gpr::Reg(register.id.cid));
                }
                OperandView::Memory(memory) => {
                    out.extend(memory.base.map(|base| Gpr::Base(base.id.cid)));
                    out.extend(
                        memory
                            .index
                            .filter(|(index, _)| index.id.cid < 32)
                            .map(|(index, _)| Gpr::Index(index.id.cid)),
                    );
                }
                _ => {}
            }
        }
        out
    }

    /// Intel APX rev. 7 §3.1.2.3.3, Table 3.3: existing EVEX instructions reach
    /// r16-r31 through EVEX.R4 (ModRM.reg GPR), EVEX.B4 (ModRM.rm GPR and base)
    /// and EVEX.X4 = ~EVEX.U (index). Encodings from GNU as 2.46; the operands
    /// match Intel SDE 10.13 executing them.
    #[test]
    fn apx_extended_evex_instructions_address_upper_gprs() {
        use Gpr::{Base, Index, Reg};
        let decoder = IcedX86Decoder;
        let cases: [(&[u8], Mnemonic, Vec<Gpr>); 10] = [
            // vmovdqu64 zmm1, [r17 + r18*2]
            (
                &[0x62, 0xf9, 0xfa, 0x48, 0x6f, 0x0c, 0x51],
                Mnemonic::Vmovdqu64,
                vec![Base(17), Index(18)],
            ),
            // vmovdqu64 zmm1, [rax + r20*1]: SIB index 100 extended by X4 alone
            (
                &[0x62, 0xf1, 0xfa, 0x48, 0x6f, 0x0c, 0x20],
                Mnemonic::Vmovdqu64,
                vec![Base(0), Index(20)],
            ),
            // vpbroadcastq zmm3, r30
            (
                &[0x62, 0xda, 0xfd, 0x48, 0x7c, 0xde],
                Mnemonic::Vpbroadcastq,
                vec![Reg(30)],
            ),
            // vcvttsd2si r20, xmm1
            (
                &[0x62, 0xe1, 0xff, 0x08, 0x2c, 0xe1],
                Mnemonic::Vcvttsd2si,
                vec![Reg(20)],
            ),
            // vpextrq r21, xmm2, 1
            (
                &[0x62, 0xfb, 0xfd, 0x08, 0x16, 0xd5, 0x01],
                Mnemonic::Vpextrq,
                vec![Reg(21)],
            ),
            // vpgatherdd zmm1{k1}, [r20 + zmm2*4]: X4 never extends a VSIB index
            (
                &[0x62, 0xfa, 0x79, 0x49, 0x90, 0x0c, 0x94],
                Mnemonic::Vpgatherdd,
                vec![Base(20)],
            ),
            // vpaddd zmm17, zmm2, [r19]: R' still selects zmm17
            (
                &[0x62, 0xe9, 0x6d, 0x48, 0xfe, 0x0b],
                Mnemonic::Vpaddd,
                vec![Base(19)],
            ),
            // vmovd [r28 + 8], xmm5
            (
                &[0x62, 0xd9, 0x7d, 0x08, 0x7e, 0x6c, 0x24, 0x02],
                Mnemonic::Vmovd,
                vec![Base(28)],
            ),
            // vpsubd zmm19, zmm0, [r11 + 0x24]: X4 without an index is ignored
            (
                &[0x62, 0x81, 0x79, 0x48, 0xfa, 0x9b, 0x24, 0, 0, 0],
                Mnemonic::Vpsubd,
                vec![Base(11)],
            ),
            // vpaddd zmm1, zmm2, zmm3: B4 with a vector ModRM.rm is ignored
            (
                &[0x62, 0xf9, 0x6d, 0x48, 0xfe, 0xcb],
                Mnemonic::Vpaddd,
                vec![],
            ),
        ];
        for (bytes, mnemonic, expected) in cases {
            let instruction = decoder
                .decode(bytes, 0x1000, &context())
                .unwrap()
                .instruction;
            assert_eq!(instruction.mnemonic(), mnemonic, "{bytes:02x?}");
            assert_eq!(instruction.byte_len(), bytes.len(), "{bytes:02x?}");
            assert_eq!(gprs(&instruction), expected, "{bytes:02x?}");
        }
        // R' on a vector ModRM.reg keeps its pre-APX meaning.
        let vpaddd = decoder
            .decode(&[0x62, 0xe9, 0x6d, 0x48, 0xfe, 0x0b], 0x1000, &context())
            .unwrap()
            .instruction;
        let OperandView::Register(destination) = vpaddd.operand(0) else {
            panic!("VPADDD must expose its vector destination")
        };
        assert_eq!(destination.id.cid, crate::x86::regmap::VEC_BASE + 17);
    }

    /// Extended EVEX encodings that stay `#UD`: APX disabled, or U clear with a
    /// register ModRM.rm, where X4 is undefined.
    #[test]
    fn apx_extended_evex_rejects_undefined_or_disabled_extensions() {
        let decoder = IcedX86Decoder;
        for bytes in [
            // vpaddd zmm1, zmm2, zmm3 with EVEX.U = 0
            &[0x62, 0xf1, 0x69, 0x48, 0xfe, 0xcb][..],
            // vpbroadcastq zmm3, r30 with EVEX.U = 0
            &[0x62, 0xda, 0xf9, 0x48, 0x7c, 0xde][..],
        ] {
            let instruction = decoder
                .decode(bytes, 0x1000, &context())
                .unwrap()
                .instruction;
            assert!(instruction.is_undefined_opcode(), "{bytes:02x?}");
        }
        let without_apx = DecodeContext::for_manifest(
            &crate::x86::X86_MANIFEST,
            crate::x86::LONG64,
            EnabledFeatures::try_from_iter(
                (0..crate::x86::X86_MANIFEST.extensions.len())
                    .map(|id| architectura_core::DecodeFeature(u16::try_from(id).unwrap()))
                    .filter(|&feature| feature != crate::x86::manifest::X86_FEATURE_APX_F),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let instruction = decoder
            .decode(&[0x62, 0xda, 0xfd, 0x48, 0x7c, 0xde], 0x1000, &without_apx)
            .unwrap()
            .instruction;
        assert!(instruction.is_undefined_opcode());
    }

    #[test]
    fn mixed_width_scalar_conversion_uses_destination_width() {
        let decoder = IcedX86Decoder;
        for (bytes, expected_width) in [
            (&[0xf3, 0x0f, 0x2c, 0xc0][..], 32),
            (&[0xf3, 0x48, 0x0f, 0x2c, 0xc0][..], 64),
        ] {
            let instruction = decoder
                .decode(bytes, 0x1000, &context())
                .unwrap()
                .instruction;

            assert_eq!(instruction.mnemonic(), Mnemonic::Cvttss2si);
            assert_eq!(instruction.operand_width(), expected_width);
            let OperandView::Register(destination) = instruction.operand(0) else {
                panic!("CVTTSS2SI must expose its integer destination")
            };
            assert_eq!(destination.bits, expected_width);
        }
    }

    #[test]
    fn string_instruction_uses_memory_element_width() {
        let decoder = IcedX86Decoder;
        for (bytes, expected_width) in [
            (&[0xf3, 0xa4][..], 8),
            (&[0xf3, 0x66, 0xa5][..], 16),
            (&[0xf3, 0xa5][..], 32),
            (&[0xf3, 0x48, 0xa5][..], 64),
        ] {
            let instruction = decoder
                .decode(bytes, 0x1000, &context())
                .unwrap()
                .instruction;
            assert_eq!(instruction.operand_width(), expected_width);
        }
    }

    #[test]
    fn immediate64_and_sign_extended_immediate_are_canonical() {
        let decoder = IcedX86Decoder;
        let mov = decoder
            .decode(
                &[0x48, 0xb8, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe],
                0x1000,
                &context(),
            )
            .unwrap()
            .instruction;
        let OperandView::Immediate(immediate) = mov.operand(1) else {
            panic!("MOV r64, imm64 must expose an immediate")
        };
        assert_eq!(immediate.bits(), 64);
        assert_eq!(immediate.limbs(), &[0xfedc_ba98_7654_3210]);

        let push = decoder
            .decode(&[0x6a, 0xff], 0x2000, &context())
            .unwrap()
            .instruction;
        let OperandView::Immediate(immediate) = push.operand(0) else {
            panic!("PUSH imm8 must expose an immediate")
        };
        assert_eq!(immediate.bits(), 64);
        assert_eq!(immediate.limbs(), &[u64::MAX]);

        let mov_sign_extended = decoder
            .decode(
                &[0x48, 0xc7, 0xc0, 0x00, 0x00, 0x00, 0x80],
                0x3000,
                &context(),
            )
            .unwrap()
            .instruction;
        let OperandView::Immediate(immediate) = mov_sign_extended.operand(1) else {
            panic!("MOV r/m64, imm32 must expose an immediate")
        };
        assert_eq!(immediate.bits(), 64);
        assert_eq!(immediate.limbs(), &[0xffff_ffff_8000_0000]);
    }

    #[test]
    fn insertq_catalog_destination_is_read_modify_write() {
        let encodings: Vec<_> = decoder_catalog()
            .into_iter()
            .filter(|entry| entry.mnemonic == "INSERTQ")
            .collect();
        assert!(!encodings.is_empty(), "iced exposes INSERTQ encodings");
        for encoding in encodings {
            for profile in encoding.operand_profiles {
                assert_eq!(
                    profile.operands[0].access,
                    DecoderOperandAccess::ReadWrite,
                    "{}",
                    encoding.encoding
                );
            }
        }
    }

    #[test]
    fn rdssp_catalog_destination_is_read_modify_write() {
        let encodings: Vec<_> = decoder_catalog()
            .into_iter()
            .filter(|entry| matches!(entry.mnemonic.as_str(), "RDSSPD" | "RDSSPQ"))
            .collect();
        assert_eq!(encodings.len(), 2);
        for encoding in encodings {
            for profile in encoding.operand_profiles {
                assert_eq!(
                    profile.operands[0].access,
                    DecoderOperandAccess::ReadWrite,
                    "{}",
                    encoding.encoding
                );
            }
        }
    }

    #[test]
    fn port_io_string_width_rows_are_decoder_reachable() {
        let cases: &[(&[u8], &str)] = &[
            (&[0x6c], "INSB"),
            (&[0x66, 0x6d], "INSW"),
            (&[0x6d], "INSD"),
            (&[0x6e], "OUTSB"),
            (&[0x66, 0x6f], "OUTSW"),
            (&[0x6f], "OUTSD"),
        ];
        for &(bytes, expected) in cases {
            let mut decoder = IcedDecoder::new(64, bytes, DecoderOptions::NONE);
            let instruction = decoder.decode();
            assert!(!instruction.is_invalid(), "{expected}");
            let index = sem_index(&instruction).unwrap_or_else(|| panic!("{expected} mapping"));
            assert_eq!(X86_SEMANTICS[usize::from(index.get())].mnemonic, expected);
            assert_eq!(sem_index_for_code(instruction.code()), Some(index));
        }
    }

    #[test]
    fn vmx_and_svm_rows_cover_every_decoder_encoding() {
        const VIRTUALIZATION_MNEMONICS: &[&str] = &[
            "VMXON", "VMCLEAR", "VMPTRLD", "VMXOFF", "VMLAUNCH", "VMRESUME", "VMPTRST", "VMREAD",
            "VMWRITE", "INVEPT", "INVVPID", "VMCALL", "VMFUNC", "VMRUN", "VMMCALL", "VMLOAD",
            "VMSAVE", "CLGI", "STGI", "SKINIT", "INVLPGA", "VMGEXIT",
        ];

        let catalog = decoder_catalog();
        for &mnemonic in VIRTUALIZATION_MNEMONICS {
            let encodings: Vec<_> = catalog
                .iter()
                .filter(|entry| entry.mnemonic == mnemonic)
                .collect();
            assert!(!encodings.is_empty(), "iced has no {mnemonic} encoding");
            for encoding in encodings {
                let index = encoding
                    .semantic_index
                    .unwrap_or_else(|| panic!("{} has no semantic route", encoding.encoding));
                let expected = match encoding.encoding.as_str() {
                    "APX_INVEPT_R64_M128" => "APX_INVEPT",
                    "APX_INVVPID_R64_M128" => "APX_INVVPID",
                    _ => mnemonic,
                };
                assert_eq!(
                    X86_SEMANTICS[usize::from(index.get())].mnemonic,
                    expected,
                    "{}",
                    encoding.encoding
                );
            }
        }
    }

    #[test]
    fn kernel_system_rows_cover_every_decoder_encoding() {
        const KERNEL_MNEMONICS: &[&str] = &[
            "INVPCID",
            "INVLPGB",
            "XSAVE",
            "XSAVE64",
            "XSAVEC",
            "XSAVEC64",
            "XSAVEOPT",
            "XSAVEOPT64",
            "XSAVES",
            "XSAVES64",
            "XRSTOR",
            "XRSTOR64",
            "XRSTORS",
            "XRSTORS64",
            "FXSAVE",
            "FXSAVE64",
            "FXRSTOR",
            "FXRSTOR64",
            "SYSCALL",
            "SYSRET",
            "SYSENTER",
            "SYSEXIT",
            "IRET",
            "IRETD",
            "IRETQ",
            "CLI",
            "STI",
            "CLTS",
            "SWAPGS",
            "WBINVD",
            "WBNOINVD",
            "INVD",
            "STAC",
            "CLAC",
            "PREFETCH",
            "PREFETCHW",
            "PREFETCHIT0",
            "PREFETCHIT1",
            "PREFETCHT0",
            "PREFETCHT1",
            "PREFETCHT2",
            "PREFETCHNTA",
            "CLFLUSH",
            "CLFLUSHOPT",
            "CLWB",
        ];

        let catalog = decoder_catalog();
        for &mnemonic in KERNEL_MNEMONICS {
            let encodings: Vec<_> = catalog
                .iter()
                .filter(|entry| entry.mnemonic == mnemonic)
                .collect();
            assert!(!encodings.is_empty(), "iced has no {mnemonic} encoding");
            for encoding in encodings {
                let index = encoding
                    .semantic_index
                    .unwrap_or_else(|| panic!("{} has no semantic route", encoding.encoding));
                let expected = match encoding.encoding.as_str() {
                    "APX_INVPCID_R64_M128" => "APX_INVPCID",
                    _ => mnemonic,
                };
                assert_eq!(
                    X86_SEMANTICS[usize::from(index.get())].mnemonic,
                    expected,
                    "{}",
                    encoding.encoding
                );
                const FAULT_SENSITIVE_OPAQUE: &[&str] =
                    &["CLI", "STI", "CLTS", "SWAPGS", "STAC", "CLAC"];
                assert!(
                    crate::x86::programs::program_for(expected).is_some()
                        || FAULT_SENSITIVE_OPAQUE.contains(&expected),
                    "{expected} has neither an authored program nor a reviewed opaque boundary"
                );
            }
        }
    }

    /// Every legacy-MMX encoding resolves to a semantic row and is never
    /// refused: the whole profile lifts through `mmx.asem`. The Cyrix `0F 59`
    /// PMULHRW resolves to its own row, never to the 3DNow! one.
    #[test]
    fn every_legacy_mmx_encoding_resolves() {
        let unresolved: Vec<String> = (0..)
            .map_while(|index| Code::try_from(index).ok())
            .filter(|&code| code_is_legacy_mmx(code))
            .filter(|&code| {
                let mut instruction = Instruction::new();
                instruction.set_code(code);
                unmodelled_encoding_reason(code).is_some() || sem_index(&instruction).is_none()
            })
            .map(|code| format!("{code:?}"))
            .collect();
        assert!(
            unresolved.is_empty(),
            "legacy-MMX encodings without a semantic row:\n  {}",
            unresolved.join("\n  ")
        );
        let row = |code: Code| {
            sem_index_for_code(code)
                .and_then(|index| architectura_core::lookup(crate::x86::X86_SEMANTICS, index))
        };
        assert_eq!(
            row(Code::Pmulhrw_mm_mmm64).map(|entry| entry.mnemonic),
            Some("PMULHRW_CYRIX")
        );
        assert_eq!(
            row(Code::D3NOW_Pmulhrw_mm_mmm64).map(|entry| entry.mnemonic),
            Some("PMULHRW")
        );
    }

    /// `ENTER` and `LEAVE` resolve at every operand size their modules declare.
    ///
    /// Both programs size their slots from the operand size and their stack
    /// arithmetic from the mode's stack size, so the forms list every
    /// encoding, and nothing refuses one.
    #[test]
    fn stack_frame_ops_resolve_every_declared_operand_size() {
        let semantics = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("semantics/x86");
        let declared = |unit: &str, marker: &str| -> std::collections::BTreeSet<String> {
            std::fs::read_to_string(semantics.join(unit))
                .unwrap_or_else(|error| panic!("read {unit}: {error}"))
                .split(marker)
                .skip(1)
                .filter_map(|body| body.split("decoder \"").nth(1))
                .filter_map(|rest| rest.split('"').next())
                .map(str::to_string)
                .collect()
        };
        let names = |codes: &[Code]| -> std::collections::BTreeSet<String> {
            codes.iter().map(|code| format!("{code:?}")).collect()
        };
        let enter = [
            Code::Enterw_imm16_imm8,
            Code::Enterd_imm16_imm8,
            Code::Enterq_imm16_imm8,
        ];
        let leave = [Code::Leavew, Code::Leaved, Code::Leaveq];
        assert_eq!(declared("control_misc.asem", "for ENTER {"), names(&enter));
        assert_eq!(declared("leave.asem", "for LEAVE {"), names(&leave));

        for code in enter.into_iter().chain(leave) {
            assert_eq!(unmodelled_encoding_reason(code), None, "{code:?} refusal");
            let mut instruction = Instruction::new();
            instruction.set_code(code);
            assert!(sem_index(&instruction).is_some(), "{code:?} admission");
            assert!(sem_index_for_code(code).is_some(), "{code:?} annotation");
        }
    }

    #[test]
    fn maskmovq_implicit_rdi_does_not_trigger_string_suffix_folding() {
        let mut decoder = IcedDecoder::new(64, &[0x0f, 0xf7, 0xca], DecoderOptions::NONE);
        let instruction = decoder.decode();
        assert_eq!(instruction.mnemonic(), Mnemonic::Maskmovq);
        let index = sem_index(&instruction).expect("MASKMOVQ mapping");
        assert_eq!(X86_SEMANTICS[usize::from(index.get())].mnemonic, "MASKMOVQ");
        assert_eq!(sem_index_for_code(instruction.code()), Some(index));

        let normalized = IcedInsn::try_from(instruction).expect("normalized MASKMOVQ");
        assert_eq!(normalized.operand_count(), 3);
        assert!(matches!(
            normalized.operand(0),
            OperandView::Memory(MemoryView {
                base: Some(RegisterDesc { id, .. }),
                size_bits: 64,
                ..
            }) if id.cid == regmap::RDI
        ));
    }

    #[test]
    fn decoder_catalog_profiles_are_total_canonical_and_manifest_valid() {
        let catalog = decoder_catalog();
        assert!(!catalog.is_empty());
        for entry in catalog {
            assert!(
                !entry.profiles.is_empty(),
                "{} has no architecture profile",
                entry.encoding
            );
            assert!(
                entry.profiles.windows(2).all(|pair| pair[0] < pair[1]),
                "{} has noncanonical profiles {:?}",
                entry.encoding,
                entry.profiles
            );
            for profile in entry.profiles {
                assert!(
                    X86_MANIFEST.architecture_profile(profile).is_some(),
                    "{} references unknown profile {profile:?}",
                    entry.encoding
                );
            }
        }
    }

    #[test]
    fn decoder_catalog_profile_query_is_exact_and_rejects_unknown_ids() {
        let crypto = decoder_catalog_for_profile(X86_PROFILE_CRYPTO)
            .expect("crypto is a declared x86 architecture profile");
        assert!(!crypto.is_empty());
        assert!(crypto
            .iter()
            .all(|entry| entry.profiles.contains(&X86_PROFILE_CRYPTO)));
        assert!(decoder_catalog_for_profile(ArchitectureProfileId::new(u16::MAX)).is_none());
    }

    #[test]
    fn base_profiles_preserve_execution_mode_boundaries() {
        assert_eq!(
            architecture_profiles_for_code(Code::Add_rm64_r64),
            vec![X86_PROFILE_BASELINE]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::Aaa),
            vec![X86_PROFILE_LEGACY_BASE]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::Add_rm32_r32),
            vec![X86_PROFILE_BASELINE, X86_PROFILE_LEGACY_BASE]
        );
    }

    #[test]
    fn crypto_profiles_overlap_their_vector_encoding_family() {
        assert_eq!(
            architecture_profiles_for_code(Code::Aesenc_xmm_xmmm128),
            vec![X86_PROFILE_SSE, X86_PROFILE_CRYPTO]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::VEX_Vaesenc_ymm_ymm_ymmm256),
            vec![X86_PROFILE_AVX, X86_PROFILE_CRYPTO]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::EVEX_Vaesenc_zmm_zmm_zmmm512),
            vec![X86_PROFILE_AVX512, X86_PROFILE_CRYPTO]
        );
    }

    #[test]
    fn specialized_prefix_boundaries_do_not_collapse_into_avx() {
        assert_eq!(
            architecture_profiles_for_code(Code::VEX_Rorx_r64_rm64_imm8),
            vec![X86_PROFILE_OTHER_EXTENSION]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::VEX_Tdpbf16ps_tmm_tmm_tmm),
            vec![X86_PROFILE_OTHER_EXTENSION]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::Fadd_st0_sti),
            vec![X86_PROFILE_X87]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::Emms),
            vec![X86_PROFILE_LEGACY_MMX]
        );
        assert_eq!(
            architecture_profiles_for_code(Code::MVEX_Vprefetchnta_m),
            vec![X86_PROFILE_MVEX]
        );
    }
}
