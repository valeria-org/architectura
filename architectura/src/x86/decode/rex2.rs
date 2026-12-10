//! The general REX2 overlay for legacy opcode maps 0 and 1.

use super::apx_alu::format_memory_address;
use super::{apx_gpr_name, convert_operand, decode_with_options, IcedInsn, MAX_INSTRUCTION_BYTES};
use crate::x86::manifest::X86_FEATURE_APX_F;
use crate::x86::regmap;
use architectura_core::decoder::{DecodeContext, NoDecodeState};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, OperandView, RegisterDesc, Segment,
};
use iced_x86::{
    CpuidFeature, DecoderOptions, EncodingKind, Formatter, Instruction, IntelFormatter, Mnemonic,
    OpCodeOperandKind, OpKind, Register,
};

const MAP1: u8 = 0x80;
const R4: u8 = 0x40;
const X4: u8 = 0x20;
const B4: u8 = 0x10;
const R3: u8 = 4;
const B3: u8 = 1;

#[derive(Clone, Copy)]
pub(super) struct Rex2 {
    payload: u8,
    address_bits: u16,
    sib: Option<u8>,
    xchg_accumulator: bool,
}

impl Rex2 {
    /// The same operand projection for an EVEX instruction extended by APX
    /// (rev. 9 §3.1.2.3.3): `r4`, `x4` and `b4` are the decoded (logical)
    /// EVEX.R4, EVEX.X4 = ~EVEX.U and EVEX.B4 bits of a GPR operand.
    pub(super) const fn evex(
        r4: bool,
        x4: bool,
        b4: bool,
        address_bits: u16,
        sib: Option<u8>,
    ) -> Self {
        let payload =
            (if r4 { R4 } else { 0 }) | (if x4 { X4 } else { 0 }) | (if b4 { B4 } else { 0 });
        Self {
            payload,
            address_bits,
            sib,
            xchg_accumulator: false,
        }
    }

    pub(super) const fn address_bits(self) -> u16 {
        self.address_bits
    }

    fn register(self, register: RegisterDesc, field: u8) -> RegisterDesc {
        if self.payload & field != 0 {
            regmap::gpr(register.id.cid + 16, register.bits)
        } else {
            register
        }
    }

    pub(super) fn project(
        self,
        insn: &Instruction,
        index: u32,
        operand: OperandView,
    ) -> OperandView {
        use OpCodeOperandKind::*;
        let kind = insn.code().op_code().op_kind(index);
        match operand {
            OperandView::Register(register) => {
                let register = match kind {
                    r8_reg | r16_reg | r32_reg | r64_reg => self.register(register, R4),
                    r8_or_mem | r16_or_mem | r32_or_mem | r64_or_mem | r32_or_mem_mpx
                    | r64_or_mem_mpx | r16_rm | r32_rm | r64_rm => self.register(register, B4),
                    r8_opcode | r16_opcode | r32_opcode | r64_opcode => {
                        if self.xchg_accumulator {
                            // An otherwise zero B field would be NOP/PAUSE in iced.
                            regmap::gpr(16, register.bits)
                        } else {
                            self.register(register, B4)
                        }
                    }
                    _ => register,
                };
                OperandView::Register(register)
            }
            OperandView::Memory(mut memory)
                if insn.op_kind(index) == OpKind::Memory && kind != seg_rBX_al =>
            {
                memory.base = memory.base.map(|base| self.register(base, B4));
                if let Some((index, _)) = memory.index.as_mut() {
                    // A VSIB index is a vector register; X4 extends only GPRs.
                    if index.id.cid < 16 {
                        *index = self.register(*index, X4);
                    }
                } else if let Some(sib) = self.sib.filter(|_| self.payload & X4 != 0) {
                    // Iced drops raw index 4 when its low extension is zero.
                    memory.index = Some((regmap::gpr(20, self.address_bits), 1 << (sib >> 6)));
                }
                if !matches!(memory.segment, Some(Segment::Fs | Segment::Gs)) {
                    let stack = memory.base.is_some_and(|base| matches!(base.id.cid, 4 | 5));
                    memory.segment = Some(if stack { Segment::Ss } else { Segment::Ds });
                }
                OperandView::Memory(memory)
            }
            operand => operand,
        }
    }

    pub(super) fn disassembly(self, insn: &Instruction) -> Option<String> {
        let mut formatter = IntelFormatter::new();
        let mut result = String::new();
        formatter.format_mnemonic(insn, &mut result);
        for index in 0..formatter.operand_count(insn) {
            result.push(if index == 0 { ' ' } else { ',' });
            let mut text = String::new();
            formatter.format_operand(insn, &mut text, index).ok()?;
            if let Some(slot) = formatter
                .get_instruction_operand(insn, index)
                .ok()?
                .filter(|&slot| slot < insn.op_count())
            {
                let original = convert_operand(insn, slot).ok()?;
                let projected = self.project(insn, slot, original.clone());
                match (original, projected) {
                    (OperandView::Register(a), OperandView::Register(b)) if a.id != b.id => {
                        text = apx_gpr_name(b.id.cid as u8, b.bits);
                    }
                    (OperandView::Memory(a), OperandView::Memory(b))
                        if a.base != b.base || a.index != b.index =>
                    {
                        if let Some((start, end)) = text.find('[').zip(text.rfind(']')) {
                            text.replace_range(start + 1..end, &format_memory_address(b));
                        }
                    }
                    _ => {}
                }
            }
            result.push_str(&text);
        }
        Some(result)
    }
}

/// Intel APX rev. 9 §3.1.2.1. The main opcode is always after the two-byte
/// prefix, including map 1, which has no encoded 0F escape.
pub(super) fn decode(
    bytes: &[u8],
    address: u64,
    context: &DecodeContext<NoDecodeState>,
    options: u32,
    prefixes: &[u8],
    rest: &[u8],
) -> Result<IcedInsn, DecoderFailure> {
    let failure = |kind| DecoderFailure::new(kind, address, bytes.len());
    let truncated = || {
        failure(if bytes.len() < MAX_INSTRUCTION_BYTES {
            DecoderFailureKind::TruncatedInput
        } else {
            DecoderFailureKind::InvalidEncoding
        })
    };
    let &[0xd5, payload, opcode, ..] = rest else {
        return Err(truncated());
    };
    let map1 = payload & MAP1 != 0;
    let head_len = prefixes.len() + 3;
    if head_len > MAX_INSTRUCTION_BYTES {
        return Err(truncated());
    }
    let undefined = |len| Ok(IcedInsn::undefined_opcode(address, len, 64, bytes));
    let reserved = opcode == 0x0f
        || if map1 {
            matches!(opcode, 0x30..=0x3f | 0x80..=0x8f)
        } else {
            matches!(
                opcode,
                0x26 | 0x2e | 0x36 | 0x3e | 0x40..=0x4f | 0x62 | 0x64..=0x67
                    | 0x70..=0x7f | 0xa0..=0xaf | 0xc4 | 0xc5 | 0xd5 | 0xe0..=0xef
                    | 0xf0 | 0xf2 | 0xf3
            )
        };
    if reserved
        || !context.enabled_features().contains(X86_FEATURE_APX_F)
        || prefixes
            .last()
            .is_some_and(|byte| matches!(byte, 0x40..=0x4f))
    {
        return undefined(head_len);
    }
    if !map1 && opcode == 0x8f {
        // Only legacy POP occupies this slot. A synthetic legacy stream
        // must never let iced reinterpret a reserved selector as XOP.
        let Some(modrm) = rest.get(3).filter(|_| head_len < MAX_INSTRUCTION_BYTES) else {
            return Err(truncated());
        };
        if modrm & 0x38 != 0 {
            return undefined(head_len + 1);
        }
    }

    let xchg = !map1 && opcode == 0x90 && payload & (B3 | B4) != 0;
    let xchg_accumulator = xchg && payload & B3 == 0;
    let rex = 0x40 | (payload & 0x0f) | u8::from(xchg_accumulator);
    let rex = if !map1 && matches!(opcode, 0x8c | 0x8e) {
        rex & !R3
    } else {
        rex
    };
    let mut legacy = [0; MAX_INSTRUCTION_BYTES];
    legacy[..prefixes.len()].copy_from_slice(prefixes);
    legacy[prefixes.len()] = rex;
    let opcode_offset = prefixes.len() + 1 + usize::from(map1);
    if map1 {
        legacy[opcode_offset - 1] = 0x0f;
    }
    let available = (legacy.len() - opcode_offset).min(rest.len() - 2);
    legacy[opcode_offset..opcode_offset + available].copy_from_slice(&rest[2..2 + available]);
    // Map 0 loses one byte in the surrogate. Its next IP (and hence any
    // absolute address computed by iced for an IP-relative operand) must
    // match the real stream. Map 1 keeps the original length.
    let length_delta = usize::from(!map1);
    let decode_options = options | if xchg { DecoderOptions::NO_PAUSE } else { 0 };
    let mut decoded = decode_with_options(
        &legacy[..opcode_offset + available],
        address.wrapping_add(length_delta as u64),
        context,
        decode_options,
    )
    .map_err(|mut error| {
        error.address = address;
        error.available_bytes = bytes.len();
        if error.kind == DecoderFailureKind::TruncatedInput && bytes.len() >= MAX_INSTRUCTION_BYTES
        {
            error.kind = DecoderFailureKind::InvalidEncoding;
            error.detail = Some("REX2 encoding exceeds the 15-byte instruction limit".into());
        }
        error
    })?
    .instruction;
    let len = decoded.byte_len() + length_delta;
    if len > MAX_INSTRUCTION_BYTES {
        return Err(failure(DecoderFailureKind::InvalidEncoding)
            .with_detail("REX2 encoding exceeds the 15-byte instruction limit"));
    }
    let insn = &mut decoded.0;
    if insn.encoding() != EncodingKind::Legacy
        || decoded.3
        || matches!(
            insn.mnemonic(),
            Mnemonic::Xsave
                | Mnemonic::Xsave64
                | Mnemonic::Xsaveopt
                | Mnemonic::Xsaveopt64
                | Mnemonic::Xsavec
                | Mnemonic::Xsavec64
                | Mnemonic::Xsaves
                | Mnemonic::Xsaves64
                | Mnemonic::Xrstor
                | Mnemonic::Xrstor64
                | Mnemonic::Xrstors
                | Mnemonic::Xrstors64
        )
    {
        return undefined(len);
    }
    if map1 && matches!(opcode, 0x20..=0x23) {
        let sysreg = insn.op_register(u32::from(opcode & 2 == 0));
        let available = if opcode & 1 == 0 {
            matches!(
                sysreg,
                Register::CR0 | Register::CR2 | Register::CR3 | Register::CR4 | Register::CR8
            )
        } else {
            (Register::DR0 as u32..=Register::DR7 as u32).contains(&(sysreg as u32))
        };
        if !available || payload & R4 != 0 {
            return undefined(len);
        }
    }
    let has_modrm_memory = (0..insn.op_count()).any(|index| {
        insn.op_kind(index) == OpKind::Memory
            && insn.code().op_code().op_kind(index) != OpCodeOperandKind::seg_rBX_al
    });
    let sib = if has_modrm_memory && rest.get(3).is_some_and(|modrm| modrm & 7 == 4) {
        rest.get(4).copied()
    } else {
        None
    };
    // In long mode, MPX instructions use 64-bit addresses even with 67h.
    let address_bits =
        if prefixes.contains(&0x67) && !insn.cpuid_features().contains(&CpuidFeature::MPX) {
            32
        } else {
            64
        };
    insn.set_len(len);
    insn.set_next_ip(address.wrapping_add(len as u64));
    decoded.2 = options;
    decoded.5 = Some(Rex2 {
        payload,
        address_bits,
        sib,
        xchg_accumulator,
    });
    Ok(decoded.with_encoding(bytes))
}
