//! Intel APX extension of existing EVEX instructions to the upper sixteen GPRs.
//!
//! Intel APX rev. 7 §3.1.2.3.3 and Table 3.3: EVEX.R4 (the former R') selects
//! r16-r31 for a GPR in ModRM.reg, EVEX.B4 (payload byte 0 bit 3, formerly
//! reserved zero) for a GPR in ModRM.rm or the base register, and, only when
//! ModRM.mod != 3, EVEX.X4 = ~EVEX.U (payload byte 1 bit 2, formerly fixed one)
//! for the index register. Vector operands and VSIB indices keep the existing
//! EVEX scheme. Apart from those bits the instruction is the existing EVEX
//! instruction, so iced decodes its canonical encoding and the GPR operands
//! are projected like REX2's.
//!
//! A bit an instruction does not use is ignored (§3.1.2.3.3): B4 with a vector
//! ModRM.rm or without a base, X4 without an index. EVEX.U = 0 with
//! ModRM.mod = 3 leaves X4 undefined and stays `#UD`, as on Intel SDE 10.13.
//! SDE 10.13 also rejects some, but not all, encodings with an unused B4 or
//! X4 (it accepts them for FP16 and AVX10.2 forms and rejects them for most
//! AVX-512F forms); the specification text is followed here.

use super::rex2::Rex2;
use super::{decode_iced, IcedInsn};
use crate::x86::manifest::X86_FEATURE_APX_F;
use architectura_core::decoder::{DecodeContext, NoDecodeState};
use architectura_core::DecoderFailure;
use iced_x86::{Code, EncodingKind, Instruction, OpCodeOperandKind, OpKind};

const P0_R4_INVERTED: u8 = 0x10;
const P0_B4: u8 = 0x08;
const P1_U: u8 = 0x04;

/// Decodes an EVEX instruction whose payload uses an APX GPR extension.
/// `None` leaves the bytes to the ordinary decoder, which reports `#UD` for
/// every combination rejected here.
pub(super) fn decode(
    bytes: &[u8],
    address: u64,
    context: &DecodeContext<NoDecodeState>,
    options: u32,
    prefixes: &[u8],
    rest: &[u8],
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let &[0x62, p0, p1, _, _, modrm, ..] = rest else {
        return None;
    };
    if !context.enabled_features().contains(X86_FEATURE_APX_F) {
        return None;
    }
    let register_rm = modrm >> 6 == 3;
    let b4 = p0 & P0_B4 != 0;
    let x4 = !register_rm && p1 & P1_U == 0;
    // A clear R' is the pre-APX extension of a vector ModRM.reg; it is R4 only
    // when ModRM.reg is a GPR, which the canonical decoder rejects.
    let r4_candidate = p0 & P0_R4_INVERTED == 0;
    if !b4 && !x4 && !r4_candidate {
        return None;
    }

    let decode = |stream: &[u8]| {
        decode_iced(stream, address, context, options, 64)
            .ok()
            .map(|outcome| outcome.instruction)
            .filter(|insn| {
                insn.0.encoding() == EncodingKind::EVEX && insn.0.code() != Code::INVALID
            })
    };
    let at = prefixes.len();
    let mut canonical = bytes.to_vec();
    canonical[at + 1] &= !P0_B4;
    if x4 {
        canonical[at + 2] |= P1_U;
    }
    // With only R' clear the bytes are already canonical: the ordinary
    // decoder handles a vector ModRM.reg without a second decode here.
    let first = if b4 || x4 { decode(&canonical) } else { None };
    let (mut decoded, r4) = match first {
        Some(insn) => (insn, false),
        None if r4_candidate => {
            canonical[at + 1] |= P0_R4_INVERTED;
            let insn = decode(&canonical)?;
            if !has_operand(&insn.0, is_gpr_reg) {
                return None;
            }
            (insn, true)
        }
        None => return None,
    };
    let insn = &decoded.0;
    let has_memory = (0..insn.op_count()).any(|index| insn.op_kind(index) == OpKind::Memory);
    let sib = if has_memory && modrm & 7 == 4 {
        rest.get(6).copied()
    } else {
        None
    };
    let address_bits = if prefixes.contains(&0x67) { 32 } else { 64 };
    decoded.5 = Some(Rex2::evex(r4, x4, b4, address_bits, sib));
    Some(Ok(decoded.with_encoding(bytes)))
}

fn has_operand(insn: &Instruction, kind: fn(OpCodeOperandKind) -> bool) -> bool {
    let op_code = insn.code().op_code();
    (0..insn.op_count()).any(|index| kind(op_code.op_kind(index)))
}

fn is_gpr_reg(kind: OpCodeOperandKind) -> bool {
    use OpCodeOperandKind::*;
    matches!(kind, r8_reg | r16_reg | r32_reg | r64_reg)
}
