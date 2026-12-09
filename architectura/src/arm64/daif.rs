//! Instruction forms for the AArch64 DAIF mask view and immediate updates.

use super::{programs, regmap};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, SemProgram, ValidatedInsn,
};

const SELECTOR: u64 = 0xda11;
const MRS: u32 = 0xd53b_4220;
const MSR: u32 = 0xd51b_4220;
const SET: u32 = 0xd503_40df;
const CLEAR: u32 = 0xd503_40ff;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Read,
    Write,
    Set,
    Clear,
}

impl Access {
    pub(crate) fn from_word(word: u32) -> Option<Self> {
        match (word & !31, word & !0xf00) {
            (MRS, _) => Some(Self::Read),
            (MSR, _) => Some(Self::Write),
            (_, SET) => Some(Self::Set),
            (_, CLEAR) => Some(Self::Clear),
            _ => None,
        }
    }

    pub(crate) const fn immediate(word: u32) -> u64 {
        ((word >> 8) & 15) as u64
    }

    pub(crate) const fn register(self) -> bool {
        matches!(self, Self::Read | Self::Write)
    }

    pub(crate) const fn rt(word: u32) -> u32 {
        match word & 31 {
            31 => regmap::XZR,
            rt => rt,
        }
    }

    fn operands_match(self, insn: &ValidatedInsn, word: u32) -> bool {
        let ops = [insn.operand(0), insn.operand(1)];
        match (self, ops) {
            (
                Self::Read,
                [
                    OperandView::Register(rt),
                    OperandView::SystemRegister(selector),
                ],
            )
            | (
                Self::Write,
                [
                    OperandView::SystemRegister(selector),
                    OperandView::Register(rt),
                ],
            ) => {
                selector.encoding_bits() == 16
                    && selector.encoding() == SELECTOR
                    && rt == regmap::gpr(Self::rt(word), 64)
            }
            (Self::Set | Self::Clear, [OperandView::Immediate(_), OperandView::Immediate(_)]) => {
                insn.immediate_u64(1).ok() == Some(Self::immediate(word))
            }
            _ => false,
        }
    }
}

pub(crate) fn program(
    mnemonic: &str,
    insn: &ValidatedInsn,
) -> Result<Option<&'static SemProgram>, LiftError> {
    if !matches!(mnemonic, "MRS" | "MSR") {
        return Ok(None);
    }
    let Some(word) = insn
        .encoding()
        .and_then(|encoding| encoding.as_bytes().try_into().ok().map(u32::from_le_bytes))
    else {
        return Ok(None);
    };
    let Some(access) = Access::from_word(word) else {
        return Ok(None);
    };
    if (access == Access::Read) != (mnemonic == "MRS")
        || insn.operand_count() != 2
        || !access.operands_match(insn, word)
    {
        return Err(DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            insn.address(),
            insn.byte_len(),
        )
        .with_detail("DAIF encoding disagrees with decoded operands")
        .into());
    }
    Ok(Some(match access {
        Access::Read => &programs::MRS_DAIF,
        Access::Write => &programs::MSR_DAIF,
        Access::Set | Access::Clear => &programs::MSR_DAIF_IMMEDIATE,
    }))
}
