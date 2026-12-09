//! Apple M2 APFLG fields of the unguarded saved status registers.
//!
//! The measured EL1 and EL2 banks and the register encodings are documented in
//! <https://github.com/aurora-silicon/linux/pull/868> and its pinned register header.

use crate::arm64::{programs, regmap, unprivileged::ExceptionLevel};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, RegisterDesc, SemProgram,
    ValidatedInsn,
};

pub const SAVED_SHIFT: u32 = 1;
pub const SAVED_MASK: u64 = 3 << SAVED_SHIFT;

pub const REG_ASPSR_EL1: RegisterDesc = regmap::system(0x6d2, 64);
pub const REG_ASPSR_EL2: RegisterDesc = regmap::system(0x6d3, 64);

pub const fn saved_status(el: ExceptionLevel) -> Option<RegisterDesc> {
    match el {
        ExceptionLevel::El1 => Some(REG_ASPSR_EL1),
        ExceptionLevel::El2 => Some(REG_ASPSR_EL2),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Selector {
    El1,
    El12,
    El2,
}

#[derive(Clone, Copy)]
pub(crate) struct Access {
    #[cfg_attr(not(feature = "arm64-guest"), allow(dead_code))]
    pub(crate) selector: Selector,
    pub(crate) read: bool,
}

impl Access {
    pub(crate) const fn from_word(word: u32) -> Option<Self> {
        let read = match word & 0xffe0_0000 {
            0xd520_0000 => true,
            0xd500_0000 => false,
            _ => return None,
        };
        let selector = match (word >> 5) as u16 {
            0xf7c3 => Selector::El1,
            0xf7e7 => Selector::El12,
            0xf7c6 => Selector::El2,
            _ => return None,
        };
        Some(Self { selector, read })
    }
}

pub(crate) fn program(
    mnemonic: &str,
    insn: &ValidatedInsn,
) -> Result<Option<&'static SemProgram>, LiftError> {
    if !insn.aarch64_apple_apflg_implemented() || !matches!(mnemonic, "MRS" | "MSR") {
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
    if access.read != (mnemonic == "MRS")
        || insn.operand_count() != 2
        || !matches!(insn.operand(usize::from(access.read)), OperandView::SystemRegister(reg)
            if reg.encoding_bits() == 16 && reg.encoding() == u64::from((word >> 5) as u16))
        || !matches!(insn.operand(usize::from(!access.read)), OperandView::Register(reg)
            if reg == regmap::gpr(if word & 31 == 31 { regmap::XZR } else { word & 31 }, 64))
    {
        return Err(DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            insn.address(),
            insn.byte_len(),
        )
        .with_detail("ASPSR encoding disagrees with decoded operands")
        .into());
    }
    Ok(Some(if access.read {
        &programs::MRS_APPLE_ASPSR
    } else {
        &programs::MSR_APPLE_ASPSR
    }))
}
