//! Apple M2 AFPCR_EL0 encoding and register state.
//!
//! XNU f6217f89 identifies ACTLR_EL1.EnAFP. Aurora Linux PR 869 and its
//! pinned 89ce4fee header establish the private selector and M2 behavior.

use crate::arm64::{programs, regmap};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, RegisterDesc, SemProgram,
    ValidatedInsn,
};

/// Effective ACTLR_EL1.EnAFP (XNU bit 5), resolved by the guest.
pub const REG_APPLE_AFP_ENABLED: RegisterDesc = regmap::system(0x6d7, 1);
/// The writable AFPCR_EL0 bits, `DAZ[0]` and `FTZ[1]`.
pub const REG_AFPCR_EL0: RegisterDesc = regmap::system(0x6d8, 2);
pub const AFPCR_WRITABLE_MASK: u64 = 3;
pub(crate) const SELECTOR: u16 = 0xf795;
#[cfg(feature = "arm64-guest")]
pub(crate) const REVISION: u32 = 5;

#[derive(Clone, Copy)]
pub(crate) struct Access {
    pub(crate) read: bool,
}

impl Access {
    pub(crate) const fn from_word(word: u32) -> Option<Self> {
        let read = match word & !31 {
            0xd53e_f2a0 => true,
            0xd51e_f2a0 => false,
            _ => return None,
        };
        Some(Self { read })
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn identity(self) -> &'static str {
        if self.read {
            "arm.mrs"
        } else {
            "arm.msr"
        }
    }
}

pub(crate) fn program(
    mnemonic: &str,
    insn: &ValidatedInsn,
) -> Result<Option<&'static SemProgram>, LiftError> {
    if !insn.aarch64_apple_afp_implemented() || !matches!(mnemonic, "MRS" | "MSR") {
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
    let rt = if word & 31 == 31 {
        regmap::XZR
    } else {
        word & 31
    };
    if access.read != (mnemonic == "MRS")
        || insn.operand_count() != 2
        || !matches!(insn.operand(usize::from(access.read)), OperandView::SystemRegister(reg)
            if reg.encoding_bits() == 16 && reg.encoding() == u64::from(SELECTOR))
        || !matches!(insn.operand(usize::from(!access.read)), OperandView::Register(reg)
            if reg == regmap::gpr(rt, 64))
    {
        return Err(DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            insn.address(),
            insn.byte_len(),
        )
        .with_detail("AFPCR_EL0 encoding disagrees with decoded operands")
        .into());
    }
    Ok(Some(if access.read {
        &programs::MRS_APPLE_AFPCR
    } else {
        &programs::MSR_APPLE_AFPCR
    }))
}
