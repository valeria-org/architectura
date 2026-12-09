//! Checked scalar single-precision min/max encodings for the Apple AFP opt-in.

use crate::arm64::{programs, regmap};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, RegisterDesc, SemProgram,
    ValidatedInsn,
};

pub const IDENTITY: &str = "aarch64.apple.afp.minmax_s";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Max,
    Min,
}

impl Operation {
    pub const fn decode(word: u32) -> Option<Self> {
        Some(match word & 0xffe0_fc00 {
            0x1e20_4800 => Self::Max,
            0x1e20_5800 => Self::Min,
            _ => return None,
        })
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn standard_effect(self) -> &'static str {
        match self {
            Self::Max => "aarch64.fmax.effects",
            Self::Min => "aarch64.fmin.effects",
        }
    }
}

pub(crate) fn program(
    mnemonic: &str,
    insn: &ValidatedInsn,
) -> Result<Option<&'static SemProgram>, LiftError> {
    if !insn.aarch64_apple_afp_minmax_enabled() {
        return Ok(None);
    }
    let Some((word, operation)) = insn
        .encoding()
        .and_then(|encoding| encoding.as_bytes().try_into().ok().map(u32::from_le_bytes))
        .and_then(|word| Operation::decode(word).map(|op| (word, op)))
    else {
        return Ok(None);
    };
    let (name, program) = match operation {
        Operation::Max if insn.aarch64_apple_prsv_implemented() => {
            ("FMAX", &programs::FMAX_APPLE_AFP_PRSV)
        }
        Operation::Max => ("FMAX", &programs::FMAX_APPLE_AFP),
        Operation::Min => ("FMIN", &programs::FMIN_APPLE_AFP),
    };
    let register_matches = |index, shift: u32| {
        let expected =
            RegisterDesc::physical(regmap::VEC_BASE + ((word >> shift) & 31), regmap::ARCH, 32);
        matches!(insn.operand(index), OperandView::Register(register) if register == expected)
    };
    if name != mnemonic
        || insn.vector_shape().is_some()
        || insn.operand_count() != 3
        || !register_matches(0, 0)
        || !register_matches(1, 5)
        || !register_matches(2, 16)
    {
        return Err(DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            insn.address(),
            insn.byte_len(),
        )
        .with_detail("Apple AFP min/max encoding disagrees with decoded operands")
        .into());
    }
    Ok(Some(program))
}
