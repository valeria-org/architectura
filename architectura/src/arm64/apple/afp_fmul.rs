//! Checked FMUL (scalar, single precision) route for Apple AFP arithmetic.

use crate::arm64::{programs, regmap};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, RegisterDesc, SemProgram,
    ValidatedInsn,
};

pub const IDENTITY: &str = "aarch64.apple.afp.fmul_s";

/// A64 FMUL (scalar) with `ftype == 00`; Rd, Rn and Rm are independent.
pub const fn is_fmul_s(word: u32) -> bool {
    word & 0xffe0_fc00 == 0x1e20_0800
}

pub(crate) fn program(
    mnemonic: &str,
    insn: &ValidatedInsn,
) -> Result<Option<&'static SemProgram>, LiftError> {
    if !insn.aarch64_apple_afp_fmul_enabled() {
        return Ok(None);
    }
    let Some(word) = insn
        .encoding()
        .and_then(|encoding| encoding.as_bytes().try_into().ok().map(u32::from_le_bytes))
        .filter(|&word| is_fmul_s(word))
    else {
        return Ok(None);
    };
    let register_matches = |index, shift: u32| {
        let expected =
            RegisterDesc::physical(regmap::VEC_BASE + ((word >> shift) & 31), regmap::ARCH, 32);
        matches!(insn.operand(index), OperandView::Register(register) if register == expected)
    };
    if mnemonic != "FMUL"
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
        .with_detail("Apple AFP FMUL.S encoding disagrees with decoded operands")
        .into());
    }
    Ok(Some(if insn.aarch64_apple_prsv_implemented() {
        &programs::FMUL_APPLE_AFP_PRSV
    } else {
        &programs::FMUL_APPLE_AFP
    }))
}
