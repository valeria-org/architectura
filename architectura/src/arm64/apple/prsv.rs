//! Apple scalar FP upper-parent selection measured on the M2 Pro.
//!
//! AIDR_EL1.PSRV and ACTLR_EL1.EnPRSV are separate controls. See XNU
//! proc_reg.h (f6217f89) and Aurora Linux PR 870 (94e10819). Arm's September
//! 2026 A64 ISA XML identifies the base scalar encodings.

use crate::arm64::{programs, regmap};
use architectura_core::{
    Cond, DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, RegisterDesc,
    SemProgram, ValidatedInsn,
};

/// Effective ACTLR_EL1.EnPRSV (XNU bit 6), resolved by the guest.
pub const REG_APPLE_PRSV_ENABLED: RegisterDesc = regmap::system(0x6d6, 1);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    Add(u16),
    Mul,
    Div,
    Max,
    Select,
    MAdd,
    CompareEq,
}

impl Form {
    const fn decode(word: u32) -> Option<Self> {
        Some(match word & 0xffe0_fc00 {
            0x1e20_2800 => Self::Add(32),
            0x1e60_2800 => Self::Add(64),
            0x1e20_0800 => Self::Mul,
            0x1e20_1800 => Self::Div,
            0x1e20_4800 => Self::Max,
            0x5e20_e400 => Self::CompareEq,
            _ if word & 0xffe0_0c00 == 0x1e20_0c00 => Self::Select,
            _ if word & 0xffe0_8000 == 0x1f00_0000 => Self::MAdd,
            _ => return None,
        })
    }

    fn program(self) -> (&'static str, &'static SemProgram) {
        match self {
            Self::Add(_) => ("FADD", &programs::FADD_APPLE_PRSV),
            Self::Mul => ("FMUL", &programs::FMUL_APPLE_PRSV),
            Self::Div => ("FDIV", &programs::FDIV_APPLE_PRSV),
            Self::Max => ("FMAX", &programs::FMAX_APPLE_PRSV),
            Self::Select => ("FCSEL", &programs::FCSEL_APPLE_PRSV),
            Self::MAdd => ("FMADD", &programs::FMADD_APPLE_PRSV),
            Self::CompareEq => ("FCMEQ", &programs::FCMEQ_APPLE_PRSV),
        }
    }

    fn condition_valid(self, word: u32, insn: &ValidatedInsn) -> bool {
        if self != Self::Select {
            return insn.operand_count() == if self == Self::MAdd { 4 } else { 3 };
        }
        use Cond::*;
        const CONDITIONS: [Cond; 16] = [
            Eq, Ne, UGe, ULt, Neg, Pos, Ovf, NoOvf, UGt, ULe, SGe, SLt, SGt, SLe, Always, Always,
        ];
        let condition = CONDITIONS[((word >> 12) & 15) as usize];
        insn.predicate() == Some(condition)
            && match insn.operand_count() {
                3 => true,
                4 => matches!(insn.operand(3), OperandView::Condition(value) if value == condition),
                _ => false,
            }
    }

    fn register_operands_valid(self, word: u32, insn: &ValidatedInsn) -> bool {
        let bits = if let Self::Add(bits) = self { bits } else { 32 };
        let matches_register = |index, shift: u32| {
            let register = RegisterDesc::physical(
                regmap::VEC_BASE + ((word >> shift) & 31),
                regmap::ARCH,
                bits,
            );
            matches!(insn.operand(index), OperandView::Register(decoded) if decoded == register)
        };
        matches_register(0, 0)
            && matches_register(1, 5)
            && matches_register(2, 16)
            && (self != Self::MAdd || matches_register(3, 10))
    }
}

#[cfg(feature = "arm64")]
pub(crate) fn requires_checked_lift(word: u32) -> bool {
    Form::decode(word).is_some()
}

pub(crate) fn program(
    mnemonic: &str,
    insn: &ValidatedInsn,
) -> Result<Option<&'static SemProgram>, LiftError> {
    if !insn.aarch64_apple_prsv_implemented() {
        return Ok(None);
    }
    let Some(word) = insn
        .encoding()
        .and_then(|encoding| encoding.as_bytes().try_into().ok().map(u32::from_le_bytes))
    else {
        return Ok(None);
    };
    let Some(form) = Form::decode(word) else {
        return Ok(None);
    };
    let (expected, program) = form.program();
    if mnemonic != expected
        || insn.vector_shape().is_some()
        || !form.condition_valid(word, insn)
        || !form.register_operands_valid(word, insn)
    {
        return Err(DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            insn.address(),
            insn.byte_len(),
        )
        .with_detail("Apple PRSV encoding disagrees with decoded operands")
        .into());
    }
    Ok(Some(program))
}
