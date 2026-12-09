//! A64 CurrentEL, SPSel and SP_ELx accesses from Arm's September 2026 ASL.

use super::{
    gcs::{
        exception_registers::EffectiveNv,
        exception_transition::{Mode, SP_EL0, SP_EL1, SP_EL2},
    },
    programs, regmap,
    unprivileged::ExceptionLevel::{El0, El1, El2, El3},
};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, RegisterDesc, SemProgram,
    ValidatedInsn,
};

const CURRENT_EL: u16 = 0xc212;
const SPSEL: u16 = 0xc210;
const SP0: u16 = 0xc208;
const SP1: u16 = 0xe208;
const SP2: u16 = 0xf208;
const NVMEM_SP_EL1: u16 = 0x240;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read(u16),
    Write(u16),
    SelectImmediate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Destination {
    Value(u64),
    Bank(RegisterDesc),
    StackSelection,
    NestedMemory { offset: u16 },
    TrapEl2,
    Undefined,
}

impl Access {
    pub const fn from_word(word: u32) -> Option<Self> {
        let selector = (word >> 5) as u16;
        match word & 0xffe0_0000 {
            0xd520_0000 if matches!(selector, CURRENT_EL | SPSEL | SP0 | SP1 | SP2) => {
                Some(Self::Read(selector))
            }
            0xd500_0000 if matches!(selector, SPSEL | SP0 | SP1 | SP2) => {
                Some(Self::Write(selector))
            }
            _ if word & !0xf00 == 0xd500_40bf => Some(Self::SelectImmediate),
            _ => None,
        }
    }

    pub const fn immediate(word: u32) -> u64 {
        ((word >> 8) & 15) as u64
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn mutation_bound(self) -> usize {
        match self {
            Self::Read(_) => 0,
            Self::Write(SPSEL) | Self::SelectImmediate => 3,
            Self::Write(_) => 1,
        }
    }

    pub const fn resolve(self, mode: Mode, nv: EffectiveNv) -> Destination {
        let el = mode.exception_level();
        let sp = mode as u64 & 1;
        if matches!(el, El0) {
            return Destination::Undefined;
        }
        match self {
            Self::Read(CURRENT_EL) => {
                let reported = if matches!(el, El1) && nv.bits() & 1 != 0 {
                    El2
                } else {
                    el
                };
                Destination::Value((reported as u64) << 2)
            }
            Self::Read(SPSEL) => Destination::Value(sp),
            Self::Write(SPSEL) | Self::SelectImmediate => Destination::StackSelection,
            Self::Read(SP0) | Self::Write(SP0) if sp != 0 => Destination::Bank(SP_EL0),
            Self::Read(SP1) | Self::Write(SP1) => match el {
                El2 | El3 => Destination::Bank(SP_EL1),
                El1 if nv.bits() & 5 == 5 => Destination::NestedMemory {
                    offset: NVMEM_SP_EL1,
                },
                El1 if nv.bits() & 1 != 0 => Destination::TrapEl2,
                El0 | El1 => Destination::Undefined,
            },
            Self::Read(SP2) | Self::Write(SP2) if matches!(el, El3) => Destination::Bank(SP_EL2),
            _ => Destination::Undefined,
        }
    }

    fn operands_match(self, insn: &ValidatedInsn, word: u32) -> bool {
        let rt = word & 31;
        let gpr = regmap::gpr(if rt == 31 { regmap::XZR } else { rt }, 64);
        match (self, insn.operand(0), insn.operand(1)) {
            (
                Self::Read(selector),
                OperandView::Register(register),
                OperandView::SystemRegister(reg),
            )
            | (
                Self::Write(selector),
                OperandView::SystemRegister(reg),
                OperandView::Register(register),
            ) => {
                register == gpr
                    && reg.encoding_bits() == 16
                    && reg.encoding() == u64::from(selector)
            }
            (Self::SelectImmediate, OperandView::Immediate(_), OperandView::Immediate(_)) => {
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
    if matches!(access, Access::Read(_)) != (mnemonic == "MRS")
        || insn.operand_count() != 2
        || !access.operands_match(insn, word)
    {
        return Err(DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            insn.address(),
            insn.byte_len(),
        )
        .with_detail("A64 stack control encoding disagrees with decoded operands")
        .into());
    }
    Ok(Some(match access {
        Access::Read(_) => &programs::MRS_STACK_CONTROL,
        Access::Write(_) => &programs::MSR_STACK_CONTROL,
        Access::SelectImmediate => &programs::MSR_STACK_CONTROL_IMMEDIATE,
    }))
}
