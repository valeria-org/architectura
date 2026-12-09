//! AArch64 RCW and RCWS architectural mask register encodings.
use crate::arm64::{programs, regmap};
#[cfg(feature = "arm64-guest")]
use architectura_core::RegisterDesc;
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, SemProgram, ValidatedInsn,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Register {
    Rcw,
    Rcws,
}

impl Register {
    const fn decode(selector: u16) -> Option<Self> {
        match selector {
            0xc686 => Some(Self::Rcw),
            0xc683 => Some(Self::Rcws),
            _ => None,
        }
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn storage(self) -> RegisterDesc {
        match self {
            Self::Rcw => regmap::REG_RCWMASK_EL1,
            Self::Rcws => regmap::REG_RCWSMASK_EL1,
        }
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn implemented_bits(self, s1poe: bool, mec: bool) -> u128 {
        const fn range(first: u32, length: u32) -> u128 {
            ((1u128 << length) - 1) << first
        }
        let mut reserved = range(125, 2)
            | range(119, 2)
            | range(114, 1)
            | range(101, 7)
            | range(64, 27)
            | range(18, 32)
            | 1;
        if matches!(self, Self::Rcw) {
            reserved |= 1 << 52;
        }
        if !s1poe {
            reserved |= range(121, 4);
        }
        if !mec {
            reserved |= 1 << 108;
        }
        !reserved
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Access {
    #[cfg_attr(not(feature = "arm64-guest"), allow(dead_code))]
    pub(crate) register: Register,
    pub(crate) read: bool,
    pub(crate) paired: bool,
    pub(crate) word: u32,
}

impl Access {
    pub(crate) const fn from_word(word: u32) -> Option<Self> {
        let paired = match word & 0xffc0_0000 {
            0xd500_0000 => false,
            0xd540_0000 => true,
            _ => return None,
        };
        let Some(register) = Register::decode((word >> 5) as u16) else {
            return None;
        };
        Some(Self {
            register,
            read: word & (1 << 21) != 0,
            paired,
            word,
        })
    }

    pub(crate) const fn selector(self) -> u16 {
        (self.word >> 5) as u16
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn esr(self) -> u32 {
        let word = self.word;
        let rt_mask = if self.paired { 30 } else { 31 };
        let ec = if self.paired { 0x14 } else { 0x18 };
        let iss = ((word >> 19 & 3) << 20)
            | ((word >> 5 & 7) << 17)
            | ((word >> 16 & 7) << 14)
            | ((word >> 12 & 15) << 10)
            | ((word & rt_mask) << 5)
            | ((word >> 8 & 15) << 1)
            | (word >> 21 & 1);
        (ec << 26) | (1 << 25) | iss
    }
}

/// The exact scalar register forms retain Rt for a trapped access.
pub(crate) fn program(
    mnemonic: &str,
    insn: &ValidatedInsn,
) -> Result<Option<&'static SemProgram>, LiftError> {
    let read = match mnemonic {
        "MRS" => true,
        "MSR" => false,
        _ => return Ok(None),
    };
    let decoded = match (read, insn.operands()) {
        (true, [OperandView::Register(rt), OperandView::SystemRegister(selector)])
        | (false, [OperandView::SystemRegister(selector), OperandView::Register(rt)])
            if selector.encoding_bits() == 16
                && Register::decode(selector.encoding() as u16).is_some() =>
        {
            Some((*selector, *rt))
        }
        _ => None,
    };
    if insn.encoding().is_none() {
        return Ok(None);
    }
    let retained = insn.encoding().and_then(|encoding| {
        let bytes = encoding.as_bytes().try_into().ok()?;
        Access::from_word(u32::from_le_bytes(bytes)).filter(|access| !access.paired)
    });
    if decoded.is_none() && retained.is_none() {
        return Ok(None);
    }
    let invalid = || {
        DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            insn.address(),
            insn.byte_len(),
        )
        .with_detail("RCW mask register access disagrees with decoded operands")
    };
    let (selector, register) = decoded.ok_or_else(invalid)?;
    let access = retained.ok_or_else(invalid)?;
    let raw_rt = access.word & 31;
    let rt = if raw_rt == 31 { regmap::XZR } else { raw_rt };
    if insn.byte_len() != 4
        || insn.next_address() != insn.address().wrapping_add(4)
        || access.read != read
        || selector.encoding() != u64::from(access.selector())
        || register != regmap::gpr(rt, 64)
    {
        return Err(invalid().into());
    }
    Ok(Some(if read {
        &programs::MRS_RCW_MASK
    } else {
        &programs::MSR_RCW_MASK
    }))
}
