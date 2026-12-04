//! LS64 single-copy atomic 64-byte transfers: decoded-form selection and the
//! eight-register operand plumbing. The semantics (ascending-register packing,
//! per-doubleword guest-endian swaps, the bound status and region support)
//! are authored in `semantics/arm64/memext_ls64.asem`.
use architectura_core::SemProgram;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderedTransfer {
    Load,
    Store,
    StoreStatus,
    StoreAccdata,
}

impl OrderedTransfer {
    /// FEAT_LSC64B instructions from the Arm A64 encoding diagrams.
    pub fn decode(word: u32) -> Option<Self> {
        let rt = word & 31;
        if rt > 22 || rt & 1 != 0 {
            return None;
        }
        Some(match word & 0xffff_fc00 {
            0xf8bf_d000 => Self::Load,
            0xf87f_9000 => Self::Store,
            _ => match word & 0xffe0_fc00 {
                0xf860_b000 => Self::StoreStatus,
                0xf860_a000 => Self::StoreAccdata,
                _ => return None,
            },
        })
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Load => "LDA64B",
            Self::Store => "STL64B",
            Self::StoreStatus => "STL64BV",
            Self::StoreAccdata => "STL64BV0",
        }
    }

    pub const fn identity(self) -> &'static str {
        match self {
            Self::Load => "ArmLda64b",
            Self::Store => "ArmStl64b",
            Self::StoreStatus => "ArmStl64bv",
            Self::StoreAccdata => "ArmStl64bv0",
        }
    }

    #[cfg(feature = "arm64")]
    pub(crate) const fn guest_kind(self) -> u8 {
        match self {
            Self::Load => 4,
            Self::Store => 5,
            Self::StoreStatus => 6,
            Self::StoreAccdata => 7,
        }
    }

    pub(crate) fn operands(self, word: u32) -> Vec<architectura_core::OperandView> {
        use crate::arm64::regmap::gpr;
        use architectura_core::{DecodedImmediate, MemoryView, OperandView};
        let mut operands = Vec::new();
        if matches!(self, Self::StoreStatus | Self::StoreAccdata) {
            let rs = (word >> 16) & 31;
            let status = if rs == 31 {
                crate::arm64::regmap::XZR
            } else {
                rs
            };
            operands.push(OperandView::Register(gpr(status, 64)));
        }
        let rt = word & 31;
        operands.extend((rt..rt + 8).map(|reg| OperandView::Register(gpr(reg, 64))));
        let rn = (word >> 5) & 31; // The architectural SP has canonical index 31.
        operands.push(OperandView::Memory(MemoryView::base(gpr(rn, 64), 512)));
        operands.push(OperandView::Immediate(
            DecodedImmediate::try_from_u64(word.into(), 32).unwrap(),
        ));
        operands
    }

    pub(crate) fn disassembly(self, word: u32) -> String {
        let transfer = word & 31;
        let rn = (word >> 5) & 31;
        let base = if rn == 31 {
            "sp".to_string()
        } else {
            format!("x{rn}")
        };
        let status = if matches!(self, Self::StoreStatus | Self::StoreAccdata) {
            let rs = (word >> 16) & 31;
            if rs == 31 {
                "xzr, ".to_string()
            } else {
                format!("x{rs}, ")
            }
        } else {
            String::new()
        };
        format!(
            "{} {status}x{transfer}, [{base}]",
            self.mnemonic().to_ascii_lowercase()
        )
    }
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<u8> {
    use farm64::Code;
    let kind = match insn.code() {
        Code::Ld64b => 0,
        Code::St64b => 1,
        Code::St64bv => 2,
        Code::St64bv0 => 3,
        _ => return None,
    };
    let farm64::Operand::Reg { reg, .. } = insn.op(usize::from(kind >= 2)) else {
        return None;
    };
    if reg.number() > 22 || reg.number() & 1 != 0 {
        return None;
    }
    Some(kind)
}
#[cfg(feature = "arm64")]
pub(crate) fn guest_form(i: &farm64::Instruction) -> Option<u8> {
    OrderedTransfer::decode(i.word())
        .map(OrderedTransfer::guest_kind)
        .or_else(|| form(i))
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    prototype_for(route(form(insn)?))
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let kind = form(insn)?;
    let status = usize::from(kind >= 2);
    let farm64::Operand::Reg { reg, .. } = insn.op(status) else {
        return None;
    };
    let mut out = Vec::new();
    if status != 0 {
        out.push(crate::arm64::decode::convert_operand(insn, 0).ok()?);
    }
    for i in 0..8 {
        out.push(architectura_core::OperandView::Register(
            crate::arm64::regmap::gpr(u32::from(reg.number()) + i, 64),
        ));
    }
    out.push(crate::arm64::decode::convert_operand(insn, status + 1).ok()?);
    out.push(architectura_core::OperandView::Immediate(
        architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
    ));
    Some(out)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::memext_ls64::program_for(name)
}
#[cfg(feature = "arm64")]
pub(crate) fn route(kind: u8) -> &'static str {
    ["LD64B", "ST64B", "ST64BV", "ST64BV0"][usize::from(kind)]
}
