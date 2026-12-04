//! Scalar checked-pointer (FEAT_CPA) and MTE data-processing route selection.
//! The semantics are `semantics/arm64/sysptr_pointer.asem`.
use crate::arm64::programs::sysptr_pointer as generated;
use architectura_core::{DecodeFeature, SemProgram};

/// ID_AA64ISAR3_EL1.CPA distinguishes instruction availability from the
/// ability to enable checks through SCTLR2_ELx.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CpaLevel {
    #[default]
    None,
    Cpa,
    Cpa2,
}

impl CpaLevel {
    pub const fn from_isar3(isar3: u64) -> Option<Self> {
        match isar3 & 15 {
            0 => Some(Self::None),
            1 => Some(Self::Cpa),
            2 => Some(Self::Cpa2),
            _ => None,
        }
    }

    pub const fn instructions(self) -> bool {
        !matches!(self, Self::None)
    }

    pub const fn decode_feature(self) -> Option<DecodeFeature> {
        if self.instructions() {
            Some(super::ARM64_FEATURE_CPA)
        } else {
            None
        }
    }
}

/// Effective checked pointer arithmetic for the current access regime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpaPolicy {
    level: CpaLevel,
    addition: bool,
    multiply: bool,
    check_address_increment: bool,
}

impl CpaPolicy {
    /// Supply the SCTLR2_ELx selected by TranslationRegime, or zero when
    /// access to that register is disabled. EL0 selects CPTA0 and CPTM0.
    pub const fn from_sctlr2(level: CpaLevel, sctlr2: u64, el0: bool, halted: bool) -> Self {
        let shift = if el0 { 1 } else { 0 };
        let addition =
            matches!(level, CpaLevel::Cpa2) && !halted && sctlr2 & (1 << (9 + shift)) != 0;
        let multiply = addition && sctlr2 & (1 << (11 + shift)) != 0;
        Self {
            level,
            addition,
            multiply,
            check_address_increment: false,
        }
    }

    /// Select whether sequential accesses take the checked alternative of
    /// Arm's constrained-unpredictable AddressIncrement. AddressAdd is
    /// always governed by the effective CPTA control.
    pub const fn with_checked_address_increment(mut self, checked: bool) -> Self {
        self.check_address_increment = checked;
        self
    }

    pub const fn address_increment(self, base: u64, offset: u64) -> u64 {
        if self.check_address_increment {
            self.address_add(base, offset)
        } else {
            base.wrapping_add(offset)
        }
    }

    pub const fn checks_address_increment(self) -> bool {
        self.addition && self.check_address_increment
    }

    /// EffectiveCPTA in bit 0 and EffectiveCPTM in bit 1.
    pub const fn controls(self) -> u8 {
        self.addition as u8 | (self.multiply as u8) << 1
    }

    pub const fn instructions(self) -> bool {
        self.level.instructions()
    }

    /// Arm AddressAdd returns the logical virtual address. Translation and
    /// allocation tag checking use that result as a separate step.
    pub const fn address_add(self, base: u64, offset: u64) -> u64 {
        let result = base.wrapping_add(offset);
        let previous_detection = (base >> 55 ^ base >> 54) & 1 != 0;
        if self.addition && (previous_detection || result >> 56 != base >> 56) {
            let high = base & (u64::MAX << 55);
            let low = result & ((1 << 54) - 1);
            high | low | ((!base >> 55 & 1) << 54)
        } else {
            result
        }
    }
}

#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    use farm64::Code;
    generated::program_for(match insn.code() {
        Code::Addpt => "ADDPT",
        Code::Subpt => "SUBPT",
        Code::Maddpt => "MADDPT",
        Code::Msubpt => "MSUBPT",
        Code::AddgImm => "ADDG",
        Code::SubgImm => "SUBG",
        Code::SubpDp => "SUBP",
        Code::SubpsDp => "SUBPS",
        Code::GmiDp => "GMI",
        Code::IrgDp => "IRG",
        _ => return None,
    })
}

pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    generated::program_for(name)
}
