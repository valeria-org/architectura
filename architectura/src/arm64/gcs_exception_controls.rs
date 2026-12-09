//! Resolved controls for Arm's ELFromSPSR, IllegalExceptionReturn,
//! AArch64_CheckForERetTrap and AArch64_TakeException.

use super::{Mode, EXLOCK_MASK};
use crate::arm64::{gcs::exception_registers::EffectiveNv, unprivileged::ExceptionLevel};
use ExceptionLevel::{El0, El1, El2, El3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionState {
    Aarch64,
    Aarch32,
    /// EL0 under an AArch64 regime that permits both widths.
    Either,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LowerSecurity {
    #[default]
    NonSecure,
    Secure,
    Realm,
    /// Effective SCR_EL3.NSE:NS is 0b10 on an RME PE.
    RootOnly,
}

/// Effective controls after resolving features and higher-level registers.
/// `None` in `execution` represents an unimplemented exception level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Regime {
    pub execution: [Option<ExecutionState>; 4],
    pub security_below_el3: LowerSecurity,
    pub secure_el2_enabled: bool,
    pub el2_enabled: bool,
    pub el0_in_host: bool,
    pub hcr_tge: bool,
    pub effective_nv: EffectiveNv,
    /// Effective HCRX_EL2.NVTGE after SCR2, FEAT_NV3 and HCRX checks.
    pub effective_nvtge: bool,
    pub nvhcr_tge: bool,
    /// Effective HFGITR_EL2.ERET after feature and SCR gating.
    pub eret_fgt: bool,
}

impl Default for Regime {
    fn default() -> Self {
        Self {
            execution: [
                Some(ExecutionState::Aarch64),
                Some(ExecutionState::Aarch64),
                None,
                None,
            ],
            security_below_el3: LowerSecurity::NonSecure,
            secure_el2_enabled: false,
            el2_enabled: false,
            el0_in_host: false,
            hcr_tge: false,
            effective_nv: EffectiveNv::default(),
            effective_nvtge: false,
            nvhcr_tge: false,
            eret_fgt: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReturnInstruction {
    Plain,
    KeyA,
    KeyB,
}

impl ReturnInstruction {
    pub const fn from_word(word: u32) -> Option<Self> {
        match word {
            0xd69f03e0 => Some(Self::Plain),
            0xd69f0bff => Some(Self::KeyA),
            0xd69f0fff => Some(Self::KeyB),
            _ => None,
        }
    }

    /// `EC=0x1a`, `IL=1`, and bits `1:0` from `AArch64_CheckForERetTrap`.
    pub const fn trap_esr(self) -> u32 {
        0x6a00_0000
            | match self {
                Self::Plain => 0,
                Self::KeyA => 2,
                Self::KeyB => 3,
            }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReturnTrap {
    None,
    El2,
    /// Read the raw SPSR mode before deciding whether EL2 traps.
    El2IfSavedElBelowEl2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReturnSelection {
    Aarch64(Mode),
    /// A valid target that needs the embedding's AArch32 execution state.
    Aarch32,
    Illegal,
}

impl Regime {
    pub(crate) fn aarch64(self, level: ExceptionLevel) -> bool {
        matches!(
            self.execution[level as usize],
            Some(ExecutionState::Aarch64 | ExecutionState::Either)
        )
    }

    fn aarch32(self, level: ExceptionLevel) -> bool {
        matches!(
            self.execution[level as usize],
            Some(ExecutionState::Aarch32 | ExecutionState::Either)
        )
    }

    fn nvtge(self) -> bool {
        self.el2_enabled && self.effective_nv.bits() == 5 && self.effective_nvtge
    }

    pub fn early_return_trap(self, from: ExceptionLevel) -> ReturnTrap {
        if from != El1 || !self.el2_enabled {
            ReturnTrap::None
        } else if self.eret_fgt {
            ReturnTrap::El2
        } else if self.effective_nv.bits() & 1 == 0 {
            ReturnTrap::None
        } else if !self.nvtge() {
            ReturnTrap::El2
        } else if self.nvhcr_tge {
            ReturnTrap::None
        } else {
            ReturnTrap::El2IfSavedElBelowEl2
        }
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) fn save_virtual_el2(self, from: ExceptionLevel, to: ExceptionLevel) -> bool {
        from == El1
            && to == El1
            && self.el2_enabled
            && matches!(self.effective_nv.bits(), 1 | 5 | 7)
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) fn lower_vector_is_aarch32(self, from: ExceptionLevel, to: ExceptionLevel) -> bool {
        let lower = match to {
            El3 if self.el2_enabled => El2,
            El3 => El1,
            El2 if from == El0 && self.el0_in_host => El0,
            El2 => El1,
            El1 | El0 => El0,
        };
        self.execution[lower as usize] == Some(ExecutionState::Aarch32)
    }

    pub fn select_return(
        self,
        source: u64,
        from: Mode,
        spsr: u64,
        exlock_enabled: bool,
    ) -> ReturnSelection {
        let from_el = from.exception_level();
        let raw_el = (spsr >> 2) & 3;
        let aarch32 = spsr & 16 != 0;
        let mode = if aarch32 {
            None
        } else {
            let remap = from_el == El1 && raw_el == 2 && self.nvtge();
            Mode::from_pstate(if remap { (spsr & !0xc) | 4 } else { spsr })
        };
        let target = if aarch32 {
            let el = match spsr & 0x1f {
                0x10 => El0,
                0x11 | 0x12 | 0x13 | 0x17 | 0x1b | 0x1f => El1,
                0x1a => El2,
                0x16 => El3,
                _ => return ReturnSelection::Illegal,
            };
            if !self.aarch32(el) {
                return ReturnSelection::Illegal;
            }
            el
        } else if let Some(mode) = mode.filter(|m| self.aarch64(m.exception_level())) {
            mode.exception_level()
        } else {
            return ReturnSelection::Illegal;
        };
        let secure = self.security_below_el3 == LowerSecurity::Secure;
        let have_el3 = self.execution[El3 as usize].is_some();
        let invalid_el2_security =
            target == El2 && have_el3 && secure && (aarch32 || !self.secure_el2_enabled);
        let trapped_el1_regime = self.el2_enabled
            && self.hcr_tge
            && target == El1
            && (!secure || self.secure_el2_enabled);
        let illegal_guest_return = from_el == El1 && raw_el == 1 && self.nvtge() && self.nvhcr_tge;
        let locked_return = from_el == target && exlock_enabled && source & EXLOCK_MASK == 0;
        if (target as u8 > from_el as u8)
            || (target != El3 && self.security_below_el3 == LowerSecurity::RootOnly)
            || invalid_el2_security
            || trapped_el1_regime
            || illegal_guest_return
            || locked_return
        {
            ReturnSelection::Illegal
        } else if let Some(mode) = mode {
            ReturnSelection::Aarch64(mode)
        } else {
            ReturnSelection::Aarch32
        }
    }
}
