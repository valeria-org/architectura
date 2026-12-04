//! Access decisions for the AArch64 TLBI and TLBIP system instructions.
use architectura_core::EnabledFeatures;

use super::{
    EntryContext, Granule, Operation, Regime, Scope, SecurityState, Tlbi, FEATURE_RME,
    FEATURE_TLBID,
};

/// Register state and effective controls for TLBI access checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessState {
    pub current_el: u8,
    /// EL2Enabled() for the issuing PE's security state.
    pub el2_enabled: bool,
    pub hcr_el2: u64,
    pub hcrx_el2: u64,
    pub hfgitr_el2: u64,
    /// FEAT_EVT2 implements HCR_EL2.TTLBIS and TTLBOS.
    pub evt2_implemented: bool,
    /// FEAT_FGT && (!HaveEL(EL3) || SCR_EL3.FGTEn).
    pub fgt_enabled: bool,
    pub hcx_implemented: bool,
    pub hcrx_enabled: bool,
    /// The low bit of EffectiveHCR_EL2_NVx().
    pub effective_nv: bool,
    /// EffectiveHCRX_EL2_NVTGE(), including its FEAT_NV3 and EL3 gates.
    pub effective_nvtge: bool,
    pub virtual_tge: bool,
    /// FEAT_S1POE2 && FGDTState.E0 for execution at EL3.
    pub el3_fine_grained_trap: bool,
    /// ValidSecurityStateAtEL(EL1) is false under the current RME settings.
    pub invalid_el1_security: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessDecision {
    Execute,
    ExecuteStage1Only,
    NoEffect,
    Undefined,
    Trap(SystemAccessTrap),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemAccessTrap {
    pub target_el: u8,
    /// ESR with IL set and the system instruction's EC and ISS.
    pub esr: u32,
}

/// Effective controls needed to construct the translation-cache selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranslationState {
    /// SecurityStateAtEL(EL1) or SecurityStateAtEL(EL2) for the lower regime.
    pub lower_el_security: SecurityState,
    /// ELIsInHost(EL0) and ELIsInHost(EL2) are independent inputs.
    pub host_el0: bool,
    pub host_el2: bool,
    /// Effective VMID(), including the implemented width.
    pub vmid: u16,
    /// FEAT_TTL support reported by the platform.
    pub ttl_implemented: bool,
    pub lpa2: bool,
    pub pa_bits: u8,
    pub gpt_granule: Option<Granule>,
}

impl AccessDecision {
    /// Resolve the cache context of an admitted operation.
    pub fn translation_context(
        self,
        instruction: Tlbi,
        features: &EnabledFeatures,
        access: AccessState,
        state: TranslationState,
    ) -> Option<EntryContext> {
        use Operation::*;
        let stage1_only = match self {
            Self::Execute => false,
            Self::ExecuteStage1Only => true,
            _ => return None,
        };
        let op1 = instruction.selector.bits >> 7;
        let operation = instruction.operation();
        let rme = features.contains(FEATURE_RME);
        let security = if op1 != 6 {
            state.lower_el_security
        } else if rme {
            SecurityState::Root
        } else {
            SecurityState::Secure
        };
        let base_regime = if op1 == 6 {
            Regime::El3
        } else if instruction.targets_el2() {
            Regime::El2
        } else {
            Regime::El1And0
        };
        let va_selected = matches!(operation, Va | RangeVa);
        let lo_host_redirect = va_selected
            && (base_regime == Regime::El1And0 || instruction.paired() && operation == RangeVa)
            || matches!(operation, Asid | VaAllAsids | RangeVaAllAsids | VmAll)
            || stage1_only;
        let regime = if (lo_host_redirect && state.host_el0)
            || (va_selected && base_regime == Regime::El2 && state.host_el2)
        {
            Regime::El2And0
        } else {
            base_regime
        };
        let use_vmid = matches!(operation, Ipa | RangeIpa | VmDirtyStage2)
            || operation == VmAllStages && !stage1_only
            || regime == Regime::El1And0 && access.el2_enabled;
        Some(EntryContext {
            security,
            regime,
            vmid: state.vmid,
            use_vmid,
            secure_el2_enabled: security == SecurityState::Secure && access.el2_enabled,
            ttl_implemented: state.ttl_implemented,
            lpa2: state.lpa2,
            tlbid_implemented: features.contains(FEATURE_TLBID),
            pa_bits: state.pa_bits,
            vmalls12_stage1_only: stage1_only,
            gpt_granule: state.gpt_granule,
        })
    }
}

impl Tlbi {
    /// HFGITR_EL2 bit selecting this instruction at EL1. This bit also
    /// selects any paired and nXS forms of the same operation.
    pub const fn fine_grained_trap_bit(self) -> Option<u8> {
        Some(match self.selector.bits {
            0x008 => 18, // VMALLE1OS
            0x009 => 19,
            0x00a => 20,
            0x00b => 21,
            0x00d => 22,
            0x00f => 23,
            0x029 => 24, // RVAE1OS
            0x02b => 25,
            0x02d => 26,
            0x02f => 27,
            0x018 => 28, // VMALLE1IS
            0x019 => 29,
            0x01a => 30,
            0x01b => 31,
            0x01d => 32,
            0x01f => 33,
            0x011 => 34, // RVAE1IS
            0x013 => 35,
            0x015 => 36,
            0x017 => 37,
            0x031 => 38, // RVAE1
            0x033 => 39,
            0x035 => 40,
            0x037 => 41,
            0x038 => 42, // VMALLE1
            0x039 => 43,
            0x03a => 44,
            0x03b => 45,
            0x03d => 46,
            0x03f => 47,
            _ => return None,
        })
    }

    /// Resolve access before reading or mutating any translation-cache state.
    /// Reserved-register choices that belong to an admitted operation are
    /// resolved separately, during delivery.
    pub fn resolve_access(self, features: &EnabledFeatures, state: AccessState) -> AccessDecision {
        use AccessDecision::*;
        use Operation::*;
        if self.missing_feature(features).is_some() {
            return Undefined;
        }
        let op1 = self.selector.bits >> 7;
        match state.current_el {
            1 => {
                if let Some(bit) = self.fine_grained_trap_bit() {
                    if state.el2_enabled && self.el1_trapped(state, bit) {
                        Trap(self.system_access_trap(2))
                    } else {
                        Execute
                    }
                } else if op1 == 4 && state.el2_enabled && state.effective_nv {
                    Trap(self.system_access_trap(2))
                } else {
                    Undefined
                }
            }
            2 if op1 != 6 => Execute,
            3 if state.el3_fine_grained_trap => Trap(self.system_access_trap(3)),
            3 => {
                let operation = self.operation();
                if matches!(operation, GptAll | GptRange) || op1 == 6 {
                    return Execute;
                }
                if !state.el2_enabled {
                    match operation {
                        Ipa | RangeIpa | VmDirtyStage2 => return NoEffect,
                        VmAllStages => return ExecuteStage1Only,
                        _ if self.targets_el2() => return Undefined,
                        _ => {}
                    }
                }
                if features.contains(FEATURE_RME) && state.invalid_el1_security {
                    NoEffect
                } else {
                    Execute
                }
            }
            _ => Undefined,
        }
    }

    const fn targets_el2(self) -> bool {
        self.selector.bits >> 7 == 4
            && matches!(
                self.operation(),
                Operation::All | Operation::Va | Operation::RangeVa
            )
            && self.selector.bits & 7 != 4 // ALLE1 has the same op1 as ALLE2.
    }

    fn el1_trapped(self, state: AccessState, fgt_bit: u8) -> bool {
        let (scope_mask, nv_suppress_bit) = match self.encoded_scope() {
            Scope::Local => (0, 32),
            Scope::InnerShareable => (1 << 54, 33),
            Scope::OuterShareable => (1 << 55, 34),
        };
        let coarse = state.hcr_el2 & (1 << 25) != 0
            || state.evt2_implemented && state.hcr_el2 & scope_mask != 0;
        let suppress_coarse = state.effective_nvtge
            && state.virtual_tge
            && state.hcrx_el2 & (1 << nv_suppress_bit) != 0;
        let fine_grained = state.fgt_enabled && state.hfgitr_el2 & (1 << fgt_bit) != 0;
        let fgt_applies = !self.explicit_nxs()
            || state.hcx_implemented && (!state.hcrx_enabled || state.hcrx_el2 & (1 << 4) == 0);
        coarse && !suppress_coarse || fine_grained && fgt_applies
    }

    const fn system_access_trap(self, target_el: u8) -> SystemAccessTrap {
        let op1 = self.selector.bits as u32 >> 7;
        let crm_op2 = self.selector.bits as u32 & 127;
        let crn = 8 | self.explicit_nxs() as u32;
        // For TLBIP the ISS records Rt[4:1]. Bit 5 is RES0.
        let (ec, rt) = if self.paired() {
            (0x14, self.rt() as u32 & !1)
        } else {
            (0x18, self.rt() as u32)
        };
        let iss = (1 << 20) // op0
            | ((crm_op2 & 7) << 17)
            | (op1 << 14)
            | (crn << 10)
            | (rt << 5)
            | ((crm_op2 >> 3) << 1);
        SystemAccessTrap {
            target_el,
            esr: (ec << 26) | (1 << 25) | iss,
        }
    }
}
