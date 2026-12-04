//! Secure EL1&0 recipients of PE broadcasts, following Arm IHI 0070 G.b §3.17.
use super::{
    Address, CacheMutations, Completion, Delivery, EntrySelection, Operation, Recipient, Regime,
    SecurityState, Stage, TranslationEntry,
};

/// Effective broadcast controls for the Secure programming interface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmmuBroadcastControls {
    /// SMMU_IDR0.BTM.
    pub btm: bool,
    /// SMMU_S_CR2.PTM.
    pub ptm: bool,
    /// The SMMU's optional behavior when PTM is set.
    pub receive_with_ptm: bool,
}

/// Secure VMID group matching from SMMU_S_CR0.VMW.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SmmuVmid {
    wide: bool,
    wildcard_bits: u8,
}

impl SmmuVmid {
    pub const fn from_controls(vmid16: bool, vmw_implemented: bool, secure_cr0: u32) -> Self {
        let vmw = (secure_cr0 >> 6 & 7) as u8;
        // Reserved VMW values behave as zero.
        Self {
            wide: vmid16,
            wildcard_bits: if vmw_implemented && vmw <= 4 { vmw } else { 0 },
        }
    }

    const fn matches(self, operand: u16, tag: u16) -> bool {
        (self.wide || (operand | tag) <= 0xff)
            && operand >> self.wildcard_bits == tag >> self.wildcard_bits
    }
}

/// A System MMU receiving a Secure EL1&0 stage 1 or stage 2 broadcast.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecureSmmu {
    pub broadcast: SmmuBroadcastControls,
    /// Secure stage 1 translation is implemented.
    pub stage1: bool,
    /// SMMU_S_IDR1.SEL2, which enables Secure stage 2.
    pub sel2: bool,
    pub vmid: SmmuVmid,
}

/// A guest-owned unlocked SMMU TLB entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmmuTranslation {
    pub translation: TranslationEntry,
    /// CD.ASET for stage 1. This has no effect on stage 2-only entries.
    pub private_asid: bool,
}

/// A received Secure EL1&0 broadcast with its System MMU VMID scope.
#[derive(Clone, Copy, Debug)]
pub struct SecureSmmuInvalidation {
    selection: EntrySelection,
    smmu: SecureSmmu,
    tlbi_completion: Completion,
}

impl EntrySelection {
    /// Interpret a broadcast at a System MMU in the resolved shareability
    /// domain. The topology describes an observer, so `issuer` is ignored.
    pub fn receive_secure_smmu(
        mut self,
        delivery: Delivery,
        topology: Recipient,
        smmu: SecureSmmu,
    ) -> Option<SecureSmmuInvalidation> {
        use Operation::*;
        if !delivery.reaches_peer(topology)
            || !smmu.broadcast.btm
            || smmu.broadcast.ptm && !smmu.broadcast.receive_with_ptm
            || self.context.security != SecurityState::Secure
            || self.context.regime != Regime::El1And0
            || matches!(self.address, Address::None)
            || matches!(self.operation, GptAll | GptRange | VmDirtyStage2)
        {
            return None;
        }
        let issuer_sel2 = self.context.secure_el2_enabled;
        if self.secure_vmid_scope() {
            if issuer_sel2 && !smmu.sel2 {
                // Arm permits a legacy SMMU to ignore this VMID-bearing message.
                return None;
            }
            if !issuer_sel2 {
                match self.operation {
                    Ipa | RangeIpa => return None,
                    VmAllStages => self.operation = VmAll,
                    _ => {}
                }
                self.context.vmid = 0;
            }
            self.context.use_vmid = smmu.sel2;
        }
        let stage_supported = match self.operation {
            All | VmAllStages => smmu.stage1 || smmu.sel2,
            Ipa | RangeIpa => smmu.sel2,
            _ => smmu.stage1,
        };
        if !stage_supported {
            return None;
        }
        Some(SecureSmmuInvalidation {
            selection: self,
            smmu,
            tlbi_completion: delivery.completion,
        })
    }
}

impl SecureSmmuInvalidation {
    /// Required completion for a subsequent DSB whose scope reaches this
    /// SMMU, according to IHI 0070 G.b §3.17.8.
    pub const fn required_before_dsb(self, dsb_completion: Completion) -> bool {
        !self.smmu.broadcast.ptm
            && (matches!(dsb_completion, Completion::All)
                || matches!(self.tlbi_completion, Completion::XsZero))
    }

    /// Evict matching unlocked entries.
    /// SMMU translation entries are treated as XS=0 for broadcast TLBI.
    pub fn apply(self, entries: &mut Vec<SmmuTranslation>) -> CacheMutations {
        let mut mutations = CacheMutations::default();
        entries.retain(|entry| {
            let mut candidate = entry.translation;
            let stage_supported = match candidate.stage {
                Stage::First => self.smmu.stage1,
                Stage::Second => self.smmu.sel2,
                Stage::Combined => self.smmu.stage1 && self.smmu.sel2,
            };
            if !stage_supported
                || entry.private_asid
                    && matches!(
                        self.selection.operation,
                        Operation::Asid | Operation::Va | Operation::RangeVa
                    )
            {
                return true;
            }
            if self.selection.operation != Operation::All {
                let context = self.selection.context;
                let target = context.use_vmid.then_some(context.vmid);
                match (target, candidate.vmid) {
                    (None, None) => {}
                    (Some(wanted), Some(tag)) if self.smmu.vmid.matches(wanted, tag) => {
                        candidate.vmid = target;
                    }
                    _ => return true,
                }
            }
            let matched = self.selection.matches_translation(&candidate);
            mutations.translations_invalidated += usize::from(matched);
            !matched
        });
        mutations
    }
}
