//! ESB for a guest with AArch64 EL1 and EL2 and no physical or delegated SError source.
//!
//! The policy admits the FEAT_RAS-disabled NOP and the masked virtual path
//! from Arm ARM M.d D20.5 and the September 2026 AArch64_vESBOperation ASL.
//! Unmasked virtual delivery stays with the embedding.

use super::{contract, write, GuestEnvironment};
use crate::arm64::regmap::{
    pstate_exception_level, HCR_EL2, PSTATE_A, REG_HCR_EL2, REG_PSTATE, REG_VSESR_EL2, VDISR_EL2,
};
use crate::arm64::unprivileged::ExceptionLevel;
use crate::reference::{EnvironmentError, OpaqueInvocation, OpaqueResult, StateDelta};

const HCR_VSE: u64 = 1 << 8;
const VDISR_DEFERRED: u64 = 1 << 31;
const VSESR_SYNDROME_MASK: u64 = (1 << 25) - 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtualControls {
    pub current_el: ExceptionLevel,
    /// EL2Enabled() for the current security state.
    pub el2_enabled: bool,
    pub effective_tge: bool,
    pub effective_amo: bool,
    pub effective_tmea: bool,
    /// PSTATE.A, halting debug state, or EL1 external-debug interrupt disable.
    pub masked: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveVirtualControls {
    /// EL2Enabled() for the current security state.
    pub el2_enabled: bool,
    pub effective_tge: bool,
    pub effective_amo: bool,
    pub effective_tmea: bool,
    /// Halting debug state or EL1 external-debug interrupt disable. The
    /// PSTATE.A mask and current EL come from the live packed PSTATE bank.
    pub external_masked: bool,
}

/// Explicit opt-in for the ESB cases the reference guest can execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    RasAbsent,
    /// The embedding guarantees AArch64 at EL1 and EL2 and no physical
    /// or delegated errors for ESB to synchronize. HCR_EL2.VSE supplies the
    /// live virtual pending state and VSESR_EL2 supplies its syndrome.
    Aarch64VirtualOnly(VirtualControls),
    /// The same virtual-only guest with live PSTATE mode and SError mask.
    Aarch64VirtualOnlyLivePstate(LiveVirtualControls),
}

#[derive(Clone, Copy)]
pub(super) enum Action {
    NoMutation,
    DeferIfPending,
    CheckLivePstate { external_masked: bool },
}

fn lower_el(level: ExceptionLevel) -> bool {
    matches!(level, ExceptionLevel::El0 | ExceptionLevel::El1)
}

impl Policy {
    pub(super) fn action(self, i: OpaqueInvocation<'_>) -> Option<Action> {
        if i.descriptor.identity.revision != 0 || i.descriptor.identity.name != "aarch64.hint.esb" {
            return None;
        }
        match self {
            Self::RasAbsent => Some(Action::NoMutation),
            Self::Aarch64VirtualOnly(controls) => {
                let routes_virtual = lower_el(controls.current_el)
                    && controls.el2_enabled
                    && !controls.effective_tge
                    && (controls.effective_amo || controls.effective_tmea);
                if routes_virtual {
                    // The embedding owns asynchronous exception delivery even
                    // when the pending state is currently clear.
                    controls.masked.then_some(Action::DeferIfPending)
                } else {
                    Some(Action::NoMutation)
                }
            }
            Self::Aarch64VirtualOnlyLivePstate(controls) => {
                let routes_virtual = controls.el2_enabled
                    && !controls.effective_tge
                    && (controls.effective_amo || controls.effective_tmea);
                Some(if routes_virtual {
                    Action::CheckLivePstate {
                        external_masked: controls.external_masked,
                    }
                } else {
                    Action::NoMutation
                })
            }
        }
    }
}

impl Action {
    pub(super) fn mutation_bound(self) -> usize {
        match self {
            Self::NoMutation => 0,
            Self::DeferIfPending | Self::CheckLivePstate { .. } => 2,
        }
    }

    pub(super) fn invoke<E: GuestEnvironment>(
        self,
        env: &mut E,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        contract(i, &[], &[])?;
        let mut delta = StateDelta::default();
        let defer = match self {
            Self::NoMutation => false,
            Self::DeferIfPending => true,
            Self::CheckLivePstate { external_masked } => {
                let pstate = env.read_register(REG_PSTATE)?.low_u64();
                let level = pstate_exception_level(pstate).ok_or_else(|| {
                    EnvironmentError::unsupported("AArch64 ESB", "invalid A64 PSTATE mode")
                })?;
                let lower = lower_el(level);
                if lower && !external_masked && pstate & PSTATE_A == 0 {
                    return Err(EnvironmentError::unsupported(
                        "AArch64 ESB",
                        "unmasked SError delivery requires an explicit guest binding",
                    ));
                }
                lower
            }
        };
        if defer {
            let hcr = env.read_register(REG_HCR_EL2)?.low_u64();
            if hcr & HCR_VSE != 0 {
                let syndrome = env.read_register(REG_VSESR_EL2)?.low_u64();
                let vdisr = VDISR_DEFERRED | (syndrome & VSESR_SYNDROME_MASK);
                write(env, &mut delta, VDISR_EL2, 64, vdisr)?;
                write(env, &mut delta, HCR_EL2, 64, hcr & !HCR_VSE)?;
            }
        }
        Ok(OpaqueResult {
            outputs: Vec::new(),
            effects: Some(delta),
            fault: None,
        })
    }
}
