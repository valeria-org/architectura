//! DAIF in the live AArch64 PSTATE bank.
//!
//! Arm's September 2026 MSR (immediate) and DAIF pages share the A64 masks.
//! The instruction reports a synchronous trap before any mutation. Exception
//! entry and asynchronous interrupt arbitration belong to the embedding.

use super::{GuestEnvironment, bv, contract};
use crate::arm64::{
    daif::Access,
    gcs::system_access_esr,
    regmap::{PSTATE_DAIF, REG_HCR_EL2, REG_PSTATE, XZR, pstate_exception_level},
    unprivileged::ExceptionLevel::El0,
};
use crate::reference::{
    EnvironmentError, OpaqueInvocation, OpaqueResult, RegisterDelta, StateDelta,
};
use architectura_core::{
    FaultClass, FaultKind, FaultTrigger, ObservableFacets, OpaqueFaultBehavior, RegisterWritePolicy,
};

const HCR_TGE: u64 = 1 << 27;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Policy {
    /// SCTLR_EL1().UMA for the EL1&0 regime.
    pub el1_uma: bool,
    /// None means EL2Enabled() is false in the current security state.
    pub el2: Option<El2Controls>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct El2Controls {
    /// FEAT_VHE is implemented and EL2 does not use AArch32.
    pub vhe_aarch64: bool,
    /// EffectiveHCR_EL2_E2H(), resolved by the embedding. HCR_EL2.TGE
    /// is read from the live register when an EL0 access needs it.
    pub effective_e2h: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Operation {
    access: Access,
    word: u32,
}

impl Operation {
    pub(super) fn decode(i: OpaqueInvocation<'_>) -> Option<Self> {
        if i.descriptor.identity.revision != 2 {
            return None;
        }
        let (word, prefix) = i.arguments.split_last()?;
        if word.bits() != 32 {
            return None;
        }
        let word = word.low_u64() as u32;
        let access = Access::from_word(word)?;
        match (access, i.descriptor.identity.name.as_str(), prefix) {
            (Access::Read, "arm.mrs", [selector]) if selector.bits() == 16 => {}
            (Access::Write, "arm.msr", [selector, value])
                if selector.bits() == 16 && value.bits() == 64 => {}
            (Access::Set | Access::Clear, "arm.msr.pstate", [selector, value])
                if selector.bits() <= 64 && value.bits() <= 64 => {}
            _ => return None,
        }
        Some(Self { access, word })
    }

    fn check(self, i: OpaqueInvocation<'_>) -> Result<usize, EnvironmentError> {
        match self.access {
            Access::Read => contract(i, &[16, 32], &[64])?,
            Access::Write => contract(i, &[16, 64, 32], &[])?,
            Access::Set | Access::Clear => {
                let inputs = [i.arguments[0].bits(), i.arguments[1].bits(), 32];
                contract(i, &inputs, &[])?;
            }
        }
        let valid = if self.access.register() {
            i.arguments[0].low_u64() == u64::from((self.word >> 5) as u16)
        } else {
            i.arguments[1].low_u64() == Access::immediate(self.word)
        };
        if !valid {
            return Err(EnvironmentError::failure(
                "AArch64 DAIF",
                "encoding disagrees with the decoded selector or immediate",
            ));
        }
        Ok(i.arguments.len() - 1)
    }

    pub(super) fn mutation_bound(self) -> usize {
        usize::from(self.access != Access::Read)
    }

    pub(super) fn invoke<E: GuestEnvironment>(
        self,
        env: &mut E,
        policy: Policy,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.check(i)?;
        let pstate = env.read_register(REG_PSTATE)?.low_u64();
        let level = pstate_exception_level(pstate).ok_or_else(|| {
            EnvironmentError::unsupported("AArch64 DAIF", "invalid A64 PSTATE mode")
        })?;
        let mut effects = StateDelta::default();
        if level == El0
            && let Some(fault) = policy.el0_trap(env, self.word)?
        {
            return Ok(OpaqueResult {
                outputs: Vec::new(),
                effects: Some(effects),
                fault: Some(fault),
            });
        }
        let outputs = if self.access == Access::Read {
            vec![bv(pstate & PSTATE_DAIF, 64)]
        } else {
            let new_masks = match self.access {
                Access::Read => unreachable!(),
                Access::Write if Access::rt(self.word) == XZR => 0,
                Access::Write => i.arguments[1].low_u64() & PSTATE_DAIF,
                Access::Set => (pstate & PSTATE_DAIF) | (Access::immediate(self.word) << 6),
                Access::Clear => (pstate & PSTATE_DAIF) & !(Access::immediate(self.word) << 6),
            };
            let value = bv((pstate & !PSTATE_DAIF) | new_masks, 64);
            let write_policy = RegisterWritePolicy::Default;
            let previous = env.write_register(REG_PSTATE, &value, write_policy)?;
            effects.registers.push(RegisterDelta {
                register: REG_PSTATE,
                previous,
                value,
                policy: write_policy,
            });
            Vec::new()
        };
        Ok(OpaqueResult {
            outputs,
            effects: Some(effects),
            fault: None,
        })
    }
}

impl Policy {
    fn el0_trap<E: GuestEnvironment>(
        self,
        env: &mut E,
        word: u32,
    ) -> Result<Option<EnvironmentError>, EnvironmentError> {
        let (tge, in_host) = if let Some(el2) = self.el2 {
            let host_eligible = el2.vhe_aarch64 && el2.effective_e2h;
            let needs_tge = host_eligible || !self.el1_uma;
            let tge = needs_tge && env.read_register(REG_HCR_EL2)?.low_u64() & HCR_TGE != 0;
            (tge, tge && host_eligible)
        } else {
            (false, false)
        };
        if !in_host && self.el1_uma {
            return Ok(None);
        }
        let target = if tge {
            "aarch64.system_access.trap_el2"
        } else {
            "aarch64.system_access.trap_el1"
        };
        Ok(Some(EnvironmentError::architectural_fault_with_value(
            FaultKind::new(target, FaultTrigger::Privileged, FaultClass::Fault),
            bv(u64::from(system_access_esr(word)), 32),
        )))
    }
}

pub(super) fn invoke_legacy<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    execute: impl FnOnce(&mut E, OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    let count = Operation::decode(i)
        .ok_or_else(|| EnvironmentError::failure("AArch64 DAIF", "invalid DAIF binding"))?
        .check(i)?;
    let mut descriptor = i.descriptor.clone();
    descriptor.identity.revision = 0;
    descriptor.inputs.truncate(count);
    descriptor.registers.clear();
    descriptor.faults = OpaqueFaultBehavior::None;
    descriptor.fidelity.facets = ObservableFacets::EXTERNAL.union(ObservableFacets::ORDERING);
    execute(
        env,
        OpaqueInvocation {
            descriptor: &descriptor,
            arguments: &i.arguments[..count],
            ..i
        },
    )
}
