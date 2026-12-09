//! Feature-disabled and fine-grained trap paths from the Arm September 2026
//! CheckPSBTrap and CheckTSBTrap pseudocode. Active profiling and tracing are
//! guest services.

use super::contract;
use crate::arm64::unprivileged::ExceptionLevel;
use crate::reference::{BitVector, EnvironmentError, OpaqueInvocation, OpaqueResult, StateDelta};
use architectura_core::{FaultClass, FaultKind, FaultTrigger};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProfilingControls {
    /// FEAT_SPE.
    pub implemented: bool,
    pub fgt: bool,
    pub spe_v1p5: bool,
    /// HFGITR_EL2.PSBCSYNC.
    pub trap_instruction: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceControls {
    /// FEAT_TRF.
    pub implemented: bool,
    pub fgt2: bool,
    pub trbe_v1p1: bool,
    /// HFGITR2_EL2.TSBCSYNC.
    pub trap_instruction: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct El3Controls {
    pub fgt_en: bool,
    pub fgt_en2: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Policy {
    pub current_el: ExceptionLevel,
    pub el2_enabled: bool,
    pub in_host: bool,
    /// None denotes an implementation without EL3.
    pub el3: Option<El3Controls>,
    /// None retains the guest-owned binding for this instruction.
    pub profiling: Option<ProfilingControls>,
    /// None retains the guest-owned binding for this instruction.
    pub trace: Option<TraceControls>,
}

#[derive(Clone, Copy)]
enum Form {
    Psb,
    Tsb,
}

#[derive(Clone, Copy)]
pub(super) struct Action {
    form: Form,
    trap: bool,
}

impl Policy {
    pub(super) fn action(self, i: OpaqueInvocation<'_>) -> Option<Action> {
        let form = match (
            i.descriptor.identity.name.as_str(),
            i.descriptor.identity.revision,
        ) {
            ("aarch64.hint.psb", 0) => Form::Psb,
            ("aarch64.system.tsb.binding", 0) => Form::Tsb,
            _ => return None,
        };
        let (implemented, fine_grained, el3_allows) = match form {
            Form::Psb => {
                let controls = self.profiling?;
                (
                    controls.implemented,
                    controls.fgt && controls.spe_v1p5 && controls.trap_instruction,
                    self.el3.is_none_or(|el3| el3.fgt_en),
                )
            }
            Form::Tsb => {
                let controls = self.trace?;
                (
                    controls.implemented,
                    controls.fgt2 && controls.trbe_v1p1 && controls.trap_instruction,
                    self.el3.is_none_or(|el3| el3.fgt_en2),
                )
            }
        };
        if !implemented {
            return Some(Action { form, trap: false });
        }
        let trap = fine_grained
            && el3_allows
            && matches!(self.current_el, ExceptionLevel::El0 | ExceptionLevel::El1)
            && self.el2_enabled
            && !self.in_host;
        trap.then_some(Action { form, trap: true })
    }
}

impl Action {
    pub(super) fn invoke(self, i: OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError> {
        let (inputs, fault_name, iss): (&[u16], _, _) = match self.form {
            Form::Psb => (&[], "aarch64.hint.psb.trap.el2", 3),
            Form::Tsb => (&[32, 64, 64, 64, 64], "aarch64.hint.tsb.trap.el2", 4),
        };
        contract(i, inputs, &[])?;
        if matches!(self.form, Form::Tsb) && i.arguments[0].low_u64() != 0xd503_225f {
            return Err(EnvironmentError::failure("AArch64 TSB", "invalid encoding"));
        }
        let fault = self.trap.then(|| {
            // Exception_OtherTrap is EC 0x0a. These are 32-bit A64 instructions.
            let esr = (0x0a << 26) | (1 << 25) | iss;
            EnvironmentError::architectural_fault_with_value(
                FaultKind::new(fault_name, FaultTrigger::Privileged, FaultClass::Fault),
                BitVector::from_u64(esr, 32).unwrap(),
            )
        });
        Ok(OpaqueResult {
            outputs: Vec::new(),
            effects: Some(StateDelta::default()),
            fault,
        })
    }
}
