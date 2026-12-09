//! Per-PE GCS controls and system-register visibility.
//!
//! Arm DDI0487 M.d B2.6.1 and D11.2.1, and the September 2026
//! GCSEnabled, GetCurrentEXLOCKEN and AArch64_ChkFeat pseudocode.

use super::gcs::{StackPolicy, StorePolicy};
use crate::arm64::{
    gcs::{
        control_register,
        control_registers::ControlFields,
        exception_registers::WriteControls,
        exception_transition::{Mode, PSTATE},
        pointer_registers::{self, El3Permission},
        ExceptionControls,
    },
    unprivileged::ExceptionLevel::{self, El0, El1, El2, El3},
};
use crate::reference::{EnvironmentError, RegisterEnvironment, StateDelta};

const LEVELS: [ExceptionLevel; 4] = [El0, El1, El2, El3];

/// Effective upper-level gates and local GCS control-bank visibility.
///
/// The driver supplies the effective EL and trap controls. If the reference
/// exception PE is installed, its live PSTATE supplies the current EL.
/// Initialize the architectural control cells that the guest accesses. In
/// the default immediate profile, these same cells also drive indirect reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct Policy {
    pub current_el: ExceptionLevel,
    pub implemented: bool,
    /// SCR_EL3.GCSEn and the effective SDD access policy, or no EL3.
    pub el3: Option<El3Permission>,
    pub el2_enabled: bool,
    pub el0_in_host: bool,
    pub el2_in_host: bool,
    /// IsHCRXEL2Enabled() && HCRX_EL2.GCSEn.
    pub hcrx_gcs_enabled: bool,
    pub el0_tge_traps_to_el2: bool,
    pub halted_or_restarting: bool,
    visibility: Option<ContextVisibility>,
}

#[derive(Clone, Copy, Debug)]
struct ContextVisibility {
    effective: [u64; 4],
    pending: [Option<u64>; 4],
}

impl Policy {
    pub fn new(current_el: ExceptionLevel) -> Self {
        Self {
            current_el,
            implemented: true,
            ..Self::default()
        }
    }

    /// Select context-synchronized indirect reads and their initial values
    /// in EL0 through EL3 order. Direct reads still see the architectural
    /// register banks. The next local context synchronization publishes all
    /// intervening writes observed through the guest execution service.
    pub fn with_context_synchronized_controls(mut self, effective: [u64; 4]) -> Self {
        self.visibility = Some(ContextVisibility {
            effective,
            pending: [None; 4],
        });
        self
    }

    pub(super) fn observe_writes(&mut self, effects: &StateDelta) {
        let Some(visibility) = &mut self.visibility else {
            return;
        };
        for write in &effects.registers {
            if let Some(el) = LEVELS
                .into_iter()
                .find(|&el| control_register(el) == write.register)
            {
                visibility.pending[el as usize] = Some(write.value.low_u64());
            }
        }
    }

    pub(in crate::reference) fn synchronize(&mut self) {
        if let Some(visibility) = &mut self.visibility {
            for (effective, pending) in visibility.effective.iter_mut().zip(&mut visibility.pending)
            {
                if let Some(value) = pending.take() {
                    *effective = value;
                }
            }
        }
    }

    pub(super) fn current_el(
        self,
        env: &mut dyn RegisterEnvironment,
        exception_pe: Option<super::exception_transition::Profile>,
    ) -> Result<ExceptionLevel, EnvironmentError> {
        let Some(profile) = exception_pe else {
            return Ok(self.current_el);
        };
        let bits = env.read_register(PSTATE)?.low_u64();
        profile
            .mode(bits)
            .map(Mode::exception_level)
            .ok_or_else(|| {
                EnvironmentError::unsupported(
                    "AArch64 GCS controls",
                    "the current mode is outside the configured AArch64 levels",
                )
            })
    }

    fn fields(
        self,
        env: &mut dyn RegisterEnvironment,
        el: ExceptionLevel,
    ) -> Result<ControlFields, EnvironmentError> {
        let raw = match self.visibility {
            Some(visibility) => visibility.effective[el as usize],
            None => env.read_register(control_register(el))?.low_u64(),
        };
        Ok(ControlFields::from_raw(el, raw))
    }

    fn allows_gcs(self, el: ExceptionLevel) -> bool {
        self.implemented
            && (el == El3 || self.el3.is_none_or(|scr| scr == El3Permission::Enabled))
            && (matches!(el, El2 | El3)
                || !self.el2_enabled
                || self.el0_in_host
                || self.hcrx_gcs_enabled)
    }

    pub(super) fn gcs_enabled(
        self,
        env: &mut dyn RegisterEnvironment,
        el: ExceptionLevel,
    ) -> Result<bool, EnvironmentError> {
        Ok(self.allows_gcs(el) && self.fields(env, el)?.pcrsel())
    }

    pub(in crate::reference) fn exlock_enabled(
        self,
        env: &mut dyn RegisterEnvironment,
        el: ExceptionLevel,
    ) -> Result<bool, EnvironmentError> {
        Ok(self.implemented
            && el != El0
            && !self.halted_or_restarting
            && self.fields(env, el)?.exlocken())
    }

    pub(super) fn store(
        self,
        env: &mut dyn RegisterEnvironment,
        el: ExceptionLevel,
        mut store: StorePolicy,
        kind: crate::arm64::gcs::StoreKind,
    ) -> Result<StorePolicy, EnvironmentError> {
        let controls = &mut store.controls;
        controls.implemented = self.implemented;
        controls.access.current_el = el;
        controls.access.el0_is_host = self.el0_in_host;
        controls.access.virtual_el2_permissions &= self.el2_enabled;
        controls.el0_traps_to_el2 = self.el2_enabled && self.el0_tge_traps_to_el2;
        controls.el1_fgt_traps_to_el2 &= self.el2_enabled;
        if self.implemented
            && (kind == crate::arm64::gcs::StoreKind::Current || controls.access.access_el() == el)
        {
            controls.store_enabled = self.fields(env, el)?.stren();
        }
        Ok(store)
    }

    pub(super) fn stack(
        self,
        env: &mut dyn RegisterEnvironment,
        el: ExceptionLevel,
        mut stack: StackPolicy,
        pushm: bool,
    ) -> Result<(StackPolicy, bool), EnvironmentError> {
        let controls = &mut stack.controls;
        controls.implemented = self.implemented;
        controls.current_el = el;
        controls.el0_traps_to_el2 = self.el2_enabled && self.el0_tge_traps_to_el2;
        controls.el1_pushm_fgt_traps_to_el2 &= self.el2_enabled;
        let allowed = self.allows_gcs(el);
        let fields = if allowed || (pushm && self.implemented) {
            self.fields(env, el)?
        } else {
            ControlFields::from_raw(el, 0)
        };
        controls.enabled = allowed && fields.pcrsel();
        controls.pushm_enabled = fields.pushmen();
        Ok((stack, fields.rvchken()))
    }

    pub(super) fn stack_exception(
        self,
        env: &mut dyn RegisterEnvironment,
        el: ExceptionLevel,
        mut exception: ExceptionControls,
    ) -> Result<ExceptionControls, EnvironmentError> {
        exception.exlock_enabled = self.exlock_enabled(env, el)?;
        exception.el1_fgt_traps_to_el2 &= self.el2_enabled;
        Ok(exception)
    }

    pub(super) fn exception_write(
        self,
        env: &mut dyn RegisterEnvironment,
        el: ExceptionLevel,
        mut controls: WriteControls,
    ) -> Result<WriteControls, EnvironmentError> {
        controls.current_el = el;
        controls.gcs_implemented = self.implemented;
        controls.el2_host = self.el2_in_host;
        if !self.el2_enabled {
            controls.effective_nv = Default::default();
        }
        controls.exlock_enabled = self.exlock_enabled(env, el)?;
        Ok(controls)
    }

    pub(super) fn register_access(
        self,
        env: &mut dyn RegisterEnvironment,
        el: ExceptionLevel,
        mut controls: pointer_registers::AccessControls,
        el0_pointer_read: bool,
    ) -> Result<pointer_registers::AccessControls, EnvironmentError> {
        controls.current_el = el;
        controls.implemented = self.implemented;
        controls.el3 = self.el3;
        controls.el2_enabled = self.el2_enabled;
        controls.el0_in_host = self.el0_in_host;
        controls.el2_in_host = self.el2_in_host;
        controls.el0_tge_traps_to_el2 = self.el0_tge_traps_to_el2;
        if self.implemented
            && el == El0
            && el0_pointer_read
            && self.el3 != Some(El3Permission::PriorityUndefined)
        {
            controls.el0_read_allowed = self.fields(env, el)?.ntr();
        }
        Ok(controls)
    }
}
