//! Reference runtime for disabled and forced-trivial A64 TME profiles.

use super::{bv, contract, undef};
use crate::arm64::tme::{
    Access, AccessControls, Instruction, Operation, TransactionState, TRIVIAL_STATUS,
};
use crate::arm64::unprivileged::ExceptionLevel;
use crate::reference::{
    EnvironmentError, MemoryEnvironment, OpaqueInvocation, OpaqueResult, StateDelta,
};
use architectura_core::{FaultClass, FaultKind, FaultTrigger, ReservationId};

const LOCAL_MONITOR: ReservationId = ReservationId(0);

/// Effective TME controls for a PE in Non-transactional state. The caller
/// resolves instruction-boundary debug events before dispatch. Installing
/// this policy does not activate a transaction.
#[derive(Clone, Copy, Debug, Default)]
pub struct Policy {
    pub access: AccessControls,
    /// FEAT_BRBE is implemented and BranchRecordAllowed(PSTATE.EL) is true.
    /// A guest with these effects must supply a TSTART binding.
    pub branch_recording_allowed: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    Start,
    Cancel,
    Test,
    Commit,
}

impl Kind {
    pub(super) fn from_invocation(i: OpaqueInvocation<'_>) -> Option<Self> {
        if i.descriptor.identity.revision != 0 {
            return None;
        }
        match i.descriptor.identity.name.as_str() {
            "aarch64.system.tstart.binding" => Some(Self::Start),
            "aarch64.system.tcancel.binding" => Some(Self::Cancel),
            "aarch64.system.ttest.binding" => Some(Self::Test),
            "aarch64.system.tcommit.binding" => Some(Self::Commit),
            _ => None,
        }
    }

    fn decode(self, i: OpaqueInvocation<'_>) -> Result<Instruction, EnvironmentError> {
        let outputs: &[u16] = match self {
            Self::Start => &[64, 64],
            Self::Cancel | Self::Test => &[64],
            Self::Commit => &[],
        };
        contract(i, &[32, 64, 64, 64, 64], outputs)?;
        let decoded = Instruction::from_word(i.arguments[0].low_u64() as u32);
        match (self, decoded) {
            (Self::Start, Some(instruction @ Instruction::Start { .. }))
            | (Self::Cancel, Some(instruction @ Instruction::Cancel { .. }))
            | (Self::Test, Some(instruction @ Instruction::Test { .. }))
            | (Self::Commit, Some(instruction @ Instruction::Commit)) => Ok(instruction),
            _ => Err(EnvironmentError::failure(
                "AArch64 TME",
                "encoding disagrees with binding",
            )),
        }
    }
}

impl Policy {
    pub(super) fn mutation_bound(self, i: OpaqueInvocation<'_>, kind: Kind) -> usize {
        usize::from(
            !self.branch_recording_allowed
                && kind.decode(i).is_ok_and(|instruction| {
                    self.access.resolve(instruction) == Access::ForceTrivial
                }),
        )
    }

    pub(super) fn invoke<E: MemoryEnvironment>(
        self,
        env: &mut E,
        i: OpaqueInvocation<'_>,
        kind: Kind,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let instruction = kind.decode(i)?;
        let mut effects = StateDelta::default();
        let mut fault = None;
        let mut outputs = Vec::new();
        match self.access.resolve(instruction) {
            Access::Undefined => fault = Some(undef()),
            Access::Trap { target, esr } => {
                let name = match target {
                    ExceptionLevel::El1 => "aarch64.tstart.trap_el1",
                    ExceptionLevel::El2 => "aarch64.tstart.trap_el2",
                    ExceptionLevel::El3 => "aarch64.tstart.trap_el3",
                    ExceptionLevel::El0 => unreachable!("TSTART cannot trap to EL0"),
                };
                fault = Some(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(name, FaultTrigger::Privileged, FaultClass::Fault),
                    bv(u64::from(esr), 32),
                ));
            }
            Access::ForceTrivial => {
                if self.branch_recording_allowed {
                    return Err(EnvironmentError::unsupported(
                        "AArch64 TME",
                        "forced-trivial TSTART requires guest branch-record effects",
                    ));
                }
                // FailTransaction clears the monitor even without a checkpoint.
                env.preflight_reservation_clear(LOCAL_MONITOR)?;
                env.clear_reservation(LOCAL_MONITOR)?;
                effects.reservation_clears.push(LOCAL_MONITOR);
                outputs.extend([bv(TRIVIAL_STATUS, 64), bv(0, 64)]);
            }
            Access::Execute => {
                match TransactionState::default().operation(instruction, i.arguments[4].low_u64()) {
                    Operation::Continue => outputs.push(i.arguments[4].clone()),
                    Operation::ReadDepth { depth, .. } => outputs.push(bv(u64::from(depth), 64)),
                    Operation::Undefined => fault = Some(undef()),
                    _ => {
                        return Err(EnvironmentError::unsupported(
                            "AArch64 TME",
                            "TSTART requires guest transaction checkpoint and memory tracking",
                        ));
                    }
                }
            }
        }
        Ok(OpaqueResult {
            outputs,
            effects: Some(effects),
            fault,
        })
    }
}
