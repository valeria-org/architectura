//! Direct AFPCR_EL0 ownership for the measured Apple M2 register profile.

use super::{bv, contract, GuestEnvironment};
use crate::arm64::{
    apple::afpcr::{self, Access, AFPCR_WRITABLE_MASK, REG_AFPCR_EL0, REG_APPLE_AFP_ENABLED},
    gcs::system_access_esr,
    regmap::{pstate_exception_level, REG_PSTATE},
    unprivileged::ExceptionLevel::{El0, El1},
};
use crate::reference::{
    EnvironmentError, OpaqueInvocation, OpaqueResult, RegisterDelta, StateDelta,
};
use architectura_core::{
    FaultClass, FaultKind, FaultTrigger, ObservableFacets, OpaqueFaultBehavior, RegisterWritePolicy,
};

/// Opt-in ownership of AFPCR_EL0 register instructions. Higher-EL direct
/// accesses can use an existing exact or legacy system-register callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Unguarded M2 EL0 access, using the live resolved EnAFP bit.
    M2El0,
    /// The embedding has already resolved the observed HCR_EL2.TIDCP trap
    /// for this EL0 or EL1 access, including exception priority.
    TidcpTrapToEl2,
}

#[derive(Clone, Copy)]
pub(super) struct Operation {
    access: Access,
    word: u32,
}

impl Operation {
    pub(super) fn decode(i: OpaqueInvocation<'_>) -> Option<Self> {
        if i.descriptor.identity.revision != afpcr::REVISION {
            return None;
        }
        let word = i.arguments.last()?;
        if word.bits() != 32 {
            return None;
        }
        let word = word.low_u64() as u32;
        let access = Access::from_word(word)?;
        (i.descriptor.identity.name == access.identity()).then_some(Self { access, word })
    }

    fn check(self, i: OpaqueInvocation<'_>) -> Result<(), EnvironmentError> {
        if self.access.read {
            contract(i, &[16, 32], &[64])?;
        } else {
            contract(i, &[16, 64, 32], &[])?;
        }
        if i.arguments[0].low_u64() != u64::from(afpcr::SELECTOR) {
            return Err(EnvironmentError::failure(
                "Apple AFPCR_EL0",
                "inconsistent selector",
            ));
        }
        Ok(())
    }

    pub(super) fn mutation_bound(self, policy: Policy) -> usize {
        usize::from(!self.access.read && policy == Policy::M2El0)
    }

    pub(super) fn invoke<E: GuestEnvironment>(
        self,
        env: &mut E,
        policy: Policy,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.check(i)?;
        let level = pstate_exception_level(env.read_register(REG_PSTATE)?.low_u64());
        match (policy, level) {
            (Policy::M2El0, Some(El0)) => {}
            (Policy::TidcpTrapToEl2, Some(El0 | El1)) => {
                return Ok(fault(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(
                        "aarch64.system_access.trap_el2",
                        FaultTrigger::Privileged,
                        FaultClass::Fault,
                    ),
                    bv(u64::from(system_access_esr(self.word)), 32),
                )));
            }
            _ => {
                return Err(EnvironmentError::unsupported(
                    "Apple AFPCR_EL0",
                    "unresolved register access at this exception level",
                ))
            }
        }
        if env.read_register(REG_APPLE_AFP_ENABLED)?.low_u64() == 0 {
            return Ok(fault(EnvironmentError::architectural_fault(
                FaultKind::new(
                    "aarch64.apple.afpcr.undefined",
                    FaultTrigger::Undefined,
                    FaultClass::Fault,
                ),
            )));
        }

        let mut effects = StateDelta::default();
        let outputs = if self.access.read {
            let value = env.read_register(REG_AFPCR_EL0)?.low_u64();
            vec![bv(value & AFPCR_WRITABLE_MASK, 64)]
        } else {
            let value = bv(
                i.arguments[1].low_u64() & AFPCR_WRITABLE_MASK,
                REG_AFPCR_EL0.bits,
            );
            let policy = RegisterWritePolicy::Default;
            let previous = env.write_register(REG_AFPCR_EL0, &value, policy)?;
            effects.registers.push(RegisterDelta {
                register: REG_AFPCR_EL0,
                previous,
                value,
                policy,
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

fn fault(fault: EnvironmentError) -> OpaqueResult {
    OpaqueResult {
        outputs: Vec::new(),
        effects: Some(StateDelta::default()),
        fault: Some(fault),
    }
}

pub(super) fn invoke_legacy<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    execute: impl FnOnce(&mut E, OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    Operation::decode(i)
        .ok_or_else(|| EnvironmentError::failure("Apple AFPCR_EL0", "invalid binding"))?
        .check(i)?;
    let count = i.arguments.len() - 1;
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
