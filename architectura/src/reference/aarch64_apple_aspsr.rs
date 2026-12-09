//! ASPSR P/A accesses for the measured unguarded Apple M2 profile.

use super::{bv, contract, exception_transition::Profile, GuestEnvironment};
use crate::arm64::{
    apple::apflg::{self, Access, Selector},
    gcs::system_access_esr,
    regmap::REG_PSTATE,
    unprivileged::ExceptionLevel::{El1, El2},
};
use crate::reference::{
    EnvironmentError, OpaqueInvocation, OpaqueResult, RegisterDelta, StateDelta,
};
use architectura_core::{
    FaultClass, FaultKind, FaultTrigger, ObservableFacets, OpaqueFaultBehavior, RegisterWritePolicy,
};

/// Effective settings for the unguarded APFLG profile.
#[derive(Clone, Copy, Debug, Default)]
pub struct AppleApflg {
    /// An EL2 host that uses the observed ASPSR_EL12 alias for the EL1 bank.
    pub el2_host: bool,
    /// The embedding has enabled the observed HCR_EL2.TIDCP trap at EL1.
    pub el1_aspsr_traps_to_el2: bool,
    /// Resolve APFLG restore for an EL2 ERET into a lowered guest context,
    /// where the host's live ACTLR setting can differ from the guest's.
    pub guest_eret_restores: Option<bool>,
}

#[derive(Clone, Copy)]
pub(super) struct Operation {
    access: Access,
    word: u32,
}

impl Operation {
    pub(super) fn decode(i: OpaqueInvocation<'_>) -> Option<Self> {
        if i.descriptor.identity.revision != 3 {
            return None;
        }
        let word = i.arguments.last()?;
        if word.bits() != 32 {
            return None;
        }
        let word = word.low_u64() as u32;
        let access = Access::from_word(word)?;
        let identity = if access.read { "arm.mrs" } else { "arm.msr" };
        (i.descriptor.identity.name == identity).then_some(Self { access, word })
    }

    fn check(self, i: OpaqueInvocation<'_>) -> Result<usize, EnvironmentError> {
        if self.access.read {
            contract(i, &[16, 32], &[64])?;
        } else {
            contract(i, &[16, 64, 32], &[])?;
        }
        if i.arguments[0].low_u64() != u64::from((self.word >> 5) as u16) {
            return Err(EnvironmentError::failure(
                "Apple ASPSR",
                "inconsistent selector",
            ));
        }
        Ok(i.arguments.len() - 1)
    }

    pub(super) fn mutation_bound(self) -> usize {
        usize::from(!self.access.read)
    }

    pub(super) fn invoke<E: GuestEnvironment>(
        self,
        env: &mut E,
        profile: Profile,
        apple: AppleApflg,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.check(i)?;
        let mode = profile
            .mode(env.read_register(REG_PSTATE)?.low_u64())
            .ok_or_else(|| {
                EnvironmentError::unsupported(
                    "Apple ASPSR",
                    "current exception level is outside the profile",
                )
            })?;
        let current = mode.exception_level();
        let mut effects = StateDelta::default();
        if current == El1 && self.access.selector == Selector::El1 && apple.el1_aspsr_traps_to_el2 {
            return Ok(OpaqueResult {
                outputs: Vec::new(),
                effects: Some(effects),
                fault: Some(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(
                        "aarch64.system_access.trap_el2",
                        FaultTrigger::Privileged,
                        FaultClass::Fault,
                    ),
                    bv(u64::from(system_access_esr(self.word)), 32),
                )),
            });
        }
        let bank = match (current, self.access.selector, apple.el2_host) {
            (El1, Selector::El1, _) | (El2, Selector::El1, false) | (El2, Selector::El12, true) => {
                El1
            }
            (El2, Selector::El2, _) => El2,
            _ => {
                return Err(EnvironmentError::unsupported(
                    "Apple ASPSR",
                    "unresolved register access or alias",
                ));
            }
        };
        let register = apflg::saved_status(bank).expect("ASPSR bank");
        let old = env.read_register(register)?;
        let outputs = if self.access.read {
            vec![old]
        } else {
            let value = i.arguments[1].clone();
            if (value.low_u64() ^ old.low_u64()) & !apflg::SAVED_MASK != 0 {
                return Err(EnvironmentError::unsupported(
                    "Apple ASPSR",
                    "write changes fields outside the P/A profile",
                ));
            }
            let policy = RegisterWritePolicy::Default;
            let previous = env.write_register(register, &value, policy)?;
            effects.registers.push(RegisterDelta {
                register,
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

pub(super) fn invoke_legacy<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    execute: impl FnOnce(&mut E, OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    let count = Operation::decode(i)
        .ok_or_else(|| EnvironmentError::failure("Apple ASPSR", "invalid ASPSR binding"))?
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
