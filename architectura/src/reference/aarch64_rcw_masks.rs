//! Live RCWMASK_EL1 and RCWSMASK_EL1 access and RCW mask snapshots.
use super::{bv, contract, undef, GuestEnvironment};
use crate::arm64::rcw_masks::{Access, Register};
use crate::arm64::unprivileged::ExceptionLevel::{self, El0, El1, El2, El3};
use crate::reference::{
    BitVector, EnvironmentError, OpaqueInvocation, OpaqueResult, RegisterDelta, StateDelta,
};
use architectura_core::{
    FaultClass, FaultKind, FaultTrigger, ObservableFacets, OpaqueFaultBehavior,
    OpaqueMemoryBehavior, RegisterWritePolicy,
};

/// EL2 controls when it is available in this security state.
#[derive(Clone, Copy, Debug, Default)]
pub struct El2Controls {
    pub fgt: bool,
    pub fgt2: bool,
    pub hcrx_enabled: bool,
    pub hcrx_d128_en: bool,
    pub n_rcwmask_read: bool,
    pub n_rcwmask_write: bool,
    pub n_rcwsmask_read: bool,
    pub n_rcwsmask_write: bool,
}

/// EL3 gates when EL3 exists and the resolved SDD behavior.
#[derive(Clone, Copy, Debug, Default)]
pub struct El3Controls {
    pub fgt_en: bool,
    pub fgt_en2: bool,
    pub rcwmask_en: bool,
    pub d128_en: bool,
    pub sdd_undef: bool,
    pub sdd_priority: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Policy {
    pub current_el: ExceptionLevel,
    pub the: bool,
    /// FEAT_D128, which admits paired system-register accesses.
    pub d128: bool,
    /// Effective descriptor width in the current translation regime.
    pub d128_enabled: bool,
    pub s1poe: bool,
    pub mec: bool,
    pub el2: Option<El2Controls>,
    pub el3: Option<El3Controls>,
}

impl Policy {
    pub(super) fn permits_descriptor(self, bits: u16) -> bool {
        self.the && (bits == 128) == (self.d128 && self.d128_enabled)
    }

    fn admit(self, access: Access) -> Result<(), EnvironmentError> {
        if !self.the
            || access.paired && (!self.d128 || access.word & 1 != 0)
            || self.current_el == El0
        {
            return Err(undef());
        }
        let el3_guard = self.el3.filter(|el3| {
            self.current_el != El3 && (!el3.rcwmask_en || access.paired && !el3.d128_en)
        });
        if el3_guard.is_some_and(|el3| el3.sdd_undef && el3.sdd_priority) {
            return Err(undef());
        }
        if self.current_el == El1
            && let Some(el2) = self.el2
        {
            let fine_trap = match access.register {
                Register::Rcw => {
                    el2.fgt
                        && self.el3.is_none_or(|el3| el3.fgt_en)
                        && !(if access.read {
                            el2.n_rcwmask_read
                        } else {
                            el2.n_rcwmask_write
                        })
                }
                Register::Rcws => {
                    el2.fgt2
                        && (self.el3.is_some_and(|el3| !el3.fgt_en2)
                            || !(if access.read {
                                el2.n_rcwsmask_read
                            } else {
                                el2.n_rcwsmask_write
                            }))
                }
            };
            if fine_trap || access.paired && !(el2.hcrx_enabled && el2.hcrx_d128_en) {
                return Err(trap(access, El2));
            }
        }
        if let Some(el3) = el3_guard {
            return Err(if el3.sdd_undef {
                undef()
            } else {
                trap(access, El3)
            });
        }
        Ok(())
    }

    pub(super) fn mutation_bound(self, access: Access) -> usize {
        usize::from(!access.read && self.admit(access).is_ok())
    }

    fn normalize(self, register: Register, value: u128) -> u128 {
        value & register.implemented_bits(self.s1poe, self.mec)
    }

    pub(super) fn snapshot<E: GuestEnvironment>(
        self,
        env: &mut E,
        bits: u16,
    ) -> Result<[BitVector; 2], EnvironmentError> {
        let mut read = |register: Register| -> Result<BitVector, EnvironmentError> {
            let value = self.normalize(register, pair(&env.read_register(register.storage())?)?);
            Ok(sized(value, bits))
        };
        Ok([read(Register::Rcw)?, read(Register::Rcws)?])
    }
}

fn trap(access: Access, level: ExceptionLevel) -> EnvironmentError {
    let name = match level {
        El2 => "aarch64.system_access.trap_el2",
        El3 => "aarch64.system_access.trap_el3",
        _ => unreachable!("RCW mask register trap target"),
    };
    EnvironmentError::architectural_fault_with_value(
        FaultKind::new(name, FaultTrigger::Privileged, FaultClass::Fault),
        bv(u64::from(access.esr()), 32),
    )
}

fn pair(value: &BitVector) -> Result<u128, EnvironmentError> {
    if value.bits() != 128 {
        return Err(EnvironmentError::failure(
            "AArch64 RCW mask access",
            "expected a 128-bit register cell",
        ));
    }
    Ok(u128::from(value.low_u64()) | (u128::from(value.limbs()[1]) << 64))
}

fn sized(value: u128, bits: u16) -> BitVector {
    let limbs = [value as u64, (value >> 64) as u64];
    BitVector::from_limbs(bits, &limbs[..usize::from(bits / 64)]).unwrap()
}

pub(super) fn decode(i: OpaqueInvocation<'_>) -> Option<Access> {
    let (paired, read, word_index) = match (
        i.descriptor.identity.name.as_str(),
        i.descriptor.identity.revision,
    ) {
        ("arm.mrs", 1) => (false, true, 1),
        ("arm.msr", 1) => (false, false, 2),
        ("aarch64.system.mrrs.binding", 0) => (true, true, 0),
        ("aarch64.system.msrr.binding", 0) => (true, false, 0),
        _ => return None,
    };
    let word = i.arguments.get(word_index)?;
    if word.bits() != 32 {
        return None;
    }
    Access::from_word(word.low_u64() as u32)
        .filter(|access| access.paired == paired && access.read == read)
}

pub(super) fn invoke<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    access: Access,
    policy: Policy,
) -> Result<OpaqueResult, EnvironmentError> {
    let (inputs, outputs): (&[u16], &[u16]) = match (access.paired, access.read) {
        (false, true) => (&[16, 32, 64], &[64]),
        (false, false) => (&[16, 64, 32, 64], &[]),
        (true, true) => (&[32, 64, 64, 64, 64], &[128]),
        (true, false) => (&[32, 128, 64, 64, 64], &[]),
    };
    contract(i, inputs, outputs)?;
    if !access.paired && i.arguments[0].low_u64() != u64::from(access.selector())
        || access.paired && !access.read && i.arguments[1].limbs()[1] != i.arguments[2].low_u64()
    {
        return Err(EnvironmentError::failure(
            "AArch64 RCW mask access",
            "operand disagrees with retained encoding",
        ));
    }
    let mut effects = StateDelta::default();
    if let Err(fault) = policy.admit(access) {
        return Ok(OpaqueResult {
            outputs: vec![],
            effects: Some(effects),
            fault: Some(fault),
        });
    }
    let register = access.register.storage();
    let outputs = if access.read {
        let value = policy.normalize(access.register, pair(&env.read_register(register)?)?);
        vec![sized(value, if access.paired { 128 } else { 64 })]
    } else {
        let value = if access.paired {
            policy.normalize(access.register, pair(&i.arguments[1])?)
        } else {
            let high = pair(&env.read_register(register)?)? & !u128::from(u64::MAX);
            let low = policy.normalize(access.register, u128::from(i.arguments[1].low_u64()));
            high | low
        };
        let value = sized(value, 128);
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

pub(super) fn invoke_legacy<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    access: Access,
    execute: impl FnOnce(&mut E, OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    if access.read {
        contract(i, &[16, 32, 64], &[64])?;
    } else {
        contract(i, &[16, 64, 32, 64], &[])?;
    }
    let mut descriptor = i.descriptor.clone();
    let prefix = if access.read { 1 } else { 2 };
    descriptor.identity.revision = 0;
    descriptor.inputs.truncate(prefix);
    descriptor.registers.clear();
    descriptor.memory = OpaqueMemoryBehavior::None;
    descriptor.faults = OpaqueFaultBehavior::None;
    descriptor.fidelity.facets = ObservableFacets::EXTERNAL.union(ObservableFacets::ORDERING);
    execute(
        env,
        OpaqueInvocation {
            descriptor: &descriptor,
            arguments: &i.arguments[..prefix],
            ..i
        },
    )
}
