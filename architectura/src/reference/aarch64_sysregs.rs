//! AArch64 flag, execution level and stack-bank register access.
use super::{bv, contract, exception_transition, undef, GuestEnvironment};
use crate::arm64::{
    gcs::{exception_transition::Mode, system_access_esr},
    regmap::{self, C, N, NZCV_SELECTOR, V, Z},
    stack_control::{Access, Destination},
};
use crate::reference::{
    EnvironmentError, OpaqueInvocation, OpaqueResult, RegisterDelta, StateDelta,
};
use architectura_core::{
    FaultClass, FaultKind, FaultTrigger, ObservableFacets, OpaqueFaultBehavior,
    OpaqueMemoryBehavior, OpaqueRegisterTarget, RegisterWritePolicy,
};

const NZCV: [(u32, u8); 4] = [(N, 31), (Z, 30), (C, 29), (V, 28)];

#[derive(Clone, Copy)]
pub(super) enum NzcvAccess {
    Read,
    Write,
}

impl NzcvAccess {
    pub(super) fn decode(i: OpaqueInvocation<'_>) -> Option<Self> {
        if i.descriptor.identity.revision != 0
            || i.arguments.first()?.low_u64() != NZCV_SELECTOR
            || !i
                .descriptor
                .registers
                .iter()
                .any(|effect| effect.target == OpaqueRegisterTarget::AllFlags)
        {
            return None;
        }
        match i.descriptor.identity.name.as_str() {
            "arm.mrs" => Some(Self::Read),
            "arm.msr" => Some(Self::Write),
            _ => None,
        }
    }

    pub(super) fn mutation_bound(self) -> usize {
        match self {
            Self::Read => 0,
            Self::Write => NZCV.len(),
        }
    }

    pub(super) fn invoke<E: GuestEnvironment>(
        self,
        env: &mut E,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let mut delta = StateDelta::default();
        let outputs = match self {
            Self::Read => {
                contract(i, &[16], &[64])?;
                let mut value = 0;
                for (cid, shift) in NZCV {
                    let flag = env.read_register(regmap::flag(cid))?.low_u64();
                    value |= (flag & 1) << shift;
                }
                vec![bv(value, 64)]
            }
            Self::Write => {
                contract(i, &[16, 64], &[])?;
                let source = i.arguments[1].low_u64();
                for (cid, shift) in NZCV {
                    let register = regmap::flag(cid);
                    let value = bv((source >> shift) & 1, 1);
                    let policy = RegisterWritePolicy::Default;
                    let previous = env.write_register(register, &value, policy)?;
                    delta.registers.push(RegisterDelta {
                        register,
                        previous,
                        value,
                        policy,
                    });
                }
                Vec::new()
            }
        };
        Ok(OpaqueResult {
            outputs,
            effects: Some(delta),
            fault: None,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct StackAccess {
    access: Access,
    word: u32,
}

impl StackAccess {
    pub(super) fn decode(i: OpaqueInvocation<'_>) -> Option<Self> {
        if i.descriptor.identity.revision != 3 {
            return None;
        }
        let (word, prefix) = i.arguments.split_last()?;
        if word.bits() != 32 {
            return None;
        }
        let word = word.low_u64() as u32;
        let access = Access::from_word(word)?;
        match (access, i.descriptor.identity.name.as_str(), prefix) {
            (Access::Read(_), "arm.mrs", [selector]) if selector.bits() == 16 => {}
            (Access::Write(_), "arm.msr", [selector, value])
                if selector.bits() == 16 && value.bits() == 64 => {}
            (Access::SelectImmediate, "arm.msr.pstate", [selector, value])
                if selector.bits() <= 64 && value.bits() <= 64 => {}
            _ => return None,
        }
        Some(Self { access, word })
    }

    fn check(self, i: OpaqueInvocation<'_>) -> Result<usize, EnvironmentError> {
        let valid = match self.access {
            Access::Read(selector) => {
                contract(i, &[16, 32], &[64])?;
                i.arguments[0].low_u64() == u64::from(selector)
            }
            Access::Write(selector) => {
                contract(i, &[16, 64, 32], &[])?;
                i.arguments[0].low_u64() == u64::from(selector)
            }
            Access::SelectImmediate => {
                contract(i, &[i.arguments[0].bits(), i.arguments[1].bits(), 32], &[])?;
                i.arguments[1].low_u64() == Access::immediate(self.word)
            }
        };
        if !valid {
            return Err(EnvironmentError::failure(
                "AArch64 stack control",
                "encoding disagrees with the decoded selector or immediate",
            ));
        }
        Ok(i.arguments.len() - 1)
    }

    pub(super) fn mutation_bound(self) -> usize {
        self.access.mutation_bound()
    }

    pub(super) fn invoke<E: GuestEnvironment>(
        self,
        env: &mut E,
        profile: exception_transition::Profile,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.check(i)?;
        use exception_transition::{current, stack_swap, write};
        let (pstate, mode) = current(env, profile)?;
        let nv = if profile.regime.el2_enabled {
            profile.regime.effective_nv
        } else {
            Default::default()
        };
        let source = match self.access {
            Access::Read(_) => 0,
            Access::Write(_) if self.word & 31 == 31 => 0,
            Access::Write(_) | Access::SelectImmediate => i.arguments[1].low_u64(),
        };
        let mut effects = StateDelta::default();
        let mut fault = None;
        let mut outputs = Vec::new();
        match self.access.resolve(mode, nv) {
            Destination::Value(value) => outputs.push(bv(value, 64)),
            Destination::Bank(bank) => match self.access {
                Access::Read(_) => outputs.push(env.read_register(bank)?),
                _ => write(env, &mut effects, bank, source)?,
            },
            Destination::StackSelection => {
                let selection = source & 1;
                let next_pstate = (pstate & !1) | selection;
                let next = Mode::from_pstate(next_pstate).expect("privileged A64 stack mode");
                if let Some((old, active, replacement)) = stack_swap(env, mode, next)? {
                    write(env, &mut effects, old, active)?;
                    write(env, &mut effects, regmap::REG_SP, replacement)?;
                    write(env, &mut effects, regmap::REG_PSTATE, next_pstate)?;
                }
            }
            Destination::NestedMemory { offset } => {
                return Err(EnvironmentError::unsupported(
                    "AArch64 SP_EL1",
                    format!("NVMem({offset:#x}) requires a complete guest system-register binding"),
                ))
            }
            Destination::TrapEl2 => {
                fault = Some(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(
                        "aarch64.system_access.trap_el2",
                        FaultTrigger::Privileged,
                        FaultClass::Fault,
                    ),
                    bv(u64::from(system_access_esr(self.word)), 32),
                ));
            }
            Destination::Undefined => fault = Some(undef()),
        }
        Ok(OpaqueResult {
            outputs,
            effects: Some(effects),
            fault,
        })
    }

    pub(super) fn invoke_legacy<E: GuestEnvironment>(
        self,
        env: &mut E,
        i: OpaqueInvocation<'_>,
        execute: impl FnOnce(&mut E, OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let count = self.check(i)?;
        let mut descriptor = i.descriptor.clone();
        descriptor.identity.revision = 0;
        descriptor.inputs.truncate(count);
        descriptor.registers.clear();
        descriptor.memory = OpaqueMemoryBehavior::None;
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
}
