//! A checked PE boundary between a resolved A64 fetch and instruction
//! execution. Translation, fetch faults, and earlier debug exits are owned
//! by the embedding. The packed PSTATE bank is shared with exception entry.

use super::{BitVector, EnvironmentError, RegisterDelta, RegisterEnvironment};
use crate::arm64::{
    bti::{
        BranchTargetException, BranchType, Instruction, InstructionBody, LandingControls,
        RequiredControl,
    },
    gcs::exception_transition::IL,
    regmap::{pstate_exception_level, REG_HCR_EL2, REG_PSTATE},
    unprivileged::ExceptionLevel::El0,
};
use architectura_core::RegisterWritePolicy;

const HCR_TGE: u64 = 1 << 27;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Policy {
    #[default]
    Absent,
    Implemented {
        halted: bool,
        /// EL2Enabled() for the current security state. TGE is read live
        /// from HCR_EL2 when required for an EL0 exception.
        el2_enabled: bool,
        controls: LandingControls,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstructionFetch {
    pub address: u64,
    pub word: u32,
    /// Effective InGuardedPage for this instruction fetch. None is
    /// unresolved, including when a translation owner cannot expose GP.
    pub guarded: Option<bool>,
}

/// This API follows the embedding's fetch and pre-decode exception routing.
/// A successfully fetched unallocated word still reaches EndOfDecode and
/// therefore belongs in Decoded, even if its body will be UNDEFINED.
#[derive(Debug)]
pub enum Fetch<F> {
    EarlierExit(F),
    Decoded(InstructionFetch),
}

#[derive(Debug)]
pub enum Admission<F> {
    EarlierExit(F),
    BranchTargetException(BranchTargetException),
    Admitted(Retirement),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    Retired,
    DidNotRetire,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EarlierCondition {
    PcAlignment,
    IllegalExecutionState,
}

#[derive(Debug)]
pub enum BoundaryError {
    Environment(EnvironmentError),
    UnresolvedControl {
        address: u64,
        control: RequiredControl,
    },
    EarlierCondition {
        address: u64,
        condition: EarlierCondition,
    },
    InvalidAarch64Mode(u64),
    RetiredUndefined,
}

impl From<EnvironmentError> for BoundaryError {
    fn from(error: EnvironmentError) -> Self {
        Self::Environment(error)
    }
}

impl std::fmt::Display for BoundaryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Environment(error) => error.fmt(formatter),
            Self::UnresolvedControl { address, control } => {
                write!(
                    formatter,
                    "AArch64 BTI at {address:#x} requires {control:?}"
                )
            }
            Self::EarlierCondition { address, condition } => {
                write!(
                    formatter,
                    "resolve {condition:?} before BTI at {address:#x}"
                )
            }
            Self::InvalidAarch64Mode(value) => {
                write!(formatter, "invalid AArch64 PSTATE {value:#x}")
            }
            Self::RetiredUndefined => write!(formatter, "an undefined AArch64 body cannot retire"),
        }
    }
}

impl std::error::Error for BoundaryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Environment(error) => Some(error),
            _ => None,
        }
    }
}

/// Result of a checked fetch. Consume once after executing the matching body
/// on the same PE, or when that execution reports that it did not retire.
#[derive(Debug)]
pub struct Retirement {
    body: InstructionBody,
    next: crate::arm64::bti::Retirement,
}

impl Retirement {
    pub const fn body(&self) -> InstructionBody {
        self.body
    }

    /// A successful instruction may change other PSTATE fields, so update
    /// BTYPE in the post-body value. ERET and DRPS have their own status
    /// transition. The embedding owns an exclusive PE and an initialized,
    /// writable packed PSTATE cell until this hook completes.
    pub fn finish(
        self,
        env: &mut impl RegisterEnvironment,
        completion: Completion,
    ) -> Result<Option<RegisterDelta>, BoundaryError> {
        if completion == Completion::DidNotRetire {
            return Ok(None);
        }
        if self.body == InstructionBody::Undefined {
            return Err(BoundaryError::RetiredUndefined);
        }
        let crate::arm64::bti::Retirement::Set(next) = self.next else {
            return Ok(None);
        };
        let pstate = env.read_register(REG_PSTATE)?;
        let bits = pstate.low_u64();
        let updated = next.replace_in(bits);
        if bits == updated {
            return Ok(None);
        }
        let value = BitVector::from_u64(updated, 64).expect("64-bit packed PSTATE");
        let policy = RegisterWritePolicy::Default;
        let previous = env.write_register(REG_PSTATE, &value, policy)?;
        Ok(Some(RegisterDelta {
            register: REG_PSTATE,
            previous,
            value,
            policy,
        }))
    }
}

/// Check the landing before the body, while retaining the source instruction's
/// BTYPE update for retirement. A rejected fetch leaves all state untouched.
pub fn prepare<F>(
    env: &mut impl RegisterEnvironment,
    policy: Policy,
    fetch: Fetch<F>,
) -> Result<Admission<F>, BoundaryError> {
    let fetched = match fetch {
        Fetch::EarlierExit(exit) => return Ok(Admission::EarlierExit(exit)),
        Fetch::Decoded(fetched) => fetched,
    };
    if fetched.address & 3 != 0 {
        return Err(BoundaryError::EarlierCondition {
            address: fetched.address,
            condition: EarlierCondition::PcAlignment,
        });
    }
    let instruction = Instruction::from_word(fetched.word);
    let Policy::Implemented {
        halted,
        el2_enabled,
        controls,
    } = policy
    else {
        let body = if matches!(instruction, Instruction::Bti(_)) {
            InstructionBody::Nop
        } else {
            InstructionBody::Execute
        };
        return Ok(Admission::Admitted(Retirement {
            body,
            next: crate::arm64::bti::Retirement::Preserve,
        }));
    };
    let pstate = env.read_register(REG_PSTATE)?.low_u64();
    let current_el =
        pstate_exception_level(pstate).ok_or(BoundaryError::InvalidAarch64Mode(pstate))?;
    if !halted && pstate & IL != 0 {
        return Err(BoundaryError::EarlierCondition {
            address: fetched.address,
            condition: EarlierCondition::IllegalExecutionState,
        });
    }
    let branch_type = BranchType::from_pstate(pstate);
    let unresolved = |control| BoundaryError::UnresolvedControl {
        address: fetched.address,
        control,
    };
    if !instruction
        .target_admitted(branch_type, halted, fetched.guarded, controls)
        .map_err(unresolved)?
    {
        let tge = current_el == El0
            && el2_enabled
            && env.read_register(REG_HCR_EL2)?.low_u64() & HCR_TGE != 0;
        return Ok(Admission::BranchTargetException(
            BranchTargetException::route(
                fetched.address,
                current_el,
                el2_enabled,
                tge,
                branch_type,
            ),
        ));
    }
    let body = instruction.body(controls);
    let next = if body == InstructionBody::Undefined {
        crate::arm64::bti::Retirement::Preserve
    } else {
        instruction
            .retirement(fetched.guarded)
            .map_err(unresolved)?
    };
    Ok(Admission::Admitted(Retirement { body, next }))
}
