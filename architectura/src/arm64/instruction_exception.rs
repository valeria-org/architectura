//! Routing for A64 exception-generating instructions (Arm September 2026 ASL).

use crate::arm64::{
    gcs::exception_transition::{controls::Regime, EntryRequest, Vector},
    ordering::fetch::InstructionBoundary,
    unprivileged::ExceptionLevel::{self, El0, El1, El2, El3},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instruction {
    Svc(u16),
    Hvc(u16),
    Smc(u16),
    Brk(u16),
    Hlt(u16),
    Udf,
}

impl Instruction {
    pub const fn decode(word: u32) -> Option<Self> {
        let immediate = (word >> 5) as u16;
        Some(match word & 0xffe0_001f {
            0xd400_0001 => Self::Svc(immediate),
            0xd400_0002 => Self::Hvc(immediate),
            0xd400_0003 => Self::Smc(immediate),
            0xd420_0000 => Self::Brk(immediate),
            0xd440_0000 => Self::Hlt(immediate),
            _ if word >> 16 == 0 => Self::Udf,
            _ => return None,
        })
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn exit_name(self) -> &'static str {
        match self {
            Self::Svc(_) => "SVC",
            Self::Hvc(_) => "HVC",
            Self::Smc(_) => "SMC",
            Self::Brk(_) => "BRK",
            Self::Hlt(_) => "HLT",
            Self::Udf => "aarch64.undefined_instruction",
        }
    }
}

/// HFGITR_EL2.SVC_EL0 and SVC_EL1 when FEAT_FGT is implemented.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SvcTraps {
    pub el0: bool,
    pub el1: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hypervisor {
    pub hcd: bool,
    pub tsc: bool,
    pub tde: bool,
    pub svc: Option<SvcTraps>,
    /// Implementation-defined TSC trapping with no EL3 and effective NV=0.
    pub trap_smc_without_el3: Option<bool>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecureMonitor {
    pub hce: bool,
    pub smd: bool,
    pub fgt_en: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Halting {
    pub hde: bool,
    /// Resolved HaltingAllowed() including security state and the double lock.
    pub allowed: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Controls {
    pub hypervisor: Hypervisor,
    pub monitor: SecureMonitor,
    pub halting: Option<Halting>,
    /// Resolved SSAdvance decision for an admitted service call.
    pub advance_software_step: bool,
    /// Selected Unpredictable_ZEROBTYPE outcome when applicable.
    pub zero_saved_btype: bool,
    /// Chosen arbitrary FAR. None selects the previous contents.
    pub far: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    ServiceCall,
    TrappedServiceCall,
    SoftwareBreakpoint,
    Undefined,
}

#[derive(Clone, Copy, Debug)]
pub struct Exception {
    pub target: ExceptionLevel,
    pub cause: Cause,
    pub request: EntryRequest,
    #[cfg_attr(not(feature = "arm64-guest"), allow(dead_code))]
    pub(crate) advance_software_step: bool,
}

impl Exception {
    pub const fn boundary(self) -> InstructionBoundary {
        match self.cause {
            Cause::ServiceCall | Cause::SoftwareBreakpoint => {
                InstructionBoundary::CallOrBreakpointEntry
            }
            Cause::TrappedServiceCall | Cause::Undefined => {
                InstructionBoundary::OtherExceptionEntry
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Halt {
    pub immediate: u16,
    /// A valid HLT saves the address of the HLT itself in DLR_EL0.
    pub preferred_restart: u64,
}

#[derive(Clone, Copy, Debug)]
pub enum Resolution {
    Exception(Exception),
    Halt(Halt),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unresolved {
    SourceWidth(ExceptionLevel),
    TargetWidth(ExceptionLevel),
    SmcWithoutEl3,
    Halting,
}

impl Controls {
    /// Resolve a checked instruction after earlier fetch, debug, and
    /// transactional boundaries. The guest supplies effective EL state.
    pub fn resolve(
        self,
        regime: Regime,
        from: ExceptionLevel,
        instruction: Instruction,
        address: u64,
    ) -> Result<Resolution, Unresolved> {
        use Cause::{ServiceCall, SoftwareBreakpoint, TrappedServiceCall, Undefined};
        if !regime.aarch64(from) {
            return Err(Unresolved::SourceWidth(from));
        }
        let have_el2 = regime.execution[El2 as usize].is_some();
        let have_el3 = regime.execution[El3 as usize].is_some();
        let el2_enabled = have_el2 && regime.el2_enabled;
        let tge = el2_enabled && regime.hcr_tge;
        let normal_target = match from {
            El0 if tge => El2,
            El0 | El1 => El1,
            higher => higher,
        };
        let undefined = (normal_target, Undefined, 0, 0);
        let (target, cause, ec, immediate) = match instruction {
            Instruction::Svc(immediate) => {
                let fgt = el2_enabled
                    && (!have_el3 || self.monitor.fgt_en)
                    && self.hypervisor.svc.is_some_and(|trap| match from {
                        El0 => trap.el0 && !regime.el0_in_host && regime.aarch64(El1),
                        El1 => trap.el1,
                        _ => false,
                    });
                if fgt {
                    (El2, TrappedServiceCall, 0x15, immediate)
                } else {
                    (normal_target, ServiceCall, 0x15, immediate)
                }
            }
            Instruction::Hvc(immediate) => {
                let admitted = have_el2
                    && from != El0
                    && (from != El1 || el2_enabled)
                    && if have_el3 {
                        self.monitor.hce
                    } else {
                        !self.hypervisor.hcd
                    };
                if admitted {
                    (
                        if from == El3 { El3 } else { El2 },
                        ServiceCall,
                        0x16,
                        immediate,
                    )
                } else {
                    undefined
                }
            }
            Instruction::Smc(immediate) => {
                let tsc = from == El1 && el2_enabled && self.hypervisor.tsc;
                if from == El0 {
                    undefined
                } else if tsc {
                    let traps = have_el3
                        || regime.effective_nv.bits() & 1 != 0
                        || self
                            .hypervisor
                            .trap_smc_without_el3
                            .ok_or(Unresolved::SmcWithoutEl3)?;
                    if traps {
                        (El2, TrappedServiceCall, 0x17, immediate)
                    } else {
                        undefined
                    }
                } else if have_el3 && !self.monitor.smd {
                    (El3, ServiceCall, 0x17, immediate)
                } else {
                    undefined
                }
            }
            Instruction::Brk(immediate) => {
                let target =
                    if matches!(from, El0 | El1) && el2_enabled && (tge || self.hypervisor.tde) {
                        El2
                    } else {
                        normal_target
                    };
                (target, SoftwareBreakpoint, 0x3c, immediate)
            }
            Instruction::Hlt(immediate) => {
                let halting = self.halting.ok_or(Unresolved::Halting)?;
                if halting.hde && halting.allowed {
                    return Ok(Resolution::Halt(Halt {
                        immediate,
                        preferred_restart: address,
                    }));
                }
                undefined
            }
            Instruction::Udf => undefined,
        };
        if !regime.aarch64(target) {
            return Err(Unresolved::TargetWidth(target));
        }
        let service_call = cause == ServiceCall;
        Ok(Resolution::Exception(Exception {
            target,
            cause,
            request: EntryRequest {
                vector: Vector::Synchronous,
                preferred_return: address.wrapping_add(if service_call { 4 } else { 0 }),
                esr: Some((ec << 26) | (1 << 25) | u64::from(immediate)),
                far: self.far,
                zero_saved_btype: self.zero_saved_btype && cause != SoftwareBreakpoint,
            },
            advance_software_step: service_call && self.advance_software_step,
        }))
    }
}
