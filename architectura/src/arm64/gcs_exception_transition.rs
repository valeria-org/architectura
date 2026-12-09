//! AArch64 exception register transitions for a PE with FEAT_GCS.

#[path = "gcs_exception_controls.rs"]
pub mod controls;

use crate::arm64::{regmap, unprivileged::ExceptionLevel};
use architectura_core::RegisterDesc;

/// Packed A64 PSTATE excluding the separate NZCV, EXLOCK and PACM cells.
pub const PSTATE: RegisterDesc = regmap::REG_PSTATE;
pub const SP_EL0: RegisterDesc = regmap::system(0x695, 64);
pub const SP_EL1: RegisterDesc = regmap::system(0x696, 64);
pub const VBAR_EL1: RegisterDesc = regmap::system(0x697, 64);
pub const ESR_EL1: RegisterDesc = regmap::system(0x698, 64);
pub const FAR_EL1: RegisterDesc = regmap::system(0x699, 64);
pub const SP_EL2: RegisterDesc = regmap::system(0x6a2, 64);
pub const SP_EL3: RegisterDesc = regmap::system(0x6a3, 64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceptionRegisters {
    pub vbar: RegisterDesc,
    pub esr: RegisterDesc,
    pub far: RegisterDesc,
}

pub const fn exception_registers(el: ExceptionLevel) -> Option<ExceptionRegisters> {
    use ExceptionLevel::{El0, El1, El2, El3};
    let base = match el {
        El0 => return None,
        El1 => 0x697,
        El2 => 0x6a4,
        El3 => 0x6a7,
    };
    Some(ExceptionRegisters {
        vbar: regmap::system(base, 64),
        esr: regmap::system(base + 1, 64),
        far: regmap::system(base + 2, 64),
    })
}

pub const NZCV: u64 = 0xf000_0000;
pub const EXLOCK_MASK: u64 = 1 << 34;
pub const PACM: u64 = 1 << 35;
pub const IL: u64 = 1 << 20;
pub(crate) const SS: u64 = 1 << 21;
const DAIF: u64 = regmap::PSTATE_DAIF;
const PAN: u64 = 1 << 22;
const UAO: u64 = 1 << 23;
const DIT: u64 = 1 << 24;
const TCO: u64 = 1 << 25;
const BTYPE: u64 = 3 << 10;
const SSBS: u64 = 1 << 12;
const ALLINT: u64 = 1 << 13;
const PM: u64 = 1 << 32;
const UINJ: u64 = 1 << 36;
const MODE: u64 = 0x1f;
const BASE: u64 = MODE | DAIF | IL | SS | NZCV | EXLOCK_MASK;
const ILLEGAL_ARBITRARY: u64 = SSBS | BTYPE | UAO | DIT | TCO | PACM;

/// The optional PSTATE fields implemented by the PE. GCS and the base
/// AArch64 status fields are unconditional in this profile.
#[derive(Clone, Copy, Debug, Default)]
pub struct StatusFeatures {
    pub pan: bool,
    pub uao: bool,
    pub dit: bool,
    pub mte: bool,
    pub bti: bool,
    pub ssbs: bool,
    pub nmi: bool,
    /// FEAT_EBEP, FEAT_SPE_EXC or FEAT_TRBE_EXC.
    pub profiling_mask: bool,
    pub pauth_lr: bool,
    pub uinj: bool,
}

impl StatusFeatures {
    pub const fn mask(self) -> u64 {
        BASE | enabled(self.pan, PAN)
            | enabled(self.uao, UAO)
            | enabled(self.dit, DIT)
            | enabled(self.mte, TCO)
            | enabled(self.bti, BTYPE)
            | enabled(self.ssbs, SSBS)
            | enabled(self.nmi, ALLINT)
            | enabled(self.profiling_mask, PM)
            | enabled(self.pauth_lr, PACM)
            | enabled(self.uinj, UINJ)
    }
}

const fn enabled(condition: bool, bits: u64) -> u64 {
    if condition {
        bits
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    El0t = 0,
    El1t = 4,
    El1h = 5,
    El2t = 8,
    El2h = 9,
    El3t = 12,
    El3h = 13,
}

impl Mode {
    /// Decode the AArch64 M field. Topology and execution-width constraints
    /// are checked separately by the transition policy.
    pub const fn from_pstate(bits: u64) -> Option<Self> {
        match bits & MODE {
            0 => Some(Self::El0t),
            4 => Some(Self::El1t),
            5 => Some(Self::El1h),
            8 => Some(Self::El2t),
            9 => Some(Self::El2h),
            12 => Some(Self::El3t),
            13 => Some(Self::El3h),
            _ => None,
        }
    }

    pub const fn handler(el: ExceptionLevel) -> Option<Self> {
        match el {
            ExceptionLevel::El0 => None,
            ExceptionLevel::El1 => Some(Self::El1h),
            ExceptionLevel::El2 => Some(Self::El2h),
            ExceptionLevel::El3 => Some(Self::El3h),
        }
    }

    pub const fn exception_level(self) -> ExceptionLevel {
        match self {
            Self::El0t => ExceptionLevel::El0,
            Self::El1t | Self::El1h => ExceptionLevel::El1,
            Self::El2t | Self::El2h => ExceptionLevel::El2,
            Self::El3t | Self::El3h => ExceptionLevel::El3,
        }
    }

    pub const fn stack_bank(self) -> RegisterDesc {
        match self {
            Self::El0t | Self::El1t | Self::El2t | Self::El3t => SP_EL0,
            Self::El1h => SP_EL1,
            Self::El2h => SP_EL2,
            Self::El3h => SP_EL3,
        }
    }
}

/// Effective instruction-address use of TBI after applying the TBID control,
/// for the two address ranges of the EL0/EL1 translation regime.
#[derive(Clone, Copy, Debug, Default)]
pub struct InstructionAddress {
    pub tbi0: bool,
    pub tbi1: bool,
}

impl InstructionAddress {
    pub const fn normalize(self, target: u64) -> u64 {
        let upper = target & (1 << 55) != 0;
        let ignored = if upper { self.tbi1 } else { self.tbi0 };
        if ignored {
            (((target << 8) as i64) >> 8) as u64
        } else {
            target
        }
    }

    pub const fn normalize_for_regime(self, target: u64, single_range: bool) -> u64 {
        if !single_range {
            self.normalize(target)
        } else if self.tbi0 {
            target & 0x00ff_ffff_ffff_ffff
        } else {
            target
        }
    }
}

/// Resolved EL1 status controls and the PE's instruction VA controls.
#[derive(Clone, Copy, Debug, Default)]
pub struct StatusPolicy {
    pub features: StatusFeatures,
    /// Effective GCSCR_EL1.EXLOCKEN for a nonhalted PE.
    pub exlock_enabled: bool,
    pub instruction_address: InstructionAddress,
    /// Target SCTLR_EL1.DSSBS.
    pub exception_ssbs: bool,
    /// Inverse of target SCTLR_EL1.SPINTMASK.
    pub exception_allint: bool,
    /// Effective SCTLR_EL1.SPAN == 0.
    pub force_pan: bool,
    pub pacm_enabled_el0: bool,
    pub pacm_enabled_el1: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vector {
    Synchronous,
    Irq,
    Fiq,
    SError,
}

/// A delivered exception after routing, error synchronization and any
/// instruction-fetch or context boundary that precedes the state transfer.
#[derive(Clone, Copy, Debug)]
pub struct EntryRequest {
    pub vector: Vector,
    pub preferred_return: u64,
    /// Resolved AArch64_ReportException writes, absent for IRQ and FIQ.
    pub esr: Option<u64>,
    pub far: Option<u64>,
    /// Selected Unpredictable_ZEROBTYPE outcome. False preserves BTYPE in SPSR.
    pub zero_saved_btype: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryPlan {
    pub pstate: u64,
    pub spsr: u64,
    pub elr: u64,
    pub target: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReturnPlan {
    pub pstate: u64,
    pub mode: Mode,
    pub target: u64,
    pub illegal: bool,
}

pub(crate) struct EntryRoute {
    pub mode: Mode,
    pub lower_aarch32: bool,
    pub save_virtual_el2: bool,
    pub single_range: bool,
}

pub(crate) struct ReturnRoute {
    pub mode: Option<Mode>,
    pub pacm_enabled: bool,
    pub single_range: bool,
}

impl StatusPolicy {
    /// Capture the source before applying the entry EXLOCK, mode and masks.
    pub fn entry(self, source: u64, mode: Mode, vbar: u64, request: EntryRequest) -> EntryPlan {
        self.entry_to(
            source,
            mode,
            vbar,
            request,
            EntryRoute {
                mode: Mode::El1h,
                lower_aarch32: false,
                save_virtual_el2: false,
                single_range: false,
            },
        )
    }

    pub(crate) fn entry_to(
        self,
        source: u64,
        mode: Mode,
        vbar: u64,
        request: EntryRequest,
        route: EntryRoute,
    ) -> EntryPlan {
        let features = self.features.mask();
        let mut saved = source & features & !UINJ & !enabled(request.zero_saved_btype, BTYPE);
        if route.save_virtual_el2 {
            saved = (saved & !0xc) | 8;
        }
        let same_el = mode.exception_level() == route.mode.exception_level();
        let pstate = (source
            & !(MODE | EXLOCK_MASK | IL | SS | SSBS | ALLINT | BTYPE | UAO | UINJ | PACM))
            | route.mode as u64
            | DAIF
            | TCO
            | PM
            | enabled(self.force_pan, PAN)
            | enabled(same_el && self.exlock_enabled, EXLOCK_MASK)
            | enabled(self.exception_ssbs, SSBS)
            | enabled(self.exception_allint, ALLINT);
        let group = if same_el {
            if mode as u8 & 1 == 0 {
                0
            } else {
                0x200
            }
        } else if route.lower_aarch32 {
            0x600
        } else {
            0x400
        };
        let offset = match request.vector {
            Vector::Synchronous => 0,
            Vector::Irq => 0x80,
            Vector::Fiq => 0x100,
            Vector::SError => 0x180,
        };
        EntryPlan {
            pstate: pstate & features,
            spsr: saved,
            elr: request.preferred_return,
            target: self
                .instruction_address
                .normalize_for_regime((vbar & !0x7ff) | group | offset, route.single_range),
        }
    }

    /// The caller checks privilege and PAC before this stage. The profile has
    /// no AArch32, higher-EL routing, debug step/exception catch or optional
    /// pending error to service here. It selects zero for ARBITRARY bits.
    pub fn exception_return(self, source: u64, from: Mode, spsr: u64, target: u64) -> ReturnPlan {
        let mode = match controls::Regime::default().select_return(
            source,
            from,
            spsr,
            self.exlock_enabled,
        ) {
            controls::ReturnSelection::Aarch64(mode) => Some(mode),
            _ => None,
        };
        self.return_to(
            source,
            from,
            spsr,
            target,
            ReturnRoute {
                mode,
                pacm_enabled: mode.is_some_and(|mode| {
                    if mode == Mode::El0t {
                        self.pacm_enabled_el0
                    } else {
                        self.pacm_enabled_el1
                    }
                }),
                single_range: false,
            },
        )
    }

    pub(crate) fn return_to(
        self,
        source: u64,
        from: Mode,
        spsr: u64,
        target: u64,
        route: ReturnRoute,
    ) -> ReturnPlan {
        let illegal = route.mode.is_none();
        let mode = route.mode.unwrap_or(from);
        let base = if illegal {
            (source | IL) & !(ILLEGAL_ARBITRARY | UINJ | SS)
        } else {
            (spsr & !(MODE | SS | enabled(!route.pacm_enabled, PACM))) | mode as u64
        };
        let always = NZCV | DAIF | PAN | PM | ALLINT;
        let pstate = ((base & !always) | (spsr & always)) & self.features.mask();
        let target = if illegal && spsr & 16 != 0 {
            target & 0x0000_0000_ffff_fffc
        } else {
            self.instruction_address
                .normalize_for_regime(target, route.single_range)
        };
        ReturnPlan {
            pstate,
            mode,
            target,
            illegal,
        }
    }
}
