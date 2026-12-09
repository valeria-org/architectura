//! AArch64 branch-target compatibility and retirement from Arm September
//! 2026 ASL. The PE owner supplies the effective fetch and control state.

use super::{
    gcs::exception_transition::{EntryRequest, Vector},
    unprivileged::ExceptionLevel,
};

pub const BTYPE_MASK: u64 = 3 << 10;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum BranchType {
    #[default]
    None = 0,
    CallOrJump = 1,
    Call = 2,
    Jump = 3,
}

impl BranchType {
    pub const fn from_pstate(pstate: u64) -> Self {
        match pstate & BTYPE_MASK {
            0 => Self::None,
            0x400 => Self::CallOrJump,
            0x800 => Self::Call,
            _ => Self::Jump,
        }
    }

    pub const fn replace_in(self, pstate: u64) -> u64 {
        (pstate & !BTYPE_MASK) | ((self as u64) << 10)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LandingControls {
    /// Implementation capability, independent of effective PAC key enables.
    pub pauth: bool,
    pub pauth_lr: bool,
    pub pauth_enhanced: bool,
    /// Effective SCTLR_ELx.BT0, BT1 or BT, with host banking resolved.
    /// Required only for a remaining jump-type PAC landing.
    pub effective_bt: Option<bool>,
    /// Effective SCTLR2.BTD0/BTD, including SCTLR2 control admission and
    /// EL0 host banking. Applies only to legacy PACIxSP with PAuth_EnhCtl.
    pub effective_btd: Option<bool>,
    /// EDSCR.HDE && HaltingAllowed(). Required for an HLT landing check.
    pub hlt_permitted: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequiredControl {
    GuardedPage,
    PacBt,
    PacBtd,
    HaltEligibility,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstructionBody {
    Execute,
    Nop,
    Undefined,
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Retirement {
    Set(BranchType),
    Preserve,
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Instruction {
    Bti(u8),
    PacSp,
    PacSpPc,
    Breakpoint,
    Halt,
    Jump { register: u8, authenticated: bool },
    Call { authenticated: bool },
    StatusRestore,
    Other,
}

#[cfg(feature = "arm64-guest")]
impl Instruction {
    pub(crate) fn from_word(word: u32) -> Self {
        if word & !0xc0 == 0xd503_241f {
            return Self::Bti(((word >> 6) & 3) as u8);
        }
        match word {
            0xd503_233f | 0xd503_237f => return Self::PacSp,
            0xdac1_a3fe | 0xdac1_a7fe => return Self::PacSpPc,
            0xd69f_03e0 | 0xd69f_0bff | 0xd69f_0fff | 0xd6bf_03e0 => return Self::StatusRestore,
            _ => {}
        }
        let register = ((word >> 5) & 31) as u8;
        match word & !0x3e0 {
            0xd61f_0000 => {
                return Self::Jump {
                    register,
                    authenticated: false,
                }
            }
            0xd63f_0000 => {
                return Self::Call {
                    authenticated: false,
                }
            }
            _ => {}
        }
        match word & 0xffe0_001f {
            0xd420_0000 => return Self::Breakpoint,
            0xd440_0000 => return Self::Halt,
            _ => {}
        }
        // BRA and BLRA have either an explicit modifier (Z=1), or a
        // zero modifier with Rm=31. Decode other words in the embedding.
        if word & (1 << 24) != 0 || word & 31 == 31 {
            match word & 0xfeff_f800 {
                0xd61f_0800 => {
                    return Self::Jump {
                        register,
                        authenticated: true,
                    }
                }
                0xd63f_0800 => {
                    return Self::Call {
                        authenticated: true,
                    }
                }
                _ => {}
            }
        }
        // RET, authenticated RET and ordinary instructions all leave
        // BTypeNext at zero. Exception/debug returns own status restoration.
        Self::Other
    }

    pub(crate) fn body(self, controls: LandingControls) -> InstructionBody {
        match self {
            Self::Bti(_) => InstructionBody::Nop,
            Self::PacSp if !controls.pauth => InstructionBody::Nop,
            Self::PacSpPc if !controls.pauth_lr => InstructionBody::Undefined,
            Self::Halt if controls.hlt_permitted == Some(false) => InstructionBody::Undefined,
            Self::Jump {
                authenticated: true,
                ..
            }
            | Self::Call {
                authenticated: true,
            } if !controls.pauth => InstructionBody::Undefined,
            _ => InstructionBody::Execute,
        }
    }

    fn compatible(
        self,
        branch_type: BranchType,
        controls: LandingControls,
    ) -> Result<bool, RequiredControl> {
        match self {
            Self::Bti(0) => Ok(branch_type == BranchType::None),
            Self::Bti(1) => Ok(branch_type != BranchType::Jump),
            Self::Bti(2) => Ok(branch_type != BranchType::Call),
            Self::Bti(3) | Self::Breakpoint => Ok(true),
            Self::Bti(_) => unreachable!(),
            Self::PacSp if controls.pauth => {
                if controls.pauth_enhanced
                    && controls.effective_btd.ok_or(RequiredControl::PacBtd)?
                {
                    return Ok(branch_type == BranchType::None);
                }
                pac_compatible(branch_type, controls)
            }
            Self::PacSpPc if controls.pauth_lr => pac_compatible(branch_type, controls),
            Self::Halt => controls
                .hlt_permitted
                .ok_or(RequiredControl::HaltEligibility),
            _ => Ok(false),
        }
    }

    /// EndOfDecode handles this decision even on its NOP and UNDEFINED
    /// paths. Unknown guarded classification matters when the instruction
    /// cannot already be proved compatible.
    pub(crate) fn target_admitted(
        self,
        branch_type: BranchType,
        halted: bool,
        guarded: Option<bool>,
        controls: LandingControls,
    ) -> Result<bool, RequiredControl> {
        if halted || branch_type == BranchType::None || guarded == Some(false) {
            return Ok(true);
        }
        let compatibility = self.compatible(branch_type, controls);
        match (guarded, compatibility) {
            (_, Ok(true)) => Ok(true),
            (None, _) => Err(RequiredControl::GuardedPage),
            (Some(_), result) => result,
        }
    }

    pub(crate) fn retirement(self, guarded: Option<bool>) -> Result<Retirement, RequiredControl> {
        let branch_type = match self {
            Self::Jump {
                register: 16 | 17, ..
            } => BranchType::CallOrJump,
            Self::Jump { .. } => match guarded.ok_or(RequiredControl::GuardedPage)? {
                true => BranchType::Jump,
                false => BranchType::CallOrJump,
            },
            Self::Call { .. } => BranchType::Call,
            Self::StatusRestore => return Ok(Retirement::Preserve),
            _ => BranchType::None,
        };
        Ok(Retirement::Set(branch_type))
    }
}

#[cfg(feature = "arm64-guest")]
fn pac_compatible(
    branch_type: BranchType,
    controls: LandingControls,
) -> Result<bool, RequiredControl> {
    if branch_type == BranchType::Jump {
        Ok(!controls.effective_bt.ok_or(RequiredControl::PacBt)?)
    } else {
        Ok(true)
    }
}

/// Routed Branch Target exception for the target instruction address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BranchTargetException {
    pub preferred_return: u64,
    pub target_el: ExceptionLevel,
    pub branch_type: BranchType,
}

impl BranchTargetException {
    pub const fn route(
        address: u64,
        current_el: ExceptionLevel,
        el2_enabled: bool,
        tge: bool,
        branch_type: BranchType,
    ) -> Self {
        use ExceptionLevel::{El0, El1, El2, El3};
        let target_el = match current_el {
            El3 => El3,
            El2 => El2,
            El0 if el2_enabled && tge => El2,
            El0 | El1 => El1,
        };
        Self {
            preferred_return: address,
            target_el,
            branch_type,
        }
    }

    pub const fn esr(self) -> u32 {
        // EC=0x0d, IL=1, ISS[1:0]=PSTATE.BTYPE.
        0x3600_0000 | self.branch_type as u32
    }

    /// Match AArch64_TakeException's synchronous entry with the old BTYPE
    /// preserved in SPSR. The exception has no FAR report.
    pub const fn entry_request(self) -> EntryRequest {
        EntryRequest {
            vector: Vector::Synchronous,
            preferred_return: self.preferred_return,
            esr: Some(self.esr() as u64),
            far: None,
            zero_saved_btype: false,
        }
    }
}
