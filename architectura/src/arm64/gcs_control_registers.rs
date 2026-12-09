//! GCS control register access and physical bank fields.

use super::pointer_registers::{self, RegisterDestination};
use crate::arm64::unprivileged::ExceptionLevel;

pub use super::pointer_registers::{AccessControls, AccessFault};

const PCRSEL: u64 = 1 << 0;
const RVCHKEN: u64 = 1 << 5;
const EXLOCKEN: u64 = 1 << 6;
const PUSHMEN: u64 = 1 << 8;
const STREN: u64 = 1 << 9;
const NTR: u64 = 1 << 10;
const COMMON: u64 = PCRSEL | RVCHKEN | PUSHMEN | STREN;

/// The implemented fields of GCSCRE0_EL1 or a physical GCSCR_ELx register.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ControlFields(u64);

impl ControlFields {
    pub const fn from_raw(el: ExceptionLevel, value: u64) -> Self {
        let extra = if matches!(el, ExceptionLevel::El0) {
            NTR
        } else {
            EXLOCKEN
        };
        Self(value & (COMMON | extra))
    }

    pub const fn bits(self) -> u64 {
        self.0
    }
    pub const fn pcrsel(self) -> bool {
        self.0 & PCRSEL != 0
    }
    pub const fn rvchken(self) -> bool {
        self.0 & RVCHKEN != 0
    }
    pub const fn exlocken(self) -> bool {
        self.0 & EXLOCKEN != 0
    }
    pub const fn pushmen(self) -> bool {
        self.0 & PUSHMEN != 0
    }
    pub const fn stren(self) -> bool {
        self.0 & STREN != 0
    }
    pub const fn ntr(self) -> bool {
        self.0 & NTR != 0
    }
}

/// A GCSCR_ELx or GCSCRE0_EL1 MRS/MSR, including the VHE alias spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access(pointer_registers::Access);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Destination {
    Control(ExceptionLevel),
    /// A guest-translated NVMem access. The physical register is untouched.
    NestedMemory {
        offset: u16,
    },
}

impl Access {
    pub fn from_word(word: u32) -> Option<Self> {
        pointer_registers::Access::from_register_word(word)
            .filter(|access| access.is_control())
            .map(Self)
    }

    pub const fn selector(self) -> u16 {
        self.0.selector()
    }
    pub const fn is_read(self) -> bool {
        self.0.is_read()
    }
    pub const fn rt(self) -> u8 {
        self.0.rt()
    }
    pub const fn system_access_esr(self) -> u32 {
        self.0.system_access_esr()
    }

    /// In this family, `trap_el3_write` is the effective FGWTE3 GCSCR_EL3 bit.
    pub fn resolve(self, controls: AccessControls) -> Result<Destination, AccessFault> {
        self.0
            .resolve_register(controls)
            .map(|destination| match destination {
                RegisterDestination::Bank(level) => Destination::Control(level),
                RegisterDestination::NestedMemory { offset } => {
                    Destination::NestedMemory { offset }
                }
            })
    }
}
