//! Checked GCSPR and shared GCS system-register access from Arm September 2026.

use super::exception_registers::EffectiveNv;
use crate::arm64::{programs, regmap, unprivileged::ExceptionLevel};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, SemProgram, ValidatedInsn,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum El3Permission {
    /// SCR_EL3.GCSEn permits access.
    #[default]
    Enabled,
    /// SCR_EL3.GCSEn=0 with neither SDD undefined rule active.
    Trap,
    /// SCR_EL3.GCSEn=0 and EL3SDDUndef(), at the ordinary check position.
    Undefined,
    /// SCR_EL3.GCSEn=0 and EL3SDDUndefPriority().
    PriorityUndefined,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FineGrainedTraps {
    /// Effective HFGRTR_EL2.nGCS_EL0 == 0 including feature and SCR gating.
    pub read_el0: bool,
    pub write_el0: bool,
    pub read_el1: bool,
    pub write_el1: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessControls {
    pub implemented: bool,
    pub current_el: ExceptionLevel,
    pub el2_enabled: bool,
    pub el0_in_host: bool,
    pub el2_in_host: bool,
    pub vhe_implemented: bool,
    pub effective_nv: EffectiveNv,
    /// None describes a PE without EL3.
    pub el3: Option<El3Permission>,
    /// Effective GCSCRE0_EL1.nTR == 1 for an EL0 GCSPR_EL0 read.
    pub el0_read_allowed: bool,
    pub el0_tge_traps_to_el2: bool,
    pub fine_grained: FineGrainedTraps,
    /// Effective FEAT_FGWTE3 && the FGWTE3_EL3 bit for the accessed family.
    pub trap_el3_write: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bank {
    El0,
    El1,
    El2,
    El3,
    El12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    word: u32,
    bank: Bank,
    control: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Destination {
    Pointer(ExceptionLevel),
    /// Raw NVMem accesses use the guest translation and the specified offset.
    NestedMemory {
        offset: u16,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegisterDestination {
    Bank(ExceptionLevel),
    NestedMemory { offset: u16 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessFault {
    Undefined,
    Trap { target: ExceptionLevel, esr: u32 },
}

impl Access {
    fn decode_selector(selector: u16) -> Option<(Bank, bool)> {
        let decoded = match selector {
            0xd929 => (Bank::El0, false),
            0xc129 => (Bank::El1, false),
            0xe129 => (Bank::El2, false),
            0xf129 => (Bank::El3, false),
            0xe929 => (Bank::El12, false),
            0xc12a => (Bank::El0, true),
            0xc128 => (Bank::El1, true),
            0xe128 => (Bank::El2, true),
            0xf128 => (Bank::El3, true),
            0xe928 => (Bank::El12, true),
            _ => return None,
        };
        Some(decoded)
    }

    pub fn from_word(word: u32) -> Option<Self> {
        Self::from_register_word(word).filter(|access| !access.control)
    }

    pub(crate) fn from_register_word(word: u32) -> Option<Self> {
        if word & 0xffc0_0000 != 0xd500_0000 {
            return None;
        }
        let (bank, control) = Self::decode_selector((word >> 5) as u16)?;
        Some(Self {
            word,
            bank,
            control,
        })
    }

    pub(crate) const fn is_control(self) -> bool {
        self.control
    }

    /// Only the EL0 execution of this operation consults nTR.
    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn uses_el0_ntr(self) -> bool {
        !self.control && matches!(self.bank, Bank::El0) && self.is_read()
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn physical_register(
        self,
        level: ExceptionLevel,
    ) -> architectura_core::RegisterDesc {
        if self.control {
            super::control_register(level)
        } else {
            super::stack_pointer(level)
        }
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn normalize_register_value(self, level: ExceptionLevel, value: u64) -> u64 {
        if self.control {
            super::control_registers::ControlFields::from_raw(level, value).bits()
        } else {
            Self::pointer_value(value)
        }
    }

    pub const fn selector(self) -> u16 {
        (self.word >> 5) as u16
    }

    pub const fn rt(self) -> u8 {
        (self.word & 31) as u8
    }

    pub const fn is_read(self) -> bool {
        self.word & (1 << 21) != 0
    }

    pub const fn pointer_value(value: u64) -> u64 {
        value & !7
    }

    pub const fn source_value(self, input: u64) -> u64 {
        if self.rt() == 31 {
            0
        } else {
            input
        }
    }

    pub const fn system_access_esr(self) -> u32 {
        super::system_access_esr(self.word)
    }

    pub fn resolve(self, controls: AccessControls) -> Result<Destination, AccessFault> {
        self.resolve_register(controls)
            .map(|destination| match destination {
                RegisterDestination::Bank(level) => Destination::Pointer(level),
                RegisterDestination::NestedMemory { offset } => {
                    Destination::NestedMemory { offset }
                }
            })
    }

    pub(crate) fn resolve_register(
        self,
        controls: AccessControls,
    ) -> Result<RegisterDestination, AccessFault> {
        use AccessFault::Undefined;
        use ExceptionLevel::{El0, El1, El2, El3};

        let current = controls.current_el;
        if !controls.implemented || (self.bank == Bank::El12 && !controls.vhe_implemented) {
            return Err(Undefined);
        }
        let trap = |target| {
            Err(AccessFault::Trap {
                target,
                esr: self.system_access_esr(),
            })
        };
        let read = self.is_read();
        let el3 = controls.el3.unwrap_or_default();
        let priority_range = match self.bank {
            Bank::El0 if read && !self.control => current != El3,
            Bank::El0 | Bank::El1 => matches!(current, El1 | El2),
            Bank::El2 | Bank::El12 => current == El2,
            Bank::El3 => false,
        };
        if el3 == El3Permission::PriorityUndefined && priority_range {
            return Err(Undefined);
        }
        let el3_gate = |destination| match el3 {
            El3Permission::Enabled => Ok(destination),
            El3Permission::Trap => trap(El3),
            El3Permission::Undefined | El3Permission::PriorityUndefined => Err(Undefined),
        };
        let register = RegisterDestination::Bank;
        let fgt0 = controls.el2_enabled
            && if read {
                controls.fine_grained.read_el0
            } else {
                controls.fine_grained.write_el0
            };
        let fgt1 = controls.el2_enabled
            && if read {
                controls.fine_grained.read_el1
            } else {
                controls.fine_grained.write_el1
            };
        let host2 = controls.vhe_implemented && controls.el2_in_host;
        let nv = if controls.el2_enabled {
            controls.effective_nv.bits()
        } else {
            0
        };
        let nvmem = RegisterDestination::NestedMemory {
            offset: if self.control { 0x8d0 } else { 0x8c0 },
        };
        match (self.bank, current) {
            (Bank::El0, El0) if !read || self.control => Err(Undefined),
            (Bank::El0, El0) if !controls.el0_read_allowed => {
                trap(if controls.el2_enabled && controls.el0_tge_traps_to_el2 {
                    El2
                } else {
                    El1
                })
            }
            (Bank::El0, El0) if fgt0 && !controls.el0_in_host => trap(El2),
            (Bank::El0, El1) if fgt0 => trap(El2),
            (Bank::El0, El0 | El1 | El2) => el3_gate(register(El0)),
            (Bank::El0, El3) => Ok(register(El0)),
            (Bank::El1, El1) if fgt1 => trap(El2),
            (Bank::El1, El1) => el3_gate(if nv == 7 { nvmem } else { register(El1) }),
            (Bank::El1, El2) => el3_gate(register(if host2 { El2 } else { El1 })),
            (Bank::El1, El3) => Ok(register(El1)),
            (Bank::El2, El1) if nv & 1 != 0 => trap(El2),
            (Bank::El2, El2) => el3_gate(register(El2)),
            (Bank::El2, El3) => Ok(register(El2)),
            (Bank::El12, El1) if nv == 5 => Ok(nvmem),
            (Bank::El12, El1) if nv & 1 != 0 => trap(El2),
            (Bank::El12, El2) if host2 => el3_gate(register(El1)),
            (Bank::El12, El3) if host2 => Ok(register(El1)),
            (Bank::El3, El3) if controls.el3.is_some() => {
                if !read && controls.trap_el3_write {
                    trap(El3)
                } else {
                    Ok(register(El3))
                }
            }
            _ => Err(Undefined),
        }
    }
}

pub(crate) fn program(
    insn: &ValidatedInsn,
    mnemonic: &str,
) -> Result<Option<&'static SemProgram>, LiftError> {
    if !insn.aarch64_gcs_implemented() || !matches!(mnemonic, "MRS" | "MSR") {
        return Ok(None);
    }
    let read = mnemonic == "MRS";
    let decoded = match (read, insn.operands()) {
        (true, [OperandView::Register(register), OperandView::SystemRegister(selector)])
        | (false, [OperandView::SystemRegister(selector), OperandView::Register(register)])
            if selector.encoding_bits() == 16
                && Access::decode_selector(selector.encoding() as u16).is_some() =>
        {
            Some((*selector, *register))
        }
        _ => None,
    };
    let retained = insn.encoding().and_then(|encoding| {
        let bytes = encoding.as_bytes().try_into().ok()?;
        Access::from_register_word(u32::from_le_bytes(bytes))
    });
    if decoded.is_none() && retained.is_none() {
        return Ok(None);
    }
    let invalid = || {
        DecoderFailure::new(
            DecoderFailureKind::InvalidEncoding,
            insn.address(),
            insn.byte_len(),
        )
        .with_detail("guarded GCS register encoding disagrees with decoded operands")
    };
    let (selector, register) = decoded.ok_or_else(invalid)?;
    let access = retained.ok_or_else(invalid)?;
    let rt = if access.rt() == 31 {
        regmap::XZR
    } else {
        u32::from(access.rt())
    };
    if insn.byte_len() != 4
        || insn.next_address() != insn.address().wrapping_add(4)
        || access.is_read() != read
        || selector.encoding() != u64::from(access.selector())
        || register != regmap::gpr(rt, 64)
    {
        return Err(invalid().into());
    }
    Ok(Some(match (access.is_control(), read) {
        (true, true) => &programs::MRS_GCS_CONTROL,
        (true, false) => &programs::MSR_GCS_CONTROL,
        (false, true) => &programs::MRS_GCS_POINTER,
        (false, false) => &programs::MSR_GCS_POINTER,
    }))
}
