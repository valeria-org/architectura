//! ELR/SPSR software writes with the Arm GCS exception-state lock checks.

use super::{exception_link_register, saved_program_status};
use crate::arm64::{programs::MSR_GCS_EXCEPTION, regmap, unprivileged::ExceptionLevel};
use architectura_core::{
    DecoderFailure, DecoderFailureKind, InsnView, LiftError, OperandView, RegisterDesc, SemProgram,
    ValidatedInsn,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EffectiveNv(u8);

impl EffectiveNv {
    pub(crate) const fn bits(self) -> u8 {
        self.0
    }

    /// Effective `HCR_EL2.[NV2,NV1,NV]`, including the constrained `010` case.
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if matches!(bits, 0 | 1 | 2 | 3 | 5 | 7) {
            Some(Self(bits))
        } else {
            None
        }
    }
}

/// Inputs to the September 2026 ELR/SPSR register access pseudocode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteControls {
    pub aa64_implemented: bool,
    pub gcs_implemented: bool,
    pub vhe_implemented: bool,
    pub current_el: ExceptionLevel,
    /// ELIsInHost(EL2), including HCR and effective host state.
    pub el2_host: bool,
    pub effective_nv: EffectiveNv,
    /// GetCurrentEXLOCKEN(), false while halted or restarting.
    pub exlock_enabled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bank {
    El1,
    El2,
    El3,
    El12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Write {
    word: u32,
    bank: Bank,
    link: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteDestination {
    Register(RegisterDesc),
    /// Architectural NVMem offset. The adapter does not treat it as a
    /// register write or a flat memory address.
    NestedMemory {
        offset: u16,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteFault {
    Undefined,
    ExceptionLock { target: ExceptionLevel },
    SystemAccessTrap { esr: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WritePlan {
    destination: Result<WriteDestination, WriteFault>,
    lock_level: Option<ExceptionLevel>,
}

impl WritePlan {
    pub const fn reads_exlock(self) -> bool {
        self.lock_level.is_some()
    }

    pub const fn resolve(self, exlock: bool) -> Result<WriteDestination, WriteFault> {
        if let Some(target) = self.lock_level
            && exlock
        {
            return Err(WriteFault::ExceptionLock { target });
        }
        self.destination
    }
}

impl Write {
    fn decode_selector(selector: u16) -> Option<(Bank, bool)> {
        let bank = match selector & !1 {
            0xc200 => Bank::El1,
            0xe200 => Bank::El2,
            0xf200 => Bank::El3,
            0xea00 => Bank::El12,
            _ => return None,
        };
        Some((bank, selector & 1 != 0))
    }

    /// Decode only the register-source MSR forms and retain Rt for syndrome.
    pub fn from_word(word: u32) -> Option<Self> {
        if word & 0xffe0_0000 != 0xd500_0000 {
            return None;
        }
        let (bank, link) = Self::decode_selector((word >> 5) as u16)?;
        Some(Self { word, bank, link })
    }

    pub const fn selector(self) -> u16 {
        (self.word >> 5) as u16
    }

    pub const fn rt(self) -> u8 {
        (self.word & 31) as u8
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

    fn bank_destination(self, bank: ExceptionLevel) -> WriteDestination {
        let register = if self.link {
            exception_link_register(bank)
        } else {
            saved_program_status(bank)
        };
        WriteDestination::Register(register.expect("privileged exception register bank"))
    }

    const fn nested_memory(self) -> WriteDestination {
        WriteDestination::NestedMemory {
            offset: if self.link { 0x230 } else { 0x160 },
        }
    }

    pub fn plan(self, controls: WriteControls) -> WritePlan {
        use ExceptionLevel::{El0, El1, El2, El3};

        let undefined = Err(WriteFault::Undefined);
        let trap = Err(WriteFault::SystemAccessTrap {
            esr: self.system_access_esr(),
        });
        let write = |bank| Ok(self.bank_destination(bank));
        let nv = controls.effective_nv.0;
        let host = controls.vhe_implemented && controls.el2_host;
        let current = controls.current_el;
        let (destination, guarded) = if !controls.aa64_implemented
            || (self.bank == Bank::El12 && !controls.vhe_implemented)
        {
            (undefined, false)
        } else {
            match (current, self.bank) {
                (El0, _) | (El1 | El2, Bank::El3) => (undefined, false),
                (El1, Bank::El1) => match nv {
                    3 => (trap, false),
                    7 => (Ok(self.nested_memory()), false),
                    _ => (write(El1), true),
                },
                (El1, Bank::El2) => match nv {
                    1 | 3 => (trap, true),
                    5 | 7 => (write(El1), true),
                    _ => (undefined, false),
                },
                (El1, Bank::El12) => match nv {
                    5 => (Ok(self.nested_memory()), false),
                    1 | 3 | 7 => (trap, false),
                    _ => (undefined, false),
                },
                (El2, Bank::El1) if host => (write(El2), true),
                (El2, Bank::El2) => (write(El2), true),
                (El2 | El3, Bank::El12) if !host => (undefined, false),
                (El2 | El3, Bank::El1 | Bank::El12) => (write(El1), false),
                (El3, Bank::El2) => (write(El2), false),
                (El3, Bank::El3) => (write(El3), true),
            }
        };
        WritePlan {
            destination,
            lock_level: (guarded && controls.gcs_implemented && controls.exlock_enabled)
                .then_some(current),
        }
    }
}

/// Select independently of the active guest policy, after checking the
/// decoder feature snapshot, selector, source register and retained word.
pub(crate) fn program(
    insn: &ValidatedInsn,
    mnemonic: &str,
) -> Result<Option<&'static SemProgram>, LiftError> {
    if mnemonic != "MSR" || !insn.aarch64_gcs_implemented() {
        return Ok(None);
    }
    let decoded = match insn.operands() {
        [OperandView::SystemRegister(selector), OperandView::Register(register)]
            if selector.encoding_bits() == 16
                && Write::decode_selector(selector.encoding() as u16).is_some() =>
        {
            Some((*selector, *register))
        }
        _ => None,
    };
    let retained = insn.encoding().and_then(|encoding| {
        let bytes = encoding.as_bytes().try_into().ok()?;
        Write::from_word(u32::from_le_bytes(bytes))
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
        .with_detail("guarded ELR/SPSR MSR encoding disagrees with decoded operands")
    };
    let (selector, register) = decoded.ok_or_else(invalid)?;
    let access = retained.ok_or_else(invalid)?;
    let source = if access.rt() == 31 {
        regmap::XZR
    } else {
        u32::from(access.rt())
    };
    if insn.byte_len() != 4
        || insn.next_address() != insn.address().wrapping_add(4)
        || selector.encoding() != u64::from(access.selector())
        || register != regmap::gpr(source, 64)
    {
        return Err(invalid().into());
    }
    Ok(Some(&MSR_GCS_EXCEPTION))
}
