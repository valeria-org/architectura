//! A64 Guarded Control Stack access, record and trap checks.
//!
//! The caller resolves the effective system controls and the GCS-specific
//! translation and permissions for the prepared access.

use super::unprivileged::{AccessControls, ExceptionLevel};
use architectura_core::MemoryAccessClass;

/// A GCS data access in AddrSpace::Data. This Arm-specific access class
/// distinguishes guarded accesses from ordinary accesses to the same bytes.
pub const MEMORY_CLASS: MemoryAccessClass = MemoryAccessClass::Vendor(0xa6c5);

/// GCSSS1 accesses follow a distinct coherence rule in Arm ARM D11.10.1.
pub const STACK_SWITCH_MEMORY_CLASS: MemoryAccessClass = MemoryAccessClass::Vendor(0xa6c6);

pub const BARRIER_WORD: u32 = 0xd503_227f;
#[cfg(feature = "reference")]
pub(crate) const BARRIER_BINDING: &str = "aarch64.system.gcsb.binding";
#[cfg(feature = "reference")]
pub(crate) const SWITCH_2_BINDING: &str = "aarch64.system.gcsss2.binding";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreKind {
    Current,
    Unprivileged,
}

impl StoreKind {
    /// The original whole-instruction callback contract.
    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn binding_name(self) -> &'static str {
        match self {
            Self::Current => "aarch64.system.gcsstr.binding",
            Self::Unprivileged => "aarch64.system.gcssttr.binding",
        }
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) fn from_binding(name: &str, revision: u32) -> Option<Self> {
        if revision != 0 {
            return None;
        }
        [Self::Current, Self::Unprivileged]
            .into_iter()
            .find(|kind| kind.binding_name() == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Store {
    kind: StoreKind,
    rn: u8,
    rt: u8,
}

/// Effective inputs to GCSSTR/GCSSTTR, CheckGCSSTREnabled and
/// CheckSPAlignment at the executing EL.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreControls {
    pub implemented: bool,
    pub access: AccessControls,
    /// The STREn field selected for the executing EL.
    pub store_enabled: bool,
    /// EL2Enabled() and effective HCR_EL2.TGE for an EL0 store trap.
    pub el0_traps_to_el2: bool,
    /// Effective EL1 fine-grained trap, including EL2/FGT enable controls.
    pub el1_fgt_traps_to_el2: bool,
    /// Effective SCTLR.SA or SA0 for the executing EL.
    pub check_sp_alignment: bool,
}

/// Inputs to the guarded data access. Address translation may resolve tags,
/// memory attributes and permissions using the selected access EL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreAccess {
    pub logical_address: u64,
    pub effective_el: ExceptionLevel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreFault {
    Undefined,
    Trap { target: ExceptionLevel, esr: u32 },
    StackPointerAlignment,
    DataAlignment,
}

impl Store {
    pub const fn from_word(word: u32) -> Option<Self> {
        let kind = match word & 0xffff_fc00 {
            0xd91f_0c00 => StoreKind::Current,
            0xd91f_1c00 => StoreKind::Unprivileged,
            _ => return None,
        };
        Some(Self {
            kind,
            rn: ((word >> 5) & 31) as u8,
            rt: (word & 31) as u8,
        })
    }

    pub const fn kind(self) -> StoreKind {
        self.kind
    }

    pub const fn source_value(self, input: u64) -> u64 {
        if self.rt == 31 {
            0
        } else {
            input
        }
    }

    pub const fn trap_esr(self) -> u32 {
        // EC=GCSFail, IL=1, ISS[23:20]=0010, Rn and Rt in ISS[14:5].
        0xb620_0000 | (self.rn as u32) << 10 | (self.rt as u32) << 5
    }

    /// Resolve access EL and all checks preceding address translation.
    pub fn prepare(self, controls: StoreControls, address: u64) -> Result<StoreAccess, StoreFault> {
        use ExceptionLevel::{El0, El1, El2};

        if !controls.implemented {
            return Err(StoreFault::Undefined);
        }
        let current = controls.access.current_el;
        let effective_el = match self.kind {
            StoreKind::Current => current,
            StoreKind::Unprivileged => controls.access.access_el(),
        };
        if effective_el == current {
            let target = if !controls.store_enabled {
                Some(match current {
                    El0 if controls.el0_traps_to_el2 => El2,
                    El0 => El1,
                    other => other,
                })
            } else if current == El1 && controls.el1_fgt_traps_to_el2 {
                Some(El2)
            } else {
                None
            };
            if let Some(target) = target {
                return Err(StoreFault::Trap {
                    target,
                    esr: self.trap_esr(),
                });
            }
        }
        if self.rn == 31 && controls.check_sp_alignment && !address.is_multiple_of(16) {
            return Err(StoreFault::StackPointerAlignment);
        }
        if !address.is_multiple_of(8) {
            return Err(StoreFault::DataAlignment);
        }
        Ok(StoreAccess {
            logical_address: address,
            effective_el,
        })
    }
}

/// Effective memory type at the translated GCSSS1 address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackMemoryType {
    Normal {
        inner_write_back: bool,
        outer_write_back: bool,
    },
    Device,
}

/// Translated address and resolved atomic scope for a guarded CAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtomicStackLocation {
    pub virtual_address: u64,
    pub backing_address: u64,
    pub memory_type: StackMemoryType,
    pub scope: architectura_core::AtomicScope,
    pub shareability: architectura_core::AtomicDomain,
}

impl AtomicStackLocation {
    #[cfg(feature = "arm64-guest")]
    pub(crate) const fn is_write_back_shareable(self) -> bool {
        matches!(
            self.memory_type,
            StackMemoryType::Normal {
                inner_write_back: true,
                outer_write_back: true,
            }
        ) && matches!(
            self.shareability,
            architectura_core::AtomicDomain::InnerShareable
                | architectura_core::AtomicDomain::OuterShareable
        )
    }

    pub fn request(
        self,
        endian: architectura_core::MemoryEndian,
    ) -> architectura_core::MemoryAccessRequest {
        use architectura_core::{
            AddrSpace, AlignmentUnit, AtomicAccess, AtomicUnit, Atomicity, MayFaultPolicy,
            MemoryAccessRequest, MemoryAlignment, MemoryOrdering,
        };
        let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, 64, 8, endian);
        request.class = STACK_SWITCH_MEMORY_CLASS;
        request.ordering = MemoryOrdering::Relaxed;
        request.may_fault = MayFaultPolicy::MayFault;
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            self.scope,
            self.shareability,
        ));
        request.alignment = MemoryAlignment::Required {
            boundary: 8,
            unit: AlignmentUnit::AddressableUnit,
        };
        request
    }
}

#[cfg(feature = "arm64-guest")]
pub(crate) const CALL_BINDING: &str = "aarch64.gcs.procedure_call";
#[cfg(feature = "arm64-guest")]
pub(crate) const RETURN_BINDING: &str = "aarch64.gcs.procedure_return";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BranchInstruction {
    Bl,
    Blr(u8),
    Ret(u8),
    #[cfg(feature = "arm64-guest")]
    Authenticated(AuthenticatedBranch),
}

impl BranchInstruction {
    pub(crate) const fn from_word(word: u32) -> Option<Self> {
        if word & 0xfc00_0000 == 0x9400_0000 {
            return Some(Self::Bl);
        }
        let rn = ((word >> 5) & 31) as u8;
        match word & !0x3e0 {
            0xd63f_0000 => Some(Self::Blr(rn)),
            0xd65f_0000 => Some(Self::Ret(rn)),
            _ => None,
        }
    }

    #[cfg(feature = "arm64-guest")]
    pub(crate) fn check_return_target(
        self,
        controls: StackControls,
        entry: u64,
        target: u64,
        compare: bool,
    ) -> Result<(), StackFault> {
        if let Self::Authenticated(branch) = self {
            return branch.check_return_target(controls, entry, target, compare);
        }
        if let Self::Ret(rn) = self
            && compare
            && entry != target
        {
            return Err(StackFault::DataCheck {
                target: exception_target(controls),
                esr: 0xb600_0000 | (u32::from(rn) << 5),
            });
        }
        Ok(())
    }
}

#[cfg(feature = "arm64-guest")]
pub(crate) const AUTHENTICATED_TRANSFER_BINDING: &str = "aarch64.pauth.transfer.state";

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuthenticatedBranch {
    Call,
    Return { key_b: bool },
}

#[cfg(feature = "arm64-guest")]
impl AuthenticatedBranch {
    pub(crate) const fn from_word(word: u32) -> Option<Self> {
        if word & 0xfeff_f800 == 0xd63f_0800 && (word & 0x0100_0000 != 0 || word & 31 == 31) {
            return Some(Self::Call);
        }
        // RETAA/B and RETAA/BSPPCR have the same decoding with Rm=31
        // reserved for the former. Their GCS syndrome is identical.
        if word & 0xffff_fbe0 == 0xd65f_0be0 {
            return Some(Self::Return {
                key_b: word & 0x400 != 0,
            });
        }
        if word & 0xffc0_001f == 0x5500_001f {
            return Some(Self::Return {
                key_b: word & 0x0020_0000 != 0,
            });
        }
        None
    }

    pub(crate) fn check_return_target(
        self,
        controls: StackControls,
        entry: u64,
        target: u64,
        compare: bool,
    ) -> Result<(), StackFault> {
        if let Self::Return { key_b } = self
            && compare
            && entry != target
        {
            return Err(StackFault::DataCheck {
                target: exception_target(controls),
                esr: 0xb600_03c2 | u32::from(key_b),
            });
        }
        Ok(())
    }
}

/// Select the guarded forms only with the explicit decode feature and a
/// matching A64 word and operand. This leaves the base branch routes intact.
pub(crate) fn branch_program(
    insn: &mut architectura_core::ValidatedInsn,
    mnemonic: &str,
    arch: &architectura_core::ArchManifest,
    profile: &architectura_core::ModeProfile,
    limits: &architectura_core::ResourceLimits,
) -> Result<Option<&'static architectura_core::SemProgram>, architectura_core::LiftError> {
    use architectura_core::{
        DecodedImmediate, DecoderFailure, DecoderFailureKind, InsnView, OperandView,
    };

    if !insn.aarch64_gcs_implemented() || !matches!(mnemonic, "BL" | "BLR" | "RET") {
        return Ok(None);
    }
    let pc = insn.address();
    let byte_len = insn.byte_len();
    let invalid = || {
        DecoderFailure::new(DecoderFailureKind::InvalidEncoding, pc, byte_len)
            .with_detail("guarded AArch64 branch encoding disagrees with decoded operands")
    };
    if byte_len != 4 || insn.next_address() != pc.wrapping_add(4) {
        return Err(invalid().into());
    }
    let bytes = insn
        .encoding()
        .and_then(|encoding| encoding.as_bytes().try_into().ok());
    let word = u32::from_le_bytes(bytes.ok_or_else(invalid)?);
    let branch = BranchInstruction::from_word(word).ok_or_else(invalid)?;
    let encoding =
        OperandView::Immediate(DecodedImmediate::try_from_u64(u64::from(word), 32).unwrap());
    let program = match (mnemonic, branch, insn.operands()) {
        ("BL", BranchInstruction::Bl, [OperandView::Immediate(target)]) => {
            let offset = i64::from(((word << 6) as i32) >> 6) * 4;
            if target.try_u64().ok() != Some(pc.wrapping_add_signed(offset)) {
                return Err(invalid().into());
            }
            insn.append_program_operands(arch, profile, &[encoding], limits)?;
            &super::programs::BL_GCS
        }
        ("RET", BranchInstruction::Ret(30), []) => {
            let lr = OperandView::Register(super::regmap::REG_LR);
            insn.append_program_operands(arch, profile, &[lr, encoding], limits)?;
            &super::programs::RET_GCS
        }
        ("BLR", BranchInstruction::Blr(rn), [OperandView::Register(reg)])
        | ("RET", BranchInstruction::Ret(rn), [OperandView::Register(reg)]) => {
            let cid = if rn == 31 {
                super::regmap::XZR
            } else {
                u32::from(rn)
            };
            if *reg != super::regmap::gpr(cid, 64) {
                return Err(invalid().into());
            }
            insn.append_program_operands(arch, profile, &[encoding], limits)?;
            if mnemonic == "BLR" {
                &super::programs::BLR_GCS
            } else {
                &super::programs::RET_GCS
            }
        }
        _ => return Err(invalid().into()),
    };
    Ok(Some(program))
}

/// Effective inputs to GCSEnabled and the instruction-specific GCS checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StackControls {
    /// FEAT_GCS and FEAT_AA64 are implemented.
    pub implemented: bool,
    pub current_el: ExceptionLevel,
    /// GCSEnabled for the current EL, after SCR_EL3 and HCRX_EL2 gates.
    pub enabled: bool,
    /// The PUSHMEn field selected for the executing EL.
    pub pushm_enabled: bool,
    /// EL2Enabled() and effective HCR_EL2.TGE.
    pub el0_traps_to_el2: bool,
    /// Effective HFGITR_EL2.nGCSPUSHM_EL1 == 0, including FGT enable controls.
    pub el1_pushm_fgt_traps_to_el2: bool,
}

/// Effective controls for the exception-record system instructions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExceptionControls {
    /// GetCurrentEXLOCKEN(), which is false while halted or restarting.
    pub exlock_enabled: bool,
    /// Effective HFGITR_EL2.nGCSEPP == 0, including FGT enable controls.
    pub el1_fgt_traps_to_el2: bool,
}

/// Architectural PSTATE.EXLOCK storage.
pub const EXLOCK: architectura_core::RegisterDesc = super::regmap::system(0x688, 1);

/// Architectural ELR_ELx storage for a privileged exception level.
pub const fn exception_link_register(
    el: ExceptionLevel,
) -> Option<architectura_core::RegisterDesc> {
    match el {
        ExceptionLevel::El0 => None,
        el => Some(super::regmap::system(0x68c + el as u32, 64)),
    }
}

/// Architectural SPSR_ELx storage for a privileged exception level.
pub const fn saved_program_status(el: ExceptionLevel) -> Option<architectura_core::RegisterDesc> {
    match el {
        ExceptionLevel::El0 => None,
        el => Some(super::regmap::system(0x690 + el as u32, 64)),
    }
}

/// The current exception level's architectural GCSPR_ELx storage.
pub const fn stack_pointer(el: ExceptionLevel) -> architectura_core::RegisterDesc {
    super::regmap::system(0x684 + el as u32, 64)
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StackKind {
    PushM,
    PushX,
    PopM,
    PopX,
    PopCx,
    Switch1,
    Switch2,
}

#[cfg(feature = "arm64-guest")]
impl StackKind {
    pub(crate) const POP_M_BINDING: &'static str = "aarch64.system.gcspopm.binding";
    pub(crate) const SWITCH_2_BINDING: &'static str = SWITCH_2_BINDING;

    pub(crate) fn from_binding(name: &str, revision: u32) -> Option<Self> {
        match (name, revision) {
            ("aarch64.system.gcspushm.binding", 0) => Some(Self::PushM),
            ("aarch64.system.gcspushx.binding", 0) => Some(Self::PushX),
            (Self::POP_M_BINDING, 1) => Some(Self::PopM),
            ("aarch64.system.gcsss1.binding", 0) => Some(Self::Switch1),
            (Self::SWITCH_2_BINDING, 1) => Some(Self::Switch2),
            ("aarch64.system.gcspopx.binding", 0) => Some(Self::PopX),
            ("aarch64.system.gcspopcx.binding", 0) => Some(Self::PopCx),
            _ => None,
        }
    }

    pub(crate) const fn read_count(self) -> usize {
        match self {
            Self::PushM | Self::PushX | Self::Switch1 => 0,
            Self::PopM | Self::Switch2 => 1,
            Self::PopX | Self::PopCx => 4,
        }
    }

    pub(crate) const fn has_exception_lock(self) -> bool {
        matches!(self, Self::PushX | Self::PopCx)
    }
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StackInstruction {
    pub(crate) kind: StackKind,
    rt: u8,
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StackFault {
    Undefined,
    AccessTrap { target: ExceptionLevel, esr: u32 },
    ExceptionAccessTrap { esr: u32 },
    ExceptionLock { target: ExceptionLevel },
    DataCheck { target: ExceptionLevel, esr: u32 },
}

#[cfg(feature = "arm64-guest")]
impl StackInstruction {
    pub(crate) const fn from_word(word: u32) -> Option<Self> {
        let kind = match word & !31 {
            0xd50b_7700 => StackKind::PushM,
            0xd52b_7720 => StackKind::PopM,
            0xd50b_7740 => StackKind::Switch1,
            0xd52b_7760 => StackKind::Switch2,
            0xd508_7780 => StackKind::PushX,
            0xd508_77a0 => StackKind::PopCx,
            0xd508_77c0 => StackKind::PopX,
            _ => return None,
        };
        Some(Self {
            kind,
            rt: (word & 31) as u8,
        })
    }

    pub(crate) const fn source_value(self, input: u64) -> u64 {
        if self.rt == 31 {
            0
        } else {
            input
        }
    }

    pub(crate) fn check_encoding(self, controls: StackControls) -> Result<(), StackFault> {
        // Select UNDEFINED from the allowed outcomes for exception-record
        // instructions with Rt != 31.
        if !controls.implemented
            || (matches!(
                self.kind,
                StackKind::PushX | StackKind::PopX | StackKind::PopCx
            ) && (controls.current_el == ExceptionLevel::El0 || self.rt != 31))
        {
            return Err(StackFault::Undefined);
        }
        Ok(())
    }

    /// Check instruction access before GCSEnabled. Preflight can omit the
    /// EXLOCK value to bound effects without reading architectural state.
    pub(crate) fn prepare(
        self,
        controls: StackControls,
        exception: ExceptionControls,
        exlock: Option<bool>,
    ) -> Result<bool, StackFault> {
        use ExceptionLevel::{El1, El2};

        self.check_encoding(controls)?;
        if self.kind.has_exception_lock() {
            if exception.exlock_enabled && exlock == Some(self.kind == StackKind::PopCx) {
                return Err(StackFault::ExceptionLock {
                    target: controls.current_el,
                });
            }
            if controls.current_el == El1 && exception.el1_fgt_traps_to_el2 {
                let esr = if self.kind == StackKind::PushX {
                    0x6218_1fee
                } else {
                    0x621a_1fee
                };
                return Err(StackFault::ExceptionAccessTrap { esr });
            }
        }
        if self.kind == StackKind::PushM {
            let target = if !controls.pushm_enabled {
                Some(exception_target(controls))
            } else if controls.current_el == El1 && controls.el1_pushm_fgt_traps_to_el2 {
                Some(El2)
            } else {
                None
            };
            if let Some(target) = target {
                // AArch64_SystemAccessTrapSyndrome for SYS #3, C7, C7, #0, Xt.
                return Err(StackFault::AccessTrap {
                    target,
                    esr: 0x6210_dc0e | (self.rt as u32) << 5,
                });
            }
        }
        Ok(controls.enabled)
    }

    pub(crate) fn check_record(
        self,
        controls: StackControls,
        entry: u64,
    ) -> Result<(), StackFault> {
        let subtype = match self.kind {
            StackKind::PopM if entry & 3 != 0 => 1,
            StackKind::Switch2 if entry & 7 != 5 => 5,
            StackKind::PopX if entry != 9 => 9,
            _ => return Ok(()),
        };
        Err(self.data_check(controls, subtype))
    }

    pub(crate) fn check_switch_capability(
        self,
        controls: StackControls,
        entry: u64,
        expected: u64,
    ) -> Result<(), StackFault> {
        if entry != expected {
            return Err(self.data_check(controls, 4));
        }
        Ok(())
    }

    pub(crate) fn check_exception_register(
        self,
        controls: StackControls,
        entry: u64,
        expected: u64,
    ) -> Result<(), StackFault> {
        if entry != expected {
            return Err(self.data_check(controls, 8));
        }
        Ok(())
    }

    fn data_check(self, controls: StackControls, subtype: u32) -> StackFault {
        // Select the encoded Rt for SS2 and 31 for POPCX's arbitrary ISS[9:5].
        StackFault::DataCheck {
            target: exception_target(controls),
            esr: 0xb600_0000 | (self.rt as u32) << 5 | subtype,
        }
    }
}

#[cfg(feature = "arm64-guest")]
fn exception_target(controls: StackControls) -> ExceptionLevel {
    use ExceptionLevel::{El0, El1, El2};
    match controls.current_el {
        El0 if controls.el0_traps_to_el2 => El2,
        El0 => El1,
        el => el,
    }
}

#[path = "gcs_exception.rs"]
pub mod exception_registers;

#[path = "gcs_exception_transition.rs"]
pub mod exception_transition;

#[path = "gcs_pointer_registers.rs"]
pub mod pointer_registers;

#[path = "gcs_control_registers.rs"]
pub mod control_registers;

/// The physical GCSCRE0_EL1 or GCSCR_ELx control cell for the selected EL.
pub const fn control_register(el: ExceptionLevel) -> architectura_core::RegisterDesc {
    super::regmap::system(0x69c + el as u32, 64)
}

pub(crate) const fn system_access_esr(word: u32) -> u32 {
    // EC=0x18, IL=1, with the original op fields, Rt and direction.
    0x6200_0000
        | (((word >> 19) & 3) << 20)
        | (((word >> 5) & 7) << 17)
        | (((word >> 16) & 7) << 14)
        | (((word >> 12) & 15) << 10)
        | ((word & 31) << 5)
        | (((word >> 8) & 15) << 1)
        | ((word >> 21) & 1)
}
