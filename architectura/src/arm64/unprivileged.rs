//! A64 unprivileged instruction access EL and direct stage 1 data permissions.
use architectura_core::{DecodedImmediate, InsnView, OperandView, ValidatedInsn, Writeback};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ExceptionLevel {
    #[default]
    El0,
    El1,
    El2,
    El3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessControls {
    pub current_el: ExceptionLevel,
    /// FEAT_UAO and PSTATE.UAO are both active.
    pub uao: bool,
    /// `EffectiveHCR_EL2_NVx()[1:0]` is `0b11`.
    pub virtual_el2_permissions: bool,
    /// The EL0 translation regime is the EL2 host regime.
    pub el0_is_host: bool,
}

impl AccessControls {
    pub const fn access_el(self) -> ExceptionLevel {
        use ExceptionLevel::*;
        match self.current_el {
            El1 if !(self.uao || self.virtual_el2_permissions) => El0,
            El2 if !self.uao && self.el0_is_host => El0,
            current => current,
        }
    }
}

/// Stage 1 data permissions after leaf, hierarchical and PAN checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DataPermissions {
    pub privileged_read: bool,
    pub privileged_write: bool,
    pub unprivileged_read: bool,
    pub unprivileged_write: bool,
}

/// Inputs to the direct permission format. A page walker supplies the
/// effective hierarchy and controls, including the NV1 exception to PAN.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirectPermissions {
    pub ap: u8,
    pub ap_table: u8,
    pub serves_el0: bool,
    /// Leaf.DBM and effective hardware dirty-state management are both set.
    pub dirty_modifier: bool,
    /// PSTATE.PAN applies to this access and translation regime.
    pub pan: bool,
    /// Enhanced PAN applies and the effective EL0 execute permission is set.
    pub enhanced_pan_execute: bool,
}

impl DirectPermissions {
    pub const fn data(self) -> DataPermissions {
        let writable = (self.ap & 2 == 0 || self.dirty_modifier) && self.ap_table & 2 == 0;
        let user = self.serves_el0 && (self.ap & 1 != 0) && self.ap_table & 1 == 0;
        let pan = self.serves_el0 && self.pan && (user || self.enhanced_pan_execute);
        DataPermissions {
            privileged_read: !pan,
            privileged_write: writable && !pan,
            unprivileged_read: user,
            unprivileged_write: user && writable,
        }
    }
}

impl DataPermissions {
    pub const fn allows(self, el: ExceptionLevel, write: bool) -> bool {
        match (el, write) {
            (ExceptionLevel::El0, false) => self.unprivileged_read,
            (ExceptionLevel::El0, true) => self.unprivileged_write,
            (_, false) => self.privileged_read,
            (_, true) => self.privileged_write,
        }
    }
}

pub(crate) fn applies_to(entry: &str) -> bool {
    matches!(
        entry,
        "LDTR" | "LDTRB" | "LDTRH" | "LDTRSB" | "LDTRSH" | "LDTRSW" | "STTR" | "STTRB" | "STTRH"
    )
}

pub(crate) fn address_operand(entry: &str, insn: &ValidatedInsn) -> Option<OperandView> {
    if !applies_to(entry) || insn.operand_count() != 2 {
        return None;
    }
    let OperandView::Memory(memory) = insn.operand(1) else {
        return None;
    };
    let base = memory.base?;
    if base.bits != 64 || memory.index.is_some() || !matches!(memory.writeback, Writeback::None) {
        return None;
    }
    let sp = base == super::regmap::gpr(super::regmap::SP, 64);
    Some(OperandView::Immediate(
        DecodedImmediate::try_from_u64(u64::from(sp), 1).unwrap(),
    ))
}
