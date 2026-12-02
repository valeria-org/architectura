//! Declarative register-file description. Replaces the hand-written `regmap.rs`
//! match tables in the per-architecture crates.
//!
//! [`RegisterId`] is the neutral register identity that flows through the emitter.
//! It is a sliced-physical-register model (a `(cid, arch, offset, role)` tuple)
//! that provides canonical bank-local register identities and serves as an
//! opaque, hashable key for downstream IR register files. Width is carried
//! alongside in [`RegisterDesc`], so the emitter always knows the access width.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Neutral register identity: a named slot (`cid`) in a bank (`arch`), optionally
/// a sub-register slice starting at `offset`. Deliberately structural rather than
/// a bare integer so each adapter can reconstruct its own register reference
/// (an LLVM alloca keyed by the whole tuple, a concrete state slot, …).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RegisterId {
    /// Bank-local combined register id: GPR 0..15, flags 1..7, VEC 0x100+…
    pub cid: u32,
    /// Bank / architecture discriminator (keeps colliding cids distinct).
    pub arch: u8,
    /// Sub-register bit offset (x86 `AH` = 8; everything else 0).
    pub offset: u16,
    pub role: RegisterRole,
}

impl RegisterId {
    /// A physical register slot.
    pub const fn physical(cid: u32, arch: u8) -> Self {
        RegisterId {
            cid,
            arch,
            offset: 0,
            role: RegisterRole::Physical,
        }
    }
    /// A one-bit flag register.
    pub const fn flag(cid: u32, arch: u8) -> Self {
        RegisterId {
            cid,
            arch,
            offset: 0,
            role: RegisterRole::Flag,
        }
    }
    /// A system/control register.
    pub const fn system(cid: u32, arch: u8) -> Self {
        RegisterId {
            cid,
            arch,
            offset: 0,
            role: RegisterRole::System,
        }
    }
    /// Same slot, sliced at a sub-register bit offset.
    pub const fn at_offset(self, offset: u16) -> Self {
        RegisterId { offset, ..self }
    }
}

/// A concrete register reference: an identity plus the width being accessed.
/// This is what an [`OperandView::Register`](crate::operand::OperandView) carries
/// and what the emitter's [`reg`](crate::emitter::IrEmitter::reg) /
/// [`write_reg`](crate::emitter::IrEmitter::write_reg) receive.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RegisterDesc {
    pub id: RegisterId,
    /// Access width in bits (`AL`=8, `EAX`=32, `RAX`=64 share a `cid` but differ here).
    pub bits: u16,
}

/// A contiguous architectural register bank selected by a runtime unsigned
/// index, such as x87 `ST(i)` or a windowed-register file.
///
/// The semantic-program verifier proves `index < count` before emitter mutation.
/// `base`, `count`, and `element_bits` retain the bank's alias identity while
/// `index_bits` retains the exact selector type through recording and replay.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct IndexedRegisterBank {
    base: RegisterId,
    count: u16,
    index_bits: u16,
    element_bits: u16,
}

/// Invalid structural description of an indexed architectural register bank.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum IndexedRegisterBankError {
    Empty,
    ZeroIndexWidth,
    ZeroElementWidth,
    IndexCannotRepresentBank { count: u16, index_bits: u16 },
    RegisterIdentityOverflow,
}

impl core::fmt::Display for IndexedRegisterBankError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for IndexedRegisterBankError {}

impl IndexedRegisterBank {
    /// Construct a checked contiguous bank descriptor.
    pub fn new(
        base: RegisterId,
        count: u16,
        index_bits: u16,
        element_bits: u16,
    ) -> Result<Self, IndexedRegisterBankError> {
        let bank = Self {
            base,
            count,
            index_bits,
            element_bits,
        };
        bank.validate()?;
        Ok(bank)
    }

    /// Revalidate a descriptor admitted from an owned wire representation.
    pub fn validate(self) -> Result<(), IndexedRegisterBankError> {
        if self.count == 0 {
            return Err(IndexedRegisterBankError::Empty);
        }
        if self.index_bits == 0 {
            return Err(IndexedRegisterBankError::ZeroIndexWidth);
        }
        if self.element_bits == 0 {
            return Err(IndexedRegisterBankError::ZeroElementWidth);
        }
        let representable =
            self.index_bits >= 16 || u32::from(self.count) <= (1_u32 << u32::from(self.index_bits));
        if !representable {
            return Err(IndexedRegisterBankError::IndexCannotRepresentBank {
                count: self.count,
                index_bits: self.index_bits,
            });
        }
        if self
            .base
            .cid
            .checked_add(u32::from(self.count - 1))
            .is_none()
        {
            return Err(IndexedRegisterBankError::RegisterIdentityOverflow);
        }
        Ok(())
    }

    /// First physical register identity in the contiguous bank.
    pub const fn base(self) -> RegisterId {
        self.base
    }

    /// Number of addressable members in the bank.
    pub const fn count(self) -> u16 {
        self.count
    }

    /// Exact width of the runtime unsigned selector.
    pub const fn index_bits(self) -> u16 {
        self.index_bits
    }

    /// Access width of every bank member.
    pub const fn element_bits(self) -> u16 {
        self.element_bits
    }

    /// The physical register selected by one already-checked constant index.
    pub fn register(self, index: u16) -> Option<RegisterDesc> {
        (index < self.count).then(|| {
            RegisterDesc::new(
                RegisterId {
                    cid: self.base.cid + u32::from(index),
                    ..self.base
                },
                self.element_bits,
            )
        })
    }
}

impl RegisterDesc {
    pub const fn new(id: RegisterId, bits: u16) -> Self {
        RegisterDesc { id, bits }
    }
    /// A physical register of the given width.
    pub const fn physical(cid: u32, arch: u8, bits: u16) -> Self {
        RegisterDesc::new(RegisterId::physical(cid, arch), bits)
    }
    /// A one-bit flag register.
    pub const fn flag(cid: u32, arch: u8) -> Self {
        RegisterDesc::new(RegisterId::flag(cid, arch), 1)
    }
    /// The same identity at a different access width.
    pub const fn resize(self, bits: u16) -> Self {
        RegisterDesc { bits, ..self }
    }
}

/// The full register file for an architecture.
#[derive(Clone, Copy, Debug)]
pub struct RegisterFile {
    pub banks: &'static [RegisterBank],
    /// ARM64's `XZR`/`WZR`: reads as 0, writes discarded. `None` for x86.
    pub zero_register: Option<RegisterId>,
    /// ARM64's `X30`. `None` for x86 (return address lives on the stack).
    pub link_register: Option<RegisterDesc>,
    /// The stack pointer (shared conceptual `REG_SP`).
    pub stack_pointer: RegisterDesc,
    /// Destination write-back rules (x86's 32→64 zero-extend, SIMD zeroing).
    pub write_rules: WriteRules,
}

impl RegisterFile {
    /// The bank that holds `id`: the one with `id`'s role whose `cid` range
    /// contains it. `None` for a register outside every bank, such as a
    /// sentinel (ARM64's `XZR`) or a slot a decoder synthesizes.
    pub fn bank_of(&self, id: RegisterId) -> Option<&'static RegisterBank> {
        self.banks.iter().find(|bank| {
            bank.role == id.role
                && id.cid >= bank.base_cid
                && id.cid - bank.base_cid < u32::from(bank.count)
        })
    }
}

/// One bank of same-kind registers.
#[derive(Clone, Copy, Debug)]
pub struct RegisterBank {
    pub name: &'static str,
    /// First `cid` in this bank; register `n` has `cid = base_cid + n`.
    pub base_cid: u32,
    pub count: u16,
    /// Access widths this bank supports, e.g. `[8, 16, 32, 64]` for x86 GPRs.
    pub widths: &'static [u16],
    /// Sub-register aliasing (AL/AH/AX/EAX/RAX).
    pub sub_register_map: SubRegMap,
    pub role: RegisterRole,
    /// Mode-banked registers (ARM32 FIQ/IRQ/SVC banks). `None` for x86/ARM64.
    pub banked_by: Option<PrivilegeClass>,
}

/// What a bank of registers *is*.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RegisterRole {
    /// General physical register (GPR, vector).
    Physical,
    /// A flag / condition bit.
    Flag,
    /// System / control register (CRx, MSR, ARM64 sysreg).
    System,
    /// Program counter, when architecturally a named register (ARM32 R15).
    ProgramCounter,
}

/// Sub-register aliasing description for a bank.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum SubRegMap {
    /// No aliasing — each id is independent.
    None,
    /// x86-style nesting: AL/AH/AX/EAX all alias into the 64-bit parent (RAX).
    X86Nested,
    /// ARM-style: the 32-bit view (`Wn`) is the low half of the 64-bit view
    /// (`Xn`); writing `Wn` zeroes the upper half.
    ArmLowHalf,
    /// Same-CID vector widths are low slices of the widest architectural parent.
    /// The per-instruction [`RegisterWritePolicy`] determines merge vs zero-upper.
    VectorNested,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum RegisterWritePolicy {
    #[default]
    Default,
    Merge,
    ZeroUpper,
}

/// Destination write-back rules applied by the shared `write_dst` helper.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct WriteRules {
    /// A GPR write narrower than this many bits zero-extends up to it.
    /// x86 & ARM64: `Some(64)` (a 32-bit write clears the upper 32).
    pub gpr_zero_extend_to: Option<u16>,
    /// A narrow SIMD write zero-extends to this width. AVX / ARM64 NEON:
    /// `Some(128)`; legacy SSE merges, so `None`.
    pub vec_zero_extend_to: Option<u16>,
}

impl WriteRules {
    /// No special widening on write (MIPS, RISC-V).
    pub const NONE: WriteRules = WriteRules {
        gpr_zero_extend_to: None,
        vec_zero_extend_to: None,
    };
    /// x86-64 / AArch64: 32-bit GPR writes zero-extend to 64.
    pub const ZEXT64: WriteRules = WriteRules {
        gpr_zero_extend_to: Some(64),
        vec_zero_extend_to: None,
    };
}

/// Privilege class that a register bank can be banked by (ARM32 modes).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum PrivilegeClass {
    User,
    Fiq,
    Irq,
    Supervisor,
    Abort,
    Undefined,
    Monitor,
    Hyp,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_bank_constructor_enforces_bounds_identity_and_widths() {
        let base = RegisterId::physical(100, 3);
        let bank = IndexedRegisterBank::new(base, 8, 3, 80).unwrap();
        assert_eq!(bank.register(0).unwrap(), RegisterDesc::new(base, 80));
        assert_eq!(bank.register(7).unwrap().id.cid, 107);
        assert_eq!(bank.register(8), None);
        assert_eq!(
            IndexedRegisterBank::new(base, 0, 3, 80),
            Err(IndexedRegisterBankError::Empty)
        );
        assert_eq!(
            IndexedRegisterBank::new(base, 9, 3, 80),
            Err(IndexedRegisterBankError::IndexCannotRepresentBank {
                count: 9,
                index_bits: 3,
            })
        );
        assert_eq!(
            IndexedRegisterBank::new(RegisterId::physical(u32::MAX, 3), 2, 1, 80),
            Err(IndexedRegisterBankError::RegisterIdentityOverflow)
        );
        assert_eq!(
            IndexedRegisterBank::new(base, 8, 0, 80),
            Err(IndexedRegisterBankError::ZeroIndexWidth)
        );
        assert_eq!(
            IndexedRegisterBank::new(base, 8, 3, 0),
            Err(IndexedRegisterBankError::ZeroElementWidth)
        );
    }
}
