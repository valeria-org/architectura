//! Bank and PC dataflow for resolved Apple guarded transitions.
//!
//! The m1n1 bring-up exercises normal EL1/EL2 calls and guarded exception
//! returns. The pinned QEMU fork independently spells out the bank dataflow.
//! <https://github.com/AsahiLinux/m1n1/blob/1c6e5d8914628250709350418546f6bdc426f8cd/src/gxf_asm.S#L21-L94>
//! <https://github.com/AsahiLinux/m1n1/blob/1c6e5d8914628250709350418546f6bdc426f8cd/src/gxf_asm.S#L189-L216>
//! <https://github.com/jprx/qemu-sptm/blob/bad6336fb24211f8c4e8e946c259bd5b12417340/target/arm/helper.c#L9556-L9601>
//! <https://github.com/jprx/qemu-sptm/blob/bad6336fb24211f8c4e8e946c259bd5b12417340/target/arm/tcg/translate-gxf.c#L18-L48>
//! <https://github.com/AsahiLinux/m1n1/blob/1c6e5d8914628250709350418546f6bdc426f8cd/src/cpu_regs.h#L724-L728>
//! <https://github.com/AsahiLinux/docs/blob/91f1406b16b0cd0d2ff9c08d9f3cabc041b33e47/docs/hw/cpu/apple-instructions.md>
//!
//! This layer neither changes the current guest state nor installs a default
//! binding. The embedding uses its existing GXF callback to commit a plan.

use super::Operation;

const ASPSR_GUARDED: u64 = 1;
const ESR_ENTER_IMMEDIATE_MASK: u64 = 0x3f;

/// Effective exception level for a same-level guarded transition, with
/// host-mode register aliases resolved by the guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    El1,
    El2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionState {
    pub level: Level,
    pub guarded: bool,
    pub pstate: u64,
}

/// Software-visible guarded exception state used by GENTER and GEXIT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedState {
    pub spsr: u64,
    pub aspsr: u64,
    pub esr: u64,
    pub elr: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bank {
    pub entry_pc: u64,
    pub saved: SavedState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Banks {
    pub gl1: Bank,
    pub gl2: Bank,
}

impl Banks {
    fn select(self, level: Level) -> Bank {
        match level {
            Level::El1 => self.gl1,
            Level::El2 => self.gl2,
        }
    }
}

/// Decoded control-flow addresses from the existing GXF callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instruction {
    pub word: u32,
    pub pc: u64,
    pub next_pc: u64,
}

/// Active PSTATE and backend-owned SP/permission effects to publish together
/// with the guarded transition. In particular, PSTATE.SP and the SPRR
/// configuration do not select a guessed stack or permission policy here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlUpdate<P> {
    pub pstate: u64,
    pub stack_and_permissions: P,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryResolution<P> {
    pub saved_spsr: u64,
    /// ASPSR fields other than the saved guarded-mode bit.
    pub aspsr_other_bits: u64,
    /// ESR fields other than the GENTER immediate in bits 5:0.
    pub esr_other_bits: u64,
    pub active: ControlUpdate<P>,
}

/// Resolves admission and the chip-specific PSTATE, SP and SPRR behavior for
/// successful AArch64 transitions at the current exception level. Returning
/// None leaves the instruction to the embedding's existing policy.
///
/// The guest validates that the raw target from the selected bank is usable
/// without alteration and that the transition remains at the same EL. No
/// register or permission state is committed by these methods.
pub trait ResolvedPolicy {
    type StackAndPermissions;

    fn enter(
        &self,
        instruction: Instruction,
        state: ExecutionState,
        bank: Bank,
        immediate: u8,
    ) -> Option<EntryResolution<Self::StackAndPermissions>>;

    fn exit(
        &self,
        instruction: Instruction,
        state: ExecutionState,
        saved: SavedState,
        return_guarded: bool,
    ) -> Option<ControlUpdate<Self::StackAndPermissions>>;
}

/// A checked success plan. On GENTER only this GL bank's saved frame is
/// written. The embedding commits the plan, including its resolved control
/// update, through its existing guest effect-reporting path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan<P> {
    pub level: Level,
    pub target_pc: u64,
    pub guarded: bool,
    pub saved: Option<SavedState>,
    pub active: ControlUpdate<P>,
}

pub fn prepare<P: ResolvedPolicy>(
    instruction: Instruction,
    state: ExecutionState,
    banks: Banks,
    policy: &P,
) -> Option<Plan<P::StackAndPermissions>> {
    prepare_bank(instruction, state, banks.select(state.level), policy)
}

pub(crate) fn prepare_bank<P: ResolvedPolicy>(
    instruction: Instruction,
    state: ExecutionState,
    bank: Bank,
    policy: &P,
) -> Option<Plan<P::StackAndPermissions>> {
    match Operation::decode(instruction.word)? {
        Operation::Enter(immediate) if !state.guarded => {
            let resolution = policy.enter(instruction, state, bank, immediate)?;
            Some(Plan {
                level: state.level,
                target_pc: bank.entry_pc,
                guarded: true,
                saved: Some(SavedState {
                    spsr: resolution.saved_spsr,
                    aspsr: resolution.aspsr_other_bits & !ASPSR_GUARDED,
                    esr: (resolution.esr_other_bits & !ESR_ENTER_IMMEDIATE_MASK)
                        | u64::from(immediate),
                    elr: instruction.next_pc,
                }),
                active: resolution.active,
            })
        }
        Operation::Exit if state.guarded => {
            let guarded = bank.saved.aspsr & ASPSR_GUARDED != 0;
            let active = policy.exit(instruction, state, bank.saved, guarded)?;
            Some(Plan {
                level: state.level,
                target_pc: bank.saved.elr,
                guarded,
                saved: None,
                active,
            })
        }
        _ => None,
    }
}
