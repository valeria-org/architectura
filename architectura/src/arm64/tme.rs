//! A64 transaction instruction decoding and access control.
//!
//! See the Arm TME supplement, DDI0617 A.a, sections B1.3 and B3.1, and
//! the TME instruction pseudocode in the March 2025 A64 ISA.
//! <https://documentation-service.arm.com/static/62ff4dcbc3b04f2bd53e21d5>
//! <https://documentation-service.arm.com/static/67e40f3398aa3c3b6eea6a85#page=1051>

use core::num::NonZeroU8;

use super::unprivileged::ExceptionLevel;

pub const TRIVIAL_STATUS: u64 = 1 << 24;
pub const NEST_STATUS: u64 = 1 << 21;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instruction {
    Start { destination: u8 },
    Cancel { immediate: u16 },
    Test { destination: u8 },
    Commit,
}

impl Instruction {
    pub const fn from_word(word: u32) -> Option<Self> {
        let destination = (word & 31) as u8;
        match word {
            0xd503_307f => Some(Self::Commit),
            _ if word & 0xffff_ffe0 == 0xd523_3060 => Some(Self::Start { destination }),
            _ if word & 0xffff_ffe0 == 0xd523_3160 => Some(Self::Test { destination }),
            _ if word & 0xffe0_001f == 0xd460_0000 => Some(Self::Cancel {
                immediate: (word >> 5) as u16,
            }),
            _ => None,
        }
    }

    /// DDI0617 B1.3.1. The immediate supplies RTRY and REASON, and
    /// transaction cancellation additionally sets CNCL.
    pub const fn cancellation_status(immediate: u16) -> u64 {
        (1 << 16) | immediate as u64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct El2Controls {
    /// HCR_EL2.TME. Supply these controls only if EL2 is enabled in the
    /// current security state.
    pub tme: bool,
    /// HCR_EL2.TGE.
    pub tge: bool,
}

/// Selected SCTLR_ELx.TME{0} and SCTLR_ELx.TMT{0} values.
/// At EL0, use the registers belonging to the EL1 or EL2 translation regime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StartControl {
    #[default]
    Trap,
    ForceTrivial,
    TrackTransaction,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessControls {
    pub implemented: bool,
    pub current_el: ExceptionLevel,
    /// SCR_EL3.TME when EL3 exists.
    pub scr_el3_tme: Option<bool>,
    pub el2: Option<El2Controls>,
    pub start: StartControl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Undefined,
    Trap { target: ExceptionLevel, esr: u32 },
    ForceTrivial,
    Execute,
}

impl AccessControls {
    pub fn resolve(self, instruction: Instruction) -> Access {
        use ExceptionLevel::{El0, El1, El2, El3};

        if !self.implemented
            || (self.current_el != El3 && self.scr_el3_tme == Some(false))
            || (matches!(self.current_el, El0 | El1) && self.el2.is_some_and(|el2| !el2.tme))
        {
            return Access::Undefined;
        }

        let Instruction::Start { destination } = instruction else {
            return Access::Execute;
        };
        match self.start {
            StartControl::Trap => Access::Trap {
                target: match self.current_el {
                    El2 | El3 => self.current_el,
                    El0 | El1 if self.el2.is_some_and(|el2| el2.tge) => El2,
                    El0 | El1 => El1,
                },
                // TransactionStartTrap and DDI0617 B3.1.5.
                esr: (0x1b << 26) | (1 << 25) | (u32::from(destination & 31) << 5),
            },
            StartControl::ForceTrivial => Access::ForceTrivial,
            StartControl::TrackTransaction => Access::Execute,
        }
    }
}

/// Destination and continuation saved by the outer TSTART. The destination
/// number 31 designates XZR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Continuation {
    pub pc: u64,
    pub destination: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveTransaction {
    depth: NonZeroU8,
    outer: Continuation,
}

/// Transaction metadata for a guest that implements the architectural
/// checkpoint and buffered memory. The default is Non-transactional state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransactionState {
    active: Option<ActiveTransaction>,
}

/// Required effects after successful instruction admission. Adopt the next
/// state only after the guest carries out the corresponding checkpoint or
/// memory effects. See DDI0617 sections B1.2, B1.3.2 and B1.9.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Continue,
    Undefined,
    ReadDepth {
        destination: u8,
        depth: u8,
    },
    /// Clear the local reservation, capture the register checkpoint and start
    /// tracking transactional reads and writes before writing zero to Xd.
    StartOuter {
        outer: Continuation,
        next: TransactionState,
    },
    /// Write zero to Xd with the same outer checkpoint and tracking state.
    StartNested {
        destination: u8,
        next: TransactionState,
    },
    /// Atomically publish all transactional writes, clear the local
    /// reservation, and exit Transactional state.
    CommitOuter,
    CommitNested {
        next: TransactionState,
    },
    /// Discard transactional writes, restore the outer checkpoint, clear the
    /// local reservation, update its status destination, and resume at its PC
    /// in Non-transactional state. The guest owns optional BRBE effects.
    Abort {
        outer: Continuation,
        status: u64,
    },
}

impl TransactionState {
    pub fn depth(self) -> u8 {
        self.active.map_or(0, |active| active.depth.get())
    }

    /// The outer continuation while transactional state is active.
    #[cfg(feature = "arm64-guest")]
    pub(crate) fn continuation(self) -> Option<Continuation> {
        self.active.map(|active| active.outer)
    }

    /// Plan an admitted instruction after the guest has decided any
    /// instruction-boundary failures, including debug and streaming mode
    /// restrictions on TSTART. Traps and forced-trivial failures are returned
    /// by `AccessControls::resolve` and do not enter this planner.
    pub fn operation(self, instruction: Instruction, next_pc: u64) -> Operation {
        match instruction {
            Instruction::Start { destination } => match self.active {
                None => {
                    let outer = Continuation {
                        pc: next_pc,
                        destination,
                    };
                    Operation::StartOuter {
                        outer,
                        next: Self {
                            active: Some(ActiveTransaction {
                                depth: NonZeroU8::MIN,
                                outer,
                            }),
                        },
                    }
                }
                Some(active) => match active.depth.checked_add(1) {
                    Some(depth) => Operation::StartNested {
                        destination,
                        next: Self {
                            active: Some(ActiveTransaction { depth, ..active }),
                        },
                    },
                    None => Operation::Abort {
                        outer: active.outer,
                        status: NEST_STATUS,
                    },
                },
            },
            Instruction::Cancel { immediate } => {
                self.active
                    .map_or(Operation::Continue, |active| Operation::Abort {
                        outer: active.outer,
                        status: Instruction::cancellation_status(immediate),
                    })
            }
            Instruction::Test { destination } => Operation::ReadDepth {
                destination,
                depth: self.depth(),
            },
            Instruction::Commit => match self.active {
                None => Operation::Undefined,
                Some(active) => match NonZeroU8::new(active.depth.get() - 1) {
                    None => Operation::CommitOuter,
                    Some(depth) => Operation::CommitNested {
                        next: Self {
                            active: Some(ActiveTransaction { depth, ..active }),
                        },
                    },
                },
            },
        }
    }
}
