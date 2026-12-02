//! FEAT_S1POE2/TEV transitions from the 2026.06 Future Architecture XML.
//! Validation, index commit, GPR commit and balanced-change/barrier events
//! remain separate so an exception never commits the result register. The
//! instruction programs are generated from `semantics/arm64/tindex_transition.asem`;
//! this module keeps form routing, operand plumbing and the guest-side state.
use architectura_core::SemProgram;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TransitionKind {
    Forward,
    Backward,
    Enter,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub kind: TransitionKind,
    pub previous: u8,
    pub target: u8,
    pub not_balanced: bool,
    pub speculation_barrier: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionFault {
    Undefined,
    Illegal {
        target: u8,
        tct: u8,
        target_out_of_range: bool,
        fine_grained_trap: bool,
    },
    MissingTransitionTable,
}
/// Effective per-EL policy. Transition table lookups are supplied from the
/// guest's actual TTTF/TTTB/TTTE memory, including their access faults.
#[derive(Clone, Debug)]
pub struct TIndexState {
    pub current_el: u8,
    pub poe2_implemented: bool,
    pub poe2_enabled: bool,
    pub tev_implemented: bool,
    pub unique_vectors_enabled: bool,
    pub fine_grained_change_trap: bool,
    pub implemented_indices: [bool; 128],
    pub index: u8,
    pub saved_index: u8,
}
impl TIndexState {
    pub fn prepare<E>(
        &self,
        word: u32,
        source: u64,
        mut table: impl FnMut(TransitionKind, u8, u8) -> Result<(bool, bool), E>,
    ) -> Result<Transition, PrepareError<E>> {
        if self.current_el > 3 || self.index > 127 || self.saved_index > 127 {
            return Err(PrepareError::Architecture(TransitionFault::Undefined));
        }
        let enter = word & 0xfffd_f01f == 0xd4e0_0000;
        if !enter && word & 0xfff9_fc00 != 0xd580_0000 && word & 0xfff9_f000 != 0xd590_0000 {
            return Err(PrepareError::Architecture(TransitionFault::Undefined));
        }
        let register = !enter && word & (1 << 20) == 0;
        let kind = if enter {
            TransitionKind::Enter
        } else if word & (1 << 18) != 0 {
            TransitionKind::Backward
        } else {
            TransitionKind::Forward
        };
        let target = if register {
            source as u8 & 127
        } else {
            (word >> 5) as u8 & 127
        };
        let tct = match kind {
            TransitionKind::Forward => 0,
            TransitionKind::Backward => 1,
            TransitionKind::Enter => 2,
        } | if register { 4 } else { 0 };
        let illegal = |out, fgdt| {
            PrepareError::Architecture(TransitionFault::Illegal {
                target,
                tct,
                target_out_of_range: out,
                fine_grained_trap: fgdt,
            })
        };
        if (enter
            && (!self.tev_implemented || self.current_el == 0 || !self.unique_vectors_enabled))
            || (!enter && (!self.poe2_implemented || !self.poe2_enabled))
        {
            return Err(PrepareError::Architecture(TransitionFault::Undefined));
        }
        if !enter && self.fine_grained_change_trap {
            return Err(illegal(false, true));
        }
        // Register bits[63:32] are ignored; bits[31:7] must be zero.
        if register && source & 0xffff_ff80 != 0 || !self.implemented_indices[target as usize] {
            return Err(illegal(true, false));
        }
        let (permitted, speculation_barrier) =
            table(kind, self.index, target).map_err(PrepareError::Table)?;
        if !permitted {
            return Err(illegal(false, false));
        }
        Ok(Transition {
            kind,
            previous: self.index,
            target,
            not_balanced: word & (1 << 17) != 0,
            speculation_barrier,
        })
    }
    /// Commit only a successfully prepared transition against the same state.
    /// The caller then commits Xt, emits balanced-change/barrier events and,
    /// for TENTER, delivers Exception_TENTER with preferred return PC+4.
    pub fn commit(&mut self, transition: Transition) -> Result<(), TransitionFault> {
        if self.index != transition.previous {
            return Err(TransitionFault::MissingTransitionTable);
        }
        if transition.kind == TransitionKind::Enter {
            self.saved_index = self.index;
        }
        self.index = transition.target;
        Ok(())
    }
}
#[derive(Debug, PartialEq, Eq)]
pub enum PrepareError<E> {
    Architecture(TransitionFault),
    Table(E),
}

#[cfg(feature = "arm64")]
fn form(i: &farm64::Instruction) -> Option<bool> {
    use farm64::Code;
    match i.code() {
        Code::TchangefReg | Code::TchangefImm | Code::TchangebReg | Code::TchangebImm => {
            Some(false)
        }
        Code::Tenter => Some(true),
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(i: &farm64::Instruction) -> Option<&'static SemProgram> {
    program(form(i)?)
}
pub fn prototype_for(n: &str) -> Option<&'static SemProgram> {
    match n {
        "TCHANGEF" | "TCHANGEB" => program(false),
        "TENTER" => program(true),
        _ => None,
    }
}
/// Route a decoded transition form to its generated program.
fn program(enter: bool) -> Option<&'static SemProgram> {
    crate::arm64::programs::tindex_transition::program_for(if enter { "TENTER" } else { "TCHANGE" })
}
#[cfg(feature = "arm64")]
pub fn operands(i: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let enter = form(i)?;
    let immediate = |n, bits| {
        architectura_core::OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(n, bits)
                .expect("bounded transition operand"),
        )
    };
    let dst = if enter {
        architectura_core::OperandView::Register(crate::arm64::regmap::gpr(
            crate::arm64::regmap::XZR,
            64,
        ))
    } else {
        crate::arm64::decode::convert_operand(i, 0).ok()?
    };
    let source = if !enter && i.word() & (1 << 20) == 0 {
        crate::arm64::decode::convert_operand(i, 1).ok()?
    } else {
        immediate(0, 64)
    };
    Some(vec![immediate(i.word().into(), 32), source, dst])
}
