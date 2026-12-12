//! Apple AMX/GXF exact decoded routes. The vendor runtime selects the chip
//! generation and supplies its state/memory/exception services. In particular,
//! EXTRX/EXTRY operand bits can select EXTRH/EXTRV; the full operand is retained.
//! The semantics are `semantics/arm64/sysptr_apple.asem`; this module decodes
//! the word to its route and hosts the runtime service interface.
use crate::arm64::programs::sysptr_apple as generated;
use architectura_core::SemProgram;
pub mod afp_fmul;
pub mod afp_minmax;
pub mod afpcr;
pub mod amx;
pub mod apflg;
pub mod gxf;
pub mod prsv;
pub mod system;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generation {
    M1,
    M2,
    M3,
    M4,
    /// M5 Pro AMX value behavior. Unmeasured operations inherit the M4 model.
    M5,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Amx(u8),
    Enter(u8),
    Exit,
}
impl Operation {
    pub fn decode(word: u32) -> Option<Self> {
        if word & 0xffff_fc00 == 0x0020_1000 {
            let op = ((word >> 5) & 31) as u8;
            if op > 22 || op == 17 && word & 31 > 1 {
                return None;
            }
            return Some(Self::Amx(op));
        }
        if word & 0xffff_ffe0 == 0x0020_1420 {
            Some(Self::Enter((word & 31) as u8))
        } else if word == 0x0020_1400 {
            Some(Self::Exit)
        } else {
            None
        }
    }
    pub fn mnemonic(self, word: u32) -> &'static str {
        match self {
            Self::Enter(_) => "GENTER",
            Self::Exit => "GEXIT",
            Self::Amx(op) => match op {
                0 => "LDX",
                1 => "LDY",
                2 => "STX",
                3 => "STY",
                4 => "LDZ",
                5 => "STZ",
                6 => "LDZI",
                7 => "STZI",
                8 => "EXTRX",
                9 => "EXTRY",
                10 => "FMA64",
                11 => "FMS64",
                12 => "FMA32",
                13 => "FMS32",
                14 => "MAC16",
                15 => "FMA16",
                16 => "FMS16",
                17 => {
                    if word & 1 == 0 {
                        "SET"
                    } else {
                        "CLR"
                    }
                }
                18 => "VECINT",
                19 => "VECFP",
                20 => "MATINT",
                21 => "MATFP",
                22 => "GENLUT",
                _ => unreachable!(),
            },
        }
    }
}
/// Chip-specific kernel boundary. An implementation owns AMX X/Y/Z and enable
/// state, checks guest privilege/availability before memory, and implements the
/// complete operand-mode contract for its selected generation. GXF callbacks
/// save/restore guarded EL state and return the actual next PC, never a guessed
/// fallthrough. Faults are architectural exceptions, not binding refusal.
pub trait Runtime {
    type Error;
    fn amx(&mut self, generation: Generation, opcode: u8, operand: u64) -> Result<(), Self::Error>;
    fn enter(&mut self, immediate: u8, pc: u64, next_pc: u64) -> Result<u64, Self::Error>;
    fn exit(&mut self, pc: u64) -> Result<u64, Self::Error>;
}
/// Exact service dispatch; the identity's revision and typed shape must be
/// validated by the adapter before entering this stateful service.
pub fn execute<R: Runtime>(
    runtime: &mut R,
    generation: Generation,
    word: u32,
    operand: u64,
    pc: u64,
    next_pc: u64,
) -> Option<Result<Option<u64>, R::Error>> {
    Some(match Operation::decode(word)? {
        Operation::Amx(opcode) => runtime
            .amx(
                generation,
                opcode,
                if opcode == 17 {
                    (word & 31).into()
                } else {
                    operand
                },
            )
            .map(|()| None),
        Operation::Enter(immediate) => runtime.enter(immediate, pc, next_pc).map(Some),
        Operation::Exit => runtime.exit(pc).map(Some),
    })
}
#[cfg(feature = "arm64")]
pub fn operands(i: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let op = Operation::decode(i.word())?;
    let imm = |n, w| {
        architectura_core::OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(n, w).unwrap(),
        )
    };
    let source = if matches!(op, Operation::Amx(n) if n != 17) {
        crate::arm64::decode::convert_operand(i, 0).ok()?
    } else {
        imm(0, 64)
    };
    Some(vec![imm(i.word().into(), 32), source])
}
#[cfg(feature = "arm64")]
pub fn program_for(i: &farm64::Instruction) -> Option<&'static SemProgram> {
    generated::program_for(Operation::decode(i.word())?.mnemonic(i.word()))
}
pub fn prototype_for(n: &str) -> Option<&'static SemProgram> {
    generated::program_for(n)
}
