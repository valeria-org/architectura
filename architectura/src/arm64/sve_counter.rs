//! Predicate-as-counter WHILE, PTRUE, PEXT and CNTP: route selection only;
//! the semantics are authored in `semantics/arm64/sve_pred_counter.asem`.
use architectura_core::SemProgram;

/// Route suffixes of one comparison: `[size][VLx2, VLx4, pair]`.
#[cfg(feature = "arm64")]
macro_rules! while_routes {
    ($($cc:literal),* $(,)?) => {[$([
        [concat!($cc, ".b.vlx2"), concat!($cc, ".b.vlx4"), concat!($cc, ".b.pair")],
        [concat!($cc, ".h.vlx2"), concat!($cc, ".h.vlx4"), concat!($cc, ".h.pair")],
        [concat!($cc, ".s.vlx2"), concat!($cc, ".s.vlx4"), concat!($cc, ".s.pair")],
        [concat!($cc, ".d.vlx2"), concat!($cc, ".d.vlx4"), concat!($cc, ".d.pair")],
    ]),*]};
}
#[cfg(feature = "arm64")]
const WHILE_ROUTES: [[[&str; 3]; 4]; 8] = while_routes!(
    "WHILELT", "WHILELE", "WHILELO", "WHILELS", "WHILEGT", "WHILEGE", "WHILEHI", "WHILEHS",
);
#[cfg(feature = "arm64")]
const PTRUE_ROUTES: [&str; 4] = ["PTRUE.b", "PTRUE.h", "PTRUE.s", "PTRUE.d"];
const PEXT_ROUTES: [&str; 4] = ["PEXT.0", "PEXT.1", "PEXT.2", "PEXT.3"];
#[cfg(feature = "arm64")]
const PEXT_PAIR_ROUTES: [&str; 2] = ["PEXT.pair.0", "PEXT.pair.1"];
#[cfg(feature = "arm64")]
const CNTP_ROUTES: [[&str; 2]; 4] = [
    ["CNTP.b.vlx2", "CNTP.b.vlx4"],
    ["CNTP.h.vlx2", "CNTP.h.vlx4"],
    ["CNTP.s.vlx2", "CNTP.s.vlx4"],
    ["CNTP.d.vlx2", "CNTP.d.vlx4"],
];

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::{Code, Operand};
    let size = ((insn.word() >> 22) & 3) as usize;
    let vl_mul = |operand| match insn.op(operand) {
        Operand::VlMul(2) => Some(0),
        Operand::VlMul(4) => Some(1),
        _ => None,
    };
    Some(match insn.code() {
        Code::SveWhilePn | Code::SveWhilePair => {
            let cc = match insn.mnemonic().name().strip_prefix("while")? {
                "lt" => 0,
                "le" => 1,
                "lo" => 2,
                "ls" => 3,
                "gt" => 4,
                "ge" => 5,
                "hi" => 6,
                "hs" => 7,
                _ => return None,
            };
            let mode = if insn.code() == Code::SveWhilePair {
                2
            } else {
                vl_mul(3)?
            };
            WHILE_ROUTES[cc][size][mode]
        }
        Code::SvePtruePn => PTRUE_ROUTES[size],
        Code::SvePextSingle | Code::SvePextPair => {
            let Operand::PredCounter {
                index: Some(index), ..
            } = insn.op(1)
            else {
                return None;
            };
            if insn.code() == Code::SvePextPair {
                PEXT_PAIR_ROUTES.get(usize::from(index))?
            } else {
                PEXT_ROUTES.get(usize::from(index))?
            }
        }
        Code::SveCntpCount => CNTP_ROUTES[size][vl_mul(2)?],
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    route(insn).map(|_| 8 << ((insn.word() >> 22) & 3))
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_pred_counter::program_for(route(insn)?)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    if name != "PEXT" {
        return None;
    }
    crate::arm64::programs::sve_pred_counter::program_for(PEXT_ROUTES[0])
}
