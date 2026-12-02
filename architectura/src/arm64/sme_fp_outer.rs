//! Predicated floating-point, BF16 and FP8 sum-of-outer-products into a ZA
//! tile. The semantics are authored in `semantics/arm64/sme_fp_outer.asem`;
//! this module only selects the generated route for a decoded instruction.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::{Code, Operand};
    let Operand::Reg {
        arr: Some(dest), ..
    } = insn.op(0)
    else {
        return None;
    };
    let Operand::Reg {
        arr: Some(source), ..
    } = insn.op(3)
    else {
        return None;
    };
    Some(
        match (insn.code(), dest.element_bits(), source.element_bits()) {
            (Code::SmeFmopaS, 32, 32) => "FMOPA.s",
            (Code::SmeFmopsS, 32, 32) => "FMOPS.s",
            (Code::SmeFmopaD, 64, 64) => "FMOPA.d",
            (Code::SmeFmopsD, 64, 64) => "FMOPS.d",
            (Code::SmeFmopaHh, 16, 16) => "FMOPA.hh",
            (Code::SmeFmopsHh, 16, 16) => "FMOPS.hh",
            (Code::SmeFmopaH, 32, 16) => "FMOPA.hs",
            (Code::SmeFmopsH, 32, 16) => "FMOPS.hs",
            (Code::SmeBfmopa, 32, 16) => "BFMOPA.s",
            (Code::SmeBfmops, 32, 16) => "BFMOPS.s",
            (Code::SmeBfmopaH, 16, 16) => "BFMOPA.hh",
            (Code::SmeBfmopsH, 16, 16) => "BFMOPS.hh",
            (Code::SmeFmopaB, 32, 8) => "FMOPA.bs",
            (Code::SmeFmopaBh, 16, 8) => "FMOPA.bh",
            _ => return None,
        },
    )
}
#[cfg(feature = "arm64")]
pub fn tile_operand(insn: &farm64::Instruction) -> Option<u8> {
    route(insn)?;
    match insn.op(0) {
        farm64::Operand::Reg { reg, .. } => Some(reg.number()),
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    route(insn)?;
    match insn.op(0) {
        farm64::Operand::Reg {
            arr: Some(dest), ..
        } => Some(dest.element_bits()),
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_fp_outer::program_for(route(insn)?)
}
/// Mnemonic-level prototypes: the single-precision tile form.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_fp_outer::program_for(match name {
        "FMOPA" => "FMOPA.s",
        "FMOPS" => "FMOPS.s",
        "BFMOPA" => "BFMOPA.s",
        "BFMOPS" => "BFMOPS.s",
        _ => return None,
    })
}
