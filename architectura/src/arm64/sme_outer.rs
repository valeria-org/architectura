//! Predicated integer sum-of-outer-products into ZA, including mixed
//! signedness, BMOPA/BMOPS and ADDHA/ADDVA. The semantics are authored in
//! `semantics/arm64/sme_integer_outer.asem`; this module only selects the
//! generated route for a decoded instruction.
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
            (Code::SmeSmopaS, 32, 8) => "SMOPA.s",
            (Code::SmeSmopsS, 32, 8) => "SMOPS.s",
            (Code::SmeUmopaS, 32, 8) => "UMOPA.s",
            (Code::SmeUmopsS, 32, 8) => "UMOPS.s",
            (Code::SmeSumopaS, 32, 8) => "SUMOPA.s",
            (Code::SmeSumopsS, 32, 8) => "SUMOPS.s",
            (Code::SmeUsmopaS, 32, 8) => "USMOPA.s",
            (Code::SmeUsmopsS, 32, 8) => "USMOPS.s",
            (Code::SmeSmopaD, 64, 16) => "SMOPA.d",
            (Code::SmeSmopsD, 64, 16) => "SMOPS.d",
            (Code::SmeUmopaD, 64, 16) => "UMOPA.d",
            (Code::SmeUmopsD, 64, 16) => "UMOPS.d",
            (Code::SmeSumopaD, 64, 16) => "SUMOPA.d",
            (Code::SmeSumopsD, 64, 16) => "SUMOPS.d",
            (Code::SmeUsmopaD, 64, 16) => "USMOPA.d",
            (Code::SmeUsmopsD, 64, 16) => "USMOPS.d",
            (Code::SmeSmopaHs, 32, 16) => "SMOPA.hs",
            (Code::SmeSmopsHs, 32, 16) => "SMOPS.hs",
            (Code::SmeUmopaHs, 32, 16) => "UMOPA.hs",
            (Code::SmeUmopsHs, 32, 16) => "UMOPS.hs",
            (Code::SmeBmopaS, 32, 32) => "BMOPA",
            (Code::SmeBmopsS, 32, 32) => "BMOPS",
            (Code::SmeAddha, 32, 32) => "ADDHA.s",
            (Code::SmeAddva, 32, 32) => "ADDVA.s",
            (Code::SmeAddha, 64, 64) => "ADDHA.d",
            (Code::SmeAddva, 64, 64) => "ADDVA.d",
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
    crate::arm64::programs::sme_integer_outer::program_for(route(insn)?)
}
/// Mnemonic-level prototypes: the 32-bit-tile form of each mnemonic.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_integer_outer::program_for(match name {
        "SMOPA" => "SMOPA.s",
        "SMOPS" => "SMOPS.s",
        "UMOPA" => "UMOPA.s",
        "UMOPS" => "UMOPS.s",
        "SUMOPA" => "SUMOPA.s",
        "SUMOPS" => "SUMOPS.s",
        "USMOPA" => "USMOPA.s",
        "USMOPS" => "USMOPS.s",
        "ADDHA" => "ADDHA.s",
        "ADDVA" => "ADDVA.s",
        "BMOPA" => "BMOPA",
        "BMOPS" => "BMOPS",
        _ => return None,
    })
}
