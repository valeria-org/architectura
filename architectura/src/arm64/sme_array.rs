//! SME2 ZA-array-vector groups: route selection for the generated
//! `semantics/arm64/sme_array.asem` programs (integer/FP add and subtract,
//! the integer, FP16, BF16 and FP8 dot products and MOVA/MOVAZ between ZA
//! array vectors and Z groups). The route is fixed by the Code and, for MOVA,
//! the vector-group count; offsets and element indices are read by the
//! programs from the instruction word.
use architectura_core::SemProgram;

/// The ZA array-vector operand: its element width and vector-group count.
#[cfg(feature = "arm64")]
fn array_operand(insn: &farm64::Instruction) -> Option<(u16, u8)> {
    use farm64::{Operand, SliceIndicator};
    (0..2).find_map(|op| match insn.op(op) {
        Operand::SmeZaSlice {
            arr: Some(arr),
            vg,
            slice: SliceIndicator::None,
            ..
        } => Some((arr.element_bits(), vg)),
        _ => None,
    })
}
#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::Code;
    let (_, vg) = array_operand(insn)?;
    Some(match insn.code() {
        Code::SmeAddDDV2Gg => "ADD.d.x2.multi",
        Code::SmeAddDDV2Go => "ADD.d.x2.array",
        Code::SmeAddDDV2Gs => "ADD.d.x2.single",
        Code::SmeAddDDV4Gg => "ADD.d.x4.multi",
        Code::SmeAddDDV4Go => "ADD.d.x4.array",
        Code::SmeAddDDV4Gs => "ADD.d.x4.single",
        Code::SmeAddSSV2Gg => "ADD.s.x2.multi",
        Code::SmeAddSSV2Go => "ADD.s.x2.array",
        Code::SmeAddSSV2Gs => "ADD.s.x2.single",
        Code::SmeAddSSV4Gg => "ADD.s.x4.multi",
        Code::SmeAddSSV4Go => "ADD.s.x4.array",
        Code::SmeAddSSV4Gs => "ADD.s.x4.single",
        Code::SmeBfaddV2Go => "BFADD.h.x2.array",
        Code::SmeBfaddV4Go => "BFADD.h.x4.array",
        Code::SmeBfdotSHV2Gg => "BFDOT.s.h.x2.multi",
        Code::SmeBfdotSHV2Gi => "BFDOT.s.h.x2.indexed",
        Code::SmeBfdotSHV2Gs => "BFDOT.s.h.x2.single",
        Code::SmeBfdotSHV4Gg => "BFDOT.s.h.x4.multi",
        Code::SmeBfdotSHV4Gi => "BFDOT.s.h.x4.indexed",
        Code::SmeBfdotSHV4Gs => "BFDOT.s.h.x4.single",
        Code::SmeBfsubV2Go => "BFSUB.h.x2.array",
        Code::SmeBfsubV4Go => "BFSUB.h.x4.array",
        Code::SmeBfvdotSHV2Gi => "BFVDOT.s.h.x2.indexed",
        Code::SmeFaddDDV2Go => "FADD.d.x2.array",
        Code::SmeFaddDDV4Go => "FADD.d.x4.array",
        Code::SmeFaddHHV2Go => "FADD.h.x2.array",
        Code::SmeFaddHHV4Go => "FADD.h.x4.array",
        Code::SmeFaddSSV2Go => "FADD.s.x2.array",
        Code::SmeFaddSSV4Go => "FADD.s.x4.array",
        Code::SmeFdotHBV2Gg => "FDOT.h.b.x2.multi",
        Code::SmeFdotHBV2Gi => "FDOT.h.b.x2.indexed",
        Code::SmeFdotHBV2Gs => "FDOT.h.b.x2.single",
        Code::SmeFdotHBV4Gg => "FDOT.h.b.x4.multi",
        Code::SmeFdotHBV4Gi => "FDOT.h.b.x4.indexed",
        Code::SmeFdotHBV4Gs => "FDOT.h.b.x4.single",
        Code::SmeFdotSBV2Gg => "FDOT.s.b.x2.multi",
        Code::SmeFdotSBV2Gi => "FDOT.s.b.x2.indexed",
        Code::SmeFdotSBV2Gs => "FDOT.s.b.x2.single",
        Code::SmeFdotSBV4Gg => "FDOT.s.b.x4.multi",
        Code::SmeFdotSBV4Gi => "FDOT.s.b.x4.indexed",
        Code::SmeFdotSBV4Gs => "FDOT.s.b.x4.single",
        Code::SmeFdotSHV2Gg => "FDOT.s.h.x2.multi",
        Code::SmeFdotSHV2Gi => "FDOT.s.h.x2.indexed",
        Code::SmeFdotSHV2Gs => "FDOT.s.h.x2.single",
        Code::SmeFdotSHV4Gg => "FDOT.s.h.x4.multi",
        Code::SmeFdotSHV4Gi => "FDOT.s.h.x4.indexed",
        Code::SmeFdotSHV4Gs => "FDOT.s.h.x4.single",
        Code::SmeFsubDDV2Go => "FSUB.d.x2.array",
        Code::SmeFsubDDV4Go => "FSUB.d.x4.array",
        Code::SmeFsubHHV2Go => "FSUB.h.x2.array",
        Code::SmeFsubHHV4Go => "FSUB.h.x4.array",
        Code::SmeFsubSSV2Go => "FSUB.s.x2.array",
        Code::SmeFsubSSV4Go => "FSUB.s.x4.array",
        Code::SmeFvdotHBV2Gi => "FVDOT.h.b.x2.indexed",
        Code::SmeFvdotSHV2Gi => "FVDOT.s.h.x2.indexed",
        Code::SmeFvdotbSBV4GiB => "FVDOTB.s.b.x4.indexed",
        Code::SmeFvdottSBV4GiB => "FVDOTT.s.b.x4.indexed",
        Code::SmeSdotDHV2Gg => "SDOT.d.h.x2.multi",
        Code::SmeSdotDHV2Gi => "SDOT.d.h.x2.indexed",
        Code::SmeSdotDHV2Gs => "SDOT.d.h.x2.single",
        Code::SmeSdotDHV4Gg => "SDOT.d.h.x4.multi",
        Code::SmeSdotDHV4Gi => "SDOT.d.h.x4.indexed",
        Code::SmeSdotDHV4Gs => "SDOT.d.h.x4.single",
        Code::SmeSdotSBV2Gg => "SDOT.s.b.x2.multi",
        Code::SmeSdotSBV2Gi => "SDOT.s.b.x2.indexed",
        Code::SmeSdotSBV2Gs => "SDOT.s.b.x2.single",
        Code::SmeSdotSBV4Gg => "SDOT.s.b.x4.multi",
        Code::SmeSdotSBV4Gi => "SDOT.s.b.x4.indexed",
        Code::SmeSdotSBV4Gs => "SDOT.s.b.x4.single",
        Code::SmeSdotSHV2Gg => "SDOT.s.h.x2.multi",
        Code::SmeSdotSHV2Gi => "SDOT.s.h.x2.indexed",
        Code::SmeSdotSHV2Gs => "SDOT.s.h.x2.single",
        Code::SmeSdotSHV4Gg => "SDOT.s.h.x4.multi",
        Code::SmeSdotSHV4Gi => "SDOT.s.h.x4.indexed",
        Code::SmeSdotSHV4Gs => "SDOT.s.h.x4.single",
        Code::SmeSubDDV2Gg => "SUB.d.x2.multi",
        Code::SmeSubDDV2Go => "SUB.d.x2.array",
        Code::SmeSubDDV2Gs => "SUB.d.x2.single",
        Code::SmeSubDDV4Gg => "SUB.d.x4.multi",
        Code::SmeSubDDV4Go => "SUB.d.x4.array",
        Code::SmeSubDDV4Gs => "SUB.d.x4.single",
        Code::SmeSubSSV2Gg => "SUB.s.x2.multi",
        Code::SmeSubSSV2Go => "SUB.s.x2.array",
        Code::SmeSubSSV2Gs => "SUB.s.x2.single",
        Code::SmeSubSSV4Gg => "SUB.s.x4.multi",
        Code::SmeSubSSV4Go => "SUB.s.x4.array",
        Code::SmeSubSSV4Gs => "SUB.s.x4.single",
        Code::SmeSudotSBV2Gi => "SUDOT.s.b.x2.indexed",
        Code::SmeSudotSBV2Gs => "SUDOT.s.b.x2.single",
        Code::SmeSudotSBV4Gi => "SUDOT.s.b.x4.indexed",
        Code::SmeSudotSBV4Gs => "SUDOT.s.b.x4.single",
        Code::SmeSuvdotSBV4Gi => "SUVDOT.s.b.x4.indexed",
        Code::SmeSvdotDHV4Gi => "SVDOT.d.h.x4.indexed",
        Code::SmeSvdotSBV4Gi => "SVDOT.s.b.x4.indexed",
        Code::SmeSvdotSHV2Gi => "SVDOT.s.h.x2.indexed",
        Code::SmeUdotDHV2Gg => "UDOT.d.h.x2.multi",
        Code::SmeUdotDHV2Gi => "UDOT.d.h.x2.indexed",
        Code::SmeUdotDHV2Gs => "UDOT.d.h.x2.single",
        Code::SmeUdotDHV4Gg => "UDOT.d.h.x4.multi",
        Code::SmeUdotDHV4Gi => "UDOT.d.h.x4.indexed",
        Code::SmeUdotDHV4Gs => "UDOT.d.h.x4.single",
        Code::SmeUdotSBV2Gg => "UDOT.s.b.x2.multi",
        Code::SmeUdotSBV2Gi => "UDOT.s.b.x2.indexed",
        Code::SmeUdotSBV2Gs => "UDOT.s.b.x2.single",
        Code::SmeUdotSBV4Gg => "UDOT.s.b.x4.multi",
        Code::SmeUdotSBV4Gi => "UDOT.s.b.x4.indexed",
        Code::SmeUdotSBV4Gs => "UDOT.s.b.x4.single",
        Code::SmeUdotSHV2Gg => "UDOT.s.h.x2.multi",
        Code::SmeUdotSHV2Gi => "UDOT.s.h.x2.indexed",
        Code::SmeUdotSHV2Gs => "UDOT.s.h.x2.single",
        Code::SmeUdotSHV4Gg => "UDOT.s.h.x4.multi",
        Code::SmeUdotSHV4Gi => "UDOT.s.h.x4.indexed",
        Code::SmeUdotSHV4Gs => "UDOT.s.h.x4.single",
        Code::SmeUsdotSBV2Gg => "USDOT.s.b.x2.multi",
        Code::SmeUsdotSBV2Gi => "USDOT.s.b.x2.indexed",
        Code::SmeUsdotSBV2Gs => "USDOT.s.b.x2.single",
        Code::SmeUsdotSBV4Gg => "USDOT.s.b.x4.multi",
        Code::SmeUsdotSBV4Gi => "USDOT.s.b.x4.indexed",
        Code::SmeUsdotSBV4Gs => "USDOT.s.b.x4.single",
        Code::SmeUsvdotSBV4Gi => "USVDOT.s.b.x4.indexed",
        Code::SmeUvdotDHV4Gi => "UVDOT.d.h.x4.indexed",
        Code::SmeUvdotSBV4Gi => "UVDOT.s.b.x4.indexed",
        Code::SmeUvdotSHV2Gi => "UVDOT.s.h.x2.indexed",
        Code::SmeMovaArrayToVec => {
            if vg == 4 {
                "MOVA.vector.x4"
            } else {
                "MOVA.vector.x2"
            }
        }
        Code::SmeMovaVecToArray => {
            if vg == 4 {
                "MOVA.array.x4"
            } else {
                "MOVA.array.x2"
            }
        }
        Code::SmeMovazArrayToVec => {
            if vg == 4 {
                "MOVAZ.vector.x4"
            } else {
                "MOVAZ.vector.x2"
            }
        }
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    route(insn)?;
    array_operand(insn).map(|(bits, _)| bits)
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_array::program_for(route(insn)?)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    match name {
        "FDOT" | "FVDOT" | "FVDOTB" | "FVDOTT" | "BFVDOT" | "SVDOT" | "UVDOT" | "SUVDOT"
        | "USVDOT" => crate::arm64::programs::sme_array::program_for("FDOT.s.h.x2.multi"),
        _ => None,
    }
}
