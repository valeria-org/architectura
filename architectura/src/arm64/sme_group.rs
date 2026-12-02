//! SME2 arithmetic on groups of two or four SVE vectors: route selection for
//! the generated `semantics/arm64/sme_group.asem` programs. The route is
//! `<MNEMONIC>.x<2|4>[.single].<b|h|s|d|q>`; the programs capture every source
//! before any destination commit and expand the PN counter encoding for SEL.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<(&'static str, bool, u16)> {
    use farm64::{Code, Operand};
    let (mnemonic, single) = match insn.code() {
        Code::SmeFamaxMV2 | Code::SmeFamaxMV4 => ("FAMAX", false),
        Code::SmeFaminMV2 | Code::SmeFaminMV4 => ("FAMIN", false),
        Code::SmeZipMV2 | Code::SmeZipMV4 => ("ZIP", false),
        Code::SmeUzpMV2 | Code::SmeUzpMV4 => ("UZP", false),
        Code::SmeSelMV2 | Code::SmeSelMV4 => ("SEL", false),
        Code::SmeSclampMV2 | Code::SmeSclampMV4 => ("SCLAMP", false),
        Code::SmeUclampMV2 | Code::SmeUclampMV4 => ("UCLAMP", false),
        Code::SmeFclampMV2 | Code::SmeFclampMV4 => ("FCLAMP", false),
        Code::SmeFmulMV2 | Code::SmeFmulMV4 => ("FMUL", false),
        Code::SmeFmaxMV2 | Code::SmeFmaxMV4 => ("FMAX", false),
        Code::SmeFminMV2 | Code::SmeFminMV4 => ("FMIN", false),
        Code::SmeFmaxnmMV2 | Code::SmeFmaxnmMV4 => ("FMAXNM", false),
        Code::SmeFminnmMV2 | Code::SmeFminnmMV4 => ("FMINNM", false),
        Code::SmeSmaxMV2 | Code::SmeSmaxMV4 => ("SMAX", false),
        Code::SmeSminMV2 | Code::SmeSminMV4 => ("SMIN", false),
        Code::SmeUmaxMV2 | Code::SmeUmaxMV4 => ("UMAX", false),
        Code::SmeUminMV2 | Code::SmeUminMV4 => ("UMIN", false),
        Code::SmeSrshlMV2 | Code::SmeSrshlMV4 => ("SRSHL", false),
        Code::SmeUrshlMV2 | Code::SmeUrshlMV4 => ("URSHL", false),
        Code::SmeSqdmulhMV2 | Code::SmeSqdmulhMV4 => ("SQDMULH", false),
        Code::SmeAddMVS2 | Code::SmeAddMVS4 => ("ADD", true),
        Code::SmeFmulMVS2 | Code::SmeFmulMVS4 => ("FMUL", true),
        Code::SmeFmaxMVS2 | Code::SmeFmaxMVS4 => ("FMAX", true),
        Code::SmeFminMVS2 | Code::SmeFminMVS4 => ("FMIN", true),
        Code::SmeFmaxnmMVS2 | Code::SmeFmaxnmMVS4 => ("FMAXNM", true),
        Code::SmeFminnmMVS2 | Code::SmeFminnmMVS4 => ("FMINNM", true),
        Code::SmeSmaxMVS2 | Code::SmeSmaxMVS4 => ("SMAX", true),
        Code::SmeSminMVS2 | Code::SmeSminMVS4 => ("SMIN", true),
        Code::SmeUmaxMVS2 | Code::SmeUmaxMVS4 => ("UMAX", true),
        Code::SmeUminMVS2 | Code::SmeUminMVS4 => ("UMIN", true),
        Code::SmeSrshlMVS2 | Code::SmeSrshlMVS4 => ("SRSHL", true),
        Code::SmeUrshlMVS2 | Code::SmeUrshlMVS4 => ("URSHL", true),
        Code::SmeSqdmulhMVS2 | Code::SmeSqdmulhMVS4 => ("SQDMULH", true),
        _ => return None,
    };
    let Operand::SveVecGroup {
        count: 2 | 4,
        arr: Some(arr),
        ..
    } = insn.op(0)
    else {
        return None;
    };
    Some((mnemonic, single, arr.element_bits()))
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    route(insn).map(|(_, _, bits)| bits)
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let (mnemonic, single, bits) = route(insn)?;
    let farm64::Operand::SveVecGroup { count, .. } = insn.op(0) else {
        return None;
    };
    let size = match bits {
        8 => "b",
        16 => "h",
        32 => "s",
        64 => "d",
        128 => "q",
        _ => return None,
    };
    let group = if count == 4 { "x4" } else { "x2" };
    let parts: &[&str] = if single {
        &[mnemonic, group, "single", size]
    } else {
        &[mnemonic, group, size]
    };
    crate::arm64::fp8_arith::joined_route(crate::arm64::programs::sme_group::program_for, parts)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_group::program_for(match name {
        "SCLAMP" => "SCLAMP.x2.s",
        "UCLAMP" => "UCLAMP.x2.s",
        "FCLAMP" => "FCLAMP.x2.s",
        "ZIP" => "ZIP.x2.s",
        "UZP" => "UZP.x2.s",
        _ => return None,
    })
}
