//! FP8 conversion route selection for the generated
//! `semantics/arm64/fp8_conversion.asem` programs (Advanced SIMD, SVE2, SME2).
use architectura_core::SemProgram;

/// Route parts: the instruction's mnemonic and its form: the source
/// arrangement for Advanced SIMD, `z` for SVE2 and `x2`/`x4` (vector-group
/// size) for SME2.
#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<[&'static str; 2]> {
    use farm64::{Code, Operand};
    let (mnemonic, mode) = match insn.code() {
        Code::FcvtnFp8 => ("FCVTN", 0),
        Code::Fcvtn2Fp8 => ("FCVTN2", 0),
        Code::F1cvtlVec => ("F1CVTL", 0),
        Code::F1cvtl2Vec => ("F1CVTL2", 0),
        Code::F2cvtlVec => ("F2CVTL", 0),
        Code::F2cvtl2Vec => ("F2CVTL2", 0),
        Code::Bf1cvtlVec => ("BF1CVTL", 0),
        Code::Bf1cvtl2Vec => ("BF1CVTL2", 0),
        Code::Bf2cvtlVec => ("BF2CVTL", 0),
        Code::Bf2cvtl2Vec => ("BF2CVTL2", 0),
        Code::SveF1cvt => ("F1CVT", 1),
        Code::SveF2cvt => ("F2CVT", 1),
        Code::SveBf1cvt => ("BF1CVT", 1),
        Code::SveBf2cvt => ("BF2CVT", 1),
        Code::SveF1cvtlt => ("F1CVTLT", 1),
        Code::SveF2cvtlt => ("F2CVTLT", 1),
        Code::SveBf1cvtlt => ("BF1CVTLT", 1),
        Code::SveBf2cvtlt => ("BF2CVTLT", 1),
        Code::SveFcvtnFp8 => ("FCVTN", 1),
        Code::SveBfcvtnFp8 => ("BFCVTN", 1),
        Code::SveFcvtnbFp8 => ("FCVTNB", 1),
        Code::SveFcvtntFp8 => ("FCVTNT", 1),
        Code::SmeFcvtNarrowFp8 => ("FCVT", 2),
        Code::SmeFcvtnNarrowFp8 => ("FCVTN", 2),
        Code::SmeBfcvtNarrowFp8 => ("BFCVT", 2),
        Code::SmeF1cvtWiden => ("F1CVT", 2),
        Code::SmeF1cvtlWiden => ("F1CVTL", 2),
        Code::SmeF2cvtWiden => ("F2CVT", 2),
        Code::SmeF2cvtlWiden => ("F2CVTL", 2),
        Code::SmeBf1cvtWiden => ("BF1CVT", 2),
        Code::SmeBf1cvtlWiden => ("BF1CVTL", 2),
        Code::SmeBf2cvtWiden => ("BF2CVT", 2),
        Code::SmeBf2cvtlWiden => ("BF2CVTL", 2),
        _ => return None,
    };
    let group = |op| match insn.op(op) {
        Operand::SveVecGroup { count, .. } | Operand::MultiReg { count, .. } => Some(count),
        Operand::Reg { .. } => Some(1),
        _ => None,
    };
    let form = match mode {
        0 => match insn.op(1) {
            Operand::Reg { arr: Some(a), .. } => match (a.element_bits(), a.element_count()) {
                (8, 8) => "8b",
                (8, 16) => "16b",
                (16, 4) => "4h",
                (16, 8) => "8h",
                (32, 4) => "4s",
                _ => return None,
            },
            _ => return None,
        },
        1 => "z",
        _ => match group(0)?.max(group(1)?) {
            2 => "x2",
            4 => "x4",
            _ => return None,
        },
    };
    Some([mnemonic, form])
}
#[cfg(feature = "arm64")]
fn generated(route: [&str; 2]) -> Option<&'static SemProgram> {
    crate::arm64::fp8_arith::joined_route(
        crate::arm64::programs::fp8_conversion::program_for,
        &route,
    )
}
#[cfg(feature = "arm64")]
pub fn supported(insn: &farm64::Instruction) -> bool {
    route(insn).and_then(generated).is_some()
}
/// The conversion's element cell: 16-bit for widening forms and the SVE2
/// single-precision narrowings, 8-bit for the other narrowings.
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    let route = route(insn)?;
    generated(route)?;
    Some(match route[0] {
        "FCVTN" | "FCVTN2" | "BFCVTN" | "FCVT" | "BFCVT" => 8,
        _ => 16,
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let route = route(insn)?;
    let p = generated(route)?;
    if route[1] == "z" || route[1].starts_with('x') {
        return Some(p);
    }
    let view = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
    let name = crate::arm64::ARM64_SEMANTICS
        [usize::from(crate::arm64::decode::sem_index_for_mnemonic(insn.mnemonic())?.get())]
    .mnemonic;
    Some(crate::arm64::programs::neon_vector_state::vector_overlap(p, &view, name).unwrap_or(p))
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::fp8_conversion::program_for(match name {
        "FCVTNB" => "FCVTNB.z",
        "FCVTNT" => "FCVTNT.z",
        "F1CVT" | "F1CVTL" => "F1CVT.z",
        "F2CVT" | "F2CVTL" => "F2CVT.z",
        "BF1CVT" | "BF1CVTL" => "BF1CVT.z",
        "BF2CVT" | "BF2CVTL" => "BF2CVT.z",
        "F1CVTLT" | "F1CVTL2" => "F1CVTLT.z",
        "F2CVTLT" | "F2CVTL2" => "F2CVTLT.z",
        "BF1CVTLT" | "BF1CVTL2" => "BF1CVTLT.z",
        "BF2CVTLT" | "BF2CVTL2" => "BF2CVTLT.z",
        _ => return None,
    })
}
