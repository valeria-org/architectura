//! Arm 2026.06 SVE2.3 pairwise arithmetic and six-bit table lookup. The
//! programs are generated from `semantics/arm64/sve_misc_latest.asem`; this
//! module selects the route (`<MNEMONIC>.<size>`, `LUTI6.h.i<bit23>`).
use architectura_core::SemProgram;
#[cfg(feature = "arm64")]
pub fn element_bits(i: &farm64::Instruction) -> Option<u16> {
    use farm64::Code;
    if !matches!(
        i.code(),
        Code::SveAddqp | Code::SveAddsubp | Code::SveSubpPred | Code::SveLuti6B | Code::SveLuti6H
    ) {
        return None;
    }
    if let farm64::Operand::Reg { arr: Some(a), .. } = i.op(0) {
        Some(a.element_bits())
    } else {
        None
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(i: &farm64::Instruction) -> Option<&'static SemProgram> {
    use farm64::Code;
    let size = match element_bits(i)? {
        8 => "b",
        16 => "h",
        32 => "s",
        64 => "d",
        _ => return None,
    };
    let route = match i.code() {
        Code::SveLuti6B => "LUTI6.b".to_owned(),
        Code::SveLuti6H => format!("LUTI6.h.i{}", (i.word() >> 23) & 1),
        Code::SveAddqp => format!("ADDQP.{size}"),
        Code::SveAddsubp => format!("ADDSUBP.{size}"),
        Code::SveSubpPred => format!("SUBP.{size}"),
        _ => return None,
    };
    crate::arm64::programs::sve_misc_latest::program_for(&route)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let route = match name {
        "ADDQP" => "ADDQP.b",
        "ADDSUBP" => "ADDSUBP.b",
        "LUTI6" => "LUTI6.b",
        _ => return None,
    };
    crate::arm64::programs::sve_misc_latest::program_for(route)
}
