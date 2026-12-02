//! Arm 2026.06 SME2p3 six-bit lookups (LUTI6). The semantics are authored in
//! `semantics/arm64/sme_luti6.asem`; this module selects the generated route
//! for a decoded instruction.
#[cfg(feature = "arm64")]
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(i: &farm64::Instruction) -> Option<(&'static str, u16)> {
    use farm64::Code;
    Some(match i.code() {
        // Bit 22 selects the upper half of the packed index stream.
        Code::SmeLuti6 | Code::SmeLuti6Consec if i.word() & (1 << 22) == 0 => ("LUTI6.h.p0", 16),
        Code::SmeLuti6 | Code::SmeLuti6Consec => ("LUTI6.h.p1", 16),
        Code::SmeLuti6Single => ("LUTI6.zt.x1", 8),
        Code::SmeLuti6Zt => ("LUTI6.zt.x4", 8),
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(i: &farm64::Instruction) -> Option<u16> {
    route(i).map(|(_, bits)| bits)
}
#[cfg(feature = "arm64")]
pub fn program_for(i: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_luti6::program_for(route(i)?.0)
}
