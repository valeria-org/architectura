//! LSE128 pair read-modify-write route selection. The semantics (one
//! indivisible 128-bit event, endian-aware pairing and the equal-destination
//! constrained alternatives) are authored in
//! `semantics/arm64/memext_lse_pair.asem`.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    use farm64::Code;
    let route = match insn.code() {
        Code::Ldclrp | Code::Ldclrpa | Code::Ldclrpal | Code::Ldclrpl => "LDCLRP",
        Code::Ldsetp | Code::Ldsetpa | Code::Ldsetpal | Code::Ldsetpl => "LDSETP",
        Code::Swpp | Code::Swppa | Code::Swppal | Code::Swppl => "SWPP",
        _ => return None,
    };
    prototype_for(route)
}

pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::memext_lse_pair::program_for(name)
}
