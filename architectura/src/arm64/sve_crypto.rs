//! SVE crypto rounds and integer matrix multiply applied per 128-bit segment.
//! The programs are generated from `semantics/arm64/sve_misc_crypto.asem`;
//! this module selects the route (`<MNEMONIC>.sve`, or the pattern name) for a decoded form.
#[cfg(feature = "arm64")]
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    use farm64::Code;
    let name = insn.mnemonic().name();
    let route = match insn.code() {
        Code::SveMatmulInt => match name {
            "smmla" => "SMMLA.sve",
            "ummla" => "UMMLA.sve",
            "usmmla" => "USMMLA.sve",
            _ => return None,
        },
        Code::SveAesZz if name == "aese" => "AESE.sve",
        Code::SveAesZz => "AESD.sve",
        Code::SveAesMc if name == "aesmc" => "AESMC.sve",
        Code::SveAesMc => "AESIMC.sve",
        Code::SveSm4e => "SM4E.sve",
        Code::SveSm4ekey => "SM4EKEY.sve",
        Code::SveEor3 => "EOR3_SVE",
        Code::SveBcax => "BCAX_SVE",
        Code::SveRax1 => "RAX1_SVE",
        _ => return None,
    };
    crate::arm64::programs::sve_misc_crypto::program_for(route)
}
