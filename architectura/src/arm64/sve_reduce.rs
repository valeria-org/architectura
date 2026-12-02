//! Integer SVE reductions, including reductions across 128-bit segments. The
//! programs are generated from `semantics/arm64/sve_misc_reduce.asem`; this
//! module selects the route (`<MNEMONIC>.sve`) for a decoded form.
#[cfg(feature = "arm64")]
use architectura_core::InsnView;
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    use farm64::Code;
    if !matches!(
        insn.code(),
        Code::SveSaddv
            | Code::SveUaddv
            | Code::SveSmaxv
            | Code::SveSminv
            | Code::SveUmaxv
            | Code::SveUminv
            | Code::SveOrv
            | Code::SveEorv
            | Code::SveAndv
            | Code::SveAddqv
            | Code::SveSmaxqv
            | Code::SveSminqv
            | Code::SveUmaxqv
            | Code::SveUminqv
            | Code::SveOrqv
            | Code::SveEorqv
            | Code::SveAndqv
    ) {
        return None;
    }
    route(insn.mnemonic().name())
}
fn route(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_misc_reduce::program_for(&format!(
        "{}.sve",
        name.to_ascii_uppercase()
    ))
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    // Shared NEON spellings use their original row; native Code routing selects
    // this program for a scalable form.
    if matches!(name, "SMAXV" | "SMINV" | "UMAXV" | "UMINV") {
        return None;
    }
    route(name)
}
#[cfg(feature = "arm64")]
pub fn program_for_view(insn: &dyn InsnView) -> Option<&'static SemProgram> {
    let bytes = insn.encoding()?;
    if bytes.as_bytes().len() != 4 {
        return None;
    }
    let mut decoder = farm64::Decoder::new(
        bytes.as_bytes(),
        insn.address(),
        farm64::DecoderOptions::NONE,
    );
    program_for(&decoder.decode())
}
