//! SVE2 bottom/top extract, shift and add/subtract-high narrowing. The programs
//! are generated from `semantics/arm64/sve_misc_narrow.asem`; this module only
//! selects the route (the upper-case mnemonic) for a decoded form.
use architectura_core::SemProgram;

pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_misc_narrow::program_for(&name.to_ascii_uppercase())
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    if !matches!(
        insn.code(),
        farm64::Code::SveExtractNarrow
            | farm64::Code::SveShiftNarrow
            | farm64::Code::SveAddHighNarrow
    ) {
        return None;
    }
    prototype_for(insn.mnemonic().name())
}
