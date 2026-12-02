//! SVE LASTA/B and conditional CLASTA/B route selection; the semantics are
//! authored in `semantics/arm64/sve_pred_last.asem`.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::Code;
    let before = insn.mnemonic().name().ends_with('b');
    Some(match (insn.code(), before) {
        (Code::SveLastR, false) => "LASTA",
        (Code::SveLastR, true) => "LASTB",
        (Code::SveLastV, false) => "LASTA.simd",
        (Code::SveLastV, true) => "LASTB.simd",
        (Code::SveClastR, false) => "CLASTA",
        (Code::SveClastR, true) => "CLASTB",
        (Code::SveClastV, false) => "CLASTA.simd",
        (Code::SveClastV, true) => "CLASTB.simd",
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_pred_last::program_for(route(insn)?)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    match name {
        "LASTA" | "LASTB" => crate::arm64::programs::sve_pred_last::program_for(name),
        _ => None,
    }
}
