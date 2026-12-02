//! Scalar checked-pointer (FEAT_CPA) and MTE data-processing route selection.
//! The semantics are `semantics/arm64/sysptr_pointer.asem`.
use crate::arm64::programs::sysptr_pointer as generated;
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    use farm64::Code;
    generated::program_for(match insn.code() {
        Code::Addpt => "ADDPT",
        Code::Subpt => "SUBPT",
        Code::Maddpt => "MADDPT",
        Code::Msubpt => "MSUBPT",
        Code::AddgImm => "ADDG",
        Code::SubgImm => "SUBG",
        Code::SubpDp => "SUBP",
        Code::SubpsDp => "SUBPS",
        Code::GmiDp => "GMI",
        Code::IrgDp => "IRG",
        _ => return None,
    })
}

pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    generated::program_for(name)
}
