//! SVE exponential accelerator and trigonometric coefficient instructions.
//! The semantics are authored in `semantics/arm64/sve_fp_trig.asem`; this
//! module only selects the generated route for a decoded form.
#[cfg(feature = "arm64")]
use crate::arm64::sve_fp::Route;
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<Route> {
    use farm64::Code;
    Some(match insn.code() {
        Code::SveFexpa => Route::Sized(["FEXPA.h", "FEXPA.s", "FEXPA.d"]),
        Code::SveFtmad => Route::Sized(["FTMAD.h", "FTMAD.s", "FTMAD.d"]),
        Code::SveFtsmulZzz => Route::Sized(["FTSMUL.zzz.h", "FTSMUL.zzz.s", "FTSMUL.zzz.d"]),
        Code::SveFtssel => Route::Sized(["FTSSEL.h", "FTSSEL.s", "FTSSEL.d"]),
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    route(insn)?;
    crate::arm64::sve_fp::destination_bits(insn).filter(|bits| matches!(bits, 16 | 32 | 64))
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let name = route(insn)?.select(element_bits(insn)?, 0)?;
    crate::arm64::programs::sve_fp_trig::program_for(name)
}
/// The single-precision form stands for each mnemonic.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_fp_trig::program_for(match name {
        "FEXPA" => "FEXPA.s",
        "FTSMUL" => "FTSMUL.zzz.s",
        "FTSSEL" => "FTSSEL.s",
        "FTMAD" => "FTMAD.s",
        _ => return None,
    })
}
