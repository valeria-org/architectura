//! Scalable estimates, refinement steps and integral rounding: the scalar
//! value/status graphs applied per element, with storage, extent and
//! predication added. The semantics are authored in
//! `semantics/arm64/sve_fp_special.asem`; this module only selects the
//! generated route for a decoded form.
#[cfg(feature = "arm64")]
use crate::arm64::sve_fp::Route;
#[cfg(feature = "arm64")]
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<Route> {
    use farm64::Code;
    Some(match insn.code() {
        Code::SveFrecpe => Route::Sized(["FRECPE.h", "FRECPE.s", "FRECPE.d"]),
        Code::SveFrsqrte => Route::Sized(["FRSQRTE.h", "FRSQRTE.s", "FRSQRTE.d"]),
        Code::SveFrecpsZzz => Route::Sized(["FRECPS.zzz.h", "FRECPS.zzz.s", "FRECPS.zzz.d"]),
        Code::SveFrsqrtsZzz => Route::Sized(["FRSQRTS.zzz.h", "FRSQRTS.zzz.s", "FRSQRTS.zzz.d"]),
        Code::SveFrecpxZpz => Route::Sized(["FRECPX.zpz.h", "FRECPX.zpz.s", "FRECPX.zpz.d"]),
        Code::SveFrecpxZ => Route::Sized(["FRECPX.z.h", "FRECPX.z.s", "FRECPX.z.d"]),
        Code::SveFrint32xM => Route::Sized(["", "FRINT32X.m.s", "FRINT32X.m.d"]),
        Code::SveFrint32xZ => Route::Sized(["", "FRINT32X.z.s", "FRINT32X.z.d"]),
        Code::SveFrint32zM => Route::Sized(["", "FRINT32Z.m.s", "FRINT32Z.m.d"]),
        Code::SveFrint32zZ => Route::Sized(["", "FRINT32Z.z.s", "FRINT32Z.z.d"]),
        Code::SveFrint64xM => Route::Sized(["", "FRINT64X.m.s", "FRINT64X.m.d"]),
        Code::SveFrint64xZ => Route::Sized(["", "FRINT64X.z.s", "FRINT64X.z.d"]),
        Code::SveFrint64zM => Route::Sized(["", "FRINT64Z.m.s", "FRINT64Z.m.d"]),
        Code::SveFrint64zZ => Route::Sized(["", "FRINT64Z.z.s", "FRINT64Z.z.d"]),
        Code::SveFrintnZpz => Route::Sized(["FRINTN.zpz.h", "FRINTN.zpz.s", "FRINTN.zpz.d"]),
        Code::SveFrintnZ => Route::Sized(["FRINTN.z.h", "FRINTN.z.s", "FRINTN.z.d"]),
        Code::SveFrintpZpz => Route::Sized(["FRINTP.zpz.h", "FRINTP.zpz.s", "FRINTP.zpz.d"]),
        Code::SveFrintpZ => Route::Sized(["FRINTP.z.h", "FRINTP.z.s", "FRINTP.z.d"]),
        Code::SveFrintmZpz => Route::Sized(["FRINTM.zpz.h", "FRINTM.zpz.s", "FRINTM.zpz.d"]),
        Code::SveFrintmZ => Route::Sized(["FRINTM.z.h", "FRINTM.z.s", "FRINTM.z.d"]),
        Code::SveFrintzZpz => Route::Sized(["FRINTZ.zpz.h", "FRINTZ.zpz.s", "FRINTZ.zpz.d"]),
        Code::SveFrintzZ => Route::Sized(["FRINTZ.z.h", "FRINTZ.z.s", "FRINTZ.z.d"]),
        Code::SveFrintaZpz => Route::Sized(["FRINTA.zpz.h", "FRINTA.zpz.s", "FRINTA.zpz.d"]),
        Code::SveFrintaZ => Route::Sized(["FRINTA.z.h", "FRINTA.z.s", "FRINTA.z.d"]),
        Code::SveFrintiZpz => Route::Sized(["FRINTI.zpz.h", "FRINTI.zpz.s", "FRINTI.zpz.d"]),
        Code::SveFrintiZ => Route::Sized(["FRINTI.z.h", "FRINTI.z.s", "FRINTI.z.d"]),
        Code::SveFrintxZpz => Route::Sized(["FRINTX.zpz.h", "FRINTX.zpz.s", "FRINTX.zpz.d"]),
        Code::SveFrintxZ => Route::Sized(["FRINTX.z.h", "FRINTX.z.s", "FRINTX.z.d"]),
        // fARM64 decodes the merging (predicated) URECPE and URSQRTE to one
        // code; the mnemonic selects the estimate.
        Code::SveRecipEst => match insn.mnemonic().name() {
            "urecpe" => Route::Sized(["", "URECPE.m.s", ""]),
            "ursqrte" => Route::Sized(["", "URSQRTE.m.s", ""]),
            _ => return None,
        },
        Code::SveUrecpeZ => Route::Sized(["", "URECPE.z.s", ""]),
        Code::SveUrsqrteZ => Route::Sized(["", "URSQRTE.z.s", ""]),
        _ => return None,
    })
}

#[cfg(feature = "arm64")]
fn selected(insn: &farm64::Instruction) -> Option<(&'static str, u16)> {
    let bits = crate::arm64::sve_fp::destination_bits(insn)?;
    Some((route(insn)?.select(bits, 0)?, bits))
}

#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    selected(insn).map(|(_, bits)| bits)
}

#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_fp_special::program_for(selected(insn)?.0)
}
