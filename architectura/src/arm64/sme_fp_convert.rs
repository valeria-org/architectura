//! SME2 FP16/BF16 conversions, FP32 group rounding and integer conversions,
//! and the SVE2.3 FCVTZSN/FCVTZUN narrows. The semantics are authored in
//! `semantics/arm64/sme_fp_convert.asem`; this module selects the generated
//! route for a decoded instruction.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<(&'static str, u16)> {
    use farm64::{Code, Operand};
    let shape = |op| match insn.op(op) {
        Operand::SveVecGroup {
            count,
            arr: Some(arr),
            ..
        }
        | Operand::MultiReg {
            count,
            arr: Some(arr),
            ..
        } => Some((count, arr.element_bits())),
        Operand::Reg { arr: Some(arr), .. } => Some((1, arr.element_bits())),
        _ => None,
    };
    let (destinations, bits) = shape(0)?;
    let (sources, source_bits) = shape(1)?;
    let route = match (insn.code(), destinations, bits, sources, source_bits) {
        (Code::SmeFcvtNarrow, 1, 16, 2, 32) => "FCVT.h.s",
        (Code::SmeFcvtnNarrowFp, 1, 16, 2, 32) => "FCVTN.h.s",
        (Code::SmeFcvtWiden, 2, 32, 1, 16) => "FCVT.s.h",
        (Code::SmeFcvtlWiden, 2, 32, 1, 16) => "FCVTL.s.h",
        (Code::SmeBfcvtNarrow, 1, 16, 2, 32) => "BFCVT",
        (Code::SmeBfcvtnNarrowFp, 1, 16, 2, 32) => "BFCVTN",
        (Code::SmeScvtf, 2, 32, 2, 32) => "SCVTF.x2",
        (Code::SmeScvtf, 4, 32, 4, 32) => "SCVTF.x4",
        (Code::SmeUcvtf, 2, 32, 2, 32) => "UCVTF.x2",
        (Code::SmeUcvtf, 4, 32, 4, 32) => "UCVTF.x4",
        (Code::SmeFcvtzs, 2, 32, 2, 32) => "FCVTZS.x2",
        (Code::SmeFcvtzs, 4, 32, 4, 32) => "FCVTZS.x4",
        (Code::SmeFcvtzu, 2, 32, 2, 32) => "FCVTZU.x2",
        (Code::SmeFcvtzu, 4, 32, 4, 32) => "FCVTZU.x4",
        (Code::SmeFrintn, 2, 32, 2, 32) => "FRINTN.x2",
        (Code::SmeFrintn, 4, 32, 4, 32) => "FRINTN.x4",
        (Code::SmeFrintp, 2, 32, 2, 32) => "FRINTP.x2",
        (Code::SmeFrintp, 4, 32, 4, 32) => "FRINTP.x4",
        (Code::SmeFrintm, 2, 32, 2, 32) => "FRINTM.x2",
        (Code::SmeFrintm, 4, 32, 4, 32) => "FRINTM.x4",
        (Code::SmeFrinta, 2, 32, 2, 32) => "FRINTA.x2",
        (Code::SmeFrinta, 4, 32, 4, 32) => "FRINTA.x4",
        (Code::SveFcvtzsn, 1, 8, 2, 16) => "FCVTZSN.b",
        (Code::SveFcvtzsn, 1, 16, 2, 32) => "FCVTZSN.h",
        (Code::SveFcvtzsn, 1, 32, 2, 64) => "FCVTZSN.s",
        (Code::SveFcvtzun, 1, 8, 2, 16) => "FCVTZUN.b",
        (Code::SveFcvtzun, 1, 16, 2, 32) => "FCVTZUN.h",
        (Code::SveFcvtzun, 1, 32, 2, 64) => "FCVTZUN.s",
        _ => return None,
    };
    Some((route, bits))
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    route(insn).map(|(_, bits)| bits)
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_fp_convert::program_for(route(insn)?.0)
}
/// Mnemonic-level prototypes: the byte-result FCVTZSN/FCVTZUN forms.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_fp_convert::program_for(match name {
        "FCVTZSN" => "FCVTZSN.b",
        "FCVTZUN" => "FCVTZUN.b",
        _ => return None,
    })
}
