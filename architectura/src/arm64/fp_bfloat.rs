//! Exact integer FP32 -> BF16 conversion for scalar, NEON and SVE forms:
//! decoded-form selection for the generated `semantics/arm64/bf_convert.asem`
//! programs, and the host-side [`BFloatControls`] evaluator of the controls
//! binding (`bfloat_controls` in `bf_convert.asem`).
use architectura_core::SemProgram;
#[derive(Clone, Copy)]
struct Form {
    kind: u8,
    zeroing: bool,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::Code;
    let kind = match insn.code() {
        Code::Bfcvt => 0,
        Code::BfcvtnVec => 1,
        Code::Bfcvtn2Vec => 2,
        Code::SveBfcvt | Code::SveBfcvtZ => 3,
        Code::SveBfcvtnt | Code::SveBfcvtntZ => 4,
        _ => return None,
    };
    Some(Form {
        kind,
        zeroing: matches!(insn.code(), Code::SveBfcvtZ | Code::SveBfcvtntZ),
    })
}
#[cfg(feature = "arm64")]
pub fn supported(insn: &farm64::Instruction) -> bool {
    form(insn).is_some()
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn).filter(|f| f.kind >= 3).map(|_| 32)
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let f = form(insn)?;
    let program = program(f)?;
    if f.kind >= 3 {
        Some(program)
    } else {
        let view = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
        Some(
            crate::arm64::programs::neon_vector_state::vector_overlap(
                program,
                &view,
                match f.kind {
                    0 => "BFCVT",
                    1 => "BFCVTN",
                    _ => "BFCVTN2",
                },
            )
            .unwrap_or(program),
        )
    }
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let kind = match name {
        "BFCVT" => 0,
        "BFCVTN" => 1,
        "BFCVTN2" => 2,
        "BFCVTNT" => 4,
        _ => return None,
    };
    program(Form {
        kind,
        zeroing: false,
    })
}
/// The generated `semantics/arm64/bf_convert.asem` route for a form.
fn program(f: Form) -> Option<&'static SemProgram> {
    crate::arm64::programs::bf_convert::program_for(match (f.kind, f.zeroing) {
        (0, _) => "BFCVT",
        (1, _) => "BFCVTN",
        (2, _) => "BFCVTN2",
        (3, false) => "BFCVT.sve",
        (3, true) => "BFCVT.sve.z",
        (4, false) => "BFCVTNT",
        _ => "BFCVTNT.z",
    })
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BFloatControls {
    pub fpcr: u32,
    pub afp_implemented: bool,
    pub streaming: bool,
    pub full_a64_enabled: bool,
}
impl BFloatControls {
    pub fn effective(self) -> u32 {
        let mut fpcr = self.fpcr;
        if !self.afp_implemented {
            fpcr &= !7;
        }
        if self.streaming && !self.full_a64_enabled {
            fpcr &= !(1 << 11);
        }
        fpcr
    }
}
