//! SME2 multi-vector integer unpack and saturating narrow operations, plus
//! the SVE2.1/SVE2.3 two-register narrows. The semantics are authored in
//! `semantics/arm64/sme_integer_convert.asem`; this module selects the
//! generated route for a decoded instruction.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<(&'static str, u16)> {
    use farm64::{Code, Operand};
    let (widen, shifted) = match insn.code() {
        Code::SveShiftNarrowMulti => (false, true),
        Code::SmeSunpk | Code::SmeUunpk => (true, false),
        Code::SmeSqcvt
        | Code::SmeUqcvt
        | Code::SmeSqcvtu
        | Code::SveSqcvtn
        | Code::SmeSqcvtnNarrow
        | Code::SveUqcvtn
        | Code::SmeUqcvtnNarrow
        | Code::SveSqcvtun
        | Code::SmeSqcvtunNarrow => (false, false),
        Code::SmeSqrshr
        | Code::SmeSqrshrV2
        | Code::SmeUqrshr
        | Code::SmeUqrshrV2
        | Code::SmeSqrshru
        | Code::SmeSqrshruV2
        | Code::SmeSqrshrn
        | Code::SmeUqrshrn
        | Code::SmeSqrshrun => (false, true),
        _ => return None,
    };
    let arrangement = |op| match insn.op(op) {
        Operand::SveVecGroup { arr, .. } | Operand::Reg { arr, .. } => arr,
        _ => None,
    };
    let Operand::SveVecGroup { count, .. } = insn.op(if widen { 0 } else { 1 }) else {
        return None;
    };
    let bits = arrangement(0)?.element_bits();
    let source_bits = arrangement(1)?.element_bits();
    if shifted {
        // The immediate shift is 1..=source width.
        let shift = match insn.op(2) {
            Operand::ShiftAmount(n) => n,
            Operand::ImmUnsigned(n) => u8::try_from(n).ok()?,
            _ => return None,
        };
        if shift == 0 || u16::from(shift) > source_bits {
            return None;
        }
    }
    let route = match (insn.mnemonic().name(), bits, source_bits, count) {
        ("sunpk", 16, 8, 2) => "SUNPK.16.8.x2",
        ("sunpk", 32, 16, 2) => "SUNPK.32.16.x2",
        ("sunpk", 64, 32, 2) => "SUNPK.64.32.x2",
        ("sunpk", 16, 8, 4) => "SUNPK.16.8.x4",
        ("sunpk", 32, 16, 4) => "SUNPK.32.16.x4",
        ("sunpk", 64, 32, 4) => "SUNPK.64.32.x4",
        ("uunpk", 16, 8, 2) => "UUNPK.16.8.x2",
        ("uunpk", 32, 16, 2) => "UUNPK.32.16.x2",
        ("uunpk", 64, 32, 2) => "UUNPK.64.32.x2",
        ("uunpk", 16, 8, 4) => "UUNPK.16.8.x4",
        ("uunpk", 32, 16, 4) => "UUNPK.32.16.x4",
        ("uunpk", 64, 32, 4) => "UUNPK.64.32.x4",
        ("sqcvt", 16, 32, 2) => "SQCVT.16.32.x2",
        ("sqcvt", 16, 64, 4) => "SQCVT.16.64.x4",
        ("sqcvt", 8, 32, 4) => "SQCVT.8.32.x4",
        ("uqcvt", 16, 32, 2) => "UQCVT.16.32.x2",
        ("uqcvt", 16, 64, 4) => "UQCVT.16.64.x4",
        ("uqcvt", 8, 32, 4) => "UQCVT.8.32.x4",
        ("sqcvtu", 16, 32, 2) => "SQCVTU.16.32.x2",
        ("sqcvtu", 16, 64, 4) => "SQCVTU.16.64.x4",
        ("sqcvtu", 8, 32, 4) => "SQCVTU.8.32.x4",
        ("sqcvtn", 16, 32, 2) => "SQCVTN.16.32.x2",
        ("sqcvtn", 16, 64, 4) => "SQCVTN.16.64.x4",
        ("sqcvtn", 8, 32, 4) => "SQCVTN.8.32.x4",
        ("uqcvtn", 16, 32, 2) => "UQCVTN.16.32.x2",
        ("uqcvtn", 16, 64, 4) => "UQCVTN.16.64.x4",
        ("uqcvtn", 8, 32, 4) => "UQCVTN.8.32.x4",
        ("sqcvtun", 16, 32, 2) => "SQCVTUN.16.32.x2",
        ("sqcvtun", 16, 64, 4) => "SQCVTUN.16.64.x4",
        ("sqcvtun", 8, 32, 4) => "SQCVTUN.8.32.x4",
        ("sqrshr", 16, 32, 2) => "SQRSHR.16.32.x2",
        ("sqrshr", 16, 64, 4) => "SQRSHR.16.64.x4",
        ("sqrshr", 8, 32, 4) => "SQRSHR.8.32.x4",
        ("uqrshr", 16, 32, 2) => "UQRSHR.16.32.x2",
        ("uqrshr", 16, 64, 4) => "UQRSHR.16.64.x4",
        ("uqrshr", 8, 32, 4) => "UQRSHR.8.32.x4",
        ("sqrshru", 16, 32, 2) => "SQRSHRU.16.32.x2",
        ("sqrshru", 16, 64, 4) => "SQRSHRU.16.64.x4",
        ("sqrshru", 8, 32, 4) => "SQRSHRU.8.32.x4",
        ("sqrshrn", 16, 32, 2) => "SQRSHRN.16.32.x2",
        ("sqrshrn", 8, 16, 2) => "SQRSHRN.8.16.x2",
        ("sqrshrn", 16, 64, 4) => "SQRSHRN.16.64.x4",
        ("sqrshrn", 8, 32, 4) => "SQRSHRN.8.32.x4",
        ("uqrshrn", 16, 32, 2) => "UQRSHRN.16.32.x2",
        ("uqrshrn", 8, 16, 2) => "UQRSHRN.8.16.x2",
        ("uqrshrn", 16, 64, 4) => "UQRSHRN.16.64.x4",
        ("uqrshrn", 8, 32, 4) => "UQRSHRN.8.32.x4",
        ("sqrshrun", 16, 32, 2) => "SQRSHRUN.16.32.x2",
        ("sqrshrun", 8, 16, 2) => "SQRSHRUN.8.16.x2",
        ("sqrshrun", 16, 64, 4) => "SQRSHRUN.16.64.x4",
        ("sqrshrun", 8, 32, 4) => "SQRSHRUN.8.32.x4",
        ("sqshrn", 16, 32, 2) => "SQSHRN.16.32.x2",
        ("sqshrn", 8, 16, 2) => "SQSHRN.8.16.x2",
        ("uqshrn", 16, 32, 2) => "UQSHRN.16.32.x2",
        ("uqshrn", 8, 16, 2) => "UQSHRN.8.16.x2",
        ("sqshrun", 16, 32, 2) => "SQSHRUN.16.32.x2",
        ("sqshrun", 8, 16, 2) => "SQSHRUN.8.16.x2",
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
    crate::arm64::programs::sme_integer_convert::program_for(route(insn)?.0)
}
/// Mnemonic-level prototypes: the 16-bit-result form of each mnemonic.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_integer_convert::program_for(match name {
        "SUNPK" => "SUNPK.16.8.x2",
        "UUNPK" => "UUNPK.16.8.x2",
        "SQCVT" => "SQCVT.16.32.x2",
        "UQCVT" => "UQCVT.16.32.x2",
        "SQCVTU" => "SQCVTU.16.32.x2",
        "SQCVTN" => "SQCVTN.16.64.x4",
        "UQCVTN" => "UQCVTN.16.64.x4",
        "SQCVTUN" => "SQCVTUN.16.64.x4",
        "SQRSHR" => "SQRSHR.16.32.x2",
        "UQRSHR" => "UQRSHR.16.32.x2",
        "SQRSHRU" => "SQRSHRU.16.32.x2",
        _ => return None,
    })
}
