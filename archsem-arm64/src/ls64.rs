//! LS64 single-copy atomic 64-byte transfers: decoded-form selection and the
//! eight-register operand plumbing. The semantics (ascending-register packing,
//! per-doubleword guest-endian swaps, the bound status and region support)
//! are authored in `semantics/arm64/memext_ls64.asem`.
use archsem_core::SemProgram;
#[cfg(feature = "farm64")]
fn form(insn: &farm64::Instruction) -> Option<u8> {
    use farm64::Code;
    let kind = match insn.code() {
        Code::Ld64b => 0,
        Code::St64b => 1,
        Code::St64bv => 2,
        Code::St64bv0 => 3,
        _ => return None,
    };
    let farm64::Operand::Reg { reg, .. } = insn.op(usize::from(kind >= 2)) else {
        return None;
    };
    if reg.number() > 22 || reg.number() & 1 != 0 {
        return None;
    }
    Some(kind)
}
#[cfg(feature = "farm64")]
pub(crate) fn guest_form(i: &farm64::Instruction) -> Option<u8> {
    form(i)
}
#[cfg(feature = "farm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    prototype_for(route(form(insn)?))
}
#[cfg(feature = "farm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<archsem_core::OperandView>> {
    let kind = form(insn)?;
    let status = usize::from(kind >= 2);
    let farm64::Operand::Reg { reg, .. } = insn.op(status) else {
        return None;
    };
    let mut out = Vec::new();
    if status != 0 {
        out.push(crate::decode::convert_operand(insn, 0).ok()?);
    }
    for i in 0..8 {
        out.push(archsem_core::OperandView::Register(crate::regmap::gpr(
            u32::from(reg.number()) + i,
            64,
        )));
    }
    out.push(crate::decode::convert_operand(insn, status + 1).ok()?);
    out.push(archsem_core::OperandView::Immediate(
        archsem_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
    ));
    Some(out)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::programs::memext_ls64::program_for(name)
}
#[cfg(feature = "farm64")]
pub(crate) fn route(kind: u8) -> &'static str {
    ["LD64B", "ST64B", "ST64BV", "ST64BV0"][usize::from(kind)]
}
