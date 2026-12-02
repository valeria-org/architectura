//! SVE AES2 group rounds and polynomial multiply/accumulate pairs. The
//! programs are generated from `semantics/arm64/sve_misc_crypto.asem`; this
//! module selects the route `<MNEMONIC>.x<count>.i<index>` for a decoded form.
use architectura_core::SemProgram;

#[derive(Clone, Copy)]
struct Form {
    kind: u8,
    count: u8,
    index: u8,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::{Code, Operand};
    let kind = match insn.code() {
        Code::SveAese2 => 0,
        Code::SveAesd2 => 1,
        Code::SveAesemc2 => 2,
        Code::SveAesdimc2 => 3,
        Code::SvePmull2 => 4,
        Code::SvePmlal2 => 5,
        _ => return None,
    };
    let Operand::SveVecGroup { count, .. } = insn.op(0) else {
        return None;
    };
    let index = match insn.op(2) {
        Operand::Reg { lane, .. } => lane.unwrap_or(0),
        _ => return None,
    };
    Some(Form { kind, count, index })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn).map(|f| if f.kind < 4 { 8 } else { 128 })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    route(form(insn)?)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    let kind = match name {
        "AESEMC" => 2,
        "AESDIMC" => 3,
        "PMLAL" => 5,
        _ => return None,
    };
    route(Form {
        kind,
        count: 2,
        index: 0,
    })
}
fn route(f: Form) -> Option<&'static SemProgram> {
    let name = ["AESE", "AESD", "AESEMC", "AESDIMC", "PMULL", "PMLAL"][usize::from(f.kind)];
    crate::arm64::programs::sve_misc_crypto::program_for(&format!(
        "{name}.x{}.i{}",
        f.count, f.index
    ))
}
