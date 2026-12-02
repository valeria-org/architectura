//! LSFE FP/BF16 atomic transfers: decoded-form selection for the generated
//! `semantics/arm64/bf_lsfe_atomic.asem` programs, plus the guest operand
//! plumbing (the memory width and the encoding word the controls read).
use architectura_core::SemProgram;
#[derive(Clone, Copy)]
struct Form {
    kind: u8,
    load: bool,
    bfloat: bool,
    bits: u16,
}
#[cfg(feature = "arm64")]
pub(crate) fn guest_form(i: &farm64::Instruction) -> Option<(u16, bool)> {
    let f = form(i)?;
    Some((f.bits, f.bfloat))
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::Code;
    let (kind, load, bfloat) = match insn.code() {
        Code::Ldfadd => (0, true, false),
        Code::Ldfadda => (0, true, false),
        Code::Ldfaddl => (0, true, false),
        Code::Ldfaddal => (0, true, false),
        Code::Ldfmax => (1, true, false),
        Code::Ldfmaxa => (1, true, false),
        Code::Ldfmaxl => (1, true, false),
        Code::Ldfmaxal => (1, true, false),
        Code::Ldfmin => (2, true, false),
        Code::Ldfmina => (2, true, false),
        Code::Ldfminl => (2, true, false),
        Code::Ldfminal => (2, true, false),
        Code::Ldfmaxnm => (3, true, false),
        Code::Ldfmaxnma => (3, true, false),
        Code::Ldfmaxnml => (3, true, false),
        Code::Ldfmaxnmal => (3, true, false),
        Code::Ldfminnm => (4, true, false),
        Code::Ldfminnma => (4, true, false),
        Code::Ldfminnml => (4, true, false),
        Code::Ldfminnmal => (4, true, false),
        Code::Stfadd => (0, false, false),
        Code::Stfaddl => (0, false, false),
        Code::Stfmax => (1, false, false),
        Code::Stfmaxl => (1, false, false),
        Code::Stfmin => (2, false, false),
        Code::Stfminl => (2, false, false),
        Code::Stfmaxnm => (3, false, false),
        Code::Stfmaxnml => (3, false, false),
        Code::Stfminnm => (4, false, false),
        Code::Stfminnml => (4, false, false),
        Code::Ldbfadd => (0, true, true),
        Code::Ldbfadda => (0, true, true),
        Code::Ldbfaddl => (0, true, true),
        Code::Ldbfaddal => (0, true, true),
        Code::Ldbfmax => (1, true, true),
        Code::Ldbfmaxa => (1, true, true),
        Code::Ldbfmaxl => (1, true, true),
        Code::Ldbfmaxal => (1, true, true),
        Code::Ldbfmin => (2, true, true),
        Code::Ldbfmina => (2, true, true),
        Code::Ldbfminl => (2, true, true),
        Code::Ldbfminal => (2, true, true),
        Code::Ldbfmaxnm => (3, true, true),
        Code::Ldbfmaxnma => (3, true, true),
        Code::Ldbfmaxnml => (3, true, true),
        Code::Ldbfmaxnmal => (3, true, true),
        Code::Ldbfminnm => (4, true, true),
        Code::Ldbfminnma => (4, true, true),
        Code::Ldbfminnml => (4, true, true),
        Code::Ldbfminnmal => (4, true, true),
        Code::Stbfadd => (0, false, true),
        Code::Stbfaddl => (0, false, true),
        Code::Stbfmax => (1, false, true),
        Code::Stbfmaxl => (1, false, true),
        Code::Stbfmin => (2, false, true),
        Code::Stbfminl => (2, false, true),
        Code::Stbfmaxnm => (3, false, true),
        Code::Stbfmaxnml => (3, false, true),
        Code::Stbfminnm => (4, false, true),
        Code::Stbfminnml => (4, false, true),
        _ => return None,
    };
    let farm64::Operand::Reg { reg, .. } = insn.op(0) else {
        return None;
    };
    let bits = reg.width_bits();
    if !matches!(bits, 16 | 32 | 64) || bfloat && bits != 16 {
        return None;
    };
    Some(Form {
        kind,
        load,
        bfloat,
        bits,
    })
}
#[cfg(feature = "arm64")]
pub fn supported(insn: &farm64::Instruction) -> bool {
    form(insn).is_some()
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let p = program(form(insn)?)?;
    let v = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
    Some(
        crate::arm64::programs::neon_vector_state::vector_overlap(p, &v, insn.mnemonic().name())
            .unwrap_or(p),
    )
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let f = form(insn)?;
    let mut o = Vec::new();
    for i in 0..insn.op_count() {
        let mut v = crate::arm64::decode::convert_operand(insn, i).ok()?;
        if let architectura_core::OperandView::Memory(ref mut m) = v {
            m.size_bits = f.bits;
        }
        o.push(v);
    }
    o.push(architectura_core::OperandView::Immediate(
        architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
    ));
    Some(o)
}
pub fn prototype_for(n: &str) -> Option<&'static SemProgram> {
    let (kind, load, bfloat) = match n {
        "LDFADD" => (0, true, false),
        "LDFADDA" => (0, true, false),
        "LDFADDL" => (0, true, false),
        "LDFADDAL" => (0, true, false),
        "LDFMAX" => (1, true, false),
        "LDFMAXA" => (1, true, false),
        "LDFMAXL" => (1, true, false),
        "LDFMAXAL" => (1, true, false),
        "LDFMIN" => (2, true, false),
        "LDFMINA" => (2, true, false),
        "LDFMINL" => (2, true, false),
        "LDFMINAL" => (2, true, false),
        "LDFMAXNM" => (3, true, false),
        "LDFMAXNMA" => (3, true, false),
        "LDFMAXNML" => (3, true, false),
        "LDFMAXNMAL" => (3, true, false),
        "LDFMINNM" => (4, true, false),
        "LDFMINNMA" => (4, true, false),
        "LDFMINNML" => (4, true, false),
        "LDFMINNMAL" => (4, true, false),
        "STFADD" => (0, false, false),
        "STFADDL" => (0, false, false),
        "STFMAX" => (1, false, false),
        "STFMAXL" => (1, false, false),
        "STFMIN" => (2, false, false),
        "STFMINL" => (2, false, false),
        "STFMAXNM" => (3, false, false),
        "STFMAXNML" => (3, false, false),
        "STFMINNM" => (4, false, false),
        "STFMINNML" => (4, false, false),
        "LDBFADD" => (0, true, true),
        "LDBFADDA" => (0, true, true),
        "LDBFADDL" => (0, true, true),
        "LDBFADDAL" => (0, true, true),
        "LDBFMAX" => (1, true, true),
        "LDBFMAXA" => (1, true, true),
        "LDBFMAXL" => (1, true, true),
        "LDBFMAXAL" => (1, true, true),
        "LDBFMIN" => (2, true, true),
        "LDBFMINA" => (2, true, true),
        "LDBFMINL" => (2, true, true),
        "LDBFMINAL" => (2, true, true),
        "LDBFMAXNM" => (3, true, true),
        "LDBFMAXNMA" => (3, true, true),
        "LDBFMAXNML" => (3, true, true),
        "LDBFMAXNMAL" => (3, true, true),
        "LDBFMINNM" => (4, true, true),
        "LDBFMINNMA" => (4, true, true),
        "LDBFMINNML" => (4, true, true),
        "LDBFMINNMAL" => (4, true, true),
        "STBFADD" => (0, false, true),
        "STBFADDL" => (0, false, true),
        "STBFMAX" => (1, false, true),
        "STBFMAXL" => (1, false, true),
        "STBFMIN" => (2, false, true),
        "STBFMINL" => (2, false, true),
        "STBFMAXNM" => (3, false, true),
        "STBFMAXNML" => (3, false, true),
        "STBFMINNM" => (4, false, true),
        "STBFMINNML" => (4, false, true),
        _ => return None,
    };
    program(Form {
        kind,
        load,
        bfloat,
        bits: if bfloat { 16 } else { 32 },
    })
}
/// The generated `semantics/arm64/bf_lsfe_atomic.asem` route for a form, e.g.
/// `LDFMAXNM.64` or `STBFADD.16`; acquire/release aliases share their base route.
fn program(f: Form) -> Option<&'static SemProgram> {
    crate::arm64::bfloat::Route::new()
        .push(if f.load { "LD" } else { "ST" })
        .push(if f.bfloat { "BF" } else { "F" })
        .push(["ADD", "MAX", "MIN", "MAXNM", "MINNM"][usize::from(f.kind)])
        .push(".")
        .number(f.bits.into())
        .lookup(crate::arm64::programs::bf_lsfe_atomic::program_for)
}
