//! SVE integer comparisons and WHILE predicate generation: route selection
//! only; the semantics are authored in `semantics/arm64/sve_pred_compare.asem`.
use architectura_core::SemProgram;

/// Routes of one condition code: vector, wide and immediate CMP<cc>, WHILE<cc>.
fn condition_routes(cc: &str) -> Option<[&'static str; 4]> {
    Some(match cc {
        "eq" => ["CMPEQ", "CMPEQ.wide", "CMPEQ.imm", "WHILEEQ"],
        "ne" => ["CMPNE", "CMPNE.wide", "CMPNE.imm", "WHILENE"],
        "ge" => ["CMPGE", "CMPGE.wide", "CMPGE.imm", "WHILEGE"],
        "gt" => ["CMPGT", "CMPGT.wide", "CMPGT.imm", "WHILEGT"],
        "le" => ["CMPLE", "CMPLE.wide", "CMPLE.imm", "WHILELE"],
        "lt" => ["CMPLT", "CMPLT.wide", "CMPLT.imm", "WHILELT"],
        "hs" => ["CMPHS", "CMPHS.wide", "CMPHS.imm", "WHILEHS"],
        "hi" => ["CMPHI", "CMPHI.wide", "CMPHI.imm", "WHILEHI"],
        "lo" => ["CMPLO", "CMPLO.wide", "CMPLO.imm", "WHILELO"],
        "ls" => ["CMPLS", "CMPLS.wide", "CMPLS.imm", "WHILELS"],
        _ => return None,
    })
}
/// `kind`: 0 vector compare, 1 wide, 2 immediate (WHILE ignores it).
fn named_route(name: &str, kind: usize) -> Option<&'static str> {
    Some(match name {
        "whilerw" => "WHILERW",
        "whilewr" => "WHILEWR",
        "match" => "MATCH",
        "nmatch" => "NMATCH",
        _ => {
            if let Some(cc) = name.strip_prefix("cmp") {
                condition_routes(cc)?[kind]
            } else {
                condition_routes(name.strip_prefix("while")?)?[3]
            }
        }
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    use farm64::Code;
    let kind = match insn.code() {
        Code::SveCmpVec | Code::SveCmpZz | Code::SveMatch | Code::SveWhile | Code::SveWhileRw => 0,
        Code::SveCmpWide | Code::SveCmpZw => 1,
        Code::SveCmpUImm | Code::SveCmpZi => 2,
        _ => return None,
    };
    crate::arm64::programs::sve_pred_compare::program_for(named_route(
        insn.mnemonic().name(),
        kind,
    )?)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_pred_compare::program_for(named_route(
        &name.to_ascii_lowercase(),
        0,
    )?)
}
