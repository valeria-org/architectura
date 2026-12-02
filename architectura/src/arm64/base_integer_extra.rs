//! Scalar CSSC `CNT`/`CTZ` and FEAT_CMPBR compare-and-branch route selection.
//! The semantics are `semantics/arm64/sysptr_cssc_cmpbr.asem`.
use crate::arm64::programs::sysptr_cssc_cmpbr as generated;
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    use farm64::Code;
    let bits = match insn.code() {
        Code::Cnt32 => return generated::program_for("CNT.gpr32"),
        Code::Cnt64 => return generated::program_for("CNT.gpr64"),
        Code::Ctz32 => return generated::program_for("CTZ.gpr32"),
        Code::Ctz64 => return generated::program_for("CTZ.gpr64"),
        Code::Cbgt
        | Code::Cbge
        | Code::Cbhi
        | Code::Cbhs
        | Code::Cbeq
        | Code::Cbne
        | Code::Cblt
        | Code::Cblo => {
            if insn.word() >> 31 != 0 {
                64
            } else {
                32
            }
        }
        Code::Cbbgt | Code::Cbbge | Code::Cbbhi | Code::Cbbhs | Code::Cbbeq | Code::Cbbne => 8,
        Code::Cbhgt | Code::Cbhge | Code::Cbhhi | Code::Cbhhs | Code::Cbheq | Code::Cbhne => 16,
        _ => return None,
    };
    generated::program_for(compare_branch_route(insn.mnemonic().name(), bits)?)
}

pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    match name {
        "CTZ" => generated::program_for("CTZ.gpr64"),
        "CBGT" | "CBGE" | "CBHI" | "CBHS" | "CBEQ" | "CBNE" | "CBLT" | "CBLO" | "CBBGT"
        | "CBBGE" | "CBBHI" | "CBBHS" | "CBBEQ" | "CBBNE" | "CBHGT" | "CBHGE" | "CBHHI"
        | "CBHHS" | "CBHEQ" | "CBHNE" => generated::program_for(compare_branch_route(name, 64)?),
        _ => None,
    }
}

/// The condition is the mnemonic's suffix (`CB<cc>`, `CBB<cc>`, `CBH<cc>`);
/// any other suffix is the unsigned lower-than comparison.
fn compare_branch_route(name: &str, bits: u16) -> Option<&'static str> {
    let suffix = name.get(name.len().checked_sub(2)?..)?;
    let condition = ["GT", "GE", "HI", "HS", "EQ", "NE", "LT"]
        .into_iter()
        .find(|condition| suffix.eq_ignore_ascii_case(condition))
        .unwrap_or("LO");
    Some(match (condition, bits) {
        ("GT", 8) => "CB.gt.8",
        ("GT", 16) => "CB.gt.16",
        ("GT", 32) => "CB.gt.32",
        ("GT", 64) => "CB.gt.64",
        ("GE", 8) => "CB.ge.8",
        ("GE", 16) => "CB.ge.16",
        ("GE", 32) => "CB.ge.32",
        ("GE", 64) => "CB.ge.64",
        ("HI", 8) => "CB.hi.8",
        ("HI", 16) => "CB.hi.16",
        ("HI", 32) => "CB.hi.32",
        ("HI", 64) => "CB.hi.64",
        ("HS", 8) => "CB.hs.8",
        ("HS", 16) => "CB.hs.16",
        ("HS", 32) => "CB.hs.32",
        ("HS", 64) => "CB.hs.64",
        ("EQ", 8) => "CB.eq.8",
        ("EQ", 16) => "CB.eq.16",
        ("EQ", 32) => "CB.eq.32",
        ("EQ", 64) => "CB.eq.64",
        ("NE", 8) => "CB.ne.8",
        ("NE", 16) => "CB.ne.16",
        ("NE", 32) => "CB.ne.32",
        ("NE", 64) => "CB.ne.64",
        ("LT", 32) => "CB.lt.32",
        ("LT", 64) => "CB.lt.64",
        ("LO", 32) => "CB.lo.32",
        ("LO", 64) => "CB.lo.64",
        _ => return None,
    })
}
