//! SME2 quarter-tile outer products and the structured-sparsity *TMOPA
//! outer products. The semantics are authored in
//! `semantics/arm64/sme_mop4.asem`; this module only selects the generated
//! route for a decoded instruction.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::{Code, Operand};
    if let Operand::SmeTile { .. } = insn.op(0) {
        let sparse = matches!(
            (insn.op(1), insn.op(3)),
            (
                Operand::SveVecGroup {
                    arr: Some(_),
                    count: 2,
                    ..
                },
                Operand::Reg { lane: Some(_), .. }
            )
        );
        return sparse.then_some(match insn.code() {
            Code::SmeBftmopaHH => "BFTMOPA.hh",
            Code::SmeBftmopaSH => "BFTMOPA.sh",
            Code::SmeFtmopaHB => "FTMOPA.hb",
            Code::SmeFtmopaHH => "FTMOPA.hh",
            Code::SmeFtmopaSB => "FTMOPA.sb",
            Code::SmeFtmopaSH => "FTMOPA.sh",
            Code::SmeFtmopaSS => "FTMOPA.ss",
            Code::SmeStmopaSB => "STMOPA.sb",
            Code::SmeStmopaSH => "STMOPA.sh",
            Code::SmeSutmopaSB => "SUTMOPA.sb",
            Code::SmeUstmopaSB => "USTMOPA.sb",
            Code::SmeUtmopaSB => "UTMOPA.sb",
            Code::SmeUtmopaSH => "UTMOPA.sh",
            _ => return None,
        });
    }
    let Operand::Reg { arr: Some(_), .. } = insn.op(0) else {
        return None;
    };
    let first = match insn.op(1) {
        Operand::Reg { arr: Some(_), .. } => 1,
        Operand::SveVecGroup {
            arr: Some(_),
            count,
            ..
        } => count,
        _ => return None,
    };
    let second = match insn.op(2) {
        Operand::SveVecGroup { count, .. } => count,
        Operand::Reg { .. } => 1,
        _ => return None,
    };
    Some(match (insn.code(), first, second) {
        (Code::SmeBfmop4aHh, 1, 1) => "BFMOP4A.hh.1x1",
        (Code::SmeBfmop4aHh, 1, 2) => "BFMOP4A.hh.1x2",
        (Code::SmeBfmop4aHh, 2, 1) => "BFMOP4A.hh.2x1",
        (Code::SmeBfmop4aHh, 2, 2) => "BFMOP4A.hh.2x2",
        (Code::SmeBfmop4aS, 1, 1) => "BFMOP4A.sh.1x1",
        (Code::SmeBfmop4aS, 1, 2) => "BFMOP4A.sh.1x2",
        (Code::SmeBfmop4aS, 2, 1) => "BFMOP4A.sh.2x1",
        (Code::SmeBfmop4aS, 2, 2) => "BFMOP4A.sh.2x2",
        (Code::SmeBfmop4sHh, 1, 1) => "BFMOP4S.hh.1x1",
        (Code::SmeBfmop4sHh, 1, 2) => "BFMOP4S.hh.1x2",
        (Code::SmeBfmop4sHh, 2, 1) => "BFMOP4S.hh.2x1",
        (Code::SmeBfmop4sHh, 2, 2) => "BFMOP4S.hh.2x2",
        (Code::SmeBfmop4sS, 1, 1) => "BFMOP4S.sh.1x1",
        (Code::SmeBfmop4sS, 1, 2) => "BFMOP4S.sh.1x2",
        (Code::SmeBfmop4sS, 2, 1) => "BFMOP4S.sh.2x1",
        (Code::SmeBfmop4sS, 2, 2) => "BFMOP4S.sh.2x2",
        (Code::SmeFmop4aB, 1, 1) => "FMOP4A.sb.1x1",
        (Code::SmeFmop4aB, 1, 2) => "FMOP4A.sb.1x2",
        (Code::SmeFmop4aB, 2, 1) => "FMOP4A.sb.2x1",
        (Code::SmeFmop4aB, 2, 2) => "FMOP4A.sb.2x2",
        (Code::SmeFmop4aBh, 1, 1) => "FMOP4A.hb.1x1",
        (Code::SmeFmop4aBh, 1, 2) => "FMOP4A.hb.1x2",
        (Code::SmeFmop4aBh, 2, 1) => "FMOP4A.hb.2x1",
        (Code::SmeFmop4aBh, 2, 2) => "FMOP4A.hb.2x2",
        (Code::SmeFmop4aD, 1, 1) => "FMOP4A.dd.1x1",
        (Code::SmeFmop4aD, 1, 2) => "FMOP4A.dd.1x2",
        (Code::SmeFmop4aD, 2, 1) => "FMOP4A.dd.2x1",
        (Code::SmeFmop4aD, 2, 2) => "FMOP4A.dd.2x2",
        (Code::SmeFmop4aHh, 1, 1) => "FMOP4A.hh.1x1",
        (Code::SmeFmop4aHh, 1, 2) => "FMOP4A.hh.1x2",
        (Code::SmeFmop4aHh, 2, 1) => "FMOP4A.hh.2x1",
        (Code::SmeFmop4aHh, 2, 2) => "FMOP4A.hh.2x2",
        (Code::SmeFmop4aHs, 1, 1) => "FMOP4A.sh.1x1",
        (Code::SmeFmop4aHs, 1, 2) => "FMOP4A.sh.1x2",
        (Code::SmeFmop4aHs, 2, 1) => "FMOP4A.sh.2x1",
        (Code::SmeFmop4aHs, 2, 2) => "FMOP4A.sh.2x2",
        (Code::SmeFmop4aS, 1, 1) => "FMOP4A.ss.1x1",
        (Code::SmeFmop4aS, 1, 2) => "FMOP4A.ss.1x2",
        (Code::SmeFmop4aS, 2, 1) => "FMOP4A.ss.2x1",
        (Code::SmeFmop4aS, 2, 2) => "FMOP4A.ss.2x2",
        (Code::SmeFmop4sD, 1, 1) => "FMOP4S.dd.1x1",
        (Code::SmeFmop4sD, 1, 2) => "FMOP4S.dd.1x2",
        (Code::SmeFmop4sD, 2, 1) => "FMOP4S.dd.2x1",
        (Code::SmeFmop4sD, 2, 2) => "FMOP4S.dd.2x2",
        (Code::SmeFmop4sHh, 1, 1) => "FMOP4S.hh.1x1",
        (Code::SmeFmop4sHh, 1, 2) => "FMOP4S.hh.1x2",
        (Code::SmeFmop4sHh, 2, 1) => "FMOP4S.hh.2x1",
        (Code::SmeFmop4sHh, 2, 2) => "FMOP4S.hh.2x2",
        (Code::SmeFmop4sHs, 1, 1) => "FMOP4S.sh.1x1",
        (Code::SmeFmop4sHs, 1, 2) => "FMOP4S.sh.1x2",
        (Code::SmeFmop4sHs, 2, 1) => "FMOP4S.sh.2x1",
        (Code::SmeFmop4sHs, 2, 2) => "FMOP4S.sh.2x2",
        (Code::SmeFmop4sS, 1, 1) => "FMOP4S.ss.1x1",
        (Code::SmeFmop4sS, 1, 2) => "FMOP4S.ss.1x2",
        (Code::SmeFmop4sS, 2, 1) => "FMOP4S.ss.2x1",
        (Code::SmeFmop4sS, 2, 2) => "FMOP4S.ss.2x2",
        (Code::SmeSmop4aD, 1, 1) => "SMOP4A.dh.1x1",
        (Code::SmeSmop4aD, 1, 2) => "SMOP4A.dh.1x2",
        (Code::SmeSmop4aD, 2, 1) => "SMOP4A.dh.2x1",
        (Code::SmeSmop4aD, 2, 2) => "SMOP4A.dh.2x2",
        (Code::SmeSmop4aHs, 1, 1) => "SMOP4A.sh.1x1",
        (Code::SmeSmop4aHs, 1, 2) => "SMOP4A.sh.1x2",
        (Code::SmeSmop4aHs, 2, 1) => "SMOP4A.sh.2x1",
        (Code::SmeSmop4aHs, 2, 2) => "SMOP4A.sh.2x2",
        (Code::SmeSmop4aS, 1, 1) => "SMOP4A.sb.1x1",
        (Code::SmeSmop4aS, 1, 2) => "SMOP4A.sb.1x2",
        (Code::SmeSmop4aS, 2, 1) => "SMOP4A.sb.2x1",
        (Code::SmeSmop4aS, 2, 2) => "SMOP4A.sb.2x2",
        (Code::SmeSmop4sD, 1, 1) => "SMOP4S.dh.1x1",
        (Code::SmeSmop4sD, 1, 2) => "SMOP4S.dh.1x2",
        (Code::SmeSmop4sD, 2, 1) => "SMOP4S.dh.2x1",
        (Code::SmeSmop4sD, 2, 2) => "SMOP4S.dh.2x2",
        (Code::SmeSmop4sHs, 1, 1) => "SMOP4S.sh.1x1",
        (Code::SmeSmop4sHs, 1, 2) => "SMOP4S.sh.1x2",
        (Code::SmeSmop4sHs, 2, 1) => "SMOP4S.sh.2x1",
        (Code::SmeSmop4sHs, 2, 2) => "SMOP4S.sh.2x2",
        (Code::SmeSmop4sS, 1, 1) => "SMOP4S.sb.1x1",
        (Code::SmeSmop4sS, 1, 2) => "SMOP4S.sb.1x2",
        (Code::SmeSmop4sS, 2, 1) => "SMOP4S.sb.2x1",
        (Code::SmeSmop4sS, 2, 2) => "SMOP4S.sb.2x2",
        (Code::SmeSumop4aD, 1, 1) => "SUMOP4A.dh.1x1",
        (Code::SmeSumop4aD, 1, 2) => "SUMOP4A.dh.1x2",
        (Code::SmeSumop4aD, 2, 1) => "SUMOP4A.dh.2x1",
        (Code::SmeSumop4aD, 2, 2) => "SUMOP4A.dh.2x2",
        (Code::SmeSumop4aS, 1, 1) => "SUMOP4A.sb.1x1",
        (Code::SmeSumop4aS, 1, 2) => "SUMOP4A.sb.1x2",
        (Code::SmeSumop4aS, 2, 1) => "SUMOP4A.sb.2x1",
        (Code::SmeSumop4aS, 2, 2) => "SUMOP4A.sb.2x2",
        (Code::SmeSumop4sD, 1, 1) => "SUMOP4S.dh.1x1",
        (Code::SmeSumop4sD, 1, 2) => "SUMOP4S.dh.1x2",
        (Code::SmeSumop4sD, 2, 1) => "SUMOP4S.dh.2x1",
        (Code::SmeSumop4sD, 2, 2) => "SUMOP4S.dh.2x2",
        (Code::SmeSumop4sS, 1, 1) => "SUMOP4S.sb.1x1",
        (Code::SmeSumop4sS, 1, 2) => "SUMOP4S.sb.1x2",
        (Code::SmeSumop4sS, 2, 1) => "SUMOP4S.sb.2x1",
        (Code::SmeSumop4sS, 2, 2) => "SUMOP4S.sb.2x2",
        (Code::SmeUmop4aD, 1, 1) => "UMOP4A.dh.1x1",
        (Code::SmeUmop4aD, 1, 2) => "UMOP4A.dh.1x2",
        (Code::SmeUmop4aD, 2, 1) => "UMOP4A.dh.2x1",
        (Code::SmeUmop4aD, 2, 2) => "UMOP4A.dh.2x2",
        (Code::SmeUmop4aHs, 1, 1) => "UMOP4A.sh.1x1",
        (Code::SmeUmop4aHs, 1, 2) => "UMOP4A.sh.1x2",
        (Code::SmeUmop4aHs, 2, 1) => "UMOP4A.sh.2x1",
        (Code::SmeUmop4aHs, 2, 2) => "UMOP4A.sh.2x2",
        (Code::SmeUmop4aS, 1, 1) => "UMOP4A.sb.1x1",
        (Code::SmeUmop4aS, 1, 2) => "UMOP4A.sb.1x2",
        (Code::SmeUmop4aS, 2, 1) => "UMOP4A.sb.2x1",
        (Code::SmeUmop4aS, 2, 2) => "UMOP4A.sb.2x2",
        (Code::SmeUmop4sD, 1, 1) => "UMOP4S.dh.1x1",
        (Code::SmeUmop4sD, 1, 2) => "UMOP4S.dh.1x2",
        (Code::SmeUmop4sD, 2, 1) => "UMOP4S.dh.2x1",
        (Code::SmeUmop4sD, 2, 2) => "UMOP4S.dh.2x2",
        (Code::SmeUmop4sHs, 1, 1) => "UMOP4S.sh.1x1",
        (Code::SmeUmop4sHs, 1, 2) => "UMOP4S.sh.1x2",
        (Code::SmeUmop4sHs, 2, 1) => "UMOP4S.sh.2x1",
        (Code::SmeUmop4sHs, 2, 2) => "UMOP4S.sh.2x2",
        (Code::SmeUmop4sS, 1, 1) => "UMOP4S.sb.1x1",
        (Code::SmeUmop4sS, 1, 2) => "UMOP4S.sb.1x2",
        (Code::SmeUmop4sS, 2, 1) => "UMOP4S.sb.2x1",
        (Code::SmeUmop4sS, 2, 2) => "UMOP4S.sb.2x2",
        (Code::SmeUsmop4aD, 1, 1) => "USMOP4A.dh.1x1",
        (Code::SmeUsmop4aD, 1, 2) => "USMOP4A.dh.1x2",
        (Code::SmeUsmop4aD, 2, 1) => "USMOP4A.dh.2x1",
        (Code::SmeUsmop4aD, 2, 2) => "USMOP4A.dh.2x2",
        (Code::SmeUsmop4aS, 1, 1) => "USMOP4A.sb.1x1",
        (Code::SmeUsmop4aS, 1, 2) => "USMOP4A.sb.1x2",
        (Code::SmeUsmop4aS, 2, 1) => "USMOP4A.sb.2x1",
        (Code::SmeUsmop4aS, 2, 2) => "USMOP4A.sb.2x2",
        (Code::SmeUsmop4sD, 1, 1) => "USMOP4S.dh.1x1",
        (Code::SmeUsmop4sD, 1, 2) => "USMOP4S.dh.1x2",
        (Code::SmeUsmop4sD, 2, 1) => "USMOP4S.dh.2x1",
        (Code::SmeUsmop4sD, 2, 2) => "USMOP4S.dh.2x2",
        (Code::SmeUsmop4sS, 1, 1) => "USMOP4S.sb.1x1",
        (Code::SmeUsmop4sS, 1, 2) => "USMOP4S.sb.1x2",
        (Code::SmeUsmop4sS, 2, 1) => "USMOP4S.sb.2x1",
        (Code::SmeUsmop4sS, 2, 2) => "USMOP4S.sb.2x2",
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    route(insn)?;
    match insn.op(0) {
        farm64::Operand::Reg { arr: Some(arr), .. } => Some(arr.element_bits()),
        farm64::Operand::SmeTile { tile, .. } => match tile >> 4 {
            1 => Some(16),
            2 => Some(32),
            _ => None,
        },
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn tile_operand(insn: &farm64::Instruction) -> Option<u8> {
    route(insn)?;
    match insn.op(0) {
        farm64::Operand::Reg { reg, .. } => Some(reg.number()),
        farm64::Operand::SmeTile { tile, .. } => Some((tile & 0x0f) as u8),
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_mop4::program_for(route(insn)?)
}
/// Mnemonic-level prototypes: the single-register 32-bit-tile form.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_mop4::program_for(match name {
        "FTMOPA" => "FTMOPA.sh",
        "BFTMOPA" => "BFTMOPA.sh",
        "STMOPA" => "STMOPA.sb",
        "UTMOPA" => "UTMOPA.sb",
        "SUTMOPA" => "SUTMOPA.sb",
        "USTMOPA" => "USTMOPA.sb",
        "SMOP4A" => "SMOP4A.sb.1x1",
        "SMOP4S" => "SMOP4S.sb.1x1",
        "UMOP4A" => "UMOP4A.sb.1x1",
        "UMOP4S" => "UMOP4S.sb.1x1",
        "SUMOP4A" => "SUMOP4A.sb.1x1",
        "SUMOP4S" => "SUMOP4S.sb.1x1",
        "USMOP4A" => "USMOP4A.sb.1x1",
        "USMOP4S" => "USMOP4S.sb.1x1",
        "FMOP4A" => "FMOP4A.ss.1x1",
        "FMOP4S" => "FMOP4S.ss.1x1",
        "BFMOP4A" => "BFMOP4A.sh.1x1",
        "BFMOP4S" => "BFMOP4S.sh.1x1",
        _ => return None,
    })
}
