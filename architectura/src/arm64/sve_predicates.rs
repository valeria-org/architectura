//! SVE predicate logic, selection, testing and first/next generation: route
//! selection only; the semantics are authored in
//! `semantics/arm64/sve_pred_logic.asem`.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<&'static str> {
    use farm64::Code;
    let name = insn.mnemonic().name();
    let word = insn.word();
    Some(match insn.code() {
        Code::SvePredLogical => {
            let flags = word & (1 << 22) != 0;
            if insn.op_count() == 2 {
                if flags {
                    "MOVS.p"
                } else {
                    "MOV.p"
                }
            } else if insn.op_count() == 3 {
                match (name.starts_with("not"), flags) {
                    (true, false) => "NOT",
                    (true, true) => "NOTS",
                    (false, false) => "MOV.z",
                    (false, true) => "MOVS.z",
                }
            } else {
                let selector = ((word >> 23) & 1) << 2 | ((word >> 9) & 1) << 1 | ((word >> 4) & 1);
                match (selector, flags) {
                    (0, false) => "AND",
                    (0, true) => "ANDS",
                    (1, false) => "BIC",
                    (1, true) => "BICS",
                    (2, false) => "EOR",
                    (2, true) => "EORS",
                    (4, false) => "ORR",
                    (4, true) => "ORRS",
                    (5, false) => "ORN",
                    (5, true) => "ORNS",
                    (6, false) => "NOR",
                    (6, true) => "NORS",
                    (7, false) => "NAND",
                    (7, true) => "NANDS",
                    _ => return None,
                }
            }
        }
        Code::SveSelPred => {
            if insn.op_count() == 3 {
                "MOV.m"
            } else {
                "SEL"
            }
        }
        Code::SvePtest => "PTEST",
        Code::SvePfirst => "PFIRST",
        Code::SvePnext => "PNEXT",
        Code::SveZipUzpTrnPpp => match name {
            "zip1" => "ZIP1",
            "zip2" => "ZIP2",
            "uzp1" => "UZP1",
            "uzp2" => "UZP2",
            "trn1" => "TRN1",
            "trn2" => "TRN2",
            _ => return None,
        },
        Code::SveRevP => "REV",
        Code::SvePunpk => {
            if name == "punpkhi" {
                "PUNPKHI"
            } else {
                "PUNPKLO"
            }
        }
        Code::SveBrkPred | Code::SveBrkpPred => {
            let merging = matches!(
                insn.op(1),
                farm64::Operand::Reg {
                    pred: Some(farm64::PredQual::Merging),
                    ..
                }
            );
            match (name, merging) {
                ("brka", false) => "BRKA",
                ("brka", true) => "BRKA.m",
                ("brkas", _) => "BRKAS",
                ("brkb", false) => "BRKB",
                ("brkb", true) => "BRKB.m",
                ("brkbs", _) => "BRKBS",
                ("brkpa", _) => "BRKPA",
                ("brkpas", _) => "BRKPAS",
                ("brkpb", _) => "BRKPB",
                ("brkpbs", _) => "BRKPBS",
                _ => return None,
            }
        }
        Code::SveBrkn => {
            if name.ends_with('s') {
                "BRKNS"
            } else {
                "BRKN"
            }
        }
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_pred_logic::program_for(route(insn)?)
}
pub fn prototype_for(mnemonic: &str) -> Option<&'static SemProgram> {
    let route = match mnemonic {
        "MOVS" => "MOVS.z",
        "NOTS" | "EORS" | "NOR" | "NORS" | "NAND" | "NANDS" | "ORRS" | "ORNS" | "PTEST"
        | "PFIRST" | "PNEXT" | "SEL" | "PUNPKHI" | "PUNPKLO" | "BRKA" | "BRKAS" | "BRKB"
        | "BRKBS" | "BRKPA" | "BRKPAS" | "BRKPB" | "BRKPBS" | "BRKN" | "BRKNS" => mnemonic,
        _ => return None,
    };
    crate::arm64::programs::sve_pred_logic::program_for(route)
}
