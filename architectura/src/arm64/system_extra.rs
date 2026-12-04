//! Guest-bound system state, transaction, timed-wait and GCS operations:
//! route selection and decoder operands. The semantics are
//! `semantics/arm64/sysptr_system_binding.asem`; complete encodings are
//! retained and pairs and explicit results remain typed.
use crate::arm64::programs::sysptr_system_binding as generated;
use architectura_core::SemProgram;
#[cfg(feature = "arm64")]
#[derive(Clone, Copy, PartialEq)]
enum Op {
    State,
    Read,
    ReadPair,
    WritePair,
    Start,
    Cancel,
    Hint,
    Range,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Op> {
    use farm64::Code;
    Some(match insn.code() {
        Code::Mrrs => Op::ReadPair,
        Code::Msrr | Code::Sysp | Code::Tlbip => Op::WritePair,
        Code::Tstart => Op::Start,
        Code::Tcancel => Op::Cancel,
        Code::Ttest | Code::Gcspopm | Code::Gcsss2 | Code::Chkfeat => Op::Read,
        Code::Tcommit
        | Code::Gcspushm
        | Code::Gcsss1
        | Code::Gcspushx
        | Code::Gcspopx
        | Code::Gcspopcx
        | Code::Gcsb
        | Code::Gcsstr
        | Code::Gcssttr => Op::State,
        Code::Wfet
        | Code::Wfit
        | Code::Tsb
        | Code::Stshh
        | Code::Shuh
        | Code::Stcph
        | Code::Dgh
        | Code::Clrbhb => Op::Hint,
        Code::RprfmReg => Op::Range,
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    if let Some(tlbi) = super::tlbi::Tlbi::from_word(insn.word())
        && tlbi.paired()
    {
        return generated::program_for("TLBIP");
    }
    form(insn)?;
    route(insn.mnemonic().name())
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let f = form(insn)?;
    let im = |n: u64, w| {
        architectura_core::OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(n, w).unwrap(),
        )
    };
    let mut source = Vec::new();
    let mut dest = Vec::new();
    for i in 0..insn.op_count() {
        match insn.op(i) {
            farm64::Operand::RegPair { first, second } => {
                let v = vec![
                    architectura_core::OperandView::Register(crate::arm64::decode::map_reg(first)),
                    architectura_core::OperandView::Register(crate::arm64::decode::map_reg(second)),
                ];
                if f == Op::ReadPair {
                    dest = v;
                } else {
                    source = v;
                }
            }
            farm64::Operand::Reg { reg, .. } => {
                let v =
                    architectura_core::OperandView::Register(crate::arm64::decode::map_reg(reg));
                if matches!(f, Op::Read | Op::Start) {
                    dest.push(v.clone());
                    if insn.code() == farm64::Code::Gcsss2 {
                        source.push(v);
                    }
                } else {
                    source.push(v);
                }
            }
            farm64::Operand::MemImm { base, .. } | farm64::Operand::MemExt { base, .. } => source
                .push(architectura_core::OperandView::Register(
                    crate::arm64::decode::map_reg(base),
                )),
            _ => {}
        }
    }
    if insn.code() == farm64::Code::Chkfeat {
        source.push(architectura_core::OperandView::Register(
            crate::arm64::regmap::gpr(16, 64),
        ));
        dest = source.clone();
    }
    if matches!(f, Op::Read | Op::Start) && dest.is_empty() {
        dest.push(architectura_core::OperandView::Register(
            crate::arm64::regmap::gpr(crate::arm64::regmap::XZR, 64),
        ));
    }
    while source.len() < 2 {
        source.push(im(0, 64));
    }
    while dest.len() < 2 {
        dest.push(architectura_core::OperandView::Register(
            crate::arm64::regmap::gpr(crate::arm64::regmap::XZR, 64),
        ));
    }
    let mut out = vec![
        im(insn.word().into(), 32),
        source[0].clone(),
        source[1].clone(),
        dest[0].clone(),
        dest[1].clone(),
    ];
    if f == Op::Range {
        let m = (0..insn.op_count()).find(|&i| {
            matches!(
                insn.op(i),
                farm64::Operand::MemImm { .. } | farm64::Operand::MemExt { .. }
            )
        })?;
        if let farm64::Operand::MemExt { index, .. } = insn.op(m) {
            out[1] = architectura_core::OperandView::Register(crate::arm64::decode::map_reg(index));
        }
        if let farm64::Operand::MemImm { base, .. } | farm64::Operand::MemExt { base, .. } =
            insn.op(m)
        {
            out[2] = architectura_core::OperandView::Register(crate::arm64::decode::map_reg(base));
        }
    }
    Some(out)
}
pub fn prototype_for(n: &str) -> Option<&'static SemProgram> {
    generated::program_for(n)
}
/// Every binding is keyed by its mnemonic.
#[cfg(feature = "arm64")]
fn route(name: &str) -> Option<&'static SemProgram> {
    const ROUTES: &[&str] = &[
        "MRRS", "MSRR", "SYSP", "TLBIP", "TSTART", "TCANCEL", "TTEST", "GCSPOPM", "GCSSS2",
        "CHKFEAT", "TCOMMIT", "GCSPUSHM", "GCSSS1", "GCSPUSHX", "GCSPOPX", "GCSPOPCX", "GCSB",
        "GCSSTR", "GCSSTTR", "WFET", "WFIT", "TSB", "STSHH", "SHUH", "STCPH", "DGH", "CLRBHB",
        "RPRFM",
    ];
    generated::program_for(
        ROUTES
            .iter()
            .find(|route| route.eq_ignore_ascii_case(name))?,
    )
}
