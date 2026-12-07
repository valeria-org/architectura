//! Explicit bindings for remaining system and exception state operations:
//! route selection and decoder operands. The semantics are
//! `semantics/arm64/sysptr_system_state.asem`; architectural state,
//! privilege, fault and ordering behavior are supplied by a guest adapter.
use crate::arm64::programs::sysptr_system_state as generated;
use architectura_core::SemProgram;

/// SYS op1=3, CRn=7, CRm=4, op2=1; Rt is the logical address operand.
#[cfg(feature = "arm64")]
pub(crate) const fn is_dc_zva(word: u32) -> bool {
    word & !31 == 0xd50b_7420
}

#[cfg(feature = "arm64")]
#[derive(Clone, Copy)]
enum Op {
    State,
    Read,
    Return,
    Debug,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Op> {
    use farm64::Code;
    if matches!(insn.mnemonic().name(), "ssbb" | "pssbb") && insn.code() == Code::Dsb {
        return Some(Op::State);
    }
    Some(match insn.code() {
        Code::Sys | Code::Bti | Code::Sb => Op::State,
        Code::Sysl => Op::Read,
        Code::Eret | Code::Drps => Op::Return,
        Code::Dcps1 | Code::Dcps2 | Code::Dcps3 => Op::Debug,
        _ => return None,
    })
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    if super::tlbi::Tlbi::from_word(insn.word()).is_some_and(|tlbi| !tlbi.paired()) {
        return generated::program_for("TLBI");
    }
    form(insn)?;
    if is_dc_zva(insn.word()) {
        return generated::program_for("DC.zva");
    }
    route(insn.mnemonic().name())
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let op = form(insn)?;
    let immediate = |value: u64, bits| {
        architectura_core::OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(value, bits)
                .expect("encoded system immediate"),
        )
    };
    let mut out = vec![immediate(insn.word().into(), 32)];
    let source = if let Some(tlbi) = super::tlbi::Tlbi::from_word(insn.word()) {
        // The entire-TLB selectors can consume a domain ID in Xt under
        // FEAT_TLBID even if the decoder omits the register from its syntax.
        use super::tlbi::Operation;
        (tlbi.operation() != Operation::GptAll).then(|| {
            let rt = if tlbi.rt() == 31 {
                super::regmap::XZR
            } else {
                u32::from(tlbi.rt())
            };
            architectura_core::OperandView::Register(super::regmap::gpr(rt, 64))
        })
    } else if matches!(op, Op::State) && insn.code() == farm64::Code::Sys {
        (0..insn.op_count()).rev().find_map(|i| match insn.op(i) {
            farm64::Operand::Reg { reg, .. } => Some(architectura_core::OperandView::Register(
                crate::arm64::decode::map_reg(reg),
            )),
            _ => None,
        })
    } else {
        None
    };
    out.push(source.unwrap_or_else(|| immediate(0, 64)));
    if matches!(op, Op::Read) {
        let farm64::Operand::Reg { reg, .. } = insn.op(0) else {
            return None;
        };
        out.push(architectura_core::OperandView::Register(
            crate::arm64::decode::map_reg(reg),
        ));
    }
    Some(out)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    match name {
        "SYS" | "BTI" | "SB" | "IC" | "DC" | "AT" | "TLBI" | "CFP" | "CPP" | "DVP" | "SYSL"
        | "ERET" | "DRPS" | "DCPS1" | "DCPS2" | "DCPS3" => generated::program_for(name),
        _ => None,
    }
}
/// Every binding is keyed by its (alias) mnemonic.
#[cfg(feature = "arm64")]
fn route(name: &str) -> Option<&'static SemProgram> {
    const ROUTES: &[&str] = &[
        "SYS", "APAS", "AT", "BRB", "CFP", "COSP", "CPP", "DC", "DVP", "GIC", "GSB", "IC", "MLBI",
        "PLBI", "TLBI", "TRCIT", "BTI", "SB", "SSBB", "PSSBB", "SYSL", "GICR", "ERET", "DRPS",
        "DCPS1", "DCPS2", "DCPS3",
    ];
    generated::program_for(
        ROUTES
            .iter()
            .find(|route| route.eq_ignore_ascii_case(name))?,
    )
}
