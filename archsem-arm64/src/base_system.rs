//! Explicit bindings for remaining system and exception state operations:
//! route selection and decoder operands. The semantics are
//! `semantics/arm64/sysptr_system_state.asem`; architectural state,
//! privilege, fault and ordering behavior are supplied by a guest adapter.
use crate::programs::sysptr_system_state as generated;
use archsem_core::SemProgram;
#[cfg(feature = "farm64")]
#[derive(Clone, Copy)]
enum Op {
    State,
    Read,
    Return,
    Debug,
}
#[cfg(feature = "farm64")]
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
#[cfg(feature = "farm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    form(insn)?;
    route(insn.mnemonic().name())
}
#[cfg(feature = "farm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<archsem_core::OperandView>> {
    let op = form(insn)?;
    let immediate = |value: u64, bits| {
        archsem_core::OperandView::Immediate(
            archsem_core::DecodedImmediate::try_from_u64(value, bits)
                .expect("encoded system immediate"),
        )
    };
    let mut out = vec![immediate(insn.word().into(), 32)];
    let source = if matches!(op, Op::State) && insn.code() == farm64::Code::Sys {
        (0..insn.op_count()).rev().find_map(|i| match insn.op(i) {
            farm64::Operand::Reg { reg, .. } => Some(archsem_core::OperandView::Register(
                crate::decode::map_reg(reg),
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
        out.push(archsem_core::OperandView::Register(crate::decode::map_reg(
            reg,
        )));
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
#[cfg(feature = "farm64")]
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
