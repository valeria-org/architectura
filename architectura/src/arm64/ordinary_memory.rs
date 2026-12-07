//! Additional semantic inputs for the register-based scalar and pair transfers.
use architectura_core::{DecodedImmediate, InsnView, OperandView, ValidatedInsn, Writeback};

pub(crate) fn structured_writeback_operands(
    entry: &str,
    insn: &ValidatedInsn,
) -> Option<[OperandView; 2]> {
    if !matches!(
        entry,
        "LD1"
            | "LD2"
            | "LD3"
            | "LD4"
            | "LD1R"
            | "LD2R"
            | "LD3R"
            | "LD4R"
            | "ST1"
            | "ST2"
            | "ST3"
            | "ST4"
    ) || !matches!(insn.operand_count(), 2 | 3)
    {
        return None;
    }
    let OperandView::Memory(memory) = insn.operand(1) else {
        return None;
    };
    let delta = match memory.writeback {
        Writeback::Post => OperandView::Immediate(
            DecodedImmediate::try_from_u64(memory.displacement as u64, 64).unwrap(),
        ),
        Writeback::PostRegister(index) => OperandView::Register(index),
        Writeback::None | Writeback::Pre => return None,
    };
    Some([delta, OperandView::Register(memory.base?)])
}

pub(crate) const SP: u8 = 1;
pub(crate) const SIMD: u8 = 2;
pub(crate) const POST_INDEX: u8 = 4;
pub(crate) const DIRECT: u8 = 8;

/// Arm reserves the high hint types except for the optional immediate-form IR.
pub(crate) fn unallocated_prefetch(entry: &str, insn: &ValidatedInsn) -> bool {
    if !matches!(entry, "PRFM" | "PRFUM") || insn.operand_count() != 2 {
        return false;
    }
    let OperandView::Immediate(hint) = insn.operand(0) else {
        return false;
    };
    match hint.try_u64() {
        Ok(24) => {
            entry != "PRFM"
                || !insn.aarch64_prefetch_ir_enabled()
                || !matches!(insn.operand(1), OperandView::Memory(memory) if memory.index.is_none())
        }
        Ok(25..=31) => true,
        _ => false,
    }
}

pub(crate) fn address_form(entry: &str) -> Option<(usize, bool)> {
    Some(match entry {
        "LDR" | "LDRB" | "LDRH" | "LDRSB" | "LDRSH" | "LDRSW" | "LDUR" | "LDURB" | "LDURH"
        | "LDURSB" | "LDURSH" | "LDURSW" | "STR" | "STRB" | "STRH" | "STUR" | "STURB" | "STURH" => {
            (1, false)
        }
        "LDP" | "LDNP" | "LDPSW" | "STP" | "STNP" => (2, false),
        "LDAR" | "LDARB" | "LDARH" | "LDAPR" | "LDAPRB" | "LDAPRH" | "STLRB" | "STLRH"
        | "LDLAR" | "LDLARB" | "LDLARH" | "STLLR" | "STLLRB" | "STLLRH" => (1, true),
        "STLR" | "LDAPUR" | "LDAPURB" | "LDAPURH" | "LDAPURSB" | "LDAPURSH" | "LDAPURSW"
        | "STLUR" | "STLURB" | "STLURH" => (1, false),
        _ => return None,
    })
}

pub(crate) fn address_operands(entry: &str, insn: &ValidatedInsn) -> Option<[OperandView; 3]> {
    let (memory, base_only) = address_form(entry)?;
    if insn.operand_count() != memory + 1 {
        return None;
    }
    let OperandView::Register(data) = insn.operand(0) else {
        return None;
    };
    if !matches!(data.bits, 8 | 16 | 32 | 64 | 128) {
        return None;
    }
    let OperandView::Memory(memory) = insn.operand(memory) else {
        return None;
    };
    if memory.base.is_some_and(|base| base.bits != 64)
        || memory.index.is_some_and(|(index, _)| index.bits > 64)
    {
        return None;
    }
    let sp = memory
        .base
        .is_some_and(|base| base == super::regmap::gpr(31, 64));
    let simd = data.id.arch == super::regmap::ARCH
        && (super::regmap::VEC_BASE..super::regmap::VEC_BASE + 32).contains(&data.id.cid);
    let direct = memory.base.is_none() || base_only && matches!(memory.writeback, Writeback::None);
    let postindex = match memory.writeback {
        Writeback::None | Writeback::Pre => false,
        Writeback::Post => true,
        _ => return None,
    };
    let flags = (u8::from(sp) * SP)
        | (u8::from(simd) * SIMD)
        | (u8::from(postindex) * POST_INDEX)
        | (u8::from(direct) * DIRECT);
    let offset = if postindex {
        memory.displacement as u64
    } else {
        0
    };
    let writeback = if matches!(memory.writeback, Writeback::None) {
        architectura_core::RegisterDesc::physical(super::regmap::XZR, super::regmap::ARCH, 64)
    } else {
        memory.base?
    };
    Some([
        OperandView::Immediate(DecodedImmediate::try_from_u64(u64::from(flags), 4).unwrap()),
        OperandView::Immediate(DecodedImmediate::try_from_u64(offset, 64).unwrap()),
        OperandView::Register(writeback),
    ])
}
