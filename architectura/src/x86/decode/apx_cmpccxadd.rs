//! CMPccXADD promoted to EVEX map 2.

use super::apx_alu::{decode_rm, evex_register, evex_v, format_memory, RmOperand};
use super::{
    apx_gpr_name, index_of, ApxInsn, DecoderCatalogEntry, DecoderOperandAccess, DecoderOperandKind,
    DecoderOperandProfile, DecoderOperandProfileEntry, IcedInsn, MAX_INSTRUCTION_BYTES,
};
use crate::x86::manifest::{X86_FEATURE_APX_F, X86_FEATURE_CMPCCXADD, X86_PROFILE_OTHER_EXTENSION};
use crate::x86::regmap;
use architectura_core::{
    Cond, DecoderFailure, DecoderFailureKind, EnabledFeatures, FlowClass, OperandView,
};

const CONDITIONS: [(&str, Cond); 16] = [
    ("CMPOXADD", Cond::Ovf),
    ("CMPNOXADD", Cond::NoOvf),
    ("CMPBXADD", Cond::ULt),
    ("CMPNBXADD", Cond::UGe),
    ("CMPZXADD", Cond::Eq),
    ("CMPNZXADD", Cond::Ne),
    ("CMPBEXADD", Cond::ULe),
    ("CMPNBEXADD", Cond::UGt),
    ("CMPSXADD", Cond::Neg),
    ("CMPNSXADD", Cond::Pos),
    ("CMPPXADD", Cond::ParityEven),
    ("CMPNPXADD", Cond::ParityOdd),
    ("CMPLXADD", Cond::SLt),
    ("CMPNLXADD", Cond::SGe),
    ("CMPLEXADD", Cond::SLe),
    ("CMPNLEXADD", Cond::SGt),
];

#[derive(Clone, Copy)]
pub(super) struct CmpccxaddForm {
    condition: u8,
    width: u16,
}

impl CmpccxaddForm {
    pub(super) const fn mnemonic(self) -> &'static str {
        CONDITIONS[self.condition as usize].0
    }

    pub(super) const fn semantic_row(self) -> &'static str {
        "APX_CMPCCXADD"
    }

    pub(super) const fn width(self) -> u16 {
        self.width
    }

    pub(super) const fn predicate(self) -> Option<Cond> {
        Some(CONDITIONS[self.condition as usize].1)
    }

    pub(super) fn decoder_name(self) -> String {
        let mnemonic = self.mnemonic();
        let width = self.width;
        format!("APX_{mnemonic}_M{width}_R{width}_R{width}")
    }

    fn catalog_entry(self) -> DecoderCatalogEntry {
        use DecoderOperandAccess::{Read, ReadWrite};
        use DecoderOperandKind::{Memory, Register};
        let operand = |kind, access| DecoderOperandProfileEntry {
            kind,
            bits: self.width,
            access,
            memory_index_width: None,
        };
        DecoderCatalogEntry {
            encoding: self.decoder_name(),
            mnemonic: self.mnemonic().to_owned(),
            mode16: false,
            mode32: false,
            mode64: true,
            profiles: vec![X86_PROFILE_OTHER_EXTENSION],
            flow: FlowClass::Sequential,
            semantic_index: index_of(self.semantic_row()),
            unmodelled: None,
            operand_profiles: vec![DecoderOperandProfile {
                operands: vec![
                    operand(Memory, ReadWrite),
                    operand(Register, ReadWrite),
                    operand(Register, Read),
                ],
                dominant_width: self.width,
                has_predicate: true,
                vector_shape: None,
                has_write_mask: false,
            }],
        }
    }
}

pub(super) fn catalog() -> impl Iterator<Item = DecoderCatalogEntry> {
    (0..16).flat_map(|condition| {
        [32, 64]
            .into_iter()
            .map(move |width| CmpccxaddForm { condition, width }.catalog_entry())
    })
}

#[derive(Clone, Copy)]
pub(super) struct CmpccxaddInsn {
    form: CmpccxaddForm,
    rm: RmOperand,
    comparand: u8,
    addend: u8,
    address_bits: u16,
}

impl CmpccxaddInsn {
    pub(super) const fn form(self) -> CmpccxaddForm {
        self.form
    }

    pub(super) const fn address_bits(self) -> u16 {
        self.address_bits
    }

    pub(super) fn operand(self, index: usize) -> OperandView {
        let width = self.form.width;
        match index {
            0 => self.rm.operand(width),
            1 => OperandView::Register(regmap::gpr(u32::from(self.comparand), width)),
            2 => OperandView::Register(regmap::gpr(u32::from(self.addend), width)),
            _ => unreachable!("CMPccXADD has three operands"),
        }
    }

    pub(super) fn disassembly(self) -> String {
        let OperandView::Memory(memory) = self.operand(0) else {
            unreachable!("CMPccXADD requires a memory destination")
        };
        let mnemonic = self.form.mnemonic().to_ascii_lowercase();
        let width = self.form.width;
        let comparand = apx_gpr_name(self.comparand, width);
        let addend = apx_gpr_name(self.addend, width);
        format!("{mnemonic} {},{comparand},{addend}", format_memory(memory))
    }
}

/// Intel APX rev. 9 §6.17 and Table 4.10.
pub(super) fn decode(
    bytes: &[u8],
    address: u64,
    features: &EnabledFeatures,
    prefixes: &[u8],
    rest: &[u8],
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let [0x62, p0, p1, p2, opcode @ 0xe0..=0xef, ..] = *rest else {
        return None;
    };
    if p0 & 7 != 2 || p1 & 3 != 1 {
        return None;
    }
    let incomplete = || {
        let kind = if bytes.len() < MAX_INSTRUCTION_BYTES {
            DecoderFailureKind::TruncatedInput
        } else {
            DecoderFailureKind::InvalidEncoding
        };
        Some(Err(DecoderFailure::new(kind, address, bytes.len())))
    };
    let Some(&modrm) = rest.get(5) else {
        return incomplete();
    };
    let head_len = prefixes.len() + 6;
    if head_len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    // V4 extends the addend. Every other bit of the last payload byte is reserved.
    if p2 & !8 != 0
        || modrm >> 6 == 3
        || prefixes
            .iter()
            .any(|&byte| matches!(byte, 0x40..=0x4f | 0x66 | 0xf0 | 0xf2 | 0xf3))
    {
        return Some(Ok(IcedInsn::undefined_opcode(address, head_len, 64, bytes)));
    }

    let width = if p1 & 0x80 == 0 { 32 } else { 64 };
    let address_bits = if prefixes.contains(&0x67) { 32 } else { 64 };
    let mut remaining = &rest[6..];
    let Some((mut rm, ip_relative)) =
        decode_rm(p0, p1, modrm, prefixes, address_bits, width, &mut remaining)
    else {
        return incomplete();
    };
    let len = bytes.len() - remaining.len();
    if len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    if !features.contains(X86_FEATURE_APX_F) || !features.contains(X86_FEATURE_CMPCCXADD) {
        return Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    }
    if ip_relative {
        rm.resolve_ip_relative(address.wrapping_add(len as u64), address_bits);
    }
    let insn = CmpccxaddInsn {
        form: CmpccxaddForm {
            condition: opcode & 0xf,
            width,
        },
        rm,
        comparand: evex_register(p0, modrm),
        addend: evex_v(p1, p2),
        address_bits,
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(ApxInsn::Cmpccxadd(insn)),
    )))
}
