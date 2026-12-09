//! Intel APX EVEX map-1 opmask transfers.

use super::apx_alu::{decode_rm, evex_register, evex_v, format_memory, RmOperand};
use super::{
    apx_gpr_name, index_of, ApxInsn, DecoderCatalogEntry, DecoderOperandAccess, DecoderOperandKind,
    DecoderOperandProfile, DecoderOperandProfileEntry, IcedInsn, MAX_INSTRUCTION_BYTES,
};
use crate::x86::manifest::{
    X86_FEATURE_APX_F, X86_FEATURE_AVX10_1, X86_FEATURE_AVX512BW, X86_FEATURE_AVX512DQ,
    X86_FEATURE_AVX512F, X86_PROFILE_AVX512, X86_PROFILE_OTHER_EXTENSION,
};
use crate::x86::regmap;
use architectura_core::{
    DecodeFeature, DecoderFailure, DecoderFailureKind, EnabledFeatures, FlowClass, OperandView,
    RegisterDesc,
};

#[derive(Clone, Copy)]
enum Size {
    Byte,
    Word,
    Dword,
    Qword,
}

impl Size {
    const ALL: [Self; 4] = [Self::Byte, Self::Word, Self::Dword, Self::Qword];

    const fn decode(gpr: bool, w: bool, pp: u8) -> Option<Self> {
        Some(match (gpr, w, pp) {
            (_, false, 1) => Self::Byte,
            (_, false, 0) => Self::Word,
            (false, true, 1) | (true, false, 3) => Self::Dword,
            (false, true, 0) | (true, true, 3) => Self::Qword,
            _ => return None,
        })
    }

    const fn width(self) -> u16 {
        match self {
            Self::Byte => 8,
            Self::Word => 16,
            Self::Dword => 32,
            Self::Qword => 64,
        }
    }

    const fn gpr_bits(self) -> u16 {
        match self {
            Self::Qword => 64,
            _ => 32,
        }
    }

    const fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::Byte => ("KMOVB", "APX_KMOVB"),
            Self::Word => ("KMOVW", "APX_KMOVW"),
            Self::Dword => ("KMOVD", "APX_KMOVD"),
            Self::Qword => ("KMOVQ", "APX_KMOVQ"),
        }
    }

    const fn avx512_feature(self) -> DecodeFeature {
        match self {
            Self::Byte => X86_FEATURE_AVX512DQ,
            Self::Word => X86_FEATURE_AVX512F,
            Self::Dword | Self::Qword => X86_FEATURE_AVX512BW,
        }
    }
}

#[derive(Clone, Copy)]
enum Operands {
    MaskMask,
    MaskMemory,
    MemoryMask,
    MaskGpr,
    GprMask,
}

impl Operands {
    const ALL: [Self; 5] = [
        Self::MaskMask,
        Self::MaskMemory,
        Self::MemoryMask,
        Self::MaskGpr,
        Self::GprMask,
    ];

    const fn decode(opcode: u8, register_form: bool) -> Option<Self> {
        Some(match (opcode, register_form) {
            (0x90, true) => Self::MaskMask,
            (0x90, false) => Self::MaskMemory,
            (0x91, false) => Self::MemoryMask,
            (0x92, true) => Self::MaskGpr,
            (0x93, true) => Self::GprMask,
            _ => return None,
        })
    }

    const fn suffix(self) -> &'static str {
        match self {
            Self::MaskMask => "KK",
            Self::MaskMemory => "KM",
            Self::MemoryMask => "MK",
            Self::MaskGpr => "KR",
            Self::GprMask => "RK",
        }
    }

    const fn register_operand(self) -> usize {
        match self {
            Self::MemoryMask => 1,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct KmovForm {
    size: Size,
    operands: Operands,
}

impl KmovForm {
    pub(super) const fn mnemonic(self) -> &'static str {
        self.size.names().0
    }

    pub(super) const fn semantic_row(self) -> &'static str {
        self.size.names().1
    }

    pub(super) const fn width(self) -> u16 {
        self.size.width()
    }

    pub(super) fn decoder_name(self) -> String {
        format!("{}_{}", self.semantic_row(), self.operands.suffix())
    }

    fn catalog_entry(self) -> DecoderCatalogEntry {
        use DecoderOperandAccess::{Read, Write};
        use DecoderOperandKind::{Memory, Register};
        let mask = (Register, 64);
        let gpr = (Register, self.size.gpr_bits());
        let mem = (Memory, self.width());
        let (destination, source) = match self.operands {
            Operands::MaskMask => (mask, mask),
            Operands::MaskMemory => (mask, mem),
            Operands::MemoryMask => (mem, mask),
            Operands::MaskGpr => (mask, gpr),
            Operands::GprMask => (gpr, mask),
        };
        let operand = |(kind, bits), access| DecoderOperandProfileEntry {
            kind,
            bits,
            access,
            memory_index_width: None,
        };
        DecoderCatalogEntry {
            encoding: self.decoder_name(),
            mnemonic: self.mnemonic().to_owned(),
            mode16: false,
            mode32: false,
            mode64: true,
            profiles: vec![X86_PROFILE_AVX512, X86_PROFILE_OTHER_EXTENSION],
            flow: FlowClass::Sequential,
            semantic_index: index_of(self.semantic_row()),
            unmodelled: None,
            operand_profiles: vec![DecoderOperandProfile {
                operands: vec![operand(destination, Write), operand(source, Read)],
                dominant_width: self.width(),
                has_predicate: false,
                vector_shape: None,
                has_write_mask: false,
            }],
        }
    }
}

pub(super) fn catalog() -> impl Iterator<Item = DecoderCatalogEntry> {
    Size::ALL.into_iter().flat_map(|size| {
        Operands::ALL
            .into_iter()
            .map(move |operands| KmovForm { size, operands }.catalog_entry())
    })
}

#[derive(Clone, Copy)]
pub(super) struct KmovInsn {
    form: KmovForm,
    rm: RmOperand,
    register: u8,
    address_bits: u16,
}

impl KmovInsn {
    pub(super) const fn form(self) -> KmovForm {
        self.form
    }

    pub(super) const fn address_bits(self) -> u16 {
        self.address_bits
    }

    pub(super) fn operand(self, index: usize) -> OperandView {
        let mask = |id| {
            OperandView::Register(RegisterDesc::physical(
                regmap::K_BASE + u32::from(id),
                regmap::ARCH,
                64,
            ))
        };
        let operands = self.form.operands;
        let gpr_bits = self.form.size.gpr_bits();
        if index == operands.register_operand() {
            return if matches!(operands, Operands::GprMask) {
                OperandView::Register(regmap::gpr(u32::from(self.register), gpr_bits))
            } else {
                mask(self.register)
            };
        }
        match (operands, self.rm) {
            // SDM Vol. 2A Table 2-41 ignores the r/m extension for a K operand.
            (Operands::MaskMask | Operands::GprMask, RmOperand::Register(id)) => mask(id & 7),
            (Operands::MaskGpr, _) => self.rm.operand(gpr_bits),
            _ => self.rm.operand(self.form.width()),
        }
    }

    pub(super) fn disassembly(self) -> String {
        let render = |index| match self.operand(index) {
            OperandView::Register(reg)
                if (regmap::K_BASE..regmap::K_BASE + 8).contains(&reg.id.cid) =>
            {
                format!("k{}", reg.id.cid - regmap::K_BASE)
            }
            OperandView::Register(reg) => apx_gpr_name(reg.id.cid as u8, reg.bits),
            OperandView::Memory(mem) => format_memory(mem),
            _ => unreachable!("KMOV has no immediate operands"),
        };
        let mnemonic = self.form.mnemonic().to_ascii_lowercase();
        format!("{mnemonic} {},{}", render(0), render(1))
    }
}

pub(super) fn decode(
    bytes: &[u8],
    address: u64,
    features: &EnabledFeatures,
    prefixes: &[u8],
    rest: &[u8],
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let &[0x62, p0, p1, p2, opcode @ 0x90..=0x93, ..] = rest else {
        return None;
    };
    if p0 & 7 != 1 {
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

    let invalid = |len| Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    let register_form = modrm >> 6 == 3;
    let Some(operands) = Operands::decode(opcode, register_form) else {
        return invalid(head_len);
    };
    let Some(size) = Size::decode(opcode >= 0x92, p1 & 0x80 != 0, p1 & 3) else {
        return invalid(head_len);
    };
    let register = evex_register(p0, modrm);
    // Intel XED's MASK_R and Bochs both reject an extended ModRM.reg K operand.
    if p2 != 8
        || evex_v(p1, p2) != 0
        || (register_form && p1 & 4 == 0)
        || (!matches!(operands, Operands::GprMask) && register >= 8)
        || prefixes
            .iter()
            .any(|&byte| matches!(byte, 0x40..=0x4f | 0x66 | 0xf0 | 0xf2 | 0xf3))
    {
        return invalid(head_len);
    }

    let address_bits = if prefixes.contains(&0x67) { 32 } else { 64 };
    let mut remaining = &rest[6..];
    let Some((mut rm, ip_relative)) = decode_rm(
        p0,
        p1,
        modrm,
        prefixes,
        address_bits,
        size.width(),
        &mut remaining,
    ) else {
        return incomplete();
    };
    let len = bytes.len() - remaining.len();
    if len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    if !features.contains(X86_FEATURE_APX_F)
        || !(features.contains(size.avx512_feature()) || features.contains(X86_FEATURE_AVX10_1))
    {
        return invalid(len);
    }
    if ip_relative {
        rm.resolve_ip_relative(address.wrapping_add(len as u64), address_bits);
    }

    let insn = KmovInsn {
        form: KmovForm { size, operands },
        rm,
        register,
        address_bits,
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(ApxInsn::Kmov(insn)),
    )))
}
