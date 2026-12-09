//! Memory-only APX map-4 encodings for system operations and stores.

use super::apx_alu::{decode_rm, evex_register, evex_v, format_memory, RmOperand};
use super::{
    apx_gpr_name, index_of, ApxInsn, DecoderCatalogEntry, DecoderOperandAccess, DecoderOperandKind,
    DecoderOperandProfile, DecoderOperandProfileEntry, IcedInsn, MAX_INSTRUCTION_BYTES,
};
use crate::x86::manifest::{
    X86_FEATURE_APX_F, X86_FEATURE_CET_SS, X86_FEATURE_ENQCMD, X86_FEATURE_INVPCID,
    X86_FEATURE_MOVDIR64B, X86_FEATURE_MOVDIRI, X86_FEATURE_RAO_INT, X86_FEATURE_VMX,
    X86_PROFILE_OTHER_EXTENSION,
};
use crate::x86::regmap;
use architectura_core::{
    DecodeFeature, DecoderFailure, DecoderFailureKind, EnabledFeatures, FlowClass, OperandView,
};

#[derive(Clone, Copy)]
enum Operation {
    Movdiri,
    Movdir64b,
    Enqcmd,
    Enqcmds,
    Aadd,
    Aand,
    Aor,
    Axor,
    Invept,
    Invpcid,
    Invvpid,
    Wrss,
    Wruss,
}

impl Operation {
    const ALL: [Self; 13] = [
        Self::Movdiri,
        Self::Movdir64b,
        Self::Enqcmd,
        Self::Enqcmds,
        Self::Aadd,
        Self::Aand,
        Self::Aor,
        Self::Axor,
        Self::Invept,
        Self::Invpcid,
        Self::Invvpid,
        Self::Wrss,
        Self::Wruss,
    ];

    fn decode(opcode: u8, pp: u8) -> Option<Self> {
        Some(match (opcode, pp) {
            (0x65, 1) => Self::Wruss,
            (0x66, 0) => Self::Wrss,
            (0xf0, 2) => Self::Invept,
            (0xf1, 2) => Self::Invvpid,
            (0xf2, 2) => Self::Invpcid,
            (0xf9, 0) => Self::Movdiri,
            (0xf8, 1) => Self::Movdir64b,
            (0xf8, 2) => Self::Enqcmds,
            (0xf8, 3) => Self::Enqcmd,
            (0xfc, 0) => Self::Aadd,
            (0xfc, 1) => Self::Aand,
            (0xfc, 2) => Self::Axor,
            (0xfc, 3) => Self::Aor,
            _ => return None,
        })
    }

    const fn description(self, width: u16) -> (&'static str, &'static str, DecodeFeature) {
        macro_rules! describe {
            ($name:literal, $feature:ident) => {
                ($name, concat!("APX_", $name), $feature)
            };
        }
        match self {
            Self::Movdiri => describe!("MOVDIRI", X86_FEATURE_MOVDIRI),
            Self::Movdir64b => describe!("MOVDIR64B", X86_FEATURE_MOVDIR64B),
            Self::Enqcmd => describe!("ENQCMD", X86_FEATURE_ENQCMD),
            Self::Enqcmds => describe!("ENQCMDS", X86_FEATURE_ENQCMD),
            Self::Aadd => describe!("AADD", X86_FEATURE_RAO_INT),
            Self::Aand => describe!("AAND", X86_FEATURE_RAO_INT),
            Self::Aor => describe!("AOR", X86_FEATURE_RAO_INT),
            Self::Axor => describe!("AXOR", X86_FEATURE_RAO_INT),
            Self::Invept => describe!("INVEPT", X86_FEATURE_VMX),
            Self::Invpcid => describe!("INVPCID", X86_FEATURE_INVPCID),
            Self::Invvpid => describe!("INVVPID", X86_FEATURE_VMX),
            Self::Wrss if width == 32 => describe!("WRSSD", X86_FEATURE_CET_SS),
            Self::Wrss => describe!("WRSSQ", X86_FEATURE_CET_SS),
            Self::Wruss if width == 32 => describe!("WRUSSD", X86_FEATURE_CET_SS),
            Self::Wruss => describe!("WRUSSQ", X86_FEATURE_CET_SS),
        }
    }

    const fn layout(self) -> Layout {
        match self {
            Self::Movdir64b | Self::Enqcmd | Self::Enqcmds => Layout::BlockSource,
            Self::Invept | Self::Invpcid | Self::Invvpid => Layout::Descriptor,
            _ => Layout::MemoryDestination,
        }
    }
}

#[derive(Clone, Copy)]
enum Layout {
    MemoryDestination,
    BlockSource,
    Descriptor,
}

impl Layout {
    const fn register_first(self) -> bool {
        !matches!(self, Self::MemoryDestination)
    }
}

#[derive(Clone, Copy)]
pub(super) struct MemoryForm {
    operation: Operation,
    width: u16,
}

impl MemoryForm {
    pub(super) const fn mnemonic(self) -> &'static str {
        self.operation.description(self.width).0
    }

    pub(super) const fn semantic_row(self) -> &'static str {
        self.operation.description(self.width).1
    }

    pub(super) const fn width(self) -> u16 {
        self.width
    }

    const fn memory_width(self) -> u16 {
        match self.operation.layout() {
            Layout::BlockSource => 512,
            Layout::Descriptor => 128,
            Layout::MemoryDestination => self.width,
        }
    }

    pub(super) fn decoder_name(self) -> String {
        let route = self.semantic_row();
        let width = self.width;
        if self.operation.layout().register_first() {
            format!("{route}_R{width}_M{}", self.memory_width())
        } else {
            format!("{route}_M{width}_R{width}")
        }
    }

    fn catalog_entry(self) -> DecoderCatalogEntry {
        use DecoderOperandAccess::{Read, ReadWrite, Write};
        use DecoderOperandKind::{Memory, Register};
        let reg = DecoderOperandProfileEntry {
            kind: Register,
            bits: self.width,
            access: Read,
            memory_index_width: None,
        };
        let mem = DecoderOperandProfileEntry {
            kind: Memory,
            bits: self.memory_width(),
            access: match self.operation {
                Operation::Movdiri | Operation::Wrss | Operation::Wruss => Write,
                _ if self.operation.layout().register_first() => Read,
                _ => ReadWrite,
            },
            memory_index_width: None,
        };
        let operands = if self.operation.layout().register_first() {
            vec![reg, mem]
        } else {
            vec![mem, reg]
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
                operands,
                dominant_width: self.width,
                has_predicate: false,
                vector_shape: None,
                has_write_mask: false,
            }],
        }
    }
}

pub(super) fn catalog() -> impl Iterator<Item = DecoderCatalogEntry> {
    Operation::ALL.into_iter().flat_map(|operation| {
        [32, 64]
            .into_iter()
            .filter(move |&width| width == 64 || !matches!(operation.layout(), Layout::Descriptor))
            .map(move |width| MemoryForm { operation, width }.catalog_entry())
    })
}

#[derive(Clone, Copy)]
pub(super) struct MemoryInsn {
    form: MemoryForm,
    rm: RmOperand,
    register: u8,
    address_bits: u16,
}

impl MemoryInsn {
    pub(super) const fn form(self) -> MemoryForm {
        self.form
    }

    pub(super) const fn address_bits(self) -> u16 {
        self.address_bits
    }

    pub(super) fn operand(self, index: usize) -> OperandView {
        let register_operand = if self.form.operation.layout().register_first() {
            0
        } else {
            1
        };
        if index == register_operand {
            OperandView::Register(regmap::gpr(u32::from(self.register), self.form.width))
        } else {
            self.rm.operand(self.form.memory_width())
        }
    }

    pub(super) fn disassembly(self) -> String {
        let render = |index| match self.operand(index) {
            OperandView::Register(reg) => apx_gpr_name(reg.id.cid as u8, reg.bits),
            OperandView::Memory(mem) => format_memory(mem),
            _ => unreachable!("unsupported APX memory operand"),
        };
        let mnemonic = self.form.mnemonic().to_ascii_lowercase();
        format!("{mnemonic} {},{}", render(0), render(1))
    }
}

/// Intel APX rev. 9 map-4 memory forms, including the three invalidation classes.
pub(super) fn decode(
    bytes: &[u8],
    address: u64,
    features: &EnabledFeatures,
    prefixes: &[u8],
    rest: &[u8],
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let [0x62, p0, p1, p2, opcode, ..] = *rest else {
        return None;
    };
    if p0 & 7 != 4 {
        return None;
    }
    let operation = Operation::decode(opcode, p1 & 3)?;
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
    let register_form = modrm >> 6 == 3;
    if register_form && matches!(operation, Operation::Enqcmd | Operation::Enqcmds) {
        // The F8 register forms with F2/F3 belong to URDMSR/UWRMSR.
        return None;
    }
    let head_len = prefixes.len() + 6;
    if head_len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    if register_form
        || p2 != 8
        || evex_v(p1, p2) != 0
        || prefixes
            .iter()
            .any(|&byte| matches!(byte, 0x40..=0x4f | 0x66 | 0xf0 | 0xf2 | 0xf3))
    {
        return Some(Ok(IcedInsn::undefined_opcode(address, head_len, 64, bytes)));
    }
    let address_bits = if prefixes.contains(&0x67) { 32 } else { 64 };
    // The block forms use an address-sized ES offset, while invalidation
    // uses a 64-bit type. Neither layout uses W to select the GPR width.
    let width = match operation.layout() {
        Layout::BlockSource => address_bits,
        Layout::Descriptor => 64,
        Layout::MemoryDestination if p1 & 0x80 == 0 => 32,
        Layout::MemoryDestination => 64,
    };
    let form = MemoryForm { operation, width };
    let mut remaining = &rest[6..];
    let Some((mut rm, ip_relative)) = decode_rm(
        p0,
        p1,
        modrm,
        prefixes,
        address_bits,
        form.memory_width(),
        &mut remaining,
    ) else {
        return incomplete();
    };
    let len = bytes.len() - remaining.len();
    if len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    if !features.contains(X86_FEATURE_APX_F) || !features.contains(operation.description(width).2) {
        return Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    }
    if ip_relative {
        rm.resolve_ip_relative(address.wrapping_add(len as u64), address_bits);
    }
    let insn = MemoryInsn {
        form,
        rm,
        register: evex_register(p0, modrm),
        address_bits,
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(ApxInsn::Memory(insn)),
    )))
}
