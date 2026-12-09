//! AMX configuration and strided tile transfers with APX or AMX-MOVRS prefixes.

use super::apx_alu::{decode_rm, evex_register, evex_v, format_memory, RmOperand};
use super::{
    index_of, ApxInsn, DecoderCatalogEntry, DecoderOperandAccess, DecoderOperandKind,
    DecoderOperandProfile, DecoderOperandProfileEntry, IcedInsn, MAX_INSTRUCTION_BYTES,
};
use crate::x86::manifest::{
    X86_FEATURE_AMX_MOVRS, X86_FEATURE_AMX_TILE, X86_FEATURE_APX_F, X86_PROFILE_OTHER_EXTENSION,
};
use crate::x86::regmap;
use architectura_core::{
    DecodeFeature, DecoderFailure, DecoderFailureKind, EnabledFeatures, FlowClass, MemoryView,
    OperandView, RegisterDesc,
};

const CFG_BITS: u16 = 512;
const TILE_BITS: u16 = 8192;

#[derive(Clone, Copy)]
enum Operation {
    LoadConfig,
    StoreConfig,
    Load,
    LoadT1,
    Store,
    LoadRs,
    LoadRsT1,
}

impl Operation {
    const ALL: [Self; 7] = [
        Self::LoadConfig,
        Self::StoreConfig,
        Self::Load,
        Self::LoadT1,
        Self::Store,
        Self::LoadRs,
        Self::LoadRsT1,
    ];

    fn decode(opcode: u8, prefix: u8) -> Option<Self> {
        Some(match (opcode, prefix) {
            (0x49, 0) => Self::LoadConfig,
            (0x49, 1) => Self::StoreConfig,
            (0x4b, 3) => Self::Load,
            (0x4b, 1) => Self::LoadT1,
            (0x4b, 2) => Self::Store,
            (0x4a, 3) => Self::LoadRs,
            (0x4a, 1) => Self::LoadRsT1,
            _ => return None,
        })
    }

    const fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::LoadConfig => ("LDTILECFG", "APX_LDTILECFG"),
            Self::StoreConfig => ("STTILECFG", "APX_STTILECFG"),
            Self::Load => ("TILELOADD", "APX_TILELOADD"),
            Self::LoadT1 => ("TILELOADDT1", "APX_TILELOADDT1"),
            Self::Store => ("TILESTORED", "APX_TILESTORED"),
            Self::LoadRs => ("TILELOADDRS", "APX_TILELOADDRS"),
            Self::LoadRsT1 => ("TILELOADDRST1", "APX_TILELOADDRST1"),
        }
    }

    const fn is_config(self) -> bool {
        matches!(self, Self::LoadConfig | Self::StoreConfig)
    }

    const fn is_movrs(self) -> bool {
        matches!(self, Self::LoadRs | Self::LoadRsT1)
    }

    const fn feature(self) -> DecodeFeature {
        if self.is_movrs() {
            X86_FEATURE_AMX_MOVRS
        } else {
            X86_FEATURE_AMX_TILE
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AmxForm {
    operation: Operation,
    apx: bool,
}

impl AmxForm {
    pub(super) const fn mnemonic(self) -> &'static str {
        self.operation.names().0
    }

    pub(super) const fn semantic_row(self) -> &'static str {
        let (mnemonic, apx_row) = self.operation.names();
        if self.apx {
            apx_row
        } else {
            mnemonic
        }
    }

    pub(super) fn decoder_name(self) -> String {
        let suffix = match self.operation {
            Operation::LoadConfig | Operation::StoreConfig => "M512",
            Operation::Store => "SIBMEM_TMM",
            _ => "TMM_SIBMEM",
        };
        format!("{}_{suffix}", self.semantic_row())
    }

    pub(super) const fn operand_count(self) -> usize {
        if self.operation.is_config() {
            1
        } else {
            2
        }
    }

    pub(super) const fn width(self) -> u16 {
        if self.operation.is_config() {
            CFG_BITS
        } else {
            TILE_BITS
        }
    }

    fn catalog_entry(self) -> DecoderCatalogEntry {
        use DecoderOperandAccess::{Address, Read, ReadWrite, Write};
        use DecoderOperandKind::{Memory, Register};
        let memory = DecoderOperandProfileEntry {
            kind: Memory,
            bits: self.width(),
            access: match self.operation {
                Operation::LoadConfig => Read,
                Operation::StoreConfig => Write,
                // Individual row accesses use this operand's SIB metadata.
                _ => Address,
            },
            memory_index_width: None,
        };
        let tile = DecoderOperandProfileEntry {
            kind: Register,
            bits: TILE_BITS,
            access: if matches!(self.operation, Operation::Store) {
                Read
            } else {
                ReadWrite
            },
            memory_index_width: None,
        };
        let operands = match self.operation {
            Operation::LoadConfig | Operation::StoreConfig => vec![memory],
            Operation::Store => vec![memory, tile],
            _ => vec![tile, memory],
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
                dominant_width: self.width(),
                has_predicate: false,
                vector_shape: None,
                has_write_mask: false,
            }],
        }
    }
}

pub(super) fn catalog() -> impl Iterator<Item = DecoderCatalogEntry> {
    Operation::ALL
        .into_iter()
        .flat_map(|operation| {
            [true, false]
                .into_iter()
                .filter(move |&apx| apx || operation.is_movrs())
                .map(move |apx| AmxForm { operation, apx })
        })
        .map(AmxForm::catalog_entry)
}

#[derive(Clone, Copy)]
pub(super) struct AmxInsn {
    form: AmxForm,
    memory: MemoryView,
    tile: u8,
    address_bits: u16,
}

impl AmxInsn {
    pub(super) const fn form(self) -> AmxForm {
        self.form
    }

    pub(super) const fn address_bits(self) -> u16 {
        self.address_bits
    }

    pub(super) fn operand(self, index: usize) -> OperandView {
        let memory_index = match self.form.operation {
            Operation::LoadConfig | Operation::StoreConfig | Operation::Store => 0,
            _ => 1,
        };
        if index == memory_index {
            OperandView::Memory(self.memory)
        } else {
            OperandView::Register(RegisterDesc::physical(
                regmap::TMM_BASE + u32::from(self.tile),
                regmap::ARCH,
                TILE_BITS,
            ))
        }
    }

    pub(super) fn disassembly(self) -> String {
        // Intel syntax leaves the width of tile memory implicit. Reuse the
        // existing APX address formatter and discard its size label.
        let formatted = format_memory(MemoryView {
            size_bits: CFG_BITS,
            ..self.memory
        });
        let (_, memory) = formatted
            .split_once(" ptr ")
            .expect("the APX memory formatter includes a size label");
        let mnemonic = self.form.mnemonic().to_ascii_lowercase();
        let tile = self.tile;
        match self.form.operation {
            Operation::LoadConfig | Operation::StoreConfig => format!("{mnemonic} {memory}"),
            Operation::Store => format!("{mnemonic} {memory},tmm{tile}"),
            _ => format!("{mnemonic} tmm{tile},{memory}"),
        }
    }
}

/// Intel APX rev. 9 §§6.33, 6.62, 6.64–66, and Intel ISE's VEX AMX-MOVRS forms.
pub(super) fn decode(
    bytes: &[u8],
    address: u64,
    features: &EnabledFeatures,
    prefixes: &[u8],
    rest: &[u8],
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let (apx, p0, p1, p2, opcode, modrm_index) = match *rest {
        [0x62, p0, p1, p2, opcode, ..] if p0 & 7 == 2 => (true, p0, p1, p2, opcode, 5),
        [0xc4, p0, p1, opcode @ 0x4a, ..] if p0 & 0x1f == 2 => (false, p0, p1, 8, opcode, 4),
        _ => return None,
    };
    let operation = Operation::decode(opcode, p1 & 3)?;
    let form = AmxForm { operation, apx };
    let incomplete = || {
        let kind = if bytes.len() < MAX_INSTRUCTION_BYTES {
            DecoderFailureKind::TruncatedInput
        } else {
            DecoderFailureKind::InvalidEncoding
        };
        Some(Err(DecoderFailure::new(kind, address, bytes.len())))
    };
    let Some(&modrm) = rest.get(modrm_index) else {
        return incomplete();
    };
    let register_form = modrm >> 6 == 3;
    if register_form && apx && matches!(operation, Operation::LoadRsT1) {
        // EVEX.66.0F38 4A with register ModRM is the TILEMOVROW opcode slot.
        return None;
    }
    let head_len = prefixes.len() + modrm_index + 1;
    if head_len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    let invalid_modrm = if operation.is_config() {
        (modrm >> 3) & 7 != 0
    } else {
        modrm & 7 != 4
    };
    if register_form || invalid_modrm {
        return Some(Ok(IcedInsn::undefined_opcode(address, head_len, 64, bytes)));
    }

    let invalid_vex_length = !apx && p1 & 4 != 0;
    let invalid_prefix = p1 & 0x80 != 0
        || p2 != 8
        || evex_v(p1, p2) != 0
        || invalid_vex_length
        || prefixes
            .iter()
            .any(|&byte| matches!(byte, 0x40..=0x4f | 0x66 | 0xf0 | 0xf2 | 0xf3));
    // VEX carries the low address extensions only. Present zero high
    // extensions to the shared EVEX ModRM/SIB decoder.
    let (p0, p1) = if apx { (p0, p1) } else { (p0 | 0x10, p1 | 4) };
    let tile = evex_register(p0, modrm);
    let invalid_tile = !operation.is_config() && tile >= 8;
    let address_bits = if prefixes.contains(&0x67) { 32 } else { 64 };
    let mut remaining = &rest[modrm_index + 1..];
    let Some((mut rm, ip_relative)) = decode_rm(
        p0,
        p1,
        modrm,
        prefixes,
        address_bits,
        form.width(),
        &mut remaining,
    ) else {
        return incomplete();
    };
    let len = bytes.len() - remaining.len();
    if len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    if invalid_prefix
        || invalid_tile
        || !features.contains(operation.feature())
        || apx && !features.contains(X86_FEATURE_APX_F)
    {
        return Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    }
    if ip_relative {
        rm.resolve_ip_relative(address.wrapping_add(len as u64), address_bits);
    }
    let RmOperand::Memory(memory) = rm else {
        unreachable!("an AMX transfer requires a memory operand");
    };
    let insn = AmxInsn {
        form,
        memory,
        tile,
        address_bits,
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(ApxInsn::Amx(insn)),
    )))
}
