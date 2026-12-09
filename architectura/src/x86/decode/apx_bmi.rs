//! BMI and BMI2 instructions promoted to EVEX maps 2 and 3.

use super::apx_alu::{decode_rm, evex_register, evex_v, format_memory, RmOperand};
use super::{
    apx_gpr_name, index_of, ApxInsn, DecoderCatalogEntry, DecoderOperandAccess, DecoderOperandKind,
    DecoderOperandProfile, DecoderOperandProfileEntry, IcedInsn, MAX_INSTRUCTION_BYTES,
};
use crate::x86::manifest::{
    X86_FEATURE_APX_F, X86_FEATURE_APX_NCI_NDD_NF, X86_FEATURE_BMI1, X86_FEATURE_BMI2,
    X86_PROFILE_OTHER_EXTENSION,
};
use crate::x86::regmap;
use architectura_core::{
    DecodeFeature, DecodedImmediate, DecoderFailure, DecoderFailureKind, EnabledFeatures,
    FlowClass, OperandView,
};

#[derive(Clone, Copy)]
enum Field {
    Register,
    V,
    Rm,
    Immediate,
}

#[derive(Clone, Copy)]
enum Operation {
    Andn,
    Bextr,
    Blsi,
    Blsmsk,
    Blsr,
    Bzhi,
    Mulx,
    Pdep,
    Pext,
    Rorx,
    Sarx,
    Shlx,
    Shrx,
}

impl Operation {
    const ALL: [Self; 13] = [
        Self::Andn,
        Self::Bextr,
        Self::Blsi,
        Self::Blsmsk,
        Self::Blsr,
        Self::Bzhi,
        Self::Mulx,
        Self::Pdep,
        Self::Pext,
        Self::Rorx,
        Self::Sarx,
        Self::Shlx,
        Self::Shrx,
    ];

    fn decode(map: u8, opcode: u8, pp: u8, extension: u8) -> Option<Self> {
        Some(match (map, opcode, pp) {
            (2, 0xf2, 0) => Self::Andn,
            (2, 0xf3, 0) => match extension {
                1 => Self::Blsr,
                2 => Self::Blsmsk,
                3 => Self::Blsi,
                _ => return None,
            },
            (2, 0xf5, 0) => Self::Bzhi,
            (2, 0xf5, 2) => Self::Pext,
            (2, 0xf5, 3) => Self::Pdep,
            (2, 0xf6, 3) => Self::Mulx,
            (2, 0xf7, 0) => Self::Bextr,
            (2, 0xf7, 1) => Self::Shlx,
            (2, 0xf7, 2) => Self::Sarx,
            (2, 0xf7, 3) => Self::Shrx,
            (3, 0xf0, 3) => Self::Rorx,
            _ => return None,
        })
    }

    const fn names(self) -> (&'static str, &'static str, Option<&'static str>) {
        macro_rules! names {
            ($name:literal, nf) => {
                (
                    $name,
                    concat!("APX_", $name),
                    Some(concat!("APX_", $name, "_NF")),
                )
            };
            ($name:literal) => {
                ($name, concat!("APX_", $name), None)
            };
        }
        match self {
            Self::Andn => names!("ANDN", nf),
            Self::Bextr => names!("BEXTR", nf),
            Self::Blsi => names!("BLSI", nf),
            Self::Blsmsk => names!("BLSMSK", nf),
            Self::Blsr => names!("BLSR", nf),
            Self::Bzhi => names!("BZHI", nf),
            Self::Mulx => names!("MULX"),
            Self::Pdep => names!("PDEP"),
            Self::Pext => names!("PEXT"),
            Self::Rorx => names!("RORX"),
            Self::Sarx => names!("SARX"),
            Self::Shlx => names!("SHLX"),
            Self::Shrx => names!("SHRX"),
        }
    }

    const fn fields(self) -> &'static [Field] {
        use Field::{Immediate, Register, Rm, V};
        match self {
            Self::Blsi | Self::Blsmsk | Self::Blsr => &[V, Rm],
            Self::Andn | Self::Mulx | Self::Pdep | Self::Pext => &[Register, V, Rm],
            Self::Bextr | Self::Bzhi | Self::Sarx | Self::Shlx | Self::Shrx => &[Register, Rm, V],
            Self::Rorx => &[Register, Rm, Immediate],
        }
    }

    const fn feature(self) -> DecodeFeature {
        match self {
            Self::Andn | Self::Bextr | Self::Blsi | Self::Blsmsk | Self::Blsr => X86_FEATURE_BMI1,
            _ => X86_FEATURE_BMI2,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct BmiForm {
    operation: Operation,
    width: u16,
    nf: bool,
}

impl BmiForm {
    pub(super) const fn mnemonic(self) -> &'static str {
        self.operation.names().0
    }

    pub(super) const fn semantic_row(self) -> &'static str {
        let (_, normal, nf) = self.operation.names();
        match (self.nf, nf) {
            (true, Some(name)) => name,
            _ => normal,
        }
    }

    pub(super) const fn operand_count(self) -> usize {
        self.operation.fields().len()
    }

    pub(super) const fn width(self) -> u16 {
        self.width
    }

    pub(super) fn decoder_name(self) -> String {
        let fields = self
            .operation
            .fields()
            .iter()
            .map(|field| match field {
                Field::Register | Field::V => "R",
                Field::Rm => "RM",
                Field::Immediate => "I8",
            })
            .collect::<Vec<_>>()
            .join("_");
        format!("{}_{}_{}", self.semantic_row(), fields, self.width)
    }

    fn operand_profile(self, rm_kind: DecoderOperandKind) -> DecoderOperandProfile {
        use DecoderOperandAccess::{Read, Write};
        use DecoderOperandKind::{Immediate, Register};
        let operands = self
            .operation
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                let (kind, bits) = match field {
                    Field::Rm => (rm_kind, self.width),
                    Field::Immediate => (Immediate, 8),
                    Field::Register | Field::V => (Register, self.width),
                };
                let writes = index == 0 || index == 1 && matches!(self.operation, Operation::Mulx);
                DecoderOperandProfileEntry {
                    kind,
                    bits,
                    access: if writes { Write } else { Read },
                    memory_index_width: None,
                }
            })
            .collect();
        DecoderOperandProfile {
            operands,
            dominant_width: self.width,
            has_predicate: false,
            vector_shape: None,
            has_write_mask: false,
        }
    }

    fn catalog_entry(self) -> DecoderCatalogEntry {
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
            operand_profiles: vec![
                self.operand_profile(DecoderOperandKind::Register),
                self.operand_profile(DecoderOperandKind::Memory),
            ],
        }
    }
}

pub(super) fn catalog() -> impl Iterator<Item = DecoderCatalogEntry> {
    Operation::ALL.into_iter().flat_map(|operation| {
        [32, 64].into_iter().flat_map(move |width| {
            [false, true]
                .into_iter()
                .filter(move |&nf| !nf || operation.names().2.is_some())
                .map(move |nf| {
                    BmiForm {
                        operation,
                        width,
                        nf,
                    }
                    .catalog_entry()
                })
        })
    })
}

#[derive(Clone, Copy)]
pub(super) struct BmiInsn {
    form: BmiForm,
    rm: RmOperand,
    register: u8,
    v: u8,
    immediate: u8,
    address_bits: u16,
}

impl BmiInsn {
    pub(super) const fn form(self) -> BmiForm {
        self.form
    }

    pub(super) const fn address_bits(self) -> u16 {
        self.address_bits
    }

    pub(super) fn operand(self, index: usize) -> OperandView {
        let width = self.form.width;
        let register = |id| OperandView::Register(regmap::gpr(u32::from(id), width));
        match self.form.operation.fields()[index] {
            Field::Register => register(self.register),
            Field::V => register(self.v),
            Field::Rm => self.rm.operand(width),
            Field::Immediate => OperandView::Immediate(
                DecodedImmediate::try_from_u64(u64::from(self.immediate), 8)
                    .expect("RORX's immediate is one byte"),
            ),
        }
    }

    pub(super) fn disassembly(self) -> String {
        let operands = (0..self.form.operand_count())
            .map(|index| match self.operand(index) {
                OperandView::Register(reg) => apx_gpr_name(reg.id.cid as u8, reg.bits),
                OperandView::Memory(memory) => format_memory(memory),
                OperandView::Immediate(_) => format!("{:#x}", self.immediate),
                _ => unreachable!("unsupported APX BMI operand"),
            })
            .collect::<Vec<_>>()
            .join(",");
        let mnemonic = self.form.mnemonic().to_ascii_lowercase();
        let decorator = if self.form.nf { "{nf} " } else { "" };
        format!("{decorator}{mnemonic} {operands}")
    }
}

/// Intel APX rev. 9 §4.2.4 and the APX BMI encodings in Chapter 6.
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
    let map = p0 & 7;
    let modrm = rest.get(5).copied();
    // Extension /1 recognizes the BLS family before its ModRM byte arrives.
    let extension = modrm.map_or(1, |byte| (byte >> 3) & 7);
    let operation = Operation::decode(map, opcode, p1 & 3, extension)?;
    let incomplete = || {
        let kind = if bytes.len() < MAX_INSTRUCTION_BYTES {
            DecoderFailureKind::TruncatedInput
        } else {
            DecoderFailureKind::InvalidEncoding
        };
        Some(Err(DecoderFailure::new(kind, address, bytes.len())))
    };
    let Some(modrm) = modrm else {
        return incomplete();
    };
    let head_len = prefixes.len() + 6;
    if head_len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    let nf = p2 & 4 != 0;
    let v = evex_v(p1, p2);
    let immediate_form = matches!(operation, Operation::Rorx);
    if p2 & 0xf3 != 0
        || nf && operation.names().2.is_none()
        || modrm >> 6 == 3 && p1 & 4 == 0
        || immediate_form && v != 0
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
    let immediate = if immediate_form {
        let Some((&value, tail)) = remaining.split_first() else {
            return incomplete();
        };
        remaining = tail;
        value
    } else {
        0
    };
    let len = bytes.len() - remaining.len();
    if len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    if !features.contains(X86_FEATURE_APX_F)
        || !features.contains(operation.feature())
        || nf && !features.contains(X86_FEATURE_APX_NCI_NDD_NF)
    {
        return Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    }
    if ip_relative {
        rm.resolve_ip_relative(address.wrapping_add(len as u64), address_bits);
    }
    let insn = BmiInsn {
        form: BmiForm {
            operation,
            width,
            nf,
        },
        rm,
        register: evex_register(p0, modrm),
        v,
        immediate,
        address_bits,
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(ApxInsn::Bmi(insn)),
    )))
}
