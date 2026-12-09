//! Conditional integer instructions in the APX EVEX map.

use super::apx_alu::{decode_rm, evex_register, evex_v, format_memory, read_signed, RmOperand};
use super::{
    apx_gpr_name, index_of, ApxInsn, DecoderCatalogEntry, DecoderOperandAccess, DecoderOperandKind,
    DecoderOperandProfile, DecoderOperandProfileEntry, IcedInsn, MAX_INSTRUCTION_BYTES,
};
use crate::x86::manifest::{
    X86_FEATURE_APX_F, X86_FEATURE_APX_NCI_NDD_NF, X86_PROFILE_OTHER_EXTENSION,
};
use crate::x86::regmap;
use architectura_core::{
    Cond, DecodedImmediate, DecoderFailure, DecoderFailureKind, EnabledFeatures, FlowClass,
    OperandView,
};

#[derive(Clone, Copy)]
enum CompareEncoding {
    RmReg,
    RegRm,
    Imm8,
    ImmFull,
}

impl CompareEncoding {
    const fn immediate_bits(self, width: u16) -> u16 {
        match self {
            Self::Imm8 => 8,
            Self::ImmFull if width == 16 => 16,
            Self::ImmFull => 32,
            _ => 0,
        }
    }

    fn name(self, width: u16) -> String {
        match self {
            Self::RmReg => "RM_R".to_owned(),
            Self::RegRm => "R_RM".to_owned(),
            _ => format!("RM_I{}", self.immediate_bits(width)),
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Compare(CompareEncoding),
    Test(CompareEncoding),
    Move,
    FaultingMove,
    FaultingMoveReverse,
    FaultingMoveNdd,
    Set,
    SetZeroUpper,
}

impl Kind {
    const fn uses_default_flags(self) -> bool {
        matches!(self, Self::Compare(_) | Self::Test(_))
    }

    const fn immediate_bits(self, width: u16) -> u16 {
        match self {
            Self::Compare(encoding) | Self::Test(encoding) => encoding.immediate_bits(width),
            _ => 0,
        }
    }
}

#[derive(Clone, Copy)]
enum Field {
    Rm,
    Reg,
    NewDestination,
    Immediate,
    DefaultFlags,
}

#[derive(Clone, Copy)]
pub(super) struct ConditionalForm {
    kind: Kind,
    condition: u8,
    width: u16,
}

impl ConditionalForm {
    pub(super) const fn mnemonic(self) -> &'static str {
        macro_rules! mnemonics {
            ($base:literal, $even:literal, $odd:literal) => {
                [
                    concat!($base, "O"),
                    concat!($base, "NO"),
                    concat!($base, "B"),
                    concat!($base, "AE"),
                    concat!($base, "E"),
                    concat!($base, "NE"),
                    concat!($base, "BE"),
                    concat!($base, "A"),
                    concat!($base, "S"),
                    concat!($base, "NS"),
                    concat!($base, $even),
                    concat!($base, $odd),
                    concat!($base, "L"),
                    concat!($base, "GE"),
                    concat!($base, "LE"),
                    concat!($base, "G"),
                ]
            };
        }
        let names = match self.kind {
            Kind::Compare(_) => mnemonics!("CCMP", "T", "F"),
            Kind::Test(_) => mnemonics!("CTEST", "T", "F"),
            Kind::Move => mnemonics!("CMOV", "P", "NP"),
            Kind::FaultingMove | Kind::FaultingMoveReverse | Kind::FaultingMoveNdd => {
                mnemonics!("CFCMOV", "P", "NP")
            }
            Kind::Set => mnemonics!("SET", "P", "NP"),
            Kind::SetZeroUpper => mnemonics!("SETZU", "P", "NP"),
        };
        names[self.condition as usize]
    }

    pub(super) const fn semantic_row(self) -> &'static str {
        let always_false = self.condition == 11;
        match self.kind {
            Kind::Compare(_) if always_false => "APX_CCMP_FALSE",
            Kind::Compare(_) => "APX_CCMP",
            Kind::Test(_) if always_false => "APX_CTEST_FALSE",
            Kind::Test(_) => "APX_CTEST",
            Kind::Move => "APX_CMOVCC_NDD",
            Kind::FaultingMove => "APX_CFCMOVCC",
            Kind::FaultingMoveReverse => "APX_CFCMOVCC_REVERSE",
            Kind::FaultingMoveNdd => "APX_CFCMOVCC_NDD",
            Kind::Set => "APX_SETCC",
            Kind::SetZeroUpper => "APX_SETCC_ZU",
        }
    }

    pub(super) const fn predicate(self) -> Option<Cond> {
        const CONDITIONS: [Cond; 16] = [
            Cond::Ovf,
            Cond::NoOvf,
            Cond::ULt,
            Cond::UGe,
            Cond::Eq,
            Cond::Ne,
            Cond::ULe,
            Cond::UGt,
            Cond::Neg,
            Cond::Pos,
            Cond::ParityEven,
            Cond::ParityOdd,
            Cond::SLt,
            Cond::SGe,
            Cond::SLe,
            Cond::SGt,
        ];
        match (self.kind.uses_default_flags(), self.condition) {
            (true, 10) => Some(Cond::Always),
            (true, 11) => None, // The false route has no flag predicate.
            _ => Some(CONDITIONS[self.condition as usize]),
        }
    }

    pub(super) const fn width(self) -> u16 {
        self.width
    }

    pub(super) const fn zero_upper(self) -> bool {
        !matches!(self.kind, Kind::Compare(_) | Kind::Test(_) | Kind::Set)
    }

    pub(super) fn decoder_name(self) -> String {
        let mnemonic = self.mnemonic();
        let width = self.width;
        match self.kind {
            Kind::Compare(encoding) | Kind::Test(encoding) => {
                format!("APX_{mnemonic}_{}_{width}", encoding.name(width))
            }
            Kind::Move | Kind::FaultingMoveNdd => format!("APX_{mnemonic}_NDD_{width}"),
            Kind::FaultingMove => format!("APX_{mnemonic}_R_RM_{width}"),
            Kind::FaultingMoveReverse => format!("APX_{mnemonic}_RM_R_{width}"),
            Kind::Set | Kind::SetZeroUpper => format!("APX_{mnemonic}_RM_8"),
        }
    }

    const fn fields(self) -> &'static [Field] {
        use Field::{DefaultFlags, Immediate, NewDestination, Reg, Rm};
        match self.kind {
            Kind::Compare(encoding) | Kind::Test(encoding) => match encoding {
                CompareEncoding::RmReg => &[Rm, Reg, DefaultFlags],
                CompareEncoding::RegRm => &[Reg, Rm, DefaultFlags],
                CompareEncoding::Imm8 | CompareEncoding::ImmFull => &[Rm, Immediate, DefaultFlags],
            },
            Kind::Move | Kind::FaultingMoveNdd => &[NewDestination, Reg, Rm],
            Kind::FaultingMove => &[Reg, Rm],
            Kind::FaultingMoveReverse => &[Rm, Reg],
            Kind::Set | Kind::SetZeroUpper => &[Rm],
        }
    }

    pub(super) const fn operand_count(self) -> usize {
        self.fields().len()
    }

    fn operand_profile(self, rm_kind: DecoderOperandKind) -> DecoderOperandProfile {
        use DecoderOperandAccess as Access;
        use DecoderOperandKind as OperandKind;
        let operands = self
            .fields()
            .iter()
            .enumerate()
            .map(|(index, &field)| {
                let (kind, bits) = match field {
                    Field::Rm => (rm_kind, self.width),
                    Field::DefaultFlags => (OperandKind::Immediate, 4),
                    Field::Immediate => (OperandKind::Immediate, self.width),
                    _ => (OperandKind::Register, self.width),
                };
                let access = match (self.kind, field, kind, index) {
                    (Kind::Compare(_) | Kind::Test(_), ..) => Access::Read,
                    (Kind::FaultingMoveReverse, Field::Rm, OperandKind::Memory, _) => {
                        Access::ConditionalWrite
                    }
                    (
                        Kind::FaultingMove | Kind::FaultingMoveNdd,
                        Field::Rm,
                        OperandKind::Memory,
                        _,
                    ) => Access::ConditionalRead,
                    (_, _, _, 0) => Access::Write,
                    _ => Access::Read,
                };
                DecoderOperandProfileEntry {
                    kind,
                    bits,
                    access,
                    memory_index_width: None,
                }
            })
            .collect();
        DecoderOperandProfile {
            operands,
            dominant_width: self.width,
            has_predicate: self.predicate().is_some(),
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
    use CompareEncoding::{Imm8, ImmFull, RegRm, RmReg};
    use Kind::*;
    [8, 16, 32, 64].into_iter().flat_map(|width| {
        let kinds: &[Kind] = if width == 8 {
            &[
                Compare(RmReg),
                Compare(RegRm),
                Compare(Imm8),
                Test(RmReg),
                Test(Imm8),
                Set,
                SetZeroUpper,
            ]
        } else {
            &[
                Compare(RmReg),
                Compare(RegRm),
                Compare(Imm8),
                Compare(ImmFull),
                Test(RmReg),
                Test(ImmFull),
                Move,
                FaultingMove,
                FaultingMoveReverse,
                FaultingMoveNdd,
            ]
        };
        kinds.iter().copied().flat_map(move |kind| {
            (0..16).map(move |condition| {
                ConditionalForm {
                    kind,
                    condition,
                    width,
                }
                .catalog_entry()
            })
        })
    })
}

#[derive(Clone, Copy)]
pub(super) struct ConditionalInsn {
    form: ConditionalForm,
    rm: RmOperand,
    register: u8,
    new_destination: u8,
    immediate: u64,
    default_flags: u8,
    address_bits: u16,
}

impl ConditionalInsn {
    pub(super) const fn form(self) -> ConditionalForm {
        self.form
    }

    pub(super) const fn address_bits(self) -> u16 {
        self.address_bits
    }

    pub(super) fn operand(self, index: usize) -> OperandView {
        let width = self.form.width;
        let reg = |id| OperandView::Register(regmap::gpr(u32::from(id), width));
        let immediate = |value, bits| {
            OperandView::Immediate(
                DecodedImmediate::try_from_u64(value, bits)
                    .expect("APX conditional immediate normalized to its declared width"),
            )
        };
        match self.form.fields()[index] {
            Field::Rm => self.rm.operand(width),
            Field::Reg => reg(self.register),
            Field::NewDestination => reg(self.new_destination),
            Field::Immediate => immediate(self.immediate, width),
            Field::DefaultFlags => immediate(u64::from(self.default_flags), 4),
        }
    }

    pub(super) fn disassembly(self) -> String {
        let mnemonic = self.form.mnemonic().to_ascii_lowercase();
        let printed_operands =
            self.form.operand_count() - usize::from(self.form.kind.uses_default_flags());
        let operands: Vec<_> = (0..printed_operands)
            .map(|index| match self.operand(index) {
                OperandView::Register(reg) => apx_gpr_name(reg.id.cid as u8, reg.bits),
                OperandView::Memory(memory) => format_memory(memory),
                OperandView::Immediate(value) => {
                    format!(
                        "{:#x}",
                        value.try_u64().expect("APX conditional immediate fits u64")
                    )
                }
                _ => unreachable!("unsupported APX conditional operand"),
            })
            .collect();
        let decorator = if self.form.kind.uses_default_flags() {
            let flags = ["of", "sf", "zf", "cf"]
                .into_iter()
                .enumerate()
                .filter_map(|(i, flag)| (self.default_flags & (8 >> i) != 0).then_some(flag))
                .collect::<Vec<_>>()
                .join(",");
            format!(" {{dfv={flags}}}")
        } else {
            String::new()
        };
        format!("{mnemonic}{decorator} {}", operands.join(","))
    }
}

fn decode_kind(opcode: u8, extension: u8, pp: u8, ndd: bool, nf: bool) -> Option<Kind> {
    use CompareEncoding::{Imm8, ImmFull, RegRm, RmReg};
    use Kind::*;
    Some(match opcode {
        0x38 | 0x39 => Compare(RmReg),
        0x3a | 0x3b => Compare(RegRm),
        0x80 | 0x83 if extension == 7 => Compare(Imm8),
        0x81 if extension == 7 => Compare(ImmFull),
        0x84 | 0x85 => Test(RmReg),
        0xf6 if extension < 2 => Test(Imm8),
        0xf7 if extension < 2 => Test(ImmFull),
        0x40..=0x4f if pp == 3 => {
            if ndd {
                SetZeroUpper
            } else {
                Set
            }
        }
        0x40..=0x4f => match (ndd, nf) {
            (false, false) => FaultingMove,
            (false, true) => FaultingMoveReverse,
            (true, false) => Move,
            (true, true) => FaultingMoveNdd,
        },
        _ => return None,
    })
}

/// Intel APX rev. 9 §3.1.3.2 and chapters 6 and 8. CCMP and CTEST
/// repurpose the V and NF fields, while CMOV/CFCMOV use NF to select
/// direction or fault suppression.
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
    let incomplete = || {
        let kind = if bytes.len() < MAX_INSTRUCTION_BYTES {
            DecoderFailureKind::TruncatedInput
        } else {
            DecoderFailureKind::InvalidEncoding
        };
        DecoderFailure::new(kind, address, bytes.len())
    };
    let pp = p1 & 3;
    let ndd = p2 & 0x10 != 0;
    let nf = p2 & 4 != 0;
    let Some(&modrm) = rest.get(5) else {
        return (0..8)
            .any(|extension| decode_kind(opcode, extension, pp, ndd, nf).is_some())
            .then(|| Err(incomplete()));
    };
    let kind = decode_kind(opcode, (modrm >> 3) & 7, pp, ndd, nf)?;
    let new_destination = evex_v(p1, p2);
    let is_set = matches!(kind, Kind::Set | Kind::SetZeroUpper);
    let byte_compare = kind.uses_default_flags() && opcode & 1 == 0;
    let invalid_payload = if kind.uses_default_flags() {
        p2 & 0xf0 != 0 || pp > 1 || byte_compare && pp != 0
    } else if is_set {
        p2 & 0xe3 != 0 || nf || new_destination != 0
    } else {
        p2 & 0xe3 != 0 || pp > 1 || !ndd && new_destination != 0
    };
    let head_len = prefixes.len() + 6;
    if head_len > MAX_INSTRUCTION_BYTES {
        return Some(Err(incomplete()));
    }
    if invalid_payload
        || modrm >> 6 == 3 && p1 & 4 == 0
        || prefixes
            .iter()
            .any(|&prefix| matches!(prefix, 0x40..=0x4f | 0x66 | 0xf0 | 0xf2 | 0xf3))
        || !features.contains(X86_FEATURE_APX_F)
        || !features.contains(X86_FEATURE_APX_NCI_NDD_NF)
    {
        return Some(Ok(IcedInsn::undefined_opcode(address, head_len, 64, bytes)));
    }
    let width = match (is_set || byte_compare, p1 & 0x80 != 0, pp) {
        (true, _, _) => 8,
        (false, true, _) => 64,
        (false, false, 1) => 16,
        _ => 32,
    };
    let condition = if kind.uses_default_flags() {
        p2 & 15
    } else {
        opcode & 15
    };
    let address_bits = if prefixes.contains(&0x67) { 32 } else { 64 };
    let mut remaining = &rest[6..];
    let Some((mut rm, ip_relative)) =
        decode_rm(p0, p1, modrm, prefixes, address_bits, width, &mut remaining)
    else {
        return Some(Err(incomplete()));
    };
    let immediate = match kind.immediate_bits(width) {
        0 => 0,
        bits => {
            let Some(value) = read_signed(&mut remaining, bits) else {
                return Some(Err(incomplete()));
            };
            value as u64 & (u64::MAX >> (64 - width))
        }
    };
    let len = bytes.len() - remaining.len();
    if len > MAX_INSTRUCTION_BYTES {
        return Some(Err(incomplete()));
    }
    if ip_relative {
        rm.resolve_ip_relative(address.wrapping_add(len as u64), address_bits);
    }
    let insn = ConditionalInsn {
        form: ConditionalForm {
            kind,
            condition,
            width,
        },
        rm,
        register: evex_register(p0, modrm),
        new_destination,
        immediate,
        default_flags: (p1 >> 3) & 15,
        address_bits,
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(ApxInsn::Conditional(insn)),
    )))
}
