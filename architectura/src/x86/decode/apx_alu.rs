//! Integer APX EVEX map 4 and its legacy MOVRS counterpart.

use super::{
    apx_gpr_name, index_of, ApxInsn, DecoderCatalogEntry, DecoderOperandAccess, DecoderOperandKind,
    DecoderOperandProfile, DecoderOperandProfileEntry, IcedInsn, MAX_INSTRUCTION_BYTES,
};
use crate::x86::manifest::{
    X86_FEATURE_ADX, X86_FEATURE_APX_F, X86_FEATURE_APX_NCI_NDD_NF, X86_FEATURE_BMI1,
    X86_FEATURE_LZCNT, X86_FEATURE_MOVBE, X86_FEATURE_MOVRS, X86_FEATURE_POPCNT,
    X86_PROFILE_OTHER_EXTENSION,
};
use crate::x86::regmap;
use architectura_core::{
    AddrSpace, DecodeFeature, DecodedImmediate, DecoderFailure, DecoderFailureKind,
    EnabledFeatures, FlowClass, MemoryView, OperandView, RegisterDesc, Segment, Writeback,
};

#[derive(Clone, Copy)]
enum Operation {
    Add,
    Or,
    Adc,
    Sbb,
    And,
    Sub,
    Xor,
    Inc,
    Dec,
    Not,
    Neg,
    Rol,
    Ror,
    Rcl,
    Rcr,
    Shl,
    Shr,
    Sar,
    Shld,
    Shrd,
    Mul,
    ImulOne,
    Div,
    Idiv,
    Imul,
    ImulImmediate,
    Adcx,
    Adox,
    Popcnt,
    Tzcnt,
    Lzcnt,
    Movbe,
    Movrs,
    Crc32,
}

impl Operation {
    const BINARY: [Self; 7] = [
        Self::Add,
        Self::Or,
        Self::Adc,
        Self::Sbb,
        Self::And,
        Self::Sub,
        Self::Xor,
    ];

    const UNARY: [Self; 4] = [Self::Inc, Self::Dec, Self::Not, Self::Neg];
    const GROUP2: [Self; 8] = [
        Self::Rol,
        Self::Ror,
        Self::Rcl,
        Self::Rcr,
        Self::Shl,
        Self::Shr,
        Self::Shl,
        Self::Sar,
    ];
    const DOUBLE_SHIFT: [Self; 2] = [Self::Shld, Self::Shrd];
    const MUL_DIV: [Self; 4] = [Self::Mul, Self::ImulOne, Self::Div, Self::Idiv];

    fn catalog_operations() -> impl Iterator<Item = Self> {
        Self::BINARY
            .into_iter()
            .chain(Self::UNARY)
            // Group 2 /6 is an alias of /4 and shares its form identity.
            .chain(
                Self::GROUP2
                    .into_iter()
                    .enumerate()
                    .filter_map(|(ext, op)| (ext != 6).then_some(op)),
            )
            .chain(Self::DOUBLE_SHIFT)
            .chain(Self::MUL_DIV)
            .chain([Self::Imul, Self::ImulImmediate, Self::Adcx, Self::Adox])
            .chain([
                Self::Popcnt,
                Self::Tzcnt,
                Self::Lzcnt,
                Self::Movbe,
                Self::Movrs,
                Self::Crc32,
            ])
    }

    const fn names(self) -> (&'static str, [&'static str; 4]) {
        macro_rules! names {
            ($name:literal) => {
                (
                    $name,
                    [
                        concat!("APX_", $name),
                        concat!("APX_", $name, "_NDD"),
                        concat!("APX_", $name, "_NF"),
                        concat!("APX_", $name, "_NDD_NF"),
                    ],
                )
            };
        }
        match self {
            Self::Add => names!("ADD"),
            Self::Or => names!("OR"),
            Self::Adc => names!("ADC"),
            Self::Sbb => names!("SBB"),
            Self::And => names!("AND"),
            Self::Sub => names!("SUB"),
            Self::Xor => names!("XOR"),
            Self::Inc => names!("INC"),
            Self::Dec => names!("DEC"),
            Self::Not => names!("NOT"),
            Self::Neg => names!("NEG"),
            Self::Rol => names!("ROL"),
            Self::Ror => names!("ROR"),
            Self::Rcl => names!("RCL"),
            Self::Rcr => names!("RCR"),
            Self::Shl => names!("SHL"),
            Self::Shr => names!("SHR"),
            Self::Sar => names!("SAR"),
            Self::Shld => names!("SHLD"),
            Self::Shrd => names!("SHRD"),
            Self::Mul => names!("MUL"),
            Self::ImulOne => (
                "IMUL",
                [
                    "APX_IMUL_ONE",
                    "APX_IMUL_ONE",
                    "APX_IMUL_ONE_NF",
                    "APX_IMUL_ONE_NF",
                ],
            ),
            Self::Div => names!("DIV"),
            Self::Idiv => names!("IDIV"),
            Self::Imul => names!("IMUL"),
            Self::ImulImmediate => (
                "IMUL",
                [
                    "APX_IMUL_IMM",
                    "APX_IMUL_IMM_ZU",
                    "APX_IMUL_IMM_NF",
                    "APX_IMUL_IMM_ZU_NF",
                ],
            ),
            Self::Adcx => names!("ADCX"),
            Self::Adox => names!("ADOX"),
            Self::Popcnt => names!("POPCNT"),
            Self::Tzcnt => names!("TZCNT"),
            Self::Lzcnt => names!("LZCNT"),
            Self::Movbe => names!("MOVBE"),
            Self::Movrs => names!("MOVRS"),
            Self::Crc32 => names!("CRC32"),
        }
    }

    const fn supports_nf(self) -> bool {
        !matches!(
            self,
            Self::Adc
                | Self::Sbb
                | Self::Not
                | Self::Rcl
                | Self::Rcr
                | Self::Adcx
                | Self::Adox
                | Self::Movbe
                | Self::Movrs
                | Self::Crc32
        )
    }

    const fn writes_implicit_registers(self) -> bool {
        matches!(self, Self::Mul | Self::ImulOne | Self::Div | Self::Idiv)
    }

    const fn supports_nd(self) -> bool {
        !self.writes_implicit_registers()
            && !matches!(
                self,
                Self::Popcnt | Self::Tzcnt | Self::Lzcnt | Self::Movbe | Self::Movrs | Self::Crc32
            )
    }

    const fn requires_nci(self, nd: bool) -> bool {
        match self {
            Self::Adcx | Self::Adox => nd,
            Self::Movbe | Self::Movrs | Self::Crc32 => false,
            _ => true,
        }
    }

    const fn inherited_feature(self) -> Option<DecodeFeature> {
        match self {
            Self::Adcx | Self::Adox => Some(X86_FEATURE_ADX),
            Self::Popcnt => Some(X86_FEATURE_POPCNT),
            Self::Tzcnt => Some(X86_FEATURE_BMI1),
            Self::Lzcnt => Some(X86_FEATURE_LZCNT),
            Self::Movbe => Some(X86_FEATURE_MOVBE),
            Self::Movrs => Some(X86_FEATURE_MOVRS),
            _ => None,
        }
    }

    const fn supports_width(self, width: u16) -> bool {
        match self {
            Self::Adcx | Self::Adox | Self::Crc32 => width >= 32,
            Self::Imul
            | Self::ImulImmediate
            | Self::Popcnt
            | Self::Tzcnt
            | Self::Lzcnt
            | Self::Movbe => width >= 16,
            _ => true,
        }
    }

    const fn encodings(self) -> &'static [Encoding] {
        match self {
            Self::Inc
            | Self::Dec
            | Self::Not
            | Self::Neg
            | Self::Mul
            | Self::ImulOne
            | Self::Div
            | Self::Idiv => &[Encoding::RmOnly],
            Self::Rol | Self::Ror | Self::Rcl | Self::Rcr | Self::Shl | Self::Shr | Self::Sar => &[
                Encoding::RmCount(Count::Imm8),
                Encoding::RmCount(Count::One),
                Encoding::RmCount(Count::Cl),
            ],
            Self::Shld | Self::Shrd => &[
                Encoding::RmRegCount(Count::Imm8),
                Encoding::RmRegCount(Count::Cl),
            ],
            Self::Imul | Self::Adcx | Self::Adox | Self::Popcnt | Self::Tzcnt | Self::Lzcnt => {
                &[Encoding::RegRm]
            }
            Self::Movrs => &[Encoding::RegRm, Encoding::LegacyRegRm],
            Self::ImulImmediate => &[Encoding::RegRmImmFull, Encoding::RegRmImm8],
            Self::Movbe => &[Encoding::RegRm, Encoding::RmReg],
            Self::Crc32 => &[Encoding::CrcRm8, Encoding::CrcRm16, Encoding::CrcRmNative],
            _ => &[
                Encoding::RmReg,
                Encoding::RegRm,
                Encoding::RmImm8,
                Encoding::RmImmFull,
            ],
        }
    }
}

#[derive(Clone, Copy)]
enum Count {
    One,
    Imm8,
    Cl,
}

impl Count {
    const fn name(self) -> &'static str {
        match self {
            Self::One => "ONE",
            Self::Imm8 => "I8",
            Self::Cl => "CL",
        }
    }
}

#[derive(Clone, Copy)]
enum Encoding {
    RmReg,
    RegRm,
    LegacyRegRm,
    RmImm8,
    RmImmFull,
    RmOnly,
    RmCount(Count),
    RmRegCount(Count),
    RegRmImm8,
    RegRmImmFull,
    CrcRm8,
    CrcRm16,
    CrcRmNative,
}

impl Encoding {
    const fn immediate_bits(self, width: u16) -> u16 {
        match self {
            Self::RmImm8
            | Self::RegRmImm8
            | Self::RmCount(Count::Imm8)
            | Self::RmRegCount(Count::Imm8) => 8,
            Self::RmImmFull | Self::RegRmImmFull if width == 16 => 16,
            Self::RmImmFull | Self::RegRmImmFull => 32,
            _ => 0,
        }
    }

    const fn supports_width(self, width: u16) -> bool {
        match self {
            Self::CrcRm16 => width == 32,
            Self::RmImmFull | Self::RmRegCount(_) => width != 8,
            _ => true,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct AluForm {
    operation: Operation,
    encoding: Encoding,
    width: u16,
    /// EVEX.ND selects zero-upper writeback for immediate IMUL.
    nd: bool,
    nf: bool,
}

impl AluForm {
    pub(super) const fn mnemonic(self) -> &'static str {
        if self.nd && matches!(self.operation, Operation::ImulImmediate) {
            "IMULZU"
        } else {
            self.operation.names().0
        }
    }

    pub(super) const fn semantic_row(self) -> &'static str {
        if matches!(self.encoding, Encoding::LegacyRegRm) {
            "MOVRS"
        } else {
            self.operation.names().1[self.nd as usize | ((self.nf as usize) << 1)]
        }
    }

    pub(super) fn decoder_name(self) -> String {
        let route = self.semantic_row();
        let width = self.width;
        match self.encoding {
            Encoding::RmReg => format!("{route}_RM_R_{width}"),
            Encoding::RegRm | Encoding::LegacyRegRm => format!("{route}_R_RM_{width}"),
            Encoding::CrcRm8 | Encoding::CrcRm16 | Encoding::CrcRmNative => {
                format!("{route}_R_{width}_RM_{}", self.rm_width())
            }
            Encoding::RmOnly => format!("{route}_RM_{width}"),
            Encoding::RmCount(count) => format!("{route}_RM_{}_{width}", count.name()),
            Encoding::RmRegCount(count) => format!("{route}_RM_R_{}_{width}", count.name()),
            Encoding::RegRmImm8 | Encoding::RegRmImmFull => {
                format!(
                    "{route}_R_RM_I{}_{width}",
                    self.encoding.immediate_bits(width)
                )
            }
            encoding => format!("{route}_RM_I{}_{width}", encoding.immediate_bits(width)),
        }
    }

    pub(super) const fn operand_count(self) -> usize {
        let explicit = match self.encoding {
            Encoding::RmOnly => 1,
            Encoding::RmRegCount(_) | Encoding::RegRmImm8 | Encoding::RegRmImmFull => 3,
            _ => 2,
        };
        explicit + self.has_new_destination() as usize
    }

    pub(super) const fn width(self) -> u16 {
        self.width
    }

    const fn rm_width(self) -> u16 {
        match self.encoding {
            Encoding::CrcRm8 => 8,
            Encoding::CrcRm16 => 16,
            _ => self.width,
        }
    }

    pub(super) const fn zero_upper(self) -> bool {
        self.nd
    }

    const fn has_new_destination(self) -> bool {
        self.nd && !matches!(self.operation, Operation::ImulImmediate)
    }

    fn operand_fields(self) -> [OperandField; 4] {
        use OperandField as Field;
        let (first, second, third) = match self.encoding {
            Encoding::RmOnly => (Field::Rm, Field::Rm, Field::Rm),
            Encoding::RmReg => (Field::Rm, Field::Register, Field::Rm),
            Encoding::RegRm
            | Encoding::LegacyRegRm
            | Encoding::CrcRm8
            | Encoding::CrcRm16
            | Encoding::CrcRmNative => (Field::Register, Field::Rm, Field::Rm),
            Encoding::RmImm8 | Encoding::RmImmFull => (Field::Rm, Field::Immediate, Field::Rm),
            Encoding::RmCount(count) => (Field::Rm, Field::Count(count), Field::Rm),
            Encoding::RmRegCount(count) => (Field::Rm, Field::Register, Field::Count(count)),
            Encoding::RegRmImm8 | Encoding::RegRmImmFull => {
                (Field::Register, Field::Rm, Field::Immediate)
            }
        };
        if self.has_new_destination() {
            [Field::NewDestination, first, second, third]
        } else {
            [first, second, third, third]
        }
    }

    fn operand_profile(self, rm_kind: DecoderOperandKind) -> DecoderOperandProfile {
        use DecoderOperandAccess as Access;
        use DecoderOperandKind as Kind;
        let mut operands: Vec<_> = self.operand_fields()[..self.operand_count()]
            .iter()
            .map(|&field| {
                let (kind, bits) = match field {
                    OperandField::Rm => (rm_kind, self.rm_width()),
                    OperandField::Immediate => (Kind::Immediate, self.width),
                    OperandField::Count(Count::Cl) => (Kind::Register, 8),
                    OperandField::Count(_) => (Kind::Immediate, 8),
                    _ => (Kind::Register, self.width),
                };
                DecoderOperandProfileEntry {
                    kind,
                    bits,
                    access: Access::Read,
                    memory_index_width: None,
                }
            })
            .collect();
        operands[0].access = if self.operation.writes_implicit_registers() {
            Access::Read
        } else if self.has_new_destination()
            || matches!(
                self.operation,
                Operation::ImulImmediate
                    | Operation::Popcnt
                    | Operation::Tzcnt
                    | Operation::Lzcnt
                    | Operation::Movbe
                    | Operation::Movrs
            )
        {
            Access::Write
        } else {
            Access::ReadWrite
        };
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
            operand_profiles: if matches!(self.operation, Operation::Movrs) {
                vec![self.operand_profile(DecoderOperandKind::Memory)]
            } else {
                vec![
                    self.operand_profile(DecoderOperandKind::Register),
                    self.operand_profile(DecoderOperandKind::Memory),
                ]
            },
        }
    }
}

pub(super) fn catalog() -> impl Iterator<Item = DecoderCatalogEntry> {
    Operation::catalog_operations().flat_map(|operation| {
        [8, 16, 32, 64]
            .into_iter()
            .filter(move |&width| operation.supports_width(width))
            .flat_map(move |width| {
                operation
                    .encodings()
                    .iter()
                    .copied()
                    .filter(move |encoding| encoding.supports_width(width))
                    .flat_map(move |encoding| {
                        [(false, false), (true, false), (false, true), (true, true)]
                            .into_iter()
                            .filter(move |&(nd, nf)| {
                                (!nd || operation.supports_nd()) && (!nf || operation.supports_nf())
                            })
                            .map(move |(nd, nf)| {
                                AluForm {
                                    operation,
                                    encoding,
                                    width,
                                    nd,
                                    nf,
                                }
                                .catalog_entry()
                            })
                    })
            })
    })
}

#[derive(Clone, Copy)]
pub(super) enum RmOperand {
    Register(u8),
    Memory(MemoryView),
}

impl RmOperand {
    pub(super) fn operand(self, bits: u16) -> OperandView {
        match self {
            Self::Register(id) => OperandView::Register(regmap::gpr(u32::from(id), bits)),
            Self::Memory(memory) => OperandView::Memory(memory),
        }
    }

    pub(super) fn resolve_ip_relative(&mut self, next_address: u64, address_bits: u16) {
        let Self::Memory(memory) = self else {
            unreachable!("an IP-relative APX operand must reference memory");
        };
        let target = next_address.wrapping_add_signed(memory.displacement);
        memory.displacement = if address_bits == 32 {
            i64::from(target as u32)
        } else {
            target as i64
        };
    }
}

#[derive(Clone, Copy)]
enum OperandField {
    NewDestination,
    Rm,
    Register,
    Immediate,
    Count(Count),
}

#[derive(Clone, Copy)]
pub(super) struct AluInsn {
    form: AluForm,
    rm: RmOperand,
    register: RegisterDesc,
    immediate: u64,
    new_destination: u8,
    address_bits: u16,
}

impl AluInsn {
    pub(super) const fn form(self) -> AluForm {
        self.form
    }

    pub(super) const fn address_bits(self) -> u16 {
        self.address_bits
    }

    pub(super) fn operand(self, index: usize) -> OperandView {
        let bits = self.form.width;
        let register = |id| OperandView::Register(regmap::gpr(u32::from(id), bits));
        let immediate = |value, width| {
            OperandView::Immediate(
                DecodedImmediate::try_from_u64(value, width)
                    .expect("APX ALU immediate normalized to the operand width"),
            )
        };
        match self.form.operand_fields()[index] {
            OperandField::NewDestination => register(self.new_destination),
            OperandField::Rm => self.rm.operand(self.form.rm_width()),
            OperandField::Register => OperandView::Register(self.register),
            OperandField::Immediate => immediate(self.immediate, bits),
            OperandField::Count(Count::One) => immediate(1, 8),
            OperandField::Count(Count::Imm8) => immediate(self.immediate & 0xff, 8),
            OperandField::Count(Count::Cl) => OperandView::Register(regmap::gpr(regmap::RCX, 8)),
        }
    }

    pub(super) fn disassembly(self) -> String {
        let operands: Vec<_> = (0..self.form.operand_count())
            .map(|index| match self.operand(index) {
                OperandView::Register(reg) if reg.id.offset == 8 => {
                    ["ah", "ch", "dh", "bh"][reg.id.cid as usize].to_owned()
                }
                OperandView::Register(reg) => apx_gpr_name(reg.id.cid as u8, reg.bits),
                OperandView::Memory(memory) => format_memory(memory),
                OperandView::Immediate(value) => {
                    format!(
                        "{:#x}",
                        value.try_u64().expect("APX ALU immediate fits u64")
                    )
                }
                _ => unreachable!("unsupported APX ALU operand"),
            })
            .collect();
        let mnemonic = self.form.mnemonic().to_ascii_lowercase();
        let decorator = if self.form.nf { "{nf} " } else { "" };
        format!("{decorator}{mnemonic} {}", operands.join(","))
    }
}

pub(super) fn format_memory(memory: MemoryView) -> String {
    let size = match memory.size_bits {
        8 => "byte",
        16 => "word",
        32 => "dword",
        64 => "qword",
        128 => "xmmword",
        512 => "zmmword",
        _ => unreachable!("unsupported APX memory width"),
    };
    let segment = match memory.segment {
        Some(Segment::Fs) => "fs:",
        Some(Segment::Gs) => "gs:",
        _ => "",
    };
    let address = format_memory_address(memory);
    format!("{size} ptr {segment}[{address}]")
}

pub(super) fn format_memory_address(memory: MemoryView) -> String {
    let mut address = String::new();
    if let Some(base) = memory.base {
        address.push_str(&apx_gpr_name(base.id.cid as u8, base.bits));
    }
    if let Some((index, scale)) = memory.index {
        if !address.is_empty() {
            address.push('+');
        }
        address.push_str(&apx_gpr_name(index.id.cid as u8, index.bits));
        if scale != 1 {
            address.push_str(&format!("*{scale}"));
        }
    }
    if address.is_empty() {
        address = format!("{:#x}", memory.displacement as u64);
    } else if memory.displacement != 0 {
        let sign = if memory.displacement < 0 { '-' } else { '+' };
        address.push_str(&format!("{sign}{:#x}", memory.displacement.unsigned_abs()));
    }
    address
}

fn decode_opcode(
    opcode: u8,
    extension: u8,
    pp: u8,
    wide: bool,
) -> Option<(Operation, Encoding, bool)> {
    use Count::{Cl, Imm8, One};
    use Encoding::{RegRm, RmCount, RmImm8, RmImmFull, RmOnly, RmReg, RmRegCount};
    use Operation::{Shld, Shrd};
    let byte = opcode & 1 == 0;
    Some(match opcode {
        0x00..=0x33 if opcode & 7 < 4 => {
            let operation = Operation::BINARY[usize::from(opcode >> 3)];
            let encoding = if opcode & 2 == 0 { RmReg } else { RegRm };
            (operation, encoding, byte)
        }
        0x80 | 0x81 | 0x83 => {
            let operation = *Operation::BINARY.get(usize::from(extension))?;
            let encoding = if opcode == 0x81 { RmImmFull } else { RmImm8 };
            (operation, encoding, byte)
        }
        0xfe | 0xff if extension < 2 => (Operation::UNARY[usize::from(extension)], RmOnly, byte),
        0xf6 | 0xf7 if matches!(extension, 2 | 3) => {
            (Operation::UNARY[usize::from(extension)], RmOnly, byte)
        }
        0xf6 | 0xf7 if extension >= 4 => {
            (Operation::MUL_DIV[usize::from(extension - 4)], RmOnly, byte)
        }
        0x60 => (Operation::Movbe, RegRm, false),
        0x61 => (Operation::Movbe, RmReg, false),
        0x66 if pp == 2 => (Operation::Adox, RegRm, false),
        0x66 if pp == 1 => (Operation::Adcx, RegRm, false),
        0x69 => (Operation::ImulImmediate, Encoding::RegRmImmFull, false),
        0x6b => (Operation::ImulImmediate, Encoding::RegRmImm8, false),
        0x88 => (Operation::Popcnt, RegRm, false),
        0x8a | 0x8b => (Operation::Movrs, RegRm, byte),
        0xaf => (Operation::Imul, RegRm, false),
        0xf0 if pp == 0 => (Operation::Crc32, Encoding::CrcRm8, false),
        0xf1 if pp == 1 && !wide => (Operation::Crc32, Encoding::CrcRm16, false),
        0xf1 if pp <= 1 => (Operation::Crc32, Encoding::CrcRmNative, false),
        0xf4 => (Operation::Tzcnt, RegRm, false),
        0xf5 => (Operation::Lzcnt, RegRm, false),
        0xc0 | 0xc1 | 0xd0..=0xd3 => {
            let count = match opcode {
                0xc0 | 0xc1 => Imm8,
                0xd0 | 0xd1 => One,
                _ => Cl,
            };
            (
                Operation::GROUP2[usize::from(extension)],
                RmCount(count),
                byte,
            )
        }
        // Intel APX gives the immediate forms map-4 opcodes 24 and 2C.
        0x24 => (Shld, RmRegCount(Imm8), false),
        0x2c => (Shrd, RmRegCount(Imm8), false),
        0xa5 => (Shld, RmRegCount(Cl), false),
        0xad => (Shrd, RmRegCount(Cl), false),
        _ => return None,
    })
}

/// Intel APX rev. 9 §6 and class APX-EVEX-INT.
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
    let wide = p1 & 0x80 != 0;
    let Some(&modrm) = rest.get(5) else {
        return (0..8)
            .any(|extension| decode_opcode(opcode, extension, pp, wide).is_some())
            .then(|| Err(incomplete()));
    };
    let extension = (modrm >> 3) & 7;
    let (operation, encoding, byte) = decode_opcode(opcode, extension, pp, wide)?;
    let nd = p2 & 0x10 != 0;
    let nf = p2 & 4 != 0;
    let new_destination = evex_v(p1, p2);
    let mod_bits = modrm >> 6;
    let head_len = prefixes.len() + 6;
    if head_len > MAX_INSTRUCTION_BYTES {
        return Some(Err(incomplete()));
    }
    let invalid_pp = match operation {
        Operation::Adcx => pp != 1,
        Operation::Adox => pp != 2,
        _ => pp > 1 || byte && pp != 0,
    };
    let reserved_v = !nd || matches!(operation, Operation::ImulImmediate);
    let invalid_movrs = matches!(operation, Operation::Movrs) && (mod_bits == 3 || byte && wide);
    if p2 & 0xe3 != 0
        || reserved_v && new_destination != 0
        || nd && !operation.supports_nd()
        || nf && !operation.supports_nf()
        || mod_bits == 3 && p1 & 4 == 0
        || invalid_pp
        || invalid_movrs
        || prefixes
            .iter()
            .any(|&prefix| matches!(prefix, 0x40..=0x4f | 0x66 | 0xf0 | 0xf2 | 0xf3))
    {
        return Some(Ok(IcedInsn::undefined_opcode(address, head_len, 64, bytes)));
    }
    let word_prefix = pp == 1
        && !matches!(
            operation,
            Operation::Adcx | Operation::Adox | Operation::Crc32
        );
    let width = match (byte, wide, word_prefix) {
        (true, _, _) => 8,
        (false, true, _) => 64,
        (false, false, true) => 16,
        _ => 32,
    };
    let form = AluForm {
        operation,
        encoding,
        width,
        nd,
        nf,
    };
    let address_bits = if prefixes.contains(&0x67) { 32 } else { 64 };
    let mut remaining = &rest[6..];
    let Some((mut rm, ip_relative)) = decode_rm(
        p0,
        p1,
        modrm,
        prefixes,
        address_bits,
        form.rm_width(),
        &mut remaining,
    ) else {
        return Some(Err(incomplete()));
    };
    let immediate = match encoding.immediate_bits(width) {
        0 => 0,
        encoded_bits => {
            let Some(value) = read_signed(&mut remaining, encoded_bits) else {
                return Some(Err(incomplete()));
            };
            let mask = u64::MAX >> (64 - width);
            value as u64 & mask
        }
    };
    let len = bytes.len() - remaining.len();
    if len > MAX_INSTRUCTION_BYTES {
        return Some(Err(incomplete()));
    }
    // Intel rev. 9 §6 lists the CPUID requirements for promoted forms.
    let missing_feature = !features.contains(X86_FEATURE_APX_F)
        || operation
            .inherited_feature()
            .is_some_and(|feature| !features.contains(feature))
        || operation.requires_nci(nd) && !features.contains(X86_FEATURE_APX_NCI_NDD_NF);
    if missing_feature {
        return Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    }
    if ip_relative {
        rm.resolve_ip_relative(address.wrapping_add(len as u64), address_bits);
    }
    let insn = AluInsn {
        form,
        rm,
        register: regmap::gpr(u32::from(evex_register(p0, modrm)), width),
        immediate,
        new_destination,
        address_bits,
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(ApxInsn::Alu(insn)),
    )))
}

pub(super) fn evex_v(p1: u8, p2: u8) -> u8 {
    ((!p1 >> 3) & 15) | ((!p2 & 8) << 1)
}

/// Intel ISE MOVRS also has a legacy opcode in map 0F38, independent
/// of APX state and limited to 64-bit mode.
pub(super) fn decode_legacy_movrs(
    bytes: &[u8],
    address: u64,
    features: &EnabledFeatures,
    prefixes: &[u8],
    rest: &[u8],
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let [0x0f, 0x38, opcode @ (0x8a | 0x8b), ..] = *rest else {
        return None;
    };
    let incomplete = || {
        let kind = if bytes.len() < MAX_INSTRUCTION_BYTES {
            DecoderFailureKind::TruncatedInput
        } else {
            DecoderFailureKind::InvalidEncoding
        };
        Some(Err(DecoderFailure::new(kind, address, bytes.len())))
    };
    let Some((&modrm, mut remaining)) = rest[3..].split_first() else {
        return incomplete();
    };
    let head_len = prefixes.len() + 4;
    if head_len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    if modrm >> 6 == 3
        || prefixes
            .iter()
            .any(|&byte| matches!(byte, 0xf0 | 0xf2 | 0xf3))
    {
        return Some(Ok(IcedInsn::undefined_opcode(address, head_len, 64, bytes)));
    }
    let rex = prefixes
        .last()
        .copied()
        .filter(|&byte| matches!(byte, 0x40..=0x4f))
        .unwrap_or(0);
    let width = match (opcode, rex & 8 != 0, prefixes.contains(&0x66)) {
        (0x8a, _, _) => 8,
        (_, true, _) => 64,
        (_, false, true) => 16,
        _ => 32,
    };
    let address_bits = if prefixes.contains(&0x67) { 32 } else { 64 };
    // REX.R/X/B feed the same ModRM and SIB extensions as EVEX.R3/X3/B3.
    let p0 = 0xf4 ^ ((rex & 7) << 5);
    let Some((mut rm, ip_relative)) =
        decode_rm(p0, 4, modrm, prefixes, address_bits, width, &mut remaining)
    else {
        return incomplete();
    };
    let len = bytes.len() - remaining.len();
    if len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    if !features.contains(X86_FEATURE_MOVRS) {
        return Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    }
    if ip_relative {
        rm.resolve_ip_relative(address.wrapping_add(len as u64), address_bits);
    }
    let id = evex_register(p0, modrm);
    let register = if width == 8 && rex == 0 && id >= 4 {
        let mut high_byte = regmap::gpr(u32::from(id - 4), 8);
        high_byte.id = high_byte.id.at_offset(8);
        high_byte
    } else {
        regmap::gpr(u32::from(id), width)
    };
    let insn = AluInsn {
        form: AluForm {
            operation: Operation::Movrs,
            encoding: Encoding::LegacyRegRm,
            width,
            nd: false,
            nf: false,
        },
        rm,
        register,
        immediate: 0,
        new_destination: 0,
        address_bits,
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(ApxInsn::Alu(insn)),
    )))
}

pub(super) fn evex_register(p0: u8, modrm: u8) -> u8 {
    ((modrm >> 3) & 7) | ((!p0 & 0x80) >> 4) | (!p0 & 0x10)
}

pub(super) fn decode_rm(
    p0: u8,
    p1: u8,
    modrm: u8,
    prefixes: &[u8],
    address_bits: u16,
    width: u16,
    bytes: &mut &[u8],
) -> Option<(RmOperand, bool)> {
    let base_extension = ((!p0 & 0x20) >> 2) | ((p0 & 8) << 1);
    let raw_rm = modrm & 7;
    let mod_bits = modrm >> 6;
    if mod_bits == 3 {
        return Some((RmOperand::Register(raw_rm | base_extension), false));
    }
    let index_extension = ((!p0 & 0x40) >> 3) | ((!p1 & 4) << 2);
    let (memory, ip_relative) = memory_operand(
        prefixes,
        address_bits,
        width,
        mod_bits,
        raw_rm,
        base_extension,
        index_extension,
        bytes,
    )?;
    Some((RmOperand::Memory(memory), ip_relative))
}

fn memory_operand(
    prefixes: &[u8],
    address_bits: u16,
    width: u16,
    mod_bits: u8,
    raw_rm: u8,
    base_extension: u8,
    index_extension: u8,
    bytes: &mut &[u8],
) -> Option<(MemoryView, bool)> {
    let addr_reg = |id| regmap::gpr(u32::from(id), address_bits);
    let (raw_base, index) = if raw_rm == 4 {
        let (&sib, rest) = bytes.split_first()?;
        *bytes = rest;
        let index = ((sib >> 3) & 7) | index_extension;
        let scale = 1 << (sib >> 6);
        (sib & 7, (index != 4).then(|| (addr_reg(index), scale)))
    } else {
        (raw_rm, None)
    };
    let no_base = mod_bits == 0 && raw_base == 5;
    let ip_relative = no_base && raw_rm != 4;
    let base_id = raw_base | base_extension;
    let base = (!no_base).then(|| addr_reg(base_id));
    let displacement = match mod_bits {
        0 if no_base => read_signed(bytes, 32)?,
        0 => 0,
        1 => read_signed(bytes, 8)?,
        _ => read_signed(bytes, 32)?,
    };
    // An address-size override zero-extends the absolute disp32-only form.
    // With a GPR base or index, its width instead drives address wrapping.
    let displacement = if address_bits == 32 && no_base && index.is_none() && !ip_relative {
        i64::from(displacement as u32)
    } else {
        displacement
    };
    let segment = prefixes
        .iter()
        .rev()
        .find_map(|prefix| match prefix {
            0x64 => Some(Segment::Fs),
            0x65 => Some(Segment::Gs),
            _ => None,
        })
        .unwrap_or(if matches!(base_id, 4 | 5) && base.is_some() {
            Segment::Ss
        } else {
            Segment::Ds
        });
    Some((
        MemoryView {
            base,
            index,
            index_signed: false,
            displacement,
            size_bits: width,
            segment: Some(segment),
            writeback: Writeback::None,
            space: AddrSpace::Data,
        },
        ip_relative,
    ))
}

pub(super) fn read_signed(bytes: &mut &[u8], bits: u16) -> Option<i64> {
    let value = match bits {
        8 => i64::from(*bytes.first()? as i8),
        16 => i64::from(i16::from_le_bytes(*bytes.first_chunk::<2>()?)),
        32 => i64::from(i32::from_le_bytes(*bytes.first_chunk::<4>()?)),
        _ => unreachable!("unsupported APX encoded displacement or immediate width"),
    };
    *bytes = &bytes[usize::from(bits / 8)..];
    Some(value)
}
