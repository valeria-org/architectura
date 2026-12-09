//! Immediate MSR accesses and user-MSR encodings outside iced-x86's catalog.

use super::apx_alu::{evex_register, evex_v};
use super::{
    apx_gpr_name, index_of, ApxInsn, DecoderCatalogEntry, DecoderOperandAccess, DecoderOperandKind,
    DecoderOperandProfile, DecoderOperandProfileEntry, IcedInsn, MAX_INSTRUCTION_BYTES,
};
use crate::x86::manifest::{
    X86_FEATURE_APX_F, X86_FEATURE_MSR_IMM, X86_FEATURE_USER_MSR, X86_PROFILE_OTHER_EXTENSION,
};
use crate::x86::regmap;
use architectura_core::{
    DecodeFeature, DecodedImmediate, DecoderFailure, DecoderFailureKind, EnabledFeatures,
    FlowClass, OperandView,
};

#[derive(Clone, Copy)]
enum Operation {
    Rdmsr,
    Wrmsrns,
    Urdmsr,
    Uwrmsr,
}

impl Operation {
    fn decode(user: bool, pp: u8) -> Option<Self> {
        Some(match (user, pp) {
            (false, 3) => Self::Rdmsr,
            (false, 2) => Self::Wrmsrns,
            (true, 3) => Self::Urdmsr,
            (true, 2) => Self::Uwrmsr,
            _ => return None,
        })
    }

    const fn mnemonic(self) -> &'static str {
        match self {
            Self::Rdmsr => "RDMSR",
            Self::Wrmsrns => "WRMSRNS",
            Self::Urdmsr => "URDMSR",
            Self::Uwrmsr => "UWRMSR",
        }
    }

    const fn is_read(self) -> bool {
        matches!(self, Self::Rdmsr | Self::Urdmsr)
    }

    const fn feature(self) -> DecodeFeature {
        match self {
            Self::Rdmsr | Self::Wrmsrns => X86_FEATURE_MSR_IMM,
            Self::Urdmsr | Self::Uwrmsr => X86_FEATURE_USER_MSR,
        }
    }
}

#[derive(Clone, Copy)]
enum Encoding {
    Legacy,
    Vex,
    EvexRegister,
    EvexImmediate,
}

impl Encoding {
    const fn has_immediate(self) -> bool {
        matches!(self, Self::Vex | Self::EvexImmediate)
    }

    const fn requires_apx(self) -> bool {
        matches!(self, Self::EvexRegister | Self::EvexImmediate)
    }
}

#[derive(Clone, Copy)]
pub(super) struct MsrForm {
    operation: Operation,
    encoding: Encoding,
}

impl MsrForm {
    pub(super) const fn mnemonic(self) -> &'static str {
        self.operation.mnemonic()
    }

    pub(super) const fn semantic_row(self) -> &'static str {
        use Encoding::{EvexImmediate, EvexRegister, Legacy, Vex};
        use Operation::{Rdmsr, Urdmsr, Uwrmsr, Wrmsrns};
        match (self.operation, self.encoding) {
            (Rdmsr, EvexImmediate) => "APX_RDMSR_IMM",
            (Rdmsr, Vex) => "VEX_RDMSR_IMM",
            (Wrmsrns, EvexImmediate) => "APX_WRMSRNS_IMM",
            (Wrmsrns, Vex) => "VEX_WRMSRNS_IMM",
            (Urdmsr, EvexRegister) => "URDMSR",
            (Urdmsr, EvexImmediate) => "URDMSR_IMM",
            (Urdmsr, Legacy) => "LEGACY_URDMSR",
            (Urdmsr, Vex) => "VEX_URDMSR_IMM",
            (Uwrmsr, EvexRegister) => "UWRMSR",
            (Uwrmsr, EvexImmediate) => "UWRMSR_IMM",
            (Uwrmsr, Legacy) => "LEGACY_UWRMSR",
            (Uwrmsr, Vex) => "VEX_UWRMSR_IMM",
            _ => unreachable!(),
        }
    }

    pub(super) fn decoder_name(self) -> String {
        let route = self.semantic_row();
        match (self.operation.is_read(), self.encoding.has_immediate()) {
            (true, true) => format!("{route}_R64_I32"),
            (false, true) => format!("{route}_I32_R64"),
            (_, false) => format!("{route}_R64_R64"),
        }
    }

    fn catalog_entry(self) -> DecoderCatalogEntry {
        use DecoderOperandAccess::{Read, Write};
        use DecoderOperandKind::{Immediate, Register};
        let data = DecoderOperandProfileEntry {
            kind: Register,
            bits: 64,
            access: if self.operation.is_read() {
                Write
            } else {
                Read
            },
            memory_index_width: None,
        };
        let (kind, bits) = if self.encoding.has_immediate() {
            (Immediate, 32)
        } else {
            (Register, 64)
        };
        let selector = DecoderOperandProfileEntry {
            kind,
            bits,
            access: Read,
            memory_index_width: None,
        };
        let operands = if self.operation.is_read() {
            vec![data, selector]
        } else {
            vec![selector, data]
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
                dominant_width: 64,
                has_predicate: false,
                vector_shape: None,
                has_write_mask: false,
            }],
        }
    }
}

pub(super) fn catalog() -> impl Iterator<Item = DecoderCatalogEntry> {
    use Encoding::{EvexImmediate, EvexRegister, Legacy, Vex};
    use Operation::{Rdmsr, Urdmsr, Uwrmsr, Wrmsrns};
    [
        (Rdmsr, EvexImmediate),
        (Rdmsr, Vex),
        (Wrmsrns, EvexImmediate),
        (Wrmsrns, Vex),
        (Urdmsr, EvexRegister),
        (Urdmsr, EvexImmediate),
        (Urdmsr, Legacy),
        (Urdmsr, Vex),
        (Uwrmsr, EvexRegister),
        (Uwrmsr, EvexImmediate),
        (Uwrmsr, Legacy),
        (Uwrmsr, Vex),
    ]
    .into_iter()
    .map(|(operation, encoding)| {
        MsrForm {
            operation,
            encoding,
        }
        .catalog_entry()
    })
}

#[derive(Clone, Copy)]
pub(super) struct MsrInsn {
    form: MsrForm,
    data_register: u8,
    selector: u32,
}

impl MsrInsn {
    pub(super) const fn form(self) -> MsrForm {
        self.form
    }

    pub(super) fn operand(self, index: usize) -> OperandView {
        let data_index = if self.form.operation.is_read() { 0 } else { 1 };
        if index == data_index {
            OperandView::Register(regmap::gpr(u32::from(self.data_register), 64))
        } else if self.form.encoding.has_immediate() {
            OperandView::Immediate(
                DecodedImmediate::try_from_u64(u64::from(self.selector), 32)
                    .expect("an immediate MSR selector is unsigned imm32"),
            )
        } else {
            OperandView::Register(regmap::gpr(self.selector, 64))
        }
    }

    pub(super) fn disassembly(self) -> String {
        let render = |index| match self.operand(index) {
            OperandView::Register(reg) => apx_gpr_name(reg.id.cid as u8, reg.bits),
            OperandView::Immediate(_) => format!("{:#x}", self.selector),
            _ => unreachable!(),
        };
        let mnemonic = self.form.mnemonic().to_ascii_lowercase();
        format!("{mnemonic} {},{}", render(0), render(1))
    }
}

struct Header {
    form: MsrForm,
    modrm_index: usize,
    reg_extension: u8,
    rm_extension: u8,
    invalid: bool,
}

fn header(prefixes: &[u8], rest: &[u8]) -> Option<Header> {
    let invalid_vector_prefix = prefixes
        .iter()
        .any(|&byte| matches!(byte, 0x40..=0x4f | 0x66 | 0xf0 | 0xf2 | 0xf3));
    Some(match *rest {
        [0x62, p0, p1, p2, opcode, ..] => {
            let (encoding, user) = match (p0 & 7, opcode) {
                (4, 0xf8) => (Encoding::EvexRegister, true),
                (7, 0xf6) => (Encoding::EvexImmediate, false),
                (7, 0xf8) => (Encoding::EvexImmediate, true),
                _ => return None,
            };
            let operation = Operation::decode(user, p1 & 3)?;
            Header {
                form: MsrForm {
                    operation,
                    encoding,
                },
                modrm_index: 5,
                reg_extension: evex_register(p0, 0),
                rm_extension: ((!p0 & 0x20) >> 2) | ((p0 & 8) << 1),
                invalid: p2 != 8
                    || evex_v(p1, p2) != 0
                    || p1 & 4 == 0
                    || user && p1 & 0x80 != 0
                    || invalid_vector_prefix,
            }
        }
        [0xc4, p0, p1, opcode @ (0xf6 | 0xf8), ..] if p0 & 0x1f == 7 => {
            let operation = Operation::decode(opcode == 0xf8, p1 & 3)?;
            Header {
                form: MsrForm {
                    operation,
                    encoding: Encoding::Vex,
                },
                modrm_index: 4,
                reg_extension: (!p0 & 0x80) >> 4,
                rm_extension: (!p0 & 0x20) >> 2,
                // SDM Rev. 093 and Bochs require W=0 for these VEX forms.
                invalid: p1 & 0xfc != 0x78 || invalid_vector_prefix,
            }
        }
        [0x0f, 0x38, 0xf8, ..] => {
            let pp = prefixes.iter().rev().find_map(|&byte| match byte {
                0xf2 => Some(3),
                0xf3 => Some(2),
                _ => None,
            })?;
            let operation = Operation::decode(true, pp)?;
            let rex = prefixes
                .last()
                .copied()
                .filter(|&byte| matches!(byte, 0x40..=0x4f))
                .unwrap_or(0);
            Header {
                form: MsrForm {
                    operation,
                    encoding: Encoding::Legacy,
                },
                modrm_index: 3,
                reg_extension: (rex & 4) << 1,
                rm_extension: (rex & 1) << 3,
                invalid: prefixes.contains(&0xf0),
            }
        }
        _ => return None,
    })
}

/// Intel APX rev. 9 §§4.2.21–22, 6.49, 6.68–70 and the SDM legacy/VEX forms.
pub(super) fn decode(
    bytes: &[u8],
    address: u64,
    features: &EnabledFeatures,
    prefixes: &[u8],
    rest: &[u8],
) -> Option<Result<IcedInsn, DecoderFailure>> {
    let Header {
        form,
        modrm_index,
        reg_extension,
        rm_extension,
        invalid,
    } = header(prefixes, rest)?;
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
    let has_immediate = form.encoding.has_immediate();
    let register_form = modrm >> 6 == 3;
    if !has_immediate && !register_form {
        // The F8 memory slots belong to ENQCMD and ENQCMDS.
        return None;
    }
    let head_len = prefixes.len() + modrm_index + 1;
    if head_len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    let reg = (modrm >> 3) & 7;
    if invalid || !register_form || has_immediate && reg != 0 {
        return Some(Ok(IcedInsn::undefined_opcode(address, head_len, 64, bytes)));
    }
    let (selector, len) = if has_immediate {
        let Some(immediate) = rest[modrm_index + 1..].first_chunk::<4>() else {
            return incomplete();
        };
        (u32::from_le_bytes(*immediate), head_len + 4)
    } else {
        // Both register forms put the selector in ModRM.reg and the data
        // GPR in ModRM.r/m, including the read form.
        (u32::from(reg | reg_extension), head_len)
    };
    if len > MAX_INSTRUCTION_BYTES {
        return incomplete();
    }
    if !features.contains(form.operation.feature())
        || form.encoding.requires_apx() && !features.contains(X86_FEATURE_APX_F)
    {
        return Some(Ok(IcedInsn::undefined_opcode(address, len, 64, bytes)));
    }
    let insn = MsrInsn {
        form,
        data_register: (modrm & 7) | rm_extension,
        selector,
    };
    Some(Ok(IcedInsn::without_iced_code(
        address,
        len,
        64,
        bytes,
        Some(ApxInsn::Msr(insn)),
    )))
}
