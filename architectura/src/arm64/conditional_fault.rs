//! FEAT_CFLT encodings and operand normalization.

use super::regmap::{gpr, XZR};
use architectura_core::{DecodedImmediate, OperandView, SemProgram};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionalFault {
    Compare {
        mnemonic: &'static str,
        registers: bool,
    },
    Bit {
        nonzero: bool,
    },
    Flags,
}

impl ConditionalFault {
    pub fn decode(word: u32) -> Option<Self> {
        if word & 0xffe0_0010 == 0xd420_0010 {
            return Some(Self::Flags);
        }
        if word & 0x7f07_f3c0 == 0x7600_0240 {
            return Some(Self::Bit {
                nonzero: word & 0x20 != 0,
            });
        }
        let comparison = ((word >> 21) & 7) as usize;
        let (mnemonic, registers) = if word & 0x7f00_f3e0 == 0x7600_0200 {
            let names = [
                "CFLTGT", "CFLTGE", "CFLTHI", "CFLTHS", "", "", "CFLTEQ", "CFLTNE",
            ];
            (names[comparison], true)
        } else if word & 0x7f00_f200 == 0x7600_0000 {
            let names = [
                "CFLTGT", "CFLTLT", "CFLTHI", "CFLTLO", "CFLTEQ", "CFLTNE", "", "",
            ];
            (names[comparison], false)
        } else {
            return None;
        };
        (!mnemonic.is_empty()).then_some(Self::Compare {
            mnemonic,
            registers,
        })
    }

    pub(crate) fn width(self, word: u32) -> u16 {
        if self == Self::Flags || word >> 31 == 1 {
            64
        } else {
            32
        }
    }

    pub(crate) const fn mnemonic(self) -> &'static str {
        match self {
            Self::Compare { mnemonic, .. } => mnemonic,
            Self::Bit { nonzero: false } => "TFLTZ",
            Self::Bit { nonzero: true } => "TFLTNZ",
            Self::Flags => "FLT",
        }
    }

    pub(crate) fn identity(self) -> &'static str {
        match self {
            Self::Compare {
                mnemonic: "CFLTGT",
                registers: true,
            } => "ArmCfltgtReg",
            Self::Compare {
                mnemonic: "CFLTHI",
                registers: true,
            } => "ArmCflthiReg",
            Self::Compare {
                mnemonic: "CFLTEQ",
                registers: true,
            } => "ArmCflteqReg",
            Self::Compare {
                mnemonic: "CFLTNE",
                registers: true,
            } => "ArmCfltneReg",
            _ => self.mnemonic(),
        }
    }

    pub(crate) fn operands(self, word: u32) -> Vec<OperandView> {
        let immediate = |value, width| {
            OperandView::Immediate(DecodedImmediate::try_from_u64(value, width).unwrap())
        };
        if self == Self::Flags {
            return vec![immediate(u64::from((word >> 5) & 0xffff), 16)];
        }
        let width = self.width(word);
        let rt = word & 31;
        let reason = immediate(u64::from((word >> 10) & 3), 16);
        let registers = matches!(
            self,
            Self::Compare {
                registers: true,
                ..
            }
        );
        let left = OperandView::Register(gpr(if rt == 31 && !registers { XZR } else { rt }, width));
        let right = match self {
            Self::Compare {
                registers: true, ..
            } => OperandView::Register(gpr((word >> 16) & 31, width)),
            Self::Compare {
                mnemonic,
                registers: false,
            } => {
                let raw = (((word >> 16) & 31) << 4) | ((word >> 5) & 15);
                let extended = if matches!(mnemonic, "CFLTHI" | "CFLTLO") {
                    u64::from(raw)
                } else {
                    let signed = ((raw << 23) as i32) >> 23;
                    signed as i64 as u64 & (u64::MAX >> (64 - width))
                };
                immediate(extended, width)
            }
            Self::Bit { .. } => {
                immediate(u64::from(((word >> 26) & 0x20) | ((word >> 19) & 31)), 6)
            }
            Self::Flags => unreachable!(),
        };
        vec![left, right, reason]
    }

    pub(crate) fn disassembly(self, word: u32) -> String {
        let mnemonic = self.mnemonic().to_ascii_lowercase();
        if self == Self::Flags {
            const CONDITIONS: [&str; 16] = [
                "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le",
                "al", "nv",
            ];
            return format!(
                "{mnemonic} #{:#x}, {}",
                (word >> 5) & 0xffff,
                CONDITIONS[(word & 15) as usize]
            );
        }
        let registers = matches!(
            self,
            Self::Compare {
                registers: true,
                ..
            }
        );
        let width = self.width(word);
        let register = |reg| match (width, reg, registers) {
            (64, 31, true) => "sp".into(),
            (_, 31, true) => "wsp".into(),
            (64, 31, false) => "xzr".into(),
            (_, 31, false) => "wzr".into(),
            (64, _, _) => format!("x{reg}"),
            _ => format!("w{reg}"),
        };
        let right = match self {
            Self::Compare {
                registers: true, ..
            } => register((word >> 16) & 31),
            Self::Compare {
                mnemonic,
                registers: false,
            } => {
                let raw = (((word >> 16) & 31) << 4) | ((word >> 5) & 15);
                if matches!(mnemonic, "CFLTHI" | "CFLTLO") {
                    format!("#{raw}")
                } else {
                    format!("#{}", ((raw << 23) as i32) >> 23)
                }
            }
            Self::Bit { .. } => format!("#{}", ((word >> 26) & 0x20) | ((word >> 19) & 31)),
            Self::Flags => unreachable!(),
        };
        format!(
            "{mnemonic} {}, {right}, #{}",
            register(word & 31),
            (word >> 10) & 3
        )
    }
}

pub(crate) fn program_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::conditional_fault::program_for(name)
}
