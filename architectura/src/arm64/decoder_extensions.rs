//! Exact published forms missing from the pinned decoder. Raw words are the
//! encoding authority; no existing fARM64 Code is repurposed for these forms.
//! The semantics are `semantics/arm64/sysptr_decoder_ext.asem`; this module
//! decodes the word, its operands and its route.
use crate::arm64::programs::sysptr_decoder_ext as generated;
use architectura_core::{OperandView, SemProgram};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Table { load: bool },
    Lane { load: bool, lane: u8 },
}
/// Independently specified representatives, including both lane selectors.
pub const REPRESENTATIVES: &[u32] = &[
    0xe11f8060, 0xe13f8060, 0x0d418441, 0x4d418441, 0x0d018441, 0x4d018441,
];
impl Form {
    pub fn decode(word: u32) -> Option<Self> {
        Some(match word & 0xffff_fc1f {
            0xe11f_8000 => Self::Table { load: true },
            0xe13f_8000 => Self::Table { load: false },
            _ => match word & 0xbfff_fc00 {
                0x0d41_8400 => Self::Lane {
                    load: true,
                    lane: (word >> 30) as u8 & 1,
                },
                0x0d01_8400 => Self::Lane {
                    load: false,
                    lane: (word >> 30) as u8 & 1,
                },
                _ => return None,
            },
        })
    }
    pub fn mnemonic(self) -> &'static str {
        match self {
            Self::Table { load: true } => "LDR",
            Self::Table { load: false } => "STR",
            Self::Lane { load: true, .. } => "LDAP1",
            Self::Lane { load: false, .. } => "STL1",
        }
    }
    pub fn identity(self) -> &'static str {
        match self {
            Self::Table { load: true } => "ArmLdrZt",
            Self::Table { load: false } => "ArmStrZt",
            Self::Lane { load: true, .. } => "ArmLdap1Lane",
            Self::Lane { load: false, .. } => "ArmStl1Lane",
        }
    }
    pub fn operands(self, word: u32) -> Vec<OperandView> {
        let rn = (word >> 5) & 31;
        vec![
            OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(word.into(), 32).unwrap(),
            ),
            OperandView::Register(crate::arm64::regmap::gpr(
                if rn == 31 {
                    crate::arm64::regmap::SP
                } else {
                    rn
                },
                64,
            )),
            OperandView::Register(match self {
                Self::Table { .. } => crate::arm64::regmap::REG_ZT0,
                Self::Lane { .. } => architectura_core::RegisterDesc::physical(
                    crate::arm64::regmap::VEC_BASE + (word & 31),
                    crate::arm64::regmap::ARCH,
                    128,
                ),
            }),
        ]
    }
    pub fn disassembly(self, word: u32) -> String {
        let rn = (word >> 5) & 31;
        let base = if rn == 31 {
            "sp".into()
        } else {
            format!("x{rn}")
        };
        let operand = match self {
            Self::Table { .. } => "zt0".into(),
            Self::Lane { lane, .. } => format!("{{v{}.d}}[{lane}]", word & 31),
        };
        format!(
            "{} {operand}, [{base}]",
            self.mnemonic().to_ascii_lowercase()
        )
    }
}
pub fn program_for(word: u32) -> Option<&'static SemProgram> {
    let f = Form::decode(word)?;
    let program = generated::program_for(match f {
        Form::Table { load: true } => "LDR.zt0",
        Form::Table { load: false } => "STR.zt0",
        Form::Lane { load: true, lane } => ["LDAP1.lane0", "LDAP1.lane1"][usize::from(lane)],
        Form::Lane { load: false, lane } => ["STL1.lane0", "STL1.lane1"][usize::from(lane)],
    })?;
    // Lane loads use the existing CurrentVL upper-storage finalization.
    #[cfg(feature = "arm64")]
    if matches!(f, Form::Lane { load: true, .. }) {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static CACHE: OnceLock<Mutex<HashMap<u32, &'static SemProgram>>> = OnceLock::new();
        let mut cache = CACHE
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap();
        return Some(*cache.entry(word).or_insert_with(|| {
            let bytes = word.to_le_bytes();
            let i = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
            let view =
                crate::arm64::decode::FarmInsn::try_from(i).expect("exact decoder extension");
            crate::arm64::programs::neon_vector_state::vector_overlap(program, &view, "LDAP1")
                .expect("V write")
        }));
    }
    Some(program)
}
pub fn prototype_for(n: &str) -> Option<&'static SemProgram> {
    program_for(match n {
        "LDAP1" => 0x0d41_8400,
        "STL1" => 0x0d01_8400,
        _ => return None,
    })
}
