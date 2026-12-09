//! Exact published forms missing from the pinned decoder. Raw words are the
//! encoding authority; no existing fARM64 Code is repurposed for these forms.
//! This module maps each word to its published operands and authored program.
use crate::arm64::apple::system::Instruction as AppleSystemInstruction;
use crate::arm64::programs::sysptr_decoder_ext as generated;
pub use crate::arm64::{conditional_fault::ConditionalFault, ls64::OrderedTransfer};
use architectura_core::{OperandView, SemProgram};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Table { load: bool },
    Lane { load: bool, lane: u8 },
    ExtendedHint,
    Auth171615 { authenticate: bool, key_b: bool },
    OrderedLs64(OrderedTransfer),
    ConditionalFault(ConditionalFault),
    SveOrdered { load: bool },
    ScopedReleaseBoundary,
    ScopeRelease,
    AppleMul53 { high: bool },
    AppleSystem(AppleSystemInstruction),
}
/// Independently specified representatives, including both lane selectors.
pub const REPRESENTATIVES: &[u32] = &[
    0xe11f8060, 0xe13f8060, 0x0d418441, 0x4d418441, 0x0d018441, 0x4d018441, 0xd5002000, 0xdac18bfe,
    0xdac18ffe, 0xdac1bbfe, 0xdac1bffe, 0xf8bfd000, 0xf87f9000, 0xf860b000, 0xf860a000, 0xf6000000,
    0xf6200000, 0xf6200200, 0xf6400000, 0xf6600000, 0xf6600200, 0xf6800000, 0xf6a00000, 0xd4200010,
    0x76000240, 0x76000260, 0x76000000, 0xf6000200, 0xf6400200, 0xf6c00200, 0xf6e00200, 0xf6000240,
    0x85806000, 0xe5c00000, 0xd503271f, 0xd50326df, 0xd50326ff, 0x00200001, 0x00200401,
    0x00200801, 0x00200ffe, 0x0020145f, 0x00201460, 0x00201461, 0x00201462, 0x00201463,
    0x00201308,
];

/// One word per adapter-owned encoding identity, in catalog order.
#[cfg(feature = "arm64")]
pub(crate) const IDENTITY_WORDS: &[u32] = &[
    0xe11f8000, 0xe13f8000, 0x0d418400, 0x0d018400, 0xd5002000, 0xdac18bfe, 0xdac18ffe, 0xdac1bbfe,
    0xdac1bffe, 0xf8bfd000, 0xf87f9000, 0xf860b000, 0xf860a000, 0xf6000000, 0xf6200000, 0xf6200200,
    0xf6400000, 0xf6600000, 0xf6600200, 0xf6800000, 0xf6a00000, 0xd4200010, 0x76000240, 0x76000260,
    0x85806000, 0xe5c00000, 0xd503271f, 0xd50326df, 0xf6000200, 0xf6400200, 0xf6c00200, 0xf6e00200,
    0x00200000, 0x00200400, 0x00200800, 0x00200c00, 0x00201440, 0x00201460, 0x00201308,
];
impl Form {
    #[cfg(feature = "arm64")]
    pub(crate) fn decode_feature(self) -> Option<architectura_core::DecodeFeature> {
        use crate::arm64::{
            ARM64_FEATURE_CFLT, ARM64_FEATURE_HINTE, ARM64_FEATURE_LSC64B, ARM64_FEATURE_PAUTH_LR,
            ARM64_FEATURE_SVE_LRCPC,
        };
        match self {
            Self::ExtendedHint => Some(ARM64_FEATURE_HINTE),
            Self::Auth171615 { .. } => Some(ARM64_FEATURE_PAUTH_LR),
            Self::OrderedLs64(_) => Some(ARM64_FEATURE_LSC64B),
            Self::ConditionalFault(_) => Some(ARM64_FEATURE_CFLT),
            Self::SveOrdered { .. } => Some(ARM64_FEATURE_SVE_LRCPC),
            Self::AppleMul53 { .. } => Some(crate::arm64::manifest::ARM64_FEATURE_APPLE_MUL53),
            Self::AppleSystem(instruction) => Some(instruction.decode_feature()),
            // These encodings remain valid HINTs when FEAT_RLCS is absent.
            Self::Table { .. }
            | Self::Lane { .. }
            | Self::ScopedReleaseBoundary
            | Self::ScopeRelease => None,
        }
    }

    #[cfg(feature = "arm64")]
    pub(crate) fn architecture_profile(self) -> architectura_core::ArchitectureProfileId {
        use crate::arm64::{
            ARM64_PROFILE_FIXED_WIDTH_SIMD, ARM64_PROFILE_OTHER_EXTENSION, ARM64_PROFILE_SME,
            ARM64_PROFILE_SVE,
        };
        match self {
            Self::Table { .. } => ARM64_PROFILE_SME,
            Self::Lane { .. } => ARM64_PROFILE_FIXED_WIDTH_SIMD,
            Self::SveOrdered { .. } => ARM64_PROFILE_SVE,
            _ => ARM64_PROFILE_OTHER_EXTENSION,
        }
    }

    pub fn decode(word: u32) -> Option<Self> {
        // Apple H10 and M-series hardware encodings, corroborated by
        // Asahi's Apple Proprietary Instructions documentation and InstrSem.
        if word & 0xffff_f800 == 0x0020_0000 {
            return Some(Self::AppleMul53 {
                high: word & 0x400 != 0,
            });
        }
        if let Some(instruction) = AppleSystemInstruction::decode(word) {
            return Some(Self::AppleSystem(instruction));
        }
        if let Some(fault) = ConditionalFault::decode(word) {
            return Some(Self::ConditionalFault(fault));
        }
        if let Some(transfer) = OrderedTransfer::decode(word) {
            return Some(Self::OrderedLs64(transfer));
        }
        match word & 0xffe0_e000 {
            0x8580_6000 => return Some(Self::SveOrdered { load: true }),
            0xe5c0_0000 => return Some(Self::SveOrdered { load: false }),
            _ => {}
        }
        use crate::arm64::release_scope::ReleaseScopeHint;
        if let Some(hint) = ReleaseScopeHint::from_encoding(word) {
            return Some(match hint {
                ReleaseScopeHint::Boundary => Self::ScopedReleaseBoundary,
                ReleaseScopeHint::Release { .. } => Self::ScopeRelease,
            });
        }
        let auth = |authenticate| Self::Auth171615 {
            authenticate,
            key_b: word & (1 << 10) != 0,
        };
        match word & !0x400 {
            0xdac1_8bfe => return Some(auth(false)),
            0xdac1_bbfe => return Some(auth(true)),
            _ => {}
        }
        // Arm DDI 0602 HINTE. L=0, imm3=3, Rt=31 is the existing HINT space.
        if word & 0xffd8_f000 == 0xd500_2000 && word & 0x0027_001f != 0x0003_001f {
            return Some(Self::ExtendedHint);
        }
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
            Self::ExtendedHint => "HINTE",
            Self::OrderedLs64(transfer) => transfer.mnemonic(),
            Self::ConditionalFault(fault) => fault.mnemonic(),
            Self::SveOrdered { load: true } => "LDAPRO",
            Self::SveOrdered { load: false } => "STLRO",
            Self::ScopedReleaseBoundary => "SLBND",
            Self::ScopeRelease => "SRLS",
            Self::AppleMul53 { high: false } => "MUL53LO",
            Self::AppleMul53 { high: true } => "MUL53HI",
            Self::AppleSystem(instruction) => instruction.mnemonic(),
            Self::Auth171615 {
                authenticate: false,
                key_b: false,
            } => "PACIA171615",
            Self::Auth171615 {
                authenticate: false,
                key_b: true,
            } => "PACIB171615",
            Self::Auth171615 {
                authenticate: true,
                key_b: false,
            } => "AUTIA171615",
            Self::Auth171615 {
                authenticate: true,
                key_b: true,
            } => "AUTIB171615",
        }
    }
    pub fn identity(self) -> &'static str {
        match self {
            Self::Table { load: true } => "ArmLdrZt",
            Self::Table { load: false } => "ArmStrZt",
            Self::Lane { load: true, .. } => "ArmLdap1Lane",
            Self::Lane { load: false, .. } => "ArmStl1Lane",
            Self::ExtendedHint => "ArmHinte",
            Self::OrderedLs64(transfer) => transfer.identity(),
            Self::ConditionalFault(fault) => fault.identity(),
            Self::SveOrdered { load: true } => "ArmLdaproZ",
            Self::SveOrdered { load: false } => "ArmStlroZ",
            Self::ScopedReleaseBoundary => "ArmSlbnd",
            Self::ScopeRelease => "ArmSrls",
            Self::AppleMul53 { high: false } => "AppleMul53lo",
            Self::AppleMul53 { high: true } => "AppleMul53hi",
            Self::AppleSystem(instruction) => instruction.identity(),
            Self::Auth171615 {
                authenticate: false,
                key_b: false,
            } => "ArmPacia171615",
            Self::Auth171615 {
                authenticate: false,
                key_b: true,
            } => "ArmPacib171615",
            Self::Auth171615 {
                authenticate: true,
                key_b: false,
            } => "ArmAutia171615",
            Self::Auth171615 {
                authenticate: true,
                key_b: true,
            } => "ArmAutib171615",
        }
    }
    fn hinte_imm(word: u32) -> u64 {
        u64::from(((word >> 6) & 0x8000) | ((word >> 4) & 0x7000) | (word & 0x0fff))
    }

    fn sve_offset(word: u32) -> i64 {
        i64::from((((word >> 16) & 31) << 3) | ((word >> 10) & 7)) * 32
    }

    pub fn operands(self, word: u32) -> Vec<OperandView> {
        if let Self::AppleSystem(instruction) = self {
            return instruction.operands();
        }
        if matches!(self, Self::AppleMul53 { .. }) {
            use crate::arm64::regmap::{ARCH, VEC_BASE};
            use architectura_core::RegisterDesc;
            return [word & 31, (word >> 5) & 31]
                .map(|r| OperandView::Register(RegisterDesc::physical(VEC_BASE + r, ARCH, 128)))
                .into();
        }
        if let Self::ConditionalFault(fault) = self {
            return fault.operands(word);
        }
        if let Self::OrderedLs64(transfer) = self {
            return transfer.operands(word);
        }
        if matches!(self, Self::SveOrdered { .. }) {
            use crate::arm64::regmap::{gpr, scalable_vector};
            use architectura_core::MemoryView;
            let mut memory = MemoryView::base(gpr((word >> 5) & 31, 64), 256);
            memory.displacement = Self::sve_offset(word);
            return vec![
                OperandView::Register(scalable_vector(word & 31)),
                OperandView::Memory(memory),
            ];
        }
        if self == Self::ScopedReleaseBoundary {
            return Vec::new();
        }
        if self == Self::ScopeRelease {
            return vec![OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(u64::from((word >> 5) & 1), 1)
                    .expect("SRLS option is one bit"),
            )];
        }
        if matches!(self, Self::Auth171615 { .. }) {
            use crate::arm64::regmap::gpr;
            return vec![
                OperandView::Register(gpr(17, 64)),
                OperandView::Register(gpr(16, 64)),
                OperandView::Immediate(
                    architectura_core::DecodedImmediate::try_from_u64(word.into(), 32).unwrap(),
                ),
                OperandView::Register(gpr(15, 64)),
            ];
        }
        if self == Self::ExtendedHint {
            return vec![OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(Self::hinte_imm(word), 16)
                    .expect("HINTE immediate is 16 bits"),
            )];
        }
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
                Self::ExtendedHint
                | Self::Auth171615 { .. }
                | Self::OrderedLs64(_)
                | Self::ConditionalFault(_)
                | Self::SveOrdered { .. }
                | Self::ScopedReleaseBoundary
                | Self::ScopeRelease
                | Self::AppleMul53 { .. }
                | Self::AppleSystem(_) => {
                    unreachable!()
                }
            }),
        ]
    }
    pub fn disassembly(self, word: u32) -> String {
        if let Self::AppleSystem(instruction) = self {
            return instruction.disassembly();
        }
        if matches!(self, Self::AppleMul53 { .. }) {
            return format!(
                "{}.2d v{}, v{}",
                self.mnemonic().to_ascii_lowercase(),
                word & 31,
                (word >> 5) & 31
            );
        }
        if let Self::ConditionalFault(fault) = self {
            return fault.disassembly(word);
        }
        if let Self::OrderedLs64(transfer) = self {
            return transfer.disassembly(word);
        }
        if matches!(self, Self::Auth171615 { .. }) {
            return self.mnemonic().to_ascii_lowercase();
        }
        if self == Self::ExtendedHint {
            return format!("hinte #{:#x}", Self::hinte_imm(word));
        }
        if self == Self::ScopedReleaseBoundary {
            return "slbnd".into();
        }
        if self == Self::ScopeRelease {
            return if word & 0x20 == 0 {
                "srls"
            } else {
                "srls stshstrm"
            }
            .into();
        }
        let rn = (word >> 5) & 31;
        let base = if rn == 31 {
            "sp".into()
        } else {
            format!("x{rn}")
        };
        if matches!(self, Self::SveOrdered { .. }) {
            let displacement = Self::sve_offset(word);
            let offset = if displacement == 0 {
                String::new()
            } else {
                format!(", #{displacement}")
            };
            return format!(
                "{} z{}, [{base}{offset}]",
                self.mnemonic().to_ascii_lowercase(),
                word & 31
            );
        }
        let operand = match self {
            Self::Table { .. } => "zt0".into(),
            Self::Lane { lane, .. } => format!("{{v{}.d}}[{lane}]", word & 31),
            Self::ExtendedHint
            | Self::Auth171615 { .. }
            | Self::OrderedLs64(_)
            | Self::ConditionalFault(_)
            | Self::SveOrdered { .. }
            | Self::ScopedReleaseBoundary
            | Self::ScopeRelease
            | Self::AppleMul53 { .. }
            | Self::AppleSystem(_) => unreachable!(),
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
        Form::ExtendedHint => return None, // Its table program has no form-specific operands.
        Form::ConditionalFault(fault) => {
            return crate::arm64::conditional_fault::program_for(fault.mnemonic())
        }
        Form::SveOrdered { .. } => {
            return crate::arm64::programs::sve_lrcpc::program_for(f.mnemonic())
        }
        Form::ScopedReleaseBoundary | Form::ScopeRelease => {
            return crate::arm64::programs::scoped_release::program_for(f.mnemonic())
        }
        Form::OrderedLs64(transfer) => {
            return crate::arm64::ls64::prototype_for(transfer.mnemonic())
        }
        Form::Auth171615 { authenticate, .. } => {
            return crate::arm64::pauth::program_for_171615(authenticate);
        }
        Form::AppleMul53 { .. } | Form::AppleSystem(_) => {
            return crate::arm64::apple::prototype_for(f.mnemonic());
        }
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
        "LDAPRO" => 0x8580_6000,
        "STLRO" => 0xe5c0_0000,
        "SLBND" => 0xd503_271f,
        "SRLS" => 0xd503_26df,
        _ => return None,
    })
}
