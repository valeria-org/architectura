//! Encoding and operand roles for Apple page compression, translation and maintenance.
//!
//! The opcode ranges come from pinned Asahi hardware notes:
//! <https://github.com/AsahiLinux/docs/blob/91f1406b16b0cd0d2ff9c08d9f3cabc041b33e47/docs/hw/cpu/apple-instructions.md>
//! Apple US11500638B1 describes a WKDM hardware implementation and examples:
//! <https://patents.google.com/patent/US11500638B1/en>
//! The guest owns privilege, register selector 31, and the instruction effects.

use crate::arm64::regmap::gpr;
use architectura_core::{DecodedImmediate, OperandView, RegisterDesc};
use std::fmt;

const WKDMC_BINDING: &str = "aarch64.apple.system.wkdmc";
const WKDMD_BINDING: &str = "aarch64.apple.system.wkdmd";
const AT_AS1ELX_BINDING: &str = "aarch64.apple.system.at_as1elx";
const SDSB_BINDING: &str = "aarch64.apple.system.sdsb";
const DC_INCPA4K_BINDING: &str = "aarch64.apple.system.dc_incpa4k";

/// Exact X8 form emitted by Apple's noncoherent physical-page maintenance.
pub const DC_INCPA4K_X8: u32 = 0x0020_1308;

/// Whether this identity belongs to the revisioned Apple system contract.
pub fn is_binding(name: &str) -> bool {
    matches!(
        name,
        WKDMC_BINDING | WKDMD_BINDING | AT_AS1ELX_BINDING | SDSB_BINDING | DC_INCPA4K_BINDING
    )
}

/// A five-bit Apple system instruction register selector.
///
/// Register 31 remains unresolved. The empirical A13 listing labels WKDMC
/// selector 31 as SP, while Capstone uses its XZR-containing GPR64 class.
/// <https://gist.github.com/TrungNguyen1909/ffed9deed06e5a2cd9f3365e3739a908/93a83e1ea31de998a9ccf40cf9b76adb16e20c9d>
/// <https://github.com/capstone-engine/capstone/blob/3fac3cfada378a610c23c39cc027df449c27f5be/arch/AArch64/AArch64GenDisassemblerTables.inc>
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterSelector(u8);

impl RegisterSelector {
    pub const fn encoded(self) -> u8 {
        self.0
    }

    /// The physical X register for selectors 0 through 30.
    pub const fn x_register(self) -> Option<RegisterDesc> {
        if self.0 == 31 {
            None
        } else {
            Some(gpr(self.0 as u32, 64))
        }
    }

    fn operand(self) -> OperandView {
        self.x_register()
            .map_or_else(|| immediate(u64::from(self.0), 5), OperandView::Register)
    }
}

impl fmt::Display for RegisterSelector {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 31 {
            formatter.write_str("#31")
        } else {
            write!(formatter, "x{}", self.0)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WkdmOperation {
    Compress,
    Decompress,
}

/// The encoded SDSB domain. The domain does not establish access classes,
/// completion, or an equivalence with an Arm DSB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BarrierDomain {
    OuterShareable = 0,
    NonShareable = 1,
    InnerShareable = 2,
    FullSystem = 3,
}

impl BarrierDomain {
    pub const fn name(self) -> &'static str {
        match self {
            Self::OuterShareable => "osh",
            Self::NonShareable => "nsh",
            Self::InnerShareable => "ish",
            Self::FullSystem => "sy",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instruction {
    /// Both selectors supply addresses. The source selector also
    /// identifies the status writeback register.
    Wkdm {
        operation: WkdmOperation,
        destination: RegisterSelector,
        source: RegisterSelector,
    },
    /// The address selector also identifies the translation result register.
    Translate {
        address: RegisterSelector,
    },
    Barrier {
        domain: BarrierDomain,
    },
    /// A noncoherent maintenance request for the 4 KiB physical page in X8.
    DcIncpa4k,
}

impl Instruction {
    pub const fn decode(word: u32) -> Option<Self> {
        // XNU emits this exact word with X8 bound to an aligned PA.
        // https://github.com/apple-oss-distributions/xnu/blob/f6217f891ac0bb64f3d375211650a4c1ff8ca1ea/osfmk/arm/pmap/pmap_data.c#L4326-L4340
        if word == DC_INCPA4K_X8 {
            return Some(Self::DcIncpa4k);
        }
        let low = RegisterSelector((word & 31) as u8);
        let operation = match word & 0xffff_fc00 {
            0x0020_0800 => WkdmOperation::Compress,
            0x0020_0c00 => WkdmOperation::Decompress,
            _ if word & 0xffff_ffe0 == 0x0020_1440 => {
                return Some(Self::Translate { address: low });
            }
            _ => {
                let domain = match word {
                    0x0020_1460 => BarrierDomain::OuterShareable,
                    0x0020_1461 => BarrierDomain::NonShareable,
                    0x0020_1462 => BarrierDomain::InnerShareable,
                    0x0020_1463 => BarrierDomain::FullSystem,
                    _ => return None,
                };
                return Some(Self::Barrier { domain });
            }
        };
        Some(Self::Wkdm {
            operation,
            destination: RegisterSelector(((word >> 5) & 31) as u8),
            source: low,
        })
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Wkdm {
                operation: WkdmOperation::Compress,
                ..
            } => "WKDMC",
            Self::Wkdm {
                operation: WkdmOperation::Decompress,
                ..
            } => "WKDMD",
            Self::Translate { .. } => "AT_AS1ELX",
            Self::Barrier { .. } => "SDSB",
            Self::DcIncpa4k => "DC_INCPA4K",
        }
    }

    pub(crate) const fn identity(self) -> &'static str {
        match self {
            Self::Wkdm {
                operation: WkdmOperation::Compress,
                ..
            } => "AppleWkdmc",
            Self::Wkdm {
                operation: WkdmOperation::Decompress,
                ..
            } => "AppleWkdmd",
            Self::Translate { .. } => "AppleAtAs1elx",
            Self::Barrier { .. } => "AppleSdsb",
            Self::DcIncpa4k => "AppleDcIncpa4k",
        }
    }

    pub const fn binding_name(self) -> &'static str {
        match self {
            Self::Wkdm {
                operation: WkdmOperation::Compress,
                ..
            } => WKDMC_BINDING,
            Self::Wkdm {
                operation: WkdmOperation::Decompress,
                ..
            } => WKDMD_BINDING,
            Self::Translate { .. } => AT_AS1ELX_BINDING,
            Self::Barrier { .. } => SDSB_BINDING,
            Self::DcIncpa4k => DC_INCPA4K_BINDING,
        }
    }

    #[cfg(feature = "arm64")]
    pub(crate) fn decode_feature(self) -> architectura_core::DecodeFeature {
        use crate::arm64::manifest::{
            ARM64_FEATURE_APPLE_AT_AS1ELX, ARM64_FEATURE_APPLE_DC_INCPA4K,
            ARM64_FEATURE_APPLE_SDSB, ARM64_FEATURE_APPLE_WKDM,
        };
        match self {
            Self::Wkdm { .. } => ARM64_FEATURE_APPLE_WKDM,
            Self::Translate { .. } => ARM64_FEATURE_APPLE_AT_AS1ELX,
            Self::Barrier { .. } => ARM64_FEATURE_APPLE_SDSB,
            Self::DcIncpa4k => ARM64_FEATURE_APPLE_DC_INCPA4K,
        }
    }

    pub(crate) fn operands(self) -> Vec<OperandView> {
        match self {
            Self::Wkdm {
                destination,
                source,
                ..
            } => vec![destination.operand(), source.operand()],
            Self::Translate { address } => vec![address.operand()],
            Self::Barrier { domain } => vec![immediate(domain as u64, 2)],
            Self::DcIncpa4k => vec![OperandView::Register(gpr(8, 64))],
        }
    }

    pub(crate) fn disassembly(self) -> String {
        match self {
            Self::Wkdm {
                destination,
                source,
                ..
            } => {
                format!(
                    "{} {destination}, {source}",
                    self.mnemonic().to_ascii_lowercase()
                )
            }
            Self::Translate { address } => format!("at_as1elx {address}"),
            Self::Barrier { domain } => format!("sdsb {}", domain.name()),
            Self::DcIncpa4k => "dc incpa4k, x8".to_owned(),
        }
    }
}

pub(crate) fn is_mnemonic(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "WKDMC" | "WKDMD" | "AT_AS1ELX" | "SDSB" | "DC_INCPA4K"
    )
}

fn immediate(value: u64, bits: u16) -> OperandView {
    OperandView::Immediate(
        DecodedImmediate::try_from_u64(value, bits).expect("fixed-width encoded operand"),
    )
}
