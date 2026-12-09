//! Scalar pointer-authentication controls from the Arm September 2026 A64 ISA.
//!
//! InsertPAC, Authenticate, Strip, EffectiveTBI, EffectiveMTX and
//! CalculateBottomPACBit supply the field layout. The existing instruction
//! programs perform QARMA and combine its result with these fields.

use crate::arm64::unprivileged::ExceptionLevel;
#[cfg(feature = "arm64-guest")]
use crate::arm64::{
    bti::BranchTargetException,
    unprivileged::ExceptionLevel::{El0, El1, El2, El3},
};

#[cfg(feature = "arm64-guest")]
const RANGE_BIT: u64 = 1 << 55;
#[cfg(feature = "arm64-guest")]
const TOP_BYTE: u64 = 0xff00_0000_0000_0000;
#[cfg(feature = "arm64-guest")]
const MTX_TAG: u64 = 0x0f00_0000_0000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Algorithm {
    Qarma5,
    Qarma3,
    ImplementationDefined,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    PAuth,
    Epac,
    PAuth2,
    Fpac,
    FpacCombine,
}

#[cfg(feature = "arm64-guest")]
impl Variant {
    pub(crate) const fn xor(self) -> bool {
        !matches!(self, Self::PAuth | Self::Epac)
    }

    const fn faults(self, combined: bool) -> bool {
        matches!(self, Self::FpacCombine) || matches!(self, Self::Fpac) && !combined
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Key {
    pub high: u64,
    pub low: u64,
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum KeySelector {
    Ia,
    Ib,
    Da,
    Db,
    Ga,
}

#[cfg(feature = "arm64-guest")]
impl KeySelector {
    const fn address(data: bool, key_b: bool) -> Self {
        match (data, key_b) {
            (false, false) => Self::Ia,
            (false, true) => Self::Ib,
            (true, false) => Self::Da,
            (true, true) => Self::Db,
        }
    }

    pub(crate) const fn data(self) -> bool {
        matches!(self, Self::Da | Self::Db)
    }

    const fn is_b(self) -> bool {
        matches!(self, Self::Ib | Self::Db)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum El3Permission {
    #[default]
    Pass,
    Trap,
    Undefined,
    PriorityUndefined,
}

/// Effective instruction controls. Each key-enablement bit includes any
/// EL0 SCTLR2.En*2 XOR. The EL3 policy includes SCR_EL3.API and SDD.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Access {
    pub current_el: ExceptionLevel,
    pub el2_enabled: bool,
    pub el0_in_host: bool,
    /// HCR_EL2.API == 1.
    pub el2_api: bool,
    pub el3: El3Permission,
    /// Effective HCR_EL2.TGE for local EL0 PAC-fail exception routing.
    pub tge: bool,
    /// APIA, APIB, APDA, APDB order. APGA has no key enable bit.
    pub key_enabled: [bool; 4],
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    Undefined,
    Trap(ExceptionLevel),
    Authentication { target: ExceptionLevel, esr: u32 },
    BranchTarget(BranchTargetException),
}

#[cfg(feature = "arm64-guest")]
impl Access {
    pub(crate) fn enabled(self, key: KeySelector) -> Result<bool, Fault> {
        if key != KeySelector::Ga && !self.key_enabled[key as usize] {
            return Ok(false);
        }
        let el3 = if self.current_el == El3 {
            El3Permission::Pass
        } else {
            self.el3
        };
        let trap_el2 = self.el2_enabled
            && !self.el2_api
            && (self.current_el == El1 || self.current_el == El0 && !self.el0_in_host);
        match el3 {
            El3Permission::PriorityUndefined => Err(Fault::Undefined),
            _ if trap_el2 => Err(Fault::Trap(El2)),
            El3Permission::Undefined => Err(Fault::Undefined),
            El3Permission::Trap => Err(Fault::Trap(El3)),
            El3Permission::Pass => Ok(true),
        }
    }

    fn synchronous_target(self) -> ExceptionLevel {
        match self.current_el {
            El0 if self.el2_enabled && self.tge => El2,
            El0 => El1,
            el => el,
        }
    }

    pub(crate) fn failed(self, key: KeySelector) -> Fault {
        let syndrome = (u32::from(key.data()) << 1) | u32::from(key.is_b());
        Fault::Authentication {
            target: self.synchronous_target(),
            esr: (0x1c << 26) | (1 << 25) | syndrome,
        }
    }
}

/// Controls from the selected stage-1 range. Supply the effective TxSZ from
/// AArch64_PACEffectiveTxSZ, including any resolved RESTnSZ choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub va_bits: u8,
    pub tbi: bool,
    /// TBID makes TBI data-only.
    pub tbid: bool,
    /// The range permits MTX, with FEAT_MTE_NO_ADDRESS_TAGS implemented.
    pub mtx: bool,
}

#[cfg(feature = "arm64-guest")]
impl Range {
    fn tbi(self, data: bool) -> bool {
        self.tbi && (data || !self.tbid)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    /// Single-range EL2 or EL3 without an active LVA3 geometry.
    Single(Range),
    /// EL1&0 or EL2&0 with lower and upper TTBR ranges.
    Dual { lower: Range, upper: Range },
    /// EL3 with FEAT_LVA3 and TCR_EL3.T0SZ configured for 53 to 56 VA bits.
    El3Lva3 {
        range: Range,
        configured_va_bits: u8,
    },
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operation {
    Sign(KeySelector),
    Auth { key: KeySelector, combined: bool },
    Strip { data: bool },
    Generic,
}

#[cfg(feature = "arm64-guest")]
impl Operation {
    pub(crate) const fn key(self) -> Option<KeySelector> {
        match self {
            Self::Sign(key) | Self::Auth { key, .. } => Some(key),
            Self::Generic => Some(KeySelector::Ga),
            Self::Strip { .. } => None,
        }
    }

    const fn data(self) -> bool {
        match self {
            Self::Sign(key) | Self::Auth { key, .. } => key.data(),
            Self::Strip { data } => data,
            Self::Generic => false,
        }
    }
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Fields {
    pub extension: u64,
    pub extension_bits: u64,
    pub insertion: u64,
    pub canonical: u64,
    pub corrupt: u64,
    pub range_bit: u64,
    pub range_bit_mask: u64,
    pub error_mask: u64,
    pub error_bits: u64,
    pub faulting_auth: bool,
}

#[cfg(feature = "arm64-guest")]
impl Regime {
    fn range(self, upper: bool) -> Range {
        match (self, upper) {
            (Self::Single(range) | Self::El3Lva3 { range, .. }, _)
            | (Self::Dual { lower: range, .. }, false)
            | (Self::Dual { upper: range, .. }, true) => range,
        }
    }

    fn any_tbi(self, data: bool) -> bool {
        self.range(false).tbi(data) || self.range(true).tbi(data)
    }

    pub(crate) fn fields(
        self,
        operation: Operation,
        pointer: u64,
        variant: Variant,
        constant_field: bool,
    ) -> Option<Fields> {
        if operation == Operation::Generic {
            return Some(Fields::default());
        }
        let address_range = pointer & RANGE_BIT != 0;
        let data = operation.data();
        let tagged_range = self.range(address_range);
        let tbi = tagged_range.tbi(data);
        let mtx = data && !tbi && tagged_range.mtx;
        let sign = matches!(operation, Operation::Sign(_));
        let select_at_55 = !sign || variant.xor() && constant_field || self.any_tbi(data);
        let select = if select_at_55 {
            address_range
        } else {
            pointer >> 63 != 0
        };
        let bottom = self.range(select).va_bits;
        let lva3 = matches!(self, Self::El3Lva3 { .. });
        if !(1..=56).contains(&bottom)
            || matches!(self, Self::El3Lva3 { configured_va_bits, .. }
                if !(53..=56).contains(&configured_va_bits) || configured_va_bits < 56 && bottom == 56)
            || !variant.xor() && (bottom > 52 || mtx || lva3)
        {
            return None;
        }
        let va56 = matches!(
            self,
            Self::El3Lva3 {
                configured_va_bits: 56,
                ..
            }
        );
        let extension = (!0_u64 << bottom)
            & !(if tbi {
                TOP_BYTE
            } else if mtx {
                MTX_TAG
            } else {
                0
            });
        let extension_bits = if select && !lva3 { extension } else { 0 };
        let top = if tbi { 55 } else { 63 };
        let mut insertion = extension & !RANGE_BIT;
        if lva3 && !va56 {
            insertion |= RANGE_BIT;
        }
        let mut fields = Fields {
            extension,
            extension_bits,
            insertion,
            canonical: extension,
            corrupt: 1 << (top - 1),
            range_bit_mask: if lva3 { 0 } else { RANGE_BIT },
            range_bit: if select { RANGE_BIT } else { 0 },
            ..Fields::default()
        };
        if let Operation::Auth { key, combined } = operation {
            let shift = top - 2;
            fields.error_mask = 3 << shift;
            fields.error_bits = (if key.is_b() { 2 } else { 1 }) << shift;
            fields.faulting_auth = variant.faults(combined)
                && if tbi || mtx {
                    if lva3 {
                        !va56
                    } else {
                        bottom < 55
                    }
                } else {
                    true
                };
        }
        Some(fields)
    }
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SecondModifier {
    None,
    PacmPc,
    PacmX16,
    PacmOperand,
    Pc,
    PcBefore,
    Operand,
}

#[cfg(feature = "arm64-guest")]
impl SecondModifier {
    pub(crate) const fn requires_lr(self) -> bool {
        matches!(self, Self::Pc | Self::PcBefore | Self::Operand)
    }

    pub(crate) const fn reads_pacm(self) -> bool {
        matches!(self, Self::PacmPc | Self::PacmX16 | Self::PacmOperand)
    }
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Form {
    pub operation: Operation,
    pub hint: bool,
    /// PACIxSP and PACIxSPPC's implicit BTI behavior.
    pub landing_pad: bool,
    pub second: SecondModifier,
    pub load: bool,
    pub load_writeback: bool,
    pub load_overlap: bool,
}

#[cfg(feature = "arm64-guest")]
impl Form {
    fn new(operation: Operation) -> Self {
        Self {
            operation,
            hint: false,
            landing_pad: false,
            second: SecondModifier::None,
            load: false,
            load_writeback: false,
            load_overlap: false,
        }
    }

    /// Fixed encodings and operand selectors in the matching A64 ISA entries.
    pub(crate) fn decode(word: u32) -> Option<Self> {
        use Operation::{Auth, Generic, Sign, Strip};
        use SecondModifier::{
            None as NoSecond, Operand, PacmOperand, PacmPc, PacmX16, Pc, PcBefore,
        };

        let form = |key, auth, combined| {
            Self::new(if auth {
                Auth { key, combined }
            } else {
                Sign(key)
            })
        };
        let rn = (word >> 5) & 31;
        let rd = word & 31;
        let key_b = word & (1 << 10) != 0;
        let instruction_key = KeySelector::address(false, key_b);
        if word & 0xffff_c000 == 0xdac1_0000 {
            let zero = word & (1 << 13) != 0;
            if zero && rn != 31 {
                return None;
            }
            let data = word & (1 << 11) != 0;
            let auth = word & (1 << 12) != 0;
            let mut out = form(KeySelector::address(data, key_b), auth, false);
            if rn == 31 && !zero && !data {
                out.second = if auth { PacmX16 } else { PacmPc };
            }
            return Some(out);
        }
        let out = match word {
            0xd503_211f | 0xd503_215f | 0xd503_219f | 0xd503_21df | 0xd503_231f | 0xd503_233f
            | 0xd503_235f | 0xd503_237f | 0xd503_239f | 0xd503_23bf | 0xd503_23df | 0xd503_23ff => {
                let auth = word & 0x80 != 0;
                let mut out = form(KeySelector::address(false, word & 0x40 != 0), auth, false);
                out.hint = true;
                let regs_1716 = word & 0x200 == 0;
                let sp = !regs_1716 && word & 0x20 != 0;
                out.landing_pad = sp && !auth;
                out.second = if regs_1716 {
                    PacmOperand
                } else if !sp {
                    NoSecond
                } else if auth {
                    PacmX16
                } else {
                    PacmPc
                };
                out
            }
            0xd503_20ff => Self {
                hint: true,
                ..Self::new(Strip { data: false })
            },
            0xdac1_83fe | 0xdac1_87fe | 0xdac1_a3fe | 0xdac1_a7fe => Self {
                second: Pc,
                landing_pad: word & 0x2000 != 0,
                ..form(instruction_key, false, false)
            },
            0xdac1_8bfe | 0xdac1_8ffe | 0xdac1_bbfe | 0xdac1_bffe => Self {
                second: Operand,
                ..form(instruction_key, word & 0x2000 != 0, false)
            },
            _ if word & 0xffff_fbe0 == 0xdac1_43e0 => Self::new(Strip { data: key_b }),
            _ if word & 0xffe0_fc00 == 0x9ac0_3000 => Self::new(Generic),
            _ if word & 0xffff_f81f == 0xdac1_901e => Self {
                second: Operand,
                ..form(instruction_key, true, false)
            },
            _ if word & 0xffc0_001f == 0xf380_001f => Self {
                second: PcBefore,
                ..form(
                    KeySelector::address(false, word & (1 << 21) != 0),
                    true,
                    false,
                )
            },
            _ if word & 0xffff_fbff == 0xd65f_0bff => Self {
                second: PacmX16,
                ..form(instruction_key, true, true)
            },
            _ if word & 0xffff_fbff == 0xd69f_0bff => form(instruction_key, true, true),
            _ if word & 0xffff_fbe0 == 0xd65f_0be0 && rd != 31 => Self {
                second: Operand,
                ..form(instruction_key, true, true)
            },
            _ if word & 0xffc0_001f == 0x5500_001f => Self {
                second: PcBefore,
                ..form(
                    KeySelector::address(false, word & (1 << 21) != 0),
                    true,
                    true,
                )
            },
            _ if word & 0xfedf_f800 == 0xd61f_0800 && (word & (1 << 24) != 0 || rd == 31) => {
                form(instruction_key, true, true)
            }
            _ if word & 0xff20_0400 == 0xf820_0400 => {
                let writeback = word & (1 << 11) != 0;
                Self {
                    load: true,
                    load_writeback: writeback,
                    load_overlap: writeback && rn == rd && rn != 31,
                    ..form(
                        KeySelector::address(true, word & (1 << 23) != 0),
                        true,
                        true,
                    )
                }
            }
            _ => return None,
        };
        Some(out)
    }
}
