//! LS64 single-copy atomic 64-byte transfers: decoded-form selection and the
//! eight-register operand plumbing. The semantics (ascending-register packing,
//! per-doubleword guest-endian swaps, the bound status and region support)
//! are authored in `semantics/arm64/memext_ls64.asem`.
use architectura_core::SemProgram;

#[cfg(feature = "arm64-guest")]
pub(crate) mod access {
    use crate::arm64::unprivileged::ExceptionLevel::{self, El0, El1, El2, El3};

    /// Effective enable bits for the three LS64 instruction groups.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Enables {
        pub en_als: bool,
        pub en_asr: bool,
        pub en_as0: bool,
    }

    impl Enables {
        pub const fn from_sctlr(value: u64) -> Self {
            Self {
                en_als: value & (1 << 56) != 0,
                en_asr: value & (1 << 54) != 0,
                en_as0: value & (1 << 55) != 0,
            }
        }

        pub const fn from_hcrx(value: u64) -> Self {
            Self {
                en_als: value & (1 << 1) != 0,
                en_asr: value & (1 << 2) != 0,
                en_as0: value & 1 != 0,
            }
        }

        fn allows(self, kind: Kind) -> bool {
            match kind {
                Kind::LoadStore => self.en_als,
                Kind::StoreStatus => self.en_asr,
                Kind::StoreAccdata => self.en_as0,
            }
        }
    }

    /// Controls for EL2 when it is enabled in the current security state.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct El2Controls {
        pub tge: bool,
        /// VHE is implemented, EL2 uses AArch64 and effective E2H is set.
        pub host_enabled: bool,
        pub sctlr: Enables,
        /// None when IsHCRXEL2Enabled() is false.
        pub hcrx: Option<Enables>,
    }

    /// Effective EL3 debug trap behavior for this instruction group.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum El3Debug {
        #[default]
        Inactive,
        /// Halted with EDSCR.SDD set and lower-level traps retain priority.
        UndefinedAtEl3Trap,
        /// Halted with EDSCR.SDD set and the implementation prioritizes EL3.
        UndefinedBeforeLowerTraps,
    }

    /// Controls for an implemented EL3.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct El3Controls {
        pub en_as0: bool,
        pub debug: El3Debug,
    }

    /// Effective LS64 instruction access controls for the executing PE.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Controls {
        pub current_el: ExceptionLevel,
        pub sctlr_el1: Enables,
        pub el2: Option<El2Controls>,
        pub el3: Option<El3Controls>,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Kind {
        LoadStore,
        StoreStatus,
        StoreAccdata,
    }

    pub(crate) enum Fault {
        Undefined,
        Trap { target: ExceptionLevel, esr: u32 },
    }

    impl Controls {
        /// Arm September 2026 CheckLDST64BEnabled and CheckST64BV{,0}Enabled.
        pub(crate) fn check(self, kind: Kind, ordered: bool) -> Result<(), Fault> {
            let el3_guard = self
                .el3
                .filter(|el3| self.current_el != El3 && kind == Kind::StoreAccdata && !el3.en_as0);
            if el3_guard.is_some_and(|el3| el3.debug == El3Debug::UndefinedBeforeLowerTraps) {
                return Err(Fault::Undefined);
            }

            let iss = match kind {
                Kind::LoadStore => 2,
                Kind::StoreStatus => 0,
                Kind::StoreAccdata => 1,
            } + if ordered { 6 } else { 0 };
            let trap = |target| Fault::Trap {
                target,
                esr: (0x0a << 26) | (1 << 25) | iss,
            };
            let el0_host = self.el2.filter(|el2| el2.host_enabled && el2.tge);
            if self.current_el == El0 {
                let (sctlr, target) = match el0_host {
                    Some(el2) => (el2.sctlr, El2),
                    None if self.el2.is_some_and(|el2| el2.tge) => (self.sctlr_el1, El2),
                    None => (self.sctlr_el1, El1),
                };
                if !sctlr.allows(kind) {
                    return Err(trap(target));
                }
            }

            if (self.current_el == El1 || self.current_el == El0 && el0_host.is_none())
                && let Some(el2) = self.el2
                && !el2.hcrx.is_some_and(|hcrx| hcrx.allows(kind))
            {
                return Err(trap(El2));
            }
            if let Some(el3) = el3_guard {
                return Err(match el3.debug {
                    El3Debug::Inactive => trap(El3),
                    _ => Fault::Undefined,
                });
            }
            Ok(())
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderedTransfer {
    Load,
    Store,
    StoreStatus,
    StoreAccdata,
}

impl OrderedTransfer {
    /// FEAT_LSC64B instructions from the Arm A64 encoding diagrams.
    pub fn decode(word: u32) -> Option<Self> {
        let rt = word & 31;
        if rt > 22 || rt & 1 != 0 {
            return None;
        }
        Some(match word & 0xffff_fc00 {
            0xf8bf_d000 => Self::Load,
            0xf87f_9000 => Self::Store,
            _ => match word & 0xffe0_fc00 {
                0xf860_b000 => Self::StoreStatus,
                0xf860_a000 => Self::StoreAccdata,
                _ => return None,
            },
        })
    }

    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Load => "LDA64B",
            Self::Store => "STL64B",
            Self::StoreStatus => "STL64BV",
            Self::StoreAccdata => "STL64BV0",
        }
    }

    pub const fn identity(self) -> &'static str {
        match self {
            Self::Load => "ArmLda64b",
            Self::Store => "ArmStl64b",
            Self::StoreStatus => "ArmStl64bv",
            Self::StoreAccdata => "ArmStl64bv0",
        }
    }

    #[cfg(feature = "arm64")]
    pub(crate) const fn guest_kind(self) -> u8 {
        match self {
            Self::Load => 4,
            Self::Store => 5,
            Self::StoreStatus => 6,
            Self::StoreAccdata => 7,
        }
    }

    pub(crate) fn operands(self, word: u32) -> Vec<architectura_core::OperandView> {
        use crate::arm64::regmap::gpr;
        use architectura_core::{DecodedImmediate, MemoryView, OperandView};
        let mut operands = Vec::new();
        if matches!(self, Self::StoreStatus | Self::StoreAccdata) {
            let rs = (word >> 16) & 31;
            let status = if rs == 31 {
                crate::arm64::regmap::XZR
            } else {
                rs
            };
            operands.push(OperandView::Register(gpr(status, 64)));
        }
        let rt = word & 31;
        operands.extend((rt..rt + 8).map(|reg| OperandView::Register(gpr(reg, 64))));
        let rn = (word >> 5) & 31; // The architectural SP has canonical index 31.
        operands.push(OperandView::Memory(MemoryView::base(gpr(rn, 64), 512)));
        operands.push(OperandView::Immediate(
            DecodedImmediate::try_from_u64(word.into(), 32).unwrap(),
        ));
        operands
    }

    pub(crate) fn disassembly(self, word: u32) -> String {
        let transfer = word & 31;
        let rn = (word >> 5) & 31;
        let base = if rn == 31 {
            "sp".to_string()
        } else {
            format!("x{rn}")
        };
        let status = if matches!(self, Self::StoreStatus | Self::StoreAccdata) {
            let rs = (word >> 16) & 31;
            if rs == 31 {
                "xzr, ".to_string()
            } else {
                format!("x{rs}, ")
            }
        } else {
            String::new()
        };
        format!(
            "{} {status}x{transfer}, [{base}]",
            self.mnemonic().to_ascii_lowercase()
        )
    }
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<u8> {
    use farm64::Code;
    let kind = match insn.code() {
        Code::Ld64b => 0,
        Code::St64b => 1,
        Code::St64bv => 2,
        Code::St64bv0 => 3,
        _ => return None,
    };
    let farm64::Operand::Reg { reg, .. } = insn.op(usize::from(kind >= 2)) else {
        return None;
    };
    if reg.number() > 22 || reg.number() & 1 != 0 {
        return None;
    }
    Some(kind)
}
#[cfg(feature = "arm64")]
pub(crate) fn guest_form(i: &farm64::Instruction) -> Option<u8> {
    OrderedTransfer::decode(i.word())
        .map(OrderedTransfer::guest_kind)
        .or_else(|| form(i))
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    prototype_for(route(form(insn)?))
}
#[cfg(feature = "arm64")]
pub fn operands(insn: &farm64::Instruction) -> Option<Vec<architectura_core::OperandView>> {
    let kind = form(insn)?;
    let status = usize::from(kind >= 2);
    let farm64::Operand::Reg { reg, .. } = insn.op(status) else {
        return None;
    };
    let mut out = Vec::new();
    if status != 0 {
        out.push(crate::arm64::decode::convert_operand(insn, 0).ok()?);
    }
    for i in 0..8 {
        out.push(architectura_core::OperandView::Register(
            crate::arm64::regmap::gpr(u32::from(reg.number()) + i, 64),
        ));
    }
    out.push(crate::arm64::decode::convert_operand(insn, status + 1).ok()?);
    out.push(architectura_core::OperandView::Immediate(
        architectura_core::DecodedImmediate::try_from_u64(insn.word().into(), 32).ok()?,
    ));
    Some(out)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::memext_ls64::program_for(name)
}
#[cfg(feature = "arm64")]
pub(crate) fn route(kind: u8) -> &'static str {
    ["LD64B", "ST64B", "ST64BV", "ST64BV0"][usize::from(kind)]
}
