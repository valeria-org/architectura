//! FEAT_LOR register state and the physical scope of ordered memory effects.
use architectura_core::{DecodedImmediate, InsnView, MemoryOrdering, OperandView, ValidatedInsn};

pub(crate) fn instruction_for(
    entry: &str,
    insn: &ValidatedInsn,
) -> Option<(RegisterAccess, OperandView)> {
    let read = match entry {
        "MRS" => true,
        "MSR" => false,
        _ => return None,
    };
    if insn.operand_count() != 2 {
        return None;
    }
    let OperandView::SystemRegister(selector) = insn.operand(usize::from(read)) else {
        return None;
    };
    let OperandView::Register(data) = insn.operand(usize::from(!read)) else {
        return None;
    };
    let register = Register::from_selector(u16::try_from(selector.encoding()).ok()?)?;
    let rt = if data == super::regmap::gpr(super::regmap::XZR, 64) {
        31
    } else if data.id.cid <= super::regmap::LR && data == super::regmap::gpr(data.id.cid, 64) {
        data.id.cid as u8
    } else {
        return None;
    };
    let access = RegisterAccess { register, read, rt };
    let word = DecodedImmediate::try_from_u64(u64::from(access.word()), 32).unwrap();
    Some((access, OperandView::Immediate(word)))
}

const SELECTOR_BASE: u16 = 0xc520;
const BLOCK_MASK: u64 = 0xffff;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysicalAddressSpace {
    NonSecure,
    Secure,
    Realm,
    Root,
}

/// A translated architectural memory unit's physical location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalLocation {
    pub address: u64,
    pub space: PhysicalAddressSpace,
}

/// Select the descriptor that wins when the platform allows ranges to overlap.
/// This is a guest implementation choice supplied at configuration time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorPriority {
    LowestIndex,
    HighestIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Register {
    Lorsa = 0,
    Lorea = 1,
    Lorn = 2,
    Lorc = 3,
    Lorid = 7,
}

impl Register {
    pub const fn from_selector(selector: u16) -> Option<Self> {
        match selector.wrapping_sub(SELECTOR_BASE) {
            0 => Some(Self::Lorsa),
            1 => Some(Self::Lorea),
            2 => Some(Self::Lorn),
            3 => Some(Self::Lorc),
            7 => Some(Self::Lorid),
            _ => None,
        }
    }

    pub const fn selector(self) -> u16 {
        SELECTOR_BASE | self as u16
    }

    const fn trap_bit(self) -> u64 {
        1 << match self {
            Self::Lorsa => 23,
            Self::Lorea => 20,
            Self::Lorn => 22,
            Self::Lorc => 19,
            Self::Lorid => 21,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterAccess {
    pub register: Register,
    pub read: bool,
    pub rt: u8,
}

/// Effective controls for one MRS or MSR. `scr_el3` is absent without EL3.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessControls {
    pub implemented: bool,
    pub current_el: u8,
    pub scr_el3: Option<u64>,
    pub el2_enabled: bool,
    /// Effective HCR_EL2.TLOR after applying the TGE rules.
    pub hcr_tlor: bool,
    /// FEAT_FGT with the applicable SCR_EL3.FGTEn permission.
    pub fgt_enabled: bool,
    pub hfgrtr_el2: u64,
    pub hfgwtr_el2: u64,
    pub el3_sdd_undef_priority: bool,
    pub el3_sdd_undef: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisterFault {
    Undefined,
    Trap { target_el: u8, esr: u32 },
}

impl RegisterAccess {
    pub const fn from_word(word: u32) -> Option<Self> {
        if word & 0xffd0_0000 != 0xd510_0000 {
            return None;
        }
        let Some(register) = Register::from_selector((word >> 5) as u16) else {
            return None;
        };
        Some(Self {
            register,
            read: word & (1 << 21) != 0,
            rt: (word & 31) as u8,
        })
    }

    pub const fn word(self) -> u32 {
        assert!(self.rt < 32);
        0xd500_0000
            | ((self.read as u32) << 21)
            | ((self.register.selector() as u32) << 5)
            | self.rt as u32
    }

    pub fn check(self, controls: AccessControls) -> Result<(), RegisterFault> {
        use RegisterFault::Undefined;
        if !controls.implemented
            || !(1..=3).contains(&controls.current_el)
            || self.rt >= 32
            || (!self.read && self.register == Register::Lorid)
        {
            return Err(Undefined);
        }
        let el3_trap =
            controls.current_el < 3 && controls.scr_el3.is_some_and(|scr| scr & (1 << 14) != 0);
        if el3_trap && controls.el3_sdd_undef_priority {
            return Err(Undefined);
        }
        if self.register != Register::Lorid && controls.scr_el3.is_some_and(|scr| scr & 1 == 0) {
            return Err(Undefined);
        }
        let fine_grained = if self.read {
            controls.hfgrtr_el2
        } else {
            controls.hfgwtr_el2
        };
        if controls.current_el == 1
            && controls.el2_enabled
            && (controls.hcr_tlor
                || controls.fgt_enabled && fine_grained & self.register.trap_bit() != 0)
        {
            return Err(self.trap(2));
        }
        if el3_trap {
            return Err(if controls.el3_sdd_undef {
                Undefined
            } else {
                self.trap(3)
            });
        }
        Ok(())
    }

    fn trap(self, target_el: u8) -> RegisterFault {
        let selector = u32::from(self.register.selector());
        let iss = ((selector >> 14) << 20)
            | ((selector & 7) << 17)
            | ((selector >> 11 & 7) << 14)
            | ((selector >> 7 & 15) << 10)
            | (u32::from(self.rt) << 5)
            | ((selector >> 3 & 15) << 1)
            | u32::from(self.read);
        RegisterFault::Trap {
            target_el,
            esr: (0x18 << 26) | (1 << 25) | iss,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Descriptor {
    start: u64,
    end: u64,
    number: u8,
}

/// Per-PE register bank. The initial descriptors are disabled and callers can
/// load their descriptor images using the same writes as the guest.
#[derive(Clone, Debug)]
pub struct RegionBank {
    descriptors: Vec<Descriptor>,
    regions: u8,
    address_mask: u64,
    realm: bool,
    priority: DescriptorPriority,
    enabled: bool,
    selected: u8,
}

/// The Arm acquire or release class and the physical restriction of its edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedOrdering {
    pub ordering: MemoryOrdering,
    pub region: Option<u8>,
}

impl ResolvedOrdering {
    /// Apply to a candidate edge caused by this acquire or release. Dependency
    /// and other barrier edges are evaluated independently. Resolve the other
    /// effect's region using the same PE's descriptors and its own translation.
    pub fn retains(self, other_region: Option<u8>) -> bool {
        self.region.is_none() || self.region == other_region
    }
}

impl RegionBank {
    /// Decode the two resource counts and the Realm capability from LORID_EL1.
    /// `pa_bits` is the writable address width after the implementation's
    /// physical address and FEAT_LPA/FEAT_D128 restrictions are applied.
    pub fn from_lorid(id: u64, pa_bits: u8, priority: DescriptorPriority) -> Option<Self> {
        if !matches!(pa_bits, 32 | 36 | 40 | 42 | 44 | 48 | 52 | 56) {
            return None;
        }
        Some(Self {
            descriptors: vec![Descriptor::default(); usize::from((id >> 16) as u8)],
            regions: id as u8,
            address_mask: ((1 << pa_bits) - 1) & !BLOCK_MASK,
            realm: id >> 63 != 0,
            priority,
            enabled: false,
            selected: 0,
        })
    }

    pub fn read(&self, register: Register) -> u64 {
        let descriptor = self.descriptors.get(usize::from(self.selected));
        match register {
            Register::Lorid => {
                (u64::from(self.realm) << 63)
                    | ((self.descriptors.len() as u64) << 16)
                    | u64::from(self.regions)
            }
            Register::Lorc => (u64::from(self.selected) << 2) | u64::from(self.enabled),
            Register::Lorsa => descriptor.map_or(0, |d| d.start),
            Register::Lorea => descriptor.map_or(0, |d| d.end),
            Register::Lorn => descriptor.map_or(0, |d| u64::from(d.number)),
        }
    }

    /// Updates the selected register fields and returns whether it is writable.
    pub fn write(&mut self, register: Register, value: u64) -> bool {
        if register == Register::Lorid {
            return false;
        }
        if register == Register::Lorc {
            self.enabled = !self.descriptors.is_empty() && value & 1 != 0;
            self.selected = (value >> 2) as u8 & selector_mask(self.descriptors.len() as u8);
        } else if let Some(descriptor) = self.descriptors.get_mut(usize::from(self.selected)) {
            match register {
                Register::Lorsa => {
                    descriptor.start =
                        value & (self.address_mask | 1 | (u64::from(self.realm) << 1))
                }
                Register::Lorea => descriptor.end = value & self.address_mask,
                Register::Lorn => descriptor.number = value as u8 & selector_mask(self.regions),
                _ => unreachable!("handled control and identification registers"),
            }
        }
        true
    }

    /// Resolve scope from the translated physical address. When the guest
    /// caches LORC.EN in its TLB, pass that effective bit for this access.
    pub fn region(&self, location: PhysicalLocation, cached_enable: Option<bool>) -> Option<u8> {
        if !cached_enable.unwrap_or(self.enabled) {
            return None;
        }
        let matches = |descriptor: &&Descriptor| {
            let space_matches = match location.space {
                PhysicalAddressSpace::NonSecure => true,
                PhysicalAddressSpace::Realm => descriptor.start & 2 != 0,
                _ => false,
            };
            let start = descriptor.start & !BLOCK_MASK;
            let end = descriptor.end | BLOCK_MASK;
            space_matches
                && descriptor.start & 1 != 0
                && descriptor.number < self.regions
                && (start..=end).contains(&location.address)
        };
        let descriptor = match self.priority {
            DescriptorPriority::LowestIndex => self.descriptors.iter().find(matches),
            DescriptorPriority::HighestIndex => self.descriptors.iter().rfind(matches),
        }?;
        Some(descriptor.number)
    }

    /// Resolve the ordering of a single typed access. Without a matching region
    /// the ordinary acquire or release rule applies to every candidate effect.
    pub fn resolve_ordering(
        &self,
        ordering: MemoryOrdering,
        location: PhysicalLocation,
        cached_enable: Option<bool>,
    ) -> ResolvedOrdering {
        let ordinary = match ordering {
            MemoryOrdering::AcquireLimitedRegion => MemoryOrdering::Acquire,
            MemoryOrdering::ReleaseLimitedRegion => MemoryOrdering::Release,
            MemoryOrdering::RelaxedLimitedRegion => MemoryOrdering::Relaxed,
            _ => {
                return ResolvedOrdering {
                    ordering,
                    region: None,
                }
            }
        };
        ResolvedOrdering {
            ordering: ordinary,
            region: self.region(location, cached_enable),
        }
    }
}

fn selector_mask(number: u8) -> u8 {
    (u16::from(number).next_power_of_two() - 1) as u8
}
