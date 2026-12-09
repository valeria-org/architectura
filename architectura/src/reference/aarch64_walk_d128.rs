//! A cold Non-secure EL1&0 VMSAv9-128 stage-1 walk for 4, 16 and 64 KiB tables.
//!
//! The caller resolves the effective TCR and TTBR controls. Lookup levels
//! below zero, nested translation, permission overlays, extended attributes,
//! hardware descriptor updates and tagging use the
//! guest translation service. This profile chooses to treat the contiguous
//! bit as zero, as permitted by AArch64_ContiguousBit.

use super::{
    DataPermissions, RcwWalkError, Stage1AccessLevel, Stage1Context, Stage1Granule, Stage1Range,
    Stage1WalkError, TranslationFault,
};
use architectura_core::{AtomicDomain, MemoryEndian};

const FINAL_LEVEL: u8 = 3;
const DESCRIPTOR_BITS: u8 = 4;
const ADDRESS_BITS: u8 = 56;
const ADDRESS_MASK: u64 = (1 << ADDRESS_BITS) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Effective initial TTBR base and ASID after selecting the VA range.
    pub context: Stage1Context,
    pub range: Stage1Range,
    pub input_bits: u8,
    pub output_bits: u8,
    /// Effective TTBRx_EL1.SKL.
    pub initial_skip: u8,
    pub ignore_top_byte: bool,
    pub descriptor_endian: MemoryEndian,
    /// Effective shareability domain of the translation table accesses.
    pub descriptor_domain: AtomicDomain,
    /// FEAT_BBML1 and the implementation choice that nT causes a fault.
    pub n_t_faults: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    InputGeometry,
    OutputSize,
    TableBase,
    DescriptorEndian,
    DescriptorDomain,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walk {
    config: Config,
    granule: Stage1Granule,
    start_level: u8,
    initial_index_bits: u8,
}

/// Effective bank values for the mandatory stage-1 permission indirection.
/// The guest resolves access configuration and any SCR_EL3.PIEn zeroing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Permissions {
    pub pir: u64,
    pub pire0: u64,
    pub gcs: bool,
}

pub(in crate::reference) struct Output {
    pub physical_address: u64,
    pub attr_index: u8,
    pub shareability: u8,
}

pub(in crate::reference) enum Error {
    Walk(RcwWalkError<Stage1WalkError>),
    DirtyBit { level: u8 },
}

impl From<RcwWalkError<Stage1WalkError>> for Error {
    fn from(error: RcwWalkError<Stage1WalkError>) -> Self {
        Self::Walk(error)
    }
}

impl Walk {
    pub fn configured(config: Config) -> Result<Self, ConfigError> {
        Self::with_granule(config, Stage1Granule::KiB4)
    }

    /// The caller resolves the availability of the granule and input size
    /// from the PE features and effective TCR_EL1 controls.
    pub fn with_granule(config: Config, granule: Stage1Granule) -> Result<Self, ConfigError> {
        let granule_bits = granule.offset_bits();
        let minimum_input_bits = (granule_bits + 1).max(16);
        if !(minimum_input_bits..=55).contains(&config.input_bits) || config.initial_skip > 3 {
            return Err(ConfigError::InputGeometry);
        }
        if !matches!(config.output_bits, 32 | 36 | 40 | 42 | 44 | 48 | 52 | 56) {
            return Err(ConfigError::OutputSize);
        }
        let start = i16::from(FINAL_LEVEL) + i16::from(config.initial_skip)
            - i16::from((config.input_bits - 1 - granule_bits) / (granule_bits - DESCRIPTOR_BITS));
        if !(0..=i16::from(FINAL_LEVEL)).contains(&start) {
            return Err(ConfigError::InputGeometry);
        }
        let start_level = start as u8;
        let initial_index_bits = config.input_bits - level_shift(granule_bits, start_level);
        let table_alignment = (initial_index_bits + DESCRIPTOR_BITS).max(5);
        if config.context.table_base & !ADDRESS_MASK != 0
            || config.context.table_base & low_mask(table_alignment) != 0
        {
            return Err(ConfigError::TableBase);
        }
        if !matches!(
            config.descriptor_endian,
            MemoryEndian::Little | MemoryEndian::Big
        ) {
            return Err(ConfigError::DescriptorEndian);
        }
        if !matches!(
            config.descriptor_domain,
            AtomicDomain::NonShareable
                | AtomicDomain::InnerShareable
                | AtomicDomain::OuterShareable
        ) {
            return Err(ConfigError::DescriptorDomain);
        }
        Ok(Self {
            config,
            granule,
            start_level,
            initial_index_bits,
        })
    }

    pub const fn config(self) -> Config {
        self.config
    }

    pub(in crate::reference) const fn max_descriptor_reads(self) -> usize {
        (FINAL_LEVEL + 1 - self.start_level) as usize
    }

    pub(in crate::reference) fn translate_rcw(
        self,
        va: u64,
        access: Stage1AccessLevel,
        permissions: Permissions,
        mut fetch: impl FnMut(u64) -> Option<u128>,
    ) -> Result<Output, Error> {
        let upper = self.config.range == Stage1Range::Upper;
        if (va & (1 << 55) != 0) != upper {
            return Err(RcwWalkError::Walk(Stage1WalkError::UpperRange).into());
        }
        let checked_bits = if self.config.ignore_top_byte { 56 } else { 64 };
        let checked_high =
            low_mask(checked_bits - self.config.input_bits) << self.config.input_bits;
        if va & checked_high != if upper { checked_high } else { 0 } {
            return Err(fault(TranslationFault::Translation { level: 0 }));
        }
        let mut level = self.start_level;
        let granule_bits = self.granule.offset_bits();
        let stride = granule_bits - DESCRIPTOR_BITS;
        let mut address = descriptor_address(
            self.config.context.table_base,
            va,
            level_shift(granule_bits, level),
            self.initial_index_bits,
        );
        if address >> self.config.output_bits != 0 {
            return Err(fault(TranslationFault::AddressSize { level: 0 }));
        }
        loop {
            let descriptor = fetch(address).ok_or(RcwWalkError::Walk(
                Stage1WalkError::DescriptorUnavailable {
                    level,
                    physical_address: address,
                },
            ))?;
            let low = descriptor as u64;
            let skip = ((descriptor >> 109) & 3) as u8;
            let effective_level = level + skip;
            if low & 1 == 0
                || effective_level > FINAL_LEVEL
                || (self.granule != Stage1Granule::KiB4 && skip == 3)
            {
                return Err(fault(TranslationFault::Translation { level }));
            }
            let n_t = self.config.n_t_faults && low & (1 << 6) != 0;
            if effective_level == FINAL_LEVEL {
                if level < FINAL_LEVEL && n_t {
                    return Err(fault(TranslationFault::Translation { level }));
                }
                let offset_mask = low_mask(level_shift(granule_bits, level));
                let pa = (low & ADDRESS_MASK & !offset_mask) | (va & offset_mask);
                if pa >> self.config.output_bits != 0 {
                    return Err(fault(TranslationFault::AddressSize { level }));
                }
                if low & (1 << 10) == 0 {
                    return Err(fault(TranslationFault::AccessFlag { level }));
                }
                let index = ((descriptor >> 115) & 15) as u8;
                permissions.data_access(index, access).admit_rcw(level)?;
                if low & (1 << 7) != 0 {
                    return Err(Error::DirtyBit { level });
                }
                return Ok(Output {
                    physical_address: pa,
                    attr_index: ((low >> 2) & 7) as u8,
                    shareability: ((low >> 8) & 3) as u8,
                });
            }
            let index_bits = stride * (skip + 1);
            let base = low & ADDRESS_MASK & !low_mask(index_bits + DESCRIPTOR_BITS);
            let next_level = effective_level + 1;
            address =
                descriptor_address(base, va, level_shift(granule_bits, next_level), index_bits);
            if address >> self.config.output_bits != 0 {
                return Err(fault(TranslationFault::AddressSize { level }));
            }
            if skip != 0 && n_t {
                return Err(fault(TranslationFault::Translation { level }));
            }
            // Permission indirection forces HPD in this regime.
            level = next_level;
        }
    }
}

const fn level_shift(granule_bits: u8, level: u8) -> u8 {
    granule_bits + (granule_bits - DESCRIPTOR_BITS) * (FINAL_LEVEL - level)
}

const fn low_mask(width: u8) -> u64 {
    (1 << width) - 1
}

fn descriptor_address(base: u64, va: u64, offset_bits: u8, index_bits: u8) -> u64 {
    let index = (va >> offset_bits) & low_mask(index_bits);
    base | (index << DESCRIPTOR_BITS)
}

fn fault(status: TranslationFault) -> Error {
    RcwWalkError::Walk(Stage1WalkError::Fault(status)).into()
}

const READ: u8 = 1;
const WRITE: u8 = 2;
const EXECUTE: u8 = 4;
const GUARDED_STACK: u8 = 8;

impl Permissions {
    fn data_access(self, index: u8, access: Stage1AccessLevel) -> DataPermissions {
        let shift = index * 4;
        let privileged = self.decode((self.pir >> shift) as u8 & 15);
        let unprivileged = self.decode((self.pire0 >> shift) as u8 & 15);
        let bits = if privileged & (EXECUTE | GUARDED_STACK) != 0
            && unprivileged & (WRITE | GUARDED_STACK) != 0
        {
            0
        } else {
            match access {
                Stage1AccessLevel::El0 => unprivileged,
                // Select the allowed implementation choice in which PAN does
                // not suppress privileged access for a reserved UPI encoding.
                Stage1AccessLevel::El1 { pan: true } if unprivileged != 0 => 0,
                Stage1AccessLevel::El1 { .. } => privileged,
            }
        };
        DataPermissions {
            read: bits & READ != 0,
            write: bits & WRITE != 0,
        }
    }

    fn decode(self, encoding: u8) -> u8 {
        match encoding {
            1 | 8 => READ,
            2 => EXECUTE,
            3 | 10 => READ | EXECUTE,
            5 | 12 => READ | WRITE,
            6 | 7 | 14 => READ | WRITE | EXECUTE,
            9 if self.gcs => READ | GUARDED_STACK,
            _ => 0,
        }
    }
}
