//! A cold Non-secure VMSAv8-64 stage-2 walk with DS=0 and D128=0.
//!
//! The caller supplies legal, resolved VTCR_EL2 and VTTBR_EL2 settings.
//! The walk uses direct permissions and software-managed access flags. It
//! selects the implementation choice that treats the contiguous hint as zero.

#[cfg(feature = "arm64-guest")]
use super::RcwWalkError;
use super::{descriptor_base, DataPermissions, TranslationFault};
use architectura_core::MemoryEndian;

pub use super::Stage1Granule as Granule;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub table_base: u64,
    pub ipa_bits: u8,
    pub pa_bits: u8,
    /// Effective start level after resolving the architectural SL fields.
    pub start_level: u8,
    pub descriptor_endian: MemoryEndian,
    /// Effective HCR_EL2.PTW.
    pub protect_table_walks: bool,
    /// Effective HCR_EL2.FWB.
    pub force_write_back: bool,
    /// Whether stage-2 data cacheability survives the effective HCR_EL2.CD.
    pub data_cache_enabled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    InputGeometry,
    OutputSize,
    TableBase,
    DescriptorEndian,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    Stage1TableRead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Output {
    pub physical_address: u64,
    pub level: u8,
    pub attributes: u8,
    pub shareability: u8,
    pub force_non_xs: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkError {
    Fault(TranslationFault),
    DescriptorUnavailable { level: u8, physical_address: u64 },
    ReservedAttributes(u8),
}

impl From<TranslationFault> for WalkError {
    fn from(fault: TranslationFault) -> Self {
        Self::Fault(fault)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walk {
    config: Config,
    granule: Granule,
    large_physical_64k: bool,
    first_index_bits: u8,
}

struct Leaf {
    output: Output,
    permissions: DataPermissions,
}

impl Walk {
    pub fn new(config: Config) -> Result<Self, ConfigError> {
        Self::with_granule(config, Granule::KiB4, false)
    }

    /// The caller resolves the availability of the granule, IPA width and
    /// start level from the PE features and effective VTCR_EL2 settings.
    /// Enable `large_physical_64k` for the 64 KiB 52-bit descriptor layout,
    /// even if the configured output address width is smaller than 52 bits.
    pub fn with_granule(
        config: Config,
        granule: Granule,
        large_physical_64k: bool,
    ) -> Result<Self, ConfigError> {
        let is_64k = granule == Granule::KiB64;
        let min_level = u8::from(granule != Granule::KiB4);
        let min_ipa = if is_64k { 17 } else { 16 };
        let max_ipa = if large_physical_64k { 52 } else { 48 };
        if !(min_level..=3).contains(&config.start_level)
            || !(min_ipa..=max_ipa).contains(&config.ipa_bits)
            || (large_physical_64k && !is_64k)
        {
            return Err(ConfigError::InputGeometry);
        }
        let shift = granule.level_shift(config.start_level);
        let Some(first_index_bits) = config.ipa_bits.checked_sub(shift) else {
            return Err(ConfigError::InputGeometry);
        };
        if !(1..=granule.offset_bits() + 1).contains(&first_index_bits) {
            return Err(ConfigError::InputGeometry);
        }
        let output_52 = config.pa_bits == 52 && large_physical_64k;
        if !matches!(config.pa_bits, 32 | 36 | 40 | 42 | 44 | 48) && !output_52 {
            return Err(ConfigError::OutputSize);
        }
        // The first table can be smaller than a page or up to sixteen
        // concatenated pages. Its alignment follows the full index width.
        let mut table_alignment_bits = first_index_bits + 3;
        let table_base_bits = if output_52 {
            table_alignment_bits = table_alignment_bits.max(6);
            52
        } else {
            48
        };
        if config.table_base >> table_base_bits != 0
            || !config.table_base.is_multiple_of(1 << table_alignment_bits)
        {
            return Err(ConfigError::TableBase);
        }
        if !matches!(
            config.descriptor_endian,
            MemoryEndian::Little | MemoryEndian::Big
        ) {
            return Err(ConfigError::DescriptorEndian);
        }
        Ok(Self {
            config,
            granule,
            large_physical_64k,
            first_index_bits,
        })
    }

    pub const fn config(self) -> Config {
        self.config
    }

    #[cfg(feature = "arm64-guest")]
    pub(in crate::reference) const fn max_descriptor_reads(self) -> usize {
        (4 - self.config.start_level) as usize
    }

    pub fn translate(
        self,
        ipa: u64,
        access: Access,
        read_descriptor: impl FnMut(u64) -> Option<[u8; 8]>,
    ) -> Result<Output, WalkError> {
        let leaf = self.walk(ipa, read_descriptor)?;
        let permitted = match access {
            Access::Read => leaf.permissions.read,
            Access::Write => leaf.permissions.write,
            Access::Stage1TableRead => {
                // Stage-1 table data is Normal before stage 2, so with FWB
                // only the explicit Device group stays Device.
                let device = if self.config.force_write_back {
                    leaf.output.attributes & 4 == 0
                } else {
                    leaf.output.attributes < 4
                };
                leaf.permissions.read && !(self.config.protect_table_walks && device)
            }
        };
        if !permitted {
            return Err(TranslationFault::Permission {
                level: leaf.output.level,
            }
            .into());
        }
        Ok(leaf.output)
    }

    /// Walk a final data IPA once, requiring both direct RCW permissions.
    /// In September Arm ASL's AArch64_S2DirectBasePermissions, r_rcw and
    /// w_rcw are the resolved r and w. This cold walk uses S2AP directly,
    /// with hardware access/dirty management, indirect permissions and
    /// permission overlays disabled.
    #[cfg(feature = "arm64-guest")]
    pub(in crate::reference) fn translate_rcw(
        self,
        ipa: u64,
        read_descriptor: impl FnMut(u64) -> Option<[u8; 8]>,
    ) -> Result<Output, RcwWalkError<WalkError>> {
        let leaf = self
            .walk(ipa, read_descriptor)
            .map_err(RcwWalkError::Walk)?;
        leaf.permissions.admit_rcw(leaf.output.level)?;
        Ok(leaf.output)
    }

    fn walk(
        self,
        ipa: u64,
        mut read_descriptor: impl FnMut(u64) -> Option<[u8; 8]>,
    ) -> Result<Leaf, WalkError> {
        use TranslationFault::{AccessFlag, AddressSize, Translation};

        if ipa >> self.config.ipa_bits != 0 {
            return Err(Translation { level: 0 }.into());
        }
        let mut table = self.config.table_base;
        if table >> self.config.pa_bits != 0 {
            return Err(AddressSize { level: 0 }.into());
        }
        let mut index_bits = self.first_index_bits;
        for level in self.config.start_level..=3 {
            let shift = self.granule.level_shift(level);
            let index = (ipa >> shift) & ((1 << index_bits) - 1);
            let physical_address = table | (index << 3);
            let bytes =
                read_descriptor(physical_address).ok_or(WalkError::DescriptorUnavailable {
                    level,
                    physical_address,
                })?;
            let descriptor = match self.config.descriptor_endian {
                MemoryEndian::Big => u64::from_be_bytes(bytes),
                _ => u64::from_le_bytes(bytes),
            };
            match (level, descriptor & 3) {
                (0..=2, 3) => {
                    table = descriptor_base(
                        descriptor,
                        self.granule.offset_bits(),
                        self.large_physical_64k,
                    );
                    if table >> self.config.pa_bits != 0 {
                        return Err(AddressSize { level }.into());
                    }
                    index_bits = self.granule.offset_bits() - 3;
                }
                (_, 1) | (3, 3)
                    if descriptor & 2 != 0
                        || self.granule.block_supported(level, self.large_physical_64k) =>
                {
                    let offset_mask = (1 << shift) - 1;
                    let physical_address =
                        descriptor_base(descriptor, shift, self.large_physical_64k)
                            | (ipa & offset_mask);
                    if physical_address >> self.config.pa_bits != 0 {
                        return Err(AddressSize { level }.into());
                    }
                    if descriptor & (1 << 10) == 0 {
                        return Err(AccessFlag { level }.into());
                    }
                    let attributes = ((descriptor >> 2) & 15) as u8;
                    if !self.config.force_write_back && matches!(attributes, 4 | 8 | 12) {
                        return Err(WalkError::ReservedAttributes(attributes));
                    }
                    return Ok(Leaf {
                        output: Output {
                            physical_address,
                            level,
                            attributes,
                            shareability: ((descriptor >> 8) & 3) as u8,
                            force_non_xs: descriptor & (1 << 11) != 0,
                        },
                        permissions: DataPermissions {
                            read: descriptor & (1 << 6) != 0,
                            write: descriptor & (1 << 7) != 0,
                        },
                    });
                }
                _ => return Err(Translation { level }.into()),
            }
        }
        unreachable!("a level 3 descriptor terminates the walk")
    }
}
