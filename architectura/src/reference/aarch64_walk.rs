//! A cold stage-1 walk using resolved VMSAv8-64 table settings.
//!
//! The caller resolves the input and output sizes, granule and address range.
//! This path uses direct permissions and software-managed access flags.
//! EPAN, overlays, BBML1 nT handling and contiguous leaf groups are outside
//! this walk, as are the LPA2 and D128 descriptor layouts.

use architectura_core::MemoryEndian;

#[cfg(feature = "arm64-guest")]
#[path = "aarch64_walk_d128.rs"]
pub mod d128;
#[path = "aarch64_stage2.rs"]
pub mod stage2;

const DESCRIPTOR_ADDRESS_MASK: u64 = 0x0000_ffff_ffff_f000;
#[cfg(feature = "arm64-guest")]
pub(super) const MAX_DESCRIPTOR_READS: usize = 4;

/// Effective table identity. The ASID can come from either TTBR as selected
/// by the guest's TCR_EL1.A1 and is recorded even when the leaf is global.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage1Context {
    pub table_base: u64,
    pub asid: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage1AccessLevel {
    El0,
    El1 { pan: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage1Access {
    Read(Stage1AccessLevel),
    Write(Stage1AccessLevel),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage1ConfigError {
    TableBase,
    PhysicalAddressSize,
    DescriptorEndian,
    InputGeometry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage1Granule {
    KiB4,
    KiB16,
    KiB64,
}

// VMSAv8-64 address fields shared by both stages with DS=0 and D128=0.
impl Stage1Granule {
    const fn offset_bits(self) -> u8 {
        match self {
            Self::KiB4 => 12,
            Self::KiB16 => 14,
            Self::KiB64 => 16,
        }
    }

    const fn level_shift(self, level: u8) -> u8 {
        let granule = self.offset_bits();
        granule + (3 - level) * (granule - 3)
    }

    fn block_supported(self, level: u8, large_physical_64k: bool) -> bool {
        level == 2 || (level == 1 && (self == Self::KiB4 || large_physical_64k))
    }
}

fn descriptor_base(descriptor: u64, offset_bits: u8, large_physical_64k: bool) -> u64 {
    let low = descriptor & DESCRIPTOR_ADDRESS_MASK & !((1 << offset_bits) - 1);
    let high = if large_physical_64k {
        ((descriptor >> 12) & 15) << 48
    } else {
        0
    };
    high | low
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage1Range {
    Lower,
    Upper,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage1Config {
    pub context: Stage1Context,
    pub granule: Stage1Granule,
    pub range: Stage1Range,
    /// Effective input width for this table. The guest supplies an enabled
    /// configuration, including FEAT_TTST or FEAT_LVA when needed.
    pub input_bits: u8,
    pub output_bits: u8,
    /// Use the 64 KiB 52-bit PA descriptor layout and allow level-1 blocks.
    /// Select this when the PE supports 52-bit PAs with the 64 KiB granule.
    pub large_physical_64k: bool,
    /// Effective data/AT top-byte ignore for this range.
    pub ignore_top_byte: bool,
    pub descriptor_endian: MemoryEndian,
    pub hierarchical_permissions: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage1Walk {
    config: Stage1Config,
    start_level: u8,
    first_index_bits: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage1DescriptorRead {
    pub level: u8,
    pub physical_address: u64,
    /// Bytes in ascending physical-address order.
    pub bytes: [u8; 8],
    pub descriptor: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage1Translation {
    pub physical_address: u64,
    pub level: u8,
    pub attr_index: u8,
    pub non_global: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranslationFault {
    AddressSize { level: u8 },
    Translation { level: u8 },
    AccessFlag { level: u8 },
    Permission { level: u8 },
}

pub use TranslationFault as Stage1Fault;

/// Joint RCW admission faults. Permission faults retain the WnR bit selected
/// by the architectural read-before-write permission checks.
#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RcwWalkError<E> {
    Walk(E),
    Permission { level: u8, write: bool },
}

#[derive(Clone, Copy)]
struct DataPermissions {
    read: bool,
    write: bool,
}

impl DataPermissions {
    fn stage1(level: Stage1AccessLevel, user_read: bool, writable: bool) -> Self {
        let read = match level {
            Stage1AccessLevel::El0 => user_read,
            Stage1AccessLevel::El1 { pan } => !(pan && user_read),
        };
        Self {
            read,
            write: read && writable,
        }
    }

    #[cfg(feature = "arm64-guest")]
    fn admit_rcw<E>(self, level: u8) -> Result<(), RcwWalkError<E>> {
        // The ASL sets WnR only when read permission passed and write
        // permission failed for this access descriptor.
        if !self.read || !self.write {
            return Err(RcwWalkError::Permission {
                level,
                write: self.read,
            });
        }
        Ok(())
    }
}

impl TranslationFault {
    /// Data Fault Status Code for the reported translation level.
    pub fn dfsc(self) -> u8 {
        match self {
            Self::AddressSize { level } => level,
            Self::Translation { level } => 0x04 + level,
            Self::AccessFlag { level } => 0x08 + level,
            Self::Permission { level } => 0x0c + level,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage1WalkError {
    Fault(Stage1Fault),
    UpperRange,
    ContiguousLeaf {
        level: u8,
    },
    /// The reference image cannot supply all eight bytes of the descriptor.
    /// Earlier successful fetches remain part of the trace.
    DescriptorUnavailable {
        level: u8,
        physical_address: u64,
    },
}

impl From<Stage1Fault> for Stage1WalkError {
    fn from(fault: Stage1Fault) -> Self {
        Self::Fault(fault)
    }
}

/// Concrete descriptor reads in walk order and the translation they produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage1WalkTrace {
    pub context: Stage1Context,
    pub virtual_address: u64,
    pub access: Stage1Access,
    pub reads: Vec<Stage1DescriptorRead>,
    pub outcome: Result<Stage1Translation, Stage1WalkError>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Stage1PhysicalSpace {
    #[cfg(feature = "arm64-guest")]
    Secure,
    NonSecure,
}

#[cfg(feature = "arm64-guest")]
type Stage1RcwOutcome =
    Result<(Stage1Translation, Stage1PhysicalSpace), RcwWalkError<Stage1WalkError>>;

struct Stage1Leaf {
    translation: Stage1Translation,
    space: Stage1PhysicalSpace,
    user_read: bool,
    writable: bool,
}

impl Stage1Leaf {
    fn permissions(&self, level: Stage1AccessLevel) -> DataPermissions {
        DataPermissions::stage1(level, self.user_read, self.writable)
    }
}

impl Stage1Walk {
    #[cfg(feature = "arm64-guest")]
    pub(super) fn descriptor_endian(self) -> MemoryEndian {
        self.config.descriptor_endian
    }

    pub fn new(
        context: Stage1Context,
        output_bits: u8,
        descriptor_endian: MemoryEndian,
        hierarchical_permissions: bool,
    ) -> Result<Self, Stage1ConfigError> {
        Self::configured(Stage1Config {
            context,
            granule: Stage1Granule::KiB4,
            range: Stage1Range::Lower,
            input_bits: 48,
            output_bits,
            large_physical_64k: false,
            ignore_top_byte: false,
            descriptor_endian,
            hierarchical_permissions,
        })
    }

    pub fn configured(config: Stage1Config) -> Result<Self, Stage1ConfigError> {
        let is_64k = config.granule == Stage1Granule::KiB64;
        let (minimum, maximum) = if is_64k { (17, 52) } else { (16, 48) };
        if !(minimum..=maximum).contains(&config.input_bits)
            || (config.large_physical_64k && !is_64k)
        {
            return Err(Stage1ConfigError::InputGeometry);
        }
        let granule = config.granule.offset_bits();
        let stride = granule - 3;
        let levels = (config.input_bits - 1 - granule) / stride;
        let start_level = 3 - levels;
        let first_index_bits = config.input_bits - (granule + levels * stride);
        let output_52 = config.output_bits == 52 && config.large_physical_64k;
        let mut table_alignment_bits = first_index_bits + 3;
        if output_52 {
            table_alignment_bits = table_alignment_bits.max(6);
        }
        let table_base_bits = if output_52 { 52 } else { 48 };
        if config.context.table_base >> table_base_bits != 0
            || !config
                .context
                .table_base
                .is_multiple_of(1 << table_alignment_bits)
        {
            return Err(Stage1ConfigError::TableBase);
        }
        if !matches!(config.output_bits, 32 | 36 | 40 | 42 | 44 | 48) && !output_52 {
            return Err(Stage1ConfigError::PhysicalAddressSize);
        }
        if !matches!(
            config.descriptor_endian,
            MemoryEndian::Little | MemoryEndian::Big
        ) {
            return Err(Stage1ConfigError::DescriptorEndian);
        }
        Ok(Self {
            config,
            start_level,
            first_index_bits,
        })
    }

    pub const fn config(self) -> Stage1Config {
        self.config
    }

    fn block_supported(self, level: u8) -> bool {
        self.config
            .granule
            .block_supported(level, self.config.large_physical_64k)
    }

    /// Walk live Non-secure physical bytes. Preserve returned descriptor
    /// values even when decoding or permissions subsequently fault.
    pub fn translate(
        self,
        virtual_address: u64,
        access: Stage1Access,
        mut read_descriptor: impl FnMut(u64) -> Option<[u8; 8]>,
    ) -> Stage1WalkTrace {
        self.translate_mapped(
            virtual_address,
            access,
            Stage1PhysicalSpace::NonSecure,
            |address, _| read_descriptor(address).map(|bytes| (address, bytes)),
        )
        .0
    }

    pub(super) fn translate_mapped(
        self,
        virtual_address: u64,
        access: Stage1Access,
        initial_space: Stage1PhysicalSpace,
        read_descriptor: impl FnMut(u64, Stage1PhysicalSpace) -> Option<(u64, [u8; 8])>,
    ) -> (Stage1WalkTrace, Option<Stage1PhysicalSpace>) {
        let mut reads = Vec::new();
        let outcome = self
            .walk(virtual_address, initial_space, read_descriptor, &mut reads)
            .and_then(|leaf| {
                let permitted = match access {
                    Stage1Access::Read(level) => leaf.permissions(level).read,
                    Stage1Access::Write(level) => leaf.permissions(level).write,
                };
                if permitted {
                    Ok((leaf.translation, leaf.space))
                } else {
                    Err(Stage1Fault::Permission {
                        level: leaf.translation.level,
                    }
                    .into())
                }
            });
        let output_space = outcome.as_ref().ok().map(|(_, space)| *space);
        (
            Stage1WalkTrace {
                context: self.config.context,
                virtual_address,
                access,
                reads,
                outcome: outcome.map(|(translation, _)| translation),
            },
            output_space,
        )
    }

    /// Walk once and require both direct permissions for a scalar RCW access.
    /// Descriptor reads, address-size and access-flag faults are reported
    /// before the joint permission decision. This cold walk requires
    /// hardware access-flag and dirty-state updates to be disabled.
    #[cfg(feature = "arm64-guest")]
    pub(super) fn translate_rcw_mapped(
        self,
        virtual_address: u64,
        level: Stage1AccessLevel,
        initial_space: Stage1PhysicalSpace,
        read_descriptor: impl FnMut(u64, Stage1PhysicalSpace) -> Option<(u64, [u8; 8])>,
    ) -> (Vec<Stage1DescriptorRead>, Stage1RcwOutcome) {
        let mut reads = Vec::new();
        let outcome = self
            .walk(virtual_address, initial_space, read_descriptor, &mut reads)
            .map_err(RcwWalkError::Walk)
            .and_then(|leaf| {
                leaf.permissions(level).admit_rcw(leaf.translation.level)?;
                Ok((leaf.translation, leaf.space))
            });
        (reads, outcome)
    }

    fn walk(
        self,
        va: u64,
        mut space: Stage1PhysicalSpace,
        mut read_descriptor: impl FnMut(u64, Stage1PhysicalSpace) -> Option<(u64, [u8; 8])>,
        reads: &mut Vec<Stage1DescriptorRead>,
    ) -> Result<Stage1Leaf, Stage1WalkError> {
        let upper = self.config.range == Stage1Range::Upper;
        if va & (1 << 55) != 0 && !upper {
            return Err(Stage1WalkError::UpperRange);
        }
        let checked_bits = if self.config.ignore_top_byte { 56 } else { 64 };
        let checked_high =
            ((1u64 << (checked_bits - self.config.input_bits)) - 1) << self.config.input_bits;
        let expected_high = if upper { checked_high } else { 0 };
        if va & checked_high != expected_high {
            return Err(Stage1Fault::Translation { level: 0 }.into());
        }
        let mut base = self.config.context.table_base;
        if base >> self.config.output_bits != 0 {
            return Err(Stage1Fault::AddressSize { level: 0 }.into());
        }
        let mut ap_table = 0;
        let granule = self.config.granule.offset_bits();
        let stride = granule - 3;
        let mut index_bits = self.first_index_bits;
        for level in self.start_level..=3 {
            let offset_bits = self.config.granule.level_shift(level);
            let index = (va >> offset_bits) & ((1 << index_bits) - 1);
            let address = base | (index << 3);
            let (physical_address, bytes) =
                read_descriptor(address, space).ok_or(Stage1WalkError::DescriptorUnavailable {
                    level,
                    physical_address: address,
                })?;
            let descriptor = if self.config.descriptor_endian == MemoryEndian::Big {
                u64::from_be_bytes(bytes)
            } else {
                u64::from_le_bytes(bytes)
            };
            reads.push(Stage1DescriptorRead {
                level,
                physical_address,
                bytes,
                descriptor,
            });
            match (level, descriptor & 3) {
                (0..=2, 3) => {
                    base = descriptor_base(descriptor, granule, self.config.large_physical_64k);
                    if base >> self.config.output_bits != 0 {
                        return Err(Stage1Fault::AddressSize { level }.into());
                    }
                    index_bits = stride;
                    if self.config.hierarchical_permissions {
                        ap_table |= (descriptor >> 61) & 3;
                    }
                    if descriptor & (1 << 63) != 0 {
                        space = Stage1PhysicalSpace::NonSecure;
                    }
                }
                (_, 1) | (3, 3) if descriptor & 2 != 0 || self.block_supported(level) => {
                    if descriptor & (1 << 52) != 0 {
                        return Err(Stage1WalkError::ContiguousLeaf { level });
                    }
                    let offset_mask = (1 << offset_bits) - 1;
                    let output =
                        descriptor_base(descriptor, offset_bits, self.config.large_physical_64k)
                            | (va & offset_mask);
                    if output >> self.config.output_bits != 0 {
                        return Err(Stage1Fault::AddressSize { level }.into());
                    }
                    if descriptor & (1 << 10) == 0 {
                        return Err(Stage1Fault::AccessFlag { level }.into());
                    }
                    let user_read = descriptor & (1 << 6) != 0 && ap_table & 1 == 0;
                    let writable = descriptor & (1 << 7) == 0 && ap_table & 2 == 0;
                    if descriptor & (1 << 5) != 0 {
                        space = Stage1PhysicalSpace::NonSecure;
                    }
                    return Ok(Stage1Leaf {
                        translation: Stage1Translation {
                            physical_address: output,
                            level,
                            attr_index: ((descriptor >> 2) & 7) as u8,
                            non_global: descriptor & (1 << 11) != 0,
                        },
                        space,
                        user_read,
                        writable,
                    });
                }
                _ => return Err(Stage1Fault::Translation { level }.into()),
            }
        }
        // A level 3 descriptor terminates the walk or returns a fault.
        unreachable!()
    }
}
