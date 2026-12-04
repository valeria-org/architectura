//! A cold stage-1 walk for a Non-secure EL1&0 regime, with stage 2 disabled.
//!
//! The caller resolves the controls for TTBR0, a 48-bit lower VA, a 4 KiB
//! granule and 64-bit descriptors. This path uses direct permissions and
//! software-managed access flags. TBI, EPAN, overlay permissions and BBML1
//! nT handling are off. Contiguous leaf groups are outside this walk.

use architectura_core::MemoryEndian;

const DESCRIPTOR_ADDRESS_MASK: u64 = 0x0000_ffff_ffff_f000;
#[cfg(feature = "arm64-guest")]
pub(super) const MAX_DESCRIPTOR_READS: usize = 4;

/// Effective TTBR0 identity. The ASID can come from either TTBR as selected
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage1Walk {
    context: Stage1Context,
    output_bits: u8,
    descriptor_endian: MemoryEndian,
    hierarchical_permissions: bool,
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
pub enum Stage1Fault {
    AddressSize { level: u8 },
    Translation { level: u8 },
    AccessFlag { level: u8 },
    Permission { level: u8 },
}

impl Stage1Fault {
    /// Data Fault Status Code for the reported stage-1 level.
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

impl Stage1Walk {
    pub fn new(
        context: Stage1Context,
        output_bits: u8,
        descriptor_endian: MemoryEndian,
        hierarchical_permissions: bool,
    ) -> Result<Self, Stage1ConfigError> {
        if context.table_base & !DESCRIPTOR_ADDRESS_MASK != 0 {
            return Err(Stage1ConfigError::TableBase);
        }
        if !matches!(output_bits, 32 | 36 | 40 | 42 | 44 | 48) {
            return Err(Stage1ConfigError::PhysicalAddressSize);
        }
        if !matches!(descriptor_endian, MemoryEndian::Little | MemoryEndian::Big) {
            return Err(Stage1ConfigError::DescriptorEndian);
        }
        Ok(Self {
            context,
            output_bits,
            descriptor_endian,
            hierarchical_permissions,
        })
    }

    /// Walk live Non-secure physical bytes. Preserve returned descriptor
    /// values even when decoding or permissions subsequently fault.
    pub fn translate(
        self,
        virtual_address: u64,
        access: Stage1Access,
        read_descriptor: impl FnMut(u64) -> Option<[u8; 8]>,
    ) -> Stage1WalkTrace {
        let mut reads = Vec::new();
        let outcome = self.walk(virtual_address, access, read_descriptor, &mut reads);
        Stage1WalkTrace {
            context: self.context,
            virtual_address,
            access,
            reads,
            outcome,
        }
    }

    fn walk(
        self,
        va: u64,
        access: Stage1Access,
        mut read_descriptor: impl FnMut(u64) -> Option<[u8; 8]>,
        reads: &mut Vec<Stage1DescriptorRead>,
    ) -> Result<Stage1Translation, Stage1WalkError> {
        if va & (1 << 55) != 0 {
            return Err(Stage1WalkError::UpperRange);
        }
        if va >> 48 != 0 {
            return Err(Stage1Fault::Translation { level: 0 }.into());
        }
        let mut base = self.context.table_base;
        if base >> self.output_bits != 0 {
            return Err(Stage1Fault::AddressSize { level: 0 }.into());
        }
        let mut ap_table = 0;
        for (level, offset_bits) in [39, 30, 21, 12].into_iter().enumerate() {
            let level = level as u8;
            let physical_address = base | (((va >> offset_bits) & 0x1ff) << 3);
            let bytes = read_descriptor(physical_address).ok_or(
                Stage1WalkError::DescriptorUnavailable {
                    level,
                    physical_address,
                },
            )?;
            let descriptor = if self.descriptor_endian == MemoryEndian::Big {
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
                    base = descriptor & DESCRIPTOR_ADDRESS_MASK;
                    if base >> self.output_bits != 0 {
                        return Err(Stage1Fault::AddressSize { level }.into());
                    }
                    if self.hierarchical_permissions {
                        ap_table |= (descriptor >> 61) & 3;
                    }
                }
                (1..=2, 1) | (3, 3) => {
                    if descriptor & (1 << 52) != 0 {
                        return Err(Stage1WalkError::ContiguousLeaf { level });
                    }
                    let offset_mask = (1 << offset_bits) - 1;
                    let output =
                        (descriptor & DESCRIPTOR_ADDRESS_MASK & !offset_mask) | (va & offset_mask);
                    if output >> self.output_bits != 0 {
                        return Err(Stage1Fault::AddressSize { level }.into());
                    }
                    if descriptor & (1 << 10) == 0 {
                        return Err(Stage1Fault::AccessFlag { level }.into());
                    }
                    let user_read = descriptor & (1 << 6) != 0 && ap_table & 1 == 0;
                    let writable = descriptor & (1 << 7) == 0 && ap_table & 2 == 0;
                    let permitted = match access {
                        Stage1Access::Read(Stage1AccessLevel::El0) => user_read,
                        Stage1Access::Write(Stage1AccessLevel::El0) => user_read && writable,
                        Stage1Access::Read(Stage1AccessLevel::El1 { pan }) => !(pan && user_read),
                        Stage1Access::Write(Stage1AccessLevel::El1 { pan }) => {
                            writable && !(pan && user_read)
                        }
                    };
                    if !permitted {
                        return Err(Stage1Fault::Permission { level }.into());
                    }
                    return Ok(Stage1Translation {
                        physical_address: output,
                        level,
                        attr_index: ((descriptor >> 2) & 7) as u8,
                        non_global: descriptor & (1 << 11) != 0,
                    });
                }
                _ => return Err(Stage1Fault::Translation { level }.into()),
            }
        }
        // A level 3 descriptor terminates the walk or returns a fault.
        unreachable!()
    }
}
