//! The architecture manifest — a target's structural properties as data. A Rust
//! `const` for built-in architectures (zero runtime cost, type-checked) or a
//! RON/JSON file for custom ones.

use crate::architectural_value::{ArchitecturalValueKindDesc, ArchitecturalValueOperationDesc};
use crate::fault::{ExceptionModel, FaultKind};
use crate::flags::Flag;
use crate::limits::{LimitExceeded, ResourceKind, ResourceLimits};
use crate::memory::AddressSpaceDesc;
use crate::mode::ModeDesc;
use crate::operand::Segment;
use crate::register::{RegisterDesc, RegisterFile, RegisterId};
use crate::types::Endian;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Neutral architecture id. Kept as a small newtype (not an enum) so custom
/// architectures can mint their own without a core change.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Architecture(pub u16);

impl Architecture {
    pub const AMD64: Architecture = Architecture(0);
    pub const ARM64: Architecture = Architecture(1);
    pub const X86: Architecture = Architecture(3);
}

/// Manifest-local identity of one consumer-selectable architecture profile.
///
/// Profiles classify semantic-catalog subsets (for example an x86-64 baseline
/// or AArch64 SVE forms). They are deliberately distinct from
/// [`crate::DecodeFeature`], which describes features enabled for one decoder
/// invocation. A form may belong to more than one overlapping profile.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ArchitectureProfileId(pub u16);

impl ArchitectureProfileId {
    pub const fn new(value: u16) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u16 {
        self.0
    }
}

/// Stable metadata for one architecture-owned semantic-catalog selector.
///
/// `name` is the external identity used by coverage artifacts and command-line
/// queries. Profile descriptors do not themselves claim that every member is
/// implemented, nor do they describe a complete hardware feature set; exact
/// per-form membership and fidelity remain architecture-owned coverage data.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ArchitectureProfileDesc {
    pub id: ArchitectureProfileId,
    pub name: &'static str,
    pub description: &'static str,
}

impl ArchitectureProfileDesc {
    pub const fn new(
        id: ArchitectureProfileId,
        name: &'static str,
        description: &'static str,
    ) -> Self {
        Self {
            id,
            name,
            description,
        }
    }
}

/// Everything the framework needs to know about a target's shape.
#[derive(Clone, Copy, Debug)]
pub struct ArchManifest {
    pub name: &'static str,
    pub id: Architecture,
    /// Decode config + semantic profile per mode.
    pub modes: &'static [ModeDesc],
    /// 0 for x86/ARM64; 1 for MIPS/SPARC.
    pub branch_delay_slots: u8,
    pub register_file: RegisterFile,
    pub flag_model: FlagModel,
    pub addressing: AddressingModel,
    pub privilege: PrivilegeModel,
    pub stack_model: StackModel,
    /// Named guest address spaces. Every valid manifest declares a `Data`
    /// default; alias groups state whether differently named spaces may refer to
    /// the same storage.
    pub address_spaces: &'static [AddressSpaceDesc],
    /// Legacy architecture default byte order. Guest-memory requests resolve
    /// through each [`AddressSpaceDesc`]'s endian policy and the active mode.
    pub endianness: Endian,
    pub extensions: &'static [Extension],
    /// Dense, architecture-owned semantic-catalog profile namespace.
    ///
    /// These are query selectors, not decoder enable bits. The decoder feature
    /// namespace remains in [`Self::extensions`].
    pub profiles: &'static [ArchitectureProfileDesc],
    /// Optional manifest-owned value kinds with architectural state outside
    /// their ordinary payload representation.
    pub architectural_value_kinds: &'static [ArchitecturalValueKindDesc],
    /// Typed operations which may consume or produce architectural values.
    pub architectural_value_operations: &'static [ArchitecturalValueOperationDesc],
    /// Legacy Data-space granularity retained for manifest compatibility. New
    /// memory requests use `address_spaces` and never apply this value to an
    /// unlisted Code, I/O, or vendor space.
    pub addressing_granularity_bits: u16,
}

impl ArchManifest {
    /// Resolve one dense manifest-local architecture-profile identity.
    pub fn architecture_profile(
        &self,
        id: ArchitectureProfileId,
    ) -> Option<&ArchitectureProfileDesc> {
        self.profiles
            .get(usize::from(id.0))
            .filter(|profile| profile.id == id)
    }

    /// Resolve one profile by its stable external name.
    pub fn architecture_profile_named(&self, name: &str) -> Option<&ArchitectureProfileDesc> {
        self.profiles.iter().find(|profile| profile.name == name)
    }

    /// Validate the profile namespace under caller-owned resource bounds.
    pub fn validate_architecture_profiles(
        &self,
        limits: &ResourceLimits,
    ) -> Result<(), ArchitectureProfileValidationError> {
        validate_architecture_profile_set(self.profiles, limits)
    }
}

/// Why an architecture profile namespace is not canonical or exceeds its
/// caller-selected admission budget.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArchitectureProfileValidationError {
    LimitExceeded(LimitExceeded),
    NonDenseIdentity {
        position: usize,
        actual: ArchitectureProfileId,
    },
    EmptyName {
        id: ArchitectureProfileId,
    },
    NonCanonicalName {
        id: ArchitectureProfileId,
        name: &'static str,
    },
    EmptyDescription {
        id: ArchitectureProfileId,
    },
    DuplicateName {
        name: &'static str,
    },
}

impl core::fmt::Display for ArchitectureProfileValidationError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LimitExceeded(error) => write!(formatter, "{error}"),
            Self::NonDenseIdentity { position, actual } => write!(
                formatter,
                "architecture profile at position {position} has identity {}, expected {position}",
                actual.0
            ),
            Self::EmptyName { id } => {
                write!(formatter, "architecture profile {} has an empty name", id.0)
            }
            Self::NonCanonicalName { id, name } => write!(
                formatter,
                "architecture profile {} has non-canonical name {name:?}",
                id.0
            ),
            Self::EmptyDescription { id } => write!(
                formatter,
                "architecture profile {} has an empty description",
                id.0
            ),
            Self::DuplicateName { name } => {
                write!(
                    formatter,
                    "architecture profile name {name:?} is declared more than once"
                )
            }
        }
    }
}

impl std::error::Error for ArchitectureProfileValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            _ => None,
        }
    }
}

impl From<LimitExceeded> for ArchitectureProfileValidationError {
    fn from(error: LimitExceeded) -> Self {
        Self::LimitExceeded(error)
    }
}

/// Validate a standalone profile descriptor set before attaching it to a
/// manifest.
pub fn validate_architecture_profile_set(
    profiles: &[ArchitectureProfileDesc],
    limits: &ResourceLimits,
) -> Result<(), ArchitectureProfileValidationError> {
    limits.check(
        ResourceKind::Identifiers,
        u64::try_from(profiles.len()).unwrap_or(u64::MAX),
    )?;

    let mut string_bytes = 0_u64;
    for (position, profile) in profiles.iter().enumerate() {
        if usize::from(profile.id.0) != position {
            return Err(ArchitectureProfileValidationError::NonDenseIdentity {
                position,
                actual: profile.id,
            });
        }
        if profile.name.is_empty() {
            return Err(ArchitectureProfileValidationError::EmptyName { id: profile.id });
        }
        if !profile.name.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
        }) {
            return Err(ArchitectureProfileValidationError::NonCanonicalName {
                id: profile.id,
                name: profile.name,
            });
        }
        if profile.description.is_empty() {
            return Err(ArchitectureProfileValidationError::EmptyDescription { id: profile.id });
        }
        if profiles[..position]
            .iter()
            .any(|previous| previous.name == profile.name)
        {
            return Err(ArchitectureProfileValidationError::DuplicateName { name: profile.name });
        }
        string_bytes = string_bytes
            .checked_add(u64::try_from(profile.name.len()).unwrap_or(u64::MAX))
            .and_then(|total| {
                total.checked_add(u64::try_from(profile.description.len()).unwrap_or(u64::MAX))
            })
            .unwrap_or(u64::MAX);
        limits.check(ResourceKind::StringBytes, string_bytes)?;
    }
    Ok(())
}

// ───────────────────────────── flags ─────────────────────────────

/// The flag model: which flags exist, how they are selected per instruction, and
/// the carry polarity that distinguishes x86 from ARM64 subtraction.
#[derive(Clone, Copy, Debug)]
pub struct FlagModel {
    pub flags: &'static [FlagDesc],
    pub write_policy: FlagWritePolicy,
    pub carry_polarity: CarryPolarity,
    /// x86 per-CPU vendor overrides for architecturally-undefined flags. `None`
    /// elsewhere.
    pub vendor_profiles: Option<VendorProfiles>,
}

impl FlagModel {
    /// A flagless architecture (MIPS, RISC-V base).
    pub const NONE: FlagModel = FlagModel {
        flags: &[],
        write_policy: FlagWritePolicy::None,
        carry_polarity: CarryPolarity::BorrowSet,
        vendor_profiles: None,
    };

    /// Look up the register backing a conceptual flag.
    pub fn reg_of(&self, flag: Flag) -> Option<RegisterDesc> {
        self.flags.iter().find(|f| f.flag == flag).map(|f| f.reg)
    }

    /// The conceptual flag backed by `reg`, if `reg` is exactly one of the
    /// declared flag registers. Flag-role registers outside the conceptual
    /// vocabulary (x86 `DF`) and wider views of a flag bank return `None`.
    pub fn flag_of(&self, reg: RegisterDesc) -> Option<Flag> {
        self.flags.iter().find(|f| f.reg == reg).map(|f| f.flag)
    }
}

/// One flag's declaration: which conceptual flag it is, and the 1-bit register
/// that backs it. `(bank, index)` support flag banks (PowerPC CR0–CR7).
#[derive(Clone, Copy, Debug)]
pub struct FlagDesc {
    pub flag: Flag,
    pub reg: RegisterDesc,
    /// Flag-bank index for architectures with multiple condition fields.
    pub bank: u8,
}

impl FlagDesc {
    pub const fn new(flag: Flag, reg: RegisterDesc) -> Self {
        FlagDesc { flag, reg, bank: 0 }
    }
}

/// How flags are written per instruction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum FlagWritePolicy {
    /// ARM64: an `S`-form instruction writes all NZCV.
    AllOrNothing,
    /// x86: per-mnemonic write/clear/set/undef masks.
    PerInstruction,
    /// No flags at all.
    None,
}

/// Carry-flag polarity on subtraction — the one genuine divergence between x86
/// and ARM64 condition/borrow handling.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum CarryPolarity {
    /// x86: `CF` is set on borrow (`lhs <u rhs`).
    BorrowSet,
    /// ARM64: `C` is *clear* on borrow (`C = lhs >=u rhs`).
    BorrowClear,
}

/// A recipe from the fixed computation vocabulary (~8 distinct formulas across
/// both architectures). ARM64's C-polarity inversion is just a different recipe
/// for the same concept.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FlagRecipe {
    /// `result == 0`.
    Zero,
    /// `result < 0` (signed).
    Sign,
    /// CF on add: `result <u lhs`.
    CarryAdd,
    /// CF on sub (x86): `lhs <u rhs`.
    BorrowSub,
    /// C on sub (ARM64, inverted): `lhs >=u rhs`.
    NoBorrowSub,
    /// OF/V on add.
    OverflowAdd,
    /// OF/V on sub.
    OverflowSub,
    /// PF: even parity of the low byte.
    Parity,
    /// AF: bit 4 of `lhs ^ rhs ^ result`.
    AuxCarry,
    /// Constant 0.
    Cleared,
    /// Constant 1.
    Set,
    /// Architecturally undefined.
    Undefined,
    /// Saturating sticky-or (ARM `Q`, DSP overflow): never clears once set.
    StickyOr,
}

/// x86 per-vendor profiles for architecturally-undefined flag results
/// (libLISA-style tables). Kept opaque in the neutral core; the x86 adapter
/// supplies the concrete data.
#[derive(Clone, Copy, Debug)]
pub struct VendorProfiles {
    pub name: &'static str,
}

// ─────────────────────────── addressing ───────────────────────────

#[derive(Clone, Copy, Debug)]
pub struct AddressingModel {
    pub has_segments: bool,
    /// Optional architectural register cell holding each x86 segment's linear
    /// base, ordered ES/CS/SS/DS/FS/GS. Unmapped segments retain the legacy
    /// architecture-intrinsic fallback.
    pub segment_bases: [Option<RegisterDesc>; 6],
    pub has_index_scale: bool,
    pub has_writeback: WritebackKind,
    pub rip_relative: bool,
    pub max_displacement_bits: u16,
    /// Hidden segment descriptor caches used by the opt-in
    /// [`crate::SegmentationModel::Architectural`] model; `None` for
    /// architectures without descriptor segmentation.
    pub segment_caches: Option<&'static crate::segmentation::SegmentCacheLayout>,
}

impl AddressingModel {
    pub const fn segment_base(self, segment: Segment) -> Option<RegisterDesc> {
        self.segment_bases[segment as usize]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum WritebackKind {
    #[default]
    None,
    PreIndex,
    PostIndex,
    Both,
}

// ─────────────────────────── privilege ───────────────────────────

#[derive(Clone, Copy, Debug)]
pub struct PrivilegeModel {
    pub rings: &'static [PrivilegeLevel],
    pub faults: &'static [FaultKind],
    pub exception_entry: ExceptionModel,
}

impl PrivilegeModel {
    pub const NONE: PrivilegeModel = PrivilegeModel {
        rings: &[],
        faults: &[],
        exception_entry: ExceptionModel::None,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct PrivilegeLevel {
    pub name: &'static str,
    /// Ring / EL number (0 = most privileged).
    pub level: u8,
}

// ─────────────────────────── stack ───────────────────────────

#[derive(Clone, Copy, Debug)]
pub struct StackModel {
    pub direction: StackDirection,
    pub alignment_bytes: u16,
    pub sp: RegisterDesc,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum StackDirection {
    /// PUSH decrements SP (x86, ARM64).
    #[default]
    Down,
    Up,
}

/// An ISA extension grouping (SSE4.2, BMI2, NEON, SVE, a custom extension).
#[derive(Clone, Copy, Debug)]
pub struct Extension {
    pub name: &'static str,
}

impl Extension {
    pub const fn new(name: &'static str) -> Self {
        Extension { name }
    }
}

/// A zero-register declaration, referenced by the operand reader so a read of
/// ARM64's `XZR` returns `imm(0)`.
pub type ZeroRegister = RegisterId;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AddressSpaceAliasGroup, MemoryAccessClass, RegisterBank, RegisterRole, SubRegMap,
        WriteRules,
    };

    static TEST_SP: RegisterDesc = RegisterDesc::physical(0, u8::MAX, 64);
    static TEST_SPACES: &[AddressSpaceDesc] = &[AddressSpaceDesc::fixed(
        crate::AddrSpace::Data,
        "data",
        AddressSpaceAliasGroup(0),
        8,
        Endian::Little,
        MemoryAccessClass::NormalData,
    )];
    static TEST_BANKS: &[RegisterBank] = &[RegisterBank {
        name: "gpr",
        base_cid: 0,
        count: 1,
        widths: &[64],
        sub_register_map: SubRegMap::None,
        role: RegisterRole::Physical,
        banked_by: None,
    }];
    static TEST_PROFILES: &[ArchitectureProfileDesc] = &[
        ArchitectureProfileDesc::new(
            ArchitectureProfileId::new(0),
            "test.base",
            "Base test profile.",
        ),
        ArchitectureProfileDesc::new(
            ArchitectureProfileId::new(1),
            "test.vector",
            "Vector test profile.",
        ),
    ];

    fn manifest(profiles: &'static [ArchitectureProfileDesc]) -> ArchManifest {
        ArchManifest {
            name: "profile-test",
            id: Architecture(0xfffd),
            modes: &[],
            branch_delay_slots: 0,
            register_file: RegisterFile {
                banks: TEST_BANKS,
                zero_register: None,
                link_register: None,
                stack_pointer: TEST_SP,
                write_rules: WriteRules::NONE,
            },
            flag_model: FlagModel::NONE,
            addressing: AddressingModel {
                has_segments: false,
                segment_bases: [None; 6],
                has_index_scale: false,
                has_writeback: WritebackKind::None,
                rip_relative: false,
                max_displacement_bits: 0,
                segment_caches: None,
            },
            privilege: PrivilegeModel::NONE,
            stack_model: StackModel {
                direction: StackDirection::Down,
                alignment_bytes: 8,
                sp: TEST_SP,
            },
            address_spaces: TEST_SPACES,
            endianness: Endian::Little,
            extensions: &[],
            profiles,
            architectural_value_kinds: &[],
            architectural_value_operations: &[],
            addressing_granularity_bits: 8,
        }
    }

    #[test]
    fn dense_profiles_validate_and_support_both_lookup_forms() {
        let manifest = manifest(TEST_PROFILES);
        manifest
            .validate_architecture_profiles(&ResourceLimits::STANDARD)
            .unwrap();
        assert_eq!(
            manifest
                .architecture_profile(ArchitectureProfileId::new(1))
                .map(|profile| profile.name),
            Some("test.vector")
        );
        assert_eq!(
            manifest
                .architecture_profile_named("test.base")
                .map(|profile| profile.id),
            Some(ArchitectureProfileId::new(0))
        );
        assert!(manifest
            .architecture_profile(ArchitectureProfileId::new(2))
            .is_none());
        assert!(manifest
            .architecture_profile_named("test.missing")
            .is_none());
    }

    #[test]
    fn profile_validation_rejects_noncanonical_namespaces() {
        static NON_DENSE: &[ArchitectureProfileDesc] = &[ArchitectureProfileDesc::new(
            ArchitectureProfileId::new(1),
            "test.base",
            "Base test profile.",
        )];
        assert_eq!(
            validate_architecture_profile_set(NON_DENSE, &ResourceLimits::STANDARD),
            Err(ArchitectureProfileValidationError::NonDenseIdentity {
                position: 0,
                actual: ArchitectureProfileId::new(1),
            })
        );

        static DUPLICATE: &[ArchitectureProfileDesc] = &[
            ArchitectureProfileDesc::new(
                ArchitectureProfileId::new(0),
                "test.base",
                "First profile.",
            ),
            ArchitectureProfileDesc::new(
                ArchitectureProfileId::new(1),
                "test.base",
                "Second profile.",
            ),
        ];
        assert_eq!(
            validate_architecture_profile_set(DUPLICATE, &ResourceLimits::STANDARD),
            Err(ArchitectureProfileValidationError::DuplicateName { name: "test.base" })
        );

        static NON_CANONICAL: &[ArchitectureProfileDesc] = &[ArchitectureProfileDesc::new(
            ArchitectureProfileId::new(0),
            "Test Base",
            "Base test profile.",
        )];
        assert_eq!(
            validate_architecture_profile_set(NON_CANONICAL, &ResourceLimits::STANDARD),
            Err(ArchitectureProfileValidationError::NonCanonicalName {
                id: ArchitectureProfileId::new(0),
                name: "Test Base",
            })
        );
    }

    #[test]
    fn profile_validation_applies_aggregate_resource_bounds() {
        let identifier_limits = ResourceLimits {
            identifiers: 1,
            ..ResourceLimits::STANDARD
        };
        assert!(matches!(
            validate_architecture_profile_set(TEST_PROFILES, &identifier_limits),
            Err(ArchitectureProfileValidationError::LimitExceeded(
                LimitExceeded {
                    resource: ResourceKind::Identifiers,
                    actual: 2,
                    ..
                }
            ))
        ));

        let string_limits = ResourceLimits {
            string_bytes: 20,
            ..ResourceLimits::STANDARD
        };
        assert!(matches!(
            validate_architecture_profile_set(TEST_PROFILES, &string_limits),
            Err(ArchitectureProfileValidationError::LimitExceeded(
                LimitExceeded {
                    resource: ResourceKind::StringBytes,
                    ..
                }
            ))
        ));
    }
}
