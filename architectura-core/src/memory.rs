//! Backend-neutral guest-memory access metadata.
//!
//! This module describes the architectural contract of a memory event without
//! embedding an emitter value.  An event representation is expected to carry
//! its address, predicate, transferred value, and dynamic mask separately.
//! Keeping those values out of [`MemoryAccessRequest`] lets the same descriptor
//! be used by recorders, symbolic executors, and target-IR lowerings.
//!
//! [`MemoryAccessRequest::validate`] checks kind-independent structure.
//! [`MemoryAccessRequest::validate_for`] adds guest-event rules and returns the
//! runtime bindings required by that kind. Once an event node exists,
//! [`MemoryAccessRequest::validate_event`] checks its [`MemoryEventDescriptor`].
//! Both kind-specific entry points return [`MemoryValidationReport`], keeping
//! honest incompleteness separate from [`MemoryValidationError`].

use core::fmt;

use crate::manifest::ArchManifest;
use crate::operand::AddrSpace;
use crate::ops::MemOrdering;
use crate::register::{RegisterDesc, RegisterId, RegisterRole};
use crate::types::Endian;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Byte order for one guest-memory access.
///
/// This is intentionally separate from [`Endian`]: architecture manifests have
/// a known default, while imported or incompletely decoded memory events need a
/// conservative `Unknown` state rather than silently choosing little endian.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryEndian {
    Little,
    Big,
    #[default]
    Unknown,
}

impl MemoryEndian {
    pub const fn from_arch_endian(endian: Endian) -> Self {
        match endian {
            Endian::Little => Self::Little,
            Endian::Big => Self::Big,
        }
    }
}

impl From<Endian> for MemoryEndian {
    fn from(endian: Endian) -> Self {
        Self::from_arch_endian(endian)
    }
}

/// Stable identity of one alias class inside an architecture manifest. Address
/// spaces in the same class may name the same storage (for example, von Neumann
/// `Data` and `Code`); distinct classes are conservatively non-aliasing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AddressSpaceAliasGroup(pub u32);

/// How an address space obtains byte order for a particular access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum AddressSpaceEndianPolicy {
    /// Resolve from the active [`ModeProfile`](crate::ModeProfile).
    ModeDerived,
    Fixed(Endian),
    Unknown,
}

impl AddressSpaceEndianPolicy {
    pub const fn resolve(self, mode_endian: Endian) -> MemoryEndian {
        match self {
            Self::ModeDerived => MemoryEndian::from_arch_endian(mode_endian),
            Self::Fixed(endian) => MemoryEndian::from_arch_endian(endian),
            Self::Unknown => MemoryEndian::Unknown,
        }
    }
}

/// Whether an access request retained a manifest-resolved name and alias class.
/// The owned name keeps serialized requests independent of a manifest's static
/// string lifetime.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum AddressSpaceResolution {
    Resolved {
        name: Box<str>,
        alias_group: AddressSpaceAliasGroup,
    },
    Unknown,
}

/// Address-space granularity retained by a serializable access request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum AddressableUnitWidth {
    Bits(u16),
    /// The address-space identity was not declared by the manifest. No Data-space
    /// granularity is guessed for it.
    Unknown,
}

impl AddressableUnitWidth {
    pub const fn bits(self) -> Option<u16> {
        match self {
            Self::Bits(bits) => Some(bits),
            Self::Unknown => None,
        }
    }
}

/// Stable properties of a named address space.
///
/// Address width remains a per-access property because it may change with CPU
/// mode. The static name is copied into an owned [`AddressSpaceResolution`] when
/// a request is materialized, so requests remain fully serializable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct AddressSpaceDesc {
    pub space: AddrSpace,
    pub name: &'static str,
    pub alias_group: AddressSpaceAliasGroup,
    /// Bits in one address increment. This is 8 for conventional byte-addressed
    /// memory, 1 for bit-addressed memory, and may be a word width on a DSP.
    pub addressable_unit_bits: u16,
    pub endian_policy: AddressSpaceEndianPolicy,
    pub class: MemoryAccessClass,
}

impl AddressSpaceDesc {
    pub const fn new(
        space: AddrSpace,
        name: &'static str,
        alias_group: AddressSpaceAliasGroup,
        addressable_unit_bits: u16,
        endian_policy: AddressSpaceEndianPolicy,
        class: MemoryAccessClass,
    ) -> Self {
        Self {
            space,
            name,
            alias_group,
            addressable_unit_bits,
            endian_policy,
            class,
        }
    }

    pub const fn mode_derived(
        space: AddrSpace,
        name: &'static str,
        alias_group: AddressSpaceAliasGroup,
        addressable_unit_bits: u16,
        class: MemoryAccessClass,
    ) -> Self {
        Self::new(
            space,
            name,
            alias_group,
            addressable_unit_bits,
            AddressSpaceEndianPolicy::ModeDerived,
            class,
        )
    }

    pub const fn fixed(
        space: AddrSpace,
        name: &'static str,
        alias_group: AddressSpaceAliasGroup,
        addressable_unit_bits: u16,
        endian: Endian,
        class: MemoryAccessClass,
    ) -> Self {
        Self::new(
            space,
            name,
            alias_group,
            addressable_unit_bits,
            AddressSpaceEndianPolicy::Fixed(endian),
            class,
        )
    }

    pub fn validate(self) -> Result<(), AddressSpaceManifestError> {
        if self.name.is_empty() {
            return Err(AddressSpaceManifestError::EmptyName { space: self.space });
        }
        if self.addressable_unit_bits == 0 {
            return Err(AddressSpaceManifestError::ZeroAddressableUnitWidth {
                space: self.space,
                name: self.name,
            });
        }
        Ok(())
    }

    pub const fn resolved_endian(self, mode_endian: Endian) -> MemoryEndian {
        self.endian_policy.resolve(mode_endian)
    }

    /// Start a request using this space's manifest name, alias class, granularity,
    /// access class, and resolved byte order.
    pub fn access(
        self,
        address_width_bits: u16,
        data_width_bits: u16,
        mode_endian: Endian,
    ) -> MemoryAccessRequest {
        let mut request = MemoryAccessRequest::new(
            self.space,
            address_width_bits,
            data_width_bits,
            self.addressable_unit_bits,
            self.resolved_endian(mode_endian),
        );
        request.space_resolution = AddressSpaceResolution::Resolved {
            name: self.name.into(),
            alias_group: self.alias_group,
        };
        request.class = self.class;
        request
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AddressSpaceManifestError {
    MissingDataSpace,
    DataSpaceEndianUnknown,
    EmptyName {
        space: AddrSpace,
    },
    ZeroAddressableUnitWidth {
        space: AddrSpace,
        name: &'static str,
    },
    DuplicateIdentity {
        space: AddrSpace,
    },
    DuplicateName {
        name: &'static str,
    },
}

impl fmt::Display for AddressSpaceManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingDataSpace => {
                f.write_str("architecture manifest has no Data address space")
            }
            Self::DataSpaceEndianUnknown => {
                f.write_str("the manifest's default Data space has unknown endian policy")
            }
            Self::EmptyName { space } => write!(f, "address space {space:?} has an empty name"),
            Self::ZeroAddressableUnitWidth { space, name } => write!(
                f,
                "address space {name:?} ({space:?}) has zero-width addressable units"
            ),
            Self::DuplicateIdentity { space } => {
                write!(
                    f,
                    "address-space identity {space:?} is declared more than once"
                )
            }
            Self::DuplicateName { name } => {
                write!(f, "address-space name {name:?} is declared more than once")
            }
        }
    }
}

impl std::error::Error for AddressSpaceManifestError {}

impl ArchManifest {
    pub fn resolve_address_space(&self, space: AddrSpace) -> Option<&AddressSpaceDesc> {
        self.address_spaces.iter().find(|desc| desc.space == space)
    }

    pub fn address_space_named(&self, name: &str) -> Option<&AddressSpaceDesc> {
        self.address_spaces.iter().find(|desc| desc.name == name)
    }

    pub fn default_data_address_space(
        &self,
    ) -> Result<&AddressSpaceDesc, AddressSpaceManifestError> {
        self.resolve_address_space(AddrSpace::Data)
            .ok_or(AddressSpaceManifestError::MissingDataSpace)
    }

    /// Validate the address-space namespace before any access request is emitted.
    pub fn validate_address_spaces(&self) -> Result<(), AddressSpaceManifestError> {
        validate_address_space_set(self.address_spaces)
    }
}

/// Validate a standalone descriptor set before attaching it to a manifest.
pub fn validate_address_space_set(
    address_spaces: &[AddressSpaceDesc],
) -> Result<(), AddressSpaceManifestError> {
    for (index, desc) in address_spaces.iter().copied().enumerate() {
        desc.validate()?;
        for previous in &address_spaces[..index] {
            if previous.space == desc.space {
                return Err(AddressSpaceManifestError::DuplicateIdentity { space: desc.space });
            }
            if previous.name == desc.name {
                return Err(AddressSpaceManifestError::DuplicateName { name: desc.name });
            }
        }
    }
    let data = address_spaces
        .iter()
        .find(|desc| desc.space == AddrSpace::Data)
        .ok_or(AddressSpaceManifestError::MissingDataSpace)?;
    if matches!(data.endian_policy, AddressSpaceEndianPolicy::Unknown) {
        return Err(AddressSpaceManifestError::DataSpaceEndianUnknown);
    }
    Ok(())
}

/// Canonical owned bit pattern used for constant masks and false-load values.
/// Limbs are little endian and the final limb has no bits outside `bits` set.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryBitPattern {
    bits: u16,
    limbs: Box<[u64]>,
}

impl MemoryBitPattern {
    pub fn new(bits: u16, limbs: &[u64]) -> Result<Self, MemoryBitPatternError> {
        if bits == 0 {
            return Err(MemoryBitPatternError::ZeroWidth);
        }
        let count = limb_count(bits);
        if limbs
            .get(count..)
            .is_some_and(|rest| rest.iter().any(|&limb| limb != 0))
        {
            return Err(MemoryBitPatternError::ValueOutsideWidth { bits });
        }
        if !bits.is_multiple_of(64)
            && limbs.get(count - 1).copied().unwrap_or(0) & !low_mask(bits % 64) != 0
        {
            return Err(MemoryBitPatternError::ValueOutsideWidth { bits });
        }

        let mut canonical = vec![0; count];
        let copied = limbs.len().min(count);
        canonical[..copied].copy_from_slice(&limbs[..copied]);
        Ok(Self {
            bits,
            limbs: canonical.into_boxed_slice(),
        })
    }

    pub const fn bits(&self) -> u16 {
        self.bits
    }

    pub fn limbs(&self) -> &[u64] {
        &self.limbs
    }

    pub fn validate(&self) -> Result<(), MemoryBitPatternError> {
        if self.bits == 0 {
            return Err(MemoryBitPatternError::ZeroWidth);
        }
        let count = limb_count(self.bits);
        if self.limbs.len() != count {
            return Err(MemoryBitPatternError::NonCanonicalLimbCount {
                bits: self.bits,
                expected: count,
                actual: self.limbs.len(),
            });
        }
        if !self.bits.is_multiple_of(64) && self.limbs[count - 1] & !low_mask(self.bits % 64) != 0 {
            return Err(MemoryBitPatternError::ValueOutsideWidth { bits: self.bits });
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryBitPatternError {
    ZeroWidth,
    ValueOutsideWidth {
        bits: u16,
    },
    NonCanonicalLimbCount {
        bits: u16,
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for MemoryBitPatternError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroWidth => f.write_str("a memory bit pattern cannot have zero width"),
            Self::ValueOutsideWidth { bits } => {
                write!(
                    f,
                    "memory bit pattern has bits outside its {bits}-bit width"
                )
            }
            Self::NonCanonicalLimbCount {
                bits,
                expected,
                actual,
            } => write!(
                f,
                "{bits}-bit memory pattern needs {expected} canonical limbs, found {actual}"
            ),
        }
    }
}

impl std::error::Error for MemoryBitPatternError {}

/// Unit selected by one bit of a transfer mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum TransferMaskUnit {
    Bit,
    /// An architectural byte is exactly eight bits, independently of the
    /// addressable-unit size of the target address space.
    Byte,
}

/// Which portions of the nominal data width are transferred.
///
/// `Dynamic` states that an event has a runtime mask input; the input itself is
/// deliberately owned by the event/value graph rather than this descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum TransferMask {
    All,
    Constant {
        unit: TransferMaskUnit,
        enabled: MemoryBitPattern,
    },
    Dynamic {
        unit: TransferMaskUnit,
    },
    Unknown {
        unit: TransferMaskUnit,
    },
}

/// Units used to state an alignment guarantee or requirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum AlignmentUnit {
    Bit,
    Byte,
    AddressableUnit,
}

/// Known alignment of the effective address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryAlignment {
    /// The source does not state an alignment guarantee.
    #[default]
    Unknown,
    /// The access permits any address representable in the address space; no
    /// alignment beyond its addressable unit is required or guaranteed.
    Unaligned,
    /// The effective address is known to have at least this alignment.
    AtLeast { boundary: u32, unit: AlignmentUnit },
    /// The ISA requires this alignment.  The event's fault/choice metadata
    /// determines the behavior of a violating address.
    Required { boundary: u32, unit: AlignmentUnit },
}

/// Whether an address or datum is evaluated when an event's predicate is false.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum EvaluationStrictness {
    SuppressedWhenFalse,
    EvaluatedWhenFalse,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GuardEvaluation {
    pub address: EvaluationStrictness,
    pub data: EvaluationStrictness,
}

impl GuardEvaluation {
    /// Conventional predication: neither address nor data is used by the event
    /// on the false path.
    pub const LAZY: Self = Self {
        address: EvaluationStrictness::SuppressedWhenFalse,
        data: EvaluationStrictness::SuppressedWhenFalse,
    };

    pub const UNKNOWN: Self = Self {
        address: EvaluationStrictness::Unknown,
        data: EvaluationStrictness::Unknown,
    };
}

/// Observable event/fault policy on the false side of a conditional access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FalseGuardEffect {
    /// Suppress the access, its ordering edges, reservation changes, and every
    /// memory-related fault.
    SuppressAccessAndFaults,
    /// Suppress transferred data but permit an implementation/ISA-defined
    /// address observation or fault.  This must not be inferred from eagerness.
    SuppressTransferOnly,
    Unknown,
}

/// Value produced by a false conditional load.  Store-like events use
/// `NotApplicable`.  `Preserve` refers to an explicit passthrough input carried
/// by the eventual event node; it does not embed that value here.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FalseLoadValue {
    NotApplicable,
    Zero,
    AllOnes,
    Preserve,
    Constant(MemoryBitPattern),
    Unknown,
}

/// Predication contract for this access.  A conditional event carries its
/// actual one-bit predicate separately.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum GuardPolicy {
    Unconditional,
    Conditional {
        evaluation: GuardEvaluation,
        false_effect: FalseGuardEffect,
        false_load: FalseLoadValue,
    },
}

/// Architectural shape of one guest-memory event.
///
/// This is deliberately independent of any target IR's load/store/atomic
/// vocabulary. In particular, [`MemoryEventKind::CompareExchange`] describes
/// guest success and failure paths; it does not inherit LLVM's ordering or
/// poison rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryEventKind {
    Read,
    Write,
    ReadModifyWrite,
    CompareExchange,
    LoadExclusive,
    StoreExclusive,
    /// An architecturally visible cache-maintenance or prefetch event. The
    /// [`MemoryAccessClass`] distinguishes the two purposes.
    CacheOrPrefetchVisible,
    /// A write-permission probe: performs every translation, protection,
    /// segment and alignment check a [`Self::Write`] of the request's width at
    /// the event address performs, and raises exactly the faults that write
    /// would raise, but transfers no data and changes no memory (no dirty or
    /// device side effect). Architectures whose instructions fault on an
    /// operand byte they do not write (x86 `FXSAVE`'s reserved area, masked
    /// `VEXTRACT*` destinations, `ENTER`'s final stack top) state it with this
    /// event instead of reading or rewriting the byte.
    WriteProbe,
    /// A memory-affecting event whose read/write/result shape is not known.
    Opaque,
}

impl MemoryEventKind {
    const fn has_data_input(self) -> bool {
        matches!(
            self,
            Self::Write | Self::ReadModifyWrite | Self::CompareExchange | Self::StoreExclusive
        )
    }

    const fn has_primary_data_result(self) -> bool {
        matches!(
            self,
            Self::Read | Self::ReadModifyWrite | Self::CompareExchange | Self::LoadExclusive
        )
    }

    const fn has_status_result(self) -> bool {
        matches!(self, Self::CompareExchange | Self::StoreExclusive)
    }

    const fn requires_atomicity(self) -> bool {
        matches!(
            self,
            Self::ReadModifyWrite
                | Self::CompareExchange
                | Self::LoadExclusive
                | Self::StoreExclusive
        )
    }
}

/// Architectural purpose of the access, independent of its read/write/RMW kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryAccessClass {
    NormalData,
    InstructionFetch,
    Stack,
    PageTable,
    Device,
    PortIo,
    Tag,
    CacheMaintenance,
    Prefetch,
    Debug,
    Opaque,
    Vendor(u16),
}

/// Permission regime requested by an instruction, independently of the address
/// space and memory's data/device classification. Consumers resolve it using
/// the guest architecture and execution state; it is not host privilege.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryPrivilegePolicy {
    /// The architecture's ordinary permissions for the current guest context.
    Current,
    /// Apply the architecture's unprivileged-instruction rules. In AArch64
    /// this uses EL0 permissions at EL1 unless UAO or effective NV/NV1 select
    /// current-EL permissions, and at host EL2 unless UAO selects EL2.
    Unprivileged,
    /// Imported metadata did not retain the permission regime.
    #[default]
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryVolatility {
    NonVolatile,
    Volatile,
    /// Volatility is determined by the resolved guest address or memory-map
    /// classification, rather than being uniform for this semantic site.
    AddressDependent,
    #[default]
    Unknown,
}

/// Whether performing the memory event can terminate or partition behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MayFaultPolicy {
    Never,
    MayFault,
    MustFault,
    #[default]
    Unknown,
}

/// Guest-memory ordering, not target-compiler ordering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryOrdering {
    /// Ordering does not apply to this event (for example, a non-observing hint).
    NotApplicable,
    /// Ordinary non-atomic access.  Required instruction-local order remains in
    /// the event graph and is not implied by this variant.
    Unordered,
    /// The source does not state whether or how the access is ordered.
    #[default]
    Unknown,
    Relaxed,
    Acquire,
    Release,
    AcquireRelease,
    SequentiallyConsistent,
    /// RCpc acquire (Arm's AcquirePC): retains acquire ordering of subsequent
    /// accesses, without the additional RCsc store-release/load-acquire edge
    /// or the same-observer read making a preceding release globally observed.
    /// This is a distinct guest contract, not an alias for `Acquire`. A backend
    /// unable to represent that distinction must reject or preserve an opaque
    /// contract rather than silently substitute another ordering.
    AcquirePerLocation,
    /// Arm LOAcquire: acquire ordering selected by the guest's limited
    /// ordering region configuration and physical address. This is not RCpc
    /// acquire or an unconditional system-wide acquire. A consumer must retain
    /// this contract until a guest LORegion adapter resolves it.
    AcquireLimitedRegion,
    /// Arm LORelease, with the same guest LORegion selection requirement.
    ReleaseLimitedRegion,
    /// A limited-order load with acquisition suppressed by its source
    /// contract. The access and its faults still occur, and its limited-order
    /// descriptor is retained without adding an acquire edge.
    RelaxedLimitedRegion,
}

impl MemoryOrdering {
    pub const fn is_atomic_strength(self) -> bool {
        matches!(
            self,
            Self::Relaxed
                | Self::Acquire
                | Self::Release
                | Self::AcquireRelease
                | Self::SequentiallyConsistent
                | Self::AcquirePerLocation
                | Self::AcquireLimitedRegion
                | Self::ReleaseLimitedRegion
                | Self::RelaxedLimitedRegion
        )
    }

    /// Whether guest LORegion state is needed to interpret this descriptor.
    pub const fn is_limited_region(self) -> bool {
        matches!(
            self,
            Self::AcquireLimitedRegion | Self::ReleaseLimitedRegion | Self::RelaxedLimitedRegion
        )
    }
}

impl From<MemOrdering> for MemoryOrdering {
    fn from(ordering: MemOrdering) -> Self {
        match ordering {
            MemOrdering::Relaxed => Self::Relaxed,
            MemOrdering::Acquire => Self::Acquire,
            MemOrdering::Release => Self::Release,
            MemOrdering::AcqRel => Self::AcquireRelease,
            MemOrdering::SeqCst => Self::SequentiallyConsistent,
        }
    }
}

/// Smallest unit for which atomic indivisibility is asserted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum AtomicUnit {
    /// The complete data width of this event.
    Access,
    Bits(u32),
    AddressableUnits(u32),
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum AtomicScope {
    Thread,
    Core,
    Cluster,
    Device,
    System,
    Custom(u16),
    Unknown,
}

/// Agents/memory region across which the atomic guarantee participates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum AtomicDomain {
    AddressSpace,
    NonShareable,
    InnerShareable,
    OuterShareable,
    Device,
    FullSystem,
    Custom(u16),
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AtomicGroupId(pub u32);

/// Position of an event inside one compound atomic group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AtomicGroupMembership {
    pub group: AtomicGroupId,
    pub member_index: u16,
    pub member_count: u16,
}

/// Which interruptions are permitted around a compound atomic access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum AtomicInterleaving {
    /// This event is indivisible; no claim is made about other group members.
    EventIndivisible,
    /// No external event may interleave between any members of the group.
    GroupIndivisible,
    /// Each member is atomic, but external events may occur between members.
    MembersMayInterleave,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AtomicAccess {
    pub unit: AtomicUnit,
    pub scope: AtomicScope,
    pub domain: AtomicDomain,
    pub group: Option<AtomicGroupMembership>,
    pub interleaving: AtomicInterleaving,
}

impl AtomicAccess {
    pub const fn single(unit: AtomicUnit, scope: AtomicScope, domain: AtomicDomain) -> Self {
        Self {
            unit,
            scope,
            domain,
            group: None,
            interleaving: AtomicInterleaving::EventIndivisible,
        }
    }
}

/// A policy identity is not an atomicity guarantee. Its provider must resolve
/// the access using guest state, address alignment, and translated memory
/// attributes before allowing memory effects. Unknown policies must be rejected,
/// never replaced with ordinary or sequential atomic accesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GuestAtomicityPolicy {
    /// Architecture namespace that defines the selector's meaning.
    pub architecture: crate::Architecture,
    /// Stable selector allocated by that architecture's semantics provider.
    /// Incompatible policy changes require a new selector.
    pub selector: u32,
}

impl GuestAtomicityPolicy {
    pub const fn new(architecture: crate::Architecture, selector: u32) -> Self {
        Self {
            architecture,
            selector,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum Atomicity {
    NonAtomic,
    Atomic(AtomicAccess),
    Unknown,
    /// Atomic units, scope/domain, and permitted interleaving are selected by
    /// a guest policy, rather than asserted unconditionally by this event.
    ///
    /// Group members belong to one dynamic compound access. A consumer must
    /// scope membership to its containing dynamic instruction and compound-
    /// access occurrence; reusing a group ID does not merge later occurrences.
    /// It must
    /// consider the complete group before performing its first memory effect:
    /// the policy may require indivisibility across all members. Member indices
    /// identify members, not their execution order; authored event order and
    /// each event's ordering/fault contract remain binding. Resolving atomicity
    /// alone does not authorize weakening those contracts or suppressing faults.
    GuestDefined {
        policy: GuestAtomicityPolicy,
        group: Option<AtomicGroupMembership>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ReservationId(pub u32);

/// Effect on an LL/SC-style reservation monitor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ReservationAction {
    None,
    Establish(ReservationId),
    TestAndClear(ReservationId),
    Clear(ReservationId),
    /// Check the named reservation without requiring that the architecture
    /// clear it as part of this event.
    Test(ReservationId),
    Unknown {
        reservation: Option<ReservationId>,
    },
}

/// Whether an event node carries one runtime value required by its memory
/// contract. `Unknown` is an honest import state, not an alias for either
/// `Bound` or `Absent`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryEventBinding {
    Bound,
    Absent,
    #[default]
    Unknown,
}

/// Runtime values which live on an event node rather than in
/// [`MemoryAccessRequest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryEventBindings {
    pub predicate: MemoryEventBinding,
    pub dynamic_transfer_mask: MemoryEventBinding,
    pub false_data_passthrough: MemoryEventBinding,
    pub false_status_passthrough: MemoryEventBinding,
}

impl MemoryEventBindings {
    pub const UNKNOWN: Self = Self {
        predicate: MemoryEventBinding::Unknown,
        dynamic_transfer_mask: MemoryEventBinding::Unknown,
        false_data_passthrough: MemoryEventBinding::Unknown,
        false_status_passthrough: MemoryEventBinding::Unknown,
    };

    pub const ABSENT: Self = Self {
        predicate: MemoryEventBinding::Absent,
        dynamic_transfer_mask: MemoryEventBinding::Absent,
        false_data_passthrough: MemoryEventBinding::Absent,
        false_status_passthrough: MemoryEventBinding::Absent,
    };
}

/// Abstract success result produced by compare-exchange and store-exclusive
/// events when their predicate is false. `Success` and `Failure` are semantic
/// booleans; an architecture-specific integer status encoding belongs in its
/// backend adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FalseStatusValue {
    NotApplicable,
    Success,
    Failure,
    Preserve,
    #[default]
    Unknown,
}

/// Ordering of the memory access performed by a failed compare-exchange.
///
/// `SameAsEvent` is an explicit guest contract; it is never inferred from an
/// absent value. `Explicit` also remains guest ordering and is not normalized to
/// a target compiler's permitted failure orderings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum CompareExchangeFailureOrdering {
    NotApplicable,
    SameAsEvent,
    Explicit(MemoryOrdering),
    #[default]
    Unknown,
}

/// Event-local facts needed in addition to [`MemoryAccessRequest`]. Emitter and
/// neutral-IR atomic/exclusive APIs carry this descriptor through
/// [`MemoryEventContract`]; cache/fetch-visible and opaque-memory event APIs use
/// the same contract as their migration surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryEventDescriptor {
    pub kind: MemoryEventKind,
    pub bindings: MemoryEventBindings,
    pub false_status: FalseStatusValue,
    pub compare_exchange_failure_ordering: CompareExchangeFailureOrdering,
    /// Require write permission before reading and write back the old value
    /// on a failed compare, within the same indivisible event.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "is_false"))]
    pub writeback_on_failure: bool,
}

#[cfg(feature = "serde")]
fn is_false(value: &bool) -> bool {
    !value
}

impl MemoryEventDescriptor {
    /// An imported event whose node-local facts have not yet been inspected.
    pub const fn new(kind: MemoryEventKind) -> Self {
        Self {
            kind,
            bindings: MemoryEventBindings::UNKNOWN,
            false_status: FalseStatusValue::Unknown,
            compare_exchange_failure_ordering: CompareExchangeFailureOrdering::Unknown,
            writeback_on_failure: false,
        }
    }

    pub const fn with_bindings(mut self, bindings: MemoryEventBindings) -> Self {
        self.bindings = bindings;
        self
    }

    pub const fn with_false_status(mut self, false_status: FalseStatusValue) -> Self {
        self.false_status = false_status;
        self
    }

    pub const fn with_compare_exchange_failure_ordering(
        mut self,
        ordering: CompareExchangeFailureOrdering,
    ) -> Self {
        self.compare_exchange_failure_ordering = ordering;
        self
    }

    pub const fn with_writeback_on_failure(mut self, writeback: bool) -> Self {
        self.writeback_on_failure = writeback;
        self
    }
}

/// Runtime values attached to a concrete memory event.  Descriptor metadata
/// states whether each input is bound; this structure carries the corresponding
/// values in the consumer's value domain.
///
/// Keeping these values next to (but outside) [`MemoryAccessRequest`] allows the
/// request itself to remain backend-independent and serializable while ensuring
/// guarded atomics and dynamically masked events do not lose their predicates or
/// masks during replay.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryEventInputs<V> {
    pub predicate: Option<V>,
    pub dynamic_transfer_mask: Option<V>,
    pub false_data_passthrough: Option<V>,
    pub false_status_passthrough: Option<V>,
}

impl<V> MemoryEventInputs<V> {
    pub const fn none() -> Self {
        Self {
            predicate: None,
            dynamic_transfer_mask: None,
            false_data_passthrough: None,
            false_status_passthrough: None,
        }
    }

    pub const fn descriptor_bindings(&self) -> MemoryEventBindings {
        MemoryEventBindings {
            predicate: binding_for_option(&self.predicate),
            dynamic_transfer_mask: binding_for_option(&self.dynamic_transfer_mask),
            false_data_passthrough: binding_for_option(&self.false_data_passthrough),
            false_status_passthrough: binding_for_option(&self.false_status_passthrough),
        }
    }
}

const fn binding_for_option<V>(value: &Option<V>) -> MemoryEventBinding {
    if value.is_some() {
        MemoryEventBinding::Bound
    } else {
        MemoryEventBinding::Absent
    }
}

/// A concrete, validated guest-memory event contract.
///
/// The address and transferred values remain explicit emitter/node operands.
/// This object carries every architecture-level access fact plus the optional
/// runtime bindings required by guards and transfer masks. Construction derives
/// descriptor binding states from `inputs`, preventing a node from claiming a
/// predicate is bound while failing to retain its value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryEventContract<V> {
    request: MemoryAccessRequest,
    descriptor: MemoryEventDescriptor,
    inputs: MemoryEventInputs<V>,
}

impl<V> MemoryEventContract<V> {
    pub fn new(
        request: MemoryAccessRequest,
        mut descriptor: MemoryEventDescriptor,
        inputs: MemoryEventInputs<V>,
    ) -> Result<Self, MemoryValidationError> {
        descriptor.bindings = inputs.descriptor_bindings();
        request.validate_event(descriptor)?;
        Ok(Self {
            request,
            descriptor,
            inputs,
        })
    }

    /// Construct an unconditional event with no runtime mask or passthrough.
    /// Compare-exchange callers must subsequently provide an explicit failure
    /// ordering through `descriptor`; using this helper for compare-exchange is
    /// therefore rejected by validation rather than guessed.
    pub fn unconditional(
        request: MemoryAccessRequest,
        kind: MemoryEventKind,
    ) -> Result<Self, MemoryValidationError> {
        let descriptor = MemoryEventDescriptor::new(kind)
            .with_false_status(FalseStatusValue::NotApplicable)
            .with_compare_exchange_failure_ordering(CompareExchangeFailureOrdering::NotApplicable);
        Self::new(request, descriptor, MemoryEventInputs::none())
    }

    pub const fn request(&self) -> &MemoryAccessRequest {
        &self.request
    }

    pub const fn descriptor(&self) -> MemoryEventDescriptor {
        self.descriptor
    }

    pub const fn inputs(&self) -> &MemoryEventInputs<V> {
        &self.inputs
    }

    pub fn into_parts(
        self,
    ) -> (
        MemoryAccessRequest,
        MemoryEventDescriptor,
        MemoryEventInputs<V>,
    ) {
        (self.request, self.descriptor, self.inputs)
    }

    pub fn map_inputs<U>(self, mut map: impl FnMut(V) -> U) -> MemoryEventContract<U> {
        MemoryEventContract {
            request: self.request,
            descriptor: self.descriptor,
            inputs: MemoryEventInputs {
                predicate: self.inputs.predicate.map(&mut map),
                dynamic_transfer_mask: self.inputs.dynamic_transfer_mask.map(&mut map),
                false_data_passthrough: self.inputs.false_data_passthrough.map(&mut map),
                false_status_passthrough: self.inputs.false_status_passthrough.map(map),
            },
        }
    }

    pub fn try_map_inputs<U, E>(
        self,
        mut map: impl FnMut(V) -> Result<U, E>,
    ) -> Result<MemoryEventContract<U>, E> {
        Ok(MemoryEventContract {
            request: self.request,
            descriptor: self.descriptor,
            inputs: MemoryEventInputs {
                predicate: self.inputs.predicate.map(&mut map).transpose()?,
                dynamic_transfer_mask: self
                    .inputs
                    .dynamic_transfer_mask
                    .map(&mut map)
                    .transpose()?,
                false_data_passthrough: self
                    .inputs
                    .false_data_passthrough
                    .map(&mut map)
                    .transpose()?,
                false_status_passthrough: self
                    .inputs
                    .false_status_passthrough
                    .map(map)
                    .transpose()?,
            },
        })
    }
}

/// Architectural class of a fence/barrier operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FenceKind {
    Memory,
    InstructionSynchronization,
    Speculation,
    Combined,
    Custom(u16),
    #[default]
    Unknown,
}

/// Agents over which a fence's ordering/completion guarantee applies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FenceScope {
    Thread,
    Core,
    Cluster,
    Device,
    System,
    Custom(u16),
    #[default]
    Unknown,
}

/// Shareability/observer domain affected by a fence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FenceDomain {
    AddressSpace,
    NonShareable,
    InnerShareable,
    OuterShareable,
    Device,
    FullSystem,
    Custom(u16),
    #[default]
    Unknown,
}

/// Access classes ordered or completed by a fence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FenceAccess {
    Reads,
    Writes,
    ReadsAndWrites,
    InstructionFetch,
    All,
    Custom(u16),
    #[default]
    Unknown,
}

/// Whether a barrier merely imposes order or also waits for completion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FenceCompletion {
    OrderingOnly,
    CompleteAccesses,
    SynchronizeInstructionStream,
    Custom(u16),
    #[default]
    Unknown,
    /// A64 DSB has a separate maintenance scope and an XS completion policy.
    Aarch64DataSynchronization {
        maintenance: Aarch64DsbMaintenance,
        xs: Aarch64DsbXs,
    },
}

/// Scope for maintenance completion. Ordinary memory accesses use the
/// observer scope and access class of the surrounding fence request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum Aarch64DsbMaintenance {
    None,
    NonShareable,
    InnerShareable,
    OuterShareable,
}

/// How A64 DSB selects which preceding accesses must complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum Aarch64DsbXs {
    /// Ordinary DSB. Effective HCRX_EL2.FnXS can restrict the completion set.
    ByHcrxEl2,
    /// Explicit DSB nXS. This encoding requires FEAT_XS.
    XsZero,
}

/// Guest state needed to resolve the XS policy of a DSB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aarch64DsbState {
    pub xs_implemented: bool,
    /// Architectural exception level, EL0 through EL3.
    pub current_el: u8,
    /// Result of Arm's IsHCRXEL2Enabled() for this execution context.
    pub hcrx_el2_enabled: bool,
    pub hcrx_el2_fnxs: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Aarch64DsbCompletionSet {
    All,
    XsZero,
    Undefined,
}

impl Aarch64DsbXs {
    /// Resolve the completion set independently of the DSB ordering effects.
    pub const fn resolve(self, state: Aarch64DsbState) -> Aarch64DsbCompletionSet {
        use Aarch64DsbCompletionSet::{All, Undefined, XsZero};
        match self {
            Self::XsZero if !state.xs_implemented => Undefined,
            Self::XsZero => XsZero,
            Self::ByHcrxEl2
                if state.xs_implemented
                    && state.current_el <= 1
                    && state.hcrx_el2_enabled
                    && state.hcrx_el2_fnxs =>
            {
                XsZero
            }
            Self::ByHcrxEl2 => All,
        }
    }
}

/// Complete backend-neutral guest fence/barrier contract.  This deliberately
/// does not inherit LLVM's fence vocabulary: ARM DMB/DSB/ISB and x86 load/store
/// fences retain distinctions a target backend may not be able to lower exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FenceRequest {
    pub kind: FenceKind,
    pub ordering: MemoryOrdering,
    pub scope: FenceScope,
    pub domain: FenceDomain,
    pub access: FenceAccess,
    pub completion: FenceCompletion,
}

impl FenceRequest {
    pub const fn new(
        kind: FenceKind,
        ordering: MemoryOrdering,
        scope: FenceScope,
        domain: FenceDomain,
        access: FenceAccess,
        completion: FenceCompletion,
    ) -> Self {
        Self {
            kind,
            ordering,
            scope,
            domain,
            access,
            completion,
        }
    }

    pub const fn unknown() -> Self {
        Self::new(
            FenceKind::Unknown,
            MemoryOrdering::Unknown,
            FenceScope::Unknown,
            FenceDomain::Unknown,
            FenceAccess::Unknown,
            FenceCompletion::Unknown,
        )
    }
}

/// Whether one runtime input must or must not be present. `Unknown` means the
/// request itself does not state enough semantics to decide; consumers must not
/// pick either alternative silently.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryBindingRequirement {
    Required,
    Forbidden,
    Unknown,
}

/// Name of one event-node input, used by binding diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryBindingKind {
    Predicate,
    DynamicTransferMask,
    FalseDataPassthrough,
    FalseStatusPassthrough,
}

/// Runtime inputs required by a validated event contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryEventRequirements {
    pub predicate: MemoryBindingRequirement,
    pub dynamic_transfer_mask: MemoryBindingRequirement,
    pub false_data_passthrough: MemoryBindingRequirement,
    pub false_status_passthrough: MemoryBindingRequirement,
}

/// A semantic fact or backend capability still needed for exact lowering.
/// Every variant denotes incompleteness, never malformed input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryContractCapability {
    AddressSpaceResolution,
    AddressableUnitWidth,
    Endianness,
    TransferMask,
    AlignmentGuarantee,
    AccessClass,
    Volatility,
    AddressDependentVolatilityResolution,
    FaultPolicy,
    Ordering,
    Atomicity,
    AtomicUnit,
    AtomicScope,
    AtomicDomain,
    AtomicInterleaving,
    ReservationAction,
    GuardAddressEvaluation,
    GuardDataEvaluation,
    FalseGuardEffect,
    FalseDataResult,
    FalseStatusResult,
    CompareExchangeFailureOrdering,
    PredicateBinding,
    DynamicTransferMaskBinding,
    FalseDataPassthroughBinding,
    FalseStatusPassthroughBinding,
    OpaqueEventSemantics,
    PrivilegePolicy,
    GuestAtomicityResolution,
}

/// Missing facts after a request has passed structural and kind-specific
/// validation. The set is stable and duplicate-free.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryContractCompleteness {
    missing: Vec<MemoryContractCapability>,
}

impl MemoryContractCompleteness {
    pub const fn complete() -> Self {
        Self {
            missing: Vec::new(),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.missing.is_empty()
    }

    pub fn missing(&self) -> &[MemoryContractCapability] {
        &self.missing
    }

    pub fn contains(&self, capability: MemoryContractCapability) -> bool {
        self.missing.contains(&capability)
    }

    fn require(&mut self, capability: MemoryContractCapability) {
        if !self.missing.contains(&capability) {
            self.missing.push(capability);
        }
    }
}

/// Successful validation output. Required runtime bindings are separate from
/// unresolved semantic facts, allowing an event to be structurally valid before
/// its value graph is attached.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub struct MemoryValidationReport {
    completeness: MemoryContractCompleteness,
    requirements: MemoryEventRequirements,
}

impl MemoryValidationReport {
    pub fn is_complete(&self) -> bool {
        self.completeness.is_complete()
    }

    pub const fn completeness(&self) -> &MemoryContractCompleteness {
        &self.completeness
    }

    pub const fn requirements(&self) -> &MemoryEventRequirements {
        &self.requirements
    }
}

/// A member of one contiguous AArch64 structured-store instruction.
///
/// The request width gives the element width. Indices describe ascending
/// virtual addresses and provide the complete footprint even if this access
/// faults before the following members are issued. They do not specify
/// single-copy atomic granularity or external observation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct StructuredStoreMember {
    pub index: u16,
    pub count: u16,
}

/// Static portion of an AArch64 Advanced SIMD memory access descriptor.
/// The guest resolves address translation, effective permissions and tag
/// checking for each access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Aarch64AsimdAccess {
    /// The decoded form requests tag checking before runtime suppression.
    pub tagchecked: bool,
    /// The access is subject to PAN where the current regime enables it.
    pub pan_applies: bool,
    /// Byte offset from the original base for AddressIncrement of a
    /// structured transfer. The event operand supplies the unchecked sum.
    /// Absent in older serialized requests without increment provenance.
    #[cfg_attr(feature = "serde", serde(default))]
    pub structured_offset_bytes: Option<u8>,
}

/// AdvSIMD destination registers that become UNKNOWN on a synchronous Data
/// Abort or Watchpoint from an element of this structured load (DDI 0487
/// RTNVSL). Each element refers to the same complete list. The address and
/// writeback registers are outside this list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Aarch64StructuredLoadDestinations {
    pub first: RegisterId,
    pub count: u8,
}

impl Aarch64StructuredLoadDestinations {
    /// Full V registers in instruction-list order, wrapping V31 to V0.
    pub fn registers(self) -> impl Iterator<Item = RegisterDesc> {
        let bank_start = self.first.cid & !31;
        (0..self.count).map(move |index| {
            let slot = (self.first.cid % 32 + u32::from(index)) % 32;
            RegisterDesc::physical(bank_start + slot, self.first.arch, 128)
        })
    }

    fn is_valid(self) -> bool {
        (1..=4).contains(&self.count)
            && self.first.offset == 0
            && self.first.role == RegisterRole::Physical
    }
}

/// Complete backend-neutral contract shared by guest-memory event kinds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryAccessRequest {
    pub address_space: AddrSpace,
    pub space_resolution: AddressSpaceResolution,
    pub address_width_bits: u16,
    pub data_width_bits: u16,
    pub addressable_unit: AddressableUnitWidth,
    pub endian: MemoryEndian,
    pub transfer_mask: TransferMask,
    pub alignment: MemoryAlignment,
    pub guard: GuardPolicy,
    pub class: MemoryAccessClass,
    pub volatility: MemoryVolatility,
    pub may_fault: MayFaultPolicy,
    pub ordering: MemoryOrdering,
    pub atomicity: Atomicity,
    pub reservation: ReservationAction,
    #[cfg_attr(feature = "serde", serde(default))]
    pub privilege: MemoryPrivilegePolicy,
    /// The explicit read still occurs, but it does not precede an AArch64
    /// DMB LD or DSB LD for ordering purposes. Any write and implicit tag reads
    /// of the event retain their own ordering rules.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "is_false"))]
    pub aarch64_load_barrier_read_excluded: bool,
    /// Identifies an explicit `LDNP` read. This identifies the affected
    /// instruction, independently of the observer's ordering rules.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "is_false"))]
    pub aarch64_non_temporal_pair_read: bool,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub structured_store_member: Option<StructuredStoreMember>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub aarch64_structured_load_destinations: Option<Aarch64StructuredLoadDestinations>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub aarch64_asimd_access: Option<Aarch64AsimdAccess>,
}

impl MemoryAccessRequest {
    /// Construct a conventional ordinary access.  Fault behavior is left
    /// `Unknown` until the architecture definition states it explicitly.
    pub const fn new(
        address_space: AddrSpace,
        address_width_bits: u16,
        data_width_bits: u16,
        addressable_unit_bits: u16,
        endian: MemoryEndian,
    ) -> Self {
        Self {
            address_space,
            space_resolution: AddressSpaceResolution::Unknown,
            address_width_bits,
            data_width_bits,
            addressable_unit: AddressableUnitWidth::Bits(addressable_unit_bits),
            endian,
            transfer_mask: TransferMask::All,
            alignment: MemoryAlignment::Unknown,
            guard: GuardPolicy::Unconditional,
            class: MemoryAccessClass::NormalData,
            volatility: MemoryVolatility::NonVolatile,
            may_fault: MayFaultPolicy::Unknown,
            ordering: MemoryOrdering::Unordered,
            atomicity: Atomicity::NonAtomic,
            reservation: ReservationAction::None,
            privilege: MemoryPrivilegePolicy::Current,
            aarch64_load_barrier_read_excluded: false,
            aarch64_non_temporal_pair_read: false,
            structured_store_member: None,
            aarch64_structured_load_destinations: None,
            aarch64_asimd_access: None,
        }
    }

    /// Construct an access whose address-space properties were not declared by
    /// the active manifest. No Data-space granularity, name, alias group, byte
    /// order, class, volatility, or ordering is inherited.
    pub const fn unknown_address_space(
        address_space: AddrSpace,
        address_width_bits: u16,
        data_width_bits: u16,
    ) -> Self {
        Self {
            address_space,
            space_resolution: AddressSpaceResolution::Unknown,
            address_width_bits,
            data_width_bits,
            addressable_unit: AddressableUnitWidth::Unknown,
            endian: MemoryEndian::Unknown,
            transfer_mask: TransferMask::All,
            alignment: MemoryAlignment::Unknown,
            guard: GuardPolicy::Unconditional,
            class: MemoryAccessClass::Opaque,
            volatility: MemoryVolatility::Unknown,
            may_fault: MayFaultPolicy::Unknown,
            ordering: MemoryOrdering::Unknown,
            atomicity: Atomicity::NonAtomic,
            reservation: ReservationAction::None,
            privilege: MemoryPrivilegePolicy::Unknown,
            aarch64_load_barrier_read_excluded: false,
            aarch64_non_temporal_pair_read: false,
            structured_store_member: None,
            aarch64_structured_load_destinations: None,
            aarch64_asimd_access: None,
        }
    }

    /// Apply the framework's conventional false-predicate contract for a load:
    /// address/data use is suppressed, no access or memory fault occurs, and the
    /// produced value is zero.
    pub fn conventional_guarded_load(mut self) -> Self {
        self.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::LAZY,
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            false_load: FalseLoadValue::Zero,
        };
        self
    }

    /// Apply the framework's conventional false-predicate contract for a store:
    /// address/data use is suppressed and no access, ordering edge, reservation
    /// change, or memory fault occurs.
    pub fn conventional_guarded_store(mut self) -> Self {
        self.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::LAZY,
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            false_load: FalseLoadValue::NotApplicable,
        };
        self
    }

    /// Validate every invariant that does not require the eventual event kind.
    pub fn validate(&self) -> Result<(), MemoryValidationError> {
        if self.address_width_bits == 0 {
            return Err(MemoryValidationError::ZeroAddressWidth);
        }
        if self.data_width_bits == 0 {
            return Err(MemoryValidationError::ZeroDataWidth);
        }
        if let Some(member) = self.structured_store_member
            && (member.index >= member.count
                || !matches!(self.data_width_bits, 8 | 16 | 32 | 64)
                || u32::from(member.count) * u32::from(self.data_width_bits) > 512
                || self.address_width_bits != 64
                || self.addressable_unit != AddressableUnitWidth::Bits(8))
        {
            return Err(MemoryValidationError::InvalidStructuredStoreMember);
        }
        if let Some(destinations) = self.aarch64_structured_load_destinations
            && (!destinations.is_valid()
                || !matches!(self.data_width_bits, 8 | 16 | 32 | 64)
                || self.address_width_bits != 64
                || self.addressable_unit != AddressableUnitWidth::Bits(8))
        {
            return Err(MemoryValidationError::InvalidStructuredLoadDestinations);
        }
        if let Some(access) = self.aarch64_asimd_access
            && (self.address_width_bits != 64
                || self.addressable_unit != AddressableUnitWidth::Bits(8)
                || !matches!(self.data_width_bits, 8 | 16 | 32 | 64 | 128 | 256)
                || access.structured_offset_bytes.is_some_and(|offset| {
                    offset >= 64 || u16::from(offset) % (self.data_width_bits / 8) != 0
                }))
        {
            return Err(MemoryValidationError::InvalidAarch64AsimdAccess);
        }
        if let AddressSpaceResolution::Resolved { name, .. } = &self.space_resolution {
            if name.is_empty() {
                return Err(MemoryValidationError::ResolvedAddressSpaceNameEmpty);
            }
            if matches!(self.addressable_unit, AddressableUnitWidth::Unknown) {
                return Err(MemoryValidationError::ResolvedAddressSpaceUnitUnknown);
            }
        }
        if let AddressableUnitWidth::Bits(addressable_unit_bits) = self.addressable_unit {
            if addressable_unit_bits == 0 {
                return Err(MemoryValidationError::ZeroAddressableUnitWidth);
            }
            if !self.data_width_bits.is_multiple_of(addressable_unit_bits) {
                return Err(MemoryValidationError::DataWidthNotAddressable {
                    data_width_bits: self.data_width_bits,
                    addressable_unit_bits,
                });
            }
        }

        if let TransferMask::Constant { unit, enabled } = &self.transfer_mask {
            enabled
                .validate()
                .map_err(MemoryValidationError::InvalidTransferMaskPattern)?;
            let expected = transfer_mask_width(self.data_width_bits, *unit)?;
            if enabled.bits() != expected {
                return Err(MemoryValidationError::TransferMaskWidthMismatch {
                    unit: *unit,
                    expected,
                    actual: enabled.bits(),
                });
            }
        } else if let TransferMask::Dynamic { unit } | TransferMask::Unknown { unit } =
            &self.transfer_mask
        {
            transfer_mask_width(self.data_width_bits, *unit)?;
        }

        if let MemoryAlignment::AtLeast { boundary, unit }
        | MemoryAlignment::Required { boundary, unit } = self.alignment
        {
            if boundary == 0 {
                return Err(MemoryValidationError::ZeroAlignment { unit });
            }
            if !boundary.is_power_of_two() {
                return Err(MemoryValidationError::NonPowerOfTwoAlignment { boundary, unit });
            }
        }

        if let GuardPolicy::Conditional {
            false_load: FalseLoadValue::Constant(pattern),
            ..
        } = &self.guard
        {
            pattern
                .validate()
                .map_err(MemoryValidationError::InvalidFalseLoadPattern)?;
            if pattern.bits() != self.data_width_bits {
                return Err(MemoryValidationError::FalseLoadWidthMismatch {
                    expected: self.data_width_bits,
                    actual: pattern.bits(),
                });
            }
        }

        match (&self.atomicity, self.ordering) {
            (Atomicity::NonAtomic, ordering) if ordering.is_atomic_strength() => {
                return Err(MemoryValidationError::AtomicOrderingOnNonAtomicAccess { ordering });
            }
            (Atomicity::Atomic(_), MemoryOrdering::NotApplicable | MemoryOrdering::Unordered) => {
                return Err(MemoryValidationError::MissingAtomicOrdering {
                    ordering: self.ordering,
                });
            }
            (Atomicity::Unknown, ordering) if ordering != MemoryOrdering::Unknown => {
                return Err(MemoryValidationError::OrderingWithUnknownAtomicity { ordering });
            }
            _ => {}
        }

        if let Atomicity::Atomic(atomic) = &self.atomicity {
            validate_atomic(atomic)?;
        }
        if let Atomicity::GuestDefined {
            group: Some(group), ..
        } = self.atomicity
        {
            validate_atomic_group(group)?;
        }

        if matches!(
            self.reservation,
            ReservationAction::Establish(_)
                | ReservationAction::TestAndClear(_)
                | ReservationAction::Test(_)
        ) && matches!(self.atomicity, Atomicity::NonAtomic)
        {
            return Err(MemoryValidationError::ReservationRequiresAtomicAccess);
        }

        Ok(())
    }

    /// Validate this request for a guest event kind and report both unresolved
    /// facts and the runtime inputs an eventual event node must carry.
    ///
    /// This does not pretend that those inputs are already bound. Use
    /// [`Self::validate_event`] once a concrete event node exists.
    pub fn validate_for(
        &self,
        kind: MemoryEventKind,
    ) -> Result<MemoryValidationReport, MemoryValidationError> {
        validate_request_for_event(self, kind, None)
    }

    /// Validate this request together with the node-local inputs and auxiliary
    /// atomic result facts of a concrete event.
    pub fn validate_event(
        &self,
        event: MemoryEventDescriptor,
    ) -> Result<MemoryValidationReport, MemoryValidationError> {
        validate_request_for_event(self, event.kind, Some(event))
    }

    pub fn validated(self) -> Result<Self, MemoryValidationError> {
        self.validate()?;
        Ok(self)
    }
}

fn validate_request_for_event(
    request: &MemoryAccessRequest,
    kind: MemoryEventKind,
    event: Option<MemoryEventDescriptor>,
) -> Result<MemoryValidationReport, MemoryValidationError> {
    request.validate()?;
    if request.aarch64_non_temporal_pair_read && kind != MemoryEventKind::Read {
        return Err(MemoryValidationError::NonTemporalPairRequiresRead);
    }
    if request.structured_store_member.is_some() && kind != MemoryEventKind::Write {
        return Err(MemoryValidationError::InvalidStructuredStoreMember);
    }
    if request.aarch64_structured_load_destinations.is_some() && kind != MemoryEventKind::Read {
        return Err(MemoryValidationError::InvalidStructuredLoadDestinations);
    }
    if request.aarch64_asimd_access.is_some()
        && !matches!(
            kind,
            MemoryEventKind::Read | MemoryEventKind::Write | MemoryEventKind::WriteProbe
        )
    {
        return Err(MemoryValidationError::InvalidAarch64AsimdAccess);
    }

    let mut completeness = MemoryContractCompleteness::complete();
    collect_unresolved_request_facts(request, kind, &mut completeness);

    match kind {
        MemoryEventKind::CacheOrPrefetchVisible => match request.class {
            MemoryAccessClass::CacheMaintenance | MemoryAccessClass::Prefetch => {}
            MemoryAccessClass::Opaque => {
                completeness.require(MemoryContractCapability::AccessClass);
            }
            class => {
                return Err(MemoryValidationError::MemoryEventClassMismatch { kind, class });
            }
        },
        MemoryEventKind::Opaque => {
            completeness.require(MemoryContractCapability::OpaqueEventSemantics);
        }
        _ if matches!(
            request.class,
            MemoryAccessClass::CacheMaintenance | MemoryAccessClass::Prefetch
        ) =>
        {
            return Err(MemoryValidationError::MemoryEventClassMismatch {
                kind,
                class: request.class,
            });
        }
        _ => {}
    }

    if kind.requires_atomicity() && matches!(request.atomicity, Atomicity::NonAtomic) {
        return Err(MemoryValidationError::MemoryEventRequiresAtomicity { kind });
    }
    if matches!(kind, MemoryEventKind::CacheOrPrefetchVisible)
        && matches!(
            request.atomicity,
            Atomicity::Atomic(_) | Atomicity::GuestDefined { .. }
        )
    {
        return Err(MemoryValidationError::MemoryEventForbidsAtomicity { kind });
    }
    if !matches!(
        kind,
        MemoryEventKind::CacheOrPrefetchVisible | MemoryEventKind::Opaque
    ) && matches!(request.ordering, MemoryOrdering::NotApplicable)
    {
        return Err(MemoryValidationError::MemoryEventOrderingNotApplicable { kind });
    }

    validate_reservation_for_kind(request.reservation, kind)?;

    let conditional = matches!(request.guard, GuardPolicy::Conditional { .. });
    let predicate = if conditional {
        MemoryBindingRequirement::Required
    } else {
        MemoryBindingRequirement::Forbidden
    };
    let dynamic_transfer_mask = match request.transfer_mask {
        TransferMask::Dynamic { .. } => MemoryBindingRequirement::Required,
        TransferMask::Unknown { .. } => MemoryBindingRequirement::Unknown,
        TransferMask::All | TransferMask::Constant { .. } => MemoryBindingRequirement::Forbidden,
    };

    let mut false_data_passthrough = MemoryBindingRequirement::Forbidden;
    if let GuardPolicy::Conditional {
        evaluation,
        false_effect,
        false_load,
    } = &request.guard
    {
        if !kind.has_data_input()
            && !matches!(kind, MemoryEventKind::Opaque)
            && matches!(evaluation.data, EvaluationStrictness::EvaluatedWhenFalse)
        {
            return Err(MemoryValidationError::DataEvaluationWithoutInput { kind });
        }
        if matches!(false_effect, FalseGuardEffect::SuppressTransferOnly)
            && matches!(
                evaluation.address,
                EvaluationStrictness::SuppressedWhenFalse
            )
        {
            return Err(MemoryValidationError::SuppressTransferOnlyWithSuppressedAddress);
        }

        false_data_passthrough = match false_load {
            FalseLoadValue::Preserve => MemoryBindingRequirement::Required,
            FalseLoadValue::Unknown => MemoryBindingRequirement::Unknown,
            _ => MemoryBindingRequirement::Forbidden,
        };

        if !matches!(kind, MemoryEventKind::Opaque) {
            if kind.has_primary_data_result() {
                if matches!(false_load, FalseLoadValue::NotApplicable) {
                    return Err(MemoryValidationError::FalseDataResultNotApplicable { kind });
                }
            } else if !matches!(
                false_load,
                FalseLoadValue::NotApplicable | FalseLoadValue::Unknown
            ) {
                return Err(MemoryValidationError::FalseDataResultUnexpected { kind });
            }
        }
    }

    let false_status_passthrough = validate_false_status(
        kind,
        conditional,
        event.map(|descriptor| descriptor.false_status),
        &mut completeness,
    )?;
    validate_compare_exchange_failure_ordering(
        kind,
        event.map(|descriptor| descriptor.compare_exchange_failure_ordering),
        &mut completeness,
    )?;

    let requirements = MemoryEventRequirements {
        predicate,
        dynamic_transfer_mask,
        false_data_passthrough,
        false_status_passthrough,
    };
    let mut report = MemoryValidationReport {
        completeness,
        requirements,
    };

    if let Some(event) = event {
        if event.writeback_on_failure && kind != MemoryEventKind::CompareExchange {
            return Err(MemoryValidationError::CompareExchangeFailureWritebackUnexpected { kind });
        }
        validate_event_bindings(&mut report, event.bindings)?;
    }

    Ok(report)
}

fn collect_unresolved_request_facts(
    request: &MemoryAccessRequest,
    kind: MemoryEventKind,
    completeness: &mut MemoryContractCompleteness,
) {
    if matches!(request.space_resolution, AddressSpaceResolution::Unknown) {
        completeness.require(MemoryContractCapability::AddressSpaceResolution);
    }
    if matches!(request.addressable_unit, AddressableUnitWidth::Unknown) {
        completeness.require(MemoryContractCapability::AddressableUnitWidth);
    }
    if matches!(request.endian, MemoryEndian::Unknown) {
        completeness.require(MemoryContractCapability::Endianness);
    }
    if matches!(request.transfer_mask, TransferMask::Unknown { .. }) {
        completeness.require(MemoryContractCapability::TransferMask);
    }
    if matches!(request.alignment, MemoryAlignment::Unknown) {
        completeness.require(MemoryContractCapability::AlignmentGuarantee);
    }
    if matches!(request.class, MemoryAccessClass::Opaque) {
        completeness.require(MemoryContractCapability::AccessClass);
    }
    if request.privilege == MemoryPrivilegePolicy::Unknown {
        completeness.require(MemoryContractCapability::PrivilegePolicy);
    }
    match request.volatility {
        MemoryVolatility::Unknown => {
            completeness.require(MemoryContractCapability::Volatility);
        }
        MemoryVolatility::AddressDependent => {
            completeness.require(MemoryContractCapability::AddressDependentVolatilityResolution);
        }
        MemoryVolatility::NonVolatile | MemoryVolatility::Volatile => {}
    }
    if matches!(request.may_fault, MayFaultPolicy::Unknown) {
        completeness.require(MemoryContractCapability::FaultPolicy);
    }
    if matches!(request.ordering, MemoryOrdering::Unknown) {
        completeness.require(MemoryContractCapability::Ordering);
    }
    match &request.atomicity {
        Atomicity::Unknown => completeness.require(MemoryContractCapability::Atomicity),
        Atomicity::Atomic(atomic) => {
            if matches!(atomic.unit, AtomicUnit::Unknown) {
                completeness.require(MemoryContractCapability::AtomicUnit);
            }
            if matches!(atomic.scope, AtomicScope::Unknown) {
                completeness.require(MemoryContractCapability::AtomicScope);
            }
            if matches!(atomic.domain, AtomicDomain::Unknown) {
                completeness.require(MemoryContractCapability::AtomicDomain);
            }
            if matches!(atomic.interleaving, AtomicInterleaving::Unknown) {
                completeness.require(MemoryContractCapability::AtomicInterleaving);
            }
        }
        Atomicity::NonAtomic => {}
        Atomicity::GuestDefined { .. } => {
            completeness.require(MemoryContractCapability::GuestAtomicityResolution);
        }
    }
    if matches!(request.reservation, ReservationAction::Unknown { .. }) {
        completeness.require(MemoryContractCapability::ReservationAction);
    }
    if let GuardPolicy::Conditional {
        evaluation,
        false_effect,
        false_load,
    } = &request.guard
    {
        if matches!(evaluation.address, EvaluationStrictness::Unknown) {
            completeness.require(MemoryContractCapability::GuardAddressEvaluation);
        }
        if matches!(evaluation.data, EvaluationStrictness::Unknown) {
            completeness.require(MemoryContractCapability::GuardDataEvaluation);
        }
        if matches!(false_effect, FalseGuardEffect::Unknown) {
            completeness.require(MemoryContractCapability::FalseGuardEffect);
        }
        if matches!(false_load, FalseLoadValue::Unknown) {
            completeness.require(MemoryContractCapability::FalseDataResult);
        }
    }
    if matches!(kind, MemoryEventKind::Opaque) {
        completeness.require(MemoryContractCapability::OpaqueEventSemantics);
    }
}

fn validate_reservation_for_kind(
    reservation: ReservationAction,
    kind: MemoryEventKind,
) -> Result<(), MemoryValidationError> {
    let compatible = match kind {
        MemoryEventKind::LoadExclusive => matches!(
            reservation,
            ReservationAction::Establish(_) | ReservationAction::Unknown { .. }
        ),
        MemoryEventKind::StoreExclusive => matches!(
            reservation,
            ReservationAction::TestAndClear(_) | ReservationAction::Unknown { .. }
        ),
        MemoryEventKind::Opaque => true,
        _ => matches!(
            reservation,
            ReservationAction::None
                | ReservationAction::Clear(_)
                | ReservationAction::Unknown { .. }
        ),
    };
    if compatible {
        Ok(())
    } else {
        Err(MemoryValidationError::ReservationActionIncompatible { kind, reservation })
    }
}

fn validate_false_status(
    kind: MemoryEventKind,
    conditional: bool,
    false_status: Option<FalseStatusValue>,
    completeness: &mut MemoryContractCompleteness,
) -> Result<MemoryBindingRequirement, MemoryValidationError> {
    if matches!(kind, MemoryEventKind::Opaque) {
        return Ok(match false_status {
            Some(FalseStatusValue::Preserve) => MemoryBindingRequirement::Required,
            Some(FalseStatusValue::Unknown) | None if conditional => {
                completeness.require(MemoryContractCapability::FalseStatusResult);
                MemoryBindingRequirement::Unknown
            }
            _ => MemoryBindingRequirement::Forbidden,
        });
    }

    if conditional && kind.has_status_result() {
        return Ok(match false_status {
            Some(FalseStatusValue::Success | FalseStatusValue::Failure) => {
                MemoryBindingRequirement::Forbidden
            }
            Some(FalseStatusValue::Preserve) => MemoryBindingRequirement::Required,
            Some(FalseStatusValue::NotApplicable) => {
                return Err(MemoryValidationError::FalseStatusResultNotApplicable { kind });
            }
            Some(FalseStatusValue::Unknown) | None => {
                completeness.require(MemoryContractCapability::FalseStatusResult);
                MemoryBindingRequirement::Unknown
            }
        });
    }

    match false_status {
        Some(
            FalseStatusValue::Success | FalseStatusValue::Failure | FalseStatusValue::Preserve,
        ) => Err(MemoryValidationError::FalseStatusResultUnexpected { kind }),
        Some(FalseStatusValue::Unknown) => {
            completeness.require(MemoryContractCapability::FalseStatusResult);
            Ok(MemoryBindingRequirement::Forbidden)
        }
        Some(FalseStatusValue::NotApplicable) | None => Ok(MemoryBindingRequirement::Forbidden),
    }
}

fn validate_compare_exchange_failure_ordering(
    kind: MemoryEventKind,
    failure: Option<CompareExchangeFailureOrdering>,
    completeness: &mut MemoryContractCompleteness,
) -> Result<(), MemoryValidationError> {
    if matches!(kind, MemoryEventKind::Opaque) {
        if matches!(
            failure,
            None | Some(CompareExchangeFailureOrdering::Unknown)
        ) {
            completeness.require(MemoryContractCapability::CompareExchangeFailureOrdering);
        }
        return Ok(());
    }

    if matches!(kind, MemoryEventKind::CompareExchange) {
        return match failure {
            Some(CompareExchangeFailureOrdering::SameAsEvent) => Ok(()),
            Some(CompareExchangeFailureOrdering::Explicit(ordering))
                if ordering.is_atomic_strength() =>
            {
                Ok(())
            }
            Some(CompareExchangeFailureOrdering::Explicit(MemoryOrdering::Unknown))
            | Some(CompareExchangeFailureOrdering::Unknown)
            | None => {
                completeness.require(MemoryContractCapability::CompareExchangeFailureOrdering);
                Ok(())
            }
            Some(CompareExchangeFailureOrdering::NotApplicable) => {
                Err(MemoryValidationError::CompareExchangeFailureOrderingNotApplicable)
            }
            Some(CompareExchangeFailureOrdering::Explicit(ordering)) => {
                Err(MemoryValidationError::InvalidCompareExchangeFailureOrdering { ordering })
            }
        };
    }

    match failure {
        Some(CompareExchangeFailureOrdering::SameAsEvent)
        | Some(CompareExchangeFailureOrdering::Explicit(_)) => {
            Err(MemoryValidationError::CompareExchangeFailureOrderingUnexpected { kind })
        }
        Some(CompareExchangeFailureOrdering::Unknown) => {
            completeness.require(MemoryContractCapability::CompareExchangeFailureOrdering);
            Ok(())
        }
        Some(CompareExchangeFailureOrdering::NotApplicable) | None => Ok(()),
    }
}

fn validate_event_bindings(
    report: &mut MemoryValidationReport,
    bindings: MemoryEventBindings,
) -> Result<(), MemoryValidationError> {
    validate_event_binding(
        report.requirements.predicate,
        bindings.predicate,
        MemoryBindingKind::Predicate,
        MemoryContractCapability::PredicateBinding,
        &mut report.completeness,
    )?;
    validate_event_binding(
        report.requirements.dynamic_transfer_mask,
        bindings.dynamic_transfer_mask,
        MemoryBindingKind::DynamicTransferMask,
        MemoryContractCapability::DynamicTransferMaskBinding,
        &mut report.completeness,
    )?;
    validate_event_binding(
        report.requirements.false_data_passthrough,
        bindings.false_data_passthrough,
        MemoryBindingKind::FalseDataPassthrough,
        MemoryContractCapability::FalseDataPassthroughBinding,
        &mut report.completeness,
    )?;
    validate_event_binding(
        report.requirements.false_status_passthrough,
        bindings.false_status_passthrough,
        MemoryBindingKind::FalseStatusPassthrough,
        MemoryContractCapability::FalseStatusPassthroughBinding,
        &mut report.completeness,
    )
}

fn validate_event_binding(
    requirement: MemoryBindingRequirement,
    binding: MemoryEventBinding,
    kind: MemoryBindingKind,
    capability: MemoryContractCapability,
    completeness: &mut MemoryContractCompleteness,
) -> Result<(), MemoryValidationError> {
    match (requirement, binding) {
        (MemoryBindingRequirement::Required, MemoryEventBinding::Absent) => {
            Err(MemoryValidationError::RequiredEventBindingMissing { binding: kind })
        }
        (MemoryBindingRequirement::Forbidden, MemoryEventBinding::Bound) => {
            Err(MemoryValidationError::ForbiddenEventBindingPresent { binding: kind })
        }
        (
            MemoryBindingRequirement::Required | MemoryBindingRequirement::Forbidden,
            MemoryEventBinding::Unknown,
        )
        | (MemoryBindingRequirement::Unknown, _) => {
            completeness.require(capability);
            Ok(())
        }
        _ => Ok(()),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum MemoryValidationError {
    NonTemporalPairRequiresRead,
    InvalidStructuredStoreMember,
    InvalidStructuredLoadDestinations,
    InvalidAarch64AsimdAccess,
    ZeroAddressWidth,
    ZeroDataWidth,
    ResolvedAddressSpaceNameEmpty,
    ResolvedAddressSpaceUnitUnknown,
    ZeroAddressableUnitWidth,
    DataWidthNotAddressable {
        data_width_bits: u16,
        addressable_unit_bits: u16,
    },
    MaskUnitDoesNotDivideDataWidth {
        unit: TransferMaskUnit,
        data_width_bits: u16,
    },
    InvalidTransferMaskPattern(MemoryBitPatternError),
    TransferMaskWidthMismatch {
        unit: TransferMaskUnit,
        expected: u16,
        actual: u16,
    },
    ZeroAlignment {
        unit: AlignmentUnit,
    },
    NonPowerOfTwoAlignment {
        boundary: u32,
        unit: AlignmentUnit,
    },
    InvalidFalseLoadPattern(MemoryBitPatternError),
    FalseLoadWidthMismatch {
        expected: u16,
        actual: u16,
    },
    AtomicOrderingOnNonAtomicAccess {
        ordering: MemoryOrdering,
    },
    MissingAtomicOrdering {
        ordering: MemoryOrdering,
    },
    OrderingWithUnknownAtomicity {
        ordering: MemoryOrdering,
    },
    ZeroAtomicUnit,
    AtomicGroupMemberCountZero {
        group: AtomicGroupId,
    },
    AtomicGroupMemberOutOfRange {
        group: AtomicGroupId,
        member_index: u16,
        member_count: u16,
    },
    GroupInterleavingWithoutGroup {
        interleaving: AtomicInterleaving,
    },
    GroupMembershipWithoutGroupInterleaving {
        group: AtomicGroupId,
    },
    ReservationRequiresAtomicAccess,
    MemoryEventClassMismatch {
        kind: MemoryEventKind,
        class: MemoryAccessClass,
    },
    MemoryEventRequiresAtomicity {
        kind: MemoryEventKind,
    },
    MemoryEventForbidsAtomicity {
        kind: MemoryEventKind,
    },
    MemoryEventOrderingNotApplicable {
        kind: MemoryEventKind,
    },
    ReservationActionIncompatible {
        kind: MemoryEventKind,
        reservation: ReservationAction,
    },
    DataEvaluationWithoutInput {
        kind: MemoryEventKind,
    },
    SuppressTransferOnlyWithSuppressedAddress,
    FalseDataResultNotApplicable {
        kind: MemoryEventKind,
    },
    FalseDataResultUnexpected {
        kind: MemoryEventKind,
    },
    FalseStatusResultNotApplicable {
        kind: MemoryEventKind,
    },
    FalseStatusResultUnexpected {
        kind: MemoryEventKind,
    },
    CompareExchangeFailureOrderingNotApplicable,
    CompareExchangeFailureOrderingUnexpected {
        kind: MemoryEventKind,
    },
    CompareExchangeFailureWritebackUnexpected {
        kind: MemoryEventKind,
    },
    InvalidCompareExchangeFailureOrdering {
        ordering: MemoryOrdering,
    },
    RequiredEventBindingMissing {
        binding: MemoryBindingKind,
    },
    ForbiddenEventBindingPresent {
        binding: MemoryBindingKind,
    },
}

impl fmt::Display for MemoryValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroAddressWidth => f.write_str("memory address width must be non-zero"),
            Self::ZeroDataWidth => f.write_str("memory data width must be non-zero"),
            Self::NonTemporalPairRequiresRead => {
                f.write_str("the AArch64 non-temporal pair read annotation requires a read event")
            }
            Self::InvalidStructuredStoreMember => {
                f.write_str("invalid AArch64 structured store footprint")
            }
            Self::InvalidStructuredLoadDestinations => {
                f.write_str("invalid AArch64 structured load destinations")
            }
            Self::InvalidAarch64AsimdAccess => f.write_str("invalid AArch64 Advanced SIMD access"),
            Self::ResolvedAddressSpaceNameEmpty => {
                f.write_str("resolved address-space name must be non-empty")
            }
            Self::ResolvedAddressSpaceUnitUnknown => {
                f.write_str("resolved address space must have a known addressable-unit width")
            }
            Self::ZeroAddressableUnitWidth => {
                f.write_str("addressable-unit width must be non-zero")
            }
            Self::DataWidthNotAddressable {
                data_width_bits,
                addressable_unit_bits,
            } => write!(
                f,
                "{data_width_bits}-bit transfer is not a whole number of {addressable_unit_bits}-bit addressable units"
            ),
            Self::MaskUnitDoesNotDivideDataWidth {
                unit,
                data_width_bits,
            } => write!(
                f,
                "{unit:?} transfer-mask units do not divide a {data_width_bits}-bit access"
            ),
            Self::InvalidTransferMaskPattern(error) => {
                write!(f, "invalid constant transfer mask: {error}")
            }
            Self::TransferMaskWidthMismatch {
                unit,
                expected,
                actual,
            } => write!(
                f,
                "{unit:?} transfer mask needs {expected} selection bits, found {actual}"
            ),
            Self::ZeroAlignment { unit } => {
                write!(f, "alignment in {unit:?} units must be non-zero")
            }
            Self::NonPowerOfTwoAlignment { boundary, unit } => write!(
                f,
                "alignment boundary {boundary} in {unit:?} units is not a power of two"
            ),
            Self::InvalidFalseLoadPattern(error) => {
                write!(f, "invalid false-load constant: {error}")
            }
            Self::FalseLoadWidthMismatch { expected, actual } => write!(
                f,
                "false-load constant must be {expected} bits, found {actual}"
            ),
            Self::AtomicOrderingOnNonAtomicAccess { ordering } => write!(
                f,
                "atomic ordering {ordering:?} is attached to a non-atomic access"
            ),
            Self::MissingAtomicOrdering { ordering } => write!(
                f,
                "atomic access cannot use {ordering:?}; use an atomic strength or Unknown"
            ),
            Self::OrderingWithUnknownAtomicity { ordering } => write!(
                f,
                "access with unknown atomicity must also have unknown ordering, found {ordering:?}"
            ),
            Self::ZeroAtomicUnit => f.write_str("atomic unit must be non-zero"),
            Self::AtomicGroupMemberCountZero { group } => {
                write!(f, "atomic group {} has zero members", group.0)
            }
            Self::AtomicGroupMemberOutOfRange {
                group,
                member_index,
                member_count,
            } => write!(
                f,
                "atomic group {} member {member_index} is outside member count {member_count}",
                group.0
            ),
            Self::GroupInterleavingWithoutGroup { interleaving } => write!(
                f,
                "group interleaving policy {interleaving:?} requires group membership"
            ),
            Self::GroupMembershipWithoutGroupInterleaving { group } => write!(
                f,
                "atomic group {} must state whether members may interleave",
                group.0
            ),
            Self::ReservationRequiresAtomicAccess => {
                f.write_str("reservation actions require explicit atomic access metadata")
            }
            Self::MemoryEventClassMismatch { kind, class } => write!(
                f,
                "memory event kind {kind:?} is incompatible with access class {class:?}"
            ),
            Self::MemoryEventRequiresAtomicity { kind } => {
                write!(f, "memory event kind {kind:?} requires atomicity metadata")
            }
            Self::MemoryEventForbidsAtomicity { kind } => {
                write!(f, "memory event kind {kind:?} cannot be an atomic data event")
            }
            Self::MemoryEventOrderingNotApplicable { kind } => write!(
                f,
                "memory event kind {kind:?} cannot use NotApplicable ordering"
            ),
            Self::ReservationActionIncompatible { kind, reservation } => write!(
                f,
                "reservation action {reservation:?} is incompatible with memory event kind {kind:?}"
            ),
            Self::DataEvaluationWithoutInput { kind } => write!(
                f,
                "conditional memory event kind {kind:?} has no input datum to evaluate"
            ),
            Self::SuppressTransferOnlyWithSuppressedAddress => f.write_str(
                "SuppressTransferOnly cannot be exact when false-path address evaluation is suppressed",
            ),
            Self::FalseDataResultNotApplicable { kind } => write!(
                f,
                "conditional memory event kind {kind:?} produces data and needs a false data result"
            ),
            Self::FalseDataResultUnexpected { kind } => write!(
                f,
                "conditional memory event kind {kind:?} has no primary data result"
            ),
            Self::FalseStatusResultNotApplicable { kind } => write!(
                f,
                "conditional memory event kind {kind:?} produces status and needs a false status result"
            ),
            Self::FalseStatusResultUnexpected { kind } => write!(
                f,
                "memory event kind {kind:?} has no applicable false status result"
            ),
            Self::CompareExchangeFailureOrderingNotApplicable => f.write_str(
                "compare-exchange needs explicit failure ordering or SameAsEvent",
            ),
            Self::CompareExchangeFailureOrderingUnexpected { kind } => write!(
                f,
                "memory event kind {kind:?} has no compare-exchange failure path"
            ),
            Self::CompareExchangeFailureWritebackUnexpected { kind } => write!(
                f,
                "memory event kind {kind:?} cannot write back a failed compare-exchange"
            ),
            Self::InvalidCompareExchangeFailureOrdering { ordering } => write!(
                f,
                "compare-exchange failure ordering {ordering:?} is not an atomic ordering"
            ),
            Self::RequiredEventBindingMissing { binding } => {
                write!(f, "required memory event binding {binding:?} is absent")
            }
            Self::ForbiddenEventBindingPresent { binding } => {
                write!(f, "forbidden memory event binding {binding:?} is present")
            }
        }
    }
}

impl std::error::Error for MemoryValidationError {}

fn validate_atomic(atomic: &AtomicAccess) -> Result<(), MemoryValidationError> {
    if matches!(
        atomic.unit,
        AtomicUnit::Bits(0) | AtomicUnit::AddressableUnits(0)
    ) {
        return Err(MemoryValidationError::ZeroAtomicUnit);
    }

    match (atomic.group, atomic.interleaving) {
        (
            None,
            interleaving @ (AtomicInterleaving::GroupIndivisible
            | AtomicInterleaving::MembersMayInterleave),
        ) => {
            return Err(MemoryValidationError::GroupInterleavingWithoutGroup { interleaving });
        }
        (Some(group), AtomicInterleaving::EventIndivisible) => {
            return Err(
                MemoryValidationError::GroupMembershipWithoutGroupInterleaving {
                    group: group.group,
                },
            );
        }
        _ => {}
    }

    if let Some(group) = atomic.group {
        validate_atomic_group(group)?;
    }
    Ok(())
}

fn validate_atomic_group(group: AtomicGroupMembership) -> Result<(), MemoryValidationError> {
    if group.member_count == 0 {
        return Err(MemoryValidationError::AtomicGroupMemberCountZero { group: group.group });
    }
    if group.member_index >= group.member_count {
        return Err(MemoryValidationError::AtomicGroupMemberOutOfRange {
            group: group.group,
            member_index: group.member_index,
            member_count: group.member_count,
        });
    }
    Ok(())
}

fn transfer_mask_width(
    data_width_bits: u16,
    unit: TransferMaskUnit,
) -> Result<u16, MemoryValidationError> {
    match unit {
        TransferMaskUnit::Bit => Ok(data_width_bits),
        TransferMaskUnit::Byte if data_width_bits.is_multiple_of(8) => Ok(data_width_bits / 8),
        TransferMaskUnit::Byte => Err(MemoryValidationError::MaskUnitDoesNotDivideDataWidth {
            unit,
            data_width_bits,
        }),
    }
}

const fn limb_count(bits: u16) -> usize {
    bits.div_ceil(64) as usize
}

const fn low_mask(bits: u16) -> u64 {
    if bits == 0 || bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_atomicity_requires_resolution_and_valid_group_membership() {
        let policy = GuestAtomicityPolicy::new(crate::Architecture::ARM64, 19);
        let mut request = exact_ordinary(64);
        for ordering in [
            MemoryOrdering::Unordered,
            MemoryOrdering::AcquirePerLocation,
            MemoryOrdering::Release,
        ] {
            for group in [
                None,
                Some(AtomicGroupMembership {
                    group: AtomicGroupId(7),
                    member_index: 1,
                    member_count: 2,
                }),
            ] {
                request.ordering = ordering;
                request.atomicity = Atomicity::GuestDefined { policy, group };
                for kind in [MemoryEventKind::Read, MemoryEventKind::Write] {
                    let report = request.validate_for(kind).unwrap();
                    assert_eq!(
                        report.completeness.missing(),
                        &[MemoryContractCapability::GuestAtomicityResolution]
                    );
                }
            }
        }
        request.atomicity = Atomicity::GuestDefined {
            policy,
            group: Some(AtomicGroupMembership {
                group: AtomicGroupId(7),
                member_index: 0,
                member_count: 0,
            }),
        };
        assert_eq!(
            request.validate(),
            Err(MemoryValidationError::AtomicGroupMemberCountZero {
                group: AtomicGroupId(7)
            })
        );
        request.atomicity = Atomicity::GuestDefined {
            policy,
            group: Some(AtomicGroupMembership {
                group: AtomicGroupId(7),
                member_index: 2,
                member_count: 2,
            }),
        };
        assert_eq!(
            request.validate(),
            Err(MemoryValidationError::AtomicGroupMemberOutOfRange {
                group: AtomicGroupId(7),
                member_index: 2,
                member_count: 2
            })
        );
        request.atomicity = Atomicity::GuestDefined {
            policy,
            group: None,
        };
        request.class = MemoryAccessClass::Prefetch;
        request.ordering = MemoryOrdering::NotApplicable;
        assert_eq!(
            request.validate_for(MemoryEventKind::CacheOrPrefetchVisible),
            Err(MemoryValidationError::MemoryEventForbidsAtomicity {
                kind: MemoryEventKind::CacheOrPrefetchVisible
            })
        );
    }

    fn ordinary(bits: u16) -> MemoryAccessRequest {
        MemoryAccessRequest::new(AddrSpace::Data, 64, bits, 8, MemoryEndian::Little)
    }

    fn exact_ordinary(bits: u16) -> MemoryAccessRequest {
        let mut request = ordinary(bits);
        request.space_resolution = AddressSpaceResolution::Resolved {
            name: "data".into(),
            alias_group: AddressSpaceAliasGroup(0),
        };
        request.alignment = MemoryAlignment::Unaligned;
        request.may_fault = MayFaultPolicy::MayFault;
        request
    }

    #[test]
    fn unknown_privilege_is_incomplete_but_unprivileged_is_a_distinct_contract() {
        let mut request = exact_ordinary(32);
        assert!(request
            .validate_for(MemoryEventKind::Read)
            .unwrap()
            .completeness
            .is_complete());
        request.privilege = MemoryPrivilegePolicy::Unprivileged;
        assert!(request
            .validate_for(MemoryEventKind::Read)
            .unwrap()
            .completeness
            .is_complete());
        request.privilege = MemoryPrivilegePolicy::Unknown;
        assert!(request
            .validate_for(MemoryEventKind::Read)
            .unwrap()
            .completeness
            .contains(MemoryContractCapability::PrivilegePolicy));
        assert_eq!(
            MemoryAccessRequest::unknown_address_space(AddrSpace::Vendor(19), 64, 32).privilege,
            MemoryPrivilegePolicy::Unknown
        );
    }

    fn request_for_kind(kind: MemoryEventKind) -> MemoryAccessRequest {
        let mut request = exact_ordinary(64);
        match kind {
            MemoryEventKind::Read | MemoryEventKind::Write | MemoryEventKind::WriteProbe => {}
            MemoryEventKind::ReadModifyWrite | MemoryEventKind::CompareExchange => {
                request.atomicity = Atomicity::Atomic(AtomicAccess::single(
                    AtomicUnit::Access,
                    AtomicScope::System,
                    AtomicDomain::FullSystem,
                ));
                request.ordering = MemoryOrdering::SequentiallyConsistent;
            }
            MemoryEventKind::LoadExclusive => {
                request.atomicity = Atomicity::Atomic(AtomicAccess::single(
                    AtomicUnit::Access,
                    AtomicScope::System,
                    AtomicDomain::FullSystem,
                ));
                request.ordering = MemoryOrdering::Acquire;
                request.reservation = ReservationAction::Establish(ReservationId(1));
            }
            MemoryEventKind::StoreExclusive => {
                request.atomicity = Atomicity::Atomic(AtomicAccess::single(
                    AtomicUnit::Access,
                    AtomicScope::System,
                    AtomicDomain::FullSystem,
                ));
                request.ordering = MemoryOrdering::Release;
                request.reservation = ReservationAction::TestAndClear(ReservationId(1));
            }
            MemoryEventKind::CacheOrPrefetchVisible => {
                request.class = MemoryAccessClass::Prefetch;
                request.ordering = MemoryOrdering::NotApplicable;
            }
            MemoryEventKind::Opaque => {
                request.class = MemoryAccessClass::Opaque;
            }
        }
        request
    }

    fn exact_event(kind: MemoryEventKind) -> MemoryEventDescriptor {
        MemoryEventDescriptor::new(kind)
            .with_bindings(MemoryEventBindings::ABSENT)
            .with_false_status(FalseStatusValue::NotApplicable)
            .with_compare_exchange_failure_ordering(
                if matches!(kind, MemoryEventKind::CompareExchange) {
                    CompareExchangeFailureOrdering::SameAsEvent
                } else {
                    CompareExchangeFailureOrdering::NotApplicable
                },
            )
    }

    fn data_space() -> AddressSpaceDesc {
        AddressSpaceDesc::mode_derived(
            AddrSpace::Data,
            "data",
            AddressSpaceAliasGroup(0),
            8,
            MemoryAccessClass::NormalData,
        )
    }

    #[test]
    fn address_space_set_validation_rejects_ambiguous_or_missing_defaults() {
        let code = AddressSpaceDesc::mode_derived(
            AddrSpace::Code,
            "code",
            AddressSpaceAliasGroup(0),
            8,
            MemoryAccessClass::InstructionFetch,
        );
        assert_eq!(validate_address_space_set(&[data_space(), code]), Ok(()));

        let duplicate_identity = AddressSpaceDesc::fixed(
            AddrSpace::Data,
            "other-data",
            AddressSpaceAliasGroup(1),
            8,
            Endian::Little,
            MemoryAccessClass::NormalData,
        );
        assert!(matches!(
            validate_address_space_set(&[data_space(), duplicate_identity]),
            Err(AddressSpaceManifestError::DuplicateIdentity {
                space: AddrSpace::Data
            })
        ));

        let duplicate_name = AddressSpaceDesc::fixed(
            AddrSpace::Code,
            "data",
            AddressSpaceAliasGroup(0),
            8,
            Endian::Little,
            MemoryAccessClass::InstructionFetch,
        );
        assert!(matches!(
            validate_address_space_set(&[data_space(), duplicate_name]),
            Err(AddressSpaceManifestError::DuplicateName { name: "data" })
        ));

        assert_eq!(
            validate_address_space_set(&[code]),
            Err(AddressSpaceManifestError::MissingDataSpace)
        );

        let unknown_data = AddressSpaceDesc::new(
            AddrSpace::Data,
            "data",
            AddressSpaceAliasGroup(0),
            8,
            AddressSpaceEndianPolicy::Unknown,
            MemoryAccessClass::NormalData,
        );
        assert_eq!(
            validate_address_space_set(&[unknown_data]),
            Err(AddressSpaceManifestError::DataSpaceEndianUnknown)
        );

        let zero_unit = AddressSpaceDesc::mode_derived(
            AddrSpace::Data,
            "data",
            AddressSpaceAliasGroup(0),
            0,
            MemoryAccessClass::NormalData,
        );
        assert!(matches!(
            validate_address_space_set(&[zero_unit]),
            Err(AddressSpaceManifestError::ZeroAddressableUnitWidth { .. })
        ));
    }

    #[test]
    fn conventional_and_word_addressed_requests_validate() {
        assert_eq!(ordinary(128).validate(), Ok(()));

        let word_space = AddressSpaceDesc::fixed(
            AddrSpace::Vendor(7),
            "dsp-y",
            AddressSpaceAliasGroup(7),
            16,
            Endian::Big,
            MemoryAccessClass::NormalData,
        );
        let request = word_space.access(24, 48, Endian::Little);
        assert_eq!(word_space.validate(), Ok(()));
        assert_eq!(request.validate(), Ok(()));
        assert_eq!(request.endian, MemoryEndian::Big);
        assert_eq!(request.addressable_unit, AddressableUnitWidth::Bits(16));
        assert!(matches!(
            request.space_resolution,
            AddressSpaceResolution::Resolved {
                ref name,
                alias_group: AddressSpaceAliasGroup(7)
            } if &**name == "dsp-y"
        ));
    }

    #[test]
    fn constant_bit_and_byte_masks_have_exact_semantic_widths() {
        let mut bytes = ordinary(80);
        bytes.transfer_mask = TransferMask::Constant {
            unit: TransferMaskUnit::Byte,
            enabled: MemoryBitPattern::new(10, &[0b10_1010_0101]).unwrap(),
        };
        assert_eq!(bytes.validate(), Ok(()));

        let mut bits = ordinary(16);
        bits.transfer_mask = TransferMask::Constant {
            unit: TransferMaskUnit::Bit,
            enabled: MemoryBitPattern::new(16, &[0xff0f]).unwrap(),
        };
        assert_eq!(bits.validate(), Ok(()));

        bits.transfer_mask = TransferMask::Constant {
            unit: TransferMaskUnit::Bit,
            enabled: MemoryBitPattern::new(8, &[0xff]).unwrap(),
        };
        assert!(matches!(
            bits.validate(),
            Err(MemoryValidationError::TransferMaskWidthMismatch {
                expected: 16,
                actual: 8,
                ..
            })
        ));
    }

    #[test]
    fn invalid_widths_alignment_and_masks_are_rejected() {
        let mut request = ordinary(16);
        request.address_width_bits = 0;
        assert_eq!(
            request.validate(),
            Err(MemoryValidationError::ZeroAddressWidth)
        );

        let mut request = ordinary(12);
        assert!(matches!(
            request.validate(),
            Err(MemoryValidationError::DataWidthNotAddressable { .. })
        ));
        request.addressable_unit = AddressableUnitWidth::Bits(4);
        request.transfer_mask = TransferMask::Dynamic {
            unit: TransferMaskUnit::Byte,
        };
        assert!(matches!(
            request.validate(),
            Err(MemoryValidationError::MaskUnitDoesNotDivideDataWidth { .. })
        ));

        let mut request = ordinary(64);
        request.alignment = MemoryAlignment::AtLeast {
            boundary: 0,
            unit: AlignmentUnit::Byte,
        };
        assert!(matches!(
            request.validate(),
            Err(MemoryValidationError::ZeroAlignment { .. })
        ));

        request.alignment = MemoryAlignment::Required {
            boundary: 3,
            unit: AlignmentUnit::AddressableUnit,
        };
        assert!(matches!(
            request.validate(),
            Err(MemoryValidationError::NonPowerOfTwoAlignment { boundary: 3, .. })
        ));
    }

    #[test]
    fn false_load_constants_are_wide_and_validated() {
        let mut request = ordinary(80);
        request.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::LAZY,
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            false_load: FalseLoadValue::Constant(
                MemoryBitPattern::new(80, &[0x1234_5678_9abc_def0, 0xbeef]).unwrap(),
            ),
        };
        assert_eq!(request.validate(), Ok(()));

        if let GuardPolicy::Conditional { false_load, .. } = &mut request.guard {
            *false_load = FalseLoadValue::Constant(MemoryBitPattern::new(64, &[0]).unwrap());
        }
        assert!(matches!(
            request.validate(),
            Err(MemoryValidationError::FalseLoadWidthMismatch {
                expected: 80,
                actual: 64
            })
        ));
    }

    #[test]
    fn atomic_metadata_and_reservations_are_consistent() {
        let mut request = ordinary(64);
        request.ordering = MemoryOrdering::Acquire;
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        request.reservation = ReservationAction::Establish(ReservationId(3));
        assert_eq!(request.validate(), Ok(()));

        let mut non_atomic = ordinary(64);
        non_atomic.ordering = MemoryOrdering::Relaxed;
        assert!(matches!(
            non_atomic.validate(),
            Err(MemoryValidationError::AtomicOrderingOnNonAtomicAccess { .. })
        ));

        let mut unordered_atomic = request.clone();
        unordered_atomic.ordering = MemoryOrdering::Unordered;
        assert!(matches!(
            unordered_atomic.validate(),
            Err(MemoryValidationError::MissingAtomicOrdering { .. })
        ));

        non_atomic.ordering = MemoryOrdering::Unordered;
        non_atomic.reservation = ReservationAction::Establish(ReservationId(3));
        assert_eq!(
            non_atomic.validate(),
            Err(MemoryValidationError::ReservationRequiresAtomicAccess)
        );

        non_atomic.reservation = ReservationAction::Clear(ReservationId(3));
        assert_eq!(non_atomic.validate(), Ok(()));
    }

    #[test]
    fn limited_region_orderings_are_distinct_atomic_contracts() {
        for ordering in [
            MemoryOrdering::AcquireLimitedRegion,
            MemoryOrdering::ReleaseLimitedRegion,
            MemoryOrdering::RelaxedLimitedRegion,
        ] {
            assert!(ordering.is_limited_region());
            assert!(ordering.is_atomic_strength());
            assert_ne!(ordering, MemoryOrdering::Acquire);
            assert_ne!(ordering, MemoryOrdering::Release);
            assert_ne!(ordering, MemoryOrdering::AcquirePerLocation);
            let mut request = ordinary(64);
            request.ordering = ordering;
            assert_eq!(
                request.validate(),
                Err(MemoryValidationError::AtomicOrderingOnNonAtomicAccess { ordering })
            );
            request.atomicity = Atomicity::Atomic(AtomicAccess::single(
                AtomicUnit::Access,
                AtomicScope::System,
                AtomicDomain::FullSystem,
            ));
            assert_eq!(request.validate(), Ok(()));
            assert_eq!(request.ordering, ordering);
        }
        assert!(!MemoryOrdering::Acquire.is_limited_region());
        assert!(!MemoryOrdering::AcquirePerLocation.is_limited_region());
    }

    #[test]
    fn rcpc_acquire_is_distinct_atomic_ordering() {
        let ordering = MemoryOrdering::AcquirePerLocation;
        assert_ne!(ordering, MemoryOrdering::Acquire);
        assert!(ordering.is_atomic_strength());
        let mut request = ordinary(64);
        request.ordering = ordering;
        assert_eq!(
            request.validate(),
            Err(MemoryValidationError::AtomicOrderingOnNonAtomicAccess { ordering })
        );
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        assert_eq!(request.validate(), Ok(()));
        assert_eq!(request.ordering, ordering);
        assert!(request.validate_for(MemoryEventKind::Read).is_ok());
    }

    #[test]
    fn compound_atomic_group_validates_membership_and_interleaving() {
        let mut request = ordinary(64);
        request.ordering = MemoryOrdering::SequentiallyConsistent;
        request.atomicity = Atomicity::Atomic(AtomicAccess {
            unit: AtomicUnit::Bits(64),
            scope: AtomicScope::Cluster,
            domain: AtomicDomain::InnerShareable,
            group: Some(AtomicGroupMembership {
                group: AtomicGroupId(9),
                member_index: 1,
                member_count: 2,
            }),
            interleaving: AtomicInterleaving::GroupIndivisible,
        });
        assert_eq!(request.validate(), Ok(()));

        if let Atomicity::Atomic(atomic) = &mut request.atomicity {
            atomic.group.as_mut().unwrap().member_index = 2;
        }
        assert!(matches!(
            request.validate(),
            Err(MemoryValidationError::AtomicGroupMemberOutOfRange { .. })
        ));
    }

    #[test]
    fn bit_patterns_are_canonical_and_reject_high_bits() {
        let pattern = MemoryBitPattern::new(65, &[1]).unwrap();
        assert_eq!(pattern.limbs(), &[1, 0]);
        assert_eq!(pattern.validate(), Ok(()));
        assert_eq!(
            MemoryBitPattern::new(65, &[0, 2]),
            Err(MemoryBitPatternError::ValueOutsideWidth { bits: 65 })
        );
    }

    #[test]
    fn every_memory_event_kind_has_a_kind_specific_contract() {
        let cases = [
            (MemoryEventKind::Read, true),
            (MemoryEventKind::Write, true),
            (MemoryEventKind::WriteProbe, true),
            (MemoryEventKind::ReadModifyWrite, true),
            (MemoryEventKind::CompareExchange, false),
            (MemoryEventKind::LoadExclusive, true),
            (MemoryEventKind::StoreExclusive, true),
            (MemoryEventKind::CacheOrPrefetchVisible, true),
            (MemoryEventKind::Opaque, false),
        ];

        for (kind, kind_only_complete) in cases {
            let request = request_for_kind(kind);
            let report = request.validate_for(kind).unwrap();
            assert_eq!(
                report.is_complete(),
                kind_only_complete,
                "kind-only completeness for {kind:?}"
            );
            if matches!(kind, MemoryEventKind::CompareExchange) {
                assert!(report
                    .completeness
                    .contains(MemoryContractCapability::CompareExchangeFailureOrdering));
            }
            if matches!(kind, MemoryEventKind::Opaque) {
                assert!(report
                    .completeness
                    .contains(MemoryContractCapability::OpaqueEventSemantics));
            }

            if !matches!(kind, MemoryEventKind::Opaque) {
                let event_report = request.validate_event(exact_event(kind)).unwrap();
                assert!(
                    event_report.is_complete(),
                    "fully described {kind:?} event is complete: {:?}",
                    event_report.completeness.missing()
                );
            }
        }
    }

    #[test]
    fn false_data_rules_are_table_driven_by_event_shape() {
        let cases = [
            (MemoryEventKind::Read, FalseLoadValue::Zero, true),
            (MemoryEventKind::Read, FalseLoadValue::Unknown, true),
            (MemoryEventKind::Read, FalseLoadValue::NotApplicable, false),
            (MemoryEventKind::Write, FalseLoadValue::NotApplicable, true),
            (MemoryEventKind::Write, FalseLoadValue::Unknown, true),
            (MemoryEventKind::Write, FalseLoadValue::Zero, false),
            (
                MemoryEventKind::WriteProbe,
                FalseLoadValue::NotApplicable,
                true,
            ),
            (MemoryEventKind::WriteProbe, FalseLoadValue::Zero, false),
            (
                MemoryEventKind::ReadModifyWrite,
                FalseLoadValue::Preserve,
                true,
            ),
            (
                MemoryEventKind::CompareExchange,
                FalseLoadValue::AllOnes,
                true,
            ),
            (MemoryEventKind::LoadExclusive, FalseLoadValue::Zero, true),
            (
                MemoryEventKind::StoreExclusive,
                FalseLoadValue::NotApplicable,
                true,
            ),
            (
                MemoryEventKind::CacheOrPrefetchVisible,
                FalseLoadValue::NotApplicable,
                true,
            ),
            (MemoryEventKind::Opaque, FalseLoadValue::AllOnes, true),
        ];

        for (kind, false_load, valid) in cases {
            let mut request = request_for_kind(kind);
            request.guard = GuardPolicy::Conditional {
                evaluation: GuardEvaluation::LAZY,
                false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                false_load,
            };
            let result = request.validate_for(kind);
            assert_eq!(result.is_ok(), valid, "false-data rule for {kind:?}");
            if let Ok(report) = result
                && matches!(
                    request.guard,
                    GuardPolicy::Conditional {
                        false_load: FalseLoadValue::Unknown,
                        ..
                    }
                )
            {
                assert!(report
                    .completeness
                    .contains(MemoryContractCapability::FalseDataResult));
            }
        }

        let mut eager_data_read = request_for_kind(MemoryEventKind::Read);
        eager_data_read.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation {
                address: EvaluationStrictness::SuppressedWhenFalse,
                data: EvaluationStrictness::EvaluatedWhenFalse,
            },
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            false_load: FalseLoadValue::Zero,
        };
        assert!(matches!(
            eager_data_read.validate_for(MemoryEventKind::Read),
            Err(MemoryValidationError::DataEvaluationWithoutInput {
                kind: MemoryEventKind::Read
            })
        ));

        let mut incoherent_suppression = request_for_kind(MemoryEventKind::Write);
        incoherent_suppression.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::LAZY,
            false_effect: FalseGuardEffect::SuppressTransferOnly,
            false_load: FalseLoadValue::NotApplicable,
        };
        assert_eq!(
            incoherent_suppression.validate_for(MemoryEventKind::Write),
            Err(MemoryValidationError::SuppressTransferOnlyWithSuppressedAddress)
        );
    }

    #[test]
    fn runtime_binding_requirements_are_declared_then_enforced() {
        let mut request = request_for_kind(MemoryEventKind::Read);
        request.transfer_mask = TransferMask::Dynamic {
            unit: TransferMaskUnit::Byte,
        };
        request.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::LAZY,
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            false_load: FalseLoadValue::Preserve,
        };

        let kind_report = request.validate_for(MemoryEventKind::Read).unwrap();
        assert_eq!(
            kind_report.requirements,
            MemoryEventRequirements {
                predicate: MemoryBindingRequirement::Required,
                dynamic_transfer_mask: MemoryBindingRequirement::Required,
                false_data_passthrough: MemoryBindingRequirement::Required,
                false_status_passthrough: MemoryBindingRequirement::Forbidden,
            }
        );
        assert!(kind_report.is_complete());

        let bound = MemoryEventBindings {
            predicate: MemoryEventBinding::Bound,
            dynamic_transfer_mask: MemoryEventBinding::Bound,
            false_data_passthrough: MemoryEventBinding::Bound,
            false_status_passthrough: MemoryEventBinding::Absent,
        };
        let exact = exact_event(MemoryEventKind::Read).with_bindings(bound);
        assert!(request.validate_event(exact).unwrap().is_complete());

        for (binding, mutate) in [
            (MemoryBindingKind::Predicate, 0_u8),
            (MemoryBindingKind::DynamicTransferMask, 1),
            (MemoryBindingKind::FalseDataPassthrough, 2),
        ] {
            let mut missing = bound;
            match mutate {
                0 => missing.predicate = MemoryEventBinding::Absent,
                1 => missing.dynamic_transfer_mask = MemoryEventBinding::Absent,
                _ => missing.false_data_passthrough = MemoryEventBinding::Absent,
            }
            let event = exact_event(MemoryEventKind::Read).with_bindings(missing);
            assert_eq!(
                request.validate_event(event),
                Err(MemoryValidationError::RequiredEventBindingMissing { binding })
            );
        }

        let unknown = request
            .validate_event(MemoryEventDescriptor::new(MemoryEventKind::Read))
            .unwrap();
        assert!(unknown
            .completeness
            .contains(MemoryContractCapability::PredicateBinding));
        assert!(unknown
            .completeness
            .contains(MemoryContractCapability::DynamicTransferMaskBinding));

        let unconditional = request_for_kind(MemoryEventKind::Read);
        let event = exact_event(MemoryEventKind::Read).with_bindings(MemoryEventBindings {
            predicate: MemoryEventBinding::Bound,
            ..MemoryEventBindings::ABSENT
        });
        assert_eq!(
            unconditional.validate_event(event),
            Err(MemoryValidationError::ForbiddenEventBindingPresent {
                binding: MemoryBindingKind::Predicate
            })
        );
    }

    #[test]
    fn status_and_compare_exchange_failure_paths_are_explicit() {
        let mut compare_exchange = request_for_kind(MemoryEventKind::CompareExchange);
        compare_exchange.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::LAZY,
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            false_load: FalseLoadValue::Preserve,
        };
        let kind_report = compare_exchange
            .validate_for(MemoryEventKind::CompareExchange)
            .unwrap();
        assert!(kind_report
            .completeness
            .contains(MemoryContractCapability::FalseStatusResult));
        assert!(kind_report
            .completeness
            .contains(MemoryContractCapability::CompareExchangeFailureOrdering));

        let bindings = MemoryEventBindings {
            predicate: MemoryEventBinding::Bound,
            dynamic_transfer_mask: MemoryEventBinding::Absent,
            false_data_passthrough: MemoryEventBinding::Bound,
            false_status_passthrough: MemoryEventBinding::Absent,
        };
        let exact = MemoryEventDescriptor::new(MemoryEventKind::CompareExchange)
            .with_bindings(bindings)
            .with_false_status(FalseStatusValue::Failure)
            .with_compare_exchange_failure_ordering(CompareExchangeFailureOrdering::Explicit(
                MemoryOrdering::Acquire,
            ));
        assert!(compare_exchange
            .validate_event(exact)
            .unwrap()
            .is_complete());

        assert!(matches!(
            compare_exchange
                .validate_event(exact.with_false_status(FalseStatusValue::NotApplicable)),
            Err(MemoryValidationError::FalseStatusResultNotApplicable {
                kind: MemoryEventKind::CompareExchange
            })
        ));
        assert_eq!(
            compare_exchange.validate_event(exact.with_compare_exchange_failure_ordering(
                CompareExchangeFailureOrdering::NotApplicable
            )),
            Err(MemoryValidationError::CompareExchangeFailureOrderingNotApplicable)
        );
        assert!(matches!(
            compare_exchange.validate_event(exact.with_compare_exchange_failure_ordering(
                CompareExchangeFailureOrdering::Explicit(MemoryOrdering::Unordered)
            )),
            Err(
                MemoryValidationError::InvalidCompareExchangeFailureOrdering {
                    ordering: MemoryOrdering::Unordered
                }
            )
        ));

        let read = request_for_kind(MemoryEventKind::Read);
        assert!(matches!(
            read.validate_event(
                exact_event(MemoryEventKind::Read).with_compare_exchange_failure_ordering(
                    CompareExchangeFailureOrdering::SameAsEvent
                )
            ),
            Err(
                MemoryValidationError::CompareExchangeFailureOrderingUnexpected {
                    kind: MemoryEventKind::Read
                }
            )
        ));

        let mut store_exclusive = request_for_kind(MemoryEventKind::StoreExclusive);
        store_exclusive.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::LAZY,
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            false_load: FalseLoadValue::NotApplicable,
        };
        let store_event = MemoryEventDescriptor::new(MemoryEventKind::StoreExclusive)
            .with_bindings(MemoryEventBindings {
                predicate: MemoryEventBinding::Bound,
                ..MemoryEventBindings::ABSENT
            })
            .with_false_status(FalseStatusValue::Failure)
            .with_compare_exchange_failure_ordering(CompareExchangeFailureOrdering::NotApplicable);
        assert!(store_exclusive
            .validate_event(store_event)
            .unwrap()
            .is_complete());
    }

    #[test]
    fn atomicity_ordering_reservation_and_class_are_coherent_per_kind() {
        for kind in [
            MemoryEventKind::ReadModifyWrite,
            MemoryEventKind::CompareExchange,
            MemoryEventKind::LoadExclusive,
            MemoryEventKind::StoreExclusive,
        ] {
            let mut request = request_for_kind(kind);
            request.atomicity = Atomicity::NonAtomic;
            request.ordering = MemoryOrdering::Unordered;
            request.reservation = ReservationAction::Unknown { reservation: None };
            assert!(matches!(
                request.validate_for(kind),
                Err(MemoryValidationError::MemoryEventRequiresAtomicity { kind: got })
                    if got == kind
            ));
        }

        let mut cache = request_for_kind(MemoryEventKind::CacheOrPrefetchVisible);
        cache.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        cache.ordering = MemoryOrdering::Relaxed;
        assert!(matches!(
            cache.validate_for(MemoryEventKind::CacheOrPrefetchVisible),
            Err(MemoryValidationError::MemoryEventForbidsAtomicity {
                kind: MemoryEventKind::CacheOrPrefetchVisible
            })
        ));

        for (kind, reservation) in [
            (
                MemoryEventKind::Read,
                ReservationAction::Establish(ReservationId(1)),
            ),
            (
                MemoryEventKind::Write,
                ReservationAction::Test(ReservationId(1)),
            ),
            (MemoryEventKind::LoadExclusive, ReservationAction::None),
            (
                MemoryEventKind::StoreExclusive,
                ReservationAction::Establish(ReservationId(1)),
            ),
        ] {
            let mut request = request_for_kind(kind);
            if matches!(kind, MemoryEventKind::Read | MemoryEventKind::Write) {
                request.atomicity = Atomicity::Atomic(AtomicAccess::single(
                    AtomicUnit::Access,
                    AtomicScope::System,
                    AtomicDomain::FullSystem,
                ));
                request.ordering = MemoryOrdering::Relaxed;
            }
            request.reservation = reservation;
            assert!(matches!(
                request.validate_for(kind),
                Err(MemoryValidationError::ReservationActionIncompatible {
                    kind: got,
                    reservation: got_reservation
                }) if got == kind && got_reservation == reservation
            ));
        }

        let mut unknown_atomic = request_for_kind(MemoryEventKind::LoadExclusive);
        unknown_atomic.atomicity = Atomicity::Unknown;
        unknown_atomic.ordering = MemoryOrdering::Unknown;
        let report = unknown_atomic
            .validate_for(MemoryEventKind::LoadExclusive)
            .unwrap();
        assert!(report
            .completeness
            .contains(MemoryContractCapability::Atomicity));
        assert!(report
            .completeness
            .contains(MemoryContractCapability::Ordering));

        let mut wrong_class = request_for_kind(MemoryEventKind::Read);
        wrong_class.class = MemoryAccessClass::CacheMaintenance;
        assert!(matches!(
            wrong_class.validate_for(MemoryEventKind::Read),
            Err(MemoryValidationError::MemoryEventClassMismatch {
                kind: MemoryEventKind::Read,
                class: MemoryAccessClass::CacheMaintenance
            })
        ));
    }

    #[test]
    fn unknown_but_honest_event_contracts_remain_valid_and_incomplete() {
        let mut request =
            MemoryAccessRequest::unknown_address_space(AddrSpace::Vendor(0x44), 48, 64);
        request.transfer_mask = TransferMask::Unknown {
            unit: TransferMaskUnit::Byte,
        };
        request.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::UNKNOWN,
            false_effect: FalseGuardEffect::Unknown,
            false_load: FalseLoadValue::Unknown,
        };
        request.atomicity = Atomicity::Unknown;
        request.reservation = ReservationAction::Unknown { reservation: None };

        let report = request.validate_for(MemoryEventKind::Opaque).unwrap();
        assert!(!report.is_complete());
        for capability in [
            MemoryContractCapability::AddressSpaceResolution,
            MemoryContractCapability::AddressableUnitWidth,
            MemoryContractCapability::Endianness,
            MemoryContractCapability::TransferMask,
            MemoryContractCapability::GuardAddressEvaluation,
            MemoryContractCapability::GuardDataEvaluation,
            MemoryContractCapability::FalseGuardEffect,
            MemoryContractCapability::FalseDataResult,
            MemoryContractCapability::Ordering,
            MemoryContractCapability::Atomicity,
            MemoryContractCapability::ReservationAction,
            MemoryContractCapability::OpaqueEventSemantics,
        ] {
            assert!(
                report.completeness.contains(capability),
                "missing {capability:?}"
            );
        }
        assert_eq!(
            report.requirements.dynamic_transfer_mask,
            MemoryBindingRequirement::Unknown
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn rich_request_round_trips_without_losing_unknowns_or_ids() {
        let mut request =
            MemoryAccessRequest::new(AddrSpace::Vendor(0x55), 48, 128, 8, MemoryEndian::Unknown);
        request.space_resolution = AddressSpaceResolution::Resolved {
            name: "device-window".into(),
            alias_group: AddressSpaceAliasGroup(0x88),
        };
        request.transfer_mask = TransferMask::Dynamic {
            unit: TransferMaskUnit::Byte,
        };
        request.alignment = MemoryAlignment::AtLeast {
            boundary: 16,
            unit: AlignmentUnit::Byte,
        };
        request.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation {
                address: EvaluationStrictness::EvaluatedWhenFalse,
                data: EvaluationStrictness::SuppressedWhenFalse,
            },
            false_effect: FalseGuardEffect::Unknown,
            false_load: FalseLoadValue::Preserve,
        };
        request.class = MemoryAccessClass::Device;
        request.volatility = MemoryVolatility::AddressDependent;
        request.may_fault = MayFaultPolicy::MayFault;
        request.ordering = MemoryOrdering::Unknown;
        request.atomicity = Atomicity::Atomic(AtomicAccess {
            unit: AtomicUnit::AddressableUnits(16),
            scope: AtomicScope::Device,
            domain: AtomicDomain::Device,
            group: Some(AtomicGroupMembership {
                group: AtomicGroupId(0x1234),
                member_index: 0,
                member_count: 2,
            }),
            interleaving: AtomicInterleaving::MembersMayInterleave,
        });
        request.reservation = ReservationAction::Unknown {
            reservation: Some(ReservationId(0x77)),
        };
        assert_eq!(request.validate(), Ok(()));

        let json = serde_json::to_string(&request).unwrap();
        let decoded: MemoryAccessRequest = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, request);
        assert_eq!(decoded.validate(), Ok(()));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn event_kind_descriptor_requirements_and_capabilities_round_trip() {
        let mut request = request_for_kind(MemoryEventKind::CompareExchange);
        request.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation::UNKNOWN,
            false_effect: FalseGuardEffect::Unknown,
            false_load: FalseLoadValue::Unknown,
        };
        let descriptor = MemoryEventDescriptor::new(MemoryEventKind::CompareExchange);
        let report = request.validate_event(descriptor).unwrap();
        assert!(!report.is_complete());
        assert_eq!(
            report.requirements.predicate,
            MemoryBindingRequirement::Required
        );
        assert!(report
            .completeness
            .contains(MemoryContractCapability::CompareExchangeFailureOrdering));

        let encoded =
            serde_json::to_string(&(MemoryEventKind::CompareExchange, descriptor, report.clone()))
                .unwrap();
        let decoded: (
            MemoryEventKind,
            MemoryEventDescriptor,
            MemoryValidationReport,
        ) = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.0, MemoryEventKind::CompareExchange);
        assert_eq!(decoded.1, descriptor);
        assert_eq!(decoded.2, report);
    }

    #[test]
    fn unknown_space_request_does_not_guess_data_granularity_or_endian() {
        let request = MemoryAccessRequest::unknown_address_space(AddrSpace::Vendor(12), 36, 13);
        assert_eq!(request.validate(), Ok(()));
        assert_eq!(request.space_resolution, AddressSpaceResolution::Unknown);
        assert_eq!(request.addressable_unit, AddressableUnitWidth::Unknown);
        assert_eq!(request.endian, MemoryEndian::Unknown);
        assert_eq!(request.ordering, MemoryOrdering::Unknown);
    }
}
