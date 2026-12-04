//! Physical transfer granularity for A64 register pairs and ordered accesses.
//!
//! The instruction emits one address-ordered packed access. This policy
//! describes how the guest can carry it out after resolving translation
//! attributes and the alignment controls. Each unit is single-copy atomic.
//! Other observers may interleave between units.
use architectura_core::{Architecture, GuestAtomicityPolicy};
use core::num::NonZeroU64;

pub const GPR_PAIR: GuestAtomicityPolicy =
    GuestAtomicityPolicy::new(Architecture::ARM64, 0x5041_0001);
pub const SIMD_PAIR: GuestAtomicityPolicy =
    GuestAtomicityPolicy::new(Architecture::ARM64, 0x5041_0002);
pub const LSCP_PAIR: GuestAtomicityPolicy =
    GuestAtomicityPolicy::new(Architecture::ARM64, 0x5041_0003);
/// AcquirePC or Release applies to each unit, without ordering the units
/// relative to each other. Units are returned in address order for indexing.
pub const SIMD_ORDERED: GuestAtomicityPolicy =
    GuestAtomicityPolicy::new(Architecture::ARM64, 0x5041_0004);
/// One ordered scalar access, or byte units when a misaligned access can split.
pub const GPR_ORDERED: GuestAtomicityPolicy =
    GuestAtomicityPolicy::new(Architecture::ARM64, 0x5041_0005);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScaGranule {
    #[default]
    NoLse2,
    /// The granule selected by CTR_EL0.LSE2Size.
    Bytes(NonZeroU64),
    Unbounded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairMemoryPolicy {
    pub granule: ScaGranule,
    pub ls64wb: bool,
    /// Effective Inner and Outer Write-Back Normal Shareable memory.
    pub write_back_shareable: bool,
    /// The implementation-defined LSE2 atomicity choice for permitted
    /// misaligned accesses to other memory.
    pub misaligned_atomic: bool,
    /// The resolved alignment check for the ordinary data access.
    pub alignment_enforced: bool,
    /// Effective SCTLR_ELx.nAA for ordered transfers when LSE2 is implemented.
    pub non_aligned_access: bool,
    /// Select Arm's alignment-fault outcome for an otherwise permitted
    /// misaligned ordered SIMD access to other Normal memory.
    pub ordered_simd_non_wb_fault: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairMemoryError {
    UnsupportedPolicy,
    UnsupportedWidth,
    InvalidGranule,
    AlignmentFault,
}

/// One dynamic transfer with equal-sized indivisible units. The address and
/// byte offsets name virtual addresses. Translation, tag checks, Device page
/// behavior and completing or reporting faults for these units are guest-owned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairMemoryPlan {
    total_bytes: u16,
    unit_bytes: u16,
}

impl PairMemoryPlan {
    pub fn unit_bytes(self) -> u16 {
        self.unit_bytes
    }

    pub fn unit_count(self) -> u16 {
        self.total_bytes / self.unit_bytes
    }

    pub fn units(self) -> impl Iterator<Item = (u16, u16)> {
        (0..self.unit_count()).map(move |index| (index * self.unit_bytes, self.unit_bytes))
    }
}

impl PairMemoryPolicy {
    pub const FLAT_BASELINE: Self = Self {
        granule: ScaGranule::NoLse2,
        ls64wb: false,
        write_back_shareable: true,
        misaligned_atomic: false,
        alignment_enforced: false,
        non_aligned_access: false,
        ordered_simd_non_wb_fault: false,
    };

    pub fn recognizes(policy: GuestAtomicityPolicy) -> bool {
        matches!(
            policy,
            GPR_PAIR | SIMD_PAIR | LSCP_PAIR | SIMD_ORDERED | GPR_ORDERED
        )
    }

    pub fn alignment_fault_name(policy: GuestAtomicityPolicy) -> &'static str {
        match policy {
            SIMD_ORDERED => "aarch64.ordered_simd.alignment",
            GPR_ORDERED => "aarch64.ordered_gpr.alignment",
            _ => "aarch64.pair.alignment",
        }
    }

    /// Apply the pair and ordered branches of Arm's `Mem` and `AArch64_MemSingle`.
    /// The plan specifies indivisibility, independent of byte order and
    /// acquire/release barriers.
    pub fn resolve(
        self,
        policy: GuestAtomicityPolicy,
        address: u64,
        bits: u16,
    ) -> Result<PairMemoryPlan, PairMemoryError> {
        if matches!(policy, SIMD_ORDERED | GPR_ORDERED) {
            return self.resolve_ordered(address, bits, policy == SIMD_ORDERED);
        }
        let simd = match policy {
            GPR_PAIR | LSCP_PAIR => false,
            SIMD_PAIR => true,
            _ => return Err(PairMemoryError::UnsupportedPolicy),
        };
        if !(bits == 128 || policy != LSCP_PAIR && (bits == 64 || simd && bits == 256)) {
            return Err(PairMemoryError::UnsupportedWidth);
        }
        let total_bytes = bits / 8;
        let element_bytes = total_bytes / 2;
        let aligned = address.is_multiple_of(u64::from(element_bytes));
        // On a misaligned 16-byte LSCP transfer, one of its two 8-byte
        // elements necessarily crosses a naturally aligned 16-byte block.
        let strict_ordered =
            policy == LSCP_PAIR && (!self.non_aligned_access || self.granule == ScaGranule::NoLse2);
        if !aligned && (self.alignment_enforced || strict_ordered) {
            return Err(PairMemoryError::AlignmentFault);
        }
        let in_granule = self.in_granule(address, total_bytes)?;
        let unit_bytes = match (simd, total_bytes) {
            (true, 16) if address.is_multiple_of(8) => 8,
            (true, 32) if self.ls64wb && address.is_multiple_of(32) => {
                if self.write_back_shareable {
                    32
                } else {
                    8
                }
            }
            (true, 32) if address.is_multiple_of(8) => 8,
            _ if in_granule
                && (self.write_back_shareable || !aligned && self.misaligned_atomic) =>
            {
                total_bytes
            }
            _ if aligned => element_bytes,
            _ => 1,
        };
        Ok(PairMemoryPlan {
            total_bytes,
            unit_bytes,
        })
    }

    fn resolve_ordered(
        self,
        address: u64,
        bits: u16,
        simd: bool,
    ) -> Result<PairMemoryPlan, PairMemoryError> {
        if !(matches!(bits, 8 | 16 | 32 | 64) || simd && bits == 128) {
            return Err(PairMemoryError::UnsupportedWidth);
        }
        let total_bytes = bits / 8;
        let aligned = address.is_multiple_of(u64::from(total_bytes));
        let crosses_16 = address % 16 + u64::from(total_bytes) > 16;
        if !aligned
            && (self.granule == ScaGranule::NoLse2
                || self.alignment_enforced
                || crosses_16 && !self.non_aligned_access
                || simd && !self.write_back_shareable && self.ordered_simd_non_wb_fault)
        {
            return Err(PairMemoryError::AlignmentFault);
        }

        let split_q = total_bytes == 16 && address.is_multiple_of(8);
        let candidate = if split_q { 8 } else { total_bytes };
        let fits = self.in_granule(address, candidate)?;
        let unit_bytes =
            if aligned || (fits && (self.write_back_shareable || self.misaligned_atomic)) {
                candidate
            } else {
                1
            };
        Ok(PairMemoryPlan {
            total_bytes,
            unit_bytes,
        })
    }

    pub(crate) fn in_granule(self, address: u64, bytes: u16) -> Result<bool, PairMemoryError> {
        match self.granule {
            ScaGranule::NoLse2 => Ok(false),
            ScaGranule::Unbounded => Ok(true),
            ScaGranule::Bytes(granule) => {
                let granule = granule.get();
                if granule < 16 || !granule.is_power_of_two() {
                    return Err(PairMemoryError::InvalidGranule);
                }
                Ok(address % granule + u64::from(bytes) <= granule)
            }
        }
    }
}

impl Default for PairMemoryPolicy {
    fn default() -> Self {
        Self::FLAT_BASELINE
    }
}
