//! Profiles for the direct address-dependency order of an explicit read
//! followed by a dependent `LDNP` read.

use architectura_core::MemoryAccessRequest;

/// Choose the source of the direct read-to-read ordering rule. Both choices
/// preserve the decoded instruction, its address dataflow and its access's
/// ordering and atomicity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressDependencyRules {
    /// ArmARM-M.d-concurrency includes the direct address dependency in
    /// `dob`, including for an `LDNP` read.
    ConcurrencyModel,
    /// Arm ARM C3.2.5 permits another observer in the shareability domain
    /// to observe an `LDNP` read before its address-producing read unless
    /// a separate ordering rule applies.
    InstructionReference,
}

impl AddressDependencyRules {
    /// Retain the direct address-dependency cause between two explicit reads.
    /// Call after resolving both effects and identifying the dependency.
    /// Apply independent ordering rules, including barriers, separately.
    /// Keep the underlying address dependency for use in other derived rules.
    pub fn retains_direct_read_dependency(self, target: &MemoryAccessRequest) -> bool {
        !matches!(self, Self::InstructionReference) || !target.aarch64_non_temporal_pair_read
    }
}
