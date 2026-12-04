//! Resolved local dependency rules for explicit accesses and implicit allocation-tag reads.
//!
//! The caller supplies the Arm address, data and branch provenance and the
//! architecture's `same-loc` relation over the actual effects. A distinct
//! effect index identifies each fragment without changing instruction order.

use super::{precedes, Access, DirectOrderingCause, MemoryEffect};
use crate::arm64::{address_dependency::AddressDependencyRules, release_scope::ProgramPoint};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::Excluded;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct EffectPoint {
    pub instruction: ProgramPoint,
    pub effect: usize,
}

/// A dependency resolved by a guest or instruction analysis. `Control` names
/// an executed conditional branch whose predicate depends on the read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Provenance {
    Address {
        read: EffectPoint,
        access: EffectPoint,
    },
    Data {
        read: EffectPoint,
        write: EffectPoint,
    },
    Control {
        read: EffectPoint,
        branch: ProgramPoint,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DependencyCause {
    Data,
    ControlThroughBranch(ProgramPoint),
    AddressThenWrite(EffectPoint),
    LocalMemoryWriteSuccessor,
    AddressThenLocalRead(EffectPoint),
    DataThenLocalRead(EffectPoint),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DependencyError {
    DuplicateEffect(EffectPoint),
    MissingEffect(EffectPoint),
}

impl std::fmt::Display for DependencyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateEffect(point) => write!(f, "duplicate memory effect at {point:?}"),
            Self::MissingEffect(point) => write!(f, "missing memory effect at {point:?}"),
        }
    }
}

impl std::error::Error for DependencyError {}

/// A trace of resolved memory effects and dependency provenance. Include all
/// writes in the intervals of interest so the local read-successor rule can
/// find intervening writes. The representation retains separate fragments
/// sharing one instruction point.
pub struct DependencyProjection<'a> {
    address_rules: AddressDependencyRules,
    effects: BTreeMap<EffectPoint, Access<'a>>,
    provenance: BTreeMap<EffectPoint, BTreeSet<Provenance>>,
}

impl<'a> DependencyProjection<'a> {
    pub fn new(
        address_rules: AddressDependencyRules,
        effects: impl IntoIterator<Item = (EffectPoint, Access<'a>)>,
        provenance: impl IntoIterator<Item = Provenance>,
    ) -> Result<Self, DependencyError> {
        let mut projection = Self {
            address_rules,
            effects: BTreeMap::new(),
            provenance: BTreeMap::new(),
        };
        for (point, access) in effects {
            if projection.effects.insert(point, access).is_some() {
                return Err(DependencyError::DuplicateEffect(point));
            }
        }
        for dependency in provenance {
            let (read, target) = match dependency {
                Provenance::Address { read, access } => (read, Some(access)),
                Provenance::Data { read, write } => (read, Some(write)),
                Provenance::Control { read, .. } => (read, None),
            };
            projection.effect(read)?;
            if let Some(target) = target {
                projection.effect(target)?;
            }
            projection
                .provenance
                .entry(read)
                .or_default()
                .insert(dependency);
        }
        Ok(projection)
    }

    pub fn memory_effect(&self, point: EffectPoint) -> Result<MemoryEffect<'a>, DependencyError> {
        Ok(MemoryEffect {
            point: point.instruction,
            access: self.effect(point)?,
        })
    }

    /// Arm's `lmrs`: a write followed by a read at the same location with no
    /// intervening write at that location. This is a dependency relation for
    /// composing causes, separate from the architectural read-from relation.
    pub fn local_read_successor(
        &self,
        write: EffectPoint,
        read: EffectPoint,
        same_location: &impl Fn(EffectPoint, EffectPoint) -> bool,
    ) -> Result<bool, DependencyError> {
        let source = self.effect(write)?;
        let target = self.effect(read)?;
        Ok(matches!(source, Access::Write(_))
            && matches!(target, Access::Read(_) | Access::ImplicitTagRead)
            && precedes(write.instruction, read.instruction)
            && same_location(write, read)
            && !self
                .effects
                .range((
                    Excluded(EffectPoint {
                        instruction: write.instruction,
                        effect: usize::MAX,
                    }),
                    Excluded(EffectPoint {
                        instruction: read.instruction,
                        effect: 0,
                    }),
                ))
                .any(|(&candidate, access)| {
                    matches!(access, Access::Write(_))
                        && same_location(write, candidate)
                        && same_location(candidate, read)
                }))
    }

    /// Project `dob` and `lmws` causes for the represented effect classes.
    /// Combine these with other causes before closing the ordering relation.
    pub fn direct_causes(
        &self,
        before: EffectPoint,
        after: EffectPoint,
        same_location: &impl Fn(EffectPoint, EffectPoint) -> bool,
    ) -> Result<Vec<DirectOrderingCause>, DependencyError> {
        use DependencyCause::*;

        let source = self.effect(before)?;
        let target = self.effect(after)?;
        let mut causes = Vec::new();
        if !precedes(before.instruction, after.instruction) {
            return Ok(causes);
        }

        if matches!(target, Access::Write(_)) && same_location(before, after) {
            causes.push(DirectOrderingCause::Dependency(LocalMemoryWriteSuccessor));
        }
        if !matches!(source, Access::Read(_)) {
            return Ok(causes);
        }
        for dependency in self.provenance.get(&before).into_iter().flatten() {
            let derived = match *dependency {
                Provenance::Address { read, access }
                    if precedes(read.instruction, access.instruction) =>
                {
                    if access == after {
                        if let Access::Read(request) = target {
                            if !self.address_rules.retains_direct_read_dependency(request) {
                                continue;
                            }
                        }
                        causes.push(DirectOrderingCause::AddressDependency);
                        continue;
                    }
                    if !matches!(self.effect(access)?, Access::Read(_) | Access::Write(_)) {
                        continue;
                    }
                    if matches!(target, Access::Write(_))
                        && precedes(access.instruction, after.instruction)
                    {
                        Some(AddressThenWrite(access))
                    } else if self.local_read_successor(access, after, same_location)? {
                        Some(AddressThenLocalRead(access))
                    } else {
                        None
                    }
                }
                Provenance::Data { read, write }
                    if precedes(read.instruction, write.instruction)
                        && matches!(self.effect(write)?, Access::Write(_)) =>
                {
                    if write == after {
                        Some(Data)
                    } else if self.local_read_successor(write, after, same_location)? {
                        Some(DataThenLocalRead(write))
                    } else {
                        None
                    }
                }
                Provenance::Control { read, branch }
                    if matches!(target, Access::Write(_))
                        && precedes(read.instruction, branch)
                        && precedes(branch, after.instruction) =>
                {
                    Some(ControlThroughBranch(branch))
                }
                _ => None,
            };
            causes.extend(derived.map(DirectOrderingCause::Dependency));
        }
        Ok(causes)
    }

    fn effect(&self, point: EffectPoint) -> Result<Access<'a>, DependencyError> {
        self.effects
            .get(&point)
            .copied()
            .ok_or(DependencyError::MissingEffect(point))
    }
}
