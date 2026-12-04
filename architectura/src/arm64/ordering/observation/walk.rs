//! Convert a resolved reference walk into byte observations and `tr-ib`.

use super::{
    DescriptorReadGroup, ObservationEdge, ObservationEvent, ObservationId, ObservationKind,
    ObservationLocation,
};
use crate::arm64::release_scope::ProgramPoint;
use crate::reference::aarch64_walk::{Stage1Access, Stage1Fault, Stage1WalkError, Stage1WalkTrace};
use architectura_core::{LimitExceeded, ResourceKind, ResourceLimits};

#[derive(Debug)]
pub enum TranslationWalkError {
    Limit(LimitExceeded),
    UnsupportedWalk(Stage1WalkError),
    InvalidDescriptor(u64),
    MissingTranslatedAccess,
    InvalidTranslatedAccess(ObservationId),
}

impl From<LimitExceeded> for TranslationWalkError {
    fn from(error: LimitExceeded) -> Self {
        Self::Limit(error)
    }
}

impl std::fmt::Display for TranslationWalkError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Limit(error) => error.fmt(formatter),
            Self::UnsupportedWalk(error) => write!(formatter, "unresolved stage-1 walk: {error:?}"),
            Self::InvalidDescriptor(address) => {
                write!(
                    formatter,
                    "unaligned stage-1 descriptor address {address:#x}"
                )
            }
            Self::MissingTranslatedAccess => write!(formatter, "missing translated memory access"),
            Self::InvalidTranslatedAccess(id) => {
                write!(formatter, "effect {id:?} disagrees with the stage-1 walk")
            }
        }
    }
}

impl std::error::Error for TranslationWalkError {}

/// Append the walk's physically addressed descriptor bytes and intrinsic
/// edges. Supply the translated access's byte IDs in ascending PA order.
/// A fault appends one MMU fault effect in lieu of an explicit memory access.
/// Reads-from and invalidation choices remain part of the execution candidate.
/// Carry the returned fetch groups into the translation projection.
pub fn append_stage1_walk(
    walk: &Stage1WalkTrace,
    point: ProgramPoint,
    translated_access: &[ObservationId],
    events: &mut Vec<ObservationEvent>,
    intrinsic: &mut Vec<ObservationEdge>,
    limits: &ResourceLimits,
) -> Result<Vec<DescriptorReadGroup>, TranslationWalkError> {
    use TranslationWalkError::*;
    let fault = match walk.outcome {
        Ok(translation) => {
            if translated_access.is_empty() {
                return Err(MissingTranslatedAccess);
            }
            let kind = match walk.access {
                Stage1Access::Read(_) => ObservationKind::ExplicitRead,
                Stage1Access::Write(_) => ObservationKind::ExplicitWrite,
            };
            for (offset, &id) in translated_access.iter().enumerate() {
                let expected = translation.physical_address.checked_add(offset as u64);
                if !events.get(id.0).is_some_and(|event| {
                    event.kind == kind
                        && event.point == Some(point)
                        && Some(event.location) == expected.map(ObservationLocation::Data)
                }) {
                    return Err(InvalidTranslatedAccess(id));
                }
            }
            None
        }
        Err(Stage1WalkError::Fault(fault)) => {
            if let Some(&id) = translated_access.first() {
                return Err(InvalidTranslatedAccess(id));
            }
            Some(ObservationEvent {
                point: Some(point),
                location: ObservationLocation::NonMemory,
                kind: ObservationKind::TranslationFault {
                    tlb_uncacheable: matches!(
                        fault,
                        Stage1Fault::AddressSize { .. }
                            | Stage1Fault::Translation { .. }
                            | Stage1Fault::AccessFlag { .. }
                    ),
                },
                value: 0,
                single_copy_atomic: None,
            })
        }
        Err(other) => return Err(UnsupportedWalk(other)),
    };
    let appended_reads = (walk.reads.len() as u64).saturating_mul(8);
    limits.check(
        ResourceKind::IrEvents,
        (events.len() as u64)
            .saturating_add(appended_reads)
            .saturating_add(u64::from(fault.is_some())),
    )?;
    let width = (translated_access.len() as u64).max(1);
    limits.check(
        ResourceKind::DependencyEdges,
        (intrinsic.len() as u64).saturating_add(appended_reads.saturating_mul(width)),
    )?;
    for read in &walk.reads {
        if !read.physical_address.is_multiple_of(8) {
            return Err(InvalidDescriptor(read.physical_address));
        }
    }
    let fault_id = fault.map(|fault| {
        let id = ObservationId(events.len());
        events.push(fault);
        id
    });
    let mut groups = Vec::with_capacity(walk.reads.len());
    for read in &walk.reads {
        groups.push(DescriptorReadGroup {
            first: ObservationId(events.len()),
        });
        for (offset, value) in read.bytes.into_iter().enumerate() {
            let source = ObservationId(events.len());
            events.push(ObservationEvent {
                point: Some(point),
                location: ObservationLocation::Data(read.physical_address + offset as u64),
                kind: ObservationKind::TranslationTableRead,
                value,
                single_copy_atomic: None,
            });
            for target in translated_access.iter().copied().chain(fault_id) {
                intrinsic.push(ObservationEdge::new(source, target));
            }
        }
    }
    Ok(groups)
}
