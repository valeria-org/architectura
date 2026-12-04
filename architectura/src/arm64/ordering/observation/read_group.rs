//! Single-copy atomicity of VMSAv8-64 descriptor reads (Arm ARM D8.2).

use super::{
    Facts, GraphBuilder, ObservationEdge, ObservationError, ObservationEvent, ObservationId,
    ObservationKind, ObservationLocation, VisibilityViolation,
};
use architectura_core::{ResourceKind, ResourceLimits};
use std::collections::BTreeSet;

/// Eight successive byte observations from one aligned descriptor fetch.
/// The byte reads retain individual reads-from edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorReadGroup {
    pub first: ObservationId,
}

const DESCRIPTOR_BYTES: usize = 8;

pub(super) fn validate(
    events: &[ObservationEvent],
    groups: &[DescriptorReadGroup],
    limits: &ResourceLimits,
) -> Result<(), ObservationError> {
    limits.check(
        ResourceKind::IrEvents,
        (groups.len() as u64).saturating_mul(DESCRIPTOR_BYTES as u64),
    )?;
    let mut members = BTreeSet::new();
    for group in groups {
        let invalid = || ObservationError::InvalidDescriptorReadGroup(group.first);
        let first = group.first.0;
        let end = first.checked_add(DESCRIPTOR_BYTES).ok_or_else(invalid)?;
        let bytes = events.get(first..end).ok_or_else(invalid)?;
        let ObservationLocation::Data(base) = bytes[0].location else {
            return Err(invalid());
        };
        let point = bytes[0].point;
        if !base.is_multiple_of(DESCRIPTOR_BYTES as u64) || point.is_none() {
            return Err(invalid());
        }
        for (offset, event) in bytes.iter().enumerate() {
            if event.kind != ObservationKind::TranslationTableRead
                || event.point != point
                || event.location != ObservationLocation::Data(base + offset as u64)
                || !members.insert(first + offset)
            {
                return Err(invalid());
            }
        }
    }
    Ok(())
}

pub(super) fn constrain(
    facts: &Facts<'_>,
    groups: &[DescriptorReadGroup],
    graph: &mut GraphBuilder<'_>,
) -> Result<(), ObservationError> {
    validate(facts.events, groups, graph.limits)?;
    for group in groups {
        let ObservationLocation::Data(base) = facts.event(group.first).location else {
            unreachable!("descriptor group was validated");
        };
        for offset in 0..DESCRIPTOR_BYTES {
            graph.step()?;
            let read = ObservationId(group.first.0 + offset);
            let source = facts.sources[read.0].unwrap();
            if facts.event(source).single_copy_atomic.is_none() {
                continue;
            }
            // B2.2.2 property 2: when a byte reads from a single-copy
            // atomic store, that store cannot be coherence-after any other
            // overlapping byte of this single-copy atomic read.
            for write in facts.class(source) {
                graph.step()?;
                let event = facts.event(write);
                let ObservationLocation::Data(address) = event.location else {
                    continue;
                };
                let byte = address.wrapping_sub(base);
                if !event.is_write() || byte >= DESCRIPTOR_BYTES as u64 {
                    continue;
                }
                let overlapping_read = ObservationId(group.first.0 + byte as usize);
                let read_source = facts.sources[overlapping_read.0].unwrap();
                if facts.ranks[write.0].unwrap() > facts.ranks[read_source.0].unwrap() {
                    graph.violate(VisibilityViolation::TornDescriptorRead {
                        reads_from: ObservationEdge::new(source, read),
                        coherence_after: ObservationEdge::new(overlapping_read, write),
                    });
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}
