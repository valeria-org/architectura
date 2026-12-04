//! Eligible TLBI-after pairs for resolved Non-secure EL1&0 stage-1 leaves.
//!
//! This projects the ArmARM-M.d `enumerations.cat` scope relation for
//! 4 KiB pages with 64-bit descriptors, a 48-bit lower VA, and VMID
//! tagging disabled. The candidate supplies the orientation separately.

use super::observation::{ObservationEvent, ObservationId, ObservationKind, ObservationLocation};
use super::{Barrier, BarrierKind, PriorAccesses};
use crate::arm64::release_scope::ProgramPoint;
use crate::arm64::tlbi::{
    Broadcast, CachedBlock, Delivery, DescriptorWidth, EntrySelection, Granule, Recipient, Regime,
    Scope, SecurityState, Stage, TranslationEntry,
};
use architectura_core::{LimitExceeded, ResourceKind, ResourceLimits};
use std::collections::BTreeMap;

pub use super::observation::TranslationScopePair;

const DESCRIPTOR_BYTES: usize = 8;

/// Admitted maintenance with its resolved selector and architectural delivery.
#[derive(Clone, Copy, Debug)]
pub struct ScopedTlbi {
    pub id: ObservationId,
    pub selection: EntrySelection,
    pub delivery: Delivery,
}

/// Effective metadata of an observed 4 KiB level-3 leaf read.
#[derive(Clone, Copy, Debug)]
pub struct ScopedDescriptorRead {
    /// The first of eight consecutive byte IDs for this read effect.
    pub descriptor_start: ObservationId,
    /// Translated virtual address, with any tag already removed.
    pub virtual_address: u64,
    /// Effective ASID of a non-global leaf. A global leaf supplies None.
    pub asid: Option<u16>,
    /// Effective XS attribute. The caller resolves the leaf's MAIR entry.
    pub xs: bool,
}

/// Resolved recipient controls for one external PE and one dynamic TLBI.
#[derive(Clone, Copy, Debug)]
pub struct ScopedRecipient {
    pub invalidation: ObservationId,
    pub reader_pe: u32,
    pub recipient: Recipient,
}

#[derive(Debug)]
pub enum TranslationScopeError {
    Limit(LimitExceeded),
    InvalidInvalidation(ObservationId),
    InvalidDescriptor(ObservationId),
    InvalidRecipient {
        invalidation: ObservationId,
        reader_pe: u32,
    },
    MissingRecipient {
        invalidation: ObservationId,
        reader_pe: u32,
    },
}

impl From<LimitExceeded> for TranslationScopeError {
    fn from(error: LimitExceeded) -> Self {
        Self::Limit(error)
    }
}

impl std::fmt::Display for TranslationScopeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Limit(error) => error.fmt(formatter),
            Self::InvalidInvalidation(id) => write!(formatter, "invalid TLBI effect {id:?}"),
            Self::InvalidDescriptor(id) => write!(formatter, "invalid descriptor scope at {id:?}"),
            Self::InvalidRecipient {
                invalidation,
                reader_pe,
            } => {
                write!(
                    formatter,
                    "invalid recipient PE {reader_pe} for TLBI {invalidation:?}"
                )
            }
            Self::MissingRecipient {
                invalidation,
                reader_pe,
            } => {
                write!(
                    formatter,
                    "missing recipient PE {reader_pe} for TLBI {invalidation:?}"
                )
            }
        }
    }
}

impl std::error::Error for TranslationScopeError {}

/// Derive unordered TLBI-after pairs from dynamic effects, independently of
/// capture order. External pairs require both an encoded IS operation and
/// effective delivery to the reader PE. The CAT's nXS filter uses the encoded
/// qualifier; guest completion overrides and optional XS cache eviction are
/// separate from that predicate.
pub fn eligible_pairs(
    events: &[ObservationEvent],
    invalidations: &[ScopedTlbi],
    descriptors: &[ScopedDescriptorRead],
    recipients: &[ScopedRecipient],
    barriers: &[Barrier],
    limits: &ResourceLimits,
) -> Result<Vec<TranslationScopePair>, TranslationScopeError> {
    use TranslationScopeError::*;
    limits.check(ResourceKind::IrEvents, events.len() as u64)?;
    limits.check(ResourceKind::IrEvents, barriers.len() as u64)?;
    limits.check(
        ResourceKind::DependencyEdges,
        (invalidations.len() as u64)
            .saturating_add(descriptors.len() as u64)
            .saturating_add(recipients.len() as u64),
    )?;

    let mut tlbis = BTreeMap::new();
    for &tlbi in invalidations {
        let point = event_point(
            events,
            tlbi.id,
            ObservationKind::TranslationInvalidation,
            ObservationLocation::NonMemory,
        )
        .ok_or(InvalidInvalidation(tlbi.id))?;
        if events[tlbi.id.0].value != 0 || tlbis.insert(tlbi.id, (point, tlbi)).is_some() {
            return Err(InvalidInvalidation(tlbi.id));
        }
    }
    let mut peers = BTreeMap::new();
    for &peer in recipients {
        let key = (peer.invalidation, peer.reader_pe);
        if peer.recipient.issuer
            || tlbis
                .get(&peer.invalidation)
                .is_none_or(|(point, _)| point.pe == peer.reader_pe)
            || peers.insert(key, peer.recipient).is_some()
        {
            return Err(InvalidRecipient {
                invalidation: peer.invalidation,
                reader_pe: peer.reader_pe,
            });
        }
    }
    let mut reads = BTreeMap::new();
    for &descriptor in descriptors {
        let start = descriptor.descriptor_start;
        let point = descriptor_point(events, start).ok_or(InvalidDescriptor(start))?;
        if descriptor.virtual_address >> 48 != 0
            || reads.insert(start, (point, descriptor)).is_some()
        {
            return Err(InvalidDescriptor(start));
        }
    }
    let mut end = 0;
    for &start in reads.keys() {
        if start.0 < end {
            return Err(InvalidDescriptor(start));
        }
        end = start.0 + DESCRIPTOR_BYTES;
    }

    let mut last_full_dsb = BTreeMap::<u32, usize>::new();
    for barrier in barriers {
        if barrier.kind == BarrierKind::Dsb && barrier.prior == PriorAccesses::All {
            let last = last_full_dsb.entry(barrier.point.pe).or_default();
            *last = (*last).max(barrier.point.instruction);
        }
    }

    let mut pairs = Vec::new();
    let mut examined = 0u64;
    for (_, (issuer, tlbi)) in tlbis {
        if !last_full_dsb
            .get(&issuer.pe)
            .is_some_and(|&last| last > issuer.instruction)
        {
            continue;
        }
        for (&start, &(reader, descriptor)) in &reads {
            examined = examined.saturating_add(1);
            limits.check(ResourceKind::ExpansionOps, examined)?;
            let local = issuer.pe == reader.pe;
            if issuer == reader
                || !local
                    && (tlbi.selection.encoded_scope() != Scope::InnerShareable
                        || tlbi.delivery.broadcast == Broadcast::Local)
                || tlbi.selection.explicit_nxs() && descriptor.xs
                || !tlbi.selection.matches_stage1_leaf(&leaf(descriptor))
            {
                continue;
            }
            let recipient = if local {
                Recipient {
                    issuer: true,
                    ..Recipient::default()
                }
            } else {
                *peers.get(&(tlbi.id, reader.pe)).ok_or(MissingRecipient {
                    invalidation: tlbi.id,
                    reader_pe: reader.pe,
                })?
            };
            if tlbi.selection.requires_pe(tlbi.delivery, recipient) {
                limits.check(ResourceKind::DependencyEdges, pairs.len() as u64 + 1)?;
                pairs.push(TranslationScopePair {
                    invalidation: tlbi.id,
                    descriptor_start: start,
                });
            }
        }
    }
    Ok(pairs)
}

fn event_point(
    events: &[ObservationEvent],
    id: ObservationId,
    kind: ObservationKind,
    location: ObservationLocation,
) -> Option<ProgramPoint> {
    let event = events.get(id.0)?;
    if event.kind == kind && event.location == location && event.single_copy_atomic.is_none() {
        return event.point;
    }
    None
}

fn descriptor_point(events: &[ObservationEvent], id: ObservationId) -> Option<ProgramPoint> {
    let bytes = events.get(id.0..id.0.checked_add(DESCRIPTOR_BYTES)?)?;
    let ObservationLocation::Data(pa) = bytes[0].location else {
        return None;
    };
    if !pa.is_multiple_of(DESCRIPTOR_BYTES as u64) {
        return None;
    }
    let point = bytes[0].point?;
    for (offset, _) in bytes.iter().enumerate() {
        let member = ObservationId(id.0 + offset);
        if event_point(
            events,
            member,
            ObservationKind::TranslationTableRead,
            ObservationLocation::Data(pa + offset as u64),
        ) != Some(point)
        {
            return None;
        }
    }
    Some(point)
}

fn leaf(descriptor: ScopedDescriptorRead) -> TranslationEntry {
    TranslationEntry {
        security: SecurityState::NonSecure,
        regime: Regime::El1And0,
        stage: Stage::First,
        vmid: None,
        asid: descriptor.asid,
        ipa_space: SecurityState::NonSecure,
        input: CachedBlock::new(descriptor.virtual_address, 12).unwrap(),
        granule: Granule::K4,
        descriptor_width: DescriptorWidth::Bits64,
        level: 3,
        table: false,
        xs: descriptor.xs,
        stage2_write: false,
        gpt: None,
        gpc_controls_cached: false,
    }
}
