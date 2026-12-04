//! Granule protection information cached by PEs and System MMUs.
use architectura_core::{
    Aarch64DsbCompletionSet, Aarch64DsbMaintenance, Aarch64DsbState, FenceCompletion,
};

use super::{
    Address, CacheMutations, Delivery, EntrySelection, GptEntry, Granule, Operation, Recipient,
    TranslationCache,
};
use crate::arm64::tlbi::Broadcast;

/// The receiving PE's physical granule configuration for a GPT range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GptRecipientGranule {
    /// Use the PGS tags on the cached entries when the PE's control is unavailable.
    #[default]
    FromEntries,
    /// Effective PGS. None is a reserved configuration.
    Configured(Option<Granule>),
}

/// A GPC fault's dependency on the invalidated information.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GptFaultSource {
    Entry(GptEntry),
    ControlRegisters,
}

/// The two System MMU channels for reporting a granule protection fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GptFaultChannel {
    RootFaultRegister,
    EventQueue,
}

/// The latest point at which a report for invalidated GPT state may appear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GptFaultDeadline {
    IssuerDsb,
    CmdSyncAfterIssuerDsb,
}

/// A GPT invalidation broadcast received by an RME System MMU.
#[derive(Clone, Copy, Debug)]
pub struct GptSmmuInvalidation {
    selection: EntrySelection,
    granule: GptRecipientGranule,
}

impl EntrySelection {
    /// Resolve receipt by an RME System MMU. ROOT_IMPL and BGPTM in
    /// SMMU_ROOT_IDR0 advertise this path independently of BTM and PTM.
    pub fn receive_gpt_smmu(
        self,
        delivery: Delivery,
        topology: Recipient,
        root_idr0: u32,
    ) -> Option<GptSmmuInvalidation> {
        let is_received = matches!(self.operation, Operation::GptAll | Operation::GptRange)
            && !matches!(self.address, Address::None)
            && delivery.broadcast == Broadcast::OuterShareable
            && topology.outer_shareable
            && root_idr0 & 3 == 3
            && self.gpt_recipient_matches(topology.gpt_granule);
        is_received.then_some(GptSmmuInvalidation {
            selection: self,
            granule: topology.gpt_granule,
        })
    }

    pub(super) fn gpt_recipient_matches(self, granule: GptRecipientGranule) -> bool {
        self.operation != Operation::GptRange
            || match granule {
                GptRecipientGranule::FromEntries => true,
                GptRecipientGranule::Configured(pgs) => {
                    pgs.is_some() && self.context.gpt_granule == pgs
                }
            }
    }

    fn matches_gpt(self, entry: GptEntry, granule: GptRecipientGranule) -> bool {
        self.operation == Operation::GptAll
            || ((!self.last_level || !entry.table)
                && (granule != GptRecipientGranule::FromEntries
                    || self.context.gpt_granule == Some(entry.granule))
                && self.matches_address(entry.block))
    }

    pub(super) fn apply_gpt(
        self,
        granule: GptRecipientGranule,
        cache: &mut TranslationCache,
    ) -> CacheMutations {
        let all = self.operation == Operation::GptAll;
        let mut mutations = CacheMutations::default();
        if all {
            mutations.gpc_controls_invalidated = std::mem::take(&mut cache.gpc_controls_cached);
        }
        cache.translations.retain(|entry| {
            let matched = (all && entry.gpc_controls_cached)
                || entry.gpt.is_some_and(|gpt| self.matches_gpt(gpt, granule));
            mutations.translations_invalidated += usize::from(matched);
            !matched
        });
        cache.gpt.retain(|entry| {
            let matched = self.matches_gpt(*entry, granule);
            mutations.gpt_invalidated += usize::from(matched);
            !matched
        });
        mutations
    }
}

impl GptSmmuInvalidation {
    /// Apply to the SMMU's separate GPT cache and entries that combine
    /// translation information with GPT information.
    pub fn apply(self, cache: &mut TranslationCache) -> CacheMutations {
        self.selection.apply_gpt(self.granule, cache)
    }

    /// Whether a subsequent DSB on the issuing PE guarantees completion.
    /// TLBI by PA is an ordinary, outer-shareable maintenance operation.
    pub fn completes_at_dsb(self, fence: FenceCompletion, state: Aarch64DsbState) -> bool {
        matches!(fence,
            FenceCompletion::Aarch64DataSynchronization { maintenance: Aarch64DsbMaintenance::OuterShareable, xs }
                if xs.resolve(state) == Aarch64DsbCompletionSet::All)
    }

    /// Return the deadline for reports that arise from the invalidated
    /// GPT information. An Event that becomes observable is bounded by
    /// CMD_SYNC after the issuing PE's completing DSB.
    pub fn fault_deadline(
        self,
        source: GptFaultSource,
        channel: GptFaultChannel,
        fence: FenceCompletion,
        state: Aarch64DsbState,
    ) -> Option<GptFaultDeadline> {
        let covered = match source {
            GptFaultSource::Entry(entry) => self.selection.matches_gpt(entry, self.granule),
            GptFaultSource::ControlRegisters => self.selection.operation == Operation::GptAll,
        };
        (covered && self.completes_at_dsb(fence, state)).then_some(match channel {
            GptFaultChannel::RootFaultRegister => GptFaultDeadline::IssuerDsb,
            GptFaultChannel::EventQueue => GptFaultDeadline::CmdSyncAfterIssuerDsb,
        })
    }
}
