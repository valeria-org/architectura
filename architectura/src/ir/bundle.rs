use std::collections::{BTreeMap, BTreeSet};

use architectura_core::{
    AnnulRule, CompoundInstructionSpec, CompoundMemberRole, ControlGuard, ControlSchedule,
    ControlTransferInner, ControlTransferKind, DelaySlotCommitPolicy, DelaySlotDisposition,
    LinkTiming,
};

use crate::ir::{
    BlockId, EventId, EventOperation, EventSite, Function, FunctionError, Node, ValueId,
};

/// Stable identity of one instruction-local ordered execution bundle.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct OrderedBundleId(pub u32);

/// Stable identity of one member within a bundle.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BundleMemberId {
    pub bundle: OrderedBundleId,
    pub local: u16,
}

/// Fragment containing one decoded instruction member.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BundleMemberSite {
    pub block: BlockId,
    pub fragment: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BundleMemberRole {
    Head,
    DelaySlot { index: u8 },
    CompoundPart { role: CompoundMemberRole },
}

/// Visibility policy of an ordered bundle's architectural checkpoint.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BundleCommitPolicy {
    /// Each decoded instruction member commits independently.
    PerMember,
    /// One checkpoint commits the complete bundle immediately before its final
    /// continuation transfer.
    WithFinalTransfer,
}

impl From<DelaySlotCommitPolicy> for BundleCommitPolicy {
    fn from(policy: DelaySlotCommitPolicy) -> Self {
        match policy {
            DelaySlotCommitPolicy::PerInstruction => Self::PerMember,
            DelaySlotCommitPolicy::WithTransfer => Self::WithFinalTransfer,
        }
    }
}

/// Relation between the captured head predicate and execution of a member.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BundleGuardRelation {
    Always,
    PredicateTrue,
}

/// Timing of a control instruction's architectural link-state update.
///
/// Delayed branches use [`Self::NotApplicable`]. Scheduled calls retain the
/// core link timing exactly as [`Self::BeforeMembers`] or
/// [`Self::AfterMembers`]. [`Self::Unknown`] is reserved for imported or legacy
/// data whose timing has not been proven; canonical bundle validation will not
/// accept it in place of an architecturally declared timing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BundleLinkStateTiming {
    NotApplicable,
    BeforeMembers,
    AfterMembers,
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BundlePredicateCapture {
    /// Stable event producing `value` before any delay-slot member executes.
    pub site: EventSite,
    pub value: ValueId,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OrderedBundleMember {
    pub id: BundleMemberId,
    pub order: u16,
    pub role: BundleMemberRole,
    pub site: BundleMemberSite,
    pub source_address: u64,
    pub guard: BundleGuardRelation,
    /// Complete ordered list of member events, including pure definitions and
    /// (for the final member) the terminal control record. Unlike `site`, this
    /// list can partition one decoded instruction into multiple compound
    /// phases without manufacturing fragment identities.
    pub events: Vec<EventSite>,
    /// Complete ordered list of architectural member effects. Typed metadata
    /// markers are intentionally excluded even though optimizers retain them.
    pub effect_events: Vec<EventSite>,
    /// Complete ordered list of potentially-faulting member events.
    pub fault_events: Vec<EventSite>,
    /// Member-local checkpoint. No member effect may follow it.
    pub checkpoint: Option<EventSite>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum OrderedBundleContract {
    Delayed {
        /// Captured branch predicate. Scheduled calls have no predicate.
        predicate: Option<BundlePredicateCapture>,
        annul: AnnulRule,
        link_state_timing: BundleLinkStateTiming,
    },
    /// Execute-once phases of one non-delay compound instruction.
    Compound,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OrderedBundle {
    pub id: OrderedBundleId,
    pub members: Vec<OrderedBundleMember>,
    pub contract: OrderedBundleContract,
    pub commit_policy: BundleCommitPolicy,
    /// Final checkpoint after the last member and before transfer.
    pub commit: EventSite,
    /// The head fragment's terminal branch capture. The CFG applies this one
    /// logical transfer only after every applicable member has completed.
    pub final_transfer: EventSite,
}

impl OrderedBundle {
    pub const fn predicate(&self) -> Option<BundlePredicateCapture> {
        match self.contract {
            OrderedBundleContract::Delayed { predicate, .. } => predicate,
            OrderedBundleContract::Compound => None,
        }
    }

    pub const fn annul(&self) -> Option<AnnulRule> {
        match self.contract {
            OrderedBundleContract::Delayed { annul, .. } => Some(annul),
            OrderedBundleContract::Compound => None,
        }
    }

    pub const fn link_state_timing(&self) -> Option<BundleLinkStateTiming> {
        match self.contract {
            OrderedBundleContract::Delayed {
                link_state_timing, ..
            } => Some(link_state_timing),
            OrderedBundleContract::Compound => None,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum OrderedBundleError {
    IdMismatch {
        key: OrderedBundleId,
        stored: OrderedBundleId,
    },
    MissingMembers,
    DuplicateMemberId(BundleMemberId),
    DuplicateMemberSite(BundleMemberSite),
    MembersOutOfOrder,
    MemberIdentityOrderMismatch(BundleMemberId),
    MissingHead,
    DuplicateHead,
    InvalidRoleOrder(BundleMemberId),
    InvalidMemberSite(BundleMemberSite),
    SourceAddressMismatch {
        member: BundleMemberId,
        expected: u64,
        actual: Option<u64>,
    },
    InvalidPredicateSite(EventSite),
    PredicateValueNotProduced {
        site: EventSite,
        value: ValueId,
    },
    PredicateDoesNotMatchHead,
    UnexpectedPredicate,
    InvalidFinalTransfer(EventSite),
    HeadIsNotDelayedBranch,
    DelayMemberTransfers(BundleMemberId),
    DelayCountMismatch {
        declared: u8,
        members: usize,
    },
    AnnulMismatch,
    LinkStateTimingMismatch,
    CommitPolicyMismatch,
    UnsupportedAnnulRule,
    IncompatibleGuard(BundleMemberId),
    MemberEventsMismatch(BundleMemberId),
    InvalidMemberEvent {
        member: BundleMemberId,
        event: EventSite,
    },
    DuplicateMemberEvent(EventSite),
    CompoundEventPartitionMismatch,
    CompoundMemberSiteMismatch(BundleMemberId),
    CompoundMemberRoleMismatch(BundleMemberId),
    CompoundControlIsDelayed,
    CompoundFinalTransferMismatch,
    EffectEventsMismatch(BundleMemberId),
    FaultEventsMismatch(BundleMemberId),
    MultipleCheckpoints(BundleMemberId),
    CheckpointMismatch(BundleMemberId),
    EffectAfterCheckpoint {
        member: BundleMemberId,
        event: EventSite,
    },
    FinalCommitMismatch,
}

#[derive(Clone)]
struct MemberSnapshot {
    events: Vec<EventSite>,
    effects: Vec<EventSite>,
    faults: Vec<EventSite>,
    checkpoint: Option<EventSite>,
}

impl Function {
    pub fn ordered_bundles(&self) -> &BTreeMap<OrderedBundleId, OrderedBundle> {
        &self.bundles
    }

    pub fn ordered_bundle(&self, id: OrderedBundleId) -> Option<&OrderedBundle> {
        self.bundles.get(&id)
    }

    pub fn insert_ordered_bundle(&mut self, bundle: OrderedBundle) -> Option<OrderedBundle> {
        self.completion = crate::ir::Completion::Incomplete;
        self.bundles.insert(bundle.id, bundle)
    }

    /// Attach and validate the ordered metadata for one delayed transfer.
    ///
    /// All member fragments, checkpoints, predicate producers, and control
    /// contracts are checked before the bundle is installed.
    pub fn attach_delay_slot_bundle(
        &mut self,
        id: OrderedBundleId,
        sites: Vec<BundleMemberSite>,
        predicate_value: Option<ValueId>,
        annul: AnnulRule,
        link_state_timing: BundleLinkStateTiming,
        commit_policy: DelaySlotCommitPolicy,
    ) -> Result<(), FunctionError> {
        let mut members = Vec::with_capacity(sites.len());
        for (order, site) in sites.into_iter().enumerate() {
            let order = u16::try_from(order).map_err(|_| FunctionError::InvalidOrderedBundle {
                bundle: id,
                source: Box::new(OrderedBundleError::MembersOutOfOrder),
            })?;
            let source_address = self
                .blocks
                .get(&site.block)
                .and_then(|block| block.fragments.get(site.fragment))
                .and_then(|fragment| fragment.source_address)
                .ok_or(FunctionError::InvalidOrderedBundle {
                    bundle: id,
                    source: Box::new(OrderedBundleError::InvalidMemberSite(site)),
                })?;
            let role = if order == 0 {
                BundleMemberRole::Head
            } else {
                BundleMemberRole::DelaySlot {
                    index: u8::try_from(order - 1).map_err(|_| {
                        FunctionError::InvalidOrderedBundle {
                            bundle: id,
                            source: Box::new(OrderedBundleError::MembersOutOfOrder),
                        }
                    })?,
                }
            };
            let guard = match role {
                BundleMemberRole::Head => BundleGuardRelation::Always,
                BundleMemberRole::DelaySlot { .. }
                    if matches!(annul, AnnulRule::AnnulIfNotTaken) =>
                {
                    BundleGuardRelation::PredicateTrue
                }
                BundleMemberRole::DelaySlot { .. } => BundleGuardRelation::Always,
                BundleMemberRole::CompoundPart { .. } => {
                    unreachable!("delay-slot attachment cannot create a compound role")
                }
            };
            let member_id = BundleMemberId {
                bundle: id,
                local: order,
            };
            let snapshot = snapshot_member(self, member_id, site, None)?;
            members.push(OrderedBundleMember {
                id: member_id,
                order,
                role,
                site,
                source_address,
                guard,
                events: snapshot.events,
                effect_events: snapshot.effects,
                fault_events: snapshot.faults,
                checkpoint: snapshot.checkpoint,
            });
        }
        let head = members.first().ok_or(FunctionError::InvalidOrderedBundle {
            bundle: id,
            source: Box::new(OrderedBundleError::MissingMembers),
        })?;
        let predicate = predicate_value
            .map(|value| {
                let site = find_value_producer(self, head.site, value).ok_or(
                    FunctionError::InvalidOrderedBundle {
                        bundle: id,
                        source: Box::new(OrderedBundleError::PredicateValueNotProduced {
                            site: EventSite {
                                block: head.site.block,
                                fragment: head.site.fragment,
                                event: EventId::TERMINAL,
                            },
                            value,
                        }),
                    },
                )?;
                Ok(BundlePredicateCapture { site, value })
            })
            .transpose()?;
        let commit = members.last().and_then(|member| member.checkpoint).ok_or(
            FunctionError::InvalidOrderedBundle {
                bundle: id,
                source: Box::new(OrderedBundleError::FinalCommitMismatch),
            },
        )?;
        let final_transfer = EventSite {
            block: head.site.block,
            fragment: head.site.fragment,
            event: EventId::TERMINAL,
        };
        let bundle = OrderedBundle {
            id,
            members,
            contract: OrderedBundleContract::Delayed {
                predicate,
                annul,
                link_state_timing,
            },
            commit_policy: commit_policy.into(),
            commit,
            final_transfer,
        };
        validate_bundle(self, id, &bundle).map_err(|source| {
            FunctionError::InvalidOrderedBundle {
                bundle: id,
                source: Box::new(source),
            }
        })?;
        self.completion = crate::ir::Completion::Incomplete;
        for member in &bundle.members {
            self.blocks
                .get_mut(&member.site.block)
                .expect("bundle member block was validated")
                .fragments[member.site.fragment]
                .mark_bundle_member_origin(member.id);
        }
        self.bundles.insert(id, bundle);
        Ok(())
    }

    pub(crate) fn attach_compound_bundle(
        &mut self,
        id: OrderedBundleId,
        site: BundleMemberSite,
        spec: &CompoundInstructionSpec,
    ) -> Result<(), FunctionError> {
        let fragment = self
            .blocks
            .get(&site.block)
            .and_then(|block| block.fragments.get(site.fragment))
            .ok_or(FunctionError::InvalidOrderedBundle {
                bundle: id,
                source: Box::new(OrderedBundleError::InvalidMemberSite(site)),
            })?;
        let source_address =
            fragment
                .source_address
                .ok_or(FunctionError::InvalidOrderedBundle {
                    bundle: id,
                    source: Box::new(OrderedBundleError::InvalidMemberSite(site)),
                })?;
        let mut partitions = vec![Vec::new(); spec.members.len()];
        for event in fragment.events() {
            let event_site = EventSite {
                block: site.block,
                fragment: site.fragment,
                event: event.identity.id,
            };
            let member_index = fragment
                .origin_graph()
                .semantic_site(event.origin)
                .map_err(|_| FunctionError::InvalidOrderedBundle {
                    bundle: id,
                    source: Box::new(OrderedBundleError::CompoundEventPartitionMismatch),
                })?
                .and_then(|semantic_site| {
                    semantic_site
                        .path()
                        .iter()
                        .find_map(|element| match element {
                            architectura_core::SemanticPathElement::Op(index) => Some(*index),
                            _ => None,
                        })
                })
                .and_then(|op| {
                    spec.members
                        .iter()
                        .position(|member| member.first_op <= op && op <= member.last_op)
                })
                // Driver-inserted final checkpoints deliberately have no
                // authored micro-op site and belong to the completion member.
                .or_else(|| {
                    matches!(event.operation, EventOperation::Node(Node::Commit))
                        .then_some(spec.members.len().saturating_sub(1))
                })
                .ok_or(FunctionError::InvalidOrderedBundle {
                    bundle: id,
                    source: Box::new(OrderedBundleError::CompoundEventPartitionMismatch),
                })?;
            partitions[member_index].push(event_site);
        }

        let mut members = Vec::with_capacity(spec.members.len());
        for (order, (part, events)) in spec.members.iter().copied().zip(partitions).enumerate() {
            let order = u16::try_from(order).map_err(|_| FunctionError::InvalidOrderedBundle {
                bundle: id,
                source: Box::new(OrderedBundleError::MembersOutOfOrder),
            })?;
            let member_id = BundleMemberId {
                bundle: id,
                local: order,
            };
            let snapshot = snapshot_member(self, member_id, site, Some(&events))?;
            members.push(OrderedBundleMember {
                id: member_id,
                order,
                role: BundleMemberRole::CompoundPart { role: part.role },
                site,
                source_address,
                guard: BundleGuardRelation::Always,
                events: snapshot.events,
                effect_events: snapshot.effects,
                fault_events: snapshot.faults,
                checkpoint: snapshot.checkpoint,
            });
        }
        let final_member = members.last().ok_or(FunctionError::InvalidOrderedBundle {
            bundle: id,
            source: Box::new(OrderedBundleError::MissingMembers),
        })?;
        let commit = final_member
            .checkpoint
            .ok_or(FunctionError::InvalidOrderedBundle {
                bundle: id,
                source: Box::new(OrderedBundleError::FinalCommitMismatch),
            })?;
        let final_transfer = EventSite {
            block: site.block,
            fragment: site.fragment,
            event: EventId::TERMINAL,
        };
        let bundle = OrderedBundle {
            id,
            members,
            contract: OrderedBundleContract::Compound,
            commit_policy: BundleCommitPolicy::WithFinalTransfer,
            commit,
            final_transfer,
        };
        validate_bundle(self, id, &bundle).map_err(|source| {
            FunctionError::InvalidOrderedBundle {
                bundle: id,
                source: Box::new(source),
            }
        })?;
        for member in &bundle.members {
            self.blocks
                .get_mut(&member.site.block)
                .expect("compound bundle member block was validated")
                .fragments[member.site.fragment]
                .mark_bundle_member_events(member.id, &member.events);
        }
        self.bundles.insert(id, bundle);
        Ok(())
    }

    pub(crate) fn validate_ordered_bundles(&self) -> Result<(), FunctionError> {
        for (&key, bundle) in &self.bundles {
            validate_bundle(self, key, bundle).map_err(|source| {
                FunctionError::InvalidOrderedBundle {
                    bundle: key,
                    source: Box::new(source),
                }
            })?;
        }
        Ok(())
    }

    /// Recompute derived event lists after stable-ID-preserving node rewrites.
    pub(crate) fn refresh_ordered_bundles(&mut self) -> Result<(), FunctionError> {
        let ids: Vec<_> = self.bundles.keys().copied().collect();
        for id in ids {
            let mut bundle = self.bundles[&id].clone();
            for member in &mut bundle.members {
                let snapshot = match bundle.contract {
                    OrderedBundleContract::Delayed { .. } => {
                        snapshot_member(self, member.id, member.site, None)?
                    }
                    OrderedBundleContract::Compound => {
                        let events = member_events_from_origins(self, member.id, member.site)?;
                        snapshot_member(self, member.id, member.site, Some(&events))?
                    }
                };
                member.events = snapshot.events;
                member.effect_events = snapshot.effects;
                member.fault_events = snapshot.faults;
                member.checkpoint = snapshot.checkpoint;
            }
            let head = bundle
                .members
                .first()
                .ok_or(FunctionError::InvalidOrderedBundle {
                    bundle: id,
                    source: Box::new(OrderedBundleError::MissingMembers),
                })?;
            if let OrderedBundleContract::Delayed {
                predicate: Some(predicate),
                ..
            } = &mut bundle.contract
            {
                predicate.site = find_value_producer(self, head.site, predicate.value).ok_or(
                    FunctionError::InvalidOrderedBundle {
                        bundle: id,
                        source: Box::new(OrderedBundleError::PredicateValueNotProduced {
                            site: predicate.site,
                            value: predicate.value,
                        }),
                    },
                )?;
            }
            bundle.commit = bundle
                .members
                .last()
                .and_then(|member| member.checkpoint)
                .ok_or(FunctionError::InvalidOrderedBundle {
                    bundle: id,
                    source: Box::new(OrderedBundleError::FinalCommitMismatch),
                })?;
            validate_bundle(self, id, &bundle).map_err(|source| {
                FunctionError::InvalidOrderedBundle {
                    bundle: id,
                    source: Box::new(source),
                }
            })?;
            self.bundles.insert(id, bundle);
        }
        Ok(())
    }

    pub(crate) fn prune_ordered_bundles_with_missing_members(&mut self) {
        self.bundles.retain(|_, bundle| {
            bundle.members.iter().all(|member| {
                self.blocks
                    .get(&member.site.block)
                    .is_some_and(|block| member.site.fragment < block.fragments.len())
            })
        });
    }

    pub(crate) fn remap_ordered_bundle_block(
        &mut self,
        from: BlockId,
        to: BlockId,
        fragment_offset: usize,
    ) {
        let remap_event = |site: &mut EventSite| {
            if site.block == from {
                site.block = to;
                site.fragment += fragment_offset;
            }
        };
        for bundle in self.bundles.values_mut() {
            for member in &mut bundle.members {
                if member.site.block == from {
                    member.site.block = to;
                    member.site.fragment += fragment_offset;
                }
                for site in &mut member.events {
                    remap_event(site);
                }
                for site in &mut member.effect_events {
                    remap_event(site);
                }
                for site in &mut member.fault_events {
                    remap_event(site);
                }
                if let Some(site) = &mut member.checkpoint {
                    remap_event(site);
                }
            }
            if let OrderedBundleContract::Delayed {
                predicate: Some(predicate),
                ..
            } = &mut bundle.contract
            {
                remap_event(&mut predicate.site);
            }
            remap_event(&mut bundle.commit);
            remap_event(&mut bundle.final_transfer);
        }
    }
}

fn validate_bundle(
    function: &Function,
    key: OrderedBundleId,
    bundle: &OrderedBundle,
) -> Result<(), OrderedBundleError> {
    if key != bundle.id {
        return Err(OrderedBundleError::IdMismatch {
            key,
            stored: bundle.id,
        });
    }
    if bundle.members.is_empty() {
        return Err(OrderedBundleError::MissingMembers);
    }
    let mut ids = BTreeSet::new();
    let mut sites = BTreeSet::new();
    let mut all_member_events = BTreeSet::new();
    let mut compound_roles = BTreeSet::new();
    let mut head_count = 0;
    for (expected_order, member) in bundle.members.iter().enumerate() {
        if usize::from(member.order) != expected_order {
            return Err(OrderedBundleError::MembersOutOfOrder);
        }
        if !ids.insert(member.id) {
            return Err(OrderedBundleError::DuplicateMemberId(member.id));
        }
        if member.id.bundle != bundle.id || member.id.local != member.order {
            return Err(OrderedBundleError::MemberIdentityOrderMismatch(member.id));
        }
        if !sites.insert(member.site)
            && matches!(bundle.contract, OrderedBundleContract::Delayed { .. })
        {
            return Err(OrderedBundleError::DuplicateMemberSite(member.site));
        }
        match (&bundle.contract, member.role) {
            (OrderedBundleContract::Delayed { .. }, BundleMemberRole::Head) => {
                head_count += 1;
                if member.order != 0 {
                    return Err(OrderedBundleError::InvalidRoleOrder(member.id));
                }
            }
            (OrderedBundleContract::Delayed { .. }, BundleMemberRole::DelaySlot { index }) => {
                if member.order == 0 || u16::from(index) + 1 != member.order {
                    return Err(OrderedBundleError::InvalidRoleOrder(member.id));
                }
            }
            (OrderedBundleContract::Compound, BundleMemberRole::CompoundPart { role }) => {
                if !compound_roles.insert(role) {
                    return Err(OrderedBundleError::CompoundMemberRoleMismatch(member.id));
                }
                if matches!(role, CompoundMemberRole::Completion)
                    != (expected_order + 1 == bundle.members.len())
                {
                    return Err(OrderedBundleError::CompoundMemberRoleMismatch(member.id));
                }
            }
            _ => return Err(OrderedBundleError::CompoundMemberRoleMismatch(member.id)),
        }
        let fragment = function
            .blocks
            .get(&member.site.block)
            .and_then(|block| block.fragments.get(member.site.fragment))
            .ok_or(OrderedBundleError::InvalidMemberSite(member.site))?;
        if fragment.source_address != Some(member.source_address) {
            return Err(OrderedBundleError::SourceAddressMismatch {
                member: member.id,
                expected: member.source_address,
                actual: fragment.source_address,
            });
        }
        for &event in &member.events {
            if !all_member_events.insert(event) {
                return Err(OrderedBundleError::DuplicateMemberEvent(event));
            }
        }
        let snapshot = snapshot_member(function, member.id, member.site, Some(&member.events))
            .map_err(|error| {
                if let FunctionError::InvalidOrderedBundle { source, .. } = error {
                    *source
                } else {
                    OrderedBundleError::InvalidMemberSite(member.site)
                }
            })?;
        if member.events != snapshot.events {
            return Err(OrderedBundleError::MemberEventsMismatch(member.id));
        }
        if matches!(bundle.contract, OrderedBundleContract::Delayed { .. }) {
            let whole =
                snapshot_member(function, member.id, member.site, None).map_err(|error| {
                    if let FunctionError::InvalidOrderedBundle { source, .. } = error {
                        *source
                    } else {
                        OrderedBundleError::InvalidMemberSite(member.site)
                    }
                })?;
            if member.events != whole.events {
                return Err(OrderedBundleError::MemberEventsMismatch(member.id));
            }
        }
        if member.effect_events != snapshot.effects {
            return Err(OrderedBundleError::EffectEventsMismatch(member.id));
        }
        if member.fault_events != snapshot.faults {
            return Err(OrderedBundleError::FaultEventsMismatch(member.id));
        }
        if member.checkpoint != snapshot.checkpoint {
            return Err(OrderedBundleError::CheckpointMismatch(member.id));
        }
    }
    if matches!(bundle.contract, OrderedBundleContract::Compound) {
        return validate_compound_bundle(function, bundle);
    }
    match head_count {
        0 => return Err(OrderedBundleError::MissingHead),
        1 => {}
        _ => return Err(OrderedBundleError::DuplicateHead),
    }

    let OrderedBundleContract::Delayed {
        predicate: bundle_predicate,
        annul: bundle_annul,
        link_state_timing: bundle_link_state_timing,
    } = bundle.contract
    else {
        unreachable!("compound bundles returned above")
    };

    let head = &bundle.members[0];
    let head_fragment = &function.blocks[&head.site.block].fragments[head.site.fragment];
    let (delay_slots, annul, predicate_value, link_state_timing, commit_policy) =
        match head_fragment.control.inner() {
            ControlTransferInner::Edges(edges)
                if head_fragment.control.kind() == ControlTransferKind::Branch =>
            {
                let [taken, not_taken] = edges.successors() else {
                    return Err(OrderedBundleError::HeadIsNotDelayedBranch);
                };
                let condition = match (taken.guard(), not_taken.guard()) {
                    (ControlGuard::When(taken), ControlGuard::Unless(not_taken))
                        if taken == not_taken =>
                    {
                        *taken
                    }
                    _ => return Err(OrderedBundleError::HeadIsNotDelayedBranch),
                };
                match (taken.schedule(), not_taken.schedule()) {
                    (
                        ControlSchedule::AfterDelaySlots {
                            count: taken_count,
                            disposition: taken_disposition,
                            commits: taken_commits,
                        },
                        ControlSchedule::AfterDelaySlots {
                            count: not_taken_count,
                            disposition: not_taken_disposition,
                            commits: not_taken_commits,
                        },
                    ) if taken_count == not_taken_count && taken_commits == not_taken_commits => {
                        let annul = match (taken_disposition, not_taken_disposition) {
                            (DelaySlotDisposition::Execute, DelaySlotDisposition::Execute) => {
                                AnnulRule::None
                            }
                            (DelaySlotDisposition::Execute, DelaySlotDisposition::Annul) => {
                                AnnulRule::AnnulIfNotTaken
                            }
                            (DelaySlotDisposition::Annul, DelaySlotDisposition::Execute)
                            | (DelaySlotDisposition::Annul, DelaySlotDisposition::Annul) => {
                                return Err(OrderedBundleError::UnsupportedAnnulRule);
                            }
                        };
                        (
                            taken_count.get(),
                            annul,
                            Some(condition),
                            BundleLinkStateTiming::NotApplicable,
                            taken_commits,
                        )
                    }
                    _ => return Err(OrderedBundleError::HeadIsNotDelayedBranch),
                }
            }
            ControlTransferInner::Call(call) => match call.target().schedule() {
                ControlSchedule::AfterDelaySlots {
                    count,
                    disposition: DelaySlotDisposition::Execute,
                    commits,
                } => {
                    let link_state_timing = match call.link().timing() {
                        LinkTiming::BeforeDelaySlots => BundleLinkStateTiming::BeforeMembers,
                        LinkTiming::AfterDelaySlots => BundleLinkStateTiming::AfterMembers,
                        LinkTiming::BeforeTransfer => {
                            return Err(OrderedBundleError::HeadIsNotDelayedBranch)
                        }
                    };
                    (
                        count.get(),
                        AnnulRule::None,
                        None,
                        link_state_timing,
                        commits,
                    )
                }
                _ => return Err(OrderedBundleError::HeadIsNotDelayedBranch),
            },
            _ => return Err(OrderedBundleError::HeadIsNotDelayedBranch),
        };
    if delay_slots == 0 {
        return Err(OrderedBundleError::HeadIsNotDelayedBranch);
    }
    if usize::from(delay_slots) + 1 != bundle.members.len() {
        return Err(OrderedBundleError::DelayCountMismatch {
            declared: delay_slots,
            members: bundle.members.len() - 1,
        });
    }
    if annul != bundle_annul {
        return Err(OrderedBundleError::AnnulMismatch);
    }
    if link_state_timing != bundle_link_state_timing {
        return Err(OrderedBundleError::LinkStateTimingMismatch);
    }
    if BundleCommitPolicy::from(commit_policy) != bundle.commit_policy {
        return Err(OrderedBundleError::CommitPolicyMismatch);
    }
    match (predicate_value, bundle_predicate) {
        (None, None) => {}
        (None, Some(_)) => return Err(OrderedBundleError::UnexpectedPredicate),
        (Some(_), None) => return Err(OrderedBundleError::PredicateDoesNotMatchHead),
        (Some(expected), Some(predicate)) => {
            if expected != predicate.value {
                return Err(OrderedBundleError::PredicateDoesNotMatchHead);
            }
            if predicate.site.block != head.site.block
                || predicate.site.fragment != head.site.fragment
                || predicate.site.event == EventId::TERMINAL
            {
                return Err(OrderedBundleError::InvalidPredicateSite(predicate.site));
            }
            let predicate_event = function
                .resolve_event(predicate.site)
                .ok_or(OrderedBundleError::InvalidPredicateSite(predicate.site))?;
            let EventOperation::Node(predicate_node) = predicate_event.operation else {
                return Err(OrderedBundleError::InvalidPredicateSite(predicate.site));
            };
            if !predicate_node.outputs().contains(&predicate.value) {
                return Err(OrderedBundleError::PredicateValueNotProduced {
                    site: predicate.site,
                    value: predicate.value,
                });
            }
        }
    }

    let expected_transfer = EventSite {
        block: head.site.block,
        fragment: head.site.fragment,
        event: EventId::TERMINAL,
    };
    if bundle.final_transfer != expected_transfer
        || function.resolve_event(bundle.final_transfer).is_none()
    {
        return Err(OrderedBundleError::InvalidFinalTransfer(
            bundle.final_transfer,
        ));
    }
    for member in bundle.members.iter().skip(1) {
        let fragment = &function.blocks[&member.site.block].fragments[member.site.fragment];
        if fragment.control.kind() != ControlTransferKind::Fallthrough {
            return Err(OrderedBundleError::DelayMemberTransfers(member.id));
        }
    }

    match bundle_annul {
        AnnulRule::None => {
            for member in &bundle.members {
                if member.guard != BundleGuardRelation::Always {
                    return Err(OrderedBundleError::IncompatibleGuard(member.id));
                }
            }
        }
        AnnulRule::AnnulIfNotTaken => {
            if head.guard != BundleGuardRelation::Always {
                return Err(OrderedBundleError::IncompatibleGuard(head.id));
            }
            for member in bundle.members.iter().skip(1) {
                if member.guard != BundleGuardRelation::PredicateTrue {
                    return Err(OrderedBundleError::IncompatibleGuard(member.id));
                }
            }
        }
        _ => return Err(OrderedBundleError::UnsupportedAnnulRule),
    }

    let final_member = bundle
        .members
        .last()
        .expect("members were checked non-empty");
    if final_member.checkpoint != Some(bundle.commit) {
        return Err(OrderedBundleError::FinalCommitMismatch);
    }
    Ok(())
}

fn validate_compound_bundle(
    function: &Function,
    bundle: &OrderedBundle,
) -> Result<(), OrderedBundleError> {
    if bundle.commit_policy != BundleCommitPolicy::WithFinalTransfer {
        return Err(OrderedBundleError::CommitPolicyMismatch);
    }
    let site = bundle.members[0].site;
    let fragment = &function.blocks[&site.block].fragments[site.fragment];
    let expected_events = fragment
        .events()
        .map(|event| EventSite {
            block: site.block,
            fragment: site.fragment,
            event: event.identity.id,
        })
        .collect::<Vec<_>>();
    let mut actual_events = Vec::new();
    for (index, member) in bundle.members.iter().enumerate() {
        if member.site != site {
            return Err(OrderedBundleError::CompoundMemberSiteMismatch(member.id));
        }
        if member.guard != BundleGuardRelation::Always {
            return Err(OrderedBundleError::IncompatibleGuard(member.id));
        }
        if index + 1 == bundle.members.len() {
            if !matches!(
                member.role,
                BundleMemberRole::CompoundPart {
                    role: CompoundMemberRole::Completion
                }
            ) {
                return Err(OrderedBundleError::CompoundMemberRoleMismatch(member.id));
            }
        } else if member.checkpoint.is_some() {
            return Err(OrderedBundleError::CheckpointMismatch(member.id));
        }
        actual_events.extend_from_slice(&member.events);
    }
    if actual_events != expected_events {
        return Err(OrderedBundleError::CompoundEventPartitionMismatch);
    }

    let final_member = bundle
        .members
        .last()
        .expect("compound bundle members were checked non-empty");
    if final_member.checkpoint != Some(bundle.commit) {
        return Err(OrderedBundleError::FinalCommitMismatch);
    }
    let expected_transfer = EventSite {
        block: site.block,
        fragment: site.fragment,
        event: EventId::TERMINAL,
    };
    if bundle.final_transfer != expected_transfer
        || final_member.events.last() != Some(&expected_transfer)
        || function.resolve_event(expected_transfer).is_none()
    {
        return Err(OrderedBundleError::CompoundFinalTransferMismatch);
    }
    let has_delay = match fragment.control.inner() {
        ControlTransferInner::Edges(edges) => edges.successors().iter().any(|successor| {
            matches!(
                successor.schedule(),
                ControlSchedule::AfterDelaySlots { .. }
            )
        }),
        ControlTransferInner::Call(call) => {
            matches!(
                call.target().schedule(),
                ControlSchedule::AfterDelaySlots { .. }
            )
        }
        _ => false,
    };
    if has_delay {
        return Err(OrderedBundleError::CompoundControlIsDelayed);
    }
    Ok(())
}

fn snapshot_member(
    function: &Function,
    member: BundleMemberId,
    site: BundleMemberSite,
    selected_events: Option<&[EventSite]>,
) -> Result<MemberSnapshot, FunctionError> {
    let bundle = member.bundle;
    let fragment = function
        .blocks
        .get(&site.block)
        .and_then(|block| block.fragments.get(site.fragment))
        .ok_or(FunctionError::InvalidOrderedBundle {
            bundle,
            source: Box::new(OrderedBundleError::InvalidMemberSite(site)),
        })?;
    let events = selected_events.map_or_else(
        || {
            fragment
                .events()
                .map(|event| EventSite {
                    block: site.block,
                    fragment: site.fragment,
                    event: event.identity.id,
                })
                .collect::<Vec<_>>()
        },
        <[EventSite]>::to_vec,
    );
    let mut seen = BTreeSet::new();
    let mut previous_ordinal = None;
    for event in &events {
        if event.block != site.block || event.fragment != site.fragment {
            return Err(FunctionError::InvalidOrderedBundle {
                bundle,
                source: Box::new(OrderedBundleError::InvalidMemberEvent {
                    member,
                    event: *event,
                }),
            });
        }
        let Some(resolved) = fragment.event(event.event) else {
            return Err(FunctionError::InvalidOrderedBundle {
                bundle,
                source: Box::new(OrderedBundleError::InvalidMemberEvent {
                    member,
                    event: *event,
                }),
            });
        };
        if !seen.insert(event.event)
            || previous_ordinal.is_some_and(|previous| previous >= resolved.identity.ordinal)
        {
            return Err(FunctionError::InvalidOrderedBundle {
                bundle,
                source: Box::new(OrderedBundleError::MemberEventsMismatch(member)),
            });
        }
        previous_ordinal = Some(resolved.identity.ordinal);
    }

    let mut effects = Vec::new();
    let mut faults = Vec::new();
    let mut checkpoints = Vec::new();
    for event_site in &events {
        let event = fragment
            .event(event_site.event)
            .expect("selected member event was validated");
        match event.operation {
            EventOperation::Node(node) => {
                if !node.is_removable_pure()
                    && !matches!(
                        node,
                        Node::IndexedRegisterRead { .. } | Node::IndexedRegisterWrite { .. }
                    )
                {
                    effects.push(*event_site);
                }
                if matches!(node, Node::Commit) {
                    checkpoints.push(*event_site);
                }
            }
            EventOperation::Terminal(_) => {}
        }
        if event.operation.may_fault() {
            faults.push(*event_site);
        }
    }
    if checkpoints.len() > 1 {
        return Err(FunctionError::InvalidOrderedBundle {
            bundle,
            source: Box::new(OrderedBundleError::MultipleCheckpoints(member)),
        });
    }
    let checkpoint = checkpoints.first().copied();
    if let Some(checkpoint) = checkpoint {
        let checkpoint_ordinal = fragment
            .event(checkpoint.event)
            .expect("checkpoint belongs to the fragment")
            .identity
            .ordinal;
        if let Some(&event) = effects.iter().find(|event| {
            fragment
                .event(event.event)
                .expect("effect belongs to the fragment")
                .identity
                .ordinal
                > checkpoint_ordinal
        }) {
            return Err(FunctionError::InvalidOrderedBundle {
                bundle,
                source: Box::new(OrderedBundleError::EffectAfterCheckpoint { member, event }),
            });
        }
    }
    Ok(MemberSnapshot {
        events,
        effects,
        faults,
        checkpoint,
    })
}

fn member_events_from_origins(
    function: &Function,
    member: BundleMemberId,
    site: BundleMemberSite,
) -> Result<Vec<EventSite>, FunctionError> {
    let fragment = function
        .blocks
        .get(&site.block)
        .and_then(|block| block.fragments.get(site.fragment))
        .ok_or(FunctionError::InvalidOrderedBundle {
            bundle: member.bundle,
            source: Box::new(OrderedBundleError::InvalidMemberSite(site)),
        })?;
    let mut events = Vec::new();
    for event in fragment.events() {
        let belongs = fragment
            .origin_graph()
            .has_bundle_member(event.origin, member)
            .map_err(|_| FunctionError::InvalidOrderedBundle {
                bundle: member.bundle,
                source: Box::new(OrderedBundleError::MemberEventsMismatch(member)),
            })?;
        if belongs {
            events.push(EventSite {
                block: site.block,
                fragment: site.fragment,
                event: event.identity.id,
            });
        }
    }
    Ok(events)
}

fn find_value_producer(
    function: &Function,
    site: BundleMemberSite,
    value: ValueId,
) -> Option<EventSite> {
    let fragment = function
        .blocks
        .get(&site.block)?
        .fragments
        .get(site.fragment)?;
    fragment.nodes_with_ids().find_map(|(event, node)| {
        node.outputs().contains(&value).then_some(EventSite {
            block: site.block,
            fragment: site.fragment,
            event,
        })
    })
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{
        AnnulRule, BinOp, ControlEffect, ControlLink, ControlLinkValue, ControlSchedule,
        ControlTarget, ControlTransfer, DecodeTransitionIntent, DelaySlotCommitPolicy,
        DelaySlotDisposition, FaultKind, IndexedRegisterBank, IrEmitter, LinkTiming, RegisterDesc,
        RegisterId, ResourceLimits, SemanticFidelity, SemanticPathElement, SemanticProgramIdentity,
        SemanticProgramRevision, SemanticSite, Target,
    };

    use super::*;
    use crate::ir::{
        test_cfg_block, test_cfg_direct, BasicBlock, BlockValue, NodeId, RtlEmitter, Terminator,
    };

    const BUNDLE: OrderedBundleId = OrderedBundleId(7);

    fn delay_function(annul: AnnulRule, slot_faults: bool) -> Function {
        let mut head_emitter = RtlEmitter::new();
        head_emitter.set_source_address(0x1000);
        let predicate = head_emitter.imm(1, 1);
        if matches!(annul, AnnulRule::None) {
            head_emitter.commit_effects();
        }
        let head = head_emitter.finish_legacy(ControlEffect::Branch {
            cond: predicate,
            taken: Target::direct(0x2000),
            fallthrough: 0x3000,
            delay_slots: 1,
            annul,
        });

        let mut slot_emitter = RtlEmitter::new();
        slot_emitter.set_source_address(0x1004);
        if slot_faults {
            slot_emitter.fault(FaultKind::software("test.slot-fault"));
        }
        slot_emitter.commit_effects();
        let slot = slot_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut function = Function::new(BlockId(0));
        let sites = if matches!(annul, AnnulRule::AnnulIfNotTaken) {
            let mut head_block = BasicBlock::new(BlockId(0), 0x1000);
            head_block.fragments.push(head);
            head_block.terminator = Terminator::Branch {
                condition: Some(BlockValue {
                    fragment: 0,
                    value: predicate,
                }),
                taken: test_cfg_block(BlockId(1)),
                fallthrough: test_cfg_direct(0x3000),
            };
            let mut slot_block = BasicBlock::new(BlockId(1), 0x1004);
            slot_block.fragments.push(slot);
            slot_block.terminator = Terminator::Jump(test_cfg_direct(0x2000));
            function.insert_block(head_block);
            function.insert_block(slot_block);
            vec![
                BundleMemberSite {
                    block: BlockId(0),
                    fragment: 0,
                },
                BundleMemberSite {
                    block: BlockId(1),
                    fragment: 0,
                },
            ]
        } else {
            let mut block = BasicBlock::new(BlockId(0), 0x1000);
            block.fragments.push(head);
            block.fragments.push(slot);
            block.terminator = Terminator::Branch {
                condition: Some(BlockValue {
                    fragment: 0,
                    value: predicate,
                }),
                taken: test_cfg_direct(0x2000),
                fallthrough: test_cfg_direct(0x3000),
            };
            function.insert_block(block);
            vec![
                BundleMemberSite {
                    block: BlockId(0),
                    fragment: 0,
                },
                BundleMemberSite {
                    block: BlockId(0),
                    fragment: 1,
                },
            ]
        };
        function
            .attach_delay_slot_bundle(
                BUNDLE,
                sites,
                Some(predicate),
                annul,
                BundleLinkStateTiming::NotApplicable,
                DelaySlotCommitPolicy::PerInstruction,
            )
            .unwrap();
        function.mark_complete().unwrap();
        function
    }

    fn identity_delay_function() -> (Function, ValueId, ValueId) {
        let mut head_emitter = RtlEmitter::new();
        head_emitter.set_source_address(0x1000);
        let source = head_emitter.reg(RegisterDesc::flag(0, 1));
        let zero = head_emitter.imm(0, 1);
        let predicate = head_emitter.binop(BinOp::Add, source, zero, 1);
        head_emitter.commit_effects();
        let head = head_emitter.finish_legacy(ControlEffect::Branch {
            cond: predicate,
            taken: Target::direct(0x2000),
            fallthrough: 0x3000,
            delay_slots: 1,
            annul: AnnulRule::None,
        });

        let mut slot_emitter = RtlEmitter::new();
        slot_emitter.set_source_address(0x1004);
        slot_emitter.commit_effects();
        let slot = slot_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.extend([head, slot]);
        block.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: predicate,
            }),
            taken: test_cfg_direct(0x2000),
            fallthrough: test_cfg_direct(0x3000),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function
            .attach_delay_slot_bundle(
                BUNDLE,
                vec![
                    BundleMemberSite {
                        block: BlockId(0),
                        fragment: 0,
                    },
                    BundleMemberSite {
                        block: BlockId(0),
                        fragment: 1,
                    },
                ],
                Some(predicate),
                AnnulRule::None,
                BundleLinkStateTiming::NotApplicable,
                DelaySlotCommitPolicy::PerInstruction,
            )
            .unwrap();
        function.mark_complete().unwrap();
        (function, source, predicate)
    }

    fn delayed_call_function(timing: LinkTiming, commit_policy: DelaySlotCommitPolicy) -> Function {
        let mut head_emitter = RtlEmitter::new();
        head_emitter.set_source_address(0x4000);
        let bank = IndexedRegisterBank::new(RegisterId::physical(0x700, 0xfe), 2, 1, 8)
            .expect("test indexed-register bank");
        let selector = head_emitter.imm(0, 1);
        let _selected = head_emitter.read_indexed_register(bank, selector);
        if commit_policy == DelaySlotCommitPolicy::PerInstruction {
            head_emitter.commit_effects();
        }
        let schedule =
            ControlSchedule::after_delay_slots(1, DelaySlotDisposition::Execute, commit_policy)
                .unwrap();
        let control = ControlTransfer::call_target(
            ControlTarget::Direct(0x5000),
            DecodeTransitionIntent::Preserve,
            Some((
                ControlTarget::Direct(0x4008),
                DecodeTransitionIntent::Preserve,
                SemanticFidelity::UNKNOWN,
            )),
            ControlLink::new(ControlLinkValue::Direct(0x4008), timing),
            schedule,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let head = head_emitter.finish(control);

        let mut slot_emitter = RtlEmitter::new();
        slot_emitter.set_source_address(0x4004);
        slot_emitter.commit_effects();
        let slot = slot_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut block = BasicBlock::new(BlockId(0), 0x4000);
        block.fragments.extend([head, slot]);
        block.terminator = Terminator::Call {
            target: test_cfg_direct(0x5000),
            continuation: Some(test_cfg_direct(0x4008)),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function
            .attach_delay_slot_bundle(
                BUNDLE,
                vec![
                    BundleMemberSite {
                        block: BlockId(0),
                        fragment: 0,
                    },
                    BundleMemberSite {
                        block: BlockId(0),
                        fragment: 1,
                    },
                ],
                None,
                AnnulRule::None,
                match timing {
                    LinkTiming::BeforeDelaySlots => BundleLinkStateTiming::BeforeMembers,
                    LinkTiming::AfterDelaySlots => BundleLinkStateTiming::AfterMembers,
                    LinkTiming::BeforeTransfer => unreachable!("delayed call rejects this timing"),
                },
                commit_policy,
            )
            .unwrap();
        function.mark_complete().unwrap();
        function
    }

    fn compound_site(op: u32) -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "ir.bundle-compound-test",
                SemanticProgramRevision::new(1),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            [SemanticPathElement::Op(op)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn compound_function() -> Function {
        let operation_site = compound_site(0);
        let memory_site = compound_site(1);
        let completion_site = compound_site(2);
        let mut emitter = RtlEmitter::new();
        emitter.set_source_address(0x6000);
        emitter.set_semantic_site(Some(operation_site.as_ref()));
        let address = emitter.imm(0x7ff8, 64);
        let return_address = emitter.imm(0x6005, 64);
        emitter.set_semantic_site(Some(memory_site.as_ref()));
        emitter.store(address, return_address, crate::ir::test_memory_request(64));
        emitter.set_semantic_site(Some(completion_site.as_ref()));
        let stack = emitter.imm(0x7ff8, 64);
        emitter.write_reg(RegisterDesc::physical(0, 1, 64), stack);
        emitter.set_semantic_site(None);
        emitter.commit_effects();
        emitter.set_terminal_semantic_site(Some(completion_site.as_ref()));
        let fragment = emitter.finish_legacy(ControlEffect::Call {
            target: Target::direct(0x7000),
            return_to: 0x6005,
        });

        let mut block = BasicBlock::new(BlockId(0), 0x6000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Call {
            target: test_cfg_direct(0x7000),
            continuation: Some(test_cfg_direct(0x6005)),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function
            .attach_compound_bundle(
                BUNDLE,
                BundleMemberSite {
                    block: BlockId(0),
                    fragment: 0,
                },
                &CompoundInstructionSpec {
                    members: vec![
                        architectura_core::CompoundMemberSpec::new(
                            CompoundMemberRole::Operation { index: 0 },
                            0,
                            0,
                        ),
                        architectura_core::CompoundMemberSpec::new(
                            CompoundMemberRole::MemoryAccess { index: 0 },
                            1,
                            1,
                        ),
                        architectura_core::CompoundMemberSpec::new(
                            CompoundMemberRole::Completion,
                            2,
                            2,
                        ),
                    ],
                },
            )
            .unwrap();
        function.mark_complete().unwrap();
        function
    }

    fn replace_bundle(function: &mut Function, mutate: impl FnOnce(&mut OrderedBundle)) {
        let mut bundle = function.ordered_bundle(BUNDLE).unwrap().clone();
        mutate(&mut bundle);
        function.insert_ordered_bundle(bundle);
    }

    fn completion_bundle_error(function: &mut Function) -> OrderedBundleError {
        let error = function.mark_complete().unwrap_err();
        let FunctionError::InvalidOrderedBundle { bundle, source } = error else {
            panic!("expected ordered-bundle validation failure, found {error:?}")
        };
        assert_eq!(bundle, BUNDLE);
        *source
    }

    #[test]
    fn bundle_captures_order_guards_faults_and_final_sites() {
        for annul in [AnnulRule::None, AnnulRule::AnnulIfNotTaken] {
            let function = delay_function(annul, true);
            let bundle = function.ordered_bundle(BUNDLE).unwrap();
            assert_eq!(bundle.members.len(), 2);
            assert_eq!(bundle.members[0].id.local, 0);
            assert_eq!(bundle.members[1].id.local, 1);
            assert_eq!(bundle.members[0].role, BundleMemberRole::Head);
            assert_eq!(
                bundle.members[1].role,
                BundleMemberRole::DelaySlot { index: 0 }
            );
            assert_eq!(bundle.members[0].source_address, 0x1000);
            assert_eq!(bundle.members[1].source_address, 0x1004);
            assert_eq!(bundle.members[1].fault_events.len(), 1);
            assert_eq!(bundle.commit, bundle.members[1].checkpoint.unwrap());
            assert_eq!(bundle.final_transfer.event, EventId::TERMINAL);
            assert_eq!(
                bundle.link_state_timing(),
                Some(BundleLinkStateTiming::NotApplicable)
            );
            assert_eq!(bundle.commit_policy, BundleCommitPolicy::PerMember);
            assert_eq!(
                bundle.members[1].guard,
                if matches!(annul, AnnulRule::AnnulIfNotTaken) {
                    BundleGuardRelation::PredicateTrue
                } else {
                    BundleGuardRelation::Always
                }
            );
            assert!(function
                .resolve_fault_event(bundle.members[1].fault_events[0])
                .is_some());
            for member in &bundle.members {
                let fragment = &function.blocks[&member.site.block].fragments[member.site.fragment];
                for event in fragment.events() {
                    assert!(matches!(
                        fragment.origin_graph().node(event.origin).unwrap().kind,
                        crate::ir::OriginNodeKind::BundleMember { member: origin_member }
                            if origin_member == member.id
                    ));
                }
            }
        }
    }

    #[test]
    fn compound_bundle_partitions_one_fragment_and_retains_fault_order() {
        let function = compound_function();
        let bundle = function.ordered_bundle(BUNDLE).unwrap();
        assert_eq!(bundle.contract, OrderedBundleContract::Compound);
        assert_eq!(bundle.commit_policy, BundleCommitPolicy::WithFinalTransfer);
        assert_eq!(bundle.members.len(), 3);
        assert_eq!(bundle.members[1].fault_events.len(), 1);
        assert!(bundle.members[0].fault_events.is_empty());
        assert!(bundle.members[2].fault_events.is_empty());
        let store = function
            .resolve_event(bundle.members[1].fault_events[0])
            .unwrap();
        assert!(matches!(
            store.operation,
            EventOperation::Node(Node::Store { .. })
        ));
        let completion_first = function.resolve_event(bundle.members[2].events[0]).unwrap();
        assert!(store.identity.ordinal < completion_first.identity.ordinal);
        assert_eq!(bundle.members[2].checkpoint, Some(bundle.commit));
        assert_eq!(
            bundle.members[2].events.last(),
            Some(&bundle.final_transfer)
        );

        let fragment = &function.blocks()[&BlockId(0)].fragments[0];
        for member in &bundle.members {
            for event in &member.events {
                let origin = fragment.event_origin(event.event).unwrap();
                assert!(fragment
                    .origin_graph()
                    .has_bundle_member(origin, member.id)
                    .unwrap());
            }
        }
    }

    #[test]
    fn compound_validation_rejects_forged_partition_roles_commit_and_transfer() {
        let mut duplicate = compound_function();
        replace_bundle(&mut duplicate, |bundle| {
            bundle.members[1].events[0] = bundle.members[0].events[0];
        });
        assert!(matches!(
            completion_bundle_error(&mut duplicate),
            OrderedBundleError::DuplicateMemberEvent(_)
        ));

        let mut missing = compound_function();
        replace_bundle(&mut missing, |bundle| {
            bundle.members[0].events.remove(0);
        });
        assert_eq!(
            completion_bundle_error(&mut missing),
            OrderedBundleError::CompoundEventPartitionMismatch
        );

        let mut role = compound_function();
        replace_bundle(&mut role, |bundle| {
            bundle.members[2].role = BundleMemberRole::CompoundPart {
                role: CompoundMemberRole::Operation { index: 99 },
            };
        });
        assert!(matches!(
            completion_bundle_error(&mut role),
            OrderedBundleError::CompoundMemberRoleMismatch(_)
        ));

        let mut commit = compound_function();
        replace_bundle(&mut commit, |bundle| {
            bundle.commit = bundle.members[1].fault_events[0];
        });
        assert_eq!(
            completion_bundle_error(&mut commit),
            OrderedBundleError::FinalCommitMismatch
        );

        let mut transfer = compound_function();
        replace_bundle(&mut transfer, |bundle| {
            bundle.final_transfer = bundle.commit;
        });
        assert_eq!(
            completion_bundle_error(&mut transfer),
            OrderedBundleError::CompoundFinalTransferMismatch
        );

        let mut policy = compound_function();
        replace_bundle(&mut policy, |bundle| {
            bundle.commit_policy = BundleCommitPolicy::PerMember;
        });
        assert_eq!(
            completion_bundle_error(&mut policy),
            OrderedBundleError::CommitPolicyMismatch
        );
    }

    #[test]
    fn delayed_calls_retain_link_timing_and_commit_policy_without_a_predicate() {
        for (timing, expected) in [
            (
                LinkTiming::BeforeDelaySlots,
                BundleLinkStateTiming::BeforeMembers,
            ),
            (
                LinkTiming::AfterDelaySlots,
                BundleLinkStateTiming::AfterMembers,
            ),
        ] {
            for commit_policy in [
                DelaySlotCommitPolicy::PerInstruction,
                DelaySlotCommitPolicy::WithTransfer,
            ] {
                let function = delayed_call_function(timing, commit_policy);
                let bundle = function.ordered_bundle(BUNDLE).unwrap();
                assert_eq!(bundle.predicate(), None);
                assert_eq!(bundle.annul(), Some(AnnulRule::None));
                assert_eq!(bundle.link_state_timing(), Some(expected));
                assert_eq!(bundle.commit_policy, commit_policy.into());
                assert_eq!(bundle.commit, bundle.members[1].checkpoint.unwrap());
                assert!(bundle
                    .members
                    .iter()
                    .all(|member| member.guard == BundleGuardRelation::Always));
            }
        }
    }

    #[test]
    fn retained_indexed_bank_markers_are_not_bundle_effects() {
        let function = delayed_call_function(
            LinkTiming::BeforeDelaySlots,
            DelaySlotCommitPolicy::PerInstruction,
        );
        let bundle = function.ordered_bundle(BUNDLE).unwrap();
        let head = &bundle.members[0];
        let fragment = &function.blocks[&head.site.block].fragments[head.site.fragment];
        let marker = fragment
            .nodes_with_ids()
            .find_map(|(event, node)| {
                matches!(node, Node::IndexedRegisterRead { .. }).then_some(EventSite {
                    block: head.site.block,
                    fragment: head.site.fragment,
                    event,
                })
            })
            .expect("fixture retains its indexed-register metadata marker");

        assert!(!head.effect_events.contains(&marker));
        assert_eq!(
            head.effect_events
                .iter()
                .filter(|event| {
                    matches!(
                        function.resolve_event(**event),
                        Some(event)
                            if matches!(event.operation, EventOperation::Node(Node::Commit))
                    )
                })
                .count(),
            1
        );
    }

    #[test]
    fn delayed_call_validation_rejects_forged_predicate_link_timing_and_commit_policy() {
        let mut predicate = delayed_call_function(
            LinkTiming::BeforeDelaySlots,
            DelaySlotCommitPolicy::PerInstruction,
        );
        replace_bundle(&mut predicate, |bundle| {
            let OrderedBundleContract::Delayed { predicate, .. } = &mut bundle.contract else {
                unreachable!()
            };
            *predicate = Some(BundlePredicateCapture {
                site: bundle.members[0].checkpoint.unwrap(),
                value: ValueId(0),
            });
        });
        assert_eq!(
            completion_bundle_error(&mut predicate),
            OrderedBundleError::UnexpectedPredicate
        );

        let mut timing = delayed_call_function(
            LinkTiming::BeforeDelaySlots,
            DelaySlotCommitPolicy::PerInstruction,
        );
        replace_bundle(&mut timing, |bundle| {
            let OrderedBundleContract::Delayed {
                link_state_timing, ..
            } = &mut bundle.contract
            else {
                unreachable!()
            };
            *link_state_timing = BundleLinkStateTiming::AfterMembers;
        });
        assert_eq!(
            completion_bundle_error(&mut timing),
            OrderedBundleError::LinkStateTimingMismatch
        );

        let mut commits = delayed_call_function(
            LinkTiming::AfterDelaySlots,
            DelaySlotCommitPolicy::WithTransfer,
        );
        replace_bundle(&mut commits, |bundle| {
            bundle.commit_policy = BundleCommitPolicy::PerMember;
        });
        assert_eq!(
            completion_bundle_error(&mut commits),
            OrderedBundleError::CommitPolicyMismatch
        );
    }

    #[test]
    fn validation_rejects_duplicate_missing_and_misordered_members() {
        let mut duplicate = delay_function(AnnulRule::None, false);
        replace_bundle(&mut duplicate, |bundle| {
            bundle.members[1].id = bundle.members[0].id;
        });
        assert!(matches!(
            completion_bundle_error(&mut duplicate),
            OrderedBundleError::DuplicateMemberId(_)
        ));

        let mut missing = delay_function(AnnulRule::None, false);
        replace_bundle(&mut missing, |bundle| {
            bundle.members.pop();
        });
        assert!(matches!(
            completion_bundle_error(&mut missing),
            OrderedBundleError::DelayCountMismatch { .. }
        ));

        let mut misordered = delay_function(AnnulRule::None, false);
        replace_bundle(&mut misordered, |bundle| bundle.members.swap(0, 1));
        assert_eq!(
            completion_bundle_error(&mut misordered),
            OrderedBundleError::MembersOutOfOrder
        );
    }

    #[test]
    fn validation_rejects_bad_sites_predicates_and_annul_guards() {
        let mut bad_site = delay_function(AnnulRule::None, false);
        replace_bundle(&mut bad_site, |bundle| {
            bundle.members[1].site.fragment = usize::MAX;
        });
        assert!(matches!(
            completion_bundle_error(&mut bad_site),
            OrderedBundleError::InvalidMemberSite(_)
        ));

        let mut bad_predicate = delay_function(AnnulRule::AnnulIfNotTaken, false);
        replace_bundle(&mut bad_predicate, |bundle| {
            let OrderedBundleContract::Delayed {
                predicate: Some(predicate),
                ..
            } = &mut bundle.contract
            else {
                unreachable!()
            };
            predicate.site = bundle.members[1].checkpoint.unwrap();
        });
        assert!(matches!(
            completion_bundle_error(&mut bad_predicate),
            OrderedBundleError::InvalidPredicateSite(_)
        ));

        let mut bad_guard = delay_function(AnnulRule::AnnulIfNotTaken, false);
        replace_bundle(&mut bad_guard, |bundle| {
            bundle.members[1].guard = BundleGuardRelation::Always;
        });
        assert!(matches!(
            completion_bundle_error(&mut bad_guard),
            OrderedBundleError::IncompatibleGuard(_)
        ));
    }

    #[test]
    fn validation_rejects_effects_after_checkpoint_and_bad_final_sites() {
        let mut after_checkpoint = delay_function(AnnulRule::None, false);
        let slot = after_checkpoint.ordered_bundle(BUNDLE).unwrap().members[1].site;
        let fragment =
            &mut after_checkpoint.block_mut(slot.block).unwrap().fragments[slot.fragment];
        fragment.nodes.push(Node::Fence {
            request: architectura_core::FenceRequest::unknown(),
        });
        fragment.node_ids.push(NodeId(99));
        let origin = fragment
            .event_origin(EventId::TERMINAL)
            .expect("test fragment terminal has an origin");
        fragment.set_event_origin(NodeId(99), origin);
        assert!(matches!(
            completion_bundle_error(&mut after_checkpoint),
            OrderedBundleError::EffectAfterCheckpoint { member, .. } if member.local == 1
        ));

        let mut bad_commit = delay_function(AnnulRule::None, false);
        replace_bundle(&mut bad_commit, |bundle| {
            bundle.commit = bundle.members[0].checkpoint.unwrap();
        });
        assert_eq!(
            completion_bundle_error(&mut bad_commit),
            OrderedBundleError::FinalCommitMismatch
        );

        let mut bad_transfer = delay_function(AnnulRule::None, false);
        replace_bundle(&mut bad_transfer, |bundle| {
            bundle.final_transfer = EventSite {
                block: bundle.members[1].site.block,
                fragment: bundle.members[1].site.fragment,
                event: EventId::TERMINAL,
            };
        });
        assert!(matches!(
            completion_bundle_error(&mut bad_transfer),
            OrderedBundleError::InvalidFinalTransfer(_)
        ));
    }

    #[test]
    fn optimizer_preserves_bundle_and_stable_event_identities() {
        let mut function = delay_function(AnnulRule::None, true);
        let before = function.ordered_bundle(BUNDLE).unwrap().clone();
        function
            .optimize_function(
                &crate::x86::X86_MANIFEST,
                &crate::ir::FunctionOptimizeConfig::strict(),
            )
            .unwrap();
        function.validate().unwrap();

        let after = function.ordered_bundle(BUNDLE).unwrap();
        assert_eq!(after.id, before.id);
        assert_eq!(after.members.len(), before.members.len());
        assert_eq!(after.predicate(), before.predicate());
        assert_eq!(after.final_transfer, before.final_transfer);
        for (before, after) in before.members.iter().zip(&after.members) {
            assert_eq!(after.id, before.id);
            assert_eq!(after.site, before.site);
            assert_eq!(after.checkpoint, before.checkpoint);
            assert_eq!(after.fault_events, before.fault_events);
        }
    }

    #[test]
    fn fragment_optimization_remaps_delayed_bundle_predicate() {
        let (mut function, source, identity) = identity_delay_function();

        function
            .optimize_fragments(crate::ir::OptimizeConfig::default())
            .unwrap();

        let predicate = function
            .ordered_bundle(BUNDLE)
            .unwrap()
            .predicate()
            .unwrap();
        assert_eq!(predicate.value, source);
        assert_ne!(predicate.value, identity);
        assert!(matches!(
            function.blocks[&BlockId(0)].terminator,
            Terminator::Branch {
                condition: Some(BlockValue { value, .. }),
                ..
            } if value == source
        ));
        assert!(function.resolve_event(predicate.site).is_some_and(|event| {
            matches!(event.operation, crate::ir::EventOperation::Node(node) if node.outputs().contains(&source))
        }));
        function.validate().unwrap();
    }

    #[test]
    fn cfg_coalescing_remaps_every_bundle_site_without_changing_event_ids() {
        let mut function = delay_function(AnnulRule::None, true);
        let before = function.ordered_bundle(BUNDLE).unwrap().clone();
        let mut delayed = function.blocks.remove(&BlockId(0)).unwrap();
        delayed.id = BlockId(1);
        function.remap_ordered_bundle_block(BlockId(0), BlockId(1), 0);

        let mut prelude_emitter = RtlEmitter::new();
        prelude_emitter.set_source_address(0x0ff0);
        prelude_emitter.commit_effects();
        let mut prelude = BasicBlock::new(BlockId(0), 0x0ff0);
        prelude
            .fragments
            .push(prelude_emitter.finish_legacy(ControlEffect::FallThrough));
        prelude.terminator = Terminator::Jump(test_cfg_block(BlockId(1)));
        function.blocks.insert(BlockId(0), prelude);
        function.blocks.insert(BlockId(1), delayed);
        function.entry = BlockId(0);
        function.completion = crate::ir::Completion::Incomplete;
        function.mark_complete().unwrap();

        let stats = function.canonicalize_cfg().unwrap();
        assert_eq!(stats.blocks_coalesced, 1);
        assert!(stats.mappings.events.iter().any(|mapping| {
            mapping.old
                == (EventSite {
                    block: BlockId(1),
                    fragment: 0,
                    event: before.predicate().unwrap().site.event,
                })
                && mapping.new
                    == Some(EventSite {
                        block: BlockId(0),
                        fragment: 1,
                        event: before.predicate().unwrap().site.event,
                    })
        }));
        assert!(stats.mappings.origins.iter().any(|mapping| {
            mapping.old_event.block == BlockId(1)
                && mapping
                    .new_event
                    .is_some_and(|site| site.block == BlockId(0))
                && mapping.new_origin.is_some()
        }));
        function.validate().unwrap();
        let after = function.ordered_bundle(BUNDLE).unwrap();
        assert_eq!(after.members[0].site.block, BlockId(0));
        assert_eq!(after.members[0].site.fragment, 1);
        assert_eq!(after.members[1].site.block, BlockId(0));
        assert_eq!(after.members[1].site.fragment, 2);
        assert_eq!(after.predicate().unwrap().site.block, BlockId(0));
        assert_eq!(after.predicate().unwrap().site.fragment, 1);
        assert_eq!(after.final_transfer.block, BlockId(0));
        assert_eq!(after.final_transfer.fragment, 1);
        assert_eq!(after.commit.block, BlockId(0));
        assert_eq!(after.commit.fragment, 2);
        assert_eq!(
            after.predicate().unwrap().site.event,
            before.predicate().unwrap().site.event
        );
        assert_eq!(after.commit.event, before.commit.event);
        assert_eq!(after.final_transfer.event, before.final_transfer.event);
        assert_eq!(
            after.members[1].fault_events[0].event,
            before.members[1].fault_events[0].event
        );
    }
}
