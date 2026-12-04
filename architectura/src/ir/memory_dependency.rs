//! Range- and caller-class-aware memory dependency queries.
//!
//! This is a conservative projection of [`ConservativeMemorySsa`], not an
//! alias-analysis engine. Statically known addressable-unit spans may bypass a
//! provably disjoint memory definition. Any unresolved address, coordinate
//! mapping, caller classification, opaque effect, call, or permitted-subset
//! state remains an explicit whole-class or whole-memory dependency.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use architectura_core::{
    AddrSpace, AddressSpaceAliasGroup, AddressSpaceResolution, AddressableUnitWidth, BinOp,
    MemoryAccessRequest, MemoryEndian, TransferMask, TransferMaskUnit, UnOp,
};

use crate::ir::{
    BlockId, Completion, ConservativeMemoryError, ConservativeMemorySsa, EventSite, Function,
    FunctionError, MemoryClassId, MemoryClassSelection, MemoryPartitionPolicy, MemoryPartitioning,
    MemoryRequestEvent, MemoryRequestKind, MemoryToken, MemoryTokenSite, Node, ValueId,
};

/// A memory class visible to a neutral dependency consumer.
///
/// `CallerSelected` is only sound under the labeled external assumption copied
/// into [`MemoryDependencyGraph::partitioning`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum MemoryDependencyClass {
    WholeSpace,
    CallerSelected(MemoryClassId),
}

/// How confidently an event was assigned to the classes it names.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum MemoryClassResolution {
    /// The default analysis deliberately has one whole-space class.
    WholeSpace,
    /// The caller selected a non-empty class set.
    CallerSelected,
    /// The event is known to affect every class (for example, a fence).
    AllClasses,
    /// Classification failed or returned an empty set and was widened.
    UnresolvedAllClasses,
}

/// Canonical class metadata retained for one memory event.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MemoryDependencyClasses {
    pub resolution: MemoryClassResolution,
    pub classes: Vec<MemoryDependencyClass>,
}

/// One non-wrapping half-open run of target-addressable units.
///
/// The interval is `[start, start + units)`. A modularly wrapping access is
/// represented by two spans. `units` is always non-zero.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct MemoryUnitSpan {
    pub start: u64,
    pub units: u64,
}

impl MemoryUnitSpan {
    pub fn end(self) -> u128 {
        u128::from(self.start) + u128::from(self.units)
    }
}

/// Whether listed spans are the exact touched units or a safe nominal envelope.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum MemoryRangeCoverage {
    Exact,
    /// A dynamic or unknown transfer mask may touch any listed unit.
    ConservativeEnvelope,
}

/// Why an event has no statically comparable range.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum MemoryRangeUnknownReason {
    DynamicAddress,
    AddressWiderThan64Bits,
    UnknownAddressableUnit,
    OpaqueMemoryEffect,
    OrderingBarrier,
}

/// Statically projected access range in the request's addressable units.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum MemoryDependencyRange {
    Known {
        address_space: AddrSpace,
        alias_group: Option<AddressSpaceAliasGroup>,
        address_width_bits: u16,
        addressable_unit_bits: u16,
        coverage: MemoryRangeCoverage,
        spans: Vec<MemoryUnitSpan>,
    },
    Unknown {
        reason: MemoryRangeUnknownReason,
    },
}

impl MemoryDependencyRange {
    pub fn spans(&self) -> Option<&[MemoryUnitSpan]> {
        match self {
            Self::Known { spans, .. } => Some(spans),
            Self::Unknown { .. } => None,
        }
    }
}

/// Content/ordering role of one event in the memory-version product.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum MemoryDependencyAccessKind {
    Read,
    Write,
    ReadWrite,
    OrderingBarrier,
    OpaqueRead,
    OpaqueWrite,
    OpaqueReadWrite,
}

/// Typed range and class projection for one stable function event.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MemoryDependencyAccess {
    pub site: EventSite,
    pub kind: MemoryDependencyAccessKind,
    pub classes: MemoryDependencyClasses,
    pub range: MemoryDependencyRange,
}

/// A boundary which can supply a memory version to an event.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum MemoryDependencySource {
    FunctionEntry,
    Event(EventSite),
    Call(BlockId),
    PermittedSubset(EventSite),
    UnknownIfNonFaulting(EventSite),
}

/// Reason an edge could not be narrowed to known unit spans.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum MemoryDependencyFallbackReason {
    UnresolvedTargetClass,
    UnresolvedSourceClass,
    UnknownTargetRange,
    UnknownSourceRange,
    IncomparableAddressSpaces,
    CallClobber,
    PermittedSubset,
    UnknownIfNonFaulting,
}

/// Memory extent carried by one dependency edge.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum MemoryDependencyScope {
    /// Exact or conservative-envelope unit intersections within one class.
    Ranges {
        class: MemoryDependencyClass,
        address_space: AddrSpace,
        addressable_unit_bits: u16,
        coverage: MemoryRangeCoverage,
        spans: Vec<MemoryUnitSpan>,
    },
    /// Every location in one resolved class may participate.
    WholeClass {
        class: MemoryDependencyClass,
        reason: MemoryDependencyFallbackReason,
    },
    /// Class selection itself is unresolved, so no caller partition may be used.
    WholeMemory {
        reason: MemoryDependencyFallbackReason,
    },
}

impl MemoryDependencyScope {
    pub const fn class(&self) -> Option<MemoryDependencyClass> {
        match self {
            Self::Ranges { class, .. } | Self::WholeClass { class, .. } => Some(*class),
            Self::WholeMemory { .. } => None,
        }
    }
}

/// One deterministic function-level memory dependency.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MemoryDependencyEdge {
    pub source: MemoryDependencySource,
    pub target: EventSite,
    pub scope: MemoryDependencyScope,
}

/// Independently selectable dependency scopes for queries and slices.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MemoryDependencyScopes(u8);

impl MemoryDependencyScopes {
    pub const NONE: Self = Self(0);
    pub const RANGES: Self = Self(1 << 0);
    pub const WHOLE_CLASS: Self = Self(1 << 1);
    pub const WHOLE_MEMORY: Self = Self(1 << 2);
    pub const ALL: Self = Self((1 << 3) - 1);

    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & Self::ALL.0)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    fn contains_scope(self, scope: &MemoryDependencyScope) -> bool {
        match scope {
            MemoryDependencyScope::Ranges { .. } => self.contains(Self::RANGES),
            MemoryDependencyScope::WholeClass { .. } => self.contains(Self::WHOLE_CLASS),
            MemoryDependencyScope::WholeMemory { .. } => self.contains(Self::WHOLE_MEMORY),
        }
    }
}

/// Caller selection for a dependency query.
///
/// An empty class vector means every class. `WholeMemory` fallback edges always
/// survive class filtering because their class could not be resolved safely.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MemoryDependencyQuery {
    pub scopes: MemoryDependencyScopes,
    pub classes: Vec<MemoryDependencyClass>,
}

impl MemoryDependencyQuery {
    pub fn all() -> Self {
        Self {
            scopes: MemoryDependencyScopes::ALL,
            classes: Vec::new(),
        }
    }

    pub fn for_classes(
        scopes: MemoryDependencyScopes,
        classes: impl IntoIterator<Item = MemoryDependencyClass>,
    ) -> Self {
        let mut classes = classes.into_iter().collect::<Vec<_>>();
        classes.sort_unstable();
        classes.dedup();
        Self { scopes, classes }
    }

    fn includes(&self, edge: &MemoryDependencyEdge) -> bool {
        if !self.scopes.contains_scope(&edge.scope) {
            return false;
        }
        let Some(class) = edge.scope.class() else {
            return true;
        };
        self.classes.is_empty() || self.classes.contains(&class)
    }
}

/// Explicit resource bounds for graph construction and slicing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemoryDependencyLimits {
    pub max_events: usize,
    pub max_classes: usize,
    pub max_edges: usize,
    pub max_token_visits: usize,
    pub max_spans_per_access: usize,
    pub max_slice_events: usize,
}

impl Default for MemoryDependencyLimits {
    fn default() -> Self {
        Self {
            max_events: 100_000,
            max_classes: 4_096,
            max_edges: 500_000,
            max_token_visits: 1_000_000,
            max_spans_per_access: 4_096,
            max_slice_events: 100_000,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum MemoryDependencyLimitKind {
    Events,
    Classes,
    Edges,
    TokenVisits,
    SpansPerAccess,
    SliceEvents,
}

/// Bounded, typed construction/query failure.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum MemoryDependencyError {
    Function(FunctionError),
    MemorySsa(ConservativeMemoryError),
    LimitExceeded {
        kind: MemoryDependencyLimitKind,
        limit: usize,
    },
    MissingEventInput {
        site: EventSite,
        class: MemoryClassId,
    },
    MissingToken(MemoryToken),
    MissingPhi(MemoryToken),
    MissingAccess(EventSite),
    UnknownEventRoot(EventSite),
}

impl fmt::Display for MemoryDependencyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for MemoryDependencyError {}

impl From<FunctionError> for MemoryDependencyError {
    fn from(value: FunctionError) -> Self {
        Self::Function(value)
    }
}

impl From<ConservativeMemoryError> for MemoryDependencyError {
    fn from(value: ConservativeMemoryError) -> Self {
        Self::MemorySsa(value)
    }
}

/// Deterministic range/class-aware projection of conservative memory SSA.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MemoryDependencyGraph {
    partitioning: MemoryPartitioning,
    accesses: BTreeMap<EventSite, MemoryDependencyAccess>,
    edges: Vec<MemoryDependencyEdge>,
}

/// A bounded memory-only backward slice. Sources which are not events remain
/// explicit boundaries instead of being invented as CFG nodes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MemoryDependencySlice {
    roots: Vec<EventSite>,
    events: Vec<EventSite>,
    boundaries: Vec<MemoryDependencySource>,
    dependencies: Vec<MemoryDependencyEdge>,
}

impl MemoryDependencySlice {
    pub fn roots(&self) -> &[EventSite] {
        &self.roots
    }

    pub fn events(&self) -> &[EventSite] {
        &self.events
    }

    pub fn boundaries(&self) -> &[MemoryDependencySource] {
        &self.boundaries
    }

    pub fn dependencies(&self) -> &[MemoryDependencyEdge] {
        &self.dependencies
    }
}

impl MemoryDependencyGraph {
    /// Build the default whole-space projection from a complete validated CFG.
    pub fn build(
        function: &Function,
        limits: MemoryDependencyLimits,
    ) -> Result<Self, MemoryDependencyError> {
        preflight_limits(function, 1, limits)?;
        let ssa = ConservativeMemorySsa::build(function)?;
        Self::build_from(function, ssa, None, limits)
    }

    /// Build under the same labeled caller partition used by memory SSA.
    pub fn build_with_partition(
        function: &Function,
        policy: &dyn MemoryPartitionPolicy,
        limits: MemoryDependencyLimits,
    ) -> Result<Self, MemoryDependencyError> {
        let class_count = policy
            .classes()
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len();
        preflight_limits(function, class_count, limits)?;
        let ssa = ConservativeMemorySsa::build_with_partition(function, policy)?;
        Self::build_from(function, ssa, Some(policy), limits)
    }

    pub fn accesses(&self) -> &BTreeMap<EventSite, MemoryDependencyAccess> {
        &self.accesses
    }

    pub fn partitioning(&self) -> &MemoryPartitioning {
        &self.partitioning
    }

    pub fn edges(&self) -> &[MemoryDependencyEdge] {
        &self.edges
    }

    /// Select deterministic incoming edges for one memory event.
    pub fn dependencies_for(
        &self,
        target: EventSite,
        query: &MemoryDependencyQuery,
    ) -> Result<Vec<&MemoryDependencyEdge>, MemoryDependencyError> {
        if !self.accesses.contains_key(&target) {
            return Err(MemoryDependencyError::UnknownEventRoot(target));
        }
        Ok(self
            .edges
            .iter()
            .filter(|edge| edge.target == target && query.includes(edge))
            .collect())
    }

    /// Follow selected memory dependencies backwards from caller-owned roots.
    pub fn backward_slice(
        &self,
        roots: impl IntoIterator<Item = EventSite>,
        query: &MemoryDependencyQuery,
        limits: MemoryDependencyLimits,
    ) -> Result<MemoryDependencySlice, MemoryDependencyError> {
        let roots = roots.into_iter().collect::<BTreeSet<_>>();
        for &root in &roots {
            if !self.accesses.contains_key(&root) {
                return Err(MemoryDependencyError::UnknownEventRoot(root));
            }
        }

        let mut incoming = BTreeMap::<EventSite, Vec<usize>>::new();
        for (index, edge) in self.edges.iter().enumerate() {
            if query.includes(edge) {
                incoming.entry(edge.target).or_default().push(index);
            }
        }
        let mut events = roots.clone();
        let mut pending = roots.iter().copied().collect::<VecDeque<_>>();
        let mut boundaries = BTreeSet::new();
        let mut dependencies = BTreeSet::new();
        while let Some(target) = pending.pop_front() {
            for &edge_index in incoming.get(&target).into_iter().flatten() {
                let edge = &self.edges[edge_index];
                dependencies.insert(edge_index);
                match edge.source {
                    MemoryDependencySource::Event(source) => {
                        if events.insert(source) {
                            if events.len() > limits.max_slice_events {
                                return Err(MemoryDependencyError::LimitExceeded {
                                    kind: MemoryDependencyLimitKind::SliceEvents,
                                    limit: limits.max_slice_events,
                                });
                            }
                            pending.push_back(source);
                        }
                    }
                    boundary => {
                        boundaries.insert(boundary);
                    }
                }
            }
        }

        let dependencies = self
            .edges
            .iter()
            .enumerate()
            .filter(|(index, _)| dependencies.contains(index))
            .map(|(_, edge)| edge)
            .cloned()
            .collect();
        Ok(MemoryDependencySlice {
            roots: roots.into_iter().collect(),
            events: events.into_iter().collect(),
            boundaries: boundaries.into_iter().collect(),
            dependencies,
        })
    }

    fn build_from(
        function: &Function,
        ssa: ConservativeMemorySsa,
        policy: Option<&dyn MemoryPartitionPolicy>,
        limits: MemoryDependencyLimits,
    ) -> Result<Self, MemoryDependencyError> {
        if function.completion != Completion::Complete {
            return Err(FunctionError::IncompleteFunction.into());
        }
        function.validate()?;

        let collected = collect_accesses(function, &ssa, policy, limits)?;
        let accesses = collected.accesses;
        let event_inputs = collected.event_inputs;
        let phi_inputs = ssa
            .phis
            .values()
            .flatten()
            .map(|phi| (phi.output, phi.inputs.values().copied().collect::<Vec<_>>()))
            .collect::<BTreeMap<_, _>>();
        let mut resolver = DependencyResolver {
            ssa: &ssa,
            accesses: &accesses,
            event_inputs: &event_inputs,
            phi_inputs: &phi_inputs,
            limits,
            token_visits: 0,
            edges: Vec::new(),
        };
        for (&site, access) in &accesses {
            if matches!(access.range, MemoryDependencyRange::Known { ref spans, .. } if spans.is_empty())
            {
                continue;
            }
            let states = event_inputs
                .get(&site)
                .ok_or(MemoryDependencyError::MissingAccess(site))?;
            for (&raw_class, &token) in states {
                let class = dependency_class(&ssa.partitioning, raw_class);
                resolver.resolve(site, access, raw_class, class, token)?;
            }
        }
        let mut edges = std::mem::take(&mut resolver.edges);
        drop(resolver);
        edges.sort_by(compare_edges);
        edges.dedup();
        if edges.len() > limits.max_edges {
            return Err(MemoryDependencyError::LimitExceeded {
                kind: MemoryDependencyLimitKind::Edges,
                limit: limits.max_edges,
            });
        }
        Ok(Self {
            partitioning: ssa.partitioning,
            accesses,
            edges,
        })
    }
}

fn preflight_limits(
    function: &Function,
    class_count: usize,
    limits: MemoryDependencyLimits,
) -> Result<(), MemoryDependencyError> {
    if class_count > limits.max_classes {
        return Err(MemoryDependencyError::LimitExceeded {
            kind: MemoryDependencyLimitKind::Classes,
            limit: limits.max_classes,
        });
    }
    let mut events = 0_usize;
    for block in function.blocks.values() {
        for fragment in &block.fragments {
            events = events.checked_add(fragment.nodes.len()).ok_or(
                MemoryDependencyError::LimitExceeded {
                    kind: MemoryDependencyLimitKind::Events,
                    limit: limits.max_events,
                },
            )?;
            if events > limits.max_events {
                return Err(MemoryDependencyError::LimitExceeded {
                    kind: MemoryDependencyLimitKind::Events,
                    limit: limits.max_events,
                });
            }
        }
    }
    Ok(())
}

struct DependencyResolver<'a> {
    ssa: &'a ConservativeMemorySsa,
    accesses: &'a BTreeMap<EventSite, MemoryDependencyAccess>,
    event_inputs: &'a BTreeMap<EventSite, BTreeMap<MemoryClassId, MemoryToken>>,
    phi_inputs: &'a BTreeMap<MemoryToken, Vec<MemoryToken>>,
    limits: MemoryDependencyLimits,
    token_visits: usize,
    edges: Vec<MemoryDependencyEdge>,
}

impl DependencyResolver<'_> {
    fn resolve(
        &mut self,
        target: EventSite,
        target_access: &MemoryDependencyAccess,
        raw_class: MemoryClassId,
        class: MemoryDependencyClass,
        initial: MemoryToken,
    ) -> Result<(), MemoryDependencyError> {
        let mut pending = VecDeque::from([initial]);
        let mut visited = BTreeSet::new();
        while let Some(token) = pending.pop_front() {
            if !visited.insert(token) {
                continue;
            }
            self.token_visits += 1;
            if self.token_visits > self.limits.max_token_visits {
                return Err(MemoryDependencyError::LimitExceeded {
                    kind: MemoryDependencyLimitKind::TokenVisits,
                    limit: self.limits.max_token_visits,
                });
            }
            let token_site = self
                .ssa
                .values
                .get(token.0 as usize)
                .ok_or(MemoryDependencyError::MissingToken(token))?;
            match *token_site {
                MemoryTokenSite::Entry { .. } => self.push_entry(target, target_access, class),
                MemoryTokenSite::Call { block, .. } => self.push_fallback(
                    MemoryDependencySource::Call(block),
                    target,
                    target_access,
                    class,
                    MemoryDependencyFallbackReason::CallClobber,
                ),
                MemoryTokenSite::PermittedSubset { site, .. } => self.push_fallback(
                    MemoryDependencySource::PermittedSubset(site),
                    target,
                    target_access,
                    class,
                    MemoryDependencyFallbackReason::PermittedSubset,
                ),
                MemoryTokenSite::UnknownIfNonFaulting { site, .. } => self.push_fallback(
                    MemoryDependencySource::UnknownIfNonFaulting(site),
                    target,
                    target_access,
                    class,
                    MemoryDependencyFallbackReason::UnknownIfNonFaulting,
                ),
                MemoryTokenSite::Phi { .. } => {
                    let inputs = self
                        .phi_inputs
                        .get(&token)
                        .ok_or(MemoryDependencyError::MissingPhi(token))?;
                    pending.extend(inputs.iter().copied());
                }
                MemoryTokenSite::Event { site: source, .. } => {
                    let source_access = self
                        .accesses
                        .get(&source)
                        .ok_or(MemoryDependencyError::MissingAccess(source))?;
                    match alias_relation(target_access, source_access) {
                        AliasRelation::Disjoint => {
                            let predecessor = self
                                .event_inputs
                                .get(&source)
                                .and_then(|state| state.get(&raw_class))
                                .copied()
                                .ok_or(MemoryDependencyError::MissingEventInput {
                                    site: source,
                                    class: raw_class,
                                })?;
                            pending.push_back(predecessor);
                        }
                        AliasRelation::Overlap {
                            address_space,
                            addressable_unit_bits,
                            coverage,
                            spans,
                        } => self.edges.push(MemoryDependencyEdge {
                            source: MemoryDependencySource::Event(source),
                            target,
                            scope: MemoryDependencyScope::Ranges {
                                class,
                                address_space,
                                addressable_unit_bits,
                                coverage,
                                spans,
                            },
                        }),
                        AliasRelation::Unknown(reason) => self.push_fallback(
                            MemoryDependencySource::Event(source),
                            target,
                            target_access,
                            class,
                            reason,
                        ),
                    }
                }
            }
            if self.edges.len() > self.limits.max_edges {
                return Err(MemoryDependencyError::LimitExceeded {
                    kind: MemoryDependencyLimitKind::Edges,
                    limit: self.limits.max_edges,
                });
            }
        }
        Ok(())
    }

    fn push_entry(
        &mut self,
        target: EventSite,
        target_access: &MemoryDependencyAccess,
        class: MemoryDependencyClass,
    ) {
        let scope = match &target_access.range {
            MemoryDependencyRange::Known {
                address_space,
                addressable_unit_bits,
                coverage,
                spans,
                ..
            } if !class_unresolved(target_access) => MemoryDependencyScope::Ranges {
                class,
                address_space: *address_space,
                addressable_unit_bits: *addressable_unit_bits,
                coverage: *coverage,
                spans: spans.clone(),
            },
            _ if class_unresolved(target_access) => MemoryDependencyScope::WholeMemory {
                reason: MemoryDependencyFallbackReason::UnresolvedTargetClass,
            },
            _ => MemoryDependencyScope::WholeClass {
                class,
                reason: MemoryDependencyFallbackReason::UnknownTargetRange,
            },
        };
        self.edges.push(MemoryDependencyEdge {
            source: MemoryDependencySource::FunctionEntry,
            target,
            scope,
        });
    }

    fn push_fallback(
        &mut self,
        source: MemoryDependencySource,
        target: EventSite,
        target_access: &MemoryDependencyAccess,
        class: MemoryDependencyClass,
        reason: MemoryDependencyFallbackReason,
    ) {
        let scope = if class_unresolved(target_access)
            || matches!(
                reason,
                MemoryDependencyFallbackReason::UnresolvedSourceClass
                    | MemoryDependencyFallbackReason::UnresolvedTargetClass
            ) {
            MemoryDependencyScope::WholeMemory { reason }
        } else {
            MemoryDependencyScope::WholeClass { class, reason }
        };
        self.edges.push(MemoryDependencyEdge {
            source,
            target,
            scope,
        });
    }
}

struct CollectedAccesses {
    accesses: BTreeMap<EventSite, MemoryDependencyAccess>,
    event_inputs: BTreeMap<EventSite, BTreeMap<MemoryClassId, MemoryToken>>,
}

fn collect_accesses(
    function: &Function,
    ssa: &ConservativeMemorySsa,
    policy: Option<&dyn MemoryPartitionPolicy>,
    limits: MemoryDependencyLimits,
) -> Result<CollectedAccesses, MemoryDependencyError> {
    let mut accesses = BTreeMap::new();
    let mut inputs = BTreeMap::new();
    for (&block_id, block) in &function.blocks {
        let mut state = ssa.entry_state[&block_id].clone();
        for (fragment_index, fragment) in block.fragments.iter().enumerate() {
            let constants = evaluate_constants(fragment);
            for (event, node) in fragment.nodes_with_ids() {
                let site = EventSite {
                    block: block_id,
                    fragment: fragment_index,
                    event,
                };
                let Some(kind) = memory_access_kind(node) else {
                    continue;
                };
                if accesses.len() >= limits.max_events {
                    return Err(MemoryDependencyError::LimitExceeded {
                        kind: MemoryDependencyLimitKind::Events,
                        limit: limits.max_events,
                    });
                }
                let raw_classes = ssa
                    .reads
                    .get(&site)
                    .into_iter()
                    .chain(ssa.writes.get(&site))
                    .flat_map(|state| state.keys().copied())
                    .collect::<BTreeSet<_>>();
                let classes = event_classes(site, node, raw_classes, &ssa.partitioning, policy);
                let range = event_range(node, &constants, limits.max_spans_per_access)?;
                let selected_inputs = classes
                    .classes
                    .iter()
                    .map(|class| {
                        let raw = raw_class(*class);
                        (raw, state[&raw])
                    })
                    .collect();
                inputs.insert(site, selected_inputs);
                accesses.insert(
                    site,
                    MemoryDependencyAccess {
                        site,
                        kind,
                        classes,
                        range,
                    },
                );
                if let Some(writes) = ssa.writes.get(&site) {
                    state.extend(writes.iter().map(|(&class, &token)| (class, token)));
                }
            }
        }
    }
    Ok(CollectedAccesses {
        accesses,
        event_inputs: inputs,
    })
}

fn event_classes(
    site: EventSite,
    node: &Node,
    raw_classes: BTreeSet<MemoryClassId>,
    partitioning: &MemoryPartitioning,
    policy: Option<&dyn MemoryPartitionPolicy>,
) -> MemoryDependencyClasses {
    if matches!(partitioning, MemoryPartitioning::WholeSpace) {
        return MemoryDependencyClasses {
            resolution: MemoryClassResolution::WholeSpace,
            classes: vec![MemoryDependencyClass::WholeSpace],
        };
    }
    let resolution = match (request_event(site, node), policy) {
        (Some(event), Some(policy)) => match policy.classify_request(event) {
            MemoryClassSelection::Classes(classes) if classes.is_empty() => {
                MemoryClassResolution::UnresolvedAllClasses
            }
            MemoryClassSelection::Classes(_) => MemoryClassResolution::CallerSelected,
            MemoryClassSelection::All => MemoryClassResolution::AllClasses,
            MemoryClassSelection::Unclassified => MemoryClassResolution::UnresolvedAllClasses,
        },
        (None, _) => MemoryClassResolution::AllClasses,
        (Some(_), None) => MemoryClassResolution::UnresolvedAllClasses,
    };
    MemoryDependencyClasses {
        resolution,
        classes: raw_classes
            .into_iter()
            .map(MemoryDependencyClass::CallerSelected)
            .collect(),
    }
}

fn request_event(site: EventSite, node: &Node) -> Option<MemoryRequestEvent<'_>> {
    let (kind, request): (MemoryRequestKind, &MemoryAccessRequest) = match node {
        Node::Load { request, .. } => (MemoryRequestKind::Load, request.as_ref()),
        Node::LoadTry { request, .. } => (MemoryRequestKind::FaultReportingLoad, request.as_ref()),
        Node::LoadCond { request, .. } => (MemoryRequestKind::ConditionalLoad, request.as_ref()),
        Node::Store { request, .. } => (MemoryRequestKind::Store, request.as_ref()),
        Node::StoreCond { request, .. } => (MemoryRequestKind::ConditionalStore, request.as_ref()),
        Node::AtomicRmw { event, .. } => (MemoryRequestKind::AtomicRmw, event.request()),
        Node::AtomicCmpxchg { event, .. } => {
            (MemoryRequestKind::AtomicCompareExchange, event.request())
        }
        Node::LoadExcl { event, .. } => (MemoryRequestKind::LoadExclusive, event.request()),
        Node::StoreExcl { event, .. } => (MemoryRequestKind::StoreExclusive, event.request()),
        _ => return None,
    };
    Some(MemoryRequestEvent {
        site,
        kind,
        request,
    })
}

fn memory_access_kind(node: &Node) -> Option<MemoryDependencyAccessKind> {
    Some(match node {
        Node::Load { .. }
        | Node::LoadTry { .. }
        | Node::LoadCond { .. }
        | Node::LoadExcl { .. } => MemoryDependencyAccessKind::Read,
        Node::Store { .. } | Node::StoreCond { .. } => MemoryDependencyAccessKind::Write,
        Node::AtomicRmw { .. } | Node::AtomicCmpxchg { .. } | Node::StoreExcl { .. } => {
            MemoryDependencyAccessKind::ReadWrite
        }
        Node::Fence { .. } => MemoryDependencyAccessKind::OrderingBarrier,
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            match (descriptor.may_read_memory(), descriptor.may_write_memory()) {
                (true, true) => MemoryDependencyAccessKind::OpaqueReadWrite,
                (true, false) => MemoryDependencyAccessKind::OpaqueRead,
                (false, true) => MemoryDependencyAccessKind::OpaqueWrite,
                (false, false) => return None,
            }
        }
        _ => return None,
    })
}

fn event_range(
    node: &Node,
    constants: &BTreeMap<ValueId, u64>,
    max_spans: usize,
) -> Result<MemoryDependencyRange, MemoryDependencyError> {
    let (address, request): (ValueId, &MemoryAccessRequest) = match node {
        Node::Load { addr, request, .. }
        | Node::LoadTry { addr, request, .. }
        | Node::LoadCond { addr, request, .. }
        | Node::Store { addr, request, .. }
        | Node::StoreCond { addr, request, .. } => (*addr, request.as_ref()),
        Node::AtomicRmw { addr, event, .. }
        | Node::AtomicCmpxchg { addr, event, .. }
        | Node::LoadExcl { addr, event, .. }
        | Node::StoreExcl { addr, event, .. } => (*addr, event.request()),
        Node::Fence { .. } => {
            return Ok(MemoryDependencyRange::Unknown {
                reason: MemoryRangeUnknownReason::OrderingBarrier,
            })
        }
        Node::Intrinsic { .. } | Node::IntrinsicMulti { .. } => {
            return Ok(MemoryDependencyRange::Unknown {
                reason: MemoryRangeUnknownReason::OpaqueMemoryEffect,
            })
        }
        _ => unreachable!("only memory events reach event_range"),
    };
    let Some(&base) = constants.get(&address) else {
        return Ok(MemoryDependencyRange::Unknown {
            reason: MemoryRangeUnknownReason::DynamicAddress,
        });
    };
    if request.address_width_bits > 64 {
        return Ok(MemoryDependencyRange::Unknown {
            reason: MemoryRangeUnknownReason::AddressWiderThan64Bits,
        });
    }
    let AddressableUnitWidth::Bits(unit_bits) = request.addressable_unit else {
        return Ok(MemoryDependencyRange::Unknown {
            reason: MemoryRangeUnknownReason::UnknownAddressableUnit,
        });
    };
    let (unit_offsets, coverage) = selected_unit_offsets(request);
    let mut spans = offsets_to_spans(base, request.address_width_bits, &unit_offsets);
    if spans.len() > max_spans {
        return Err(MemoryDependencyError::LimitExceeded {
            kind: MemoryDependencyLimitKind::SpansPerAccess,
            limit: max_spans,
        });
    }
    canonicalize_spans(&mut spans);
    Ok(MemoryDependencyRange::Known {
        address_space: request.address_space,
        alias_group: match &request.space_resolution {
            AddressSpaceResolution::Resolved { alias_group, .. } => Some(*alias_group),
            AddressSpaceResolution::Unknown => None,
            _ => None,
        },
        address_width_bits: request.address_width_bits,
        addressable_unit_bits: unit_bits,
        coverage,
        spans,
    })
}

fn selected_unit_offsets(request: &MemoryAccessRequest) -> (Vec<u64>, MemoryRangeCoverage) {
    let unit_bits = request
        .addressable_unit
        .bits()
        .expect("known unit checked by caller");
    let unit_count = u64::from(request.data_width_bits / unit_bits);
    match &request.transfer_mask {
        TransferMask::All => ((0..unit_count).collect(), MemoryRangeCoverage::Exact),
        TransferMask::Dynamic { .. } | TransferMask::Unknown { .. } => (
            (0..unit_count).collect(),
            MemoryRangeCoverage::ConservativeEnvelope,
        ),
        TransferMask::Constant { unit, enabled } => {
            let mask_unit_bits = match unit {
                TransferMaskUnit::Bit => 1_u64,
                TransferMaskUnit::Byte => 8_u64,
                _ => unreachable!("validated transfer-mask unit"),
            };
            let mut offsets = BTreeSet::new();
            let (little, big, coverage) = match request.endian {
                MemoryEndian::Little => (true, false, MemoryRangeCoverage::Exact),
                MemoryEndian::Big => (false, true, MemoryRangeCoverage::Exact),
                MemoryEndian::Unknown => (true, true, MemoryRangeCoverage::ConservativeEnvelope),
                _ => (true, true, MemoryRangeCoverage::ConservativeEnvelope),
            };
            for bit in 0..u64::from(enabled.bits()) {
                let limb = enabled.limbs()[(bit / 64) as usize];
                if limb & (1_u64 << (bit % 64)) == 0 {
                    continue;
                }
                let first_bit = bit * mask_unit_bits;
                let last_bit = first_bit + mask_unit_bits - 1;
                for data_bit in first_bit..=last_bit {
                    if little {
                        offsets.insert(data_bit / u64::from(unit_bits));
                    }
                    if big {
                        offsets.insert(
                            (u64::from(request.data_width_bits) - 1 - data_bit)
                                / u64::from(unit_bits),
                        );
                    }
                }
            }
            (offsets.into_iter().collect(), coverage)
        }
        _ => (
            (0..unit_count).collect(),
            MemoryRangeCoverage::ConservativeEnvelope,
        ),
    }
}

fn offsets_to_spans(base: u64, address_bits: u16, offsets: &[u64]) -> Vec<MemoryUnitSpan> {
    let mask = low_mask(address_bits);
    let mut addresses = offsets
        .iter()
        .map(|offset| base.wrapping_add(*offset) & mask)
        .collect::<Vec<_>>();
    addresses.sort_unstable();
    addresses.dedup();
    let mut spans: Vec<MemoryUnitSpan> = Vec::new();
    for address in addresses {
        match spans.last_mut() {
            Some(previous)
                if previous.end() == u128::from(address) && previous.units < u64::MAX =>
            {
                previous.units += 1;
            }
            _ => spans.push(MemoryUnitSpan {
                start: address,
                units: 1,
            }),
        }
    }
    spans
}

fn canonicalize_spans(spans: &mut Vec<MemoryUnitSpan>) {
    spans.sort_by_key(|span| span.start);
    let mut merged: Vec<MemoryUnitSpan> = Vec::with_capacity(spans.len());
    for span in spans.drain(..) {
        match merged.last_mut() {
            Some(previous) if previous.end() == u128::from(span.start) => {
                previous.units += span.units;
            }
            _ => merged.push(span),
        }
    }
    *spans = merged;
}

enum AliasRelation {
    Disjoint,
    Overlap {
        address_space: AddrSpace,
        addressable_unit_bits: u16,
        coverage: MemoryRangeCoverage,
        spans: Vec<MemoryUnitSpan>,
    },
    Unknown(MemoryDependencyFallbackReason),
}

fn alias_relation(
    target: &MemoryDependencyAccess,
    source: &MemoryDependencyAccess,
) -> AliasRelation {
    if class_unresolved(target) {
        return AliasRelation::Unknown(MemoryDependencyFallbackReason::UnresolvedTargetClass);
    }
    if class_unresolved(source) {
        return AliasRelation::Unknown(MemoryDependencyFallbackReason::UnresolvedSourceClass);
    }
    let MemoryDependencyRange::Known {
        address_space: target_space,
        alias_group: target_group,
        address_width_bits: target_width,
        addressable_unit_bits: target_unit,
        coverage: target_coverage,
        spans: target_spans,
    } = &target.range
    else {
        return AliasRelation::Unknown(MemoryDependencyFallbackReason::UnknownTargetRange);
    };
    let MemoryDependencyRange::Known {
        address_space: source_space,
        alias_group: source_group,
        address_width_bits: source_width,
        addressable_unit_bits: source_unit,
        coverage: source_coverage,
        spans: source_spans,
    } = &source.range
    else {
        return AliasRelation::Unknown(MemoryDependencyFallbackReason::UnknownSourceRange);
    };

    if target_group.is_some() && source_group.is_some() && target_group != source_group {
        return AliasRelation::Disjoint;
    }
    if target_space != source_space || target_width != source_width || target_unit != source_unit {
        return AliasRelation::Unknown(MemoryDependencyFallbackReason::IncomparableAddressSpaces);
    }
    let spans = intersect_spans(target_spans, source_spans);
    if spans.is_empty() {
        AliasRelation::Disjoint
    } else {
        AliasRelation::Overlap {
            address_space: *target_space,
            addressable_unit_bits: *target_unit,
            coverage: if *target_coverage == MemoryRangeCoverage::Exact
                && *source_coverage == MemoryRangeCoverage::Exact
            {
                MemoryRangeCoverage::Exact
            } else {
                MemoryRangeCoverage::ConservativeEnvelope
            },
            spans,
        }
    }
}

fn intersect_spans(left: &[MemoryUnitSpan], right: &[MemoryUnitSpan]) -> Vec<MemoryUnitSpan> {
    let mut intersections = Vec::new();
    let mut left_index = 0;
    let mut right_index = 0;
    while left_index < left.len() && right_index < right.len() {
        let a = left[left_index];
        let b = right[right_index];
        let start = u128::from(a.start.max(b.start));
        let end = a.end().min(b.end());
        if start < end {
            intersections.push(MemoryUnitSpan {
                start: start as u64,
                units: (end - start) as u64,
            });
        }
        if a.end() <= b.end() {
            left_index += 1;
        } else {
            right_index += 1;
        }
    }
    intersections
}

fn class_unresolved(access: &MemoryDependencyAccess) -> bool {
    access.classes.resolution == MemoryClassResolution::UnresolvedAllClasses
}

fn dependency_class(
    partitioning: &MemoryPartitioning,
    class: MemoryClassId,
) -> MemoryDependencyClass {
    match partitioning {
        MemoryPartitioning::WholeSpace => MemoryDependencyClass::WholeSpace,
        MemoryPartitioning::CallerAssumption { .. } => MemoryDependencyClass::CallerSelected(class),
    }
}

fn raw_class(class: MemoryDependencyClass) -> MemoryClassId {
    match class {
        MemoryDependencyClass::WholeSpace => MemoryClassId::WHOLE_SPACE,
        MemoryDependencyClass::CallerSelected(class) => class,
    }
}

fn evaluate_constants(fragment: &crate::ir::Fragment) -> BTreeMap<ValueId, u64> {
    let mut constants = BTreeMap::new();
    for (_, node) in fragment.nodes_with_ids() {
        let folded = fold_constant_node(node, fragment, &constants);
        if let Some((value, constant)) = folded {
            constants.insert(value, constant);
        }
    }
    constants
}

fn fold_constant_node(
    node: &Node,
    fragment: &crate::ir::Fragment,
    constants: &BTreeMap<ValueId, u64>,
) -> Option<(ValueId, u64)> {
    match node {
        Node::Const { dst, value } => {
            Some((*dst, *value & low_mask(fragment.value_bits[dst.0 as usize])))
        }
        Node::WideConst { dst, limbs, bits } if *bits <= 64 => {
            Some((*dst, limbs.first().copied().unwrap_or(0) & low_mask(*bits)))
        }
        Node::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        } => Some((
            *dst,
            fold_binop(
                *op,
                constants.get(a).copied()?,
                constants.get(b).copied()?,
                *bits,
            )?,
        )),
        Node::UnOp { dst, op, a, bits } => {
            Some((*dst, fold_unop(*op, constants.get(a).copied()?, *bits)?))
        }
        Node::Convert {
            dst,
            kind,
            a,
            to_bits,
        } if *to_bits <= 64 => {
            let from_bits = fragment.value_bits[a.0 as usize];
            let value = constants.get(a).copied()?;
            let value = match kind {
                crate::ir::ConvertKind::Zext | crate::ir::ConvertKind::Trunc => value,
                crate::ir::ConvertKind::Sext => sign_extend(value, from_bits),
            };
            Some((*dst, value & low_mask(*to_bits)))
        }
        _ => None,
    }
}

fn fold_binop(op: BinOp, a: u64, b: u64, bits: u16) -> Option<u64> {
    if bits == 0 || bits > 64 {
        return None;
    }
    let mask = low_mask(bits);
    let (a, b) = (a & mask, b & mask);
    let value = match op {
        BinOp::Add => a.wrapping_add(b),
        BinOp::Sub => a.wrapping_sub(b),
        BinOp::Mul => a.wrapping_mul(b),
        BinOp::UDiv if b != 0 => a / b,
        BinOp::URem if b != 0 => a % b,
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
        BinOp::AndNot => a & !b,
        BinOp::OrNot => a | !b,
        BinOp::Xnor => !(a ^ b),
        BinOp::Shl if b < u64::from(bits) => a << b,
        BinOp::LShr if b < u64::from(bits) => a >> b,
        BinOp::AShr if b < u64::from(bits) => (signed(a, bits) >> b) as u64,
        BinOp::Rol if b < u64::from(bits) => rotate_left(a, b as u32, bits),
        BinOp::Ror if b < u64::from(bits) => rotate_right(a, b as u32, bits),
        BinOp::UMin => a.min(b),
        BinOp::UMax => a.max(b),
        BinOp::SMin => signed(a, bits).min(signed(b, bits)) as u64,
        BinOp::SMax => signed(a, bits).max(signed(b, bits)) as u64,
        _ => return None,
    };
    Some(value & mask)
}

fn fold_unop(op: UnOp, a: u64, bits: u16) -> Option<u64> {
    if bits == 0 || bits > 64 {
        return None;
    }
    let mask = low_mask(bits);
    let a = a & mask;
    Some(
        match op {
            UnOp::Not => !a,
            UnOp::Neg => a.wrapping_neg(),
            UnOp::Bswap if bits == 16 => u64::from((a as u16).swap_bytes()),
            UnOp::Bswap if bits == 32 => u64::from((a as u32).swap_bytes()),
            UnOp::Bswap if bits == 64 => a.swap_bytes(),
            UnOp::BitReverse => a.reverse_bits() >> (64 - bits),
            _ => return None,
        } & mask,
    )
}

fn low_mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

fn signed(value: u64, bits: u16) -> i64 {
    sign_extend(value, bits) as i64
}

fn sign_extend(value: u64, bits: u16) -> u64 {
    if bits == 64 || value & (1_u64 << (bits - 1)) == 0 {
        value
    } else {
        value | !low_mask(bits)
    }
}

fn rotate_left(value: u64, amount: u32, bits: u16) -> u64 {
    if amount == 0 {
        return value;
    }
    let bits = u32::from(bits);
    ((value << amount) | (value >> (bits - amount))) & low_mask(bits as u16)
}

fn rotate_right(value: u64, amount: u32, bits: u16) -> u64 {
    if amount == 0 {
        return value;
    }
    let bits = u32::from(bits);
    ((value >> amount) | (value << (bits - amount))) & low_mask(bits as u16)
}

fn compare_edges(left: &MemoryDependencyEdge, right: &MemoryDependencyEdge) -> Ordering {
    left.target
        .cmp(&right.target)
        .then_with(|| compare_scopes(&left.scope, &right.scope))
        .then_with(|| left.source.cmp(&right.source))
}

fn compare_scopes(left: &MemoryDependencyScope, right: &MemoryDependencyScope) -> Ordering {
    scope_rank(left)
        .cmp(&scope_rank(right))
        .then_with(|| class_key(left.class()).cmp(&class_key(right.class())))
        .then_with(|| match (left, right) {
            (
                MemoryDependencyScope::Ranges {
                    address_space: left_space,
                    addressable_unit_bits: left_unit,
                    coverage: left_coverage,
                    spans: left_spans,
                    ..
                },
                MemoryDependencyScope::Ranges {
                    address_space: right_space,
                    addressable_unit_bits: right_unit,
                    coverage: right_coverage,
                    spans: right_spans,
                    ..
                },
            ) => address_space_key(*left_space)
                .cmp(&address_space_key(*right_space))
                .then_with(|| left_unit.cmp(right_unit))
                .then_with(|| coverage_rank(*left_coverage).cmp(&coverage_rank(*right_coverage)))
                .then_with(|| left_spans.cmp(right_spans)),
            (
                MemoryDependencyScope::WholeClass {
                    reason: left_reason,
                    ..
                },
                MemoryDependencyScope::WholeClass {
                    reason: right_reason,
                    ..
                },
            )
            | (
                MemoryDependencyScope::WholeMemory {
                    reason: left_reason,
                },
                MemoryDependencyScope::WholeMemory {
                    reason: right_reason,
                },
            ) => fallback_rank(*left_reason).cmp(&fallback_rank(*right_reason)),
            _ => Ordering::Equal,
        })
}

fn scope_rank(scope: &MemoryDependencyScope) -> u8 {
    match scope {
        MemoryDependencyScope::Ranges { .. } => 0,
        MemoryDependencyScope::WholeClass { .. } => 1,
        MemoryDependencyScope::WholeMemory { .. } => 2,
    }
}

fn class_key(class: Option<MemoryDependencyClass>) -> (u8, u32) {
    match class {
        Some(MemoryDependencyClass::WholeSpace) => (0, 0),
        Some(MemoryDependencyClass::CallerSelected(MemoryClassId(class))) => (1, class),
        None => (2, 0),
    }
}

fn address_space_key(space: AddrSpace) -> (u8, u16) {
    match space {
        AddrSpace::Data => (0, 0),
        AddrSpace::Code => (1, 0),
        AddrSpace::Io => (2, 0),
        AddrSpace::Vendor(value) => (3, value),
        _ => (4, 0),
    }
}

fn coverage_rank(coverage: MemoryRangeCoverage) -> u8 {
    match coverage {
        MemoryRangeCoverage::Exact => 0,
        MemoryRangeCoverage::ConservativeEnvelope => 1,
    }
}

fn fallback_rank(reason: MemoryDependencyFallbackReason) -> u8 {
    match reason {
        MemoryDependencyFallbackReason::UnresolvedTargetClass => 0,
        MemoryDependencyFallbackReason::UnresolvedSourceClass => 1,
        MemoryDependencyFallbackReason::UnknownTargetRange => 2,
        MemoryDependencyFallbackReason::UnknownSourceRange => 3,
        MemoryDependencyFallbackReason::IncomparableAddressSpaces => 4,
        MemoryDependencyFallbackReason::CallClobber => 5,
        MemoryDependencyFallbackReason::PermittedSubset => 6,
        MemoryDependencyFallbackReason::UnknownIfNonFaulting => 7,
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{
        AddrSpace, ControlEffect, IrEmitter, MemoryBitPattern, MemoryEndian, RegisterDesc,
        TransactionModel, TransferMask, TransferMaskUnit,
    };

    use super::*;
    use crate::ir::{BasicBlock, ExceptionalEdge, RtlEmitter, Terminator};

    const DATA: MemoryClassId = MemoryClassId(2);
    const AUX: MemoryClassId = MemoryClassId(9);

    struct AddressSpacePolicy {
        classes: Vec<MemoryClassId>,
    }

    impl AddressSpacePolicy {
        fn new() -> Self {
            Self {
                classes: vec![AUX, DATA],
            }
        }
    }

    impl MemoryPartitionPolicy for AddressSpacePolicy {
        fn assumption_label(&self) -> &str {
            "test:dependency-address-spaces"
        }

        fn classes(&self) -> &[MemoryClassId] {
            &self.classes
        }

        fn classify_request(&self, event: MemoryRequestEvent<'_>) -> MemoryClassSelection {
            match event.request.address_space {
                AddrSpace::Data => MemoryClassSelection::one(DATA),
                AddrSpace::Code => MemoryClassSelection::one(AUX),
                _ => MemoryClassSelection::Unclassified,
            }
        }
    }

    fn request(space: AddrSpace, bits: u16, unit_bits: u16) -> MemoryAccessRequest {
        MemoryAccessRequest::new(space, 64, bits, unit_bits, MemoryEndian::Little)
    }

    fn function(fragment: crate::ir::Fragment) -> Function {
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        function
    }

    fn site(event: crate::ir::EventId) -> EventSite {
        EventSite {
            block: BlockId(0),
            fragment: 0,
            event,
        }
    }

    fn event_matching(
        fragment: &crate::ir::Fragment,
        mut predicate: impl FnMut(&Node) -> bool,
    ) -> crate::ir::EventId {
        fragment
            .nodes_with_ids()
            .find_map(|(event, node)| predicate(node).then_some(event))
            .expect("matching test event")
    }

    #[test]
    fn known_ranges_skip_disjoint_definitions_and_feed_backward_slices() {
        let mut emitter = RtlEmitter::new();
        let first_address = emitter.imm(0x1000, 64);
        let value = emitter.imm(7, 32);
        emitter.store(first_address, value, request(AddrSpace::Data, 32, 8));
        let second_address = emitter.imm(0x2000, 64);
        emitter.store(second_address, value, request(AddrSpace::Data, 32, 8));
        let _ = emitter.load(first_address, request(AddrSpace::Data, 32, 8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let first_store = event_matching(
            &fragment,
            |node| matches!(node, Node::Store { addr, .. } if *addr == first_address),
        );
        let second_store = event_matching(
            &fragment,
            |node| matches!(node, Node::Store { addr, .. } if *addr == second_address),
        );
        let load = event_matching(
            &fragment,
            |node| matches!(node, Node::Load { addr, .. } if *addr == first_address),
        );
        let graph = MemoryDependencyGraph::build(&function(fragment), Default::default()).unwrap();

        let incoming = graph
            .dependencies_for(site(load), &MemoryDependencyQuery::all())
            .unwrap();
        assert_eq!(incoming.len(), 1);
        assert_eq!(
            incoming[0].source,
            MemoryDependencySource::Event(site(first_store))
        );
        assert!(!graph.edges().iter().any(|edge| {
            edge.target == site(load)
                && edge.source == MemoryDependencySource::Event(site(second_store))
        }));
        assert!(matches!(
            incoming[0].scope,
            MemoryDependencyScope::Ranges {
                spans: ref ranges,
                ..
            } if ranges == &[MemoryUnitSpan { start: 0x1000, units: 4 }]
        ));

        let slice = graph
            .backward_slice(
                [site(load)],
                &MemoryDependencyQuery::all(),
                Default::default(),
            )
            .unwrap();
        assert_eq!(slice.events(), &[site(first_store), site(load)]);
        assert!(slice
            .boundaries()
            .contains(&MemoryDependencySource::FunctionEntry));
    }

    #[test]
    fn constant_masks_project_holes_and_unknown_masks_use_an_envelope() {
        let mut masked = request(AddrSpace::Data, 32, 8);
        masked.transfer_mask = TransferMask::Constant {
            unit: TransferMaskUnit::Byte,
            enabled: MemoryBitPattern::new(4, &[0b0101]).unwrap(),
        };
        let mut emitter = RtlEmitter::new();
        let base = emitter.imm(0x3000, 64);
        let hole = emitter.imm(0x3001, 64);
        let selected = emitter.imm(0x3002, 64);
        let value = emitter.imm(0xaa, 32);
        emitter.store(base, value, masked);
        let _ = emitter.load(hole, request(AddrSpace::Data, 8, 8));
        let _ = emitter.load(selected, request(AddrSpace::Data, 8, 8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let store = event_matching(&fragment, |node| matches!(node, Node::Store { .. }));
        let hole_load = event_matching(
            &fragment,
            |node| matches!(node, Node::Load { addr, .. } if *addr == hole),
        );
        let selected_load = event_matching(
            &fragment,
            |node| matches!(node, Node::Load { addr, .. } if *addr == selected),
        );
        let graph = MemoryDependencyGraph::build(&function(fragment), Default::default()).unwrap();
        assert!(matches!(
            &graph.accesses()[&site(store)].range,
            MemoryDependencyRange::Known { spans, coverage: MemoryRangeCoverage::Exact, .. }
                if spans == &vec![
                    MemoryUnitSpan { start: 0x3000, units: 1 },
                    MemoryUnitSpan { start: 0x3002, units: 1 },
                ]
        ));
        assert_eq!(
            graph
                .dependencies_for(site(hole_load), &MemoryDependencyQuery::all())
                .unwrap()[0]
                .source,
            MemoryDependencySource::FunctionEntry
        );
        assert_eq!(
            graph
                .dependencies_for(site(selected_load), &MemoryDependencyQuery::all())
                .unwrap()[0]
                .source,
            MemoryDependencySource::Event(site(store))
        );

        let mut unknown_mask = request(AddrSpace::Data, 32, 8);
        unknown_mask.transfer_mask = TransferMask::Unknown {
            unit: TransferMaskUnit::Byte,
        };
        let mut emitter = RtlEmitter::new();
        let base = emitter.imm(0x4000, 64);
        let value = emitter.imm(1, 32);
        emitter.store(base, value, unknown_mask);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let store = event_matching(&fragment, |node| matches!(node, Node::Store { .. }));
        let graph = MemoryDependencyGraph::build(&function(fragment), Default::default()).unwrap();
        assert!(matches!(
            &graph.accesses()[&site(store)].range,
            MemoryDependencyRange::Known {
                coverage: MemoryRangeCoverage::ConservativeEnvelope,
                spans,
                ..
            } if spans == &[MemoryUnitSpan { start: 0x4000, units: 4 }]
        ));

        let endian_mask = TransferMask::Constant {
            unit: TransferMaskUnit::Byte,
            enabled: MemoryBitPattern::new(4, &[1]).unwrap(),
        };
        let mut emitter = RtlEmitter::new();
        let base = emitter.imm(0x4100, 64);
        let value = emitter.imm(1, 32);
        let mut big = request(AddrSpace::Data, 32, 8);
        big.endian = MemoryEndian::Big;
        big.transfer_mask = endian_mask.clone();
        emitter.store(base, value, big);
        let mut unknown = request(AddrSpace::Data, 32, 8);
        unknown.endian = MemoryEndian::Unknown;
        unknown.transfer_mask = endian_mask;
        emitter.store(base, value, unknown);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let stores = fragment
            .nodes_with_ids()
            .filter_map(|(event, node)| matches!(node, Node::Store { .. }).then_some(event))
            .collect::<Vec<_>>();
        let graph = MemoryDependencyGraph::build(&function(fragment), Default::default()).unwrap();
        assert!(matches!(
            &graph.accesses()[&site(stores[0])].range,
            MemoryDependencyRange::Known {
                coverage: MemoryRangeCoverage::Exact,
                spans,
                ..
            } if spans == &[MemoryUnitSpan { start: 0x4103, units: 1 }]
        ));
        assert!(matches!(
            &graph.accesses()[&site(stores[1])].range,
            MemoryDependencyRange::Known {
                coverage: MemoryRangeCoverage::ConservativeEnvelope,
                spans,
                ..
            } if spans == &[
                MemoryUnitSpan { start: 0x4100, units: 1 },
                MemoryUnitSpan { start: 0x4103, units: 1 },
            ]
        ));
    }

    #[test]
    fn word_addressed_ranges_compare_in_addressable_units() {
        let mut emitter = RtlEmitter::new();
        let base = emitter.imm(0x20, 64);
        let overlap = emitter.imm(0x21, 64);
        let disjoint = emitter.imm(0x22, 64);
        let value = emitter.imm(1, 32);
        emitter.store(base, value, request(AddrSpace::Data, 32, 16));
        let _ = emitter.load(overlap, request(AddrSpace::Data, 16, 16));
        let _ = emitter.load(disjoint, request(AddrSpace::Data, 16, 16));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let store = event_matching(&fragment, |node| matches!(node, Node::Store { .. }));
        let overlapping_load = event_matching(
            &fragment,
            |node| matches!(node, Node::Load { addr, .. } if *addr == overlap),
        );
        let disjoint_load = event_matching(
            &fragment,
            |node| matches!(node, Node::Load { addr, .. } if *addr == disjoint),
        );
        let graph = MemoryDependencyGraph::build(&function(fragment), Default::default()).unwrap();
        assert!(matches!(
            &graph.accesses()[&site(store)].range,
            MemoryDependencyRange::Known { addressable_unit_bits: 16, spans, .. }
                if spans == &[MemoryUnitSpan { start: 0x20, units: 2 }]
        ));
        assert_eq!(
            graph
                .dependencies_for(site(overlapping_load), &MemoryDependencyQuery::all())
                .unwrap()[0]
                .source,
            MemoryDependencySource::Event(site(store))
        );
        assert_eq!(
            graph
                .dependencies_for(site(disjoint_load), &MemoryDependencyQuery::all())
                .unwrap()[0]
                .source,
            MemoryDependencySource::FunctionEntry
        );
    }

    #[test]
    fn modular_wrap_and_empty_masks_remain_exact() {
        let mut emitter = RtlEmitter::new();
        let wrapping_address = emitter.imm(0xff, 8);
        let value = emitter.imm(1, 16);
        let mut wrapping_request = request(AddrSpace::Data, 16, 8);
        wrapping_request.address_width_bits = 8;
        emitter.store(wrapping_address, value, wrapping_request);
        let zero_address = emitter.imm(0x40, 8);
        let empty_value = emitter.imm(0, 8);
        let mut empty_request = request(AddrSpace::Data, 8, 8);
        empty_request.address_width_bits = 8;
        empty_request.transfer_mask = TransferMask::Constant {
            unit: TransferMaskUnit::Byte,
            enabled: MemoryBitPattern::new(1, &[0]).unwrap(),
        };
        emitter.store(zero_address, empty_value, empty_request);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let stores = fragment
            .nodes_with_ids()
            .filter_map(|(event, node)| matches!(node, Node::Store { .. }).then_some(event))
            .collect::<Vec<_>>();
        let graph = MemoryDependencyGraph::build(&function(fragment), Default::default()).unwrap();
        assert!(matches!(
            &graph.accesses()[&site(stores[0])].range,
            MemoryDependencyRange::Known { spans, .. }
                if spans == &vec![
                    MemoryUnitSpan { start: 0, units: 1 },
                    MemoryUnitSpan { start: 0xff, units: 1 },
                ]
        ));
        assert!(matches!(
            &graph.accesses()[&site(stores[1])].range,
            MemoryDependencyRange::Known { spans, .. } if spans.is_empty()
        ));
        assert!(!graph
            .edges()
            .iter()
            .any(|edge| edge.target == site(stores[1])));
    }

    #[test]
    fn dynamic_addresses_and_opaque_effects_retain_whole_space_edges() {
        let mut emitter = RtlEmitter::new();
        let known = emitter.imm(0x5000, 64);
        let value = emitter.imm(1, 8);
        emitter.store(known, value, request(AddrSpace::Data, 8, 8));
        let dynamic = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let _ = emitter.load(dynamic, request(AddrSpace::Data, 8, 8));
        emitter.intrinsic("opaque-memory", &[], &[]);
        let _ = emitter.load(known, request(AddrSpace::Data, 8, 8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let store = event_matching(&fragment, |node| matches!(node, Node::Store { .. }));
        let dynamic_load = event_matching(
            &fragment,
            |node| matches!(node, Node::Load { addr, .. } if *addr == dynamic),
        );
        let intrinsic = event_matching(&fragment, |node| {
            matches!(node, Node::Intrinsic { .. } | Node::IntrinsicMulti { .. })
        });
        let final_load = fragment
            .nodes_with_ids()
            .filter_map(|(event, node)| matches!(node, Node::Load { .. }).then_some(event))
            .last()
            .unwrap();
        let graph = MemoryDependencyGraph::build(&function(fragment), Default::default()).unwrap();

        let dynamic_edge = graph
            .dependencies_for(site(dynamic_load), &MemoryDependencyQuery::all())
            .unwrap()[0];
        assert_eq!(
            dynamic_edge.source,
            MemoryDependencySource::Event(site(store))
        );
        assert!(matches!(
            dynamic_edge.scope,
            MemoryDependencyScope::WholeClass {
                class: MemoryDependencyClass::WholeSpace,
                reason: MemoryDependencyFallbackReason::UnknownTargetRange,
            }
        ));
        let opaque_edge = graph
            .dependencies_for(site(final_load), &MemoryDependencyQuery::all())
            .unwrap()[0];
        assert_eq!(
            opaque_edge.source,
            MemoryDependencySource::Event(site(intrinsic))
        );
        assert!(matches!(
            opaque_edge.scope,
            MemoryDependencyScope::WholeClass {
                reason: MemoryDependencyFallbackReason::UnknownSourceRange,
                ..
            }
        ));
    }

    #[test]
    fn caller_classes_are_typed_and_unclassified_edges_ignore_class_filters() {
        let policy = AddressSpacePolicy::new();
        let mut emitter = RtlEmitter::new();
        let data_address = emitter.imm(0x6000, 64);
        let aux_address = emitter.imm(0x7000, 64);
        let unknown_address = emitter.imm(0x8000, 64);
        let value = emitter.imm(1, 8);
        emitter.store(data_address, value, request(AddrSpace::Data, 8, 8));
        emitter.store(aux_address, value, request(AddrSpace::Code, 8, 8));
        let _ = emitter.load(data_address, request(AddrSpace::Data, 8, 8));
        emitter.store(unknown_address, value, request(AddrSpace::Vendor(3), 8, 8));
        let _ = emitter.load(data_address, request(AddrSpace::Data, 8, 8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let data_store = event_matching(
            &fragment,
            |node| matches!(node, Node::Store { addr, .. } if *addr == data_address),
        );
        let unknown_store = event_matching(
            &fragment,
            |node| matches!(node, Node::Store { addr, .. } if *addr == unknown_address),
        );
        let data_loads = fragment
            .nodes_with_ids()
            .filter_map(|(event, node)| {
                matches!(node, Node::Load { addr, .. } if *addr == data_address).then_some(event)
            })
            .collect::<Vec<_>>();
        let graph = MemoryDependencyGraph::build_with_partition(
            &function(fragment),
            &policy,
            Default::default(),
        )
        .unwrap();
        assert_eq!(
            graph.accesses()[&site(data_store)].classes,
            MemoryDependencyClasses {
                resolution: MemoryClassResolution::CallerSelected,
                classes: vec![MemoryDependencyClass::CallerSelected(DATA)],
            }
        );
        assert_eq!(
            graph
                .dependencies_for(site(data_loads[0]), &MemoryDependencyQuery::all())
                .unwrap()[0]
                .source,
            MemoryDependencySource::Event(site(data_store))
        );

        let data_only = MemoryDependencyQuery::for_classes(
            MemoryDependencyScopes::ALL,
            [MemoryDependencyClass::CallerSelected(DATA)],
        );
        let final_edges = graph
            .dependencies_for(site(data_loads[1]), &data_only)
            .unwrap();
        assert!(final_edges.iter().any(|edge| {
            edge.source == MemoryDependencySource::Event(site(unknown_store))
                && matches!(edge.scope, MemoryDependencyScope::WholeMemory { .. })
        }));
    }

    #[test]
    fn calls_and_limits_remain_explicit_and_fallible() {
        let mut call = BasicBlock::new(BlockId(0), 0x9000);
        call.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0xa000),
            continuation: Some(crate::ir::test_cfg_block(BlockId(1))),
        };
        let mut continuation = BasicBlock::new(BlockId(1), 0x9001);
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let _ = emitter.load(address, request(AddrSpace::Data, 8, 8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let load = event_matching(&fragment, |node| matches!(node, Node::Load { .. }));
        continuation.fragments.push(fragment);
        continuation.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(call);
        function.insert_block(continuation);
        function.mark_complete().unwrap();

        let graph = MemoryDependencyGraph::build(&function, Default::default()).unwrap();
        let edge = graph
            .dependencies_for(
                EventSite {
                    block: BlockId(1),
                    fragment: 0,
                    event: load,
                },
                &MemoryDependencyQuery::all(),
            )
            .unwrap()[0];
        assert_eq!(edge.source, MemoryDependencySource::Call(BlockId(0)));
        assert!(matches!(
            edge.scope,
            MemoryDependencyScope::WholeClass {
                reason: MemoryDependencyFallbackReason::CallClobber,
                ..
            }
        ));

        let limits = MemoryDependencyLimits {
            max_token_visits: 0,
            ..MemoryDependencyLimits::default()
        };
        assert!(matches!(
            MemoryDependencyGraph::build(&function, limits),
            Err(MemoryDependencyError::LimitExceeded {
                kind: MemoryDependencyLimitKind::TokenVisits,
                limit: 0,
            })
        ));
        let mut incomplete = function.clone();
        incomplete.completion = Completion::Incomplete;
        assert!(MemoryDependencyGraph::build(&incomplete, Default::default()).is_err());
    }

    #[test]
    fn dependency_graph_rejects_open_world_indirect_cfg() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let _ = emitter.load(address, request(AddrSpace::Data, 8, 8));
        let target = emitter.imm(0x2000, 64);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Jump(crate::ir::CfgTarget::Indirect {
            value: Some(crate::ir::BlockValue {
                fragment: 0,
                value: target,
            }),
            context: crate::ir::test_decode_edge(),
        });
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        assert!(matches!(
            MemoryDependencyGraph::build(&function, Default::default()),
            Err(MemoryDependencyError::MemorySsa(
                ConservativeMemoryError::Function(FunctionError::UnresolvedIndirectTarget(
                    BlockId(0)
                ))
            ))
        ));
    }

    #[test]
    fn permitted_subset_successors_are_explicit_fallback_boundaries() {
        let mut emitter = RtlEmitter::new();
        emitter.set_transaction_model(TransactionModel::PermittedMemorySubset);
        let address = emitter.imm(0x1200, 64);
        let value = emitter.imm(1, 8);
        emitter.store(address, value, request(AddrSpace::Data, 8, 8));
        let _ = emitter.load(address, request(AddrSpace::Data, 8, 8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let fault = event_matching(&fragment, |node| matches!(node, Node::Load { .. }));
        let fault_site = site(fault);
        let mut source = BasicBlock::new(BlockId(0), 0x1100);
        source.fragments.push(fragment);
        source.terminator = Terminator::Return { target: None };
        source
            .exceptional_edges
            .push(ExceptionalEdge::unresolved(fault_site, BlockId(1)));

        let mut unwind = BasicBlock::new(BlockId(1), 0x1110);
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1200, 64);
        let _ = emitter.load(address, request(AddrSpace::Data, 8, 8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let unwind_load = event_matching(&fragment, |node| matches!(node, Node::Load { .. }));
        unwind.fragments.push(fragment);
        unwind.terminator = Terminator::Return { target: None };

        let mut function = Function::new(BlockId(0));
        function.insert_block(source);
        function.insert_block(unwind);
        function.mark_complete().unwrap();
        let graph = MemoryDependencyGraph::build(&function, Default::default()).unwrap();
        let edge = graph
            .dependencies_for(
                EventSite {
                    block: BlockId(1),
                    fragment: 0,
                    event: unwind_load,
                },
                &MemoryDependencyQuery::all(),
            )
            .unwrap()[0];
        assert_eq!(
            edge.source,
            MemoryDependencySource::PermittedSubset(fault_site)
        );
        assert!(matches!(
            edge.scope,
            MemoryDependencyScope::WholeClass {
                reason: MemoryDependencyFallbackReason::PermittedSubset,
                ..
            }
        ));
    }
}
