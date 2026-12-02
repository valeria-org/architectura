//! Stable instruction-local event identities and dependency graphs.
//!
//! The RTL keeps its compact ordered node vector.  This module presents that
//! vector (and its terminal control effect) as an explicit event graph without
//! duplicating mutable graph state inside [`Fragment`](crate::ir::Fragment).

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use architectura_core::{
    ControlDestination, ControlGuard, ControlLinkValue, ControlTarget, ControlTransferInner,
    ControlTransferKind, OpaqueInputRole, RegisterDesc, RegisterRole, SemanticControl,
};

use crate::ir::function::BlockId;
use crate::ir::ir::{Fragment, Node, ValueId};

/// Compatibility name for the stable identity historically exposed as
/// [`NodeId`](crate::ir::NodeId).
pub use crate::ir::ir::NodeId as EventId;

impl EventId {
    /// Identity reserved for the final control effect of every fragment.
    ///
    /// Node identity validation rejects this value, leaving the terminal event
    /// stable even when optimizers remove or reorder storage for pure nodes.
    pub const TERMINAL: Self = Self(u32::MAX);
}

/// Position in the architecturally ordered instruction-local event stream.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct EventOrdinal(pub usize);

/// The two event classes currently represented by an instruction fragment.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum EventClass {
    Node,
    Terminal,
}

/// Stable identity and current stream position of an event.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct EventIdentity {
    pub id: EventId,
    pub ordinal: EventOrdinal,
    pub class: EventClass,
}

/// Borrowed operation associated with an [`EventIdentity`].
#[derive(Clone, Copy, Debug)]
pub enum EventOperation<'a> {
    Node(&'a Node),
    Terminal(&'a SemanticControl<ValueId>),
}

impl EventOperation<'_> {
    /// Whether this event can take an exceptional edge.
    pub fn may_fault(self) -> bool {
        match self {
            Self::Node(node) => node.may_fault(),
            Self::Terminal(control) => matches!(
                control.kind(),
                ControlTransferKind::Trap | ControlTransferKind::ConditionalTrap
            ),
        }
    }

    /// Fault kind fixed by an explicit fault/trap event. Memory and intrinsic
    /// events may fault without prescribing one architecture-neutral kind.
    pub fn declared_fault_kind(self) -> Option<architectura_core::FaultKind> {
        match self {
            Self::Node(Node::Fault { kind } | Node::TrapIf { kind, .. }) => Some(*kind),
            Self::Terminal(control) => control.edges()?.successors().iter().find_map(|successor| {
                match successor.destination() {
                    ControlDestination::Trap(trap) => Some(trap.kind()),
                    _ => None,
                }
            }),
            Self::Node(_) => None,
        }
    }

    /// Whether this is an RTL node with a memory read, mutation, or ordering
    /// effect. Terminal control events are never memory events.
    pub fn is_memory_event(self) -> bool {
        matches!(self, Self::Node(node) if is_memory_event(node))
    }

    /// Whether this event may mutate guest memory.
    pub fn mutates_memory(self) -> bool {
        match self {
            Self::Node(
                Node::Store { .. }
                | Node::StoreCond { .. }
                | Node::AtomicRmw { .. }
                | Node::AtomicCmpxchg { .. }
                | Node::StoreExcl { .. },
            ) => true,
            Self::Node(Node::Intrinsic { descriptor, .. })
            | Self::Node(Node::IntrinsicMulti { descriptor, .. }) => descriptor.may_write_memory(),
            Self::Node(_) | Self::Terminal(_) => false,
        }
    }
}

/// Borrowed view of one event in a fragment.
#[derive(Clone, Copy, Debug)]
pub struct Event<'a> {
    pub identity: EventIdentity,
    pub origin: crate::ir::OriginId,
    pub operation: EventOperation<'a>,
}

/// Function-level location using a stable event identity rather than a vector
/// index. Index-based [`NodeSite`](crate::ir::NodeSite) is reserved for transient,
/// fragment-local SSA bookkeeping.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct EventSite {
    pub block: BlockId,
    pub fragment: usize,
    pub event: EventId,
}

/// Origin of a dependency.  Derived edges follow directly from RTL roles;
/// declared edges are reserved for architecture-authored constraints that are
/// not recoverable from value flow alone.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum EdgeOrigin {
    Derived,
    Declared,
}

/// Source vertex for an instruction-local dependency.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DependencySource {
    InstructionEntry,
    Event(EventId),
}

/// Why one event must precede or supply another event.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DependencyKind {
    Value(ValueId),
    Address(ValueId),
    ControlPredicate(ValueId),
    IndirectTarget(ValueId),
    /// Runtime selector of a first-class indexed architectural register bank.
    RegisterIndex(ValueId),
    RegisterSlice(RegisterDesc),
    Flag(RegisterDesc),
    MemoryVersion,
    /// Local exclusive-monitor dependency, separate from guest byte memory.
    ReservationState(architectura_core::ReservationId),
    EffectOrder,
    FaultOrder,
}

/// One directed dependency whose target is always an event.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DependencyEdge {
    pub source: DependencySource,
    pub target: EventId,
    pub kind: DependencyKind,
    pub origin: EdgeOrigin,
}

/// An owned, instruction-local event graph snapshot.
#[derive(Clone, Debug)]
pub struct EventGraph {
    events: Vec<EventIdentity>,
    dependencies: Vec<DependencyEdge>,
}

impl EventGraph {
    /// Construct a graph for validation or for adding future declared edges.
    pub fn new(events: Vec<EventIdentity>, dependencies: Vec<DependencyEdge>) -> Self {
        Self {
            events,
            dependencies,
        }
    }

    pub fn events(&self) -> &[EventIdentity] {
        &self.events
    }

    pub fn dependencies(&self) -> &[DependencyEdge] {
        &self.dependencies
    }

    pub fn into_dependencies(self) -> Vec<DependencyEdge> {
        self.dependencies
    }

    /// Check identity, endpoint, ordering, uniqueness, and acyclicity
    /// invariants independently of a [`Fragment`].
    pub fn validate(&self) -> Result<(), EventGraphError> {
        const REPEATED_ID: u8 = 1;
        const REPEATED_ORDINAL: u8 = 2;

        let count = self.events.len();
        // Sorting `(key, position)` pairs makes repeats adjacent; every member
        // of a run but the first-positioned one repeats an earlier event, so
        // the in-order scan below reports the same first error as an
        // incremental set would.
        let mut by_id: Vec<(EventId, usize)> = self
            .events
            .iter()
            .enumerate()
            .map(|(position, event)| (event.id, position))
            .collect();
        by_id.sort_unstable();
        let mut by_ordinal: Vec<(EventOrdinal, usize)> = self
            .events
            .iter()
            .enumerate()
            .map(|(position, event)| (event.ordinal, position))
            .collect();
        by_ordinal.sort_unstable();
        let mut repeated = vec![0u8; count];
        for pair in by_id.windows(2) {
            if pair[0].0 == pair[1].0 {
                repeated[pair[1].1] |= REPEATED_ID;
            }
        }
        for pair in by_ordinal.windows(2) {
            if pair[0].0 == pair[1].0 {
                repeated[pair[1].1] |= REPEATED_ORDINAL;
            }
        }

        let mut terminals = 0usize;
        for (event, repeated) in self.events.iter().zip(&repeated) {
            if repeated & REPEATED_ID != 0 {
                return Err(EventGraphError::DuplicateEventId(event.id));
            }
            if repeated & REPEATED_ORDINAL != 0 {
                return Err(EventGraphError::DuplicateOrdinal(event.ordinal));
            }
            match event.class {
                EventClass::Node if event.id == EventId::TERMINAL => {
                    return Err(EventGraphError::ReservedTerminalId)
                }
                EventClass::Terminal => {
                    terminals += 1;
                    if event.id != EventId::TERMINAL {
                        return Err(EventGraphError::InvalidTerminalId(event.id));
                    }
                }
                EventClass::Node => {}
            }
        }
        if terminals != 1 {
            return Err(EventGraphError::TerminalCount(terminals));
        }
        // `count` distinct ordinals cover `0..count` exactly when none is out
        // of that range.
        if self.events.iter().any(|event| event.ordinal.0 >= count) {
            return Err(EventGraphError::NonContiguousOrdinals);
        }
        // Identities are unique from here on, so a search finds the one event.
        let ordinal_of = |id: EventId| {
            by_id
                .binary_search_by_key(&id, |&(id, _)| id)
                .ok()
                .map(|index| self.events[by_id[index].1].ordinal.0)
        };
        let terminal = ordinal_of(EventId::TERMINAL).expect("one terminal event was counted");
        let expected_terminal = EventOrdinal(count - 1);
        if terminal != expected_terminal.0 {
            return Err(EventGraphError::TerminalNotLast {
                actual: EventOrdinal(terminal),
                expected: expected_terminal,
            });
        }

        let repeated_edges = repeated_dependencies(&self.dependencies);
        // Ordinals of each edge's endpoints; `None` is instruction entry.
        let mut endpoints = Vec::with_capacity(self.dependencies.len());
        for (edge, &repeated) in self.dependencies.iter().zip(&repeated_edges) {
            let target =
                ordinal_of(edge.target).ok_or(EventGraphError::MissingTarget(edge.target))?;
            let source = match edge.source {
                DependencySource::Event(source) => {
                    let ordinal =
                        ordinal_of(source).ok_or(EventGraphError::MissingSource(source))?;
                    if source == edge.target {
                        return Err(EventGraphError::SelfDependency(source));
                    }
                    Some(ordinal)
                }
                DependencySource::InstructionEntry => None,
            };
            if repeated {
                return Err(EventGraphError::DuplicateDependency {
                    source: edge.source,
                    target: edge.target,
                    kind: edge.kind,
                });
            }
            endpoints.push((source, target));
        }

        // Ordinals are a permutation of `0..count`, so a graph whose edges all
        // run forward is acyclic. Otherwise a cycle takes precedence over the
        // first backward edge.
        let backward = |&(source, target): &(Option<usize>, usize)| {
            source.is_some_and(|source| source >= target)
        };
        if let Some(index) = endpoints.iter().position(backward) {
            if dependency_cycle(count, &endpoints) {
                return Err(EventGraphError::CyclicDependencies);
            }
            let DependencySource::Event(source) = self.dependencies[index].source else {
                unreachable!("instruction entry never runs backward");
            };
            return Err(EventGraphError::NonForwardDependency {
                source,
                target: self.dependencies[index].target,
            });
        }
        Ok(())
    }
}

/// Above this many edges sharing a source and target, duplicate detection
/// switches from a linear scan to the standard (DoS-resistant) hash set, so
/// an adversarial graph stays near-linear.
const LINEAR_DEDUP_LIMIT: usize = 16;

/// For each edge, whether an earlier edge has the same source, target, and
/// kind.
fn repeated_dependencies(dependencies: &[DependencyEdge]) -> Vec<bool> {
    fn source_key(source: DependencySource) -> (bool, u32) {
        match source {
            DependencySource::InstructionEntry => (false, 0),
            DependencySource::Event(id) => (true, id.0),
        }
    }
    let mut repeated = vec![false; dependencies.len()];
    // Group edges by endpoints; within a group, positions stay ascending.
    let mut order: Vec<usize> = (0..dependencies.len()).collect();
    order.sort_unstable_by_key(|&index| {
        let edge = &dependencies[index];
        (edge.target, source_key(edge.source), index)
    });
    let same_endpoints = |a: &usize, b: &usize| {
        dependencies[*a].target == dependencies[*b].target
            && dependencies[*a].source == dependencies[*b].source
    };
    for group in order.chunk_by(same_endpoints) {
        if group.len() <= LINEAR_DEDUP_LIMIT {
            for (offset, &index) in group.iter().enumerate() {
                let kind = dependencies[index].kind;
                repeated[index] = group[..offset]
                    .iter()
                    .any(|&earlier| dependencies[earlier].kind == kind);
            }
        } else {
            let mut kinds = HashSet::with_capacity(group.len());
            for &index in group {
                repeated[index] = !kinds.insert(dependencies[index].kind);
            }
        }
    }
    repeated
}

/// Structural failure in an instruction-local event graph.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum EventGraphError {
    DuplicateEventId(EventId),
    DuplicateOrdinal(EventOrdinal),
    ReservedTerminalId,
    InvalidTerminalId(EventId),
    TerminalCount(usize),
    NonContiguousOrdinals,
    TerminalNotLast {
        actual: EventOrdinal,
        expected: EventOrdinal,
    },
    MissingSource(EventId),
    MissingTarget(EventId),
    MissingValueProducer(ValueId),
    SelfDependency(EventId),
    DuplicateDependency {
        source: DependencySource,
        target: EventId,
        kind: DependencyKind,
    },
    NonForwardDependency {
        source: EventId,
        target: EventId,
    },
    CyclicDependencies,
    UnsupportedControlEffect,
}

impl fmt::Display for EventGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateEventId(id) => write!(f, "duplicate event identity {id:?}"),
            Self::DuplicateOrdinal(ordinal) => write!(f, "duplicate event ordinal {ordinal:?}"),
            Self::ReservedTerminalId => {
                f.write_str("node uses the reserved terminal event identity")
            }
            Self::InvalidTerminalId(id) => write!(f, "terminal event has invalid identity {id:?}"),
            Self::TerminalCount(count) => write!(f, "event graph contains {count} terminal events"),
            Self::NonContiguousOrdinals => {
                f.write_str("event ordinals are not contiguous from instruction entry")
            }
            Self::TerminalNotLast { actual, expected } => write!(
                f,
                "terminal event ordinal is {actual:?}, expected final ordinal {expected:?}"
            ),
            Self::MissingSource(id) => write!(f, "dependency source {id:?} does not exist"),
            Self::MissingTarget(id) => write!(f, "dependency target {id:?} does not exist"),
            Self::MissingValueProducer(value) => {
                write!(f, "dependency value {value:?} has no producer")
            }
            Self::SelfDependency(id) => write!(f, "event {id:?} depends on itself"),
            Self::DuplicateDependency {
                source,
                target,
                kind,
            } => write!(
                f,
                "duplicate dependency {source:?} -> {target:?} ({kind:?})"
            ),
            Self::NonForwardDependency { source, target } => write!(
                f,
                "dependency {source:?} -> {target:?} violates event order"
            ),
            Self::CyclicDependencies => f.write_str("event dependencies contain a cycle"),
            Self::UnsupportedControlEffect => f.write_str(
                "cannot derive dependencies for a future unified control-record variant",
            ),
        }
    }
}

impl std::error::Error for EventGraphError {}

pub(crate) fn derive_event_graph(fragment: &Fragment) -> Result<EventGraph, EventGraphError> {
    // The same identities as `Fragment::events`, without resolving origins.
    let events = fragment
        .nodes_with_ids()
        .enumerate()
        .map(|(ordinal, (id, _))| EventIdentity {
            id,
            ordinal: EventOrdinal(ordinal),
            class: EventClass::Node,
        })
        .chain(std::iter::once(EventIdentity {
            id: EventId::TERMINAL,
            ordinal: EventOrdinal(fragment.nodes.len()),
            class: EventClass::Terminal,
        }))
        .collect::<Vec<_>>();
    let mut producers = Producers::new(fragment.value_bits.len());
    let mut edges = DerivedEdges::default();
    let mut last_memory = DependencySource::InstructionEntry;
    let mut last_effect = DependencySource::InstructionEntry;
    let mut last_fault = DependencySource::InstructionEntry;
    let mut last_reservation = BTreeMap::new();

    for (id, node) in fragment.nodes_with_ids() {
        edges.begin_target();
        for (index, input) in node.inputs().into_iter().enumerate() {
            let source = producers.producer(input)?;
            edges.push(DependencyEdge {
                source: DependencySource::Event(source),
                target: id,
                kind: input_dependency_kind(node, index, input),
                origin: EdgeOrigin::Derived,
            });
        }
        for output in node.outputs() {
            producers.define(output, id);
        }

        if let Node::ReadReg { reg, .. } = node {
            let kind = if reg.id.role == RegisterRole::Flag {
                DependencyKind::Flag(*reg)
            } else {
                DependencyKind::RegisterSlice(*reg)
            };
            edges.push_order_edge(DependencySource::InstructionEntry, id, kind);
        }

        if let Some(reservation) = reservation_monitor(node) {
            let previous = last_reservation
                .insert(reservation, DependencySource::Event(id))
                .unwrap_or(DependencySource::InstructionEntry);
            edges.push_order_edge(previous, id, DependencyKind::ReservationState(reservation));
        }
        if is_memory_event(node) {
            edges.push_order_edge(last_memory, id, DependencyKind::MemoryVersion);
            last_memory = DependencySource::Event(id);
        }
        if is_observable_effect(node) {
            edges.push_order_edge(last_effect, id, DependencyKind::EffectOrder);
            last_effect = DependencySource::Event(id);
        }
        if node.may_fault() {
            edges.push_order_edge(last_fault, id, DependencyKind::FaultOrder);
            last_fault = DependencySource::Event(id);
        }
    }

    edges.begin_target();
    derive_terminal_dependencies(fragment, &producers, &mut edges)?;
    edges.push_order_edge(last_effect, EventId::TERMINAL, DependencyKind::EffectOrder);
    if matches!(
        fragment.control.kind(),
        ControlTransferKind::Trap | ControlTransferKind::ConditionalTrap
    ) {
        edges.push_order_edge(last_fault, EventId::TERMINAL, DependencyKind::FaultOrder);
    }

    let graph = EventGraph::new(events, edges.edges);
    graph.validate()?;
    Ok(graph)
}

/// The event producing each value, indexed directly by value identity.
///
/// Identities inside the fragment's type table are dense; any other (from a
/// malformed fragment) is kept in an ordered map so its size never scales
/// with an untrusted identity.
struct Producers {
    dense: Vec<Option<EventId>>,
    sparse: BTreeMap<ValueId, EventId>,
}

impl Producers {
    fn new(values: usize) -> Self {
        Self {
            dense: vec![None; values],
            sparse: BTreeMap::new(),
        }
    }

    fn define(&mut self, value: ValueId, event: EventId) {
        match self.dense.get_mut(value.0 as usize) {
            Some(slot) => *slot = Some(event),
            None => {
                self.sparse.insert(value, event);
            }
        }
    }

    fn producer(&self, value: ValueId) -> Result<EventId, EventGraphError> {
        match self.dense.get(value.0 as usize) {
            Some(slot) => *slot,
            None => self.sparse.get(&value).copied(),
        }
        .ok_or(EventGraphError::MissingValueProducer(value))
    }
}

fn derive_terminal_dependencies(
    fragment: &Fragment,
    producers: &Producers,
    edges: &mut DerivedEdges,
) -> Result<(), EventGraphError> {
    match fragment.control.inner() {
        ControlTransferInner::Edges(transfer) => {
            for successor in transfer.successors() {
                add_successor_dependencies(successor, producers, edges)?;
            }
        }
        ControlTransferInner::Call(call) => {
            add_successor_dependencies(call.target(), producers, edges)?;
            if let Some(continuation) = call.continuation() {
                add_control_target_dependency(continuation.target(), producers, edges)?;
            }
            if let ControlLinkValue::Computed(value) = call.link().return_address() {
                add_terminal_value_dependency(
                    *value,
                    DependencyKind::Value(*value),
                    producers,
                    edges,
                )?;
            }
        }
        ControlTransferInner::Repeat(repeat) => {
            let condition = *repeat.condition();
            add_terminal_value_dependency(
                condition,
                DependencyKind::ControlPredicate(condition),
                producers,
                edges,
            )?;
            add_successor_dependencies(repeat.exit(), producers, edges)?;
        }
        ControlTransferInner::LoopLatch(latch) => {
            let condition = *latch.condition();
            add_terminal_value_dependency(
                condition,
                DependencyKind::ControlPredicate(condition),
                producers,
                edges,
            )?;
        }
    }
    for &root in &fragment.external_roots {
        add_terminal_value_dependency(root, DependencyKind::Value(root), producers, edges)?;
    }
    Ok(())
}

fn add_successor_dependencies(
    successor: &architectura_core::ControlSuccessor<
        ValueId,
        ControlTarget<ValueId>,
        architectura_core::DecodeTransitionIntent,
    >,
    producers: &Producers,
    edges: &mut DerivedEdges,
) -> Result<(), EventGraphError> {
    match successor.guard() {
        ControlGuard::Always => {}
        ControlGuard::When(value)
        | ControlGuard::Unless(value)
        | ControlGuard::SelectorEquals {
            selector: value, ..
        }
        | ControlGuard::SelectorDefault { selector: value } => {
            add_terminal_value_dependency(
                *value,
                DependencyKind::ControlPredicate(*value),
                producers,
                edges,
            )?;
        }
        _ => return Err(EventGraphError::UnsupportedControlEffect),
    }
    match successor.destination() {
        ControlDestination::Target(target) => {
            add_control_target_dependency(target, producers, edges)
        }
        ControlDestination::Trap(_)
        | ControlDestination::Stop(_)
        | ControlDestination::Incomplete(_) => Ok(()),
    }
}

fn add_control_target_dependency(
    target: &ControlTarget<ValueId>,
    producers: &Producers,
    edges: &mut DerivedEdges,
) -> Result<(), EventGraphError> {
    match target {
        ControlTarget::NextInstruction | ControlTarget::Direct(_) => Ok(()),
        ControlTarget::Indirect(value) => add_terminal_value_dependency(
            *value,
            DependencyKind::IndirectTarget(*value),
            producers,
            edges,
        ),
        _ => Err(EventGraphError::UnsupportedControlEffect),
    }
}

fn add_terminal_value_dependency(
    value: ValueId,
    kind: DependencyKind,
    producers: &Producers,
    edges: &mut DerivedEdges,
) -> Result<(), EventGraphError> {
    let source = producers.producer(value)?;
    edges.push(DependencyEdge {
        source: DependencySource::Event(source),
        target: EventId::TERMINAL,
        kind,
        origin: EdgeOrigin::Derived,
    });
    Ok(())
}

fn input_dependency_kind(node: &Node, index: usize, value: ValueId) -> DependencyKind {
    match node {
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            match descriptor.inputs.get(index).map(|input| input.role) {
                Some(OpaqueInputRole::Address) => DependencyKind::Address(value),
                Some(OpaqueInputRole::Predicate) => DependencyKind::ControlPredicate(value),
                Some(OpaqueInputRole::ControlTarget) => DependencyKind::IndirectTarget(value),
                Some(
                    OpaqueInputRole::Value
                    | OpaqueInputRole::MemoryData
                    | OpaqueInputRole::ArchitectureState
                    | OpaqueInputRole::StateSelector
                    | OpaqueInputRole::Custom(_),
                )
                | None => DependencyKind::Value(value),
                _ => DependencyKind::Value(value),
            }
        }
        Node::Select { .. } | Node::TrapIf { .. } | Node::Require { .. } if index == 0 => {
            DependencyKind::ControlPredicate(value)
        }
        Node::IndexedRegisterRead { .. } | Node::IndexedRegisterWrite { .. } if index == 0 => {
            DependencyKind::RegisterIndex(value)
        }
        Node::Load { .. }
        | Node::LoadTry { .. }
        | Node::LoadCond { .. }
        | Node::Store { .. }
        | Node::StoreCond { .. }
        | Node::ProbeWrite { .. }
        | Node::AtomicRmw { .. }
        | Node::AtomicCmpxchg { .. }
        | Node::LoadExcl { .. }
        | Node::StoreExcl { .. }
            if index == 0 =>
        {
            DependencyKind::Address(value)
        }
        Node::WriteRegCond { .. } if index == 1 => DependencyKind::ControlPredicate(value),
        Node::LoadTry { .. } | Node::LoadCond { .. } if index == 1 => {
            DependencyKind::ControlPredicate(value)
        }
        Node::StoreCond { .. } if index == 2 => DependencyKind::ControlPredicate(value),
        Node::ProbeWrite { cond: Some(_), .. } if index == 1 => {
            DependencyKind::ControlPredicate(value)
        }
        Node::AtomicCmpxchg { event, .. } if index == 3 && event.inputs().predicate.is_some() => {
            DependencyKind::ControlPredicate(value)
        }
        Node::LoadExcl { event, .. } if index == 1 && event.inputs().predicate.is_some() => {
            DependencyKind::ControlPredicate(value)
        }
        Node::AtomicRmw { event, .. } | Node::StoreExcl { event, .. }
            if index == 2 && event.inputs().predicate.is_some() =>
        {
            DependencyKind::ControlPredicate(value)
        }
        _ => DependencyKind::Value(value),
    }
}

fn reservation_monitor(node: &Node) -> Option<architectura_core::ReservationId> {
    use architectura_core::ReservationAction;
    let action = match node {
        Node::ClearReservation { reservation } => return Some(*reservation),
        Node::LoadExcl { event, .. }
        | Node::StoreExcl { event, .. }
        | Node::AtomicRmw { event, .. }
        | Node::AtomicCmpxchg { event, .. } => event.request().reservation,
        _ => return None,
    };
    match action {
        ReservationAction::Establish(id)
        | ReservationAction::TestAndClear(id)
        | ReservationAction::Clear(id)
        | ReservationAction::Test(id)
        | ReservationAction::Unknown {
            reservation: Some(id),
        } => Some(id),
        _ => None,
    }
}

fn is_memory_event(node: &Node) -> bool {
    match node {
        Node::Load { .. }
        | Node::LoadTry { .. }
        | Node::LoadCond { .. }
        | Node::Store { .. }
        | Node::StoreCond { .. }
        | Node::ProbeWrite { .. }
        | Node::AtomicRmw { .. }
        | Node::AtomicCmpxchg { .. }
        | Node::LoadExcl { .. }
        | Node::StoreExcl { .. }
        | Node::Fence { .. } => true,
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            descriptor.has_memory_effect()
        }
        _ => false,
    }
}

fn is_observable_effect(node: &Node) -> bool {
    matches!(
        node,
        Node::Choice { .. }
            | Node::Load { .. }
            | Node::LoadTry { .. }
            | Node::LoadCond { .. }
            | Node::Store { .. }
            | Node::StoreCond { .. }
            | Node::ProbeWrite { .. }
            | Node::WriteReg { .. }
            | Node::WriteRegCond { .. }
            | Node::AtomicRmw { .. }
            | Node::AtomicCmpxchg { .. }
            | Node::LoadExcl { .. }
            | Node::StoreExcl { .. }
            | Node::Fence { .. }
            | Node::ClearReservation { .. }
            | Node::Commit
            | Node::Fault { .. }
            | Node::TrapIf { .. }
            | Node::Require { .. }
    ) || matches!(
        node,
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. }
            if !descriptor.is_removable_if_outputs_unused()
    )
}

/// Dependency edges derived for one fragment, deduplicated by
/// `(source, target, kind)`.
///
/// Derivation pushes every edge of one target contiguously (all edges of a
/// node while visiting it, then all terminal edges), so a repeat can only
/// occur inside the current target's group. Small groups are scanned
/// linearly; a group that outgrows [`LINEAR_DEDUP_LIMIT`] switches to the
/// standard hash set.
#[derive(Default)]
struct DerivedEdges {
    edges: Vec<DependencyEdge>,
    group_start: usize,
    group_index: Option<HashSet<(DependencySource, DependencyKind)>>,
}

impl DerivedEdges {
    /// Start the group of edges targeting the next event.
    fn begin_target(&mut self) {
        self.group_start = self.edges.len();
        self.group_index = None;
    }

    fn push_order_edge(&mut self, source: DependencySource, target: EventId, kind: DependencyKind) {
        self.push(DependencyEdge {
            source,
            target,
            kind,
            origin: EdgeOrigin::Derived,
        });
    }

    fn push(&mut self, edge: DependencyEdge) {
        let key = (edge.source, edge.kind);
        if let Some(index) = &mut self.group_index {
            if index.insert(key) {
                self.edges.push(edge);
            }
            return;
        }
        let group = &self.edges[self.group_start..];
        debug_assert!(group.iter().all(|earlier| earlier.target == edge.target));
        if group
            .iter()
            .any(|earlier| earlier.source == edge.source && earlier.kind == edge.kind)
        {
            return;
        }
        self.edges.push(edge);
        if self.edges.len() - self.group_start > LINEAR_DEDUP_LIMIT {
            self.group_index = Some(
                self.edges[self.group_start..]
                    .iter()
                    .map(|edge| (edge.source, edge.kind))
                    .collect(),
            );
        }
    }
}

/// Kahn's algorithm over event ordinals `0..count`; `endpoints` holds each
/// edge's source ordinal (`None` for instruction entry) and target ordinal.
fn dependency_cycle(count: usize, endpoints: &[(Option<usize>, usize)]) -> bool {
    let mut indegree = vec![0usize; count];
    let mut first_successor = vec![0usize; count + 1];
    for &(source, target) in endpoints {
        if let Some(source) = source {
            first_successor[source + 1] += 1;
            indegree[target] += 1;
        }
    }
    for index in 0..count {
        first_successor[index + 1] += first_successor[index];
    }
    let mut next = first_successor.clone();
    let mut successors = vec![0usize; first_successor[count]];
    for &(source, target) in endpoints {
        if let Some(source) = source {
            successors[next[source]] = target;
            next[source] += 1;
        }
    }
    let mut ready: Vec<usize> = (0..count).filter(|&event| indegree[event] == 0).collect();
    let mut visited = 0usize;
    while let Some(event) = ready.pop() {
        visited += 1;
        for &target in &successors[first_successor[event]..first_successor[event + 1]] {
            indegree[target] -= 1;
            if indegree[target] == 0 {
                ready.push(target);
            }
        }
    }
    visited != count
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{
        AtomicAccess, AtomicDomain, AtomicOp, AtomicScope, AtomicUnit, Atomicity, BinOp, CmpOp,
        CompareExchangeFailureOrdering, ControlEffect, ControlLink, ControlLinkValue,
        ControlSchedule, ControlTarget, ControlTransfer, DecodeTransitionIntent, FalseStatusValue,
        FaultClass, FaultKind, FaultTrigger, IrEmitter, LinkTiming, MemoryEventContract,
        MemoryEventDescriptor, MemoryEventInputs, MemoryEventKind, MemoryOrdering, RegisterDesc,
        SemanticFidelity, Target,
    };

    use super::*;
    use crate::ir::{
        BasicBlock, BlockId, ExceptionPriority, ExceptionalEdge, Function, FunctionError,
        OptimizeConfig, RtlEmitter, Terminator,
    };

    fn identity(id: u32, ordinal: usize) -> EventIdentity {
        EventIdentity {
            id: EventId(id),
            ordinal: EventOrdinal(ordinal),
            class: EventClass::Node,
        }
    }

    fn terminal(ordinal: usize) -> EventIdentity {
        EventIdentity {
            id: EventId::TERMINAL,
            ordinal: EventOrdinal(ordinal),
            class: EventClass::Terminal,
        }
    }

    fn edge(source: EventId, target: EventId, kind: DependencyKind) -> DependencyEdge {
        DependencyEdge {
            source: DependencySource::Event(source),
            target,
            kind,
            origin: EdgeOrigin::Derived,
        }
    }

    #[test]
    fn derives_value_address_predicate_register_and_terminal_dependencies() {
        let mut emitter = RtlEmitter::new();
        let address_reg = RegisterDesc::physical(0, 1, 64);
        let flag_reg = RegisterDesc::flag(1, 1);
        let address = emitter.reg(address_reg);
        let flag = emitter.reg(flag_reg);
        let loaded = emitter.load(address, crate::ir::test_memory_request(64));
        let zero = emitter.imm(0, 64);
        let nonzero = emitter.compare(CmpOp::Ne, loaded, zero);
        emitter.store_cond(
            address,
            loaded,
            flag,
            crate::ir::test_memory_request(64).conventional_guarded_store(),
        );
        let target = emitter.binop(BinOp::Add, loaded, zero, 64);
        let fragment = emitter.finish_legacy(ControlEffect::Branch {
            cond: nonzero,
            taken: Target::indirect(target),
            fallthrough: 0x1000,
            delay_slots: 0,
            annul: architectura_core::AnnulRule::None,
        });

        let graph = fragment.event_graph().unwrap();
        assert_eq!(graph.events().last().unwrap().id, EventId::TERMINAL);
        assert_eq!(graph.events().last().unwrap().class, EventClass::Terminal);
        let dependencies = graph.dependencies();

        assert!(dependencies.iter().any(|edge| {
            edge.source == DependencySource::InstructionEntry
                && edge.kind == DependencyKind::RegisterSlice(address_reg)
        }));
        assert!(dependencies.iter().any(|edge| {
            edge.source == DependencySource::InstructionEntry
                && edge.kind == DependencyKind::Flag(flag_reg)
        }));
        assert!(dependencies
            .iter()
            .any(|edge| edge.kind == DependencyKind::Address(address)));
        assert!(dependencies
            .iter()
            .any(|edge| edge.kind == DependencyKind::ControlPredicate(flag)));
        assert!(dependencies.iter().any(|edge| {
            edge.target == EventId::TERMINAL
                && edge.kind == DependencyKind::ControlPredicate(nonzero)
        }));
        assert!(dependencies.iter().any(|edge| {
            edge.target == EventId::TERMINAL && edge.kind == DependencyKind::IndirectTarget(target)
        }));
        assert!(dependencies
            .iter()
            .any(|edge| edge.kind == DependencyKind::MemoryVersion));
        assert!(dependencies
            .iter()
            .any(|edge| edge.kind == DependencyKind::EffectOrder));
        assert!(dependencies
            .iter()
            .any(|edge| edge.kind == DependencyKind::FaultOrder));
    }

    #[test]
    fn monitor_dependencies_keep_named_state_separate_from_bytes_and_other_monitors() {
        let monitor = architectura_core::ReservationId(0);
        let other = architectura_core::ReservationId(1);
        let mut emitter = RtlEmitter::new();
        emitter.clear_reservation(monitor);
        emitter.clear_reservation(other);
        emitter.clear_reservation(monitor);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(fragment.nodes.len(), 3);
        let ids: Vec<_> = fragment.nodes_with_ids().map(|(id, _)| id).collect();
        let graph = fragment.event_graph().unwrap();
        assert!(graph
            .dependencies()
            .iter()
            .any(|edge| edge.source == DependencySource::Event(ids[0])
                && edge.target == ids[2]
                && edge.kind == DependencyKind::ReservationState(monitor)));
        assert!(graph
            .dependencies()
            .iter()
            .any(|edge| edge.source == DependencySource::InstructionEntry
                && edge.target == ids[1]
                && edge.kind == DependencyKind::ReservationState(other)));
        assert!(!graph
            .dependencies()
            .iter()
            .any(|edge| edge.kind == DependencyKind::MemoryVersion));
        assert!(fragment
            .events()
            .all(|event| !event.operation.is_memory_event()));
    }

    #[test]
    fn guarded_atomic_predicates_are_explicit_control_dependencies() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(1, 32);
        let predicate = emitter.imm(1, 1);
        let mut request = crate::ir::test_memory_request(32).conventional_guarded_load();
        request.ordering = MemoryOrdering::SequentiallyConsistent;
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        let event = MemoryEventContract::new(
            request,
            MemoryEventDescriptor::new(MemoryEventKind::ReadModifyWrite)
                .with_false_status(FalseStatusValue::NotApplicable)
                .with_compare_exchange_failure_ordering(
                    CompareExchangeFailureOrdering::NotApplicable,
                ),
            MemoryEventInputs {
                predicate: Some(predicate),
                ..MemoryEventInputs::none()
            },
        )
        .unwrap();
        let _ = emitter.atomic_rmw(AtomicOp::Add, address, value, event);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let graph = fragment.event_graph().unwrap();
        let atomic_event = fragment.node_id(3).unwrap();
        assert!(graph.dependencies().iter().any(|edge| {
            edge.target == atomic_event && edge.kind == DependencyKind::ControlPredicate(predicate)
        }));
        assert!(!graph.dependencies().iter().any(|edge| {
            edge.target == atomic_event && edge.kind == DependencyKind::Value(predicate)
        }));
    }

    #[test]
    fn unified_call_retains_target_continuation_and_computed_link_dependencies() {
        let mut emitter = RtlEmitter::new();
        let target = emitter.imm(0x2000, 64);
        let continuation = emitter.imm(0x1004, 64);
        let link = emitter.imm(0x1008, 64);
        let control = ControlTransfer::call_target(
            ControlTarget::Indirect(target),
            DecodeTransitionIntent::Preserve,
            Some((
                ControlTarget::Indirect(continuation),
                DecodeTransitionIntent::Preserve,
                SemanticFidelity::UNKNOWN,
            )),
            ControlLink::new(ControlLinkValue::Computed(link), LinkTiming::BeforeTransfer),
            ControlSchedule::immediate(),
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let fragment = emitter.finish(control);

        let dependencies = fragment.event_graph().unwrap().into_dependencies();
        for value in [target, continuation] {
            assert!(dependencies.iter().any(|edge| {
                edge.target == EventId::TERMINAL
                    && edge.kind == DependencyKind::IndirectTarget(value)
            }));
        }
        assert!(dependencies.iter().any(|edge| {
            edge.target == EventId::TERMINAL && edge.kind == DependencyKind::Value(link)
        }));
        assert_eq!(
            fragment.control_inputs().unwrap().as_slice(),
            &[target, continuation, link]
        );
    }

    #[test]
    fn graph_is_rederived_after_optimization_and_terminal_identity_is_stable() {
        let mut emitter = RtlEmitter::new();
        let dead = emitter.imm(7, 64);
        let live = emitter.imm(9, 64);
        emitter.write_reg(RegisterDesc::physical(0, 1, 64), live);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let dead_event = fragment.node_id(dead.0 as usize).unwrap();
        assert!(fragment
            .event_graph()
            .unwrap()
            .events()
            .iter()
            .any(|event| event.id == dead_event));

        fragment.optimize(OptimizeConfig::default()).unwrap();
        let graph = fragment.event_graph().unwrap();
        assert!(!graph.events().iter().any(|event| event.id == dead_event));
        assert_eq!(fragment.terminal_event_id(), EventId::TERMINAL);
        assert_eq!(graph.events().last().unwrap().id, EventId::TERMINAL);
        assert!(graph.dependencies().iter().all(|edge| {
            edge.source != DependencySource::Event(dead_event) && edge.target != dead_event
        }));
    }

    #[test]
    fn validator_rejects_identity_endpoint_and_duplicate_failures() {
        let duplicate_id =
            EventGraph::new(vec![identity(0, 0), identity(0, 1), terminal(2)], vec![]);
        assert_eq!(
            duplicate_id.validate(),
            Err(EventGraphError::DuplicateEventId(EventId(0)))
        );

        let duplicate_ordinal =
            EventGraph::new(vec![identity(0, 0), identity(1, 0), terminal(2)], vec![]);
        assert_eq!(
            duplicate_ordinal.validate(),
            Err(EventGraphError::DuplicateOrdinal(EventOrdinal(0)))
        );

        let ordinal_gap =
            EventGraph::new(vec![identity(0, 0), identity(1, 2), terminal(3)], vec![]);
        assert_eq!(
            ordinal_gap.validate(),
            Err(EventGraphError::NonContiguousOrdinals)
        );

        let terminal_not_last = EventGraph::new(vec![identity(0, 1), terminal(0)], vec![]);
        assert_eq!(
            terminal_not_last.validate(),
            Err(EventGraphError::TerminalNotLast {
                actual: EventOrdinal(0),
                expected: EventOrdinal(1),
            })
        );

        let missing = EventGraph::new(
            vec![identity(0, 0), terminal(1)],
            vec![edge(
                EventId(99),
                EventId::TERMINAL,
                DependencyKind::EffectOrder,
            )],
        );
        assert_eq!(
            missing.validate(),
            Err(EventGraphError::MissingSource(EventId(99)))
        );

        let dependency = edge(EventId(0), EventId::TERMINAL, DependencyKind::EffectOrder);
        let duplicate = EventGraph::new(
            vec![identity(0, 0), terminal(1)],
            vec![
                dependency,
                DependencyEdge {
                    origin: EdgeOrigin::Declared,
                    ..dependency
                },
            ],
        );
        assert!(matches!(
            duplicate.validate(),
            Err(EventGraphError::DuplicateDependency { .. })
        ));
    }

    #[test]
    fn validator_reports_the_first_repeated_dependency_in_edge_order() {
        let value = |index: u32| {
            edge(
                EventId(0),
                EventId::TERMINAL,
                DependencyKind::Value(ValueId(index)),
            )
        };
        // Many kinds between one pair of endpoints are distinct, not repeats.
        let distinct: Vec<_> = (0..40).map(value).collect();
        let graph = EventGraph::new(vec![identity(0, 0), terminal(1)], distinct.clone());
        assert_eq!(graph.validate(), Ok(()));

        // Below and above the linear-scan limit alike, the first edge (in
        // edge order) that repeats an earlier one is reported.
        for count in [3, 40] {
            let mut dependencies: Vec<_> = distinct[..count].to_vec();
            dependencies.push(edge(
                EventId(0),
                EventId::TERMINAL,
                DependencyKind::EffectOrder,
            ));
            dependencies.push(value(1));
            dependencies.push(value(0));
            let graph = EventGraph::new(vec![identity(0, 0), terminal(1)], dependencies);
            assert_eq!(
                graph.validate(),
                Err(EventGraphError::DuplicateDependency {
                    source: DependencySource::Event(EventId(0)),
                    target: EventId::TERMINAL,
                    kind: DependencyKind::Value(ValueId(1)),
                })
            );
        }
    }

    #[test]
    fn validator_rejects_self_backward_and_cyclic_dependencies() {
        let self_edge = EventGraph::new(
            vec![identity(0, 0), terminal(1)],
            vec![edge(EventId(0), EventId(0), DependencyKind::EffectOrder)],
        );
        assert_eq!(
            self_edge.validate(),
            Err(EventGraphError::SelfDependency(EventId(0)))
        );

        let backward = EventGraph::new(
            vec![identity(0, 0), identity(1, 1), terminal(2)],
            vec![edge(EventId(1), EventId(0), DependencyKind::EffectOrder)],
        );
        assert_eq!(
            backward.validate(),
            Err(EventGraphError::NonForwardDependency {
                source: EventId(1),
                target: EventId(0),
            })
        );

        let cyclic = EventGraph::new(
            vec![identity(0, 0), identity(1, 1), terminal(2)],
            vec![
                edge(EventId(0), EventId(1), DependencyKind::Value(ValueId(0))),
                edge(EventId(1), EventId(0), DependencyKind::Value(ValueId(1))),
            ],
        );
        assert_eq!(cyclic.validate(), Err(EventGraphError::CyclicDependencies));
    }

    #[test]
    fn function_validation_resolves_terminal_fault_events_and_their_state() {
        let trap = FaultKind::new("terminal", FaultTrigger::Software, FaultClass::Trap);
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(7, 8);
        emitter.store(address, value, crate::ir::test_memory_request(8));
        let fragment = emitter.finish_legacy(ControlEffect::Trap { kind: trap });
        let terminal = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: EventId::TERMINAL,
        };
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Trap {
            trap: architectura_core::ControlTrap::new(trap, architectura_core::TrapPayload::None),
        };
        entry.exceptional_edges.push(ExceptionalEdge::fault(
            terminal,
            BlockId(1),
            trap,
            ExceptionPriority(0),
        ));
        let mut handler = BasicBlock::new(BlockId(1), 0x2000);
        handler.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(handler);

        function.validate().unwrap();
        let resolved = function.resolve_fault_event(terminal).unwrap();
        assert_eq!(resolved.identity.class, EventClass::Terminal);
        let states = function.exceptional_memory_states().unwrap();
        assert_eq!(states[&terminal].rolled_back.len(), 1);
        assert_eq!(states[&terminal].rolled_back[0].site.event, EventId(2));
    }

    #[test]
    fn function_validation_rejects_missing_and_nonfaulting_event_sites() {
        let mut emitter = RtlEmitter::new();
        let _ = emitter.imm(0, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let mut handler = BasicBlock::new(BlockId(1), 0x2000);
        handler.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(handler);

        let missing = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: EventId(999),
        };
        function.block_mut(BlockId(0)).unwrap().exceptional_edges =
            vec![ExceptionalEdge::unresolved(missing, BlockId(1))];
        assert_eq!(
            function.validate(),
            Err(FunctionError::InvalidExceptionalSite(missing))
        );

        let terminal = EventSite {
            event: EventId::TERMINAL,
            ..missing
        };
        function.block_mut(BlockId(0)).unwrap().exceptional_edges =
            vec![ExceptionalEdge::unresolved(terminal, BlockId(1))];
        assert_eq!(
            function.validate(),
            Err(FunctionError::NonFaultingExceptionalSite(terminal))
        );
    }
}
