//! Policy-free backward slicing over explicit instruction-local dependencies.
//!
//! This module deliberately answers only a graph question: which stable RTL
//! events and values are predecessors of caller-supplied roots through the edge
//! kinds the caller selected?  It does not infer taint sources, recover
//! dispatcher state, choose an alias policy, or decide which observables matter.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use crate::ir::{
    DependencyEdge, DependencyKind, DependencySource, EdgeOrigin, EventGraphError, EventId,
    EventOrdinal, Fragment, ValueId,
};

/// A stable event or SSA value selected by the caller as a slice root.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum SliceRoot {
    Event(EventId),
    Value(ValueId),
}

/// Independently selectable dependency-edge kinds for a backward slice.
///
/// The default is empty so a consumer never silently opts into ordering,
/// exception, or memory-version dependencies. Use [`Self::ALL`] when every
/// explicit dependency is wanted.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SliceEdgeKinds(u16);

impl SliceEdgeKinds {
    pub const NONE: Self = Self(0);
    pub const VALUE: Self = Self(1 << 0);
    pub const ADDRESS: Self = Self(1 << 1);
    pub const CONTROL_PREDICATE: Self = Self(1 << 2);
    pub const INDIRECT_TARGET: Self = Self(1 << 3);
    pub const REGISTER_SLICE: Self = Self(1 << 4);
    pub const FLAG: Self = Self(1 << 5);
    pub const MEMORY_VERSION: Self = Self(1 << 6);
    pub const EFFECT_ORDER: Self = Self(1 << 7);
    pub const FAULT_ORDER: Self = Self(1 << 8);
    pub const REGISTER_INDEX: Self = Self(1 << 9);
    pub const RESERVATION_STATE: Self = Self(1 << 10);
    pub const ALL: Self = Self((1 << 11) - 1);

    pub const fn from_bits(bits: u16) -> Self {
        Self(bits & Self::ALL.0)
    }

    pub const fn bits(self) -> u16 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self::from_bits(self.0 | other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn contains_dependency(self, kind: DependencyKind) -> bool {
        self.contains(Self::for_dependency(kind))
    }

    const fn for_dependency(kind: DependencyKind) -> Self {
        match kind {
            DependencyKind::Value(_) => Self::VALUE,
            DependencyKind::Address(_) => Self::ADDRESS,
            DependencyKind::ControlPredicate(_) => Self::CONTROL_PREDICATE,
            DependencyKind::IndirectTarget(_) => Self::INDIRECT_TARGET,
            DependencyKind::RegisterIndex(_) => Self::REGISTER_INDEX,
            DependencyKind::RegisterSlice(_) => Self::REGISTER_SLICE,
            DependencyKind::Flag(_) => Self::FLAG,
            DependencyKind::MemoryVersion => Self::MEMORY_VERSION,
            DependencyKind::EffectOrder => Self::EFFECT_ORDER,
            DependencyKind::FaultOrder => Self::FAULT_ORDER,
            DependencyKind::ReservationState(_) => Self::RESERVATION_STATE,
        }
    }
}

impl fmt::Debug for SliceEdgeKinds {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "SliceEdgeKinds({:#x})", self.0)
    }
}

/// Deterministic snapshot of a semantics-only backward slice.
///
/// Events are in current semantic order, values are ordered by stable
/// [`ValueId`], and dependencies have a canonical target/kind/source order.
/// Entry-sourced register, flag, memory-version, order, and fault dependencies
/// remain visible in [`Self::dependencies`], but instruction entry is not an
/// event and therefore does not appear in [`Self::events`].
///
/// This is an ID/dependency view of its source [`Fragment`], not a replayable
/// standalone artifact, so it deliberately does not duplicate the fragment's
/// instruction-execution group. Consumers that need root/repeat lifetime
/// metadata must retain the source fragment (or its [`crate::ir::SummaryFragment`]).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BackwardSlice {
    roots: Vec<SliceRoot>,
    events: Vec<EventId>,
    values: Vec<ValueId>,
    dependencies: Vec<DependencyEdge>,
}

impl BackwardSlice {
    pub fn roots(&self) -> &[SliceRoot] {
        &self.roots
    }

    pub fn events(&self) -> &[EventId] {
        &self.events
    }

    pub fn values(&self) -> &[ValueId] {
        &self.values
    }

    pub fn dependencies(&self) -> &[DependencyEdge] {
        &self.dependencies
    }

    pub fn contains_event(&self, event: EventId) -> bool {
        self.events.contains(&event)
    }

    pub fn contains_value(&self, value: ValueId) -> bool {
        self.values.binary_search(&value).is_ok()
    }
}

/// Failure to derive a slice from a fragment or to resolve a caller root.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum BackwardSliceError {
    InvalidEventGraph(EventGraphError),
    UnknownEventRoot(EventId),
    UnknownValueRoot(ValueId),
    DuplicateValueProducer {
        value: ValueId,
        first: EventId,
        second: EventId,
    },
}

impl fmt::Display for BackwardSliceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEventGraph(error) => write!(formatter, "invalid event graph: {error}"),
            Self::UnknownEventRoot(event) => {
                write!(formatter, "slice root event {event:?} does not exist")
            }
            Self::UnknownValueRoot(value) => {
                write!(formatter, "slice root value {value:?} has no producer")
            }
            Self::DuplicateValueProducer {
                value,
                first,
                second,
            } => write!(
                formatter,
                "slice value {value:?} has duplicate producers {first:?} and {second:?}"
            ),
        }
    }
}

impl std::error::Error for BackwardSliceError {}

impl From<EventGraphError> for BackwardSliceError {
    fn from(error: EventGraphError) -> Self {
        Self::InvalidEventGraph(error)
    }
}

impl Fragment {
    /// Follow selected explicit dependencies backwards from stable event/value
    /// roots. Root ordering and duplication do not affect the result.
    ///
    /// A value root begins at its defining event. Merely including an event does
    /// not imply that every value it defines is included: [`BackwardSlice::values`]
    /// contains caller value roots and values named by traversed typed edges.
    pub fn backward_slice(
        &self,
        roots: impl IntoIterator<Item = SliceRoot>,
        edge_kinds: SliceEdgeKinds,
    ) -> Result<BackwardSlice, BackwardSliceError> {
        let graph = self.event_graph()?;
        let ordinals = graph
            .events()
            .iter()
            .map(|event| (event.id, event.ordinal))
            .collect::<BTreeMap<_, _>>();
        let producers = value_producers(self)?;

        let roots = roots.into_iter().collect::<BTreeSet<_>>();
        for root in &roots {
            match *root {
                SliceRoot::Event(event) if !ordinals.contains_key(&event) => {
                    return Err(BackwardSliceError::UnknownEventRoot(event));
                }
                SliceRoot::Value(value) if !producers.contains_key(&value) => {
                    return Err(BackwardSliceError::UnknownValueRoot(value));
                }
                SliceRoot::Event(_) | SliceRoot::Value(_) => {}
            }
        }

        let mut incoming = BTreeMap::<EventId, Vec<DependencyEdge>>::new();
        for &edge in graph.dependencies() {
            incoming.entry(edge.target).or_default().push(edge);
        }

        let mut events = BTreeSet::new();
        let mut values = BTreeSet::new();
        let mut pending = VecDeque::new();
        for root in &roots {
            let event = match *root {
                SliceRoot::Event(event) => event,
                SliceRoot::Value(value) => {
                    values.insert(value);
                    producers[&value]
                }
            };
            if events.insert(event) {
                pending.push_back(event);
            }
        }

        let mut dependencies = Vec::new();
        while let Some(target) = pending.pop_front() {
            for &edge in incoming.get(&target).into_iter().flatten() {
                if !edge_kinds.contains_dependency(edge.kind) {
                    continue;
                }
                dependencies.push(edge);
                if let Some(value) = dependency_value(edge.kind) {
                    values.insert(value);
                }
                if let DependencySource::Event(source) = edge.source
                    && events.insert(source)
                {
                    pending.push_back(source);
                }
            }
        }

        let mut events = events.into_iter().collect::<Vec<_>>();
        events.sort_by_key(|event| ordinals[event]);
        dependencies.sort_by(|left, right| compare_edges(left, right, &ordinals));

        Ok(BackwardSlice {
            roots: roots.into_iter().collect(),
            events,
            values: values.into_iter().collect(),
            dependencies,
        })
    }
}

fn value_producers(fragment: &Fragment) -> Result<BTreeMap<ValueId, EventId>, BackwardSliceError> {
    let mut producers = BTreeMap::new();
    for (event, node) in fragment.nodes_with_ids() {
        for value in node.outputs() {
            if let Some(first) = producers.insert(value, event) {
                return Err(BackwardSliceError::DuplicateValueProducer {
                    value,
                    first,
                    second: event,
                });
            }
        }
    }
    Ok(producers)
}

const fn dependency_value(kind: DependencyKind) -> Option<ValueId> {
    match kind {
        DependencyKind::Value(value)
        | DependencyKind::Address(value)
        | DependencyKind::ControlPredicate(value)
        | DependencyKind::IndirectTarget(value)
        | DependencyKind::RegisterIndex(value) => Some(value),
        DependencyKind::RegisterSlice(_)
        | DependencyKind::Flag(_)
        | DependencyKind::MemoryVersion
        | DependencyKind::ReservationState(_)
        | DependencyKind::EffectOrder
        | DependencyKind::FaultOrder => None,
    }
}

fn compare_edges(
    left: &DependencyEdge,
    right: &DependencyEdge,
    ordinals: &BTreeMap<EventId, EventOrdinal>,
) -> Ordering {
    ordinals[&left.target]
        .cmp(&ordinals[&right.target])
        .then_with(|| dependency_kind_cmp(left.kind, right.kind))
        .then_with(|| source_cmp(left.source, right.source, ordinals))
        .then_with(|| edge_origin_rank(left.origin).cmp(&edge_origin_rank(right.origin)))
}

fn dependency_kind_cmp(left: DependencyKind, right: DependencyKind) -> Ordering {
    dependency_kind_rank(left)
        .cmp(&dependency_kind_rank(right))
        .then_with(|| match (left, right) {
            (DependencyKind::Value(left), DependencyKind::Value(right))
            | (DependencyKind::Address(left), DependencyKind::Address(right))
            | (DependencyKind::ControlPredicate(left), DependencyKind::ControlPredicate(right))
            | (DependencyKind::IndirectTarget(left), DependencyKind::IndirectTarget(right))
            | (DependencyKind::RegisterIndex(left), DependencyKind::RegisterIndex(right)) => {
                left.cmp(&right)
            }
            (DependencyKind::RegisterSlice(left), DependencyKind::RegisterSlice(right))
            | (DependencyKind::Flag(left), DependencyKind::Flag(right)) => {
                (left.id, left.bits).cmp(&(right.id, right.bits))
            }
            (DependencyKind::ReservationState(left), DependencyKind::ReservationState(right)) => {
                left.cmp(&right)
            }
            _ => Ordering::Equal,
        })
}

const fn dependency_kind_rank(kind: DependencyKind) -> u8 {
    match kind {
        DependencyKind::Value(_) => 0,
        DependencyKind::Address(_) => 1,
        DependencyKind::ControlPredicate(_) => 2,
        DependencyKind::IndirectTarget(_) => 3,
        DependencyKind::RegisterIndex(_) => 4,
        DependencyKind::RegisterSlice(_) => 5,
        DependencyKind::Flag(_) => 6,
        DependencyKind::MemoryVersion => 7,
        DependencyKind::EffectOrder => 8,
        DependencyKind::FaultOrder => 9,
        DependencyKind::ReservationState(_) => 10,
    }
}

fn source_cmp(
    left: DependencySource,
    right: DependencySource,
    ordinals: &BTreeMap<EventId, EventOrdinal>,
) -> Ordering {
    match (left, right) {
        (DependencySource::InstructionEntry, DependencySource::InstructionEntry) => Ordering::Equal,
        (DependencySource::InstructionEntry, DependencySource::Event(_)) => Ordering::Less,
        (DependencySource::Event(_), DependencySource::InstructionEntry) => Ordering::Greater,
        (DependencySource::Event(left), DependencySource::Event(right)) => ordinals[&left]
            .cmp(&ordinals[&right])
            .then_with(|| left.cmp(&right)),
    }
}

const fn edge_origin_rank(origin: EdgeOrigin) -> u8 {
    match origin {
        EdgeOrigin::Derived => 0,
        EdgeOrigin::Declared => 1,
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use architectura_core::{BinOp, CmpOp, ControlEffect, IrEmitter, RegisterDesc, Target};

    use super::*;
    use crate::ir::RtlEmitter;

    fn producer(fragment: &Fragment, value: ValueId) -> EventId {
        fragment
            .nodes_with_ids()
            .find_map(|(event, node)| node.outputs().contains(&value).then_some(event))
            .unwrap()
    }

    #[test]
    fn indirect_target_and_value_edges_are_independently_selectable() {
        let mut emitter = RtlEmitter::new();
        let target_base = emitter.reg(RegisterDesc::physical(0, 1, 64));
        let displacement = emitter.imm(0x20, 64);
        let target = emitter.binop(BinOp::Add, target_base, displacement, 64);
        let fragment = emitter.finish_legacy(ControlEffect::Jump {
            target: Target::indirect(target),
        });
        let target_event = producer(&fragment, target);
        let base_event = producer(&fragment, target_base);

        let target_only = fragment
            .backward_slice(
                [SliceRoot::Event(EventId::TERMINAL)],
                SliceEdgeKinds::INDIRECT_TARGET,
            )
            .unwrap();
        assert_eq!(target_only.events(), &[target_event, EventId::TERMINAL]);
        assert_eq!(target_only.values(), &[target]);
        assert!(!target_only.contains_event(base_event));

        let with_inputs = fragment
            .backward_slice(
                [SliceRoot::Event(EventId::TERMINAL)],
                SliceEdgeKinds::INDIRECT_TARGET
                    .union(SliceEdgeKinds::VALUE)
                    .union(SliceEdgeKinds::REGISTER_SLICE),
            )
            .unwrap();
        assert!(with_inputs.contains_event(base_event));
        assert!(with_inputs
            .dependencies()
            .iter()
            .any(|edge| matches!(edge.kind, DependencyKind::RegisterSlice(_))));
    }

    #[test]
    fn address_edges_can_be_selected_without_store_data() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let value = emitter.imm(0x55, 8);
        emitter.store(address, value, crate::ir::test_memory_request(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let store = fragment.node_id(2).unwrap();
        let address_event = producer(&fragment, address);
        let value_event = producer(&fragment, value);

        let slice = fragment
            .backward_slice([SliceRoot::Event(store)], SliceEdgeKinds::ADDRESS)
            .unwrap();
        assert_eq!(slice.events(), &[address_event, store]);
        assert_eq!(slice.values(), &[address]);
        assert!(!slice.contains_event(value_event));
        assert!(slice
            .dependencies()
            .iter()
            .all(|edge| matches!(edge.kind, DependencyKind::Address(_))));

        let roots_only = fragment
            .backward_slice([SliceRoot::Event(store)], SliceEdgeKinds::NONE)
            .unwrap();
        assert_eq!(roots_only.events(), &[store]);
        assert!(roots_only.values().is_empty());
        assert!(roots_only.dependencies().is_empty());
    }

    #[test]
    fn control_predicate_is_not_conflated_with_ordinary_value_flow() {
        let mut emitter = RtlEmitter::new();
        let input = emitter.reg(RegisterDesc::physical(2, 1, 64));
        let zero = emitter.imm(0, 64);
        let condition = emitter.compare(CmpOp::Ne, input, zero);
        let fragment = emitter.finish_legacy(ControlEffect::Branch {
            cond: condition,
            taken: Target::direct(0x2000),
            fallthrough: 0x1004,
            delay_slots: 0,
            annul: architectura_core::AnnulRule::None,
        });
        let condition_event = producer(&fragment, condition);

        let control = fragment
            .backward_slice(
                [SliceRoot::Event(EventId::TERMINAL)],
                SliceEdgeKinds::CONTROL_PREDICATE,
            )
            .unwrap();
        assert_eq!(control.events(), &[condition_event, EventId::TERMINAL]);
        assert_eq!(control.values(), &[condition]);

        let ordinary_value = fragment
            .backward_slice([SliceRoot::Event(EventId::TERMINAL)], SliceEdgeKinds::VALUE)
            .unwrap();
        assert_eq!(ordinary_value.events(), &[EventId::TERMINAL]);
    }

    #[test]
    fn effect_and_fault_order_are_independently_included_or_excluded() {
        let mut emitter = RtlEmitter::new();
        let first_address = emitter.imm(0x1000, 64);
        let _first = emitter.load(first_address, crate::ir::test_memory_request(8));
        let second_address = emitter.imm(0x2000, 64);
        let second = emitter.load(second_address, crate::ir::test_memory_request(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let first_load = fragment.node_id(1).unwrap();
        let second_load = producer(&fragment, second);

        let effects = fragment
            .backward_slice(
                [SliceRoot::Event(second_load)],
                SliceEdgeKinds::EFFECT_ORDER,
            )
            .unwrap();
        assert!(effects.contains_event(first_load));
        assert!(effects
            .dependencies()
            .iter()
            .all(|edge| edge.kind == DependencyKind::EffectOrder));

        let faults = fragment
            .backward_slice([SliceRoot::Event(second_load)], SliceEdgeKinds::FAULT_ORDER)
            .unwrap();
        assert!(faults.contains_event(first_load));
        assert!(faults
            .dependencies()
            .iter()
            .all(|edge| edge.kind == DependencyKind::FaultOrder));

        let neither = fragment
            .backward_slice([SliceRoot::Event(second_load)], SliceEdgeKinds::NONE)
            .unwrap();
        assert!(!neither.contains_event(first_load));
    }

    #[test]
    fn value_roots_are_stable_and_malformed_roots_are_rejected() {
        let mut emitter = RtlEmitter::new();
        let input = emitter.reg(RegisterDesc::physical(3, 1, 64));
        let one = emitter.imm(1, 64);
        let result = emitter.binop(BinOp::Add, input, one, 64);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let result_event = producer(&fragment, result);

        let first = fragment
            .backward_slice(
                [SliceRoot::Value(result), SliceRoot::Event(result_event)],
                SliceEdgeKinds::VALUE,
            )
            .unwrap();
        let second = fragment
            .backward_slice(
                [SliceRoot::Event(result_event), SliceRoot::Value(result)],
                SliceEdgeKinds::VALUE,
            )
            .unwrap();
        assert_eq!(first, second);
        assert!(first.contains_value(result));
        assert_eq!(first.roots().len(), 2);

        assert_eq!(
            fragment.backward_slice([SliceRoot::Event(EventId(999))], SliceEdgeKinds::ALL,),
            Err(BackwardSliceError::UnknownEventRoot(EventId(999)))
        );
        assert_eq!(
            fragment.backward_slice([SliceRoot::Value(ValueId(999))], SliceEdgeKinds::ALL,),
            Err(BackwardSliceError::UnknownValueRoot(ValueId(999)))
        );
    }
}
