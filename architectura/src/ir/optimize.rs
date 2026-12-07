use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use architectura_core::{
    binop_is_commutative, evaluate_binop, evaluate_compare, evaluate_unop, BinOp, BitVecConversion,
    ChoiceId, ChoiceKey, ChoiceRequest, ChoiceScope, ChoiceValidationError, CmpOp, ControlMapError,
    ControlValidationError, ExactBitVec, ExactEval, FalseGuardEffect, FalseLoadValue, GuardPolicy,
    MemoryAccessRequest, MemoryBindingKind, MemoryEventBindings, MemoryEventContract,
    MemoryEventKind, MemoryValidationError, OpaqueBitWidth, OpaqueExecutionId,
    OpaqueValidationError, ResourceLimits, SemanticControl, TransferMask, TransferMaskUnit, UnOp,
};

use crate::ir::ir::{ConvertKind, Fragment, Node, ValueId};
use crate::ir::{EventGraphError, EventId};

fn lane_fits(lane: u32, element_bits: u16, vector_bits: u16) -> bool {
    element_bits != 0
        && lane
            .checked_mul(u32::from(element_bits))
            .and_then(|offset| offset.checked_add(u32::from(element_bits)))
            .is_some_and(|end| end <= u32::from(vector_bits))
}

/// Whether no stable node identity repeats.
fn distinct_node_ids(ids: &[EventId]) -> bool {
    // Emitters allocate identities in order, so most fragments are already
    // strictly increasing and need no copy.
    if ids.windows(2).all(|pair| pair[0] < pair[1]) {
        return true;
    }
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).all(|pair| pair[0] != pair[1])
}

/// Set of fragment values with identities below the fragment's type-table
/// length, as one bit per value.
struct ValueSet {
    words: Vec<u64>,
    len: usize,
}

impl ValueSet {
    fn new(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
            len,
        }
    }

    fn contains(&self, value: &ValueId) -> bool {
        let index = value.0 as usize;
        index < self.len && self.words[index / 64] & (1 << (index % 64)) != 0
    }

    /// Insert a value inside the type table; returns whether it was absent.
    fn insert(&mut self, value: ValueId) -> bool {
        let index = value.0 as usize;
        assert!(index < self.len, "typed value is inside the type table");
        let bit = 1 << (index % 64);
        let absent = self.words[index / 64] & bit == 0;
        self.words[index / 64] |= bit;
        absent
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OptimizeConfig {
    pub fold_constants: bool,
    pub simplify_identities: bool,
    pub eliminate_dead_pure: bool,
    pub simplify_false_predicates: bool,
    pub canonicalize_expressions: bool,
    pub eliminate_common_subexpressions: bool,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            fold_constants: true,
            simplify_identities: true,
            eliminate_dead_pure: true,
            simplify_false_predicates: true,
            canonicalize_expressions: true,
            eliminate_common_subexpressions: true,
        }
    }
}

#[derive(Clone, Default, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct OptimizeStats {
    pub constants_folded: usize,
    pub aliases_eliminated: usize,
    pub false_effects_eliminated: usize,
    pub dead_nodes_eliminated: usize,
    pub expressions_canonicalized: usize,
    pub common_subexpressions_eliminated: usize,
    pub mappings: crate::ir::FragmentTransformMappings,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ValidationError {
    InvalidFidelity(architectura_core::FidelityValidationError),
    InvalidIncompleteness(Box<crate::ir::IncompletenessError>),
    InvalidObservations(Box<crate::ir::ObservationError>),
    IncompleteFragment(crate::ir::IncompletenessState),
    ObservationBoundFragment,
    InvalidNodeIdentities,
    InvalidOriginGraph(Box<crate::ir::OriginGraphError>),
    MissingEventOrigin(EventId),
    InvalidEventOrigin {
        event: EventId,
        origin: crate::ir::OriginId,
    },
    PcDerivedOriginOnNonConstant {
        event: EventId,
    },
    PcDerivedConstantMismatch {
        event: EventId,
    },
    NodeAfterUnconditionalFault {
        fault: EventId,
        event: EventId,
    },
    CanonicalPrefixRequiresProgressiveTransaction,
    DuplicateDefinition(ValueId),
    UseBeforeDefinition(ValueId),
    MissingType(ValueId),
    ZeroWidthValue(ValueId),
    NodeWidthMismatch {
        event: EventId,
        operation: &'static str,
        role: &'static str,
        value: ValueId,
        expected: u16,
        actual: u16,
    },
    InvalidConversionDirection {
        event: EventId,
        kind: ConvertKind,
        from: u16,
        to: u16,
    },
    LaneOutOfBounds {
        event: EventId,
        operation: &'static str,
        lane: u32,
        element_bits: u16,
        vector_bits: u16,
    },
    NonCanonicalConstant {
        event: EventId,
        bits: u16,
    },
    NonCanonicalWideConstant {
        event: EventId,
        bits: u16,
    },
    ArithmeticWidthOverflow {
        event: EventId,
        operation: &'static str,
        bits: u16,
    },
    InvalidIndexedRegisterBank {
        event: EventId,
        error: architectura_core::IndexedRegisterBankError,
    },
    ChoiceIdentityMismatch(ValueId),
    ChoiceWidthMismatch {
        value: ValueId,
        declared: u16,
        actual: u16,
    },
    InvalidChoice {
        value: ValueId,
        error: ChoiceValidationError,
    },
    IncompatibleInstructionExecutionChoice {
        key: ChoiceKey,
        first: EventId,
        second: EventId,
    },
    IncompatiblePersistentChoice {
        scope: ChoiceScope,
        key: ChoiceKey,
        first: EventId,
        second: EventId,
    },
    InvalidOpaqueDescriptor {
        event: EventId,
        error: OpaqueValidationError,
    },
    DuplicateOpaqueExecution {
        event: EventId,
        execution: OpaqueExecutionId,
    },
    NonMonotonicOpaqueExecution {
        event: EventId,
        previous: OpaqueExecutionId,
        current: OpaqueExecutionId,
    },
    OpaqueOutputArityMismatch {
        event: EventId,
        declared: usize,
        actual: usize,
    },
    OpaqueValueWidthMismatch {
        event: EventId,
        value: ValueId,
        declared: OpaqueBitWidth,
        actual: u16,
    },
    InvalidMemoryRequest {
        event: EventId,
        error: MemoryValidationError,
    },
    MemoryEventKindMismatch {
        event: EventId,
        expected: MemoryEventKind,
        actual: MemoryEventKind,
    },
    MemoryEventBindingsMismatch {
        event: EventId,
        declared: MemoryEventBindings,
        actual: MemoryEventBindings,
    },
    MemoryAddressWidthMismatch {
        event: EventId,
        expected: u16,
        actual: u16,
    },
    MemoryDataWidthMismatch {
        event: EventId,
        expected: u16,
        actual: u16,
    },
    MemoryGuardPolicyMismatch {
        event: EventId,
        expected_conditional: bool,
    },
    MemoryPredicateWidthMismatch {
        event: EventId,
        actual: u16,
    },
    MemoryStatusWidthMismatch {
        event: EventId,
        actual: u16,
    },
    MemoryEventInputWidthMismatch {
        event: EventId,
        input: MemoryBindingKind,
        expected: u16,
        actual: u16,
    },
    UnsupportedMemoryTransferMaskUnit {
        event: EventId,
    },
    MemoryFalseLoadPolicyMismatch {
        event: EventId,
        load: bool,
    },
    UnboundDynamicMemoryMask {
        event: EventId,
    },
    InvalidEventGraph(EventGraphError),
    InvalidControl(ControlValidationError),
    UnsupportedControlEffect,
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFidelity(error) => {
                write!(f, "invalid semantic-fidelity declaration: {error}")
            }
            Self::InvalidIncompleteness(error) => {
                write!(f, "invalid lifting-incompleteness metadata: {error}")
            }
            Self::InvalidObservations(error) => {
                write!(f, "invalid external-observation metadata: {error}")
            }
            Self::IncompleteFragment(state) => {
                write!(f, "destructive transform rejected for {state:?} fragment")
            }
            Self::ObservationBoundFragment => {
                f.write_str("destructive transform rejected for observation-bound fragment")
            }
            Self::InvalidNodeIdentities => {
                f.write_str("invalid or duplicate stable node identities")
            }
            Self::InvalidOriginGraph(error) => write!(f, "invalid origin graph: {error}"),
            Self::MissingEventOrigin(event) => write!(f, "event {event:?} has no origin"),
            Self::InvalidEventOrigin { event, origin } => {
                write!(f, "event {event:?} refers to missing origin {origin:?}")
            }
            Self::PcDerivedOriginOnNonConstant { event } => write!(
                f,
                "event {event:?} declares a PC-derived constant origin on a non-constant node"
            ),
            Self::PcDerivedConstantMismatch { event } => write!(
                f,
                "event {event:?} does not match its relocatable PC base and displacement"
            ),
            Self::NodeAfterUnconditionalFault { fault, event } => write!(
                f,
                "event {event:?} follows unconditional fault event {fault:?}"
            ),
            Self::CanonicalPrefixRequiresProgressiveTransaction => f.write_str(
                "canonical-prefix progress requires a progressive transaction model",
            ),
            Self::DuplicateDefinition(v) => write!(f, "duplicate definition of {v:?}"),
            Self::UseBeforeDefinition(v) => write!(f, "use before definition of {v:?}"),
            Self::MissingType(v) => write!(f, "missing width for {v:?}"),
            Self::ZeroWidthValue(v) => write!(f, "value {v:?} has forbidden zero width"),
            Self::NodeWidthMismatch {
                event,
                operation,
                role,
                value,
                expected,
                actual,
            } => write!(
                f,
                "{operation} at {event:?} requires {role} {value:?} to be i{expected}, found i{actual}"
            ),
            Self::InvalidConversionDirection {
                event,
                kind,
                from,
                to,
            } => write!(
                f,
                "{kind:?} at {event:?} has invalid width direction i{from} -> i{to}"
            ),
            Self::LaneOutOfBounds {
                event,
                operation,
                lane,
                element_bits,
                vector_bits,
            } => write!(
                f,
                "{operation} at {event:?} selects lane {lane} of i{element_bits} elements outside i{vector_bits}"
            ),
            Self::NonCanonicalConstant { event, bits } => write!(
                f,
                "constant at {event:?} is not canonical for its i{bits} result"
            ),
            Self::NonCanonicalWideConstant { event, bits } => write!(
                f,
                "wide constant at {event:?} is not canonical for its i{bits} result"
            ),
            Self::ArithmeticWidthOverflow {
                event,
                operation,
                bits,
            } => write!(
                f,
                "{operation} at {event:?} cannot represent its result width for i{bits} operands"
            ),
            Self::InvalidIndexedRegisterBank { event, error } => {
                write!(f, "invalid indexed register bank at {event:?}: {error}")
            }
            Self::ChoiceIdentityMismatch(v) => {
                write!(f, "choice identity does not match produced value {v:?}")
            }
            Self::ChoiceWidthMismatch {
                value,
                declared,
                actual,
            } => write!(
                f,
                "choice {value:?} declares {declared} bits but its value has {actual}"
            ),
            Self::InvalidChoice { value, error } => {
                write!(f, "invalid choice {value:?}: {error}")
            }
            Self::IncompatibleInstructionExecutionChoice { key, first, second } => write!(
                f,
                "instruction-execution choice key {key:?} has incompatible requests at {first:?} and {second:?}"
            ),
            Self::IncompatiblePersistentChoice {
                scope,
                key,
                first,
                second,
            } => write!(
                f,
                "persistent choice {scope:?}/{key:?} has incompatible requests at {first:?} and {second:?}"
            ),
            Self::InvalidOpaqueDescriptor { event, error } => {
                write!(f, "invalid opaque descriptor at {event:?}: {error}")
            }
            Self::DuplicateOpaqueExecution { event, execution } => write!(
                f,
                "opaque execution {execution:?} is duplicated at {event:?}"
            ),
            Self::NonMonotonicOpaqueExecution {
                event,
                previous,
                current,
            } => write!(
                f,
                "opaque execution {current:?} at {event:?} does not follow {previous:?}"
            ),
            Self::OpaqueOutputArityMismatch {
                event,
                declared,
                actual,
            } => write!(
                f,
                "opaque node at {event:?} has {actual} outputs but declares {declared}"
            ),
            Self::OpaqueValueWidthMismatch {
                event,
                value,
                declared,
                actual,
            } => write!(
                f,
                "opaque value {value:?} at {event:?} has i{actual}, outside {declared:?}"
            ),
            Self::InvalidMemoryRequest { event, error } => {
                write!(f, "invalid memory request at {event:?}: {error}")
            }
            Self::MemoryEventKindMismatch {
                event,
                expected,
                actual,
            } => write!(
                f,
                "memory event {event:?} has kind {actual:?}, expected {expected:?}"
            ),
            Self::MemoryEventBindingsMismatch {
                event,
                declared,
                actual,
            } => write!(
                f,
                "memory event {event:?} declares bindings {declared:?}, actual inputs imply {actual:?}"
            ),
            Self::MemoryAddressWidthMismatch {
                event,
                expected,
                actual,
            } => write!(
                f,
                "memory event {event:?} requires a {expected}-bit address, found {actual} bits"
            ),
            Self::MemoryDataWidthMismatch {
                event,
                expected,
                actual,
            } => write!(
                f,
                "memory event {event:?} transfers {expected} bits, found {actual}-bit data"
            ),
            Self::MemoryGuardPolicyMismatch {
                event,
                expected_conditional,
            } => write!(
                f,
                "memory event {event:?} requires a {} guard policy",
                if *expected_conditional {
                    "conditional"
                } else {
                    "unconditional"
                }
            ),
            Self::MemoryPredicateWidthMismatch { event, actual } => write!(
                f,
                "conditional memory event {event:?} requires an i1 predicate, found i{actual}"
            ),
            Self::MemoryStatusWidthMismatch { event, actual } => write!(
                f,
                "memory event {event:?} requires an i1 status, found i{actual}"
            ),
            Self::MemoryEventInputWidthMismatch {
                event,
                input,
                expected,
                actual,
            } => write!(
                f,
                "memory event {event:?} input {input:?} requires i{expected}, found i{actual}"
            ),
            Self::UnsupportedMemoryTransferMaskUnit { event } => write!(
                f,
                "memory event {event:?} uses an unsupported future transfer-mask unit"
            ),
            Self::MemoryFalseLoadPolicyMismatch { event, load } => write!(
                f,
                "conditional memory {} {event:?} has an incompatible false-load policy",
                if *load { "load" } else { "store" }
            ),
            Self::UnboundDynamicMemoryMask { event } => write!(
                f,
                "memory event {event:?} requests a dynamic transfer mask but carries no mask value"
            ),
            Self::InvalidEventGraph(error) => write!(f, "invalid event graph: {error}"),
            Self::InvalidControl(error) => write!(f, "invalid terminal control: {error}"),
            Self::UnsupportedControlEffect => {
                f.write_str("unsupported future semantic-control variant")
            }
        }
    }
}

impl std::error::Error for ValidationError {}

impl Fragment {
    pub fn validate(&self) -> Result<(), ValidationError> {
        self.semantic_fidelity
            .validate()
            .map_err(ValidationError::InvalidFidelity)?;
        if matches!(
            self.progress,
            architectura_core::ProgressModel::CanonicalPrefix
        ) && !matches!(
            self.transaction,
            architectura_core::TransactionModel::Progressive
        ) {
            return Err(ValidationError::CanonicalPrefixRequiresProgressiveTransaction);
        }
        self.incompleteness
            .validate()
            .map_err(|error| ValidationError::InvalidIncompleteness(Box::new(error)))?;
        self.observations
            .validate_for_fragment(self)
            .map_err(|error| ValidationError::InvalidObservations(Box::new(error)))?;
        if self.node_ids.len() != self.nodes.len() || !distinct_node_ids(&self.node_ids) {
            return Err(ValidationError::InvalidNodeIdentities);
        }
        self.origin_graph
            .validate()
            .map_err(|error| ValidationError::InvalidOriginGraph(Box::new(error)))?;
        for event in self
            .node_ids
            .iter()
            .copied()
            .chain(std::iter::once(EventId::TERMINAL))
        {
            let origin = self
                .event_origins
                .get(&event)
                .copied()
                .ok_or(ValidationError::MissingEventOrigin(event))?;
            if self.origin_graph.node(origin).is_none() {
                return Err(ValidationError::InvalidEventOrigin { event, origin });
            }
        }
        for (&event, &origin) in &self.event_origins {
            if self.origin_graph.node(origin).is_none() {
                return Err(ValidationError::InvalidEventOrigin { event, origin });
            }
        }
        let mut defined = ValueSet::new(self.value_bits.len());
        // Strictly increasing by the monotonicity check below, so a binary
        // search finds any earlier duplicate.
        let mut opaque_executions: Vec<OpaqueExecutionId> = Vec::new();
        let mut instruction_choices: BTreeMap<ChoiceKey, (ChoiceRequest, EventId)> =
            BTreeMap::new();
        let mut persistent_choices: BTreeMap<(ChoiceScope, ChoiceKey), (ChoiceRequest, EventId)> =
            BTreeMap::new();
        let mut previous_opaque_execution = None;
        let mut unconditional_fault = None;
        for (index, (&event, node)) in self.node_ids.iter().zip(&self.nodes).enumerate() {
            if let Some(fault) = unconditional_fault {
                // Ordered bundles retain one final structural checkpoint even
                // when the last member faults. The checkpoint is not visible
                // on the exceptional outcome; it names the completion boundary
                // used only by the non-exceptional projection. No value/effect
                // node, or non-final checkpoint, may follow the fault.
                let trailing_bundle_checkpoint =
                    matches!(node, Node::Commit) && index + 1 == self.nodes.len();
                if !trailing_bundle_checkpoint {
                    return Err(ValidationError::NodeAfterUnconditionalFault { fault, event });
                }
            }
            if let Node::Choice { dst, spec } = node {
                if spec.id != ChoiceId(dst.0) {
                    return Err(ValidationError::ChoiceIdentityMismatch(*dst));
                }
                let actual = self.bits(*dst).ok_or(ValidationError::MissingType(*dst))?;
                if spec.request.bits != actual {
                    return Err(ValidationError::ChoiceWidthMismatch {
                        value: *dst,
                        declared: spec.request.bits,
                        actual,
                    });
                }
                spec.validate()
                    .map_err(|error| ValidationError::InvalidChoice { value: *dst, error })?;
                if spec.request.scope == ChoiceScope::InstructionExecution {
                    let key = spec
                        .request
                        .correlation
                        .expect("a validated instruction-execution choice carries a key");
                    if let Some(&(existing, first)) = instruction_choices.get(&key) {
                        if existing != spec.request {
                            return Err(ValidationError::IncompatibleInstructionExecutionChoice {
                                key,
                                first,
                                second: event,
                            });
                        }
                    } else {
                        instruction_choices.insert(key, (spec.request, event));
                    }
                } else if spec.request.scope.is_persistent() {
                    let key = spec
                        .request
                        .correlation
                        .expect("a validated persistent choice carries a key");
                    let identity = (spec.request.scope, key);
                    if let Some(&(existing, first)) = persistent_choices.get(&identity) {
                        if existing != spec.request {
                            return Err(ValidationError::IncompatiblePersistentChoice {
                                scope: spec.request.scope,
                                key,
                                first,
                                second: event,
                            });
                        }
                    } else {
                        persistent_choices.insert(identity, (spec.request, event));
                    }
                }
            }
            if let Some(descriptor) = node.intrinsic_descriptor() {
                descriptor
                    .validate(node.inputs().len())
                    .map_err(|error| ValidationError::InvalidOpaqueDescriptor { event, error })?;
                let execution = node
                    .intrinsic_execution()
                    .expect("an intrinsic descriptor has an execution identity");
                if opaque_executions.binary_search(&execution).is_ok() {
                    return Err(ValidationError::DuplicateOpaqueExecution { event, execution });
                }
                if previous_opaque_execution.is_some_and(|previous| execution <= previous) {
                    return Err(ValidationError::NonMonotonicOpaqueExecution {
                        event,
                        previous: previous_opaque_execution.expect("checked Some"),
                        current: execution,
                    });
                }
                previous_opaque_execution = Some(execution);
                opaque_executions.push(execution);
                self.validate_opaque_node(event, node, descriptor)?;
            }
            self.validate_memory_node(event, node)?;
            self.validate_pc_derived_constant(event, node)?;
            for input in node.inputs() {
                if !defined.contains(&input) {
                    return Err(ValidationError::UseBeforeDefinition(input));
                }
            }
            for output in node.outputs() {
                let bits = self
                    .bits(output)
                    .ok_or(ValidationError::MissingType(output))?;
                if bits == 0 {
                    return Err(ValidationError::ZeroWidthValue(output));
                }
                if !defined.insert(output) {
                    return Err(ValidationError::DuplicateDefinition(output));
                }
            }
            self.validate_node_types(event, node)?;
            if matches!(node, Node::Fault { .. }) {
                unconditional_fault = Some(event);
            }
        }
        for (index, bits) in self.value_bits.iter().copied().enumerate() {
            let value = ValueId(u32::try_from(index).unwrap_or(u32::MAX));
            if bits == 0 {
                return Err(ValidationError::ZeroWidthValue(value));
            }
        }
        for input in self
            .control_inputs()
            .ok_or(ValidationError::UnsupportedControlEffect)?
        {
            if !defined.contains(&input) {
                return Err(ValidationError::UseBeforeDefinition(input));
            }
        }
        // `value_bits` is an allocation/type table and intentionally retains
        // entries for values whose producers were removed.  Outer roots must
        // therefore be checked against the live definition set, not merely
        // against `bits`, or a containing function can retain a typed but
        // unreplayable value reference.
        for &root in &self.external_roots {
            if !defined.contains(&root) {
                return Err(ValidationError::UseBeforeDefinition(root));
            }
        }
        self.control
            .validate_with_widths(&ResourceLimits::STANDARD, |value| self.bits(*value))
            .map_err(ValidationError::InvalidControl)?;
        self.event_graph()
            .map_err(ValidationError::InvalidEventGraph)?;
        Ok(())
    }

    fn validate_pc_derived_constant(
        &self,
        event: EventId,
        node: &Node,
    ) -> Result<(), ValidationError> {
        let origin = self
            .event_origins
            .get(&event)
            .copied()
            .ok_or(ValidationError::MissingEventOrigin(event))?;
        let site = self
            .origin_graph
            .semantic_site(origin)
            .map_err(|error| ValidationError::InvalidOriginGraph(Box::new(error)))?;
        let Some(pc_origin) = site.and_then(architectura_core::SemanticSite::pc_derived_constant)
        else {
            return Ok(());
        };

        let output = match node {
            Node::Const { dst, .. } | Node::WideConst { dst, .. } => *dst,
            _ => return Err(ValidationError::PcDerivedOriginOnNonConstant { event }),
        };
        let bits = self
            .bits(output)
            .ok_or(ValidationError::MissingType(output))?;
        let architectura_core::PcDerivedConstantOrigin::Relocatable {
            base_value,
            displacement,
            ..
        } = pc_origin
        else {
            return Ok(());
        };
        let resolved = (base_value as i64).wrapping_add(displacement);
        let low_mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let matches = match node {
            Node::Const { value, .. } => {
                !(bits > 64 && resolved < 0) && *value == (resolved as u64 & low_mask)
            }
            Node::WideConst {
                limbs,
                bits: node_bits,
                ..
            } => {
                let mut expected =
                    vec![if resolved < 0 { u64::MAX } else { 0 }; usize::from(bits).div_ceil(64)];
                expected[0] = resolved as u64;
                if bits % 64 != 0 {
                    let last_mask = (1u64 << (bits % 64)) - 1;
                    if let Some(last) = expected.last_mut() {
                        *last &= last_mask;
                    }
                }
                *node_bits == bits && *limbs == expected
            }
            _ => unreachable!("constant shape checked above"),
        };
        if matches {
            Ok(())
        } else {
            Err(ValidationError::PcDerivedConstantMismatch { event })
        }
    }

    fn validate_node_types(&self, event: EventId, node: &Node) -> Result<(), ValidationError> {
        let width = |value: ValueId| self.bits(value).ok_or(ValidationError::MissingType(value));
        let expect = |operation: &'static str,
                      role: &'static str,
                      value: ValueId,
                      expected: u16|
         -> Result<(), ValidationError> {
            let actual = width(value)?;
            if actual == expected {
                Ok(())
            } else {
                Err(ValidationError::NodeWidthMismatch {
                    event,
                    operation,
                    role,
                    value,
                    expected,
                    actual,
                })
            }
        };

        match node {
            Node::Const { dst, value } => {
                let bits = width(*dst)?;
                let high_bits_set = bits < 64 && (*value >> bits) != 0;
                if high_bits_set {
                    return Err(ValidationError::NonCanonicalConstant { event, bits });
                }
            }
            Node::WideConst { dst, limbs, bits } => {
                expect("WideConst", "result", *dst, *bits)?;
                let expected_limbs = usize::from(*bits).div_ceil(64);
                let high_bits_set = bits % 64 != 0
                    && limbs.last().is_some_and(|last| {
                        let mask = (1u64 << (bits % 64)) - 1;
                        *last & !mask != 0
                    });
                if limbs.len() != expected_limbs || high_bits_set {
                    return Err(ValidationError::NonCanonicalWideConstant { event, bits: *bits });
                }
            }
            Node::ReadReg { dst, reg } => {
                expect("ReadReg", "result", *dst, reg.bits)?;
            }
            Node::BinOp {
                dst,
                op,
                a,
                b,
                bits,
                ..
            } => {
                expect("BinOp", "left operand", *a, *bits)?;
                expect("BinOp", "right operand", *b, *bits)?;
                let result = if matches!(op, BinOp::MulWideU | BinOp::MulWideS) {
                    bits.checked_mul(2)
                        .ok_or(ValidationError::ArithmeticWidthOverflow {
                            event,
                            operation: "wide multiplication",
                            bits: *bits,
                        })?
                } else {
                    *bits
                };
                expect("BinOp", "result", *dst, result)?;
            }
            Node::UnOp { dst, a, bits, .. } => {
                expect("UnOp", "operand", *a, *bits)?;
                expect("UnOp", "result", *dst, *bits)?;
            }
            Node::Compare { dst, a, b, .. } => {
                let operand_bits = width(*a)?;
                expect("Compare", "right operand", *b, operand_bits)?;
                expect("Compare", "result", *dst, 1)?;
            }
            Node::Convert {
                dst,
                kind,
                a,
                to_bits,
            } => {
                let from = width(*a)?;
                expect("Convert", "result", *dst, *to_bits)?;
                let direction_is_valid = match kind {
                    ConvertKind::Zext | ConvertKind::Sext => *to_bits > from,
                    ConvertKind::Trunc => *to_bits < from,
                };
                if !direction_is_valid {
                    return Err(ValidationError::InvalidConversionDirection {
                        event,
                        kind: *kind,
                        from,
                        to: *to_bits,
                    });
                }
            }
            Node::Select {
                dst,
                cond,
                if_true,
                if_false,
            } => {
                expect("Select", "condition", *cond, 1)?;
                let arm_bits = width(*if_true)?;
                expect("Select", "false arm", *if_false, arm_bits)?;
                expect("Select", "result", *dst, arm_bits)?;
            }
            Node::ExtractElement {
                dst,
                vector,
                lane,
                element_bits,
            } => {
                expect("ExtractElement", "result", *dst, *element_bits)?;
                let vector_bits = width(*vector)?;
                if !lane_fits(*lane, *element_bits, vector_bits) {
                    return Err(ValidationError::LaneOutOfBounds {
                        event,
                        operation: "ExtractElement",
                        lane: *lane,
                        element_bits: *element_bits,
                        vector_bits,
                    });
                }
            }
            Node::InsertElement {
                dst,
                vector,
                element,
                lane,
                total_bits,
            } => {
                expect("InsertElement", "packed input", *vector, *total_bits)?;
                expect("InsertElement", "result", *dst, *total_bits)?;
                let element_bits = width(*element)?;
                if !lane_fits(*lane, element_bits, *total_bits) {
                    return Err(ValidationError::LaneOutOfBounds {
                        event,
                        operation: "InsertElement",
                        lane: *lane,
                        element_bits,
                        vector_bits: *total_bits,
                    });
                }
            }
            Node::WriteRegCond {
                reg, value, cond, ..
            } => {
                expect("WriteRegCond", "value", *value, reg.bits)?;
                expect("WriteRegCond", "predicate", *cond, 1)?;
            }
            Node::WriteReg { reg, value, .. } => {
                expect("WriteReg", "value", *value, reg.bits)?;
            }
            Node::IndexedRegisterRead { bank, index } => {
                bank.validate()
                    .map_err(|error| ValidationError::InvalidIndexedRegisterBank {
                        event,
                        error,
                    })?;
                expect("IndexedRegisterRead", "selector", *index, bank.index_bits())?;
            }
            Node::IndexedRegisterWrite { bank, index, value } => {
                bank.validate()
                    .map_err(|error| ValidationError::InvalidIndexedRegisterBank {
                        event,
                        error,
                    })?;
                expect(
                    "IndexedRegisterWrite",
                    "selector",
                    *index,
                    bank.index_bits(),
                )?;
                expect("IndexedRegisterWrite", "value", *value, bank.element_bits())?;
            }
            Node::FpUnary {
                dst,
                status,
                kind,
                value,
                from_bits,
                to_bits,
                control,
                ..
            } => {
                expect("FpUnary", "operand", *value, *from_bits)?;
                if matches!(kind, crate::ir::FpUnaryKind::Unary(_)) {
                    expect("FpUnary", "operand", *value, *to_bits)?;
                }
                expect("FpUnary", "result", *dst, *to_bits)?;
                if let Some(status) = status {
                    expect("FpUnary", "exception status", *status, 32)?;
                }
                if let Some((value, width)) = control {
                    expect("FpUnary", "control", *value, *width)?;
                }
            }
            Node::FpCompare {
                dst,
                status,
                a,
                b,
                bits,
                ..
            } => {
                expect("FpCompare", "left operand", *a, *bits)?;
                expect("FpCompare", "right operand", *b, *bits)?;
                expect("FpCompare", "result", *dst, 1)?;
                if let Some(status) = status {
                    expect("FpCompare", "exception status", *status, 32)?;
                }
            }
            Node::FpBinOpStatus {
                dst,
                status,
                a,
                b,
                bits,
                control,
                ..
            } => {
                expect("FpBinOpStatus", "left operand", *a, *bits)?;
                expect("FpBinOpStatus", "right operand", *b, *bits)?;
                expect("FpBinOpStatus", "result", *dst, *bits)?;
                expect("FpBinOpStatus", "exception status", *status, 32)?;
                if let Some((value, width)) = control {
                    expect("FpBinOpStatus", "control", *value, *width)?;
                }
            }
            Node::FpBinOp {
                dst, a, b, bits, ..
            } => {
                expect("FpBinOp", "left operand", *a, *bits)?;
                expect("FpBinOp", "right operand", *b, *bits)?;
                expect("FpBinOp", "result", *dst, *bits)?;
            }
            Node::FpFma {
                dst,
                a,
                b,
                c,
                bits,
                control,
                ..
            } => {
                expect("FpFma", "left operand", *a, *bits)?;
                expect("FpFma", "right operand", *b, *bits)?;
                expect("FpFma", "addend", *c, *bits)?;
                expect("FpFma", "result", *dst, *bits)?;
                if let Some((value, width)) = control {
                    expect("FpFma", "control", *value, *width)?;
                }
            }
            Node::FpFmaStatus {
                dst,
                status,
                a,
                b,
                c,
                bits,
                control,
                ..
            } => {
                expect("FpFma", "left operand", *a, *bits)?;
                expect("FpFma", "right operand", *b, *bits)?;
                expect("FpFma", "addend", *c, *bits)?;
                expect("FpFma", "result", *dst, *bits)?;
                expect("FpFmaStatus", "exception status", *status, 32)?;
                if let Some((value, width)) = control {
                    expect("FpFma", "control", *value, *width)?;
                }
            }
            Node::TrapIf { cond, .. } => {
                expect("TrapIf", "condition", *cond, 1)?;
            }
            Node::Require { pred, .. } => {
                expect("Require", "predicate", *pred, 1)?;
            }
            Node::LoadTry { fault, .. } => {
                expect("LoadTry", "fault result", *fault, 1)?;
            }
            Node::OpaqueValue { .. }
            | Node::Choice { .. }
            | Node::Load { .. }
            | Node::LoadCond { .. }
            | Node::Store { .. }
            | Node::StoreCond { .. }
            | Node::ProbeWrite { .. }
            | Node::Intrinsic { .. }
            | Node::IntrinsicMulti { .. }
            | Node::AtomicRmw { .. }
            | Node::AtomicCmpxchg { .. }
            | Node::LoadExcl { .. }
            | Node::StoreExcl { .. }
            | Node::Fence { .. }
            | Node::ClearReservation { .. }
            | Node::Commit
            | Node::Fault { .. } => {}
        }
        Ok(())
    }

    fn validate_opaque_node(
        &self,
        event: EventId,
        node: &Node,
        descriptor: &architectura_core::OpaqueIntrinsic,
    ) -> Result<(), ValidationError> {
        let outputs = node.outputs();
        if outputs.len() != descriptor.outputs.len() {
            return Err(ValidationError::OpaqueOutputArityMismatch {
                event,
                declared: descriptor.outputs.len(),
                actual: outputs.len(),
            });
        }
        for (&value, output) in outputs.iter().zip(&descriptor.outputs) {
            let actual = self
                .bits(value)
                .ok_or(ValidationError::MissingType(value))?;
            if actual != output.bits {
                return Err(ValidationError::OpaqueValueWidthMismatch {
                    event,
                    value,
                    declared: OpaqueBitWidth::Exact(output.bits),
                    actual,
                });
            }
        }
        for (&value, input) in node.inputs().iter().zip(&descriptor.inputs) {
            let actual = self
                .bits(value)
                .ok_or(ValidationError::MissingType(value))?;
            let valid = match input.width {
                OpaqueBitWidth::Exact(bits) => actual == bits,
                OpaqueBitWidth::Range { min, max } => (min..=max).contains(&actual),
                OpaqueBitWidth::Unknown => true,
                _ => false,
            };
            if !valid {
                return Err(ValidationError::OpaqueValueWidthMismatch {
                    event,
                    value,
                    declared: input.width,
                    actual,
                });
            }
        }
        Ok(())
    }

    fn validate_memory_node(&self, event: EventId, node: &Node) -> Result<(), ValidationError> {
        if matches!(
            node,
            Node::AtomicRmw { .. }
                | Node::AtomicCmpxchg { .. }
                | Node::LoadExcl { .. }
                | Node::StoreExcl { .. }
        ) {
            return self.validate_atomic_memory_node(event, node);
        }
        let (addr, data, predicate, request, expected_conditional) = match node {
            Node::Load { dst, addr, request } => (*addr, Some(*dst), None, request, false),
            Node::LoadTry {
                dst,
                addr,
                cond,
                request,
                ..
            }
            | Node::LoadCond {
                dst,
                addr,
                cond,
                request,
            } => (*addr, Some(*dst), Some(*cond), request, true),
            Node::Store {
                addr,
                value,
                request,
            } => (*addr, Some(*value), None, request, false),
            Node::StoreCond {
                addr,
                value,
                cond,
                request,
            } => (*addr, Some(*value), Some(*cond), request, true),
            Node::ProbeWrite {
                addr,
                cond,
                request,
            } => (*addr, None, *cond, request, cond.is_some()),
            _ => return Ok(()),
        };
        request
            .validate()
            .map_err(|error| ValidationError::InvalidMemoryRequest { event, error })?;
        if matches!(&request.transfer_mask, TransferMask::Dynamic { .. }) {
            return Err(ValidationError::UnboundDynamicMemoryMask { event });
        }
        let actual_address = self.bits(addr).ok_or(ValidationError::MissingType(addr))?;
        if actual_address != request.address_width_bits {
            return Err(ValidationError::MemoryAddressWidthMismatch {
                event,
                expected: request.address_width_bits,
                actual: actual_address,
            });
        }
        if let Some(data) = data {
            let actual_data = self.bits(data).ok_or(ValidationError::MissingType(data))?;
            if actual_data != request.data_width_bits {
                return Err(ValidationError::MemoryDataWidthMismatch {
                    event,
                    expected: request.data_width_bits,
                    actual: actual_data,
                });
            }
        }
        if matches!(node, Node::LoadTry { .. })
            && !matches!(
                request.guard,
                GuardPolicy::Conditional {
                    false_effect: architectura_core::FalseGuardEffect::SuppressAccessAndFaults,
                    false_load: FalseLoadValue::Zero,
                    ..
                }
            )
        {
            return Err(ValidationError::MemoryFalseLoadPolicyMismatch { event, load: true });
        }
        let conditional = matches!(&request.guard, GuardPolicy::Conditional { .. });
        if conditional != expected_conditional {
            return Err(ValidationError::MemoryGuardPolicyMismatch {
                event,
                expected_conditional,
            });
        }
        match (node, &request.guard) {
            (
                Node::LoadTry { .. } | Node::LoadCond { .. },
                GuardPolicy::Conditional {
                    false_load: FalseLoadValue::NotApplicable,
                    ..
                },
            ) => return Err(ValidationError::MemoryFalseLoadPolicyMismatch { event, load: true }),
            (
                Node::StoreCond { .. } | Node::ProbeWrite { .. },
                GuardPolicy::Conditional { false_load, .. },
            ) if !matches!(false_load, FalseLoadValue::NotApplicable) => {
                return Err(ValidationError::MemoryFalseLoadPolicyMismatch { event, load: false })
            }
            _ => {}
        }
        if let Some(predicate) = predicate {
            let actual = self
                .bits(predicate)
                .ok_or(ValidationError::MissingType(predicate))?;
            if actual != 1 {
                return Err(ValidationError::MemoryPredicateWidthMismatch { event, actual });
            }
        }
        Ok(())
    }

    fn validate_atomic_memory_node(
        &self,
        site: EventId,
        node: &Node,
    ) -> Result<(), ValidationError> {
        let (addr, data, status, contract, expected_kind): (
            ValueId,
            Vec<ValueId>,
            Vec<ValueId>,
            &MemoryEventContract<ValueId>,
            MemoryEventKind,
        ) = match node {
            // `CompareAdd` packs comparand and addend into a value twice the
            // access width; only its returned old value is access-wide, so
            // the packed value is checked against `AtomicOp::value_bits` here.
            Node::AtomicRmw {
                dst,
                op,
                addr,
                value,
                event,
            } => {
                let expected = op.value_bits(event.request().data_width_bits);
                if expected != event.request().data_width_bits {
                    let actual = self
                        .bits(*value)
                        .ok_or(ValidationError::MissingType(*value))?;
                    if actual != expected {
                        return Err(ValidationError::MemoryDataWidthMismatch {
                            event: site,
                            expected,
                            actual,
                        });
                    }
                    (
                        *addr,
                        vec![*dst],
                        Vec::new(),
                        event,
                        MemoryEventKind::ReadModifyWrite,
                    )
                } else {
                    (
                        *addr,
                        vec![*value, *dst],
                        Vec::new(),
                        event,
                        MemoryEventKind::ReadModifyWrite,
                    )
                }
            }
            Node::AtomicCmpxchg {
                old,
                ok,
                addr,
                expected,
                desired,
                event,
            } => (
                *addr,
                vec![*expected, *desired, *old],
                vec![*ok],
                event,
                MemoryEventKind::CompareExchange,
            ),
            Node::LoadExcl {
                dst, addr, event, ..
            } => (
                *addr,
                vec![*dst],
                Vec::new(),
                event,
                MemoryEventKind::LoadExclusive,
            ),
            Node::StoreExcl {
                dst,
                addr,
                value,
                event,
            } => (
                *addr,
                vec![*value],
                vec![*dst],
                event,
                MemoryEventKind::StoreExclusive,
            ),
            _ => return Ok(()),
        };

        let descriptor = contract.descriptor();
        if descriptor.kind != expected_kind {
            return Err(ValidationError::MemoryEventKindMismatch {
                event: site,
                expected: expected_kind,
                actual: descriptor.kind,
            });
        }
        let actual_bindings = contract.inputs().descriptor_bindings();
        if descriptor.bindings != actual_bindings {
            return Err(ValidationError::MemoryEventBindingsMismatch {
                event: site,
                declared: descriptor.bindings,
                actual: actual_bindings,
            });
        }
        let request = contract.request();
        request
            .validate_event(descriptor)
            .map_err(|error| ValidationError::InvalidMemoryRequest { event: site, error })?;

        let actual_address = self.bits(addr).ok_or(ValidationError::MissingType(addr))?;
        if actual_address != request.address_width_bits {
            return Err(ValidationError::MemoryAddressWidthMismatch {
                event: site,
                expected: request.address_width_bits,
                actual: actual_address,
            });
        }
        for value in data {
            let actual = self
                .bits(value)
                .ok_or(ValidationError::MissingType(value))?;
            if actual != request.data_width_bits {
                return Err(ValidationError::MemoryDataWidthMismatch {
                    event: site,
                    expected: request.data_width_bits,
                    actual,
                });
            }
        }
        for value in status {
            let actual = self
                .bits(value)
                .ok_or(ValidationError::MissingType(value))?;
            if actual != 1 {
                return Err(ValidationError::MemoryStatusWidthMismatch {
                    event: site,
                    actual,
                });
            }
        }

        let inputs = contract.inputs();
        self.validate_memory_event_input(site, MemoryBindingKind::Predicate, inputs.predicate, 1)?;
        if let Some(mask) = inputs.dynamic_transfer_mask {
            let expected = match request.transfer_mask {
                TransferMask::Dynamic {
                    unit: TransferMaskUnit::Bit,
                } => request.data_width_bits,
                TransferMask::Dynamic {
                    unit: TransferMaskUnit::Byte,
                } => request.data_width_bits / 8,
                TransferMask::Dynamic { .. } => {
                    return Err(ValidationError::UnsupportedMemoryTransferMaskUnit { event: site });
                }
                _ => request.data_width_bits,
            };
            self.validate_memory_event_input(
                site,
                MemoryBindingKind::DynamicTransferMask,
                Some(mask),
                expected,
            )?;
        }
        self.validate_memory_event_input(
            site,
            MemoryBindingKind::FalseDataPassthrough,
            inputs.false_data_passthrough,
            request.data_width_bits,
        )?;
        self.validate_memory_event_input(
            site,
            MemoryBindingKind::FalseStatusPassthrough,
            inputs.false_status_passthrough,
            1,
        )?;
        Ok(())
    }

    fn validate_memory_event_input(
        &self,
        site: EventId,
        input: MemoryBindingKind,
        value: Option<ValueId>,
        expected: u16,
    ) -> Result<(), ValidationError> {
        let Some(value) = value else {
            return Ok(());
        };
        let actual = self
            .bits(value)
            .ok_or(ValidationError::MissingType(value))?;
        if actual != expected {
            return Err(ValidationError::MemoryEventInputWidthMismatch {
                event: site,
                input,
                expected,
                actual,
            });
        }
        Ok(())
    }

    /// Rewrite all uses of fragment-local SSA values without changing any
    /// definition or stable node identity.
    ///
    /// This is the transactional editing boundary for external analysis passes:
    /// node operands, terminal control values, and containing-function roots are
    /// updated and validated together. The caller remains responsible for mapping any
    /// [`crate::ir::BlockValue`] references held by a containing function.
    pub fn rewrite_value_uses(
        &mut self,
        mut rewrite: impl FnMut(ValueId) -> ValueId,
    ) -> Result<(), ValidationError> {
        if self.incompleteness.state().blocks_destructive_transforms() {
            return Err(ValidationError::IncompleteFragment(
                self.incompleteness.state(),
            ));
        }
        if self.observations.has_bindings() {
            return Err(ValidationError::ObservationBoundFragment);
        }
        let mut candidate = self.clone();
        for node in &mut candidate.nodes {
            node.rewrite_inputs(&mut rewrite);
        }
        rewrite_control(&mut candidate.control, &candidate.value_bits, &mut rewrite)?;
        for root in &mut candidate.external_roots {
            *root = rewrite(*root);
        }
        let events: Vec<_> = candidate
            .node_ids
            .iter()
            .copied()
            .chain(std::iter::once(EventId::TERMINAL))
            .collect();
        for event in events {
            candidate.transform_event_origin(event, "rewrite-value-uses");
        }
        candidate.validate()?;
        *self = candidate;
        Ok(())
    }

    /// Normalize this instruction fragment without removing observable register,
    /// memory, fault, atomic, fence, or intrinsic effects.
    ///
    /// When the fragment belongs to a [`crate::ir::Function`], use
    /// [`crate::ir::Function::optimize_fragments`] instead. Only the function-owned
    /// boundary can remap terminators and ordered-bundle predicates when a
    /// fragment-local value is aliased away.
    pub fn optimize(&mut self, config: OptimizeConfig) -> Result<OptimizeStats, ValidationError> {
        self.validate()?;
        self.transactional_transform(|candidate| candidate.optimize_prevalidated(config))
    }

    fn transactional_transform<T>(
        &mut self,
        transform: impl FnOnce(&mut Self) -> Result<T, ValidationError>,
    ) -> Result<T, ValidationError> {
        let mut candidate = self.clone();
        let result = transform(&mut candidate)?;
        candidate.validate()?;
        *self = candidate;
        Ok(result)
    }

    /// Normalize a fragment the caller has already validated, in place and
    /// without validating the result.
    ///
    /// [`Self::optimize`] runs this on a detached candidate it validates
    /// before publishing; a containing function runs it on fragments of a
    /// function candidate its own transaction validates before publishing.
    pub(crate) fn optimize_prevalidated(
        &mut self,
        config: OptimizeConfig,
    ) -> Result<OptimizeStats, ValidationError> {
        if self.incompleteness.state().blocks_destructive_transforms() {
            return Err(ValidationError::IncompleteFragment(
                self.incompleteness.state(),
            ));
        }
        if self.observations.has_bindings() {
            return Err(ValidationError::ObservationBoundFragment);
        }
        // `event_origins` is read directly: entry validation already proved
        // every live event has one, so the linear existence scan performed by
        // `event_origin` would only re-derive what we are iterating.
        let before_events: Vec<_> = self
            .nodes_with_ids()
            .map(|(event, node)| {
                (
                    event,
                    self.event_origins
                        .get(&event)
                        .copied()
                        .expect("validated event has an origin"),
                    node.outputs(),
                    EventShape::of(crate::ir::EventOperation::Node(node)),
                )
            })
            .chain(std::iter::once((
                EventId::TERMINAL,
                self.event_origins
                    .get(&EventId::TERMINAL)
                    .copied()
                    .expect("validated terminal has an origin"),
                Default::default(),
                EventShape::of(crate::ir::EventOperation::Terminal(&self.control)),
            )))
            .collect();
        let mut stats = OptimizeStats::default();
        let mut aliases: HashMap<ValueId, ValueId> = HashMap::new();
        let mut constants: HashMap<ValueId, ExactBitVec> = HashMap::new();
        let mut expressions: HashMap<ExprKey, ValueId> = HashMap::new();
        let mut value_events: HashMap<ValueId, EventId> = HashMap::new();
        let mut out = Vec::with_capacity(self.nodes.len());

        for (node_id, mut node) in self.node_ids.drain(..).zip(self.nodes.drain(..)) {
            node.rewrite_inputs(|v| resolve_alias(v, &aliases));
            if config.canonicalize_expressions && canonicalize_node(&mut node) {
                stats.expressions_canonicalized += 1;
                transform_origin(
                    &mut self.origin_graph,
                    &mut self.event_origins,
                    node_id,
                    "canonicalize-expression",
                );
            }

            if config.simplify_false_predicates {
                match &node {
                    Node::TrapIf { cond, .. } if constant_is_zero(&constants, *cond) => {
                        stats.false_effects_eliminated += 1;
                        continue;
                    }
                    // A proven-true requirement constrains nothing; a false or
                    // unknown one stays to stop execution with its reason.
                    Node::Require { pred, .. } if constant_is_one(&constants, *pred) => {
                        stats.false_effects_eliminated += 1;
                        continue;
                    }
                    Node::StoreCond { cond, request, .. }
                    | Node::ProbeWrite {
                        cond: Some(cond),
                        request,
                        ..
                    } if constant_is_zero(&constants, *cond)
                        && false_guard_suppresses_event(request) =>
                    {
                        stats.false_effects_eliminated += 1;
                        continue;
                    }
                    Node::LoadCond {
                        dst, cond, request, ..
                    } if constant_is_zero(&constants, *cond) => {
                        if let Some(replacement) = folded_false_load(*dst, request) {
                            if let Some(value) = node_constant(&replacement, &self.value_bits) {
                                constants.insert(*dst, value);
                            }
                            out.push((node_id, replacement));
                            transform_origin(
                                &mut self.origin_graph,
                                &mut self.event_origins,
                                node_id,
                                "fold-false-load",
                            );
                            value_events.insert(*dst, node_id);
                            stats.constants_folded += 1;
                            continue;
                        }
                    }
                    _ => {}
                }
            }

            // Set when the identity merge below was refused to protect a
            // PC-derived site. The refusal has to be terminal for the value,
            // not just for the merge: constant folding would re-materialize
            // the representative's absolute address as a plain `Node::Const`
            // under this node's own site, which carries no
            // `pc_derived_constant` and therefore encodes the raw address.
            let mut identity_refused_for_provenance = false;
            let replacement = if config.simplify_identities {
                identity_replacement(&node, &constants, &self.value_bits)
            } else {
                None
            };
            if let Some((dst, source)) = replacement {
                let source = resolve_alias(source, &aliases);
                if merge_preserves_semantic_site(
                    &self.origin_graph,
                    &self.event_origins,
                    &value_events,
                    source,
                    node_id,
                )? {
                    aliases.insert(dst, source);
                    if let Some(value) = constants.get(&source).copied() {
                        constants.insert(dst, value);
                    }
                    merge_representative_origin(
                        &mut self.origin_graph,
                        &mut self.event_origins,
                        &value_events,
                        source,
                        node_id,
                        "eliminate-identity",
                    );
                    stats.aliases_eliminated += 1;
                    continue;
                }
                identity_refused_for_provenance = true;
            }

            if config.fold_constants
                && !identity_refused_for_provenance
                && let Some((dst, value)) = fold_node(&node, &constants)
                && fold_preserves_semantic_site(
                    &self.origin_graph,
                    &self.event_origins,
                    &value_events,
                    &node,
                )?
            {
                constants.insert(dst, value);
                node = constant_node(dst, value);
                transform_origin(
                    &mut self.origin_graph,
                    &mut self.event_origins,
                    node_id,
                    "constant-fold",
                );
                stats.constants_folded += 1;
            }

            if let Some(value) = node_constant(&node, &self.value_bits) {
                let dst = node.outputs()[0];
                constants.insert(dst, value);
            }

            if config.eliminate_common_subexpressions
                && let Some((dst, key)) = expression_key(&node, &self.value_bits, |value| value)
            {
                if let Some(&source) = expressions.get(&key) {
                    // A refused merge leaves the first occurrence as the
                    // representative; this node simply keeps its own
                    // definition and its own authored site.
                    if merge_preserves_semantic_site(
                        &self.origin_graph,
                        &self.event_origins,
                        &value_events,
                        source,
                        node_id,
                    )? {
                        aliases.insert(dst, source);
                        if let Some(value) = constants.get(&source).copied() {
                            constants.insert(dst, value);
                        }
                        merge_representative_origin(
                            &mut self.origin_graph,
                            &mut self.event_origins,
                            &value_events,
                            source,
                            node_id,
                            "eliminate-common-subexpression",
                        );
                        stats.common_subexpressions_eliminated += 1;
                        continue;
                    }
                } else {
                    expressions.insert(key, dst);
                }
            }
            for output in node.outputs() {
                value_events.insert(output, node_id);
            }
            out.push((node_id, node));
        }

        (self.node_ids, self.nodes) = out.into_iter().unzip();
        rewrite_control(&mut self.control, &self.value_bits, |v| {
            resolve_alias(v, &aliases)
        })?;
        for root in &mut self.external_roots {
            *root = resolve_alias(*root, &aliases);
        }
        if !aliases.is_empty() {
            transform_origin(
                &mut self.origin_graph,
                &mut self.event_origins,
                EventId::TERMINAL,
                "rewrite-control-aliases",
            );
        }

        if config.eliminate_dead_pure {
            let mut live: HashSet<ValueId> = self
                .control_inputs()
                .ok_or(ValidationError::UnsupportedControlEffect)?
                .into_iter()
                .collect();
            live.extend(self.external_roots.iter().copied());
            let mut kept = Vec::with_capacity(self.nodes.len());
            for (node_id, node) in self.node_ids.drain(..).zip(self.nodes.drain(..)).rev() {
                let outputs = node.outputs();
                let needed = !node.is_removable_pure() || outputs.iter().any(|v| live.contains(v));
                if needed {
                    for output in outputs {
                        live.remove(&output);
                    }
                    live.extend(node.inputs());
                    kept.push((node_id, node));
                } else {
                    stats.dead_nodes_eliminated += 1;
                }
            }
            kept.reverse();
            (self.node_ids, self.nodes) = kept.into_iter().unzip();
        }

        // Index the post-transform fragment once. Every survivorship question
        // below is an existence test, so answering each one with a fresh
        // linear scan made the epilogue quadratic in the node count.
        //
        // `value_events` is deliberately *not* reused as the producer index:
        // it is populated before dead-code elimination runs and still names
        // producers that elimination has since retired.
        let mut live_events: HashMap<EventId, EventShape> = self
            .nodes_with_ids()
            .map(|(event, node)| (event, EventShape::of(crate::ir::EventOperation::Node(node))))
            .collect();
        // The terminal is never a node id, yet it is an event that always
        // survives; omitting it would report the terminator as deleted.
        live_events.insert(
            EventId::TERMINAL,
            EventShape::of(crate::ir::EventOperation::Terminal(&self.control)),
        );
        let mut producers: HashMap<ValueId, EventId> = HashMap::new();
        for (event, node) in self.nodes_with_ids() {
            for output in node.outputs() {
                producers.insert(output, event);
            }
        }

        for (old_event, old_origin, outputs, old_shape) in before_events {
            let new_event = match live_events.get(&old_event) {
                // A retained identity whose operation class changed — a false
                // predicated load folded to a constant, say — is not the same
                // event to a consumer re-anchoring fault or unwind sites.
                Some(shape) => (*shape == old_shape).then_some(old_event),
                None => outputs
                    .iter()
                    .find_map(|value| producers.get(&resolve_alias(*value, &aliases)).copied()),
            };
            let new_origin = new_event.and_then(|event| self.event_origins.get(&event).copied());
            stats.mappings.events.push(crate::ir::FragmentEventMapping {
                old: old_event,
                new: new_event,
            });
            stats
                .mappings
                .origins
                .push(crate::ir::FragmentOriginMapping {
                    old_event,
                    old_origin,
                    new_event,
                    new_origin,
                });
            for old in outputs {
                let resolved = resolve_alias(old, &aliases);
                let new = producers.contains_key(&resolved).then_some(resolved);
                stats
                    .mappings
                    .values
                    .push(crate::ir::FragmentValueMapping { old, new });
            }
        }
        Ok(stats)
    }
}

/// Operation class recorded before a transform so the mapping epilogue can
/// tell "this identity survived" from "this identity survived as a different
/// kind of operation". Stable event ids are reused across rewrites, so class
/// alone is what distinguishes a faulting event from the pure node that
/// replaced it under the same id.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct EventShape {
    class: crate::ir::EventClass,
    may_fault: bool,
}

impl EventShape {
    fn of(operation: crate::ir::EventOperation<'_>) -> Self {
        Self {
            class: match operation {
                crate::ir::EventOperation::Node(_) => crate::ir::EventClass::Node,
                crate::ir::EventOperation::Terminal(_) => crate::ir::EventClass::Terminal,
            },
            may_fault: operation.may_fault(),
        }
    }
}

/// Whether folding `removed_event` into `representative`'s definition would
/// dilute an authored semantic site that provenance consumers still need.
///
/// [`crate::ir::OriginGraph::semantic_site`] deliberately resolves a merge of
/// distinct sites — or of a known site with unknown ancestry — to `None`, so
/// merging a relocatable PC-derived constant with an unrelated site would
/// silently un-redact its absolute address in Definition fingerprints. Where
/// that is at stake the alias is refused instead; identical sites merge back
/// to themselves and stay eligible.
fn merge_preserves_semantic_site(
    graph: &crate::ir::OriginGraph,
    origins: &BTreeMap<EventId, crate::ir::OriginId>,
    value_events: &HashMap<ValueId, EventId>,
    representative: ValueId,
    removed_event: EventId,
) -> Result<bool, ValidationError> {
    let Some(&representative_event) = value_events.get(&representative) else {
        // Without a representative event there is no merge to perform.
        return Ok(true);
    };
    let site =
        |event: EventId| -> Result<Option<&architectura_core::SemanticSite>, ValidationError> {
            let origin = origins
                .get(&event)
                .copied()
                .ok_or(ValidationError::MissingEventOrigin(event))?;
            graph
                .semantic_site(origin)
                .map_err(|error| ValidationError::InvalidOriginGraph(Box::new(error)))
        };
    let representative_site = site(representative_event)?;
    let removed_site = site(removed_event)?;
    if representative_site == removed_site {
        return Ok(true);
    }
    Ok(!representative_site
        .into_iter()
        .chain(removed_site)
        .any(|site| site.pc_derived_constant().is_some()))
}

/// Report whether folding `node` into a constant would launder a relocatable
/// PC-derived address into a plain literal.
///
/// Constant folding rewrites the node into a [`Node::Const`] holding the
/// computed value under the node's *own* authored site. When an operand is a
/// relocatable PC-derived constant that value embeds the instruction's absolute
/// address, and the folded node's site carries no `pc_derived_constant` to
/// redact it, so Definition fingerprints would diverge between load addresses —
/// the same harm [`merge_preserves_semantic_site`] prevents on the alias paths.
///
/// The fold is refused rather than given synthesized provenance: a site
/// carrying `pc_derived_constant` must hold exactly `base_value + displacement`
/// (see [`Fragment::validate_pc_derived_constant`]), which a computed result
/// does not, and authoring provenance the front end never declared contradicts
/// the origin contract. Refusing also stops the taint spreading, because the
/// unfolded value never enters `constants`.
fn fold_preserves_semantic_site(
    graph: &crate::ir::OriginGraph,
    origins: &BTreeMap<EventId, crate::ir::OriginId>,
    value_events: &HashMap<ValueId, EventId>,
    node: &Node,
) -> Result<bool, ValidationError> {
    for input in node.inputs() {
        let Some(&event) = value_events.get(&input) else {
            // A value with no producer in this fragment carries no site of its
            // own, so folding it cannot dilute one.
            continue;
        };
        let origin = origins
            .get(&event)
            .copied()
            .ok_or(ValidationError::MissingEventOrigin(event))?;
        let site = graph
            .semantic_site(origin)
            .map_err(|error| ValidationError::InvalidOriginGraph(Box::new(error)))?;
        if site.is_some_and(|site| site.pc_derived_constant().is_some()) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn transform_origin(
    graph: &mut crate::ir::OriginGraph,
    origins: &mut std::collections::BTreeMap<EventId, crate::ir::OriginId>,
    event: EventId,
    name: &'static str,
) {
    let parent = origins[&event];
    let transformed = graph
        .intern_transform(name, [parent])
        .expect("fragment event origins are graph-local and valid");
    origins.insert(event, transformed);
}

fn merge_representative_origin(
    graph: &mut crate::ir::OriginGraph,
    origins: &mut std::collections::BTreeMap<EventId, crate::ir::OriginId>,
    value_events: &HashMap<ValueId, EventId>,
    representative: ValueId,
    removed_event: EventId,
    transform: &'static str,
) {
    let Some(&representative_event) = value_events.get(&representative) else {
        return;
    };
    let merged = graph
        .intern_merge([origins[&representative_event], origins[&removed_event]])
        .expect("fragment event origins are graph-local and valid");
    let transformed = graph
        .intern_transform(transform, [merged])
        .expect("merged origin is valid");
    origins.insert(representative_event, transformed);
}

fn false_guard_suppresses_event(request: &MemoryAccessRequest) -> bool {
    matches!(
        &request.guard,
        GuardPolicy::Conditional {
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            ..
        }
    )
}

fn folded_false_load(dst: ValueId, request: &MemoryAccessRequest) -> Option<Node> {
    if !false_guard_suppresses_event(request) {
        return None;
    }
    let limbs = match &request.guard {
        GuardPolicy::Conditional {
            false_load: FalseLoadValue::Zero,
            ..
        } => vec![0; usize::from(request.data_width_bits).div_ceil(64)],
        GuardPolicy::Conditional {
            false_load: FalseLoadValue::AllOnes,
            ..
        } => {
            let mut limbs = vec![u64::MAX; usize::from(request.data_width_bits).div_ceil(64)];
            if !request.data_width_bits.is_multiple_of(64) {
                *limbs.last_mut()? &= (1u64 << (request.data_width_bits % 64)) - 1;
            }
            limbs
        }
        GuardPolicy::Conditional {
            false_load: FalseLoadValue::Constant(pattern),
            ..
        } => pattern.limbs().to_vec(),
        _ => return None,
    };
    if request.data_width_bits <= 64 {
        Some(Node::Const {
            dst,
            value: limbs.first().copied().unwrap_or(0),
        })
    } else {
        Some(Node::WideConst {
            dst,
            limbs,
            bits: request.data_width_bits,
        })
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum ExprKey {
    Const(u64, u16),
    WideConst(Vec<u64>, u16),
    Bin(BinOp, ValueId, ValueId, u16),
    Un(UnOp, ValueId, u16),
    Compare(CmpOp, ValueId, ValueId, u16),
    Convert(ConvertKind, ValueId, u16),
    Select(ValueId, ValueId, ValueId, u16),
    ExtractElement(ValueId, u32, u16),
    InsertElement(ValueId, ValueId, u32, u16),
}

fn canonicalize_node(node: &mut Node) -> bool {
    match node {
        Node::BinOp { op, a, b, .. } if binop_is_commutative(*op) && *b < *a => {
            std::mem::swap(a, b);
            true
        }
        Node::Compare { op, a, b, .. } if matches!(op, CmpOp::Eq | CmpOp::Ne) && *b < *a => {
            std::mem::swap(a, b);
            true
        }
        _ => false,
    }
}

pub(crate) fn expression_key(
    node: &Node,
    widths: &[u16],
    input: impl Fn(ValueId) -> ValueId,
) -> Option<(ValueId, ExprKey)> {
    Some(match node {
        Node::Const { dst, value } => (
            *dst,
            ExprKey::Const(*value, widths.get(dst.0 as usize).copied()?),
        ),
        Node::WideConst { dst, limbs, bits } => (*dst, ExprKey::WideConst(limbs.clone(), *bits)),
        Node::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        } => (*dst, ExprKey::Bin(*op, input(*a), input(*b), *bits)),
        Node::UnOp { dst, op, a, bits } => (*dst, ExprKey::Un(*op, input(*a), *bits)),
        Node::Compare { dst, op, a, b } => (
            *dst,
            ExprKey::Compare(
                *op,
                input(*a),
                input(*b),
                widths.get(a.0 as usize).copied()?,
            ),
        ),
        Node::Convert {
            dst,
            kind,
            a,
            to_bits,
        } => (*dst, ExprKey::Convert(*kind, input(*a), *to_bits)),
        Node::Select {
            dst,
            cond,
            if_true,
            if_false,
        } => (
            *dst,
            ExprKey::Select(
                input(*cond),
                input(*if_true),
                input(*if_false),
                widths.get(dst.0 as usize).copied()?,
            ),
        ),
        Node::ExtractElement {
            dst,
            vector,
            lane,
            element_bits,
        } => (
            *dst,
            ExprKey::ExtractElement(input(*vector), *lane, *element_bits),
        ),
        Node::InsertElement {
            dst,
            vector,
            element,
            lane,
            total_bits,
        } => (
            *dst,
            ExprKey::InsertElement(input(*vector), input(*element), *lane, *total_bits),
        ),
        // Reads, undefined values, floating-point operations, loads, and opaque
        // values intentionally remain distinct even when structurally equal.
        _ => return None,
    })
}

fn resolve_alias(mut value: ValueId, aliases: &HashMap<ValueId, ValueId>) -> ValueId {
    for _ in 0..aliases.len() {
        match aliases.get(&value).copied() {
            Some(next) if next != value => value = next,
            _ => break,
        }
    }
    value
}

fn identity_replacement(
    node: &Node,
    constants: &HashMap<ValueId, ExactBitVec>,
    widths: &[u16],
) -> Option<(ValueId, ValueId)> {
    let zero = |value| constant_is_zero(constants, value);
    let one = |value| constant_is_one(constants, value);
    let all_ones = |value| constant_is_all_ones(constants, value);
    match node {
        Node::BinOp { dst, op, a, b, .. } => match op {
            BinOp::Add | BinOp::Or | BinOp::Xor if zero(*b) => Some((*dst, *a)),
            BinOp::Add | BinOp::Or | BinOp::Xor if zero(*a) => Some((*dst, *b)),
            BinOp::Sub if zero(*b) => Some((*dst, *a)),
            BinOp::Mul if one(*b) => Some((*dst, *a)),
            BinOp::Mul if one(*a) => Some((*dst, *b)),
            BinOp::And if all_ones(*b) => Some((*dst, *a)),
            BinOp::And if all_ones(*a) => Some((*dst, *b)),
            BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror if zero(*b) => {
                Some((*dst, *a))
            }
            _ => None,
        },
        Node::Convert {
            dst, a, to_bits, ..
        } if widths.get(a.0 as usize).copied() == Some(*to_bits) => Some((*dst, *a)),
        Node::Select {
            dst,
            cond,
            if_true: _,
            if_false,
        } if zero(*cond) => Some((*dst, *if_false)),
        Node::Select {
            dst, cond, if_true, ..
        } if constants.contains_key(cond) => Some((*dst, *if_true)),
        _ => None,
    }
}

fn fold_node(
    node: &Node,
    constants: &HashMap<ValueId, ExactBitVec>,
) -> Option<(ValueId, ExactBitVec)> {
    let c = |v: ValueId| constants.get(&v).copied();
    match node {
        Node::BinOp { dst, op, a, b, .. } => match evaluate_binop(*op, c(*a)?, c(*b)?).ok()? {
            ExactEval::Value(value) => Some((*dst, value)),
            _ => None,
        },
        Node::UnOp { dst, op, a, .. } => match evaluate_unop(*op, c(*a)?).ok()? {
            ExactEval::Value(value) => Some((*dst, value)),
            _ => None,
        },
        Node::Compare { dst, op, a, b } => match evaluate_compare(*op, c(*a)?, c(*b)?).ok()? {
            ExactEval::Value(value) => Some((*dst, value)),
            _ => None,
        },
        Node::Convert {
            dst,
            kind,
            a,
            to_bits,
        } => {
            let value = c(*a)?;
            let conversion = match kind {
                ConvertKind::Zext => BitVecConversion::ZeroExtend,
                ConvertKind::Sext => BitVecConversion::SignExtend,
                ConvertKind::Trunc => BitVecConversion::Truncate,
            };
            Some((*dst, value.convert(conversion, *to_bits).ok()?))
        }
        Node::ExtractElement {
            dst,
            vector,
            lane,
            element_bits,
        } => match c(*vector)?.extract_lane(*lane, *element_bits).ok()? {
            ExactEval::Value(value) => Some((*dst, value)),
            _ => None,
        },
        Node::InsertElement {
            dst,
            vector,
            element,
            lane,
            ..
        } => {
            let packed = c(*vector)?;
            let inserted = c(*element)?;
            let offset = lane.checked_mul(u32::from(inserted.bits()))?;
            match packed.insert(u16::try_from(offset).ok()?, inserted).ok()? {
                ExactEval::Value(value) => Some((*dst, value)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn constant_is_zero(constants: &HashMap<ValueId, ExactBitVec>, value: ValueId) -> bool {
    constants.get(&value).is_some_and(|value| value.is_zero())
}

fn constant_is_one(constants: &HashMap<ValueId, ExactBitVec>, value: ValueId) -> bool {
    constants.get(&value).is_some_and(|value| value.is_one())
}

fn constant_is_all_ones(constants: &HashMap<ValueId, ExactBitVec>, value: ValueId) -> bool {
    constants
        .get(&value)
        .is_some_and(|value| value.is_all_ones())
}

fn node_constant(node: &Node, widths: &[u16]) -> Option<ExactBitVec> {
    match node {
        Node::Const { dst, value } => {
            ExactBitVec::from_u64(*widths.get(dst.0 as usize)?, *value).ok()
        }
        Node::WideConst { limbs, bits, .. } => ExactBitVec::new(*bits, limbs).ok(),
        _ => None,
    }
}

fn constant_node(dst: ValueId, value: ExactBitVec) -> Node {
    if value.bits() <= 64 {
        Node::Const {
            dst,
            value: value.as_u64().expect("narrow exact value fits u64"),
        }
    } else {
        Node::WideConst {
            dst,
            limbs: value.into_limbs(),
            bits: value.bits(),
        }
    }
}

fn rewrite_control(
    effect: &mut SemanticControl<ValueId>,
    value_bits: &[u16],
    mut f: impl FnMut(ValueId) -> ValueId,
) -> Result<(), ValidationError> {
    let mapped = effect
        .try_map_values(
            &ResourceLimits::STANDARD,
            |value| Ok::<_, std::convert::Infallible>(f(*value)),
            |value| value_bits.get(value.0 as usize).copied(),
        )
        .map_err(|error| match error {
            ControlMapError::Mapping(never) => match never {},
            ControlMapError::InvalidControl(error) => ValidationError::InvalidControl(error),
        })?;
    mapped
        .validate_constructed_with_widths(&ResourceLimits::STANDARD, |value| {
            value_bits.get(value.0 as usize).copied()
        })
        .map_err(ValidationError::InvalidControl)?;
    *effect = mapped;
    Ok(())
}

#[cfg(all(test, feature = "x86"))]
mod rewrite_api_tests {
    use architectura_core::{
        BinOp, ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceScope, ChoiceTemplate, CmpOp,
        ControlDestination, ControlEffect, ControlGuard, ControlLink, ControlLinkValue,
        ControlTarget, ControlTransfer, CpuMode, DecodeTransitionIntent, FaultKind, FpOp,
        IrEmitter, LinkTiming, ObservableFacets, PcDerivedConstantOrigin, ProgramCounterBase,
        ProgressModel, RegisterDesc, ResourceLimits, SemanticFidelity, SemanticPathElement,
        SemanticProgramIdentity, SemanticProgramRevision, SemanticSite, SemanticSiteRefinement,
        TransactionModel, TrapPayload,
    };

    use crate::ir::{Node, RtlEmitter, ValueId};

    #[test]
    fn value_use_rewrite_is_transactional() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let offset = emitter.imm(8, 64);
        let computed = emitter.binop(BinOp::Add, address, offset, 64);
        emitter.store(computed, offset, crate::ir::test_memory_request(64));
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let result = fragment.rewrite_value_uses(|value| {
            if value == computed {
                ValueId(u32::MAX)
            } else {
                value
            }
        });
        assert!(result.is_err());
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Store { addr, .. } if *addr == computed)));
        fragment.validate().unwrap();
    }

    #[test]
    fn validation_rejects_external_root_without_live_producer() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(7, 8);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.external_roots.push(value);
        fragment.nodes.clear();
        fragment.node_ids.clear();

        assert!(fragment.bits(value).is_some());
        assert_eq!(
            fragment.validate(),
            Err(crate::ir::ValidationError::UseBeforeDefinition(value))
        );
    }

    #[test]
    fn fragment_transform_rejects_invalid_candidate_without_commit() {
        let mut emitter = RtlEmitter::new();
        let _value = emitter.imm(7, 8);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let before_len = fragment.nodes.len();

        let result: Result<(), crate::ir::ValidationError> =
            fragment.transactional_transform(|candidate| {
                // Deliberately break node/event ownership after doing work. The
                // detached candidate must be discarded by the common boundary.
                candidate.nodes.push(Node::Const {
                    dst: ValueId(u32::MAX),
                    value: 0,
                });
                Ok(())
            });

        assert!(result.is_err());
        assert_eq!(fragment.nodes.len(), before_len);
        fragment.validate().unwrap();
    }

    #[test]
    fn validation_rejects_incompatible_dead_instruction_choice_sites() {
        let key = ChoiceKey::new(0x51);
        let first = ChoiceTemplate::new(
            ChoiceKind::Unspecified,
            ChoiceScope::InstructionExecution,
            Some(key),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let incompatible = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::InstructionExecution,
            Some(key),
            ChoiceDomain::Any,
        )
        .resolve(8);

        let mut emitter = RtlEmitter::new();
        let _dead_first = emitter.choice(first);
        let _dead_second = emitter.choice(incompatible);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(
                crate::ir::ValidationError::IncompatibleInstructionExecutionChoice {
                    key: found,
                    ..
                }
            ) if found == key
        ));

        let mut compatible = RtlEmitter::new();
        let _dead_first = compatible.choice(first);
        let _dead_second = compatible.choice(first);
        compatible
            .finish_legacy(ControlEffect::FallThrough)
            .validate()
            .unwrap();
    }

    #[test]
    fn validation_rejects_nodes_after_unconditional_fault() {
        let mut emitter = RtlEmitter::new();
        emitter.fault(FaultKind::software("validation.unconditional"));
        let _unreachable = emitter.imm(1, 1);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeAfterUnconditionalFault { .. })
        ));

        let mut emitter = RtlEmitter::new();
        emitter.fault(FaultKind::software("validation.bundle-member"));
        emitter.commit_effects();
        emitter
            .finish_legacy(ControlEffect::FallThrough)
            .validate()
            .expect("a final compound-member checkpoint is structural, not post-fault state");
    }

    #[test]
    fn validation_requires_progressive_transaction_for_canonical_prefix() {
        let mut emitter = RtlEmitter::new();
        emitter.set_progress_model(ProgressModel::CanonicalPrefix);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            fragment.validate(),
            Err(crate::ir::ValidationError::CanonicalPrefixRequiresProgressiveTransaction)
        );

        let mut emitter = RtlEmitter::new();
        emitter.set_transaction_model(TransactionModel::Progressive);
        emitter.set_progress_model(ProgressModel::CanonicalPrefix);
        emitter
            .finish_legacy(ControlEffect::FallThrough)
            .validate()
            .expect("progressive canonical-prefix metadata is coherent");
    }

    #[test]
    fn validation_type_checks_integer_compare_convert_and_select_nodes() {
        let mut emitter = RtlEmitter::new();
        let left = emitter.imm(1, 8);
        let right = emitter.imm(2, 16);
        let _ = emitter.binop(BinOp::Add, left, right, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeWidthMismatch {
                operation: "BinOp",
                role: "right operand",
                expected: 8,
                actual: 16,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let left = emitter.imm(1, 8);
        let right = emitter.imm(2, 16);
        let _ = emitter.compare(CmpOp::Eq, left, right);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeWidthMismatch {
                operation: "Compare",
                role: "right operand",
                ..
            })
        ));

        // A conversion to the width the value already has is the identity, and
        // the emitter folds it rather than building a degenerate node: `MOVSX
        // r16, r/m16` and `SLDT r/m16` both reach it from correct semantics.
        // The validator's rule is unchanged — such a node is still malformed —
        // but `RtlEmitter` can no longer produce one, so this asserts the fold.
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(1, 8);
        assert_eq!(
            emitter.zext(value, 8),
            value,
            "a same-width conversion is the identity"
        );
        let narrowing = emitter.imm(0, 16);
        let _ = emitter.zext(narrowing, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::InvalidConversionDirection {
                kind: crate::ir::ConvertKind::Zext,
                from: 16,
                to: 8,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let condition = emitter.imm(1, 8);
        let left = emitter.imm(1, 32);
        let right = emitter.imm(2, 64);
        let _ = emitter.select(condition, left, right);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeWidthMismatch {
                operation: "Select",
                role: "condition",
                expected: 1,
                actual: 8,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let condition = emitter.imm(1, 1);
        let left = emitter.imm(1, 32);
        let right = emitter.imm(2, 64);
        let _ = emitter.select(condition, left, right);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeWidthMismatch {
                operation: "Select",
                role: "false arm",
                expected: 32,
                actual: 64,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let left = emitter.imm(1, 8);
        let right = emitter.imm(2, 8);
        let result = emitter.binop(BinOp::Add, left, right, 8);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.value_bits[result.0 as usize] = 16;
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeWidthMismatch {
                operation: "BinOp",
                role: "result",
                expected: 8,
                actual: 16,
                ..
            })
        ));
    }

    #[test]
    fn validation_type_checks_wide_register_fp_and_guarded_fault_nodes() {
        let mut emitter = RtlEmitter::new();
        let left = emitter.temp(40_000);
        let right = emitter.temp(40_000);
        let _ = emitter.binop(BinOp::MulWideU, left, right, 40_000);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::ArithmeticWidthOverflow {
                operation: "wide multiplication",
                bits: 40_000,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(1, 16);
        emitter.write_reg(RegisterDesc::physical(0, 0, 8), value);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeWidthMismatch {
                operation: "WriteReg",
                expected: 8,
                actual: 16,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let _ = emitter.reg(RegisterDesc::physical(0, 0, 8));
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let Node::ReadReg { reg, .. } = &mut fragment.nodes[0] else {
            unreachable!()
        };
        reg.bits = 16;
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeWidthMismatch {
                operation: "ReadReg",
                expected: 16,
                actual: 8,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let left = emitter.temp(32);
        let right = emitter.temp(64);
        let _ = emitter.fp_binop(FpOp::Add, left, right, 32);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeWidthMismatch {
                operation: "FpBinOp",
                role: "right operand",
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let condition = emitter.imm(1, 8);
        emitter.trap_if(condition, FaultKind::software("typed.guard"));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NodeWidthMismatch {
                operation: "TrapIf",
                expected: 1,
                actual: 8,
                ..
            })
        ));
    }

    #[test]
    fn validation_rejects_zero_width_and_noncanonical_constants() {
        let mut emitter = RtlEmitter::new();
        let _ = emitter.temp(0);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::ZeroWidthValue(_))
        ));

        let mut emitter = RtlEmitter::new();
        let _ = emitter.imm(0xff, 8);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let Node::Const { value, .. } = &mut fragment.nodes[0] else {
            unreachable!()
        };
        *value = 0x1ff;
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NonCanonicalConstant { bits: 8, .. })
        ));

        let mut emitter = RtlEmitter::new();
        let _ = emitter.imm_wide(&[0, 1], 65);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let Node::WideConst { limbs, .. } = &mut fragment.nodes[0] else {
            unreachable!()
        };
        limbs[1] = 2;
        assert!(matches!(
            fragment.validate(),
            Err(crate::ir::ValidationError::NonCanonicalWideConstant { bits: 65, .. })
        ));
    }

    #[test]
    fn value_use_rewrite_preserves_complete_call_metadata() {
        let continuation_fidelity = SemanticFidelity::exact(
            ObservableFacets::CONTROL,
            architectura_core::DeterminismClass::Deterministic,
        );
        let mut emitter = RtlEmitter::new();
        let target = emitter.imm(0x2000, 64);
        let continuation = emitter.imm(0x1004, 64);
        let link = emitter.imm(0x1008, 64);
        let new_target = emitter.imm(0x3000, 64);
        let new_continuation = emitter.imm(0x100c, 64);
        let new_link = emitter.imm(0x1010, 64);
        let control = ControlTransfer::call_target(
            ControlTarget::Indirect(target),
            DecodeTransitionIntent::ToMode(CpuMode(7)),
            Some((
                ControlTarget::Indirect(continuation),
                DecodeTransitionIntent::Preserve,
                continuation_fidelity,
            )),
            ControlLink::new(ControlLinkValue::Computed(link), LinkTiming::BeforeTransfer),
            architectura_core::ControlSchedule::InstructionBoundary,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let mut fragment = emitter.finish(control);

        fragment
            .rewrite_value_uses(|value| match value {
                value if value == target => new_target,
                value if value == continuation => new_continuation,
                value if value == link => new_link,
                value => value,
            })
            .unwrap();

        let call = fragment.control.call().unwrap();
        assert_eq!(call.target().id().get(), 0);
        assert!(matches!(
            call.target().destination(),
            ControlDestination::Target(ControlTarget::Indirect(value)) if *value == new_target
        ));
        assert!(matches!(
            call.target().context(),
            architectura_core::SuccessorDecodeContext::Next(DecodeTransitionIntent::ToMode(
                CpuMode(7)
            ))
        ));
        let deferred = call.continuation().unwrap();
        assert_eq!(deferred.id().get(), 1);
        assert_eq!(deferred.fidelity(), continuation_fidelity);
        assert!(matches!(
            deferred.target(),
            ControlTarget::Indirect(value) if *value == new_continuation
        ));
        assert!(matches!(
            call.link().return_address(),
            ControlLinkValue::Computed(value) if *value == new_link
        ));
        assert_eq!(call.link().timing(), LinkTiming::BeforeTransfer);
    }

    #[test]
    fn control_rewrite_rejects_width_changes_transactionally() {
        let mut emitter = RtlEmitter::new();
        let condition = emitter.imm(1, 1);
        let wrong_width = emitter.imm(1, 64);
        let control = ControlTransfer::conditional_trap(
            condition,
            architectura_core::ControlTrap::new(FaultKind::software("rewrite"), TrapPayload::None),
            ControlTarget::NextInstruction,
            DecodeTransitionIntent::Preserve,
            SemanticFidelity::UNKNOWN,
        )
        .unwrap();
        let mut fragment = emitter.finish(control);

        assert!(matches!(
            fragment.rewrite_value_uses(|value| {
                if value == condition {
                    wrong_width
                } else {
                    value
                }
            }),
            Err(crate::ir::ValidationError::InvalidControl(
                architectura_core::ControlValidationError::PredicateWidth { actual: 64 }
            ))
        ));
        assert!(matches!(
            fragment.control.edges().unwrap().successors()[0].guard(),
            ControlGuard::When(value) if *value == condition
        ));
        fragment.validate().unwrap();
    }

    fn optimize_test_site(op: u32) -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "ir.optimize-provenance-test",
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

    fn relocatable_site(op: u32, base_value: u64, displacement: i64) -> SemanticSite {
        optimize_test_site(op)
            .try_refine(
                SemanticSiteRefinement::new().with_pc_derived_constant(
                    PcDerivedConstantOrigin::relocatable(
                        ProgramCounterBase::InstructionAddress,
                        base_value,
                        displacement,
                    ),
                ),
                &ResourceLimits::STANDARD,
            )
            .unwrap()
    }

    fn resolved_semantic_site(
        fragment: &crate::ir::Fragment,
        value: ValueId,
    ) -> Option<SemanticSite> {
        let event = fragment
            .nodes_with_ids()
            .find_map(|(event, node)| node.outputs().contains(&value).then_some(event))
            .expect("value still has a producing event");
        let origin = fragment
            .event_origin(event)
            .expect("live event has an origin");
        fragment
            .origin_graph()
            .semantic_site(origin)
            .unwrap()
            .cloned()
    }

    /// Builds `base = imm(addr)` under a relocatable PC-derived site, an
    /// ordinary `zero`, and `sum = base + zero`, with both `base` and `sum`
    /// exported.
    fn pc_derived_identity_fragment(addr: u64) -> crate::ir::Fragment {
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_site(Some(relocatable_site(0, addr, 0).as_ref()));
        let base = emitter.imm(addr, 64);
        emitter.set_semantic_site(Some(optimize_test_site(1).as_ref()));
        let zero = emitter.imm(0, 64);
        let sum = emitter.binop(BinOp::Add, base, zero, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.external_roots.push(base);
        fragment.external_roots.push(sum);
        fragment.validate().unwrap();
        fragment
    }

    #[test]
    fn identity_alias_is_refused_when_it_would_dilute_a_pc_derived_site() {
        let mut fragment = pc_derived_identity_fragment(0x1000);
        let base = fragment.external_roots[0];

        let stats = fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(stats.aliases_eliminated, 0);
        assert_eq!(stats.common_subexpressions_eliminated, 0);
        // Refusing the merge is only half the job: folding the identity would
        // have re-materialized the same absolute address as a plain constant
        // under a site that carries no `pc_derived_constant`.
        assert_eq!(stats.constants_folded, 0);
        assert!(
            resolved_semantic_site(&fragment, base)
                .and_then(|site| site.pc_derived_constant())
                .is_some(),
            "the relocatable constant keeps its authored site"
        );
    }

    #[test]
    fn optimizing_a_pc_derived_identity_keeps_the_definition_address_independent() {
        let limits = crate::ir::FingerprintLimits::STANDARD;
        let mut first = pc_derived_identity_fragment(0x1000);
        let mut relocated = pc_derived_identity_fragment(0x8000);
        assert_eq!(
            first.canonical_definition_encoding(limits).unwrap(),
            relocated.canonical_definition_encoding(limits).unwrap()
        );

        first
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        relocated
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(
            first.canonical_definition_encoding(limits).unwrap(),
            relocated.canonical_definition_encoding(limits).unwrap(),
            "optimization must not un-redact a relocatable PC constant"
        );
    }

    /// `base + 1` attempts no identity and no merge, so only the fold-time
    /// guard stands between it and an absolute address in a plain literal.
    fn pc_derived_displacement_fragment(addr: u64) -> crate::ir::Fragment {
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_site(Some(relocatable_site(0, addr, 0).as_ref()));
        let base = emitter.imm(addr, 64);
        emitter.set_semantic_site(Some(optimize_test_site(1).as_ref()));
        let one = emitter.imm(1, 64);
        let sum = emitter.binop(BinOp::Add, base, one, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.external_roots.push(base);
        fragment.external_roots.push(sum);
        fragment.validate().unwrap();
        fragment
    }

    #[test]
    fn constant_folding_is_refused_when_an_operand_is_a_relocatable_pc_constant() {
        let mut fragment = pc_derived_displacement_fragment(0x1000);
        let base = fragment.external_roots[0];

        let stats = fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(
            stats.constants_folded, 0,
            "folding `base + 1` would embed the absolute address in a literal"
        );
        assert!(
            resolved_semantic_site(&fragment, base)
                .and_then(|site| site.pc_derived_constant())
                .is_some(),
            "the relocatable constant keeps its authored site"
        );
    }

    #[test]
    fn optimizing_a_pc_derived_displacement_keeps_the_definition_address_independent() {
        let limits = crate::ir::FingerprintLimits::STANDARD;
        let mut first = pc_derived_displacement_fragment(0x1000);
        let mut relocated = pc_derived_displacement_fragment(0x8000);
        assert_eq!(
            first.canonical_definition_encoding(limits).unwrap(),
            relocated.canonical_definition_encoding(limits).unwrap()
        );

        first
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        relocated
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(
            first.canonical_definition_encoding(limits).unwrap(),
            relocated.canonical_definition_encoding(limits).unwrap(),
            "constant folding must not un-redact a relocatable PC constant"
        );
    }

    #[test]
    fn common_subexpression_is_refused_when_it_would_dilute_a_pc_derived_site() {
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_site(Some(relocatable_site(0, 0x1000, 0).as_ref()));
        let base = emitter.imm(0x1000, 64);
        emitter.set_semantic_site(Some(optimize_test_site(1).as_ref()));
        let literal = emitter.imm(0x1000, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.external_roots.push(base);
        fragment.external_roots.push(literal);
        fragment.validate().unwrap();

        let stats = fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(stats.common_subexpressions_eliminated, 0);
        assert!(resolved_semantic_site(&fragment, base)
            .and_then(|site| site.pc_derived_constant())
            .is_some());
        assert!(resolved_semantic_site(&fragment, literal)
            .and_then(|site| site.pc_derived_constant())
            .is_none());
    }

    #[test]
    fn folded_false_load_reports_no_surviving_event_for_its_identity() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let never = emitter.imm(0, 1);
        let loaded = emitter.load_cond(
            address,
            never,
            crate::ir::test_memory_request(32).conventional_guarded_load(),
        );
        emitter.write_reg(RegisterDesc::physical(0, 0, 32), loaded);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let load_event = fragment
            .nodes_with_ids()
            .find_map(|(event, node)| matches!(node, Node::LoadCond { .. }).then_some(event))
            .expect("fixture emits one guarded load");
        assert!(fragment
            .event(load_event)
            .expect("guarded load resolves")
            .operation
            .may_fault());

        let stats = fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(stats.constants_folded, 1);
        // The identity survives, but as a pure constant: fault re-anchoring
        // must not follow the mapping to a node that can no longer fault.
        assert!(matches!(
            fragment.event(load_event).map(|event| event.operation),
            Some(crate::ir::EventOperation::Node(Node::Const { .. }))
        ));
        let event_mapping = stats
            .mappings
            .events
            .iter()
            .find(|mapping| mapping.old == load_event)
            .expect("every pre-transform event is mapped");
        assert_eq!(event_mapping.new, None);
        let origin_mapping = stats
            .mappings
            .origins
            .iter()
            .find(|mapping| mapping.old_event == load_event)
            .expect("every pre-transform event has an origin mapping");
        assert_eq!(origin_mapping.new_event, None);
        assert_eq!(origin_mapping.new_origin, None);
    }

    #[test]
    fn mapping_epilogue_reports_folded_aliased_and_dead_events_exactly() {
        let mut emitter = RtlEmitter::new();
        let four = emitter.imm(4, 32);
        let five = emitter.imm(5, 32);
        let folded = emitter.binop(BinOp::Add, four, five, 32);
        let zero = emitter.imm(0, 32);
        let aliased = emitter.binop(BinOp::Add, folded, zero, 32);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.external_roots.push(aliased);
        fragment.validate().unwrap();
        let events: Vec<_> = fragment.nodes_with_ids().map(|(event, _)| event).collect();
        let [four_event, five_event, folded_event, zero_event, aliased_event] = events[..] else {
            panic!("fixture emits five nodes")
        };

        let stats = fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(stats.constants_folded, 1);
        assert_eq!(stats.aliases_eliminated, 1);
        assert_eq!(stats.dead_nodes_eliminated, 3);

        let events: Vec<_> = stats
            .mappings
            .events
            .iter()
            .map(|mapping| (mapping.old, mapping.new))
            .collect();
        assert_eq!(
            events,
            vec![
                (four_event, None),
                (five_event, None),
                (folded_event, Some(folded_event)),
                (zero_event, None),
                (aliased_event, Some(folded_event)),
                // The terminal is never a node id; dropping it from the live
                // set would read downstream as "the terminator was deleted".
                (
                    crate::ir::EventId::TERMINAL,
                    Some(crate::ir::EventId::TERMINAL)
                ),
            ]
        );

        let values: Vec<_> = stats
            .mappings
            .values
            .iter()
            .map(|mapping| (mapping.old, mapping.new))
            .collect();
        assert_eq!(
            values,
            vec![
                // `value_events` still holds these three, but dead-code
                // elimination retired their producers.
                (four, None),
                (five, None),
                (folded, Some(folded)),
                (zero, None),
                (aliased, Some(folded)),
            ]
        );

        let origins: Vec<_> = stats
            .mappings
            .origins
            .iter()
            .map(|mapping| (mapping.old_event, mapping.new_event, mapping.new_origin))
            .collect();
        let expected: Vec<_> = events
            .iter()
            .map(|(old, new)| {
                (
                    *old,
                    *new,
                    new.and_then(|event| fragment.event_origin(event)),
                )
            })
            .collect();
        assert_eq!(origins, expected);
        assert!(origins
            .iter()
            .all(|(_, new_event, new_origin)| new_event.is_some() == new_origin.is_some()));
    }

    fn probe_count(fragment: &crate::ir::Fragment) -> usize {
        fragment
            .nodes
            .iter()
            .filter(|node| matches!(node, Node::ProbeWrite { .. }))
            .count()
    }

    fn guarded_probe_request(
        false_effect: architectura_core::FalseGuardEffect,
        false_load: architectura_core::FalseLoadValue,
    ) -> architectura_core::MemoryAccessRequest {
        architectura_core::MemoryAccessRequest {
            guard: architectura_core::GuardPolicy::Conditional {
                evaluation: architectura_core::GuardEvaluation::LAZY,
                false_effect,
                false_load,
            },
            ..crate::ir::test_memory_request(32)
        }
    }

    #[test]
    fn probe_write_validation_accepts_well_formed_and_rejects_malformed_probes() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let cond = emitter.imm(1, 1);
        emitter.probe_write(address, None, crate::ir::test_memory_request(32));
        emitter.probe_write(
            address,
            Some(cond),
            crate::ir::test_memory_request(32).conventional_guarded_store(),
        );
        emitter
            .finish_legacy(ControlEffect::FallThrough)
            .validate()
            .expect("well-formed probes validate");

        let mut emitter = RtlEmitter::new();
        let narrow = emitter.imm(0x1000, 32);
        emitter.probe_write(narrow, None, crate::ir::test_memory_request(32));
        assert!(matches!(
            emitter.finish_legacy(ControlEffect::FallThrough).validate(),
            Err(crate::ir::ValidationError::MemoryAddressWidthMismatch {
                expected: 64,
                actual: 32,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let wide = emitter.imm(1, 8);
        emitter.probe_write(
            address,
            Some(wide),
            crate::ir::test_memory_request(32).conventional_guarded_store(),
        );
        assert!(matches!(
            emitter.finish_legacy(ControlEffect::FallThrough).validate(),
            Err(crate::ir::ValidationError::MemoryPredicateWidthMismatch { actual: 8, .. })
        ));

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let cond = emitter.imm(1, 1);
        emitter.probe_write(address, Some(cond), crate::ir::test_memory_request(32));
        assert!(matches!(
            emitter.finish_legacy(ControlEffect::FallThrough).validate(),
            Err(crate::ir::ValidationError::MemoryGuardPolicyMismatch {
                expected_conditional: true,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        emitter.probe_write(
            address,
            None,
            crate::ir::test_memory_request(32).conventional_guarded_store(),
        );
        assert!(matches!(
            emitter.finish_legacy(ControlEffect::FallThrough).validate(),
            Err(crate::ir::ValidationError::MemoryGuardPolicyMismatch {
                expected_conditional: false,
                ..
            })
        ));

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let cond = emitter.imm(1, 1);
        emitter.probe_write(
            address,
            Some(cond),
            guarded_probe_request(
                architectura_core::FalseGuardEffect::SuppressAccessAndFaults,
                architectura_core::FalseLoadValue::Zero,
            ),
        );
        assert!(matches!(
            emitter.finish_legacy(ControlEffect::FallThrough).validate(),
            Err(crate::ir::ValidationError::MemoryFalseLoadPolicyMismatch { load: false, .. })
        ));
    }

    #[test]
    fn optimizer_keeps_probes_unless_a_false_guard_suppresses_them() {
        // An unconditional probe defines nothing, yet it is a fault-bearing
        // effect and must survive dead-code elimination.
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        emitter.probe_write(address, None, crate::ir::test_memory_request(32));
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(probe_count(&fragment), 1);
        fragment.validate().unwrap();

        // An unknown guard keeps the probe.
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let cond = emitter.reg(RegisterDesc::physical(0, 0, 1));
        emitter.probe_write(
            address,
            Some(cond),
            crate::ir::test_memory_request(32).conventional_guarded_store(),
        );
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let stats = fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(probe_count(&fragment), 1);
        assert_eq!(stats.false_effects_eliminated, 0);

        // A constant-false guard that suppresses access and faults drops it.
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let never = emitter.imm(0, 1);
        emitter.probe_write(
            address,
            Some(never),
            crate::ir::test_memory_request(32).conventional_guarded_store(),
        );
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let stats = fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(probe_count(&fragment), 0);
        assert_eq!(stats.false_effects_eliminated, 1);
        fragment.validate().unwrap();

        // A constant-false guard that may still observe the address or fault
        // keeps the probe.
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let never = emitter.imm(0, 1);
        emitter.probe_write(
            address,
            Some(never),
            guarded_probe_request(
                architectura_core::FalseGuardEffect::SuppressTransferOnly,
                architectura_core::FalseLoadValue::NotApplicable,
            ),
        );
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let stats = fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert_eq!(probe_count(&fragment), 1);
        assert_eq!(stats.false_effects_eliminated, 0);
    }
}
