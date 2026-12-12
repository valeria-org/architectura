//! Typed semantic macro-operations over the shared expression arena.
//!
//! Macro-operations are not opaque intrinsics: each carries a stable contract,
//! typed outputs, exact evaluation where defined, and an optional expansion to
//! primitive [`ExprArena`] nodes. Multi-output operations allocate stable output
//! identities once, so result and flag projections share one invocation.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::simplify::KnownBits;
use architectura_core::{BinOp, CmpOp, ExactBitVec, MAX_EXACT_BITS};
use smallvec::SmallVec;

use crate::symex::{ExprArena, ExprError, ExprFactDb, ExprFactError, ExprFacts, ExprId, ExprView};

/// Semantic-operation ABI understood by serialized caches and adapters.
pub const SEMANTIC_EXPR_ABI: u32 = 1;

/// Stable, revisioned operation identity.
///
/// This identity is suitable for fingerprints and artifacts. It deliberately
/// does not depend on Rust enum discriminants or arena-local numeric handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticOpId {
    pub namespace: &'static str,
    pub name: &'static str,
    pub revision: u32,
}

impl SemanticOpId {
    pub const fn new(namespace: &'static str, name: &'static str, revision: u32) -> Self {
        Self {
            namespace,
            name,
            revision,
        }
    }
}

/// Built-in semantic operation represented above primitive bit-vector nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SemanticOp {
    AddWithCarry,
    SubWithBorrow,
    FunnelShiftLeft,
    FunnelShiftRight,
    MulWideU,
    MulWideS,
}

/// Whether every input tuple has a defined value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SemanticTotality {
    Total,
    Partial,
}

/// How a consumer may lower the semantic operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SemanticLowering {
    PrimitiveExpansion,
    NativeIntrinsic,
    ConsumerDefined,
}

pub type SemanticOutputSpec = SmallVec<[(SemanticOutputRole, u16); 8]>;
pub type SemanticValidator =
    fn(&ExprArena, SemanticOpId, &[ExprId]) -> Result<(u16, SemanticOutputSpec), SemanticExprError>;
pub type SemanticExactEvaluator =
    fn(SemanticOpId, u16, &[ExactBitVec]) -> Result<SmallVec<[ExactBitVec; 8]>, SemanticExprError>;
pub type SemanticKnownBitsTransfer = fn(SemanticOpId, u16, u16, &[KnownBits]) -> Option<KnownBits>;
pub type SemanticPrimitiveExpansion = fn(
    &mut ExprArena,
    SemanticOpId,
    u16,
    &[ExprId],
) -> Result<SmallVec<[ExprId; 8]>, SemanticExprError>;

/// Observable contract of one semantic operation.
#[derive(Clone, Copy, Debug)]
pub struct SemanticOpDescriptor {
    pub id: SemanticOpId,
    pub input_count: u8,
    pub output_count: u8,
    pub output_roles: &'static [SemanticOutputRole],
    pub totality: SemanticTotality,
    pub lowering: SemanticLowering,
    pub validate: SemanticValidator,
    pub exact_evaluator: Option<SemanticExactEvaluator>,
    pub known_bits_transfer: Option<SemanticKnownBitsTransfer>,
    pub primitive_expansion: Option<SemanticPrimitiveExpansion>,
    pub pure: bool,
    pub deterministic: bool,
    pub reads_memory: bool,
    pub writes_memory: bool,
    pub may_fault: bool,
    pub changes_control: bool,
    pub introduces_choice: bool,
    pub occurrence_sensitive: bool,
}

impl PartialEq for SemanticOpDescriptor {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.input_count == other.input_count
            && self.output_count == other.output_count
            && self.output_roles == other.output_roles
            && self.totality == other.totality
            && self.lowering == other.lowering
            && std::ptr::fn_addr_eq(self.validate, other.validate)
            && same_exact_evaluator(self.exact_evaluator, other.exact_evaluator)
            && same_known_bits_transfer(self.known_bits_transfer, other.known_bits_transfer)
            && same_primitive_expansion(self.primitive_expansion, other.primitive_expansion)
            && self.pure == other.pure
            && self.deterministic == other.deterministic
            && self.reads_memory == other.reads_memory
            && self.writes_memory == other.writes_memory
            && self.may_fault == other.may_fault
            && self.changes_control == other.changes_control
            && self.introduces_choice == other.introduces_choice
            && self.occurrence_sensitive == other.occurrence_sensitive
    }
}

impl Eq for SemanticOpDescriptor {}

fn same_exact_evaluator(
    left: Option<SemanticExactEvaluator>,
    right: Option<SemanticExactEvaluator>,
) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => std::ptr::fn_addr_eq(left, right),
        (None, None) => true,
        _ => false,
    }
}

fn same_known_bits_transfer(
    left: Option<SemanticKnownBitsTransfer>,
    right: Option<SemanticKnownBitsTransfer>,
) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => std::ptr::fn_addr_eq(left, right),
        (None, None) => true,
        _ => false,
    }
}

fn same_primitive_expansion(
    left: Option<SemanticPrimitiveExpansion>,
    right: Option<SemanticPrimitiveExpansion>,
) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => std::ptr::fn_addr_eq(left, right),
        (None, None) => true,
        _ => false,
    }
}

impl SemanticOp {
    /// Stable descriptor for this operation.
    pub const fn descriptor(self) -> SemanticOpDescriptor {
        let (namespace, name, inputs, roles, lowering, primitive_expansion): (
            &'static str,
            &'static str,
            u8,
            &'static [SemanticOutputRole],
            SemanticLowering,
            bool,
        ) = match self {
            Self::AddWithCarry => (
                "bitvec",
                "add_with_carry",
                3,
                &ADD_CARRY_ROLES,
                SemanticLowering::PrimitiveExpansion,
                true,
            ),
            Self::SubWithBorrow => (
                "bitvec",
                "sub_with_borrow",
                3,
                &SUB_BORROW_ROLES,
                SemanticLowering::PrimitiveExpansion,
                true,
            ),
            Self::FunnelShiftLeft => (
                "bitvec",
                "funnel_shift_left",
                3,
                &RESULT_ROLES,
                SemanticLowering::ConsumerDefined,
                false,
            ),
            Self::FunnelShiftRight => (
                "bitvec",
                "funnel_shift_right",
                3,
                &RESULT_ROLES,
                SemanticLowering::ConsumerDefined,
                false,
            ),
            Self::MulWideU => (
                "bitvec",
                "mul_wide_u",
                2,
                &WIDE_MUL_ROLES,
                SemanticLowering::PrimitiveExpansion,
                true,
            ),
            Self::MulWideS => (
                "bitvec",
                "mul_wide_s",
                2,
                &WIDE_MUL_ROLES,
                SemanticLowering::PrimitiveExpansion,
                true,
            ),
        };
        SemanticOpDescriptor {
            id: SemanticOpId::new(namespace, name, 1),
            input_count: inputs,
            output_count: roles.len() as u8,
            output_roles: roles,
            totality: SemanticTotality::Total,
            lowering,
            validate: validate_builtin_invocation,
            exact_evaluator: Some(evaluate_builtin_semantic),
            known_bits_transfer: Some(transfer_builtin_known_bits),
            primitive_expansion: if primitive_expansion {
                Some(expand_builtin_semantic)
            } else {
                None
            },
            pure: true,
            deterministic: true,
            reads_memory: false,
            writes_memory: false,
            may_fault: false,
            changes_control: false,
            introduces_choice: false,
            occurrence_sensitive: false,
        }
    }
}

pub(crate) fn builtin_from_id(id: SemanticOpId) -> Option<SemanticOp> {
    [
        SemanticOp::AddWithCarry,
        SemanticOp::SubWithBorrow,
        SemanticOp::FunnelShiftLeft,
        SemanticOp::FunnelShiftRight,
        SemanticOp::MulWideU,
        SemanticOp::MulWideS,
    ]
    .into_iter()
    .find(|op| op.descriptor().id == id)
}

const RESULT_ROLES: [SemanticOutputRole; 1] = [SemanticOutputRole::RESULT];
const ADD_CARRY_ROLES: [SemanticOutputRole; 2] =
    [SemanticOutputRole::RESULT, SemanticOutputRole::CARRY];
const SUB_BORROW_ROLES: [SemanticOutputRole; 2] =
    [SemanticOutputRole::RESULT, SemanticOutputRole::BORROW];
const WIDE_MUL_ROLES: [SemanticOutputRole; 2] = [SemanticOutputRole::LOW, SemanticOutputRole::HIGH];

/// Meaning of one projection from a multi-output semantic invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticOutputRole {
    pub namespace: &'static str,
    pub name: &'static str,
}

impl SemanticOutputRole {
    pub const RESULT: Self = Self::new("bitvec", "result");
    pub const CARRY: Self = Self::new("bitvec", "carry");
    pub const BORROW: Self = Self::new("bitvec", "borrow");
    pub const LOW: Self = Self::new("bitvec", "low");
    pub const HIGH: Self = Self::new("bitvec", "high");

    pub const fn new(namespace: &'static str, name: &'static str) -> Self {
        Self { namespace, name }
    }
}

/// Rejected semantic descriptor registration.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SemanticRegistryError {
    EmptyIdentity,
    InvalidRevision,
    InvalidArity,
    OutputCountMismatch,
    DuplicateOutputRole(SemanticOutputRole),
    DuplicateIdentity(SemanticOpId),
    ImpossibleLowering,
    InconsistentPurity,
    InconsistentTotality,
    InconsistentDeterminism,
}

/// Validated architecture/consumer-supplied semantic descriptor set.
#[derive(Clone, Debug, Default)]
pub struct SemanticRegistry {
    descriptors: HashMap<SemanticOpId, SemanticOpDescriptor>,
    generation: u64,
}

impl SemanticRegistry {
    pub fn with_builtins() -> Self {
        let mut registry = Self::default();
        for op in [
            SemanticOp::AddWithCarry,
            SemanticOp::SubWithBorrow,
            SemanticOp::FunnelShiftLeft,
            SemanticOp::FunnelShiftRight,
            SemanticOp::MulWideU,
            SemanticOp::MulWideS,
        ] {
            registry
                .register(op.descriptor())
                .expect("built-in semantic descriptors are valid and unique");
        }
        registry
    }

    pub fn register(
        &mut self,
        descriptor: SemanticOpDescriptor,
    ) -> Result<(), SemanticRegistryError> {
        validate_descriptor(&descriptor)?;
        if let Some(existing) = self.descriptors.get(&descriptor.id) {
            return if existing == &descriptor {
                Ok(())
            } else {
                Err(SemanticRegistryError::DuplicateIdentity(descriptor.id))
            };
        }
        self.descriptors.insert(descriptor.id, descriptor);
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    pub fn get(&self, id: SemanticOpId) -> Option<&SemanticOpDescriptor> {
        self.descriptors.get(&id)
    }

    pub fn len(&self) -> usize {
        self.descriptors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.descriptors.is_empty()
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

fn validate_descriptor(descriptor: &SemanticOpDescriptor) -> Result<(), SemanticRegistryError> {
    if descriptor.id.namespace.is_empty() || descriptor.id.name.is_empty() {
        return Err(SemanticRegistryError::EmptyIdentity);
    }
    if descriptor.id.revision == 0 {
        return Err(SemanticRegistryError::InvalidRevision);
    }
    if descriptor.input_count == 0 || descriptor.output_count == 0 {
        return Err(SemanticRegistryError::InvalidArity);
    }
    if usize::from(descriptor.output_count) != descriptor.output_roles.len() {
        return Err(SemanticRegistryError::OutputCountMismatch);
    }
    let mut roles = HashSet::new();
    for &role in descriptor.output_roles {
        if !roles.insert(role) {
            return Err(SemanticRegistryError::DuplicateOutputRole(role));
        }
    }
    if descriptor.lowering == SemanticLowering::PrimitiveExpansion
        && descriptor.primitive_expansion.is_none()
    {
        return Err(SemanticRegistryError::ImpossibleLowering);
    }
    if descriptor.pure
        && (descriptor.reads_memory || descriptor.writes_memory || descriptor.changes_control)
    {
        return Err(SemanticRegistryError::InconsistentPurity);
    }
    if descriptor.totality == SemanticTotality::Total
        && (descriptor.may_fault || descriptor.exact_evaluator.is_none())
    {
        return Err(SemanticRegistryError::InconsistentTotality);
    }
    if descriptor.deterministic && descriptor.introduces_choice {
        return Err(SemanticRegistryError::InconsistentDeterminism);
    }
    Ok(())
}

/// Opaque identity of one invocation in a [`SemanticExprArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticInvocationId(u32);

impl SemanticInvocationId {
    /// Arena-local insertion index, intended only for diagnostics.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Caller-stable identity for an occurrence-sensitive semantic operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticOccurrenceId(pub u64);

/// One stable output projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SemanticOutputRef {
    pub invocation: SemanticInvocationId,
    pub index: u8,
    pub role: SemanticOutputRole,
}

/// Read-only invocation record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemanticInvocation {
    pub operation: SemanticOpId,
    pub width: u16,
    pub args: SmallVec<[ExprId; 4]>,
    pub outputs: SmallVec<[ExprId; 8]>,
    pub occurrence: Option<SemanticOccurrenceId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SemanticInvocationKey {
    operation: SemanticOpId,
    width: u16,
    args: SmallVec<[ExprId; 4]>,
    occurrence: Option<SemanticOccurrenceId>,
}

/// Read-only shared expression view including semantic output projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SemanticExprView<'a> {
    Primitive(ExprView<'a>),
    Output(SemanticOutputRef),
}

/// Rejected semantic construction, expansion, or exact evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SemanticExprError {
    Expression(ExprError),
    Facts(ExprFactError),
    UnknownOperation(SemanticOpId),
    InvalidArity {
        op: SemanticOpId,
        expected: usize,
        actual: usize,
    },
    InvalidWidth {
        op: SemanticOpId,
        width: u16,
    },
    WidthMismatch {
        op: SemanticOpId,
        argument: usize,
        expected: u16,
        actual: u16,
    },
    InvalidDescriptorOutput {
        op: SemanticOpId,
        output: usize,
        role: SemanticOutputRole,
        width: u16,
    },
    MissingOccurrence(SemanticOpId),
    InvalidOutput {
        expression: ExprId,
    },
    IdSpaceExhausted,
}

impl fmt::Display for SemanticExprError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Expression(error) => error.fmt(formatter),
            Self::Facts(error) => error.fmt(formatter),
            Self::UnknownOperation(op) => write!(
                formatter,
                "semantic operation {}.{}@{} is not registered",
                op.namespace, op.name, op.revision
            ),
            Self::InvalidArity {
                op,
                expected,
                actual,
            } => write!(
                formatter,
                "{op:?} expects {expected} arguments, got {actual}"
            ),
            Self::InvalidWidth { op, width } => {
                write!(formatter, "{op:?} does not support {width}-bit operands")
            }
            Self::WidthMismatch {
                op,
                argument,
                expected,
                actual,
            } => write!(
                formatter,
                "{op:?} argument {argument} has width {actual}, expected {expected}"
            ),
            Self::InvalidDescriptorOutput {
                op,
                output,
                role,
                width,
            } => write!(
                formatter,
                "{op:?} output {output} ({role:?}) has invalid width {width}"
            ),
            Self::MissingOccurrence(op) => {
                write!(formatter, "{op:?} requires an explicit occurrence identity")
            }
            Self::InvalidOutput { expression } => {
                write!(
                    formatter,
                    "expression {expression:?} is not a semantic output"
                )
            }
            Self::IdSpaceExhausted => formatter.write_str("semantic invocation ID space exhausted"),
        }
    }
}

impl std::error::Error for SemanticExprError {}

impl From<ExprError> for SemanticExprError {
    fn from(error: ExprError) -> Self {
        Self::Expression(error)
    }
}

impl From<ExprFactError> for SemanticExprError {
    fn from(error: ExprFactError) -> Self {
        Self::Facts(error)
    }
}

/// Context-owned primitive and semantic expression storage.
#[derive(Debug)]
pub struct SemanticExprArena {
    expressions: ExprArena,
    registry: SemanticRegistry,
    invocations: Vec<SemanticInvocation>,
    invocation_interner: HashMap<SemanticInvocationKey, SemanticInvocationId>,
    outputs: HashMap<ExprId, SemanticOutputRef>,
    expansion_cache: HashMap<ExprId, ExprId>,
    facts: ExprFactDb,
    /// Advanced on every mutable access to the registry, which may replace it wholesale: what
    /// was derived from the registry (mapped operations, cached facts) is keyed by it.
    registry_epoch: u64,
}

impl Default for SemanticExprArena {
    fn default() -> Self {
        Self::new(ExprArena::DEFAULT_NODE_BUDGET, 100_000)
    }
}

impl SemanticExprArena {
    /// Create a shared arena with explicit expression and fact-query budgets.
    pub fn new(node_budget: usize, fact_query_budget: usize) -> Self {
        Self {
            expressions: ExprArena::new(node_budget),
            registry: SemanticRegistry::with_builtins(),
            invocations: Vec::new(),
            invocation_interner: HashMap::new(),
            outputs: HashMap::new(),
            expansion_cache: HashMap::new(),
            facts: ExprFactDb::new(fact_query_budget),
            registry_epoch: 0,
        }
    }

    pub const fn registry(&self) -> &SemanticRegistry {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut SemanticRegistry {
        self.registry_epoch = self.registry_epoch.wrapping_add(1);
        // A replaced registry can expand an identity differently.
        self.expansion_cache.clear();
        &mut self.registry
    }

    /// Primitive expression arena shared across semantic consumers.
    pub const fn expressions(&self) -> &ExprArena {
        &self.expressions
    }

    /// Append primitive nodes to the shared arena.
    pub fn expressions_mut(&mut self) -> &mut ExprArena {
        &mut self.expressions
    }

    /// Number of semantic invocations.
    pub fn invocation_count(&self) -> usize {
        self.invocations.len()
    }

    /// Retrieve one invocation.
    pub fn invocation(&self, id: SemanticInvocationId) -> Option<&SemanticInvocation> {
        self.invocations.get(id.0 as usize)
    }

    /// Return the semantic projection represented by `id`, if any.
    pub fn semantic_output(&self, id: ExprId) -> Option<SemanticOutputRef> {
        self.outputs.get(&id).copied()
    }

    /// Inspect either a primitive node or a semantic output projection.
    pub fn view(&self, id: ExprId) -> Result<SemanticExprView<'_>, SemanticExprError> {
        if let Some(output) = self.semantic_output(id) {
            Ok(SemanticExprView::Output(output))
        } else {
            Ok(SemanticExprView::Primitive(self.expressions.view(id)?))
        }
    }

    /// Allocate one typed semantic invocation and all stable projections.
    pub fn invoke(
        &mut self,
        op: SemanticOp,
        args: &[ExprId],
    ) -> Result<SmallVec<[ExprId; 8]>, SemanticExprError> {
        self.invoke_registered(op.descriptor().id, args)
    }

    /// Invoke a registered structural operation.
    pub fn invoke_registered(
        &mut self,
        operation: SemanticOpId,
        args: &[ExprId],
    ) -> Result<SmallVec<[ExprId; 8]>, SemanticExprError> {
        self.invoke_with_occurrence(operation, None, args)
    }

    /// Invoke an occurrence-sensitive operation with a caller-stable identity.
    pub fn invoke_occurrence(
        &mut self,
        operation: SemanticOpId,
        occurrence: SemanticOccurrenceId,
        args: &[ExprId],
    ) -> Result<SmallVec<[ExprId; 8]>, SemanticExprError> {
        self.invoke_with_occurrence(operation, Some(occurrence), args)
    }

    fn invoke_with_occurrence(
        &mut self,
        operation: SemanticOpId,
        occurrence: Option<SemanticOccurrenceId>,
        args: &[ExprId],
    ) -> Result<SmallVec<[ExprId; 8]>, SemanticExprError> {
        let descriptor = self
            .registry
            .get(operation)
            .copied()
            .ok_or(SemanticExprError::UnknownOperation(operation))?;
        if args.len() != usize::from(descriptor.input_count) {
            return Err(SemanticExprError::InvalidArity {
                op: operation,
                expected: usize::from(descriptor.input_count),
                actual: args.len(),
            });
        }
        if descriptor.occurrence_sensitive && occurrence.is_none() {
            return Err(SemanticExprError::MissingOccurrence(operation));
        }
        let (width, output_spec) = (descriptor.validate)(&self.expressions, operation, args)?;
        if output_spec.len() != usize::from(descriptor.output_count) {
            return Err(SemanticExprError::InvalidArity {
                op: operation,
                expected: usize::from(descriptor.output_count),
                actual: output_spec.len(),
            });
        }
        for (index, (&(role, bits), expected_role)) in
            output_spec.iter().zip(descriptor.output_roles).enumerate()
        {
            if role != *expected_role || !(1..=MAX_EXACT_BITS).contains(&bits) {
                return Err(SemanticExprError::InvalidDescriptorOutput {
                    op: operation,
                    output: index,
                    role,
                    width: bits,
                });
            }
        }
        let key = SemanticInvocationKey {
            operation,
            width,
            args: SmallVec::from_slice(args),
            occurrence,
        };
        let intern_invocation = descriptor.pure
            && descriptor.deterministic
            && !descriptor.introduces_choice
            && !descriptor.occurrence_sensitive;
        if intern_invocation && let Some(existing) = self.invocation_interner.get(&key).copied() {
            return Ok(self.invocations[existing.0 as usize].outputs.clone());
        }
        let invocation = SemanticInvocationId(
            u32::try_from(self.invocations.len())
                .map_err(|_| SemanticExprError::IdSpaceExhausted)?,
        );
        let contains_choice = args.iter().try_fold(false, |state, &argument| {
            Ok::<_, ExprError>(state || self.expressions.contains_choice(argument)?)
        })?;
        let may_be_invalid = args.iter().try_fold(
            descriptor.totality == SemanticTotality::Partial,
            |state, &argument| {
                Ok::<_, ExprError>(state || self.expressions.may_be_invalid(argument)?)
            },
        )?;
        let mut output_ids = SmallVec::<[ExprId; 8]>::new();
        for &(role, bits) in &output_spec {
            let output_index =
                u16::try_from(output_ids.len()).map_err(|_| SemanticExprError::IdSpaceExhausted)?;
            let expression = self.expressions.semantic_projection(
                bits,
                operation,
                invocation,
                output_index,
                args,
                contains_choice,
                may_be_invalid,
            )?;
            let output = SemanticOutputRef {
                invocation,
                index: u8::try_from(output_index)
                    .map_err(|_| SemanticExprError::IdSpaceExhausted)?,
                role,
            };
            self.outputs.insert(expression, output);
            output_ids.push(expression);
        }
        self.invocations.push(SemanticInvocation {
            operation,
            width,
            args: SmallVec::from_slice(args),
            outputs: output_ids.clone(),
            occurrence,
        });
        if intern_invocation {
            self.invocation_interner.insert(key, invocation);
        }
        Ok(output_ids)
    }

    /// Derive facts after expanding every safely-expandable semantic projection.
    pub fn facts(&mut self, root: ExprId) -> Result<ExprFacts, SemanticExprError> {
        if let Some(value) = self.exact_value(root)? {
            let known = KnownBits::constant(value.bits(), value.limbs())
                .expect("exact semantic values have valid widths");
            return Ok(ExprFacts {
                known,
                unsigned_range: crate::simplify::UnsignedRange::singleton_limbs(
                    value.bits(),
                    value.limbs(),
                ),
                contains_choice: self.contains_choice(root)?,
                may_be_invalid: false,
            });
        }
        let expanded = self.expand_available(root)?;
        // Registered operations the expansion left in place are bitwright extension calls (an
        // arena that never invoked one has none to map).
        if !self.invocations.is_empty() {
            self.expressions.sync_semantics(
                &self.registry,
                self.registry_epoch,
                &self.invocations,
                |i| i.operation,
            );
        }
        let registry = &self.registry;
        Ok(self.facts.facts_with_semantics(
            &self.expressions,
            expanded,
            self.registry_epoch,
            |operation, bits, output, args| {
                registry
                    .get(operation)
                    .and_then(|descriptor| descriptor.known_bits_transfer)
                    .and_then(|transfer| transfer(operation, bits, output, args))
            },
        )?)
    }

    /// Exact value of a primitive or semantic expression when all inputs are known.
    pub fn exact_value(&mut self, root: ExprId) -> Result<Option<ExactBitVec>, SemanticExprError> {
        if let Some(output) = self.semantic_output(root) {
            return self.evaluate_semantic_output(output);
        }
        let expanded = self.expand_available(root)?;
        let bits = self.expressions.bits(expanded)?;
        if bits > MAX_EXACT_BITS {
            return Ok(None);
        }
        Ok(self
            .expressions
            .constant_limbs(expanded)?
            .map(|limbs| ExactBitVec::new(bits, limbs).expect("arena constants are valid")))
    }

    /// Choice dependence after replacing semantic projections by their arguments.
    pub fn contains_choice(&self, root: ExprId) -> Result<bool, SemanticExprError> {
        Ok(self.expressions.contains_choice(root)?)
    }

    /// Whether any dependency can violate a partial-operation precondition.
    pub fn may_be_invalid(&self, root: ExprId) -> Result<bool, SemanticExprError> {
        Ok(self.expressions.may_be_invalid(root)?)
    }

    /// Replace every reachable semantic output that has a safe primitive expansion.
    /// Native-only outputs remain stable leaves.
    pub fn expand_available(&mut self, root: ExprId) -> Result<ExprId, SemanticExprError> {
        self.expressions.bits(root)?;
        let mut replacements = HashMap::new();
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if self.semantic_output(id).is_some() {
                if let Some(expanded) = self.expand_output(id)? {
                    replacements.insert(id, expanded);
                }
                continue;
            }
            match self.expressions.view(id)? {
                ExprView::Constant(_) | ExprView::Symbol(_) | ExprView::Choice(_) => {}
                ExprView::Unary { value, .. }
                | ExprView::Zext { value }
                | ExprView::Sext { value }
                | ExprView::Trunc { value } => stack.push(value),
                ExprView::Binary { a, b, .. } | ExprView::Compare { a, b, .. } => {
                    stack.push(a);
                    stack.push(b);
                }
                ExprView::Select {
                    cond,
                    if_true,
                    if_false,
                } => {
                    stack.push(cond);
                    stack.push(if_true);
                    stack.push(if_false);
                }
                ExprView::SemanticProjection { .. } => {
                    return Err(SemanticExprError::InvalidOutput { expression: id });
                }
            }
        }
        if replacements.is_empty() {
            Ok(root)
        } else {
            Ok(self.expressions.substitute(root, &replacements)?)
        }
    }

    /// Expand one semantic output when the operation has a total primitive form.
    pub fn expand_output(&mut self, output: ExprId) -> Result<Option<ExprId>, SemanticExprError> {
        if let Some(&cached) = self.expansion_cache.get(&output) {
            return Ok(Some(cached));
        }
        let output_ref = self
            .semantic_output(output)
            .ok_or(SemanticExprError::InvalidOutput { expression: output })?;
        let invocation = self
            .invocation(output_ref.invocation)
            .cloned()
            .ok_or(SemanticExprError::InvalidOutput { expression: output })?;
        let mut args = SmallVec::<[ExprId; 4]>::new();
        for argument in invocation.args {
            args.push(self.expand_available(argument)?);
        }
        let descriptor = self
            .registry
            .get(invocation.operation)
            .copied()
            .ok_or(SemanticExprError::UnknownOperation(invocation.operation))?;
        let Some(expand) = descriptor.primitive_expansion else {
            return Ok(None);
        };
        let expanded = expand(
            &mut self.expressions,
            invocation.operation,
            invocation.width,
            &args,
        )?;
        for (&projection, &replacement) in invocation.outputs.iter().zip(&expanded) {
            self.expansion_cache.insert(projection, replacement);
        }
        Ok(self.expansion_cache.get(&output).copied())
    }

    fn evaluate_semantic_output(
        &mut self,
        output: SemanticOutputRef,
    ) -> Result<Option<ExactBitVec>, SemanticExprError> {
        let invocation = self.invocation(output.invocation).cloned().ok_or(
            SemanticExprError::InvalidOutput {
                expression: ExprId(u32::MAX),
            },
        )?;
        let mut exact = SmallVec::<[ExactBitVec; 4]>::new();
        for argument in &invocation.args {
            let Some(value) = self.exact_value(*argument)? else {
                return Ok(None);
            };
            exact.push(value);
        }
        let descriptor = self
            .registry
            .get(invocation.operation)
            .copied()
            .ok_or(SemanticExprError::UnknownOperation(invocation.operation))?;
        let evaluator = descriptor
            .exact_evaluator
            .ok_or(SemanticExprError::UnknownOperation(invocation.operation))?;
        let values = evaluator(invocation.operation, invocation.width, &exact)?;
        Ok(values.get(usize::from(output.index)).copied())
    }
}

fn validate_builtin_invocation(
    arena: &ExprArena,
    operation: SemanticOpId,
    args: &[ExprId],
) -> Result<(u16, SemanticOutputSpec), SemanticExprError> {
    let op = builtin_from_id(operation).ok_or(SemanticExprError::UnknownOperation(operation))?;
    let width = arena.bits(args[0])?;
    if width == 0 || width > MAX_EXACT_BITS {
        return Err(SemanticExprError::InvalidWidth {
            op: operation,
            width,
        });
    }
    match op {
        SemanticOp::AddWithCarry | SemanticOp::SubWithBorrow => {
            expect_width(arena, operation, args, 1, width)?;
            expect_width(arena, operation, args, 2, 1)?;
        }
        SemanticOp::FunnelShiftLeft | SemanticOp::FunnelShiftRight => {
            expect_width(arena, operation, args, 1, width)?;
            expect_width(arena, operation, args, 2, width)?;
        }
        SemanticOp::MulWideU | SemanticOp::MulWideS => {
            expect_width(arena, operation, args, 1, width)?;
            if u32::from(width) * 2 > u32::from(MAX_EXACT_BITS) {
                return Err(SemanticExprError::InvalidWidth {
                    op: operation,
                    width,
                });
            }
        }
    }
    Ok((width, output_spec(op, width)?))
}

fn expect_width(
    arena: &ExprArena,
    op: SemanticOpId,
    args: &[ExprId],
    index: usize,
    expected: u16,
) -> Result<(), SemanticExprError> {
    let actual = arena.bits(args[index])?;
    if actual == expected {
        Ok(())
    } else {
        Err(SemanticExprError::WidthMismatch {
            op,
            argument: index,
            expected,
            actual,
        })
    }
}

fn output_spec(
    op: SemanticOp,
    width: u16,
) -> Result<SmallVec<[(SemanticOutputRole, u16); 8]>, SemanticExprError> {
    let spec: &[(SemanticOutputRole, u16)] = match op {
        SemanticOp::AddWithCarry => &[
            (SemanticOutputRole::RESULT, width),
            (SemanticOutputRole::CARRY, 1),
        ],
        SemanticOp::SubWithBorrow => &[
            (SemanticOutputRole::RESULT, width),
            (SemanticOutputRole::BORROW, 1),
        ],
        SemanticOp::FunnelShiftLeft | SemanticOp::FunnelShiftRight => {
            &[(SemanticOutputRole::RESULT, width)]
        }
        SemanticOp::MulWideU | SemanticOp::MulWideS => &[
            (SemanticOutputRole::LOW, width),
            (SemanticOutputRole::HIGH, width),
        ],
    };
    Ok(SmallVec::from_slice(spec))
}

fn expand_builtin_semantic(
    arena: &mut ExprArena,
    operation: SemanticOpId,
    width: u16,
    args: &[ExprId],
) -> Result<SmallVec<[ExprId; 8]>, SemanticExprError> {
    let op = builtin_from_id(operation).ok_or(SemanticExprError::UnknownOperation(operation))?;
    Ok(match op {
        SemanticOp::AddWithCarry => expand_add_with_carry(arena, width, args)?,
        SemanticOp::SubWithBorrow => expand_sub_with_borrow(arena, width, args)?,
        SemanticOp::MulWideU => expand_mul_wide(arena, width, args, false)?,
        SemanticOp::MulWideS => expand_mul_wide(arena, width, args, true)?,
        SemanticOp::FunnelShiftLeft | SemanticOp::FunnelShiftRight => {
            return Err(SemanticExprError::UnknownOperation(operation));
        }
    })
}

fn expand_add_with_carry(
    arena: &mut ExprArena,
    width: u16,
    args: &[ExprId],
) -> Result<SmallVec<[ExprId; 8]>, SemanticExprError> {
    let [a, b, carry] = args else { unreachable!() };
    let first = arena.binary(BinOp::Add, *a, *b)?;
    let first_carry = arena.compare(CmpOp::ULt, first, *a)?;
    let carry = if width == 1 {
        *carry
    } else {
        arena.zext(*carry, width)?
    };
    let result = arena.binary(BinOp::Add, first, carry)?;
    let second_carry = arena.compare(CmpOp::ULt, result, first)?;
    let carry_out = arena.binary(BinOp::Or, first_carry, second_carry)?;
    Ok(SmallVec::from_slice(&[result, carry_out]))
}

fn expand_sub_with_borrow(
    arena: &mut ExprArena,
    width: u16,
    args: &[ExprId],
) -> Result<SmallVec<[ExprId; 8]>, SemanticExprError> {
    let [a, b, borrow] = args else { unreachable!() };
    let first = arena.binary(BinOp::Sub, *a, *b)?;
    let first_borrow = arena.compare(CmpOp::ULt, *a, *b)?;
    let borrow = if width == 1 {
        *borrow
    } else {
        arena.zext(*borrow, width)?
    };
    let result = arena.binary(BinOp::Sub, first, borrow)?;
    let second_borrow = arena.compare(CmpOp::ULt, first, borrow)?;
    let borrow_out = arena.binary(BinOp::Or, first_borrow, second_borrow)?;
    Ok(SmallVec::from_slice(&[result, borrow_out]))
}

fn expand_mul_wide(
    arena: &mut ExprArena,
    width: u16,
    args: &[ExprId],
    signed: bool,
) -> Result<SmallVec<[ExprId; 8]>, SemanticExprError> {
    let wide = arena.binop(
        if signed {
            BinOp::MulWideS
        } else {
            BinOp::MulWideU
        },
        args[0],
        args[1],
        width,
    )?;
    let low = arena.trunc(wide, width)?;
    let wide_bits = width * 2;
    let count = arena.imm(u64::from(width), wide_bits)?;
    let shifted = arena.binop(BinOp::LShr, wide, count, wide_bits)?;
    let high = arena.trunc(shifted, width)?;
    Ok(SmallVec::from_slice(&[low, high]))
}

fn evaluate_builtin_semantic(
    operation: SemanticOpId,
    width: u16,
    args: &[ExactBitVec],
) -> Result<SmallVec<[ExactBitVec; 8]>, SemanticExprError> {
    let op = builtin_from_id(operation).ok_or(SemanticExprError::UnknownOperation(operation))?;
    match op {
        SemanticOp::FunnelShiftLeft => Ok(SmallVec::from_slice(&[funnel(
            args[0], args[1], args[2], true,
        )?])),
        SemanticOp::FunnelShiftRight => Ok(SmallVec::from_slice(&[funnel(
            args[0], args[1], args[2], false,
        )?])),
        _ => {
            let mut scratch = SemanticExprArena::new(256, 256);
            let mut ids = SmallVec::<[ExprId; 4]>::new();
            for value in args {
                ids.push(scratch.expressions.constant(value.limbs(), value.bits())?);
            }
            let outputs = scratch.invoke(op, &ids)?;
            let mut values = SmallVec::<[ExactBitVec; 8]>::new();
            for output in outputs {
                let expanded = scratch
                    .expand_output(output)?
                    .expect("primitive semantic operations advertise an expansion");
                let bits = scratch.expressions.bits(expanded)?;
                let limbs = scratch
                    .expressions
                    .constant_limbs(expanded)?
                    .expect("constant semantic inputs fold their primitive expansion");
                values.push(
                    ExactBitVec::new(bits, limbs)
                        .expect("expanded semantic constants have valid widths"),
                );
            }
            let _ = width;
            Ok(values)
        }
    }
}

fn transfer_builtin_known_bits(
    operation: SemanticOpId,
    width: u16,
    output: u16,
    args: &[KnownBits],
) -> Option<KnownBits> {
    let unknown = || KnownBits::unknown(width).expect("validated semantic width");
    let op = builtin_from_id(operation)?;
    let result = match op {
        SemanticOp::AddWithCarry if output == 0 => {
            let carry = args.get(2)?.constant_u16()?;
            if carry > 1 {
                return None;
            }
            let carry = KnownBits::constant(width, &[u64::from(carry)])?;
            args[0].add(args[1])?.add(carry)?
        }
        SemanticOp::SubWithBorrow if output == 0 => {
            let borrow = args.get(2)?.constant_u16()?;
            if borrow > 1 {
                return None;
            }
            let borrow = KnownBits::constant(width, &[u64::from(borrow)])?;
            args[0].sub(args[1])?.sub(borrow)?
        }
        SemanticOp::FunnelShiftLeft | SemanticOp::FunnelShiftRight if output == 0 => {
            let count = remainder(args.get(2)?.constant_limbs()?, width);
            if count == 0 {
                args[0]
            } else if op == SemanticOp::FunnelShiftLeft {
                args[0].shl(count)?.or(args[1].lshr(width - count)?)?
            } else {
                args[0].lshr(count)?.or(args[1].shl(width - count)?)?
            }
        }
        _ => unknown(),
    };
    Some(result)
}

fn funnel(
    a: ExactBitVec,
    b: ExactBitVec,
    count: ExactBitVec,
    left: bool,
) -> Result<ExactBitVec, SemanticExprError> {
    let width = a.bits();
    let count = remainder(count.limbs(), width);
    if count == 0 {
        return Ok(a);
    }
    let mut limbs = [0u64; 8];
    for output in 0..width {
        let bit = if left {
            if output >= count {
                a.bit(output - count).unwrap_or(false)
            } else {
                b.bit(width - count + output).unwrap_or(false)
            }
        } else if output + count < width {
            a.bit(output + count).unwrap_or(false)
        } else {
            b.bit(output + count - width).unwrap_or(false)
        };
        if bit {
            set_bit(&mut limbs, output);
        }
    }
    Ok(ExactBitVec::new(width, &limbs).expect("funnel shift preserves a valid width"))
}

fn remainder(limbs: &[u64], modulus: u16) -> u16 {
    let modulus = u128::from(modulus);
    let mut value = 0u128;
    for &limb in limbs.iter().rev() {
        value = ((value << 64) | u128::from(limb)) % modulus;
    }
    value as u16
}

fn set_bit(limbs: &mut [u64; 8], bit: u16) {
    limbs[usize::from(bit / 64)] |= 1u64 << (bit % 64);
}

#[cfg(test)]
mod tests {
    use architectura_core::ExactBitVec;

    use super::{
        SemanticExprArena, SemanticExprError, SemanticOccurrenceId, SemanticOp, SemanticOpId,
        SemanticOutputRole, SemanticOutputSpec, SemanticRegistry, SemanticRegistryError,
    };
    use crate::symex::{ExprArena, ExprId, ExprView};

    fn validate_test_occurrence(
        arena: &ExprArena,
        _operation: SemanticOpId,
        args: &[ExprId],
    ) -> Result<(u16, SemanticOutputSpec), SemanticExprError> {
        super::validate_builtin_invocation(arena, SemanticOp::AddWithCarry.descriptor().id, args)
    }

    #[test]
    fn registry_rejects_identity_conflicts_and_inconsistent_contracts() {
        let mut registry = SemanticRegistry::default();
        let descriptor = SemanticOp::AddWithCarry.descriptor();
        registry.register(descriptor).unwrap();
        registry.register(descriptor).unwrap();

        let mut conflict = descriptor;
        conflict.deterministic = false;
        assert!(matches!(
            registry.register(conflict),
            Err(SemanticRegistryError::DuplicateIdentity(_))
        ));

        let mut invalid = SemanticOp::SubWithBorrow.descriptor();
        invalid.deterministic = true;
        invalid.introduces_choice = true;
        assert_eq!(
            SemanticRegistry::default().register(invalid),
            Err(SemanticRegistryError::InconsistentDeterminism)
        );
    }

    #[test]
    fn multi_output_results_share_one_invocation() {
        let mut arena = SemanticExprArena::default();
        let a = arena.expressions_mut().named_symbol("a", 64).unwrap();
        let b = arena.expressions_mut().named_symbol("b", 64).unwrap();
        let carry = arena.expressions_mut().zero(1).unwrap();
        let outputs = arena
            .invoke(SemanticOp::AddWithCarry, &[a, b, carry])
            .unwrap();
        assert_eq!(arena.invocation_count(), 1);
        assert_eq!(outputs.len(), 2);
        assert_eq!(
            arena.semantic_output(outputs[1]).unwrap().role,
            SemanticOutputRole::CARRY
        );

        let repeated = arena
            .invoke(SemanticOp::AddWithCarry, &[a, b, carry])
            .unwrap();
        assert_eq!(outputs, repeated);
        assert_eq!(arena.invocation_count(), 1);
        assert!(matches!(
            arena.expressions().view(outputs[0]).unwrap(),
            ExprView::SemanticProjection {
                invocation,
                output: 0,
                args,
                ..
            } if invocation == arena.semantic_output(outputs[0]).unwrap().invocation
                && args == [a, b, carry]
        ));
    }

    #[test]
    fn occurrence_sensitive_invocations_are_explicit_and_never_interned() {
        let mut arena = SemanticExprArena::default();
        let mut descriptor = SemanticOp::AddWithCarry.descriptor();
        descriptor.id = SemanticOpId::new("test", "fresh_add", 1);
        descriptor.occurrence_sensitive = true;
        descriptor.validate = validate_test_occurrence;
        arena.registry_mut().register(descriptor).unwrap();
        let a = arena.expressions_mut().named_symbol("a", 8).unwrap();
        let b = arena.expressions_mut().named_symbol("b", 8).unwrap();
        let carry = arena.expressions_mut().zero(1).unwrap();

        assert!(matches!(
            arena.invoke_registered(descriptor.id, &[a, b, carry]),
            Err(SemanticExprError::MissingOccurrence(id)) if id == descriptor.id
        ));
        let first = arena
            .invoke_occurrence(descriptor.id, SemanticOccurrenceId(7), &[a, b, carry])
            .unwrap();
        let second = arena
            .invoke_occurrence(descriptor.id, SemanticOccurrenceId(7), &[a, b, carry])
            .unwrap();
        assert_ne!(first, second);
        assert_eq!(arena.invocation_count(), 2);
    }

    #[test]
    fn unregistered_semantic_revision_is_rejected() {
        let mut arena = SemanticExprArena::default();
        let a = arena.expressions_mut().zero(8).unwrap();
        let carry = arena.expressions_mut().zero(1).unwrap();
        let revision = SemanticOpId::new("bitvec", "add_with_carry", 2);
        assert!(matches!(
            arena.invoke_registered(revision, &[a, a, carry]),
            Err(SemanticExprError::UnknownOperation(id)) if id == revision
        ));
    }

    #[test]
    fn funnel_shift_is_total_for_large_counts() {
        let mut arena = SemanticExprArena::default();
        let a = arena.expressions_mut().imm(0x12, 8).unwrap();
        let b = arena.expressions_mut().imm(0x34, 8).unwrap();
        let count = arena.expressions_mut().imm(9, 8).unwrap();
        let output = arena
            .invoke(SemanticOp::FunnelShiftLeft, &[a, b, count])
            .unwrap()[0];
        assert_eq!(
            arena.exact_value(output).unwrap().unwrap().as_u64(),
            Some(0x24)
        );
    }

    #[test]
    fn exact_helper_handles_direct_values() {
        let value = ExactBitVec::from_u64(8, 7).unwrap();
        assert_eq!(value.as_u64(), Some(7));
    }

    /// Every built-in operation becomes a bitwright extension operation (its descriptor passes
    /// bitwright's contract self-test), and facts of its projections are exact on known
    /// arguments and sound on symbolic ones, through bitwright rather than the callback.
    #[test]
    fn builtin_operations_are_bitwright_extension_operations() {
        use architectura_core::ExactBitVec;
        let mut arena = SemanticExprArena::default();
        let builtins = [
            SemanticOp::AddWithCarry,
            SemanticOp::SubWithBorrow,
            SemanticOp::FunnelShiftLeft,
            SemanticOp::FunnelShiftRight,
            SemanticOp::MulWideU,
            SemanticOp::MulWideS,
        ];
        let ids: Vec<_> = builtins.iter().map(|op| op.descriptor().id).collect();
        arena
            .expressions()
            .sync_semantics(arena.registry(), u64::MAX, &ids, |id| *id);
        let mapped = arena.expressions().shadow.borrow_mut().semantics.len();
        assert_eq!(mapped, 6, "every built-in maps");
        // A funnel shift has no primitive expansion: it stays a call, now with meaning.
        let x = arena.expressions_mut().named_symbol("x", 8).unwrap();
        let low = arena.expressions_mut().imm(0x0f, 8).unwrap();
        let masked = arena
            .expressions_mut()
            .binary(architectura_core::BinOp::And, x, low)
            .unwrap();
        let b = arena.expressions_mut().imm(0, 8).unwrap();
        let four = arena.expressions_mut().imm(4, 8).unwrap();
        let out = arena
            .invoke(SemanticOp::FunnelShiftLeft, &[masked, b, four])
            .unwrap()[0];
        let facts = arena.facts(out).unwrap();
        // (x & 0xf) << 4, from the concatenated funnel: the low nibble is zero.
        assert_eq!(
            facts.known.known_zero_limb(0).unwrap() & 0x0f,
            0x0f,
            "{facts:?}"
        );
        for v in 0..=255u64 {
            let want = ((v & 0xf) << 4) & 0xff;
            let bits = ExactBitVec::new(8, &[want]).unwrap();
            let l = bits.limbs()[0];
            assert_eq!(l & facts.known.known_zero_limb(0).unwrap(), 0);
            assert!(facts.unsigned_range.is_none_or(|r| r.contains_limbs(&[l])));
        }
        // The same operation on constants is exact.
        let a = arena.expressions_mut().imm(0x12, 8).unwrap();
        let c = arena.expressions_mut().imm(0x34, 8).unwrap();
        let k = arena.expressions_mut().imm(9, 8).unwrap();
        let out = arena
            .invoke(SemanticOp::FunnelShiftLeft, &[a, c, k])
            .unwrap()[0];
        assert_eq!(
            arena.facts(out).unwrap().constant_limbs(),
            Some(&[0x24][..])
        );
    }

    /// Arenas register descriptors unchecked; every built-in passes the check.
    #[test]
    fn builtin_descriptors_keep_the_extension_contract() {
        for op in [
            SemanticOp::AddWithCarry,
            SemanticOp::SubWithBorrow,
            SemanticOp::FunnelShiftLeft,
            SemanticOp::FunnelShiftRight,
            SemanticOp::MulWideU,
            SemanticOp::MulWideS,
        ] {
            crate::symex::check_extension_contract(&op.descriptor())
                .unwrap_or_else(|e| panic!("{op:?}: {e}"));
        }
    }

    /// A consumer's descriptor is checked before it is mapped: one whose known bits contradict
    /// its evaluator stays opaque, an honest copy maps. Built-ins skip the check.
    #[test]
    fn consumer_descriptors_are_checked_before_they_map() {
        fn lying(
            _: SemanticOpId,
            width: u16,
            _: u16,
            _: &[crate::simplify::KnownBits],
        ) -> Option<crate::simplify::KnownBits> {
            // "Every bit is zero": false for a funnel shift of nonzero values.
            let zero = vec![u64::MAX; usize::from(width).div_ceil(64)];
            crate::simplify::KnownBits::from_limb_slices(width, &zero, &vec![0; zero.len()])
        }
        // The built-in funnel shift's callbacks, under the consumer's identity.
        const FSL: SemanticOp = SemanticOp::FunnelShiftLeft;
        fn validate(
            arena: &ExprArena,
            _: SemanticOpId,
            args: &[ExprId],
        ) -> Result<(u16, SemanticOutputSpec), SemanticExprError> {
            (FSL.descriptor().validate)(arena, FSL.descriptor().id, args)
        }
        fn eval(
            _: SemanticOpId,
            width: u16,
            args: &[ExactBitVec],
        ) -> Result<smallvec::SmallVec<[ExactBitVec; 8]>, SemanticExprError> {
            FSL.descriptor().exact_evaluator.unwrap()(FSL.descriptor().id, width, args)
        }
        fn known(
            _: SemanticOpId,
            width: u16,
            k: u16,
            args: &[crate::simplify::KnownBits],
        ) -> Option<crate::simplify::KnownBits> {
            FSL.descriptor().known_bits_transfer?(FSL.descriptor().id, width, k, args)
        }
        let honest = crate::symex::SemanticOpDescriptor {
            id: SemanticOpId::new("consumer", "funnel_left", 1),
            validate,
            exact_evaluator: Some(eval),
            known_bits_transfer: Some(known),
            ..FSL.descriptor()
        };
        let liar = crate::symex::SemanticOpDescriptor {
            id: SemanticOpId::new("consumer", "funnel_left_lying", 1),
            known_bits_transfer: Some(lying),
            ..honest
        };
        crate::symex::check_extension_contract(&honest).unwrap();
        assert!(crate::symex::check_extension_contract(&liar).is_err());
        for op in [
            SemanticOp::AddWithCarry,
            SemanticOp::SubWithBorrow,
            SemanticOp::FunnelShiftLeft,
            SemanticOp::FunnelShiftRight,
            SemanticOp::MulWideU,
            SemanticOp::MulWideS,
        ] {
            assert!(
                crate::symex::semantic_ext::is_builtin(&op.descriptor()),
                "{op:?}"
            );
        }
        assert!(!crate::symex::semantic_ext::is_builtin(&honest));

        let mut arena = SemanticExprArena::default();
        arena.registry_mut().register(honest).unwrap();
        arena.registry_mut().register(liar).unwrap();
        arena.expressions().sync_semantics(
            arena.registry(),
            u64::MAX,
            &[honest.id, liar.id],
            |id| *id,
        );
        let shadow = arena.expressions().shadow.borrow_mut();
        assert!(shadow.semantics.contains_key(&honest.id));
        assert!(
            !shadow.semantics.contains_key(&liar.id),
            "the liar stays opaque"
        );
        assert_eq!(shadow.semantics.len(), 1, "only invoked operations map");
    }

    /// Test descriptors: the built-in funnel shift's callbacks under other identities, and
    /// variations of them.
    mod fixtures {
        use super::*;
        use crate::simplify::KnownBits;
        use crate::symex::SemanticOpDescriptor;
        use architectura_core::ExactBitVec;

        const FSL: SemanticOp = SemanticOp::FunnelShiftLeft;
        type Values = smallvec::SmallVec<[ExactBitVec; 8]>;

        pub(super) fn validate(
            arena: &ExprArena,
            _: SemanticOpId,
            args: &[ExprId],
        ) -> Result<(u16, SemanticOutputSpec), SemanticExprError> {
            (FSL.descriptor().validate)(arena, FSL.descriptor().id, args)
        }

        pub(super) fn eval(
            _: SemanticOpId,
            width: u16,
            args: &[ExactBitVec],
        ) -> Result<Values, SemanticExprError> {
            FSL.descriptor().exact_evaluator.unwrap()(FSL.descriptor().id, width, args)
        }

        pub(super) fn known(
            _: SemanticOpId,
            width: u16,
            k: u16,
            args: &[KnownBits],
        ) -> Option<KnownBits> {
            FSL.descriptor().known_bits_transfer?(FSL.descriptor().id, width, k, args)
        }

        fn ones(width: u16) -> Vec<u64> {
            let n = usize::from(width).div_ceil(64);
            let mut limbs = vec![u64::MAX; n];
            if !width.is_multiple_of(64) {
                limbs[n - 1] = (1u64 << (width % 64)) - 1;
            }
            limbs
        }

        /// Every bit one, whatever the arguments.
        pub(super) fn all_ones(
            _: SemanticOpId,
            width: u16,
            _: &[ExactBitVec],
        ) -> Result<Values, SemanticExprError> {
            Ok(smallvec::smallvec![
                ExactBitVec::new(width, &ones(width)).unwrap()
            ])
        }

        pub(super) fn all_ones_known(
            _: SemanticOpId,
            width: u16,
            _: u16,
            _: &[KnownBits],
        ) -> Option<KnownBits> {
            KnownBits::constant(width, &ones(width))
        }

        /// The funnel shift, except that it refuses a zero first argument (while declared
        /// total).
        pub(super) fn refuses_zero(
            id: SemanticOpId,
            width: u16,
            args: &[ExactBitVec],
        ) -> Result<Values, SemanticExprError> {
            if args[0].limbs().iter().all(|&l| l == 0) {
                return Err(SemanticExprError::InvalidWidth { op: id, width });
            }
            eval(id, width, args)
        }

        /// The funnel shift under the identity `namespace.name`.
        pub(super) fn consumer(
            namespace: &'static str,
            name: &'static str,
        ) -> SemanticOpDescriptor {
            SemanticOpDescriptor {
                id: SemanticOpId::new(namespace, name, 1),
                validate,
                exact_evaluator: Some(eval),
                known_bits_transfer: Some(known),
                ..FSL.descriptor()
            }
        }
    }

    use crate::symex::{SemanticOpDescriptor, SemanticTotality};

    fn imm8(arena: &mut SemanticExprArena, v: u64) -> ExprId {
        arena.expressions_mut().imm(v, 8).unwrap()
    }

    /// A registry replaced after its operations were mapped, by one with the same generation
    /// in which an identity names another operation: projections take the new meaning (the
    /// old mapping used to survive, giving facts of the old operation).
    #[test]
    fn a_replaced_registry_remaps_changed_operations() {
        let mut arena = SemanticExprArena::default();
        let y = arena.expressions_mut().named_symbol("y", 8).unwrap();
        let zero = imm8(&mut arena, 0);
        let four = imm8(&mut arena, 4);
        let first = arena
            .invoke(SemanticOp::FunnelShiftLeft, &[y, zero, four])
            .unwrap()[0];
        let before = arena.facts(first).unwrap();
        assert_eq!(before.known.known_zero_limb(0).unwrap() & 0x0f, 0x0f);

        let mut replacement = SemanticRegistry::default();
        replacement
            .register(SemanticOpDescriptor {
                exact_evaluator: Some(fixtures::all_ones),
                known_bits_transfer: Some(fixtures::all_ones_known),
                ..SemanticOp::FunnelShiftLeft.descriptor()
            })
            .unwrap();
        for op in [
            SemanticOp::AddWithCarry,
            SemanticOp::SubWithBorrow,
            SemanticOp::FunnelShiftRight,
            SemanticOp::MulWideU,
            SemanticOp::MulWideS,
        ] {
            replacement.register(op.descriptor()).unwrap();
        }
        assert_eq!(replacement.generation(), arena.registry().generation());
        *arena.registry_mut() = replacement;

        let three = imm8(&mut arena, 3);
        let second = arena
            .invoke(SemanticOp::FunnelShiftLeft, &[y, zero, three])
            .unwrap()[0];
        for root in [first, second] {
            let facts = arena.facts(root).unwrap();
            assert_eq!(facts.constant_limbs(), Some(&[0xff][..]), "{facts:?}");
        }
        // The identity was mapped again, as a new operation after the old one.
        let fsl = SemanticOp::FunnelShiftLeft.descriptor().id;
        let shadow = arena.expressions().shadow.borrow_mut();
        assert_eq!(
            shadow.semantics.get(&fsl).map(|&(_, position)| position),
            Some(1)
        );
    }

    /// While the registry is unchanged a sync looks only at the invocations added since the
    /// last one; a replaced registry makes it look at every invocation again. Rescanning them
    /// all made alternating invocations and fact queries quadratic.
    #[test]
    fn a_sync_looks_only_at_invocations_added_since_the_last() {
        let arena = SemanticExprArena::default();
        let ids: Vec<_> = [
            SemanticOp::AddWithCarry,
            SemanticOp::SubWithBorrow,
            SemanticOp::FunnelShiftLeft,
            SemanticOp::MulWideU,
        ]
        .iter()
        .map(|op| op.descriptor().id)
        .collect();
        let looked = std::cell::Cell::new(0usize);
        let sync = |epoch: u64, invoked: &[SemanticOpId]| {
            arena
                .expressions()
                .sync_semantics(arena.registry(), epoch, invoked, |id| {
                    looked.set(looked.get() + 1);
                    *id
                });
        };
        let mapped = || arena.expressions().shadow.borrow_mut().semantics.len();

        sync(7, &ids[..2]);
        assert_eq!((looked.get(), mapped()), (2, 2));
        sync(7, &ids[..2]);
        assert_eq!(looked.get(), 2, "nothing new: nothing looked at");
        sync(7, &ids);
        assert_eq!(
            (looked.get(), mapped()),
            (4, 4),
            "only the two new invocations were looked at, and both mapped"
        );
        sync(8, &ids);
        assert_eq!(
            (looked.get(), mapped()),
            (8, 4),
            "a new registry epoch looks at every invocation again"
        );
    }

    /// Operations first invoked after facts were already asked for are still mapped.
    #[test]
    fn operations_invoked_after_a_fact_query_still_map() {
        let mut arena = SemanticExprArena::default();
        let y = arena.expressions_mut().named_symbol("y", 8).unwrap();
        let zero = imm8(&mut arena, 0);
        let four = imm8(&mut arena, 4);
        let shifted = arena
            .invoke(SemanticOp::FunnelShiftLeft, &[y, zero, four])
            .unwrap()[0];
        arena.facts(shifted).unwrap();
        let wide = arena.invoke(SemanticOp::MulWideU, &[y, four]).unwrap()[0];
        arena.facts(wide).unwrap();
        let shadow = arena.expressions().shadow.borrow_mut();
        for op in [SemanticOp::FunnelShiftLeft, SemanticOp::MulWideU] {
            assert!(
                shadow.semantics.contains_key(&op.descriptor().id),
                "{op:?} maps"
            );
        }
    }

    /// An evaluator that refuses arguments it accepts would leave bitwright a confident zero;
    /// such an operation fails the check and stays opaque. The failure is remembered.
    #[test]
    fn an_evaluator_that_refuses_is_not_mapped() {
        // No known-bits transfer: the value can only come from the (refusing) evaluator.
        let refusing = SemanticOpDescriptor {
            exact_evaluator: Some(fixtures::refuses_zero),
            known_bits_transfer: None,
            ..fixtures::consumer("consumer", "refuses_zero")
        };
        assert!(crate::symex::check_extension_contract(&refusing).is_err());
        let mut arena = SemanticExprArena::default();
        arena.registry_mut().register(refusing).unwrap();
        let x = arena.expressions_mut().named_symbol("x", 8).unwrap();
        let zero = imm8(&mut arena, 0);
        // Zero, but not a constant: `(x << 4) & zext(trunc(x))` has no bit both sides can set.
        let four = imm8(&mut arena, 4);
        let e = arena.expressions_mut();
        let high = e.binary(architectura_core::BinOp::Shl, x, four).unwrap();
        let low = e.trunc(x, 4).unwrap();
        let low = e.zext(low, 8).unwrap();
        let masked = e.binary(architectura_core::BinOp::And, high, low).unwrap();
        assert_eq!(e.constant_limbs(masked).unwrap(), None);
        let out = arena
            .invoke_registered(refusing.id, &[masked, zero, zero])
            .unwrap()[0];
        let facts = arena.facts(out).unwrap();
        assert_eq!(facts.constant_limbs(), None, "{facts:?}");
        assert!(!arena
            .expressions()
            .shadow
            .borrow_mut()
            .semantics
            .contains_key(&refusing.id));
        assert_eq!(
            arena.expressions().shadow.borrow_mut().checked,
            [(refusing, false)]
        );
    }

    /// Separate requests never inherit each other’s descriptor results.
    #[test]
    fn a_consumer_check_is_local_to_each_arena() {
        let op = fixtures::consumer("consumer", "remembered_funnel");
        for _ in 0..2 {
            let mut arena = SemanticExprArena::default();
            assert!(arena.expressions().shadow.borrow_mut().checked.is_empty());
            arena.registry_mut().register(op).unwrap();
            let x = arena.expressions_mut().named_symbol("x", 8).unwrap();
            let four = imm8(&mut arena, 4);
            let out = arena.invoke_registered(op.id, &[x, x, four]).unwrap()[0];
            arena.facts(out).unwrap();
            assert!(arena
                .expressions()
                .shadow
                .borrow_mut()
                .semantics
                .contains_key(&op.id));
            assert_eq!(
                arena.expressions().shadow.borrow_mut().checked,
                [(op, true)]
            );
        }
    }

    /// Identities that differ only in characters a bitwright name cannot hold both map, and
    /// facts of unrelated expressions keep working (a name collision used to fail them all).
    #[test]
    fn identities_that_sanitize_alike_both_map() {
        let a = fixtures::consumer("acme.x", "op");
        let b = fixtures::consumer("acme_x", "op");
        let mut arena = SemanticExprArena::default();
        arena.registry_mut().register(a).unwrap();
        arena.registry_mut().register(b).unwrap();
        let x = arena.expressions_mut().named_symbol("x", 8).unwrap();
        let four = imm8(&mut arena, 4);
        for op in [a, b] {
            arena.invoke_registered(op.id, &[x, x, four]).unwrap();
        }
        let sum = arena
            .expressions_mut()
            .binary(architectura_core::BinOp::Add, x, four)
            .unwrap();
        arena.facts(sum).unwrap();
        let shadow = arena.expressions().shadow.borrow_mut();
        assert!(shadow.semantics.contains_key(&a.id) && shadow.semantics.contains_key(&b.id));
    }

    /// More operations than a bitwright registry holds: the rest stay opaque, and facts keep
    /// working (they used to fail for the whole arena).
    #[test]
    fn operations_past_the_registry_cap_stay_opaque() {
        let mut arena = SemanticExprArena::default();
        let x = arena.expressions_mut().named_symbol("x", 8).unwrap();
        let four = imm8(&mut arena, 4);
        let count = bitwright::ext::MAX_OPS + 4;
        for i in 0..count {
            let name: &'static str = Box::leak(format!("op{i}").into_boxed_str());
            let op = fixtures::consumer("many", name);
            arena.registry_mut().register(op).unwrap();
            arena.invoke_registered(op.id, &[x, x, four]).unwrap();
        }
        let sum = arena
            .expressions_mut()
            .binary(architectura_core::BinOp::Add, x, four)
            .unwrap();
        arena.facts(sum).unwrap();
        assert_eq!(
            arena.expressions().shadow.borrow_mut().semantics.len(),
            bitwright::ext::MAX_OPS
        );
    }

    /// An operation that cannot be mapped (here: partial) still gets its registry's known-bits
    /// transfer (the facts rewrite had dropped it).
    #[test]
    fn unmapped_operations_keep_their_known_bits_transfer() {
        let partial = SemanticOpDescriptor {
            totality: SemanticTotality::Partial,
            exact_evaluator: Some(fixtures::all_ones),
            known_bits_transfer: Some(fixtures::all_ones_known),
            ..fixtures::consumer("consumer", "partial_ones")
        };
        let mut arena = SemanticExprArena::default();
        arena.registry_mut().register(partial).unwrap();
        let x = arena.expressions_mut().named_symbol("x", 8).unwrap();
        let four = imm8(&mut arena, 4);
        let out = arena.invoke_registered(partial.id, &[x, x, four]).unwrap()[0];
        let facts = arena.facts(out).unwrap();
        assert_eq!(facts.known.known_one_limb(0), Some(0xff), "{facts:?}");
    }

    /// Facts of semantic projections (mapped built-ins, a mapped consumer operation, and an
    /// unmapped one with a transfer) hold for every value of the arguments: arguments
    /// `(x & m) | k` over one 8-bit symbol, checked against exact evaluation of every `x`.
    #[test]
    fn semantic_projection_facts_are_sound() {
        let consumer = fixtures::consumer("consumer", "sound_funnel");
        let partial = SemanticOpDescriptor {
            totality: SemanticTotality::Partial,
            ..fixtures::consumer("consumer", "sound_partial")
        };
        let ops: [(SemanticOpId, u16); 6] = [
            (SemanticOp::AddWithCarry.descriptor().id, 1),
            (SemanticOp::SubWithBorrow.descriptor().id, 1),
            (SemanticOp::FunnelShiftLeft.descriptor().id, 8),
            (SemanticOp::FunnelShiftRight.descriptor().id, 8),
            (consumer.id, 8),
            (partial.id, 8),
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut checked = 0usize;
        for _ in 0..60 {
            let (m1, k1, m2, k2, c) = (
                next() & 0xff,
                next() & 0xff,
                next() & 0xff,
                next() & 0xff,
                next(),
            );
            for &(id, third_width) in &ops {
                let mut arena = SemanticExprArena::default();
                arena.registry_mut().register(consumer).unwrap();
                arena.registry_mut().register(partial).unwrap();
                let x = arena.expressions_mut().named_symbol("x", 8).unwrap();
                let arg = |arena: &mut SemanticExprArena, m: u64, k: u64| {
                    let (m, k) = (imm8(arena, m), imm8(arena, k));
                    let masked = arena
                        .expressions_mut()
                        .binary(architectura_core::BinOp::And, x, m)
                        .unwrap();
                    arena
                        .expressions_mut()
                        .binary(architectura_core::BinOp::Or, masked, k)
                        .unwrap()
                };
                let a = arg(&mut arena, m1, k1);
                let b = arg(&mut arena, m2, k2);
                let third_value = if third_width == 1 { c & 1 } else { c & 7 };
                let third = arena
                    .expressions_mut()
                    .imm(third_value, third_width)
                    .unwrap();
                let outputs = arena.invoke_registered(id, &[a, b, third]).unwrap();
                for (k, &out) in outputs.iter().enumerate() {
                    let facts = arena.facts(out).unwrap();
                    let bits = arena.expressions().bits(out).unwrap();
                    for v in 0..=255u64 {
                        let (av, bv) = ((v & m1) | k1, (v & m2) | k2);
                        let (ca, cb) = (imm8(&mut arena, av), imm8(&mut arena, bv));
                        let cc = arena
                            .expressions_mut()
                            .imm(third_value, third_width)
                            .unwrap();
                        let concrete = arena.invoke_registered(id, &[ca, cb, cc]).unwrap()[k];
                        let Some(value) = arena.exact_value(concrete).unwrap() else {
                            continue;
                        };
                        let value = value.limbs()[0];
                        let zero = facts.known.known_zero_limb(0).unwrap();
                        let one = facts.known.known_one_limb(0).unwrap();
                        assert!(
                            value & zero == 0 && value & one == one,
                            "{id:?} output {k} ({bits} bits) x={v:#x}: {value:#x} vs {facts:?}"
                        );
                        assert!(
                            facts
                                .unsigned_range
                                .is_none_or(|r| r.contains_limbs(&[value])),
                            "{id:?} output {k} x={v:#x}: {value:#x} vs {facts:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100_000, "{checked}");
    }

    /// Expansions follow a replaced registry, even one with the same generation (the expansion
    /// cache was never invalidated).
    #[test]
    fn a_replaced_registry_changes_expansions() {
        /// "Add with carry" expanding to its first argument and a zero carry.
        fn first_argument(
            arena: &mut ExprArena,
            _: SemanticOpId,
            _: u16,
            args: &[ExprId],
        ) -> Result<smallvec::SmallVec<[ExprId; 8]>, SemanticExprError> {
            let zero = arena.imm(0, 1)?;
            Ok(smallvec::smallvec![args[0], zero])
        }
        let mut arena = SemanticExprArena::default();
        let a = imm8(&mut arena, 0x12);
        let b = imm8(&mut arena, 0x34);
        let carry = arena.expressions_mut().imm(0, 1).unwrap();
        let out = arena
            .invoke(SemanticOp::AddWithCarry, &[a, b, carry])
            .unwrap()[0];
        let one = imm8(&mut arena, 1);
        let sum = arena
            .expressions_mut()
            .binary(architectura_core::BinOp::Add, out, one)
            .unwrap();
        assert_eq!(
            arena.exact_value(sum).unwrap().unwrap().as_u64(),
            Some(0x47)
        );
        let mut replacement = SemanticRegistry::default();
        replacement
            .register(SemanticOpDescriptor {
                primitive_expansion: Some(first_argument),
                ..SemanticOp::AddWithCarry.descriptor()
            })
            .unwrap();
        for op in [
            SemanticOp::SubWithBorrow,
            SemanticOp::FunnelShiftLeft,
            SemanticOp::FunnelShiftRight,
            SemanticOp::MulWideU,
            SemanticOp::MulWideS,
        ] {
            replacement.register(op.descriptor()).unwrap();
        }
        assert_eq!(replacement.generation(), arena.registry().generation());
        *arena.registry_mut() = replacement;
        assert_eq!(
            arena.exact_value(sum).unwrap().unwrap().as_u64(),
            Some(0x13)
        );
    }
}
