//! Context-owned bit-vector expressions used by symbolic execution.
//!
//! The arena deliberately owns all interning and allocation state.  There is no
//! process-global cache, so separate analyses can use different budgets and be
//! dropped independently.  Expressions refer to children by [`ExprId`], which
//! also makes dropping a very deep tree and substituting through it stack-safe.

use std::collections::HashMap;
use std::fmt;

use crate::symex::semantic::{SemanticInvocationId, SemanticOpId};
use crate::symex::shadow::{Meaning, ShadowValue};
use architectura_core::{
    binop_is_commutative, swapped_compare, BinOp, ChoiceId, ChoiceKey, ChoiceRequest, ChoiceScope,
    ChoiceSpec, ChoiceValidationError, CmpOp, InstructionExecutionGroupId, UnOp,
};

/// Largest symbolic bit-vector width, including a full AArch64 Z register.
pub const MAX_EXPR_BITS: u16 = 2048;

/// Default per-arena expression-node budget.
pub const DEFAULT_NODE_BUDGET: usize = 1_000_000;

/// An opaque expression handle allocated in one [`ExprArena`].
///
/// Handles are arena-relative and intentionally have no public numeric
/// representation. Keep the owning arena alive and use its query methods or a
/// versioned proof/validation export when values must cross a process boundary.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ExprId(pub(crate) u32);

impl ExprId {
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Deterministic static identity of one instruction lowered into a symbolic
/// program. The builder assigns these in replay order; execution records the
/// dynamic group epoch established at this occurrence's fragment boundary.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct InstructionInstanceId(pub(crate) u64);

/// Static instruction group used to key a dynamic execution epoch. Ordinary
/// fragments have an implicit group unique to their occurrence; expanded
/// repeat fragments share an explicit neutral-IR group.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum InstructionChoiceGroupId {
    Standalone(InstructionInstanceId),
    Explicit(InstructionExecutionGroupId),
}

/// Build-time origin retained beside an instruction-scoped choice placeholder.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct InstructionChoiceOrigin {
    pub(crate) instance: InstructionInstanceId,
    pub(crate) group: InstructionChoiceGroupId,
}

/// Opaque identity of a named or fresh symbolic input.
///
/// IDs are arena-relative. Obtain them from [`ExprArena::symbol_id`] or
/// [`ExprArena::symbol_ids`]; external artifacts use stable input selectors
/// instead of serializing this implementation handle.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SymbolId(pub(crate) u32);

impl SymbolId {
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

/// One immutable expression operation.
///
/// Width is stored once in [`ExprNode::bits`].  Conversion destinations and the
/// result widths of widening multiplies are therefore unambiguous without being
/// duplicated in this enum.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum ExprKind {
    /// Canonical little-endian limbs.  The slice always has exactly
    /// `ceil(node.bits / 64)` entries and unused high bits are zero.
    Constant(Box<[u64]>),
    /// A stable named or fresh unconstrained value.
    Symbol(SymbolId),
    /// A typed architectural choice. The materialized identity distinguishes
    /// separate observations, while every use of this expression observes the
    /// same produced value.
    Choice(ChoiceSpec),
    Binary {
        op: BinOp,
        a: ExprId,
        b: ExprId,
    },
    Unary {
        op: UnOp,
        value: ExprId,
    },
    Compare {
        op: CmpOp,
        a: ExprId,
        b: ExprId,
    },
    Zext {
        value: ExprId,
    },
    Sext {
        value: ExprId,
    },
    Trunc {
        value: ExprId,
    },
    /// A real three-input select, not an encoded binary pseudo-operation.
    Select {
        cond: ExprId,
        if_true: ExprId,
        if_false: ExprId,
    },
    SemanticProjection {
        op: SemanticOpId,
        invocation: SemanticInvocationId,
        output: u16,
        args: Box<[ExprId]>,
    },
}

/// A read-only, allocation-free view of one expression node.
///
/// The view deliberately exposes semantic operations and child handles while
/// keeping arena-relative storage and interning details private. External
/// consumers can translate or analyze a DAG without relying on numeric IDs or
/// cloning internal nodes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum ExprView<'a> {
    Constant(&'a [u64]),
    Symbol(SymbolId),
    Choice(ChoiceSpec),
    Binary {
        op: BinOp,
        a: ExprId,
        b: ExprId,
    },
    Unary {
        op: UnOp,
        value: ExprId,
    },
    Compare {
        op: CmpOp,
        a: ExprId,
        b: ExprId,
    },
    Zext {
        value: ExprId,
    },
    Sext {
        value: ExprId,
    },
    Trunc {
        value: ExprId,
    },
    Select {
        cond: ExprId,
        if_true: ExprId,
        if_false: ExprId,
    },
    SemanticProjection {
        op: SemanticOpId,
        invocation: SemanticInvocationId,
        output: u16,
        args: &'a [ExprId],
    },
}

impl<'a> From<&'a ExprKind> for ExprView<'a> {
    fn from(kind: &'a ExprKind) -> Self {
        match kind {
            ExprKind::Constant(limbs) => Self::Constant(limbs),
            ExprKind::Symbol(symbol) => Self::Symbol(*symbol),
            ExprKind::Choice(spec) => Self::Choice(*spec),
            ExprKind::Binary { op, a, b } => Self::Binary {
                op: *op,
                a: *a,
                b: *b,
            },
            ExprKind::Unary { op, value } => Self::Unary {
                op: *op,
                value: *value,
            },
            ExprKind::Compare { op, a, b } => Self::Compare {
                op: *op,
                a: *a,
                b: *b,
            },
            ExprKind::Zext { value } => Self::Zext { value: *value },
            ExprKind::Sext { value } => Self::Sext { value: *value },
            ExprKind::Trunc { value } => Self::Trunc { value: *value },
            ExprKind::Select {
                cond,
                if_true,
                if_false,
            } => Self::Select {
                cond: *cond,
                if_true: *if_true,
                if_false: *if_false,
            },
            ExprKind::SemanticProjection {
                op,
                invocation,
                output,
                args,
            } => Self::SemanticProjection {
                op: *op,
                invocation: *invocation,
                output: *output,
                args,
            },
        }
    }
}

impl ExprKind {
    /// Direct child expressions in deterministic operand order.
    pub(crate) fn inputs(&self) -> Vec<ExprId> {
        match self {
            Self::Constant(_) | Self::Symbol(_) | Self::Choice(_) => Vec::new(),
            Self::Unary { value, .. }
            | Self::Zext { value }
            | Self::Sext { value }
            | Self::Trunc { value } => vec![*value],
            Self::Binary { a, b, .. } | Self::Compare { a, b, .. } => vec![*a, *b],
            Self::Select {
                cond,
                if_true,
                if_false,
            } => vec![*cond, *if_true, *if_false],
            Self::SemanticProjection { args, .. } => args.to_vec(),
        }
    }
}

/// One width-checked, immutable expression node.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ExprNode {
    pub(crate) kind: ExprKind,
    pub(crate) bits: u16,
    /// Cached architectural-choice presence, propagated from every child.
    /// This is descriptive metadata only: choices are stable SSA values.
    pub(crate) contains_choice: bool,
    /// The expression can encounter an explicitly partial operation (for
    /// example division by zero or an out-of-range shift count).
    pub(crate) may_be_invalid: bool,
}

impl ExprNode {
    pub(crate) fn inputs(&self) -> Vec<ExprId> {
        self.kind.inputs()
    }
}

/// A rejected expression construction or arena operation.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum ExprError {
    InvalidWidth {
        bits: u16,
    },
    InvalidExpr {
        id: ExprId,
    },
    InvalidSymbol {
        id: SymbolId,
    },
    InvalidChoice {
        error: ChoiceValidationError,
    },
    UnboundChoiceScope {
        scope: ChoiceScope,
        key: Option<ChoiceKey>,
    },
    MissingInstructionExecutionInstance,
    InactiveInstructionExecutionGroup {
        group: InstructionExecutionGroupId,
    },
    IncompatibleChoiceCorrelation {
        scope: ChoiceScope,
        key: ChoiceKey,
        existing: Box<ChoiceRequest>,
        requested: Box<ChoiceRequest>,
    },
    ConflictingChoiceBindings {
        scope: ChoiceScope,
        key: ChoiceKey,
        existing: ExprId,
        requested: ExprId,
    },
    WidthMismatch {
        context: &'static str,
        expected: u16,
        actual: u16,
    },
    InvalidConversion {
        kind: &'static str,
        from_bits: u16,
        to_bits: u16,
    },
    ResultTooWide {
        bits: u32,
    },
    UnsupportedWideOperation {
        operation: String,
        bits: u16,
    },
    SymbolWidthMismatch {
        name: String,
        existing: u16,
        requested: u16,
    },
    NodeBudgetExceeded {
        limit: usize,
    },
    SubstitutionBudgetExceeded {
        limit: usize,
    },
    /// Not produced any more (see `RecursionBudgets::max_feasibility_depth`).
    FeasibilityRecursionBudgetExceeded {
        limit: usize,
    },
    PathConstraintBudgetExceeded {
        limit: usize,
    },
    ExceptionalOutcomeBudgetExceeded {
        limit: usize,
    },
    IdSpaceExhausted,
    /// The bitwright translation of an expression failed (a library defect).
    Semantics {
        message: String,
    },
}

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWidth { bits } => {
                write!(f, "invalid bit-vector width {bits}; expected 1..={MAX_EXPR_BITS}")
            }
            Self::InvalidExpr { id } => write!(f, "expression {id:?} is not in this arena"),
            Self::InvalidSymbol { id } => write!(f, "symbol {id:?} is not in this arena"),
            Self::InvalidChoice { error } => write!(f, "invalid architectural choice: {error}"),
            Self::UnboundChoiceScope { scope, key } => write!(
                f,
                "architectural choice {key:?} with {scope:?} scope requires an explicit binding"
            ),
            Self::MissingInstructionExecutionInstance => {
                f.write_str("symbolic fragment has no build-time instruction execution instance")
            }
            Self::InactiveInstructionExecutionGroup { group } => write!(
                f,
                "repeat fragment entered inactive instruction execution group {}",
                group.get()
            ),
            Self::IncompatibleChoiceCorrelation {
                scope,
                key,
                existing,
                requested,
            } => write!(
                f,
                "architectural choice {key:?} has incompatible {scope:?} requests: {existing:?} versus {requested:?}"
            ),
            Self::ConflictingChoiceBindings {
                scope,
                key,
                existing,
                requested,
            } => write!(
                f,
                "architectural choice {key:?} has conflicting {scope:?} bindings: {existing:?} versus {requested:?}"
            ),
            Self::WidthMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "{context} width mismatch: expected {expected} bits, got {actual}"
            ),
            Self::InvalidConversion {
                kind,
                from_bits,
                to_bits,
            } => write!(
                f,
                "invalid {kind} conversion from {from_bits} to {to_bits} bits"
            ),
            Self::ResultTooWide { bits } => write!(
                f,
                "expression result is {bits} bits; maximum is {MAX_EXPR_BITS}"
            ),
            Self::UnsupportedWideOperation { operation, bits } => {
                write!(f, "symbolic operation {operation} does not support {bits} bits")
            }
            Self::SymbolWidthMismatch {
                name,
                existing,
                requested,
            } => write!(
                f,
                "symbol {name:?} was declared at {existing} bits, then requested at {requested} bits"
            ),
            Self::NodeBudgetExceeded { limit } => {
                write!(f, "expression node budget of {limit} was exhausted")
            }
            Self::SubstitutionBudgetExceeded { limit } => {
                write!(f, "substitution work budget of {limit} was exhausted")
            }
            Self::FeasibilityRecursionBudgetExceeded { limit } => write!(
                f,
                "feasibility recursion depth budget of {limit} was exhausted"
            ),
            Self::PathConstraintBudgetExceeded { limit } => {
                write!(f, "path-constraint budget of {limit} was exhausted")
            }
            Self::ExceptionalOutcomeBudgetExceeded { limit } => write!(
                f,
                "exceptional-outcome diagnostic budget of {limit} was exhausted"
            ),
            Self::IdSpaceExhausted => {
                f.write_str("expression, symbol, or choice ID space was exhausted")
            }
            Self::Semantics { message } => write!(f, "bitwright translation failed: {message}"),
        }
    }
}

impl std::error::Error for ExprError {}

#[derive(Clone, Debug)]
struct SymbolInfo {
    name: Option<Box<str>>,
    bits: u16,
    expr: ExprId,
}

/// A context-owned hash-consed bit-vector expression arena over bitwright.
///
/// Every node is translated into the arena's bitwright context as it is built (a value and a
/// guard that is 1 exactly where the node is invalid; see `shadow.rs`), and bitwright's
/// construction folds constants and canonicalizes: a node that means a constant is that
/// constant, and one that means one of its operands, or an operand of one of them, is that
/// operand. Otherwise nodes are hash-consed by the Architectura operation they were built as,
/// which is what [`ExprArena::view`] and proof obligations show: two spellings of one meaning
/// stay two nodes, so a caller that rewrites by shape gets the shape it built. Architectural choice identity is
/// part of a choice's meaning, so separate choice observations remain distinct while expressions
/// using one produced choice can be safely hash-consed. Queries through a shared arena lock its
/// bitwright context, so an arena can be shared between threads; independent arenas never
/// contend.
#[derive(Debug)]
pub struct ExprArena {
    nodes: Vec<ExprNode>,
    interner: HashMap<ExprNode, ExprId>,
    symbols: Vec<SymbolInfo>,
    choices: Vec<ExprId>,
    instruction_choice_origins: HashMap<ExprId, InstructionChoiceOrigin>,
    named_symbols: HashMap<Box<str>, SymbolId>,
    node_budget: usize,
    /// The bitwright context every node is translated into.
    pub(crate) shadow: crate::symex::shadow::ShadowCell,
    /// Each node's base meaning (see `shadow.rs`), by `ExprId` index.
    base: Vec<Meaning>,
    /// The first node of each base meaning (see `valid_node_of`).
    by_meaning: HashMap<Meaning, ExprId>,
    /// The node whose meaning names it (a symbol, a choice, a projection), by the bitwright
    /// symbol that is its value.
    pub(crate) named: HashMap<bitwright::Expr, ExprId>,
    /// Simplified forms found so far (see `simplify.rs`).
    pub(crate) simplified: HashMap<ExprId, ExprId>,
    /// Forms found by equality saturation so far (see `saturate.rs`).
    pub(crate) saturated: HashMap<ExprId, crate::symex::saturate::Saturated>,
}

impl Default for ExprArena {
    fn default() -> Self {
        Self::new(DEFAULT_NODE_BUDGET)
    }
}

impl ExprArena {
    pub const MAX_BITS: u16 = MAX_EXPR_BITS;
    pub const DEFAULT_NODE_BUDGET: usize = 1_000_000;

    /// Construct an empty arena with a hard limit on allocated nodes.
    pub fn new(node_budget: usize) -> Self {
        Self {
            nodes: Vec::new(),
            interner: HashMap::new(),
            symbols: Vec::new(),
            choices: Vec::new(),
            instruction_choice_origins: HashMap::new(),
            named_symbols: HashMap::new(),
            node_budget,
            shadow: crate::symex::shadow::ShadowCell::default(),
            base: Vec::new(),
            by_meaning: HashMap::new(),
            named: HashMap::new(),
            simplified: HashMap::new(),
            saturated: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn symbol_count(&self) -> usize {
        self.symbols.len()
    }

    /// Stable opaque identities for every symbol in arena insertion order.
    /// Iterate admitted symbol identities in deterministic insertion order.
    pub fn symbol_ids(&self) -> impl ExactSizeIterator<Item = SymbolId> + '_ {
        (0..self.symbols.len()).map(|index| {
            SymbolId(u32::try_from(index).expect("admitted symbol count fits the arena ID space"))
        })
    }

    /// Number of independently materialized architectural choice observations.
    pub fn choice_count(&self) -> usize {
        self.choices.len()
    }

    pub const fn node_budget(&self) -> usize {
        self.node_budget
    }

    pub fn remaining_node_budget(&self) -> usize {
        self.node_budget.saturating_sub(self.nodes.len())
    }

    /// Change the hard budget.  A limit below the current node count is
    /// rejected without changing the arena.
    pub fn set_node_budget(&mut self, limit: usize) -> Result<(), ExprError> {
        if limit < self.nodes.len() {
            return Err(ExprError::NodeBudgetExceeded { limit });
        }
        self.node_budget = limit;
        Ok(())
    }

    pub(crate) fn get(&self, id: ExprId) -> Option<&ExprNode> {
        self.nodes.get(id.index())
    }

    pub(crate) fn node(&self, id: ExprId) -> Result<&ExprNode, ExprError> {
        self.get(id).ok_or(ExprError::InvalidExpr { id })
    }

    /// Whether `e` is (in this arena's bitwright context) the value of a node without a guard:
    /// that node.
    pub(crate) fn valid_node_of(&self, e: bitwright::Expr) -> Option<ExprId> {
        self.by_meaning
            .get(&Meaning {
                value: ShadowValue::Scalar(e),
                invalid: None,
            })
            .cloned()
    }

    /// The meaning `id` was built with (see `shadow.rs`).
    pub(crate) fn base_meaning(&self, id: ExprId) -> Result<Meaning, ExprError> {
        self.base
            .get(id.index())
            .cloned()
            .ok_or(ExprError::InvalidExpr { id })
    }

    pub(crate) fn kind(&self, id: ExprId) -> Result<&ExprKind, ExprError> {
        Ok(&self.node(id)?.kind)
    }

    /// Inspect one expression without exposing arena storage or numeric handles.
    pub fn view(&self, id: ExprId) -> Result<ExprView<'_>, ExprError> {
        Ok(ExprView::from(self.kind(id)?))
    }

    pub fn bits(&self, id: ExprId) -> Result<u16, ExprError> {
        Ok(self.node(id)?.bits)
    }

    pub fn contains_choice(&self, id: ExprId) -> Result<bool, ExprError> {
        Ok(self.node(id)?.contains_choice)
    }

    pub fn may_be_invalid(&self, id: ExprId) -> Result<bool, ExprError> {
        Ok(self.node(id)?.may_be_invalid)
    }

    /// Return canonical constant limbs, or `None` for a non-constant/invalid ID.
    pub fn as_constant(&self, id: ExprId) -> Option<&[u64]> {
        match &self.get(id)?.kind {
            ExprKind::Constant(limbs) => Some(limbs),
            _ => None,
        }
    }

    pub fn constant_limbs(&self, id: ExprId) -> Result<Option<&[u64]>, ExprError> {
        let node = self.node(id)?;
        Ok(match &node.kind {
            ExprKind::Constant(limbs) => Some(limbs),
            _ => None,
        })
    }

    pub fn constant_u64(&self, id: ExprId) -> Result<Option<u64>, ExprError> {
        let node = self.node(id)?;
        Ok(match &node.kind {
            ExprKind::Constant(limbs) if node.bits <= 64 => {
                Some(limbs.first().copied().unwrap_or(0))
            }
            _ => None,
        })
    }

    pub fn constant_u128(&self, id: ExprId) -> Result<Option<u128>, ExprError> {
        let node = self.node(id)?;
        Ok(match &node.kind {
            ExprKind::Constant(limbs) if node.bits <= 128 => {
                let low = limbs.first().copied().unwrap_or(0) as u128;
                let high = limbs.get(1).copied().unwrap_or(0) as u128;
                Some(low | (high << 64))
            }
            _ => None,
        })
    }

    pub fn is_zero(&self, id: ExprId) -> Result<bool, ExprError> {
        Ok(self
            .constant_limbs(id)?
            .is_some_and(|limbs| limbs.iter().all(|&limb| limb == 0)))
    }

    pub fn is_one(&self, id: ExprId) -> Result<bool, ExprError> {
        Ok(self.constant_limbs(id)?.is_some_and(|limbs| {
            limbs.first() == Some(&1) && limbs.iter().skip(1).all(|&limb| limb == 0)
        }))
    }

    pub fn symbol_id(&self, id: ExprId) -> Result<Option<SymbolId>, ExprError> {
        Ok(match self.kind(id)? {
            ExprKind::Symbol(symbol) => Some(*symbol),
            _ => None,
        })
    }

    /// Return the materialized architectural choice carried by `id`, if any.
    pub fn choice_spec(&self, id: ExprId) -> Result<Option<ChoiceSpec>, ExprError> {
        Ok(match self.kind(id)? {
            ExprKind::Choice(spec) => Some(*spec),
            _ => None,
        })
    }

    /// Resolve a materialized choice identity back to its expression.
    pub fn choice_expr(&self, id: ChoiceId) -> Option<ExprId> {
        self.choices.get(id.0 as usize).copied()
    }

    /// Return the static fragment occurrence and semantic group captured when
    /// an instruction-scoped placeholder was built. Dynamically materialized
    /// choices do not carry this template-only metadata.
    pub(crate) fn instruction_choice_origin(
        &self,
        id: ExprId,
    ) -> Result<Option<InstructionChoiceOrigin>, ExprError> {
        self.node(id)?;
        Ok(self.instruction_choice_origins.get(&id).copied())
    }

    /// Attach a choice's static fragment/group origin without changing the
    /// expression node's public shape.
    pub(crate) fn bind_instruction_choice_origin(
        &mut self,
        id: ExprId,
        origin: InstructionChoiceOrigin,
    ) -> Result<(), ExprError> {
        let Some(spec) = self.choice_spec(id)? else {
            return Err(ExprError::InvalidExpr { id });
        };
        debug_assert_eq!(spec.request.scope, ChoiceScope::InstructionExecution);
        self.instruction_choice_origins.insert(id, origin);
        Ok(())
    }

    pub fn symbol_name(&self, symbol: SymbolId) -> Option<&str> {
        self.symbols
            .get(symbol.index())
            .and_then(|info| info.name.as_deref())
    }

    pub fn symbol_bits(&self, symbol: SymbolId) -> Option<u16> {
        self.symbols.get(symbol.index()).map(|info| info.bits)
    }

    pub fn symbol_expr(&self, symbol: SymbolId) -> Option<ExprId> {
        self.symbols.get(symbol.index()).map(|info| info.expr)
    }

    /// Create a constant, discarding input bits above `bits` and canonicalizing
    /// its little-endian limb representation.
    pub fn constant(&mut self, limbs: &[u64], bits: u16) -> Result<ExprId, ExprError> {
        validate_width(bits)?;
        let limbs = canonical_limbs(limbs, bits).into_boxed_slice();
        self.intern(ExprNode {
            kind: ExprKind::Constant(limbs),
            bits,
            contains_choice: false,
            may_be_invalid: false,
        })
    }

    pub fn imm(&mut self, value: u64, bits: u16) -> Result<ExprId, ExprError> {
        self.constant(&[value], bits)
    }

    pub fn imm_u128(&mut self, value: u128, bits: u16) -> Result<ExprId, ExprError> {
        self.constant(&[value as u64, (value >> 64) as u64], bits)
    }

    pub fn zero(&mut self, bits: u16) -> Result<ExprId, ExprError> {
        self.constant(&[], bits)
    }

    pub fn one(&mut self, bits: u16) -> Result<ExprId, ExprError> {
        self.constant(&[1], bits)
    }

    /// Return the one canonical expression for a textual symbol name.
    /// Reusing a name at another width is rejected rather than creating an
    /// ambiguous pair of variables.
    pub fn named_symbol(
        &mut self,
        name: impl Into<String>,
        bits: u16,
    ) -> Result<ExprId, ExprError> {
        validate_width(bits)?;
        let name = name.into();
        if let Some(&symbol) = self.named_symbols.get(name.as_str()) {
            let info = &self.symbols[symbol.index()];
            if info.bits != bits {
                return Err(ExprError::SymbolWidthMismatch {
                    name,
                    existing: info.bits,
                    requested: bits,
                });
            }
            return Ok(info.expr);
        }

        self.ensure_node_capacity()?;
        let symbol = self.next_symbol_id()?;
        let expr = self.intern(ExprNode {
            kind: ExprKind::Symbol(symbol),
            bits,
            contains_choice: false,
            may_be_invalid: false,
        })?;
        let boxed: Box<str> = name.into_boxed_str();
        self.symbols.push(SymbolInfo {
            name: Some(boxed.clone()),
            bits,
            expr,
        });
        self.named_symbols.insert(boxed, symbol);
        Ok(expr)
    }

    /// Allocate a fresh, stable unconstrained value.
    pub fn fresh_symbol(&mut self, bits: u16) -> Result<ExprId, ExprError> {
        self.fresh_derived_symbol(bits, false, false)
    }

    /// Allocate a fresh value whose dependencies carry explicit definedness
    /// metadata. Semantic macro-operation projections use this to remain opaque
    /// to primitive matching without losing choice or partial-operation facts.
    pub fn fresh_derived_symbol(
        &mut self,
        bits: u16,
        contains_choice: bool,
        may_be_invalid: bool,
    ) -> Result<ExprId, ExprError> {
        validate_width(bits)?;
        self.ensure_node_capacity()?;
        let symbol = self.next_symbol_id()?;
        let expr = self.intern(ExprNode {
            kind: ExprKind::Symbol(symbol),
            bits,
            contains_choice,
            may_be_invalid,
        })?;
        self.symbols.push(SymbolInfo {
            name: None,
            bits,
            expr,
        });
        Ok(expr)
    }

    /// Materialize one architectural choice observation.
    ///
    /// Separate calls always receive distinct [`ChoiceId`]s, including when the
    /// requests are otherwise identical. The returned expression is a stable
    /// produced value: all of its uses retain that identity.
    pub fn choice(&mut self, request: ChoiceRequest) -> Result<ExprId, ExprError> {
        validate_width(request.bits)?;
        request
            .validate()
            .map_err(|error| ExprError::InvalidChoice { error })?;
        self.ensure_node_capacity()?;
        let id =
            ChoiceId(u32::try_from(self.choices.len()).map_err(|_| ExprError::IdSpaceExhausted)?);
        let spec = request.materialize(id);
        let expr = self.intern(ExprNode {
            kind: ExprKind::Choice(spec),
            bits: request.bits,
            contains_choice: true,
            may_be_invalid: false,
        })?;
        self.choices.push(expr);
        Ok(expr)
    }

    /// Build a binary operation with the operand width inferred from `a`.
    pub fn binary(&mut self, op: BinOp, a: ExprId, b: ExprId) -> Result<ExprId, ExprError> {
        let bits = self.bits(a)?;
        self.binop(op, a, b, bits)
    }

    /// Build an Architectura binary operation.  `bits` is the operand width;
    /// widening multiplies produce `2 * bits`.
    pub fn binop(
        &mut self,
        op: BinOp,
        mut a: ExprId,
        mut b: ExprId,
        bits: u16,
    ) -> Result<ExprId, ExprError> {
        validate_width(bits)?;
        self.expect_width(a, bits, "binary left operand")?;
        self.expect_width(b, bits, "binary right operand")?;

        let result_bits = if is_widening_mul(op) {
            let result = u32::from(bits) * 2;
            if result > u32::from(MAX_EXPR_BITS) {
                return Err(ExprError::ResultTooWide { bits: result });
            }
            result as u16
        } else {
            bits
        };

        if binop_is_commutative(op) && b < a {
            std::mem::swap(&mut a, &mut b);
        }

        let contains_choice = self.contains_choice(a)? || self.contains_choice(b)?;
        self.build(ExprNode {
            kind: ExprKind::Binary { op, a, b },
            bits: result_bits,
            contains_choice,
            may_be_invalid: false,
        })
    }

    /// Build a unary operation with the width inferred from its input.
    pub fn unary(&mut self, op: UnOp, value: ExprId) -> Result<ExprId, ExprError> {
        let bits = self.bits(value)?;
        self.unop(op, value, bits)
    }

    pub fn unop(&mut self, op: UnOp, value: ExprId, bits: u16) -> Result<ExprId, ExprError> {
        validate_width(bits)?;
        self.expect_width(value, bits, "unary operand")?;
        let contains_choice = self.contains_choice(value)?;
        self.build(ExprNode {
            kind: ExprKind::Unary { op, value },
            bits,
            contains_choice,
            may_be_invalid: false,
        })
    }

    /// Build an integer comparison, producing a one-bit expression.
    pub fn compare(
        &mut self,
        mut op: CmpOp,
        mut a: ExprId,
        mut b: ExprId,
    ) -> Result<ExprId, ExprError> {
        let bits = self.bits(a)?;
        self.expect_width(b, bits, "comparison right operand")?;

        if b < a
            && let Some(swapped) = swapped_compare(op)
        {
            op = swapped;
            std::mem::swap(&mut a, &mut b);
        }

        // Every expression, including an architectural choice, denotes one stable produced SSA
        // value at all of its uses, so `x == x` is 1 wherever `x` is defined.
        let contains_choice = self.contains_choice(a)? || self.contains_choice(b)?;
        self.build(ExprNode {
            kind: ExprKind::Compare { op, a, b },
            bits: 1,
            contains_choice,
            may_be_invalid: false,
        })
    }

    pub fn zext(&mut self, value: ExprId, to_bits: u16) -> Result<ExprId, ExprError> {
        self.convert(value, to_bits, Conversion::Zext)
    }

    pub fn sext(&mut self, value: ExprId, to_bits: u16) -> Result<ExprId, ExprError> {
        self.convert(value, to_bits, Conversion::Sext)
    }

    pub fn trunc(&mut self, value: ExprId, to_bits: u16) -> Result<ExprId, ExprError> {
        self.convert(value, to_bits, Conversion::Trunc)
    }

    /// Build `cond ? if_true : if_false` with a strict one-bit condition.
    ///
    /// `select` is strict in all three inputs: it is invalid wherever either arm is, including
    /// an arm the condition does not take, even when the condition is a constant. Proof terms
    /// and counterexamples evaluate it the same way. To guard a partial operation, make its
    /// operand total rather than guarding its result: `x << select(n < w, n, 0)` has a value
    /// for every `n`, `select(n < w, x << n, 0)` none where `n >= w` (`archsem-core`'s vector
    /// variable shifts clamp so).
    pub fn select(
        &mut self,
        cond: ExprId,
        if_true: ExprId,
        if_false: ExprId,
    ) -> Result<ExprId, ExprError> {
        self.expect_width(cond, 1, "select condition")?;
        let bits = self.bits(if_true)?;
        self.expect_width(if_false, bits, "select false arm")?;

        // Strict: a constant condition takes its arm only when the other is always defined
        // (the meaning decides that).
        let contains_choice = self.contains_choice(cond)?
            || self.contains_choice(if_true)?
            || self.contains_choice(if_false)?;
        self.build(ExprNode {
            kind: ExprKind::Select {
                cond,
                if_true,
                if_false,
            },
            bits,
            contains_choice,
            may_be_invalid: false,
        })
    }

    // Projection construction keeps the complete validated invocation contract
    // explicit at this single internal boundary.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn semantic_projection(
        &mut self,
        bits: u16,
        op: SemanticOpId,
        invocation: SemanticInvocationId,
        output: u16,
        args: &[ExprId],
        contains_choice: bool,
        may_be_invalid: bool,
    ) -> Result<ExprId, ExprError> {
        validate_width(bits)?;
        for &argument in args {
            self.node(argument)?;
        }
        self.intern(ExprNode {
            kind: ExprKind::SemanticProjection {
                op,
                invocation,
                output,
                args: args.into(),
            },
            bits,
            contains_choice,
            may_be_invalid,
        })
    }

    /// Simultaneously substitute whole expressions.  Replacement expressions
    /// are not recursively substituted.  Traversal and rebuilding are iterative
    /// and memoized, so deep DAGs neither recurse nor duplicate shared subtrees.
    pub fn substitute(
        &mut self,
        root: ExprId,
        replacements: &HashMap<ExprId, ExprId>,
    ) -> Result<ExprId, ExprError> {
        self.substitute_with_budget(root, replacements, usize::MAX)
    }

    /// Bounded form of [`Self::substitute`]. `max_work_items` counts iterative
    /// enter/exit work-list items, not newly allocated expression nodes.
    pub fn substitute_with_budget(
        &mut self,
        root: ExprId,
        replacements: &HashMap<ExprId, ExprId>,
        max_work_items: usize,
    ) -> Result<ExprId, ExprError> {
        Ok(self.substitute_many_with_budget(&[root], replacements, max_work_items)?[0])
    }

    /// Substitute multiple roots while sharing one traversal memo.
    pub fn substitute_many(
        &mut self,
        roots: &[ExprId],
        replacements: &HashMap<ExprId, ExprId>,
    ) -> Result<Vec<ExprId>, ExprError> {
        self.substitute_many_with_budget(roots, replacements, usize::MAX)
    }

    /// Bounded multi-root substitution with one shared work counter and memo.
    pub fn substitute_many_with_budget(
        &mut self,
        roots: &[ExprId],
        replacements: &HashMap<ExprId, ExprId>,
        max_work_items: usize,
    ) -> Result<Vec<ExprId>, ExprError> {
        for &root in roots {
            self.node(root)?;
        }
        for (&from, &to) in replacements {
            let from_bits = self.bits(from)?;
            let to_bits = self.bits(to)?;
            if from_bits != to_bits {
                return Err(ExprError::WidthMismatch {
                    context: "substitution replacement",
                    expected: from_bits,
                    actual: to_bits,
                });
            }
        }

        let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
        let mut work_items = 0;
        for &root in roots {
            self.substitute_root_iterative(
                root,
                replacements,
                &mut memo,
                &mut work_items,
                max_work_items,
            )?;
        }
        Ok(roots.iter().map(|root| memo[root]).collect())
    }

    /// Convenience wrapper for callers that naturally produce replacement
    /// pairs rather than a `HashMap`.
    pub fn substitute_pairs(
        &mut self,
        root: ExprId,
        replacements: impl IntoIterator<Item = (ExprId, ExprId)>,
    ) -> Result<ExprId, ExprError> {
        let replacements: HashMap<_, _> = replacements.into_iter().collect();
        self.substitute(root, &replacements)
    }

    /// Substitute symbols by identity. Replacement widths remain strict.
    pub fn substitute_symbols(
        &mut self,
        root: ExprId,
        replacements: &HashMap<SymbolId, ExprId>,
    ) -> Result<ExprId, ExprError> {
        let mut expressions = HashMap::with_capacity(replacements.len());
        for (&symbol, &replacement) in replacements {
            let source = self
                .symbol_expr(symbol)
                .ok_or(ExprError::InvalidSymbol { id: symbol })?;
            expressions.insert(source, replacement);
        }
        self.substitute(root, &expressions)
    }

    fn convert(
        &mut self,
        value: ExprId,
        to_bits: u16,
        conversion: Conversion,
    ) -> Result<ExprId, ExprError> {
        validate_width(to_bits)?;
        let from_bits = self.bits(value)?;
        if from_bits == to_bits {
            return Ok(value);
        }
        let direction_valid = match conversion {
            Conversion::Zext | Conversion::Sext => to_bits > from_bits,
            Conversion::Trunc => to_bits < from_bits,
        };
        if !direction_valid {
            return Err(ExprError::InvalidConversion {
                kind: conversion.name(),
                from_bits,
                to_bits,
            });
        }

        let contains_choice = self.contains_choice(value)?;
        let kind = match conversion {
            Conversion::Zext => ExprKind::Zext { value },
            Conversion::Sext => ExprKind::Sext { value },
            Conversion::Trunc => ExprKind::Trunc { value },
        };
        self.build(ExprNode {
            kind,
            bits: to_bits,
            contains_choice,
            may_be_invalid: false,
        })
    }

    fn substitute_root_iterative(
        &mut self,
        root: ExprId,
        replacements: &HashMap<ExprId, ExprId>,
        memo: &mut HashMap<ExprId, ExprId>,
        work_items: &mut usize,
        max_work_items: usize,
    ) -> Result<(), ExprError> {
        #[derive(Clone, Copy)]
        enum Frame {
            Enter(ExprId),
            Exit(ExprId),
        }

        let mut stack = vec![Frame::Enter(root)];
        while let Some(frame) = stack.pop() {
            if *work_items >= max_work_items {
                return Err(ExprError::SubstitutionBudgetExceeded {
                    limit: max_work_items,
                });
            }
            *work_items += 1;
            match frame {
                Frame::Enter(id) => {
                    if memo.contains_key(&id) {
                        continue;
                    }
                    if let Some(&replacement) = replacements.get(&id) {
                        memo.insert(id, replacement);
                        continue;
                    }
                    let inputs = self.node(id)?.inputs();
                    if inputs.is_empty() {
                        memo.insert(id, id);
                        continue;
                    }
                    stack.push(Frame::Exit(id));
                    for input in inputs.into_iter().rev() {
                        if !memo.contains_key(&input) {
                            stack.push(Frame::Enter(input));
                        }
                    }
                }
                Frame::Exit(id) => {
                    let new_inputs: Vec<_> = self
                        .node(id)?
                        .inputs()
                        .iter()
                        .map(|input| memo[input])
                        .collect();
                    let rebuilt = self.rebuild(id, &new_inputs)?;
                    memo.insert(id, rebuilt);
                }
            }
        }
        Ok(())
    }

    /// `id`'s operation over `inputs` in place of its own (`id` itself when they are the same).
    pub(crate) fn rebuild(&mut self, id: ExprId, inputs: &[ExprId]) -> Result<ExprId, ExprError> {
        let node = self.node(id)?.clone();
        if node.inputs() == inputs {
            return Ok(id);
        }
        Ok(match node.kind {
            ExprKind::Constant(_) | ExprKind::Symbol(_) | ExprKind::Choice(_) => id,
            ExprKind::Binary { op, a, .. } => {
                let operand_bits = self.bits(a)?;
                self.binop(op, inputs[0], inputs[1], operand_bits)?
            }
            ExprKind::Unary { op, .. } => self.unop(op, inputs[0], node.bits)?,
            ExprKind::Compare { op, .. } => self.compare(op, inputs[0], inputs[1])?,
            ExprKind::Zext { .. } => self.zext(inputs[0], node.bits)?,
            ExprKind::Sext { .. } => self.sext(inputs[0], node.bits)?,
            ExprKind::Trunc { .. } => self.trunc(inputs[0], node.bits)?,
            ExprKind::Select { .. } => self.select(inputs[0], inputs[1], inputs[2])?,
            ExprKind::SemanticProjection {
                op,
                invocation,
                output,
                ..
            } => self.semantic_projection(
                node.bits,
                op,
                invocation,
                output,
                inputs,
                node.contains_choice,
                node.may_be_invalid,
            )?,
        })
    }

    fn expect_width(
        &self,
        id: ExprId,
        expected: u16,
        context: &'static str,
    ) -> Result<(), ExprError> {
        let actual = self.bits(id)?;
        if actual != expected {
            return Err(ExprError::WidthMismatch {
                context,
                expected,
                actual,
            });
        }
        Ok(())
    }

    fn next_symbol_id(&self) -> Result<SymbolId, ExprError> {
        u32::try_from(self.symbols.len())
            .map(SymbolId)
            .map_err(|_| ExprError::IdSpaceExhausted)
    }

    fn ensure_node_capacity(&self) -> Result<(), ExprError> {
        if self.nodes.len() >= self.node_budget {
            Err(ExprError::NodeBudgetExceeded {
                limit: self.node_budget,
            })
        } else if self.nodes.len() > u32::MAX as usize {
            Err(ExprError::IdSpaceExhausted)
        } else {
            Ok(())
        }
    }

    /// The node `node` means: a constant when it means one, else the operand (or operand of an
    /// operand) with its meaning, else `node` itself, interned. `node.may_be_invalid` is derived
    /// from the meaning.
    ///
    /// A node is not merged with an unrelated node that happens to mean the same: that would
    /// make the spelling a caller builds depend on what the arena already holds, so a rewrite
    /// into an equal form (`~x` as `-x - 1`) would silently return the node it rewrote.
    fn build(&mut self, mut node: ExprNode) -> Result<ExprId, ExprError> {
        let base = &self.base;
        let sh = self.shadow.get_mut();
        let Some(m) = sh.translate(&node, None, |_, c| base.get(c.index()).cloned(), false)? else {
            return self.intern(node);
        };
        let m = sh.normalized(m)?;
        if m.invalid.is_none()
            && let Some(v) = m.value.constant_limbs(&sh.cx)?
        {
            return self.constant(&v, node.bits);
        }
        if let Some(part) = self.part_meaning(&node.kind, &m) {
            return Ok(part);
        }
        node.may_be_invalid = m.invalid.is_some();
        self.intern_meaning(node, Some(m))
    }

    /// The operand of `kind`, or else an operand of one of its operands, whose meaning is `m`
    /// (`x + 0`, `select(c, x, x)`; `!!x`, `trunc(zext(x))`).
    fn part_meaning(&self, kind: &ExprKind, m: &Meaning) -> Option<ExprId> {
        let means = |id: &ExprId| self.base.get(id.index()) == Some(m);
        let operands = kind.inputs();
        operands.iter().copied().find(means).or_else(|| {
            operands
                .iter()
                .filter_map(|&c| self.get(c))
                .find_map(|c| c.kind.inputs().into_iter().find(means))
        })
    }

    fn intern(&mut self, node: ExprNode) -> Result<ExprId, ExprError> {
        self.intern_meaning(node, None)
    }

    /// Intern `node` structurally, with its meaning (translated here when not given).
    fn intern_meaning(
        &mut self,
        node: ExprNode,
        meaning: Option<Meaning>,
    ) -> Result<ExprId, ExprError> {
        if let Some(&existing) = self.interner.get(&node) {
            return Ok(existing);
        }
        self.ensure_node_capacity()?;
        let id = ExprId(u32::try_from(self.nodes.len()).map_err(|_| ExprError::IdSpaceExhausted)?);
        let m = match meaning {
            Some(m) => m,
            None if !matches!(node.kind, ExprKind::Constant(_)) => {
                let base = &self.base;
                let sh = self.shadow.get_mut();
                let m = sh
                    .translate(&node, Some(id), |_, c| base.get(c.index()).cloned(), false)?
                    .ok_or_else(|| ExprError::Semantics {
                        message: "a node without a meaning".into(),
                    })?;
                let m = sh.normalized(m)?;
                if let Some(value) = m.value.scalar() {
                    self.named.insert(value, id);
                }
                m
            }
            None => {
                let base = &self.base;
                let sh = self.shadow.get_mut();
                let m = sh
                    .translate(&node, Some(id), |_, c| base.get(c.index()).cloned(), false)?
                    .ok_or_else(|| ExprError::Semantics {
                        message: "a node without a meaning".into(),
                    })?;
                sh.normalized(m)?
            }
        };
        self.nodes.push(node.clone());
        self.interner.insert(node, id);
        self.base.push(m.clone());
        self.by_meaning.entry(m).or_insert(id);
        Ok(id)
    }
}

#[derive(Clone, Copy)]
enum Conversion {
    Zext,
    Sext,
    Trunc,
}

impl Conversion {
    const fn name(self) -> &'static str {
        match self {
            Self::Zext => "zero-extension",
            Self::Sext => "sign-extension",
            Self::Trunc => "truncation",
        }
    }
}

fn validate_width(bits: u16) -> Result<(), ExprError> {
    if (1..=MAX_EXPR_BITS).contains(&bits) {
        Ok(())
    } else {
        Err(ExprError::InvalidWidth { bits })
    }
}

fn limb_count(bits: u16) -> usize {
    usize::from(bits).div_ceil(64)
}

const fn high_mask(bits: u16) -> u64 {
    let remainder = bits % 64;
    if remainder == 0 {
        u64::MAX
    } else {
        (1u64 << remainder) - 1
    }
}

pub(super) fn canonical_limbs(input: &[u64], bits: u16) -> Vec<u64> {
    let mut output = vec![0; limb_count(bits)];
    let copied = output.len().min(input.len());
    output[..copied].copy_from_slice(&input[..copied]);
    if let Some(high) = output.last_mut() {
        *high &= high_mask(bits);
    }
    output
}

pub(super) fn limbs_are_canonical(limbs: &[u64], bits: u16) -> bool {
    limbs.len() == limb_count(bits)
        && limbs
            .last()
            .is_some_and(|high| high & !high_mask(bits) == 0)
}

fn is_widening_mul(op: BinOp) -> bool {
    matches!(op, BinOp::MulWideU | BinOp::MulWideS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::{
        evaluate_binop, evaluate_compare, evaluate_unop, ExactBitVec, ExactEval,
    };

    #[test]
    fn constants_are_canonical_and_hash_consed() {
        let mut arena = ExprArena::new(16);
        let a = arena.constant(&[u64::MAX, u64::MAX, 7], 65).unwrap();
        let b = arena.constant(&[u64::MAX, 1], 65).unwrap();
        assert_eq!(a, b);
        assert_eq!(arena.as_constant(a), Some(&[u64::MAX, 1][..]));
        assert_eq!(arena.bits(a).unwrap(), 65);
        assert_eq!(arena.len(), 1, "an interner hit must not consume budget");

        let zero = arena.zero(512).unwrap();
        assert_eq!(arena.as_constant(zero).unwrap().len(), 8);
        assert!(arena.is_zero(zero).unwrap());
        assert!(matches!(
            arena.zero(0),
            Err(ExprError::InvalidWidth { bits: 0 })
        ));
        assert!(matches!(
            arena.zero(MAX_EXPR_BITS + 1),
            Err(ExprError::InvalidWidth { bits }) if bits == MAX_EXPR_BITS + 1
        ));
    }

    #[test]
    fn symbols_and_architectural_choices_have_distinct_contracts() {
        let mut arena = ExprArena::new(32);
        let named = arena.named_symbol("rax.entry", 64).unwrap();
        assert_eq!(named, arena.named_symbol("rax.entry", 64).unwrap());
        assert_eq!(
            arena.symbol_name(arena.symbol_id(named).unwrap().unwrap()),
            Some("rax.entry")
        );
        assert!(matches!(
            arena.named_symbol("rax.entry", 32),
            Err(ExprError::SymbolWidthMismatch { .. })
        ));

        let fresh_a = arena.fresh_symbol(64).unwrap();
        let fresh_b = arena.fresh_symbol(64).unwrap();
        assert_ne!(fresh_a, fresh_b);

        let request = architectura_core::ChoiceTemplate::unspecified().resolve(64);
        let choice_a = arena.choice(request).unwrap();
        let choice_b = arena.choice(request).unwrap();
        assert_ne!(choice_a, choice_b);
        assert_eq!(arena.symbol_id(choice_a).unwrap(), None);
        assert!(arena.contains_choice(choice_a).unwrap());
        let spec_a = arena.choice_spec(choice_a).unwrap().unwrap();
        let spec_b = arena.choice_spec(choice_b).unwrap().unwrap();
        assert_eq!(spec_a.request, request);
        assert_eq!(spec_a.id, ChoiceId(0));
        assert_eq!(spec_b.id, ChoiceId(1));
        assert_eq!(arena.choice_expr(spec_a.id), Some(choice_a));
        assert_eq!(arena.choice_count(), 2);
    }

    #[test]
    fn one_produced_choice_is_stable_at_all_uses() {
        let mut arena = ExprArena::new(64);
        let choice = arena
            .choice(architectura_core::ChoiceTemplate::unspecified().resolve(8))
            .unwrap();
        let paired = arena.binary(BinOp::Add, choice, choice).unwrap();
        let paired_again = arena.binary(BinOp::Add, choice, choice).unwrap();
        let ExprKind::Binary { a, b, .. } = arena.kind(paired).unwrap() else {
            panic!("choice expression was not binary");
        };

        assert_eq!(*a, choice);
        assert_eq!(*b, choice);
        assert_eq!(paired, paired_again, "stable uses may be hash-consed");
        assert!(arena.contains_choice(paired).unwrap());

        let equal = arena.compare(CmpOp::Eq, choice, choice).unwrap();
        assert_eq!(arena.constant_u64(equal).unwrap(), Some(1));
    }

    #[test]
    fn invalid_choice_metadata_is_rejected_without_allocating() {
        let mut arena = ExprArena::new(8);
        let request = architectura_core::ChoiceTemplate::new(
            architectura_core::ChoiceKind::ImplementationDefined,
            architectura_core::ChoiceScope::MachineProfile,
            None,
            architectura_core::ChoiceDomain::Any,
        )
        .resolve(8);

        assert!(matches!(
            arena.choice(request),
            Err(ExprError::InvalidChoice {
                error: ChoiceValidationError::MissingCorrelationKey
            })
        ));
        assert_eq!(arena.choice_count(), 0);
        assert!(arena.is_empty());
    }

    #[test]
    fn operations_are_width_strict_and_widening_is_explicit() {
        let mut arena = ExprArena::new(64);
        let a = arena.named_symbol("a", 64).unwrap();
        let b = arena.named_symbol("b", 64).unwrap();
        let narrow = arena.named_symbol("n", 32).unwrap();
        let sum = arena.binary(BinOp::Add, a, b).unwrap();
        assert_eq!(arena.bits(sum).unwrap(), 64);
        assert_eq!(sum, arena.binary(BinOp::Add, a, b).unwrap());
        assert!(matches!(
            arena.binary(BinOp::Add, a, narrow),
            Err(ExprError::WidthMismatch { .. })
        ));

        let wide = arena.binop(BinOp::MulWideU, a, b, 64).unwrap();
        assert_eq!(arena.bits(wide).unwrap(), 128);
        let huge = arena.named_symbol("huge", MAX_EXPR_BITS).unwrap();
        assert!(matches!(
            arena.binary(BinOp::MulWideS, huge, huge),
            Err(ExprError::ResultTooWide { bits }) if bits == 2 * u32::from(MAX_EXPR_BITS)
        ));
    }

    #[test]
    fn bitwise_constants_and_comparisons_fold_at_wide_widths() {
        let mut arena = ExprArena::new(64);
        let left = arena.constant(&[0xf0, 1], 65).unwrap();
        let right = arena.constant(&[0x5a, 1], 65).unwrap();
        let and = arena.binary(BinOp::And, left, right).unwrap();
        let xnor = arena.binary(BinOp::Xnor, left, right).unwrap();
        assert_eq!(arena.as_constant(and), Some(&[0x50, 1][..]));
        assert_eq!(arena.as_constant(xnor), Some(&[!(0xf0 ^ 0x5a), 1][..]));

        let minus_one = arena.constant(&[u64::MAX, 1], 65).unwrap();
        let zero = arena.zero(65).unwrap();
        let signed_less = arena.compare(CmpOp::SLt, minus_one, zero).unwrap();
        let unsigned_less = arena.compare(CmpOp::ULt, minus_one, zero).unwrap();
        assert_eq!(arena.constant_u64(signed_less).unwrap(), Some(1));
        assert_eq!(arena.constant_u64(unsigned_less).unwrap(), Some(0));
    }

    #[test]
    fn shared_exact_evaluator_drives_exhaustive_small_folds() {
        const BINOPS: &[BinOp] = &[
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::UDiv,
            BinOp::SDiv,
            BinOp::URem,
            BinOp::SRem,
            BinOp::And,
            BinOp::Or,
            BinOp::Xor,
            BinOp::AndNot,
            BinOp::OrNot,
            BinOp::Xnor,
            BinOp::Shl,
            BinOp::LShr,
            BinOp::AShr,
            BinOp::Rol,
            BinOp::Ror,
            BinOp::AddSatS,
            BinOp::AddSatU,
            BinOp::SubSatS,
            BinOp::SubSatU,
            BinOp::MulWideU,
            BinOp::MulWideS,
        ];
        const UNOPS: &[UnOp] = &[
            UnOp::Not,
            UnOp::Neg,
            UnOp::Popcnt,
            UnOp::Clz,
            UnOp::Ctz,
            UnOp::Bswap,
            UnOp::BitReverse,
        ];
        const CMPOPS: &[CmpOp] = &[
            CmpOp::Eq,
            CmpOp::Ne,
            CmpOp::ULt,
            CmpOp::ULe,
            CmpOp::UGt,
            CmpOp::UGe,
            CmpOp::SLt,
            CmpOp::SLe,
            CmpOp::SGt,
            CmpOp::SGe,
        ];

        for bits in 1..=8_u16 {
            let mut arena = ExprArena::new(500_000);
            let values: Vec<_> = (0..(1_u16 << bits))
                .map(|value| arena.imm(u64::from(value), bits).unwrap())
                .collect();
            for (raw, &expr) in values.iter().enumerate() {
                let input = ExactBitVec::from_u64(bits, raw as u64).unwrap();
                for &op in UNOPS {
                    let expected = evaluate_unop(op, input).unwrap();
                    let actual = arena.unary(op, expr).unwrap();
                    assert_exact_eval(&arena, actual, expected);
                }
            }
            for (left_raw, &left_expr) in values.iter().enumerate() {
                let left = ExactBitVec::from_u64(bits, left_raw as u64).unwrap();
                for (right_raw, &right_expr) in values.iter().enumerate() {
                    let right = ExactBitVec::from_u64(bits, right_raw as u64).unwrap();
                    for &op in BINOPS {
                        let expected = evaluate_binop(op, left, right).unwrap();
                        let actual = arena.binop(op, left_expr, right_expr, bits).unwrap();
                        assert_exact_eval(&arena, actual, expected);
                    }
                    for &op in CMPOPS {
                        let expected = evaluate_compare(op, left, right).unwrap();
                        let actual = arena.compare(op, left_expr, right_expr).unwrap();
                        assert_exact_eval(&arena, actual, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn randomized_wide_folds_match_the_shared_evaluator() {
        let mut seed = 0xa076_1d64_78bd_642f_u64;
        let mut arena = ExprArena::new(100_000);
        for bits in [65_u16, 127, 128, 255, 256, 511, 512] {
            for _ in 0..64 {
                let mut left_limbs = [0_u64; 8];
                let mut right_limbs = [0_u64; 8];
                for limb in left_limbs.iter_mut().chain(&mut right_limbs) {
                    seed ^= seed << 7;
                    seed ^= seed >> 9;
                    seed ^= seed << 8;
                    *limb = seed;
                }
                let left = ExactBitVec::new(bits, &left_limbs).unwrap();
                let right = ExactBitVec::new(bits, &right_limbs).unwrap();
                let left_expr = arena.constant(left.limbs(), bits).unwrap();
                let right_expr = arena.constant(right.limbs(), bits).unwrap();

                for op in [
                    BinOp::Add,
                    BinOp::Sub,
                    BinOp::Mul,
                    BinOp::AndNot,
                    BinOp::OrNot,
                    BinOp::Xnor,
                    BinOp::AddSatS,
                    BinOp::SubSatU,
                ] {
                    let expected = evaluate_binop(op, left, right).unwrap();
                    let actual = arena.binop(op, left_expr, right_expr, bits).unwrap();
                    assert_exact_eval(&arena, actual, expected);
                }
                for op in [
                    UnOp::Not,
                    UnOp::Neg,
                    UnOp::Popcnt,
                    UnOp::Clz,
                    UnOp::Ctz,
                    UnOp::BitReverse,
                ] {
                    let expected = evaluate_unop(op, left).unwrap();
                    let actual = arena.unary(op, left_expr).unwrap();
                    assert_exact_eval(&arena, actual, expected);
                }
                for op in [CmpOp::Eq, CmpOp::ULt, CmpOp::SLt] {
                    let expected = evaluate_compare(op, left, right).unwrap();
                    let actual = arena.compare(op, left_expr, right_expr).unwrap();
                    assert_exact_eval(&arena, actual, expected);
                }
            }
        }
    }

    fn assert_exact_eval(arena: &ExprArena, actual: ExprId, expected: ExactEval) {
        match expected {
            ExactEval::Value(expected) => {
                assert_eq!(arena.bits(actual).unwrap(), expected.bits());
                assert_eq!(arena.as_constant(actual), Some(expected.limbs()));
                assert!(!arena.may_be_invalid(actual).unwrap());
            }
            ExactEval::Invalid(_) => {
                assert!(arena.as_constant(actual).is_none());
                assert!(arena.may_be_invalid(actual).unwrap());
            }
            _ => panic!("unexpected exact evaluator extension"),
        }
    }

    #[test]
    fn conversions_fold_constants_and_reject_wrong_directions() {
        let mut arena = ExprArena::new(64);
        let neg = arena.imm(0x80, 8).unwrap();
        let sext = arena.sext(neg, 130).unwrap();
        assert_eq!(
            arena.as_constant(sext),
            Some(&[u64::MAX - 0x7f, u64::MAX, 3][..])
        );
        let trunc = arena.trunc(sext, 7).unwrap();
        assert_eq!(arena.constant_u64(trunc).unwrap(), Some(0));
        assert_eq!(arena.zext(trunc, 7).unwrap(), trunc);
        assert!(matches!(
            arena.zext(sext, 64),
            Err(ExprError::InvalidConversion { .. })
        ));
        assert!(matches!(
            arena.trunc(neg, 16),
            Err(ExprError::InvalidConversion { .. })
        ));
    }

    #[test]
    fn select_is_ternary_and_choice_stable() {
        let mut arena = ExprArena::new(64);
        let cond = arena.named_symbol("cond", 1).unwrap();
        let t = arena.named_symbol("t", 32).unwrap();
        let f = arena.named_symbol("f", 32).unwrap();
        let select = arena.select(cond, t, f).unwrap();
        assert!(matches!(
            arena.kind(select).unwrap(),
            ExprKind::Select {
                cond: c,
                if_true,
                if_false
            } if *c == cond && *if_true == t && *if_false == f
        ));
        assert_eq!(arena.select(cond, t, t).unwrap(), t);

        let choice = arena
            .choice(architectura_core::ChoiceTemplate::unspecified().resolve(32))
            .unwrap();
        assert_eq!(arena.select(cond, choice, choice).unwrap(), choice);

        let bad_cond = arena.named_symbol("bad", 8).unwrap();
        assert!(matches!(
            arena.select(bad_cond, t, f),
            Err(ExprError::WidthMismatch { .. })
        ));
    }

    #[test]
    fn reflexive_rules_and_cse_apply_to_stable_choices() {
        let mut arena = ExprArena::new(64);
        let stable = arena.named_symbol("stable", 8).unwrap();
        let stable_eq = arena.compare(CmpOp::Eq, stable, stable).unwrap();
        assert_eq!(arena.constant_u64(stable_eq).unwrap(), Some(1));

        let choice = arena
            .choice(architectura_core::ChoiceTemplate::unspecified().resolve(8))
            .unwrap();
        let choice_eq = arena.compare(CmpOp::Eq, choice, choice).unwrap();
        assert_eq!(arena.constant_u64(choice_eq).unwrap(), Some(1));

        let sum_a = arena.binary(BinOp::Add, choice, stable).unwrap();
        let sum_b = arena.binary(BinOp::Add, choice, stable).unwrap();
        assert_eq!(sum_a, sum_b);
        assert!(arena.contains_choice(sum_a).unwrap());
    }

    #[test]
    fn canonicalization_and_reflexive_folds_preserve_definedness() {
        let mut arena = ExprArena::new(64);
        let a = arena.named_symbol("a", 8).unwrap();
        let b = arena.named_symbol("b", 8).unwrap();
        let commuted = arena.binary(BinOp::Add, b, a).unwrap();
        assert!(matches!(
            arena.kind(commuted).unwrap(),
            ExprKind::Binary { a: left, b: right, .. } if *left == a && *right == b
        ));

        let reversed_compare = arena.compare(CmpOp::UGt, b, a).unwrap();
        assert!(matches!(
            arena.kind(reversed_compare).unwrap(),
            ExprKind::Compare { op: CmpOp::ULt, a: left, b: right }
                if *left == a && *right == b
        ));

        let zero = arena.zero(8).unwrap();
        let partial = arena.binary(BinOp::UDiv, a, zero).unwrap();
        assert!(arena.may_be_invalid(partial).unwrap());
        let reflexive = arena.compare(CmpOp::Eq, partial, partial).unwrap();
        assert!(matches!(
            arena.kind(reflexive).unwrap(),
            ExprKind::Compare { .. }
        ));
        assert!(arena.may_be_invalid(reflexive).unwrap());

        let condition_input = arena.named_symbol("condition.input", 1).unwrap();
        let condition_zero = arena.zero(1).unwrap();
        let partial_condition = arena
            .binary(BinOp::UDiv, condition_input, condition_zero)
            .unwrap();
        let same_arm = arena.named_symbol("same.arm", 8).unwrap();
        let selected = arena.select(partial_condition, same_arm, same_arm).unwrap();
        assert!(matches!(
            arena.kind(selected).unwrap(),
            ExprKind::Select { .. }
        ));
        assert!(arena.may_be_invalid(selected).unwrap());
    }

    #[test]
    fn node_budget_is_hard_but_interner_hits_are_free() {
        let mut arena = ExprArena::new(2);
        let a = arena.named_symbol("a", 8).unwrap();
        assert_eq!(a, arena.named_symbol("a", 8).unwrap());
        let one = arena.one(8).unwrap();
        assert_eq!(one, arena.one(8).unwrap());
        assert!(matches!(
            arena.binary(BinOp::Add, a, one),
            Err(ExprError::NodeBudgetExceeded { limit: 2 })
        ));
        assert!(matches!(
            arena.fresh_symbol(8),
            Err(ExprError::NodeBudgetExceeded { limit: 2 })
        ));
        assert_eq!(arena.len(), 2);
    }

    /// Whatever means a constant is that constant, and whatever means one of its operands (or
    /// one of theirs) is that operand.
    #[test]
    fn a_node_that_means_part_of_itself_is_that_part() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let zero = arena.zero(32).unwrap();
        assert_eq!(arena.binary(BinOp::Add, x, zero).unwrap(), x);
        let sum = arena.binary(BinOp::Add, x, y).unwrap();
        assert_eq!(arena.binary(BinOp::Add, y, x).unwrap(), sum);
        let cancelled = arena.binary(BinOp::Xor, sum, sum).unwrap();
        assert!(arena.is_zero(cancelled).unwrap());
        let not = arena.unary(UnOp::Not, sum).unwrap();
        assert_eq!(arena.unary(UnOp::Not, not).unwrap(), sum);
        let wide = arena.zext(x, 64).unwrap();
        assert_eq!(arena.trunc(wide, 32).unwrap(), x);
        let c = arena.compare(CmpOp::ULt, x, y).unwrap();
        assert_eq!(arena.select(c, sum, sum).unwrap(), sum);
    }

    /// Two spellings of one meaning are two nodes: a caller that rewrites by shape gets the shape
    /// it built, not whichever equal node the arena already held. `x - c` used to be an existing
    /// `x + (-c)`, `0 - x` an existing `-x` and `x ^ -1` an existing `!x`, so a consumer's
    /// normalizer saw its rewrites come back as the nodes they rewrote.
    #[test]
    fn an_equal_spelling_is_its_own_node() {
        let mut arena = ExprArena::default();
        let sp = arena.named_symbol("sp", 64).unwrap();
        let imm = |arena: &mut ExprArena, v: u64| arena.imm(v, 64).unwrap();
        // (0xe598 - 0x4f*sp) - 0x50*!(sp - 0x2e8), an obfuscated `sp - 0x298`.
        let k = imm(&mut arena, 0x4f);
        let scaled = arena.binary(BinOp::Mul, sp, k).unwrap();
        let c = imm(&mut arena, 0xe598);
        let left = arena.binary(BinOp::Sub, c, scaled).unwrap();
        let c = imm(&mut arena, 0x2e8);
        let inner = arena.binary(BinOp::Sub, sp, c).unwrap();
        let not = arena.unary(UnOp::Not, inner).unwrap();
        let k = imm(&mut arena, 0x50);
        let right = arena.binary(BinOp::Mul, k, not).unwrap();
        let root = arena.binary(BinOp::Sub, left, right).unwrap();
        let simplified = arena.simplify(root).unwrap();
        let minus = imm(&mut arena, 0x298_u64.wrapping_neg());
        assert_eq!(
            arena.view(simplified).unwrap(),
            ExprView::Binary {
                op: BinOp::Add,
                a: sp,
                b: minus
            }
        );

        // Spelled as a subtraction, it is that subtraction.
        let c = imm(&mut arena, 0x298);
        let subtracted = arena.binary(BinOp::Sub, sp, c).unwrap();
        assert_eq!(
            arena.view(subtracted).unwrap(),
            ExprView::Binary {
                op: BinOp::Sub,
                a: sp,
                b: c
            }
        );
        let ones = imm(&mut arena, u64::MAX);
        let flipped = arena.binary(BinOp::Xor, inner, ones).unwrap();
        let neg = arena.unary(UnOp::Neg, inner).unwrap();
        let zero = arena.zero(64).unwrap();
        let from_zero = arena.binary(BinOp::Sub, zero, inner).unwrap();
        for (spelled, existing) in [(subtracted, simplified), (flipped, not), (from_zero, neg)] {
            assert_eq!(
                arena.base_meaning(spelled).unwrap(),
                arena.base_meaning(existing).unwrap(),
                "bitwright reads both spellings as one meaning"
            );
            assert_ne!(spelled, existing);
        }
        // Building a spelling again is still that node.
        assert_eq!(arena.binary(BinOp::Sub, sp, c).unwrap(), subtracted);
    }

    /// `select` is strict: an invalid arm makes it invalid even where the condition does not take
    /// it, a constant condition included. A guarded partial operation is made total by clamping
    /// its operand, as `archsem-core`'s vector variable shifts are.
    #[test]
    fn a_guard_does_not_define_an_invalid_arm() {
        let mut arena = ExprArena::default();
        let x = arena.imm(0x1234_5678, 32).unwrap();
        let width = arena.imm(32, 32).unwrap();
        let zero = arena.zero(32).unwrap();
        let count = arena.imm(240, 32).unwrap();
        let in_range = arena.compare(CmpOp::ULt, count, width).unwrap();
        assert_eq!(arena.constant_u64(in_range).unwrap(), Some(0));
        let shifted = arena.binary(BinOp::Shl, x, count).unwrap();
        let guarded = arena.select(in_range, shifted, zero).unwrap();
        assert_eq!(arena.constant_limbs(guarded).unwrap(), None);
        assert!(arena.may_be_invalid(guarded).unwrap());

        let safe = arena.select(in_range, count, zero).unwrap();
        let shifted = arena.binary(BinOp::Shl, x, safe).unwrap();
        let clamped = arena.select(in_range, shifted, zero).unwrap();
        assert_eq!(arena.constant_u64(clamped).unwrap(), Some(0));
    }

    /// Folding never loses definedness: a value that ignores an invalid input still carries it.
    #[test]
    fn folding_keeps_what_may_be_invalid() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 16).unwrap();
        let y = arena.named_symbol("y", 16).unwrap();
        let zero = arena.zero(16).unwrap();
        let quotient = arena.binary(BinOp::UDiv, x, y).unwrap();
        assert!(arena.may_be_invalid(quotient).unwrap());
        let product = arena.binary(BinOp::Mul, quotient, zero).unwrap();
        assert_eq!(arena.constant_limbs(product).unwrap(), None);
        assert!(arena.may_be_invalid(product).unwrap());
        assert!(matches!(
            arena.view(product).unwrap(),
            ExprView::Binary { op: BinOp::Mul, .. }
        ));
        let same = arena.binary(BinOp::Xor, quotient, quotient).unwrap();
        assert!(arena.may_be_invalid(same).unwrap());

        // A derived symbol of unknown definedness is not a constant's equal either.
        let derived = arena.fresh_derived_symbol(16, false, true).unwrap();
        let cancelled = arena.binary(BinOp::Sub, derived, derived).unwrap();
        assert_eq!(arena.constant_limbs(cancelled).unwrap(), None);
        assert!(arena.may_be_invalid(cancelled).unwrap());

        // A constant division by zero is invalid, not all ones.
        let one = arena.one(16).unwrap();
        let by_zero = arena.binary(BinOp::UDiv, one, zero).unwrap();
        assert_eq!(arena.constant_limbs(by_zero).unwrap(), None);
        assert!(arena.may_be_invalid(by_zero).unwrap());
        // A constant division by a nonzero constant folds.
        let two = arena.imm(2, 16).unwrap();
        let six = arena.imm(6, 16).unwrap();
        let three = arena.binary(BinOp::UDiv, six, two).unwrap();
        assert_eq!(arena.constant_u64(three).unwrap(), Some(3));
    }

    #[test]
    fn substitution_is_simultaneous_memoized_and_choice_preserving() {
        let mut arena = ExprArena::new(128);
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let shared = arena.binary(BinOp::Add, x, y).unwrap();
        let root = arena.binary(BinOp::Add, shared, shared).unwrap();
        let replacement = arena.named_symbol("replacement", 32).unwrap();
        let mut replacements = HashMap::new();
        replacements.insert(x, replacement);
        let rebuilt = arena.substitute(root, &replacements).unwrap();
        let ExprKind::Binary { a, b, .. } = arena.kind(rebuilt).unwrap() else {
            panic!("root was not rebuilt as a binary expression");
        };
        assert_eq!(a, b, "the shared child must be rebuilt once");

        let choice = arena
            .choice(architectura_core::ChoiceTemplate::unspecified().resolve(32))
            .unwrap();
        replacements.insert(x, choice);
        let with_choice = arena.substitute(root, &replacements).unwrap();
        assert!(arena.contains_choice(with_choice).unwrap());

        let narrow = arena.fresh_symbol(8).unwrap();
        replacements.insert(x, narrow);
        assert!(matches!(
            arena.substitute(root, &replacements),
            Err(ExprError::WidthMismatch {
                context: "substitution replacement",
                ..
            })
        ));
    }

    #[test]
    fn substitution_work_budget_is_independent_of_the_node_budget() {
        let mut arena = ExprArena::new(32);
        let source = arena.named_symbol("source", 8).unwrap();
        let replacement = arena.imm(7, 8).unwrap();
        let replacements = HashMap::from([(source, replacement)]);
        let nodes_before = arena.len();

        assert_eq!(
            arena.substitute_with_budget(source, &replacements, 0),
            Err(ExprError::SubstitutionBudgetExceeded { limit: 0 })
        );
        assert_eq!(arena.len(), nodes_before);
        assert!(arena.remaining_node_budget() > 0);
    }

    #[test]
    fn deep_substitution_is_iterative() {
        const DEPTH: usize = 20_000;
        let mut arena = ExprArena::new(DEPTH * 3 + 16);
        let root_symbol = arena.named_symbol("deep.root", 64).unwrap();
        let mut root = root_symbol;
        for _ in 0..DEPTH {
            root = arena.unary(UnOp::Not, root).unwrap();
        }
        let replacement = arena.named_symbol("deep.replacement", 64).unwrap();
        let replaced = arena
            .substitute_pairs(root, [(root_symbol, replacement)])
            .unwrap();
        assert_ne!(root, replaced);
        assert_eq!(arena.bits(replaced).unwrap(), 64);
    }

    #[test]
    fn deep_choice_dag_retains_identity_during_substitution() {
        const DEPTH: usize = 20_000;
        let mut arena = ExprArena::new(DEPTH * 2 + 4);
        let choice = arena
            .choice(architectura_core::ChoiceTemplate::unspecified().resolve(64))
            .unwrap();
        let mut root = choice;
        for _ in 0..DEPTH {
            root = arena.unary(UnOp::Not, root).unwrap();
        }

        let rebuilt = arena.substitute(root, &HashMap::new()).unwrap();
        assert_eq!(rebuilt, root);
        assert!(arena.contains_choice(rebuilt).unwrap());
        assert_eq!(arena.choice_expr(ChoiceId(0)), Some(choice));
    }

    #[test]
    fn invalid_ids_are_reported_without_panics() {
        let mut arena = ExprArena::new(8);
        let invalid = ExprId(99);
        assert!(matches!(
            arena.bits(invalid),
            Err(ExprError::InvalidExpr { id }) if id == invalid
        ));
        let valid = arena.zero(8).unwrap();
        assert!(matches!(
            arena.binary(BinOp::Add, valid, invalid),
            Err(ExprError::InvalidExpr { id }) if id == invalid
        ));
    }
}
