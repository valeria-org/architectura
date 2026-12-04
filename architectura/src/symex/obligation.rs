//! Stable, solver-neutral symbolic terms and proof obligations.
//!
//! `ExprId` and `ExprKind` remain implementation details of one symbolic
//! program. This module projects only the reachable DAG into deterministic
//! topological names (`t0`, `t1`, ...), retains sharing, and exposes typed path
//! roots and execution events to consumers and serializers.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use crate::ir::SsaTarget;
use architectura_core::{
    binop_may_be_invalid, unop_may_be_invalid, AddressSpaceResolution, AtomicOp, BinOp, ChoiceKey,
    ChoiceKind, ChoiceScope, CmpOp, ExactBitVec, FalseGuardEffect, FalseLoadValue, FaultClass,
    FaultKind, FaultTrigger, FenceRequest, GuardPolicy, MemoryAccessRequest, MemoryEventContract,
    MemoryEventKind, RegisterId, ResourceLimits, SemanticFidelity, TransferMask, TransferMaskUnit,
    UnOp, MAX_EXACT_BITS,
};

use crate::symex::expr::ExprKind;
use crate::symex::fidelity::neutral_exact;
use crate::symex::{
    EventVisibility, ExprArena, ExprError, ExprId, ExpressionOperator, ExpressionOperatorCount,
    ExpressionProvenance, PathExit, PathResult, SymbolId, SymbolicEventOutcome,
    SymbolicExecutionEvent, SymbolicFidelity, SymbolicMemoryOperation, SymbolicOrigin,
    SymbolicProgram, SymbolicProvenance, SymbolicTarget, UnsupportedReason, MAX_EXPR_BITS,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

pub const PROOF_OBLIGATION_ARTIFACT_SCHEMA: &str = "archsem.symex-proof-obligation";
pub const PROOF_OBLIGATION_ARTIFACT_VERSION: ProofObligationArtifactVersion =
    ProofObligationArtifactVersion { major: 2, minor: 0 };

/// Version of the owned proof-obligation wire schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofObligationArtifactVersion {
    pub major: u16,
    pub minor: u16,
}

/// Deterministic, obligation-local term identity.
///
/// Names never contain an arena's program-relative `ExprId` and are assigned in
/// reachable topological order. Deserialized names are admitted only when the
/// term table is exactly `t0`, `t1`, ... without gaps or forward references.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct ProofTermName(String);

impl ProofTermName {
    fn for_index(index: usize) -> Self {
        Self(format!("t{index}"))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn index(&self) -> Option<usize> {
        let digits = self.0.strip_prefix('t')?;
        if digits.is_empty() || (digits.len() > 1 && digits.starts_with('0')) {
            return None;
        }
        digits.parse().ok()
    }
}

impl fmt::Display for ProofTermName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Owned architectural-choice domain.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ProofChoiceDomain {
    Any,
    Masked {
        known_zero: Vec<u64>,
        known_one: Vec<u64>,
    },
    UnsignedRange {
        min: Vec<u64>,
        max: Vec<u64>,
    },
    Finite(Vec<Vec<u64>>),
}

/// Scoped architectural choice without an arena-local `ChoiceId`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofChoice {
    pub kind: ChoiceKind,
    pub scope: ChoiceScope,
    pub correlation: Option<ChoiceKey>,
    pub domain: ProofChoiceDomain,
}

/// Stable public term vocabulary. Exact width lives on [`ProofTerm::bits`].
/// Signedness is part of `CmpOp` (`SLt`/`SLe`/`SGt`/`SGe`) rather than an
/// implicit consumer convention.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ProofTermOp {
    Constant {
        limbs: Vec<u64>,
    },
    Symbol {
        name: Option<String>,
    },
    Choice(ProofChoice),
    Binary {
        op: BinOp,
        left: ProofTermName,
        right: ProofTermName,
    },
    Unary {
        op: UnOp,
        value: ProofTermName,
    },
    Compare {
        op: CmpOp,
        left: ProofTermName,
        right: ProofTermName,
    },
    ZeroExtend {
        value: ProofTermName,
    },
    SignExtend {
        value: ProofTermName,
    },
    Truncate {
        value: ProofTermName,
    },
    Select {
        condition: ProofTermName,
        if_true: ProofTermName,
        if_false: ProofTermName,
    },
    SemanticProjection {
        namespace: String,
        operation: String,
        revision: u32,
        output: u16,
        arguments: Vec<ProofTermName>,
    },
    /// One-bit meta-predicate: evaluating the complete DAG rooted at `value`
    /// encounters no partial-operation invalidity.
    Defined {
        value: ProofTermName,
    },
}

/// One width-exact term in topological order.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofTerm {
    pub name: ProofTermName,
    pub bits: u16,
    pub op: ProofTermOp,
    pub metadata: ProofTermMetadata,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofTermMetadata {
    pub fidelity: SemanticFidelity,
    pub provenance: ExpressionProvenance,
}

/// Caller-selected symbolic input retained independently from incidental leaves.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofInput {
    pub term: ProofTermName,
    pub name: Option<String>,
    pub bits: u16,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofExpressionStatistics {
    pub unique_terms: usize,
    pub dependency_edges: usize,
    pub max_depth: usize,
    pub operators: Vec<ExpressionOperatorCount>,
    pub symbol_dependencies: Vec<ProofTermName>,
    pub choice_terms: usize,
    pub potentially_invalid_terms: usize,
}

/// Typed identity of an explicit observable output.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ProofOutputKind {
    Register { id: RegisterId, bits: u16 },
    ReturnTarget,
    ExternalTarget,
    CallTarget,
    CallContinuation,
    Named(String),
}

/// Semantic role of one reachable term root.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ProofRootKind {
    Assumption,
    Definedness { subject: ProofTermName },
    FaultPredicate { fault: u32 },
    Output(ProofOutputKind),
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofRoot {
    pub kind: ProofRootKind,
    pub term: ProofTermName,
}

/// Owned fault descriptor; unlike `FaultKind`, its name is not required to have
/// static storage and can therefore cross an untrusted serialization boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofFaultKind {
    pub name: String,
    pub trigger: FaultTrigger,
    pub class: FaultClass,
}

impl From<FaultKind> for ProofFaultKind {
    fn from(kind: FaultKind) -> Self {
        Self {
            name: kind.name.to_owned(),
            trigger: kind.trigger,
            class: kind.class,
        }
    }
}

/// Fault observation for one path. `predicate == None` is deliberate: a policy
/// may report a fault without exposing a symbolic cause, and export must not
/// invent one. Explicit caller-provided fault predicates are retained as roots.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofFault {
    pub kind: Option<ProofFaultKind>,
    pub predicate: Option<ProofTermName>,
    pub event: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ProofEventOutcome {
    Applied,
    Suppressed,
    Fault { kind: Option<ProofFaultKind> },
    Unsupported,
    PolicyError,
    InvalidResult,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ProofMemoryOperation {
    Load {
        request: MemoryAccessRequest,
    },
    Store {
        request: MemoryAccessRequest,
    },
    /// A write-permission probe: no data, no result, no memory change.
    WriteProbe {
        request: MemoryAccessRequest,
    },
    AtomicRmw {
        op: AtomicOp,
        event: MemoryEventContract<ProofTermName>,
    },
    AtomicCmpxchg {
        event: MemoryEventContract<ProofTermName>,
    },
    LoadExclusive {
        event: MemoryEventContract<ProofTermName>,
    },
    StoreExclusive {
        event: MemoryEventContract<ProofTermName>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofMemoryEvent {
    pub operation: ProofMemoryOperation,
    pub address: Option<ProofTermName>,
    pub value: Option<ProofTermName>,
    pub expected: Option<ProofTermName>,
    pub desired: Option<ProofTermName>,
    pub condition: Option<ProofTermName>,
    pub result: Option<ProofTermName>,
    pub status: Option<ProofTermName>,
    pub outcome: ProofEventOutcome,
    pub visibility: EventVisibility,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ProofExecutionEvent {
    Memory(Box<ProofMemoryEvent>),
    Fence {
        request: FenceRequest,
        outcome: ProofEventOutcome,
        visibility: EventVisibility,
    },
}

/// Self-contained solver-neutral obligation for one terminal symbolic path.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofObligation {
    pub path_ordinal: u64,
    pub terms: Vec<ProofTerm>,
    pub inputs: Vec<ProofInput>,
    pub roots: Vec<ProofRoot>,
    pub events: Vec<ProofExecutionEvent>,
    pub faults: Vec<ProofFault>,
    pub statistics: ProofExpressionStatistics,
}

/// Versioned, owned proof-obligation envelope.
#[cfg(feature = "serde")]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofObligationArtifact {
    pub schema: String,
    pub version: ProofObligationArtifactVersion,
    pub core_canonical_wire_revision: u16,
    pub payload: ProofObligation,
}

#[cfg(feature = "serde")]
impl ProofObligationArtifact {
    pub fn new(
        payload: ProofObligation,
        limits: &ProofObligationLimits,
    ) -> Result<Self, ProofObligationError> {
        let artifact = Self {
            schema: PROOF_OBLIGATION_ARTIFACT_SCHEMA.to_owned(),
            version: PROOF_OBLIGATION_ARTIFACT_VERSION,
            core_canonical_wire_revision: architectura_core::CORE_CANONICAL_WIRE_REVISION,
            payload,
        };
        artifact.validate(limits)?;
        Ok(artifact)
    }

    pub fn validate(&self, limits: &ProofObligationLimits) -> Result<(), ProofObligationError> {
        validate_obligation_header(self)?;
        self.payload.validate(limits)
    }

    pub fn to_json(&self, limits: &ProofObligationLimits) -> Result<String, ProofObligationError> {
        self.validate(limits)?;
        let output = serde_json::to_string(self)
            .map_err(|error| obligation_syntax(ProofObligationFormat::Json, error))?;
        check_limit(
            ProofObligationResource::InputBytes,
            output.len(),
            limits.max_input_bytes,
        )?;
        Ok(output)
    }

    pub fn to_ron(&self, limits: &ProofObligationLimits) -> Result<String, ProofObligationError> {
        self.validate(limits)?;
        let output = ron::to_string(self)
            .map_err(|error| obligation_syntax(ProofObligationFormat::Ron, error))?;
        check_limit(
            ProofObligationResource::InputBytes,
            output.len(),
            limits.max_input_bytes,
        )?;
        Ok(output)
    }

    pub fn load_json(
        input: &str,
        limits: &ProofObligationLimits,
    ) -> Result<Self, ProofObligationError> {
        load_obligation(input, ProofObligationFormat::Json, limits)
    }

    pub fn load_ron(
        input: &str,
        limits: &ProofObligationLimits,
    ) -> Result<Self, ProofObligationError> {
        load_obligation(input, ProofObligationFormat::Ron, limits)
    }
}

/// Streaming consumer contract. Terms arrive first and in topological order;
/// all later callbacks refer only to those obligation-local names.
pub trait ProofObligationSink {
    type Error;

    fn term(&mut self, term: &ProofTerm) -> Result<(), Self::Error>;
    fn input(&mut self, input: &ProofInput) -> Result<(), Self::Error>;
    fn root(&mut self, root: &ProofRoot) -> Result<(), Self::Error>;
    fn event(&mut self, event: &ProofExecutionEvent) -> Result<(), Self::Error>;
    fn fault(&mut self, fault: &ProofFault) -> Result<(), Self::Error>;
    fn statistics(&mut self, statistics: &ProofExpressionStatistics) -> Result<(), Self::Error>;
}

impl ProofObligation {
    pub fn emit_to<S: ProofObligationSink>(&self, sink: &mut S) -> Result<(), S::Error> {
        for term in &self.terms {
            sink.term(term)?;
        }
        for input in &self.inputs {
            sink.input(input)?;
        }
        for root in &self.roots {
            sink.root(root)?;
        }
        for event in &self.events {
            sink.event(event)?;
        }
        for fault in &self.faults {
            sink.fault(fault)?;
        }
        sink.statistics(&self.statistics)?;
        Ok(())
    }

    pub fn from_path(
        arena: &ExprArena,
        path: &PathResult,
        limits: &ProofObligationLimits,
    ) -> Result<Self, ProofObligationError> {
        ProofObligationBuilder::from_path(arena, path).build(limits)
    }

    pub fn from_program_path(
        program: &SymbolicProgram,
        path: &PathResult,
        limits: &ProofObligationLimits,
    ) -> Result<Self, ProofObligationError> {
        ProofObligationBuilder::from_program_path(program, path).build(limits)
    }
}

/// Independent admission limits for projection and untrusted loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProofObligationLimits {
    pub max_input_bytes: usize,
    pub max_terms: usize,
    pub max_inputs: usize,
    pub max_roots: usize,
    pub max_events: usize,
    pub max_faults: usize,
    pub max_constant_limbs: usize,
    pub max_string_bytes: usize,
    pub max_origins: usize,
    pub max_expression_depth: usize,
    pub max_symbol_dependencies: usize,
}

impl ProofObligationLimits {
    pub const STANDARD: Self = Self {
        max_input_bytes: 64 * 1024 * 1024,
        max_terms: 1_000_000,
        max_inputs: 100_000,
        max_roots: 1_000_000,
        max_events: 100_000,
        max_faults: 100_000,
        max_constant_limbs: 8_000_000,
        max_string_bytes: 16 * 1024 * 1024,
        max_origins: 4_000_000,
        max_expression_depth: 100_000,
        max_symbol_dependencies: 1_000_000,
    };
}

impl Default for ProofObligationLimits {
    fn default() -> Self {
        Self::STANDARD
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProofObligationResource {
    InputBytes,
    Terms,
    Inputs,
    Roots,
    Events,
    Faults,
    ConstantLimbs,
    StringBytes,
    Origins,
    ExpressionDepth,
    SymbolDependencies,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProofObligationFormat {
    Json,
    Ron,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum ProofObligationError {
    Expression(ExprError),
    LimitExceeded {
        resource: ProofObligationResource,
        attempted: usize,
        limit: usize,
    },
    InvalidPredicateWidth {
        actual: u16,
    },
    EmptyOutputName,
    DuplicateOutput {
        output: ProofOutputKind,
    },
    InvalidInputSymbol {
        symbol: SymbolId,
    },
    DuplicateInputSymbol {
        symbol: SymbolId,
    },
    InvalidTermName {
        index: usize,
        found: String,
    },
    InvalidTermReference {
        term: String,
        referenced: String,
    },
    InvalidTerm {
        term: String,
        reason: String,
    },
    InvalidRoot {
        index: usize,
        reason: String,
    },
    InvalidEvent {
        index: usize,
        reason: String,
    },
    InvalidFault {
        index: usize,
        reason: String,
    },
    WrongSchema {
        found: String,
    },
    IncompatibleMajor {
        found: u16,
        supported: u16,
    },
    UnsupportedMinor {
        found: u16,
        supported: u16,
    },
    WrongCoreCanonicalWireRevision {
        found: u16,
        supported: u16,
    },
    Syntax {
        format: ProofObligationFormat,
        message: String,
    },
}

impl fmt::Display for ProofObligationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Expression(error) => error.fmt(formatter),
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "proof-obligation {resource:?} usage {attempted} exceeds limit {limit}"
            ),
            Self::InvalidPredicateWidth { actual } => {
                write!(formatter, "proof predicate is {actual} bits, expected 1")
            }
            Self::EmptyOutputName => formatter.write_str("named proof output cannot be empty"),
            Self::DuplicateOutput { output } => {
                write!(formatter, "duplicate proof output {output:?}")
            }
            Self::InvalidInputSymbol { symbol } => {
                write!(formatter, "proof input symbol {symbol:?} is not in the arena")
            }
            Self::DuplicateInputSymbol { symbol } => {
                write!(formatter, "duplicate proof input symbol {symbol:?}")
            }
            Self::InvalidTermName { index, found } => write!(
                formatter,
                "proof term {index} has non-canonical name {found:?}"
            ),
            Self::InvalidTerm { term, reason } => {
                write!(formatter, "invalid proof term {term}: {reason}")
            }
            Self::InvalidTermReference { term, referenced } => write!(
                formatter,
                "proof term {term} has missing or forward reference {referenced}"
            ),
            Self::InvalidRoot { index, reason } => {
                write!(formatter, "invalid proof root {index}: {reason}")
            }
            Self::InvalidEvent { index, reason } => {
                write!(formatter, "invalid proof event {index}: {reason}")
            }
            Self::InvalidFault { index, reason } => {
                write!(formatter, "invalid proof fault {index}: {reason}")
            }
            Self::WrongSchema { found } => write!(
                formatter,
                "proof obligation uses schema {found:?}; expected {PROOF_OBLIGATION_ARTIFACT_SCHEMA:?}"
            ),
            Self::IncompatibleMajor { found, supported } => write!(
                formatter,
                "proof obligation major version {found} is incompatible with supported major {supported}"
            ),
            Self::UnsupportedMinor { found, supported } => write!(
                formatter,
                "proof obligation minor version {found} is newer than supported minor {supported}"
            ),
            Self::WrongCoreCanonicalWireRevision { found, supported } => write!(
                formatter,
                "proof obligation uses core canonical wire revision {found}; supported revision is {supported}"
            ),
            Self::Syntax { format, message } => {
                write!(formatter, "invalid {format:?} proof obligation: {message}")
            }
        }
    }
}

impl std::error::Error for ProofObligationError {}

impl From<ExprError> for ProofObligationError {
    fn from(error: ExprError) -> Self {
        Self::Expression(error)
    }
}

#[derive(Clone)]
struct RawFault {
    kind: Option<FaultKind>,
    predicate: Option<ExprId>,
    event: Option<u32>,
}

/// Incremental obligation request. Every expression is checked against the
/// selected arena, while final term names are allocated only by `build`.
pub struct ProofObligationBuilder<'a> {
    arena: &'a ExprArena,
    fidelity: Option<&'a SymbolicFidelity>,
    provenance: Option<&'a SymbolicProvenance>,
    path_ordinal: u64,
    inputs: Vec<SymbolId>,
    assumptions: Vec<ExprId>,
    definedness: Vec<ExprId>,
    faults: Vec<RawFault>,
    outputs: Vec<(ProofOutputKind, ExprId)>,
    events: Vec<SymbolicExecutionEvent<ExprId>>,
    retained: Vec<ExprId>,
}

impl<'a> ProofObligationBuilder<'a> {
    pub fn new(arena: &'a ExprArena, path_ordinal: u64) -> Self {
        Self {
            arena,
            fidelity: None,
            provenance: None,
            path_ordinal,
            inputs: Vec::new(),
            assumptions: Vec::new(),
            definedness: Vec::new(),
            faults: Vec::new(),
            outputs: Vec::new(),
            events: Vec::new(),
            retained: Vec::new(),
        }
    }

    pub fn from_path(arena: &'a ExprArena, path: &PathResult) -> Self {
        let mut builder = Self::new(arena, path.ordinal);
        builder.assumptions.extend(path.constraints.iter().copied());
        builder
            .outputs
            .extend(path.registers.iter().map(|(register, value)| {
                (
                    ProofOutputKind::Register {
                        id: register.id,
                        bits: register.bits,
                    },
                    *value,
                )
            }));
        match &path.exit {
            PathExit::Return {
                target: Some(target),
            } => builder
                .outputs
                .push((ProofOutputKind::ReturnTarget, *target)),
            PathExit::External { target } => add_indirect_output(
                &mut builder.outputs,
                ProofOutputKind::ExternalTarget,
                target,
            ),
            PathExit::Call {
                target,
                continuation,
            } => {
                add_indirect_output(&mut builder.outputs, ProofOutputKind::CallTarget, target);
                if let Some(continuation) = continuation {
                    add_indirect_output(
                        &mut builder.outputs,
                        ProofOutputKind::CallContinuation,
                        continuation,
                    );
                }
            }
            PathExit::Fault { kind } => builder.faults.push(RawFault {
                kind: *kind,
                predicate: None,
                event: None,
            }),
            PathExit::Trap { trap } => builder.faults.push(RawFault {
                kind: Some(trap.kind()),
                predicate: None,
                event: None,
            }),
            PathExit::Unsupported(UnsupportedReason::Fault { kind, .. }) => {
                builder.faults.push(RawFault {
                    kind: Some(*kind),
                    predicate: None,
                    event: None,
                });
            }
            _ => {}
        }
        builder.events = path.events.clone();
        for (index, event) in path.events.iter().enumerate() {
            let outcome = match event {
                SymbolicExecutionEvent::Memory(event) => event.outcome,
                SymbolicExecutionEvent::Fence { outcome, .. } => *outcome,
            };
            if let SymbolicEventOutcome::Fault { kind } = outcome {
                builder.faults.push(RawFault {
                    kind,
                    predicate: None,
                    event: Some(index as u32),
                });
            }
        }
        builder
    }

    pub fn from_program_path(program: &'a SymbolicProgram, path: &PathResult) -> Self {
        let mut builder = Self::from_path(program.arena(), path);
        builder.fidelity = Some(program.fidelity());
        builder.provenance = Some(program.provenance());
        builder
    }

    pub fn for_program(program: &'a SymbolicProgram, path_ordinal: u64) -> Self {
        let mut builder = Self::new(program.arena(), path_ordinal);
        builder.fidelity = Some(program.fidelity());
        builder.provenance = Some(program.provenance());
        builder
    }

    pub fn input_symbol(&mut self, symbol: SymbolId) -> Result<&mut Self, ProofObligationError> {
        if self.arena.symbol_expr(symbol).is_none() {
            return Err(ProofObligationError::InvalidInputSymbol { symbol });
        }
        if self.inputs.contains(&symbol) {
            return Err(ProofObligationError::DuplicateInputSymbol { symbol });
        }
        self.inputs.push(symbol);
        Ok(self)
    }

    pub fn assumption(&mut self, predicate: ExprId) -> Result<&mut Self, ProofObligationError> {
        self.expect_predicate(predicate)?;
        self.assumptions.push(predicate);
        Ok(self)
    }

    /// Require the complete expression rooted at `value` to be defined. This
    /// emits a typed `Defined` predicate; it does not guess a target solver's
    /// preferred expansion of division/shift partiality.
    pub fn definedness_of(&mut self, value: ExprId) -> Result<&mut Self, ProofObligationError> {
        self.arena.node(value)?;
        if !self.definedness.contains(&value) {
            self.definedness.push(value);
        }
        Ok(self)
    }

    pub fn fault_predicate(
        &mut self,
        kind: Option<FaultKind>,
        predicate: ExprId,
    ) -> Result<&mut Self, ProofObligationError> {
        self.expect_predicate(predicate)?;
        self.faults.push(RawFault {
            kind,
            predicate: Some(predicate),
            event: None,
        });
        Ok(self)
    }

    pub fn output(
        &mut self,
        output: ProofOutputKind,
        value: ExprId,
    ) -> Result<&mut Self, ProofObligationError> {
        self.arena.node(value)?;
        if matches!(&output, ProofOutputKind::Named(name) if name.is_empty()) {
            return Err(ProofObligationError::EmptyOutputName);
        }
        if self.outputs.iter().any(|(existing, _)| existing == &output) {
            return Err(ProofObligationError::DuplicateOutput { output });
        }
        self.outputs.push((output, value));
        Ok(self)
    }

    pub fn event(
        &mut self,
        event: SymbolicExecutionEvent<ExprId>,
    ) -> Result<&mut Self, ProofObligationError> {
        for value in event_exprs(&event) {
            self.arena.node(value)?;
        }
        self.events.push(event);
        Ok(self)
    }

    /// Retain an expression in the projected DAG without assigning it a proof
    /// root. Provider-local wrappers use this for typed observations such as a
    /// before-state value whose role is represented outside [`ProofRootKind`].
    pub(crate) fn retain_expression(
        &mut self,
        value: ExprId,
    ) -> Result<&mut Self, ProofObligationError> {
        self.arena.node(value)?;
        if !self.retained.contains(&value) {
            self.retained.push(value);
        }
        Ok(self)
    }

    fn expect_predicate(&self, predicate: ExprId) -> Result<(), ProofObligationError> {
        let actual = self.arena.bits(predicate)?;
        if actual != 1 {
            return Err(ProofObligationError::InvalidPredicateWidth { actual });
        }
        Ok(())
    }

    pub fn build(
        self,
        limits: &ProofObligationLimits,
    ) -> Result<ProofObligation, ProofObligationError> {
        self.build_with_names(limits)
            .map(|(obligation, _)| obligation)
    }

    pub(crate) fn build_with_names(
        mut self,
        limits: &ProofObligationLimits,
    ) -> Result<(ProofObligation, HashMap<ExprId, ProofTermName>), ProofObligationError> {
        check_limit(
            ProofObligationResource::Inputs,
            self.inputs.len(),
            limits.max_inputs,
        )?;
        check_limit(
            ProofObligationResource::Events,
            self.events.len(),
            limits.max_events,
        )?;
        check_limit(
            ProofObligationResource::Faults,
            self.faults.len(),
            limits.max_faults,
        )?;

        let mut observed = Vec::new();
        observed.extend(
            self.inputs
                .iter()
                .filter_map(|symbol| self.arena.symbol_expr(*symbol)),
        );
        observed.extend(self.assumptions.iter().copied());
        observed.extend(self.definedness.iter().copied());
        observed.extend(self.faults.iter().filter_map(|fault| fault.predicate));
        observed.extend(self.outputs.iter().map(|(_, value)| *value));
        observed.extend(self.retained.iter().copied());
        for event in &self.events {
            observed.extend(event_exprs(event));
        }

        // Every externally observed partial DAG gets an explicit definedness
        // root. `Defined` is a semantic meta-predicate, not an invented Boolean
        // formula or a claim that the operation is total.
        for &value in &observed {
            if self.arena.may_be_invalid(value)? && !self.definedness.contains(&value) {
                self.definedness.push(value);
            }
        }
        let root_count = self
            .assumptions
            .len()
            .saturating_add(self.definedness.len())
            .saturating_add(
                self.faults
                    .iter()
                    .filter(|fault| fault.predicate.is_some())
                    .count(),
            )
            .saturating_add(self.outputs.len());
        check_limit(ProofObligationResource::Roots, root_count, limits.max_roots)?;

        let mut seeds = Vec::new();
        seeds.extend(
            self.inputs
                .iter()
                .filter_map(|symbol| self.arena.symbol_expr(*symbol)),
        );
        seeds.extend(self.assumptions.iter().copied());
        seeds.extend(self.definedness.iter().copied());
        seeds.extend(self.faults.iter().filter_map(|fault| fault.predicate));
        seeds.extend(self.outputs.iter().map(|(_, value)| *value));
        seeds.extend(self.retained.iter().copied());
        for event in &self.events {
            seeds.extend(event_exprs(event));
        }
        let order = reachable_postorder(self.arena, &seeds, limits.max_terms, self.provenance)?;
        let mut names = HashMap::with_capacity(order.len());
        for (index, expression) in order.iter().copied().enumerate() {
            names.insert(expression, ProofTermName::for_index(index));
        }

        let default_fidelity = SymbolicFidelity::default();
        let fidelity = self.fidelity.unwrap_or(&default_fidelity);
        let effective_fidelity = fidelity.effective_for_order(self.arena, &order)?;
        let default_provenance = SymbolicProvenance::default();
        let provenance = self.provenance.unwrap_or(&default_provenance);
        let effective_provenance =
            provenance.effective_for_order(self.arena, &order, limits.max_origins)?;

        let mut terms = Vec::with_capacity(order.len() + self.definedness.len());
        let mut constant_limbs = 0usize;
        let mut string_bytes = 0usize;
        for expression in &order {
            let node = self.arena.node(*expression)?;
            let op = project_op(
                self.arena,
                &names,
                node.bits,
                &node.kind,
                &mut constant_limbs,
                &mut string_bytes,
                limits,
            )?;
            terms.push(ProofTerm {
                name: names[expression].clone(),
                bits: node.bits,
                op,
                metadata: ProofTermMetadata {
                    fidelity: effective_fidelity[expression],
                    provenance: effective_provenance[expression].clone(),
                },
            });
        }

        let mut defined_names = HashMap::new();
        for subject in &self.definedness {
            check_limit(
                ProofObligationResource::Terms,
                terms.len().saturating_add(1),
                limits.max_terms,
            )?;
            let name = ProofTermName::for_index(terms.len());
            terms.push(ProofTerm {
                name: name.clone(),
                bits: 1,
                op: ProofTermOp::Defined {
                    value: names[subject].clone(),
                },
                metadata: ProofTermMetadata {
                    fidelity: neutral_exact(architectura_core::ObservableFacets::NONE),
                    provenance: effective_provenance[subject].clone(),
                },
            });
            defined_names.insert(*subject, name);
        }
        check_limit(
            ProofObligationResource::Terms,
            terms.len(),
            limits.max_terms,
        )?;

        let mut roots = Vec::new();
        roots.extend(self.assumptions.iter().map(|value| ProofRoot {
            kind: ProofRootKind::Assumption,
            term: names[value].clone(),
        }));
        roots.extend(self.definedness.iter().map(|subject| ProofRoot {
            kind: ProofRootKind::Definedness {
                subject: names[subject].clone(),
            },
            term: defined_names[subject].clone(),
        }));
        for (fault_index, fault) in self.faults.iter().enumerate() {
            if let Some(predicate) = fault.predicate {
                roots.push(ProofRoot {
                    kind: ProofRootKind::FaultPredicate {
                        fault: fault_index as u32,
                    },
                    term: names[&predicate].clone(),
                });
            }
        }
        roots.extend(self.outputs.iter().map(|(output, value)| ProofRoot {
            kind: ProofRootKind::Output(output.clone()),
            term: names[value].clone(),
        }));
        debug_assert_eq!(roots.len(), root_count);

        let inputs = self
            .inputs
            .iter()
            .map(|symbol| {
                let expression = self
                    .arena
                    .symbol_expr(*symbol)
                    .expect("input symbols were validated when selected");
                ProofInput {
                    term: names[&expression].clone(),
                    name: self.arena.symbol_name(*symbol).map(str::to_owned),
                    bits: self
                        .arena
                        .symbol_bits(*symbol)
                        .expect("input symbols were validated when selected"),
                }
            })
            .collect();

        let events = self
            .events
            .into_iter()
            .map(|event| project_event(event, &names))
            .collect::<Result<Vec<_>, _>>()?;
        let faults = self
            .faults
            .into_iter()
            .map(|fault| ProofFault {
                kind: fault.kind.map(Into::into),
                predicate: fault.predicate.map(|value| names[&value].clone()),
                event: fault.event,
            })
            .collect();
        let obligation = ProofObligation {
            path_ordinal: self.path_ordinal,
            terms,
            inputs,
            roots,
            events,
            faults,
            statistics: ProofExpressionStatistics::default(),
        };
        let mut obligation = obligation;
        obligation.statistics = proof_statistics(&obligation.terms)?;
        obligation.validate(limits)?;
        Ok((obligation, names))
    }
}

fn add_indirect_output(
    outputs: &mut Vec<(ProofOutputKind, ExprId)>,
    kind: ProofOutputKind,
    target: &SymbolicTarget,
) {
    if let SsaTarget::Indirect { value, .. } = target {
        outputs.push((kind, *value));
    }
}

fn reachable_postorder(
    arena: &ExprArena,
    seeds: &[ExprId],
    max_terms: usize,
    provenance: Option<&SymbolicProvenance>,
) -> Result<Vec<ExprId>, ProofObligationError> {
    let mut done = BTreeSet::new();
    let mut order = Vec::new();
    for &root in seeds {
        arena.node(root)?;
        if done.contains(&root) {
            continue;
        }
        let mut stack = vec![(root, false)];
        while let Some((value, expanded)) = stack.pop() {
            if done.contains(&value) {
                continue;
            }
            let node = arena.node(value)?;
            if expanded {
                done.insert(value);
                order.push(value);
                if order.len() > max_terms {
                    return Err(ProofObligationError::LimitExceeded {
                        resource: ProofObligationResource::Terms,
                        attempted: order.len(),
                        limit: max_terms,
                    });
                }
                continue;
            }
            stack.push((value, true));
            let mut inputs = node.inputs();
            inputs.extend(
                provenance
                    .and_then(|provenance| provenance.extra_dependencies(value))
                    .into_iter()
                    .flatten()
                    .copied(),
            );
            inputs.sort_unstable();
            inputs.dedup();
            for input in inputs.into_iter().rev() {
                if !done.contains(&input) {
                    stack.push((input, false));
                }
            }
        }
    }
    Ok(order)
}

fn project_op(
    arena: &ExprArena,
    names: &HashMap<ExprId, ProofTermName>,
    bits: u16,
    kind: &ExprKind,
    constant_limbs: &mut usize,
    string_bytes: &mut usize,
    limits: &ProofObligationLimits,
) -> Result<ProofTermOp, ProofObligationError> {
    let name = |value: &ExprId| names[value].clone();
    Ok(match kind {
        ExprKind::Constant(limbs) => {
            add_limited(
                constant_limbs,
                limbs.len(),
                ProofObligationResource::ConstantLimbs,
                limits.max_constant_limbs,
            )?;
            ProofTermOp::Constant {
                limbs: limbs.to_vec(),
            }
        }
        ExprKind::Symbol(symbol) => {
            let symbol_name = if let Some(value) = arena.symbol_name(*symbol) {
                add_limited(
                    string_bytes,
                    value.len(),
                    ProofObligationResource::StringBytes,
                    limits.max_string_bytes,
                )?;
                Some(value.to_owned())
            } else {
                None
            };
            ProofTermOp::Symbol { name: symbol_name }
        }
        ExprKind::Choice(spec) => {
            let limb_count = usize::from(bits.div_ceil(64));
            let domain = match spec.request.domain {
                architectura_core::ChoiceDomainRef::Any => ProofChoiceDomain::Any,
                architectura_core::ChoiceDomainRef::Masked {
                    known_zero,
                    known_one,
                } => {
                    add_limited(
                        constant_limbs,
                        limb_count.saturating_mul(2),
                        ProofObligationResource::ConstantLimbs,
                        limits.max_constant_limbs,
                    )?;
                    ProofChoiceDomain::Masked {
                        known_zero: normalized_limbs(bits, known_zero),
                        known_one: normalized_limbs(bits, known_one),
                    }
                }
                architectura_core::ChoiceDomainRef::UnsignedRange { min, max } => {
                    add_limited(
                        constant_limbs,
                        limb_count.saturating_mul(2),
                        ProofObligationResource::ConstantLimbs,
                        limits.max_constant_limbs,
                    )?;
                    ProofChoiceDomain::UnsignedRange {
                        min: normalized_limbs(bits, min),
                        max: normalized_limbs(bits, max),
                    }
                }
                architectura_core::ChoiceDomainRef::Finite(values) => {
                    add_limited(
                        constant_limbs,
                        limb_count.saturating_mul(values.len()),
                        ProofObligationResource::ConstantLimbs,
                        limits.max_constant_limbs,
                    )?;
                    ProofChoiceDomain::Finite(
                        values
                            .iter()
                            .map(|value| normalized_limbs(bits, value.limbs))
                            .collect(),
                    )
                }
                _ => {
                    return Err(ProofObligationError::InvalidTerm {
                        term: "choice".to_owned(),
                        reason: "unsupported future choice-domain variant".to_owned(),
                    });
                }
            };
            ProofTermOp::Choice(ProofChoice {
                kind: spec.request.kind,
                scope: spec.request.scope,
                correlation: spec.request.correlation,
                domain,
            })
        }
        ExprKind::Binary { op, a, b } => ProofTermOp::Binary {
            op: *op,
            left: name(a),
            right: name(b),
        },
        ExprKind::Unary { op, value } => ProofTermOp::Unary {
            op: *op,
            value: name(value),
        },
        ExprKind::Compare { op, a, b } => ProofTermOp::Compare {
            op: *op,
            left: name(a),
            right: name(b),
        },
        ExprKind::Zext { value } => ProofTermOp::ZeroExtend { value: name(value) },
        ExprKind::Sext { value } => ProofTermOp::SignExtend { value: name(value) },
        ExprKind::Trunc { value } => ProofTermOp::Truncate { value: name(value) },
        ExprKind::Select {
            cond,
            if_true,
            if_false,
        } => ProofTermOp::Select {
            condition: name(cond),
            if_true: name(if_true),
            if_false: name(if_false),
        },
        ExprKind::SemanticProjection {
            op, output, args, ..
        } => {
            add_limited(
                string_bytes,
                op.namespace.len().saturating_add(op.name.len()),
                ProofObligationResource::StringBytes,
                limits.max_string_bytes,
            )?;
            ProofTermOp::SemanticProjection {
                namespace: op.namespace.to_owned(),
                operation: op.name.to_owned(),
                revision: op.revision,
                output: *output,
                arguments: args.iter().map(name).collect(),
            }
        }
    })
}

fn normalized_limbs(bits: u16, source: &[u64]) -> Vec<u64> {
    let mut limbs = vec![0; usize::from(bits.div_ceil(64))];
    let copied = limbs.len().min(source.len());
    limbs[..copied].copy_from_slice(&source[..copied]);
    limbs
}

fn event_exprs(event: &SymbolicExecutionEvent<ExprId>) -> Vec<ExprId> {
    let SymbolicExecutionEvent::Memory(event) = event else {
        return Vec::new();
    };
    let mut values = Vec::new();
    match &event.operation {
        SymbolicMemoryOperation::AtomicRmw { event, .. }
        | SymbolicMemoryOperation::AtomicCmpxchg { event }
        | SymbolicMemoryOperation::LoadExclusive { event }
        | SymbolicMemoryOperation::StoreExclusive { event } => {
            let inputs = event.inputs();
            values.extend(
                [
                    inputs.predicate,
                    inputs.dynamic_transfer_mask,
                    inputs.false_data_passthrough,
                    inputs.false_status_passthrough,
                ]
                .into_iter()
                .flatten(),
            );
        }
        SymbolicMemoryOperation::Load { .. }
        | SymbolicMemoryOperation::Store { .. }
        | SymbolicMemoryOperation::WriteProbe { .. } => {}
    }
    values.extend(
        [
            event.address,
            event.value,
            event.expected,
            event.desired,
            event.condition,
            event.result,
            event.status,
        ]
        .into_iter()
        .flatten(),
    );
    values
}

fn project_event(
    event: SymbolicExecutionEvent<ExprId>,
    names: &HashMap<ExprId, ProofTermName>,
) -> Result<ProofExecutionEvent, ProofObligationError> {
    let map = |value: ExprId| {
        names
            .get(&value)
            .cloned()
            .ok_or(ProofObligationError::Expression(ExprError::InvalidExpr {
                id: value,
            }))
    };
    Ok(match event {
        SymbolicExecutionEvent::Memory(event) => {
            let operation = match event.operation {
                SymbolicMemoryOperation::Load { request } => ProofMemoryOperation::Load { request },
                SymbolicMemoryOperation::Store { request } => {
                    ProofMemoryOperation::Store { request }
                }
                SymbolicMemoryOperation::WriteProbe { request } => {
                    ProofMemoryOperation::WriteProbe { request }
                }
                SymbolicMemoryOperation::AtomicRmw { op, event } => {
                    ProofMemoryOperation::AtomicRmw {
                        op,
                        event: event.try_map_inputs(map)?,
                    }
                }
                SymbolicMemoryOperation::AtomicCmpxchg { event } => {
                    ProofMemoryOperation::AtomicCmpxchg {
                        event: event.try_map_inputs(map)?,
                    }
                }
                SymbolicMemoryOperation::LoadExclusive { event } => {
                    ProofMemoryOperation::LoadExclusive {
                        event: event.try_map_inputs(map)?,
                    }
                }
                SymbolicMemoryOperation::StoreExclusive { event } => {
                    ProofMemoryOperation::StoreExclusive {
                        event: event.try_map_inputs(map)?,
                    }
                }
            };
            ProofExecutionEvent::Memory(Box::new(ProofMemoryEvent {
                operation,
                address: event.address.map(map).transpose()?,
                value: event.value.map(map).transpose()?,
                expected: event.expected.map(map).transpose()?,
                desired: event.desired.map(map).transpose()?,
                condition: event.condition.map(map).transpose()?,
                result: event.result.map(map).transpose()?,
                status: event.status.map(map).transpose()?,
                outcome: project_outcome(event.outcome),
                visibility: event.visibility,
            }))
        }
        SymbolicExecutionEvent::Fence {
            request,
            outcome,
            visibility,
        } => ProofExecutionEvent::Fence {
            request,
            outcome: project_outcome(outcome),
            visibility,
        },
    })
}

fn project_outcome(outcome: SymbolicEventOutcome) -> ProofEventOutcome {
    match outcome {
        SymbolicEventOutcome::Applied => ProofEventOutcome::Applied,
        SymbolicEventOutcome::Suppressed => ProofEventOutcome::Suppressed,
        SymbolicEventOutcome::Fault { kind } => ProofEventOutcome::Fault {
            kind: kind.map(Into::into),
        },
        SymbolicEventOutcome::Unsupported => ProofEventOutcome::Unsupported,
        SymbolicEventOutcome::PolicyError => ProofEventOutcome::PolicyError,
        SymbolicEventOutcome::InvalidResult => ProofEventOutcome::InvalidResult,
    }
}

impl ProofObligation {
    /// Validate topology, widths, root roles, event contracts, and all resource
    /// limits. This is run after trusted projection and after untrusted loading.
    pub fn validate(&self, limits: &ProofObligationLimits) -> Result<(), ProofObligationError> {
        check_limit(
            ProofObligationResource::Terms,
            self.terms.len(),
            limits.max_terms,
        )?;
        check_limit(
            ProofObligationResource::Inputs,
            self.inputs.len(),
            limits.max_inputs,
        )?;
        check_limit(
            ProofObligationResource::Roots,
            self.roots.len(),
            limits.max_roots,
        )?;
        check_limit(
            ProofObligationResource::Events,
            self.events.len(),
            limits.max_events,
        )?;
        check_limit(
            ProofObligationResource::Faults,
            self.faults.len(),
            limits.max_faults,
        )?;

        let mut constant_limbs = 0usize;
        let mut string_bytes = 0usize;
        let mut origins = 0usize;
        for (index, term) in self.terms.iter().enumerate() {
            let expected = ProofTermName::for_index(index);
            if term.name != expected {
                return Err(ProofObligationError::InvalidTermName {
                    index,
                    found: term.name.0.clone(),
                });
            }
            if term.bits == 0 || term.bits > MAX_EXPR_BITS {
                return Err(invalid_term(term, format!("invalid width {}", term.bits)));
            }
            validate_term(
                &self.terms,
                index,
                term,
                &mut constant_limbs,
                &mut string_bytes,
                limits,
            )?;
            validate_term_metadata(term, &mut origins, &mut string_bytes, limits)?;
        }

        let mut input_terms = BTreeSet::new();
        for (index, input) in self.inputs.iter().enumerate() {
            let Some(term) = final_term(&self.terms, &input.term) else {
                return Err(ProofObligationError::InvalidRoot {
                    index,
                    reason: format!("input refers to unknown term {}", input.term),
                });
            };
            let ProofTermOp::Symbol { name } = &term.op else {
                return Err(ProofObligationError::InvalidRoot {
                    index,
                    reason: "selected input is not a symbol term".to_owned(),
                });
            };
            if input.bits != term.bits || input.name != *name {
                return Err(ProofObligationError::InvalidRoot {
                    index,
                    reason: "selected input metadata disagrees with its symbol term".to_owned(),
                });
            }
            if !input_terms.insert(input.term.clone()) {
                return Err(ProofObligationError::InvalidRoot {
                    index,
                    reason: "duplicate selected input term".to_owned(),
                });
            }
            if let Some(name) = &input.name {
                add_limited(
                    &mut string_bytes,
                    name.len(),
                    ProofObligationResource::StringBytes,
                    limits.max_string_bytes,
                )?;
            }
        }

        let mut outputs = BTreeSet::new();
        for (index, root) in self.roots.iter().enumerate() {
            let bits = final_term_bits(&self.terms, &root.term).ok_or_else(|| {
                ProofObligationError::InvalidRoot {
                    index,
                    reason: format!("unknown term {}", root.term),
                }
            })?;
            match &root.kind {
                ProofRootKind::Assumption => {
                    require_predicate_root(index, bits)?;
                }
                ProofRootKind::Definedness { subject } => {
                    require_predicate_root(index, bits)?;
                    let Some(term) = final_term(&self.terms, &root.term) else {
                        unreachable!("the term lookup above succeeded")
                    };
                    if !matches!(&term.op, ProofTermOp::Defined { value } if value == subject)
                        || final_term(&self.terms, subject).is_none()
                    {
                        return Err(ProofObligationError::InvalidRoot {
                            index,
                            reason: "definedness root does not match its subject".to_owned(),
                        });
                    }
                }
                ProofRootKind::FaultPredicate { fault } => {
                    require_predicate_root(index, bits)?;
                    let Some(observation) = self.faults.get(*fault as usize) else {
                        return Err(ProofObligationError::InvalidRoot {
                            index,
                            reason: format!("unknown fault {fault}"),
                        });
                    };
                    if observation.predicate.as_ref() != Some(&root.term) {
                        return Err(ProofObligationError::InvalidRoot {
                            index,
                            reason: "fault predicate root disagrees with observation".to_owned(),
                        });
                    }
                }
                ProofRootKind::Output(output) => {
                    if !outputs.insert(output.clone()) {
                        return Err(ProofObligationError::InvalidRoot {
                            index,
                            reason: format!("duplicate output {output:?}"),
                        });
                    }
                    match output {
                        ProofOutputKind::Register {
                            bits: register_bits,
                            ..
                        } if *register_bits != bits => {
                            return Err(ProofObligationError::InvalidRoot {
                                index,
                                reason: format!(
                                    "register output is {register_bits} bits but term is {bits}"
                                ),
                            });
                        }
                        ProofOutputKind::Named(name) => {
                            if name.is_empty() {
                                return Err(ProofObligationError::InvalidRoot {
                                    index,
                                    reason: "named output is empty".to_owned(),
                                });
                            }
                            add_limited(
                                &mut string_bytes,
                                name.len(),
                                ProofObligationResource::StringBytes,
                                limits.max_string_bytes,
                            )?;
                        }
                        _ => {}
                    }
                }
            }
        }

        for (index, event) in self.events.iter().enumerate() {
            validate_event(&self.terms, event)
                .map_err(|reason| ProofObligationError::InvalidEvent { index, reason })?;
            count_event_resources(event, &mut constant_limbs, &mut string_bytes, limits)?;
            if proof_event_fault_kind(event).is_some()
                && !self
                    .faults
                    .iter()
                    .any(|fault| fault.event == Some(index as u32))
            {
                return Err(ProofObligationError::InvalidEvent {
                    index,
                    reason: "faulting event has no fault observation".to_owned(),
                });
            }
        }
        for (index, fault) in self.faults.iter().enumerate() {
            if let Some(kind) = &fault.kind {
                if kind.name.is_empty() {
                    return Err(ProofObligationError::InvalidFault {
                        index,
                        reason: "fault name is empty".to_owned(),
                    });
                }
                add_limited(
                    &mut string_bytes,
                    kind.name.len(),
                    ProofObligationResource::StringBytes,
                    limits.max_string_bytes,
                )?;
            }
            if let Some(predicate) = &fault.predicate {
                if final_term_bits(&self.terms, predicate) != Some(1) {
                    return Err(ProofObligationError::InvalidFault {
                        index,
                        reason: "fault predicate is absent or not one bit".to_owned(),
                    });
                }
                if !self.roots.iter().any(|root| {
                    matches!(root.kind, ProofRootKind::FaultPredicate { fault } if fault as usize == index)
                        && root.term == *predicate
                }) {
                    return Err(ProofObligationError::InvalidFault {
                        index,
                        reason: "fault predicate has no explicit root".to_owned(),
                    });
                }
            }
            if let Some(event) = fault.event {
                let Some(actual) = self.events.get(event as usize) else {
                    return Err(ProofObligationError::InvalidFault {
                        index,
                        reason: "fault refers to an absent event".to_owned(),
                    });
                };
                let Some(actual_kind) = proof_event_fault_kind(actual) else {
                    return Err(ProofObligationError::InvalidFault {
                        index,
                        reason: "fault refers to a non-faulting event".to_owned(),
                    });
                };
                if actual_kind != fault.kind.as_ref() {
                    return Err(ProofObligationError::InvalidFault {
                        index,
                        reason: "fault kind disagrees with its event".to_owned(),
                    });
                }
            }
        }
        validate_definedness_coverage(self)?;
        let statistics = proof_statistics(&self.terms)?;
        check_limit(
            ProofObligationResource::ExpressionDepth,
            statistics.max_depth,
            limits.max_expression_depth,
        )?;
        check_limit(
            ProofObligationResource::SymbolDependencies,
            statistics.symbol_dependencies.len(),
            limits.max_symbol_dependencies,
        )?;
        if self.statistics != statistics {
            return Err(ProofObligationError::InvalidTerm {
                term: "statistics".to_owned(),
                reason: "expression statistics disagree with the retained term DAG".to_owned(),
            });
        }
        Ok(())
    }
}

fn proof_event_fault_kind(event: &ProofExecutionEvent) -> Option<Option<&ProofFaultKind>> {
    match event {
        ProofExecutionEvent::Memory(event) => match &event.outcome {
            ProofEventOutcome::Fault { kind } => Some(kind.as_ref()),
            _ => None,
        },
        ProofExecutionEvent::Fence { outcome, .. } => match outcome {
            ProofEventOutcome::Fault { kind } => Some(kind.as_ref()),
            _ => None,
        },
    }
}

fn validate_definedness_coverage(obligation: &ProofObligation) -> Result<(), ProofObligationError> {
    // Recompute partiality from the admitted wire terms rather than trusting a
    // producer-side arena property that is not part of this artifact.
    let may_be_invalid = proof_partiality(&obligation.terms)?;

    let covered: BTreeSet<_> = obligation
        .roots
        .iter()
        .filter_map(|root| match &root.kind {
            ProofRootKind::Definedness { subject } => subject.index(),
            _ => None,
        })
        .collect();
    let missing = |name: &ProofTermName| {
        let index = name
            .index()
            .expect("observed term names were validated before coverage");
        may_be_invalid[index] && !covered.contains(&index)
    };

    for (index, root) in obligation.roots.iter().enumerate() {
        if !matches!(root.kind, ProofRootKind::Definedness { .. }) && missing(&root.term) {
            return Err(ProofObligationError::InvalidRoot {
                index,
                reason: format!(
                    "observed partial term {} has no definedness root",
                    root.term
                ),
            });
        }
    }
    for (index, event) in obligation.events.iter().enumerate() {
        if let Some(term) = proof_event_terms(event)
            .into_iter()
            .find(|term| missing(term))
        {
            return Err(ProofObligationError::InvalidEvent {
                index,
                reason: format!("observed partial term {term} has no definedness root"),
            });
        }
    }
    Ok(())
}

fn proof_partiality(terms: &[ProofTerm]) -> Result<Vec<bool>, ProofObligationError> {
    let mut may_be_invalid = Vec::with_capacity(terms.len());
    for term in terms {
        let inherited = |name: &ProofTermName| {
            may_be_invalid[name
                .index()
                .expect("term names and topology were validated before coverage")]
        };
        let partial = match &term.op {
            ProofTermOp::Constant { .. } | ProofTermOp::Symbol { .. } | ProofTermOp::Choice(_) => {
                false
            }
            ProofTermOp::Binary { op, left, right } => {
                let operand_bits = final_term_bits(terms, left)
                    .expect("binary references were validated before coverage");
                let operation_partial = if operand_bits <= MAX_EXACT_BITS {
                    binop_may_be_invalid(
                        *op,
                        proof_exact_constant(terms, left),
                        proof_exact_constant(terms, right),
                        operand_bits,
                    )
                    .map_err(|error| {
                        invalid_term(term, format!("cannot derive definedness: {error}"))
                    })?
                } else {
                    wide_binary_may_be_invalid(terms, *op, right, operand_bits)
                };
                inherited(left) || inherited(right) || operation_partial
            }
            ProofTermOp::Unary { op, value } => {
                let operation_partial = if term.bits <= MAX_EXACT_BITS {
                    unop_may_be_invalid(*op, term.bits).map_err(|error| {
                        invalid_term(term, format!("cannot derive definedness: {error}"))
                    })?
                } else {
                    matches!(op, UnOp::Bswap) && !term.bits.is_multiple_of(8)
                };
                inherited(value) || operation_partial
            }
            ProofTermOp::Compare { left, right, .. } => inherited(left) || inherited(right),
            ProofTermOp::ZeroExtend { value }
            | ProofTermOp::SignExtend { value }
            | ProofTermOp::Truncate { value } => inherited(value),
            ProofTermOp::Select {
                condition,
                if_true,
                if_false,
            } => inherited(condition) || inherited(if_true) || inherited(if_false),
            ProofTermOp::SemanticProjection { arguments, .. } => arguments.iter().any(inherited),
            // `Defined` is a total meta-predicate over a possibly partial DAG.
            ProofTermOp::Defined { .. } => false,
        };
        may_be_invalid.push(partial);
    }
    Ok(may_be_invalid)
}

fn wide_binary_may_be_invalid(
    terms: &[ProofTerm],
    op: BinOp,
    right: &ProofTermName,
    bits: u16,
) -> bool {
    match op {
        BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror => {
            let Some(ProofTermOp::Constant { limbs }) =
                final_term(terms, right).map(|term| &term.op)
            else {
                return true;
            };
            limbs[0] >= u64::from(bits) || limbs[1..].iter().any(|limb| *limb != 0)
        }
        // Keep imported wide division conservative. The shadow has no wide division lowering.
        BinOp::UDiv | BinOp::URem | BinOp::SDiv | BinOp::SRem => true,
        _ => false,
    }
}

pub(crate) fn proof_term_is_potentially_invalid(
    obligation: &ProofObligation,
    name: &ProofTermName,
) -> Result<bool, ProofObligationError> {
    let Some(index) = name.index() else {
        return Ok(false);
    };
    Ok(proof_partiality(&obligation.terms)?
        .get(index)
        .copied()
        .unwrap_or(false))
}

pub(crate) fn proof_has_definedness_root(
    obligation: &ProofObligation,
    name: &ProofTermName,
) -> bool {
    obligation
        .roots
        .iter()
        .any(|root| matches!(&root.kind, ProofRootKind::Definedness { subject } if subject == name))
}

fn proof_statistics(
    terms: &[ProofTerm],
) -> Result<ProofExpressionStatistics, ProofObligationError> {
    let partiality = proof_partiality(terms)?;
    let mut depths = Vec::with_capacity(terms.len());
    let mut dependency_edges = 0usize;
    let mut max_depth = 0usize;
    let mut operators =
        std::collections::BTreeMap::<&'static str, (ExpressionOperator, usize)>::new();
    let mut symbol_dependencies = Vec::new();
    let mut choice_terms = 0usize;
    for term in terms {
        let dependencies = proof_term_inputs(&term.op);
        dependency_edges = dependency_edges.saturating_add(dependencies.len());
        let depth = dependencies
            .iter()
            .filter_map(|dependency| dependency.index())
            .filter_map(|index| depths.get(index))
            .copied()
            .max()
            .unwrap_or(0usize)
            .saturating_add(1);
        depths.push(depth);
        max_depth = max_depth.max(depth);

        let operator = proof_term_operator(&term.op);
        operators
            .entry(operator.stable_name())
            .and_modify(|(_, count)| *count += 1)
            .or_insert((operator, 1));
        match term.op {
            ProofTermOp::Symbol { .. } => symbol_dependencies.push(term.name.clone()),
            ProofTermOp::Choice(_) => choice_terms += 1,
            _ => {}
        }
    }
    Ok(ProofExpressionStatistics {
        unique_terms: terms.len(),
        dependency_edges,
        max_depth,
        operators: operators
            .into_values()
            .map(|(operator, count)| ExpressionOperatorCount { operator, count })
            .collect(),
        symbol_dependencies,
        choice_terms,
        potentially_invalid_terms: partiality.into_iter().filter(|partial| *partial).count(),
    })
}

fn proof_term_inputs(op: &ProofTermOp) -> Vec<&ProofTermName> {
    match op {
        ProofTermOp::Constant { .. } | ProofTermOp::Symbol { .. } | ProofTermOp::Choice(_) => {
            Vec::new()
        }
        ProofTermOp::Binary { left, right, .. } | ProofTermOp::Compare { left, right, .. } => {
            vec![left, right]
        }
        ProofTermOp::Unary { value, .. }
        | ProofTermOp::ZeroExtend { value }
        | ProofTermOp::SignExtend { value }
        | ProofTermOp::Truncate { value }
        | ProofTermOp::Defined { value } => vec![value],
        ProofTermOp::Select {
            condition,
            if_true,
            if_false,
        } => vec![condition, if_true, if_false],
        ProofTermOp::SemanticProjection { arguments, .. } => arguments.iter().collect(),
    }
}

fn proof_term_operator(op: &ProofTermOp) -> ExpressionOperator {
    match op {
        ProofTermOp::Constant { .. } => ExpressionOperator::Constant,
        ProofTermOp::Symbol { .. } => ExpressionOperator::Symbol,
        ProofTermOp::Choice(_) => ExpressionOperator::Choice,
        ProofTermOp::Binary { op, .. } => ExpressionOperator::Binary(*op),
        ProofTermOp::Unary { op, .. } => ExpressionOperator::Unary(*op),
        ProofTermOp::Compare { op, .. } => ExpressionOperator::Compare(*op),
        ProofTermOp::ZeroExtend { .. } => ExpressionOperator::ZeroExtend,
        ProofTermOp::SignExtend { .. } => ExpressionOperator::SignExtend,
        ProofTermOp::Truncate { .. } => ExpressionOperator::Truncate,
        ProofTermOp::Select { .. } => ExpressionOperator::Select,
        ProofTermOp::Defined { .. } => ExpressionOperator::Defined,
        ProofTermOp::SemanticProjection { .. } => ExpressionOperator::SemanticProjection,
    }
}

fn proof_exact_constant(terms: &[ProofTerm], name: &ProofTermName) -> Option<ExactBitVec> {
    let term = final_term(terms, name)?;
    let ProofTermOp::Constant { limbs } = &term.op else {
        return None;
    };
    ExactBitVec::new(term.bits, limbs).ok()
}

fn proof_event_terms(event: &ProofExecutionEvent) -> Vec<&ProofTermName> {
    let ProofExecutionEvent::Memory(event) = event else {
        return Vec::new();
    };
    let mut values = Vec::new();
    match &event.operation {
        ProofMemoryOperation::AtomicRmw { event, .. }
        | ProofMemoryOperation::AtomicCmpxchg { event }
        | ProofMemoryOperation::LoadExclusive { event }
        | ProofMemoryOperation::StoreExclusive { event } => {
            let inputs = event.inputs();
            values.extend(
                [
                    inputs.predicate.as_ref(),
                    inputs.dynamic_transfer_mask.as_ref(),
                    inputs.false_data_passthrough.as_ref(),
                    inputs.false_status_passthrough.as_ref(),
                ]
                .into_iter()
                .flatten(),
            );
        }
        ProofMemoryOperation::Load { .. }
        | ProofMemoryOperation::Store { .. }
        | ProofMemoryOperation::WriteProbe { .. } => {}
    }
    values.extend(
        [
            event.address.as_ref(),
            event.value.as_ref(),
            event.expected.as_ref(),
            event.desired.as_ref(),
            event.condition.as_ref(),
            event.result.as_ref(),
            event.status.as_ref(),
        ]
        .into_iter()
        .flatten(),
    );
    values
}

fn validate_term(
    terms: &[ProofTerm],
    index: usize,
    term: &ProofTerm,
    constant_limbs: &mut usize,
    string_bytes: &mut usize,
    limits: &ProofObligationLimits,
) -> Result<(), ProofObligationError> {
    let prior = |name: &ProofTermName| {
        prior_term_bits(terms, index, name).ok_or_else(|| {
            ProofObligationError::InvalidTermReference {
                term: term.name.0.clone(),
                referenced: name.0.clone(),
            }
        })
    };
    match &term.op {
        ProofTermOp::Constant { limbs } => {
            validate_limbs(term.bits, limbs).map_err(|reason| invalid_term(term, reason))?;
            add_limited(
                constant_limbs,
                limbs.len(),
                ProofObligationResource::ConstantLimbs,
                limits.max_constant_limbs,
            )?;
        }
        ProofTermOp::Symbol { name } => {
            if let Some(name) = name {
                if name.is_empty() {
                    return Err(invalid_term(term, "named symbol is empty"));
                }
                add_limited(
                    string_bytes,
                    name.len(),
                    ProofObligationResource::StringBytes,
                    limits.max_string_bytes,
                )?;
            }
        }
        ProofTermOp::Choice(choice) => validate_choice(term, choice, constant_limbs, limits)?,
        ProofTermOp::Binary { op, left, right } => {
            let left_bits = prior(left)?;
            let right_bits = prior(right)?;
            if left_bits != right_bits {
                return Err(invalid_term(term, "binary operand widths differ"));
            }
            let expected = match op {
                BinOp::MulWideU | BinOp::MulWideS => left_bits.checked_mul(2),
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::UDiv
                | BinOp::SDiv
                | BinOp::URem
                | BinOp::SRem
                | BinOp::And
                | BinOp::Or
                | BinOp::Xor
                | BinOp::AndNot
                | BinOp::OrNot
                | BinOp::Xnor
                | BinOp::Shl
                | BinOp::LShr
                | BinOp::AShr
                | BinOp::Rol
                | BinOp::Ror
                | BinOp::SMin
                | BinOp::SMax
                | BinOp::UMin
                | BinOp::UMax
                | BinOp::AddSatS
                | BinOp::AddSatU
                | BinOp::SubSatS
                | BinOp::SubSatU => Some(left_bits),
                _ => None,
            };
            if expected != Some(term.bits) {
                return Err(invalid_term(term, "binary result width is inconsistent"));
            }
        }
        ProofTermOp::Unary { value, .. } => {
            if prior(value)? != term.bits {
                return Err(invalid_term(term, "unary width is inconsistent"));
            }
        }
        ProofTermOp::Compare { left, right, .. } => {
            if prior(left)? != prior(right)? || term.bits != 1 {
                return Err(invalid_term(term, "comparison widths are inconsistent"));
            }
        }
        ProofTermOp::ZeroExtend { value } | ProofTermOp::SignExtend { value } => {
            if prior(value)? >= term.bits {
                return Err(invalid_term(term, "extension does not widen"));
            }
        }
        ProofTermOp::Truncate { value } => {
            if prior(value)? <= term.bits {
                return Err(invalid_term(term, "truncation does not narrow"));
            }
        }
        ProofTermOp::Select {
            condition,
            if_true,
            if_false,
        } => {
            if prior(condition)? != 1
                || prior(if_true)? != term.bits
                || prior(if_false)? != term.bits
            {
                return Err(invalid_term(term, "select widths are inconsistent"));
            }
        }
        ProofTermOp::SemanticProjection {
            namespace,
            operation,
            revision,
            arguments,
            ..
        } => {
            if namespace.is_empty() || operation.is_empty() || *revision == 0 {
                return Err(invalid_term(term, "invalid semantic operation identity"));
            }
            add_limited(
                string_bytes,
                namespace.len().saturating_add(operation.len()),
                ProofObligationResource::StringBytes,
                limits.max_string_bytes,
            )?;
            for argument in arguments {
                prior(argument)?;
            }
        }
        ProofTermOp::Defined { value } => {
            prior(value)?;
            if term.bits != 1 {
                return Err(invalid_term(term, "definedness predicate is not one bit"));
            }
        }
    }
    Ok(())
}

fn validate_term_metadata(
    term: &ProofTerm,
    origins: &mut usize,
    string_bytes: &mut usize,
    limits: &ProofObligationLimits,
) -> Result<(), ProofObligationError> {
    term.metadata
        .fidelity
        .validate()
        .map_err(|error| invalid_term(term, format!("invalid fidelity: {error}")))?;
    add_limited(
        origins,
        term.metadata.provenance.origins.len(),
        ProofObligationResource::Origins,
        limits.max_origins,
    )?;
    if term
        .metadata
        .provenance
        .origins
        .windows(2)
        .any(|pair| pair[0] >= pair[1])
    {
        return Err(invalid_term(
            term,
            "provenance origins are not strictly sorted and unique",
        ));
    }
    for origin in &term.metadata.provenance.origins {
        match origin {
            SymbolicOrigin::SemanticSite(site) => {
                site.validate_with_limits(&ResourceLimits::STANDARD)
                    .map_err(|error| {
                        invalid_term(term, format!("invalid semantic site: {error}"))
                    })?;
                add_limited(
                    string_bytes,
                    site.program().name().len(),
                    ProofObligationResource::StringBytes,
                    limits.max_string_bytes,
                )?;
            }
            SymbolicOrigin::ArchitecturalInput { bits, .. }
            | SymbolicOrigin::BlockInput { bits, .. }
            | SymbolicOrigin::ArchitecturalUnknown { bits, .. } => {
                if *bits == 0 || *bits > MAX_EXPR_BITS {
                    return Err(invalid_term(term, "origin has an invalid register width"));
                }
            }
        }
    }
    Ok(())
}

fn validate_choice(
    term: &ProofTerm,
    choice: &ProofChoice,
    constant_limbs: &mut usize,
    limits: &ProofObligationLimits,
) -> Result<(), ProofObligationError> {
    if choice.scope.requires_correlation_key() != choice.correlation.is_some() {
        return Err(invalid_term(
            term,
            "choice correlation key disagrees with scope",
        ));
    }
    let mut validate = |limbs: &[u64]| {
        validate_limbs(term.bits, limbs).map_err(|reason| invalid_term(term, reason))?;
        add_limited(
            constant_limbs,
            limbs.len(),
            ProofObligationResource::ConstantLimbs,
            limits.max_constant_limbs,
        )
    };
    match &choice.domain {
        ProofChoiceDomain::Any => {}
        ProofChoiceDomain::Masked {
            known_zero,
            known_one,
        } => {
            validate(known_zero)?;
            validate(known_one)?;
            if known_zero
                .iter()
                .zip(known_one)
                .any(|(zero, one)| zero & one != 0)
            {
                return Err(invalid_term(term, "choice masks overlap"));
            }
        }
        ProofChoiceDomain::UnsignedRange { min, max } => {
            validate(min)?;
            validate(max)?;
            if compare_limbs(min, max).is_gt() {
                return Err(invalid_term(term, "choice range is inverted"));
            }
        }
        ProofChoiceDomain::Finite(values) => {
            if values.is_empty() {
                return Err(invalid_term(term, "finite choice domain is empty"));
            }
            for value in values {
                validate(value)?;
            }
        }
    }
    Ok(())
}

fn validate_event(terms: &[ProofTerm], event: &ProofExecutionEvent) -> Result<(), String> {
    let ProofExecutionEvent::Memory(event) = event else {
        let (outcome, visibility) = match event {
            ProofExecutionEvent::Fence {
                outcome,
                visibility,
                ..
            } => (outcome, visibility),
            ProofExecutionEvent::Memory(_) => unreachable!("handled by the let-else pattern"),
        };
        validate_outcome(outcome)?;
        if !matches!(outcome, ProofEventOutcome::Applied)
            && *visibility != EventVisibility::AttemptedOnly
        {
            return Err("non-applied fence is marked visible".to_owned());
        }
        return Ok(());
    };

    let (request, kind, mutation) = match &event.operation {
        ProofMemoryOperation::Load { request } => (request, MemoryEventKind::Read, false),
        ProofMemoryOperation::Store { request } => (request, MemoryEventKind::Write, true),
        ProofMemoryOperation::WriteProbe { request } => {
            (request, MemoryEventKind::WriteProbe, false)
        }
        ProofMemoryOperation::AtomicRmw { event, .. } => {
            validate_memory_contract(terms, event, MemoryEventKind::ReadModifyWrite)?;
            (event.request(), MemoryEventKind::ReadModifyWrite, true)
        }
        ProofMemoryOperation::AtomicCmpxchg { event } => {
            validate_memory_contract(terms, event, MemoryEventKind::CompareExchange)?;
            (event.request(), MemoryEventKind::CompareExchange, true)
        }
        ProofMemoryOperation::LoadExclusive { event } => {
            validate_memory_contract(terms, event, MemoryEventKind::LoadExclusive)?;
            (event.request(), MemoryEventKind::LoadExclusive, false)
        }
        ProofMemoryOperation::StoreExclusive { event } => {
            validate_memory_contract(terms, event, MemoryEventKind::StoreExclusive)?;
            (event.request(), MemoryEventKind::StoreExclusive, true)
        }
    };
    if matches!(
        kind,
        MemoryEventKind::Read | MemoryEventKind::Write | MemoryEventKind::WriteProbe
    ) {
        request
            .validate_for(kind)
            .map_err(|error| format!("invalid memory request: {error}"))?;
    }
    match (&request.guard, &event.condition) {
        (GuardPolicy::Unconditional, None) | (GuardPolicy::Conditional { .. }, Some(_)) => {}
        (GuardPolicy::Unconditional, Some(_)) => {
            return Err("unconditional event retains a condition".to_owned());
        }
        (GuardPolicy::Conditional { .. }, None) => {
            return Err("conditional event lost its predicate".to_owned());
        }
        _ => return Err("unsupported future guard policy".to_owned()),
    }
    if event.address.is_none() && matches!(request.guard, GuardPolicy::Unconditional) {
        return Err("unconditional event lost its address".to_owned());
    }
    let bits = |name: &ProofTermName| {
        final_term_bits(terms, name).ok_or_else(|| format!("unknown term {name}"))
    };
    if let Some(address) = &event.address
        && bits(address)? != request.address_width_bits
    {
        return Err("event address width mismatch".to_owned());
    }
    if let Some(condition) = &event.condition
        && bits(condition)? != 1
    {
        return Err("event condition is not one bit".to_owned());
    }
    for value in [&event.value, &event.expected, &event.desired]
        .into_iter()
        .flatten()
    {
        if bits(value)? != request.data_width_bits {
            return Err("event data width mismatch".to_owned());
        }
    }
    if let Some(result) = &event.result
        && !matches!(event.outcome, ProofEventOutcome::InvalidResult)
        && bits(result)? != request.data_width_bits
    {
        return Err("event result width mismatch".to_owned());
    }
    if let Some(status) = &event.status
        && !matches!(event.outcome, ProofEventOutcome::InvalidResult)
        && bits(status)? != 1
    {
        return Err("event status is not one bit".to_owned());
    }
    validate_event_shape(event)?;
    validate_outcome(&event.outcome)?;
    if matches!(event.outcome, ProofEventOutcome::Suppressed) {
        if !matches!(
            request.guard,
            GuardPolicy::Conditional {
                false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                ..
            }
        ) {
            return Err("suppressed outcome disagrees with guard contract".to_owned());
        }
        let condition = event
            .condition
            .as_ref()
            .expect("the conditional-guard check retained a predicate");
        let Some(term) = final_term(terms, condition) else {
            return Err("suppressed condition refers to an unknown term".to_owned());
        };
        if !matches!(&term.op, ProofTermOp::Constant { limbs } if limbs.iter().all(|limb| *limb == 0))
        {
            return Err("suppressed outcome predicate is not constant false".to_owned());
        }
    }
    match event.outcome {
        ProofEventOutcome::Applied => {
            if event.visibility == EventVisibility::AttemptedOnly {
                return Err("applied event is only attempted".to_owned());
            }
            if !mutation
                && matches!(
                    event.visibility,
                    EventVisibility::RolledBack
                        | EventVisibility::OptionallyVisible
                        | EventVisibility::UnknownIfNonFaulting
                )
            {
                return Err("non-mutation event has mutation visibility".to_owned());
            }
        }
        ProofEventOutcome::Suppressed
        | ProofEventOutcome::Fault { .. }
        | ProofEventOutcome::Unsupported
        | ProofEventOutcome::PolicyError
        | ProofEventOutcome::InvalidResult => {
            if event.visibility != EventVisibility::AttemptedOnly {
                return Err("non-applied event is marked visible".to_owned());
            }
        }
    }
    Ok(())
}

fn validate_event_shape(event: &ProofMemoryEvent) -> Result<(), String> {
    let applied = matches!(event.outcome, ProofEventOutcome::Applied);
    match &event.operation {
        ProofMemoryOperation::Load { .. } => {
            if event.value.is_some()
                || event.expected.is_some()
                || event.desired.is_some()
                || event.status.is_some()
                || (applied && event.result.is_none())
            {
                return Err("load event has an invalid operand/result shape".to_owned());
            }
        }
        ProofMemoryOperation::Store { .. } => {
            if event.expected.is_some()
                || event.desired.is_some()
                || event.result.is_some()
                || event.status.is_some()
                || (applied && event.value.is_none())
            {
                return Err("store event has an invalid operand/result shape".to_owned());
            }
        }
        ProofMemoryOperation::WriteProbe { .. } => {
            if event.value.is_some()
                || event.expected.is_some()
                || event.desired.is_some()
                || event.result.is_some()
                || event.status.is_some()
            {
                return Err("write-probe event has an invalid operand/result shape".to_owned());
            }
        }
        ProofMemoryOperation::AtomicRmw { .. } => {
            if event.expected.is_some()
                || event.desired.is_some()
                || event.status.is_some()
                || (applied && (event.value.is_none() || event.result.is_none()))
            {
                return Err("atomic RMW event has an invalid operand/result shape".to_owned());
            }
        }
        ProofMemoryOperation::AtomicCmpxchg { .. } => {
            if event.value.is_some()
                || (applied
                    && (event.expected.is_none()
                        || event.desired.is_none()
                        || event.result.is_none()
                        || event.status.is_none()))
            {
                return Err("compare-exchange event has an invalid operand/result shape".to_owned());
            }
        }
        ProofMemoryOperation::LoadExclusive { .. } => {
            if event.value.is_some()
                || event.expected.is_some()
                || event.desired.is_some()
                || event.status.is_some()
                || (applied && event.result.is_none())
            {
                return Err("load-exclusive event has an invalid operand/result shape".to_owned());
            }
        }
        ProofMemoryOperation::StoreExclusive { .. } => {
            if event.expected.is_some()
                || event.desired.is_some()
                || event.result.is_some()
                || (applied && (event.value.is_none() || event.status.is_none()))
            {
                return Err("store-exclusive event has an invalid operand/result shape".to_owned());
            }
        }
    }
    if applied && event.address.is_none() {
        return Err("applied event has no address".to_owned());
    }
    Ok(())
}

fn count_event_resources(
    event: &ProofExecutionEvent,
    constant_limbs: &mut usize,
    string_bytes: &mut usize,
    limits: &ProofObligationLimits,
) -> Result<(), ProofObligationError> {
    match event {
        ProofExecutionEvent::Memory(event) => {
            let request = match &event.operation {
                ProofMemoryOperation::Load { request }
                | ProofMemoryOperation::Store { request }
                | ProofMemoryOperation::WriteProbe { request } => request,
                ProofMemoryOperation::AtomicRmw { event, .. }
                | ProofMemoryOperation::AtomicCmpxchg { event }
                | ProofMemoryOperation::LoadExclusive { event }
                | ProofMemoryOperation::StoreExclusive { event } => event.request(),
            };
            count_request_resources(request, constant_limbs, string_bytes, limits)?;
            count_outcome_strings(&event.outcome, string_bytes, limits)
        }
        ProofExecutionEvent::Fence { outcome, .. } => {
            count_outcome_strings(outcome, string_bytes, limits)
        }
    }
}

fn count_request_resources(
    request: &MemoryAccessRequest,
    constant_limbs: &mut usize,
    string_bytes: &mut usize,
    limits: &ProofObligationLimits,
) -> Result<(), ProofObligationError> {
    if let AddressSpaceResolution::Resolved { name, .. } = &request.space_resolution {
        add_limited(
            string_bytes,
            name.len(),
            ProofObligationResource::StringBytes,
            limits.max_string_bytes,
        )?;
    }
    if let TransferMask::Constant { enabled, .. } = &request.transfer_mask {
        add_limited(
            constant_limbs,
            enabled.limbs().len(),
            ProofObligationResource::ConstantLimbs,
            limits.max_constant_limbs,
        )?;
    }
    if let GuardPolicy::Conditional {
        false_load: FalseLoadValue::Constant(value),
        ..
    } = &request.guard
    {
        add_limited(
            constant_limbs,
            value.limbs().len(),
            ProofObligationResource::ConstantLimbs,
            limits.max_constant_limbs,
        )?;
    }
    Ok(())
}

fn count_outcome_strings(
    outcome: &ProofEventOutcome,
    string_bytes: &mut usize,
    limits: &ProofObligationLimits,
) -> Result<(), ProofObligationError> {
    if let ProofEventOutcome::Fault { kind: Some(kind) } = outcome {
        add_limited(
            string_bytes,
            kind.name.len(),
            ProofObligationResource::StringBytes,
            limits.max_string_bytes,
        )?;
    }
    Ok(())
}

fn validate_memory_contract(
    terms: &[ProofTerm],
    event: &MemoryEventContract<ProofTermName>,
    expected_kind: MemoryEventKind,
) -> Result<(), String> {
    if event.descriptor().kind != expected_kind {
        return Err("memory event kind disagrees with operation".to_owned());
    }
    event
        .request()
        .validate_event(event.descriptor())
        .map_err(|error| format!("invalid memory event contract: {error}"))?;
    if event.descriptor().bindings != event.inputs().descriptor_bindings() {
        return Err("memory event bindings disagree with retained inputs".to_owned());
    }
    let bits = |name: &ProofTermName| {
        final_term_bits(terms, name).ok_or_else(|| format!("unknown event-input term {name}"))
    };
    if let Some(predicate) = &event.inputs().predicate
        && bits(predicate)? != 1
    {
        return Err("memory predicate is not one bit".to_owned());
    }
    if let Some(passthrough) = &event.inputs().false_data_passthrough
        && bits(passthrough)? != event.request().data_width_bits
    {
        return Err("memory passthrough width mismatch".to_owned());
    }
    if let Some(passthrough) = &event.inputs().false_status_passthrough
        && bits(passthrough)? != 1
    {
        return Err("memory status passthrough width mismatch".to_owned());
    }
    if let Some(mask) = &event.inputs().dynamic_transfer_mask {
        let actual = bits(mask)?;
        let expected = match event.request().transfer_mask {
            TransferMask::Dynamic {
                unit: TransferMaskUnit::Bit,
            } => event.request().data_width_bits,
            TransferMask::Dynamic {
                unit: TransferMaskUnit::Byte,
            } => event.request().data_width_bits / 8,
            _ => return Err("dynamic memory mask input has no dynamic mask request".to_owned()),
        };
        if actual != expected {
            return Err(format!(
                "dynamic memory mask width mismatch: expected {expected}, got {actual}"
            ));
        }
    }
    Ok(())
}

fn validate_outcome(outcome: &ProofEventOutcome) -> Result<(), String> {
    if let ProofEventOutcome::Fault { kind: Some(kind) } = outcome
        && kind.name.is_empty()
    {
        return Err("fault outcome has an empty name".to_owned());
    }
    Ok(())
}

fn validate_limbs(bits: u16, limbs: &[u64]) -> Result<(), String> {
    let expected = usize::from(bits.div_ceil(64));
    if limbs.len() != expected {
        return Err(format!(
            "{bits}-bit value has {} limbs, expected {expected}",
            limbs.len()
        ));
    }
    if !bits.is_multiple_of(64) && limbs.last().is_some_and(|high| high >> (bits % 64) != 0) {
        return Err(format!("value has bits outside its {bits}-bit width"));
    }
    Ok(())
}

fn compare_limbs(left: &[u64], right: &[u64]) -> std::cmp::Ordering {
    left.iter().rev().cmp(right.iter().rev())
}

fn invalid_term(term: &ProofTerm, reason: impl Into<String>) -> ProofObligationError {
    ProofObligationError::InvalidTerm {
        term: term.name.0.clone(),
        reason: reason.into(),
    }
}

fn prior_term_bits(terms: &[ProofTerm], current: usize, name: &ProofTermName) -> Option<u16> {
    let index = name.index()?;
    if index >= current {
        return None;
    }
    terms.get(index).map(|term| term.bits)
}

fn final_term<'a>(terms: &'a [ProofTerm], name: &ProofTermName) -> Option<&'a ProofTerm> {
    let index = name.index()?;
    terms.get(index).filter(|term| term.name == *name)
}

fn final_term_bits(terms: &[ProofTerm], name: &ProofTermName) -> Option<u16> {
    final_term(terms, name).map(|term| term.bits)
}

fn require_predicate_root(index: usize, bits: u16) -> Result<(), ProofObligationError> {
    if bits != 1 {
        return Err(ProofObligationError::InvalidRoot {
            index,
            reason: format!("predicate root is {bits} bits"),
        });
    }
    Ok(())
}

fn check_limit(
    resource: ProofObligationResource,
    attempted: usize,
    limit: usize,
) -> Result<(), ProofObligationError> {
    if attempted > limit {
        return Err(ProofObligationError::LimitExceeded {
            resource,
            attempted,
            limit,
        });
    }
    Ok(())
}

fn add_limited(
    used: &mut usize,
    amount: usize,
    resource: ProofObligationResource,
    limit: usize,
) -> Result<(), ProofObligationError> {
    let attempted = used.checked_add(amount).unwrap_or(usize::MAX);
    check_limit(resource, attempted, limit)?;
    *used = attempted;
    Ok(())
}

#[cfg(feature = "serde")]
fn validate_obligation_header(
    artifact: &ProofObligationArtifact,
) -> Result<(), ProofObligationError> {
    if artifact.schema != PROOF_OBLIGATION_ARTIFACT_SCHEMA {
        return Err(ProofObligationError::WrongSchema {
            found: artifact.schema.clone(),
        });
    }
    if artifact.version.major != PROOF_OBLIGATION_ARTIFACT_VERSION.major {
        return Err(ProofObligationError::IncompatibleMajor {
            found: artifact.version.major,
            supported: PROOF_OBLIGATION_ARTIFACT_VERSION.major,
        });
    }
    if artifact.version.minor > PROOF_OBLIGATION_ARTIFACT_VERSION.minor {
        return Err(ProofObligationError::UnsupportedMinor {
            found: artifact.version.minor,
            supported: PROOF_OBLIGATION_ARTIFACT_VERSION.minor,
        });
    }
    if artifact.core_canonical_wire_revision != architectura_core::CORE_CANONICAL_WIRE_REVISION {
        return Err(ProofObligationError::WrongCoreCanonicalWireRevision {
            found: artifact.core_canonical_wire_revision,
            supported: architectura_core::CORE_CANONICAL_WIRE_REVISION,
        });
    }
    Ok(())
}

#[cfg(feature = "serde")]
#[derive(Deserialize)]
struct ProofObligationHeader {
    schema: String,
    version: ProofObligationArtifactVersion,
    core_canonical_wire_revision: u16,
    #[serde(rename = "payload")]
    _payload: serde::de::IgnoredAny,
}

#[cfg(feature = "serde")]
fn parse_obligation<T: serde::de::DeserializeOwned>(
    input: &str,
    format: ProofObligationFormat,
) -> Result<T, ProofObligationError> {
    match format {
        ProofObligationFormat::Json => {
            serde_json::from_str(input).map_err(|error| obligation_syntax(format, error))
        }
        ProofObligationFormat::Ron => {
            ron::from_str(input).map_err(|error| obligation_syntax(format, error))
        }
    }
}

#[cfg(feature = "serde")]
fn load_obligation(
    input: &str,
    format: ProofObligationFormat,
    limits: &ProofObligationLimits,
) -> Result<ProofObligationArtifact, ProofObligationError> {
    check_limit(
        ProofObligationResource::InputBytes,
        input.len(),
        limits.max_input_bytes,
    )?;
    let header: ProofObligationHeader = parse_obligation(input, format)?;
    if header.schema != PROOF_OBLIGATION_ARTIFACT_SCHEMA {
        return Err(ProofObligationError::WrongSchema {
            found: header.schema,
        });
    }
    if header.version.major != PROOF_OBLIGATION_ARTIFACT_VERSION.major {
        return Err(ProofObligationError::IncompatibleMajor {
            found: header.version.major,
            supported: PROOF_OBLIGATION_ARTIFACT_VERSION.major,
        });
    }
    if header.version.minor > PROOF_OBLIGATION_ARTIFACT_VERSION.minor {
        return Err(ProofObligationError::UnsupportedMinor {
            found: header.version.minor,
            supported: PROOF_OBLIGATION_ARTIFACT_VERSION.minor,
        });
    }
    if header.core_canonical_wire_revision != architectura_core::CORE_CANONICAL_WIRE_REVISION {
        return Err(ProofObligationError::WrongCoreCanonicalWireRevision {
            found: header.core_canonical_wire_revision,
            supported: architectura_core::CORE_CANONICAL_WIRE_REVISION,
        });
    }
    let artifact: ProofObligationArtifact = parse_obligation(input, format)?;
    artifact.validate(limits)?;
    Ok(artifact)
}

#[cfg(feature = "serde")]
fn obligation_syntax(
    format: ProofObligationFormat,
    error: impl fmt::Display,
) -> ProofObligationError {
    ProofObligationError::Syntax {
        format,
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::ir::ParentReg;
    use architectura_core::{
        AddrSpace, ChoiceDomain, ChoiceKind, ChoiceTemplate, MemoryEndian, RegisterId,
    };

    use super::*;

    fn obligation_fixture() -> (ExprArena, PathResult) {
        let mut arena = ExprArena::new(128);
        let x = arena.named_symbol("x", 32).unwrap();
        let y = arena.named_symbol("y", 32).unwrap();
        let choice = arena
            .choice(
                ChoiceTemplate::new(
                    ChoiceKind::ImplementationDefined,
                    ChoiceScope::MachineProfile,
                    Some(ChoiceKey(7)),
                    ChoiceDomain::UnsignedRange {
                        min: &[1],
                        max: &[9],
                    },
                )
                .resolve(32),
            )
            .unwrap();
        let quotient = arena.binary(BinOp::UDiv, x, y).unwrap();
        let sum = arena.binary(BinOp::Add, quotient, choice).unwrap();
        let predicate = arena.compare(CmpOp::SLt, sum, x).unwrap();
        let request = MemoryAccessRequest::new(AddrSpace::Data, 32, 32, 8, MemoryEndian::Little);
        let event = SymbolicExecutionEvent::Memory(crate::symex::SymbolicMemoryEvent {
            operation: SymbolicMemoryOperation::Load { request },
            address: Some(x),
            value: None,
            expected: None,
            desired: None,
            condition: None,
            result: Some(sum),
            status: None,
            outcome: SymbolicEventOutcome::Applied,
            visibility: EventVisibility::Visible,
        });
        let register = ParentReg {
            id: RegisterId::physical(1, 9),
            bits: 32,
        };
        let path = PathResult {
            ordinal: 3,
            exit: PathExit::Return { target: Some(sum) },
            constraints: vec![predicate],
            registers: BTreeMap::from([(register, sum)]),
            state_delta: crate::symex::SymbolicStateDelta::Unavailable,
            exceptional: Vec::new(),
            events: vec![event],
            steps: 1,
            memory_events: 1,
            memory_bytes: 4,
            block_visits: BTreeMap::new(),
        };
        (arena, path)
    }

    #[test]
    fn path_projection_is_topological_shared_typed_and_deterministic() {
        let (mut arena, path) = obligation_fixture();
        // Unreachable allocation must not perturb obligation-local naming.
        let _unrelated = arena.named_symbol("unrelated", 511).unwrap();
        let first =
            ProofObligation::from_path(&arena, &path, &ProofObligationLimits::default()).unwrap();
        let second =
            ProofObligation::from_path(&arena, &path, &ProofObligationLimits::default()).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.path_ordinal, 3);
        assert!(first
            .terms
            .iter()
            .enumerate()
            .all(|(index, term)| term.name == ProofTermName::for_index(index)));
        assert!(first.terms.iter().any(|term| matches!(
            term.op,
            ProofTermOp::Compare {
                op: CmpOp::SLt | CmpOp::SLe | CmpOp::SGt | CmpOp::SGe,
                ..
            }
        )));
        assert!(first.terms.iter().any(|term| matches!(
            &term.op,
            ProofTermOp::Choice(ProofChoice {
                scope: ChoiceScope::MachineProfile,
                correlation: Some(ChoiceKey(7)),
                ..
            })
        )));
        assert!(first
            .roots
            .iter()
            .any(|root| matches!(root.kind, ProofRootKind::Definedness { .. })));
        assert_eq!(first.events.len(), 1);

        let add_count = first
            .terms
            .iter()
            .filter(|term| matches!(term.op, ProofTermOp::Binary { op: BinOp::Add, .. }))
            .count();
        assert_eq!(add_count, 1, "shared outputs must retain one DAG node");
    }

    #[derive(Default)]
    struct CountingSink {
        terms: usize,
        inputs: usize,
        roots: usize,
        events: usize,
        faults: usize,
        statistics: usize,
    }

    impl ProofObligationSink for CountingSink {
        type Error = std::convert::Infallible;

        fn term(&mut self, _term: &ProofTerm) -> Result<(), Self::Error> {
            self.terms += 1;
            Ok(())
        }

        fn input(&mut self, _input: &ProofInput) -> Result<(), Self::Error> {
            self.inputs += 1;
            Ok(())
        }

        fn root(&mut self, _root: &ProofRoot) -> Result<(), Self::Error> {
            self.roots += 1;
            Ok(())
        }

        fn event(&mut self, _event: &ProofExecutionEvent) -> Result<(), Self::Error> {
            self.events += 1;
            Ok(())
        }

        fn fault(&mut self, _fault: &ProofFault) -> Result<(), Self::Error> {
            self.faults += 1;
            Ok(())
        }

        fn statistics(
            &mut self,
            _statistics: &ProofExpressionStatistics,
        ) -> Result<(), Self::Error> {
            self.statistics += 1;
            Ok(())
        }
    }

    #[test]
    fn public_sink_never_exposes_arena_ids_or_private_expression_kinds() {
        let (arena, path) = obligation_fixture();
        let obligation =
            ProofObligation::from_path(&arena, &path, &ProofObligationLimits::default()).unwrap();
        let mut sink = CountingSink::default();
        obligation.emit_to(&mut sink).unwrap();
        assert_eq!(sink.terms, obligation.terms.len());
        assert_eq!(sink.inputs, obligation.inputs.len());
        assert_eq!(sink.roots, obligation.roots.len());
        assert_eq!(sink.events, obligation.events.len());
        assert_eq!(sink.faults, obligation.faults.len());
        assert_eq!(sink.statistics, 1);
    }

    #[test]
    fn explicit_fault_predicate_and_named_output_are_width_checked() {
        let mut arena = ExprArena::new(16);
        let byte = arena.named_symbol("byte", 8).unwrap();
        let predicate = arena.named_symbol("faulted", 1).unwrap();
        let mut builder = ProofObligationBuilder::new(&arena, 0);
        assert!(matches!(
            builder.assumption(byte),
            Err(ProofObligationError::InvalidPredicateWidth { actual: 8 })
        ));
        builder
            .fault_predicate(None, predicate)
            .unwrap()
            .output(ProofOutputKind::Named("result".to_owned()), byte)
            .unwrap();
        let obligation = builder.build(&ProofObligationLimits::default()).unwrap();
        assert!(obligation
            .roots
            .iter()
            .any(|root| matches!(root.kind, ProofRootKind::FaultPredicate { fault: 0 })));
    }

    #[test]
    fn caller_selected_inputs_and_outputs_form_a_deterministic_dependency_slice() {
        let mut arena = ExprArena::new(16);
        let left = arena.named_symbol("left", 32).unwrap();
        let right = arena.named_symbol("right", 32).unwrap();
        let _unrelated = arena.named_symbol("unrelated", 32).unwrap();
        let sum = arena.binary(BinOp::Add, left, right).unwrap();
        let left_symbol = arena.symbol_id(left).unwrap().unwrap();
        let limits = ProofObligationLimits::default();

        let build = || {
            let mut builder = ProofObligationBuilder::new(&arena, 9);
            builder
                .input_symbol(left_symbol)
                .unwrap()
                .output(ProofOutputKind::Named("sum".to_owned()), sum)
                .unwrap();
            builder.build(&limits).unwrap()
        };
        let first = build();
        let second = build();
        assert_eq!(first, second);
        assert_eq!(first.inputs.len(), 1);
        assert_eq!(first.statistics.unique_terms, 3);
        assert_eq!(first.statistics.max_depth, 2);
        assert_eq!(first.statistics.symbol_dependencies.len(), 2);
        assert!(!first.terms.iter().any(
            |term| matches!(&term.op, ProofTermOp::Symbol { name: Some(name) } if name == "unrelated")
        ));

        let mut duplicate = ProofObligationBuilder::new(&arena, 0);
        duplicate.input_symbol(left_symbol).unwrap();
        assert!(matches!(
            duplicate.input_symbol(left_symbol),
            Err(ProofObligationError::DuplicateInputSymbol { .. })
        ));
        let input_limit = ProofObligationLimits {
            max_inputs: 0,
            ..limits
        };
        let mut limited = ProofObligationBuilder::new(&arena, 0);
        limited.input_symbol(left_symbol).unwrap();
        assert!(matches!(
            limited.build(&input_limit),
            Err(ProofObligationError::LimitExceeded {
                resource: ProofObligationResource::Inputs,
                ..
            })
        ));
        let shallow = ProofObligationLimits {
            max_expression_depth: 1,
            ..limits
        };
        assert!(matches!(
            first.validate(&shallow),
            Err(ProofObligationError::LimitExceeded {
                resource: ProofObligationResource::ExpressionDepth,
                ..
            })
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn selected_input_and_statistics_round_trip_and_reject_hostile_metadata() {
        let mut arena = ExprArena::new(8);
        let input = arena.named_symbol("input", 16).unwrap();
        let symbol = arena.symbol_id(input).unwrap().unwrap();
        let limits = ProofObligationLimits::default();
        let mut builder = ProofObligationBuilder::new(&arena, 0);
        builder
            .input_symbol(symbol)
            .unwrap()
            .output(ProofOutputKind::Named("output".to_owned()), input)
            .unwrap();
        let artifact =
            ProofObligationArtifact::new(builder.build(&limits).unwrap(), &limits).unwrap();
        let json = artifact.to_json(&limits).unwrap();
        assert_eq!(
            ProofObligationArtifact::load_json(&json, &limits).unwrap(),
            artifact
        );

        let mut hostile = artifact;
        hostile.payload.inputs[0].bits = 8;
        assert!(matches!(
            hostile.validate(&limits),
            Err(ProofObligationError::InvalidRoot { reason, .. })
                if reason.contains("input metadata disagrees")
        ));
    }

    #[test]
    fn policy_fault_without_a_symbolic_cause_stays_predicate_less() {
        let mut arena = ExprArena::new(8);
        let address = arena.named_symbol("address", 64).unwrap();
        let kind = FaultKind::new("test.page", FaultTrigger::Page, FaultClass::Fault);
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little);
        let path = PathResult {
            ordinal: 0,
            exit: PathExit::Return { target: None },
            constraints: Vec::new(),
            registers: BTreeMap::new(),
            state_delta: crate::symex::SymbolicStateDelta::Unavailable,
            exceptional: Vec::new(),
            events: vec![SymbolicExecutionEvent::Memory(
                crate::symex::SymbolicMemoryEvent {
                    operation: SymbolicMemoryOperation::Load { request },
                    address: Some(address),
                    value: None,
                    expected: None,
                    desired: None,
                    condition: None,
                    result: None,
                    status: None,
                    outcome: SymbolicEventOutcome::Fault { kind: Some(kind) },
                    visibility: EventVisibility::AttemptedOnly,
                },
            )],
            steps: 1,
            memory_events: 1,
            memory_bytes: 4,
            block_visits: BTreeMap::new(),
        };
        let obligation =
            ProofObligation::from_path(&arena, &path, &ProofObligationLimits::default()).unwrap();
        assert!(matches!(
            obligation.faults.as_slice(),
            [ProofFault {
                kind: Some(ProofFaultKind { name, .. }),
                predicate: None,
                event: Some(0),
            }] if name == "test.page"
        ));
        assert!(!obligation
            .roots
            .iter()
            .any(|root| matches!(root.kind, ProofRootKind::FaultPredicate { .. })));
    }

    #[test]
    fn invalid_policy_result_retains_its_actual_width_and_typed_boundary() {
        let mut arena = ExprArena::new(8);
        let address = arena.named_symbol("address", 64).unwrap();
        let wrong = arena.named_symbol("wrong", 8).unwrap();
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little);
        let path = PathResult {
            ordinal: 0,
            exit: PathExit::PolicyError(crate::symex::PolicyError::rejected(
                crate::symex::PolicyDomain::Memory,
                "wrong width",
            )),
            constraints: Vec::new(),
            registers: BTreeMap::new(),
            state_delta: crate::symex::SymbolicStateDelta::Unavailable,
            exceptional: Vec::new(),
            events: vec![SymbolicExecutionEvent::Memory(
                crate::symex::SymbolicMemoryEvent {
                    operation: SymbolicMemoryOperation::Load { request },
                    address: Some(address),
                    value: None,
                    expected: None,
                    desired: None,
                    condition: None,
                    result: Some(wrong),
                    status: None,
                    outcome: SymbolicEventOutcome::InvalidResult,
                    visibility: EventVisibility::AttemptedOnly,
                },
            )],
            steps: 1,
            memory_events: 1,
            memory_bytes: 4,
            block_visits: BTreeMap::new(),
        };
        let obligation =
            ProofObligation::from_path(&arena, &path, &ProofObligationLimits::default()).unwrap();
        let ProofExecutionEvent::Memory(event) = &obligation.events[0] else {
            panic!("fixture event stays memory-typed");
        };
        assert!(matches!(event.outcome, ProofEventOutcome::InvalidResult));
        let result = event.result.as_ref().unwrap();
        assert_eq!(final_term_bits(&obligation.terms, result), Some(8));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn versioned_json_and_ron_round_trip_with_stable_bytes() {
        let (arena, path) = obligation_fixture();
        let limits = ProofObligationLimits::default();
        let obligation = ProofObligation::from_path(&arena, &path, &limits).unwrap();
        let artifact = ProofObligationArtifact::new(obligation, &limits).unwrap();
        let json = artifact.to_json(&limits).unwrap();
        let ron = artifact.to_ron(&limits).unwrap();
        assert_eq!(
            ProofObligationArtifact::load_json(&json, &limits).unwrap(),
            artifact
        );
        assert_eq!(
            ProofObligationArtifact::load_ron(&ron, &limits).unwrap(),
            artifact
        );
        assert_eq!(artifact.to_json(&limits).unwrap(), json);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn hostile_loading_checks_headers_topology_references_and_every_limit() {
        let (arena, path) = obligation_fixture();
        let standard = ProofObligationLimits::default();
        let obligation = ProofObligation::from_path(&arena, &path, &standard).unwrap();
        let artifact = ProofObligationArtifact::new(obligation, &standard).unwrap();
        let json = artifact.to_json(&standard).unwrap();

        let tiny_input = ProofObligationLimits {
            max_input_bytes: json.len() - 1,
            ..standard
        };
        assert!(matches!(
            ProofObligationArtifact::load_json(&json, &tiny_input),
            Err(ProofObligationError::LimitExceeded {
                resource: ProofObligationResource::InputBytes,
                ..
            })
        ));

        let mut wrong_schema = artifact.clone();
        wrong_schema.schema = "hostile".to_owned();
        let hostile = serde_json::to_string(&wrong_schema).unwrap();
        assert!(matches!(
            ProofObligationArtifact::load_json(&hostile, &standard),
            Err(ProofObligationError::WrongSchema { .. })
        ));

        let mut gap = artifact.clone();
        gap.payload.terms[0].name = ProofTermName("t9".to_owned());
        let hostile = serde_json::to_string(&gap).unwrap();
        assert!(matches!(
            ProofObligationArtifact::load_json(&hostile, &standard),
            Err(ProofObligationError::InvalidTermName { .. })
        ));

        let mut forward = artifact.clone();
        let binary = forward
            .payload
            .terms
            .iter_mut()
            .find(|term| matches!(term.op, ProofTermOp::Binary { .. }))
            .unwrap();
        if let ProofTermOp::Binary { left, .. } = &mut binary.op {
            *left = ProofTermName("t999".to_owned());
        }
        let hostile = serde_json::to_string(&forward).unwrap();
        assert!(matches!(
            ProofObligationArtifact::load_json(&hostile, &standard),
            Err(ProofObligationError::InvalidTermReference { .. })
        ));

        let mut uncovered_partial = artifact.clone();
        uncovered_partial
            .payload
            .roots
            .retain(|root| !matches!(root.kind, ProofRootKind::Definedness { .. }));
        let hostile = serde_json::to_string(&uncovered_partial).unwrap();
        assert!(matches!(
            ProofObligationArtifact::load_json(&hostile, &standard),
            Err(ProofObligationError::InvalidRoot { reason, .. })
                if reason.contains("has no definedness root")
        ));

        let mut forged_statistics = artifact.clone();
        forged_statistics.payload.statistics.max_depth += 1;
        assert!(matches!(
            forged_statistics.validate(&standard),
            Err(ProofObligationError::InvalidTerm { term, .. }) if term == "statistics"
        ));

        let mut forged_origin = artifact.clone();
        let origin = SymbolicOrigin::ArchitecturalInput {
            register: RegisterId::physical(1, 0),
            bits: 32,
        };
        forged_origin.payload.terms[0].metadata.provenance.origins = vec![origin.clone(), origin];
        assert!(matches!(
            forged_origin.validate(&standard),
            Err(ProofObligationError::InvalidTerm { .. })
        ));

        let mut bounded_origin = artifact.clone();
        bounded_origin.payload.terms[0].metadata.provenance.origins =
            vec![SymbolicOrigin::ArchitecturalInput {
                register: RegisterId::physical(1, 0),
                bits: 32,
            }];
        let no_origins = ProofObligationLimits {
            max_origins: 0,
            ..standard
        };
        assert!(matches!(
            bounded_origin.validate(&no_origins),
            Err(ProofObligationError::LimitExceeded {
                resource: ProofObligationResource::Origins,
                ..
            })
        ));

        for (limits, resource) in [
            (
                ProofObligationLimits {
                    max_terms: 0,
                    ..standard
                },
                ProofObligationResource::Terms,
            ),
            (
                ProofObligationLimits {
                    max_roots: 0,
                    ..standard
                },
                ProofObligationResource::Roots,
            ),
            (
                ProofObligationLimits {
                    max_events: 0,
                    ..standard
                },
                ProofObligationResource::Events,
            ),
            (
                ProofObligationLimits {
                    max_constant_limbs: 0,
                    ..standard
                },
                ProofObligationResource::ConstantLimbs,
            ),
            (
                ProofObligationLimits {
                    max_string_bytes: 0,
                    ..standard
                },
                ProofObligationResource::StringBytes,
            ),
        ] {
            assert!(matches!(
                artifact.validate(&limits),
                Err(ProofObligationError::LimitExceeded { resource: actual, .. }) if actual == resource
            ));
        }

        let mut faulted = artifact.clone();
        faulted.payload.faults.push(ProofFault {
            kind: None,
            predicate: None,
            event: None,
        });
        let fault_limit = ProofObligationLimits {
            max_faults: 0,
            ..standard
        };
        assert!(matches!(
            faulted.validate(&fault_limit),
            Err(ProofObligationError::LimitExceeded {
                resource: ProofObligationResource::Faults,
                ..
            })
        ));
    }

    /// A write probe projects with no data, and loading rejects one that carries a data operand
    /// or a request no store-shaped probe can have.
    #[test]
    fn write_probe_events_project_dataless_and_reject_malformed_shapes() {
        let (arena, mut path) = obligation_fixture();
        let SymbolicExecutionEvent::Memory(load) = &path.events[0] else {
            unreachable!()
        };
        let address = load.address;
        let request = MemoryAccessRequest::new(AddrSpace::Data, 32, 32, 8, MemoryEndian::Little);
        path.events.push(SymbolicExecutionEvent::Memory(
            crate::symex::SymbolicMemoryEvent {
                operation: SymbolicMemoryOperation::WriteProbe {
                    request: request.clone(),
                },
                address,
                value: None,
                expected: None,
                desired: None,
                condition: None,
                result: None,
                status: None,
                outcome: SymbolicEventOutcome::Applied,
                visibility: EventVisibility::Visible,
            },
        ));
        path.memory_events += 1;
        let standard = ProofObligationLimits::default();
        let obligation = ProofObligation::from_path(&arena, &path, &standard).unwrap();
        obligation.validate(&standard).unwrap();
        let index = obligation
            .events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    ProofExecutionEvent::Memory(memory)
                        if matches!(memory.operation, ProofMemoryOperation::WriteProbe { .. })
                )
            })
            .unwrap();
        let ProofExecutionEvent::Memory(probe) = &obligation.events[index] else {
            unreachable!()
        };
        assert!(probe.address.is_some());
        assert!(probe.value.is_none() && probe.result.is_none() && probe.status.is_none());

        let mut with_data = obligation.clone();
        let ProofExecutionEvent::Memory(probe) = &mut with_data.events[index] else {
            unreachable!()
        };
        probe.value = probe.address.clone();
        assert!(matches!(
            with_data.validate(&standard),
            Err(ProofObligationError::InvalidEvent { index: actual, reason })
                if actual == index && reason.contains("write-probe")
        ));

        let mut load_shaped = obligation.clone();
        let ProofExecutionEvent::Memory(probe) = &mut load_shaped.events[index] else {
            unreachable!()
        };
        probe.operation = ProofMemoryOperation::WriteProbe {
            request: request.conventional_guarded_load(),
        };
        assert!(matches!(
            load_shaped.validate(&standard),
            Err(ProofObligationError::InvalidEvent { index: actual, reason })
                if actual == index && reason.starts_with("invalid memory request")
        ));
    }
}
