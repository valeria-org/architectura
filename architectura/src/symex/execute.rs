//! Bounded path execution over symbolic block templates.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::ir::{
    BlockId, EdgeArguments, EdgeAssignment, ExceptionalEdge, ExceptionalMemoryState, ParentReg,
    RegisterState, RegisterValue, TransactionRegionId,
};
#[cfg(all(test, feature = "x86"))]
use architectura_core::TrapPayload;
use architectura_core::{
    AtomicOp, ChoiceKey, ChoiceRequest, ChoiceScope, ChoiceSpec, ChoiceValidationError,
    ControlCaseConstant, ControlStopReason, ControlTrap, EvaluationStrictness, FalseGuardEffect,
    FalseLoadValue, FaultKind, FenceRequest, GuardPolicy, InstructionExecutionGroup,
    InstructionExecutionRole, MemoryAccessRequest, MemoryEventContract, ProgressModel,
    TransactionModel, UnOp,
};

use crate::symex::concolic::{
    ConcolicAlternative, ConcolicAlternativeKind, ConcolicBoundary, ConcolicExecutionReport,
    ConcolicForkKind, ConcolicInputError, ConcolicLimits, ConcolicMismatchReason,
    ConcolicObservation, ConcolicObservationKind, ConcolicRuntime, ConcolicTrace, ConcolicValue,
    ConcolicValueRole, ConsumedConcolicObservation,
};
use crate::symex::expr::{
    ExprArena, ExprError, ExprId, ExprKind, InstructionChoiceGroupId, InstructionInstanceId,
};
use crate::symex::feasibility::FeasibilityState;
use crate::symex::policy::{
    AtomicCmpxchgEffect, AtomicRmwEffect, CallDecision, CallPolicy, EffectDecision,
    EffectPairDecision, EffectPolicy, EffectValueDecision, ExceptionalTransition, ExecutionContext,
    FaultEffect, FenceEffect, IntrinsicCall, IntrinsicDecision, IntrinsicPolicy,
    LoadExclusiveEffect, MemoryLoad, MemoryLoadDecision, MemoryPolicy, MemoryStore,
    MemoryStoreDecision, MemoryWriteProbe, MemoryWriteProbeDecision, PolicyDomain, PolicyError,
    StoreExclusiveEffect, SummaryCall, TransactionEffect, UnsupportedCallPolicy,
    UnsupportedEffectPolicy, UnsupportedIntrinsicPolicy, UnsupportedMemoryPolicy,
};
use crate::symex::program::{
    SymbolicBlock, SymbolicBlockId, SymbolicExceptionalRoute, SymbolicProgram, SymbolicStatement,
    SymbolicTarget, SymbolicTerminator,
};
use crate::symex::{ExecutionConfig, SimplificationBudgets};

/// Executor resource whose limit terminated a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BudgetKind {
    Steps,
    Paths,
    BlockVisits,
    ExpressionNodes,
    SubstitutionWork,
    /// Not produced any more (see `RecursionBudgets::max_feasibility_depth`); kept so
    /// recorded reports stay readable.
    FeasibilityRecursion,
    MemoryEvents,
    MemoryBytes,
    PathConstraints,
    ExceptionalOutcomes,
    EventTrace,
    ConcolicDecisions,
    ConcolicAlternatives,
}

/// The precise first effect rejected by the caller-selected execution policy.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnsupportedReason {
    Load {
        request: MemoryAccessRequest,
    },
    ConditionalLoad {
        request: MemoryAccessRequest,
    },
    Store {
        request: MemoryAccessRequest,
    },
    ConditionalStore {
        request: MemoryAccessRequest,
    },
    WriteProbe {
        request: MemoryAccessRequest,
    },
    Transaction {
        effect: TransactionEffect,
    },
    Fence {
        request: FenceRequest,
    },
    AtomicRmw {
        op: architectura_core::AtomicOp,
        event: MemoryEventContract<ExprId>,
    },
    AtomicCmpxchg {
        event: MemoryEventContract<ExprId>,
    },
    LoadExclusive {
        event: MemoryEventContract<ExprId>,
    },
    StoreExclusive {
        event: MemoryEventContract<ExprId>,
    },
    Checkpoint,
    Fault {
        kind: FaultKind,
        conditional: bool,
        trap: Option<ControlTrap>,
    },
    ExceptionalTransition {
        edge: ExceptionalEdge,
        memory: ExceptionalMemoryState,
    },
    Intrinsic {
        execution: architectura_core::OpaqueExecutionId,
        descriptor: architectura_core::OpaqueIntrinsic,
        outputs: usize,
    },
    Call {
        target: Box<SymbolicTarget>,
        continuation: Box<SymbolicTarget>,
        summary: crate::ir::CallSummary,
    },
    MissingBlock {
        block: SymbolicBlockId,
    },
    /// An explicit modeled-domain requirement (`Node::Require`) is false on
    /// this path: the lifted semantics make no claim beyond this point.
    Requirement {
        reason: &'static str,
    },
}

/// Why one feasible path stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
// Path exits are hot, owned results. Keep target payloads inline so ordinary
// call/external exits do not acquire compiler-version-dependent heap boxes or
// expose a different public shape solely to equalize enum variant sizes.
#[allow(clippy::large_enum_variant)]
pub enum PathExit {
    Return {
        target: Option<ExprId>,
    },
    Trap {
        trap: ControlTrap,
    },
    Fault {
        kind: Option<FaultKind>,
    },
    Stop {
        reason: ControlStopReason,
    },
    External {
        target: SymbolicTarget,
    },
    Call {
        target: SymbolicTarget,
        continuation: Option<SymbolicTarget>,
    },
    Unreachable,
    Unsupported(UnsupportedReason),
    BudgetExceeded(BudgetKind),
    PolicyError(PolicyError),
    ConcolicBoundary(ConcolicBoundary),
    Error(ExprError),
}

impl From<Box<PathExit>> for PathExit {
    fn from(exit: Box<PathExit>) -> Self {
        *exit
    }
}

/// One terminal symbolic path.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PathResult {
    /// Stable zero-based completion order within this execution request.
    pub ordinal: u64,
    pub exit: PathExit,
    pub constraints: Vec<ExprId>,
    pub registers: BTreeMap<ParentReg, ExprId>,
    /// Explicit changed-register projection. `Unavailable` means execution
    /// stopped before both complete endpoint states were known.
    pub state_delta: SymbolicStateDelta,
    pub exceptional: Vec<ExceptionalOutcome>,
    /// Authored-order memory/fence history for this path. This remains a trace
    /// of attempted operations even when an exceptional transition rolls a
    /// mutation back; [`EventVisibility`] states the resulting visibility.
    pub events: Vec<SymbolicExecutionEvent<ExprId>>,
    pub steps: usize,
    pub memory_events: usize,
    pub memory_bytes: usize,
    pub block_visits: BTreeMap<SymbolicBlockId, usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SymbolicRegisterDelta {
    pub before: Option<ExprId>,
    pub after: Option<ExprId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SymbolicStateDelta {
    Complete {
        registers: BTreeMap<ParentReg, SymbolicRegisterDelta>,
    },
    #[default]
    Unavailable,
}

/// Exact exceptional route history observed by one path. This remains separate
/// from the terminal exit because a handler can catch an exception and return
/// normally after receiving checkpointed register/memory state.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExceptionalOutcome {
    pub edge: ExceptionalEdge,
    pub memory: ExceptionalMemoryState,
}

/// Whether an authored event's architectural effect is visible on this path.
///
/// `RolledBack` and `OptionallyVisible` apply to mutation effects since the
/// active instruction checkpoint. The event is retained in authored order;
/// rollback never deletes trace history. Faulting, unsupported, policy-error,
/// and fully suppressed events are `AttemptedOnly`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum EventVisibility {
    Visible,
    AttemptedOnly,
    RolledBack,
    OptionallyVisible,
    /// The completed write's footprint is subject to UNKNOWN memory on the
    /// exceptional path. The authored value is trace evidence only.
    UnknownIfNonFaulting,
}

/// Result of presenting one authored event to the selected execution policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub enum SymbolicEventOutcome {
    Applied,
    /// A constant-false guard suppressed the complete memory event and faults.
    Suppressed,
    Fault {
        kind: Option<FaultKind>,
    },
    Unsupported,
    PolicyError,
    InvalidResult,
}

/// Exact guest-memory operation retained by a symbolic path.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub enum SymbolicMemoryOperation<V> {
    Load {
        request: MemoryAccessRequest,
    },
    Store {
        request: MemoryAccessRequest,
    },
    /// A write-permission probe: no data moves and no memory changes.
    WriteProbe {
        request: MemoryAccessRequest,
    },
    AtomicRmw {
        op: AtomicOp,
        event: MemoryEventContract<V>,
    },
    AtomicCmpxchg {
        event: MemoryEventContract<V>,
    },
    LoadExclusive {
        event: MemoryEventContract<V>,
    },
    StoreExclusive {
        event: MemoryEventContract<V>,
    },
}

impl<V> SymbolicMemoryOperation<V> {
    fn map_terms<U>(self, map: &mut impl FnMut(V) -> U) -> SymbolicMemoryOperation<U> {
        match self {
            Self::Load { request } => SymbolicMemoryOperation::Load { request },
            Self::Store { request } => SymbolicMemoryOperation::Store { request },
            Self::WriteProbe { request } => SymbolicMemoryOperation::WriteProbe { request },
            Self::AtomicRmw { op, event } => SymbolicMemoryOperation::AtomicRmw {
                op,
                event: event.map_inputs(map),
            },
            Self::AtomicCmpxchg { event } => SymbolicMemoryOperation::AtomicCmpxchg {
                event: event.map_inputs(map),
            },
            Self::LoadExclusive { event } => SymbolicMemoryOperation::LoadExclusive {
                event: event.map_inputs(map),
            },
            Self::StoreExclusive { event } => SymbolicMemoryOperation::StoreExclusive {
                event: event.map_inputs(map),
            },
        }
    }

    fn is_mutation(&self) -> bool {
        matches!(
            self,
            Self::Store { .. }
                | Self::AtomicRmw { .. }
                | Self::AtomicCmpxchg { .. }
                | Self::StoreExclusive { .. }
        )
    }
}

/// One instantiated memory operation and every value crossing its policy
/// boundary. Fields not applicable to the operation are `None`; a false guard
/// can also suppress address/data evaluation, which is represented rather than
/// replaced by an invented expression.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SymbolicMemoryEvent<V> {
    pub operation: SymbolicMemoryOperation<V>,
    pub address: Option<V>,
    pub value: Option<V>,
    pub expected: Option<V>,
    pub desired: Option<V>,
    pub condition: Option<V>,
    pub result: Option<V>,
    pub status: Option<V>,
    pub outcome: SymbolicEventOutcome,
    pub visibility: EventVisibility,
}

/// One typed authored event retained by a terminal path.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[non_exhaustive]
pub enum SymbolicExecutionEvent<V> {
    Memory(SymbolicMemoryEvent<V>),
    Fence {
        request: FenceRequest,
        outcome: SymbolicEventOutcome,
        visibility: EventVisibility,
    },
}

impl<V> SymbolicExecutionEvent<V> {
    /// Replace every expression value while preserving the exact event
    /// contract, authored order, outcome, and visibility classification.
    pub fn map_terms<U>(self, mut map: impl FnMut(V) -> U) -> SymbolicExecutionEvent<U> {
        match self {
            Self::Memory(event) => SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                operation: event.operation.map_terms(&mut map),
                address: event.address.map(&mut map),
                value: event.value.map(&mut map),
                expected: event.expected.map(&mut map),
                desired: event.desired.map(&mut map),
                condition: event.condition.map(&mut map),
                result: event.result.map(&mut map),
                status: event.status.map(map),
                outcome: event.outcome,
                visibility: event.visibility,
            }),
            Self::Fence {
                request,
                outcome,
                visibility,
            } => SymbolicExecutionEvent::Fence {
                request,
                outcome,
                visibility,
            },
        }
    }

    fn is_visible_mutation(&self) -> bool {
        matches!(self, Self::Memory(event) if event.operation.is_mutation() && event.visibility == EventVisibility::Visible)
    }

    fn set_visibility(&mut self, visibility: EventVisibility) {
        match self {
            Self::Memory(event) => event.visibility = visibility,
            Self::Fence {
                visibility: current,
                ..
            } => *current = visibility,
        }
    }
}

/// Aggregate counters for a bounded execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExecutionStats {
    pub steps: usize,
    pub block_visits: usize,
    pub memory_events: usize,
    pub memory_bytes: usize,
    pub paths_created: usize,
    pub paths_completed: usize,
    pub paths_pruned: usize,
    pub forks: usize,
    pub budget_exits: usize,
    pub unsupported_exits: usize,
    pub error_exits: usize,
}

/// All terminal paths and aggregate counters from one request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExecutionReport {
    pub paths: Vec<PathResult>,
    pub stats: ExecutionStats,
}

#[derive(Clone)]
struct PathState<M, I, C, E> {
    order: Vec<usize>,
    block: SymbolicBlockId,
    bindings: HashMap<ExprId, ExprId>,
    initial_registers: Option<BTreeMap<ParentReg, ExprId>>,
    constraints: Vec<ExprId>,
    feasibility: FeasibilityState,
    steps: usize,
    memory_events: usize,
    memory_bytes: usize,
    visits: BTreeMap<SymbolicBlockId, usize>,
    active_instruction_epochs: HashMap<InstructionChoiceGroupId, u64>,
    memory: M,
    intrinsics: I,
    calls: C,
    effects: E,
    transaction: Option<TransactionRuntime<M, E>>,
    exceptional: Vec<ExceptionalOutcome>,
    events: Vec<SymbolicExecutionEvent<ExprId>>,
}

#[derive(Clone)]
struct TransactionRuntime<M, E> {
    model: TransactionModel,
    progress: ProgressModel,
    region: Option<TransactionRegionId>,
    checkpoint_memory: M,
    checkpoint_effects: E,
    checkpoint_events: usize,
}

struct VisitSubstitution {
    replacements: HashMap<ExprId, ExprId>,
    pending_fresh: HashMap<ExprId, PendingFresh>,
    instruction_epochs: HashMap<InstructionInstanceId, u64>,
}

#[derive(Clone, Copy)]
struct PendingFresh {
    expected_bits: Option<u16>,
    context: &'static str,
}

#[derive(Clone, Copy)]
struct CorrelatedChoice {
    request: ChoiceRequest,
    value: ExprId,
}

#[derive(Default)]
struct ExecutionChoices {
    instruction: HashMap<(InstructionChoiceGroupId, u64, ChoiceKey), CorrelatedChoice>,
    session: HashMap<ChoiceKey, CorrelatedChoice>,
    supplied: HashMap<(ChoiceScope, ChoiceKey), CorrelatedChoice>,
}

// This is a short-lived control transfer in the executor's hot path; boxing the
// target would add an allocation immediately before it is moved into an exit.
#[allow(clippy::large_enum_variant)]
enum TargetAction<M, I, C, E> {
    Continue(PathState<M, I, C, E>),
    Exit {
        path: Box<PathState<M, I, C, E>>,
        target: SymbolicTarget,
        registers: BTreeMap<ParentReg, ExprId>,
    },
    Boundary {
        path: PathState<M, I, C, E>,
        exit: Box<PathExit>,
    },
}

#[derive(Clone, Copy)]
enum ConditionalOperand {
    Address,
    Data,
}

struct Runner<'a, M, I, C, E>
where
    M: MemoryPolicy,
    I: IntrinsicPolicy<M>,
    C: CallPolicy<M>,
    E: EffectPolicy<M>,
{
    program: &'a mut SymbolicProgram,
    config: ExecutionConfig,
    report: ExecutionReport,
    path_leaves: usize,
    completed_orders: Vec<Vec<usize>>,
    next_instruction_epoch: u64,
    choices: ExecutionChoices,
    context: &'a ExecutionContext<M, I, C, E>,
    concolic: Option<ConcolicRuntime<'a>>,
}

type RunnerPath<M, I, C, E> = PathState<
    <M as MemoryPolicy>::State,
    <I as IntrinsicPolicy<M>>::State,
    <C as CallPolicy<M>>::State,
    <E as EffectPolicy<M>>::State,
>;
type RunnerTerminator<M, I, C, E> = TerminatorAction<
    <M as MemoryPolicy>::State,
    <I as IntrinsicPolicy<M>>::State,
    <C as CallPolicy<M>>::State,
    <E as EffectPolicy<M>>::State,
>;
type RunnerTarget<M, I, C, E> = TargetAction<
    <M as MemoryPolicy>::State,
    <I as IntrinsicPolicy<M>>::State,
    <C as CallPolicy<M>>::State,
    <E as EffectPolicy<M>>::State,
>;
type RunnerCandidate<'a, M, I, C, E> = (RunnerPath<M, I, C, E>, &'a SymbolicTarget);
type ConcolicResult<T> = Result<T, Box<PathExit>>;

/// Execute a symbolic program with explicit entry-expression bindings.
///
/// The traversal is depth first.  Every failure to instantiate an expression
/// becomes a typed [`PathExit::Error`]; malformed IDs never panic.
/// Visit-scoped values and statement-result placeholders always receive fresh
/// per-visit identities, taking precedence over bindings for those templates.
/// Produced-value choices are likewise instantiated once per dynamic block
/// visit. Instruction-execution keys correlate within a root epoch; expanded
/// repeat body/latch fragments retain that epoch only across CFG edges whose
/// destination immediately resumes the same group. An ordinary or empty
/// trampoline retires the epoch, while re-entering the root starts a fresh one.
/// Execution-session keys correlate across this entire call.
/// Machine-profile and externally-supplied choices require an explicit initial
/// binding for their key; otherwise execution returns a typed error.
pub fn execute(
    program: &mut SymbolicProgram,
    config: &ExecutionConfig,
    initial_bindings: &HashMap<ExprId, ExprId>,
) -> ExecutionReport {
    let context = ExecutionContext::new(
        *config,
        UnsupportedMemoryPolicy,
        UnsupportedIntrinsicPolicy,
        UnsupportedCallPolicy,
        UnsupportedEffectPolicy,
    );
    execute_with_context(program, &context, initial_bindings)
}

/// Execute exactly one caller-observed path. Symbolic control, indirect
/// targets, and ordinary memory accesses consume the next typed observation in
/// authored order. A missing or inconsistent observation stops at a typed
/// [`PathExit::ConcolicBoundary`] and is never replaced by a guessed value.
pub fn execute_concolic(
    program: &mut SymbolicProgram,
    config: &ExecutionConfig,
    trace: &ConcolicTrace,
    limits: &ConcolicLimits,
    initial_bindings: &HashMap<ExprId, ExprId>,
) -> Result<ConcolicExecutionReport, ConcolicInputError> {
    let context = ExecutionContext::new(
        *config,
        UnsupportedMemoryPolicy,
        UnsupportedIntrinsicPolicy,
        UnsupportedCallPolicy,
        UnsupportedEffectPolicy,
    );
    execute_concolic_with_context(program, &context, trace, limits, initial_bindings)
}

/// Guided single-path execution with caller-selected advanced-effect policies.
/// Ordinary loads/stores are driven by the observation transcript; atomics,
/// intrinsics, calls, faults, and exceptional effects retain the supplied
/// policy boundary.
pub fn execute_concolic_with_context<M, I, C, E>(
    program: &mut SymbolicProgram,
    context: &ExecutionContext<M, I, C, E>,
    trace: &ConcolicTrace,
    limits: &ConcolicLimits,
    initial_bindings: &HashMap<ExprId, ExprId>,
) -> Result<ConcolicExecutionReport, ConcolicInputError>
where
    M: MemoryPolicy,
    I: IntrinsicPolicy<M>,
    C: CallPolicy<M>,
    E: EffectPolicy<M>,
{
    trace.validate(limits)?;
    let (execution, concolic) = execute_with_context_inner(
        program,
        context,
        initial_bindings,
        Some(ConcolicRuntime::new(trace, *limits)),
    );
    Ok(concolic
        .expect("guided execution retains its runtime")
        .into_report(execution))
}

/// Execute with caller-selected, context-owned effect policies.
///
/// Every path owns cloneable memory, intrinsic, call, and advanced-effect policy
/// state. Policy callbacks run against staged clones; an error, unsupported
/// decision, invalid arity, or invalid width cannot commit partial policy state
/// to that path.
pub fn execute_with_context<M, I, C, E>(
    program: &mut SymbolicProgram,
    context: &ExecutionContext<M, I, C, E>,
    initial_bindings: &HashMap<ExprId, ExprId>,
) -> ExecutionReport
where
    M: MemoryPolicy,
    I: IntrinsicPolicy<M>,
    C: CallPolicy<M>,
    E: EffectPolicy<M>,
{
    execute_with_context_inner(program, context, initial_bindings, None).0
}

fn execute_with_context_inner<'a, M, I, C, E>(
    program: &'a mut SymbolicProgram,
    context: &'a ExecutionContext<M, I, C, E>,
    initial_bindings: &HashMap<ExprId, ExprId>,
    concolic: Option<ConcolicRuntime<'a>>,
) -> (ExecutionReport, Option<ConcolicRuntime<'a>>)
where
    M: MemoryPolicy,
    I: IntrinsicPolicy<M>,
    C: CallPolicy<M>,
    E: EffectPolicy<M>,
{
    let configured_expression_limit = context.config.expressions.max_nodes;
    let original_expression_limit = program.arena().node_budget();
    let effective_expression_limit = original_expression_limit.min(configured_expression_limit);
    let expression_limit_installable = program.arena().len() <= effective_expression_limit;
    let restore_expression_limit = (expression_limit_installable
        && effective_expression_limit != original_expression_limit)
        .then_some(original_expression_limit);
    if restore_expression_limit.is_some() {
        program
            .arena_mut()
            .set_node_budget(effective_expression_limit)
            .expect("the current node count was checked against the effective limit");
    }

    let mut runner = Runner {
        program,
        config: context.config,
        report: ExecutionReport::default(),
        path_leaves: 1,
        completed_orders: Vec::new(),
        next_instruction_epoch: 0,
        choices: ExecutionChoices::default(),
        context,
        concolic,
    };
    runner.report.stats.paths_created = 1;

    let entry = runner.program.entry();
    let memory = context.memory.initial_state();
    let effects = context.effects.initial_state();
    let initial = PathState {
        order: Vec::new(),
        block: entry,
        bindings: initial_bindings.clone(),
        initial_registers: None,
        constraints: Vec::new(),
        feasibility: FeasibilityState::default(),
        steps: 0,
        memory_events: 0,
        memory_bytes: 0,
        visits: BTreeMap::new(),
        active_instruction_epochs: HashMap::new(),
        memory,
        intrinsics: context.intrinsics.initial_state(),
        calls: context.calls.initial_state(),
        effects,
        transaction: None,
        exceptional: Vec::new(),
        events: Vec::new(),
    };

    if !expression_limit_installable {
        runner.finish(
            initial,
            PathExit::BudgetExceeded(BudgetKind::ExpressionNodes),
            BTreeMap::new(),
        );
        return runner.into_parts(restore_expression_limit);
    }

    if context.config.paths.max_paths == 0 {
        runner.finish(
            initial,
            PathExit::BudgetExceeded(BudgetKind::Paths),
            BTreeMap::new(),
        );
        return runner.into_parts(restore_expression_limit);
    }
    if let Err(error) = validate_bindings(runner.program.arena(), initial_bindings) {
        runner.finish(initial, expression_exit(error), BTreeMap::new());
        return runner.into_parts(restore_expression_limit);
    }
    if let Err(error) = runner.collect_supplied_choices(initial_bindings) {
        runner.finish(initial, expression_exit(error), BTreeMap::new());
        return runner.into_parts(restore_expression_limit);
    }

    let mut stack = vec![initial];
    while let Some(path) = stack.pop() {
        runner.run_block(path, &mut stack);
    }
    runner.into_parts(restore_expression_limit)
}

impl<'a, M, I, C, E> Runner<'a, M, I, C, E>
where
    M: MemoryPolicy,
    I: IntrinsicPolicy<M>,
    C: CallPolicy<M>,
    E: EffectPolicy<M>,
{
    fn into_parts(
        mut self,
        restore_expression_limit: Option<usize>,
    ) -> (ExecutionReport, Option<ConcolicRuntime<'a>>) {
        if let Some(limit) = restore_expression_limit {
            self.program
                .arena_mut()
                .set_node_budget(limit)
                .expect("the original expression budget cannot be below the current node count");
        }
        let paths = std::mem::take(&mut self.report.paths);
        let mut ordered = self
            .completed_orders
            .into_iter()
            .zip(paths)
            .collect::<Vec<_>>();
        ordered.sort_by(|(left, _), (right, _)| left.cmp(right));
        self.report.paths = ordered
            .into_iter()
            .enumerate()
            .map(|(ordinal, (_, mut path))| {
                path.ordinal = ordinal as u64;
                path
            })
            .collect();
        (self.report, self.concolic)
    }

    fn instantiate(
        &mut self,
        root: ExprId,
        visit: &mut VisitSubstitution,
    ) -> Result<ExprId, ExprError> {
        let result = instantiate(
            self.program.arena_mut(),
            root,
            visit,
            &mut self.choices,
            self.config.substitution.max_work_items_per_phase,
        )?;
        self.program.propagate_expression_metadata(root, result);
        Ok(result)
    }

    fn resolve_state(
        &mut self,
        state: &RegisterState<ExprId>,
        visit: &mut VisitSubstitution,
    ) -> Result<BTreeMap<ParentReg, ExprId>, ExprError> {
        let mut registers = BTreeMap::new();
        for register in &state.values {
            let value = self.instantiate(register.value, visit)?;
            registers.insert(register.reg, value);
        }
        Ok(registers)
    }

    fn collect_supplied_choices(
        &mut self,
        bindings: &HashMap<ExprId, ExprId>,
    ) -> Result<(), ExprError> {
        let mut ordered = bindings.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>();
        ordered.sort_unstable_by_key(|(placeholder, _)| *placeholder);
        for (placeholder, value) in ordered {
            let Some(spec) = self.program.arena().choice_spec(placeholder)? else {
                continue;
            };
            if !matches!(
                spec.request.scope,
                ChoiceScope::MachineProfile | ChoiceScope::ExternallySupplied
            ) {
                continue;
            }
            let key = correlation_key(spec)?;
            insert_supplied_choice(
                &mut self.choices.supplied,
                spec.request.scope,
                key,
                CorrelatedChoice {
                    request: spec.request,
                    value,
                },
            )?;
        }
        Ok(())
    }

    fn concolic_peek(
        &self,
        expected: &[ConcolicObservationKind],
    ) -> ConcolicResult<Option<(usize, ConcolicObservation)>> {
        let Some(runtime) = &self.concolic else {
            return Ok(None);
        };
        let primary = expected[0];
        if runtime.consumed.len() >= runtime.limits.max_consumed_decisions {
            return Err(Box::new(PathExit::BudgetExceeded(
                BudgetKind::ConcolicDecisions,
            )));
        }
        let index = runtime.cursor;
        let Some(observation) = runtime.trace.observations.get(index) else {
            return Err(Box::new(PathExit::ConcolicBoundary(
                ConcolicBoundary::Missing {
                    observation: index,
                    expected: primary,
                },
            )));
        };
        let actual = observation.kind();
        if !expected.contains(&actual) {
            return Err(Box::new(PathExit::ConcolicBoundary(
                ConcolicBoundary::Mismatch {
                    observation: index,
                    expected: primary,
                    actual,
                    reason: ConcolicMismatchReason::WrongKind,
                },
            )));
        }
        Ok(Some((index, observation.clone())))
    }

    fn concolic_commit(
        &mut self,
        observation: usize,
        input: ConcolicObservation,
        constraints: Vec<ExprId>,
        alternative: Option<(ConcolicAlternativeKind, ExprId)>,
    ) -> ConcolicResult<()> {
        let Some(runtime) = &mut self.concolic else {
            return Ok(());
        };
        debug_assert_eq!(runtime.cursor, observation);
        if runtime.consumed.len() >= runtime.limits.max_consumed_decisions {
            return Err(Box::new(PathExit::BudgetExceeded(
                BudgetKind::ConcolicDecisions,
            )));
        }
        if alternative.is_some() && runtime.alternatives.len() >= runtime.limits.max_alternatives {
            return Err(Box::new(PathExit::BudgetExceeded(
                BudgetKind::ConcolicAlternatives,
            )));
        }
        let decision = runtime.consumed.len();
        runtime.consumed.push(ConsumedConcolicObservation {
            observation,
            input,
            constraints,
        });
        runtime.cursor += 1;
        if let Some((kind, condition)) = alternative {
            runtime.alternatives.push(ConcolicAlternative {
                decision,
                kind,
                condition,
            });
        }
        Ok(())
    }

    fn concolic_width(
        observation: usize,
        expected_kind: ConcolicObservationKind,
        actual_kind: ConcolicObservationKind,
        role: ConcolicValueRole,
        expected: u16,
        actual: u16,
    ) -> ConcolicResult<()> {
        if expected == actual {
            return Ok(());
        }
        Err(Box::new(PathExit::ConcolicBoundary(
            ConcolicBoundary::Mismatch {
                observation,
                expected: expected_kind,
                actual: actual_kind,
                reason: ConcolicMismatchReason::Width {
                    role,
                    expected,
                    actual,
                },
            },
        )))
    }

    fn concolic_infeasible(
        observation: usize,
        expected: ConcolicObservationKind,
        actual: ConcolicObservationKind,
    ) -> Box<PathExit> {
        Box::new(PathExit::ConcolicBoundary(ConcolicBoundary::Mismatch {
            observation,
            expected,
            actual,
            reason: ConcolicMismatchReason::Infeasible,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn concolic_equal_constraint(
        &mut self,
        path: &mut RunnerPath<M, I, C, E>,
        expression: ExprId,
        value: &ConcolicValue,
        role: ConcolicValueRole,
        observation: usize,
        expected: ConcolicObservationKind,
        actual: ConcolicObservationKind,
    ) -> ConcolicResult<ExprId> {
        let bits = self
            .program
            .arena()
            .bits(expression)
            .map_err(|error| Box::new(expression_exit(error)))?;
        Self::concolic_width(observation, expected, actual, role, bits, value.bits())?;
        let constant = self
            .program
            .arena_mut()
            .constant(value.limbs(), value.bits())
            .map_err(|error| Box::new(expression_exit(error)))?;
        let equal = self
            .program
            .arena_mut()
            .compare(architectura_core::CmpOp::Eq, expression, constant)
            .map_err(|error| Box::new(expression_exit(error)))?;
        let feasible = add_constraint(
            self.program.arena_mut(),
            &mut path.constraints,
            &mut path.feasibility,
            equal,
            self.config.diagnostics.max_constraints_per_path,
            &self.config.simplification,
        )
        .map_err(|error| Box::new(expression_exit(error)))?;
        if !feasible {
            return Err(Self::concolic_infeasible(observation, expected, actual));
        }
        Ok(equal)
    }

    #[allow(clippy::too_many_arguments)]
    fn concolic_boolean_constraint(
        &mut self,
        path: &mut RunnerPath<M, I, C, E>,
        condition: ExprId,
        selected: bool,
        observation: usize,
        expected: ConcolicObservationKind,
        actual: ConcolicObservationKind,
    ) -> ConcolicResult<(ExprId, ExprId)> {
        let negated = negate(self.program.arena_mut(), condition)
            .map_err(|error| Box::new(expression_exit(error)))?;
        let (constraint, alternative) = if selected {
            (condition, negated)
        } else {
            (negated, condition)
        };
        let feasible = add_constraint(
            self.program.arena_mut(),
            &mut path.constraints,
            &mut path.feasibility,
            constraint,
            self.config.diagnostics.max_constraints_per_path,
            &self.config.simplification,
        )
        .map_err(|error| Box::new(expression_exit(error)))?;
        if !feasible {
            return Err(Self::concolic_infeasible(observation, expected, actual));
        }
        Ok((constraint, alternative))
    }

    fn concolic_indirect_target(
        &mut self,
        path: &mut RunnerPath<M, I, C, E>,
        target: ExprId,
    ) -> ConcolicResult<()> {
        if self.concolic.is_none()
            || self
                .program
                .arena()
                .constant_limbs(target)
                .map_err(|error| Box::new(expression_exit(error)))?
                .is_some()
        {
            return Ok(());
        }
        let Some((observation, input)) =
            self.concolic_peek(&[ConcolicObservationKind::IndirectTarget])?
        else {
            return Ok(());
        };
        let ConcolicObservation::IndirectTarget { target: observed } = &input else {
            unreachable!("the observation kind was checked")
        };
        let mut staged = path.clone();
        let equal = self.concolic_equal_constraint(
            &mut staged,
            target,
            observed,
            ConcolicValueRole::Target,
            observation,
            ConcolicObservationKind::IndirectTarget,
            ConcolicObservationKind::IndirectTarget,
        )?;
        let alternative = negate(self.program.arena_mut(), equal)
            .map_err(|error| Box::new(expression_exit(error)))?;
        self.concolic_commit(
            observation,
            input,
            vec![equal],
            Some((ConcolicAlternativeKind::IndirectTarget, alternative)),
        )?;
        *path = staged;
        Ok(())
    }

    fn run_block(
        &mut self,
        mut path: RunnerPath<M, I, C, E>,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) {
        let visits = path.visits.entry(path.block).or_insert(0);
        if *visits >= self.config.paths.max_block_visits_per_path {
            self.finish(
                path,
                PathExit::BudgetExceeded(BudgetKind::BlockVisits),
                BTreeMap::new(),
            );
            return;
        }
        *visits += 1;
        self.report.stats.block_visits += 1;

        let Some(block) = self.program.block(path.block).cloned() else {
            let block_id = path.block;
            self.finish(
                path,
                PathExit::Unsupported(UnsupportedReason::MissingBlock { block: block_id }),
                BTreeMap::new(),
            );
            return;
        };

        let mut visit = VisitSubstitution {
            replacements: path.bindings.clone(),
            pending_fresh: HashMap::new(),
            instruction_epochs: HashMap::new(),
        };
        register_fresh_placeholders(&block, &mut visit);

        for (statement_index, statement) in block.statements.iter().enumerate() {
            if !self.consume_step(&mut path) {
                self.finish(
                    path,
                    PathExit::BudgetExceeded(BudgetKind::Steps),
                    BTreeMap::new(),
                );
                return;
            }
            let exceptional = block
                .exceptional
                .get(&statement_index)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            match self.run_statement(statement, exceptional, &mut path, &mut visit, stack) {
                Ok(StatementAction::Continue) => {}
                Ok(StatementAction::Exit(exit, registers)) => {
                    self.finish(path, *exit, registers);
                    return;
                }
                Ok(StatementAction::Pruned) => {
                    self.report.stats.paths_pruned += 1;
                    return;
                }
                Ok(StatementAction::Transferred) => return,
                Err(error) => {
                    self.finish(path, expression_exit(error), BTreeMap::new());
                    return;
                }
            }
        }

        if !self.consume_step(&mut path) {
            self.finish(
                path,
                PathExit::BudgetExceeded(BudgetKind::Steps),
                BTreeMap::new(),
            );
            return;
        }
        self.run_terminator(
            &block.terminator,
            &block.terminal_exceptional,
            path,
            &mut visit,
            stack,
        );
    }

    fn enter_fragment_instruction_execution(
        &mut self,
        block: BlockId,
        fragment: usize,
        instruction_execution: Option<InstructionExecutionGroup>,
        path: &mut RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
    ) -> Result<(), ExprError> {
        let instance = self
            .program
            .fragment_instruction_instance(block, fragment)
            .ok_or(ExprError::MissingInstructionExecutionInstance)?;
        let (group, role) = instruction_execution.map_or(
            (
                InstructionChoiceGroupId::Standalone(instance),
                InstructionExecutionRole::Root,
            ),
            |group| (InstructionChoiceGroupId::Explicit(group.id()), group.role()),
        );
        let epoch = match role {
            InstructionExecutionRole::Root => {
                let epoch = self.next_instruction_epoch;
                let next_epoch = self
                    .next_instruction_epoch
                    .checked_add(1)
                    .ok_or(ExprError::IdSpaceExhausted)?;
                self.next_instruction_epoch = next_epoch;
                path.active_instruction_epochs.clear();
                path.active_instruction_epochs.insert(group, epoch);
                epoch
            }
            InstructionExecutionRole::RepeatBody | InstructionExecutionRole::RepeatLatch => {
                let epoch = path.active_instruction_epochs.get(&group).copied().ok_or(
                    ExprError::InactiveInstructionExecutionGroup {
                        group: instruction_execution
                            .expect("repeat roles are always explicitly grouped")
                            .id(),
                    },
                )?;
                path.active_instruction_epochs
                    .retain(|active, _| *active == group);
                epoch
            }
        };
        visit.instruction_epochs.insert(instance, epoch);
        Ok(())
    }

    fn retain_instruction_epoch_for_target(
        &self,
        path: &mut RunnerPath<M, I, C, E>,
        target: SymbolicBlockId,
    ) {
        // A dynamic repeat epoch may cross a CFG edge only when the destination
        // immediately resumes the same explicitly grouped body/latch. This is
        // deliberately based on the first authored fragment boundary: an empty
        // or ordinary trampoline ends the instruction execution even if it
        // later jumps back into a repeat child.
        let continuation = self.program.block(target).and_then(|block| {
            let SymbolicStatement::FragmentBoundary {
                instruction_execution: Some(group),
                ..
            } = block.statements.first()?
            else {
                return None;
            };
            matches!(
                group.role(),
                InstructionExecutionRole::RepeatBody | InstructionExecutionRole::RepeatLatch
            )
            .then_some(InstructionChoiceGroupId::Explicit(group.id()))
        });
        path.active_instruction_epochs
            .retain(|group, _| Some(*group) == continuation);
    }

    fn run_statement(
        &mut self,
        statement: &SymbolicStatement,
        exceptional: &[SymbolicExceptionalRoute],
        path: &mut RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<StatementAction, ExprError> {
        if statement_records_event(statement)
            && path.events.len() >= self.config.diagnostics.max_event_trace_entries_per_path
        {
            return Ok(StatementAction::exit(
                PathExit::BudgetExceeded(BudgetKind::EventTrace),
                BTreeMap::new(),
            ));
        }
        if let Some(request) = statement_memory_request(statement)
            && let Err(kind) = self.consume_memory(path, request)
        {
            return Ok(StatementAction::exit(
                PathExit::BudgetExceeded(kind),
                BTreeMap::new(),
            ));
        }
        match statement {
            SymbolicStatement::FragmentBoundary {
                block,
                fragment,
                instruction_execution,
                transaction,
                progress,
                region,
                continues_region,
            } => {
                self.enter_fragment_instruction_execution(
                    *block,
                    *fragment,
                    *instruction_execution,
                    path,
                    visit,
                )?;
                self.begin_transaction(
                    TransactionEffect {
                        block: *block,
                        fragment: *fragment,
                        model: *transaction,
                        progress: *progress,
                        region: *region,
                        continues_region: *continues_region,
                    },
                    path,
                )
            }
            SymbolicStatement::Load {
                result,
                addr,
                request,
            } => {
                let address = self.instantiate(*addr, visit)?;
                self.policy_load(
                    *result,
                    Some(address),
                    None,
                    request,
                    UnsupportedReason::Load {
                        request: request.clone(),
                    },
                    path,
                    visit,
                    exceptional,
                    stack,
                )
            }
            SymbolicStatement::LoadCond {
                result,
                addr,
                cond,
                request,
            } => {
                let condition = self.instantiate(*cond, visit)?;
                let condition = self.decided(path, condition)?;
                let address = self.conditional_operand(
                    *addr,
                    condition,
                    request,
                    ConditionalOperand::Address,
                    path,
                    visit,
                )?;
                self.policy_load(
                    *result,
                    address,
                    Some(condition),
                    request,
                    UnsupportedReason::ConditionalLoad {
                        request: request.clone(),
                    },
                    path,
                    visit,
                    exceptional,
                    stack,
                )
            }
            SymbolicStatement::Store {
                addr,
                value,
                request,
            } => {
                let address = self.instantiate(*addr, visit)?;
                let value = self.instantiate(*value, visit)?;
                self.policy_store(
                    Some(address),
                    Some(value),
                    None,
                    request,
                    UnsupportedReason::Store {
                        request: request.clone(),
                    },
                    path,
                    exceptional,
                    visit,
                    stack,
                )
            }
            SymbolicStatement::StoreCond {
                addr,
                value,
                cond,
                request,
            } => {
                let condition = self.instantiate(*cond, visit)?;
                let condition = self.decided(path, condition)?;
                let address = self.conditional_operand(
                    *addr,
                    condition,
                    request,
                    ConditionalOperand::Address,
                    path,
                    visit,
                )?;
                let value = self.conditional_operand(
                    *value,
                    condition,
                    request,
                    ConditionalOperand::Data,
                    path,
                    visit,
                )?;
                self.policy_store(
                    address,
                    value,
                    Some(condition),
                    request,
                    UnsupportedReason::ConditionalStore {
                        request: request.clone(),
                    },
                    path,
                    exceptional,
                    visit,
                    stack,
                )
            }
            SymbolicStatement::ProbeWrite {
                addr,
                cond,
                request,
            } => {
                let (address, condition) = match cond {
                    Some(cond) => {
                        let condition = self.instantiate(*cond, visit)?;
                        let condition = self.decided(path, condition)?;
                        let address = self.conditional_operand(
                            *addr,
                            condition,
                            request,
                            ConditionalOperand::Address,
                            path,
                            visit,
                        )?;
                        (address, Some(condition))
                    }
                    None => (Some(self.instantiate(*addr, visit)?), None),
                };
                self.policy_probe_write(
                    address,
                    condition,
                    request,
                    path,
                    exceptional,
                    visit,
                    stack,
                )
            }
            SymbolicStatement::Intrinsic {
                execution,
                descriptor,
                args,
                results,
            } => {
                let mut arguments = Vec::with_capacity(args.len());
                for &argument in args {
                    arguments.push(self.instantiate(argument, visit)?);
                }
                let result_widths = results
                    .iter()
                    .map(|&result| self.program.arena().bits(result))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut memory = path.memory.clone();
                let mut intrinsic_state = path.intrinsics.clone();
                let decision = self.context.intrinsics.invoke(
                    &self.context.memory,
                    self.program.arena_mut(),
                    &mut memory,
                    &mut intrinsic_state,
                    IntrinsicCall {
                        execution: *execution,
                        descriptor,
                        arguments: &arguments,
                        result_widths: &result_widths,
                    },
                );
                match decision {
                    Err(error) => Ok(policy_error(error)),
                    Ok(IntrinsicDecision::Unsupported) => Ok(StatementAction::exit(
                        PathExit::Unsupported(UnsupportedReason::Intrinsic {
                            execution: *execution,
                            descriptor: descriptor.clone(),
                            outputs: results.len(),
                        }),
                        BTreeMap::new(),
                    )),
                    Ok(IntrinsicDecision::Results(values)) => {
                        if let Err(error) = validate_policy_results(
                            self.program.arena(),
                            PolicyDomain::Intrinsic,
                            &result_widths,
                            &values,
                        ) {
                            return Ok(policy_error(error));
                        }
                        visit.bind_results(results, &values);
                        path.memory = memory;
                        path.intrinsics = intrinsic_state;
                        Ok(StatementAction::Continue)
                    }
                }
            }
            SymbolicStatement::AtomicRmw {
                result,
                op,
                addr,
                value,
                event,
            } => self.atomic_rmw(
                *result,
                *op,
                *addr,
                *value,
                event,
                exceptional,
                path,
                visit,
                stack,
            ),
            SymbolicStatement::AtomicCmpxchg {
                old,
                ok,
                addr,
                expected,
                desired,
                event,
            } => self.atomic_cmpxchg(
                *old,
                *ok,
                *addr,
                *expected,
                *desired,
                event,
                exceptional,
                path,
                visit,
                stack,
            ),
            SymbolicStatement::LoadExclusive {
                result,
                addr,
                event,
            } => self.load_exclusive(*result, *addr, event, exceptional, path, visit, stack),
            SymbolicStatement::StoreExclusive {
                result,
                addr,
                value,
                event,
            } => self.store_exclusive(
                *result,
                *addr,
                *value,
                event,
                exceptional,
                path,
                visit,
                stack,
            ),
            SymbolicStatement::Fence { request } => self.fence(*request, path),
            SymbolicStatement::Fault { kind } => {
                self.execute_explicit_fault(path.clone(), *kind, false, exceptional, visit, stack)?;
                Ok(StatementAction::Transferred)
            }
            SymbolicStatement::TrapIf { cond, kind } => {
                let condition = self.instantiate(*cond, visit)?;
                match self.truth(path, condition)? {
                    Some(false) => Ok(StatementAction::Continue),
                    Some(true) => {
                        self.execute_explicit_fault(
                            path.clone(),
                            *kind,
                            true,
                            exceptional,
                            visit,
                            stack,
                        )?;
                        Ok(StatementAction::Transferred)
                    }
                    None => {
                        let guided = match self.concolic_peek(&[ConcolicObservationKind::Branch]) {
                            Ok(guided) => guided,
                            Err(exit) => {
                                return Ok(StatementAction::exit(exit, BTreeMap::new()));
                            }
                        };
                        if let Some((observation, input)) = guided {
                            let ConcolicObservation::Branch { taken } = input else {
                                unreachable!("the observation kind was checked")
                            };
                            let mut selected = path.clone();
                            selected.order.push(usize::from(!taken));
                            let (constraint, alternative) = match self.concolic_boolean_constraint(
                                &mut selected,
                                condition,
                                taken,
                                observation,
                                ConcolicObservationKind::Branch,
                                ConcolicObservationKind::Branch,
                            ) {
                                Ok(pair) => pair,
                                Err(exit) => {
                                    return Ok(StatementAction::exit(exit, BTreeMap::new()));
                                }
                            };
                            if let Err(exit) = self.concolic_commit(
                                observation,
                                ConcolicObservation::Branch { taken },
                                vec![constraint],
                                Some((ConcolicAlternativeKind::Branch, alternative)),
                            ) {
                                return Ok(StatementAction::exit(exit, BTreeMap::new()));
                            }
                            if taken {
                                self.execute_explicit_fault(
                                    selected,
                                    *kind,
                                    true,
                                    exceptional,
                                    visit,
                                    stack,
                                )?;
                                return Ok(StatementAction::Transferred);
                            }
                            *path = selected;
                            return Ok(StatementAction::Continue);
                        }
                        let mut trapped = path.clone();
                        trapped.order.push(0);
                        path.order.push(1);
                        let trap_feasible = add_constraint(
                            self.program.arena_mut(),
                            &mut trapped.constraints,
                            &mut trapped.feasibility,
                            condition,
                            self.config.diagnostics.max_constraints_per_path,
                            &self.config.simplification,
                        )?;
                        let negated = negate(self.program.arena_mut(), condition)?;
                        let continue_feasible = add_constraint(
                            self.program.arena_mut(),
                            &mut path.constraints,
                            &mut path.feasibility,
                            negated,
                            self.config.diagnostics.max_constraints_per_path,
                            &self.config.simplification,
                        )?;
                        if trap_feasible && continue_feasible && !self.claim_forks(1) {
                            return Ok(StatementAction::exit(
                                PathExit::BudgetExceeded(BudgetKind::Paths),
                                BTreeMap::new(),
                            ));
                        }
                        if trap_feasible {
                            self.execute_explicit_fault(
                                trapped,
                                *kind,
                                true,
                                exceptional,
                                visit,
                                stack,
                            )?;
                        } else {
                            self.report.stats.paths_pruned += 1;
                        }
                        if continue_feasible {
                            Ok(StatementAction::Continue)
                        } else {
                            Ok(StatementAction::Pruned)
                        }
                    }
                }
            }
            SymbolicStatement::Require { pred, reason } => {
                let predicate = self.instantiate(*pred, visit)?;
                let violated = PathExit::Unsupported(UnsupportedReason::Requirement { reason });
                match self.truth(path, predicate)? {
                    Some(true) => Ok(StatementAction::Continue),
                    Some(false) => Ok(StatementAction::exit(violated, BTreeMap::new())),
                    None => {
                        // Assumption fork: the continuing path carries the
                        // predicate as a constraint; the complement stops with
                        // the requirement's reason.
                        let mut stopped = path.clone();
                        stopped.order.push(0);
                        path.order.push(1);
                        let negated = negate(self.program.arena_mut(), predicate)?;
                        let stop_feasible = add_constraint(
                            self.program.arena_mut(),
                            &mut stopped.constraints,
                            &mut stopped.feasibility,
                            negated,
                            self.config.diagnostics.max_constraints_per_path,
                            &self.config.simplification,
                        )?;
                        let continue_feasible = add_constraint(
                            self.program.arena_mut(),
                            &mut path.constraints,
                            &mut path.feasibility,
                            predicate,
                            self.config.diagnostics.max_constraints_per_path,
                            &self.config.simplification,
                        )?;
                        if stop_feasible && continue_feasible && !self.claim_forks(1) {
                            return Ok(StatementAction::exit(
                                PathExit::BudgetExceeded(BudgetKind::Paths),
                                BTreeMap::new(),
                            ));
                        }
                        if stop_feasible {
                            self.finish(stopped, violated, BTreeMap::new());
                        } else {
                            self.report.stats.paths_pruned += 1;
                        }
                        if continue_feasible {
                            Ok(StatementAction::Continue)
                        } else {
                            Ok(StatementAction::Pruned)
                        }
                    }
                }
            }
            SymbolicStatement::Commit => self.checkpoint(path),
        }
    }

    fn begin_transaction(
        &mut self,
        effect: TransactionEffect,
        path: &mut RunnerPath<M, I, C, E>,
    ) -> Result<StatementAction, ExprError> {
        let baseline = matches!(effect.model, TransactionModel::Restartable)
            && matches!(effect.progress, ProgressModel::Exact)
            && effect.region.is_none();
        let mut memory = path.memory.clone();
        let mut effects = path.effects.clone();
        if !baseline {
            match self.context.effects.begin_transaction(
                &self.context.memory,
                self.program.arena_mut(),
                &mut memory,
                &mut effects,
                effect,
            ) {
                Err(error) => return Ok(policy_error(error)),
                Ok(EffectDecision::Unsupported) => {
                    return Ok(StatementAction::exit(
                        PathExit::Unsupported(UnsupportedReason::Transaction { effect }),
                        BTreeMap::new(),
                    ));
                }
                Ok(EffectDecision::Applied) => {}
            }
        }

        path.memory = memory;
        path.effects = effects;
        let continues = effect.continues_region
            && path
                .transaction
                .as_ref()
                .is_some_and(|transaction| transaction.region == effect.region);
        if continues {
            let transaction = path
                .transaction
                .as_mut()
                .expect("the continues predicate proved an active transaction");
            transaction.model = effect.model;
            transaction.progress = effect.progress;
        } else {
            path.transaction = Some(TransactionRuntime {
                model: effect.model,
                progress: effect.progress,
                region: effect.region,
                checkpoint_memory: path.memory.clone(),
                checkpoint_effects: path.effects.clone(),
                checkpoint_events: path.events.len(),
            });
        }
        Ok(StatementAction::Continue)
    }

    fn fence(
        &mut self,
        request: FenceRequest,
        path: &mut RunnerPath<M, I, C, E>,
    ) -> Result<StatementAction, ExprError> {
        let mut memory = path.memory.clone();
        let mut effects = path.effects.clone();
        match self.context.effects.fence(
            &self.context.memory,
            self.program.arena_mut(),
            &mut memory,
            &mut effects,
            FenceEffect { request },
        ) {
            Err(error) => {
                path.events.push(SymbolicExecutionEvent::Fence {
                    request,
                    outcome: SymbolicEventOutcome::PolicyError,
                    visibility: EventVisibility::AttemptedOnly,
                });
                Ok(policy_error(error))
            }
            Ok(EffectDecision::Unsupported) => {
                path.events.push(SymbolicExecutionEvent::Fence {
                    request,
                    outcome: SymbolicEventOutcome::Unsupported,
                    visibility: EventVisibility::AttemptedOnly,
                });
                Ok(StatementAction::exit(
                    PathExit::Unsupported(UnsupportedReason::Fence { request }),
                    BTreeMap::new(),
                ))
            }
            Ok(EffectDecision::Applied) => {
                path.memory = memory;
                path.effects = effects;
                path.events.push(SymbolicExecutionEvent::Fence {
                    request,
                    outcome: SymbolicEventOutcome::Applied,
                    visibility: EventVisibility::Visible,
                });
                Ok(StatementAction::Continue)
            }
        }
    }

    fn checkpoint(
        &mut self,
        path: &mut RunnerPath<M, I, C, E>,
    ) -> Result<StatementAction, ExprError> {
        let mut memory = path.memory.clone();
        let mut effects = path.effects.clone();
        match self.context.effects.checkpoint(
            &self.context.memory,
            self.program.arena_mut(),
            &mut memory,
            &mut effects,
        ) {
            Err(error) => Ok(policy_error(error)),
            Ok(EffectDecision::Unsupported) => Ok(StatementAction::exit(
                PathExit::Unsupported(UnsupportedReason::Checkpoint),
                BTreeMap::new(),
            )),
            Ok(EffectDecision::Applied) => {
                path.memory = memory;
                path.effects = effects;
                if let Some(transaction) = &mut path.transaction {
                    transaction.checkpoint_memory = path.memory.clone();
                    transaction.checkpoint_effects = path.effects.clone();
                    transaction.checkpoint_events = path.events.len();
                }
                Ok(StatementAction::Continue)
            }
        }
    }

    fn instantiate_event(
        &mut self,
        event: &MemoryEventContract<ExprId>,
        visit: &mut VisitSubstitution,
    ) -> Result<MemoryEventContract<ExprId>, ExprError> {
        event
            .clone()
            .try_map_inputs(|input| self.instantiate(input, visit))
    }

    #[allow(clippy::too_many_arguments)]
    fn atomic_rmw(
        &mut self,
        result: ExprId,
        op: architectura_core::AtomicOp,
        addr: ExprId,
        value: ExprId,
        event: &MemoryEventContract<ExprId>,
        exceptional: &[SymbolicExceptionalRoute],
        path: &mut RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<StatementAction, ExprError> {
        let address = self.instantiate(addr, visit)?;
        let value = self.instantiate(value, visit)?;
        let event = self.instantiate_event(event, visit)?;
        let mut memory = path.memory.clone();
        let mut effects = path.effects.clone();
        match self.context.effects.atomic_rmw(
            &self.context.memory,
            self.program.arena_mut(),
            &mut memory,
            &mut effects,
            AtomicRmwEffect {
                op,
                address,
                value,
                event: &event,
            },
        ) {
            Err(error) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::AtomicRmw {
                        op,
                        event: event.clone(),
                    },
                    address,
                    Some(value),
                    None,
                    None,
                    None,
                    None,
                    SymbolicEventOutcome::PolicyError,
                ));
                Ok(policy_error(error))
            }
            Ok(EffectValueDecision::Unsupported) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::AtomicRmw {
                        op,
                        event: event.clone(),
                    },
                    address,
                    Some(value),
                    None,
                    None,
                    None,
                    None,
                    SymbolicEventOutcome::Unsupported,
                ));
                Ok(StatementAction::exit(
                    PathExit::Unsupported(UnsupportedReason::AtomicRmw { op, event }),
                    BTreeMap::new(),
                ))
            }
            Ok(EffectValueDecision::Fault { kind }) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::AtomicRmw {
                        op,
                        event: event.clone(),
                    },
                    address,
                    Some(value),
                    None,
                    None,
                    None,
                    None,
                    SymbolicEventOutcome::Fault { kind },
                ));
                self.dispatch_exception_path(path.clone(), kind, exceptional, visit, stack)?;
                Ok(StatementAction::Transferred)
            }
            Ok(EffectValueDecision::Value(produced)) => {
                let expected = self.program.arena().bits(result)?;
                if let Err(error) = validate_policy_results(
                    self.program.arena(),
                    PolicyDomain::Effect,
                    &[expected],
                    &[produced],
                ) {
                    path.events.push(advanced_memory_event(
                        SymbolicMemoryOperation::AtomicRmw {
                            op,
                            event: event.clone(),
                        },
                        address,
                        Some(value),
                        None,
                        None,
                        Some(produced),
                        None,
                        SymbolicEventOutcome::InvalidResult,
                    ));
                    return Ok(policy_error(error));
                }
                let known = self.predicate_truth(path, event.inputs().predicate)?;
                let outcome = applied_memory_outcome(event.request(), known);
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::AtomicRmw {
                        op,
                        event: event.clone(),
                    },
                    address,
                    Some(value),
                    None,
                    None,
                    Some(produced),
                    None,
                    outcome,
                ));
                visit.bind_results(&[result], &[produced]);
                path.memory = memory;
                path.effects = effects;
                Ok(StatementAction::Continue)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn atomic_cmpxchg(
        &mut self,
        old: ExprId,
        ok: ExprId,
        addr: ExprId,
        expected: ExprId,
        desired: ExprId,
        event: &MemoryEventContract<ExprId>,
        exceptional: &[SymbolicExceptionalRoute],
        path: &mut RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<StatementAction, ExprError> {
        let address = self.instantiate(addr, visit)?;
        let expected_value = self.instantiate(expected, visit)?;
        let desired = self.instantiate(desired, visit)?;
        let event = self.instantiate_event(event, visit)?;
        let mut memory = path.memory.clone();
        let mut effects = path.effects.clone();
        match self.context.effects.atomic_cmpxchg(
            &self.context.memory,
            self.program.arena_mut(),
            &mut memory,
            &mut effects,
            AtomicCmpxchgEffect {
                address,
                expected: expected_value,
                desired,
                event: &event,
            },
        ) {
            Err(error) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::AtomicCmpxchg {
                        event: event.clone(),
                    },
                    address,
                    None,
                    Some(expected_value),
                    Some(desired),
                    None,
                    None,
                    SymbolicEventOutcome::PolicyError,
                ));
                Ok(policy_error(error))
            }
            Ok(EffectPairDecision::Unsupported) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::AtomicCmpxchg {
                        event: event.clone(),
                    },
                    address,
                    None,
                    Some(expected_value),
                    Some(desired),
                    None,
                    None,
                    SymbolicEventOutcome::Unsupported,
                ));
                Ok(StatementAction::exit(
                    PathExit::Unsupported(UnsupportedReason::AtomicCmpxchg { event }),
                    BTreeMap::new(),
                ))
            }
            Ok(EffectPairDecision::Fault { kind }) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::AtomicCmpxchg {
                        event: event.clone(),
                    },
                    address,
                    None,
                    Some(expected_value),
                    Some(desired),
                    None,
                    None,
                    SymbolicEventOutcome::Fault { kind },
                ));
                self.dispatch_exception_path(path.clone(), kind, exceptional, visit, stack)?;
                Ok(StatementAction::Transferred)
            }
            Ok(EffectPairDecision::Values { first, second }) => {
                let widths = [
                    self.program.arena().bits(old)?,
                    self.program.arena().bits(ok)?,
                ];
                if let Err(error) = validate_policy_results(
                    self.program.arena(),
                    PolicyDomain::Effect,
                    &widths,
                    &[first, second],
                ) {
                    path.events.push(advanced_memory_event(
                        SymbolicMemoryOperation::AtomicCmpxchg {
                            event: event.clone(),
                        },
                        address,
                        None,
                        Some(expected_value),
                        Some(desired),
                        Some(first),
                        Some(second),
                        SymbolicEventOutcome::InvalidResult,
                    ));
                    return Ok(policy_error(error));
                }
                let known = self.predicate_truth(path, event.inputs().predicate)?;
                let outcome = applied_memory_outcome(event.request(), known);
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::AtomicCmpxchg {
                        event: event.clone(),
                    },
                    address,
                    None,
                    Some(expected_value),
                    Some(desired),
                    Some(first),
                    Some(second),
                    outcome,
                ));
                visit.bind_results(&[old, ok], &[first, second]);
                path.memory = memory;
                path.effects = effects;
                Ok(StatementAction::Continue)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_exclusive(
        &mut self,
        result: ExprId,
        addr: ExprId,
        event: &MemoryEventContract<ExprId>,
        exceptional: &[SymbolicExceptionalRoute],
        path: &mut RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<StatementAction, ExprError> {
        let address = self.instantiate(addr, visit)?;
        let event = self.instantiate_event(event, visit)?;
        let mut memory = path.memory.clone();
        let mut effects = path.effects.clone();
        match self.context.effects.load_exclusive(
            &self.context.memory,
            self.program.arena_mut(),
            &mut memory,
            &mut effects,
            LoadExclusiveEffect {
                address,
                event: &event,
            },
        ) {
            Err(error) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::LoadExclusive {
                        event: event.clone(),
                    },
                    address,
                    None,
                    None,
                    None,
                    None,
                    None,
                    SymbolicEventOutcome::PolicyError,
                ));
                Ok(policy_error(error))
            }
            Ok(EffectValueDecision::Unsupported) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::LoadExclusive {
                        event: event.clone(),
                    },
                    address,
                    None,
                    None,
                    None,
                    None,
                    None,
                    SymbolicEventOutcome::Unsupported,
                ));
                Ok(StatementAction::exit(
                    PathExit::Unsupported(UnsupportedReason::LoadExclusive { event }),
                    BTreeMap::new(),
                ))
            }
            Ok(EffectValueDecision::Fault { kind }) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::LoadExclusive {
                        event: event.clone(),
                    },
                    address,
                    None,
                    None,
                    None,
                    None,
                    None,
                    SymbolicEventOutcome::Fault { kind },
                ));
                self.dispatch_exception_path(path.clone(), kind, exceptional, visit, stack)?;
                Ok(StatementAction::Transferred)
            }
            Ok(EffectValueDecision::Value(value)) => {
                let expected = self.program.arena().bits(result)?;
                if let Err(error) = validate_policy_results(
                    self.program.arena(),
                    PolicyDomain::Effect,
                    &[expected],
                    &[value],
                ) {
                    path.events.push(advanced_memory_event(
                        SymbolicMemoryOperation::LoadExclusive {
                            event: event.clone(),
                        },
                        address,
                        None,
                        None,
                        None,
                        Some(value),
                        None,
                        SymbolicEventOutcome::InvalidResult,
                    ));
                    return Ok(policy_error(error));
                }
                let known = self.predicate_truth(path, event.inputs().predicate)?;
                let outcome = applied_memory_outcome(event.request(), known);
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::LoadExclusive {
                        event: event.clone(),
                    },
                    address,
                    None,
                    None,
                    None,
                    Some(value),
                    None,
                    outcome,
                ));
                visit.bind_results(&[result], &[value]);
                path.memory = memory;
                path.effects = effects;
                Ok(StatementAction::Continue)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn store_exclusive(
        &mut self,
        result: ExprId,
        addr: ExprId,
        value: ExprId,
        event: &MemoryEventContract<ExprId>,
        exceptional: &[SymbolicExceptionalRoute],
        path: &mut RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<StatementAction, ExprError> {
        let address = self.instantiate(addr, visit)?;
        let value = self.instantiate(value, visit)?;
        let event = self.instantiate_event(event, visit)?;
        let mut memory = path.memory.clone();
        let mut effects = path.effects.clone();
        match self.context.effects.store_exclusive(
            &self.context.memory,
            self.program.arena_mut(),
            &mut memory,
            &mut effects,
            StoreExclusiveEffect {
                address,
                value,
                event: &event,
            },
        ) {
            Err(error) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::StoreExclusive {
                        event: event.clone(),
                    },
                    address,
                    Some(value),
                    None,
                    None,
                    None,
                    None,
                    SymbolicEventOutcome::PolicyError,
                ));
                Ok(policy_error(error))
            }
            Ok(EffectValueDecision::Unsupported) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::StoreExclusive {
                        event: event.clone(),
                    },
                    address,
                    Some(value),
                    None,
                    None,
                    None,
                    None,
                    SymbolicEventOutcome::Unsupported,
                ));
                Ok(StatementAction::exit(
                    PathExit::Unsupported(UnsupportedReason::StoreExclusive { event }),
                    BTreeMap::new(),
                ))
            }
            Ok(EffectValueDecision::Fault { kind }) => {
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::StoreExclusive {
                        event: event.clone(),
                    },
                    address,
                    Some(value),
                    None,
                    None,
                    None,
                    None,
                    SymbolicEventOutcome::Fault { kind },
                ));
                self.dispatch_exception_path(path.clone(), kind, exceptional, visit, stack)?;
                Ok(StatementAction::Transferred)
            }
            Ok(EffectValueDecision::Value(status)) => {
                if let Err(error) = validate_policy_results(
                    self.program.arena(),
                    PolicyDomain::Effect,
                    &[1],
                    &[status],
                ) {
                    path.events.push(advanced_memory_event(
                        SymbolicMemoryOperation::StoreExclusive {
                            event: event.clone(),
                        },
                        address,
                        Some(value),
                        None,
                        None,
                        None,
                        Some(status),
                        SymbolicEventOutcome::InvalidResult,
                    ));
                    return Ok(policy_error(error));
                }
                let known = self.predicate_truth(path, event.inputs().predicate)?;
                let outcome = applied_memory_outcome(event.request(), known);
                path.events.push(advanced_memory_event(
                    SymbolicMemoryOperation::StoreExclusive {
                        event: event.clone(),
                    },
                    address,
                    Some(value),
                    None,
                    None,
                    None,
                    Some(status),
                    outcome,
                ));
                visit.bind_results(&[result], &[status]);
                path.memory = memory;
                path.effects = effects;
                Ok(StatementAction::Continue)
            }
        }
    }

    /// Whether `condition` holds on `path`: decided by a constant, or implied (either way) by
    /// the path's constraints; `None` when neither decides it.
    fn truth(
        &mut self,
        path: &mut RunnerPath<M, I, C, E>,
        condition: ExprId,
    ) -> Result<Option<bool>, ExprError> {
        let condition = simplified(
            self.program.arena_mut(),
            &self.config.simplification,
            condition,
        );
        if let Some(truth) = constant_truth(self.program.arena(), condition)? {
            return Ok(Some(truth));
        }
        path.feasibility.truth(self.program.arena_mut(), condition)
    }

    /// `condition`, or the constant the path decides it to be: memory policies see a guard the
    /// path decides as that constant.
    fn decided(
        &mut self,
        path: &mut RunnerPath<M, I, C, E>,
        condition: ExprId,
    ) -> Result<ExprId, ExprError> {
        match self.truth(path, condition)? {
            Some(truth) if self.program.arena().constant_u64(condition)?.is_none() => {
                self.program.arena_mut().imm(u64::from(truth), 1)
            }
            _ => Ok(simplified(
                self.program.arena_mut(),
                &self.config.simplification,
                condition,
            )),
        }
    }

    /// [`Self::truth`] of an optional guard (`None` when there is none).
    fn predicate_truth(
        &mut self,
        path: &mut RunnerPath<M, I, C, E>,
        predicate: Option<ExprId>,
    ) -> Result<Option<bool>, ExprError> {
        match predicate {
            Some(condition) => self.truth(path, condition),
            None => Ok(None),
        }
    }

    fn conditional_operand(
        &mut self,
        operand: ExprId,
        condition: ExprId,
        request: &MemoryAccessRequest,
        kind: ConditionalOperand,
        path: &mut RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
    ) -> Result<Option<ExprId>, ExprError> {
        let Some(false) = self.truth(path, condition)? else {
            return self.instantiate(operand, visit).map(Some);
        };
        let GuardPolicy::Conditional { evaluation, .. } = request.guard else {
            return self.instantiate(operand, visit).map(Some);
        };
        let evaluation = match kind {
            ConditionalOperand::Address => evaluation.address,
            ConditionalOperand::Data => evaluation.data,
        };
        match evaluation {
            EvaluationStrictness::EvaluatedWhenFalse => self.instantiate(operand, visit).map(Some),
            EvaluationStrictness::SuppressedWhenFalse | EvaluationStrictness::Unknown => Ok(None),
            _ => Ok(None),
        }
    }

    fn concolic_suppression_mismatch(
        observation: usize,
        kind: ConcolicObservationKind,
    ) -> Box<PathExit> {
        Box::new(PathExit::ConcolicBoundary(ConcolicBoundary::Mismatch {
            observation,
            expected: kind,
            actual: kind,
            reason: ConcolicMismatchReason::SuppressionNotPermitted,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn concolic_load(
        &mut self,
        result: ExprId,
        address: Option<ExprId>,
        condition: Option<ExprId>,
        request: &MemoryAccessRequest,
        unsupported: UnsupportedReason,
        path: &mut RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
    ) -> Result<StatementAction, ExprError> {
        let guided = match self.concolic_peek(&[
            ConcolicObservationKind::Load,
            ConcolicObservationKind::SuppressedLoad,
        ]) {
            Ok(Some(guided)) => guided,
            Ok(None) => unreachable!("concolic memory dispatch requires a guided runtime"),
            Err(exit) => return Ok(StatementAction::exit(exit, BTreeMap::new())),
        };
        let (observation, input) = guided;
        let mut staged = path.clone();
        match &input {
            ConcolicObservation::Load {
                address: observed_address,
                value: observed_value,
            } => {
                let mut constraints = Vec::new();
                let mut alternative = None;
                if let Some(condition) = condition {
                    match self.truth(&mut staged, condition)? {
                        Some(true) => {}
                        Some(false) => {
                            return Ok(StatementAction::exit(
                                Self::concolic_infeasible(
                                    observation,
                                    ConcolicObservationKind::Load,
                                    ConcolicObservationKind::Load,
                                ),
                                BTreeMap::new(),
                            ));
                        }
                        None => match self.concolic_boolean_constraint(
                            &mut staged,
                            condition,
                            true,
                            observation,
                            ConcolicObservationKind::Load,
                            ConcolicObservationKind::Load,
                        ) {
                            Ok((constraint, negated)) => {
                                constraints.push(constraint);
                                alternative =
                                    Some((ConcolicAlternativeKind::ConditionalMemory, negated));
                            }
                            Err(exit) => {
                                return Ok(StatementAction::exit(exit, BTreeMap::new()));
                            }
                        },
                    }
                }
                let Some(address) = address else {
                    return Ok(StatementAction::exit(
                        Self::concolic_suppression_mismatch(
                            observation,
                            ConcolicObservationKind::Load,
                        ),
                        BTreeMap::new(),
                    ));
                };
                let address_equal = match self.concolic_equal_constraint(
                    &mut staged,
                    address,
                    observed_address,
                    ConcolicValueRole::Address,
                    observation,
                    ConcolicObservationKind::Load,
                    ConcolicObservationKind::Load,
                ) {
                    Ok(equal) => equal,
                    Err(exit) => return Ok(StatementAction::exit(exit, BTreeMap::new())),
                };
                constraints.push(address_equal);
                let result_bits = self.program.arena().bits(result)?;
                if let Err(exit) = Self::concolic_width(
                    observation,
                    ConcolicObservationKind::Load,
                    ConcolicObservationKind::Load,
                    ConcolicValueRole::Data,
                    result_bits,
                    observed_value.bits(),
                ) {
                    return Ok(StatementAction::exit(exit, BTreeMap::new()));
                }
                let value = self
                    .program
                    .arena_mut()
                    .constant(observed_value.limbs(), observed_value.bits())?;
                if let Err(exit) =
                    self.concolic_commit(observation, input, constraints, alternative)
                {
                    return Ok(StatementAction::exit(exit, BTreeMap::new()));
                }
                let mut event = ordinary_memory_event(
                    SymbolicMemoryOperation::Load {
                        request: request.clone(),
                    },
                    Some(address),
                    None,
                    condition,
                    Some(value),
                    SymbolicEventOutcome::Applied,
                );
                event.set_visibility(EventVisibility::Visible);
                staged.events.push(event);
                *path = staged;
                visit.bind_results(&[result], &[value]);
                Ok(StatementAction::Continue)
            }
            ConcolicObservation::SuppressedLoad => {
                let Some(condition) = condition else {
                    return Ok(StatementAction::exit(
                        Self::concolic_suppression_mismatch(
                            observation,
                            ConcolicObservationKind::SuppressedLoad,
                        ),
                        BTreeMap::new(),
                    ));
                };
                let GuardPolicy::Conditional {
                    evaluation,
                    false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                    false_load,
                    ..
                } = &request.guard
                else {
                    return Ok(StatementAction::exit(
                        Self::concolic_suppression_mismatch(
                            observation,
                            ConcolicObservationKind::SuppressedLoad,
                        ),
                        BTreeMap::new(),
                    ));
                };
                let mut constraints = Vec::new();
                let mut alternative = None;
                match self.truth(&mut staged, condition)? {
                    Some(false) => {}
                    Some(true) => {
                        return Ok(StatementAction::exit(
                            Self::concolic_infeasible(
                                observation,
                                ConcolicObservationKind::SuppressedLoad,
                                ConcolicObservationKind::SuppressedLoad,
                            ),
                            BTreeMap::new(),
                        ));
                    }
                    None => match self.concolic_boolean_constraint(
                        &mut staged,
                        condition,
                        false,
                        observation,
                        ConcolicObservationKind::SuppressedLoad,
                        ConcolicObservationKind::SuppressedLoad,
                    ) {
                        Ok((constraint, negated)) => {
                            constraints.push(constraint);
                            alternative =
                                Some((ConcolicAlternativeKind::ConditionalMemory, negated));
                        }
                        Err(exit) => return Ok(StatementAction::exit(exit, BTreeMap::new())),
                    },
                }
                let address = match evaluation.address {
                    EvaluationStrictness::EvaluatedWhenFalse => address,
                    EvaluationStrictness::SuppressedWhenFalse => None,
                    _ => {
                        return Ok(StatementAction::exit(
                            PathExit::Unsupported(unsupported),
                            BTreeMap::new(),
                        ));
                    }
                };
                let value = match false_load {
                    FalseLoadValue::Zero => {
                        self.program.arena_mut().zero(request.data_width_bits)?
                    }
                    FalseLoadValue::AllOnes => {
                        let limbs =
                            vec![u64::MAX; usize::from(request.data_width_bits.div_ceil(64))];
                        self.program
                            .arena_mut()
                            .constant(&limbs, request.data_width_bits)?
                    }
                    FalseLoadValue::Constant(pattern)
                        if pattern.bits() == request.data_width_bits =>
                    {
                        self.program
                            .arena_mut()
                            .constant(pattern.limbs(), pattern.bits())?
                    }
                    _ => {
                        return Ok(StatementAction::exit(
                            PathExit::Unsupported(unsupported),
                            BTreeMap::new(),
                        ));
                    }
                };
                if let Err(exit) =
                    self.concolic_commit(observation, input, constraints, alternative)
                {
                    return Ok(StatementAction::exit(exit, BTreeMap::new()));
                }
                staged.events.push(ordinary_memory_event(
                    SymbolicMemoryOperation::Load {
                        request: request.clone(),
                    },
                    address,
                    None,
                    Some(condition),
                    Some(value),
                    SymbolicEventOutcome::Suppressed,
                ));
                *path = staged;
                visit.bind_results(&[result], &[value]);
                Ok(StatementAction::Continue)
            }
            _ => unreachable!("the observation kind was checked"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn concolic_store(
        &mut self,
        address: Option<ExprId>,
        value: Option<ExprId>,
        condition: Option<ExprId>,
        request: &MemoryAccessRequest,
        unsupported: UnsupportedReason,
        path: &mut RunnerPath<M, I, C, E>,
    ) -> Result<StatementAction, ExprError> {
        let guided = match self.concolic_peek(&[
            ConcolicObservationKind::Store,
            ConcolicObservationKind::SuppressedStore,
        ]) {
            Ok(Some(guided)) => guided,
            Ok(None) => unreachable!("concolic memory dispatch requires a guided runtime"),
            Err(exit) => return Ok(StatementAction::exit(exit, BTreeMap::new())),
        };
        let (observation, input) = guided;
        let mut staged = path.clone();
        match &input {
            ConcolicObservation::Store {
                address: observed_address,
                value: observed_value,
            } => {
                let mut constraints = Vec::new();
                let mut alternative = None;
                if let Some(condition) = condition {
                    match self.truth(&mut staged, condition)? {
                        Some(true) => {}
                        Some(false) => {
                            return Ok(StatementAction::exit(
                                Self::concolic_infeasible(
                                    observation,
                                    ConcolicObservationKind::Store,
                                    ConcolicObservationKind::Store,
                                ),
                                BTreeMap::new(),
                            ));
                        }
                        None => match self.concolic_boolean_constraint(
                            &mut staged,
                            condition,
                            true,
                            observation,
                            ConcolicObservationKind::Store,
                            ConcolicObservationKind::Store,
                        ) {
                            Ok((constraint, negated)) => {
                                constraints.push(constraint);
                                alternative =
                                    Some((ConcolicAlternativeKind::ConditionalMemory, negated));
                            }
                            Err(exit) => {
                                return Ok(StatementAction::exit(exit, BTreeMap::new()));
                            }
                        },
                    }
                }
                let (Some(address), Some(value)) = (address, value) else {
                    return Ok(StatementAction::exit(
                        Self::concolic_suppression_mismatch(
                            observation,
                            ConcolicObservationKind::Store,
                        ),
                        BTreeMap::new(),
                    ));
                };
                let address_equal = match self.concolic_equal_constraint(
                    &mut staged,
                    address,
                    observed_address,
                    ConcolicValueRole::Address,
                    observation,
                    ConcolicObservationKind::Store,
                    ConcolicObservationKind::Store,
                ) {
                    Ok(equal) => equal,
                    Err(exit) => return Ok(StatementAction::exit(exit, BTreeMap::new())),
                };
                constraints.push(address_equal);
                let value_equal = match self.concolic_equal_constraint(
                    &mut staged,
                    value,
                    observed_value,
                    ConcolicValueRole::Data,
                    observation,
                    ConcolicObservationKind::Store,
                    ConcolicObservationKind::Store,
                ) {
                    Ok(equal) => equal,
                    Err(exit) => return Ok(StatementAction::exit(exit, BTreeMap::new())),
                };
                constraints.push(value_equal);
                if let Err(exit) =
                    self.concolic_commit(observation, input, constraints, alternative)
                {
                    return Ok(StatementAction::exit(exit, BTreeMap::new()));
                }
                let mut event = ordinary_memory_event(
                    SymbolicMemoryOperation::Store {
                        request: request.clone(),
                    },
                    Some(address),
                    Some(value),
                    condition,
                    None,
                    SymbolicEventOutcome::Applied,
                );
                event.set_visibility(EventVisibility::Visible);
                staged.events.push(event);
                *path = staged;
                Ok(StatementAction::Continue)
            }
            ConcolicObservation::SuppressedStore => {
                let Some(condition) = condition else {
                    return Ok(StatementAction::exit(
                        Self::concolic_suppression_mismatch(
                            observation,
                            ConcolicObservationKind::SuppressedStore,
                        ),
                        BTreeMap::new(),
                    ));
                };
                let GuardPolicy::Conditional {
                    evaluation,
                    false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                    ..
                } = &request.guard
                else {
                    return Ok(StatementAction::exit(
                        Self::concolic_suppression_mismatch(
                            observation,
                            ConcolicObservationKind::SuppressedStore,
                        ),
                        BTreeMap::new(),
                    ));
                };
                let mut constraints = Vec::new();
                let mut alternative = None;
                match self.truth(&mut staged, condition)? {
                    Some(false) => {}
                    Some(true) => {
                        return Ok(StatementAction::exit(
                            Self::concolic_infeasible(
                                observation,
                                ConcolicObservationKind::SuppressedStore,
                                ConcolicObservationKind::SuppressedStore,
                            ),
                            BTreeMap::new(),
                        ));
                    }
                    None => match self.concolic_boolean_constraint(
                        &mut staged,
                        condition,
                        false,
                        observation,
                        ConcolicObservationKind::SuppressedStore,
                        ConcolicObservationKind::SuppressedStore,
                    ) {
                        Ok((constraint, negated)) => {
                            constraints.push(constraint);
                            alternative =
                                Some((ConcolicAlternativeKind::ConditionalMemory, negated));
                        }
                        Err(exit) => return Ok(StatementAction::exit(exit, BTreeMap::new())),
                    },
                }
                let address = match evaluation.address {
                    EvaluationStrictness::EvaluatedWhenFalse => address,
                    EvaluationStrictness::SuppressedWhenFalse => None,
                    _ => {
                        return Ok(StatementAction::exit(
                            PathExit::Unsupported(unsupported),
                            BTreeMap::new(),
                        ));
                    }
                };
                let value = match evaluation.data {
                    EvaluationStrictness::EvaluatedWhenFalse => value,
                    EvaluationStrictness::SuppressedWhenFalse => None,
                    _ => {
                        return Ok(StatementAction::exit(
                            PathExit::Unsupported(unsupported),
                            BTreeMap::new(),
                        ));
                    }
                };
                if let Err(exit) =
                    self.concolic_commit(observation, input, constraints, alternative)
                {
                    return Ok(StatementAction::exit(exit, BTreeMap::new()));
                }
                staged.events.push(ordinary_memory_event(
                    SymbolicMemoryOperation::Store {
                        request: request.clone(),
                    },
                    address,
                    value,
                    Some(condition),
                    None,
                    SymbolicEventOutcome::Suppressed,
                ));
                *path = staged;
                Ok(StatementAction::Continue)
            }
            _ => unreachable!("the observation kind was checked"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn policy_load(
        &mut self,
        result: ExprId,
        address: Option<ExprId>,
        condition: Option<ExprId>,
        request: &MemoryAccessRequest,
        unsupported: UnsupportedReason,
        path: &mut RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
        exceptional: &[SymbolicExceptionalRoute],
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<StatementAction, ExprError> {
        if self.concolic.is_some() {
            return self.concolic_load(
                result,
                address,
                condition,
                request,
                unsupported,
                path,
                visit,
            );
        }
        let mut memory = path.memory.clone();
        let decision = self.context.memory.load(
            self.program.arena_mut(),
            &mut memory,
            MemoryLoad {
                address,
                condition,
                request,
            },
        );
        match decision {
            Err(error) => {
                path.events.push(ordinary_memory_event(
                    SymbolicMemoryOperation::Load {
                        request: request.clone(),
                    },
                    address,
                    None,
                    condition,
                    None,
                    SymbolicEventOutcome::PolicyError,
                ));
                Ok(policy_error(error))
            }
            Ok(MemoryLoadDecision::Unsupported) => {
                path.events.push(ordinary_memory_event(
                    SymbolicMemoryOperation::Load {
                        request: request.clone(),
                    },
                    address,
                    None,
                    condition,
                    None,
                    SymbolicEventOutcome::Unsupported,
                ));
                Ok(StatementAction::exit(
                    PathExit::Unsupported(unsupported),
                    BTreeMap::new(),
                ))
            }
            Ok(MemoryLoadDecision::Fault { kind }) => {
                // `memory` is deliberately discarded: a faulting access cannot
                // commit policy mutations performed while deciding the access.
                path.events.push(ordinary_memory_event(
                    SymbolicMemoryOperation::Load {
                        request: request.clone(),
                    },
                    address,
                    None,
                    condition,
                    None,
                    SymbolicEventOutcome::Fault { kind },
                ));
                self.dispatch_exception_path(path.clone(), kind, exceptional, visit, stack)?;
                Ok(StatementAction::Transferred)
            }
            Ok(MemoryLoadDecision::Value(value)) => {
                let expected = self.program.arena().bits(result)?;
                if let Err(error) = validate_policy_results(
                    self.program.arena(),
                    PolicyDomain::Memory,
                    &[expected],
                    &[value],
                ) {
                    path.events.push(ordinary_memory_event(
                        SymbolicMemoryOperation::Load {
                            request: request.clone(),
                        },
                        address,
                        None,
                        condition,
                        Some(value),
                        SymbolicEventOutcome::InvalidResult,
                    ));
                    return Ok(policy_error(error));
                }
                let known = self.predicate_truth(path, condition)?;
                let outcome = applied_memory_outcome(request, known);
                let visibility = if matches!(outcome, SymbolicEventOutcome::Suppressed) {
                    EventVisibility::AttemptedOnly
                } else {
                    EventVisibility::Visible
                };
                let mut event = ordinary_memory_event(
                    SymbolicMemoryOperation::Load {
                        request: request.clone(),
                    },
                    address,
                    None,
                    condition,
                    Some(value),
                    outcome,
                );
                event.set_visibility(visibility);
                path.events.push(event);
                visit.bind_results(&[result], &[value]);
                path.memory = memory;
                Ok(StatementAction::Continue)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn policy_store(
        &mut self,
        address: Option<ExprId>,
        value: Option<ExprId>,
        condition: Option<ExprId>,
        request: &MemoryAccessRequest,
        unsupported: UnsupportedReason,
        path: &mut RunnerPath<M, I, C, E>,
        exceptional: &[SymbolicExceptionalRoute],
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<StatementAction, ExprError> {
        if self.concolic.is_some() {
            return self.concolic_store(address, value, condition, request, unsupported, path);
        }
        let mut memory = path.memory.clone();
        let decision = self.context.memory.store(
            self.program.arena_mut(),
            &mut memory,
            MemoryStore {
                address,
                value,
                condition,
                request,
            },
        );
        match decision {
            Err(error) => {
                path.events.push(ordinary_memory_event(
                    SymbolicMemoryOperation::Store {
                        request: request.clone(),
                    },
                    address,
                    value,
                    condition,
                    None,
                    SymbolicEventOutcome::PolicyError,
                ));
                Ok(policy_error(error))
            }
            Ok(MemoryStoreDecision::Unsupported) => {
                path.events.push(ordinary_memory_event(
                    SymbolicMemoryOperation::Store {
                        request: request.clone(),
                    },
                    address,
                    value,
                    condition,
                    None,
                    SymbolicEventOutcome::Unsupported,
                ));
                Ok(StatementAction::exit(
                    PathExit::Unsupported(unsupported),
                    BTreeMap::new(),
                ))
            }
            Ok(MemoryStoreDecision::Fault { kind }) => {
                // As with loads and atomic effects, the staged mutation is not
                // visible on the fault path.
                path.events.push(ordinary_memory_event(
                    SymbolicMemoryOperation::Store {
                        request: request.clone(),
                    },
                    address,
                    value,
                    condition,
                    None,
                    SymbolicEventOutcome::Fault { kind },
                ));
                self.dispatch_exception_path(path.clone(), kind, exceptional, visit, stack)?;
                Ok(StatementAction::Transferred)
            }
            Ok(MemoryStoreDecision::Applied) => {
                let known = self.predicate_truth(path, condition)?;
                let outcome = applied_memory_outcome(request, known);
                let visibility = if matches!(outcome, SymbolicEventOutcome::Suppressed) {
                    EventVisibility::AttemptedOnly
                } else {
                    EventVisibility::Visible
                };
                let mut event = ordinary_memory_event(
                    SymbolicMemoryOperation::Store {
                        request: request.clone(),
                    },
                    address,
                    value,
                    condition,
                    None,
                    outcome,
                );
                event.set_visibility(visibility);
                path.events.push(event);
                path.memory = memory;
                Ok(StatementAction::Continue)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn policy_probe_write(
        &mut self,
        address: Option<ExprId>,
        condition: Option<ExprId>,
        request: &MemoryAccessRequest,
        path: &mut RunnerPath<M, I, C, E>,
        exceptional: &[SymbolicExceptionalRoute],
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<StatementAction, ExprError> {
        let event = |outcome| {
            ordinary_memory_event(
                SymbolicMemoryOperation::WriteProbe {
                    request: request.clone(),
                },
                address,
                None,
                condition,
                None,
                outcome,
            )
        };
        let unsupported = || {
            StatementAction::exit(
                PathExit::Unsupported(UnsupportedReason::WriteProbe {
                    request: request.clone(),
                }),
                BTreeMap::new(),
            )
        };
        // A concrete guide observes transferred values; a probe transfers
        // none, so a guided run cannot place it.
        if self.concolic.is_some() {
            path.events.push(event(SymbolicEventOutcome::Unsupported));
            return Ok(unsupported());
        }
        let decision = self.context.memory.probe_write(
            self.program.arena_mut(),
            &path.memory,
            MemoryWriteProbe {
                address,
                condition,
                request,
            },
        );
        match decision {
            Err(error) => {
                path.events.push(event(SymbolicEventOutcome::PolicyError));
                Ok(policy_error(error))
            }
            Ok(MemoryWriteProbeDecision::Unsupported) => {
                path.events.push(event(SymbolicEventOutcome::Unsupported));
                Ok(unsupported())
            }
            Ok(MemoryWriteProbeDecision::Fault { kind }) => {
                path.events
                    .push(event(SymbolicEventOutcome::Fault { kind }));
                self.dispatch_exception_path(path.clone(), kind, exceptional, visit, stack)?;
                Ok(StatementAction::Transferred)
            }
            Ok(MemoryWriteProbeDecision::Permitted) => {
                let known = self.predicate_truth(path, condition)?;
                let outcome = applied_memory_outcome(request, known);
                let visibility = if matches!(outcome, SymbolicEventOutcome::Suppressed) {
                    EventVisibility::AttemptedOnly
                } else {
                    EventVisibility::Visible
                };
                let mut probe = event(outcome);
                probe.set_visibility(visibility);
                path.events.push(probe);
                Ok(StatementAction::Continue)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_explicit_fault(
        &mut self,
        mut path: RunnerPath<M, I, C, E>,
        kind: FaultKind,
        conditional: bool,
        exceptional: &[SymbolicExceptionalRoute],
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<(), ExprError> {
        let mut memory = path.memory.clone();
        let mut effects = path.effects.clone();
        match self.context.effects.fault(
            &self.context.memory,
            self.program.arena_mut(),
            &mut memory,
            &mut effects,
            FaultEffect {
                kind,
                conditional,
                trap: None,
            },
        ) {
            Err(error) => {
                self.finish(path, policy_exit(error), BTreeMap::new());
            }
            Ok(EffectDecision::Unsupported) => {
                self.finish(
                    path,
                    PathExit::Unsupported(UnsupportedReason::Fault {
                        kind,
                        conditional,
                        trap: None,
                    }),
                    BTreeMap::new(),
                );
            }
            Ok(EffectDecision::Applied) => {
                path.memory = memory;
                path.effects = effects;
                self.dispatch_exception_path(path, Some(kind), exceptional, visit, stack)?;
            }
        }
        Ok(())
    }

    fn matching_exceptional_routes(
        kind: Option<FaultKind>,
        exceptional: &[SymbolicExceptionalRoute],
    ) -> Vec<SymbolicExceptionalRoute> {
        let mut matching = match kind {
            Some(kind) => {
                let exact = exceptional
                    .iter()
                    .filter(|route| route.edge.kind == Some(kind))
                    .cloned()
                    .collect::<Vec<_>>();
                if exact.is_empty() {
                    exceptional
                        .iter()
                        .filter(|route| route.edge.kind.is_none())
                        .cloned()
                        .collect()
                } else {
                    exact
                }
            }
            None => {
                let unresolved = exceptional
                    .iter()
                    .filter(|route| route.edge.kind.is_none())
                    .cloned()
                    .collect::<Vec<_>>();
                if unresolved.is_empty() {
                    exceptional.to_vec()
                } else {
                    unresolved
                }
            }
        };
        let Some(priority) = matching.iter().map(|route| route.edge.priority).min() else {
            return matching;
        };
        matching.retain(|route| route.edge.priority == priority);
        matching
    }

    fn dispatch_exception_path(
        &mut self,
        mut path: RunnerPath<M, I, C, E>,
        kind: Option<FaultKind>,
        exceptional: &[SymbolicExceptionalRoute],
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<(), ExprError> {
        Self::classify_exception_event_visibility(&mut path);
        let routes = Self::matching_exceptional_routes(kind, exceptional);
        if routes.is_empty() {
            self.finish(path, PathExit::Fault { kind }, BTreeMap::new());
            return Ok(());
        }
        if self.concolic.is_some() && routes.len() > 1 {
            self.finish(
                path,
                PathExit::ConcolicBoundary(ConcolicBoundary::UnsupportedFork {
                    kind: ConcolicForkKind::ExceptionalRoute,
                }),
                BTreeMap::new(),
            );
            return Ok(());
        }
        if !self.claim_forks(routes.len().saturating_sub(1)) {
            self.finish(
                path,
                PathExit::BudgetExceeded(BudgetKind::Paths),
                BTreeMap::new(),
            );
            return Ok(());
        }

        let mut routed = Vec::with_capacity(routes.len());
        for (route_index, route) in routes.into_iter().enumerate() {
            let mut next = path.clone();
            next.order.push(route_index);
            let checkpointed = next.transaction.as_ref().is_some_and(|transaction| {
                matches!(
                    transaction.model,
                    TransactionModel::Restartable
                        | TransactionModel::PermittedMemorySubset
                        | TransactionModel::Aarch64StructuredStore
                )
            });
            let (mut memory, mut effects) = if checkpointed {
                let transaction = next
                    .transaction
                    .as_ref()
                    .expect("the checkpoint predicate proved an active transaction");
                (
                    transaction.checkpoint_memory.clone(),
                    transaction.checkpoint_effects.clone(),
                )
            } else {
                (next.memory.clone(), next.effects.clone())
            };

            let transition = ExceptionalTransition {
                edge: route.edge,
                memory: &route.memory,
            };
            let decision = if route.memory.unknown_if_nonfaulting.is_empty() {
                self.context.effects.exceptional_transition(
                    &self.context.memory,
                    self.program.arena_mut(),
                    &mut memory,
                    &mut effects,
                    transition,
                )
            } else if let Some(SymbolicExecutionEvent::Memory(fault)) = next.events.last() {
                self.context.effects.unknown_memory_exceptional_transition(
                    &self.context.memory,
                    self.program.arena_mut(),
                    &mut memory,
                    &mut effects,
                    transition,
                    fault,
                )
            } else {
                Ok(EffectDecision::Unsupported)
            };
            match decision {
                Err(error) => {
                    self.finish(next, policy_exit(error), BTreeMap::new());
                    continue;
                }
                Ok(EffectDecision::Unsupported) => {
                    self.finish(
                        next,
                        PathExit::Unsupported(UnsupportedReason::ExceptionalTransition {
                            edge: route.edge,
                            memory: route.memory,
                        }),
                        BTreeMap::new(),
                    );
                    continue;
                }
                Ok(EffectDecision::Applied) => {}
            }

            // Exception-edge assignments are parallel, just like ordinary CFG
            // edges: instantiate every source in the faulting visit before
            // replacing any destination parameter.
            let mut values = Vec::with_capacity(route.arguments.assignments.len());
            let mut argument_error = None;
            for assignment in &route.arguments.assignments {
                match self.instantiate(assignment.argument, visit) {
                    Ok(value) => values.push(value),
                    Err(error) => {
                        argument_error = Some(error);
                        break;
                    }
                }
            }
            if let Some(error) = argument_error {
                self.finish(next, expression_exit(error), BTreeMap::new());
                continue;
            }
            for (assignment, value) in route.arguments.assignments.iter().zip(values) {
                next.bindings.insert(assignment.parameter, value);
            }
            next.memory = memory;
            next.effects = effects;
            self.retain_instruction_epoch_for_target(&mut next, route.target);
            next.block = route.target;
            if next.exceptional.len() >= self.config.diagnostics.max_exceptional_outcomes_per_path {
                self.finish(
                    next,
                    PathExit::BudgetExceeded(BudgetKind::ExceptionalOutcomes),
                    BTreeMap::new(),
                );
                continue;
            }
            next.exceptional.push(ExceptionalOutcome {
                edge: route.edge,
                memory: route.memory,
            });
            routed.push(next);
        }

        // Preserve the authored order under the executor's depth-first stack.
        routed.reverse();
        stack.extend(routed);
        Ok(())
    }

    fn classify_exception_event_visibility(path: &mut RunnerPath<M, I, C, E>) {
        let Some(transaction) = &path.transaction else {
            return;
        };
        let visibility = match transaction.model {
            TransactionModel::Restartable => EventVisibility::RolledBack,
            TransactionModel::PermittedMemorySubset => EventVisibility::OptionallyVisible,
            TransactionModel::Aarch64StructuredStore => EventVisibility::UnknownIfNonFaulting,
            TransactionModel::Progressive => return,
        };
        for event in path.events[transaction.checkpoint_events..].iter_mut() {
            if event.is_visible_mutation() {
                event.set_visibility(visibility);
            }
        }
    }

    fn run_terminator(
        &mut self,
        terminator: &SymbolicTerminator,
        exceptional: &[SymbolicExceptionalRoute],
        path: RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) {
        let error_path = path.clone();
        let action = match terminator {
            SymbolicTerminator::Trap { trap, state } => {
                if let Err(error) =
                    self.execute_terminal_trap(path, *trap, false, state, exceptional, visit, stack)
                {
                    self.finish(error_path, expression_exit(error), BTreeMap::new());
                }
                return;
            }
            SymbolicTerminator::ConditionalTrap {
                condition,
                trap,
                fallthrough,
                trap_state,
            } => {
                if let Err(error) = self.run_conditional_terminal_trap(
                    path,
                    *condition,
                    *trap,
                    fallthrough,
                    trap_state,
                    exceptional,
                    visit,
                    stack,
                ) {
                    self.finish(error_path, expression_exit(error), BTreeMap::new());
                }
                return;
            }
            _ => self.terminator_action_inner(terminator, path, visit),
        };
        match action {
            Ok(TerminatorAction::Continue(next)) => stack.push(next),
            Ok(TerminatorAction::Fork(mut paths)) => {
                // Reverse push preserves authored/taken-first order under DFS.
                paths.reverse();
                stack.extend(paths);
            }
            Ok(TerminatorAction::Exit(path, exit, registers)) => {
                self.finish(path, *exit, registers)
            }
            Ok(TerminatorAction::Pruned(count)) => self.report.stats.paths_pruned += count,
            Err(error) => self.finish(error_path, expression_exit(error), BTreeMap::new()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_terminal_trap(
        &mut self,
        mut path: RunnerPath<M, I, C, E>,
        trap: ControlTrap,
        conditional: bool,
        state: &RegisterState<ExprId>,
        exceptional: &[SymbolicExceptionalRoute],
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<(), ExprError> {
        let registers = self.resolve_state(state, visit)?;
        let mut memory = path.memory.clone();
        let mut effects = path.effects.clone();
        match self.context.effects.fault(
            &self.context.memory,
            self.program.arena_mut(),
            &mut memory,
            &mut effects,
            FaultEffect {
                kind: trap.kind(),
                conditional,
                trap: Some(trap),
            },
        ) {
            Err(error) => self.finish(path, policy_exit(error), registers),
            Ok(EffectDecision::Unsupported) => self.finish(
                path,
                PathExit::Unsupported(UnsupportedReason::Fault {
                    kind: trap.kind(),
                    conditional,
                    trap: Some(trap),
                }),
                registers,
            ),
            Ok(EffectDecision::Applied) => {
                path.memory = memory;
                path.effects = effects;
                if Self::matching_exceptional_routes(Some(trap.kind()), exceptional).is_empty() {
                    self.finish(path, PathExit::Trap { trap }, registers);
                } else {
                    self.dispatch_exception_path(
                        path,
                        Some(trap.kind()),
                        exceptional,
                        visit,
                        stack,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_conditional_terminal_trap(
        &mut self,
        mut path: RunnerPath<M, I, C, E>,
        condition: ExprId,
        trap: ControlTrap,
        fallthrough: &SymbolicTarget,
        trap_state: &RegisterState<ExprId>,
        exceptional: &[SymbolicExceptionalRoute],
        visit: &mut VisitSubstitution,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) -> Result<(), ExprError> {
        let condition = self.instantiate(condition, visit)?;
        match self.truth(&mut path, condition)? {
            Some(false) => {
                let action = self.single_target(path, fallthrough, visit)?;
                self.apply_terminator_action(action, stack);
            }
            Some(true) => {
                self.execute_terminal_trap(path, trap, true, trap_state, exceptional, visit, stack)?
            }
            None => {
                let guided = match self.concolic_peek(&[ConcolicObservationKind::Branch]) {
                    Ok(guided) => guided,
                    Err(exit) => {
                        self.finish(path, exit, BTreeMap::new());
                        return Ok(());
                    }
                };
                if let Some((observation, input)) = guided {
                    let ConcolicObservation::Branch { taken } = input else {
                        unreachable!("the observation kind was checked")
                    };
                    let mut selected = path;
                    selected.order.push(usize::from(!taken));
                    let (constraint, alternative) = match self.concolic_boolean_constraint(
                        &mut selected,
                        condition,
                        taken,
                        observation,
                        ConcolicObservationKind::Branch,
                        ConcolicObservationKind::Branch,
                    ) {
                        Ok(pair) => pair,
                        Err(exit) => {
                            self.finish(selected, exit, BTreeMap::new());
                            return Ok(());
                        }
                    };
                    if let Err(exit) = self.concolic_commit(
                        observation,
                        ConcolicObservation::Branch { taken },
                        vec![constraint],
                        Some((ConcolicAlternativeKind::Branch, alternative)),
                    ) {
                        self.finish(selected, exit, BTreeMap::new());
                        return Ok(());
                    }
                    if taken {
                        self.execute_terminal_trap(
                            selected,
                            trap,
                            true,
                            trap_state,
                            exceptional,
                            visit,
                            stack,
                        )?;
                    } else {
                        let action = self.single_target(selected, fallthrough, visit)?;
                        self.apply_terminator_action(action, stack);
                    }
                    return Ok(());
                }
                let mut trapped = path.clone();
                trapped.order.push(0);
                let trap_feasible = add_constraint(
                    self.program.arena_mut(),
                    &mut trapped.constraints,
                    &mut trapped.feasibility,
                    condition,
                    self.config.diagnostics.max_constraints_per_path,
                    &self.config.simplification,
                )?;
                let negated = negate(self.program.arena_mut(), condition)?;
                let mut continued = path;
                continued.order.push(1);
                let continue_feasible = add_constraint(
                    self.program.arena_mut(),
                    &mut continued.constraints,
                    &mut continued.feasibility,
                    negated,
                    self.config.diagnostics.max_constraints_per_path,
                    &self.config.simplification,
                )?;

                if trap_feasible && continue_feasible && !self.claim_forks(1) {
                    self.finish(
                        continued,
                        PathExit::BudgetExceeded(BudgetKind::Paths),
                        BTreeMap::new(),
                    );
                    return Ok(());
                }
                if trap_feasible {
                    self.execute_terminal_trap(
                        trapped,
                        trap,
                        true,
                        trap_state,
                        exceptional,
                        visit,
                        stack,
                    )?;
                } else {
                    self.report.stats.paths_pruned += 1;
                }
                if continue_feasible {
                    let action = self.single_target(continued, fallthrough, visit)?;
                    self.apply_terminator_action(action, stack);
                } else {
                    self.report.stats.paths_pruned += 1;
                }
            }
        }
        Ok(())
    }

    fn apply_terminator_action(
        &mut self,
        action: RunnerTerminator<M, I, C, E>,
        stack: &mut Vec<RunnerPath<M, I, C, E>>,
    ) {
        match action {
            TerminatorAction::Continue(next) => stack.push(next),
            TerminatorAction::Fork(mut paths) => {
                paths.reverse();
                stack.extend(paths);
            }
            TerminatorAction::Exit(path, exit, registers) => {
                self.finish(path, *exit, registers);
            }
            TerminatorAction::Pruned(count) => self.report.stats.paths_pruned += count,
        }
    }

    fn terminator_action_inner(
        &mut self,
        terminator: &SymbolicTerminator,
        mut path: RunnerPath<M, I, C, E>,
        visit: &mut VisitSubstitution,
    ) -> Result<RunnerTerminator<M, I, C, E>, ExprError> {
        match terminator {
            SymbolicTerminator::Jump(target) => match self.resolve_target(path, target, visit)? {
                TargetAction::Continue(next) => Ok(TerminatorAction::Continue(next)),
                TargetAction::Exit {
                    path,
                    target,
                    registers,
                } => Ok(TerminatorAction::exit(
                    *path,
                    PathExit::External { target },
                    registers,
                )),
                TargetAction::Boundary { path, exit } => {
                    Ok(TerminatorAction::exit(path, exit, BTreeMap::new()))
                }
            },
            SymbolicTerminator::Branch {
                condition,
                taken,
                fallthrough,
            } => self.branch(path, *condition, taken, fallthrough, visit),
            SymbolicTerminator::Switch {
                selector,
                cases,
                default,
            } => self.switch(path, *selector, cases, default, visit),
            SymbolicTerminator::Call {
                target,
                continuation,
                summary,
            } => {
                let (resolved_target, registers) = self.resolve_terminal_target(target, visit)?;
                if let SymbolicTarget::Indirect { value, .. } = &resolved_target
                    && let Err(exit) = self.concolic_indirect_target(&mut path, *value)
                {
                    return Ok(TerminatorAction::exit(path, exit, BTreeMap::new()));
                }
                if continuation.is_none() || !summary.returns {
                    let resolved_continuation = continuation
                        .as_ref()
                        .map(|target| {
                            self.resolve_terminal_target(target, visit)
                                .map(|pair| pair.0)
                        })
                        .transpose()?;
                    return Ok(TerminatorAction::exit(
                        path,
                        PathExit::Call {
                            target: resolved_target,
                            continuation: resolved_continuation,
                        },
                        registers,
                    ));
                }

                let mut memory = path.memory.clone();
                let mut call_state = path.calls.clone();
                let decision = self.context.calls.call(
                    &self.context.memory,
                    self.program.arena_mut(),
                    &mut memory,
                    &mut call_state,
                    SummaryCall {
                        target: &resolved_target,
                        inputs: &registers,
                        summary,
                    },
                );
                match decision {
                    Err(error) => Ok(TerminatorAction::exit(
                        path,
                        policy_exit(error),
                        BTreeMap::new(),
                    )),
                    Ok(CallDecision::Unsupported) => {
                        let resolved_continuation = self
                            .resolve_terminal_target(
                                continuation
                                    .as_ref()
                                    .expect("the early return rejected an absent continuation"),
                                visit,
                            )?
                            .0;
                        Ok(TerminatorAction::exit(
                            path,
                            PathExit::Unsupported(UnsupportedReason::Call {
                                target: Box::new(resolved_target),
                                continuation: Box::new(resolved_continuation),
                                summary: summary.clone(),
                            }),
                            registers,
                        ))
                    }
                    Ok(CallDecision::Return { outputs }) => {
                        if let Err(error) =
                            validate_call_outputs(self.program.arena(), summary, &outputs)
                        {
                            return Ok(TerminatorAction::exit(
                                path,
                                policy_exit(error),
                                BTreeMap::new(),
                            ));
                        }
                        let mut continued = path;
                        continued.memory = memory;
                        continued.calls = call_state;
                        let target = continuation
                            .as_ref()
                            .expect("the early return rejected an absent continuation");
                        match self.resolve_call_continuation(continued, target, &outputs, visit)? {
                            TargetAction::Continue(next) => Ok(TerminatorAction::Continue(next)),
                            TargetAction::Exit {
                                path,
                                target,
                                registers,
                            } => Ok(TerminatorAction::exit(
                                *path,
                                PathExit::External { target },
                                registers,
                            )),
                            TargetAction::Boundary { path, exit } => {
                                Ok(TerminatorAction::exit(path, exit, BTreeMap::new()))
                            }
                        }
                    }
                }
            }
            SymbolicTerminator::Return { target, state } => {
                let target = target
                    .map(|value| self.instantiate(value, visit))
                    .transpose()?;
                if let Some(target) = target
                    && let Err(exit) = self.concolic_indirect_target(&mut path, target)
                {
                    return Ok(TerminatorAction::exit(path, exit, BTreeMap::new()));
                }
                let registers = self.resolve_state(state, visit)?;
                Ok(TerminatorAction::exit(
                    path,
                    PathExit::Return { target },
                    registers,
                ))
            }
            SymbolicTerminator::Trap { .. } | SymbolicTerminator::ConditionalTrap { .. } => {
                unreachable!("trap terminators are dispatched through the effect policy")
            }
            SymbolicTerminator::Stop { reason, state } => {
                let registers = self.resolve_state(state, visit)?;
                Ok(TerminatorAction::exit(
                    path,
                    PathExit::Stop { reason: *reason },
                    registers,
                ))
            }
            SymbolicTerminator::Unreachable => Ok(TerminatorAction::exit(
                path,
                PathExit::Unreachable,
                BTreeMap::new(),
            )),
        }
    }

    fn branch(
        &mut self,
        mut path: RunnerPath<M, I, C, E>,
        condition: ExprId,
        taken: &SymbolicTarget,
        fallthrough: &SymbolicTarget,
        visit: &mut VisitSubstitution,
    ) -> Result<RunnerTerminator<M, I, C, E>, ExprError> {
        let condition = self.instantiate(condition, visit)?;
        if let Some(truth) = self.truth(&mut path, condition)? {
            return self.single_target(path, if truth { taken } else { fallthrough }, visit);
        }

        let guided = match self.concolic_peek(&[ConcolicObservationKind::Branch]) {
            Ok(guided) => guided,
            Err(exit) => {
                return Ok(TerminatorAction::exit(path, exit, BTreeMap::new()));
            }
        };
        if let Some((observation, input)) = guided {
            let ConcolicObservation::Branch { taken: selected } = input else {
                unreachable!("the observation kind was checked")
            };
            let mut selected_path = path;
            selected_path.order.push(usize::from(!selected));
            let (constraint, alternative) = match self.concolic_boolean_constraint(
                &mut selected_path,
                condition,
                selected,
                observation,
                ConcolicObservationKind::Branch,
                ConcolicObservationKind::Branch,
            ) {
                Ok(pair) => pair,
                Err(exit) => {
                    return Ok(TerminatorAction::exit(selected_path, exit, BTreeMap::new()));
                }
            };
            if let Err(exit) = self.concolic_commit(
                observation,
                ConcolicObservation::Branch { taken: selected },
                vec![constraint],
                Some((ConcolicAlternativeKind::Branch, alternative)),
            ) {
                return Ok(TerminatorAction::exit(selected_path, exit, BTreeMap::new()));
            }
            return self.single_target(
                selected_path,
                if selected { taken } else { fallthrough },
                visit,
            );
        }

        let negated = negate(self.program.arena_mut(), condition)?;
        let mut candidates = Vec::with_capacity(2);
        for (index, (constraint, target)) in [(condition, taken), (negated, fallthrough)]
            .into_iter()
            .enumerate()
        {
            let mut branch = path.clone();
            branch.order.push(index);
            if add_constraint(
                self.program.arena_mut(),
                &mut branch.constraints,
                &mut branch.feasibility,
                constraint,
                self.config.diagnostics.max_constraints_per_path,
                &self.config.simplification,
            )? {
                candidates.push((branch, target));
            } else {
                self.report.stats.paths_pruned += 1;
            }
        }
        self.resolve_candidates(candidates, visit)
    }

    fn switch(
        &mut self,
        path: RunnerPath<M, I, C, E>,
        selector: ExprId,
        cases: &[(ControlCaseConstant, SymbolicTarget)],
        default: &SymbolicTarget,
        visit: &mut VisitSubstitution,
    ) -> Result<RunnerTerminator<M, I, C, E>, ExprError> {
        let selector = self.instantiate(selector, visit)?;
        let bits = self.program.arena().bits(selector)?;
        if let Some(value) = self.program.arena().constant_limbs(selector)? {
            let target = cases
                .iter()
                .find_map(|(case, target)| {
                    (case.bits() == bits && case.limbs() == value).then_some(target)
                })
                .unwrap_or(default);
            return self.single_target(path, target, visit);
        }
        if cases.is_empty() {
            return self.single_target(path, default, visit);
        }

        let guided = match self.concolic_peek(&[ConcolicObservationKind::Switch]) {
            Ok(guided) => guided,
            Err(exit) => {
                return Ok(TerminatorAction::exit(path, exit, BTreeMap::new()));
            }
        };
        if let Some((observation, input)) = guided {
            let ConcolicObservation::Switch { selector: observed } = &input else {
                unreachable!("the observation kind was checked")
            };
            if let Err(exit) = Self::concolic_width(
                observation,
                ConcolicObservationKind::Switch,
                ConcolicObservationKind::Switch,
                ConcolicValueRole::Selector,
                bits,
                observed.bits(),
            ) {
                return Ok(TerminatorAction::exit(path, exit, BTreeMap::new()));
            }
            let observed_constant = self
                .program
                .arena_mut()
                .constant(observed.limbs(), observed.bits())?;
            let observed_equal = self.program.arena_mut().compare(
                architectura_core::CmpOp::Eq,
                selector,
                observed_constant,
            )?;
            let mut observed_facts = path.feasibility.clone();
            if !observed_facts.assume(self.program.arena_mut(), observed_equal)? {
                return Ok(TerminatorAction::exit(
                    path,
                    Self::concolic_infeasible(
                        observation,
                        ConcolicObservationKind::Switch,
                        ConcolicObservationKind::Switch,
                    ),
                    BTreeMap::new(),
                ));
            }

            let selected_case = cases.iter().position(|(case, _)| {
                case.bits() == observed.bits() && case.limbs() == observed.limbs()
            });
            let selected_target = selected_case
                .map(|index| &cases[index].1)
                .unwrap_or(default);
            let mut selected_path = path;
            selected_path
                .order
                .push(selected_case.unwrap_or(cases.len()));
            let mut constraints = Vec::new();
            if let Some(case_index) = selected_case {
                let (case, _) = &cases[case_index];
                let value = self
                    .program
                    .arena_mut()
                    .constant(case.limbs(), case.bits())?;
                let equal = self.program.arena_mut().compare(
                    architectura_core::CmpOp::Eq,
                    selector,
                    value,
                )?;
                if !add_constraint(
                    self.program.arena_mut(),
                    &mut selected_path.constraints,
                    &mut selected_path.feasibility,
                    equal,
                    self.config.diagnostics.max_constraints_per_path,
                    &self.config.simplification,
                )? {
                    return Ok(TerminatorAction::exit(
                        selected_path,
                        Self::concolic_infeasible(
                            observation,
                            ConcolicObservationKind::Switch,
                            ConcolicObservationKind::Switch,
                        ),
                        BTreeMap::new(),
                    ));
                }
                constraints.push(equal);
            } else {
                for (case, _) in cases {
                    let value = self
                        .program
                        .arena_mut()
                        .constant(case.limbs(), case.bits())?;
                    let equal = self.program.arena_mut().compare(
                        architectura_core::CmpOp::Eq,
                        selector,
                        value,
                    )?;
                    let not_equal = negate(self.program.arena_mut(), equal)?;
                    if !add_constraint(
                        self.program.arena_mut(),
                        &mut selected_path.constraints,
                        &mut selected_path.feasibility,
                        not_equal,
                        self.config.diagnostics.max_constraints_per_path,
                        &self.config.simplification,
                    )? {
                        return Ok(TerminatorAction::exit(
                            selected_path,
                            Self::concolic_infeasible(
                                observation,
                                ConcolicObservationKind::Switch,
                                ConcolicObservationKind::Switch,
                            ),
                            BTreeMap::new(),
                        ));
                    }
                    constraints.push(not_equal);
                }
            }
            let mut guards = constraints.iter().copied();
            let mut selected_guard = guards
                .next()
                .expect("a non-empty switch has at least one selected guard");
            for guard in guards {
                selected_guard = self.program.arena_mut().binary(
                    architectura_core::BinOp::And,
                    selected_guard,
                    guard,
                )?;
            }
            let alternative = negate(self.program.arena_mut(), selected_guard)?;
            if let Err(exit) = self.concolic_commit(
                observation,
                input,
                constraints,
                Some((ConcolicAlternativeKind::Switch, alternative)),
            ) {
                return Ok(TerminatorAction::exit(selected_path, exit, BTreeMap::new()));
            }
            return self.single_target(selected_path, selected_target, visit);
        }

        let mut candidates = Vec::with_capacity(cases.len() + 1);
        let mut default_path = path.clone();
        default_path.order.push(cases.len());
        let mut default_feasible = true;
        for (case_index, (case, target)) in cases.iter().enumerate() {
            let value = self
                .program
                .arena_mut()
                .constant(case.limbs(), case.bits())?;
            let equal =
                self.program
                    .arena_mut()
                    .compare(architectura_core::CmpOp::Eq, selector, value)?;
            let mut case_path = path.clone();
            case_path.order.push(case_index);
            if add_constraint(
                self.program.arena_mut(),
                &mut case_path.constraints,
                &mut case_path.feasibility,
                equal,
                self.config.diagnostics.max_constraints_per_path,
                &self.config.simplification,
            )? {
                candidates.push((case_path, target));
            } else {
                self.report.stats.paths_pruned += 1;
            }
            let not_equal = negate(self.program.arena_mut(), equal)?;
            if !add_constraint(
                self.program.arena_mut(),
                &mut default_path.constraints,
                &mut default_path.feasibility,
                not_equal,
                self.config.diagnostics.max_constraints_per_path,
                &self.config.simplification,
            )? {
                default_feasible = false;
                break;
            }
        }
        if default_feasible {
            candidates.push((default_path, default));
        } else {
            self.report.stats.paths_pruned += 1;
        }
        self.resolve_candidates(candidates, visit)
    }

    fn single_target(
        &mut self,
        path: RunnerPath<M, I, C, E>,
        target: &SymbolicTarget,
        visit: &mut VisitSubstitution,
    ) -> Result<RunnerTerminator<M, I, C, E>, ExprError> {
        match self.resolve_target(path, target, visit)? {
            TargetAction::Continue(next) => Ok(TerminatorAction::Continue(next)),
            TargetAction::Exit {
                path,
                target,
                registers,
            } => Ok(TerminatorAction::exit(
                *path,
                PathExit::External { target },
                registers,
            )),
            TargetAction::Boundary { path, exit } => {
                Ok(TerminatorAction::exit(path, exit, BTreeMap::new()))
            }
        }
    }

    fn resolve_candidates(
        &mut self,
        candidates: Vec<RunnerCandidate<'_, M, I, C, E>>,
        visit: &mut VisitSubstitution,
    ) -> Result<RunnerTerminator<M, I, C, E>, ExprError> {
        if candidates.is_empty() {
            return Ok(TerminatorAction::Pruned(0));
        }
        if !self.claim_forks(candidates.len().saturating_sub(1)) {
            let path = candidates[0].0.clone();
            return Ok(TerminatorAction::exit(
                path,
                PathExit::BudgetExceeded(BudgetKind::Paths),
                BTreeMap::new(),
            ));
        }

        let mut continuing = Vec::new();
        let mut terminal = Vec::new();
        for (path, target) in candidates {
            match self.resolve_target(path, target, visit)? {
                TargetAction::Continue(next) => continuing.push(next),
                TargetAction::Exit {
                    path,
                    target,
                    registers,
                } => terminal.push((*path, PathExit::External { target }, registers)),
                TargetAction::Boundary {
                    path: boundary_path,
                    exit,
                } => terminal.push((boundary_path, *exit, BTreeMap::new())),
            }
        }
        for (path, exit, registers) in terminal {
            self.finish(path, exit, registers);
        }
        if continuing.is_empty() {
            Ok(TerminatorAction::Pruned(0))
        } else if continuing.len() == 1 {
            Ok(TerminatorAction::Continue(continuing.pop().unwrap()))
        } else {
            Ok(TerminatorAction::Fork(continuing))
        }
    }

    fn resolve_target(
        &mut self,
        mut path: RunnerPath<M, I, C, E>,
        target: &SymbolicTarget,
        visit: &mut VisitSubstitution,
    ) -> Result<RunnerTarget<M, I, C, E>, ExprError> {
        match target {
            SymbolicTarget::Block {
                block, arguments, ..
            } => {
                let capture_initial =
                    path.initial_registers.is_none() && path.block == SymbolicBlockId::Prologue;
                // Evaluate every source against the predecessor environment
                // before installing any destination parameter: edge assignment
                // is parallel, including loop back-edges.
                let mut values = Vec::with_capacity(arguments.assignments.len());
                for assignment in &arguments.assignments {
                    values.push(self.instantiate(assignment.argument, visit)?);
                }
                if capture_initial {
                    path.initial_registers = Some(
                        arguments
                            .assignments
                            .iter()
                            .zip(values.iter().copied())
                            .map(|(assignment, value)| (assignment.reg, value))
                            .collect(),
                    );
                }
                for (assignment, value) in arguments.assignments.iter().zip(values) {
                    path.bindings.insert(assignment.parameter, value);
                }
                self.retain_instruction_epoch_for_target(&mut path, *block);
                path.block = *block;
                Ok(TargetAction::Continue(path))
            }
            SymbolicTarget::Direct { .. } | SymbolicTarget::Indirect { .. } => {
                let (target, registers) = self.resolve_terminal_target(target, visit)?;
                if let SymbolicTarget::Indirect { value, .. } = &target
                    && let Err(exit) = self.concolic_indirect_target(&mut path, *value)
                {
                    return Ok(TargetAction::Boundary { path, exit });
                }
                Ok(TargetAction::Exit {
                    path: Box::new(path),
                    target,
                    registers,
                })
            }
        }
    }

    fn resolve_call_continuation(
        &mut self,
        mut path: RunnerPath<M, I, C, E>,
        target: &SymbolicTarget,
        outputs: &BTreeMap<ParentReg, ExprId>,
        visit: &mut VisitSubstitution,
    ) -> Result<RunnerTarget<M, I, C, E>, ExprError> {
        match target {
            SymbolicTarget::Block {
                block, arguments, ..
            } => {
                let mut values = Vec::with_capacity(arguments.assignments.len());
                for assignment in &arguments.assignments {
                    values.push(match outputs.get(&assignment.reg) {
                        Some(&value) => value,
                        None => self.instantiate(assignment.argument, visit)?,
                    });
                }
                for (assignment, value) in arguments.assignments.iter().zip(values) {
                    path.bindings.insert(assignment.parameter, value);
                }
                self.retain_instruction_epoch_for_target(&mut path, *block);
                path.block = *block;
                Ok(TargetAction::Continue(path))
            }
            SymbolicTarget::Direct { .. } | SymbolicTarget::Indirect { .. } => {
                let (target, registers) =
                    self.resolve_terminal_target_with_outputs(target, outputs, visit)?;
                if let SymbolicTarget::Indirect { value, .. } = &target
                    && let Err(exit) = self.concolic_indirect_target(&mut path, *value)
                {
                    return Ok(TargetAction::Boundary { path, exit });
                }
                Ok(TargetAction::Exit {
                    path: Box::new(path),
                    target,
                    registers,
                })
            }
        }
    }

    fn resolve_terminal_target(
        &mut self,
        target: &SymbolicTarget,
        visit: &mut VisitSubstitution,
    ) -> Result<(SymbolicTarget, BTreeMap<ParentReg, ExprId>), ExprError> {
        match target {
            SymbolicTarget::Block {
                id,
                block,
                arguments,
                context,
            } => {
                let mut resolved = Vec::with_capacity(arguments.assignments.len());
                let mut registers = BTreeMap::new();
                for assignment in &arguments.assignments {
                    let value = self.instantiate(assignment.argument, visit)?;
                    registers.insert(assignment.reg, value);
                    resolved.push(EdgeAssignment {
                        reg: assignment.reg,
                        parameter: assignment.parameter,
                        argument: value,
                    });
                }
                Ok((
                    SymbolicTarget::Block {
                        id: *id,
                        block: *block,
                        arguments: EdgeArguments {
                            assignments: resolved,
                        },
                        context: context.clone(),
                    },
                    registers,
                ))
            }
            SymbolicTarget::Direct { va, context, state } => {
                let registers = self.resolve_state(state, visit)?;
                let state = state_from_registers(&registers);
                Ok((
                    SymbolicTarget::Direct {
                        va: *va,
                        context: context.clone(),
                        state,
                    },
                    registers,
                ))
            }
            SymbolicTarget::Indirect {
                value,
                context,
                state,
            } => {
                let value = self.instantiate(*value, visit)?;
                let registers = self.resolve_state(state, visit)?;
                let state = state_from_registers(&registers);
                Ok((
                    SymbolicTarget::Indirect {
                        value,
                        context: context.clone(),
                        state,
                    },
                    registers,
                ))
            }
        }
    }

    fn resolve_terminal_target_with_outputs(
        &mut self,
        target: &SymbolicTarget,
        outputs: &BTreeMap<ParentReg, ExprId>,
        visit: &mut VisitSubstitution,
    ) -> Result<(SymbolicTarget, BTreeMap<ParentReg, ExprId>), ExprError> {
        match target {
            SymbolicTarget::Block {
                id,
                block,
                arguments,
                context,
            } => {
                let mut resolved = Vec::with_capacity(arguments.assignments.len());
                let mut registers = BTreeMap::new();
                for assignment in &arguments.assignments {
                    let value = match outputs.get(&assignment.reg) {
                        Some(&value) => value,
                        None => self.instantiate(assignment.argument, visit)?,
                    };
                    registers.insert(assignment.reg, value);
                    resolved.push(EdgeAssignment {
                        reg: assignment.reg,
                        parameter: assignment.parameter,
                        argument: value,
                    });
                }
                Ok((
                    SymbolicTarget::Block {
                        id: *id,
                        block: *block,
                        arguments: EdgeArguments {
                            assignments: resolved,
                        },
                        context: context.clone(),
                    },
                    registers,
                ))
            }
            SymbolicTarget::Direct { va, context, state } => {
                let registers = self.resolve_state_with_outputs(state, outputs, visit)?;
                let state = state_from_registers(&registers);
                Ok((
                    SymbolicTarget::Direct {
                        va: *va,
                        context: context.clone(),
                        state,
                    },
                    registers,
                ))
            }
            SymbolicTarget::Indirect {
                value,
                context,
                state,
            } => {
                let value = self.instantiate(*value, visit)?;
                let registers = self.resolve_state_with_outputs(state, outputs, visit)?;
                let state = state_from_registers(&registers);
                Ok((
                    SymbolicTarget::Indirect {
                        value,
                        context: context.clone(),
                        state,
                    },
                    registers,
                ))
            }
        }
    }

    fn resolve_state_with_outputs(
        &mut self,
        state: &RegisterState<ExprId>,
        outputs: &BTreeMap<ParentReg, ExprId>,
        visit: &mut VisitSubstitution,
    ) -> Result<BTreeMap<ParentReg, ExprId>, ExprError> {
        let mut registers = BTreeMap::new();
        for register in &state.values {
            let value = match outputs.get(&register.reg) {
                Some(&value) => value,
                None => self.instantiate(register.value, visit)?,
            };
            registers.insert(register.reg, value);
        }
        Ok(registers)
    }

    fn consume_step(&mut self, path: &mut RunnerPath<M, I, C, E>) -> bool {
        if path.steps >= self.config.paths.max_steps_per_path {
            return false;
        }
        path.steps += 1;
        self.report.stats.steps += 1;
        true
    }

    fn consume_memory(
        &mut self,
        path: &mut RunnerPath<M, I, C, E>,
        request: &MemoryAccessRequest,
    ) -> Result<(), BudgetKind> {
        let Some(events) = path.memory_events.checked_add(1) else {
            return Err(BudgetKind::MemoryEvents);
        };
        if events > self.config.memory.max_events_per_path {
            return Err(BudgetKind::MemoryEvents);
        }
        let transfer_bytes = usize::from(request.data_width_bits.div_ceil(8));
        let Some(bytes) = path.memory_bytes.checked_add(transfer_bytes) else {
            return Err(BudgetKind::MemoryBytes);
        };
        if bytes > self.config.memory.max_bytes_per_path {
            return Err(BudgetKind::MemoryBytes);
        }
        path.memory_events = events;
        path.memory_bytes = bytes;
        self.report.stats.memory_events += 1;
        self.report.stats.memory_bytes += transfer_bytes;
        Ok(())
    }

    fn claim_forks(&mut self, additional: usize) -> bool {
        let Some(total) = self.path_leaves.checked_add(additional) else {
            return false;
        };
        if total > self.config.paths.max_paths {
            return false;
        }
        self.path_leaves = total;
        self.report.stats.paths_created += additional;
        self.report.stats.forks += additional;
        true
    }

    fn finish(
        &mut self,
        path: RunnerPath<M, I, C, E>,
        exit: impl Into<PathExit>,
        registers: BTreeMap<ParentReg, ExprId>,
    ) {
        let mut exit = exit.into();
        if matches!(
            exit,
            PathExit::Return { .. }
                | PathExit::Trap { .. }
                | PathExit::Fault { .. }
                | PathExit::Stop { .. }
                | PathExit::External { .. }
                | PathExit::Call { .. }
                | PathExit::Unreachable
        ) && let Some(runtime) = &self.concolic
            && runtime.cursor < runtime.trace.observations.len()
        {
            exit = PathExit::ConcolicBoundary(ConcolicBoundary::Unused {
                observation: runtime.cursor,
                remaining: runtime.trace.observations.len() - runtime.cursor,
            });
        }
        self.completed_orders.push(path.order.clone());
        match &exit {
            PathExit::BudgetExceeded(_) => self.report.stats.budget_exits += 1,
            PathExit::Unsupported(_) => self.report.stats.unsupported_exits += 1,
            PathExit::PolicyError(_) | PathExit::Error(_) => self.report.stats.error_exits += 1,
            _ => {}
        }
        self.report.stats.paths_completed += 1;
        // What the path produced, simplified and searched.
        let simplification = self.config.simplification;
        let arena = self.program.arena_mut();
        let registers: BTreeMap<ParentReg, ExprId> = registers
            .into_iter()
            .map(|(reg, value)| (reg, reported(arena, &simplification, value)))
            .collect();
        let events: Vec<_> = path
            .events
            .into_iter()
            .map(|event| event.map_terms(|term| reported(arena, &simplification, term)))
            .collect();
        let state_delta = symbolic_state_delta(path.initial_registers.as_ref(), &registers);
        self.report.paths.push(PathResult {
            ordinal: 0,
            exit,
            constraints: path.constraints,
            registers,
            state_delta,
            exceptional: path.exceptional,
            events,
            steps: path.steps,
            memory_events: path.memory_events,
            memory_bytes: path.memory_bytes,
            block_visits: path.visits,
        });
    }
}

fn symbolic_state_delta(
    initial: Option<&BTreeMap<ParentReg, ExprId>>,
    final_state: &BTreeMap<ParentReg, ExprId>,
) -> SymbolicStateDelta {
    let Some(initial) = initial else {
        return SymbolicStateDelta::Unavailable;
    };
    // An empty terminal map after non-empty initial state is the executor's
    // existing signal that an early boundary had no complete architectural
    // state to report; it must not be misrepresented as removing registers.
    if final_state.is_empty() && !initial.is_empty() {
        return SymbolicStateDelta::Unavailable;
    }
    let mut keys = BTreeSet::new();
    keys.extend(initial.keys().copied());
    keys.extend(final_state.keys().copied());
    let registers = keys
        .into_iter()
        .filter_map(|register| {
            let before = initial.get(&register).copied();
            let after = final_state.get(&register).copied();
            (before != after).then_some((register, SymbolicRegisterDelta { before, after }))
        })
        .collect();
    SymbolicStateDelta::Complete { registers }
}

fn statement_memory_request(statement: &SymbolicStatement) -> Option<&MemoryAccessRequest> {
    match statement {
        SymbolicStatement::Load { request, .. }
        | SymbolicStatement::LoadCond { request, .. }
        | SymbolicStatement::Store { request, .. }
        | SymbolicStatement::StoreCond { request, .. }
        | SymbolicStatement::ProbeWrite { request, .. } => Some(request),
        SymbolicStatement::AtomicRmw { event, .. }
        | SymbolicStatement::AtomicCmpxchg { event, .. }
        | SymbolicStatement::LoadExclusive { event, .. }
        | SymbolicStatement::StoreExclusive { event, .. } => Some(event.request()),
        SymbolicStatement::FragmentBoundary { .. }
        | SymbolicStatement::Intrinsic { .. }
        | SymbolicStatement::Fence { .. }
        | SymbolicStatement::Fault { .. }
        | SymbolicStatement::TrapIf { .. }
        | SymbolicStatement::Require { .. }
        | SymbolicStatement::Commit => None,
    }
}

fn statement_records_event(statement: &SymbolicStatement) -> bool {
    matches!(
        statement,
        SymbolicStatement::Load { .. }
            | SymbolicStatement::LoadCond { .. }
            | SymbolicStatement::Store { .. }
            | SymbolicStatement::StoreCond { .. }
            | SymbolicStatement::ProbeWrite { .. }
            | SymbolicStatement::AtomicRmw { .. }
            | SymbolicStatement::AtomicCmpxchg { .. }
            | SymbolicStatement::LoadExclusive { .. }
            | SymbolicStatement::StoreExclusive { .. }
            | SymbolicStatement::Fence { .. }
    )
}

fn ordinary_memory_event(
    operation: SymbolicMemoryOperation<ExprId>,
    address: Option<ExprId>,
    value: Option<ExprId>,
    condition: Option<ExprId>,
    result: Option<ExprId>,
    outcome: SymbolicEventOutcome,
) -> SymbolicExecutionEvent<ExprId> {
    SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
        operation,
        address,
        value,
        expected: None,
        desired: None,
        condition,
        result,
        status: None,
        outcome,
        visibility: EventVisibility::AttemptedOnly,
    })
}

#[allow(clippy::too_many_arguments)]
fn advanced_memory_event(
    operation: SymbolicMemoryOperation<ExprId>,
    address: ExprId,
    value: Option<ExprId>,
    expected: Option<ExprId>,
    desired: Option<ExprId>,
    result: Option<ExprId>,
    status: Option<ExprId>,
    outcome: SymbolicEventOutcome,
) -> SymbolicExecutionEvent<ExprId> {
    let condition = match &operation {
        SymbolicMemoryOperation::AtomicRmw { event, .. }
        | SymbolicMemoryOperation::AtomicCmpxchg { event }
        | SymbolicMemoryOperation::LoadExclusive { event }
        | SymbolicMemoryOperation::StoreExclusive { event } => event.inputs().predicate,
        SymbolicMemoryOperation::Load { .. }
        | SymbolicMemoryOperation::Store { .. }
        | SymbolicMemoryOperation::WriteProbe { .. } => None,
    };
    let visibility = if matches!(outcome, SymbolicEventOutcome::Applied) {
        EventVisibility::Visible
    } else {
        EventVisibility::AttemptedOnly
    };
    SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
        operation,
        address: Some(address),
        value,
        expected,
        desired,
        condition,
        result,
        status,
        outcome,
        visibility,
    })
}

/// The outcome of an access whose guard is known to be `known` on the path (`None` when the
/// guard is absent or undecided).
fn applied_memory_outcome(
    request: &MemoryAccessRequest,
    known: Option<bool>,
) -> SymbolicEventOutcome {
    let fully_suppressed = matches!(
        &request.guard,
        GuardPolicy::Conditional {
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            ..
        }
    ) && known == Some(false);
    if fully_suppressed {
        SymbolicEventOutcome::Suppressed
    } else {
        SymbolicEventOutcome::Applied
    }
}

enum StatementAction {
    Continue,
    Exit(Box<PathExit>, BTreeMap<ParentReg, ExprId>),
    Pruned,
    Transferred,
}

impl StatementAction {
    fn exit(exit: impl Into<PathExit>, registers: BTreeMap<ParentReg, ExprId>) -> Self {
        Self::Exit(Box::new(exit.into()), registers)
    }
}

fn expression_exit(error: ExprError) -> PathExit {
    match error {
        ExprError::NodeBudgetExceeded { .. } => {
            PathExit::BudgetExceeded(BudgetKind::ExpressionNodes)
        }
        ExprError::SubstitutionBudgetExceeded { .. } => {
            PathExit::BudgetExceeded(BudgetKind::SubstitutionWork)
        }
        ExprError::FeasibilityRecursionBudgetExceeded { .. } => {
            PathExit::BudgetExceeded(BudgetKind::FeasibilityRecursion)
        }
        ExprError::PathConstraintBudgetExceeded { .. } => {
            PathExit::BudgetExceeded(BudgetKind::PathConstraints)
        }
        ExprError::ExceptionalOutcomeBudgetExceeded { .. } => {
            PathExit::BudgetExceeded(BudgetKind::ExceptionalOutcomes)
        }
        error => PathExit::Error(error),
    }
}

fn policy_exit(error: PolicyError) -> PathExit {
    match error {
        PolicyError::Expression(error) => expression_exit(error),
        error => PathExit::PolicyError(error),
    }
}

fn policy_error(error: PolicyError) -> StatementAction {
    StatementAction::exit(policy_exit(error), BTreeMap::new())
}

fn validate_policy_results(
    arena: &ExprArena,
    domain: PolicyDomain,
    expected: &[u16],
    actual: &[ExprId],
) -> Result<(), PolicyError> {
    if expected.len() != actual.len() {
        return Err(PolicyError::ResultArity {
            domain,
            expected: expected.len(),
            actual: actual.len(),
        });
    }
    for (index, (&expected, &value)) in expected.iter().zip(actual).enumerate() {
        let actual = arena.bits(value)?;
        if actual != expected {
            return Err(PolicyError::ResultWidth {
                domain,
                index,
                expected,
                actual,
            });
        }
    }
    Ok(())
}

fn validate_call_outputs(
    arena: &ExprArena,
    summary: &crate::ir::CallSummary,
    outputs: &BTreeMap<ParentReg, ExprId>,
) -> Result<(), PolicyError> {
    for &register in outputs.keys() {
        if !summary.outputs.contains(&register) {
            return Err(PolicyError::UnexpectedCallOutput { register });
        }
    }
    for (index, &register) in summary.outputs.iter().enumerate() {
        let Some(&value) = outputs.get(&register) else {
            return Err(PolicyError::MissingCallOutput { register });
        };
        let actual = arena.bits(value)?;
        if actual != register.bits {
            return Err(PolicyError::ResultWidth {
                domain: PolicyDomain::Call,
                index,
                expected: register.bits,
                actual,
            });
        }
    }
    Ok(())
}

enum TerminatorAction<M, I, C, E> {
    Continue(PathState<M, I, C, E>),
    Fork(Vec<PathState<M, I, C, E>>),
    Exit(
        PathState<M, I, C, E>,
        Box<PathExit>,
        BTreeMap<ParentReg, ExprId>,
    ),
    Pruned(usize),
}

impl<M, I, C, E> TerminatorAction<M, I, C, E> {
    fn exit(
        path: PathState<M, I, C, E>,
        exit: impl Into<PathExit>,
        registers: BTreeMap<ParentReg, ExprId>,
    ) -> Self {
        Self::Exit(path, Box::new(exit.into()), registers)
    }
}

fn validate_bindings(
    arena: &ExprArena,
    bindings: &HashMap<ExprId, ExprId>,
) -> Result<(), ExprError> {
    let mut ordered = bindings.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>();
    ordered.sort_unstable_by_key(|(placeholder, _)| *placeholder);
    for (placeholder, value) in ordered {
        let expected = arena.bits(placeholder)?;
        let actual = arena.bits(value)?;
        if expected != actual {
            return Err(ExprError::WidthMismatch {
                context: "initial symbolic binding",
                expected,
                actual,
            });
        }
    }
    Ok(())
}

fn register_fresh_placeholders(block: &SymbolicBlock, visit: &mut VisitSubstitution) {
    for fresh in &block.fresh_values {
        visit.register_fresh(fresh.value, Some(fresh.bits), "visit-scoped symbolic value");
    }
    for statement in &block.statements {
        match statement {
            SymbolicStatement::Load {
                result: dst,
                request,
                ..
            }
            | SymbolicStatement::LoadCond {
                result: dst,
                request,
                ..
            } => {
                visit.register_fresh(
                    *dst,
                    Some(request.data_width_bits),
                    "symbolic statement result",
                );
            }
            SymbolicStatement::Intrinsic { results, .. } => {
                for &output in results {
                    visit.register_fresh(output, None, "symbolic intrinsic result");
                }
            }
            SymbolicStatement::AtomicRmw { result, event, .. }
            | SymbolicStatement::LoadExclusive { result, event, .. } => {
                visit.register_fresh(
                    *result,
                    Some(event.request().data_width_bits),
                    "symbolic effect result",
                );
            }
            SymbolicStatement::AtomicCmpxchg { old, ok, event, .. } => {
                visit.register_fresh(
                    *old,
                    Some(event.request().data_width_bits),
                    "symbolic effect result",
                );
                visit.register_fresh(*ok, Some(1), "symbolic effect status");
            }
            SymbolicStatement::StoreExclusive { result, .. } => {
                visit.register_fresh(*result, Some(1), "symbolic effect status");
            }
            _ => {}
        }
    }
}

impl VisitSubstitution {
    fn bind_results(&mut self, placeholders: &[ExprId], values: &[ExprId]) {
        for (&placeholder, &value) in placeholders.iter().zip(values) {
            self.pending_fresh.remove(&placeholder);
            self.replacements.insert(placeholder, value);
        }
    }

    fn register_fresh(
        &mut self,
        placeholder: ExprId,
        expected_bits: Option<u16>,
        context: &'static str,
    ) {
        // Executor-owned per-visit identity deliberately wins over an explicit
        // binding for the same template expression.
        self.replacements.remove(&placeholder);
        self.pending_fresh.insert(
            placeholder,
            PendingFresh {
                expected_bits,
                context,
            },
        );
    }

    fn materialize_fresh(
        &mut self,
        arena: &mut ExprArena,
        placeholder: ExprId,
    ) -> Result<bool, ExprError> {
        let Some(pending) = self.pending_fresh.get(&placeholder).copied() else {
            return Ok(false);
        };
        let actual = arena.bits(placeholder)?;
        let expected = pending.expected_bits.unwrap_or(actual);
        if actual != expected {
            return Err(ExprError::WidthMismatch {
                context: pending.context,
                expected,
                actual,
            });
        }
        let fresh = arena.fresh_symbol(expected)?;
        self.pending_fresh.remove(&placeholder);
        self.replacements.insert(placeholder, fresh);
        Ok(true)
    }

    fn materialize_choice(
        &mut self,
        arena: &mut ExprArena,
        placeholder: ExprId,
        execution: &mut ExecutionChoices,
    ) -> Result<bool, ExprError> {
        let Some(spec) = arena.choice_spec(placeholder)? else {
            return Ok(false);
        };
        let value = match spec.request.scope {
            ChoiceScope::FreshPerObservation | ChoiceScope::ProducedValue => {
                arena.choice(spec.request)?
            }
            ChoiceScope::InstructionExecution => {
                let key = correlation_key(spec)?;
                let Some(origin) = arena.instruction_choice_origin(placeholder)? else {
                    return Err(ExprError::UnboundChoiceScope {
                        scope: spec.request.scope,
                        key: Some(key),
                    });
                };
                let Some(epoch) = self.instruction_epochs.get(&origin.instance).copied() else {
                    return Err(ExprError::UnboundChoiceScope {
                        scope: spec.request.scope,
                        key: Some(key),
                    });
                };
                let identity = (origin.group, epoch, key);
                if let Some(existing) = execution.instruction.get(&identity).copied() {
                    ensure_compatible_choice(existing.request, spec.request, key)?;
                    existing.value
                } else {
                    let value = arena.choice(spec.request)?;
                    execution.instruction.insert(
                        identity,
                        CorrelatedChoice {
                            request: spec.request,
                            value,
                        },
                    );
                    value
                }
            }
            ChoiceScope::ExecutionSession => {
                let key = correlation_key(spec)?;
                correlate_dynamic_choice(arena, &mut execution.session, key, spec.request)?
            }
            ChoiceScope::MachineProfile | ChoiceScope::ExternallySupplied => {
                let key = correlation_key(spec)?;
                let Some(existing) = execution.supplied.get(&(spec.request.scope, key)).copied()
                else {
                    return Err(ExprError::UnboundChoiceScope {
                        scope: spec.request.scope,
                        key: Some(key),
                    });
                };
                ensure_compatible_choice(existing.request, spec.request, key)?;
                existing.value
            }
            _ => {
                return Err(ExprError::UnboundChoiceScope {
                    scope: spec.request.scope,
                    key: spec.request.correlation,
                });
            }
        };
        self.replacements.insert(placeholder, value);
        Ok(true)
    }
}

fn instantiate(
    arena: &mut ExprArena,
    root: ExprId,
    visit: &mut VisitSubstitution,
    execution: &mut ExecutionChoices,
    max_work_items_per_phase: usize,
) -> Result<ExprId, ExprError> {
    // Discover visit-scoped placeholders and architectural-choice templates
    // without descending through an already substituted parameter. Replacements
    // are simultaneous and opaque, which also keeps a produced value stable
    // after it is carried through an edge parameter.
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    let mut work_items = 0;
    while let Some(expression) = stack.pop() {
        if work_items >= max_work_items_per_phase {
            return Err(ExprError::SubstitutionBudgetExceeded {
                limit: max_work_items_per_phase,
            });
        }
        work_items += 1;
        if visit.materialize_fresh(arena, expression)? {
            continue;
        }
        if visit.replacements.contains_key(&expression) || !seen.insert(expression) {
            continue;
        }
        if visit.materialize_choice(arena, expression, execution)? {
            continue;
        }
        stack.extend(arena.node(expression)?.inputs());
    }
    arena.substitute_with_budget(root, &visit.replacements, max_work_items_per_phase)
}

fn correlation_key(spec: ChoiceSpec) -> Result<ChoiceKey, ExprError> {
    spec.request.correlation.ok_or(ExprError::InvalidChoice {
        error: ChoiceValidationError::MissingCorrelationKey,
    })
}

fn ensure_compatible_choice(
    existing: ChoiceRequest,
    requested: ChoiceRequest,
    key: ChoiceKey,
) -> Result<(), ExprError> {
    if existing == requested {
        Ok(())
    } else {
        Err(ExprError::IncompatibleChoiceCorrelation {
            scope: requested.scope,
            key,
            existing: Box::new(existing),
            requested: Box::new(requested),
        })
    }
}

fn correlate_dynamic_choice(
    arena: &mut ExprArena,
    choices: &mut HashMap<ChoiceKey, CorrelatedChoice>,
    key: ChoiceKey,
    request: ChoiceRequest,
) -> Result<ExprId, ExprError> {
    if let Some(existing) = choices.get(&key).copied() {
        ensure_compatible_choice(existing.request, request, key)?;
        return Ok(existing.value);
    }
    let value = arena.choice(request)?;
    choices.insert(key, CorrelatedChoice { request, value });
    Ok(value)
}

fn insert_supplied_choice(
    choices: &mut HashMap<(ChoiceScope, ChoiceKey), CorrelatedChoice>,
    scope: ChoiceScope,
    key: ChoiceKey,
    requested: CorrelatedChoice,
) -> Result<(), ExprError> {
    if let Some(existing) = choices.get(&(scope, key)).copied() {
        ensure_compatible_choice(existing.request, requested.request, key)?;
        if existing.value != requested.value {
            return Err(ExprError::ConflictingChoiceBindings {
                scope,
                key,
                existing: existing.value,
                requested: requested.value,
            });
        }
        return Ok(());
    }
    choices.insert((scope, key), requested);
    Ok(())
}

fn constant_truth(arena: &ExprArena, condition: ExprId) -> Result<Option<bool>, ExprError> {
    let bits = arena.bits(condition)?;
    if bits != 1 {
        return Err(ExprError::WidthMismatch {
            context: "path condition",
            expected: 1,
            actual: bits,
        });
    }
    Ok(arena.constant_u64(condition)?.map(|value| value != 0))
}

fn negate(arena: &mut ExprArena, condition: ExprId) -> Result<ExprId, ExprError> {
    let bits = arena.bits(condition)?;
    if bits != 1 {
        return Err(ExprError::WidthMismatch {
            context: "path condition",
            expected: 1,
            actual: bits,
        });
    }
    if let ExprKind::Unary {
        op: UnOp::Not,
        value,
    } = arena.kind(condition)?
    {
        Ok(*value)
    } else {
        arena.unop(UnOp::Not, condition, 1)
    }
}

fn literal(arena: &ExprArena, condition: ExprId) -> Result<(ExprId, bool), ExprError> {
    constant_truth(arena, condition)?;
    Ok(match arena.kind(condition)? {
        ExprKind::Unary {
            op: UnOp::Not,
            value,
        } => (*value, false),
        _ => (condition, true),
    })
}

/// `id` simplified as `simplification` says (unchanged when it is off, or when simplification
/// fails: it never changes what an expression means, so keeping the original is always right).
fn simplified(arena: &mut ExprArena, simplification: &SimplificationBudgets, id: ExprId) -> ExprId {
    if !simplification.enabled {
        return id;
    }
    if let Ok(Some(settled)) = arena.settled(id) {
        return settled;
    }
    arena
        .simplify_many(&[id], simplification.max_work_per_expression)
        .map_or(id, |out| out[0])
}

/// `id` as a finished path reports it: simplified, then searched by equality saturation, which
/// is for output boundaries only (unchanged when either is off or fails, as in [`simplified`]).
fn reported(arena: &mut ExprArena, simplification: &SimplificationBudgets, id: ExprId) -> ExprId {
    let id = simplified(arena, simplification, id);
    let max_work = simplification.max_saturation_work_per_expression;
    if !simplification.enabled || max_work == 0 {
        return id;
    }
    if let Ok(Some(settled)) = arena.saturation_settled(id, max_work) {
        return settled;
    }
    arena
        .saturate_many(&[id], max_work)
        .map_or(id, |out| out[0])
}

fn add_constraint(
    arena: &mut ExprArena,
    constraints: &mut Vec<ExprId>,
    feasibility: &mut FeasibilityState,
    condition: ExprId,
    max_constraints: usize,
    simplification: &SimplificationBudgets,
) -> Result<bool, ExprError> {
    let condition = simplified(arena, simplification, condition);
    match constant_truth(arena, condition)? {
        Some(false) => return Ok(false),
        Some(true) => return Ok(true),
        None => {}
    }
    let candidate = literal(arena, condition)?;
    for &existing in constraints.iter() {
        let existing = literal(arena, existing)?;
        if candidate.0 == existing.0 {
            return Ok(candidate.1 == existing.1);
        }
    }
    // A condition the constraints already decide adds nothing (or ends the path).
    if let Some(truth) = feasibility.truth(arena, condition)? {
        return Ok(truth);
    }
    if constraints.len() >= max_constraints {
        return Err(ExprError::PathConstraintBudgetExceeded {
            limit: max_constraints,
        });
    }
    if !feasibility.assume(arena, condition)? {
        return Ok(false);
    }
    constraints.push(condition);
    Ok(true)
}

fn state_from_registers(registers: &BTreeMap<ParentReg, ExprId>) -> RegisterState<ExprId> {
    RegisterState {
        values: registers
            .iter()
            .map(|(&reg, &value)| RegisterValue { reg, value })
            .collect(),
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use crate::ir::{
        BasicBlock, BlockId, BlockValue, CallMemoryEffect, CallSite, CallSummary,
        CallSummaryProvider, EventSite, ExceptionPriority, ExceptionalEdge, Function, Node,
        RtlEmitter, Terminator,
    };
    use architectura_core::{
        AlignmentUnit, AtomicAccess, AtomicDomain, AtomicGroupId, AtomicGroupMembership,
        AtomicInterleaving, AtomicOp, AtomicScope, AtomicUnit, Atomicity, BinOp, ChoiceDomain,
        ChoiceKey, ChoiceKind, ChoiceScope, ChoiceTemplate, CmpOp, CompareExchangeFailureOrdering,
        ControlEffect, EvaluationStrictness, FalseGuardEffect, FalseLoadValue, FalseStatusValue,
        FaultClass, FaultKind, FaultTrigger, GuardEvaluation, GuardPolicy, IrEmitter,
        MayFaultPolicy, MemoryAccessClass, MemoryAlignment, MemoryEndian, MemoryEventDescriptor,
        MemoryEventInputs, MemoryEventKind, MemoryOrdering, MemoryVolatility,
        OpaqueIntrinsicSpecRef, ReservationAction, ReservationId, ResourceLimits,
        SemanticPathElement, SemanticProgramIdentity, SemanticProgramRevision, SemanticSite,
        TransferMask, TransferMaskUnit,
    };

    use super::*;
    use crate::symex::program::{
        build_symbolic_program, build_symbolic_program_with_calls, FreshReason, FreshValue,
    };
    use crate::symex::{call_has_no_memory_effect, ExactByteMemory, ExprView};

    fn return_block(id: u32) -> BasicBlock {
        let mut block = BasicBlock::new(BlockId(id), 0x1000 + u64::from(id) * 0x10);
        block.terminator = Terminator::Return { target: None };
        block
    }

    fn complete(blocks: impl IntoIterator<Item = BasicBlock>) -> Function {
        let mut function = Function::new(BlockId(0));
        for block in blocks {
            assert!(function.insert_block(block).is_none());
        }
        function.mark_complete().unwrap();
        function
    }

    fn keyed_choice(scope: ChoiceScope, key: u64, bits: u16) -> architectura_core::ChoiceRequest {
        ChoiceTemplate::new(
            ChoiceKind::Unspecified,
            scope,
            Some(ChoiceKey(key)),
            ChoiceDomain::Any,
        )
        .resolve(bits)
    }

    static EMPTY_REPEAT_OPS: [architectura_core::MicroOp; 0] = [];
    static EMPTY_REPEAT_PROGRAM: architectura_core::SemProgram =
        architectura_core::SemProgram::new(0, &EMPTY_REPEAT_OPS);
    static REPEAT_ENTRY: architectura_core::SemEntry = architectura_core::SemEntry::sem(
        "SYMEX_REPEAT_TEST",
        architectura_core::Pattern::Nop,
        architectura_core::OpKind::None,
        architectura_core::FlagBehavior::None,
    );

    fn repeat_parent_site() -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "symex.repeat.fixture",
                SemanticProgramRevision::DEFAULT,
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            [SemanticPathElement::Op(0)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn repeat_child_site(
        parent: &SemanticSite,
        role: InstructionExecutionRole,
        terminal: bool,
    ) -> SemanticSite {
        let relation = match role {
            InstructionExecutionRole::RepeatBody => SemanticPathElement::RepBody,
            InstructionExecutionRole::RepeatLatch => SemanticPathElement::RepLatch,
            InstructionExecutionRole::Root => panic!("a repeat root is not a child"),
        };
        let mut path = parent.path().to_vec();
        path.extend([
            relation,
            if terminal && role == InstructionExecutionRole::RepeatBody {
                SemanticPathElement::ImplicitTerminal
            } else {
                SemanticPathElement::Op(0)
            },
        ]);
        SemanticSite::try_new(
            parent.program().clone(),
            path,
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn rich_memory_request(guard: GuardPolicy) -> MemoryAccessRequest {
        let mut request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Vendor(0x55),
            48,
            128,
            8,
            MemoryEndian::Unknown,
        );
        request.transfer_mask = TransferMask::Unknown {
            unit: TransferMaskUnit::Byte,
        };
        request.alignment = MemoryAlignment::Required {
            boundary: 16,
            unit: AlignmentUnit::AddressableUnit,
        };
        request.guard = guard;
        request.class = MemoryAccessClass::Vendor(0x66);
        request.volatility = MemoryVolatility::Unknown;
        request.may_fault = MayFaultPolicy::Unknown;
        request.ordering = MemoryOrdering::Unknown;
        request.atomicity = Atomicity::Atomic(AtomicAccess {
            unit: AtomicUnit::AddressableUnits(16),
            scope: AtomicScope::Custom(0x88),
            domain: AtomicDomain::Custom(0x99),
            group: Some(AtomicGroupMembership {
                group: AtomicGroupId(0x1234),
                member_index: 1,
                member_count: 3,
            }),
            interleaving: AtomicInterleaving::MembersMayInterleave,
        });
        request.reservation = ReservationAction::Unknown {
            reservation: Some(ReservationId(0x77)),
        };
        request.validate().unwrap();
        request
    }

    fn guarded_load_request() -> MemoryAccessRequest {
        rich_memory_request(GuardPolicy::Conditional {
            evaluation: GuardEvaluation {
                address: EvaluationStrictness::EvaluatedWhenFalse,
                data: EvaluationStrictness::Unknown,
            },
            false_effect: FalseGuardEffect::Unknown,
            false_load: FalseLoadValue::Preserve,
        })
    }

    fn guarded_store_request() -> MemoryAccessRequest {
        rich_memory_request(GuardPolicy::Conditional {
            evaluation: GuardEvaluation {
                address: EvaluationStrictness::EvaluatedWhenFalse,
                data: EvaluationStrictness::Unknown,
            },
            false_effect: FalseGuardEffect::Unknown,
            false_load: FalseLoadValue::NotApplicable,
        })
    }

    fn exact_memory_request(endian: MemoryEndian) -> MemoryAccessRequest {
        let mut request =
            MemoryAccessRequest::new(architectura_core::AddrSpace::Data, 64, 32, 8, endian);
        request.may_fault = MayFaultPolicy::Never;
        request
    }

    #[derive(Clone, Copy)]
    struct EchoIntrinsic;

    impl<M: MemoryPolicy> IntrinsicPolicy<M> for EchoIntrinsic {
        type State = ();

        fn initial_state(&self) -> Self::State {}

        fn invoke(
            &self,
            _memory: &M,
            _arena: &mut ExprArena,
            _memory_state: &mut M::State,
            _state: &mut Self::State,
            call: IntrinsicCall<'_>,
        ) -> Result<IntrinsicDecision, PolicyError> {
            Ok(IntrinsicDecision::Results(vec![call.arguments[0]]))
        }
    }

    #[derive(Clone, Copy)]
    struct WrongWidthIntrinsic;

    impl<M: MemoryPolicy> IntrinsicPolicy<M> for WrongWidthIntrinsic {
        type State = ();

        fn initial_state(&self) -> Self::State {}

        fn invoke(
            &self,
            _memory: &M,
            arena: &mut ExprArena,
            _memory_state: &mut M::State,
            _state: &mut Self::State,
            _call: IntrinsicCall<'_>,
        ) -> Result<IntrinsicDecision, PolicyError> {
            Ok(IntrinsicDecision::Results(vec![arena.imm(0, 8)?]))
        }
    }

    struct FixedCallSummary(CallSummary);

    impl CallSummaryProvider for FixedCallSummary {
        fn summarize(&self, _site: CallSite<'_>) -> Option<CallSummary> {
            Some(self.0.clone())
        }
    }

    #[derive(Clone, Copy)]
    struct ConstantCall;

    impl<M: MemoryPolicy> CallPolicy<M> for ConstantCall {
        type State = ();

        fn initial_state(&self) -> Self::State {}

        fn call(
            &self,
            _memory: &M,
            arena: &mut ExprArena,
            _memory_state: &mut M::State,
            _state: &mut Self::State,
            call: SummaryCall<'_>,
        ) -> Result<CallDecision, PolicyError> {
            assert!(call_has_no_memory_effect(call.summary));
            let outputs = call
                .summary
                .outputs
                .iter()
                .map(|&register| Ok((register, arena.imm(0x00de_c0de, register.bits)?)))
                .collect::<Result<_, PolicyError>>()?;
            Ok(CallDecision::Return { outputs })
        }
    }

    fn exact_atomic_event<V>(kind: MemoryEventKind) -> MemoryEventContract<V> {
        let mut request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            32,
            8,
            MemoryEndian::Little,
        );
        request.may_fault = MayFaultPolicy::MayFault;
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        match kind {
            MemoryEventKind::ReadModifyWrite | MemoryEventKind::CompareExchange => {
                request.ordering = MemoryOrdering::SequentiallyConsistent;
            }
            MemoryEventKind::LoadExclusive => {
                request.ordering = MemoryOrdering::Acquire;
                request.reservation = ReservationAction::Establish(ReservationId(1));
            }
            MemoryEventKind::StoreExclusive => {
                request.ordering = MemoryOrdering::Release;
                request.reservation = ReservationAction::TestAndClear(ReservationId(1));
            }
            _ => panic!("test helper requires an atomic event kind"),
        }
        let descriptor = MemoryEventDescriptor::new(kind)
            .with_false_status(FalseStatusValue::NotApplicable)
            .with_compare_exchange_failure_ordering(
                if matches!(kind, MemoryEventKind::CompareExchange) {
                    CompareExchangeFailureOrdering::SameAsEvent
                } else {
                    CompareExchangeFailureOrdering::NotApplicable
                },
            );
        MemoryEventContract::new(request, descriptor, MemoryEventInputs::none()).unwrap()
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct ExactEffectState {
        step: u8,
        reservation: bool,
    }

    #[derive(Clone, Copy)]
    struct ExactEffects;

    impl EffectPolicy<UnsupportedMemoryPolicy> for ExactEffects {
        type State = ExactEffectState;

        fn initial_state(&self) -> Self::State {
            ExactEffectState::default()
        }

        fn begin_transaction(
            &self,
            _memory: &UnsupportedMemoryPolicy,
            _arena: &mut ExprArena,
            _memory_state: &mut (),
            state: &mut Self::State,
            effect: TransactionEffect,
        ) -> Result<EffectDecision, PolicyError> {
            assert_eq!(effect.model, TransactionModel::Progressive);
            assert_eq!(effect.progress, ProgressModel::CanonicalPrefix);
            assert_eq!(state.step, 0);
            state.step = 1;
            Ok(EffectDecision::Applied)
        }

        fn atomic_rmw(
            &self,
            _memory: &UnsupportedMemoryPolicy,
            arena: &mut ExprArena,
            _memory_state: &mut (),
            state: &mut Self::State,
            effect: AtomicRmwEffect<'_>,
        ) -> Result<EffectValueDecision, PolicyError> {
            assert_eq!(state.step, 1);
            assert_eq!(effect.op, AtomicOp::Add);
            assert_eq!(
                effect.event.descriptor().kind,
                MemoryEventKind::ReadModifyWrite
            );
            assert_eq!(arena.constant_u64(effect.address)?, Some(0x4000));
            assert_eq!(arena.constant_u64(effect.value)?, Some(7));
            state.step = 2;
            Ok(EffectValueDecision::Value(arena.imm(0x11, 32)?))
        }

        fn atomic_cmpxchg(
            &self,
            _memory: &UnsupportedMemoryPolicy,
            arena: &mut ExprArena,
            _memory_state: &mut (),
            state: &mut Self::State,
            effect: AtomicCmpxchgEffect<'_>,
        ) -> Result<EffectPairDecision, PolicyError> {
            assert_eq!(state.step, 2);
            assert_eq!(
                effect.event.descriptor().kind,
                MemoryEventKind::CompareExchange
            );
            assert_eq!(arena.constant_u64(effect.expected)?, Some(7));
            assert_eq!(arena.constant_u64(effect.desired)?, Some(9));
            state.step = 3;
            Ok(EffectPairDecision::Values {
                first: arena.imm(0x22, 32)?,
                second: arena.one(1)?,
            })
        }

        fn load_exclusive(
            &self,
            _memory: &UnsupportedMemoryPolicy,
            arena: &mut ExprArena,
            _memory_state: &mut (),
            state: &mut Self::State,
            effect: LoadExclusiveEffect<'_>,
        ) -> Result<EffectValueDecision, PolicyError> {
            assert_eq!(state.step, 3);
            assert!(!state.reservation);
            assert_eq!(
                effect.event.request().reservation,
                ReservationAction::Establish(ReservationId(1))
            );
            state.step = 4;
            state.reservation = true;
            Ok(EffectValueDecision::Value(arena.imm(0x33, 32)?))
        }

        fn store_exclusive(
            &self,
            _memory: &UnsupportedMemoryPolicy,
            arena: &mut ExprArena,
            _memory_state: &mut (),
            state: &mut Self::State,
            effect: StoreExclusiveEffect<'_>,
        ) -> Result<EffectValueDecision, PolicyError> {
            assert_eq!(state.step, 4);
            assert!(state.reservation);
            assert_eq!(
                effect.event.request().reservation,
                ReservationAction::TestAndClear(ReservationId(1))
            );
            assert_eq!(arena.constant_u64(effect.value)?, Some(9));
            state.step = 5;
            state.reservation = false;
            Ok(EffectValueDecision::Value(arena.one(1)?))
        }

        fn fence(
            &self,
            _memory: &UnsupportedMemoryPolicy,
            _arena: &mut ExprArena,
            _memory_state: &mut (),
            state: &mut Self::State,
            effect: FenceEffect,
        ) -> Result<EffectDecision, PolicyError> {
            assert_eq!(state.step, 5);
            assert_eq!(effect.request, FenceRequest::unknown());
            state.step = 6;
            Ok(EffectDecision::Applied)
        }

        fn checkpoint(
            &self,
            _memory: &UnsupportedMemoryPolicy,
            _arena: &mut ExprArena,
            _memory_state: &mut (),
            state: &mut Self::State,
        ) -> Result<EffectDecision, PolicyError> {
            assert_eq!(state.step, 6);
            assert!(!state.reservation);
            state.step = 7;
            Ok(EffectDecision::Applied)
        }
    }

    #[derive(Clone, Copy)]
    struct PassEffects;

    impl<M: MemoryPolicy> EffectPolicy<M> for PassEffects {
        type State = ();

        fn initial_state(&self) -> Self::State {}

        fn begin_transaction(
            &self,
            _memory: &M,
            _arena: &mut ExprArena,
            _memory_state: &mut M::State,
            _state: &mut Self::State,
            _effect: TransactionEffect,
        ) -> Result<EffectDecision, PolicyError> {
            Ok(EffectDecision::Applied)
        }

        fn checkpoint(
            &self,
            _memory: &M,
            _arena: &mut ExprArena,
            _memory_state: &mut M::State,
            _state: &mut Self::State,
        ) -> Result<EffectDecision, PolicyError> {
            Ok(EffectDecision::Applied)
        }

        fn fault(
            &self,
            _memory: &M,
            _arena: &mut ExprArena,
            _memory_state: &mut M::State,
            _state: &mut Self::State,
            _effect: FaultEffect,
        ) -> Result<EffectDecision, PolicyError> {
            Ok(EffectDecision::Applied)
        }

        fn exceptional_transition(
            &self,
            _memory: &M,
            _arena: &mut ExprArena,
            _memory_state: &mut M::State,
            _state: &mut Self::State,
            _transition: ExceptionalTransition<'_>,
        ) -> Result<EffectDecision, PolicyError> {
            Ok(EffectDecision::Applied)
        }
    }

    static ROUTE_FAULT: FaultKind =
        FaultKind::new("test.route", FaultTrigger::Page, FaultClass::Fault);

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct RouteMemoryState {
        writes: u8,
    }

    #[derive(Clone, Copy)]
    struct FaultingRouteMemory;

    impl MemoryPolicy for FaultingRouteMemory {
        type State = RouteMemoryState;

        fn initial_state(&self) -> Self::State {
            RouteMemoryState::default()
        }

        fn load(
            &self,
            _arena: &mut ExprArena,
            state: &mut Self::State,
            _access: MemoryLoad<'_>,
        ) -> Result<MemoryLoadDecision, PolicyError> {
            // This mutation must never commit: the access faults.
            state.writes = state.writes.saturating_add(100);
            Ok(MemoryLoadDecision::Fault {
                kind: Some(ROUTE_FAULT),
            })
        }

        fn store(
            &self,
            _arena: &mut ExprArena,
            state: &mut Self::State,
            _access: MemoryStore<'_>,
        ) -> Result<MemoryStoreDecision, PolicyError> {
            state.writes = state.writes.saturating_add(1);
            Ok(MemoryStoreDecision::Applied)
        }
    }

    #[derive(Clone, Copy)]
    enum RouteVisibility {
        Progressive,
        RestartableCheckpoint,
        PermittedSubset,
    }

    #[derive(Clone, Copy)]
    struct RouteEffects {
        visibility: RouteVisibility,
    }

    impl EffectPolicy<FaultingRouteMemory> for RouteEffects {
        type State = u8;

        fn initial_state(&self) -> Self::State {
            0
        }

        fn begin_transaction(
            &self,
            _memory: &FaultingRouteMemory,
            _arena: &mut ExprArena,
            _memory_state: &mut RouteMemoryState,
            _state: &mut Self::State,
            effect: TransactionEffect,
        ) -> Result<EffectDecision, PolicyError> {
            assert!(matches!(
                effect.model,
                TransactionModel::Progressive | TransactionModel::PermittedMemorySubset
            ));
            Ok(EffectDecision::Applied)
        }

        fn fence(
            &self,
            _memory: &FaultingRouteMemory,
            _arena: &mut ExprArena,
            _memory_state: &mut RouteMemoryState,
            state: &mut Self::State,
            _effect: FenceEffect,
        ) -> Result<EffectDecision, PolicyError> {
            *state = state.saturating_add(1);
            Ok(EffectDecision::Applied)
        }

        fn checkpoint(
            &self,
            _memory: &FaultingRouteMemory,
            _arena: &mut ExprArena,
            _memory_state: &mut RouteMemoryState,
            state: &mut Self::State,
        ) -> Result<EffectDecision, PolicyError> {
            *state = state.saturating_add(1);
            Ok(EffectDecision::Applied)
        }

        fn exceptional_transition(
            &self,
            _memory: &FaultingRouteMemory,
            _arena: &mut ExprArena,
            memory_state: &mut RouteMemoryState,
            state: &mut Self::State,
            transition: ExceptionalTransition<'_>,
        ) -> Result<EffectDecision, PolicyError> {
            assert_eq!(transition.edge.kind, Some(ROUTE_FAULT));
            match self.visibility {
                RouteVisibility::Progressive => {
                    assert_eq!(memory_state.writes, 1);
                    assert_eq!(*state, 1);
                    assert!(transition.memory.checkpoint.is_none());
                    assert_eq!(transition.memory.progress, ProgressModel::CanonicalPrefix);
                    assert_eq!(transition.memory.known_visible.len(), 1);
                    assert!(transition.memory.optionally_visible.is_empty());
                    assert!(transition.memory.rolled_back.is_empty());
                }
                RouteVisibility::RestartableCheckpoint => {
                    assert_eq!(memory_state.writes, 1);
                    assert_eq!(*state, 1);
                    assert!(transition.memory.checkpoint.is_some());
                    assert!(transition.memory.known_visible.is_empty());
                    assert!(transition.memory.optionally_visible.is_empty());
                    assert_eq!(transition.memory.rolled_back.len(), 1);
                }
                RouteVisibility::PermittedSubset => {
                    assert_eq!(memory_state.writes, 0);
                    assert_eq!(*state, 0);
                    assert!(transition.memory.checkpoint.is_none());
                    assert!(transition.memory.known_visible.is_empty());
                    assert_eq!(transition.memory.optionally_visible.len(), 1);
                    assert!(transition.memory.rolled_back.is_empty());
                    // Select the sole architecture-permitted mutation for this
                    // concrete policy state.
                    memory_state.writes = 1;
                }
            }
            Ok(EffectDecision::Applied)
        }
    }

    fn routed_fault_program(
        transaction: TransactionModel,
        checkpoint: bool,
        competing_routes: bool,
    ) -> SymbolicProgram {
        let mut request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            32,
            8,
            MemoryEndian::Little,
        );
        request.may_fault = MayFaultPolicy::MayFault;
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x5000, 64);
        let value = emitter.imm(0x1234, 32);
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let first_register = emitter.imm(0x11, 32);
        emitter.store(address, value, request.clone());
        emitter.write_reg(eax, first_register);
        if checkpoint {
            emitter.commit_effects();
            emitter.store(address, value, request.clone());
            let second_register = emitter.imm(0x22, 32);
            emitter.write_reg(eax, second_register);
        }
        emitter.fence(FenceRequest::unknown());
        let _loaded = emitter.load(address, request);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.transaction = transaction;
        if matches!(transaction, TransactionModel::Progressive) {
            fragment.progress = ProgressModel::CanonicalPrefix;
        }
        let fault_event = fragment
            .nodes_with_ids()
            .find_map(|(event, node)| matches!(node, Node::Load { .. }).then_some(event))
            .expect("test fragment has a faulting load");

        let mut entry = return_block(0);
        entry.fragments.push(fragment);
        let site = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: fault_event,
        };
        entry.exceptional_edges.push(ExceptionalEdge::fault(
            site,
            BlockId(1),
            ROUTE_FAULT,
            ExceptionPriority(0),
        ));
        let mut blocks = vec![entry, return_block(1)];
        if competing_routes {
            blocks[0].exceptional_edges.push(ExceptionalEdge::fault(
                site,
                BlockId(2),
                ROUTE_FAULT,
                ExceptionPriority(0),
            ));
            blocks[0].exceptional_edges.push(ExceptionalEdge::fault(
                site,
                BlockId(3),
                ROUTE_FAULT,
                ExceptionPriority(9),
            ));
            blocks.push(return_block(2));
            blocks.push(return_block(3));
        }
        build_symbolic_program(&complete(blocks), &crate::x86::X86_MANIFEST).unwrap()
    }

    #[derive(Clone, Copy)]
    enum RejectMode {
        Unsupported,
        Error,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct AuditMemoryState(u8);

    #[derive(Clone, Copy)]
    struct MutatingMemory {
        mode: RejectMode,
    }

    impl MemoryPolicy for MutatingMemory {
        type State = AuditMemoryState;

        fn initial_state(&self) -> Self::State {
            AuditMemoryState(7)
        }

        fn load(
            &self,
            _arena: &mut ExprArena,
            state: &mut Self::State,
            _access: MemoryLoad<'_>,
        ) -> Result<MemoryLoadDecision, PolicyError> {
            state.0 = state.0.saturating_add(10);
            match self.mode {
                RejectMode::Unsupported => Ok(MemoryLoadDecision::Unsupported),
                RejectMode::Error => Err(PolicyError::rejected(
                    PolicyDomain::Memory,
                    "test rejection after mutation",
                )),
            }
        }

        fn store(
            &self,
            _arena: &mut ExprArena,
            state: &mut Self::State,
            _access: MemoryStore<'_>,
        ) -> Result<MemoryStoreDecision, PolicyError> {
            state.0 = state.0.saturating_add(10);
            match self.mode {
                RejectMode::Unsupported => Ok(MemoryStoreDecision::Unsupported),
                RejectMode::Error => Err(PolicyError::rejected(
                    PolicyDomain::Memory,
                    "test rejection after mutation",
                )),
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct AuditEffectState(u8);

    #[derive(Clone, Copy)]
    struct MutatingEffects {
        mode: RejectMode,
    }

    impl EffectPolicy<MutatingMemory> for MutatingEffects {
        type State = AuditEffectState;

        fn initial_state(&self) -> Self::State {
            AuditEffectState(11)
        }

        fn fence(
            &self,
            _memory: &MutatingMemory,
            _arena: &mut ExprArena,
            memory_state: &mut AuditMemoryState,
            state: &mut Self::State,
            _effect: FenceEffect,
        ) -> Result<EffectDecision, PolicyError> {
            memory_state.0 = memory_state.0.saturating_add(20);
            state.0 = state.0.saturating_add(20);
            match self.mode {
                RejectMode::Unsupported => Ok(EffectDecision::Unsupported),
                RejectMode::Error => Err(PolicyError::rejected(
                    PolicyDomain::Effect,
                    "test rejection after mutation",
                )),
            }
        }
    }

    #[derive(Clone, Copy)]
    struct WrongWidthAtomicEffects;

    impl EffectPolicy<MutatingMemory> for WrongWidthAtomicEffects {
        type State = AuditEffectState;

        fn initial_state(&self) -> Self::State {
            AuditEffectState(11)
        }

        fn atomic_rmw(
            &self,
            _memory: &MutatingMemory,
            arena: &mut ExprArena,
            memory_state: &mut AuditMemoryState,
            state: &mut Self::State,
            _effect: AtomicRmwEffect<'_>,
        ) -> Result<EffectValueDecision, PolicyError> {
            memory_state.0 = memory_state.0.saturating_add(20);
            state.0 = state.0.saturating_add(20);
            Ok(EffectValueDecision::Value(arena.zero(8)?))
        }
    }

    #[derive(Clone, Copy)]
    struct ApplyingFaultEffects;

    impl<M: MemoryPolicy> EffectPolicy<M> for ApplyingFaultEffects {
        type State = ();

        fn initial_state(&self) -> Self::State {}

        fn fault(
            &self,
            _memory: &M,
            _arena: &mut ExprArena,
            _memory_state: &mut M::State,
            _state: &mut Self::State,
            _effect: FaultEffect,
        ) -> Result<EffectDecision, PolicyError> {
            Ok(EffectDecision::Applied)
        }
    }

    fn symbolic_branch_program() -> SymbolicProgram {
        let mut emitter = RtlEmitter::new();
        let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let function = complete([entry, return_block(1), return_block(2)]);
        build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap()
    }

    #[test]
    fn capable_policy_executes_typed_atomics_reservations_fence_and_checkpoint() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x4000, 64);
        let seven = emitter.imm(7, 32);
        let nine = emitter.imm(9, 32);
        let _old_rmw = emitter.atomic_rmw(
            AtomicOp::Add,
            address,
            seven,
            exact_atomic_event(MemoryEventKind::ReadModifyWrite),
        );
        let (_old_cmpxchg, _exchanged) = emitter.atomic_cmpxchg(
            address,
            seven,
            nine,
            exact_atomic_event(MemoryEventKind::CompareExchange),
        );
        let loaded =
            emitter.load_exclusive(address, exact_atomic_event(MemoryEventKind::LoadExclusive));
        let _stored = emitter.store_exclusive(
            address,
            nine,
            exact_atomic_event(MemoryEventKind::StoreExclusive),
        );
        emitter.fence(FenceRequest::unknown());
        emitter.commit_effects();
        emitter.write_reg(eax, loaded);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.transaction = TransactionModel::Progressive;
        fragment.progress = ProgressModel::CanonicalPrefix;
        let mut block = return_block(0);
        block.fragments.push(fragment);
        let mut program =
            build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            UnsupportedMemoryPolicy,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            ExactEffects,
        );

        let report = execute_with_context(&mut program, &context, &HashMap::new());

        assert!(matches!(
            report.paths.as_slice(),
            [PathResult {
                exit: PathExit::Return { target: None },
                ..
            }]
        ));
        assert_eq!(
            program
                .arena()
                .constant_u64(report.paths[0].registers[&rax])
                .unwrap(),
            Some(0x33)
        );
        let events = &report.paths[0].events;
        assert_eq!(events.len(), 5);
        assert!(matches!(
            &events[0],
            SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                operation: SymbolicMemoryOperation::AtomicRmw {
                    op: AtomicOp::Add,
                    ..
                },
                result: Some(_),
                outcome: SymbolicEventOutcome::Applied,
                visibility: EventVisibility::Visible,
                ..
            })
        ));
        assert!(matches!(
            &events[1],
            SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                operation: SymbolicMemoryOperation::AtomicCmpxchg { .. },
                result: Some(_),
                status: Some(_),
                ..
            })
        ));
        assert!(matches!(
            &events[4],
            SymbolicExecutionEvent::Fence {
                outcome: SymbolicEventOutcome::Applied,
                visibility: EventVisibility::Visible,
                ..
            }
        ));
    }

    #[test]
    fn default_effect_policy_stops_before_mutating_the_symbolic_arena() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x4100, 64);
        let value = emitter.imm(1, 32);
        let _result = emitter.atomic_rmw(
            AtomicOp::Add,
            address,
            value,
            exact_atomic_event(MemoryEventKind::ReadModifyWrite),
        );
        let mut block = return_block(0);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        let mut program =
            build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();
        let nodes_before = program.arena().len();

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());

        assert!(matches!(
            report.paths.as_slice(),
            [PathResult {
                exit: PathExit::Unsupported(UnsupportedReason::AtomicRmw {
                    op: AtomicOp::Add,
                    ..
                }),
                ..
            }]
        ));
        assert_eq!(program.arena().len(), nodes_before);
        assert!(matches!(
            report.paths[0].events.as_slice(),
            [SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                operation: SymbolicMemoryOperation::AtomicRmw { .. },
                outcome: SymbolicEventOutcome::Unsupported,
                visibility: EventVisibility::AttemptedOnly,
                ..
            })]
        ));
    }

    #[test]
    fn equal_priority_exception_routes_fork_and_lower_priority_is_suppressed() {
        let mut program = routed_fault_program(TransactionModel::Progressive, false, true);
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            FaultingRouteMemory,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            RouteEffects {
                visibility: RouteVisibility::Progressive,
            },
        );

        let report = execute_with_context(&mut program, &context, &HashMap::new());

        assert_eq!(report.paths.len(), 2);
        assert_eq!(report.stats.forks, 1);
        assert!(report
            .paths
            .iter()
            .all(|path| matches!(path.exit, PathExit::Return { target: None })));
        assert!(report.paths.iter().all(|path| {
            matches!(
                path.exceptional.as_slice(),
                [ExceptionalOutcome { edge, memory }]
                    if edge.priority == ExceptionPriority(0)
                        && memory.known_visible.len() == 1
            )
        }));
        assert_eq!(report.paths[0].events, report.paths[1].events);
        assert!(report.paths.iter().all(|path| matches!(
            path.events.last(),
            Some(SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                outcome: SymbolicEventOutcome::Fault { .. },
                visibility: EventVisibility::AttemptedOnly,
                ..
            }))
        )));
        assert!(report.paths.iter().any(|path| path
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(1)))));
        assert!(report.paths.iter().any(|path| path
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(2)))));
        assert!(report.paths.iter().all(|path| !path
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(3)))));
        let rax = crate::ir::register_view(
            architectura_core::RegisterDesc::physical(
                crate::x86::regmap::RAX,
                crate::x86::regmap::ARCH,
                32,
            ),
            &crate::x86::X86_MANIFEST.register_file,
        )
        .parent;
        assert!(report.paths.iter().all(|path| {
            program.arena().constant_u64(path.registers[&rax]).unwrap() == Some(0x11)
        }));
    }

    #[test]
    fn exceptional_transitions_receive_checkpoint_and_permitted_subset_state() {
        for (transaction, checkpoint, visibility) in [
            (
                TransactionModel::Restartable,
                true,
                RouteVisibility::RestartableCheckpoint,
            ),
            (
                TransactionModel::PermittedMemorySubset,
                false,
                RouteVisibility::PermittedSubset,
            ),
        ] {
            let mut program = routed_fault_program(transaction, checkpoint, false);
            let context = ExecutionContext::new(
                ExecutionConfig::default(),
                FaultingRouteMemory,
                UnsupportedIntrinsicPolicy,
                UnsupportedCallPolicy,
                RouteEffects { visibility },
            );

            let report = execute_with_context(&mut program, &context, &HashMap::new());

            assert!(matches!(report.paths.as_slice(), [PathResult {
                exit: PathExit::Return { target: None },
                exceptional,
                ..
            }] if exceptional.len() == 1));
            let mutation_visibility =
                if matches!(visibility, RouteVisibility::RestartableCheckpoint) {
                    EventVisibility::RolledBack
                } else {
                    EventVisibility::OptionallyVisible
                };
            assert!(report.paths[0].events.iter().any(|event| matches!(
                event,
                SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                    operation: SymbolicMemoryOperation::Store { .. },
                    outcome: SymbolicEventOutcome::Applied,
                    visibility: actual,
                    ..
                }) if *actual == mutation_visibility
            )));
            if matches!(visibility, RouteVisibility::RestartableCheckpoint) {
                let rax = crate::ir::register_view(
                    architectura_core::RegisterDesc::physical(
                        crate::x86::regmap::RAX,
                        crate::x86::regmap::ARCH,
                        32,
                    ),
                    &crate::x86::X86_MANIFEST.register_file,
                )
                .parent;
                assert_eq!(
                    program
                        .arena()
                        .constant_u64(report.paths[0].registers[&rax])
                        .unwrap(),
                    Some(0x11),
                    "post-checkpoint register writes must roll back on restartable faults"
                );
            }
        }
    }

    #[test]
    fn terminal_trap_uses_its_exact_exceptional_route() {
        let mut request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            32,
            8,
            MemoryEndian::Little,
        );
        request.may_fault = MayFaultPolicy::MayFault;
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x5500, 64);
        let value = emitter.imm(0x1234, 32);
        emitter.store(address, value, request);
        let fragment = emitter.finish_legacy(ControlEffect::Trap { kind: ROUTE_FAULT });
        let trap = ControlTrap::new(ROUTE_FAULT, TrapPayload::None);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Trap { trap };
        entry.exceptional_edges.push(ExceptionalEdge::fault(
            EventSite {
                block: BlockId(0),
                fragment: 0,
                event: crate::ir::EventId::TERMINAL,
            },
            BlockId(1),
            ROUTE_FAULT,
            ExceptionPriority(0),
        ));
        let mut program = build_symbolic_program(
            &complete([entry, return_block(1)]),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        let unsupported_context = ExecutionContext::new(
            ExecutionConfig::default(),
            FaultingRouteMemory,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        );
        let unsupported = execute_with_context(&mut program, &unsupported_context, &HashMap::new());
        assert!(matches!(
            unsupported.paths.as_slice(),
            [PathResult {
                exit: PathExit::Unsupported(UnsupportedReason::Fault {
                    trap: Some(actual),
                    ..
                }),
                ..
            }] if *actual == trap
        ));
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            FaultingRouteMemory,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            PassEffects,
        );

        let report = execute_with_context(&mut program, &context, &HashMap::new());

        assert!(matches!(
            report.paths.as_slice(),
            [PathResult {
                exit: PathExit::Return { target: None },
                exceptional,
                ..
            }] if matches!(
                exceptional.as_slice(),
                [ExceptionalOutcome { edge, memory }]
                    if edge.kind == Some(ROUTE_FAULT) && memory.rolled_back.len() == 1
            )
        ));
    }

    #[test]
    fn unsupported_and_error_decisions_roll_back_staged_policy_state() {
        for mode in [RejectMode::Unsupported, RejectMode::Error] {
            let mut program =
                build_symbolic_program(&complete([return_block(0)]), &crate::x86::X86_MANIFEST)
                    .unwrap();
            let address = program.arena_mut().imm(0x6000, 64).unwrap();
            let value = program.arena_mut().imm(0x55, 8).unwrap();
            let request = MemoryAccessRequest::new(
                architectura_core::AddrSpace::Data,
                64,
                8,
                8,
                MemoryEndian::Little,
            );
            let context = ExecutionContext::new(
                ExecutionConfig::default(),
                MutatingMemory { mode },
                UnsupportedIntrinsicPolicy,
                UnsupportedCallPolicy,
                UnsupportedEffectPolicy,
            );
            let mut path = PathState {
                order: Vec::new(),
                block: SymbolicBlockId::Block(BlockId(0)),
                bindings: HashMap::new(),
                initial_registers: None,
                constraints: Vec::new(),
                feasibility: FeasibilityState::default(),
                steps: 0,
                memory_events: 0,
                memory_bytes: 0,
                visits: BTreeMap::new(),
                active_instruction_epochs: HashMap::new(),
                memory: context.memory.initial_state(),
                intrinsics: (),
                calls: (),
                effects: (),
                transaction: None,
                exceptional: Vec::new(),
                events: Vec::new(),
            };
            let mut runner = Runner {
                program: &mut program,
                config: context.config,
                report: ExecutionReport::default(),
                path_leaves: 1,
                completed_orders: Vec::new(),
                next_instruction_epoch: 0,
                choices: ExecutionChoices::default(),
                context: &context,
                concolic: None,
            };
            let mut visit = VisitSubstitution {
                replacements: HashMap::new(),
                pending_fresh: HashMap::new(),
                instruction_epochs: HashMap::new(),
            };
            let mut stack = Vec::new();

            let action = runner
                .policy_store(
                    Some(address),
                    Some(value),
                    None,
                    &request,
                    UnsupportedReason::Store {
                        request: request.clone(),
                    },
                    &mut path,
                    &[],
                    &mut visit,
                    &mut stack,
                )
                .unwrap();

            assert_eq!(path.memory, AuditMemoryState(7));
            assert!(stack.is_empty());
            match (mode, action) {
                (RejectMode::Unsupported, StatementAction::Exit(exit, _)) => {
                    assert!(matches!(*exit, PathExit::Unsupported(_)));
                }
                (RejectMode::Error, StatementAction::Exit(exit, _)) => {
                    assert!(matches!(*exit, PathExit::PolicyError(_)));
                }
                _ => panic!("memory rejection did not stop precisely"),
            }
        }

        for mode in [RejectMode::Unsupported, RejectMode::Error] {
            let mut program =
                build_symbolic_program(&complete([return_block(0)]), &crate::x86::X86_MANIFEST)
                    .unwrap();
            let context = ExecutionContext::new(
                ExecutionConfig::default(),
                MutatingMemory { mode },
                UnsupportedIntrinsicPolicy,
                UnsupportedCallPolicy,
                MutatingEffects { mode },
            );
            let mut path = PathState {
                order: Vec::new(),
                block: SymbolicBlockId::Block(BlockId(0)),
                bindings: HashMap::new(),
                initial_registers: None,
                constraints: Vec::new(),
                feasibility: FeasibilityState::default(),
                steps: 0,
                memory_events: 0,
                memory_bytes: 0,
                visits: BTreeMap::new(),
                active_instruction_epochs: HashMap::new(),
                memory: context.memory.initial_state(),
                intrinsics: (),
                calls: (),
                effects: context.effects.initial_state(),
                transaction: None,
                exceptional: Vec::new(),
                events: Vec::new(),
            };
            let mut runner = Runner {
                program: &mut program,
                config: context.config,
                report: ExecutionReport::default(),
                path_leaves: 1,
                completed_orders: Vec::new(),
                next_instruction_epoch: 0,
                choices: ExecutionChoices::default(),
                context: &context,
                concolic: None,
            };

            let action = runner.fence(FenceRequest::unknown(), &mut path).unwrap();

            assert_eq!(path.memory, AuditMemoryState(7));
            assert_eq!(path.effects, AuditEffectState(11));
            match (mode, action) {
                (RejectMode::Unsupported, StatementAction::Exit(exit, _)) => {
                    assert!(matches!(*exit, PathExit::Unsupported(_)));
                }
                (RejectMode::Error, StatementAction::Exit(exit, _)) => {
                    assert!(matches!(*exit, PathExit::PolicyError(_)));
                }
                _ => panic!("effect rejection did not stop precisely"),
            }
        }

        let mut program =
            build_symbolic_program(&complete([return_block(0)]), &crate::x86::X86_MANIFEST)
                .unwrap();
        let result = program.arena_mut().fresh_symbol(32).unwrap();
        let address = program.arena_mut().imm(0x7000, 64).unwrap();
        let value = program.arena_mut().imm(1, 32).unwrap();
        let event = exact_atomic_event(MemoryEventKind::ReadModifyWrite);
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            MutatingMemory {
                mode: RejectMode::Unsupported,
            },
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            WrongWidthAtomicEffects,
        );
        let mut path = PathState {
            order: Vec::new(),
            block: SymbolicBlockId::Block(BlockId(0)),
            bindings: HashMap::new(),
            initial_registers: None,
            constraints: Vec::new(),
            feasibility: FeasibilityState::default(),
            steps: 0,
            memory_events: 0,
            memory_bytes: 0,
            visits: BTreeMap::new(),
            active_instruction_epochs: HashMap::new(),
            memory: context.memory.initial_state(),
            intrinsics: (),
            calls: (),
            effects: context.effects.initial_state(),
            transaction: None,
            exceptional: Vec::new(),
            events: Vec::new(),
        };
        let mut runner = Runner {
            program: &mut program,
            config: context.config,
            report: ExecutionReport::default(),
            path_leaves: 1,
            completed_orders: Vec::new(),
            next_instruction_epoch: 0,
            choices: ExecutionChoices::default(),
            context: &context,
            concolic: None,
        };
        let mut visit = VisitSubstitution {
            replacements: HashMap::new(),
            pending_fresh: HashMap::new(),
            instruction_epochs: HashMap::new(),
        };
        let mut stack = Vec::new();

        let action = runner
            .atomic_rmw(
                result,
                AtomicOp::Add,
                address,
                value,
                &event,
                &[],
                &mut path,
                &mut visit,
                &mut stack,
            )
            .unwrap();

        assert_eq!(path.memory, AuditMemoryState(7));
        assert_eq!(path.effects, AuditEffectState(11));
        assert!(matches!(
            action,
            StatementAction::Exit(exit, _)
                if matches!(
                    *exit,
                    PathExit::PolicyError(PolicyError::ResultWidth {
                        domain: PolicyDomain::Effect,
                        expected: 32,
                        actual: 8,
                        ..
                    })
                )
        ));
    }

    fn branch_condition(program: &SymbolicProgram) -> ExprId {
        let block = program.block(SymbolicBlockId::Block(BlockId(0))).unwrap();
        match block.terminator {
            SymbolicTerminator::Branch { condition, .. } => condition,
            _ => panic!("entry block did not retain its branch"),
        }
    }

    #[test]
    fn symbolic_branch_forks_with_opposite_constraints_on_one_choice() {
        let mut program = symbolic_branch_program();
        let template_condition = branch_condition(&program);
        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());

        assert_eq!(report.paths.len(), 2);
        assert_eq!(report.stats.paths_created, 2);
        assert_eq!(report.stats.forks, 1);
        assert!(report
            .paths
            .iter()
            .all(|path| matches!(path.exit, PathExit::Return { target: None })));
        assert!(report.paths.iter().all(|path| path.constraints.len() == 1));

        let taken = literal(program.arena(), report.paths[0].constraints[0]).unwrap();
        let fallthrough = literal(program.arena(), report.paths[1].constraints[0]).unwrap();
        assert_ne!(taken.1, fallthrough.1);
        assert_ne!(
            taken.0, template_condition,
            "the static template must materialize for this dynamic visit"
        );
        assert_eq!(
            taken.0, fallthrough.0,
            "one dynamic production must remain stable across both paths"
        );
        assert!(program.arena().contains_choice(taken.0).unwrap());
    }

    fn observed(bits: u16, value: u64) -> ConcolicValue {
        ConcolicValue::from_u64(bits, value).unwrap()
    }

    #[test]
    fn concolic_branch_consumes_one_decision_and_exports_its_negation() {
        let mut program = symbolic_branch_program();
        let trace = ConcolicTrace {
            observations: vec![ConcolicObservation::Branch { taken: false }],
        };

        let report = execute_concolic(
            &mut program,
            &ExecutionConfig::default(),
            &trace,
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();

        assert_eq!(report.execution.paths.len(), 1);
        assert_eq!(report.execution.stats.paths_created, 1);
        assert_eq!(report.execution.stats.forks, 0);
        let path = &report.execution.paths[0];
        assert!(matches!(path.exit, PathExit::Return { target: None }));
        assert!(path
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(2))));
        assert!(!path
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(1))));
        assert_eq!(report.next_observation, 1);
        assert_eq!(report.consumed.len(), 1);
        assert_eq!(report.consumed[0].observation, 0);
        assert_eq!(report.consumed[0].input, trace.observations[0]);
        assert_eq!(report.path_condition, path.constraints);
        assert_eq!(report.alternatives.len(), 1);
        assert_eq!(report.alternatives[0].decision, 0);
        assert_eq!(report.alternatives[0].kind, ConcolicAlternativeKind::Branch);
        let selected = literal(program.arena(), report.path_condition[0]).unwrap();
        let alternative = literal(program.arena(), report.alternatives[0].condition).unwrap();
        assert_eq!(selected.0, alternative.0);
        assert_ne!(selected.1, alternative.1);
        assert!(!selected.1);
    }

    fn symbolic_switch_program() -> SymbolicProgram {
        let mut emitter = RtlEmitter::new();
        let selector = emitter.choice(ChoiceTemplate::unspecified().resolve(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Switch {
            selector: Some(BlockValue {
                fragment: 0,
                value: selector,
            }),
            cases: vec![
                (
                    crate::symex::test_control_case(1, 8),
                    crate::symex::test_cfg_block(BlockId(1)),
                ),
                (
                    crate::symex::test_control_case(2, 8),
                    crate::symex::test_cfg_block(BlockId(2)),
                ),
            ],
            default: crate::symex::test_cfg_block(BlockId(3)),
        };
        build_symbolic_program(
            &complete([entry, return_block(1), return_block(2), return_block(3)]),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap()
    }

    #[test]
    fn concolic_switch_selects_case_or_default_without_forking() {
        for (selector, selected_block) in [(2, BlockId(2)), (9, BlockId(3))] {
            let mut program = symbolic_switch_program();
            let report = execute_concolic(
                &mut program,
                &ExecutionConfig::default(),
                &ConcolicTrace {
                    observations: vec![ConcolicObservation::Switch {
                        selector: observed(8, selector),
                    }],
                },
                &ConcolicLimits::default(),
                &HashMap::new(),
            )
            .unwrap();

            assert_eq!(report.execution.paths.len(), 1);
            assert_eq!(report.execution.stats.forks, 0);
            assert!(report.execution.paths[0]
                .block_visits
                .contains_key(&SymbolicBlockId::Block(selected_block)));
            assert_eq!(report.consumed.len(), 1);
            assert_eq!(report.alternatives.len(), 1);
            assert_eq!(report.alternatives[0].kind, ConcolicAlternativeKind::Switch);
            assert_eq!(report.path_condition, report.execution.paths[0].constraints);
        }
    }

    #[test]
    fn concolic_transcript_boundaries_and_budgets_never_guess() {
        let mut missing_program = symbolic_branch_program();
        let missing = execute_concolic(
            &mut missing_program,
            &ExecutionConfig::default(),
            &ConcolicTrace::default(),
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();
        assert!(matches!(
            missing.execution.paths[0].exit,
            PathExit::ConcolicBoundary(ConcolicBoundary::Missing {
                observation: 0,
                expected: ConcolicObservationKind::Branch,
            })
        ));
        assert!(missing.consumed.is_empty());
        assert!(missing.path_condition.is_empty());

        let mut mismatch_program = symbolic_branch_program();
        let mismatch = execute_concolic(
            &mut mismatch_program,
            &ExecutionConfig::default(),
            &ConcolicTrace {
                observations: vec![ConcolicObservation::SuppressedLoad],
            },
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();
        assert!(matches!(
            mismatch.execution.paths[0].exit,
            PathExit::ConcolicBoundary(ConcolicBoundary::Mismatch {
                observation: 0,
                expected: ConcolicObservationKind::Branch,
                actual: ConcolicObservationKind::SuppressedLoad,
                reason: ConcolicMismatchReason::WrongKind,
            })
        ));
        assert!(mismatch.consumed.is_empty());

        let mut unused_program =
            build_symbolic_program(&complete([return_block(0)]), &crate::x86::X86_MANIFEST)
                .unwrap();
        let unused = execute_concolic(
            &mut unused_program,
            &ExecutionConfig::default(),
            &ConcolicTrace {
                observations: vec![ConcolicObservation::Branch { taken: true }],
            },
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();
        assert!(matches!(
            unused.execution.paths[0].exit,
            PathExit::ConcolicBoundary(ConcolicBoundary::Unused {
                observation: 0,
                remaining: 1,
            })
        ));

        let trace = ConcolicTrace {
            observations: vec![ConcolicObservation::Branch { taken: true }],
        };
        for (limits, expected) in [
            (
                ConcolicLimits {
                    max_consumed_decisions: 0,
                    ..ConcolicLimits::default()
                },
                BudgetKind::ConcolicDecisions,
            ),
            (
                ConcolicLimits {
                    max_alternatives: 0,
                    ..ConcolicLimits::default()
                },
                BudgetKind::ConcolicAlternatives,
            ),
        ] {
            let mut program = symbolic_branch_program();
            let report = execute_concolic(
                &mut program,
                &ExecutionConfig::default(),
                &trace,
                &limits,
                &HashMap::new(),
            )
            .unwrap();
            assert!(matches!(
                report.execution.paths[0].exit,
                PathExit::BudgetExceeded(kind) if kind == expected
            ));
            assert!(report.consumed.is_empty());
        }
    }

    #[test]
    fn concolic_indirect_target_is_checked_transactionally() {
        let mut emitter = RtlEmitter::new();
        let target = emitter.choice(ChoiceTemplate::unspecified().resolve(64));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Jump(crate::ir::CfgTarget::Indirect {
            value: Some(BlockValue {
                fragment: 0,
                value: target,
            }),
            context: crate::symex::test_decode_edge(),
        });
        let function = complete([entry]);

        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let report = execute_concolic(
            &mut program,
            &ExecutionConfig::default(),
            &ConcolicTrace {
                observations: vec![ConcolicObservation::IndirectTarget {
                    target: observed(64, 0x401000),
                }],
            },
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();
        assert!(matches!(
            report.execution.paths[0].exit,
            PathExit::External {
                target: SymbolicTarget::Indirect { .. }
            }
        ));
        assert_eq!(report.consumed.len(), 1);
        assert_eq!(report.alternatives.len(), 1);
        assert_eq!(report.path_condition.len(), 1);

        let mut wrong_width = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let report = execute_concolic(
            &mut wrong_width,
            &ExecutionConfig::default(),
            &ConcolicTrace {
                observations: vec![ConcolicObservation::IndirectTarget {
                    target: observed(32, 0x401000),
                }],
            },
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();
        assert!(matches!(
            report.execution.paths[0].exit,
            PathExit::ConcolicBoundary(ConcolicBoundary::Mismatch {
                reason: ConcolicMismatchReason::Width {
                    role: ConcolicValueRole::Target,
                    expected: 64,
                    actual: 32,
                },
                ..
            })
        ));
        assert!(report.consumed.is_empty());
        assert!(report.path_condition.is_empty());
    }

    #[test]
    fn concolic_memory_observations_preserve_order_values_events_and_delta() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let request = exact_memory_request(MemoryEndian::Little);
        let mut emitter = RtlEmitter::new();
        let address = emitter.choice(ChoiceTemplate::unspecified().resolve(64));
        let stored = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
        emitter.store(address, stored, request.clone());
        let loaded = emitter.load(address, request);
        emitter.write_reg(eax, loaded);
        let mut block = return_block(0);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        let mut program =
            build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();
        let trace = ConcolicTrace {
            observations: vec![
                ConcolicObservation::Store {
                    address: observed(64, 0x5000),
                    value: observed(32, 0xaabb_ccdd),
                },
                ConcolicObservation::Load {
                    address: observed(64, 0x5000),
                    value: observed(32, 0x1122_3344),
                },
            ],
        };

        let report = execute_concolic(
            &mut program,
            &ExecutionConfig::default(),
            &trace,
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();

        let path = &report.execution.paths[0];
        assert!(matches!(path.exit, PathExit::Return { target: None }));
        assert_eq!(report.next_observation, 2);
        assert_eq!(report.consumed.len(), 2);
        assert_eq!(report.consumed[0].input, trace.observations[0]);
        assert_eq!(report.consumed[1].input, trace.observations[1]);
        assert_eq!(path.events.len(), 2);
        assert!(matches!(
            &path.events[0],
            SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                operation: SymbolicMemoryOperation::Store { .. },
                outcome: SymbolicEventOutcome::Applied,
                visibility: EventVisibility::Visible,
                ..
            })
        ));
        assert!(matches!(
            &path.events[1],
            SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                operation: SymbolicMemoryOperation::Load { .. },
                outcome: SymbolicEventOutcome::Applied,
                visibility: EventVisibility::Visible,
                ..
            })
        ));
        assert_eq!(
            program.arena().constant_u64(path.registers[&rax]).unwrap(),
            Some(0x1122_3344)
        );
        assert!(matches!(
            path.state_delta,
            SymbolicStateDelta::Complete { .. }
        ));
        assert_eq!(report.path_condition, path.constraints);
    }

    #[test]
    fn concolic_suppressed_load_records_guard_and_invents_no_address() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let mut request = exact_memory_request(MemoryEndian::Little);
        request.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation {
                address: EvaluationStrictness::SuppressedWhenFalse,
                data: EvaluationStrictness::SuppressedWhenFalse,
            },
            false_effect: FalseGuardEffect::SuppressAccessAndFaults,
            false_load: FalseLoadValue::Zero,
        };
        let mut emitter = RtlEmitter::new();
        let address = emitter.choice(ChoiceTemplate::unspecified().resolve(64));
        let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        let loaded = emitter.load_cond(address, condition, request);
        emitter.write_reg(eax, loaded);
        let mut block = return_block(0);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        let mut program =
            build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();

        let report = execute_concolic(
            &mut program,
            &ExecutionConfig::default(),
            &ConcolicTrace {
                observations: vec![ConcolicObservation::SuppressedLoad],
            },
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();

        let path = &report.execution.paths[0];
        assert!(matches!(path.exit, PathExit::Return { .. }));
        assert_eq!(report.consumed.len(), 1);
        assert_eq!(report.alternatives.len(), 1);
        assert!(matches!(
            &path.events[0],
            SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                address: None,
                outcome: SymbolicEventOutcome::Suppressed,
                visibility: EventVisibility::AttemptedOnly,
                ..
            })
        ));
        assert_eq!(
            program.arena().constant_u64(path.registers[&rax]).unwrap(),
            Some(0)
        );
    }

    #[test]
    fn concolic_equal_priority_exception_routes_stop_at_typed_fork_boundary() {
        let fault = FaultKind::software("test.concolic-competing-routes");
        let mut emitter = RtlEmitter::new();
        emitter.fault(fault);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let fault_event = fragment
            .nodes_with_ids()
            .find_map(|(event, node)| matches!(node, Node::Fault { .. }).then_some(event))
            .unwrap();
        let mut entry = return_block(0);
        entry.fragments.push(fragment);
        let site = EventSite {
            block: BlockId(0),
            fragment: 0,
            event: fault_event,
        };
        entry.exceptional_edges.push(ExceptionalEdge::fault(
            site,
            BlockId(1),
            fault,
            ExceptionPriority(0),
        ));
        entry.exceptional_edges.push(ExceptionalEdge::fault(
            site,
            BlockId(2),
            fault,
            ExceptionPriority(0),
        ));
        let mut program = build_symbolic_program(
            &complete([entry, return_block(1), return_block(2)]),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();

        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            UnsupportedMemoryPolicy,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            ApplyingFaultEffects,
        );
        let report = execute_concolic_with_context(
            &mut program,
            &context,
            &ConcolicTrace::default(),
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();

        assert!(matches!(
            report.execution.paths[0].exit,
            PathExit::ConcolicBoundary(ConcolicBoundary::UnsupportedFork {
                kind: ConcolicForkKind::ExceptionalRoute,
            })
        ));
        assert_eq!(report.execution.stats.forks, 0);
        assert!(report.consumed.is_empty());
    }

    #[test]
    fn produced_choice_is_rematerialized_on_each_loop_visit() {
        let mut emitter = RtlEmitter::new();
        let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut loop_block = BasicBlock::new(BlockId(0), 0x1000);
        loop_block.fragments.push(fragment);
        loop_block.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(0)),
            fallthrough: crate::symex::test_cfg_block(BlockId(1)),
        };
        let function = complete([loop_block, return_block(1)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let template = branch_condition(&program);
        let config = ExecutionConfig {
            paths: crate::symex::PathBudgets {
                max_block_visits_per_path: 2,
                ..crate::symex::PathBudgets::default()
            },
            ..ExecutionConfig::default()
        };

        let report = execute(&mut program, &config, &HashMap::new());
        let budget_path = report
            .paths
            .iter()
            .find(|path| matches!(path.exit, PathExit::BudgetExceeded(BudgetKind::BlockVisits)))
            .expect("the always-taken path must reach the visit budget");
        assert_eq!(budget_path.constraints.len(), 2);
        let first = literal(program.arena(), budget_path.constraints[0])
            .unwrap()
            .0;
        let second = literal(program.arena(), budget_path.constraints[1])
            .unwrap()
            .0;
        assert_ne!(first, template);
        assert_ne!(second, template);
        assert_ne!(first, second, "each dynamic visit is a new production");
        assert!(matches!(
            program.arena().kind(first).unwrap(),
            ExprKind::Choice(_)
        ));
        assert!(matches!(
            program.arena().kind(second).unwrap(),
            ExprKind::Choice(_)
        ));
    }

    #[test]
    fn instruction_execution_key_correlates_sites_within_one_visit() {
        let mut emitter = RtlEmitter::new();
        let request = keyed_choice(ChoiceScope::InstructionExecution, 0x11, 8);
        let left = emitter.choice(request);
        let right = emitter.choice(request);
        let condition = emitter.compare(CmpOp::Eq, left, right);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let function = complete([entry, return_block(1), return_block(2)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let choices_before = program.arena().choice_count();

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(report.paths.len(), 1);
        assert!(report.paths[0]
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(1))));
        assert!(!report.paths[0]
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(2))));
        assert!(report.paths[0].constraints.is_empty());
        assert_eq!(
            program.arena().choice_count(),
            choices_before + 1,
            "both keyed sites must share one dynamic choice"
        );
    }

    #[test]
    fn instruction_execution_choice_is_fresh_on_each_loop_visit() {
        let mut emitter = RtlEmitter::new();
        let condition = emitter.choice(keyed_choice(ChoiceScope::InstructionExecution, 0x13, 1));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut loop_block = BasicBlock::new(BlockId(0), 0x1000);
        loop_block.fragments.push(fragment);
        loop_block.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(0)),
            fallthrough: crate::symex::test_cfg_block(BlockId(1)),
        };
        let function = complete([loop_block, return_block(1)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let template = branch_condition(&program);
        let config = ExecutionConfig {
            paths: crate::symex::PathBudgets {
                max_block_visits_per_path: 2,
                ..crate::symex::PathBudgets::default()
            },
            ..ExecutionConfig::default()
        };

        let report = execute(&mut program, &config, &HashMap::new());
        let budget_path = report
            .paths
            .iter()
            .find(|path| matches!(path.exit, PathExit::BudgetExceeded(BudgetKind::BlockVisits)))
            .expect("the always-taken path must reach the visit budget");
        assert_eq!(budget_path.constraints.len(), 2);
        let first = literal(program.arena(), budget_path.constraints[0])
            .unwrap()
            .0;
        let second = literal(program.arena(), budget_path.constraints[1])
            .unwrap()
            .0;
        assert_ne!(first, template);
        assert_ne!(second, template);
        assert_ne!(
            first, second,
            "each dynamic visit is a new instruction execution"
        );
        assert!(matches!(
            program.arena().kind(first).unwrap(),
            ExprKind::Choice(_)
        ));
        assert!(matches!(
            program.arena().kind(second).unwrap(),
            ExprKind::Choice(_)
        ));
    }

    #[test]
    fn repeat_body_instruction_choice_reuses_the_root_epoch_on_backedges() {
        let group = architectura_core::InstructionExecutionGroupId::new(0x20);
        let parent = repeat_parent_site();
        let mut root_emitter = RtlEmitter::new();
        root_emitter.set_instruction_execution_root(group);
        root_emitter.set_terminal_semantic_site(Some(parent.as_ref()));
        let root_condition = root_emitter.imm(1, 1);
        let root_fragment = root_emitter.finish_legacy(ControlEffect::Rep {
            cond: root_condition,
            body: &EMPTY_REPEAT_PROGRAM,
            latch: &EMPTY_REPEAT_PROGRAM,
            entry: REPEAT_ENTRY,
        });

        let mut body_emitter = RtlEmitter::new();
        body_emitter
            .continue_repeat_instruction_execution(
                &root_fragment,
                InstructionExecutionRole::RepeatBody,
            )
            .unwrap();
        let body_site = repeat_child_site(&parent, InstructionExecutionRole::RepeatBody, false);
        let body_terminal = repeat_child_site(&parent, InstructionExecutionRole::RepeatBody, true);
        body_emitter.set_semantic_site(Some(body_site.as_ref()));
        body_emitter.set_terminal_semantic_site(Some(body_terminal.as_ref()));
        let value = body_emitter.choice(keyed_choice(ChoiceScope::InstructionExecution, 0x21, 32));
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        body_emitter.write_reg(eax, value);
        let body_fragment = body_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut latch_emitter = RtlEmitter::new();
        latch_emitter
            .continue_repeat_instruction_execution(
                &root_fragment,
                InstructionExecutionRole::RepeatLatch,
            )
            .unwrap();
        let latch_site = repeat_child_site(&parent, InstructionExecutionRole::RepeatLatch, true);
        latch_emitter.set_semantic_site(Some(latch_site.as_ref()));
        latch_emitter.set_terminal_semantic_site(Some(latch_site.as_ref()));
        let current = latch_emitter.reg(eax);
        let zero = latch_emitter.imm(0, 32);
        let latch_condition = latch_emitter.compare(CmpOp::Ne, current, zero);
        let latch_fragment = latch_emitter.finish_legacy(ControlEffect::LoopLatch {
            cond: latch_condition,
        });

        let mut root = BasicBlock::new(BlockId(0), 0x1000);
        root.fragments.push(root_fragment);
        root.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: root_condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let mut body = BasicBlock::new(BlockId(1), 0x1000);
        body.fragments.extend([body_fragment, latch_fragment]);
        body.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 1,
                value: latch_condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let function = complete([root, body, return_block(2)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let choices_before = program.arena().choice_count();
        let config = ExecutionConfig {
            paths: crate::symex::PathBudgets {
                max_block_visits_per_path: 2,
                ..crate::symex::PathBudgets::default()
            },
            ..ExecutionConfig::default()
        };

        let report = execute(&mut program, &config, &HashMap::new());
        assert!(report
            .paths
            .iter()
            .any(|path| matches!(path.exit, PathExit::BudgetExceeded(BudgetKind::BlockVisits))));
        assert_eq!(
            program.arena().choice_count(),
            choices_before + 1,
            "repeat-body backedges must retain the root execution epoch"
        );
    }

    #[test]
    fn empty_target_retires_the_active_repeat_epoch() {
        let group = architectura_core::InstructionExecutionGroupId::new(0x28);
        let mut program =
            build_symbolic_program(&complete([return_block(0)]), &crate::x86::X86_MANIFEST)
                .unwrap();
        let context = ExecutionContext::default();
        let runner = Runner {
            program: &mut program,
            config: ExecutionConfig::default(),
            report: ExecutionReport::default(),
            path_leaves: 1,
            completed_orders: Vec::new(),
            next_instruction_epoch: 1,
            choices: ExecutionChoices::default(),
            context: &context,
            concolic: None,
        };
        let mut path = PathState {
            order: Vec::new(),
            block: SymbolicBlockId::Block(BlockId(0)),
            bindings: HashMap::new(),
            initial_registers: None,
            constraints: Vec::new(),
            feasibility: FeasibilityState::default(),
            steps: 0,
            memory_events: 0,
            memory_bytes: 0,
            visits: BTreeMap::new(),
            active_instruction_epochs: HashMap::from([(
                InstructionChoiceGroupId::Explicit(group),
                0,
            )]),
            memory: (),
            intrinsics: (),
            calls: (),
            effects: (),
            transaction: None,
            exceptional: Vec::new(),
            events: Vec::new(),
        };

        runner.retain_instruction_epoch_for_target(&mut path, SymbolicBlockId::Block(BlockId(0)));

        assert!(path.active_instruction_epochs.is_empty());
    }

    #[test]
    fn repeat_group_root_reentry_allocates_a_fresh_epoch() {
        let group = architectura_core::InstructionExecutionGroupId::new(0x30);
        let parent = repeat_parent_site();
        let mut root_emitter = RtlEmitter::new();
        root_emitter.set_instruction_execution_root(group);
        root_emitter.set_terminal_semantic_site(Some(parent.as_ref()));
        let condition =
            root_emitter.choice(keyed_choice(ChoiceScope::InstructionExecution, 0x31, 1));
        let root_fragment = root_emitter.finish_legacy(ControlEffect::Rep {
            cond: condition,
            body: &EMPTY_REPEAT_PROGRAM,
            latch: &EMPTY_REPEAT_PROGRAM,
            entry: REPEAT_ENTRY,
        });

        let mut body_emitter = RtlEmitter::new();
        body_emitter
            .continue_repeat_instruction_execution(
                &root_fragment,
                InstructionExecutionRole::RepeatBody,
            )
            .unwrap();
        let body_terminal = repeat_child_site(&parent, InstructionExecutionRole::RepeatBody, true);
        body_emitter.set_terminal_semantic_site(Some(body_terminal.as_ref()));
        let body_fragment = body_emitter.finish_legacy(ControlEffect::FallThrough);
        let mut latch_emitter = RtlEmitter::new();
        latch_emitter
            .continue_repeat_instruction_execution(
                &root_fragment,
                InstructionExecutionRole::RepeatLatch,
            )
            .unwrap();
        let latch_site = repeat_child_site(&parent, InstructionExecutionRole::RepeatLatch, true);
        latch_emitter.set_semantic_site(Some(latch_site.as_ref()));
        latch_emitter.set_terminal_semantic_site(Some(latch_site.as_ref()));
        let latch_condition = latch_emitter.imm(0, 1);
        let latch_fragment = latch_emitter.finish_legacy(ControlEffect::LoopLatch {
            cond: latch_condition,
        });

        let mut root = BasicBlock::new(BlockId(0), 0x1000);
        root.fragments.push(root_fragment);
        root.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(3)),
        };
        let mut body = BasicBlock::new(BlockId(1), 0x1000);
        body.fragments.extend([body_fragment, latch_fragment]);
        body.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 1,
                value: latch_condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let mut continuation = return_block(2);
        continuation.terminator = Terminator::Jump(crate::symex::test_cfg_block(BlockId(0)));
        let function = complete([root, body, continuation, return_block(3)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let template = branch_condition(&program);
        let choices_before = program.arena().choice_count();
        let config = ExecutionConfig {
            paths: crate::symex::PathBudgets {
                max_block_visits_per_path: 2,
                ..crate::symex::PathBudgets::default()
            },
            ..ExecutionConfig::default()
        };

        let report = execute(&mut program, &config, &HashMap::new());
        let budget_path = report
            .paths
            .iter()
            .find(|path| matches!(path.exit, PathExit::BudgetExceeded(BudgetKind::BlockVisits)))
            .expect("the repeated root path reaches its visit budget");
        assert_eq!(budget_path.constraints.len(), 2);
        let first = literal(program.arena(), budget_path.constraints[0])
            .unwrap()
            .0;
        let second = literal(program.arena(), budget_path.constraints[1])
            .unwrap()
            .0;
        assert_ne!(first, template);
        assert_ne!(second, template);
        assert_ne!(
            first, second,
            "root re-entry starts a new dynamic execution"
        );
        assert_eq!(program.arena().choice_count(), choices_before + 2);
    }

    #[test]
    fn standalone_instruction_execution_uses_the_originating_fragment_when_lazy() {
        let request = keyed_choice(ChoiceScope::InstructionExecution, 0x12, 1);

        let mut first_emitter = RtlEmitter::new();
        let first_left = first_emitter.choice(request);
        let first_right = first_emitter.choice(request);
        let first_equal = first_emitter.compare(CmpOp::Eq, first_left, first_right);
        let first_fragment = first_emitter.finish_legacy(ControlEffect::FallThrough);

        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let mut second_emitter = RtlEmitter::new();
        let second_left = second_emitter.choice(request);
        let second_right = second_emitter.choice(request);
        let second_equal = second_emitter.compare(CmpOp::Eq, second_left, second_right);
        let second_equal = second_emitter.zext(second_equal, 32);
        second_emitter.write_reg(eax, second_equal);
        let second_fragment = second_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.extend([first_fragment, second_fragment]);
        entry.terminator = Terminator::Branch {
            // This fragment-0 choice expression is deliberately first consumed
            // after fragment 1's boundary, when the terminator is instantiated.
            condition: Some(BlockValue {
                fragment: 0,
                value: first_equal,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let function = complete([entry, return_block(1), return_block(2)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let instances = (0..4)
            .map(|index| {
                let choice = program
                    .arena()
                    .choice_expr(architectura_core::ChoiceId::new(index))
                    .expect("the four authored choices are retained");
                program
                    .arena()
                    .instruction_choice_origin(choice)
                    .unwrap()
                    .expect("instruction-scoped placeholders carry a build-time origin")
                    .instance
            })
            .collect::<Vec<_>>();
        assert_eq!(instances[0], instances[1]);
        assert_eq!(instances[2], instances[3]);
        assert_ne!(instances[0], instances[2]);

        let choices_before = program.arena().choice_count();
        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());

        assert_eq!(report.paths.len(), 1);
        assert!(report.paths[0]
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(1))));
        assert_eq!(
            program
                .arena()
                .constant_u64(report.paths[0].registers[&rax]),
            Ok(Some(1)),
            "the two fragment-1 observations must correlate"
        );
        assert_eq!(
            program.arena().choice_count(),
            choices_before + 2,
            "each fragment gets one dynamic choice, while repeated observations within it correlate"
        );
    }

    #[test]
    fn execution_session_key_correlates_across_blocks_but_not_execute_calls() {
        let request = keyed_choice(ChoiceScope::ExecutionSession, 0x22, 1);

        let mut first_emitter = RtlEmitter::new();
        let first_condition = first_emitter.choice(request);
        let first_fragment = first_emitter.finish_legacy(ControlEffect::FallThrough);
        let mut first = BasicBlock::new(BlockId(0), 0x1000);
        first.fragments.push(first_fragment);
        first.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: first_condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(1)),
        };

        let mut second_emitter = RtlEmitter::new();
        let second_condition = second_emitter.choice(request);
        let second_fragment = second_emitter.finish_legacy(ControlEffect::FallThrough);
        let mut second = BasicBlock::new(BlockId(1), 0x1010);
        second.fragments.push(second_fragment);
        second.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: second_condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(2)),
            fallthrough: crate::symex::test_cfg_block(BlockId(3)),
        };

        let function = complete([first, second, return_block(2), return_block(3)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let first_report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(
            first_report.paths.len(),
            2,
            "correlation must prevent a second fork"
        );
        assert!(first_report
            .paths
            .iter()
            .all(|path| path.constraints.len() == 1));
        let first_dynamic = literal(program.arena(), first_report.paths[0].constraints[0])
            .unwrap()
            .0;
        assert!(first_report.paths.iter().any(|path| path
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(2)))));
        assert!(first_report.paths.iter().any(|path| path
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(3)))));

        let second_report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(second_report.paths.len(), 2);
        let second_dynamic = literal(program.arena(), second_report.paths[0].constraints[0])
            .unwrap()
            .0;
        assert_ne!(
            first_dynamic, second_dynamic,
            "a new execute call starts a new execution session"
        );
    }

    #[test]
    fn machine_profile_choice_requires_and_honors_a_keyed_binding() {
        let mut emitter = RtlEmitter::new();
        let request = keyed_choice(ChoiceScope::MachineProfile, 0x33, 8);
        let left = emitter.choice(request);
        let right = emitter.choice(request);
        let condition = emitter.compare(CmpOp::Eq, left, right);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let function = complete([entry, return_block(1), return_block(2)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let unbound = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert!(matches!(
            unbound.paths.as_slice(),
            [PathResult {
                exit: PathExit::Error(ExprError::UnboundChoiceScope {
                    scope: ChoiceScope::MachineProfile,
                    key: Some(ChoiceKey(0x33)),
                }),
                ..
            }]
        ));

        let template_condition = branch_condition(&program);
        let ExprKind::Compare {
            a: bound_site,
            b: sibling_site,
            ..
        } = *program.arena().kind(template_condition).unwrap()
        else {
            panic!("keyed choice comparison was not retained");
        };
        assert_ne!(bound_site, sibling_site);
        let supplied = program.arena_mut().imm(0xa5, 8).unwrap();
        let bindings = HashMap::from([(bound_site, supplied)]);
        let bound = execute(&mut program, &ExecutionConfig::default(), &bindings);
        assert_eq!(bound.paths.len(), 1);
        assert!(bound.paths[0]
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(1))));
        assert!(!bound.paths[0]
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(2))));
    }

    #[test]
    fn externally_supplied_choice_requires_an_explicit_binding() {
        let mut emitter = RtlEmitter::new();
        let condition = emitter.choice(keyed_choice(ChoiceScope::ExternallySupplied, 0x44, 1));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let function = complete([entry, return_block(1), return_block(2)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let template = branch_condition(&program);

        let unbound = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert!(matches!(
            unbound.paths[0].exit,
            PathExit::Error(ExprError::UnboundChoiceScope {
                scope: ChoiceScope::ExternallySupplied,
                key: Some(ChoiceKey(0x44)),
            })
        ));

        let one = program.arena_mut().one(1).unwrap();
        let bound = execute(
            &mut program,
            &ExecutionConfig::default(),
            &HashMap::from([(template, one)]),
        );
        assert_eq!(bound.paths.len(), 1);
        assert!(bound.paths[0]
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(1))));
    }

    #[test]
    fn concrete_initial_binding_selects_only_the_feasible_branch() {
        let mut program = symbolic_branch_program();
        let condition = branch_condition(&program);
        let one = program.arena_mut().one(1).unwrap();
        let bindings = HashMap::from([(condition, one)]);
        let report = execute(&mut program, &ExecutionConfig::default(), &bindings);

        assert_eq!(report.paths.len(), 1);
        let path = &report.paths[0];
        assert!(matches!(path.exit, PathExit::Return { target: None }));
        assert!(
            path.constraints.is_empty(),
            "constant true need not be retained"
        );
        assert!(path
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(1))));
        assert!(!path
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(2))));
        assert_eq!(report.stats.paths_created, 1);
    }

    #[test]
    fn symbolic_fork_respects_the_global_path_budget() {
        let mut program = symbolic_branch_program();
        let config = ExecutionConfig {
            paths: crate::symex::PathBudgets {
                max_paths: 1,
                ..crate::symex::PathBudgets::default()
            },
            ..ExecutionConfig::default()
        };
        let report = execute(&mut program, &config, &HashMap::new());

        assert_eq!(report.paths.len(), 1);
        assert!(matches!(
            report.paths[0].exit,
            PathExit::BudgetExceeded(BudgetKind::Paths)
        ));
        assert_eq!(report.stats.paths_created, 1);
        assert_eq!(report.stats.budget_exits, 1);
    }

    #[test]
    fn every_non_path_budget_has_an_independent_typed_exit() {
        let mut expression_program = symbolic_branch_program();
        let expression_limit = expression_program.arena().len().saturating_sub(1);
        let expression_config = ExecutionConfig {
            expressions: crate::symex::ExpressionBudgets {
                max_nodes: expression_limit,
            },
            ..ExecutionConfig::default()
        };
        let original_node_budget = expression_program.arena().node_budget();
        let report = execute(&mut expression_program, &expression_config, &HashMap::new());
        assert!(matches!(
            report.paths[0].exit,
            PathExit::BudgetExceeded(BudgetKind::ExpressionNodes)
        ));
        assert_eq!(
            expression_program.arena().node_budget(),
            original_node_budget
        );

        let mut substitution_program = symbolic_branch_program();
        let substitution_config = ExecutionConfig {
            substitution: crate::symex::SubstitutionBudgets {
                max_work_items_per_phase: 0,
            },
            ..ExecutionConfig::default()
        };
        let report = execute(
            &mut substitution_program,
            &substitution_config,
            &HashMap::new(),
        );
        assert!(matches!(
            report.paths[0].exit,
            PathExit::BudgetExceeded(BudgetKind::SubstitutionWork)
        ));

        let mut emitter = RtlEmitter::new();
        let value = emitter.choice(ChoiceTemplate::unspecified().resolve(8));
        let zero = emitter.imm(0, 8);
        let condition = emitter.compare(CmpOp::Eq, value, zero);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let mut recursion_program = build_symbolic_program(
            &complete([entry, return_block(1), return_block(2)]),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        let recursion_config = ExecutionConfig {
            recursion: crate::symex::RecursionBudgets {
                max_feasibility_depth: 0,
            },
            ..ExecutionConfig::default()
        };
        // bitwright bounds its own work: the retired recursion budget stops nothing.
        let report = execute(&mut recursion_program, &recursion_config, &HashMap::new());
        assert_eq!(report.paths.len(), 2);
        assert!(report
            .paths
            .iter()
            .all(|path| !matches!(path.exit, PathExit::BudgetExceeded(_))));

        let mut constraints_program = symbolic_branch_program();
        let constraints_config = ExecutionConfig {
            diagnostics: crate::symex::DiagnosticBudgets {
                max_constraints_per_path: 0,
                ..crate::symex::DiagnosticBudgets::default()
            },
            ..ExecutionConfig::default()
        };
        let report = execute(
            &mut constraints_program,
            &constraints_config,
            &HashMap::new(),
        );
        assert!(matches!(
            report.paths[0].exit,
            PathExit::BudgetExceeded(BudgetKind::PathConstraints)
        ));
    }

    fn one_load_program() -> SymbolicProgram {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x4000, 64);
        let _value = emitter.load(address, exact_memory_request(MemoryEndian::Little));
        let mut block = return_block(0);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap()
    }

    #[test]
    fn memory_event_and_byte_budgets_are_independent() {
        let mut event_program = one_load_program();
        let event_config = ExecutionConfig {
            memory: crate::symex::MemoryBudgets {
                max_events_per_path: 0,
                max_bytes_per_path: usize::MAX,
            },
            ..ExecutionConfig::default()
        };
        let event_report = execute(&mut event_program, &event_config, &HashMap::new());
        assert!(matches!(
            event_report.paths[0].exit,
            PathExit::BudgetExceeded(BudgetKind::MemoryEvents)
        ));
        assert_eq!(event_report.paths[0].memory_events, 0);

        let mut byte_program = one_load_program();
        let byte_config = ExecutionConfig {
            memory: crate::symex::MemoryBudgets {
                max_events_per_path: 1,
                max_bytes_per_path: 3,
            },
            ..ExecutionConfig::default()
        };
        let byte_report = execute(&mut byte_program, &byte_config, &HashMap::new());
        assert!(matches!(
            byte_report.paths[0].exit,
            PathExit::BudgetExceeded(BudgetKind::MemoryBytes)
        ));
        assert_eq!(byte_report.paths[0].memory_events, 0);
        assert_eq!(byte_report.paths[0].memory_bytes, 0);
    }

    #[test]
    fn retained_event_history_has_an_independent_diagnostic_budget() {
        let mut program = one_load_program();
        let config = ExecutionConfig {
            memory: crate::symex::MemoryBudgets {
                max_events_per_path: 1,
                max_bytes_per_path: 4,
            },
            diagnostics: crate::symex::DiagnosticBudgets {
                max_event_trace_entries_per_path: 0,
                ..crate::symex::DiagnosticBudgets::default()
            },
            ..ExecutionConfig::default()
        };
        let report = execute(&mut program, &config, &HashMap::new());
        assert!(matches!(
            report.paths[0].exit,
            PathExit::BudgetExceeded(BudgetKind::EventTrace)
        ));
        assert_eq!(report.paths[0].memory_events, 0);
        assert_eq!(report.paths[0].memory_bytes, 0);
        assert!(report.paths[0].events.is_empty());
    }

    #[test]
    fn exceptional_history_has_its_own_diagnostic_budget() {
        let mut program = routed_fault_program(TransactionModel::Progressive, false, false);
        let config = ExecutionConfig {
            diagnostics: crate::symex::DiagnosticBudgets {
                max_exceptional_outcomes_per_path: 0,
                ..crate::symex::DiagnosticBudgets::default()
            },
            ..ExecutionConfig::default()
        };
        let context = ExecutionContext::new(
            config,
            FaultingRouteMemory,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            RouteEffects {
                visibility: RouteVisibility::Progressive,
            },
        );
        let report = execute_with_context(&mut program, &context, &HashMap::new());
        assert!(matches!(
            report.paths[0].exit,
            PathExit::BudgetExceeded(BudgetKind::ExceptionalOutcomes)
        ));
        assert!(report.paths[0].exceptional.is_empty());
    }

    #[test]
    fn repeated_runs_preserve_authored_depth_first_path_order() {
        let mut expected = None;
        for _ in 0..16 {
            let mut program = symbolic_branch_program();
            let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
            assert_eq!(
                report
                    .paths
                    .iter()
                    .map(|path| path.ordinal)
                    .collect::<Vec<_>>(),
                vec![0, 1]
            );
            assert!(report.paths[0]
                .block_visits
                .contains_key(&SymbolicBlockId::Block(BlockId(1))));
            assert!(report.paths[1]
                .block_visits
                .contains_key(&SymbolicBlockId::Block(BlockId(2))));
            if let Some(expected) = &expected {
                assert_eq!(&report, expected);
            } else {
                expected = Some(report);
            }
        }
    }

    #[test]
    fn loop_stops_at_the_per_block_visit_budget() {
        let mut loop_block = BasicBlock::new(BlockId(0), 0x1000);
        loop_block.terminator = Terminator::Jump(crate::symex::test_cfg_block(BlockId(0)));
        let function = complete([loop_block]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let config = ExecutionConfig {
            paths: crate::symex::PathBudgets {
                max_block_visits_per_path: 2,
                ..crate::symex::PathBudgets::default()
            },
            ..ExecutionConfig::default()
        };

        let report = execute(&mut program, &config, &HashMap::new());
        assert_eq!(report.paths.len(), 1);
        assert!(matches!(
            report.paths[0].exit,
            PathExit::BudgetExceeded(BudgetKind::BlockVisits)
        ));
        assert_eq!(
            report.paths[0]
                .block_visits
                .get(&SymbolicBlockId::Block(BlockId(0))),
            Some(&2)
        );
    }

    #[test]
    fn step_budget_precedes_lazy_block_freshening() {
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let mut emitter = RtlEmitter::new();
        let _input = emitter.reg(reg);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut call = BasicBlock::new(BlockId(0), 0x1000);
        call.fragments.push(fragment);
        call.terminator = Terminator::Call {
            target: crate::symex::test_cfg_direct(0x9000),
            continuation: Some(crate::symex::test_cfg_block(BlockId(1))),
        };
        let function = complete([call, return_block(1)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        assert!(!program
            .block(SymbolicBlockId::Block(BlockId(0)))
            .unwrap()
            .fresh_values
            .is_empty());
        let nodes_before = program.arena().len();
        program.arena_mut().set_node_budget(nodes_before).unwrap();

        for max_steps in [0, 1] {
            let config = ExecutionConfig {
                paths: crate::symex::PathBudgets {
                    max_steps_per_path: max_steps,
                    ..crate::symex::PathBudgets::default()
                },
                ..ExecutionConfig::default()
            };
            let report = execute(&mut program, &config, &HashMap::new());
            assert_eq!(report.paths.len(), 1);
            assert!(matches!(
                report.paths[0].exit,
                PathExit::BudgetExceeded(BudgetKind::Steps)
            ));
            assert_eq!(report.paths[0].steps, max_steps);
            assert_eq!(program.arena().len(), nodes_before);
        }
    }

    #[test]
    fn unsupported_call_return_unknown_is_distinct_for_each_block_visit() {
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let mut emitter = RtlEmitter::new();
        let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        let _input = emitter.reg(reg);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(1)),
        };
        let mut call = BasicBlock::new(BlockId(1), 0x1010);
        call.terminator = Terminator::Call {
            target: crate::symex::test_cfg_direct(0x9000),
            continuation: Some(crate::symex::test_cfg_block(BlockId(2))),
        };
        let function = complete([entry, call, return_block(2)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let template = program
            .block(SymbolicBlockId::Block(BlockId(1)))
            .unwrap()
            .fresh_values[0]
            .value;

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        let returned: Vec<_> = report
            .paths
            .iter()
            .map(|path| match &path.exit {
                PathExit::Unsupported(UnsupportedReason::Call { continuation, .. }) => {
                    let SymbolicTarget::Block { arguments, .. } = continuation.as_ref() else {
                        panic!("unsupported call did not retain its block continuation");
                    };
                    assert_eq!(arguments.assignments.len(), 1);
                    arguments.assignments[0].argument
                }
                _ => panic!("path did not stop at the call"),
            })
            .collect();
        assert_eq!(returned.len(), 2);
        assert_ne!(returned[0], template);
        assert_ne!(returned[1], template);
        assert_ne!(returned[0], returned[1]);
    }

    #[test]
    fn load_stops_with_a_precise_unsupported_exit() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x4000, 64);
        let request = MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            32,
            8,
            architectura_core::MemoryEndian::Little,
        );
        let _loaded = emitter.load(address, request.clone());
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = return_block(0);
        block.fragments.push(fragment);
        let function = complete([block]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(report.paths.len(), 1);
        assert_eq!(
            report.paths[0].exit,
            PathExit::Unsupported(UnsupportedReason::Load { request })
        );
        assert_eq!(report.stats.unsupported_exits, 1);
    }

    #[test]
    fn exact_byte_memory_loads_known_little_and_big_endian_values() {
        for (endian, bytes) in [
            (MemoryEndian::Little, [0x78, 0x56, 0x34, 0x12]),
            (MemoryEndian::Big, [0x12, 0x34, 0x56, 0x78]),
        ] {
            let eax = architectura_core::RegisterDesc::physical(
                crate::x86::regmap::RAX,
                crate::x86::regmap::ARCH,
                32,
            );
            let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
            let request = exact_memory_request(endian);
            let mut emitter = RtlEmitter::new();
            let address = emitter.imm(0x4000, 64);
            let value = emitter.load(address, request);
            emitter.write_reg(eax, value);
            let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
            let mut block = return_block(0);
            block.fragments.push(fragment);
            let mut program =
                build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();

            let mut memory = ExactByteMemory::new();
            memory
                .insert_bytes(architectura_core::AddrSpace::Data, 64, 0x4000, &bytes)
                .unwrap();
            let context = ExecutionContext::new(
                ExecutionConfig::default(),
                memory,
                UnsupportedIntrinsicPolicy,
                UnsupportedCallPolicy,
                UnsupportedEffectPolicy,
            );
            let report = execute_with_context(&mut program, &context, &HashMap::new());

            assert_eq!(report.paths.len(), 1);
            assert!(matches!(report.paths[0].exit, PathExit::Return { .. }));
            let value = report.paths[0].registers[&rax];
            assert_eq!(
                program.arena().constant_u64(value).unwrap(),
                Some(0x1234_5678),
                "returned expression: {:?}",
                program.arena().node(value).unwrap()
            );
        }
    }

    #[test]
    fn exact_byte_memory_round_trips_a_symbolic_store_and_keeps_unknown_explicit() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let request = exact_memory_request(MemoryEndian::Little);
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x5000, 64);
        let stored = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
        emitter.store(address, stored, request.clone());
        let loaded = emitter.load(address, request.clone());
        emitter.write_reg(eax, loaded);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = return_block(0);
        block.fragments.push(fragment);
        let mut program =
            build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            ExactByteMemory::new(),
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        );
        let report = execute_with_context(&mut program, &context, &HashMap::new());

        assert_eq!(report.paths.len(), 1);
        assert!(matches!(report.paths[0].exit, PathExit::Return { .. }));
        let returned = report.paths[0].registers[&rax];
        assert_eq!(program.arena().bits(returned).unwrap(), 64);
        assert!(program.arena().contains_choice(returned).unwrap());

        let mut missing = RtlEmitter::new();
        let address = missing.imm(0x6000, 64);
        let _ = missing.load(address, request.clone());
        let mut block = return_block(0);
        block
            .fragments
            .push(missing.finish_legacy(ControlEffect::FallThrough));
        let mut program =
            build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();
        let report = execute_with_context(&mut program, &context, &HashMap::new());
        assert_eq!(
            report.paths[0].exit,
            PathExit::Unsupported(UnsupportedReason::Load { request })
        );
    }

    #[test]
    fn exact_memory_state_is_cloned_at_a_symbolic_fork() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let request = exact_memory_request(MemoryEndian::Little);

        let mut branch = RtlEmitter::new();
        let condition = branch.choice(ChoiceTemplate::unspecified().resolve(1));
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry
            .fragments
            .push(branch.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };

        let mut taken_emitter = RtlEmitter::new();
        let address = taken_emitter.imm(0x5100, 64);
        let replacement = taken_emitter.imm(0xaabb_ccdd, 32);
        taken_emitter.store(address, replacement, request.clone());
        let loaded = taken_emitter.load(address, request.clone());
        taken_emitter.write_reg(eax, loaded);
        let mut taken = return_block(1);
        taken
            .fragments
            .push(taken_emitter.finish_legacy(ControlEffect::FallThrough));

        let mut fallthrough_emitter = RtlEmitter::new();
        let address = fallthrough_emitter.imm(0x5100, 64);
        let loaded = fallthrough_emitter.load(address, request);
        fallthrough_emitter.write_reg(eax, loaded);
        let mut fallthrough = return_block(2);
        fallthrough
            .fragments
            .push(fallthrough_emitter.finish_legacy(ControlEffect::FallThrough));

        let mut program = build_symbolic_program(
            &complete([entry, taken, fallthrough]),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        let mut memory = ExactByteMemory::new();
        memory
            .insert_bytes(
                architectura_core::AddrSpace::Data,
                64,
                0x5100,
                &[0x44, 0x33, 0x22, 0x11],
            )
            .unwrap();
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            memory,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        );
        let report = execute_with_context(&mut program, &context, &HashMap::new());

        assert_eq!(report.paths.len(), 2);
        let values: Vec<_> = report
            .paths
            .iter()
            .map(|path| {
                program
                    .arena()
                    .constant_u64(path.registers[&rax])
                    .unwrap()
                    .unwrap()
            })
            .collect();
        assert_eq!(values, [0xaabb_ccdd, 0x1122_3344]);
    }

    fn single_fragment_program(build: impl FnOnce(&mut RtlEmitter)) -> SymbolicProgram {
        let mut emitter = RtlEmitter::new();
        build(&mut emitter);
        let mut block = return_block(0);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap()
    }

    fn exact_context(
        memory: ExactByteMemory,
    ) -> ExecutionContext<
        ExactByteMemory,
        UnsupportedIntrinsicPolicy,
        UnsupportedCallPolicy,
        UnsupportedEffectPolicy,
    > {
        ExecutionContext::new(
            ExecutionConfig::default(),
            memory,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        )
    }

    fn write_probe_events(path: &PathResult) -> Vec<&SymbolicMemoryEvent<ExprId>> {
        path.events
            .iter()
            .filter_map(|event| match event {
                SymbolicExecutionEvent::Memory(
                    memory @ SymbolicMemoryEvent {
                        operation: SymbolicMemoryOperation::WriteProbe { .. },
                        ..
                    },
                ) => Some(memory),
                _ => None,
            })
            .collect()
    }

    /// A permitted probe moves no data: known bytes read back unchanged after it, and a probe of
    /// an unpopulated address creates no bytes there.
    #[test]
    fn exact_byte_memory_permits_a_probe_without_creating_or_changing_bytes() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let request = exact_memory_request(MemoryEndian::Little);
        let mut memory = ExactByteMemory::new();
        memory
            .insert_bytes(
                architectura_core::AddrSpace::Data,
                64,
                0x4000,
                &[0x78, 0x56, 0x34, 0x12],
            )
            .unwrap();
        let context = exact_context(memory);

        let mut program = single_fragment_program(|e| {
            let known = e.imm(0x4000, 64);
            e.probe_write(known, None, request.clone());
            let loaded = e.load(known, request.clone());
            e.write_reg(eax, loaded);
            let unpopulated = e.imm(0x7000, 64);
            e.probe_write(unpopulated, None, request.clone());
        });
        let report = execute_with_context(&mut program, &context, &HashMap::new());
        assert_eq!(report.paths.len(), 1);
        let path = &report.paths[0];
        assert!(
            matches!(path.exit, PathExit::Return { .. }),
            "{:?}",
            path.exit
        );
        assert_eq!(
            program.arena().constant_u64(path.registers[&rax]).unwrap(),
            Some(0x1234_5678)
        );
        let probes = write_probe_events(path);
        assert_eq!(probes.len(), 2);
        for probe in probes {
            assert!(probe.address.is_some());
            assert!(probe.value.is_none() && probe.result.is_none() && probe.status.is_none());
            assert_eq!(probe.outcome, SymbolicEventOutcome::Applied);
            assert_eq!(probe.visibility, EventVisibility::Visible);
            assert!(matches!(
                &probe.operation,
                SymbolicMemoryOperation::WriteProbe { request: actual } if actual.clone() == request
            ));
        }

        let mut program = single_fragment_program(|e| {
            let unpopulated = e.imm(0x7000, 64);
            e.probe_write(unpopulated, None, request.clone());
            let _ = e.load(unpopulated, request.clone());
        });
        let report = execute_with_context(&mut program, &context, &HashMap::new());
        assert_eq!(
            report.paths[0].exit,
            PathExit::Unsupported(UnsupportedReason::Load {
                request: request.clone()
            })
        );
    }

    #[derive(Clone, Copy)]
    struct WriteDenyingMemory;

    impl MemoryPolicy for WriteDenyingMemory {
        type State = ();

        fn initial_state(&self) -> Self::State {}

        fn load(
            &self,
            _arena: &mut ExprArena,
            _state: &mut Self::State,
            _access: MemoryLoad<'_>,
        ) -> Result<MemoryLoadDecision, PolicyError> {
            Ok(MemoryLoadDecision::Unsupported)
        }

        fn store(
            &self,
            _arena: &mut ExprArena,
            _state: &mut Self::State,
            _access: MemoryStore<'_>,
        ) -> Result<MemoryStoreDecision, PolicyError> {
            Ok(MemoryStoreDecision::Fault {
                kind: Some(ROUTE_FAULT),
            })
        }

        fn probe_write(
            &self,
            _arena: &mut ExprArena,
            _state: &Self::State,
            _access: MemoryWriteProbe<'_>,
        ) -> Result<MemoryWriteProbeDecision, PolicyError> {
            Ok(MemoryWriteProbeDecision::Fault {
                kind: Some(ROUTE_FAULT),
            })
        }
    }

    /// A probe the policy denies faults exactly as the equivalent store does, and no later
    /// effect of the fragment is reached.
    #[test]
    fn denied_write_probe_faults_like_the_equivalent_store() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let mut request = exact_memory_request(MemoryEndian::Little);
        request.may_fault = MayFaultPolicy::MayFault;
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            WriteDenyingMemory,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        );
        let mut exits = Vec::new();
        for probe in [false, true] {
            let mut program = single_fragment_program(|e| {
                let address = e.imm(0x5000, 64);
                if probe {
                    e.probe_write(address, None, request.clone());
                } else {
                    let value = e.imm(0x1234, 32);
                    e.store(address, value, request.clone());
                }
                let after = e.imm(0x99, 32);
                e.write_reg(eax, after);
            });
            let report = execute_with_context(&mut program, &context, &HashMap::new());
            assert_eq!(report.paths.len(), 1);
            let path = &report.paths[0];
            assert!(path
                .registers
                .get(&rax)
                .and_then(|value| program.arena().constant_u64(*value).unwrap())
                .is_none_or(|value| value != 0x99));
            let Some(SymbolicExecutionEvent::Memory(event)) = path.events.last() else {
                panic!("the faulting access is the last event: {:?}", path.events);
            };
            assert_eq!(
                event.outcome,
                SymbolicEventOutcome::Fault {
                    kind: Some(ROUTE_FAULT)
                }
            );
            assert_eq!(
                matches!(event.operation, SymbolicMemoryOperation::WriteProbe { .. }),
                probe
            );
            if probe {
                assert!(event.value.is_none());
            }
            exits.push(path.exit.clone());
        }
        assert_eq!(
            exits[0],
            PathExit::Fault {
                kind: Some(ROUTE_FAULT)
            }
        );
        assert_eq!(exits[0], exits[1]);
    }

    /// A guarded probe follows its guard: true probes, false is suppressed only under a contract
    /// that suppresses the access, and an undecided guard is not guessed.
    #[test]
    fn guarded_write_probe_follows_its_guard_policy() {
        let request = exact_memory_request(MemoryEndian::Little).conventional_guarded_store();
        let context = exact_context(ExactByteMemory::new());
        let run = |request: &MemoryAccessRequest, cond: Option<u64>| {
            let mut program = single_fragment_program(|e| {
                let address = e.imm(0x5000, 64);
                let condition = match cond {
                    Some(value) => e.imm(value, 1),
                    None => e.choice(ChoiceTemplate::unspecified().resolve(1)),
                };
                e.probe_write(address, Some(condition), request.clone());
            });
            let report = execute_with_context(&mut program, &context, &HashMap::new());
            assert_eq!(report.paths.len(), 1);
            report.paths.into_iter().next().unwrap()
        };

        let taken = run(&request, Some(1));
        assert!(
            matches!(taken.exit, PathExit::Return { .. }),
            "{:?}",
            taken.exit
        );
        let probes = write_probe_events(&taken);
        assert_eq!(probes.len(), 1);
        assert!(probes[0].condition.is_some() && probes[0].address.is_some());
        assert_eq!(probes[0].outcome, SymbolicEventOutcome::Applied);
        assert_eq!(probes[0].visibility, EventVisibility::Visible);

        let skipped = run(&request, Some(0));
        assert!(
            matches!(skipped.exit, PathExit::Return { .. }),
            "{:?}",
            skipped.exit
        );
        let probes = write_probe_events(&skipped);
        assert_eq!(probes.len(), 1);
        assert_eq!(probes[0].outcome, SymbolicEventOutcome::Suppressed);
        assert_eq!(probes[0].visibility, EventVisibility::AttemptedOnly);

        let undecided = run(&request, None);
        assert_eq!(
            undecided.exit,
            PathExit::Unsupported(UnsupportedReason::WriteProbe {
                request: request.clone()
            })
        );

        let mut unknown_false_effect = request.clone();
        unknown_false_effect.guard = GuardPolicy::Conditional {
            evaluation: GuardEvaluation {
                address: EvaluationStrictness::EvaluatedWhenFalse,
                data: EvaluationStrictness::Unknown,
            },
            false_effect: FalseGuardEffect::Unknown,
            false_load: FalseLoadValue::NotApplicable,
        };
        let unknown = run(&unknown_false_effect, Some(0));
        assert_eq!(
            unknown.exit,
            PathExit::Unsupported(UnsupportedReason::WriteProbe {
                request: unknown_false_effect
            })
        );
    }

    /// A policy that does not model write permission, and a concolic run, never grant a probe.
    #[test]
    fn write_probe_is_unsupported_without_a_permission_model_and_under_concolic_guidance() {
        let request = exact_memory_request(MemoryEndian::Little);
        let build = |e: &mut RtlEmitter| {
            let address = e.imm(0x5000, 64);
            e.probe_write(address, None, request.clone());
        };
        let expected = PathExit::Unsupported(UnsupportedReason::WriteProbe {
            request: request.clone(),
        });

        let mut program = single_fragment_program(build);
        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(report.paths[0].exit, expected);
        assert_eq!(report.stats.unsupported_exits, 1);

        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            FaultingRouteMemory,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        );
        let mut program = single_fragment_program(build);
        let report = execute_with_context(&mut program, &context, &HashMap::new());
        assert_eq!(report.paths[0].exit, expected);
        assert!(matches!(
            write_probe_events(&report.paths[0]).as_slice(),
            [SymbolicMemoryEvent {
                outcome: SymbolicEventOutcome::Unsupported,
                ..
            }]
        ));

        let mut program = single_fragment_program(build);
        let report = execute_concolic(
            &mut program,
            &ExecutionConfig::default(),
            &ConcolicTrace {
                observations: Vec::new(),
            },
            &ConcolicLimits::default(),
            &HashMap::new(),
        )
        .unwrap();
        let path = &report.execution.paths[0];
        assert_eq!(path.exit, expected);
        assert!(report.consumed.is_empty());
        assert!(matches!(
            write_probe_events(path).as_slice(),
            [SymbolicMemoryEvent {
                outcome: SymbolicEventOutcome::Unsupported,
                ..
            }]
        ));
    }

    /// A finished path reports its registers simplified by bitwright, unless simplification is
    /// off.
    #[test]
    fn reported_registers_are_simplified_unless_that_is_off() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let run = |enabled: bool| {
            let mut emitter = RtlEmitter::new();
            let a = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
            let b = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
            let and = emitter.binop(BinOp::And, a, b, 32);
            let or = emitter.binop(BinOp::Or, a, b, 32);
            let sum = emitter.binop(BinOp::Add, and, or, 32);
            emitter.write_reg(eax, sum);
            let mut block = return_block(0);
            block
                .fragments
                .push(emitter.finish_legacy(ControlEffect::FallThrough));
            let mut program =
                build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();
            let config = ExecutionConfig {
                simplification: crate::symex::SimplificationBudgets {
                    enabled,
                    ..crate::symex::SimplificationBudgets::default()
                },
                ..ExecutionConfig::default()
            };
            let report = execute(&mut program, &config, &HashMap::new());
            let arena = program.arena();
            let value = report.paths[0].registers[&rax];
            // The 32-bit write lands zero-extended in the 64-bit parent.
            let value = match arena.view(value).unwrap() {
                ExprView::Zext { value } => value,
                _ => value,
            };
            let ExprView::Binary {
                op: BinOp::Add,
                a,
                b,
            } = arena.view(value).unwrap()
            else {
                panic!("{:?}", arena.view(value));
            };
            [a, b].map(|operand| arena.choice_spec(operand).unwrap().is_some())
        };
        assert_eq!(run(true), [true, true]);
        assert_eq!(run(false), [false, false]);
    }

    /// The output-boundary saturation pass can reduce `a * (b + 1) - a * b` to `a`.
    #[test]
    fn reported_registers_are_searched_when_the_search_has_an_allowance() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let run = |max_saturation_work_per_expression: u64| {
            let mut emitter = RtlEmitter::new();
            let a = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
            let b = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
            let one = emitter.imm(1, 32);
            let b1 = emitter.binop(BinOp::Add, b, one, 32);
            let ab1 = emitter.binop(BinOp::Mul, a, b1, 32);
            let ab = emitter.binop(BinOp::Mul, a, b, 32);
            let cancel = emitter.binop(BinOp::Sub, ab1, ab, 32);
            emitter.write_reg(eax, cancel);
            let mut block = return_block(0);
            block
                .fragments
                .push(emitter.finish_legacy(ControlEffect::FallThrough));
            let mut program =
                build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();
            let config = ExecutionConfig {
                simplification: crate::symex::SimplificationBudgets {
                    // The ordinary simplifier can also perform this cancellation.
                    max_work_per_expression: 0,
                    max_saturation_work_per_expression,
                    ..crate::symex::SimplificationBudgets::default()
                },
                ..ExecutionConfig::default()
            };
            let report = execute(&mut program, &config, &HashMap::new());
            let arena = program.arena();
            let value = report.paths[0].registers[&rax];
            // The 32-bit write lands zero-extended in the 64-bit parent.
            let value = match arena.view(value).unwrap() {
                ExprView::Zext { value } => value,
                _ => value,
            };
            arena.choice_spec(value).unwrap().is_some()
        };
        assert!(run(crate::symex::DEFAULT_SATURATION_WORK));
        assert_eq!(
            ExecutionConfig::STANDARD
                .simplification
                .max_saturation_work_per_expression,
            0
        );
        assert!(!run(0));
    }

    /// A guard the path's constraints decide is decided, though it is not a constant: after
    /// branching on `eax < 16`, a load guarded by `eax >= 32` is suppressed on the taken path
    /// (its address is never materialized) and may run on the other.
    #[test]
    fn a_guard_the_path_decides_suppresses_its_load() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let mut request = exact_memory_request(MemoryEndian::Little).conventional_guarded_load();
        request.may_fault = MayFaultPolicy::Never;

        let mut emitter = RtlEmitter::new();
        let value = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
        emitter.write_reg(eax, value);
        let sixteen = emitter.imm(16, 32);
        let below = emitter.compare(CmpOp::ULt, value, sixteen);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: below,
            }),
            taken: crate::symex::test_cfg_block(BlockId(1)),
            fallthrough: crate::symex::test_cfg_block(BlockId(2)),
        };
        let guarded = |id: u32| {
            let mut emitter = RtlEmitter::new();
            let value = emitter.reg(eax);
            let thirty_two = emitter.imm(32, 32);
            let condition = emitter.compare(CmpOp::UGe, value, thirty_two);
            let address = emitter.choice(keyed_choice(ChoiceScope::ExternallySupplied, 9, 64));
            let loaded = emitter.load_cond(address, condition, request.clone());
            emitter.write_reg(eax, loaded);
            let mut block = return_block(id);
            block
                .fragments
                .push(emitter.finish_legacy(ControlEffect::FallThrough));
            block
        };
        let mut program = build_symbolic_program(
            &complete([entry, guarded(1), guarded(2)]),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            ExactByteMemory::new(),
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        );
        let report = execute_with_context(&mut program, &context, &HashMap::new());

        let visited = |id: u32| {
            report
                .paths
                .iter()
                .find(|path| {
                    path.block_visits
                        .contains_key(&SymbolicBlockId::Block(BlockId(id)))
                })
                .unwrap()
        };
        let taken = visited(1);
        assert!(
            matches!(taken.exit, PathExit::Return { .. }),
            "{:?}",
            taken.exit
        );
        assert!(matches!(
            taken.events.as_slice(),
            [SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                address: None,
                outcome: SymbolicEventOutcome::Suppressed,
                ..
            })]
        ));
        // Undecided there: the load is attempted (and this policy cannot serve it).
        assert!(!visited(2).events.iter().any(|event| matches!(
            event,
            SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                outcome: SymbolicEventOutcome::Suppressed,
                ..
            })
        )));
    }

    #[test]
    fn false_lazy_load_does_not_materialize_its_suppressed_address() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let mut request = exact_memory_request(MemoryEndian::Little).conventional_guarded_load();
        request.may_fault = MayFaultPolicy::Never;
        let mut emitter = RtlEmitter::new();
        let address = emitter.choice(keyed_choice(ChoiceScope::ExternallySupplied, 9, 64));
        let condition = emitter.imm(0, 1);
        let value = emitter.load_cond(address, condition, request);
        emitter.write_reg(eax, value);
        let mut block = return_block(0);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        let mut program =
            build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            ExactByteMemory::new(),
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        );
        let report = execute_with_context(&mut program, &context, &HashMap::new());

        assert!(matches!(report.paths[0].exit, PathExit::Return { .. }));
        assert_eq!(
            program
                .arena()
                .constant_u64(report.paths[0].registers[&rax])
                .unwrap(),
            Some(0)
        );
        assert!(matches!(
            report.paths[0].events.as_slice(),
            [SymbolicExecutionEvent::Memory(SymbolicMemoryEvent {
                operation: SymbolicMemoryOperation::Load { .. },
                address: None,
                condition: Some(_),
                outcome: SymbolicEventOutcome::Suppressed,
                visibility: EventVisibility::AttemptedOnly,
                ..
            })]
        ));
    }

    #[test]
    fn intrinsic_policy_replaces_results_and_rejects_wrong_width_transactionally() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let descriptor = OpaqueIntrinsicSpecRef::pure("symex.echo")
            .materialize_with_limits(&[32], &[32], &ResourceLimits::STANDARD)
            .unwrap();
        let mut emitter = RtlEmitter::new();
        let argument = emitter.imm(0x1234_5678, 32);
        let results = emitter.opaque_intrinsic(descriptor, &[argument]);
        emitter.write_reg(eax, results[0]);
        let mut block = return_block(0);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        let function = complete([block]);

        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            UnsupportedMemoryPolicy,
            EchoIntrinsic,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        );
        let report = execute_with_context(&mut program, &context, &HashMap::new());
        assert!(matches!(report.paths[0].exit, PathExit::Return { .. }));
        assert_eq!(
            program
                .arena()
                .constant_u64(report.paths[0].registers[&rax])
                .unwrap(),
            Some(0x1234_5678)
        );

        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            UnsupportedMemoryPolicy,
            WrongWidthIntrinsic,
            UnsupportedCallPolicy,
            UnsupportedEffectPolicy,
        );
        let report = execute_with_context(&mut program, &context, &HashMap::new());
        assert!(matches!(
            report.paths[0].exit,
            PathExit::PolicyError(PolicyError::ResultWidth {
                domain: PolicyDomain::Intrinsic,
                expected: 32,
                actual: 8,
                ..
            })
        ));
        assert!(report.paths[0].registers.is_empty());
        assert_eq!(report.stats.error_exits, 1);
    }

    #[test]
    fn call_policy_consumes_only_the_injected_target_neutral_summary() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let summary = FixedCallSummary(CallSummary {
            inputs: Default::default(),
            outputs: [rax].into_iter().collect(),
            memory: CallMemoryEffect::None,
            returns: true,
        });
        let mut call = BasicBlock::new(BlockId(0), 0x1000);
        call.terminator = Terminator::Call {
            target: crate::symex::test_cfg_direct(0x9000),
            continuation: Some(crate::symex::test_cfg_block(BlockId(1))),
        };
        let function = complete([call, return_block(1)]);
        let mut program =
            build_symbolic_program_with_calls(&function, &crate::x86::X86_MANIFEST, &summary)
                .unwrap();
        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            UnsupportedMemoryPolicy,
            UnsupportedIntrinsicPolicy,
            ConstantCall,
            UnsupportedEffectPolicy,
        );
        let report = execute_with_context(&mut program, &context, &HashMap::new());

        assert_eq!(report.paths.len(), 1);
        assert!(matches!(report.paths[0].exit, PathExit::Return { .. }));
        assert_eq!(
            program
                .arena()
                .constant_u64(report.paths[0].registers[&rax])
                .unwrap(),
            Some(0x00de_c0de)
        );
    }

    #[test]
    fn every_memory_unsupported_exit_retains_the_exact_request() {
        let ordinary_request = rich_memory_request(GuardPolicy::Unconditional);
        let load_request = guarded_load_request();
        let store_request = guarded_store_request();

        let mut load = RtlEmitter::new();
        let load_address = load.imm(0x4000, 48);
        let _ = load.load(load_address, ordinary_request.clone());

        let mut conditional_load = RtlEmitter::new();
        let conditional_load_address = conditional_load.imm(0x5000, 48);
        let false_predicate = conditional_load.imm(0, 1);
        let _ = conditional_load.load_cond(
            conditional_load_address,
            false_predicate,
            load_request.clone(),
        );

        let mut store = RtlEmitter::new();
        let store_address = store.imm(0x6000, 48);
        let store_value = store.imm_wide(&[0x55aa, 0x8000_0000_0000_0000], 128);
        store.store(store_address, store_value, ordinary_request.clone());

        let mut conditional_store = RtlEmitter::new();
        let conditional_store_address = conditional_store.imm(0x7000, 48);
        let conditional_store_value =
            conditional_store.imm_wide(&[0xaa55, 0x4000_0000_0000_0000], 128);
        let false_predicate = conditional_store.imm(0, 1);
        conditional_store.store_cond(
            conditional_store_address,
            conditional_store_value,
            false_predicate,
            store_request.clone(),
        );

        let cases = [
            (
                load.finish_legacy(ControlEffect::FallThrough),
                UnsupportedReason::Load {
                    request: ordinary_request.clone(),
                },
            ),
            (
                conditional_load.finish_legacy(ControlEffect::FallThrough),
                UnsupportedReason::ConditionalLoad {
                    request: load_request,
                },
            ),
            (
                store.finish_legacy(ControlEffect::FallThrough),
                UnsupportedReason::Store {
                    request: ordinary_request,
                },
            ),
            (
                conditional_store.finish_legacy(ControlEffect::FallThrough),
                UnsupportedReason::ConditionalStore {
                    request: store_request,
                },
            ),
        ];

        for (fragment, expected) in cases {
            let mut block = return_block(0);
            block.fragments.push(fragment);
            let function = complete([block]);
            let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
            let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());

            assert_eq!(report.paths.len(), 1);
            assert_eq!(report.paths[0].exit, PathExit::Unsupported(expected));
            assert_eq!(report.stats.unsupported_exits, 1);
        }
    }

    #[test]
    fn early_fault_wins_before_unreachable_fresh_outputs() {
        let function = complete([return_block(0)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let visit_value = program.arena_mut().fresh_symbol(8).unwrap();
        let load_result = program.arena_mut().fresh_symbol(32).unwrap();
        let address = program.arena_mut().imm(0x4000, 64).unwrap();
        let fault = FaultKind::software("test.early-fault");
        let block = SymbolicBlock {
            id: SymbolicBlockId::Block(BlockId(0)),
            start_address: 0x1000,
            parameters: Vec::new(),
            fresh_values: vec![FreshValue {
                value: visit_value,
                bits: 8,
                reason: FreshReason::Temporary,
            }],
            statements: vec![
                SymbolicStatement::Fault { kind: fault },
                SymbolicStatement::Load {
                    result: load_result,
                    addr: address,
                    request: MemoryAccessRequest::new(
                        architectura_core::AddrSpace::Data,
                        64,
                        32,
                        8,
                        architectura_core::MemoryEndian::Little,
                    ),
                },
            ],
            exceptional: BTreeMap::new(),
            terminal_exceptional: Vec::new(),
            terminator: SymbolicTerminator::Unreachable,
        };
        let nodes_before = program.arena().len();
        program.arena_mut().set_node_budget(nodes_before).unwrap();
        let mut visit = VisitSubstitution {
            replacements: HashMap::new(),
            pending_fresh: HashMap::new(),
            instruction_epochs: HashMap::new(),
        };
        register_fresh_placeholders(&block, &mut visit);
        assert_eq!(visit.pending_fresh.len(), 2);
        assert_eq!(program.arena().len(), nodes_before);

        let context = ExecutionContext::default();
        let mut runner = Runner {
            program: &mut program,
            config: ExecutionConfig::default(),
            report: ExecutionReport::default(),
            path_leaves: 1,
            completed_orders: Vec::new(),
            next_instruction_epoch: 0,
            choices: ExecutionChoices::default(),
            context: &context,
            concolic: None,
        };
        let mut path = PathState {
            order: Vec::new(),
            block: block.id,
            bindings: HashMap::new(),
            initial_registers: None,
            constraints: Vec::new(),
            feasibility: FeasibilityState::default(),
            steps: 0,
            memory_events: 0,
            memory_bytes: 0,
            visits: BTreeMap::new(),
            active_instruction_epochs: HashMap::new(),
            memory: (),
            intrinsics: (),
            calls: (),
            effects: (),
            transaction: None,
            exceptional: Vec::new(),
            events: Vec::new(),
        };
        let mut stack = Vec::new();
        assert!(matches!(
            runner.run_statement(&block.statements[0], &[], &mut path, &mut visit, &mut stack,),
            Ok(StatementAction::Transferred)
        ));
        assert!(stack.is_empty());
        assert_eq!(runner.report.paths.len(), 1);
        assert_eq!(
            runner.report.paths[0].exit,
            PathExit::Unsupported(UnsupportedReason::Fault {
                kind: fault,
                conditional: false,
                trap: None,
            })
        );
        assert_eq!(runner.program.arena().len(), nodes_before);
    }

    #[test]
    fn return_path_retains_substituted_register_state() {
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let mut emitter = RtlEmitter::new();
        let old = emitter.reg(reg);
        let one = emitter.imm(1, reg.bits);
        let next = emitter.binop(BinOp::Add, old, one, reg.bits);
        emitter.write_reg(reg, next);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = return_block(0);
        block.fragments.push(fragment);
        let function = complete([block]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(report.paths.len(), 1);
        let path = &report.paths[0];
        assert!(matches!(path.exit, PathExit::Return { target: None }));
        assert_eq!(path.registers.len(), 1);
        let value = *path.registers.values().next().unwrap();
        assert_eq!(program.arena().bits(value).unwrap(), reg.bits);
        assert!(matches!(
            program.arena().kind(value).unwrap(),
            ExprKind::Binary { op: BinOp::Add, .. }
        ));
    }

    #[test]
    fn requirements_constrain_continuing_paths_and_stop_the_complement() {
        const REASON: &str = "test model needs rsp = 0";
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let run = |predicate: Option<u64>| {
            let mut emitter = RtlEmitter::new();
            let predicate = match predicate {
                Some(value) => emitter.imm(value, 1),
                None => {
                    let old = emitter.reg(reg);
                    let zero = emitter.imm(0, reg.bits);
                    emitter.compare(architectura_core::CmpOp::Eq, old, zero)
                }
            };
            emitter.require(predicate, REASON);
            let one = emitter.imm(1, reg.bits);
            emitter.write_reg(reg, one);
            let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
            let mut block = return_block(0);
            block.fragments.push(fragment);
            let mut program =
                build_symbolic_program(&complete([block]), &crate::x86::X86_MANIFEST).unwrap();
            execute(&mut program, &ExecutionConfig::default(), &HashMap::new())
        };
        let violated = PathExit::Unsupported(UnsupportedReason::Requirement { reason: REASON });

        let report = run(Some(1));
        assert_eq!(report.paths.len(), 1);
        assert!(matches!(report.paths[0].exit, PathExit::Return { .. }));

        let report = run(Some(0));
        assert_eq!(report.paths.len(), 1);
        assert_eq!(report.paths[0].exit, violated);
        assert!(report.paths[0].registers.is_empty());

        // A symbolic predicate is an assumption on the continuing path and a
        // typed stop on its complement; both carry their constraint.
        let report = run(None);
        assert_eq!(report.paths.len(), 2);
        let stopped = report
            .paths
            .iter()
            .find(|path| path.exit == violated)
            .expect("complement stops at the requirement");
        let returned = report
            .paths
            .iter()
            .find(|path| matches!(path.exit, PathExit::Return { .. }))
            .expect("assumed path continues");
        assert_eq!(stopped.constraints.len(), 1);
        assert_eq!(returned.constraints.len(), 1);
        assert_ne!(stopped.constraints, returned.constraints);
    }

    #[test]
    fn eax_write_exports_zero_extended_rax() {
        let eax = architectura_core::RegisterDesc::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
            32,
        );
        let rax = crate::ir::register_view(eax, &crate::x86::X86_MANIFEST.register_file).parent;
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(0x89ab_cdef, 32);
        emitter.write_reg(eax, value);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = return_block(0);
        block.fragments.push(fragment);
        let function = complete([block]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        let value = report.paths[0].registers[&rax];
        assert_eq!(program.arena().bits(value).unwrap(), 64);
        assert_eq!(
            program.arena().constant_u64(value).unwrap(),
            Some(0x89ab_cdef)
        );
    }

    #[test]
    fn choice_inside_a_binding_is_stable_for_each_terminal_use() {
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(reg);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return {
            target: Some(BlockValue { fragment: 0, value }),
        };
        let function = complete([block]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let entry_symbol = match &program.block(SymbolicBlockId::Prologue).unwrap().terminator {
            SymbolicTerminator::Jump(SymbolicTarget::Block { arguments, .. }) => {
                assert_eq!(arguments.assignments.len(), 1);
                arguments.assignments[0].argument
            }
            _ => panic!("prologue did not retain its parameterized entry edge"),
        };
        let bound_choice = program
            .arena_mut()
            .choice(ChoiceTemplate::unspecified().resolve(reg.bits))
            .unwrap();
        let bindings = HashMap::from([(entry_symbol, bound_choice)]);

        let report = execute(&mut program, &ExecutionConfig::default(), &bindings);
        let path = &report.paths[0];
        let returned = match &path.exit {
            PathExit::Return {
                target: Some(value),
            } => *value,
            _ => panic!("path did not return the register value"),
        };
        assert_eq!(path.registers.len(), 1);
        let in_state = *path.registers.values().next().unwrap();
        assert_eq!(returned, bound_choice);
        assert_eq!(in_state, bound_choice);
        assert_eq!(returned, in_state);
        assert!(program.arena().contains_choice(returned).unwrap());
        assert!(program.arena().contains_choice(in_state).unwrap());
    }

    #[test]
    fn symbolic_switch_keeps_default_and_each_case_feasible() {
        let mut emitter = RtlEmitter::new();
        let selector = emitter.choice(ChoiceTemplate::unspecified().resolve(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Switch {
            selector: Some(BlockValue {
                fragment: 0,
                value: selector,
            }),
            cases: vec![
                (
                    crate::symex::test_control_case(1, 8),
                    crate::symex::test_cfg_block(BlockId(1)),
                ),
                (
                    crate::symex::test_control_case(2, 8),
                    crate::symex::test_cfg_block(BlockId(2)),
                ),
            ],
            default: crate::symex::test_cfg_block(BlockId(3)),
        };
        let function = complete([entry, return_block(1), return_block(2), return_block(3)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(report.paths.len(), 3);
        assert_eq!(report.stats.paths_created, 3);
        let default = report
            .paths
            .iter()
            .find(|path| {
                path.block_visits
                    .contains_key(&SymbolicBlockId::Block(BlockId(3)))
            })
            .unwrap();
        assert_eq!(default.constraints.len(), 2);
        assert_eq!(
            report
                .paths
                .iter()
                .filter(|path| path.constraints.len() == 1)
                .count(),
            2
        );
    }

    #[test]
    fn choice_range_prunes_an_impossible_switch_case_without_a_solver() {
        static MIN: [u64; 1] = [3];
        static MAX: [u64; 1] = [5];

        let mut emitter = RtlEmitter::new();
        let selector = emitter.choice(
            ChoiceTemplate::new(
                ChoiceKind::Unspecified,
                ChoiceScope::ProducedValue,
                None,
                ChoiceDomain::UnsignedRange {
                    min: &MIN,
                    max: &MAX,
                },
            )
            .resolve(8),
        );
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Switch {
            selector: Some(BlockValue {
                fragment: 0,
                value: selector,
            }),
            cases: vec![
                (
                    crate::symex::test_control_case(2, 8),
                    crate::symex::test_cfg_block(BlockId(1)),
                ),
                (
                    crate::symex::test_control_case(4, 8),
                    crate::symex::test_cfg_block(BlockId(2)),
                ),
            ],
            default: crate::symex::test_cfg_block(BlockId(3)),
        };
        let function = complete([entry, return_block(1), return_block(2), return_block(3)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(report.paths.len(), 2);
        assert_eq!(report.stats.paths_pruned, 1);
        assert!(report.paths.iter().all(|path| {
            !path
                .block_visits
                .contains_key(&SymbolicBlockId::Block(BlockId(1)))
        }));
    }

    #[test]
    fn exact_wide_switch_case_is_not_narrowed() {
        let mut emitter = RtlEmitter::new();
        let selector = emitter.imm_wide(&[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210], 128);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Switch {
            selector: Some(BlockValue {
                fragment: 0,
                value: selector,
            }),
            cases: vec![(
                architectura_core::ControlCaseConstant::try_new(
                    128,
                    &[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210],
                    &architectura_core::ResourceLimits::STANDARD,
                )
                .unwrap(),
                crate::symex::test_cfg_block(BlockId(1)),
            )],
            default: crate::symex::test_cfg_block(BlockId(2)),
        };
        let function = complete([entry, return_block(1), return_block(2)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(report.paths.len(), 1);
        assert!(report.paths[0]
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(1))));
        assert!(!report.paths[0]
            .block_visits
            .contains_key(&SymbolicBlockId::Block(BlockId(2))));
    }

    #[test]
    fn conditional_trap_forks_and_stop_retains_its_reason() {
        let kind = FaultKind::software("test.conditional-terminal");
        let trap = ControlTrap::new(
            kind,
            TrapPayload::Immediate(
                architectura_core::TrapImmediate::try_new(
                    architectura_core::TrapImmediateRole::Vector,
                    4,
                    8,
                    architectura_core::TrapImmediateSource::Implicit,
                )
                .unwrap(),
            ),
        );
        let mut emitter = RtlEmitter::new();
        let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::ConditionalTrap {
            condition: BlockValue {
                fragment: 0,
                value: condition,
            },
            trap,
            fallthrough: crate::symex::test_cfg_block(BlockId(1)),
        };
        let function = complete([entry, return_block(1)]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let context = ExecutionContext::new(
            ExecutionConfig::default(),
            UnsupportedMemoryPolicy,
            UnsupportedIntrinsicPolicy,
            UnsupportedCallPolicy,
            PassEffects,
        );
        let report = execute_with_context(&mut program, &context, &HashMap::new());
        assert_eq!(report.paths.len(), 2);
        assert!(report
            .paths
            .iter()
            .any(|path| matches!(&path.exit, PathExit::Trap { trap: actual } if *actual == trap)));
        assert!(report
            .paths
            .iter()
            .any(|path| matches!(path.exit, PathExit::Return { target: None })));
        assert!(report.paths.iter().all(|path| path.constraints.len() == 1));

        let mut stopped = BasicBlock::new(BlockId(0), 0x2000);
        stopped.terminator = Terminator::Stop {
            reason: architectura_core::ControlStopReason::Wait,
        };
        let mut program =
            build_symbolic_program(&complete([stopped]), &crate::x86::X86_MANIFEST).unwrap();
        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert_eq!(
            report.paths[0].exit,
            PathExit::Stop {
                reason: architectura_core::ControlStopReason::Wait,
            }
        );
    }

    #[test]
    fn external_direct_target_is_retained_losslessly() {
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.terminator = Terminator::Jump(crate::symex::test_cfg_direct(0xfeed_cafe));
        let function = complete([block]);
        let mut program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();

        let report = execute(&mut program, &ExecutionConfig::default(), &HashMap::new());
        assert!(matches!(
            &report.paths[0].exit,
            PathExit::External {
                target: SymbolicTarget::Direct {
                    va: 0xfeed_cafe,
                    ..
                }
            }
        ));
    }

    #[test]
    fn architectural_state_delta_retains_only_changed_registers() {
        let first = ParentReg {
            id: architectura_core::RegisterId::physical(1, 0),
            bits: 64,
        };
        let second = ParentReg {
            id: architectura_core::RegisterId::physical(2, 0),
            bits: 64,
        };
        let initial = BTreeMap::from([(first, ExprId(1)), (second, ExprId(2))]);
        let final_state = BTreeMap::from([(first, ExprId(3)), (second, ExprId(2))]);
        assert_eq!(
            symbolic_state_delta(Some(&initial), &final_state),
            SymbolicStateDelta::Complete {
                registers: BTreeMap::from([(
                    first,
                    SymbolicRegisterDelta {
                        before: Some(ExprId(1)),
                        after: Some(ExprId(3)),
                    },
                )]),
            }
        );
        assert_eq!(
            symbolic_state_delta(None, &final_state),
            SymbolicStateDelta::Unavailable
        );
    }
}
