use std::collections::BTreeMap;
use std::fmt;

use crate::ir::{
    BlockId, CallSummaryProvider, EdgeArguments, ExceptionalEdge, ExceptionalMemoryState, Function,
    ParentReg, RegisterSsaReplayError, RegisterSsaReplaySink, RegisterState, RegisterValue,
    ReplayCapabilities, SsaTarget, SsaTerminator, TransactionRegionId, UnknownReason,
};
use crate::simplify::{FunctionSimplifyReport, SimplifyContext, SimplifyError};
use architectura_core::{
    ArchManifest, AtomicOp, BinOp, ChoiceBindingError, ChoiceRequest, CmpOp, FaultKind,
    FenceRequest, FidelityReasons, InstructionExecutionGroup, IrEmitter, MemoryAccessRequest,
    MemoryEventContract, ObservableFacets, OpaqueExecutionId, OpaqueIntrinsic,
    OpaqueValidationError, ProgressModel, RegisterDesc, RegisterWritePolicy, ResourceLimits,
    SemanticFidelity, SemanticSite, SemanticSiteRef, SemanticSiteRefinement, TransactionModel,
    UnOp,
};
use smallvec::SmallVec;

use crate::symex::analysis::dependency_slice_with;
use crate::symex::expr::{
    InstructionChoiceGroupId, InstructionChoiceOrigin, InstructionInstanceId,
};
use crate::symex::fidelity::{neutral_exact, opaque};
use crate::symex::{
    ExprArena, ExprError, ExprId, ExpressionAnalysisError, ExpressionAnalysisLimits,
    ExpressionDependencySlice, ExpressionProvenance, SymbolicFidelity, SymbolicOrigin,
    SymbolicProvenance, DEFAULT_NODE_BUDGET,
};

type BuildValue = Result<ExprId, SymbolicBuildError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymbolicBlockId {
    Prologue,
    Block(BlockId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockParameter {
    pub reg: ParentReg,
    pub value: ExprId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FreshReason {
    Temporary,
    RegisterUnknown(UnknownReason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreshValue {
    pub value: ExprId,
    pub bits: u16,
    pub reason: FreshReason,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SymbolicStatement {
    FragmentBoundary {
        block: BlockId,
        fragment: usize,
        instruction_execution: Option<InstructionExecutionGroup>,
        transaction: TransactionModel,
        progress: ProgressModel,
        region: Option<TransactionRegionId>,
        continues_region: bool,
    },
    Load {
        result: ExprId,
        addr: ExprId,
        request: MemoryAccessRequest,
    },
    LoadCond {
        result: ExprId,
        addr: ExprId,
        cond: ExprId,
        request: MemoryAccessRequest,
    },
    Store {
        addr: ExprId,
        value: ExprId,
        request: MemoryAccessRequest,
    },
    StoreCond {
        addr: ExprId,
        value: ExprId,
        cond: ExprId,
        request: MemoryAccessRequest,
    },
    /// A write-permission probe: faults as a store of
    /// `request.data_width_bits` at `addr` would; moves no data.
    ProbeWrite {
        addr: ExprId,
        cond: Option<ExprId>,
        request: MemoryAccessRequest,
    },
    Intrinsic {
        execution: OpaqueExecutionId,
        descriptor: OpaqueIntrinsic,
        args: Vec<ExprId>,
        results: Vec<ExprId>,
    },
    AtomicRmw {
        result: ExprId,
        op: AtomicOp,
        addr: ExprId,
        value: ExprId,
        event: MemoryEventContract<ExprId>,
    },
    AtomicCmpxchg {
        old: ExprId,
        ok: ExprId,
        addr: ExprId,
        expected: ExprId,
        desired: ExprId,
        event: MemoryEventContract<ExprId>,
    },
    LoadExclusive {
        result: ExprId,
        addr: ExprId,
        event: MemoryEventContract<ExprId>,
    },
    StoreExclusive {
        result: ExprId,
        addr: ExprId,
        value: ExprId,
        event: MemoryEventContract<ExprId>,
    },
    Fence {
        request: FenceRequest,
    },
    Fault {
        kind: FaultKind,
    },
    TrapIf {
        cond: ExprId,
        kind: FaultKind,
    },
    /// Explicit modeled-domain assumption. Paths continue under `pred`; the
    /// complementary paths exit as unsupported with `reason`.
    Require {
        pred: ExprId,
        reason: &'static str,
    },
    Commit,
}

/// One explicit exceptional transfer attached to a statement or the terminal
/// event which can raise it. Register arguments already reflect the IR's
/// restartable/progressive checkpoint rule; `memory` retains the independent
/// memory-visibility relation, including permitted subsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolicExceptionalRoute {
    pub edge: ExceptionalEdge,
    pub memory: ExceptionalMemoryState,
    pub target: SymbolicBlockId,
    pub arguments: EdgeArguments<ExprId>,
}

pub type SymbolicTarget = SsaTarget<SymbolicBlockId, ExprId>;
pub type SymbolicTerminator = SsaTerminator<SymbolicBlockId, ExprId>;

#[derive(Clone, Debug)]
pub struct SymbolicBlock {
    pub id: SymbolicBlockId,
    pub start_address: u64,
    pub parameters: Vec<BlockParameter>,
    pub fresh_values: Vec<FreshValue>,
    pub statements: Vec<SymbolicStatement>,
    pub exceptional: BTreeMap<usize, Vec<SymbolicExceptionalRoute>>,
    pub terminal_exceptional: Vec<SymbolicExceptionalRoute>,
    pub terminator: SymbolicTerminator,
}

#[derive(Debug)]
pub struct SymbolicProgram {
    arena: ExprArena,
    fidelity: SymbolicFidelity,
    provenance: SymbolicProvenance,
    entry: SymbolicBlockId,
    blocks: BTreeMap<SymbolicBlockId, SymbolicBlock>,
    fragment_instruction_instances: BTreeMap<(BlockId, usize), InstructionInstanceId>,
}

#[derive(Debug)]
pub struct SimplifiedSymbolicProgram {
    pub program: SymbolicProgram,
    pub simplification: FunctionSimplifyReport,
}

impl SymbolicProgram {
    pub fn arena(&self) -> &ExprArena {
        &self.arena
    }

    pub fn arena_mut(&mut self) -> &mut ExprArena {
        &mut self.arena
    }

    pub fn fidelity(&self) -> &SymbolicFidelity {
        &self.fidelity
    }

    pub fn provenance(&self) -> &SymbolicProvenance {
        &self.provenance
    }

    pub fn expression_provenance(
        &self,
        expression: ExprId,
        limits: &ExpressionAnalysisLimits,
    ) -> Result<ExpressionProvenance, ExpressionAnalysisError> {
        self.provenance.expression(&self.arena, expression, limits)
    }

    /// Slice pure value/event dependencies only. This does not skip effectful
    /// statements or attempt symbolic memory alias analysis.
    pub fn dependency_slice(
        &self,
        roots: &[ExprId],
        limits: &ExpressionAnalysisLimits,
    ) -> Result<ExpressionDependencySlice, ExpressionAnalysisError> {
        dependency_slice_with(&self.arena, roots, limits, |expression| {
            self.provenance
                .extra_dependencies(expression)
                .into_iter()
                .flatten()
                .copied()
        })
    }

    pub fn expression_fidelity(&self, expression: ExprId) -> Result<SemanticFidelity, ExprError> {
        self.fidelity.expression(&self.arena, expression)
    }

    pub(crate) fn propagate_expression_metadata(&mut self, source: ExprId, result: ExprId) {
        if source == result {
            return;
        }
        if let Some(fidelity) = self.fidelity.local(source) {
            self.fidelity.annotate(result, fidelity);
        }
        if let Some(provenance) = self.provenance.local(source) {
            self.provenance.annotate_effective(result, &provenance);
        }
    }

    pub const fn entry(&self) -> SymbolicBlockId {
        self.entry
    }

    pub fn blocks(&self) -> &BTreeMap<SymbolicBlockId, SymbolicBlock> {
        &self.blocks
    }

    pub fn block(&self, id: SymbolicBlockId) -> Option<&SymbolicBlock> {
        self.blocks.get(&id)
    }

    pub(crate) fn fragment_instruction_instance(
        &self,
        block: BlockId,
        fragment: usize,
    ) -> Option<InstructionInstanceId> {
        self.fragment_instruction_instances
            .get(&(block, fragment))
            .copied()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SymbolicBuildError {
    Expression(ExprError),
    InvalidVectorLane {
        lane: u32,
        element_bits: u16,
        vector_bits: u16,
    },
    UnexpectedRegisterAccess(&'static str),
    MissingCurrentBlock,
    DuplicateBlock(SymbolicBlockId),
    DuplicateTerminator(SymbolicBlockId),
    MissingTerminator(SymbolicBlockId),
    DanglingExceptionalRoutes,
    DeferredEmitterFailure,
    InvalidOpaque(OpaqueValidationError),
}

impl fmt::Display for SymbolicBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Expression(error) => {
                write!(f, "symbolic expression construction failed: {error}")
            }
            Self::InvalidVectorLane {
                lane,
                element_bits,
                vector_bits,
            } => write!(
                f,
                "vector lane {lane} of i{element_bits} elements is outside an i{vector_bits} packed value"
            ),
            Self::UnexpectedRegisterAccess(operation) => {
                write!(f, "{operation} escaped executable register-SSA replay")
            }
            Self::MissingCurrentBlock => f.write_str("symbolic emitter has no current block"),
            Self::DuplicateBlock(block) => write!(f, "symbolic block {block:?} was declared twice"),
            Self::DuplicateTerminator(block) => {
                write!(f, "symbolic block {block:?} received two terminators")
            }
            Self::MissingTerminator(block) => {
                write!(f, "symbolic block {block:?} has no terminator")
            }
            Self::DanglingExceptionalRoutes => {
                f.write_str("exceptional routes were not attached to their faulting event")
            }
            Self::DeferredEmitterFailure => {
                f.write_str("an infallible emitter callback previously failed")
            }
            Self::InvalidOpaque(error) => write!(f, "invalid opaque descriptor: {error}"),
        }
    }
}

impl std::error::Error for SymbolicBuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Expression(error) => Some(error),
            Self::InvalidOpaque(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ExprError> for SymbolicBuildError {
    fn from(value: ExprError) -> Self {
        Self::Expression(value)
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum ProgramBuildError {
    Simplify(SimplifyError),
    Replay(RegisterSsaReplayError<SymbolicBuildError>),
    Builder(SymbolicBuildError),
}

impl fmt::Display for ProgramBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Simplify(error) => write!(f, "native IR simplification failed: {error}"),
            Self::Replay(error) => write!(f, "register-SSA replay failed: {error}"),
            Self::Builder(error) => write!(f, "symbolic program finalization failed: {error}"),
        }
    }
}

impl std::error::Error for ProgramBuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Simplify(error) => Some(error),
            Self::Replay(error) => Some(error),
            Self::Builder(error) => Some(error),
        }
    }
}

pub fn build_symbolic_program(
    function: &Function,
    arch: &ArchManifest,
) -> Result<SymbolicProgram, ProgramBuildError> {
    build_symbolic_program_with_budget(function, arch, DEFAULT_NODE_BUDGET)
}

/// Build using caller-supplied, target-neutral call summaries.
///
/// The provider describes architectural register and memory effects only. ABI
/// selection and interprocedural discovery remain caller responsibilities.
pub fn build_symbolic_program_with_calls<P: CallSummaryProvider>(
    function: &Function,
    arch: &ArchManifest,
    calls: &P,
) -> Result<SymbolicProgram, ProgramBuildError> {
    build_symbolic_program_with_calls_and_budget(function, arch, calls, DEFAULT_NODE_BUDGET)
}

pub fn build_simplified_symbolic_program(
    function: &Function,
    arch: &ArchManifest,
    context: &mut SimplifyContext,
) -> Result<SimplifiedSymbolicProgram, ProgramBuildError> {
    build_simplified_symbolic_program_with_budget(function, arch, context, DEFAULT_NODE_BUDGET)
}

pub fn build_simplified_symbolic_program_with_budget(
    function: &Function,
    arch: &ArchManifest,
    context: &mut SimplifyContext,
    node_budget: usize,
) -> Result<SimplifiedSymbolicProgram, ProgramBuildError> {
    let mut function = function.clone();
    let simplification = context
        .simplify_function(&mut function)
        .map_err(ProgramBuildError::Simplify)?;
    let program = build_symbolic_program_with_budget(&function, arch, node_budget)?;
    Ok(SimplifiedSymbolicProgram {
        program,
        simplification,
    })
}

pub fn build_symbolic_program_with_budget(
    function: &Function,
    arch: &ArchManifest,
    node_budget: usize,
) -> Result<SymbolicProgram, ProgramBuildError> {
    let mut builder = SymbolicProgramBuilder::new(node_budget);
    function
        .replay_register_ssa(arch, &mut builder)
        .map_err(ProgramBuildError::Replay)?;
    builder.into_program().map_err(ProgramBuildError::Builder)
}

pub fn build_symbolic_program_with_calls_and_budget<P: CallSummaryProvider>(
    function: &Function,
    arch: &ArchManifest,
    calls: &P,
    node_budget: usize,
) -> Result<SymbolicProgram, ProgramBuildError> {
    let mut builder = SymbolicProgramBuilder::new(node_budget);
    function
        .replay_register_ssa_with_calls(arch, &mut builder, calls)
        .map_err(ProgramBuildError::Replay)?;
    builder.into_program().map_err(ProgramBuildError::Builder)
}

#[derive(Debug)]
struct PendingBlock {
    start_address: u64,
    parameters: Vec<BlockParameter>,
    fresh_values: Vec<FreshValue>,
    statements: Vec<SymbolicStatement>,
    exceptional: BTreeMap<usize, Vec<SymbolicExceptionalRoute>>,
    terminal_exceptional: Vec<SymbolicExceptionalRoute>,
    terminator: Option<SymbolicTerminator>,
}

#[derive(Clone, Copy, Debug)]
struct FragmentMetadata {
    instruction_execution: Option<InstructionExecutionGroup>,
    transaction: TransactionModel,
    progress: ProgressModel,
    region: Option<TransactionRegionId>,
    continues_region: bool,
}

struct SymbolicProgramBuilder {
    arena: ExprArena,
    fidelity: SymbolicFidelity,
    provenance: SymbolicProvenance,
    current_fidelity: SemanticFidelity,
    current_site: Option<SemanticSite>,
    site_stack: Vec<Option<SemanticSite>>,
    terminal_site: Option<SemanticSite>,
    blocks: BTreeMap<SymbolicBlockId, PendingBlock>,
    entry: Option<SymbolicBlockId>,
    current: Option<SymbolicBlockId>,
    deferred: Option<SymbolicBuildError>,
    finished: bool,
    next_opaque_execution: u32,
    next_instruction_instance: u64,
    pending_instruction_instance: Option<InstructionInstanceId>,
    current_instruction_origin: Option<InstructionChoiceOrigin>,
    instruction_choice_requests:
        BTreeMap<(InstructionChoiceGroupId, architectura_core::ChoiceKey), ChoiceRequest>,
    persistent_choice_requests:
        BTreeMap<(architectura_core::ChoiceScope, architectura_core::ChoiceKey), ChoiceRequest>,
    fragment_metadata: BTreeMap<(BlockId, usize), FragmentMetadata>,
    fragment_instruction_instances: BTreeMap<(BlockId, usize), InstructionInstanceId>,
    pending_exceptional: Vec<SymbolicExceptionalRoute>,
}

impl SymbolicProgramBuilder {
    fn new(node_budget: usize) -> Self {
        Self {
            arena: ExprArena::new(node_budget),
            fidelity: SymbolicFidelity::default(),
            provenance: SymbolicProvenance::default(),
            current_fidelity: neutral_exact(ObservableFacets::NONE),
            current_site: None,
            site_stack: Vec::new(),
            terminal_site: None,
            blocks: BTreeMap::new(),
            entry: None,
            current: None,
            deferred: None,
            finished: false,
            next_opaque_execution: 0,
            next_instruction_instance: 0,
            pending_instruction_instance: None,
            current_instruction_origin: None,
            instruction_choice_requests: BTreeMap::new(),
            persistent_choice_requests: BTreeMap::new(),
            fragment_metadata: BTreeMap::new(),
            fragment_instruction_instances: BTreeMap::new(),
            pending_exceptional: Vec::new(),
        }
    }

    fn insert_block(
        &mut self,
        id: SymbolicBlockId,
        start_address: u64,
    ) -> Result<(), SymbolicBuildError> {
        if self
            .blocks
            .insert(
                id,
                PendingBlock {
                    start_address,
                    parameters: Vec::new(),
                    fresh_values: Vec::new(),
                    statements: Vec::new(),
                    exceptional: BTreeMap::new(),
                    terminal_exceptional: Vec::new(),
                    terminator: None,
                },
            )
            .is_some()
        {
            return Err(SymbolicBuildError::DuplicateBlock(id));
        }
        Ok(())
    }

    fn record(&mut self, statement: SymbolicStatement) {
        let exceptional = std::mem::take(&mut self.pending_exceptional);
        let result = self
            .current
            .and_then(|id| self.blocks.get_mut(&id))
            .ok_or(SymbolicBuildError::MissingCurrentBlock)
            .map(|block| {
                let statement_index = block.statements.len();
                block.statements.push(statement);
                if !exceptional.is_empty() {
                    block.exceptional.insert(statement_index, exceptional);
                }
            });
        if let Err(error) = result {
            self.defer(error);
        }
    }

    fn defer(&mut self, error: SymbolicBuildError) {
        if self.deferred.is_none() {
            self.deferred = Some(error);
        }
    }

    fn allocate_instruction_instance(
        &mut self,
    ) -> Result<InstructionInstanceId, SymbolicBuildError> {
        let instance = InstructionInstanceId(self.next_instruction_instance);
        self.next_instruction_instance = self
            .next_instruction_instance
            .checked_add(1)
            .ok_or(SymbolicBuildError::Expression(ExprError::IdSpaceExhausted))?;
        Ok(instance)
    }

    fn activate_instruction_execution(
        &mut self,
        explicit: Option<InstructionExecutionGroup>,
    ) -> Result<(), SymbolicBuildError> {
        let instance = match self.pending_instruction_instance.take() {
            Some(instance) => instance,
            None => self.allocate_instruction_instance()?,
        };
        let group = explicit.map_or(InstructionChoiceGroupId::Standalone(instance), |group| {
            InstructionChoiceGroupId::Explicit(group.id())
        });
        self.current_instruction_origin = Some(InstructionChoiceOrigin { instance, group });
        Ok(())
    }

    fn register_keyed_choice_request(
        &mut self,
        request: ChoiceRequest,
    ) -> Result<Option<InstructionChoiceOrigin>, ExprError> {
        request
            .validate()
            .map_err(|error| ExprError::InvalidChoice { error })?;
        if request.scope == architectura_core::ChoiceScope::InstructionExecution {
            let origin = self
                .current_instruction_origin
                .ok_or(ExprError::UnboundChoiceScope {
                    scope: request.scope,
                    key: request.correlation,
                })?;
            let key = request
                .correlation
                .expect("a validated instruction-scoped choice has a key");
            if let Some(existing) = self
                .instruction_choice_requests
                .get(&(origin.group, key))
                .copied()
            {
                if existing != request {
                    return Err(ExprError::IncompatibleChoiceCorrelation {
                        scope: request.scope,
                        key,
                        existing: Box::new(existing),
                        requested: Box::new(request),
                    });
                }
            } else {
                self.instruction_choice_requests
                    .insert((origin.group, key), request);
            }
            return Ok(Some(origin));
        }
        if matches!(
            request.scope,
            architectura_core::ChoiceScope::ExecutionSession
                | architectura_core::ChoiceScope::MachineProfile
                | architectura_core::ChoiceScope::ExternallySupplied
        ) {
            let key = request
                .correlation
                .expect("a validated persistent choice has a key");
            if let Some(existing) = self
                .persistent_choice_requests
                .get(&(request.scope, key))
                .copied()
            {
                if existing != request {
                    return Err(ExprError::IncompatibleChoiceCorrelation {
                        scope: request.scope,
                        key,
                        existing: Box::new(existing),
                        requested: Box::new(request),
                    });
                }
            } else {
                self.persistent_choice_requests
                    .insert((request.scope, key), request);
            }
        }
        Ok(None)
    }

    fn values(&self, values: &[BuildValue]) -> Result<Vec<ExprId>, SymbolicBuildError> {
        values.iter().cloned().collect()
    }

    fn track(
        &mut self,
        value: BuildValue,
        local: SemanticFidelity,
        dependencies: impl IntoIterator<Item = ExprId>,
    ) -> BuildValue {
        match value {
            Ok(value) => {
                let dependencies: Vec<_> = dependencies.into_iter().collect();
                self.fidelity
                    .annotate(value, self.current_fidelity.dependency_join(local));
                self.fidelity
                    .add_dependencies(value, dependencies.iter().copied());
                self.provenance
                    .add_dependencies(value, dependencies.iter().copied());
                if let Some(site) = &self.current_site {
                    self.provenance
                        .annotate(value, SymbolicOrigin::SemanticSite(site.clone()));
                }
                Ok(value)
            }
            Err(error) => Err(error),
        }
    }

    fn track_exact(
        &mut self,
        value: BuildValue,
        dependencies: impl IntoIterator<Item = ExprId>,
    ) -> BuildValue {
        self.track(value, neutral_exact(ObservableFacets::NONE), dependencies)
    }

    fn fresh_result(&mut self, bits: u16) -> BuildValue {
        self.arena.fresh_symbol(bits).map_err(Into::into)
    }

    fn fresh_for_visit(&mut self, bits: u16, reason: FreshReason) -> BuildValue {
        let value = self
            .arena
            .fresh_symbol(bits)
            .map_err(SymbolicBuildError::from)?;
        let current = self
            .current
            .ok_or(SymbolicBuildError::MissingCurrentBlock)?;
        self.blocks
            .get_mut(&current)
            .ok_or(SymbolicBuildError::MissingCurrentBlock)?
            .fresh_values
            .push(FreshValue {
                value,
                bits,
                reason,
            });
        Ok(value)
    }

    fn into_program(mut self) -> Result<SymbolicProgram, SymbolicBuildError> {
        if let Some(error) = self.deferred.take() {
            return Err(error);
        }
        if !self.finished {
            return Err(SymbolicBuildError::DeferredEmitterFailure);
        }
        if !self.pending_exceptional.is_empty() {
            return Err(SymbolicBuildError::DanglingExceptionalRoutes);
        }
        let entry = self.entry.ok_or(SymbolicBuildError::MissingCurrentBlock)?;
        let mut blocks = BTreeMap::new();
        for (id, pending) in self.blocks {
            let terminator = pending
                .terminator
                .ok_or(SymbolicBuildError::MissingTerminator(id))?;
            blocks.insert(
                id,
                SymbolicBlock {
                    id,
                    start_address: pending.start_address,
                    parameters: pending.parameters,
                    fresh_values: pending.fresh_values,
                    statements: pending.statements,
                    exceptional: pending.exceptional,
                    terminal_exceptional: pending.terminal_exceptional,
                    terminator,
                },
            );
        }
        Ok(SymbolicProgram {
            arena: self.arena,
            fidelity: self.fidelity,
            provenance: self.provenance,
            entry,
            blocks,
            fragment_instruction_instances: self.fragment_instruction_instances,
        })
    }
}

fn checked_vector_lane_range(
    lane: u32,
    element_bits: u16,
    vector_bits: u16,
) -> Result<(u16, u16), SymbolicBuildError> {
    let start = lane.checked_mul(u32::from(element_bits));
    let end = start.and_then(|start| start.checked_add(u32::from(element_bits)));
    if element_bits == 0 || end.is_none_or(|end| end > u32::from(vector_bits)) {
        return Err(SymbolicBuildError::InvalidVectorLane {
            lane,
            element_bits,
            vector_bits,
        });
    }
    Ok((
        u16::try_from(start.expect("a fitting lane has a start")).expect("start fits vector width"),
        u16::try_from(end.expect("a fitting lane has an end")).expect("end fits vector width"),
    ))
}

impl IrEmitter for SymbolicProgramBuilder {
    fn preflight_guest_atomicity(
        &self,
        _policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), architectura_core::BackendCapabilityError> {
        // Typed requests are retained for dispatch to the execution policy.
        Ok(())
    }
    type Value = BuildValue;

    fn predeclare_persistent_choices(
        &mut self,
        _requests: &[ChoiceRequest],
    ) -> Result<(), ChoiceBindingError> {
        // The symbolic program retains persistent identity and validates full
        // request compatibility independently of path materialization.
        Ok(())
    }

    fn begin_instruction(&mut self) {
        if let Err(error) = self.activate_instruction_execution(None) {
            self.defer(error);
        }
    }

    fn enter_instruction_execution(&mut self, group: InstructionExecutionGroup) {
        if let Err(error) = self.activate_instruction_execution(Some(group)) {
            self.defer(error);
        }
    }

    fn predeclare_instruction_execution_choices(&mut self, requests: &[ChoiceRequest]) {
        for &request in requests {
            if let Err(error) = self.register_keyed_choice_request(request) {
                self.defer(SymbolicBuildError::Expression(error));
                break;
            }
        }
    }

    fn set_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
        self.current_site = site.map(SemanticSiteRef::to_owned);
        self.site_stack.clear();
    }

    fn push_semantic_site_refinement(&mut self, refinement: SemanticSiteRefinement) {
        self.site_stack.push(self.current_site.clone());
        let Some(site) = &self.current_site else {
            return;
        };
        match site.try_refine(refinement, &ResourceLimits::STANDARD) {
            Ok(refined) => self.current_site = Some(refined),
            Err(_) => self.defer(SymbolicBuildError::DeferredEmitterFailure),
        }
    }

    fn pop_semantic_site_refinement(&mut self) {
        if let Some(site) = self.site_stack.pop() {
            self.current_site = site;
        }
    }

    fn set_terminal_semantic_site(&mut self, site: Option<SemanticSiteRef<'_>>) {
        self.terminal_site = site.map(SemanticSiteRef::to_owned);
    }

    fn preserves_guarded_faults(&self) -> bool {
        true
    }

    fn set_semantic_fidelity(&mut self, fidelity: SemanticFidelity) {
        self.current_fidelity = fidelity;
    }

    fn temp(&mut self, bits: u16) -> Self::Value {
        let value = self.fresh_for_visit(bits, FreshReason::Temporary);
        self.track(
            value,
            opaque(
                ObservableFacets::EXTERNAL,
                FidelityReasons::OPAQUE_PRIMITIVE,
            ),
            [],
        )
    }

    fn choice(&mut self, request: ChoiceRequest) -> Self::Value {
        let value = (|| {
            let instruction_origin = self.register_keyed_choice_request(request)?;
            let value = self.arena.choice(request)?;
            if let Some(origin) = instruction_origin {
                self.arena.bind_instruction_choice_origin(value, origin)?;
            }
            Ok::<_, ExprError>(value)
        })();
        if let Err(error) = &value {
            // Choice nodes can be dead or path-exclusive. Retain construction
            // failures independently of whether a later value consumes them.
            self.defer(SymbolicBuildError::Expression(error.clone()));
        }
        let value = value.map_err(Into::into);
        self.track_exact(value, [])
    }

    fn imm(&mut self, value: u64, bits: u16) -> Self::Value {
        let value = self.arena.imm(value, bits).map_err(Into::into);
        self.track_exact(value, [])
    }

    fn imm_wide(&mut self, limbs: &[u64], bits: u16) -> Self::Value {
        let value = self.arena.constant(limbs, bits).map_err(Into::into);
        self.track_exact(value, [])
    }

    fn reg(&mut self, reg: RegisterDesc) -> Self::Value {
        let value = self
            .arena
            .named_symbol(format!("entry.{:?}.{}", reg.id, reg.bits), reg.bits)
            .map_err(Into::into);
        let value = self.track_exact(value, []);
        if let Ok(expression) = &value {
            self.provenance.annotate(
                *expression,
                SymbolicOrigin::ArchitecturalInput {
                    register: reg.id,
                    bits: reg.bits,
                },
            );
        }
        value
    }

    fn binop(&mut self, op: BinOp, a: Self::Value, b: Self::Value, bits: u16) -> Self::Value {
        let (a, b) = (a?, b?);
        let value = self
            .arena
            .binop(op, a, b, bits)
            .map_err(SymbolicBuildError::from);
        self.track_exact(value, [a, b])
    }

    fn unop(&mut self, op: UnOp, a: Self::Value, bits: u16) -> Self::Value {
        let a = a?;
        let value = self
            .arena
            .unop(op, a, bits)
            .map_err(SymbolicBuildError::from);
        self.track_exact(value, [a])
    }

    fn compare(&mut self, op: CmpOp, a: Self::Value, b: Self::Value) -> Self::Value {
        let (a, b) = (a?, b?);
        let value = self
            .arena
            .compare(op, a, b)
            .map_err(SymbolicBuildError::from);
        self.track_exact(value, [a, b])
    }

    fn zext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
        let input = value?;
        let value = self
            .arena
            .zext(input, to_bits)
            .map_err(SymbolicBuildError::from);
        self.track_exact(value, [input])
    }

    fn sext(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
        let input = value?;
        let value = self
            .arena
            .sext(input, to_bits)
            .map_err(SymbolicBuildError::from);
        self.track_exact(value, [input])
    }

    fn trunc(&mut self, value: Self::Value, to_bits: u16) -> Self::Value {
        let input = value?;
        let value = self
            .arena
            .trunc(input, to_bits)
            .map_err(SymbolicBuildError::from);
        self.track_exact(value, [input])
    }

    fn extract_element(
        &mut self,
        vector: Self::Value,
        lane: u32,
        element_bits: u16,
    ) -> Self::Value {
        let vector = vector?;
        let vector_bits = self.arena.bits(vector)?;
        let (offset, _) = checked_vector_lane_range(lane, element_bits, vector_bits)?;

        let shifted = if offset == 0 {
            Ok(vector)
        } else {
            let count = self.imm(u64::from(offset), vector_bits);
            self.binop(BinOp::LShr, Ok(vector), count, vector_bits)
        };
        if element_bits == vector_bits {
            shifted
        } else {
            self.trunc(shifted, element_bits)
        }
    }

    fn insert_element(
        &mut self,
        vector: Self::Value,
        element: Self::Value,
        lane: u32,
        total_bits: u16,
    ) -> Self::Value {
        let (vector, element) = (vector?, element?);
        let vector_bits = self.arena.bits(vector)?;
        if vector_bits != total_bits {
            return Err(ExprError::WidthMismatch {
                context: "vector insert packed input",
                expected: total_bits,
                actual: vector_bits,
            }
            .into());
        }
        let element_bits = self.arena.bits(element)?;
        let (offset, end) = checked_vector_lane_range(lane, element_bits, total_bits)?;

        // Keep the packed input as an explicit dependency even when the lane
        // covers the whole result. Besides matching neutral-IR inputs, this
        // preserves choice and partial-operation definedness metadata.
        let limb_count = usize::from(total_bits).div_ceil(64);
        let mut clear_mask = vec![u64::MAX; limb_count];
        if !total_bits.is_multiple_of(64) {
            clear_mask[limb_count - 1] = (1_u64 << (total_bits % 64)) - 1;
        }
        for bit in offset..end {
            clear_mask[usize::from(bit / 64)] &= !(1_u64 << (bit % 64));
        }
        let clear_mask = self.imm_wide(&clear_mask, total_bits);
        let packed = self.binop(BinOp::And, Ok(vector), clear_mask, total_bits);

        let element = if element_bits == total_bits {
            Ok(element)
        } else {
            self.zext(Ok(element), total_bits)
        };
        let element = if offset == 0 {
            element
        } else {
            let count = self.imm(u64::from(offset), total_bits);
            self.binop(BinOp::Shl, element, count, total_bits)
        };
        self.binop(BinOp::Or, packed, element, total_bits)
    }

    fn load(&mut self, addr: Self::Value, request: MemoryAccessRequest) -> Self::Value {
        let addr = addr?;
        let result = self.fresh_result(request.data_width_bits)?;
        self.record(SymbolicStatement::Load {
            result,
            addr,
            request,
        });
        self.track(
            Ok(result),
            opaque(ObservableFacets::MEMORY, FidelityReasons::EXTERNAL_SUMMARY),
            [addr],
        )
    }

    fn load_cond(
        &mut self,
        addr: Self::Value,
        cond: Self::Value,
        request: MemoryAccessRequest,
    ) -> Self::Value {
        let (addr, cond) = (addr?, cond?);
        let result = self.fresh_result(request.data_width_bits)?;
        self.record(SymbolicStatement::LoadCond {
            result,
            addr,
            cond,
            request,
        });
        self.track(
            Ok(result),
            opaque(ObservableFacets::MEMORY, FidelityReasons::EXTERNAL_SUMMARY),
            [addr, cond],
        )
    }

    fn store(&mut self, addr: Self::Value, value: Self::Value, request: MemoryAccessRequest) {
        match (addr, value) {
            (Ok(addr), Ok(value)) => self.record(SymbolicStatement::Store {
                addr,
                value,
                request,
            }),
            (Err(error), _) | (_, Err(error)) => self.defer(error),
        }
    }

    fn store_cond(
        &mut self,
        addr: Self::Value,
        value: Self::Value,
        cond: Self::Value,
        request: MemoryAccessRequest,
    ) {
        match (addr, value, cond) {
            (Ok(addr), Ok(value), Ok(cond)) => {
                self.record(SymbolicStatement::StoreCond {
                    addr,
                    value,
                    cond,
                    request,
                });
            }
            (Err(error), _, _) | (_, Err(error), _) | (_, _, Err(error)) => self.defer(error),
        }
    }

    fn probe_write(
        &mut self,
        addr: Self::Value,
        cond: Option<Self::Value>,
        request: MemoryAccessRequest,
    ) {
        let addr = match addr {
            Ok(addr) => addr,
            Err(error) => return self.defer(error),
        };
        let cond = match cond.transpose() {
            Ok(cond) => cond,
            Err(error) => return self.defer(error),
        };
        self.record(SymbolicStatement::ProbeWrite {
            addr,
            cond,
            request,
        });
    }

    fn atomic_rmw(
        &mut self,
        op: AtomicOp,
        addr: Self::Value,
        value: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> Self::Value {
        let (addr, value) = (addr?, value?);
        let event = event.try_map_inputs(|input| input)?;
        let result = self.fresh_result(event.request().data_width_bits)?;
        let mut dependencies = vec![addr, value];
        dependencies.extend(memory_event_dependencies(&event));
        self.record(SymbolicStatement::AtomicRmw {
            result,
            op,
            addr,
            value,
            event,
        });
        self.track(
            Ok(result),
            opaque(ObservableFacets::MEMORY, FidelityReasons::EXTERNAL_SUMMARY),
            dependencies,
        )
    }

    fn atomic_cmpxchg(
        &mut self,
        addr: Self::Value,
        expected: Self::Value,
        desired: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> (Self::Value, Self::Value) {
        let built = (|| {
            let (addr, expected, desired) = (addr?, expected?, desired?);
            let event = event.try_map_inputs(|input| input)?;
            let old = self.fresh_result(event.request().data_width_bits)?;
            let ok = self.fresh_result(1)?;
            let mut dependencies = vec![addr, expected, desired];
            dependencies.extend(memory_event_dependencies(&event));
            self.record(SymbolicStatement::AtomicCmpxchg {
                old,
                ok,
                addr,
                expected,
                desired,
                event,
            });
            let old = self.track(
                Ok(old),
                opaque(ObservableFacets::MEMORY, FidelityReasons::EXTERNAL_SUMMARY),
                dependencies.iter().copied(),
            )?;
            let ok = self.track(
                Ok(ok),
                opaque(ObservableFacets::MEMORY, FidelityReasons::EXTERNAL_SUMMARY),
                dependencies,
            )?;
            Ok::<_, SymbolicBuildError>((old, ok))
        })();
        match built {
            Ok((old, ok)) => (Ok(old), Ok(ok)),
            Err(error) => {
                self.defer(error.clone());
                (Err(error.clone()), Err(error))
            }
        }
    }

    fn load_exclusive(
        &mut self,
        addr: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> Self::Value {
        let addr = addr?;
        let event = event.try_map_inputs(|input| input)?;
        let result = self.fresh_result(event.request().data_width_bits)?;
        let mut dependencies = vec![addr];
        dependencies.extend(memory_event_dependencies(&event));
        self.record(SymbolicStatement::LoadExclusive {
            result,
            addr,
            event,
        });
        self.track(
            Ok(result),
            opaque(ObservableFacets::MEMORY, FidelityReasons::EXTERNAL_SUMMARY),
            dependencies,
        )
    }

    fn store_exclusive(
        &mut self,
        addr: Self::Value,
        value: Self::Value,
        event: MemoryEventContract<Self::Value>,
    ) -> Self::Value {
        let (addr, value) = (addr?, value?);
        let event = event.try_map_inputs(|input| input)?;
        let result = self.fresh_result(1)?;
        let mut dependencies = vec![addr, value];
        dependencies.extend(memory_event_dependencies(&event));
        self.record(SymbolicStatement::StoreExclusive {
            result,
            addr,
            value,
            event,
        });
        self.track(
            Ok(result),
            opaque(ObservableFacets::MEMORY, FidelityReasons::EXTERNAL_SUMMARY),
            dependencies,
        )
    }

    fn fence(&mut self, request: FenceRequest) {
        self.record(SymbolicStatement::Fence { request });
    }

    fn write_reg(&mut self, _reg: RegisterDesc, _value: Self::Value) {
        self.defer(SymbolicBuildError::UnexpectedRegisterAccess(
            "register write",
        ));
    }

    fn write_reg_with_policy(
        &mut self,
        _reg: RegisterDesc,
        _value: Self::Value,
        _policy: RegisterWritePolicy,
    ) {
        self.defer(SymbolicBuildError::UnexpectedRegisterAccess(
            "register write",
        ));
    }

    fn select(
        &mut self,
        cond: Self::Value,
        if_true: Self::Value,
        if_false: Self::Value,
    ) -> Self::Value {
        let (cond, if_true, if_false) = (cond?, if_true?, if_false?);
        let value = self
            .arena
            .select(cond, if_true, if_false)
            .map_err(SymbolicBuildError::from);
        self.track_exact(value, [cond, if_true, if_false])
    }

    fn opaque_intrinsic(
        &mut self,
        descriptor: OpaqueIntrinsic,
        args: &[Self::Value],
    ) -> SmallVec<[Self::Value; 4]> {
        if let Err(error) = descriptor.validate(args.len()) {
            let error = SymbolicBuildError::InvalidOpaque(error);
            self.defer(error.clone());
            return descriptor
                .outputs
                .iter()
                .map(|_| Err(error.clone()))
                .collect();
        }
        let args = match self.values(args) {
            Ok(args) => args,
            Err(error) => {
                self.defer(error.clone());
                return descriptor
                    .outputs
                    .iter()
                    .map(|_| Err(error.clone()))
                    .collect();
            }
        };
        let dependencies = args.clone();
        let execution = OpaqueExecutionId(self.next_opaque_execution);
        let Some(next_execution) = self.next_opaque_execution.checked_add(1) else {
            let error = SymbolicBuildError::DeferredEmitterFailure;
            self.defer(error.clone());
            return descriptor
                .outputs
                .iter()
                .map(|_| Err(error.clone()))
                .collect();
        };
        let mut outputs = Vec::with_capacity(descriptor.outputs.len());
        for output in &descriptor.outputs {
            match self.fresh_result(output.bits) {
                Ok(value) => outputs.push(value),
                Err(error) => {
                    self.defer(error.clone());
                    return descriptor
                        .outputs
                        .iter()
                        .map(|_| Err(error.clone()))
                        .collect();
                }
            }
        }
        self.next_opaque_execution = next_execution;
        self.record(SymbolicStatement::Intrinsic {
            execution,
            args,
            results: outputs.clone(),
            descriptor: descriptor.clone(),
        });
        outputs
            .into_iter()
            .map(|output| {
                self.track(
                    Ok(output),
                    descriptor.fidelity,
                    dependencies.iter().copied(),
                )
            })
            .collect()
    }

    fn fault(&mut self, kind: FaultKind) {
        self.record(SymbolicStatement::Fault { kind });
    }

    fn trap_if(&mut self, cond: Self::Value, kind: FaultKind) {
        match cond {
            Ok(cond) => self.record(SymbolicStatement::TrapIf { cond, kind }),
            Err(error) => self.defer(error),
        }
    }

    fn preserves_requirements(&self) -> bool {
        true
    }

    fn require(&mut self, pred: Self::Value, reason: &'static str) {
        match pred {
            Ok(pred) => self.record(SymbolicStatement::Require { pred, reason }),
            Err(error) => self.defer(error),
        }
    }

    fn set_transaction_model(&mut self, _model: TransactionModel) {}

    fn set_progress_model(&mut self, _model: ProgressModel) {}

    fn commit_effects(&mut self) {
        self.record(SymbolicStatement::Commit);
    }
}

fn memory_event_dependencies(event: &MemoryEventContract<ExprId>) -> Vec<ExprId> {
    let inputs = event.inputs();
    [
        inputs.predicate,
        inputs.dynamic_transfer_mask,
        inputs.false_data_passthrough,
        inputs.false_status_passthrough,
    ]
    .into_iter()
    .flatten()
    .collect()
}

impl RegisterSsaReplaySink for SymbolicProgramBuilder {
    type Block = SymbolicBlockId;
    type Error = SymbolicBuildError;

    fn replay_capabilities(&self) -> ReplayCapabilities {
        ReplayCapabilities {
            instruction_execution_choice_groups: true,
            context_cloned_blocks: true,
            exceptional_control: true,
            cross_fragment_transactions: true,
            progressive_exceptional_state: true,
            permitted_memory_subset_exceptional_state: true,
            unknown_nonfaulting_memory_exceptional_state: true,
            unknown_register_exceptional_state: true,
            canonical_prefix_progress: true,
        }
    }

    fn preflight(
        &mut self,
        function: &Function,
        _registers: &[ParentReg],
    ) -> Result<(), Self::Error> {
        // Build the complete metadata snapshot locally. If a future validation
        // check rejects a shape, no partially populated builder state escapes
        // this preflight boundary.
        let mut metadata = BTreeMap::new();
        for (&block_id, block) in function.blocks() {
            let mut prior_region = None;
            for (fragment_index, fragment) in block.fragments.iter().enumerate() {
                let continues_region = fragment.transaction_region.is_some()
                    && fragment.transaction_region == prior_region;
                metadata.insert(
                    (block_id, fragment_index),
                    FragmentMetadata {
                        instruction_execution: fragment.instruction_execution_group(),
                        transaction: fragment.transaction,
                        progress: fragment.progress,
                        region: fragment.transaction_region,
                        continues_region,
                    },
                );
                prior_region = fragment.transaction_region;
            }
        }
        self.fragment_metadata = metadata;
        Ok(())
    }

    fn create_prologue(
        &mut self,
        _entry: BlockId,
        entry_address: u64,
    ) -> Result<Self::Block, Self::Error> {
        let id = SymbolicBlockId::Prologue;
        self.insert_block(id, entry_address)?;
        Ok(id)
    }

    fn create_block(
        &mut self,
        id: BlockId,
        start_address: u64,
    ) -> Result<Self::Block, Self::Error> {
        let id = SymbolicBlockId::Block(id);
        self.insert_block(id, start_address)?;
        Ok(id)
    }

    fn declare_fragment_origins(
        &mut self,
        block: &Self::Block,
        fragment: usize,
        _graph: &crate::ir::OriginGraph,
        _events: &BTreeMap<crate::ir::EventId, crate::ir::OriginId>,
    ) -> Result<(), Self::Error> {
        let SymbolicBlockId::Block(block_id) = block else {
            return Err(SymbolicBuildError::MissingCurrentBlock);
        };
        let metadata = *self
            .fragment_metadata
            .get(&(*block_id, fragment))
            .ok_or(SymbolicBuildError::MissingCurrentBlock)?;
        let instance = self.allocate_instruction_instance()?;
        if self
            .fragment_instruction_instances
            .insert((*block_id, fragment), instance)
            .is_some()
            || self
                .pending_instruction_instance
                .replace(instance)
                .is_some()
        {
            return Err(SymbolicBuildError::DeferredEmitterFailure);
        }
        self.current_instruction_origin = None;
        self.record(SymbolicStatement::FragmentBoundary {
            block: *block_id,
            fragment,
            instruction_execution: metadata.instruction_execution,
            transaction: metadata.transaction,
            progress: metadata.progress,
            region: metadata.region,
            continues_region: metadata.continues_region,
        });
        Ok(())
    }

    fn declare_block_parameters(
        &mut self,
        block: &Self::Block,
        registers: &[ParentReg],
    ) -> Result<Vec<Self::Value>, Self::Error> {
        let mut parameters = Vec::with_capacity(registers.len());
        for &reg in registers {
            let value = self.arena.named_symbol(
                format!("parameter.{block:?}.{:?}.{}", reg.id, reg.bits),
                reg.bits,
            )?;
            self.fidelity
                .annotate(value, neutral_exact(ObservableFacets::REGISTERS));
            self.provenance.annotate(
                value,
                SymbolicOrigin::BlockInput {
                    register: reg.id,
                    bits: reg.bits,
                },
            );
            parameters.push(BlockParameter { reg, value });
        }
        self.blocks
            .get_mut(block)
            .ok_or(SymbolicBuildError::MissingCurrentBlock)?
            .parameters = parameters.clone();
        Ok(parameters
            .into_iter()
            .map(|parameter| Ok(parameter.value))
            .collect())
    }

    fn set_entry(&mut self, prologue: &Self::Block) -> Result<(), Self::Error> {
        self.entry = Some(*prologue);
        Ok(())
    }

    fn position_at_block(&mut self, block: &Self::Block) -> Result<(), Self::Error> {
        if !self.pending_exceptional.is_empty() {
            return Err(SymbolicBuildError::DanglingExceptionalRoutes);
        }
        if !self.blocks.contains_key(block) {
            return Err(SymbolicBuildError::MissingCurrentBlock);
        }
        self.current = Some(*block);
        // No instruction is active merely because replay selected a block.
        // Requiring the next begin_instruction hook prevents a stale instance
        // from being attached to values emitted by non-fragment callbacks.
        self.pending_instruction_instance = None;
        self.current_instruction_origin = None;
        Ok(())
    }

    fn fresh_unknown(
        &mut self,
        reason: UnknownReason,
        reg: ParentReg,
    ) -> Result<Self::Value, Self::Error> {
        let value = self.fresh_for_visit(reg.bits, FreshReason::RegisterUnknown(reason));
        let value = if matches!(reason, UnknownReason::PreciseLoadFault { .. }) {
            value
        } else {
            self.track(
                value,
                opaque(
                    ObservableFacets::REGISTERS,
                    FidelityReasons::MISSING_ARCHITECTURAL_STATE,
                ),
                [],
            )
        };
        if let Ok(expression) = &value {
            self.provenance.annotate(
                *expression,
                SymbolicOrigin::ArchitecturalUnknown {
                    register: reg.id,
                    bits: reg.bits,
                },
            );
        }
        Ok(value)
    }

    fn emit_unwind_edge(
        &mut self,
        _from: &Self::Block,
        to: &Self::Block,
        edge: ExceptionalEdge,
        memory: &ExceptionalMemoryState,
        arguments: EdgeArguments<Self::Value>,
    ) -> Result<(), Self::Error> {
        self.pending_exceptional.push(SymbolicExceptionalRoute {
            edge,
            memory: memory.clone(),
            target: *to,
            arguments: lower_edge_arguments(arguments)?,
        });
        Ok(())
    }

    fn emit_ssa_terminator(
        &mut self,
        terminator: SsaTerminator<Self::Block, Self::Value>,
    ) -> Result<(), Self::Error> {
        if let Some(error) = self.deferred.take() {
            return Err(error);
        }
        let terminator = lower_terminator(terminator)?;
        if let Some(site) = &self.terminal_site {
            for expression in terminator_expressions(&terminator) {
                self.provenance
                    .annotate(expression, SymbolicOrigin::SemanticSite(site.clone()));
            }
        }
        let exceptional = std::mem::take(&mut self.pending_exceptional);
        let current = self
            .current
            .ok_or(SymbolicBuildError::MissingCurrentBlock)?;
        let block = self
            .blocks
            .get_mut(&current)
            .ok_or(SymbolicBuildError::MissingCurrentBlock)?;
        if block.terminator.replace(terminator).is_some() {
            return Err(SymbolicBuildError::DuplicateTerminator(current));
        }
        block.terminal_exceptional = exceptional;
        Ok(())
    }

    fn finish_function(&mut self) -> Result<(), Self::Error> {
        if let Some(error) = self.deferred.take() {
            return Err(error);
        }
        for (&id, block) in &self.blocks {
            if block.terminator.is_none() {
                return Err(SymbolicBuildError::MissingTerminator(id));
            }
        }
        self.finished = true;
        Ok(())
    }
}

fn lower_terminator(
    terminator: SsaTerminator<SymbolicBlockId, BuildValue>,
) -> Result<SymbolicTerminator, SymbolicBuildError> {
    Ok(match terminator {
        SsaTerminator::Jump(target) => SsaTerminator::Jump(lower_target(target)?),
        SsaTerminator::Branch {
            condition,
            taken,
            fallthrough,
        } => SsaTerminator::Branch {
            condition: condition?,
            taken: lower_target(taken)?,
            fallthrough: lower_target(fallthrough)?,
        },
        SsaTerminator::Switch {
            selector,
            cases,
            default,
        } => SsaTerminator::Switch {
            selector: selector?,
            cases: cases
                .into_iter()
                .map(|(value, target)| Ok((value, lower_target(target)?)))
                .collect::<Result<_, SymbolicBuildError>>()?,
            default: lower_target(default)?,
        },
        SsaTerminator::Call {
            target,
            continuation,
            summary,
        } => SsaTerminator::Call {
            target: lower_target(target)?,
            continuation: continuation.map(lower_target).transpose()?,
            summary,
        },
        SsaTerminator::Return { target, state } => SsaTerminator::Return {
            target: target.transpose()?,
            state: lower_state(state)?,
        },
        SsaTerminator::Trap { trap, state } => SsaTerminator::Trap {
            trap,
            state: lower_state(state)?,
        },
        SsaTerminator::ConditionalTrap {
            condition,
            trap,
            fallthrough,
            trap_state,
        } => SsaTerminator::ConditionalTrap {
            condition: condition?,
            trap,
            fallthrough: lower_target(fallthrough)?,
            trap_state: lower_state(trap_state)?,
        },
        SsaTerminator::Stop { reason, state } => SsaTerminator::Stop {
            reason,
            state: lower_state(state)?,
        },
        SsaTerminator::Unreachable => SsaTerminator::Unreachable,
    })
}

fn terminator_expressions(terminator: &SymbolicTerminator) -> Vec<ExprId> {
    let mut expressions = Vec::new();
    match terminator {
        SsaTerminator::Jump(target) => target_expressions(target, &mut expressions),
        SsaTerminator::Branch {
            condition,
            taken,
            fallthrough,
        } => {
            expressions.push(*condition);
            target_expressions(taken, &mut expressions);
            target_expressions(fallthrough, &mut expressions);
        }
        SsaTerminator::Switch {
            selector,
            cases,
            default,
        } => {
            expressions.push(*selector);
            for (_, target) in cases {
                target_expressions(target, &mut expressions);
            }
            target_expressions(default, &mut expressions);
        }
        SsaTerminator::Call {
            target,
            continuation,
            ..
        } => {
            target_expressions(target, &mut expressions);
            if let Some(continuation) = continuation {
                target_expressions(continuation, &mut expressions);
            }
        }
        SsaTerminator::Return { target, state } => {
            expressions.extend(*target);
            expressions.extend(state.values.iter().map(|value| value.value));
        }
        SsaTerminator::Trap { state, .. } | SsaTerminator::Stop { state, .. } => {
            expressions.extend(state.values.iter().map(|value| value.value));
        }
        SsaTerminator::ConditionalTrap {
            condition,
            fallthrough,
            trap_state,
            ..
        } => {
            expressions.push(*condition);
            target_expressions(fallthrough, &mut expressions);
            expressions.extend(trap_state.values.iter().map(|value| value.value));
        }
        SsaTerminator::Unreachable => {}
    }
    expressions.sort_unstable();
    expressions.dedup();
    expressions
}

fn target_expressions(target: &SymbolicTarget, expressions: &mut Vec<ExprId>) {
    match target {
        SsaTarget::Block { arguments, .. } => {
            expressions.extend(
                arguments
                    .assignments
                    .iter()
                    .flat_map(|assignment| [assignment.parameter, assignment.argument]),
            );
        }
        SsaTarget::Direct { state, .. } => {
            expressions.extend(state.values.iter().map(|value| value.value));
        }
        SsaTarget::Indirect { value, state, .. } => {
            expressions.push(*value);
            expressions.extend(state.values.iter().map(|value| value.value));
        }
    }
}

fn lower_target(
    target: SsaTarget<SymbolicBlockId, BuildValue>,
) -> Result<SymbolicTarget, SymbolicBuildError> {
    Ok(match target {
        SsaTarget::Block {
            id,
            block,
            arguments,
            context,
        } => SsaTarget::Block {
            id,
            block,
            arguments: EdgeArguments {
                assignments: arguments
                    .assignments
                    .into_iter()
                    .map(|assignment| {
                        Ok(crate::ir::EdgeAssignment {
                            reg: assignment.reg,
                            parameter: assignment.parameter?,
                            argument: assignment.argument?,
                        })
                    })
                    .collect::<Result<_, SymbolicBuildError>>()?,
            },
            context,
        },
        SsaTarget::Direct { va, context, state } => SsaTarget::Direct {
            va,
            context,
            state: lower_state(state)?,
        },
        SsaTarget::Indirect {
            value,
            context,
            state,
        } => SsaTarget::Indirect {
            value: value?,
            context,
            state: lower_state(state)?,
        },
    })
}

fn lower_state(
    state: RegisterState<BuildValue>,
) -> Result<RegisterState<ExprId>, SymbolicBuildError> {
    Ok(RegisterState {
        values: state
            .values
            .into_iter()
            .map(|value| {
                Ok(RegisterValue {
                    reg: value.reg,
                    value: value.value?,
                })
            })
            .collect::<Result<_, SymbolicBuildError>>()?,
    })
}

fn lower_edge_arguments(
    arguments: EdgeArguments<BuildValue>,
) -> Result<EdgeArguments<ExprId>, SymbolicBuildError> {
    Ok(EdgeArguments {
        assignments: arguments
            .assignments
            .into_iter()
            .map(|assignment| {
                Ok(crate::ir::EdgeAssignment {
                    reg: assignment.reg,
                    parameter: assignment.parameter?,
                    argument: assignment.argument?,
                })
            })
            .collect::<Result<_, SymbolicBuildError>>()?,
    })
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use crate::ir::{BasicBlock, RtlEmitter, Terminator, TransactionRegionId};
    use crate::symex::expr::ExprKind;
    use architectura_core::{
        AddrSpace, AtomicAccess, AtomicDomain, AtomicOp, AtomicScope, AtomicUnit, Atomicity,
        ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceScope, ChoiceTemplate, ControlEffect,
        MemoryAccessRequest, MemoryEndian, MemoryEventContract, MemoryEventInputs, MemoryEventKind,
        MemoryOrdering, OpaqueExecutionId, OpaqueIntrinsicSpecRef, ResourceLimits,
        SemanticPathElement, SemanticProgramIdentity, SemanticProgramRevision,
    };

    use super::*;

    fn complete_single_block(fragment: crate::ir::Fragment) -> Function {
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        function
    }

    #[test]
    fn dead_incompatible_keyed_choices_are_deferred_during_symbolic_build() {
        for scope in [
            ChoiceScope::InstructionExecution,
            ChoiceScope::ExecutionSession,
            ChoiceScope::MachineProfile,
            ChoiceScope::ExternallySupplied,
        ] {
            let mut builder = SymbolicProgramBuilder::new(DEFAULT_NODE_BUDGET);
            if scope == ChoiceScope::InstructionExecution {
                builder.begin_instruction();
            }
            for bits in [8, 16] {
                let request = ChoiceTemplate::new(
                    ChoiceKind::Unspecified,
                    scope,
                    Some(ChoiceKey(0x11)),
                    ChoiceDomain::Any,
                )
                .resolve(bits);
                let _dead = builder.choice(request);
            }
            assert!(matches!(
                builder.deferred.as_ref(),
                Some(SymbolicBuildError::Expression(
                    ExprError::IncompatibleChoiceCorrelation {
                        scope: actual_scope,
                        key: ChoiceKey(0x11),
                        existing,
                        requested,
                    }
                )) if *actual_scope == scope && existing.bits == 8 && requested.bits == 16
            ));
        }
    }

    #[test]
    fn typed_lane_nodes_replay_to_exact_symbolic_terms() {
        let mut emitter = RtlEmitter::new();
        let packed = emitter.imm(0x1122_3344_5566_7788, 64);
        let element = emitter.imm(0xaa, 8);
        let inserted = emitter.insert_element(packed, element, 3, 64);
        let extracted = emitter.extract_element(inserted, 3, 8);
        let result = emitter.zext(extracted, 64);
        let stack = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        emitter.write_reg(stack, result);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, crate::ir::Node::InsertElement { .. })));
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, crate::ir::Node::ExtractElement { .. })));

        let program =
            build_symbolic_program(&complete_single_block(fragment), &crate::x86::X86_MANIFEST)
                .unwrap();
        let block = program.block(SymbolicBlockId::Block(BlockId(0))).unwrap();
        assert!(block
            .statements
            .iter()
            .all(|statement| !matches!(statement, SymbolicStatement::Intrinsic { .. })));
        let SsaTerminator::Return { state, .. } = &block.terminator else {
            panic!("test block did not lower to a return")
        };
        let output = state
            .values
            .iter()
            .find(|value| value.reg.id == stack.id)
            .expect("stack-pointer output")
            .value;
        assert_eq!(program.arena().constant_u64(output).unwrap(), Some(0xaa));
        assert!(!program.arena().may_be_invalid(output).unwrap());
    }

    #[test]
    fn symbolic_lane_lowering_preserves_typed_wide_dataflow() {
        let mut builder = SymbolicProgramBuilder::new(DEFAULT_NODE_BUDGET);
        let vector = builder
            .reg(RegisterDesc::new(
                architectura_core::RegisterId::physical(0x701, 0),
                130,
            ))
            .unwrap();
        let element = builder
            .reg(RegisterDesc::new(
                architectura_core::RegisterId::physical(0x702, 0),
                65,
            ))
            .unwrap();

        let extracted = builder
            .extract_element(Ok(vector), 1, 65)
            .expect("valid cross-limb lane");
        assert_eq!(builder.arena.bits(extracted).unwrap(), 65);
        assert!(!builder.arena.may_be_invalid(extracted).unwrap());
        let ExprKind::Trunc { value: shifted } = builder.arena.node(extracted).unwrap().kind else {
            panic!("extract must lower through an exact truncation")
        };
        assert!(matches!(
            builder.arena.node(shifted).unwrap().kind,
            ExprKind::Binary {
                op: BinOp::LShr,
                ..
            }
        ));

        let inserted = builder
            .insert_element(Ok(vector), Ok(element), 1, 130)
            .expect("valid cross-limb insertion");
        assert_eq!(builder.arena.bits(inserted).unwrap(), 130);
        assert!(!builder.arena.may_be_invalid(inserted).unwrap());
        assert!(matches!(
            builder.arena.node(inserted).unwrap().kind,
            ExprKind::Binary { op: BinOp::Or, .. }
        ));
        assert_eq!(builder.next_opaque_execution, 0);
        assert!(builder.deferred.is_none());
    }

    #[test]
    fn symbolic_lane_lowering_is_exact_across_limbs_and_at_max_width() {
        let mut builder = SymbolicProgramBuilder::new(DEFAULT_NODE_BUDGET);
        let zero_130 = builder.imm_wide(&[], 130).unwrap();
        let ones_65 = builder.imm_wide(&[u64::MAX, 1], 65).unwrap();
        let inserted_130 = builder
            .insert_element(Ok(zero_130), Ok(ones_65), 1, 130)
            .unwrap();
        assert_eq!(
            builder.arena.constant_limbs(inserted_130).unwrap(),
            Some(&[0, u64::MAX - 1, 3][..])
        );
        let extracted_65 = builder.extract_element(Ok(inserted_130), 1, 65).unwrap();
        assert_eq!(
            builder.arena.constant_limbs(extracted_65).unwrap(),
            Some(&[u64::MAX, 1][..])
        );

        let packed_512 = builder
            .imm_wide(&[0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17], 512)
            .unwrap();
        let element_128 = builder
            .imm_wide(&[0xaaaa_aaaa_aaaa_aaaa, 0xbbbb_bbbb_bbbb_bbbb], 128)
            .unwrap();
        let inserted_512 = builder
            .insert_element(Ok(packed_512), Ok(element_128), 3, 512)
            .unwrap();
        assert_eq!(
            builder.arena.constant_limbs(inserted_512).unwrap(),
            Some(
                &[
                    0x10,
                    0x11,
                    0x12,
                    0x13,
                    0x14,
                    0x15,
                    0xaaaa_aaaa_aaaa_aaaa,
                    0xbbbb_bbbb_bbbb_bbbb,
                ][..]
            )
        );
        let extracted_128 = builder.extract_element(Ok(inserted_512), 3, 128).unwrap();
        assert_eq!(
            builder.arena.constant_limbs(extracted_128).unwrap(),
            Some(&[0xaaaa_aaaa_aaaa_aaaa, 0xbbbb_bbbb_bbbb_bbbb][..])
        );
    }

    #[test]
    fn symbolic_lane_lowering_rejects_invalid_static_ranges_without_poison() {
        let mut builder = SymbolicProgramBuilder::new(DEFAULT_NODE_BUDGET);
        let vector = builder.imm(0, 64).unwrap();
        assert!(matches!(
            builder.extract_element(Ok(vector), u32::MAX, 8),
            Err(SymbolicBuildError::InvalidVectorLane {
                lane: u32::MAX,
                element_bits: 8,
                vector_bits: 64,
            })
        ));
    }

    #[test]
    fn lowers_complete_function_to_prologue_and_block_templates() {
        let mut emitter = RtlEmitter::new();
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let value = emitter.reg(reg);
        let one = emitter.imm(1, reg.bits);
        let next = emitter.binop(BinOp::Add, value, one, reg.bits);
        emitter.write_reg(reg, next);
        let function = complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough));

        let program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        assert_eq!(program.entry(), SymbolicBlockId::Prologue);
        assert!(program.block(SymbolicBlockId::Prologue).is_some());
        assert!(program.block(SymbolicBlockId::Block(BlockId(0))).is_some());
        assert_eq!(program.blocks().len(), 2);
    }

    #[test]
    fn multi_output_opaque_becomes_one_symbolic_execution_statement() {
        let descriptor = OpaqueIntrinsicSpecRef::pure("symex.multi")
            .materialize_with_limits(&[32], &[16, 64], &ResourceLimits::STANDARD)
            .unwrap();
        let mut emitter = RtlEmitter::new();
        let argument = emitter.imm(7, 32);
        let outputs = emitter.opaque_intrinsic(descriptor, &[argument]);
        assert_eq!(outputs.len(), 2);
        let function = complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough));

        let program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let block = program
            .block(SymbolicBlockId::Block(BlockId(0)))
            .expect("symbolic body block");
        assert!(matches!(
            block.statements.as_slice(),
            [SymbolicStatement::FragmentBoundary { .. }, SymbolicStatement::Intrinsic {
                execution: OpaqueExecutionId(0),
                descriptor,
                args,
                results,
            }] if descriptor.identity.name == "symex.multi"
                && args.len() == 1
                && results.len() == 2
        ));
    }

    #[test]
    fn symbolic_terms_retain_fragment_and_opaque_fidelity() {
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let declaration = SemanticFidelity {
            coverage: architectura_core::SemanticCoverage::ConservativeOverapproximation,
            determinism: architectura_core::DeterminismClass::Deterministic,
            choice_kinds: architectura_core::ChoiceKinds::NONE,
            facets: ObservableFacets::REGISTERS,
            approximation: architectura_core::ApproximationDirection::Overapproximation,
            evidence: architectura_core::ValidationEvidence::STATIC_VERIFICATION,
            reasons: FidelityReasons::MISSING_ARCHITECTURAL_STATE,
        };
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_fidelity(declaration);
        let value = emitter.temp(reg.bits);
        emitter.write_reg(reg, value);
        let function = complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough));

        let program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        let SsaTerminator::Return { state, .. } = &program
            .block(SymbolicBlockId::Block(BlockId(0)))
            .unwrap()
            .terminator
        else {
            panic!("test block did not lower to a return")
        };
        let output = state
            .values
            .iter()
            .find(|value| value.reg.id == reg.id)
            .expect("stack-pointer output is retained")
            .value;
        let fidelity = program.expression_fidelity(output).unwrap();
        assert!(fidelity
            .reasons
            .contains(FidelityReasons::MISSING_ARCHITECTURAL_STATE));
        assert!(fidelity.reasons.contains(FidelityReasons::OPAQUE_PRIMITIVE));
    }

    #[test]
    fn symbolic_leaves_and_derived_terms_retain_neutral_origins() {
        let mut builder = SymbolicProgramBuilder::new(32);
        let site = SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "symex-origin-test",
                SemanticProgramRevision::new(1),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            [SemanticPathElement::Op(3)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        builder.set_semantic_site(Some(site.as_ref()));
        let register = RegisterDesc::new(architectura_core::RegisterId::physical(7, 0), 32);
        let input = builder.reg(register).unwrap();
        let one = builder.imm(1, 32).unwrap();
        let sum = builder.binop(BinOp::Add, Ok(input), Ok(one), 32).unwrap();

        let provenance = builder
            .provenance
            .expression(&builder.arena, sum, &ExpressionAnalysisLimits::default())
            .unwrap();
        assert!(provenance
            .origins
            .contains(&SymbolicOrigin::SemanticSite(site)));
        assert!(provenance
            .origins
            .contains(&SymbolicOrigin::ArchitecturalInput {
                register: register.id,
                bits: register.bits,
            }));
        assert_eq!(
            builder
                .fidelity
                .expression(&builder.arena, sum)
                .unwrap()
                .coverage,
            architectura_core::SemanticCoverage::Exact
        );
    }

    #[test]
    fn folded_metadata_dependencies_remain_acyclic() {
        let site = SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "symex-folded-origin-test",
                SemanticProgramRevision::new(1),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            [SemanticPathElement::Op(5)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let mut builder = SymbolicProgramBuilder::new(8);
        builder.set_semantic_site(Some(site.as_ref()));
        let one = builder.imm(1, 8).unwrap();
        let two = builder.imm(2, 8).unwrap();
        let folded_two = builder.binop(BinOp::Add, Ok(one), Ok(one), 8).unwrap();
        let folded_one = builder
            .binop(BinOp::Sub, Ok(folded_two), Ok(one), 8)
            .unwrap();
        assert_eq!(folded_two, two);
        assert_eq!(folded_one, one);

        assert_eq!(
            builder
                .fidelity
                .expression(&builder.arena, folded_one)
                .unwrap()
                .coverage,
            architectura_core::SemanticCoverage::Exact
        );
        assert!(builder
            .provenance
            .expression(
                &builder.arena,
                folded_one,
                &ExpressionAnalysisLimits::default(),
            )
            .unwrap()
            .origins
            .contains(&SymbolicOrigin::SemanticSite(site)));
        dependency_slice_with(
            &builder.arena,
            &[folded_one, folded_two],
            &ExpressionAnalysisLimits::default(),
            |expression| {
                builder
                    .provenance
                    .extra_dependencies(expression)
                    .into_iter()
                    .flatten()
                    .copied()
            },
        )
        .unwrap();
    }

    #[test]
    fn exported_register_root_retains_program_fidelity_and_semantic_site() {
        let site = SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "symex-export-origin-test",
                SemanticProgramRevision::new(2),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            [SemanticPathElement::Op(4)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let stack = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_fidelity(
            SemanticFidelity::exact(
                ObservableFacets::REGISTERS,
                architectura_core::DeterminismClass::Deterministic,
            )
            .with_evidence(architectura_core::ValidationEvidence::ALL),
        );
        emitter.set_semantic_site(Some(site.as_ref()));
        let input = emitter.reg(RegisterDesc::new(stack.id, stack.bits));
        let one = emitter.imm(1, stack.bits);
        let sum = emitter.binop(BinOp::Add, input, one, stack.bits);
        emitter.write_reg(stack, sum);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut program =
            build_symbolic_program(&complete_single_block(fragment), &crate::x86::X86_MANIFEST)
                .unwrap();
        let report = crate::symex::execute(
            &mut program,
            &crate::symex::ExecutionConfig::default(),
            &std::collections::HashMap::new(),
        );
        let crate::symex::SymbolicStateDelta::Complete { registers } = &report.paths[0].state_delta
        else {
            panic!("completed return exposes a state delta")
        };
        let delta = registers
            .get(&ParentReg {
                id: stack.id,
                bits: stack.bits,
            })
            .expect("changed stack register");
        assert!(delta.before.is_some() && delta.after.is_some());
        assert_ne!(delta.before, delta.after);
        let obligation = crate::symex::ProofObligation::from_program_path(
            &program,
            &report.paths[0],
            &crate::symex::ProofObligationLimits::default(),
        )
        .unwrap();
        let root = obligation
            .roots
            .iter()
            .find(|root| {
                matches!(
                    root.kind,
                    crate::symex::ProofRootKind::Output(crate::symex::ProofOutputKind::Register { id, .. })
                        if id == stack.id
                )
            })
            .expect("stack output root");
        let term = &obligation.terms[root.term.index().unwrap()];
        assert!(term
            .metadata
            .provenance
            .origins
            .contains(&SymbolicOrigin::SemanticSite(site)));
        assert_eq!(
            term.metadata.fidelity.coverage,
            architectura_core::SemanticCoverage::Exact
        );
    }

    #[test]
    fn exported_branch_address_and_control_roots_retain_distinct_metadata() {
        let make_site = |name: &str, op| {
            SemanticSite::try_new(
                SemanticProgramIdentity::try_new(
                    name,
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
        };
        let branch_site = make_site("symex-branch-origin", 1);
        let address_site = make_site("symex-address-origin", 2);
        let control_site = make_site("symex-control-origin", 3);

        let register = RegisterDesc::new(architectura_core::RegisterId::physical(9, 0), 64);
        let mut builder = SymbolicProgramBuilder::new(64);
        let input = builder.reg(register).unwrap();

        builder.set_semantic_fidelity(SemanticFidelity::exact(
            ObservableFacets::CONTROL,
            architectura_core::DeterminismClass::Deterministic,
        ));
        builder.set_semantic_site(Some(branch_site.as_ref()));
        let zero = builder.imm(0, 64).unwrap();
        let predicate = builder
            .compare(architectura_core::CmpOp::Ne, Ok(input), Ok(zero))
            .unwrap();

        builder.set_semantic_fidelity(SemanticFidelity::exact(
            ObservableFacets::MEMORY,
            architectura_core::DeterminismClass::Deterministic,
        ));
        builder.set_semantic_site(Some(address_site.as_ref()));
        let displacement = builder.imm(0x20, 64).unwrap();
        let address = builder
            .binop(BinOp::Add, Ok(input), Ok(displacement), 64)
            .unwrap();

        builder.set_semantic_fidelity(SemanticFidelity::exact(
            ObservableFacets::CONTROL,
            architectura_core::DeterminismClass::Deterministic,
        ));
        builder.set_semantic_site(Some(control_site.as_ref()));
        let tag = builder.imm(1, 64).unwrap();
        let target = builder.binop(BinOp::Xor, Ok(input), Ok(tag), 64).unwrap();

        let program = SymbolicProgram {
            arena: builder.arena,
            fidelity: builder.fidelity,
            provenance: builder.provenance,
            entry: SymbolicBlockId::Prologue,
            blocks: BTreeMap::new(),
            fragment_instruction_instances: BTreeMap::new(),
        };
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little);
        let path = crate::symex::PathResult {
            ordinal: 0,
            exit: crate::symex::PathExit::Return {
                target: Some(target),
            },
            constraints: vec![predicate],
            registers: BTreeMap::new(),
            state_delta: crate::symex::SymbolicStateDelta::Unavailable,
            exceptional: Vec::new(),
            events: vec![crate::symex::SymbolicExecutionEvent::Memory(
                crate::symex::SymbolicMemoryEvent {
                    operation: crate::symex::SymbolicMemoryOperation::Load { request },
                    address: Some(address),
                    value: None,
                    expected: None,
                    desired: None,
                    condition: None,
                    result: None,
                    status: None,
                    outcome: crate::symex::SymbolicEventOutcome::Unsupported,
                    visibility: crate::symex::EventVisibility::AttemptedOnly,
                },
            )],
            steps: 0,
            memory_events: 1,
            memory_bytes: 4,
            block_visits: BTreeMap::new(),
        };
        let obligation = crate::symex::ProofObligation::from_program_path(
            &program,
            &path,
            &crate::symex::ProofObligationLimits::default(),
        )
        .unwrap();

        let assumption = obligation
            .roots
            .iter()
            .find(|root| matches!(root.kind, crate::symex::ProofRootKind::Assumption))
            .expect("branch assumption root");
        let return_target = obligation
            .roots
            .iter()
            .find(|root| {
                matches!(
                    root.kind,
                    crate::symex::ProofRootKind::Output(
                        crate::symex::ProofOutputKind::ReturnTarget
                    )
                )
            })
            .expect("indirect return target root");
        let crate::symex::ProofExecutionEvent::Memory(memory) = &obligation.events[0] else {
            panic!("memory event remains typed")
        };
        let address_name = memory.address.as_ref().expect("effective address term");

        for (name, site, facet) in [
            (&assumption.term, branch_site, ObservableFacets::CONTROL),
            (address_name, address_site, ObservableFacets::MEMORY),
            (&return_target.term, control_site, ObservableFacets::CONTROL),
        ] {
            let term = &obligation.terms[name.index().unwrap()];
            assert!(term
                .metadata
                .provenance
                .origins
                .contains(&SymbolicOrigin::SemanticSite(site)));
            assert!(term.metadata.fidelity.facets.contains(facet));
        }
    }

    #[test]
    fn retains_typed_atomics_for_execution_policy_dispatch() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(1, 64);
        let mut request =
            MemoryAccessRequest::new(AddrSpace::Data, 64, 64, 8, MemoryEndian::Little);
        request.ordering = MemoryOrdering::SequentiallyConsistent;
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        let event = MemoryEventContract::unconditional(request, MemoryEventKind::ReadModifyWrite)
            .expect("test atomic event is valid");
        let _ = emitter.atomic_rmw(AtomicOp::Add, address, value, event.clone());
        let program = build_symbolic_program(
            &complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough)),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        let block = program.block(SymbolicBlockId::Block(BlockId(0))).unwrap();
        assert!(matches!(
            block.statements.as_slice(),
            [SymbolicStatement::FragmentBoundary { .. }, SymbolicStatement::AtomicRmw {
                op: AtomicOp::Add,
                event: actual,
                ..
            }] if actual.request() == event.request()
                && actual.descriptor() == event.descriptor()
                && actual.inputs() == &MemoryEventInputs::none()
        ));
    }

    #[test]
    fn retains_guarded_fault_effects_for_execution_policy_dispatch() {
        let mut emitter = RtlEmitter::new();
        let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        let kind = FaultKind::software("test.guarded");
        emitter.trap_if(condition, kind);
        let program = build_symbolic_program(
            &complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough)),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        let block = program.block(SymbolicBlockId::Block(BlockId(0))).unwrap();
        assert!(matches!(
            block.statements.as_slice(),
            [SymbolicStatement::FragmentBoundary { .. }, SymbolicStatement::TrapIf {
                kind: actual,
                ..
            }] if *actual == kind
        ));
    }

    #[test]
    fn lowers_write_probes_with_their_guard_and_exact_request() {
        let plain = MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little);
        let guarded = plain.clone().conventional_guarded_store();
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x4000, 64);
        let condition = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        emitter.probe_write(address, None, plain.clone());
        emitter.probe_write(address, Some(condition), guarded.clone());
        let program = build_symbolic_program(
            &complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough)),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        let block = program.block(SymbolicBlockId::Block(BlockId(0))).unwrap();
        let [SymbolicStatement::FragmentBoundary { .. }, SymbolicStatement::ProbeWrite {
            addr: first_addr,
            cond: None,
            request: first,
        }, SymbolicStatement::ProbeWrite {
            addr: second_addr,
            cond: Some(cond),
            request: second,
        }] = block.statements.as_slice()
        else {
            panic!("unexpected statements: {:?}", block.statements);
        };
        assert_eq!(first_addr, second_addr);
        assert_eq!(
            program.arena().constant_u64(*first_addr).unwrap(),
            Some(0x4000)
        );
        assert_eq!(program.arena().bits(*cond).unwrap(), 1);
        assert_eq!(*first, plain);
        assert_eq!(*second, guarded);
    }

    #[test]
    fn monitor_clear_requires_an_adapter_instead_of_disappearing_from_symbolic_execution() {
        let mut emitter = RtlEmitter::new();
        emitter.clear_reservation(architectura_core::ReservationId(0));
        let function = complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough));
        let error = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap_err();
        assert!(error.to_string().contains("reservation clear"));
    }

    #[test]
    fn retains_fault_and_commit_effects_for_execution_policy_dispatch() {
        let mut fault = RtlEmitter::new();
        let kind = FaultKind::software("test.fault");
        fault.fault(kind);
        let program = build_symbolic_program(
            &complete_single_block(fault.finish_legacy(ControlEffect::FallThrough)),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        let block = program.block(SymbolicBlockId::Block(BlockId(0))).unwrap();
        assert!(matches!(
            block.statements.as_slice(),
            [SymbolicStatement::FragmentBoundary { .. }, SymbolicStatement::Fault {
                kind: actual
            }] if *actual == kind
        ));

        let mut commit = RtlEmitter::new();
        commit.commit_effects();
        let program = build_symbolic_program(
            &complete_single_block(commit.finish_legacy(ControlEffect::FallThrough)),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        let block = program.block(SymbolicBlockId::Block(BlockId(0))).unwrap();
        assert!(matches!(
            block.statements.as_slice(),
            [
                SymbolicStatement::FragmentBoundary { .. },
                SymbolicStatement::Commit
            ]
        ));
    }

    #[test]
    fn retains_nonbaseline_transaction_metadata_for_execution_policy_dispatch() {
        let mut progressive = RtlEmitter::new().finish_legacy(ControlEffect::FallThrough);
        progressive.transaction = TransactionModel::Progressive;
        progressive.progress = ProgressModel::CanonicalPrefix;
        let program = build_symbolic_program(
            &complete_single_block(progressive),
            &crate::x86::X86_MANIFEST,
        )
        .unwrap();
        assert!(matches!(
            program
                .block(SymbolicBlockId::Block(BlockId(0)))
                .unwrap()
                .statements[0],
            SymbolicStatement::FragmentBoundary {
                transaction: TransactionModel::Progressive,
                progress: ProgressModel::CanonicalPrefix,
                ..
            }
        ));

        let mut subset = RtlEmitter::new().finish_legacy(ControlEffect::FallThrough);
        subset.transaction = TransactionModel::PermittedMemorySubset;
        let program =
            build_symbolic_program(&complete_single_block(subset), &crate::x86::X86_MANIFEST)
                .unwrap();
        assert!(matches!(
            program
                .block(SymbolicBlockId::Block(BlockId(0)))
                .unwrap()
                .statements[0],
            SymbolicStatement::FragmentBoundary {
                transaction: TransactionModel::PermittedMemorySubset,
                ..
            }
        ));

        let mut region = RtlEmitter::new().finish_legacy(ControlEffect::FallThrough);
        region.transaction_region = Some(TransactionRegionId(7));
        let program =
            build_symbolic_program(&complete_single_block(region), &crate::x86::X86_MANIFEST)
                .unwrap();
        assert!(matches!(
            program
                .block(SymbolicBlockId::Block(BlockId(0)))
                .unwrap()
                .statements[0],
            SymbolicStatement::FragmentBoundary {
                region: Some(TransactionRegionId(7)),
                ..
            }
        ));
    }

    #[test]
    fn keeps_terminal_traps_as_supported_state_carrying_terminators() {
        let kind = FaultKind::software("test.terminal");
        let trap = architectura_core::ControlTrap::new(kind, architectura_core::TrapPayload::None);
        let fragment = RtlEmitter::new().finish_legacy(ControlEffect::FallThrough);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Trap { trap };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        assert!(matches!(
            &program
                .block(SymbolicBlockId::Block(BlockId(0)))
                .unwrap()
                .terminator,
            SsaTerminator::Trap { trap: actual, .. } if *actual == trap
        ));
    }

    #[test]
    fn keeps_external_targets_lossless_in_symbolic_terminators() {
        let fragment = RtlEmitter::new().finish_legacy(ControlEffect::FallThrough);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Jump(crate::symex::test_cfg_direct(0x2000));
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let program = build_symbolic_program(&function, &crate::x86::X86_MANIFEST).unwrap();
        assert!(matches!(
            program
                .block(SymbolicBlockId::Block(BlockId(0)))
                .unwrap()
                .terminator,
            SsaTerminator::Jump(SsaTarget::Direct { va: 0x2000, .. })
        ));
    }

    #[test]
    fn simplified_build_runs_native_prepass_without_mutating_input() {
        let mut emitter = RtlEmitter::new();
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let value = emitter.reg(reg);
        let zero = emitter.imm(0, reg.bits);
        let redundant = emitter.binop(BinOp::Add, value, zero, reg.bits);
        emitter.write_reg(reg, redundant);
        let function = complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough));

        assert!(function.blocks().values().any(|block| {
            block.fragments.iter().any(|fragment| {
                fragment
                    .nodes
                    .iter()
                    .any(|node| matches!(node, crate::ir::Node::BinOp { .. }))
            })
        }));

        let mut context = SimplifyContext::default();
        let result =
            build_simplified_symbolic_program(&function, &crate::x86::X86_MANIFEST, &mut context)
                .unwrap();

        assert!(result.simplification.stats.nodes_aliased >= 1);
        assert_eq!(result.program.blocks().len(), 2);
        assert!(function.blocks().values().any(|block| {
            block.fragments.iter().any(|fragment| {
                fragment
                    .nodes
                    .iter()
                    .any(|node| matches!(node, crate::ir::Node::BinOp { .. }))
            })
        }));
    }

    #[test]
    fn simplified_build_exposes_the_expression_budget() {
        let mut emitter = RtlEmitter::new();
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let value = emitter.reg(reg);
        emitter.write_reg(reg, value);
        let function = complete_single_block(emitter.finish_legacy(ControlEffect::FallThrough));
        let mut context = SimplifyContext::default();

        assert!(matches!(
            build_simplified_symbolic_program_with_budget(
                &function,
                &crate::x86::X86_MANIFEST,
                &mut context,
                0,
            ),
            Err(ProgramBuildError::Replay(RegisterSsaReplayError::Sink(
                SymbolicBuildError::Expression(ExprError::NodeBudgetExceeded { limit: 0 })
            )))
        ));
    }

    #[test]
    fn visit_scoped_values_are_recorded_on_their_block_template() {
        let mut builder = SymbolicProgramBuilder::new(DEFAULT_NODE_BUDGET);
        let block = SymbolicBlockId::Block(BlockId(7));
        builder.insert_block(block, 0x7000).unwrap();
        builder.current = Some(block);

        let value = builder.temp(32).unwrap();
        let reg = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let parent = ParentReg {
            id: reg.id,
            bits: reg.bits,
        };
        let reason = UnknownReason::CallReturn { from: BlockId(7) };
        let unknown = builder.fresh_unknown(reason, parent).unwrap().unwrap();
        let values = &builder.blocks[&block].fresh_values;
        let temporary = values[0];
        let call_return = values[1];

        assert_eq!(temporary.value, value);
        assert_eq!(temporary.bits, 32);
        assert_eq!(temporary.reason, FreshReason::Temporary);
        assert_eq!(call_return.value, unknown);
        assert_eq!(call_return.bits, reg.bits);
        assert_eq!(call_return.reason, FreshReason::RegisterUnknown(reason));
    }
}
