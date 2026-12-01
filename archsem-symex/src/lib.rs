//! Bounded, self-contained symbolic execution for Architectura.
//!
//! Construction, interning, policies, and budgets are owned by explicit
//! contexts. Unsupported semantics produce typed outcomes; they are never
//! silently replaced with concrete values.
//!
//! Programs retain bounded neutral provenance and semantic fidelity, expose
//! deterministic dependency slices and expression statistics, and return
//! explicit changed-register deltas when both architectural endpoints are
//! known. Proof obligations can select input symbols and output roots without
//! embedding a solver or target-IR policy.

mod analysis;
#[cfg(feature = "serde")]
mod artifact;
mod budget;
mod concolic;
#[cfg(feature = "serde")]
mod counterexample;
mod execute;
mod expr;
mod expr_facts;
#[cfg(test)]
mod expr_facts_legacy;
mod feasibility;
#[cfg(test)]
mod feasibility_legacy;
mod fidelity;
mod obligation;
mod policy;
mod program;
mod saturate;
mod semantic;
mod semantic_ext;
mod shadow;
mod simplify;
#[cfg(feature = "transform-check")]
mod transform_check;
mod validation;

#[cfg(feature = "serde")]
pub use artifact::{
    ArtifactFormat as ExecutionReportArtifactFormat,
    ArtifactResource as ExecutionReportArtifactResource, ConcolicArtifactResource,
    ConcolicExecutionArtifact, ConcolicExecutionArtifactError, ConcolicExecutionArtifactLimits,
    ConcolicExecutionArtifactVersion, ExecutionReportArtifact, ExecutionReportArtifactError,
    ExecutionReportArtifactLimits, ExecutionReportArtifactVersion, OwnedBlockVisit,
    OwnedConcolicAlternative, OwnedConcolicExecutionReport, OwnedConsumedConcolicObservation,
    OwnedExceptionalOutcome, OwnedExecutionEvent, OwnedExecutionEventKind, OwnedExecutionReport,
    OwnedExecutionStats, OwnedExit, OwnedExitKind, OwnedPathResult, OwnedRegisterDelta,
    OwnedRegisterValue, OwnedStateDelta, OwnedSymbolicBlockId, CONCOLIC_EXECUTION_ARTIFACT_SCHEMA,
    CONCOLIC_EXECUTION_ARTIFACT_VERSION, EXECUTION_REPORT_ARTIFACT_SCHEMA,
    EXECUTION_REPORT_ARTIFACT_VERSION,
};
pub use budget::{
    DiagnosticBudgets, ExecutionConfig, ExpressionBudgets, MemoryBudgets, PathBudgets,
    RecursionBudgets, SimplificationBudgets, SubstitutionBudgets,
};
pub use concolic::{
    ConcolicAlternative, ConcolicAlternativeKind, ConcolicBoundary, ConcolicExecutionReport,
    ConcolicForkKind, ConcolicInputError, ConcolicLimits, ConcolicMismatchReason,
    ConcolicObservation, ConcolicObservationKind, ConcolicResource, ConcolicTrace, ConcolicValue,
    ConcolicValueError, ConcolicValueRole, ConsumedConcolicObservation,
};
#[cfg(feature = "serde")]
pub use counterexample::{
    ImportedInstructionCounterexample, ImportedInstructionCounterexampleClaim,
    ImportedInstructionCounterexampleEvent, ImportedInstructionCounterexampleInput,
    ImportedInstructionCounterexampleTerm, InstructionCounterexample,
    InstructionCounterexampleArtifact, InstructionCounterexampleArtifactVersion,
    InstructionCounterexampleChoiceAssignment, InstructionCounterexampleClaim,
    InstructionCounterexampleControlRole, InstructionCounterexampleError,
    InstructionCounterexampleEventOperandRole, InstructionCounterexampleFingerprint,
    InstructionCounterexampleFingerprintAlgorithm, InstructionCounterexampleFormat,
    InstructionCounterexampleInputAssignment, InstructionCounterexampleLimits,
    InstructionCounterexampleMappingBoundary, InstructionCounterexampleModel,
    InstructionCounterexampleResource, InstructionCounterexampleTermAssignment,
    InstructionCounterexampleTermRole, InstructionCounterexampleTermValue,
    InstructionValidationArtifactReference, INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_SCHEMA,
    INSTRUCTION_COUNTEREXAMPLE_ARTIFACT_VERSION,
};
pub use execute::{
    execute, execute_concolic, execute_concolic_with_context, execute_with_context, BudgetKind,
    EventVisibility, ExceptionalOutcome, ExecutionReport, ExecutionStats, PathExit, PathResult,
    SymbolicEventOutcome, SymbolicExecutionEvent, SymbolicMemoryEvent, SymbolicMemoryOperation,
    SymbolicRegisterDelta, SymbolicStateDelta, UnsupportedReason,
};
pub use expr::{
    ExprArena, ExprError, ExprId, ExprView, SymbolId, DEFAULT_NODE_BUDGET, MAX_EXPR_BITS,
};
pub use expr_facts::{ExprFactDb, ExprFactError, ExprFactResource, ExprFacts};
pub use fidelity::SymbolicFidelity;
#[cfg(feature = "serde")]
pub use obligation::ProofObligationArtifact;
pub use obligation::{
    ProofChoice, ProofChoiceDomain, ProofEventOutcome, ProofExecutionEvent,
    ProofExpressionStatistics, ProofFault, ProofFaultKind, ProofInput, ProofMemoryEvent,
    ProofMemoryOperation, ProofObligation, ProofObligationArtifactVersion, ProofObligationBuilder,
    ProofObligationError, ProofObligationFormat, ProofObligationLimits, ProofObligationResource,
    ProofObligationSink, ProofOutputKind, ProofRoot, ProofRootKind, ProofTerm, ProofTermMetadata,
    ProofTermName, ProofTermOp, PROOF_OBLIGATION_ARTIFACT_SCHEMA,
    PROOF_OBLIGATION_ARTIFACT_VERSION,
};
pub use policy::{
    call_has_no_memory_effect, AtomicCmpxchgEffect, AtomicRmwEffect, CallDecision, CallPolicy,
    EffectDecision, EffectPairDecision, EffectPolicy, EffectValueDecision, ExactByteMemory,
    ExactByteMemoryError, ExactByteMemoryState, ExceptionalTransition, ExecutionContext,
    FaultEffect, FenceEffect, IntrinsicCall, IntrinsicDecision, IntrinsicPolicy,
    LoadExclusiveEffect, MemoryLoad, MemoryLoadDecision, MemoryPolicy, MemoryStore,
    MemoryStoreDecision, MemoryWriteProbe, MemoryWriteProbeDecision, PolicyDomain, PolicyError,
    StoreExclusiveEffect, SummaryCall, TransactionEffect, UnsupportedCallPolicy,
    UnsupportedEffectPolicy, UnsupportedIntrinsicPolicy, UnsupportedMemoryPolicy,
};
pub use program::{
    build_simplified_symbolic_program, build_simplified_symbolic_program_with_budget,
    build_symbolic_program, build_symbolic_program_with_budget, build_symbolic_program_with_calls,
    build_symbolic_program_with_calls_and_budget, BlockParameter, FreshReason, FreshValue,
    ProgramBuildError, SimplifiedSymbolicProgram, SymbolicBlock, SymbolicBlockId,
    SymbolicBuildError, SymbolicExceptionalRoute, SymbolicProgram, SymbolicStatement,
    SymbolicTarget, SymbolicTerminator,
};
pub use saturate::DEFAULT_SATURATION_WORK;
pub use semantic::{
    SemanticExactEvaluator, SemanticExprArena, SemanticExprError, SemanticExprView,
    SemanticInvocation, SemanticInvocationId, SemanticKnownBitsTransfer, SemanticLowering,
    SemanticOccurrenceId, SemanticOp, SemanticOpDescriptor, SemanticOpId, SemanticOutputRef,
    SemanticOutputRole, SemanticOutputSpec, SemanticPrimitiveExpansion, SemanticRegistry,
    SemanticRegistryError, SemanticTotality, SemanticValidator, SEMANTIC_EXPR_ABI,
};
pub use semantic_ext::check_extension_contract;
pub use simplify::DEFAULT_SIMPLIFY_WORK;
#[cfg(feature = "transform-check")]
pub use transform_check::{
    check_fragment_transform, check_function_transform, FunctionCheckReport, FunctionObligation,
    FunctionRefutation, TransformCheckConfig, TransformCheckReport, TransformInput,
    TransformObligation, TransformRefutation,
};
#[cfg(feature = "serde")]
pub use validation::InstructionValidationArtifact;
pub use validation::{
    InstructionValidationArtifactVersion, InstructionValidationBlockIdentity,
    InstructionValidationBoundary, InstructionValidationBudgetKind, InstructionValidationChoice,
    InstructionValidationChoiceQuantifier, InstructionValidationChoiceSelector,
    InstructionValidationControlCompletion, InstructionValidationControlTarget,
    InstructionValidationCoverage, InstructionValidationDeletedPureMapping,
    InstructionValidationError, InstructionValidationEventMapping, InstructionValidationEventSite,
    InstructionValidationExecutionEventSource, InstructionValidationFormat,
    InstructionValidationIdentity, InstructionValidationInput, InstructionValidationInputSource,
    InstructionValidationLimitSnapshot, InstructionValidationLimits,
    InstructionValidationObligation, InstructionValidationObligationBuilder,
    InstructionValidationOriginMapping, InstructionValidationOutput,
    InstructionValidationPolicyDomain, InstructionValidationPolicyError,
    InstructionValidationProvenance, InstructionValidationRegisterDelta,
    InstructionValidationResource, InstructionValidationRewritePass,
    InstructionValidationRewriteStage, InstructionValidationStateDelta,
    InstructionValidationTermSourceBinding, InstructionValidationUnsupportedBoundary,
    InstructionValidationUnsupportedKind, InstructionValidationValueMapping,
    InstructionValidationValueSite, INSTRUCTION_VALIDATION_ARTIFACT_SCHEMA,
    INSTRUCTION_VALIDATION_ARTIFACT_VERSION,
};

#[cfg(test)]
pub(crate) fn test_decode_edge() -> archsem_core::MaterializedDecodeEdge {
    let current = archsem_core::DecodeContext::for_manifest(
        &archsem_x86::X86_MANIFEST,
        archsem_x86::LONG64,
        archsem_core::EnabledFeatures::empty(),
        archsem_core::NoDecodeState,
        &archsem_core::ResourceLimits::STANDARD,
    )
    .expect("test decode context is valid");
    archsem_core::materialize_decode_edge(
        &current,
        &archsem_core::DecodeContextTransition::default(),
        archsem_core::DecodeTransitionIntent::Preserve,
        None,
        None,
        &archsem_x86::X86_MANIFEST,
        &archsem_core::ResourceLimits::STANDARD,
    )
    .expect("test decode edge materializes")
    .0
}

#[cfg(test)]
pub(crate) fn test_cfg_block(block: archsem_ir::BlockId) -> archsem_ir::CfgTarget {
    archsem_ir::CfgTarget::Block {
        block,
        context: test_decode_edge(),
    }
}

#[cfg(test)]
pub(crate) fn test_cfg_direct(va: u64) -> archsem_ir::CfgTarget {
    archsem_ir::CfgTarget::Direct {
        va,
        context: test_decode_edge(),
    }
}

#[cfg(test)]
pub(crate) fn test_control_case(value: u64, bits: u16) -> archsem_core::ControlCaseConstant {
    archsem_core::ControlCaseConstant::try_u64(value, bits, &archsem_core::ResourceLimits::STANDARD)
        .expect("valid test control-case constant")
}
pub use analysis::{
    ExpressionAnalysisError, ExpressionAnalysisLimits, ExpressionAnalysisResource,
    ExpressionDependencySlice, ExpressionOperator, ExpressionOperatorCount, ExpressionProvenance,
    ExpressionStatistics, SymbolDependency, SymbolicOrigin, SymbolicProvenance,
};
