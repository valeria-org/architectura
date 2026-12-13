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
#[cfg(feature = "symex-interop")]
pub mod guarded;
#[cfg(not(feature = "symex-interop"))]
mod guarded;
mod obligation;
mod policy;
mod program;
mod saturate;
mod semantic;
mod semantic_ext;
mod shadow;
mod simplify;
mod smtlib;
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
pub use expr_facts::{
    ExprFactDb, ExprFactError, ExprFactResource, ExprFacts, ExprKnownBits, ExprValueDefinedness,
};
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
pub use smtlib::{
    check_obligation_equivalence, export_equivalence_smtlib2, ObligationEquivConfig,
    ObligationEquivMismatchKind, ObligationEquivOutcome, ObligationEquivReport, SmtLibConfig,
    SmtLibEquivConfig, SmtLibError,
};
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

#[cfg(all(test, feature = "x86"))]
pub(crate) fn test_decode_edge() -> architectura_core::MaterializedDecodeEdge {
    let current = architectura_core::DecodeContext::for_manifest(
        &crate::x86::X86_MANIFEST,
        crate::x86::LONG64,
        architectura_core::EnabledFeatures::empty(),
        architectura_core::NoDecodeState,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .expect("test decode context is valid");
    architectura_core::materialize_decode_edge(
        &current,
        &architectura_core::DecodeContextTransition::default(),
        architectura_core::DecodeTransitionIntent::Preserve,
        None,
        None,
        &crate::x86::X86_MANIFEST,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .expect("test decode edge materializes")
    .0
}

#[cfg(all(test, feature = "x86"))]
pub(crate) fn test_cfg_block(block: crate::ir::BlockId) -> crate::ir::CfgTarget {
    crate::ir::CfgTarget::Block {
        block,
        context: test_decode_edge(),
    }
}

#[cfg(all(test, feature = "x86"))]
pub(crate) fn test_cfg_direct(va: u64) -> crate::ir::CfgTarget {
    crate::ir::CfgTarget::Direct {
        va,
        context: test_decode_edge(),
    }
}

#[cfg(all(test, feature = "x86"))]
pub(crate) fn test_control_case(value: u64, bits: u16) -> architectura_core::ControlCaseConstant {
    architectura_core::ControlCaseConstant::try_u64(
        value,
        bits,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .expect("valid test control-case constant")
}
pub use analysis::{
    ExpressionAnalysisError, ExpressionAnalysisLimits, ExpressionAnalysisResource,
    ExpressionDependencySlice, ExpressionOperator, ExpressionOperatorCount, ExpressionProvenance,
    ExpressionStatistics, SymbolDependency, SymbolicOrigin, SymbolicProvenance,
};

/// Both native validators enumerate assignments in a u64. Oversized requests
/// must fall back to refutation or Unknown, never wrap the space of inputs.
fn exhaustive_cases(
    widths: &[(bitwright::SymbolKey, bitwright::Width)],
    limit: u32,
) -> Option<u64> {
    let total = widths
        .iter()
        .try_fold(0_u32, |n, (_, w)| n.checked_add(u32::from(w.bits())))?;
    if total > limit {
        return None;
    }
    1u64.checked_shl(total)
}

#[test]
fn enumeration_never_wraps_at_the_counter_width() {
    use bitwright::{SymbolKey, Width};
    let word = (SymbolKey::U64(0), Width::W32);
    assert_eq!(exhaustive_cases(&[], 0), Some(1));
    assert_eq!(exhaustive_cases(std::slice::from_ref(&word), 31), None);
    assert_eq!(
        exhaustive_cases(std::slice::from_ref(&word), 32),
        Some(1u64 << 32)
    );
    assert_eq!(exhaustive_cases(&[word.clone(), word], u32::MAX), None);
}
