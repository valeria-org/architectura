//! # archsem-core
//!
//! An **IR-agnostic, standalone instruction-semantics framework**. It captures
//! what instructions *do* — as data where possible, as generic Rust where
//! necessary — decoupled from any single IR. A single [`IrEmitter`] trait makes
//! every semantic provider generic over the target IR; control flow is *returned* as a
//! [`ControlEffect`], never emitted, so any consumer builds its own CFG.
//!
//! This crate has **zero dependencies on any target IR**. It does not know
//! neutral RTL, LLVM, or any backend exists — the [`IrEmitter`] trait is the
//! only surface consumers touch. IR backends and architecture definitions live
//! in their own crates (`archsem-ir`, `archsem-llvm`, `archsem-x86`, …).
//!
//! ## The layers
//!
//! | Layer | What | Where |
//! |-|-|-|
//! | L1 declarative | mnemonic → (pattern, op, flags) | [`dispatch::SemEntry`] tables |
//! | L2 programs | `.asem`-generated micro-op programs | the arch crates, run by [`vm`] |
//!
//! ## Emitting an instruction
//!
//! ```ignore
//! let entry = dispatch::lookup(TABLE, index).unwrap();
//! let control = dispatch::dispatch(&mut ctx, &insn, entry)?; // SemanticControl<E::Value>
//! ```

pub mod aes_tables;
pub mod approx_tables;
pub mod architectural_value;
#[cfg(feature = "serde")]
pub mod artifact;
pub mod behavior;
pub mod bitvec;
pub mod canonical;
pub mod choice;
pub mod cond;
pub mod control;
pub mod coverage;
pub mod ctx;
pub mod decode_table;
pub mod decoder;
pub mod dispatch;
pub mod emitter;
pub mod fault;
pub mod fidelity;
pub mod flags;
pub mod form;
pub mod gf_tables;
pub mod known_bits;
pub mod lift;
pub mod limits;
pub mod manifest;
pub mod memory;
pub mod mode;
pub mod opaque;
pub mod operand;
pub mod ops;
pub mod performance;
pub mod program_builder;
pub mod program_effects;
pub mod program_format;
pub mod provenance;
pub mod register;
pub mod segmentation;
pub mod sm4_tables;
pub mod types;
pub mod vm;
pub mod vm_codegen;
#[cfg(feature = "serde")]
pub mod vm_owned;
pub mod vm_verify;
pub mod write_hook;

// ── Curated prelude of the types consumers touch most ──

pub use aes_tables::{AES_INV_SBOX, AES_SBOX};
pub use architectural_value::{
    ArchitecturalMemoryAccess, ArchitecturalRegisterDesc, ArchitecturalValue,
    ArchitecturalValueArgument, ArchitecturalValueError, ArchitecturalValueKindDesc,
    ArchitecturalValueKindId, ArchitecturalValueManifestError, ArchitecturalValueOperationDesc,
    ArchitecturalValueOperationId, ArchitecturalValueOperationResult,
    ArchitecturalValueRequirements, ArchitecturalValueRevision, ArchitecturalValueSession,
    ArchitecturalValueTypeSite, SemanticValueType,
};
#[cfg(feature = "serde")]
pub use artifact::{
    load_decode_table_json, load_decode_table_ron, load_program_json, load_program_ron,
    ArtifactEnvelope, ArtifactFormat, ArtifactKind, ArtifactLoadError, SchemaVersion,
    ARCHSEM_ARTIFACT_SCHEMA, ARCHSEM_ARTIFACT_VERSION,
};
pub use behavior::BehaviorRelation;
pub use bitvec::{
    binop_is_commutative, binop_is_partial, binop_may_be_invalid, evaluate_binop, evaluate_compare,
    evaluate_unop, reflexive_compare, swapped_compare, unop_may_be_invalid, BitVecConversion,
    BitVecError, ExactBitVec, ExactEval, InvalidBitVecOperation, MAX_EXACT_BITS,
};
pub use canonical::{
    CanonicalEncode, CanonicalEncoder, CanonicalError, CORE_CANONICAL_WIRE_REVISION,
    MAX_CANONICAL_NESTING,
};
pub use choice::{
    ChoiceAlternative, ChoiceAlternativeRef, ChoiceBindingEnvironment, ChoiceBindingError,
    ChoiceBindingIdentity, ChoiceBindingNamespace, ChoiceBindingNamespaces, ChoiceBits,
    ChoiceContext, ChoiceDomain, ChoiceDomainRef, ChoiceId, ChoiceKey, ChoiceKind,
    ChoiceObservation, ChoiceProvider, ChoiceProviderError, ChoiceRequest, ChoiceRequestRef,
    ChoiceScope, ChoiceSpec, ChoiceSpecRef, ChoiceTemplate, ChoiceTemplateRef,
    ChoiceValidationError, RecordingChoiceProvider, ReplayChoiceProvider, ScopedChoiceProvider,
};
pub use cond::Cond;
pub use control::{
    materialize_decode_edge, AnnulRule, ControlCall, ControlCaseConstant, ControlDelayPlan,
    ControlDestination, ControlEdgeKind, ControlEffect, ControlGuard, ControlLink,
    ControlLinkValue, ControlMapError, ControlMaterializationError, ControlRepeat, ControlSchedule,
    ControlStop, ControlStopReason, ControlSuccessor, ControlSuccessorId, ControlSuccessorRole,
    ControlTarget, ControlTransfer, ControlTransferInner, ControlTransferKind, ControlTrap,
    ControlValidationError, DecodeTransitionIntent, DeferredContinuation, DelaySlotCommitPolicy,
    DelaySlotDisposition, LinkTiming, MaterializedDecodeEdge, ModeSwitch, NoRepeat,
    SemanticControl, StaticRepeat, SuccessorDecodeContext, Target, TrapImmediate,
    TrapImmediateRole, TrapImmediateSource, TrapPayload, UnresolvedControlReason,
    UnresolvedControlTarget,
};
pub use coverage::{program_coverage_features, ProgramCoverageFeatures};
pub use ctx::{ArchState, ImageReader, LiftCtx, NoState, PendingBranch};
#[cfg(feature = "serde")]
pub use decode_table::owned::{
    DecodeTableValidationError, OwnedDecodeTable, OwnedRule, OwnedTableDecoder, OwnedTableInsn,
};
pub use decode_table::{DecodeRule, DecodeTable, FieldKind, FieldSpec, TableDecoder, TableInsn};
pub use decoder::{
    AlignmentWaiver, DecodeArchitectureState, DecodeContext, DecodeContextError,
    DecodeContextFingerprint, DecodeContextTransition, DecodeFeature, DecodeFieldUpdate,
    DecodeOutcome, DecodeStateIdentity, DecodedInsn, Decoder, EnabledFeatures, FlowClass,
    InsnEncoding, InsnView, MemoryAlignmentRequirement, MemoryFaultSuppression, MvexDecorators,
    MvexTransform, NoDecodeState, RegisterExtend, RegisterExtendKind, RegisterShift,
    RegisterShiftKind, RepPrefix, WriteMask,
};
pub use dispatch::{
    dispatch, dispatch_checked, dispatch_with_limits, lookup, lookup_checked, OpKind, Pattern,
    SemEntry, SemIndex,
};
pub use emitter::{
    materialize_decoded_memory_address, memory_address_size, memory_offset_bits,
    CompoundInstructionSpec, CompoundInstructionSpecRef, CompoundMemberRole, CompoundMemberSpec,
    DecodedMemoryAddress, ImplicitControlTransferStackEffect, InstructionExecutionGroup,
    InstructionExecutionGroupId, InstructionExecutionRole, IrEmitter, ProgressModel,
    SegmentBaseResolution, TransactionModel,
};
pub use fault::{ExceptionModel, FaultClass, FaultKind, FaultKindRef, FaultTrigger};
pub use fidelity::{
    ApproximationDirection, ChoiceKinds, CoverageLabel, CoverageLabelError, DeterminismClass,
    FidelityReasonCode, FidelityReasons, FidelityValidationError, ObservableFacets,
    RecompilationDisposition, SemanticCoverage, SemanticFidelity,
    SemanticImplementationDisposition, ValidationEvidence,
};
pub use flags::{ArithKind, Flag, FlagBehavior, FlagDemand, FlagEffects};
pub use form::{
    FormAddressEncoding, FormAddressEncodingRef, FormAddressKind, FormDecoratorAvailability,
    FormDescriptor, FormDescriptorRef, FormEvexB, FormEvexBMeaning, FormEvexBRegisterMeaning,
    FormExtensionValidationError, FormExtensions, FormExtensionsRef, FormFixedOperand,
    FormFixedOperandRef, FormImmediateConstant, FormImmediateConstantRef, FormImmediateDomain,
    FormImmediateEncoding, FormImplicitOperand, FormImplicitOperandKind, FormImplicitOperandRef,
    FormLegalityExtensionsRef, FormMaskDecorator, FormMemoryAlias, FormMemoryAtomicity,
    FormMemoryEffect, FormMemoryEffectRef, FormMemoryFault, FormMemoryTarget, FormMemoryTargetRef,
    FormMvex, FormMvexConversion, FormMvexEvictionHint, FormMvexMemoryConversion, FormMvexOperand,
    FormMvexOperandRef, FormMvexRef, FormMvexSwizzle, FormOperand, FormOperandAccess,
    FormOperandEncodingAlternative, FormOperandKind, FormPrefixes, FormRegisterClass,
    FormRegisterWrite, FormRegisterWriteExtension, FormRoundingMode, FormUpperLaneBehavior,
    FormUpperLaneWrite, FormValidationError, FormValueExtension, FormVsibAddress,
    FORM_CONTRACT_VERSION,
};
pub use gf_tables::GF256_INV;
pub use known_bits::{KnownBits, UnsignedRange};
pub use lift::{
    decode_checked, decode_checked_with_limits, preflight_preserved_opaque_form,
    preflight_recompilation_disposition, BackendCapabilityError, DecoderFailure,
    DecoderFailureKind, LiftError, MalformedDecodedInput, OperandConstraint, OperandKind,
    UnsupportedSemantics, UnsupportedSemanticsReason, ValidatedInsn,
};
pub use limits::*;
pub use manifest::{
    validate_architecture_profile_set, AddressingModel, ArchManifest, Architecture,
    ArchitectureProfileDesc, ArchitectureProfileId, ArchitectureProfileValidationError,
    CarryPolarity, Extension, FlagDesc, FlagModel, FlagRecipe, FlagWritePolicy, PrivilegeLevel,
    PrivilegeModel, StackDirection, StackModel, VendorProfiles, WritebackKind,
};
pub use memory::{
    validate_address_space_set, Aarch64AsimdAccess, Aarch64DsbCompletionSet, Aarch64DsbMaintenance,
    Aarch64DsbState, Aarch64DsbXs, Aarch64StructuredLoadDestinations, AddressSpaceAliasGroup,
    AddressSpaceDesc, AddressSpaceEndianPolicy, AddressSpaceManifestError, AddressSpaceResolution,
    AddressableUnitWidth, AlignmentUnit, AtomicAccess, AtomicDomain, AtomicGroupId,
    AtomicGroupMembership, AtomicInterleaving, AtomicScope, AtomicUnit, Atomicity,
    CompareExchangeFailureOrdering, EvaluationStrictness, FalseGuardEffect, FalseLoadValue,
    FalseStatusValue, FenceAccess, FenceCompletion, FenceDomain, FenceKind, FenceRequest,
    FenceScope, GuardEvaluation, GuardPolicy, GuestAtomicityPolicy, MayFaultPolicy,
    MemoryAccessClass, MemoryAccessRequest, MemoryAlignment, MemoryBindingKind,
    MemoryBindingRequirement, MemoryBitPattern, MemoryBitPatternError, MemoryContractCapability,
    MemoryContractCompleteness, MemoryEndian, MemoryEventBinding, MemoryEventBindings,
    MemoryEventContract, MemoryEventDescriptor, MemoryEventInputs, MemoryEventKind,
    MemoryEventRequirements, MemoryOrdering, MemoryPrivilegePolicy, MemoryValidationError,
    MemoryValidationReport, MemoryVolatility, ReservationAction, ReservationId,
    StructuredStoreMember, TransferMask, TransferMaskUnit,
};
pub use mode::{CpuMode, DecoderModeId, DynamicModeProvider, ModeDesc, ModeProfile, SegSemantics};
pub use opaque::{
    OpaqueAddressSpace, OpaqueBitWidth, OpaqueChoice, OpaqueControlBehavior, OpaqueExecutionId,
    OpaqueExpansion, OpaqueFamily, OpaqueFault, OpaqueFaultBehavior, OpaqueFaultBehaviorRef,
    OpaqueFaultKind, OpaqueFaultKindRef, OpaqueFaultRef, OpaqueInput, OpaqueInputRole,
    OpaqueIntrinsic, OpaqueIntrinsicIdentity, OpaqueIntrinsicIdentityRef, OpaqueIntrinsicSpec,
    OpaqueIntrinsicSpecRef, OpaqueIntrinsicTemplateRef, OpaqueMemoryBehavior,
    OpaqueMemoryBehaviorRef, OpaqueMemoryEvent, OpaqueMemoryEventRef, OpaqueOutput,
    OpaqueOutputContract, OpaqueOutputRole, OpaqueOutputState, OpaqueReasonCode,
    OpaqueRegisterEffect, OpaqueRegisterEffectKind, OpaqueRegisterTarget, OpaqueValidationError,
    OpaqueValueRef,
};
pub use operand::{
    AddrSpace, DecodedImmediate, DecodedImmediateError, ImmediateNarrowingError, MemoryView,
    OperandStackEffect, OperandView, Segment, SystemRegisterSelector, SystemRegisterSelectorError,
    Writeback,
};
pub use ops::{
    compare_add_condition_holds, AtomicOp, BinOp, CmpOp, FpCmp, FpExceptionFlags, FpOp, FpUnOp,
    MemOrdering, ReduceKind, RoundMode, UnOp,
};
pub use performance::{
    AddressingPredicate, AddressingScenario, CacheLevel, ConditionPredicate, CostBound,
    CostBoundError, Cycles, CyclesPerInstruction, DataDependence, DecoratorKind, DependencyKind,
    DisplacementClass, FetchBoundaryRestriction, FormPredicate, FusionEffect, FusionPlacement,
    InstructionFormId, InstructionPerformance, InstructionScenario, LatencyEdge,
    MacroFusionRestrictions, MacroFusionRule, MicroFusionKind, MicroFusionRule,
    MicroFusionSelection, MicroarchitectureId, OperandRole, PerformanceField,
    PerformanceFieldProvenance, PerformanceProvenance, PerformanceValidationError,
    PipelineDomainCounts, PipelineUopCounts, ProvenanceKind, Rational, RationalError,
    ResourceAlternative, ResourceId, ResourceUsage, RoundingScenario, ScenarioCompatibility,
    ScenarioFact, ScenarioOperandKind, ScenarioPredicate, ScenarioValidationError, ThroughputCosts,
    UnlaminationRule, ValueClass,
};
pub use program_builder::{
    BinaryToDestinationSpec, BuiltSemProgram, CompareToDestinationSpec, ProgramSlot, ProgramValue,
    SemProgramBuildError, SemProgramBuilder, StraightLineProgramSpec, UnaryToDestinationSpec,
};
pub use program_effects::{
    check_faithful_program_effects, check_faithful_program_effects_for_insn,
    check_faithful_program_effects_for_insn_with_limits,
    check_faithful_program_effects_with_limits, infer_flag_effects_for_insn,
    infer_flag_effects_for_insn_with_limits, infer_program_effects, infer_program_effects_for_insn,
    infer_program_effects_for_insn_with_limits, infer_program_effects_with_limits, EffectCertainty,
    EffectDimensions, ProgramEffectDeclarationMismatch, ProgramEffectMismatch,
    ProgramEffectSummary, ProgramEffectValidationError, ProgramEffectWidth, ProgramFailureOrdering,
    ProgramFaultEffect, ProgramFaultKind, ProgramFaultSource, ProgramFenceEffect,
    ProgramFlagEffect, ProgramFlagEffectKind, ProgramFlagTarget, ProgramMemoryEffect,
    ProgramMemoryOrdering, ProgramMemorySource, ProgramOperandEffect, ProgramOperandEffectKind,
    ProgramOrderedEffect, ProgramOrderingEffect, ProgramRegisterEffect, ProgramRegisterEffectKind,
    ProgramRegisterTarget,
};
pub use program_format::{display_sem_program, SemProgramDisplay};
pub use provenance::{
    PcDerivedConstantOrigin, ProgramCounterBase, ProgramCounterDependencies, SemanticOperandRole,
    SemanticOperandSite, SemanticPathElement, SemanticProgramIdentity, SemanticProgramIdentityRef,
    SemanticProgramRevision, SemanticSite, SemanticSiteError, SemanticSiteRef,
    SemanticSiteRefinement,
};
pub use register::{
    IndexedRegisterBank, IndexedRegisterBankError, PrivilegeClass, RegisterBank, RegisterDesc,
    RegisterFile, RegisterId, RegisterRole, RegisterWritePolicy, SubRegMap, WriteRules,
};
pub use segmentation::{
    ExtentCond, ExtentExpr, OpaqueAccessExtent, SegmentAccess, SegmentCacheLayout,
    SegmentationModel, SEGMENTED_LINEAR_BITS,
};
pub use sm4_tables::SM4_SBOX;
pub use types::{BinaryMode, Endian, ValueType, VecElem};
pub use vm::{
    run as run_program, run_checked as run_program_checked, run_repeat_program_with_limits,
    run_with_limits as run_program_with_limits,
    run_with_prologue_with_limits as run_program_with_prologue_with_limits, AtomicEventSpec,
    BuildPred, CompareExchangeFailureOrderingSource, CondSrc, ControlCaseSpec, ControlCaseSpecRef,
    EffectSpec, EffectSpecRef, FenceSpec, ImmExpr, ImmExprRef, MemoryOrderingSource, MicroOp,
    MicroOpRef, MvexPred, ProgramFidelity, RegRef, RepeatProgramPart, RoundSrc, SemProgram,
    SemProgramRef, Slot, TargetSpec, TargetSpecRef, TrapPayloadSpec,
};
#[cfg(feature = "serde")]
pub use vm_owned::{
    ExecutableControlEffect, ExecutableProgram, ExecutableProgramError, ExecutableRepeatProgram,
    ExecutableRunError, OwnedControlCaseSpec, OwnedProgram, OwnedSwitchCases,
    RuntimeInstructionExecutionToken, RuntimeProgramEmitter,
};
pub use vm_verify::{
    verify_program, verify_program_for_insn, verify_program_for_insn_with_limits,
    verify_program_ref_for_insn_with_limits, verify_program_ref_with_limits,
    verify_program_with_limits, MicroOpPath, PartialOpRequirement, SlotAccess, VerifyDiagnostic,
    VerifyErrorKind, VerifyErrors, VerifyObligation, VerifyPathElement, VerifyReport,
};
#[cfg(feature = "serde")]
pub use write_hook::OwnedWriteHook;
pub use write_hook::{
    apply_write_hook, RegisterClassSpec, WriteHookError, WriteHookListSpill, WriteHookRef,
    HOOK_GUARD_SLOT, HOOK_TARGET_OPERAND,
};
