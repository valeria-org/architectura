//! Typed, ordered semantic IR between architecture lifting and target backends.
//!
//! [`RtlEmitter`] captures an instruction without losing register-read timing or
//! value widths. [`Fragment::optimize`] performs conservative, backend-neutral
//! normalization while retaining every potentially faulting or observable node.
//! The optimized fragment can then be [`Fragment::replay`]ed into any
//! [`architectura_core::IrEmitter`].
//! [`Fragment::event_graph`] exposes stable node and terminal event identities,
//! typed value/address/control dependencies, and explicit effect/fault order.
//!
//! [`lift_reachable_stateful`] builds a state-keyed, multi-mode reachable CFG;
//! [`lift_reachable_stateless`] is its `NoState` convenience wrapper. [`Function`] then
//! provides register/stack SSA analyses and specialized normalization passes,
//! while [`Function::replay_cfg`] lowers raw architectural effects and
//! [`Function::replay_register_ssa`] lowers executable state-threaded register
//! SSA into backend-neutral CFG sinks.

mod artifact;
mod bundle;
mod capabilities;
mod cfg;
mod driver;
mod emitter;
mod event;
mod expression;
mod fidelity;
mod fingerprint;
mod function;
mod function_replay;
mod general_memory;
#[cfg(all(test, feature = "x86", feature = "record"))]
mod guarded_register_tests;
#[cfg(all(test, feature = "x86", feature = "record"))]
mod guest_atomicity_tests;
mod image_memory;
mod incompleteness;
#[allow(clippy::module_inception)]
mod ir;
mod memory;
mod memory_dependency;
mod observation;
mod optimize;
#[cfg(feature = "simplify")]
pub(crate) use optimize::expression_key;
mod origin;
mod pipeline;
mod register;
mod replay;
mod sccp;
mod slice;
mod ssa;
mod ssa_replay;
mod ssa_validation;
mod summary;
mod transaction;

pub use architectura_core::SemanticProgramIdentity;

pub use artifact::{
    ArtifactError, ArtifactLimits, ArtifactMappingPass, ArtifactMappingPosition, ArtifactRootRole,
    ArtifactSourceIdentity, ArtifactVersionSide, BehaviorClaim, BehaviorClaimScope,
    FragmentArtifactMapping, FragmentArtifactMappingEntry, FragmentDeletedPureNode,
    FragmentMappingTimeline, FragmentNormalizationRecord, FragmentRootIdentity,
    FragmentRootMapping, FragmentRootRef, FunctionArtifactMapping, FunctionArtifactMappingEntry,
    FunctionDeletedPureNode, FunctionMappingTimeline, FunctionNormalizationRecord,
    FunctionRootIdentity, FunctionRootMapping, FunctionRootRef, NormalizationAssumption,
    NormalizationAssumptionKind, NormalizationGeneration, NormalizationProfile,
    NormalizationProfileIdentity, NormalizationProfileKind, NormalizationRecord,
    RetainedFragmentArtifact, RetainedFunctionArtifact,
};
pub use bundle::{
    BundleCommitPolicy, BundleGuardRelation, BundleLinkStateTiming, BundleMemberId,
    BundleMemberRole, BundleMemberSite, BundlePredicateCapture, OrderedBundle,
    OrderedBundleContract, OrderedBundleError, OrderedBundleId, OrderedBundleMember,
};
pub use capabilities::{ReplayCapabilities, ReplayCapability, ReplayRequirements};
pub use cfg::CfgCanonicalizeStats;
pub use driver::{
    lift_reachable_stateful, lift_reachable_stateful_with_origin_provider,
    lift_reachable_stateless, lift_reachable_stateless_with_origin_provider, CfgLiftConfig,
    CfgLiftError, CfgLiftFailure, CfgLiftOutcome, CfgLiftSnapshotDisposition,
    CfgLiftSnapshotMetadata, CfgLiftStats, ContextualDiscoveryState, DiscoveryContext,
    DiscoveryState, StatefulCfgLiftOutcome,
};
pub use emitter::{lift_repeat_part, RepeatCaptureError, RepeatPartError, RtlEmitter};
pub use event::{
    DependencyEdge, DependencyKind, DependencySource, EdgeOrigin, Event, EventClass, EventGraph,
    EventGraphError, EventId, EventIdentity, EventOperation, EventOrdinal, EventSite,
};
pub use expression::{ExpressionForwardConfig, ExpressionForwardStats};
pub use fidelity::{FidelityAnalysis, FidelityAnalysisError};
pub use fingerprint::{
    CanonicalFragmentEncoding, CanonicalFunctionEncoding, DecoderOptionSet, ExplicitInstanceField,
    FingerprintAlgorithm, FingerprintError, FingerprintLimits, FragmentFingerprintSchemaVersion,
    FragmentFingerprints, FunctionFingerprints, FunctionFragmentSite, FunctionInstanceKey,
    FunctionLiftInstanceFingerprint, FunctionSemanticDefinitionFingerprint,
    LiftInstanceFingerprint, LiftInstanceKey, SemanticDefinitionFingerprint, SpecificationRevision,
    CORE_SEMANTIC_WIRE_REVISION, FRAGMENT_FINGERPRINT_SCHEMA_NAME,
    FRAGMENT_FINGERPRINT_SCHEMA_VERSION, FUNCTION_FINGERPRINT_SCHEMA_NAME,
    FUNCTION_FINGERPRINT_SCHEMA_VERSION,
};
pub use function::{
    BasicBlock, BlockId, BlockValue, CfgTarget, Completion, ExceptionPriority, ExceptionalEdge,
    ExceptionalSite, Function, FunctionError, InstructionExecutionRegionEntryKind, Terminator,
};
pub use function_replay::{
    FunctionReplayError, FunctionReplaySink, ReplayedTarget, ReplayedTerminator,
};
pub use general_memory::{
    ConservativeMemoryError, ConservativeMemorySsa, ExceptionalMemorySsaState, MemoryCallSsa,
    MemoryClassId, MemoryClassSelection, MemoryClassState, MemoryPartitionPolicy,
    MemoryPartitioning, MemoryRequestEvent, MemoryRequestKind, MemoryToken, MemoryTokenPhi,
    MemoryTokenSite, PermittedMemoryMutation,
};
pub use image_memory::{ImageLoad, ImageLoadReport};
pub use incompleteness::{
    FrontierKind, FrontierTarget, IncompleteFrontier, IncompletenessError, IncompletenessLimits,
    IncompletenessReason, IncompletenessRecord, IncompletenessState, LiftingContextIdentity,
    LiftingIncompleteness, ObservationStatus,
};
pub use ir::{ConvertKind, FpUnaryKind, Fragment, Node, NodeId, TransactionRegionId, ValueId};
pub use memory::{
    MemoryDefSite, MemorySsaValue, MemoryValueInfo, StackByteOrigin, StackMemoryConfig,
    StackMemoryError, StackMemoryPhi, StackMemorySsa, StackMemoryStats, StackSlot,
};
pub use memory_dependency::{
    MemoryClassResolution, MemoryDependencyAccess, MemoryDependencyAccessKind,
    MemoryDependencyClass, MemoryDependencyClasses, MemoryDependencyEdge, MemoryDependencyError,
    MemoryDependencyFallbackReason, MemoryDependencyGraph, MemoryDependencyLimitKind,
    MemoryDependencyLimits, MemoryDependencyQuery, MemoryDependencyRange, MemoryDependencyScope,
    MemoryDependencyScopes, MemoryDependencySlice, MemoryRangeCoverage, MemoryRangeUnknownReason,
    MemoryUnitSpan,
};
pub use observation::{
    AssumptionId, AssumptionValue, ControlObservation, ControlObservationCompleteness,
    ExecutionObservation, MemoryObservation, MemoryObservationId, MemoryObservationKind,
    ObservationAssumption, ObservationAssumptionSet, ObservationBinding, ObservationBindingRole,
    ObservationBindingSite, ObservationBindingSource, ObservationError, ObservationFactField,
    ObservationId, ObservationLimits, ObservationMoment, ObservationSchemaVersion, ObservationSet,
    ObservationTimestamp, ObservedBitVector, ObservedControlKind, ObservedControlSuccessor,
    ObservedFetchVisibility, StateObservationId, StateObservationKind, StateValueObservation,
    TraceOccurrence, TraceOrdinal, TraceSequence, OBSERVATION_SCHEMA_NAME,
    OBSERVATION_SCHEMA_VERSION,
};
pub use optimize::{OptimizeConfig, OptimizeStats, ValidationError};
pub use origin::{
    ArchitectureIdentity, DecodeContextIdentity, ExternalOriginIdentity, FragmentEventMapping,
    FragmentOriginMapping, FragmentTransformMappings, FragmentValueMapping,
    FunctionDeletedPureMapping, FunctionEventMapping, FunctionOriginMapping,
    FunctionTransformMappings, FunctionTransformPass, FunctionTransformStage, FunctionValueMapping,
    FunctionValueSite, InstructionOrigin, ObservationCompleteness, OriginGraph, OriginGraphError,
    OriginId, OriginLimits, OriginNode, OriginNodeKind, OriginOptional, OriginSupplement,
    OriginSupplementApplyError, OriginSupplementPlacement, OriginSupplementProvider,
    OriginSupplementRequest, OriginSupplementSite, OriginTruncationReason,
};
pub use pipeline::{FunctionOptimizeConfig, FunctionOptimizePasses, FunctionOptimizeStats};
pub use register::{
    register_view, ExceptionalStateRoots, ExitKind, ExitLiveness, ExitLivenessPolicy, ExitRoots,
    MemoryObservationRoots, ParentReg, RegisterDceConfig, RegisterDcePolicyError, RegisterDceStats,
    RegisterView, WriteKind,
};
pub use replay::{ReplayError, ReplayedFragment};
pub use sccp::{CfgSimplifyStats, RegisterConstant, RegisterSccpStats};
pub use slice::{BackwardSlice, BackwardSliceError, SliceEdgeKinds, SliceRoot};
pub use ssa::{
    NodeSite, RegisterClobberSsa, RegisterPhi, RegisterSsa, RegisterWriteSsa, SsaDefSite, SsaEdge,
    SsaEdgeKind, SsaIncoming, SsaValue, SsaValueInfo,
};
pub use ssa_replay::{
    CallMemoryEffect, CallSite, CallSummary, CallSummaryProvider, ConservativeCallSummaries,
    DynamicFpBinOpRequest, DynamicFpFmaRequest, DynamicFpOptionalStatus, DynamicFpUnaryRequest,
    EdgeArguments, EdgeAssignment, RegisterAccessSite, RegisterSsaReplayError,
    RegisterSsaReplaySink, RegisterState, RegisterValue, SsaTarget, SsaTerminator, UnknownReason,
};
pub use ssa_validation::{DerivedSsaComponent, DerivedSsaValidationError};
pub use summary::{
    CfgBlockEffectSummary, CfgEffectSummary, CfgEffectSummaryError, CfgSummaryEdge,
    CfgSummaryEdgeKind, CfgSummaryJoin, CfgSummaryLoop, EffectBoundary, EffectBoundaryKind,
    EffectSummary, EffectSummaryConfig, EffectSummaryError, ExplicitFaultEffect, FaultBehavior,
    MemoryEffect, OutputInfluence, PreservedRegisterSlice, RegisterAccess, RegisterBankLayout,
    RegisterLayout, RegisterNormalization, RegisterObservation, RegisterReadEffect, RegisterSlice,
    RegisterWriteEffect, RequirementEffect, SummaryFragment, SummaryPosition, SummarySite,
    SummaryValue, UncertaintyEffect,
};
pub use transaction::{
    ExceptionalMemoryState, MemoryEffectSite, MemoryMutation, MemoryMutationKind,
};

#[cfg(all(test, feature = "x86"))]
pub(crate) fn test_memory_request(data_width_bits: u16) -> architectura_core::MemoryAccessRequest {
    architectura_core::MemoryAccessRequest::new(
        architectura_core::AddrSpace::Data,
        64,
        data_width_bits,
        8,
        architectura_core::MemoryEndian::Little,
    )
}

#[cfg(all(test, feature = "x86"))]
pub(crate) fn test_decode_edge() -> architectura_core::MaterializedDecodeEdge {
    test_decode_edge_with(
        architectura_core::DecodeTransitionIntent::Preserve,
        None,
        None,
    )
}

#[cfg(all(test, feature = "x86"))]
pub(crate) fn test_decode_edge_with(
    intent: architectura_core::DecodeTransitionIntent,
    direct_target: Option<u64>,
    dynamic_mode: Option<architectura_core::CpuMode>,
) -> architectura_core::MaterializedDecodeEdge {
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
        intent,
        direct_target,
        dynamic_mode,
        &crate::x86::X86_MANIFEST,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .expect("test decode edge materializes")
    .0
}

#[cfg(all(test, feature = "x86"))]
pub(crate) fn test_cfg_block(block: BlockId) -> CfgTarget {
    CfgTarget::Block {
        block,
        context: test_decode_edge(),
    }
}

#[cfg(all(test, feature = "x86"))]
pub(crate) fn test_cfg_direct(va: u64) -> CfgTarget {
    CfgTarget::Direct {
        va,
        context: test_decode_edge(),
    }
}

#[cfg(all(test, feature = "x86", feature = "record"))]
pub(crate) fn test_control_case(value: u64, bits: u16) -> architectura_core::ControlCaseConstant {
    architectura_core::ControlCaseConstant::try_u64(
        value,
        bits,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .expect("valid test control-case constant")
}

#[cfg(all(test, feature = "x86", feature = "record"))]
mod tests {
    use crate::record::{ActionRecorder, SemanticAction, ValueRef};
    use architectura_core::{
        BinOp, ChoiceDomain, ChoiceId, ChoiceKey, ChoiceKind, ChoiceScope, ChoiceTemplate,
        ChoiceValidationError, ControlEffect, IrEmitter, OpaqueIntrinsic, OpaqueRegisterEffect,
        OpaqueRegisterEffectKind, OpaqueRegisterTarget, RegisterDesc, Target,
    };

    #[derive(Default)]
    struct MutationSentinel {
        mutations: usize,
    }

    impl MutationSentinel {
        fn touch(&mut self) -> u8 {
            self.mutations += 1;
            0
        }
    }

    impl IrEmitter for MutationSentinel {
        type Value = u8;

        fn begin_instruction(&mut self) {
            self.mutations += 1;
        }

        fn temp(&mut self, _bits: u16) -> Self::Value {
            self.touch()
        }

        fn choice(&mut self, _request: architectura_core::ChoiceRequest) -> Self::Value {
            self.touch()
        }

        fn imm(&mut self, _value: u64, _bits: u16) -> Self::Value {
            self.touch()
        }

        fn reg(&mut self, _reg: RegisterDesc) -> Self::Value {
            self.touch()
        }

        fn binop(
            &mut self,
            _op: BinOp,
            _a: Self::Value,
            _b: Self::Value,
            _bits: u16,
        ) -> Self::Value {
            self.touch()
        }

        fn unop(
            &mut self,
            _op: architectura_core::UnOp,
            _a: Self::Value,
            _bits: u16,
        ) -> Self::Value {
            self.touch()
        }

        fn compare(
            &mut self,
            _op: architectura_core::CmpOp,
            _a: Self::Value,
            _b: Self::Value,
        ) -> Self::Value {
            self.touch()
        }

        fn zext(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.touch()
        }

        fn sext(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.touch()
        }

        fn trunc(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.touch()
        }

        fn load(
            &mut self,
            _addr: Self::Value,
            _request: architectura_core::MemoryAccessRequest,
        ) -> Self::Value {
            self.touch()
        }

        fn store(
            &mut self,
            _addr: Self::Value,
            _value: Self::Value,
            _request: architectura_core::MemoryAccessRequest,
        ) {
            self.mutations += 1;
        }

        fn write_reg(&mut self, _reg: RegisterDesc, _value: Self::Value) {
            self.mutations += 1;
        }

        fn select(
            &mut self,
            _cond: Self::Value,
            _if_true: Self::Value,
            _if_false: Self::Value,
        ) -> Self::Value {
            self.touch()
        }

        fn opaque_intrinsic(
            &mut self,
            _descriptor: OpaqueIntrinsic,
            _args: &[Self::Value],
        ) -> smallvec::SmallVec<[Self::Value; 4]> {
            self.mutations += 1;
            smallvec::SmallVec::new()
        }

        fn fault(&mut self, _kind: architectura_core::FaultKind) {
            self.mutations += 1;
        }
    }

    use super::*;

    fn reg(cid: u32, bits: u16) -> RegisterDesc {
        RegisterDesc::physical(cid, 1, bits)
    }

    #[test]
    fn constants_aliases_and_dead_pure_nodes_collapse() {
        let mut e = RtlEmitter::new();
        let a = e.imm(0xf0, 8);
        let b = e.imm(0x20, 8);
        let sum = e.binop(BinOp::Add, a, b, 8); // 0x10 modulo 8 bits
        let zero = e.imm(0, 8);
        let alias = e.binop(BinOp::Add, sum, zero, 8);
        let dead_reg = e.reg(reg(9, 8));
        let one = e.imm(1, 8);
        let _dead = e.binop(BinOp::Add, dead_reg, one, 8);
        e.write_reg(reg(0, 8), alias);
        let mut fragment = e.finish_legacy(ControlEffect::FallThrough);

        let stats = fragment.optimize(OptimizeConfig::default()).unwrap();
        assert!(stats.constants_folded >= 1);
        assert!(stats.aliases_eliminated >= 1);
        assert!(stats.dead_nodes_eliminated >= 3);
        assert_eq!(fragment.nodes.len(), 2);
        assert!(matches!(fragment.nodes[0], Node::Const { value: 0x10, .. }));
        assert!(matches!(fragment.nodes[1], Node::WriteReg { .. }));
    }

    #[test]
    fn exact_wide_constants_fold_but_partial_operations_remain_explicit() {
        let mut emitter = RtlEmitter::new();
        let left = emitter.imm_wide(&[u64::MAX, u64::MAX, 0], 129);
        let one = emitter.imm_wide(&[1, 0, 0], 129);
        let sum = emitter.binop(BinOp::Add, left, one, 129);
        let ordered = emitter.compare(architectura_core::CmpOp::ULt, one, left);
        let narrow_negative = emitter.imm(0x80, 8);
        let extended = emitter.sext(narrow_negative, 129);
        emitter.write_reg(reg(0, 129), sum);
        emitter.write_reg(reg(1, 1), ordered);
        emitter.write_reg(reg(2, 129), extended);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        fragment.optimize(OptimizeConfig::default()).unwrap();
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::WideConst { limbs, bits: 129, .. } if limbs == &[0, 0, 1]
        )));
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::WideConst { limbs, bits: 129, .. }
                if limbs == &[0xffff_ffff_ffff_ff80, u64::MAX, 1]
        )));
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { value: 1, .. })));

        let mut emitter = RtlEmitter::new();
        let value = emitter.imm_wide(&[0x55, 0, 0], 129);
        let count = emitter.imm_wide(&[129, 0, 0], 129);
        let shifted = emitter.binop(BinOp::Shl, value, count, 129);
        emitter.write_reg(reg(0, 129), shifted);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        fragment.optimize(OptimizeConfig::default()).unwrap();
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::BinOp {
                op: BinOp::Shl,
                bits: 129,
                ..
            }
        )));
    }

    #[test]
    fn typed_lane_nodes_validate_replay_and_fold_without_opaque_intrinsics() {
        let mut emitter = RtlEmitter::new();
        let vector = emitter.imm_wide(&[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210], 128);
        let element = emitter.imm(0xbeef, 16);
        let inserted = emitter.insert_element(vector, element, 3, 128);
        let extracted = emitter.extract_element(inserted, 3, 16);
        emitter.write_reg(reg(0, 128), inserted);
        emitter.write_reg(reg(1, 16), extracted);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.validate().unwrap();
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::InsertElement { lane: 3, .. })));
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::ExtractElement { lane: 3, .. })));
        assert!(!fragment.nodes.iter().any(|node| {
            matches!(
                node,
                Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. }
                    if descriptor.identity.name.starts_with("vec.")
            )
        }));

        let mut target = RtlEmitter::new();
        let replayed = fragment.replay_with_values(&mut target).unwrap();
        let replayed = target.finish(replayed.into_control());
        replayed.validate().unwrap();
        assert_eq!(
            replayed
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::InsertElement { .. }))
                .count(),
            1
        );
        assert_eq!(
            replayed
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::ExtractElement { .. }))
                .count(),
            1
        );

        let mut optimized = fragment.clone();
        optimized.optimize(OptimizeConfig::default()).unwrap();
        assert!(!optimized.nodes.iter().any(|node| matches!(
            node,
            Node::InsertElement { .. } | Node::ExtractElement { .. }
        )));
        assert!(optimized
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { value: 0xbeef, .. })));
    }

    #[test]
    fn typed_lane_admission_rejects_out_of_bounds_and_width_forgery() {
        let mut emitter = RtlEmitter::new();
        let vector = emitter.temp(128);
        let element = emitter.temp(16);
        let inserted = emitter.insert_element(vector, element, 7, 128);
        let extracted = emitter.extract_element(inserted, 7, 16);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.validate().unwrap();

        let mut bad_lane = fragment.clone();
        let Node::ExtractElement { lane, .. } = bad_lane
            .nodes
            .iter_mut()
            .find(|node| matches!(node, Node::ExtractElement { .. }))
            .unwrap()
        else {
            unreachable!()
        };
        *lane = u32::MAX;
        assert!(matches!(
            bad_lane.validate(),
            Err(ValidationError::LaneOutOfBounds {
                operation: "ExtractElement",
                ..
            })
        ));

        let mut bad_width = fragment;
        let Node::InsertElement { total_bits, .. } = bad_width
            .nodes
            .iter_mut()
            .find(|node| matches!(node, Node::InsertElement { .. }))
            .unwrap()
        else {
            unreachable!()
        };
        *total_bits = 64;
        assert!(matches!(
            bad_width.validate(),
            Err(ValidationError::NodeWidthMismatch {
                operation: "InsertElement",
                role: "packed input",
                ..
            })
        ));

        let _ = extracted;
    }

    #[test]
    fn terminator_value_rewrite_covers_every_value_position() {
        let original = BlockValue {
            fragment: 2,
            value: ValueId(3),
        };
        let indirect = || CfgTarget::Indirect {
            value: Some(original),
            context: crate::ir::test_decode_edge(),
        };
        let mut terminators = [
            Terminator::Jump(indirect()),
            Terminator::Branch {
                condition: Some(original),
                taken: indirect(),
                fallthrough: indirect(),
            },
            Terminator::Switch {
                selector: Some(original),
                cases: vec![(crate::ir::test_control_case(7, 8), indirect())],
                default: indirect(),
            },
            Terminator::Call {
                target: indirect(),
                continuation: Some(indirect()),
            },
            Terminator::Return {
                target: Some(original),
            },
            Terminator::Repeat {
                continuation: indirect(),
            },
        ];
        let remapped = BlockValue {
            fragment: 2,
            value: ValueId(13),
        };
        let mut rewrites = 0;

        for terminator in &mut terminators {
            terminator.rewrite_values(|value| {
                assert_eq!(value, original);
                rewrites += 1;
                remapped
            });
        }

        assert_eq!(rewrites, 11);
        assert!(matches!(
            terminators[4],
            Terminator::Return {
                target: Some(value)
            } if value == remapped
        ));
    }

    #[test]
    fn canonical_gvn_merges_expressions_using_one_stable_choice() {
        let mut e = RtlEmitter::new();
        let a = e.reg(reg(0, 64));
        let b = e.reg(reg(1, 64));
        let first = e.binop(BinOp::Add, a, b, 64);
        let second = e.binop(BinOp::Add, b, a, 64);
        e.write_reg(reg(2, 64), first);
        e.write_reg(reg(3, 64), second);
        let choice = e.choice(ChoiceTemplate::unspecified().resolve(64));
        let choice_first = e.binop(BinOp::Add, choice, a, 64);
        let choice_second = e.binop(BinOp::Add, choice, a, 64);
        e.write_reg(reg(4, 64), choice_first);
        e.write_reg(reg(5, 64), choice_second);
        let mut fragment = e.finish_legacy(ControlEffect::FallThrough);

        let stats = fragment.optimize(OptimizeConfig::default()).unwrap();
        assert_eq!(stats.expressions_canonicalized, 3);
        assert_eq!(stats.common_subexpressions_eliminated, 2);
        assert_eq!(
            fragment
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::BinOp { op: BinOp::Add, .. }))
                .count(),
            2,
            "both ordinary and stable-choice-dependent duplicates are removed"
        );
    }

    #[test]
    fn fragment_validation_rejects_invalid_choice_identity_width_and_domain() {
        const CONFLICT: &[u64] = &[1];

        let mut emitter = RtlEmitter::new();
        let choice = emitter.choice(ChoiceTemplate::unspecified().resolve(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut bad_identity = fragment.clone();
        let Node::Choice { spec, .. } = &mut bad_identity.nodes[0] else {
            panic!("expected choice node");
        };
        spec.id = ChoiceId(choice.0 + 1);
        assert_eq!(
            bad_identity.validate(),
            Err(ValidationError::ChoiceIdentityMismatch(choice))
        );

        let mut bad_width = fragment.clone();
        let Node::Choice { spec, .. } = &mut bad_width.nodes[0] else {
            panic!("expected choice node");
        };
        spec.request.bits = 16;
        assert_eq!(
            bad_width.validate(),
            Err(ValidationError::ChoiceWidthMismatch {
                value: choice,
                declared: 16,
                actual: 8,
            })
        );

        let mut invalid_domain_emitter = RtlEmitter::new();
        let invalid = invalid_domain_emitter.choice(
            ChoiceTemplate::new(
                ChoiceKind::ConstrainedUnpredictable,
                ChoiceScope::ProducedValue,
                None,
                ChoiceDomain::Masked {
                    known_zero: CONFLICT,
                    known_one: CONFLICT,
                },
            )
            .resolve(8),
        );
        let invalid_domain = invalid_domain_emitter.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            invalid_domain.validate(),
            Err(ValidationError::InvalidChoice {
                value: invalid,
                error: ChoiceValidationError::ConflictingKnownBits,
            })
        );

        let mut missing_key_emitter = RtlEmitter::new();
        let missing_key = missing_key_emitter.choice(
            ChoiceTemplate::new(
                ChoiceKind::ImplementationDefined,
                ChoiceScope::MachineProfile,
                None,
                ChoiceDomain::Any,
            )
            .resolve(8),
        );
        let missing_key_fragment = missing_key_emitter.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            missing_key_fragment.validate(),
            Err(ValidationError::InvalidChoice {
                value: missing_key,
                error: ChoiceValidationError::MissingCorrelationKey,
            })
        );
    }

    #[test]
    fn persistent_choice_compatibility_and_environment_are_admitted_before_replay() {
        let request = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::MachineProfile,
            Some(ChoiceKey::new(0x51)),
            ChoiceDomain::Any,
        );
        let mut incompatible = RtlEmitter::new();
        let _dead_first = incompatible.choice(request.resolve(8));
        let _dead_second = incompatible.choice(request.resolve(16));
        let incompatible = incompatible.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            incompatible.validate(),
            Err(ValidationError::IncompatiblePersistentChoice {
                scope: ChoiceScope::MachineProfile,
                key,
                first: EventId(0),
                second: EventId(1),
            }) if key == ChoiceKey::new(0x51)
        ));

        let mut source = RtlEmitter::new();
        let _dead = source.choice(request.resolve(8));
        let fragment = source.finish_legacy(ControlEffect::FallThrough);
        let mut sink = MutationSentinel::default();
        assert!(matches!(
            fragment.replay(&mut sink),
            Err(ReplayError::PersistentChoiceBinding(
                architectura_core::ChoiceBindingError::MissingEnvironment {
                    scope: ChoiceScope::MachineProfile,
                    key,
                }
            )) if key == ChoiceKey::new(0x51)
        ));
        assert_eq!(sink.mutations, 0);
    }

    fn requirement_fragment(pred: Option<u64>, reason: &'static str) -> Fragment {
        let mut e = RtlEmitter::new();
        assert!(e.preserves_requirements());
        let pred = match pred {
            Some(value) => e.imm(value, 1),
            None => {
                let flag = e.reg(reg(3, 8));
                let zero = e.imm(0, 8);
                e.compare(architectura_core::CmpOp::Eq, flag, zero)
            }
        };
        e.require(pred, reason);
        let one = e.imm(0x11, 8);
        e.write_reg(reg(4, 8), one);
        e.finish_legacy(ControlEffect::FallThrough)
    }

    #[test]
    fn requirements_are_typed_ordered_nodes_that_replay_and_refuse_silent_assumption() {
        const REASON: &str = "test model needs r3 = 0";
        let fragment = requirement_fragment(None, REASON);
        fragment.validate().unwrap();
        let (event, pred) = fragment
            .nodes_with_ids()
            .find_map(|(event, node)| match node {
                Node::Require { pred, reason } => {
                    assert_eq!(*reason, REASON);
                    Some((event, *pred))
                }
                _ => None,
            })
            .expect("RtlEmitter retains the requirement");
        assert!(!fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Require { .. }) && node.may_fault()));
        let graph = fragment.event_graph().unwrap();
        assert!(graph.dependencies().iter().any(
            |edge| edge.target == event && edge.kind == DependencyKind::ControlPredicate(pred)
        ));

        // A predicate that is not one bit wide is invalid.
        let mut wide = fragment.clone();
        let narrow = wide
            .nodes
            .iter_mut()
            .find_map(|node| match node {
                Node::Require { pred, .. } => Some(pred),
                _ => None,
            })
            .unwrap();
        *narrow = ValueId(0);
        assert!(matches!(
            wide.validate(),
            Err(ValidationError::NodeWidthMismatch {
                operation: "Require",
                ..
            })
        ));

        // Replay preserves the requirement and its reason.
        let mut recorder = ActionRecorder::new();
        let control = fragment.replay(&mut recorder).unwrap();
        assert!(recorder.actions.iter().any(|action| matches!(
            action,
            SemanticAction::Require { reason, .. } if reason == REASON
        )));
        recorder.finish(control).unwrap().validate().unwrap();

        // An emitter that would silently assume the predicate is refused
        // before any mutation.
        let mut sink = MutationSentinel::default();
        assert!(!sink.preserves_requirements());
        assert!(matches!(
            fragment.replay(&mut sink),
            Err(ReplayError::RequirementUnsupported { reason }) if reason == REASON
        ));
        assert_eq!(sink.mutations, 0);

        // The reason is part of the semantic definition.
        let limits = FingerprintLimits::STANDARD;
        assert_ne!(
            fragment.semantic_definition_fingerprint(limits).unwrap(),
            requirement_fragment(None, "another reason")
                .semantic_definition_fingerprint(limits)
                .unwrap()
        );

        // Summaries expose it as its own boundary kind, not as a fault.
        let summary = fragment
            .effect_summary(EffectSummaryConfig::raw(&[]))
            .unwrap();
        let requirement = summary
            .boundaries()
            .iter()
            .find_map(|boundary| match &boundary.kind {
                EffectBoundaryKind::Requirement(effect) => Some((boundary, *effect)),
                _ => None,
            })
            .expect("summary requirement boundary");
        assert_eq!(requirement.1.reason, REASON);
        assert!(requirement.0.fault_behavior().is_none());
    }

    #[test]
    fn write_probes_are_non_mutating_memory_events_with_write_probe_summaries() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let cond = emitter.reg(RegisterDesc::physical(0, 0, 1));
        emitter.probe_write(address, None, crate::ir::test_memory_request(32));
        emitter.probe_write(
            address,
            Some(cond),
            crate::ir::test_memory_request(32).conventional_guarded_store(),
        );
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.validate().unwrap();

        let probes: Vec<_> = fragment
            .nodes_with_ids()
            .filter_map(|(event, node)| match node {
                Node::ProbeWrite { cond, .. } => Some((event, *cond)),
                _ => None,
            })
            .collect();
        assert_eq!(probes.len(), 2);
        let graph = fragment.event_graph().unwrap();
        for (event, probe_cond) in &probes {
            let operation = fragment.event(*event).unwrap().operation;
            assert!(operation.is_memory_event());
            assert!(!operation.mutates_memory());
            assert!(matches!(
                operation,
                crate::ir::EventOperation::Node(node) if node.may_fault()
            ));
            assert!(
                graph
                    .dependencies()
                    .iter()
                    .any(|edge| edge.target == *event
                        && edge.kind == DependencyKind::Address(address))
            );
            let has_predicate_edge = graph.dependencies().iter().any(|edge| {
                edge.target == *event && edge.kind == DependencyKind::ControlPredicate(cond)
            });
            assert_eq!(has_predicate_edge, probe_cond.is_some());
        }

        let summary = fragment
            .effect_summary(EffectSummaryConfig::raw(&[]))
            .unwrap();
        let effects: Vec<_> = summary.memory_effects().map(|(_, effect)| effect).collect();
        assert_eq!(effects.len(), 2);
        for effect in &effects {
            assert_eq!(effect.kind, architectura_core::MemoryEventKind::WriteProbe);
            assert!(effect.data_inputs.is_empty());
            assert!(effect.outputs.is_empty());
            assert_eq!(effect.contract.request().data_width_bits, 32);
        }
        assert!(effects[0].contract.inputs().predicate.is_none());
        assert!(effects[1].contract.inputs().predicate.is_some());
    }

    #[test]
    fn optimizer_drops_only_proven_true_requirements() {
        let count = |fragment: &Fragment| {
            fragment
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::Require { .. }))
                .count()
        };
        let mut proven = requirement_fragment(Some(1), "always");
        proven.optimize(OptimizeConfig::default()).unwrap();
        assert_eq!(count(&proven), 0);
        proven.validate().unwrap();

        for pred in [Some(0), None] {
            let mut kept = requirement_fragment(pred, "kept");
            kept.optimize(OptimizeConfig::default()).unwrap();
            assert_eq!(count(&kept), 1, "{pred:?}");
            kept.validate().unwrap();
            // The guarded write stays after the requirement.
            let require = kept
                .nodes
                .iter()
                .position(|node| matches!(node, Node::Require { .. }))
                .unwrap();
            let write = kept
                .nodes
                .iter()
                .position(|node| matches!(node, Node::WriteReg { .. }))
                .unwrap();
            assert!(require < write);
        }
    }

    #[test]
    fn fragment_replay_keeps_choice_uses_stable_and_choice_sites_distinct() {
        let mut emitter = RtlEmitter::new();
        let request = ChoiceTemplate::new(
            ChoiceKind::Unspecified,
            ChoiceScope::InstructionExecution,
            Some(ChoiceKey::new(7)),
            ChoiceDomain::Any,
        )
        .resolve(32);
        let first = emitter.choice(request);
        let second = emitter.choice(request);
        let first_twice = emitter.binop(BinOp::Add, first, first, 32);
        let both = emitter.binop(BinOp::Xor, first, second, 32);
        emitter.write_reg(reg(0, 32), first_twice);
        emitter.write_reg(reg(1, 32), both);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.validate().unwrap();

        let mut recorder = ActionRecorder::new();
        fragment.replay(&mut recorder).unwrap();

        let mut binops = recorder
            .actions
            .iter()
            .filter(|action| matches!(action, SemanticAction::BinOp { .. }));
        let SemanticAction::BinOp {
            a: first_left,
            b: first_right,
            ..
        } = binops.next().expect("first choice-dependent operation")
        else {
            panic!("expected first choice-dependent operation");
        };
        assert_eq!(
            first_left, first_right,
            "all uses of one produced choice must replay as one stable value"
        );

        let SemanticAction::BinOp {
            a: second_left,
            b: second_right,
            ..
        } = binops.next().expect("second choice-dependent operation")
        else {
            panic!("expected second choice-dependent operation");
        };
        assert_eq!(second_left, first_left);
        assert_ne!(
            second_left, second_right,
            "distinct choice-producing sites retain distinct identities even when correlated"
        );
        assert!(matches!(
            (second_left, second_right),
            (
                ValueRef::Choice(left),
                ValueRef::Choice(right)
            ) if left.id == ChoiceId(0)
                && right.id == ChoiceId(1)
                && left.request.correlation == Some(ChoiceKey::new(7))
                && right.request.correlation == Some(ChoiceKey::new(7))
        ));
    }

    #[test]
    fn unused_load_and_effect_order_are_preserved() {
        let mut e = RtlEmitter::new();
        let addr = e.imm(0x1000, 64);
        let _unused = e.load(addr, test_memory_request(32));
        e.fence(architectura_core::FenceRequest::new(
            architectura_core::FenceKind::Memory,
            architectura_core::MemoryOrdering::SequentiallyConsistent,
            architectura_core::FenceScope::System,
            architectura_core::FenceDomain::FullSystem,
            architectura_core::FenceAccess::ReadsAndWrites,
            architectura_core::FenceCompletion::CompleteAccesses,
        ));
        let value = e.imm(7, 32);
        e.store(addr, value, test_memory_request(32));
        let mut fragment = e.finish_legacy(ControlEffect::FallThrough);
        fragment.optimize(OptimizeConfig::default()).unwrap();

        let load = fragment
            .nodes
            .iter()
            .position(|n| matches!(n, Node::Load { .. }))
            .unwrap();
        let fence = fragment
            .nodes
            .iter()
            .position(|n| matches!(n, Node::Fence { .. }))
            .unwrap();
        let store = fragment
            .nodes
            .iter()
            .position(|n| matches!(n, Node::Store { .. }))
            .unwrap();
        assert!(load < fence && fence < store);
    }

    #[test]
    fn control_values_are_liveness_roots() {
        let mut e = RtlEmitter::new();
        let one = e.imm(1, 8);
        let two = e.imm(2, 8);
        let cond = e.compare(architectura_core::CmpOp::ULt, one, two);
        let mut fragment = e.finish_legacy(ControlEffect::Branch {
            cond,
            taken: Target::direct(0x2000),
            fallthrough: 0x1001,
            delay_slots: 0,
            annul: architectura_core::AnnulRule::None,
        });
        fragment.optimize(OptimizeConfig::default()).unwrap();
        assert_eq!(
            fragment.control.kind(),
            architectura_core::ControlTransferKind::Branch
        );
        assert_eq!(
            fragment.nodes.len(),
            1,
            "comparison folds but its constant remains live"
        );
    }

    #[test]
    fn false_predicated_memory_has_no_memory_effect() {
        let mut e = RtlEmitter::new();
        let addr = e.imm(0x1000, 64);
        let false_ = e.imm(0, 1);
        let loaded = e.load_cond(
            addr,
            false_,
            test_memory_request(32).conventional_guarded_load(),
        );
        let value = e.imm(99, 32);
        e.store_cond(
            addr,
            value,
            false_,
            test_memory_request(32).conventional_guarded_store(),
        );
        e.write_reg(reg(0, 32), loaded);
        let mut fragment = e.finish_legacy(ControlEffect::FallThrough);
        let stats = fragment.optimize(OptimizeConfig::default()).unwrap();
        assert_eq!(stats.false_effects_eliminated, 1);
        assert!(!fragment
            .nodes
            .iter()
            .any(|n| matches!(n, Node::LoadCond { .. } | Node::StoreCond { .. })));
        assert!(fragment
            .nodes
            .iter()
            .any(|n| matches!(n, Node::Const { value: 0, .. })));
    }

    #[test]
    fn memory_request_replays_without_metadata_loss() {
        let mut request = architectura_core::MemoryAccessRequest::new(
            architectura_core::AddrSpace::Vendor(9),
            64,
            32,
            8,
            architectura_core::MemoryEndian::Big,
        );
        request.transfer_mask = architectura_core::TransferMask::Constant {
            unit: architectura_core::TransferMaskUnit::Byte,
            enabled: architectura_core::MemoryBitPattern::new(4, &[0b1011]).unwrap(),
        };
        request.alignment = architectura_core::MemoryAlignment::Required {
            boundary: 4,
            unit: architectura_core::AlignmentUnit::Byte,
        };
        request.class = architectura_core::MemoryAccessClass::Device;
        request.volatility = architectura_core::MemoryVolatility::AddressDependent;
        request.may_fault = architectura_core::MayFaultPolicy::Never;
        request.validate().unwrap();

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let _ = emitter.load(address, request.clone());
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.validate().unwrap();
        assert!(!fragment.nodes[1].may_fault());

        let mut recorder = ActionRecorder::new();
        fragment.replay(&mut recorder).unwrap();
        assert!(matches!(
            &recorder.actions[0],
            SemanticAction::Load { request: replayed, .. } if replayed == &request
        ));
    }

    #[test]
    fn memory_validation_rejects_unrepresentable_and_mismatched_requests() {
        fn load_fragment() -> Fragment {
            let mut emitter = RtlEmitter::new();
            let address = emitter.imm(0x1000, 64);
            let _ = emitter.load(address, test_memory_request(32));
            emitter.finish_legacy(ControlEffect::FallThrough)
        }

        let mut fragment = load_fragment();
        let Node::Load { request, .. } = &mut fragment.nodes[1] else {
            unreachable!()
        };
        request.address_width_bits = 32;
        assert!(matches!(
            fragment.validate(),
            Err(ValidationError::MemoryAddressWidthMismatch {
                event: EventId(1),
                expected: 32,
                actual: 64,
            })
        ));

        let mut fragment = load_fragment();
        let Node::Load { request, .. } = &mut fragment.nodes[1] else {
            unreachable!()
        };
        request.data_width_bits = 16;
        assert!(matches!(
            fragment.validate(),
            Err(ValidationError::MemoryDataWidthMismatch {
                event: EventId(1),
                expected: 16,
                actual: 32,
            })
        ));

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(0, 8);
        emitter.store(address, value, test_memory_request(32));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            fragment.validate(),
            Err(ValidationError::MemoryDataWidthMismatch {
                event: EventId(2),
                expected: 32,
                actual: 8,
            })
        );

        let mut fragment = load_fragment();
        let Node::Load { request, .. } = &mut fragment.nodes[1] else {
            unreachable!()
        };
        request.addressable_unit = architectura_core::AddressableUnitWidth::Bits(0);
        assert!(matches!(
            fragment.validate(),
            Err(ValidationError::InvalidMemoryRequest {
                event: EventId(1),
                error: architectura_core::MemoryValidationError::ZeroAddressableUnitWidth,
            })
        ));

        let mut fragment = load_fragment();
        let Node::Load { request, .. } = &mut fragment.nodes[1] else {
            unreachable!()
        };
        request.transfer_mask = architectura_core::TransferMask::Dynamic {
            unit: architectura_core::TransferMaskUnit::Byte,
        };
        assert_eq!(
            fragment.validate(),
            Err(ValidationError::UnboundDynamicMemoryMask { event: EventId(1) })
        );

        let mut fragment = load_fragment();
        let Node::Load { request, .. } = &mut fragment.nodes[1] else {
            unreachable!()
        };
        **request = request.as_ref().clone().conventional_guarded_load();
        assert_eq!(
            fragment.validate(),
            Err(ValidationError::MemoryGuardPolicyMismatch {
                event: EventId(1),
                expected_conditional: false,
            })
        );

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let bad_predicate = emitter.imm(0, 8);
        let _ = emitter.load_cond(
            address,
            bad_predicate,
            test_memory_request(32).conventional_guarded_load(),
        );
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            fragment.validate(),
            Err(ValidationError::MemoryPredicateWidthMismatch {
                event: EventId(2),
                actual: 8,
            })
        );

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let predicate = emitter.imm(0, 1);
        let mut load_request = test_memory_request(8).conventional_guarded_load();
        if let architectura_core::GuardPolicy::Conditional { false_load, .. } =
            &mut load_request.guard
        {
            *false_load = architectura_core::FalseLoadValue::NotApplicable;
        }
        let _ = emitter.load_cond(address, predicate, load_request);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            fragment.validate(),
            Err(ValidationError::MemoryFalseLoadPolicyMismatch {
                event: EventId(2),
                load: true,
            })
        );

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let predicate = emitter.imm(0, 1);
        let value = emitter.imm(0, 8);
        let mut store_request = test_memory_request(8).conventional_guarded_store();
        if let architectura_core::GuardPolicy::Conditional { false_load, .. } =
            &mut store_request.guard
        {
            *false_load = architectura_core::FalseLoadValue::Zero;
        }
        emitter.store_cond(address, value, predicate, store_request);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            fragment.validate(),
            Err(ValidationError::MemoryFalseLoadPolicyMismatch {
                event: EventId(3),
                load: false,
            })
        );
    }

    #[test]
    fn atomic_event_validation_checks_kind_widths_bindings_and_preflights_replay() {
        use architectura_core::{
            AtomicAccess, AtomicDomain, AtomicOp, AtomicScope, AtomicUnit, Atomicity,
            CompareExchangeFailureOrdering, FalseStatusValue, MemoryEventDescriptor,
            MemoryEventInputs, MemoryEventKind, MemoryOrdering, ReservationAction,
        };

        fn request(bits: u16) -> architectura_core::MemoryAccessRequest {
            let mut request = test_memory_request(bits);
            request.ordering = MemoryOrdering::SequentiallyConsistent;
            request.atomicity = Atomicity::Atomic(AtomicAccess::single(
                AtomicUnit::Access,
                AtomicScope::System,
                AtomicDomain::FullSystem,
            ));
            request
        }

        fn descriptor(kind: MemoryEventKind) -> MemoryEventDescriptor {
            MemoryEventDescriptor::new(kind)
                .with_false_status(FalseStatusValue::NotApplicable)
                .with_compare_exchange_failure_ordering(
                    CompareExchangeFailureOrdering::NotApplicable,
                )
        }

        // A contract valid for a different event kind must not be accepted just
        // because its request is individually well formed.
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(1, 32);
        let mut exclusive_request = request(32);
        exclusive_request.reservation =
            ReservationAction::Establish(architectura_core::ReservationId(4));
        let wrong_kind = architectura_core::MemoryEventContract::new(
            exclusive_request,
            descriptor(MemoryEventKind::LoadExclusive),
            MemoryEventInputs::none(),
        )
        .unwrap();
        let _ = emitter.atomic_rmw(AtomicOp::Add, address, value, wrong_kind);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            fragment.validate(),
            Err(ValidationError::MemoryEventKindMismatch {
                event: EventId(2),
                expected: MemoryEventKind::ReadModifyWrite,
                actual: MemoryEventKind::LoadExclusive,
            })
        );

        // Dynamic masks are node-local SSA inputs. Their width is the number of
        // selected transfer units, not the transferred data width.
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let value = emitter.imm(1, 32);
        let bad_mask = emitter.imm(0xf, 8); // four byte lanes require i4
        let mut masked_request = request(32);
        masked_request.transfer_mask = architectura_core::TransferMask::Dynamic {
            unit: architectura_core::TransferMaskUnit::Byte,
        };
        let masked = architectura_core::MemoryEventContract::new(
            masked_request,
            descriptor(MemoryEventKind::ReadModifyWrite),
            MemoryEventInputs {
                dynamic_transfer_mask: Some(bad_mask),
                ..MemoryEventInputs::none()
            },
        )
        .unwrap();
        let _ = emitter.atomic_rmw(AtomicOp::Add, address, value, masked);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        assert_eq!(
            fragment.validate(),
            Err(ValidationError::MemoryEventInputWidthMismatch {
                event: EventId(3),
                input: architectura_core::MemoryBindingKind::DynamicTransferMask,
                expected: 4,
                actual: 8,
            })
        );

        let mut recorder = ActionRecorder::new();
        assert!(matches!(
            fragment.replay(&mut recorder),
            Err(ReplayError::InvalidFragment(error))
                if matches!(
                    error.as_ref(),
                    ValidationError::MemoryEventInputWidthMismatch { .. }
                )
        ));
        assert!(
            recorder.actions.is_empty(),
            "whole-fragment validation must fail before any backend emission"
        );

        // Result widths are validated independently of the transferred value.
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let expected = emitter.imm(1, 32);
        let desired = emitter.imm(2, 32);
        let cmpxchg = architectura_core::MemoryEventContract::new(
            request(32),
            MemoryEventDescriptor::new(MemoryEventKind::CompareExchange)
                .with_false_status(FalseStatusValue::NotApplicable)
                .with_compare_exchange_failure_ordering(
                    CompareExchangeFailureOrdering::SameAsEvent,
                ),
            MemoryEventInputs::none(),
        )
        .unwrap();
        let (_, ok) = emitter.atomic_cmpxchg(address, expected, desired, cmpxchg);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.value_bits[ok.0 as usize] = 8;
        assert_eq!(
            fragment.validate(),
            Err(ValidationError::MemoryStatusWidthMismatch {
                event: EventId(3),
                actual: 8,
            })
        );
    }

    #[test]
    fn false_predicate_folding_respects_declared_false_behavior() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let predicate = emitter.imm(0, 1);
        let mut all_ones = test_memory_request(32).conventional_guarded_load();
        if let architectura_core::GuardPolicy::Conditional { false_load, .. } = &mut all_ones.guard
        {
            *false_load = architectura_core::FalseLoadValue::AllOnes;
        }
        let loaded = emitter.load_cond(address, predicate, all_ones);
        emitter.write_reg(reg(0, 32), loaded);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.optimize(OptimizeConfig::default()).unwrap();
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::Const {
                value: 0xffff_ffff,
                ..
            }
        )));

        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let predicate = emitter.imm(0, 1);
        let mut observable_false = test_memory_request(32).conventional_guarded_load();
        if let architectura_core::GuardPolicy::Conditional { false_effect, .. } =
            &mut observable_false.guard
        {
            *false_effect = architectura_core::FalseGuardEffect::SuppressTransferOnly;
        }
        let _ = emitter.load_cond(address, predicate, observable_false);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.optimize(OptimizeConfig::default()).unwrap();
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::LoadCond { .. })));
    }

    #[test]
    fn stable_choice_does_not_turn_partial_division_into_defined_behavior() {
        let mut e = RtlEmitter::new();
        let x = e.choice(ChoiceTemplate::unspecified().resolve(32));
        let same = e.binop(BinOp::Xor, x, x, 32);
        let zero = e.imm(0, 32);
        let div0 = e.binop(BinOp::UDiv, same, zero, 32);
        e.write_reg(reg(0, 32), div0);
        let mut fragment = e.finish_legacy(ControlEffect::FallThrough);
        fragment.optimize(OptimizeConfig::default()).unwrap();
        assert!(fragment
            .nodes
            .iter()
            .any(|n| matches!(n, Node::BinOp { op: BinOp::Xor, .. })));
        assert!(fragment.nodes.iter().any(|n| matches!(
            n,
            Node::BinOp {
                op: BinOp::UDiv,
                ..
            }
        )));
    }

    #[test]
    fn explicit_register_reads_make_replay_order_sound() {
        let mut e = RtlEmitter::new();
        let old_a = e.reg(reg(0, 64));
        let old_b = e.reg(reg(1, 64));
        e.write_reg(reg(0, 64), old_b);
        e.write_reg(reg(1, 64), old_a);
        let fragment = e.finish_legacy(ControlEffect::FallThrough);
        assert!(matches!(
            fragment.nodes.as_slice(),
            [
                Node::ReadReg { .. },
                Node::ReadReg { .. },
                Node::WriteReg { .. },
                Node::WriteReg { .. }
            ]
        ));

        let mut recorder = ActionRecorder::new();
        fragment.replay(&mut recorder).unwrap();
        let writes: Vec<_> = recorder
            .actions
            .iter()
            .filter_map(|a| match a {
                SemanticAction::WriteReg { reg, value, .. } => Some((reg.id.cid, value)),
                _ => None,
            })
            .collect();
        assert_eq!(writes.len(), 2);
        assert!(matches!(writes[0], (0, ValueRef::Reg(reg)) if reg.id.cid == 1));
        assert!(matches!(writes[1], (1, ValueRef::Reg(reg)) if reg.id.cid == 0));
    }

    #[test]
    fn x86_lift_optimizes_then_replays() {
        use architectura_core::{BinaryMode, FlowClass, InsnView, LiftCtx, NoState, OperandView};

        struct Insn(Vec<OperandView>);
        impl InsnView for Insn {
            fn operand_count(&self) -> usize {
                self.0.len()
            }
            fn operand(&self, i: usize) -> OperandView {
                self.0[i].clone()
            }
            fn operand_width(&self) -> u16 {
                64
            }
            fn flow_control(&self) -> FlowClass {
                FlowClass::Sequential
            }
            fn byte_len(&self) -> usize {
                3
            }
            fn address(&self) -> u64 {
                0x1000
            }
            fn next_address(&self) -> u64 {
                0x1003
            }
        }

        let insn = Insn(vec![
            OperandView::Register(RegisterDesc::physical(
                crate::x86::regmap::RAX,
                crate::x86::regmap::ARCH,
                64,
            )),
            OperandView::Immediate(
                architectura_core::DecodedImmediate::try_from_u64(0, 8).unwrap(),
            ),
        ]);
        let entry = crate::x86::X86_SEMANTICS
            .iter()
            .find(|e| e.mnemonic == "ADD")
            .unwrap();
        let mut rtl = RtlEmitter::new();
        let mut state = NoState;
        let effect = {
            let mut ctx = LiftCtx {
                emitter: &mut rtl,
                arch: &crate::x86::X86_MANIFEST,
                mode: crate::x86::LONG64,
                profile: crate::x86::profile_of(crate::x86::LONG64).unwrap(),
                insn_va: 0x1000,
                next_va: 0x1003,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            crate::x86::lift(&mut ctx, &insn, entry).expect("valid ADD semantics")
        };
        let mut fragment = rtl.finish(effect);
        fragment.optimize(OptimizeConfig::default()).unwrap();
        let mut recorder = ActionRecorder::new();
        fragment.replay(&mut recorder).unwrap();
        assert!(recorder.actions.iter().any(|a| matches!(
            a,
            SemanticAction::WriteReg { reg, .. } if reg.id.cid == crate::x86::regmap::RAX
        )));
        assert_eq!(
            fragment.control.kind(),
            architectura_core::ControlTransferKind::Fallthrough
        );
    }

    fn rtl_fragment(build: impl FnOnce(&mut RtlEmitter)) -> Fragment {
        let mut emitter = RtlEmitter::new();
        build(&mut emitter);
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    fn complete_function(blocks: Vec<BasicBlock>) -> Function {
        let mut function = Function::new(BlockId(0));
        for mut block in blocks {
            if matches!(
                block.terminator,
                Terminator::Branch {
                    condition: None,
                    ..
                }
            ) {
                let mut emitter = RtlEmitter::new();
                let condition = emitter.temp(1);
                let fragment = block.fragments.len();
                block
                    .fragments
                    .push(emitter.finish_legacy(ControlEffect::FallThrough));
                if let Terminator::Branch {
                    condition: slot, ..
                } = &mut block.terminator
                {
                    *slot = Some(BlockValue {
                        fragment,
                        value: condition,
                    });
                }
            }
            function.insert_block(block);
        }
        function.mark_complete().unwrap();
        function
    }

    #[test]
    fn transaction_regions_must_be_contiguous_and_use_one_model() {
        let mut first = rtl_fragment(|_| {});
        first.transaction_region = Some(TransactionRegionId(4));
        let mut second = rtl_fragment(|_| {});
        second.transaction_region = Some(TransactionRegionId(4));
        second.transaction = architectura_core::TransactionModel::Progressive;
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments = vec![first, second];
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        assert!(matches!(
            function.validate(),
            Err(FunctionError::MixedTransactionModel {
                region: TransactionRegionId(4),
                ..
            })
        ));
    }

    #[test]
    fn explicit_fault_edges_must_preserve_kind() {
        let expected = architectura_core::FaultKind::new(
            "expected",
            architectura_core::FaultTrigger::Undefined,
            architectura_core::FaultClass::Fault,
        );
        let wrong = architectura_core::FaultKind::new(
            "wrong",
            architectura_core::FaultTrigger::Alignment,
            architectura_core::FaultClass::Fault,
        );
        let mut emitter = RtlEmitter::new();
        emitter.fault(expected);
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        entry.exceptional_edges.push(ExceptionalEdge::fault(
            ExceptionalSite {
                block: BlockId(0),
                fragment: 0,
                event: EventId(0),
            },
            BlockId(1),
            wrong,
            ExceptionPriority(0),
        ));
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let mut exit = BasicBlock::new(BlockId(1), 0x1010);
        exit.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(entry);
        function.insert_block(exit);

        assert!(matches!(
            function.validate(),
            Err(FunctionError::MismatchedExceptionalKind {
                node,
                edge: Some(edge),
                ..
            }) if node == expected && edge == wrong
        ));
    }

    #[test]
    fn exceptional_memory_state_separates_rollback_from_progress() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let first = emitter.imm(1, 8);
        emitter.store(address, first, test_memory_request(8));
        let _ = emitter.load(address, test_memory_request(8));
        emitter.commit_effects();
        let second = emitter.imm(2, 8);
        emitter.store(address, second, test_memory_request(8));
        let _ = emitter.load(address, test_memory_request(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let first_fault = ExceptionalSite {
            block: BlockId(0),
            fragment: 0,
            event: EventId(3),
        };
        let second_fault = ExceptionalSite {
            block: BlockId(0),
            fragment: 0,
            event: EventId(7),
        };
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        entry.exceptional_edges = vec![
            ExceptionalEdge {
                site: first_fault,
                priority: ExceptionPriority(0),
                kind: None,
                target: BlockId(1),
            },
            ExceptionalEdge {
                site: second_fault,
                priority: ExceptionPriority(0),
                kind: None,
                target: BlockId(1),
            },
        ];
        let mut exit = BasicBlock::new(BlockId(1), 0x1010);
        exit.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![entry, exit]);
        let states = function.exceptional_memory_states().unwrap();
        assert_eq!(states[&first_fault].rolled_back[0].site.event, EventId(2));
        assert!(states[&first_fault].known_visible.is_empty());
        assert!(states[&first_fault].optionally_visible.is_empty());
        assert_eq!(states[&second_fault].checkpoint.unwrap().event, EventId(4));
        assert_eq!(states[&second_fault].rolled_back[0].site.event, EventId(6));

        function.block_mut(BlockId(0)).unwrap().fragments[0].transaction =
            architectura_core::TransactionModel::Progressive;
        function.block_mut(BlockId(0)).unwrap().fragments[0].progress =
            architectura_core::ProgressModel::CanonicalPrefix;
        let requirements = function.replay_requirements();
        assert!(requirements.contains(ReplayCapability::ExceptionalControl));
        assert!(requirements.contains(ReplayCapability::ProgressiveExceptionalState));
        assert!(requirements.contains(ReplayCapability::CanonicalPrefixProgress));
        assert!(!requirements.contains(ReplayCapability::CrossFragmentTransactions));
        assert_eq!(
            requirements.unsupported_by(ReplayCapabilities::none()),
            vec![
                ReplayCapability::ExceptionalControl,
                ReplayCapability::ProgressiveExceptionalState,
                ReplayCapability::CanonicalPrefixProgress,
            ]
        );
        let states = function.exceptional_memory_states().unwrap();
        assert!(states[&first_fault].rolled_back.is_empty());
        assert_eq!(states[&first_fault].known_visible[0].site.event, EventId(2));
        assert!(states[&first_fault].optionally_visible.is_empty());
        assert_eq!(
            states[&first_fault].progress,
            architectura_core::ProgressModel::CanonicalPrefix
        );

        function.block_mut(BlockId(0)).unwrap().fragments[0].transaction =
            architectura_core::TransactionModel::PermittedMemorySubset;
        function.block_mut(BlockId(0)).unwrap().fragments[0].progress =
            architectura_core::ProgressModel::Exact;
        let requirements = function.replay_requirements();
        assert!(requirements.contains(ReplayCapability::PermittedMemorySubsetExceptionalState));
        assert!(!requirements.contains(ReplayCapability::ProgressiveExceptionalState));
        assert!(!requirements.contains(ReplayCapability::CanonicalPrefixProgress));
        let states = function.exceptional_memory_states().unwrap();
        assert!(states[&first_fault].known_visible.is_empty());
        assert!(states[&first_fault].rolled_back.is_empty());
        assert_eq!(
            states[&first_fault].optionally_visible[0].site.event,
            EventId(2)
        );
        assert_eq!(states[&second_fault].checkpoint.unwrap().event, EventId(4));
        assert_eq!(
            states[&second_fault].optionally_visible[0].site.event,
            EventId(6)
        );
    }

    #[test]
    fn permitted_subset_faults_retain_other_mutations_on_both_sides_of_authored_order() {
        let mut emitter = RtlEmitter::new();
        emitter.set_transaction_model(architectura_core::TransactionModel::PermittedMemorySubset);
        let address = emitter.imm(0x1000, 64);
        let first = emitter.imm(1, 8);
        emitter.store(address, first, test_memory_request(8));
        let second = emitter.imm(2, 8);
        emitter.store(address, second, test_memory_request(8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let first_fault = ExceptionalSite {
            block: BlockId(0),
            fragment: 0,
            event: EventId(2),
        };
        let second_fault = ExceptionalSite {
            block: BlockId(0),
            fragment: 0,
            event: EventId(4),
        };
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.fragments.push(fragment);
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        entry.exceptional_edges = vec![
            ExceptionalEdge {
                site: first_fault,
                priority: ExceptionPriority(0),
                kind: None,
                target: BlockId(1),
            },
            ExceptionalEdge {
                site: second_fault,
                priority: ExceptionPriority(0),
                kind: None,
                target: BlockId(1),
            },
        ];
        let mut exit = BasicBlock::new(BlockId(1), 0x1010);
        exit.terminator = Terminator::Return { target: None };
        let function = complete_function(vec![entry, exit]);

        let states = function.exceptional_memory_states().unwrap();
        assert_eq!(states[&first_fault].optionally_visible.len(), 1);
        assert_eq!(
            states[&first_fault].optionally_visible[0].site.event,
            EventId(4),
            "a later authored store may already have completed"
        );
        assert_eq!(states[&second_fault].optionally_visible.len(), 1);
        assert_eq!(
            states[&second_fault].optionally_visible[0].site.event,
            EventId(2),
            "an earlier authored store may have completed"
        );
    }

    fn write_const_fragment(desc: RegisterDesc, value: u64) -> Fragment {
        rtl_fragment(|e| {
            let value = e.imm(value, desc.bits);
            e.write_reg(desc, value);
        })
    }

    #[test]
    fn cfg_validation_and_completion_gate_destructive_passes() {
        let mut function = Function::new(BlockId(0));
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.terminator = Terminator::Return { target: None };
        function.insert_block(block);
        assert!(matches!(
            function.eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig::default()
            ),
            Err(FunctionError::IncompleteFunction)
        ));
        function.mark_complete().unwrap();
        assert!(function.validate().is_ok());
    }

    #[test]
    fn completion_rejects_unmaterialized_control_values() {
        let mut function = Function::new(BlockId(0));
        let mut entry = BasicBlock::new(BlockId(0), 0x1000);
        entry.terminator = Terminator::Branch {
            condition: None,
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(1)),
        };
        let mut exit = BasicBlock::new(BlockId(1), 0x1001);
        exit.terminator = Terminator::Return { target: None };
        function.insert_block(entry);
        function.insert_block(exit);

        assert_eq!(
            function.mark_complete(),
            Err(FunctionError::UnresolvedBranch(BlockId(0)))
        );
    }

    #[test]
    fn public_cfg_mutation_invalidates_completion() {
        let mut block = BasicBlock::new(BlockId(0), 0x1800);
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        assert_eq!(function.completion(), Completion::Complete);

        function.block_mut(BlockId(0)).unwrap().terminator = Terminator::Unreachable;
        assert_eq!(function.completion(), Completion::Incomplete);
        assert!(matches!(
            function.eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig::default()
            ),
            Err(FunctionError::IncompleteFunction)
        ));
    }

    #[test]
    fn overwritten_register_mutation_is_removed_across_blocks() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let mut b0 = BasicBlock::new(BlockId(0), 0x1000);
        b0.fragments.push(write_const_fragment(rax, 1));
        b0.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let mut b1 = BasicBlock::new(BlockId(1), 0x1010);
        b1.fragments.push(write_const_fragment(rax, 2));
        b1.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![b0, b1]);

        let stats = function
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig::default(),
            )
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);
        assert!(!function.block(BlockId(0)).unwrap().fragments[0]
            .nodes
            .iter()
            .any(|n| matches!(n, Node::WriteReg { .. })));
        assert!(function.block(BlockId(1)).unwrap().fragments[0]
            .nodes
            .iter()
            .any(|n| matches!(n, Node::WriteReg { .. })));
    }

    #[test]
    fn partial_parent_writes_respect_x86_alias_rules() {
        let rax_id = architectura_core::RegisterId::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
        );
        let al = RegisterDesc::new(rax_id, 8);
        let ah = RegisterDesc::new(rax_id.at_offset(8), 8);
        let eax = RegisterDesc::new(rax_id, 32);

        assert_eq!(
            register_view(al, &crate::x86::X86_MANIFEST.register_file).write,
            WriteKind::Merge
        );
        assert_eq!(
            register_view(ah, &crate::x86::X86_MANIFEST.register_file).write,
            WriteKind::Merge
        );
        assert_eq!(
            register_view(eax, &crate::x86::X86_MANIFEST.register_file).write,
            WriteKind::ZeroExtend
        );

        let mut keep = BasicBlock::new(BlockId(0), 0x1000);
        keep.fragments.push(write_const_fragment(al, 1));
        keep.fragments.push(write_const_fragment(ah, 2));
        keep.terminator = Terminator::Return { target: None };
        let mut keep_fn = complete_function(vec![keep]);
        let stats = keep_fn
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig::default(),
            )
            .unwrap();
        assert_eq!(
            stats.register_writes_eliminated, 0,
            "AL and AH preserve different parent bits"
        );

        let mut kill = BasicBlock::new(BlockId(0), 0x2000);
        kill.fragments.push(write_const_fragment(al, 1));
        kill.fragments.push(write_const_fragment(eax, 2));
        kill.terminator = Terminator::Return { target: None };
        let mut kill_fn = complete_function(vec![kill]);
        let stats = kill_fn
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig::default(),
            )
            .unwrap();
        assert_eq!(
            stats.register_writes_eliminated, 1,
            "EAX zero-extension fully overwrites AL"
        );

        let mut overwrite = BasicBlock::new(BlockId(0), 0x3000);
        overwrite.fragments.push(write_const_fragment(al, 1));
        overwrite.fragments.push(write_const_fragment(al, 2));
        overwrite.terminator = Terminator::Return { target: None };
        let mut overwrite_fn = complete_function(vec![overwrite]);
        let stats = overwrite_fn
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig::default(),
            )
            .unwrap();
        assert_eq!(
            stats.register_writes_eliminated, 1,
            "a later write to the same parent slice kills the earlier write"
        );
        let writes = overwrite_fn.block(BlockId(0)).unwrap().fragments[1]
            .nodes
            .iter()
            .filter(|node| matches!(node, Node::WriteReg { .. }))
            .count();
        assert_eq!(writes, 1);
    }

    fn opaque_register_descriptor(
        name: &str,
        seed: RegisterDesc,
        target: OpaqueRegisterTarget,
        effect: OpaqueRegisterEffectKind,
    ) -> OpaqueIntrinsic {
        let mut descriptor = OpaqueIntrinsic::legacy_effect(name, 0, &[seed.id], false);
        descriptor.registers = vec![OpaqueRegisterEffect { target, effect }];
        descriptor
    }

    #[test]
    fn opaque_slice_reads_and_clobbers_preserve_exact_parent_bits() {
        let rax_id = architectura_core::RegisterId::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
        );
        let al = RegisterDesc::new(rax_id, 8);
        let ah = RegisterDesc::new(rax_id.at_offset(8), 8);
        let read_al = opaque_register_descriptor(
            "read.al",
            al,
            OpaqueRegisterTarget::Slice(al),
            OpaqueRegisterEffectKind::Read,
        );
        let mut read_block = BasicBlock::new(BlockId(0), 0x3100);
        read_block.fragments.push(write_const_fragment(ah, 1));
        read_block.fragments.push(write_const_fragment(al, 2));
        read_block.fragments.push(rtl_fragment(|emitter| {
            let _ = emitter.opaque_intrinsic(read_al, &[]);
        }));
        read_block.terminator = Terminator::Return { target: None };
        let mut read_function = complete_function(vec![read_block]);
        let stats = read_function
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig {
                    exit_liveness: ExitLiveness::ExplicitSlices(Vec::new()),
                    exceptional_state: ExceptionalStateRoots::assume_unobserved(),
                },
            )
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);
        let writes = read_function
            .block(BlockId(0))
            .unwrap()
            .fragments
            .iter()
            .flat_map(|fragment| &fragment.nodes)
            .filter_map(|node| match node {
                Node::WriteReg { reg, .. } => Some(*reg),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(writes, vec![al]);

        let clobber_al = opaque_register_descriptor(
            "clobber.al",
            al,
            OpaqueRegisterTarget::Slice(al),
            OpaqueRegisterEffectKind::Undefined,
        );
        let mut clobber_block = BasicBlock::new(BlockId(0), 0x3200);
        clobber_block.fragments.push(write_const_fragment(ah, 1));
        clobber_block.fragments.push(write_const_fragment(al, 2));
        clobber_block.fragments.push(rtl_fragment(|emitter| {
            let _ = emitter.opaque_intrinsic(clobber_al, &[]);
        }));
        clobber_block.terminator = Terminator::Return { target: None };
        let mut clobber_function = complete_function(vec![clobber_block]);
        let stats = clobber_function
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig {
                    exit_liveness: ExitLiveness::AllWritten,
                    exceptional_state: ExceptionalStateRoots::assume_unobserved(),
                },
            )
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);
        let writes = clobber_function
            .block(BlockId(0))
            .unwrap()
            .fragments
            .iter()
            .flat_map(|fragment| &fragment.nodes)
            .filter_map(|node| match node {
                Node::WriteReg { reg, .. } => Some(*reg),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(writes, vec![ah]);
    }

    #[test]
    fn opaque_all_registers_clobber_does_not_clobber_flags() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let cf = RegisterDesc::flag(crate::x86::regmap::CF, crate::x86::regmap::ARCH);
        let clobber = opaque_register_descriptor(
            "clobber.gprs",
            rax,
            OpaqueRegisterTarget::AllRegisters,
            OpaqueRegisterEffectKind::Undefined,
        );
        let mut block = BasicBlock::new(BlockId(0), 0x3300);
        block.fragments.push(write_const_fragment(cf, 1));
        block.fragments.push(write_const_fragment(rax, 2));
        block.fragments.push(rtl_fragment(|emitter| {
            let _ = emitter.opaque_intrinsic(clobber, &[]);
        }));
        block.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![block]);

        let stats = function
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig {
                    exit_liveness: ExitLiveness::AllWritten,
                    exceptional_state: ExceptionalStateRoots::assume_unobserved(),
                },
            )
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);
        let writes = function
            .block(BlockId(0))
            .unwrap()
            .fragments
            .iter()
            .flat_map(|fragment| &fragment.nodes)
            .filter_map(|node| match node {
                Node::WriteReg { reg, .. } => Some(*reg),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(writes, vec![cf]);
    }

    #[test]
    fn x86_vector_write_policy_selects_merge_or_zero_upper() {
        let xmm0 =
            RegisterDesc::physical(crate::x86::regmap::VEC_BASE, crate::x86::regmap::ARCH, 128);
        let merge = crate::ir::register::register_write_view(
            xmm0,
            &crate::x86::X86_MANIFEST.register_file,
            architectura_core::RegisterWritePolicy::Merge,
        );
        let zero = crate::ir::register::register_write_view(
            xmm0,
            &crate::x86::X86_MANIFEST.register_file,
            architectura_core::RegisterWritePolicy::ZeroUpper,
        );
        assert_eq!(merge.parent.bits, 512);
        assert_eq!(merge.write, WriteKind::Merge);
        assert_eq!(zero.parent, merge.parent);
        assert_eq!(zero.write, WriteKind::ZeroExtend);
    }

    #[test]
    fn strict_fault_boundary_preserves_visible_mutation() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(write_const_fragment(rax, 1));
        block.fragments.push(rtl_fragment(|e| {
            let addr = e.imm(0xdead, 64);
            let _ = e.load(addr, test_memory_request(64));
        }));
        block.fragments.push(write_const_fragment(rax, 2));
        block.terminator = Terminator::Return { target: None };

        let mut strict = complete_function(vec![block.clone()]);
        let stats = strict
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig::default(),
            )
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 0);

        let mut analysis = complete_function(vec![block]);
        let stats = analysis
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig {
                    exit_liveness: ExitLiveness::AllWritten,
                    exceptional_state: ExceptionalStateRoots::assume_unobserved(),
                },
            )
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 1);
    }

    #[test]
    fn caller_selected_exit_slices_root_only_their_register_parents_and_flags() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let al = RegisterDesc::new(rax.id, 8);
        let rbx = RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64);
        let cf = RegisterDesc::flag(crate::x86::regmap::CF, crate::x86::regmap::ARCH);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(write_const_fragment(rax, 1));
        block.fragments.push(write_const_fragment(rbx, 2));
        let ah = RegisterDesc::new(rax.id.at_offset(8), 8);
        block.fragments.push(write_const_fragment(ah, 3));
        block.fragments.push(write_const_fragment(cf, 1));
        block.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![block]);

        let stats = function
            .eliminate_dead_register_writes(
                &crate::x86::X86_MANIFEST,
                &RegisterDceConfig {
                    exit_liveness: ExitLiveness::ExplicitSlices(vec![al, cf]),
                    exceptional_state: ExceptionalStateRoots::strict(),
                },
            )
            .unwrap();

        assert_eq!(stats.register_writes_eliminated, 2);
        let writes = function
            .block(BlockId(0))
            .unwrap()
            .fragments
            .iter()
            .flat_map(|fragment| {
                fragment.nodes.iter().filter_map(|node| match node {
                    Node::WriteReg { reg, .. } => Some(*reg),
                    _ => None,
                })
            });
        let writes = writes.collect::<Vec<_>>();
        assert!(writes.contains(&rax));
        assert!(writes.contains(&cf));
        assert!(!writes.contains(&rbx));
        assert!(!writes.contains(&ah));
    }

    #[test]
    fn selected_faulting_memory_classes_control_register_state_barriers() {
        fn with_class(class: architectura_core::MemoryAccessClass) -> Function {
            let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
            let mut request = test_memory_request(64);
            request.class = class;
            let mut block = BasicBlock::new(BlockId(0), 0x1000);
            block.fragments.push(write_const_fragment(rax, 1));
            block.fragments.push(rtl_fragment(|emitter| {
                let address = emitter.imm(0xdead, 64);
                let _ = emitter.load(address, request);
            }));
            block.fragments.push(write_const_fragment(rax, 2));
            block.terminator = Terminator::Return { target: None };
            complete_function(vec![block])
        }

        let config = RegisterDceConfig {
            exit_liveness: ExitLiveness::AllWritten,
            exceptional_state: ExceptionalStateRoots {
                memory: MemoryObservationRoots::Explicit(vec![
                    architectura_core::MemoryAccessClass::Stack,
                ]),
                ..ExceptionalStateRoots::assume_unobserved()
            },
        };
        let mut ordinary = with_class(architectura_core::MemoryAccessClass::NormalData);
        let ordinary_stats = ordinary
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &config)
            .unwrap();
        assert_eq!(ordinary_stats.register_writes_eliminated, 1);
        assert!(ordinary.block(BlockId(0)).unwrap().fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Load { .. })));

        let mut stack = with_class(architectura_core::MemoryAccessClass::Stack);
        let stack_stats = stack
            .eliminate_dead_register_writes(&crate::x86::X86_MANIFEST, &config)
            .unwrap();
        assert_eq!(stack_stats.register_writes_eliminated, 0);
        assert!(stack.block(BlockId(0)).unwrap().fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Load { .. })));
    }

    #[test]
    fn register_ssa_places_diamond_and_loop_phis() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let rbx = RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64);
        let mut b0 = BasicBlock::new(BlockId(0), 0x1000);
        b0.terminator = Terminator::Branch {
            condition: None,
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut b1 = BasicBlock::new(BlockId(1), 0x1010);
        b1.fragments.push(write_const_fragment(rax, 1));
        b1.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut b2 = BasicBlock::new(BlockId(2), 0x1020);
        b2.fragments.push(write_const_fragment(rax, 2));
        b2.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut b3 = BasicBlock::new(BlockId(3), 0x1030);
        b3.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx, value);
        }));
        b3.terminator = Terminator::Return { target: None };
        let function = complete_function(vec![b0, b1, b2, b3]);
        let ssa = RegisterSsa::build(&function, &crate::x86::X86_MANIFEST).unwrap();
        let diamond = &ssa.phis[&BlockId(3)];
        let rax_phi = diamond
            .iter()
            .find(|phi| phi.reg.id.cid == crate::x86::regmap::RAX)
            .unwrap();
        assert_eq!(rax_phi.inputs.len(), 2);
        assert!(ssa.reads.values().any(|&value| value == rax_phi.output));

        let mut entry = BasicBlock::new(BlockId(0), 0x2000);
        entry.fragments.push(write_const_fragment(rax, 0));
        entry.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        let mut loop_ = BasicBlock::new(BlockId(1), 0x2010);
        loop_.fragments.push(rtl_fragment(|e| {
            let old = e.reg(rax);
            let one = e.imm(1, 64);
            let next = e.binop(BinOp::Add, old, one, 64);
            e.write_reg(rax, next);
        }));
        loop_.terminator = Terminator::Branch {
            condition: None,
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut exit = BasicBlock::new(BlockId(2), 0x2020);
        exit.terminator = Terminator::Return { target: None };
        let loop_fn = complete_function(vec![entry, loop_, exit]);
        let loop_ssa = RegisterSsa::build(&loop_fn, &crate::x86::X86_MANIFEST).unwrap();
        assert!(loop_ssa.phis[&BlockId(1)]
            .iter()
            .any(|phi| phi.reg.id.cid == crate::x86::regmap::RAX && phi.inputs.len() == 2));
    }

    #[test]
    fn register_ssa_records_partial_write_prior_version() {
        let rax_id = architectura_core::RegisterId::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
        );
        let rax = RegisterDesc::new(rax_id, 64);
        let ah = RegisterDesc::new(rax_id.at_offset(8), 8);
        let mut block = BasicBlock::new(BlockId(0), 0x3000);
        block.fragments.push(write_const_fragment(rax, 0x1234));
        block.fragments.push(write_const_fragment(ah, 0x56));
        block.terminator = Terminator::Return { target: None };
        let function = complete_function(vec![block]);
        let ssa = RegisterSsa::build(&function, &crate::x86::X86_MANIFEST).unwrap();
        let writes: Vec<_> = ssa.writes.values().copied().collect();
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[1].prior, Some(writes[0].output));
    }

    #[test]
    fn register_ssa_entry_backedge_merges_with_distinct_root() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let rbx = RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64);
        let mut entry = BasicBlock::new(BlockId(0), 0x3500);
        entry.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx, value);
        }));
        entry.terminator = Terminator::Branch {
            condition: None,
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut backedge = BasicBlock::new(BlockId(1), 0x3510);
        backedge.fragments.push(write_const_fragment(rax, 7));
        backedge.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(0)));
        let mut exit = BasicBlock::new(BlockId(2), 0x3520);
        exit.terminator = Terminator::Return { target: None };
        let function = complete_function(vec![entry, backedge, exit]);

        let ssa = RegisterSsa::build(&function, &crate::x86::X86_MANIFEST).unwrap();
        let phi = ssa.phis[&BlockId(0)]
            .iter()
            .find(|phi| phi.reg.id.cid == crate::x86::regmap::RAX)
            .unwrap();
        assert!(phi.inputs.contains_key(&SsaIncoming::Root(BlockId(0))));
        assert!(phi.inputs.contains_key(&SsaIncoming::Edge(SsaEdge {
            from: BlockId(1),
            to: BlockId(0),
            kind: SsaEdgeKind::Normal,
            site: None,
        })));
        assert!(ssa.reads.values().any(|&value| value == phi.output));
    }

    #[test]
    fn register_ssa_mixed_call_and_normal_join_has_edge_phi() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let rbx = RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64);
        let mut entry = BasicBlock::new(BlockId(0), 0x3600);
        entry.terminator = Terminator::Branch {
            condition: None,
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut normal = BasicBlock::new(BlockId(1), 0x3610);
        normal.fragments.push(write_const_fragment(rax, 1));
        normal.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut call = BasicBlock::new(BlockId(2), 0x3620);
        call.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0xdead),
            continuation: Some(crate::ir::test_cfg_block(BlockId(3))),
        };
        let mut join = BasicBlock::new(BlockId(3), 0x3630);
        join.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx, value);
        }));
        join.terminator = Terminator::Return { target: None };
        let function = complete_function(vec![entry, normal, call, join]);

        let ssa = RegisterSsa::build(&function, &crate::x86::X86_MANIFEST).unwrap();
        let phi = ssa.phis[&BlockId(3)]
            .iter()
            .find(|phi| phi.reg.id.cid == crate::x86::regmap::RAX)
            .unwrap();
        let normal = SsaIncoming::Edge(SsaEdge {
            from: BlockId(1),
            to: BlockId(3),
            kind: SsaEdgeKind::Normal,
            site: None,
        });
        let call_return = SsaIncoming::Edge(SsaEdge {
            from: BlockId(2),
            to: BlockId(3),
            kind: SsaEdgeKind::CallReturn,
            site: None,
        });
        assert!(phi.inputs.contains_key(&normal));
        let reset = phi.inputs[&call_return];
        assert!(matches!(
            ssa.values[reset.0 as usize].site,
            SsaDefSite::ResetEdge(edge) if edge.kind == SsaEdgeKind::CallReturn
        ));
    }

    #[test]
    fn register_ssa_distinguishes_normal_and_unwind_from_same_block() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let rbx = RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64);
        let mut source = BasicBlock::new(BlockId(0), 0x3700);
        source.fragments.push(write_const_fragment(rax, 1));
        source.fragments.push(rtl_fragment(|e| {
            let dead = e.reg(rbx);
            let one = e.imm(1, 64);
            let _ = e.binop(BinOp::Add, dead, one, 64);
            let address = e.imm(0x1000, 64);
            let _ = e.load(address, test_memory_request(8));
        }));
        source.fragments.push(write_const_fragment(rax, 2));
        source.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(1)));
        source.exceptional_edges.push(ExceptionalEdge {
            site: ExceptionalSite {
                block: BlockId(0),
                fragment: 1,
                event: EventId(4),
            },
            priority: ExceptionPriority(0),
            kind: None,
            target: BlockId(1),
        });
        let mut join = BasicBlock::new(BlockId(1), 0x3710);
        join.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx, value);
        }));
        join.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![source, join]);
        function
            .optimize_function(&crate::x86::X86_MANIFEST, &FunctionOptimizeConfig::strict())
            .unwrap();
        assert_eq!(
            function.blocks()[&BlockId(0)].fragments[1].node_index(NodeId(4)),
            Some(1),
            "fault node identity survives index-changing DCE"
        );

        let ssa = RegisterSsa::build(&function, &crate::x86::X86_MANIFEST).unwrap();
        let phi = ssa.phis[&BlockId(1)]
            .iter()
            .find(|phi| phi.reg.id.cid == crate::x86::regmap::RAX)
            .unwrap();
        for kind in [SsaEdgeKind::Normal, SsaEdgeKind::Unwind] {
            assert!(phi.inputs.contains_key(&SsaIncoming::Edge(SsaEdge {
                from: BlockId(0),
                to: BlockId(1),
                kind,
                site: (kind == SsaEdgeKind::Unwind).then_some(ExceptionalSite {
                    block: BlockId(0),
                    fragment: 1,
                    event: EventId(4),
                }),
            })));
        }
        let normal_edge = SsaIncoming::Edge(SsaEdge {
            from: BlockId(0),
            to: BlockId(1),
            kind: SsaEdgeKind::Normal,
            site: None,
        });
        let unwind_edge = SsaIncoming::Edge(SsaEdge {
            from: BlockId(0),
            to: BlockId(1),
            kind: SsaEdgeKind::Unwind,
            site: Some(ExceptionalSite {
                block: BlockId(0),
                fragment: 1,
                event: EventId(4),
            }),
        });
        assert_eq!(
            phi.inputs[&unwind_edge],
            ssa.writes[&EventSite {
                block: BlockId(0),
                fragment: 0,
                event: EventId(1),
            }]
                .output
        );
        assert_eq!(
            phi.inputs[&normal_edge],
            ssa.writes[&EventSite {
                block: BlockId(0),
                fragment: 2,
                event: EventId(1),
            }]
                .output
        );
    }

    #[test]
    fn disabled_function_passes_are_skipped() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let mut block = BasicBlock::new(BlockId(0), 0x3760);
        // The first write is dead: the second overwrites it before the return.
        block.fragments.push(write_const_fragment(rax, 1));
        block.fragments.push(write_const_fragment(rax, 2));
        block.terminator = Terminator::Return { target: None };
        let writes = |function: &Function| {
            function.blocks()[&BlockId(0)]
                .fragments
                .iter()
                .flat_map(|fragment| &fragment.nodes)
                .filter(|node| matches!(node, Node::WriteReg { .. }))
                .count()
        };

        let mut config = FunctionOptimizeConfig::strict();
        config.passes.register_dce = false;
        let mut kept = complete_function(vec![block.clone()]);
        let stats = kept
            .optimize_function(&crate::x86::X86_MANIFEST, &config)
            .unwrap();
        assert_eq!(stats.register_writes_eliminated, 0);
        assert_eq!(writes(&kept), 2);
        assert!(stats
            .mappings
            .stages
            .iter()
            .all(|stage| stage.pass != FunctionTransformPass::RegisterDce));

        config.passes = FunctionOptimizePasses::NONE;
        let mut untouched = complete_function(vec![block.clone()]);
        let stats = untouched
            .optimize_function(&crate::x86::X86_MANIFEST, &config)
            .unwrap();
        assert_eq!(stats.fixed_point_iterations, 1);
        assert!(stats.mappings.stages.is_empty());
        assert_eq!(writes(&untouched), 2);

        let mut optimized = complete_function(vec![block]);
        optimized
            .optimize_function(&crate::x86::X86_MANIFEST, &FunctionOptimizeConfig::strict())
            .unwrap();
        assert_eq!(writes(&optimized), 1);
        assert!(optimized
            .referenced_parent_registers(&crate::x86::X86_MANIFEST)
            .iter()
            .any(|parent| parent.id.cid == crate::x86::regmap::RAX && parent.bits == 64));
    }

    #[test]
    fn open_world_indirect_functions_optimize_without_register_sccp() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let mut block = BasicBlock::new(BlockId(0), 0x3770);
        block.fragments.push(write_const_fragment(rax, 1));
        block.fragments.push(rtl_fragment(|e| {
            let target = e.reg(rax);
            let _ = e.binop(BinOp::Add, target, target, 64);
        }));
        let target = block.fragments[1]
            .nodes
            .iter()
            .find_map(|node| match node {
                Node::ReadReg { dst, .. } => Some(*dst),
                _ => None,
            })
            .unwrap();
        block.terminator = Terminator::Jump(CfgTarget::Indirect {
            value: Some(BlockValue {
                fragment: 1,
                value: target,
            }),
            context: crate::ir::test_decode_edge(),
        });
        let mut function = complete_function(vec![block]);
        assert!(matches!(
            function
                .clone()
                .propagate_register_constants(&crate::x86::X86_MANIFEST),
            Err(FunctionError::UnresolvedIndirectTarget(BlockId(0)))
        ));
        let stats = function
            .optimize_function(&crate::x86::X86_MANIFEST, &FunctionOptimizeConfig::strict())
            .unwrap();
        assert!(stats
            .mappings
            .stages
            .iter()
            .all(|stage| stage.pass != FunctionTransformPass::RegisterSccp));
        assert!(function.blocks()[&BlockId(0)]
            .terminator
            .has_indirect_target());
    }

    #[test]
    fn zero_function_iteration_budget_is_a_gated_noop() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let mut block = BasicBlock::new(BlockId(0), 0x3750);
        block.fragments.push(write_const_fragment(rax, 1));
        block.terminator = Terminator::Return { target: None };

        let mut config = FunctionOptimizeConfig::strict();
        config.max_iterations = 0;

        let mut complete = complete_function(vec![block.clone()]);
        let before = format!("{:?}", complete.block(BlockId(0)).unwrap().fragments);
        let stats = complete
            .optimize_function(&crate::x86::X86_MANIFEST, &config)
            .unwrap();
        assert_eq!(stats.fixed_point_iterations, 0);
        assert_eq!(
            format!("{:?}", complete.block(BlockId(0)).unwrap().fragments),
            before
        );

        let mut incomplete = Function::new(BlockId(0));
        incomplete.insert_block(block);
        assert!(matches!(
            incomplete.optimize_function(&crate::x86::X86_MANIFEST, &config),
            Err(FunctionError::IncompleteFunction)
        ));
    }

    #[test]
    fn vector_clobber_invalidates_the_canonical_wide_parent() {
        let id = architectura_core::RegisterId::physical(
            crate::x86::regmap::VEC_BASE,
            crate::x86::regmap::ARCH,
        );
        let dst_id = architectura_core::RegisterId::physical(
            crate::x86::regmap::VEC_BASE + 1,
            crate::x86::regmap::ARCH,
        );
        let views = [128, 256, 512].map(|bits| RegisterDesc::new(id, bits));
        let destinations = [128, 256, 512].map(|bits| RegisterDesc::new(dst_id, bits));
        let mut block = BasicBlock::new(BlockId(0), 0x3800);
        for view in views {
            block.fragments.push(write_const_fragment(view, 0x55));
        }
        block.fragments.push(rtl_fragment(|e| {
            e.intrinsic("vec.clobber", &[], &[id]);
        }));
        block.fragments.push(rtl_fragment(|e| {
            for (view, destination) in views.into_iter().zip(destinations) {
                let value = e.reg(view);
                e.write_reg(destination, value);
            }
        }));
        block.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![block]);

        let before = RegisterSsa::build(&function, &crate::x86::X86_MANIFEST).unwrap();
        let clobber = before.clobbers.values().next().unwrap();
        assert_eq!(clobber.outputs.len(), 1);
        assert_eq!(clobber.outputs.keys().next().unwrap().bits, 512);
        let stats = function
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 0);
        assert_eq!(
            function.block(BlockId(0)).unwrap().fragments[4]
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::ReadReg { .. }))
                .count(),
            3
        );
    }

    #[test]
    fn register_sccp_folds_across_instruction_boundaries() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let rbx = RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64);
        let mut block = BasicBlock::new(BlockId(0), 0x4000);
        block.fragments.push(write_const_fragment(rax, 5));
        block.fragments.push(rtl_fragment(|e| {
            let old = e.reg(rax);
            let three = e.imm(3, 64);
            let result = e.binop(BinOp::Add, old, three, 64);
            e.write_reg(rbx, result);
        }));
        block.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![block]);
        let stats = function
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 1);
        let second = &function.block(BlockId(0)).unwrap().fragments[1];
        assert!(!second
            .nodes
            .iter()
            .any(|node| matches!(node, Node::ReadReg { .. })));
        assert!(second
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { value: 8, .. })));
        assert!(!second
            .nodes
            .iter()
            .any(|node| matches!(node, Node::BinOp { .. })));
    }

    #[test]
    fn register_sccp_meets_phi_constants_and_merges_ah() {
        let rax_id = architectura_core::RegisterId::physical(
            crate::x86::regmap::RAX,
            crate::x86::regmap::ARCH,
        );
        let rax = RegisterDesc::new(rax_id, 64);
        let ah = RegisterDesc::new(rax_id.at_offset(8), 8);
        let rbx = RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64);

        let mut b0 = BasicBlock::new(BlockId(0), 0x5000);
        b0.terminator = Terminator::Branch {
            condition: None,
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut b1 = BasicBlock::new(BlockId(1), 0x5010);
        b1.fragments.push(write_const_fragment(rax, 7));
        b1.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut b2 = BasicBlock::new(BlockId(2), 0x5020);
        b2.fragments.push(write_const_fragment(rax, 7));
        b2.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut b3 = BasicBlock::new(BlockId(3), 0x5030);
        b3.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx, value);
        }));
        b3.terminator = Terminator::Return { target: None };
        let mut diamond = complete_function(vec![b0, b1, b2, b3]);
        let stats = diamond
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 1);
        assert!(diamond.block(BlockId(3)).unwrap().fragments[0]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { value: 7, .. })));

        let mut merge = BasicBlock::new(BlockId(0), 0x6000);
        merge.fragments.push(write_const_fragment(rax, 0x1122));
        merge.fragments.push(write_const_fragment(ah, 0x33));
        merge.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx, value);
        }));
        merge.terminator = Terminator::Return { target: None };
        let mut merge_fn = complete_function(vec![merge]);
        merge_fn
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        assert!(merge_fn.block(BlockId(0)).unwrap().fragments[2]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { value: 0x3322, .. })));
    }

    #[test]
    fn propagated_opaque_predicate_folds_cfg_and_dead_arm() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let mut predicate_emitter = RtlEmitter::new();
        let value = predicate_emitter.reg(rax);
        let one = predicate_emitter.imm(1, 64);
        let condition = predicate_emitter.compare(architectura_core::CmpOp::Eq, value, one);
        let predicate = predicate_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut b0 = BasicBlock::new(BlockId(0), 0x7000);
        b0.fragments.push(write_const_fragment(rax, 1));
        b0.fragments.push(predicate);
        b0.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 1,
                value: condition,
            }),
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut taken = BasicBlock::new(BlockId(1), 0x7010);
        taken.terminator = Terminator::Return { target: None };
        let mut dead = BasicBlock::new(BlockId(2), 0x7020);
        dead.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![b0, taken, dead]);

        function
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        let stats = function.simplify_constant_control_flow().unwrap();
        assert_eq!(stats.branches_folded, 1);
        assert_eq!(stats.blocks_removed, 1);
        assert!(matches!(
            function.block(BlockId(0)).unwrap().terminator,
            Terminator::Jump(CfgTarget::Block {
                block: BlockId(1),
                ..
            })
        ));
        assert!(function.block(BlockId(2)).is_none());
        let second = function
            .optimize_function(&crate::x86::X86_MANIFEST, &FunctionOptimizeConfig::strict())
            .unwrap();
        assert_eq!(second.register_reads_replaced, 0);
        assert_eq!(second.register_writes_eliminated, 0);
        assert_eq!(second.branches_folded, 0);
        assert_eq!(second.blocks_removed, 0);
    }

    #[test]
    fn constant_cfg_pruning_preserves_unreachable_persistent_choice_plan() {
        let mut predicate = RtlEmitter::new();
        let condition = predicate.imm(1, 1);
        let mut entry = BasicBlock::new(BlockId(0), 0x7100);
        entry
            .fragments
            .push(predicate.finish_legacy(ControlEffect::FallThrough));
        entry.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };

        let mut taken = BasicBlock::new(BlockId(1), 0x7110);
        taken.terminator = Terminator::Return { target: None };

        let request = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::ExecutionSession,
            Some(ChoiceKey::new(0x55)),
            ChoiceDomain::Any,
        )
        .resolve(8);
        let mut choice = RtlEmitter::new();
        let _dead_but_persistent = choice.choice(request);
        let mut dead = BasicBlock::new(BlockId(2), 0x7120);
        dead.fragments
            .push(choice.finish_legacy(ControlEffect::FallThrough));
        dead.terminator = Terminator::Return { target: None };

        let mut function = complete_function(vec![entry, taken, dead]);
        let plan = function.persistent_choice_plan().unwrap();
        let stats = function.simplify_constant_control_flow().unwrap();
        assert_eq!(stats.branches_folded, 1);
        assert_eq!(stats.blocks_removed, 0);
        assert!(function.block(BlockId(2)).is_some());
        assert_eq!(function.persistent_choice_plan().unwrap(), plan);
    }

    #[test]
    fn unresolved_call_reseeds_register_ssa() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let rbx = RegisterDesc::physical(crate::x86::regmap::RBX, crate::x86::regmap::ARCH, 64);
        let mut call = BasicBlock::new(BlockId(0), 0x8000);
        call.fragments.push(write_const_fragment(rax, 1));
        call.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0xdead),
            continuation: Some(crate::ir::test_cfg_block(BlockId(1))),
        };
        let mut continuation = BasicBlock::new(BlockId(1), 0x8010);
        continuation.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx, value);
        }));
        continuation.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![call, continuation]);
        let stats = function
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        assert_eq!(stats.register_reads_replaced, 0);
        assert!(function.block(BlockId(1)).unwrap().fragments[0]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::ReadReg { .. })));

        let mut entry = BasicBlock::new(BlockId(0), 0x8100);
        entry.terminator = Terminator::Branch {
            condition: None,
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut normal = BasicBlock::new(BlockId(1), 0x8110);
        normal.fragments.push(write_const_fragment(rax, 1));
        normal.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut call = BasicBlock::new(BlockId(2), 0x8120);
        call.fragments.push(write_const_fragment(rax, 1));
        call.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0xbeef),
            continuation: Some(crate::ir::test_cfg_block(BlockId(3))),
        };
        let mut join = BasicBlock::new(BlockId(3), 0x8130);
        join.fragments.push(rtl_fragment(|e| {
            let value = e.reg(rax);
            e.write_reg(rbx, value);
        }));
        join.terminator = Terminator::Return { target: None };
        let mut mixed = complete_function(vec![entry, normal, call, join]);
        let stats = mixed
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        assert_eq!(
            stats.register_reads_replaced, 0,
            "call path contributes unknown state at a mixed join"
        );
    }

    fn stack_store_fragment(offset: i64, bits: u16, value: u64) -> Fragment {
        rtl_fragment(|e| {
            let sp = e.reg(crate::x86::X86_MANIFEST.register_file.stack_pointer);
            let displacement = e.imm(offset as u64, 64);
            let address = e.binop(BinOp::Add, sp, displacement, 64);
            let value = e.imm(value, bits);
            e.store(address, value, test_memory_request(bits));
        })
    }

    fn stack_load_fragment(offset: i64, bits: u16, destination: RegisterDesc) -> Fragment {
        rtl_fragment(|e| {
            let sp = e.reg(crate::x86::X86_MANIFEST.register_file.stack_pointer);
            let displacement = e.imm(offset as u64, 64);
            let address = e.binop(BinOp::Add, sp, displacement, 64);
            let value = e.load(address, test_memory_request(bits));
            e.write_reg(destination, value);
        })
    }

    fn stack_load_fragment_with_request(
        offset: i64,
        destination: RegisterDesc,
        request: architectura_core::MemoryAccessRequest,
    ) -> Fragment {
        rtl_fragment(|e| {
            let sp = e.reg(crate::x86::X86_MANIFEST.register_file.stack_pointer);
            let displacement = e.imm(offset as u64, 64);
            let address = e.binop(BinOp::Add, sp, displacement, 64);
            let value = e.load(address, request);
            e.write_reg(destination, value);
        })
    }

    fn stack_test_site(op: u32) -> architectura_core::SemanticSite {
        architectura_core::SemanticSite::try_new(
            architectura_core::SemanticProgramIdentity::try_new(
                "ir.stack-memory-provenance-test",
                architectura_core::SemanticProgramRevision::new(1),
                &architectura_core::ResourceLimits::STANDARD,
            )
            .unwrap(),
            [architectura_core::SemanticPathElement::Op(op)],
            None,
            None,
            &architectura_core::ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn pc_derived_stack_store_fragment(offset: i64, value: u64) -> Fragment {
        let site = stack_test_site(0)
            .try_refine(
                architectura_core::SemanticSiteRefinement::new().with_pc_derived_constant(
                    architectura_core::PcDerivedConstantOrigin::relocatable(
                        architectura_core::ProgramCounterBase::InstructionAddress,
                        value,
                        0,
                    ),
                ),
                &architectura_core::ResourceLimits::STANDARD,
            )
            .unwrap();
        let store_site = stack_test_site(1);
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_site(Some(site.as_ref()));
        let value = emitter.imm(value, 64);
        emitter.set_semantic_site(Some(store_site.as_ref()));
        let sp = emitter.reg(crate::x86::X86_MANIFEST.register_file.stack_pointer);
        let displacement = emitter.imm(offset as u64, 64);
        let address = emitter.binop(BinOp::Add, sp, displacement, 64);
        emitter.store(address, value, test_memory_request(64));
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    #[test]
    fn stack_memory_ssa_forwards_cross_instruction_constant() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 32);
        let mut block = BasicBlock::new(BlockId(0), 0x9000);
        block.fragments.push(stack_store_fragment(-16, 32, 0x1234));
        block.fragments.push(stack_load_fragment(-16, 32, rax));
        block.terminator = Terminator::Return { target: None };
        let mut strict = complete_function(vec![block.clone()]);

        let stats = strict
            .optimize_stack_memory(&crate::x86::X86_MANIFEST, &StackMemoryConfig::strict())
            .unwrap();
        assert_eq!(stats.loads_forwarded, 0);
        assert_eq!(stats.stores_eliminated, 0);
        assert!(strict.block(BlockId(0)).unwrap().fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Load { .. })));

        let mut analysis = complete_function(vec![block.clone()]);
        let forwarded_load = analysis.block(BlockId(0)).unwrap().fragments[1]
            .nodes_with_ids()
            .find_map(|(event, node)| matches!(node, Node::Load { .. }).then_some(event))
            .unwrap();
        let forwarded_site = EventSite {
            block: BlockId(0),
            fragment: 1,
            event: forwarded_load,
        };
        let stats = analysis
            .optimize_stack_memory(&crate::x86::X86_MANIFEST, &StackMemoryConfig::analysis())
            .unwrap();
        assert_eq!(stats.loads_forwarded, 1);
        assert_eq!(stats.stores_eliminated, 0);
        assert!(analysis.block(BlockId(0)).unwrap().fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { value: 0x1234, .. })));
        assert!(!analysis.block(BlockId(0)).unwrap().fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Load { .. })));
        assert!(stats
            .mappings
            .events
            .iter()
            .any(|mapping| mapping.old == forwarded_site && mapping.new.is_none()));
        assert!(matches!(
            analysis.resolve_event(forwarded_site).unwrap().operation,
            EventOperation::Node(Node::Const { value: 0x1234, .. })
        ));

        let mut aggressive = complete_function(vec![block]);
        let stats = aggressive
            .optimize_stack_memory(
                &crate::x86::X86_MANIFEST,
                &StackMemoryConfig::assume_private_stack_accesses_non_faulting(),
            )
            .unwrap();
        assert_eq!(stats.loads_forwarded, 1);
        assert_eq!(stats.stores_eliminated, 1);
        assert!(!aggressive.block(BlockId(0)).unwrap().fragments[0]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Store { .. })));
    }

    #[test]
    fn stack_memory_optimization_rejects_observable_or_mismatched_contracts() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 32);

        let mut volatile = test_memory_request(32);
        volatile.volatility = architectura_core::MemoryVolatility::Volatile;
        let mut volatile_block = BasicBlock::new(BlockId(0), 0x9100);
        volatile_block
            .fragments
            .push(stack_store_fragment(-16, 32, 0x1234));
        volatile_block
            .fragments
            .push(stack_load_fragment_with_request(-16, rax, volatile));
        volatile_block.terminator = Terminator::Return { target: None };
        let mut volatile_function = complete_function(vec![volatile_block]);
        assert!(matches!(
            volatile_function
                .optimize_stack_memory(&crate::x86::X86_MANIFEST, &StackMemoryConfig::analysis(),),
            Err(StackMemoryError::UnsupportedMemory(_))
        ));

        let mut different_space = test_memory_request(32);
        different_space.address_space = architectura_core::AddrSpace::Code;
        let mut mismatched_block = BasicBlock::new(BlockId(0), 0x9200);
        mismatched_block
            .fragments
            .push(stack_store_fragment(-16, 32, 0x1234));
        mismatched_block
            .fragments
            .push(stack_load_fragment_with_request(-16, rax, different_space));
        mismatched_block.terminator = Terminator::Return { target: None };
        let mut mismatched_function = complete_function(vec![mismatched_block]);
        assert!(matches!(
            mismatched_function
                .optimize_stack_memory(&crate::x86::X86_MANIFEST, &StackMemoryConfig::analysis(),),
            Err(StackMemoryError::UnsupportedMemory(_))
        ));
    }

    #[test]
    fn stack_memory_ssa_meets_equal_diamond_stores() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let mut entry = BasicBlock::new(BlockId(0), 0xa000);
        entry.terminator = Terminator::Branch {
            condition: None,
            taken: crate::ir::test_cfg_block(BlockId(1)),
            fallthrough: crate::ir::test_cfg_block(BlockId(2)),
        };
        let mut left = BasicBlock::new(BlockId(1), 0xa010);
        left.fragments.push(stack_store_fragment(24, 64, 9));
        left.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut right = BasicBlock::new(BlockId(2), 0xa020);
        right.fragments.push(stack_store_fragment(24, 64, 9));
        right.terminator = Terminator::Jump(crate::ir::test_cfg_block(BlockId(3)));
        let mut join = BasicBlock::new(BlockId(3), 0xa030);
        join.fragments.push(stack_load_fragment(24, 64, rax));
        join.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![entry, left, right, join]);

        let before = StackMemorySsa::build(&function, &crate::x86::X86_MANIFEST).unwrap();
        assert_eq!(before.phis[&BlockId(3)].len(), 1);
        function
            .optimize_stack_memory(&crate::x86::X86_MANIFEST, &StackMemoryConfig::analysis())
            .unwrap();
        assert!(function.block(BlockId(3)).unwrap().fragments[0]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { value: 9, .. })));
    }

    #[test]
    fn stack_memory_refuses_pc_derived_constant_forwarding() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);
        let mut block = BasicBlock::new(BlockId(0), 0xa100);
        block
            .fragments
            .push(pc_derived_stack_store_fragment(-16, 0x1234));
        block.fragments.push(stack_load_fragment(-16, 64, rax));
        block.terminator = Terminator::Return { target: None };
        let mut function = complete_function(vec![block]);

        let stats = function
            .optimize_stack_memory(&crate::x86::X86_MANIFEST, &StackMemoryConfig::analysis())
            .unwrap();
        assert_eq!(stats.loads_forwarded, 0);
        assert!(function.block(BlockId(0)).unwrap().fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Load { .. })));
    }

    #[test]
    fn stack_memory_rejects_hidden_stack_pointer_clobbers() {
        let sp = crate::x86::X86_MANIFEST.register_file.stack_pointer;
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 64);

        let mut descriptor = OpaqueIntrinsic::legacy_value("clobber.sp", 0, 1);
        descriptor.registers = vec![OpaqueRegisterEffect {
            target: OpaqueRegisterTarget::Storage(sp.id),
            effect: OpaqueRegisterEffectKind::ConservativeClobber,
        }];
        descriptor.fidelity.facets = descriptor
            .fidelity
            .facets
            .union(architectura_core::ObservableFacets::REGISTERS);
        let mut opaque = BasicBlock::new(BlockId(0), 0xa200);
        opaque.fragments.push(stack_store_fragment(-16, 64, 1));
        opaque.fragments.push(rtl_fragment(|emitter| {
            let _ = emitter.opaque_intrinsic(descriptor, &[]);
        }));
        opaque.fragments.push(stack_load_fragment(-16, 64, rax));
        opaque.terminator = Terminator::Return { target: None };
        assert!(matches!(
            StackMemorySsa::build(&complete_function(vec![opaque]), &crate::x86::X86_MANIFEST),
            Err(StackMemoryError::UnstableStackPointer(..))
        ));

        let mut descriptor = OpaqueIntrinsic::legacy_value("clobber.all", 0, 1);
        descriptor.registers = vec![OpaqueRegisterEffect {
            target: OpaqueRegisterTarget::AllArchitecturalState,
            effect: OpaqueRegisterEffectKind::ConservativeClobber,
        }];
        descriptor.fidelity.facets = descriptor
            .fidelity
            .facets
            .union(architectura_core::ObservableFacets::REGISTERS)
            .union(architectura_core::ObservableFacets::FLAGS);
        let mut aggregate = BasicBlock::new(BlockId(0), 0xa280);
        aggregate.fragments.push(rtl_fragment(|emitter| {
            let _ = emitter.opaque_intrinsic(descriptor, &[]);
        }));
        aggregate.terminator = Terminator::Return { target: None };
        assert!(matches!(
            StackMemorySsa::build(
                &complete_function(vec![aggregate]),
                &crate::x86::X86_MANIFEST
            ),
            Err(StackMemoryError::UnstableStackPointer(..))
        ));

        let bank = architectura_core::IndexedRegisterBank::new(sp.id, 1, 1, sp.bits).unwrap();
        let mut indexed = BasicBlock::new(BlockId(0), 0xa300);
        indexed.fragments.push(stack_store_fragment(-16, 64, 1));
        indexed.fragments.push(rtl_fragment(|emitter| {
            let index = emitter.imm(0, 1);
            let value = emitter.imm(0, sp.bits);
            emitter.declare_indexed_register_write(bank, index, value);
        }));
        indexed.fragments.push(stack_load_fragment(-16, 64, rax));
        indexed.terminator = Terminator::Return { target: None };
        assert!(matches!(
            StackMemorySsa::build(&complete_function(vec![indexed]), &crate::x86::X86_MANIFEST),
            Err(StackMemoryError::UnstableStackPointer(..))
        ));
    }

    #[test]
    fn stack_memory_rejects_overlap_across_signed_offset_boundary() {
        let rax = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 8);
        let mut block = BasicBlock::new(BlockId(0), 0xa400);
        block.fragments.push(stack_store_fragment(i64::MAX, 16, 1));
        block.fragments.push(stack_load_fragment(i64::MIN, 8, rax));
        block.terminator = Terminator::Return { target: None };
        assert!(matches!(
            StackMemorySsa::build(&complete_function(vec![block]), &crate::x86::X86_MANIFEST),
            Err(StackMemoryError::OverlappingSlots(..))
        ));
    }

    #[test]
    fn stack_memory_rejects_overlap_calls_and_unstable_sp() {
        let rax16 = RegisterDesc::physical(crate::x86::regmap::RAX, crate::x86::regmap::ARCH, 16);
        let mut overlap = BasicBlock::new(BlockId(0), 0xb000);
        overlap.fragments.push(stack_store_fragment(0, 32, 1));
        overlap.fragments.push(stack_load_fragment(2, 16, rax16));
        overlap.terminator = Terminator::Return { target: None };
        let overlap_fn = complete_function(vec![overlap]);
        assert!(matches!(
            StackMemorySsa::build(&overlap_fn, &crate::x86::X86_MANIFEST),
            Err(StackMemoryError::OverlappingSlots(..))
        ));

        let mut call = BasicBlock::new(BlockId(0), 0xb100);
        call.fragments.push(stack_store_fragment(0, 64, 1));
        call.terminator = Terminator::Call {
            target: crate::ir::test_cfg_direct(0xfeed),
            continuation: None,
        };
        let call_fn = complete_function(vec![call]);
        assert!(matches!(
            StackMemorySsa::build(&call_fn, &crate::x86::X86_MANIFEST),
            Err(StackMemoryError::CallOrIndirect(BlockId(0)))
        ));

        let mut moving = BasicBlock::new(BlockId(0), 0xb200);
        moving.fragments.push(rtl_fragment(|e| {
            let value = e.imm(0x1000, 64);
            e.write_reg(crate::x86::X86_MANIFEST.register_file.stack_pointer, value);
        }));
        moving.fragments.push(stack_store_fragment(0, 64, 1));
        moving.terminator = Terminator::Return { target: None };
        let moving_fn = complete_function(vec![moving]);
        assert!(matches!(
            StackMemorySsa::build(&moving_fn, &crate::x86::X86_MANIFEST),
            Err(StackMemoryError::UnstableStackPointer(..))
        ));
    }
}
