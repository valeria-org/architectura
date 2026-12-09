//! Independent concrete semantics used as a conformance oracle.
//!
//! # Independence
//!
//! This crate deliberately does not share constant folding or expression
//! evaluation with `archsem-simplify`, `archsem-symex`, or LLVM. Its
//! concrete bit-vector implementation is small, bounded, and intentionally
//! straightforward so disagreements expose bugs instead of reproducing them.
//! `archsem-core` contributes only the neutral operation and effect descriptors.
//!
//! # Definedness
//!
//! Values have exact widths in `1..=512` and canonical little-endian limbs.
//! Raw shifts/rotates with a count greater than or equal to their width,
//! division or remainder by zero, signed minimum divided by minus one, invalid
//! lanes, and invalid shuffle selectors return [`PartialOperation`]. They never
//! inherit host-language overflow, panic, or target-IR poison. Operations beyond
//! the deliberately bounded domain return [`UnsupportedOperation`]; callers
//! must totalize them or retain the architectural fault/opaque boundary.
//!
//! # Execution bounds and non-goals
//!
//! [`ExecutionConfig`] places public finite bounds on steps, events, mutations,
//! correlated choices, and structured opaque invocations. Bounds are checked
//! before calling a mutating environment hook. The stock [`ConcreteEnvironment`]
//! models only exact register cells and byte-addressed concrete memory; it does
//! not guess subregister aliasing, OS/ABI state, symbolic values, memory alias
//! classes, opaque behavior, or floating-point policy.
//!
//! A taken guarded fault or unconditional emitter fault produces
//! [`ReferenceCompletion::ArchitecturalExit`] and suppresses every later value
//! or effect call. Injected environments are still eager and have no generic
//! rollback hook. Consequently [`ReferenceExecution::outcome`] always exposes
//! the raw mutations that actually occurred, while
//! [`ReferenceExecution::visible_state`] separately reports the architectural
//! state. Restartable faults needing rollback return the typed
//! [`ReferenceVisibilityBoundary::RestartableRollbackRequired`] boundary and
//! the last committed visible prefix; metadata alone is never presented as an
//! executable rollback. Architecture-selected multi-store outcomes instead use
//! [`ArchitecturallyVisibleState::PermittedMemorySubset`], which separates the
//! committed state from ordered independently optional memory mutations without
//! choosing one concrete subset.
//!
//! A false explicit modeled-domain requirement (`IrEmitter::require`) is not a
//! fault: it produces [`ReferenceCompletion::RequirementViolated`] naming the
//! requirement, suppresses every later call exactly like an exit, and reports
//! [`ReferenceVisibilityBoundary::RequirementViolated`] because the semantics
//! claim nothing about the state at that point.

mod behavior;
mod bitvector;
mod emitter;
mod environment;
mod execution;
pub mod softfloat;
mod vector;

#[cfg(feature = "arm64-guest")]
pub mod aarch64;
#[cfg(feature = "arm64-guest")]
pub mod aarch64_asimd_access;
#[cfg(feature = "arm64-guest")]
pub mod aarch64_bti;
pub mod aarch64_crypto;
#[cfg(feature = "arm64-guest")]
pub mod aarch64_flat_tme;
#[cfg(feature = "arm64-guest")]
pub mod aarch64_guest;
#[cfg(feature = "arm64-guest")]
pub mod aarch64_hints;
#[cfg(feature = "arm64-semantics")]
pub mod aarch64_memory;
#[cfg(feature = "arm64-semantics")]
pub mod aarch64_ordered_simd;
pub mod aarch64_walk;

pub use behavior::{
    compare_instruction_behaviors, BehaviorCaseIdentity, BehaviorComparison,
    BehaviorComparisonUnknown, BehaviorCompletion, BehaviorControlCall, BehaviorControlSuccessor,
    BehaviorExtractionBoundary, BehaviorExtractionError, BehaviorSetBoundary, BehaviorSetCoverage,
    BehaviorSetError, BehaviorSetLimits, BehaviorSetResource, InstructionBehavior,
    InstructionBehaviorSet, ScopedChoiceBehavior,
};
pub use bitvector::{
    evaluate_binop, evaluate_compare, evaluate_select, evaluate_unop, BitVector, EvaluationError,
    PartialOperation, UnsupportedOperation, MAX_VALUE_BITS,
};
pub use emitter::{
    execute_sem_program, map_concrete_control, ArchitecturallyVisibleState, ConcreteControl,
    ReferenceArchitecturalExit, ReferenceBoundary, ReferenceCompletion, ReferenceCompletionError,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceEmitterError, ReferenceEmitterState,
    ReferenceExecution, ReferenceExitSource, ReferenceMemoryMutation, ReferenceMetadata,
    ReferenceProgramInput, ReferenceTraceEvent, ReferenceValue, ReferenceVisibilityBoundary,
};
#[cfg(feature = "arm64-semantics")]
pub use environment::OpaqueGcsCompareExchange;
pub use environment::{
    AtomicMemoryEffect, AtomicMemoryOperation, ChoiceEnvironment, ConcreteEnvironment,
    ExclusiveStoreEffect, FaultInjectingEnvironment, FloatingPointEnvironment,
    FloatingPointRequest, MemoryAccessFilter, MemoryEnvironment, NthMemoryFault,
    ObservedOpaqueResult, OpaqueEnvironment, OpaqueInvocation, OpaqueMemoryAccess,
    OpaqueMemoryOrder, OpaqueMemoryTrace, OpaqueResult, ReferenceEnvironment, RegisterEnvironment,
    UnsupportedEnvironment,
};
pub use execution::{
    Aarch64AsimdByteAccess, Aarch64AsimdFaultAccess, Aarch64AsimdMemoryAttempt,
    Aarch64AsimdObservation, Aarch64TagLookup, Aarch64TranslationAttempt, ChoiceBoundary,
    EnvironmentError, ExecutionConfig, ExecutionEvent, ExecutionLimit, ExecutionOutcome,
    ExecutionSession, ExecutionSessionState, ExecutionStats, MemoryAccessKind, MemoryDelta,
    MemoryObservations, MemoryStoreProgress, MemoryWriteFragment, ReferenceError, RegisterDelta,
    ReservationEstablish, StateDelta,
};
pub use vector::{
    broadcast, extract_element, insert_element, lut, mask_blend, shuffle_bytes, vector_binop,
    vector_compare, vector_reduce, vector_shift_var, vector_unop, VectorShape,
};
