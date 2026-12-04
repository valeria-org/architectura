//! Explicit execution-policy boundaries for effects outside the pure evaluator.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::ir::{
    BlockId, CallMemoryEffect, CallSummary, ExceptionalEdge, ExceptionalMemoryState, ParentReg,
    TransactionRegionId,
};
use architectura_core::{
    AddrSpace, AddressableUnitWidth, AtomicOp, Atomicity, BinOp, ControlTrap, FalseGuardEffect,
    FalseLoadValue, FaultKind, FenceRequest, GuardPolicy, MemoryAccessClass, MemoryAccessRequest,
    MemoryEndian, MemoryEventContract, MemoryOrdering, MemoryVolatility, OpaqueExecutionId,
    OpaqueIntrinsic, ProgressModel, ReservationAction, TransactionModel, TransferMask,
};

use crate::symex::{ExprArena, ExprError, ExprId, SymbolicTarget};

/// Policy family which rejected an execution request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PolicyDomain {
    Memory,
    Intrinsic,
    Call,
    Effect,
}

/// A fallible policy implementation failed independently of guest control flow.
///
/// Unsupported guest behavior is not an error: policies return their explicit
/// `Unsupported` decision instead. This type is reserved for malformed policy
/// output, resource failures, and implementation-specific rejections.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PolicyError {
    Expression(ExprError),
    Rejected {
        domain: PolicyDomain,
        message: Box<str>,
    },
    ResultArity {
        domain: PolicyDomain,
        expected: usize,
        actual: usize,
    },
    ResultWidth {
        domain: PolicyDomain,
        index: usize,
        expected: u16,
        actual: u16,
    },
    UnexpectedCallOutput {
        register: ParentReg,
    },
    MissingCallOutput {
        register: ParentReg,
    },
}

impl PolicyError {
    pub fn rejected(domain: PolicyDomain, message: impl Into<Box<str>>) -> Self {
        Self::Rejected {
            domain,
            message: message.into(),
        }
    }
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Expression(error) => write!(f, "policy expression failure: {error}"),
            Self::Rejected { domain, message } => {
                write!(f, "{domain:?} policy rejected execution: {message}")
            }
            Self::ResultArity {
                domain,
                expected,
                actual,
            } => write!(
                f,
                "{domain:?} policy returned {actual} results, expected {expected}"
            ),
            Self::ResultWidth {
                domain,
                index,
                expected,
                actual,
            } => write!(
                f,
                "{domain:?} policy result {index} is {actual} bits, expected {expected}"
            ),
            Self::UnexpectedCallOutput { register } => {
                write!(f, "call policy returned undeclared output {register:?}")
            }
            Self::MissingCallOutput { register } => {
                write!(f, "call policy omitted declared output {register:?}")
            }
        }
    }
}

impl std::error::Error for PolicyError {}

impl From<ExprError> for PolicyError {
    fn from(error: ExprError) -> Self {
        Self::Expression(error)
    }
}

/// One instantiated load presented to a memory policy.
///
/// `address` is absent only on a constant-false conditional access whose
/// contract suppresses (or leaves unknown) address evaluation.
pub struct MemoryLoad<'a> {
    pub address: Option<ExprId>,
    pub condition: Option<ExprId>,
    pub request: &'a MemoryAccessRequest,
}

/// One instantiated store presented to a memory policy.
///
/// `address` or `value` can be absent only on a constant-false conditional
/// access whose descriptor does not require that operand to be evaluated.
pub struct MemoryStore<'a> {
    pub address: Option<ExprId>,
    pub value: Option<ExprId>,
    pub condition: Option<ExprId>,
    pub request: &'a MemoryAccessRequest,
}

/// One instantiated write-permission probe presented to a memory policy: the
/// policy decides whether a store of `request.data_width_bits` at `address`
/// would fault, without the probe moving data or changing memory.
///
/// `address` is absent only on a constant-false conditional probe whose
/// contract suppresses address evaluation.
pub struct MemoryWriteProbe<'a> {
    pub address: Option<ExprId>,
    pub condition: Option<ExprId>,
    pub request: &'a MemoryAccessRequest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemoryLoadDecision {
    Value(ExprId),
    Fault { kind: Option<FaultKind> },
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemoryStoreDecision {
    Applied,
    Fault { kind: Option<FaultKind> },
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MemoryWriteProbeDecision {
    /// The write would be permitted; nothing else happens.
    Permitted,
    Fault {
        kind: Option<FaultKind>,
    },
    Unsupported,
}

/// Guest-memory semantics selected by the execution context.
///
/// `State` is cloned at every path fork. The executor invokes each operation on
/// a staged clone and commits it only after a successful, width-valid decision.
/// Policies therefore cannot leak a partial store into a path after returning
/// an error or `Unsupported`.
pub trait MemoryPolicy {
    type State: Clone;

    fn initial_state(&self) -> Self::State;

    fn load(
        &self,
        arena: &mut ExprArena,
        state: &mut Self::State,
        access: MemoryLoad<'_>,
    ) -> Result<MemoryLoadDecision, PolicyError>;

    fn store(
        &self,
        arena: &mut ExprArena,
        state: &mut Self::State,
        access: MemoryStore<'_>,
    ) -> Result<MemoryStoreDecision, PolicyError>;

    /// Decide a write-permission probe. It must not change `state`.
    /// Defaulted to `Unsupported`: a policy that does not model write
    /// permission must not be mistaken for one that granted it.
    fn probe_write(
        &self,
        arena: &mut ExprArena,
        state: &Self::State,
        access: MemoryWriteProbe<'_>,
    ) -> Result<MemoryWriteProbeDecision, PolicyError> {
        let _ = (arena, state, access);
        Ok(MemoryWriteProbeDecision::Unsupported)
    }
}

/// Conservative memory policy used by [`ExecutionContext::default`].
#[derive(Clone, Copy, Debug, Default)]
pub struct UnsupportedMemoryPolicy;

impl MemoryPolicy for UnsupportedMemoryPolicy {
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
        Ok(MemoryStoreDecision::Unsupported)
    }
}

/// One instantiated opaque invocation presented to an intrinsic policy.
pub struct IntrinsicCall<'a> {
    pub execution: OpaqueExecutionId,
    pub descriptor: &'a OpaqueIntrinsic,
    pub arguments: &'a [ExprId],
    pub result_widths: &'a [u16],
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IntrinsicDecision {
    Results(Vec<ExprId>),
    Unsupported,
}

/// Target-neutral opaque-intrinsic semantics selected by the context.
///
/// The memory state is shared with ordinary loads/stores on the same symbolic
/// path. Both it and `State` are staged transactionally around the callback.
pub trait IntrinsicPolicy<M: MemoryPolicy> {
    type State: Clone;

    fn initial_state(&self) -> Self::State;

    fn invoke(
        &self,
        memory: &M,
        arena: &mut ExprArena,
        memory_state: &mut M::State,
        state: &mut Self::State,
        call: IntrinsicCall<'_>,
    ) -> Result<IntrinsicDecision, PolicyError>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UnsupportedIntrinsicPolicy;

impl<M: MemoryPolicy> IntrinsicPolicy<M> for UnsupportedIntrinsicPolicy {
    type State = ();

    fn initial_state(&self) -> Self::State {}

    fn invoke(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _call: IntrinsicCall<'_>,
    ) -> Result<IntrinsicDecision, PolicyError> {
        Ok(IntrinsicDecision::Unsupported)
    }
}

/// One resolved, target-neutral external call presented to a summary policy.
pub struct SummaryCall<'a> {
    pub target: &'a SymbolicTarget,
    pub inputs: &'a BTreeMap<ParentReg, ExprId>,
    pub summary: &'a CallSummary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CallDecision {
    /// The call returned with exactly one value for every declared output.
    Return {
        outputs: BTreeMap<ParentReg, ExprId>,
    },
    Unsupported,
}

/// Target-neutral call-summary semantics selected by the context.
///
/// This hook only interprets a summary already supplied by `archsem-ir`; it
/// does not discover callees, choose an ABI, or explore interprocedurally.
pub trait CallPolicy<M: MemoryPolicy> {
    type State: Clone;

    fn initial_state(&self) -> Self::State;

    fn call(
        &self,
        memory: &M,
        arena: &mut ExprArena,
        memory_state: &mut M::State,
        state: &mut Self::State,
        call: SummaryCall<'_>,
    ) -> Result<CallDecision, PolicyError>;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UnsupportedCallPolicy;

impl<M: MemoryPolicy> CallPolicy<M> for UnsupportedCallPolicy {
    type State = ();

    fn initial_state(&self) -> Self::State {}

    fn call(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _call: SummaryCall<'_>,
    ) -> Result<CallDecision, PolicyError> {
        Ok(CallDecision::Unsupported)
    }
}

/// Metadata which starts one instruction fragment's architectural transaction.
///
/// `continues_region` is true only when this fragment extends the immediately
/// preceding fragment's non-empty transaction region. Baseline restartable,
/// exact, fragment-local transactions need no policy approval; every richer
/// shape is presented to [`EffectPolicy::begin_transaction`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransactionEffect {
    pub block: BlockId,
    pub fragment: usize,
    pub model: TransactionModel,
    pub progress: ProgressModel,
    pub region: Option<TransactionRegionId>,
    pub continues_region: bool,
}

/// One typed fence request presented without degrading it to an opaque name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceEffect {
    pub request: FenceRequest,
}

/// One instantiated atomic read-modify-write operation.
pub struct AtomicRmwEffect<'a> {
    pub op: AtomicOp,
    pub address: ExprId,
    pub value: ExprId,
    pub event: &'a MemoryEventContract<ExprId>,
}

/// One instantiated atomic compare-exchange operation.
pub struct AtomicCmpxchgEffect<'a> {
    pub address: ExprId,
    pub expected: ExprId,
    pub desired: ExprId,
    pub event: &'a MemoryEventContract<ExprId>,
}

/// One instantiated load-linked operation.
pub struct LoadExclusiveEffect<'a> {
    pub address: ExprId,
    pub event: &'a MemoryEventContract<ExprId>,
}

/// One instantiated store-conditional operation.
pub struct StoreExclusiveEffect<'a> {
    pub address: ExprId,
    pub value: ExprId,
    pub event: &'a MemoryEventContract<ExprId>,
}

/// One explicit architectural fault/trap effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultEffect {
    pub kind: FaultKind,
    pub conditional: bool,
    /// Full terminal trap metadata, including an encoded or implicit payload.
    /// This is `None` for in-fragment `Fault` and `TrapIf` nodes.
    pub trap: Option<ControlTrap>,
}

/// One selected exceptional route and its exact architectural visibility
/// relation. The executor has already selected the route at the minimum
/// matching priority and staged memory/non-memory policy state from the
/// restartable checkpoint or progressive current state as appropriate.
pub struct ExceptionalTransition<'a> {
    pub edge: ExceptionalEdge,
    pub memory: &'a ExceptionalMemoryState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EffectDecision {
    Applied,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EffectValueDecision {
    Value(ExprId),
    Fault { kind: Option<FaultKind> },
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EffectPairDecision {
    Values { first: ExprId, second: ExprId },
    Fault { kind: Option<FaultKind> },
    Unsupported,
}

/// Caller-selected semantics for ordered effects richer than ordinary memory.
///
/// `State` is path-local and cloneable. Every callback runs against staged
/// clones of both this state and the selected [`MemoryPolicy`] state. The
/// executor commits those clones only after an `Applied`/value decision and all
/// output widths validate; `Unsupported`, errors, and malformed results leave
/// the path's policy state untouched.
pub trait EffectPolicy<M: MemoryPolicy> {
    type State: Clone;

    fn initial_state(&self) -> Self::State;

    fn begin_transaction(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _effect: TransactionEffect,
    ) -> Result<EffectDecision, PolicyError> {
        Ok(EffectDecision::Unsupported)
    }

    fn fence(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _effect: FenceEffect,
    ) -> Result<EffectDecision, PolicyError> {
        Ok(EffectDecision::Unsupported)
    }

    fn atomic_rmw(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _effect: AtomicRmwEffect<'_>,
    ) -> Result<EffectValueDecision, PolicyError> {
        Ok(EffectValueDecision::Unsupported)
    }

    fn atomic_cmpxchg(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _effect: AtomicCmpxchgEffect<'_>,
    ) -> Result<EffectPairDecision, PolicyError> {
        Ok(EffectPairDecision::Unsupported)
    }

    fn load_exclusive(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _effect: LoadExclusiveEffect<'_>,
    ) -> Result<EffectValueDecision, PolicyError> {
        Ok(EffectValueDecision::Unsupported)
    }

    fn store_exclusive(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _effect: StoreExclusiveEffect<'_>,
    ) -> Result<EffectValueDecision, PolicyError> {
        Ok(EffectValueDecision::Unsupported)
    }

    fn checkpoint(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
    ) -> Result<EffectDecision, PolicyError> {
        Ok(EffectDecision::Unsupported)
    }

    fn fault(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _effect: FaultEffect,
    ) -> Result<EffectDecision, PolicyError> {
        Ok(EffectDecision::Unsupported)
    }

    fn exceptional_transition(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _transition: ExceptionalTransition<'_>,
    ) -> Result<EffectDecision, PolicyError> {
        Ok(EffectDecision::Unsupported)
    }

    /// Apply a checkpoint-based exceptional transition whose eligible memory
    /// units may have arbitrary values. Implementations resolve the candidate
    /// accesses and preserve units that would raise an exception or debug event.
    /// The fault carries the address and request of the reported store
    /// element, which identify the base and extent of the whole instruction.
    fn unknown_memory_exceptional_transition(
        &self,
        _memory: &M,
        _arena: &mut ExprArena,
        _memory_state: &mut M::State,
        _state: &mut Self::State,
        _transition: ExceptionalTransition<'_>,
        _fault: &crate::symex::SymbolicMemoryEvent<ExprId>,
    ) -> Result<EffectDecision, PolicyError> {
        Ok(EffectDecision::Unsupported)
    }
}

/// Conservative advanced-effect policy used by [`ExecutionContext::default`].
#[derive(Clone, Copy, Debug, Default)]
pub struct UnsupportedEffectPolicy;

impl<M: MemoryPolicy> EffectPolicy<M> for UnsupportedEffectPolicy {
    type State = ();

    fn initial_state(&self) -> Self::State {}
}

/// Execution-owned policy bundle and hard path budgets.
pub struct ExecutionContext<
    M = UnsupportedMemoryPolicy,
    I = UnsupportedIntrinsicPolicy,
    C = UnsupportedCallPolicy,
    E = UnsupportedEffectPolicy,
> {
    pub config: crate::symex::ExecutionConfig,
    pub memory: M,
    pub intrinsics: I,
    pub calls: C,
    pub effects: E,
}

impl Default
    for ExecutionContext<
        UnsupportedMemoryPolicy,
        UnsupportedIntrinsicPolicy,
        UnsupportedCallPolicy,
        UnsupportedEffectPolicy,
    >
{
    fn default() -> Self {
        Self {
            config: crate::symex::ExecutionConfig::default(),
            memory: UnsupportedMemoryPolicy,
            intrinsics: UnsupportedIntrinsicPolicy,
            calls: UnsupportedCallPolicy,
            effects: UnsupportedEffectPolicy,
        }
    }
}

impl<M, I, C, E> ExecutionContext<M, I, C, E> {
    pub const fn new(
        config: crate::symex::ExecutionConfig,
        memory: M,
        intrinsics: I,
        calls: C,
        effects: E,
    ) -> Self {
        Self {
            config,
            memory,
            intrinsics,
            calls,
            effects,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ByteAddress {
    space: AddrSpace,
    bits: u16,
    value: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ByteCell {
    Concrete(u8),
    Expression(ExprId),
}

/// Cloneable per-path state of [`ExactByteMemory`].
#[derive(Clone, Debug, Default)]
pub struct ExactByteMemoryState {
    bytes: HashMap<ByteAddress, ByteCell>,
}

/// Setup error for the deliberately small concrete-address memory model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExactByteMemoryError {
    InvalidAddressWidth { bits: u16 },
    AddressOutsideWidth { address: u64, bits: u16 },
}

impl fmt::Display for ExactByteMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAddressWidth { bits } => {
                write!(
                    f,
                    "exact byte memory supports 1..=64 address bits, got {bits}"
                )
            }
            Self::AddressOutsideWidth { address, bits } => write!(
                f,
                "address {address:#x} has bits outside its declared {bits}-bit width"
            ),
        }
    }
}

impl std::error::Error for ExactByteMemoryError {}

/// Exact, concrete-address, byte-granular memory for semantic tests.
///
/// This is intentionally not an alias engine. It accepts only constant
/// addresses up to 64 bits, eight-bit addressable units, all-byte transfers,
/// known endian, ordinary non-atomic/non-volatile storage, and accesses known
/// not to fault. Any unknown byte or unsupported request returns `Unsupported`.
/// Symbolic stored bytes remain symbolic when loaded again on the same path.
#[derive(Clone, Debug, Default)]
pub struct ExactByteMemory {
    initial: HashMap<ByteAddress, ByteCell>,
}

impl ExactByteMemory {
    pub fn new() -> Self {
        Self::default()
    }

    /// Seed consecutive addressable bytes. Address arithmetic wraps at the
    /// explicitly supplied guest address width.
    pub fn insert_bytes(
        &mut self,
        space: AddrSpace,
        address_bits: u16,
        address: u64,
        bytes: &[u8],
    ) -> Result<(), ExactByteMemoryError> {
        let base = checked_address(space, address_bits, address)?;
        for (offset, &byte) in bytes.iter().enumerate() {
            self.initial
                .insert(offset_address(base, offset), ByteCell::Concrete(byte));
        }
        Ok(())
    }
}

impl MemoryPolicy for ExactByteMemory {
    type State = ExactByteMemoryState;

    fn initial_state(&self) -> Self::State {
        ExactByteMemoryState {
            bytes: self.initial.clone(),
        }
    }

    fn load(
        &self,
        arena: &mut ExprArena,
        state: &mut Self::State,
        access: MemoryLoad<'_>,
    ) -> Result<MemoryLoadDecision, PolicyError> {
        let Some(active) = access_is_active(arena, access.condition, access.request)? else {
            return Ok(MemoryLoadDecision::Unsupported);
        };
        if !active {
            return false_load_value(arena, access.request);
        }
        if !supported_storage_request(access.request) {
            return Ok(MemoryLoadDecision::Unsupported);
        }
        let Some(address) = concrete_address(arena, access.address, access.request)? else {
            return Ok(MemoryLoadDecision::Unsupported);
        };
        if !required_alignment_holds(address.value, access.request) {
            return Ok(MemoryLoadDecision::Unsupported);
        }
        let byte_count = usize::from(access.request.data_width_bits / 8);
        let mut cells = Vec::with_capacity(byte_count);
        for offset in 0..byte_count {
            let Some(cell) = state.bytes.get(&offset_address(address, offset)).copied() else {
                return Ok(MemoryLoadDecision::Unsupported);
            };
            cells.push(cell);
        }
        let value = assemble_bytes(arena, &cells, access.request.endian)?;
        Ok(MemoryLoadDecision::Value(value))
    }

    fn store(
        &self,
        arena: &mut ExprArena,
        state: &mut Self::State,
        access: MemoryStore<'_>,
    ) -> Result<MemoryStoreDecision, PolicyError> {
        let Some(active) = access_is_active(arena, access.condition, access.request)? else {
            return Ok(MemoryStoreDecision::Unsupported);
        };
        if !active {
            return Ok(match &access.request.guard {
                GuardPolicy::Conditional {
                    evaluation,
                    false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                    ..
                } if !matches!(
                    evaluation.address,
                    architectura_core::EvaluationStrictness::Unknown
                ) && !matches!(
                    evaluation.data,
                    architectura_core::EvaluationStrictness::Unknown
                ) =>
                {
                    MemoryStoreDecision::Applied
                }
                _ => MemoryStoreDecision::Unsupported,
            });
        }
        if !supported_storage_request(access.request) {
            return Ok(MemoryStoreDecision::Unsupported);
        }
        let Some(address) = concrete_address(arena, access.address, access.request)? else {
            return Ok(MemoryStoreDecision::Unsupported);
        };
        let Some(value) = access.value else {
            return Ok(MemoryStoreDecision::Unsupported);
        };
        if !required_alignment_holds(address.value, access.request) {
            return Ok(MemoryStoreDecision::Unsupported);
        }
        let cells = disassemble_bytes(
            arena,
            value,
            access.request.data_width_bits,
            access.request.endian,
        )?;
        for (offset, cell) in cells.into_iter().enumerate() {
            state.bytes.insert(offset_address(address, offset), cell);
        }
        Ok(MemoryStoreDecision::Applied)
    }

    fn probe_write(
        &self,
        arena: &mut ExprArena,
        _state: &Self::State,
        access: MemoryWriteProbe<'_>,
    ) -> Result<MemoryWriteProbeDecision, PolicyError> {
        let Some(active) = access_is_active(arena, access.condition, access.request)? else {
            return Ok(MemoryWriteProbeDecision::Unsupported);
        };
        if !active {
            return Ok(match &access.request.guard {
                GuardPolicy::Conditional {
                    evaluation,
                    false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                    ..
                } if !matches!(
                    evaluation.address,
                    architectura_core::EvaluationStrictness::Unknown
                ) =>
                {
                    MemoryWriteProbeDecision::Permitted
                }
                _ => MemoryWriteProbeDecision::Unsupported,
            });
        }
        // Every admitted storage request is known not to fault, and this
        // model stores to any concrete address: the probed store is permitted.
        if !supported_storage_request(access.request) {
            return Ok(MemoryWriteProbeDecision::Unsupported);
        }
        let Some(address) = concrete_address(arena, access.address, access.request)? else {
            return Ok(MemoryWriteProbeDecision::Unsupported);
        };
        if !required_alignment_holds(address.value, access.request) {
            return Ok(MemoryWriteProbeDecision::Unsupported);
        }
        Ok(MemoryWriteProbeDecision::Permitted)
    }
}

fn checked_address(
    space: AddrSpace,
    bits: u16,
    value: u64,
) -> Result<ByteAddress, ExactByteMemoryError> {
    if !(1..=64).contains(&bits) {
        return Err(ExactByteMemoryError::InvalidAddressWidth { bits });
    }
    if bits < 64 && value >> bits != 0 {
        return Err(ExactByteMemoryError::AddressOutsideWidth {
            address: value,
            bits,
        });
    }
    Ok(ByteAddress { space, bits, value })
}

fn offset_address(base: ByteAddress, offset: usize) -> ByteAddress {
    let mask = if base.bits == 64 {
        u64::MAX
    } else {
        (1_u64 << base.bits) - 1
    };
    ByteAddress {
        value: base.value.wrapping_add(offset as u64) & mask,
        ..base
    }
}

fn access_is_active(
    arena: &ExprArena,
    condition: Option<ExprId>,
    request: &MemoryAccessRequest,
) -> Result<Option<bool>, PolicyError> {
    match (&request.guard, condition) {
        (GuardPolicy::Unconditional, None) => Ok(Some(true)),
        (GuardPolicy::Conditional { .. }, Some(condition)) => {
            Ok(arena.constant_u64(condition)?.map(|value| value & 1 != 0))
        }
        _ => Ok(None),
    }
}

fn supported_storage_request(request: &MemoryAccessRequest) -> bool {
    matches!(request.addressable_unit, AddressableUnitWidth::Bits(8))
        && request.data_width_bits.is_multiple_of(8)
        && matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big)
        && matches!(request.transfer_mask, TransferMask::All)
        && matches!(
            request.class,
            MemoryAccessClass::NormalData
                | MemoryAccessClass::InstructionFetch
                | MemoryAccessClass::Stack
        )
        && matches!(request.volatility, MemoryVolatility::NonVolatile)
        && matches!(request.may_fault, architectura_core::MayFaultPolicy::Never)
        && matches!(request.ordering, MemoryOrdering::Unordered)
        && matches!(request.atomicity, Atomicity::NonAtomic)
        && matches!(request.reservation, ReservationAction::None)
}

fn concrete_address(
    arena: &ExprArena,
    address: Option<ExprId>,
    request: &MemoryAccessRequest,
) -> Result<Option<ByteAddress>, PolicyError> {
    if request.address_width_bits > 64 {
        return Ok(None);
    }
    let Some(address) = address else {
        return Ok(None);
    };
    if arena.bits(address)? != request.address_width_bits {
        return Ok(None);
    }
    let Some(value) = arena.constant_u64(address)? else {
        return Ok(None);
    };
    Ok(Some(
        checked_address(request.address_space, request.address_width_bits, value)
            .map_err(|error| PolicyError::rejected(PolicyDomain::Memory, error.to_string()))?,
    ))
}

fn required_alignment_holds(address: u64, request: &MemoryAccessRequest) -> bool {
    use architectura_core::{AlignmentUnit, MemoryAlignment};

    let MemoryAlignment::Required { boundary, unit } = request.alignment else {
        return true;
    };
    let boundary = u64::from(boundary);
    let byte_boundary = match unit {
        AlignmentUnit::Bit => {
            if boundary % 8 != 0 {
                return false;
            }
            boundary / 8
        }
        AlignmentUnit::Byte | AlignmentUnit::AddressableUnit => boundary,
        _ => return false,
    };
    byte_boundary != 0 && address.is_multiple_of(byte_boundary)
}

fn false_load_value(
    arena: &mut ExprArena,
    request: &MemoryAccessRequest,
) -> Result<MemoryLoadDecision, PolicyError> {
    let GuardPolicy::Conditional {
        evaluation,
        false_effect: FalseGuardEffect::SuppressAccessAndFaults,
        false_load,
        ..
    } = &request.guard
    else {
        return Ok(MemoryLoadDecision::Unsupported);
    };
    if matches!(
        evaluation.address,
        architectura_core::EvaluationStrictness::Unknown
    ) {
        return Ok(MemoryLoadDecision::Unsupported);
    }
    let value = match false_load {
        FalseLoadValue::Zero => arena.zero(request.data_width_bits)?,
        FalseLoadValue::AllOnes => {
            let limbs = vec![u64::MAX; usize::from(request.data_width_bits.div_ceil(64))];
            arena.constant(&limbs, request.data_width_bits)?
        }
        FalseLoadValue::Constant(pattern) if pattern.bits() == request.data_width_bits => {
            arena.constant(pattern.limbs(), pattern.bits())?
        }
        _ => return Ok(MemoryLoadDecision::Unsupported),
    };
    Ok(MemoryLoadDecision::Value(value))
}

fn assemble_bytes(
    arena: &mut ExprArena,
    cells: &[ByteCell],
    endian: MemoryEndian,
) -> Result<ExprId, PolicyError> {
    let bits = u16::try_from(cells.len() * 8)
        .map_err(|_| PolicyError::rejected(PolicyDomain::Memory, "load width overflow"))?;
    if cells
        .iter()
        .all(|cell| matches!(cell, ByteCell::Concrete(_)))
    {
        let mut limbs = vec![0_u64; usize::from(bits.div_ceil(64))];
        for (offset, cell) in cells.iter().copied().enumerate() {
            let ByteCell::Concrete(byte) = cell else {
                unreachable!("the preceding all check established concrete bytes");
            };
            let lane = match endian {
                MemoryEndian::Little => offset,
                MemoryEndian::Big => cells.len() - 1 - offset,
                _ => {
                    return Err(PolicyError::rejected(
                        PolicyDomain::Memory,
                        "unknown memory endian",
                    ));
                }
            };
            limbs[lane / 8] |= u64::from(byte) << ((lane % 8) * 8);
        }
        return arena.constant(&limbs, bits).map_err(PolicyError::from);
    }
    let mut result = arena.zero(bits)?;
    for (offset, cell) in cells.iter().copied().enumerate() {
        let byte = match cell {
            ByteCell::Concrete(value) => arena.imm(u64::from(value), 8)?,
            ByteCell::Expression(value) => value,
        };
        let byte = if bits == 8 {
            byte
        } else {
            arena.zext(byte, bits)?
        };
        let lane = match endian {
            MemoryEndian::Little => offset,
            MemoryEndian::Big => cells.len() - 1 - offset,
            _ => {
                return Err(PolicyError::rejected(
                    PolicyDomain::Memory,
                    "unknown memory endian",
                ));
            }
        };
        let shifted = if lane == 0 {
            byte
        } else {
            let count = arena.imm((lane * 8) as u64, bits)?;
            arena.binop(BinOp::Shl, byte, count, bits)?
        };
        result = arena.binop(BinOp::Or, result, shifted, bits)?;
    }
    Ok(result)
}

fn disassemble_bytes(
    arena: &mut ExprArena,
    value: ExprId,
    bits: u16,
    endian: MemoryEndian,
) -> Result<Vec<ByteCell>, PolicyError> {
    if arena.bits(value)? != bits {
        return Err(PolicyError::ResultWidth {
            domain: PolicyDomain::Memory,
            index: 0,
            expected: bits,
            actual: arena.bits(value)?,
        });
    }
    let count = usize::from(bits / 8);
    if let Some(limbs) = arena.constant_limbs(value)?.map(ToOwned::to_owned) {
        let mut cells = Vec::with_capacity(count);
        for offset in 0..count {
            let lane = match endian {
                MemoryEndian::Little => offset,
                MemoryEndian::Big => count - 1 - offset,
                _ => {
                    return Err(PolicyError::rejected(
                        PolicyDomain::Memory,
                        "unknown memory endian",
                    ));
                }
            };
            let byte = ((limbs[lane / 8] >> ((lane % 8) * 8)) & 0xff) as u8;
            cells.push(ByteCell::Concrete(byte));
        }
        return Ok(cells);
    }
    let mut cells = Vec::with_capacity(count);
    for offset in 0..count {
        let lane = match endian {
            MemoryEndian::Little => offset,
            MemoryEndian::Big => count - 1 - offset,
            _ => {
                return Err(PolicyError::rejected(
                    PolicyDomain::Memory,
                    "unknown memory endian",
                ));
            }
        };
        let shifted = if lane == 0 {
            value
        } else {
            let shift = arena.imm((lane * 8) as u64, bits)?;
            arena.binop(BinOp::LShr, value, shift, bits)?
        };
        let byte = if bits == 8 {
            shifted
        } else {
            arena.trunc(shifted, 8)?
        };
        cells.push(ByteCell::Expression(byte));
    }
    Ok(cells)
}

/// Reject call summaries whose memory contract is not side-effect free.
/// Useful to small register-only policy implementations.
pub const fn call_has_no_memory_effect(summary: &CallSummary) -> bool {
    matches!(summary.memory, CallMemoryEffect::None)
}

#[cfg(test)]
mod guest_atomicity_tests {
    use super::*;

    #[test]
    fn exact_byte_memory_rejects_guest_atomicity_without_changing_memory() {
        let mut memory = ExactByteMemory::new();
        memory
            .insert_bytes(AddrSpace::Data, 64, 0x4000, &[0x81])
            .unwrap();
        let mut state = memory.initial_state();
        let mut arena = ExprArena::new(128);
        let address = arena.imm(0x4000, 64).unwrap();
        let value = arena.imm(0xab, 8).unwrap();
        let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
        request.volatility = MemoryVolatility::NonVolatile;
        request.may_fault = architectura_core::MayFaultPolicy::Never;
        request.atomicity = Atomicity::GuestDefined {
            policy: architectura_core::GuestAtomicityPolicy::new(
                architectura_core::Architecture::ARM64,
                19,
            ),
            group: None,
        };
        assert_eq!(
            memory
                .load(
                    &mut arena,
                    &mut state,
                    MemoryLoad {
                        address: Some(address),
                        condition: None,
                        request: &request
                    }
                )
                .unwrap(),
            MemoryLoadDecision::Unsupported
        );
        assert_eq!(
            memory
                .store(
                    &mut arena,
                    &mut state,
                    MemoryStore {
                        address: Some(address),
                        value: Some(value),
                        condition: None,
                        request: &request
                    }
                )
                .unwrap(),
            MemoryStoreDecision::Unsupported
        );
        request.atomicity = Atomicity::NonAtomic;
        let MemoryLoadDecision::Value(loaded) = memory
            .load(
                &mut arena,
                &mut state,
                MemoryLoad {
                    address: Some(address),
                    condition: None,
                    request: &request,
                },
            )
            .unwrap()
        else {
            panic!("ordinary read must still work");
        };
        assert_eq!(arena.constant_u64(loaded).unwrap(), Some(0x81));
    }
}
