use std::{collections::BTreeMap, num::NonZeroUsize};

#[cfg(feature = "arm64-guest")]
use architectura_core::ReservationId;
use architectura_core::{
    AddrSpace, AddressableUnitWidth, AtomicOp, Atomicity, BinOp, ChoiceContext, ChoiceDomainRef,
    ChoiceSpec, FenceRequest, FpCmp, FpOp, FpUnOp, GuardPolicy, MemoryAccessRequest, MemoryEndian,
    MemoryEventDescriptor, OpaqueExecutionId, OpaqueIntrinsic, RegisterDesc, RegisterId,
    RegisterWritePolicy, ReservationAction, RoundMode, TransferMask,
};

use crate::reference::{
    evaluate_binop, BitVector, EnvironmentError, EvaluationError, MemoryAccessKind,
    MemoryObservations,
};

/// One canonical structured opaque invocation. All declared outputs are
/// returned together from one call, so multi-output operations cannot be
/// accidentally re-executed once per result.
#[derive(Clone, Copy, Debug)]
pub struct OpaqueInvocation<'a> {
    pub execution: OpaqueExecutionId,
    pub descriptor: &'a OpaqueIntrinsic,
    pub arguments: &'a [BitVector],
}
/// One guest invocation with exact committed mutations and an optional
/// architectural exit. `None` effects retains a legacy opaque state boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpaqueResult {
    pub outputs: Vec<BitVector>,
    pub effects: Option<crate::reference::StateDelta>,
    pub fault: Option<EnvironmentError>,
}

/// One concrete access inside a guest service. The virtual address excludes
/// the pointer tag where applicable. A physical PageTable fetch records the
/// descriptor address there instead. Translated RCW uses it for the
/// admitted backing address and preserves the original VA separately.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpaqueMemoryAccess {
    pub kind: MemoryAccessKind,
    pub logical_address: BitVector,
    pub virtual_address: BitVector,
    pub request: MemoryAccessRequest,
    /// Byte offset in the instruction's selected traversal direction.
    pub transfer_offset: u64,
    /// The transferred value, or the fault observed when attempting the access.
    pub outcome: Result<BitVector, EnvironmentError>,
}

/// One issued guarded compare/exchange, including the read value and any
/// committed write even when the instruction ultimately faults.
#[cfg(feature = "arm64-semantics")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpaqueGcsCompareExchange {
    pub logical_address: u64,
    pub location: crate::arm64::gcs::AtomicStackLocation,
    pub endian: MemoryEndian,
    pub expected: u64,
    pub desired: u64,
    pub observed: Option<u64>,
    pub written: Option<u64>,
}

#[cfg(feature = "arm64-semantics")]
impl OpaqueGcsCompareExchange {
    pub fn request(self) -> MemoryAccessRequest {
        self.location.request(self.endian)
    }

    pub const fn descriptor(self) -> MemoryEventDescriptor {
        use architectura_core::{
            CompareExchangeFailureOrdering, FalseStatusValue, MemoryEventBindings, MemoryEventKind,
        };
        MemoryEventDescriptor::new(MemoryEventKind::CompareExchange)
            .with_bindings(MemoryEventBindings::ABSENT)
            .with_false_status(FalseStatusValue::NotApplicable)
            .with_compare_exchange_failure_ordering(CompareExchangeFailureOrdering::SameAsEvent)
    }

    pub(crate) fn valid_write(self, faulted: bool) -> bool {
        match self.observed {
            None => faulted && self.written.is_none(),
            Some(observed) if observed == self.expected => {
                self.written == Some(self.desired) || (faulted && self.written.is_none())
            }
            Some(observed) => self.written.is_none() || self.written == Some(observed),
        }
    }
}

/// Intrinsic ordering authored by one dynamic service invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpaqueMemoryOrder {
    None,
    Aarch64MopsCopy,
    /// An executed A64 GCSB effect with no associated memory access.
    Aarch64GcsBarrier,
    /// The GCSSS2 load and reseal attempts. A successful store's physical
    /// address pairs it with the mutation, while the trace preserves its VA.
    Aarch64GcsStackSwitch {
        backing_write_address: Option<u64>,
        synchronized: bool,
    },
    /// One GCSSS1 transaction. Its read and optional write are never listed
    /// as separate memory accesses in the same trace.
    #[cfg(feature = "arm64-semantics")]
    Aarch64GcsCompareExchange(Option<OpaqueGcsCompareExchange>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpaqueMemoryTrace {
    pub order: OpaqueMemoryOrder,
    pub accesses: Vec<OpaqueMemoryAccess>,
}

impl OpaqueMemoryTrace {
    pub(crate) fn effect_count(&self) -> usize {
        #[cfg(feature = "arm64-semantics")]
        if matches!(
            self.order,
            OpaqueMemoryOrder::Aarch64GcsCompareExchange(Some(_))
        ) {
            return self.accesses.len().saturating_add(1);
        }
        self.accesses.len()
    }

    pub(crate) fn retained_value_count(&self) -> usize {
        let ordinary = self.accesses.len().saturating_mul(3);
        #[cfg(feature = "arm64-semantics")]
        if let OpaqueMemoryOrder::Aarch64GcsCompareExchange(Some(event)) = self.order {
            // Logical, virtual and backing addresses, expected and desired,
            // and whichever of the observed and written values are present.
            return ordinary.saturating_add(
                5 + usize::from(event.observed.is_some()) + usize::from(event.written.is_some()),
            );
        }
        ordinary
    }

    /// Position of the GCSB marker after the recorded attempts and, for
    /// GCSSS2, after the GCSPR write and before the destination write.
    pub fn gcs_barrier_position(&self) -> Option<usize> {
        matches!(
            self.order,
            OpaqueMemoryOrder::Aarch64GcsBarrier
                | OpaqueMemoryOrder::Aarch64GcsStackSwitch {
                    synchronized: true,
                    ..
                }
        )
        .then_some(self.accesses.len())
    }

    /// The C25582 same-VA MOPS edge. Indices identify accesses in this
    /// invocation. A copy's data provenance instead follows transfer offsets.
    pub fn intrinsic_order(&self, before: usize, after: usize) -> bool {
        let (Some(read), Some(write)) = (self.accesses.get(before), self.accesses.get(after))
        else {
            return false;
        };
        self.order == OpaqueMemoryOrder::Aarch64MopsCopy
            && read.kind == MemoryAccessKind::Load
            && write.kind == MemoryAccessKind::Store
            && read.outcome.is_ok()
            && write.outcome.is_ok()
            && read.request.address_space == write.request.address_space
            && read.virtual_address == write.virtual_address
    }
}

/// A guest service can report its dynamic memory accesses independently of its
/// mutations, including a zero-access trace when admission suppressed an access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservedOpaqueResult {
    pub result: OpaqueResult,
    pub memory_trace: Option<OpaqueMemoryTrace>,
}

impl From<OpaqueResult> for ObservedOpaqueResult {
    fn from(result: OpaqueResult) -> Self {
        Self {
            result,
            memory_trace: None,
        }
    }
}

/// Owned request for environment-supplied, target-independent floating-point
/// evaluation. The reference crate treats FP as an explicit environment
/// boundary instead of duplicating a host-dependent approximation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FloatingPointRequest {
    Binary {
        op: FpOp,
        left: BitVector,
        right: BitVector,
        bits: u16,
        round: RoundMode,
    },
    FusedMultiplyAdd {
        left: BitVector,
        right: BitVector,
        addend: BitVector,
        bits: u16,
        round: RoundMode,
    },
    Unary {
        op: FpUnOp,
        value: BitVector,
        bits: u16,
        round: RoundMode,
    },
    Compare {
        predicate: FpCmp,
        left: BitVector,
        right: BitVector,
        bits: u16,
    },
    Convert {
        value: BitVector,
        from_bits: u16,
        to_bits: u16,
        round: RoundMode,
    },
    ToInteger {
        value: BitVector,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    },
    FromInteger {
        value: BitVector,
        to_bits: u16,
        signed: bool,
        round: RoundMode,
    },
}

impl FloatingPointRequest {
    /// The rounding mode this request carries, if it has one.
    ///
    /// Used to tell an "unresolved dynamic rounding" refusal apart from every
    /// other reason an FP evaluation can fail, so only the former is reported
    /// with the control register the program named.
    pub const fn rounding(&self) -> Option<RoundMode> {
        match self {
            Self::Binary { round, .. }
            | Self::FusedMultiplyAdd { round, .. }
            | Self::Unary { round, .. }
            | Self::Convert { round, .. }
            | Self::ToInteger { round, .. }
            | Self::FromInteger { round, .. } => Some(*round),
            _ => None,
        }
    }

    pub const fn output_bits(&self) -> u16 {
        match self {
            Self::Binary { bits, .. }
            | Self::FusedMultiplyAdd { bits, .. }
            | Self::Unary { bits, .. }
            | Self::Compare { bits, .. } => {
                if matches!(self, Self::Compare { .. }) {
                    1
                } else {
                    *bits
                }
            }
            Self::Convert { to_bits, .. }
            | Self::ToInteger { to_bits, .. }
            | Self::FromInteger { to_bits, .. } => *to_bits,
        }
    }
}

pub trait RegisterEnvironment {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError>;

    /// Returns the previous exact cell value when the environment has one.
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError>;
}

/// Inputs to one indivisible memory transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicMemoryOperation<V> {
    ReadModifyWrite { op: AtomicOp, value: V },
    CompareExchange { expected: V, desired: V },
}

/// Effects of one atomic transaction. A failed compare can still write the
/// observed value when the architecture allows that outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomicMemoryEffect {
    pub observed: BitVector,
    pub written: Option<BitVector>,
}

/// Result of a completed store-exclusive attempt. An attempted store tests
/// and clears its monitor even when the reservation fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExclusiveStoreEffect {
    Failed,
    Stored { previous: Option<BitVector> },
}

pub trait MemoryEnvironment {
    /// Does this environment model the requested instruction-stream barrier?
    fn supports_instruction_fence(&self, _request: &FenceRequest) -> bool {
        false
    }

    /// Commit an admitted instruction-stream barrier. An error leaves the
    /// environment unchanged. This hook conveys no data-memory ordering.
    fn instruction_fence(&mut self, _request: &FenceRequest) -> Result<(), EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "instruction fence",
            "missing instruction-stream policy",
        ))
    }
    /// Resolve the byte order of the admitted guest access. The default uses
    /// the request's declared order.
    fn memory_endian(&self, request: &MemoryAccessRequest) -> MemoryEndian {
        request.endian
    }

    fn supports_unprivileged_atomics(&self) -> bool {
        false
    }

    fn supports_unprivileged_exclusives(&self) -> bool {
        false
    }

    /// Read-only bound on auxiliary observations from one reached memory hook.
    /// With no bound the legacy hook is used without observation storage.
    fn memory_observation_bound(&self, _request: &MemoryAccessRequest) -> Option<usize> {
        None
    }

    /// Loads can report auxiliary reads that have no corresponding store hook.
    fn load_memory_observation_bound(&self, request: &MemoryAccessRequest) -> Option<usize> {
        self.memory_observation_bound(request)
    }

    fn load_memory_observed(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        _observations: &mut MemoryObservations,
    ) -> Result<BitVector, EnvironmentError> {
        self.load_memory(address, request)
    }

    fn store_memory_observed(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
        _observations: &mut MemoryObservations,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.store_memory(address, value, request)
    }

    fn store_memory_progress_observed(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
        _observations: &mut MemoryObservations,
    ) -> Result<crate::reference::MemoryStoreProgress, EnvironmentError> {
        self.store_memory_progress(address, value, request)
    }

    /// Read and establish a reservation atomically. An error leaves the
    /// memory image and monitor unchanged.
    fn load_unprivileged_exclusive(
        &mut self,
        _address: &BitVector,
        _request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "load-exclusive",
            "missing typed reservation monitor",
        ))
    }

    /// Test and clear a reservation and commit its conditional write. An
    /// error leaves the memory image and monitor unchanged.
    fn store_unprivileged_exclusive(
        &mut self,
        _address: &BitVector,
        _value: &BitVector,
        _request: &MemoryAccessRequest,
    ) -> Result<ExclusiveStoreEffect, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "store-exclusive",
            "missing typed reservation monitor",
        ))
    }

    /// Execute an unprivileged RMW or compare exchange as one transaction.
    /// On error the byte image is unchanged. The request keeps the original
    /// privilege, ordering and atomicity. The descriptor supplies the
    /// failed-comparison ordering independently of the successful write.
    fn unprivileged_atomic_memory(
        &mut self,
        _address: &BitVector,
        _request: &MemoryAccessRequest,
        _descriptor: MemoryEventDescriptor,
        _operation: AtomicMemoryOperation<&BitVector>,
    ) -> Result<AtomicMemoryEffect, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "unprivileged atomic memory",
            "this environment has no indivisible transaction adapter",
        ))
    }

    /// Read-only planning for stores with architecturally permitted partial
    /// completion, including an AArch64 structured-store element that might
    /// split into several single-copy atomic units. `None` selects the legacy,
    /// all-or-error `store_memory` hook.
    /// `Some(n)` promises at most `n` independently visible write fragments.
    /// Planning must not mutate guest state or consume a memory-access ordinal.
    /// The plan is for this complete logical access, including its guest policy.
    fn memory_store_progress_bound(
        &self,
        _address: &BitVector,
        _value: &BitVector,
        _request: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        Ok(None)
    }

    /// Execute a previously planned store. An `Err` promises no effects. A
    /// store that faults after writing must instead return `Ok` with its exact
    /// completed fragments and an architectural store fault. Each fragment is
    /// one independently visible unit; indivisible spans must be one fragment.
    /// The adapter must validate its report before mutating the environment.
    fn store_memory_progress(
        &mut self,
        _address: &BitVector,
        _value: &BitVector,
        _request: &MemoryAccessRequest,
    ) -> Result<crate::reference::MemoryStoreProgress, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "store progress",
            "this environment has no partial-completion store hook",
        ))
    }

    /// Admit a guest atomicity policy before instruction mutation. Success
    /// promises that accesses preserve the policy's complete compound effects,
    /// guest state dependencies and fault behavior. Sequential atomics alone
    /// do not provide this capability.
    fn preflight_guest_atomicity(
        &self,
        _policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "guest atomicity policy",
            "this environment has no guest policy resolver",
        ))
    }
    /// Admit an exact local-monitor clear before any instruction mutation.
    /// The monitor belongs to this environment's execution context. A clear
    /// is neither a memory access nor an inter-observer ordering barrier.
    fn preflight_reservation_clear(
        &self,
        _reservation: architectura_core::ReservationId,
    ) -> Result<(), EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "reservation clear",
            "this environment models no local reservation monitor",
        ))
    }

    /// Clear the admitted monitor. Leave state unchanged on failure. The
    /// default refuses rather than treating a missing monitor model as open.
    fn clear_reservation(
        &mut self,
        _reservation: architectura_core::ReservationId,
    ) -> Result<(), EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "reservation clear",
            "this environment models no local reservation monitor",
        ))
    }

    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError>;

    /// Returns the previous transferred value when it can be represented
    /// without guessing an alias or address-space policy.
    /// Failure must leave memory unchanged. Adapters whose guest accesses can
    /// partially complete before a fault must use the progress hooks instead.
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError>;

    /// Check that a store of `request.data_width_bits` at `address` would be
    /// permitted, raising exactly the fault that store would raise, without
    /// transferring data or changing memory (a write-permission probe).
    ///
    /// Defaulted to a refusal: an environment that does not model write
    /// permission must not be mistaken for one that granted it.
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        let _ = (address, request);
        Err(EnvironmentError::unsupported(
            "memory write probe",
            "this environment does not model write permission without writing",
        ))
    }
}

pub trait ChoiceEnvironment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError>;
}

pub trait OpaqueEnvironment {
    /// Read-only bound for reported register/memory/monitor mutations. Hosts
    /// promise to validate their report before mutating any guest state.
    /// The bound applies to the whole invocation, including all segments of a
    /// suspended service. The embedding must preserve this admission across
    /// interleaving and reject excess effects before committing them.
    fn opaque_effect_bound(
        &self,
        _invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        Ok(None)
    }
    /// Bound on all reported attempts, including reads and failing accesses.
    /// An admitted trace must be included with the completion.
    fn opaque_memory_trace_bound(&self, _invocation: OpaqueInvocation<'_>) -> Option<usize> {
        None
    }
    fn invoke_opaque_observed(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<ObservedOpaqueResult, EnvironmentError> {
        self.invoke_opaque_with_effects(invocation).map(Into::into)
    }
    fn invoke_opaque_with_effects(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        match self.invoke_opaque(invocation) {
            Ok(outputs) => Ok(OpaqueResult {
                outputs,
                effects: None,
                fault: None,
            }),
            Err(fault @ EnvironmentError::ArchitecturalValueFault { .. }) => Ok(OpaqueResult {
                outputs: vec![],
                effects: None,
                fault: Some(fault),
            }),
            Err(error) => Err(error),
        }
    }
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError>;
}

pub trait FloatingPointEnvironment {
    /// Clear per-instruction numerical scratch; this must not mutate any
    /// architectural state. Called when a reference execution session starts.
    fn begin_fp_instruction(&mut self) {}
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError>;

    /// The value *and* the IEEE exceptions the operation raised, as
    /// [`architectura_core::FpExceptionFlags`] bits.
    ///
    /// Defaulted to a refusal rather than to "raised nothing", because an
    /// environment that does not model the status must not be mistaken for one
    /// that observed an empty status — that is the difference between "this
    /// oracle cannot answer" and "this operation is exact", and a program that
    /// folds the result into a sticky status register would record the second
    /// while meaning the first.
    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        let _ = request;
        Err(EnvironmentError::unsupported(
            "floating point",
            "this environment answers a value but not the IEEE exception status",
        ))
    }
}

/// Complete host boundary needed by concrete reference execution. Implementors
/// decide only external state; pure integer/vector semantics stay in this crate.
pub trait ReferenceEnvironment:
    RegisterEnvironment
    + MemoryEnvironment
    + ChoiceEnvironment
    + OpaqueEnvironment
    + FloatingPointEnvironment
{
}

impl<T> ReferenceEnvironment for T where
    T: RegisterEnvironment
        + MemoryEnvironment
        + ChoiceEnvironment
        + OpaqueEnvironment
        + FloatingPointEnvironment
{
}

/// Which concrete accesses contribute to an nth-access fault ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryAccessFilter {
    Any,
    Loads,
    Stores,
}

impl MemoryAccessFilter {
    const fn selects(self, access: MemoryAccessKind) -> bool {
        matches!(
            (self, access),
            (Self::Any, _)
                | (Self::Loads, MemoryAccessKind::Load)
                | (Self::Stores, MemoryAccessKind::Store)
        )
    }
}

/// One deterministic architectural fault selected at a concrete memory-access
/// boundary. `ordinal` is one-based among accesses admitted by `filter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NthMemoryFault {
    pub ordinal: NonZeroUsize,
    pub filter: MemoryAccessFilter,
    pub kind: architectura_core::FaultKind,
}

impl NthMemoryFault {
    pub const fn new(
        ordinal: NonZeroUsize,
        filter: MemoryAccessFilter,
        kind: architectura_core::FaultKind,
    ) -> Self {
        Self {
            ordinal,
            filter,
            kind,
        }
    }

    pub const fn any(ordinal: NonZeroUsize, kind: architectura_core::FaultKind) -> Self {
        Self::new(ordinal, MemoryAccessFilter::Any, kind)
    }

    pub const fn loads(ordinal: NonZeroUsize, kind: architectura_core::FaultKind) -> Self {
        Self::new(ordinal, MemoryAccessFilter::Loads, kind)
    }

    pub const fn stores(ordinal: NonZeroUsize, kind: architectura_core::FaultKind) -> Self {
        Self::new(ordinal, MemoryAccessFilter::Stores, kind)
    }
}

/// Adapter which raises one typed architectural fault before the selected
/// inner memory hook runs. Consequently a faulting store cannot mutate the
/// wrapped environment, and a faulting load cannot fabricate a read event.
#[derive(Clone, Debug)]
pub struct FaultInjectingEnvironment<E> {
    inner: E,
    injection: NthMemoryFault,
    selected_accesses: usize,
    injected: bool,
}

impl<E> FaultInjectingEnvironment<E> {
    pub const fn new(inner: E, injection: NthMemoryFault) -> Self {
        Self {
            inner,
            injection,
            selected_accesses: 0,
            injected: false,
        }
    }

    pub const fn injection(&self) -> NthMemoryFault {
        self.injection
    }

    pub const fn selected_accesses(&self) -> usize {
        self.selected_accesses
    }

    pub const fn injected(&self) -> bool {
        self.injected
    }

    pub const fn inner(&self) -> &E {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut E {
        &mut self.inner
    }

    pub fn into_inner(self) -> E {
        self.inner
    }

    fn before_memory_access(&mut self, access: MemoryAccessKind) -> Result<(), EnvironmentError> {
        if self.injected || !self.injection.filter.selects(access) {
            return Ok(());
        }
        self.selected_accesses = self.selected_accesses.checked_add(1).ok_or_else(|| {
            EnvironmentError::failure("memory fault injector", "access ordinal overflow")
        })?;
        if self.selected_accesses == self.injection.ordinal.get() {
            self.injected = true;
            Err(EnvironmentError::architectural_memory_fault(
                self.injection.kind,
                access,
                self.selected_accesses,
            ))
        } else {
            Ok(())
        }
    }
}

impl<E: RegisterEnvironment> RegisterEnvironment for FaultInjectingEnvironment<E> {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.inner.read_register(register)
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.inner.write_register(register, value, policy)
    }
}

impl<E: MemoryEnvironment> MemoryEnvironment for FaultInjectingEnvironment<E> {
    fn supports_instruction_fence(&self, request: &FenceRequest) -> bool {
        self.inner.supports_instruction_fence(request)
    }

    fn instruction_fence(&mut self, request: &FenceRequest) -> Result<(), EnvironmentError> {
        self.inner.instruction_fence(request)
    }
    fn memory_observation_bound(&self, request: &MemoryAccessRequest) -> Option<usize> {
        self.inner.memory_observation_bound(request)
    }

    fn load_memory_observation_bound(&self, request: &MemoryAccessRequest) -> Option<usize> {
        self.inner.load_memory_observation_bound(request)
    }

    fn load_memory_observed(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        observations: &mut MemoryObservations,
    ) -> Result<BitVector, EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Load)?;
        self.inner
            .load_memory_observed(address, request, observations)
    }

    fn store_memory_observed(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
        observations: &mut MemoryObservations,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Store)?;
        self.inner
            .store_memory_observed(address, value, request, observations)
    }

    fn store_memory_progress_observed(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
        observations: &mut MemoryObservations,
    ) -> Result<crate::reference::MemoryStoreProgress, EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Store)?;
        self.inner
            .store_memory_progress_observed(address, value, request, observations)
    }
    fn memory_endian(&self, request: &MemoryAccessRequest) -> MemoryEndian {
        self.inner.memory_endian(request)
    }

    fn supports_unprivileged_atomics(&self) -> bool {
        self.inner.supports_unprivileged_atomics()
    }

    fn supports_unprivileged_exclusives(&self) -> bool {
        self.inner.supports_unprivileged_exclusives()
    }

    fn load_unprivileged_exclusive(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Load)?;
        self.inner.load_unprivileged_exclusive(address, request)
    }

    fn store_unprivileged_exclusive(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<ExclusiveStoreEffect, EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Store)?;
        self.inner
            .store_unprivileged_exclusive(address, value, request)
    }

    fn unprivileged_atomic_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        descriptor: MemoryEventDescriptor,
        operation: AtomicMemoryOperation<&BitVector>,
    ) -> Result<AtomicMemoryEffect, EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Store)?;
        self.inner
            .unprivileged_atomic_memory(address, request, descriptor, operation)
    }

    fn memory_store_progress_bound(
        &self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        self.inner
            .memory_store_progress_bound(address, value, request)
    }

    fn store_memory_progress(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<crate::reference::MemoryStoreProgress, EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Store)?;
        self.inner.store_memory_progress(address, value, request)
    }

    fn preflight_guest_atomicity(
        &self,
        policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        self.inner.preflight_guest_atomicity(policy)
    }
    fn preflight_reservation_clear(
        &self,
        reservation: architectura_core::ReservationId,
    ) -> Result<(), EnvironmentError> {
        self.inner.preflight_reservation_clear(reservation)
    }

    fn clear_reservation(
        &mut self,
        reservation: architectura_core::ReservationId,
    ) -> Result<(), EnvironmentError> {
        // Monitor clears do not consume a guest memory-access fault ordinal.
        self.inner.clear_reservation(reservation)
    }

    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Load)?;
        self.inner.load_memory(address, request)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Store)?;
        self.inner.store_memory(address, value, request)
    }

    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.before_memory_access(MemoryAccessKind::Store)?;
        self.inner.probe_store_memory(address, request)
    }
}

impl<E: ChoiceEnvironment> ChoiceEnvironment for FaultInjectingEnvironment<E> {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.choose(spec, context)
    }
}

impl<E: OpaqueEnvironment> OpaqueEnvironment for FaultInjectingEnvironment<E> {
    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        self.inner.opaque_effect_bound(invocation)
    }
    fn invoke_opaque_with_effects(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.inner.invoke_opaque_with_effects(invocation)
    }
    fn opaque_memory_trace_bound(&self, invocation: OpaqueInvocation<'_>) -> Option<usize> {
        self.inner.opaque_memory_trace_bound(invocation)
    }
    fn invoke_opaque_observed(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<ObservedOpaqueResult, EnvironmentError> {
        self.inner.invoke_opaque_observed(invocation)
    }
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.inner.invoke_opaque(invocation)
    }
}

impl<E: FloatingPointEnvironment> FloatingPointEnvironment for FaultInjectingEnvironment<E> {
    fn begin_fp_instruction(&mut self) {
        self.inner.begin_fp_instruction();
    }
    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.inner.evaluate_fp_with_status(request)
    }

    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.evaluate_fp(request)
    }
}

/// Environment which rejects every external interaction with an explicit typed
/// boundary. Pure bitvector/vector tests can use this to prove they did not
/// accidentally consult architectural state.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnsupportedEnvironment;

impl RegisterEnvironment for UnsupportedEnvironment {
    fn read_register(&mut self, _register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "register read",
            "UnsupportedEnvironment has no register state",
        ))
    }

    fn write_register(
        &mut self,
        _register: RegisterDesc,
        _value: &BitVector,
        _policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "register write",
            "UnsupportedEnvironment has no register state",
        ))
    }
}

impl MemoryEnvironment for UnsupportedEnvironment {
    fn load_memory(
        &mut self,
        _address: &BitVector,
        _request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "memory read",
            "UnsupportedEnvironment has no memory state",
        ))
    }

    fn store_memory(
        &mut self,
        _address: &BitVector,
        _value: &BitVector,
        _request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "memory write",
            "UnsupportedEnvironment has no memory state",
        ))
    }
}

impl ChoiceEnvironment for UnsupportedEnvironment {
    fn choose(
        &mut self,
        _spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "choice",
            "UnsupportedEnvironment has no choice policy",
        ))
    }
}

impl OpaqueEnvironment for UnsupportedEnvironment {
    fn invoke_opaque(
        &mut self,
        _invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "opaque invocation",
            "UnsupportedEnvironment has no opaque model",
        ))
    }
}

impl FloatingPointEnvironment for UnsupportedEnvironment {
    fn evaluate_fp(
        &mut self,
        _request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "floating point",
            "UnsupportedEnvironment has no FP model",
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum AddressSpaceKey {
    Data,
    Code,
    Io,
    Vendor(u16),
}

impl AddressSpaceKey {
    fn from_space(space: AddrSpace) -> Result<Self, EnvironmentError> {
        match space {
            AddrSpace::Data => Ok(Self::Data),
            AddrSpace::Code => Ok(Self::Code),
            AddrSpace::Io => Ok(Self::Io),
            AddrSpace::Vendor(id) => Ok(Self::Vendor(id)),
            _ => Err(EnvironmentError::unsupported(
                "address space",
                "unknown address-space variant",
            )),
        }
    }
}

/// Small deterministic state useful for conformance tests.
///
/// Register descriptors are exact independent cells: this type intentionally
/// does not invent subregister alias or widening-write policy. Memory is an
/// exact map of eight-bit addressable units keyed by the complete address-space
/// identity and arbitrary-width concrete address. Missing bytes are rejected.
/// FP and opaque behavior remain explicit unsupported boundaries.
#[derive(Clone, Debug, Default)]
pub struct ConcreteEnvironment {
    registers: BTreeMap<(RegisterId, u16), BitVector>,
    memory: BTreeMap<(AddressSpaceKey, BitVector), u8>,
    sequential_atomic_accesses: bool,
    #[cfg(feature = "arm64-semantics")]
    arm64_pair_memory: crate::arm64::pair_memory::PairMemoryPolicy,
    #[cfg(feature = "arm64-guest")]
    arm64_bindings: Option<crate::arm64::guest::Bindings>,
    #[cfg(feature = "arm64-guest")]
    arm64_fp_trace: Vec<(FloatingPointRequest, u32)>,
    #[cfg(feature = "arm64-guest")]
    arm64_services: crate::reference::aarch64_guest::State,
    #[cfg(feature = "arm64-guest")]
    arm64_gxf: Option<super::aarch64_guest::gxf::Policy>,
    #[cfg(feature = "arm64-guest")]
    arm64_gxf_stack_banks: super::aarch64_guest::gxf::StackBankPolicy,
    #[cfg(feature = "arm64-guest")]
    arm64_wkdm_t8030: Option<super::aarch64_guest::apple_system::wkdm_t8030::Policy>,
    #[cfg(feature = "arm64-guest")]
    arm64_stage1_load_walk: Option<(
        super::aarch64_walk::Stage1Walk,
        super::aarch64_walk::Stage1AccessLevel,
    )>,
    #[cfg(feature = "arm64-guest")]
    arm64_asimd_memory: Option<super::aarch64_asimd_access::AsimdMemoryPolicy>,
    #[cfg(feature = "arm64-guest")]
    arm64_asimd_access_controls: Option<super::aarch64_asimd_access::AsimdStructuredMemoryControls>,
    #[cfg(feature = "arm64-guest")]
    arm64_asimd_tag_faults: super::aarch64_asimd_access::AsimdTagFaultStatus,
    #[cfg(feature = "arm64-guest")]
    arm64_failed_cas_writes_old_value: bool,
    #[cfg(feature = "arm64-guest")]
    arm64_exclusive_policy: super::aarch64_memory::ExclusiveMemoryPolicy,
    #[cfg(feature = "arm64-guest")]
    arm64_exclusive_mark: Option<super::aarch64_memory::ExclusiveMark>,
}

#[cfg(feature = "arm64-guest")]
struct PreparedAsimdStoreByte {
    key: (AddressSpaceKey, BitVector),
    byte: u8,
    fragment: super::MemoryWriteFragment,
    asynchronous_fault: Option<super::aarch64_asimd_access::AsimdTagFault>,
}

impl ConcreteEnvironment {
    pub fn new() -> Self {
        Self::default()
    }

    /// Select Arm's optional write of the observed value on a mismatched CAS.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_failed_cas_writeback(mut self, enabled: bool) -> Self {
        self.arm64_failed_cas_writes_old_value = enabled;
        self
    }

    /// Configure the monitor used with the AArch64 unprivileged permission
    /// adapter. Changing its configuration clears the current reservation.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_exclusive_memory(
        mut self,
        policy: super::aarch64_memory::ExclusiveMemoryPolicy,
    ) -> Result<Self, EnvironmentError> {
        let bytes = policy.reservation_granule_bytes;
        if !(4..=2048).contains(&bytes) || bytes == 8 || !bytes.is_power_of_two() {
            return Err(EnvironmentError::failure(
                "AArch64 exclusive memory",
                "invalid reservation granule",
            ));
        }
        self.arm64_exclusive_policy = policy;
        self.arm64_exclusive_mark = None;
        Ok(self)
    }

    /// Apply a committed write from another observer to this PE's monitor.
    /// The caller supplies its resolved backing address and byte count.
    #[cfg(feature = "arm64-guest")]
    pub fn notify_arm64_external_exclusive_write(&mut self, backing_address: u64, byte_count: u16) {
        let granule = self.arm64_exclusive_policy.reservation_granule_bytes;
        if self
            .arm64_exclusive_mark
            .is_some_and(|mark| mark.overlaps(backing_address, byte_count, granule))
        {
            self.arm64_exclusive_mark = None;
        }
    }

    /// Select the physical transfer units of A64 pairs and ordered SIMD
    /// accesses in flat memory. The default profile lacks LSE2.
    #[cfg(feature = "arm64-semantics")]
    pub fn with_arm64_pair_memory(
        mut self,
        policy: crate::arm64::pair_memory::PairMemoryPolicy,
    ) -> Self {
        self.arm64_pair_memory = policy;
        self
    }

    /// Opt into exact AArch64 numeric and resolved-policy state bindings.
    /// System/memory/exception delivery continues through an embedding guest.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_bindings(mut self, bindings: crate::arm64::guest::Bindings) -> Self {
        self.arm64_bindings = Some(bindings);
        self
    }

    #[cfg(feature = "arm64-guest")]
    fn arm64_fp_streaming(&self, bindings: &crate::arm64::guest::Bindings) -> bool {
        self.register(crate::arm64::regmap::REG_STREAMING)
            .map_or(bindings.scalable.streaming, |sm| sm.low_u64() != 0)
    }

    /// Resolve naturally aligned scalar data loads through live Non-secure
    /// physical page tables. The ordinary `AddrSpace::Data` byte image holds
    /// both the descriptors and the translated payload. Other accesses retain
    /// their existing policies. Set `with_arm64_memory` to resolve the
    /// payload byte order separately from the table-fetch byte order.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_stage1_load_walk(
        mut self,
        walk: super::aarch64_walk::Stage1Walk,
        level: super::aarch64_walk::Stage1AccessLevel,
    ) -> Self {
        self.arm64_stage1_load_walk = Some((walk, level));
        self
    }
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_memory(
        mut self,
        policy: crate::reference::aarch64_guest::MemoryPolicy,
    ) -> Result<Self, EnvironmentError> {
        policy.validate()?;
        self.arm64_services.memory = Some(policy);
        Ok(self)
    }

    /// Configure translation, permissions and allocation tag
    /// checks for the typed AArch64 ASIMD transfers in the flat image.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_asimd_memory(
        mut self,
        policy: super::aarch64_asimd_access::AsimdMemoryPolicy,
    ) -> Self {
        self.arm64_asimd_memory = Some(policy);
        self
    }

    /// Select alignment and split access behavior for structured ASIMD memory.
    /// Checked CPA uses the existing pair alignment and SCA controls by default.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_asimd_access_controls(
        mut self,
        controls: super::aarch64_asimd_access::AsimdStructuredMemoryControls,
    ) -> Self {
        self.arm64_asimd_access_controls = Some(controls);
        self
    }

    #[cfg(feature = "arm64-guest")]
    fn arm64_asimd_plan(
        &self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        kind: MemoryAccessKind,
    ) -> Result<Option<super::aarch64_asimd_access::AsimdStructuredAccessPlan>, EnvironmentError>
    {
        use super::aarch64_asimd_access::AsimdStructuredMemoryControls;
        if request.aarch64_asimd_access.is_none() {
            return Ok(None);
        }
        let memory = self.arm64_services.ordered_simd_memory();
        let controls = self.arm64_asimd_access_controls.or_else(|| {
            memory
                .cpa
                .checks_address_increment()
                .then_some(AsimdStructuredMemoryControls {
                    alignment_enforced: self.arm64_pair_memory.alignment_enforced,
                    sca_granule: self.arm64_pair_memory.granule,
                    ..AsimdStructuredMemoryControls::default()
                })
        });
        controls.map_or(Ok(None), |controls| {
            controls.plan(memory, address.low_u64(), request, kind)
        })
    }

    /// Synchronize pending ASIMD tag faults to a status register accessible
    /// to the completed DSB or exception entry. The embedding supplies each
    /// accessible status register and handles exception delivery itself.
    #[cfg(feature = "arm64-guest")]
    pub fn synchronize_arm64_asimd_tag_faults(
        &mut self,
        register: super::aarch64_asimd_access::AsimdTagFaultRegister,
        event: super::aarch64_asimd_access::AsimdTagFaultSynchronization,
    ) {
        self.arm64_asimd_tag_faults.synchronize(register, event);
    }

    /// Read the synchronized TF bits of the selected status register.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_asimd_tag_fault_status(
        &self,
        register: super::aarch64_asimd_access::AsimdTagFaultRegister,
    ) -> u8 {
        self.arm64_asimd_tag_faults.read(register)
    }

    /// Write the status register after the embedding handles access permissions
    /// and any required synchronization of preceding indirect writes.
    #[cfg(feature = "arm64-guest")]
    pub fn set_arm64_asimd_tag_fault_status(
        &mut self,
        register: super::aarch64_asimd_access::AsimdTagFaultRegister,
        value: u8,
    ) {
        self.arm64_asimd_tag_faults.write(register, value);
    }

    #[cfg(feature = "arm64-guest")]
    fn admit_arm64_asimd_access(
        &self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        kind: MemoryAccessKind,
        unit: Option<super::aarch64_asimd_access::AsimdStructuredAccessUnit>,
        split: bool,
        observations: &mut MemoryObservations,
    ) -> Result<Option<super::aarch64_asimd_access::AsimdMemoryAdmission>, EnvironmentError> {
        if request.aarch64_asimd_access.is_none() {
            return Ok(None);
        }
        let controls = self.arm64_services.ordered_simd_memory();
        let logical = match unit {
            Some(unit) => unit.logical_address,
            None => controls.structured_address(address.low_u64(), request)?,
        };
        let logical = if self.arm64_asimd_memory.is_none() {
            logical & controls.address_mask
        } else {
            logical
        };
        let adjusted =
            (logical != address.low_u64()).then(|| BitVector::from_u64(logical, 64).unwrap());
        let Some(policy) = &self.arm64_asimd_memory else {
            return Ok(adjusted.map(
                |backing| super::aarch64_asimd_access::AsimdMemoryAdmission {
                    backing,
                    asynchronous_fault: None,
                    unit: super::Aarch64AsimdByteAccess {
                        offset_bytes: unit.map_or(0, |unit| unit.offset_bytes),
                        effective_address: logical,
                        backing_address: logical,
                    },
                },
            ));
        };
        policy.admit(
            super::aarch64_asimd_access::AsimdAdmitRequest {
                address: adjusted.as_ref().unwrap_or(address),
                request,
                kind,
                split_byte: unit.filter(|_| split),
            },
            || {
                if self
                    .arm64_bindings
                    .as_ref()
                    .is_some_and(|bindings| !bindings.scalable.sme_implemented)
                {
                    return Ok(false);
                }
                self.register(crate::arm64::regmap::REG_STREAMING)
                    .map(|value| value.low_u64() != 0)
                    .ok_or_else(|| {
                        EnvironmentError::unsupported(
                            "AArch64 ASIMD access",
                            "PSTATE.SM is unavailable",
                        )
                    })
            },
            |backing_granule| {
                self.memory_byte(
                    super::aarch64_guest::ALLOCATION_TAG_SPACE,
                    &BitVector::from_u64(backing_granule, 64).unwrap(),
                )
                .ok_or_else(|| {
                    EnvironmentError::unsupported(
                        "AArch64 ASIMD allocation tag check",
                        "allocation tag is uninitialized",
                    )
                })
            },
            observations,
        )
    }

    #[cfg(feature = "arm64-guest")]
    fn admit_arm64_asimd_byte(
        &self,
        request: &MemoryAccessRequest,
        kind: MemoryAccessKind,
        unit: super::aarch64_asimd_access::AsimdStructuredAccessUnit,
        observations: &mut MemoryObservations,
    ) -> Result<super::aarch64_asimd_access::AsimdMemoryAdmission, EnvironmentError> {
        use super::aarch64_asimd_access::AsimdMemoryAdmission;
        let address = BitVector::from_u64(unit.logical_address, 64).unwrap();
        self.admit_arm64_asimd_access(&address, request, kind, Some(unit), true, observations)
            .map(|admission| {
                admission.unwrap_or(AsimdMemoryAdmission {
                    backing: address,
                    asynchronous_fault: None,
                    unit: super::Aarch64AsimdByteAccess {
                        offset_bytes: unit.offset_bytes,
                        effective_address: unit.logical_address,
                        backing_address: unit.logical_address,
                    },
                })
            })
            .map_err(|error| error.at_aarch64_asimd_byte(unit.offset_bytes, unit.logical_address))
    }

    #[cfg(feature = "arm64-guest")]
    fn load_arm64_asimd_split(
        &mut self,
        request: &MemoryAccessRequest,
        plan: super::aarch64_asimd_access::AsimdStructuredAccessPlan,
        observations: &mut MemoryObservations,
    ) -> Result<BitVector, EnvironmentError> {
        let space = AddressSpaceKey::from_space(request.address_space)?;
        let mut bytes = Vec::with_capacity(usize::from(plan.unit_count()));
        let mut asynchronous = Vec::new();
        for unit in plan.units() {
            let admission = match self.admit_arm64_asimd_byte(
                request,
                MemoryAccessKind::Load,
                unit,
                observations,
            ) {
                Ok(admission) => admission,
                Err(
                    error @ EnvironmentError::ArchitecturalMemoryFault {
                        access: MemoryAccessKind::Load,
                        ..
                    },
                ) => {
                    for fault in asynchronous {
                        self.arm64_asimd_tag_faults.accumulate(fault);
                    }
                    return Err(error);
                }
                Err(error) => return Err(error),
            };
            let byte = self
                .memory
                .get(&(space, admission.backing))
                .copied()
                .ok_or_else(|| {
                    EnvironmentError::unsupported("memory read", "exact byte cell is uninitialized")
                })?;
            observations.record(super::Aarch64AsimdObservation::Data {
                unit: admission.unit,
                width_bits: 8,
            });
            bytes.push(byte);
            asynchronous.extend(admission.asynchronous_fault);
        }
        let value = bytes_to_value(&bytes, request.endian, request.data_width_bits)?;
        for fault in asynchronous {
            self.arm64_asimd_tag_faults.accumulate(fault);
        }
        Ok(value)
    }

    #[cfg(feature = "arm64-guest")]
    fn prepare_arm64_asimd_store(
        &self,
        value: &BitVector,
        request: &MemoryAccessRequest,
        plan: super::aarch64_asimd_access::AsimdStructuredAccessPlan,
        observations: &mut MemoryObservations,
    ) -> Result<(Vec<PreparedAsimdStoreByte>, Option<EnvironmentError>), EnvironmentError> {
        let space = AddressSpaceKey::from_space(request.address_space)?;
        let count = usize::from(plan.unit_count());
        let mut pending = Vec::<PreparedAsimdStoreByte>::with_capacity(count);
        for unit in plan.units() {
            let admission = match self.admit_arm64_asimd_byte(
                request,
                MemoryAccessKind::Store,
                unit,
                observations,
            ) {
                Ok(admission) => admission,
                Err(
                    error @ EnvironmentError::ArchitecturalMemoryFault {
                        access: MemoryAccessKind::Store,
                        ..
                    },
                ) => return Ok((pending, Some(error))),
                Err(error) => return Err(error),
            };
            let index = byte_value_index(request.endian, count, usize::from(unit.offset_bytes))?;
            let byte = value
                .extract_range((index * 8) as u32, 8)
                .map_err(|error| EnvironmentError::failure("memory write", error.to_string()))?
                .low_u64() as u8;
            let backing_address = admission.backing.low_u64();
            let key = (space, admission.backing);
            let previous = pending
                .iter()
                .rev()
                .find(|earlier| earlier.key == key)
                .map(|earlier| earlier.byte)
                .or_else(|| self.memory.get(&key).copied());
            pending.push(PreparedAsimdStoreByte {
                key,
                byte,
                fragment: super::MemoryWriteFragment {
                    offset_bytes: unit.offset_bytes,
                    width_bits: 8,
                    previous: previous.map(|byte| BitVector::from_u64(u64::from(byte), 8).unwrap()),
                    aarch64_asimd_access: Some(super::Aarch64AsimdByteAccess {
                        offset_bytes: unit.offset_bytes,
                        effective_address: unit.logical_address,
                        backing_address,
                    }),
                },
                asynchronous_fault: admission.asynchronous_fault,
            });
        }
        Ok((pending, None))
    }

    #[cfg(feature = "arm64-guest")]
    fn commit_arm64_asimd_store(
        &mut self,
        pending: Vec<PreparedAsimdStoreByte>,
        space: AddrSpace,
        observations: &mut MemoryObservations,
    ) -> Vec<super::MemoryWriteFragment> {
        pending
            .into_iter()
            .map(|prepared| {
                if self.arm64_exclusive_policy.invalidate_on_local_store && space == AddrSpace::Data
                {
                    self.notify_arm64_external_exclusive_write(prepared.key.1.low_u64(), 1);
                }
                self.memory.insert(prepared.key, prepared.byte);
                if let Some(unit) = prepared.fragment.aarch64_asimd_access {
                    observations.record(super::Aarch64AsimdObservation::Data {
                        unit,
                        width_bits: prepared.fragment.width_bits,
                    });
                }
                if let Some(fault) = prepared.asynchronous_fault {
                    self.arm64_asimd_tag_faults.accumulate(fault);
                }
                prepared.fragment
            })
            .collect()
    }
    /// Install explicit transition-table and atomic-oracle policies alongside
    /// memory policy. This method does not enable any architectural features.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_services(mut self, services: crate::reference::aarch64_guest::State) -> Self {
        self.arm64_services = services;
        self
    }

    /// Install the opt-in resolved GXF adapter. Existing extension bindings
    /// take precedence. No CPU admission or SPRR policy is selected here.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gxf(mut self, policy: super::aarch64_guest::gxf::Policy) -> Self {
        self.arm64_gxf = Some(policy);
        self.arm64_gxf_stack_banks = Default::default();
        self
    }

    /// Install the resolved GXF adapter with stack banking for an admitted
    /// GENTER from EL1h to GL1h. The policy still supplies PSTATE and SPRR.
    /// GEXIT and other entry modes use the policy's existing stack effects.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gxf_el1h_stack_bank(self, policy: super::aarch64_guest::gxf::Policy) -> Self {
        let mut env = self.with_arm64_gxf(policy);
        env.arm64_gxf_stack_banks.el1h_genter = true;
        env
    }

    /// Apply the pinned QEMU-SPTM bank selection to admitted same-level
    /// AArch64 GEXIT operations from the installed GXF adapter.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gxf_qemu_sptm_gexit_stack_bank(mut self) -> Self {
        self.arm64_gxf_stack_banks.qemu_sptm_gexit = true;
        self
    }

    /// Select the resolved QEMU-T8030 WKDM normal-RAM profile. Explicit
    /// guest extension callbacks still take precedence.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_wkdm_t8030(
        mut self,
        policy: super::aarch64_guest::apple_system::wkdm_t8030::Policy,
    ) -> Self {
        self.arm64_wkdm_t8030 = Some(policy);
        self
    }

    /// Install the effective privilege and backing policy for GCSSTR/GCSSTTR.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gcs_store(mut self, policy: super::aarch64_guest::gcs::StorePolicy) -> Self {
        self.arm64_services.gcs_store = Some(policy);
        self
    }

    /// Refresh the effective GCS store policy as guest system state changes.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_gcs_store_policy_mut(
        &mut self,
    ) -> Option<&mut super::aarch64_guest::gcs::StorePolicy> {
        self.arm64_services.gcs_store.as_mut()
    }

    /// Install effective controls and guarded translation for GCSPUSHM,
    /// GCSPOPM and GCSPOPX. Initialize each reached GCSPR_ELx register with
    /// `arm64::gcs::stack_pointer`.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gcs_stack(mut self, policy: super::aarch64_guest::gcs::StackPolicy) -> Self {
        self.arm64_services.gcs_stack = Some(policy);
        self
    }

    #[cfg(feature = "arm64-guest")]
    pub fn arm64_gcs_stack_policy_mut(
        &mut self,
    ) -> Option<&mut super::aarch64_guest::gcs::StackPolicy> {
        self.arm64_services.gcs_stack.as_mut()
    }

    /// Supply the effective return-value check selection for active GCS RET.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gcs_return_value_check(mut self, enabled: bool) -> Self {
        self.arm64_services.gcs_return_value_check = Some(enabled);
        self
    }

    #[cfg(feature = "arm64-guest")]
    /// Use the reference authenticated GCS procedure handler when the guest
    /// does not implement FEAT_BTI. Requires the existing GCS stack policy.
    pub fn with_arm64_authenticated_gcs_without_bti(mut self) -> Self {
        self.arm64_services.gcs_authenticated_transfers_without_bti = true;
        self
    }

    #[cfg(feature = "arm64-guest")]
    pub fn arm64_gcs_return_value_check_mut(&mut self) -> Option<&mut bool> {
        self.arm64_services.gcs_return_value_check.as_mut()
    }

    /// Install a combined guarded compare/exchange backend for the active
    /// GCSSS1 path. The guarded stack policy supplies controls and endian.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gcs_atomic_switch(
        mut self,
        policy: super::aarch64_guest::gcs::StackCompareExchangePolicy,
    ) -> Self {
        self.arm64_services.gcs_atomic_switch = Some(policy);
        self
    }

    /// Enable GCSPUSHX and GCSPOPCX under the configured guarded-stack policy.
    /// Initialize the reached ELR_ELx, SPSR_ELx and PSTATE.EXLOCK registers
    /// using the identities in `arm64::gcs`.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gcs_exception_controls(
        mut self,
        controls: crate::arm64::gcs::ExceptionControls,
    ) -> Self {
        self.arm64_services.gcs_exception_controls = Some(controls);
        self
    }

    #[cfg(feature = "arm64-guest")]
    /// Own banked ELR/SPSR writes when lifting the guarded MSR route.
    /// Nested-virtualization memory accesses require a guest MSR binding.
    pub fn with_arm64_gcs_exception_register_writes(
        mut self,
        controls: crate::arm64::gcs::exception_registers::WriteControls,
    ) -> Self {
        self.arm64_services.gcs_exception_register_writes = Some(controls);
        self
    }

    /// Own direct GCSPR reads, writes and traps on the guarded register routes.
    /// Redirected nested-memory accesses require a guest system-register binding.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gcs_pointer_registers(
        mut self,
        controls: crate::arm64::gcs::pointer_registers::AccessControls,
    ) -> Self {
        self.arm64_services.gcs_pointer_registers = Some(controls);
        self
    }

    /// Own GCSCR/GCSCRE0 access using the same topology as GCSPR. Provide
    /// the distinct effective FGWTE3 trap for GCSCR_EL3 writes.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gcs_control_registers(mut self, trap_el3_write: bool) -> Self {
        self.arm64_services.gcs_control_trap_el3_write = Some(trap_el3_write);
        self
    }

    /// Read the written architectural control fields of a physical bank.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_gcs_control_fields(
        &self,
        level: crate::arm64::unprivileged::ExceptionLevel,
    ) -> Option<crate::arm64::gcs::control_registers::ControlFields> {
        use crate::arm64::gcs::{control_register, control_registers::ControlFields};
        let value = self.register(control_register(level))?.low_u64();
        Some(ControlFields::from_raw(level, value))
    }

    /// Refresh effective GCSPR access controls before executing at another EL.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_gcs_pointer_registers_mut(
        &mut self,
    ) -> Option<&mut crate::arm64::gcs::pointer_registers::AccessControls> {
        self.arm64_services.gcs_pointer_registers.as_mut()
    }

    /// Refresh the effective EXLOCK and fine-grained trap controls.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_gcs_exception_controls_mut(
        &mut self,
    ) -> Option<&mut crate::arm64::gcs::ExceptionControls> {
        self.arm64_services.gcs_exception_controls.as_mut()
    }

    /// Resolve guarded execution controls from the architectural GCS banks.
    /// This single-PE profile also owns local ISB context synchronization.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_gcs_live_controls(
        mut self,
        policy: super::aarch64_guest::gcs_live::Policy,
    ) -> Self {
        self.arm64_services.gcs_live_controls = Some(policy);
        self
    }

    /// Update the caller-supplied effective EL and global GCS gates.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_gcs_live_controls_mut(
        &mut self,
    ) -> Option<&mut super::aarch64_guest::gcs_live::Policy> {
        self.arm64_services.gcs_live_controls.as_mut()
    }

    /// Select the permission and backing-map resolver for scalar and pair
    /// A64 unprivileged loads and stores.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_unprivileged_memory(
        mut self,
        policy: super::aarch64_memory::UnprivilegedMemoryPolicy,
    ) -> Self {
        self.arm64_services.unprivileged = Some(policy);
        self
    }

    /// Refresh the effective controls as the guest changes EL, UAO or its regime.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_unprivileged_memory_policy_mut(
        &mut self,
    ) -> Option<&mut super::aarch64_memory::UnprivilegedMemoryPolicy> {
        self.arm64_services.unprivileged.as_mut()
    }

    #[cfg(feature = "arm64-guest")]
    pub fn arm64_limited_order_regions(&self) -> Option<&crate::arm64::limited_order::RegionBank> {
        self.arm64_services
            .limited_order
            .as_ref()
            .map(|policy| &policy.regions)
    }

    /// Update the effective controls across guest exceptions or EL changes
    /// without discarding the programmed LORegion descriptors.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_limited_order_policy_mut(
        &mut self,
    ) -> Option<&mut crate::reference::aarch64_guest::LimitedOrderPolicy> {
        self.arm64_services.limited_order.as_mut()
    }

    /// Own EL0/EL1 AArch64 exception state transitions in the reference PE.
    /// The caller sets packed PSTATE and the banked SP cells, and supplies
    /// exception routing and system-wide synchronization.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_exception_pe(
        mut self,
        policy: super::aarch64_guest::exception_transition::Policy,
    ) -> Self {
        self.arm64_services.exception_pe = Some(policy);
        self.arm64_services.exception_profile = None;
        self
    }

    /// Install independently resolved AArch64 status and address controls
    /// for each implemented exception level.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_exception_profile(
        mut self,
        profile: super::aarch64_guest::exception_transition::Profile,
    ) -> Self {
        self.arm64_services.exception_profile = Some(profile);
        self
    }

    /// Commit a routed AArch64 exception separately from the instruction
    /// that produced the architectural exit.
    #[cfg(feature = "arm64-guest")]
    pub fn enter_arm64_exception(
        &mut self,
        request: crate::arm64::gcs::exception_transition::EntryRequest,
    ) -> Result<super::aarch64_guest::exception_transition::EntryOutcome, EnvironmentError> {
        self.enter_arm64_exception_at(crate::arm64::unprivileged::ExceptionLevel::El1, request)
    }

    /// Deliver an exception after the embedding resolves its target EL.
    #[cfg(feature = "arm64-guest")]
    pub fn enter_arm64_exception_at(
        &mut self,
        target: crate::arm64::unprivileged::ExceptionLevel,
        request: crate::arm64::gcs::exception_transition::EntryRequest,
    ) -> Result<super::aarch64_guest::exception_transition::EntryOutcome, EnvironmentError> {
        let profile = self
            .arm64_services
            .exception_execution_profile()
            .ok_or_else(|| {
                EnvironmentError::unsupported(
                    "AArch64 exception entry",
                    "the reference PE transition policy is not installed",
                )
            })?;
        let mut live = self.arm64_services.gcs_live_controls;
        let result = super::aarch64_guest::exception_transition::enter(
            self,
            profile,
            live.as_mut(),
            target,
            request,
            None,
        )?;
        self.arm64_services.gcs_live_controls = live;
        Ok(result)
    }

    /// Deliver the recorded A64 IEEE trap after an admitted instruction.
    /// The caller resolves the implementation-defined syndrome fields.
    #[cfg(feature = "arm64-guest")]
    pub fn dispatch_arm64_fp_exception(
        &mut self,
        address: u64,
        execution: &super::ReferenceExecution,
        controls: crate::arm64::fp_exception::TrapEntry,
    ) -> Result<Option<super::aarch64_guest::exception_transition::EntryOutcome>, EnvironmentError>
    {
        let Some(trapped) = super::aarch64::trapped_fp_exceptions(execution) else {
            return Ok(None);
        };
        let Some((mode, false)) = self.arm64_exception_pe_state().filter(|_| address & 3 == 0)
        else {
            return Err(EnvironmentError::unsupported(
                "AArch64 floating-point exception",
                "requires an admitted A64 fetch and live PE state",
            ));
        };
        let profile = self
            .arm64_services
            .exception_execution_profile()
            .expect("live PE profile");
        let (target, request) = controls
            .resolve(profile.regime, mode.exception_level(), address, trapped)
            .map_err(|error| {
                EnvironmentError::unsupported(
                    "AArch64 floating-point exception",
                    format!("{error:?}"),
                )
            })?;
        self.enter_arm64_exception_at(target, request).map(Some)
    }

    /// Resolve and deliver the decoded instruction's own synchronous exit.
    /// The caller handles earlier fetch, debug, and transactional boundaries.
    /// An admitted HLT produces a request for the external debug owner.
    #[cfg(feature = "arm64-guest")]
    pub fn dispatch_arm64_instruction_exception(
        &mut self,
        word: u32,
        address: u64,
        completion: &super::ReferenceCompletion,
        controls: crate::arm64::instruction_exception::Controls,
    ) -> Result<
        Option<super::aarch64_guest::exception_transition::InstructionOutcome>,
        EnvironmentError,
    > {
        use super::{
            aarch64_guest::exception_transition::{self, InstructionOutcome},
            ReferenceCompletion, ReferenceExitSource,
        };
        use crate::arm64::instruction_exception::{Instruction, Resolution};
        use architectura_core::{ControlDestination, ControlEdgeKind, ControlTransferInner};

        let Some(instruction) = Instruction::decode(word) else {
            return Ok(None);
        };
        let kind = match completion {
            ReferenceCompletion::Control(control) => {
                let ControlTransferInner::Edges(edges) = control.inner() else {
                    return Ok(None);
                };
                if edges.kind() != ControlEdgeKind::Trap {
                    return Ok(None);
                }
                let [successor] = edges.successors() else {
                    return Ok(None);
                };
                let ControlDestination::Trap(trap) = successor.destination() else {
                    return Ok(None);
                };
                trap.kind()
            }
            ReferenceCompletion::ArchitecturalExit(exit)
                if exit.source == ReferenceExitSource::UnconditionalFault =>
            {
                exit.kind
            }
            _ => return Ok(None),
        };
        if kind.name != instruction.exit_name() {
            return Ok(None);
        }
        let Some((mode, false)) = self.arm64_exception_pe_state().filter(|_| address & 3 == 0)
        else {
            return Err(EnvironmentError::unsupported(
                "AArch64 instruction exception",
                "requires an admitted A64 fetch and live PE state",
            ));
        };
        let profile = self
            .arm64_services
            .exception_execution_profile()
            .expect("live PE profile");
        match controls
            .resolve(profile.regime, mode.exception_level(), instruction, address)
            .map_err(|error| {
                EnvironmentError::unsupported("AArch64 instruction exception", format!("{error:?}"))
            })? {
            Resolution::Halt(halt) => Ok(Some(InstructionOutcome::Halt(halt))),
            Resolution::Exception(exception) => {
                let mut live = self.arm64_services.gcs_live_controls;
                let entry = exception_transition::enter(
                    self,
                    profile,
                    live.as_mut(),
                    exception.target,
                    exception.request,
                    Some(exception),
                )?;
                self.arm64_services.gcs_live_controls = live;
                Ok(Some(InstructionOutcome::Exception { exception, entry }))
            }
        }
    }

    /// Return the live AArch64 EL/SP selection and the Illegal Execution
    /// state for the embedding's fetch and per-EL policy dispatch.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_exception_pe_state(
        &self,
    ) -> Option<(crate::arm64::gcs::exception_transition::Mode, bool)> {
        use crate::arm64::gcs::exception_transition::{IL, PSTATE};
        let profile = self.arm64_services.exception_execution_profile()?;
        let bits = self.register(PSTATE)?.low_u64();
        Some((profile.mode(bits)?, bits & IL != 0))
    }

    /// Deliver external events or update the effective pending-interrupt state.
    #[cfg(feature = "arm64-guest")]
    pub fn arm64_hint_state_mut(&mut self) -> Option<&mut super::aarch64_hints::HintState> {
        self.arm64_services.hints.as_mut()
    }

    /// Admit indivisible atomic loads/stores for a single-agent value oracle.
    /// This asserts that nothing else observes memory. The environment does
    /// not simulate inter-thread ordering; recorded requests retain their
    /// original contracts. Compound groups and reservations stay unsupported.
    /// Atomic RMW execution still requires the emitter's separate opt-in.
    /// Guest permission policies and limited-region ordering still require
    /// explicit architectural adapters.
    pub fn with_sequential_atomic_accesses(mut self) -> Self {
        self.sequential_atomic_accesses = true;
        self
    }

    pub fn register(&self, register: RegisterDesc) -> Option<&BitVector> {
        self.registers.get(&(register.id, register.bits))
    }

    /// The register cells, memory bytes and atomic-access admission, formatted
    /// exactly as `Debug` formats the environment without guest features.
    ///
    /// `Debug` also prints the `arm64-guest` bindings, trace and services when
    /// that feature is compiled in, so a digest of `{:?}` would change with the
    /// enabled feature set even for a run that never touches them. Digests of
    /// architectural state use this view instead.
    pub fn state(&self) -> impl std::fmt::Debug + '_ {
        struct State<'a>(&'a ConcreteEnvironment);
        impl std::fmt::Debug for State<'_> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("ConcreteEnvironment")
                    .field("registers", &self.0.registers)
                    .field("memory", &self.0.memory)
                    .field(
                        "sequential_atomic_accesses",
                        &self.0.sequential_atomic_accesses,
                    )
                    .finish()
            }
        }
        State(self)
    }

    pub fn set_register(
        &mut self,
        register: RegisterDesc,
        value: BitVector,
    ) -> Result<Option<BitVector>, EvaluationError> {
        if register.bits != value.bits() {
            return Err(EvaluationError::WidthMismatch {
                left: register.bits,
                right: value.bits(),
            });
        }
        Ok(self.registers.insert((register.id, register.bits), value))
    }

    pub fn memory_byte(&self, space: AddrSpace, address: &BitVector) -> Option<u8> {
        let key = AddressSpaceKey::from_space(space).ok()?;
        self.memory.get(&(key, address.clone())).copied()
    }

    /// Commit a bounded, already-admitted normal-RAM write. Prepare all
    /// byte keys and report values before publishing any part of the write.
    #[cfg(feature = "arm64-guest")]
    pub(super) fn commit_arm64_flat_ram_write(
        &mut self,
        address: u64,
        contents: &[u8],
    ) -> Result<super::StateDelta, EnvironmentError> {
        let mut delta = super::StateDelta::default();
        if contents.is_empty() {
            return Ok(delta);
        }
        let count = u16::try_from(contents.len()).map_err(|_| {
            EnvironmentError::failure("AArch64 flat RAM write", "unsupported transfer size")
        })?;
        address.checked_add(u64::from(count - 1)).ok_or_else(|| {
            EnvironmentError::failure("AArch64 flat RAM write", "address range overflows")
        })?;
        let base = BitVector::from_u64(address, 64).expect("64-bit flat RAM address");
        let keys = memory_keys(AddressSpaceKey::Data, &base, contents.len())?;
        for (keys, bytes) in keys.chunks(64).zip(contents.chunks(64)) {
            let bits = (bytes.len() * 8) as u16;
            let request =
                MemoryAccessRequest::new(AddrSpace::Data, 64, bits, 8, MemoryEndian::Little);
            validate_concrete_memory_request(&request, self.sequential_atomic_accesses)?;
            let previous: Option<Vec<_>> = keys
                .iter()
                .map(|key| self.memory.get(key).copied())
                .collect();
            let previous = previous
                .map(|bytes| bytes_to_value(&bytes, request.endian, bits))
                .transpose()?;
            let value = bytes_to_value(bytes, request.endian, bits)?;
            delta.memory.push(super::MemoryDelta {
                address: keys[0].1.clone(),
                request,
                previous,
                value,
                aarch64_asimd_access: None,
            });
        }
        self.memory
            .extend(keys.into_iter().zip(contents.iter().copied()));
        if self.arm64_exclusive_policy.invalidate_on_local_store
            && self.arm64_exclusive_mark.is_some()
        {
            self.notify_arm64_external_exclusive_write(address, count);
            if self.arm64_exclusive_mark.is_none() {
                delta.reservation_clears.push(ReservationId(0));
            }
        }
        Ok(delta)
    }

    pub fn initialize_memory_bytes(
        &mut self,
        space: AddrSpace,
        base: &BitVector,
        bytes: &[u8],
    ) -> Result<(), EnvironmentError> {
        let space = AddressSpaceKey::from_space(space)?;
        let keys = memory_keys(space, base, bytes.len())?;
        for (key, &byte) in keys.into_iter().zip(bytes) {
            self.memory.insert(key, byte);
        }
        Ok(())
    }
}

impl RegisterEnvironment for ConcreteEnvironment {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.register(register).cloned().ok_or_else(|| {
            EnvironmentError::unsupported("register read", "exact register cell is uninitialized")
        })
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        _policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.set_register(register, value.clone())
            .map_err(|error| EnvironmentError::failure("register write", error.to_string()))
    }
}

impl MemoryEnvironment for ConcreteEnvironment {
    #[cfg(feature = "arm64-guest")]
    fn supports_instruction_fence(&self, request: &FenceRequest) -> bool {
        self.arm64_services.gcs_live_controls.is_some()
            && crate::arm64::ordering::fetch::InstructionBoundary::from_request(request).is_some()
    }

    #[cfg(feature = "arm64-guest")]
    fn instruction_fence(&mut self, request: &FenceRequest) -> Result<(), EnvironmentError> {
        if !self.supports_instruction_fence(request) {
            return Err(EnvironmentError::unsupported(
                "instruction fence",
                "missing instruction-stream policy",
            ));
        }
        self.arm64_services
            .gcs_live_controls
            .as_mut()
            .expect("admitted local ISB")
            .synchronize();
        Ok(())
    }
    #[cfg(feature = "arm64-guest")]
    fn load_memory_observation_bound(&self, request: &MemoryAccessRequest) -> Option<usize> {
        if self.arm64_stage1_load_walk.is_some() && Self::arm64_stage1_load_candidate(request) {
            return Some(super::aarch64_walk::MAX_DESCRIPTOR_READS);
        }
        self.memory_observation_bound(request)
    }

    #[cfg(feature = "arm64-guest")]
    fn memory_observation_bound(&self, request: &MemoryAccessRequest) -> Option<usize> {
        (self.arm64_asimd_memory.is_some() && request.aarch64_asimd_access.is_some()).then(|| {
            // A split byte can read one tag and transfer one byte. An unsplit
            // transfer can check at most one granule per byte.
            usize::from(request.data_width_bits / 8) * 2
        })
    }

    #[cfg(feature = "arm64-guest")]
    fn memory_endian(&self, request: &MemoryAccessRequest) -> MemoryEndian {
        if self.arm64_stage1_load_walk.is_some()
            && Self::arm64_stage1_load_candidate(request)
            && let Some(policy) = &self.arm64_services.memory
        {
            return policy.endian;
        }
        super::aarch64_memory::guest_data_endian(request, self.arm64_services.ordered_simd_memory())
    }

    #[cfg(feature = "arm64-guest")]
    fn supports_unprivileged_atomics(&self) -> bool {
        self.arm64_services.unprivileged.is_some()
    }

    #[cfg(feature = "arm64-guest")]
    fn supports_unprivileged_exclusives(&self) -> bool {
        self.arm64_services.unprivileged.is_some()
    }

    #[cfg(feature = "arm64-guest")]
    fn preflight_reservation_clear(
        &self,
        reservation: ReservationId,
    ) -> Result<(), EnvironmentError> {
        // A64 instructions can clear the local monitor even when the guest
        // has not enabled the separate unprivileged exclusive access service.
        if reservation == ReservationId(0)
            && (self.arm64_bindings.is_some() || self.supports_unprivileged_exclusives())
        {
            Ok(())
        } else {
            Err(EnvironmentError::unsupported(
                "reservation clear",
                "the A64 local monitor is unavailable",
            ))
        }
    }

    #[cfg(feature = "arm64-guest")]
    fn clear_reservation(&mut self, reservation: ReservationId) -> Result<(), EnvironmentError> {
        self.preflight_reservation_clear(reservation)?;
        self.arm64_exclusive_mark = None;
        Ok(())
    }

    #[cfg(feature = "arm64-guest")]
    fn load_unprivileged_exclusive(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let kind = MemoryAccessKind::Load;
        let permission = self.exclusive_context(address, request, kind)?;
        let backing = self.exclusive_backing(permission, address.low_u64(), request, kind)?;
        let plain = Self::flat_exclusive_backing(request);
        let value = self.read_translated_flat_memory(&backing, &plain)?;
        self.arm64_exclusive_mark = Some(super::aarch64_memory::ExclusiveMark {
            logical: address.low_u64(),
            backing: backing.low_u64(),
            bytes: request.data_width_bits / 8,
        });
        Ok(value)
    }

    #[cfg(feature = "arm64-guest")]
    fn store_unprivileged_exclusive(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<ExclusiveStoreEffect, EnvironmentError> {
        use super::aarch64_memory::{ExclusiveAddressMatch, ExclusiveMark};
        let kind = MemoryAccessKind::Store;
        let permission = self.exclusive_context(address, request, kind)?;
        if value.bits() != request.data_width_bits {
            return Err(EnvironmentError::failure(
                "AArch64 unprivileged store-exclusive",
                "invalid value width",
            ));
        }
        let logical = address.low_u64();
        let policy = self.arm64_exclusive_policy;
        let mark = self.arm64_exclusive_mark;
        let known_miss = mark.is_none_or(|mark| {
            policy.address_match == ExclusiveAddressMatch::VirtualAndPhysical
                && (mark.logical != logical || mark.bytes != request.data_width_bits / 8)
        });
        if known_miss && !policy.faults_before_reservation {
            self.arm64_exclusive_mark = None;
            return Ok(ExclusiveStoreEffect::Failed);
        }
        let backing = self.exclusive_backing(permission, logical, request, kind)?;
        let attempted = ExclusiveMark {
            logical,
            backing: backing.low_u64(),
            bytes: request.data_width_bits / 8,
        };
        let effect = if mark.is_some_and(|mark| mark.matches(attempted, policy)) {
            let previous =
                self.store_memory(&backing, value, &Self::flat_exclusive_backing(request))?;
            ExclusiveStoreEffect::Stored { previous }
        } else {
            ExclusiveStoreEffect::Failed
        };
        self.arm64_exclusive_mark = None;
        Ok(effect)
    }

    #[cfg(feature = "arm64-guest")]
    fn unprivileged_atomic_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        descriptor: MemoryEventDescriptor,
        operation: AtomicMemoryOperation<&BitVector>,
    ) -> Result<AtomicMemoryEffect, EnvironmentError> {
        use architectura_core::{
            AtomicAccess, AtomicDomain, AtomicInterleaving, AtomicScope, AtomicUnit,
            MemoryAccessClass, MemoryOrdering, MemoryPrivilegePolicy,
        };
        let invalid =
            || EnvironmentError::failure("AArch64 unprivileged atomic memory", "incorrect request");
        let policy = self.arm64_services.unprivileged.ok_or_else(|| {
            EnvironmentError::unsupported(
                "AArch64 unprivileged atomic memory",
                "missing Normal memory permission adapter",
            )
        })?;
        let bits = request.data_width_bits;
        if !matches!(bits, 32 | 64 | 128)
            || request.address_space != AddrSpace::Data
            || request.class != MemoryAccessClass::NormalData
            || request.privilege != MemoryPrivilegePolicy::Unprivileged
            || request.address_width_bits != 64
            || request.reservation != ReservationAction::None
            || !matches!(
                request.ordering,
                MemoryOrdering::Relaxed
                    | MemoryOrdering::Acquire
                    | MemoryOrdering::Release
                    | MemoryOrdering::AcquireRelease
            )
            || !matches!(
                request.atomicity,
                Atomicity::Atomic(AtomicAccess {
                    unit: AtomicUnit::Access,
                    scope: AtomicScope::System,
                    domain: AtomicDomain::FullSystem,
                    interleaving: AtomicInterleaving::EventIndivisible,
                    group: None,
                })
            )
        {
            return Err(invalid());
        }
        validate_concrete_address(address, request)?;
        let address = address.low_u64();
        super::aarch64_memory::check_unprivileged_atomic_alignment(
            self.arm64_pair_memory,
            policy,
            address,
            bits,
            MemoryAccessKind::Store,
        )?;
        let backing = super::aarch64_memory::translate_unprivileged_access(
            policy,
            address,
            bits,
            MemoryAccessKind::Store,
            true,
        )?;
        let mut plain = Self::flat_pair_backing(request);
        plain.privilege = MemoryPrivilegePolicy::Current;
        let observed = self.read_translated_flat_memory(&backing, &plain)?;
        let written = match operation {
            AtomicMemoryOperation::ReadModifyWrite { op, value } => {
                if bits == 128 || value.bits() != bits {
                    return Err(invalid());
                }
                let result = match op {
                    AtomicOp::Xchg => Ok(value.clone()),
                    AtomicOp::Add => evaluate_binop(BinOp::Add, &observed, value),
                    AtomicOp::Or => evaluate_binop(BinOp::Or, &observed, value),
                    AtomicOp::Clr => super::evaluate_unop(architectura_core::UnOp::Not, value)
                        .and_then(|mask| evaluate_binop(BinOp::And, &observed, &mask)),
                    _ => return Err(invalid()),
                };
                Some(result.map_err(|error| {
                    EnvironmentError::failure(
                        "AArch64 unprivileged atomic memory",
                        error.to_string(),
                    )
                })?)
            }
            AtomicMemoryOperation::CompareExchange { expected, desired } => {
                if bits == 32 || expected.bits() != bits || desired.bits() != bits {
                    return Err(invalid());
                }
                if *expected == observed {
                    Some(desired.clone())
                } else {
                    (descriptor.writeback_on_failure || self.arm64_failed_cas_writes_old_value)
                        .then(|| observed.clone())
                }
            }
        };
        if let Some(value) = &written {
            self.store_memory(&backing, value, &plain)?;
        } else if self.arm64_exclusive_policy.invalidate_on_local_store {
            // AArch64 permits invalidation even on a failed compare with no write.
            self.notify_arm64_external_exclusive_write(backing.low_u64(), bits / 8);
        }
        Ok(AtomicMemoryEffect { observed, written })
    }

    #[cfg(feature = "arm64-semantics")]
    fn preflight_guest_atomicity(
        &self,
        policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        if crate::arm64::pair_memory::PairMemoryPolicy::recognizes(policy) {
            Ok(())
        } else {
            Err(EnvironmentError::unsupported(
                "guest atomicity policy",
                "this environment resolves A64 register pairs and ordered transfers",
            ))
        }
    }

    #[cfg(feature = "arm64-semantics")]
    fn memory_store_progress_bound(
        &self,
        address: &BitVector,
        _value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        #[cfg(feature = "arm64-guest")]
        if let Some(plan) = self
            .arm64_asimd_plan(address, request, MemoryAccessKind::Store)?
            .filter(|plan| plan.is_split())
        {
            return Ok(Some(plan.unit_count()));
        }
        Ok(self
            .arm64_pair_plan(address, request, MemoryAccessKind::Store)?
            .map(|plan| plan.unit_count()))
    }

    #[cfg(feature = "arm64-semantics")]
    fn store_memory_progress(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<crate::reference::MemoryStoreProgress, EnvironmentError> {
        self.store_memory_progress_observed(
            address,
            value,
            request,
            &mut MemoryObservations::default(),
        )
    }

    #[cfg(feature = "arm64-semantics")]
    fn store_memory_progress_observed(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
        _observations: &mut MemoryObservations,
    ) -> Result<crate::reference::MemoryStoreProgress, EnvironmentError> {
        #[cfg(feature = "arm64-guest")]
        if let Some(plan) = self
            .arm64_asimd_plan(address, request, MemoryAccessKind::Store)?
            .filter(|plan| plan.is_split())
        {
            validate_concrete_memory_request(request, self.sequential_atomic_accesses)?;
            validate_concrete_address(address, request)?;
            if value.bits() != request.data_width_bits {
                return Err(EnvironmentError::failure(
                    "memory write",
                    "value width differs from the request",
                ));
            }
            let (pending, fault) =
                self.prepare_arm64_asimd_store(value, request, plan, _observations)?;
            let writes =
                self.commit_arm64_asimd_store(pending, request.address_space, _observations);
            return Ok(crate::reference::MemoryStoreProgress { writes, fault });
        }
        let plan = self
            .arm64_pair_plan(address, request, MemoryAccessKind::Store)?
            .ok_or_else(|| EnvironmentError::unsupported("store progress", "unsupported policy"))?;
        if value.bits() != request.data_width_bits {
            return Err(EnvironmentError::failure(
                "memory write",
                "value width differs from the request",
            ));
        }
        #[cfg(feature = "arm64-guest")]
        if super::aarch64_memory::is_unprivileged_pair(request) {
            return self.store_unprivileged_pair(address.low_u64(), value, request, plan);
        }
        let space = AddressSpaceKey::from_space(request.address_space)?;
        let keys = memory_keys(space, address, usize::from(request.data_width_bits / 8))?;
        let writes = plan
            .units()
            .map(|(offset, bytes)| {
                let cells = &keys[usize::from(offset)..usize::from(offset + bytes)];
                let previous: Option<Vec<_>> = cells
                    .iter()
                    .map(|key| self.memory.get(key).copied())
                    .collect();
                Ok(crate::reference::MemoryWriteFragment {
                    offset_bytes: offset,
                    width_bits: bytes * 8,
                    previous: previous
                        .map(|old| bytes_to_value(&old, request.endian, bytes * 8))
                        .transpose()?,
                    aarch64_asimd_access: None,
                })
            })
            .collect::<Result<Vec<_>, EnvironmentError>>()?;
        self.store_memory(address, value, &Self::flat_pair_backing(request))?;
        Ok(crate::reference::MemoryStoreProgress {
            writes,
            fault: None,
        })
    }

    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.load_memory_observed(address, request, &mut MemoryObservations::default())
    }

    fn load_memory_observed(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        _observations: &mut MemoryObservations,
    ) -> Result<BitVector, EnvironmentError> {
        #[cfg(feature = "arm64-guest")]
        if let Some((walk, level)) = self.arm64_stage1_load_walk
            && Self::arm64_stage1_load_candidate(request)
        {
            return self.load_arm64_stage1(address, request, walk, level, _observations);
        }
        #[cfg(feature = "arm64-guest")]
        if let Some((address, request)) = super::aarch64_memory::unprivileged_backing(
            address,
            request,
            MemoryAccessKind::Load,
            self.arm64_services.ordered_simd_memory(),
        )? {
            return self.read_translated_flat_memory(&address, &request);
        }
        #[cfg(feature = "arm64-semantics")]
        if let Some(_plan) = self.arm64_pair_plan(address, request, MemoryAccessKind::Load)? {
            #[cfg(feature = "arm64-guest")]
            if super::aarch64_memory::is_unprivileged_pair(request) {
                return self.load_unprivileged_pair(address.low_u64(), request, _plan);
            }
            return self.read_translated_flat_memory(address, &Self::flat_pair_backing(request));
        }
        validate_concrete_memory_request(request, self.sequential_atomic_accesses)?;
        validate_concrete_address(address, request)?;
        #[cfg(feature = "arm64-guest")]
        let backing = {
            let plan = self.arm64_asimd_plan(address, request, MemoryAccessKind::Load)?;
            if let Some(plan) = plan.filter(|plan| plan.is_split()) {
                return self.load_arm64_asimd_split(request, plan, _observations);
            }
            self.admit_arm64_asimd_access(
                address,
                request,
                MemoryAccessKind::Load,
                plan.and_then(|plan| plan.units().next()),
                false,
                _observations,
            )?
        };
        #[cfg(feature = "arm64-guest")]
        let address = backing
            .as_ref()
            .map_or(address, |admission| &admission.backing);
        let result = self.read_flat_memory(address, request)?;
        #[cfg(feature = "arm64-guest")]
        if let Some(admission) = backing {
            _observations.record(super::Aarch64AsimdObservation::Data {
                unit: admission.unit,
                width_bits: request.data_width_bits,
            });
            if let Some(fault) = admission.asynchronous_fault {
                self.arm64_asimd_tag_faults.accumulate(fault);
            }
        }
        Ok(result)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.store_memory_observed(address, value, request, &mut MemoryObservations::default())
    }

    fn store_memory_observed(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
        _observations: &mut MemoryObservations,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        #[cfg(feature = "arm64-guest")]
        if let Some((address, request)) = super::aarch64_memory::unprivileged_backing(
            address,
            request,
            MemoryAccessKind::Store,
            self.arm64_services.ordered_simd_memory(),
        )? {
            return self.store_memory_observed(&address, value, &request, _observations);
        }
        #[cfg(feature = "arm64-semantics")]
        if self
            .arm64_pair_plan(address, request, MemoryAccessKind::Store)?
            .is_some()
        {
            return self.store_memory_observed(
                address,
                value,
                &Self::flat_pair_backing(request),
                _observations,
            );
        }
        validate_concrete_memory_request(request, self.sequential_atomic_accesses)?;
        validate_concrete_address(address, request)?;
        if value.bits() != request.data_width_bits {
            return Err(EnvironmentError::failure(
                "memory write",
                "value width differs from the request",
            ));
        }
        #[cfg(feature = "arm64-guest")]
        let backing = {
            let plan = self.arm64_asimd_plan(address, request, MemoryAccessKind::Store)?;
            if let Some(plan) = plan.filter(|plan| plan.is_split()) {
                let (pending, fault) =
                    self.prepare_arm64_asimd_store(value, request, plan, _observations)?;
                if let Some(fault) = fault {
                    return Err(fault);
                }
                let previous: Option<Vec<_>> = pending
                    .iter()
                    .map(|byte| {
                        byte.fragment
                            .previous
                            .as_ref()
                            .map(|value| value.low_u64() as u8)
                    })
                    .collect();
                let previous = previous
                    .map(|bytes| bytes_to_value(&bytes, request.endian, request.data_width_bits))
                    .transpose()?;
                self.commit_arm64_asimd_store(pending, request.address_space, _observations);
                return Ok(previous);
            }
            self.admit_arm64_asimd_access(
                address,
                request,
                MemoryAccessKind::Store,
                plan.and_then(|plan| plan.units().next()),
                false,
                _observations,
            )?
        };
        #[cfg(feature = "arm64-guest")]
        let address = backing
            .as_ref()
            .map_or(address, |admission| &admission.backing);
        let space = AddressSpaceKey::from_space(request.address_space)?;
        let byte_count = usize::from(request.data_width_bits / 8);
        let keys = memory_keys(space, address, byte_count)?;
        let previous_bytes: Option<Vec<u8>> = keys
            .iter()
            .map(|key| self.memory.get(key).copied())
            .collect();
        let mut writes = Vec::with_capacity(byte_count);
        for (memory_index, key) in keys.into_iter().enumerate() {
            let value_index = byte_value_index(request.endian, byte_count, memory_index)?;
            let byte = value
                .extract_range((value_index * 8) as u32, 8)
                .map_err(|error| EnvironmentError::failure("memory write", error.to_string()))?
                .low_u64() as u8;
            writes.push((key, byte));
        }
        let previous = previous_bytes
            .map(|bytes| bytes_to_value(&bytes, request.endian, request.data_width_bits))
            .transpose()?;
        for (key, byte) in writes {
            self.memory.insert(key, byte);
        }
        #[cfg(feature = "arm64-guest")]
        if self.arm64_exclusive_policy.invalidate_on_local_store
            && request.address_space == AddrSpace::Data
            && address.bits() == 64
        {
            self.notify_arm64_external_exclusive_write(
                address.low_u64(),
                request.data_width_bits / 8,
            );
        }
        #[cfg(feature = "arm64-guest")]
        if let Some(admission) = backing {
            _observations.record(super::Aarch64AsimdObservation::Data {
                unit: admission.unit,
                width_bits: request.data_width_bits,
            });
            if let Some(fault) = admission.asynchronous_fault {
                self.arm64_asimd_tag_faults.accumulate(fault);
            }
        }
        Ok(previous)
    }

    /// Every exact byte cell is writable: a probe is permitted whenever the
    /// equivalent store's request and address are valid.
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        #[cfg(feature = "arm64-guest")]
        if let Some((address, request)) = super::aarch64_memory::unprivileged_backing(
            address,
            request,
            MemoryAccessKind::Store,
            self.arm64_services.ordered_simd_memory(),
        )? {
            return self.probe_store_memory(&address, &request);
        }
        #[cfg(feature = "arm64-semantics")]
        if self
            .arm64_pair_plan(address, request, MemoryAccessKind::Store)?
            .is_some()
        {
            return self.probe_store_memory(address, &Self::flat_pair_backing(request));
        }
        validate_concrete_memory_request(request, self.sequential_atomic_accesses)?;
        validate_concrete_address(address, request)?;
        #[cfg(feature = "arm64-guest")]
        let backing = {
            let plan = self.arm64_asimd_plan(address, request, MemoryAccessKind::Store)?;
            if let Some(plan) = plan.filter(|plan| plan.is_split()) {
                for unit in plan.units() {
                    self.admit_arm64_asimd_byte(
                        request,
                        MemoryAccessKind::Store,
                        unit,
                        &mut MemoryObservations::default(),
                    )?;
                }
                return Ok(());
            }
            self.admit_arm64_asimd_access(
                address,
                request,
                MemoryAccessKind::Store,
                plan.and_then(|plan| plan.units().next()),
                false,
                &mut MemoryObservations::default(),
            )?
        };
        #[cfg(feature = "arm64-guest")]
        let address = backing
            .as_ref()
            .map_or(address, |admission| &admission.backing);
        let space = AddressSpaceKey::from_space(request.address_space)?;
        memory_keys(space, address, usize::from(request.data_width_bits / 8)).map(|_| ())
    }
}

impl ConcreteEnvironment {
    #[cfg(feature = "arm64-semantics")]
    fn read_translated_flat_memory(
        &self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        validate_concrete_memory_request(request, self.sequential_atomic_accesses)?;
        validate_concrete_address(address, request)?;
        self.read_flat_memory(address, request)
    }

    fn read_flat_memory(
        &self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let space = AddressSpaceKey::from_space(request.address_space)?;
        let byte_count = usize::from(request.data_width_bits / 8);
        let keys = memory_keys(space, address, byte_count)?;
        let bytes = keys
            .iter()
            .map(|key| self.memory.get(key).copied())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                EnvironmentError::unsupported("memory read", "exact byte cell is uninitialized")
            })?;
        bytes_to_value(&bytes, request.endian, request.data_width_bits)
    }
}

#[cfg(feature = "arm64-guest")]
impl ConcreteEnvironment {
    fn arm64_stage1_load_candidate(request: &MemoryAccessRequest) -> bool {
        use architectura_core::{MemoryAccessClass, MemoryPrivilegePolicy};
        request.address_space == AddrSpace::Data
            && request.class == MemoryAccessClass::NormalData
            && request.privilege == MemoryPrivilegePolicy::Current
            && request.address_width_bits == 64
            && matches!(request.data_width_bits, 8 | 16 | 32 | 64)
            && request.atomicity == Atomicity::NonAtomic
            && request.aarch64_asimd_access.is_none()
    }

    fn load_arm64_stage1(
        &self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        walk: super::aarch64_walk::Stage1Walk,
        level: super::aarch64_walk::Stage1AccessLevel,
        observations: &mut MemoryObservations,
    ) -> Result<BitVector, EnvironmentError> {
        use super::aarch64_walk::{Stage1Access, Stage1Fault, Stage1WalkError};
        use architectura_core::{FaultClass, FaultKind, FaultTrigger};

        validate_concrete_memory_request(request, self.sequential_atomic_accesses)?;
        validate_concrete_address(address, request)?;
        let va = address.low_u64();
        if !va.is_multiple_of(u64::from(request.data_width_bits / 8)) {
            return Err(EnvironmentError::unsupported(
                "AArch64 stage-1 load",
                "the resolved scalar walk requires natural alignment",
            ));
        }
        let trace = walk.translate(va, Stage1Access::Read(level), |pa| {
            let mut bytes = [0; 8];
            for (offset, byte) in bytes.iter_mut().enumerate() {
                let bit_address = BitVector::from_u64(pa + offset as u64, 64).unwrap();
                *byte = self.memory_byte(AddrSpace::Data, &bit_address)?;
            }
            Some(bytes)
        });
        let result = trace.outcome;
        observations.record_translation(trace);
        let translation = result.map_err(|error| match error {
            Stage1WalkError::Fault(fault) => {
                let name = match fault {
                    Stage1Fault::AddressSize { .. } => "aarch64.stage1.address_size",
                    Stage1Fault::Translation { .. } => "aarch64.stage1.translation",
                    Stage1Fault::AccessFlag { .. } => "aarch64.stage1.access_flag",
                    Stage1Fault::Permission { .. } => "aarch64.stage1.permission",
                };
                EnvironmentError::architectural_memory_fault(
                    FaultKind::new(name, FaultTrigger::Page, FaultClass::Fault),
                    MemoryAccessKind::Load,
                    1,
                )
            }
            other => EnvironmentError::unsupported("AArch64 stage-1 load", format!("{other:?}")),
        })?;
        let backing = BitVector::from_u64(translation.physical_address, 64).unwrap();
        self.read_flat_memory(&backing, request)
    }
}

#[cfg(feature = "arm64-semantics")]
impl ConcreteEnvironment {
    fn flat_pair_backing(request: &MemoryAccessRequest) -> MemoryAccessRequest {
        // The compound request retains its order and atomicity in the
        // execution record. The backing byte map has only one observer.
        let mut backing = request.clone();
        backing.atomicity = Atomicity::NonAtomic;
        backing.ordering = architectura_core::MemoryOrdering::Unordered;
        backing
    }

    fn arm64_pair_plan(
        &self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        access: MemoryAccessKind,
    ) -> Result<Option<crate::arm64::pair_memory::PairMemoryPlan>, EnvironmentError> {
        use crate::arm64::pair_memory::{
            PairMemoryError, PairMemoryPolicy, GPR_ORDERED, LSCP_PAIR, SIMD_ORDERED,
        };
        use architectura_core::MemoryOrdering;
        let Atomicity::GuestDefined {
            policy,
            group: None,
        } = request.atomicity
        else {
            return Ok(None);
        };
        if !PairMemoryPolicy::recognizes(policy) {
            return Ok(None);
        }
        #[cfg(feature = "arm64-guest")]
        let unprivileged = self.unprivileged_pair_policy(request)?;
        #[cfg(feature = "arm64-guest")]
        let pair_endian = request.endian == MemoryEndian::Little
            || unprivileged.is_some() && request.endian == MemoryEndian::Big;
        #[cfg(not(feature = "arm64-guest"))]
        let pair_endian = request.endian == MemoryEndian::Little;
        let compatible = match policy {
            GPR_ORDERED => {
                matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big)
                    && matches!(
                        (access, request.ordering),
                        (
                            MemoryAccessKind::Load,
                            MemoryOrdering::Acquire
                                | MemoryOrdering::AcquirePerLocation
                                | MemoryOrdering::AcquireLimitedRegion
                        ) | (
                            MemoryAccessKind::Store,
                            MemoryOrdering::Release | MemoryOrdering::ReleaseLimitedRegion
                        )
                    )
            }
            LSCP_PAIR | SIMD_ORDERED => {
                matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big)
                    && match (access, request.ordering) {
                        (MemoryAccessKind::Load, MemoryOrdering::AcquirePerLocation)
                        | (MemoryAccessKind::Store, MemoryOrdering::Release) => true,
                        (
                            MemoryAccessKind::Load,
                            MemoryOrdering::Acquire | MemoryOrdering::Relaxed,
                        ) => policy == LSCP_PAIR,
                        _ => false,
                    }
            }
            _ => pair_endian && request.ordering == MemoryOrdering::Unordered,
        };
        if request.address_space != AddrSpace::Data
            || request.address_width_bits != 64
            || !compatible
        {
            return Err(EnvironmentError::unsupported(
                "A64 flat memory access",
                "request does not match the A64 transfer policy",
            ));
        }
        validate_concrete_address(address, request)?;
        let pair_memory = self.arm64_pair_memory;
        #[cfg(feature = "arm64-guest")]
        let pair_memory = unprivileged.map_or(pair_memory, |policy| PairMemoryPolicy {
            alignment_enforced: policy.enforce_data_alignment,
            ..pair_memory
        });
        pair_memory
            .resolve(policy, address.low_u64(), request.data_width_bits)
            .map(Some)
            .map_err(|error| {
                if error == PairMemoryError::AlignmentFault {
                    let kind = architectura_core::FaultKind::new(
                        PairMemoryPolicy::alignment_fault_name(policy),
                        architectura_core::FaultTrigger::Alignment,
                        architectura_core::FaultClass::Fault,
                    );
                    EnvironmentError::architectural_memory_fault(kind, access, 1)
                } else {
                    EnvironmentError::unsupported("A64 flat memory access", format!("{error:?}"))
                }
            })
    }
}

#[cfg(feature = "arm64-guest")]
impl ConcreteEnvironment {
    fn exclusive_context(
        &self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        kind: MemoryAccessKind,
    ) -> Result<super::aarch64_memory::UnprivilegedMemoryPolicy, EnvironmentError> {
        use architectura_core::{
            AtomicAccess, AtomicDomain, AtomicScope, AtomicUnit, MemoryAccessClass, MemoryOrdering,
            MemoryPrivilegePolicy,
        };
        let (reservation, ordered) = match kind {
            MemoryAccessKind::Load => (
                ReservationAction::Establish(ReservationId(0)),
                MemoryOrdering::Acquire,
            ),
            MemoryAccessKind::Store => (
                ReservationAction::TestAndClear(ReservationId(0)),
                MemoryOrdering::Release,
            ),
        };
        if !matches!(request.data_width_bits, 32 | 64)
            || request.address_space != AddrSpace::Data
            || request.class != MemoryAccessClass::NormalData
            || request.privilege != MemoryPrivilegePolicy::Unprivileged
            || request.address_width_bits != 64
            || request.reservation != reservation
            || !(request.ordering == MemoryOrdering::Relaxed || request.ordering == ordered)
            || request.atomicity
                != Atomicity::Atomic(AtomicAccess::single(
                    AtomicUnit::Access,
                    AtomicScope::System,
                    AtomicDomain::FullSystem,
                ))
            || !matches!(request.transfer_mask, TransferMask::All)
            || !matches!(request.addressable_unit, AddressableUnitWidth::Bits(8))
            || !matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big)
        {
            return Err(EnvironmentError::failure(
                "AArch64 unprivileged exclusive transfer",
                "incorrect request",
            ));
        }
        validate_concrete_address(address, request)?;
        self.arm64_services.unprivileged.ok_or_else(|| {
            EnvironmentError::unsupported(
                "AArch64 unprivileged exclusive transfer",
                "missing Normal memory permission adapter",
            )
        })
    }

    fn flat_exclusive_backing(request: &MemoryAccessRequest) -> MemoryAccessRequest {
        let mut plain = Self::flat_pair_backing(request);
        plain.privilege = architectura_core::MemoryPrivilegePolicy::Current;
        plain.reservation = ReservationAction::None;
        plain.guard = GuardPolicy::Unconditional;
        plain
    }

    fn exclusive_backing(
        &self,
        permission: super::aarch64_memory::UnprivilegedMemoryPolicy,
        address: u64,
        request: &MemoryAccessRequest,
        kind: MemoryAccessKind,
    ) -> Result<BitVector, EnvironmentError> {
        super::aarch64_memory::check_unprivileged_atomic_alignment(
            self.arm64_pair_memory,
            permission,
            address,
            request.data_width_bits,
            kind,
        )?;
        super::aarch64_memory::translate_unprivileged(
            permission,
            address,
            request.data_width_bits,
            kind,
        )
    }

    fn unprivileged_pair_policy(
        &self,
        request: &MemoryAccessRequest,
    ) -> Result<Option<super::aarch64_memory::UnprivilegedMemoryPolicy>, EnvironmentError> {
        use architectura_core::MemoryPrivilegePolicy;
        if request.privilege == MemoryPrivilegePolicy::Current {
            return Ok(None);
        }
        self.arm64_services
            .unprivileged
            .filter(|_| super::aarch64_memory::is_unprivileged_pair(request))
            .map(Some)
            .ok_or_else(|| {
                EnvironmentError::unsupported(
                    "AArch64 unprivileged pair",
                    "missing Normal memory permission adapter",
                )
            })
    }

    fn unprivileged_pair_unit(
        request: &MemoryAccessRequest,
        offset: u16,
        bytes: u16,
    ) -> (MemoryAccessRequest, u32) {
        let mut unit = Self::flat_pair_backing(request);
        unit.privilege = architectura_core::MemoryPrivilegePolicy::Current;
        unit.data_width_bits = bytes * 8;
        let value_offset = match request.endian {
            MemoryEndian::Little => u32::from(offset) * 8,
            MemoryEndian::Big => u32::from(request.data_width_bits) - u32::from(offset + bytes) * 8,
            _ => unreachable!("checked byte order"),
        };
        (unit, value_offset)
    }

    fn load_unprivileged_pair(
        &mut self,
        address: u64,
        request: &MemoryAccessRequest,
        plan: crate::arm64::pair_memory::PairMemoryPlan,
    ) -> Result<BitVector, EnvironmentError> {
        let policy = self.unprivileged_pair_policy(request)?.unwrap();
        let mut result = BitVector::zero(request.data_width_bits).unwrap();
        for (offset, bytes) in plan.units() {
            let (unit, value_offset) = Self::unprivileged_pair_unit(request, offset, bytes);
            // CPACHECK permits unchecked increments inside a pair transfer.
            let backing = super::aarch64_memory::translate_unprivileged(
                policy,
                address.wrapping_add(u64::from(offset)),
                unit.data_width_bits,
                MemoryAccessKind::Load,
            )?;
            let value = self.read_translated_flat_memory(&backing, &unit)?;
            result = result.insert_range(value_offset, &value).unwrap();
        }
        Ok(result)
    }

    fn store_unprivileged_pair(
        &mut self,
        address: u64,
        value: &BitVector,
        request: &MemoryAccessRequest,
        plan: crate::arm64::pair_memory::PairMemoryPlan,
    ) -> Result<crate::reference::MemoryStoreProgress, EnvironmentError> {
        let policy = self.unprivileged_pair_policy(request)?.unwrap();
        let mut pending = Vec::new();
        let mut fault = None;
        // Validate the resolved prefix before mutating bytes. Adapter errors
        // abort the operation, and an architectural abort retains the prefix.
        for (offset, bytes) in plan.units() {
            let (unit, value_offset) = Self::unprivileged_pair_unit(request, offset, bytes);
            let backing = super::aarch64_memory::translate_unprivileged(
                policy,
                address.wrapping_add(u64::from(offset)),
                unit.data_width_bits,
                MemoryAccessKind::Store,
            );
            match backing {
                Ok(backing) => {
                    self.probe_store_memory(&backing, &unit)?;
                    let data = value
                        .extract_range(value_offset, unit.data_width_bits)
                        .unwrap();
                    pending.push((offset, backing, unit, data));
                }
                Err(
                    error @ EnvironmentError::ArchitecturalMemoryFault {
                        access: MemoryAccessKind::Store,
                        ..
                    },
                ) => {
                    fault = Some(error);
                    break;
                }
                Err(error) => return Err(error),
            }
        }
        let mut writes = Vec::with_capacity(pending.len());
        for (offset_bytes, backing, unit, data) in pending {
            let previous = self.store_memory(&backing, &data, &unit)?;
            writes.push(crate::reference::MemoryWriteFragment {
                offset_bytes,
                width_bits: unit.data_width_bits,
                previous,
                aarch64_asimd_access: None,
            });
        }
        Ok(crate::reference::MemoryStoreProgress { writes, fault })
    }
}

impl ChoiceEnvironment for ConcreteEnvironment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let from_limbs = |limbs: &[u64]| {
            BitVector::from_limbs(spec.request.bits, limbs)
                .map_err(|error| EnvironmentError::failure("choice", error.to_string()))
        };
        match spec.request.domain {
            ChoiceDomainRef::Any => BitVector::zero(spec.request.bits)
                .map_err(|error| EnvironmentError::failure("choice", error.to_string())),
            ChoiceDomainRef::Masked { known_one, .. } => from_limbs(known_one),
            ChoiceDomainRef::UnsignedRange { min, .. } => from_limbs(min),
            ChoiceDomainRef::Finite(values) => {
                let mut minimum = None;
                for value in values {
                    let candidate = from_limbs(value.limbs)?;
                    if minimum.as_ref().is_none_or(|current| candidate < *current) {
                        minimum = Some(candidate);
                    }
                }
                minimum.ok_or_else(|| {
                    EnvironmentError::failure("choice", "finite choice domain is empty")
                })
            }
            _ => Err(EnvironmentError::unsupported(
                "choice",
                "unknown choice-domain variant",
            )),
        }
    }
}

impl OpaqueEnvironment for ConcreteEnvironment {
    #[cfg(feature = "arm64-guest")]
    fn opaque_memory_trace_bound(&self, invocation: OpaqueInvocation<'_>) -> Option<usize> {
        self.arm64_bindings.as_ref()?;
        self.arm64_services.memory_trace_bound(invocation)
    }

    #[cfg(feature = "arm64-guest")]
    fn invoke_opaque_observed(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<ObservedOpaqueResult, EnvironmentError> {
        if self.opaque_memory_trace_bound(invocation).is_some()
            && let Some(bindings) = self.arm64_bindings.clone()
        {
            let mut services = std::mem::take(&mut self.arm64_services);
            let result = services.invoke_observed(self, &bindings, invocation);
            self.arm64_services = services;
            if let Some(report) = result? {
                return Ok(report);
            }
        }
        self.invoke_opaque_with_effects(invocation).map(Into::into)
    }

    #[cfg(feature = "arm64-semantics")]
    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        #[cfg(feature = "arm64-guest")]
        if self.arm64_bindings.is_some()
            && let Some(bound) = self.arm64_services.effect_bound(invocation)
        {
            return Ok(Some(bound));
        }
        #[cfg(feature = "arm64-guest")]
        if let Some(policy) = self.arm64_gxf
            && super::aarch64_guest::gxf::owns(invocation)
        {
            return Ok(Some(
                policy.max_mutations(invocation, self.arm64_gxf_stack_banks),
            ));
        }
        #[cfg(feature = "arm64-guest")]
        if let Some(policy) = self.arm64_wkdm_t8030
            && super::aarch64_guest::apple_system::wkdm_t8030::owns(invocation)
        {
            return Ok(Some(policy.max_mutations()));
        }
        #[cfg(feature = "arm64-guest")]
        if let Some(bound) = self.arm64_services.limited_order_effect_bound(invocation) {
            return Ok(Some(bound));
        }
        #[cfg(feature = "arm64-guest")]
        if self.arm64_bindings.is_some()
            && invocation.descriptor.identity.name.starts_with("aarch64.")
            && invocation.descriptor.identity.name.ends_with(".effects")
        {
            return Ok(Some(1));
        }
        Ok(super::aarch64_memory::effect_bound(invocation))
    }
    #[cfg(feature = "arm64-semantics")]
    fn invoke_opaque_with_effects(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        #[cfg(feature = "arm64-guest")]
        if let Some(bindings) = self.arm64_bindings.clone() {
            let mut services = std::mem::take(&mut self.arm64_services);
            let result = services.invoke(self, &bindings, invocation);
            self.arm64_services = services;
            if let Some(report) = result? {
                return Ok(report);
            }
        } else if let Some(report) = self.arm64_services.invoke_limited_order(invocation)? {
            return Ok(report);
        }
        #[cfg(feature = "arm64-guest")]
        if let Some(policy) = self.arm64_gxf
            && super::aarch64_guest::gxf::owns(invocation)
        {
            return policy.invoke(self.arm64_gxf_stack_banks, self, invocation);
        }
        #[cfg(feature = "arm64-guest")]
        if let Some(policy) = self.arm64_wkdm_t8030
            && super::aarch64_guest::apple_system::wkdm_t8030::owns(invocation)
        {
            return policy.invoke(self, invocation);
        }
        #[cfg(feature = "arm64-guest")]
        let memory = self.arm64_services.ordered_simd_memory();
        #[cfg(not(feature = "arm64-guest"))]
        let memory = Default::default();
        if let Some(result) = super::aarch64_memory::invoke(self, invocation, memory, None)? {
            return Ok(result);
        }
        if self.opaque_effect_bound(invocation)?.is_none() {
            return self.invoke_opaque(invocation).map(|outputs| OpaqueResult {
                outputs,
                effects: None,
                fault: None,
            });
        }
        #[cfg(feature = "arm64-guest")]
        {
            let bindings = self.arm64_bindings.as_ref().unwrap();
            bindings.check_simd_access().map_err(|error| {
                if let Some(kind) = bindings.fault(&error) {
                    EnvironmentError::architectural_fault(kind)
                } else {
                    EnvironmentError::unsupported("AArch64 FP access", error.to_string())
                }
            })?;
            let fpcr = self
                .registers
                .get(&(crate::arm64::regmap::REG_FPCR.id, 32))
                .map_or(bindings.fpcr, |v| v.low_u64() as u32);
            let streaming = self.arm64_fp_streaming(bindings);
            let effect = crate::reference::aarch64::fp_effects(
                invocation,
                bindings.effective_fpcr_at(fpcr, streaming),
                bindings.fp_traps_suppressed(streaming) == Some(true),
                &self.arm64_fp_trace,
            )?
            .ok_or_else(|| {
                EnvironmentError::unsupported("AArch64 FP effects", "unknown trace contract")
            })?;
            self.arm64_fp_trace.clear();
            let mut effects = crate::reference::StateDelta::default();
            if let Some(fault) = effect.trap_fault() {
                return Ok(OpaqueResult {
                    outputs: Vec::new(),
                    effects: Some(effects),
                    fault: Some(fault),
                });
            }
            if effect.commit_status && effect.mask != 0 {
                let register = crate::arm64::regmap::REG_FPSR;
                let previous = Some(self.registers.get(&(register.id, 32)).cloned().ok_or_else(
                    || {
                        EnvironmentError::unsupported(
                            "AArch64 FPSR",
                            "uninitialized status register",
                        )
                    },
                )?);
                let value = BitVector::from_u64(
                    previous.as_ref().unwrap().low_u64() | u64::from(effect.mask),
                    32,
                )
                .unwrap();
                RegisterEnvironment::write_register(
                    self,
                    register,
                    &value,
                    RegisterWritePolicy::Default,
                )?;
                effects.registers.push(crate::reference::RegisterDelta {
                    register,
                    previous,
                    value,
                    policy: RegisterWritePolicy::Default,
                });
            }
            let outputs = match invocation.descriptor.outputs.as_slice() {
                [] => Vec::new(),
                [out] if out.bits == 32 => {
                    vec![BitVector::from_u64(effect.mask.into(), 32).unwrap()]
                }
                _ => {
                    return Err(EnvironmentError::unsupported(
                        "AArch64 FP effects",
                        "invalid output contract",
                    ))
                }
            };
            Ok(OpaqueResult {
                outputs,
                effects: Some(effects),
                fault: None,
            })
        }
        #[cfg(not(feature = "arm64-guest"))]
        unreachable!("no other concrete opaque effect handlers")
    }
    fn invoke_opaque(
        &mut self,
        _invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        #[cfg(feature = "arm64-guest")]
        if let Some(bindings) = &mut self.arm64_bindings {
            let invocation = _invocation;
            let args = invocation
                .arguments
                .iter()
                .map(|value| {
                    if value.bits() <= 64 {
                        Ok(value.low_u64())
                    } else {
                        Err(EnvironmentError::unsupported(
                            "AArch64 scalar binding",
                            "argument exceeds 64 bits",
                        ))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            // SM is explicit storage and may change between instructions.
            if let Some(sm) = self
                .registers
                .get(&(crate::arm64::regmap::REG_STREAMING.id, 1))
            {
                bindings.scalable.streaming = sm.low_u64() == 1;
            }
            let result = bindings
                .invoke(invocation.descriptor, &args)
                .map_err(|error| {
                    if let Some(kind) = bindings.fault(&error) {
                        EnvironmentError::architectural_fault(kind)
                    } else {
                        EnvironmentError::unsupported("AArch64 guest binding", error.to_string())
                    }
                })?;
            if let Some(values) = result {
                return values
                    .into_iter()
                    .zip(&invocation.descriptor.outputs)
                    .map(|(value, output)| {
                        BitVector::from_u64(value, output.bits).map_err(|error| {
                            EnvironmentError::unsupported(
                                "AArch64 binding result",
                                error.to_string(),
                            )
                        })
                    })
                    .collect();
            }
        }
        Err(EnvironmentError::unsupported(
            "opaque invocation",
            "ConcreteEnvironment requires an explicit opaque hook",
        ))
    }
}

impl FloatingPointEnvironment for ConcreteEnvironment {
    #[cfg(feature = "arm64-guest")]
    fn begin_fp_instruction(&mut self) {
        self.arm64_fp_trace.clear();
        self.arm64_services.begin_instruction();
    }
    #[cfg(feature = "arm64-guest")]
    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        let bindings = self.arm64_bindings.as_ref().ok_or_else(|| {
            EnvironmentError::unsupported("floating point", "no AArch64 guest policy")
        })?;
        let fpcr = self
            .registers
            .get(&(crate::arm64::regmap::REG_FPCR.id, 32))
            .map_or(bindings.fpcr, |value| value.low_u64() as u32);
        let result = crate::reference::aarch64::evaluate_fp(
            request,
            bindings.effective_fpcr_at(fpcr, self.arm64_fp_streaming(bindings)),
        )?;
        self.arm64_fp_trace.push((request.clone(), result.1));
        Ok(result)
    }
    fn evaluate_fp(
        &mut self,
        _request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        #[cfg(feature = "arm64-guest")]
        if self.arm64_bindings.is_some() {
            return self
                .evaluate_fp_with_status(_request)
                .map(|answer| answer.0);
        }
        Err(EnvironmentError::unsupported(
            "floating point",
            "ConcreteEnvironment requires an explicit FP hook",
        ))
    }
}

fn validate_concrete_memory_request(
    request: &MemoryAccessRequest,
    sequential_atomic_accesses: bool,
) -> Result<(), EnvironmentError> {
    request
        .validate()
        .map_err(|error| EnvironmentError::failure("memory contract", error.to_string()))?;
    if request.privilege != architectura_core::MemoryPrivilegePolicy::Current {
        return Err(EnvironmentError::unsupported(
            "memory privilege",
            "unprivileged or unknown access policies require a guest permission adapter",
        ));
    }
    if request.ordering.is_limited_region() {
        return Err(EnvironmentError::unsupported(
            "limited-region ordering",
            "LORegion configuration and physical-address selection require a guest adapter",
        ));
    }
    if let Atomicity::GuestDefined { policy, .. } = request.atomicity {
        return Err(EnvironmentError::unsupported(
            "guest atomicity",
            format!("policy {policy:?} requires guest state and memory attributes; sequential atomic mode cannot resolve it"),
        ));
    }
    if !matches!(request.addressable_unit, AddressableUnitWidth::Bits(8)) {
        return Err(EnvironmentError::unsupported(
            "memory contract",
            "ConcreteEnvironment supports only eight-bit addressable units",
        ));
    }
    if !matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big) {
        return Err(EnvironmentError::unsupported(
            "memory contract",
            "ConcreteEnvironment requires known byte order",
        ));
    }
    let supported_atomicity = matches!(request.atomicity, Atomicity::NonAtomic)
        || ((sequential_atomic_accesses
            || request.class == architectura_core::MemoryAccessClass::PageTable)
            && matches!(
                request.atomicity,
                Atomicity::Atomic(architectura_core::AtomicAccess {
                    unit: architectura_core::AtomicUnit::Access,
                    scope: architectura_core::AtomicScope::System,
                    domain,
                    group: None,
                    interleaving: architectura_core::AtomicInterleaving::EventIndivisible,
                }) if domain == architectura_core::AtomicDomain::FullSystem
                    || sequential_atomic_accesses && matches!(domain,
                        architectura_core::AtomicDomain::InnerShareable
                            | architectura_core::AtomicDomain::OuterShareable)
            ));
    if !matches!(request.transfer_mask, TransferMask::All)
        || !matches!(request.guard, GuardPolicy::Unconditional)
        || !supported_atomicity
        || !matches!(request.reservation, ReservationAction::None)
    {
        return Err(EnvironmentError::unsupported(
            "memory contract",
            "masked, predicated, atomic, and reservation events need explicit adapters",
        ));
    }
    Ok(())
}

fn validate_concrete_address(
    address: &BitVector,
    request: &MemoryAccessRequest,
) -> Result<(), EnvironmentError> {
    if address.bits() == request.address_width_bits {
        Ok(())
    } else {
        Err(EnvironmentError::failure(
            "memory address",
            "address width differs from the request",
        ))
    }
}

fn memory_keys(
    space: AddressSpaceKey,
    base: &BitVector,
    count: usize,
) -> Result<Vec<(AddressSpaceKey, BitVector)>, EnvironmentError> {
    let mut keys = Vec::with_capacity(count);
    for offset in 0..count {
        let offset = BitVector::from_u64(offset as u64, base.bits())
            .map_err(|error| EnvironmentError::failure("memory address", error.to_string()))?;
        let address = evaluate_binop(BinOp::Add, base, &offset)
            .map_err(|error| EnvironmentError::failure("memory address", error.to_string()))?;
        keys.push((space, address));
    }
    Ok(keys)
}

fn byte_value_index(
    endian: MemoryEndian,
    byte_count: usize,
    memory_index: usize,
) -> Result<usize, EnvironmentError> {
    match endian {
        MemoryEndian::Little => Ok(memory_index),
        MemoryEndian::Big => Ok(byte_count - 1 - memory_index),
        _ => Err(EnvironmentError::unsupported(
            "memory contract",
            "unknown byte order",
        )),
    }
}

fn bytes_to_value(
    bytes: &[u8],
    endian: MemoryEndian,
    bits: u16,
) -> Result<BitVector, EnvironmentError> {
    let mut value = BitVector::zero(bits)
        .map_err(|error| EnvironmentError::failure("memory value", error.to_string()))?;
    for (memory_index, &byte) in bytes.iter().enumerate() {
        let value_index = byte_value_index(endian, bytes.len(), memory_index)?;
        let byte = BitVector::from_u64(u64::from(byte), 8)
            .map_err(|error| EnvironmentError::failure("memory value", error.to_string()))?;
        value = value
            .insert_range((value_index * 8) as u32, &byte)
            .map_err(|error| EnvironmentError::failure("memory value", error.to_string()))?;
    }
    Ok(value)
}

#[cfg(test)]
mod concrete_tests {
    use architectura_core::{
        ChoiceDomain, ChoiceId, ChoiceKind, ChoiceScope, ChoiceTemplate, MemoryEndian,
    };

    use super::*;

    #[test]
    fn unsupported_environment_never_fabricates_external_state() {
        let mut environment = UnsupportedEnvironment;
        let register = RegisterDesc::physical(0, 0, 64);
        assert!(matches!(
            environment.read_register(register),
            Err(EnvironmentError::Unsupported {
                surface: "register read",
                ..
            })
        ));
    }

    #[test]
    fn concrete_register_cells_do_not_guess_subregister_aliases() {
        let mut environment = ConcreteEnvironment::new();
        let parent = RegisterDesc::physical(3, 1, 64);
        let narrow = parent.resize(32);
        environment
            .set_register(parent, BitVector::from_u64(u64::MAX, 64).unwrap())
            .unwrap();
        assert!(matches!(
            environment.read_register(narrow),
            Err(EnvironmentError::Unsupported { .. })
        ));
        environment
            .write_register(
                narrow,
                &BitVector::from_u64(7, 32).unwrap(),
                RegisterWritePolicy::Default,
            )
            .unwrap();
        assert_eq!(
            environment.read_register(parent).unwrap(),
            BitVector::ones(64).unwrap()
        );
    }

    #[test]
    fn concrete_memory_is_exact_endian_aware_and_wraps_address_width() {
        let mut environment = ConcreteEnvironment::new();
        let base = BitVector::from_u64(0xff, 8).unwrap();
        environment
            .initialize_memory_bytes(AddrSpace::Data, &base, &[0x11, 0x22])
            .unwrap();
        assert_eq!(
            environment.memory_byte(AddrSpace::Data, &BitVector::from_u64(0, 8).unwrap()),
            Some(0x22)
        );

        let little = MemoryAccessRequest::new(AddrSpace::Data, 8, 16, 8, MemoryEndian::Little);
        assert_eq!(
            environment.load_memory(&base, &little).unwrap().low_u64(),
            0x2211
        );
        let big = MemoryAccessRequest::new(AddrSpace::Data, 8, 16, 8, MemoryEndian::Big);
        assert_eq!(
            environment.load_memory(&base, &big).unwrap().low_u64(),
            0x1122
        );
    }

    #[test]
    fn sequential_atomic_accesses_are_opt_in_and_keep_other_boundaries() {
        use architectura_core::{
            AtomicAccess, AtomicDomain, AtomicGroupId, AtomicGroupMembership, AtomicInterleaving,
            AtomicScope, AtomicUnit, MemoryOrdering,
        };
        let base = BitVector::from_u64(0x4000, 64).unwrap();
        let mut environment = ConcreteEnvironment::new();
        environment
            .initialize_memory_bytes(AddrSpace::Data, &base, &[0xff])
            .unwrap();
        let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
        request.ordering = MemoryOrdering::Acquire;
        request.atomicity = Atomicity::Atomic(AtomicAccess::single(
            AtomicUnit::Access,
            AtomicScope::System,
            AtomicDomain::FullSystem,
        ));
        assert!(matches!(
            environment.load_memory(&base, &request),
            Err(EnvironmentError::Unsupported {
                surface: "memory contract",
                ..
            })
        ));
        let mut environment = environment.with_sequential_atomic_accesses();
        assert_eq!(
            environment.load_memory(&base, &request).unwrap().low_u64(),
            0xff
        );
        let plain_atomic = request.clone();
        if let Atomicity::Atomic(ref mut access) = request.atomicity {
            access.group = Some(AtomicGroupMembership {
                group: AtomicGroupId(1),
                member_index: 0,
                member_count: 2,
            });
            access.interleaving = AtomicInterleaving::MembersMayInterleave;
        }
        assert!(matches!(
            environment.load_memory(&base, &request),
            Err(EnvironmentError::Unsupported { .. })
        ));
        let mut request = plain_atomic;
        request.ordering = MemoryOrdering::Release;
        environment
            .store_memory(&base, &BitVector::from_u64(0x81, 8).unwrap(), &request)
            .unwrap();
        assert_eq!(environment.memory_byte(AddrSpace::Data, &base), Some(0x81));
        request.reservation = ReservationAction::Establish(architectura_core::ReservationId(0));
        assert!(environment.load_memory(&base, &request).is_err());
    }

    #[test]
    fn guest_atomicity_is_rejected_before_access_even_in_sequential_atomic_mode() {
        use architectura_core::{
            Architecture, AtomicGroupId, AtomicGroupMembership, GuestAtomicityPolicy,
            MemoryOrdering,
        };
        let address = BitVector::from_u64(0x4000, 64).unwrap();
        let value = BitVector::from_u64(0xab, 8).unwrap();
        for sequential in [false, true] {
            let environment = ConcreteEnvironment::new();
            let mut environment = if sequential {
                environment.with_sequential_atomic_accesses()
            } else {
                environment
            };
            environment
                .initialize_memory_bytes(AddrSpace::Data, &address, &[0x81])
                .unwrap();
            for group in [
                None,
                Some(AtomicGroupMembership {
                    group: AtomicGroupId(7),
                    member_index: 1,
                    member_count: 2,
                }),
            ] {
                let mut request =
                    MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
                request.atomicity = Atomicity::GuestDefined {
                    policy: GuestAtomicityPolicy::new(Architecture::ARM64, 19),
                    group,
                };
                request.ordering = MemoryOrdering::AcquirePerLocation;
                assert!(matches!(
                    environment.load_memory(&address, &request),
                    Err(EnvironmentError::Unsupported {
                        surface: "guest atomicity",
                        ..
                    })
                ));
                request.ordering = MemoryOrdering::Release;
                assert!(matches!(
                    environment.store_memory(&address, &value, &request),
                    Err(EnvironmentError::Unsupported {
                        surface: "guest atomicity",
                        ..
                    })
                ));
                assert_eq!(
                    environment.memory_byte(AddrSpace::Data, &address),
                    Some(0x81)
                );
            }
        }
    }

    #[test]
    fn guest_policy_admission_forwards_without_consuming_fault_ordinals() {
        struct AdmissionOnly(std::cell::Cell<usize>);
        impl MemoryEnvironment for AdmissionOnly {
            fn preflight_guest_atomicity(
                &self,
                policy: architectura_core::GuestAtomicityPolicy,
            ) -> Result<(), EnvironmentError> {
                if policy
                    == architectura_core::GuestAtomicityPolicy::new(
                        architectura_core::Architecture::ARM64,
                        19,
                    )
                {
                    self.0.set(self.0.get() + 1);
                    Ok(())
                } else {
                    Err(EnvironmentError::unsupported(
                        "guest atomicity policy",
                        "unknown policy",
                    ))
                }
            }
            fn load_memory(
                &mut self,
                _: &BitVector,
                _: &MemoryAccessRequest,
            ) -> Result<BitVector, EnvironmentError> {
                panic!("first access must fault before the inner hook");
            }
            fn store_memory(
                &mut self,
                _: &BitVector,
                _: &BitVector,
                _: &MemoryAccessRequest,
            ) -> Result<Option<BitVector>, EnvironmentError> {
                panic!("no store in this admission test");
            }
        }
        let mut env = FaultInjectingEnvironment::new(
            AdmissionOnly(std::cell::Cell::new(0)),
            NthMemoryFault::loads(
                NonZeroUsize::new(1).unwrap(),
                architectura_core::FaultKind::software("test.first_access"),
            ),
        );
        let policy = architectura_core::GuestAtomicityPolicy::new(
            architectura_core::Architecture::ARM64,
            19,
        );
        env.preflight_guest_atomicity(policy).unwrap();
        env.preflight_guest_atomicity(policy).unwrap();
        assert!(env
            .preflight_guest_atomicity(architectura_core::GuestAtomicityPolicy::new(
                architectura_core::Architecture::ARM64,
                20
            ))
            .is_err());
        assert_eq!(env.inner().0.get(), 2);
        assert_eq!(env.selected_accesses(), 0);
        assert!(!env.injected());
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 8, 8, MemoryEndian::Little);
        assert!(env
            .load_memory(&BitVector::from_u64(0x4000, 64).unwrap(), &request)
            .is_err());
        assert_eq!(env.selected_accesses(), 1);
        assert!(env.injected());
    }

    #[test]
    fn deterministic_choices_select_the_minimum_declared_alternative() {
        static THREE: &[u64] = &[3];
        static NINE: &[u64] = &[9];
        static VALUES: &[architectura_core::ChoiceAlternative] = &[
            architectura_core::ChoiceAlternative::new(NINE),
            architectura_core::ChoiceAlternative::new(THREE),
        ];
        let spec = ChoiceTemplate::new(
            ChoiceKind::ImplementationDefined,
            ChoiceScope::ProducedValue,
            None,
            ChoiceDomain::Finite(VALUES),
        )
        .resolve(8)
        .materialize(ChoiceId(1));
        let mut environment = ConcreteEnvironment::new();
        assert_eq!(
            environment
                .choose(spec, ChoiceContext::default())
                .unwrap()
                .low_u64(),
            3
        );
    }
}
