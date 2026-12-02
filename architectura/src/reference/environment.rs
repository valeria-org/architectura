use std::{collections::BTreeMap, num::NonZeroUsize};

use architectura_core::{
    AddrSpace, AddressableUnitWidth, Atomicity, BinOp, ChoiceContext, ChoiceDomainRef, ChoiceSpec,
    FpCmp, FpOp, FpUnOp, GuardPolicy, MemoryAccessRequest, MemoryEndian, OpaqueExecutionId,
    OpaqueIntrinsic, RegisterDesc, RegisterId, RegisterWritePolicy, ReservationAction, RoundMode,
    TransferMask,
};

use crate::reference::{
    evaluate_binop, BitVector, EnvironmentError, EvaluationError, MemoryAccessKind,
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

pub trait MemoryEnvironment {
    /// Read-only planning for stores with architecturally permitted partial
    /// completion. `None` selects the legacy, all-or-error `store_memory` hook.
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
    #[cfg(feature = "arm64-guest")]
    arm64_bindings: Option<crate::arm64::guest::Bindings>,
    #[cfg(feature = "arm64-guest")]
    arm64_fp_trace: Vec<(FloatingPointRequest, u32)>,
    #[cfg(feature = "arm64-guest")]
    arm64_services: crate::reference::aarch64_guest::State,
}

impl ConcreteEnvironment {
    pub fn new() -> Self {
        Self::default()
    }

    /// Opt into exact AArch64 numeric and resolved-policy state bindings.
    /// System/memory/exception delivery continues through an embedding guest.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_bindings(mut self, bindings: crate::arm64::guest::Bindings) -> Self {
        self.arm64_bindings = Some(bindings);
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
    /// Install explicit transition-table and atomic-oracle policies alongside
    /// memory policy. This method does not enable any architectural features.
    #[cfg(feature = "arm64-guest")]
    pub fn with_arm64_services(mut self, services: crate::reference::aarch64_guest::State) -> Self {
        self.arm64_services = services;
        self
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
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        validate_concrete_memory_request(request, self.sequential_atomic_accesses)?;
        validate_concrete_address(address, request)?;
        let space = AddressSpaceKey::from_space(request.address_space)?;
        let byte_count = usize::from(request.data_width_bits / 8);
        let keys = memory_keys(space, address, byte_count)?;
        let mut result = BitVector::zero(request.data_width_bits)
            .map_err(|error| EnvironmentError::failure("memory read", error.to_string()))?;
        for (memory_index, key) in keys.iter().enumerate() {
            let byte = self.memory.get(key).copied().ok_or_else(|| {
                EnvironmentError::unsupported("memory read", "exact byte cell is uninitialized")
            })?;
            let value_index = byte_value_index(request.endian, byte_count, memory_index)?;
            let byte = BitVector::from_u64(u64::from(byte), 8)
                .map_err(|error| EnvironmentError::failure("memory read", error.to_string()))?;
            result = result
                .insert_range((value_index * 8) as u32, &byte)
                .map_err(|error| EnvironmentError::failure("memory read", error.to_string()))?;
        }
        Ok(result)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        validate_concrete_memory_request(request, self.sequential_atomic_accesses)?;
        validate_concrete_address(address, request)?;
        if value.bits() != request.data_width_bits {
            return Err(EnvironmentError::failure(
                "memory write",
                "value width differs from the request",
            ));
        }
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
        for (key, byte) in writes {
            self.memory.insert(key, byte);
        }
        previous_bytes
            .map(|bytes| bytes_to_value(&bytes, request.endian, request.data_width_bits))
            .transpose()
    }

    /// Every exact byte cell is writable: a probe is permitted whenever the
    /// equivalent store's request and address are valid.
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        validate_concrete_memory_request(request, self.sequential_atomic_accesses)?;
        validate_concrete_address(address, request)?;
        let space = AddressSpaceKey::from_space(request.address_space)?;
        memory_keys(space, address, usize::from(request.data_width_bits / 8)).map(|_| ())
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
    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        if self.arm64_bindings.is_some()
            && let Some(bound) = self.arm64_services.effect_bound(invocation)
        {
            return Ok(Some(bound));
        }
        Ok(
            if self.arm64_bindings.is_some()
                && invocation.descriptor.identity.name.starts_with("aarch64.")
                && invocation.descriptor.identity.name.ends_with(".effects")
            {
                Some(1)
            } else {
                None
            },
        )
    }
    #[cfg(feature = "arm64-guest")]
    fn invoke_opaque_with_effects(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        if let Some(bindings) = self.arm64_bindings.clone() {
            let mut services = std::mem::take(&mut self.arm64_services);
            let result = services.invoke(self, &bindings, invocation);
            self.arm64_services = services;
            if let Some(report) = result? {
                return Ok(report);
            }
        }
        if self.opaque_effect_bound(invocation)?.is_none() {
            return self.invoke_opaque(invocation).map(|outputs| OpaqueResult {
                outputs,
                effects: None,
                fault: None,
            });
        }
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
        let fpcr = bindings.effective_fpcr(fpcr);
        let effect = crate::reference::aarch64::fp_effects(
            invocation,
            fpcr,
            bindings.scalable.streaming && bindings.scalable.full_a64_enabled == Some(false),
            &self.arm64_fp_trace,
        )?
        .ok_or_else(|| {
            EnvironmentError::unsupported("AArch64 FP effects", "unknown trace contract")
        })?;
        self.arm64_fp_trace.clear();
        let mut effects = crate::reference::StateDelta::default();
        if effect.enabled.is_some() {
            return Ok(OpaqueResult {
                outputs: Vec::new(),
                effects: Some(effects),
                fault: Some(EnvironmentError::architectural_fault(
                    architectura_core::FaultKind::new(
                        "aarch64.floating_point",
                        architectura_core::FaultTrigger::FloatingPoint,
                        architectura_core::FaultClass::Fault,
                    ),
                )),
            });
        }
        if effect.commit_status && effect.mask != 0 {
            let register = crate::arm64::regmap::REG_FPSR;
            let previous = Some(self.registers.get(&(register.id, 32)).cloned().ok_or_else(
                || EnvironmentError::unsupported("AArch64 FPSR", "uninitialized status register"),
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
            [out] if out.bits == 32 => vec![BitVector::from_u64(effect.mask.into(), 32).unwrap()],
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
        let result =
            crate::reference::aarch64::evaluate_fp(request, bindings.effective_fpcr(fpcr))?;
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
        || (sequential_atomic_accesses
            && matches!(
                request.atomicity,
                Atomicity::Atomic(architectura_core::AtomicAccess {
                    unit: architectura_core::AtomicUnit::Access,
                    scope: architectura_core::AtomicScope::System,
                    domain: architectura_core::AtomicDomain::FullSystem,
                    group: None,
                    interleaving: architectura_core::AtomicInterleaving::EventIndivisible,
                })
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
