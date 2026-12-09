//! Decide whether a guest memory contract maps exactly onto one native LLVM
//! access, atomic or fence. Pure functions over the request; no IR is built.

use architectura_core::{
    AddrSpace, AddressSpaceResolution, AddressableUnitWidth, AlignmentUnit, AtomicDomain,
    AtomicInterleaving, AtomicScope, AtomicUnit, Atomicity, CompareExchangeFailureOrdering,
    FalseGuardEffect, FalseLoadValue, FalseStatusValue, GuardEvaluation, GuardPolicy,
    MayFaultPolicy, MemoryAccessClass, MemoryAccessRequest, MemoryAlignment, MemoryEndian,
    MemoryEventBindings, MemoryEventContract, MemoryEventKind, MemoryOrdering, MemoryVolatility,
    ReservationAction, TransferMask,
};
use llvm_sys::LLVMAtomicOrdering;

use crate::llvm::MemoryLoweringError;

/// The guard shape an access entry point can lower natively.
#[derive(Clone, Copy)]
pub(crate) enum ExpectedGuard {
    Unconditional,
    /// Lazily evaluated; false suppresses the access and its faults and
    /// yields zero.
    ConditionalLoad,
    /// Lazily evaluated; false suppresses the access and its faults.
    ConditionalStore,
}

/// How a representable access is emitted as a native LLVM load or store.
#[derive(Clone, Copy)]
pub(crate) struct NativeMemoryAccess {
    pub(crate) volatile: bool,
    pub(crate) alignment_bytes: Option<u32>,
}

/// How a native LLVM atomic is emitted for a representable event.
#[derive(Clone, Copy)]
pub(crate) struct NativeAtomicAccess {
    pub(crate) ordering: LLVMAtomicOrdering,
    pub(crate) volatile: bool,
}

/// How a conditional load or store is lowered.
pub(crate) enum ConditionalAccess {
    /// The guard is conventional, so the access sits on the true edge of a
    /// branch: native when representable, else a guest call.
    Guarded(Result<NativeMemoryAccess, MemoryLoweringError>),
    /// The guard itself is unsupported: one unguarded guest call receives the
    /// predicate and decides.
    Unguarded(MemoryLoweringError),
}

/// Classify a conditional access whose predicate is `predicate_bits` wide.
pub(crate) fn classify_conditional_request(
    request: &MemoryAccessRequest,
    expected_guard: ExpectedGuard,
    actual_address_bits: u16,
    actual_data_bits: Option<u16>,
    predicate_bits: u16,
) -> ConditionalAccess {
    match classify_memory_request(
        request,
        expected_guard,
        actual_address_bits,
        actual_data_bits,
    ) {
        Ok(access) if predicate_bits == 1 => ConditionalAccess::Guarded(Ok(access)),
        Ok(_) => ConditionalAccess::Unguarded(MemoryLoweringError::PredicateWidthMismatch {
            actual: predicate_bits,
        }),
        Err(error)
            if predicate_bits == 1
                && request.validate().is_ok()
                && supports_memory_guard(request, expected_guard) =>
        {
            ConditionalAccess::Guarded(Err(error))
        }
        Err(error) => ConditionalAccess::Unguarded(error),
    }
}

fn supports_memory_guard(request: &MemoryAccessRequest, expected_guard: ExpectedGuard) -> bool {
    match expected_guard {
        ExpectedGuard::Unconditional => matches!(request.guard, GuardPolicy::Unconditional),
        ExpectedGuard::ConditionalLoad => matches!(
            &request.guard,
            GuardPolicy::Conditional { evaluation, false_effect: FalseGuardEffect::SuppressAccessAndFaults, false_load: FalseLoadValue::Zero }
                if *evaluation == GuardEvaluation::LAZY
        ),
        ExpectedGuard::ConditionalStore => matches!(
            &request.guard,
            GuardPolicy::Conditional { evaluation, false_effect: FalseGuardEffect::SuppressAccessAndFaults, false_load: FalseLoadValue::NotApplicable }
                if *evaluation == GuardEvaluation::LAZY
        ),
    }
}

/// Classify an ordinary access: `Ok` when one native LLVM load or store
/// represents the whole contract, otherwise the first field that does not.
pub(crate) fn classify_memory_request(
    request: &MemoryAccessRequest,
    expected_guard: ExpectedGuard,
    actual_address_bits: u16,
    actual_data_bits: Option<u16>,
) -> Result<NativeMemoryAccess, MemoryLoweringError> {
    request
        .validate()
        .map_err(MemoryLoweringError::InvalidRequest)?;
    if request.address_width_bits != actual_address_bits {
        return Err(MemoryLoweringError::AddressWidthMismatch {
            expected: request.address_width_bits,
            actual: actual_address_bits,
        });
    }
    if let Some(actual) = actual_data_bits
        && request.data_width_bits != actual
    {
        return Err(MemoryLoweringError::DataWidthMismatch {
            expected: request.data_width_bits,
            actual,
        });
    }
    if request.address_space != AddrSpace::Data {
        return Err(MemoryLoweringError::UnsupportedAddressSpace(
            request.address_space,
        ));
    }
    if !matches!(
        request.space_resolution,
        AddressSpaceResolution::Resolved { .. }
    ) {
        return Err(MemoryLoweringError::UnsupportedAddressSpaceResolution(
            request.space_resolution.clone(),
        ));
    }
    if request.endian != MemoryEndian::Little {
        return Err(MemoryLoweringError::UnsupportedEndian(request.endian));
    }
    if request.addressable_unit != AddressableUnitWidth::Bits(8) {
        return Err(MemoryLoweringError::UnsupportedAddressableUnit(
            request.addressable_unit,
        ));
    }
    if !matches!(request.transfer_mask, TransferMask::All) {
        return Err(MemoryLoweringError::UnsupportedTransferMask(
            request.transfer_mask.clone(),
        ));
    }

    let alignment_bytes = match request.alignment {
        MemoryAlignment::Unknown | MemoryAlignment::Unaligned => None,
        MemoryAlignment::AtLeast { boundary, unit } => Some(match unit {
            AlignmentUnit::Bit => (boundary / 8).max(1),
            AlignmentUnit::Byte | AlignmentUnit::AddressableUnit => boundary,
            _ => {
                return Err(MemoryLoweringError::UnsupportedAlignment(request.alignment));
            }
        }),
        MemoryAlignment::Required { .. } => {
            return Err(MemoryLoweringError::UnsupportedAlignment(request.alignment));
        }
        _ => {
            return Err(MemoryLoweringError::UnsupportedAlignment(request.alignment));
        }
    };

    if !supports_memory_guard(request, expected_guard) {
        return Err(MemoryLoweringError::UnsupportedGuard(request.guard.clone()));
    }
    if request.privilege != architectura_core::MemoryPrivilegePolicy::Current {
        return Err(MemoryLoweringError::UnsupportedPrivilege(request.privilege));
    }
    if request.class != MemoryAccessClass::NormalData {
        return Err(MemoryLoweringError::UnsupportedClass(request.class));
    }
    if matches!(request.may_fault, MayFaultPolicy::MustFault) {
        return Err(MemoryLoweringError::UnsupportedFaultPolicy(
            request.may_fault,
        ));
    }
    if request.ordering != MemoryOrdering::Unordered {
        return Err(MemoryLoweringError::UnsupportedOrdering(request.ordering));
    }
    if !matches!(request.atomicity, Atomicity::NonAtomic) {
        return Err(MemoryLoweringError::UnsupportedAtomicity(request.atomicity));
    }
    if !matches!(request.reservation, ReservationAction::None) {
        return Err(MemoryLoweringError::UnsupportedReservation(
            request.reservation,
        ));
    }

    Ok(NativeMemoryAccess {
        volatile: !matches!(request.volatility, MemoryVolatility::NonVolatile),
        alignment_bytes,
    })
}

/// Classify an atomic event of `expected_kind`. Every ordinary-access check
/// still applies; the event must additionally be a full-system,
/// event-indivisible atomic with an LLVM ordering and no reservation.
pub(crate) fn classify_atomic_event<V>(
    event: &MemoryEventContract<V>,
    expected_kind: MemoryEventKind,
    actual_address_bits: u16,
    actual_data_bits: u16,
) -> Result<NativeAtomicAccess, MemoryLoweringError> {
    let request = event.request();
    request
        .validate_event(event.descriptor())
        .map_err(MemoryLoweringError::InvalidRequest)?;

    let descriptor = event.descriptor();
    let descriptor_supported = descriptor.kind == expected_kind
        && descriptor.bindings == MemoryEventBindings::ABSENT
        && descriptor.false_status == FalseStatusValue::NotApplicable
        && !descriptor.writeback_on_failure
        && if expected_kind == MemoryEventKind::CompareExchange {
            matches!(
                descriptor.compare_exchange_failure_ordering,
                CompareExchangeFailureOrdering::SameAsEvent
                    | CompareExchangeFailureOrdering::Explicit(_)
            )
        } else {
            descriptor.compare_exchange_failure_ordering
                == CompareExchangeFailureOrdering::NotApplicable
        };
    if !descriptor_supported {
        return Err(MemoryLoweringError::UnsupportedEventDescriptor(descriptor));
    }

    // Reuse all ordinary-address/data checks after replacing only the fields
    // whose atomic forms are validated immediately below.
    let mut ordinary = request.clone();
    ordinary.ordering = MemoryOrdering::Unordered;
    ordinary.atomicity = Atomicity::NonAtomic;
    ordinary.reservation = ReservationAction::None;
    let access = classify_memory_request(
        &ordinary,
        ExpectedGuard::Unconditional,
        actual_address_bits,
        Some(actual_data_bits),
    )?;

    let atomic_supported = matches!(
        &request.atomicity,
        Atomicity::Atomic(atomic)
            if atomic.unit == AtomicUnit::Access
                && atomic.scope == AtomicScope::System
                && atomic.domain == AtomicDomain::FullSystem
                && atomic.group.is_none()
                && atomic.interleaving == AtomicInterleaving::EventIndivisible
    );
    if !atomic_supported {
        return Err(MemoryLoweringError::UnsupportedAtomicity(request.atomicity));
    }
    if request.reservation != ReservationAction::None {
        return Err(MemoryLoweringError::UnsupportedReservation(
            request.reservation,
        ));
    }
    let Some(ordering) = llvm_atomic_ordering(request.ordering) else {
        return Err(MemoryLoweringError::UnsupportedOrdering(request.ordering));
    };
    Ok(NativeAtomicAccess {
        ordering,
        volatile: access.volatile,
    })
}

pub(crate) fn llvm_atomic_ordering(ordering: MemoryOrdering) -> Option<LLVMAtomicOrdering> {
    Some(match ordering {
        MemoryOrdering::Acquire => LLVMAtomicOrdering::LLVMAtomicOrderingAcquire,
        MemoryOrdering::Release => LLVMAtomicOrdering::LLVMAtomicOrderingRelease,
        MemoryOrdering::AcquireRelease => LLVMAtomicOrdering::LLVMAtomicOrderingAcquireRelease,
        MemoryOrdering::Relaxed => LLVMAtomicOrdering::LLVMAtomicOrderingMonotonic,
        MemoryOrdering::SequentiallyConsistent => {
            LLVMAtomicOrdering::LLVMAtomicOrderingSequentiallyConsistent
        }
        _ => return None,
    })
}

pub(crate) fn llvm_failure_ordering(
    ordering: CompareExchangeFailureOrdering,
    success: LLVMAtomicOrdering,
) -> Option<LLVMAtomicOrdering> {
    match ordering {
        CompareExchangeFailureOrdering::SameAsEvent => match success {
            LLVMAtomicOrdering::LLVMAtomicOrderingRelease
            | LLVMAtomicOrdering::LLVMAtomicOrderingAcquireRelease => None,
            other => Some(other),
        },
        CompareExchangeFailureOrdering::Explicit(ordering) => match ordering {
            MemoryOrdering::Relaxed => Some(LLVMAtomicOrdering::LLVMAtomicOrderingMonotonic),
            MemoryOrdering::Acquire => Some(LLVMAtomicOrdering::LLVMAtomicOrderingAcquire),
            MemoryOrdering::SequentiallyConsistent => {
                Some(LLVMAtomicOrdering::LLVMAtomicOrderingSequentiallyConsistent)
            }
            _ => None,
        },
        _ => None,
    }
}
