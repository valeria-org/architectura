//! Guest memory lowering.
//!
//! Each guest access is first classified against what one native LLVM
//! instruction can represent exactly (`classify`). Representable accesses
//! become native loads, stores, atomics and fences (`access`, `atomic`,
//! `fence`). Everything else becomes one observable external call and a typed
//! diagnostic (`fallback`), so no access silently disappears or weakens.

mod access;
mod atomic;
pub(crate) mod classify;
mod fallback;
mod fence;

use architectura_core::{
    AddrSpace, AddressSpaceResolution, AddressableUnitWidth, AtomicOp, Atomicity, GuardPolicy,
    MayFaultPolicy, MemoryAccessClass, MemoryAccessRequest, MemoryAlignment, MemoryEndian,
    MemoryEventDescriptor, MemoryOrdering, MemoryValidationError, ReservationAction, TransferMask,
};

pub use fence::{FenceLoweringDiagnostic, FenceLoweringError};

/// An explicitly enabled guest fault-reporting load helper. The external ABI
/// returns i(data_bits+1): low data_bits=data, high bit=architectural access
/// fault. The full request remains available to the caller's guest resolver.
/// This is a guest runtime service, never a native unchecked LLVM load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultReportingLoadDiagnostic {
    pub request: MemoryAccessRequest,
    pub helper_stem: String,
}

/// Guest-memory operation that could not be represented exactly by this LLVM
/// reference backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryOperation {
    Load,
    Store,
    ConditionalLoad,
    ConditionalStore,
    AtomicRmw,
    AtomicCompareExchange,
    LoadExclusive,
    StoreExclusive,
}

/// Why a guest-memory event was conservatively lowered to an observable opaque
/// external call rather than a native LLVM load/store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryLoweringError {
    InvalidRequest(MemoryValidationError),
    AddressWidthMismatch { expected: u16, actual: u16 },
    DataWidthMismatch { expected: u16, actual: u16 },
    PredicateWidthMismatch { actual: u16 },
    UnsupportedAddressSpace(AddrSpace),
    UnsupportedAddressSpaceResolution(AddressSpaceResolution),
    UnsupportedEndian(MemoryEndian),
    UnsupportedAddressableUnit(AddressableUnitWidth),
    UnsupportedTransferMask(TransferMask),
    UnsupportedAlignment(MemoryAlignment),
    UnsupportedGuard(GuardPolicy),
    UnsupportedClass(MemoryAccessClass),
    UnsupportedPrivilege(architectura_core::MemoryPrivilegePolicy),
    UnsupportedFaultPolicy(MayFaultPolicy),
    UnsupportedOrdering(MemoryOrdering),
    UnsupportedAtomicity(Atomicity),
    UnsupportedReservation(ReservationAction),
    UnsupportedEventDescriptor(MemoryEventDescriptor),
    UnsupportedAtomicOperation(AtomicOp),
}

impl MemoryLoweringError {
    fn tag(&self) -> &'static str {
        match self {
            Self::InvalidRequest(_) => "invalid_request",
            Self::AddressWidthMismatch { .. } => "address_width",
            Self::DataWidthMismatch { .. } => "data_width",
            Self::PredicateWidthMismatch { .. } => "predicate_width",
            Self::UnsupportedAddressSpace(_) => "address_space",
            Self::UnsupportedAddressSpaceResolution(_) => "address_space_resolution",
            Self::UnsupportedEndian(_) => "endian",
            Self::UnsupportedAddressableUnit(_) => "address_unit",
            Self::UnsupportedTransferMask(_) => "transfer_mask",
            Self::UnsupportedAlignment(_) => "alignment",
            Self::UnsupportedGuard(_) => "guard",
            Self::UnsupportedClass(_) => "class",
            Self::UnsupportedPrivilege(_) => "privilege",
            Self::UnsupportedFaultPolicy(_) => "fault_policy",
            Self::UnsupportedOrdering(_) => "ordering",
            Self::UnsupportedAtomicity(_) => "atomicity",
            Self::UnsupportedReservation(_) => "reservation",
            Self::UnsupportedEventDescriptor(_) => "event_descriptor",
            Self::UnsupportedAtomicOperation(_) => "atomic_operation",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryLoweringDiagnostic {
    pub operation: MemoryOperation,
    pub request: MemoryAccessRequest,
    pub error: MemoryLoweringError,
}
