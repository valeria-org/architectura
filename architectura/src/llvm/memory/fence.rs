//! Guest fences: a native LLVM `fence` when the request is a full-system
//! ordering-only memory fence, otherwise an observable guest call.

use architectura_core::{
    FenceAccess, FenceCompletion, FenceDomain, FenceKind, FenceRequest, FenceScope, MemoryOrdering,
};
use llvm_sys::core::*;
use llvm_sys::LLVMAtomicOrdering;

use super::classify::llvm_atomic_ordering;
use crate::llvm::llvm::NONAME;
use crate::llvm::LlvmEmitter;

/// Why a guest fence cannot be represented as one native LLVM fence. The
/// original request remains available in [`FenceLoweringDiagnostic`]; lowering
/// falls back to one observable external call rather than discarding fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FenceLoweringError {
    UnsupportedKind(FenceKind),
    UnsupportedOrdering(MemoryOrdering),
    UnsupportedScope(FenceScope),
    UnsupportedDomain(FenceDomain),
    UnsupportedAccess(FenceAccess),
    UnsupportedCompletion(FenceCompletion),
}

impl FenceLoweringError {
    const fn tag(self) -> &'static str {
        match self {
            Self::UnsupportedKind(_) => "kind",
            Self::UnsupportedOrdering(_) => "ordering",
            Self::UnsupportedScope(_) => "scope",
            Self::UnsupportedDomain(_) => "domain",
            Self::UnsupportedAccess(_) => "access",
            Self::UnsupportedCompletion(_) => "completion",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceLoweringDiagnostic {
    pub request: FenceRequest,
    pub error: FenceLoweringError,
}

impl LlvmEmitter {
    /// Record the diagnostic and call the `fence.<tag>` guest service.
    unsafe fn opaque_fence(&mut self, request: FenceRequest, error: FenceLoweringError) {
        unsafe {
            let tag = error.tag();
            self.fence_diagnostics
                .push(FenceLoweringDiagnostic { request, error });
            self.guest_service_call(&format!("fence.{tag}"), &[], None);
        }
    }

    pub(crate) fn lower_fence(&mut self, request: FenceRequest) {
        unsafe {
            match classify_fence_request(request) {
                Ok(ordering) => {
                    LLVMBuildFence(self.builder, ordering, 0, NONAME);
                }
                Err(error) => self.opaque_fence(request, error),
            }
        }
    }
}

/// Classify a fence: `Ok` with the LLVM ordering when one native `fence`
/// represents it.
fn classify_fence_request(request: FenceRequest) -> Result<LLVMAtomicOrdering, FenceLoweringError> {
    if request.kind != FenceKind::Memory {
        return Err(FenceLoweringError::UnsupportedKind(request.kind));
    }
    if request.scope != FenceScope::System {
        return Err(FenceLoweringError::UnsupportedScope(request.scope));
    }
    if request.domain != FenceDomain::FullSystem {
        return Err(FenceLoweringError::UnsupportedDomain(request.domain));
    }
    if request.access != FenceAccess::ReadsAndWrites {
        return Err(FenceLoweringError::UnsupportedAccess(request.access));
    }
    if request.completion != FenceCompletion::OrderingOnly {
        return Err(FenceLoweringError::UnsupportedCompletion(
            request.completion,
        ));
    }
    llvm_atomic_ordering(request.ordering)
        .ok_or(FenceLoweringError::UnsupportedOrdering(request.ordering))
}
