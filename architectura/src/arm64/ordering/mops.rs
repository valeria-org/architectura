//! Connect the intrinsic ordering of a concrete MOPS copy to its memory effects.

use super::{Access, DirectOrderingCause, MemoryEffect};
use crate::arm64::release_scope::ProgramPoint;
use crate::reference::{ExecutionEvent, MemoryAccessKind, OpaqueMemoryOrder, OpaqueMemoryTrace};
use architectura_core::OpaqueExecutionId;

/// Identity of one attempted byte access within one dynamic MOPS invocation.
/// The access index selects a trace entry independently of its architectural
/// ordering. Use a distinct program point for each executed instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MopsAccessPoint {
    pub instruction: ProgramPoint,
    pub execution: OpaqueExecutionId,
    pub access_index: usize,
}

/// One executed copy stage and its independently identified byte accesses.
#[derive(Clone, Copy, Debug)]
pub struct MopsMemoryOrdering<'a> {
    instruction: ProgramPoint,
    execution: OpaqueExecutionId,
    trace: &'a OpaqueMemoryTrace,
}

impl<'a> MopsMemoryOrdering<'a> {
    pub fn from_event(instruction: ProgramPoint, event: &'a ExecutionEvent) -> Option<Self> {
        let ExecutionEvent::Opaque {
            execution,
            descriptor,
            memory_trace: Some(trace),
            ..
        } = event
        else {
            return None;
        };
        (descriptor.identity.name == "aarch64.mops.memory_stage"
            && descriptor.identity.revision == 0
            && trace.order == OpaqueMemoryOrder::Aarch64MopsCopy)
            .then_some(Self {
                instruction,
                execution: *execution,
                trace,
            })
    }

    pub fn access_points(self) -> impl ExactSizeIterator<Item = MopsAccessPoint> {
        (0..self.trace.accesses.len()).map(move |access_index| MopsAccessPoint {
            instruction: self.instruction,
            execution: self.execution,
            access_index,
        })
    }

    /// An actual read or committed write can participate in ordering relations
    /// with effects from other instructions. Fault attempts remain addressable
    /// through `access_points` for consumers that model fault relations.
    pub fn memory_effect(self, point: MopsAccessPoint) -> Option<MemoryEffect<'a>> {
        if !self.contains(point) {
            return None;
        }
        let access = &self.trace.accesses[point.access_index];
        access.outcome.as_ref().ok()?;
        let access = match access.kind {
            MemoryAccessKind::Load => Access::Read(&access.request),
            MemoryAccessKind::Store => Access::Write(&access.request),
        };
        Some(MemoryEffect {
            point: self.instruction,
            access,
        })
    }

    /// Add the intrinsic cause specified by Arm erratum C25582 for this pair.
    /// The trace's capture order plays no role in the decision.
    pub fn direct_cause(
        self,
        before: MopsAccessPoint,
        after: MopsAccessPoint,
    ) -> Option<DirectOrderingCause> {
        (self.contains(before)
            && self.contains(after)
            && self
                .trace
                .intrinsic_order(before.access_index, after.access_index))
        .then_some(DirectOrderingCause::MopsSameVirtualAddress)
    }

    fn contains(self, point: MopsAccessPoint) -> bool {
        point.instruction == self.instruction
            && point.execution == self.execution
            && point.access_index < self.trace.accesses.len()
    }
}
