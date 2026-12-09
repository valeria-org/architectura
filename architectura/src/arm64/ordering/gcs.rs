//! Direct GCSB ordering and same-location coherence from Arm ARM M.d D11.10.1.
//! The caller resolves the SameLocation relation and keeps other memory-model
//! causes separate until it combines its ordering relations.

use super::{precedes, Access, MemoryEffect};
use crate::arm64::gcs::{MEMORY_CLASS, STACK_SWITCH_MEMORY_CLASS};
use crate::arm64::release_scope::ProgramPoint;
use architectura_core::MemoryAccessClass;

/// One executed GCSB effect on a PE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Barrier {
    point: ProgramPoint,
    access_position: usize,
}

impl Barrier {
    /// Project a standalone GCSB or a completed GCSSS2 synchronization
    /// effect from a checked execution with the structured service installed.
    #[cfg(feature = "reference")]
    pub fn from_event(
        point: ProgramPoint,
        event: &crate::reference::ExecutionEvent,
    ) -> Option<Self> {
        use crate::arm64::gcs::{BARRIER_BINDING, BARRIER_WORD};
        use crate::reference::{ExecutionEvent, OpaqueMemoryOrder, StateDelta};

        let ExecutionEvent::Opaque {
            descriptor,
            arguments,
            fault: None,
            effects: Some(effects),
            memory_trace: Some(trace),
            ..
        } = event
        else {
            return None;
        };
        let word = arguments
            .first()
            .filter(|word| word.bits() == 32)?
            .low_u64();
        let access_position = trace.gcs_barrier_position()?;
        match (
            descriptor.identity.name.as_str(),
            descriptor.identity.revision,
            trace.order,
        ) {
            (BARRIER_BINDING, 0, OpaqueMemoryOrder::Aarch64GcsBarrier)
                if word == u64::from(BARRIER_WORD)
                    && effects == &StateDelta::default()
                    && access_position == 0 => {}
            (
                crate::arm64::gcs::StackKind::SWITCH_2_BINDING,
                1,
                OpaqueMemoryOrder::Aarch64GcsStackSwitch {
                    synchronized: true, ..
                },
            ) if word & !31 == 0xd52b_7760
                && effects.memory.len() == 1
                && effects.registers.len() == 1
                && access_position == 2 => {}
            _ => return None,
        }
        Some(Self {
            point,
            access_position,
        })
    }

    pub const fn point(self) -> ProgramPoint {
        self.point
    }

    /// Number of this invocation's memory accesses before the marker.
    /// The instruction-level program point does not encode this position.
    pub const fn access_position(self) -> usize {
        self.access_position
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Effect<'a> {
    Memory(MemoryEffect<'a>),
    Barrier(Barrier),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemoryClass {
    Explicit,
    Gcs,
    Gcsss1,
}

fn memory_class(access: Access<'_>) -> Option<MemoryClass> {
    let request = match access {
        Access::Read(request) | Access::Write(request) => request,
        Access::ImplicitTagRead => return None,
    };
    match request.class {
        MEMORY_CLASS => Some(MemoryClass::Gcs),
        STACK_SWITCH_MEMORY_CLASS => Some(MemoryClass::Gcsss1),
        MemoryAccessClass::NormalData | MemoryAccessClass::Stack | MemoryAccessClass::Device => {
            Some(MemoryClass::Explicit)
        }
        _ => None,
    }
}

/// The direct, local Hardware-required-ordered-before alternatives in RTDLVW.
/// A GCSMemory effect and a GCSB effect are ordered in either program-order
/// direction. GCSSS1 and ordinary explicit accesses use their own rules.
pub fn hardware_required_before(before: Effect<'_>, after: Effect<'_>) -> bool {
    let (memory, barrier, forward) = match (before, after) {
        (Effect::Memory(memory), Effect::Barrier(barrier)) => (memory, barrier, true),
        (Effect::Barrier(barrier), Effect::Memory(memory)) => (memory, barrier, false),
        _ => return false,
    };
    if memory_class(memory.access) != Some(MemoryClass::Gcs) {
        return false;
    }
    if forward {
        precedes(memory.point, barrier.point)
    } else {
        precedes(barrier.point, memory.point)
    }
}

/// Whether RFZRGP permits applying the ordinary same-location coherence
/// rules to this pair. Here `same_location` is the caller's resolved Arm
/// SameLocation relation. This does not itself produce an ordered-before edge.
pub fn uses_explicit_same_location_rules(
    first: MemoryEffect<'_>,
    second: MemoryEffect<'_>,
    same_location: bool,
    barriers: impl IntoIterator<Item = Barrier>,
) -> bool {
    if !same_location {
        return false;
    }
    use MemoryClass::{Explicit, Gcs};
    match (memory_class(first.access), memory_class(second.access)) {
        (Some(Gcs), Some(Explicit)) | (Some(Explicit), Some(Gcs)) => {
            let (before, after) = if first.point.instruction < second.point.instruction {
                (first.point, second.point)
            } else {
                (second.point, first.point)
            };
            barriers
                .into_iter()
                .any(|barrier| precedes(before, barrier.point) && precedes(barrier.point, after))
        }
        (Some(_), Some(_)) => true,
        _ => false,
    }
}
