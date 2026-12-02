//! Faults and exception entry — first-class for OSDev / firmware targets.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// An architectural fault/trap kind. Lightweight and `Copy` so it can ride on a
/// [`ControlEffect::Trap`](crate::control::ControlEffect) or be passed to
/// [`IrEmitter::fault`](crate::emitter::IrEmitter::fault) by value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FaultKindRef<'a> {
    /// Mnemonic-ish name (`#GP`, `#DE`, `SVC`, `BRK`, `UD`).
    pub name: &'a str,
    pub trigger: FaultTrigger,
    pub class: FaultClass,
}

impl<'a> FaultKindRef<'a> {
    pub const fn new(name: &'a str, trigger: FaultTrigger, class: FaultClass) -> Self {
        FaultKindRef {
            name,
            trigger,
            class,
        }
    }

    /// An explicit software trap (`INT3`, `SVC`, `BRK`, `UD2`).
    pub const fn software(name: &'a str) -> Self {
        FaultKindRef::new(name, FaultTrigger::Software, FaultClass::Trap)
    }
}

/// Fault descriptor embedded in statically authored semantics.
pub type FaultKind = FaultKindRef<'static>;

/// What raised the fault.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FaultTrigger {
    /// Executing a privileged op below the required ring/EL (`#GP`).
    Privileged,
    /// Division by zero (`#DE`).
    DivByZero,
    /// Misaligned access.
    Alignment,
    /// Undefined / illegal encoding (`#UD`).
    Undefined,
    /// Page/access fault.
    Page,
    /// Explicit software trap instruction.
    Software,
    /// Breakpoint.
    Breakpoint,
    /// Overflow trap (`INTO`).
    Overflow,
    /// Array index outside the bounds operand (`#BR`, x86 `BOUND`).
    BoundRange,
    /// A pending unmasked floating-point exception delivered at an
    /// instruction boundary (x86 x87 `#MF`).
    FloatingPoint,
}

/// Restartability of a fault, per the classic fault/trap/abort taxonomy.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FaultClass {
    /// Restartable: the faulting instruction re-executes after handling.
    Fault,
    /// Reported after the instruction; execution resumes at the next one.
    Trap,
    /// Unrecoverable.
    Abort,
}

/// How an architecture enters exceptions (vector table vs. syndrome register).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum ExceptionModel {
    /// x86 IDT-style: a vector index selects a gate.
    VectorTable,
    /// ARM64-style: a fixed vector base + exception-class syndrome.
    SyndromeVector,
    /// No modeled exception entry.
    None,
}
