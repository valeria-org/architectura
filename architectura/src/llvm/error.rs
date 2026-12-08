//! Errors returned by emitter construction and register-SSA replay.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlvmEmitterCreationError {
    ModuleNameContainsNul { position: usize },
    FunctionNameContainsNul { position: usize },
}

impl fmt::Display for LlvmEmitterCreationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModuleNameContainsNul { position } => {
                write!(f, "LLVM module name contains NUL at byte {position}")
            }
            Self::FunctionNameContainsNul { position } => {
                write!(f, "LLVM function name contains NUL at byte {position}")
            }
        }
    }
}

impl std::error::Error for LlvmEmitterCreationError {}

/// Failure to lower executable register SSA into the reference LLVM adapter.
/// Internal CFG control lowers natively; returns, calls, traps, stops, and
/// transfers to external or computed targets lower through the state-handoff
/// ABI documented at the crate root. The adapter never fabricates behavior for
/// unresolved control, unexpanded repeats, or unwind edges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlvmSsaError {
    PrologueAlreadyClaimed,
    InvalidPrologue,
    MissingCurrentBlock,
    InvalidEdgeParameter,
    EdgeTypeMismatch,
    /// A call whose callee is an internal block rather than a direct or
    /// computed external target.
    UnsupportedCall,
    UnsupportedTrap,
    UnsupportedStop,
    UnsupportedUnwind,
    UnsupportedRepeat,
    UnsupportedUnresolvedControl,
    /// Two calls or returns name the same external ABI symbol with different
    /// LLVM signatures (for example, call summaries with different register
    /// sets for one callee).
    ConflictingAbiSignature(String),
    Verification(String),
}

impl fmt::Display for LlvmSsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LlvmSsaError {}
