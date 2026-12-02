//! Retained diagnostics for a failed bounded run.
use super::{RuntimeEnvironment, RuntimeError};
use crate::reference::{
    BitVector, EnvironmentError, ExecutionEvent, MemoryEnvironment, ReferenceCompletion,
    ReferenceExecution, ReferenceTraceEvent,
};
use architectura_core::FaultKind;

/// Explicit Lua error values, distinct from modeled type/arithmetic faults and
/// host admission/binding failures. The value uses the boxed-slot model.
pub const LUA_RAISED_ERROR: FaultKind = FaultKind::software("LUA_ERROR");
/// PUC 5.2/5.3 LUA_ERRGCMM, with a boxed message and no outer message handler.
pub const LUA_FINALIZER_ERROR: FaultKind = FaultKind::software("LUA_GC_ERROR");

impl<E: MemoryEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Raise an arbitrary validated Lua value without converting it to text.
    /// Host callbacks return `Err(environment.raise(value))`. This is the
    /// value-preserving `lua_error` boundary. Under a protection, this starts
    /// a fresh error; returning a caught Err instead propagates its handling.
    /// Standard `error`'s level/source formatting remains a separate service.
    pub fn raise(&mut self, value: u128) -> EnvironmentError {
        if let Err(error) = self.runtime.heap.validate(value) {
            return self.object_error(error);
        }
        self.runtime.last_error = None;
        self.begin_raised_error();
        EnvironmentError::architectural_fault_with_value(
            LUA_RAISED_ERROR,
            BitVector::from_u128(value, 128).unwrap(),
        )
    }
    /// Recover a Lua error or PUC 5.2/5.3 finalizer-error value in this runtime. Other fault kinds
    /// return None; malformed or foreign-heap values are rejected.
    pub fn raised_value(&self, error: &EnvironmentError) -> Result<Option<u128>, RuntimeError> {
        let EnvironmentError::ArchitecturalValueFault { kind, value } = error else {
            return Ok(None);
        };
        if *kind != LUA_RAISED_ERROR && *kind != LUA_FINALIZER_ERROR {
            return Ok(None);
        }
        if value.bits() != 128 {
            return Err(RuntimeError::InvalidValue);
        }
        let raw = u128::from(value.low_u64()) | u128::from(value.limbs()[1]) << 64;
        self.runtime.heap.validate(raw)?;
        Ok(Some(raw))
    }
}

/// The operation that failed within one activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunFailurePhase {
    Setup,
    Instruction,
    Native,
    RegisterRestore,
}

/// One failed activation, ordered from the innermost callee to its callers.
#[derive(Debug)]
pub struct RunFailureFrame {
    pub frame: u64,
    pub callable: u128,
    pub prototype: Option<usize>,
    pub phase: RunFailurePhase,
    /// Normalized address, including synthetic ASEM dispatch/commit helpers.
    pub instruction: Option<u64>,
    /// Original bytecode address associated with `instruction`.
    pub origin: Option<u64>,
    pub error: EnvironmentError,
    /// Cleanup failures in attempt order. The first replaces the returned error;
    /// later recovery/register failures remain available without losing its cause.
    pub cleanup_errors: Vec<EnvironmentError>,
    /// Complete failing instruction report, including typed completion, fault
    /// source/code, ordered memory/service events, visibility and partial effects.
    /// Setup, limits and direct callback failures have no emitter report.
    pub execution: Option<Box<ReferenceExecution>>,
}

impl RunFailureFrame {
    /// Source location of the original bytecode operation, including failures
    /// in synthetic ASEM helpers. Native/setup frames may have no location.
    pub fn source_location<'a>(
        &self,
        module: &crate::lua::LuaModule<'a>,
    ) -> Option<crate::lua::LuaSourceLocation<'a>> {
        module.source_location(self.prototype?, self.origin?)
    }
}

/// Diagnostics for the last failed `run`. A successful run clears this report.
/// Reports are bounded by execution/call/TBC-slot and emitter-event limits;
/// they retain close-error replacements, not an instruction/caught-call history.
#[derive(Debug)]
pub struct RunFailureReport {
    pub error: EnvironmentError,
    pub frames: Vec<RunFailureFrame>,
    /// Failed handler invocations, innermost first. Retained only when a
    /// protected call itself fails; caught outcomes are not a diagnostic log.
    pub handler_failures: Vec<ErrorHandlerFailure>,
    /// Scope-close replacements, in execution order.
    pub close_failures: Vec<ScopeCloseFailure>,
}

#[derive(Debug)]
pub struct ScopeCloseFailure {
    pub frame: u64,
    pub slot: u32,
    /// None for a close entered normally with a nil error argument.
    pub cause: Option<EnvironmentError>,
    pub error: EnvironmentError,
    /// Earlier error frames retained when a close error replaces their cause.
    pub cause_frames: Vec<RunFailureFrame>,
    /// The replaced cause's handler chain, separate from the new error's chain.
    pub cause_handler_failures: Vec<ErrorHandlerFailure>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorHandlerFailure {
    pub original: u128,
    pub error: EnvironmentError,
}

impl<E> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn record_failure(&mut self, frame: RunFailureFrame) {
        // A callback may catch a reentered failure and return a different error.
        // Only retain the nested report when that same error is propagated.
        let mut report = self
            .runtime
            .last_failure
            .take()
            .filter(|r| r.error == frame.error || frame.cleanup_errors.first() == Some(&r.error))
            .unwrap_or_else(|| RunFailureReport {
                error: frame.error.clone(),
                frames: vec![],
                handler_failures: vec![],
                close_failures: vec![],
            });
        report.error = frame.cleanup_errors.first().unwrap_or(&frame.error).clone();
        report.frames.push(frame);
        self.runtime.last_failure = Some(report);
    }
}

pub(super) fn execution_error(execution: &ReferenceExecution) -> EnvironmentError {
    match &execution.completion {
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
            // A service's original memory fault carries information that the
            // emitter's GuestServiceFault classification intentionally abstracts.
            for event in execution.outcome.events.iter().rev() {
                if let ExecutionEvent::Opaque {
                    fault: Some(error), ..
                } = event
                {
                    return error.clone();
                }
            }
            for event in execution.trace.iter().rev() {
                if let ReferenceTraceEvent::FaultWithValue { kind, value } = event {
                    return EnvironmentError::architectural_fault_with_value(*kind, value.clone());
                }
                if let ReferenceTraceEvent::MemoryFault {
                    kind,
                    access,
                    ordinal,
                    ..
                } = event
                {
                    return EnvironmentError::architectural_memory_fault(*kind, *access, *ordinal);
                }
            }
            EnvironmentError::architectural_fault(exit.kind)
        }
        Err(error) => {
            let mut source: &dyn std::error::Error = error;
            loop {
                if let Some(error) = source.downcast_ref::<EnvironmentError>() {
                    return error.clone();
                }
                match source.source() {
                    Some(next) => source = next,
                    None => break,
                }
            }
            EnvironmentError::failure("Lua lifted execution", error.to_string())
        }
        Ok(ReferenceCompletion::RequirementViolated { reason }) => {
            EnvironmentError::unsupported("Lua modeled domain", *reason)
        }
        other => EnvironmentError::failure("Lua lifted execution", format!("{other:?}")),
    }
}
