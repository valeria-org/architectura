//! Per-PE event-register and wait policy for the reference guest.

use super::{BitVector, EnvironmentError, OpaqueInvocation, OpaqueResult, StateDelta};
use architectura_core::{FaultClass, FaultKind, FaultTrigger};

#[path = "aarch64_wfx_traps.rs"]
pub mod traps;

/// A wait instruction whose immediate completion check did not succeed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitKind {
    Event,
    Interrupt,
}

/// The effective destination of a trapped wait, after guest routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitTrapTarget {
    El1,
    El2,
    El3,
}

/// Which result the embedding selects for a wait after its fast path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitResolution {
    Complete,
    /// A signal set the Event Register during a suspended WFE or WFET.
    EventWakeup,
    Trap(WaitTrapTarget),
    Undefined,
}

/// Completion policy for waits without an immediate architectural wakeup.
#[derive(Clone, Copy, Debug, Default)]
pub enum WaitPolicy {
    /// Select Arm's allowed early completion without entering low power.
    #[default]
    Complete,
    /// The embedding supplies trap, timing and scheduler decisions.
    Resolve(fn(WaitKind) -> Result<WaitResolution, EnvironmentError>),
}

/// The effective virtual count at the executing EL, including counter
/// offsets selected by the embedding. The sampler is called only if the
/// event-register or interrupt fast path did not complete the instruction.
#[derive(Clone, Copy, Debug)]
pub enum VirtualCounter {
    Snapshot(u64),
    Sample(fn() -> u64),
}

/// A WFET or WFIT with a future absolute deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimedWaitRequest {
    pub kind: WaitKind,
    pub deadline: u64,
    pub counter: u64,
    /// Encoding of the timeout source register.
    pub register: u8,
    /// Effective pending-interrupt state for platforms that use it as an
    /// additional WFET wakeup condition. WFIT already checks it on entry.
    pub interrupt_pending: bool,
}

/// Optional FEAT_WFxT support. The resolver can route a trap, apply a WFE
/// trap delay, or suspend until a wakeup or the virtual counter reaches the
/// deadline. Without a resolver, select early completion in a nontrapping
/// guest. The caller owns timer progression and exception entry.
#[derive(Clone, Copy, Debug)]
pub struct TimedWait {
    pub counter: VirtualCounter,
    pub resolve: Option<fn(TimedWaitRequest) -> Result<WaitResolution, EnvironmentError>>,
    /// The resolved Halted() and Unpredictable_WFxTDEBUG decision. Select
    /// this only for an instruction executing in the Halted debug state.
    pub halted_as_nop: bool,
}

/// Implementation-defined Event Register state when a suspended WFE resumes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EventOnResume {
    #[default]
    Clear,
    Retain,
}

/// Notifications with no explicit memory effects. The embedding owns any
/// propagation to other PEs and any software-thread scheduling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintNotification {
    BroadcastEvent,
    Yield,
}

/// Optional state for one reference PE. For a multiprocessor guest, route
/// BroadcastEvent notifications to the other PEs' signal_event methods.
#[derive(Clone, Debug, Default)]
pub struct HintState {
    event_register: bool,
    interrupt_pending: bool,
    pub wait: WaitPolicy,
    pub timed_wait: Option<TimedWait>,
    /// Opt in to resolved architectural trap controls before scheduling.
    /// None preserves trap decisions supplied by the existing resolvers.
    pub wait_traps: Option<traps::TrapPolicy>,
    pub event_on_resume: EventOnResume,
    pub notify: Option<fn(HintNotification)>,
}

#[derive(Clone, Copy)]
pub(super) enum Hint {
    Wfe,
    Wfi,
    Timed(WaitKind),
    Sev,
    Sevl,
    Yield,
}

impl Hint {
    pub(super) fn decode(invocation: OpaqueInvocation<'_>) -> Option<Self> {
        if invocation.descriptor.identity.revision != 0 {
            return None;
        }
        Some(match invocation.descriptor.identity.name.as_str() {
            "aarch64.hint.wfe" => Self::Wfe,
            "aarch64.hint.wfi" => Self::Wfi,
            "aarch64.system.wfet.binding" => Self::Timed(WaitKind::Event),
            "aarch64.system.wfit.binding" => Self::Timed(WaitKind::Interrupt),
            "aarch64.hint.sev" => Self::Sev,
            "aarch64.hint.sevl" => Self::Sevl,
            "YIELD" => Self::Yield,
            _ => return None,
        })
    }

    pub(super) fn inputs(self) -> &'static [u16] {
        match self {
            Self::Timed(_) => &[32, 64, 64, 64, 64],
            _ => &[],
        }
    }
}

impl HintState {
    pub fn event_register(&self) -> bool {
        self.event_register
    }

    /// Latch an architectural event from the embedding's event sources.
    pub fn signal_event(&mut self) {
        self.event_register = true;
    }

    /// Update the effective AArch64_InterruptPending result. WFI observes
    /// this state without acknowledging or clearing an interrupt.
    pub fn set_interrupt_pending(&mut self, pending: bool) {
        self.interrupt_pending = pending;
    }

    pub(super) fn accepts(&self, hint: Hint) -> bool {
        !matches!(hint, Hint::Timed(_)) || self.timed_wait.is_some()
    }

    pub(super) fn invoke(
        &mut self,
        hint: Hint,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let fault = match hint {
            Hint::Timed(_) if self.timed_wait.is_some_and(|timed| timed.halted_as_nop) => None,
            Hint::Wfe | Hint::Timed(WaitKind::Event)
                if std::mem::take(&mut self.event_register) =>
            {
                None
            }
            Hint::Wfe => self.resolve(WaitKind::Event)?,
            Hint::Wfi | Hint::Timed(WaitKind::Interrupt) if self.interrupt_pending => None,
            Hint::Wfi => self.resolve(WaitKind::Interrupt)?,
            Hint::Timed(kind) => self.resolve_timed(kind, invocation)?,
            Hint::Sev => {
                self.signal_event();
                if let Some(notify) = self.notify {
                    notify(HintNotification::BroadcastEvent);
                }
                None
            }
            Hint::Sevl => {
                self.signal_event();
                None
            }
            Hint::Yield => {
                if let Some(notify) = self.notify {
                    notify(HintNotification::Yield);
                }
                None
            }
        };
        Ok(OpaqueResult {
            outputs: Vec::new(),
            effects: Some(StateDelta::default()),
            fault,
        })
    }

    fn resolve(&mut self, kind: WaitKind) -> Result<Option<EnvironmentError>, EnvironmentError> {
        if let Some(policy) = self.wait_traps
            && let Some(result) = policy.resolve(kind, None)?
        {
            return self.finish_wait(kind, None, result);
        }
        let result = match self.wait {
            WaitPolicy::Complete => WaitResolution::Complete,
            WaitPolicy::Resolve(resolve) => resolve(kind)?,
        };
        self.finish_scheduled_wait(kind, None, result)
    }

    fn resolve_timed(
        &mut self,
        kind: WaitKind,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<EnvironmentError>, EnvironmentError> {
        let timed = self.timed_wait.ok_or_else(|| {
            EnvironmentError::unsupported("AArch64 WFxT", "virtual counter is unconfigured")
        })?;
        let counter = match timed.counter {
            VirtualCounter::Snapshot(value) => value,
            VirtualCounter::Sample(sample) => sample(),
        };
        let deadline = invocation.arguments[1].low_u64();
        if counter >= deadline {
            return Ok(None);
        }
        let register = (invocation.arguments[0].low_u64() & 31) as u8;
        let request = TimedWaitRequest {
            kind,
            deadline,
            counter,
            register,
            interrupt_pending: self.interrupt_pending,
        };
        if let Some(policy) = self.wait_traps
            && let Some(result) = policy.resolve(kind, Some(request))?
        {
            return self.finish_wait(kind, Some(register), result);
        }
        let result = match timed.resolve {
            Some(resolve) => resolve(request)?,
            None => WaitResolution::Complete,
        };
        self.finish_scheduled_wait(kind, Some(register), result)
    }

    fn finish_scheduled_wait(
        &mut self,
        kind: WaitKind,
        register: Option<u8>,
        result: WaitResolution,
    ) -> Result<Option<EnvironmentError>, EnvironmentError> {
        if self.wait_traps.is_some()
            && matches!(result, WaitResolution::Trap(_) | WaitResolution::Undefined)
        {
            return Err(EnvironmentError::failure(
                "AArch64 wait scheduler",
                "the selected architectural trap controls admit this wait",
            ));
        }
        self.finish_wait(kind, register, result)
    }

    fn finish_wait(
        &mut self,
        kind: WaitKind,
        timeout_register: Option<u8>,
        result: WaitResolution,
    ) -> Result<Option<EnvironmentError>, EnvironmentError> {
        Ok(match result {
            WaitResolution::Complete => None,
            WaitResolution::EventWakeup if kind == WaitKind::Event => {
                self.event_register = self.event_on_resume == EventOnResume::Retain;
                None
            }
            WaitResolution::EventWakeup => {
                return Err(EnvironmentError::failure(
                    "AArch64 interrupt wait",
                    "an event-register signal alone cannot complete this wait",
                ))
            }
            WaitResolution::Trap(target) => {
                let name = match target {
                    WaitTrapTarget::El1 => "aarch64.hint.wfx.el1",
                    WaitTrapTarget::El2 => "aarch64.hint.wfx.el2",
                    WaitTrapTarget::El3 => "aarch64.hint.wfx.el3",
                };
                // EC=0x01, IL=1, CV=1, COND=0b1110. Timed WFx sets TI[1],
                // RV and the encoded timeout register.
                let mut esr = 0x07e0_0000 | u64::from(kind == WaitKind::Event);
                if let Some(register) = timeout_register {
                    esr |= (u64::from(register) << 5) | 0b110;
                }
                Some(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(name, FaultTrigger::Privileged, FaultClass::Fault),
                    BitVector::from_u64(esr, 32).unwrap(),
                ))
            }
            WaitResolution::Undefined => {
                Some(EnvironmentError::architectural_fault(FaultKind::new(
                    "aarch64.hint.wfx.undefined",
                    FaultTrigger::Undefined,
                    FaultClass::Fault,
                )))
            }
        })
    }
}
