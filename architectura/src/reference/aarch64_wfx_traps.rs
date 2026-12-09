//! A64 WFx routing and effective event-trap delay from Arm September 2026.

use super::{TimedWaitRequest, WaitKind, WaitResolution, WaitTrapTarget};
use crate::{arm64::unprivileged::ExceptionLevel, reference::EnvironmentError};

/// Effective instruction trap enables. The OS values use the inverse
/// polarity of SCTLR.nTWE/nTWI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrapEnables {
    pub event: bool,
    pub interrupt: bool,
}

impl TrapEnables {
    fn for_wait(self, kind: WaitKind) -> bool {
        match kind {
            WaitKind::Event => self.event,
            WaitKind::Interrupt => self.interrupt,
        }
    }
}

/// Effective enabled FEAT_TWED delay field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwedDelay(u8);

impl TwedDelay {
    pub const fn from_field(field: u8) -> Option<Self> {
        if field < 16 {
            Some(Self(field))
        } else {
            None
        }
    }

    pub const fn minimum_cycles(self) -> u32 {
        1 << (self.0 + 8)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrapSettings {
    pub enables: TrapEnables,
    /// Effective FEAT_TWED/TWEDEn. None selects immediate trapping when
    /// the feature or delay control is disabled.
    pub event_delay: Option<TwedDelay>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hypervisor {
    pub settings: TrapSettings,
    /// HCR_EL2().TGE after establishing EL2Enabled() for this context.
    pub tge: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SecureDebug {
    #[default]
    Trap,
    /// EL3SDDUndef(), without higher-priority EL3 admission.
    Undefined,
    /// EL3SDDUndefPriority(). This also implies EL3SDDUndef().
    PriorityUndefined,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Monitor {
    pub settings: TrapSettings,
    pub debug: SecureDebug,
}

/// Effective AArch64 context for AArch64_CheckForWFxTrap. The embedding
/// updates this snapshot when the PE's executing context or controls change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrapControls {
    pub current_el: ExceptionLevel,
    /// IsInHost() for the executing PE.
    pub in_host: bool,
    /// The resolved SCTLR_ELx admission and WFE delay for OS traps.
    /// The latter is banked through SCTLR_EL2 when IsInHost().
    pub os: TrapSettings,
    /// None means EL2Enabled() is false in the current security state.
    pub el2: Option<Hypervisor>,
    /// None means HaveEL(EL3) is false.
    pub el3: Option<Monitor>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrapPlan {
    /// Raw AArch64_CheckForWFxTrap target before any TGE redirection. This
    /// pays the trap delay from the selected bank.
    pub selected: WaitTrapTarget,
    /// Routed architectural exception, or UNDEFINED under EL3 secure debug.
    pub resolution: WaitResolution,
    pub delay: Option<TwedDelay>,
}

impl TrapControls {
    pub fn plan(self, kind: WaitKind) -> Option<TrapPlan> {
        use ExceptionLevel::{El0, El1, El3};

        let monitor = self
            .el3
            .filter(|el3| self.current_el != El3 && el3.settings.enables.for_wait(kind));
        let os = (self.current_el == El0 && self.os.enables.for_wait(kind)).then_some(self.os);
        let hypervisor = self.el2.filter(|el2| {
            matches!(self.current_el, El0 | El1)
                && !self.in_host
                && el2.settings.enables.for_wait(kind)
        });
        let monitor_settings = |el3: Monitor| (WaitTrapTarget::El3, el3.settings);
        let (selected, settings) = monitor
            .filter(|el3| el3.debug == SecureDebug::PriorityUndefined)
            .map(monitor_settings)
            .or_else(|| os.map(|os| (WaitTrapTarget::El1, os)))
            .or_else(|| hypervisor.map(|el2| (WaitTrapTarget::El2, el2.settings)))
            .or_else(|| monitor.map(monitor_settings))?;
        let resolution = match selected {
            WaitTrapTarget::El1 if self.el2.is_some_and(|el2| el2.tge) => {
                WaitResolution::Trap(WaitTrapTarget::El2)
            }
            WaitTrapTarget::El3 if monitor.is_some_and(|el3| el3.debug != SecureDebug::Trap) => {
                WaitResolution::Undefined
            }
            target => WaitResolution::Trap(target),
        };
        let delay = match kind {
            WaitKind::Event => settings.event_delay,
            WaitKind::Interrupt => None,
        };
        Some(TrapPlan {
            selected,
            resolution,
            delay,
        })
    }
}

/// A pending WFE or WFET trap using FEAT_TWED. The embedding resolves how
/// the PE progresses through the delay and any implementation-dependent
/// continued delay. For WFET it also has the sampled timer context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelayedTrapRequest {
    pub selected: WaitTrapTarget,
    pub minimum_cycles: u32,
    pub timed: Option<TimedWaitRequest>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelayResolution {
    /// The PE did not resume through WaitForEvent before trap delay expired.
    Expired,
    /// The guest selected an early resumption with no event latched.
    Resumed,
    /// A signal set the Event Register during the delayed wait.
    EventWakeup,
}

pub type DelayResolver = fn(DelayedTrapRequest) -> Result<DelayResolution, EnvironmentError>;

/// Opt in to the architectural trap hierarchy. A selected enabled delay
/// requires a resolver. Nontrapping waits still use the configured scheduler.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrapPolicy {
    pub controls: TrapControls,
    pub resolve_delay: Option<DelayResolver>,
}

impl TrapPolicy {
    pub(super) fn resolve(
        self,
        kind: WaitKind,
        timed: Option<TimedWaitRequest>,
    ) -> Result<Option<WaitResolution>, EnvironmentError> {
        let Some(plan) = self.controls.plan(kind) else {
            return Ok(None);
        };
        let Some(delay) = plan.delay else {
            return Ok(Some(plan.resolution));
        };
        let resolve = self.resolve_delay.ok_or_else(|| {
            EnvironmentError::unsupported(
                "AArch64 WFE trap delay",
                "no event/timing owner is installed",
            )
        })?;
        let outcome = resolve(DelayedTrapRequest {
            selected: plan.selected,
            minimum_cycles: delay.minimum_cycles(),
            timed,
        })?;
        Ok(Some(match outcome {
            DelayResolution::Expired => plan.resolution,
            DelayResolution::Resumed => WaitResolution::Complete,
            DelayResolution::EventWakeup => WaitResolution::EventWakeup,
        }))
    }
}
