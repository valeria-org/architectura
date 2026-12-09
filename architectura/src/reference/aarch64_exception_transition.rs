//! Explicit single-PE exception transition ownership for AArch64.

pub use super::apple_aspsr::AppleApflg;
use super::{bv, contract, gcs_live, undef, GuestEnvironment};
use crate::arm64::{
    apple::apflg,
    gcs::{
        exception_link_register,
        exception_transition::{
            self as arch,
            controls::{Regime, ReturnInstruction, ReturnSelection, ReturnTrap},
            Mode,
        },
        saved_program_status, EXLOCK,
    },
    instruction_exception,
    ordering::fetch::{ContextSynchronization, InstructionBoundary},
    regmap,
    unprivileged::ExceptionLevel::{self, El0, El1, El2, El3},
};
use crate::reference::{
    EnvironmentError, OpaqueInvocation, OpaqueResult, RegisterDelta, StateDelta,
};
use architectura_core::{
    FaultClass, FaultKind, FaultTrigger, RegisterDesc, RegisterWritePolicy, ReservationId,
};

const ALIASES: u64 = arch::NZCV | arch::EXLOCK_MASK | arch::PACM;
const FLAGS: [(u32, u8); 4] = [
    (regmap::N, 31),
    (regmap::Z, 30),
    (regmap::C, 29),
    (regmap::V, 28),
];
const RETURN: &str = "aarch64.system.eret.state";
const AUTH_INPUTS: &str = "aarch64.pauth.exception_return.inputs";
const AUTH_STATE: &str = "aarch64.pauth.exception_return.state";

/// Opt in to a PE with FEAT_GCS, only EL0/EL1, both AArch64. Debug stepping,
/// exception catch, effective implicit error synchronization and BRBE
/// return recording must be inactive. This simple return owner handles
/// effective EOS=0 or an installed local context-synchronization policy.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub status: arch::StatusPolicy,
    pub synchronization: ContextSynchronization,
}

/// Resolved effects and instruction address rules at one physical EL.
#[derive(Clone, Copy, Debug, Default)]
pub struct LevelPolicy {
    pub synchronization: ContextSynchronization,
    pub instruction_address: arch::InstructionAddress,
    /// Set for ordinary EL2 and EL3, including an EL0 regime if configured
    /// to use a single address range by the embedding.
    pub single_address_range: bool,
    /// Effective GCSCR.EXLOCKEN for environments with external GCS controls.
    pub exlock_enabled: bool,
    pub exception_ssbs: bool,
    pub exception_allint: bool,
    /// Effective SPAN and EL2 host-mode qualification for entry.
    pub force_pan: bool,
    /// Effective IsPACMEnabled for this destination EL and regime.
    pub pacm_enabled: bool,
}

/// Resolve AArch64 entry and return across implemented ELs. The driver owns
/// routing, instruction fetch, external memory, and inactive or separately
/// resolved debug, BRBE, SVE-upper and implicit error synchronization effects.
/// ERETA uses the source EL's guest authentication policy. The compatibility
/// status argument of the authentication callback is zero in this profile.
#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub features: arch::StatusFeatures,
    pub regime: Regime,
    pub levels: [LevelPolicy; 4],
    legacy: bool,
    apple_apflg: Option<AppleApflg>,
}

impl Profile {
    pub fn new(features: arch::StatusFeatures, regime: Regime, levels: [LevelPolicy; 4]) -> Self {
        Self {
            features,
            regime,
            levels,
            legacy: false,
            apple_apflg: None,
        }
    }

    /// Select the unguarded M2 APFLG profile, which has no GCS EXLOCK state.
    /// The embedding supplies effective ACTLR and owns live Apple state on
    /// exception entry and the ASPSR fields outside P/A. This profile covers
    /// ordinary AArch64 entry to EL1/EL2 and legal plain ERET from those banks.
    pub fn with_apple_apflg(mut self, apple: AppleApflg) -> Self {
        self.apple_apflg = Some(apple);
        self
    }

    pub(super) fn apple_apflg(self) -> Option<AppleApflg> {
        self.apple_apflg
    }

    fn has_exlock(self) -> bool {
        self.apple_apflg.is_none()
    }

    fn apflg_active(self, env: &mut dyn GuestEnvironment) -> Result<bool, EnvironmentError> {
        Ok(self.apple_apflg.is_some() && read(env, regmap::REG_APPLE_APFLG_ENABLED)? != 0)
    }

    fn status(self, el: ExceptionLevel) -> arch::StatusPolicy {
        let level = self.levels[el as usize];
        arch::StatusPolicy {
            features: self.features,
            exlock_enabled: self.has_exlock() && level.exlock_enabled,
            instruction_address: level.instruction_address,
            exception_ssbs: level.exception_ssbs,
            exception_allint: level.exception_allint,
            force_pan: el != El3 && level.force_pan,
            ..arch::StatusPolicy::default()
        }
    }

    pub(in crate::reference) fn mode(self, bits: u64) -> Option<Mode> {
        Mode::from_pstate(bits).filter(|mode| self.regime.aarch64(mode.exception_level()))
    }
}

impl From<Policy> for Profile {
    fn from(policy: Policy) -> Self {
        let status = policy.status;
        let el1 = LevelPolicy {
            synchronization: policy.synchronization,
            instruction_address: status.instruction_address,
            exlock_enabled: status.exlock_enabled,
            exception_ssbs: status.exception_ssbs,
            exception_allint: status.exception_allint,
            force_pan: status.force_pan,
            pacm_enabled: status.pacm_enabled_el1,
            ..Default::default()
        };
        let el0 = LevelPolicy {
            pacm_enabled: status.pacm_enabled_el0,
            ..el1
        };
        Self {
            features: status.features,
            regime: Regime::default(),
            levels: [el0, el1, LevelPolicy::default(), LevelPolicy::default()],
            legacy: true,
            apple_apflg: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EntryOutcome {
    pub target: u64,
    pub mode: Mode,
    pub effects: StateDelta,
}

#[derive(Clone, Debug)]
pub enum InstructionOutcome {
    Exception {
        exception: instruction_exception::Exception,
        entry: EntryOutcome,
    },
    Halt(instruction_exception::Halt),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Operation {
    Return,
    AuthInputs,
    AuthState,
}

impl Operation {
    pub(super) fn decode(i: OpaqueInvocation<'_>) -> Option<Self> {
        let identity = &i.descriptor.identity;
        match (identity.name.as_str(), identity.revision) {
            (RETURN, 0) => Some(Self::Return),
            (AUTH_INPUTS, 1) => Some(Self::AuthInputs),
            (AUTH_STATE, 1) => Some(Self::AuthState),
            _ => None,
        }
    }

    pub(super) const fn authenticated(self) -> bool {
        !matches!(self, Self::Return)
    }

    pub(super) const fn mutation_bound(self) -> usize {
        match self {
            Self::AuthInputs => 0,
            // Up to nine register writes, plus one actual local monitor clear.
            Self::Return | Self::AuthState => 10,
        }
    }
}

pub(super) fn has_legacy_auth_return(i: OpaqueInvocation<'_>) -> bool {
    matches!(
        Operation::decode(i),
        Some(Operation::AuthInputs | Operation::AuthState)
    )
}

pub(super) fn invoke_legacy_auth_return<E: GuestEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    execute: impl FnOnce(&mut E, OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    let mut descriptor = i.descriptor.clone();
    descriptor.identity.revision = 0;
    if i.descriptor.identity.name == AUTH_INPUTS {
        contract(i, &[32, 64], &[64, 64, 64])?;
        return execute(
            env,
            OpaqueInvocation {
                descriptor: &descriptor,
                ..i
            },
        );
    }
    contract(i, &[32, 64, 64, 64], &[64])?;
    descriptor.outputs.clear();
    let mut response = execute(
        env,
        OpaqueInvocation {
            descriptor: &descriptor,
            ..i
        },
    )?;
    if response.fault.is_none() {
        if !response.outputs.is_empty() {
            return Err(EnvironmentError::failure(
                "AArch64 ERETA",
                "invalid revision-0 output",
            ));
        }
        // The previous graph consumed the PAC result directly after the
        // complete v0 guest state callback.
        response.outputs.push(i.arguments[1].clone());
    }
    Ok(response)
}

fn read(env: &mut dyn GuestEnvironment, register: RegisterDesc) -> Result<u64, EnvironmentError> {
    Ok(env.read_register(register)?.low_u64())
}

pub(super) fn write(
    env: &mut dyn GuestEnvironment,
    effects: &mut StateDelta,
    register: RegisterDesc,
    value: u64,
) -> Result<(), EnvironmentError> {
    let value = bv(value, register.bits);
    let policy = RegisterWritePolicy::Default;
    let previous = env.write_register(register, &value, policy)?;
    effects.registers.push(RegisterDelta {
        register,
        previous,
        value,
        policy,
    });
    Ok(())
}

pub(super) fn current(
    env: &mut dyn GuestEnvironment,
    profile: Profile,
) -> Result<(u64, Mode), EnvironmentError> {
    let bits = read(env, arch::PSTATE)?;
    let mode = profile.mode(bits).ok_or_else(|| {
        EnvironmentError::unsupported(
            "AArch64 exception transition",
            "the current mode is outside the configured AArch64 levels",
        )
    })?;
    Ok((bits, mode))
}

fn status(
    env: &mut dyn GuestEnvironment,
    packed: u64,
    profile: Profile,
) -> Result<u64, EnvironmentError> {
    let mut bits = packed & !ALIASES;
    for (flag, shift) in FLAGS {
        bits |= read(env, regmap::flag(flag))? << shift;
    }
    if profile.has_exlock() {
        bits |= read(env, EXLOCK)? << 34;
    }
    if profile.features.pauth_lr {
        bits |= read(env, regmap::REG_PACM)? << 35;
    }
    Ok(bits)
}

pub(super) fn stack_swap(
    env: &mut dyn GuestEnvironment,
    source: Mode,
    destination: Mode,
) -> Result<Option<(RegisterDesc, u64, u64)>, EnvironmentError> {
    let old = source.stack_bank();
    let new = destination.stack_bank();
    if old == new {
        return Ok(None);
    }
    // Snapshot both before any state writes. The active SP is the authority
    // for the active bank until a transition saves it to that bank's cell.
    Ok(Some((old, read(env, regmap::REG_SP)?, read(env, new)?)))
}

fn write_status(
    env: &mut dyn GuestEnvironment,
    effects: &mut StateDelta,
    profile: Profile,
    bits: u64,
    swap: Option<(RegisterDesc, u64, u64)>,
) -> Result<(), EnvironmentError> {
    if profile.has_exlock() {
        write(env, effects, EXLOCK, (bits >> 34) & 1)?;
    }
    write(env, effects, arch::PSTATE, bits & !ALIASES)?;
    for (flag, shift) in FLAGS {
        write(env, effects, regmap::flag(flag), (bits >> shift) & 1)?;
    }
    if profile.features.pauth_lr {
        write(env, effects, regmap::REG_PACM, (bits >> 35) & 1)?;
    }
    if let Some((old, old_value, new_value)) = swap {
        write(env, effects, old, old_value)?;
        write(env, effects, regmap::REG_SP, new_value)?;
    }
    Ok(())
}

/// Deliver a routed AArch64 exception. The embedding owns external exception
/// actions. This transition publishes local GCS state at the target EIS.
pub(in crate::reference) fn enter(
    env: &mut crate::reference::ConcreteEnvironment,
    profile: Profile,
    live: Option<&mut gcs_live::Policy>,
    target_el: ExceptionLevel,
    request: arch::EntryRequest,
    instruction: Option<instruction_exception::Exception>,
) -> Result<EntryOutcome, EnvironmentError> {
    if matches!(request.vector, arch::Vector::Irq | arch::Vector::Fiq)
        && (request.esr.is_some() || request.far.is_some())
    {
        return Err(EnvironmentError::failure(
            "AArch64 exception entry",
            "IRQ/FIQ do not report ESR or FAR",
        ));
    }
    let (packed, mode) = current(env, profile)?;
    let source_el = mode.exception_level();
    let target_mode = Mode::handler(target_el)
        .filter(|_| profile.regime.aarch64(target_el) && target_el as u8 >= source_el as u8)
        .ok_or_else(|| {
            EnvironmentError::failure("AArch64 exception entry", "invalid routed exception level")
        })?;
    let bank = arch::exception_registers(target_el).expect("privileged exception level");
    let level = profile.levels[target_el as usize];
    let mut policy = profile.status(target_el);
    let mut next_live = live.as_deref().copied();
    if let Some(live) = &mut next_live {
        if level
            .synchronization
            .synchronizes_context(instruction.map_or(
                InstructionBoundary::OtherExceptionEntry,
                instruction_exception::Exception::boundary,
            ))
        {
            live.synchronize();
        }
        if source_el == target_el && profile.has_exlock() {
            policy.exlock_enabled = live.exlock_enabled(env, source_el)?;
        }
    }
    let before = status(env, packed, profile)?;
    let clear_step = instruction.is_some_and(|entry| entry.advance_software_step);
    let clear_pacm = profile.features.pauth_lr
        && instruction
            .is_some_and(|entry| entry.cause == instruction_exception::Cause::ServiceCall);
    let source = before
        & !(if clear_step { arch::SS } else { 0 })
        & !(if clear_pacm { arch::PACM } else { 0 });
    let vector = read(env, bank.vbar)?;
    let plan = policy.entry_to(
        source,
        mode,
        vector,
        request,
        arch::EntryRoute {
            mode: target_mode,
            lower_aarch32: profile.regime.lower_vector_is_aarch32(source_el, target_el),
            save_virtual_el2: profile.regime.save_virtual_el2(source_el, target_el),
            single_range: level.single_address_range,
        },
    );
    let swap = stack_swap(env, mode, target_mode)?;
    let apple_save = if profile.apflg_active(env)? {
        let register = apflg::saved_status(target_el).ok_or_else(|| {
            EnvironmentError::unsupported(
                "Apple APFLG entry",
                "no measured ASPSR bank at the target EL",
            )
        })?;
        let previous = read(env, register)?;
        let flags = read(env, regmap::REG_APPLE_APFLG_FLAGS)?;
        Some((
            register,
            (previous & !apflg::SAVED_MASK) | (flags << apflg::SAVED_SHIFT),
        ))
    } else {
        None
    };
    let mut effects = StateDelta::default();
    if clear_step && packed & arch::SS != 0 {
        write(env, &mut effects, arch::PSTATE, packed & !arch::SS)?;
    }
    if clear_pacm {
        write(env, &mut effects, regmap::REG_PACM, 0)?;
    }
    if let Some(esr) = request.esr {
        write(env, &mut effects, bank.esr, esr)?;
    }
    if let Some(far) = request.far {
        write(env, &mut effects, bank.far, far)?;
    }
    // EXLOCK and the new mode precede the bank writes. The saved value was
    // computed from old PSTATE. Other entry status fields are final here.
    if profile.has_exlock() {
        write(env, &mut effects, EXLOCK, (plan.pstate >> 34) & 1)?;
    }
    let old_fields = source & !(0x1f | ALIASES);
    write(
        env,
        &mut effects,
        arch::PSTATE,
        old_fields | target_mode as u64,
    )?;
    if let Some((old, old_value, new_value)) = swap {
        write(env, &mut effects, old, old_value)?;
        write(env, &mut effects, regmap::REG_SP, new_value)?;
    }
    write(
        env,
        &mut effects,
        saved_program_status(target_el).unwrap(),
        plan.spsr,
    )?;
    if let Some((register, value)) = apple_save {
        write(env, &mut effects, register, value)?;
    }
    write(
        env,
        &mut effects,
        exception_link_register(target_el).unwrap(),
        plan.elr,
    )?;
    write(env, &mut effects, arch::PSTATE, plan.pstate & !ALIASES)?;
    if profile.features.pauth_lr && !clear_pacm {
        write(env, &mut effects, regmap::REG_PACM, 0)?;
    }
    if let (Some(slot), Some(next)) = (live, next_live) {
        *slot = next;
    }
    Ok(EntryOutcome {
        target: plan.target,
        mode: target_mode,
        effects,
    })
}

pub(super) fn invoke(
    env: &mut dyn GuestEnvironment,
    hints: &mut Option<super::super::aarch64_hints::HintState>,
    live: Option<&mut gcs_live::Policy>,
    profile: Profile,
    i: OpaqueInvocation<'_>,
    operation: Operation,
) -> Result<OpaqueResult, EnvironmentError> {
    let (inputs, outputs): (&[u16], &[u16]) = match operation {
        Operation::Return => (&[32, 64, 64], &[64]),
        Operation::AuthInputs => (&[32, 64], &[64, 64, 64]),
        Operation::AuthState => (&[32, 64, 64, 64], &[64]),
    };
    contract(i, inputs, outputs)?;
    let word = i.arguments[0].low_u64() as u32;
    let form = ReturnInstruction::from_word(word)
        .filter(|&form| (operation == Operation::Return) == (form == ReturnInstruction::Plain))
        .ok_or_else(|| {
            EnvironmentError::failure(
                "AArch64 exception return",
                "encoding disagrees with return binding",
            )
        })?;
    let (packed, mode) = current(env, profile)?;
    let source_el = mode.exception_level();
    if source_el == El0 {
        return Ok(OpaqueResult {
            outputs: Vec::new(),
            effects: Some(StateDelta::default()),
            fault: Some(undef()),
        });
    }
    let elr_register = exception_link_register(source_el).expect("privileged return level");
    let spsr_register = saved_program_status(source_el).expect("privileged return level");
    let mut saved = None;
    if operation != Operation::AuthState {
        let trapped = match profile.regime.early_return_trap(source_el) {
            ReturnTrap::None => false,
            ReturnTrap::El2 => true,
            ReturnTrap::El2IfSavedElBelowEl2 => {
                let spsr = read(env, spsr_register)?;
                saved = Some(spsr);
                spsr & 8 == 0
            }
        };
        if trapped {
            return Ok(OpaqueResult {
                outputs: Vec::new(),
                effects: Some(StateDelta::default()),
                fault: Some(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(
                        "aarch64.eret.trap_el2",
                        FaultTrigger::Privileged,
                        FaultClass::Fault,
                    ),
                    bv(u64::from(form.trap_esr()), 32),
                )),
            });
        }
    }
    if operation == Operation::AuthInputs {
        let target = read(env, elr_register)?;
        let modifier = read(env, regmap::REG_SP)?;
        let spsr = if profile.legacy {
            read(env, spsr_register)?
        } else {
            0
        };
        return Ok(OpaqueResult {
            outputs: vec![bv(target, 64), bv(modifier, 64), bv(spsr, 64)],
            effects: Some(StateDelta::default()),
            fault: None,
        });
    }
    let target = if operation == Operation::AuthState {
        i.arguments[1].low_u64()
    } else {
        read(env, elr_register)?
    };
    // Both operands of AArch64_ExceptionReturn are captured before it
    // synchronizes context, and SPSR follows authentication on ERETA.
    let spsr = match saved {
        Some(spsr) => spsr,
        None => read(env, spsr_register)?,
    };
    let mut source_policy = profile.status(source_el);
    let synchronize = profile.levels[source_el as usize]
        .synchronization
        .synchronizes_context(InstructionBoundary::ExceptionReturn);
    let mut next_live = live.as_deref().copied();
    if synchronize && profile.legacy && next_live.is_none() {
        return Err(EnvironmentError::unsupported(
            "AArch64 exception return",
            "context-synchronizing returns need a whole guest owner",
        ));
    }
    env.preflight_reservation_clear(ReservationId(0))?;
    if let Some(live) = &mut next_live {
        if synchronize {
            live.synchronize();
        }
        if profile.has_exlock() {
            source_policy.exlock_enabled = live.exlock_enabled(env, source_el)?;
        }
    }
    let source = status(env, packed, profile)?;
    let selected =
        match profile
            .regime
            .select_return(source, mode, spsr, source_policy.exlock_enabled)
        {
            ReturnSelection::Aarch64(target) => Some(target),
            ReturnSelection::Illegal => None,
            ReturnSelection::Aarch32 => {
                return Err(EnvironmentError::unsupported(
                    "AArch64 exception return",
                    "a valid AArch32 target needs the complete guest return binding",
                ));
            }
        };
    let destination = selected.unwrap_or(mode).exception_level();
    let level = profile.levels[destination as usize];
    let plan = profile.status(destination).return_to(
        source,
        mode,
        spsr,
        target,
        arch::ReturnRoute {
            mode: selected,
            pacm_enabled: level.pacm_enabled,
            single_range: level.single_address_range,
        },
    );
    let swap = stack_swap(env, mode, plan.mode)?;
    let restore_apple_flags = match profile
        .apple_apflg
        .and_then(|apple| apple.guest_eret_restores)
    {
        Some(restore) if source_el == El2 && matches!(destination, El0 | El1) => restore,
        _ => profile.apflg_active(env)?,
    };
    let apple_restore = if restore_apple_flags {
        let register = apflg::saved_status(source_el)
            .filter(|_| !plan.illegal)
            .ok_or_else(|| {
                EnvironmentError::unsupported(
                    "Apple APFLG return",
                    "no measured ASPSR transfer for this return",
                )
            })?;
        Some((read(env, register)? & apflg::SAVED_MASK) >> apflg::SAVED_SHIFT)
    } else {
        None
    };
    let mut effects = StateDelta::default();
    write_status(env, &mut effects, profile, plan.pstate, swap)?;
    if let Some(flags) = apple_restore {
        write(env, &mut effects, regmap::REG_APPLE_APFLG_FLAGS, flags)?;
    }
    env.clear_reservation(ReservationId(0))?;
    effects.reservation_clears.push(ReservationId(0));
    hints.get_or_insert_with(Default::default).signal_event();
    if let (Some(slot), Some(next)) = (live, next_live) {
        *slot = next;
    }
    Ok(OpaqueResult {
        outputs: vec![bv(plan.target, 64)],
        effects: Some(effects),
        fault: None,
    })
}
