//! Opt-in successful GXF plans in the concrete reference guest.
//!
//! The policy resolves hardware admission and all live control choices. This
//! adapter commits only checked register effects. Guests whose transition
//! needs memory/device mutations or a different fault policy can keep using
//! the existing complete GENTER/GEXIT service.

use super::contract;
use crate::arm64::{
    ARM64_MANIFEST,
    apple::{Operation, gxf},
    regmap,
};
use crate::reference::{
    BitVector, ConcreteEnvironment, EnvironmentError, OpaqueInvocation, OpaqueResult,
    RegisterDelta, StateDelta,
};
use architectura_core::{RegisterDesc, RegisterRole, RegisterWritePolicy};
use std::collections::BTreeSet;

const GENTER: &str = "aarch64.apple.genter.binding";
const GEXIT: &str = "aarch64.apple.gexit.binding";
const FIXED_MUTATION_BOUND: usize = 10;
const PSTATE_MODE_MASK: u64 = 0x1f;
const AARCH64_EL1H: u64 = 0x05;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StackBankPolicy {
    pub el1h_genter: bool,
    pub qemu_sptm_gexit: bool,
}

pub(crate) fn owns(invocation: OpaqueInvocation<'_>) -> bool {
    invocation.descriptor.identity.revision == 0
        && matches!(invocation.descriptor.identity.name.as_str(), GENTER | GEXIT)
}

/// The guest's effective privilege and live PSTATE immediately before GXF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    pub level: gxf::Level,
    pub pstate: u64,
}

/// A replacement of SP or a full-width scalar system register for a
/// resolved stack or permission update.
#[derive(Clone, Debug)]
pub struct RegisterUpdate {
    pub register: RegisterDesc,
    pub value: BitVector,
}

pub type Admission =
    fn(&ConcreteEnvironment, gxf::Instruction) -> Result<Option<Context>, EnvironmentError>;

pub type ResolveEntry = fn(
    &ConcreteEnvironment,
    gxf::Instruction,
    gxf::ExecutionState,
    gxf::Bank,
    u8,
) -> Option<gxf::EntryResolution<Vec<RegisterUpdate>>>;

pub type ResolveExit = fn(
    &ConcreteEnvironment,
    gxf::Instruction,
    gxf::ExecutionState,
    gxf::SavedState,
    bool,
) -> Option<gxf::ControlUpdate<Vec<RegisterUpdate>>>;

/// Selects only checked, same-level AArch64 transitions. The admission
/// function may return a resolved pre-transition architectural fault. The
/// entry/exit functions resolve PSTATE and prepare all required SP/SPRR
/// register effects before the adapter commits anything.
///
/// An embedding admits a transition only where its memory profile already
/// implements the resolved permissions. This adapter does not install a
/// page-permission policy. Bank cells are the effective GL1 and GL2 banks
/// after the embedding resolves implementation-defined system-register aliases.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub admit: Admission,
    pub enter: ResolveEntry,
    pub exit: ResolveExit,
    pub max_platform_register_writes: u8,
}

struct Resolved<'a> {
    env: &'a ConcreteEnvironment,
    policy: Policy,
}

impl gxf::ResolvedPolicy for Resolved<'_> {
    type StackAndPermissions = Vec<RegisterUpdate>;

    fn enter(
        &self,
        instruction: gxf::Instruction,
        state: gxf::ExecutionState,
        bank: gxf::Bank,
        immediate: u8,
    ) -> Option<gxf::EntryResolution<Self::StackAndPermissions>> {
        (self.policy.enter)(self.env, instruction, state, bank, immediate)
    }

    fn exit(
        &self,
        instruction: gxf::Instruction,
        state: gxf::ExecutionState,
        saved: gxf::SavedState,
        guarded: bool,
    ) -> Option<gxf::ControlUpdate<Self::StackAndPermissions>> {
        (self.policy.exit)(self.env, instruction, state, saved, guarded)
    }
}

impl Policy {
    pub(crate) fn max_mutations(
        self,
        invocation: OpaqueInvocation<'_>,
        stack_banks: StackBankPolicy,
    ) -> usize {
        let stack_updates = match invocation.descriptor.identity.name.as_str() {
            GENTER if stack_banks.el1h_genter => 2,
            GEXIT if stack_banks.qemu_sptm_gexit => 2,
            _ => 0,
        };
        FIXED_MUTATION_BOUND + usize::from(self.max_platform_register_writes) + stack_updates
    }

    pub(crate) fn invoke(
        self,
        stack_banks: StackBankPolicy,
        env: &mut ConcreteEnvironment,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        contract(invocation, &[32, 64, 64, 64], &[64])?;
        let [word, operand, pc, next_pc] = invocation.arguments else {
            unreachable!("validated GXF argument shape");
        };
        let word = word.low_u64() as u32;
        let name = invocation.descriptor.identity.name.as_str();
        let kind = Operation::decode(word);
        if !matches!(
            (name, kind),
            (GENTER, Some(Operation::Enter(_))) | (GEXIT, Some(Operation::Exit))
        ) || operand.low_u64() != 0
        {
            return Err(unsupported("identity, encoding, or operand mismatch"));
        }
        let instruction = gxf::Instruction {
            word,
            pc: pc.low_u64(),
            next_pc: next_pc.low_u64(),
        };
        let context = match (self.admit)(env, instruction) {
            Ok(Some(context)) => context,
            Ok(None) => return Err(unsupported("the guest did not resolve GXF admission")),
            Err(
                fault @ (EnvironmentError::ArchitecturalFault { .. }
                | EnvironmentError::ArchitecturalValueFault { .. }),
            ) => {
                return Ok(OpaqueResult {
                    outputs: Vec::new(),
                    effects: Some(StateDelta::default()),
                    fault: Some(fault),
                });
            }
            Err(error) => return Err(error),
        };
        let registers = regmap::gxf_bank(context.level);
        let state = gxf::ExecutionState {
            level: context.level,
            guarded: read(env, regmap::REG_GXF_CURRENT_G)? != 0,
            pstate: context.pstate,
        };
        let bank = gxf::Bank {
            entry_pc: read(env, registers.entry)?,
            saved: gxf::SavedState {
                spsr: read(env, registers.spsr)?,
                aspsr: read(env, registers.aspsr)?,
                esr: read(env, registers.esr)?,
                elr: read(env, registers.elr)?,
            },
        };
        let resolved = Resolved { env, policy: self };
        let plan = gxf::prepare_bank(instruction, state, bank, &resolved)
            .ok_or_else(|| unsupported("unresolved or unsupported guarded transition"))?;
        let mut writes = plan.active.stack_and_permissions;
        self.check_platform_writes(&writes)?;
        let stack = if stack_banks.el1h_genter
            && plan.saved.is_some()
            && state.level == gxf::Level::El1
            && state.pstate & PSTATE_MODE_MASK == AARCH64_EL1H
            && plan.active.pstate & PSTATE_MODE_MASK == AARCH64_EL1H
        {
            Some((
                regmap::gxf_stack(gxf::Level::El1, false),
                regmap::gxf_stack(gxf::Level::El1, true),
            ))
        } else if stack_banks.qemu_sptm_gexit && plan.saved.is_none() {
            qemu_sptm_gexit_banks(state, bank.saved, plan.active.pstate, plan.guarded)
        } else {
            None
        };
        if let Some((source, target)) = stack {
            let stack_writes = stack_bank_writes(env, source, target, &writes)?;
            writes.extend(stack_writes);
        }
        if let Some(saved) = plan.saved {
            writes.extend([
                update(registers.spsr, saved.spsr),
                update(registers.aspsr, saved.aspsr),
                update(registers.esr, saved.esr),
                update(registers.elr, saved.elr),
            ]);
        }
        writes.push(update(regmap::REG_GXF_CURRENT_G, u64::from(plan.guarded)));
        writes.push(update(regmap::REG_GXF_PSTATE, plan.active.pstate));
        for (flag, bit) in [
            (regmap::N, 31),
            (regmap::Z, 30),
            (regmap::C, 29),
            (regmap::V, 28),
        ] {
            writes.push(update(regmap::flag(flag), (plan.active.pstate >> bit) & 1));
        }

        // All widths and full register cells are validated before the first
        // write. ConcreteEnvironment::set_register is infallible for them.
        let mut effects = StateDelta::default();
        for write in writes {
            let previous = env
                .set_register(write.register, write.value.clone())
                .expect("validated full-width concrete register cell");
            effects.registers.push(RegisterDelta {
                register: write.register,
                previous,
                value: write.value,
                policy: RegisterWritePolicy::Default,
            });
        }
        Ok(OpaqueResult {
            outputs: vec![BitVector::from_u64(plan.target_pc, 64).unwrap()],
            effects: Some(effects),
            fault: None,
        })
    }

    fn check_platform_writes(self, writes: &[RegisterUpdate]) -> Result<(), EnvironmentError> {
        if writes.len() > usize::from(self.max_platform_register_writes) {
            return Err(unsupported("resolved control writes exceed the bound"));
        }
        let mut seen = BTreeSet::new();
        for write in writes {
            let register = write.register;
            let id = register.id;
            let bank = ARM64_MANIFEST.register_file.bank_of(id);
            if id.arch != regmap::ARCH
                || id.offset != 0
                || (register != regmap::REG_SP && id.role != RegisterRole::System)
                || register.bits > 64
                || register.bits != write.value.bits()
                || bank.and_then(|bank| bank.widths.iter().max().copied()) != Some(register.bits)
                || matches!(
                    id.cid,
                    regmap::N..=regmap::V | regmap::GXF_CURRENT_G | regmap::GXF_PSTATE
                )
                || (regmap::GXF_BANK_BASE..regmap::GXF_BANK_BASE + 2 * regmap::GXF_BANK_SIZE)
                    .contains(&id.cid)
                || !seen.insert(id)
            {
                return Err(unsupported(
                    "invalid or conflicting resolved control register",
                ));
            }
        }
        Ok(())
    }
}

// The observed GENTER switches from SP_EL1 to a separate SP_GL1. The
// active stack uses the ordinary decoded SP cell. Only inactive stack
// values are authoritative in the two parked cells during this profile.
// https://github.com/jprx/gxf-playground/blob/9d2b9f22701429e757b73c17b4383aea88dae410/main.c#L120-L135
// https://github.com/jprx/gxf-playground/blob/9d2b9f22701429e757b73c17b4383aea88dae410/tests/gxf_sp.s#L5-L14
fn stack_bank_writes(
    env: &ConcreteEnvironment,
    source_bank: RegisterDesc,
    target_bank: RegisterDesc,
    platform_writes: &[RegisterUpdate],
) -> Result<[RegisterUpdate; 2], EnvironmentError> {
    if platform_writes
        .iter()
        .any(|write| [regmap::REG_SP, source_bank, target_bank].contains(&write.register))
    {
        return Err(unsupported("GXF stack update conflicts with guest policy"));
    }
    let source_sp = read(env, regmap::REG_SP)?;
    let target_sp = if source_bank == target_bank {
        source_sp
    } else {
        read(env, target_bank)?
    };
    Ok([
        update(source_bank, source_sp),
        update(regmap::REG_SP, target_sp),
    ])
}

// The pinned GEXIT saves SP using pre-return PSTATE and CURRENTG, then
// restores it after loading SPSR and ASPSR. Match the fork's bank selection
// when the guest resolves a same-level A64 return matching saved M[4:0].
// https://github.com/jprx/qemu-sptm/blob/bad6336fb24211f8c4e8e946c259bd5b12417340/target/arm/tcg/translate-gxf.c#L18-L35
// https://github.com/jprx/qemu-sptm/blob/bad6336fb24211f8c4e8e946c259bd5b12417340/target/arm/internals.h#L602-L627
fn qemu_sptm_gexit_banks(
    state: gxf::ExecutionState,
    saved: gxf::SavedState,
    target_pstate: u64,
    target_guarded: bool,
) -> Option<(RegisterDesc, RegisterDesc)> {
    if target_pstate & PSTATE_MODE_MASK != saved.spsr & PSTATE_MODE_MASK {
        return None;
    }
    let source = qemu_sptm_stack_bank(state.level, state.pstate, state.guarded)?;
    let target = qemu_sptm_stack_bank(state.level, target_pstate, target_guarded)?;
    Some((source, target))
}

fn qemu_sptm_stack_bank(level: gxf::Level, pstate: u64, guarded: bool) -> Option<RegisterDesc> {
    let el1t = AARCH64_EL1H - 1;
    let mode_t = match level {
        gxf::Level::El1 => el1t,
        gxf::Level::El2 => 0x08,
    };
    let mode = pstate & PSTATE_MODE_MASK;
    if mode == mode_t {
        Some(regmap::REG_GXF_SP_EL0)
    } else if mode == mode_t | 1 {
        Some(regmap::gxf_stack(level, guarded))
    } else {
        None
    }
}

fn read(env: &ConcreteEnvironment, register: RegisterDesc) -> Result<u64, EnvironmentError> {
    env.register(register)
        .map(BitVector::low_u64)
        .ok_or_else(|| unsupported("missing guarded register state"))
}

fn update(register: RegisterDesc, value: u64) -> RegisterUpdate {
    RegisterUpdate {
        register,
        value: BitVector::from_u64(value, register.bits).unwrap(),
    }
}

fn unsupported(detail: &'static str) -> EnvironmentError {
    EnvironmentError::unsupported("Apple guarded execution", detail)
}
