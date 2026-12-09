//! Apple AFP FMUL.S value semantics with caller-resolved FPSR and traps.
//!
//! The pinned Asahi system-register notes establish the separate AFPCR.DAZ
//! and AFPCR.FTZ controls. The m1n1 fptest.py fixture exercises EL0 FMUL.S
//! in both directions. Its outputs only report S0, so the status and fault
//! decision is separate from the value implementation.

use super::{bv, contract, GuestEnvironment};
use crate::arm64::{
    apple::{
        afp_fmul::{is_fmul_s, IDENTITY},
        afpcr::{REG_AFPCR_EL0, REG_APPLE_AFP_ENABLED},
    },
    fp_exception::CUMULATIVE_MASK,
    fp_values::ieee_binary,
    guest::Bindings,
    regmap::{pstate_exception_level, REG_FPCR, REG_FPSR, REG_PSTATE, REG_STREAMING},
    unprivileged::ExceptionLevel::El0,
};
use crate::reference::{
    aarch64::{evaluate_fp, legacy_numeric_effects},
    EnvironmentError, FloatingPointRequest, OpaqueInvocation, OpaqueResult, RegisterDelta,
    StateDelta,
};
use architectura_core::{FaultKind, FaultTrigger, FpOp, RegisterWritePolicy, RoundMode};

const FPCR_FZ: u32 = 1 << 24;
const AFPCR_DAZ: u8 = 1;
const AFPCR_FTZ: u8 = 2;
const MIN_NORMAL: u32 = 0x0080_0000;
const INFINITY: u32 = 0x7f80_0000;
// Raw OFC | IXC from the integer-backed IEEE evaluator.
const NON_EXACT: u32 = (1 << 2) | (1 << 4);

/// Numeric facts for a decoded and admitted Apple FMUL.S operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatusRequest {
    pub word: u32,
    pub fpcr: u32,
    pub afpcr: u8,
    pub lhs: u32,
    pub rhs: u32,
    pub result: u32,
    pub input_flushed: bool,
    pub result_flushed: bool,
}

/// Resolved Apple FPSR update and synchronous exit, before writing the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatusDecision {
    pub raised: u32,
    pub trap: Option<Trap>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trap {
    pub kind: FaultKind,
    pub syndrome: Option<u32>,
}

/// The embedding owns the unmeasured Apple exception and FPSR behavior.
pub type ResolveStatus = fn(StatusRequest) -> Result<StatusDecision, EnvironmentError>;

const fn subnormal(value: u32) -> bool {
    value != 0 && value < MIN_NORMAL
}

fn unsupported(detail: &'static str) -> EnvironmentError {
    EnvironmentError::unsupported("Apple AFP FMUL.S", detail)
}

fn numeric(
    word: u32,
    fpcr: u32,
    afpcr: u8,
    lhs: u32,
    rhs: u32,
) -> Result<StatusRequest, EnvironmentError> {
    if fpcr & !FPCR_FZ != 0 || afpcr & !(AFPCR_DAZ | AFPCR_FTZ) != 0 {
        return Err(unsupported("unresolved FP control configuration"));
    }
    if lhs >= INFINITY || rhs >= INFINITY {
        return Err(unsupported("input outside the nonnegative finite profile"));
    }
    let flushes_input = |value| afpcr & AFPCR_DAZ != 0 && subnormal(value);
    let (result, ieee_status) = ieee_binary(
        FpOp::Mul,
        32,
        0,
        RoundMode::Nearest,
        if flushes_input(lhs) {
            0
        } else {
            u64::from(lhs)
        },
        if flushes_input(rhs) {
            0
        } else {
            u64::from(rhs)
        },
    )
    .ok_or_else(|| unsupported("single-precision evaluator unavailable"))?;
    if ieee_status & NON_EXACT != 0 || result >= u64::from(INFINITY) {
        return Err(unsupported("product outside the finite exact profile"));
    }
    let result = result as u32;
    let result_flushed = afpcr & AFPCR_FTZ != 0 && subnormal(result);
    Ok(StatusRequest {
        word,
        fpcr,
        afpcr,
        lhs,
        rhs,
        result: if result_flushed { 0 } else { result },
        input_flushed: flushes_input(lhs) || flushes_input(rhs),
        result_flushed,
    })
}

pub(super) fn owns(i: OpaqueInvocation<'_>) -> bool {
    i.descriptor.identity.name == IDENTITY
        && i.descriptor.identity.revision == 0
        && i.arguments
            .first()
            .is_some_and(|word| word.bits() == 32 && is_fmul_s(word.low_u64() as u32))
}

pub(super) fn invoke<E: GuestEnvironment>(
    env: &mut E,
    bindings: &Bindings,
    resolve_status: Option<ResolveStatus>,
    i: OpaqueInvocation<'_>,
) -> Result<OpaqueResult, EnvironmentError> {
    contract(i, &[32, 32, 32], &[32])?;
    if let Err(error) = bindings.check_simd_access() {
        let Some(fault) = bindings.fault(&error) else {
            return Err(EnvironmentError::unsupported(
                "AArch64 FP access",
                error.to_string(),
            ));
        };
        return finish(
            env,
            0,
            0,
            Some(EnvironmentError::architectural_fault(fault)),
        );
    }
    let word = i.arguments[0].low_u64() as u32;
    let lhs = i.arguments[1].low_u64() as u32;
    let rhs = i.arguments[2].low_u64() as u32;
    let fpcr = env.read_register(REG_FPCR)?.low_u64() as u32;
    let streaming = match env.read_register(REG_STREAMING) {
        Ok(value) => value.low_u64() != 0,
        Err(EnvironmentError::Unsupported { .. }) => bindings.scalable.streaming,
        Err(error) => return Err(error),
    };
    if env.read_register(REG_APPLE_AFP_ENABLED)?.low_u64() == 0 {
        let fpcr = bindings.effective_fpcr_at(fpcr, streaming);
        let request = FloatingPointRequest::Binary {
            op: FpOp::Mul,
            left: i.arguments[1].clone(),
            right: i.arguments[2].clone(),
            bits: 32,
            round: RoundMode::Dynamic,
        };
        let (value, status) = evaluate_fp(&request, fpcr)?;
        let effect = legacy_numeric_effects(
            fpcr,
            bindings.fp_traps_suppressed(streaming) == Some(true),
            &[(request, status)],
        );
        if let Some(fault) = effect.trap_fault() {
            return finish(env, 0, 0, Some(fault));
        }
        return finish(env, value.low_u64() as u32, effect.mask, None);
    }
    if streaming || pstate_exception_level(env.read_register(REG_PSTATE)?.low_u64()) != Some(El0) {
        return Err(unsupported("unresolved AFP execution state"));
    }
    let afpcr = env.read_register(REG_AFPCR_EL0)?.low_u64() as u8;
    let value = numeric(word, fpcr, afpcr, lhs, rhs)?;
    let Some(resolve_status) = resolve_status else {
        return Err(unsupported(
            "Apple FPSR and FP traps require a status binding",
        ));
    };
    let decision = resolve_status(value)?;
    let trap = resolve_apple_status_fault("Apple AFP FMUL.S", decision)?;
    finish(env, value.result, decision.raised, trap)
}

pub(super) fn resolve_apple_status_fault(
    surface: &'static str,
    decision: StatusDecision,
) -> Result<Option<EnvironmentError>, EnvironmentError> {
    if decision.raised & !CUMULATIVE_MASK != 0
        || decision
            .trap
            .is_some_and(|trap| trap.kind.trigger != FaultTrigger::FloatingPoint)
    {
        return Err(EnvironmentError::failure(
            surface,
            "invalid status binding outcome",
        ));
    }
    Ok(decision.trap.map(|trap| match trap.syndrome {
        Some(syndrome) => {
            EnvironmentError::architectural_fault_with_value(trap.kind, bv(u64::from(syndrome), 32))
        }
        None => EnvironmentError::architectural_fault(trap.kind),
    }))
}

pub(super) fn finish<E: GuestEnvironment>(
    env: &mut E,
    value: u32,
    raised: u32,
    fault: Option<EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    let mut effects = StateDelta::default();
    if raised != 0 {
        let old = env.read_register(REG_FPSR)?.low_u64();
        let value = bv(old | u64::from(raised), 32);
        let policy = RegisterWritePolicy::Default;
        let previous = env.write_register(REG_FPSR, &value, policy)?;
        effects.registers.push(RegisterDelta {
            register: REG_FPSR,
            previous,
            value,
            policy,
        });
    }
    let outputs = if fault.is_some() {
        Vec::new()
    } else {
        vec![bv(u64::from(value), 32)]
    };
    Ok(OpaqueResult {
        outputs,
        effects: Some(effects),
        fault,
    })
}
