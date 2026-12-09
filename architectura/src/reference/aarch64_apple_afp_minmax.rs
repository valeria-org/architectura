//! Bounded Apple AFP FMAX.S/FMIN.S with caller-owned FPSR and traps.
//!
//! Aurora Linux PR 869 reports a second-operand result for a NaN and a
//! mixed-sign zero pair on the M2 Pro. The report prints the first-NaN
//! FMAX witness. Its test source and detailed FPSR/trap data are unpublished.

use super::{
    apple_afp_fmul::{finish, resolve_apple_status_fault, StatusDecision},
    bv, contract, ExtensionBinding, GuestEnvironment,
};
use crate::arm64::{
    apple::{
        afp_minmax::{Operation, IDENTITY},
        afpcr::{AFPCR_WRITABLE_MASK, REG_AFPCR_EL0, REG_APPLE_AFP_ENABLED},
    },
    guest::Bindings,
    regmap::{pstate_exception_level, REG_FPCR, REG_FPSR, REG_PSTATE, REG_STREAMING},
    unprivileged::ExceptionLevel::El0,
};
use crate::reference::{aarch64, EnvironmentError, OpaqueInvocation, OpaqueResult, StateDelta};
use architectura_core::{OpaqueReasonCode, OpaqueRegisterTarget};

const SURFACE: &str = "Apple AFP scalar min/max";
const FPCR_FZ: u32 = 1 << 24;
const SIGN: u32 = 1 << 31;
const MIN_NORMAL: u32 = 0x0080_0000;
const INFINITY: u32 = 0x7f80_0000;
const QUIET: u32 = 1 << 22;

/// Numeric facts for a decoded and admitted Apple min/max operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatusRequest {
    pub word: u32,
    pub operation: Operation,
    pub lhs: u32,
    pub rhs: u32,
    pub result: u32,
    pub fpcr: u32,
    pub afpcr: u8,
}

pub type ResolveStatus = fn(StatusRequest) -> Result<StatusDecision, EnvironmentError>;

fn unsupported(detail: &'static str) -> EnvironmentError {
    EnvironmentError::unsupported(SURFACE, detail)
}

fn numeric(lhs: u32, rhs: u32, standard: u32) -> Result<u32, EnvironmentError> {
    let left = lhs & !SIGN;
    let right = rhs & !SIGN;
    for magnitude in [left, right] {
        if magnitude > INFINITY && magnitude & QUIET == 0 {
            return Err(unsupported("unresolved signaling NaN"));
        }
        if magnitude != 0 && magnitude < MIN_NORMAL {
            return Err(unsupported("unresolved subnormal min/max input"));
        }
    }
    Ok(
        if left > INFINITY || right > INFINITY || (left == 0 && right == 0) {
            rhs
        } else {
            standard
        },
    )
}

pub(super) fn decode(i: OpaqueInvocation<'_>) -> Option<Operation> {
    if i.descriptor.identity.name != IDENTITY || i.descriptor.identity.revision != 0 {
        return None;
    }
    let word = i.arguments.first()?;
    if word.bits() != 32 {
        return None;
    }
    Operation::decode(word.low_u64() as u32)
}

pub(super) fn invoke<E: GuestEnvironment>(
    env: &mut E,
    bindings: &Bindings,
    operation: Operation,
    resolve_status: Option<ResolveStatus>,
    legacy: Option<&mut ExtensionBinding>,
    i: OpaqueInvocation<'_>,
) -> Result<OpaqueResult, EnvironmentError> {
    contract(i, &[32, 32, 32, 32, 512, 32], &[32, 32])?;
    let active = env.read_register(REG_APPLE_AFP_ENABLED)?.low_u64() != 0;
    if !active && let Some(binding) = legacy {
        return standard(i, operation, |invocation| {
            contract(invocation, &binding.inputs, &binding.outputs)?;
            (binding.execute)(&mut binding.state, env, invocation)
        });
    }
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
    let fpcr = env.read_register(REG_FPCR)?.low_u64() as u32;
    let streaming = match env.read_register(REG_STREAMING) {
        Ok(value) => value.low_u64() != 0,
        Err(EnvironmentError::Unsupported { .. }) => bindings.scalable.streaming,
        Err(error) => return Err(error),
    };
    if !active {
        return standard(i, operation, |invocation| {
            let effect = aarch64::fp_effects(
                invocation,
                bindings.effective_fpcr_at(fpcr, streaming),
                bindings.fp_traps_suppressed(streaming) == Some(true),
                &[],
            )?
            .ok_or_else(|| unsupported("unrecognized standard status trace"))?;
            Ok(OpaqueResult {
                outputs: Vec::new(),
                effects: Some(StateDelta::default()),
                fault: effect.trap_fault(),
            })
        });
    }
    if streaming || pstate_exception_level(env.read_register(REG_PSTATE)?.low_u64()) != Some(El0) {
        return Err(unsupported("unresolved AFP execution state"));
    }
    let afpcr = env.read_register(REG_AFPCR_EL0)?.low_u64();
    if fpcr & !FPCR_FZ != 0 || afpcr & !AFPCR_WRITABLE_MASK != 0 {
        return Err(unsupported("unresolved FP control configuration"));
    }
    let word = i.arguments[0].low_u64() as u32;
    let lhs = i.arguments[1].low_u64() as u32;
    let rhs = i.arguments[2].low_u64() as u32;
    let result = numeric(lhs, rhs, i.arguments[3].low_u64() as u32)?;
    let Some(resolve_status) = resolve_status else {
        return Err(unsupported(
            "Apple FPSR and FP traps require a status binding",
        ));
    };
    let decision = resolve_status(StatusRequest {
        word,
        operation,
        lhs,
        rhs,
        result,
        fpcr,
        afpcr: afpcr as u8,
    })?;
    if let Some(trap) = resolve_apple_status_fault(SURFACE, decision)? {
        return finish(env, 0, decision.raised, Some(trap));
    }
    Ok(OpaqueResult {
        outputs: vec![
            bv(u64::from(result), 32),
            bv(u64::from(decision.raised), 32),
        ],
        effects: Some(StateDelta::default()),
        fault: None,
    })
}

fn standard(
    i: OpaqueInvocation<'_>,
    operation: Operation,
    apply_effects: impl FnOnce(OpaqueInvocation<'_>) -> Result<OpaqueResult, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    let mut descriptor = i.descriptor.clone();
    descriptor.identity.name = operation.standard_effect().to_owned();
    descriptor.identity.revision = 1;
    descriptor.reason = OpaqueReasonCode::ArchitectureIntrinsic;
    let [_, lhs, rhs, _, trace, _] = i.descriptor.inputs.as_slice() else {
        return Err(EnvironmentError::failure(
            SURFACE,
            "malformed standard trace contract",
        ));
    };
    descriptor.inputs = vec![*lhs, *rhs, *trace];
    descriptor.outputs.clear();
    descriptor.registers.retain(|effect| {
        matches!(effect.target, OpaqueRegisterTarget::Slice(register) if matches!(register, REG_FPCR | REG_FPSR))
    });
    let arguments = [1, 2, 4].map(|index| i.arguments[index].clone());
    let mut result = apply_effects(OpaqueInvocation {
        descriptor: &descriptor,
        arguments: &arguments,
        ..i
    })?;
    if !result.outputs.is_empty() {
        return Err(EnvironmentError::failure(
            SURFACE,
            "standard effects returned unexpected outputs",
        ));
    }
    if result.fault.is_none() {
        result.outputs = [3, 5].map(|index| i.arguments[index].clone()).to_vec();
    }
    Ok(result)
}
