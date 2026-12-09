//! Opt-in runtime context for the scalar A64 PAuth instruction programs.
//! The driver owns the effective controls and key banks of the current
//! translation regime. The generated PAuth program performs the arithmetic.

use super::{bv, contract};
use crate::arm64::{
    bti::{BranchTargetException, BranchType},
    pauth::context::{
        Access, Algorithm, Fault, Fields, Form, Key, Operation, Regime, SecondModifier, Variant,
    },
    regmap,
    unprivileged::ExceptionLevel::{self, El1, El2, El3},
};
use crate::reference::{
    EnvironmentError, OpaqueInvocation, OpaqueResult, RegisterEnvironment, StateDelta,
};
use architectura_core::{FaultClass, FaultKind, FaultTrigger};

const CONTEXT: &str = "aarch64.pauth.context";
const FAILURE: &str = "aarch64.pauth.failure";
const PACM_CONTROLS: &str = "aarch64.pauth.pacm.controls";
const PACM_WORD: u32 = 0xd503_24ff;

#[derive(Clone, Copy, Debug)]
pub struct Policy {
    /// The algorithm implemented by this PE. None represents absent PAuth.
    pub algorithm: Option<Algorithm>,
    pub variant: Variant,
    pub access: Access,
    pub regime: Regime,
    /// APIA, APIB, APDA, APDB, APGA order. Disabled keys are never selected.
    pub keys: [Key; 5],
    pub const_pac_field: bool,
    pub pauth_lr: bool,
    /// Resolved IsPACMEnabled for the PACM instruction. Modifier selection
    /// consults the live PSTATE.PACM cell when the instruction requires it.
    pub pacm_enabled: bool,
    /// Guarded-page BTI result for implicit PACIxSP and PACIxSPPC landing
    /// pads, respectively. Use None when the fetch/BTI seam owns admission
    /// or when BTI is absent.
    pub landing_pad_failure: [Option<BranchType>; 2],
}

struct ContextInput {
    word: u32,
    pointer: u64,
    pc: u64,
    operand: u64,
    overlap: u64,
}

pub(super) fn owns(i: OpaqueInvocation<'_>) -> bool {
    if i.descriptor.identity.revision != 0 {
        return false;
    }
    let word_at = |index: usize| {
        i.arguments
            .get(index)
            .filter(|word| word.bits() == 32)
            .map(|word| word.low_u64() as u32)
    };
    match i.descriptor.identity.name.as_str() {
        CONTEXT => word_at(0).and_then(Form::decode).is_some(),
        FAILURE => word_at(1)
            .and_then(Form::decode)
            .is_some_and(|form| matches!(form.operation, Operation::Auth { .. })),
        PACM_CONTROLS => word_at(0) == Some(PACM_WORD),
        _ => false,
    }
}

fn outcome(
    outputs: Vec<crate::reference::BitVector>,
    fault: Option<EnvironmentError>,
) -> OpaqueResult {
    OpaqueResult {
        outputs,
        effects: Some(StateDelta::default()),
        fault,
    }
}

fn fault_result(fault: Fault) -> OpaqueResult {
    let error = match fault {
        Fault::Undefined => EnvironmentError::architectural_fault(FaultKind::new(
            "aarch64.pauth.undefined",
            FaultTrigger::Undefined,
            FaultClass::Fault,
        )),
        Fault::Trap(target) => {
            let name = match target {
                El2 => "aarch64.pauth.trap_el2",
                El3 => "aarch64.pauth.trap_el3",
                _ => unreachable!("PAC trap target"),
            };
            syndrome_fault(name, FaultTrigger::Privileged, 0x2600_0000)
        }
        Fault::Authentication { target, esr } => {
            let name = match target {
                El1 => "aarch64.pauth.failure_el1",
                El2 => "aarch64.pauth.failure_el2",
                El3 => "aarch64.pauth.failure_el3",
                ExceptionLevel::El0 => unreachable!("PAC failure target"),
            };
            syndrome_fault(name, FaultTrigger::Page, esr)
        }
        Fault::BranchTarget(exception) => {
            let name = match exception.target_el {
                El1 => "aarch64.bti.failure_el1",
                El2 => "aarch64.bti.failure_el2",
                El3 => "aarch64.bti.failure_el3",
                ExceptionLevel::El0 => unreachable!("BTI failure target"),
            };
            syndrome_fault(name, FaultTrigger::Page, exception.esr())
        }
    };
    outcome(Vec::new(), Some(error))
}

fn syndrome_fault(name: &'static str, trigger: FaultTrigger, esr: u32) -> EnvironmentError {
    EnvironmentError::architectural_fault_with_value(
        FaultKind::new(name, trigger, FaultClass::Fault),
        bv(u64::from(esr), 32),
    )
}

fn context_outputs(key: Key, fields: Fields, flags: u64, modifier2: u64) -> OpaqueResult {
    outcome(
        vec![
            key.high,
            key.low,
            fields.extension,
            fields.extension_bits,
            fields.insertion,
            flags,
            fields.canonical,
            fields.corrupt,
            fields.range_bit,
            fields.range_bit_mask,
            fields.error_mask,
            fields.error_bits,
            modifier2,
        ]
        .into_iter()
        .map(|value| bv(value, 64))
        .collect(),
        None,
    )
}

impl Policy {
    pub(super) fn invoke(
        self,
        env: &mut dyn RegisterEnvironment,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        match i.descriptor.identity.name.as_str() {
            CONTEXT => {
                contract(i, &[32, 64, 64, 64, 64, 3], &[64; 13])?;
                let word = i.arguments[0].low_u64() as u32;
                let form = Form::decode(word).expect("selected PAuth context");
                self.context(
                    env,
                    form,
                    ContextInput {
                        word,
                        pointer: i.arguments[1].low_u64(),
                        pc: i.arguments[3].low_u64(),
                        operand: i.arguments[4].low_u64(),
                        overlap: i.arguments[5].low_u64(),
                    },
                )
            }
            FAILURE => {
                contract(i, &[1, 32, 64], &[])?;
                let word = i.arguments[1].low_u64() as u32;
                let form = Form::decode(word).expect("selected PAuth failure");
                if i.arguments[0].low_u64() == 0 {
                    return Ok(outcome(Vec::new(), None));
                }
                Ok(fault_result(
                    self.access
                        .failed(form.operation.key().expect("authentication key")),
                ))
            }
            PACM_CONTROLS => {
                contract(i, &[32], &[2])?;
                let implemented = self.algorithm.is_some() && self.pauth_lr;
                let controls =
                    u64::from(implemented) | u64::from(implemented && self.pacm_enabled) << 1;
                Ok(outcome(vec![bv(controls, 2)], None))
            }
            _ => unreachable!("selected PAuth service"),
        }
    }

    fn context(
        self,
        env: &mut dyn RegisterEnvironment,
        form: Form,
        input: ContextInput,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let ContextInput {
            word,
            pointer,
            pc,
            operand,
            overlap,
        } = input;
        if form.landing_pad
            && let Some(btype) = self.landing_pad_failure[usize::from(!form.hint)]
        {
            return Ok(fault_result(Fault::BranchTarget(
                BranchTargetException::route(
                    pc,
                    self.access.current_el,
                    self.access.el2_enabled,
                    self.access.tge,
                    btype,
                ),
            )));
        }
        let Some(algorithm) = self.algorithm else {
            return Ok(if form.hint {
                context_outputs(Key::default(), Fields::default(), 1 << 7, 0)
            } else {
                fault_result(Fault::Undefined)
            });
        };
        if form.second.requires_lr() && !self.pauth_lr {
            return Ok(fault_result(Fault::Undefined));
        }
        let load = match (form.load, form.load_overlap, overlap) {
            // Unpredictable_WBOVERLAPLD choices in the ASEM invocation.
            (true, true, 0) => 1 << 8,
            (true, true, 1) => (1 << 9) | (1 << 10),
            (true, true, 2) => return Ok(fault_result(Fault::Undefined)),
            (true, true, 3) => {
                return Ok(context_outputs(
                    Key::default(),
                    Fields::default(),
                    1 << 7,
                    0,
                ));
            }
            (true, false, 4) => u64::from(form.load_writeback) << 10,
            (false, false, 4) => 0,
            _ => {
                return Err(EnvironmentError::failure(
                    "AArch64 PAuth",
                    "invalid writeback overlap choice",
                ));
            }
        };
        let key = if let Some(key) = form.operation.key() {
            match self.access.enabled(key) {
                Ok(true) => self.keys[key as usize],
                Ok(false) => {
                    return Ok(context_outputs(Key::default(), Fields::default(), load, 0));
                }
                Err(fault) => return Ok(fault_result(fault)),
            }
        } else {
            Key::default()
        };
        let fields = self
            .regime
            .fields(form.operation, pointer, self.variant, self.const_pac_field)
            .ok_or_else(|| {
                EnvironmentError::unsupported("AArch64 PAuth", "unresolved PAC address geometry")
            })?;
        let modifier2 = self.modifier2(env, form.second, word, pc, operand)?;
        let flags = load
            | 1
            | (u64::from(self.variant.xor()) << 1)
            | ((algorithm as u64) << 2)
            | (u64::from(modifier2.is_some()) << 4)
            | (u64::from(self.variant == Variant::Epac) << 5)
            | (u64::from(fields.faulting_auth) << 6);
        Ok(context_outputs(key, fields, flags, modifier2.unwrap_or(0)))
    }

    fn modifier2(
        self,
        env: &mut dyn RegisterEnvironment,
        second: SecondModifier,
        word: u32,
        pc: u64,
        operand: u64,
    ) -> Result<Option<u64>, EnvironmentError> {
        use SecondModifier::{Operand, PacmOperand, PacmPc, PacmX16, Pc, PcBefore};
        if second.reads_pacm()
            && (!self.pauth_lr || env.read_register(regmap::REG_PACM)?.low_u64() == 0)
        {
            return Ok(None);
        }
        Ok(match second {
            SecondModifier::None => None,
            Pc | PacmPc => Some(pc),
            PcBefore => Some(pc.wrapping_sub(u64::from((word >> 5) & 0xffff) << 2)),
            Operand | PacmOperand => Some(operand),
            PacmX16 => Some(env.read_register(regmap::gpr(16, 64))?.low_u64()),
        })
    }
}
