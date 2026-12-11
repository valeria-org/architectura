use crate::model::Model;
use architectura::{
    arm64::{
        apple::afpcr::{REG_AFPCR_EL0, REG_APPLE_AFP_ENABLED},
        guest::Bindings,
        regmap,
    },
    core::{ControlTransferKind, RegisterDesc},
    reference::{
        aarch64_guest::{apple_afpcr::Policy, State},
        BitVector, ConcreteEnvironment, ReferenceCompletion,
    },
};

pub const READ: u32 = 0xd53e_f2a0; // MRS X0, AFPCR_EL0
pub const WRITE: u32 = 0xd51e_f2a1; // MSR AFPCR_EL0, X1

// Model the observable write/read pair under the M2 EL0 policy. The native
// probe saves and restores the thread's original AFPCR around this pair.
pub fn roundtrip(read: &Model, input: &[u64; 12]) -> Result<[u64; 5], String> {
    let bindings = Bindings::configured(128, 128, 0, 0, None).map_err(|e| format!("{e:?}"))?;
    let mut services = State::default();
    services.apple_afpcr = Some(Policy::M2El0);
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings)
        .with_arm64_services(services);
    let set = |env: &mut ConcreteEnvironment, reg: RegisterDesc, x| {
        env.set_register(reg, BitVector::from_u64(x, reg.bits).unwrap())
            .map_err(|e| e.to_string())
    };
    set(&mut env, regmap::REG_PSTATE, 0)?;
    set(&mut env, REG_APPLE_AFP_ENABLED, 1)?;
    set(&mut env, REG_AFPCR_EL0, !input[1] & 3)?;
    set(&mut env, regmap::gpr(1, 64), input[1] & 3)?;
    set(&mut env, regmap::gpr(0, 64), u64::MAX)?;
    for instruction in [&Model::new(WRITE)?, read] {
        match instruction
            .execute_in(&mut env)
            .completion
            .map_err(|e| e.to_string())?
        {
            ReferenceCompletion::Control(c) if c.kind() == ControlTransferKind::Fallthrough => {}
            other => return Err(format!("AFPCR access: {other:?}")),
        }
    }
    let value = env
        .register(regmap::gpr(0, 64))
        .ok_or("missing MRS result")?
        .low_u64();
    Ok([value, 0, 0, 0, 0])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn four_control_states() {
        let read = Model::new(READ).unwrap();
        for state in 0..4 {
            let mut input = [0; 12];
            input[1] = state;
            assert_eq!(roundtrip(&read, &input).unwrap(), [state, 0, 0, 0, 0]);
        }
    }
}
