use architectura::arm64::regmap;
use architectura::reference::{BitVector, ConcreteEnvironment};
use architectura_core::RegisterDesc;

/// Explicit non-merging, non-trapping FP state for the independent value
/// fixtures. Preserve inputs supplied by each test and supply their V views.
pub fn initialize(state: &mut ConcreteEnvironment) {
    for register in [
        regmap::REG_FPCR,
        regmap::REG_FPSR,
        regmap::flag(regmap::N),
        regmap::flag(regmap::Z),
        regmap::flag(regmap::C),
        regmap::flag(regmap::V),
    ] {
        if state.register(register).is_none() {
            state
                .set_register(register, BitVector::zero(register.bits).unwrap())
                .unwrap();
        }
    }
    for number in 0..32 {
        let parent = RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, 128);
        if state.register(parent).is_none() {
            let value = [64, 32, 16]
                .into_iter()
                .find_map(|bits| {
                    state
                        .register(RegisterDesc::physical(
                            regmap::VEC_BASE + number,
                            regmap::ARCH,
                            bits,
                        ))
                        .map(|v| BitVector::from_u128(v.low_u64().into(), 128).unwrap())
                })
                .unwrap_or_else(|| BitVector::zero(128).unwrap());
            state.set_register(parent, value).unwrap();
        }
    }
}
