use architectura::arm64::regmap;
use architectura::core::{RegisterDesc, RegisterWritePolicy};
use architectura::reference::{
    BitVector, ConcreteEnvironment, EnvironmentError, RegisterEnvironment,
};

// The generic concrete environment keeps exact-width register cells. A fixed
// vector instruction can write S/D then read Q in the vector_overlap hook.
// Make these reads coherent through canonical Z storage and the frontend's
// write policy (VectorNested aliases merge by default).
pub(crate) struct VectorAliases<'a>(pub(crate) &'a mut ConcreteEnvironment);

fn vector_parent(register: RegisterDesc) -> Option<RegisterDesc> {
    let index = register.id.cid.checked_sub(regmap::VEC_BASE)?;
    let parent = regmap::scalable_vector(index);
    (index < 32 && register.id == parent.id && register.bits <= parent.bits).then_some(parent)
}

impl RegisterEnvironment for VectorAliases<'_> {
    fn read_register(&mut self, reg: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        if let Some(parent) = vector_parent(reg) {
            return self
                .0
                .read_register(parent)?
                .truncate(reg.bits)
                .map_err(|e| EnvironmentError::failure("vector alias read", e.to_string()));
        }
        self.0.read_register(reg)
    }

    fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let Some(parent) = vector_parent(reg) else {
            return self.0.write_register(reg, value, policy);
        };
        let previous = self.read_register(reg)?;
        let updated = if reg == parent || policy == RegisterWritePolicy::ZeroUpper {
            value.zero_extend(parent.bits)
        } else {
            let old = self.0.read_register(parent)?;
            let mut limbs = old.limbs().to_vec();
            let full = usize::from(reg.bits / 64);
            limbs[..full].copy_from_slice(&value.limbs()[..full]);
            if !reg.bits.is_multiple_of(64) {
                let mask = (1u64 << (reg.bits % 64)) - 1;
                limbs[full] = (limbs[full] & !mask) | value.limbs()[full];
            }
            BitVector::from_limbs(parent.bits, &limbs)
        }
        .map_err(|e| EnvironmentError::failure("vector alias write", e.to_string()))?;
        self.0.write_register(parent, &updated, policy)?;
        Ok(Some(previous))
    }
}
