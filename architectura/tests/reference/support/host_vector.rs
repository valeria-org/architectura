//! Project architectural vector register slices onto the YMM state captured by the host tests.

use architectura::reference::{
    BitVector, ConcreteEnvironment, EnvironmentError, RegisterDelta, RegisterEnvironment,
};
use architectura::x86::regmap;
use architectura_core::{bitvec::ExactBitVec, RegisterDesc, RegisterRole, RegisterWritePolicy};
use iced_x86::EncodingKind;

pub fn parent(reg: RegisterDesc) -> Option<RegisterDesc> {
    (reg.id.role == RegisterRole::Physical
        && (regmap::VEC_BASE..regmap::VEC_BASE + 16).contains(&reg.id.cid))
    .then(|| RegisterDesc::physical(reg.id.cid, regmap::ARCH, 512))
}

fn exact(value: &BitVector) -> ExactBitVec {
    ExactBitVec::new(value.bits(), value.limbs()).expect("valid vector register")
}

fn bits(value: ExactBitVec) -> BitVector {
    BitVector::from_limbs(value.bits(), value.limbs()).expect("valid vector slice")
}

fn slice(full: &BitVector, reg: RegisterDesc) -> BitVector {
    if reg.id.offset == 0 {
        return full.truncate(reg.bits).expect("vector register width");
    }
    bits(
        exact(full)
            .extract(reg.id.offset, reg.bits)
            .unwrap()
            .value()
            .expect("vector slice in bounds"),
    )
}

pub fn read(
    env: &mut ConcreteEnvironment,
    parent: RegisterDesc,
    reg: RegisterDesc,
) -> Result<BitVector, EnvironmentError> {
    Ok(slice(&env.read_register(parent)?, reg))
}

pub fn write(
    env: &mut ConcreteEnvironment,
    parent: RegisterDesc,
    reg: RegisterDesc,
    value: &BitVector,
    policy: RegisterWritePolicy,
) -> Result<Option<BitVector>, EnvironmentError> {
    let old = env.register(parent);
    let previous = old.map(|full| slice(full, reg));
    let full = if reg.id.offset == 0
        && (old.is_none() || reg.bits == parent.bits || policy == RegisterWritePolicy::ZeroUpper)
    {
        value.zero_extend(parent.bits).unwrap()
    } else {
        let base = old
            .map(exact)
            .unwrap_or_else(|| ExactBitVec::zero(parent.bits).unwrap());
        let next = base
            .insert(reg.id.offset, exact(value))
            .unwrap()
            .value()
            .expect("vector write in bounds");
        let full = bits(next);
        if policy == RegisterWritePolicy::ZeroUpper {
            full.truncate(reg.id.offset + reg.bits)
                .unwrap()
                .zero_extend(parent.bits)
                .unwrap()
        } else {
            full
        }
    };
    env.write_register(parent, &full, RegisterWritePolicy::Default)?;
    Ok(previous)
}

pub fn apply_delta(ymm: &mut [u8; 32], delta: &RegisterDelta, encoding: EncodingKind) {
    let reg = delta.register;
    assert!(reg.id.offset.is_multiple_of(8) && reg.bits.is_multiple_of(8));
    let start = usize::from(reg.id.offset / 8).min(ymm.len());
    let end = usize::from((reg.id.offset + reg.bits) / 8).min(ymm.len());
    for (out, byte) in ymm[start..end].iter_mut().zip(
        delta
            .value
            .limbs()
            .iter()
            .flat_map(|limb| limb.to_le_bytes()),
    ) {
        *out = byte;
    }
    let vex_xmm = reg.id.offset == 0
        && reg.bits <= 128
        && matches!(encoding, EncodingKind::VEX | EncodingKind::EVEX);
    if delta.policy == RegisterWritePolicy::ZeroUpper || vex_xmm {
        ymm[end..].fill(0);
    }
}
