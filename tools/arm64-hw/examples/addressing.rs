//! Reference side of the bounded addressing and structure-transfer differential.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder, FarmInsn},
    guest::Bindings,
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::core::{
    AddrSpace, BinaryMode, ChoiceKey, ControlTransferKind, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, LiftCtx, MemoryEndian, NoDecodeState, NoState, RegisterDesc,
    RegisterWritePolicy, ResourceLimits,
};
use architectura::reference::{
    aarch64_guest::MemoryPolicy, BitVector, ConcreteEnvironment, ExecutionEvent,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use std::io::{self, Read, Write};

#[path = "../src/vector_alias.rs"]
mod vector_alias;
use architectura::core::{ChoiceContext, ChoiceSpec, MemoryAccessRequest};
use architectura::reference::{
    ChoiceEnvironment, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    MemoryEnvironment, ObservedOpaqueResult, OpaqueEnvironment, OpaqueInvocation,
    RegisterEnvironment,
};
use vector_alias::VectorAliases;
struct MemoryCase<'a>(&'a mut ConcreteEnvironment);
impl RegisterEnvironment for MemoryCase<'_> {
    fn read_register(&mut self, reg: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        VectorAliases(self.0).read_register(reg)
    }
    fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        VectorAliases(self.0).write_register(reg, value, policy)
    }
}
impl MemoryEnvironment for MemoryCase<'_> {
    fn memory_endian(&self, r: &MemoryAccessRequest) -> MemoryEndian {
        self.0.memory_endian(r)
    }
    fn preflight_guest_atomicity(
        &self,
        p: architectura::core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        self.0.preflight_guest_atomicity(p)
    }
    fn load_memory(
        &mut self,
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.load_memory(a, r)
    }
    fn store_memory(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.0.store_memory(a, v, r)
    }
}
impl ChoiceEnvironment for MemoryCase<'_> {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.choose(spec, context)
    }
}
impl OpaqueEnvironment for MemoryCase<'_> {
    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        self.0.opaque_effect_bound(invocation)
    }
    fn opaque_memory_trace_bound(&self, invocation: OpaqueInvocation<'_>) -> Option<usize> {
        self.0.opaque_memory_trace_bound(invocation)
    }
    fn invoke_opaque_observed(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<ObservedOpaqueResult, EnvironmentError> {
        self.0.invoke_opaque_observed(invocation)
    }
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.0.invoke_opaque(invocation)
    }
}
impl FloatingPointEnvironment for MemoryCase<'_> {
    fn begin_fp_instruction(&mut self) {
        self.0.begin_fp_instruction();
    }
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.evaluate_fp(request)
    }
    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.0.evaluate_fp_with_status(request)
    }
}

const START: u64 = 0x8000;
const BASE: u64 = START + 64;
const FLAGS: [u32; 4] = [regmap::N, regmap::Z, regmap::C, regmap::V];

fn set(env: &mut ConcreteEnvironment, reg: RegisterDesc, x: u128) {
    let value = BitVector::from_u128(x, reg.bits).unwrap();
    env.set_register(reg, value).unwrap();
}

fn bv(x: u64) -> BitVector {
    BitVector::from_u64(x, 64).unwrap()
}

fn model(insn: &FarmInsn, bindings: &Bindings, input: &[u64; 38]) -> Result<[u64; 38], String> {
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings.clone())
        .with_sequential_atomic_accesses()
        .with_arm64_memory(MemoryPolicy {
            endian: MemoryEndian::Little,
            enforce_sp_alignment: true,
            enforce_zt_alignment: false,
            address_mask: u64::MAX,
            mops: None,
        })
        .map_err(|e| e.to_string())?;
    let mut out = *input;
    out[..4].copy_from_slice(&[input[1], BASE, input[2], input[3]]);
    for (i, &v) in out[..4].iter().enumerate() {
        for width in [32, 64] {
            set(&mut env, regmap::gpr(i as u32, width), u128::from(v));
        }
        let value = u128::from(input[6 + i * 2]) | (u128::from(input[7 + i * 2]) << 64);
        for width in [8, 16, 32, 64, 128, 2048] {
            set(
                &mut env,
                RegisterDesc::physical(regmap::VEC_BASE + i as u32, regmap::ARCH, width),
                value,
            );
        }
    }
    for (i, flag) in FLAGS.iter().enumerate() {
        set(
            &mut env,
            regmap::flag(*flag),
            u128::from(input[4] >> (31 - i) & 1),
        );
    }
    for (reg, val) in [
        (regmap::REG_SP, BASE),
        (regmap::REG_FPSR, input[5]),
        (regmap::REG_STREAMING, 0),
        (regmap::REG_FPCR, 0),
    ] {
        set(&mut env, reg, val.into());
    }
    let data: Vec<_> = input[14..].iter().flat_map(|x| x.to_le_bytes()).collect();
    env.initialize_memory_bytes(AddrSpace::Data, &bv(START), &data)
        .map_err(|e| e.to_string())?;
    let mut aliases = MemoryCase(&mut env);
    let mut emitter = ReferenceEmitter::new(
        &mut aliases,
        ReferenceEmitterConfig {
            sequential_atomics: true,
            ..Default::default()
        },
    );
    let entry = &ARM64_SEMANTICS[usize::from(
        sem_index(insn.instruction())
            .ok_or("no semantic entry")?
            .get(),
    )];
    let control = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        insn,
        entry,
    );
    let ex = emitter.finish_vm(control);
    match ex.completion.map_err(|e| e.to_string())? {
        ReferenceCompletion::Control(c) if c.kind() == ControlTransferKind::Fallthrough => (),
        c => return Err(format!("completion {c:?}")),
    }
    for event in &ex.outcome.events {
        if let ExecutionEvent::Choice { spec, .. } = event
            && spec.request.correlation != Some(ChoiceKey(0x5356455a45524f55))
        {
            return Err(format!("unresolved choice {:?}", spec.request));
        }
    }
    for write in ex.outcome.state_delta.registers {
        let reg = write.register;
        if let Some(i) = (0..4).find(|&i| reg.id == regmap::gpr(i, 64).id) {
            out[i as usize] = write.value.low_u64();
        } else if (0..4).any(|i| reg.id == regmap::scalable_vector(i).id) {
            // Read the canonical vector register after all alias writes have completed.
        } else if reg.id == regmap::REG_FPSR.id {
            out[5] = write.value.low_u64();
        } else if let Some(i) = FLAGS.iter().position(|&f| reg.id == regmap::flag(f).id) {
            let shift = 31 - i;
            out[4] = (out[4] & !(1 << shift)) | ((write.value.low_u64() & 1) << shift);
        } else {
            return Err(format!("unexpected register write {reg:?}"));
        }
    }
    for i in 0..4 {
        let v = env.register(regmap::scalable_vector(i as u32)).unwrap();
        out[6 + i * 2..8 + i * 2].copy_from_slice(&v.limbs()[..2]);
    }
    out[1] = out[1].wrapping_sub(BASE);
    for m in ex.outcome.state_delta.memory {
        let addr = m.address.low_u64();
        let count = u64::from(m.value.bits().div_ceil(8));
        if addr < START || addr.checked_add(count).is_none_or(|end| end > START + 192) {
            return Err("write outside scratch".into());
        }
    }
    for (i, slot) in out[14..].iter_mut().enumerate() {
        let mut bytes = [0; 8];
        for (j, byte) in bytes.iter_mut().enumerate() {
            *byte = env
                .memory_byte(AddrSpace::Data, &bv(START + (i * 8 + j) as u64))
                .ok_or("missing scratch byte")?;
        }
        *slot = u64::from_le_bytes(bytes);
    }
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = ResourceLimits::STANDARD;
    let features = ARM64_MANIFEST
        .extensions
        .iter()
        .enumerate()
        .filter(|(_, f)| matches!(f.name, "fp" | "neon"))
        .map(|(i, _)| DecodeFeature(i as u16));
    let decode = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(features, &limits)?,
        NoDecodeState,
        &limits,
    )?;
    let feature_mask = arm64::guest::FEATURE_NAMES
        .iter()
        .enumerate()
        .filter(|(_, name)| matches!(**name, "FP16" | "AdvSIMD"))
        .fold(0, |mask, (i, _)| mask | (1 << i));
    let bindings =
        Bindings::configured(128, 128, feature_mask, 1 << 2, None).map_err(|e| format!("{e:?}"))?;
    let mut src = io::stdin().lock();
    let mut dst = io::BufWriter::new(io::stdout().lock());
    let mut buf = [0u8; 38 * 8];
    let mut previous = None;
    let mut decoded = None;
    let mut diagnosed = false;
    while src.read(&mut buf[..1])? != 0 {
        src.read_exact(&mut buf[1..])?;
        let input =
            std::array::from_fn(|i| u64::from_le_bytes(buf[i * 8..i * 8 + 8].try_into().unwrap()));
        let word = input[0] as u32;
        if previous != Some(word) {
            decoded = Some(
                Farm64Decoder
                    .decode(&word.to_le_bytes(), 0x1000, &decode)
                    .map(|r| r.instruction)
                    .map_err(|e| format!("decode {e}")),
            );
            previous = Some(word);
            diagnosed = false;
        }
        let result = match decoded.as_ref().unwrap() {
            Ok(insn) => model(insn, &bindings, &input),
            Err(e) => Err(e.clone()),
        };
        let (status, out) = match result {
            Ok(out) => (0, out),
            Err(e) => {
                if !diagnosed {
                    eprintln!("{word:08x} {e}");
                    diagnosed = true;
                }
                (1, [0; 38])
            }
        };
        dst.write_all(&[status])?;
        for value in out {
            dst.write_all(&value.to_le_bytes())?;
        }
    }
    dst.flush()?;
    Ok(())
}
