//! Full decoded reference for unscaled RCpc transfers and register-only MTE arithmetic.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder, FarmInsn},
    guest::Bindings,
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::core::{
    AddrSpace, BinaryMode, ControlTransferKind, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, LiftCtx, MemoryEndian, NoDecodeState, NoState, ResourceLimits,
};
use architectura::reference::{
    aarch64_guest::{MemoryPolicy, MtePolicy, State},
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use std::io::{self, Read, Write};

const START: u64 = 0x8000;
const FLAGS: [u32; 4] = [regmap::N, regmap::Z, regmap::C, regmap::V];

fn bv(x: u64, bits: u16) -> BitVector {
    BitVector::from_u64(x, bits).unwrap()
}
fn observe(
    insn: &FarmInsn,
    services: &State,
    bindings: &Bindings,
    src: [u64; 13],
    memory: bool,
) -> Result<[u64; 13], String> {
    let mut dst = src;
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings.clone())
        .with_arm64_services(services.clone())
        .with_sequential_atomic_accesses();
    let base = if memory { START + 32 } else { src[2] };
    for (i, x) in [src[1], base, src[3]].into_iter().enumerate() {
        for width in [32, 64] {
            env.set_register(regmap::gpr(i as u32, width), bv(x, width))
                .map_err(|e| e.to_string())?;
        }
    }
    for (i, flag) in FLAGS.iter().enumerate() {
        env.set_register(regmap::flag(*flag), bv((src[4] >> (31 - i)) & 1, 1))
            .map_err(|e| e.to_string())?;
    }
    env.set_register(regmap::REG_SP, bv(START + 32, 64))
        .map_err(|e| e.to_string())?;
    let data: Vec<_> = src[5..].iter().flat_map(|x| x.to_le_bytes()).collect();
    env.initialize_memory_bytes(AddrSpace::Data, &bv(START, 64), &data)
        .map_err(|e| e.to_string())?;
    let idx = sem_index(insn.instruction()).ok_or("no semantic entry")?;
    let mut emitter = ReferenceEmitter::new(
        &mut env,
        ReferenceEmitterConfig {
            sequential_atomics: true,
            ..Default::default()
        },
    );
    let ctl = arm64::lift_checked(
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
        &ARM64_SEMANTICS[usize::from(idx.get())],
    );
    let ex = emitter.finish_vm(ctl);
    match ex.completion.map_err(|e| e.to_string())? {
        ReferenceCompletion::Control(c) if c.kind() == ControlTransferKind::Fallthrough => (),
        c => return Err(format!("completion {c:?}")),
    }
    if memory {
        dst[2] = 0;
    }
    for w in ex.outcome.state_delta.registers {
        if let Some(i) = (0..3).find(|i| w.register.id == regmap::gpr(*i, 64).id) {
            dst[1 + i as usize] = if memory && i == 1 {
                w.value.low_u64().wrapping_sub(base)
            } else {
                w.value.low_u64()
            };
        } else if let Some(i) = FLAGS
            .iter()
            .position(|f| w.register.id == regmap::flag(*f).id)
        {
            let bit = 31 - i;
            dst[4] = (dst[4] & !(1 << bit)) | ((w.value.low_u64() & 1) << bit);
        } else {
            return Err(format!("unexpected write {:?}", w.register));
        }
    }
    for (k, y) in dst[5..].iter_mut().enumerate() {
        let mut b = [0; 8];
        for (j, v) in b.iter_mut().enumerate() {
            *v = env
                .memory_byte(AddrSpace::Data, &bv(START + (k * 8 + j) as u64, 64))
                .ok_or("missing scratch byte")?;
        }
        *y = u64::from_le_bytes(b);
    }
    Ok(dst)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 4 {
        return Err("expected WORD mem|tag ENABLED EXCLUDE".into());
    }
    let word = u32::from_str_radix(&args[0], 16)?;
    let memory = match args[1].as_str() {
        "mem" => true,
        "tag" => false,
        _ => return Err("expected mem|tag".into()),
    };
    let enabled = match args[2].as_str() {
        "0" => false,
        "1" => true,
        _ => return Err("expected 0 or 1".into()),
    };
    let exclude = u16::from_str_radix(&args[3], 16)?;
    let limits = ResourceLimits::STANDARD;
    let features = ARM64_MANIFEST
        .extensions
        .iter()
        .enumerate()
        .filter(|(_, f)| matches!(f.name, "lrcpc" | "lrcpc2"))
        .map(|(i, _)| DecodeFeature(i as u16));
    let ctx = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(features, &limits)?,
        NoDecodeState,
        &limits,
    )?;
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, &ctx)?
        .instruction;
    let mte = arm64::guest::FEATURE_NAMES
        .iter()
        .position(|n| *n == "MTE")
        .unwrap();
    let bindings =
        Bindings::configured(128, 128, 1u64 << mte, 0, None).map_err(|e| format!("{e:?}"))?;
    let mut services = State::default();
    services.memory = Some(MemoryPolicy {
        endian: MemoryEndian::Little,
        enforce_sp_alignment: true,
        enforce_zt_alignment: false,
        address_mask: u64::MAX,
        mops: None,
    });
    services.mte = Some(MtePolicy {
        enabled,
        current_el: 0,
        exclude,
        rrnd: false,
        seed: 0,
        tag: 0,
        gmid_bytes: 16,
        dczid_bytes: 64,
    });
    let mut input = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut raw = [0; 104];
    while input.read(&mut raw[..1])? > 0 {
        input.read_exact(&mut raw[1..])?;
        let row =
            std::array::from_fn(|i| u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap()));
        if row[0] != u64::from(word) {
            return Err("case word differs from decoded word".into());
        }
        for x in observe(&insn, &services, &bindings, row, memory)? {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
