//! Checked ARM64 action records and a direct concrete reference for CASP.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder, FarmInsn},
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::core::{
    AddrSpace, BinaryMode, ControlTransferKind, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, IrEmitter, LiftCtx, NoDecodeState, NoState, ResourceLimits,
    SemEntry, SemanticControl,
};
use architectura::record::ActionRecorder;
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use std::io::{self, Read, Write};

const START: u64 = 0x8000;

fn word(s: &str) -> Result<u32, String> {
    u32::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|e| e.to_string())
}
fn decode(w: u32) -> Result<FarmInsn, String> {
    let limits = ResourceLimits::STANDARD;
    let fs = ARM64_MANIFEST
        .extensions
        .iter()
        .enumerate()
        .filter(|(_, f)| f.name == "lse")
        .map(|(i, _)| DecodeFeature(i as u16));
    let ctx = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(fs, &limits).map_err(|e| e.to_string())?,
        NoDecodeState,
        &limits,
    )
    .map_err(|e| e.to_string())?;
    Farm64Decoder
        .decode(&w.to_le_bytes(), 0, &ctx)
        .map(|d| d.instruction)
        .map_err(|e| e.to_string())
}
fn entry(insn: &FarmInsn) -> &'static SemEntry {
    &ARM64_SEMANTICS[usize::from(
        sem_index(insn.instruction())
            .expect("decoded ARM64 mnemonic")
            .get(),
    )]
}
fn lift<E: IrEmitter>(
    insn: &FarmInsn,
    backend: &mut E,
) -> Result<SemanticControl<E::Value>, architectura::core::LiftError> {
    arm64::lift_checked(
        &mut LiftCtx {
            emitter: backend,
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
        entry(insn),
    )
}
fn bv(x: u64, bits: u16) -> BitVector {
    BitVector::from_u64(x, bits).unwrap()
}
fn cas_row(insn: &FarmInsn, row: [u64; 16]) -> Result<[u64; 16], String> {
    let mut out = row;
    let mut env = ConcreteEnvironment::new().with_sequential_atomic_accesses();
    for (i, val) in [row[1], row[2], row[3], row[4], row[5], START + 16, row[6]]
        .into_iter()
        .enumerate()
    {
        for width in [32, 64] {
            env.set_register(regmap::gpr(i as u32, width), bv(val, width))
                .map_err(|e| e.to_string())?;
        }
    }
    let bytes: Vec<_> = row[8..].iter().flat_map(|x| x.to_le_bytes()).collect();
    env.initialize_memory_bytes(AddrSpace::Data, &bv(START, 64), &bytes)
        .map_err(|e| e.to_string())?;
    let mut emitter = ReferenceEmitter::new(
        &mut env,
        ReferenceEmitterConfig {
            sequential_atomics: true,
            ..Default::default()
        },
    );
    let ctl = lift(insn, &mut emitter);
    let ex = emitter.finish_vm(ctl);
    match ex.completion.map_err(|e| e.to_string())? {
        ReferenceCompletion::Control(c) if c.kind() == ControlTransferKind::Fallthrough => (),
        c => return Err(format!("CASP completion {c:?}")),
    }
    for w in ex.outcome.state_delta.registers {
        let n = (0..2)
            .find(|i| w.register.id == regmap::gpr(*i, 64).id)
            .ok_or_else(|| format!("unexpected write {:?}", w.register))?;
        out[1 + n as usize] = w.value.low_u64();
    }
    for (j, slot) in out[8..].iter_mut().enumerate() {
        let mut bytes = [0; 8];
        for (k, b) in bytes.iter_mut().enumerate() {
            *b = env
                .memory_byte(AddrSpace::Data, &bv(START + (j * 8 + k) as u64, 64))
                .ok_or("missing scratch byte")?;
        }
        *slot = u64::from_le_bytes(bytes);
    }
    Ok(out)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("records") => {
            let mut records = std::collections::BTreeMap::new();
            for s in args {
                let w = word(&s)?;
                let insn = decode(w)?;
                let mut rec = ActionRecorder::new();
                let ctl = lift(&insn, &mut rec)?;
                if ctl.kind() != ControlTransferKind::Fallthrough {
                    return Err("non-fallthrough control".into());
                }
                records.insert(format!("{w:08x}"), rec.actions);
            }
            serde_json::to_writer(io::stdout().lock(), &records)?;
        }
        Some("cas") => {
            let insn = decode(word(&args.next().ok_or("missing CASP word")?)?)?;
            if entry(&insn).mnemonic != "CASP" {
                return Err("expected CASP".into());
            }
            let mut src = io::stdin().lock();
            let mut dest = io::BufWriter::new(io::stdout().lock());
            let mut raw = [0; 128];
            while src.read(&mut raw[..1])? > 0 {
                src.read_exact(&mut raw[1..])?;
                let row = std::array::from_fn(|i| {
                    u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap())
                });
                for x in cas_row(&insn, row)? {
                    dest.write_all(&x.to_le_bytes())?;
                }
            }
            dest.flush()?;
        }
        _ => return Err("expected records WORD... or cas WORD".into()),
    }
    Ok(())
}
