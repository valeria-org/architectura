//! Compare SME integer arithmetic through the production A64 decoder and checked lift.
use architectura::arm64::{self, decode, guest, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::core::{
    AddrSpace, BinaryMode, ControlTransferKind, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, LiftCtx, MemoryEndian, NoDecodeState, NoState, RegisterDesc,
    ResourceLimits,
};
use architectura::reference::{
    aarch64_guest::MemoryPolicy, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig,
};
use std::io::{Read, Write};

fn set(env: &mut ConcreteEnvironment, reg: RegisterDesc, data: &[u8]) {
    let limbs: Vec<_> = data
        .chunks(8)
        .map(|part| {
            let mut bytes = [0; 8];
            bytes[..part.len()].copy_from_slice(part);
            u64::from_le_bytes(bytes)
        })
        .collect();
    env.set_register(reg, BitVector::from_limbs(reg.bits, &limbs).unwrap())
        .unwrap();
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input).unwrap();
    std::io::stdout()
        .write_all(&execute(&args, &input))
        .unwrap();
}

fn execute(args: &[String], input: &[u8]) -> Vec<u8> {
    let word = u32::from_str_radix(&args[0], 16).unwrap();
    let n: usize = args[1].parse().unwrap();
    assert!((16..=256).contains(&n) && n.is_multiple_of(16));
    assert_eq!(input.len(), n * n + 2 * n + n / 4);
    let limits = ResourceLimits::STANDARD;
    let enabled = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &limits,
    )
    .unwrap();
    let ctx =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, enabled, NoDecodeState, &limits).unwrap();
    let insn = decode::Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &ctx)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(decode::sem_index(insn.instruction()).unwrap().get())];
    let feature_mask = [
        "SME",
        "SME2",
        "SME2p1",
        "SME_I16I64",
        "SME_I16I32",
        "SME_F64F64",
        "SME_F16F16",
        "SME_B16B16",
        "FP16",
        "BF16",
        "EBF16",
        "AFP",
    ]
    .iter()
    .fold(0_u64, |mask, feature| {
        mask | (1
            << guest::FEATURE_NAMES
                .iter()
                .position(|f| f == feature)
                .unwrap())
    });
    let convert = matches!(&args[2..], [mode, _, _] if mode == "convert");
    let group = convert || matches!(&args[2..], [mode] if mode == "group");
    let pred = matches!(&args[2..], [mode] if mode == "pred");
    // The FP conversion effects binding also checks ordinary SIMD/FP access.
    let permissions = 2 | if group { 16 } else { 0 } | if convert { 4 } else { 0 };
    let bindings =
        guest::Bindings::configured(128, (n * 8) as u16, feature_mask, permissions, None).unwrap();
    let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    let memory = matches!(&args[2..], [mode] if mode == "mem");
    const BASE: u64 = 0x8000;
    let fp = match &args[if convert { 3 } else { 2 }..] {
        [] => false,
        [_] if memory || group || pred => false,
        [fpcr, fpsr] => {
            for (reg, value) in [(regmap::REG_FPCR, fpcr), (regmap::REG_FPSR, fpsr)] {
                let value = u32::from_str_radix(value, 16).unwrap();
                set(&mut env, reg, &value.to_le_bytes());
            }
            true
        }
        _ => panic!("expected word, SVL in bytes, optionally FPCR and FPSR in hex"),
    };
    set(&mut env, regmap::REG_STREAMING, &[1]);
    set(&mut env, regmap::REG_ZA_ENABLED, &[1]);
    for r in 0..256 {
        let data = if r < n {
            &input[r * n..(r + 1) * n]
        } else {
            &[]
        };
        set(&mut env, regmap::za_row(r as u32), data);
    }
    let offset = n * n;
    let flags = [regmap::N, regmap::Z, regmap::C, regmap::V];
    if pred {
        for i in 8..32 {
            let row = i as usize % 16;
            set(
                &mut env,
                regmap::scalable_vector(i),
                &input[row * n..(row + 1) * n],
            );
        }
        for i in 2..16 {
            let start = i as usize * (n / 8);
            set(&mut env, regmap::predicate(i), &input[start..start + n / 8]);
        }
        for (reg, start) in [(14, offset), (15, offset + n)] {
            set(&mut env, regmap::gpr(reg, 64), &input[start..start + 8]);
            set(&mut env, regmap::gpr(reg, 32), &input[start..start + 4]);
        }
        let nzcv = u32::from_le_bytes(input[offset + 8..offset + 12].try_into().unwrap());
        for (i, flag) in flags.iter().enumerate() {
            set(
                &mut env,
                regmap::flag(*flag),
                &[((nzcv >> (31 - i)) & 1) as u8],
            );
        }
        set(&mut env, regmap::REG_FPSR, &[0]);
    }
    if group {
        set(&mut env, regmap::REG_ZT0, &input[..64]);
        set(&mut env, regmap::gpr(12, 32), &59_u32.to_le_bytes());
    }
    if memory {
        env = env
            .with_arm64_memory(MemoryPolicy {
                endian: MemoryEndian::Little,
                enforce_sp_alignment: true,
                enforce_zt_alignment: false,
                address_mask: u64::MAX,
                mops: None,
            })
            .unwrap();
        let address = BitVector::from_u64(BASE, 64).unwrap();
        env.initialize_memory_bytes(AddrSpace::Data, &address, &input[offset..offset + n])
            .unwrap();
        set(&mut env, regmap::gpr(16, 64), &BASE.to_le_bytes());
        set(&mut env, regmap::gpr(12, 32), &59_u32.to_le_bytes());
    }
    for (row, z) in [0, 1, 4, 5, 6, 7].into_iter().enumerate() {
        set(
            &mut env,
            regmap::scalable_vector(z),
            &input[row * n..(row + 1) * n],
        );
    }
    set(&mut env, regmap::gpr(8, 32), &61_u32.to_le_bytes());
    set(
        &mut env,
        regmap::scalable_vector(2),
        &input[offset..offset + n],
    );
    set(
        &mut env,
        regmap::scalable_vector(3),
        &input[offset + n..offset + 2 * n],
    );
    let preds = offset + 2 * n;
    set(&mut env, regmap::predicate(0), &input[preds..preds + n / 8]);
    set(&mut env, regmap::predicate(1), &input[preds + n / 8..]);
    // The program evaluates all maximum-width 64 x 64 lanes before masking to SVL.
    let mut config = ReferenceEmitterConfig::default();
    config.execution.max_steps = 2_000_000;
    config.execution.max_events = 300_000;
    config.execution.max_opaque_invocations = 20_000;
    let mut emitter = ReferenceEmitter::new(&mut env, config);
    let run = arm64::lift_checked(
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
        &insn,
        entry,
    );
    let result = emitter.finish_vm(run);
    assert!(
        matches!(&result.completion, Ok(ReferenceCompletion::Control(flow))
        if flow.kind() == ControlTransferKind::Fallthrough),
        "{:?}",
        result.completion
    );
    let mut output = Vec::with_capacity(n * n);
    for r in 0..n {
        let row = env.register(regmap::za_row(r as u32)).unwrap();
        for &limb in &row.limbs()[..n / 8] {
            output.extend(limb.to_le_bytes());
        }
    }
    if fp {
        for reg in [regmap::REG_FPCR, regmap::REG_FPSR] {
            let value = env.register(reg).unwrap().limbs()[0] as u32;
            output.extend(value.to_le_bytes());
        }
    }
    if memory {
        for i in 0..n {
            let address = BitVector::from_u64(BASE + i as u64, 64).unwrap();
            output.push(env.memory_byte(AddrSpace::Data, &address).unwrap());
        }
    }
    if group || pred {
        for i in 0..if pred { 32 } else { 8 } {
            let z = env.register(regmap::scalable_vector(i)).unwrap();
            for &limb in &z.limbs()[..n / 8] {
                output.extend(limb.to_le_bytes());
            }
        }
    }
    if group {
        for &limb in env.register(regmap::REG_ZT0).unwrap().limbs() {
            output.extend(limb.to_le_bytes());
        }
    }
    if pred {
        for i in 0..16 {
            let p = env.register(regmap::predicate(i)).unwrap();
            let mut raw = Vec::new();
            for &limb in p.limbs() {
                raw.extend(limb.to_le_bytes());
            }
            output.extend(&raw[..n / 8]);
        }
        let nzcv = flags.iter().enumerate().fold(0, |acc, (i, flag)| {
            acc | (env.register(regmap::flag(*flag)).unwrap().low_u64() << (31 - i))
        });
        for word in [
            env.register(regmap::gpr(14, 64)).unwrap().low_u64(),
            nzcv,
            env.register(regmap::REG_FPSR).unwrap().low_u64(),
        ] {
            output.extend(word.to_le_bytes());
        }
    }
    output
}

#[test]
fn smlall_broadcasts_the_indexed_byte_in_each_128_bit_segment() {
    let n = 32;
    let mut input = vec![0; n * n + 2 * n + n / 4];
    input[..n * n + n].fill(0xff); // All accumulator words and signed Z2 bytes are -1.
    let z3 = n * n + n;
    input[z3 + 15] = 0xff;
    input[z3 + 31] = 0x80;
    // SMLALL ZA.S[W8,12:15], Z2.B, Z3.B[15], W8=61. All four selected rows
    // use -1 from the first segment and -128 from the second segment.
    let args = ["c1039c43".into(), "32".into()];
    let output = execute(&args, &input);
    let mut expected = input[..n * n].to_vec();
    for row in 8..12 {
        expected[row * n..row * n + 16].fill(0);
        for word in expected[row * n + 16..(row + 1) * n].chunks_exact_mut(4) {
            word.copy_from_slice(&127_u32.to_le_bytes());
        }
    }
    assert_eq!(output, expected);
}
