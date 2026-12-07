//! Export decoder admission and ordered lane execution for the Arm verifier.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::guest::{Bindings, FEATURE_NAMES};
use architectura::arm64::pair_memory::{PairMemoryPolicy, ScaGranule, SIMD_ORDERED};
use architectura::arm64::rcpc::RcpcLevel;
use architectura::arm64::{
    self, regmap, A64, ARM64_FEATURE_LRCPC, ARM64_FEATURE_LRCPC2, ARM64_FEATURE_LRCPC3,
    ARM64_FEATURE_LSC64B, ARM64_FEATURE_LSCP, ARM64_FEATURE_SVE_LRCPC, ARM64_MANIFEST,
    ARM64_SEMANTICS,
};
use architectura::reference::aarch64_guest::MemoryPolicy;
use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig,
};
use architectura_core::{
    AddrSpace, Atomicity, BinaryMode, DecodeContext, DecodeFeature, Decoder, DecoderFailureKind,
    EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryEndian,
    NoDecodeState, NoState, OpaqueMemoryBehavior, OpaqueValueRef, RegisterDesc, ResourceLimits,
};
use std::io::{self, BufRead, Write};
use std::num::NonZeroU64;

const FLAGS: [DecodeFeature; 8] = [
    ARM64_FEATURE_LRCPC,
    ARM64_FEATURE_LRCPC2,
    ARM64_FEATURE_LRCPC3,
    ARM64_FEATURE_SVE_LRCPC,
    DecodeFeature(1),
    DecodeFeature(0),
    ARM64_FEATURE_LSCP,
    ARM64_FEATURE_LSC64B,
];
const INITIAL: [u64; 2] = [0x8786_8584_8382_8180, 0x8f8e_8d8c_8b8a_8988];
const BASE: u64 = 0x4000;

fn decode_context(flags: u8) -> DecodeContext<NoDecodeState> {
    let features = EnabledFeatures::try_from_iter(
        FLAGS
            .into_iter()
            .enumerate()
            .filter_map(|(bit, f)| (flags >> bit & 1 != 0).then_some(f)),
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn write_admission(out: &mut impl Write) -> io::Result<()> {
    let profiles: Vec<_> = (0..=u8::MAX).map(decode_context).collect();
    for field in 0..16u64 {
        for sve2p3 in [false, true] {
            let level = RcpcLevel::from_isar1(0xf0ff_0000_a00a_ffff | (field << 20), sve2p3);
            let id = level.map_or(255, |level| level as u8);
            let capability = level
                .and_then(RcpcLevel::decode_feature)
                .map(|feature| ARM64_MANIFEST.extensions[usize::from(feature.0)].name)
                .unwrap_or("-");
            writeln!(out, "id,{field},{},{id},{capability}", u8::from(sve2p3))?;
        }
    }
    for word in io::stdin().lock().lines() {
        let word = u32::from_str_radix(word?.trim(), 16).unwrap();
        let mut supported = [0u128; 2];
        for (index, profile) in profiles.iter().enumerate() {
            match Farm64Decoder.decode(&word.to_le_bytes(), 0x1000, profile) {
                Ok(_) => supported[index / 128] |= 1 << (index % 128),
                Err(error) => assert_eq!(
                    error.kind,
                    DecoderFailureKind::InvalidEncoding,
                    "{word:08x}"
                ),
            }
        }
        writeln!(
            out,
            "decode,{word:08x},{:032x}{:032x}",
            supported[1], supported[0]
        )?;
    }
    Ok(())
}

fn bits(value: u64, width: u16) -> BitVector {
    BitVector::from_u64(value, width).unwrap()
}

fn features(names: &[&str]) -> u64 {
    names
        .iter()
        .map(|name| {
            1u64 << FEATURE_NAMES
                .iter()
                .position(|candidate| candidate == name)
                .unwrap()
        })
        .sum()
}

fn lane(
    out: &mut impl Write,
    load: bool,
    lane: u8,
    flags: u8,
    stage: u8,
    offset: u64,
) -> io::Result<()> {
    let lse2 = flags & 8 != 0;
    let endian = if flags & 4 == 0 {
        MemoryEndian::Little
    } else {
        MemoryEndian::Big
    };
    let mut guest_features = features(&["AdvSIMD", "LRCPC3"]);
    if stage == 3 || stage == 4 {
        guest_features |= features(&["SME"]);
    }
    if stage == 5 {
        guest_features &= !features(&["LRCPC3"]);
    }
    if stage == 6 {
        guest_features ^= features(&["LRCPC3", "SVE_LRCPC"]);
    }
    if stage == 7 {
        guest_features &= !features(&["AdvSIMD"]);
    }
    let permitted = (4 * u8::from(stage != 1)) | (8 * u8::from(stage == 4));
    let access_trap = FaultKind::new(
        "probe.simd.access",
        FaultTrigger::Privileged,
        FaultClass::Fault,
    );
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(
            Bindings::configured(128, 128, guest_features, permitted, Some(access_trap)).unwrap(),
        )
        .with_arm64_memory(MemoryPolicy {
            endian,
            enforce_sp_alignment: stage == 2,
            enforce_zt_alignment: false,
            address_mask: u64::MAX,
            mops: None,
        })
        .unwrap()
        .with_arm64_pair_memory(PairMemoryPolicy {
            granule: if lse2 {
                ScaGranule::Bytes(NonZeroU64::new(16).unwrap())
            } else {
                ScaGranule::NoLse2
            },
            non_aligned_access: flags & 1 != 0,
            alignment_enforced: flags & 2 != 0,
            ..PairMemoryPolicy::FLAT_BASELINE
        });
    let rn = if stage == 2 { regmap::SP } else { 1 };
    env.set_register(regmap::gpr(rn, 64), bits(BASE + offset, 64))
        .unwrap();
    env.set_register(
        regmap::REG_STREAMING,
        bits(u64::from(stage == 3 || stage == 4), 1),
    )
    .unwrap();
    env.set_register(regmap::REG_ZA_ENABLED, bits(0, 1))
        .unwrap();
    let v0 = RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128);
    env.set_register(v0, BitVector::from_limbs(128, &INITIAL).unwrap())
        .unwrap();
    let mut scalable = [0; 32];
    scalable[..2].copy_from_slice(&INITIAL);
    env.set_register(
        regmap::scalable_vector(0),
        BitVector::from_limbs(2048, &scalable).unwrap(),
    )
    .unwrap();
    let seed: Vec<_> = (0..32).collect();
    env.initialize_memory_bytes(AddrSpace::Data, &bits(BASE, 64), &seed)
        .unwrap();
    let word = 0x0d01_8400u32 | (u32::from(load) << 22) | (u32::from(lane) << 30) | rn << 5;
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &decode_context(36))
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    let execution = emitter.finish_vm(lifted);
    let fault = match execution
        .completion
        .unwrap_or_else(|error| panic!("{word:08x},{flags},{stage},{offset}: {error:?}"))
    {
        ReferenceCompletion::Control(_) => "-",
        ReferenceCompletion::ArchitecturalExit(exit) => exit.kind.name,
        completion => panic!("{completion:?}"),
    };
    let mut order = "-".to_owned();
    for event in &execution.outcome.events {
        if let ExecutionEvent::Opaque {
            descriptor,
            arguments,
            ..
        } = event
            && descriptor.identity.revision == 1
            && descriptor
                .identity
                .name
                .starts_with("aarch64.decoder_extension.memory.")
        {
            let OpaqueMemoryBehavior::Events(events) = &descriptor.memory else {
                panic!("{descriptor:?}")
            };
            let [access] = events.as_slice() else {
                panic!("{events:?}")
            };
            assert_eq!(access.address, Some(OpaqueValueRef::Input(1)));
            assert_eq!(arguments[1].low_u64(), BASE + offset);
            assert_eq!(
                access.atomicity,
                Atomicity::GuestDefined {
                    policy: SIMD_ORDERED,
                    group: None
                }
            );
            order = format!("{:?}", access.ordering);
        }
    }
    let stores = &execution.outcome.state_delta.memory;
    for store in stores {
        assert_eq!(store.request.endian, endian);
        assert_eq!(
            store.request.ordering,
            architectura_core::MemoryOrdering::Release
        );
    }
    let vector = env.register(regmap::scalable_vector(0)).unwrap().limbs();
    let value = (0..8)
        .map(|i| {
            env.memory_byte(AddrSpace::Data, &bits(BASE + offset + i, 64))
                .unwrap()
        })
        .fold(0u64, |value, byte| value << 8 | u64::from(byte));
    writeln!(
        out,
        "lane,{},{lane},{flags},{stage},{offset},{fault},{order},{:016x},{:016x},{value:016x},{}",
        u8::from(load),
        vector[0],
        vector[1],
        stores.len()
    )
}

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    write_admission(&mut out)?;
    for load in [false, true] {
        for index in 0..2 {
            for flags in 0..16 {
                for stage in 0..8 {
                    for offset in if stage == 0 { 0..=16 } else { 0..=1 } {
                        lane(&mut out, load, index, flags, stage, offset)?;
                    }
                }
            }
        }
    }
    out.flush()
}
