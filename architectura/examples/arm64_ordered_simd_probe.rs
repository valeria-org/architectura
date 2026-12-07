//! Export the checked LDAPUR/STLUR lifts and the configured transfer units.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::pair_memory::{
    PairMemoryError, PairMemoryPolicy, ScaGranule, SIMD_ORDERED,
};
use architectura::arm64::{
    self,
    guest::{Bindings, FEATURE_NAMES},
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::aarch64_guest::MemoryPolicy;
use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, Atomicity, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    FaultClass, FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryEndian, NoDecodeState, NoState,
    OpaqueMemoryBehavior, OpaqueValueRef, RegisterDesc, ResourceLimits,
};
use std::io::{self, Write};
use std::num::NonZeroU64;

const BASE: u64 = 0x4000;
const V0: RegisterDesc = RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128);
const WIDTHS: [u16; 5] = [8, 16, 32, 64, 128];
const FP_AND_RCPC3: u8 = 0x42;

fn feature(name: &str) -> u64 {
    1 << FEATURE_NAMES
        .iter()
        .position(|candidate| *candidate == name)
        .unwrap()
}

#[derive(Debug)]
struct Observation {
    fault: &'static str,
    vector: [u64; 2],
    order: String,
    width: u16,
    writes: usize,
    address: Option<u64>,
    memory: [u8; 16],
    changed: u64,
}

fn policy(granule: i32, flags: u8) -> PairMemoryPolicy {
    PairMemoryPolicy {
        granule: match granule {
            -1 => ScaGranule::Unbounded,
            0 => ScaGranule::NoLse2,
            bytes => ScaGranule::Bytes(NonZeroU64::new(bytes as u64).unwrap()),
        },
        non_aligned_access: flags & 1 != 0,
        alignment_enforced: flags & 2 != 0,
        write_back_shareable: flags & 4 != 0,
        misaligned_atomic: flags & 8 != 0,
        ordered_simd_non_wb_fault: flags & 16 != 0,
        ..PairMemoryPolicy::FLAT_BASELINE
    }
}

fn execute(
    decode: &DecodeContext<NoDecodeState>,
    memory: PairMemoryPolicy,
    word: u32,
    base: u64,
    seed_base: u64,
    flags: u8,
) -> Observation {
    let load = word & (1 << 22) != 0;
    let endian = if flags & 32 == 0 {
        MemoryEndian::Little
    } else {
        MemoryEndian::Big
    };
    let mut features = 0;
    if flags & 64 != 0 {
        features |= feature("LRCPC3");
    }
    if flags & 4 != 0 {
        features |= feature("SME");
    }
    let permissions = (4 * u8::from(flags & 2 != 0)) | (8 * u8::from(flags & 16 != 0));
    let fault_kind = FaultKind::new(
        "probe.simd.access",
        FaultTrigger::Privileged,
        FaultClass::Fault,
    );
    let mut env = ConcreteEnvironment::new()
        .with_arm64_pair_memory(memory)
        .with_arm64_bindings(
            Bindings::configured(128, 128, features, permissions, Some(fault_kind)).unwrap(),
        )
        .with_arm64_memory(MemoryPolicy {
            endian,
            enforce_sp_alignment: flags & 1 != 0,
            enforce_zt_alignment: false,
            address_mask: if flags & 128 != 0 {
                0x00ff_ffff_ffff_ffff
            } else {
                u64::MAX
            },
            mops: None,
        })
        .unwrap();
    env.set_register(
        regmap::gpr(word >> 5 & 31, 64),
        BitVector::from_u64(base, 64).unwrap(),
    )
    .unwrap();
    let lanes = if load {
        [0x9999_9999_9999_9999; 2]
    } else {
        [0x8786_8584_8382_8180, 0x8f8e_8d8c_8b8a_8988]
    };
    for width in WIDTHS {
        let value = if width < 128 {
            BitVector::from_u64(lanes[0] & (u64::MAX >> (64 - width)), width).unwrap()
        } else {
            BitVector::from_limbs(128, &lanes).unwrap()
        };
        env.set_register(
            RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, width),
            value,
        )
        .unwrap();
    }
    let mut scalable = [0; 32];
    scalable[..2].copy_from_slice(&lanes);
    env.set_register(
        regmap::scalable_vector(0),
        BitVector::from_limbs(2048, &scalable).unwrap(),
    )
    .unwrap();
    // The disabled FP case must fault without consulting streaming state.
    if flags != 0x4d {
        env.set_register(
            regmap::REG_STREAMING,
            BitVector::from_u64(u64::from(flags & 8 != 0), 1).unwrap(),
        )
        .unwrap();
    }
    let seed: Vec<_> = (0..48).collect();
    env.initialize_memory_bytes(
        AddrSpace::Data,
        &BitVector::from_u64(seed_base, 64).unwrap(),
        &seed,
    )
    .unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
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
    let trace = emitter.finish_vm(lifted);
    let fault = match trace.completion.unwrap_or_else(|error| {
        panic!("{word:08x}, base {base:#x}, flags {flags:#x}, {memory:?}: {error:?}")
    }) {
        ReferenceCompletion::Control(_) => "-",
        ReferenceCompletion::ArchitecturalExit(exit) => {
            assert!(trace.outcome.state_delta.registers.is_empty());
            assert!(trace.outcome.state_delta.memory.is_empty());
            exit.kind.name
        }
        other => panic!("unexpected completion {other:?}"),
    };
    let mut address = None;
    let mut order = None;
    for event in &trace.outcome.events {
        let ExecutionEvent::Opaque {
            descriptor,
            arguments,
            outputs,
            ..
        } = event
        else {
            continue;
        };
        if descriptor.identity.name == "aarch64.rcpc.simd.prepare" {
            assert_eq!(arguments[0].low_u64(), u64::from(word));
            assert_eq!(arguments[1].low_u64(), base);
            address = outputs.first().map(BitVector::low_u64);
            continue;
        }
        if !matches!(
            descriptor.identity.name.as_str(),
            "aarch64.rcpc.simd.load" | "aarch64.rcpc.simd.store"
        ) {
            continue;
        }
        assert!(order.is_none());
        assert_eq!(Some(arguments[1].low_u64()), address);
        let OpaqueMemoryBehavior::Events(events) = &descriptor.memory else {
            panic!("{descriptor:?}")
        };
        let [access] = events.as_slice() else {
            panic!("{events:?}")
        };
        assert_eq!(access.address, Some(OpaqueValueRef::Input(1)));
        let Atomicity::GuestDefined {
            policy,
            group: None,
        } = access.atomicity
        else {
            panic!("{access:?}");
        };
        assert_eq!(policy, SIMD_ORDERED);
        let bits = if load {
            descriptor.outputs[0].bits
        } else {
            arguments[2].bits()
        };
        order = Some((format!("{:?}", access.ordering), bits));
    }
    let writes = trace.outcome.state_delta.memory.len();
    for delta in &trace.outcome.state_delta.memory {
        assert_eq!(delta.request.endian, endian);
        assert_eq!(
            delta.request.ordering,
            architectura_core::MemoryOrdering::Release
        );
    }
    assert_eq!(address.is_some(), order.is_some());
    let vector = env
        .read_register(if load && fault == "-" {
            regmap::scalable_vector(0)
        } else {
            V0
        })
        .unwrap();
    let mut memory_mask = 0u64;
    let mut first_bytes = [0; 16];
    for (index, before) in seed.into_iter().enumerate() {
        let address = BitVector::from_u64(seed_base + index as u64, 64).unwrap();
        let after = env.memory_byte(AddrSpace::Data, &address).unwrap();
        if index < first_bytes.len() {
            first_bytes[index] = after;
        }
        if before != after {
            memory_mask |= 1 << index;
        }
    }
    let (order, width) = order.unwrap_or(("-".to_owned(), 0));
    Observation {
        fault,
        vector: [vector.limbs()[0], vector.limbs()[1]],
        order,
        width,
        writes,
        address,
        memory: first_bytes,
        changed: memory_mask,
    }
}

fn main() -> io::Result<()> {
    let all = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|n| DecodeFeature(n as u16)),
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let decode = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        all,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for bits in WIDTHS {
        for granule in [0, 16, 32, 64, 128, -1] {
            for flags in 0..32 {
                for offset in 0..granule.max(32) as u64 {
                    let units =
                        match policy(granule, flags).resolve(SIMD_ORDERED, BASE + offset, bits) {
                            Ok(plan) => plan.unit_bytes(),
                            Err(PairMemoryError::AlignmentFault) => 0,
                            Err(error) => panic!("{error:?}"),
                        };
                    writeln!(out, "plan,{bits},{granule},{flags},{offset},{units}")?;
                }
            }
        }
    }
    for (size, bits) in WIDTHS.into_iter().enumerate() {
        let store = if bits == 128 {
            0x1d80_0820
        } else {
            0x1d00_0820 | (size as u32) << 30
        };
        for load in [false, true] {
            let word = store | (u32::from(load) << 22);
            for granule in [0, 16, 32] {
                for flags in [4, 5, 6, 7] {
                    for offset in 0..=16 {
                        let observation = execute(
                            &decode,
                            policy(granule, flags),
                            word,
                            BASE + offset,
                            BASE,
                            FP_AND_RCPC3,
                        );
                        let Observation {
                            fault,
                            vector: [low, high],
                            order,
                            width,
                            writes,
                            address,
                            changed,
                            ..
                        } = observation;
                        let (order, width, selector) = if fault == "-" {
                            (order.as_str(), width, SIMD_ORDERED.selector)
                        } else {
                            assert_eq!(fault, "aarch64.ordered_simd.alignment");
                            ("-", 0, 0)
                        };
                        assert_eq!(address, Some(BASE + offset));
                        writeln!(out, "lift,{word:08x},{bits},{granule},{flags},{offset},{},{low:016x},{high:016x},{order},{width},{writes},{selector},{changed:012x}", u8::from(fault != "-"))?;
                    }
                }
            }
        }
    }
    write_guest_cases(&decode, &mut out)?;
    out.flush()
}

fn write_guest_cases(
    decode: &DecodeContext<NoDecodeState>,
    out: &mut impl Write,
) -> io::Result<()> {
    let every_offset: Vec<i16> = (-256..=255).collect();
    for (size, width) in WIDTHS.into_iter().enumerate() {
        let class = if width == 128 {
            0x1d80_0800
        } else {
            0x1d00_0800 | (size as u32) << 30
        };
        for load in [false, true] {
            for rn in [1, 31] {
                for flags in [0x03, 0x41, 0x43, 0x4d, 0x4f, 0x5f, 0x63, 0x83, 0xc3, 0xe3] {
                    for base in [BASE, BASE + 1] {
                        let offsets: &[i16] =
                            if width == 8 && load && rn == 1 && flags == 0x43 && base == BASE {
                                &every_offset
                            } else {
                                &[-256, -17, -16, -1, 0, 1, 7, 8, 15, 16, 255]
                            };
                        for &immediate in offsets {
                            let word = class
                                | (u32::from(load) << 22)
                                | (rn << 5)
                                | ((immediate as u32 & 0x1ff) << 12);
                            let tagged_base = if flags & 128 != 0 {
                                base | (0xcd << 56)
                            } else {
                                base
                            };
                            let seed = base.wrapping_add_signed(i64::from(immediate));
                            let observation =
                                execute(decode, policy(32, 5), word, tagged_base, seed, flags);
                            let Observation {
                                fault,
                                vector: [low, high],
                                order,
                                width: event_width,
                                writes,
                                address,
                                memory,
                                changed,
                            } = observation;
                            writeln!(out, "guest,{word:08x},{width},{flags},{tagged_base:016x},{fault},{order},{event_width},{writes},{:016x},{low:016x},{high:016x},{:032x},{changed:012x}",
                                address.unwrap_or(0), u128::from_be_bytes(memory))?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
