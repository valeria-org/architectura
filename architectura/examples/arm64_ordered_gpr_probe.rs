//! Execute A64 ordered scalar transfers against the flat reference environment.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::pair_memory::{
    PairMemoryError, PairMemoryPolicy, ScaGranule, GPR_ORDERED,
};
use architectura::arm64::{
    self, regmap, CpaLevel, CpaPolicy, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::aarch64_guest::{MemoryPolicy, State};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, FaultInjectingEnvironment, NthMemoryFault,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceEnvironment,
    ReferenceTraceEvent, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, Atomicity, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    FaultClass, FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryEndian, MemoryOrdering,
    NoDecodeState, NoState, ResourceLimits,
};
use std::io::{self, Write};
use std::num::{NonZeroU64, NonZeroUsize};

const BASE: u64 = 0x4000;
const LOAD_SEED: u64 = 0x9999_9999_9999_9999;
const STORE_SEED: u64 = 0x8786_8584_8382_8180;
const ADDRESS_SEED: u64 = 0x1122_3344_5566_7788;
const ADDRESS_SENTINEL: u64 = 0x9999;
const ADDRESS_BITS: u64 = 0x00ff_ffff_ffff_ffff;
const TRANSFERS: [[u32; 2]; 3] = [
    [0x08dffc20, 0x089ffc20], // LDAR / STLR
    [0x19400020, 0x19000020], // LDAPUR / STLUR
    [0x08df7c20, 0x089f7c20], // LDLAR / STLLR
];
const WIDTHS: [u16; 4] = [8, 16, 32, 64];

fn bv(value: u64, bits: u16) -> BitVector {
    BitVector::from_u64(value, bits).unwrap()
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
        ..PairMemoryPolicy::FLAT_BASELINE
    }
}

fn environment(
    memory: PairMemoryPolicy,
    cpa: Option<CpaPolicy>,
    endian: MemoryEndian,
    mask: u64,
    stack: bool,
) -> ConcreteEnvironment {
    let mut guest = State::default();
    guest.cpa = cpa;
    ConcreteEnvironment::new()
        .with_arm64_services(guest)
        .with_arm64_pair_memory(memory)
        .with_arm64_memory(MemoryPolicy {
            endian,
            enforce_sp_alignment: stack,
            enforce_zt_alignment: false,
            address_mask: mask,
            mops: None,
        })
        .unwrap()
}

fn seed_registers(env: &mut ConcreteEnvironment, base: u64, word: u32, data: u64) {
    let base_reg = regmap::gpr(word >> 5 & 31, 64);
    env.set_register(base_reg, bv(base, 64)).unwrap();
    env.set_register(regmap::gpr(0, 64), bv(data, 64)).unwrap();
    env.set_register(regmap::gpr(0, 32), bv(data & u64::from(u32::MAX), 32))
        .unwrap();
}

#[derive(Default)]
struct Observation {
    fault: &'static str,
    prepared: Option<(u64, u64)>,
    order: Option<MemoryOrdering>,
    writes: usize,
    access_step: usize,
    writeback_step: usize,
}

fn execute(
    decode: &DecodeContext<NoDecodeState>,
    env: &mut impl ReferenceEnvironment,
    word: u32,
    endian: MemoryEndian,
) -> Observation {
    let base_reg = regmap::gpr(word >> 5 & 31, 64);
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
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
    let report = emitter.finish_vm(lifted);
    let fault = match report
        .completion
        .unwrap_or_else(|err| panic!("{word:08x}: {err:?}"))
    {
        ReferenceCompletion::Control(_) => "-",
        ReferenceCompletion::ArchitecturalExit(exit) => {
            assert!(report.outcome.state_delta.registers.is_empty());
            assert!(report.outcome.state_delta.memory.is_empty());
            exit.kind.name
        }
        other => panic!("{word:08x}: {other:?}"),
    };
    let mut observed = Observation {
        fault,
        ..Observation::default()
    };
    for event in report.trace {
        if let ReferenceTraceEvent::MemoryFault { request, .. } = event {
            assert_eq!(request.endian, endian);
            assert_eq!(
                request.atomicity,
                Atomicity::GuestDefined {
                    policy: GPR_ORDERED,
                    group: None
                }
            );
        }
    }
    for (step, event) in report.outcome.events.iter().enumerate() {
        let (address, request) = match event {
            ExecutionEvent::Opaque {
                descriptor,
                outputs,
                ..
            } if descriptor.identity.name == "aarch64.memory.address" => {
                if let [address, updated] = outputs.as_slice() {
                    observed.prepared = Some((address.low_u64(), updated.low_u64()));
                }
                continue;
            }
            ExecutionEvent::RegisterWrite(delta) if delta.register.id == base_reg.id => {
                observed.writeback_step = step + 1;
                continue;
            }
            ExecutionEvent::MemoryLoad {
                address, request, ..
            } => (address, request),
            ExecutionEvent::MemoryStoreProgress {
                address,
                request,
                writes,
                completed,
                ..
            } => {
                assert!(completed);
                let mut next = address.low_u64();
                for delta in writes {
                    assert_eq!(delta.request.ordering, request.ordering);
                    assert_eq!(delta.request.endian, endian);
                    assert_eq!(delta.request.atomicity, request.atomicity);
                    assert_eq!(delta.address.low_u64(), next);
                    next += u64::from(delta.request.data_width_bits / 8);
                }
                assert_eq!(
                    next - address.low_u64(),
                    u64::from(request.data_width_bits / 8)
                );
                observed.writes = writes.len();
                (address, request)
            }
            _ => continue,
        };
        assert!(observed.order.is_none());
        assert_eq!(observed.prepared.unwrap().0, address.low_u64());
        assert_eq!(request.endian, endian);
        assert_eq!(
            request.atomicity,
            Atomicity::GuestDefined {
                policy: GPR_ORDERED,
                group: None
            }
        );
        observed.order = Some(request.ordering);
        observed.access_step = step + 1;
    }
    assert_eq!(report.outcome.state_delta.memory.len(), observed.writes);
    observed
}

fn memory_byte(env: &ConcreteEnvironment, address: u64) -> u8 {
    env.memory_byte(AddrSpace::Data, &bv(address, 64)).unwrap()
}

fn transfers(decode: &DecodeContext<NoDecodeState>, out: &mut impl Write) -> io::Result<()> {
    let seed: Vec<_> = (0..48).collect();
    for (family, words) in TRANSFERS.iter().enumerate() {
        for (size, width) in WIDTHS.into_iter().enumerate() {
            for granule in [0, 16, 32] {
                for flags in 0..8u8 {
                    let endian = if flags & 4 == 0 {
                        MemoryEndian::Little
                    } else {
                        MemoryEndian::Big
                    };
                    for offset in 0..=16 {
                        for (store, word) in words.iter().enumerate() {
                            let word = word | ((size as u32) << 30);
                            let mut env = environment(
                                policy(granule, flags & 3 | 4),
                                None,
                                endian,
                                u64::MAX,
                                false,
                            );
                            let base = BASE + offset;
                            seed_registers(
                                &mut env,
                                base,
                                word,
                                if store == 0 { LOAD_SEED } else { STORE_SEED },
                            );
                            env.initialize_memory_bytes(AddrSpace::Data, &bv(BASE, 64), &seed)
                                .unwrap();
                            let observed = execute(decode, &mut env, word, endian);
                            assert_eq!(observed.prepared.unwrap().0, base);
                            assert_eq!(observed.writeback_step, 0);
                            let data = env.read_register(regmap::gpr(0, 64)).unwrap().low_u64();
                            let order = observed
                                .order
                                .map_or("-".to_owned(), |order| format!("{order:?}"));
                            let bytes: Vec<_> = (0..seed.len())
                                .map(|i| memory_byte(&env, BASE + i as u64))
                                .collect();
                            let mask = seed
                                .iter()
                                .zip(&bytes)
                                .enumerate()
                                .fold(0u64, |mask, (i, (a, b))| mask | (u64::from(a != b) << i));
                            let last = base + u64::from(width / 8) - 1;
                            writeln!(out, "lift,{family},{width},{granule},{flags},{offset},{store},{},{order},{:016x},{},{:02x},{:02x},{mask:x}",
                                observed.fault, data, observed.writes, memory_byte(&env, base), memory_byte(&env, last))?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn plans(out: &mut impl Write) -> io::Result<()> {
    for granule in [0i32, 16, 32, 64, 128, -1] {
        for flags in 0..16u8 {
            for width in WIDTHS {
                for offset in 0..granule.max(32) as u64 {
                    let size =
                        match policy(granule, flags).resolve(GPR_ORDERED, BASE + offset, width) {
                            Ok(plan) => plan.unit_bytes(),
                            Err(PairMemoryError::AlignmentFault) => 0,
                            Err(error) => panic!("{error:?}"),
                        };
                    writeln!(out, "plan,{granule},{flags},{width},{offset},{size}")?;
                }
            }
        }
    }
    Ok(())
}

const ADDRESS_CASES: [(u32, u64); 12] = [
    (0xd9408020, 0x20ff_ffff_ffff_fff8), // LDAPUR +8
    (0xd91f8020, 0x2000_0000_0000_0000), // STLUR -8
    (0x599f8020, 0x2000_0000_0000_0000), // LDAPURSH -8
    (0xd9800820, 0x2000_0000_0000_0000), // STLR -8 pre-index
    (0xd9c00820, 0x2000_0000_0000_0010), // LDAPR +8 post-index
    (0xd9800820, 0x2000_0000_0000_0018), // STLR -8 pre-index, mapped
    (0x08dfffe0, 17),                    // LDARB, SP misaligned
    (0x089fffe0, 17),                    // STLRB, SP misaligned
    (0xd9c00820, 0x20ff_ffff_ffff_fff8), // LDAPR post-index with carry
    (0xc8dffc3f, 16),                    // LDAR XZR
    (0xd940003f, 16),                    // LDAPUR XZR
    (0xc8df7c3f, 16),                    // LDLAR XZR
];

fn address_cases(decode: &DecodeContext<NoDecodeState>, out: &mut impl Write) -> io::Result<()> {
    for level in 0..=2 {
        for enable in [false, true] {
            for (index, (word, base)) in ADDRESS_CASES.into_iter().enumerate() {
                let cpa = CpaLevel::from_isar3(level).unwrap();
                let cpa = CpaPolicy::from_sctlr2(cpa, u64::from(enable) << 9, false, false);
                let mask = match index {
                    4 | 5 => ADDRESS_BITS,
                    8 => 0xff,
                    _ => u64::MAX,
                };
                let endian = MemoryEndian::Little;
                let stack = matches!(index, 6 | 7);
                let mut env = environment(
                    PairMemoryPolicy::FLAT_BASELINE,
                    Some(cpa),
                    endian,
                    mask,
                    stack,
                );
                seed_registers(&mut env, base, word, ADDRESS_SENTINEL);
                let seed_address = if index == 8 { 0xf8 } else { 16 };
                let seed = if stack { 0x17 } else { ADDRESS_SEED };
                env.initialize_memory_bytes(
                    AddrSpace::Data,
                    &bv(seed_address, 64),
                    &seed.to_le_bytes(),
                )
                .unwrap();
                let fault =
                    FaultKind::new("probe.data.abort", FaultTrigger::Page, FaultClass::Fault);
                let count = NonZeroUsize::new(if index < 4 { 1 } else { 2 }).unwrap();
                let mut injected =
                    FaultInjectingEnvironment::new(env, NthMemoryFault::any(count, fault));
                let observed = execute(decode, &mut injected, word, endian);
                let mut env = injected.into_inner();
                let (address, updated) = observed.prepared.unwrap_or_default();
                let register = env.read_register(regmap::gpr(0, 64)).unwrap().low_u64();
                let base_reg = env
                    .read_register(regmap::gpr(word >> 5 & 31, 64))
                    .unwrap()
                    .low_u64();
                let bytes = std::array::from_fn(|i| memory_byte(&env, seed_address + i as u64));
                let order = observed
                    .order
                    .map_or("-".to_owned(), |order| format!("{order:?}"));
                writeln!(out, "address,{index},{level},{},{},{address:016x},{updated:016x},{base_reg:016x},{register:016x},{:016x},{order},{},{}",
                    u8::from(enable), observed.fault, u64::from_le_bytes(bytes), observed.access_step, observed.writeback_step)?;
            }
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|n| DecodeFeature(n as u16)),
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let decode = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let mut out = io::BufWriter::new(io::stdout().lock());
    plans(&mut out)?;
    transfers(&decode, &mut out)?;
    address_cases(&decode, &mut out)?;
    out.flush()
}
