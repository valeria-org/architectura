//! Record ordinary A64 address preparation, access ordering, and writeback.
use architectura::arm64::decode::{Farm64Decoder, sem_index};
use architectura::arm64::{
    self, A64, ARM64_MANIFEST, ARM64_SEMANTICS, CpaLevel, CpaPolicy,
    guest::{Bindings, FEATURE_NAMES},
    regmap,
};
use architectura::reference::aarch64_guest::{MemoryPolicy, State};
use architectura::reference::aarch64_memory::RangePrefetch;
use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, FaultInjectingEnvironment, NthMemoryFault,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FaultClass,
    FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryEndian, MemoryOrdering, NoDecodeState,
    NoState, RegisterDesc, ResourceLimits,
};
use std::io::{self, Write};
use std::num::NonZeroUsize;

const WORDS: [u32; 22] = [
    0xf9400420, 0xf8008c20, 0xf85f8020, 0xf822d820, 0xa9408c20, 0xa9808c20, 0xfd400420, 0xfc1f8020,
    0x69ff0c20, 0xa8408c20, 0xa8008c20, 0xf85e0420, 0xa8be0c20, 0xa8fe0c20, 0xf81e0420, 0xf85fffe0,
    0xf81ff7e0, 0x39402020, 0xb9800820, 0xf8625820, 0x58000080, 0xf85f8c20,
];
const VALUES: [u64; 2] = [0x1122334455667788, 0x99aabbccddeeff00];
const FIRST: u64 = 0x9999;
const SECOND: u64 = 0x3333;
const DATA_ABORT: FaultKind =
    FaultKind::new("probe.data.abort", FaultTrigger::Page, FaultClass::Fault);
const SIMD_FAULT: FaultKind = FaultKind::new(
    "probe.simd.trap",
    FaultTrigger::Privileged,
    FaultClass::Fault,
);
const PC: u64 = 0x1000;

fn bv(v: u64, bits: u16) -> BitVector {
    BitVector::from_u64(v, bits).unwrap()
}

fn observe(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
    index: usize,
    level: u64,
    enable: bool,
    inject: bool,
    fp: bool,
) -> io::Result<()> {
    let cpa = CpaLevel::from_isar3(level).unwrap();
    let mut guest = State::default();
    guest.cpa = Some(CpaPolicy::from_sctlr2(
        cpa,
        u64::from(enable) << 9,
        false,
        false,
    ));
    let stack = matches!(index, 15 | 16);
    let postindex = (11..=14).contains(&index);
    let mapped = postindex || index == 21;
    let base = match index {
        2 | 3 | 7 | 8 => 0x2000000000000000,
        11..=14 => 0x2000000000000010,
        15 | 16 => 17,
        19 => 0x20fffff800000008,
        21 => 0x2000000000000018,
        _ => 0x20fffffffffffff8,
    };
    let base_reg = regmap::gpr(if stack { 31 } else { 1 }, 64);
    let streaming = matches!(index, 6 | 7);
    let features = if streaming {
        1 << FEATURE_NAMES
            .iter()
            .position(|name| *name == "SME")
            .unwrap()
    } else {
        0
    };
    let mut env = ConcreteEnvironment::new()
        .with_arm64_services(guest)
        .with_arm64_bindings(
            Bindings::configured(128, 128, features, u8::from(fp) << 2, Some(SIMD_FAULT)).unwrap(),
        )
        .with_arm64_memory(MemoryPolicy {
            endian: MemoryEndian::Little,
            enforce_sp_alignment: stack,
            enforce_zt_alignment: false,
            address_mask: if mapped {
                0x00ff_ffff_ffff_ffff
            } else {
                u64::MAX
            },
            mops: None,
        })
        .unwrap();
    for (reg, value) in [
        (regmap::gpr(0, 64), FIRST),
        (base_reg, base),
        (regmap::gpr(2, 64), u64::MAX),
        (regmap::gpr(3, 64), SECOND),
    ] {
        env.set_register(reg, bv(value, 64)).unwrap();
    }
    env.set_register(regmap::gpr(2, 32), bv(u64::from(u32::MAX), 32))
        .unwrap();
    env.set_register(regmap::REG_STREAMING, bv(u64::from(streaming), 1))
        .unwrap();
    for width in [64, 128, 2048] {
        let reg = RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, width);
        env.set_register(reg, bv(FIRST, width)).unwrap();
    }
    let seed: Vec<_> = VALUES.into_iter().flat_map(u64::to_le_bytes).collect();
    let seed_address = if index == 20 { PC + 16 } else { 16 };
    env.initialize_memory_bytes(AddrSpace::Data, &bv(seed_address, 64), &seed)
        .unwrap();
    let injection = NthMemoryFault::any(
        NonZeroUsize::new(if inject { 1 } else { 2 }).unwrap(),
        DATA_ABORT,
    );
    let mut env = FaultInjectingEnvironment::new(env, injection);

    let word = WORDS[index];
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, decode)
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
    let report = emitter.finish_vm(lifted);
    let fault = match report
        .completion
        .unwrap_or_else(|error| panic!("{index} {word:08x}: {error:?}"))
    {
        ReferenceCompletion::Control(_) => "-",
        ReferenceCompletion::ArchitecturalExit(exit) => {
            assert!(report.outcome.state_delta.registers.is_empty());
            assert!(report.outcome.state_delta.memory.is_empty());
            exit.kind.name
        }
        other => panic!("unexpected completion {other:?}"),
    };
    let mut prepared = None;
    let mut access_step = None;
    let mut writeback_step = None;
    for (step, event) in report.outcome.events.iter().enumerate() {
        match event {
            ExecutionEvent::Opaque {
                descriptor,
                outputs,
                ..
            } if descriptor.identity.name == "aarch64.memory.address" => {
                if let [address, updated] = outputs.as_slice() {
                    prepared = Some((address.low_u64(), updated.low_u64()));
                }
            }
            ExecutionEvent::MemoryLoad {
                address, request, ..
            }
            | ExecutionEvent::MemoryStoreProgress {
                address, request, ..
            } => {
                assert_eq!(request.ordering, MemoryOrdering::Unordered);
                assert_eq!(prepared.unwrap().0, address.low_u64());
                access_step = Some(step);
            }
            ExecutionEvent::MemoryStore(store) => {
                assert_eq!(store.request.ordering, MemoryOrdering::Unordered);
                assert_eq!(prepared.unwrap().0, store.address.low_u64());
                access_step = Some(step);
            }
            ExecutionEvent::RegisterWrite(delta) if delta.register.id == base_reg.id => {
                writeback_step = Some(step);
            }
            _ => {}
        }
    }
    if let Some(step) = writeback_step {
        assert!(access_step.unwrap() < step);
    }
    let footprint = report
        .outcome
        .state_delta
        .memory
        .iter()
        .map(|d| d.request.data_width_bits / 8)
        .sum::<u16>();
    let (address, updated) = prepared.unwrap_or((0, 0));
    let first = env.read_register(regmap::gpr(0, 64)).unwrap().low_u64();
    let second = env.read_register(regmap::gpr(3, 64)).unwrap().low_u64();
    let wb = env.read_register(base_reg).unwrap().low_u64();
    writeln!(
        output,
        "{index},{level},{},{},{},{fault},{address:016x},{updated:016x},{wb:016x},{first:016x},{second:016x},{footprint},{},{}",
        u8::from(enable),
        u8::from(inject),
        u8::from(fp),
        access_step.map_or(0, |step| step + 1),
        writeback_step.map_or(0, |step| step + 1)
    )
}

fn prefetch_address(
    decode: &DecodeContext<NoDecodeState>,
    word: u32,
    base: u64,
    enabled: bool,
) -> String {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    if entry.mnemonic == "RPRFM" {
        return "RPRFM".to_owned();
    }
    let mut guest = State::default();
    guest.cpa = Some(CpaPolicy::from_sctlr2(
        CpaLevel::Cpa2,
        u64::from(enabled) << 9,
        false,
        false,
    ));
    let mut env = ConcreteEnvironment::new()
        .with_arm64_services(guest)
        .with_arm64_memory(MemoryPolicy {
            endian: MemoryEndian::Little,
            enforce_sp_alignment: true,
            enforce_zt_alignment: false,
            address_mask: 0x00ff_ffff_ffff_ffff,
            mops: None,
        })
        .unwrap();
    for register in [regmap::REG_SP, regmap::gpr(1, 64)] {
        env.set_register(register, bv(base, 64)).unwrap();
    }
    env.set_register(regmap::gpr(2, 64), bv(2, 64)).unwrap();
    env.set_register(regmap::gpr(2, 32), bv(2, 32)).unwrap();
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: PC,
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    let report = emitter.finish_vm(result);
    assert!(
        matches!(report.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:08x}: {:?}",
        report.completion
    );
    assert!(report.outcome.state_delta.registers.is_empty());
    assert!(report.outcome.state_delta.memory.is_empty());
    let mut address = None;
    for event in report.outcome.events {
        if let ExecutionEvent::Opaque {
            descriptor,
            arguments,
            ..
        } = event
            && descriptor.identity.name == "arm.prefetch"
        {
            assert!(address.is_none());
            assert_eq!(arguments[0].low_u64(), u64::from(word & 31));
            let architectura_core::OpaqueMemoryBehavior::Events(events) = descriptor.memory else {
                panic!("expected a declared prefetch event");
            };
            assert_eq!(
                events[0].may_fault,
                architectura_core::MayFaultPolicy::Never
            );
            address = Some(arguments[1].low_u64());
        }
    }
    address.map_or_else(|| "-".to_owned(), |value| format!("{value:016x}"))
}

fn observe_prefetch(decode: &DecodeContext<NoDecodeState>) -> io::Result<()> {
    let limits = &ResourceLimits::STANDARD;
    let without_ir = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len())
            .map(|index| DecodeFeature(index as u16))
            .filter(|feature| *feature != arm64::ARM64_FEATURE_PCDPHINT),
        limits,
    )
    .unwrap();
    let without_ir =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, without_ir, NoDecodeState, limits)
            .unwrap();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let forms = [0xf98007e0_u32, 0xf8a25820, 0xf89f8020, 0xd8000040];
    for (form, opcode) in forms.into_iter().enumerate() {
        for base in [
            0x20ff_ffff_ffff_fff9,
            0x2000_0000_0000_0003,
            0x2040_0000_0000_0001,
        ] {
            for enabled in [false, true] {
                for (ir, context) in [(0, &without_ir), (1, decode)] {
                    for hint in 0..32 {
                        let address = prefetch_address(context, opcode | hint, base, enabled);
                        writeln!(
                            output,
                            "{form},{base:016x},{},{ir},{hint},{address}",
                            u8::from(enabled)
                        )?;
                    }
                }
            }
        }
    }
    output.flush()
}

fn range_word(operation: u8, rm: u32, rn: u32) -> u32 {
    let op = u32::from(operation);
    0xf8a0_4818 | (rm << 16) | (rn << 5) | ((op & 32) << 10) | ((op & 24) << 9) | (op & 7)
}

fn range_prefetch(
    decode: &DecodeContext<NoDecodeState>,
    env: &mut ConcreteEnvironment,
    word: u32,
) -> ReferenceExecution {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    assert_eq!(entry.mnemonic, "RPRFM");
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: PC,
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    let report = emitter.finish_vm(result);
    assert!(
        matches!(report.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:08x}: {:?}",
        report.completion
    );
    assert!(report.outcome.state_delta.registers.is_empty());
    assert!(report.outcome.state_delta.memory.is_empty());
    report
}

fn observe_range_prefetch(enabled: &DecodeContext<NoDecodeState>) {
    const BASE: u64 = 0xff00_0000_0000_0003;
    let limits = &ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len())
            .map(|i| DecodeFeature(i as u16))
            .filter(|f| *f != arm64::manifest::ARM64_FEATURE_RPRFM),
        limits,
    )
    .unwrap();
    let disabled =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, limits).unwrap();
    let metadata_cases = [
        (
            -2_097_152_i32,
            2_097_151_i32,
            65_536_u32,
            1_u32,
            Some(1 << 29),
        ),
        (42, -3, 2, 15, Some(1 << 15)),
        (0, 0, 1, 0, None),
    ];
    let mut empty_env = ConcreteEnvironment::new();
    let mut env = ConcreteEnvironment::new();
    for base in [regmap::REG_SP, regmap::gpr(1, 64)] {
        env.set_register(base, bv(BASE, 64)).unwrap();
    }
    for operation in 0..64 {
        let rn = if operation & 1 == 0 { 31 } else { 1 };
        let word = range_word(operation, 2, rn);
        assert!(
            range_prefetch(&disabled, &mut empty_env, word)
                .outcome
                .events
                .is_empty()
        );
        for (length, stride, count, reuse_code, reuse) in metadata_cases {
            let signed_22 = |v: i32| (v as u64) & 0x3f_ffff;
            let metadata = (u64::from(reuse_code) << 60)
                | (signed_22(stride) << 38)
                | (u64::from(count - 1) << 22)
                | signed_22(length);
            env.set_register(regmap::gpr(2, 64), bv(metadata, 64))
                .unwrap();
            let report = range_prefetch(enabled, &mut env, word);
            let hints: Vec<_> = report
                .outcome
                .events
                .iter()
                .filter_map(RangePrefetch::from_execution)
                .collect();
            assert_eq!(
                hints,
                [RangePrefetch {
                    address: BASE,
                    length,
                    stride,
                    count,
                    reuse,
                    operation
                }]
            );
        }
        let report = range_prefetch(enabled, &mut env, range_word(operation, 31, rn));
        let hints: Vec<_> = report
            .outcome
            .events
            .iter()
            .filter_map(RangePrefetch::from_execution)
            .collect();
        assert_eq!(
            hints,
            [RangePrefetch {
                address: BASE,
                length: 0,
                stride: 0,
                count: 1,
                reuse: None,
                operation
            }]
        );
    }
    println!("RPRFM: 256 decoded range hints and 64 feature-disabled no-ops passed");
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
    if std::env::args().nth(1).as_deref() == Some("--prefetch") {
        return observe_prefetch(&decode);
    }
    if std::env::args().nth(1).as_deref() == Some("--range-prefetch") {
        observe_range_prefetch(&decode);
        return Ok(());
    }
    #[cfg(feature = "record")]
    if std::env::args().nth(1).as_deref() == Some("--address-routes") {
        return address_routes(&decode);
    }
    let mut output = io::BufWriter::new(io::stdout().lock());
    for level in 0..=2 {
        for enable in [false, true] {
            for index in 0..WORDS.len() {
                let native_fault = !matches!(index, 11..=16 | 20 | 21);
                observe(
                    &decode,
                    &mut output,
                    index,
                    level,
                    enable,
                    native_fault,
                    true,
                )?;
                if matches!(index, 11..=14 | 21) {
                    observe(&decode, &mut output, index, level, enable, true, true)?;
                }
                if matches!(index, 6 | 7) {
                    observe(&decode, &mut output, index, level, enable, true, false)?;
                }
            }
        }
    }
    output.flush()
}

#[cfg(feature = "record")]
fn address_routes(decode: &DecodeContext<NoDecodeState>) -> io::Result<()> {
    use architectura::record::{ActionRecorder, SemanticAction};
    use std::io::BufRead;

    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let word = u32::from_str_radix(line?.trim(), 16).unwrap();
        let insn = Farm64Decoder
            .decode(&word.to_le_bytes(), PC, decode)
            .unwrap()
            .instruction;
        let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
        let mut emitter = ActionRecorder::new();
        arm64::lift_checked(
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
        )
        .unwrap_or_else(|error| panic!("{word:08x}: {error:?}"));
        let count = emitter
            .actions()
            .iter()
            .filter(|action| {
                matches!(action, SemanticAction::IntrinsicMulti { descriptor, dsts, .. }
                if descriptor.identity.name == "aarch64.memory.address" && dsts.len() == 2)
            })
            .count();
        writeln!(output, "{word:08x},{count}")?;
    }
    output.flush()
}
