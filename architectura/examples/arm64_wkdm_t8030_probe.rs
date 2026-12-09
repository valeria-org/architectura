//! Differential fixture for the opted-in QEMU-T8030 WKDM reference profile.

use architectura::arm64::{
    self,
    apple::system::Instruction,
    decode::{sem_index, Farm64Decoder},
    guest::Bindings,
    manifest::ARM64_FEATURE_APPLE_WKDM,
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        apple_system::wkdm_t8030::{Policy, RamSpan},
        ExtensionBinding, GuestEnvironment, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, OpaqueInvocation, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, Decoder, EnabledFeatures, FaultClass, FaultKind,
    FaultTrigger, LiftCtx, NoDecodeState, NoState, ResourceLimits,
};
use std::fmt::Write as _;

const BASE: u64 = 0x10_0000;
const PC: u64 = 0x1000;
const WKDMC: u32 = 0x0020_0800;
const WKDMD: u32 = 0x0020_0c00;
const CUSTOM_FAULT: FaultKind = FaultKind::new(
    "probe.custom_wkdm",
    FaultTrigger::Privileged,
    FaultClass::Fault,
);

fn address(n: usize) -> BitVector {
    BitVector::from_u64(BASE + n as u64, 64).unwrap()
}

fn execute(env: &mut ConcreteEnvironment, raw: u32) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([ARM64_FEATURE_APPLE_WKDM], &limits).unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let decoded = Farm64Decoder
        .decode(&raw.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(decoded.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let control = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: PC,
            next_va: PC + 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &decoded,
        entry,
    );
    emitter.finish_vm(control)
}

fn run(env: &mut ConcreteEnvironment, op: u32, regs: (u32, u32), locations: (usize, usize)) -> u64 {
    let (source, destination) = regs;
    let (source_location, destination_location) = locations;
    let register = regmap::gpr(source, 64);
    env.set_register(register, address(source_location))
        .unwrap();
    env.set_register(regmap::gpr(destination, 64), address(destination_location))
        .unwrap();
    if source == destination {
        assert_eq!(source_location, destination_location);
    }
    let raw = op | destination << 5 | source;
    let execution = execute(env, raw);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{execution:?}",
    );
    let report = execution.outcome.state_delta;
    assert_eq!(report.registers.len(), 1);
    assert_eq!(report.registers[0].register, register);
    assert_eq!(
        report.registers[0].previous.as_ref(),
        Some(&address(source_location))
    );
    assert!(report.memory.len() <= 16 * 1024 / 64);
    env.register(register).unwrap().low_u64()
}

fn custom_callback(
    _state: &mut Vec<u8>,
    _env: &mut dyn GuestEnvironment,
    _invocation: OpaqueInvocation<'_>,
) -> Result<OpaqueResult, EnvironmentError> {
    Ok(OpaqueResult {
        outputs: Vec::new(),
        effects: Some(Default::default()),
        fault: Some(EnvironmentError::architectural_fault(CUSTOM_FAULT)),
    })
}

fn check_decline_and_precedence(policy: Policy, page: usize) {
    for mutate in [false, true] {
        let mut env = ConcreteEnvironment::new().with_arm64_wkdm_t8030(policy);
        let mut source = vec![0; page];
        if mutate {
            // A successful sparse encode would publish an uninitialized gap.
            source[4] = 2;
        }
        let raw = WKDMC | (2 << 5) | 1;
        if !mutate {
            let name = Instruction::decode(raw).unwrap().binding_name().to_owned();
            let bindings = Bindings::configured(128, 128, 0, 0, None).unwrap();
            let mut services = State::default();
            services.extensions.insert(
                (name, 0),
                ExtensionBinding {
                    inputs: vec![32, 64, 64],
                    outputs: vec![],
                    max_mutations: 0,
                    state: vec![],
                    execute: custom_callback,
                },
            );
            env = env
                .with_arm64_bindings(bindings)
                .with_arm64_services(services);
        }
        env.initialize_memory_bytes(AddrSpace::Data, &address(0), &source)
            .unwrap();
        env.initialize_memory_bytes(AddrSpace::Data, &address(page), &vec![0xa5; page])
            .unwrap();
        env.set_register(regmap::gpr(1, 64), address(13)).unwrap();
        env.set_register(regmap::gpr(2, 64), address(page + 147))
            .unwrap();
        let execution = execute(&mut env, raw);
        if mutate {
            assert!(execution.completion.is_err(), "{execution:?}");
        } else {
            assert!(
                matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == CUSTOM_FAULT)
            );
        }
        assert_eq!(execution.outcome.state_delta, Default::default());
        assert_eq!(env.register(regmap::gpr(1, 64)), Some(&address(13)));
        assert_eq!(
            env.memory_byte(AddrSpace::Data, &address(page + 128)),
            Some(0xa5)
        );
    }
}

fn fixture_word(sample: usize, i: usize, page: usize) -> u32 {
    match sample {
        0 => 0,
        1 => 2,
        2 => 0x1234_5678,
        5 | 10 => (i & 1) as u32,
        6 | 12 | 13 => u32::from(((i * 3 + 2) % 7) < 3),
        14 | 15 => u32::from(i < page / 8 - 24),
        16 | 17 => match i % 8 {
            0 | 5 => 0x1234,
            1 | 2 => 0x1201,
            4 => 0x1700,
            _ => 0,
        },
        18 => {
            if i + 1 == page / 4 {
                0
            } else {
                (2 + i % 2) as u32
            }
        }
        19 => ((i + 1) << 10) as u32,
        20 => {
            if i == 0 {
                1 << 10
            } else {
                1
            }
        }
        25 => {
            if i < 13 {
                ((i + 1) << 10) as u32
            } else if i <= (page / 16 + 60) / 6 {
                (2 + i % 2) as u32
            } else {
                0
            }
        }
        27 | 28 => {
            let high = ((i / 8 + 1) << 10) as u32;
            match i % 8 {
                0 => high | 3,
                1 | 2 => high | 4,
                4 => 1,
                5 | 6 => high | 5,
                _ => 0,
            }
        }
        _ => 1,
    }
}

fn put_word(bytes: &mut [u8], index: usize, word: u32) {
    bytes[index * 4..][..4].copy_from_slice(&word.to_le_bytes());
}

fn direct_packet(sample: usize, page: usize, memory: &mut [u8]) -> Option<(usize, usize)> {
    let source = match sample {
        21 | 22 | 24 | 26 => page + 128,
        23 => 2 * page - (page / 16 + 64),
        _ => return None,
    };
    let packet = &mut memory[source..];
    let capacity = packet.len();
    let tags_end = 12 + page / 16;
    match sample {
        21 | 22 => {
            for (index, word) in [0x4321, 0x1122_3344, 0x5678_0034, 0x9abc_def0]
                .into_iter()
                .enumerate()
            {
                put_word(packet, index, word);
            }
        }
        23 => put_word(packet, 0, (capacity / 4) as u32),
        24 => {
            packet[12..tags_end].fill(0);
            let queue = tags_end / 4;
            for field in 0..3 {
                put_word(packet, field, (queue + field) as u32);
            }
            packet[12..15].fill(1);
            put_word(packet, queue, 0x0004_0302);
            put_word(packet, queue + 1, 0xffc0_0201);
        }
        _ => {
            packet[12..tags_end].fill(0);
            for (field, word) in [3, 2, 1].into_iter().enumerate() {
                put_word(packet, field, word);
            }
        }
    }
    let source = source + 13;
    let destination = if sample == 22 { source } else { 23 };
    Some((source, destination))
}

fn check_unsupported_scratch_paths(policy: Policy, page: usize) {
    let tags_end = 12 + page / 16;
    let init_misses = (page - tags_end) / 4;
    for sample in 0..6 {
        if page < 16 * 1024 && matches!(sample, 1 | 4 | 5) {
            continue;
        }
        let mut env = ConcreteEnvironment::new().with_arm64_wkdm_t8030(policy);
        let mut input = vec![0; page];
        let op = if sample <= 1 { WKDMC } else { WKDMD };
        match sample {
            0 => {
                // Initial full-word storage ends exactly at the scratch limit.
                // Any later queue-position pack would overrun it.
                for i in 0..page / 4 {
                    let word = ((i + 1).min(init_misses) << 10) as u32;
                    put_word(&mut input, i, word);
                }
            }
            1 => {
                for i in 0..page / 4 {
                    put_word(&mut input, i, (2 + i % 2) as u32);
                }
            }
            2 => {
                put_word(&mut input, 0, 0x4321);
                input[8..10].copy_from_slice(&(page as u16).to_le_bytes());
            }
            3 => {
                put_word(&mut input, 0, u32::MAX);
            }
            4 => {
                // Eager queue unpack would exceed its temporary buffer.
                for (field, word) in [3, 2052, 2052].into_iter().enumerate() {
                    put_word(&mut input, field, word);
                }
            }
            _ => {
                for (field, word) in [3, 3, 1369].into_iter().enumerate() {
                    put_word(&mut input, field, word);
                }
            }
        }
        env.initialize_memory_bytes(AddrSpace::Data, &address(0), &input)
            .unwrap();
        env.initialize_memory_bytes(AddrSpace::Data, &address(page), &vec![0xa5; page])
            .unwrap();
        env.set_register(regmap::gpr(1, 64), address(13)).unwrap();
        env.set_register(regmap::gpr(2, 64), address(page + 13))
            .unwrap();
        let run = execute(&mut env, op | (2 << 5) | 1);
        assert!(
            run.completion.is_err(),
            "unexpected defined execution for case {sample}"
        );
        assert_eq!(run.outcome.state_delta, Default::default());
        assert_eq!(env.register(regmap::gpr(1, 64)), Some(&address(13)));
        assert_eq!(env.memory_byte(AddrSpace::Data, &address(page)), Some(0xa5));
    }
}

fn main() {
    let page_bits: u8 = std::env::args().nth(1).unwrap().parse().unwrap();
    let page = 1 << page_bits;
    let policy = Policy {
        effective_el: 1,
        target_page_bits: page_bits,
        normal_ram: RamSpan {
            address: BASE,
            bytes: 2 * page,
        },
    };
    check_decline_and_precedence(policy, page);
    check_unsupported_scratch_paths(policy, page);
    for sample in 0..29 {
        let mut env = ConcreteEnvironment::new().with_arm64_wkdm_t8030(policy);
        let mut memory = vec![0xa5; 2 * page];
        for (i, word) in memory[..page].chunks_exact_mut(4).enumerate() {
            word.copy_from_slice(&fixture_word(sample, i, page).to_le_bytes());
        }
        let direct = direct_packet(sample, page, &mut memory);
        env.initialize_memory_bytes(AddrSpace::Data, &address(0), &memory)
            .unwrap();
        let mut source = 13;
        let mut destination = page + 147;
        if sample == 3 {
            source = 147;
            destination = 147;
        }
        if sample == 7 {
            destination = page * 2 - 31;
        }
        if sample == 8 {
            destination = page * 2 - (page / 16 + 64) + 13;
        }
        if sample == 13 {
            destination = page + 339;
        }
        if sample == 14 || sample == 15 {
            destination = page * 2 - page / 8 + 13;
        }
        if sample == 25 {
            destination = page * 2 - (page / 16 + 64) + 13;
        }
        let regs = match sample {
            1 => (31, 2),
            2 => (1, 31),
            3 => (31, 31),
            _ => (1, 2),
        };
        let status = if let Some((source, destination)) = direct {
            let regs = if sample == 22 { (31, 31) } else { (1, 2) };
            run(&mut env, WKDMD, regs, (source, destination))
        } else {
            let status = run(&mut env, WKDMC, regs, (source, destination));
            if (9..=13).contains(&sample) || matches!(sample, 15 | 17 | 18 | 28) {
                source = destination;
                destination = if sample == 11 { source } else { 23 };
                let regs = if sample == 11 { (31, 31) } else { (1, 2) };
                run(&mut env, WKDMD, regs, (source, destination))
            } else {
                status
            }
        };
        let mut row = format!("{sample:02x} {status:016x} ");
        for i in 0..2 * page {
            let byte = env.memory_byte(AddrSpace::Data, &address(i)).unwrap();
            write!(&mut row, "{byte:02x}").unwrap();
        }
        println!("{row}");
    }
}
