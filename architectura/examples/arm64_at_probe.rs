//! Compare decoded cold A64 AT/PAR execution against the QEMU fixture.
use architectura::arm64::{
    self, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
    decode::{Farm64Decoder, sem_index},
    regmap,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, FaultInjectingEnvironment,
    MemoryAccessKind, NthMemoryFault, OpaqueInvocation, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceExecution, StateDelta,
    aarch64_guest::{State, at},
    aarch64_walk::{Stage1Config, Stage1Context, Stage1Granule, Stage1Range, Stage1Walk, stage2},
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, Decoder, EnabledFeatures, FaultClass, FaultKind,
    FaultTrigger, InsnView, LiftCtx, MemoryAccessClass, MemoryEndian, NoDecodeState, NoState,
    ResourceLimits,
};
use std::num::NonZeroUsize;

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn step(env: &mut ConcreteEnvironment, word: u32) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([], &limits).unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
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
    let run = emitter.finish_vm(result);
    assert!(
        matches!(run.completion, Ok(ReferenceCompletion::Control(_))),
        "{run:?}"
    );
    run
}

fn policy(table_base: u64) -> at::Policy {
    let mut attributes = [at::Attributes {
        reported_encoding: 0xff,
        device_or_normal_noncacheable: false,
    }; 8];
    attributes[1] = at::Attributes {
        reported_encoding: 0x44,
        device_or_normal_noncacheable: true,
    };
    at::Policy {
        walk: Stage1Walk::new(
            Stage1Context {
                table_base,
                asid: 0,
            },
            40,
            MemoryEndian::Little,
            true,
        )
        .unwrap(),
        attributes,
        pan2: Some(true),
        ats1a: true,
        nonsecure_par_ns: true,
        success_implementation_bit: false,
        fault_implementation_bits: 0,
    }
}

fn environment(services: State) -> ConcreteEnvironment {
    ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services)
}

fn stage2_services(virtualized: bool, ptw: bool, fwb: bool, xs: bool) -> State {
    let mut services = State::default();
    let table = if virtualized { 0x10000 } else { 0x50000 };
    services.at = Some(policy(table));
    services.at_stage2 = Some(at::NestedPolicy {
        walk: virtualized.then(|| {
            stage2::Walk::new(stage2::Config {
                table_base: 0x30000,
                ipa_bits: 40,
                pa_bits: 40,
                start_level: 1,
                descriptor_endian: MemoryEndian::Little,
                protect_table_walks: ptw,
                force_write_back: fwb,
                data_cache_enabled: true,
            })
            .unwrap()
        }),
        mair: [0xff, 0x44, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
        xs,
        stage1_effective_shareability: false,
    });
    services
}

fn stage2_environment(virtualized: bool, ptw: bool, fwb: bool, xs: bool) -> ConcreteEnvironment {
    let mut env = environment(stage2_services(virtualized, ptw, fwb, xs));
    let table: u64 = if virtualized { 0x10000 } else { 0x50000 };
    for (pa, value) in [
        (0x50000, table + 0x1003),
        (0x51000, table + 0x2003),
        (0x52000, table + 0x3003),
        (0x52008, 0x14003),
        (0x52010, 0x15003),
        (0x53000, 0x20_0743),
        (0x53800, 0x20_0743),
        (0x53808, 0x40_0743),
        (0x53810, 0x60_0743),
        (0x53818, 0),
        (0x53820, 0x80_0743),
        (0x53828, 0x80_0020_0743),
        (0x53830, 0x20_0703),
        (0x53838, 0xa0_0747),
        (0x30000, 0x32003),
        (0x31000, 0x34003),
        (0x32000, 0x33003),
        (0x32008, 0x4100_067d),
        (0x32010, 0),
        (0x32018, 0x4600_02fd),
        (0x32020, 0x4200_04c5),
        (0x32028, 0x4400_07d9),
        (0x33080, 0x507ff),
        (0x33088, 0x517ff),
        (0x33090, 0x527ff),
        (0x33098, 0x537ff),
        (0x330a0, 0),
        (0x330a8, 0x534c3),
        (0x34008, 0x4300_07d5),
    ] {
        env.initialize_memory_bytes(AddrSpace::Data, &bits(pa), &value.to_le_bytes())
            .unwrap();
    }
    env
}

fn check_descriptor_abort(env: &mut ConcreteEnvironment) {
    env.set_register(regmap::gpr(2, 64), bits(0x100128))
        .unwrap();
    let run = step(env, 0xd50c_7882);
    let invocation = run
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                execution,
                descriptor,
                arguments,
                ..
            } => Some(OpaqueInvocation {
                execution: *execution,
                descriptor,
                arguments,
            }),
            _ => None,
        })
        .unwrap();
    let bindings = arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap();
    let abort = FaultKind::new(
        "aarch64.test.synchronous_external_abort",
        FaultTrigger::Page,
        FaultClass::Fault,
    );
    for ordinal in [1, 4, 17] {
        let mut guest = stage2_services(true, true, false, true);
        let mut env = FaultInjectingEnvironment::new(
            env.clone(),
            NthMemoryFault::loads(NonZeroUsize::new(ordinal).unwrap(), abort),
        );
        let report = guest
            .invoke_observed(&mut env, &bindings, invocation)
            .unwrap()
            .unwrap();
        let fault =
            EnvironmentError::architectural_memory_fault(abort, MemoryAccessKind::Load, ordinal);
        assert_eq!(report.result.fault, Some(fault.clone()));
        assert_eq!(report.result.effects, Some(StateDelta::default()));
        let trace = report.memory_trace.unwrap();
        assert_eq!(trace.accesses.len(), ordinal);
        assert!(
            trace.accesses[..ordinal - 1]
                .iter()
                .all(|read| read.outcome.is_ok())
        );
        assert_eq!(trace.accesses.last().unwrap().outcome, Err(fault));
    }
}

fn at_case(
    env: &mut ConcreteEnvironment,
    word: u32,
    va: u64,
    expected: u64,
    reads: usize,
) -> Vec<u64> {
    env.set_register(regmap::gpr(2, 64), bits(va)).unwrap();
    let run = step(env, word);
    let trace = run
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque { memory_trace, .. } => memory_trace.as_ref(),
            _ => None,
        })
        .unwrap();
    assert_eq!(trace.accesses.len(), reads, "{word:08x}, VA {va:x}");
    assert!(trace.accesses.iter().all(|effect| {
        effect.request.class == MemoryAccessClass::PageTable
            && effect.logical_address.low_u64() == va
            && effect.outcome.is_ok()
    }));
    step(env, 0xd538_7401);
    let par = env.register(regmap::gpr(1, 64)).unwrap().low_u64();
    assert_eq!(par, expected, "{word:08x}, VA {va:x}");
    println!("{par:016x}");
    trace
        .accesses
        .iter()
        .map(|read| read.virtual_address.low_u64())
        .collect()
}

fn privileged_environment() -> ConcreteEnvironment {
    const SECURE: AddrSpace = AddrSpace::Vendor(1);
    let mut services = State::default();
    services.at_privileged = at::PrivilegedPolicies {
        nonsecure_el2: Some(policy(0x10000)),
        secure_el3: Some(at::SecurePolicy {
            stage1: policy(0x20000),
            secure_space: SECURE,
        }),
    };
    let mut env = environment(services);
    for (space, pa, descriptor) in [
        (AddrSpace::Data, 0x10000, 0x11003u64),
        (AddrSpace::Data, 0x11000, 0x12003),
        (AddrSpace::Data, 0x12000, 0x13003),
        (AddrSpace::Data, 0x13800, 0x4100_0703),
        (AddrSpace::Data, 0x13808, 0x4110_0783),
        (AddrSpace::Data, 0x13810, 0x4120_0303),
        (SECURE, 0x20000, 0x21003),
        (SECURE, 0x21000, 0x22003),
        (SECURE, 0x22000, 0x23003),
        (SECURE, 0x22008, (1 << 63) | 0x24003),
        (SECURE, 0x22010, (1 << 62) | 0x23003),
        (SECURE, 0x23000, 0x4210_0703),
        (SECURE, 0x23800, 0x4200_0703),
        (SECURE, 0x23808, 0x4210_07a3),
        (SECURE, 0x23810, 0x4220_0303),
        (AddrSpace::Data, 0x24000, 0x4230_0703),
        (SECURE, 0x24000, 0),
    ] {
        env.initialize_memory_bytes(space, &bits(pa), &descriptor.to_le_bytes())
            .unwrap();
    }
    env
}

fn geometry_policy(
    base: u64,
    granule: Stage1Granule,
    range: Stage1Range,
    input_bits: u8,
    output_bits: u8,
) -> at::Policy {
    let mut policy = policy(0);
    policy.walk = Stage1Walk::configured(Stage1Config {
        context: Stage1Context {
            table_base: base,
            asid: 0,
        },
        granule,
        range,
        input_bits,
        output_bits,
        large_physical_64k: granule == Stage1Granule::KiB64,
        ignore_top_byte: granule == Stage1Granule::KiB4,
        descriptor_endian: MemoryEndian::Little,
        hierarchical_permissions: true,
    })
    .unwrap();
    policy
}

fn geometry_environment(
    lower: at::Policy,
    upper: Option<at::Policy>,
    tables: &[(u64, u64)],
) -> ConcreteEnvironment {
    let mut services = State::default();
    services.at = Some(lower);
    services.at_upper = upper;
    let mut env = environment(services);
    for (pa, descriptor) in tables {
        env.initialize_memory_bytes(AddrSpace::Data, &bits(*pa), &descriptor.to_le_bytes())
            .unwrap();
    }
    env
}

fn probe_geometry() {
    use Stage1Granule::{KiB4, KiB16, KiB64};
    use Stage1Range::{Lower, Upper};
    const S1E1R: u32 = 0xd508_7802;
    const S1E1RP: u32 = 0xd508_7902;
    let mut env = geometry_environment(
        geometry_policy(0x10400, KiB4, Lower, 37, 40),
        Some(geometry_policy(0x20040, KiB4, Upper, 42, 40)),
        &[
            (0x107f0, 0x11003),
            (0x11810, 0x12003),
            (0x12008, 0x4100_0703),
            (0x20048, 0x21003),
            (0x21008, 0x22003),
            (0x22000, 0x23003),
            (0x23018, 0x4120_0747),
        ],
    );
    assert_eq!(
        at_case(
            &mut env,
            S1E1R,
            0xab00_001f_a040_1128,
            0xff00_0000_4100_0b80,
            3
        ),
        [0x107f0, 0x11810, 0x12008],
    );
    at_case(&mut env, S1E1R, 0xab00_0020_0000_0128, 0x0809, 0);
    assert_eq!(
        at_case(
            &mut env,
            S1E1R,
            0x42ff_fc80_4000_3128,
            0x4400_0000_4120_0b00,
            4
        ),
        [0x20048, 0x21008, 0x22000, 0x23018],
    );
    at_case(&mut env, S1E1RP, 0x42ff_fc80_4000_3128, 0x081f, 4);
    at_case(&mut env, S1E1R, 0x42ff_f880_4000_3128, 0x0809, 0);

    let mut env = geometry_environment(
        geometry_policy(0x30010, KiB16, Lower, 48, 40),
        None,
        &[
            (0x30018, 0x34003),
            (0x34000, 0x38003),
            (0x34008, 0x4400_0701),
            (0x38000, 0x3c003),
            (0x38008, 0x4400_0701),
            (0x3c008, 0x4140_0703),
        ],
    );
    assert_eq!(
        at_case(
            &mut env,
            S1E1R,
            0x0000_8000_0000_4128,
            0xff00_0000_4140_0b80,
            4
        ),
        [0x30018, 0x34000, 0x38000, 0x3c008],
    );
    at_case(
        &mut env,
        S1E1R,
        0x0000_8000_0200_2128,
        0xff00_0000_4400_2b80,
        3,
    );
    at_case(&mut env, S1E1R, 0x0000_8010_0000_0128, 0x080b, 2);

    let tables = [
        (0x43ff8, 0x7701),
        (0x42000, 0x50003),
        (0x50100, 0x60003),
        (0x60010, 0x4100_a703),
    ];
    let mut env = geometry_environment(
        geometry_policy(0x42000, KiB64, Lower, 52, 52),
        None,
        &tables,
    );
    assert_eq!(
        at_case(
            &mut env,
            S1E1R,
            0x000f_fc00_0023_4128,
            0xff07_0000_0023_4b80,
            1
        ),
        [0x43ff8],
    );
    at_case(
        &mut env,
        S1E1R,
        0x0000_0004_0002_3128,
        0xff0a_0000_4100_3b80,
        3,
    );
    let mut limited = geometry_environment(
        geometry_policy(0x42000, KiB64, Lower, 52, 48),
        None,
        &tables,
    );
    at_case(&mut limited, S1E1R, 0x000f_fc00_0023_4128, 0x0803, 1);
}

fn probe_privileged() {
    const S1E2R: u32 = 0xd50c_7802;
    const S1E2W: u32 = 0xd50c_7822;
    const S1E2A: u32 = 0xd50c_7942;
    const S1E3R: u32 = 0xd50e_7802;
    const S1E3W: u32 = 0xd50e_7822;
    const S1E3A: u32 = 0xd50e_7942;
    const S: AddrSpace = AddrSpace::Vendor(1);
    const NS: AddrSpace = AddrSpace::Data;
    let mut env = privileged_environment();
    for (word, va, expected, spaces) in [
        (S1E2R, 0x100128, 0xff00_0000_4100_0b80, &[NS; 4][..]),
        (S1E2W, 0x100128, 0xff00_0000_4100_0b80, &[NS; 4]),
        (S1E2W, 0x101128, 0x081f, &[NS; 4]),
        (S1E2A, 0x101128, 0xff00_0000_4110_0b80, &[NS; 4]),
        (S1E2A, 0x102128, 0x0817, &[NS; 4]),
        (S1E2R, 0xffff_8000_0000_0128, 0x0809, &[]),
        (S1E3R, 0x100128, 0xff00_0000_4200_0980, &[S; 4]),
        (S1E3W, 0x100128, 0xff00_0000_4200_0980, &[S; 4]),
        (S1E3W, 0x101128, 0x081f, &[S; 4]),
        (S1E3A, 0x101128, 0xff00_0000_4210_0b80, &[S; 4]),
        (S1E3A, 0x102128, 0x0817, &[S; 4]),
        (S1E3R, 0x200128, 0xff00_0000_4230_0b80, &[S, S, S, NS]),
        (S1E3W, 0x400128, 0x081f, &[S; 4]),
    ] {
        env.set_register(regmap::gpr(2, 64), bits(va)).unwrap();
        let run = step(&mut env, word);
        let trace = run
            .outcome
            .events
            .iter()
            .find_map(|event| match event {
                ExecutionEvent::Opaque { memory_trace, .. } => memory_trace.as_ref(),
                _ => None,
            })
            .unwrap();
        assert_eq!(trace.accesses.len(), spaces.len());
        for (read, space) in trace.accesses.iter().zip(spaces) {
            assert_eq!(read.request.address_space, *space);
            assert_eq!(read.request.class, MemoryAccessClass::PageTable);
            assert_eq!(read.logical_address.low_u64(), va);
            assert!(read.outcome.is_ok());
        }
        step(&mut env, 0xd538_7401);
        let par = env.register(regmap::gpr(1, 64)).unwrap().low_u64();
        assert_eq!(par, expected, "{word:08x}, VA {va:x}");
        println!("{par:016x}");
    }
}

fn probe_stage2(xs: bool) {
    const S1E1R: u32 = 0xd508_7802;
    const S12E1R: u32 = 0xd50c_7882;
    const S12E1W: u32 = 0xd50c_78a2;
    const S12E0R: u32 = 0xd50c_78c2;
    const S12E0W: u32 = 0xd50c_78e2;
    let mut env = stage2_environment(true, true, false, xs);
    println!("{:016x}", u64::from(xs));
    at_case(&mut env, S1E1R, 0x100128, 0xff00_0000_0020_0b80, 16);
    assert_eq!(
        at_case(&mut env, S12E1R, 0x100128, 0xff00_0000_4100_0b00, 18),
        [
            0x30000, 0x32000, 0x33080, 0x50000, 0x30000, 0x32000, 0x33088, 0x51000, 0x30000,
            0x32000, 0x33090, 0x52000, 0x30000, 0x32000, 0x33098, 0x53800, 0x30000, 0x32008,
        ]
    );
    for (word, va, par, reads) in [
        (S12E0R, 0x100128, 0xff00_0000_4100_0b00, 18),
        (S12E0W, 0x100128, 0x0a1d, 18),
        (
            S12E1W,
            0x104128,
            0x0400_0000_4200_0b00 | (u64::from(xs) << 56),
            18,
        ),
        (S12E1R, 0x101128, 0x0a0d, 18),
        (S12E1R, 0x102128, 0x0a15, 18),
        (S12E1R, 0x103128, 0x080f, 16),
        (S12E0R, 0x106128, 0x081f, 16),
        (S12E1R, 0x200128, 0x0b0f, 15),
        (S1E1R, 0x200128, 0x0b0f, 15),
        (S12E1R, 0x400128, 0x0b1f, 15),
        (S12E1R, 0x107128, 0x4400_0000_4400_0b00, 18),
    ] {
        at_case(&mut env, word, va, par, reads);
    }
    let concat = at_case(
        &mut env,
        S12E1R,
        0x105128,
        if xs {
            0x4000_0000_4300_0b00
        } else {
            0x4400_0000_4300_0b00
        },
        18,
    );
    assert_eq!(concat[16..], [0x31000, 0x34008]);
    at_case(
        &mut stage2_environment(true, false, false, xs),
        S12E1R,
        0x400128,
        0xff00_0000_4100_0b00,
        18,
    );
    at_case(
        &mut stage2_environment(true, false, true, xs),
        S12E1R,
        0x107128,
        0xff00_0000_4400_0b80,
        18,
    );
    at_case(
        &mut stage2_environment(false, false, false, xs),
        S12E1R,
        0x100128,
        0xff00_0000_0020_0b80,
        4,
    );
    check_descriptor_abort(&mut env);
}

fn probe_stage2_geometry() {
    const S12E1R: u32 = 0xd50c_7882;
    const S12E1W: u32 = 0xd50c_78a2;
    const ROOT: u64 = 0x4040_0000;
    const NEXT: u64 = 0x4041_0000;
    const LEAF: u64 = 0x4042_0000;
    const S1: u64 = 0x4043_0000;
    let mut guest = State::default();
    let mut stage1 = policy(0x10000);
    let mut stage1_config = stage1.walk.config();
    stage1_config.input_bits = 32;
    stage1_config.output_bits = 48;
    stage1.walk = Stage1Walk::configured(stage1_config).unwrap();
    guest.at = Some(stage1);
    let config = stage2::Config {
        table_base: ROOT,
        ipa_bits: 37,
        pa_bits: 48,
        start_level: 2,
        descriptor_endian: MemoryEndian::Little,
        protect_table_walks: false,
        force_write_back: false,
        data_cache_enabled: true,
    };
    let nested = |walk| at::NestedPolicy {
        walk: Some(walk),
        mair: [0xff; 8],
        xs: true,
        stage1_effective_shareability: false,
    };
    guest.at_stage2 = Some(nested(
        stage2::Walk::with_granule(config, stage2::Granule::KiB16, false).unwrap(),
    ));
    let mut env = environment(guest.clone());
    let install = |env: &mut ConcreteEnvironment, entries: &[(u64, u64)]| {
        for &(pa, descriptor) in entries {
            env.initialize_memory_bytes(AddrSpace::Data, &bits(pa), &descriptor.to_le_bytes())
                .unwrap();
        }
    };
    let stage1_entries = [
        (S1, 0x741),
        (S1 + 8, (1 << 36) | 0x741),
        (S1 + 16, (1 << 42) | 0x741),
    ];
    install(&mut env, &stage1_entries);
    install(
        &mut env,
        &[
            (ROOT, LEAF | 3),
            (ROOT + 8, 0x4400_07fd),
            (ROOT + 16, 0),
            (ROOT + 0x4000, 0x4600_07fd),
            (LEAF + 32, S1 | 0x7ff),
            (LEAF + 40, 0x4144_077f),
        ],
    );
    assert_eq!(
        at_case(&mut env, S12E1R, 0x17128, 0xff00_0000_4144_3b80, 5),
        [ROOT, LEAF + 32, S1, ROOT, LEAF + 40]
    );
    at_case(&mut env, S12E1W, 0x17128, 0xa1f, 5);
    at_case(&mut env, S12E1R, 0x0234_5128, 0xff00_0000_4434_5b80, 4);
    at_case(&mut env, S12E1R, 0x0400_0128, 0xa0d, 4);
    assert_eq!(
        at_case(&mut env, S12E1R, 0x4000_0128, 0xff00_0000_4600_0b80, 4),
        [ROOT, LEAF + 32, S1 + 8, ROOT + 0x4000]
    );

    let mut config = stage2::Config {
        ipa_bits: 52,
        pa_bits: 52,
        start_level: 1,
        ..config
    };
    let stage2_entries = [
        (ROOT, NEXT | 3),
        (ROOT + 8, 0x1000_0000_c7fd),
        (NEXT, LEAF | 3),
        (NEXT + 8, 0x6000_a7fd),
        (LEAF + 8, S1 | 0x7ff),
        (LEAF + 16, 0x4180_b7ff),
        (LEAF + 24, 0),
    ];
    for (pa_bits, ipa_bits) in [(52, 52), (48, 48)] {
        config.pa_bits = pa_bits;
        config.ipa_bits = ipa_bits;
        guest.at_stage2 = Some(nested(
            stage2::Walk::with_granule(config, stage2::Granule::KiB64, true).unwrap(),
        ));
        let mut env = environment(guest.clone());
        install(&mut env, &stage1_entries);
        install(&mut env, &stage2_entries);
        if pa_bits == 52 {
            assert_eq!(
                at_case(&mut env, S12E1R, 0x2d128, 0xff0b_0000_4180_db80, 7),
                [ROOT, NEXT, LEAF + 8, S1, ROOT, NEXT, LEAF + 16]
            );
            at_case(&mut env, S12E1R, 0x2034_0128, 0xff0a_0000_6034_0b80, 6);
            at_case(&mut env, S12E1R, 0x8000_0128, 0xff0c_1000_0000_0b80, 5);
            at_case(&mut env, S12E1R, 0x3d128, 0xa0f, 7);
        } else {
            at_case(&mut env, S12E1R, 0x2d128, 0xa07, 7);
        }
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("--stage2") => return probe_stage2(true),
        Some("--stage2-without-xs") => return probe_stage2(false),
        Some("--stage2-geometry") => return probe_stage2_geometry(),
        Some("--privileged") => return probe_privileged(),
        Some("--geometry") => return probe_geometry(),
        _ => {}
    }
    let mut services = State::default();
    services.at = Some(policy(0x10000));
    let mut env = environment(services);
    for nibble in 0..16 {
        let expected = nibble << 28;
        env.set_register(regmap::gpr(0, 64), bits(expected | !0xf000_0000))
            .unwrap();
        let write = step(&mut env, 0xd51b_4200);
        assert_eq!(write.outcome.state_delta.registers.len(), 4);
        for (index, cid) in [regmap::N, regmap::Z, regmap::C, regmap::V]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                env.register(regmap::flag(cid)).unwrap().low_u64(),
                (nibble >> (3 - index)) & 1
            );
        }
        step(&mut env, 0xd53b_4201);
        assert_eq!(
            env.register(regmap::gpr(1, 64)).unwrap().low_u64(),
            expected
        );
    }
    step(&mut env, 0xd51b_421f);
    step(&mut env, 0xd53b_4201);
    assert_eq!(env.register(regmap::gpr(1, 64)).unwrap().low_u64(), 0);
    for (address, value) in [
        (0x10000, 0x11003u64),
        (0x11000, 0x12003),
        (0x12000, 0x13003),
        (0x13800, 0x40a0_0703),
        (0x13808, 0x40a0_0303),
        (0x13810, 0),
        (0x13828, 0x40a0_07c3),
    ] {
        env.initialize_memory_bytes(AddrSpace::Data, &bits(address), &value.to_le_bytes())
            .unwrap();
    }

    env.set_register(regmap::gpr(0, 64), bits(0x0123_5678_89ab_cdef))
        .unwrap();
    step(&mut env, 0xd518_7400);
    step(&mut env, 0xd538_7401);
    assert_eq!(
        env.register(regmap::gpr(1, 64)).unwrap().low_u64(),
        0x0123_5678_89ab_cdef
    );

    for (word, va, expected) in [
        (0xd508_7802, 0x100128, 0xff00_0000_40a0_0b80),
        (0xd508_7802, 0x101128, 0x0817),
        (0xd508_7802, 0x102128, 0x080f),
        (0xd508_7842, 0x100128, 0x081f),
        (0xd508_7842, 0x105128, 0xff00_0000_40a0_0b80),
        (0xd508_7862, 0x105128, 0x081f),
        (0xd508_7822, 0x105128, 0x081f),
        (0xd508_7902, 0x105128, 0x081f),
        (0xd508_7922, 0x100128, 0xff00_0000_40a0_0b80),
        (0xd508_7942, 0x105128, 0xff00_0000_40a0_0b80),
        (0xd508_7942, 0x101128, 0x0817),
    ] {
        env.set_register(regmap::gpr(2, 64), bits(va)).unwrap();
        let run = step(&mut env, word);
        let trace = run
            .outcome
            .events
            .iter()
            .find_map(|event| match event {
                ExecutionEvent::Opaque { memory_trace, .. } => memory_trace.as_ref(),
                _ => None,
            })
            .expect("AT reports its descriptor fetches");
        assert_eq!(trace.accesses.len(), 4);
        assert_eq!(
            trace
                .accesses
                .iter()
                .map(|read| read.virtual_address.low_u64())
                .collect::<Vec<_>>(),
            [0x10000, 0x11000, 0x12000, 0x13000 + (va >> 12) * 8],
        );
        assert!(trace.accesses.iter().all(|read| {
            read.request.class == MemoryAccessClass::PageTable
                && read.logical_address.low_u64() == va
                && read.outcome.is_ok()
        }));
        step(&mut env, 0xd538_7401);
        let par = env.register(regmap::gpr(1, 64)).unwrap().low_u64();
        assert_eq!(par, expected);
        println!("{par:016x}");
    }
}
