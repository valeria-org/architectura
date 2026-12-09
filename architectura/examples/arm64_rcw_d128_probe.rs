//! Decode paired RCW through cold, real 128-bit stage-1 descriptors.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    guest::Bindings,
    regmap,
    unprivileged::ExceptionLevel::{El0, El1},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{at::rcw, rcw_masks, AtomicPolicy, MemoryPolicy, State},
    aarch64_walk::{
        d128, Stage1AccessLevel, Stage1Context, Stage1Granule, Stage1Range, TranslationFault,
    },
    BitVector, ConcreteEnvironment, ExecutionEvent, MemoryAccessKind, OpaqueMemoryAccess,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
};
use architectura_core::{
    AddrSpace, AtomicDomain, Atomicity, BinaryMode, DecodeContext, Decoder, EnabledFeatures,
    InsnView, LiftCtx, MemoryAccessClass, MemoryEndian, MemoryOrdering, NoDecodeState, NoState,
    ResourceLimits,
};

const RCWCASPAL: u32 = 0x19e0_0d42;
const VA: u64 = 0x8910_3140;
const ROOT: u64 = 0x10000;
const TOP: u64 = ROOT + 0x80;
const MIDDLE: u64 = 0x20000 + 0x910;
const LEAF: u64 = 0x30000 + 0x30;
const DATA: u64 = 0x00a0_0000_001a_0000;
const OLD: u128 = 0x0000_0000_0000_0a90_0112_2334_4456_4b00;
const NEW: u128 = 0x0000_0000_0000_1900_6667_7889_99ab_bc00;
const AF: u128 = 1 << 10;
const ATTR: u128 = (3 << 8) | (1 << 2);
const NORMAL: u128 = DATA as u128 | AF | ATTR | 1;
const DEFAULT: d128::Config = d128::Config {
    context: Stage1Context {
        table_base: ROOT,
        asid: 0,
    },
    range: Stage1Range::Lower,
    input_bits: 36,
    output_bits: 56,
    initial_skip: 0,
    ignore_top_byte: false,
    descriptor_endian: MemoryEndian::Little,
    descriptor_domain: AtomicDomain::OuterShareable,
    n_t_faults: false,
};
const KERNEL: Stage1AccessLevel = Stage1AccessLevel::El1 { pan: false };
const PERMISSIONS: d128::Permissions = d128::Permissions {
    // Index 0 RWX, 1 read, 2 RW, 3 execute, 4 RWX, 6 RW.
    pir: 0x0c0e_2c8e,
    // Index 2 read, 4 RW, 6 execute.
    pire0: 0x20c_0800,
    gcs: false,
};

const fn pi(index: u8) -> u128 {
    (index as u128) << 115
}

fn bits(value: u64, width: u16) -> BitVector {
    BitVector::from_u64(value, width).unwrap()
}

fn install(env: &mut ConcreteEnvironment, pa: u64, bytes: &[u8]) {
    env.initialize_memory_bytes(AddrSpace::Data, &bits(pa, 64), bytes)
        .unwrap();
}

fn environment(
    walk: d128::Walk,
    access: Stage1AccessLevel,
    va: u64,
    descriptors: &[(u64, u128)],
    compare: u128,
    writeback: bool,
) -> ConcreteEnvironment {
    let mut state = State::default();
    state.rcw_masks = Some(rcw_masks::Policy {
        current_el: match access {
            Stage1AccessLevel::El0 => El0,
            Stage1AccessLevel::El1 { .. } => El1,
        },
        the: true,
        d128: true,
        d128_enabled: true,
        ..rcw_masks::Policy::default()
    });
    state.rcw_translation_d128 = Some(rcw::D128Policy {
        lower: walk,
        upper: None,
        access,
        permissions: PERMISSIONS,
        mair: [0, 0xff, 0, 0, 0, 0, 0, 0],
        xs: false,
    });
    state.atomic = Some(AtomicPolicy {
        single_agent: true,
        the: false,
        d128: false,
        lsfe: false,
        protection_enabled: false,
        write_failed_cas: writeback,
        rcwmask: [0; 2],
        rcwsmask: [0; 2],
    });
    state.memory = Some(MemoryPolicy {
        endian: MemoryEndian::Little,
        enforce_sp_alignment: true,
        enforce_zt_alignment: false,
        address_mask: u64::MAX,
        mops: None,
    });
    let mut env = ConcreteEnvironment::new()
        .with_sequential_atomic_accesses()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(state);
    for (rt, value) in [
        (0, compare as u64),
        (1, (compare >> 64) as u64),
        (2, NEW as u64),
        (3, (NEW >> 64) as u64),
        (10, va),
    ] {
        env.set_register(regmap::gpr(rt, 64), bits(value, 64))
            .unwrap();
    }
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        env.set_register(regmap::flag(cid), bits(0, 1)).unwrap();
    }
    for register in [regmap::REG_RCWMASK_EL1, regmap::REG_RCWSMASK_EL1] {
        env.set_register(register, BitVector::from_limbs(128, &[0; 2]).unwrap())
            .unwrap();
    }
    for &(pa, descriptor) in descriptors {
        let bytes = if walk.config().descriptor_endian == MemoryEndian::Big {
            descriptor.to_be_bytes()
        } else {
            descriptor.to_le_bytes()
        };
        install(&mut env, pa, &bytes);
    }
    env
}

fn run(env: &mut ConcreteEnvironment, word: u32) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::empty(),
        NoDecodeState,
        &limits,
    )
    .unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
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
    emitter.finish_vm(result)
}

fn trace<'a>(run: &'a ReferenceExecution, name: &str) -> &'a [OpaqueMemoryAccess] {
    run.outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                descriptor,
                memory_trace: Some(trace),
                ..
            } if descriptor.identity.name == name => Some(trace.accesses.as_slice()),
            _ => None,
        })
        .unwrap_or_default()
}

fn value(bits: &BitVector) -> u128 {
    let [low, high] = bits.limbs() else {
        panic!("expected 128-bit transfer")
    };
    u128::from(*low) | (u128::from(*high) << 64)
}

fn table_trace(
    trace: &[OpaqueMemoryAccess],
    config: d128::Config,
    va: u64,
    descriptors: &[(u64, u128)],
) {
    assert_eq!(trace.len(), descriptors.len());
    for (access, &(pa, descriptor)) in trace.iter().zip(descriptors) {
        assert_eq!(access.kind, MemoryAccessKind::Load);
        assert_eq!(access.request.class, MemoryAccessClass::PageTable);
        assert_eq!(access.request.data_width_bits, 128);
        assert_eq!(access.request.endian, config.descriptor_endian);
        let Atomicity::Atomic(atomic) = access.request.atomicity else {
            panic!("expected one atomic descriptor read")
        };
        assert_eq!(atomic.domain, config.descriptor_domain);
        assert_eq!(access.logical_address.low_u64(), va);
        assert_eq!(access.virtual_address.low_u64(), pa);
        assert_eq!(value(access.outcome.as_ref().unwrap()), descriptor);
    }
}

fn success(
    config: d128::Config,
    va: u64,
    descriptors: &[(u64, u128)],
    pa: u64,
    compare: u128,
    writeback: bool,
) {
    check_success(
        d128::Walk::configured(config).unwrap(),
        va,
        descriptors,
        pa,
        compare,
        writeback,
    );
}

fn check_success(
    walk: d128::Walk,
    va: u64,
    descriptors: &[(u64, u128)],
    pa: u64,
    compare: u128,
    writeback: bool,
) {
    let mut env = environment(walk, KERNEL, va, descriptors, compare, writeback);
    install(&mut env, pa, &OLD.to_le_bytes());
    let run = run(&mut env, RCWCASPAL);
    assert!(
        matches!(run.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        run.completion
    );
    let (data, tables) = trace(&run, "aarch64.rcw.prepare").split_last().unwrap();
    table_trace(tables, walk.config(), va, descriptors);
    assert_eq!(data.kind, MemoryAccessKind::Load);
    assert_eq!(data.request.class, MemoryAccessClass::NormalData);
    assert_eq!(data.request.ordering, MemoryOrdering::Acquire);
    assert_eq!(data.request.data_width_bits, 128);
    assert_eq!(data.logical_address.low_u64(), va);
    assert_eq!(data.virtual_address.low_u64(), pa);
    assert_eq!(value(data.outcome.as_ref().unwrap()), OLD);
    let expected = if compare == OLD { NEW } else { OLD };
    let stores = trace(&run, "aarch64.rcw.finish");
    assert_eq!(stores.len(), usize::from(compare == OLD || writeback));
    if let [store] = stores {
        assert_eq!(store.kind, MemoryAccessKind::Store);
        assert_eq!(store.request.ordering, MemoryOrdering::Release);
        assert_eq!(store.request.atomicity, data.request.atomicity);
        assert_eq!(store.logical_address.low_u64(), va);
        assert_eq!(store.virtual_address.low_u64(), pa);
        assert_eq!(value(store.outcome.as_ref().unwrap()), expected);
    }
    let published = std::array::from_fn(|byte| {
        env.memory_byte(AddrSpace::Data, &bits(pa + byte as u64, 64))
            .unwrap()
    });
    assert_eq!(u128::from_le_bytes(published), expected);
    assert!(env.memory_byte(AddrSpace::Data, &bits(va, 64)).is_none());
    assert_eq!(
        env.register(regmap::gpr(0, 64)).unwrap().low_u64(),
        OLD as u64
    );
    assert_eq!(
        env.register(regmap::gpr(1, 64)).unwrap().low_u64(),
        (OLD >> 64) as u64
    );
}

fn fault(
    config: d128::Config,
    access: Stage1AccessLevel,
    descriptors: &[(u64, u128)],
    status: TranslationFault,
    iss: u32,
) {
    check_fault(
        d128::Walk::configured(config).unwrap(),
        access,
        VA,
        descriptors,
        status,
        (iss, 0),
    );
}

fn check_fault(
    walk: d128::Walk,
    access: Stage1AccessLevel,
    va: u64,
    descriptors: &[(u64, u128)],
    status: TranslationFault,
    syndrome: (u32, u32),
) {
    let (iss, iss2) = syndrome;
    let mut env = environment(walk, access, va, descriptors, !OLD, true);
    let run = run(&mut env, RCWCASPAL);
    assert!(
        matches!(&run.completion, Ok(ReferenceCompletion::ArchitecturalExit(e))
        if e.kind.name == "aarch64.rcw.translation"),
        "{:?}",
        run.completion
    );
    let (observed, observed_iss2) = run
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                fault: Some(error), ..
            } => rcw::Abort::from_error_with_iss2(error),
            _ => None,
        })
        .expect("typed D128 stage-1 abort");
    assert_eq!(
        observed,
        rcw::Abort {
            virtual_address: va,
            ipa: None,
            status,
            write: iss & 0x40 != 0,
            stage1_walk: false,
        }
    );
    assert_eq!(observed.iss(), iss);
    assert_eq!(observed_iss2, iss2);
    table_trace(
        trace(&run, "aarch64.rcw.prepare"),
        walk.config(),
        va,
        descriptors,
    );
    assert!(run.outcome.state_delta.registers.is_empty());
    assert!(run.outcome.state_delta.memory.is_empty());
}

struct Geometry {
    granule: Stage1Granule,
    input_bits: u8,
    va: u64,
    ordinary: [(u64, u128); 3],
    pa: u64,
    block_pa: u64,
    skip_one: [(u64, u128); 2],
    wide_input_bits: u8,
    wide_va: u64,
    skip_two: [(u64, u128); 2],
    initial_skip_base: u64,
    initial_skip_entry: u64,
}

fn larger_granule_cases() {
    use Stage1Granule::{KiB16, KiB64};

    for geometry in [
        Geometry {
            granule: KiB16,
            input_bits: 40,
            va: 0x5_6aab_c140,
            ordinary: [
                (0x1_0010, 0x20_0001),
                (0x20_16a0, 0x30_4001),
                (0x30_6af0, NORMAL),
            ],
            pa: 0x00a0_0000_001a_0140,
            block_pa: 0x00a0_0001_6aab_c140,
            skip_one: [(0x1_0010, (1 << 109) | 0x0123_4001), (0x015a_aaf0, NORMAL)],
            wide_input_bits: 48,
            wide_va: 0x1005_6aab_c140,
            skip_two: [
                (0x1_0010, (2 << 109) | 0x0100_0000_4001),
                (0x0100_015a_aaf0, NORMAL),
            ],
            initial_skip_base: 0x0100_0000_0000,
            initial_skip_entry: 0x0104_015a_aaf0,
        },
        Geometry {
            granule: KiB64,
            input_bits: 48,
            va: 0x1234_5678_9ab0,
            ordinary: [
                (0x1_0120, 0x40_0001),
                (0x40_3450, 0x51_0001),
                (0x51_6780, NORMAL),
            ],
            pa: 0x00a0_0000_001a_9ab0,
            block_pa: 0x00a0_0034_5678_9ab0,
            skip_one: [(0x1_0120, (1 << 109) | 0x1567_0001), (0x1345_6780, NORMAL)],
            wide_input_bits: 55,
            wide_va: 0x0010_1234_5678_9ab0,
            skip_two: [
                (0x1_0010, (2 << 109) | 0x1000_0001_0001),
                (0x1001_2345_6780, NORMAL),
            ],
            initial_skip_base: 0x1000_0000_0000,
            initial_skip_entry: 0x1101_2345_6780,
        },
    ] {
        let walk = d128::Walk::with_granule(
            d128::Config {
                input_bits: geometry.input_bits,
                ..DEFAULT
            },
            geometry.granule,
        )
        .unwrap();
        check_success(
            walk,
            geometry.va,
            &geometry.ordinary,
            geometry.pa,
            OLD,
            false,
        );
        check_success(
            walk,
            geometry.va,
            &geometry.skip_one,
            geometry.pa,
            OLD,
            false,
        );
        let block = NORMAL | (2 << 109);
        check_success(
            walk,
            geometry.va,
            &[(geometry.ordinary[0].0, block)],
            geometry.block_pa,
            OLD,
            false,
        );

        let wide = d128::Config {
            input_bits: geometry.wide_input_bits,
            ..DEFAULT
        };
        let wide_walk = d128::Walk::with_granule(wide, geometry.granule).unwrap();
        check_success(
            wide_walk,
            geometry.wide_va,
            &geometry.skip_two,
            geometry.pa,
            OLD,
            false,
        );
        check_fault(
            wide_walk,
            KERNEL,
            geometry.wide_va,
            &[(geometry.skip_two[0].0, NORMAL | (3 << 109))],
            TranslationFault::Translation { level: 0 },
            (0x04, 0),
        );

        let initial_skip = d128::Walk::with_granule(
            d128::Config {
                context: Stage1Context {
                    table_base: geometry.initial_skip_base,
                    asid: 0,
                },
                initial_skip: 3,
                ..wide
            },
            geometry.granule,
        )
        .unwrap();
        check_success(
            initial_skip,
            geometry.wide_va,
            &[(geometry.initial_skip_entry, NORMAL)],
            geometry.pa,
            OLD,
            false,
        );
    }

    let narrow = d128::Config {
        input_bits: 16,
        ..DEFAULT
    };
    assert!(d128::Walk::with_granule(narrow, KiB16).is_ok());
    assert_eq!(
        d128::Walk::with_granule(narrow, KiB64),
        Err(d128::ConfigError::InputGeometry)
    );
    assert!(d128::Walk::with_granule(
        d128::Config {
            input_bits: 17,
            ..DEFAULT
        },
        KiB64
    )
    .is_ok());
}

fn main() {
    // Mandatory PIE disables the hierarchical AP bits even when both are set.
    let ordinary = [
        (TOP, 0x20_001 | (3 << 61)),
        (MIDDLE, 0x30_001),
        (LEAF, NORMAL),
    ];
    let pa = DATA + (VA & 0xfff);
    success(DEFAULT, VA, &ordinary, pa, OLD, false);
    success(DEFAULT, VA, &ordinary, pa, !OLD, false);
    success(DEFAULT, VA, &ordinary, pa, !OLD, true);
    let big = d128::Config {
        descriptor_endian: MemoryEndian::Big,
        ..DEFAULT
    };
    success(big, VA, &ordinary, pa, OLD, false);
    let skip = [(TOP, (1 << 109) | 0x20_f001), (0x29_1030, NORMAL)];
    success(DEFAULT, VA, &skip, pa, OLD, false);
    let block = (NORMAL & !((1 << 28) - (1 << 12))) | (2 << 109);
    let block_pa = (DATA & !((1 << 28) - 1)) + (VA & ((1 << 28) - 1));
    success(DEFAULT, VA, &[(TOP, block)], block_pa, OLD, false);
    let root_skip = d128::Config {
        context: Stage1Context {
            table_base: 0x3000_0000,
            asid: 0,
        },
        initial_skip: 2,
        ..DEFAULT
    };
    success(
        root_skip,
        VA,
        &[(0x3000_0000 + ((VA >> 12) << 4), NORMAL)],
        pa,
        OLD,
        false,
    );

    fault(
        DEFAULT,
        KERNEL,
        &[
            (TOP, ordinary[0].1),
            (MIDDLE, ordinary[1].1),
            (LEAF, NORMAL | (1 << 109)),
        ],
        TranslationFault::Translation { level: 3 },
        0x07,
    );
    fault(
        DEFAULT,
        KERNEL,
        &[
            (TOP, ordinary[0].1),
            (MIDDLE, ordinary[1].1),
            (LEAF, (NORMAL & !AF) | (1 << 7) | pi(1)),
        ],
        TranslationFault::AccessFlag { level: 3 },
        0x0b,
    );
    fault(
        DEFAULT,
        KERNEL,
        &[ordinary[0], ordinary[1], (LEAF, NORMAL | pi(1) | (1 << 7))],
        TranslationFault::Permission { level: 3 },
        0x4f,
    );
    fault(
        DEFAULT,
        Stage1AccessLevel::El0,
        &ordinary,
        TranslationFault::Permission { level: 3 },
        0x0f,
    );
    fault(
        d128::Config {
            output_bits: 52,
            ..DEFAULT
        },
        KERNEL,
        &ordinary,
        TranslationFault::AddressSize { level: 3 },
        0x03,
    );
    fault(
        d128::Config {
            n_t_faults: true,
            ..DEFAULT
        },
        KERNEL,
        &[(TOP, skip[0].1 | (1 << 6))],
        TranslationFault::Translation { level: 1 },
        0x05,
    );
    fault(
        DEFAULT,
        Stage1AccessLevel::El1 { pan: true },
        &[ordinary[0], ordinary[1], (LEAF, NORMAL | pi(2))],
        TranslationFault::Permission { level: 3 },
        0x0f,
    );
    check_fault(
        d128::Walk::configured(DEFAULT).unwrap(),
        KERNEL,
        VA,
        &[ordinary[0], ordinary[1], (LEAF, NORMAL | (1 << 7))],
        TranslationFault::Permission { level: 3 },
        (0x4f, 1 << 5),
    );
    for (index, access) in [
        (3, KERNEL),
        (4, KERNEL),
        (6, Stage1AccessLevel::El1 { pan: true }),
    ] {
        fault(
            DEFAULT,
            access,
            &[ordinary[0], ordinary[1], (LEAF, NORMAL | pi(index))],
            TranslationFault::Permission { level: 3 },
            0x0f,
        );
    }
    larger_granule_cases();
    println!("D128 RCW: 30 decoded cases passed");
}
