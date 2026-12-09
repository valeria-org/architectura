//! Decode and execute RCWCAS through guest-owned stage-1 and stage-2 tables.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    guest::Bindings,
    regmap,
    unprivileged::ExceptionLevel::{El0, El1},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        at::{rcw, NestedPolicy},
        rcw_masks, AtomicPolicy, MemoryPolicy, State,
    },
    aarch64_walk::{stage2, Stage1AccessLevel, Stage1Context, Stage1Walk, TranslationFault},
    BitVector, ConcreteEnvironment, ExecutionEvent, MemoryAccessKind, OpaqueMemoryAccess,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx,
    MemoryAccessClass, MemoryEndian, MemoryOrdering, NoDecodeState, NoState, ResourceLimits,
};

const PREPARE: &str = "aarch64.rcw.prepare";
const FINISH: &str = "aarch64.rcw.finish";
const VA: u64 = 0x48;
const S1_IPAS: [u64; 4] = [0x4000, 0x5000, 0x6000, 0x7000];
const S1_PAS: [u64; 4] = [0x24000, 0x25000, 0x26000, 0x27000];
const DATA_IPA: u64 = 0x8000;
const DATA_PA: u64 = 0x28000;
const S2_ROOT: u64 = 0x10000;
const S2_LEAF: u64 = 0x11000;
const AF: u64 = 1 << 10;
const SH_INNER: u64 = 3 << 8;
const OLD: u64 = 0x1234;
const NEW: u64 = 0x5678;
const RCWCASAL: u32 = 0x1920_0800 | (3 << 22) | (10 << 5) | 2;

#[derive(Clone, Copy)]
struct Map {
    nested: bool,
    access: Stage1AccessLevel,
    s1_ap: u64,
    s1_af: bool,
    s2_ap: u64,
    s2_af: bool,
    s2_table_device: Option<usize>,
    s2_table_deny: Option<usize>,
}

const RW: Map = Map {
    nested: true,
    access: Stage1AccessLevel::El1 { pan: false },
    s1_ap: 0,
    s1_af: true,
    s2_ap: 3,
    s2_af: true,
    s2_table_device: None,
    s2_table_deny: None,
};

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn install(env: &mut ConcreteEnvironment, pa: u64, value: u64) {
    env.initialize_memory_bytes(AddrSpace::Data, &bits(pa), &value.to_le_bytes())
        .unwrap();
}

fn snapshot(env: &ConcreteEnvironment, pa: u64) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|byte| {
        env.memory_byte(AddrSpace::Data, &bits(pa + byte as u64))
            .unwrap()
    }))
}

fn s2_slot(ipa: u64) -> u64 {
    S2_LEAF + (ipa >> 12) * 8
}

fn environment(map: Map, compare: u64, failed_writeback: bool, data: bool) -> ConcreteEnvironment {
    let stage1 = Stage1Walk::new(
        Stage1Context {
            table_base: S1_IPAS[0],
            asid: 0,
        },
        48,
        MemoryEndian::Little,
        true,
    )
    .unwrap();
    let stage2 = map.nested.then(|| {
        stage2::Walk::new(stage2::Config {
            table_base: S2_ROOT,
            ipa_bits: 30,
            pa_bits: 48,
            start_level: 2,
            descriptor_endian: MemoryEndian::Little,
            protect_table_walks: true,
            force_write_back: false,
            data_cache_enabled: true,
        })
        .unwrap()
    });
    let mut state = State::default();
    state.rcw_masks = Some(rcw_masks::Policy {
        current_el: match map.access {
            Stage1AccessLevel::El0 => El0,
            Stage1AccessLevel::El1 { .. } => El1,
        },
        the: true,
        ..rcw_masks::Policy::default()
    });
    state.rcw_translation = Some(rcw::Policy {
        lower: stage1,
        upper: None,
        access: map.access,
        memory: NestedPolicy {
            walk: stage2,
            mair: [0xff; 8],
            xs: false,
            stage1_effective_shareability: true,
        },
    });
    state.atomic = Some(AtomicPolicy {
        single_agent: true,
        the: false,
        d128: false,
        lsfe: false,
        protection_enabled: false,
        write_failed_cas: failed_writeback,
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
    for (r, value) in [(0, compare), (2, NEW), (10, VA)] {
        env.set_register(regmap::gpr(r, 64), bits(value)).unwrap();
    }
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        env.set_register(regmap::flag(cid), BitVector::from_u64(0, 1).unwrap())
            .unwrap();
    }
    for register in [regmap::REG_RCWMASK_EL1, regmap::REG_RCWSMASK_EL1] {
        env.set_register(register, BitVector::from_limbs(128, &[0; 2]).unwrap())
            .unwrap();
    }
    let tables = if map.nested { S1_PAS } else { S1_IPAS };
    for (pa, next) in tables.into_iter().zip(S1_IPAS.into_iter().skip(1)) {
        install(&mut env, pa, next | 3);
    }
    let leaf = DATA_IPA | SH_INNER | (map.s1_ap << 6) | 3;
    install(&mut env, tables[3], leaf | if map.s1_af { AF } else { 0 });
    if map.nested {
        install(&mut env, S2_ROOT, S2_LEAF | 3);
        for (index, (ipa, pa)) in S1_IPAS.into_iter().zip(S1_PAS).enumerate() {
            let ap = u64::from(map.s2_table_deny != Some(index));
            let attr = if map.s2_table_device == Some(index) {
                0
            } else {
                15
            };
            install(
                &mut env,
                s2_slot(ipa),
                pa | AF | SH_INNER | (ap << 6) | (attr << 2) | 3,
            );
        }
        let leaf = DATA_PA | SH_INNER | (map.s2_ap << 6) | (15 << 2) | 3;
        install(
            &mut env,
            s2_slot(DATA_IPA),
            leaf | if map.s2_af { AF } else { 0 },
        );
    }
    if data {
        let base = if map.nested { DATA_PA } else { DATA_IPA };
        install(&mut env, base + VA, OLD);
    }
    env
}

fn run(env: &mut ConcreteEnvironment) -> ReferenceExecution {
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
        .decode(&RCWCASAL.to_le_bytes(), 0x1000, &context)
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

fn assert_tables(trace: &[OpaqueMemoryAccess], expected: &[u64]) {
    assert_eq!(trace.len(), expected.len());
    for (access, pa) in trace.iter().zip(expected) {
        assert_eq!(access.kind, MemoryAccessKind::Load);
        assert_eq!(access.request.class, MemoryAccessClass::PageTable);
        assert_eq!(access.request.address_space, AddrSpace::Data);
        assert_eq!(access.logical_address.low_u64(), VA);
        assert_eq!(access.virtual_address.low_u64(), *pa);
        assert!(access.outcome.is_ok(), "{access:?}");
    }
}

fn nested_tables() -> Vec<u64> {
    let mut visits = Vec::new();
    for (ipa, pa) in S1_IPAS.into_iter().zip(S1_PAS) {
        visits.extend([S2_ROOT, s2_slot(ipa), pa]);
    }
    visits.extend([S2_ROOT, s2_slot(DATA_IPA)]);
    visits
}

fn observe_data(access: &OpaqueMemoryAccess, kind: MemoryAccessKind, pa: u64, value: u64) {
    assert_eq!(access.kind, kind);
    assert_eq!(access.request.class, MemoryAccessClass::NormalData);
    assert_eq!(access.request.address_space, AddrSpace::Data);
    assert_eq!(
        access.request.ordering,
        match kind {
            MemoryAccessKind::Load => MemoryOrdering::Acquire,
            MemoryAccessKind::Store => MemoryOrdering::Release,
        }
    );
    assert_eq!(access.logical_address.low_u64(), VA);
    assert_eq!(access.virtual_address.low_u64(), pa);
    assert_eq!(access.outcome.as_ref().unwrap().low_u64(), value);
}

fn success(map: Map, compare: u64, writeback: bool) {
    let mut env = environment(map, compare, writeback, true);
    let run = run(&mut env);
    assert!(
        matches!(run.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        run.completion
    );
    let (data, tables) = trace(&run, PREPARE).split_last().unwrap();
    let pa = if map.nested {
        assert_tables(tables, &nested_tables());
        DATA_PA + VA
    } else {
        assert_tables(tables, &S1_IPAS);
        DATA_IPA + VA
    };
    observe_data(data, MemoryAccessKind::Load, pa, OLD);
    let architectura_core::Atomicity::Atomic(atomic) = data.request.atomicity else {
        panic!("expected a single-copy atomic read");
    };
    assert_eq!(
        atomic.domain,
        architectura_core::AtomicDomain::InnerShareable
    );
    let accepted = compare == OLD;
    let expected = if accepted { NEW } else { OLD };
    let writes = trace(&run, FINISH);
    assert_eq!(writes.len(), usize::from(accepted || writeback));
    if let [store] = writes {
        observe_data(store, MemoryAccessKind::Store, pa, expected);
        assert_eq!(store.request.atomicity, data.request.atomicity);
    }
    let mutations = &run.outcome.state_delta.memory;
    assert_eq!(mutations.len(), writes.len());
    if let [mutation] = mutations.as_slice() {
        assert_eq!(mutation.address.low_u64(), pa);
        assert_eq!(mutation.value.low_u64(), expected);
    }
    assert_eq!(snapshot(&env, pa), expected);
    assert!(env.memory_byte(AddrSpace::Data, &bits(VA)).is_none());
    assert_eq!(env.register(regmap::gpr(0, 64)).unwrap().low_u64(), OLD);
    assert_eq!(env.register(regmap::gpr(2, 64)).unwrap().low_u64(), NEW);
    let flags = [regmap::N, regmap::Z, regmap::C, regmap::V]
        .map(|cid| env.register(regmap::flag(cid)).unwrap().low_u64());
    assert_eq!(flags, if accepted { [0, 0, 1, 0] } else { [1, 0, 1, 0] });
}

fn fault(
    map: Map,
    tables: &[u64],
    status: TranslationFault,
    ipa: Option<u64>,
    write: bool,
    stage1_walk: bool,
    iss: u32,
) {
    let mut env = environment(map, !OLD, true, false);
    let run = run(&mut env);
    assert!(
        matches!(&run.completion, Ok(ReferenceCompletion::ArchitecturalExit(e))
            if e.kind.name == "aarch64.rcw.translation"),
        "expected translation abort, got {:?}",
        run.completion
    );
    let observed = run
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                descriptor,
                fault: Some(error),
                ..
            } if descriptor.identity.name == PREPARE => rcw::Abort::from_error(error),
            _ => None,
        })
        .expect("typed translation abort");
    assert_eq!(
        observed,
        rcw::Abort {
            virtual_address: VA,
            ipa,
            status,
            write,
            stage1_walk
        }
    );
    assert_eq!(observed.iss(), iss);
    assert_tables(trace(&run, PREPARE), tables);
    assert!(!run.outcome.events.iter().any(|event| matches!(event,
        ExecutionEvent::Opaque { descriptor, .. } if descriptor.identity.name == FINISH)));
    assert!(run.outcome.state_delta.registers.is_empty());
    assert!(run.outcome.state_delta.memory.is_empty());
}

fn main() {
    success(
        Map {
            nested: false,
            ..RW
        },
        OLD,
        false,
    );
    success(RW, OLD, false);
    success(RW, !OLD, false);
    success(RW, !OLD, true);
    success(
        Map {
            access: Stage1AccessLevel::El0,
            s1_ap: 1,
            ..RW
        },
        OLD,
        false,
    );

    let permission = TranslationFault::Permission { level: 3 };
    let af = TranslationFault::AccessFlag { level: 3 };
    let nested = nested_tables();
    for (ap, write, iss) in [(0, false, 0x0f), (1, true, 0x4f), (2, false, 0x0f)] {
        fault(
            Map { s2_ap: ap, ..RW },
            &nested,
            permission,
            Some(DATA_IPA + VA),
            write,
            false,
            iss,
        );
    }
    fault(
        Map {
            s2_ap: 0,
            s2_af: false,
            ..RW
        },
        &nested,
        af,
        Some(DATA_IPA + VA),
        false,
        false,
        0x0b,
    );
    fault(
        Map {
            s2_table_deny: Some(2),
            ..RW
        },
        &nested[..8],
        permission,
        Some(S1_IPAS[2]),
        false,
        true,
        0x8f,
    );
    fault(
        Map {
            s2_table_device: Some(2),
            ..RW
        },
        &nested[..8],
        permission,
        Some(S1_IPAS[2]),
        false,
        true,
        0x8f,
    );
    let stage1 = Map {
        nested: false,
        ..RW
    };
    fault(
        Map { s1_ap: 2, ..stage1 },
        &S1_IPAS,
        permission,
        None,
        true,
        false,
        0x4f,
    );
    fault(
        Map {
            access: Stage1AccessLevel::El1 { pan: true },
            s1_ap: 1,
            ..stage1
        },
        &S1_IPAS,
        permission,
        None,
        false,
        false,
        0x0f,
    );
    fault(
        Map {
            access: Stage1AccessLevel::El0,
            s1_af: false,
            ..stage1
        },
        &S1_IPAS,
        af,
        None,
        false,
        false,
        0x0b,
    );
    println!("translated RCW: 14 decoded cases passed");
}
