//! Project the GCSB effect from a checked GCSSTR/GCSB/LDR sequence.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    gcs::{StoreControls, BARRIER_WORD, MEMORY_CLASS, STACK_SWITCH_MEMORY_CLASS},
    ordering::{
        gcs::{self, Barrier, Effect},
        speculation::{Consumption, ConsumptionBarrier, Prediction},
        Access, MemoryEffect,
    },
    regmap,
    release_scope::ProgramPoint,
    unprivileged::{AccessControls, ExceptionLevel},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        gcs::{StoreMapping, StorePolicy},
        ExtensionBinding, MemoryPolicy, State,
    },
    BitVector, ConcreteEnvironment, ExecutionEvent, OpaqueResult, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution, StateDelta,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, Decoder, EnabledFeatures, LiftCtx, MemoryAccessClass,
    MemoryEndian, NoDecodeState, NoState, ResourceLimits,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const PC: u64 = 0x1000;
const ADDRESS: u64 = 0x100000;
const PAYLOAD: u64 = 0x1020_3040_5060_7080;
const GCSSTR: u32 = 0xd91f_0c20;
const LDR: u32 = 0xf940_0022;
static CALLBACKS: AtomicUsize = AtomicUsize::new(0);

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn environment(services: State) -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services)
        .with_arm64_memory(MemoryPolicy {
            endian: MemoryEndian::Little,
            enforce_sp_alignment: false,
            enforce_zt_alignment: false,
            address_mask: u64::MAX,
            mops: None,
        })
        .unwrap();
    env.set_register(regmap::gpr(0, 64), bits(PAYLOAD)).unwrap();
    env.set_register(regmap::gpr(1, 64), bits(ADDRESS)).unwrap();
    env.initialize_memory_bytes(AddrSpace::Data, &bits(ADDRESS), &[0; 8])
        .unwrap();
    env
}

fn step(env: &mut ConcreteEnvironment, word: u32, pc: u64) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([], &limits).unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), pc, &context)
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
            insn_va: pc,
            next_va: pc + 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    emitter.finish_vm(result)
}

fn point(pe: u32, instruction: usize) -> ProgramPoint {
    ProgramPoint { pe, instruction }
}

fn barrier(run: &ReferenceExecution, point: ProgramPoint) -> Option<Barrier> {
    run.outcome
        .events
        .iter()
        .find_map(|event| Barrier::from_event(point, event))
}

fn check_projection() {
    let mut services = State::default();
    services.gcs_barrier_implemented = Some(true);
    services.gcs_store = Some(StorePolicy {
        controls: StoreControls {
            implemented: true,
            access: AccessControls {
                current_el: ExceptionLevel::El1,
                ..AccessControls::default()
            },
            store_enabled: true,
            ..StoreControls::default()
        },
        endian: MemoryEndian::Little,
        translate: |access| {
            Ok(StoreMapping {
                backing_address: access.logical_address,
                guarded_store_permitted: true,
            })
        },
    });
    let mut env = environment(services);
    let store = step(&mut env, GCSSTR, PC);
    let sync = step(&mut env, BARRIER_WORD, PC + 4);
    let load = step(&mut env, LDR, PC + 8);
    for execution in [&store, &sync, &load] {
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{execution:?}"
        );
    }
    let [write] = store.outcome.state_delta.memory.as_slice() else {
        panic!("one checked guarded store was expected");
    };
    assert_eq!(write.request.class, MEMORY_CLASS);
    let (address, ordinary) = load
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::MemoryLoad {
                address, request, ..
            } => Some((address, request)),
            _ => None,
        })
        .expect("one checked ordinary load");
    assert_eq!(ordinary.class, MemoryAccessClass::NormalData);
    assert_eq!(env.register(regmap::gpr(2, 64)).unwrap().low_u64(), PAYLOAD);

    let gcs_memory = MemoryEffect {
        point: point(0, 0),
        access: Access::Write(&write.request),
    };
    assert_eq!(sync.outcome.state_delta, StateDelta::default());
    let gcsb = barrier(&sync, point(0, 1)).expect("implemented GCSB effect");
    let explicit = MemoryEffect {
        point: point(0, 2),
        access: Access::Read(ordinary),
    };
    let same_location = address == &write.address;
    assert!(gcs::hardware_required_before(
        Effect::Memory(gcs_memory),
        Effect::Barrier(gcsb)
    ));
    assert!(!gcs::hardware_required_before(
        Effect::Barrier(gcsb),
        Effect::Memory(explicit)
    ));
    assert!(gcs::uses_explicit_same_location_rules(
        gcs_memory,
        explicit,
        same_location,
        [gcsb]
    ));
    assert!(gcs::uses_explicit_same_location_rules(
        explicit,
        gcs_memory,
        same_location,
        [gcsb]
    ));
    assert!(!gcs::uses_explicit_same_location_rules(
        gcs_memory,
        explicit,
        same_location,
        []
    ));
    assert!(!gcs::uses_explicit_same_location_rules(
        gcs_memory,
        explicit,
        false,
        [gcsb]
    ));

    let later_guarded = MemoryEffect {
        point: point(0, 3),
        ..gcs_memory
    };
    assert!(gcs::hardware_required_before(
        Effect::Barrier(gcsb),
        Effect::Memory(later_guarded)
    ));
    assert!(!gcs::hardware_required_before(
        Effect::Memory(later_guarded),
        Effect::Barrier(gcsb)
    ));
    assert!(!gcs::uses_explicit_same_location_rules(
        explicit,
        later_guarded,
        true,
        [gcsb]
    ));
    let remote_guarded = MemoryEffect {
        point: point(1, 0),
        ..gcs_memory
    };
    assert!(!gcs::hardware_required_before(
        Effect::Memory(remote_guarded),
        Effect::Barrier(gcsb)
    ));
    assert!(!gcs::uses_explicit_same_location_rules(
        remote_guarded,
        explicit,
        true,
        [gcsb]
    ));
    assert!(gcs::uses_explicit_same_location_rules(
        remote_guarded,
        gcs_memory,
        true,
        []
    ));

    let mut gcsss1 = write.request.clone();
    gcsss1.class = STACK_SWITCH_MEMORY_CLASS;
    let switch = MemoryEffect {
        point: point(0, 0),
        access: Access::Write(&gcsss1),
    };
    assert!(gcs::uses_explicit_same_location_rules(
        switch,
        explicit,
        true,
        []
    ));
    assert!(!gcs::hardware_required_before(
        Effect::Memory(switch),
        Effect::Barrier(gcsb)
    ));
    let tag = MemoryEffect {
        point: point(0, 0),
        access: Access::ImplicitTagRead,
    };
    assert!(!gcs::uses_explicit_same_location_rules(
        tag,
        explicit,
        true,
        [gcsb]
    ));
}

fn check_legacy_and_absence() {
    let mut services = State::default();
    services.gcs_barrier_implemented = Some(false);
    let run = step(&mut environment(services), BARRIER_WORD, PC);
    assert!(
        matches!(run.completion, Ok(ReferenceCompletion::Control(_))),
        "{run:?}"
    );
    assert!(barrier(&run, point(0, 0)).is_none());
    assert_eq!(run.outcome.state_delta, StateDelta::default());

    let mut services = State::default();
    services.gcs_barrier_implemented = Some(true);
    services.extensions.insert(
        ("aarch64.system.gcsb.binding".to_owned(), 0),
        ExtensionBinding {
            inputs: vec![32, 64, 64, 64, 64],
            outputs: Vec::new(),
            max_mutations: 0,
            state: Vec::new(),
            execute: |_, _, i| {
                assert_eq!(
                    i.arguments
                        .iter()
                        .map(BitVector::low_u64)
                        .collect::<Vec<_>>(),
                    [u64::from(BARRIER_WORD), 0, 0, PC, PC + 4],
                );
                CALLBACKS.fetch_add(1, Ordering::Relaxed);
                Ok(OpaqueResult {
                    outputs: Vec::new(),
                    effects: Some(StateDelta::default()),
                    fault: None,
                })
            },
        },
    );
    let run = step(&mut environment(services), BARRIER_WORD, PC);
    assert!(
        matches!(run.completion, Ok(ReferenceCompletion::Control(_))),
        "{run:?}"
    );
    assert!(barrier(&run, point(0, 0)).is_none());
    assert_eq!(CALLBACKS.load(Ordering::Relaxed), 1);
}

fn check_csdb() {
    let run = step(&mut environment(State::default()), 0xd503_229f, PC);
    assert!(
        matches!(run.completion, Ok(ReferenceCompletion::Control(_))),
        "{run:?}"
    );
    let csdb = run
        .outcome
        .events
        .iter()
        .find_map(|event| ConsumptionBarrier::from_event(point(0, 1), event))
        .expect("checked CSDB");
    let consumption = Consumption {
        producer: point(0, 0),
        consumer: point(0, 2),
        prediction: Prediction::DataValue,
        architecturally_resolved: false,
        consumer_is_branch: false,
    };
    for prediction in [
        Prediction::DataValue,
        Prediction::Nzcv {
            from_conditional_branch: false,
        },
        Prediction::SvePredication,
    ] {
        assert!(csdb.blocks(Consumption {
            prediction,
            ..consumption
        }));
    }
    assert!(!csdb.blocks(Consumption {
        prediction: Prediction::Nzcv {
            from_conditional_branch: true
        },
        ..consumption
    }));
    assert!(!csdb.blocks(Consumption {
        architecturally_resolved: true,
        ..consumption
    }));
    assert!(!csdb.blocks(Consumption {
        consumer_is_branch: true,
        ..consumption
    }));
    assert!(!csdb.blocks(Consumption {
        producer: point(1, 0),
        ..consumption
    }));
    assert!(!csdb.blocks(Consumption {
        producer: point(0, 1),
        ..consumption
    }));
    assert!(!csdb.blocks(Consumption {
        consumer: point(0, 0),
        ..consumption
    }));
}

fn main() {
    check_projection();
    check_legacy_and_absence();
    check_csdb();
    println!("GCSB ordering and callbacks plus CSDB speculative consumption passed");
}
