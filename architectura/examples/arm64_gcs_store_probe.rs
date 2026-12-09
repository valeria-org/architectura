//! Check decoded GCSSTR/GCSSTTR traps, permissions and committed data.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    gcs::{StoreAccess, StoreControls, MEMORY_CLASS},
    regmap,
    unprivileged::{AccessControls, ExceptionLevel},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::gcs::{StoreMapping, StorePolicy},
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
};
use architectura_core::{
    AddrSpace, AlignmentUnit, Atomicity, BinaryMode, DecodeContext, Decoder, EnabledFeatures,
    InsnView, LiftCtx, MemoryAlignment, MemoryEndian, MemoryOrdering, NoDecodeState, NoState,
    ResourceLimits,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const STR: u32 = 0xd91f_0c00;
const STTR: u32 = 0xd91f_1c00;
const VA: u64 = 0x100000;
const PA: u64 = 0x40a00000;
const PAYLOAD: u64 = 0x0102_0304_0506_0708;
const INITIAL: [u8; 8] = [0x55; 8];
static WALK_CALLS: AtomicUsize = AtomicUsize::new(0);

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn resolve(access: StoreAccess) -> Result<StoreMapping, EnvironmentError> {
    WALK_CALLS.fetch_add(1, Ordering::Relaxed);
    Ok(StoreMapping {
        backing_address: PA,
        guarded_store_permitted: matches!(
            (access.logical_address, access.effective_el),
            (VA, ExceptionLevel::El1) | (0x101000, ExceptionLevel::El0)
        ),
    })
}

fn execute(
    word: u32,
    address: u64,
    controls: StoreControls,
    endian: MemoryEndian,
) -> (ConcreteEnvironment, ReferenceExecution, usize) {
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
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_gcs_store(StorePolicy {
            controls,
            endian,
            translate: resolve,
        });
    env.set_register(regmap::gpr(1, 64), bits(address)).unwrap();
    env.set_register(regmap::gpr(regmap::SP, 64), bits(address))
        .unwrap();
    env.set_register(regmap::gpr(2, 64), bits(PAYLOAD)).unwrap();
    env.initialize_memory_bytes(AddrSpace::Data, &bits(PA), &INITIAL)
        .unwrap();
    env.initialize_memory_bytes(AddrSpace::Data, &bits(address), &INITIAL)
        .unwrap();
    let before = WALK_CALLS.load(Ordering::Relaxed);
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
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
    let execution = emitter.finish_vm(result);
    (env, execution, WALK_CALLS.load(Ordering::Relaxed) - before)
}

fn bytes(env: &ConcreteEnvironment, address: u64) -> [u8; 8] {
    std::array::from_fn(|byte| {
        env.memory_byte(AddrSpace::Data, &bits(address + byte as u64))
            .unwrap()
    })
}

fn guarded_store_contract() {
    use ExceptionLevel::{El0, El1};
    use MemoryEndian::{Big, Little};
    let controls = StoreControls {
        implemented: true,
        access: AccessControls {
            current_el: El1,
            ..AccessControls::default()
        },
        store_enabled: true,
        check_sp_alignment: true,
        ..StoreControls::default()
    };
    let disabled = StoreControls {
        store_enabled: false,
        ..controls
    };
    for (word, address, controls, endian, value) in [
        (STR | 1 << 5 | 2, VA, controls, Little, PAYLOAD),
        (STR | 1 << 5 | 2, VA, controls, Big, PAYLOAD),
        (STR | 1 << 5 | 31, VA, controls, Little, 0),
        (STTR | 1 << 5 | 2, 0x101000, disabled, Big, PAYLOAD),
    ] {
        let (env, execution, calls) = execute(word, address, controls, endian);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            execution.completion
        );
        assert_eq!(calls, 1);
        assert!(execution.outcome.state_delta.registers.is_empty());
        let [write] = &execution.outcome.state_delta.memory[..] else {
            panic!("expected exactly one guarded store");
        };
        assert_eq!(write.address.low_u64(), PA);
        assert_eq!((write.value.bits(), write.value.low_u64()), (64, value));
        assert_eq!(write.request.address_space, AddrSpace::Data);
        assert_eq!(write.request.class, MEMORY_CLASS);
        assert_eq!(write.request.ordering, MemoryOrdering::Unordered);
        assert_eq!(write.request.atomicity, Atomicity::NonAtomic);
        assert_eq!(
            write.request.alignment,
            MemoryAlignment::Required {
                boundary: 8,
                unit: AlignmentUnit::AddressableUnit,
            }
        );
        assert_eq!(
            bytes(&env, PA),
            if endian == Big {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            }
        );
        assert_eq!(bytes(&env, address), INITIAL);
    }

    let uao = StoreControls {
        access: AccessControls {
            uao: true,
            ..controls.access
        },
        ..disabled
    };
    let el0 = StoreControls {
        access: AccessControls {
            current_el: El0,
            ..controls.access
        },
        el0_traps_to_el2: true,
        ..disabled
    };
    let fgt = StoreControls {
        el1_fgt_traps_to_el2: true,
        ..controls
    };
    let fgt_and_stre_disabled = StoreControls {
        store_enabled: false,
        ..fgt
    };
    let not_implemented = StoreControls {
        implemented: false,
        ..controls
    };
    for (word, address, controls, name, esr, resolver_calls) in [
        (
            STR | 31 << 5 | 2,
            VA + 1,
            fgt_and_stre_disabled,
            "aarch64.gcs.store.trap_el1",
            Some(0xb6207c40),
            0,
        ),
        (
            STR | 31 << 5 | 2,
            VA + 1,
            fgt,
            "aarch64.gcs.store.trap_el2",
            Some(0xb6207c40),
            0,
        ),
        (
            STTR | 1 << 5 | 2,
            0x101000,
            el0,
            "aarch64.gcs.store.trap_el2",
            Some(0xb6200440),
            0,
        ),
        (
            STTR | 1 << 5 | 2,
            0x101000,
            uao,
            "aarch64.gcs.store.trap_el1",
            Some(0xb6200440),
            0,
        ),
        (
            STR | 31 << 5 | 2,
            VA + 8,
            controls,
            "aarch64.sp.alignment",
            None,
            0,
        ),
        (
            STR | 1 << 5 | 2,
            VA + 1,
            controls,
            "aarch64.gcs.alignment",
            None,
            0,
        ),
        (
            STR | 1 << 5 | 2,
            0x102000,
            controls,
            "aarch64.gcs.permission",
            None,
            1,
        ),
        (
            STR | 1 << 5 | 2,
            VA,
            not_implemented,
            "aarch64.undefined_instruction",
            None,
            0,
        ),
    ] {
        let (env, execution, calls) = execute(word, address, controls, Little);
        assert!(
            matches!(&execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == name),
            "expected {name}, got {:?}",
            execution.completion
        );
        assert_eq!(calls, resolver_calls);
        assert!(execution.outcome.state_delta.memory.is_empty());
        assert!(execution.outcome.state_delta.registers.is_empty());
        assert_eq!(bytes(&env, PA), INITIAL);
        let actual_esr = execution
            .outcome
            .events
            .iter()
            .find_map(|event| match event {
                ExecutionEvent::Opaque {
                    fault: Some(EnvironmentError::ArchitecturalValueFault { value, .. }),
                    ..
                } => Some(value.low_u64()),
                _ => None,
            });
        assert_eq!(actual_esr, esr);
    }
}

fn main() {
    guarded_store_contract();
    println!("12 decoded concrete GCS store cases");
}
