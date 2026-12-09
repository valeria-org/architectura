//! Decoded ELR/SPSR writes with real EXLOCK register state and effective NV policies.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    gcs::{
        exception_link_register,
        exception_registers::{EffectiveNv, Write, WriteControls, WriteDestination},
        saved_program_status, EXLOCK,
    },
    regmap,
    unprivileged::ExceptionLevel::{self, El0, El1, El2, El3},
    A64, ARM64_FEATURE_GCS, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{ExtensionBinding, State},
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment, StateDelta,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState,
    OpaqueFaultBehavior, OpaqueMemoryBehavior, ResourceLimits,
};

const SPSR: [u32; 4] = [0xd5184000, 0xd51c4000, 0xd51e4000, 0xd51d4000];
const ELR_DELTA: u32 = 0x20;
const SOURCE: u64 = 0x0000_0004_6000_03c5;
const RT: u32 = 9;
const READ_ONLY_MARKER: u64 = 0x405;

fn setup(controls: WriteControls, locked: bool, named: Option<u32>) -> ConcreteEnvironment {
    let mut state = State::default();
    if let Some(revision) = named {
        state.extensions.insert(
            ("arm.msr".into(), revision),
            ExtensionBinding {
                inputs: if revision == 0 {
                    vec![16, 64]
                } else {
                    vec![16, 64, 32, 64]
                },
                outputs: Vec::new(),
                max_mutations: 0,
                state: Vec::new(),
                execute: |_, _, i| {
                    assert_eq!(i.arguments[0].low_u64(), 0xc200);
                    assert_eq!(i.arguments[1].low_u64(), SOURCE);
                    if i.descriptor.identity.revision == 0 {
                        assert_eq!(i.arguments.len(), 2);
                        assert!(i.descriptor.registers.is_empty());
                        assert_eq!(i.descriptor.faults, OpaqueFaultBehavior::None);
                        assert_eq!(i.descriptor.memory, OpaqueMemoryBehavior::None);
                    } else {
                        assert_eq!(i.arguments[2].low_u64(), u64::from(SPSR[0] | RT));
                        assert_eq!(i.arguments[3].low_u64(), 0x1000);
                    }
                    Ok(OpaqueResult {
                        outputs: Vec::new(),
                        effects: Some(StateDelta::default()),
                        fault: None,
                    })
                },
            },
        );
    }
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(state)
        .with_arm64_gcs_exception_register_writes(controls);
    env.set_register(EXLOCK, BitVector::from_u64(u64::from(locked), 1).unwrap())
        .unwrap();
    env.set_register(
        regmap::gpr(RT, 64),
        BitVector::from_u64(SOURCE, 64).unwrap(),
    )
    .unwrap();
    for el in [El1, El2, El3] {
        for register in [
            exception_link_register(el).unwrap(),
            saved_program_status(el).unwrap(),
        ] {
            env.set_register(register, BitVector::from_u64(READ_ONLY_MARKER, 64).unwrap())
                .unwrap();
        }
    }
    env
}

fn run_with_gcs(env: &mut ConcreteEnvironment, word: u32, implemented: bool) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features =
        EnabledFeatures::try_from_iter(implemented.then_some(ARM64_FEATURE_GCS), &limits).unwrap();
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
    emitter.finish_vm(result)
}

fn inputs(current_el: ExceptionLevel, nv: u8, host: bool) -> WriteControls {
    WriteControls {
        aa64_implemented: true,
        gcs_implemented: true,
        vhe_implemented: true,
        current_el,
        el2_host: host,
        effective_nv: EffectiveNv::from_bits(nv).unwrap(),
        exlock_enabled: true,
    }
}

fn check_fault(execution: &ReferenceExecution, name: &str, esr: Option<u32>) {
    assert!(
        matches!(&execution.completion,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == name),
        "expected {name}, got {:?}",
        execution.completion
    );
    let syndrome = execution
        .outcome
        .events
        .iter()
        .find_map(|event| match event {
            ExecutionEvent::Opaque {
                fault: Some(EnvironmentError::ArchitecturalValueFault { value, .. }),
                ..
            } => Some(value.low_u64() as u32),
            _ => None,
        });
    assert_eq!(syndrome, esr);
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert!(execution.outcome.state_delta.memory.is_empty());
}

fn check_mutation(
    word: u32,
    controls: WriteControls,
    locked: bool,
    bank: ExceptionLevel,
    link: bool,
) {
    let mut env = setup(controls, locked, None);
    let execution = run_with_gcs(&mut env, word, true);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
    let changes = &execution.outcome.state_delta.registers;
    assert_eq!(changes.len(), 1);
    let value = if word & 31 == 31 { 0 } else { SOURCE };
    let target = if link {
        exception_link_register(bank)
    } else {
        saved_program_status(bank)
    };
    assert_eq!(changes[0].register, target.unwrap());
    assert_eq!(changes[0].value.low_u64(), value);
    for level in [El1, El2, El3] {
        for register in [
            exception_link_register(level).unwrap(),
            saved_program_status(level).unwrap(),
        ] {
            let expected = if Some(register) == target {
                value
            } else {
                READ_ONLY_MARKER
            };
            assert_eq!(env.read_register(register).unwrap().low_u64(), expected);
        }
    }
    assert_eq!(
        env.read_register(EXLOCK).unwrap().low_u64(),
        u64::from(locked)
    );
}

fn main() {
    for (delta, link) in [(0, false), (ELR_DELTA, true)] {
        let write = SPSR.map(|word| word | delta | RT);
        for (index, el) in [El1, El2, El3].into_iter().enumerate() {
            check_mutation(write[index], inputs(el, 0, false), false, el, link);
            let mut env = setup(inputs(el, 0, false), true, None);
            let names = [
                "aarch64.gcs.exlock_el1",
                "aarch64.gcs.exlock_el2",
                "aarch64.gcs.exlock_el3",
            ];
            check_fault(
                &run_with_gcs(&mut env, write[index], true),
                names[index],
                Some(0xb6100000),
            );
        }
        for (index, el, nv, host, bank, locked) in [
            (0, El2, 0, false, El1, true),
            (0, El2, 0, true, El2, false),
            (1, El1, 5, false, El1, false),
            (1, El3, 0, true, El2, true),
            (0, El3, 0, false, El1, true),
            (3, El2, 0, true, El1, true),
            (3, El3, 0, true, El1, true),
        ] {
            check_mutation(write[index], inputs(el, nv, host), locked, bank, link);
        }
        check_mutation(
            (write[0] & !31) | 31,
            inputs(El1, 0, false),
            false,
            El1,
            link,
        );
        let disabled = WriteControls {
            exlock_enabled: false,
            ..inputs(El1, 0, false)
        };
        check_mutation(write[0], disabled, true, El1, link);

        for (index, controls, name, esr) in [
            (
                0,
                inputs(El0, 0, false),
                "aarch64.undefined_instruction",
                None,
            ),
            (
                3,
                inputs(El2, 0, false),
                "aarch64.undefined_instruction",
                None,
            ),
            (
                2,
                inputs(El2, 0, true),
                "aarch64.undefined_instruction",
                None,
            ),
            (
                0,
                inputs(El1, 2, false),
                "aarch64.gcs.exlock_el1",
                Some(0xb6100000),
            ),
            (
                0,
                inputs(El1, 3, false),
                "aarch64.system_access.trap_el2",
                Some(0x62301120 | (delta << 12)),
            ),
            (
                1,
                inputs(El1, 3, false),
                "aarch64.gcs.exlock_el1",
                Some(0xb6100000),
            ),
            (
                3,
                inputs(El1, 7, false),
                "aarch64.system_access.trap_el2",
                Some(0x62315120 | (delta << 12)),
            ),
            (
                0,
                inputs(El2, 0, true),
                "aarch64.gcs.exlock_el2",
                Some(0xb6100000),
            ),
        ] {
            let mut env = setup(controls, true, None);
            check_fault(&run_with_gcs(&mut env, write[index], true), name, esr);
        }
        let mut env = setup(inputs(El1, 1, false), false, None);
        let rt31 = (write[1] & !31) | 31;
        check_fault(
            &run_with_gcs(&mut env, rt31, true),
            "aarch64.system_access.trap_el2",
            Some(0x623113e0 | (delta << 12)),
        );
        for (index, nv) in [(0, 7), (3, 5)] {
            let controls = inputs(El1, nv, false);
            let offset = if link { 0x230 } else { 0x160 };
            assert_eq!(
                Write::from_word(write[index])
                    .unwrap()
                    .plan(controls)
                    .resolve(true),
                Ok(WriteDestination::NestedMemory { offset })
            );
            let mut env = setup(controls, true, None);
            let execution = run_with_gcs(&mut env, write[index], true);
            assert!(!matches!(
                execution.completion,
                Ok(ReferenceCompletion::Control(_))
            ));
            assert!(execution.outcome.state_delta.registers.is_empty());
            assert!(execution.outcome.state_delta.memory.is_empty());
        }
    }
    for (feature, revision) in [(false, 0), (true, 0), (true, 1)] {
        let mut env = setup(inputs(El1, 0, false), true, Some(revision));
        let execution = run_with_gcs(&mut env, SPSR[0] | RT, feature);
        assert!(matches!(
            execution.completion,
            Ok(ReferenceCompletion::Control(_))
        ));
        assert!(execution.outcome.state_delta.registers.is_empty());
    }
    println!("ELR/SPSR guarded writes, raw Rt, VHE/NV aliases and v0/v1 routing passed");
}
