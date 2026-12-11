//! Decoded PAC and guarded transfer checks with a deterministic PACIMP binding.

use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    gcs::{stack_pointer, StackControls, MEMORY_CLASS},
    regmap,
    unprivileged::ExceptionLevel::El1,
    A64, ARM64_FEATURE_GCS, ARM64_FEATURE_PAUTH_LR, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        gcs::{StackAccess, StackMapping, StackPolicy},
        ExtensionBinding, ExtensionService, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment, StateDelta,
};
use architectura_core::{
    AddrSpace, BinaryMode, ControlDestination, ControlTarget, DecodeContext, Decoder,
    EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryEndian,
    NoDecodeState, NoState, ResourceLimits,
};
use std::sync::atomic::{AtomicBool, Ordering};

const VA: u64 = 0x100000;
const PA: u64 = 0x200000;
const TARGET: u64 = 0x2004;
const PAC: u64 = 1 << 48;
const SIGNED_TARGET: u64 = TARGET | PAC;
const RETURN_FORMS: [(u32, u32); 6] = [
    (0xd65f0bff, 2),
    (0xd65f0fff, 3),
    (0x5500007f, 2),
    (0x5520007f, 3),
    (0xd65f0be9, 2),
    (0xd65f0fe9, 3),
];
const CALL_FORMS: [u32; 4] = [0xd73f0bc9, 0xd73f0fc9, 0xd63f0bdf, 0xd63f0fdf];
const TRANSFER: &str = "aarch64.pauth.transfer.state";
static DENY: AtomicBool = AtomicBool::new(false);

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn resolve(access: StackAccess) -> Result<StackMapping, EnvironmentError> {
    assert_eq!(access.logical_address, VA);
    Ok(StackMapping {
        virtual_address: VA,
        backing_address: PA,
        permitted: !DENY.load(Ordering::Relaxed),
    })
}

fn output(outputs: Vec<BitVector>) -> OpaqueResult {
    OpaqueResult {
        outputs,
        effects: Some(StateDelta::default()),
        fault: None,
    }
}

fn binding(
    inputs: &[u16],
    outputs: &[u16],
    state: Vec<u8>,
    execute: ExtensionService,
) -> ExtensionBinding {
    ExtensionBinding {
        inputs: inputs.to_vec(),
        outputs: outputs.to_vec(),
        max_mutations: 0,
        state,
        execute,
    }
}

// One flag per guest-service variation under test.
#[allow(clippy::too_many_arguments)]
fn environment(
    call: bool,
    enabled: bool,
    compare: bool,
    record: u64,
    fpac: bool,
    correct_pac: bool,
    builtin: bool,
    named_v1: bool,
) -> ConcreteEnvironment {
    let mut services = State::default();
    services.extensions.insert(
        ("aarch64.pauth.context".into(), 0),
        binding(
            &[32, 64, 64, 64, 64, 3],
            &[64; 13],
            vec![u8::from(fpac)],
            |state, _, i| {
                assert_eq!(i.arguments[1].low_u64(), SIGNED_TARGET);
                let flags = 0b1011 | (u64::from(state[0]) << 6); // PAuth2 and PACIMP.
                Ok(output(
                    [0, 0, PAC, 0, PAC, flags, PAC, 0, 0, 0, 0, 0, 0]
                        .into_iter()
                        .map(bits)
                        .collect(),
                ))
            },
        ),
    );
    services.extensions.insert(
        ("aarch64.pauth.compute.impdef".into(), 0),
        binding(
            &[1, 64, 64, 64, 64, 64, 1],
            &[64],
            vec![u8::from(correct_pac)],
            |state, _, i| {
                assert_eq!(i.arguments[0].low_u64(), 1);
                Ok(output(vec![bits(u64::from(state[0]) * PAC)]))
            },
        ),
    );
    services.extensions.insert(
        ("aarch64.pauth.failure".into(), 0),
        binding(&[1, 32, 64], &[], Vec::new(), |_, _, i| {
            let mut result = output(Vec::new());
            if i.arguments[0].low_u64() != 0 {
                result.fault = Some(EnvironmentError::architectural_fault(FaultKind::new(
                    "aarch64.pauth.failure",
                    FaultTrigger::Privileged,
                    FaultClass::Fault,
                )));
            }
            Ok(result)
        }),
    );
    services.extensions.insert(
        (TRANSFER.into(), 0),
        binding(&[32, 64, 64], &[], Vec::new(), |_, _, _| {
            Ok(output(Vec::new()))
        }),
    );
    if named_v1 {
        services.extensions.insert(
            (TRANSFER.into(), 1),
            binding(&[32, 64, 64], &[64], Vec::new(), |_, _, _| {
                Ok(output(vec![bits(0x4444)]))
            }),
        );
    }
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services)
        .with_arm64_gcs_stack(StackPolicy {
            controls: StackControls {
                implemented: true,
                current_el: El1,
                enabled,
                pushm_enabled: false,
                el0_traps_to_el2: false,
                el1_pushm_fgt_traps_to_el2: false,
            },
            endian: MemoryEndian::Little,
            translate: resolve,
        })
        .with_arm64_gcs_return_value_check(compare);
    if builtin {
        env = env.with_arm64_authenticated_gcs_without_bti();
    }
    env.set_register(stack_pointer(El1), bits(VA + if call { 8 } else { 0 }))
        .unwrap();
    env.set_register(regmap::REG_LR, bits(SIGNED_TARGET))
        .unwrap();
    env.set_register(regmap::gpr(9, 64), bits(0)).unwrap();
    env.set_register(regmap::gpr(regmap::SP, 64), bits(0))
        .unwrap();
    env.initialize_memory_bytes(AddrSpace::Data, &bits(PA), &record.to_le_bytes())
        .unwrap();
    env
}

fn run_with_gcs(env: &mut ConcreteEnvironment, word: u32, implemented: bool) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        [ARM64_FEATURE_PAUTH_LR]
            .into_iter()
            .chain(implemented.then_some(ARM64_FEATURE_GCS)),
        &limits,
    )
    .unwrap();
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

fn branch_target(execution: &ReferenceExecution) -> u64 {
    let Ok(ReferenceCompletion::Control(control)) = &execution.completion else {
        panic!("expected branch control, got {:?}", execution.completion);
    };
    let destination = if let Some(call) = control.call() {
        call.target().destination()
    } else {
        control.edges().unwrap().successors()[0].destination()
    };
    match destination {
        ControlDestination::Target(ControlTarget::Direct(target)) => *target,
        ControlDestination::Target(ControlTarget::Indirect(target)) => target.low_u64(),
        other => panic!("unexpected branch destination: {other:?}"),
    }
}

fn pointer(env: &mut ConcreteEnvironment) -> u64 {
    env.read_register(stack_pointer(El1)).unwrap().low_u64()
}

fn transfer(execution: &ReferenceExecution, revision: u32) -> usize {
    execution.outcome.events.iter().position(|event| matches!(event,
        ExecutionEvent::Opaque { descriptor, .. }
            if descriptor.identity.name == TRANSFER && descriptor.identity.revision == revision
    )).unwrap()
}

fn fault(execution: &ReferenceExecution, name: &str, esr: Option<u64>) {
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
            } => Some(value.low_u64()),
            _ => None,
        });
    assert_eq!(syndrome, esr);
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert!(execution.outcome.state_delta.memory.is_empty());
}

fn main() {
    for word in CALL_FORMS {
        let mut env = environment(true, true, true, 0, true, true, true, false);
        let execution = run_with_gcs(&mut env, word, true);
        assert_eq!(branch_target(&execution), TARGET);
        assert_eq!(pointer(&mut env), VA);
        let state = &execution.outcome.state_delta;
        assert_eq!(state.memory[0].value.low_u64(), 0x1004);
        assert_eq!(state.memory[0].request.class, MEMORY_CLASS);
        let link = execution
            .outcome
            .events
            .iter()
            .position(|event| {
                matches!(event,
                    ExecutionEvent::RegisterWrite(write) if write.register == regmap::REG_LR
                )
            })
            .unwrap();
        assert!(transfer(&execution, 1) < link);
        assert_eq!(env.read_register(regmap::REG_LR).unwrap().low_u64(), 0x1004);

        DENY.store(true, Ordering::Relaxed);
        let mut env = environment(true, true, true, 0, true, true, true, false);
        fault(
            &run_with_gcs(&mut env, word, true),
            "aarch64.gcs.permission",
            None,
        );
        assert_eq!(pointer(&mut env), VA + 8);
        assert_eq!(
            env.read_register(regmap::REG_LR).unwrap().low_u64(),
            SIGNED_TARGET
        );
        DENY.store(false, Ordering::Relaxed);
    }

    for (word, subtype) in RETURN_FORMS {
        let mut env = environment(false, true, true, TARGET, true, true, true, false);
        let execution = run_with_gcs(&mut env, word, true);
        assert_eq!(branch_target(&execution), TARGET);
        assert_eq!(pointer(&mut env), VA + 8);

        let mut env = environment(false, true, true, 0x4445, true, true, true, false);
        let execution = run_with_gcs(&mut env, word, true);
        fault(
            &execution,
            "aarch64.gcs.data_check_el1",
            Some(0xb600_03c0 | u64::from(subtype)),
        );
        assert_eq!(pointer(&mut env), VA);
        assert!(matches!(&execution.outcome.events[transfer(&execution, 1)],
            ExecutionEvent::Opaque { memory_trace: Some(trace), .. } if trace.accesses.len() == 1));

        // A nontrapping bad PAC reaches GCS. RVCHKEN=0 replaces that target.
        let mut env = environment(false, true, false, 0x4445, false, false, true, false);
        assert_eq!(branch_target(&run_with_gcs(&mut env, word, true)), 0x4445);
        assert_eq!(pointer(&mut env), VA + 8);

        let mut env = environment(false, false, false, 0, true, true, true, false);
        assert_eq!(branch_target(&run_with_gcs(&mut env, word, true)), TARGET);
        assert_eq!(pointer(&mut env), VA);
    }

    for (word, call) in [(CALL_FORMS[0], true), (RETURN_FORMS[0].0, false)] {
        let mut env = environment(call, true, true, 0, true, false, true, false);
        let execution = run_with_gcs(&mut env, word, true);
        fault(&execution, "aarch64.pauth.failure", None);
        assert!(execution.outcome.events.iter().all(|event| !matches!(event,
            ExecutionEvent::Opaque { descriptor, .. } if descriptor.identity.name == TRANSFER)));

        let mut env = environment(call, true, false, 0x4444, true, true, true, false);
        let execution = run_with_gcs(&mut env, word, false);
        assert_eq!(branch_target(&execution), TARGET);
        assert_eq!(pointer(&mut env), VA + if call { 8 } else { 0 });
        transfer(&execution, 0);

        let mut env = environment(call, true, false, 0, true, true, false, true);
        let execution = run_with_gcs(&mut env, word, true);
        // A whole-state v1 backend supplies the RETA result. BLRA does not
        // consume its callback's output as a replacement branch target.
        assert_eq!(
            branch_target(&execution),
            if call { TARGET } else { 0x4444 }
        );
        transfer(&execution, 1);
    }
    println!(
        "guarded authenticated call/return, faults, target replacement and v0/v1 routing passed"
    );
}
