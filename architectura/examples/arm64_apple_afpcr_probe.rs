//! Exercise decoded AFPCR_EL0 access on the opt-in M2 register profile.
use architectura::arm64::{
    self,
    apple::afpcr::{REG_AFPCR_EL0, REG_APPLE_AFP_ENABLED},
    decode::{sem_index, Farm64Decoder},
    manifest::ARM64_FEATURE_APPLE_AFP,
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{apple_afpcr::Policy, ExtensionBinding, State},
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution, StateDelta,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState,
    RegisterDesc, ResourceLimits,
};

const PC: u64 = 0x1000;
const MRS: u32 = 0xd53e_f2a0;
const MSR: u32 = 0xd51e_f2a0;

fn set(env: &mut ConcreteEnvironment, reg: RegisterDesc, value: u64) {
    env.set_register(reg, BitVector::from_u64(value, reg.bits).unwrap())
        .unwrap();
}

fn read(env: &ConcreteEnvironment, reg: RegisterDesc) -> u64 {
    env.register(reg).unwrap().low_u64()
}

fn environment(state: State, pstate: u64, enabled: Option<bool>) -> ConcreteEnvironment {
    let bindings = arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap();
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings)
        .with_arm64_services(state);
    set(&mut env, regmap::REG_PSTATE, pstate);
    set(&mut env, regmap::gpr(2, 64), 0x7f);
    set(&mut env, regmap::gpr(4, 64), 0xab);
    if let Some(enabled) = enabled {
        set(&mut env, REG_APPLE_AFP_ENABLED, u64::from(enabled));
        set(&mut env, REG_AFPCR_EL0, 3);
    }
    env
}

fn state(policy: Policy) -> State {
    let mut state = State::default();
    state.apple_afpcr = Some(policy);
    state
}

fn run(env: &mut ConcreteEnvironment, word: u32, capable: bool) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let enabled =
        EnabledFeatures::try_from_iter(capable.then_some(ARM64_FEATURE_APPLE_AFP), &limits)
            .unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, enabled, NoDecodeState, &limits).unwrap();
    let instruction = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    assert_eq!(instruction.aarch64_apple_afp_implemented(), capable);
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let result = arm64::lift_checked(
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
        &instruction,
        entry,
    );
    emitter.finish_vm(result)
}

fn complete(execution: &ReferenceExecution) {
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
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
    assert_eq!(execution.outcome.state_delta, StateDelta::default());
}

fn local() {
    let mut env = environment(state(Policy::M2El0), 0, Some(true));
    for source in [0, 1, 2, 3, 4, u64::MAX, 1 << 63] {
        set(&mut env, regmap::gpr(2, 64), source);
        let write = run(&mut env, MSR | 2, true);
        complete(&write);
        let delta = &write.outcome.state_delta.registers;
        assert_eq!(delta.len(), 1);
        assert_eq!(delta[0].register, REG_AFPCR_EL0);
        assert_eq!(read(&env, REG_AFPCR_EL0), source & 3);
        complete(&run(&mut env, MRS | 4, true));
        assert_eq!(read(&env, regmap::gpr(4, 64)), source & 3);
    }
    complete(&run(&mut env, MSR | 31, true));
    assert_eq!(read(&env, REG_AFPCR_EL0), 0);
    let discarded = run(&mut env, MRS | 31, true);
    complete(&discarded);
    assert_eq!(discarded.outcome.state_delta, StateDelta::default());

    set(&mut env, REG_AFPCR_EL0, 3);
    set(&mut env, REG_APPLE_AFP_ENABLED, 0);
    for word in [MRS | 4, MRS | 31, MSR | 2, MSR | 31] {
        fault(
            &run(&mut env, word, true),
            "aarch64.apple.afpcr.undefined",
            None,
        );
        assert_eq!(read(&env, REG_AFPCR_EL0), 3);
    }
    set(&mut env, REG_APPLE_AFP_ENABLED, 1);
    complete(&run(&mut env, MRS | 4, true));
    assert_eq!(read(&env, regmap::gpr(4, 64)), 3);
}

fn traps() {
    for level in [0, 5] {
        // A resolved trap consumes neither the EnAFP nor the AFPCR cell.
        let mut env = environment(state(Policy::TidcpTrapToEl2), level, None);
        for (word, syndrome) in [
            (MRS | 4, 0x623b_bc85),
            (MSR | 2, 0x623b_bc44),
            (MRS | 31, 0x623b_bfe5),
            (MSR | 31, 0x623b_bfe4),
        ] {
            fault(
                &run(&mut env, word, true),
                "aarch64.system_access.trap_el2",
                Some(syndrome),
            );
        }
    }
    let mut env = environment(state(Policy::M2El0), 5, Some(true));
    let unresolved = run(&mut env, MSR | 2, true);
    assert!(unresolved.completion.is_err());
    assert_eq!(unresolved.outcome.state_delta, StateDelta::default());
}

fn callback_precedence() {
    for (capable, exact) in [(false, false), (true, false), (true, true)] {
        let mut services = state(Policy::M2El0);
        services.extensions.insert(
            ("arm.mrs".into(), 0),
            ExtensionBinding {
                inputs: vec![16],
                outputs: vec![64],
                max_mutations: 0,
                state: Vec::new(),
                execute: |_, _, i| {
                    assert_eq!(i.descriptor.identity.revision, 0);
                    assert_eq!(i.arguments.len(), 1);
                    assert_eq!(i.arguments[0].low_u64(), 0xf795);
                    Ok(OpaqueResult {
                        outputs: vec![BitVector::from_u64(0x11, 64).unwrap()],
                        effects: Some(StateDelta::default()),
                        fault: None,
                    })
                },
            },
        );
        if exact {
            services.extensions.insert(
                ("arm.mrs".into(), 5),
                ExtensionBinding {
                    inputs: vec![16, 32],
                    outputs: vec![64],
                    max_mutations: 0,
                    state: Vec::new(),
                    execute: |_, _, i| {
                        assert_eq!(i.descriptor.identity.revision, 5);
                        assert_eq!(i.arguments[1].low_u64(), u64::from(MRS | 4));
                        Ok(OpaqueResult {
                            outputs: vec![BitVector::from_u64(0x22, 64).unwrap()],
                            effects: Some(StateDelta::default()),
                            fault: None,
                        })
                    },
                },
            );
        }
        let mut env = environment(services, 0, None);
        complete(&run(&mut env, MRS | 4, capable));
        assert_eq!(
            read(&env, regmap::gpr(4, 64)),
            if exact { 0x22 } else { 0x11 }
        );
    }
}

fn main() {
    local();
    traps();
    callback_precedence();
    println!("Verified decoded AFPCR_EL0, live EnAFP, resolved traps and callback precedence");
}
