//! Check decoded Apple AFP FMUL.S with symbolic-status and overlap witnesses.

use architectura::arm64::{
    self,
    apple::{
        afp_fmul::IDENTITY,
        afpcr::{REG_AFPCR_EL0, REG_APPLE_AFP_ENABLED},
        prsv::REG_APPLE_PRSV_ENABLED,
    },
    decode::{sem_index, Farm64Decoder},
    manifest::{ARM64_FEATURE_APPLE_AFP, ARM64_FEATURE_APPLE_AFP_FMUL, ARM64_FEATURE_APPLE_PRSV},
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        apple_afp_fmul::{ResolveStatus, StatusDecision, StatusRequest, Trap},
        ExtensionBinding, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution, StateDelta,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FaultClass, FaultKind,
    FaultTrigger, InsnView, LiftCtx, NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

const WORD: u32 = 0x1e20_0820; // FMUL S0, S1, S0
const PC: u64 = 0x1000;
const FZ: u32 = 1 << 24;
const FPSR_QC: u64 = 1 << 27;
const OLD_DEST: u128 = 0x1111_2222_3333_4444_5555_6666_0000_0000;
const OLD_LHS: u128 = 0x0aaa_bbbb_cccc_dddd_eeee_ffff_0000_0000;

fn vector(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn set(env: &mut ConcreteEnvironment, register: RegisterDesc, value: u128) {
    env.set_register(
        register,
        BitVector::from_u128(value, register.bits).unwrap(),
    )
    .unwrap();
}

fn initialize_input(env: &mut ConcreteEnvironment, index: u32, value: u128) {
    set(env, vector(index, 32), value & u128::from(u32::MAX));
    set(env, vector(index, 128), value);
    let mut limbs = [u64::MAX; 32];
    limbs[0] = value as u64;
    limbs[1] = (value >> 64) as u64;
    env.set_register(
        regmap::scalable_vector(index),
        BitVector::from_limbs(2048, &limbs).unwrap(),
    )
    .unwrap();
}

fn environment(state: State, lhs: u32, rhs: u32, fpcr: u32, afpcr: u8) -> ConcreteEnvironment {
    // Permission bit 2 admits SIMD/FP instructions. Arm FEAT_AFP is absent.
    let bindings = arm64::guest::Bindings::configured(128, 128, 0, 1 << 2, None).unwrap();
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings)
        .with_arm64_services(state);
    initialize_input(&mut env, 0, OLD_DEST | u128::from(rhs));
    initialize_input(&mut env, 1, OLD_LHS | u128::from(lhs));
    set(&mut env, regmap::REG_FPCR, u128::from(fpcr));
    set(&mut env, regmap::REG_FPSR, u128::from(FPSR_QC));
    set(&mut env, regmap::REG_PSTATE, 0);
    set(&mut env, regmap::REG_STREAMING, 0);
    set(&mut env, REG_APPLE_AFP_ENABLED, 1);
    set(&mut env, REG_APPLE_PRSV_ENABLED, 1);
    set(&mut env, REG_AFPCR_EL0, u128::from(afpcr));
    env
}

fn run(env: &mut ConcreteEnvironment, arithmetic: bool, prsv: bool) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = ARM64_MANIFEST
        .extensions
        .iter()
        .enumerate()
        .filter_map(|(n, extension)| {
            matches!(extension.name, "fp" | "neon").then_some(DecodeFeature(n as u16))
        });
    let enabled = EnabledFeatures::try_from_iter(
        features
            .chain(std::iter::once(ARM64_FEATURE_APPLE_AFP))
            .chain(arithmetic.then_some(ARM64_FEATURE_APPLE_AFP_FMUL))
            .chain(prsv.then_some(ARM64_FEATURE_APPLE_PRSV)),
        &limits,
    )
    .unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, enabled, NoDecodeState, &limits).unwrap();
    let instruction = Farm64Decoder
        .decode(&WORD.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    assert_eq!(instruction.aarch64_apple_afp_fmul_enabled(), arithmetic);
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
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
    emitter.finish_vm(lifted)
}

fn complete(env: &ConcreteEnvironment, execution: &ReferenceExecution, expected: u128) {
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
    let parent = env.register(vector(0, 128)).unwrap().limbs();
    assert_eq!(parent, &[expected as u64, (expected >> 64) as u64]);
    let scalable = env.register(regmap::scalable_vector(0)).unwrap().limbs();
    assert_eq!(&scalable[..2], parent);
    assert!(scalable[2..].iter().all(|&value| value == u64::MAX));
}

fn status_binding(request: StatusRequest) -> Result<StatusDecision, EnvironmentError> {
    assert_eq!(request.word, WORD);
    assert_eq!(request.fpcr & !FZ, 0);
    let raised = match (request.input_flushed, request.result_flushed) {
        (true, false) => 0x80,
        (false, true) => 8,
        (false, false) => 0,
        (true, true) => panic!("a flushed input gives zero before result flushing"),
    };
    // Deliberate probe policy. The hardware sources do not publish FPSR here.
    Ok(StatusDecision { raised, trap: None })
}

fn state(binding: ResolveStatus) -> State {
    let mut state = State::default();
    state.apple_afp_fmul_status = Some(binding);
    state
}

fn check_values() -> usize {
    let inputs = [
        (0x4000_0000, 0x0040_0000, 0x0080_0000, 1),
        (0x3f00_0000, 0x0080_0000, 0x0040_0000, 2),
        (0x0000_0001, 0x3f80_0000, 0x0000_0001, 3),
        (0x4000_0000, 0x4040_0000, 0x40c0_0000, 0),
    ];
    let mut cases = 0;
    for (lhs, rhs, unflushed, flush_mode) in inputs {
        for fpcr in [0, FZ] {
            for afpcr in 0..4 {
                for prsv in [false, true] {
                    let mut env = environment(state(status_binding), lhs, rhs, fpcr, afpcr);
                    let execution = run(&mut env, true, prsv);
                    let upper = if prsv { OLD_LHS } else { 0 };
                    let result = if afpcr & flush_mode != 0 {
                        0
                    } else {
                        unflushed
                    };
                    complete(&env, &execution, upper | result);
                    let expected_status = if afpcr & flush_mode & 1 != 0 {
                        128
                    } else if afpcr & flush_mode & 2 != 0 {
                        8
                    } else {
                        0
                    };
                    assert_eq!(
                        env.register(regmap::REG_FPSR).unwrap().low_u64(),
                        FPSR_QC | expected_status
                    );
                    cases += 1;
                }
            }
        }
    }
    cases
}

fn check_boundaries() -> usize {
    let lhs = 0x4000_0000;
    let rhs = 0x0040_0000;
    let mut default = environment(State::default(), lhs, rhs, FZ, 0);
    let exec = run(&mut default, false, false);
    complete(&default, &exec, 0);

    let mut disabled = environment(State::default(), lhs, rhs, FZ, 0);
    set(&mut disabled, REG_APPLE_AFP_ENABLED, 0);
    let exec = run(&mut disabled, true, true);
    complete(&disabled, &exec, OLD_LHS);
    assert_eq!(
        disabled.register(regmap::REG_FPSR),
        default.register(regmap::REG_FPSR)
    );

    for (lhs, rhs, fpcr, status) in [
        (lhs, rhs, 0, None),
        (lhs, rhs, 1 << 22, Some(status_binding as ResolveStatus)),
        (
            0x3f80_0001,
            0x3f80_0001,
            0,
            Some(status_binding as ResolveStatus),
        ),
        (
            0x0080_0000,
            0x3380_0000,
            0,
            Some(status_binding as ResolveStatus),
        ),
        (
            0x7f7f_ffff,
            0x4000_0000,
            0,
            Some(status_binding as ResolveStatus),
        ),
        (0x7fc0_0000, rhs, 0, Some(status_binding as ResolveStatus)),
        (0x8000_0000, rhs, 0, Some(status_binding as ResolveStatus)),
    ] {
        let mut services = State::default();
        services.apple_afp_fmul_status = status;
        let mut env = environment(services, lhs, rhs, fpcr, 0);
        assert!(run(&mut env, true, true).completion.is_err());
        assert_eq!(
            env.register(vector(0, 128)).unwrap().low_u64(),
            OLD_DEST as u64 | u64::from(rhs)
        );
        assert_eq!(env.register(regmap::REG_FPSR).unwrap().low_u64(), FPSR_QC);
    }

    let trap = |_: StatusRequest| {
        Ok(StatusDecision {
            raised: 0,
            trap: Some(Trap {
                kind: FaultKind::new(
                    "probe.apple.fp_trap",
                    FaultTrigger::FloatingPoint,
                    FaultClass::Fault,
                ),
                syndrome: Some(0x1234),
            }),
        })
    };
    let mut env = environment(state(trap), lhs, rhs, 0, 0);
    let result = run(&mut env, true, true);
    assert!(
        matches!(result.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == "probe.apple.fp_trap")
    );
    assert!(result.outcome.events.iter().any(|event| matches!(
        event,
        ExecutionEvent::Opaque {
            fault: Some(EnvironmentError::ArchitecturalValueFault { value, .. }),
            ..
        } if value.low_u64() == 0x1234
    )));
    assert!(result.outcome.state_delta.registers.is_empty());

    let mut services = State::default();
    services.extensions.insert(
        (IDENTITY.to_owned(), 0),
        ExtensionBinding {
            inputs: vec![32, 32, 32],
            outputs: vec![32],
            state: Vec::new(),
            max_mutations: 0,
            execute: |_, _, i| {
                assert_eq!(i.arguments[0].low_u64(), u64::from(WORD));
                Ok(OpaqueResult {
                    outputs: vec![BitVector::from_u64(0x1234, 32).unwrap()],
                    effects: Some(StateDelta::default()),
                    fault: None,
                })
            },
        },
    );
    let mut env = environment(services, 0x7fc0_0000, rhs, 0, 0);
    let exec = run(&mut env, true, true);
    complete(&env, &exec, OLD_LHS | 0x1234);
    11
}

fn main() {
    println!(
        "Apple AFP FMUL.S complete: {} directed cases",
        check_values() + check_boundaries()
    );
}
