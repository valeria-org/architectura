//! Verify decoded Apple AFP scalar min/max and ordinary status preservation.

use architectura::arm64::{
    self,
    apple::{
        afpcr::{REG_AFPCR_EL0, REG_APPLE_AFP_ENABLED},
        prsv::REG_APPLE_PRSV_ENABLED,
    },
    decode::{sem_index, Farm64Decoder},
    manifest::{ARM64_FEATURE_APPLE_AFP, ARM64_FEATURE_APPLE_AFP_MINMAX, ARM64_FEATURE_APPLE_PRSV},
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        apple_afp_fmul::{StatusDecision, Trap},
        apple_afp_minmax::{ResolveStatus, StatusRequest},
        ExtensionBinding, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, OpaqueResult, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution, StateDelta,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FaultClass, FaultKind,
    FaultTrigger, InsnView, LiftCtx, NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

const MAX: u32 = 0x1e20_4820;
const MIN: u32 = 0x1e20_5820;
const FPCR_FZ: u32 = 1 << 24;
const FPSR_QC: u64 = 1 << 27;
const POS_ZERO: u32 = 0;
const NEG_ZERO: u32 = 0x8000_0000;
const QNAN: u32 = 0xffc0_1234;
const QNAN2: u32 = 0x7fc0_9876;
const ONE: u32 = 0x3f80_0000;
const TWO: u32 = 0x4000_0000;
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

fn env(state: State, lhs: u32, rhs: u32, fpcr: u32, active: bool) -> ConcreteEnvironment {
    let bindings = arm64::guest::Bindings::configured(128, 128, 0, 1 << 2, None).unwrap();
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings)
        .with_arm64_services(state);
    for (index, low, full) in [(0, rhs, OLD_DEST), (1, lhs, OLD_LHS)] {
        let full = full | u128::from(low);
        set(&mut env, vector(index, 32), u128::from(low));
        set(&mut env, vector(index, 128), full);
        let mut limbs = [u64::MAX; 32];
        limbs[0] = full as u64;
        limbs[1] = (full >> 64) as u64;
        env.set_register(
            regmap::scalable_vector(index),
            BitVector::from_limbs(2048, &limbs).unwrap(),
        )
        .unwrap();
    }
    set(&mut env, regmap::REG_FPCR, u128::from(fpcr));
    set(&mut env, regmap::REG_FPSR, u128::from(FPSR_QC));
    set(&mut env, regmap::REG_PSTATE, 0);
    set(&mut env, regmap::REG_STREAMING, 0);
    set(&mut env, REG_APPLE_AFP_ENABLED, u128::from(active));
    set(&mut env, REG_APPLE_PRSV_ENABLED, 1);
    set(&mut env, REG_AFPCR_EL0, 3);
    env
}

fn run(env: &mut ConcreteEnvironment, word: u32, minmax: bool, prsv: bool) -> ReferenceExecution {
    const PC: u64 = 0x1000;
    let limits = ResourceLimits::STANDARD;
    let baseline = ARM64_MANIFEST
        .extensions
        .iter()
        .enumerate()
        .filter_map(|(n, ext)| {
            matches!(ext.name, "fp" | "neon").then_some(DecodeFeature(n as u16))
        });
    let enabled = EnabledFeatures::try_from_iter(
        baseline
            .chain(std::iter::once(ARM64_FEATURE_APPLE_AFP))
            .chain(minmax.then_some(ARM64_FEATURE_APPLE_AFP_MINMAX))
            .chain(prsv.then_some(ARM64_FEATURE_APPLE_PRSV)),
        &limits,
    )
    .unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, enabled, NoDecodeState, &limits).unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
    assert_eq!(insn.aarch64_apple_afp_minmax_enabled(), minmax);
    assert_eq!(
        arm64::native_fp::for_instruction(&insn).is_some(),
        !(minmax || prsv && word == MAX)
    );
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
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
        &insn,
        entry,
    );
    emitter.finish_vm(lifted)
}

fn complete(
    env: &ConcreteEnvironment,
    execution: &ReferenceExecution,
    expected: u128,
    raised: u64,
) {
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        execution.completion
    );
    let v = env.register(vector(0, 128)).unwrap().limbs();
    assert_eq!(v, &[expected as u64, (expected >> 64) as u64]);
    let z = env.register(regmap::scalable_vector(0)).unwrap().limbs();
    assert_eq!(&z[..2], v);
    assert!(z[2..].iter().all(|&limb| limb == u64::MAX));
    assert_eq!(
        env.register(regmap::REG_FPSR).unwrap().low_u64(),
        FPSR_QC | raised
    );
}

fn state(choose: ResolveStatus) -> State {
    let mut state = State::default();
    state.apple_afp_minmax_status = Some(choose);
    state
}

fn witness_status(i: StatusRequest) -> Result<StatusDecision, EnvironmentError> {
    assert!(matches!(i.word, MAX | MIN));
    assert_eq!(i.afpcr, 3);
    // Probe policy sentinels. The published hardware evidence only has result bits.
    let raised = if i.lhs & 0x7fff_ffff > 0x7f80_0000 {
        1
    } else {
        0
    };
    Ok(StatusDecision { raised, trap: None })
}

fn main() {
    let mut count = 0;
    for word in [MAX, MIN] {
        for (lhs, rhs, expected) in [
            (QNAN, ONE, ONE),
            (ONE, QNAN, QNAN),
            (QNAN, QNAN2, QNAN2),
            (POS_ZERO, NEG_ZERO, NEG_ZERO),
            (NEG_ZERO, POS_ZERO, POS_ZERO),
            (ONE, TWO, if word == MAX { TWO } else { ONE }),
        ] {
            for fpcr in [0, FPCR_FZ] {
                for prsv in [false, true] {
                    let mut env = env(state(witness_status), lhs, rhs, fpcr, true);
                    let exec = run(&mut env, word, true, prsv);
                    let parent = if prsv && word == MAX { OLD_LHS } else { 0 };
                    complete(
                        &env,
                        &exec,
                        parent | u128::from(expected),
                        u64::from(lhs == QNAN),
                    );
                    count += 1;
                }
            }
        }
        for (lhs, rhs) in [
            (QNAN, ONE),
            (POS_ZERO, NEG_ZERO),
            (0x7f80_1234, ONE),
            (1, ONE),
        ] {
            let mut original = env(State::default(), lhs, rhs, FPCR_FZ, false);
            let mut alternate = env(State::default(), lhs, rhs, FPCR_FZ, false);
            let base = run(&mut original, word, false, false);
            let fallback = run(&mut alternate, word, true, false);
            assert!(matches!(
                base.completion,
                Ok(ReferenceCompletion::Control(_))
            ));
            assert!(matches!(
                fallback.completion,
                Ok(ReferenceCompletion::Control(_))
            ));
            for register in [vector(0, 128), regmap::scalable_vector(0), regmap::REG_FPSR] {
                assert_eq!(original.register(register), alternate.register(register));
            }
            count += 1;
        }
    }
    for (lhs, fpcr, binding) in [
        (QNAN, 0, None),
        (0x7f80_1234, 0, Some(witness_status as ResolveStatus)),
        (1, 0, Some(witness_status as ResolveStatus)),
        (QNAN, 1 << 25, Some(witness_status as ResolveStatus)),
    ] {
        let mut state = State::default();
        state.apple_afp_minmax_status = binding;
        let mut env = env(state, lhs, ONE, fpcr, true);
        assert!(run(&mut env, MAX, true, true).completion.is_err());
        assert_eq!(
            env.register(vector(0, 128)).unwrap().low_u64(),
            OLD_DEST as u64 | u64::from(ONE)
        );
        assert_eq!(env.register(regmap::REG_FPSR).unwrap().low_u64(), FPSR_QC);
        count += 1;
    }
    let trap = |_: StatusRequest| {
        Ok(StatusDecision {
            raised: 0,
            trap: Some(Trap {
                kind: FaultKind::new(
                    "probe.apple.afp.minmax",
                    FaultTrigger::FloatingPoint,
                    FaultClass::Fault,
                ),
                syndrome: Some(0x1234),
            }),
        })
    };
    let mut trapped = env(state(trap), QNAN, ONE, 0, true);
    let exec = run(&mut trapped, MAX, true, true);
    assert!(
        matches!(exec.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == "probe.apple.afp.minmax")
    );
    assert!(exec.outcome.state_delta.registers.is_empty());
    count += 1;

    let mut services = State::default();
    services.extensions.insert(
        ("aarch64.fmax.effects".to_owned(), 1),
        ExtensionBinding {
            inputs: vec![32, 32, 512],
            outputs: Vec::new(),
            state: Vec::new(),
            max_mutations: 0,
            execute: |_, _, i| {
                assert_eq!(i.descriptor.identity.name, "aarch64.fmax.effects");
                assert!(i.descriptor.outputs.is_empty());
                Ok(OpaqueResult {
                    outputs: Vec::new(),
                    effects: Some(StateDelta::default()),
                    fault: Some(EnvironmentError::architectural_fault(FaultKind::new(
                        "probe.standard.fmax",
                        FaultTrigger::FloatingPoint,
                        FaultClass::Fault,
                    ))),
                })
            },
        },
    );
    let mut legacy = env(services, ONE, TWO, 0, false);
    let exec = run(&mut legacy, MAX, true, true);
    assert!(
        matches!(exec.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == "probe.standard.fmax")
    );
    assert!(exec.outcome.state_delta.registers.is_empty());
    count += 1;
    println!("Apple AFP scalar min/max complete: {count} directed cases");
}
