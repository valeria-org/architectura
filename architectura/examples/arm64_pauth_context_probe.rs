//! Validate decoded scalar PAuth and emit matching inputs for the QEMU oracle.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    pauth::context::{Access, Algorithm, El3Permission, Key, Range, Regime, Variant},
    regmap,
    unprivileged::ExceptionLevel::{El0, El1},
    A64, ARM64_FEATURE_PAUTH_LR, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{pauth::Policy, State},
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, LiftCtx, NoDecodeState, NoState,
    RegisterDesc, ResourceLimits,
};

const PC: u64 = 0x4020_0000;
const PACIA: u32 = 0xdac1_0128;
const PACIB: u32 = 0xdac1_0528;
const PACDA: u32 = 0xdac1_0928;
const PACDB: u32 = 0xdac1_0d28;
const AUTIA: u32 = 0xdac1_1128;
const AUTDB: u32 = 0xdac1_1d28;
const XPACI: u32 = 0xdac1_43e8;
const XPACD: u32 = 0xdac1_47e8;
const PACGA: u32 = 0x9ac9_3108;
const ADDRESS: u64 = 0x0000_1234_5678_9abc;
const TAGGED: u64 = 0xab00_1234_5678_9abc;
const MODIFIER: u64 = 0x0001_2345_6789_abcd;

fn policy(algorithm: Algorithm, variant: Variant, tagged: bool) -> Policy {
    let plain = Range {
        va_bits: 48,
        tbi: false,
        tbid: false,
        mtx: false,
    };
    Policy {
        algorithm: Some(algorithm),
        variant,
        access: Access {
            current_el: El1,
            key_enabled: [true; 4],
            ..Access::default()
        },
        regime: Regime::Dual {
            lower: Range {
                tbi: tagged,
                tbid: tagged,
                ..plain
            },
            upper: plain,
        },
        keys: std::array::from_fn(|i| Key {
            high: 0x9000 + i as u64,
            low: 0x1000 + i as u64,
        }),
        const_pac_field: false,
        pauth_lr: false,
        pacm_enabled: false,
        landing_pad_failure: [None; 2],
    }
}

fn put(env: &mut ConcreteEnvironment, register: RegisterDesc, value: u64) {
    env.set_register(register, BitVector::from_u64(value, register.bits).unwrap())
        .unwrap();
}

fn x(index: u32) -> RegisterDesc {
    regmap::gpr(index, 64)
}

fn read(env: &ConcreteEnvironment, index: u32) -> u64 {
    env.register(x(index)).unwrap().low_u64()
}

fn environment(policy: Policy, pointer: u64) -> ConcreteEnvironment {
    let mut services = State::default();
    services.pauth = Some(policy);
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services);
    put(&mut env, x(8), pointer);
    put(&mut env, x(9), MODIFIER);
    env
}

fn run(env: &mut ConcreteEnvironment, word: u32) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([ARM64_FEATURE_PAUTH_LR], &limits).unwrap();
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, &context)
        .unwrap()
        .instruction;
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

fn execute(env: &mut ConcreteEnvironment, word: u32) {
    let execution = run(env, word);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:#010x}: {:?}",
        execution.completion
    );
}

fn fault(env: &mut ConcreteEnvironment, word: u32, kind: &str, esr: Option<u64>) {
    let execution = run(env, word);
    assert!(
        matches!(&execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind.name == kind),
        "{word:#010x}: {:?}",
        execution.completion
    );
    let found = execution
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
    assert_eq!(found, esr);
    assert!(execution.outcome.state_delta.registers.is_empty());
}

fn differential(algorithm: Algorithm, variant: Variant) {
    let plain = policy(algorithm, variant, false);
    let tagged = policy(algorithm, variant, true);
    for (profile, pointer, word) in [
        (plain, ADDRESS, PACIA),
        (plain, ADDRESS, PACIB),
        (plain, ADDRESS, PACDA),
        (plain, ADDRESS, PACDB),
        (plain, ADDRESS, PACGA),
        (tagged, TAGGED, PACDA),
        (tagged, ADDRESS, PACIA),
        (tagged, TAGGED | 0x003e_0000_0000_0000, XPACD),
    ] {
        let mut env = environment(profile, pointer);
        execute(&mut env, word);
        println!("pauth {:016x}", read(&env, 8));
    }
}

fn check_native() {
    for algorithm in [Algorithm::Qarma3, Algorithm::Qarma5] {
        for variant in [
            Variant::PAuth,
            Variant::Epac,
            Variant::PAuth2,
            Variant::Fpac,
            Variant::FpacCombine,
        ] {
            for (sign, auth, strip, pointer, tbi) in [
                (PACIA, AUTIA, XPACI, ADDRESS, false),
                (PACDB, AUTDB, XPACD, TAGGED, true),
            ] {
                let mut env = environment(policy(algorithm, variant, tbi), pointer);
                execute(&mut env, sign);
                let signed = read(&env, 8);
                execute(&mut env, auth);
                assert_eq!(read(&env, 8), pointer);
                put(&mut env, x(8), signed);
                execute(&mut env, strip);
                assert_eq!(read(&env, 8), pointer);
                let malformed = signed ^ (1 << 48);
                put(&mut env, x(8), malformed);
                match variant {
                    Variant::PAuth | Variant::Epac => {
                        execute(&mut env, auth);
                        let error = if tbi { 2 << 53 } else { 1 << 61 };
                        assert_eq!(read(&env, 8), pointer | error);
                    }
                    Variant::PAuth2 => {
                        execute(&mut env, auth);
                        assert_eq!(read(&env, 8), pointer ^ (1 << 48));
                    }
                    Variant::Fpac | Variant::FpacCombine => {
                        fault(
                            &mut env,
                            auth,
                            "aarch64.pauth.failure_el1",
                            Some(0x7200_0000 | if tbi { 3 } else { 0 }),
                        );
                        assert_eq!(read(&env, 8), malformed);
                    }
                }
            }
        }
    }

    let mut epac = environment(
        policy(Algorithm::Qarma5, Variant::Epac, false),
        ADDRESS | (1 << 48),
    );
    execute(&mut epac, PACIA);
    assert_eq!(read(&epac, 8), ADDRESS);

    let mut profile = policy(Algorithm::Qarma5, Variant::Fpac, false);
    profile.access.el3 = El3Permission::Trap;
    profile.access.el2_enabled = true;
    profile.access.key_enabled[0] = false;
    let mut blocked = environment(profile, ADDRESS);
    execute(&mut blocked, AUTIA);
    assert_eq!(read(&blocked, 8), ADDRESS);
    fault(
        &mut blocked,
        PACGA,
        "aarch64.pauth.trap_el2",
        Some(0x2600_0000),
    );
    profile.access.el3 = El3Permission::PriorityUndefined;
    fault(
        &mut environment(profile, ADDRESS),
        PACGA,
        "aarch64.pauth.undefined",
        None,
    );

    let mut profile = policy(Algorithm::Qarma5, Variant::Fpac, false);
    let mut env = environment(profile, ADDRESS);
    execute(&mut env, PACIA);
    let malformed = read(&env, 8) ^ (1 << 48);
    profile.access.current_el = El0;
    profile.access.el2_enabled = true;
    profile.access.el2_api = true;
    profile.access.tge = true;
    fault(
        &mut environment(profile, malformed),
        AUTIA,
        "aarch64.pauth.failure_el2",
        Some(0x7200_0000),
    );

    let mut profile = policy(Algorithm::Qarma5, Variant::PAuth, false);
    profile.algorithm = None;
    let paciasp = 0xd503_233f;
    let mut absent = environment(profile, ADDRESS);
    put(&mut absent, regmap::REG_SP, MODIFIER);
    put(&mut absent, x(30), ADDRESS);
    let execution = run(&mut absent, paciasp);
    assert!(matches!(
        execution.completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert!(execution.outcome.state_delta.registers.is_empty());
    assert_eq!(read(&absent, 30), ADDRESS);

    profile.landing_pad_failure[0] = Some(arm64::bti::BranchType::Jump);
    let mut guarded = environment(profile, ADDRESS);
    put(&mut guarded, regmap::REG_SP, MODIFIER);
    put(&mut guarded, x(30), ADDRESS);
    fault(
        &mut guarded,
        paciasp,
        "aarch64.bti.failure_el1",
        Some(0x3600_0003),
    );
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() {
        check_native();
        println!("Verified decoded scalar PAuth context, access traps and FPAC");
        return;
    }
    let [algorithm, variant] = args.as_slice() else {
        panic!("expected QARMA algorithm and PAuth variant");
    };
    let algorithm = match algorithm.as_str() {
        "qarma3" => Algorithm::Qarma3,
        "qarma5" => Algorithm::Qarma5,
        _ => panic!("unexpected algorithm"),
    };
    let variant = match variant.as_str() {
        "pauth" => Variant::PAuth,
        "epac" => Variant::Epac,
        "pauth2" => Variant::PAuth2,
        "fpac" => Variant::Fpac,
        "fpac-combine" => Variant::FpacCombine,
        _ => panic!("unexpected variant"),
    };
    differential(algorithm, variant);
}
