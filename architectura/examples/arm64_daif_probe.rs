//! Directed A64 DAIF execution, system traps, and shared PSTATE.
use architectura::arm64::{
    self, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
    decode::{Farm64Decoder, sem_index},
    gcs::{
        EXLOCK,
        exception_transition::{self as status, EntryRequest, Vector},
        saved_program_status,
    },
    ordering::fetch::ContextSynchronization,
    regmap::{self, PSTATE_A, PSTATE_DAIF, REG_HCR_EL2, REG_PSTATE, REG_VDISR_EL2, REG_VSESR_EL2},
    unprivileged::ExceptionLevel::El1,
};
use architectura::reference::{
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    ReferenceExitSource, StateDelta,
    aarch64_guest::{
        ExtensionBinding, State,
        daif::{El2Controls, Policy},
        esb::{self, LiveVirtualControls},
        exception_transition,
    },
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, LiftCtx, NoDecodeState, NoState,
    RegisterDesc, ResourceLimits,
};

const CODE: u64 = 0x4400;
const MRS: u32 = 0xd53b_4220;
const MSR: u32 = 0xd51b_4220;
const SET: u32 = 0xd503_40df;
const CLEAR: u32 = 0xd503_40ff;
const ESB: u32 = 0xd503_221f;
const TGE: u64 = 1 << 27;
const VSE: u64 = 1 << 8;
const SURROUND: u64 = 0x8007_3322_1154_2400;

fn set(env: &mut ConcreteEnvironment, reg: RegisterDesc, value: u64) {
    env.set_register(reg, BitVector::from_u64(value, reg.bits).unwrap())
        .unwrap();
}

fn read(env: &ConcreteEnvironment, reg: RegisterDesc) -> u64 {
    env.register(reg).unwrap().low_u64()
}

fn environment(services: State, pstate: u64, hcr: u64) -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services);
    set(&mut env, REG_PSTATE, pstate);
    set(&mut env, REG_HCR_EL2, hcr);
    set(&mut env, regmap::gpr(0, 64), 0xdead);
    set(&mut env, regmap::gpr(3, 64), u64::MAX);
    env
}

fn owned(policy: Policy) -> State {
    let mut services = State::default();
    services.daif = Some(policy);
    services
}

fn run(env: &mut ConcreteEnvironment, word: u32) -> ReferenceExecution {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([], &limits).unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), CODE, &decode)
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
            insn_va: CODE,
            next_va: CODE + 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    );
    emitter.finish_vm(result)
}

fn retired(env: &mut ConcreteEnvironment, word: u32) -> StateDelta {
    let execution = run(env, word);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{word:#x}: {:?}",
        execution.completion
    );
    execution.outcome.state_delta
}

fn check_mutation(env: &mut ConcreteEnvironment, word: u32, start: u64, expected: u64) {
    set(env, REG_PSTATE, start);
    let delta = retired(env, word);
    let [write] = delta.registers.as_slice() else {
        panic!("{word:#x}: expected only a PSTATE write, got {delta:?}");
    };
    assert_eq!(write.register, REG_PSTATE);
    assert_eq!(write.previous.as_ref().unwrap().low_u64(), start);
    assert_eq!(write.value.low_u64(), expected);
    assert_eq!(read(env, REG_PSTATE), expected);
    assert!(delta.memory.is_empty());
}

fn check_value_matrix() {
    let mut env = environment(owned(Policy::default()), 5, 0);
    for a in 0..16_u32 {
        let start = SURROUND | 5 | (u64::from(a) << 6);
        for b in 0..16_u32 {
            let set_word = SET | (b << 8);
            let clear_word = CLEAR | (b << 8);
            check_mutation(
                &mut env,
                set_word,
                start,
                SURROUND | 5 | (u64::from(a | b) << 6),
            );
            check_mutation(
                &mut env,
                clear_word,
                start,
                SURROUND | 5 | (u64::from(a & !b) << 6),
            );
            set(
                &mut env,
                regmap::gpr(3, 64),
                !PSTATE_DAIF | (u64::from(b) << 6),
            );
            check_mutation(&mut env, MSR | 3, start, SURROUND | 5 | (u64::from(b) << 6));
            retired(&mut env, MRS);
            assert_eq!(read(&env, regmap::gpr(0, 64)), u64::from(b) << 6);
        }
        check_mutation(&mut env, MSR | 31, start, SURROUND | 5);
        assert!(retired(&mut env, MRS | 31).registers.is_empty());
    }
}

fn check_fault(env: &mut ConcreteEnvironment, word: u32, name: &str, esr: u32) {
    let pstate = read(env, REG_PSTATE);
    let x0 = read(env, regmap::gpr(0, 64));
    let execution = run(env, word);
    assert!(
        matches!(&execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit))
            if exit.kind.name == name && exit.source == ReferenceExitSource::GuestServiceFault),
        "{word:#x}: {:?}",
        execution.completion
    );
    let result = execution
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
    assert_eq!(result, Some(u64::from(esr)), "{word:#x}");
    assert_eq!(execution.outcome.state_delta, StateDelta::default());
    assert_eq!(read(env, REG_PSTATE), pstate);
    assert_eq!(read(env, regmap::gpr(0, 64)), x0);
}

fn check_admission() {
    let host = El2Controls {
        vhe_aarch64: true,
        effective_e2h: true,
    };
    for (policy, hcr, expected) in [
        (
            Policy {
                el1_uma: false,
                el2: None,
            },
            TGE,
            Some("aarch64.system_access.trap_el1"),
        ),
        (
            Policy {
                el1_uma: false,
                el2: Some(host),
            },
            0,
            Some("aarch64.system_access.trap_el1"),
        ),
        (
            Policy {
                el1_uma: false,
                el2: Some(El2Controls::default()),
            },
            TGE,
            Some("aarch64.system_access.trap_el2"),
        ),
        (
            Policy {
                el1_uma: true,
                el2: Some(host),
            },
            TGE,
            Some("aarch64.system_access.trap_el2"),
        ),
        (
            Policy {
                el1_uma: true,
                el2: Some(host),
            },
            0,
            None,
        ),
        (
            Policy {
                el1_uma: true,
                el2: Some(El2Controls {
                    vhe_aarch64: false,
                    ..host
                }),
            },
            TGE,
            None,
        ),
        (
            Policy {
                el1_uma: true,
                el2: None,
            },
            TGE,
            None,
        ),
    ] {
        let mut env = environment(owned(policy), SURROUND, hcr);
        if let Some(target) = expected {
            check_fault(&mut env, MRS, target, 0x6232_d005);
            check_fault(&mut env, MSR | 3, target, 0x6232_d064);
            check_fault(&mut env, MRS | 31, target, 0x6232_d3e5);
            check_fault(&mut env, MSR | 31, target, 0x6232_d3e4);
            for mask in 0..16 {
                check_fault(
                    &mut env,
                    SET | (mask << 8),
                    target,
                    0x620c_d3e0 | (mask << 1),
                );
                check_fault(
                    &mut env,
                    CLEAR | (mask << 8),
                    target,
                    0x620e_d3e0 | (mask << 1),
                );
            }
        } else {
            check_mutation(&mut env, SET | (4 << 8), SURROUND, SURROUND | PSTATE_A);
            retired(&mut env, MRS);
            assert_eq!(read(&env, regmap::gpr(0, 64)), PSTATE_A);
            check_mutation(&mut env, CLEAR | (4 << 8), SURROUND | PSTATE_A, SURROUND);
            check_mutation(&mut env, MSR | 3, SURROUND, SURROUND | PSTATE_DAIF);
        }
    }

    let mut env = environment(
        owned(Policy {
            el1_uma: false,
            el2: Some(host),
        }),
        SURROUND,
        TGE,
    );
    for mode in [4, 5, 8, 9, 12, 13] {
        let start = SURROUND | mode;
        check_mutation(&mut env, SET | (4 << 8), start, start | PSTATE_A);
    }
    set(&mut env, REG_PSTATE, 0x10);
    assert!(run(&mut env, SET).completion.is_err());
    assert_eq!(read(&env, REG_PSTATE), 0x10);
}

fn check_esb() {
    let mut services = owned(Policy::default());
    services.esb = Some(esb::Policy::Aarch64VirtualOnlyLivePstate(
        LiveVirtualControls {
            el2_enabled: true,
            effective_amo: true,
            ..LiveVirtualControls::default()
        },
    ));
    let mut env = environment(services, 5, VSE);
    set(&mut env, REG_VSESR_EL2, 0x101_2345);
    set(&mut env, REG_VDISR_EL2, 0x40);
    assert!(run(&mut env, ESB).completion.is_err());
    assert_eq!(read(&env, REG_HCR_EL2), VSE);
    retired(&mut env, SET | (4 << 8));
    let delta = retired(&mut env, ESB);
    assert_eq!(delta.registers[0].register, REG_VDISR_EL2);
    assert_eq!(delta.registers[1].register, REG_HCR_EL2);
    assert_eq!(read(&env, REG_VDISR_EL2), 0x8101_2345);
    assert_eq!(read(&env, REG_HCR_EL2), 0);
    set(&mut env, REG_HCR_EL2, VSE);
    retired(&mut env, CLEAR | (4 << 8));
    assert!(run(&mut env, ESB).completion.is_err());
    assert_eq!(read(&env, REG_HCR_EL2), VSE);
    set(&mut env, REG_PSTATE, 9);
    assert_eq!(retired(&mut env, ESB), StateDelta::default());
    assert_eq!(read(&env, REG_HCR_EL2), VSE);
}

fn check_exception_entry() {
    let mut services = owned(Policy::default());
    services.exception_pe = Some(exception_transition::Policy {
        status: status::StatusPolicy::default(),
        synchronization: ContextSynchronization::default(),
    });
    let mut env = environment(services, 5, 0);
    for flag in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        set(&mut env, regmap::flag(flag), 0);
    }
    set(&mut env, EXLOCK, 0);
    set(&mut env, status::VBAR_EL1, 0x8000);
    retired(&mut env, SET | (9 << 8));
    env.enter_arm64_exception(EntryRequest {
        vector: Vector::Synchronous,
        preferred_return: CODE,
        esr: Some(0x0200_0000),
        far: None,
        zero_saved_btype: false,
    })
    .unwrap();
    assert_eq!(
        read(&env, saved_program_status(El1).unwrap()) & PSTATE_DAIF,
        9 << 6
    );
    retired(&mut env, MRS);
    assert_eq!(read(&env, regmap::gpr(0, 64)), PSTATE_DAIF);
}

fn check_legacy() {
    let mut services = owned(Policy::default());
    let cases = [
        ("arm.mrs", vec![16], vec![64]),
        ("arm.msr", vec![16, 64], vec![]),
        ("arm.msr.pstate", vec![15, 64], vec![]),
    ];
    for (name, inputs, outputs) in cases {
        services.extensions.insert(
            (name.into(), 0),
            ExtensionBinding {
                inputs,
                outputs,
                max_mutations: 0,
                state: Vec::new(),
                execute: |_, _, i| {
                    assert_eq!(i.descriptor.identity.revision, 0);
                    assert!(i.descriptor.registers.is_empty());
                    let read = i.descriptor.identity.name == "arm.mrs";
                    if i.descriptor.identity.name == "arm.msr.pstate" {
                        assert_eq!(
                            i.arguments[0].low_u64(),
                            u64::from(((SET | (3 << 8)) >> 5) & 0x7fff)
                        );
                        assert_eq!(i.arguments[1].low_u64(), 3);
                    } else {
                        assert_eq!(i.arguments[0].low_u64(), 0xda11);
                    }
                    Ok(OpaqueResult {
                        outputs: if read {
                            vec![BitVector::from_u64(0x80, 64).unwrap()]
                        } else {
                            Vec::new()
                        },
                        effects: Some(StateDelta::default()),
                        fault: None,
                    })
                },
            },
        );
    }
    let mut env = environment(services, 5, 0);
    retired(&mut env, MRS);
    assert_eq!(read(&env, regmap::gpr(0, 64)), 0x80);
    retired(&mut env, MSR | 3);
    retired(&mut env, SET | (3 << 8));
    assert_eq!(read(&env, REG_PSTATE), 5);
    let mut unowned = environment(State::default(), 5, 0);
    assert!(run(&mut unowned, SET).completion.is_err());
}

fn main() {
    check_value_matrix();
    check_admission();
    check_esb();
    check_exception_entry();
    check_legacy();
    println!("DAIF native: values, EL0 traps, PSTATE sharing and legacy bindings passed");
}
