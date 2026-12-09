//! Decoded mask register accesses and their use by scalar and paired RCW.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    guest::Bindings,
    regmap,
    unprivileged::ExceptionLevel::{El0, El1, El2, El3},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        rcw_masks::{El2Controls, El3Controls, Policy},
        AtomicPolicy, ExtensionBinding, MemoryPolicy, State,
    },
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueResult,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment, StateDelta,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx,
    MemoryEndian, MemoryOrdering, NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

const MASKS: [(u16, RegisterDesc); 2] = [
    (0xc686, regmap::REG_RCWMASK_EL1),
    (0xc683, regmap::REG_RCWSMASK_EL1),
];
const BASE: u64 = 0x4000;
const UNDEFINED: &str = "aarch64.undefined_instruction";
const TRAP2: &str = "aarch64.system_access.trap_el2";
const TRAP3: &str = "aarch64.system_access.trap_el3";

fn word(selector: u16, rt: u32, pair: bool, read: bool) -> u32 {
    0xd500_0000 | u32::from(selector) << 5 | rt | u32::from(pair) << 22 | u32::from(read) << 21
}

fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}

fn set_x(env: &mut ConcreteEnvironment, rt: u32, value: u64) {
    env.set_register(regmap::gpr(rt, 64), bits(value)).unwrap();
}

fn x(env: &mut ConcreteEnvironment, rt: u32) -> u64 {
    env.read_register(regmap::gpr(rt, 64)).unwrap().low_u64()
}

fn run(env: &mut ConcreteEnvironment, raw: u32) -> ReferenceExecution {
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
        .decode(&raw.to_le_bytes(), 0x1000, &context)
        .unwrap_or_else(|error| panic!("{raw:08x}: {error:?}"))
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

fn complete(run: &ReferenceExecution) {
    assert!(
        matches!(run.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        run.completion
    );
}

fn fault(run: &ReferenceExecution, name: &str, esr: Option<u32>) {
    assert!(
        matches!(&run.completion, Ok(ReferenceCompletion::ArchitecturalExit(e)) if e.kind.name == name),
        "expected {name}, got {:?}",
        run.completion
    );
    let value = run.outcome.events.iter().find_map(|event| match event {
        ExecutionEvent::Opaque {
            fault: Some(EnvironmentError::ArchitecturalValueFault { value, .. }),
            ..
        } => Some(value.low_u64() as u32),
        _ => None,
    });
    assert_eq!(value, esr);
    assert!(run.outcome.state_delta.registers.is_empty());
    assert!(run.outcome.state_delta.memory.is_empty());
}

fn policy() -> Policy {
    Policy {
        current_el: El3,
        the: true,
        d128: true,
        ..Policy::default()
    }
}

fn environment(policy: Policy, configure: impl FnOnce(&mut State)) -> ConcreteEnvironment {
    let mut state = State::default();
    state.rcw_masks = Some(policy);
    state.atomic = Some(AtomicPolicy {
        single_agent: true,
        the: false,
        d128: false,
        lsfe: false,
        protection_enabled: !policy.d128_enabled,
        write_failed_cas: false,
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
    configure(&mut state);
    let mut env = ConcreteEnvironment::new()
        .with_sequential_atomic_accesses()
        .with_arm64_bindings(Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(state);
    for (_, register) in MASKS {
        env.set_register(register, BitVector::from_limbs(128, &[0, 0]).unwrap())
            .unwrap();
    }
    for rt in [0, 1, 2, 3, 8, 9, 10, 11] {
        set_x(&mut env, rt, 0);
    }
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        env.set_register(regmap::flag(cid), BitVector::from_u64(0, 1).unwrap())
            .unwrap();
    }
    env
}

fn direct_cases() -> usize {
    let mut count = 0;
    for s1poe in [false, true] {
        for mec in [false, true] {
            let mut env = environment(
                Policy {
                    s1poe,
                    mec,
                    ..policy()
                },
                |_| {},
            );
            for (index, (selector, register)) in MASKS.into_iter().enumerate() {
                set_x(&mut env, 8, u64::MAX);
                set_x(&mut env, 9, u64::MAX);
                let expected_low = if index == 0 {
                    0xffec_0000_0003_fffe
                } else {
                    0xfffc_0000_0003_fffe
                };
                let expected_high = 0x807b_e01f_f800_0000
                    | u64::from(mec) << 44
                    | if s1poe { 0x1e00_0000_0000_0000 } else { 0 };
                let write = run(&mut env, word(selector, 8, true, false));
                complete(&write);
                assert_eq!(write.outcome.state_delta.registers.len(), 1);
                assert_eq!(write.outcome.state_delta.registers[0].register, register);
                complete(&run(&mut env, word(selector, 10, true, true)));
                assert_eq!(
                    [x(&mut env, 10), x(&mut env, 11)],
                    [expected_low, expected_high]
                );
                set_x(&mut env, 9, (1 << 30) | 0x61);
                complete(&run(&mut env, word(selector, 9, false, false)));
                complete(&run(&mut env, word(selector, 10, false, true)));
                assert_eq!(x(&mut env, 10), 0x60);
                assert_eq!(
                    env.read_register(register).unwrap().limbs(),
                    &[0x60, expected_high]
                );
                count += 4;
            }
        }
    }
    count
}

fn memory_cases() -> usize {
    const ACQ_REL: u32 = 3 << 22;
    const CAS: u32 = 0x1920_0800 | (10 << 5) | 2;
    const CASP: u32 = 0x1920_0c00 | (10 << 5) | 2;
    const CAS_SOFT: u32 = 1 << 30;
    let mut count = 0;
    for paired in [false, true] {
        for soft in [false, true] {
            let profile = Policy {
                d128_enabled: paired,
                ..policy()
            };
            let mut env = environment(profile, |_| {});
            set_x(&mut env, 10, BASE);
            let raw = (if paired { CASP } else { CAS }) | if soft { CAS_SOFT } else { 0 };
            let wrong_width = if paired { CAS } else { CASP };
            fault(&run(&mut env, wrong_width), UNDEFINED, None);
            let access_bits = if paired { 128 } else { 64 };
            let old = 1u128 | 1 << if paired { 114 } else { 52 };
            let changed = 1u128 << if paired { 100 } else { 18 };
            let target = old | changed;
            let data = old.to_le_bytes();
            env.initialize_memory_bytes(AddrSpace::Data, &bits(BASE), &data[..access_bits / 8])
                .unwrap();
            for (rt, value) in [
                (0, old as u64),
                (1, (old >> 64) as u64),
                (2, target as u64),
                (3, (target >> 64) as u64),
            ] {
                set_x(&mut env, rt, value);
            }
            let rejected = run(&mut env, raw);
            complete(&rejected);
            assert!(rejected.outcome.state_delta.memory.is_empty());
            let mask = if paired { 1u128 << 100 } else { 1u128 << 17 };
            set_x(&mut env, 8, mask as u64);
            set_x(&mut env, 9, (mask >> 64) as u64);
            complete(&run(&mut env, word(MASKS[0].0, 8, paired, false)));
            if soft {
                let rejected = run(&mut env, raw);
                complete(&rejected);
                assert!(rejected.outcome.state_delta.memory.is_empty());
                complete(&run(&mut env, word(MASKS[1].0, 8, paired, false)));
                count += 2;
            }
            let write = run(&mut env, raw | if soft { ACQ_REL } else { 0 });
            complete(&write);
            assert_eq!(write.outcome.state_delta.memory.len(), 1);
            let memory = &write.outcome.state_delta.memory[0];
            assert_eq!(
                memory.value.limbs(),
                &[(target as u64), (target >> 64) as u64][..access_bits / 64]
            );
            assert_eq!(
                memory.request.ordering,
                if soft {
                    MemoryOrdering::Release
                } else {
                    MemoryOrdering::Relaxed
                }
            );
            assert_eq!(x(&mut env, 0), old as u64);
            set_x(&mut env, 10, BASE + 1);
            fault(&run(&mut env, raw), "aarch64.rcw.alignment", None);
            set_x(&mut env, regmap::SP, BASE + 1);
            fault(
                &run(&mut env, (raw & !(31 << 5)) | (31 << 5)),
                "aarch64.sp.alignment",
                None,
            );
            count += 6;
        }
    }
    count
}

fn legacy_case() {
    let mut env = environment(Policy::default(), |state| {
        state.extensions.insert(
            ("arm.mrs".into(), 0),
            ExtensionBinding {
                inputs: vec![16],
                outputs: vec![64],
                max_mutations: 0,
                state: Vec::new(),
                execute: |_, _, invocation| {
                    assert_eq!(invocation.arguments.len(), 1);
                    assert_eq!(invocation.arguments[0].low_u64(), u64::from(MASKS[0].0));
                    Ok(OpaqueResult {
                        outputs: vec![bits(0xcafe)],
                        effects: Some(StateDelta::default()),
                        fault: None,
                    })
                },
            },
        );
    });
    complete(&run(&mut env, word(MASKS[0].0, 8, false, true)));
    assert_eq!(x(&mut env, 8), 0xcafe);
}

fn failure_writeback_cases() {
    let old = 1 | (1 << 52);
    let changed = 1 << 18;
    for (word, source) in [(0x1960_0942, old), (0x3860_b141, changed)] {
        let mut env = environment(policy(), |state| {
            state.atomic.as_mut().unwrap().write_failed_cas = true;
        });
        set_x(&mut env, 0, source);
        set_x(&mut env, 2, old | changed);
        set_x(&mut env, 10, BASE);
        env.initialize_memory_bytes(AddrSpace::Data, &bits(BASE), &old.to_le_bytes())
            .unwrap();
        let failed = run(&mut env, word);
        complete(&failed);
        let [write] = &failed.outcome.state_delta.memory[..] else {
            panic!("expected one failed-check writeback");
        };
        assert_eq!(write.value.low_u64(), old);
        assert_eq!(write.request.ordering, MemoryOrdering::Release);
        assert_eq!(
            env.read_register(regmap::flag(regmap::Z))
                .unwrap()
                .low_u64(),
            1
        );
    }
}

fn main() {
    let count = direct_cases() + trap_cases() + memory_cases();
    legacy_case();
    failure_writeback_cases();
    println!(
        "RCW mask registers and memory admission passed {} decoded cases",
        count + 3
    );
}

fn trap_cases() -> usize {
    let outer = El3Controls {
        fgt_en: true,
        fgt_en2: false,
        d128_en: false,
        ..El3Controls::default()
    };
    let inner = El2Controls {
        fgt: true,
        fgt2: true,
        ..El2Controls::default()
    };
    let configured = Policy {
        current_el: El1,
        el2: Some(inner),
        el3: Some(outer),
        ..policy()
    };
    let scenarios = [
        (
            Policy {
                the: false,
                ..configured
            },
            UNDEFINED,
        ),
        (
            Policy {
                current_el: El0,
                ..configured
            },
            UNDEFINED,
        ),
        (
            Policy {
                el3: Some(El3Controls {
                    sdd_undef: true,
                    sdd_priority: true,
                    ..outer
                }),
                ..configured
            },
            UNDEFINED,
        ),
        (
            Policy {
                el3: Some(El3Controls {
                    sdd_undef: true,
                    ..outer
                }),
                ..configured
            },
            TRAP2,
        ),
        (configured, TRAP2),
        (
            Policy {
                current_el: El2,
                ..configured
            },
            TRAP3,
        ),
        (
            Policy {
                el2: None,
                ..configured
            },
            TRAP3,
        ),
    ];
    let mut count = 0;
    for (profile, expected) in scenarios {
        let mut env = environment(profile, |_| {});
        for (index, (selector, _)) in MASKS.into_iter().enumerate() {
            for pair in [false, true] {
                for read in [false, true] {
                    let rt = if pair { 8 } else { 9 };
                    let esr = if pair { 0x5230_0000 } else { 0x6230_0000 };
                    let esr = esr | [6, 3][index] << 17 | 13 << 10 | rt << 5 | u32::from(read);
                    fault(
                        &run(&mut env, word(selector, rt, pair, read)),
                        expected,
                        (expected != UNDEFINED).then_some(esr),
                    );
                    count += 1;
                }
            }
        }
    }
    count
}
