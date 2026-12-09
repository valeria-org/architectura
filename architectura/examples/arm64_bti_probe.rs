//! Directed checks of the A64 BTI fetch and retirement boundary.
use architectura::arm64::{
    self,
    bti::{BranchType, InstructionBody, LandingControls, RequiredControl, BTYPE_MASK},
    decode::{sem_index, Farm64Decoder},
    gcs::{exception_link_register, exception_transition as status, saved_program_status, EXLOCK},
    ordering::fetch::ContextSynchronization,
    regmap::{self, REG_HCR_EL2, REG_PSTATE},
    unprivileged::ExceptionLevel::{self, El1, El2, El3},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_bti::{
        prepare, Admission, BoundaryError, Completion, EarlierCondition, Fetch, InstructionFetch,
        Policy, Retirement,
    },
    aarch64_guest::exception_transition,
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, LiftCtx, NoDecodeState, NoState,
    RegisterDesc, ResourceLimits,
};

const CODE: u64 = 0x4400;
const TARGET: u64 = 0x8000;
const BTI: u32 = 0xd503_241f;
const BTIC: u32 = 0xd503_245f;
const BTIJ: u32 = 0xd503_249f;
const BTIJC: u32 = 0xd503_24df;
const PACIASP: u32 = 0xd503_233f;
const PACIBSP: u32 = 0xd503_237f;
const NOP: u32 = 0xd503_201f;
const BRK: u32 = 0xd420_0720;
const HLT: u32 = 0xd440_0720;
const ERET: u32 = 0xd69f_03e0;
const TGE: u64 = 1 << 27;

fn policy(el2_enabled: bool, controls: LandingControls) -> Policy {
    Policy::Implemented {
        halted: false,
        el2_enabled,
        controls,
    }
}

fn set(env: &mut ConcreteEnvironment, reg: RegisterDesc, value: u64) {
    env.set_register(reg, BitVector::from_u64(value, reg.bits).unwrap())
        .unwrap();
}

fn read(env: &ConcreteEnvironment, reg: RegisterDesc) -> u64 {
    env.register(reg).unwrap().low_u64()
}

fn fetch(
    env: &mut ConcreteEnvironment,
    policy: Policy,
    word: u32,
    guarded: Option<bool>,
) -> Result<Admission<()>, BoundaryError> {
    prepare(
        env,
        policy,
        Fetch::Decoded(InstructionFetch {
            address: CODE,
            word,
            guarded,
        }),
    )
}

fn admit(
    env: &mut ConcreteEnvironment,
    policy: Policy,
    word: u32,
    guarded: Option<bool>,
) -> Retirement {
    match fetch(env, policy, word, guarded).unwrap() {
        Admission::Admitted(token) => token,
        other => panic!("{word:#x}: {other:?}"),
    }
}

fn assert_trap(
    env: &mut ConcreteEnvironment,
    policy: Policy,
    word: u32,
    expected: ExceptionLevel,
) -> arm64::bti::BranchTargetException {
    let before = read(env, REG_PSTATE);
    let Admission::BranchTargetException(trap) = fetch(env, policy, word, Some(true)).unwrap()
    else {
        panic!("{word:#x}: expected Branch Target exception");
    };
    assert_eq!(trap.target_el, expected);
    assert_eq!(trap.preferred_return, CODE);
    assert_eq!(
        trap.esr(),
        0x3600_0000 | BranchType::from_pstate(before) as u32
    );
    assert_eq!(read(env, REG_PSTATE), before);
    let entry = trap.entry_request();
    assert!(matches!(entry.vector, status::Vector::Synchronous));
    assert_eq!(entry.esr, Some(u64::from(trap.esr())));
    assert_eq!(entry.far, None);
    assert!(!entry.zero_saved_btype);
    trap
}

fn execute_branch(env: &mut ConcreteEnvironment, word: u32) {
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
    assert!(
        matches!(
            emitter.finish_vm(result).completion,
            Ok(ReferenceCompletion::Control(_))
        ),
        "checked branch {word:#x} did not complete"
    );
}

fn check_sources() {
    use BranchType::{Call, CallOrJump, Jump, None as Clear};
    let mut env = ConcreteEnvironment::new();
    let controls = LandingControls {
        pauth: true,
        ..LandingControls::default()
    };
    let enabled = policy(false, controls);
    let keep = 5 | (1 << 8) | (1 << 22);
    for (word, register, guard, old, expected) in [
        (0xd61f_0000, 3, Some(false), Clear, CallOrJump),
        (0xd61f_0000, 3, Some(true), Clear, Jump),
        (0xd61f_0000, 16, Some(true), Clear, CallOrJump),
        (0xd61f_0000, 17, None, Clear, CallOrJump),
        (0xd63f_0000, 3, None, Clear, Call),
        (0xd65f_0000, 30, Some(false), Jump, Clear),
    ] {
        let word = word | (register << 5);
        set(&mut env, REG_PSTATE, old.replace_in(keep));
        set(&mut env, regmap::gpr(register, 64), TARGET);
        let token = admit(&mut env, enabled, word, guard);
        assert_eq!(token.body(), InstructionBody::Execute);
        execute_branch(&mut env, word);
        assert_eq!(read(&env, REG_PSTATE), old.replace_in(keep));
        token.finish(&mut env, Completion::Retired).unwrap();
        assert_eq!(read(&env, REG_PSTATE), expected.replace_in(keep));
        if expected == Call {
            assert_eq!(read(&env, regmap::gpr(30, 64)), CODE + 4);
        }
    }
    set(&mut env, REG_PSTATE, keep);
    assert!(matches!(
        fetch(&mut env, enabled, 0xd61f_0060, None),
        Err(BoundaryError::UnresolvedControl {
            control: RequiredControl::GuardedPage,
            ..
        })
    ));

    // BRAA X3,X1 and BLRAAZ X3 use authentication before publishing
    // BTYPE. The embedding consumes these with its authenticating body.
    let branch = admit(&mut env, enabled, 0xd71f_0861, Some(true));
    branch.finish(&mut env, Completion::DidNotRetire).unwrap();
    assert_eq!(read(&env, REG_PSTATE), keep);
    admit(&mut env, enabled, 0xd71f_0861, Some(true))
        .finish(&mut env, Completion::Retired)
        .unwrap();
    assert_eq!(read(&env, REG_PSTATE), Jump.replace_in(keep));
    set(&mut env, REG_PSTATE, keep);
    admit(&mut env, enabled, 0xd63f_087f, Some(false))
        .finish(&mut env, Completion::Retired)
        .unwrap();
    assert_eq!(read(&env, REG_PSTATE), Call.replace_in(keep));
    let restore = admit(&mut env, enabled, ERET, Some(false));
    set(&mut env, REG_PSTATE, Jump.replace_in(keep));
    assert!(restore
        .finish(&mut env, Completion::Retired)
        .unwrap()
        .is_none());
    assert_eq!(read(&env, REG_PSTATE), Jump.replace_in(keep));
}

fn check_landings() {
    let mut env = ConcreteEnvironment::new();
    let enabled = policy(false, LandingControls::default());
    for btype in [
        BranchType::None,
        BranchType::CallOrJump,
        BranchType::Call,
        BranchType::Jump,
    ] {
        for (word, accepted) in [
            (BTI, btype == BranchType::None),
            (BTIC, btype != BranchType::Jump),
            (BTIJ, btype != BranchType::Call),
            (BTIJC, true),
        ] {
            set(&mut env, REG_PSTATE, btype.replace_in(5));
            if accepted {
                let ticket = admit(&mut env, enabled, word, Some(true));
                assert_eq!(ticket.body(), InstructionBody::Nop);
                ticket.finish(&mut env, Completion::Retired).unwrap();
                assert_eq!(read(&env, REG_PSTATE), 5);
            } else {
                assert_trap(&mut env, enabled, word, El1);
            }
        }
    }
    set(&mut env, REG_PSTATE, BranchType::Jump.replace_in(5));
    assert_eq!(
        admit(&mut env, enabled, BTIJC, None).body(),
        InstructionBody::Nop
    );
    let ticket = admit(&mut env, enabled, NOP, Some(false));
    set(
        &mut env,
        REG_PSTATE,
        BranchType::Jump.replace_in(5 | (1 << 8)),
    );
    ticket.finish(&mut env, Completion::Retired).unwrap();
    assert_eq!(read(&env, REG_PSTATE), 5 | (1 << 8));

    let pac = LandingControls {
        pauth: true,
        pauth_lr: true,
        effective_bt: Some(false),
        ..LandingControls::default()
    };
    for word in [PACIASP, PACIBSP] {
        set(&mut env, REG_PSTATE, BranchType::Jump.replace_in(5));
        assert_eq!(
            admit(&mut env, policy(false, pac), word, Some(true)).body(),
            InstructionBody::Execute
        );
        let strict = LandingControls {
            effective_bt: Some(true),
            ..pac
        };
        assert_trap(&mut env, policy(false, strict), word, El1);
        let enhanced = LandingControls {
            pauth_enhanced: true,
            effective_btd: Some(true),
            ..pac
        };
        set(&mut env, REG_PSTATE, BranchType::Call.replace_in(5));
        assert_trap(&mut env, policy(false, enhanced), word, El1);
        assert_eq!(
            admit(&mut env, policy(false, enhanced), 0xdac1_a3fe, Some(true)).body(),
            InstructionBody::Execute
        );
        assert!(matches!(
            fetch(
                &mut env,
                policy(
                    false,
                    LandingControls {
                        effective_btd: None,
                        ..enhanced
                    }
                ),
                word,
                Some(true)
            ),
            Err(BoundaryError::UnresolvedControl {
                control: RequiredControl::PacBtd,
                ..
            })
        ));
        assert_trap(&mut env, enabled, word, El1);
        assert_eq!(
            admit(&mut env, enabled, word, Some(false)).body(),
            InstructionBody::Nop
        );
    }
}

fn check_priority_and_routing() {
    let mut env = ConcreteEnvironment::new();
    let enabled = policy(true, LandingControls::default());
    assert!(matches!(
        prepare(&mut env, enabled, Fetch::EarlierExit(42)).unwrap(),
        Admission::EarlierExit(42)
    ));
    let absent = admit(&mut env, Policy::Absent, BTIC, None);
    assert_eq!(absent.body(), InstructionBody::Nop);
    assert!(absent
        .finish(&mut env, Completion::Retired)
        .unwrap()
        .is_none());
    let fault = prepare(
        &mut env,
        enabled,
        Fetch::<()>::Decoded(InstructionFetch {
            address: CODE + 2,
            word: NOP,
            guarded: Some(true),
        }),
    );
    assert!(matches!(
        fault,
        Err(BoundaryError::EarlierCondition {
            condition: EarlierCondition::PcAlignment,
            ..
        })
    ));
    set(
        &mut env,
        REG_PSTATE,
        status::IL | BranchType::Call.replace_in(5),
    );
    assert!(matches!(
        fetch(&mut env, enabled, NOP, Some(true)),
        Err(BoundaryError::EarlierCondition {
            condition: EarlierCondition::IllegalExecutionState,
            ..
        })
    ));
    set(&mut env, REG_PSTATE, BranchType::Call.replace_in(5));
    assert_eq!(
        admit(&mut env, enabled, BRK, Some(true)).body(),
        InstructionBody::Execute
    );
    assert!(matches!(
        fetch(&mut env, enabled, HLT, Some(true)),
        Err(BoundaryError::UnresolvedControl {
            control: RequiredControl::HaltEligibility,
            ..
        })
    ));
    for (hlt_permitted, accepted) in [(Some(true), true), (Some(false), false)] {
        let hlt = policy(
            false,
            LandingControls {
                hlt_permitted,
                ..LandingControls::default()
            },
        );
        if accepted {
            assert_eq!(
                admit(&mut env, hlt, HLT, Some(true)).body(),
                InstructionBody::Execute
            );
        } else {
            assert_trap(&mut env, hlt, HLT, El1);
            assert_eq!(
                admit(&mut env, hlt, HLT, Some(false)).body(),
                InstructionBody::Undefined
            );
        }
    }
    let halted = Policy::Implemented {
        halted: true,
        el2_enabled: false,
        controls: LandingControls::default(),
    };
    assert_eq!(
        admit(&mut env, halted, NOP, Some(true)).body(),
        InstructionBody::Execute
    );

    for (mode, hcr, el2_enabled, expected) in [
        (0, 0, true, El1),
        (0, TGE, false, El1),
        (0, TGE, true, El2),
        (5, TGE, true, El1),
        (9, 0, true, El2),
        (13, 0, true, El3),
    ] {
        set(&mut env, REG_PSTATE, BranchType::Jump.replace_in(mode));
        set(&mut env, REG_HCR_EL2, hcr);
        // The unallocated word still runs BranchTargetCheck before Undefined.
        assert_trap(
            &mut env,
            policy(el2_enabled, LandingControls::default()),
            0xffff_ffff,
            expected,
        );
    }
}

fn check_exception_entry() {
    let mut env =
        ConcreteEnvironment::new().with_arm64_exception_pe(exception_transition::Policy {
            status: status::StatusPolicy {
                features: status::StatusFeatures {
                    bti: true,
                    ..status::StatusFeatures::default()
                },
                ..status::StatusPolicy::default()
            },
            synchronization: ContextSynchronization::default(),
        });
    set(&mut env, REG_PSTATE, BranchType::Jump.replace_in(5));
    for flag in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        set(&mut env, regmap::flag(flag), 0);
    }
    set(&mut env, EXLOCK, 0);
    set(&mut env, status::VBAR_EL1, TARGET);
    let trap = assert_trap(
        &mut env,
        policy(false, LandingControls::default()),
        BTIC,
        El1,
    );
    env.enter_arm64_exception_at(trap.target_el, trap.entry_request())
        .unwrap();
    assert_eq!(read(&env, status::ESR_EL1), 0x3600_0003);
    assert_eq!(read(&env, exception_link_register(El1).unwrap()), CODE);
    assert_eq!(
        read(&env, saved_program_status(El1).unwrap()) & BTYPE_MASK,
        BTYPE_MASK
    );
    assert_eq!(read(&env, REG_PSTATE) & BTYPE_MASK, 0);
}

fn main() {
    check_sources();
    check_landings();
    check_priority_and_routing();
    check_exception_entry();
    println!("BTI native: live BTYPE, landing policy, priority and exception routing passed");
}
