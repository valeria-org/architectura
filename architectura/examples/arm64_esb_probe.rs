//! Check decoded ESB against virtual SError deferral and its guest boundaries.
use architectura::arm64::{
    self,
    decode::{sem_index, Farm64Decoder},
    regmap::{REG_HCR_EL2, REG_VDISR_EL2, REG_VSESR_EL2},
    unprivileged::ExceptionLevel,
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{
        esb::{Policy, VirtualControls},
        ExtensionBinding, State,
    },
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceExecution, StateDelta,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, LiftCtx, NoDecodeState, NoState,
    ResourceLimits,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const ESB: u32 = 0xd503_221f;
const HCR: u64 = 0x8000_0120;
const VSE: u64 = 1 << 8;
const VSESR: u64 = 0x1234_5678_0101_2345;
const VDISR: u64 = 0x40;
const DEFERRED: u64 = 0x8101_2345;
static CALLBACKS: AtomicUsize = AtomicUsize::new(0);

fn run(services: State, hcr: u64) -> (ConcreteEnvironment, ReferenceExecution) {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter([], &limits).unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let instruction = Farm64Decoder
        .decode(&ESB.to_le_bytes(), 0, &decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(instruction.instruction()).unwrap().get())];
    let mut env = ConcreteEnvironment::new()
        .with_arm64_bindings(arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap())
        .with_arm64_services(services);
    for (register, value) in [
        (REG_HCR_EL2, hcr),
        (REG_VSESR_EL2, VSESR),
        (REG_VDISR_EL2, VDISR),
    ] {
        env.set_register(register, BitVector::from_u64(value, 64).unwrap())
            .unwrap();
    }
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: 0,
            next_va: 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &instruction,
        entry,
    );
    let execution = emitter.finish_vm(lifted);
    (env, execution)
}

fn main() {
    use ExceptionLevel::{El0, El1, El2, El3};
    let controls = VirtualControls {
        current_el: El1,
        el2_enabled: true,
        effective_amo: true,
        masked: true,
        ..VirtualControls::default()
    };
    let a64 = Policy::Aarch64VirtualOnly;
    let cases = [
        ("masked EL1", a64(controls), HCR, true),
        (
            "masked EL0",
            a64(VirtualControls {
                current_el: El0,
                ..controls
            }),
            HCR,
            true,
        ),
        (
            "TMEA routes",
            a64(VirtualControls {
                effective_amo: false,
                effective_tmea: true,
                ..controls
            }),
            HCR,
            true,
        ),
        ("no pending", a64(controls), HCR & !VSE, false),
        (
            "no AMO/TMEA",
            a64(VirtualControls {
                effective_amo: false,
                ..controls
            }),
            HCR,
            false,
        ),
        (
            "TGE suppresses",
            a64(VirtualControls {
                effective_tge: true,
                ..controls
            }),
            HCR,
            false,
        ),
        (
            "EL2 disabled",
            a64(VirtualControls {
                el2_enabled: false,
                ..controls
            }),
            HCR,
            false,
        ),
        (
            "executing EL2",
            a64(VirtualControls {
                current_el: El2,
                ..controls
            }),
            HCR,
            false,
        ),
        (
            "executing EL3",
            a64(VirtualControls {
                current_el: El3,
                ..controls
            }),
            HCR,
            false,
        ),
        ("RAS absent", Policy::RasAbsent, HCR, false),
    ];
    for (label, policy, hcr, defer) in cases {
        let mut services = State::default();
        services.esb = Some(policy);
        let (env, execution) = run(services, hcr);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{label}: {execution:?}"
        );
        let delta = &execution.outcome.state_delta;
        if defer {
            let [syndrome, pending] = delta.registers.as_slice() else {
                panic!(
                    "{label}: expected two ordered register writes, got {:?}",
                    delta.registers
                );
            };
            assert_eq!(syndrome.register, REG_VDISR_EL2, "{label}");
            assert_eq!(syndrome.value.low_u64(), DEFERRED, "{label}");
            assert_eq!(pending.register, REG_HCR_EL2, "{label}");
            assert_eq!(pending.value.low_u64(), hcr & !VSE, "{label}");
        } else {
            assert_eq!(*delta, StateDelta::default(), "{label}");
        }
        assert_eq!(
            env.register(REG_HCR_EL2).unwrap().low_u64(),
            if defer { hcr & !VSE } else { hcr },
            "{label}"
        );
        assert_eq!(
            env.register(REG_VDISR_EL2).unwrap().low_u64(),
            if defer { DEFERRED } else { VDISR },
            "{label}"
        );
        assert_eq!(
            env.register(REG_VSESR_EL2).unwrap().low_u64(),
            VSESR,
            "{label}"
        );
    }

    let mut services = State::default();
    services.esb = Some(a64(VirtualControls {
        masked: false,
        ..controls
    }));
    let (env, execution) = run(services.clone(), HCR);
    assert!(
        execution.completion.is_err(),
        "unmasked delivery is guest-owned"
    );
    assert_eq!(env.register(REG_HCR_EL2).unwrap().low_u64(), HCR);
    assert_eq!(env.register(REG_VDISR_EL2).unwrap().low_u64(), VDISR);

    services.extensions.insert(
        ("aarch64.hint.esb".to_owned(), 0),
        ExtensionBinding {
            inputs: Vec::new(),
            outputs: Vec::new(),
            max_mutations: 0,
            state: Vec::new(),
            execute: |_, _, i| {
                assert_eq!(i.descriptor.identity.revision, 0);
                CALLBACKS.fetch_add(1, Ordering::Relaxed);
                Ok(architectura::reference::OpaqueResult {
                    outputs: Vec::new(),
                    effects: Some(StateDelta::default()),
                    fault: None,
                })
            },
        },
    );
    for policy in [services.esb, Some(a64(controls)), None] {
        services.esb = policy;
        let (_, execution) = run(services.clone(), HCR);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{execution:?}"
        );
        assert_eq!(execution.outcome.state_delta, StateDelta::default());
    }
    assert_eq!(CALLBACKS.load(Ordering::Relaxed), 3);
    println!("esb: ten state cases, unmasked fallback, and three callback cases passed");
}
