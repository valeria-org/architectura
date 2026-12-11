//! Verify the Apple system decode, lifted contract, and guest fault forwarding.

use architectura::arm64::{
    self,
    apple::system::{BarrierDomain, Instruction, WkdmOperation, DC_INCPA4K_X8},
    decode::{sem_index, Farm64Decoder, FarmInsn},
    manifest::{
        ARM64_FEATURE_APPLE_AT_AS1ELX, ARM64_FEATURE_APPLE_DC_INCPA4K, ARM64_FEATURE_APPLE_SDSB,
        ARM64_FEATURE_APPLE_WKDM,
    },
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    aarch64_guest::{apple_system::Invocation, ExtensionBinding, GuestEnvironment, State},
    BitVector, ConcreteEnvironment, EnvironmentError, ExecutionEvent, OpaqueInvocation,
    OpaqueResult, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceExecution,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FaultClass, FaultKind,
    FaultTrigger, InsnView, LiftCtx, NoDecodeState, NoState, ObservableFacets,
    OpaqueControlBehavior, OpaqueFaultBehavior, OpaqueInputRole, OpaqueMemoryBehavior, OperandView,
    ResourceLimits, SemanticCoverage,
};

const PC: u64 = 0x1000;
const PHYSICAL_PAGE: u64 = 0x0000_0008_1234_5000;
const PROBE_FAULT: FaultKind = FaultKind::new(
    "probe.apple.system",
    FaultTrigger::Privileged,
    FaultClass::Fault,
);

fn context(feature: Option<DecodeFeature>) -> DecodeContext<NoDecodeState> {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(feature, &limits).unwrap();
    DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits).unwrap()
}

fn words() -> impl Iterator<Item = (u32, DecodeFeature)> {
    (0x0020_0800..=0x0020_0fff)
        .map(|word| (word, ARM64_FEATURE_APPLE_WKDM))
        .chain((0x0020_1440..=0x0020_145f).map(|word| (word, ARM64_FEATURE_APPLE_AT_AS1ELX)))
        .chain((0x0020_1460..=0x0020_1463).map(|word| (word, ARM64_FEATURE_APPLE_SDSB)))
        .chain(std::iter::once((
            DC_INCPA4K_X8,
            ARM64_FEATURE_APPLE_DC_INCPA4K,
        )))
}

fn check_decode() {
    let baseline = context(None);
    let wkdm = context(Some(ARM64_FEATURE_APPLE_WKDM));
    let at = context(Some(ARM64_FEATURE_APPLE_AT_AS1ELX));
    let sdsb = context(Some(ARM64_FEATURE_APPLE_SDSB));
    let incpa = context(Some(ARM64_FEATURE_APPLE_DC_INCPA4K));
    let mut count = 0;
    for (word, feature) in words() {
        let bytes = word.to_le_bytes();
        let correct = [
            (&wkdm, ARM64_FEATURE_APPLE_WKDM),
            (&at, ARM64_FEATURE_APPLE_AT_AS1ELX),
            (&sdsb, ARM64_FEATURE_APPLE_SDSB),
            (&incpa, ARM64_FEATURE_APPLE_DC_INCPA4K),
        ];
        assert!(Farm64Decoder.decode(&bytes, PC, &baseline).is_err());
        for (configured, flag) in correct {
            let result = Farm64Decoder.decode(&bytes, PC, configured);
            assert_eq!(result.is_ok(), flag == feature, "{word:#010x}");
            if let Ok(result) = result {
                let insn = result.instruction;
                let id = sem_index(insn.instruction())
                    .unwrap_or_else(|| panic!("missing semantic table entry for {word:#010x}"));
                assert_eq!(
                    ARM64_SEMANTICS[usize::from(id.get())].mnemonic,
                    insn.mnemonic_name(),
                );
                let form = Instruction::decode(word).unwrap();
                match form {
                    Instruction::Wkdm {
                        operation,
                        destination,
                        source,
                    } => {
                        assert_eq!(insn.operand_count(), 2);
                        assert_eq!(destination.encoded(), ((word >> 5) & 31) as u8);
                        assert_eq!(source.encoded(), (word & 31) as u8);
                        assert_eq!(
                            operation,
                            if word < 0x0020_0c00 {
                                WkdmOperation::Compress
                            } else {
                                WkdmOperation::Decompress
                            }
                        );
                        assert_eq!(
                            insn.mnemonic_name(),
                            if word < 0x0020_0c00 { "WKDMC" } else { "WKDMD" }
                        );
                        assert_register_operand(&insn, 0, destination.encoded());
                        assert_register_operand(&insn, 1, source.encoded());
                    }
                    Instruction::Translate { address } => {
                        assert_eq!(insn.operand_count(), 1);
                        assert_eq!(address.encoded(), (word & 31) as u8);
                        assert_eq!(insn.mnemonic_name(), "AT_AS1ELX");
                        assert_register_operand(&insn, 0, address.encoded());
                    }
                    Instruction::Barrier { domain } => {
                        assert_eq!(insn.operand_count(), 1);
                        let domains = [
                            BarrierDomain::OuterShareable,
                            BarrierDomain::NonShareable,
                            BarrierDomain::InnerShareable,
                            BarrierDomain::FullSystem,
                        ];
                        assert_eq!(domain, domains[(word & 3) as usize]);
                        assert_eq!(insn.mnemonic_name(), "SDSB");
                    }
                    Instruction::DcIncpa4k => {
                        assert_eq!(word, DC_INCPA4K_X8);
                        assert_eq!(insn.mnemonic_name(), "DC_INCPA4K");
                        assert_eq!(insn.operand_count(), 1);
                        assert_register_operand(&insn, 0, 8);
                    }
                }
            }
        }
        count += 1;
    }
    assert_eq!(count, 2085);
    for word in 0x0020_0000..=0x0020_14ff {
        let expected =
            matches!(word, 0x0020_0800..=0x0020_0fff | DC_INCPA4K_X8 | 0x0020_1440..=0x0020_1463);
        assert_eq!(
            Instruction::decode(word).is_some(),
            expected,
            "{word:#010x}"
        );
    }
    println!("Verified all {count} private words, typed selectors, and feature gates");
}

fn assert_register_operand(insn: &FarmInsn, index: usize, selector: u8) {
    match insn.operand(index) {
        OperandView::Register(register) => {
            assert!(selector < 31);
            assert_eq!(register, arm64::regmap::gpr(u32::from(selector), 64));
        }
        OperandView::Immediate(value) => {
            assert_eq!(selector, 31);
            assert_eq!(value.try_u64().unwrap(), 31);
        }
        operand => panic!("unexpected register operand {operand:?}"),
    }
}

// Probe responses exercise dispatch and fault propagation. Hardware semantics
// remain the responsibility of the registered guest.
// The signature is fixed by `ExtensionService`.
#[allow(clippy::ptr_arg)]
fn guest(
    state: &mut Vec<u8>,
    _environment: &mut dyn GuestEnvironment,
    invocation: OpaqueInvocation<'_>,
) -> Result<OpaqueResult, EnvironmentError> {
    let call = Invocation::decode(invocation)?.expect("typed Apple binding");
    assert_eq!(call.pc, PC);
    assert_eq!(call.next_pc, PC + 4);
    assert_eq!(call.instruction, Instruction::decode(call.word).unwrap());
    assert_eq!(
        invocation.descriptor.fidelity.coverage,
        SemanticCoverage::OpaqueDataflow
    );
    let expected_address = (call.instruction == Instruction::DcIncpa4k).then_some(PHYSICAL_PAGE);
    assert_eq!(
        Invocation::dc_incpa4k_address(invocation)?,
        expected_address
    );
    assert_eq!(state[1..], call.word.to_le_bytes());
    Ok(OpaqueResult {
        outputs: Vec::new(),
        effects: Some(Default::default()),
        fault: (state[0] != 0).then(|| EnvironmentError::architectural_fault(PROBE_FAULT)),
    })
}

fn execute(word: u32, feature: DecodeFeature, reply: Option<u8>) -> ReferenceExecution {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), PC, &context(Some(feature)))
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut services = State::default();
    if let Some(reply) = reply {
        let name = Instruction::decode(word).unwrap().binding_name();
        let mut state = vec![reply];
        state.extend(word.to_le_bytes());
        services.extensions.insert(
            (name.to_owned(), 0),
            ExtensionBinding {
                inputs: if word == DC_INCPA4K_X8 {
                    vec![32, 64, 64, 64]
                } else {
                    vec![32, 64, 64]
                },
                outputs: Vec::new(),
                max_mutations: 0,
                state,
                execute: guest,
            },
        );
    }
    let bindings = arm64::guest::Bindings::configured(128, 128, 0, 0, None).unwrap();
    let mut environment = ConcreteEnvironment::new()
        .with_arm64_bindings(bindings)
        .with_arm64_services(services);
    if word == DC_INCPA4K_X8 {
        environment
            .set_register(
                arm64::regmap::gpr(8, 64),
                BitVector::from_u64(PHYSICAL_PAGE, 64).unwrap(),
            )
            .unwrap();
    }
    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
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

fn check_bindings() {
    for (word, feature) in [
        (0x0020_0bff, ARM64_FEATURE_APPLE_WKDM),
        (0x0020_0ffe, ARM64_FEATURE_APPLE_WKDM),
        (0x0020_145f, ARM64_FEATURE_APPLE_AT_AS1ELX),
        (0x0020_1462, ARM64_FEATURE_APPLE_SDSB),
        (DC_INCPA4K_X8, ARM64_FEATURE_APPLE_DC_INCPA4K),
    ] {
        let bound = execute(word, feature, Some(0));
        assert!(
            matches!(bound.completion, Ok(ReferenceCompletion::Control(_))),
            "{bound:?}"
        );
        assert_eq!(bound.outcome.state_delta, Default::default());
        let reached = bound
            .outcome
            .events
            .iter()
            .filter(|event| {
                matches!(event,
                    ExecutionEvent::Opaque { descriptor, .. }
                    if descriptor.identity.name == Instruction::decode(word).unwrap().binding_name()
                )
            })
            .count();
        assert_eq!(reached, 1);
        if word == DC_INCPA4K_X8 {
            check_incpa4k_facets(&bound.outcome.events);
        }

        let faulting = execute(word, feature, Some(1));
        assert!(
            matches!(faulting.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit))
            if exit.kind == PROBE_FAULT)
        );
        assert_eq!(faulting.outcome.state_delta, Default::default());

        let unbound = execute(word, feature, None);
        assert!(unbound.completion.is_err(), "{unbound:?}");
        assert_eq!(unbound.outcome.state_delta, Default::default());
    }
    println!(
        "Verified five revision-0 routes, physical X8 capture, opaque cache facets, guest fault forwarding and unbound refusal"
    );
}

fn check_incpa4k_facets(events: &[ExecutionEvent]) {
    let [ExecutionEvent::RegisterRead { register, value }, ExecutionEvent::Opaque {
        descriptor,
        arguments,
        memory_trace,
        ..
    }] = events
    else {
        panic!("expected one X8 read followed by a cache maintenance service: {events:?}");
    };
    assert_eq!(*register, arm64::regmap::gpr(8, 64));
    assert_eq!(value.low_u64(), PHYSICAL_PAGE);
    assert_eq!(&arguments[3], value);
    assert_eq!(descriptor.inputs[3].role, OpaqueInputRole::Address);
    assert!(descriptor.registers.is_empty());
    assert!(descriptor.volatile);
    assert_eq!(descriptor.control, OpaqueControlBehavior::FallThrough);
    assert_eq!(descriptor.memory, OpaqueMemoryBehavior::Unknown);
    assert_eq!(descriptor.faults, OpaqueFaultBehavior::Unknown);
    let unresolved = ObservableFacets::EXTERNAL
        .union(ObservableFacets::ORDERING)
        .union(ObservableFacets::MEMORY)
        .union(ObservableFacets::FAULTS);
    assert!(descriptor.fidelity.facets.contains(unresolved));
    assert!(memory_trace.is_none());
}

fn main() {
    check_decode();
    check_bindings();
}
