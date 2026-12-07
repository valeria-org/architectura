//! A64 single-register writeback overlap, through decode and checked lift.

use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::{self, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FaultInjectingEnvironment,
    FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment, NthMemoryFault,
    OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceExecution, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, BinaryMode, ChoiceContext, ChoiceKey, ChoiceKind, ChoiceScope, ChoiceSpec,
    DecodeContext, Decoder, EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView,
    LiftCtx, MemoryAccessRequest, NoDecodeState, NoState, RegisterDesc, RegisterWritePolicy,
    ResourceLimits,
};
use std::num::NonZeroUsize;

const BASE: u64 = 0x4041_0000;
const DATA: [u8; 8] = [0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87];
const UNKNOWN: u64 = 0x9876_5432_10fe_dcba;

fn bits(value: u64, width: u16) -> BitVector {
    BitVector::from_u64(value, width).unwrap()
}

struct OverlapEnvironment {
    state: ConcreteEnvironment,
    key: ChoiceKey,
    selection: u64,
    arbitrary: u64,
    selectors: usize,
}

impl OverlapEnvironment {
    fn new(key: ChoiceKey, selection: u64, arbitrary: u64) -> Self {
        let mut state = ConcreteEnvironment::new();
        for width in [32, 64] {
            state
                .set_register(regmap::gpr(0, width), bits(BASE, width))
                .unwrap();
        }
        state
            .initialize_memory_bytes(AddrSpace::Data, &bits(BASE, 64), &DATA)
            .unwrap();
        state
            .initialize_memory_bytes(AddrSpace::Data, &bits(BASE + 8, 64), &[0xa5; 8])
            .unwrap();
        Self {
            state,
            key,
            selection,
            arbitrary,
            selectors: 0,
        }
    }

    fn base(&self) -> u64 {
        self.state.register(regmap::gpr(0, 64)).unwrap().low_u64()
    }
}

impl ChoiceEnvironment for OverlapEnvironment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let request = spec.request;
        if request.kind == ChoiceKind::ConstrainedUnpredictable {
            assert_eq!(request.correlation, Some(self.key));
            assert_eq!(request.scope, ChoiceScope::InstructionExecution);
            assert_eq!(request.bits, 2);
            self.selectors += 1;
            Ok(bits(self.selection, 2))
        } else {
            assert_eq!(request.kind, ChoiceKind::Unspecified);
            assert_eq!(request.scope, ChoiceScope::ProducedValue);
            Ok(bits(
                self.arbitrary & (u64::MAX >> (64 - request.bits)),
                request.bits,
            ))
        }
    }
}

impl RegisterEnvironment for OverlapEnvironment {
    fn read_register(&mut self, reg: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.state.read_register(reg)
    }

    fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.write_register(reg, value, policy)
    }
}

impl MemoryEnvironment for OverlapEnvironment {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.load_memory(address, request)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.store_memory(address, value, request)
    }
}

impl FloatingPointEnvironment for OverlapEnvironment {
    fn evaluate_fp(&mut self, _: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        panic!("integer transfer has no floating-point evaluation")
    }
}

impl OpaqueEnvironment for OverlapEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        assert_eq!(
            invocation.descriptor.identity.name,
            "aarch64.memory.address"
        );
        let result = self.state.invoke_opaque_with_effects(invocation)?;
        match result.fault {
            Some(fault) => Err(fault),
            None => Ok(result.outputs),
        }
    }
}

fn execute<E: architectura::reference::ReferenceEnvironment>(
    environment: &mut E,
    word: u32,
) -> ReferenceExecution {
    let lscp = arm64::guest::lscp_word(word).map(|_| arm64::ARM64_FEATURE_LSCP);
    let features = EnabledFeatures::try_from_iter(lscp, &ResourceLimits::STANDARD).unwrap();
    let decode = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(environment, ReferenceEmitterConfig::default());
    let lifted = arm64::lift_checked(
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
    emitter.finish_vm(lifted)
}

fn check_exit(execution: &ReferenceExecution, selection: u64) {
    if selection == 2 {
        assert!(matches!(
            &execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit))
                if exit.kind == programs::AARCH64_UNDEFINED_INSTRUCTION
        ));
    } else {
        assert!(
            matches!(&execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            execution.completion
        );
    }
}

#[cfg(feature = "arm64-guest")]
#[test]
fn stlp_retains_the_ordered_pair_policy_in_both_guest_byte_orders() {
    use architectura::arm64::guest::{Bindings, FEATURE_NAMES};
    use architectura::arm64::pair_memory::{PairMemoryPolicy, ScaGranule, LSCP_PAIR};
    use architectura::reference::aarch64_guest::MemoryPolicy;
    use architectura_core::{Atomicity, MemoryEndian, MemoryOrdering};
    use std::num::NonZeroU64;

    let lscp = 1u64
        << FEATURE_NAMES
            .iter()
            .position(|name| *name == "LSCP")
            .unwrap();
    for (granule, writes) in [
        (ScaGranule::NoLse2, 2),
        (ScaGranule::Bytes(NonZeroU64::new(16).unwrap()), 1),
    ] {
        for endian in [MemoryEndian::Little, MemoryEndian::Big] {
            let mut env = ConcreteEnvironment::new()
                .with_arm64_bindings(Bindings::configured(128, 128, lscp, 0, None).unwrap())
                .with_arm64_pair_memory(PairMemoryPolicy {
                    granule,
                    ..PairMemoryPolicy::FLAT_BASELINE
                })
                .with_arm64_memory(MemoryPolicy {
                    endian,
                    enforce_sp_alignment: false,
                    enforce_zt_alignment: false,
                    address_mask: u64::MAX,
                    mops: None,
                })
                .unwrap();
            env.set_register(regmap::gpr(0, 64), bits(BASE, 64))
                .unwrap();
            env.set_register(regmap::gpr(1, 64), bits(UNKNOWN, 64))
                .unwrap();
            let execution = execute(&mut env, 0xd901_5800); // STLP X0, X1, [X0]
            check_exit(&execution, 0);
            let stores = &execution.outcome.state_delta.memory;
            assert_eq!(stores.len(), writes);
            for store in stores {
                assert_eq!(store.request.ordering, MemoryOrdering::Release);
                assert_eq!(store.request.endian, endian);
                assert_eq!(
                    store.request.atomicity,
                    Atomicity::GuestDefined {
                        policy: LSCP_PAIR,
                        group: None,
                    }
                );
            }
            let bytes = |value: u64| match endian {
                MemoryEndian::Little => value.to_le_bytes(),
                _ => value.to_be_bytes(),
            };
            for (offset, expected) in [bytes(BASE), bytes(UNKNOWN)]
                .concat()
                .into_iter()
                .enumerate()
            {
                assert_eq!(
                    env.memory_byte(AddrSpace::Data, &bits(BASE + offset as u64, 64)),
                    Some(expected)
                );
            }
        }
    }
}

// Same encodings as the standalone QEMU probe. The values here are the
// architecture's WBSUPPRESS results, including the upper half of Wt writes.
const LOADS: [(u32, u64); 9] = [
    (0xf840_0c00, 0x8786_8584_8382_8180), // LDR X0, [X0, #0]!
    (0xb840_8400, 0x8382_8180),           // LDR W0, [X0], #8
    (0x3840_1c00, 0x81),                  // LDRB W0, [X0, #1]!
    (0x7840_8400, 0x8180),                // LDRH W0, [X0], #8
    (0x3880_1c00, 0xffff_ffff_ffff_ff81), // LDRSB X0, [X0, #1]!
    (0x38c0_8400, 0xffff_ff80),           // LDRSB W0, [X0], #8
    (0x7880_8400, 0xffff_ffff_ffff_8180), // LDRSH X0, [X0], #8
    (0x78c0_2c00, 0xffff_8382),           // LDRSH W0, [X0, #2]!
    (0xb880_4c00, 0xffff_ffff_8786_8584), // LDRSW X0, [X0, #4]!
];

#[test]
fn aliased_loads_preserve_the_access_and_select_the_full_base_result() {
    for (word, loaded) in LOADS {
        for (selection, expected) in [(0, loaded), (1, UNKNOWN), (2, BASE), (3, BASE)] {
            let mut env =
                OverlapEnvironment::new(programs::LDR_OVERLAP_CHOICE_KEY, selection, UNKNOWN);
            let execution = execute(&mut env, word);
            check_exit(&execution, selection);
            assert_eq!(env.selectors, 1, "{word:08x}");
            assert_eq!(env.base(), expected, "{word:08x}, choice {selection}");
            assert_eq!(
                execution.outcome.stats.memory_reads,
                usize::from(selection < 2)
            );
        }
    }
}

const STORES: [(u32, usize, usize); 4] = [
    (0xf800_8c00, 8, 8), // STR X0, [X0, #8]!
    (0xb800_8400, 0, 4), // STR W0, [X0], #8
    (0x3800_8c00, 8, 1), // STRB W0, [X0, #8]!
    (0x7800_8400, 0, 2), // STRH W0, [X0], #8
];

#[test]
fn aliased_stores_use_the_original_source_or_exact_width_unknown_before_writeback() {
    for (word, offset, length) in STORES {
        for selection in 0..4 {
            let mut env =
                OverlapEnvironment::new(programs::STR_OVERLAP_CHOICE_KEY, selection, UNKNOWN);
            let execution = execute(&mut env, word);
            check_exit(&execution, selection);
            assert_eq!(env.selectors, 1, "{word:08x}");
            assert_eq!(env.base(), BASE + if selection < 2 { 8 } else { 0 });
            assert_eq!(
                execution.outcome.stats.memory_writes,
                usize::from(selection < 2)
            );
            let mut expected = [0xa5; 16];
            expected[..8].copy_from_slice(&DATA);
            if selection < 2 {
                let source = if selection == 0 { BASE } else { UNKNOWN };
                expected[offset..offset + length].copy_from_slice(&source.to_le_bytes()[..length]);
            }
            for (index, byte) in expected.into_iter().enumerate() {
                assert_eq!(
                    env.state
                        .memory_byte(AddrSpace::Data, &bits(BASE + index as u64, 64)),
                    Some(byte),
                    "{word:08x}, choice {selection}, byte {index}"
                );
            }
        }
    }
}

#[test]
fn memory_fault_precedes_the_unknown_base_or_store_writeback() {
    let page = FaultKind::new("probe.data_abort", FaultTrigger::Page, FaultClass::Fault);
    for (word, key, access) in [
        (
            LOADS[0].0,
            programs::LDR_OVERLAP_CHOICE_KEY,
            NthMemoryFault::loads(NonZeroUsize::MIN, page),
        ),
        (
            STORES[0].0,
            programs::STR_OVERLAP_CHOICE_KEY,
            NthMemoryFault::stores(NonZeroUsize::MIN, page),
        ),
    ] {
        let inner = OverlapEnvironment::new(key, 1, UNKNOWN);
        let mut env = FaultInjectingEnvironment::new(inner, access);
        let execution = execute(&mut env, word);
        assert!(matches!(
            execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == page
        ));
        let inner = env.into_inner();
        assert_eq!(inner.base(), BASE);
        assert_eq!(
            inner
                .state
                .memory_byte(AddrSpace::Data, &bits(BASE + 8, 64)),
            Some(0xa5)
        );
    }
}

#[test]
fn no_writeback_and_disjoint_registers_do_not_select_an_overlap() {
    let mut env = OverlapEnvironment::new(programs::LDR_OVERLAP_CHOICE_KEY, 3, UNKNOWN);
    let sp = regmap::gpr(regmap::SP, 64);
    env.state.set_register(sp, bits(BASE, 64)).unwrap();
    let execution = execute(&mut env, 0xf840_87ff); // LDR XZR, [SP], #8
    check_exit(&execution, 0);
    assert_eq!(env.state.register(sp), Some(&bits(BASE + 8, 64)));
    let execution = execute(&mut env, 0xf840_8401); // LDR X1, [X0], #8
    check_exit(&execution, 0);
    assert_eq!(env.base(), BASE + 8);
    let execution = execute(&mut env, 0xf940_0000); // LDR X0, [X0]
    check_exit(&execution, 0);
    assert_eq!(env.base(), 0xa5a5_a5a5_a5a5_a5a5);
    assert_eq!(env.selectors, 0);
}
