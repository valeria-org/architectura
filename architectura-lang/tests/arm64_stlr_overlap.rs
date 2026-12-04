//! Independent byte/state oracles for every STLR/LDAPR RCpc3 overlap alternative,
//! exercised on real decoded words through live, authored and RTL programs.
use architectura::arm64::{
    decode::{Farm64Decoder, FarmInsn},
    profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::ir::{Fragment, OptimizeConfig, RtlEmitter};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FaultInjectingEnvironment,
    FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment, NthMemoryFault,
    OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceEnvironment, ReferenceExecution, RegisterEnvironment,
};
use architectura_core::{
    vm, AddrSpace, BinaryMode, ChoiceContext, ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceScope,
    ChoiceSpec, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FaultClass, FaultKind,
    FaultTrigger, InsnView, IrEmitter, LiftCtx, MemoryAccessRequest, MemoryOrdering, NoDecodeState,
    NoState, RegisterDesc, RegisterWritePolicy, ResourceLimits, SemEntry, SemProgram,
};
use std::{num::NonZeroUsize, sync::OnceLock};

struct Environment {
    concrete: ConcreteEnvironment,
    selection: u64,
    arbitrary: u64,
    selectors: usize,
    key: ChoiceKey,
}
fn bits(value: u64, width: u16) -> BitVector {
    BitVector::from_u64(value, width).unwrap()
}
impl Environment {
    fn new(selection: u64, arbitrary: u64) -> Self {
        let mut concrete = ConcreteEnvironment::new().with_sequential_atomic_accesses();
        for cid in 0..=31 {
            concrete
                .set_register(regmap::gpr(cid, 64), bits(0x4000, 64))
                .unwrap();
            concrete
                .set_register(regmap::gpr(cid, 32), bits(0x4000, 32))
                .unwrap();
        }
        concrete
            .initialize_memory_bytes(AddrSpace::Data, &bits(0x3ff0, 64), &[0xa5; 32])
            .unwrap();
        Self {
            concrete,
            selection,
            arbitrary,
            selectors: 0,
            key: programs::STLR_OVERLAP_CHOICE_KEY,
        }
    }
}
impl RegisterEnvironment for Environment {
    fn read_register(&mut self, reg: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.concrete.read_register(reg)
    }
    fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.write_register(reg, value, policy)
    }
}
impl MemoryEnvironment for Environment {
    fn preflight_guest_atomicity(
        &self,
        policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        self.concrete.preflight_guest_atomicity(policy)
    }

    fn load_memory(
        &mut self,
        addr: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        assert_eq!(request.ordering, MemoryOrdering::AcquirePerLocation);
        self.concrete.load_memory(addr, request)
    }
    fn store_memory(
        &mut self,
        addr: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        assert_eq!(request.ordering, MemoryOrdering::Release);
        self.concrete.store_memory(addr, value, request)
    }
}
impl ChoiceEnvironment for Environment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let request = spec.request;
        assert!(matches!(request.domain, ChoiceDomain::Any));
        let value = if request.kind == ChoiceKind::ConstrainedUnpredictable {
            assert_eq!(request.bits, 2);
            assert_eq!(request.scope, ChoiceScope::InstructionExecution);
            assert_eq!(request.correlation, Some(self.key));
            self.selectors += 1;
            self.selection
        } else {
            assert_eq!(request.kind, ChoiceKind::Unspecified);
            assert_eq!(request.scope, ChoiceScope::ProducedValue);
            assert_eq!(request.correlation, None);
            self.arbitrary
                & if request.bits == 64 {
                    u64::MAX
                } else {
                    u64::from(u32::MAX)
                }
        };
        Ok(bits(value, request.bits))
    }
}
impl OpaqueEnvironment for Environment {
    fn invoke_opaque(
        &mut self,
        _: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        panic!("RCpc3 overlap is an explicit transfer and fault relation")
    }
}
impl FloatingPointEnvironment for Environment {
    fn evaluate_fp(&mut self, _: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        panic!("RCpc3 overlap has no FP operation")
    }
}

fn decoded(width: u16, base: u32, data: u32, pre_index: bool) -> FarmInsn {
    let word = if pre_index { 0x1980_0800 } else { 0x089f_fc00 }
        | (if width == 64 { 3 } else { 2 }) << 30
        | base << 5
        | data;
    decoded_word(word)
}
fn decoded_ldapr(width: u16, base: u32, data: u32, post_index: bool) -> FarmInsn {
    let word = if post_index { 0x19c0_0800 } else { 0x38bf_c000 }
        | (if width == 64 { 3 } else { 2 }) << 30
        | base << 5
        | data;
    decoded_word(word)
}
fn decoded_word(word: u32) -> FarmInsn {
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|id| DecodeFeature(id as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context)
        .unwrap()
        .instruction
}
fn authored() -> &'static SemProgram {
    static PROGRAM: OnceLock<SemProgram> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let unit = Box::leak(Box::new(
            architectura_lang::compile_with_loader(
                "ordered_memory.asem",
                include_str!("../../architectura/semantics/arm64/ordered_memory.asem"),
                &architectura_lang::RegisterEnv::new(),
                &architectura_lang::FileLoader::new(
                    "ordered_memory.asem",
                    std::path::Path::new(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../architectura/semantics/arm64/ordered_memory.asem"
                    )),
                ),
            )
            .unwrap_or_else(|d| panic!("{}", d.render())),
        ));
        unit.programs
            .iter()
            .find(|program| program.route == "STLR")
            .unwrap()
            .program
            .as_program()
    })
}
fn authored_ldapr() -> &'static SemProgram {
    static PROGRAM: OnceLock<SemProgram> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let unit = Box::leak(Box::new(
            architectura_lang::compile_with_loader(
                "rcpc_memory.asem",
                include_str!("../../architectura/semantics/arm64/rcpc_memory.asem"),
                &architectura_lang::RegisterEnv::new(),
                &architectura_lang::FileLoader::new(
                    "rcpc_memory.asem",
                    std::path::Path::new(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../architectura/semantics/arm64/rcpc_memory.asem"
                    )),
                ),
            )
            .unwrap_or_else(|d| panic!("{}", d.render())),
        ));
        unit.programs
            .iter()
            .find(|program| program.route == "LDAPR")
            .unwrap()
            .program
            .as_program()
    })
}
fn entry(insn: &FarmInsn) -> &'static SemEntry {
    let entry = &ARM64_SEMANTICS[usize::from(
        architectura::arm64::decode::sem_index(insn.instruction())
            .unwrap()
            .get(),
    )];
    assert!(matches!(entry.mnemonic, "STLR" | "LDAPR"));
    entry
}
fn run<E: IrEmitter>(
    emitter: &mut E,
    insn: &FarmInsn,
    program: &SemProgram,
) -> architectura_core::SemanticControl<E::Value> {
    vm::run(
        program,
        &mut LiftCtx {
            emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        insn,
        entry(insn),
    )
    .unwrap()
}
fn capture(insn: &FarmInsn, program: &SemProgram) -> Fragment {
    let mut emitter = RtlEmitter::new();
    let control = run(&mut emitter, insn, program);
    let mut fragment = emitter.finish(control);
    fragment.optimize(OptimizeConfig::default()).unwrap();
    fragment
}
fn execute<E: ReferenceEnvironment>(
    env: &mut E,
    insn: &FarmInsn,
    program: &SemProgram,
    replay: bool,
) -> ReferenceExecution {
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let control = if replay {
        capture(insn, program)
            .replay_with_values(&mut emitter)
            .unwrap()
            .into_control()
    } else {
        run(&mut emitter, insn, program)
    };
    emitter.finish_vm(Ok(control))
}

#[test]
fn all_overlap_outcomes_match_independent_byte_and_state_oracles() {
    for width in [32, 64] {
        for cid in [0, 5, 30] {
            let insn = decoded(width, cid, cid, true);
            for selection in 0..4 {
                for arbitrary in [0, 0xfeed_face_7654_3210, u64::MAX] {
                    for program in [&programs::STLR, authored()] {
                        for replay in [false, true] {
                            let mut env = Environment::new(selection, arbitrary);
                            let result = execute(&mut env, &insn, program, replay);
                            if selection == 2 {
                                assert!(
                                    matches!(result.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit))
                                    if exit.kind.trigger == FaultTrigger::Undefined && exit.kind.class == FaultClass::Fault),
                                    "{:?}",
                                    result.completion
                                );
                            } else {
                                assert!(
                                    matches!(
                                        result.completion,
                                        Ok(ReferenceCompletion::Control(_))
                                    ),
                                    "{:?}",
                                    result.completion
                                );
                            }
                            let taken = selection < 2;
                            assert_eq!(env.selectors, 1);
                            assert_eq!(result.outcome.stats.memory_writes, usize::from(taken));
                            assert_eq!(result.outcome.stats.memory_reads, 0);
                            assert_eq!(
                                result.outcome.state_delta.registers.len(),
                                usize::from(taken)
                            );
                            assert_eq!(result.outcome.state_delta.memory.len(), usize::from(taken));
                            let address = 0x4000 - u64::from(width / 8);
                            assert_eq!(
                                env.concrete.register(regmap::gpr(cid, 64)),
                                Some(&bits(if taken { address } else { 0x4000 }, 64))
                            );
                            let data = if selection == 1 { arbitrary } else { 0x4000 };
                            for i in 0..32u64 {
                                let byte_address = 0x3ff0 + i;
                                let expected =
                                    if taken && byte_address >= address && byte_address < 0x4000 {
                                        data.to_le_bytes()[(byte_address - address) as usize]
                                    } else {
                                        0xa5
                                    };
                                assert_eq!(
                                    env.concrete
                                        .memory_byte(AddrSpace::Data, &bits(byte_address, 64)),
                                    Some(expected)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn faults_precede_writeback_and_nop_does_not_consume_the_store_fault_ordinal() {
    let page = FaultKind::new("test.stlr.page", FaultTrigger::Page, FaultClass::Fault);
    for width in [32, 64] {
        for selection in 0..4 {
            for program in [&programs::STLR, authored()] {
                for replay in [false, true] {
                    let overlap = decoded(width, 0, 0, true);
                    let mut env = FaultInjectingEnvironment::new(
                        Environment::new(selection, u64::MAX),
                        NthMemoryFault::stores(NonZeroUsize::new(1).unwrap(), page),
                    );
                    let result = execute(&mut env, &overlap, program, replay);
                    assert!(result.outcome.state_delta.registers.is_empty());
                    assert!(result.outcome.state_delta.memory.is_empty());
                    assert_eq!(
                        env.inner().concrete.register(regmap::gpr(0, 64)),
                        Some(&bits(0x4000, 64))
                    );
                    if selection == 3 {
                        assert!(matches!(
                            result.completion,
                            Ok(ReferenceCompletion::Control(_))
                        ));
                        let following =
                            execute(&mut env, &decoded(width, 1, 0, false), program, replay);
                        assert!(
                            matches!(following.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == page)
                        );
                    } else {
                        assert!(
                            matches!(result.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit))
                            if exit.kind == if selection == 2 { programs::STLR_OVERLAP_UNDEFINED } else { page })
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn decoder_register_matrix_emits_choices_only_for_pre_index_gpr_overlap() {
    for width in [32, 64] {
        for pre_index in [false, true] {
            for base in 0..32 {
                for data in 0..32 {
                    let insn = decoded(width, base, data, pre_index);
                    let fragment = capture(&insn, &programs::STLR);
                    let choice_count = fragment
                        .nodes
                        .iter()
                        .filter(|node| matches!(node, architectura::ir::Node::Choice { .. }))
                        .count();
                    assert_eq!(
                        choice_count,
                        if pre_index && base == data && base != 31 {
                            2
                        } else {
                            0
                        }
                    );
                }
            }
        }
    }
}

const LDAPR_BASE: u64 = 0x1234_5678_0000_4000;
const LDAPR_DATA: u64 = 0xfedc_ba98_7654_3210;

fn ldap_environment(selection: u64, arbitrary: u64) -> Environment {
    let mut env = Environment::new(selection, arbitrary);
    env.key = programs::LDAPR_OVERLAP_CHOICE_KEY;
    for cid in 0..=31 {
        env.concrete
            .set_register(regmap::gpr(cid, 64), bits(LDAPR_BASE, 64))
            .unwrap();
    }
    env.concrete
        .initialize_memory_bytes(AddrSpace::Data, &bits(LDAPR_BASE - 8, 64), &[0xa5; 24])
        .unwrap();
    env.concrete
        .initialize_memory_bytes(
            AddrSpace::Data,
            &bits(LDAPR_BASE, 64),
            &LDAPR_DATA.to_le_bytes(),
        )
        .unwrap();
    env
}

#[test]
fn ldap_overlap_outcomes_preserve_load_fault_order_and_full_64_bit_unknown_base() {
    for width in [32, 64] {
        for cid in [0, 5, 30] {
            let insn = decoded_ldapr(width, cid, cid, true);
            for selection in 0..4 {
                for arbitrary in [0, 0xfeed_face_7654_3210, u64::MAX] {
                    for program in [&programs::LDAPR, authored_ldapr()] {
                        for replay in [false, true] {
                            let mut env = ldap_environment(selection, arbitrary);
                            let result = execute(&mut env, &insn, program, replay);
                            if selection == 2 {
                                assert!(
                                    matches!(result.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == programs::LDAPR_OVERLAP_UNDEFINED),
                                    "{:?}",
                                    result.completion
                                );
                            } else {
                                assert!(
                                    matches!(
                                        result.completion,
                                        Ok(ReferenceCompletion::Control(_))
                                    ),
                                    "{:?}",
                                    result.completion
                                );
                            }
                            let taken = selection < 2;
                            assert_eq!(env.selectors, 1);
                            assert_eq!(result.outcome.stats.memory_reads, usize::from(taken));
                            assert_eq!(result.outcome.stats.memory_writes, 0);
                            assert!(result.outcome.state_delta.memory.is_empty());
                            assert_eq!(
                                result.outcome.state_delta.registers.len(),
                                if taken {
                                    1 + usize::from(selection == 1)
                                } else {
                                    0
                                }
                            );
                            let loaded = LDAPR_DATA
                                & if width == 64 {
                                    u64::MAX
                                } else {
                                    u64::from(u32::MAX)
                                };
                            let expected = match selection {
                                0 => loaded,
                                1 => arbitrary,
                                _ => LDAPR_BASE,
                            };
                            for register in 0..=31 {
                                assert_eq!(
                                    env.concrete.register(regmap::gpr(register, 64)),
                                    Some(&bits(
                                        if register == cid {
                                            expected
                                        } else {
                                            LDAPR_BASE
                                        },
                                        64
                                    ))
                                );
                            }
                            for i in 0..24u64 {
                                let expected = if (8..16).contains(&i) {
                                    LDAPR_DATA.to_le_bytes()[(i - 8) as usize]
                                } else {
                                    0xa5
                                };
                                assert_eq!(
                                    env.concrete.memory_byte(
                                        AddrSpace::Data,
                                        &bits(LDAPR_BASE - 8 + i, 64)
                                    ),
                                    Some(expected)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn ldap_faults_precede_both_commits_and_nop_keeps_the_first_load_fault_pending() {
    let page = FaultKind::new("test.ldapr.page", FaultTrigger::Page, FaultClass::Fault);
    for width in [32, 64] {
        for selection in 0..4 {
            for program in [&programs::LDAPR, authored_ldapr()] {
                for replay in [false, true] {
                    let mut env = FaultInjectingEnvironment::new(
                        ldap_environment(selection, u64::MAX),
                        NthMemoryFault::loads(NonZeroUsize::new(1).unwrap(), page),
                    );
                    let result =
                        execute(&mut env, &decoded_ldapr(width, 0, 0, true), program, replay);
                    assert!(result.outcome.state_delta.registers.is_empty());
                    assert!(result.outcome.state_delta.memory.is_empty());
                    assert_eq!(
                        env.inner().concrete.register(regmap::gpr(0, 64)),
                        Some(&bits(LDAPR_BASE, 64))
                    );
                    if selection == 3 {
                        assert!(matches!(
                            result.completion,
                            Ok(ReferenceCompletion::Control(_))
                        ));
                        let following = execute(
                            &mut env,
                            &decoded_ldapr(width, 1, 0, false),
                            program,
                            replay,
                        );
                        assert!(
                            matches!(following.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == page)
                        );
                    } else {
                        assert!(
                            matches!(result.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == if selection == 2 { programs::LDAPR_OVERLAP_UNDEFINED } else { page })
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn ldap_decoder_matrix_emits_choices_only_for_post_index_gpr_overlap() {
    for width in [32, 64] {
        for post_index in [false, true] {
            for base in 0..32 {
                for data in 0..32 {
                    let insn = decoded_ldapr(width, base, data, post_index);
                    let fragment = capture(&insn, &programs::LDAPR);
                    let choice_count = fragment
                        .nodes
                        .iter()
                        .filter(|node| matches!(node, architectura::ir::Node::Choice { .. }))
                        .count();
                    assert_eq!(
                        choice_count,
                        if post_index && base == data && base != 31 {
                            2
                        } else {
                            0
                        }
                    );
                }
            }
        }
    }
}

#[test]
fn overlap_sources_preserve_choice_and_guard_contracts_in_portable_packages() {
    for (name, text, route, load) in [
        (
            "ordered_memory.asem",
            include_str!("../../architectura/semantics/arm64/ordered_memory.asem"),
            "STLR",
            false,
        ),
        (
            "rcpc_memory.asem",
            include_str!("../../architectura/semantics/arm64/rcpc_memory.asem"),
            "LDAPR",
            true,
        ),
    ] {
        let unit = architectura_lang::compile_with_loader(
            name,
            text,
            &architectura_lang::RegisterEnv::new(),
            &architectura_lang::FileLoader::new(
                name,
                &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../architectura/semantics/arm64")
                    .join(name),
            ),
        )
        .unwrap_or_else(|d| panic!("{}", d.render()));
        let package = architectura_lang::package::build_package(&unit);
        let wire = architectura_lang::package::encode(&package);
        let loaded =
            architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
        let program = &loaded.iter().find(|p| p.route == route).unwrap().program;
        for width in [32, 64] {
            for indexed in [false, true] {
                for (base, data) in [(0, 0), (5, 5), (31, 31), (0, 1), (31, 0), (0, 31)] {
                    let insn = if load {
                        decoded_ldapr(width, base, data, indexed)
                    } else {
                        decoded(width, base, data, indexed)
                    };
                    let report = program.verify_for_insn(&insn, entry(&insn)).unwrap();
                    let overlap = indexed && base == data && base != 31;
                    assert_eq!(report.requires_guarded_register_writes, overlap);
                    assert_eq!(report.requires_guarded_faults, overlap);
                }
            }
        }
        let rust = architectura_lang::compile_to_rust_with_loader(
            name,
            text,
            &architectura_lang::FileLoader::new(
                name,
                &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../architectura/semantics/arm64")
                    .join(name),
            ),
        )
        .unwrap();
        assert!(rust.contains("Choice"));
        assert!(rust.contains("TrapIf"));
        if load {
            assert!(rust.contains("LoadContractCond"));
            assert!(rust.contains("WriteRegCond"));
        } else {
            assert!(rust.contains("StoreContractCond"));
            assert!(rust.contains("ApplyWritebackCond"));
        }
    }
}
