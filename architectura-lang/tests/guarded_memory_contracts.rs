//! Contracted conditional accesses needed by Arm overlap NOP alternatives.
//! These tests cover the primitive; full guarded register commits are separate.
use architectura::arm64::{profile_of, regmap, A64, ARM64_MANIFEST};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, FaultInjectingEnvironment, NthMemoryFault,
    ReferenceCompletion, ReferenceEmitterConfig, ReferenceProgramInput, ReferenceTraceEvent,
};
use architectura_core::{
    AddrSpace, Atomicity, BinaryMode, EffectCertainty, FaultClass, FaultKind, FaultTrigger,
    FlowClass, GuardPolicy, InsnView, MemoryOrdering, MemoryPrivilegePolicy, MemoryVolatility,
    NoState, OperandView, ProgramMemoryOrdering, ResourceLimits, SemEntry,
};
use std::num::NonZeroUsize;

// The public reference VM consumes static micro-op slices. Keep these bounded
// fixtures alive for the test process, as the ARM64 source-parity gate does.
fn compile_source(path: &str, source: &str) -> &'static architectura_lang::CompiledUnit {
    Box::leak(Box::new(architectura_lang::compile(path, source).unwrap()))
}

struct EmptyInsn;
impl InsnView for EmptyInsn {
    fn operand_count(&self) -> usize {
        0
    }
    fn operand(&self, _: usize) -> OperandView {
        panic!("no decoded operands")
    }
    fn operand_width(&self) -> u16 {
        64
    }
    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }
    fn byte_len(&self) -> usize {
        4
    }
    fn address(&self) -> u64 {
        0x1000
    }
    fn next_address(&self) -> u64 {
        0x1004
    }
}
fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}
fn source(load: bool, width: u16, value: u64, predicate: u8, qualifier: &str) -> String {
    let body = if load {
        format!("let value = load_cond(address, predicate) : bits<{width}> {qualifier};\nlet wide = zext(value) : bits<64>;\nwrite reg X0 <- wide : bits<64>;")
    } else {
        format!("let value = const {value} : bits<{width}>;\nstore_cond(address, value, predicate) {qualifier};")
    };
    format!("language asem 1.0; module arm64.guarded_contract;\nregister X0 = physical 0 arch 1;\npattern TRANSFER {{\nlet address = const 16384 : bits<64>;\nlet predicate = const {predicate} : bits<1>;\n{body}\nfinish fallthrough;\n}}")
}
fn execute<E: architectura::reference::ReferenceEnvironment>(
    env: &mut E,
    program: &architectura_core::SemProgram,
) -> architectura::reference::ReferenceExecution {
    let mut state = NoState;
    execute_sem_program(
        env,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: &EmptyInsn,
            entry: &SemEntry::native("TRANSFER"),
        },
    )
}

#[test]
fn conditional_contracts_survive_compilation_packaging_rendering_and_effect_inference() {
    for (qualifier, ordering, privilege, volatile) in [
        (
            "ordered acquire",
            MemoryOrdering::Acquire,
            MemoryPrivilegePolicy::Current,
            false,
        ),
        (
            "ordered acquire_per_location",
            MemoryOrdering::AcquirePerLocation,
            MemoryPrivilegePolicy::Current,
            false,
        ),
        (
            "ordered release",
            MemoryOrdering::Release,
            MemoryPrivilegePolicy::Current,
            false,
        ),
        (
            "ordered acquire_limited_region",
            MemoryOrdering::AcquireLimitedRegion,
            MemoryPrivilegePolicy::Current,
            false,
        ),
        (
            "unprivileged volatile acquire",
            MemoryOrdering::Acquire,
            MemoryPrivilegePolicy::Unprivileged,
            true,
        ),
    ] {
        for load in [false, true] {
            let text = source(load, 64, 0x1234, 0, qualifier);
            let unit = compile_source("guarded.asem", &text);
            let program = unit.programs[0].program.as_program();
            let rust = architectura_lang::compile_to_rust("guarded.asem", &text).unwrap();
            assert!(rust.contains(if load {
                "LoadContractCond"
            } else {
                "StoreContractCond"
            }));
            assert!(rust.contains(&format!("MemoryOrdering::{ordering:?}")));
            let package = architectura_lang::package::build_package(unit);
            let wire = architectura_lang::package::encode(&package);
            let loaded =
                architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
            loaded[0]
                .program
                .verify_for_insn(&EmptyInsn, &SemEntry::native("TRANSFER"))
                .unwrap();
            assert!(wire.contains(if load {
                "LoadContractCond"
            } else {
                "StoreContractCond"
            }));
            let effects =
                architectura_core::infer_program_effects(&program, &SemEntry::native("TRANSFER"))
                    .unwrap();
            assert_eq!(effects.memory_effects.len(), 1);
            assert_eq!(
                effects.memory_effects[0].certainty,
                EffectCertainty::Conditional
            );
            assert_eq!(
                effects.memory_effects[0].ordering,
                ProgramMemoryOrdering::Explicit(ordering)
            );
            assert!(matches!(
                effects.memory_effects[0].atomicity,
                Atomicity::Atomic(_)
            ));
            let naming = architectura_lang::schematic::Naming::for_unit(unit);
            let schematic =
                architectura_lang::schematic::schematic(unit, &unit.programs[0], &naming);
            assert!(schematic.contains(&format!("{ordering:?}")), "{schematic}");
            assert!(schematic.contains(" if "), "{schematic}");
            let mut env = ConcreteEnvironment::new(); // no memory or atomic/permission adapter
            let execution = execute(&mut env, &program);
            assert!(
                matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                "{:?}",
                execution.completion
            );
            assert_eq!(
                execution.outcome.stats.memory_reads + execution.outcome.stats.memory_writes,
                0
            );
            let requests: Vec<_> = execution
                .trace
                .iter()
                .filter_map(|event| match event {
                    ReferenceTraceEvent::GuardedMemory { request, taken, .. } => {
                        assert!(!taken);
                        Some(request)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(requests.len(), 1);
            let request = requests[0];
            assert_eq!(request.ordering, ordering);
            assert_eq!(request.privilege, privilege);
            assert_eq!(
                request.volatility,
                if volatile {
                    MemoryVolatility::Volatile
                } else {
                    MemoryVolatility::NonVolatile
                }
            );
            assert!(matches!(request.atomicity, Atomicity::Atomic(_)));
            assert!(matches!(request.guard, GuardPolicy::Conditional { .. }));
        }
    }
}

#[test]
fn true_guards_transfer_exact_widths_and_false_guards_do_not_touch_memory() {
    for (width, value) in [
        (8, 0xa5_u64),
        (16, 0x1234),
        (32, 0x89ab_cdef),
        (64, 0x1234_5678_89ab_cdef),
    ] {
        for load in [false, true] {
            for predicate in [0, 1] {
                for qualifier in if load {
                    ["ordered acquire", "ordered acquire_per_location"]
                } else {
                    ["ordered release", "volatile release"]
                } {
                    let unit = compile_source(
                        "guarded.asem",
                        &source(load, width, value, predicate, qualifier),
                    );
                    let program = unit.programs[0].program.as_program();
                    let mut env = ConcreteEnvironment::new().with_sequential_atomic_accesses();
                    env.initialize_memory_bytes(AddrSpace::Data, &bits(0x3fff), &[0x55; 10])
                        .unwrap();
                    if load {
                        env.initialize_memory_bytes(
                            AddrSpace::Data,
                            &bits(0x4000),
                            &value.to_le_bytes()[..usize::from(width / 8)],
                        )
                        .unwrap();
                    }
                    let execution = execute(&mut env, &program);
                    assert!(
                        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                        "{:?}",
                        execution.completion
                    );
                    assert_eq!(
                        execution.outcome.stats.memory_reads
                            + execution.outcome.stats.memory_writes,
                        usize::from(predicate)
                    );
                    if load {
                        assert_eq!(
                            env.register(regmap::gpr(0, 64)),
                            Some(&bits(if predicate == 0 { 0 } else { value }))
                        );
                    } else {
                        for i in 0..width / 8 {
                            assert_eq!(
                                env.memory_byte(AddrSpace::Data, &bits(0x4000 + u64::from(i))),
                                Some(if predicate == 0 {
                                    0x55
                                } else {
                                    (value >> (8 * i)) as u8
                                })
                            );
                        }
                        assert_eq!(
                            execution.outcome.state_delta.memory.len(),
                            usize::from(predicate)
                        );
                        if predicate != 0 {
                            assert_eq!(
                                execution.outcome.state_delta.memory[0].request.ordering,
                                MemoryOrdering::Release
                            );
                        }
                    }
                    assert_eq!(env.memory_byte(AddrSpace::Data, &bits(0x3fff)), Some(0x55));
                    assert_eq!(
                        env.memory_byte(AddrSpace::Data, &bits(0x4000 + u64::from(width / 8))),
                        Some(0x55)
                    );
                }
            }
        }
    }
}

#[test]
fn guarded_atomic_faults_only_fire_for_true_predicates_and_precede_writes() {
    for load in [false, true] {
        for predicate in [0, 1] {
            let unit = compile_source(
                "fault.asem",
                &source(
                    load,
                    64,
                    0x1234,
                    predicate,
                    if load {
                        "ordered acquire_per_location"
                    } else {
                        "ordered release"
                    },
                ),
            );
            let program = unit.programs[0].program.as_program();
            let mut inner = ConcreteEnvironment::new().with_sequential_atomic_accesses();
            inner
                .set_register(regmap::gpr(0, 64), bits(u64::MAX))
                .unwrap();
            let fault = FaultKind::new("test.page", FaultTrigger::Page, FaultClass::Fault);
            let mut env = FaultInjectingEnvironment::new(
                inner,
                if load {
                    NthMemoryFault::loads(NonZeroUsize::new(1).unwrap(), fault)
                } else {
                    NthMemoryFault::stores(NonZeroUsize::new(1).unwrap(), fault)
                },
            );
            let execution = execute(&mut env, &program);
            assert_eq!(
                execution.outcome.stats.memory_reads + execution.outcome.stats.memory_writes,
                0
            );
            assert!(execution.outcome.state_delta.memory.is_empty());
            if predicate == 0 {
                assert!(matches!(
                    execution.completion,
                    Ok(ReferenceCompletion::Control(_))
                ));
                assert!(!execution
                    .trace
                    .iter()
                    .any(|event| matches!(event, ReferenceTraceEvent::MemoryFault { .. })));
            } else {
                assert!(
                    matches!(
                        execution.completion,
                        Ok(ReferenceCompletion::ArchitecturalExit(_))
                    ),
                    "{:?}",
                    execution.completion
                );
                assert!(execution.outcome.state_delta.registers.is_empty());
                assert!(execution.trace.iter().any(|event| matches!(
                    event,
                    ReferenceTraceEvent::MemoryFault { ordinal: 1, .. }
                )));
            }
        }
    }
}

#[test]
fn contracted_guards_require_a_defined_one_bit_predicate() {
    for load in [false, true] {
        let source = source(load, 64, 1, 0, "ordered acquire");
        assert!(architectura_lang::compile(
            "bad.asem",
            &source.replace(
                "predicate = const 0 : bits<1>",
                "predicate = const 0 : bits<8>"
            )
        )
        .is_err());
        assert!(architectura_lang::compile(
            "bad.asem",
            &source.replace("let predicate = const 0 : bits<1>;", "")
        )
        .is_err());
        assert!(architectura_lang::compile(
            "bad.asem",
            &source.replace("ordered acquire", "ordered")
        )
        .is_err());
    }
}
