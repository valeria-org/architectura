//! Independent value and fault checks for the register side of overlap NOPs.
use architectura::arm64::{profile_of, regmap, A64, ARM64_MANIFEST};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, FaultInjectingEnvironment, NthMemoryFault,
    ReferenceCompletion, ReferenceEmitterConfig, ReferenceProgramInput, ReferenceTraceEvent,
};
use architectura_core::{
    BinaryMode, FaultClass, FaultKind, FaultTrigger, FlowClass, InsnView, MemoryView, NoState,
    OperandView, RegisterDesc, ResourceLimits, SemEntry, Writeback,
};
use std::num::NonZeroUsize;

struct TestInsn {
    width: u16,
    writeback: Writeback,
}
impl InsnView for TestInsn {
    fn operand_count(&self) -> usize {
        2
    }
    fn operand(&self, index: usize) -> OperandView {
        match index {
            0 => OperandView::Register(reg(0, self.width)),
            1 => {
                let mut memory = MemoryView::base(reg(1, 64), self.width);
                memory.displacement = -8;
                memory.writeback = self.writeback;
                OperandView::Memory(memory)
            }
            _ => panic!("two operands"),
        }
    }
    fn operand_width(&self) -> u16 {
        self.width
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
fn reg(index: u32, width: u16) -> RegisterDesc {
    RegisterDesc::physical(index, regmap::ARCH, width)
}
fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}
fn source(predicate: u8, width: u16, body: &str) -> String {
    format!("language asem 1.0; module arm64.guarded_commit;\nregister X0 = physical 0 arch 1;\npattern TRANSFER {{\nlet predicate = const {predicate} : bits<1>;\nlet value = const 305419896 : bits<{width}>;\n{body}\nfinish fallthrough;\n}}")
}
fn compile(text: &str) -> &'static architectura_lang::CompiledUnit {
    // The public reference VM requires static micro-op slices; bounded fixtures.
    Box::leak(Box::new(
        architectura_lang::compile("guarded-commit.asem", text).unwrap(),
    ))
}
fn execute<E: architectura::reference::ReferenceEnvironment>(
    env: &mut E,
    insn: &TestInsn,
    unit: &'static architectura_lang::CompiledUnit,
) -> architectura::reference::ReferenceExecution {
    let mut state = NoState;
    execute_sem_program(
        env,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: &unit.programs[0].program.as_program(),
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn,
            entry: &SemEntry::native("TRANSFER"),
        },
    )
}
fn environment() -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new();
    env.set_register(reg(0, 64), bits(0xfedc_ba98_7654_3210))
        .unwrap();
    env.set_register(reg(1, 64), bits(0x4000)).unwrap();
    env
}

#[test]
fn false_register_guards_preserve_parent_and_report_no_mutation() {
    for width in [32, 64] {
        for predicate in [0, 1] {
            let extension = if width == 32 {
                "zero_extend"
            } else {
                "preserve"
            };
            let body = format!("when predicate {{ write decoded operand 0 <- value : bits<{width}> parent bits<64> {extension}; }}");
            let text = source(predicate, width, &body);
            let unit = compile(&text);
            let program = unit.programs[0].program.as_program();
            let effects =
                architectura_core::infer_program_effects(&program, &SemEntry::native("TRANSFER"))
                    .unwrap();
            assert!(effects
                .register_effects
                .iter()
                .all(|effect| effect.certainty == architectura_core::EffectCertainty::Conditional));
            assert!(effects
                .register_effects
                .iter()
                .any(|effect| effect.kind == architectura_core::ProgramRegisterEffectKind::Write));
            let naming = architectura_lang::schematic::Naming::for_unit(unit);
            assert!(
                architectura_lang::schematic::schematic(unit, &unit.programs[0], &naming)
                    .contains(" if ")
            );
            let insn = TestInsn {
                width,
                writeback: Writeback::None,
            };
            assert!(
                program
                    .verify_for_insn(&insn, &SemEntry::native("TRANSFER"))
                    .unwrap()
                    .requires_guarded_register_writes
            );
            assert!(architectura_lang::compile_to_rust("guarded.asem", &text)
                .unwrap()
                .contains("WriteRegCond"));
            let package = architectura_lang::package::build_package(unit);
            let wire = architectura_lang::package::encode(&package);
            let loaded =
                architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
            loaded[0]
                .program
                .verify_for_insn(&insn, &SemEntry::native("TRANSFER"))
                .unwrap();
            let mut env = environment();
            let result = execute(&mut env, &insn, unit);
            assert!(
                matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
                "{:?}",
                result.completion
            );
            assert_eq!(
                env.register(reg(0, 64)),
                Some(&bits(if predicate == 0 {
                    0xfedc_ba98_7654_3210
                } else {
                    0x1234_5678
                }))
            );
            assert_eq!(
                result.outcome.state_delta.registers.len(),
                usize::from(predicate)
            );
            assert!(result.trace.iter().any(|event| matches!(event, ReferenceTraceEvent::GuardedRegisterWrite { taken, .. } if *taken == (predicate == 1))));
        }
    }
}

#[test]
fn named_guards_do_not_read_or_write_the_false_destination() {
    for predicate in [0, 1] {
        let unit = compile(&source(
            predicate,
            64,
            "when predicate { write reg X0 <- value : bits<64>; }",
        ));
        let mut env = ConcreteEnvironment::new(); // destination initially absent
        let result = execute(
            &mut env,
            &TestInsn {
                width: 64,
                writeback: Writeback::None,
            },
            unit,
        );
        assert!(
            matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
            "{:?}",
            result.completion
        );
        let expected = bits(0x1234_5678);
        assert_eq!(
            env.register(reg(0, 64)),
            if predicate == 0 {
                None
            } else {
                Some(&expected)
            }
        );
        assert_eq!(
            result.outcome.state_delta.registers.len(),
            usize::from(predicate)
        );
    }
}

#[test]
fn writeback_guards_predicate_exact_pre_and_post_updates() {
    for writeback in [Writeback::None, Writeback::Pre, Writeback::Post] {
        for predicate in [0, 1] {
            let unit = compile(&source(
                predicate,
                64,
                "when predicate { writeback operand 1; }",
            ));
            let mut env = environment();
            let result = execute(
                &mut env,
                &TestInsn {
                    width: 64,
                    writeback,
                },
                unit,
            );
            assert!(
                matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
                "{:?}",
                result.completion
            );
            let committed = predicate == 1 && writeback != Writeback::None;
            assert_eq!(
                env.register(reg(1, 64)),
                Some(&bits(if committed { 0x3ff8 } else { 0x4000 }))
            );
            assert_eq!(
                result.outcome.state_delta.registers.len(),
                usize::from(committed)
            );
            assert_eq!(result.outcome.stats.memory_reads, 0);
            assert_eq!(result.outcome.stats.memory_writes, 0);
        }
    }
}

#[test]
fn memory_fault_precedes_guarded_destination_and_base_commits() {
    for predicate in [0, 1] {
        let text = source(predicate, 64, "let address = const 16384 : bits<64>;\nlet loaded = load_cond(address, predicate) : bits<64>;\nwhen predicate { write decoded operand 0 <- loaded : bits<64> parent bits<64> preserve; writeback operand 1; }");
        let unit = compile(&text);
        let mut env = FaultInjectingEnvironment::new(
            environment(),
            NthMemoryFault::any(
                NonZeroUsize::new(1).unwrap(),
                FaultKind::new("test.guarded_commit", FaultTrigger::Page, FaultClass::Fault),
            ),
        );
        let result = execute(
            &mut env,
            &TestInsn {
                width: 64,
                writeback: Writeback::Post,
            },
            unit,
        );
        assert!(
            if predicate == 1 {
                matches!(
                    result.completion,
                    Ok(ReferenceCompletion::ArchitecturalExit(_))
                )
            } else {
                matches!(result.completion, Ok(ReferenceCompletion::Control(_)))
            },
            "{:?}",
            result.completion
        );
        assert!(result.outcome.state_delta.registers.is_empty());
        assert!(result.outcome.state_delta.memory.is_empty());
        assert_eq!(
            env.inner().register(reg(0, 64)),
            Some(&bits(0xfedc_ba98_7654_3210))
        );
        assert_eq!(env.inner().register(reg(1, 64)), Some(&bits(0x4000)));
    }
}
