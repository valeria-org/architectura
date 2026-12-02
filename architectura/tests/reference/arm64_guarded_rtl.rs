//! Cross-pipeline checks for the primitives required by overlap NOP choices.
//! Actual STLR/LDAPR choice selection is a separate architecture contract.
use architectura::arm64::{profile_of, regmap, A64, ARM64_MANIFEST};
use architectura::ir::{Fragment, Node, OptimizeConfig, RtlEmitter};
use architectura::reference::{
    BitVector, ConcreteEnvironment, FaultInjectingEnvironment, NthMemoryFault, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceEnvironment, ReferenceExecution,
};
use architectura_core::vm::{
    self, BuildPred, EffectSpec, ImmExpr, MemoryContractSpec, MicroOp, RegRef, SemProgram,
};
use architectura_core::{
    AddrSpace, AtomicAccess, AtomicDomain, AtomicScope, AtomicUnit, Atomicity, BinaryMode,
    DecodedImmediate, FaultClass, FaultKind, FaultTrigger, FlowClass, FormRegisterWriteExtension,
    InsnView, IrEmitter, LiftCtx, MemoryOrdering, MemoryPrivilegePolicy, MemoryView,
    MemoryVolatility, NoState, OperandView, SemEntry, Writeback,
};
use std::num::NonZeroUsize;

const LOAD: SemProgram = SemProgram::new(
    3,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::ImmOfOperand(2),
            w: ImmExpr::Lit(1),
        },
        MicroOp::EffAddr { dst: 1, op: 1 },
        MicroOp::LoadContractCond {
            dst: 2,
            addr: 1,
            cond: 0,
            w: ImmExpr::DstWidth,
            contract: MemoryContractSpec {
                space: AddrSpace::Data,
                privilege: MemoryPrivilegePolicy::Current,
                volatility: MemoryVolatility::NonVolatile,
                ordering: MemoryOrdering::Acquire,
                atomicity: Atomicity::Atomic(AtomicAccess::single(
                    AtomicUnit::Access,
                    AtomicScope::System,
                    AtomicDomain::FullSystem,
                )),
            },
        },
        MicroOp::StaticIf {
            pred: BuildPred::DstWidthEq(32),
            then: &[MicroOp::WriteRegCond {
                reg: RegRef::DecodedOperand {
                    operand: 0,
                    parent_bits: 64,
                    extension: FormRegisterWriteExtension::ZeroExtend,
                },
                src: 2,
                cond: 0,
                w: ImmExpr::DstWidth,
            }],
            els: &[MicroOp::WriteRegCond {
                reg: RegRef::DecodedOperand {
                    operand: 0,
                    parent_bits: 64,
                    extension: FormRegisterWriteExtension::Preserve,
                },
                src: 2,
                cond: 0,
                w: ImmExpr::DstWidth,
            }],
        },
        MicroOp::ApplyWritebackCond { op: 1, cond: 0 },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

struct Insn {
    width: u16,
    predicate: u64,
    writeback: Writeback,
}
impl InsnView for Insn {
    fn operand_count(&self) -> usize {
        3
    }
    fn operand(&self, index: usize) -> OperandView {
        match index {
            0 => OperandView::Register(regmap::gpr(0, self.width)),
            1 => {
                let mut memory = MemoryView::base(regmap::gpr(1, 64), self.width);
                memory.displacement = -8;
                memory.writeback = self.writeback;
                OperandView::Memory(memory)
            }
            2 => OperandView::Immediate(DecodedImmediate::try_from_u64(self.predicate, 1).unwrap()),
            _ => panic!("three operands"),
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
fn run<E: IrEmitter>(emitter: &mut E, insn: &Insn) -> architectura_core::SemanticControl<E::Value> {
    vm::run(
        &LOAD,
        &mut LiftCtx {
            emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        insn,
        &SemEntry::native("TRANSFER"),
    )
    .unwrap()
}
fn captured(insn: &Insn) -> Fragment {
    let mut emitter = RtlEmitter::new();
    let control = run(&mut emitter, insn);
    let mut fragment = emitter.finish(control);
    assert!(fragment.nodes.iter().any(|node| matches!(node, Node::LoadCond { request, .. }
        if request.ordering == MemoryOrdering::Acquire && matches!(request.atomicity, Atomicity::Atomic(_)))));
    fragment.optimize(OptimizeConfig::default()).unwrap();
    architectura::simplify::simplify_fragment(&mut fragment).unwrap();
    assert_eq!(
        fragment
            .nodes
            .iter()
            .filter(|node| matches!(node, Node::WriteRegCond { .. }))
            .count(),
        if insn.writeback == Writeback::None {
            1
        } else {
            2
        }
    );
    fragment
}
fn bits(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).unwrap()
}
fn environment() -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new().with_sequential_atomic_accesses();
    env.set_register(regmap::gpr(0, 64), bits(0xfedc_ba98_7654_3210))
        .unwrap();
    env.set_register(regmap::gpr(1, 64), bits(0x4000)).unwrap();
    for address in [0x3ff8, 0x4000] {
        env.initialize_memory_bytes(
            AddrSpace::Data,
            &bits(address),
            &0x8765_4321_1234_5678u64.to_le_bytes(),
        )
        .unwrap();
    }
    env
}
fn replay<E: ReferenceEnvironment>(env: &mut E, fragment: &Fragment) -> ReferenceExecution {
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let replay = fragment.replay_with_values(&mut emitter).unwrap();
    emitter.finish_vm(Ok(replay.into_control()))
}

#[test]
fn false_guards_suppress_access_destination_parent_clear_and_writeback_through_rtl() {
    for width in [32, 64] {
        for writeback in [Writeback::None, Writeback::Pre, Writeback::Post] {
            for predicate in [0, 1] {
                let insn = Insn {
                    width,
                    predicate,
                    writeback,
                };
                let fragment = captured(&insn);
                let mut direct_env = environment();
                let mut direct =
                    ReferenceEmitter::new(&mut direct_env, ReferenceEmitterConfig::default());
                let control = run(&mut direct, &insn);
                let direct = direct.finish_vm(Ok(control));
                let mut env = environment();
                let result = replay(&mut env, &fragment);
                assert!(
                    matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
                    "{:?}",
                    result.completion
                );
                assert_eq!(result.outcome.state_delta, direct.outcome.state_delta);
                assert_eq!(
                    env.register(regmap::gpr(0, 64)),
                    Some(&bits(if predicate == 0 {
                        0xfedc_ba98_7654_3210
                    } else if width == 32 {
                        0x1234_5678
                    } else {
                        0x8765_4321_1234_5678
                    }))
                );
                let writeback_taken = predicate == 1 && writeback != Writeback::None;
                assert_eq!(
                    env.register(regmap::gpr(1, 64)),
                    Some(&bits(if writeback_taken { 0x3ff8 } else { 0x4000 }))
                );
                assert_eq!(result.outcome.stats.memory_reads, predicate as usize);
                assert_eq!(
                    result.outcome.state_delta.registers.len(),
                    predicate as usize + usize::from(writeback_taken)
                );
                assert!(result.outcome.state_delta.memory.is_empty());
            }
        }
    }
}

#[test]
fn a_taken_memory_fault_precedes_both_guarded_commits_after_rtl_replay() {
    for width in [32, 64] {
        for writeback in [Writeback::Pre, Writeback::Post] {
            for predicate in [0, 1] {
                let insn = Insn {
                    width,
                    predicate,
                    writeback,
                };
                let mut env = FaultInjectingEnvironment::new(
                    environment(),
                    NthMemoryFault::loads(
                        NonZeroUsize::new(1).unwrap(),
                        FaultKind::new("test.guarded_rtl", FaultTrigger::Page, FaultClass::Fault),
                    ),
                );
                let result = replay(&mut env, &captured(&insn));
                assert!(
                    if predicate == 0 {
                        matches!(result.completion, Ok(ReferenceCompletion::Control(_)))
                    } else {
                        matches!(
                            result.completion,
                            Ok(ReferenceCompletion::ArchitecturalExit(_))
                        )
                    },
                    "{:?}",
                    result.completion
                );
                assert!(result.outcome.state_delta.registers.is_empty());
                assert!(result.outcome.state_delta.memory.is_empty());
                assert_eq!(
                    env.inner().register(regmap::gpr(0, 64)),
                    Some(&bits(0xfedc_ba98_7654_3210))
                );
                assert_eq!(
                    env.inner().register(regmap::gpr(1, 64)),
                    Some(&bits(0x4000))
                );
            }
        }
    }
}
