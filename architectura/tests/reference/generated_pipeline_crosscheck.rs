//! Generated value cross-checks across the semantic VM and neutral consumers.
//!
//! The cases are intentionally pure and total. Exhaustive tiny widths catch
//! truth-table mistakes; deterministic wide inputs exercise canonical limbs and
//! 512-bit propagation without turning this release gate into a fuzzer.

use std::collections::HashMap;

use architectura::ir::{
    register_view, BasicBlock, BlockId, Fragment, Function, RtlEmitter, Terminator,
};
use architectura::reference::{
    ConcreteEnvironment, ExecutionConfig as ReferenceExecutionConfig, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceExecution,
};
use architectura::simplify::{SimplifyConfig, SimplifyContext, SimplifyOutcome};
use architectura::symex::{
    build_symbolic_program_with_budget, execute, ExecutionConfig as SymbolicExecutionConfig,
    PathExit,
};
use architectura::x86::{regmap, X86_MANIFEST};
use architectura_core::{
    evaluate_binop, BinOp, DeterminismClass, EffectSpec, ExactBitVec, ExactEval, FlowClass,
    ImmExpr, InsnView, IrEmitter, ObservableFacets, OperandView, RegRef, RegisterDesc, SemProgram,
    SemProgramBuilder, SemanticControl, SemanticFidelity,
};
use archsem_conformance::{run_program_case, CORE_LIMITS};

const RESULT_REGISTER: RegisterDesc = RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 512);

const REFERENCE_LIMITS: ReferenceExecutionConfig = ReferenceExecutionConfig {
    max_steps: 1_024,
    max_events: 64,
    max_state_deltas: 16,
    max_choice_cache_entries: 4,
    max_opaque_invocations: 0,
    max_opaque_outputs: 0,
};

const SYMEX_LIMITS: SymbolicExecutionConfig = SymbolicExecutionConfig {
    paths: architectura::symex::PathBudgets {
        max_steps_per_path: 1_024,
        max_paths: 1,
        max_block_visits_per_path: 2,
    },
    ..SymbolicExecutionConfig::STANDARD
};

const OPERATIONS: [BinOp; 6] = [
    BinOp::Add,
    BinOp::Sub,
    BinOp::Mul,
    BinOp::And,
    BinOp::Or,
    BinOp::Xor,
];

struct GeneratedInsn {
    bits: u16,
}

impl InsnView for GeneratedInsn {
    fn operand_count(&self) -> usize {
        0
    }

    fn operand(&self, _index: usize) -> OperandView {
        unreachable!("generated constant program has no operands")
    }

    fn operand_width(&self) -> u16 {
        self.bits
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        1
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1001
    }
}

fn fidelity() -> SemanticFidelity {
    SemanticFidelity::exact(
        ObservableFacets::REGISTERS.union(ObservableFacets::CONTROL),
        DeterminismClass::Deterministic,
    )
}

fn builder_constant(
    builder: &mut SemProgramBuilder<'static>,
    value: ExactBitVec,
) -> architectura_core::ProgramValue {
    let bits = value.bits();
    if bits <= 64 {
        return builder
            .constant(
                ImmExpr::Lit(value.limbs()[0] as i64),
                ImmExpr::Lit(i64::from(bits)),
            )
            .expect("small exact constant is admitted");
    }

    let mut aggregate = builder
        .constant(ImmExpr::Lit(0), ImmExpr::Lit(i64::from(bits)))
        .expect("wide zero is admitted");
    for (index, limb) in value.limbs().iter().copied().enumerate() {
        let narrow = builder
            .constant(ImmExpr::Lit(limb as i64), ImmExpr::Lit(64))
            .expect("one exact limb is admitted");
        let mut part = builder
            .zero_extend(&narrow, ImmExpr::Lit(i64::from(bits)))
            .expect("limb widens into the aggregate");
        if index != 0 {
            let shift = builder
                .constant(
                    ImmExpr::Lit((index * 64) as i64),
                    ImmExpr::Lit(i64::from(bits)),
                )
                .expect("limb shift is admitted");
            part = builder
                .binary(BinOp::Shl, &part, &shift, ImmExpr::Lit(i64::from(bits)))
                .expect("limb shift is admitted");
        }
        aggregate = builder
            .binary(BinOp::Or, &aggregate, &part, ImmExpr::Lit(i64::from(bits)))
            .expect("limbs combine exactly");
    }
    aggregate
}

fn generated_program(op: BinOp, left: ExactBitVec, right: ExactBitVec) -> &'static SemProgram {
    assert_eq!(left.bits(), right.bits());
    let bits = left.bits();
    let mut builder = SemProgramBuilder::new().with_identity("generated.pipeline-crosscheck");
    let left = builder_constant(&mut builder, left);
    let right = builder_constant(&mut builder, right);
    let result = builder
        .binary(op, &left, &right, ImmExpr::Lit(i64::from(bits)))
        .expect("generated binary operation is admitted");
    let output = if bits == 512 {
        result
    } else {
        builder
            .zero_extend(&result, ImmExpr::Lit(512))
            .expect("generated result widens into ZMM0")
    };
    builder
        .write_register(
            RegRef::Named(RESULT_REGISTER.id),
            &output,
            ImmExpr::Lit(512),
        )
        .expect("generated result writes ZMM0");
    builder
        .terminate(EffectSpec::FallThrough)
        .expect("generated program terminates");
    builder
        .finish_static()
        .expect("generated program passes canonical verification")
}

fn run_program<E: IrEmitter>(
    program: &'static SemProgram,
    bits: u16,
    emitter: &mut E,
) -> SemanticControl<E::Value> {
    run_program_case(
        "generated-pipeline-crosscheck",
        program,
        fidelity(),
        &GeneratedInsn { bits },
        emitter,
    )
    .expect("generated program executes through the semantic VM")
}

fn reference_config() -> ReferenceEmitterConfig {
    ReferenceEmitterConfig {
        execution: REFERENCE_LIMITS,
        control_limits: CORE_LIMITS,
        choice_context: architectura_core::ChoiceContext {
            instruction_execution: 0x1000,
            session: 1,
            machine_profile: 1,
            observation: 0,
        },
        sequential_atomics: false,
        opaque_expansion: architectura_core::OpaqueExpansion::NONE,
    }
}

fn execute_vm(program: &'static SemProgram, bits: u16) -> ReferenceExecution {
    let mut environment = ConcreteEnvironment::new();
    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let control = run_program(program, bits, &mut emitter);
    emitter.finish_vm(Ok(control))
}

fn lift_rtl(program: &'static SemProgram, bits: u16) -> Fragment {
    let mut emitter = RtlEmitter::new();
    let control = run_program(program, bits, &mut emitter);
    let fragment = emitter.finish(control);
    fragment.validate().expect("generated RTL is valid");
    fragment
}

fn replay_reference(fragment: &Fragment) -> ReferenceExecution {
    let mut environment = ConcreteEnvironment::new();
    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config());
    let replay = fragment
        .replay_with_values(&mut emitter)
        .expect("simplified RTL replays");
    emitter.finish_vm(Ok(replay.into_control()))
}

fn completed_function(fragment: Fragment) -> Function {
    let mut block = BasicBlock::new(BlockId(0), 0x1000);
    block.fragments.push(fragment);
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    assert!(function.insert_block(block).is_none());
    function
        .mark_complete()
        .expect("generated function is valid");
    function
}

fn register_limbs(execution: &ReferenceExecution) -> Vec<u64> {
    execution
        .outcome
        .state_delta
        .registers
        .iter()
        .rev()
        .find(|delta| delta.register.id == RESULT_REGISTER.id && delta.register.bits == 512)
        .expect("reference execution writes ZMM0")
        .value
        .limbs()
        .to_vec()
}

fn zero_extended_limbs(value: ExactBitVec) -> Vec<u64> {
    let mut limbs = value.limbs().to_vec();
    limbs.resize(8, 0);
    limbs
}

fn assert_case(op: BinOp, left: ExactBitVec, right: ExactBitVec) {
    let bits = left.bits();
    let expected = match evaluate_binop(op, left, right).expect("generated values are valid") {
        ExactEval::Value(value) => zero_extended_limbs(value),
        ExactEval::Invalid(invalid) => panic!("generated total case became invalid: {invalid:?}"),
        _ => panic!("generated evaluator returned an unknown result kind"),
    };
    let program = generated_program(op, left, right);

    let vm = execute_vm(program, bits);
    assert_eq!(
        register_limbs(&vm),
        expected,
        "VM mismatch for {op:?}/{bits}"
    );

    let mut simplified = lift_rtl(program, bits);
    let mut simplifier = SimplifyContext::new(SimplifyConfig {
        max_iterations: 64,
        max_node_visits: 131_072,
        ..SimplifyConfig::default()
    });
    let report = simplifier
        .simplify_fragment(&mut simplified)
        .expect("generated RTL simplifies");
    assert_eq!(report.outcome, SimplifyOutcome::Complete);
    simplified
        .validate()
        .expect("simplified generated RTL remains valid");
    let replay = replay_reference(&simplified);
    assert_eq!(
        register_limbs(&replay),
        expected,
        "simplified replay mismatch for {op:?}/{bits}"
    );

    let function = completed_function(simplified);
    let mut symbolic = build_symbolic_program_with_budget(&function, &X86_MANIFEST, 4_096)
        .expect("generated RTL builds a symbolic program");
    let execution = execute(&mut symbolic, &SYMEX_LIMITS, &HashMap::new());
    let [path] = execution.paths.as_slice() else {
        panic!(
            "generated case produced {} symbolic paths",
            execution.paths.len()
        )
    };
    assert_eq!(path.exit, PathExit::Return { target: None });
    let parent = register_view(RESULT_REGISTER, &X86_MANIFEST.register_file).parent;
    let result = path
        .registers
        .get(&parent)
        .expect("symbolic execution writes ZMM0");
    let actual = symbolic
        .arena()
        .constant_limbs(*result)
        .expect("symbolic result is queryable")
        .expect("constant generated input remains constant")
        .to_vec();
    assert_eq!(actual, expected, "symex mismatch for {op:?}/{bits}");
}

fn next_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn random_value(state: &mut u64, bits: u16) -> ExactBitVec {
    let limbs: Vec<_> = (0..bits.div_ceil(64)).map(|_| next_random(state)).collect();
    ExactBitVec::new(bits, &limbs).expect("generated width is valid")
}

#[test]
fn exhaustive_tiny_values_agree_across_vm_simplification_and_symex() {
    for bits in 1..=4 {
        for left in 0..(1_u64 << bits) {
            for right in 0..(1_u64 << bits) {
                for op in OPERATIONS {
                    assert_case(
                        op,
                        ExactBitVec::from_u64(bits, left).unwrap(),
                        ExactBitVec::from_u64(bits, right).unwrap(),
                    );
                }
            }
        }
    }
}

#[test]
fn deterministic_random_wide_values_agree_across_vm_simplification_and_symex() {
    let mut state = 0x9e37_79b9_7f4a_7c15;
    for bits in [64, 65, 80, 127, 128, 192, 256, 384, 512] {
        for op in OPERATIONS {
            for _ in 0..2 {
                let left = random_value(&mut state, bits);
                let right = random_value(&mut state, bits);
                assert_case(op, left, right);
            }
        }
    }
}
