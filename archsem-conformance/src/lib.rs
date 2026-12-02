//! Shared, bounded executable corpus for cross-component conformance.
//!
//! This crate intentionally depends only on the neutral core and one concrete
//! manifest. Consumers supply their own emitter, recorder, RTL, interpreter,
//! serializer, symbolic engine, or target adapter. Keeping the fixtures here
//! prevents stage-local copies from silently drifting.

pub mod adversarial;
pub mod consumer;
pub mod external_oracle;
pub mod hazards;
pub mod minimize;
pub mod oracle;

use architectura::x86::{profile_of, LONG64, X86_MANIFEST};
use architectura_core::{
    run_program_with_limits, BinOp, BinaryMode, ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceKinds,
    ChoiceScope, ChoiceTemplate, CmpOp, DeterminismClass, EffectSpec, FaultClass, FaultKind,
    FaultTrigger, FlowClass, ImmExpr, InsnView, IrEmitter, LiftCtx, LiftError, MicroOp, NoState,
    ObservableFacets, OperandView, ProgressModel, RegRef, ResourceLimits, SemEntry, SemProgram,
    SemanticControl, SemanticFidelity, TransactionModel,
};

/// Shared finite admission policy. Every participating stage must either
/// execute within these bounds or return its typed resource boundary.
pub const CORE_LIMITS: ResourceLimits = ResourceLimits {
    input_bytes: 64 * 1024,
    string_bytes: 16 * 1024,
    program_ops: 256,
    expression_nodes: 4_096,
    nesting_depth: 16,
    expansion_ops: 1_024,
    value_slots: 256,
    identifiers: 1_024,
    instruction_bytes: 16,
    instruction_operands: 16,
    ir_values: 4_096,
    ir_events: 4_096,
    dependency_edges: 16_384,
    cfg_blocks: 32,
    cfg_edges: 128,
    diagnostics: 128,
    ..ResourceLimits::STANDARD
};

/// Stable fault identity used by the true/false/checkpoint fixtures.
pub static TEST_FAULT: FaultKind =
    FaultKind::new("conformance.page", FaultTrigger::Page, FaultClass::Fault);

static CORRELATED_CHOICE: ChoiceTemplate = ChoiceTemplate::new(
    ChoiceKind::ImplementationDefined,
    ChoiceScope::InstructionExecution,
    Some(ChoiceKey::new(0xc011_ab1e)),
    ChoiceDomain::Any,
);

static WIDE_PROGRAM: SemProgram = SemProgram::new(
    5,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0x1234_5678),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(0x1_0000_0001),
            w: ImmExpr::Lit(64),
        },
        MicroOp::BinOp {
            dst: 2,
            op: BinOp::MulWideU,
            a: 0,
            b: 1,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Trunc {
            dst: 3,
            a: 2,
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 3,
            w: ImmExpr::Lit(64),
        },
        MicroOp::ReadReg {
            dst: 4,
            reg: RegRef::StackPointer,
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 4,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static CHOICE_PROGRAM: SemProgram = SemProgram::new(
    4,
    &[
        MicroOp::Choice {
            dst: 0,
            w: ImmExpr::Lit(64),
            request: CORRELATED_CHOICE,
        },
        MicroOp::Choice {
            dst: 1,
            w: ImmExpr::Lit(64),
            request: CORRELATED_CHOICE,
        },
        MicroOp::Cmp {
            dst: 2,
            op: CmpOp::Eq,
            a: 0,
            b: 1,
        },
        MicroOp::Zext {
            dst: 3,
            a: 2,
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 3,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static FALSE_GUARDED_MEMORY_PROGRAM: SemProgram = SemProgram::new(
    5,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0x2000),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(0xbeef),
            w: ImmExpr::Lit(16),
        },
        MicroOp::Const {
            dst: 2,
            val: ImmExpr::Lit(0),
            w: ImmExpr::Lit(1),
        },
        MicroOp::StoreCond {
            addr: 0,
            src: 1,
            cond: 2,
        },
        MicroOp::LoadCond {
            dst: 3,
            addr: 0,
            cond: 2,
            w: ImmExpr::Lit(16),
        },
        MicroOp::Zext {
            dst: 4,
            a: 3,
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 4,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static TRUE_TRAP_PROGRAM: SemProgram = SemProgram::new(
    2,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(1),
        },
        MicroOp::TrapIf {
            cond: 0,
            kind: TEST_FAULT,
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(0x55),
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 1,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static FALSE_TRAP_PROGRAM: SemProgram = SemProgram::new(
    2,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0),
            w: ImmExpr::Lit(1),
        },
        MicroOp::TrapIf {
            cond: 0,
            kind: TEST_FAULT,
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(0x55),
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 1,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static UNCONDITIONAL_FAULT_PROGRAM: SemProgram = SemProgram::new(
    1,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0x66),
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 0,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Fault { kind: TEST_FAULT },
    ],
);

static CHECKPOINT_PROGRAM: SemProgram = SemProgram::new(
    3,
    &[
        MicroOp::Transaction {
            model: TransactionModel::Restartable,
        },
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0x11),
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 0,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Commit,
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(0x22),
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 1,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 2,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(1),
        },
        MicroOp::TrapIf {
            cond: 2,
            kind: TEST_FAULT,
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static PROGRESSIVE_CANONICAL_PROGRAM: SemProgram = SemProgram::new(
    3,
    &[
        MicroOp::Transaction {
            model: TransactionModel::Progressive,
        },
        MicroOp::Progress {
            model: ProgressModel::CanonicalPrefix,
        },
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0x31),
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 0,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Commit,
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(0x32),
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 1,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 2,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(1),
        },
        MicroOp::TrapIf {
            cond: 2,
            kind: TEST_FAULT,
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static CONCRETE_MEMORY_PROGRAM: SemProgram = SemProgram::new(
    4,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0x3000),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(0xcafe),
            w: ImmExpr::Lit(16),
        },
        MicroOp::Store { addr: 0, src: 1 },
        MicroOp::Load {
            dst: 2,
            addr: 0,
            w: ImmExpr::Lit(16),
        },
        MicroOp::Zext {
            dst: 3,
            a: 2,
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 3,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

/// One shared semantic fixture and its reviewed bounded-symex result.
#[derive(Clone, Copy, Debug)]
pub struct Fixture {
    pub name: &'static str,
    pub program: &'static SemProgram,
    pub fidelity: SemanticFidelity,
    pub symex: SymexExpectation,
}

/// Expected result of the bounded symbolic engine. Memory cases retain both
/// their architectural register result and exact external-event count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymexExpectation {
    ConcreteStackPointer(u64),
    ConcreteMemory {
        stack_pointer: u64,
        external_events: usize,
    },
    RuntimeFault(FaultKind),
}

fn deterministic_fidelity() -> SemanticFidelity {
    SemanticFidelity::exact(
        ObservableFacets::REGISTERS
            .union(ObservableFacets::MEMORY)
            .union(ObservableFacets::CONTROL)
            .union(ObservableFacets::FAULTS)
            .union(ObservableFacets::PROGRESS),
        DeterminismClass::Deterministic,
    )
}

fn choice_fidelity() -> SemanticFidelity {
    SemanticFidelity::exact(
        ObservableFacets::REGISTERS
            .union(ObservableFacets::CONTROL)
            .union(ObservableFacets::EXTERNAL),
        DeterminismClass::ImplementationDefined,
    )
    .with_choice_kinds(ChoiceKinds::IMPLEMENTATION_DEFINED)
}

/// Return the complete shared corpus in stable presentation order.
#[must_use]
pub fn fixtures() -> [Fixture; 9] {
    [
        Fixture {
            name: "wide-multiply",
            program: &WIDE_PROGRAM,
            fidelity: deterministic_fidelity(),
            symex: SymexExpectation::ConcreteStackPointer(
                0x1234_5678_u64.wrapping_mul(0x1_0000_0001),
            ),
        },
        Fixture {
            name: "correlated-choice",
            program: &CHOICE_PROGRAM,
            fidelity: choice_fidelity(),
            symex: SymexExpectation::ConcreteStackPointer(1),
        },
        Fixture {
            name: "false-guarded-memory",
            program: &FALSE_GUARDED_MEMORY_PROGRAM,
            fidelity: deterministic_fidelity(),
            symex: SymexExpectation::ConcreteMemory {
                stack_pointer: 0,
                external_events: 0,
            },
        },
        Fixture {
            name: "true-trap-if",
            program: &TRUE_TRAP_PROGRAM,
            fidelity: deterministic_fidelity(),
            symex: SymexExpectation::RuntimeFault(TEST_FAULT),
        },
        Fixture {
            name: "false-trap-if",
            program: &FALSE_TRAP_PROGRAM,
            fidelity: deterministic_fidelity(),
            symex: SymexExpectation::ConcreteStackPointer(0x55),
        },
        Fixture {
            name: "unconditional-fault",
            program: &UNCONDITIONAL_FAULT_PROGRAM,
            fidelity: deterministic_fidelity(),
            symex: SymexExpectation::RuntimeFault(TEST_FAULT),
        },
        Fixture {
            name: "restartable-checkpoint",
            program: &CHECKPOINT_PROGRAM,
            fidelity: deterministic_fidelity(),
            symex: SymexExpectation::RuntimeFault(TEST_FAULT),
        },
        Fixture {
            name: "concrete-store-load",
            program: &CONCRETE_MEMORY_PROGRAM,
            fidelity: deterministic_fidelity(),
            symex: SymexExpectation::ConcreteMemory {
                stack_pointer: 0xcafe,
                external_events: 2,
            },
        },
        Fixture {
            name: "progressive-canonical-prefix",
            program: &PROGRESSIVE_CANONICAL_PROGRAM,
            fidelity: deterministic_fidelity(),
            symex: SymexExpectation::RuntimeFault(TEST_FAULT),
        },
    ]
}

/// Look up one shared fixture without depending on its presentation index.
#[must_use]
pub fn fixture(name: &str) -> Option<Fixture> {
    fixtures().into_iter().find(|fixture| fixture.name == name)
}

struct TestInsn;

impl InsnView for TestInsn {
    fn operand_count(&self) -> usize {
        0
    }

    fn operand(&self, _index: usize) -> OperandView {
        unreachable!("the conformance corpus has no decoded operands")
    }

    fn operand_width(&self) -> u16 {
        64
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

/// Execute one fixture through the checked semantic VM and a caller-supplied
/// emitter. Admission, fidelity validation, and capability checks happen before
/// the first emitter mutation.
pub fn run_fixture<E: IrEmitter>(
    fixture: Fixture,
    emitter: &mut E,
) -> Result<SemanticControl<E::Value>, LiftError> {
    run_program_case(
        fixture.name,
        fixture.program,
        fixture.fidelity,
        &TestInsn,
        emitter,
    )
}

/// Execute one checked semantic program through the shared conformance context.
///
/// This is public so target adapters can reuse one admission path for focused
/// corpora (for example [`hazards`]) without manufacturing a [`Fixture`] or a
/// symbolic-result expectation. The supplied instruction remains responsible
/// for every decoder-selected operand referenced by `program`.
pub fn run_program_case<E: IrEmitter>(
    name: &'static str,
    program: &'static SemProgram,
    fidelity: SemanticFidelity,
    insn: &dyn InsnView,
    emitter: &mut E,
) -> Result<SemanticControl<E::Value>, LiftError> {
    run_program_case_with_limits(name, program, fidelity, insn, emitter, &CORE_LIMITS)
}

/// [`run_program_case`] with a caller-chosen admission budget.
///
/// [`CORE_LIMITS`] is the shared *corpus* policy, and a handful of real programs
/// expand past it: the packed string compares unroll a 16×16 comparison grid and
/// need several thousand expansion ops. Such a program is still well-formed — it
/// simply cannot be admitted by the fixture corpus — so a focused suite that
/// wants to execute one must say so explicitly rather than read a
/// `ResourceExhaustion` completion as if it were an architectural outcome.
pub fn run_program_case_with_limits<E: IrEmitter>(
    name: &'static str,
    program: &'static SemProgram,
    fidelity: SemanticFidelity,
    insn: &dyn InsnView,
    emitter: &mut E,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let mut state = NoState;
    let entry = SemEntry::nop(name).fidelity(fidelity).program(program);
    let mut context = LiftCtx {
        emitter,
        arch: &X86_MANIFEST,
        mode: LONG64,
        profile: profile_of(LONG64).expect("x86 long mode has a profile"),
        insn_va: 0x1000,
        next_va: 0x1001,
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    run_program_with_limits(program, &mut context, insn, &entry, limits)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn corpus_names_are_unique_and_every_program_is_admitted() {
        let fixtures = fixtures();
        let names: BTreeSet<_> = fixtures.iter().map(|fixture| fixture.name).collect();
        assert_eq!(names.len(), fixtures.len());
        for case in fixtures {
            case.program
                .verify_with_limits(&CORE_LIMITS)
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
            case.fidelity.validate().unwrap();
            assert_eq!(fixture(case.name).unwrap().name, case.name);
        }
    }
}
