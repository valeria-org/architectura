//! Backend semantic-hazard corpus.
//!
//! These cases are deliberately about target-IR failure modes rather than ISA
//! coverage. A backend must either preserve each typed contract or reject its
//! required capability before mutating output. In particular, architectural
//! choices are values (never target poison), partial integer operations are
//! preceded by explicit fault predicates, and ordered/progressive effects stay
//! visible as events.

use architectura::x86::regmap;
use architectura_core::{
    AnnulRule, BinOp, ChoiceKey, ChoiceKinds, ChoiceTemplate, CmpOp, DeterminismClass, EffectSpec,
    FaultClass, FaultKind, FaultTrigger, Flag, FlowClass, FpOp, ImmExpr, InsnView, IrEmitter,
    LiftError, MicroOp, ObservableFacets, OperandView, RegRef, RegisterId, RoundMode, RoundSrc,
    SemProgram, SemanticControl, SemanticFidelity, TargetSpec,
};

use crate::{adversarial, fixture, run_program_case};

/// Stable fault identities for the two integer-division preconditions.
pub static DIVIDE_BY_ZERO: FaultKind = FaultKind::new(
    "hazard.integer.divide-by-zero",
    FaultTrigger::DivByZero,
    FaultClass::Fault,
);
pub static SIGNED_DIVIDE_OVERFLOW: FaultKind = FaultKind::new(
    "hazard.integer.signed-overflow",
    FaultTrigger::Overflow,
    FaultClass::Fault,
);

const RAX: RegRef = RegRef::Named(RegisterId::physical(regmap::RAX, regmap::ARCH));
const RBX: RegRef = RegRef::Named(RegisterId::physical(regmap::RBX, regmap::ARCH));

static MASKED_OVERSHIFT: SemProgram = SemProgram::new(
    5,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(65),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 2,
            val: ImmExpr::Lit(63),
            w: ImmExpr::Lit(64),
        },
        MicroOp::BinOp {
            dst: 3,
            op: BinOp::And,
            a: 1,
            b: 2,
            w: ImmExpr::Lit(64),
        },
        MicroOp::BinOp {
            dst: 4,
            op: BinOp::Shl,
            a: 0,
            b: 3,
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

static UNSIGNED_DIVIDE_BY_ZERO: SemProgram = SemProgram::new(
    7,
    &[
        MicroOp::ReadReg {
            dst: 0,
            reg: RAX,
            w: ImmExpr::Lit(64),
        },
        MicroOp::ReadReg {
            dst: 1,
            reg: RBX,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 2,
            val: ImmExpr::Lit(0),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Cmp {
            dst: 3,
            op: CmpOp::Eq,
            a: 1,
            b: 2,
        },
        MicroOp::TrapIf {
            cond: 3,
            kind: DIVIDE_BY_ZERO,
        },
        // The architectural fault is ordered first; the following select also
        // totalizes the target-IR division so an eager backend cannot create
        // poison on the faulting path.
        MicroOp::Const {
            dst: 4,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Select {
            dst: 5,
            cond: 3,
            a: 4,
            b: 1,
        },
        MicroOp::BinOp {
            dst: 6,
            op: BinOp::UDiv,
            a: 0,
            b: 5,
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 6,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static SIGNED_DIVIDE_MIN_BY_NEGATIVE_ONE: SemProgram = SemProgram::new(
    14,
    &[
        MicroOp::ReadReg {
            dst: 0,
            reg: RAX,
            w: ImmExpr::Lit(64),
        },
        MicroOp::ReadReg {
            dst: 1,
            reg: RBX,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 2,
            val: ImmExpr::Lit(i64::MIN),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 3,
            val: ImmExpr::Lit(-1),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Cmp {
            dst: 4,
            op: CmpOp::Eq,
            a: 0,
            b: 2,
        },
        MicroOp::Cmp {
            dst: 5,
            op: CmpOp::Eq,
            a: 1,
            b: 3,
        },
        MicroOp::BinOp {
            dst: 6,
            op: BinOp::And,
            a: 4,
            b: 5,
            w: ImmExpr::Lit(1),
        },
        MicroOp::TrapIf {
            cond: 6,
            kind: SIGNED_DIVIDE_OVERFLOW,
        },
        MicroOp::Const {
            dst: 7,
            val: ImmExpr::Lit(0),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Cmp {
            dst: 8,
            op: CmpOp::Eq,
            a: 1,
            b: 7,
        },
        MicroOp::TrapIf {
            cond: 8,
            kind: DIVIDE_BY_ZERO,
        },
        MicroOp::Const {
            dst: 9,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Select {
            dst: 10,
            cond: 8,
            a: 9,
            b: 1,
        },
        MicroOp::Cmp {
            dst: 11,
            op: CmpOp::Eq,
            a: 10,
            b: 3,
        },
        MicroOp::Select {
            dst: 12,
            cond: 11,
            a: 9,
            b: 10,
        },
        MicroOp::BinOp {
            dst: 13,
            op: BinOp::SDiv,
            a: 0,
            b: 12,
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 13,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static UNDEFINED_FLAG_CHOICE: SemProgram = SemProgram::new(
    3,
    &[
        MicroOp::Choice {
            dst: 0,
            w: ImmExpr::Lit(1),
            request: ChoiceTemplate::unspecified(),
        },
        MicroOp::WriteFlag {
            flag: Flag::Carry,
            src: 0,
        },
        MicroOp::ReadFlag {
            dst: 1,
            flag: Flag::Carry,
        },
        MicroOp::Zext {
            dst: 2,
            a: 1,
            w: ImmExpr::Lit(64),
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 2,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static CHOICE_DRIVEN_DATA_AND_CONTROL: SemProgram = SemProgram::new(
    4,
    &[
        MicroOp::Choice {
            dst: 0,
            w: ImmExpr::Lit(1),
            request: ChoiceTemplate::unspecified(),
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(0x10),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 2,
            val: ImmExpr::Lit(0x20),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Select {
            dst: 3,
            cond: 0,
            a: 1,
            b: 2,
        },
        MicroOp::WriteReg {
            reg: RegRef::StackPointer,
            src: 3,
            w: ImmExpr::Lit(64),
        },
        MicroOp::Return(EffectSpec::Branch {
            cond: 0,
            taken: TargetSpec::Direct(ImmExpr::Lit(0x1200)),
            delay_slots: 0,
            annul: AnnulRule::None,
        }),
    ],
);

static FLOATING_POINT_EXCEPTION_STATUS: SemProgram = SemProgram::new(
    5,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0x3f80_0000),
            w: ImmExpr::Lit(32),
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(0),
            w: ImmExpr::Lit(32),
        },
        MicroOp::FpBinOpEx {
            dst: 2,
            status: Some(3),
            op: FpOp::Div,
            a: 0,
            b: 1,
            w: ImmExpr::Lit(32),
            round: RoundSrc::Static(RoundMode::Nearest),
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

/// Target-IR hazard represented by one fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum HazardCategory {
    MaskedOvershift,
    DivisionEdge,
    ChoiceCorrelation,
    UndefinedFlag,
    ChoiceDrivenDataAndControl,
    FloatingPointException,
    GuardedMemory,
    AtomicOrdering,
    ProgressiveFault,
}

/// Machine-readable invariant pinned by a hazard fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HazardContract {
    MaskedShift {
        width: u16,
        raw_count: u16,
        mask: u16,
    },
    FaultBeforePartialDivision {
        signed: bool,
        fault: FaultKind,
    },
    CorrelatedChoices {
        key: ChoiceKey,
        observations: u8,
    },
    UndefinedFlagChoice {
        flag: Flag,
    },
    SharedChoiceDataAndControl,
    FloatingPointStatus {
        value_bits: u16,
        status_bits: u16,
    },
    FalseGuardSuppressesMemory,
    SequentiallyConsistentAtomic,
    CanonicalProgressiveFault,
}

/// One admitted target-neutral hazard program and its exact source contract.
#[derive(Clone, Copy, Debug)]
pub struct HazardFixture {
    pub name: &'static str,
    pub category: HazardCategory,
    pub contract: HazardContract,
    pub program: &'static SemProgram,
    pub fidelity: SemanticFidelity,
    pub flow: FlowClass,
}

fn deterministic_fidelity(facets: ObservableFacets) -> SemanticFidelity {
    SemanticFidelity::exact(facets, DeterminismClass::Deterministic)
}

fn unspecified_fidelity(facets: ObservableFacets) -> SemanticFidelity {
    SemanticFidelity::exact(facets, DeterminismClass::ArchitecturalChoice)
        .with_choice_kinds(ChoiceKinds::UNSPECIFIED)
}

/// Complete backend hazard corpus in stable presentation order.
#[must_use]
pub fn fixtures() -> [HazardFixture; 10] {
    let correlated = fixture("correlated-choice")
        .expect("the core conformance corpus retains correlated choices");
    let guarded = fixture("false-guarded-memory")
        .expect("the core conformance corpus retains guarded memory");
    let progressive = fixture("progressive-canonical-prefix")
        .expect("the core conformance corpus retains progressive faults");
    let atomic = adversarial::fixtures()
        .into_iter()
        .find(|case| case.category == adversarial::AdversarialCategory::AtomicEvent)
        .expect("the adversarial corpus retains an SC atomic RMW");

    let register_control = ObservableFacets::REGISTERS.union(ObservableFacets::CONTROL);
    let faulting = register_control.union(ObservableFacets::FAULTS);
    let choice_data = register_control.union(ObservableFacets::EXTERNAL);

    [
        HazardFixture {
            name: "masked-64-bit-overshift",
            category: HazardCategory::MaskedOvershift,
            contract: HazardContract::MaskedShift {
                width: 64,
                raw_count: 65,
                mask: 63,
            },
            program: &MASKED_OVERSHIFT,
            fidelity: deterministic_fidelity(register_control),
            flow: FlowClass::Sequential,
        },
        HazardFixture {
            name: "unsigned-divide-by-zero-fault-order",
            category: HazardCategory::DivisionEdge,
            contract: HazardContract::FaultBeforePartialDivision {
                signed: false,
                fault: DIVIDE_BY_ZERO,
            },
            program: &UNSIGNED_DIVIDE_BY_ZERO,
            fidelity: deterministic_fidelity(faulting),
            flow: FlowClass::Sequential,
        },
        HazardFixture {
            name: "signed-min-divide-negative-one-fault-order",
            category: HazardCategory::DivisionEdge,
            contract: HazardContract::FaultBeforePartialDivision {
                signed: true,
                fault: SIGNED_DIVIDE_OVERFLOW,
            },
            program: &SIGNED_DIVIDE_MIN_BY_NEGATIVE_ONE,
            fidelity: deterministic_fidelity(faulting),
            flow: FlowClass::Sequential,
        },
        HazardFixture {
            name: "instruction-correlated-choice",
            category: HazardCategory::ChoiceCorrelation,
            contract: HazardContract::CorrelatedChoices {
                key: ChoiceKey::new(0xc011_ab1e),
                observations: 2,
            },
            program: correlated.program,
            fidelity: correlated.fidelity,
            flow: FlowClass::Sequential,
        },
        HazardFixture {
            name: "undefined-carry-is-architectural-choice",
            category: HazardCategory::UndefinedFlag,
            contract: HazardContract::UndefinedFlagChoice { flag: Flag::Carry },
            program: &UNDEFINED_FLAG_CHOICE,
            fidelity: unspecified_fidelity(choice_data.union(ObservableFacets::FLAGS)),
            flow: FlowClass::Sequential,
        },
        HazardFixture {
            name: "one-choice-drives-select-and-branch",
            category: HazardCategory::ChoiceDrivenDataAndControl,
            contract: HazardContract::SharedChoiceDataAndControl,
            program: &CHOICE_DRIVEN_DATA_AND_CONTROL,
            fidelity: unspecified_fidelity(choice_data),
            flow: FlowClass::ConditionalBranch,
        },
        HazardFixture {
            name: "fp-divide-status-remains-explicit",
            category: HazardCategory::FloatingPointException,
            contract: HazardContract::FloatingPointStatus {
                value_bits: 32,
                status_bits: 32,
            },
            program: &FLOATING_POINT_EXCEPTION_STATUS,
            fidelity: deterministic_fidelity(register_control.union(ObservableFacets::FP_STATUS)),
            flow: FlowClass::Sequential,
        },
        HazardFixture {
            name: "false-guard-suppresses-load-and-store",
            category: HazardCategory::GuardedMemory,
            contract: HazardContract::FalseGuardSuppressesMemory,
            program: guarded.program,
            fidelity: guarded.fidelity,
            flow: FlowClass::Sequential,
        },
        HazardFixture {
            name: "system-sequentially-consistent-atomic-rmw",
            category: HazardCategory::AtomicOrdering,
            contract: HazardContract::SequentiallyConsistentAtomic,
            program: atomic.program,
            fidelity: SemanticFidelity::exact(
                ObservableFacets::MEMORY
                    .union(ObservableFacets::ORDERING)
                    .union(ObservableFacets::CONTROL),
                DeterminismClass::ScheduleDependent,
            ),
            flow: FlowClass::Sequential,
        },
        HazardFixture {
            name: "canonical-prefix-progress-before-fault",
            category: HazardCategory::ProgressiveFault,
            contract: HazardContract::CanonicalProgressiveFault,
            program: progressive.program,
            fidelity: progressive.fidelity,
            flow: FlowClass::Sequential,
        },
    ]
}

struct HazardInsn {
    flow: FlowClass,
}

impl InsnView for HazardInsn {
    fn operand_count(&self) -> usize {
        1
    }

    fn operand(&self, index: usize) -> OperandView {
        assert_eq!(index, 0, "hazard fixtures expose only memory operand zero");
        OperandView::Memory(architectura_core::MemoryView::base(
            regmap::gpr(regmap::RAX, 64),
            64,
        ))
    }

    fn operand_width(&self) -> u16 {
        64
    }

    fn flow_control(&self) -> FlowClass {
        self.flow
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

/// Execute one hazard through the same checked VM path used by shared fixtures.
pub fn run_hazard<E: IrEmitter>(
    fixture: HazardFixture,
    emitter: &mut E,
) -> Result<SemanticControl<E::Value>, LiftError> {
    run_program_case(
        fixture.name,
        fixture.program,
        fixture.fidelity,
        &HazardInsn { flow: fixture.flow },
        emitter,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use architectura_core::{
        ChoiceDomain, ChoiceKind, ChoiceScope, MemoryOrdering, MemoryOrderingSource, ProgressModel,
        ResourceLimits, TransactionModel,
    };

    use super::*;

    #[test]
    fn corpus_is_unique_complete_admitted_and_self_describing() {
        let cases = fixtures();
        let names: BTreeSet<_> = cases.iter().map(|case| case.name).collect();
        let categories: BTreeSet<_> = cases.iter().map(|case| case.category).collect();
        assert_eq!(names.len(), cases.len());
        assert_eq!(categories.len(), 9);

        for case in cases {
            case.program
                .verify_with_limits(&ResourceLimits::STANDARD)
                .unwrap_or_else(|error| panic!("{} must be admitted: {error}", case.name));
            case.fidelity
                .validate()
                .unwrap_or_else(|error| panic!("{} has invalid fidelity: {error}", case.name));

            match case.contract {
                HazardContract::MaskedShift {
                    width,
                    raw_count,
                    mask,
                } => {
                    assert_eq!((width, raw_count, mask), (64, 65, 63));
                    let mask_index = case
                        .program
                        .ops
                        .iter()
                        .position(|op| matches!(op, MicroOp::BinOp { op: BinOp::And, .. }))
                        .unwrap();
                    let shift_index = case
                        .program
                        .ops
                        .iter()
                        .position(|op| matches!(op, MicroOp::BinOp { op: BinOp::Shl, .. }))
                        .unwrap();
                    assert!(mask_index < shift_index);
                }
                HazardContract::FaultBeforePartialDivision { signed, fault } => {
                    let trap_index = case
                        .program
                        .ops
                        .iter()
                        .position(|op| matches!(op, MicroOp::TrapIf { kind, .. } if *kind == fault))
                        .unwrap();
                    let division_index = case
                        .program
                        .ops
                        .iter()
                        .position(|op| {
                            matches!(
                                op,
                                MicroOp::BinOp {
                                    op: BinOp::SDiv,
                                    ..
                                }
                            ) == signed
                                && matches!(
                                    op,
                                    MicroOp::BinOp {
                                        op: BinOp::UDiv | BinOp::SDiv,
                                        ..
                                    }
                                )
                        })
                        .unwrap();
                    assert!(trap_index < division_index);
                }
                HazardContract::CorrelatedChoices { key, observations } => {
                    let requests: Vec<_> = case
                        .program
                        .ops
                        .iter()
                        .filter_map(|op| match op {
                            MicroOp::Choice { request, .. } => Some(*request),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(requests.len(), usize::from(observations));
                    assert!(requests.iter().all(|request| {
                        request.scope == ChoiceScope::InstructionExecution
                            && request.correlation == Some(key)
                    }));
                }
                HazardContract::UndefinedFlagChoice { flag } => {
                    assert!(case.program.ops.iter().any(|op| matches!(
                        op,
                        MicroOp::Choice { request, .. }
                            if request.kind == ChoiceKind::Unspecified
                                && request.scope == ChoiceScope::ProducedValue
                                && request.domain == ChoiceDomain::Any
                    )));
                    assert!(case.program.ops.iter().any(|op| matches!(
                        op,
                        MicroOp::WriteFlag { flag: actual, .. } if *actual == flag
                    )));
                }
                HazardContract::SharedChoiceDataAndControl => {
                    assert!(case
                        .program
                        .ops
                        .iter()
                        .any(|op| matches!(op, MicroOp::Select { cond: 0, .. })));
                    assert!(matches!(
                        case.program.ops.last(),
                        Some(MicroOp::Return(EffectSpec::Branch { cond: 0, .. }))
                    ));
                }
                HazardContract::FloatingPointStatus {
                    value_bits,
                    status_bits,
                } => {
                    assert_eq!((value_bits, status_bits), (32, 32));
                    assert!(case.program.ops.iter().any(|op| matches!(
                        op,
                        MicroOp::FpBinOpEx {
                            status: Some(_),
                            op: FpOp::Div,
                            w: ImmExpr::Lit(32),
                            ..
                        }
                    )));
                }
                HazardContract::FalseGuardSuppressesMemory => {
                    assert!(case
                        .program
                        .ops
                        .iter()
                        .any(|op| matches!(op, MicroOp::LoadCond { .. })));
                    assert!(case
                        .program
                        .ops
                        .iter()
                        .any(|op| matches!(op, MicroOp::StoreCond { .. })));
                }
                HazardContract::SequentiallyConsistentAtomic => {
                    assert!(case.program.ops.iter().any(|op| matches!(
                        op,
                        MicroOp::AtomicRmw {
                            event: architectura_core::AtomicEventSpec {
                                ordering: MemoryOrderingSource::Explicit(
                                    MemoryOrdering::SequentiallyConsistent
                                ),
                                ..
                            },
                            ..
                        }
                    )));
                }
                HazardContract::CanonicalProgressiveFault => {
                    let transaction = case
                        .program
                        .ops
                        .iter()
                        .position(|op| {
                            matches!(
                                op,
                                MicroOp::Transaction {
                                    model: TransactionModel::Progressive
                                }
                            )
                        })
                        .unwrap();
                    let progress = case
                        .program
                        .ops
                        .iter()
                        .position(|op| {
                            matches!(
                                op,
                                MicroOp::Progress {
                                    model: ProgressModel::CanonicalPrefix
                                }
                            )
                        })
                        .unwrap();
                    let commit = case
                        .program
                        .ops
                        .iter()
                        .position(|op| matches!(op, MicroOp::Commit))
                        .unwrap();
                    let fault = case
                        .program
                        .ops
                        .iter()
                        .position(|op| matches!(op, MicroOp::TrapIf { .. }))
                        .unwrap();
                    assert!(transaction < progress && progress < commit && commit < fault);
                }
            }
        }
    }
}
