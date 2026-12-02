//! Stable adversarial semantic programs for cross-stage release gates.
//!
//! These fixtures pin boundary conditions rather than instruction families.
//! Accepted cases are structurally valid `SemProgram`s; rejected cases are
//! intentionally malformed and carry their required diagnostic class. Decoder-
//! selected operands remain explicit verifier obligations instead of being
//! replaced with convenient concrete defaults.

use architectura::x86::regmap;
use architectura_core::{
    AtomicAccess, AtomicDomain, AtomicEventSpec, AtomicInterleaving, AtomicOp, AtomicScope,
    AtomicUnit, EffectSpec, ImmExpr, MemoryOrdering, MemoryOrderingSource, MicroOp, RegRef,
    RegisterId, ReservationAction, SemProgram, UnOp, VerifyErrorKind,
};

use crate::{consumer, fixture};

/// Boundary represented by one checked-in adversarial fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum AdversarialCategory {
    FlagDataflow,
    RegisterAliasing,
    ZeroWidthRejection,
    MaximumWidthValue,
    MaskedLanes,
    FaultSuppression,
    AtomicEvent,
}

/// Expected structural admission result for an adversarial program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AdmissionExpectation {
    Accepted,
    Rejected(RequiredDiagnostic),
}

/// Stable diagnostic class required from an intentionally malformed fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RequiredDiagnostic {
    InvalidWidth,
}

/// One reusable adversarial semantic-program fixture.
#[derive(Clone, Copy, Debug)]
pub struct AdversarialFixture {
    pub name: &'static str,
    pub category: AdversarialCategory,
    pub program: &'static SemProgram,
    pub expectation: AdmissionExpectation,
}

const ZMM0: RegRef = RegRef::Named(RegisterId::physical(regmap::VEC_BASE, regmap::ARCH));

static ZERO_WIDTH: SemProgram = SemProgram::new(
    1,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0),
            w: ImmExpr::Lit(0),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

static MAXIMUM_WIDTH: SemProgram = SemProgram::new(
    2,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0),
            w: ImmExpr::Lit(512),
        },
        MicroOp::UnOp {
            dst: 1,
            op: UnOp::Not,
            a: 0,
            w: ImmExpr::Lit(512),
        },
        MicroOp::WriteReg {
            reg: ZMM0,
            src: 1,
            w: ImmExpr::Lit(512),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

// The destination is decoder operand 0. Structural admission must retain that
// obligation and prove only the exact 16x8 source/mask composition here.
static MASKED_LANES: SemProgram = SemProgram::new(
    1,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(-1),
            w: ImmExpr::Lit(128),
        },
        MicroOp::WriteMasked {
            op: 0,
            src: 0,
            elem_bits: ImmExpr::Lit(8),
            lanes: ImmExpr::Lit(16),
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

const SYSTEM_ATOMIC: AtomicAccess = AtomicAccess {
    unit: AtomicUnit::Access,
    scope: AtomicScope::System,
    domain: AtomicDomain::FullSystem,
    group: None,
    interleaving: AtomicInterleaving::EventIndivisible,
};

const ATOMIC_EVENT: AtomicEventSpec = AtomicEventSpec::new(
    0,
    MemoryOrderingSource::Explicit(MemoryOrdering::SequentiallyConsistent),
    SYSTEM_ATOMIC,
    ReservationAction::None,
);

static ATOMIC_RMW: SemProgram = SemProgram::new(
    3,
    &[
        MicroOp::Const {
            dst: 0,
            val: ImmExpr::Lit(0x4000),
            w: ImmExpr::Lit(64),
        },
        MicroOp::Const {
            dst: 1,
            val: ImmExpr::Lit(1),
            w: ImmExpr::Lit(64),
        },
        MicroOp::AtomicRmw {
            dst: 2,
            op: AtomicOp::Add,
            addr: 0,
            val: 1,
            w: ImmExpr::Lit(64),
            event: ATOMIC_EVENT,
        },
        MicroOp::Return(EffectSpec::FallThrough),
    ],
);

/// Complete adversarial corpus in stable presentation order.
#[must_use]
pub fn fixtures() -> [AdversarialFixture; 7] {
    let consumer_cases = consumer::fixtures();
    let flags = consumer_cases
        .iter()
        .find(|fixture| fixture.shape == consumer::ConsumerShape::FlagReconstruction)
        .expect("the consumer corpus retains its flag fixture");
    let aliases = consumer_cases
        .iter()
        .find(|fixture| fixture.shape == consumer::ConsumerShape::PartialRegisterChurn)
        .expect("the consumer corpus retains its alias fixture");
    let suppressed = fixture("false-guarded-memory")
        .expect("the core conformance corpus retains fault suppression");

    [
        AdversarialFixture {
            name: "flag-read-write-reconstruction",
            category: AdversarialCategory::FlagDataflow,
            program: flags.program,
            expectation: AdmissionExpectation::Accepted,
        },
        AdversarialFixture {
            name: "overlapping-parent-register-writes",
            category: AdversarialCategory::RegisterAliasing,
            program: aliases.program,
            expectation: AdmissionExpectation::Accepted,
        },
        AdversarialFixture {
            name: "zero-width-constant-rejected",
            category: AdversarialCategory::ZeroWidthRejection,
            program: &ZERO_WIDTH,
            expectation: AdmissionExpectation::Rejected(RequiredDiagnostic::InvalidWidth),
        },
        AdversarialFixture {
            name: "maximum-512-bit-all-ones",
            category: AdversarialCategory::MaximumWidthValue,
            program: &MAXIMUM_WIDTH,
            expectation: AdmissionExpectation::Accepted,
        },
        AdversarialFixture {
            name: "masked-sixteen-byte-lanes",
            category: AdversarialCategory::MaskedLanes,
            program: &MASKED_LANES,
            expectation: AdmissionExpectation::Accepted,
        },
        AdversarialFixture {
            name: "false-guard-suppresses-memory-events",
            category: AdversarialCategory::FaultSuppression,
            program: suppressed.program,
            expectation: AdmissionExpectation::Accepted,
        },
        AdversarialFixture {
            name: "system-sc-atomic-rmw",
            category: AdversarialCategory::AtomicEvent,
            program: &ATOMIC_RMW,
            expectation: AdmissionExpectation::Accepted,
        },
    ]
}

/// Return whether one verifier diagnostic satisfies a corpus rejection class.
#[must_use]
pub fn diagnostic_matches(required: RequiredDiagnostic, actual: &VerifyErrorKind) -> bool {
    match required {
        RequiredDiagnostic::InvalidWidth => matches!(actual, VerifyErrorKind::InvalidWidth { .. }),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use architectura_core::ResourceLimits;

    use super::*;

    #[test]
    fn corpus_is_unique_complete_and_pins_admission_results() {
        let cases = fixtures();
        let names: BTreeSet<_> = cases.iter().map(|case| case.name).collect();
        let categories: BTreeSet<_> = cases.iter().map(|case| case.category).collect();
        assert_eq!(names.len(), cases.len());
        assert_eq!(categories.len(), 7);

        for case in cases {
            match case.expectation {
                AdmissionExpectation::Accepted => {
                    let report = case
                        .program
                        .verify_with_limits(&ResourceLimits::STANDARD)
                        .unwrap_or_else(|error| panic!("{} must be admitted: {error}", case.name));
                    if case.category == AdversarialCategory::MaskedLanes
                        || case.category == AdversarialCategory::AtomicEvent
                    {
                        assert_eq!(report.referenced_operands, 1, "{}", case.name);
                    }
                }
                AdmissionExpectation::Rejected(required) => {
                    let errors = case
                        .program
                        .verify_with_limits(&ResourceLimits::STANDARD)
                        .unwrap_err();
                    assert!(
                        errors
                            .diagnostics()
                            .iter()
                            .any(|diagnostic| diagnostic_matches(required, &diagnostic.kind)),
                        "{} did not report {required:?}: {errors}",
                        case.name
                    );
                }
            }
        }
    }
}
