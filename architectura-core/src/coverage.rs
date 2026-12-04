//! Small, backend-neutral helpers used by architecture coverage audits.
//!
//! These helpers inspect only semantic vocabulary features. They do not infer a
//! fidelity claim: architecture catalogs remain responsible for deciding
//! whether a modeled relation is reviewed as faithful or partial.

use std::collections::HashSet;

use crate::vm::{EffectSpecRef, MicroOpRef, SemProgramRef};
use crate::{OpaqueIntrinsicTemplateRef, SemanticFidelity};

/// Syntactic features relevant to a reviewed coverage label.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProgramCoverageFeatures {
    /// At least one structured opaque or legacy compatibility intrinsic occurs
    /// on an authored path.
    pub opaque_boundary: bool,
    /// At least one scalar/vector floating-point primitive occurs.
    pub floating_point: bool,
    /// At least one floating-point primitive occurs whose IEEE exception status
    /// this program does not bind.
    ///
    /// An unbound status is not a claim that the operation raises nothing — it
    /// is the absence of a model for what it raises, which is why a program with
    /// any such op keeps `MISSING_FLAG_DETAIL`/`MISSING_ARCHITECTURAL_STATE`.
    /// Every rounding-bearing `*Ex` op carries a status slot. The remaining
    /// floating-point ops — the rounding-free `FpBinOp`/`VecFpBinOp`/`FpUnary`
    /// family and the comparisons — have none, and set this unconditionally.
    ///
    /// [`MicroOpRef::FpBinOpEx`]: crate::vm::MicroOpRef::FpBinOpEx
    pub floating_point_status_unmodeled: bool,
    /// Conservative aggregation of fidelity metadata authored on structured
    /// opaque descriptors in the program. This deliberately does not assign a
    /// row-level coverage claim: architecture catalogs retain ownership of the
    /// complete instruction classification.
    pub authored_opaque_fidelity: Option<SemanticFidelity>,
    /// Inspection exceeded its defensive graph/depth budget. A catalog must not
    /// upgrade such a program to `Faithful` or silently treat it as non-opaque.
    pub incomplete: bool,
}

impl ProgramCoverageFeatures {
    fn merge(&mut self, other: Self) {
        self.opaque_boundary |= other.opaque_boundary;
        self.floating_point |= other.floating_point;
        self.floating_point_status_unmodeled |= other.floating_point_status_unmodeled;
        self.authored_opaque_fidelity = match (
            self.authored_opaque_fidelity,
            other.authored_opaque_fidelity,
        ) {
            (None, metadata) | (metadata, None) => metadata,
            (Some(left), Some(right)) => Some(left.dependency_join(right)),
        };
        self.incomplete |= other.incomplete;
    }

    fn structured_opaque(&mut self, descriptor: OpaqueIntrinsicTemplateRef<'_>) {
        self.opaque_boundary = true;
        let metadata = match descriptor {
            OpaqueIntrinsicTemplateRef::Borrowed(specification) => specification.fidelity,
            OpaqueIntrinsicTemplateRef::Owned(specification) => specification.fidelity,
        };
        self.authored_opaque_fidelity = Some(match self.authored_opaque_fidelity {
            Some(current) => current.dependency_join(metadata),
            None => metadata,
        });
    }
}

/// Inspect a borrowed semantic program without assigning semantic fidelity.
///
/// The traversal is cycle-aware and defensively bounded even though executable
/// programs must already pass the canonical verifier. This makes the helper
/// safe to use while diagnosing a malformed coverage artifact.
pub fn program_coverage_features(program: &SemProgramRef<'_>) -> ProgramCoverageFeatures {
    const MAX_DEPTH: usize = 128;
    const MAX_SLICES: usize = 1_000_000;

    struct Scanner {
        programs: HashSet<usize>,
        slices: HashSet<(usize, usize)>,
        visited_slices: usize,
    }

    impl Scanner {
        fn program(
            &mut self,
            program: &SemProgramRef<'_>,
            depth: usize,
        ) -> ProgramCoverageFeatures {
            if depth > MAX_DEPTH {
                return ProgramCoverageFeatures {
                    incomplete: true,
                    ..ProgramCoverageFeatures::default()
                };
            }
            let identity = program as *const SemProgramRef<'_> as usize;
            if !self.programs.insert(identity) {
                return ProgramCoverageFeatures::default();
            }
            self.ops(program.ops, depth)
        }

        fn ops(&mut self, ops: &[MicroOpRef<'_>], depth: usize) -> ProgramCoverageFeatures {
            if depth > MAX_DEPTH || self.visited_slices >= MAX_SLICES {
                return ProgramCoverageFeatures {
                    incomplete: true,
                    ..ProgramCoverageFeatures::default()
                };
            }
            let identity = (ops.as_ptr() as usize, ops.len());
            if !self.slices.insert(identity) {
                return ProgramCoverageFeatures::default();
            }
            self.visited_slices += 1;

            let mut features = ProgramCoverageFeatures::default();
            for operation in ops {
                match operation {
                    MicroOpRef::Intrinsic { .. } => {
                        features.opaque_boundary = true;
                    }
                    MicroOpRef::OpaqueIntrinsic { descriptor, .. } => {
                        features.structured_opaque(*descriptor);
                    }
                    // The one op with a status slot: whether this program binds
                    // it is exactly the difference between modelling the IEEE
                    // exception result and not.
                    // Every `*Ex` op now carries a status slot, so whether this
                    // program binds it is exactly the difference between
                    // modelling the IEEE exception result and not.
                    MicroOpRef::FpBinOpEx { status, round, .. }
                    | MicroOpRef::VecFpBinOpEx { status, round, .. }
                    | MicroOpRef::FpUnaryEx { status, round, .. }
                    | MicroOpRef::VecFpUnaryEx { status, round, .. }
                    | MicroOpRef::FpFmaEx { status, round, .. }
                    | MicroOpRef::VecFpFmaEx { status, round, .. }
                    | MicroOpRef::FpConvertEx { status, round, .. }
                    | MicroOpRef::VecFpConvertEx { status, round, .. }
                    | MicroOpRef::FpToIntEx { status, round, .. }
                    | MicroOpRef::VecFpToIntEx { status, round, .. }
                    | MicroOpRef::IntToFpEx { status, round, .. }
                    | MicroOpRef::VecIntToFpEx { status, round, .. } => {
                        features.floating_point = true;
                        // An embedded rounding source is EVEX.b static rounding,
                        // which implies SAE: the operation raises no exception
                        // and does not update the status register. Such an op
                        // has no IEEE status to model, so a missing binding
                        // there is completeness, not a gap — and requiring one
                        // would hold every `{er}`-capable route at
                        // `missing_flag_detail` forever, since the arm that
                        // suppresses exceptions can never bind a status.
                        if !matches!(
                            round,
                            crate::RoundSrc::Embedded | crate::RoundSrc::EmbeddedWithControlReg(_)
                        ) {
                            features.floating_point_status_unmodeled |= status.is_none();
                        }
                    }
                    // Comparisons round nothing, so they have no `*Ex` form —
                    // but IEEE 754 §5.11 still makes an sNaN operand invalid for
                    // every predicate, which is MXCSR.IE and the whole
                    // architectural exception result of the compare-and-select
                    // MIN/MAX family.
                    MicroOpRef::FpCompare { status, .. }
                    | MicroOpRef::VecFpCompare { status, .. }
                    // Rounding-free but not exception-free: a widening
                    // conversion is exact for every input and still raises
                    // Invalid on an sNaN operand and Denormal on a subnormal
                    // one, so it carries a status slot of its own.
                    | MicroOpRef::FpConvert { status, .. } => {
                        features.floating_point = true;
                        features.floating_point_status_unmodeled |= status.is_none();
                    }
                    // An integer-to-float conversion reaches the rounding-free
                    // form only when it is exact for every input — that is what
                    // "names no rounding source" means here — and an exact
                    // integer-to-float conversion raises nothing at all
                    // (cvtdq2pd.pdf, SIMD Floating-Point Exceptions: None). So
                    // there is no status to model and its absence is
                    // completeness, not a gap.
                    MicroOpRef::IntToFp { .. } | MicroOpRef::VecIntToFp { .. } => {
                        features.floating_point = true;
                    }
                    MicroOpRef::FpUnary { op, .. } | MicroOpRef::VecFpUnary { op, .. } => {
                        features.floating_point = true;
                        // Sign flip and abs never raise. A rounding-free sqrt
                        // or round still can, and those have no status slot.
                        if !matches!(op, crate::FpUnOp::Neg | crate::FpUnOp::Abs) {
                            features.floating_point_status_unmodeled = true;
                        }
                    }
                    MicroOpRef::FpBinOp { .. }
                    | MicroOpRef::FpFma { .. }
                    | MicroOpRef::FpToInt { .. }
                    | MicroOpRef::VecFpBinOp { .. }
                    | MicroOpRef::VecFpToInt { .. }
                    | MicroOpRef::VecFpFma { .. } => {
                        features.floating_point = true;
                        // These are the rounding-free ops. They carry no status
                        // slot, so the status is unmodeled by construction.
                        features.floating_point_status_unmodeled = true;
                    }
                    MicroOpRef::StaticIf { then, els, .. } => {
                        features.merge(self.ops(then, depth + 1));
                        features.merge(self.ops(els, depth + 1));
                    }
                    MicroOpRef::Unroll { body, .. } | MicroOpRef::VLoop { body, .. } => {
                        features.merge(self.ops(body, depth + 1));
                    }
                    MicroOpRef::Return(EffectSpecRef::Rep { body, latch, .. }) => {
                        features.merge(self.program(body, depth + 1));
                        features.merge(self.program(latch, depth + 1));
                    }
                    // Deliberately exhaustive rather than a `_` arm. A coverage
                    // *feature* is a claim about what a program does, so a new
                    // micro-op silently landing in the default is not a
                    // no-change -- it is an unreviewed claim. Five packed
                    // floating-point conversions once fell through here and
                    // quietly upgraded nineteen x86 routes from `Partial`
                    // (MISSING_ARCHITECTURAL_STATE | MISSING_FLAG_DETAIL) to
                    // `Faithful`, which was false: MXCSR was no more modeled
                    // than before. Classifying every variant makes the next one
                    // a compile error instead.
                    //
                    // `Rep` is the only `EffectSpec` carrying a nested program,
                    // so every other terminal contributes nothing.
                    MicroOpRef::ReadOp { .. }
                    | MicroOpRef::WriteOp { .. }
                    | MicroOpRef::WriteMasked { .. }
                    | MicroOpRef::ReadWriteMask { .. }
                    | MicroOpRef::WriteWriteMask { .. }
                    | MicroOpRef::EffAddr { .. }
                    | MicroOpRef::EffOffset { .. }
                    | MicroOpRef::ApplyWriteback { .. }
                    | MicroOpRef::MemBase { .. }
                    | MicroOpRef::MemIndex { .. }
                    | MicroOpRef::Const { .. }
                    | MicroOpRef::Choice { .. }
                    | MicroOpRef::ReadReg { .. }
                    | MicroOpRef::WriteReg { .. }
                    | MicroOpRef::WriteRegCond { .. }
                    | MicroOpRef::ReadRegComputed { .. }
                    | MicroOpRef::WriteRegComputed { .. }
                    | MicroOpRef::WriteRegCondComputed { .. }
                    | MicroOpRef::ApplyWritebackCond { .. }
                    | MicroOpRef::ReadFlag { .. }
                    | MicroOpRef::WriteFlag { .. }
                    | MicroOpRef::BinOp { .. }
                    | MicroOpRef::UnOp { .. }
                    | MicroOpRef::Cmp { .. }
                    | MicroOpRef::Zext { .. }
                    | MicroOpRef::Sext { .. }
                    | MicroOpRef::Trunc { .. }
                    | MicroOpRef::Snapshot { .. }
                    | MicroOpRef::Load { .. }
                    | MicroOpRef::LoadTry { .. }
                    | MicroOpRef::LoadCond { .. }
                    | MicroOpRef::LoadContract { .. }
                    | MicroOpRef::LoadContractCond { .. }
                    | MicroOpRef::Store { .. }
                    | MicroOpRef::StoreCond { .. }
                    | MicroOpRef::ProbeWrite { .. }
                    | MicroOpRef::StoreContract { .. }
                    | MicroOpRef::StoreContractCond { .. }
                    | MicroOpRef::Select { .. }
                    | MicroOpRef::FunnelShift { .. }
                    | MicroOpRef::VecFunnelShift { .. }
                    | MicroOpRef::AtomicRmw { .. }
                    | MicroOpRef::LoadExcl { .. }
                    | MicroOpRef::StoreExcl { .. }
                    | MicroOpRef::StoreExclCond { .. }
                    | MicroOpRef::AtomicCmpxchg { .. }
                    | MicroOpRef::Fence { .. }
        | MicroOpRef::ClearReservation { .. }
                    | MicroOpRef::Transaction { .. }
                    | MicroOpRef::Progress { .. }
                    | MicroOpRef::Commit { .. }
                    | MicroOpRef::VExtract { .. }
                    | MicroOpRef::VInsert { .. }
                    | MicroOpRef::VBroadcast { .. }
                    | MicroOpRef::VShuffle { .. }
                    | MicroOpRef::Lut { .. }
                    | MicroOpRef::VecBinOp { .. }
                    | MicroOpRef::VecUnOp { .. }
                    | MicroOpRef::VecCompare { .. }
                    | MicroOpRef::VecReduce { .. }
                    | MicroOpRef::VecShiftVar { .. }
                    | MicroOpRef::VecResize { .. }
                    | MicroOpRef::StructuredLoad { .. }
                    | MicroOpRef::StructuredStore { .. }
                    | MicroOpRef::VectorTableLookup { .. }
                    | MicroOpRef::EmitFlags { .. }
                    | MicroOpRef::EvalCond { .. }
                    | MicroOpRef::BinOpEntry { .. }
                    | MicroOpRef::VecBinOpEntry { .. }
                    | MicroOpRef::UnOpEntry { .. }
                    | MicroOpRef::VecUnOpEntry { .. }
                    | MicroOpRef::ExtendEntry { .. }
                    | MicroOpRef::EmitFlagsEntry { .. }
                    | MicroOpRef::TrapIf { .. }
                    | MicroOpRef::TrapIfCode { .. }
                    | MicroOpRef::Require { .. }
                    | MicroOpRef::SegmentAddress { .. }
                    | MicroOpRef::LoadLinear { .. }
                    | MicroOpRef::StoreLinear { .. }
                    | MicroOpRef::OperandGuestBase { .. }
                    | MicroOpRef::Fault { .. }
                    | MicroOpRef::Return(_) => {}
                }
            }
            features
        }
    }

    Scanner {
        programs: HashSet::new(),
        slices: HashSet::new(),
        visited_slices: 0,
    }
    .program(program, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::{EffectSpec, ImmExpr, MicroOp, SemProgram};
    use crate::{FpOp, OpaqueIntrinsicSpecRef, OpaqueIntrinsicTemplateRef};

    #[test]
    fn nested_program_features_do_not_assign_a_coverage_claim() {
        static OPAQUE: OpaqueIntrinsicSpecRef<'static> =
            OpaqueIntrinsicSpecRef::pure("coverage.test");
        static BODY: SemProgram = SemProgram::new(
            3,
            &[
                MicroOp::FpBinOp {
                    dst: 2,
                    op: FpOp::Add,
                    a: 0,
                    b: 1,
                    w: ImmExpr::Lit(32),
                },
                MicroOp::OpaqueIntrinsic {
                    dsts: &[],
                    args: &[],
                    w: ImmExpr::Lit(1),
                    descriptor: OpaqueIntrinsicTemplateRef::Borrowed(OPAQUE),
                },
            ],
        );
        static ROOT: SemProgram = SemProgram::new(
            0,
            &[MicroOp::Return(EffectSpec::Rep {
                cond: 0,
                body: &BODY,
                latch: &BODY,
            })],
        );

        let features = program_coverage_features(&ROOT);
        assert!(features.opaque_boundary);
        assert!(features.floating_point);
        assert!(!features.incomplete);
        let metadata = features
            .authored_opaque_fidelity
            .expect("structured opaque metadata is retained");
        assert_eq!(metadata.determinism, crate::DeterminismClass::Deterministic);
        assert!(metadata.facets.contains(crate::ObservableFacets::EXTERNAL));
    }
}
