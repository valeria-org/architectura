//! Reviewed fidelity rules for built-in x86 decoder routes.
//!
//! The rules are intentionally conservative. Structured opaque operations stay
//! opaque; FP programs remain partial until FP status/rounding coverage is
//! reviewed; known event-model gaps are named explicitly. Partial rows are
//! diagnostic inventory and are rejected by checked lifting before emission.
//! A checked coverage fingerprint makes any resulting row-label change require
//! review.

use architectura_core::{
    program_coverage_features, AtomicDomain, AtomicInterleaving, AtomicScope, AtomicUnit,
    CompareExchangeFailureOrdering, CoverageLabel, FidelityReasons, MemoryOrdering,
    MemoryOrderingSource, MicroOpRef, Pattern, ProgramCoverageFeatures, ReservationAction,
    SemEntry, SemProgram, SemanticCoverage, SemanticFidelity,
};

// The whole non-temporal and direct-store family (MOVNTI, MOVDIRI, MOVNTPS,
// MOVNTPD, MOVNTDQ, MOVNTQ, VMOVNTDQ/PS/PD, MOVNTDQA, VMOVNTDQA, and the SSE4a
// MOVNTSS/MOVNTSD) is deliberately *not* partial. `non_temporal.asem` and
// `sse4a.asem` give each of them a structured opaque boundary whose memory
// event states the exact address, data, width, address space, and endianness,
// and marks the ordering `unordered`. Only the cache policy -- which has no
// neutral vocabulary -- is left opaque, and it is named in the fidelity
// reasons. An exact boundary with a named opaque facet is admitted, so these
// routes lift.

// Instructions that are always one locked read-modify-write without a LOCK
// prefix (the ISE: "The instruction uses an implicit lock"). Their ordinary
// route is the atomic route, so the audit holds that route itself to the
// `locked_rmw_program` contract.
const IMPLICITLY_LOCKED: &[&str] = &["CMPccXADD"];

// SLDT, STR and SMSW are not listed: they copy the LDTR/TR selector or the low
// bits of CR0 behind the CR4.UMIP #GP(0) check at CPL > 0 (the CPL derived from
// CS.RPL, CR0.PE and EFLAGS.VM), and the decoder already makes SLDT/STR #UD in
// the real-address/virtual-8086 lift mode, so their claim is exact outright.
// LDMXCSR models its complete CPU-mask validation and state update. The CPU/OS
// activation policy (#UD/#NM) is external machine configuration.
// STMXCSR/VSTMXCSR publish the modeled MXCSR (bits 31:18 and 16 stored as 0,
// AMD's MM bit 17 under the CPU mask). Its status half is complete: every
// admitted floating-point route binds the IEEE status it raises and folds it
// into MXCSR (an unbound status keeps an FP route Partial, hence refused, and
// FP opaque boundaries declare their own MXCSR effects), so the stored image is
// exact; the same activation boundary is the only residual.
const EXACT_VALUE_UNMODELED_PRIVILEGE: &[&str] = &["LDMXCSR", "VLDMXCSR", "STMXCSR", "VSTMXCSR"];

// CET IBT markers (`cet_ibt.asem`). The x86 manifest models no IBT tracker, so
// relative to the modelled state ENDBR32/64 are an exact fall-through in every
// mode and privilege. The tracker they reset (IA32_{U,S}_CET.TRACKER/SUPPRESS)
// and the #CP(ENDBRANCH) it drives are the named residual: architectural state
// that the neutral machine does not carry.
const EXACT_VALUE_UNMODELED_STATE: &[&str] = &["ENDBR32", "ENDBR64"];

// MOV from a debug register (`system_state.asem`) models the CPL #GP(0) and
// the DR7.GD #DB, then copies the register exactly (DR8-DR15 decode as #UD).
// DR4 and DR5 are the residual: with CR4.DE clear they alias DR6 and DR7, and
// with it set the access is #UD, but the route reads their own cells.
const EXACT_VALUE_UNMODELED_DEBUG_ALIAS: &[&str] = &["MOV_FROM_DR"];

// AVX512ER (`avx512_knights.asem`) computes Intel's reference routines exactly
// in integer arithmetic and folds the reference status word into MXCSR, so the
// sticky IEEE status is modeled — but with no floating-point micro-op in the
// program the `floating_point` arm below cannot see it. The residual is the
// same as for every MXCSR-folding route: unmasked-exception `#XM` delivery.
const INTEGER_MODELED_MXCSR_STATUS: &[&str] = &[
    "VEXP2PS",
    "VEXP2PD",
    "VRCP28PS",
    "VRCP28PD",
    "VRCP28SS",
    "VRCP28SD",
    "VRSQRT28PS",
    "VRSQRT28PD",
    "VRSQRT28SS",
    "VRSQRT28SD",
];

/// True when a resolved program models the instruction relation but composes
/// it with a narrower typed opaque subrelation. Export tooling checks this
/// independently from both the program's structural scan and its fidelity
/// claim.
#[must_use]
pub fn modeled_with_opaque_boundary(_mnemonic: &str) -> bool {
    // No x86 route currently composes a modeled relation with a narrower
    // opaque subrelation. Knights Corner routes whose memory forms carry the
    // MVEX.EH eviction hint follow the non-temporal-store precedent instead:
    // the hint is a structured opaque cache-policy event, so the whole route
    // is a structured opaque boundary (admitted for lift) rather than a
    // hybrid, which `CoverageLabel::classify` does not pair with `Exact`.
    false
}

fn reviewed_claim(
    label: CoverageLabel,
    reasons: FidelityReasons,
    features: Option<ProgramCoverageFeatures>,
) -> SemanticFidelity {
    let claim = SemanticFidelity::coverage_claim(label, reasons);
    features
        .and_then(|features| features.authored_opaque_fidelity)
        .map_or(claim, |metadata| {
            claim.with_orthogonal_metadata_from(metadata)
        })
}

/// Resolve the reviewed fidelity carried by one built-in x86 lift route.
///
/// A lock-capable row (`SemEntry::atomic`) is claimed exact as a whole only
/// when its atomic route is exact: every LOCK form, and every implicitly
/// locked memory `XCHG`, lifts through [`crate::x86::programs::atomic_program_for`],
/// and [`atomic_route_exact`] confirms that program performs its memory update
/// as first-class atomic events under the x86 locked contract. Every other
/// decoded form of the row is non-atomic and takes the ordinary route, so no
/// form is left with an approximated atomicity.
#[must_use]
pub fn audited_fidelity(entry: &SemEntry) -> SemanticFidelity {
    audited_fidelity_for_form(entry, !entry.atomic || atomic_route_exact(entry.mnemonic))
}

/// Whether the LOCK-sensitive route of `mnemonic` is exact: it exists, and its
/// program is a [`locked_rmw_program`].
#[must_use]
pub fn atomic_route_exact(mnemonic: &str) -> bool {
    crate::x86::programs::atomic_program_for(mnemonic).is_some_and(locked_rmw_program)
}

/// Whether `program` realizes an x86 locked read-modify-write exactly: every
/// emitted path performs at least one first-class `AtomicRmw`/`AtomicCmpxchg`
/// event on memory operand 0, each event carries the locked contract
/// (explicit sequential consistency; access-wide, system-scope, full-system,
/// event-indivisible; no reservation; compare-exchange failure ordered as the
/// event), and nothing else reads or writes that memory — no plain load, store,
/// or operand access that would split the event into separately observable
/// accesses.
#[must_use]
pub fn locked_rmw_program(program: &SemProgram) -> bool {
    locked_rmw_ops(program.ops) == Some(true)
}

/// `Some(true)`: every path emits a locked event; `Some(false)`: some path
/// emits none; `None`: a non-locked event or a separate memory access.
fn locked_rmw_ops(ops: &[MicroOpRef<'_>]) -> Option<bool> {
    let mut emitted = false;
    for operation in ops {
        match *operation {
            MicroOpRef::AtomicRmw { event, .. } => {
                if !locked_event(event) {
                    return None;
                }
                emitted = true;
            }
            MicroOpRef::AtomicCmpxchg {
                event,
                failure_ordering,
                ..
            } => {
                if !locked_event(event)
                    || !matches!(
                        failure_ordering,
                        architectura_core::CompareExchangeFailureOrderingSource::Explicit(
                            CompareExchangeFailureOrdering::SameAsEvent
                        )
                    )
                {
                    return None;
                }
                emitted = true;
            }
            MicroOpRef::StaticIf { then, els, .. } => {
                let both = locked_rmw_ops(then)? && locked_rmw_ops(els)?;
                emitted |= both;
            }
            MicroOpRef::ReadOp { op: 0, .. }
            | MicroOpRef::WriteOp { op: 0, .. }
            | MicroOpRef::WriteMasked { op: 0, .. }
            | MicroOpRef::Load { .. }
            | MicroOpRef::LoadCond { .. }
            | MicroOpRef::LoadContract { .. }
            | MicroOpRef::Store { .. }
            | MicroOpRef::StoreCond { .. }
            | MicroOpRef::StoreContract { .. }
            | MicroOpRef::LoadExcl { .. }
            | MicroOpRef::StoreExcl { .. }
            | MicroOpRef::StoreExclCond { .. }
            | MicroOpRef::StructuredLoad { .. }
            | MicroOpRef::StructuredStore { .. }
            | MicroOpRef::Intrinsic { .. }
            | MicroOpRef::OpaqueIntrinsic { .. }
            | MicroOpRef::Unroll { .. }
            | MicroOpRef::VLoop { .. } => return None,
            _ => {}
        }
    }
    Some(emitted)
}

fn locked_event(event: architectura_core::AtomicEventSpec) -> bool {
    event.memory_operand == 0
        && matches!(
            event.ordering,
            MemoryOrderingSource::Explicit(MemoryOrdering::SequentiallyConsistent)
        )
        && event.access.unit == AtomicUnit::Access
        && event.access.scope == AtomicScope::System
        && event.access.domain == AtomicDomain::FullSystem
        && event.access.group.is_none()
        && event.access.interleaving == AtomicInterleaving::EventIndivisible
        && event.reservation == ReservationAction::None
}

/// Resolve fidelity for one already-validated decoded form. `atomicity_exact`
/// is true only when the lift route either emits the required indivisible event
/// or the particular form is non-atomic (for example register/register XCHG or
/// an unlocked lock-capable arithmetic instruction).
#[must_use]
pub fn audited_fidelity_for_form(entry: &SemEntry, atomicity_exact: bool) -> SemanticFidelity {
    if entry.fidelity.coverage != SemanticCoverage::Unknown {
        return entry.fidelity;
    }

    let architecture_program = crate::x86::programs::program_for(entry.mnemonic);
    let program = architecture_program.or(entry.program);
    let features = program.map(program_coverage_features);
    // The x87/SSE state images run the exact generated routes of
    // `semantics/x86/x87_state_image.asem` (selected by
    // `x87_projection::state_image_route`), with the implementation-defined
    // image bytes, FCS/FDS deprecation and FXRSTOR64 FDP canonicalization as
    // declared choices (8902, 8908, 8909, 8910) and pending-#MF delivery for
    // the waiting forms. CPU/OS activation, flat-model segment limits and
    // memory-fault priority remain the external fault facet.
    if crate::x86::x87_projection::owns(entry.mnemonic) {
        return reviewed_claim(
            CoverageLabel::Faithful,
            FidelityReasons::MISSING_FAULT_DETAIL,
            features,
        );
    }
    // A program that declares one fixed fidelity record (`@fidelity` on the
    // exact x87 routes of `semantics/x86/x87_exact.asem`) carries its own
    // reviewed claim.
    if let Some(fixed) = program
        .and_then(|program| program.fidelity())
        .and_then(architectura_core::ProgramFidelity::fixed)
    {
        return fixed;
    }
    // `SemEntry::atomic` records that an x86 row has a LOCK-capable form.
    // `audited_fidelity` passes `atomicity_exact` only when the row's atomic
    // route is a `locked_rmw_program`; checked lifting passes it per decoded
    // form (an exact locked route, or a form that is not atomic at all).
    // CMPccXADD carries no LOCK prefix — it is implicitly locked — so its
    // ordinary route must itself be the locked read-modify-write.
    let implicitly_locked_inexact =
        IMPLICITLY_LOCKED.contains(&entry.mnemonic) && !program.is_some_and(locked_rmw_program);
    if (entry.atomic && !atomicity_exact) || implicitly_locked_inexact {
        return reviewed_claim(
            CoverageLabel::Partial,
            FidelityReasons::MISSING_ORDERING_DETAIL,
            features,
        );
    }
    if let Some(features) = features {
        // Deliberately ahead of the `floating_point` arm below. An FP program
        // built from typed opaque intrinsics is not the same claim as one built
        // from FP micro-ops: the opaque descriptor states its own register,
        // memory, fault and control behaviour, so it carries the MXCSR story
        // explicitly rather than leaving it to this classifier. That is only
        // sound while those descriptors are honest — an FP opaque that declares
        // `faults: none` and a bare MXCSR `read` would take this arm, be
        // admitted for lift, and then assert both fault-freedom and MXCSR
        // preservation. `avx512_fp_special.asem` documents that split per
        // instruction and `avx512_fp_special_parity.rs` pins it.
        if features.opaque_boundary {
            return reviewed_claim(
                CoverageLabel::Opaque,
                FidelityReasons::OPAQUE_PRIMITIVE,
                Some(features),
            );
        }
        if features.floating_point {
            // MXCSR splits into three facets and this arm reports which are
            // still missing, rather than one blanket claim for all of them.
            //
            // The rounding mode (RC) is modelled: every rounding operation names
            // `round(control_reg MXCSR)`, which `fp_rounding_source_audit.rs`
            // enforces. What may still be missing is the sticky exception status
            // (IE/DE/ZE/OE/UE/PE) and the masks plus #XM delivery.
            //
            // Binding every IEEE status and folding it into MXCSR models the
            // status facet. Some programs also commit that state and deliver
            // #XM/#UD for unmasked exceptions. This family-level review still
            // retains the fault facet for unmodelled delivery or ISA enablement.
            // An unbound status leaves the state and flag facets open as well.
            let reasons = if features.floating_point_status_unmodeled {
                FidelityReasons::MISSING_ARCHITECTURAL_STATE
                    .union(FidelityReasons::MISSING_FLAG_DETAIL)
                    .union(FidelityReasons::MISSING_FAULT_DETAIL)
            } else {
                FidelityReasons::MISSING_FAULT_DETAIL
            };
            // Sticky IEEE status folded into MXCSR is the value relation.
            // Unmasked `#XM` is the remaining fault facet, named the same way
            // LDMXCSR names its activation policy: Exact dataflow plus a
            // residual fault reason, which checked lifting admits. An unbound
            // status stays Partial.
            let label = if features.floating_point_status_unmodeled {
                CoverageLabel::Partial
            } else {
                CoverageLabel::Faithful
            };
            return reviewed_claim(label, reasons, Some(features));
        }
        if features.incomplete {
            return reviewed_claim(
                CoverageLabel::Partial,
                FidelityReasons::RESOURCE_BOUNDARY,
                Some(features),
            );
        }
    }

    if (EXACT_VALUE_UNMODELED_PRIVILEGE.contains(&entry.mnemonic)
        || INTEGER_MODELED_MXCSR_STATUS.contains(&entry.mnemonic))
        && program.is_some()
    {
        return reviewed_claim(
            CoverageLabel::Faithful,
            FidelityReasons::MISSING_FAULT_DETAIL,
            features,
        );
    }

    if EXACT_VALUE_UNMODELED_STATE.contains(&entry.mnemonic) && program.is_some() {
        return reviewed_claim(
            CoverageLabel::Faithful,
            FidelityReasons::MISSING_ARCHITECTURAL_STATE,
            features,
        );
    }

    if EXACT_VALUE_UNMODELED_DEBUG_ALIAS.contains(&entry.mnemonic) && program.is_some() {
        return reviewed_claim(
            CoverageLabel::Faithful,
            FidelityReasons::MISSING_ARCHITECTURAL_STATE
                .union(FidelityReasons::MISSING_FAULT_DETAIL),
            features,
        );
    }

    if program.is_some() {
        return reviewed_claim(CoverageLabel::Faithful, FidelityReasons::NONE, features);
    }

    // A row without a program is refused at lift.
    match entry.pattern {
        Pattern::Opaque => reviewed_claim(
            CoverageLabel::Opaque,
            FidelityReasons::OPAQUE_PRIMITIVE,
            features,
        ),
        _ => reviewed_claim(
            CoverageLabel::Absent,
            FidelityReasons::UNSUPPORTED_INSTRUCTION,
            features,
        ),
    }
}

/// Copy one immutable table row and install its reviewed built-in fidelity.
#[must_use]
pub fn audited_entry(entry: &SemEntry) -> SemEntry {
    let mut audited = *entry;
    audited.fidelity = audited_fidelity(entry);
    audited
}

/// Copy one row and install the fidelity for a specific decoded form.
#[must_use]
pub fn audited_entry_for_form(entry: &SemEntry, atomicity_exact: bool) -> SemEntry {
    let mut audited = *entry;
    audited.fidelity = audited_fidelity_for_form(entry, atomicity_exact);
    audited
}

/// Whether a reviewed decoded-form claim may enter semantic execution. Partial
/// claims are inventory only: they identify retained implementation work but
/// are never permission to emit an approximation. Unknown and unsupported
/// claims likewise fail closed; exact and structured-opaque boundaries are the
/// only admitted dispositions.
#[must_use]
pub const fn admitted_for_lift(fidelity: SemanticFidelity) -> bool {
    matches!(
        fidelity.coverage,
        SemanticCoverage::Exact | SemanticCoverage::OpaqueDataflow
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::{
        ChoiceKinds, DeterminismClass, SemanticCoverage, SemanticImplementationDisposition,
    };

    fn entry(mnemonic: &str) -> &'static SemEntry {
        crate::x86::X86_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == mnemonic)
            .expect("reviewed x86 mnemonic")
    }

    #[test]
    fn stateful_or_fault_sensitive_rows_do_not_collapse_to_exact_noops() {
        for mnemonic in [
            "BNDMK", "BNDCL", "BNDCU", "BNDCN", "BNDMOV", "BNDLDX", "BNDSTX", "PAUSE",
        ] {
            assert_eq!(entry(mnemonic).pattern, Pattern::Opaque, "{mnemonic}");
            assert_eq!(
                audited_fidelity(entry(mnemonic)).coverage,
                SemanticCoverage::OpaqueDataflow,
                "{mnemonic}"
            );
        }

        // ENDBR32/64 are an exact fall-through over the modelled state, but
        // not a residual-free NOP: the IBT tracker they reset is named.
        for mnemonic in ["ENDBR32", "ENDBR64"] {
            let fidelity = audited_fidelity(entry(mnemonic));
            assert_eq!(fidelity.coverage, SemanticCoverage::Exact, "{mnemonic}");
            assert_eq!(
                fidelity.reasons,
                FidelityReasons::MISSING_ARCHITECTURAL_STATE,
                "{mnemonic}"
            );
        }

        // EMMS/FEMMS are not no-ops either: `mmx.asem` lifts them exactly (all
        // tags empty, TOP := 0), so their rows claim that exact relation.
        for mnemonic in ["EMMS", "FEMMS"] {
            assert!(
                crate::x86::programs::program_for(mnemonic).is_some(),
                "{mnemonic}"
            );
            assert_eq!(
                audited_fidelity(entry(mnemonic)).coverage,
                SemanticCoverage::Exact,
                "{mnemonic}"
            );
        }

        // SERIALIZE is not a no-op either: it is an exact full serializing
        // fence (combined, sequentially consistent, instruction-stream
        // synchronizing), so it is exact rather than an opaque boundary.
        let serialize = crate::x86::programs::program_for("SERIALIZE").expect("SERIALIZE program");
        assert!(serialize
            .ops
            .iter()
            .any(|op| matches!(op, architectura_core::vm::MicroOpRef::Fence { .. })));
        assert_eq!(
            audited_fidelity(entry("SERIALIZE")).coverage,
            SemanticCoverage::Exact
        );

        // The far pointer loads keep the descriptor load opaque inside an
        // authored program, so the row stays a structured opaque boundary.
        for mnemonic in ["LDS", "LES", "LFS", "LGS", "LSS"] {
            assert!(
                crate::x86::programs::program_for(mnemonic).is_some(),
                "{mnemonic}"
            );
            assert_eq!(
                audited_fidelity(entry(mnemonic)).coverage,
                SemanticCoverage::OpaqueDataflow,
                "{mnemonic}"
            );
        }

        for mnemonic in [
            "WRFSBASE", "WRGSBASE", "SWAPGS", "CLTS", "CLI", "STI", "CLAC", "STAC",
        ] {
            assert_eq!(entry(mnemonic).pattern, Pattern::Opaque, "{mnemonic}");
            assert!(
                crate::x86::programs::program_for(mnemonic).is_some(),
                "{mnemonic} must retain its authored privilege/fault boundary"
            );
        }
    }

    #[test]
    fn representative_rules_are_conservative_and_non_unknown() {
        let cases = [
            ("ADD", SemanticCoverage::Exact),
            ("XCHG", SemanticCoverage::Exact),
            ("CMPccXADD", SemanticCoverage::Exact),
            ("LDMXCSR", SemanticCoverage::Exact),
            ("CPUID", SemanticCoverage::OpaqueDataflow),
            // `MOVDIR64B` was this list's `Unsupported` case. There is no longer
            // one to name: every x86 row resolves through an authored program,
            // and `x86_native_tier_empty.rs` asserts that no row carries that
            // label. It is kept here as an `OpaqueDataflow` case instead,
            // because its boundary is the interesting one — a declared 64-byte
            // read and write whose atomicity has no neutral request.
            ("MOVDIR64B", SemanticCoverage::OpaqueDataflow),
            ("FSTSW", SemanticCoverage::Exact),
            ("FADD", SemanticCoverage::Exact),
            ("FPREM", SemanticCoverage::Exact),
            ("FSIN", SemanticCoverage::OpaqueDataflow),
        ];
        for (mnemonic, expected) in cases {
            assert_eq!(
                audited_fidelity(entry(mnemonic)).coverage,
                expected,
                "{mnemonic}"
            );
        }
        assert_eq!(
            audited_fidelity(entry("ADD"))
                .coverage_label(SemanticImplementationDisposition::Modeled)
                .unwrap(),
            CoverageLabel::Faithful
        );
    }

    /// Every lock-capable row is exact as a whole: its LOCK forms lift through
    /// one first-class locked event and its other forms are not atomic.
    /// CMPccXADD, implicitly locked, holds its ordinary route to the same
    /// contract.
    #[test]
    fn lock_capable_rows_are_exact_through_first_class_atomic_events() {
        let atomic_rows: Vec<&str> = crate::x86::X86_SEMANTICS
            .iter()
            .filter(|entry| entry.atomic)
            .map(|entry| entry.mnemonic)
            .collect();
        for mnemonic in [
            "ADD",
            "ADC",
            "AND",
            "OR",
            "SBB",
            "SUB",
            "XOR",
            "INC",
            "DEC",
            "NEG",
            "NOT",
            "BTC",
            "BTR",
            "BTS",
            "XADD",
            "XCHG",
            "CMPXCHG",
            "CMPXCHG8B",
            "CMPXCHG16B",
        ] {
            assert!(
                atomic_rows.contains(&mnemonic),
                "{mnemonic} is lock-capable"
            );
        }
        for mnemonic in atomic_rows {
            assert!(atomic_route_exact(mnemonic), "{mnemonic}");
            let fidelity = audited_fidelity(entry(mnemonic));
            assert_eq!(
                fidelity.coverage_label(SemanticImplementationDisposition::Modeled),
                Ok(CoverageLabel::Faithful),
                "{mnemonic}"
            );
            assert!(
                !fidelity
                    .reasons
                    .contains(FidelityReasons::MISSING_ORDERING_DETAIL),
                "{mnemonic}"
            );
        }
        let cmpccxadd = crate::x86::programs::program_for("CMPccXADD").expect("CMPccXADD route");
        assert!(locked_rmw_program(cmpccxadd));
        assert!(admitted_for_lift(audited_fidelity(entry("CMPccXADD"))));
    }

    /// The audit rejects a program that reaches the memory operand through
    /// anything but the locked event: the ordinary CMPXCHG writes operand 0
    /// with a plain store, which is exactly the unlocked form's relation.
    #[test]
    fn plain_memory_dataflow_is_not_a_locked_rmw() {
        let ordinary = crate::x86::programs::program_for("CMPXCHG").expect("ordinary CMPXCHG");
        assert!(!locked_rmw_program(ordinary));
        let ordinary = crate::x86::programs::program_for("ADD").expect("ordinary ADD");
        assert!(!locked_rmw_program(ordinary));
    }

    /// Every x87 data/control row, including the non-control no-ops that
    /// record the last-instruction pointer, is an exact `x87_exact.asem`
    /// route admitted for lift.
    #[test]
    fn x87_rows_are_exact_routes_recording_the_last_instruction_pointer() {
        for mnemonic in [
            "FNOP", "FFREE", "FFREEP", "FENI", "FDISI", "FNENI", "FNDISI", "WAIT", "FSTSW", "FADD",
            "FCLEX", "FNINIT",
        ] {
            let fidelity = audited_fidelity(entry(mnemonic));
            assert_eq!(
                fidelity.coverage_label(SemanticImplementationDisposition::Modeled),
                Ok(CoverageLabel::Faithful),
                "{mnemonic}"
            );
            assert_eq!(
                fidelity.reasons,
                FidelityReasons::MISSING_FAULT_DETAIL,
                "{mnemonic}"
            );
            assert!(admitted_for_lift(fidelity), "{mnemonic}");
            assert!(
                crate::x86::programs::program_for(mnemonic).is_some(),
                "{mnemonic}"
            );
        }
    }

    #[test]
    fn every_built_in_row_has_a_reviewed_coverage_claim() {
        for entry in crate::x86::X86_SEMANTICS {
            assert_ne!(
                audited_fidelity(entry).coverage,
                SemanticCoverage::Unknown,
                "{}",
                entry.mnemonic
            );
        }
    }

    #[test]
    fn partial_claims_are_inventory_not_execution_permission() {
        for entry in crate::x86::X86_SEMANTICS {
            let fidelity = audited_fidelity_for_form(entry, true);
            if fidelity.coverage == SemanticCoverage::MixedPartial {
                assert!(!admitted_for_lift(fidelity), "{}", entry.mnemonic);
            }
        }
        assert!(admitted_for_lift(audited_fidelity_for_form(
            entry("MOV"),
            true
        )));
        assert!(admitted_for_lift(audited_fidelity_for_form(
            entry("CPUID"),
            true
        )));
    }

    #[test]
    fn cet_shadow_stack_pointer_rows_are_exact_authored_programs() {
        for mnemonic in ["INCSSPD", "INCSSPQ", "RDSSPD", "RDSSPQ"] {
            let entry = entry(mnemonic);
            assert_eq!(entry.pattern, Pattern::Native, "{mnemonic}");
            assert!(
                crate::x86::programs::program_for(mnemonic).is_some(),
                "{mnemonic}: authored ASEM must shadow the native route"
            );
            let fidelity = audited_fidelity_for_form(entry, true);
            assert_eq!(fidelity.coverage, SemanticCoverage::Exact, "{mnemonic}");
            assert!(admitted_for_lift(fidelity), "{mnemonic}");
        }
    }

    #[test]
    fn vmx_and_svm_are_explicit_opaque_boundaries() {
        const VIRTUALIZATION_MNEMONICS: &[&str] = &[
            "VMXON", "VMCLEAR", "VMPTRLD", "VMXOFF", "VMLAUNCH", "VMRESUME", "VMPTRST", "VMREAD",
            "VMWRITE", "INVEPT", "INVVPID", "VMCALL", "VMFUNC", "VMRUN", "VMMCALL", "VMLOAD",
            "VMSAVE", "CLGI", "STGI", "SKINIT", "INVLPGA", "VMGEXIT",
        ];

        for mnemonic in VIRTUALIZATION_MNEMONICS {
            let entry = entry(mnemonic);
            assert_eq!(entry.pattern, Pattern::Opaque, "{mnemonic}");
            assert!(
                crate::x86::programs::program_for(mnemonic).is_some(),
                "{mnemonic} must not fall back to generic Pattern::Opaque"
            );
            assert_eq!(
                audited_fidelity(entry).coverage,
                SemanticCoverage::OpaqueDataflow,
                "{mnemonic}"
            );
        }
    }

    #[test]
    fn selected_system_boundaries_have_authored_operand_contracts() {
        // SLDT/STR/SMSW deliberately left this list: their value relation is now
        // modeled outright, and `descriptor_store_reads_are_exact_selector_dataflow`
        // is their review gate instead.
        const SYSTEM_MNEMONICS: &[&str] = &[
            "INVLPG", "TLBSYNC", "LGDT", "LIDT", "SGDT", "SIDT", "LLDT", "LTR", "LMSW", "RDMSR",
            "WRMSR", "RDPMC", "XGETBV", "XSETBV", "WRMSRNS", "LKGS", "RDPKRU", "WRPKRU",
        ];

        for mnemonic in SYSTEM_MNEMONICS {
            let program = crate::x86::programs::program_for(mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic} still uses generic Pattern::Opaque"));
            assert!(
                program_coverage_features(program).opaque_boundary,
                "{mnemonic}"
            );
            assert_eq!(
                audited_fidelity(entry(mnemonic)).coverage,
                SemanticCoverage::OpaqueDataflow,
                "{mnemonic}"
            );
        }

        for mnemonic in ["RDFSBASE", "RDGSBASE"] {
            let program =
                crate::x86::programs::program_for(mnemonic).expect("segment-base program");
            assert!(
                program_coverage_features(program).opaque_boundary,
                "{mnemonic}"
            );
            assert_eq!(
                audited_fidelity(entry(mnemonic)).coverage,
                SemanticCoverage::OpaqueDataflow,
                "{mnemonic}"
            );
        }
        for mnemonic in ["WRFSBASE", "WRGSBASE"] {
            assert!(
                crate::x86::programs::program_for(mnemonic).is_some(),
                "{mnemonic}"
            );
            assert_eq!(
                audited_fidelity(entry(mnemonic)).coverage,
                SemanticCoverage::OpaqueDataflow,
                "{mnemonic}"
            );
        }
    }

    /// SLDT/STR/SMSW copy an architectural register into the destination. The
    /// route must stay exact dataflow with no opaque boundary — an opaque value
    /// would erase the selector/CR0 provenance callers test — and with the
    /// CR4.UMIP privilege check modeled it has no residual.
    #[test]
    fn descriptor_store_reads_are_exact_selector_dataflow() {
        for mnemonic in ["SLDT", "STR", "SMSW"] {
            let program = crate::x86::programs::program_for(mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic} lost its authored program"));
            assert!(
                !program_coverage_features(program).opaque_boundary,
                "{mnemonic} must not reintroduce an opaque environment query"
            );
            let fidelity = audited_fidelity(entry(mnemonic));
            assert_eq!(fidelity.coverage, SemanticCoverage::Exact, "{mnemonic}");
            assert_eq!(fidelity.reasons, FidelityReasons::NONE, "{mnemonic}");
            assert!(admitted_for_lift(fidelity), "{mnemonic}");
        }
    }

    /// MOV from CR/DR is exact dataflow behind its privilege checks (DR4/DR5
    /// aliasing is the named debug-register residual); MOV to CR/DR crosses the
    /// opaque system-state boundary.
    #[test]
    fn system_register_moves_are_privilege_checked_rows() {
        for mnemonic in ["MOV_FROM_CR", "MOV_TO_CR", "MOV_FROM_DR", "MOV_TO_DR"] {
            let program = crate::x86::programs::program_for(mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic} lost its authored program"));
            assert!(
                program.ops.iter().any(|operation| matches!(
                    operation,
                    MicroOpRef::TrapIf { kind, .. } if kind.name == "#GP"
                )),
                "{mnemonic} privilege fault"
            );
            assert!(
                admitted_for_lift(audited_fidelity(entry(mnemonic))),
                "{mnemonic}"
            );
        }
        for (mnemonic, reasons) in [
            ("MOV_FROM_CR", FidelityReasons::NONE),
            (
                "MOV_FROM_DR",
                FidelityReasons::MISSING_ARCHITECTURAL_STATE
                    .union(FidelityReasons::MISSING_FAULT_DETAIL),
            ),
        ] {
            let fidelity = audited_fidelity(entry(mnemonic));
            assert_eq!(fidelity.coverage, SemanticCoverage::Exact, "{mnemonic}");
            assert_eq!(fidelity.reasons, reasons, "{mnemonic}");
        }
        for mnemonic in ["MOV_TO_CR", "MOV_TO_DR"] {
            let fidelity = audited_fidelity(entry(mnemonic));
            assert_eq!(
                fidelity.coverage,
                SemanticCoverage::OpaqueDataflow,
                "{mnemonic}"
            );
            assert!(
                fidelity.reasons.contains(FidelityReasons::OPAQUE_PRIMITIVE),
                "{mnemonic}"
            );
        }
    }

    #[test]
    fn hybrid_disposition_metadata_is_independent_and_structurally_true() {
        for row in crate::x86::table::X86_SEMANTICS.iter() {
            let mnemonic = row.mnemonic;
            if !modeled_with_opaque_boundary(mnemonic) {
                continue;
            }
            let program = crate::x86::programs::program_for(mnemonic)
                .or(row.program)
                .expect("hybrid disposition requires a resolved program");
            assert!(
                program_coverage_features(program).opaque_boundary,
                "{mnemonic} is marked hybrid but has no opaque boundary"
            );
        }
        assert!(!modeled_with_opaque_boundary("FPREM"));
        assert!(!modeled_with_opaque_boundary("CPUID"));
    }

    #[test]
    fn opaque_descriptor_metadata_survives_row_classification() {
        let approximate = audited_fidelity(entry("RCPPS"));
        assert_eq!(
            approximate.determinism,
            DeterminismClass::ImplementationDefined
        );
        assert!(approximate
            .choice_kinds
            .contains(ChoiceKinds::IMPLEMENTATION_DEFINED));
        assert!(approximate
            .reasons
            .contains(FidelityReasons::IMPLEMENTATION_DEFINED_RESULT));
        assert!(approximate
            .reasons
            .contains(FidelityReasons::APPROXIMATE_NUMERIC_RESULT));

        // VRCP14/VRSQRT14 and AVX512ER are exact transcriptions of Intel's
        // reference implementation now, not approximation opaques. VRCP14 and
        // VRSQRT14 raise nothing; AVX512ER folds its status into MXCSR and keeps
        // unmasked `#XM` delivery as the residual.
        for (mnemonic, residual) in [
            ("VRCP14PS", FidelityReasons::NONE),
            ("VRSQRT14SD", FidelityReasons::NONE),
            ("VRCP28PS", FidelityReasons::MISSING_FAULT_DETAIL),
            ("VRSQRT28SD", FidelityReasons::MISSING_FAULT_DETAIL),
            ("VEXP2PD", FidelityReasons::MISSING_FAULT_DETAIL),
        ] {
            let exact = audited_fidelity(entry(mnemonic));
            assert_eq!(exact.coverage, SemanticCoverage::Exact, "{mnemonic}");
            assert_eq!(exact.reasons, residual, "{mnemonic}");
            assert!(admitted_for_lift(exact), "{mnemonic}");
        }

        // The x87 rows are exact routes now, not tag-intrinsic hybrids.
        let exact = audited_fidelity(entry("FADD"));
        assert_eq!(exact.coverage, SemanticCoverage::Exact);
        assert!(admitted_for_lift(exact));
    }
}
